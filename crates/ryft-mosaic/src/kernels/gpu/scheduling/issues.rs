//! Orders the actions of the elected matrix issuer in a split-product schedule.
//!
//! Build a [matrix order](MatrixOrder) from the [products](WorkRegion::products) of one loop body.
//! A [wait](MatrixIssuer::wait) observes a [completion](Completion) from this iteration or the
//! [previous](MatrixIssuer::wait_previous) one. A [commit](MatrixIssuer::commit) covers all products issued up to
//! that point. The order describes one iteration. The compiler handles the first and last iterations and verifies
//! the dependencies before emission.

use std::sync::Arc;

use ryft_core::InstructionId;

use crate::kernels::gpu::Error;
use crate::kernels::gpu::scheduling::explicit::{RowPublication, Schedule};
use crate::kernels::gpu::scheduling::placement::Completion;
use crate::kernels::gpu::scheduling::split_products::{self, CopyWait, Issue};
use crate::kernels::gpu::scheduling::work::{WorkLoop, WorkProduct, WorkRegion};

/// Bounds the size of the issuer's program independently of the number of loop iterations.
const MAXIMUM_STEPS: usize = 32;

/// The matrix issuer's actions for one verified loop. The order owns the instruction identities and the kernel's
/// source digest, so the compiler can use it after the work handles have gone out of scope. Attach the order with
/// [`Schedule::with_matrix_order`](super::Schedule::with_matrix_order).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MatrixOrder {
    /// Digest of the kernel that contains the loop, including its pipeline hints. A schedule rejects an order whose
    /// digest differs from that of its own kernel.
    source: [u8; 32],

    /// Loop instruction in the verified program, before any reordering by the schedule.
    instruction: InstructionId,

    /// At most [`MAXIMUM_STEPS`] actions of one iteration, in issue order. Every direct product of the loop body
    /// appears at least once.
    steps: Arc<[MatrixStep]>,
}

impl MatrixOrder {
    /// Runs `build` once to record up to 32 actions. Every direct product in `step` must appear in the order.
    /// Admission checks the number of panels required by each product, the order of dependencies and the use of
    /// completion barriers.
    ///
    /// # Errors
    ///
    /// Propagates errors from `build` and reports the first product missing from the order.
    pub fn new(
        step: &WorkLoop<'_>,
        build: impl FnOnce(&mut MatrixIssuer<'_>) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let mut issuer = MatrixIssuer { body: step.body(), steps: Vec::new() };
        build(&mut issuer)?;

        for product in issuer.body.products() {
            if issuer.panels(product.instruction()).next().is_none() {
                return Err(step.work().invalid(Some(product.instruction()), "missing product in matrix order".into()));
            }
        }

        Ok(Self { source: *step.work().source_hash(), instruction: step.instruction(), steps: issuer.steps.into() })
    }

    /// Issues two groups of products with the library's split-product order. The reduction is the unique
    /// `reduce_sum` in `step`. Supply the update that shares its left-hand side input with the reduction first.
    /// For `BF16`, put each projection in the same position as the update that reuses its changing tile. For
    /// `F8E4M3FN`, put the encoded projection first if there is one and otherwise keep program order.
    ///
    /// [`Self::new`] lets an author control the waits and the position of each issue instead. Both paths require
    /// the same operations and use the same verification at admission. The issue order depends on when the row
    /// warps publish their results and when the copy warps load the next inputs. Attach any custom copy order
    /// with [`Schedule::with_split_product_order`] before calling this function. Attach the result to the same
    /// schedule with [`Schedule::with_matrix_order`].
    ///
    /// With 256 rows the library advances the first projection and waits for both blocks to release the preceding
    /// reduction before issuing the second. To start the second projection independently, use [`Self::new`] to
    /// issue it first, wait for the previous [`Completion::Released`] and then issue the first projection in
    /// the current iteration. The reduction then shares tensor memory with the first projection.
    ///
    /// # Errors
    ///
    /// Rejects a schedule that is not a split-product schedule of `step`, a missing or ambiguous reduction, an
    /// unsupported output shape or products that do not partition the work of this loop. Admission checks the proposed
    /// grouping against the actual inputs and layouts.
    pub fn from_products(
        schedule: &Schedule,
        step: &WorkLoop<'_>,
        projections: [&WorkProduct<'_>; 2],
        updates: [&WorkProduct<'_>; 2],
    ) -> Result<Self, Error> {
        let choices = schedule.split_product_settings(step)?;
        let early = choices.publication() == RowPublication::Early;
        let reduction = step.body().only_reduction()?.layout_product()?;
        let (channels, panels, wide) = split_products::dimensions(step, projections, &reduction)?;
        Self::new(step, |issuer| {
            for issue in split_products::issues(channels, panels, early, wide, choices.order()) {
                match issue {
                    Issue::Wait(CopyWait::Current(signal)) => issuer.wait(signal)?,
                    Issue::Wait(CopyWait::Previous(signal)) => issuer.wait_previous(signal)?,
                    Issue::Project { index, advance: true, .. } => issuer.advance(projections[index])?,
                    Issue::Project { index, panel, advance: false, .. } => issuer.product(projections[index], panel)?,
                    Issue::Encoded { project: true, .. } => {
                        issuer.product(projections[0], 0)?;
                        if panels[1] == 0 {
                            issuer.product(projections[1], 0)?;
                        }
                    }
                    Issue::Encoded { project: false, .. } => {
                        for product in updates {
                            issuer.product(product, 0)?;
                        }
                        issuer.product(&reduction, 0)?;
                    }
                    Issue::Update { slot } => issuer.product(updates[1 - slot], 0)?,
                    Issue::Reduce => issuer.product(&reduction, 0)?,
                    Issue::Commit { complete, .. } => issuer.commit(complete)?,
                }
            }
            Ok(())
        })
    }

    /// Returns the digest of the verified definition and its loop hints.
    pub(super) fn source_hash(&self) -> &[u8; 32] {
        &self.source
    }

    /// Returns the instruction that binds the loop state.
    pub(crate) fn instruction(&self) -> InstructionId {
        self.instruction
    }

    /// Returns the actions in issue order, before the compiler expands implicit waits and commits.
    pub(crate) fn steps(&self) -> &[MatrixStep] {
        &self.steps
    }
}

/// Records the actions of one matrix issuer for [`MatrixOrder::new`]. The issuer accepts products from the
/// selected loop body only. Each action consumes one of the 32 steps available for an iteration.
pub struct MatrixIssuer<'o> {
    /// Loop body, including its path, to which every issued product must belong.
    body: WorkRegion<'o>,

    /// Actions recorded so far in issue order, at most [`MAXIMUM_STEPS`]. Each panel of a product appears at most once.
    steps: Vec<MatrixStep>,
}

impl MatrixIssuer<'_> {
    /// Waits for `completion` in the current iteration. Fails for an invalid completion index or a full order.
    pub fn wait(&mut self, completion: Completion) -> Result<(), Error> {
        self.push(MatrixStep::Wait(completion))
    }

    /// Waits for `completion` in the preceding iteration. The issuer skips this action in the first iteration.
    /// Fails for an invalid completion index or a full order.
    pub fn wait_previous(&mut self, completion: Completion) -> Result<(), Error> {
        self.push(MatrixStep::WaitPrevious(completion))
    }

    /// Issues one panel of a product. Use panel zero for a single panel. A dense projection waits for its inputs
    /// and commits its result. Dense updates also commit their results. The reduction requires an explicit
    /// [commit](Self::commit).
    ///
    /// # Errors
    ///
    /// Rejects a product from a different use of the loop body or kernel, a panel outside `0..2`, a repeated panel or
    /// a full order.
    pub fn product(&mut self, product: &WorkProduct<'_>, panel: usize) -> Result<(), Error> {
        self.issue(product, panel, false)
    }

    /// Issues a projection of the next iteration here. The compiler issues its first instance before a non-empty
    /// loop and skips the advance in the last iteration.
    ///
    /// # Errors
    ///
    /// Checks the same conditions as [`Self::product`] for panel zero. Admission checks that the projection
    /// fits in one panel and that issuing it early preserves its dependencies.
    pub fn advance(&mut self, product: &WorkProduct<'_>) -> Result<(), Error> {
        self.issue(product, 0, true)
    }

    /// Signals `completion` when all preceding products have finished. Use [`Completion::Reduced`] after the
    /// reduction. Issue encoded projections together and commit the group with [`Completion::Projected`].
    /// With one encoded projection and [`RowPublication::Together`], the dense projection commits both. When
    /// every product is encoded, issue both updates and the reduction together before committing the reduction.
    /// Fails for an invalid completion index or a full order.
    pub fn commit(&mut self, completion: Completion) -> Result<(), Error> {
        self.push(MatrixStep::Commit(completion))
    }

    /// Enumerates panels already issued for an instruction. The bounded list also covers advanced products.
    fn panels(&self, instruction: InstructionId) -> impl Iterator<Item = usize> + '_ {
        self.steps.iter().filter_map(move |&step| match step {
            MatrixStep::Product { instruction: id, panel, .. } => (id == instruction).then_some(panel),
            MatrixStep::Wait(_) | MatrixStep::WaitPrevious(_) | MatrixStep::Commit(_) => None,
        })
    }

    /// Checks the path before comparing instruction identities, which can repeat across shared bodies.
    fn issue(&mut self, product: &WorkProduct<'_>, panel: usize, advance: bool) -> Result<(), Error> {
        let instruction = product.instruction();
        if product.region() != &self.body {
            return Err(product
                .work()
                .invalid(Some(instruction), "product belongs to a different kernel or use of the loop body".into()));
        }

        if panel >= 2 {
            return Err(product.work().invalid(Some(instruction), format!("product panel {panel} is outside `0..2`")));
        }

        if self.panels(instruction).any(|index| index == panel) {
            return Err(product.work().invalid(Some(instruction), format!("product panel {panel} was already issued")));
        }

        self.push(MatrixStep::Product { instruction, panel, advance })
    }

    /// Validates every completion before its indices can be flattened to a physical slot.
    fn push(&mut self, step: MatrixStep) -> Result<(), Error> {
        if self.steps.len() == MAXIMUM_STEPS {
            let message = format!("a matrix order can contain at most {MAXIMUM_STEPS} steps");
            return Err(self.body.enclosing_loop().unwrap().invalid(message));
        }

        match step {
            MatrixStep::Wait(signal) | MatrixStep::WaitPrevious(signal) | MatrixStep::Commit(signal) => {
                signal.validate_index()?;
            }
            MatrixStep::Product { .. } => {}
        }

        self.steps.push(step);
        Ok(())
    }
}

/// One action of the matrix issuer, with products identified by the original verified instructions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum MatrixStep {
    /// Wait for a completion of the current iteration.
    Wait(Completion),

    /// Wait for a completion of the preceding iteration. The first iteration skips this wait.
    WaitPrevious(Completion),

    /// Issue one panel of a product, or panel zero of the next iteration if `advance` is set.
    Product {
        /// Product in the selected loop body of the verified program.
        instruction: InstructionId,

        /// Panel of the contraction, which is zero or one. A product with a single panel uses zero.
        panel: usize,

        /// Whether to issue the product for the next iteration. Only projections can advance.
        advance: bool,
    },

    /// Signal a completion that covers every product issued up to this step.
    Commit(Completion),
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::kernels::gpu::scheduling::work::LoopWork;
    use crate::kernels::gpu::tests::{projection_definition, shared_product_loops};

    use super::*;

    /// A projection followed by an update in a single loop.
    fn projection_work() -> LoopWork {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        LoopWork::new(&definition.verify().unwrap()).unwrap()
    }

    /// Checks that the failure points to the selected instruction.
    #[track_caller]
    fn assert_invalid(order: Result<MatrixOrder, Error>, instruction: InstructionId, expected: &str) {
        let Err(Error::Instruction { location, source }) = order else { panic!("expected a located error") };
        assert_eq!(location.instruction(), instruction);
        assert!(matches!(*source, Error::Invalid { message } if message == expected));
    }

    #[test]
    fn test_matrix_order_new() {
        let work = projection_work();
        let step = work.entry().only_loop().unwrap();
        let projection = step.body().product(0).unwrap();
        let update = step.body().update(0).unwrap().product();
        let order = MatrixOrder::new(&step, |issuer| {
            issuer.product(&projection, 0)?;
            issuer.wait(Completion::Ready)?;
            issuer.product(&update, 0)
        })
        .unwrap();
        assert_eq!(order.source_hash(), work.source_hash());
        assert_eq!(order.instruction(), step.instruction());
        assert_eq!(
            order.steps(),
            [
                MatrixStep::Product { instruction: projection.instruction(), panel: 0, advance: false },
                MatrixStep::Wait(Completion::Ready),
                MatrixStep::Product { instruction: update.instruction(), panel: 0, advance: false },
            ],
        );

        // A second panel of the projection cannot account for the missing update.
        let incomplete = MatrixOrder::new(&step, |issuer| {
            issuer.product(&projection, 0)?;
            issuer.product(&projection, 1)
        });
        assert_invalid(incomplete, update.instruction(), "missing product in matrix order");
    }

    #[test]
    fn test_matrix_issuer_wait() {
        let work = projection_work();
        let step = work.entry().only_loop().unwrap();
        assert!(matches!(
            MatrixOrder::new(&step, |issuer| issuer.wait(Completion::Load(0, 2))),
            Err(Error::Invalid { message }) if message == "completion `Load(0, 2)` requires indices in `0..2`",
        ));
    }

    #[test]
    fn test_matrix_issuer_wait_previous() {
        let work = projection_work();
        let step = work.entry().only_loop().unwrap();
        let full = MatrixOrder::new(&step, |issuer| {
            for _ in 0..32 {
                issuer.wait_previous(Completion::Released).unwrap();
            }
            issuer.commit(Completion::Reduced)
        });
        assert_invalid(full, step.instruction(), "a matrix order can contain at most 32 steps");
    }

    #[test]
    fn test_matrix_issuer_product() {
        let definition = shared_product_loops();
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let step = work.entry().loop_at(0).unwrap();
        let first = step.body().product(0).unwrap();
        let second = work.entry().loop_at(1).unwrap().body().product(0).unwrap();
        assert_eq!(first.instruction(), second.instruction());

        let foreign = MatrixOrder::new(&step, |issuer| issuer.product(&second, 0));
        assert_invalid(foreign, second.instruction(), "product belongs to a different kernel or use of the loop body");
        let invalid = MatrixOrder::new(&step, |issuer| issuer.product(&first, 2));
        assert_invalid(invalid, first.instruction(), "product panel 2 is outside `0..2`");
    }

    #[test]
    fn test_matrix_issuer_advance() {
        let work = projection_work();
        let step = work.entry().only_loop().unwrap();
        let projection = step.body().product(0).unwrap();
        let duplicate = MatrixOrder::new(&step, |issuer| {
            issuer.advance(&projection)?;
            issuer.product(&projection, 0)
        });
        assert_invalid(duplicate, projection.instruction(), "product panel 0 was already issued");
    }
}
