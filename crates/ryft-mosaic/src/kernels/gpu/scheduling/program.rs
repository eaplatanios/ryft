//! Programs for the participants of a split-product loop. A phase describes local issue order. Only explicit
//! dependencies and joins order operations across roles.

use std::ops::Range;

use crate::kernels::gpu::Error;
use crate::kernels::gpu::scheduling::{Schedule, SplitProductOrder, SplitProductStep, WarpRole, WorkLoop, WorkProduct};

/// A region of a [warp program](WarpProgram). The setup and finish include collective work. Iterations of different
/// roles can overlap. Each role drains its own outstanding operations.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum WarpPhase {
    /// Actions before the initial cluster join.
    Setup,

    /// Repeated work of the copy, row or reduction warps. The matrix warp takes its own
    /// [product and completion instructions](super::MatrixIssuer).
    Iteration(WarpRole),

    /// Actions of the copy or reduction warps after the last iteration.
    Drain(WarpRole),

    /// Ordered stores before retiring the shared resources. With overlapped stores each store can start as soon as its
    /// own update finishes.
    Finish,
}

/// The logical programs of a split-product loop, before assigning physical warps.
///
/// Start with [the compiler's program](Schedule::with_warp_program) and change individual phases. The same action in
/// two roles can denote different participants. For example, acquiring the reduction in a row program protects its
/// inputs, while acquiring it in the reduction program guards the tensor reads. Cluster joins and retirement remain
/// mandatory.
///
/// Use [matrix order](Schedule::with_matrix_order) to schedule matrix operations against verified products. The program
/// does not change the operation definitions or their precision.
#[derive(Clone, Debug)]
pub struct WarpProgram {
    /// Actions in issue order. Editing a phase preserves the boundaries set by the compiler.
    steps: Vec<SplitProductStep>,

    /// Initial cluster join between setup and the first copies.
    join: usize,

    /// First copy drain, or the matrix issue point when no drain is needed.
    drain: usize,

    /// Matrix issue point immediately before row processing.
    issue: usize,

    /// Start of the reduction program, including its initial acquire.
    reduction: usize,

    /// Final reduction drain before the output stores.
    finish: usize,
}

impl WarpProgram {
    /// Partitions a compiler-generated timeline before applying any user requests.
    pub(super) fn library(steps: Vec<SplitProductStep>) -> Self {
        let index = |action| steps.iter().position(|&step| step == action).unwrap();
        let join = index(SplitProductStep::Join);
        let issue = index(SplitProductStep::Issue);
        let drain = steps.iter().position(|step| matches!(step, SplitProductStep::Drain(_))).unwrap_or(issue);
        let reduction = index(SplitProductStep::Read(0)) - 1;
        let finish = index(SplitProductStep::DrainReductions);
        Self { steps, join, drain, issue, reduction, finish }
    }

    /// Returns the instructions in one phase, in issue order.
    ///
    /// # Errors
    ///
    /// Rejects roles that have no independent program in this phase.
    pub fn actions(&self, phase: WarpPhase) -> Result<&[SplitProductStep], Error> {
        Ok(&self.steps[self.range(phase)?])
    }

    /// Returns the complete timeline, including the joins between phases.
    pub(super) fn steps(&self) -> &[SplitProductStep] {
        &self.steps
    }

    /// Returns all setup actions through the first cluster join.
    pub(super) fn setup(&self) -> &[SplitProductStep] {
        &self.steps[..=self.join]
    }

    /// Returns the copy loop without the final drain.
    pub(super) fn copies(&self) -> &[SplitProductStep] {
        &self.steps[self.join + 1..self.drain]
    }

    /// Returns the actions that compute and publish rows.
    pub(super) fn rows(&self) -> &[SplitProductStep] {
        &self.steps[self.issue + 1..self.reduction]
    }

    /// Returns the reduction body without the initial acquire and final drain.
    pub(super) fn reductions(&self) -> &[SplitProductStep] {
        &self.steps[self.reduction + 1..self.finish]
    }

    /// Replaces the issue order for one phase. A copy moves with the wait protecting its slot. A joint update retains
    /// its logical position and issues with its projection. Reorder the projection to move both transfers. Admission
    /// rejects moving a joint update alone. This checks the exact work of the phase, including repeated actions.
    /// Admission then checks the permitted instruction groups, barrier generations and storage lifetimes.
    ///
    /// # Errors
    ///
    /// Rejects unsupported phases, missing or extra actions and changes to the role that owns an action.
    pub fn set(&mut self, phase: WarpPhase, actions: &[SplitProductStep]) -> Result<(), Error> {
        let range = self.range(phase)?;
        let mut pending = self.steps[range.clone()].to_vec();
        for action in actions {
            let Some(i) = pending.iter().position(|expected| expected == action) else {
                return Err(Error::Invalid { message: format!("unexpected or repeated {action:?} in {phase:?}") });
            };
            pending.swap_remove(i);
        }
        if let Some(action) = pending.first() {
            return Err(Error::Invalid { message: format!("missing {action:?} in {phase:?}") });
        }
        self.steps[range].copy_from_slice(actions);
        Ok(())
    }

    /// Replaces the actions after admission has verified the ordering and all phase boundaries.
    pub(super) fn replace_steps(&mut self, steps: &[SplitProductStep]) {
        self.steps.copy_from_slice(steps);
    }

    /// Reverses the two final sum stores while keeping retirement last.
    pub(super) fn swap_stores(&mut self) {
        let end = self.steps.len();
        self.steps.swap(end - 3, end - 2);
    }

    /// Locates the editable actions of one phase, excluding mandatory joins.
    fn range(&self, phase: WarpPhase) -> Result<Range<usize>, Error> {
        match phase {
            WarpPhase::Setup => Ok(0..self.join),
            WarpPhase::Iteration(WarpRole::Copy) => Ok(self.join + 1..self.drain),
            WarpPhase::Drain(WarpRole::Copy) => Ok(self.drain..self.issue),
            WarpPhase::Iteration(WarpRole::Rows) => Ok(self.issue + 1..self.reduction),
            WarpPhase::Iteration(WarpRole::Reduction) => Ok(self.reduction..self.finish),
            WarpPhase::Drain(WarpRole::Reduction) => Ok(self.finish..self.finish + 1),
            WarpPhase::Finish => Ok(self.finish + 2..self.steps.len() - 1),
            WarpPhase::Iteration(WarpRole::Matrix) => {
                Err(Error::Invalid { message: "use a matrix order to issue products, waits and commits".into() })
            }
            _ => Err(Error::Invalid { message: format!("no independent split-product program for {phase:?}") }),
        }
    }
}

impl Schedule {
    /// Binds the participants' programs to the verified products of one loop. Specify any
    /// [matrix order](Self::with_matrix_order) and [overlapped stores](Self::with_overlapped_stores) first so their
    /// storage choices determine the initial waits and store order.
    ///
    /// Pass the projections and updates in the same order as for [the library order](SplitProductOrder::from_products).
    /// Unmodified phases retain their original actions. The compiler verifies all roles together.
    ///
    /// # Errors
    ///
    /// Rejects a different loop, duplicate order, invalid product grouping or incomplete phase. Propagates errors from
    /// the author. Device-specific dependency checks run during admission.
    pub fn with_warp_program(
        self,
        step: &WorkLoop<'_>,
        projections: [&WorkProduct<'_>; 2],
        updates: [&WorkProduct<'_>; 2],
        build: impl FnOnce(&mut WarpProgram) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let mut program = SplitProductOrder::program(&self, step, projections, updates)?;
        build(&mut program)?;
        self.with_split_product_order(SplitProductOrder::new(step, program.steps())?)
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::kernels::gpu::scheduling::placement::Completion;
    use crate::kernels::gpu::scheduling::split_products::CopyWait;

    use crate::kernels::gpu::scheduling::{LoopWork, RowPublication, SplitProductPlacement};
    use crate::kernels::gpu::tests::projection_definition;

    use super::*;

    /// Builds a timeline with two publications and distinct copy and reduction drains.
    fn program() -> WarpProgram {
        WarpProgram::library(vec![
            SplitProductStep::InitializeBarriers,
            SplitProductStep::ClearSums,
            SplitProductStep::Join,
            SplitProductStep::Copy {
                complete: Completion::Load(0, 0),
                wait: CopyWait::Previous(Completion::Projected(0)),
            },
            SplitProductStep::Drain(Completion::Projected(0)),
            SplitProductStep::Issue,
            SplitProductStep::StageRows,
            SplitProductStep::PublishRows,
            SplitProductStep::PublishRows,
            SplitProductStep::Acquire(Completion::Reduced),
            SplitProductStep::Read(0),
            SplitProductStep::Release,
            SplitProductStep::DrainReductions,
            SplitProductStep::Join,
            SplitProductStep::StoreSum(0),
            SplitProductStep::StoreSum(1),
            SplitProductStep::Retire,
        ])
    }

    #[test]
    fn test_warp_program_actions() {
        let program = program();
        let steps = program.steps();
        assert_eq!(program.actions(WarpPhase::Setup).unwrap(), &steps[..2]);
        assert_eq!(program.actions(WarpPhase::Iteration(WarpRole::Copy)).unwrap(), &steps[3..4]);
        assert_eq!(program.actions(WarpPhase::Drain(WarpRole::Copy)).unwrap(), &steps[4..5]);
        assert_eq!(program.actions(WarpPhase::Iteration(WarpRole::Rows)).unwrap(), &steps[6..9]);
        assert_eq!(program.actions(WarpPhase::Iteration(WarpRole::Reduction)).unwrap(), &steps[9..12]);
        assert_eq!(program.actions(WarpPhase::Drain(WarpRole::Reduction)).unwrap(), &steps[12..13]);
        assert_eq!(program.actions(WarpPhase::Finish).unwrap(), &steps[14..16]);
        assert!(matches!(program.actions(WarpPhase::Iteration(WarpRole::Matrix)), Err(Error::Invalid { .. })));
        assert!(matches!(program.actions(WarpPhase::Drain(WarpRole::Rows)), Err(Error::Invalid { .. })));
    }

    #[test]
    fn test_warp_program_set() {
        let mut program = program();
        let original = program.steps().to_vec();
        let phase = WarpPhase::Iteration(WarpRole::Rows);
        let publication = SplitProductStep::PublishRows;
        let stage = SplitProductStep::StageRows;

        // Every occurrence belongs to its phase. A failed edit must preserve the entire timeline.
        assert!(matches!(program.set(phase, &[stage, publication]), Err(Error::Invalid { .. })));
        assert_eq!(program.steps(), original.as_slice());
        assert!(matches!(program.set(phase, &[publication; 3]), Err(Error::Invalid { .. })));
        assert_eq!(program.steps(), original.as_slice());
        assert!(matches!(
            program.set(phase, &[stage, publication, SplitProductStep::Join]),
            Err(Error::Invalid { .. })
        ));
        assert_eq!(program.steps(), original.as_slice());

        let order = [publication, stage, publication];
        program.set(phase, &order).unwrap();
        assert_eq!(program.actions(phase).unwrap(), &order);
        assert_eq!(&program.steps()[..6], &original[..6]);
        assert_eq!(&program.steps()[9..], &original[9..]);
    }

    #[test]
    fn test_schedule_with_warp_program() {
        // A two-product loop has no reduction. Reject it before handing a partial program to the caller.
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        let step = work.entry().only_loop().unwrap();
        let body = step.body();
        let first = body.product(0).unwrap();
        let second = body.product(1).unwrap();
        let schedule =
            Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap();
        let result = schedule.with_warp_program(&step, [&first, &second], [&first, &second], |_| {
            panic!("cannot build a split-product program for a loop without a reduction")
        });
        assert!(result.is_err());
    }
}
