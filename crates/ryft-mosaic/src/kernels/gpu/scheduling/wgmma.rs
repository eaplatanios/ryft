//! Hardware commit groups for [warpgroup products](GpuOperation::Wgmma).
//!
//! Each issue advances the contraction by one instruction. Commits and waits control how many operations may be
//! outstanding. Neither changes the arithmetic order. The packed matrices and accumulator registers belong to the
//! product until its last wait, so later instructions can safely reuse their storage. A pair of adjacent independent
//! products can share a final wait when both use the default boundaries. The pair packs an input only once if both
//! products use it on the same side. A product with an explicit order always completes before the next one starts.

use std::fmt::{self, Display, Formatter};
use std::sync::Arc;

use ryft_core::{ArrayIrType, InstructionId, Typed};
use ryft_kernels::KernelOperation;

use crate::kernels::gpu::scheduling::work::{LoopWork, WorkProduct};
use crate::kernels::gpu::{Error, GpuOperation, WGMMA_MAXIMUM_STAGES, wgmma_issue_width};

/// The operations of a single warpgroup. Use [`Schedule::with_wgmma`](super::Schedule::with_wgmma) to select a product
/// and specify its groups. Commit one or more issues together and wait for all groups before returning. A partial wait
/// allows the newest groups to stay in flight. The compiler report numbers issues from zero, as in this example.
///
/// ```text
/// issue 0    issue 1    commit A                 A outstanding
/// issue 2    issue 3    commit B    wait(1)      B may still be outstanding
/// issue 4               commit C    wait(0)      all groups complete
/// ```
pub struct WgmmaGroups<'o> {
    /// Index of the kernel that contains the product, used to locate errors.
    work: &'o LoopWork,

    /// Selected product in the verified program.
    instruction: InstructionId,

    /// Number of issues that cover the whole contraction, each of which consumes 32 bytes of it.
    count: usize,

    /// One entry per recorded issue, at most `count` in total. A commit or wait updates the entry of the latest issue
    /// instead of adding one.
    steps: Vec<WgmmaStep>,

    /// Number of committed groups that no wait has completed yet, which never exceeds [`WGMMA_MAXIMUM_STAGES`].
    pending: usize,
}

impl WgmmaGroups<'_> {
    /// Issues the next 32 bytes of the contraction. This consumes 16 elements for `F16` or `BF16` and 32 elements
    /// for either `FP8` format.
    ///
    /// # Errors
    ///
    /// Rejects an issue after the last slice of the contraction.
    pub fn issue(&mut self) -> Result<(), Error> {
        if self.steps.len() == self.count {
            return Err(self.invalid("WGMMA issue exceeds the contraction"));
        }
        self.steps.push(WgmmaStep::Issue);
        Ok(())
    }

    /// Commits all issues since the previous commit as one group.
    ///
    /// # Errors
    ///
    /// Rejects an empty commit or more than eight outstanding groups.
    pub fn commit(&mut self) -> Result<(), Error> {
        if self.pending == WGMMA_MAXIMUM_STAGES {
            return Err(self.invalid("WGMMA cannot have more than eight outstanding groups"));
        }

        let Some(step @ WgmmaStep::Issue) = self.steps.last_mut() else {
            return Err(self.invalid("a WGMMA commit requires at least one new issue"));
        };

        *step = WgmmaStep::Commit;
        self.pending += 1;
        Ok(())
    }

    /// Waits after a commit until at most `remaining` of the newest groups are outstanding. Pass zero to finish
    /// all committed work. Consecutive waits combine into the tightest bound.
    ///
    /// # Errors
    ///
    /// Rejects a wait with uncommitted issues or a bound that would complete no groups.
    pub fn wait(&mut self, remaining: usize) -> Result<(), Error> {
        if remaining >= self.pending {
            return Err(self.invalid("a WGMMA wait must complete at least one committed group"));
        }

        let Some(step @ (WgmmaStep::Commit | WgmmaStep::CommitAndWait(_))) = self.steps.last_mut() else {
            return Err(self.invalid("commit all WGMMA issues before waiting"));
        };

        *step = WgmmaStep::CommitAndWait(remaining);
        self.pending = remaining;
        Ok(())
    }

    /// Associates protocol errors with the product selected by the caller.
    fn invalid(&self, message: &str) -> Error {
        self.work.invalid(Some(self.instruction), message.into())
    }
}

/// One entry per native issue. Each boundary follows the issue that closes its group.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum WgmmaStep {
    /// Leave the group open for the next issue.
    Issue,

    /// Close the group without waiting for an earlier one.
    Commit,

    /// Close the group, then wait until at most this many groups are outstanding.
    CommitAndWait(usize),
}

impl WgmmaStep {
    /// Returns the boundary after `issue` in one product or two products with a common wait. Each issue closes its
    /// own group and leaves room for the next one within a pipeline of `stages` groups. The last issue drains them.
    pub(crate) fn for_stages(issue: usize, issues: usize, stages: usize) -> Self {
        if issue + 1 == issues {
            Self::CommitAndWait(0)
        } else if issue + 1 >= stages {
            Self::CommitAndWait(stages - 1)
        } else {
            Self::Commit
        }
    }
}

/// An order owned by the schedule and attached to one use of a region.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct WgmmaOrder {
    /// Ordered product in the verified program, before any explicit loop reordering.
    instruction: InstructionId,

    /// Instructions of the enclosing loops, from the entry region to the direct parent of the product. It is empty for
    /// a product in the entry region.
    path: Vec<InstructionId>,

    /// One boundary per 32-byte slice of the contraction, in issue order. The last one commits and drains all groups.
    steps: Arc<[WgmmaStep]>,
}

impl WgmmaOrder {
    /// Checks the input width and the complete protocol before retaining any choices in the schedule.
    pub(super) fn new(
        product: &WorkProduct<'_>,
        build: impl FnOnce(&mut WgmmaGroups<'_>) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let work = product.work();
        let instruction = product.instruction();
        let invalid = |message: &str| work.invalid(Some(instruction), message.into());
        if !matches!(product.operation(), KernelOperation::Extension(GpuOperation::Wgmma { .. })) {
            return Err(invalid("WGMMA groups require an explicit warpgroup product"));
        }

        let left = product.lhs();
        let left = left.r#type();
        let ArrayIrType::Array(left) = left.as_ref() else { unreachable!() };

        let width = wgmma_issue_width(left.data_type());
        let Some(contraction) = left.dimension(1).value().filter(|k| *k > 0 && k.is_multiple_of(width)) else {
            return Err(invalid("WGMMA requires a static contraction of complete 32-byte slices"));
        };

        let count = contraction / width;

        let mut groups = WgmmaGroups { work, instruction, count, steps: Vec::new(), pending: 0 };
        build(&mut groups)?;

        if groups.steps.len() != count {
            return Err(invalid("WGMMA issues must cover the whole contraction"));
        }

        if groups.steps.last() != Some(&WgmmaStep::CommitAndWait(0)) {
            return Err(invalid("commit and wait for all WGMMA groups before using the result"));
        }

        Ok(Self { instruction, path: product.path().to_vec(), steps: groups.steps.into() })
    }

    /// Returns the product's position before any explicit loop reordering.
    pub(crate) fn instruction(&self) -> InstructionId {
        self.instruction
    }

    /// Returns the unique chain of enclosing instructions selected by the author.
    pub(crate) fn path(&self) -> &[InstructionId] {
        &self.path
    }

    /// Returns whether a pipeline of `stages` groups closes and awaits the same groups without this order. Such an
    /// order changes neither the generated code nor the identity of the compiled kernel.
    pub(crate) fn matches_stages(&self, stages: usize) -> bool {
        let count = self.steps.len();
        self.steps
            .iter()
            .enumerate()
            .all(|(issue, step)| *step == WgmmaStep::for_stages(issue, count, stages))
    }

    /// Returns one checked boundary per contraction slice in issue order.
    pub(crate) fn steps(&self) -> &[WgmmaStep] {
        &self.steps
    }
}

impl Display for WgmmaOrder {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        let mut separator = "";
        for (index, step) in self.steps.iter().enumerate() {
            if *step == WgmmaStep::Issue {
                continue;
            }

            write!(formatter, "{separator}commit after issue {index}")?;

            if let WgmmaStep::CommitAndWait(remaining) = step {
                write!(formatter, ", wait({remaining})")?;
            }

            separator = ", ";
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::DataType;

    use crate::kernels::gpu::tests::wgmma_accumulate_definition;

    use super::*;

    /// Builds an order for a product with two issues.
    fn order(build: impl FnOnce(&mut WgmmaGroups<'_>) -> Result<(), Error>) -> Result<WgmmaOrder, Error> {
        let definition = wgmma_accumulate_definition(64, [DataType::BF16; 2]);
        let work = LoopWork::new(&definition.verify().unwrap()).unwrap();
        WgmmaOrder::new(&work.entry().product(0).unwrap(), build)
    }

    /// Checks the cause of an invalid group. Every error names the only product.
    #[track_caller]
    fn assert_invalid(build: impl FnOnce(&mut WgmmaGroups<'_>) -> Result<(), Error>, expected: &str) {
        let Err(Error::Instruction { source, .. }) = order(build) else { panic!("expected a located error") };
        let Error::Invalid { message } = *source else { panic!("expected an invalid group") };
        assert_eq!(message, expected);
    }

    #[test]
    fn test_wgmma_groups_issue() {
        assert_invalid(|groups| (0..3).try_for_each(|_| groups.issue()), "WGMMA issue exceeds the contraction");
    }

    #[test]
    fn test_wgmma_groups_commit() {
        assert_invalid(|groups| groups.commit(), "a WGMMA commit requires at least one new issue");
    }

    #[test]
    fn test_wgmma_groups_wait() {
        assert_invalid(|groups| groups.wait(0), "a WGMMA wait must complete at least one committed group");
        assert_invalid(
            |groups| {
                groups.issue()?;
                groups.commit()?;
                groups.issue()?;
                groups.wait(0)
            },
            "commit all WGMMA issues before waiting",
        );
    }

    #[test]
    fn test_wgmma_order_new() {
        assert_invalid(|groups| groups.issue(), "WGMMA issues must cover the whole contraction");
        assert_invalid(
            |groups| {
                for _ in 0..2 {
                    groups.issue()?;
                    groups.commit()?;
                }
                groups.wait(1)
            },
            "commit and wait for all WGMMA groups before using the result",
        );
    }

    #[test]
    fn test_wgmma_order_matches_stages() {
        let separate = order(|groups| {
            groups.issue()?;
            groups.commit()?;
            groups.issue()?;
            groups.commit()?;
            groups.wait(0)
        })
        .unwrap();
        assert_eq!([1, 2, 3].map(|stages| separate.matches_stages(stages)), [false, true, true]);

        let together = order(|groups| {
            groups.issue()?;
            groups.issue()?;
            groups.commit()?;
            groups.wait(0)
        })
        .unwrap();
        assert_eq!([1, 2, 3].map(|stages| together.matches_stages(stages)), [false; 3]);
    }
}
