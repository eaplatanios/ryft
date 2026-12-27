//! Selects a loop implementation without changing the arithmetic of a verified kernel.
//!
//! By default [`LoopSchedule::Auto`] chooses the first compatible implementation without running the kernel.
//! With [`Mma::Tmem`](super::Mma::Tmem), it tries [`SplitProducts`](ProductSchedule::SplitProducts),
//! [`WholeProducts`](ProductSchedule::WholeProducts) and [`SingleBlock`](ProductSchedule::SingleBlock) before [ordinary
//! lowering](LoopSchedule::Ordinary). Both two-block implementations need a loop with two projections, two running sums
//! and a reduction. Splitting products also requires zero initial sums. A single block can pipeline a projection and an
//! update without the reduction.
//!
//! Use [`Options::with_loop_schedule`](super::Options::with_loop_schedule) to require a
//! [division of work](LoopSchedule::Products). Leave the [launch](super::Launch) unspecified to let the compiler size
//! the blocks and cluster. [`Options::with_launch`](super::Options::with_launch) pins both dimensions independently of
//! the schedule. A pin restricts automatic selection and must agree with any launch recorded during
//! [explicit tracing](super::ExplicitKernel::trace).
//!
//! The [compiler report](ryft_kernels::KernelCompiler::report) records the selected implementation or the reason for
//! rejection under `loop_schedule`. If a preferred implementation exceeds the scratch budget, automatic selection can
//! try another. A required schedule cannot switch families. The host interpreter evaluates the kernel's operations in
//! program order.
//!
//! # Explicit Schedules
//!
//! An author selects instructions of the verified kernel through [`LoopWork`] and records choices for them in a
//! [`Schedule`]. The handles borrow the index. The schedule owns only instruction positions and a digest of the kernel,
//! which admission compares with the kernel it compiles.
//!
//! ```text
//! ┌──────────────────┐  `LoopWork::new`  ┌────────────┐ `entry()`, …   ┌────────────────────────┐
//! │ `VerifiedKernel` │ ────────────────▶ │ `LoopWork` │ ─────────────▶ │ `WorkLoad`, `WorkRow`, │
//! └────────┬─────────┘                   └─────┬──────┘                │ `WorkProduct`, …       │
//!          │                                   │                       └──────────┬─────────────┘
//!          │                                   │ kernel digest      selected work │
//!          │                                   ▼                                  ▼
//!          │                        ┌───────────────────────────────────────────────────────────┐
//!          │                        │ `Schedule` records instruction positions and choices.     │
//!          │                        └─────────────────────────┬─────────────────────────────────┘
//!          │                                                  │ `LoopSchedule::Explicit`
//!          ▼                                                  ▼ `Options::with_loop_schedule`
//! ┌─────────────────────────────────────────────────────────────────────────────────────────────┐
//! │ `Compiler` checks the schedule against the kernel before lowering it to MLIR.               │
//! └─────────────────────────────────────────────────────────────────────────────────────────────┘
//! ```
//!
//! The constructor selects the family. Each product schedule replaces the complete entry loop. An ordinary schedule
//! can assign [warp roles](Schedule::with_rows) within a block or keep the default participants of each instruction.
//!
//!   | Constructor         | Order of the work                    | Pins                                        |
//!   | ------------------- | ------------------------------------ | ------------------------------------------- |
//!   | [`ordinary`]        | [`ProductGroups`], [`WgmmaGroups`]   | [`SharedOffset`]                            |
//!   | [`single_block`]    | [`Pipeline`]                         | [`SharedOffset`]                            |
//!   | [`whole_products`]  | [`IndependentOrder`]                 | [`SharedOffset`], [`TensorColumn`]          |
//!   | [`split_products`]  | [`CollectiveOrder`], [`MatrixOrder`] | [`CollectivePlacement`], [`PipelineOffset`] |
//!
//! [`ordinary`]: Schedule::ordinary
//! [`single_block`]: Schedule::single_block
//! [`whole_products`]: Schedule::whole_products
//! [`split_products`]: Schedule::split_products
//!
//! # Module Map
//!
//!   | Module         | Contents                                                                           |
//!   | -------------- | ---------------------------------------------------------------------------------- |
//!   | `work`         | [`LoopWork`] and its handles, which name the instructions of one kernel            |
//!   | `explicit`     | [`Schedule`], the builders of its ordinary choices and their admission             |
//!   | `groups`       | Order of the products and stores in one ordinary loop                              |
//!   | `wgmma`        | Commit groups of one Hopper warpgroup product                                      |
//!   | `pipelines`    | Order and layout of the single-block product schedule                              |
//!   | `independent`  | Order and layout of the schedule that gives each block whole products              |
//!   | `collectives`  | Roles, transfers and handoffs of the schedule that divides every product           |
//!   | `issues`       | Matrix instructions of the collective schedule                                     |
//!   | `placement`    | Typed offsets, tensor memory columns, warp joins and completion barriers           |

use std::num::NonZeroUsize;

use ryft_core::InstructionId;

use crate::kernels::gpu::scheduling::explicit::{Assignment, CollectiveChoices, OrdinaryChoices};
use crate::kernels::gpu::scheduling::pipelines::PipelineOrder;

pub(super) mod collectives;
pub(super) mod explicit;
pub(super) mod independent;
pub(super) mod pipelines;
pub(super) mod placement;
pub(super) mod wgmma;
pub(super) mod work;

mod groups;
mod issues;

pub use collectives::{CollectiveOrder, CollectiveStep, CopyWait, ProjectionCopyOrder};
pub use explicit::{Copies, RowPublication, Schedule, WarpRoles};
pub use groups::ProductGroups;
pub use independent::{IndependentBlocks, IndependentOrder};
pub use issues::{MatrixIssuer, MatrixOrder};
pub use pipelines::Pipeline;
pub use placement::{
    BarrierOffset, CollectivePins, CollectivePlacement, Completion, JoinIndex, PipelineOffset, SharedOffset,
    TensorColumn, TensorView, WarpJoin,
};
pub use wgmma::WgmmaGroups;
pub use work::{
    LoopWork, WorkCarry, WorkLoad, WorkLoop, WorkProduct, WorkRegion, WorkRow, WorkStore, WorkUpdate, WorkValue,
};

/// Requested implementation of the loops of one kernel.
///
/// The three product schedules require [`Mma::Tmem`](super::Mma::Tmem). They replace the entry loop or chain of loops
/// together with its initial values and final stores. An incompatible request fails admission before MLIR construction.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum LoopSchedule {
    /// Lets the compiler choose among compatible product schedules and ordinary lowering.
    #[default]
    Auto,

    /// Keeps ordinary matrix instruction selection and copy pipelines, disabling specialized product schedules.
    Ordinary,

    /// Requires the given division of matrix products among blocks.
    Products(ProductSchedule),

    /// Applies the choices that a [`Schedule`] records for this exact kernel.
    Explicit(Schedule),
}

impl LoopSchedule {
    /// Describes a failed request without dumping the source digest and every selected instruction.
    pub(super) fn description(&self) -> String {
        match self {
            Self::Explicit(schedule) => format!("Explicit({:?})", schedule.family()),
            schedule => format!("{schedule:?}"),
        }
    }

    /// Returns the choices added to an ordinary schedule, or [`None`] for a named schedule or a product schedule.
    pub(super) fn ordinary_choices(&self) -> Option<&OrdinaryChoices> {
        match self.assignment()? {
            Assignment::Ordinary(choices) => Some(choices),
            Assignment::Pipeline(_) | Assignment::Independent(_) | Assignment::Collective(_) => None,
        }
    }

    /// Returns the choices of an explicit collective.
    pub(super) fn collective_choices(&self) -> Option<&CollectiveChoices> {
        match self.assignment()? {
            Assignment::Collective(choices) => Some(choices),
            Assignment::Ordinary(_) | Assignment::Pipeline(_) | Assignment::Independent(_) => None,
        }
    }

    /// Returns the requested order of both blocks of an independent product loop.
    fn independent_order(&self) -> Option<&IndependentOrder> {
        match self.assignment()? {
            Assignment::Independent(order) => Some(order),
            Assignment::Ordinary(_) | Assignment::Pipeline(_) | Assignment::Collective(_) => None,
        }
    }

    /// Returns the requested issue order of a single-block product loop.
    pub(super) fn pipeline_order(&self, id: InstructionId) -> Option<PipelineOrder> {
        match self.assignment()? {
            Assignment::Pipeline(orders) => orders.get(&id).copied(),
            Assignment::Ordinary(_) | Assignment::Independent(_) | Assignment::Collective(_) => None,
        }
    }

    /// Returns the exact depth required for the loads of one loop. A kernel default can still apply to other loops.
    pub(super) fn copy_stages(&self, instruction: InstructionId) -> Option<NonZeroUsize> {
        self.ordinary_choices()?.copy_stages(instruction)
    }

    /// Returns the resolved request of an explicit schedule.
    fn assignment(&self) -> Option<&Assignment> {
        match self {
            Self::Explicit(schedule) => Some(schedule.assignment()),
            Self::Auto | Self::Ordinary | Self::Products(_) => None,
        }
    }
}

impl From<Schedule> for LoopSchedule {
    fn from(schedule: Schedule) -> Self {
        Self::Explicit(schedule)
    }
}

/// How the blocks of one cluster share the work of a product loop. [`LoopSchedule::Products`] selects the division
/// of work and leaves the launch and issue order to the compiler. Use a [`Schedule`] to specify the order as well.
///
/// For example, consider a projection `P` and an update `U` in the loop. Subscripts denote portions of a result.
///
/// ```text
///                   Block 0      Block 1
/// SingleBlock       P, U            —
/// WholeProducts     P               U
/// SplitProducts     P₀, U₀       P₁, U₁
/// ```
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ProductSchedule {
    /// Overlap copies and matrix instructions within a single block.
    SingleBlock,

    /// Assign each complete product to one block and exchange intermediate results between blocks.
    WholeProducts,

    /// Have the blocks cooperate on every product, with each block computing part of its output.
    SplitProducts,
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use crate::kernels::gpu::tests::projection_definition;

    use super::*;

    /// Indexes a loop with two loads, a projection and the update of a running sum.
    fn projection_work() -> LoopWork {
        LoopWork::new(&projection_definition::<1, 32, 1>(32, 32).verify().unwrap()).unwrap()
    }

    /// Requests the library order of a collective for the loop of [`projection_work`].
    fn collective(work: &LoopWork) -> Schedule {
        let step = work.entry().only_loop().unwrap();
        Schedule::split_products(&step, RowPublication::Together, CollectivePlacement::default()).unwrap()
    }

    /// Requests a single-block pipeline that issues the projection before the update.
    fn pipeline(work: &LoopWork) -> Schedule {
        let body = work.entry().only_loop().unwrap().body();
        Schedule::single_block(work, |pipeline| {
            pipeline.project(&body.product(0)?)?;
            pipeline.update(&body.product(1)?)
        })
        .unwrap()
    }

    #[test]
    fn test_loop_schedule_description() {
        let work = projection_work();
        assert_eq!(LoopSchedule::default().description(), "Auto");
        assert_eq!(LoopSchedule::Ordinary.description(), "Ordinary");
        assert_eq!(LoopSchedule::Products(ProductSchedule::SingleBlock).description(), "Products(SingleBlock)");
        assert_eq!(LoopSchedule::Products(ProductSchedule::WholeProducts).description(), "Products(WholeProducts)");
        assert_eq!(LoopSchedule::Products(ProductSchedule::SplitProducts).description(), "Products(SplitProducts)");
        assert_eq!(LoopSchedule::from(Schedule::ordinary(&work)).description(), "Explicit(Ordinary)");
        assert_eq!(LoopSchedule::from(pipeline(&work)).description(), "Explicit(Products(SingleBlock))");
        assert_eq!(LoopSchedule::from(collective(&work)).description(), "Explicit(Products(SplitProducts))");
    }

    #[test]
    fn test_loop_schedule_ordinary_choices() {
        let work = projection_work();
        assert_eq!(LoopSchedule::Auto.ordinary_choices(), None);
        assert_eq!(LoopSchedule::Ordinary.ordinary_choices(), None);
        assert_eq!(LoopSchedule::from(pipeline(&work)).ordinary_choices(), None);
        assert_eq!(LoopSchedule::from(collective(&work)).ordinary_choices(), None);
        assert_eq!(LoopSchedule::from(Schedule::ordinary(&work)).ordinary_choices(), Some(&OrdinaryChoices::default()));
    }

    #[test]
    fn test_loop_schedule_collective_choices() {
        let work = projection_work();
        assert_eq!(LoopSchedule::Products(ProductSchedule::SplitProducts).collective_choices(), None);
        assert_eq!(LoopSchedule::from(Schedule::ordinary(&work)).collective_choices(), None);
        assert_eq!(LoopSchedule::from(pipeline(&work)).collective_choices(), None);

        let requested = LoopSchedule::from(collective(&work));
        let choices = requested.collective_choices().unwrap();
        assert_eq!(choices.publication(), RowPublication::Together);
        assert_eq!(choices.placement(), CollectivePlacement::default());
        assert!(choices.verify());
        assert_eq!(choices.order(), None);
        assert_eq!(choices.matrix_order(), None);
        assert_eq!(choices.slots(), []);
        assert_eq!(choices.copy_orders(), []);
    }

    #[test]
    fn test_loop_schedule_independent_order() {
        let work = projection_work();
        assert_eq!(LoopSchedule::Products(ProductSchedule::WholeProducts).independent_order(), None);
        assert_eq!(LoopSchedule::from(Schedule::ordinary(&work)).independent_order(), None);
        assert_eq!(LoopSchedule::from(pipeline(&work)).independent_order(), None);
        assert_eq!(LoopSchedule::from(collective(&work)).independent_order(), None);
    }

    #[test]
    fn test_loop_schedule_pipeline_order() {
        let work = projection_work();
        let step = work.entry().only_loop().unwrap();
        let product = step.body().product(0).unwrap();
        assert_eq!(LoopSchedule::Products(ProductSchedule::SingleBlock).pipeline_order(step.instruction()), None);
        assert_eq!(LoopSchedule::from(Schedule::ordinary(&work)).pipeline_order(step.instruction()), None);
        assert_eq!(LoopSchedule::from(collective(&work)).pipeline_order(step.instruction()), None);

        // The request records one order for each loop and none for the instructions inside it.
        let requested = LoopSchedule::from(pipeline(&work));
        assert!(requested.pipeline_order(step.instruction()).is_some());
        assert_eq!(requested.pipeline_order(product.instruction()), None);
    }

    #[test]
    fn test_loop_schedule_copy_stages() {
        let work = projection_work();
        let step = work.entry().only_loop().unwrap();
        let load = step.body().load(0).unwrap();
        let schedule = Schedule::ordinary(&work).with_copies(|copies| copies.stage(&load, 2, None)).unwrap();
        let requested = LoopSchedule::from(schedule);
        assert_eq!(requested.copy_stages(step.instruction()), NonZeroUsize::new(2));
        assert_eq!(requested.copy_stages(load.instruction()), None);
        assert_eq!(LoopSchedule::Ordinary.copy_stages(step.instruction()), None);
        assert_eq!(LoopSchedule::from(collective(&work)).copy_stages(step.instruction()), None);
    }

    #[test]
    fn test_loop_schedule_from_schedule() {
        let schedule = Schedule::ordinary(&projection_work());
        assert_eq!(LoopSchedule::from(schedule.clone()), LoopSchedule::Explicit(schedule));
    }
}
