//! Selects a loop implementation without changing the arithmetic of a verified kernel.
//!
//! Set [`Options::with_loop_schedule`](super::Options::with_loop_schedule) on the compiler binding for the kernel.
//! [`LoopSchedule::Auto`] lets the compiler choose. A named product schedule requires the corresponding launch
//! configuration and a match for the complete chain of products. Check the `loop_schedule` setting in the
//! [compiler report](ryft_kernels::KernelCompiler::report) for the selected family or the reason for rejection.
//!
//! The target controls the launch. A request never changes the number of blocks or threads. The kernel defines its
//! loads, arithmetic, rounding and effects. The host interpreter evaluates these operations in program order.
//!
//! # Explicit Schedules
//!
//! An author selects instructions of the verified kernel through [`LoopWork`] and records choices for them in a
//! [`Schedule`]. The handles borrow the index. The schedule owns only instruction positions and a digest of the kernel,
//! which admission compares with the kernel it compiles.
//!
//! ```text
//!  ┌─────────────────┐  LoopWork::new  ┌─────────────────────┐  entry, body, load, …  ┌───────────────────────────┐
//!  │ verified kernel │ ──────────────▶ │ `LoopWork`          │ ─────────────────────▶ │ handles: `WorkLoad`,      │
//!  └────────┬────────┘                 │ index of the kernel │                        │ `WorkProduct`, `WorkRow`… │
//!           │                          └──────────┬──────────┘                        └─────────────┬─────────────┘
//!           │                                     │ digest of the kernel                            │ selected work
//!           │                                     ▼                                                 ▼
//!           │                          ┌──────────────────────────────────────────────────────────────────────────┐
//!           │                          │ `Schedule`: one constructor per family and `with_*` for further choices  │
//!           │                          └──────────────────────────────────┬───────────────────────────────────────┘
//!           │                                                             │ `LoopSchedule::Explicit`
//!           ▼                                                             ▼ `Options::with_loop_schedule`
//!  ┌──────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
//!  │ `Compiler`: `report` names the applied choices, `admit` rejects unsafe ones, `compile` emits the kernel      │
//!  └──────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
//! ```
//!
//! The constructor selects the family. An ordinary schedule keeps the launch of the target. Each product schedule
//! requires the number of blocks and threads per block shown here and replaces the complete entry loop.
//!
//!   | Family        | Launch  | Order of the work                    | Pins                                        |
//!   | ------------- | ------- | ------------------------------------ | ------------------------------------------- |
//!   | [Ordinary]    | Any     | [`ProductGroups`], [`WgmmaGroups`]   | [`SharedOffset`]                            |
//!   | [Pipeline]    | 1 × 192 | [`Pipeline`]                         | [`SharedOffset`]                            |
//!   | [Independent] | 2 × 128 | [`IndependentOrder`]                 | [`SharedOffset`], [`TensorColumn`]          |
//!   | [Collective]  | 2 × 448 | [`CollectiveOrder`], [`MatrixOrder`] | [`CollectivePlacement`], [`PipelineOffset`] |
//!
//! [Ordinary]: Schedule::ordinary
//! [Pipeline]: Schedule::pipeline
//! [Independent]: Schedule::independent
//! [Collective]: Schedule::collective
//!
//! # Module Map
//!
//!   | Module         | Contents                                                                           |
//!   | -------------- | ---------------------------------------------------------------------------------- |
//!   | `work`         | [`LoopWork`] and its handles, which name the instructions of one kernel            |
//!   | `explicit`     | [`Schedule`], the builders of its ordinary choices and their admission             |
//!   | `groups`       | Order of the products and stores in one ordinary loop                              |
//!   | `wgmma`        | Commit groups of one Hopper warpgroup product                                      |
//!   | `pipeline`     | Order and layout of the single-block product schedule                              |
//!   | `independent`  | Order and layout of the schedule that gives each block whole products              |
//!   | `collective`   | Roles, transfers and handoffs of the schedule that divides every product           |
//!   | `issue`        | Matrix instructions of the collective schedule                                     |
//!   | `placement`    | Typed offsets, tensor memory columns, warp joins and completion barriers           |
//!   | `dependencies` | Producers of each value in a region                                                |

use std::num::NonZeroUsize;

use ryft_core::InstructionId;

use crate::kernels::gpu::scheduling::explicit::{Assignment, CollectiveChoices, OrdinaryChoices};
use crate::kernels::gpu::scheduling::pipelines::PipelineOrder;

pub(super) mod collectives;
pub(super) mod dependencies;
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
    /// Selects a product schedule when possible and keeps ordinary lowering available on a miss.
    #[default]
    Auto,

    /// Keeps ordinary matrix instruction selection and copy pipelines, disabling specialized product schedules.
    Ordinary,

    /// Requires one block of 192 threads with separate warps for copies and matrix instructions.
    ProductPipeline,

    /// Requires two blocks of 128 threads. One computes the projections and reduction and the other updates both sums.
    Independent,

    /// Requires two blocks of 448 threads. Each block contributes 64 rows to every product.
    Collective,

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
            Self::Auto | Self::Ordinary | Self::ProductPipeline | Self::Independent | Self::Collective => None,
        }
    }
}

impl From<Schedule> for LoopSchedule {
    fn from(schedule: Schedule) -> Self {
        Self::Explicit(schedule)
    }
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
        Schedule::collective(&step, RowPublication::Together, CollectivePlacement::default()).unwrap()
    }

    /// Requests a single-block pipeline that issues the projection before the update.
    fn pipeline(work: &LoopWork) -> Schedule {
        let body = work.entry().only_loop().unwrap().body();
        Schedule::pipeline(work, |pipeline| {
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
        assert_eq!(LoopSchedule::ProductPipeline.description(), "ProductPipeline");
        assert_eq!(LoopSchedule::Independent.description(), "Independent");
        assert_eq!(LoopSchedule::Collective.description(), "Collective");
        assert_eq!(LoopSchedule::from(Schedule::ordinary(&work)).description(), "Explicit(Ordinary)");
        assert_eq!(LoopSchedule::from(pipeline(&work)).description(), "Explicit(ProductPipeline)");
        assert_eq!(LoopSchedule::from(collective(&work)).description(), "Explicit(Collective)");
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
        assert_eq!(LoopSchedule::Collective.collective_choices(), None);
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
        assert_eq!(LoopSchedule::Independent.independent_order(), None);
        assert_eq!(LoopSchedule::from(Schedule::ordinary(&work)).independent_order(), None);
        assert_eq!(LoopSchedule::from(pipeline(&work)).independent_order(), None);
        assert_eq!(LoopSchedule::from(collective(&work)).independent_order(), None);
    }

    #[test]
    fn test_loop_schedule_pipeline_order() {
        let work = projection_work();
        let step = work.entry().only_loop().unwrap();
        let product = step.body().product(0).unwrap();
        assert_eq!(LoopSchedule::ProductPipeline.pipeline_order(step.instruction()), None);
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
