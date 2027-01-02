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
//!   | Constructor        | Order of the work                      | Pins                               |
//!   | ------------------ | -------------------------------------- | ---------------------------------- |
//!   | [`ordinary`]       | [`ProductGroups`], [`WgmmaGroups`]     | [`SharedOffset`]                   |
//!   | [`single_block`]   | [`SingleBlockProducts`]                | [`SharedOffset`]                   |
//!   | [`whole_products`] | [`WholeProductOrder`]                  | [`SharedOffset`], [`TensorColumn`] |
//!   | [`split_products`] | [`SplitProductOrder`], [`MatrixOrder`] | [`SplitProductPlacement`]          |
//!
//! A split-product schedule can also pin the slot of each projection with a [`SplitProductOffset`].
//!
//! [`ordinary`]: Schedule::ordinary
//! [`single_block`]: Schedule::single_block
//! [`whole_products`]: Schedule::whole_products
//! [`split_products`]: Schedule::split_products
//!
//! # Module Map
//!
//!   | Module           | Contents                                                                 |
//!   | ---------------- | ------------------------------------------------------------------------ |
//!   | `work`           | [`LoopWork`] and its handles, which name the instructions of one kernel  |
//!   | `explicit`       | [`Schedule`], the builders of its ordinary choices and their admission   |
//!   | `groups`         | Order of the products and stores in one ordinary loop                    |
//!   | `wgmma`          | Commit groups of one Hopper warpgroup product                            |
//!   | `single_block`   | Order and layout of the single-block product schedule                    |
//!   | `whole_products` | Order and layout of the schedule that gives each block whole products    |
//!   | `split_products` | Roles, transfers and handoffs of the schedule that divides every product |
//!   | `issues`         | Matrix instructions of the split-product schedule                        |
//!   | `placement`      | Typed offsets, tensor memory columns, warp joins and completion barriers |

use std::num::NonZeroUsize;

use ryft_core::InstructionId;

use crate::kernels::gpu::scheduling::explicit::{Assignment, OrdinaryChoices, SplitProductChoices};
use crate::kernels::gpu::scheduling::single_block::SingleBlockOrder;
use crate::kernels::gpu::scheduling::split_products::SPLIT_PRODUCT_THREADS;
use crate::kernels::gpu::scheduling::whole_products::WHOLE_PRODUCT_THREADS;
use crate::kernels::gpu::{Error, Launch, SPECIALIZED_THREADS};

pub(super) mod explicit;
pub(super) mod placement;
pub(super) mod roles;
pub(super) mod single_block;
pub(super) mod split_products;
pub(super) mod wgmma;
pub(super) mod whole_products;
pub(super) mod work;

mod groups;
mod issues;
mod program;

pub use explicit::{Copies, RowPublication, Schedule, WarpRoles};
pub use groups::ProductGroups;
pub use issues::{MatrixIssuer, MatrixOrder};
pub use placement::{
    BarrierOffset, Completion, JoinIndex, SharedOffset, SplitProductOffset, SplitProductPins, SplitProductPlacement,
    TensorColumn, TensorView, WarpJoin,
};
pub use program::{WarpPhase, WarpProgram};
pub use roles::{WarpAssignments, WarpLayout, WarpRole};
pub use single_block::SingleBlockProducts;
pub use split_products::{CopyWait, ProjectionCopyOrder, SplitProductOrder, SplitProductStep};
pub use wgmma::WgmmaGroups;
pub use whole_products::{WholeProductBlocks, WholeProductOrder};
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
    /// Whether a grid claim lets roles advance without draining the entire block.
    pub(crate) fn independent_progress(&self) -> bool {
        matches!(self, Self::Explicit(schedule) if schedule.independent_progress())
    }

    /// Whether the copy issuer keeps the input ring live across successful claims.
    pub(crate) fn continuous_inputs(&self) -> bool {
        matches!(self, Self::Explicit(schedule) if schedule.continuous_inputs())
    }

    /// Describes a failed request without dumping the source digest and every selected instruction.
    pub(super) fn description(&self) -> String {
        match self {
            Self::Explicit(schedule) if schedule.independent_progress() => {
                let inputs = if schedule.continuous_inputs() { ", continuous inputs" } else { "" };
                let outputs = if schedule.output_panel_releases() { ", output panel releases" } else { "" };
                format!("Explicit({:?}, independent progress{inputs}{outputs})", schedule.family())
            }
            Self::Explicit(schedule) => format!("Explicit({:?})", schedule.family()),
            schedule => format!("{schedule:?}"),
        }
    }

    /// Returns the choices added to an ordinary schedule, or [`None`] for a named schedule or a product schedule.
    pub(super) fn ordinary_choices(&self) -> Option<&OrdinaryChoices> {
        match self.assignment()? {
            Assignment::Ordinary(choices) => Some(choices),
            Assignment::SingleBlock(_) | Assignment::WholeProducts(_) | Assignment::SplitProducts(_) => None,
        }
    }

    /// Returns the choices of an explicit split-product schedule.
    pub(super) fn split_product_choices(&self) -> Option<&SplitProductChoices> {
        match self.assignment()? {
            Assignment::SplitProducts(choices) => Some(choices),
            Assignment::Ordinary(_) | Assignment::SingleBlock(_) | Assignment::WholeProducts(_) => None,
        }
    }

    /// Returns the requested order of both blocks of a whole-product loop.
    fn whole_product_order(&self) -> Option<&WholeProductOrder> {
        match self.assignment()? {
            Assignment::WholeProducts(order) => Some(order),
            Assignment::Ordinary(_) | Assignment::SingleBlock(_) | Assignment::SplitProducts(_) => None,
        }
    }

    /// Returns the requested issue order of a single-block product loop.
    pub(super) fn single_block_order(&self, id: InstructionId) -> Option<SingleBlockOrder> {
        match self.assignment()? {
            Assignment::SingleBlock(orders) => orders.get(&id).copied(),
            Assignment::Ordinary(_) | Assignment::WholeProducts(_) | Assignment::SplitProducts(_) => None,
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

impl ProductSchedule {
    /// Derives the launch from the participating warps of the current implementation.
    pub(crate) fn launch(self) -> Result<Launch, Error> {
        match self {
            Self::SingleBlock => Launch::new(SPECIALIZED_THREADS),
            Self::WholeProducts => Launch::new(WHOLE_PRODUCT_THREADS)?.with_blocks_per_cluster(2),
            Self::SplitProducts => Launch::new(SPLIT_PRODUCT_THREADS)?.with_blocks_per_cluster(2),
        }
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

    /// Requests the library order of a split-product schedule for the loop of [`projection_work`].
    fn split_products(work: &LoopWork) -> Schedule {
        let step = work.entry().only_loop().unwrap();
        Schedule::split_products(&step, RowPublication::Together, SplitProductPlacement::default()).unwrap()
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
        assert_eq!(LoopSchedule::from(split_products(&work)).description(), "Explicit(Products(SplitProducts))");
    }

    #[test]
    fn test_loop_schedule_ordinary_choices() {
        let work = projection_work();
        assert_eq!(LoopSchedule::Auto.ordinary_choices(), None);
        assert_eq!(LoopSchedule::Ordinary.ordinary_choices(), None);
        assert_eq!(LoopSchedule::from(pipeline(&work)).ordinary_choices(), None);
        assert_eq!(LoopSchedule::from(split_products(&work)).ordinary_choices(), None);
        assert_eq!(LoopSchedule::from(Schedule::ordinary(&work)).ordinary_choices(), Some(&OrdinaryChoices::default()));
    }

    #[test]
    fn test_loop_schedule_split_product_choices() {
        let work = projection_work();
        assert_eq!(LoopSchedule::Products(ProductSchedule::SplitProducts).split_product_choices(), None);
        assert_eq!(LoopSchedule::from(Schedule::ordinary(&work)).split_product_choices(), None);
        assert_eq!(LoopSchedule::from(pipeline(&work)).split_product_choices(), None);

        let requested = LoopSchedule::from(split_products(&work));
        let choices = requested.split_product_choices().unwrap();
        assert_eq!(choices.publication(), RowPublication::Together);
        assert_eq!(choices.placement(), SplitProductPlacement::default());
        assert!(choices.verify());
        assert_eq!(choices.order(), None);
        assert_eq!(choices.matrix_order(), None);
        assert_eq!(choices.slots(), []);
        assert_eq!(choices.copy_orders(), []);
    }

    #[test]
    fn test_loop_schedule_whole_product_order() {
        let work = projection_work();
        assert_eq!(LoopSchedule::Products(ProductSchedule::WholeProducts).whole_product_order(), None);
        assert_eq!(LoopSchedule::from(Schedule::ordinary(&work)).whole_product_order(), None);
        assert_eq!(LoopSchedule::from(pipeline(&work)).whole_product_order(), None);
        assert_eq!(LoopSchedule::from(split_products(&work)).whole_product_order(), None);
    }

    #[test]
    fn test_loop_schedule_single_block_order() {
        let work = projection_work();
        let step = work.entry().only_loop().unwrap();
        let product = step.body().product(0).unwrap();
        assert_eq!(LoopSchedule::Products(ProductSchedule::SingleBlock).single_block_order(step.instruction()), None);
        assert_eq!(LoopSchedule::from(Schedule::ordinary(&work)).single_block_order(step.instruction()), None);
        assert_eq!(LoopSchedule::from(split_products(&work)).single_block_order(step.instruction()), None);

        // The request records one order for each loop and none for the instructions inside it.
        let requested = LoopSchedule::from(pipeline(&work));
        assert!(requested.single_block_order(step.instruction()).is_some());
        assert_eq!(requested.single_block_order(product.instruction()), None);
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
        assert_eq!(LoopSchedule::from(split_products(&work)).copy_stages(step.instruction()), None);
    }

    #[test]
    fn test_loop_schedule_from_schedule() {
        let schedule = Schedule::ordinary(&projection_work());
        assert_eq!(LoopSchedule::from(schedule.clone()), LoopSchedule::Explicit(schedule));
    }
}
