//! Product pipelines that divide one loop with five matrix products between the two blocks of a cluster.
//!
//! The loop computes two projections, combines their rows into two transformed matrices, updates one running sum with
//! each of them and adds a third product to a tile of global memory. The third product reads the transpose of the first
//! transformed matrix. Let `M` be the number of rows in a projection and `N` the number of channels. The projections
//! `U` and `V` and their transformed rows `W` and `Z` have shape `[M, 128]`. The invariant inputs `A`, `B` and `F` and
//! sums `P` and `Q` have shape `[M, N]`. The changing inputs `X`, `Y`, `R` and `S` and the reduction `D` have shape
//! `[128, N]`.
//!
//! ```text
//!   U = A · Xᵀ ──┐                       ┌──▶ P += W · R      sum that shares `W`
//!                ├──▶ W, Z = rows(U, V) ─┼──▶ Q += Z · S      other sum
//!   V = B · Yᵀ ──┘                       └──▶ D  = Wᵀ · F     added to a global tile
//! ```
//!
//! `A`, `B` and `F` stay the same across iterations. Each iteration loads new tiles for `X`, `Y`, `R` and `S`. Both
//! blocks need the transformed rows, so the schedules below differ mainly in who computes them and how they cross
//! between the blocks.
//!
//! # Schedules
//!
//! Each [product schedule](ProductSchedule) determines the warps that participate in a block. The data type is that
//! of `W` and `Z` before any block quantization.
//!
//!   | Schedule        | Threads per block | `W` and `Z` | Projections                             | `N`           |
//!   | --------------- | ----------------- | ----------- | --------------------------------------- | ------------- |
//!   | `WholeProducts` | 128               | `BF16`      | Ordinary                                | 128, 256      |
//!   | `SplitProducts` | 448               | `BF16`      | Ordinary                                | 128, 256, 512 |
//!   | `SplitProducts` | 448               | `F8E4M3FN`  | Ordinary, or one of them block-scaled   | 128, 256, 512 |
//!   | `SplitProducts` | 448               | `F32`       | Block-scaled, as are the other products | 256, 512      |
//!
//! In the _whole-product_ schedule each block issues whole products. The first block computes both projections and `D`
//! while its peer updates both sums. In the _split-product_ schedule each block contributes half the rows of every
//! product. All schedules support `M = 128`. Dense `BF16` split products with `N = 128` also support `M = 256` when the
//! first projection alone supplies the rows of `Z`. The [`split_products`] module describes that division and its
//! synchronization.
//!
//! # Kernel Shape
//!
//! [`DualProducts::new`] recognizes a kernel only if all of the following hold:
//!
//!   - The entry region has no outputs, every grid axis is parallel and no instruction has an ordered assertion.
//!   - The first loop of the entry region counts up from zero to a non-zero constant bound, optionally shortened by an
//!     invariant runtime limit. The stage count that the loop or else the kernel schedule requests, if any, must be
//!     two.
//!   - The instructions before the loop are read-only and have no nested regions. The ones that remain after this
//!     module takes over the matrix reads do not depend on those matrices.
//!   - The loop body has exactly five products, one additive tile store and otherwise only read-only instructions. A
//!     split-product body can also quantize `W`, `Z` and `Wᵀ` to `MXFP8`. The store updates complete, aligned
//!     `[128, N]` tiles of an `F32` parameter. Only the two terminal sums described below can add atomic accesses.
//!   - Apart from the counter, the only loop carries that change are the two sums. Each adds one product, and exactly
//!     one of these products shares its left-hand side input with `D`. The split-product schedule also requires both
//!     sums to start at zero.
//!   - With `BF16` rows, `X` is the same tile as `R`, `Y` is the same tile as `S` and `F` is the same matrix as `A`. In
//!     addition, `A` differs from `B` and `R` differs from `S`.
//!   - The row computation uses only operations that [`Rows`] supports and never reads the sums. Its other inputs are
//!     scalars, invariant values with one element per projection row and tiles that hold one 32-bit value per row of
//!     the reduction.
//!   - After the loop, each sum is stored with an optional constant multiplier and conversion. A dense split
//!     loop with a contiguous reduction can instead add both sums to independent full-width parameters. The
//!     layout in [`accumulation`] encodes each group of four neighboring columns. Nothing else follows.
//!   - The kernel arguments have room for all required tensor maps. Contiguous reductions need no descriptor.
//!
//! # Compiler Phases
//!
//! During planning, [`Plan::new`] tries the two-block schedules allowed by the kernel's matrix policy and any launch
//! or schedule request. Both schedules analyze the same entry loop and share its index of producers. When the loop
//! matches, [`DualProducts::assign`] replaces the storage of the plan.
//!
//! During emission, the host entry point builds one tensor map for each of the [`DualProducts::matrices`] and one for
//! the [`DualProducts::reduction`]. The walk over the entry region emits the instructions that [`DualProducts::setup`]
//! retains and then calls [`DualProducts::emit`], which emits the loop and everything after it.
//!
//! # Whole-Product Schedule
//!
//! Only `W` and `Z` cross between the blocks. The first block writes them directly into the shared memory of its peer
//! through mapped addresses. Each cluster barrier follows a block barrier.
//!
//! ```text
//!              first block (cluster rank 0)                  peer (cluster rank 1)
//!            ┌─────────────────────────────────────────┐   ┌──────────────────────────────────┐
//!  setup     │ copy `A` to shared memory               │   │ write initial `P` and `Q` to     │
//!            │ write `B` to tensor memory              │   │ tensor memory                    │
//!            ├─────────────────────────────────────────┴───┴──────────────────────────────────┤
//!            │ cluster barrier                                                                │
//!            ├─────────────────────────────────────────┬───┬──────────────────────────────────┤
//!  each      │ copy `X`, then issue `U = A · Xᵀ`       │   │ copy `R` and `S` to shared       │
//!  iteration │ copy `Y`, then issue `V = B · Yᵀ`       │   │ memory                           │
//!            │ read `U` and `V`, compute the rows      │   │                                  │
//!            │ store `Wᵀ` in local shared memory       │   │                                  │
//!            │ store `W` and `Z` in the peer ──────────┼───┼─▶ shared tiles 0 and 1           │
//!            ├─────────────────────────────────────────┴───┴──────────────────────────────────┤
//!            │ cluster barrier, after which the peer can read `W` and `Z`                     │
//!            ├─────────────────────────────────────────┬───┬──────────────────────────────────┤
//!            │ issue `D = Wᵀ · F`                      │   │ issue `P += W · R`               │
//!            │ add `D` to global memory in slabs of 64 │   │ issue `Q += Z · S`               │
//!            │ columns through two reduction buffers   │   │                                  │
//!            ├─────────────────────────────────────────┴───┴──────────────────────────────────┤
//!            │ cluster barrier, after which the first block can overwrite `W` and `Z`         │
//!            ├─────────────────────────────────────────┬───┬──────────────────────────────────┤
//!  exit      │ wait for the last reductions            │   │ convert and store `P` and `Q`    │
//!            └─────────────────────────────────────────┘   └──────────────────────────────────┘
//! ```
//!
//! Both blocks use the same shared memory allocation size but place different matrices in it. Offsets count tiles of 32
//! KiB ([`TILE_BYTES`]). A matrix with 256 channels occupies two tiles.
//!
//!   | Offset        | First block                          | Peer                                    |
//!   | ------------- | ------------------------------------ | --------------------------------------- |
//!   | 0 and 1       | `A`, which is also `F`               | `W` and `Z`, written by the first block |
//!   | 2 and 3       | `X`, then `Y`                        | `R`                                     |
//!   | 4             | `Wᵀ`                                 | `S`                                     |
//!   | 5 and 6       | Two reduction buffers                | Rest of `S` in tile 5                   |
//!   | 7 onward      | Tiles with one value per row         | Unused                                  |
//!   | Last 16 bytes | Barriers for products and for copies | Barriers for products and for copies    |
//!
//! # Tensor Memory
//!
//! Each block allocates all 512 columns ([`TENSOR_COLUMNS`]). In the whole-product schedule every tensor memory row
//! holds the matching row of a result. The peer needs `N` columns per sum. The default for `N` equal to 256 is shown
//! below.
//!
//! ```text
//!  column        0               128             256             384             512
//!                ┌───────────────┬───────────────┬───────────────┬───────────────┐
//!  first block   │ `U`           │ `V`           │ `B` (`BF16`)  │ unused        │
//!                │ then `D` in columns 0 to 255  │               │               │
//!                ├───────────────┴───────────────┼───────────────┴───────────────┤
//!  peer          │ `P`                           │ `Q`                           │
//!                └───────────────────────────────┴───────────────────────────────┘
//! ```
//!
//! With 128 projection rows, each block holds 64 rows of every split product. Tensor memory rows 0 to 63 hold the lower
//! half of the output columns and rows 64 to 127 hold the upper half, so a result needs only half as many tensor memory
//! columns as it has output columns. A cluster computes at most 256 of the `N` output columns of `P`, `Q` and `D`. The
//! constants in [`placement`](crate::kernels::gpu::scheduling::placement) give the first column of each range.
//!
//! ```text
//!  column        0               128             256     320     384             512
//!                ┌───────────────┬───────────────┬───────┬───────┬───────────────┐
//!  rows 0-63     │ `P` lower     │ `Q` lower     │ `U` lo│ `V` lo│ `D` lower     │
//!  rows 64-127   │ `P` upper     │ `Q` upper     │ `U` up│ `V` up│ `D` upper     │
//!                └───────────────┴───────────────┼───────┴───────┼───────────────┤
//!  scales, if any                                ┆ of the sums   ┆ of the        ┆
//!                                                ┆ and of `D`    ┆ projections   ┆
//!                                                └┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┴┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┘
//! ```
//!
//! Block scales reuse columns whose contents are no longer needed. The scales of the projections replace the previous
//! `D` once both blocks have read it. The scales of the other three products replace `U` and `V` once the transformed
//! rows are in shared memory.
//!
//! With 256 projection rows, each block holds 128 complete rows of each projection and sum, but still only 64 rows of
//! `D`. By default, the sums occupy columns 0 to 255, `U` occupies 256 to 383 and `V` occupies 384 to 511. The caller
//! can permute these four groups independently. The row warps pack `Z` and `W` into the middle 64 columns of `U` and
//! `V`, respectively, as `BF16`. If both projections advance, the packed values use the lower half instead and the
//! readers release the upper half before its reuse. Both blocks must read `D` before the next issue of the projection
//! whose upper half it shares. The default order reuses `V`. Advancing both instead reuses `U`.

use std::cell::OnceCell;
use std::rc::Rc;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrValue, ArrayMemberType, ArrayOperation, ArrayType, AtomId, DataType, EffectClass,
    InstructionId, Operation as CoreOperation, RegionId, RegionRef, Typed, ValueId,
};
use ryft_kernels::{GridExecution, KernelExtension, KernelOperation, KernelProducers, VerifiedKernel};
use ryft_mlir::DetachedBlock;
use ryft_mlir::dialects::arith;

use crate::kernels::gpu::lowering::dual::accumulation::{Accumulation, SumOutput};
use crate::kernels::gpu::lowering::dual::scaled::ScaledSources;
use crate::kernels::gpu::lowering::dual::split_products::Protocol;
use crate::kernels::gpu::lowering::dual::whole_products::ROWS as WHOLE_PRODUCT_ROWS;
use crate::kernels::gpu::lowering::dual::work::{ProductLoop, projection_input};
use crate::kernels::gpu::lowering::epilogue::{Epilogue, Initializer};
use crate::kernels::gpu::lowering::memory::{Reduction, descriptor_capacity};
use crate::kernels::gpu::lowering::pipeline::{
    MATRIX_ALIGNMENT, MatrixCopy, Pipeline, PipelineLoad, plan_reducing_loop,
};
use crate::kernels::gpu::lowering::placement::slot;
use crate::kernels::gpu::lowering::rows::Rows;
use crate::kernels::gpu::lowering::validation::read_only;
use crate::kernels::gpu::lowering::{LoopLoad, Lowered, Lowering, Plan, ScalarView, SharedMemory, Storage, append};
use crate::kernels::gpu::operations::GpuExtension;
use crate::kernels::gpu::scheduling::explicit::RowPublication;
use crate::kernels::gpu::scheduling::placement::{
    FULL_PROJECTION_COLUMNS, PROJECTION_COLUMNS, REDUCTION_COLUMN, SUM_COLUMNS, SplitProductPlacement, TENSOR_COLUMNS,
};
use crate::kernels::gpu::scheduling::split_products::{TILE_BYTES, WideBuffers, panel_width, primes_both};
use crate::kernels::gpu::scheduling::whole_products::{INPUT_OFFSETS, WHOLE_PRODUCT_THREADS, WholeProductPlan};
use crate::kernels::gpu::scheduling::{ProductSchedule, WarpLayout};
use crate::kernels::gpu::{Error, Exponential, LoopResources, Options};

pub(super) mod split_products;

mod accumulation;
mod contiguous;
mod scaled;
mod whole_products;
mod work;

/// Offset of a packed update within a 128-column projection. Each warp group overwrites only columns
/// it has already read. The first group packs columns 0..64 into 32..64 and the second packs 64..128 into 64..96.
pub(super) const PACKED_OFFSET: usize = 32;

/// Sources of the two inputs of one projection in a split-product schedule with ordinary updates.
enum Projection {
    /// A product of two ordinary matrices that the copy warps stage in shared memory.
    Ordinary {
        /// Invariant left-hand side input with shape `[M, N]`.
        fixed: MatrixCopy,

        /// Index in [`Pipeline::loads`] of the tile load that supplies the changing right-hand side input. That tile
        /// holds the matrix before the transpose, so its rows are the output columns of the projection.
        load: usize,
    },

    /// A block-scaled product with its own scale tiles, which the row warps pack directly from global memory.
    Scaled(Box<ScaledSources>),
}

/// Matrix sources of a split-product schedule whose two updates and reduction are ordinary products.
/// [`DualProducts::new`] builds it, and the [`split_products`] module derives the shared memory layout and the
/// transfers from it.
///
/// The two projections and the two updates can read the same tiles. Only inputs that are shared in the program permit
/// reusing a transfer.
struct SplitProductSources {
    /// Projections in tensor memory column order. With `BF16` rows, each one reads the same tile as the update at the
    /// same position. With `F8E4M3FN` rows, they follow program order, except that a block-scaled projection comes
    /// first.
    projections: [Projection; 2],

    /// Whether the two changing inputs exchange their equal-sized shared slots before the first iteration.
    reverse: bool,

    /// Indices in [`Pipeline::loads`] of the changing right-hand side inputs of the updates, in sum order.
    updates: [usize; 2],

    /// Products that read the transformed rows in tensor memory when each block owns 128 rows.
    update_ids: [InstructionId; 2],

    /// Product with 128 output rows even when the other four products have 256.
    reduction_id: InstructionId,

    /// Shared slots for the changing inputs and reduction slabs when the projections have 256 rows.
    wide: Option<WideBuffers>,

    /// Invariant right-hand side input of the reduction with shape `[M, N]`.
    reduction: MatrixCopy,
}

impl SplitProductSources {
    /// Returns whether each block computes a full 128 rows of the projections and sums.
    fn wide(&self) -> bool {
        self.wide.is_some()
    }

    /// Returns the number of columns in one panel of projection `i`, which is the part of its contracted dimension that
    /// a block stages at a time. A single 32 KiB panel holds 64 rows of 256 `BF16` or 512 `F8E4M3FN` elements, or 128
    /// rows of 128 `BF16` elements. A projection with fewer columns fits in one panel, and a block-scaled projection
    /// always counts as one panel.
    fn columns(&self, i: usize) -> usize {
        let Projection::Ordinary { fixed: matrix, .. } = self.projections[i] else {
            return self.reduction.shape()[1];
        };
        panel_width(matrix.shape()[1], matrix.data_type())
    }

    /// Returns the number of output columns of the updates and the reduction for which one block supplies the
    /// right-hand side input. A cluster computes at most 256 output columns, split evenly between the two blocks.
    fn block_columns(&self) -> usize {
        self.reduction.shape()[1].min(256) / 2
    }

    /// Returns the sources of the block-scaled projection, if there is one. Only the first projection can use block
    /// scales when the updates are ordinary products.
    fn scaled(&self) -> Option<&ScaledSources> {
        match &self.projections[0] {
            Projection::Ordinary { .. } => None,
            Projection::Scaled(sources) => Some(sources),
        }
    }

    /// Returns whether each changing tile is staged, consumed and released in two halves. This applies to `BF16`
    /// products with 256 channels, whose complete projection fits in one panel. A projection and the update that reads
    /// the same tile then have a common quadrant in each block, so the update needs a transfer only for the other 64
    /// rows.
    fn split(&self) -> bool {
        self.reduction.data_type() == DataType::BF16 && self.reduction.shape()[1] == 256
    }
}

/// Matrix sources of all five products. The variant also selects the schedule.
enum Sources {
    /// Each block issues whole products from `BF16` matrices.
    WholeProducts {
        /// Matrix `A` in the module documentation, which is also `F`. It is the left-hand side input of the first
        /// projection and the right-hand side input of the reduction. It has shape `[128, N]`, and the first block
        /// copies it from global memory to shared memory once before the loop.
        invariant: MatrixCopy,

        /// Matrix `B` in the module documentation, the left-hand side input of the second projection. It has shape
        /// `[128, N]`, and the first block writes it to tensor memory once before the loop.
        additional: Initializer,

        /// Instruction in the loop body that computes `V`, the second projection. It is the only product that reads
        /// its left-hand side input, `additional`, from tensor memory.
        tensor_projection: InstructionId,

        /// Positions in [`Pipeline::loads`] of the tiles `R` and `S`, which are also `X` and `Y`, in sum order. Each
        /// tile supplies the right-hand side input of both a projection and the matching update. The peer copies both
        /// for the updates, while the first block copies them for the projections.
        loads: [usize; 2],

        /// Order of the copies, products and waits in each block, including the rendezvous that protect the rows of
        /// the peer. It also holds the slots of the changing tiles and the tensor memory columns of the sums in the
        /// peer.
        plan: WholeProductPlan,
    },

    /// Both blocks issue each product together, with ordinary updates and at most one block-scaled projection.
    SplitProducts(SplitProductSources),

    /// Both blocks issue each product together, and all five products are block-scaled. The sources include separate
    /// scale tiles.
    Scaled(Box<ScaledSources>),
}

impl Sources {
    /// Whether both pairs of reduction slabs fit in shared memory at once.
    fn paired_reduction(&self) -> bool {
        matches!(self, Self::SplitProducts(inputs) if inputs.wide == Some(WideBuffers::PairedReduction))
    }

    /// Returns the byte offset of the first tile with one value per row. These tiles follow the matrices and the
    /// reduction buffers in the shared memory of each block.
    fn row_offset(&self) -> usize {
        match self {
            Self::WholeProducts { .. } => WHOLE_PRODUCT_ROWS,
            Self::SplitProducts(inputs) => inputs.rows(),
            Self::Scaled(inputs) => inputs.rows(),
        }
    }

    /// Returns the block-scaled sources that the row warps pack, if there are any. This includes a single block-scaled
    /// projection with ordinary updates.
    fn scaled(&self) -> Option<&ScaledSources> {
        match self {
            Self::WholeProducts { .. } => None,
            Self::SplitProducts(inputs) => inputs.scaled(),
            Self::Scaled(inputs) => Some(inputs),
        }
    }

    /// Returns the loads in `copies` that supply one value per row to the row computation. This excludes the ordinary
    /// matrices as well as the elements and scales of block-scaled matrices, which have their own packed slots.
    fn row_loads<'o>(&'o self, copies: &'o Pipeline) -> impl Iterator<Item = &'o PipelineLoad> {
        copies.loads().iter().enumerate().filter_map(|(index, load)| {
            let matrix = load.matrix().is_some() || self.scaled().is_some_and(|source| source.contains(index));
            (!matrix).then_some(load)
        })
    }
}

/// A running sum that stays in tensor memory for the whole loop, together with its final store.
struct Update {
    /// Value of the sum before the first iteration. A loop with zero iterations stores this value.
    initial: Initializer,

    /// Store or atomic accumulation of the final sum.
    output: SumOutput,
}

/// Plan for a kernel whose loop computes two projections, two running sums and one reduction on two clustered blocks.
///
/// [`Plan::new`] builds an instance with [`Self::new`] and keeps it in the plan. [`DualProducts::emit`] reads it
/// to emit the loop and the stores that follow. The module documentation describes the kernel shape and both schedules.
///
/// The _first_ sum is the one whose left-hand side input also feeds the reduction, regardless of the order of the sums
/// in the program.
pub(super) struct DualProducts {
    /// Entry loop whose body supplies the products.
    id: InstructionId,

    /// One flag per entry instruction. A set flag means that ordinary emission still runs the instruction before the
    /// loop to compute its bounds, captures and independent output coordinates. The flag is clear for the loop and all
    /// operations that this schedule replaces.
    setup: Vec<bool>,

    /// Number of output columns of the sums and the reduction, which is also the contracted extent of the projections.
    channels: usize,

    /// Matrix sources, which determine the layout in shared and tensor memory.
    sources: Sources,

    /// Checked window coordinates of all tile loads and of the reduction, along with the loop bounds.
    copies: Pipeline,

    /// Bytes that each copy warp stages for the row warps per iteration. Zero leaves staging to the row warps.
    row_copy_bytes: usize,

    /// Invariant inputs of the row computation with one value per row, along with their positions in the loop inputs.
    row_inputs: Vec<(usize, Initializer)>,

    /// Element-wise expressions that compute both transformed matrices from the projections.
    rows: Rows,

    /// Exact transfers, products and waits for a split-product schedule. The verifier and the emitter read this same
    /// sequence.
    protocol: Option<Protocol>,

    /// Optional physical warp assignments. The instruction shapes determine the participating widths.
    warp_layout: Option<WarpLayout>,

    /// Whether admission proves dependencies between roles and across iterations.
    verify: bool,

    /// Physical locations of the joins and completion barriers when both blocks issue products together.
    placement: SplitProductPlacement,

    /// Running sums, starting with the one that shares its left-hand side input with the reduction.
    updates: [Update; 2],

    /// Global destination of the third product.
    reduction: Reduction,

    /// Whether the store permutes the tensor fragments into contiguous groups.
    contiguous: bool,
}

impl DualProducts {
    /// Matches a kernel against the shape in the module documentation and plans its matrix sources, copies and rows.
    ///
    /// The row expressions can use any supported element-wise operations, provided they never depend on the two sums or
    /// on a different strip of either projection. Returns [`None`] for one block or an entry region without a loop.
    ///
    /// # Parameters
    ///
    ///   - `kernel`: Kernel to match.
    ///   - `plan`: Plan under construction, before any instruction has been planned.
    ///   - `options`: Compiler options, which bound the work of the row computation by the instruction limit.
    ///   - `schedule`: How the blocks divide the products.
    ///   - `producers`: Index of producers in the body of the first entry loop, shared across attempts on this kernel.
    ///
    /// # Errors
    ///
    /// Returns the first requirement that the kernel does not meet, along with the instruction that needs it. The
    /// caller can then continue with ordinary planning, which can still reject the kernel (e.g., because ordinary
    /// `F8E4M3FN` products require a split-product schedule or a block-scaled projection).
    pub(super) fn new<Extension: GpuExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        plan: &Plan,
        options: &Options,
        schedule: ProductSchedule,
        producers: &OnceCell<KernelProducers>,
    ) -> Result<Option<Self>, (InstructionId, &'static str)> {
        let split_products = match schedule {
            ProductSchedule::SingleBlock => return Ok(None),
            ProductSchedule::WholeProducts => false,
            ProductSchedule::SplitProducts => true,
        };

        let definition = kernel.definition();
        let entry = definition.body().entry_region_ref();

        let Some((index, instruction, operation)) =
            entry
                .instructions()
                .iter()
                .enumerate()
                .find_map(|(index, instruction)| match instruction.operation() {
                    KernelOperation::Portable(ArrayIrOperation::While(operation)) => {
                        Some((index, instruction, operation))
                    }
                    _ => None,
                })
        else {
            return Ok(None);
        };
        let id = InstructionId::new(entry.id(), index);
        if !entry.output_ids().is_empty()
            || definition.operation().grid().axes().iter().any(|axis| axis.execution() != GridExecution::Parallel)
        {
            return Err((id, "requires a parallel grid and an entry region without outputs"));
        }

        if let Some((assertion, _)) = entry
            .instructions_in_closure()
            .find(|(_, op)| op.operation().effects().classes().contains(EffectClass::OrderedAssertion))
        {
            return Err((assertion, "cannot reorder an ordered assertion"));
        }

        let body = entry.with_id(instruction.regions()[1]).unwrap();
        let unsupported = (id, "requires a bounded loop starting at zero with a positive signed 32-bit bound");
        let (counter, range, _) = kernel.loop_bounds(id).ok_or(unsupported)?;
        if range.start != 0 || range.is_empty() || range.end > i32::MAX as usize {
            return Err(unsupported);
        }

        // Both protocols overlap two iterations. Without a request from the loop or the kernel schedule, the default
        // for a product schedule is two stages. A request for one stage explicitly disables lookahead.
        if operation.pipeline_stages().map_or(plan.default_stages, |stages| stages.get()) != 2 {
            return Err((id, "requires two pipeline stages for the two-block product loop"));
        }

        let work = ProductLoop::new(kernel, id, counter, split_products, producers)?;
        let channels = work.channels();
        let height = work.height();

        // Two clusters of two blocks share each grid point for the widest output.
        if channels == 512 && plan.parallel_count > i32::MAX as usize / 4 {
            return Err((id, "four blocks per program exceed the signed 32-bit grid limit"));
        }

        let mut setup = vec![false; entry.instructions().len()];
        setup[..index].fill(true);
        let initialize = |position: usize, setup: &mut [bool]| {
            let initial = Initializer::for_rows(kernel, instruction.inputs()[position], height)?;
            for i in initial.instructions() {
                setup[i] = false;
            }
            Some(initial)
        };

        let unsupported = (id, "requires compatible initial sums and final stores");
        let [first, second] = work.positions();
        let outputs = work.positions().map(|position| instruction.outputs()[position]);
        let [one, two] = if let Some(pair) = Epilogue::pair(kernel, id, outputs) {
            pair.map(SumOutput::Store)
        } else if work.contiguous() {
            Accumulation::pair(kernel, id, outputs, &mut setup).ok_or(unsupported)?.map(SumOutput::Add)
        } else {
            return Err(unsupported);
        };
        let updates = [
            Update { initial: initialize(first, &mut setup).ok_or(unsupported)?, output: one },
            Update { initial: initialize(second, &mut setup).ok_or(unsupported)?, output: two },
        ];
        if split_products && !updates.iter().all(|update| update.initial.is_zero()) {
            return Err((id, "requires both sums to start at zero"));
        }

        let unsupported = (id, "requires projections with compatible types and shared matrix inputs");
        let array = |value: AtomId| body.atoms()[value.index()].r#type().as_array_type().ok().cloned();
        let position = |value| body.input_ids().iter().position(|&id| id == value);
        let product = |id: InstructionId| &body.instructions()[id.index()];
        let projections = work.projections();
        let [x, y] = projections.map(product);
        let [a, b] = work.updates();
        let right = |id| product(id).inputs()[1];
        let source = right(work.reduction());
        let [first, second] = work.rows();
        let data_type = array(first).ok_or(unsupported)?.data_type();
        let narrow = split_products && data_type == DataType::F8E4M3FN;
        let scaled = work.scaled() == 5;
        let mixed = work.scaled() == 1;

        let unstable = (id, "requires direct tile loads with stable sources and known future addresses");
        let (mut sources, copies) = if scaled {
            if data_type != DataType::F32 {
                return Err(unsupported);
            }

            let copies = plan_reducing_loop(kernel, id, 2, &[]).ok_or(unstable)?;
            let sources = ScaledSources::new(kernel, &work, &copies, &mut setup)?;
            (Sources::Scaled(Box::new(sources)), copies)
        } else {
            let fixed = [x.inputs()[0], y.inputs()[0]];
            if [second, source]
                .iter()
                .any(|&value| array(value).is_none_or(|input| input.data_type() != data_type))
            {
                return Err(unsupported);
            }

            // The `BF16` schedule reuses projection tiles for the updates and the first invariant for the reduction.
            if !narrow {
                if data_type != DataType::BF16 || fixed[0] == fixed[1] {
                    return Err(unsupported);
                }
                if fixed[0] != source {
                    return Err((work.reduction(), "requires the first projection's invariant matrix"));
                }
            }

            // Only ordinary products use the copy warp. The row warps pack any scaled projection directly.
            let input = |value| ValueId::new(body.id(), value);
            let mut inputs = Vec::with_capacity(4);
            inputs.extend([input(right(a)), input(right(b))]);
            inputs.push(input(projection_input(body, projections[1]).ok_or(unsupported)?));
            if !mixed {
                inputs.push(input(projection_input(body, projections[0]).ok_or(unsupported)?));
            }

            // Resolve the matrix operands only after matching both products on their logical values. The copy plan
            // proves bounds on the original load, before the reshape.
            let mut folded = Vec::new();
            if split_products && !mixed {
                for operand in &mut inputs {
                    let Some(producer) = work.producer(operand.atom()) else { continue };
                    let op = product(producer);
                    if let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reshape(_))) =
                        op.operation()
                        && let [source] = op.inputs()
                        && work
                            .producer(*source)
                            .is_some_and(|id| matches!(product(id).operation(), KernelOperation::TileLoad(_)))
                    {
                        if array(operand.atom())
                            .and_then(|ty| ty.static_dimensions())
                            .is_none_or(|shape| shape != [128, channels])
                        {
                            return Err((producer, "requires a reshape to the logical product matrix"));
                        }
                        *operand = input(*source);
                        folded.push((producer, *operand));
                    }
                }
            }

            let mut copies = plan_reducing_loop(kernel, id, 2, &inputs).ok_or(unstable)?;
            for (producer, output) in folded {
                copies.fold_matrix(kernel, output, [128, channels]).ok_or((
                    producer,
                    "requires complete, channel-aligned BF16 rows in both block partitions of a reshaped tile",
                ))?;
            }
            let misaligned = if height == 256 {
                (id, "requires aligned `BF16` windows with 256 fixed rows, 128 changing rows and 128 channels")
            } else {
                (id, "requires aligned matrix windows with 128 rows and matching channels")
            };

            let load = |i: usize| {
                let index = copies.loads().iter().position(|load| load.output() == inputs[i])?;
                let matrix = copies.loads()[index].matrix()?;
                (matrix.shape() == [128, channels]).then_some(index)
            };
            let load = |i: usize| load(i).ok_or(misaligned);
            let mut matrix = |value| {
                let i = position(value)?;
                if body.output_ids()[i] != value {
                    return None;
                }

                let input = instruction.inputs()[i];
                let read = entry.instructions()[..index].iter().position(|op| op.outputs() == [input])?;
                let op = &entry.instructions()[read];
                let KernelOperation::Portable(ArrayIrOperation::ReferenceRead(load)) = op.operation() else {
                    return None;
                };

                if !load.transforms().is_empty() {
                    return None;
                }

                setup[read] = false;

                // The product schedules have no `F16` form, although a tensor map could transfer such a matrix.
                let matrix = MatrixCopy::entry(kernel, ValueId::new(entry.id(), op.inputs()[0]))?;
                (matrix.data_type() != DataType::F16 && matrix.shape() == [height, channels]).then_some(matrix)
            };

            let mut matrix = |value| matrix(value).ok_or(misaligned);
            let updates = [load(0)?, load(1)?];
            let sources = if split_products {
                let reduction = matrix(source)?;
                let second = Projection::Ordinary { fixed: matrix(fixed[1])?, load: load(2)? };
                let first = if mixed {
                    Projection::Scaled(Box::new(ScaledSources::new(kernel, &work, &copies, &mut setup)?))
                } else {
                    Projection::Ordinary { fixed: matrix(fixed[0])?, load: load(3)? }
                };

                Sources::SplitProducts(SplitProductSources {
                    projections: [first, second],
                    reverse: false,
                    updates,
                    update_ids: [a, b],
                    reduction_id: work.reduction(),
                    wide: (height == 256).then_some(WideBuffers::PairedReduction),
                    reduction,
                })
            } else {
                let invariant = matrix(fixed[0])?;
                let r#type = array(fixed[1]).ok_or(misaligned)?;
                if r#type.data_type() != DataType::BF16
                    || r#type.static_dimensions().is_none_or(|shape| shape != [128, channels])
                {
                    return Err(misaligned);
                }

                let additional = position(fixed[1]).and_then(|position| initialize(position, &mut setup));
                let additional = additional.ok_or(misaligned)?;
                let [first, tensor_projection] = work.projections();
                let ids = [first, tensor_projection, a, b, work.reduction()];
                let loads = updates.map(|i| copies.loads()[i].instruction());
                let order = WholeProductPlan::new(ids, loads, channels, options.loop_schedule())?;
                Sources::WholeProducts { invariant, additional, tensor_projection, loads: updates, plan: order }
            };

            (sources, copies)
        };

        let unsupported = (id, "requires scalar inputs or one 32-bit tile element per row");
        let mut available = Vec::new();
        for load in sources.row_loads(&copies) {
            let shape = load.tile().static_dimensions();
            if load.tile().data_type().bit_width() != 32
                || !matches!(shape.as_deref(), Some([128] | [1, 128] | [1, 128, 1]))
            {
                return Err(unsupported);
            }

            available.push(load.output().atom());
        }

        let mut row_inputs = Vec::new();
        for (i, &input) in body.input_ids().iter().enumerate() {
            if input == body.output_ids()[i]
                && ![x, y].iter().any(|projection| projection.inputs()[0] == input)
                && (scaled || input != source)
                && !sources.scaled().is_some_and(|source| source.captures(i))
                && let Ok(value) = body.atoms()[input.index()].r#type().as_array_type()
                && value.rank() != 0
            {
                if !matches!(value.static_dimensions().as_deref(), Some([rows] | [rows, 1]) if *rows == height) {
                    return Err(unsupported);
                }

                let initial = Initializer::for_rows(kernel, instruction.inputs()[i], height).ok_or(unsupported)?;
                row_inputs.push((i, initial));
                available.push(input);
            }
        }

        let unsupported = (id, "requires independent row expressions without a dependence on a running sum");
        let projections = vec![x.outputs()[0], y.outputs()[0]];
        let mut rows =
            Rows::new(body, 128, projections, None, None, &[], &available, &work.rows()).ok_or(unsupported)?;
        if !rows.supports_strips(body, data_type) {
            return Err(unsupported);
        }
        if rows.work() > options.maximum_instructions() {
            return Err((id, "exceeds the instruction budget for unrolled rows"));
        }

        // A setup operation may compute the trip count from an invariant row. It must have no side effects
        // and cannot depend on a matrix that is now initialized directly in tensor memory.
        let mut available = entry
            .atoms()
            .iter()
            .map(|atom| !matches!(atom.as_constant(), Some(ArrayIrValue::Array(value)) if value.r#type().rank() != 0))
            .collect::<Vec<_>>();
        for (i, op) in entry.instructions().iter().enumerate() {
            if i >= index && !setup[i] {
                // A terminal coordinate may be hoisted only when it is independent of the loop and its epilogue.
                for output in op.outputs() {
                    available[output.index()] = false;
                }
                continue;
            }
            let unsupported =
                (InstructionId::new(entry.id(), i), "requires read-only setup independent of the replaced matrices");
            if !read_only(op.operation())
                || !op.regions().is_empty()
                || setup[i] && op.inputs().iter().any(|input| !available[input.index()])
            {
                return Err(unsupported);
            }

            for output in op.outputs() {
                if setup[i]
                    && let Ok(array) = entry.atoms()[output.index()].r#type().as_array_type()
                    && array.rank() != 0
                    && !matches!(array.static_dimensions().as_deref(), Some([rows] | [rows, 1]) if *rows == height)
                {
                    return Err(unsupported);
                }

                available[output.index()] = setup[i];
            }
        }
        let early = matches!(sources, Sources::SplitProducts(_)) && rows.supports_early_store(body);
        let placement = SplitProductPlacement::default();
        let choices = options.loop_schedule().split_product_choices();
        if choices.is_some_and(|choice| choice.projection_mask()) {
            rows.mask_projection(body, options.exponential() == Exponential::BaseTwoDifferences).ok_or((
                id,
                "masking requires a single-use projection minus a shift selected against positive \
                 infinity by an index comparison",
            ))?;
        }
        let (early, placement) = if let Some(choices) = choices {
            if choices.publication() == RowPublication::Early && !early {
                let reason = if matches!(sources, Sources::Scaled(_)) {
                    "block-scaled updates require both inputs to be published together"
                } else {
                    "early publication requires rows computed from the first projection alone"
                };
                return Err((id, reason));
            }
            (choices.publication() == RowPublication::Early, choices.placement())
        } else {
            (early, placement)
        };

        // The wide layout fixes the input slots and panel widths. The matrix order determines which projection
        // shares columns with the reduction.
        if height == 256 {
            if !early {
                return Err((id, "256 projection rows require early row publication"));
            }
            if placement.has_tensor_pins() && placement.shared_projection().is_none() {
                return Err((id, "tensor pins for 256 projection rows require shared reduction storage"));
            }
            if choices.is_some_and(|choices| {
                !choices.slots().is_empty()
                    || !choices.copy_orders().is_empty()
                    || choices.order().is_some() && !choices.verify()
            }) {
                return Err((
                    id,
                    "256 projection rows require verified roles and the default projection slots and panel widths",
                ));
            }
        } else if placement.shared_projection().is_some() {
            return Err((id, "shared reduction storage requires 256 projection rows"));
        }

        // The reducing pipeline admits only direct loads. For a load without a tensor map, bulk admission
        // proves that the whole tile is contiguous and starts on a 16-byte boundary.
        let row_copy_bytes = if height == 256 { sources.row_loads(&copies).map(PipelineLoad::bytes).sum() } else { 0 };
        let advance_both = height == 256 && choices.and_then(|choice| choice.matrix_order()).is_some_and(primes_both);
        if work.contiguous() && choices.is_some_and(|choice| !choice.verify()) {
            return Err((id, "contiguous fragment reductions require dependency verification"));
        }
        if advance_both && !choices.unwrap().verify() {
            return Err((id, "advancing both full-height projections requires dependency verification"));
        }
        if (choices.is_none() && row_copy_bytes != 0 || advance_both || work.contiguous())
            && let Sources::SplitProducts(inputs) = &mut sources
        {
            inputs.wide = Some(WideBuffers::SeparateUpdates);
        }

        let mut products = Self {
            id,
            setup,
            channels,
            sources,
            copies,
            row_copy_bytes,
            row_inputs,
            rows,
            protocol: None,
            warp_layout: options.warp_layout().cloned(),
            verify: true,
            placement,
            updates,
            reduction: work.destination(),
            contiguous: work.contiguous(),
        };

        if split_products {
            let order = choices.and_then(|choices| choices.order());
            products.protocol = Some(Protocol::new(&products, early, order));

            if advance_both {
                products.protocol.as_mut().unwrap().advance_both();
            }

            if let Some(choices) = choices {
                products.apply_split_product_schedule(choices, &work)?;
                if let Some(ids) = choices.row_copies() {
                    let protocol = products.protocol.as_mut().unwrap();
                    if protocol.fragment_columns().is_none() || !products.verify || products.row_copy_bytes == 0 {
                        return Err((id, "independent row copies require verified row fragments and staged inputs"));
                    }
                    let mut loads = products.sources.row_loads(&products.copies);
                    let (Some(a), Some(b), None) = (loads.next(), loads.next(), loads.next()) else {
                        return Err((id, "independent row copies require exactly two row loads"));
                    };
                    if [a, b].iter().any(|load| load.tile().data_type() != DataType::F32) {
                        return Err((id, "independent row copies require two F32 vectors"));
                    }
                    let indices = if ids == [a.instruction(), b.instruction()] {
                        [0, 1]
                    } else if ids == [b.instruction(), a.instruction()] {
                        [1, 0]
                    } else {
                        return Err((id, "expected the two staged row loads in first-use order"));
                    };
                    let atoms = indices.map(|index| [a, b][index].output().atom());
                    if !products.rows.separate_row_inputs(body, atoms) {
                        return Err((ids[1], "the second row input must first be read in the second publication"));
                    }
                    protocol.configure_rows(indices);
                    if choices.row_releases() {
                        protocol.enable_row_releases().map_err(|reason| (id, reason))?;
                    }
                }
            }
        }

        // Only a strided reduction needs an additional descriptor.
        if descriptor_capacity(plan.buffer_types.len())
            < products.matrices().count() + usize::from(!products.contiguous)
        {
            return Err((id, "exceeds the kernel parameter limit for matrix and reduction descriptors"));
        }

        Ok(Some(products))
    }

    /// Returns whether the split-product schedule passed the dependency proof during admission.
    pub(super) fn verifies_protocol(&self) -> bool {
        self.verify
    }

    /// Returns the loop body, which is the region whose products share the tensor memory allocation.
    pub(super) fn body(&self) -> RegionId {
        self.copies.loads()[0].output().region()
    }

    /// Returns whether ordinary emission must still run the entry instruction at `index` before the loop. The other
    /// entry instructions are replaced by [`DualProducts::emit`].
    pub(super) fn setup(&self, index: usize) -> bool {
        self.setup[index]
    }

    /// Whether the rows can use a shift already expressed in base two.
    pub(super) fn has_base_two_shift(&self) -> bool {
        self.rows.has_base_two_shift()
    }

    /// Whether the row computation includes an exponential of a difference that can be fused.
    pub(super) fn can_fuse_differences(&self) -> bool {
        self.rows.can_fuse_differences()
    }

    /// Returns whether the two blocks issue each product together.
    pub(super) fn is_split_products(&self) -> bool {
        !matches!(self.sources, Sources::WholeProducts { .. })
    }

    /// Returns whether one warp per block only issues matrix copies. Split-product schedules with ordinary updates use
    /// such a warp. If all products are block-scaled, the row warps pack every matrix. In the whole-product schedule
    /// thread zero issues the copies.
    pub(super) fn has_copy_warp(&self) -> bool {
        matches!(self.sources, Sources::SplitProducts(_))
    }

    /// Returns the logical number of output rows of a product in this loop.
    pub(super) fn product_rows(&self, id: InstructionId) -> usize {
        match &self.sources {
            Sources::SplitProducts(inputs) if id != inputs.reduction_id => inputs.reduction.shape()[0],
            _ => 128,
        }
    }

    /// Returns whether product `id` reads its left-hand side input from tensor memory.
    pub(super) fn tensor_input(&self, id: InstructionId) -> bool {
        match &self.sources {
            Sources::WholeProducts { tensor_projection, .. } => *tensor_projection == id,
            Sources::SplitProducts(inputs) => inputs.wide() && inputs.update_ids.contains(&id),
            Sources::Scaled(_) => false,
        }
    }

    /// Returns the first logical column of each projection. A full 128 rows per block uses twice as many columns.
    fn projection_columns(&self) -> [usize; 2] {
        match &self.sources {
            Sources::SplitProducts(inputs) if inputs.wide() => FULL_PROJECTION_COLUMNS,
            _ => PROJECTION_COLUMNS,
        }
    }

    /// Centered packs stay inside each producer's own columns. A cross-group handoff joins both groups before writing a
    /// packed tile at the beginning of the same projection.
    fn packed_offset(&self) -> usize {
        if self.protocol.as_ref().is_some_and(Protocol::reader_handoff) { 0 } else { PACKED_OFFSET }
    }

    /// Returns the first logical column of the reduction, which shares the upper half of one projection with wide rows.
    fn reduction_column(&self) -> usize {
        match &self.sources {
            Sources::SplitProducts(inputs) if inputs.wide() => {
                let index = self.protocol.as_ref().unwrap().reduction_projection();
                self.projection_columns()[index] + 64
            }
            _ => REDUCTION_COLUMN,
        }
    }

    /// Reports the tensor columns and completion barriers of each block. Shared addresses include the setup
    /// storage that precedes the pipeline allocation.
    pub(super) fn placement(&self, offset: usize) -> String {
        if let Sources::WholeProducts { plan, .. } = &self.sources {
            let sums = plan.columns();
            let inputs = plan.inputs(INPUT_OFFSETS).map(|start| offset + start);
            let end = offset + self.bytes();
            let barriers = [end - 16, end - 8];
            return format!(
                "{TENSOR_COLUMNS} tensor columns, peer sums at {sums:?}, projections at [0, 128], \
                 reduction at 0, peer inputs at bytes {inputs:?}, completion bytes {barriers:?}"
            );
        }

        let base = offset + self.bytes() - 8 * self.protocol.as_ref().unwrap().signal_count();
        let mut barriers = self.placement.slots().map(|slot| base + 8 * usize::from(slot)).to_vec();
        let signals = self.protocol.as_ref().unwrap().signal_count();
        barriers.extend((barriers.len()..signals).map(|slot| base + 8 * slot));
        let joins = self.placement.joins();
        let roles = self.roles();
        let matrix = roles.matrix_warp();
        let copy = roles.copy_warp();
        let sums = SUM_COLUMNS.map(|column| self.placement.column(column));
        let projections = self.projection_columns().map(|column| self.placement.column(column));
        let reduction = self.placement.column(self.reduction_column());
        let inputs = match &self.sources {
            Sources::SplitProducts(inputs) => {
                let layout = inputs.layout();
                if inputs.scaled().is_some() {
                    format!(", projection slot at relative byte {}", layout.changing(1))
                } else {
                    let slots = [0, 1].map(|i| layout.changing(i));
                    format!(", projection slots at relative bytes {slots:?}")
                }
            }
            _ => String::new(),
        };

        format!(
            "{TENSOR_COLUMNS} tensor columns, sums at {sums:?}, projections at {projections:?}, \
             reduction at {reduction}, row and reduction joins {joins:?}, completion bytes {barriers:?}{inputs}, \
             matrix warp {matrix}, copy warp {copy}"
        )
    }

    /// Describes the threads that have each role in a block.
    pub(super) fn participants(&self) -> String {
        if let Sources::WholeProducts { .. } = &self.sources {
            return format!(
                "copies and products by thread 0 of each block, rows and reduction by threads \
                 0..{WHOLE_PRODUCT_THREADS} of the first block, sums by threads 0..{WHOLE_PRODUCT_THREADS} of its peer"
            );
        }

        let roles = self.roles();
        let copies = if self.has_copy_warp() {
            format!("copies by thread {}", 32 * roles.copy_warp())
        } else {
            "no bulk copies".to_owned()
        };
        format!("{}, {copies}", roles.participants())
    }

    /// Describes the panel widths, issuing roles and dependencies that control overlap within each iteration.
    pub(super) fn description(&self) -> String {
        let width = self.channels.min(256);
        let panels = match &self.sources {
            Sources::WholeProducts { plan, .. } => {
                return format!(
                    "{WHOLE_PRODUCT_THREADS} threads per block, {} channels, {}",
                    self.channels,
                    plan.description()
                );
            }
            Sources::SplitProducts(inputs) => [inputs.columns(0), inputs.columns(1)],
            Sources::Scaled(_) => [self.channels; 2],
        };
        let copies = match &self.sources {
            Sources::WholeProducts { .. } => unreachable!(),
            Sources::SplitProducts(inputs) if inputs.split() => "split TMA copies",
            Sources::SplitProducts(inputs) if inputs.scaled().is_some() => "TMA copies and scale packing",
            Sources::SplitProducts(inputs) if inputs.wide == Some(WideBuffers::SeparateUpdates) => {
                "TMA copies with separate update slots and double-buffered row inputs"
            }
            Sources::SplitProducts(_) if self.row_copy_bytes != 0 => "TMA copies and double-buffered row inputs",
            Sources::SplitProducts(_) => "TMA copies",
            Sources::Scaled(_) => "scale packing without a copy issuer",
        };
        let copy = if self.has_copy_warp() { "copy" } else { "idle" };
        let roles = self.roles();
        let rows = roles.row_warps();
        let reductions = roles.reduction_warps();
        let order = self.protocol.as_ref().unwrap().order();
        let mask = if self.rows.masks_projection() { ", projection mask before row loads" } else { "" };
        format!(
            "{rows} row warps, {reductions} reduction warps, 1 {copy} warp, 1 matrix warp, {width} output channels per \
             cluster, projection panels {panels:?}, {copies}, {order}{mask}",
        )
    }

    /// Returns the matrix copies that need a tensor map, one per distinct combination of parameter and panel shape.
    /// The host entry point builds the maps in this order. If all products are block-scaled, there are none.
    ///
    /// The panels of a split `BF16` tile share their tensor map with the update that reads the same tile. All other
    /// split-product updates copy a box of a different shape and need a separate map.
    pub(super) fn matrices(&self) -> impl Iterator<Item = MatrixCopy> + '_ {
        let matrix = |index: usize| self.copies.loads()[index].matrix().unwrap();
        let mut copies = [None; 7];
        match &self.sources {
            Sources::WholeProducts { invariant, loads, .. } => {
                copies[0] = Some(*invariant);
                copies[1..3].copy_from_slice(&loads.map(|i| Some(matrix(i))));
            }
            Sources::SplitProducts(inputs) => {
                for i in 0..2 {
                    if let Projection::Ordinary { fixed, load } = inputs.projections[i] {
                        copies[i] = Some(fixed.panel([fixed.shape()[0] / 2, inputs.columns(i)]));
                        let columns = if inputs.split() { 128 } else { inputs.columns(i) };
                        copies[i + 2] = Some(matrix(load).panel([64, columns]));
                    }
                    if !inputs.split() {
                        copies[i + 5] = Some(matrix(inputs.updates[i]).panel([128, inputs.block_columns()]));
                    }
                }
                copies[4] = Some(inputs.reduction.panel([inputs.reduction.shape()[0], inputs.block_columns()]));
            }
            Sources::Scaled(_) => {}
        }

        // A matrix used by both projections or both updates needs only one map for each panel shape.
        for i in 1..copies.len() {
            if copies[..i].contains(&copies[i]) {
                copies[i] = None;
            }
        }
        copies.into_iter().flatten()
    }

    /// Returns the global destination of the third product, from which the host entry point builds its tensor map.
    pub(super) fn reduction(&self) -> Option<Reduction> {
        (!self.contiguous).then_some(self.reduction)
    }

    /// Returns the size in bytes of the shared allocation that holds the matrices, the reduction buffers, the tiles
    /// with one value per row and the completion barriers, in this order. Each of these tiles holds 128 values of 32
    /// bits and each barrier occupies 8 bytes. When the copy warp stages the row inputs, a second slot holds the
    /// next iteration's tiles. The whole-product schedule needs one barrier for products and one for copies.
    fn bytes(&self) -> usize {
        let signals = self.protocol.as_ref().map_or(2, Protocol::signal_count);
        let rows = self.sources.row_loads(&self.copies).map(|load| load.bytes()).sum::<usize>();
        self.sources.row_offset() + rows + self.row_copy_bytes + signals * 8
    }

    /// Returns the loop body and its resources for the compiler report. Both blocks allocate the same amount of shared
    /// memory, so in the whole-product schedule the size reflects the larger of the two requirements.
    pub(super) fn resources(&self) -> (RegionId, LoopResources) {
        let usage = LoopResources { stages: 2, matrix_groups: 0, shared_bytes: self.bytes(), columns: TENSOR_COLUMNS };
        (self.body(), usage)
    }

    /// Replaces the storage that ordinary planning assigned to each instruction.
    ///
    /// The new plan keeps the shared buffers of the setup instructions, adds one word for the address of the tensor
    /// memory allocation and ends with one byte buffer for everything that [`Self::bytes`] counts. That buffer starts
    /// at a multiple of [`MATRIX_ALIGNMENT`] and its index becomes [`Plan::pipeline_barriers`]. The function also
    /// clears the ordinary copy pipelines, bulk stores and scratch allocations. With 512 channels, it doubles the
    /// number of clusters and assigns 256 output columns to each.
    ///
    /// # Errors
    ///
    /// Returns an error at the loop if the synchronization of a split-product schedule cannot be proved or if the
    /// shared memory layout would move pinned inputs, and an error if a block would need more than `maximum` bytes.
    pub(super) fn assign<Extension: KernelExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        plan: &mut Plan,
        maximum: usize,
    ) -> Result<(), Error> {
        let entry = kernel.definition().body().entry_region_ref();
        let provenance = entry.instructions()[self.id.index()].provenance();
        let mut storage = Vec::new();
        for (index, instruction) in entry.instructions().iter().enumerate() {
            if self.setup(index) {
                for &output in instruction.outputs() {
                    let id = ValueId::new(entry.id(), output);
                    if let Ok(i) = plan.storage.binary_search_by_key(&id, |(id, _)| *id) {
                        storage.push(plan.storage[i].clone());
                    }
                }
            }
        }
        storage.push((slot(0), ArrayType::scalar(DataType::U32)));
        storage.sort_by_key(|(id, _)| *id);

        let allocate = |bytes| {
            let mut buffers = storage.iter().map(|(_, array)| (array.clone(), 16)).collect::<Vec<_>>();
            buffers.push((ArrayType::new_static(DataType::U8, [bytes]), MATRIX_ALIGNMENT));
            SharedMemory::new(buffers, maximum)
        };
        if let Some(layout) = &self.warp_layout {
            self.validate_warps(layout)?;
            plan.apply_warp_layout(layout);
        }
        let mut memory = allocate(self.bytes());
        if (self.contiguous
            || self.placement.shared_projection().is_some()
            || self.protocol.as_ref().is_some_and(Protocol::reader_handoff))
            && let Err(error) = memory
        {
            // Reusing the projection slots here would discard the requested issuer order.
            return Err(error);
        }

        // Separate update slots cost two panels but save one pair of reduction slabs. Reusing the projection slots
        // changes their last readers. Rebuild the automatic transfer order before checking dependencies.
        if matches!(memory, Err(Error::SharedMemory { .. }))
            && let Sources::SplitProducts(inputs) = &mut self.sources
            && inputs.wide == Some(WideBuffers::SeparateUpdates)
        {
            inputs.wide = Some(WideBuffers::PairedReduction);
            self.protocol = Some(Protocol::new(self, true, None));
            memory = allocate(self.bytes());
        }

        // Drop the second row slot before giving up the paired reduction.
        if matches!(memory, Err(Error::SharedMemory { .. })) && self.row_copy_bytes != 0 {
            self.row_copy_bytes = 0;
            memory = allocate(self.bytes());
        }

        if matches!(memory, Err(Error::SharedMemory { .. }))
            && let Sources::SplitProducts(inputs) = &mut self.sources
            && inputs.wide == Some(WideBuffers::PairedReduction)
        {
            inputs.wide = Some(WideBuffers::Compact);
            memory = allocate(self.bytes());
        }
        plan.shared_memory = memory?;

        if let Some(protocol) = &self.protocol {
            protocol
                .validate(self, self.copies.range().len(), self.verify)
                .map_err(|error| error.at_instruction(self.id, provenance))?;
        }

        // The matrix buffer has the strictest alignment and normally starts at zero. Declaration order can
        // move it when only that layout fits. A pin is absolute, so that fallback must preserve its address.
        if let Sources::WholeProducts { plan: order, .. } = &self.sources
            && order.has_pinned_inputs()
            && plan.shared_memory.offsets[storage.len()] != 0
        {
            let message = "the shared memory layout would move pinned peer inputs";
            return Err(Error::Invalid { message: message.into() }.at_instruction(self.id, provenance));
        }

        if self.channels == 512 {
            plan.channel_groups = Some((2, 256));
            plan.parallel_count *= 2;
        }

        plan.pipeline_barriers = Some(storage.len());
        plan.storage = storage;
        plan.instruction_scratch.clear();
        plan.pipelines.clear();
        plan.bulk_stores.clear();
        plan.pipeline_loads.clear();
        for load in self.copies.loads().iter().filter(|load| load.matrix().is_some()) {
            plan.pipeline_loads.insert(load.instruction(), LoopLoad::Matrix);
        }

        Ok(())
    }

    /// Emits the loop and the final stores of both sums.
    ///
    /// The function first computes the number of iterations by clamping any runtime limit to the range from zero to the
    /// constant bound. Both blocks must see the same clamped count because they meet in every iteration. It then emits
    /// the whole-product schedule or the verified protocol of the four cooperating roles.
    ///
    /// # Parameters
    ///
    ///   - `lowering`: Resources and native operations for this kernel.
    ///   - `block`: MLIR block that receives the operations.
    ///   - `entry`: Entry region of the kernel, which contains the loop.
    ///   - `values`: Lowered values of the entry region, indexed by atom. It must contain the references to the kernel
    ///     parameters and the outputs of all retained setup instructions.
    pub(super) fn emit<'c, 't, Extension: KernelExtension>(
        &self,
        lowering: &mut Lowering<'c, 't>,
        block: &mut DetachedBlock<'c, 't>,
        entry: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        let location = lowering.location;
        let word = lowering.mlir_context.signless_integer_type(32);
        let instruction = &entry.instructions()[self.id.index()];
        let body = entry.with_id(instruction.regions()[1])?;
        let copies = &self.copies;
        let mut captures = Vec::new();
        let mut inputs = Vec::new();
        for (i, &input) in instruction.inputs().iter().enumerate() {
            let mut capture = values[input.index()].clone();
            if i != copies.counter() {
                match &mut capture {
                    Some(Lowered::Array(buffer)) if buffer.r#type.rank() == 0 => {
                        let scalar = lowering.read_scalar(block, buffer)?;
                        buffer.storage = Storage::View(Rc::new(ScalarView::Uniform(scalar)));
                        inputs.push((body.input_ids()[i], scalar));
                    }
                    Some(Lowered::Dimension(value)) => inputs.push((body.input_ids()[i], *value)),
                    _ => {}
                }
            }

            captures.push(capture);
        }

        let mut count = lowering.literal(block, DataType::I64, copies.range().end as u64)?;
        if let Some(limit) = copies.limit() {
            let limit = captures[limit].as_ref().unwrap().array();
            let value =
                lowering.widen_index_scalar(block, limit.uniform_scalar().unwrap(), limit.r#type.data_type())?;
            let zero = lowering.literal(block, DataType::I64, 0)?;
            let value = append(block, arith::maxsi(value, zero, location)?)?;
            count = append(block, arith::minsi(count, value, location)?)?;
        }

        let count = append(block, arith::trunci(count, word, location)?)?;
        if let Some(protocol) = &self.protocol {
            protocol.emit(lowering, block, self, body, values, &captures, inputs, count)
        } else {
            lowering.whole_products(block, self, body, values, &captures, inputs, count)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayElement, ArrayIrOperation, ArrayOperation, ArrayType, DataType, OneOperation, bf16, f16};
    use ryft_kernels::{
        KernelCompilationError, KernelCompiler, KernelCompilerConfiguration, KernelDefinition, KernelOperation,
        KernelSchedule, KernelSetting,
    };
    use ryft_macros::kernel;
    use ryft_mlir::dialects::nvvm::CtaGroupKind;
    use ryft_mlir::{Attribute, Context, Module, Operation};

    #[cfg(feature = "xla")]
    use ryft_core::{Array, ArrayIrType, ConvertElementType};
    #[cfg(feature = "xla")]
    use ryft_xla::KernelCompilerBinding;

    use crate::kernels::gpu::authoring::tmem_scaled_matmul;
    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, constant_offset, deserialize, integer_constant, loop_id, producer,
    };
    use crate::kernels::gpu::lowering::{EntrySchedule, Plan};
    use crate::kernels::gpu::scheduling::explicit::{RowPublication, Schedule};
    use crate::kernels::gpu::scheduling::placement::{SplitProductPlacement, TensorColumn, TensorView};
    use crate::kernels::gpu::scheduling::work::LoopWork;
    use crate::kernels::gpu::scheduling::{LoopSchedule, ProductSchedule};
    use crate::kernels::gpu::tests::{named_operations, operations};
    use crate::kernels::gpu::{Compiler, Error, GpuExtension, GpuOperation, Launch, Mma, Options, Target};

    #[cfg(feature = "xla")]
    use crate::kernels::gpu::lowering::dual::scaled::tests::scaled_definition;
    #[cfg(feature = "xla")]
    use crate::kernels::gpu::tests::{gpu_session, run_gpu_kernel_outputs};
    #[cfg(feature = "xla")]
    use crate::xla::MosaicGpuCustomCallAdapter;

    /// Makes the full shared memory budget of a Blackwell block available to both two-block schedules.
    pub(super) fn target() -> Target {
        Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap()
    }

    /// Pins the two-block launch while allowing the compiler to select the compatible product schedule.
    pub(super) fn cluster_options(threads: u32) -> Options {
        let launch = Launch::new(threads).unwrap().with_blocks_per_cluster(2).unwrap();
        Options::default().with_launch(launch).with_mma(Mma::Tmem)
    }

    /// Builds two projections, two running sums and a reduction with a runtime iteration limit.
    pub(super) fn project_definition<const WIDTH: usize>() -> KernelDefinition<GpuOperation> {
        project_rows_definition::<128, WIDTH>()
    }

    /// Varies the height of the sums independently of the 128 rows of the reduction.
    pub(super) fn project_rows_definition<const ROWS: usize, const WIDTH: usize>() -> KernelDefinition<GpuOperation> {
        bounded_rows_definition::<ROWS, WIDTH, 2>()
    }

    /// The longer fixture exercises repeated phase reuse in an actual lowered loop.
    pub(super) fn bounded_rows_definition<const ROWS: usize, const WIDTH: usize, const VISITS: usize>()
    -> KernelDefinition<GpuOperation> {
        fragment_definition::<ROWS, WIDTH, VISITS, 0>()
    }

    /// Each of the two row publications first reads a different vector.
    pub(super) fn paired_rows_definition() -> KernelDefinition<GpuOperation> {
        fragment_definition::<256, 128, 7, 5>()
    }

    /// Store 0 is ordinary, 1 uses the contiguous layout, 2 has the wrong permutation, 3 adds a gap, 4 omits the last
    /// destination tile, 5 adds a second row vector and 6 masks the first projection.
    pub(super) fn fragment_definition<
        const ROWS: usize,
        const WIDTH: usize,
        const VISITS: usize,
        const STORE: usize,
    >() -> KernelDefinition<GpuOperation> {
        /// Reuses each projection's input tile in a sum and the first sum's weights in a reduction.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(tile = 2, column = 2))]
        fn project<const ROWS: usize, const WIDTH: usize, const VISITS: usize, const STORE: usize>(
            #[input(data_type = BF16, rank = 2, block = [ROWS, WIDTH], index = [tile, column])] left: &Array,
            #[input(data_type = BF16, rank = 2, block = [ROWS, WIDTH], index = [tile, column])] right: &Array,
            #[input(data_type = BF16, rank = 2)] first: &Array,
            #[input(data_type = BF16, rank = 2)] second: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[inout(data_type = F32, rank = 2)] totals: &mut Array,
            #[input(data_type = F32, rank = 2)] offsets: &Array,
            #[output(data_type = BF16, shape = [2 * ROWS, 2 * WIDTH], block = [ROWS, WIDTH], index = [tile, column])]
            x: &mut Array,
            #[output(data_type = BF16, shape = [2 * ROWS, 2 * WIDTH], block = [ROWS, WIDTH], index = [tile, column])]
            y: &mut Array,
        ) {
            let left_matrix = left.load();
            let right_matrix = right.load();
            let first_tiles = first.tiles([128, WIDTH]).pad(0.0);
            let second_tiles = second.tiles([128, WIDTH]).pad(0.0);
            let offset_tiles = offsets.tiles([1, 128]).pad(0.0);
            let updates = totals.tiles([128, WIDTH]);
            let start = tile as u32;
            let index = column as u32;
            let end = limit.load() / scalar::<u32>(128);
            let count = end.maximum(start).minimum(scalar::<u32>(VISITS)) - start;

            let mut first_sum = zeros::<f32>([ROWS, WIDTH]);
            let mut second_sum = zeros::<f32>([ROWS, WIDTH]);
            let mut offset = 0u32;

            #[bound(VISITS)]
            while offset < count {
                let row = start + offset;
                let a = first_tiles.load([row, index]);
                let b = second_tiles.load([row, index]);

                // With square inputs the shapes alone cannot distinguish either transpose from an ordinary product.
                // Exercise both implicit transposes in that case, including the one on the reduction below.
                #[specialize]
                let projected = if WIDTH == 128 {
                    left_matrix.dot::<f32>(a, contracting = ([1], [1]))
                } else {
                    left_matrix.dot::<f32>(a.transpose([1, 0]))
                };
                #[specialize]
                let projection = if STORE == 5 {
                    projected + offset_tiles.load([index, row + scalar::<u32>(VISITS)])
                } else if STORE == 6 {
                    let rows = (iota::<u32>(ROWS) + start * scalar::<u32>(ROWS)).broadcast([ROWS, 128], [0]);
                    let columns = (iota::<u32>(128) + row * scalar::<u32>(128)).broadcast([ROWS, 128], [1]);
                    select(columns <= rows, projected, 0.0)
                } else {
                    projected
                };
                let other = right_matrix.dot::<f32>(b.transpose([1, 0]));
                #[specialize]
                let weight = if ROWS == 256 {
                    (projection * (other + offset_tiles.load([index, row]))) as bf16
                } else {
                    (projection * other) as bf16
                };
                #[specialize]
                let second_weight = if WIDTH == 512 { (projection + other) as bf16 } else { projection as bf16 };

                first_sum += weight.dot::<f32>(a);
                second_sum += second_weight.dot::<f32>(b);
                #[specialize]
                let partial = if WIDTH == 128 {
                    weight.dot::<f32>(left_matrix, contracting = ([0], [0]))
                } else {
                    weight.transpose([1, 0]).dot::<f32>(left_matrix)
                };
                #[specialize]
                if STORE == 0 || STORE == 5 || STORE == 6 {
                    updates.reduce_sum([row, index], partial);
                } else {
                    let flat = partial.reshape([2, 64, 2, 16, 4]);
                    #[specialize]
                    let stored =
                        if STORE == 2 { flat.transpose([0, 3, 1, 2, 4]) } else { flat.transpose([0, 3, 2, 1, 4]) };
                    let target = index * scalar::<u32>(VISITS) + row;
                    updates.reduce_sum([target, 0u32], stored.reshape([128, WIDTH]));
                }
                offset += 1u32;
            }

            x.store(first_sum as bf16);
            y.store(second_sum as bf16);
        }

        let fixed = ArrayType::new_static(DataType::BF16, [2 * ROWS, 2 * WIDTH]);
        let changing = ArrayType::new_static(DataType::BF16, [128 * VISITS, 2 * WIDTH]);
        let limit = ArrayType::scalar(DataType::U32);
        let stride = if matches!(STORE, 0 | 3 | 5 | 6) { 2 * WIDTH } else { WIDTH };
        let tiles = match STORE {
            0 | 5 | 6 => VISITS,
            4 => 2 * VISITS - 1,
            _ => 2 * VISITS,
        };
        let totals = ArrayType::new_static(DataType::F32, [128 * tiles, stride]);
        let offsets = ArrayType::new_static(DataType::F32, [2, 128 * VISITS * if STORE == 5 { 2 } else { 1 }]);
        project::definition::<ROWS, WIDTH, VISITS, STORE>(
            &fixed, &fixed, &changing, &changing, &limit, &totals, &offsets,
        )
        .unwrap()
    }

    /// Checks that pinning the launch selects the same implementation as requiring the two-block schedule.
    pub(super) fn lower<'c, 't, Extension: GpuExtension>(
        context: &'c Context<'t>,
        definition: &KernelDefinition<Extension>,
        selection: ProductSchedule,
    ) -> Module<'c, 't> {
        let (threads, family) = match selection {
            ProductSchedule::WholeProducts => (128, "whole_products"),
            ProductSchedule::SplitProducts => (448, "split_products"),
            ProductSchedule::SingleBlock => unreachable!(),
        };
        let kernel = definition.verify().unwrap();
        let target = target();
        let schedule = KernelSchedule::new();
        let pinned = cluster_options(threads);
        let required = Options::default().with_mma(Mma::Tmem).with_loop_schedule(LoopSchedule::Products(selection));

        let report = Compiler.report(&kernel, &target, &required, &schedule);
        assert_eq!(report, Compiler.report(&kernel, &target, &pinned, &schedule));
        assert_eq!(report.settings()["loop_schedule"], KernelSetting::Applied(family.into()));
        if selection == ProductSchedule::SplitProducts {
            report.require_applied("split_product_protocol").unwrap();
        }

        let module = Compiler.module(context, &kernel, &target, &pinned, &schedule).unwrap();
        let [launch] = named_operations(&module, "gpu.launch");
        assert_eq!(integer_constant(launch.operand_value(4).unwrap()), i64::from(threads));
        assert_eq!(integer_constant(launch.operand_value(7).unwrap()), 2);
        module
    }

    /// Projects one streamed and one resident tile before rounding both row expressions to `F8E4M3FN`.
    pub(super) fn mixed_definition<T: ArrayElement>() -> KernelDefinition {
        /// Combines `T` and `F8E4M3FN` projections and uses `F8E4M3FN` inputs for both sums and the reduction.
        #[kernel(crate = "ryft_kernels", grid(tile = 2))]
        fn project<T: ArrayElement>(
            #[input(data_type = T, rank = 2, block = [128, 512], index = [tile, 0])] left_input: &Array,
            #[input(data_type = F8E4M3FN, rank = 2, block = [128, 512], index = [tile, 0])] right_input: &Array,
            #[input(data_type = F8E4M3FN, rank = 2, block = [128, 512], index = [tile, 0])] factor_input: &Array,
            #[input(data_type = T, rank = 2)] first_input: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] second_input: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] third_input: &Array,
            #[inout(data_type = F32, rank = 2)] totals: &mut Array,
            #[output(data_type = BF16, shape = [256, 512], block = [128, 512], index = [tile, 0])] x: &mut Array,
            #[output(data_type = BF16, shape = [256, 512], block = [128, 512], index = [tile, 0])] y: &mut Array,
        ) {
            let left = left_input.load();
            let right = right_input.load();
            let factor = factor_input.load();
            let first = first_input.tiles([128, 512]).pad(0.0);
            let second = second_input.tiles([128, 512]).pad(0.0);
            let third = third_input.tiles([128, 512]).pad(0.0);
            let updates = totals.tiles([128, 512]);

            let mut sum = zeros::<f32>([128, 512]);
            let mut other = zeros::<f32>([128, 512]);
            let mut row = 0u32;

            #[bound(2)]
            while row < 2u32 {
                let a = first.load([row, 0u32]);
                let b = second.load([row, 0u32]);
                let c = third.load([row, 0u32]);
                let u = left.dot::<f32>(a.transpose([1, 0]));
                let v = right.dot::<f32>(b.transpose([1, 0]));
                let product = (u * v).maximum(-448.0).minimum(448.0) as f8e4m3fn;
                let weight = u.maximum(-448.0).minimum(448.0) as f8e4m3fn;
                sum += product.dot::<f32>(c);
                other += weight.dot::<f32>(b);
                updates.reduce_sum([row, 0u32], product.transpose([1, 0]).dot::<f32>(factor));
                row += 1u32;
            }

            x.store((sum * 0.5f32) as bf16);
            y.store((other * 0.25f32) as bf16);
        }

        let wide = ArrayType::new_static(T::data_type(), [256, 512]);
        let narrow = ArrayType::new_static(DataType::F8E4M3FN, [256, 512]);
        let totals = ArrayType::new_static(DataType::F32, [256, 512]);
        project::definition::<T>(&wide, &narrow, &narrow, &wide, &narrow, &narrow, &totals).unwrap()
    }

    /// Combines one packed `NVFP4` projection with ordinary `F8E4M3FN` products for everything else.
    pub(super) fn scaled_projection_definition() -> KernelDefinition<GpuOperation> {
        /// Uses the sum and difference of an ordinary projection and an `NVFP4` projection as weights.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn project(
            #[input(data_type = U8, rank = 2)] fixed: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] scales: &Array,
            #[input(data_type = U8, rank = 2)] changing: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] blocks: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] left: &Array,
            #[input(data_type = F8E5M2, rank = 2)] right: &Array,
            #[inout(data_type = F32, rank = 2)] totals: &mut Array,
            #[output(data_type = BF16, shape = [128, 128])] x: &mut Array,
            #[output(data_type = BF16, shape = [128, 128])] y: &mut Array,
        ) {
            let elements = fixed.load();
            let factors = scales.load();
            let matrix = left.load();
            let codes = changing.tiles([128, 64]).pad(0);
            let groups = blocks.tiles([128, 8]).pad(1);
            let rows = right.tiles([128, 128]).pad(0);
            let updates = totals.tiles([128, 128]);

            let mut first = zeros::<f32>([128, 128]);
            let mut second = zeros::<f32>([128, 128]);
            let mut index = 0u32;

            #[bound(2)]
            while index < 2u32 {
                let input = rows.load([index, 0u32]);
                let a = matrix.dot::<f32>(input.transpose([1, 0]));
                let b = tmem_scaled_matmul(elements, codes.load([index, 0u32]), factors, groups.load([index, 0u32]));
                let sum = (a + b).maximum(-448.0).minimum(448.0) as f8e4m3fn;
                let difference = (a - b).maximum(-448.0).minimum(448.0) as f8e4m3fn;

                first += sum.dot::<f32>(input);
                second += difference.dot::<f32>(input);
                updates.reduce_sum([index, 0u32], sum.transpose([1, 0]).dot::<f32>(matrix));
                index += 1u32;
            }

            x.store(first as bf16);
            y.store(second as bf16);
        }

        project::definition(
            &ArrayType::new_static(DataType::U8, [128, 64]),
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 8]),
            &ArrayType::new_static(DataType::U8, [256, 64]),
            &ArrayType::new_static(DataType::F8E4M3FN, [256, 8]),
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 128]),
            &ArrayType::new_static(DataType::F8E5M2, [256, 128]),
            &ArrayType::new_static(DataType::F32, [256, 128]),
        )
        .unwrap()
    }

    /// Fixture with an in-loop reduction and two terminal stores in reverse sum order. Cases 1 through 4 introduce a wrong
    /// layout, incomplete tile, padded row and repeated destination.
    pub(super) fn terminal_definition<const CASE: usize>() -> KernelDefinition<GpuOperation> {
        /// Accumulates two products and writes their terminal reductions in reverse order.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(tile = 2))]
        fn product<const CASE: usize>(
            #[input(data_type = BF16, rank = 2, block = [256, 128], index = [tile, 0])] left: &Array,
            #[input(data_type = BF16, rank = 2, block = [256, 128], index = [tile, 0])] right: &Array,
            #[input(data_type = BF16, rank = 2)] first: &Array,
            #[input(data_type = BF16, rank = 2)] second: &Array,
            #[inout(data_type = F32, rank = 2)] totals: &mut Array,
            #[inout(data_type = F32, rank = 2)] accumulators: &mut Array,
            #[inout(data_type = F32, rank = 2)] other: &mut Array,
        ) {
            let l = left.load();
            let r = right.load();
            let a_tiles = first.tiles([128, 128]).pad(0.0);
            let b_tiles = second.tiles([128, 128]).pad(0.0);
            let reductions = totals.tiles([128, 128]);
            let x = accumulators.tiles([256, 128]);
            let y = other.tiles([256, 128]);
            let target = tile as u32;
            let mut first_sum = zeros::<f32>([256, 128]);
            let mut second_sum = zeros::<f32>([256, 128]);
            let mut row = 0u32;

            #[bound(4)]
            while row < 4u32 {
                let a = a_tiles.load([row, 0u32]);
                let b = b_tiles.load([row, 0u32]);
                let projection = l.dot::<f32>(a, contracting = ([1], [1]));
                let other_projection = r.dot::<f32>(b, contracting = ([1], [1]));
                let weight = (projection * other_projection) as bf16;
                first_sum += weight.dot::<f32>(a);
                second_sum += (projection as bf16).dot::<f32>(b);
                let partial = weight.dot::<f32>(l, contracting = ([0], [0]));
                let transposed = partial.reshape([2, 64, 2, 16, 4]).transpose([0, 3, 2, 1, 4]);
                reductions.reduce_sum([row, 0u32], transposed.reshape([128, 128]));
                row += 1u32;
            }

            let packed = second_sum.reshape([2, 128, 32, 4]);
            #[specialize]
            let transposed = if CASE == 1 { packed.transpose([0, 1, 3, 2]) } else { packed.transpose([0, 2, 1, 3]) };
            y.reduce_sum([target, 0u32], transposed.reshape([256, 128]));
            let result = first_sum.reshape([2, 128, 32, 4]).transpose([0, 2, 1, 3]).reshape([256, 128]);
            #[specialize]
            if CASE == 4 {
                y.reduce_sum([target, 0u32], result);
            } else {
                x.reduce_sum([target, 0u32], result);
            }
        }

        let input = ArrayType::new_static(DataType::BF16, [512, 128]);
        let output = ArrayType::new_static(DataType::F32, [512, 128]);
        let other = ArrayType::new_static(
            DataType::F32,
            match CASE {
                2 => [511, 128],
                3 => [512, 256],
                _ => [512, 128],
            },
        );
        product::definition::<CASE>(&input, &input, &input, &input, &output, &output, &other).unwrap()
    }

    #[test]
    fn test_dual_products_new() {
        let definition = project_definition::<256>();
        let kernel = definition.verify().unwrap();
        let target = target();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();

        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert!(plan.entry.dual().unwrap().is_split_products());
        assert_eq!(plan.launch, Launch::new(448).unwrap().with_blocks_per_cluster(2).unwrap());
        assert_eq!(plan.pipeline_stages(), 2);

        let compiled = Compiler.compile(&kernel, &target, &options, &schedule).unwrap();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let context = Context::new();
        let module = deserialize(&context, compiled.module());
        let [launch] = named_operations(&module, "gpu.launch");

        assert_eq!(compiled.launch(), plan.launch);
        assert_eq!(report.settings()["threads_per_block"], KernelSetting::Applied("448".into()));
        assert_eq!(report.settings()["blocks_per_cluster"], KernelSetting::Applied("2".into()));
        assert_eq!(integer_constant(launch.operand_value(4).unwrap()), i64::from(plan.launch.threads_per_block()));
        assert_eq!(integer_constant(launch.operand_value(7).unwrap()), i64::from(plan.launch.blocks_per_cluster()));

        // Even the correct warp count cannot satisfy a two-block request in a single block.
        let required = options.clone().with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
        let pinned = required.clone().with_launch(Launch::new(448).unwrap());
        let reason = "`Products(SplitProducts)` requires `Mma::Tmem`, 2 blocks per cluster and 448 threads per block";
        assert!(matches!(
            Compiler.admit(&kernel, &target, &pinned, &schedule),
            Err(KernelCompilationError::Compiler(Error::Invalid { message })) if message == reason,
        ));

        // Only the whole-product schedule can preload non-zero sums. Keep every other part of the loop unchanged.
        let program = definition
            .body()
            .map_operations(|operation| match operation {
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Zero(zero)))
                    if zero.r#type().data_type() == DataType::F32 =>
                {
                    let one = OneOperation::new(zero.r#type().clone());
                    Ok(KernelOperation::Portable(ArrayIrOperation::from(one)))
                }
                operation => Ok(operation.clone()),
            })
            .unwrap();
        let definition = KernelDefinition::new(definition.operation().clone(), program).unwrap();
        let kernel = definition.verify().unwrap();

        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert!(!plan.entry.dual().unwrap().is_split_products());
        assert_eq!(plan.launch, Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap());
        assert_eq!(plan.pipeline_stages(), 2);

        // A required schedule must report the failed constraint instead of trying the other decomposition.
        let error = Compiler.admit(&kernel, &target, &required, &schedule).unwrap_err();
        let KernelCompilationError::Unsupported { location: Some(location), requested, source, .. } = error else {
            panic!()
        };
        assert_eq!(location.instruction(), loop_id(&definition));
        assert_eq!(requested, "cannot apply `Products(SplitProducts)` (requires both sums to start at zero)");

        // Only automatic selection explains the fallback. The resulting whole products share one tuning trial.
        let whole = options.clone().with_loop_schedule(LoopSchedule::Products(ProductSchedule::WholeProducts));
        let automatic = Compiler.report(&kernel, &target, &options, &schedule);
        let report = Compiler.report(&kernel, &target, &whole, &schedule);
        let reason = format!("SplitProducts: {} at {location}", source.unwrap());
        assert_eq!(automatic, Compiler.report(&kernel, &target, &options, &schedule));
        assert_eq!(automatic.settings()["schedule_fallback"], KernelSetting::Ignored(reason));
        assert_eq!(report.settings().get("schedule_fallback"), None);

        let key = Compiler.code_generation_key(&target, &options, &automatic).unwrap();
        let required_key = Compiler.code_generation_key(&target, &whole, &report).unwrap();
        assert_eq!(key, required_key);
        assert_eq!(automatic.tuning_key(key).unwrap(), report.tuning_key(required_key).unwrap());

        // The product schedules cannot issue an `F16` projection.
        let definition = mixed_definition::<f16>();
        let error = Compiler.admit(&definition.verify().unwrap(), &target, &required, &schedule).unwrap_err();
        let KernelCompilationError::Unsupported { requested, .. } = error else { panic!() };
        let reason = "requires aligned matrix windows with 128 rows and matching channels";
        assert_eq!(requested, format!("cannot apply `Products(SplitProducts)` ({reason})"));
    }

    #[test]
    fn test_dual_products_new_wide_rows() {
        let definition = project_rows_definition::<256, 128>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let target = target();
        let schedule = KernelSchedule::new();

        // The largest layout keeps the projection and update inputs live together. The next two keep both pairs of
        // reduction slabs. Only the smallest shares the slabs between bulk groups.
        let options = cluster_options(448).with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
        let separate = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        let limit = schedule.with_maximum_scratch_bytes(separate.shared_memory.bytes - 1);
        let prefetched = Plan::new(&kernel, &target, &options, &limit).unwrap();
        let limit = schedule.with_maximum_scratch_bytes(prefetched.shared_memory.bytes - 1);
        let paired = Plan::new(&kernel, &target, &options, &limit).unwrap();
        let limited = schedule.with_maximum_scratch_bytes(200 * 1024);
        let compact = Plan::new(&kernel, &target, &options, &limited).unwrap();
        assert_eq!(separate.shared_memory.bytes, prefetched.shared_memory.bytes + 16 * 1024);
        assert_eq!(prefetched.shared_memory.bytes, paired.shared_memory.bytes + 128 * 4);
        assert_eq!(paired.shared_memory.bytes, compact.shared_memory.bytes + 16 * 1024);

        // The built-in order reuses the second projection. A partial pin of the reduction therefore moves the whole
        // second projection, including its packed inputs.
        let shared = SplitProductPlacement::sharing_reduction(1, |pins| {
            pins.tensor(TensorView::Reduction, TensorColumn::new(64)?)
        })
        .unwrap();
        let request = Schedule::split_products(&step, RowPublication::Early, shared).unwrap();
        let placed = cluster_options(448).with_loop_schedule(request);
        let plan = Plan::new(&kernel, &target, &placed, &schedule).unwrap();
        let EntrySchedule::Dual(products) = plan.entry else { panic!("expected split products") };
        assert!(products.placement(0).contains("projections at [256, 0], reduction at 64"));

        let narrow = project_rows_definition::<128, 128>();
        let narrow = narrow.verify().unwrap();
        let narrow_work = LoopWork::new(&narrow).unwrap();
        let narrow_step = narrow_work.entry().only_loop().unwrap();
        let request = Schedule::split_products(&narrow_step, RowPublication::Early, shared).unwrap();
        let error = Compiler
            .admit(&narrow, &target, &cluster_options(448).with_loop_schedule(request), &schedule)
            .unwrap_err();
        let KernelCompilationError::Unsupported { requested, .. } = error else { panic!() };
        assert!(requested.contains("shared reduction storage requires 256 projection rows"));

        // A pin that is valid for 128 rows would put the second projection in the middle of the first one.
        let placement =
            SplitProductPlacement::new(|pins| pins.tensor(TensorView::Projection(1), TensorColumn::new(320)?)).unwrap();
        let default = SplitProductPlacement::default();
        let order = "tensor pins for 256 projection rows require shared reduction storage";
        let early = "256 projection rows require early row publication";
        for (publication, placement, reason) in
            [(RowPublication::Early, placement, order), (RowPublication::Together, default, early)]
        {
            let request = Schedule::split_products(&step, publication, placement).unwrap();
            let options = cluster_options(448).with_loop_schedule(request);
            let error = Compiler.admit(&kernel, &target, &options, &schedule).unwrap_err();
            let KernelCompilationError::Unsupported { requested, .. } = error else { panic!() };
            assert_eq!(requested, format!("cannot apply `Products(SplitProducts)` ({reason})"));
        }
    }

    #[test]
    fn test_dual_products_new_tuning_key() {
        let definition = project_definition::<256>();
        let kernel = definition.verify().unwrap();
        let target = target();
        let schedule = KernelSchedule::new();

        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let order = Schedule::split_products(&step, RowPublication::Early, SplitProductPlacement::default()).unwrap();

        let options = Options::default().with_mma(Mma::Tmem);
        let pinned = cluster_options(448);
        let split = options.clone().with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts));
        let explicit = options.clone().with_loop_schedule(order);
        let whole = options.clone().with_loop_schedule(LoopSchedule::Products(ProductSchedule::WholeProducts));

        // Each request has different constraints before admission.
        let choices = [&options, &pinned, &split, &explicit, &whole];
        let requests = choices.map(|choice| Compiler.configuration_key(&target, choice, &schedule).unwrap());
        assert_eq!(requests.iter().collect::<HashSet<_>>().len(), choices.len());

        // Only the last request changes the launch and the products each block issues.
        let [automatic, pinned, split, explicit, whole] = choices.map(|choice| {
            let report = Compiler.report(&kernel, &target, choice, &schedule);
            let key = Compiler.code_generation_key(&target, choice, &report).unwrap();
            let trial = report.tuning_key(key.clone()).unwrap();
            (key, trial)
        });
        assert_eq!(automatic, pinned);
        assert_eq!(automatic, split);
        assert_eq!(automatic, explicit);
        assert_ne!(automatic.0, whole.0);
        assert_ne!(automatic.1, whole.1);
    }

    #[test]
    fn test_dual_products_new_scratch_limit() {
        let definition = project_definition::<128>();
        let kernel = definition.verify().unwrap();
        let target = target();
        let options = cluster_options(448);
        let schedule = KernelSchedule::new().with_maximum_scratch_bytes(0);

        // Ordinary tensor memory lowering cannot use this launch. Keep the split schedule's resource diagnostic.
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert!(matches!(report.settings()["maximum_scratch_bytes"], KernelSetting::Rejected { .. }));
        assert!(matches!(
            &report.settings()["blocker[maximum_scratch_bytes]"],
            KernelSetting::Rejected { requested, .. } if requested == "0 bytes",
        ));

        // The fallback explains the ordinary launch, since `loop_schedule` already has the error of the split schedule.
        assert!(matches!(
            &report.settings()["schedule_fallback"],
            KernelSetting::Ignored(reason)
                if reason.starts_with("two blocks of 448 threads: ") && !reason.contains("SplitProducts"),
        ));
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule),
            Err(Error::SharedMemory { maximum: 0, .. })
        ));
    }

    #[test]
    fn test_dual_products_new_pipeline_stages() {
        let definition = project_definition::<256>();
        let target = target();
        for (threads, selection) in [(128, ProductSchedule::WholeProducts), (448, ProductSchedule::SplitProducts)] {
            let options = cluster_options(threads).with_loop_schedule(LoopSchedule::Products(selection));
            for stages in (1..=3).map(|stages| NonZeroUsize::new(stages).unwrap()) {
                let program = definition
                    .body()
                    .map_operations(|operation| match operation {
                        KernelOperation::Portable(ArrayIrOperation::While(operation)) => {
                            let operation = operation.with_pipeline_stages(stages);
                            Ok(KernelOperation::Portable(ArrayIrOperation::While(operation)))
                        }
                        operation => Ok(operation.clone()),
                    })
                    .unwrap();
                let hinted = KernelDefinition::new(definition.operation().clone(), program).unwrap();

                // The loop's own count overrides the kernel schedule, which only applies to a loop without one.
                let default = KernelSchedule::new();
                let serial = default.with_pipeline_stages(NonZeroUsize::MIN);
                let requested = default.with_pipeline_stages(stages);
                for (definition, schedule) in [(&hinted, default), (&hinted, serial), (&definition, requested)] {
                    let kernel = definition.verify().unwrap();
                    let result = Compiler.admit(&kernel, &target, &options, &schedule);

                    if stages.get() == 2 {
                        result.unwrap();
                        continue;
                    }

                    let KernelCompilationError::Unsupported { location: Some(location), requested, .. } =
                        result.unwrap_err()
                    else {
                        panic!()
                    };
                    assert_eq!(location.instruction(), loop_id(definition));
                    assert_eq!(
                        requested,
                        format!(
                            "cannot apply `{:?}` (requires two pipeline stages for the two-block product loop)",
                            options.loop_schedule(),
                        ),
                    );
                }
            }
        }
    }

    #[test]
    fn test_lowering_split_product_dual_products_with_one_output_panel() {
        let context = Context::new();
        let module = lower(&context, &project_definition::<128>(), ProductSchedule::SplitProducts);

        // Each block owns 64 output columns. Two pairs of 32-column transfers drain the reduction.
        let [launch] = named_operations(&module, "gpu.launch");
        assert_eq!(integer_constant(launch.operand_value(1).unwrap()), 8);
        let waits = named_operations::<3>(&module, "nvvm.cp.async.bulk.wait_group");
        assert_eq!(waits.map(|wait| wait.has_attribute("read")), [true, true, false]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_split_product_dual_products_with_wide_rows() {
        let context = Context::new();
        let module = lower(&context, &project_rows_definition::<256, 128>(), ProductSchedule::SplitProducts);

        // The 256-row updates read packed tensor memory. Only the 128-row reduction reads a transpose, and its
        // contraction spans all 256 rows of the exchanged tile.
        let mut updates = Vec::new();
        let mut reductions = 0;
        for operation in operations(&module) {
            if operation.name().as_str() != Ok("llvm.call_intrinsic") {
                continue;
            }
            match operation.string_attribute("intrin").unwrap().string().as_str().unwrap() {
                "llvm.nvvm.tcgen05.mma.tensor" => {
                    let descriptor = integer_constant(operation.operand_value(3).unwrap());
                    assert_eq!(((descriptor >> 24) & 31) * 16, 256);
                    updates.push(constant_offset(operation.operand_value(1).unwrap()));
                }
                "llvm.nvvm.tcgen05.mma.shared" => {
                    let descriptor = integer_constant(operation.operand_value(3).unwrap());
                    if descriptor & (1 << 15) != 0 {
                        assert_eq!(((descriptor >> 24) & 31) * 16, 128);
                        reductions += 1;
                    }
                }
                _ => {}
            }
        }

        // Each group must pack its 64 values within the columns it read. Each instruction reads eight
        // packed columns, starting a quarter of the way into the projection.
        let expected = [288, 416].into_iter().flat_map(|base| (0..8).map(move |step| base + step * 8));
        assert_eq!(updates, expected.collect::<Vec<_>>());
        assert_eq!(reductions, 16);
        let [copy] = named_operations(&module, "nvvm.cp.async.bulk.shared.cluster.shared.cta");
        assert_eq!(integer_constant(copy.operand_value(3).unwrap()), 128 * 64 * 2);
        assert_serializes(&module);
    }

    #[test]
    fn test_native_grid_split_products() {
        let context = Context::new();
        let definition = project_definition::<256>();
        let kernel = definition.verify().unwrap();
        let options = Options::default()
            .with_mma(Mma::Tmem)
            .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SplitProducts))
            .with_native_grid([4, 2, 1]);
        let module = Compiler.module(&context, &kernel, &target(), &options, &KernelSchedule::new()).unwrap();
        let [launch] = named_operations(&module, "gpu.launch");
        assert_eq!([1, 2, 3].map(|i| integer_constant(launch.operand_value(i).unwrap())), [4, 2, 1]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_split_product_dual_products() {
        let context = Context::new();
        for (definition, partitions) in [(project_definition::<256>(), 1), (project_definition::<512>(), 2)] {
            let module = lower(&context, &definition, ProductSchedule::SplitProducts);

            // Each of the four grid points needs one cluster per 256 output columns.
            let [launch] = named_operations(&module, "gpu.launch");
            assert_eq!(integer_constant(launch.operand_value(1).unwrap()), 8 * partitions);

            let group = context.nvvm_cta_group_kind_attribute(CtaGroupKind::Cta2).unwrap();
            let mut projections = 0;
            let mut sums = 0;
            let mut transposed = 0;
            let mut commits = 0;
            let mut signals = 0;
            let mut transfers = 0;
            let mut reductions = 0;
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "llvm.call_intrinsic" => {
                        match operation.string_attribute("intrin").unwrap().string().as_str().unwrap() {
                            "llvm.nvvm.tcgen05.mma.shared" => {
                                assert_eq!(integer_constant(operation.operand_value(6).unwrap()), 2);
                                let descriptor = integer_constant(operation.operand_value(3).unwrap());
                                let columns = ((descriptor >> 17) & 0x3f) * 8;
                                match (columns, descriptor & (1 << 15) != 0) {
                                    (128, false) => projections += 1,
                                    (256, false) => sums += 1,
                                    (256, true) => transposed += 1,
                                    _ => panic!("unexpected split product descriptor {descriptor:#x}"),
                                }
                            }
                            "llvm.nvvm.mbarrier.arrive.scope.cluster.space.cluster" => {
                                signals += 1;

                                // The device intrinsic requires a mask and multicast flag even for a single peer.
                                assert_eq!(integer_constant(operation.operand_value(2).unwrap()), 0);
                                assert_eq!(integer_constant(operation.operand_value(3).unwrap()), 0);
                            }
                            "llvm.nvvm.cp.async.bulk.tensor.reduce.tile.3d" => reductions += 1,
                            _ => {}
                        }
                    }
                    "nvvm.cp.async.bulk.tensor.shared.cluster.global" => {
                        if operation.attribute("group").unwrap() == Some(group.as_ref()) {
                            transfers += 1;
                        }
                    }
                    "nvvm.tcgen05.commit" => {
                        assert_eq!(operation.attribute("group").unwrap(), Some(group.as_ref()));
                        assert_eq!(integer_constant(operation.operand_value(1).unwrap()), 0b11);
                        commits += 1;
                    }
                    _ => {}
                }
            }

            // Starting the next projection early adds a first projection before the loop.
            let products = if partitions == 1 { 3 } else { 4 };
            assert_eq!(projections, 16 * products);
            assert_eq!(sums, 2 * 8);
            assert_eq!(transposed, 8);

            // Resident inputs let each update release two halves independently. The next two
            // projections then need only one more quadrant each to form the update inputs.
            assert_eq!(commits, if partitions == 1 { products + 5 } else { products + 3 });
            assert_eq!(transfers, if partitions == 1 { 6 } else { 10 });
            assert_eq!(reductions, 8);

            // Each block sends one quadrant. Only the first thread of the reduction group issues the
            // stores, waiting for shared reads before reuse and for all writes at loop exit.
            let [copy] = named_operations(&module, "nvvm.cp.async.bulk.shared.cluster.shared.cta");
            assert_eq!(integer_constant(copy.operand_value(3).unwrap()), 64 * 64 * 2);
            let waits = named_operations::<5>(&module, "nvvm.cp.async.bulk.wait_group");
            assert_eq!(waits.map(|wait| wait.has_attribute("read")), [true, true, true, true, false]);
            let guard = waits[0].parent_operation().unwrap().unwrap();
            let issuer = producer(guard.operand_value(0).unwrap());
            assert_eq!(integer_constant(issuer.operand_value(1).unwrap()), 256);

            // The second sum in the single-panel kernel can start before the other projection is ready.
            assert_eq!(signals, if partitions == 1 { 3 } else { 2 });
            assert_serializes(&module);
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_dual_products_gpu() {
        let session = gpu_session();
        for (definition, selection, limits) in [
            (project_definition::<128>(), ProductSchedule::SplitProducts, &[256u32, 128][..]),
            (project_rows_definition::<256, 128>(), ProductSchedule::SplitProducts, &[256, 128]),
            (project_definition::<256>(), ProductSchedule::WholeProducts, &[256]),
            (scaled_definition::<0>(), ProductSchedule::SplitProducts, &[256]),
        ] {
            for &limit in limits {
                // The factors are -1, 0 or 1 and all scales are one, so that the sums are exact in any order.
                let inputs = definition.operation().input_types().into_iter().enumerate().map(|(input, r#type)| {
                    let ArrayIrType::Array(r#type) = r#type else { unreachable!() };
                    let [rows, columns] = r#type.static_dimensions().unwrap()[..] else {
                        return Array::scalar(limit).unwrap();
                    };

                    let scales = r#type.data_type() == DataType::F8E8M0FNU;
                    let element = |index| match (index * (5 + input) + index / columns) % 7 {
                        _ if scales => 1.0,
                        value => (value % 3) as f32 - 1.0,
                    };

                    let array = Array::matrix(rows, columns, (0..rows * columns).map(element).collect()).unwrap();
                    array.convert_element_type(r#type.data_type()).unwrap()
                });

                let inputs = inputs.collect::<Vec<_>>();
                let expected = definition.interpret(inputs.clone(), 4).unwrap();

                let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                    Compiler,
                    target(),
                    Options::default().with_mma(Mma::Tmem).with_loop_schedule(LoopSchedule::Products(selection)),
                    KernelSchedule::new(),
                    MosaicGpuCustomCallAdapter,
                    4,
                )
                .unwrap();
                let actual = run_gpu_kernel_outputs(&session, &definition, binding, &inputs);
                let expected = expected.iter().map(Array::logical_bytes).collect::<Vec<_>>();
                assert!(actual == expected, "wrong output for {selection:?} with a limit of {limit}");
            }
        }
    }

    #[test]
    fn test_lowering_split_product_dual_products_with_mixed_inputs() {
        let context = Context::new();
        let definition = mixed_definition::<bf16>();
        let module = lower(&context, &definition, ProductSchedule::SplitProducts);

        // Only the `BF16` projection needs two panels. The reduction reads the same rounded bytes transposed.
        let mut bf16 = 0;
        let mut e4m3 = 0;
        let mut conversions = 0;
        for operation in operations(&module) {
            if operation.name().as_str().unwrap() == "llvm.call_intrinsic" {
                match operation.string_attribute("intrin").unwrap().string().as_str().unwrap() {
                    "llvm.nvvm.tcgen05.mma.shared" => match integer_constant(operation.operand_value(5).unwrap()) {
                        0 => bf16 += 1,
                        2 => e4m3 += 1,
                        kind => panic!("unexpected matrix instruction kind {kind}"),
                    },
                    "llvm.nvvm.ff.to.e4m3x2.rn" => conversions += 1,
                    _ => {}
                }
            }
        }
        assert_eq!(bf16, 2 * 16);
        assert_eq!(e4m3, 16 + 3 * 4);
        assert_eq!(conversions, 32);
        let [copy] = named_operations(&module, "nvvm.cp.async.bulk.shared.cluster.shared.cta");
        assert_eq!(integer_constant(copy.operand_value(3).unwrap()), 64 * 64);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_split_product_dual_products_with_one_scaled_projection() {
        let definition = scaled_projection_definition();
        let context = Context::new();
        let module = lower(&context, &definition, ProductSchedule::SplitProducts);

        // The two blocks each publish their packed inputs to the leader's first load barrier.
        let mut barriers = operations(&module);
        barriers.retain(|operation| operation.name().as_str() == Ok("nvvm.mbarrier.init"));
        assert_eq!(integer_constant(barriers[1].operand_value(1).unwrap()), 2);

        // Only the leader waits for scales. Both row expressions need both projections, so one commit covers them.
        let commits = named_operations::<5>(&module, "nvvm.tcgen05.commit");
        let masks = commits.map(|commit| integer_constant(commit.operand_value(1).unwrap()));
        assert_eq!(masks, [0b01, 0b11, 0b11, 0b11, 0b11]);
        assert_serializes(&module);
    }
}
