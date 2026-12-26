//! Product pipelines that divide one loop with five matrix products between the two blocks of a cluster.
//!
//! The loop computes two projections, combines their rows into two transformed matrices, updates one running sum with
//! each of them and adds a third product to a tile of global memory. The third product reads the transpose of the first
//! transformed matrix. This module uses the following names, where `N` is the number of channels. The matrices `U`,
//! `V`, `W` and `Z` have shape `[128, 128]` and all others have shape `[128, N]`.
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
//! The number of threads per block selects the schedule. The data type is that of `W` and `Z` before any block
//! quantization.
//!
//!   | Schedule    | Threads per block | `W` and `Z` | Projections                              | `N`           |
//!   | ----------- | ----------------- | ----------- | ---------------------------------------- | ------------- |
//!   | Independent | 128               | `BF16`      | Ordinary                                 | 128, 256      |
//!   | Collective  | 448               | `BF16`      | Ordinary                                 | 128, 256, 512 |
//!   | Collective  | 448               | `F8E4M3FN`  | Ordinary, or one of them block-scaled    | 128, 256, 512 |
//!   | Collective  | 448               | `F32`       | Block-scaled, as are the other products  | 256, 512      |
//!
//! In the _independent_ schedule each block issues whole products. The first block computes both projections and `D`
//! while its peer updates both sums. In the _collective_ schedule both blocks contribute 64 rows to every product. The
//! [`collective`] module describes that division and its synchronization.
//!
//! # Kernel Shape
//!
//! [`DualProducts::new`] recognizes a kernel only if all of the following hold.
//!
//!   - The entry region has no outputs, every grid axis is parallel and no instruction has an ordered assertion.
//!   - The first loop of the entry region counts up from zero to a non-zero constant bound, optionally shortened by an
//!     invariant runtime limit. It requests at most two pipeline stages.
//!   - The instructions before the loop are read-only and have no nested regions. The ones that remain after this
//!     module takes over the matrix reads do not depend on those matrices.
//!   - The loop body has exactly five products, one additive tile store and otherwise only read-only instructions. A
//!     collective body can also quantize `W`, `Z` and `Wᵀ` to `MXFP8`. The store is the only atomic access of the
//!     kernel and updates complete, aligned `[128, N]` tiles of an `F32` parameter.
//!   - Apart from the counter, the only loop carries that change are the two sums. Each adds one product, and exactly
//!     one of these products shares its left-hand side input with `D`. The collective schedule also requires both sums
//!     to start at zero.
//!   - With `BF16` rows, `X` is the same tile as `R`, `Y` is the same tile as `S` and `F` is the same matrix as `A`. In
//!     addition, `A` differs from `B` and `R` differs from `S`.
//!   - The row computation uses only operations that [`Rows`] supports and never reads the sums. Its other inputs are
//!     scalars, invariant values with one element per row and tiles that hold one 32-bit value per row.
//!   - After the loop, each sum is optionally multiplied by a constant, converted and stored. Nothing else follows.
//!   - The kernel arguments have room for all tensor maps, including the one of the reduction.
//!
//! # Compiler Phases
//!
//! During planning, [`Plan::new`] tries this module for targets with two blocks per cluster, 128 or 448 threads per
//! block and tensor memory products. If [`DualProducts::new`] returns [`None`], planning continues with the ordinary
//! lowering. Otherwise [`DualProducts::assign`] replaces the storage of the plan.
//!
//! During emission, the host entry point builds one tensor map for each of the [`DualProducts::matrices`] and one for
//! the [`DualProducts::reduction`]. The walk over the entry region emits the instructions that [`DualProducts::setup`]
//! retains and then calls [`Lowering::dual_products`], which emits the loop and everything after it.
//!
//! # Independent Schedule
//!
//! Only `W` and `Z` cross between the blocks. The first block writes them directly into the shared memory of its peer
//! through mapped addresses. Each cluster barrier follows a block barrier.
//!
//! ```text
//!           first block (cluster rank 0)                  peer (cluster rank 1)
//!         ┌─────────────────────────────────────────┐   ┌──────────────────────────────────┐
//!  setup  │ copy `A` to shared memory               │   │ write initial `P` and `Q` to     │
//!         │ write `B` to tensor memory              │   │ tensor memory                    │
//!         ├─────────────────────────────────────────┴───┴──────────────────────────────────┤
//!         │ cluster barrier                                                                │
//!         ├─────────────────────────────────────────┬───┬──────────────────────────────────┤
//!  each   │ copy `X`, then issue `U = A · Xᵀ`       │   │ copy `R` and `S` to shared       │
//!  itera- │ copy `Y`, then issue `V = B · Yᵀ`       │   │ memory                           │
//!  tion   │ read `U` and `V`, compute the rows      │   │                                  │
//!         │ store `Wᵀ` in local shared memory       │   │                                  │
//!         │ store `W` and `Z` in the peer ──────────┼───┼─▶ shared tiles 0 and 1           │
//!         ├─────────────────────────────────────────┴───┴──────────────────────────────────┤
//!         │ cluster barrier, after which the peer can read `W` and `Z`                     │
//!         ├─────────────────────────────────────────┬───┬──────────────────────────────────┤
//!         │ issue `D = Wᵀ · F`                      │   │ issue `P += W · R`               │
//!         │ add `D` to global memory in slabs of 64 │   │ issue `Q += Z · S`               │
//!         │ columns through two reduction buffers   │   │                                  │
//!         ├─────────────────────────────────────────┴───┴──────────────────────────────────┤
//!         │ cluster barrier, after which the first block can overwrite `W` and `Z`         │
//!         ├─────────────────────────────────────────┬───┬──────────────────────────────────┤
//!  exit   │ wait for the last reductions            │   │ convert and store `P` and `Q`    │
//!         └─────────────────────────────────────────┘   └──────────────────────────────────┘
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
//! Each block allocates all 512 columns ([`TENSOR_COLUMNS`]). In the independent schedule every tensor memory row holds
//! the matching row of a result. The peer needs `N` columns per sum. The map below shows `N` equal to 256.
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
//! In the collective schedule each block holds 64 rows of every result. Tensor memory rows 0 to 63 hold the lower half
//! of the output columns and rows 64 to 127 hold the upper half, so a result needs only half as many tensor memory
//! columns as it has output columns. A cluster computes at most 256 of the `N` output columns of `P`, `Q` and `D`. The
//! constants in this module give the first column of each range.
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

use std::rc::Rc;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrValue, ArrayMemberType, ArrayOperation, ArrayType, AtomId, DataType, EffectClass,
    InstructionId, Operation as CoreOperation, RegionId, RegionRef, Typed, ValueId,
};
use ryft_kernels::{GridExecution, KernelExtension, KernelOperation, VerifiedKernel};
use ryft_mlir::DetachedBlock;
use ryft_mlir::dialects::{arith, memref, nvvm};

use crate::kernels::gpu::lowering::dual::scaled::ScaledOperands;
use crate::kernels::gpu::lowering::epilogue::{Epilogue, Initializer};
use crate::kernels::gpu::lowering::memory::{
    Reduction, descriptor_capacity, plan_collective_reduction, plan_reduction,
};
use crate::kernels::gpu::lowering::pipeline::{
    MATRIX_ALIGNMENT, MatrixCopy, Pipeline, PipelineLoad, plan_reducing_loop,
};
use crate::kernels::gpu::lowering::placement::slot;
use crate::kernels::gpu::lowering::rows::Rows;
use crate::kernels::gpu::lowering::tiles::{TileLayout, transpose_input};
use crate::kernels::gpu::lowering::tmem::ProductInput;
use crate::kernels::gpu::lowering::validation::read_only;
use crate::kernels::gpu::lowering::{
    KernelValue, LoopLoad, Lowered, Lowering, Plan, ScalarView, SharedMemory, Storage, append,
};
use crate::kernels::gpu::operations::GpuOperation;
use crate::kernels::gpu::quantization::QuantizationOperation;
use crate::kernels::gpu::{Error, LoopResources, Options};

mod collective;
mod scaled;

/// Number of threads per block that selects the collective schedule. Each block needs eight warps for the pointwise
/// work, four for the reduction and two for issuing copies and products, which makes 14 warps of 32 threads.
pub(super) const COLLECTIVE_THREADS: u32 = 448;

/// First tensor memory column of each running sum in the collective schedule, in sum order. A sum has at most 256
/// output columns per cluster. Each block holds 64 of its rows and stacks the two halves of the output columns in
/// tensor memory rows 0 to 63 and 64 to 127, so the sum occupies at most 128 columns.
const SUM_COLUMNS: [usize; 2] = [0, 128];

/// First tensor memory column of each projection in the collective schedule. A projection has 128 output columns and
/// occupies 64 tensor memory columns, stacked like a sum. After the transformed rows are in shared memory, the scales
/// of block-scaled updates and of a block-scaled reduction can reuse both ranges.
const PROJECTION_COLUMNS: [usize; 2] = [256, 320];

/// First tensor memory column of the product that the collective schedule adds to global memory. It occupies at most
/// 128 columns, stacked like a sum. After both blocks have read the product, the scales of block-scaled projections can
/// reuse the range.
const REDUCTION_COLUMN: usize = 384;

/// Number of tensor memory columns that each block allocates in both schedules, which is all of them.
const TENSOR_COLUMNS: usize = 512;

/// Size in bytes of a tile with 128 rows and 128 columns of two-byte `BF16` elements, which is 32 KiB. Each input of an
/// independent product has at most 256 columns and therefore fits in two such tiles. The collective schedule uses the
/// same size as the limit for one panel of a projection input.
const TILE_BYTES: usize = 128 * 128 * 2;

/// Byte offset of the tiles with one value per row in the independent schedule. They follow the matrices and the
/// reduction buffers.
///
/// The first block needs four tiles for two full matrices (i.e., the invariant input and the current changing input),
/// one tile for the transposed rows and [`Reduction::SHARED_BYTES`] for two asynchronous reduction buffers. The peer
/// needs two tiles for the transformed rows and four for two full matrices, which also fit below this offset. Both
/// blocks use the same offsets for their barriers.
const ROWS: usize = 5 * TILE_BYTES + Reduction::SHARED_BYTES;

/// Sources of the two inputs of one projection in a collective with ordinary updates.
enum Projection {
    /// A product of two ordinary matrices that the copy warps stage in shared memory. `fixed` is the invariant
    /// left-hand side input with shape `[128, N]`. `load` is the index in [`Pipeline::loads`] of the tile load that
    /// supplies the changing right-hand side input. That tile holds the matrix before the transpose, so its rows are
    /// the output columns of the projection.
    Ordinary { fixed: MatrixCopy, load: usize },

    /// A block-scaled product with its own scale tiles, which the row warps pack directly from global memory.
    Scaled(Box<ScaledOperands>),
}

/// Matrix sources of a collective whose two updates and reduction are ordinary products. [`DualProducts::new`] builds
/// it, and the [`collective`] module derives the shared memory layout and the transfers from it.
///
/// The two projections and the two updates can read the same tiles. Only inputs that are shared in the program permit
/// reusing a transfer.
struct CollectiveOperands {
    /// Projections in tensor memory column order. With `BF16` rows, each one reads the same tile as the update at the
    /// same position. With `F8E4M3FN` rows, they follow program order, except that a block-scaled projection comes
    /// first.
    projections: [Projection; 2],

    /// Indices in [`Pipeline::loads`] of the changing right-hand side inputs of the updates, in sum order.
    updates: [usize; 2],

    /// Invariant right-hand side input of the reduction with shape `[128, N]`.
    reduction: MatrixCopy,
}

impl CollectiveOperands {
    /// Returns the number of columns in one panel of projection `i`, which is the part of its contracted dimension that
    /// a block stages at a time. A single 32 KiB panel holds 64 rows of 256 `BF16` or 512 `F8E4M3FN` elements. A
    /// projection with fewer columns fits in one panel, and a block-scaled projection always counts as one panel.
    fn columns(&self, i: usize) -> usize {
        let Projection::Ordinary { fixed: matrix, .. } = self.projections[i] else {
            return self.reduction.shape()[1];
        };
        matrix.shape()[1].min(TILE_BYTES / 64 / (matrix.data_type().bit_width() / 8))
    }

    /// Returns the number of output columns of the updates and the reduction for which one block supplies the
    /// right-hand side input. A cluster computes at most 256 output columns, split evenly between the two blocks.
    fn block_columns(&self) -> usize {
        self.reduction.shape()[1].min(256) / 2
    }

    /// Returns the sources of the block-scaled projection, if there is one. Only the first projection can use block
    /// scales when the updates are ordinary products.
    fn scaled(&self) -> Option<&ScaledOperands> {
        match &self.projections[0] {
            Projection::Ordinary { .. } => None,
            Projection::Scaled(operands) => Some(operands),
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
enum Operands {
    /// Each block issues whole products from `BF16` matrices.
    ///
    ///   - `invariant` is the left-hand side input of the first projection and the right-hand side input of the
    ///     reduction. The first block keeps it in shared memory.
    ///   - `additional` is the left-hand side input of the second projection. The first block keeps it in tensor
    ///     memory.
    ///   - `tensor_projection` identifies the second projection, which reads `additional`.
    ///   - `loads` has the indices in [`Pipeline::loads`] of the changing tiles in sum order. Each tile supplies the
    ///     right-hand side input of both a projection and the matching update.
    Independent { invariant: MatrixCopy, additional: Initializer, tensor_projection: InstructionId, loads: [usize; 2] },

    /// Both blocks issue each product together, with ordinary updates and at most one block-scaled projection.
    Collective(CollectiveOperands),

    /// Both blocks issue each product together, and all five products are block-scaled. The sources include separate
    /// scale tiles.
    Scaled(Box<ScaledOperands>),
}

impl Operands {
    /// Returns the byte offset of the first tile with one value per row. These tiles follow the matrices and the
    /// reduction buffers in the shared memory of each block.
    fn row_offset(&self) -> usize {
        match self {
            Self::Independent { .. } => ROWS,
            Self::Collective(inputs) => inputs.rows(),
            Self::Scaled(inputs) => inputs.rows(),
        }
    }

    /// Returns the block-scaled sources that the row warps pack, if there are any. This includes a single block-scaled
    /// projection with ordinary updates.
    fn scaled(&self) -> Option<&ScaledOperands> {
        match self {
            Self::Independent { .. } => None,
            Self::Collective(inputs) => inputs.scaled(),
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

    /// Optional constant factor, conversion and store of the final sum.
    output: Epilogue,
}

/// Plan for a kernel whose loop computes two projections, two running sums and one reduction on two clustered blocks.
///
/// [`Plan::new`] builds an instance with [`Self::new`] and keeps it in the plan. [`Lowering::dual_products`] reads it
/// to emit the loop and the stores that follow. The module documentation describes the kernel shape and both schedules.
///
/// The _first_ sum is the one whose left-hand side input also feeds the reduction, regardless of the order of the sums
/// in the program.
pub(super) struct DualProducts {
    /// Entry loop whose body supplies the products.
    id: InstructionId,

    /// One flag per entry instruction. A set flag means that ordinary emission still runs the instruction before the
    /// loop to compute its bounds and captures. The flag is clear for the loop, for everything after it and for reads
    /// that this schedule replaces.
    setup: Vec<bool>,

    /// Number of output columns of the sums and the reduction, which is also the contracted extent of the projections.
    channels: usize,

    /// Matrix sources, which determine the layout in shared and tensor memory.
    operands: Operands,

    /// Checked window coordinates of all tile loads and of the reduction, along with the loop bounds.
    copies: Pipeline,

    /// Invariant inputs of the row computation with one value per row, along with their positions in the loop inputs.
    row_inputs: Vec<(usize, Initializer)>,

    /// Element-wise expressions that compute both transformed matrices from the projections.
    rows: Rows,

    /// Running sums, starting with the one that shares its left-hand side input with the reduction.
    updates: [Update; 2],

    /// Global destination of the third product.
    reduction: Reduction,
}

impl DualProducts {
    /// Matches a kernel against the shape in the module documentation and plans its matrix sources, copies and rows.
    ///
    /// The row expressions can use any supported element-wise operations, provided they never depend on the two sums or
    /// on a different strip of either projection. The function reads `plan` only for the default number of pipeline
    /// stages, the number of parallel programs and the number of buffers.
    ///
    /// Returns [`None`] if any requirement is not met. The caller then continues with ordinary planning, which can
    /// still reject the kernel (e.g., because ordinary `F8E4M3FN` products require a collective schedule or a
    /// block-scaled projection).
    ///
    /// # Parameters
    ///
    ///   - `kernel`: Kernel to match.
    ///   - `plan`: Plan under construction, before any instruction has been planned.
    ///   - `options`: Compiler options, which bound the work of the row computation by the instruction limit.
    ///   - `threads`: Number of threads per block. [`COLLECTIVE_THREADS`] selects the collective schedule and any other
    ///     value selects the independent one.
    pub(super) fn new<Extension: KernelExtension + Into<GpuOperation>>(
        kernel: &VerifiedKernel<'_, Extension>,
        plan: &Plan,
        options: &Options,
        threads: u32,
    ) -> Option<Self> {
        let definition = kernel.definition();
        let entry = definition.body().entry_region_ref();
        let collective = threads == COLLECTIVE_THREADS;

        if !entry.output_ids().is_empty()
            || definition.operation().grid().axes().iter().any(|axis| axis.execution() != GridExecution::Parallel)
            || entry
                .instructions_in_closure()
                .any(|(_, op)| op.operation().effects().classes().contains(EffectClass::OrderedAssertion))
        {
            return None;
        }

        let (index, instruction) = entry
            .instructions()
            .iter()
            .enumerate()
            .find(|(_, op)| matches!(op.operation(), KernelOperation::Portable(ArrayIrOperation::While(_))))?;
        let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else {
            unreachable!()
        };
        let id = InstructionId::new(entry.id(), index);
        let body = entry.with_id(instruction.regions()[1]).ok()?;
        let stages = operation.pipeline_stages().map_or(plan.default_stages, |stages| stages.get());
        let (counter, range, _) = kernel.loop_bounds(id)?;
        if stages > 2 || range.start != 0 || range.end > i32::MAX as usize {
            return None;
        }

        let mut store = None;
        let mut products = Vec::new();
        let mut scaled_count = 0;
        for (index, op) in body.instructions().iter().enumerate() {
            match op.operation() {
                KernelOperation::TileStore(_) if store.is_none() => store = Some(InstructionId::new(body.id(), index)),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_))) => products.push(op),
                KernelOperation::Extension(extension) if collective => match extension.clone().into() {
                    GpuOperation::BlockScaledMatmul => {
                        scaled_count += 1;
                        products.push(op);
                    }
                    GpuOperation::Quantization(QuantizationOperation::Mxfp8Quantize) => {}
                    _ => return None,
                },
                operation if read_only(operation) && op.regions().is_empty() => {}
                _ => return None,
            }
        }
        if products.len() != 5 || !matches!(scaled_count, 0 | 1 | 5) {
            return None;
        }

        let store = store?;
        let reduction =
            if collective { plan_collective_reduction(kernel, store)? } else { plan_reduction(kernel, store)? };
        let producer = |value| body.instructions().iter().find(|op| op.outputs() == [value]);
        let dot = |value| products.iter().copied().find(|op| op.outputs() == [value]);
        let transpose = |value| transpose_input(body, value);
        let array = |value: AtomId| body.atoms()[value.index()].r#type().as_array_type().ok().cloned();
        let position = |value| body.input_ids().iter().position(|&id| id == value);
        let reduced = dot(*body.instructions()[store.index()].inputs().last()?)?;
        let mixed = scaled_count == 1;
        let scaled = scaled_count == 5;
        let transformed = |inputs: &[AtomId]| {
            if !scaled {
                return Some(inputs[0]);
            }

            let encode = body.instructions().iter().find(|op| op.outputs() == [inputs[0], inputs[2]])?;
            let KernelOperation::Extension(operation) = encode.operation() else { return None };
            matches!(operation.clone().into(), GpuOperation::Quantization(QuantizationOperation::Mxfp8Quantize))
                .then(|| encode.inputs()[0])
        };
        let first = transpose(transformed(reduced.inputs())?)?;
        let channels = match (collective, array(reduced.outputs()[0])?.static_shape()?.dimensions()) {
            (_, [128, 128]) if !scaled => 128,
            (_, [128, 256]) => 256,
            (true, [128, 512]) => 512,
            _ => return None,
        };

        // Two clusters of two blocks share each grid point for the widest output.
        if channels == 512 && plan.parallel_count > i32::MAX as usize / 4 {
            return None;
        }

        /// A loop-carried sum and the product that updates it.
        struct Sum {
            /// Position of the sum among the loop body's inputs and outputs.
            position: usize,

            /// Left-hand side input of the product before any block quantization.
            left: AtomId,

            /// Instruction that computes the contribution to the sum on each iteration.
            product: InstructionId,
        }

        let mut sums = Vec::new();
        for (position, (&input, &output)) in body.input_ids().iter().zip(body.output_ids()).enumerate() {
            if input == output || position == counter {
                continue;
            }
            let add = producer(output)?;
            let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_))) = add.operation() else {
                return None;
            };
            let product = dot(*add.inputs().iter().find(|&&value| value != input)?)?;
            if !add.inputs().contains(&input) || array(input)?.static_dimensions()? != [128, channels] {
                return None;
            }
            let left = transformed(product.inputs())?;
            let product = definition.body().producer(ValueId::new(body.id(), product.outputs()[0])).ok()??;
            sums.push(Sum { position, left, product });
        }

        // Only one of the two products shares its transformed input with the reduction.
        // Use it first regardless of the source order of the two sums.
        if sums.first()?.left != first {
            sums.reverse();
        }
        let [a, b] = sums.as_slice() else { return None };
        if a.left != first || a.left == b.left {
            return None;
        }

        let mut setup = vec![false; entry.instructions().len()];
        setup[..index].fill(true);
        let initialize = |position: usize, setup: &mut [bool]| {
            let initial = Initializer::new(kernel, instruction.inputs()[position])?;
            for i in initial.instructions() {
                setup[i] = false;
            }
            Some(initial)
        };

        let outputs = [a.position, b.position].map(|position| instruction.outputs()[position]);
        let [one, two] = Epilogue::pair(kernel, id, outputs)?;
        let updates = [
            Update { initial: initialize(a.position, &mut setup)?, output: one },
            Update { initial: initialize(b.position, &mut setup)?, output: two },
        ];
        if collective && !updates.iter().all(|update| update.initial.is_zero()) {
            return None;
        }

        let data_type = array(a.left)?.data_type();
        let narrow = collective && data_type == DataType::F8E4M3FN;
        let right = |sum: &Sum| body.instructions()[sum.product.index()].inputs()[1];

        // A 128-column sum has the same shape as a projection. Exclude the three consumers by identity.
        let mut projections = if scaled || narrow {
            let sums = [a, b].map(|sum| body.instructions()[sum.product.index()].outputs()[0]);
            products
                .iter()
                .filter_map(|op| {
                    let output = op.outputs()[0];
                    (!sums.contains(&output)
                        && output != reduced.outputs()[0]
                        && array(output)?.static_dimensions()? == [128, 128])
                    .then_some(output)
                })
                .collect::<Vec<_>>()
        } else {
            let projection = |right| products.iter().find(|op| transpose(op.inputs()[1]) == Some(right));
            vec![projection(right(a))?.outputs()[0], projection(right(b))?.outputs()[0]]
        };
        if mixed {
            if !narrow {
                return None;
            }
            let projection = products.iter().find(|op| matches!(op.operation(), KernelOperation::Extension(_)))?;
            let index = projections.iter().position(|&value| value == projection.outputs()[0])?;
            projections.swap(0, index);
        }
        let &[x, y] = projections.as_slice() else { return None };

        let (operands, copies) = if scaled {
            if data_type != DataType::F32 {
                return None;
            }
            let copies = plan_reducing_loop(kernel, id, 2, &[])?;
            let operands = ScaledOperands::new(
                kernel,
                id,
                &copies,
                &[x, y],
                Some(([a.product, b.product], reduced.inputs())),
                channels,
                &mut setup,
            )?;
            (Operands::Scaled(Box::new(operands)), copies)
        } else {
            let fixed = [dot(x)?.inputs()[0], dot(y)?.inputs()[0]];
            let source = reduced.inputs()[1];
            if array(b.left)?.data_type() != data_type || array(source)?.data_type() != data_type {
                return None;
            }

            // The `BF16` schedule reuses projection tiles for the updates and the first invariant for the reduction.
            if !narrow
                && (data_type != DataType::BF16 || fixed[0] != source || fixed[0] == fixed[1] || right(a) == right(b))
            {
                return None;
            }

            // Only ordinary products use the copy warp. The row warps pack any scaled projection directly.
            let input = |value| ValueId::new(body.id(), value);
            let mut inputs = Vec::with_capacity(4);
            inputs.extend([input(right(a)), input(right(b)), input(transpose(dot(y)?.inputs()[1])?)]);
            if !mixed {
                inputs.push(input(transpose(dot(x)?.inputs()[1])?));
            }
            let copies = plan_reducing_loop(kernel, id, 2, &inputs)?;
            let load = |i: usize| {
                let index = copies.loads().iter().position(|load| load.output() == inputs[i])?;
                let matrix = copies.loads()[index].matrix()?;
                (matrix.shape() == [128, channels]).then_some(index)
            };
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
                let matrix = MatrixCopy::entry(kernel, ValueId::new(entry.id(), op.inputs()[0]))?;
                (matrix.shape() == [128, channels]).then_some(matrix)
            };
            let updates = [load(0)?, load(1)?];
            let operands = if collective {
                let reduction = matrix(source)?;
                let second = Projection::Ordinary { fixed: matrix(fixed[1])?, load: load(2)? };
                let first = if mixed {
                    let projection = ScaledOperands::new(kernel, id, &copies, &[x], None, channels, &mut setup)?;
                    Projection::Scaled(Box::new(projection))
                } else {
                    Projection::Ordinary { fixed: matrix(fixed[0])?, load: load(3)? }
                };
                Operands::Collective(CollectiveOperands { projections: [first, second], updates, reduction })
            } else {
                let invariant = matrix(fixed[0])?;
                if array(fixed[1])?.data_type() != DataType::BF16
                    || array(fixed[1])?.static_dimensions()? != [128, channels]
                {
                    return None;
                }
                let additional = initialize(position(fixed[1])?, &mut setup)?;
                let tensor_projection = definition.body().producer(ValueId::new(body.id(), y)).ok()??;
                Operands::Independent { invariant, additional, tensor_projection, loads: updates }
            };
            (operands, copies)
        };

        let mut available = Vec::new();
        for load in operands.row_loads(&copies) {
            if load.tile().data_type().bit_width() != 32
                || !matches!(load.tile().static_shape()?.dimensions(), [128] | [1, 128] | [1, 128, 1])
            {
                return None;
            }
            available.push(load.output().atom());
        }

        let mut row_inputs = Vec::new();
        for (i, &input) in body.input_ids().iter().enumerate() {
            if input == body.output_ids()[i]
                && !projections.iter().any(|&value| dot(value).unwrap().inputs()[0] == input)
                && (scaled || input != reduced.inputs()[1])
                && !operands.scaled().is_some_and(|source| source.captures(i))
                && let Ok(value) = body.atoms()[input.index()].r#type().as_array_type()
                && value.rank() != 0
            {
                if !matches!(value.static_shape()?.dimensions(), [128] | [128, 1]) {
                    return None;
                }
                row_inputs.push((i, Initializer::new(kernel, instruction.inputs()[i])?));
                available.push(input);
            }
        }

        let rows = Rows::new(body, 128, projections, None, None, &[], &available, &[a.left, b.left])?;
        if !rows.supports_strips(body, data_type) || rows.work() > options.maximum_instructions() {
            return None;
        }

        // A setup operation may compute the trip count from an invariant row. It must have no side effects
        // and cannot depend on a matrix that is now initialized directly in tensor memory.
        let mut available = entry
            .atoms()
            .iter()
            .map(|atom| !matches!(atom.as_constant(), Some(ArrayIrValue::Array(value)) if value.r#type().rank() != 0))
            .collect::<Vec<_>>();
        for (i, op) in entry.instructions()[..index].iter().enumerate() {
            if !read_only(op.operation())
                || !op.regions().is_empty()
                || setup[i] && op.inputs().iter().any(|input| !available[input.index()])
            {
                return None;
            }
            for output in op.outputs() {
                if setup[i]
                    && let Ok(array) = entry.atoms()[output.index()].r#type().as_array_type()
                    && array.rank() != 0
                    && !matches!(array.static_shape()?.dimensions(), [128] | [128, 1])
                {
                    return None;
                }
                available[output.index()] = setup[i];
            }
        }
        let products = Self { id, setup, channels, operands, copies, row_inputs, rows, updates, reduction };

        // Reserve one additional tensor map for the reduction destination.
        (descriptor_capacity(plan.buffer_types.len()) > products.matrices().count()).then_some(products)
    }

    /// Returns the loop body, which is the region whose products share the tensor memory allocation.
    pub(super) fn body(&self) -> RegionId {
        self.copies.loads()[0].output().region()
    }

    /// Returns whether ordinary emission must still run the entry instruction at `index` before the loop. The other
    /// entry instructions are replaced by [`Lowering::dual_products`].
    pub(super) fn setup(&self, index: usize) -> bool {
        self.setup[index]
    }

    /// Returns whether the two blocks issue each product together.
    pub(super) fn is_collective(&self) -> bool {
        !matches!(self.operands, Operands::Independent { .. })
    }

    /// Returns whether one warp per block only issues matrix copies. Collectives with ordinary updates use such a warp.
    /// If all products are block-scaled, the row warps pack every matrix. In the independent schedule thread zero
    /// issues the copies.
    pub(super) fn has_copy_warp(&self) -> bool {
        matches!(self.operands, Operands::Collective(_))
    }

    /// Returns whether product `id` reads its left-hand side input from tensor memory. Only the second projection of
    /// the independent schedule does.
    pub(super) fn tensor_input(&self, id: InstructionId) -> bool {
        matches!(self.operands, Operands::Independent { tensor_projection, .. } if tensor_projection == id)
    }

    /// Returns the matrix copies that need a tensor map, one per distinct combination of parameter and panel shape. The
    /// host entry point builds the maps in this order. If all products are block-scaled, there are none.
    ///
    /// The panels of a split `BF16` tile share their tensor map with the update that reads the same tile. All other
    /// collective updates copy a box of a different shape and need a separate map.
    pub(super) fn matrices(&self) -> impl Iterator<Item = MatrixCopy> + '_ {
        let matrix = |index: usize| self.copies.loads()[index].matrix().unwrap();
        let mut copies = [None; 7];
        match &self.operands {
            Operands::Independent { invariant, loads, .. } => {
                copies[0] = Some(*invariant);
                copies[1..3].copy_from_slice(&loads.map(|i| Some(matrix(i))));
            }
            Operands::Collective(inputs) => {
                for i in 0..2 {
                    if let Projection::Ordinary { fixed, load } = inputs.projections[i] {
                        copies[i] = Some(fixed.panel([64, inputs.columns(i)]));
                        let columns = if inputs.split() { 128 } else { inputs.columns(i) };
                        copies[i + 2] = Some(matrix(load).panel([64, columns]));
                    }
                    if !inputs.split() {
                        copies[i + 5] = Some(matrix(inputs.updates[i]).panel([128, inputs.block_columns()]));
                    }
                }
                copies[4] = Some(inputs.reduction.panel([128, inputs.block_columns()]));
            }
            Operands::Scaled(_) => {}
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
    pub(super) fn reduction(&self) -> Reduction {
        self.reduction
    }

    /// Returns the size in bytes of the shared allocation that holds the matrices, the reduction buffers, the tiles
    /// with one value per row and the completion barriers, in this order. Each of these tiles holds 128 values of 32
    /// bits and each barrier occupies 8 bytes. The independent schedule needs one barrier for products and one for
    /// copies.
    fn bytes(&self) -> usize {
        let signals = if self.is_collective() { collective::SIGNALS } else { 2 };
        let rows = self.operands.row_loads(&self.copies).map(|load| load.bytes()).sum::<usize>();
        self.operands.row_offset() + rows + signals * 8
    }

    /// Returns the loop body and its resources for the compiler report. Both blocks allocate the same amount of shared
    /// memory, so in the independent schedule the size reflects the larger of the two requirements.
    pub(super) fn resources(&self) -> (RegionId, LoopResources) {
        let usage = LoopResources { stages: 2, shared_bytes: self.bytes(), columns: TENSOR_COLUMNS };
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
    /// Returns an error if the shared memory of a block would exceed `maximum` bytes.
    pub(super) fn assign<Extension: KernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        plan: &mut Plan,
        maximum: usize,
    ) -> Result<(), Error> {
        let entry = kernel.definition().body().entry_region_ref();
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
        let mut buffers = storage.iter().map(|(_, array)| (array.clone(), 16)).collect::<Vec<_>>();
        buffers.push((ArrayType::new_static(DataType::U8, [self.bytes()]), MATRIX_ALIGNMENT));
        plan.shared_memory = SharedMemory::new(buffers, maximum)?;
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
}

impl<'c, 't> Lowering<'c, 't> {
    /// Emits the loop of `products` and the final stores of both sums.
    ///
    /// The function first computes the number of iterations by clamping any runtime limit to the range from zero to the
    /// constant bound. Both blocks must see the same clamped count because they meet in every iteration. It then emits
    /// the independent schedule or calls [`Self::collective_products`].
    ///
    /// In the independent schedule each block owns its tensor memory allocation, barriers and TMA transactions, and
    /// thread zero of each block issues all copies and products. Cluster barriers protect the tiles in the peer between
    /// their publication and their last use.
    ///
    /// # Parameters
    ///
    ///   - `block`: MLIR block that receives the operations.
    ///   - `products`: Plan of the loop.
    ///   - `entry`: Entry region of the kernel, which contains the loop.
    ///   - `values`: Lowered values of the entry region, indexed by atom. It must contain the references to the kernel
    ///     parameters and the outputs of all retained setup instructions.
    pub(super) fn dual_products<Extension: KernelExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        products: &DualProducts,
        entry: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        let location = self.location;
        let word = self.mlir_context.signless_integer_type(32);
        let instruction = &entry.instructions()[products.id.index()];
        let body = entry.with_id(instruction.regions()[1])?;
        let copies = &products.copies;
        let channels = products.channels;
        let mut captures = Vec::new();
        let mut inputs = Vec::new();
        for (i, &input) in instruction.inputs().iter().enumerate() {
            let mut capture = values[input.index()].clone();
            if i != copies.counter() {
                match &mut capture {
                    Some(Lowered::Array(buffer)) if buffer.r#type.rank() == 0 => {
                        let scalar = self.read_scalar(block, buffer)?;
                        buffer.storage = Storage::View(Rc::new(ScalarView::Uniform(scalar)));
                        inputs.push((body.input_ids()[i], scalar));
                    }
                    Some(Lowered::Dimension(value)) => inputs.push((body.input_ids()[i], *value)),
                    _ => {}
                }
            }
            captures.push(capture);
        }
        let mut count = self.literal(block, DataType::I64, copies.range().end as u64)?;
        if let Some(limit) = copies.limit() {
            let limit = captures[limit].as_ref().unwrap().array();
            let value = self.widen_index_scalar(block, limit.uniform_scalar().unwrap(), limit.r#type.data_type())?;
            let zero = self.literal(block, DataType::I64, 0)?;
            let value = append(block, arith::maxsi(value, zero, location)?)?;
            count = append(block, arith::minsi(count, value, location)?)?;
        }
        let count = append(block, arith::trunci(count, word, location)?)?;
        let Operands::Independent { invariant, additional, loads, .. } = &products.operands else {
            return self.collective_products(block, products, body, values, &captures, inputs, count);
        };

        for (position, initial) in &products.row_inputs {
            inputs.push((body.input_ids()[*position], self.initialize_row(block, initial, values)?));
        }

        let rank = self.cluster_rank.take().unwrap();
        let zero = self.index(block, 0)?;
        let producer = append(block, arith::cmpi(rank, zero, arith::IntegerComparisonPredicate::Equal, location)?)?;
        let consumer = append(block, arith::cmpi(rank, zero, arith::IntegerComparisonPredicate::NotEqual, location)?)?;
        let address = self.storage[&slot(0)].memref();
        let tensor = self.tmem_allocate_columns(block, address, TENSOR_COLUMNS)?;

        // `lane` is the tensor memory address of column 0 in the rows that belong to the current warp.
        let lane = self.tmem_lane(block, tensor)?;
        let shared =
            append(block, memref::extract_aligned_pointer_as_index(self.pipeline_barriers.unwrap(), location)?)?;
        let shared = append(block, arith::index_castui(shared, word, location)?)?;
        let matrix = self.add_offset(block, shared, 2 * TILE_BYTES)?;
        let transpose = self.add_offset(block, shared, 4 * TILE_BYTES)?;
        let slots = self.add_offset(block, shared, 5 * TILE_BYTES)?;
        let barrier = self.add_offset(block, shared, products.bytes() - 16)?;
        let copy = self.add_offset(block, barrier, 8)?;
        let barrier = self.shared_pointer_at(block, barrier)?;
        let copy = self.shared_pointer_at(block, copy)?;
        self.initialize_barrier(block, barrier)?;

        self.tmem_fence(block, nvvm::Tcgen05FenceKind::After)?;
        self.when_active(block, producer, |this, block| {
            let source = values[invariant.input().atom().index()].as_ref().unwrap().reference();
            let pointer = this.shared_pointer_at(block, shared)?;
            this.stage_matrices(block, &[(*invariant, source, pointer)], copy)?;
            this.initialize_matrix(block, lane, 256, additional, values)
        })?;
        self.when_active(block, consumer, |this, block| {
            for (i, update) in products.updates.iter().enumerate() {
                this.initialize_matrix(block, lane, i * channels, &update.initial, values)?;
            }
            Ok(())
        })?;
        self.tmem_complete(block, nvvm::Tcgen05WaitKind::Store)?;
        self.publish_products(block, rank)?;

        let layout = |value, contiguous| TileLayout::swizzled_matrix(value, 128, channels, contiguous, DataType::BF16);
        let loads = loads.map(|index| &copies.loads()[index]);
        let left = self.tmem_swizzled_input(block, shared, layout(invariant.input(), false))?;
        let right = ProductInput::Tensor(self.tmem_address(block, tensor, 256)?);
        self.product_iterations(block, count, &[], |this, block, iteration, _| {
            let index = append(block, arith::index_castui(iteration, this.mlir_context.index_type(), location)?)?;
            let one = this.integer(block, 32, 1)?;
            let phase = append(block, arith::andi(iteration, one, location)?)?;
            let alternate = append(block, arith::xori(phase, one, location)?)?;
            let windows = [
                this.pipeline_window(block, loads[0], |position| captures[position].as_ref().unwrap(), index)?,
                this.pipeline_window(block, loads[1], |position| captures[position].as_ref().unwrap(), index)?,
            ];

            // The producer uses the same shared memory for the changing input of both projections, one after the other.
            // Meanwhile, the consumer stages the right-hand side inputs of both updates together.
            this.when_active(block, producer, |this, block| {
                let counter = body.input_ids()[copies.counter()];
                let data_type = body.atoms()[counter.index()].r#type().as_array_type().unwrap().data_type();
                let r#type = super::element_type(this.mlir_context, data_type)?;
                inputs.push((counter, append(block, arith::index_castui(index, r#type, location)?)?));
                let mut offset = ROWS;
                for load in copies.loads().iter().filter(|load| load.matrix().is_none()) {
                    let source =
                        this.pipeline_window(block, load, |position| captures[position].as_ref().unwrap(), index)?;
                    let address = this.add_offset(block, shared, offset)?;
                    let pointer = this.shared_pointer_at(block, address)?;
                    this.stage_rows(block, &source, pointer)?;
                    inputs.push((load.output().atom(), address));
                    offset += load.bytes();
                }
                let pointer = this.shared_pointer_at(block, matrix)?;
                for i in 0..2 {
                    this.stage_matrices(block, &[(loads[i].matrix().unwrap(), &windows[i], pointer)], copy)?;
                    let destination = this.add_offset(block, tensor, i * 128)?;
                    this.tmem_local_product(
                        block,
                        [left, right][i],
                        matrix,
                        destination,
                        layout(loads[i].output(), false),
                        128,
                        DataType::BF16,
                        false,
                        barrier,
                        [phase, alternate][i],
                    )?;
                }
                this.publish_product_rows(block, body, &products.rows, &inputs, lane, transpose, shared)?;
                this.fence_async_shared_space(block, nvvm::SharedSpace::Cluster)
            })?;
            this.when_active(block, consumer, |this, block| {
                let first = this.shared_pointer_at(block, matrix)?;
                let second = this.shared_pointer_at(block, transpose)?;
                this.stage_matrices(
                    block,
                    &[
                        (loads[0].matrix().unwrap(), &windows[0], first),
                        (loads[1].matrix().unwrap(), &windows[1], second),
                    ],
                    copy,
                )
            })?;
            this.publish_products(block, rank)?;

            // The producer completes three products per iteration, so the phase of its first product alternates between
            // iterations. The peer completes two, so its first product always starts in phase zero. Reductions drain
            // only before slot reuse or exit.
            this.when_active(block, producer, |this, block| {
                let input = this.tmem_packed_input(block, transpose, 128)?;
                this.tmem_local_product(
                    block,
                    input,
                    shared,
                    tensor,
                    layout(invariant.input(), true),
                    channels,
                    DataType::BF16,
                    false,
                    barrier,
                    phase,
                )?;
                let destination = this.pipeline_store_window(
                    block,
                    &copies.stores()[0],
                    |position| captures[position].as_ref().unwrap(),
                    index,
                )?;
                this.reduce_product(block, products.reduction, &destination, tensor, slots)
            })?;
            this.when_active(block, consumer, |this, block| {
                for i in 0..2 {
                    let address = this.add_offset(block, shared, i * TILE_BYTES)?;
                    let input = this.tmem_packed_input(block, address, 128)?;
                    let destination = this.add_offset(block, tensor, i * channels)?;
                    let phase = this.integer(block, 32, i as u64)?;
                    this.tmem_local_product(
                        block,
                        input,
                        [matrix, transpose][i],
                        destination,
                        layout(loads[i].output(), true),
                        channels,
                        DataType::BF16,
                        true,
                        barrier,
                        phase,
                    )?;
                }
                Ok(())
            })?;
            this.publish_products(block, rank)?;
            Ok(Vec::new())
        })?;

        self.when_active(block, producer, |this, block| this.wait_reductions(block))?;
        self.when_active(block, consumer, |this, block| {
            for (i, update) in products.updates.iter().enumerate() {
                let base = this.add_offset(block, lane, i * channels)?;
                this.store_outputs(block, base, None, &update.output, &[], values)?;
            }
            Ok(())
        })?;
        self.tmem_fence(block, nvvm::Tcgen05FenceKind::Before)?;
        self.tmem_finish_products(block, barrier)?;
        self.tmem_release_columns(block, tensor, TENSOR_COLUMNS)
    }

    /// Joins both blocks of the independent schedule with a block barrier followed by a cluster barrier.
    ///
    /// Everywhere else in this schedule [`Self::cluster_rank`] is unset, so barriers stay local to a block and
    /// transfers and products complete independently. This function restores `rank` only for the duration of the
    /// rendezvous. All threads of both blocks must reach it.
    fn publish_products(&mut self, block: &mut DetachedBlock<'c, 't>, rank: KernelValue<'c, 't>) -> Result<(), Error> {
        self.cluster_rank = Some(rank);
        self.barrier(block)?;
        self.cluster_rank = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayType, DataType};
    use ryft_kernels::{KernelDefinition, KernelExtension, KernelSchedule};
    use ryft_macros::kernel;
    use ryft_mlir::dialects::nvvm;
    use ryft_mlir::{Attribute, Context, Module, Operation};

    use crate::kernels::gpu::authoring::tmem_scaled_matmul;
    use crate::kernels::gpu::lowering::tests::{assert_serializes, integer_constant, producer};
    use crate::kernels::gpu::tests::{named_operations, operations};
    use crate::kernels::gpu::{Compiler, GpuOperation, Mma, Options, Target};

    /// Lowers a pair of `BF16` projections for the requested tile width and number of threads per block.
    fn dual_products<'c, 't, const WIDTH: usize>(context: &'c Context<'t>, threads: u32) -> Module<'c, 't> {
        /// Reuses each projection's input tile in a sum and the first sum's weights in a reduction.
        #[kernel(crate = "ryft_kernels", grid(tile = 2, column = 2))]
        fn project<const WIDTH: usize>(
            #[input(data_type = BF16, rank = 2, block = [128, WIDTH], index = [tile, column])] left: &Array,
            #[input(data_type = BF16, rank = 2, block = [128, WIDTH], index = [tile, column])] right: &Array,
            #[input(data_type = BF16, rank = 2)] first: &Array,
            #[input(data_type = BF16, rank = 2)] second: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[inout(data_type = F32, rank = 2)] totals: &mut Array,
            #[output(data_type = BF16, shape = [256, 2 * WIDTH], block = [128, WIDTH], index = [tile, column])]
            x: &mut Array,
            #[output(data_type = BF16, shape = [256, 2 * WIDTH], block = [128, WIDTH], index = [tile, column])]
            y: &mut Array,
        ) {
            let left_matrix = left.load();
            let right_matrix = right.load();
            let first_tiles = first.tiles([128, WIDTH]).pad(0.0);
            let second_tiles = second.tiles([128, WIDTH]).pad(0.0);
            let updates = totals.tiles([128, WIDTH]);
            let start = tile as u32;
            let index = column as u32;
            let end = limit.load() / scalar::<u32>(128);
            let count = end.maximum(start).minimum(scalar::<u32>(2)) - start;

            let mut first_sum = zeros::<f32>([128, WIDTH]);
            let mut second_sum = zeros::<f32>([128, WIDTH]);
            let mut offset = 0u32;

            #[bound(2)]
            while offset < count {
                let row = start + offset;
                let a = first_tiles.load([row, index]);
                let b = second_tiles.load([row, index]);
                let projection = left_matrix.dot::<f32>(a.transpose([1, 0]));
                let other = right_matrix.dot::<f32>(b.transpose([1, 0]));
                let weight = (projection * other) as bf16;
                #[specialize]
                let second_weight = if WIDTH == 512 { (projection + other) as bf16 } else { projection as bf16 };

                first_sum += weight.dot::<f32>(a);
                second_sum += second_weight.dot::<f32>(b);
                let partial = weight.transpose([1, 0]).dot::<f32>(left_matrix);
                updates.reduce_sum([row, index], partial);
                offset += 1u32;
            }

            x.store(first_sum as bf16);
            y.store(second_sum as bf16);
        }

        let matrix = ArrayType::new_static(DataType::BF16, [256, 2 * WIDTH]);
        let limit = ArrayType::scalar(DataType::U32);
        let totals = ArrayType::new_static(DataType::F32, [256, 2 * WIDTH]);
        let definition = project::definition::<WIDTH>(&matrix, &matrix, &matrix, &matrix, &limit, &totals).unwrap();
        lower(context, &definition, threads)
    }

    /// Verifies the kernel and lowers it with two pipeline stages and two blocks per cluster.
    fn lower<'c, 't, Extension: KernelExtension + Into<GpuOperation>>(
        context: &'c Context<'t>,
        definition: &KernelDefinition<Extension>,
        threads: u32,
    ) -> Module<'c, 't> {
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(threads)
            .unwrap()
            .with_blocks_per_cluster(2)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        Compiler.module(context, &kernel, &target, &options, &schedule).unwrap()
    }

    #[test]
    fn test_lowering_dual_products() {
        let context = Context::new();
        let module = dual_products::<256>(&context, 128);

        // Each CTA issues its own products. Both projections must be available before the updates begin.
        let mut products = Vec::new();
        let mut issued = 0;
        let mut exchange = Vec::new();
        let mut reductions = 0;
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "llvm.call_intrinsic" => match operation.string_attribute("intrin").unwrap().string().as_str().unwrap()
                {
                    "llvm.nvvm.tcgen05.mma.tensor" | "llvm.nvvm.tcgen05.mma.shared" => {
                        assert_eq!(integer_constant(operation.operand_value(6).unwrap()), 1);
                        issued += 1;
                    }
                    "llvm.nvvm.cp.async.bulk.tensor.reduce.tile.3d" => reductions += 1,
                    _ => {}
                },
                "nvvm.tcgen05.commit" => products.push(std::mem::take(&mut issued)),
                "nvvm.cluster.arrive" if !products.is_empty() => exchange.push((products.len(), "arrive")),
                "nvvm.cluster.wait" if !products.is_empty() => exchange.push((products.len(), "wait")),
                _ => {}
            }
        }
        assert_eq!(products, [16, 16, 8, 8, 8]);
        assert_eq!(exchange, [(2, "arrive"), (2, "wait"), (5, "arrive"), (5, "wait")]);

        // The reduction streams four groups of 64 columns through two slots, then drains the last transfer.
        assert_eq!(reductions, 4);
        let waits = named_operations::<5>(&module, "nvvm.cp.async.bulk.wait_group");
        assert_eq!(waits.map(|wait| wait.integer_attribute("group").unwrap().signless_value()), [1, 1, 1, 1, 0]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_collective_dual_products_with_one_output_panel() {
        let context = Context::new();
        let module = dual_products::<128>(&context, 448);

        // Each block owns 64 output columns. Two pairs of 32-column transfers drain the reduction.
        let [launch] = named_operations(&module, "gpu.launch");
        assert_eq!(integer_constant(launch.operand_value(1).unwrap()), 8);
        let waits = named_operations::<3>(&module, "nvvm.cp.async.bulk.wait_group");
        assert_eq!(waits.map(|wait| wait.has_attribute("read")), [true, true, false]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_collective_dual_products() {
        let context = Context::new();
        for (module, partitions) in [(dual_products::<256>(&context, 448), 1), (dual_products::<512>(&context, 448), 2)]
        {
            // Each of the four grid points needs one cluster per 256 output columns.
            let [launch] = named_operations(&module, "gpu.launch");
            assert_eq!(integer_constant(launch.operand_value(1).unwrap()), 8 * partitions);

            let group = context.nvvm_cta_group_kind_attribute(nvvm::CtaGroupKind::Cta2).unwrap();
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
                                    _ => panic!("unexpected collective product descriptor {descriptor:#x}"),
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

            // Resident operands let each update release two halves independently. The next two
            // projections then need only one more quadrant each to form the update operands.
            assert_eq!(commits, if partitions == 1 { products + 5 } else { products + 3 });
            assert_eq!(transfers, if partitions == 1 { 6 } else { 10 });
            assert_eq!(reductions, 8);

            // Each block sends one quadrant. Only the first lane of the reduction group issues the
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

    #[test]
    fn test_lowering_collective_dual_products_with_mixed_inputs() {
        /// Combines `BF16` and `F8E4M3FN` projections and uses `F8E4M3FN` inputs for both sums and the reduction.
        #[kernel(crate = "ryft_kernels", grid(tile = 2))]
        fn project(
            #[input(data_type = BF16, rank = 2, block = [128, 512], index = [tile, 0])] left_input: &Array,
            #[input(data_type = F8E4M3FN, rank = 2, block = [128, 512], index = [tile, 0])] right_input: &Array,
            #[input(data_type = F8E4M3FN, rank = 2, block = [128, 512], index = [tile, 0])] factor_input: &Array,
            #[input(data_type = BF16, rank = 2)] first_input: &Array,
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

        let context = Context::new();
        let wide = ArrayType::new_static(DataType::BF16, [256, 512]);
        let narrow = ArrayType::new_static(DataType::F8E4M3FN, [256, 512]);
        let totals = ArrayType::new_static(DataType::F32, [256, 512]);
        let definition = project::definition(&wide, &narrow, &narrow, &wide, &narrow, &narrow, &totals).unwrap();
        let module = lower(&context, &definition, 448);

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
    fn test_lowering_collective_dual_products_with_one_scaled_projection() {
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

        let definition = project::definition(
            &ArrayType::new_static(DataType::U8, [128, 64]),
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 8]),
            &ArrayType::new_static(DataType::U8, [256, 64]),
            &ArrayType::new_static(DataType::F8E4M3FN, [256, 8]),
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 128]),
            &ArrayType::new_static(DataType::F8E5M2, [256, 128]),
            &ArrayType::new_static(DataType::F32, [256, 128]),
        )
        .unwrap();
        let context = Context::new();
        let module = lower(&context, &definition, 448);

        // Only the leader waits for scales. Both row expressions need both projections, so one commit covers them.
        let commits = named_operations::<5>(&module, "nvvm.tcgen05.commit");
        let masks = commits.map(|commit| integer_constant(commit.operand_value(1).unwrap()));
        assert_eq!(masks, [0b01, 0b11, 0b11, 0b11, 0b11]);
        assert_serializes(&module);
    }
}
