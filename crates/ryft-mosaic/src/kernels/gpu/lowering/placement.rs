//! Tensor memory column layout for ordinary and block-scaled matrix products that the compiler manages.
//!
//! A managed product is a `dot` compiled with [`Mma::Tmem`] or a [`GpuOperation::BlockScaledMatmul`]. The kernel names
//! only its inputs and output, so this module decides which of the 512 tensor memory columns of a block hold the
//! accumulator, the packed left-hand side input and the block scales. Allocations that the kernel creates explicitly
//! keep their identities. This module only counts their columns.
//!
//! The file has a planning half and an emission half. During planning, [`Placement`] collects one [`Product`] per
//! managed product and sizes up to four allocations that all of them share. During emission, [`Products`] holds the
//! native allocations and [`Lowering::product`] issues each product. A product pipeline replaces these allocations with
//! the single allocation described by [`Pair`], which `products.rs` and `scaled.rs` allocate and use.
//!
//! # Shared Allocations
//!
//! [`Placement::reserve`] sizes the allocations and [`Lowering::allocate_products`] creates them before the first
//! source instruction. They stay allocated across all grid iterations, including those of any other programs that run
//! in the same block. Every width is a power of two of at least 32 columns.
//!
//!   | Index in [`Placement::columns`] | Contents                                                                   |
//!   | ------------------------------- | -------------------------------------------------------------------------- |
//!   | 0                               | `F32` accumulators, one element per row and column                         |
//!   | 1                               | Packed left-hand side inputs, two elements per column, or a [`ScaledSum`]  |
//!   | 2                               | Scales of the left-hand side inputs                                        |
//!   | 3                               | Scales of the right-hand side inputs                                       |
//!
//! Products run one at a time, so they all use the leading columns of each allocation. For example, a `BF16` product of
//! shapes `[128, 256]` and `[256, 256]` reserves 384 columns.
//!
//! ```text
//! `columns[0]` = 256                         `columns[1]` = 128
//! ┌────────────────────────────────────────┐ ┌──────────────────────────────┐
//! │ accumulator                            │ │ packed left-hand side input  │
//! │ one `F32` element per row and column   │ │ two elements per column      │
//! └────────────────────────────────────────┘ └──────────────────────────────┘
//! 0                                      256 0                            128
//! ```
//!
//! # Resident Values
//!
//! [`Placement::plan_residency`] can keep one sum and one invariant left-hand side input per loop in tensor memory
//! across iterations. Each resident value starts after the widest interval that the other products of the loop use in
//! the same allocation. The example below is a loop that multiplies an invariant `[128, 256]` matrix by a `[256, 32]`
//! matrix and then multiplies the converted `[128, 32]` result by a `[32, 128]` matrix to update the sum. The sum ends
//! at column 160 and the input ends at column 144, so both allocations round up to 256 columns and use the entire
//! budget.
//!
//! ```text
//! `columns[0]` = 256                          `columns[1]` = 256
//! ┌────────────┬─────────────────┬──────────┐ ┌────────┬───────────────────┬──────────┐
//! │ reused by  │ resident sum    │ unused   │ │ reused │ resident input    │ unused   │
//! │ others     │ `resident_sum`  │          │ │        │ `resident_input`  │          │
//! └────────────┴─────────────────┴──────────┘ └────────┴───────────────────┴──────────┘
//! 0            32                160      256 0        16                  144      256
//! ```
//!
//! When every managed product uses block scales, nothing needs the packed input allocation and a [`ScaledSum`] can take
//! it. The example below accumulates `MXFP8` products of shapes `[128, 32]` and `[32, 256]`, each multiplied by row and
//! column factors before the addition. The sum and both scale allocations leave 192 columns, so each product runs as
//! two issues of 128 output channels. Without factors, the product accumulates directly into the sum and `columns[0]`
//! only serves the other products.
//!
//! ```text
//! `columns[1]` = 256           `columns[0]` = 128    `columns[2]` = 32  `columns[3]` = 32
//! ┌──────────────────────────┐ ┌───────────────────┐ ┌────────────────┐ ┌────────────────┐
//! │ resident sum             │ │ product before    │ │ left-hand      │ │ right-hand     │
//! │ (`ScaledSum`)            │ │ its factors       │ │ side scales    │ │ side scales    │
//! └──────────────────────────┘ └───────────────────┘ └────────────────┘ └────────────────┘
//! 0                        256 0                 128 0               32 0               32
//! ```
//!
//! # Product Pipelines
//!
//! A [`Pair`] places everything that a product pipeline needs in one allocation. The sum starts at column zero, two
//! slots alternate between iterations and the packed invariant input or the block scales follow. A slot first receives
//! the `F32` output of each projection. The computation warps then overwrite the start of the slot with the converted
//! rows, which are the left-hand side input of an ordinary update. A second projection reads its invariant input from
//! shared memory.
//!
//! ```text
//! Two projections, `BF16`, contraction 256, `width` 32, `channels` 256
//! ┌───────────────────┬──────────┬─────────┬──────────┬─────────┬────────────────────┐
//! │ sum               │ slot 0   │         │ slot 1   │         │ packed invariant   │
//! │ `channels`        │ first    │ second  │ first    │ second  │ input              │
//! └───────────────────┴──────────┴─────────┴──────────┴─────────┴────────────────────┘
//! 0                   256        288       320        352       384                512
//!
//! Block-scaled projection and update, one scale per row, `width` 32, `channels` 256
//! ┌────────────────┬────────┬────────┬───────────┬───────────┬───────────┬────────┐
//! │ sum            │ slot 0 │ slot 1 │ invariant │ scales of │ scales of │ unused │
//! │ `channels`     │        │        │ scales    │ slot 0    │ slot 1    │        │
//! └────────────────┴────────┴────────┴───────────┴───────────┴───────────┴────────┘
//! 0                256      288      320         324         340         356    512
//! ```
//!
//! # Fitting the Budget
//!
//! [`Plan::new`](Plan::new) calls the planning functions in the order below. The functions after
//! [`Plan::unsupported_product`] do not run when a product pipeline or a pair of cooperating blocks was selected.
//!
//!   1. [`Placement::add`] and [`Placement::add_scaled`] record the products, with at most 256 output channels per
//!      issue. [`Placement::plan_packed_inputs`] finds invariant block-scaled inputs.
//!   2. [`Placement::observe`] counts the explicit allocations. [`Placement::plan_scaled_sum`] looks for
//!      a [`ScaledSum`] in a kernel with a single loop.
//!   3. [`Placement::reserve`] fits the four allocations in the remaining columns. It halves the accumulator until the
//!      required allocations fit, which splits wide outputs into several issues. A left-hand side input that does not
//!      fit is packed in shared memory instead.
//!   4. [`Placement::plan_sums`] and [`MatrixPlan::reuse_results`] remove shared arrays that a product does not need.
//!      [`Plan::share_transports`] merges the shared buffers of equally shaped products.
//!   5. [`MatrixPlan::pair`] describes each loop of a candidate product pipeline. [`Plan::unsupported_product`] then
//!      rejects products that only a specialized schedule supports.
//!   6. While the shared memory layout exceeds its limit, planning calls [`Plan::release_packed_inputs`],
//!      [`Plan::split_product`] and [`Plan::partition_sum`] in this order and retries after the first one that
//!      succeeds.
//!   7. [`Placement::plan_residency`] assigns the resident columns once the issue widths are final.
//!
//! # Lifetimes
//!
//! The native allocator requires widths that never increase within a block, even after a release. The shared
//! allocations come before any explicit allocation, so each one must be at least as wide as the widest explicit
//! allocation ([`Placement::minimum`]). [`Lowering::allocate_products`] creates the widest one first for the same
//! reason. A block that runs several programs allocates once around all of them.
//!
//! [`Lowering::product`] waits for each issue and copies any result that is not resident out of tensor memory before
//! the next issue can overwrite the leading columns. Products and scale copies are therefore never outstanding
//! together, and all of them use the one completion barrier in [`slot`] 4. Each issue still gets its own token
//! identity, so that the synchronization checks can distinguish them. A product pipeline overlaps its products and uses
//! its own barriers instead.

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap, HashSet};

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrValue, ArrayMemberType, ArrayOperation, ArrayReferenceTransform, ArraySliceAxis,
    ArrayType, AtomId, DataType, DotOperation, Instruction, InstructionId, Operation, RegionId, RegionRef, Typed,
    ValueId,
};
use ryft_kernels::{KernelExtension, KernelOperation, KernelParameterAccess, VerifiedKernel};
use ryft_mlir::DetachedBlock;
use ryft_mlir::dialects::arith;

use crate::kernels::gpu::lowering::allocations::tmem_operation;
use crate::kernels::gpu::lowering::epilogue::{Epilogue, Initializer};
use crate::kernels::gpu::lowering::mma::{MAX_DESCRIPTOR_STRIDE, matrix_axes};
use crate::kernels::gpu::lowering::pipeline::swizzle_columns;
use crate::kernels::gpu::lowering::scaled::ScaleLayout;
use crate::kernels::gpu::lowering::tmem::{RowOperation, ScaleCopy, Tmem, Transport};
use crate::kernels::gpu::lowering::validation::{atom_use_counts, read_only};
use crate::kernels::gpu::lowering::{
    Buffer, IndependentArray, KernelValue, Lowered, Lowering, MatrixPlan, Participants, Plan, Reference, ScalarView,
    Storage, append, arrays, shape, tmem,
};
use crate::kernels::gpu::operations::{GpuExtension, GpuOperation};
use crate::kernels::gpu::quantization::QuantizationOperation;
use crate::kernels::gpu::scheduling::single_block::{SingleBlockLayout, SingleBlockOrder};
use crate::kernels::gpu::synchronization::SynchronizationEvent;
use crate::kernels::gpu::{Error, Mma, Options};

/// One logical matrix product that the compiler manages. Each issue computes a contiguous interval of output channels.
///
/// [`Placement::add`] and [`Placement::add_scaled`] record the shape of the product. Later planning functions choose
/// the issue width, the location of the left-hand side input and the values that stay resident. [`Lowering::product`]
/// reads the final choices.
struct Product {
    /// Contracting axes in the original matrices. Packing reads them as the columns of the left matrix
    /// and the rows of the right matrix.
    axes: [usize; 2],

    /// Logical output rows per block. A tall product reuses the same allocation for each 128-row interval.
    rows: usize,

    /// Element type of the left-hand side input. The right-hand side input has the same type, except that a
    /// split-product schedule `F8E4M3FN` product can read an `F8E5M2` input.
    data_type: DataType,

    /// Number of stored elements along the contraction. An `NVFP4` byte that packs two values counts once.
    contraction: usize,

    /// Layout of the two scale arrays, if the product uses native block scaling.
    scales: Option<Scales>,

    /// Number of output channels in the logical result, which is its full width in columns.
    channels: usize,

    /// Free axis divided between channel groups, in matrix order before any transpose of the result.
    partition: Option<usize>,

    /// Number of output channels that one native issue computes. It starts at 256 or less and planning can halve it.
    width: usize,

    /// Whether the left-hand side input occupies the shared tensor memory input allocation. Otherwise, the product
    /// packs it in shared memory.
    tensor_input: bool,

    /// Exclusive loop carry updated by the following addition, if any.
    accumulator: Option<Accumulator>,

    /// Position of the unscaled sum in the loop inputs and its first column in the accumulator allocation, if the sum
    /// stays in tensor memory across iterations.
    resident_sum: Option<(usize, usize)>,

    /// Position of the invariant left-hand side input in the loop inputs and its first column in the input allocation,
    /// if the input stays in tensor memory across iterations.
    resident_input: Option<(usize, usize)>,
}

impl Product {
    /// A tensor memory store transfers complete vectors of 32 adjacent elements from each of 128 rows.
    fn can_store_input(&self) -> bool {
        self.scales.is_none()
            && self.rows == 128
            && self.partition != Some(0)
            && self.axes[0] == 1
            && self.contraction.is_multiple_of(32)
    }
}

/// An exclusive loop carry that occupies the second shared allocation for the whole launch.
///
/// A block-scaled product can accumulate directly into this `F32` sum. It can also apply row and column factors in
/// order before the computation warps add the result to the sum. [`Placement::plan_scaled_sum`] recognizes the sum
/// during planning. [`Lowering::scaled_sum_instruction`] replaces the source instructions that initialize, update and
/// store it.
pub(super) struct ScaledSum {
    /// Entry instruction that initializes all columns, including when the loop is empty.
    seed: InstructionId,

    /// Initial value and row layout of the resident sum.
    initial: Initializer,

    /// Product in the loop body. The two optional multiplications and the addition into this carry follow it directly.
    product: InstructionId,

    /// Position of the sum in the loop inputs and outputs.
    position: usize,

    /// Row and column factors in multiplication order, or `None` for direct accumulation.
    factors: Option<[AtomId; 2]>,

    /// Final conversion and write of the complete sum.
    outputs: Epilogue,
}

impl ScaledSum {
    /// Recognizes a sum that can stay in the second shared allocation across the loop `id`.
    ///
    /// The second allocation normally holds a packed input. When every product uses block scales, it can hold the carry
    /// instead. The sum must leave enough columns for at least one 32-column issue and its two sets of scales.
    ///
    /// The product must be followed by its addition into the carry, optionally after one multiplication by row factors
    /// and one by column factors. The carry must start at zero and nothing else may read it, including the predicate.
    /// The final sum must only reach stores that an [`Epilogue`] can replace. A sum without factors qualifies only if
    /// another product in the body would make [`Placement::plan_residency`] round the accumulator allocation up to a
    /// width that does not fit.
    ///
    /// Returns `None` if the loop is not in the entry region, the kernel has explicit allocations or no product
    /// matches. The sum then uses ordinary placement.
    fn new<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        placement: &Placement,
        id: InstructionId,
    ) -> Option<Self> {
        let program = kernel.definition().body();
        let entry = program.entry_region_ref();
        if id.region() != entry.id()
            || placement.peak != 0
            || placement.columns[2] == 0
            || placement.products.values().any(|product| product.scales.is_none())
        {
            return None;
        }

        let instruction = program.instruction(id).ok()?;
        let body = program.region_ref(instruction.regions()[1]).ok()?;
        let predicate = program.region_ref(instruction.regions()[0]).ok()?;
        let uses = atom_use_counts(body);

        // At the minimum issue width the two scale allocations have the same native stride.
        let available = 512 - 2 * placement.columns[2];
        for (index, dot) in body.instructions().iter().enumerate() {
            let product = InstructionId::new(body.id(), index);
            let Some(matrix) = placement.products.get(&product) else { continue };
            let width = matrix.channels;
            if width + 32 > available {
                continue;
            }

            let (factors, add, value) = match &body.instructions()[index + 1..] {
                [rows, columns, add, ..]
                    if [rows, columns].iter().all(|op| {
                        matches!(
                            op.operation(),
                            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Mul(_)))
                        )
                    }) && rows.inputs()[0] == dot.outputs()[0]
                        && columns.inputs()[0] == rows.outputs()[0]
                        && uses[rows.outputs()[0].index()] == 1
                        && uses[columns.outputs()[0].index()] == 1 =>
                {
                    (Some([rows.inputs()[1], columns.inputs()[1]]), add, columns.outputs()[0])
                }
                [add, ..]
                    if (width + 32).next_power_of_two() > available
                        && placement.products.keys().any(|&other| other.region() == body.id() && other != product) =>
                {
                    // Keep ordinary residency unless even the smallest temporary rounds the combined allocation up to a
                    // power of two that leaves no room for the scales.
                    (None, add, dot.outputs()[0])
                }
                _ => continue,
            };

            if !matches!(add.operation(), KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_))))
                || add.inputs()[1] != value
                || uses[dot.outputs()[0].index()] != 1
                || uses[add.outputs()[0].index()] != 1
            {
                continue;
            }

            let Some(position) = body.output_ids().iter().position(|&atom| atom == add.outputs()[0]) else {
                continue;
            };
            let Some(outputs) = Epilogue::new(kernel, Some(instruction.outputs()[position]), &[]) else { continue };

            let carry = body.input_ids()[position];
            if add.inputs()[0] != carry
                || uses[carry.index()] != 1
                || (factors.is_none() && body.atoms()[carry.index()].r#type() != body.atoms()[value.index()].r#type())
                || atom_use_counts(predicate)[predicate.input_ids()[position].index()] != 0
            {
                return None;
            }

            // Both factors must be materialized here. A borrowed or deferred expression could read a different view of
            // the storage when the product is split across several issues.
            for (factor, shape) in factors.into_iter().flatten().zip([[128, 1], [1, width]]) {
                let factor_type = body.atoms()[factor.index()].r#type();
                if factor_type.as_array_type().ok()? != &ArrayType::new_static(DataType::F32, shape)
                    || !body.instructions()[..index].iter().any(|op| op.outputs().contains(&factor))
                {
                    return None;
                }
            }

            let input = instruction.inputs()[position];
            let initial = Initializer::new(kernel, input)?;
            let seed = initial.instructions().next()?;
            if !matches!(
                entry.instructions()[seed].operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Zero(_)))
            ) || atom_use_counts(entry)[input.index()] != 1
            {
                return None;
            }

            let seed = InstructionId::new(entry.id(), seed);
            return Some(Self { seed, initial, product, position, factors, outputs });
        }

        None
    }

    /// Omits the shared arrays that the resident sum replaces and keeps the narrow factors available at each issue.
    ///
    /// Planning calls this function once per region, before it reserves shared memory for the region's atoms. In the
    /// entry region it omits the initial value and the outputs of the final conversions. In the loop body it omits
    /// every output from the product through the addition and materializes both factors. Other regions are unchanged.
    ///
    /// # Parameters
    ///
    ///   - `region`: region whose storage is being planned.
    ///   - `skip`: whether each atom of the region needs no shared memory.
    ///   - `depths`: depth of the deferred expression for each atom, where zero selects a materialized array.
    pub(super) fn plan_storage<Extension: KernelExtension>(
        &self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        skip: &mut [bool],
        depths: &mut [u8],
    ) {
        let mut omit = |index: usize| {
            for output in region.instructions()[index].outputs() {
                skip[output.index()] = true;
            }
        };

        if region.id() == self.seed.region() {
            omit(self.seed.index());
            self.outputs.instructions().for_each(omit);
        } else if region.id() == self.product.region() {
            for factor in self.factors.into_iter().flatten() {
                depths[factor.index()] = 0;
            }

            (self.product.index()..=self.addition()).for_each(omit);
        }
    }

    /// Returns the index in the loop body of the addition whose output becomes the next loop carry.
    fn addition(&self) -> usize {
        self.product.index() + if self.factors.is_some() { 3 } else { 1 }
    }

    /// Returns the resident sum as the destination of the product `id`, with its factors in multiplication order.
    ///
    /// Returns `None` for every other product, which then writes an ordinary array. `values` holds the lowered atoms of
    /// the loop body, where both factors must already be available.
    pub(super) fn destination<'a, 'c, 't>(
        &self,
        id: InstructionId,
        values: &'a [Option<Lowered<'c, 't>>],
    ) -> Option<ProductOutput<'a, 'c, 't>> {
        (self.product == id).then(|| {
            let factors =
                self.factors.map(|factors| factors.map(|atom| values[atom.index()].as_ref().unwrap().array()));
            ProductOutput::Sum(factors)
        })
    }

    /// Returns whether the carry at `position` is this sum, which already contains the result of the last issue. The
    /// end of the loop body must not copy such a carry.
    pub(super) fn updates(&self, body: RegionId, position: usize) -> bool {
        self.product.region() == body && self.position == position
    }
}

/// Placement of the two scale arrays of a block-scaled [`Product`].
///
/// The scales of the left-hand side input have one row per output row and the scales of the right-hand side input have
/// one row per output column. [`Placement::plan_packed_inputs`] and [`Placement::plan_residency`] look for inputs that
/// a loop never changes. [`Lowering::begin_product_loop`] copies those once, before the loop.
#[derive(Copy, Clone)]
struct Scales {
    /// Number of rows of the left-hand side input for one program, which is 128 per block.
    rows: usize,

    /// Number of scale blocks per row.
    blocks: usize,

    /// Positions in the loop inputs of the invariant scales of the left-hand and right-hand side inputs. `None` copies
    /// the scales inside the loop.
    invariant: [Option<usize>; 2],

    /// First column of the scales of the left-hand side input in their allocation. Changing scales share the leading
    /// columns.
    first_column: usize,

    /// Left-hand side input that can be packed before the loop, or `None` to pack it at every product.
    packed: Option<PackedInput>,
}

/// An invariant left-hand side input of a block-scaled product that is packed in shared memory before the loop. The
/// packed bytes must remain unchanged while the loop uses their shared transport.
#[derive(Copy, Clone)]
struct PackedInput {
    /// Position of the packed elements in the loop inputs.
    values: usize,

    /// Position of the signed scales in the loop inputs. Only `NVFP4` folds the signs of its block scales into the
    /// packed elements.
    signs: Option<usize>,

    /// Index of the packed bytes within the transport's buffers. [`Plan::share_transports`] assigns it.
    slot: usize,
}

/// An exclusive loop carry updated by adding one product to its previous value or a row-wise multiple of it.
///
/// [`Placement::plan_sums`] recognizes the carry. The product can then add to the carry in place, without a separate
/// array for its own result.
#[derive(Copy, Clone)]
struct Accumulator {
    /// Atom of the array that receives the product. This is the carry or the output of its rescaling, which shares the
    /// storage of the carry.
    input: AtomId,

    /// Position of the carry in the loop inputs and outputs.
    position: usize,

    /// Atom with one factor per row, of shape `[128, 1]`, that rescales the carry before adding the product.
    scale: Option<AtomId>,
}

/// Up to two projections and a dependent update that share one tensor memory allocation in a product pipeline.
///
/// [`MatrixPlan::pair`] identifies the products, their invariant inputs and the carry of one verified loop.
/// [`SingleBlockLayout`] assigns the columns and partitions a wide sum over several blocks. The product pipeline checks
/// that the same inputs, sum and columns can stay live across the entire chain.
#[derive(Copy, Clone)]
pub(super) struct Pair {
    /// First projection, which writes the leading `width` columns of a slot.
    first: Option<InstructionId>,

    /// Optional second projection, which writes the next `width` columns of the slot, and the position in the loop
    /// inputs of its invariant matrix. Shared memory supplies that matrix.
    additional: Option<(InstructionId, usize)>,

    /// Instruction that consumes the converted tile and adds its product to the sum.
    update: Option<InstructionId>,

    /// Position of the first projection's invariant left-hand side input in the loop inputs.
    input: Option<usize>,

    /// Exclusive carry updated by the final product, including any row scale.
    sum: Option<Accumulator>,

    /// Columns reserved for the invariant and alternating block scales, or `None` if the projections are unscaled.
    scales: Option<ScaleLayout>,

    /// Element type of the first product's inputs. Block-scaled products can use different formats.
    data_type: DataType,

    /// Number of columns in each intermediate tile before packing. This is the number of output channels of each
    /// projection and also the update's contraction extent.
    width: usize,

    /// Width of a complete swizzle group if the update can consume a slice of its right-hand side input.
    swizzle: Option<usize>,

    /// Columns used by this block for the entire loop.
    layout: SingleBlockLayout,
}

impl Pair {
    /// Returns the first projection, or `None` if the rows come from staged inputs.
    pub(super) fn first(&self) -> Option<InstructionId> {
        self.first
    }

    /// Returns the other projection if the row operations combine two tiles.
    pub(super) fn additional(&self) -> Option<InstructionId> {
        self.additional.map(|(id, _)| id)
    }

    /// Returns the product that updates the running sum, or `None` if the loop has no sum.
    pub(super) fn update(&self) -> Option<InstructionId> {
        self.update
    }

    /// Returns the earliest product in the loop body, which identifies the loop in reports.
    pub(super) fn leader(&self) -> InstructionId {
        self.first.or(self.update).unwrap()
    }

    /// Returns the loop input position of the first projection's invariant matrix.
    pub(super) fn input(&self) -> Option<usize> {
        self.input
    }

    /// Returns the loop input position of the invariant matrix held in shared memory.
    pub(super) fn additional_input(&self) -> Option<usize> {
        self.additional.map(|(_, position)| position)
    }

    /// Returns the position of the running sum in the loop inputs and outputs.
    pub(super) fn sum(&self) -> Option<usize> {
        self.sum.map(|sum| sum.position)
    }

    /// Returns the row factors in the loop body, if the update rescales the sum.
    pub(super) fn scale(&self) -> Option<AtomId> {
        self.sum?.scale
    }

    /// Returns the tensor memory layout of the block scales, or `None` for ordinary projections. A block-scaled
    /// projection can feed an ordinary `F8E4M3FN` update, in which case the layout reserves only the projection scales.
    pub(super) fn scale_layout(&self) -> Option<ScaleLayout> {
        self.scales
    }

    /// Returns the element type of the first product's inputs.
    pub(super) fn data_type(&self) -> DataType {
        self.data_type
    }

    /// Returns the width of each projection and the contraction dimension of the update.
    pub(super) fn width(&self) -> usize {
        self.width
    }

    /// Returns the allocation that the projections and the update share.
    pub(super) fn layout(&self) -> SingleBlockLayout {
        self.layout
    }

    /// Returns whether each group of 128 rows alternates between two projections in its slot.
    pub(super) fn double_buffers_rows(&self) -> bool {
        self.layout.rows() == 256 && self.layout.stride() == 2 * self.width
    }

    /// Returns whether computing the sum with twice as many blocks could reduce shared memory use.
    pub(super) fn can_partition(&self) -> bool {
        self.layout.can_partition(self.swizzle)
    }

    /// Places two projections per group if all four fit alongside the two running sums.
    pub(super) fn with_double_buffered_rows(mut self) -> Option<Self> {
        self.layout = self.layout.with_double_buffered_rows()?;
        Some(self)
    }

    /// Applies the shared memory constraint of the current attempt and any partition requested by the caller.
    pub(super) fn with_groups(mut self, minimum: usize, order: Option<SingleBlockOrder>) -> Option<Self> {
        self.layout = self.layout.with_groups(minimum, self.swizzle, order)?;
        Some(self)
    }
}

/// Tensor memory layout shared by all compiler-managed products in a block.
///
/// [`Plan::new`](Plan::new) fills it in the order that the module documentation lists. It is immutable during emission,
/// where [`Lowering::allocate_products`] turns [`Self::columns`] into native allocations.
#[derive(Default)]
pub(super) struct Placement {
    /// Whether a single-block pipeline can dedicate a second warpgroup to the next 128 rows.
    paired_rows: bool,

    /// Managed products by instruction.
    products: HashMap<InstructionId, Product>,

    /// Sum held in the second allocation across the loop, in place of packed inputs.
    scaled_sum: Option<ScaledSum>,

    /// Largest simultaneous use by explicit allocations, in columns.
    peak: usize,

    /// Width of the largest explicit allocation in columns. It bounds the shared allocations from below because they
    /// come first and native widths cannot increase within a block.
    minimum: usize,

    /// Column counts for the accumulator, the packed input or [`ScaledSum`], the scales of the left-hand side inputs
    /// and the scales of the right-hand side inputs. Zero means absent.
    columns: [usize; 4],

    /// Non-zero first columns of invariant scales in the third allocation. Synchronization replay must track these
    /// intervals independently of the leading columns.
    scale_offsets: BTreeSet<usize>,

    /// Alternative widths of the first two allocations that keep the largest possible left-hand side input out of
    /// shared memory by narrowing the accumulator. [`Plan::split_product`] applies them at most once.
    fallback: Option<[usize; 2]>,
}

impl Placement {
    /// Allows a second warpgroup to own rows 128 through 255 when planning single-block products.
    pub(super) fn allow_paired_rows(&mut self) {
        self.paired_rows = true;
    }

    /// Returns whether this instruction owns a compiler-managed tensor memory product.
    pub(super) fn contains(&self, id: InstructionId) -> bool {
        self.products.contains_key(&id)
    }

    /// Returns whether this product needs strided packing or a different row layout. The direct matrix
    /// transfers require complete groups of 128 rows in ordinary matrix order.
    pub(super) fn requires_packing(&self, id: InstructionId) -> bool {
        self.products.get(&id).is_some_and(|product| {
            product.axes != [1, 0] || product.rows != 128 && !(self.paired_rows && product.rows == 256)
        })
    }

    /// Returns whether the kernel has any compiler-managed tensor memory product.
    pub(super) fn has_products(&self) -> bool {
        !self.products.is_empty()
    }

    /// Returns the total width of the four shared allocations in columns. Explicit allocations are not included.
    pub(super) fn reserved_columns(&self) -> usize {
        self.columns.iter().sum()
    }

    /// Returns the array that receives this product directly, which is the loop carry or its rescaled value.
    pub(super) fn accumulator(&self, id: InstructionId) -> Option<AtomId> {
        Some(self.products.get(&id)?.accumulator?.input)
    }

    /// Returns the resident sum in the second allocation, if any.
    pub(super) fn scaled_sum(&self) -> Option<&ScaledSum> {
        self.scaled_sum.as_ref()
    }

    /// Returns the product that writes the second allocation directly, leaving the first for other products.
    fn direct_sum(&self) -> Option<InstructionId> {
        self.scaled_sum().filter(|sum| sum.factors.is_none()).map(|sum| sum.product)
    }

    /// Returns whether the array operation at `index` can run while the tensor cores work on the following product.
    ///
    /// The output must be private and can wait if neither the product nor an intervening transpose reads it. A product
    /// that accumulates in place keeps the source order, since the calculation could read its carry. The caller must
    /// check that the output has its own shared storage. If the result is `true`, [`Lowering::product`] runs the
    /// operation between its first commit and the matching wait.
    pub(super) fn can_overlap<Extension: KernelExtension>(
        &self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        index: usize,
    ) -> bool {
        let instructions = region.instructions();
        let output = instructions[index].outputs()[0];
        let mut next = index + 1;
        if let Some(instruction) = instructions.get(next)
            && matches!(
                instruction.operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Transpose(_))),
            )
            && !instruction.inputs().contains(&output)
        {
            next += 1;
        }

        let id = InstructionId::new(region.id(), next);
        self.contains(id) && self.accumulator(id).is_none() && !instructions[next].inputs().contains(&output)
    }

    /// Returns the types of the shared memory buffers that hold this product's packed inputs and scales.
    ///
    /// Emission finds each buffer by its position. Buffers that a product does not need are absent, which moves the
    /// later ones forward. A block-scaled product always has the first two, so its positions are fixed.
    ///
    ///   | Order | Buffer                              | Present if                                                |
    ///   | ----- | ----------------------------------- | --------------------------------------------------------- |
    ///   | 1     | Packed left-hand side input         | The input is not in tensor memory                         |
    ///   | 2     | Scale transport for both sides      | The product uses block scales                             |
    ///   | 3     | Signs of the left-hand side scales  | The product uses `NVFP4`                                  |
    ///   | 4     | Signs of the right-hand side scales | The product uses `NVFP4`                                  |
    ///   | Last  | Packed right-hand side input        | `direct` is `false`                                       |
    ///
    /// The right-hand side buffer covers one issue. When two blocks cooperate, each packs half of it.
    /// [`Plan::share_transports`] can insert more packed left-hand side inputs just before it.
    ///
    /// # Parameters
    ///
    ///   - `id`: managed product.
    ///   - `direct`: whether the tensor cores read the right-hand side input from its original shared tile.
    pub(super) fn transports(&self, id: InstructionId, direct: bool) -> Vec<ArrayType> {
        let mut buffers = Vec::new();

        let product = &self.products[&id];
        if !product.tensor_input {
            buffers.push(ArrayType::new_static(product.data_type, [product.rows.min(128) * product.contraction]));
        }

        if let Some(scales) = product.scales {
            // Both copies use the same transport. Each waits before the next one starts. The signs stay live through
            // packing, so the two signed inputs need separate slots.
            let scale_type = if product.data_type == DataType::U8 { DataType::F8E4M3FN } else { DataType::F8E8M0FNU };
            let source = ArrayType::new_static(scale_type, [product.width.max(128), scales.blocks]);
            buffers.push(tmem::scale_requirements(&source, ScaleCopy::Replicated).unwrap());
            if product.data_type == DataType::U8 {
                buffers.push(ArrayType::new_static(DataType::U8, [scales.rows, scales.blocks]));
                buffers.push(ArrayType::new_static(DataType::U8, [product.width, scales.blocks]));
            }
        }

        if !direct {
            let blocks = product.scales.map_or(1, |scales| scales.rows / 128);
            buffers.push(ArrayType::new_static(product.data_type, [product.contraction * product.width / blocks]));
        }

        buffers
    }

    /// Records an ordinary matrix multiplication whose issues start with at most 256 output channels.
    ///
    /// The final plan checks that an unscaled `F8E4M3FN` product has a matching split-product or paired schedule and
    /// that a product with 16 output channels belongs to a pair of projections (see [`Plan::unsupported_product`]).
    /// For split products, `launch_rows` gives the height of the scheduled product. Ordinary products require
    /// one block per cluster and derive the output height from the left input.
    /// Only a split-product schedule also accepts an `F8E5M2` right-hand side input.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] if the shapes, data types or dimensions do not match the native instruction.
    pub(super) fn add(
        &mut self,
        id: InstructionId,
        operation: &DotOperation,
        inputs: &[ArrayType; 2],
        launch_rows: usize,
        split_products: bool,
    ) -> Result<(), Error> {
        if launch_rows != 128 && !(split_products && launch_rows == 256) {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: "ordinary `tcgen05` matrix multiplication requires one block per cluster".to_owned(),
            });
        }

        let data_type = inputs[0].data_type();
        let right = inputs[1].data_type();
        let compatible = match data_type {
            DataType::F16 | DataType::BF16 => right == data_type,
            DataType::F8E4M3FN => right == data_type || split_products && right == DataType::F8E5M2,
            _ => false,
        };
        let axes = matrix_axes(operation);
        if axes.is_none()
            || inputs.iter().any(|input| input.rank() != 2)
            || !operation.precision().is_default()
            || operation.accumulation_type() != Some(DataType::F32)
            || !compatible
        {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: "`tcgen05` requires a matrix product with matching `F16`, `BF16`, or `F8E4M3FN` inputs and \
                         explicit `F32` accumulation. `F8E4M3FN` split products accept an `F8E5M2` right input"
                    .to_owned(),
            });
        }

        let left = shape(&inputs[0])?;
        let right = shape(&inputs[1])?;
        let axes = axes.unwrap();
        let rows = left[1 - axes[0]];
        let contraction = left[axes[0]];
        let channels = right[1 - axes[1]];
        let step = 32 / (data_type.bit_width() / 8);
        if !matches!(rows, 64 | 128 | 256)
            || contraction == 0
            || contraction > MAX_DESCRIPTOR_STRIDE
            || !contraction.is_multiple_of(step)
            || !(16..=512).contains(&channels)
            || !channels.is_power_of_two()
        {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: format!(
                    "`tcgen05` requires `M` in [64, 128, 256], positive `K` divisible by {step} below 16384, and `N` \
                     a power of two in [32, 512] or 16 in a pair of `BF16` projections",
                ),
            });
        }

        // Split products check the contracting axes separately for each role in the loop.
        if (rows != launch_rows && split_products)
            || ((rows != 128 || axes != [1, 0]) && (data_type == DataType::F8E4M3FN || channels == 16))
        {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: "transposed inputs or a result with 64 or 256 rows require an `F16` or `BF16` product \
                         with at least 32 output columns. Split products require the row count of their schedule"
                    .to_owned(),
            });
        }

        self.products.insert(
            id,
            Product {
                axes,
                rows,
                data_type,
                contraction,
                scales: None,
                channels,
                partition: None,
                width: channels.min(256),
                tensor_input: false,
                accumulator: None,
                resident_sum: None,
                resident_input: None,
            },
        );
        Ok(())
    }

    /// Records a native block-scaled product after type inference has checked the element and scale layouts.
    ///
    /// `inputs` holds the types of the left-hand side input, the right-hand side input and their scales, in this order.
    /// The width of the left-hand side scales depends only on the input shape, so this function already reserves it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] if the options do not select [`Mma::Tmem`], the input does not have the
    /// expected number of logical rows or the scales exceed the native limits.
    pub(super) fn add_scaled(
        &mut self,
        id: InstructionId,
        options: &Options,
        inputs: &[ArrayType; 4],
        expected_rows: usize,
    ) -> Result<(), Error> {
        let left = shape(&inputs[0])?;
        let rows = left[0];
        let channels = shape(&inputs[3])?[0];
        let blocks = shape(&inputs[2])?[1];
        if options.mma() != Some(Mma::Tmem) || rows != expected_rows {
            return Err(Error::Unsupported {
                operation: GpuOperation::BlockScaledMatmul.name(),
                reason: "native block scaling requires `Mma::Tmem` and one block per 128 output rows".to_owned(),
            });
        }

        // Splitting the output can narrow only the right-hand side scales. Check the block limit at this instruction.
        self.columns[2] = self.columns[2].max(tmem::scale_columns(rows, blocks)?);
        self.products.insert(
            id,
            Product {
                axes: [1, 0],
                rows: 128,
                data_type: inputs[0].data_type(),
                contraction: left[1],
                scales: Some(Scales { rows, blocks, invariant: [None; 2], first_column: 0, packed: None }),
                channels,
                partition: None,
                width: channels.min(256),
                tensor_input: false,
                accumulator: None,
                resident_sum: None,
                resident_input: None,
            },
        );

        Ok(())
    }

    /// Records an explicit allocation at its point of use in the source program.
    ///
    /// `allocated` is the total width of the explicit allocations that are live at this point, including the new one,
    /// and `columns` is the width of the new one.
    pub(super) fn observe(&mut self, allocated: usize, columns: usize) {
        self.peak = self.peak.max(allocated);
        self.minimum = self.minimum.max(columns);
    }

    /// Selects a [`ScaledSum`] for the loop `id`, if one qualifies, before reserving tensor memory for its products.
    ///
    /// The caller must have recorded every product and every explicit allocation of the kernel.
    pub(super) fn plan_scaled_sum<Extension: KernelExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        id: InstructionId,
    ) {
        self.scaled_sum = ScaledSum::new(kernel, self, id);
    }

    /// Chooses the widths of the shared allocations and reserves shared memory for their addresses.
    ///
    /// The accumulator starts at the widest issue and halves until it fits together with any scales and [`ScaledSum`].
    /// This prefers a full result before reserving columns for a packed input. The input allocation then holds the
    /// largest left-hand side input that fits in the remaining columns. Larger inputs are packed in shared memory. If a
    /// narrower accumulator would let a larger input fit, the function records those widths in [`Self::fallback`]. For
    /// example, with 128 columns of explicit allocations, a `BF16` product with contraction 512 and 256 output channels
    /// starts with widths `[256, 0]` and the fallback `[128, 256]`.
    ///
    /// The native allocator requires powers of two that never increase, even across releases, so each reservation must
    /// be at least as wide as every explicit allocation.
    ///
    /// Appends one 32-bit address slot to `storage` for each allocation that either choice needs and one 64-bit slot
    /// for the completion barrier. Does nothing if the kernel has no managed products.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] if the narrowest accumulator and the required scales exceed the columns left by
    /// the explicit allocations.
    pub(super) fn reserve(&mut self, storage: &mut Vec<(ValueId, ArrayType)>) -> Result<(), Error> {
        let direct = self.direct_sum();
        let width = self.products.iter().filter_map(|(&id, product)| (Some(id) != direct).then_some(product.width));
        let Some(width) = width.max() else { return Ok(()) };
        let sum = self.scaled_sum().map_or(0, |sum| self.products[&sum.product].channels);
        let mut available = 512 - self.peak - sum;
        let minimum = self.minimum.max(32);
        let scaled = self.columns[2] != 0;
        if !scaled && available < minimum {
            return Err(Error::Unsupported {
                operation: "dot",
                reason: format!(
                    "a tensor memory reservation requires {minimum} columns but only {available} are available"
                ),
            });
        }

        let mut result = width.max(minimum);
        while result > available && result > minimum {
            result /= 2;
        }

        // A narrower result also narrows its right-hand side scales. Reserve the widest view of each input across
        // products, including the minimum width imposed by later explicit allocations.
        if scaled {
            loop {
                let mut columns = [self.columns[2].max(minimum), minimum];
                for (&id, product) in &self.products {
                    let Some(scales) = product.scales else { continue };
                    let width = if Some(id) == direct { product.width } else { product.width.min(result) };
                    columns[1] = columns[1].max(tmem::scale_columns(width, scales.blocks)?);
                }

                let required = result + columns[0] + columns[1];
                if required <= available {
                    self.columns[2..].copy_from_slice(&columns);
                    available -= columns[0] + columns[1];
                    break;
                }

                if result == minimum {
                    return Err(Error::Unsupported {
                        operation: GpuOperation::BlockScaledMatmul.name(),
                        reason: format!(
                            "the accumulator and both scales require {required} columns but only {available} are \
                             available"
                        ),
                    });
                }

                result /= 2;
            }
        }

        let input_width = |remaining| {
            self.products
                .values()
                .filter(|product| product.can_store_input())
                .map(|product| (product.contraction / 2).next_power_of_two().max(minimum))
                .filter(|&width| width <= remaining)
                .max()
                .unwrap_or(0)
        };

        let input = sum.max(input_width(available - result));
        let largest = sum.max(input_width(available - minimum));
        self.assign([result, input]);
        if largest > input {
            while result + largest > available {
                result /= 2;
            }
            self.fallback = Some([result, largest]);
        }

        // Each allocation needs an address. The fallback may introduce an input allocation after this pass.
        for (index, width) in [result, largest, self.columns[2], self.columns[3]].into_iter().enumerate() {
            if width != 0 {
                storage.push((slot(index), ArrayType::scalar(DataType::U32)));
            }
        }
        storage.push((slot(4), ArrayType::scalar(DataType::U64)));

        Ok(())
    }

    /// Replaces the shared address slots with the shapes that synchronization checks observe.
    ///
    /// The accumulator and [`ScaledSum`] appear as `F32` matrices and the packed input as a `U16` matrix with two
    /// elements per column. Each scale interval at a non-zero column gets its own entry, whose shape
    /// [`Lowering::copy_product_scales`] updates with every copy. A launch with a product pipeline or two cooperating
    /// blocks does not use these allocations and must not call this function.
    pub(super) fn describe_storage(&self, storage: &mut HashMap<ValueId, ArrayType>) {
        let [result, input, ..] = self.columns;
        if result != 0 {
            let rows = self.products.values().find_map(|product| product.scales).map_or(128, |scales| scales.rows);
            storage.insert(slot(0), ArrayType::new_static(DataType::F32, [rows, result]));
        }

        if self.scaled_sum.is_some() {
            storage.insert(slot(1), ArrayType::new_static(DataType::F32, [128, input]));
        } else if input != 0 {
            storage.insert(slot(1), ArrayType::new_static(DataType::U16, [128, input * 2]));
        }

        for &column in &self.scale_offsets {
            storage.insert(scale_slot(column), ArrayType::scalar(DataType::U32));
        }
    }

    /// Finds invariant left-hand side inputs of block-scaled products that can be packed once, before the loop.
    ///
    /// The caller must pass the body of an exclusive counted loop with more than one iteration. The predicate of such a
    /// loop only compares scalars. A nested region could reuse the same transport, so a body with one keeps packing
    /// inside the loop. An `NVFP4` input also needs invariant scales because their signs are folded into the packed
    /// elements. [`Plan::share_transports`] later assigns the buffers and withdraws the inputs that would be
    /// overwritten.
    pub(super) fn plan_packed_inputs<Extension: KernelExtension>(
        &mut self,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    ) {
        if self.products.is_empty() || body.instructions().iter().any(|instruction| !instruction.regions().is_empty()) {
            return;
        }

        for (index, instruction) in body.instructions().iter().enumerate() {
            let id = InstructionId::new(body.id(), index);
            let Some(product) = self.products.get_mut(&id) else { continue };
            let Some(scales) = &mut product.scales else { continue };

            let inputs = instruction.inputs();
            let invariant = |atom| {
                body.input_ids()
                    .iter()
                    .position(|&input| input == atom)
                    .filter(|&position| body.output_ids()[position] == atom)
            };

            let Some(values) = invariant(inputs[0]) else { continue };
            let signs = if product.data_type == DataType::U8 {
                let Some(position) = invariant(inputs[2]) else { continue };
                Some(position)
            } else {
                None
            };

            scales.packed = Some(PackedInput { values, signs, slot: 0 });
        }
    }

    /// Finds products that can add directly into an exclusive loop carry.
    ///
    /// The next instruction must be the only user of the product and must add it to a carry. A row-wise rescaling can
    /// update the carry in place first, since each thread reads only the elements it owns. Each match sets
    /// [`Product::accumulator`] and omits the shared array for the product's own result. The product of a [`ScaledSum`]
    /// without factors is skipped because it already accumulates in tensor memory.
    ///
    /// # Parameters
    ///
    ///   - `region`: loop body with a single caller.
    ///   - `uses`: number of uses of each atom in the region.
    ///   - `accumulators`: carry that holds each elementwise sum. This function adds the rescaled carry and its sum.
    ///   - `skip_storage`: whether each atom of the region needs no shared memory.
    pub(super) fn plan_sums<Extension: KernelExtension>(
        &mut self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        uses: &[usize],
        accumulators: &mut HashMap<ValueId, AtomId>,
        skip_storage: &mut [bool],
    ) {
        if self.products.is_empty() {
            return;
        }

        let direct = self.direct_sum();
        for (index, pair) in region.instructions().windows(2).enumerate() {
            let id = InstructionId::new(region.id(), index);
            if direct == Some(id) || self.requires_packing(id) {
                continue;
            }
            let Some(product) = self.products.get_mut(&id) else { continue };
            let output = pair[0].outputs()[0];
            let [sum] = pair[1].outputs() else { continue };
            if uses[output.index()] != 1 || !pair[1].inputs().contains(&output) {
                continue;
            }

            let id = ValueId::new(region.id(), *sum);
            let Some(position) = region.output_ids().iter().position(|end| end == sum) else { continue };
            let accumulator = if let Some(&input) = accumulators.get(&id) {
                Accumulator { input, position, scale: None }
            } else {
                let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_))) = pair[1].operation()
                else {
                    continue;
                };

                let carry = region.input_ids()[position];
                let scaled = pair[1].inputs()[0];
                if uses[carry.index()] != 1 || uses[scaled.index()] != 1 || uses[sum.index()] != 1 || scaled == output {
                    continue;
                }

                let Some(scale) = region.instructions()[..index].iter().rev().find(|op| op.outputs() == [scaled])
                else {
                    continue;
                };
                if !matches!(
                    scale.operation(),
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Mul(_)))
                ) || scale.inputs()[0] != carry
                    || !row_factors(region, scale.inputs()[1], product.rows)
                    || region.atoms()[carry.index()].r#type() != region.atoms()[output.index()].r#type()
                {
                    continue;
                }

                accumulators.insert(ValueId::new(region.id(), scaled), carry);
                accumulators.insert(id, carry);

                Accumulator { input: scaled, position, scale: Some(scale.inputs()[1]) }
            };

            product.accumulator = Some(accumulator);
            skip_storage[output.index()] = true;
        }
    }

    /// Returns the one product in the loop body that updates an exclusive carry, along with that carry.
    ///
    /// Returns `None` if no product or several products update a carry, or if the predicate reads the carry. A
    /// predicate reading the carry would need an up-to-date array even when the product keeps the sum in tensor memory
    /// or computes only some of its columns.
    fn loop_sum<Extension: KernelExtension>(
        &self,
        condition: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    ) -> Option<(InstructionId, Accumulator)> {
        let mut sums = (0..body.instructions().len()).filter_map(|index| {
            let id = InstructionId::new(body.id(), index);
            Some((id, self.products.get(&id)?.accumulator?))
        });
        let (id, sum) = sums.next()?;
        let carry = condition.input_ids()[sum.position];
        if sums.next().is_some()
            || condition.instructions().iter().any(|instruction| instruction.inputs().contains(&carry))
        {
            return None;
        }

        Some((id, sum))
    }

    /// Reserves disjoint columns for one sum and one invariant input per loop once the channel split is known.
    ///
    /// All other products use the leading columns in turn. A resident value starts after the widest interval that they
    /// need, and its allocation grows to the next power of two that covers it. The first candidate in instruction order
    /// that fits becomes resident. The sum gets the first chance to use spare columns, followed by the input. A value
    /// that does not fit is written to tensor memory again for each product, so residency never causes a planning
    /// failure.
    ///
    /// A rescaled sum still needs its ordinary array between iterations, and a predicate must always see the latest
    /// value of a carry it reads. A loop with a nested region or a product in its predicate has no resident values.
    /// This function also chooses the invariant scales of each loop.
    ///
    /// `channel_groups` gives the block count and width of a partitioned sum. Earlier loops can still need all
    /// columns to compute a reduction that every group reads.
    pub(super) fn plan_residency<Extension: KernelExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        channel_groups: Option<(usize, usize)>,
    ) -> Result<(), Error> {
        if self.products.is_empty() {
            return Ok(());
        }

        let entry = kernel.definition().body().entry_region_ref();
        for (_, instruction) in entry.instructions_in_closure() {
            if !matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_))) {
                continue;
            }
            let condition = entry.with_id(instruction.regions()[0])?;
            let body = entry.with_id(instruction.regions()[1])?;

            // A product in the predicate can replace a retained input or either set of scales before the body runs.
            if condition.instructions_in_closure().any(|(id, _)| self.contains(id))
                || body.instructions().iter().any(|instruction| !instruction.regions().is_empty())
            {
                continue;
            }

            let products = body
                .instructions()
                .iter()
                .enumerate()
                .filter_map(|(index, instruction)| {
                    let id = InstructionId::new(body.id(), index);
                    self.products.contains_key(&id).then(|| (id, instruction.inputs()[0]))
                })
                .collect::<Vec<_>>();

            self.plan_scales(body, &products);

            let available = 512 - self.peak - self.columns[2] - self.columns[3];
            for &(id, _) in &products {
                let product = &self.products[&id];
                let Some(Accumulator { position, scale: None, .. }) = product.accumulator else { continue };
                if condition
                    .instructions()
                    .iter()
                    .any(|instruction| instruction.inputs().contains(&condition.input_ids()[position]))
                {
                    continue;
                }

                let width = if product.partition == Some(1) { channel_groups.unwrap().1 } else { product.channels };
                let start = products
                    .iter()
                    .filter(|&&(other, _)| other != id)
                    .map(|(other, _)| self.products[other].width)
                    .max()
                    .unwrap_or(0);
                let columns = (start + width).next_power_of_two().max(self.columns[0]);
                if columns + self.columns[1] <= available {
                    self.products.get_mut(&id).unwrap().resident_sum = Some((position, start));
                    self.columns[0] = columns;
                    break;
                }
            }

            for &(id, left) in &products {
                let product = &self.products[&id];
                let Some(position) = body.input_ids().iter().position(|&input| input == left) else { continue };
                if !product.tensor_input || body.output_ids()[position] != left {
                    continue;
                }

                let start = products
                    .iter()
                    .filter(|&&(_, input)| input != left)
                    .map(|(other, _)| &self.products[other])
                    .filter(|product| product.tensor_input)
                    .map(|product| product.contraction / 2)
                    .max()
                    .unwrap_or(0);
                let columns = (start + product.contraction / 2).next_power_of_two().max(self.columns[1]);
                if self.columns[0] + columns <= available {
                    for &(other, input) in &products {
                        if input == left && self.products[&other].tensor_input {
                            self.products.get_mut(&other).unwrap().resident_input = Some((position, start));
                        }
                    }
                    self.columns[1] = columns;
                    break;
                }
            }
        }

        Ok(())
    }

    /// Assigns disjoint column intervals to the invariant scales of left-hand side inputs in one loop body.
    ///
    /// All varying scales reuse the same leading columns. Every product with invariant scales then gets its own
    /// interval after them. If the intervals exceed the allocation, it can only grow into spare columns when a
    /// [`ScaledSum`] already pushes the reservation above 256 columns. Two such blocks could not share the 512 columns
    /// anyway. Otherwise, the scales are copied again in every iteration.
    ///
    /// The scales of a right-hand side input are retained only if the body has one block-scaled product and that
    /// product runs as a single issue. `products` lists the managed products of the body with their left-hand side
    /// inputs.
    fn plan_scales<Extension: KernelExtension>(
        &mut self,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        products: &[(InstructionId, AtomId)],
    ) {
        let invariant = |input| {
            body.input_ids()
                .iter()
                .position(|&atom| atom == input)
                .filter(|&position| body.output_ids()[position] == input)
        };
        let count = products.iter().filter(|(id, _)| self.products[id].scales.is_some()).count();
        let mut retained = Vec::new();
        let mut column = 0;
        for &(id, _) in products {
            let product = self.products.get_mut(&id).unwrap();
            let Some(scales) = &mut product.scales else { continue };
            let inputs = body.instructions()[id.index()].inputs();

            // Each issue of a split product needs a different interval of right-hand side scales.
            if count == 1 && product.width == product.channels {
                scales.invariant[1] = invariant(inputs[3]);
            }

            // Another product can reuse the sign buffer. Only retain signed scales if the signs have already been
            // folded into the packed input or no other scaled product can overwrite them.
            let width = tmem::scale_width(scales.rows, scales.blocks);
            if let Some(position) = invariant(inputs[2])
                && (count == 1 || product.data_type != DataType::U8 || scales.packed.is_some())
            {
                retained.push((id, position, width));
            } else {
                column = column.max(width);
            }
        }

        let required = column + retained.iter().map(|&(_, _, width)| width).sum::<usize>();
        if required > self.columns[2] {
            let width = required.next_power_of_two();
            let reserved = self.reserved_columns();
            if self.scaled_sum.is_none() || reserved <= 256 || reserved - self.columns[2] + width > 512 {
                return;
            }
            self.columns[2] = width;
        }

        for (id, position, width) in retained {
            let scales = self.products.get_mut(&id).unwrap().scales.as_mut().unwrap();
            scales.invariant[0] = Some(position);
            scales.first_column = column;
            if column != 0 {
                self.scale_offsets.insert(column);
            }
            column += width;
        }
    }

    /// Sets the widths of the accumulator and input allocations and updates every product to match.
    ///
    /// Each product narrows its issues to the accumulator, except the product of a [`ScaledSum`] without factors, which
    /// writes the other allocation. An unscaled left-hand side input moves to tensor memory if it fits. Each 32-bit
    /// input column stores two elements. A computation thread transfers a full vector of 32 elements at a time, so the
    /// contraction must be a multiple of 32.
    fn assign(&mut self, [result, input]: [usize; 2]) {
        let direct = self.direct_sum();
        self.columns[0] = result;
        self.columns[1] = input;
        for (&id, product) in &mut self.products {
            if Some(id) != direct {
                product.width = product.width.min(result);
            }
            product.tensor_input = product.can_store_input() && product.contraction / 2 <= input;
        }
    }
}

impl MatrixPlan {
    /// Returns the input element type of an ordinary pipeline product. A block-scaled product has its own packing step,
    /// even when its right-hand side matrix has a native cell layout.
    pub(super) fn ordinary_input_type(&self, id: InstructionId) -> Option<DataType> {
        let product = &self.placement.products[&id];
        product.scales.is_none().then_some(product.data_type)
    }

    /// Fits the projections and the optional update of the loop `id` in a single allocation per block.
    ///
    /// The loop body must have one or two projections, each with its own invariant left-hand side input, or an update
    /// that consumes rows computed from staged tiles. With both, the update must come last, contract the output
    /// channels of the projections and depend on every projection. If the sum does not fit or has more than 256
    /// columns, [`SingleBlockLayout`] partitions it across blocks.
    ///
    /// Returns `None` if the kernel has explicit allocations, the loop does not match or its columns exceed the budget.
    /// The caller then lowers the kernel without a product pipeline. This function does not check everything a pipeline
    /// needs. The copy pipeline checks the staged tiles and the row planner checks the intervening operations.
    pub(super) fn pair<Extension: GpuExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        id: InstructionId,
    ) -> Option<Pair> {
        self.pair_with_order(kernel, id, None)
    }

    /// With prefix publication each row group owns a single projection slot throughout the loop and the entire
    /// invariant is in shared memory.
    pub(super) fn pair_with_order<Extension: GpuExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        id: InstructionId,
        publication: Option<SingleBlockOrder>,
    ) -> Option<Pair> {
        let program = kernel.definition().body();
        let instruction = program.instruction(id).ok()?;
        if self.placement.peak != 0
            || !matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
        {
            return None;
        }

        let condition = program.region_ref(instruction.regions()[0]).ok()?;
        let body = program.region_ref(instruction.regions()[1]).ok()?;
        if !condition.instructions().iter().all(|instruction| read_only(instruction.operation())) {
            return None;
        }

        let mut products = (0..body.instructions().len())
            .map(|index| InstructionId::new(body.id(), index))
            .filter(|&id| self.placement.contains(id))
            .collect::<Vec<_>>();
        if products.iter().any(|&id| self.placement.requires_packing(id)) {
            return None;
        }
        let first = *products.first()?;
        let projection = &self.placement.products[&first];
        if products.iter().any(|id| self.placement.products[id].rows != projection.rows) {
            return None;
        }
        let scaled = projection.scales.is_some();
        if publication.is_some() {
            if scaled || projection.data_type != DataType::BF16 || products.len() != 2 {
                return None;
            }
        } else if projection.rows == 256
            && (scaled
                || projection.data_type != DataType::BF16
                || products.len() != 2
                || projection.contraction != 128
                || !matches!(projection.channels, 64 | 128))
        {
            return None;
        }
        if !scaled && projection.data_type == DataType::F8E4M3FN {
            return None;
        }

        // The pipeline replaces the entire loop. Only the ordinary row code emits tile stores.
        let mut encoding = None;
        for instruction in body.instructions() {
            match instruction.operation() {
                KernelOperation::Extension(extension) if scaled => match extension.operation() {
                    GpuOperation::BlockScaledMatmul => {}
                    GpuOperation::Quantization(QuantizationOperation::Mxfp8Quantize) if encoding.is_none() => {
                        encoding = Some(instruction);
                    }
                    _ => return None,
                },
                operation if read_only(operation) || !scaled && stores_tile(operation) => {}
                _ => return None,
            }
        }

        let ordinary_update = scaled && self.placement.products[products.last()?].scales.is_none();
        let update = if !scaled || ordinary_update {
            if encoding.is_some() {
                return None;
            }
            if products.len() == 1 {
                return self.single(condition, body, first);
            }
            Some(self.placement.loop_sum(condition, body)?)
        } else if let Some(encoding) = encoding {
            // The row code sends both encoded outputs directly to the update. Neither has ordinary array storage.
            let (update, sum) = if let Some(resident) = self.placement.scaled_sum() {
                let update = self.placement.direct_sum()?;
                let position = resident.position;
                let input = *body.input_ids().get(position)?;
                (update, Accumulator { input, position, scale: None })
            } else {
                // Row-rescaled carries use the same exclusive update as ordinary products.
                self.placement.loop_sum(condition, body)?
            };

            let [elements, _, scales, _] = program.instruction(update).ok()?.inputs() else { return None };
            let coefficients = body.atoms()[encoding.inputs()[0].index()].r#type();
            let uses = atom_use_counts(body);
            if update.region() != body.id()
                || encoding.outputs() != [*elements, *scales]
                || encoding.outputs().iter().any(|output| uses[output.index()] != 1)
                || coefficients.as_array_type().ok()?.data_type() != DataType::F32
            {
                return None;
            }

            Some((update, sum))
        } else if self.placement.scaled_sum().is_none() {
            None
        } else {
            return None;
        };

        let (update, sum) = update.unzip();
        let channels = if let Some(update) = update {
            let product = &self.placement.products[&update];
            if products.pop()? != update
                || product.contraction != projection.channels
                || product.channels < 32
                || !scaled && (self.product_tile(update).is_none() || product.data_type != projection.data_type)
            {
                return None;
            }

            if ordinary_update {
                let tile = self.product_tile(update)?;
                if product.data_type != DataType::F8E4M3FN
                    || product.contraction != 64
                    || product.channels < swizzle_columns(product.data_type)
                    || !tile.swizzled()
                    || !tile.contiguous_columns()
                {
                    return None;
                }
            }

            product.channels
        } else {
            0
        };

        // Each projection combines an invariant matrix with an independently staged tile. Their outputs occupy adjacent
        // ranges of equal width until the computation warps combine them into one converted tile.
        let mut scale_columns = 0;
        let mut invariant = |id: InstructionId| {
            let matrix = &self.placement.products[&id];
            let inputs = body.instructions()[id.index()].inputs();
            if matrix.scales.is_some() != scaled
                || !matrix.contraction.is_multiple_of(32)
                || matrix.channels != projection.channels
            {
                return None;
            }

            if let Some(scales) = matrix.scales {
                if matrix.contraction > 512 || !matches!(matrix.channels, 32 | 64) || matrix.accumulator.is_some() {
                    return None;
                }
                invariant_input(condition, body, inputs[2])?;
                scale_columns += tmem::scale_width(scales.rows, scales.blocks);
            } else if self.product_tile(id).is_none()
                || matrix.data_type != projection.data_type
                || matrix.contraction != projection.contraction
                || !matches!(matrix.channels, 16 | 32 | 64 | 128)
            {
                return None;
            }

            invariant_input(condition, body, inputs[0])
        };

        let input = invariant(first)?;
        let additional = match products.as_slice() {
            [_] => None,
            &[_, id] => Some((id, invariant(id)?)),
            _ => return None,
        };

        if projection.channels == 16
            && (additional.is_none() || update.is_none() || projection.data_type != DataType::BF16)
        {
            return None;
        }

        // Each block repeats the projections. Only a swizzled update with contiguous output columns can consume its own
        // slice of the right-hand side, in groups of 64 BF16 or 128 F8E4M3FN elements.
        let swizzle = update.and_then(|id| {
            let product = &self.placement.products[&id];
            let tile = self.product_tile(id)?;
            (product.scales.is_none()
                && matches!(product.data_type, DataType::BF16 | DataType::F8E4M3FN)
                && tile.swizzled()
                && tile.contiguous_columns())
            .then(|| swizzle_columns(product.data_type))
        });
        let scales = scaled.then(|| ScaleLayout::new(scale_columns, if ordinary_update { 0 } else { channels }));
        let layout = if let Some(order) = publication {
            SingleBlockLayout::published(projection.rows, projection.channels, projection.contraction, channels, order)?
        } else {
            let layout = SingleBlockLayout::new(
                products.len(),
                projection.channels,
                projection.contraction,
                projection.data_type,
                scales.map(ScaleLayout::columns),
                channels,
                swizzle,
            )?;
            if projection.rows == 256 {
                if channels != 128 {
                    return None;
                }
                layout.with_paired_rows()?
            } else {
                layout
            }
        };
        let pair = Pair {
            first: Some(first),
            additional,
            update,
            input: Some(input),
            sum,
            scales,
            data_type: projection.data_type,
            width: projection.channels,
            swizzle,
            layout,
        };
        let Some(update) = update else { return Some(pair) };

        // Track one bit per projection. Every projection must contribute to the update through the row operations,
        // including views and selections after conversion to the update's input type.
        let mut dependencies = vec![0u8; body.atoms().len()];
        dependencies[body.instructions()[first.index()].outputs()[0].index()] = 1;

        let required = if let Some((id, _)) = additional {
            dependencies[body.instructions()[id.index()].outputs()[0].index()] = 2;
            3
        } else {
            1
        };

        for operation in &body.instructions()[first.index() + 1..update.index()] {
            let inputs = match operation.operation() {
                KernelOperation::Portable(ArrayIrOperation::Array(
                    ArrayOperation::ZeroLike(_)
                    | ArrayOperation::OneLike(_)
                    | ArrayOperation::FillLike(_)
                    | ArrayOperation::IotaLike(_),
                )) => continue,
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::BroadcastLike(_))) => {
                    &operation.inputs()[..1]
                }
                _ => operation.inputs(),
            };
            let mask = inputs.iter().fold(0, |mask, input| mask | dependencies[input.index()]);
            for output in operation.outputs() {
                dependencies[output.index()] |= mask;
            }
        }

        (dependencies[body.instructions()[update.index()].inputs()[0].index()] == required).then_some(pair)
    }

    /// Lays out a loop with one unscaled product.
    ///
    /// The product either adds rows computed from staged inputs to the sum or projects an invariant input to tiles that
    /// the loop stores. The first layout has only [`Pair::update`] and no invariant columns. The second has only
    /// [`Pair::first`] and no sum. Returns `None` if the product fits neither form or its columns exceed the budget.
    /// The row planner rejects a loop whose rows have another source.
    fn single<Extension: KernelExtension>(
        &self,
        condition: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        id: InstructionId,
    ) -> Option<Pair> {
        let product = &self.placement.products[&id];
        if product.scales.is_some() || self.product_tile(id).is_none() {
            return None;
        }

        let (input, sum) = if product.accumulator.is_some() {
            if !matches!(product.contraction, 32 | 64 | 128) || !(32..=256).contains(&product.channels) {
                return None;
            }
            let (_, sum) = self.placement.loop_sum(condition, body)?;
            (None, Some(sum))
        } else {
            if !product.contraction.is_multiple_of(32)
                || !matches!(product.channels, 32 | 64 | 128)
                || !body.instructions().iter().any(|instruction| stores_tile(instruction.operation()))
            {
                return None;
            }
            let left = body.instructions()[id.index()].inputs()[0];
            (Some(invariant_input(condition, body, left)?), None)
        };

        // An update consumes the intermediate tile along its contraction. A projection produces it along its output
        // columns. Only the latter needs an invariant input.
        let (width, contraction, channels) = if input.is_some() {
            (product.channels, product.contraction, 0)
        } else {
            (product.contraction, 0, product.channels)
        };
        let projections = usize::from(input.is_some());
        let data_type = product.data_type;
        let layout = SingleBlockLayout::new(projections, width, contraction, data_type, None, channels, None)?;
        Some(Pair {
            first: input.map(|_| id),
            additional: None,
            update: sum.map(|_| id),
            input,
            sum,
            scales: None,
            data_type,
            width,
            swizzle: None,
            layout,
        })
    }

    /// Lets pointwise operations write their results over the shared array of the product that they consume.
    ///
    /// A pointwise use can replace the product in its own storage once all other readers have finished. Reductions
    /// complete before the next instruction. A deferred expression may read later, so transfer ownership through it
    /// only along a single-use chain that preserves the element index. Each match adds an entry to [`Self::slots`], and
    /// planning then drops the storage of the replaced value.
    ///
    /// # Parameters
    ///
    ///   - `region`: loop body with a single caller.
    ///   - `uses`: number of uses of each atom. This function subtracts the uses by reductions.
    ///   - `depths`: depth of the deferred expression for each atom, where zero selects a materialized array.
    ///   - `accumulators`: sums that already share the storage of a loop carry, which cannot move.
    pub(super) fn reuse_results<Extension: KernelExtension>(
        &mut self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        uses: &mut [usize],
        depths: &[u8],
        accumulators: &HashMap<ValueId, AtomId>,
    ) {
        if self.placement.products.is_empty() {
            return;
        }

        let mut slots = vec![None; uses.len()];
        for (index, instruction) in region.instructions().iter().enumerate() {
            let &[output] = instruction.outputs() else { continue };
            let id = ValueId::new(region.id(), output);
            if let Some(product) = self.placement.products.get(&InstructionId::new(region.id(), index)) {
                if product.accumulator.is_none() {
                    slots[output.index()] = Some(id);
                }
                continue;
            }

            let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = instruction.operation() else {
                continue;
            };

            if matches!(operation, ArrayOperation::Reduce(_)) {
                uses[instruction.inputs()[0].index()] -= 1;
            } else if arrays::is_pointwise(operation) && !accumulators.contains_key(&id) {
                for &input in instruction.inputs() {
                    if uses[input.index()] == 1
                        && let Some(slot) = slots[input.index()]
                        && region.atoms()[input.index()].r#type() == region.atoms()[output.index()].r#type()
                    {
                        slots[output.index()] = Some(slot);
                        if depths[output.index()] == 0 {
                            self.slots.insert(id, slot);
                        }
                        break;
                    }
                }
            }
        }
    }
}

impl Plan {
    /// Returns the first product that needs a specialized schedule but did not get one, with the unmet requirement.
    ///
    /// An unscaled `F8E4M3FN` product must belong to a split-product schedule or update the sum of a product pipeline
    /// with block-scaled projections. A product with 16 output channels must belong to a product pipeline. Planning
    /// turns the result into an error.
    pub(super) fn unsupported_product(&self) -> Option<(InstructionId, &'static str)> {
        let pair = |id| self.entry.pipeline().and_then(|pipeline| pipeline.pair(id));
        self.matrix
            .placement
            .products
            .iter()
            .filter_map(|(&id, product)| {
                if product.scales.is_none()
                    && product.data_type == DataType::F8E4M3FN
                    && !self.is_split_product_body(id.region())
                    && !pair(id).is_some_and(|pair| pair.scale_layout().is_some() && pair.update() == Some(id))
                {
                    Some((
                        id,
                        "ordinary `F8E4M3FN` products require a split-product schedule or a block-scaled projection",
                    ))
                } else if product.channels == 16 && pair(id).is_none() {
                    Some((id, "16 output columns require two paired `BF16` projections and a resident update"))
                } else {
                    None
                }
            })
            .min()
    }

    /// Describes the native instruction, input locations and output width of a managed product for the compiler report.
    ///
    /// The description names the tensor memory columns only for a product pipeline. For ordinary placement it gives the
    /// number of issues and their width, any resident [`ScaledSum`], the number of blocks that share the sum and the
    /// reason why a product pipeline was not selected.
    pub(crate) fn product_description(&self, id: InstructionId) -> String {
        let product = &self.matrix.placement.products[&id];
        let instruction = match (product.scales, product.data_type) {
            (None, DataType::F8E4M3FN) => "tcgen05.mma.kind::f8f6f4",
            (None, _) => "tcgen05",
            (Some(_), DataType::U8) => "tcgen05.mma.kind::mxf4nvf4",
            (Some(_), _) => "tcgen05.mma.kind::mxf8f6f4",
        };

        if let Some(products) = self.entry.dual() {
            if products.is_split_products() {
                let channels = product.channels.min(256);
                let rows = products.product_rows(id) / 2;
                let inputs = if products.tensor_input(id) { "left in tensor memory" } else { "shared inputs" };
                return format!(
                    "{instruction}, split products, {inputs}, {rows} rows per block, \
                     {channels} output channels",
                );
            }

            let left = if products.tensor_input(id) { "tensor" } else { "shared" };
            return format!(
                "tcgen05, cooperative products, left in {} memory, {} output channels",
                left, product.channels,
            );
        }

        if let Some(pair) = self.entry.pipeline().and_then(|pipeline| pipeline.pair(id)) {
            let layout = pair.layout();
            return if pair.first().is_none() {
                format!(
                    "tcgen05, staged rows, {} contracted elements alternating between tensor memory columns {}..{} and \
                     {}..{}, resident sum in columns 0..{}",
                    pair.width(),
                    layout.intermediate(0),
                    layout.intermediate(1),
                    layout.intermediate(1),
                    layout.invariant(),
                    layout.channels(),
                )
            } else if pair.update() == Some(id) {
                let mut description = format!(
                    "{}, paired products, resident sum in tensor memory columns {}..{}",
                    instruction,
                    layout.sum_start(),
                    layout.sum_start() + layout.sum_columns()
                );

                if layout.groups() > 1 {
                    description.push_str(&format!(", {} channel groups", layout.groups()));
                }

                description
            } else {
                let rows = if pair.update().is_some() {
                    "paired products"
                } else if pair.scale_layout().is_some() {
                    "row carries"
                } else {
                    "stored rows"
                };

                let offset = if pair.first() == Some(id) { 0 } else { pair.width() };
                let first = layout.intermediate(0) + offset;
                if layout.slots() == 1 {
                    return format!(
                        "{}, {}, {} channels in tensor memory columns {}..{}, input in shared memory",
                        instruction,
                        rows,
                        pair.width(),
                        first,
                        first + pair.width(),
                    );
                }

                let second = layout.intermediate(1) + offset;
                let (order, columns) = if pair.double_buffers_rows() {
                    ("double buffered by row group in", layout.stride())
                } else if layout.rows() == 256 {
                    ("by row group in", pair.width())
                } else {
                    ("alternating between", pair.width())
                };

                let mut description = format!(
                    "{}, {}, {} channels {} tensor memory columns {}..{} and {}..{}",
                    instruction,
                    rows,
                    pair.width(),
                    order,
                    first,
                    first + columns,
                    second,
                    second + columns,
                );

                if pair.first() == Some(id) && layout.shared_suffix() > 0 {
                    if layout.invariant_columns() == 0 {
                        description.push_str(", input in shared memory");
                    } else {
                        description
                            .push_str(&format!(", last {} input channels in shared memory", layout.shared_suffix()));
                    }
                }

                description
            };
        }

        let left = if product.tensor_input { "tensor" } else { "shared" };
        let channels = product.width;
        let count = product.channels / channels;
        let mut description = format!("{instruction}, left in {left} memory, {count} × {channels} output channels");

        if product.rows != 128 {
            description.push_str(&format!(", {} × {} rows", product.rows.div_ceil(128), product.rows.min(128)));
        }

        if let Some(sum) = self.matrix.placement.scaled_sum().filter(|sum| sum.product == id) {
            description.push_str(", resident sum");
            if sum.factors.is_some() {
                description.push_str(" with row and column factors");
            }
        }

        if let Some((groups, _)) = self.channel_groups
            && product.partition.is_some()
        {
            description.push_str(&format!(" across {groups} blocks"));
        }

        if let Some((product, reason)) = self.product_fallback
            && product == id
        {
            description.push_str(&format!(", unpaired ({reason})"));
        }

        description
    }

    /// Merges the shared memory buffers of products with the same layout and assigns the buffers of [`PackedInput`]s.
    ///
    /// Each managed product waits before returning. Equally shaped buffers can therefore share storage even across
    /// loops. The first instruction stays their physical owner, and [`MatrixPlan::transports`] maps every other product
    /// to it. Only the owner keeps buffers in [`Self::instruction_scratch`].
    ///
    /// The first distinct packed input of a loop body takes the ordinary buffer at index zero. Every further one adds
    /// a buffer just before the right-hand side input. For example, two `MXFP8` products in one loop that share a
    /// transport but have different invariant left-hand side inputs use the following buffers.
    ///
    /// ```text
    ///  0                     1                 2                     3
    /// ┌─────────────────────┬─────────────────┬─────────────────────┬─────────────────────┐
    /// │ first packed input  │ scale transport │ second packed input │ right-hand side     │
    /// │ (left-hand side)    │ (both sides)    │ (left-hand side)    │ input of each issue │
    /// └─────────────────────┴─────────────────┴─────────────────────┴─────────────────────┘
    /// ```
    ///
    /// If any block-scaled product in a loop body packs a varying input into the same transport, every product in that
    /// body goes back to packing its own input at each use.
    pub(super) fn share_transports(&mut self) {
        let products = &mut self.matrix.placement.products;
        let mut owners = HashMap::new();
        let mut users = HashMap::<_, Vec<InstructionId>>::new();
        for (index, (id, buffers)) in self.instruction_scratch.iter().enumerate() {
            let Some(product) = products.get(id) else { continue };
            let width = if self.matrix.tiles.contains_key(id) { 0 } else { product.width };
            // A narrower accumulator can move a compatible input into tensor memory. Share only when
            // both products would still need the same packing buffers after that change.
            let layout =
                (product.data_type, product.rows.min(128), product.contraction, product.can_store_input(), width);
            let owner = *owners.entry(layout).or_insert(index);
            if index != owner {
                self.matrix.transports.insert(*id, self.instruction_scratch[owner].0);
            }
            if product.scales.is_some() {
                users.entry((owner, buffers.len() - 1, id.region())).or_default().push(*id);
            }
        }

        // A varying input would overwrite the packed bytes. Otherwise, only distinct pairs of elements and signs need
        // separate slots. Sibling loops still share every transport, including the extra packed inputs.
        for ((owner, right, _), ids) in users {
            let invariant = ids.iter().all(|id| products[id].scales.unwrap().packed.is_some());
            let mut slots = HashMap::new();
            for id in ids {
                let packed = &mut products.get_mut(&id).unwrap().scales.as_mut().unwrap().packed;
                if !invariant {
                    *packed = None;
                    continue;
                }

                // Insert extra left-hand side inputs just before the right-hand side input, leaving the scales and any
                // signs in place.
                let input = packed.as_mut().unwrap();
                let next = if slots.is_empty() { 0 } else { right + slots.len() - 1 };
                input.slot = *slots.entry((input.values, input.signs)).or_insert(next);
            }

            let buffers = &mut self.instruction_scratch[owner].1;
            while buffers.len() < right + slots.len() {
                buffers.insert(right, buffers[0].clone());
            }
        }

        self.instruction_scratch.retain(|(id, _)| !self.matrix.transports.contains_key(id));
    }

    /// Drops the additional buffers of packed inputs before planning narrows a matrix product.
    ///
    /// This is the first fallback when the shared memory layout does not fit. It gives up packing invariant left-hand
    /// side inputs once per loop. All users of the shared transport must resume packing their left-hand side inputs at
    /// each product, including the one that had the original slot.
    ///
    /// Returns `true` if this freed buffers, so the caller must retry the layout. Returns `false` without any change if
    /// no packed input owns an additional buffer, and the caller then tries [`Self::split_product`].
    pub(super) fn release_packed_inputs(&mut self) -> bool {
        let placement = &mut self.matrix.placement;
        let mut packed = placement.products.values().filter_map(|product| product.scales?.packed);
        if !packed.any(|input| input.slot != 0) {
            return false;
        }

        for (id, buffers) in &mut self.instruction_scratch {
            if placement.products.get(id).is_some_and(|product| product.scales.is_some()) {
                *buffers = placement.transports(*id, false);
            }
        }

        for scales in placement.products.values_mut().filter_map(|product| product.scales.as_mut()) {
            scales.packed = None;
        }

        true
    }

    /// Shrinks the shared memory buffers of the products by computing fewer output channels per issue.
    ///
    /// The first call applies [`Placement::fallback`] if there is one. It moves a left-hand side input from shared
    /// memory into tensor memory by narrowing the accumulator. Every other call halves the largest remaining right-hand
    /// side buffer, along with the issue width of every product that shares it. The last entry in
    /// [`Self::instruction_scratch`] wins ties. A product that reads its original tile has no such buffer to halve.
    ///
    /// A split product needs more issues and waits for each one. Returns `true` if it changed a width, so the caller
    /// must retry the layout. Returns `false` if every remaining product already issues 32 or fewer channels, and the
    /// caller then tries [`Self::partition_sum`].
    pub(super) fn split_product(&mut self) -> bool {
        let placement = &mut self.matrix.placement;
        if let Some(widths) = placement.fallback.take() {
            placement.assign(widths);
            for (id, buffers) in &mut self.instruction_scratch {
                if placement.contains(*id) {
                    *buffers = placement.transports(*id, self.matrix.tiles.contains_key(id));
                }
            }
            return true;
        }

        let products = &mut placement.products;
        let largest = self
            .instruction_scratch
            .iter_mut()
            .filter_map(|(id, buffers)| {
                let product = products.get(id)?;
                (product.width > 32 && !self.matrix.tiles.contains_key(id)).then_some((
                    *id,
                    buffers,
                    product.width * product.contraction,
                ))
            })
            .max_by_key(|(_, _, count)| *count);

        let Some((id, buffers, _)) = largest else { return false };

        let product = products.get_mut(&id).unwrap();
        product.width /= 2;

        for (&other, &owner) in &self.matrix.transports {
            if owner == id {
                products.get_mut(&other).unwrap().width /= 2;
            }
        }

        *buffers = placement.transports(id, false);
        true
    }

    /// Narrows the free axis of each product that supplies a partitioned update. A transposed update divides
    /// rows instead of columns and can use the same packing buffers as another product after the split.
    pub(super) fn partition_products<Extension: GpuExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        axes: &HashMap<ValueId, usize>,
        width: usize,
    ) -> Option<()> {
        let placement = &mut self.matrix.placement;
        if width < 32
            || !width.is_power_of_two()
            || !self.matrix.tiles.is_empty()
            || !self.matrix.transfers.is_empty()
            || !self.matrix.prefetches.is_empty()
            || !self.matrix.stores.is_empty()
            || self.product_rings.values().any(Result::is_ok)
            || self.instruction_scratch.iter().any(|(id, _)| !placement.contains(*id))
        {
            return None;
        }

        // A resident left input is stored before the loop using all 128 rows. Only a packed input can
        // select a smaller interval of rows at the issue.
        let body = kernel.definition().body();
        let mut narrowed = Vec::new();
        for (&id, product) in &placement.products {
            if !matches!(product.data_type, DataType::BF16 | DataType::F16) {
                return None;
            }
            let value = body.instruction(id).unwrap().outputs()[0];
            if let Some(&axis) = axes.get(&ValueId::new(id.region(), value)) {
                if axis == 0 && (!matches!(width, 64 | 128) || product.tensor_input) {
                    return None;
                }
                narrowed.push((id, axis));
            }
        }

        for (id, axis) in narrowed {
            let product = placement.products.get_mut(&id).unwrap();
            product.partition = Some(axis);
            if axis == 0 {
                product.rows = width;
            }
        }

        // The smaller output tiles can leave room for wider issues. Retry the ordinary width fallback with
        // the new shapes so it can keep the widest issues that fit in both allocations.
        for product in placement.products.values_mut() {
            product.width = product.channels.min(width).min(placement.columns[0]);
        }

        self.matrix.transports.clear();
        self.instruction_scratch = placement.products.keys().map(|&id| (id, placement.transports(id, false))).collect();
        self.instruction_scratch.sort_by_key(|(id, _)| *id);
        self.share_transports();
        Some(())
    }

    /// Divides the output columns of a sum among twice as many blocks.
    ///
    /// A full sum can exceed the block's shared memory budget even after narrowing its input buffers. In that case,
    /// this function traces the first output back through exclusive product sums to a zero initializer. Independent
    /// blocks can recompute the read-only work and accumulate disjoint output columns, preserving the order of each
    /// sum. A second output can save the same columns of the sum before normalization. The cost is that every block
    /// repeats the read-only work. For example, a sum of 512 columns becomes two groups of 256 columns and the next
    /// call turns them into four groups of 128.
    ///
    /// ```text
    ///  first block                second block
    /// ┌──────────────────────────┬──────────────────────────┐
    /// │ columns 0..256           │ columns 256..512         │   `channel_groups` = (2, 256)
    /// └──────────────────────────┴──────────────────────────┘
    /// ```
    ///
    /// On success, the function narrows the sum, its products and its single-use tiles to the new group width, updates
    /// [`Self::channel_groups`] and doubles [`Self::parallel_count`]. The caller must then retry the layout. Returns
    /// `None` without any change if a group would have fewer than 32 columns, the launch would exceed the native range
    /// or another operation could observe a partial sum.
    pub(super) fn partition_sum<Extension: KernelExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
    ) -> Option<()> {
        let placement = &self.matrix.placement;
        if self.channel_groups.is_some_and(|(_, width)| width == 32)
            || !placement.products.values().any(|product| product.accumulator.is_some())
        {
            return None;
        }

        let entry = kernel.definition().body().entry_region_ref();
        let call = kernel.definition().operation();
        let first = entry.instructions().iter().position(|instruction| {
            matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)))
        })?;
        let (instructions, stores) = entry.instructions().split_at(first);
        let store = &stores[0];

        // Only the first group writes independent statistics. Restrict the suffix to reshapes and stores to other
        // write-only parameters. Overlapping sequential windows must never give the same column to different blocks.
        for (position, instruction) in stores.iter().enumerate() {
            match instruction.operation() {
                KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(write)) => {
                    let reference = instruction.inputs()[0];
                    let index = entry.input_ids().iter().position(|&input| input == reference)?;
                    let output = &call.parameters()[index];
                    if !write.transforms().is_empty()
                        || output.access() != KernelParameterAccess::WriteOnly
                        || position == 0 && output.mapping().tiling_counts(call.grid()).is_none()
                        || position != 0 && reference == store.inputs()[0]
                    {
                        return None;
                    }
                }
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reshape(_))) => {}
                _ => return None,
            }
        }

        let uses = atom_use_counts(entry);

        // The output may normalize each row and convert its element type. A separate tiled output can save the final
        // sum itself. Its store uses the same column interval as the normalized output.
        let mut value = store.inputs()[1];
        let mut narrowed = Vec::new();
        let mut channels = None;
        let mut tiles = Vec::new();
        let mut products = Vec::new();
        for instruction in instructions.iter().rev() {
            let position = instruction.outputs().iter().position(|&output| output == value);
            if position.is_some() && uses[value.index()] != 1 {
                if channels.is_some()
                    || uses[value.index()] != 2
                    || !matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
                {
                    return None;
                }

                let saved = stores[1..].iter().find(|store| {
                    matches!(store.operation(), KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)))
                        && store.inputs()[1] == value
                })?;

                let reference = saved.inputs()[0];
                let index = entry.input_ids().iter().position(|&input| input == reference)?;
                if uses[reference.index()] != 1
                    || call.parameters()[index].mapping().tiling_counts(call.grid()).is_none()
                {
                    return None;
                }
            }

            match (instruction.operation(), position) {
                (
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ConvertElementType(_))),
                    Some(_),
                ) if channels.is_none() && narrowed.is_empty() => {
                    narrowed.push(value);
                    value = instruction.inputs()[0];
                }
                (KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Div(_))), Some(_))
                    if channels.is_none() && row_factors(entry, instruction.inputs()[1], 128) =>
                {
                    narrowed.push(value);
                    value = instruction.inputs()[0];
                }
                (KernelOperation::Portable(ArrayIrOperation::While(_)), position) => {
                    let condition = entry.with_id(instruction.regions()[0]).ok()?;
                    let body = entry.with_id(instruction.regions()[1]).ok()?;
                    if !condition
                        .instructions()
                        .iter()
                        .chain(body.instructions())
                        .all(|instruction| read_only(instruction.operation()))
                    {
                        return None;
                    }

                    // An earlier loop can compute independent row statistics. Only the product sums in the chain below
                    // may use the channel group's offset and width.
                    let Some(position) = position else {
                        if narrowed.last() != Some(&value)
                            || (0..body.instructions().len())
                                .any(|index| placement.accumulator(InstructionId::new(body.id(), index)).is_some())
                        {
                            return None;
                        }
                        continue;
                    };

                    let (id, sum) = placement.loop_sum(condition, body)?;
                    if sum.position != position {
                        return None;
                    }

                    let product = &placement.products[&id];
                    channels = Some(product.channels);
                    products.push(id);

                    if let Some(layout) = self.matrix.tiles.get(&id) {
                        if !layout.contiguous_columns() {
                            return None;
                        }
                        tiles.push((layout.source(), product.contraction));
                    } else {
                        let right = body.instructions()[id.index()].inputs()[1];
                        let uses = body.instructions().iter().flat_map(Instruction::inputs).chain(body.output_ids());
                        if uses.filter(|&&input| input == right).count() == 1
                            && body.instructions().iter().any(|op| {
                                matches!(op.operation(), KernelOperation::TileLoad(_)) && op.outputs() == [right]
                            })
                        {
                            tiles.push((ValueId::new(body.id(), right), 1));
                        }
                    }

                    value = instruction.inputs()[position];
                }
                (KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Zero(_))), Some(_)) => {
                    narrowed.push(value);
                }
                (operation, None) if read_only(operation) => {}
                _ => return None,
            }
        }

        if narrowed.last() != Some(&value) {
            return None;
        }

        // Try the largest groups first. All products in the chain already fit the smallest native width.
        let channels = channels?;
        let width = self.channel_groups.map_or(channels, |(_, width)| width) / 2;
        if width < 32 || self.parallel_count > i32::MAX as usize / 2 {
            return None;
        }

        // Scalar views at the store inherit the narrowed shape from the sum.
        for atom in narrowed {
            let owner = ValueId::new(entry.id(), atom);
            if let Ok(index) = self.storage.binary_search_by_key(&owner, |(id, _)| *id) {
                let (_, array) = &mut self.storage[index];
                *array = ArrayType::new_static(array.data_type(), [128, width]);
            }
        }

        // A single-use right-hand side tile needs only the columns consumed by this block. In a packed tile all cells
        // for those columns form one contiguous interval of a single physical row.
        for id in products {
            let product = self.matrix.placement.products.get_mut(&id).unwrap();
            product.partition = Some(1);
            product.width = product.width.min(width);
        }

        for (tile, stride) in tiles {
            let index = self.storage.binary_search_by_key(&tile, |(id, _)| *id).unwrap();
            let array = &mut self.storage[index].1;
            if let Some(pipeline) = self.pipelines.get_mut(&tile.region())
                && let Some(bytes) = pipeline.partition(tile, width, stride)
            {
                *array = ArrayType::new_static(DataType::U8, [bytes]);
            } else {
                let rows = array.static_shape().unwrap().dimensions()[0];
                *array = ArrayType::new_static(array.data_type(), [rows, width * stride]);
            }
        }

        self.parallel_count *= 2;
        self.channel_groups = Some((channels / width, width));

        Some(())
    }
}

/// Destination of one logical matrix product, shared across its channel intervals.
///
/// The instruction dispatch in `mod.rs` selects it for each managed product and passes it to [`Lowering::product`].
pub(super) enum ProductOutput<'a, 'c, 't> {
    /// A materialized array or global window and the arithmetic to apply as the computation warps load each row.
    Array(Reference<'c, 't>, Vec<RowOperation<&'a Reference<'c, 't>>>),

    /// The [`ScaledSum`], updated directly or after applying one `F32` factor per row and one per column.
    Sum(Option<[&'a Buffer<'c, 't>; 2]>),
}

/// Native allocations that emission holds across the grid iterations of a block for the products in a [`Placement`].
///
/// [`Lowering::allocate_products`] fills it and [`Lowering::release_products`] empties it.
#[derive(Default)]
pub(super) struct Products<'c, 't> {
    /// Allocations in the order of [`Placement::columns`]. Each one is `None` if its width is zero.
    slots: [Option<Tmem<'c, 't>>; 4],

    /// Views of the third allocation that hold invariant scales of left-hand side inputs, keyed by their non-zero first
    /// column.
    scales: HashMap<usize, Tmem<'c, 't>>,

    /// Number of products and scale copies emitted so far, which gives each one a distinct completion token.
    issued: usize,
}

impl Products<'_, '_> {
    /// Returns whether the block currently holds any allocation.
    pub(super) fn is_allocated(&self) -> bool {
        self.slots.iter().any(Option::is_some)
    }
}

impl<'c, 't> Lowering<'c, 't> {
    /// Advances a tile's second axis to the interval owned by this channel group.
    ///
    /// The sum must be partitioned across blocks. The function adds `stride` elements of `starts[1]` for each column
    /// that precedes the group.
    pub(super) fn shift_channels(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        starts: &mut [KernelValue<'c, 't>],
        stride: usize,
    ) -> Result<(), Error> {
        let mut first = self.first_channel.unwrap();
        if stride != 1 {
            let stride = self.index(block, stride)?;
            first = append(block, arith::muli(first, stride, self.location)?)?;
        }
        starts[1] = append(block, arith::addi(starts[1], first, self.location)?)?;
        Ok(())
    }

    /// Allocates the shared columns of a [`Placement`] before the first grid iteration of the block.
    ///
    /// The widest allocation comes first because native widths cannot increase within a block. For the same reason the
    /// caller must hold the columns until the block has finished its last program. Each allocation ends with a block
    /// barrier that publishes its address. The function also records the allocation events, which it attributes to the
    /// first managed product. A launch with a product pipeline or two cooperating blocks must not call it.
    pub(super) fn allocate_products(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        placement: &Placement,
    ) -> Result<(), Error> {
        self.current_instruction = placement.products.keys().min().copied();
        // Each disjoint interval needs its own initialization and pending-reader checks in replay.
        for &column in &placement.scale_offsets {
            let event = SynchronizationEvent::AllocateTensorMemory { value: scale_slot(column) };
            for thread in 0..32 {
                self.record_synchronization(None, thread, event.clone())?;
            }
        }

        let mut order = [0, 1, 2, 3];
        order.sort_by_key(|&index| Reverse(placement.columns[index]));
        for index in order {
            let width = placement.columns[index];
            if width > 0 {
                let owner = slot(index);
                let address = self.storage[&owner].memref();
                self.products.slots[index] = Some(self.tmem_allocate(block, owner, width, address)?);
            }
        }

        self.current_instruction = None;

        Ok(())
    }

    /// Allocates the tensor memory that all programs of the block share. Refer to [`MatrixPlan::launch_allocations`].
    ///
    /// The caller must hold the allocations until the block has finished its last program. The barrier between two
    /// programs joins the last readers of one program before the next one overwrites the columns.
    pub(super) fn allocate_launch_tmem<Extension: GpuExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        entry: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    ) -> Result<(), Error> {
        for &(id, owner) in &plan.matrix.launch_allocations {
            let operation = tmem_operation(&entry.instructions()[id.index()]).unwrap();
            self.current_instruction = Some(id);
            let columns = plan.matrix.columns[&owner];
            let address_slot = self.storage[&owner].memref();
            let allocation = if plan.deferred_store.is_some() || plan.stream.is_some() {
                // Keep the entire allocation for release. Each iteration uses only one of its two halves.
                self.tmem_allocate(block, owner, 2 * columns, address_slot)?
            } else {
                self.tmem_allocate_explicit(block, operation, owner, columns, address_slot, None)?
            };
            self.launch_tmem.insert(owner, allocation);
        }
        self.current_instruction = None;
        Ok(())
    }

    /// Releases the allocations of [`Self::allocate_launch_tmem`] after the last program of the block.
    pub(super) fn release_launch_tmem(&mut self, block: &mut DetachedBlock<'c, 't>, plan: &Plan) -> Result<(), Error> {
        for (id, owner) in &plan.matrix.launch_allocations {
            self.current_instruction = Some(*id);
            let allocation = self.launch_tmem.remove(owner).unwrap();
            self.tmem_release(block, &allocation)?;
        }
        self.current_instruction = None;
        Ok(())
    }

    /// Returns a reference to a matrix input without materializing it again.
    ///
    /// Retains the caller's window for invariant matrices and swaps the axes of an unmaterialized transpose. Any other
    /// array becomes a reference to its own storage.
    pub(super) fn matrix_reference(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        input: &Lowered<'c, 't>,
    ) -> Result<Reference<'c, 't>, Error> {
        if let Lowered::Reference(window) = input {
            return Ok(window.clone());
        }

        let array = input.array();
        if let Storage::View(view) = &array.storage
            && let ScalarView::Array { operation: ArrayOperation::Transpose(transpose), inputs } = view.as_ref()
            && transpose.permutation().normalize(2).unwrap() == [1, 0]
        {
            let mut window = self.reference(block, inputs[0].clone())?;
            window.shape.swap(0, 1);
            window.strides.swap(0, 1);
            window.valid_extents.swap(0, 1);
            return Ok(window);
        }
        self.reference(block, array.clone())
    }

    /// Moves the resident values of a loop into tensor memory before its first iteration.
    ///
    /// The function copies the invariant scales, packs the invariant block-scaled inputs in shared memory and stores
    /// the resident sum and input. The invariant input and the sum can belong to different products. A block barrier at
    /// the end publishes the stores.
    ///
    /// Returns the columns of the resident sum and the ordinary array of its carry, or `None` if the loop has no
    /// resident sum. The caller must load the sum back into that array after the loop. The function seeds the sum even
    /// for a zero-trip loop, so that load is always valid.
    ///
    /// # Parameters
    ///
    ///   - `matrix`: placement and shared buffers of the managed products.
    ///   - `body`: loop body whose products are about to run.
    ///   - `carries`: lowered loop inputs in positional order.
    pub(super) fn begin_product_loop<Extension: KernelExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        matrix: &MatrixPlan,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        carries: &[Lowered<'c, 't>],
    ) -> Result<Option<(Tmem<'c, 't>, Reference<'c, 't>)>, Error> {
        let placement = &matrix.placement;
        if placement.products.is_empty() {
            return Ok(None);
        }

        let mut result = None;
        let mut stored_input = false;
        let mut packed = HashSet::new();
        for index in 0..body.instructions().len() {
            let id = InstructionId::new(body.id(), index);
            let Some(product) = placement.products.get(&id) else { continue };
            if let Some(scales) = product.scales {
                let transport = matrix.transports.get(&id).copied().unwrap_or(id);
                for (side, position) in scales.invariant.into_iter().enumerate() {
                    if let Some(position) = position {
                        let source = self.matrix_reference(block, &carries[position])?;
                        let column = if side == 0 { scales.first_column } else { 0 };
                        self.copy_product_scales(block, &source, side, column, transport)?;
                    }
                }

                if let Some(input) = scales.packed
                    && packed.insert((transport, input.slot))
                {
                    // A second product can replace the tensor memory scales. Fold any signs into the bytes now and
                    // finish reading them before another copy reuses their shared slot.
                    let signs = if let Some(position) = input.signs {
                        if scales.invariant[0].is_none() {
                            let source = self.matrix_reference(block, &carries[position])?;
                            self.copy_product_scales(block, &source, 0, 0, transport)?;
                        }
                        self.left_scales(scales.first_column).scale_signs().cloned()
                    } else {
                        None
                    };
                    let left = self.matrix_reference(block, &carries[input.values])?;
                    let buffer = self.instruction_scratch[&transport][input.slot];
                    self.tmem_pack(block, &left, buffer, 0, 32, signs.as_ref())?;
                    self.barrier(block)?;
                }
            }

            if let Some((position, start)) = product.resident_sum {
                let output = self.reference(block, carries[position].array().clone())?;
                let allocation = self.products.slots[0].as_ref().unwrap();
                let sum = self.tmem_slice(block, allocation, start, output.shape[1])?;
                self.tmem_store(block, &output, &sum)?;
                result = Some((sum, output));
            }

            if !stored_input && let Some((position, start)) = product.resident_input {
                let left = self.matrix_reference(block, &carries[position])?;
                let allocation = self.products.slots[1].as_ref().unwrap();
                let input = self.tmem_slice(block, allocation, start, product.contraction / 2)?;
                self.tmem_store(block, &left, &input)?;
                stored_input = true;
            }
        }

        if result.is_some() || stored_input {
            self.barrier(block)?;
        }

        Ok(result)
    }

    /// Emits the current instruction if a [`ScaledSum`] replaces it, and returns whether it did.
    ///
    /// [`Lowering::product`] performs the entire update, including the factors. Only the seed and the final store need
    /// separate code. The seed writes the initial value to every column, and the store streams the sum to its output.
    /// The multiplications and the addition after the product emit nothing, and the output of the addition stays bound
    /// to the resident sum.
    ///
    /// If the result is `false`, the caller must lower the instruction as usual. This includes the product itself.
    pub(super) fn scaled_sum_instruction<Extension: KernelExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &ScaledSum,
        instruction: &Instruction<KernelOperation<Extension>>,
        values: &mut [Option<Lowered<'c, 't>>],
    ) -> Result<bool, Error> {
        let id = self.current_instruction.unwrap();
        if id == plan.seed {
            let sum = self.products.slots[1].clone().unwrap();
            self.tmem_initialize_sum(block, &sum, &plan.initial, values)?;
            values[instruction.outputs()[0].index()] = Some(Lowered::Tmem(sum));
        } else if id.region() == plan.product.region()
            && (plan.product.index() + 1..=plan.addition()).contains(&id.index())
        {
            if id.index() == plan.addition() {
                values[instruction.outputs()[0].index()] = values[instruction.inputs()[0].index()].clone();
            }
        } else if id.region() == plan.seed.region() && plan.outputs.instructions().any(|index| index == id.index()) {
            if instruction.outputs().is_empty() {
                let sum = self.products.slots[1].clone().unwrap();
                self.tmem_store_sum(block, &sum, &plan.outputs, values)?;
            }
        } else {
            return Ok(false);
        }

        Ok(true)
    }

    /// Emits the current managed product and returns its result.
    ///
    /// The function issues one channel interval of [`Product::width`] columns at a time and writes each interval using
    /// the original full row strides. It copies the left-hand side input and its scales once per product unless the
    /// loop already holds them.
    ///
    /// The diagram shows one interval in a block of 192 threads. The first block barrier publishes the inputs. The
    /// second publishes the completed product and any independent work of the computation warps. The dotted path runs
    /// only in the first interval and only when [`Placement::can_overlap`] allows it.
    ///
    /// ```text
    ///     Computation Warps                 Tensor Issuer                    Tensor Cores
    /// ┌───────────────────────┐
    /// │    prepare interval   │
    /// └───────────┬───────────┘
    ///             │
    /// ────────────┼──────── block barrier ────────┬────────────
    ///             ┆                               ▼
    ///             ┆                   ┌───────────────────────┐       ┌───────────────────────┐
    ///             ┆                   │    issue and commit   ├──────▶│    compute interval   │
    ///             ▼                   └───────────┬───────────┘       └───────────┬───────────┘
    /// ┌───────────────────────┐                   ▼                               │
    /// │     `independent`     │       ┌───────────────────────┐                   │
    /// └───────────┬───────────┘       │   wait on `slot(4)`   │◀──────────────────┘
    ///             ┆                   └───────────┬───────────┘
    /// ────────────┼──────── block barrier ────────┴────────────
    ///             ▼
    /// ┌───────────────────────┐
    /// │     read interval     │
    /// └───────────────────────┘
    /// ```
    ///
    /// To prepare an interval, the computation warps store the previous sum if it lives in an ordinary array, copy any
    /// missing right-hand side scales with a separate wait and pack the right-hand side input unless the product can
    /// read the tile directly. After the second barrier they read the interval into the output array or update the sum
    /// with row and column factors.
    ///
    /// A product with `resident_sum` or a [`ScaledSum`] without factors accumulates in place and skips the first store
    /// and the final load. When two blocks cooperate, each gathers its partner's rows into the shared result.
    ///
    /// # Parameters
    ///
    ///   - `matrix`: Placement, tiles and shared buffers of the managed products.
    ///   - `[left, right]`: Left-hand side input and right-hand side input.
    ///   - `scales`: Scales of both inputs in the same order, if the product is block-scaled.
    ///   - `output`: Destination of the complete result.
    ///   - `independent`: Array operation accepted by [`Placement::can_overlap`], which runs between the first commit
    ///     and its wait. That wait also publishes its output.
    pub(super) fn product(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        matrix: &MatrixPlan,
        [mut left, mut right]: [Reference<'c, 't>; 2],
        scales: Option<[Reference<'c, 't>; 2]>,
        output: ProductOutput<'_, 'c, 't>,
        mut independent: Option<IndependentArray<'_, 'c, 't>>,
    ) -> Result<Lowered<'c, 't>, Error> {
        let product = &matrix.placement.products[&self.current_instruction.unwrap()];

        // The packing loops already honor strides. Present each input in matrix order so they read the
        // contracting axis without allocating a transposed copy.
        for (input, transpose) in [(&mut left, product.axes[0] == 0), (&mut right, product.axes[1] == 1)] {
            if transpose {
                input.shape.swap(0, 1);
                input.strides.swap(0, 1);
                input.valid_extents.swap(0, 1);
            }
        }

        // A transpose after the product turns the channel interval into rows of the left input.
        if let Some(first) = self.first_channel
            && product.partition == Some(0)
        {
            let stride = self.index(block, left.strides[0])?;
            let shift = append(block, arith::muli(first, stride, self.location)?)?;
            left.offset = append(block, arith::addi(left.offset, shift, self.location)?)?;
            left.shape[0] = product.rows;
        }

        if product.rows <= 128 {
            return self.product_rows(block, matrix, [left, right], scales, output, independent);
        }

        // Each group reuses the same tensor memory and completion barrier after the preceding load.
        let ProductOutput::Array(array, operations) = output else { unreachable!() };
        debug_assert!(operations.is_empty() && scales.is_none());
        for row in (0..product.rows).step_by(128) {
            // Keep the full static slices for synchronization. Both issues read the same snapshot and
            // together write all rows of the destination.
            let mut rows = left.clone();
            let mut result = array.clone();
            for window in [&mut rows, &mut result] {
                let shift = self.index(block, row * window.strides[0])?;
                window.offset = append(block, arith::addi(window.offset, shift, self.location)?)?;
                window.shape[0] = 128;
            }
            let destination = ProductOutput::Array(result, Vec::new());
            self.product_rows(block, matrix, [rows, right.clone()], None, destination, independent.take())?;
        }
        Ok(Lowered::Array(array.buffer))
    }

    /// Computes one group of rows, splitting the output columns across issues when necessary.
    fn product_rows(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        matrix: &MatrixPlan,
        [left, right]: [Reference<'c, 't>; 2],
        scales: Option<[Reference<'c, 't>; 2]>,
        output: ProductOutput<'_, 'c, 't>,
        mut independent: Option<IndependentArray<'_, 'c, 't>>,
    ) -> Result<Lowered<'c, 't>, Error> {
        let id = self.current_instruction.unwrap();
        let product = &matrix.placement.products[&id];
        let tile = matrix.tiles.get(&id).copied();
        let transport = matrix.transports.get(&id).copied().unwrap_or(id);
        if let Some([left, _]) = &scales
            && product.scales.unwrap().invariant[0].is_none()
        {
            self.copy_product_scales(block, left, 0, 0, transport)?;
        }

        // The issue barrier publishes both tensor memory stores and the packed right-hand side input together.
        let left = if product.tensor_input {
            let allocation = self.products.slots[1].as_ref().unwrap();
            let start = product.resident_input.map_or(0, |(_, start)| start);
            let input = self.tmem_slice(block, allocation, start, product.contraction / 2)?;
            if product.resident_input.is_none() {
                self.tmem_store(block, &left, &input)?;
            }
            Lowered::Tmem(input)
        } else {
            Lowered::Reference(left)
        };

        let (channels, direct) = match &output {
            ProductOutput::Array(array, _) => (array.shape[1], false),
            ProductOutput::Sum(factors) => (product.channels, factors.is_none()),
        };

        let mut right = right;
        if let Some(first) = self.first_channel
            && product.partition == Some(1)
            && tile.is_none()
            && right.shape[1] != channels
        {
            let stride = self.index(block, right.strides[1])?;
            let shift = append(block, arith::muli(first, stride, self.location)?)?;
            right.offset = append(block, arith::addi(right.offset, shift, self.location)?)?;
        }

        let mut packed_left = product.scales.and_then(|scales| scales.packed.map(|input| input.slot));
        for start in (0..channels).step_by(product.width) {
            let mut right = right.clone();
            let offset = self.index(block, start)?;
            if tile.is_none() {
                let axis = usize::from(product.data_type != DataType::U8);
                let shift =
                    if right.strides[axis] == 1 { offset } else { self.index(block, start * right.strides[axis])? };
                right.offset = append(block, arith::addi(right.offset, shift, self.location)?)?;
                right.shape[axis] = product.width;
            }
            let interval = if let ProductOutput::Array(array, operations) = &output {
                let mut array = array.clone();
                array.offset = append(block, arith::addi(array.offset, offset, self.location)?)?;
                array.shape[1] = product.width;
                Some((array, operations))
            } else {
                None
            };

            let allocation = self.products.slots[usize::from(direct)].as_ref().unwrap();
            let column = if direct { start } else { product.resident_sum.map_or(0, |(_, first)| first + start) };
            let destination = self.tmem_slice(block, allocation, column, product.width)?;
            let destination = if product.rows == 64 { destination.with_half_rows() } else { destination };
            if product.accumulator.is_some() && product.resident_sum.is_none() {
                self.tmem_store(block, &interval.as_ref().unwrap().0, &destination)?;
            }

            let scale_inputs = if let Some([_, source]) = &scales {
                if product.scales.unwrap().invariant[1].is_none() {
                    let mut source = source.clone();
                    if product.width != product.channels {
                        let shift = self.index(block, start * source.strides[0])?;
                        source.offset = append(block, arith::addi(source.offset, shift, self.location)?)?;
                        source.shape[0] = product.width;
                        if let Some(ArrayReferenceTransform::Slice { axes }) = &mut source.static_transform {
                            let row = &mut axes[0];
                            *row = ArraySliceAxis::new(row.start() + start * row.stride(), product.width, row.stride());
                        }
                    }
                    self.copy_product_scales(block, &source, 1, 0, transport)?;
                }
                let left = self.left_scales(product.scales.unwrap().first_column);
                Some([left.clone(), self.products.slots[3].clone().unwrap()])
            } else {
                None
            };

            let token = self.tmem_mma(
                block,
                &left,
                &right,
                &destination,
                slot(5 + self.products.issued),
                self.storage[&slot(4)].memref(),
                Transport::new(transport)
                    .with_packed_left(packed_left)
                    .with_tile(tile.map(|layout| layout.with_column_offset(start))),
                (direct || product.accumulator.is_some()).into(),
                scale_inputs
                    .as_ref()
                    .zip(scales.as_ref())
                    .map(|(inputs, [_, source])| (inputs, [product.width, source.shape[1]])),
                None,
                false,
            )?;

            // Every channel interval reads the same left-hand side input. The first issue packed it into slot zero
            // unless the loop already provided a private copy.
            if !product.tensor_input {
                packed_left.get_or_insert(0);
            }

            self.products.issued += 1;
            self.tmem_commit(block, &token, Participants::TensorIssuer)?;

            // The first wait also publishes the independent result, including when channels require several issues.
            if let Some(array) = independent.take() {
                self.array(block, array.operation, &array.inputs, &array.output)?;
            }

            self.tmem_wait(block, &token, false)?;
            if let ProductOutput::Sum(Some([row, column])) = output {
                let sum = self.products.slots[1].clone().unwrap();
                self.tmem_update_sum(block, &destination, &sum, start, row, column)?;
            } else if product.resident_sum.is_none()
                && let Some((array, operations)) = interval
            {
                self.tmem_load(block, &destination, (&array, None), operations, None, None)?;

                // Only the last interval publishes the complete rows in the exchange below.
                if start + product.width < channels && self.gathers_rows(&array.buffer) {
                    self.barrier(block)?;
                }
            }
        }

        match output {
            ProductOutput::Array(array, _) => {
                if product.resident_sum.is_none() {
                    self.cluster_gather_rows(block, &array.buffer)?;
                }
                Ok(Lowered::Array(array.buffer))
            }
            ProductOutput::Sum(_) => Ok(Lowered::Tmem(self.products.slots[1].clone().unwrap())),
        }
    }

    /// Returns the scales of a left-hand side input whose interval starts at `column`. The scales must already have
    /// been copied to that interval.
    fn left_scales(&self, column: usize) -> &Tmem<'c, 't> {
        if column == 0 { self.products.slots[2].as_ref().unwrap() } else { &self.products.scales[&column] }
    }

    /// Copies one scale array to tensor memory and waits for the copy.
    ///
    /// The wait publishes the scales before the next copy reuses their shared transport or a product reads them. The
    /// copy uses the same completion barrier as the products. `NVFP4` signs stay in shared memory, and the function
    /// attaches them to the scales so that packing can fold them into the elements.
    ///
    /// # Parameters
    ///
    ///   - `source`: scales with one row per output row or column.
    ///   - `side`: zero for the left-hand side input and one for the right-hand side input.
    ///   - `column`: first destination column. Only the left-hand side can use a non-zero column.
    ///   - `transport`: instruction that owns the shared buffers.
    fn copy_product_scales(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        side: usize,
        column: usize,
        transport: InstructionId,
    ) -> Result<(), Error> {
        let owner = if column == 0 { slot(2 + side) } else { scale_slot(column) };
        let allocation = self.products.slots[2 + side].as_ref().unwrap();
        let destination = if column == 0 {
            allocation.clone()
        } else {
            let width = tmem::scale_width(source.shape[0], source.shape[1]);
            self.tmem_slice(block, allocation, column, width)?
        };

        let data_type = source.buffer.r#type.data_type();
        let array = ArrayType::new_static(data_type, source.shape.clone());
        for plan in &mut self.synchronization {
            plan.describe_scale(owner, array.clone());
        }
        let scratch = &self.instruction_scratch[&transport];
        let signs = (data_type == DataType::F8E4M3FN).then(|| Buffer {
            owner,
            storage: Storage::Shared(scratch[2 + side]),
            r#type: array.with_data_type(DataType::U8),
        });
        let destination = destination.with_scale_signs(owner, signs);

        let token = self.tmem_scale_copy(
            block,
            source,
            &destination,
            slot(5 + self.products.issued),
            self.storage[&slot(4)].memref(),
            scratch[1],
            if side == 0 && self.pair_rank.is_some() { ScaleCopy::Partitioned } else { ScaleCopy::Replicated },
        )?;

        self.products.issued += 1;

        self.tmem_commit(block, &token, Participants::TensorIssuer)?;
        self.tmem_wait(block, &token, false)?;

        if column == 0 {
            self.products.slots[2 + side] = Some(destination);
        } else {
            self.products.scales.insert(column, destination);
        }

        Ok(())
    }

    /// Releases the shared columns of a [`Placement`] after the last grid iteration of the block.
    ///
    /// Every output must already have been copied out of tensor memory. Each release starts with a block barrier, so
    /// all threads have finished their loads. The function records the release events, which it attributes to the last
    /// managed product. It does nothing if [`Lowering::allocate_products`] had nothing to allocate.
    pub(super) fn release_products(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        placement: &Placement,
    ) -> Result<(), Error> {
        self.current_instruction = placement.products.keys().max().copied();

        for index in (0..self.products.slots.len()).rev() {
            if let Some(value) = self.products.slots[index].take() {
                self.tmem_release(block, &value)?;
            }
        }

        for &column in &placement.scale_offsets {
            let event = SynchronizationEvent::ReleaseTensorMemory { value: scale_slot(column) };
            for thread in 0..32 {
                self.record_synchronization(None, thread, event.clone())?;
            }
        }

        self.current_instruction = None;

        Ok(())
    }
}

/// Returns the identity of a physical slot that has no result in the source program.
///
/// The identities use a reserved region that no kernel region can have. The table lists their use for ordinary
/// placement. Product pipelines and cooperating blocks also keep their allocation address in slot 0 but assign the
/// other indices themselves.
///
///   | Index     | Identity                                                                     |
///   | --------- | ---------------------------------------------------------------------------- |
///   | 0 to 3    | Allocations in the order of [`Placement::columns`] and their address slots   |
///   | 4         | Shared completion barrier                                                    |
///   | 5 onwards | Completion token of each product or scale copy                               |
///   | High end  | Scale intervals from [`scale_slot`]                                          |
pub(super) fn slot(index: usize) -> ValueId {
    ValueId::new(RegionId::new(usize::MAX), AtomId::new(index))
}

/// Returns the identity of the scale interval that starts at a non-zero `column`. Scale intervals use the high end of
/// the reserved region, opposite the completion tokens.
fn scale_slot(column: usize) -> ValueId {
    slot(usize::MAX - column)
}

/// Returns the position in the loop inputs of a value that the loop never changes and that its condition does not read.
/// Returns `None` for any other atom of the loop body.
fn invariant_input<Extension: KernelExtension>(
    condition: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    left: AtomId,
) -> Option<usize> {
    let input = body.input_ids().iter().position(|&atom| atom == left)?;
    let read = condition
        .instructions()
        .iter()
        .any(|instruction| instruction.inputs().contains(&condition.input_ids()[input]));
    (body.output_ids()[input] == left && !read).then_some(input)
}

/// Returns whether the operation is a non-atomic tile store. Only a product pipeline admits such a store in the loop,
/// since its rows always cover the complete tile.
fn stores_tile<Extension: KernelExtension>(operation: &KernelOperation<Extension>) -> bool {
    matches!(operation, KernelOperation::TileStore(store) if !store.is_atomic())
}

/// Returns whether an array has one factor for each output row. Such a column vector of shape `[rows, 1]`
/// broadcasts over any non-empty subset of the output channels.
fn row_factors<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    atom: AtomId,
    rows: usize,
) -> bool {
    region.atoms()[atom.index()]
        .r#type()
        .as_array_type()
        .unwrap()
        .static_shape()
        .is_some_and(|shape| shape.dimensions() == [rows, 1])
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::{Context as CoreContext, Nvfp4GlobalScaling, Nvfp4ScaleSelection, ReferenceRead, ReferenceWrite};
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelCompiler, KernelCompilerConfiguration, KernelDefinition, KernelParameter,
        KernelSchedule, KernelSetting,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{Block, Context, Operation as MlirOperation, Region, Value};

    use crate::kernels::gpu::authoring::tmem_scaled_matmul;
    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, double_projection_definition, evaluate, integer_constant, is_shared, loop_id, producer,
        scaled_projection_definition,
    };
    use crate::kernels::gpu::quantization::{mxfp8_quantize, nvfp4_quantize};
    use crate::kernels::gpu::tests::{named_operations, operations, projection_definition};
    use crate::kernels::gpu::tmem::TmemOperation;
    use crate::kernels::gpu::{Compiler, Launch, Target};

    use super::*;

    /// Multiplies two ordinary matrices in the presence of explicit allocations.
    fn product(contraction: usize, channels: usize, fixed: &[u16]) -> KernelDefinition<GpuOperation> {
        let operation = DotOperation::matmul().with_accumulation_type(DataType::F32);
        let dot = ArrayIrOperation::Array(ArrayOperation::Dot(operation));
        placed_product(
            KernelOperation::Portable(dot),
            [
                ArrayType::new_static(DataType::BF16, [128, contraction]),
                ArrayType::new_static(DataType::BF16, [contraction, channels]),
            ],
            channels,
            fixed,
        )
    }

    /// Keeps the requested allocations live until the product has written its complete output.
    fn placed_product(
        operation: KernelOperation<GpuOperation>,
        inputs: impl IntoIterator<Item = ArrayType>,
        channels: usize,
        fixed: &[u16],
    ) -> KernelDefinition<GpuOperation> {
        let mut parameters = inputs
            .into_iter()
            .map(|array| KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap())
            .collect::<Vec<_>>();
        let output = ArrayType::new_static(DataType::F32, [128, channels]);
        parameters.push(KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let mut allocations = Vec::new();
            for &columns in fixed {
                let allocate = TmemOperation::Allocate { rows: 128, columns, data_type: DataType::F32 };
                allocations.push(context.bind(Extension(GpuOperation::Tmem(allocate.into())), vec![], &[])?.remove(0));
            }

            let (output, inputs) = references.split_last().unwrap();
            let inputs = inputs.iter().map(|input| input.read()).collect::<Result<Vec<_>, _>>()?;
            let result = context.bind(operation, vec![], &inputs)?;
            output.write(&result[0])?;

            for allocation in allocations {
                context.bind(Extension(GpuOperation::Tmem(TmemOperation::Release.into())), vec![], &[allocation])?;
            }
            Ok(())
        })
        .unwrap()
    }

    #[test]
    fn test_placement_add_transposed_input() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn product(
            #[input(data_type = F32, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [256, 64])] output: &mut Array,
        ) {
            output.store((left.load() as bf16).dot::<f32>(right.load(), contracting = ([0], [0])));
        }

        // The conversion materializes a shared input. The two issues read adjacent columns of that snapshot
        // and write adjacent groups of rows in the output.
        let left = ArrayType::new_static(DataType::F32, [32, 256]);
        let right = ArrayType::new_static(DataType::BF16, [32, 64]);
        let definition = product::definition(&left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();
        let [_, _] = named_operations(&module, "nvvm.tcgen05.commit");
        assert_serializes(&module);
    }

    #[test]
    fn test_placement_add_cluster() {
        let definition = product(128, 128, &[]);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let launch = Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap();
        let options = Options::default().with_launch(launch).with_mma(Mma::Tmem);
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &KernelSchedule::new()).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "ordinary `tcgen05` matrix multiplication requires one block per cluster",
        ));
    }

    #[test]
    fn test_placement_reserve() {
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();

        // A 256-channel result leaves space for one persistent 128-column input and an independent 128-column
        // allocation. With another 128 columns live, the full product still fits by packing the left-hand side input in
        // shared memory. A 512-channel result needs at least two issues even without competing allocations.
        for (fixed, channels, left, splits) in [
            (&[128][..], 256, "tensor", 1),
            (&[128, 128], 256, "shared", 1),
            (&[128, 128, 128], 256, "shared", 2),
            (&[], 512, "tensor", 2),
        ] {
            let definition = product(256, channels, fixed);
            let kernel = definition.verify().unwrap();
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            assert_eq!(report.settings()["mma"], KernelSetting::Applied("tcgen05".into()));
            let width = channels / splits;
            let expected = format!("tcgen05, left in {left} memory, {splits} × {width} output channels");
            let index = fixed.len() + 2;
            assert_eq!(report.settings()[&format!("instruction[{index}]")], KernelSetting::Applied(expected));

            let context = Context::new();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let mut commits = 0;
            let mut widths = Vec::new();
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "nvvm.tcgen05.alloc" => widths.push(integer_constant(operation.operand_value(1).unwrap())),
                    "nvvm.tcgen05.commit" => commits += 1,
                    "llvm.call_intrinsic" => {
                        assert_eq!(
                            operation.string_attribute("intrin").unwrap().string().as_str().unwrap(),
                            format!("llvm.nvvm.tcgen05.mma.{left}"),
                        );
                    }
                    _ => {}
                }
            }
            assert_eq!(commits, splits);
            assert!(widths.windows(2).all(|pair| pair[0] >= pair[1]));
            assert!(widths.iter().sum::<i64>() <= 512);
            assert_serializes(&module);
        }

        // A standalone product cannot share a 32-column load with another projection.
        let narrow = product(256, 16, &[]);
        let narrow = narrow.verify().unwrap();
        assert!(matches!(
            Plan::new(&narrow, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "16 output columns require two paired `BF16` projections and a resident update",
        ));

        let full = product(256, 256, &[256, 256]);
        let full = full.verify().unwrap();
        assert!(matches!(
            Plan::new(&full, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "a tensor memory reservation requires 256 columns but only 0 are available",
        ));
        let report = Compiler.report(&full, &target, &options, &schedule);
        for key in ["mma", "instruction[4]"] {
            assert!(matches!(&report.settings()[key], KernelSetting::Rejected { reason, .. }
                if reason.contains("requires 256 columns but only 0 are available")));
        }

        // A managed product keeps its reservation for the whole launch, even if the explicit allocation is brief.
        let exclusive = product(32, 32, &[544]);
        let exclusive = exclusive.verify().unwrap();
        let target = Target::new(10, 7).unwrap().with_ptx_version(9, 4);
        assert!(matches!(
            Plan::new(&exclusive, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason })
                if reason == "exclusive tensor memory cannot coexist with managed products",
        ));
    }

    #[test]
    fn test_placement_reserve_block_scaled() {
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        let context = Context::new();
        let definition = |fixed: &[u16]| {
            placed_product(
                Extension(GpuOperation::BlockScaledMatmul),
                [
                    ArrayType::new_static(DataType::U8, [128, 32]),
                    ArrayType::new_static(DataType::U8, [256, 32]),
                    ArrayType::new_static(DataType::F8E4M3FN, [128, 4]),
                    ArrayType::new_static(DataType::F8E4M3FN, [256, 4]),
                ],
                256,
                fixed,
            )
        };

        // Each reservation must be at least as wide as the 128-column allocation that follows it. This leaves exactly
        // 128 columns for the accumulator. Only the right-hand side scales change at the split.
        let split = definition(&[128]);
        let kernel = split.verify().unwrap();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(
            report.settings()["instruction[5]"],
            KernelSetting::Applied("tcgen05.mma.kind::mxf4nvf4, left in shared memory, 2 × 128 output channels".into()),
        );
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let widths = named_operations::<4>(&module, "nvvm.tcgen05.alloc");
        assert_eq!(widths.map(|op| integer_constant(op.operand_value(1).unwrap())), [128; 4]);
        let [_, _, _] = named_operations(&module, "nvvm.tcgen05.cp");
        let [_, _, _, _, _] = named_operations(&module, "nvvm.mbarrier.try_wait.parity");
        let [_, _, _, _] = named_operations(&module, "nvvm.tcgen05.dealloc");
        assert_serializes(&module);

        let full = definition(&[128, 32]);
        let kernel = full.verify().unwrap();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert!(matches!(&report.settings()["instruction[6]"], KernelSetting::Rejected { reason, .. }
            if reason.contains("the accumulator and both scales require 384 columns but only 352 are available")));
    }

    #[test]
    fn test_placement_plan_scaled_sum() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn sum(
            #[input(data_type = F8E4M3FN, rank = 2)] left: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] right_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] values: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] value_scales: &Array,
            #[output(data_type = F32, shape = [128, values.shape()[1]])] output: &mut Array,
        ) {
            let mut total = zeros::<f32>([128, values.shape()[1]]);
            for index in 0..3 {
                let product = tmem_scaled_matmul(left.load(), right.load(), left_scales.load(), right_scales.load());
                let (elements, scales) = mxfp8_quantize(product);
                total += tmem_scaled_matmul(elements, values.load(), scales, value_scales.load());
            }
            output.store(total);
        }

        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();

        // The 128-column sum fits beside the first product. A 256-column sum needs its own allocation.
        for (channels, columns) in [(128, [256, 0, 32, 32]), (256, [32, 256, 32, 32])] {
            let definition = sum::definition(
                &ArrayType::new_static(DataType::F8E4M3FN, [128, 32]),
                &ArrayType::new_static(DataType::F8E4M3FN, [32, 32]),
                &ArrayType::new_static(DataType::F8E8M0FNU, [128, 1]),
                &ArrayType::new_static(DataType::F8E8M0FNU, [32, 1]),
                &ArrayType::new_static(DataType::F8E4M3FN, [32, channels]),
                &ArrayType::new_static(DataType::F8E8M0FNU, [channels, 1]),
            )
            .unwrap();
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            assert_eq!(plan.matrix.placement.columns, columns);

            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let [first, update] = named_operations(&module, "llvm.call_intrinsic");
            assert_eq!(integer_constant(first.operand_value(4).unwrap()), 0);
            assert_ne!(integer_constant(update.operand_value(4).unwrap()), 0);
            assert_serializes(&module);

            // A smaller transport splits the update without spilling the sum between its two halves.
            if channels == 256 {
                let limited = schedule.with_maximum_scratch_bytes(plan.shared_memory.bytes - 1);
                let module = Compiler.module(&context, &kernel, &target, &options, &limited).unwrap();
                let [_, first, second] = named_operations(&module, "llvm.call_intrinsic");
                assert_ne!(integer_constant(first.operand_value(4).unwrap()), 0);
                assert_ne!(integer_constant(second.operand_value(4).unwrap()), 0);
                let pointer = producer(second.operand_value(0).unwrap());
                let address = producer(pointer.operand_value(0).unwrap());
                assert_eq!(integer_constant(address.operand_value(1).unwrap()), 128);
                assert_serializes(&module);
            }
        }
    }

    #[test]
    fn test_placement_plan_packed_inputs() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn projections(
            #[input(data_type = F8E4M3FN, rank = 2)] left: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] other: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] right_scales: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            let first = left.load();
            let second = other.load();
            let mut total = zeros::<f32>([128, 32]);
            for index in 0..3 {
                let matrix = right.load();
                let rows = left_scales.load();
                let columns = right_scales.load();
                let product = tmem_scaled_matmul(first, matrix, rows, columns);
                total += product + tmem_scaled_matmul(second, matrix, rows, columns);
            }
            for index in 0..3 {
                let matrix = right.load();
                let rows = left_scales.load();
                let columns = right_scales.load();
                let product = tmem_scaled_matmul(first, matrix, rows, columns);
                total += product + tmem_scaled_matmul(other.load(), matrix, rows, columns);
            }
            output.store(total);
        }

        let left = ArrayType::new_static(DataType::F8E4M3FN, [128, 32]);
        let definition = projections::definition(
            &left,
            &left,
            &ArrayType::new_static(DataType::F8E4M3FN, [32, 32]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [128, 1]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [32, 1]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();

        // Both loops share a transport. Only the first can retain two packed inputs as the scales change.
        // The second needs the first slot for a matrix loaded inside the loop.
        let slots = |plan: &Plan| {
            let products = plan.matrix.placement.products.values();
            let mut slots = products.filter_map(|product| Some(product.scales?.packed?.slot)).collect::<Vec<_>>();
            slots.sort_unstable();
            slots
        };
        assert_eq!(slots(&plan), [0, 2]);
        let [(_, buffers)] = plan.instruction_scratch.as_slice() else { unreachable!() };
        assert_eq!(buffers.len(), 4);

        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let [_, _, _, _, _, _, _, _] = named_operations(&module, "nvvm.tcgen05.cp");
        assert_serializes(&module);

        let limited = schedule.with_maximum_scratch_bytes(plan.shared_memory.bytes - 1);
        let plan = Plan::new(&kernel, &target, &options, &limited).unwrap();
        assert!(slots(&plan).is_empty());
    }

    #[test]
    fn test_placement_plan_residency() {
        /// The first product uses the same input throughout the loop. Only the second updates a sum.
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = BF16, rank = 2)] values: &Array,
            #[output(data_type = F32, shape = [128, values.shape()[1]])] output: &mut Array,
        ) {
            let matrix = left.load();
            let keys = right.load();
            let tiles = values.tiles([32, values.shape()[1]]).pad(0.0);
            let mut total = zeros::<f32>([128, values.shape()[1]]);
            for index in 0..3 {
                let weights = matrix.dot::<f32>(keys) as bf16;
                total += weights.dot::<f32>(tiles.load([index, 0]));
            }
            output.store(total);
        }

        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        let context = Context::new();

        // Reserve the first 32 result columns for scores and 16 input columns for packed weights. Extending either live
        // range past 256 columns would require all 512 columns for that allocation alone.
        for (contraction, channels, input, result) in
            [(256, 128, Some(16), Some(32)), (512, 128, None, Some(32)), (256, 256, Some(16), None)]
        {
            let left = ArrayType::new_static(DataType::BF16, [128, contraction]);
            let right = ArrayType::new_static(DataType::BF16, [contraction, 32]);
            let values = ArrayType::new_static(DataType::BF16, [96, channels]);
            let definition = sum::definition(&left, &right, &values).unwrap();
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            let placement = &plan.matrix.placement;
            assert_eq!(plan.channel_groups, None);
            assert_eq!(placement.columns, [256, 256, 0, 0]);
            assert_eq!(placement.products.len(), 2);
            for product in placement.products.values() {
                if product.accumulator.is_some() {
                    assert_eq!(product.resident_sum.map(|(_, start)| start), result);
                    assert_eq!(product.resident_input, None);
                } else {
                    assert_eq!(product.resident_sum, None);
                    assert_eq!(product.resident_input.map(|(_, start)| start), input);
                }
            }

            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_placement_plan_residency_scales() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn sum(
            #[input(data_type = F8E4M3FN, rank = 2)] left: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] right_scales: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            let factors = left_scales.load();
            let mut total = zeros::<f32>([128, 32]);
            for index in 0..3 {
                total += tmem_scaled_matmul(left.load(), right.load(), factors, right_scales.load());
            }
            output.store(total);
        }

        let definition = sum::definition(
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 32]),
            &ArrayType::new_static(DataType::F8E4M3FN, [32, 32]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [128, 1]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [32, 1]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        let product = plan.matrix.placement.products.values().next().unwrap();
        let [left, right] = product.scales.unwrap().invariant;
        assert!(left.is_some());
        assert_eq!(right, None);

        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let [_, _] = named_operations(&module, "nvvm.tcgen05.cp");
        assert_serializes(&module);
    }

    #[test]
    fn test_placement_plan_scales() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn sum(
            #[input(data_type = U8, rank = 2)] left: &Array,
            #[input(data_type = U8, rank = 2)] right: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] values: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] value_scales: &Array,
            #[output(data_type = F32, shape = [128, values.shape()[1]])] output: &mut Array,
        ) {
            let matrix = left.load();
            let factors = left_scales.load();
            let mut total = zeros::<f32>([128, values.shape()[1]]);
            for index in 0..3 {
                let product = tmem_scaled_matmul(matrix, right.load(), factors, right_scales.load());
                let (elements, scales) = mxfp8_quantize(product);
                total += tmem_scaled_matmul(elements, values.load(), scales, value_scales.load());
            }
            output.store(total);
        }

        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();

        // The changing `MXFP8` scales need four columns. Only the separate 256-column sum leaves
        // room to grow the allocation for 32 invariant `NVFP4` magnitudes without reducing occupancy.
        for (blocks, channels, width, column) in [(4, 32, 32, 4), (32, 32, 32, 0), (32, 256, 64, 4)] {
            let definition = sum::definition(
                &ArrayType::new_static(DataType::U8, [128, blocks * 8]),
                &ArrayType::new_static(DataType::U8, [32, blocks * 8]),
                &ArrayType::new_static(DataType::F8E4M3FN, [128, blocks]),
                &ArrayType::new_static(DataType::F8E4M3FN, [32, blocks]),
                &ArrayType::new_static(DataType::F8E4M3FN, [32, channels]),
                &ArrayType::new_static(DataType::F8E8M0FNU, [channels, 1]),
            )
            .unwrap();
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            let placement = &plan.matrix.placement;
            assert_eq!(placement.columns[2], width);
            let first = placement.products.values().find(|product| product.data_type == DataType::U8).unwrap();
            let scales = first.scales.unwrap();
            assert!(scales.packed.is_some());
            assert_eq!(scales.first_column, column);
            assert_eq!(scales.invariant[0].is_some(), column != 0);

            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_matrix_plan_pair() {
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        let pair = |contraction| {
            let definition = projection_definition::<1, 32, 1>(contraction, 256);
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            plan.matrix.pair(&kernel, loop_id(&definition))
        };

        // The sum and both intermediates leave exactly 192 columns for the packed invariant input.
        let placement = pair(384).unwrap().layout();
        assert_eq!(placement.intermediate(0), 256);
        assert_eq!(placement.intermediate(1), 288);
        assert_eq!(placement.invariant(), 320);
        assert_eq!(placement.columns(), 512);
        assert!(pair(416).is_none());
    }

    #[test]
    fn test_matrix_plan_pair_two_projections() {
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let pair = |contraction, additional| {
            let definition = double_projection_definition(contraction, additional);
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            plan.matrix.pair(&kernel, loop_id(&definition))
        };

        // The sum, four intermediate tiles and the first invariant matrix use all 512 tensor memory columns.
        let placement = pair(256, 256).unwrap().layout();
        assert_eq!(placement.intermediate(0), 256);
        assert_eq!(placement.intermediate(1), 320);
        assert_eq!(placement.invariant(), 384);
        assert_eq!(placement.columns(), 512);
        assert!(pair(32, 64).is_none());
    }

    #[test]
    fn test_matrix_plan_pair_block_scaled() {
        let definition = scaled_projection_definition::<0>();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        let pair = plan.matrix.pair(&kernel, loop_id(&definition)).unwrap();
        assert_eq!(pair.layout().invariant(), 320);
        assert_eq!(pair.layout().invariant_columns(), 4 + 2 * (4 + 4 + 8));

        // Only the update can address the native cells in its copy slot.
        assert!(plan.matrix.product_tile(pair.first().unwrap()).is_none());
        let layout = plan.matrix.product_tile(pair.update().unwrap()).unwrap();
        assert_eq!(layout.descriptor(), (1 << 46) | (16 << 32) | (8 << 16));
    }

    #[test]
    fn test_matrix_plan_pair_mixed_block_scales() {
        /// Multiplies the `NVFP4` and `MXFP8` projections element-wise and accumulates the row sums.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn project(
            #[input(data_type = U8, rank = 2)] left: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] left_scales: &Array,
            #[input(data_type = U8, rank = 2)] right: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] other: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] other_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] values: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] value_scales: &Array,
            #[output(data_type = F32, shape = [128, 1])] output: &mut Array,
        ) {
            let matrix = left.load();
            let scales = left_scales.load();
            let second = other.load();
            let factors = other_scales.load();
            let first_rows = right.tiles([32, 256]).pad(0);
            let first_blocks = right_scales.tiles([32, 32]).pad(1);
            let second_rows = values.tiles([32, 512]).pad(0);
            let second_blocks = value_scales.tiles([32, 16]).pad(1);

            let mut total = zeros::<f32>([128, 1]);
            for index in 0..3 {
                let rows = first_rows.load([index, 0]);
                let first_product = tmem_scaled_matmul(matrix, rows, scales, first_blocks.load([index, 0]));
                let columns = second_rows.load([index, 0]).transpose([1, 0]);
                let second_product = tmem_scaled_matmul(second, columns, factors, second_blocks.load([index, 0]));
                total += (first_product * second_product).sum_keep_dims([1]);
            }

            output.store(total);
        }

        let definition = project::definition(
            &ArrayType::new_static(DataType::U8, [128, 256]),
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 32]),
            &ArrayType::new_static(DataType::U8, [96, 256]),
            &ArrayType::new_static(DataType::F8E4M3FN, [96, 32]),
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 512]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [128, 16]),
            &ArrayType::new_static(DataType::F8E4M3FN, [96, 512]),
            &ArrayType::new_static(DataType::F8E8M0FNU, [96, 16]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert!(plan.pairs_products());

        // The same 512 elements need 32 NVFP4 scales or 16 MXFP8 scales. Each invariant and both
        // changing sets must fit alongside four 32-column results, even without an update.
        let pair = plan.matrix.pair(&kernel, loop_id(&definition)).unwrap();
        assert_eq!(pair.layout().invariant(), 128);
        assert_eq!(pair.layout().invariant_columns(), 3 * (32 + 16));
        assert_eq!(pair.layout().columns(), 512);
    }

    #[test]
    fn test_matrix_plan_reuse_results() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn iterate(
            #[input(data_type = U8, rank = 2)] input: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] scales: &Array,
            #[output(data_type = U8, shape = [128, 64])] output: &mut Array,
        ) {
            let mut values = input.load();
            let mut factors = scales.load();
            for index in 0..2 {
                let product = tmem_scaled_matmul(values, values, factors, factors);
                let (elements, blocks, _) =
                    nvfp4_quantize(product * 0.5 - 1.0, Nvfp4GlobalScaling::PerSlice, Nvfp4ScaleSelection::FourOverSix);
                values = elements;
                factors = blocks;
            }

            output.store(values);
        }

        let definition = iterate::definition(
            &ArrayType::new_static(DataType::U8, [128, 64]),
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 8]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(128 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();

        // The multiply stays deferred. The subtraction writes its result into the product slot before quantization.
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.matrix.slots.len(), 1);
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        assert_serializes(&module);
    }

    #[test]
    fn test_plan_unsupported_product() {
        let dot = DotOperation::matmul().with_accumulation_type(DataType::F32);
        let matrix = ArrayType::new_static(DataType::F8E4M3FN, [128, 128]);
        let definition = placed_product(
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(dot))),
            [matrix.clone(), matrix],
            128,
            &[],
        );
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &KernelSchedule::new()).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "ordinary `F8E4M3FN` products require a split-product schedule or a block-scaled \
                              projection",
        ));
    }

    #[test]
    fn test_plan_split_product() {
        let definition = product(512, 512, &[]);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(
            report.settings()["instruction[2]"],
            KernelSetting::Applied("tcgen05, left in tensor memory, 4 × 128 output channels".into())
        );

        // The smaller scratch budget changes the code and must not share the original tuning key.
        let smaller = schedule.with_maximum_scratch_bytes(96 * 1024);
        let reduced = Compiler.report(&kernel, &target, &options, &smaller);
        assert_eq!(
            reduced.settings()["instruction[2]"],
            KernelSetting::Applied("tcgen05, left in tensor memory, 8 × 64 output channels".into())
        );
        assert_ne!(
            Compiler.code_generation_key(&target, &options, &report).unwrap(),
            Compiler.code_generation_key(&target, &options, &reduced).unwrap(),
        );

        // A full-width result leaves too few columns for the left-hand side input, which alone exceeds the scratch
        // limit. Shrinking the reservation frees the 256 columns needed to pack it in tensor memory.
        let fixed = product(512, 256, &[128]);
        let fixed = fixed.verify().unwrap();
        let reduced = Compiler.report(&fixed, &target, &options, &smaller);
        assert_eq!(
            reduced.settings()["instruction[3]"],
            KernelSetting::Applied("tcgen05, left in tensor memory, 4 × 64 output channels".into())
        );

        let minimum = schedule.with_maximum_scratch_bytes(32 * 1024);
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &minimum),
            Err(Error::SharedMemory { required: 32_808, maximum: 32_768 }),
        ));
    }

    #[test]
    fn test_plan_partition_sum() {
        /// Accumulates into a 256 KiB array and converts the result before storing it to a mapped output.
        #[kernel(crate = "ryft_kernels", grid(row = 2))]
        fn sum<const USES: usize>(
            #[input(data_type = F16, rank = 2, block = [128, 32], index = [row, 0])] left: &Array,
            #[input(data_type = F16, rank = 2)] right: &Array,
            #[output(data_type = F16, shape = [256, 512], block = [128, 512], index = [row, 0])] output: &mut Array,
        ) {
            let matrix = left.load();
            let tiles = right.tiles([32, 512]).pad(0.0);
            let mut total = zeros::<f32>([128, 512]);
            #[unroll]
            for _window in 0..2 {
                for index in 0..3 {
                    total += matrix.dot::<f32>(tiles.load([index, 0]));
                }
            }
            #[specialize]
            let result = if USES == 2 { total + total } else { total };
            output.store(result as f16);
        }

        let left = ArrayType::new_static(DataType::F16, [256, 32]);
        let right = ArrayType::new_static(DataType::F16, [96, 512]);
        let definition = sum::definition::<1>(&left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let context = Context::new();

        // Two channel groups per row tile. A smaller budget doubles the number of blocks without changing the grid.
        for (budget, groups) in [(227, 2), (128, 4)] {
            let schedule = schedule.with_maximum_scratch_bytes(budget * 1024);
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            assert_eq!(plan.parallel_count(), 2 * groups);
            assert_eq!(plan.channel_groups, Some((groups, 512 / groups)));
            assert_eq!(plan.pipelines.len(), 2);
            assert_eq!(plan.pipeline_barriers, None);

            for pipeline in plan.pipelines.values() {
                let [tile] = pipeline.loads() else { panic!("expected one tile per loop") };
                assert_eq!(tile.tile(), &ArrayType::new_static(DataType::F16, [32, 512 / groups]));
            }

            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            assert_serializes(&module);
        }

        // Observing the full sum in another operation prevents the projection.
        let definition = sum::definition::<2>(&left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        assert!(matches!(Plan::new(&kernel, &target, &options, &schedule), Err(Error::SharedMemory { .. })));
    }

    #[test]
    fn test_plan_partition_sum_saved_output() {
        /// Computes row sums in a separate loop and saves the weighted values before normalization.
        #[kernel(crate = "ryft_kernels")]
        fn normalized(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = BF16, shape = [128, 512])] output: &mut Array,
            #[output(data_type = F32, shape = [128, 512])] saved: &mut Array,
        ) {
            let weights = left.tiles([128, 32]).pad(0.0);
            let values = right.tiles([32, 512]).pad(0.0);
            let mut scale = zeros::<f32>([128, 1]);
            for index in 0..2 {
                scale += (weights.load([0, index]) as f32).sum_keep_dims([1]);
            }

            let mut total = zeros::<f32>([128, 512]);
            for index in 0..2 {
                total += weights.load([0, index]).dot::<f32>(values.load([index, 0]));
            }
            output.store((total / scale) as bf16);
            saved.store(total);
        }

        let left = ArrayType::new_static(DataType::BF16, [128, 64]);
        let right = ArrayType::new_static(DataType::BF16, [64, 512]);
        let definition = normalized::definition(&left, &right).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();

        // Both blocks repeat the first loop, then each stores its own columns of both outputs.
        assert_eq!(plan.channel_groups, Some((2, 256)));
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        assert_serializes(&module);
    }

    #[test]
    fn test_plan_partition_scaled_sum() {
        /// Rescales rows between products and returns a statistic independent of the partitioned channels.
        #[kernel(crate = "ryft_kernels")]
        fn weighted_sum(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = BF16, rank = 2)] packed: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = BF16, shape = [128, 256])] output: &mut Array,
            #[output(data_type = F32, shape = [1, 128])] factors: &mut Array,
        ) {
            let matrix = left.load();
            let keys = right.load();
            let tiles = packed.tiles([1, 8192]).pad(0.0);
            let count = limit.load();
            let mut total = zeros::<f32>([128, 256]);
            let mut scale = full::<f32>([128, 1], 1.0);
            #[unroll]
            for window in 0..2 {
                let first = scalar::<u32>(window) * 3u32;
                let mut index = 0u32;
                #[bound(3)]
                while index < count {
                    let cells = tiles.load([first + index, 0u32]).reshape([32, 4, 8, 8]);
                    let values = cells.transpose([1, 2, 0, 3]).reshape([32, 256]);
                    let mask = iota::<u32>(32).broadcast([128, 32], [1]) < index;
                    let scores = select(mask, matrix.dot::<f32>(keys), 0.0);
                    let maximum = scores.max_keep_dims([1]);
                    let weights = select(mask, (scores - maximum).exp(), 0.0);
                    total = total * scale + (weights as bf16).dot::<f32>(values);
                    scale = weights.sum_keep_dims([1]);
                    index += 1u32;
                }
            }

            output.store((total / scale) as bf16);
            factors.store(scale.reshape([1, 128]));
        }

        let definition = weighted_sum::definition(
            &ArrayType::new_static(DataType::BF16, [128, 32]),
            &ArrayType::new_static(DataType::BF16, [32, 32]),
            &ArrayType::new_static(DataType::BF16, [5, 8192]),
            &ArrayType::scalar(DataType::U32),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let context = Context::new();
        let schedule = KernelSchedule::default().with_pipeline_stages(NonZeroUsize::new(3).unwrap());

        // Folding the division and conversion into the store lets the whole sum fit in one block.
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.channel_groups, None);

        let schedule = schedule.with_maximum_scratch_bytes(160 * 1024);
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.channel_groups, Some((2, 128)));

        // The second window has only two complete tiles. It must pad the last load, but can reuse the first window's
        // ring after the final wait.
        assert_eq!(plan.pipelines.len(), 1);
        assert_eq!(plan.matrix.tiles.len(), 2);
        let mut slots = Vec::new();
        for layout in plan.matrix.tiles.values() {
            let index = plan.storage.iter().position(|(id, _)| *id == layout.source()).unwrap();
            slots.push(index);

            // The masked scores and weights reuse one product slot after the reduction reads the scores.
            let owners =
                plan.matrix.slots.values().filter(|id| id.region() == layout.source().region()).collect::<Vec<_>>();
            assert_eq!(owners.len(), 2);
            assert_eq!(owners[0], owners[1]);
        }

        // The two loops have different local scalars before the tile. The entire padded tile still fits in
        // the preceding loop's ring.
        let ring = slots
            .iter()
            .copied()
            .find(|&index| plan.shared_memory.buffers[index].0.data_type() == DataType::U8)
            .unwrap();
        let tile = slots.into_iter().find(|&index| index != ring).unwrap();
        let layout = &plan.shared_memory;
        assert_eq!(layout.buffers[ring].0, ArrayType::new_static(DataType::U8, [3 * 8192]));
        assert!(layout.offsets[ring] <= layout.offsets[tile]);
        assert!(layout.offsets[tile] + 8192 <= layout.offsets[ring] + 3 * 8192);

        // The division runs inside the loop of the store, once per element in this block's half of the result.
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let [division, ..] = named_operations::<16>(&module, "arith.divf");
        let elements = division.parent_operation().unwrap().unwrap();
        assert_eq!(elements.name().as_str(), Ok("scf.for"));
        assert_eq!(integer_constant(elements.operand_value(1).unwrap()), 128 * 128);

        // Only the compute threads of the first block store the factors, which do not depend on the channels.
        let [launch] = named_operations(&module, "gpu.launch");
        let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let argument = |index: usize| body.argument(index).unwrap().as_ref();
        let mut stores = operations(&module);
        stores.retain(|operation| operation.name().as_str() == Ok("memref.store"));
        stores.retain(|store| !is_shared(store.operand_value(1).unwrap()));
        let factors = stores.last().unwrap().parent_operation().unwrap().unwrap().parent_operation().unwrap().unwrap();
        assert_eq!(factors.name().as_str(), Ok("scf.for"));
        let compute = factors.parent_operation().unwrap().unwrap();
        let guard = compute.parent_operation().unwrap().unwrap();
        assert_eq!(guard.name().as_str(), Ok("scf.if"));
        let selected = [0, 1].map(|index| {
            let sizes = (1..12).map(|position| (argument(position), usize::from(position >= 6)));
            evaluate(guard.operand_value(0).unwrap(), sizes.chain([(argument(0), index)]).collect())
        });

        assert_eq!(selected, [1, 0]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_product_loop() {
        /// Accumulates a sequence of 32-row tiles into the same sum.
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = F16, rank = 2)] left: &Array,
            #[input(data_type = F16, rank = 2)] right: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = F32, shape = [128, 64])] output: &mut Array,
        ) {
            let matrix = left.load();
            let tiles = right.tiles([32, 64]).pad(0.0);
            let end = limit.load();
            let mut total = zeros::<f32>([128, 64]);
            let mut index = 0u32;
            #[bound(3)]
            while index < end {
                total += matrix.dot::<f32>(tiles.load([index, 0u32]));
                index += 1u32;
            }
            output.store(total);
        }

        let definition = sum::definition(
            &ArrayType::new_static(DataType::F16, [128, 32]),
            &ArrayType::new_static(DataType::F16, [96, 64]),
            &ArrayType::scalar(DataType::U32),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(52 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let mut accumulation = Vec::new();
        let mut transfers = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "llvm.call_intrinsic"
                    if operation.string_attribute("intrin").unwrap().string().as_str()
                        == Ok("llvm.nvvm.tcgen05.mma.tensor") =>
                {
                    accumulation.push(integer_constant(operation.operand_value(4).unwrap()) != 0);
                }
                name @ ("nvvm.tcgen05.st" | "nvvm.tcgen05.ld") => {
                    assert_eq!(operation.parent_operation().unwrap().unwrap().name().as_str(), Ok("gpu.launch"));
                    transfers.push(name == "nvvm.tcgen05.st");
                }
                "arith.addf" => panic!("the product must update the entering sum directly"),
                _ => {}
            }
        }
        assert_eq!(accumulation, [true, true]);

        // Store the sum and invariant input before the first iteration. Read the final sum once after the loop.
        assert_eq!(transfers, [true, true, true, true, true, false, false]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_product_overlap() {
        /// The first product needs the conversion. The second can run while the first result is exponentiated.
        #[kernel(crate = "ryft_kernels")]
        fn weighted_product(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[input(data_type = BF16, rank = 2)] weights: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            let matrix = weights.load();
            let left = input.load() as bf16;
            let first = left.dot::<f32>(matrix);
            let scale = first.exp();
            let second = left.dot::<f32>(matrix.transpose([1, 0]));
            output.store(second * scale);
        }

        let definition = weighted_product::definition(
            &ArrayType::new_static(DataType::F32, [128, 32]),
            &ArrayType::new_static(DataType::BF16, [32, 32]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let schedule = KernelSchedule::default();
        for threads in [128, 192] {
            let options = Options::default().with_launch(Launch::new(threads).unwrap()).with_mma(Mma::Tmem);
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let mut sequence = Vec::new();
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "arith.truncf" => sequence.push("convert"),
                    "nvvm.tcgen05.commit" => sequence.push("commit"),
                    "math.exp" => sequence.push("exp"),
                    "gpu.barrier" if matches!(sequence.last(), Some(&"commit" | &"exp")) => sequence.push("barrier"),
                    "nvvm.mbarrier.try_wait.parity" => sequence.push("wait"),
                    _ => {}
                }
            }

            // Each loop over elements covers several of them per iteration.
            sequence.dedup();
            assert_eq!(sequence, ["convert", "commit", "wait", "commit", "exp", "wait"]);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_product_transports() {
        /// Alternates tensor and shared left-hand side inputs before reusing the first transport.
        #[kernel(crate = "ryft_kernels")]
        fn sums(
            #[input(data_type = BF16, rank = 2)] a: &Array,
            #[input(data_type = BF16, rank = 2)] b: &Array,
            #[input(data_type = BF16, rank = 2)] c: &Array,
            #[input(data_type = BF16, rank = 2)] d: &Array,
            #[output(data_type = F32, shape = [128, 64])] output: &mut Array,
        ) {
            let left = a.load();
            let right = b.load();
            let other_left = c.load();
            let other_right = d.load();
            let mut first = zeros::<f32>([128, 64]);
            let mut second = zeros::<f32>([128, 64]);
            let mut third = zeros::<f32>([128, 64]);
            for _index in 0..3 {
                first += left.dot::<f32>(right);
                second += other_left.dot::<f32>(other_right);
                third += left.dot::<f32>(right);
            }
            output.store(first + second + third);
        }

        let definition = sums::definition(
            &ArrayType::new_static(DataType::BF16, [128, 32]),
            &ArrayType::new_static(DataType::BF16, [32, 64]),
            &ArrayType::new_static(DataType::BF16, [128, 16]),
            &ArrayType::new_static(DataType::BF16, [16, 64]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        let counts = plan.instruction_scratch.iter().map(|(_, buffers)| buffers.len()).collect::<Vec<_>>();
        assert_eq!(counts, [1, 2]);
        assert_eq!(plan.matrix.transports.len(), 1);

        // Splitting the largest transfer of a right-hand side input affects both users. They can share the invariant
        // left-hand side input, but only the first sum can stay in tensor memory alongside the column range used by the
        // other two.
        let schedule = schedule.with_maximum_scratch_bytes(plan.shared_memory.bytes - 1);
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let mut products = Vec::new();
        let mut transfers = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "llvm.call_intrinsic" => products.push(
                    operation.string_attribute("intrin").unwrap().string().as_str().unwrap().ends_with(".tensor"),
                ),
                name @ ("nvvm.tcgen05.st" | "nvvm.tcgen05.ld")
                    if operation.parent_operation().unwrap().unwrap().name().as_str() == Ok("gpu.launch") =>
                {
                    transfers.push(name == "nvvm.tcgen05.st");
                }
                _ => {}
            }
        }
        assert_eq!(products, [true, true, true, true, false, true, true, true, true]);
        assert_eq!(transfers, [true, true, true, true, true, false, false]);
        assert_serializes(&module);
    }
}
