//! Plans and emits the inputs of a product pipeline whose products use `NVFP4` or `MXFP8` block scales.
//!
//! An ordinary product pipeline keeps at least part of its first left-hand side input in tensor memory. A block-scaled
//! product instead reads both matrices from shared memory and both sets of scales from tensor memory. This module
//! decides where those matrices and scales live, packs them into the native layouts and issues the scale copies and the
//! products.
//!
//! During planning, [`ScaledProducts::new`] lays out the shared memory of one loop for the product pipeline in
//! `products.rs`, and [`ScaleLayout::new`] lays out the tensor memory columns of the scales for the [`Pair`] in
//! `placement.rs`. During emission, the product pipeline calls [`Lowering::pack_scaled_inputs`] before the loop,
//! [`Lowering::issue_scaled_products`] for each step of the matrix warp and [`Lowering::encode_product_row`] for each
//! row of a block-scaled update. The two-block schedule in `dual/scaled.rs` plans its own storage, but it shares
//! [`Input`], [`Tile`], [`Lowering::copy_split_product_scales`] and [`Lowering::issue_scaled_split_product`].
//!
//! # Shared Memory
//!
//! The pipeline owns one shared memory allocation. The copy ring always has two slots here, and each copy slot has a
//! packed slot that holds the changing inputs of the same iteration. Native products read the packed slots, except for
//! a right-hand side matrix that already has a native cell layout, which stays in its copy slot.
//!
//! ```text
//!   ┌────────┬────────┬────────────┬───────────────────────┬────────┬────────┐
//!   │  copy  │  copy  │ completion │ left-hand side inputs │ packed │ packed │
//!   │ slot 0 │ slot 1 │  barriers  │  of the projections   │ slot 0 │ slot 1 │
//!   └────────┴────────┴────────────┴───────────────────────┴────────┴────────┘
//!   0                              256-byte boundary       start    start + stride
//! ```
//!
//! A packed slot stores the inputs of each product in turn. The following slot of 7168 bytes belongs to a loop with one
//! `MXFP8` projection of shape `[128, 32]` that contracts 32 elements, and a block-scaled update with 256 output
//! columns whose right-hand side matrix has native cells. A scale tile covers 128 rows of four scales in 512 bytes.
//!
//! ```text
//!    Byte   Contents                                                          Written By
//!         ┌─────────────────────────────────────────────────────────────────┐
//!       0 │ right-hand side elements of the projection, 32 rows of 32 bytes │ matrix warp
//!         ├─────────────────────────────────────────────────────────────────┤
//!    1024 │ right-hand side scales of the projection, one scale tile        │ matrix warp
//!         ├─────────────────────────────────────────────────────────────────┤
//!    1536 │ right-hand side scales of the update, two scale tiles           │ matrix warp
//!         ├─────────────────────────────────────────────────────────────────┤
//!    2560 │ left-hand side elements of the update, 128 rows of 32 bytes     │ computation warps
//!         ├─────────────────────────────────────────────────────────────────┤
//!    6656 │ left-hand side scales of the update, one scale tile             │ computation warps
//!         └─────────────────────────────────────────────────────────────────┘
//! ```
//!
//! # Timeline
//!
//! The computation warps pack the invariant inputs once before the loop. Iteration `i` then uses copy slot `i % 2`,
//! packed slot `i % 2` and the corresponding slot of the scales in tensor memory. The matrix warp packs changing inputs
//! only after acquiring their copy slot. The computation warps encode the left-hand side input of a block-scaled update
//! directly into separate scratch in the same packed slot, so it never passes through tensor memory.
//!
//! ```text
//!   Copy Warp             Matrix Warp                            Computation Warps
//!   copy tiles into   ──▶ pack the right-hand side inputs of
//!   copy slot `i % 2`     the projections and the update
//!                         copy scales, wait for them
//!                         issue the projections              ──▶ read and transform rows,
//!                                                                encode the left-hand side
//!                         copy the update's scales, wait     ◀── input of the update
//!   refill the slot   ◀── issue the update, whose completion
//!   at step `i + 2`       releases the copy slot
//! ```
//!
//! An ordinary update of a block-scaled projection has no scales. It reads its left-hand side input from tensor memory
//! and its right-hand side input from the copy slot, so the product pipeline issues it without this module.

use std::ops::Range;

use ryft_core::{ArrayIrOperation, ArrayMemberType, AtomId, DataType, InstructionId, Typed, ValueId};
use ryft_kernels::{KernelExtension, KernelOperation, KernelParameterAccess, VerifiedKernel};
use ryft_mlir::dialects::{arith, llvm, nvvm};
use ryft_mlir::{Block, DetachedBlock};

use crate::kernels::gpu::Error;
use crate::kernels::gpu::lowering::epilogue::parameter_window;
use crate::kernels::gpu::lowering::packing::Source;
use crate::kernels::gpu::lowering::pipeline::Pipeline;
use crate::kernels::gpu::lowering::placement::Pair;
use crate::kernels::gpu::lowering::tiles::{TileLayout, transpose_input};
use crate::kernels::gpu::lowering::tmem::{
    ProductInput, ProductScales, SCALE_DESCRIPTOR, ScaleCopy, matrix_descriptor, scale_width,
};
use crate::kernels::gpu::lowering::{KernelValue, Lowered, Lowering, MatrixPlan, append};
use crate::kernels::gpu::scheduling::single_block::barrier_bytes;
use crate::kernels::gpu::synchronization::ProductBarrier;

/// A complete, contiguous parameter window that the kernel reads before the loop and passes to it as a loop input. One
/// instance describes either the elements or the scales of an invariant matrix. The planners of the one-block and
/// two-block schedules build it so that packing can read the parameter directly. The ordinary read is then omitted.
pub(super) struct Input {
    /// Position of the loaded value among the loop inputs.
    position: usize,

    /// Index of the entry region instruction that loads the value, which packing the input replaces.
    read: usize,

    /// Entry region reference that supplies the window.
    parameter: AtomId,
}

impl Input {
    /// Matches an untransformed read of complete, contiguous rows whose result enters the loop `id` as the body input
    /// `atom`. Returns `None` if the value has another origin, if the read transforms its reference, or if the window
    /// is not a complete window with full rows of a read-only parameter. The caller then declines the schedule.
    pub(super) fn new<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        id: InstructionId,
        atom: AtomId,
    ) -> Option<Self> {
        let entry = kernel.definition().body().entry_region_ref();
        let instruction = &entry.instructions()[id.index()];
        let body = entry.with_id(instruction.regions()[1]).ok()?;
        let position = body.input_ids().iter().position(|&input| input == atom)?;
        let value = instruction.inputs()[position];
        let read = entry.instructions()[..id.index()].iter().position(|read| read.outputs() == [value])?;
        let load = &entry.instructions()[read];
        let KernelOperation::Portable(ArrayIrOperation::ReferenceRead(operation)) = load.operation() else {
            return None;
        };
        let parameter = load.inputs()[0];
        let source = parameter_window(kernel, parameter, KernelParameterAccess::ReadOnly)?;
        if !operation.transforms().is_empty()
            || source.mapping().block_shape().last() != source.r#type().static_shape()?.dimensions().last()
        {
            return None;
        }

        Some(Self { position, read, parameter })
    }

    /// Returns the position of the value among the loop inputs.
    pub(super) fn position(&self) -> usize {
        self.position
    }

    /// Returns the index of the entry region instruction that packing replaces.
    pub(super) fn read(&self) -> usize {
        self.read
    }

    /// Returns the entry region reference to the read-only window.
    pub(super) fn parameter(&self) -> AtomId {
        self.parameter
    }
}

/// Shared memory placement of one input matrix and its scale groups. A scale group holds the scales of four consecutive
/// blocks for every row. The planners of the one-block and two-block schedules build the tiles, and emission reads them
/// to pack the input, copy its scales and form its descriptors.
///
/// In a [`ScaledProducts`], the offsets of an invariant input are relative to the shared memory allocation of the
/// pipeline. The offsets of a changing input are relative to its packed slot, except that [`Self::data`] of a matrix
/// with native cells is relative to the copy slot. In the two-block schedule, all offsets are relative to the
/// allocation that the caller passes to packing.
#[derive(Copy, Clone)]
pub(super) struct Tile {
    /// Byte offset of the first matrix element.
    data: usize,

    /// Byte offset of the first scale group.
    scales: usize,

    /// Number of matrix rows before padding the scale groups to a multiple of 128 rows. For a right-hand side input
    /// this is the number of output columns. In the two-block schedule it counts the rows of both blocks.
    rows: usize,

    /// Bytes per matrix row, which is the contraction extent for `MXFP8` and half of it for `NVFP4`.
    bytes: usize,

    /// Number of scale blocks per row, with one scale each.
    blocks: usize,

    /// Distribution of the scale groups across the warps when they are copied to tensor memory.
    scale_copy: ScaleCopy,
}

impl Tile {
    /// Reserves shared memory for an input of a one-block product and advances `cursor`, a byte offset, past it. The
    /// scales follow the matrix. If the matrix already has storage at the byte offset `source`, the function only
    /// reserves the scales, at the cursor. The scales occupy 512 bytes for each group of four blocks and each complete
    /// or partial interval of 128 rows.
    fn reserve(cursor: &mut usize, rows: usize, bytes: usize, blocks: usize, source: Option<usize>) -> Self {
        let data = source.unwrap_or(*cursor);
        let scales = if source.is_some() { *cursor } else { data + rows * bytes };
        *cursor = scales + 128 * scale_width(rows, blocks);
        Self { data, scales, rows, bytes, blocks, scale_copy: ScaleCopy::Replicated }
    }

    /// Reserves shared memory for an input of a two-block product and advances `cursor`, a byte offset, past it. Each
    /// block of the cluster supplies half of the matrix, so the elements occupy `rows / 2` rows here.
    ///
    /// If `left` is set, both warp pairs share the block's own scales, with one 512-byte panel for each group of four
    /// scale blocks. Otherwise, the two warp pairs consume separate 512-byte panels of right-hand side scales, one for
    /// each half of the output columns, so each group needs two panels.
    pub(super) fn partition(cursor: &mut usize, rows: usize, bytes: usize, blocks: usize, left: bool) -> Self {
        let data = *cursor;
        let scales = data + rows / 2 * bytes;
        *cursor = scales + 128 * scale_width(if left { 128 } else { 256 }, blocks);
        let scale_copy = if left { ScaleCopy::Replicated } else { ScaleCopy::ColumnHalves };
        Self { data, scales, rows, bytes, blocks, scale_copy }
    }

    /// Returns whether the matrix uses `NVFP4` with two elements per byte. A signed scale covers eight packed bytes in
    /// `NVFP4`, compared with 32 bytes in `MXFP8`.
    pub(super) fn packed(self) -> bool {
        self.blocks * 8 == self.bytes
    }

    /// Returns the byte offset of the part of the matrix that this block stores in shared memory.
    pub(super) fn data(self) -> usize {
        self.data
    }

    /// Returns the byte offset of the scale groups in shared memory.
    pub(super) fn scales(self) -> usize {
        self.scales
    }

    /// Returns whether the two warp pairs consume the scales of different halves of the output columns. This only holds
    /// for the right-hand side input of a two-block product.
    pub(super) fn column_halves(self) -> bool {
        matches!(self.scale_copy, ScaleCopy::ColumnHalves)
    }

    /// Returns the number of logical rows across all participating blocks.
    pub(super) fn rows(self) -> usize {
        self.rows
    }

    /// Returns the number of bytes per row along the contraction, with two elements per byte for `NVFP4`.
    pub(super) fn bytes(self) -> usize {
        self.bytes
    }

    /// Returns the number of scales per logical row.
    pub(super) fn blocks(self) -> usize {
        self.blocks
    }
}

/// One block-scaled product of the loop, which is either a projection or the update. [`ScaledProducts::new`] builds it,
/// and [`Lowering::issue_scaled_products`] reads it to pack, copy and issue. The right-hand side input always comes
/// from a pair of staged tiles, one with elements and one with scales.
struct Product {
    /// Left-hand side input with 128 rows. For a projection this is an invariant input, with offsets relative to the
    /// shared memory allocation. For the update it is the quantized result of the row computation, with offsets
    /// relative to the packed slot.
    left: Tile,

    /// Changing right-hand side input. Its scales are always in the packed slot. Its elements are in the packed slot,
    /// or in the original copy slot if they have native cells.
    right: Tile,

    /// Native cells of the right-hand side input in the original copy slot, which spare the elements from packing.
    layout: Option<TileLayout>,

    /// Byte offsets of the elements and the scales of the right-hand side input in the copy slot before packing.
    source: [usize; 2],

    /// Storage type of the elements of both matrices, which is `U8` for `NVFP4` and `F8E4M3FN` for `MXFP8`.
    data_type: DataType,
}

/// Tensor memory columns of all block scales of a product pipeline. The invariant left-hand side scales of the
/// projections come first. Two alternating slots follow, each with the right-hand side scales of the projections
/// and the scales of both update inputs. Placement builds the layout to reserve the columns, and
/// [`Lowering::issue_scaled_products`] reads it to address them. Columns are relative to the first
/// column after the two intermediate slots of the pipeline.
///
/// The following layout has 96 columns. Projection A contracts 256 `NVFP4` elements and has 16 scales per row.
/// Projection B contracts 256 `MXFP8` elements and has 8 scales per row. The update has 256 output columns.
/// A group of four scales takes 4 columns for up to 128 rows and 8 columns for 256 rows.
///
/// ```text
///   0       16    24      40    48       52        60      76    84       88        96
///   ┌───────┬─────┬───────┬─────┬────────┬─────────┬───────┬─────┬────────┬─────────┐
///   │   A   │  B  │   A   │  B  │ update │ update  │   A   │  B  │ update │ update  │
///   │ left  │left │ right │right│  left  │  right  │ right │right│  left  │  right  │
///   └───────┴─────┴───────┴─────┴────────┴─────────┴───────┴─────┴────────┴─────────┘
///      invariant                slot 0                           slot 1
/// ```
#[derive(Copy, Clone)]
pub(super) struct ScaleLayout {
    /// Number of columns with the left-hand side scales of all projections. The right-hand side scales in each slot
    /// take the same number of columns, because neither input of a projection exceeds 128 rows.
    invariant: usize,

    /// Number of columns in each alternating slot, which is also the distance between the two slots.
    stride: usize,
}

impl ScaleLayout {
    /// Creates the layout for projections whose left-hand side scales take `invariant` columns in total and for a
    /// block-scaled update with `channels` output columns. Pass zero for `channels` if there is no update or if it is
    /// an ordinary product. The update contracts 32 or 64 `MXFP8` elements, so each row needs only one group of four
    /// scales.
    pub(super) fn new(invariant: usize, channels: usize) -> Self {
        let update = if channels == 0 { 0 } else { scale_width(128, 1) + scale_width(channels, 1) };
        Self { invariant, stride: invariant + update }
    }

    /// Returns the total number of columns occupied by the invariant range and the two slots.
    pub(super) fn columns(self) -> usize {
        self.invariant + 2 * self.stride
    }
}

/// The block-scaled products of one loop in a product pipeline and the storage of their inputs. This includes the
/// invariant inputs and the scratch for two alternating sets of changing matrices and their scales. The module
/// documentation illustrates the shared memory layout.
///
/// The product pipeline builds one instance per block-scaled loop during planning and uses it to size the shared memory
/// allocation. The emission functions of this module read it for every offset.
pub(super) struct ScaledProducts {
    /// Tensor memory columns of the scales, shared by placement and the tensor issuer.
    scales: ScaleLayout,

    /// Parameter windows with the elements and the scales of each invariant left-hand side input, in the order of
    /// [`Self::projections`].
    inputs: Vec<[Input; 2]>,

    /// One or two independent products that publish their rows together.
    projections: Vec<Product>,

    /// Block-scaled product that accumulates the transformed rows. `None` if the loop has no update or if the update is
    /// an ordinary product.
    update: Option<Product>,

    /// Byte offset of the first packed slot in the shared memory allocation of the pipeline. The copy ring, the
    /// completion barriers and the invariant inputs precede it.
    start: usize,

    /// Bytes per packed slot, which is also the distance between the two slots.
    stride: usize,
}

impl ScaledProducts {
    /// Plans the storage of the block-scaled products in the loop `id`, or returns `None` if one of their inputs does
    /// not have the required form. The product pipeline then declines this schedule and the ordinary plan remains.
    ///
    /// The plan requires exactly two copy slots. The wait for an input slot then also orders the previous use of the
    /// corresponding packed matrices. Every left-hand side input of a projection must match [`Input::new`], and every
    /// right-hand side input must come from a pair of staged tiles. An `F8E4M3FN` right-hand side input must transpose
    /// a staged matrix or restore its native cells. Packed `NVFP4` already has the required orientation.
    ///
    /// # Parameters
    ///
    ///   - `pair`: Products of the loop and their tensor memory placement, which must include the block scales.
    ///   - `copies`: Copy pipeline that stages the tiles of the loop and determines their offsets in a copy slot.
    ///   - `matrix`: Matrix plan that records which staged tiles have a native layout.
    pub(super) fn new<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        id: InstructionId,
        pair: Pair,
        copies: &Pipeline,
        matrix: &MatrixPlan,
    ) -> Option<Self> {
        if copies.stages() != 2 {
            return None;
        }

        let entry = kernel.definition().body().entry_region_ref();
        let instruction = &entry.instructions()[id.index()];
        let body = entry.with_id(instruction.regions()[1]).ok()?;
        let input = |atom| Input::new(kernel, id, atom);

        let mut inputs = Vec::new();
        let mut projections = Vec::new();
        let mut update = None;

        // An ordinary update reuses the projection's tensor memory slot for its left-hand side input and reads its
        // right-hand side tile directly, so neither input needs packing here.
        let scaled_update = pair.update().filter(|&id| matrix.ordinary_input_type(id).is_none());

        let scales = scale_barriers(scaled_update.is_some()).len();
        let barriers = barrier_bytes(copies.stages(), copies.slot_bytes(), copies.payload_bytes(), scales);
        let mut start = barriers.end.next_multiple_of(256);
        let mut stride = 0;
        for id in pair.first().into_iter().chain(pair.additional()).chain(scaled_update) {
            let atoms = body.instructions()[id.index()].inputs();
            let array = |atom: AtomId| body.atoms()[atom.index()].r#type().as_array_type().ok().cloned();
            let data_type = array(atoms[0])?.data_type();
            let bytes = array(atoms[0])?.static_dimensions()?[1];
            let blocks = array(atoms[2])?.static_dimensions()?[1];
            let rows = array(atoms[3])?.static_dimensions()?[0];
            let layout = matrix.product_tile(id);
            let right = if let Some(layout) = layout {
                layout.source()
            } else if data_type == DataType::U8 {
                ValueId::new(body.id(), atoms[1])
            } else {
                ValueId::new(body.id(), transpose_input(body, atoms[1])?)
            };

            // A swizzled update can stage only its own output columns. The scale packer requires the full input in
            // contiguous rows or in the explicit cell layout, even if both products read the same tile.
            if copies.loads().iter().any(|load| load.output() == right && load.matrix().is_some()) {
                return None;
            }

            let source = [copies.load_offset(right)?, copies.load_offset(ValueId::new(body.id(), atoms[3]))?];
            let right = Tile::reserve(&mut stride, rows, bytes, blocks, layout.map(|_| source[0]));
            if Some(id) == pair.update() {
                let left = Tile::reserve(&mut stride, 128, bytes, blocks, None);
                update = Some(Product { left, right, layout, source, data_type });
            } else {
                inputs.push([input(atoms[0])?, input(atoms[2])?]);
                let left = Tile::reserve(&mut start, 128, bytes, blocks, None);
                projections.push(Product { left, right, layout, source, data_type });
            }
        }

        Some(Self { scales: pair.scale_layout()?, inputs, projections, update, start, stride })
    }

    /// Returns the indices of the entry region instructions that load the invariant inputs. Packing replaces these
    /// parameter reads and the corresponding loop inputs, so the caller must not emit them.
    pub(super) fn reads(&self) -> impl Iterator<Item = usize> + '_ {
        self.inputs.iter().flatten().map(|input| input.read)
    }

    /// Returns whether a packed invariant input supplies the loop input at `position`.
    pub(super) fn captures(&self, position: usize) -> bool {
        self.inputs.iter().flatten().any(|input| input.position == position)
    }

    /// Returns whether the loop has a block-scaled update, which needs quantized rows and a separate transfer of its
    /// scales. Returns `false` for an ordinary update.
    pub(super) fn has_update(&self) -> bool {
        self.update.is_some()
    }

    /// Returns the indices of the completion barriers for scale copies in the array of eight-byte barriers that follows
    /// the copy ring. The first covers the scales of the projections. The second exists only for a block-scaled update.
    pub(super) fn barriers(&self) -> Range<usize> {
        scale_barriers(self.update.is_some())
    }

    /// Returns the total shared memory footprint of the loop in bytes, including the copy ring and the barriers.
    pub(super) fn bytes(&self) -> usize {
        self.start + 2 * self.stride
    }
}

impl<'c, 't> Lowering<'c, 't> {
    /// Packs the elements and the scales of every invariant left-hand side input from global to shared memory. All four
    /// computation warps must call this function once, before the caller publishes the initialized barriers of the
    /// loop. The fence and the block barrier of that step also publish the packed inputs.
    ///
    /// # Parameters
    ///
    ///   - `shared`: Byte address of the shared memory allocation of the pipeline.
    ///   - `values`: Lowered entry region values, which supply the parameter windows.
    pub(super) fn pack_scaled_inputs(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        scaled: &ScaledProducts,
        shared: KernelValue<'c, 't>,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        for ([data, scales], product) in scaled.inputs.iter().zip(&scaled.projections) {
            let left = product.left;
            let destination = self.add_offset(block, shared, left.data)?;
            let scale_destination = self.add_offset(block, shared, left.scales)?;
            self.pack_scaled(
                block,
                [
                    Source::Global(values[data.parameter.index()].as_ref().unwrap().reference()),
                    Source::Global(values[scales.parameter.index()].as_ref().unwrap().reference()),
                ],
                (Some(destination), scale_destination),
                128,
                left.bytes,
                product.data_type == DataType::U8,
            )?;
        }
        Ok(())
    }

    /// Encodes the current computation thread's row of the update's left-hand side input as `MXFP8` and stores its
    /// elements and scales in the packed slot of `iteration`. Each computation thread owns a complete row, including
    /// all of its blocks of 32 elements, so the encoding needs no other thread.
    ///
    /// `values` is a vector with the `F32` values of the row, and `shared` is the byte address of the pipeline's shared
    /// memory allocation. The loop must have a block-scaled update. The caller must have waited for the previous update
    /// that read the same slot. The function ends with a fence for the asynchronous proxy, and the caller must publish
    /// the rows to the matrix warp afterwards.
    pub(super) fn encode_product_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        scaled: &ScaledProducts,
        shared: KernelValue<'c, 't>,
        iteration: KernelValue<'c, 't>,
        values: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let left = scaled.update.as_ref().unwrap().left;
        let base = self.add_offset(block, shared, scaled.start)?;
        let slot = self.product_slot(block, base, iteration, 2, scaled.stride)?;
        let data = self.add_offset(block, slot, left.data)?;
        let scales = self.add_offset(block, slot, left.scales)?;
        let (codes, word) = self.quantize_mxfp8_row(block, values, left.bytes)?;
        self.store_scaled_row(block, codes, word, data, scales, left.bytes)?;
        self.fence_async_shared(block)
    }

    /// Emits a step of the matrix warp, which issues either the projections or the block-scaled update of `iteration`.
    ///
    /// In a projection step, the whole warp first packs the right-hand side inputs of the projections and of the update
    /// from the copy slot, because the update reads the same packed slot later. In both steps, the tensor issuer then
    /// copies all scales as one group, waits for that group, issues the products and commits them to `completion`. The
    /// first projection step also copies the invariant left-hand side scales, which stay in tensor memory afterwards.
    ///
    /// All 32 threads of the matrix warp must call this function. The caller must have acquired the copy slot for a
    /// projection step, and the published rows for an update step. The regular projection and release signals cover the
    /// packed inputs as well, so they need no barriers of their own.
    ///
    /// # Parameters
    ///
    ///   - `shared`: Byte address of the shared memory allocation of the pipeline.
    ///   - `raw`: Byte address of the copy slot of `iteration`.
    ///   - `tensor`: Address of the first tensor memory column of the [`ScaleLayout`].
    ///   - `destination`: Address of the first tensor memory column of the output. Several projections write
    ///     consecutive column ranges.
    ///   - `barriers`: Byte address of the barrier array of the loop.
    ///   - `completion`: Pointer to the barrier that the products signal when they finish.
    ///   - `iteration`: Zero-based iteration, which selects the slots and the phase of the scale barrier.
    ///   - `project`: Whether to issue the projections, which overwrite their output. The update adds to its output.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn issue_scaled_products(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        scaled: &ScaledProducts,
        shared: KernelValue<'c, 't>,
        raw: KernelValue<'c, 't>,
        tensor: KernelValue<'c, 't>,
        destination: KernelValue<'c, 't>,
        barriers: KernelValue<'c, 't>,
        completion: KernelValue<'c, 't>,
        iteration: KernelValue<'c, 't>,
        project: bool,
    ) -> Result<(), Error> {
        let base = self.add_offset(block, shared, scaled.start)?;
        let slot = self.product_slot(block, base, iteration, 2, scaled.stride)?;
        let lanes = self.integer(block, 32, u64::from(u32::MAX))?;
        if project {
            for product in scaled.projections.iter().chain(&scaled.update) {
                let right = product.right;
                let data = self.add_offset(block, raw, product.source[0])?;
                let scales = self.add_offset(block, raw, product.source[1])?;
                let destination =
                    if product.layout.is_none() { Some(self.add_offset(block, slot, right.data)?) } else { None };
                let scale_destination = self.add_offset(block, slot, right.scales)?;
                self.pack_scaled(
                    block,
                    [Source::Shared(data), Source::Shared(scales)],
                    (destination, scale_destination),
                    right.rows,
                    right.bytes,
                    product.data_type == DataType::U8,
                )?;
            }

            // Order the packed writes of all 32 threads before the tensor issuer starts copies and products that read
            // them.
            self.fence_async_shared(block)?;
            block.append_operation(nvvm::bar_warp_sync(&[lanes], &[], &[], false, self.location)?)?;
        }

        self.when_product_issuer(block, |body| {
            let products = if project { &scaled.projections[..] } else { scaled.update.as_slice() };
            let zero = self.integer(body, 32, 0)?;
            let first =
                append(body, arith::cmpi(iteration, zero, arith::IntegerComparisonPredicate::Equal, self.location)?)?;
            let pointer = self.mlir_context.llvm_pointer_type(6)?;

            let scales = scaled.scales;
            let changing = self.add_offset(body, tensor, scales.invariant)?;
            let changing = self.product_slot(body, changing, iteration, 2, scales.stride)?;
            let mut descriptors = Vec::new();
            let mut offset = 0;
            for product in products {
                let width = scale_width(product.left.rows, product.left.blocks);
                let (left, right) = if project {
                    let start = offset;
                    offset += width;
                    (self.add_offset(body, tensor, start)?, self.add_offset(body, changing, start)?)
                } else {
                    let left = self.add_offset(body, changing, scales.invariant)?;
                    (left, self.add_offset(body, left, width)?)
                };
                let left = append(body, llvm::inttoptr(left, pointer, self.location)?)?;
                let right = append(body, llvm::inttoptr(right, pointer, self.location)?)?;
                let base = if project { shared } else { slot };
                let copy = |block: &mut DetachedBlock<'c, 't>, tile: Tile, base, target| {
                    let descriptor = self.scaled_descriptor(block, base, tile.scales, SCALE_DESCRIPTOR)?;
                    self.tmem_copy_scales(block, descriptor, target, tile.rows, tile.blocks, tile.scale_copy)
                };
                if project {
                    self.when(body, first, |block| copy(block, product.left, base, left))?;
                } else {
                    copy(body, product.left, base, left)?;
                }
                copy(body, product.right, slot, right)?;
                let fields = matrix_descriptor(product.left.bytes, 32);
                let left_descriptor = self.scaled_descriptor(body, base, product.left.data, fields)?;
                let (base, fields) = product.layout.map_or((slot, fields), |layout| (raw, layout.descriptor()));
                let right_descriptor = self.scaled_descriptor(body, base, product.right.data(), fields)?;
                descriptors.push((left_descriptor, right_descriptor, [left, right]));
            }

            // The products must not start before their scales arrive. Each of the two scale barriers completes once per
            // iteration, so the parity of the iteration is the phase to wait for.
            let offset = (scaled.barriers().start + usize::from(!project)) * 8;
            let barrier = self.add_offset(body, barriers, offset)?;
            let barrier = self.shared_pointer_at(body, barrier)?;
            self.commit_product(body, barrier)?;
            let one = self.integer(body, 32, 1)?;
            let phase = append(body, arith::andi(iteration, one, self.location)?)?;
            self.await_transfer(body, barrier, phase)?;
            self.tmem_fence(body, nvvm::Tcgen05FenceKind::After)?;
            for (index, (product, (left, right, scales))) in products.iter().zip(descriptors).enumerate() {
                let output = self.add_offset(body, destination, index * product.right.rows)?;
                let output = append(body, llvm::inttoptr(output, pointer, self.location)?)?;
                self.tmem_issue(
                    body,
                    ProductInput::Shared { descriptor: left, rows: 128 },
                    right,
                    output,
                    product.layout,
                    [product.data_type; 2],
                    DataType::F32,
                    product.left.bytes,
                    product.right.rows,
                    (!project).into(),
                    Some(ProductScales::new(
                        scales,
                        if product.data_type == DataType::U8 { DataType::F8E4M3FN } else { DataType::F8E8M0FNU },
                        ScaleCopy::Replicated,
                        [product.right.rows, product.left.blocks],
                    )),
                )?;
            }

            self.commit_product(body, completion)
        })?;

        block.append_operation(nvvm::bar_warp_sync(&[lanes], &[], &[], false, self.location)?)?;

        Ok(())
    }

    /// Issues the copies of one input's scale groups to tensor memory for a two-block product. The caller must commit
    /// the copies and wait for them before issuing the product.
    ///
    /// `source` is the byte address of the scale groups in shared memory, and `destination` is the address of their
    /// first tensor memory column. A warp pair consumes the scales of at most 128 output columns, so even a product
    /// with 256 output columns only needs the width of 128 rows. Both pairs use the same tensor memory addresses.
    pub(super) fn copy_split_product_scales(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: KernelValue<'c, 't>,
        destination: KernelValue<'c, 't>,
        tile: Tile,
    ) -> Result<(), Error> {
        debug_assert!(self.pair_rank.is_some());
        let source = self.product_address(block, source)?;
        let descriptor = self.tmem_descriptor_at(block, source, SCALE_DESCRIPTOR)?;
        let destination = self.tmem_address(block, destination, 0)?;
        self.tmem_copy_scales(block, descriptor, destination, 128, tile.blocks, tile.scale_copy)
    }

    /// Issues a two-block product with 128 rows. Each block supplies 64 rows of the left-hand side matrix and half of
    /// the right-hand side matrix. One native instruction consumes 32 bytes per row in both formats, so the function
    /// issues `bytes / 32` of them.
    ///
    /// The scale copies must have completed. The caller must commit the product to a completion barrier.
    ///
    /// # Parameters
    ///
    ///   - `inputs`: Byte addresses of the packed left-hand side and right-hand side matrices in shared memory.
    ///   - `scales`: Addresses of the first tensor memory columns of the corresponding scales.
    ///   - `destination`: Address of the first tensor memory column of the output.
    ///   - `bytes`: Bytes per matrix row along the contraction.
    ///   - `columns`: Number of output columns, which must be 128 or 256.
    ///   - `packed`: Whether the matrices use `NVFP4`. Otherwise, they use `MXFP8`.
    ///   - `accumulate`: Whether the product adds to the output instead of overwriting it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn issue_scaled_split_product(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        inputs: [KernelValue<'c, 't>; 2],
        scales: [KernelValue<'c, 't>; 2],
        destination: KernelValue<'c, 't>,
        bytes: usize,
        columns: usize,
        packed: bool,
        accumulate: bool,
    ) -> Result<(), Error> {
        debug_assert!(self.pair_rank.is_some() && matches!(columns, 128 | 256));
        let fields = matrix_descriptor(bytes, 32);
        let left = self.product_address(block, inputs[0])?;
        let right = self.product_address(block, inputs[1])?;
        let descriptor = self.tmem_descriptor_at(block, left, fields)?;
        let left = ProductInput::Shared { descriptor, rows: 64 };
        let right = self.tmem_descriptor_at(block, right, fields)?;
        let destination = self.tmem_address(block, destination, 0)?;
        let scales = [self.tmem_address(block, scales[0], 0)?, self.tmem_address(block, scales[1], 0)?];
        let (scale_type, group) = if packed { (DataType::F8E4M3FN, 8) } else { (DataType::F8E8M0FNU, 32) };
        let scales = ProductScales::new(scales, scale_type, ScaleCopy::Replicated, [columns, bytes / group]);
        let data_type = if packed { DataType::U8 } else { DataType::F8E4M3FN };
        self.tmem_issue(
            block,
            left,
            right,
            destination,
            None,
            [data_type; 2],
            DataType::F32,
            bytes,
            columns,
            accumulate.into(),
            Some(scales),
        )
    }

    /// Returns the native descriptor of a matrix or a scale group in shared memory. `base` is the byte address of a
    /// slot or of the whole allocation, `offset` is a fixed byte offset from it, and `fields` holds the descriptor bits
    /// for the layout (e.g., [`SCALE_DESCRIPTOR`]).
    fn scaled_descriptor(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        base: KernelValue<'c, 't>,
        offset: usize,
        fields: u64,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let address = self.add_offset(block, base, offset)?;
        self.tmem_descriptor_at(block, address, fields)
    }
}

/// Returns the indices of the completion barriers for scale copies, which follow the barriers of a product loop
/// with two copy slots. There are two if `update` is set (i.e., the update is block-scaled) and one otherwise. The
/// projections and the delayed update need separate barriers so that each barrier advances its own parity once per
/// input iteration.
fn scale_barriers(update: bool) -> Range<usize> {
    let first = ProductBarrier::count(2);
    first..first + 1 + usize::from(update)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::ArrayType;
    use ryft_kernels::KernelSchedule;
    use ryft_macros::kernel;
    use ryft_mlir::{Attribute, Context, Operation, Type, Value};

    use crate::kernels::gpu::authoring::tmem_scaled_matmul;
    use crate::kernels::gpu::lowering::Plan;
    use crate::kernels::gpu::lowering::pipeline::{capture_starts, plan_product_loop};
    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, integer_constant, loop_id, lowering, producer, scaled_projection_definition,
    };
    use crate::kernels::gpu::scheduling::LoopSchedule;
    use crate::kernels::gpu::tests::operations;
    use crate::kernels::gpu::{Compiler, GpuOperation, Launch, Mma, Options, Target};

    use super::*;

    #[test]
    fn test_scaled_products_new() {
        let definition = scaled_projection_definition::<0>();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert!(plan.pairs_products());

        let id = loop_id(&definition);
        let pair = plan.matrix.pair(&kernel, id).unwrap();
        let entry = definition.body().entry_region_ref();
        let starts = capture_starts(entry, None);
        let copies = plan_product_loop(&kernel, id, 2, &starts, &[], false).unwrap();
        let scaled = ScaledProducts::new(&kernel, id, pair, &copies, &plan.matrix).unwrap();

        // Only the invariant matrix and its scales replace reads and loop captures.
        assert_eq!(scaled.reads().collect::<Vec<_>>(), [0, 1]);
        let inputs = entry.instructions()[id.index()].inputs();
        let captures = (0..inputs.len()).filter(|&position| scaled.captures(position)).map(|position| inputs[position]);
        let reads = scaled.reads().map(|read| entry.instructions()[read].outputs()[0]);
        assert_eq!(captures.collect::<Vec<_>>(), reads.collect::<Vec<_>>());

        // The update reads its 8 KiB matrix from the copy slot. Only its scales need separate storage.
        let update = scaled.update.as_ref().unwrap();
        assert_eq!(update.right.data(), update.source[0]);
        assert_eq!(scaled.stride, 32 * 32 + 128 * 32 + (128 + 256 + 128) * 4);
        assert_eq!(scaled.barriers(), 9..11);
        assert!(plan.shared_memory.bytes <= 40 * 1024);

        // A third copy slot would allow a packed slot to be overwritten before its previous use finishes.
        let copies = plan_product_loop(&kernel, id, 3, &starts, &[], false).unwrap();
        assert!(ScaledProducts::new(&kernel, id, pair, &copies, &plan.matrix).is_none());

        // If the second slot cannot fit, the ordinary plan must remain available.
        let ordinary = options.clone().with_loop_schedule(LoopSchedule::Ordinary);
        let mut fallback = Plan::new(&kernel, &target, &ordinary, &schedule).unwrap();
        fallback.plan_product_pipeline(&kernel, plan.shared_memory.bytes - 1, &options).unwrap();
        assert!(!fallback.pairs_products());
        assert_eq!(
            fallback.product_fallback.map(|(_, reason)| reason),
            Some("the complete copy ring exceeds the shared memory budget"),
        );
    }

    #[test]
    fn test_scaled_products_new_shared_update_tile() {
        /// Reuses the same tile in a block-scaled projection and an ordinary product that requires a different layout.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn project(
            #[input(data_type = F8E4M3FN, rank = 2)] left: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] left_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right: &Array,
            #[input(data_type = F8E8M0FNU, rank = 2)] right_scales: &Array,
            #[output(data_type = F32, shape = [128, 256])] output: &mut Array,
        ) {
            let matrix = left.load();
            let scales = left_scales.load();
            let rows = right.tiles([64, 256]).pad(0);
            let blocks = right_scales.tiles([64, 8]).pad(1);
            let mut sum = zeros::<f32>([128, 256]);

            for index in 0..2 {
                let tile = rows.load([index, 0]);
                let projected = tmem_scaled_matmul(matrix, tile.transpose([1, 0]), scales, blocks.load([index, 0]));
                let weights = projected.maximum(-448.0).minimum(448.0) as f8e4m3fn;
                sum += weights.dot::<f32>(tile);
            }

            output.store(sum);
        }

        let elements = ArrayType::new_static(DataType::F8E4M3FN, [128, 256]);
        let scales = ArrayType::new_static(DataType::F8E8M0FNU, [128, 8]);
        let definition = project::definition(&elements, &scales, &elements, &scales).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());

        // The update needs a swizzled tile, while the projection reads complete contiguous rows.
        let result = Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause);
        assert!(matches!(
            result,
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "ordinary `F8E4M3FN` products require a split-product schedule or a block-scaled \
                              projection (requires compatible block-scaled inputs, scales and matrix layouts)",
        ));
    }

    #[test]
    fn test_lowering_encode_product_row() {
        let definition = scaled_projection_definition::<1>();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());

        // Each lane encodes one row in pairs. The update must retain its row scale across encoding.
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        let pair = plan.matrix.pair(&kernel, loop_id(&definition)).unwrap();
        assert!(pair.scale().is_some());
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let conversions = operations(&module)
            .into_iter()
            .filter(|operation| {
                operation.name().as_str() == Ok("llvm.call_intrinsic")
                    && operation.string_attribute("intrin").unwrap().string().as_str()
                        == Ok("llvm.nvvm.ff.to.e4m3x2.rn")
            })
            .map(|operation| integer_constant(operation.operand_value(2).unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(conversions, [0; 16]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_issue_scaled_products_with_ordinary_update() {
        /// Partition only the columns of the sum. Both blocks need the complete projection and its row factors.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn project(
            #[input(data_type = U8, rank = 2)] left: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] left_scales: &Array,
            #[input(data_type = U8, rank = 2)] right: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] right_scales: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] values: &Array,
            #[output(data_type = BF16, shape = [128, 512])] output: &mut Array,
        ) {
            let matrix = left.load();
            let scales = left_scales.load();
            let rows = right.tiles([64, 256]).pad(0);
            let blocks = right_scales.tiles([64, 32]).pad(1);
            let tiles = values.tiles([64, 512]).pad(0.0);
            let mut divisor = zeros::<f32>([128, 1]);
            let mut total = zeros::<f32>([128, 512]);
            for index in 0..3 {
                let projection = tmem_scaled_matmul(matrix, rows.load([index, 0]), scales, blocks.load([index, 0]));
                let factor = projection.max_keep_dims([1]);
                let coefficients = projection.maximum(-448.0).minimum(448.0) as f8e4m3fn;
                divisor = divisor * factor + projection.sum_keep_dims([1]);
                total = total * factor + coefficients.dot::<f32>(tiles.load([index, 0]));
            }
            output.store(((total / divisor) * 0.25) as bf16);
        }

        let definition = project::definition(
            &ArrayType::new_static(DataType::U8, [128, 256]),
            &ArrayType::new_static(DataType::F8E4M3FN, [128, 32]),
            &ArrayType::new_static(DataType::U8, [192, 256]),
            &ArrayType::new_static(DataType::F8E4M3FN, [192, 32]),
            &ArrayType::new_static(DataType::F8E4M3FN, [192, 512]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert!(plan.pairs_products());
        assert_eq!(plan.channel_groups, Some((2, 256)));

        // The update reads four packed elements per tensor memory column without a second set of block scales.
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let intrinsics = operations(&module)
            .into_iter()
            .filter(|operation| operation.name().as_str() == Ok("llvm.call_intrinsic"))
            .collect::<Vec<_>>();
        let count = |name: &str| {
            intrinsics
                .iter()
                .filter(|op| op.string_attribute("intrin").unwrap().string().as_str() == Ok(name))
                .count()
        };
        assert_eq!(count("llvm.nvvm.tcgen05.mma.shared.mxf4nvf4.block_scale.block16"), 8);
        assert_eq!(count("llvm.nvvm.ff.to.e4m3x2.rn"), 32);
        assert_eq!(count("llvm.nvvm.tcgen05.mma.tensor"), 2);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_copy_split_product_scales() {
        let context = Context::new();
        let mut block = context.block(&[(context.index_type().as_ref(), context.unknown_location())]);
        let thread = block.argument(0).unwrap().as_ref();
        let mut lowering = lowering(&context, thread, thread);
        lowering.pair_rank = Some(thread);
        let base = lowering.integer(&mut block, 32, 0).unwrap();
        let mut cursor = 0;
        let tile = Tile::partition(&mut cursor, 128, 256, 8, false);
        lowering.copy_split_product_scales(&mut block, base, base, tile).unwrap();

        // Both halves use the same columns. Warps 0 and 1 read the first half and warps 2 and 3 the second.
        let shape = context.nvvm_tcgen05_cp_shape_attribute(nvvm::Tcgen05CpShape::Shape64x128b).unwrap();
        let multicast = context.nvvm_tcgen05_cp_multicast_attribute(nvvm::Tcgen05CpMulticast::Warpx20123).unwrap();
        let mut columns = Vec::new();
        for operation in block.operations().unwrap().map(Result::unwrap) {
            if operation.name().as_str() == Ok("nvvm.tcgen05.cp") {
                assert_eq!(operation.attribute("shape").unwrap(), Some(shape.as_ref()));
                assert_eq!(operation.attribute("multicast").unwrap(), Some(multicast.as_ref()));
                let destination = producer(operation.operand_value(0).unwrap());
                let address = producer(destination.operand_value(0).unwrap());
                columns.push(integer_constant(address.operand_value(1).unwrap()));
            }
        }
        assert_eq!(columns, [0, 4]);
    }

    #[test]
    fn test_lowering_issue_scaled_split_product() {
        let context = Context::new();
        for (packed, columns, descriptor, offsets) in
            [(false, 128, 0x28a0_0010, [4, 4]), (true, 256, 0x0840_0480, [20, 20])]
        {
            let mut block = context.block(&[(context.index_type().as_ref(), context.unknown_location())]);
            let thread = block.argument(0).unwrap().as_ref();
            let mut lowering = lowering(&context, thread, thread);
            lowering.pair_rank = Some(thread);
            let base = lowering.integer(&mut block, 32, 0).unwrap();
            lowering
                .issue_scaled_split_product(&mut block, [base; 2], [base; 2], base, 256, columns, packed, false)
                .unwrap();

            // The sixth issue selects the second byte of the next MXFP8 group or the sixth full NVFP4 group.
            let issues = block
                .operations()
                .unwrap()
                .map(Result::unwrap)
                .filter(|operation| operation.name().as_str() == Ok("llvm.call_intrinsic"))
                .collect::<Vec<_>>();
            assert_eq!(issues.len(), 8);
            let issue = issues[5];
            assert_eq!(integer_constant(issue.operand_value(3).unwrap()), descriptor);
            assert_eq!(integer_constant(issue.operand_value(7).unwrap()), 2);
            let scales = [5, 6].map(|index| producer(issue.operand_value(index).unwrap()));
            let addresses = scales.map(|scale| producer(scale.operand_value(0).unwrap()));
            assert_eq!(addresses.map(|address| integer_constant(address.operand_value(1).unwrap())), offsets);
        }
    }

    #[test]
    fn test_scale_barriers() {
        assert_eq!(scale_barriers(false), 9..10);
    }
}
