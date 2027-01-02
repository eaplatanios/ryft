//! Proves which tile loads of a loop can be issued ahead of the iterations that consume them and plans the copy ring.
//!
//! A tile that is copied from global memory only when an iteration needs it makes that iteration wait for the whole
//! transfer. A copy pipeline issues the copy for a later iteration while the current one computes. This is only sound
//! if the compiler can compute the address of the future tile and knows that no iteration in between can change its
//! contents. This module proves both facts and describes the result as a [`Pipeline`].
//!
//! During planning, [`plan_loop`] analyzes ordinary loops for [`Plan`]. [`plan_product_loop`] serves the product
//! pipeline in `products.rs` and [`plan_reducing_loop`] serves the two-block schedules in `dual/`. All three share the
//! proof in `plan_copies`. During emission, the [`Lowering`] functions at the end of this module recompute each proven
//! address for a future counter and issue the copies. The warmup, the waits and the drain of ordinary loops live in
//! [`memory`](crate::kernels::gpu::lowering::memory).
//!
//! # Timeline of an Ordinary Loop
//!
//! The tile of counter value `i` always occupies slot `i % stages`. With three stages and counter values 0 to 4,
//! the copies and reads of one load proceed as follows, from top to bottom.
//!
//! ```text
//! ┌────────────────────┬─────────────────────┬─────────────────────┬─────────────────────┐
//! │ Step               │ Slot 0              │ Slot 1              │ Slot 2              │
//! ├────────────────────┼─────────────────────┼─────────────────────┼─────────────────────┤
//! │ warmup, distance 0 │ issue tile 0        │                     │                     │
//! │ warmup, distance 1 │ hold tile 0         │ issue tile 1        │                     │
//! │ iteration 0        │ wait, read tile 0   │ hold tile 1         │ issue tile 2        │
//! │ iteration 1        │ issue tile 3        │ wait, read tile 1   │ hold tile 2         │
//! │ iteration 2        │ hold tile 3         │ issue tile 4        │ wait, read tile 2   │
//! │ iteration 3        │ wait, read tile 3   │ hold tile 4         │                     │
//! │ iteration 4        │                     │ wait, read tile 4   │                     │
//! │ drain              │                     │                     │                     │
//! └────────────────────┴─────────────────────┴─────────────────────┴─────────────────────┘
//! ```
//!
//! A held slot contains an issued tile that the loop has yet to read. Even if the transfer has already finished,
//! the next copy into that slot must wait for the readers to finish. A blank cell holds no live tile.
//!
//!   1. `Lowering::begin_pipeline` initializes one transaction barrier per stage if the loop uses bulk copies.
//!   2. The warmup issues the first `stages - 1` tiles before the loop starts.
//!   3. Each iteration first issues the tile that is `stages - 1` iterations ahead, then waits for its own tile. With
//!      bulk copies, every thread waits itself. With copy groups, a block barrier publishes the tile.
//!   4. The block barriers of the body retire the readers, so the next iteration can refill the slot.
//!   5. `Lowering::end_pipeline` leaves no copy group outstanding and invalidates the transaction barriers.
//!
//! Every issue is guarded by `future < end`, where `end` includes the runtime limit. No copy starts for an iteration
//! that will not run, so iterations 3 and 4 issue nothing. With `cp.async`, they still commit an empty copy group,
//! which keeps the wait depth constant at `stages - 1`.
//!
//! In a product pipeline, the copy issuer runs its own loop over the iterations instead of a warmup. From iteration
//! `stages` onward it first waits for the release of the slot that iteration `i - stages` used. There, slots count
//! iterations from zero even if the counter starts elsewhere. The two-block schedules use only the proven windows of a
//! [`Pipeline`] and arrange their own storage and transfers.
//!
//! # Ring Layout
//!
//! An ordinary loop gives each load its own ring. A product pipeline places all tiles of an iteration in one slot,
//! followed by one 32-bit word per index table. The example shows two loads `A` and `B`, first with three stages and
//! then with two stages and two tables.
//!
//! ```text
//! ordinary loop (`plan_loop`), one buffer per load
//! ┌──────────┬──────────┬──────────┐  ┌──────────┬──────────┬──────────┐
//! │ A slot 0 │ A slot 1 │ A slot 2 │  │ B slot 0 │ B slot 1 │ B slot 2 │
//! └──────────┴──────────┴──────────┘  └──────────┴──────────┴──────────┘
//!
//! product pipeline (`plan_product_loop`), one buffer with every load in each slot
//! ┌───┬───┬─────────┬─────────┬─────────┬───┬───┬─────────┬─────────┬─────────┐
//! │ A │ B │ table 0 │ table 1 │ padding │ A │ B │ table 0 │ table 1 │ padding │
//! └───┴───┴─────────┴─────────┴─────────┴───┴───┴─────────┴─────────┴─────────┘
//! ├─────────────── slot 0 ──────────────┼─────────────── slot 1 ──────────────┤
//! ```
//!
//! # Eligibility
//!
//! A load can run ahead if all of the following hold.
//!
//!   - **Loop:** [`VerifiedKernel::loop_bounds`] recognizes the counter range. An ordinary loop also accepts a
//!     non-negative runtime start with a proven bound on the counter in the body. At least two stages remain after
//!     clipping to [`MAXIMUM_COPY_GROUPS`] and the maximum trip count. A reducing loop accepts one stage.
//!   - **Body:** The body contains no explicit asynchronous copy. An ordinary body has a single caller and can
//!     contain nested bounded loops but no other nested regions. A product body contains no nested regions.
//!   - **Publication:** A pair of blocks uses a bulk transaction per block for each slot. Both blocks wait on
//!     their own barrier. When only local arithmetic consumes the tiles, each block can advance independently until the
//!     drain. Otherwise, the blocks also meet at the barriers of the loop body, while transfers into other slots can
//!     continue. Ordinary copy groups would have to drain at every such rendezvous.
//!   - **Neighbors:** Two blocks that [run one program each](Launch::with_blocks_per_program) share a tile if its
//!     position depends neither on the last parallel axis nor on a value that the loop captures. Each block copies one
//!     half of the rows to both blocks. The loop belongs to the entry region and has a constant trip count, so both
//!     blocks reach the cluster barrier before each refill equally often.
//!   - **Source:** The reference names a kernel parameter directly, without transforms. The parameter is read-only.
//!     A product pipeline also accepts a read-write parameter whose tile it replaces in place, provided that the read
//!     precedes the store, both cover the same tile and different iterations write disjoint tiles.
//!   - **Window:** The block mapping selects a complete window for every program. The tile lies inside that window in
//!     every iteration. The exception is a masked load indexed by a table, which can also lie wholly outside the window
//!     if tiles are aligned. Such a tile is filled with its constant padding.
//!   - **Start:** Every coordinate has the form `scale * index + offset` with a known maximum, as described by
//!     [`Start`]. The [`Index`] is the counter, its quotient or masked bits, an unchanged loop input or an entry of a
//!     read-only [`IndexTable`]. A constant minus the counter or its quotient also qualifies when the largest possible
//!     subtrahend is at most that constant. A loop can also visit tiles in reverse from its own bounded, invariant
//!     limit. An ordinary loop can follow one table and a product pipeline can follow several.
//!   - **Transfer:** The tile is contiguous and aligned for a bulk copy of a multiple of 16 bytes, or its rows are
//!     aligned for transfers of 16, 8 or 4 bytes. A product pipeline requires a bulk copy or a [`MatrixCopy`] for every
//!     tile.
//!
//! In an ordinary loop, a load that fails a condition stays in its own iteration while the others run ahead. For tiles
//! with 8-bit elements, the planner records the reason as [`LoopLoad::Fallback`]. If the blocks of a cluster run
//! separate programs, it does so for all tiles. If the loop itself requests several stages or the blocks run separate
//! programs, [`Plan`] turns the failure into an error. In a product pipeline or a reducing loop, one ineligible load
//! rejects the whole schedule. See [`CopySchedule`].
//!
//! An explicit tensor memory product can also use [`MatrixCopy`] without lookahead. [`matrix_transfers`]
//! checks that each load can wait until the product and that each block can transfer its part of both matrices.
//! A [`ProductRing`](crate::kernels::gpu::lowering::products::ProductRing) runs such copies ahead of their products.
//!
//! A product pipeline can eliminate checked scalar conversions only when the full input range is valid.

use std::collections::HashMap;
use std::mem::replace;
use std::ops::Range;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayMemberType, ArrayOperation, ArrayType, Atom, AtomId,
    ComparisonDirection, Concretizable, DataType, DimensionOperation, EffectClass, Instruction, InstructionId,
    Operation, RegionRef, Typed, ValueId,
};
use ryft_kernels::{
    BoundaryPolicy, GridExecution, KernelDefinition, KernelExtension, KernelOperation, KernelParameterAccess,
    VerifiedKernel,
};
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::builtin::VectorTypeDimension;
use ryft_mlir::dialects::nvvm::CtaGroupKind;
use ryft_mlir::dialects::vector::BroadcastArguments;
use ryft_mlir::dialects::{arith, llvm, nvvm, scf, vector};
use ryft_mlir::{Attribute, Block, DetachedBlock, Type, Value};

use crate::kernels::gpu::lowering::allocations::tmem_operation;
use crate::kernels::gpu::lowering::memory::TmaLoad;
use crate::kernels::gpu::lowering::module::TmaWindow;
use crate::kernels::gpu::lowering::validation::{atom_use_counts, is_complete_window, records_trace_event};
use crate::kernels::gpu::lowering::{
    KernelValue, LoopLoad, Lowered, Lowering, Participants, Plan, Reference, append, arrays, shape,
};
use crate::kernels::gpu::operations::GpuExtension;
use crate::kernels::gpu::scheduling::single_block::MATRIX_ROWS;
use crate::kernels::gpu::synchronization::SynchronizationEvent;
use crate::kernels::gpu::tmem::TmemOperation;
use crate::kernels::gpu::{Error, Launch, MAXIMUM_COPY_GROUPS};

/// Number of 16-bit elements in one row of a 128-byte swizzle group (i.e., 64).
pub(super) const MATRIX_COLUMNS: usize = swizzle_columns(DataType::BF16);

/// Byte alignment of a swizzled matrix in shared memory.
///
/// A 128-byte swizzle repeats every eight rows, which is `8 * 128 = 1024` bytes. Hardware derives the pattern from the
/// bits of the byte address, so a matrix that starts at a multiple of 1024 begins at the first row of the pattern. This
/// keeps its base offset zero. Refer to [`MatrixCopy`] for the layout.
pub(super) const MATRIX_ALIGNMENT: usize = 1024;

/// Returns the number of elements of `data_type` in one 128-byte row of a swizzle group, which is the innermost
/// dimension of the tensor map (e.g., 64 for `BF16` and 128 for `F8E4M3FN`).
pub(super) const fn swizzle_columns(data_type: DataType) -> usize {
    128 * 8 / data_type.bit_width()
}

/// Returns the number of columns in one swizzle group of a matrix with the given number of columns.
///
/// The hardware swizzles groups of 128, 64 or 32 bytes per row. This is the widest group that divides the rows of the
/// matrix, or [`swizzle_columns`] if none does. Tensor memory products read 128-byte groups, except that a block that
/// owns half of a 128-column FP8 matrix transfers one 64-byte group per row. The matrices of a WGMMA product can be
/// narrower and use all three.
pub(super) fn panel_columns(data_type: DataType, columns: usize) -> usize {
    let widest = swizzle_columns(data_type);
    [widest, widest / 2, widest / 4]
        .into_iter()
        .find(|&group| columns.is_multiple_of(group))
        .unwrap_or(widest)
}

/// Order in which a [`MatrixCopy`] stores the elements of its tile. The variants select the [`TmaWindow`] variants of
/// the same names, which describe them.
#[derive(Copy, Clone)]
enum MatrixLayout {
    /// Swizzled groups of columns, one after the other. Tensor core instructions read this layout.
    Swizzled,

    /// Swizzled groups of columns that alternate after every eight rows.
    Interleaved,

    /// A physical row contains multiple logical rows. The transfer swizzles the same groups of columns as a contiguous
    /// matrix, with the member index varying before the physical row.
    Folded { members: usize, channels: usize },

    /// Dense rows, as in any other shared array.
    Rows,

    /// One swizzled panel per logical row. Each physical row contains several members.
    PackedRows { groups: usize, members: usize, channels: usize },
}

/// A matrix tile that a TMA copy transfers from a complete parameter into shared memory.
///
/// The rows of the tile can be strided in global memory. The tensor map gathers them, so a tile does not need to be
/// contiguous like a [bulk copy](Lowering::bulk_copy). The planners create one instance per matrix, `module.rs` builds
/// the matching tensor map on the host and [`Lowering::copy_matrix`] issues the transfer. Sibling loops can share the
/// tensor map of a parameter. A [slab](Self::slab) describes the opposite direction, in which
/// [`Lowering::store_product`] writes a part of an output tile from shared to global memory.
///
/// By default, the transfer splits the columns into groups of [`panel_columns`] and stores all rows of one group before
/// the next group. Within a group, the 16-byte sectors of each row are permuted. With the 128-byte swizzle, the sector
/// index is combined by exclusive or with the row index modulo eight.
///
/// ```text
/// shared memory order of a matrix with R rows
/// ┌──────────────────────────┬──────────────────────────┬───┐
/// │ group 0, rows 0 to R - 1 │ group 1, rows 0 to R - 1 │ ┄ │
/// └──────────────────────────┴──────────────────────────┴───┘
///
/// source sector (16 bytes) held at each byte offset of a group row
/// byte offset      0   16   32   48   64   80   96  112
/// row 0 mod 8      0    1    2    3    4    5    6    7
/// row 1 mod 8      1    0    3    2    5    4    7    6
/// row 2 mod 8      2    3    0    1    6    7    4    5
/// row 3 mod 8      3    2    1    0    7    6    5    4
/// row 4 mod 8      4    5    6    7    0    1    2    3
/// row 5 mod 8      5    4    7    6    1    0    3    2
/// row 6 mod 8      6    7    4    5    2    3    0    1
/// row 7 mod 8      7    6    5    4    3    2    1    0
/// ```
///
/// The copies of a product stream [interleave](Self::interleave) the groups after every eight rows instead. The copies
/// of [strided tiles](Self::rows) for ordinary consumers keep dense rows.
///
/// The matrix descriptors name the same swizzle, so either orientation of a product can read the same tile.
#[derive(Copy, Clone)]
pub(super) struct MatrixCopy {
    /// Entry input that owns the tensor map.
    input: ValueId,

    /// Position of that input in the kernel call.
    parameter: usize,

    /// Element type of the source matrix.
    data_type: DataType,

    /// Number of rows and columns transferred per copy, in elements.
    shape: [usize; 2],

    /// Whether every window is known to start at a multiple of eight rows of the parameter. Copies that only differ
    /// here are equal, since they can [share](Self::share) a tensor map and its buffers.
    aligned_rows: bool,

    /// Order of the elements in shared memory.
    layout: MatrixLayout,
}

impl MatrixCopy {
    /// Describes a transfer of `shape`, or returns `None` if one tensor map box cannot express it.
    ///
    /// The box has the dimensions `[groups, rows, group columns]`. It must span whole swizzle groups and a multiple of
    /// eight rows, with at most 256 positions along each of the two outer axes. The caller must check the alignment of
    /// the tile within its parameter.
    fn new(input: ValueId, parameter: usize, data_type: DataType, shape: &[usize]) -> Option<Self> {
        let &[rows, columns] = shape else { return None };
        if !matches!(data_type, DataType::F16 | DataType::BF16 | DataType::F8E4M3FN | DataType::F8E5M2) {
            return None;
        }

        let group = panel_columns(data_type, columns);
        if rows > 256 || columns / group > 256 || !rows.is_multiple_of(8) || !columns.is_multiple_of(group) {
            return None;
        }

        let layout = MatrixLayout::Swizzled;
        Some(Self { input, parameter, data_type, shape: [rows, columns], aligned_rows: false, layout })
    }

    /// Describes a copy that stores a strided tile, or one half of its rows, as dense rows.
    ///
    /// Returns `None` if one tensor map box cannot express the transfer or if its size is not a multiple of 128 bytes,
    /// since the other half would then start at an unaligned address. The `column` is the start of the tile within its
    /// window.
    fn rows<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        parameter: usize,
        tile: &[usize],
        column: &Start,
    ) -> Option<Self> {
        let &[rows, columns] = tile else { return None };
        let definition = kernel.definition();
        let source = &definition.operation().parameters()[parameter];
        let array = source.r#type();
        let data_type = array.data_type();
        let entry = definition.body().entry_region_ref();
        let matrix = Self {
            input: ValueId::new(entry.id(), entry.input_ids()[parameter]),
            parameter,
            data_type,
            shape: [rows, columns],
            aligned_rows: false,
            layout: MatrixLayout::Rows,
        };

        let group = matrix.group();
        let extents = [columns, array.static_shape()?.dimensions()[1], source.mapping().block_shape()[1]];
        (rows <= 256
            && columns / group <= 256
            && (group * (data_type.bit_width() / 8)).is_multiple_of(16)
            && matrix.bytes().is_multiple_of(128)
            && extents.iter().all(|extent| extent.is_multiple_of(group))
            && column.is_multiple_of(group))
        .then_some(matrix)
    }

    /// Describes the tile that the block mapping of a read-only entry input selects from the full parameter.
    ///
    /// Returns `None` if `input` is not an entry input, the parameter is not read-only, its mapping can select a
    /// partial tile or the shape does not fit one tensor map box. Complete tiles start at multiples of their extents,
    /// so the only remaining stride to check is the physical row pitch, which must span whole swizzle groups.
    pub(super) fn entry<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        input: ValueId,
    ) -> Option<Self> {
        let definition = kernel.definition();
        if input.region() != definition.body().entry() {
            return None;
        }

        let call = definition.operation();
        let position = source_parameter(definition, input)?;
        let parameter = call.parameters().get(position)?;
        let mapping = parameter.mapping();
        let array = parameter.r#type();
        let matrix = Self::new(input, position, array.data_type(), mapping.block_shape())?;
        let shape = array.static_shape()?;
        if parameter.access() != KernelParameterAccess::ReadOnly
            || !mapping.has_complete_tiles(call.grid(), shape.dimensions())
            || !shape.dimensions()[1].is_multiple_of(panel_columns(matrix.data_type, matrix.shape[1]))
        {
            return None;
        }

        Some(matrix)
    }

    /// Describes this block's part of a tile load from a complete read-only parameter window. The grid mapping,
    /// the start within the window and the split between blocks must all preserve whole swizzle groups.
    pub(super) fn tile<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        id: InstructionId,
        starts: &[Option<Start>],
        axis: usize,
        blocks: usize,
    ) -> Option<Self> {
        let definition = kernel.definition();
        let instruction = definition.body().instruction(id).ok()?;
        let KernelOperation::TileLoad(load) = instruction.operation() else { return None };
        let &[rows, columns] = load.block_shape() else { return None };
        let source = ValueId::new(id.region(), instruction.inputs()[0]);
        let position = source_parameter(definition, source)?;
        let call = definition.operation();
        let parameter = &call.parameters()[position];
        let mapping = parameter.mapping();
        let array = parameter.r#type();
        let shape = array.static_shape()?;
        let row = starts[instruction.inputs()[1].index()]?;
        let column = starts[instruction.inputs()[2].index()]?;

        let mut tile = [rows, columns];
        tile[axis] /= blocks;

        let group = panel_columns(array.data_type(), tile[1]);
        if parameter.access() != KernelParameterAccess::ReadOnly
            || !matches!(array.data_type(), DataType::BF16 | DataType::F16)
            || !load.transforms().is_empty()
            || !mapping.has_complete_tiles(call.grid(), shape.dimensions())
            || !shape.dimensions()[1].is_multiple_of(group)
            || !mapping.block_shape()[1].is_multiple_of(group)
            || row.maximum.checked_add(rows)? > mapping.block_shape()[0]
            || column.maximum.checked_add(columns)? > mapping.block_shape()[1]
            || !column.is_multiple_of(group)
        {
            return None;
        }

        let entry = definition.body().entry_region_ref();
        let input = ValueId::new(entry.id(), entry.input_ids()[position]);
        let matrix = Self::new(input, position, array.data_type(), &tile)?;
        let aligned_rows = row.is_multiple_of(8) && mapping.block_shape()[0].is_multiple_of(8);
        Some(Self { aligned_rows, ..matrix })
    }

    /// Describes one slab of the tile that the block mapping of an entry input selects. A slab has the 128 rows of one
    /// block and the columns of one swizzle group, and [`Lowering::store_product`] writes a tile slab by slab.
    ///
    /// Returns `None` if a slab does not fit one tensor map box or if the tiles or the rows of the parameter do not
    /// span whole swizzle groups. The caller must check that the mapping only selects complete tiles.
    pub(super) fn slab<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        input: ValueId,
    ) -> Option<Self> {
        let definition = kernel.definition();
        let position = source_parameter(definition, input)?;
        let parameter = &definition.operation().parameters()[position];
        let array = parameter.r#type();
        let columns = swizzle_columns(array.data_type());
        let matrix = Self::new(input, position, array.data_type(), &[128, columns])?;
        let extents = [parameter.mapping().block_shape()[1], array.static_shape()?.dimensions()[1]];
        extents.iter().all(|extent| extent.is_multiple_of(columns)).then_some(matrix)
    }

    /// Describes a panel of a read-only projection input whose physical rows pack one or more `BF16` rows.
    pub(super) fn packed_input<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        input: ValueId,
        channels: usize,
    ) -> Option<Self> {
        let panel = Self::packed_rows(kernel, input, channels, KernelParameterAccess::ReadOnly)?;
        (panel.data_type == DataType::BF16).then_some(panel)
    }

    /// Describes a panel of a write-only 16-bit output window.
    pub(super) fn packed_output<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        input: ValueId,
        channels: usize,
    ) -> Option<Self> {
        Self::packed_rows(kernel, input, channels, KernelParameterAccess::WriteOnly)
    }

    /// Each group of 128 logical rows must start on a physical row boundary. The column origin must select the start
    /// of a whole logical row, including at non-zero physical tile coordinates.
    fn packed_rows<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        input: ValueId,
        channels: usize,
        access: KernelParameterAccess,
    ) -> Option<Self> {
        let definition = kernel.definition();
        let entry = definition.body().entry_region_ref();
        let position = entry.input_ids().iter().position(|&id| input == ValueId::new(entry.id(), id))?;
        let parameter = definition.operation().parameters().get(position)?;
        let &[rows, columns] = parameter.mapping().block_shape() else { return None };
        let array = parameter.r#type();
        let shape = array.static_shape()?;
        let &[height, pitch] = shape.dimensions() else { return None };
        if !matches!(array.data_type(), DataType::BF16 | DataType::F16)
            || !(MATRIX_COLUMNS..=512).contains(&channels)
            || !channels.is_multiple_of(MATRIX_COLUMNS)
            || !columns.is_multiple_of(channels)
            || columns == 0
            || height > i32::MAX as usize
            || pitch > i32::MAX as usize
            || !is_complete_window(kernel, position, access)
        {
            return None;
        }

        let members = columns / channels;
        if !MATRIX_ROWS.is_multiple_of(members) {
            return None;
        }

        let groups = [1, 2].into_iter().find(|groups| rows == groups * MATRIX_ROWS / members)?;
        let matrix = Self::new(input, position, array.data_type(), &[MATRIX_ROWS, MATRIX_COLUMNS])?;
        Some(Self { layout: MatrixLayout::PackedRows { groups, members, channels }, ..matrix })
    }

    /// Number of independently transferred groups in the original packed window.
    pub(super) fn packed_groups(self) -> Option<usize> {
        let MatrixLayout::PackedRows { groups, .. } = self.layout else { return None };
        Some(groups)
    }

    /// Returns the entry input that owns the descriptor.
    pub(super) fn input(self) -> ValueId {
        self.input
    }

    /// Returns the parameter whose global address initializes the descriptor.
    pub(super) fn parameter(self) -> usize {
        self.parameter
    }

    /// Returns the element type of the source matrix.
    pub(super) fn data_type(self) -> DataType {
        self.data_type
    }

    /// Returns the number of rows and columns of the tile, before subdividing its columns into swizzle groups.
    pub(super) fn shape(self) -> [usize; 2] {
        self.shape
    }

    /// Lets `copies` also serve another product, whose equal copies are `others`. Afterwards, only the alignment that
    /// both products guarantee remains.
    pub(super) fn share(copies: &mut [Self; 2], others: [Self; 2]) {
        for (copy, other) in copies.iter_mut().zip(others) {
            copy.aligned_rows &= other.aligned_rows;
        }
    }

    /// Selects the [interleaved](TmaWindow::Interleaved) order if every window that the copy can select permits it. The
    /// product that reads the tile must use the layout that [`Self::window`] names.
    pub(super) fn interleave(self) -> Self {
        if self.aligned_rows { Self { layout: MatrixLayout::Interleaved, ..self } } else { self }
    }

    /// Splits every physical row into equal consecutive logical rows. Both CTA partitions must start at a whole
    /// physical row or a complete swizzle group. All channel slices keep the full logical pitch so the projection
    /// and update can share the original global allocation.
    fn folded(self, pitch: usize, shape: [usize; 2]) -> Option<Self> {
        let [rows, channels] = shape;
        if self.shape == shape {
            return Some(self);
        }

        let [physical, columns] = self.shape;
        if !matches!(self.layout, MatrixLayout::Swizzled)
            || self.data_type != DataType::BF16
            || physical == 0
            || channels == 0
            || !channels.is_multiple_of(2 * swizzle_columns(self.data_type))
            || !columns.is_multiple_of(channels)
            || pitch < columns
            || !pitch.is_multiple_of(channels)
            || pitch > i32::MAX as usize
        {
            return None;
        }

        let members = columns / channels;
        if members < 2 || physical.checked_mul(members)? != rows || !physical.is_multiple_of(2) {
            return None;
        }

        Some(Self { shape, layout: MatrixLayout::Folded { members, channels }, ..self })
    }

    /// Returns the window of the tensor map, whose variant determines the layout in shared memory.
    pub(super) fn window(self) -> TmaWindow {
        match self.layout {
            MatrixLayout::Folded { members, channels } => TmaWindow::Folded { shape: self.shape, members, channels },
            MatrixLayout::Swizzled => TmaWindow::Swizzled(self.shape),
            MatrixLayout::Interleaved => TmaWindow::Interleaved(self.shape),
            MatrixLayout::Rows => TmaWindow::Rows(self.shape),
            MatrixLayout::PackedRows { members, channels, .. } => {
                TmaWindow::PackedRows { rows: self.shape[0] / members, members, channels }
            }
        }
    }

    /// Returns the number of columns along the innermost dimension of the tensor map.
    pub(super) fn group(self) -> usize {
        match self.layout {
            MatrixLayout::Rows => self.shape[1].min(256),
            MatrixLayout::PackedRows { .. } => self.shape[1],
            MatrixLayout::Swizzled | MatrixLayout::Interleaved | MatrixLayout::Folded { .. } => {
                panel_columns(self.data_type, self.shape[1])
            }
        }
    }

    /// Returns the number of bytes that one transfer credits to its completion barrier.
    pub(super) fn bytes(self) -> usize {
        self.shape[0] * self.shape[1] * (self.data_type.bit_width() / 8)
    }

    /// Selects a smaller tensor map box within the same parameter. The new `shape` must satisfy the same constraints as
    /// the original and cannot exceed it along either axis.
    pub(super) fn panel(self, shape: [usize; 2]) -> Self {
        debug_assert!(Self::new(self.input, self.parameter, self.data_type, &shape).is_some());
        debug_assert!(shape[0] <= self.shape[0] && shape[1] <= self.shape[1]);
        Self { shape, ..self }
    }
}

impl PartialEq for MatrixCopy {
    fn eq(&self, other: &Self) -> bool {
        self.input == other.input
            && self.parameter == other.parameter
            && self.data_type == other.data_type
            && self.window() == other.window()
    }
}

/// The copy plan of one loop. It holds the counter range and the loads that run ahead, which share a single completion
/// signal per iteration.
///
/// [`plan_loop`], [`plan_product_loop`] and [`plan_reducing_loop`] build it. [`Plan`] keeps the pipelines of ordinary
/// loops by body region, sizes their rings and assigns their transaction barriers. A product schedule owns its pipeline
/// instead. Emission reads the plan to issue, wait for and address each tile.
pub(super) struct Pipeline {
    /// Position of the counter (i.e., the induction variable) in the loop state.
    counter: usize,

    /// Counter values before applying the runtime start and limit.
    range: Range<usize>,

    /// Whether to read the first counter from the incoming carry and clip the trip count at runtime.
    runtime_start: bool,

    /// Whether two blocks share a program or tiles and require bulk transfers.
    paired_blocks: bool,

    /// Position of the invariant exclusive runtime limit in the loop state, if present.
    limit: Option<usize>,

    /// Number of iterations whose tiles can be live at once, which is also the number of slots per load.
    stages: usize,

    /// Number of transaction barriers (8 bytes each) reserved by enclosing loops in the shared barrier array.
    barrier_offset: usize,

    /// Read-only tables supplying indirect tile indices. All dependent loads share one lookup per copy group. Only a
    /// product pipeline can have more than one table.
    tables: Vec<IndexTable>,

    /// Eligible tiles in slot order. This is the body instruction order unless a matrix had to move first for
    /// alignment.
    loads: Vec<PipelineLoad>,

    /// Combined transfer size of one iteration in bytes, or `None` if any tile supports neither a contiguous bulk copy
    /// nor a matrix transfer.
    bulk_bytes: Option<usize>,

    /// Tiles that a product pipeline writes in every iteration, in body instruction order.
    stores: Vec<PipelineStore>,
}

impl Pipeline {
    /// Returns the position of the induction variable in the loop state.
    pub(super) fn counter(&self) -> usize {
        self.counter
    }

    /// Returns the counter range before applying the runtime limit.
    pub(super) fn range(&self) -> Range<usize> {
        self.range.clone()
    }

    /// Returns whether the incoming counter supplies the first iteration at runtime.
    pub(super) fn runtime_start(&self) -> bool {
        self.runtime_start
    }

    /// Returns whether two blocks with separate programs send halves of a tile to each other.
    pub(super) fn shares_tiles(&self) -> bool {
        self.loads.iter().any(|load| load.shared)
    }

    /// Returns whether the copies of the given load use a tensor map.
    pub(super) fn uses_tensor_map(&self, id: InstructionId) -> bool {
        self.loads.iter().any(|load| load.instruction == id && load.matrix.is_some())
    }

    /// Returns the width of an integer type that holds every index of the loop. A GPU needs several instructions for
    /// one 64-bit remainder or product, so this is 32 whenever the range permits it.
    pub(super) fn index_width(&self) -> usize {
        if u32::try_from(self.range.end).is_ok() { 32 } else { 64 }
    }

    /// Returns whether an iteration copies tiles into slots that an earlier iteration has read.
    pub(super) fn refills_slots(&self) -> bool {
        self.range.len() > self.stages
    }

    /// Returns whether two blocks must meet before each refill, because each of them also overwrites the slots of the
    /// other one.
    pub(super) fn joins_before_refill(&self) -> bool {
        self.shares_tiles() && self.refills_slots()
    }

    /// Returns the position of the invariant exclusive runtime limit, if present.
    pub(super) fn limit(&self) -> Option<usize> {
        self.limit
    }

    /// Returns the number of slots per load after clipping to the loop and hardware limits.
    pub(super) fn stages(&self) -> usize {
        self.stages
    }

    /// Returns the number of transaction barrier slots reserved by enclosing loops.
    pub(super) fn barrier_offset(&self) -> usize {
        self.barrier_offset
    }

    /// Returns the instruction that reads this iteration's indirect tile index.
    pub(super) fn table_instruction(&self) -> Option<InstructionId> {
        self.tables.first().map(|table| table.instruction)
    }

    /// Returns the scalar read by the current iteration to index its tiles.
    pub(super) fn table_entry(&self) -> Option<AtomId> {
        self.tables.first().map(|table| table.output)
    }

    /// Returns the instruction and the output of every table lookup, in the order of their words in a slot.
    pub(super) fn tables(&self) -> impl Iterator<Item = (InstructionId, AtomId)> {
        self.tables.iter().map(|table| (table.instruction, table.output))
    }

    /// Returns the tiles that every iteration of a product pipeline writes.
    pub(super) fn stores(&self) -> &[PipelineStore] {
        &self.stores
    }

    /// Retains the physical window and its addressing proof. Only the tensor map sees the logical shape of a reshaped
    /// operand. The same load can supply both orientations of the product.
    pub(super) fn fold_matrix<Extension: KernelExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        output: ValueId,
        shape: [usize; 2],
    ) -> Option<()> {
        let load = self.loads.iter_mut().find(|load| load.output == output)?;
        let matrix = load.matrix?;
        let pitch =
            kernel.definition().operation().parameters()[matrix.parameter].r#type().static_shape()?.dimensions()[1];

        let [_, column] = load.starts.as_slice() else { return None };
        if !column.is_multiple_of(shape[1]) {
            return None;
        }

        load.matrix = Some(matrix.folded(pitch, shape)?);
        Some(())
    }

    /// Returns the loads to issue together for each iteration, in slot order.
    pub(super) fn loads(&self) -> &[PipelineLoad] {
        &self.loads
    }

    /// Returns the bytes that one bulk transaction transfers per iteration, or `None` if the loop uses ordinary copy
    /// groups.
    ///
    /// The transaction barrier has a 20-bit byte count, which bounds the size from above. Ordinary copies are kept when
    /// one 16-byte transfer per thread suffices for the iteration, unless two blocks share the program or tiles.
    /// [`Plan::build`](crate::kernels::gpu::lowering::Plan::build) reserves transaction barriers only for pipelines for
    /// which this returns a size. Without room for them, only a single block can fall back to copy groups.
    pub(super) fn bulk_bytes(&self, threads: u32) -> Option<usize> {
        self.bulk_bytes
            .filter(|&bytes| (self.paired_blocks || bytes > 16 * threads as usize) && bytes < 1 << 20)
    }

    /// Returns whether publication or a tile without a legal row-wise transfer requires bulk copies.
    ///
    /// If the rings or the transaction barriers of such a pipeline do not fit in shared memory,
    /// [`Plan::build`](crate::kernels::gpu::lowering::Plan::build) plans the kernel again without these tiles.
    pub(super) fn requires_bulk(&self) -> bool {
        self.paired_blocks || self.loads.iter().any(|load| load.width.is_none())
    }

    /// Returns the maximum transaction size of one iteration in bytes, excluding any locally written table entries.
    /// Padded tiles reduce the actual size at runtime. Panics if a load requires ordinary copies.
    pub(super) fn total_bytes(&self) -> usize {
        self.bulk_bytes.unwrap()
    }

    /// Returns the bytes occupied by the transfers and their table entries, before alignment padding.
    pub(super) fn payload_bytes(&self) -> usize {
        self.total_bytes() + 4 * self.tables.len()
    }

    /// Returns the distance between consecutive slots of a product pipeline in bytes.
    ///
    /// Rounding up keeps the next slot aligned even when the copy issuer also publishes table entries as 32-bit words.
    /// Slots with a swizzled matrix are aligned to [`MATRIX_ALIGNMENT`] and all others to 16 bytes.
    pub(super) fn slot_bytes(&self) -> usize {
        let alignment = if self.loads.iter().any(|load| load.matrix.is_some()) { MATRIX_ALIGNMENT } else { 16 };
        self.payload_bytes().next_multiple_of(alignment)
    }

    /// Returns the byte offset of the tile produced by `value` within a product pipeline slot, or `None` if no load
    /// produces it. Tiles appear in load order, regardless of the order of the products that use them.
    pub(super) fn load_offset(&self, value: ValueId) -> Option<usize> {
        let mut offset = 0;
        for load in &self.loads {
            if load.output == value {
                return Some(offset);
            }
            offset += load.bytes();
        }
        None
    }

    /// Returns the identity of the transaction barrier of one stage in the recorded synchronization events. Each
    /// simulated stage needs a distinct identity within the body that cannot collide with a source atom.
    pub(super) fn barrier(&self, stage: usize) -> ValueId {
        ValueId::new(self.loads[0].output.region(), AtomId::new(usize::MAX - stage))
    }

    /// Places this loop's transaction barriers after those of its enclosing loops.
    ///
    /// The barriers of all loops share one array. Nested loops are live together and need disjoint intervals, while
    /// sibling loops can reuse the same one. The `offset` counts barriers.
    pub(super) fn set_barrier_offset(&mut self, offset: usize) {
        self.barrier_offset = offset;
    }

    /// Narrows a tile with a single consumer to the columns owned by this block and returns the new ring size in bytes.
    ///
    /// An ordinary loop that splits its sum across blocks calls it. Each output channel covers `stride` consecutive
    /// elements of a row, so the tile keeps `width * stride` elements per row. Returns `None` if no load produces
    /// `value`, in which case the caller narrows the buffer itself. A tile with several rows is no longer contiguous
    /// after narrowing, so the loop loses its bulk transfer.
    pub(super) fn partition(&mut self, value: ValueId, width: usize, stride: usize) -> Option<usize> {
        let load = self.loads.iter_mut().find(|load| load.output == value)?;
        let rows = load.tile.static_shape()?.dimensions()[0];
        let previous = load.bytes();
        load.tile = ArrayType::new_static(load.tile.data_type(), [rows, width * stride]);
        load.channel_stride = stride;

        // Narrowing a tile that spans several rows leaves a gap between consecutive source rows.
        let bytes = load.bytes();
        self.bulk_bytes = self.bulk_bytes.filter(|_| rows == 1).map(|total| total - previous + bytes);
        Some(bytes * self.stages)
    }

    /// Narrows a matrix transfer with a single consumer to `channels` columns owned by this block.
    ///
    /// Each group spans complete swizzles across a multiple of eight rows, preserving alignment for the following
    /// transfers. Returns `None` if `value` is not an unpartitioned matrix load or if `channels` is not a smaller
    /// divisor of its columns that spans whole swizzle groups. The product pipeline is then rejected.
    pub(super) fn partition_matrix(&mut self, value: ValueId, channels: usize) -> Option<()> {
        let load = self.loads.iter_mut().find(|load| load.output == value)?;
        let matrix = load.matrix?;
        let [rows, columns] = matrix.shape;
        if load.channel_stride != 0
            || channels >= columns
            || !columns.is_multiple_of(channels)
            || !channels.is_multiple_of(swizzle_columns(matrix.data_type))
        {
            return None;
        }

        let total = self.bulk_bytes.as_mut()?;
        let previous = load.bytes();
        let shape = [rows, channels];
        load.matrix = Some(matrix.panel(shape));
        load.tile = ArrayType::new_static(load.tile.data_type(), shape);
        load.channel_stride = 1;
        *total -= previous - load.bytes();
        Some(())
    }

    /// Moves the tile that produces `value` to two pipelines of its own, which copy its first and its second half in
    /// row-major order.
    ///
    /// Both pipelines share one ring of `stages` slots, each of which holds a half. They look up the indices of the
    /// tile again, so their slots do not depend on those of the remaining tiles. Returns `None` without a change if
    /// the tile has no contiguous halves that a bulk copy can transfer.
    pub(super) fn split_tile(&mut self, value: ValueId, stages: usize) -> Option<[Self; 2]> {
        let position = self.loads.iter().position(|load| load.output == value)?;
        let load = &self.loads[position];
        let mut dimensions = load.tile.static_dimensions()?;
        let axis = dimensions.iter().position(|&extent| extent != 1)?;
        let total = self.bulk_bytes?;
        if load.matrix.is_some()
            || load.shared
            || load.channel_stride != 0
            || !dimensions[axis].is_multiple_of(2)
            || !load.bytes().is_multiple_of(32)
        {
            return None;
        }

        let load = self.loads.remove(position);
        self.bulk_bytes = Some(total - load.bytes());
        dimensions[axis] /= 2;

        Some([0, dimensions[axis]].map(|offset| {
            let mut half = load.clone();
            half.tile = ArrayType::new_static(load.tile.data_type(), dimensions.clone());
            half.starts[axis].offset += offset;
            half.starts[axis].maximum += offset;
            Self {
                counter: self.counter,
                range: self.range.clone(),
                runtime_start: self.runtime_start,
                paired_blocks: self.paired_blocks,
                limit: self.limit,
                stages,
                barrier_offset: self.barrier_offset,
                tables: self.tables.clone(),
                bulk_bytes: Some(half.bytes()),
                loads: vec![half],
                stores: Vec::new(),
            }
        }))
    }
}

/// One tile load that runs ahead. It reads an aligned tile that does not change before the iteration that consumes it.
///
/// `plan_copies` builds it. The [`Lowering`] functions recompute its address from [`Self::starts`] for a future
/// counter.
#[derive(Clone)]
pub(super) struct PipelineLoad {
    /// Load instruction in the body.
    instruction: InstructionId,

    /// Tile produced by the load.
    output: ValueId,

    /// Position of the source reference in the loop state.
    source: usize,

    /// Type of one ring slot, after any partitioning.
    tile: ArrayType,

    /// Tensor map for a matrix. An ordinary loop only copies strided tiles as dense rows. Every other schedule uses the
    /// swizzled order, which both orientations of a product can read directly.
    matrix: Option<MatrixCopy>,

    /// Whether two blocks with separate programs need this tile and each of them copies one half of its rows to both.
    shared: bool,

    /// Elements per output channel in a partitioned copy, or zero for a complete tile. Emission multiplies it by the
    /// first channel owned by the block to shift the second coordinate.
    channel_stride: usize,

    /// Consecutive elements per row-wise transfer (4, 8 or 16 bytes), absent for a tile requiring a bulk transfer.
    width: Option<usize>,

    /// First element along each axis, relative to the source window and before any channel shift.
    starts: Vec<Start>,

    /// Literal element bits for an indirect tile that can lie wholly outside the source.
    padding: Option<u64>,
}

impl PipelineLoad {
    /// Returns the instruction replaced by a read of the prefetched tile.
    pub(super) fn instruction(&self) -> InstructionId {
        self.instruction
    }

    /// Returns the value produced by the original load.
    pub(super) fn output(&self) -> ValueId {
        self.output
    }

    /// Returns the position of the global reference in the loop state.
    pub(super) fn source(&self) -> usize {
        self.source
    }

    /// Returns the logical type of one ring slot.
    pub(super) fn tile(&self) -> &ArrayType {
        &self.tile
    }

    /// Returns the tensor map box if the copy feeds a swizzled matrix input or a strided tile of a cluster.
    pub(super) fn matrix(&self) -> Option<MatrixCopy> {
        self.matrix
    }

    /// Whether each block of a cluster copies one half of this tile to both blocks.
    pub(super) fn shared(&self) -> bool {
        self.shared
    }

    /// Whether this load can read its complete window without a table lookup, a channel offset or padding.
    pub(super) fn is_direct(&self) -> bool {
        self.padding.is_none()
            && self.channel_stride == 0
            && self.starts.iter().all(|start| !matches!(start.index, Index::Table(..)))
    }

    /// Returns the number of elements to copy per ordinary transfer. Panics for a tile that requires a bulk transfer.
    pub(super) fn width(&self) -> usize {
        self.width.unwrap()
    }

    /// Returns the size of one slot of this load in bytes. Admission checks the size of the full ring before selecting
    /// bulk copies.
    pub(super) fn bytes(&self) -> usize {
        self.tile.element_count().unwrap().unwrap() * (self.tile.data_type().bit_width() / 8)
    }
}

impl Plan {
    /// Returns whether each block can consume and retire its tiles without waiting for its partner.
    ///
    /// An ordinary pipeline fills a separate ring in each block from immutable inputs. When every load belongs to
    /// that ring and the body only computes values, all reads and carry updates stay local. Keep the cluster joins
    /// for other accesses, nested regions and extension operations.
    pub(super) fn block_local_pipeline<Extension: KernelExtension>(
        &self,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    ) -> bool {
        if self.uses_tmem || self.deferred_store.is_some() {
            return false;
        }

        body.instructions().iter().enumerate().all(|(index, instruction)| match instruction.operation() {
            KernelOperation::TileLoad(_) => {
                self.pipeline_loads.get(&InstructionId::new(body.id(), index)) == Some(&LoopLoad::Prefetched)
            }
            KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
                arrays::is_pointwise(operation)
                    || matches!(operation, ArrayOperation::Constant(_) | ArrayOperation::Broadcast(_))
            }
            KernelOperation::Portable(
                ArrayIrOperation::Dimension(_)
                | ArrayIrOperation::DimensionFromScalar(_)
                | ArrayIrOperation::DimensionToScalar(_),
            ) => true,
            _ => false,
        })
    }

    /// Returns whether an explicit matrix product transfers this tile directly to its packing buffer.
    pub(crate) fn stages_matrix(&self, id: InstructionId) -> bool {
        self.matrix.staged.contains(&id)
    }

    /// Returns whether an explicit tensor memory load [streams](Lowering::store_product) its result to global memory.
    pub(crate) fn streams_products(&self) -> bool {
        !self.matrix.stores.is_empty()
    }

    /// Replaces two single-use loads and their packing steps with one transaction at the matrix instruction. Both
    /// windows must be immutable and complete. Otherwise, the original loads retain padding and snapshot semantics.
    /// Each explicit issue must drain before another one or a loop boundary, so later issues with the same tensor
    /// maps can reuse the shared buffers.
    pub(super) fn plan_matrix_transfers<Extension: GpuExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        launch: Launch,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        counter: Option<(usize, Range<usize>)>,
        capacity: usize,
        skip_storage: &mut [bool],
    ) {
        let blocks = launch.blocks_per_program() as usize;
        let starts = capture_starts(region, counter);
        let counts = atom_use_counts(region);
        for (index, instruction) in region.instructions().iter().enumerate() {
            let id = InstructionId::new(region.id(), index);
            if !matches!(tmem_operation(instruction), Some(TmemOperation::Mma { left_in_tmem: false, .. })) {
                continue;
            }

            let Some((loads, pair)) = matrix_transfers(kernel, id, &starts, &counts, blocks) else { continue };
            if let Some((&owner, copies)) = self.matrix.transfers.iter_mut().find(|(_, copies)| **copies == pair) {
                MatrixCopy::share(copies, pair);

                // A product ring already owns the pair that its loop reserved.
                if owner != id {
                    self.matrix.transports.insert(id, owner);
                }
            } else if self.matrix.transfers.len() < capacity {
                self.matrix.transfers.insert(id, pair);
            } else {
                continue;
            }

            self.matrix.staged.extend(loads);
            for input in &instruction.inputs()[..2] {
                skip_storage[input.index()] = true;
            }
        }
    }
}

/// Returns the loads of both inputs of the explicit product `id` and the copies that can replace them.
///
/// Returns `None` unless each block owns 128 output rows and each input comes from a tile load without another use that
/// [`MatrixCopy::tile`] accepts and that spans whole 128-byte swizzle groups. The copies run at the product instead of
/// the loads, so no [trace event](records_trace_event) can separate the two. The `starts` come from [`capture_starts`]
/// and `counts` from [`atom_use_counts`], both for the region of the product. If two `blocks` share the program, each
/// copy describes the part of one block.
pub(super) fn matrix_transfers<Extension: GpuExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
    starts: &[Option<Start>],
    counts: &[usize],
    blocks: usize,
) -> Option<([InstructionId; 2], [MatrixCopy; 2])> {
    let region = kernel.definition().body().region_ref(id.region()).ok()?;
    let instructions = region.instructions();
    let transfer = |axis: usize| {
        let input = instructions[id.index()].inputs()[axis];
        let index = instructions[..id.index()].iter().position(|instruction| instruction.outputs() == [input])?;
        if records_trace_event(region, index..id.index()) {
            return None;
        }

        let load = InstructionId::new(id.region(), index);
        let copy = MatrixCopy::tile(kernel, load, starts, axis, blocks)?;
        (counts[input.index()] == 1).then_some((load, copy))
    };

    let ((left, rows), (right, columns)) = (transfer(0)?, transfer(1)?);
    let copies = [rows, columns];
    let grouped = copies.iter().all(|copy| copy.shape()[1].is_multiple_of(MATRIX_COLUMNS));

    (rows.shape()[0] == 128 && grouped).then_some(([left, right], copies))
}

/// Bounds the scalars of the region containing a loop, before the loop is analyzed.
///
/// Returns one entry per atom of `region`. An entry is `None` if the value has no proven form or maximum. Grid
/// coordinates and the enclosing loop's counter keep their bounds through exact conversions and arithmetic. The
/// optional `induction` gives the position and range of that enclosing counter in the region inputs.
///
/// A kernel can bound an unknown unsigned scalar with a minimum. For example, a loop limit of `min(end, tiles)` proves
/// that the loop never copies a tile past the end of its source, even if `end` comes from a parameter.
///
/// [`plan_loop`] and [`plan_product_loop`] use the result to bound the values that the loop captures. Other planners
/// use it to check that a coordinate is zero or a multiple of a tile extent.
pub(super) fn capture_starts<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    induction: Option<(usize, Range<usize>)>,
) -> Vec<Option<Start>> {
    let mut starts = literals(region);
    for &input in region.input_ids() {
        if let ArrayIrType::Dimension(dimension) = region.atoms()[input.index()].r#type().as_ref()
            && let Some(maximum) = dimension.maximum_extent()
        {
            starts[input.index()] = Some(Start::new(Index::Capture, maximum));
        }
    }

    if let Some((position, range)) = induction
        && !range.is_empty()
    {
        let input = region.input_ids()[position];
        starts[input.index()] = Some(Start::new(Index::Capture, range.end - 1));
    }

    for instruction in region.instructions() {
        if let [output] = instruction.outputs() {
            // A captured value is already evaluated, so a bound suffices even if the copy issuer cannot reconstruct the
            // expression. The verified bound of a dimension covers the quotient and remainder of a grid coordinate. An
            // unsigned minimum cannot exceed the bound of either input, whatever the other one holds.
            starts[output.index()] = start(region, instruction, &starts, &[]).or_else(|| {
                let maximum = match (region.atoms()[output.index()].r#type().as_ref(), instruction.operation()) {
                    (ArrayIrType::Dimension(dimension), _) => dimension.maximum_extent()?,
                    // These expressions are evaluated outside the loop. Keep only a bound on the result, so the copy
                    // issuer later reads the capture without reconstructing the grid arithmetic.
                    (
                        ArrayIrType::Array(array),
                        KernelOperation::Portable(ArrayIrOperation::Array(
                            operation @ (ArrayOperation::Sub(_) | ArrayOperation::Div(_)),
                        )),
                    ) if array.rank() == 0 && array.data_type() == DataType::U32 => {
                        let [left, right] = instruction.inputs() else { return None };
                        let left = starts[left.index()]?;
                        let right = starts[right.index()]?;
                        if matches!(operation, ArrayOperation::Sub(_)) {
                            // In a reversed grid, the displacement of the coordinate can itself be one.
                            let end = left.constant_value()?;

                            if right.limit.is_some() || right.maximum > end {
                                return None;
                            }

                            end.checked_sub(right.offset)?
                        } else {
                            left.maximum.checked_div(right.constant_value()?)?
                        }
                    }
                    (
                        ArrayIrType::Array(array),
                        KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Min(_))),
                    ) if array.rank() == 0 && array.data_type().is_unsigned() => instruction
                        .inputs()
                        .iter()
                        .filter_map(|input| starts[input.index()].map(|start| start.maximum))
                        .min()?,
                    _ => return None,
                };
                Some(Start::new(Index::Capture, maximum))
            });
        }
    }

    starts
}

/// Plans the copies of an ordinary loop, or returns `None` if no tile can run ahead or fewer than two iterations can
/// overlap. The loop then loads every tile in its own iteration.
///
/// The caller supplies a loop with a single-use body. The first attempt also accepts tiles that only a bulk copy
/// can transfer. If the combined transfer does not qualify for [`Pipeline::bulk_bytes`], a second attempt leaves
/// those tiles in their own iterations. A pair needs bulk copies even for short rows.
///
/// # Parameters
///
///   - `bounds`: Result of [`VerifiedKernel::loop_bounds`]. If absent, [`VerifiedKernel::loop_induction`] and
///     the bounds of the captures may still establish a safe range with a runtime start.
///   - `requested`: Number of stages before clipping.
///   - `captures`: Scalar bounds in the region containing the loop, from [`capture_starts`].
///   - `bulk_launch`: Physical launch if tiles without a legal row-wise transfer are allowed.
///   - `decisions`: Receives the reason why a load must stay in its original iteration, even if no other tile can run
///     ahead. Only tiles with 8-bit elements and clusters whose blocks run separate programs record it.
pub(super) fn plan_loop<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
    bounds: Option<(usize, Range<usize>, Option<usize>)>,
    requested: usize,
    captures: &[Option<Start>],
    bulk_launch: Option<Launch>,
    decisions: &mut HashMap<InstructionId, LoopLoad>,
) -> Option<Pipeline> {
    let runtime_start = bounds.is_none();
    let mut depth = requested;
    let bounds = if let Some(bounds) = bounds {
        bounds
    } else {
        // The trip budget alone does not bound a future address when the first tile is unknown. Bound the
        // counter by the predicate, and by the largest possible start plus the budget when that is tighter.
        let (position, mut end, limit) = kernel.loop_induction(id)?;
        let program = kernel.definition().body();
        let instruction = program.instruction(id).ok()?;
        let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else {
            return None;
        };
        let bound = operation.iteration_bound()?;
        let input = instruction.inputs()[position];
        if let Some(start) = captures[input.index()] {
            end = end.min(start.maximum.saturating_add(bound));
        } else {
            let r#type = program.region(id.region()).ok()?.atoms()[input.index()].r#type();
            if r#type.as_array_type().ok()?.data_type() != DataType::U32 {
                return None;
            }
        }

        if let Some(limit) = limit
            && let Some(value) = captures[instruction.inputs()[limit].index()]
        {
            end = end.min(value.maximum);
        }
        depth = depth.min(bound);
        (position, 0..end, limit)
    };

    let mut plan = |bulk_launch| {
        let schedule = CopySchedule::Ordinary { decisions, bulk_launch, runtime_start };
        plan_copies(kernel, id, bounds.clone(), depth, captures, schedule)
    };

    let pipeline = plan(bulk_launch)?;
    if pipeline.requires_bulk() && pipeline.bulk_bytes(bulk_launch?.threads_per_block()).is_none() {
        return if pipeline.paired_blocks { None } else { plan(None) };
    }

    Some(pipeline)
}

/// Plans the copies of a product pipeline, or returns `None` if any tile of the body is ineligible. The caller then
/// falls back to ordinary lowering.
///
/// A product pipeline must supply every tile in the body from a single contiguous ring. Its producer can fill wholly
/// invalid tiles and stores the index used by the row computations alongside the tiles. The `entry` bounds come from
/// [`capture_starts`] and `swizzled` names the loads that must arrive as a [`MatrixCopy`] for the tensor cores. With
/// `strided`, other matrices can also use a tensor map, which keeps the order of their elements.
pub(super) fn plan_product_loop<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
    requested: usize,
    entry: &[Option<Start>],
    swizzled: &[ValueId],
    strided: bool,
) -> Option<Pipeline> {
    let schedule = CopySchedule::Product { swizzled, strided, reducing: false };
    plan_copies(kernel, id, kernel.loop_bounds(id)?, requested, entry, schedule)
}

/// Plans the inputs of a two-block schedule with direct transfers and a single additive reduction.
///
/// Each iteration waits for its matrices before reusing their staging area, so one stage suffices even when the
/// reduction drains asynchronously. Returns `None` unless every load [is direct](PipelineLoad::is_direct), no table is
/// read and the body has exactly one reduction store. The caller then rejects the two-block schedule.
pub(super) fn plan_reducing_loop<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
    requested: usize,
    swizzled: &[ValueId],
) -> Option<Pipeline> {
    let entry = capture_starts(kernel.definition().body().entry_region_ref(), None);
    let schedule = CopySchedule::Product { swizzled, strided: false, reducing: true };
    let pipeline = plan_copies(kernel, id, kernel.loop_bounds(id)?, requested, &entry, schedule)?;
    if pipeline.stores.len() != 1 || !pipeline.tables.is_empty() || !pipeline.loads.iter().all(PipelineLoad::is_direct)
    {
        return None;
    }

    Some(pipeline)
}

/// Proves the common bounds, index expressions and immutable storage for all copy schedules.
///
/// The function walks the body once in instruction order. It tracks the [`Start`] of every scalar and classifies each
/// tile load as an index table, an eligible load or a failure. A failure keeps the load in its iteration for
/// [`CopySchedule::Ordinary`] and returns `None` for [`CopySchedule::Product`].
fn plan_copies<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
    bounds: (usize, Range<usize>, Option<usize>),
    requested: usize,
    captures: &[Option<Start>],
    mut schedule: CopySchedule<'_>,
) -> Option<Pipeline> {
    let program = kernel.definition().body();

    let (product, strided, reducing, bulk_launch, swizzled) = match &schedule {
        CopySchedule::Product { swizzled, strided, reducing } => (true, *strided, *reducing, None, *swizzled),
        CopySchedule::Ordinary { bulk_launch, .. } => (false, false, false, *bulk_launch, &[][..]),
    };
    let paired_blocks = bulk_launch.is_some_and(|launch| launch.blocks_per_cluster() > 1);

    // The programs of neighboring blocks differ in the last parallel coordinate. Both must execute every iteration.
    let axes = kernel.definition().operation().grid().axes();
    let neighbors = axes
        .iter()
        .rposition(|axis| axis.execution() == GridExecution::Parallel)
        .filter(|_| bulk_launch.is_some_and(|launch| launch.shares_tiles()));
    let constant = id.region() == program.entry()
        && bounds.2.is_none()
        && !matches!(schedule, CopySchedule::Ordinary { runtime_start: true, .. });

    if product && id.region() != program.entry() {
        return None;
    }

    let instruction = program.instruction(id).ok()?;
    let body = program.region_ref(instruction.regions()[1]).ok()?;

    let mut tile_count = 0;
    let mut nested = false;
    for instruction in body.instructions() {
        if matches!(instruction.operation(), KernelOperation::AsyncCopy(_)) {
            return None;
        }

        nested |= !instruction.regions().is_empty();
        tile_count += usize::from(matches!(instruction.operation(), KernelOperation::TileLoad(_)));
    }

    if tile_count == 0 || (nested && product) {
        return None;
    }

    // Nested loops can drain an enclosing copy queue at their boundaries. Explicit copy groups and branches
    // anywhere in the region closure would prevent that handoff.
    if nested
        && body.instructions_in_closure().any(|(_, instruction)| {
            if let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() {
                return operation.iteration_bound().is_none();
            }
            !instruction.regions().is_empty() || matches!(instruction.operation(), KernelOperation::AsyncCopy(_))
        })
    {
        return None;
    }

    let (counter, range, limit) = bounds;
    let stages = requested.min(MAXIMUM_COPY_GROUPS).min(range.len());
    if stages == 0 || (stages == 1 && !reducing) {
        return None;
    }

    // Evaluate each capture through its own loop input. An updated carry cannot supply a future address, even if its
    // initial value is a constant.
    let mut starts = literals(body);
    for (position, &input) in body.input_ids().iter().enumerate() {
        let capture = Index::Input(position);
        starts[input.index()] = if position == counter {
            Some(Start::new(Index::Counter(1, None), range.end - 1))
        } else if body.output_ids()[position] != input {
            None
        } else if let Some(start) = captures[instruction.inputs()[position].index()] {
            Some(if start.scale == 0 { start } else { Start::new(capture, start.maximum) })
        } else {
            match body.atoms()[input.index()].r#type().as_ref() {
                ArrayIrType::Dimension(dimension) => dimension.maximum_extent().map(|max| Start::new(capture, max)),
                ArrayIrType::Array(array) if array.rank() == 0 && array.data_type() == DataType::U8 => {
                    Some(Start::new(capture, u8::MAX as usize))
                }
                _ => None,
            }
        };
    }

    let base = limit.filter(|_| reducing).and_then(|limit| counter_base(kernel.definition(), id, limit, captures));
    let call = kernel.definition().operation();
    let mut comparisons = vec![None; body.atoms().len()];
    let mut loads = Vec::<PipelineLoad>::new();
    let mut bulk_bytes = Some(0usize);
    let mut matrices_first = false;
    let mut tables = Vec::new();
    let mut selected = None;
    let mut ordinary = 0usize;
    let mut stores = Vec::<PipelineStore>::new();
    for (index, current) in body.instructions().iter().enumerate() {
        // A product ring already copies the tiles of a product right before its loop.
        if let CopySchedule::Ordinary { decisions, .. } = &schedule
            && decisions.get(&InstructionId::new(body.id(), index)) == Some(&LoopLoad::Matrix)
        {
            continue;
        }

        let inputs = current.inputs();

        // A product pipeline replaces the entire body. Only a checked scalar conversion whose full input
        // range is proven by `start` can lose its assertion when the copy issuer reconstructs the index.
        if product && current.operation().effects().classes().contains(EffectClass::OrderedAssertion) {
            if !matches!(current.operation(), KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(_))) {
                return None;
            }
            starts[current.outputs()[0].index()] = Some(start(body, current, &starts, &comparisons)?);
            continue;
        }

        if product && let KernelOperation::TileStore(store) = current.operation() {
            let block = store.block_shape();
            let source = body.input_ids().iter().position(|input| *input == inputs[0])?;
            let root = ValueId::new(id.region(), instruction.inputs()[source]);
            let parameter = &call.parameters()[source_parameter(kernel.definition(), root)?];
            let mapping = parameter.mapping();
            let shape = parameter.r#type().static_shape()?;
            let coordinates =
                inputs[1..=block.len()].iter().map(|input| starts[input.index()]).collect::<Option<Vec<_>>>()?;

            // Every computation thread writes consecutive elements in a complete tile. A vector store also needs a
            // 16-byte aligned base, including the physical row stride, mapped window and within-window offset.
            let (&width, leading) = block.split_last()?;
            let last = leading.len();
            let start = coordinates[last];
            let eligible = if reducing {
                store.is_reduction() && block.len() == 2
            } else {
                !store.is_atomic() && leading.iter().all(|&size| size == 1)
            };
            if !eligible
                || !store.transforms().is_empty()
                || !mapping.has_complete_tiles(call.grid(), shape.dimensions())
                || coordinates.iter().zip(block).zip(mapping.block_shape()).any(|((start, size), extent)| {
                    matches!(start.index, Index::Table(..))
                        || start.limit.is_some()
                        || start.maximum.checked_add(*size).is_none_or(|end| end > *extent)
                })
                || width > 128
                    && [shape.dimensions()[last], mapping.block_shape()[last], start.scale, start.offset]
                        .into_iter()
                        .any(|extent| !extent.is_multiple_of(128 / parameter.r#type().data_type().bit_width()))
            {
                return None;
            }

            // A reduction may revisit a tile. Other stores need a disjoint interval on at least one axis.
            // A prefetched read must precede the store and cover exactly the same tile.
            let disjoint = coordinates
                .iter()
                .zip(block)
                .any(|(start, &size)| matches!(start.index, Index::Counter(1, _)) && start.scale >= size);
            if (!disjoint && !reducing)
                || stores.iter().any(|store| instruction.inputs()[store.source] == root.atom())
                || loads.iter().any(|load| {
                    instruction.inputs()[load.source] == root.atom()
                        && (!disjoint
                            || coordinates != load.starts
                            || load.tile.static_dimensions().as_deref() != Some(block))
                })
            {
                return None;
            }

            let value = inputs[block.len() + 1];
            stores.push(PipelineStore { value, source, block: block.to_vec(), starts: coordinates });

            continue;
        }

        let [output] = current.outputs() else { continue };
        if let KernelOperation::Portable(operation) = current.operation() {
            if let Some(position) = limit
                && let ArrayIrOperation::Array(ArrayOperation::Sub(_)) = operation
                && let [last, visit] = inputs
                && *visit == body.input_ids()[counter]
                && let Some(start) = reverse_start(kernel.definition(), body, position, *last, &starts)
            {
                starts[output.index()] = Some(start);
                continue;
            }

            if let Some((position, maximum, divisor)) = base
                && let ArrayIrOperation::Array(ArrayOperation::Add(_)) = operation
                && let [left, right] = inputs
            {
                let input = body.input_ids()[position];
                let step = if *left == input { *right } else { *left };
                if inputs.contains(&input)
                    && let Some(Start { index: Index::Counter(stride, None), scale: 1, offset: 0, .. }) =
                        starts[step.index()]
                    && stride == divisor
                {
                    starts[output.index()] = Some(Start::new(Index::Counter(divisor, Some(position)), maximum));
                    continue;
                }
            }

            if let ArrayIrOperation::Array(ArrayOperation::Compare(compare)) = operation
                && compare.direction() == ComparisonDirection::LessThan
            {
                comparisons[output.index()] = Some(inputs);
            }
            starts[output.index()] = start(body, current, &starts, &comparisons);
            continue;
        }

        let KernelOperation::TileLoad(load) = current.operation() else { continue };
        let block = load.block_shape();
        if !load.transforms().is_empty() || block.is_empty() || block.contains(&0) {
            continue;
        }

        // Scratch can have the same type as a parameter window. Require a direct binding to a parameter and a
        // complete window for every program. A read after a store cannot move ahead of it.
        let Some(source) = body.input_ids().iter().position(|input| *input == inputs[0]) else { continue };
        let root = ValueId::new(id.region(), instruction.inputs()[source]);
        if stores.iter().any(|store| instruction.inputs()[store.source] == root.atom()) {
            return None;
        }
        let Some(position) = source_parameter(kernel.definition(), root) else { continue };
        let parameter = &call.parameters()[position];
        let shape = parameter.r#type().static_shape().unwrap();
        let mapping = parameter.mapping();
        let updated = product && !reducing && parameter.access() == KernelParameterAccess::ReadWrite;
        if !(updated || parameter.access() == KernelParameterAccess::ReadOnly) {
            continue;
        }

        let instruction = InstructionId::new(body.id(), index);
        let tile = body.atoms()[output.index()].r#type().as_array_type().unwrap().clone();
        let mut fallback = |reason| {
            if let CopySchedule::Ordinary { decisions, .. } = &mut schedule
                && (tile.data_type().bit_width() == 8 || neighbors.is_some())
            {
                decisions.insert(instruction, LoopLoad::Fallback(reason));
            }
        };

        if neighbors.is_some() && !constant {
            fallback("blocks with separate programs need an entry loop with a constant number of iterations");
            continue;
        }

        if !mapping.has_complete_tiles(call.grid(), shape.dimensions()) {
            fallback("the mapped window may extend beyond the source");
            continue;
        }

        let Some(mut coordinates) =
            inputs[1..=block.len()].iter().map(|input| starts[input.index()]).collect::<Option<Vec<_>>>()
        else {
            fallback("tile coordinates cannot be bounded before the iteration");
            continue;
        };

        // A masked tile index may be capped at the first wholly invalid tile. Keep the original coordinate for the
        // guard and for any other consumers. An unaligned edge could require both a transfer and a partial fill.
        let mut padded = false;
        let eligible = coordinates.iter().zip(block).zip(mapping.block_shape()).all(|((start, size), extent)| {
            if start.maximum.checked_add(*size).is_some_and(|end| end <= *extent) {
                return start.limit.is_none();
            }
            padded = true;
            load.boundary_policy() == BoundaryPolicy::Masked
                && !load.requires_runtime_assertion()
                && matches!(start.index, Index::Table(..))
                && start.limit.is_none_or(|limit| limit == *extent)
                && start.is_multiple_of(*size)
                && extent.is_multiple_of(*size)
        });
        if !eligible {
            fallback("tile may extend beyond the source window");
            continue;
        }

        // The ordinary issuer reads one index. Choose it on the first eligible use so unrelated scalar loads
        // cannot displace a table. Every dependent coordinate will refer to the sole retained entry.
        let mut table = selected;
        if !product
            && coordinates.iter_mut().any(|start| {
                let Index::Table(index, _) = &mut start.index else { return false };
                if start.scale != 0 && *table.get_or_insert(*index) != *index {
                    return true;
                }
                *index = 0;
                false
            })
        {
            fallback("tile coordinates require more than one index table");
            continue;
        }

        // Read a table entry only after proving its address. The ordinary schedule keeps the original load for
        // the loop's own consumers. A product pipeline can follow more than one table per iteration.
        let maximum = match tile.data_type() {
            DataType::U8 => Some(u8::MAX as usize),
            DataType::U32 => Some(u32::MAX as usize),
            _ => None,
        };

        if let Some(maximum) = maximum
            && !updated
            && (product || (table.is_none() && tile_count > 1))
            && block.iter().all(|&size| size == 1)
            && !padded
        {
            starts[output.index()] = Some(Start::new(Index::Table(tables.len(), None), maximum));
            tables.push(IndexTable {
                instruction,
                output: *output,
                source,
                data_type: tile.data_type(),
                starts: coordinates.clone(),
            });

            if product || tile.data_type() == DataType::U8 {
                fallback("tile rows are not aligned for a 4-byte copy");
                continue;
            }
        }

        // Each ordinary transfer stays within one row, including for packed elements and scale bytes.
        let bytes = match tile.data_type() {
            DataType::I8
            | DataType::U8
            | DataType::F8E4M3FN
            | DataType::F8E5M2
            | DataType::F8E5M3FNU
            | DataType::F8E8M0FNU => 1,
            DataType::BF16 | DataType::F16 => 2,
            DataType::I32 | DataType::U32 | DataType::F32 => 4,
            DataType::I64 | DataType::U64 | DataType::F64 => 8,
            _ => {
                fallback("tiles with this element type cannot run ahead");
                continue;
            }
        };
        let last = block.len() - 1;

        let aligned = |axis: usize, width| {
            [
                shape.dimensions()[axis],
                mapping.block_shape()[axis],
                block[axis],
                coordinates[axis].scale,
                coordinates[axis].offset,
            ]
            .into_iter()
            .all(|elements| elements.is_multiple_of(width))
        };

        let width = [16, 8, 4]
            .into_iter()
            .filter(|&size| size >= bytes)
            .map(|size| size / bytes)
            .find(|&width| aligned(last, width));

        // A bulk transfer can span narrow rows. After the first non-singleton axis the tile must cover every
        // physical dimension. Requiring whole tiles along that axis also aligns each leading stride.
        let first = block.iter().position(|&extent| extent > 1).unwrap_or(last);
        let contiguous = block[first + 1..] == shape.dimensions()[first + 1..];
        let size = block.iter().try_fold(bytes, |size, &extent| size.checked_mul(extent))?;

        let mut shared = false;

        // Every matrix spans complete swizzle patterns in the ring. A reducing loop stages its matrices
        // in separate aligned slots.
        let matrix = if swizzled.contains(&ValueId::new(body.id(), *output)) {
            let matrix = MatrixCopy::new(root, position, tile.data_type(), block)?;
            if updated
                || !aligned(0, 8)
                || !aligned(1, swizzle_columns(matrix.data_type))
                || !reducing && !size.is_multiple_of(MATRIX_ALIGNMENT)
                || mapping.block_shape() != shape.dimensions()
            {
                return None;
            }
            matrices_first |= !reducing && !bulk_bytes?.is_multiple_of(MATRIX_ALIGNMENT);
            Some(matrix)
        } else if let Some(axis) = neighbors {
            // Both programs read the same tile in every iteration if only the counter moves it.
            shared = mapping.tiling_axes().is_some_and(|axes| !axes.contains(&Some(axis)))
                && coordinates.iter().all(|start| {
                    start.scale == 0 || matches!(start.index, Index::Counter(_, None) | Index::Masked(_, None))
                });
            if shared && !(block[0].is_multiple_of(2) && size.is_multiple_of(32)) {
                fallback("a tile that both blocks need must have two halves of complete rows and 16-byte units");
                continue;
            }

            let mut transfer = block.to_vec();
            transfer[0] /= 1 + usize::from(shared);
            let matrix = MatrixCopy::rows(kernel, position, &transfer, &coordinates[last]).filter(|_| !contiguous);
            if !contiguous && matrix.is_none() {
                fallback("a strided tile in a cluster does not fit one tensor map transfer");
                continue;
            }

            matrix
        } else if strided && !contiguous && !updated {
            let matrix = MatrixCopy::rows(kernel, position, block, &coordinates[last]);
            matrices_first |= matrix.is_some() && !bulk_bytes?.is_multiple_of(MATRIX_ALIGNMENT);
            matrix
        } else {
            None
        };

        let bulk = matrix.is_some()
            || contiguous && (width == Some(16 / bytes) || (size.is_multiple_of(16) && aligned(first, block[first])));
        if width.is_none() && !(bulk && (bulk_launch.is_some() || product && bytes == 1)) {
            fallback("tile rows are not aligned for a 4-byte copy");
            continue;
        }

        if paired_blocks && !bulk {
            fallback("the tile needs a bulk transfer to run ahead in a cluster");
            continue;
        }

        let padding = if padded {
            let input = ValueId::new(body.id(), inputs[block.len() + 1]);
            let Some(value) = array_literal(kernel.definition(), input).filter(|_| bulk) else {
                fallback("padding requires a constant and complete aligned tiles");
                continue;
            };
            Some(arrays::element_bits(value.storage_bytes()))
        } else {
            None
        };

        selected = table;

        if bulk {
            bulk_bytes = bulk_bytes.and_then(|total| total.checked_add(size));
        } else {
            ordinary += 1;
        }

        loads.push(PipelineLoad {
            instruction,
            output: ValueId::new(body.id(), *output),
            source,
            tile,
            matrix,
            shared,
            channel_stride: 0,
            width,
            starts: coordinates,
            padding,
        });
    }

    if !product {
        let instruction = selected.map(|index| tables[index].instruction);
        tables.retain(|table| Some(table.instruction) == instruction);

        // A single block can copy a word on its own unless it supplies the dependent addresses.
        if !paired_blocks
            && let Some(table) = tables.first()
            && table.data_type == DataType::U32
        {
            loads.retain(|load| load.instruction != table.instruction);
            ordinary -= 1;
        }
    }

    let bulk_bytes = bulk_bytes.filter(|_| ordinary == 0);

    if product && (tile_count != loads.len() + tables.len() || bulk_bytes? >= 1 << 20) {
        return None;
    }

    // Independent copies share one completion signal. Move the matrices ahead of shorter loads only
    // when the original order would misalign one of them. This preserves the slot size and byte count.
    if matrices_first {
        loads.sort_by_key(|load| load.matrix.is_none());
    }

    (!loads.is_empty()).then_some(Pipeline {
        counter,
        range,
        runtime_start: matches!(schedule, CopySchedule::Ordinary { runtime_start: true, .. }),
        paired_blocks,
        limit,
        stages,
        barrier_offset: 0,
        tables,
        loads,
        bulk_bytes,
        stores,
    })
}

impl<'c, 't> Lowering<'c, 't> {
    /// Recovers the row and column of a complete window in the tensor map from its flat element offset. The offset
    /// includes both the grid mapping and any dynamic window within it.
    pub(super) fn matrix_origin(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        window: &Reference<'c, 't>,
    ) -> Result<[KernelValue<'c, 't>; 2], Error> {
        let pitch = self.index(block, window.strides[0])?;
        let row = append(block, arith::divui(window.offset, pitch, self.location)?)?;
        let column = append(block, arith::remui(window.offset, pitch, self.location)?)?;
        Ok([row, column])
    }

    /// Issues one panel from the thread elected by the caller. The `row` and `column` are element offsets relative to
    /// the source window and `destination` is a shared memory byte address. The caller charges the transfer to the
    /// barrier before issuing it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn issue_matrix_panel(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        matrix: MatrixCopy,
        source: &Reference<'c, 't>,
        row: KernelValue<'c, 't>,
        column: KernelValue<'c, 't>,
        destination: KernelValue<'c, 't>,
        barrier: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let [top, left] = self.matrix_origin(block, source)?;
        // Row offsets are expressed in logical matrix rows. The verifier has established that both ranks start at
        // member zero. The origin itself is already a physical coordinate.
        let row = if let MatrixLayout::Folded { members, .. } = matrix.layout {
            let divisor = self.index(block, members)?;
            append(block, arith::divui(row, divisor, self.location)?)?
        } else {
            row
        };

        let row = append(block, arith::addi(top, row, self.location)?)?;
        let column = append(block, arith::addi(left, column, self.location)?)?;
        let destination = self.shared_pointer_at(block, destination)?;
        let load = TmaLoad::Matrix(CtaGroupKind::Cta2);

        self.copy_matrix(block, matrix, &[row, column], destination, barrier, load)
    }

    /// Stages complete matrices in swizzled shared memory and waits for them.
    ///
    /// Thread zero of the block issues all copies as one transaction. It then waits for `barrier` and invalidates it,
    /// and a block barrier publishes the matrices to the other threads. Every thread of the block must reach this code.
    pub(super) fn stage_matrices(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        copies: &[(MatrixCopy, &Reference<'c, 't>, KernelValue<'c, 't>)],
        barrier: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        self.record_first_thread(SynchronizationEvent::ResetCompletionBarrier)?;
        self.initialize_barrier(block, barrier)?;

        self.record_first_thread(SynchronizationEvent::ResetCompletionBarrier)?;
        self.with_participants(block, Participants::FirstThread, |lowering, body| {
            lowering.transfer_matrices(body, copies, barrier, TmaLoad::Matrix(CtaGroupKind::Cta1))?;
            body.append_operation(nvvm::mbarrier_inval(&[barrier], &[], &[], false, lowering.location)?)?;
            Ok(())
        })?;
        self.barrier(block)
    }

    /// Issues several matrix copies as the first transaction of `barrier` and waits for all of them.
    ///
    /// Each copy pairs a tensor map box with the global window that it reads and the shared pointer that receives it.
    /// Only one thread may run this code. The caller must have [initialized](Self::initialize_barrier) the barrier and
    /// publishes the matrices to the other threads with a block barrier.
    pub(super) fn transfer_matrices(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        copies: &[(MatrixCopy, &Reference<'c, 't>, KernelValue<'c, 't>)],
        barrier: KernelValue<'c, 't>,
        load: TmaLoad,
    ) -> Result<(), Error> {
        let bytes = copies.iter().map(|(matrix, _, _)| matrix.bytes()).sum::<usize>();
        let bytes = self.integer(block, 32, bytes as u64)?;
        self.expect_transfer(block, barrier, bytes)?;

        for &(matrix, source, destination) in copies {
            let starts = self.matrix_origin(block, source)?;
            self.copy_matrix(block, matrix, &starts, destination, barrier, load)?;
        }

        let phase = self.integer(block, 32, 0)?;
        self.await_transfer(block, barrier, phase)
    }

    /// Stages one 32-bit value per thread from consecutive elements of `source`. The thread index selects both the
    /// element and its position in `destination`. The caller publishes the rows together at the next block barrier.
    pub(super) fn stage_rows(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let index = append(block, arith::addi(source.offset, self.thread, self.location)?)?;
        let value = self.load(block, &source.buffer, index)?;
        let thread = append(
            block,
            arith::index_castui(self.thread, self.mlir_context.signless_integer_type(32), self.location)?,
        )?;
        let pointer = append(
            block,
            llvm::get_element_ptr(
                destination,
                &[thread],
                destination.r#type()?,
                self.mlir_context.dense_i32_array_attribute(&[i32::MIN])?.as_ref(),
                self.mlir_context.type_attribute(value.r#type()?).as_ref(),
                None,
                self.location,
            )?,
        )?;
        block.append_operation(llvm::store(value, pointer, Some(4), false, self.location)?)?;
        Ok(())
    }

    /// Issues all copies of one product pipeline iteration from the copy issuer.
    ///
    /// The caller must have waited until the preceding readers released the slot. The table entries and the padding are
    /// ordinary stores that precede the arrival on `ready`, so one transaction barrier publishes the complete slot.
    ///
    /// # Parameters
    ///
    ///   - `carries`: Entry values by loop input position.
    ///   - `index`: Source counter value of the iteration whose tiles are copied.
    ///   - `slot`: Shared memory byte address of the slot.
    ///   - `ready`: Transaction barrier of the slot.
    ///   - `mode`: Instruction for the swizzled matrices, which depends on the products that read them.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn issue_product_copies(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        carries: &[Option<Lowered<'c, 't>>],
        index: KernelValue<'c, 't>,
        slot: KernelValue<'c, 't>,
        ready: KernelValue<'c, 't>,
        mode: TmaLoad,
    ) -> Result<(), Error> {
        let carry = |position: usize| carries[position].as_ref().unwrap();
        let rows = self.pipeline_rows(block, pipeline, carry, index)?;
        for (table, &row) in rows.iter().enumerate() {
            let pointer = self.table_pointer(block, pipeline, slot, table)?;
            let value =
                append(block, arith::index_castui(row, self.mlir_context.signless_integer_type(32), self.location)?)?;
            block.append_operation(llvm::store(value, pointer, Some(4), false, self.location)?)?;
        }

        let mut addresses = Vec::with_capacity(pipeline.loads.len());
        let mut offset = 0;
        for load in &pipeline.loads {
            addresses.push(self.add_offset(block, slot, offset)?);
            offset += load.bytes();
        }

        self.issue_bulk_copies(block, pipeline, carry, index, &rows, &addresses, ready, mode)
    }

    /// Issues one transaction with the bulk and matrix copies of one iteration, for ordinary loops and product
    /// pipelines.
    ///
    /// Invalid tiles are filled before the arrival, and the barrier is charged only for the transfers that will issue.
    /// The `rows` hold the table entries from [`Self::pipeline_rows`] and `addresses` holds one shared memory byte
    /// address per load. Swizzled matrices use the instruction that `matrix_mode` selects.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn issue_bulk_copies<'o>(
        &'o self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        carry: impl Fn(usize) -> &'o Lowered<'c, 't> + Copy,
        index: KernelValue<'c, 't>,
        rows: &[KernelValue<'c, 't>],
        addresses: &[KernelValue<'c, 't>],
        ready: KernelValue<'c, 't>,
        matrix_mode: TmaLoad,
    ) -> Result<(), Error> {
        let mut transfers = Vec::with_capacity(pipeline.loads.len());
        let mut bytes = self.integer(block, 32, pipeline.total_bytes() as u64)?;
        for (load, &address) in pipeline.loads.iter().zip(addresses) {
            let source = carry(load.source).reference();
            let starts = self.pipeline_starts(block, load, carry, index, rows)?;
            let valid = self.prepare_pipeline_load(block, load, source, &starts, address, true)?;
            if let Some(inside) = valid {
                let size = self.integer(block, 32, load.bytes() as u64)?;
                let zero = self.integer(block, 32, 0)?;
                let skipped = append(block, arith::select(inside, zero, size, self.location)?)?;
                bytes = append(block, arith::subi(bytes, skipped, self.location)?)?;
            }

            transfers.push((load, source, starts, address, valid));
        }

        // Even an entirely padded iteration must advance the ready barrier so the consumers can proceed.
        self.expect_transfer(block, ready, bytes)?;
        for (load, source, starts, address, valid) in transfers {
            let copy = |body: &mut DetachedBlock<'c, 't>| {
                let mut starts = starts;
                let mut address = address;
                let mut dimensions = shape(&load.tile)?;
                let mut bytes = load.bytes();
                if load.shared {
                    // The halves have equal sizes, so each barrier still expects the bytes of the whole tile.
                    dimensions[0] /= 2;
                    bytes /= 2;
                    let rank = self.cluster_rank.unwrap();
                    let [rows, size] = [self.index(body, dimensions[0])?, self.index(body, bytes)?];
                    let rows = append(body, arith::muli(rank, rows, self.location)?)?;
                    starts[0] = append(body, arith::addi(starts[0], rows, self.location)?)?;
                    let offset = append(body, arith::muli(rank, size, self.location)?)?;
                    let word = self.mlir_context.signless_integer_type(32);
                    let offset = append(body, arith::index_castui(offset, word, self.location)?)?;
                    address = append(body, arith::addi(address, offset, self.location)?)?;
                }

                let destination = self.shared_pointer_at(body, address)?;
                match load.matrix {
                    Some(matrix) if matches!(matrix.window(), TmaWindow::Rows(_)) => {
                        let window = self.window(body, source, &starts, &dimensions)?;
                        let starts = self.matrix_origin(body, &window)?;
                        let mode = if load.shared { TmaLoad::Multicast } else { TmaLoad::Tile };
                        self.copy_matrix(body, matrix, &starts, destination, ready, mode)
                    }
                    Some(matrix) => {
                        // Apply the channel offset only after testing the original tile for padding.
                        if load.channel_stride != 0 {
                            self.shift_channels(body, &mut starts, load.channel_stride)?;
                        }
                        self.copy_matrix(body, matrix, &starts, destination, ready, matrix_mode)
                    }
                    None => {
                        let source = self.window(body, source, &starts, &dimensions)?;
                        self.bulk_copy(body, &source, destination, ready, bytes, load.shared)
                    }
                }
            };

            if let Some(valid) = valid {
                self.when(block, valid, copy)?;
            } else {
                copy(block)?;
            }
        }

        Ok(())
    }

    /// Fills a padded slot if its tile lies outside the source window and returns the predicate for a valid tile.
    ///
    /// Returns `None` if the load never needs padding. Otherwise, the tile is either transferred as a whole or filled
    /// locally. The caller must use the same predicate to guard the transfer and its contribution to the transaction
    /// count. Set `bulk` if only the copy issuer runs this code. Otherwise, the function elects that thread for the
    /// fill.
    pub(super) fn prepare_pipeline_load(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        load: &PipelineLoad,
        source: &Reference<'c, 't>,
        starts: &[KernelValue<'c, 't>],
        address: KernelValue<'c, 't>,
        bulk: bool,
    ) -> Result<Option<KernelValue<'c, 't>>, Error> {
        let Some(padding) = load.padding else { return Ok(None) };
        let mut valid = None;
        for ((start, &coordinate), &extent) in load.starts.iter().zip(starts).zip(&source.shape) {
            if start.maximum < extent {
                continue;
            }
            let end = self.index(block, extent)?;
            let inside = append(
                block,
                arith::cmpi(coordinate, end, IntegerComparisonPredicate::UnsignedLessThan, self.location)?,
            )?;
            valid = Some(match valid {
                None => inside,
                Some(previous) => append(block, arith::andi(previous, inside, self.location)?)?,
            });
        }

        let one = self.integer(block, 1, 1)?;
        let mut invalid = append(block, arith::xori(valid.unwrap(), one, self.location)?)?;
        if !bulk {
            // Several threads issue ordinary copies, but only the copy issuer fills an invalid slot.
            let issuer = self.index(block, self.copy_issuer() as usize)?;
            let elected =
                append(block, arith::cmpi(self.thread, issuer, IntegerComparisonPredicate::Equal, self.location)?)?;
            invalid = append(block, arith::andi(invalid, elected, self.location)?)?;
        }

        self.when(block, invalid, |body| self.fill_tile(body, load, address, padding))?;

        Ok(valid)
    }

    /// Returns the original entry of the index table at position `table` in a published slot, at the width of its
    /// element type. This includes the entry of an iteration whose dependent tile needed padding.
    pub(super) fn product_table_entry(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        slot: KernelValue<'c, 't>,
        table: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let pointer = self.table_pointer(block, pipeline, slot, table)?;
        let word = self.mlir_context.signless_integer_type(32);
        let value = append(block, llvm::load(pointer, word, Some(4), false, self.location)?)?;
        match pipeline.tables[table].data_type.bit_width() {
            32 => Ok(value),
            width => {
                append(block, arith::trunci(value, self.mlir_context.signless_integer_type(width), self.location)?)
            }
        }
    }

    /// Returns a pointer to the 32-bit word of one table in a slot. The words follow all copied tiles.
    fn table_pointer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        slot: KernelValue<'c, 't>,
        table: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let address = self.add_offset(block, slot, pipeline.total_bytes() + 4 * table)?;
        self.shared_pointer_at(block, address)
    }

    /// Fills an invalid tile from the single producer thread with aligned 16-byte stores of the original element bits.
    fn fill_tile(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        load: &PipelineLoad,
        address: KernelValue<'c, 't>,
        padding: u64,
    ) -> Result<(), Error> {
        let width = load.tile.data_type().bit_width();
        let source = self.integer(block, width, padding)?;
        let element = self.mlir_context.signless_integer_type(width);
        let dimensions = [VectorTypeDimension::Fixed(128 / width)];
        let result_type = self.mlir_context.vector_type(element, &dimensions, self.location)?.as_ref();
        let value = append(block, vector::broadcast(BroadcastArguments { source, result_type }, self.location)?)?;

        let start = self.integer(block, 32, 0)?;
        let end = self.integer(block, 32, load.bytes() as u64)?;
        let step = self.integer(block, 32, 16)?;
        let mut body =
            self.mlir_context.block(&[(self.mlir_context.signless_integer_type(32).as_ref(), self.location)]);
        let offset = body.argument(0)?.as_ref();
        let destination = append(&mut body, arith::addi(address, offset, self.location)?)?;
        let pointer = self.shared_pointer_at(&mut body, destination)?;
        body.append_operation(llvm::store(value, pointer, Some(16), false, self.location)?)?;
        body.append_operation(scf::r#yield(&[], self.location)?)?;
        block.append_operation(scf::r#for(start, end, step, &[], false, body.try_into()?, self.location)?)?;

        // Padding can feed a matrix instruction through the asynchronous proxy.
        self.fence_async_shared(block)
    }

    /// Reads the entry of every index table for the given counter value, in table order. The caller emits this inside
    /// the same trip count guard as the dependent transfers. A later table can use the entry of an earlier one.
    pub(super) fn pipeline_rows<'o>(
        &'o self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        carry: impl Fn(usize) -> &'o Lowered<'c, 't> + Copy,
        index: KernelValue<'c, 't>,
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let mut rows = Vec::with_capacity(pipeline.tables.len());
        for table in &pipeline.tables {
            let source = carry(table.source).reference();
            let mut offset = source.offset;
            for (start, &stride) in table.starts.iter().zip(&source.strides) {
                let coordinate = self.pipeline_start(block, start, carry, index, &rows)?;
                let stride = self.index(block, stride)?;
                let step = append(block, arith::muli(coordinate, stride, self.location)?)?;
                offset = append(block, arith::addi(offset, step, self.location)?)?;
            }
            let value = self.load(block, &source.buffer, offset)?;
            rows.push(append(block, arith::index_castui(value, self.mlir_context.index_type(), self.location)?)?);
        }
        Ok(rows)
    }

    /// Selects the complete source window of a [direct load](PipelineLoad::is_direct) in the current iteration.
    pub(super) fn pipeline_window<'o>(
        &'o self,
        block: &mut DetachedBlock<'c, 't>,
        load: &PipelineLoad,
        carry: impl Fn(usize) -> &'o Lowered<'c, 't> + Copy,
        index: KernelValue<'c, 't>,
    ) -> Result<Reference<'c, 't>, Error> {
        let starts = self.pipeline_starts(block, load, carry, index, &[])?;
        let shape = load.tile.static_shape().unwrap();
        self.window(block, carry(load.source).reference(), &starts, shape.dimensions())
    }

    /// Selects the window of the destination that the current iteration writes.
    pub(super) fn pipeline_store_window<'o>(
        &'o self,
        block: &mut DetachedBlock<'c, 't>,
        store: &PipelineStore,
        carry: impl Fn(usize) -> &'o Lowered<'c, 't> + Copy,
        index: KernelValue<'c, 't>,
    ) -> Result<Reference<'c, 't>, Error> {
        let starts = store
            .starts
            .iter()
            .map(|start| self.pipeline_start(block, start, carry, index, &[]))
            .collect::<Result<Vec<_>, _>>()?;
        self.window(block, carry(store.source).reference(), &starts, &store.block)
    }

    /// Returns the element starts of a load for one future counter value without reading any mutable loop state. A
    /// partitioned load starts at the first channel of this block, except that a matrix is shifted only after its
    /// padding check.
    pub(super) fn pipeline_starts<'o>(
        &'o self,
        block: &mut DetachedBlock<'c, 't>,
        load: &PipelineLoad,
        carry: impl Fn(usize) -> &'o Lowered<'c, 't> + Copy,
        index: KernelValue<'c, 't>,
        rows: &[KernelValue<'c, 't>],
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let mut starts = load
            .starts
            .iter()
            .map(|start| self.pipeline_start(block, start, carry, index, rows))
            .collect::<Result<Vec<_>, _>>()?;
        if load.matrix.is_none() && load.channel_stride != 0 {
            self.shift_channels(block, &mut starts, load.channel_stride)?;
        }
        Ok(starts)
    }

    /// Emits a single coordinate as `scale * index + offset`. All scalar captures are immutable for the lifetime of the
    /// loop.
    fn pipeline_start<'o>(
        &'o self,
        block: &mut DetachedBlock<'c, 't>,
        start: &Start,
        carry: impl Fn(usize) -> &'o Lowered<'c, 't>,
        index: KernelValue<'c, 't>,
        rows: &[KernelValue<'c, 't>],
    ) -> Result<KernelValue<'c, 't>, Error> {
        if start.scale == 0 {
            return self.index(block, start.offset);
        }

        let captured = |block: &mut DetachedBlock<'c, 't>, position| -> Result<_, Error> {
            Ok(match carry(position) {
                Lowered::Dimension(extent) => *extent,
                Lowered::Array(input) => {
                    let zero = self.index(block, 0)?;
                    let scalar = self.load(block, input, zero)?;
                    append(block, arith::index_castui(scalar, self.mlir_context.index_type(), self.location)?)?
                }
                _ => unreachable!(),
            })
        };

        let (offset, base) = match start.index {
            Index::Capture => unreachable!(),
            Index::Batched { divisor, base, batch, stride } => {
                let batch = captured(block, batch)?;
                let stride = self.index(block, stride)?;
                let origin = append(block, arith::muli(batch, stride, self.location)?)?;
                let divisor = self.index(block, divisor)?;
                let step = append(block, arith::divui(index, divisor, self.location)?)?;
                (Some(append(block, arith::addi(origin, step, self.location)?)?), Some(base))
            }
            Index::Input(position) => (None, Some(position)),
            Index::Reverse(position) => (Some(index), Some(position)),
            Index::Table(table, base) => (Some(rows[table]), base),
            Index::Counter(1, base) => (Some(index), base),
            Index::Counter(divisor, base) => {
                let divisor = self.index(block, divisor)?;
                (Some(append(block, arith::divui(index, divisor, self.location)?)?), base)
            }
            Index::Descending { last, divisor } => {
                let last = self.index(block, last)?;
                let divisor = self.index(block, divisor)?;
                let step = append(block, arith::divui(index, divisor, self.location)?)?;
                (Some(append(block, arith::subi(last, step, self.location)?)?), None)
            }
            Index::Masked(mask, base) => {
                let mask = self.index(block, mask)?;
                (Some(append(block, arith::andi(index, mask, self.location)?)?), base)
            }
        };

        let mut value = if let Some(position) = base {
            let base = captured(block, position)?;
            if let Some(offset) = offset {
                if matches!(start.index, Index::Reverse(_)) {
                    let one = self.index(block, 1)?;
                    let last = append(block, arith::subi(base, one, self.location)?)?;
                    append(block, arith::subi(last, offset, self.location)?)?
                } else {
                    append(block, arith::addi(base, offset, self.location)?)?
                }
            } else {
                base
            }
        } else {
            offset.unwrap()
        };

        if start.scale != 1 {
            let scale = self.index(block, start.scale)?;
            value = append(block, arith::muli(value, scale, self.location)?)?;
        }

        if start.offset != 0 {
            let offset = self.index(block, start.offset)?;
            value = append(block, arith::addi(value, offset, self.location)?)?;
        }

        Ok(value)
    }
}

/// The two ways of planning a loop, which differ in what happens to a load that cannot run ahead.
enum CopySchedule<'a> {
    /// Keep the load in its own iteration and report the reason in `decisions`. A `bulk_launch` allows tiles that
    /// only a bulk copy can transfer. When two blocks share a program, every prefetched tile needs a bulk copy.
    Ordinary { decisions: &'a mut HashMap<InstructionId, LoopLoad>, bulk_launch: Option<Launch>, runtime_start: bool },

    /// Reject the loop unless every tile runs ahead. Only the loads in `swizzled` arrive as swizzled matrices. With
    /// `strided`, a tensor map can copy the rows of any other matrix that is not contiguous in its parameter. A
    /// `reducing` loop uses direct windows and a separate destination for the reduction.
    Product { swizzled: &'a [ValueId], strided: bool, reducing: bool },
}

/// A tile that the body of a product loop writes in every iteration, either as a complete store or as a reduction.
///
/// `plan_copies` builds it. The computation warps write a complete store. The two-block schedules issue the reduction
/// into the window from [`Lowering::pipeline_store_window`].
pub(super) struct PipelineStore {
    /// Stored array.
    value: AtomId,

    /// Position of the destination reference in the loop state.
    source: usize,

    /// Extents of the written window in elements.
    block: Vec<usize>,

    /// First element along each axis, relative to the destination window.
    starts: Vec<Start>,
}

impl PipelineStore {
    /// Returns the stored array.
    pub(super) fn value(&self) -> AtomId {
        self.value
    }

    /// Returns the position of the destination reference in the loop state.
    pub(super) fn source(&self) -> usize {
        self.source
    }
}

/// A read-only parameter that supplies one scalar index per iteration for the coordinates of other tiles.
#[derive(Clone)]
struct IndexTable {
    /// Load instruction in the body.
    instruction: InstructionId,

    /// Index produced by the load.
    output: AtomId,

    /// Position of the table reference in the loop state.
    source: usize,

    /// Element type of the table (i.e., `U8` or `U32`).
    data_type: DataType,

    /// First element along each axis, relative to the source window.
    starts: Vec<Start>,
}

/// The variable part of a [`Start`], available to the producer before the loop body runs. Input positions refer to the
/// loop state.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Index {
    /// A bound in the enclosing region. The loop receives the computed value through one immutable input.
    Capture,

    /// Future induction value divided by a positive stride, optionally added to an invariant input.
    Counter(usize, Option<usize>),

    /// A bounded counter within a batch, shifted by a second captured input times a constant.
    Batched { divisor: usize, base: usize, batch: usize, stride: usize },

    /// The last tile number minus the quotient of the future induction value and a positive divisor.
    Descending { last: usize, divisor: usize },

    /// An unchanged exclusive limit minus one, then minus the future induction value.
    Reverse(usize),

    /// Bits selected from the future induction value, optionally added to an invariant input.
    Masked(usize, Option<usize>),

    /// Position of an unchanged dimension or scalar.
    Input(usize),

    /// The entry of the selected table for this iteration, optionally added to an invariant input.
    Table(usize, Option<usize>),
}

/// A non-negative element start of the form `scale * index + offset`.
///
/// For example, a loop that reads tiles of 128 rows at `128 * step + 64` for `step` in `0..4` has the counter as its
/// index, scale 128, offset 64 and maximum 448. The producer evaluates the same expression for a future counter.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct Start {
    /// Variable part of this coordinate.
    index: Index,

    /// Multiplier of the selected index. A zero multiplier represents a constant.
    scale: usize,

    /// Constant displacement in elements.
    offset: usize,

    /// Inclusive upper bound of the whole expression over the entire counter range.
    maximum: usize,

    /// Cap applied by a masked indirect load, in elements. The original upper bound still checks arithmetic overflow.
    limit: Option<usize>,
}

impl Start {
    /// Returns the coordinate before scaling or adding a constant.
    fn new(index: Index, maximum: usize) -> Self {
        Self { index, scale: 1, offset: 0, maximum, limit: None }
    }

    /// Returns whether the coordinate is always zero.
    pub(super) fn is_zero(&self) -> bool {
        self.scale == 0 && self.offset == 0
    }

    /// Returns an exact displacement when no runtime coordinate or masked limit contributes to this start.
    pub(super) fn constant_value(&self) -> Option<usize> {
        (self.scale == 0 && self.limit.is_none()).then_some(self.offset)
    }

    /// Whether every possible coordinate, including the masked limit, falls on a tile boundary. A coordinate that can
    /// only be zero does so with any scale.
    pub(super) fn is_multiple_of(&self, size: usize) -> bool {
        self.maximum == 0
            || self.scale.is_multiple_of(size)
                && self.offset.is_multiple_of(size)
                && self.limit.is_none_or(|limit| limit.is_multiple_of(size))
    }

    /// Returns an exact constant independent of the loop state.
    fn constant(value: usize) -> Self {
        Self { index: Index::Counter(1, None), scale: 0, offset: value, maximum: value, limit: None }
    }

    /// Applies the cap of a minimum or a masked selection to this coordinate.
    ///
    /// Returns the coordinate unchanged if it cannot exceed the constant `limit`. Otherwise, only an indirect
    /// coordinate keeps the cap and all others return `None`. The window check must prove that the cap is the first
    /// invalid start.
    fn capped(mut self, limit: Self) -> Option<Self> {
        if limit.scale != 0 || limit.limit.is_some() {
            return None;
        }
        if self.maximum > limit.offset {
            if !matches!(self.index, Index::Table(..)) || self.limit.is_some() {
                return None;
            }
            self.limit = Some(limit.offset);
        }
        Some(self)
    }
}

/// Recognizes `last - counter` when `last` is the invariant loop limit minus one.
///
/// The induction proof supplies the position of the actual limit and the caller checks the counter. Every issued copy
/// has `counter < limit`, so neither subtraction can underflow, even when the limit can be zero. A trip budget can clip
/// the loop before it reaches the limit, but cannot bound the first tile of this traversal. Its upper bound must come
/// from the captured value.
fn reverse_start<Extension: KernelExtension>(
    definition: &KernelDefinition<Extension>,
    body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    position: usize,
    last: AtomId,
    starts: &[Option<Start>],
) -> Option<Start> {
    let input = body.input_ids()[position];
    if body.atoms()[input.index()].r#type().as_array_type().ok()?.data_type() != DataType::U32 {
        return None;
    }

    let program = definition.body();
    let producer = program.instruction(program.producer(ValueId::new(body.id(), last)).ok()??).ok()?;
    let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Sub(_))) = producer.operation() else {
        return None;
    };

    let [limit, one] = producer.inputs() else { return None };
    if *limit != input || starts[one.index()]?.constant_value()? != 1 {
        return None;
    }

    Some(Start::new(Index::Reverse(position), starts[input.index()]?.maximum.checked_sub(1)?))
}

/// Proves that adding an invariant base to the counter of a reducing loop stays below an exclusive end.
///
/// A limit of `extent - base` visits the remaining tiles of the array. For a dynamic end, the limit must be
/// `min(max(end, base), extent) - base`. The lower clamp prevents unsigned wraparound and the upper clamp bounds
/// every executed iteration. Multiplying either limit by a positive factor permits the same proof for the counter
/// divided by that factor.
///
/// Returns the loop position of the base, the inclusive maximum of the sum and the factor. If the limit has another
/// form, the function returns `None` and `plan_copies` does not accept a sum of the counter and an input.
fn counter_base<Extension: KernelExtension>(
    definition: &KernelDefinition<Extension>,
    id: InstructionId,
    limit: usize,
    captures: &[Option<Start>],
) -> Option<(usize, usize, usize)> {
    let program = definition.body();
    let instruction = program.instruction(id).ok()?;
    let entry = program.entry_region_ref();
    let limit = instruction.inputs()[limit];
    let r#type = entry.atoms()[limit.index()].r#type();
    let producer = |atom| {
        let operation = program.instruction(program.producer(ValueId::new(id.region(), atom)).ok()??).ok()?;
        let KernelOperation::Portable(ArrayIrOperation::Array(array)) = operation.operation() else { return None };
        operation
            .inputs()
            .iter()
            .all(|input| entry.atoms()[input.index()].r#type() == r#type)
            .then_some((array, operation.inputs()))
    };

    let (limit, divisor) = if let (ArrayOperation::Mul(_), [count, factor]) = producer(limit)? {
        let factor = integer_literal(array_literal(definition, ValueId::new(id.region(), *factor))?)?;
        if factor == 0 || r#type.as_array_type().ok()?.data_type() != DataType::U32 {
            return None;
        }
        (*count, factor)
    } else {
        (limit, 1)
    };
    let (ArrayOperation::Sub(_), [end, base]) = producer(limit)? else { return None };
    let extent = if let Some(array) = array_literal(definition, ValueId::new(id.region(), *end)) {
        integer_literal(array)?
    } else {
        let (ArrayOperation::Min(_), [lower, extent]) = producer(*end)? else { return None };
        let (ArrayOperation::Max(_), inputs) = producer(*lower)? else { return None };
        if !inputs.contains(base) {
            return None;
        }
        integer_literal(array_literal(definition, ValueId::new(id.region(), *extent))?)?
    };
    if captures[base.index()]?.maximum > extent || extent.checked_mul(divisor)? > u32::MAX as usize {
        return None;
    }

    let position = instruction.inputs().iter().position(|input| input == base)?;
    let body = program.region_ref(instruction.regions()[1]).ok()?;
    (body.input_ids()[position] == body.output_ids()[position]).then_some((position, extent.checked_sub(1)?, divisor))
}

/// Returns one entry per atom of the region with the coordinates of its integer constants. The callers then add the
/// remaining coordinates in instruction order.
pub(super) fn literals<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
) -> Vec<Option<Start>> {
    region
        .atoms()
        .iter()
        .map(|atom| match atom.as_constant()? {
            ArrayIrValue::Array(array) => integer_literal(array).map(Start::constant),
            ArrayIrValue::Dimension(value) => Some(Start::constant(value.extent())),
            ArrayIrValue::Reference(_) => None,
        })
        .collect()
}

/// Returns the position of the kernel parameter that a reference names, or `None` if it cannot be proven.
pub(super) fn source_parameter<Extension: KernelExtension>(
    definition: &KernelDefinition<Extension>,
    source: ValueId,
) -> Option<usize> {
    let source = reference_source(definition, source)?;
    let entry = definition.body().entry_region_ref();
    if source.region() != entry.id() {
        return None;
    }
    entry.input_ids().iter().position(|&input| input == source.atom())
}

/// Follows a captured reference to its allocation or entry input through single-use bounded loop bodies. A shared body
/// could receive a different parameter or scratch allocation at each call.
pub(super) fn reference_source<Extension: KernelExtension>(
    definition: &KernelDefinition<Extension>,
    mut source: ValueId,
) -> Option<ValueId> {
    let program = definition.body();
    while source.region() != program.entry() {
        let region = program.region(source.region()).ok()?;
        let Some(position) = region.input_ids().iter().position(|&input| input == source.atom()) else { break };

        let analysis = definition.references().analysis().analysis();
        let mut bindings = analysis.region_input_bindings().iter().filter(|binding| binding.input() == source);
        let binding = bindings.next()?;
        if bindings.next().is_some() || binding.region_index() != 1 {
            return None;
        }
        let parent = program.instruction(binding.instruction()).ok()?;
        let KernelOperation::Portable(ArrayIrOperation::While(operation)) = parent.operation() else { return None };
        operation.iteration_bound()?;
        source = ValueId::new(binding.instruction().region(), parent.inputs()[position]);
    }
    Some(source)
}

/// Returns the array behind a literal, or `None` for any other value. The authoring API can represent a literal as
/// either a constant atom or a constant instruction.
pub(super) fn array_literal<Extension: KernelExtension>(
    definition: &KernelDefinition<Extension>,
    value: ValueId,
) -> Option<&Array> {
    let program = definition.body();
    let region = program.region(value.region()).ok()?;
    if let Atom::Constant(ArrayIrValue::Array(array)) = &region.atoms()[value.atom().index()] {
        return Some(array);
    }
    let producer = program.instruction(program.producer(value).ok()??).ok()?;
    let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(value))) = producer.operation()
    else {
        return None;
    };
    Some(value.value())
}

/// Returns the non-negative value of a scalar integer literal, or `None` for any other array.
fn integer_literal(array: &Array) -> Option<usize> {
    let r#type = array.r#type();
    if r#type.rank() != 0 || !r#type.data_type().is_integer() {
        return None;
    }
    array.concretize().ok()
}

/// Propagates a single affine coordinate through one instruction with pure arithmetic or a proven scalar conversion.
///
/// Returns `None` if the output does not have the form of a [`Start`]. The bounds must hold at each intermediate
/// result, since a wrapped scalar or a failing conversion could change the source address. The `starts` hold the
/// coordinates of the preceding atoms, and `comparisons` holds the inputs of each preceding less-than comparison so
/// that a selection between the same two inputs is recognized as a minimum.
fn start<Extension: KernelExtension>(
    body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    instruction: &Instruction<KernelOperation<Extension>>,
    starts: &[Option<Start>],
    comparisons: &[Option<&[AtomId]>],
) -> Option<Start> {
    let KernelOperation::Portable(operation) = instruction.operation() else { return None };
    let output = instruction.outputs()[0];
    let inputs = instruction.inputs();
    let result = match (operation, inputs) {
        (ArrayIrOperation::Array(ArrayOperation::Constant(value)), []) => {
            Start::constant(integer_literal(value.value())?)
        }
        (ArrayIrOperation::Dimension(DimensionOperation::Constant(value)), []) => {
            Start::constant(value.value().extent())
        }
        (ArrayIrOperation::DimensionFromScalar(conversion), [input]) => {
            let start = starts[input.index()]?;
            let data_type = body.atoms()[input.index()].r#type().as_array_type().ok()?.data_type();
            let range = conversion.input_extent_range(data_type)?;
            let upper = start.limit.unwrap_or(start.maximum);
            (range.contains(&start.offset.min(upper)) && range.contains(&upper)).then_some(start)?
        }
        (ArrayIrOperation::DimensionToScalar(_), [input]) => starts[input.index()]?,
        (ArrayIrOperation::Array(ArrayOperation::Reshape(_)), [input]) => starts[input.index()]?,
        (ArrayIrOperation::Array(ArrayOperation::ConvertElementType(conversion)), [input]) if !conversion.bitcast() => {
            starts[input.index()]?
        }
        (ArrayIrOperation::Array(ArrayOperation::Select(_)), [predicate, value, limit])
            if comparisons.get(predicate.index()).copied().flatten() == Some(&inputs[1..])
                && body.atoms()[value.index()].r#type() == body.atoms()[limit.index()].r#type() =>
        {
            starts[value.index()]?.capped(starts[limit.index()]?)?
        }
        (ArrayIrOperation::Array(ArrayOperation::Sub(_)), [left, right])
            if body.atoms()[output.index()].r#type().as_array_type().ok()?.data_type() == DataType::U32 =>
        {
            // Subtraction has to agree in `U32` and in the wider index type used by the copy warp. Check the entire
            // range of future counters before applying any tile size or displacement.
            let last = starts[left.index()]?.constant_value()?;
            let Start { index: Index::Counter(divisor, None), scale: 1, offset: 0, maximum, limit: None } =
                starts[right.index()]?
            else {
                return None;
            };

            if maximum > last {
                return None;
            }

            Start::new(Index::Descending { last, divisor }, last)
        }
        (ArrayIrOperation::Array(operation @ (ArrayOperation::Div(_) | ArrayOperation::And(_))), [left, right])
            if body.atoms()[output.index()].r#type().as_array_type().ok()?.data_type() == DataType::U32 =>
        {
            let Start { index: Index::Counter(1, None), scale: 1, offset: 0, maximum, .. } = starts[left.index()]?
            else {
                return None;
            };
            let Start { scale: 0, offset, .. } = starts[right.index()]? else { return None };
            if matches!(operation, ArrayOperation::Div(_)) {
                Start::new(Index::Counter(offset, None), maximum.checked_div(offset)?)
            } else {
                Start::new(Index::Masked(offset, None), maximum.min(offset))
            }
        }
        (_, [left, right]) => {
            let (mut value, mut constant) = (starts[left.index()]?, starts[right.index()]?);
            if constant.scale != 0 && value.scale == 0 {
                (value, constant) = (constant, value);
            }
            match operation {
                ArrayIrOperation::Array(ArrayOperation::Add(_))
                | ArrayIrOperation::Dimension(DimensionOperation::Add(_)) => {
                    if value.limit.is_some() || constant.limit.is_some() {
                        return None;
                    }

                    // Two captures may vary independently. Keep an alignment only when both terms share it.
                    // Inside the loop, the issuer must reproduce the addition from a base and a table entry.
                    if constant.scale != 0 {
                        value.index = match (value.index, constant.index) {
                            (Index::Capture, Index::Capture) => {
                                if !constant.scale.is_multiple_of(value.scale) {
                                    value.scale = 1;
                                }
                                Index::Capture
                            }
                            (Index::Input(base), Index::Counter(stride, None))
                            | (Index::Counter(stride, None), Index::Input(base))
                                if value.scale == 1 && constant.scale == 1 =>
                            {
                                Index::Counter(stride, Some(base))
                            }
                            (Index::Input(batch), Index::Counter(divisor, Some(base))) if constant.scale == 1 => {
                                let stride = replace(&mut value.scale, 1);
                                Index::Batched { divisor, base, batch, stride }
                            }
                            (Index::Counter(divisor, Some(base)), Index::Input(batch)) if value.scale == 1 => {
                                Index::Batched { divisor, base, batch, stride: constant.scale }
                            }
                            (Index::Input(base), Index::Masked(mask, None))
                            | (Index::Masked(mask, None), Index::Input(base))
                                if value.scale == 1 && constant.scale == 1 =>
                            {
                                Index::Masked(mask, Some(base))
                            }
                            (Index::Input(base), Index::Table(table, None))
                            | (Index::Table(table, None), Index::Input(base))
                                if value.scale == 1 && constant.scale == 1 =>
                            {
                                Index::Table(table, Some(base))
                            }
                            _ => return None,
                        };
                    }
                    value.offset = value.offset.checked_add(constant.offset)?;
                    value.maximum = value.maximum.checked_add(constant.maximum)?;
                }
                ArrayIrOperation::Array(ArrayOperation::Mul(_))
                | ArrayIrOperation::Dimension(DimensionOperation::Mul(_))
                    if constant.scale == 0 && constant.limit.is_none() =>
                {
                    value.scale = value.scale.checked_mul(constant.offset)?;
                    value.offset = value.offset.checked_mul(constant.offset)?;
                    value.maximum = value.maximum.checked_mul(constant.offset)?;
                    value.limit = value.limit.map(|limit| limit * constant.offset);
                }
                ArrayIrOperation::Dimension(DimensionOperation::Min(_)) => value = value.capped(constant)?,
                _ => return None,
            }
            value
        }
        _ => return None,
    };

    if let ArrayIrType::Array(array) = body.atoms()[output.index()].r#type().as_ref() {
        let data_type = array.data_type();
        let bits = data_type.bit_width() - usize::from(data_type.is_signed());
        if !data_type.is_integer() || array.rank() != 0 || (result.maximum as u128) >= 1u128 << bits {
            return None;
        }
    }

    Some(result)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::rc::Rc;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, And, Compare, Context as CoreContext, ConvertElementType, DimensionBounds, DimensionFromScalarOperation,
        DimensionValue, DimensionVariable, Minimum, Mul, ProgramError, ReferenceRead, ReferenceWrite, Reshape,
        ValueProjection, bf16,
    };
    use ryft_kernels::{
        Grid, GridAxis, KernelCallOperation, KernelCompiler, KernelContextExtension, KernelInstructionLocation,
        KernelParameter, KernelSchedule, KernelSetting, MappingExpression, ParameterWindow, TileLoadOperation,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{Context, Operation, Type, Value};

    use crate::kernels::gpu::authoring::{tmem_matmul, trace_event};
    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, evaluate, integer_constant, loop_id, lowering, producer,
    };
    use crate::kernels::gpu::lowering::{Buffer, Plan, ScalarView, Storage, module};
    use crate::kernels::gpu::operations::GpuOperation;
    use crate::kernels::gpu::tests::{named_operations, operations};
    use crate::kernels::gpu::{Compiler, Mma, Options, Target};

    use super::*;

    /// Plans the first loop in a test kernel with up to four stages.
    fn plan(definition: &KernelDefinition) -> Option<Pipeline> {
        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region_ref();
        let id = loop_id(definition);
        plan_loop(
            &kernel,
            id,
            kernel.loop_bounds(id),
            4,
            &capture_starts(entry, None),
            Some(Launch::new(32).unwrap()),
            &mut HashMap::new(),
        )
    }

    #[test]
    fn test_panel_columns() {
        for (data_type, columns, group) in [
            (DataType::BF16, 128, 64),
            (DataType::BF16, 96, 32),
            (DataType::BF16, 48, 16),
            (DataType::F8E4M3FN, 64, 64),
            (DataType::F8E4M3FN, 32, 32),
        ] {
            assert_eq!(panel_columns(data_type, columns), group);
        }

        // No group divides these rows, so the caller rejects the matrix.
        assert_eq!(panel_columns(DataType::BF16, 24), 64);
    }

    #[test]
    fn test_matrix_copy_rows() {
        // Copies a tile from the given source and window columns. The tile starts at the last argument.
        let rows = |source: usize, window: usize, tile: [usize; 2], column: usize| {
            let source = ArrayType::new_static(DataType::F32, [tile[0], source]);
            let window = ParameterWindow::BlockIndices {
                block_shape: vec![tile[0], window],
                boundary: BoundaryPolicy::InBounds,
                indices: vec![MappingExpression::Constant(0); 2],
            };
            let parameters = vec![(source, KernelParameterAccess::ReadOnly, window)];
            let call = KernelCallOperation::from_windows(Grid::empty(), parameters, vec![]).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
            let start =
                Start { index: Index::Counter(0, None), scale: 0, offset: column, maximum: column, limit: None };
            MatrixCopy::rows(&definition.verify().unwrap(), 0, &tile, &start).map(MatrixCopy::window)
        };
        assert_eq!(rows(256, 192, [8, 64], 64), Some(TmaWindow::Rows([8, 64])));
        assert_eq!(rows(1024, 1024, [256, 512], 256), Some(TmaWindow::Rows([256, 512])));

        // Each tile breaks one requirement, namely at most 256 rows and 256 groups of columns, groups of 16-byte units,
        // a multiple of 128 bytes and complete groups in the tile, the source, the window and the start.
        for (source, window, tile, column) in [
            (256, 192, [257, 64], 64),
            (131584, 131584, [1, 65792], 0),
            (24, 12, [32, 6], 6),
            (64, 32, [2, 8], 8),
            (1024, 1024, [32, 300], 0),
            (200, 128, [8, 64], 64),
            (256, 100, [8, 64], 0),
            (256, 192, [8, 64], 4),
        ] {
            assert_eq!(rows(source, window, tile, column), None);
        }
    }

    #[test]
    fn test_matrix_copy_entry() {
        let grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::parallel(2)]).unwrap();
        let parameters = [
            (DataType::BF16, [255, 512], KernelParameterAccess::ReadOnly),
            (DataType::BF16, [256, 513], KernelParameterAccess::ReadOnly),
            (DataType::BF16, [256, 512], KernelParameterAccess::ReadOnly),
            (DataType::F8E4M3FN, [256, 576], KernelParameterAccess::ReadOnly),
            (DataType::F8E4M3FN, [256, 512], KernelParameterAccess::ReadOnly),
            (DataType::BF16, [256, 512], KernelParameterAccess::ReadWrite),
        ]
        .into_iter()
        .map(|(data_type, shape, access)| {
            let window = ParameterWindow::BlockIndices {
                block_shape: vec![128, 256],
                boundary: BoundaryPolicy::Masked,
                indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::GridCoordinate(1)],
            };
            (ArrayType::new_static(data_type, shape), access, window)
        })
        .collect();
        let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region_ref();
        let [partial, unaligned, complete, half_swizzle, narrow, writable] =
            [0, 1, 2, 3, 4, 5].map(|index| ValueId::new(entry.id(), entry.input_ids()[index]));

        // A complete last tile and an aligned physical row pitch are independent requirements.
        assert!(MatrixCopy::entry(&kernel, partial).is_none());
        assert!(MatrixCopy::entry(&kernel, unaligned).is_none());
        let matrix = MatrixCopy::entry(&kernel, complete).unwrap();
        assert_eq!(matrix.input(), complete);
        assert_eq!(matrix.parameter(), 2);
        assert_eq!(matrix.shape(), [128, 256]);
        assert_eq!(matrix.bytes(), 128 * 256 * 2);

        // The changing operand can be partitioned by logical rows or by channels. Both panels charge one half of the
        // physical tile, and share the same channel stride.
        let source = matrix.panel([64, 256]);
        let logical = source.folded(512, [128, 128]).unwrap();
        assert_eq!(logical.bytes(), source.bytes());
        for shape in [[64, 128], [128, 64]] {
            let panel = logical.panel(shape);
            assert_eq!(panel.group(), 64);
            assert_eq!(2 * panel.bytes(), source.bytes());
            assert_eq!(panel.window(), TmaWindow::Folded { shape, members: 2, channels: 128 });
        }
        assert!(source.folded(512, [64, 128]).is_none());
        assert!(source.folded(512, [256, 64]).is_none());
        assert!(source.folded(320, [128, 128]).is_none());
        assert!(source.folded(128, [128, 128]).is_none());

        // Another program could write the window while the copy reads it.
        assert!(MatrixCopy::entry(&kernel, writable).is_none());

        // A 64-element pitch increment is only half a swizzle for an 8-bit matrix.
        assert!(MatrixCopy::entry(&kernel, half_swizzle).is_none());
        let matrix = MatrixCopy::entry(&kernel, narrow).unwrap();
        assert_eq!(matrix.bytes(), 128 * 256);
        assert_eq!(matrix.panel([128, 128]).bytes(), 128 * 128);
        assert_eq!(matrix.panel([128, 64]).bytes(), 128 * 64);
    }

    #[test]
    fn test_matrix_copy_tile() {
        // The windows of the second parameter start at multiples of 260 rows, which copies of eight rows cannot reach.
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let parameters = [256, 260].map(|rows| {
            let window = ParameterWindow::BlockIndices {
                block_shape: vec![rows, 256],
                boundary: BoundaryPolicy::InBounds,
                indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::Constant(0)],
            };
            (ArrayType::new_static(DataType::BF16, [2 * rows, 256]), KernelParameterAccess::ReadOnly, window)
        });
        let call = KernelCallOperation::from_windows(grid, parameters.to_vec(), vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            for reference in &references {
                let context = reference.context();
                let index = [context.scalar::<i64>(1)?, context.scalar::<i64>(0)?];
                context.tile_load(reference, [64, 256], &index, None::<bf16>)?;
            }

            // The third copy reads the first parameter from row four. The last two read narrow tiles, whose groups have
            // 32 columns, from the start and the middle of a group.
            let context = references[0].context();
            for (columns, starts) in [(256, [4, 0]), (32, [0, 32]), (32, [0, 16])] {
                let load = TileLoadOperation::new(vec![64, columns], BoundaryPolicy::InBounds)?;
                let [row, column] =
                    starts.map(|start| context.lift(ArrayIrValue::Dimension(DimensionValue::constant(start)?)));
                let inputs = [references[0].clone(), row?, column?, context.scalar::<bf16>(0)?];
                context.bind(KernelOperation::TileLoad(load), vec![], &inputs)?;
            }
            Ok(())
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region_ref();
        let starts = capture_starts(entry, None);
        let tiles = |blocks| {
            (0..entry.instructions().len())
                .filter_map(|index| {
                    MatrixCopy::tile(&kernel, InstructionId::new(entry.id(), index), &starts, 1, blocks)
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            tiles(1).iter().map(|copy| copy.shape()).collect::<Vec<_>>(),
            [[64, 256], [64, 256], [64, 256], [64, 32]],
        );

        // Half of a narrow tile only needs groups of 16 columns, which both starts satisfy.
        let mut copies = tiles(2);
        assert_eq!(copies.split_off(3).iter().map(|copy| copy.shape()).collect::<Vec<_>>(), [[64, 16]; 2]);

        let swizzled = TmaWindow::Swizzled([64, 128]);
        assert_eq!(copies.iter().map(|copy| copy.window()).collect::<Vec<_>>(), [swizzled; 3]);
        assert_eq!(
            copies.iter().map(|copy| copy.interleave().window()).collect::<Vec<_>>(),
            [TmaWindow::Interleaved([64, 128]), swizzled, swizzled],
        );

        // Equal copies share their buffers. The shared copy can only interleave if both can.
        assert!(copies[0] != copies[1]);
        assert!(copies[0] == copies[2]);
        let mut shared = [copies[0]; 2];
        MatrixCopy::share(&mut shared, [copies[0], copies[2]]);
        assert_eq!(shared.map(|copy| copy.interleave().window()), [TmaWindow::Interleaved([64, 128]), swizzled]);
    }

    #[test]
    fn test_matrix_copy_packed_input() {
        let read = KernelParameterAccess::ReadOnly;
        let packed = |data_type, rows, pitch, access, channels| {
            let grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::parallel(2)]).unwrap();
            let array = ArrayType::new_static(data_type, [rows, pitch]);
            let window = ParameterWindow::BlockIndices {
                block_shape: vec![64, 512],
                boundary: BoundaryPolicy::Masked,
                indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::GridCoordinate(1)],
            };
            let call = KernelCallOperation::from_windows(grid, vec![(array, access, window)], vec![]).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
            let entry = definition.body().entry_region_ref();
            let input = ValueId::new(entry.id(), entry.input_ids()[0]);
            MatrixCopy::packed_input(&definition.verify().unwrap(), input, channels)
        };
        for (channels, groups) in [(128, 2), (256, 1)] {
            let matrix = packed(DataType::BF16, 128, 1024, read, channels).unwrap();
            assert_eq!(matrix.packed_groups(), Some(groups));
            assert_eq!(matrix.bytes(), 16384);
            assert_eq!(matrix.window(), TmaWindow::PackedRows { rows: 64 / groups, members: 512 / channels, channels });
        }
        assert!(packed(DataType::BF16, 127, 1024, read, 128).is_none());
        assert!(packed(DataType::BF16, 128, 1025, read, 128).is_none());
        assert!(packed(DataType::BF16, 128, 1024, KernelParameterAccess::ReadWrite, 128).is_none());
        assert!(packed(DataType::F16, 128, 1024, read, 128).is_none());
        for channels in [0, 64, 96, 512] {
            assert!(packed(DataType::BF16, 128, 1024, read, channels).is_none());
        }
    }

    #[test]
    fn test_pipeline_partition_matrix() {
        let parameters = [
            ArrayType::new_static(DataType::U32, [2]),
            ArrayType::new_static(DataType::BF16, [8, 512]),
            ArrayType::new_static(DataType::BF16, [4, 128]),
        ]
        .into_iter()
        .map(|array| KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap())
        .collect();
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            context.for_loop(0..2, None, references.clone(), |index, state| {
                let body = index.context();
                let column = body.tile_load(&state[0], [1], std::slice::from_ref(&index), Some(0u32))?.reshape([])?;
                body.tile_load(&state[2], [2, 128], &[index.clone(), body.scalar::<i64>(0)?], Some(0f32))?;
                body.tile_load(&state[1], [8, 256], &[body.scalar::<u32>(0)?, column], Some(0f32))?;
                Ok(state)
            })?;
            Ok(())
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region_ref();
        let (id, load) = entry
            .instructions_in_closure()
            .find(|(_, op)| matches!(op.operation(), KernelOperation::TileLoad(load) if load.block_shape() == [8, 256]))
            .unwrap();
        let matrix = ValueId::new(id.region(), load.outputs()[0]);
        let mut pipeline =
            plan_product_loop(&kernel, loop_id(&definition), 2, &capture_starts(entry, None), &[matrix], false)
                .unwrap();

        // The 512-byte load cannot precede a matrix that needs a 1024-byte aligned destination.
        let direct = pipeline.loads()[1].output();
        assert_eq!(pipeline.load_offset(matrix), Some(0));
        assert!(!pipeline.loads()[0].is_direct());
        assert!(pipeline.loads()[1].is_direct());

        // Only the tensor map can span the gaps between rows. Each group must contain whole swizzles and fit exactly.
        assert_eq!(pipeline.partition_matrix(direct, 64), None);
        assert_eq!(pipeline.partition_matrix(matrix, 32), None);
        assert_eq!(pipeline.partition_matrix(matrix, 192), None);
        assert_eq!(pipeline.partition_matrix(matrix, 128), Some(()));

        // Keep the original column index for padding while reducing the transaction and moving the next tile.
        let load = &pipeline.loads()[0];
        assert_eq!(load.starts[1].scale, 256);
        assert_eq!(load.padding, Some(0));
        assert_eq!(load.matrix().unwrap().shape(), [8, 128]);
        assert_eq!(pipeline.load_offset(direct), Some(2048));
        assert_eq!(pipeline.total_bytes(), 2560);
    }

    #[test]
    fn test_matrix_transfers_trace_event() {
        // A marker after a load must include its copy, so only a marker before both loads allows the transfers.
        for (marker, transfers) in [(0, true), (1, false), (2, false)] {
            let parameters = [
                (ArrayType::new_static(DataType::BF16, [128, 64]), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(DataType::BF16, [64, 128]), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(DataType::F32, [128, 128]), KernelParameterAccess::WriteOnly),
                (ArrayType::new_static(DataType::U64, [3]), KernelParameterAccess::ReadWrite),
            ]
            .map(|(array, access)| KernelParameter::whole_array(array, access).unwrap());
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                let zero = references[0].context().scalar::<i64>(0)?;
                let load = |index: usize, shape| {
                    if marker == index {
                        trace_event(&references[3], 1)?;
                    }

                    let tile = [zero.clone(), zero.clone()];
                    let array = zero.context().tile_load(&references[index], shape, &tile, None::<bf16>)?;
                    Ok::<_, ProgramError>(ValueProjection::<ArrayType>::into_projected(array)?)
                };
                let (left, right) = (load(0, [128, 64])?, load(1, [64, 128])?);
                if marker == 2 {
                    trace_event(&references[3], 1)?;
                }

                references[2].write(tmem_matmul(&left, &right)?.value())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let entry = definition.body().entry_region_ref();
            let is_product = |instruction| matches!(tmem_operation(instruction), Some(TmemOperation::Mma { .. }));
            let product = InstructionId::new(entry.id(), entry.instructions().iter().position(is_product).unwrap());
            let copies = matrix_transfers(&kernel, product, &capture_starts(entry, None), &atom_use_counts(entry), 1);
            assert_eq!(copies.is_some(), transfers);
        }
    }

    #[test]
    fn test_plan_loop() {
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let source = ArrayType::new_static(DataType::F32, [2, 8, 4]);
        let parameter = (source, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray);
        let call = KernelCallOperation::from_windows(grid, vec![parameter], vec![]).unwrap();
        let definition = KernelDefinition::trace(call, |(references, coordinates)| {
            let context = references[0].context();
            let state = vec![references[0].clone(), coordinates[0].clone()];
            context.for_loop(1..4, None, state, |index, state| {
                let body = index.context();
                let row = index.mul(&body.scalar::<i64>(2)?)?.add(&body.scalar::<i64>(1)?)?;
                let indices = [state[1].clone(), row, body.scalar::<i64>(0)?];
                body.tile_load(&state[0], [1, 1, 4], &indices, Some(0f32))?;
                Ok(state)
            })?;
            Ok(())
        })
        .unwrap();

        let pipeline = plan(&definition).unwrap();
        assert_eq!(pipeline.range(), 1..4);
        assert_eq!(pipeline.limit(), None);
        assert_eq!(pipeline.stages(), 3);
        assert_eq!(pipeline.loads().len(), 1);
        let load = &pipeline.loads()[0];
        assert_eq!(load.starts[0].index, Index::Input(2));
        assert_eq!(load.starts[1].scale, 2);
        assert_eq!(load.starts[1].offset, 1);
        assert_eq!(load.starts[1].maximum, 7);
    }

    #[test]
    fn test_plan_loop_shared_tiles() {
        // Plans three tiles per source. The names select what the start along each axis of a tile depends on.
        let loads = |sources: &[([usize; 2], [usize; 2], [&str; 2])]| {
            let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
            let parameters = sources.iter().map(|(shape, _, _)| {
                let source = ArrayType::new_static(DataType::F32, *shape);
                (source, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray)
            });
            let call = KernelCallOperation::from_windows(grid, parameters.collect(), vec![]).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, coordinates)| {
                let context = references[0].context();
                let state = [references.clone(), vec![coordinates[0].clone()]].concat();
                context.for_loop(0..3, None, state, |index, state| {
                    let context = index.context();
                    for (source, (_, tile, names)) in state.iter().zip(sources) {
                        let mut indices = Vec::new();
                        for name in names {
                            indices.push(match *name {
                                "counter" => index.clone(),
                                "parity" => {
                                    let counter = index.convert_element_type(DataType::U32)?;
                                    counter.and(&context.scalar::<u32>(1)?)?.convert_element_type(DataType::I64)?
                                }
                                "program" => state[sources.len()].clone(),
                                _ => context.scalar::<i64>(0)?,
                            });
                        }
                        context.tile_load(source, *tile, &indices, Some(0f32))?;
                    }
                    Ok(state)
                })?;
                Ok(())
            })
            .unwrap();

            let kernel = definition.verify().unwrap();
            let id = loop_id(&definition);
            let launch = Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap();
            let launch = launch.with_blocks_per_program(1).unwrap();
            let captures = capture_starts(definition.body().entry_region_ref(), None);
            let mut decisions = HashMap::new();
            let pipeline = plan_loop(&kernel, id, kernel.loop_bounds(id), 2, &captures, Some(launch), &mut decisions);
            let reasons = decisions.into_values().map(|load| match load {
                LoopLoad::Fallback(reason) => reason,
                _ => unreachable!(),
            });
            (pipeline, reasons.collect::<Vec<_>>())
        };

        // A contiguous tile needs no tensor map. The coordinate of the program selects the rows of the last tile, so
        // the blocks do not share it.
        let (pipeline, reasons) = loads(&[
            ([24, 64], [8, 64], ["counter", "zero"]),
            ([24, 192], [8, 64], ["counter", "counter"]),
            ([16, 192], [8, 64], ["parity", "counter"]),
            ([16, 192], [8, 64], ["program", "counter"]),
        ]);
        let pipeline = pipeline.unwrap();
        assert!(reasons.is_empty());
        assert!(pipeline.joins_before_refill() && pipeline.requires_bulk());
        assert_eq!(
            pipeline
                .loads()
                .iter()
                .map(|load| (load.shared(), load.matrix().map(MatrixCopy::window)))
                .collect::<Vec<_>>(),
            [
                (true, None),
                (true, Some(TmaWindow::Rows([4, 64]))),
                (true, Some(TmaWindow::Rows([4, 64]))),
                (false, Some(TmaWindow::Rows([8, 64]))),
            ],
        );

        // None of these tiles has two halves that one transfer each can copy.
        let halves = "a tile that both blocks need must have two halves of complete rows and 16-byte units";
        let window = "a strided tile in a cluster does not fit one tensor map transfer";
        for (source, tile, names, reason) in [
            ([21, 64], [7, 64], ["counter", "zero"], halves),
            ([21, 192], [7, 64], ["counter", "counter"], halves),
            ([24, 18], [8, 6], ["counter", "counter"], window),
            ([6, 192], [2, 16], ["counter", "counter"], window),
        ] {
            let (pipeline, reasons) = loads(&[(source, tile, names)]);
            assert!(pipeline.is_none());
            assert_eq!(reasons, [reason]);
        }
    }

    #[test]
    fn test_plan_loop_nested() {
        let source = ArrayType::new_static(DataType::F32, [12]);
        let parameters = [KernelParameterAccess::ReadWrite, KernelParameterAccess::ReadOnly]
            .into_iter()
            .map(|access| KernelParameter::whole_array(source.clone(), access).unwrap())
            .collect();
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition = |explicit_copy| {
            KernelDefinition::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                context.for_loop(0..3, None, references.clone(), |index, state| {
                    let body = index.context();
                    body.tile_load(&state[1], [4], std::slice::from_ref(&index), Some(0f32))?;
                    body.for_loop(0..2, None, state, |index, state| {
                        let body = index.context();
                        if explicit_copy {
                            let scratch = body.scratch::<f32>([12], 16)?;
                            let token = body.async_copy(&state[1], &scratch)?;
                            body.wait(&token)?;
                        }
                        for source in &state {
                            body.tile_load(source, [4], std::slice::from_ref(&index), Some(0f32))?;
                        }
                        Ok(state)
                    })
                })?;
                Ok(())
            })
            .unwrap()
        };

        // An explicit copy in the inner loop needs the outer loop's copy queue.
        assert!(plan(&definition(true)).is_none());
        let definition = definition(false);
        assert_eq!(plan(&definition).unwrap().stages(), 3);

        // The outer counter shifts the writable reference onto the read-only parameter's entry atom number.
        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region_ref();
        let (id, _) = entry
            .instructions_in_closure()
            .find(|(id, instruction)| {
                id.region() != entry.id()
                    && matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
            })
            .unwrap();
        let starts = capture_starts(entry.with_id(id.region()).unwrap(), None);
        let pipeline = plan_loop(
            &kernel,
            id,
            kernel.loop_bounds(id),
            4,
            &starts,
            Some(Launch::new(32).unwrap()),
            &mut HashMap::new(),
        )
        .unwrap();
        assert_eq!(pipeline.loads().len(), 1);
        assert_eq!(pipeline.loads()[0].source(), 2);
    }

    #[test]
    fn test_plan_loop_nested_counter() {
        /// Each row sets a different starting column for the inner loop.
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = F32, rank = 3)] source: &Array,
            #[input(data_type = U32, rank = 0)] length: &Array,
            #[output(data_type = F32, shape = [1, 1, 4])] output: &mut Array,
        ) {
            let tiles = source.tiles([1, 1, 4]).pad(0.0);
            let count = length.load();
            let mut total = zeros::<f32>([1, 1, 4]);
            let mut row = 0u32;
            #[bound(3)]
            while row < count {
                let mut column = 0u32;
                #[bound(2)]
                while column < count {
                    total += tiles.load([row, row + column, 0u32]);
                    column += 1u32;
                }
                row += 1u32;
            }
            output.store(total);
        }

        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = |rows| {
            let source = ArrayType::new_static(DataType::F32, [rows, 4, 4]);
            let definition = sum::definition(&source, &ArrayType::scalar(DataType::U32)).unwrap();
            Plan::new(&definition.verify().unwrap(), &target, &Options::default(), &schedule).unwrap()
        };

        // The inner trip count cannot bound the row on the third outer iteration.
        assert!(plan(2).pipelines.is_empty());
        let plan = plan(3);
        let pipeline = plan.pipelines.values().next().unwrap();
        let starts = &pipeline.loads()[0].starts;
        assert!(matches!(starts[0].index, Index::Input(_)));
        assert_eq!(starts[0].maximum, 2);
        assert!(matches!(starts[1].index, Index::Counter(1, Some(_))));
        assert_eq!(starts[1].maximum, 3);
    }

    #[test]
    fn test_plan_loop_index_table() {
        /// Fetch two tiles from the same row of a packed window.
        #[kernel(crate = "ryft_kernels", grid(group = 2, member = 2))]
        fn gather(
            #[input(data_type = U8, rank = 2)] table: &Array,
            #[input(data_type = U32, rank = 2)] left: &Array,
            #[input(data_type = U32, rank = 2)] right: &Array,
            #[output(data_type = U32, shape = [4, 4], block = [1, 4], index = [group * 2 + member, 0])]
            output: &mut Array,
        ) {
            let rows = table.tiles([1, 1]).pad(0);
            let x = left.tiles([1, 4]).pad(0);
            let y = right.tiles([1, 4]).pad(0);
            let head = (group as u32) * 2u32 + (member as u32);
            let base = head * 512u32;
            let first = 256u32;
            let mut sum = zeros::<u32>([1, 4]);
            for slot in 0..3 {
                let offset = rows.load([head, first + (slot as u32)]).reshape([]);
                let row = base + (first + (offset as u32));
                sum += x.load([row, 0u32]) + y.load([row, 0u32]);
            }
            output.store(sum);
        }

        let definition = |slots, rows| {
            let table = ArrayType::new_static(DataType::U8, [4, slots]);
            let values = ArrayType::new_static(DataType::U32, [rows, 4]);
            gather::definition(&table, &values, &values).unwrap()
        };

        // The table must cover all three iterations. The last byte can select a missing row in the shorter window.
        assert!(plan(&definition(258, 2048)).is_none());
        assert_eq!(plan(&definition(259, 2047)).unwrap().loads()[0].padding, Some(0));
        let definition = definition(259, 2048);
        let pipeline = plan(&definition).unwrap();
        let table = definition.body().instruction(pipeline.table_instruction().unwrap()).unwrap();
        assert_eq!(table.outputs(), &[pipeline.table_entry().unwrap()]);
        assert_eq!(pipeline.loads().len(), 2);
        assert_eq!(pipeline.loads()[0].starts[0].maximum, 2047);
        assert_eq!(pipeline.loads()[0].padding, None);

        // Each issue reads just one byte for the two transfers, including during warmup.
        let mlir_context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::default().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let kernel = definition.verify().unwrap();
        let module = module(&mlir_context, &kernel, &target, &Options::default(), &schedule).unwrap().into_module();
        let byte = mlir_context.signless_integer_type(8).as_ref();
        let operations = operations(&module);
        let lookups = operations
            .iter()
            .filter(|operation| {
                operation.name().as_str() == Ok("arith.index_castui")
                    && operation.operand_value(0).unwrap().r#type().unwrap() == byte
            })
            .count();
        assert_eq!(lookups, 3);

        // The current iteration also uses the index directly, without publishing it through a shared slot.
        assert!(!operations.iter().any(|operation| {
            operation.name().as_str() == Ok("memref.store")
                && operation.operand_value(0).unwrap().r#type().unwrap() == byte
        }));
        assert_serializes(&module);
    }

    #[test]
    fn test_plan_loop_index_table_after_scalar() {
        for (scalar, table) in [(DataType::U32, DataType::U8), (DataType::U8, DataType::U32)] {
            let parameters = [
                ArrayType::new_static(scalar, [3]),
                ArrayType::new_static(table, [3]),
                ArrayType::new_static(DataType::F32, [256, 4]),
            ]
            .into_iter()
            .map(|array| KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap())
            .collect();
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                context.for_loop(0..3, None, references.clone(), |index, state| {
                    let body = index.context();
                    let slot = std::slice::from_ref(&index);
                    body.tile_load(&state[0], [1], slot, Some(0u8))?;
                    let row = body.tile_load(&state[1], [1], slot, Some(0u8))?.reshape([])?;
                    body.tile_load(&state[2], [1, 4], &[row, body.scalar::<u32>(0)?], Some(0f32))?;
                    Ok(state)
                })?;
                Ok(())
            })
            .unwrap();

            // Only the second scalar selects a row. A preceding word still has its own four-byte transfer.
            let pipeline = plan(&definition).unwrap();
            assert_eq!(pipeline.tables[0].data_type, table);
            assert_eq!(pipeline.loads().len(), 1 + usize::from(scalar == DataType::U32));
            assert_eq!(pipeline.loads().last().unwrap().starts[0].index, Index::Table(0, None));
        }
    }

    #[test]
    fn test_lowering_issue_pipeline_indexed_tiles() {
        /// Select a column of factors using a table shared by two groups of rows.
        #[kernel(crate = "ryft_kernels", grid(block = 4))]
        fn gather<const WIDE: usize>(
            #[input(data_type = U32, rank = 2)] table: &Array,
            #[input(data_type = F32, rank = 2)] factors: &Array,
            #[output(data_type = F32, shape = [4, 256], block = [1, 256], index = [block, 0])] output: &mut Array,
        ) {
            let slots = table.tiles([1, 1]).pad(0);
            let columns = factors.tiles([256, 1]).pad(1.0);
            let group = (block / 2) as u32;
            let member = (block % 2) as u32;
            let mut sum = zeros::<f32>([256, 1]);
            for slot in 0..3 {
                let index = slots.load([member, slot as u32]).reshape([]);
                #[specialize]
                let row = if WIDE == 1 { (group as u64) + (index as u64) } else { (group + index) as u64 };
                sum += columns.load([row, 0u64]);
            }
            output.store(sum.reshape([1, 256]));
        }

        let table = ArrayType::new_static(DataType::U32, [2, 3]);
        let factors = |rows| ArrayType::new_static(DataType::F32, [rows, 1]);

        // A wrapped address could refer to a different tile. A partial column needs per-element masking.
        for definition in [
            gather::definition::<0>(&table, &factors(512)).unwrap(),
            gather::definition::<1>(&table, &factors(511)).unwrap(),
        ] {
            let pipeline = plan(&definition).unwrap();
            assert!(pipeline.table_entry().is_none());
            assert_eq!(pipeline.loads().len(), 1);
            assert_eq!(pipeline.loads()[0].tile().data_type(), DataType::U32);
        }

        let definition = gather::definition::<1>(&table, &factors(512)).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let options = Options::default().with_launch(Launch::new(32).unwrap());
        let lowered = module(&context, &kernel, &target, &options, &schedule).unwrap();
        let bytes = lowered.shared_memory_bytes();
        let bulk = lowered.into_module();

        // A transfer covers all 256 rows. Each local fill still writes 16 bytes, even with one element per row.
        for copy in named_operations::<2>(&bulk, "nvvm.cp.async.bulk.shared.cluster.global") {
            assert_eq!(integer_constant(copy.operand_value(3).unwrap()), 1024);
        }
        let word = context.signless_integer_type(32);
        let vector = context.vector_type(word, &[VectorTypeDimension::Fixed(4)], context.unknown_location()).unwrap();
        for fill in named_operations::<2>(&bulk, "vector.broadcast") {
            assert_eq!(fill.result(0).unwrap().r#type().unwrap(), vector.as_ref());
            assert_eq!(integer_constant(fill.operand_value(0).unwrap()), 1f32.to_bits() as i64);
        }
        assert_serializes(&bulk);

        // Without space for the transaction barriers, invalid tiles must still skip the global load.
        let schedule = schedule.with_maximum_scratch_bytes(bytes - 1);
        let ordinary = module(&context, &kernel, &target, &options, &schedule).unwrap().into_module();
        for copy in named_operations::<2>(&ordinary, "nvgpu.device_async_copy") {
            let group = copy.parent_operation().unwrap().unwrap();
            let valid = group.parent_operation().unwrap().unwrap();
            assert_eq!(valid.name().as_str(), Ok("scf.if"));
            assert_eq!(valid.parent_operation().unwrap().unwrap().name().as_str(), Ok("scf.if"));
        }
        assert_serializes(&ordinary);
    }

    #[test]
    fn test_plan_loop_scale_rows() {
        let parameters = [
            ArrayType::new_static(DataType::U8, [96, 16]),
            ArrayType::new_static(DataType::F8E4M3FN, [96, 5]),
            ArrayType::new_static(DataType::F8E8M0FNU, [95, 4]),
            ArrayType::new_static(DataType::F8E8M0FNU, [3, 129, 4]),
            ArrayType::new_static(DataType::F8E8M0FNU, [3, 256, 1]),
        ]
        .into_iter()
        .map(|array| KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap())
        .collect();
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            context.for_loop(0..3, None, references.clone(), |index, state| {
                let body = index.context();
                let zero = body.scalar::<i64>(0)?;
                let indices = [index.clone(), zero.clone()];
                body.tile_load(&state[0], [32, 16], &indices, Some(0u8))?;
                body.tile_load(&state[1], [32, 4], &indices, Some(1u8))?;
                body.tile_load(&state[2], [32, 4], &indices, Some(1u8))?;
                let indices = [index.clone(), zero.clone(), zero];
                body.tile_load(&state[3], [1, 128, 4], &indices, Some(1u8))?;
                body.tile_load(&state[4], [1, 256, 1], &indices, Some(1u8))?;
                Ok(state)
            })?;
            Ok(())
        })
        .unwrap();

        // The fourth source's 516-byte stride precludes bulk transfers for the group. Only the first and
        // fourth tiles have complete rows wide enough for ordinary copies.
        let pipeline = plan(&definition).unwrap();
        assert_eq!(pipeline.loads().iter().map(PipelineLoad::width).collect::<Vec<_>>(), [16, 4]);
        assert_eq!(pipeline.bulk_bytes(32), None);

        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let report = Compiler.report(&kernel, &target, &Options::default(), &schedule);
        let loads = definition
            .body()
            .entry_region_ref()
            .instructions_in_closure()
            .enumerate()
            .filter(|(_, (_, instruction))| matches!(instruction.operation(), KernelOperation::TileLoad(_)))
            .collect::<Vec<_>>();
        for (position, reason) in
            [(1, "tile rows are not aligned for a 4-byte copy"), (2, "tile may extend beyond the source window")]
        {
            let (ordinal, (id, load)) = loads[position];
            let location = KernelInstructionLocation::new(id, load.provenance().clone());
            assert_eq!(
                report.settings()[&format!("instruction[{ordinal}]")],
                KernelSetting::Emulated {
                    requested: "cp.async".into(),
                    effective: format!("ordinary tile load at {location} ({reason})"),
                },
            );
        }

        // Two blocks need bulk transfers. Keep the first and fifth tiles eligible even though the fourth
        // must now stay in its iteration.
        let launch = Launch::new(32).unwrap().with_blocks_per_cluster(4).unwrap();
        let options = Options::default().with_launch(launch);
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        let pipeline = plan.pipelines.values().next().unwrap();
        assert_eq!(pipeline.bulk_bytes(32), Some(512 + 256));
        assert_eq!(
            pipeline.loads().iter().map(PipelineLoad::instruction).collect::<Vec<_>>(),
            [loads[0].1.0, loads[4].1.0]
        );

        let (ordinal, (id, load)) = loads[3];
        let location = KernelInstructionLocation::new(id, load.provenance().clone());
        let reason = "the tile needs a bulk transfer to run ahead in a cluster";
        assert_eq!(
            Compiler.report(&kernel, &target, &options, &schedule).settings()[&format!("instruction[{ordinal}]")],
            KernelSetting::Emulated {
                requested: "cp.async".into(),
                effective: format!("ordinary tile load at {location} ({reason})"),
            },
        );
    }

    #[test]
    fn test_plan_loop_runtime_start() {
        // The trip budget limits the number of transfers, but a start supplied by the caller can still
        // reach the last tile. An unrestricted signed start can also select a negative index.
        let pipeline = |data_type, rows, maximum: Option<usize>| {
            let source = ArrayType::new_static(DataType::F32, [rows, 4]);
            let parameters = [source, ArrayType::scalar(data_type), ArrayType::scalar(data_type)]
                .into_iter()
                .map(|array| KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap())
                .collect();
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let mut state = vec![references[0].clone(), references[1].read()?];
                if let Some(maximum) = maximum {
                    let maximum = context.scalar::<u32>(maximum)?.convert_element_type(data_type)?;
                    state[1] = state[1].minimum(&maximum)?;
                    state.push(references[2].read()?.minimum(&maximum)?);
                }
                context.while_loop(
                    2,
                    None,
                    state,
                    |condition, state| {
                        let limit = if let Some(limit) = state.get(2) {
                            limit.clone()
                        } else if data_type == DataType::U32 {
                            condition.scalar::<u32>(5)?
                        } else {
                            condition.scalar::<i64>(5)?
                        };
                        state[1].less_than(&limit)
                    },
                    |body, mut state| {
                        let indices = [state[1].clone(), body.scalar::<u32>(0)?];
                        body.tile_load(&state[0], [1, 4], &indices, Some(0f32))?;
                        let step =
                            if data_type == DataType::U32 { body.scalar::<u32>(1)? } else { body.scalar::<i64>(1)? };
                        state[1] = state[1].add(&step)?;
                        Ok(state)
                    },
                )?;
                Ok(())
            })
            .unwrap();
            plan(&definition)
        };

        assert!(pipeline(DataType::I64, 5, None).is_none());
        assert!(pipeline(DataType::U32, 4, None).is_none());
        let constant = pipeline(DataType::U32, 5, None).unwrap();
        assert_eq!(constant.range(), 0..5);
        assert_eq!(constant.limit(), None);
        assert_eq!(constant.stages(), 2);

        // A minimum bounds unknown unsigned values. A signed one can still be negative.
        assert!(pipeline(DataType::I64, 5, Some(5)).is_none());
        assert!(pipeline(DataType::U32, 4, Some(5)).is_none());
        assert!(pipeline(DataType::U32, 5, Some(u32::MAX as usize)).is_none());
        let bounded = pipeline(DataType::U32, 5, Some(5)).unwrap();
        assert_eq!(bounded.range(), 0..5);
        assert_eq!(bounded.limit(), Some(2));
        assert_eq!(bounded.stages(), 2);
    }

    #[test]
    fn test_plan_loop_runtime_limit() {
        let pipeline = |rows, columns, step, change_limit| {
            let source = ArrayType::new_static(DataType::BF16, [rows, columns]);
            let parameters = [source, ArrayType::scalar(DataType::I64)]
                .into_iter()
                .map(|r#type| KernelParameter::whole_array(r#type, KernelParameterAccess::ReadOnly).unwrap())
                .collect();
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let state = vec![references[0].clone(), context.scalar::<i64>(0)?, references[1].read()?];
                context.while_loop(
                    rows.div_ceil(32),
                    None,
                    state,
                    |_, state| state[1].less_than(&state[2]),
                    |body, mut state| {
                        let indices = [state[1].clone(), body.scalar::<i64>(0)?];
                        body.tile_load(&state[0], [32, 32], &indices, None::<bf16>)?;
                        state[1] = state[1].add(&body.scalar::<i64>(step)?)?;
                        if change_limit {
                            state[2] = state[1].clone();
                        }
                        Ok(state)
                    },
                )?;
                Ok(())
            })
            .unwrap();
            plan(&definition)
        };

        // The row stride restricts even an aligned tile to the widest transfer that aligns every row.
        for (columns, width) in [(32, 8), (40, 8), (36, 4), (34, 2)] {
            let plan = pipeline(224, columns, 1, false).unwrap();
            assert_eq!(plan.counter(), 1);
            assert_eq!(plan.range(), 0..7);
            assert_eq!(plan.limit(), Some(2));
            assert_eq!(plan.stages(), 4);
            let load = &plan.loads()[0];
            assert_eq!(load.source(), 0);
            assert_eq!(load.width(), width);
            assert_eq!(plan.bulk_bytes(32), (columns == 32).then_some(2048));
        }
        assert!(pipeline(224, 33, 1, false).is_none());

        // Only a loop with this many iterations needs wider integers to compute its slots.
        for (iterations, width) in [(7, 32), (u32::MAX as usize, 32), (1 << 32, 64)] {
            let plan = pipeline(32 * iterations, 32, 1, false).unwrap();
            assert_eq!(plan.range(), 0..iterations);
            assert_eq!(plan.index_width(), width);
        }

        // A later iteration could fail its checked conversion, skip a tile, or never execute.
        assert!(pipeline(223, 32, 1, false).is_none());
        assert!(pipeline(224, 32, 2, false).is_none());
        assert!(pipeline(224, 32, 1, true).is_none());
    }

    #[test]
    fn test_pipeline_split_tile() {
        let parameters = [
            ArrayType::new_static(DataType::U32, [2]),
            ArrayType::new_static(DataType::BF16, [4, 256]),
            ArrayType::new_static(DataType::BF16, [8, 256]),
        ]
        .into_iter()
        .map(|array| KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap())
        .collect();
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            context.for_loop(0..2, None, references.clone(), |index, state| {
                let body = index.context();
                let row = body.tile_load(&state[0], [1], std::slice::from_ref(&index), Some(0u32))?.reshape([])?;
                body.tile_load(&state[1], [1, 256], &[row, body.scalar::<u32>(0)?], Some(0f32))?;
                body.tile_load(&state[2], [8, 256], &[body.scalar::<u32>(0)?, body.scalar::<u32>(0)?], Some(0f32))?;
                Ok(state)
            })?;
            Ok(())
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region_ref();
        let value = |shape: [usize; 2]| {
            let mut instructions = entry.instructions_in_closure();
            let load = instructions.find(
                |(_, op)| matches!(op.operation(), KernelOperation::TileLoad(load) if load.block_shape() == shape),
            );
            let (id, load) = load.unwrap();
            ValueId::new(id.region(), load.outputs()[0])
        };
        let (tile, matrix) = (value([1, 256]), value([8, 256]));
        let starts = capture_starts(entry, None);
        let mut pipeline = plan_product_loop(&kernel, loop_id(&definition), 2, &starts, &[matrix], false).unwrap();
        assert_eq!(pipeline.total_bytes(), 512 + 4096);

        // The halves of a swizzled matrix are not contiguous.
        assert!(pipeline.split_tile(matrix, 3).is_none());
        assert_eq!(pipeline.total_bytes(), 512 + 4096);

        // Both halves look up the same row. The second one starts in the middle of the only axis with several elements.
        let halves = pipeline.split_tile(tile, 3).unwrap();
        for (half, offset) in halves.iter().zip([0, 128]) {
            let [load] = half.loads() else { panic!("expected one tile") };
            assert_eq!(load.tile, ArrayType::new_static(DataType::BF16, [1, 128]));
            assert_eq!((load.output, load.starts[1].offset, load.starts[1].maximum), (tile, offset, offset));
            assert_eq!(load.padding, Some(0));
            assert_eq!((half.stages(), half.total_bytes(), half.slot_bytes()), (3, 256, 272));
            assert_eq!(half.tables().count(), 1);
        }

        // The pipeline keeps its stages and everything else.
        assert_eq!((pipeline.stages(), pipeline.total_bytes(), pipeline.tables().count()), (2, 4096, 1));
        assert_eq!(pipeline.loads().len(), 1);
        assert!(pipeline.split_tile(tile, 3).is_none());
    }

    #[test]
    fn test_plan_product_loop() {
        /// Combine an indirect tile with a direct tile that must always transfer.
        #[kernel(crate = "ryft_kernels")]
        fn gather(
            #[input(data_type = U8, rank = 1)] table: &Array,
            #[input(data_type = F32, rank = 1)] source: &Array,
            #[input(data_type = F32, rank = 2)] direct: &Array,
            #[output(data_type = F32, shape = [8])] output: &mut Array,
        ) {
            let slots = table.tiles([1]).pad(0);
            let rows = source.tiles([8]).pad(-3.5);
            let tiles = direct.tiles([2, 4]).pad(0.0);
            let mut total = zeros::<f32>([8]);
            for index in 0..4 {
                let row = slots.load([index]).reshape([]);
                total += rows.load([row]) + tiles.load([index, 0]).reshape([8]);
            }
            output.store(total);
        }

        let pipeline = |slots, elements, columns| {
            let table = ArrayType::new_static(DataType::U8, [slots]);
            let source = ArrayType::new_static(DataType::F32, [elements]);
            let direct = ArrayType::new_static(DataType::F32, [8, columns]);
            let definition = gather::definition(&table, &source, &direct).unwrap();
            let kernel = definition.verify().unwrap();
            let entry = definition.body().entry_region_ref();
            let id = loop_id(&definition);
            plan_product_loop(&kernel, id, 4, &capture_starts(entry, None), &[], false)
        };

        // The table must fit, and every input tile must be wholly valid and contiguous or wholly padded.
        assert!(pipeline(3, 16, 4).is_none());
        assert!(pipeline(4, 20, 4).is_none());
        assert!(pipeline(4, 16, 8).is_none());

        let plan = pipeline(4, 16, 4).unwrap();
        let [indirect, direct] = plan.loads() else { panic!("expected two tiles") };
        assert_eq!(indirect.starts[0].maximum, 255 * 8);
        assert_eq!(indirect.padding, Some((-3.5f32).to_bits() as u64));
        assert_eq!(direct.padding, None);
        assert_eq!(plan.load_offset(indirect.output()), Some(0));
        assert_eq!(plan.load_offset(direct.output()), Some(32));
        assert_eq!(plan.total_bytes(), 64);
        assert_eq!(plan.slot_bytes(), 80);
    }

    #[test]
    fn test_plan_product_loop_checked_conversion() {
        let pipeline = |lower, upper| {
            let bounds = DimensionBounds::new(lower, Some(upper)).unwrap();
            let source = ArrayType::new_static(DataType::F32, [3, 32]);
            let parameter = KernelParameter::whole_array(source, KernelParameterAccess::ReadOnly).unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                context.for_loop(0..3, None, references.clone(), |index, state| {
                    let body = index.context();
                    let indices = [index.clone(), body.scalar::<i64>(0)?];
                    body.tile_load(&state[0], [1, 32], &indices, Some(0f32))?;
                    let dimension = DimensionVariable::new("position", bounds);
                    body.bind(
                        ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(dimension.into())),
                        vec![],
                        std::slice::from_ref(&index),
                    )?;
                    Ok(state)
                })?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let entry = definition.body().entry_region_ref();
            plan_product_loop(&kernel, loop_id(&definition), 2, &capture_starts(entry, None), &[], false)
        };

        // The conversion is observable even though no tile uses its result.
        assert!(pipeline(0, 3).is_some());
        assert!(pipeline(1, 3).is_none());
        assert!(pipeline(0, 2).is_none());
    }

    #[test]
    fn test_plan_product_loop_byte_tiles() {
        let pipeline = |rows, columns| {
            let parameters = [
                ArrayType::new_static(DataType::U32, [2]),
                ArrayType::new_static(DataType::U8, [512, 16]),
                ArrayType::new_static(DataType::F8E4M3FN, [512, 1]),
                ArrayType::new_static(DataType::F8E8M0FNU, [rows, columns]),
            ]
            .into_iter()
            .map(|array| KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap())
            .collect();
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                context.for_loop(0..2, None, references.clone(), |index, state| {
                    let body = index.context();
                    let row = body.tile_load(&state[0], [1], std::slice::from_ref(&index), Some(0u8))?.reshape([])?;
                    let indices = [row, body.scalar::<u32>(0)?];
                    body.tile_load(&state[1], [256, 16], &indices, Some(1u8))?;
                    body.tile_load(&state[2], [256, 1], &indices, Some(1u8))?;
                    body.tile_load(&state[3], [256, 1], &indices, Some(1u8))?;
                    Ok(state)
                })?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let entry = definition.body().entry_region_ref();
            plan_product_loop(&kernel, loop_id(&definition), 2, &capture_starts(entry, None), &[], false)
        };

        // Narrow rows must cover a complete contiguous tile. Invalid indices fill each tile with its encoding of one.
        assert!(pipeline(511, 1).is_none());
        assert!(pipeline(512, 2).is_none());
        let plan = pipeline(512, 1).unwrap();
        assert_eq!(plan.total_bytes(), 256 * 18);
        assert_eq!(plan.loads().iter().map(|load| load.padding).collect::<Vec<_>>(), [Some(1), Some(0x38), Some(0x7f)]);
    }

    #[test]
    fn test_plan_product_loop_store() {
        let pipeline = |columns, repeat, read_after_store| {
            let input = ArrayType::new_static(DataType::F32, [2, 256]);
            let output = ArrayType::new_static(DataType::F32, [2, columns]);
            let parameters = vec![
                KernelParameter::whole_array(input, KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(output, KernelParameterAccess::ReadWrite).unwrap(),
            ];
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                context.for_loop(0..2, None, references.clone(), |index, state| {
                    let body = index.context();
                    let zero = body.scalar::<i64>(0)?;
                    let indices = [index.clone(), zero.clone()];
                    let tile = body.tile_load(&state[0], [1, 256], &indices, Some(0f32))?;
                    let destination = if repeat { [zero.clone(), zero] } else { indices };
                    body.tile_store(&state[1], [1, 256], &destination, &tile)?;
                    if read_after_store {
                        body.tile_load(&state[1], [1, 256], &destination, Some(0f32))?;
                    }
                    Ok(state)
                })?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let entry = definition.body().entry_region_ref();
            plan_product_loop(&kernel, loop_id(&definition), 2, &capture_starts(entry, None), &[], false)
        };

        // The second row must still be aligned. Iterations must write disjoint tiles, and prefetching a read
        // of the updated tile would fetch the old value.
        assert!(pipeline(256, false, false).is_some());
        assert!(pipeline(257, false, false).is_none());
        assert!(pipeline(256, true, false).is_none());
        assert!(pipeline(256, false, true).is_none());
    }

    #[test]
    fn test_plan_reducing_loop() {
        /// Uses the same tile indices for a load and either an atomic addition or a reduction.
        #[kernel(crate = "ryft_kernels", grid(tile = 2))]
        fn accumulate<const LIMIT: usize, const STRIDE: usize, const STRICT: usize, const FIXED: usize>(
            #[input(data_type = F32, rank = 2)] source: &Array,
            #[input(data_type = U32, rank = 0)] end: &Array,
            #[inout(data_type = F32, rank = 2)] destination: &mut Array,
        ) {
            let rows = source.tiles([1, 256]).pad(0.0);
            let updates = destination.tiles([1, 256]);
            let first = tile as u32;
            #[specialize]
            let stop =
                if FIXED == 1 { scalar::<u32>(LIMIT) } else { end.load().maximum(first).minimum(scalar::<u32>(LIMIT)) };
            let count = (stop - first) * 2u32;
            let mut offset = 0u32;

            #[bound(4)]
            while offset < count {
                let row = first + offset / scalar::<u32>(STRIDE);
                let column = offset & 1u32;
                let values = rows.load([row, column]);
                #[specialize]
                if STRICT == 1 {
                    updates.atomic_accumulate([row, column], values);
                } else {
                    updates.reduce_sum([row, column], values);
                }
                offset += 1u32;
            }
        }

        let matrix = ArrayType::new_static(DataType::F32, [2, 512]);
        let end = ArrayType::scalar(DataType::U32);
        let definition = accumulate::definition::<2, 2, 0, 0>(&matrix, &end, &matrix).unwrap();
        let kernel = definition.verify().unwrap();
        let plan = plan_reducing_loop(&kernel, loop_id(&definition), 1, &[]).unwrap();
        assert_eq!(plan.loads()[0].starts, plan.stores()[0].starts);
        let [row, column] = plan.loads()[0].starts.as_slice() else { unreachable!() };
        assert!(matches!(row.index, Index::Counter(2, Some(_))));
        assert_eq!(column.index, Index::Masked(1, None));
        assert_eq!((row.maximum, column.maximum), (1, 256));

        let fixed = accumulate::definition::<2, 2, 0, 1>(&matrix, &end, &matrix).unwrap();
        let kernel = fixed.verify().unwrap();
        let fixed = plan_reducing_loop(&kernel, loop_id(&fixed), 1, &[]).unwrap();
        assert_eq!(fixed.loads()[0].starts, plan.loads()[0].starts);

        // Reject clipped stores, a divisor that disagrees with the limit and ordered atomic additions.
        let source = ArrayType::new_static(DataType::F32, [3, 512]);
        for definition in [
            accumulate::definition::<3, 2, 0, 0>(&source, &end, &matrix).unwrap(),
            accumulate::definition::<2, 1, 0, 0>(&matrix, &end, &matrix).unwrap(),
            accumulate::definition::<2, 2, 1, 0>(&matrix, &end, &matrix).unwrap(),
        ] {
            let kernel = definition.verify().unwrap();
            assert!(plan_reducing_loop(&kernel, loop_id(&definition), 1, &[]).is_none());
        }
    }

    #[test]
    fn test_plan_product_loop_reverse() {
        /// Visits tiles in reverse order with a selectable division before index reversal.
        #[kernel(crate = "ryft_kernels", grid(tile = 16))]
        fn reverse<const EXTENT: usize, const DIVIDE_FIRST: usize>(
            #[input(data_type = BF16, rank = 2)] source: &Array,
            #[output(data_type = BF16, shape = [16, 128], block = [1, 128], index = [tile, 0])] total: &mut Array,
        ) {
            let rows = source.tiles([1, 128]).pad(0.0);
            let reversed = scalar::<u32>(EXTENT) - (tile as u32 + 1u32);
            #[specialize]
            let count = if DIVIDE_FIRST == 1 { reversed / 2u32 + 1u32 } else { (reversed + 2u32) / 2u32 };
            let mut visit = 0u32;
            let mut sum = zeros::<bf16>([1, 128]);
            #[bound(8)]
            while visit < count {
                let row = count - 1u32 - visit;
                sum = sum + rows.load([row, 0u32]);
                visit += 1u32;
            }
            total.store(sum);
        }

        let matrix = ArrayType::new_static(DataType::BF16, [8, 128]);
        for definition in [reverse::definition::<16, 0>(&matrix), reverse::definition::<16, 1>(&matrix)] {
            let definition = definition.unwrap();
            let kernel = definition.verify().unwrap();
            let id = loop_id(&definition);
            let entry = definition.body().entry_region_ref();
            let starts = capture_starts(entry, None);
            let pipeline = plan_product_loop(&kernel, id, 3, &starts, &[], false).unwrap();
            let row = pipeline.loads()[0].starts[0];
            let position = pipeline.limit().unwrap();
            assert_eq!(row.index, Index::Reverse(position));
            assert_eq!(row.maximum, 7);
            assert!(pipeline.loads()[0].is_direct());

            let context = Context::new();
            let location = context.unknown_location();
            let index = context.index_type();
            let word = context.signless_integer_type(32);
            let mut block = context.block(&[(index.as_ref(), location), (word.as_ref(), location)]);
            let visit = block.argument(0).unwrap().as_ref();
            let count = block.argument(1).unwrap().as_ref();
            let lowering = lowering(&context, visit, visit);
            let bound = Lowered::Array(Buffer {
                owner: ValueId::new(id.region(), definition.body().instruction(id).unwrap().inputs()[position]),
                storage: Storage::View(Rc::new(ScalarView::Uniform(count))),
                r#type: ArrayType::scalar(DataType::U32),
            });
            let address = lowering
                .pipeline_start(
                    &mut block,
                    &row,
                    |p| {
                        assert_eq!(p, position);
                        &bound
                    },
                    visit,
                    &[],
                )
                .unwrap();
            for limit in 1..=8 {
                for step in 0..limit {
                    assert_eq!(evaluate(address, vec![(count, limit), (visit, step)]), limit - 1 - step);
                }
            }
        }
        // The last grid program would wrap before division. The trip budget cannot rescue that capture.
        assert!(plan(&reverse::definition::<15, 1>(&matrix).unwrap()).is_none());
    }

    #[test]
    fn test_plan_loop_reverse_limits() {
        /// Exercises a descending loop with a configurable bound and input offset.
        #[kernel(crate = "ryft_kernels")]
        fn descend<const BOUNDED: usize, const OFFSET: usize, const OTHER: usize>(
            #[input(data_type = F32, rank = 2)] source: &Array,
            #[input(data_type = U32, rank = 0)] size: &Array,
            #[output(data_type = F32, shape = [1, 128])] total: &mut Array,
        ) {
            let rows = source.tiles([1, 128]).pad(0.0);
            let other = size.load().minimum(6u32);
            #[specialize]
            let count = if BOUNDED == 1 { size.load().minimum(7u32) } else { size.load() };
            let mut visit = 0u32;
            let mut sum = zeros::<f32>([1, 128]);
            #[bound(3)]
            while visit < count {
                #[specialize]
                let row = if OTHER == 1 { other - 1u32 - visit } else { count - scalar::<u32>(OFFSET) - visit };
                sum = sum + rows.load([row, 0u32]);
                visit += 1u32;
            }
            total.store(sum);
        }

        let matrix = ArrayType::new_static(DataType::F32, [7, 128]);
        let count = ArrayType::scalar(DataType::U32);
        let definition = descend::definition::<1, 1, 0>(&matrix, &count).unwrap();
        let pipeline = plan(&definition).unwrap();
        assert_eq!(pipeline.range(), 0..3);
        assert_eq!(pipeline.loads()[0].starts[0].maximum, 6);

        // An unbounded limit gives no maximum for the first tile. A larger decrement or a different capture can
        // underflow even when the actual limit has an upper bound.
        for definition in [
            descend::definition::<0, 1, 0>(&matrix, &count),
            descend::definition::<1, 2, 0>(&matrix, &count),
            descend::definition::<1, 1, 1>(&matrix, &count),
        ] {
            assert!(plan(&definition.unwrap()).is_none());
        }
    }

    #[test]
    fn test_plan_reducing_loop_descending() {
        // Two visits per row. The load and reduction use the same descending row and alternating columns.
        /// Exercises the last tile and stride of a decreasing index expression.
        #[kernel(crate = "ryft_kernels")]
        fn descend<const LAST: usize, const DIVISOR: usize, const ORDERED: usize>(
            #[input(data_type = F32, rank = 2)] source: &Array,
            #[inout(data_type = F32, rank = 2)] destination: &mut Array,
        ) {
            let rows = source.tiles([1, 256]).pad(0.0);
            let updates = destination.tiles([1, 256]);
            let mut visit = 0u32;
            #[bound(4)]
            while visit < 4u32 {
                let row = scalar::<u32>(LAST) - visit / scalar::<u32>(DIVISOR);
                let column = visit & 1u32;
                let values = rows.load([row, column]);
                #[specialize]
                if ORDERED == 1 {
                    updates.atomic_accumulate([row, column], values);
                } else {
                    updates.reduce_sum([row, column], values);
                }
                visit += 1u32;
            }
        }

        let matrix = ArrayType::new_static(DataType::F32, [2, 512]);
        let larger = ArrayType::new_static(DataType::F32, [4, 512]);
        let definition = descend::definition::<1, 2, 0>(&matrix, &matrix).unwrap();
        let kernel = definition.verify().unwrap();
        let plan = plan_reducing_loop(&kernel, loop_id(&definition), 2, &[]).unwrap();
        assert_eq!(plan.loads()[0].starts, plan.stores()[0].starts);
        let row = plan.loads()[0].starts[0];
        assert_eq!(row.index, Index::Descending { last: 1, divisor: 2 });
        assert_eq!(row.maximum, 1);

        // Reject unsigned wrap, a clipped reduction, and ordered updates.
        for definition in [
            descend::definition::<0, 2, 0>(&matrix, &matrix).unwrap(),
            descend::definition::<1, 1, 0>(&matrix, &matrix).unwrap(),
            descend::definition::<3, 1, 0>(&larger, &matrix).unwrap(),
            descend::definition::<1, 2, 1>(&matrix, &matrix).unwrap(),
        ] {
            let kernel = definition.verify().unwrap();
            assert!(plan_reducing_loop(&kernel, loop_id(&definition), 2, &[]).is_none());
        }
    }

    #[test]
    fn test_lowering_issue_product_copies() {
        /// Only the indirect tile can need padding. Both products share a transaction barrier.
        #[kernel(crate = "ryft_kernels")]
        fn gather(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = U8, rank = 1)] table: &Array,
            #[output(data_type = F32, shape = [128, 32])] output: &mut Array,
        ) {
            let matrix = left.load();
            let tiles = right.tiles([1, 1024]).pad(0.0);
            let slots = table.tiles([1]).pad(0);
            let mut total = zeros::<f32>([128, 32]);

            // An unsigned index avoids an ordered check for negative coordinates.
            for iteration in 0..2 {
                let index = iteration as u32;
                let row = slots.load([index]).reshape([]);
                let first = tiles.load([row, 0]).reshape([4, 4, 8, 8]).transpose([1, 2, 0, 3]).reshape([32, 32]);
                let second = tiles.load([index, 0]).reshape([4, 4, 8, 8]).transpose([1, 2, 0, 3]).reshape([32, 32]);
                let values = matrix.dot::<f32>(first) as bf16;
                total += values.dot::<f32>(second);
            }
            output.store(total);
        }

        let left = ArrayType::new_static(DataType::BF16, [128, 32]);
        let right = ArrayType::new_static(DataType::BF16, [2, 1024]);
        let table = ArrayType::new_static(DataType::U8, [2]);
        let definition = gather::definition(&left, &right, &table).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let module = module(&context, &kernel, &target, &options, &schedule).unwrap().into_module();

        // The same predicate must guard the indirect copy and remove its bytes from the expected transfer.
        let [arrival] = named_operations(&module, "nvvm.mbarrier.arrive.expect_tx");
        let [indirect, direct] = named_operations(&module, "nvvm.cp.async.bulk.shared.cluster.global");
        let bytes = producer(arrival.operand_value(1).unwrap());
        assert_eq!(bytes.name().as_str(), Ok("arith.subi"));
        assert_eq!(integer_constant(bytes.operand_value(0).unwrap()), 4096);

        let skipped = producer(bytes.operand_value(1).unwrap());
        assert_eq!(skipped.name().as_str(), Ok("arith.select"));
        let guard = indirect.parent_operation().unwrap().unwrap();
        assert_eq!(guard.name().as_str(), Ok("scf.if"));
        assert_eq!(skipped.operand_value(0).unwrap(), guard.operand_value(0).unwrap());
        assert_eq!(integer_constant(skipped.operand_value(1).unwrap()), 0);
        assert_eq!(integer_constant(skipped.operand_value(2).unwrap()), 2048);
        assert_eq!(direct.parent_operation().unwrap(), arrival.parent_operation().unwrap());
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_issue_product_copies_strided_matrix() {
        /// Both products read the same tile of the second column group, in opposite orientations.
        #[kernel(crate = "ryft_kernels")]
        fn gather(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = U8, rank = 1)] table: &Array,
            #[output(data_type = F32, shape = [128, 64])] output: &mut Array,
        ) {
            let matrix = left.load();
            let tiles = right.tiles([32, 64]).pad(0.0);
            let slots = table.tiles([1]).pad(0);
            let mut total = zeros::<f32>([128, 64]);
            for iteration in 0..2 {
                let row = slots.load([iteration as u32]).reshape([]);
                let tile = tiles.load([row, 1u32]);
                let values = matrix.dot::<f32>(tile.transpose([1, 0])) as bf16;
                total += values.dot::<f32>(tile);
            }
            output.store(total);
        }

        let definition = |rows| {
            let left = ArrayType::new_static(DataType::BF16, [128, 64]);
            let right = ArrayType::new_static(DataType::BF16, [rows, 128]);
            let table = ArrayType::new_static(DataType::U8, [2]);
            gather::definition(&left, &right, &table).unwrap()
        };
        let complete = definition(64);
        let kernel = complete.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let transfer = KernelSetting::Applied("cp.async.bulk.tensor".into());
        assert!(report.settings().values().any(|setting| *setting == transfer));
        let module = module(&context, &kernel, &target, &options, &schedule).unwrap().into_module();
        let [copy] = named_operations(&module, "nvvm.cp.async.bulk.tensor.shared.cluster.global");
        assert_eq!(copy.parent_operation().unwrap().unwrap().name().as_str(), Ok("scf.if"));
        assert_serializes(&module);

        // A partial final tile needs elementwise masking, so the ordinary lowering must retain the original layout.
        let partial = definition(63);
        let kernel = partial.verify().unwrap();
        assert!(!Plan::new(&kernel, &target, &options, &schedule).unwrap().pairs_products());
    }
}
