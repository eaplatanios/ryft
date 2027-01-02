//! Direct tensor core reads of packed cells and strided matrix windows.
//!
//! A tensor memory product normally packs its right-hand side input into a separate shared buffer. That copy is
//! unnecessary when the tile already lies in shared memory as packed cells or as a strided matrix window that the
//! hardware can address. This module recognizes such tiles during planning ([`plan_tiles`]) and computes the descriptor
//! fields and offsets that address them during emission ([`TileLayout`]).
//!
//! # Supported Layouts
//!
//!   | Layout           | Element Types                       | Contracting Axis | Accepted By                     |
//!   | ---------------- | ----------------------------------- | ---------------- | ------------------------------- |
//!   | 8-by-8 cells     | `BF16`, `F16`                       | Rows or columns  | Ordinary and pipeline products  |
//!   | 8-by-16 cells    | `F8E4M3FN` elements of `MXFP8`      | Columns          | Block-scaled pipeline products  |
//!   | 128-byte swizzle | `BF16`, `F16`, `F8E4M3FN`, `F8E5M2` | Rows or columns  | Pipeline and two-block products |
//!   | 64-byte swizzle  | `F8E4M3FN`, `F8E5M2`                | Rows or columns  | Split products                  |
//!
//! WGMMA products use [`TileLayout`] too. They read the matrices that TMA copies write in groups of 128, 64 or 32 bytes
//! and the atoms that the threads [pack](TileLayout::packed_matrix) themselves.
//!
//! The following example shows a matrix of 32 rows and 64 columns in 8-by-8 cells of 16-bit elements. Cells are
//! numbered in memory order, 128 bytes apart. A cell stores its rows one after another, so each 16-byte row holds eight
//! consecutive columns.
//!
//! ```text
//!               columns 0–7   columns 8–15          columns 56–63
//!              ┌─────────────┬──────────────┬─────┬───────────────┐
//! rows 0–7     │ cell 0      │ cell 4       │  …  │ cell 28       │
//! rows 8–15    │ cell 1      │ cell 5       │  …  │ cell 29       │
//! rows 16–23   │ cell 2      │ cell 6       │  …  │ cell 30       │
//! rows 24–31   │ cell 3      │ cell 7       │  …  │ cell 31       │
//!              └─────────────┴──────────────┴─────┴───────────────┘
//! ```
//!
//! In units of 16 bytes, the next eight rows are 8 units away and the next eight columns are 32 units away. A product
//! can contract either axis of the matrix by exchanging the two strides. Cells of 8 rows and 16 columns are also 128
//! bytes long, but consecutive cells cover consecutive columns, so the contraction varies fastest.
//!
//! A swizzled matrix comes from a tensor map copy instead. It consists of column groups of 128, 64 or 32 bytes per row.
//! Each group stores all rows of the matrix before the next group starts. In an interleaved matrix, the groups
//! alternate after every eight rows instead.
//!
//! # Which Copy a Product Reads
//!
//! In each case, the matrix descriptor addresses the original shared copy, before any reshape or transpose in the
//! kernel. Other consumers still need their ordinary layout. Outside a product pipeline, a product can therefore read
//! the cells directly only if nothing else uses the tile or any value derived from it. Planning records those products
//! in [`MatrixPlan::tiles`]. It records the layouts that only a product pipeline can use in
//! [`MatrixPlan::shared_tiles`].

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrValue, ArrayMemberType, ArrayOperation, AtomId, DataType, InstructionId, RegionRef,
    Typed, ValueId,
};
use ryft_kernels::{KernelExtension, KernelOperation};

use crate::kernels::gpu::lowering::MatrixPlan;
use crate::kernels::gpu::lowering::allocations::tmem_operation;
use crate::kernels::gpu::lowering::mma::MAX_DESCRIPTOR_STRIDE;
use crate::kernels::gpu::lowering::pipeline::{panel_columns, swizzle_columns};
use crate::kernels::gpu::operations::GpuExtension;
use crate::kernels::gpu::tmem::TmemOperation;

#[cfg(doc)]
use crate::kernels::gpu::lowering::module::TmaWindow;

/// A matrix input bound to a copy slot or to the address of a panel in shared memory. A single-block pipeline records
/// an offset until it knows which slot is current. A split-product schedule binds the address after the copy warp and
/// the matrix warp have selected the same half of the tile.
#[derive(Copy, Clone)]
pub(super) struct MatrixInput<Storage = usize> {
    /// Native layout of the matrix, which supplies the descriptor fields and the distance to each contracted step.
    layout: TileLayout,

    /// Start of the matrix elements in bytes. A `usize` is an offset from the start of a copy slot, and a lowered value
    /// is a 32-bit shared memory address.
    storage: Storage,
}

impl<Storage> MatrixInput<Storage> {
    /// Binds a native layout to a byte offset or a shared memory address.
    pub(super) fn new(layout: TileLayout, storage: Storage) -> Self {
        Self { layout, storage }
    }

    /// Returns the layout of the shared copy.
    pub(super) fn layout(&self) -> TileLayout {
        self.layout
    }

    /// Returns the offset or address of the matrix elements.
    pub(super) fn data(self) -> Storage {
        self.storage
    }
}

/// A matrix input whose shared tile already has a native layout.
///
/// [`plan_tiles`] creates one for each eligible product, and the two-block schedules create more for the matrices that
/// they stage. The emitter of a product then asks it for the shared copy to read, the constant fields of the matrix
/// descriptor and the distance to each 32-byte step along the contraction.
#[derive(Copy, Clone)]
pub(super) struct TileLayout {
    /// Physical shared copy that the descriptor addresses, before the shape changes in the kernel.
    source: ValueId,

    /// Physical layout of the shared copy.
    storage: TileStorage,

    /// Extent of the contracting axis in elements.
    contraction: usize,

    /// Whether consecutive elements of a cell belong to consecutive output columns.
    contiguous_columns: bool,

    /// First output column of this product when it computes a slice of the result. Always a multiple of eight.
    column_offset: usize,
}

impl TileLayout {
    /// A left-hand side input whose consecutive cells cover consecutive contracted elements of the same eight rows. The
    /// matrix has `columns` contracted 16-bit elements per row.
    pub(super) fn row_cells(source: ValueId, columns: usize) -> Self {
        Self {
            source,
            storage: TileStorage::Cells([columns, 8]),
            contraction: columns,
            contiguous_columns: false,
            column_offset: 0,
        }
    }

    /// A matrix of eight-row cells, with consecutive cells covering consecutive rows.
    pub(super) fn cells(source: ValueId, rows: usize) -> Self {
        Self {
            source,
            storage: TileStorage::Cells([rows, 8]),
            contraction: rows,
            contiguous_columns: true,
            column_offset: 0,
        }
    }

    /// Describes a matrix transferred in swizzled groups.
    ///
    /// `rows` and `columns` are the extents of the matrix in shared memory. They stay fixed when a second product reads
    /// the same tile with the other axis contracting. `contiguous_columns` selects that axis. If it is true, the memory
    /// rows contract and each row holds consecutive output columns. Otherwise, the memory columns contract.
    pub(super) fn swizzled_matrix(
        source: ValueId,
        rows: usize,
        columns: usize,
        contiguous_columns: bool,
        data_type: DataType,
    ) -> Self {
        let group = panel_columns(data_type, columns);
        debug_assert!(rows.is_multiple_of(8) && columns.is_multiple_of(group));
        Self {
            source,
            storage: TileStorage::Swizzled { rows, groups: 1, swizzle: group * (data_type.bit_width() / 8) },
            contraction: if contiguous_columns { rows } else { columns },
            contiguous_columns,
            column_offset: 0,
        }
    }

    /// Describes a matrix that the threads of a block pack for a WGMMA product.
    ///
    /// Each of the `rows` packed rows holds the `contraction` elements that one output row or column contracts. The
    /// layout is that of an interleaved copy with 32-byte groups, which the documentation of `mma.rs` illustrates.
    pub(super) fn packed_matrix(source: ValueId, rows: usize, contraction: usize, data_type: DataType) -> Self {
        let groups = contraction * (data_type.bit_width() / 8) / 32;
        Self {
            source,
            storage: TileStorage::Swizzled { rows, groups, swizzle: 32 },
            contraction,
            contiguous_columns: false,
            column_offset: 0,
        }
    }

    /// Describes the same swizzled matrix of `columns` columns after a copy with a [`TmaWindow::Interleaved`]. A matrix
    /// that is stored cell by cell keeps its layout, since such a copy cannot produce it.
    pub(super) fn with_interleaved_groups(mut self, columns: usize, data_type: DataType) -> Self {
        if let TileStorage::Swizzled { groups, .. } = &mut self.storage {
            *groups = columns / panel_columns(data_type, columns);
        }
        self
    }

    /// Selects the first output column of a product that computes a slice of the result. The offset must be a cell
    /// boundary, i.e., a multiple of eight. In a swizzled matrix it must start a column group instead, so the output
    /// columns must be contiguous.
    pub(super) fn with_column_offset(mut self, offset: usize) -> Self {
        debug_assert!(offset.is_multiple_of(8));
        self.column_offset = offset;
        self
    }

    /// Returns the shared copy consumed by the native instruction.
    pub(super) fn source(self) -> ValueId {
        self.source
    }

    /// Whether the producer must swizzle the source while copying it to shared memory.
    pub(super) fn swizzled(self) -> bool {
        matches!(self.storage, TileStorage::Swizzled { .. })
    }

    /// Returns the extent of the contracting axis in elements.
    pub(super) fn contraction(self) -> usize {
        self.contraction
    }

    /// Returns whether the instruction must transpose the right-hand side input within each cell.
    pub(super) fn contiguous_columns(self) -> bool {
        self.contiguous_columns
    }

    /// Returns the constant descriptor fields of a tensor memory product, i.e., the two strides, version one and any
    /// swizzle. The caller supplies the shared address.
    pub(super) fn descriptor(self) -> u64 {
        match self.storage {
            TileStorage::Cells([stride, leading]) => (1 << 46) | ((stride as u64) << 32) | ((leading as u64) << 16),
            TileStorage::Swizzled { rows, groups, swizzle } => {
                swizzled_descriptor(rows, groups, self.contiguous_columns, swizzle)
            }
        }
    }

    /// Returns the constant descriptor fields of a WGMMA product. They are those of [`Self::descriptor`] without the
    /// version in bit 46. The swizzle code of a WGMMA descriptor starts at bit 62 instead of bit 61 and has half the
    /// value, so its bits are the same.
    pub(super) fn wgmma_descriptor(self) -> u64 {
        self.descriptor() & !(1 << 46)
    }

    /// Returns the distance from the start of the tile to the elements that issue number `group` contracts, in units of
    /// 16 bytes. Each issue contracts 32 bytes, i.e., `32 / element_bytes` elements.
    pub(super) fn offset(self, group: usize, element_bytes: usize) -> usize {
        match self.storage {
            TileStorage::Cells([columns, contraction]) => self.column_offset / 8 * columns + group * 2 * contraction,
            TileStorage::Swizzled { rows, groups, swizzle } => {
                let start = self.column_offset * element_bytes;
                debug_assert!(start.is_multiple_of(swizzle) && (start == 0 || self.contiguous_columns));
                start / swizzle * group_rows(rows, groups) * swizzle / 16
                    + swizzled_offset(rows, groups, self.contiguous_columns, swizzle, element_bytes, group)
            }
        }
    }

    /// Returns the distance from the start of a left-hand side matrix to output row `row`, in units of 16 bytes. The
    /// row must be a multiple of 64, so that the swizzle pattern repeats there.
    pub(super) fn row_offset(self, row: usize) -> usize {
        debug_assert!(row.is_multiple_of(64));
        match self.storage {
            TileStorage::Cells([rows, _]) => row / 8 * rows,
            TileStorage::Swizzled { groups, swizzle, .. } => row * groups * swizzle / 16,
        }
    }
}

/// Layouts that support direct tensor core reads from a copy slot. The [module documentation](self) describes both.
#[derive(Copy, Clone)]
enum TileStorage {
    /// Unswizzled cells of 128 bytes. The two entries are the strides between cells along the output and contracting
    /// axes, in units of 16 bytes.
    Cells([usize; 2]),

    /// Swizzled column groups, as a TMA copy or the packing loop of a WGMMA product writes them.
    Swizzled {
        /// Number of matrix rows in each column group.
        rows: usize,

        /// Number of column groups that alternate after every eight rows, or one if the groups follow one another.
        groups: usize,

        /// Number of bytes of one row in a group, which is 32, 64 or 128.
        swizzle: usize,
    },
}

impl MatrixPlan {
    /// Returns the layout for a product pipeline reading a complete tile from the copy ring. `None` means that planning
    /// found no native layout for the right-hand side input of the product.
    pub(super) fn product_tile(&self, id: InstructionId) -> Option<TileLayout> {
        self.tiles.get(&id).or_else(|| self.shared_tiles.get(&id)).copied()
    }
}

/// Returns the constant descriptor fields of a matrix in swizzled groups of `swizzle` bytes per row (i.e., 32, 64 or
/// 128).
///
/// The stride leads to the next eight rows of the same group. Only a transposed input uses the leading dimension to
/// advance between swizzle groups. The other orientation selects the group in the base address, which
/// [`swizzled_offset`] computes.
///
/// # Parameters
///
///   - `rows`: Number of rows of the matrix.
///   - `groups`: Number of column groups that alternate after every eight rows, or one if they follow one another.
///   - `transpose`: Whether the rows contract instead of the columns.
///   - `swizzle`: Number of bytes of one row in a group.
pub(super) fn swizzled_descriptor(rows: usize, groups: usize, transpose: bool, swizzle: usize) -> u64 {
    let mode = match swizzle {
        32 => 6,
        64 => 4,
        128 => 2,
        _ => unreachable!(),
    };
    let sectors = swizzle / 16;
    let stride = 8 * sectors * groups;
    let leading = if transpose { group_rows(rows, groups) * sectors } else { 0 };
    (1 << 46) | ((stride as u64) << 32) | ((leading as u64) << 16) | (mode << 61)
}

/// Returns the distance from the start of a swizzled matrix to the elements that issue number `group` contracts, in
/// units of 16 bytes. Each issue contracts `32 / element_bytes` elements.
///
/// A transposed input contracts over the rows, so each issue skips that many complete rows of a swizzle group. This is
/// a multiple of eight rows, so it also skips the same rows of all groups that alternate with this one. Otherwise, an
/// issue advances by 32 bytes within a row and moves to the next swizzle group once the row ends. The first four
/// parameters are those of [`swizzled_descriptor`].
pub(super) fn swizzled_offset(
    rows: usize,
    groups: usize,
    transpose: bool,
    swizzle: usize,
    element_bytes: usize,
    group: usize,
) -> usize {
    let sectors = swizzle / 16;
    if transpose {
        group * (32 / element_bytes) * sectors * groups
    } else {
        let issues = swizzle / 32;
        group / issues * group_rows(rows, groups) * sectors + group % issues * 2
    }
}

/// Returns the number of consecutive rows of one column group in shared memory. This is all `rows` of the matrix unless
/// several `groups` alternate after every eight rows.
fn group_rows(rows: usize, groups: usize) -> usize {
    if groups == 1 { rows } else { 8 }
}

/// Returns the matrix before a transpose that exchanges its two axes, or `None` if `body` does not produce `value` with
/// such a transpose.
pub(super) fn transpose_input<Extension: KernelExtension>(
    body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    value: AtomId,
) -> Option<AtomId> {
    let op = body.instructions().iter().find(|op| op.outputs() == [value])?;
    let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Transpose(transpose))) = op.operation()
    else {
        return None;
    };
    (transpose.permutation().normalize(2).ok()? == [1, 0]).then_some(op.inputs()[0])
}

/// Finds the products of a region that can read their right-hand side input directly from a loaded tile.
///
/// Planning calls this function for the regions of a kernel that uses tensor memory with one block per cluster. It
/// recognizes a chain from one copied row to a right-hand side input. All shape changes stay local to the product's
/// region, so no layout metadata crosses control flow or changes the interpretation of another use.
///
/// ```text
/// cells          tile load ─▶ reshape ─▶ transpose ─▶ reshape ─▶ matrix ┄▶ transpose ┄▶ product
/// plain matrix   tile load ─▶ matrix ┄▶ transpose ┄▶ product
/// ```
///
/// The second form is a matrix that a product pipeline can copy in swizzled groups. The final transpose is optional in
/// both forms and decides which axis contracts. Only `F8E4M3FN` cells require it.
///
/// # Parameters
///
///   - `region`: Region to search. Nothing changes if it contains no tile load.
///   - `uses`: Number of uses of each atom in the region.
///   - `matrix`: Receives the layouts in [`MatrixPlan::tiles`] and [`MatrixPlan::shared_tiles`].
///   - `depths`: Number of deferred operations behind each atom, where zero requires storage. When an ordinary product
///     reads its tile directly, the function gives storage to the tile alone and defers the shape changes after it. It
///     does the same for a plain tile whose only transpose becomes a view.
///   - `products`: Array products that are eligible without a place in tensor memory, because their sums stay in
///     registers.
pub(super) fn plan_tiles<Extension: GpuExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    uses: &[usize],
    matrix: &mut MatrixPlan,
    depths: &mut [u8],
    products: &[InstructionId],
) {
    if !region
        .instructions()
        .iter()
        .any(|instruction| matches!(instruction.operation(), KernelOperation::TileLoad(_)))
    {
        return;
    }

    let mut producers = vec![None; region.atoms().len()];
    for instruction in region.instructions() {
        for output in instruction.outputs() {
            producers[output.index()] = Some(instruction);
        }
    }

    let unary = |value: AtomId| {
        let instruction = producers[value.index()]?;
        let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = instruction.operation() else {
            return None;
        };
        let [input] = instruction.inputs() else { return None };
        Some((operation, *input))
    };

    for (index, instruction) in region.instructions().iter().enumerate() {
        let id = InstructionId::new(region.id(), index);
        if matrix.placement.requires_packing(id)
            || !matrix.placement.contains(id)
                && !products.contains(&id)
                && !matches!(tmem_operation(instruction), Some(TmemOperation::Mma { .. }))
        {
            continue;
        }

        let right = instruction.inputs()[1];
        let restored = if let Some((ArrayOperation::Transpose(transpose), input)) = unary(right)
            && transpose.permutation().normalize(2).is_ok_and(|axes| axes == [1, 0])
        {
            input
        } else {
            right
        };

        // Only a product pipeline can transfer a plain matrix directly into swizzled groups. Its copy planner
        // checks the source strides, alignment and boundary policy before accepting the whole chain.
        if let Some(load) = producers[restored.index()]
            && let KernelOperation::TileLoad(load) = load.operation()
            && let &[rows, columns] = load.block_shape()
            && rows.is_multiple_of(8)
        {
            // The block-scaled path expects ordinary `F8E4M3FN` rows or the explicit cell layout below.
            let data_type = region.atoms()[restored.index()].r#type().as_array_type().unwrap().data_type();
            let fp8 = matches!(data_type, DataType::F8E4M3FN | DataType::F8E5M2)
                && matches!(
                    instruction.operation(),
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_)))
                );

            if (matches!(data_type, DataType::BF16 | DataType::F16) || fp8)
                && columns.is_multiple_of(swizzle_columns(data_type))
            {
                let source = ValueId::new(region.id(), restored);
                let layout = TileLayout::swizzled_matrix(source, rows, columns, right == restored, data_type);
                matrix.shared_tiles.insert(id, layout);
            }
        }

        // A plain transpose can pack directly from the original rows. Other users can still read the source tile
        // because only the single-use transpose becomes a view.
        if restored != right
            && uses[right.index()] == 1
            && matrix.placement.contains(id)
            && producers[restored.index()].is_some_and(|load| matches!(load.operation(), KernelOperation::TileLoad(_)))
        {
            depths[restored.index()] = 0;
            depths[right.index()] = 1;
            continue;
        }

        let Some((ArrayOperation::Reshape(_), ordered)) = unary(restored) else { continue };
        let Some((ArrayOperation::Transpose(transpose), cells)) = unary(ordered) else { continue };
        let Some((ArrayOperation::Reshape(_), source)) = unary(cells) else { continue };
        let Some(load) = producers[source.index()] else { continue };
        let KernelOperation::TileLoad(load) = load.operation() else { continue };

        // Check the matrix shape as well as the element count because a reshape could change either cell stride.
        let matrix_type = region.atoms()[restored.index()].r#type();
        let array = matrix_type.as_array_type().unwrap();
        let Some(shape) = array.static_shape() else { continue };
        let &[rows, columns] = shape.dimensions() else { continue };
        let cell_type = region.atoms()[cells.index()].r#type();
        let Some(shape) = cell_type.as_array_type().unwrap().static_shape() else { continue };

        // A block-scaled product can use the raw copy only in the pipeline. Its ordinary path still packs the restored
        // matrix. Consecutive `F8E4M3FN` cells span sixteen elements along the contracting axis.
        if array.data_type() == DataType::F8E4M3FN {
            if restored != right
                && rows.is_multiple_of(8)
                && columns.is_multiple_of(16)
                && columns / 2 <= MAX_DESCRIPTOR_STRIDE
                && shape.dimensions() == [rows / 8, columns / 16, 8, 16]
                && transpose.permutation().normalize(4).is_ok_and(|axes| axes == [0, 2, 1, 3])
            {
                let layout = TileLayout {
                    source: ValueId::new(region.id(), source),
                    storage: TileStorage::Cells([columns / 2, 8]),
                    contraction: columns,
                    contiguous_columns: false,
                    column_offset: 0,
                };
                matrix.shared_tiles.insert(id, layout);
            }
            continue;
        }

        if !matches!(array.data_type(), DataType::BF16 | DataType::F16)
            || load.block_shape().split_last().is_none_or(|(_, leading)| leading.iter().any(|&size| size != 1))
            || rows > MAX_DESCRIPTOR_STRIDE
            || !rows.is_multiple_of(8)
            || !columns.is_multiple_of(8)
            || shape.dimensions() != [columns / 8, rows / 8, 8, 8]
            || !transpose.permutation().normalize(4).is_ok_and(|axes| axes == [1, 2, 0, 3])
        {
            continue;
        }

        let contiguous_columns = right == restored;
        let layout = TileLayout {
            source: ValueId::new(region.id(), source),
            storage: TileStorage::Cells(if contiguous_columns { [rows, 8] } else { [8, rows] }),
            contraction: if contiguous_columns { rows } else { columns },
            contiguous_columns,
            column_offset: 0,
        };

        // The product pipeline can read the same tile in both orientations. The ordinary path can only partition
        // a rank-2 physical copy by output column, and only when no other reader needs the original layout.
        if load.block_shape().len() != 2
            || [source, cells, ordered, restored, right].iter().any(|input| uses[input.index()] != 1)
        {
            matrix.shared_tiles.insert(id, layout);
            continue;
        }

        // A later product may reuse both packing buffers from this issue.
        if matrix.transports.values().any(|&owner| owner == id) {
            continue;
        }

        matrix.tiles.insert(id, layout);

        // Only the original load needs a physical slot, even if the ordinary scalar path would defer its read.
        depths[source.index()] = 0;
        depths[cells.index()] = 1;
        depths[ordered.index()] = 2;
        depths[restored.index()] = 3;
        if right != restored {
            depths[right.index()] = 4;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayType, RegionId};
    use ryft_kernels::KernelSchedule;
    use ryft_macros::kernel;
    use ryft_mlir::{Context, Operation};

    use crate::kernels::gpu::authoring::tmem_matmul;
    use crate::kernels::gpu::lowering::Plan;
    use crate::kernels::gpu::lowering::tests::{assert_serializes, integer_constant, producer};
    use crate::kernels::gpu::tests::operations;
    use crate::kernels::gpu::{Compiler, GpuOperation, Launch, Mma, Options, Target};

    use super::*;

    /// Reads one packed row per iteration. Both orientations use the same cells, with different contracting axes.
    #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
    fn product<const CELL_ROWS: usize, const USES: usize>(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] rows: &Array,
        #[inout(data_type = F32, rank = 2)] output: &mut Array,
    ) {
        let tiles = rows.tiles([1, 2048]).pad(0.0);
        for index in 0..3 {
            let cells = tiles.load([index, 0]).reshape([8, 32 / CELL_ROWS, CELL_ROWS, 8]);
            let matrix = cells.transpose([1, 2, 0, 3]).reshape([32, 64]);
            #[specialize]
            let right = if left.shape()[1] == 64 { matrix.transpose([1, 0]) } else { matrix };
            let first = tmem_matmul(left.load(), right);
            #[specialize]
            let result = if USES == 2 { first + tmem_matmul(left.load(), right) } else { first };
            output.store(result);
        }
    }

    #[test]
    fn test_tile_layout_row_cells() {
        // The 48 channels of eight rows are contiguous, so the next eight rows start 48 units of 16 bytes later and the
        // next eight channels eight units later. Each instruction reads two cells of the same rows.
        let layout = TileLayout::row_cells(ValueId::new(RegionId::new(0), AtomId::new(0)), 48);
        assert_eq!(layout.wgmma_descriptor(), (48 << 32) | (8 << 16));
        assert_eq!([0, 1, 2].map(|group| layout.offset(group, 2)), [0, 16, 32]);
        assert_eq!([0, 64].map(|row| layout.row_offset(row)), [0, 384]);
    }

    #[test]
    fn test_tile_layout_with_interleaved_groups() {
        let source = ValueId::new(RegionId::new(0), AtomId::new(0));
        let offsets = |layout: TileLayout| [0, 1, 3, 4, 7].map(|group| layout.offset(group, 2));

        // Two groups of 64 columns alternate after every eight rows, which occupy 64 units of 16 bytes. The next eight
        // rows of a group are therefore 128 units away and the next group 64 units.
        let layout = TileLayout::swizzled_matrix(source, 64, 128, true, DataType::BF16);
        let interleaved = layout.with_interleaved_groups(128, DataType::BF16);
        assert_eq!(layout.descriptor(), (1 << 46) | (64 << 32) | (512 << 16) | (2 << 61));
        assert_eq!(interleaved.descriptor(), (1 << 46) | (128 << 32) | (64 << 16) | (2 << 61));
        assert_eq!(offsets(layout), [0, 128, 384, 512, 896]);
        assert_eq!(offsets(interleaved), [0, 256, 768, 1024, 1792]);
        assert_eq!(layout.with_column_offset(64).offset(1, 2), 640);
        assert_eq!(interleaved.with_column_offset(64).offset(1, 2), 320);

        // Four issues read the columns of one group before the next group starts.
        let layout = TileLayout::swizzled_matrix(source, 128, 128, false, DataType::BF16);
        let interleaved = layout.with_interleaved_groups(128, DataType::BF16);
        assert_eq!(layout.descriptor(), (1 << 46) | (64 << 32) | (2 << 61));
        assert_eq!(interleaved.descriptor(), (1 << 46) | (128 << 32) | (2 << 61));
        assert_eq!(offsets(layout), [0, 2, 6, 1024, 1030]);
        assert_eq!(offsets(interleaved), [0, 2, 6, 64, 70]);

        // The layouts of a single group agree.
        let layout = TileLayout::swizzled_matrix(source, 64, 64, true, DataType::BF16);
        let interleaved = layout.with_interleaved_groups(64, DataType::BF16);
        assert_eq!(interleaved.descriptor(), layout.descriptor());
        assert_eq!(offsets(interleaved), offsets(layout));
    }

    #[test]
    fn test_plan_tiles() {
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(225 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::default().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let rows = ArrayType::new_static(DataType::BF16, [3, 2048]);
        for (row_count, contraction, columns, stride, leading) in
            [(128, 32, 64, 32, 8), (128, 64, 32, 8, 32), (64, 32, 64, 32, 8), (64, 64, 32, 8, 32)]
        {
            let left = ArrayType::new_static(DataType::BF16, [row_count, contraction]);
            let output = ArrayType::new_static(DataType::F32, [row_count, columns]);
            let definition = product::definition::<8, 1>(&left, &rows, &output).unwrap();
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();

            // Only the left input needs packing. The right-hand side input has one ring, with no intermediate arrays.
            assert_eq!(plan.matrix.tiles.len(), 1);
            let (&id, &layout) = plan.matrix.tiles.iter().next().unwrap();
            let transport = ArrayType::new_static(DataType::BF16, [row_count * contraction]);
            assert_eq!(plan.instruction_scratch, [(id, vec![transport])]);
            assert!(plan.storage.contains(&(layout.source(), ArrayType::new_static(DataType::U8, [3 * 4096]))));

            // With 64 rows, the left input or the loaded sum has as many elements as the tile.
            let mut arrays =
                plan.storage.iter().map(|(_, array)| array).filter(|array| ![&left, &output].contains(array));
            assert!(arrays.all(|array| array.element_count().unwrap() != Some(2048)));

            let mlir_context = Context::new();
            let module = Compiler.module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
            let mut offsets = Vec::new();
            let mut copies = 0;
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "nvvm.cp.async.bulk.shared.cluster.global" => copies += 1,
                    "llvm.call_intrinsic"
                        if operation.string_attribute("intrin").unwrap().string().as_str()
                            == Ok("llvm.nvvm.tcgen05.mma.shared") =>
                    {
                        let descriptor = integer_constant(operation.operand_value(3).unwrap());
                        assert_eq!((descriptor >> 16) & 1, i64::from(contraction == 32));
                        let address = producer(operation.operand_value(2).unwrap());
                        let base = producer(address.operand_value(0).unwrap());
                        let fields = integer_constant(base.operand_value(1).unwrap());
                        assert_eq!(fields as usize, (1 << 46) | (stride << 32) | (leading << 16));
                        offsets.push(integer_constant(address.operand_value(1).unwrap()) as usize);
                    }
                    _ => {}
                }
            }
            assert_eq!(copies, 3);

            // With 64 rows, a second instruction sequence reads the other half of the output columns.
            let halves = if row_count == 64 { 2 } else { 1 };
            let expected = (0..halves).flat_map(|half| {
                (0..contraction / 16).map(move |group| half * (columns / 2) / 8 * stride + group * 2 * leading)
            });
            assert_eq!(offsets, expected.collect::<Vec<_>>());
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_plan_tiles_split_product() {
        /// Reads one shared tile across both halves of a 512-column product.
        #[kernel(crate = "ryft_kernels")]
        fn split(
            #[input(data_type = F16, rank = 2)] left: &Array,
            #[input(data_type = F16, rank = 2)] rows: &Array,
            #[output(data_type = F32, shape = [128, 512])] output: &mut Array,
        ) {
            let tiles = rows.tiles([1, 16384]).pad(0.0);
            let cells = tiles.load([0u32, 0u32]).reshape([64, 4, 8, 8]);
            let right = cells.transpose([1, 2, 0, 3]).reshape([32, 512]);
            output.store(left.load().dot::<f32>(right));
        }

        let definition = split::definition(
            &ArrayType::new_static(DataType::F16, [128, 32]),
            &ArrayType::new_static(DataType::F16, [1, 16384]),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::default();
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        let offsets = operations(&module)
            .into_iter()
            .filter(|operation| operation.name().as_str() == Ok("llvm.call_intrinsic"))
            .map(|operation| {
                let address = producer(operation.operand_value(2).unwrap());
                integer_constant(address.operand_value(1).unwrap())
            })
            .collect::<Vec<_>>();
        assert_eq!(offsets, [0, 16, 1024, 1040]);
        assert_serializes(&module);
    }

    #[test]
    fn test_plan_tiles_fallback() {
        let left = ArrayType::new_static(DataType::BF16, [128, 32]);
        let rows = ArrayType::new_static(DataType::BF16, [3, 2048]);
        let output = ArrayType::new_static(DataType::F32, [128, 64]);
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(225 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::default();

        // Four rows per cell change the physical order. Two readers can share the packed cells only in a product
        // pipeline. The ordinary path must keep both packing buffers.
        for (definition, shared) in [
            (product::definition::<4, 1>(&left, &rows, &output).unwrap(), 0),
            (product::definition::<8, 2>(&left, &rows, &output).unwrap(), 2),
        ] {
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            assert!(plan.matrix.tiles.is_empty());
            assert_eq!(plan.matrix.shared_tiles.len(), shared);
            assert_eq!(plan.instruction_scratch[0].1.len(), 2);

            let mlir_context = Context::new();
            let module = Compiler.module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
            assert_serializes(&module);
        }
    }
}
