//! Direct tensor core reads of packed cells and strided matrix windows.
//!
//! Ordinary products can read 8 by 8 cells in either orientation. A product pipeline can also transfer 16-bit
//! matrices directly into swizzled column groups. Block-scaled products can read an `MXFP8` operand in 8 by 16
//! cells with the contraction varying fastest. In each case, the matrix descriptor addresses the original shared
//! copy. Other consumers still need their ordinary array layout.

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrValue, ArrayMemberType, ArrayOperation, AtomId, DataType, InstructionId, RegionRef,
    Typed, ValueId,
};
use ryft_kernels::{KernelExtension, KernelOperation};

use crate::kernels::gpu::lowering::MatrixPlan;
use crate::kernels::gpu::lowering::mma::MAX_DESCRIPTOR_STRIDE;
use crate::kernels::gpu::lowering::pipeline::MATRIX_COLUMNS;
use crate::kernels::gpu::lowering::validation::tmem_operation;
use crate::kernels::gpu::operations::GpuOperation;
use crate::kernels::gpu::tmem::TmemOperation;

/// The right-hand side input of a matrix product whose shared tile already has the native cell layout.
#[derive(Copy, Clone)]
pub(super) struct TileLayout {
    /// Physical shared copy before the shape changes.
    source: ValueId,

    /// Physical layout of the shared copy.
    storage: TileStorage,

    /// Logical size of the contracting axis.
    contraction: usize,

    /// Whether consecutive elements of a cell belong to consecutive output columns.
    contiguous_columns: bool,

    /// First output column of this product when it computes a slice of the result.
    column_offset: usize,
}

impl TileLayout {
    /// Selects the first column of a product that starts on a cell boundary.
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
        matches!(self.storage, TileStorage::Swizzled(_))
    }

    /// Returns the logical size of the contracting axis.
    pub(super) fn contraction(self) -> usize {
        self.contraction
    }

    /// Returns whether the instruction must transpose the right-hand side input within each cell.
    pub(super) fn contiguous_columns(self) -> bool {
        self.contiguous_columns
    }

    /// Encodes the two strides and version one. The caller supplies the shared address.
    pub(super) fn descriptor(self) -> u64 {
        let [stride, leading, swizzle] = match self.storage {
            TileStorage::Cells([columns, contraction]) => [columns, contraction, 0],
            // Eight rows span 64 units of 16 bytes. Only the transposed instruction advances between
            // groups using the leading dimension. Its counterpart selects the group in the base address.
            TileStorage::Swizzled(rows) => [64, if self.contiguous_columns { rows * 8 } else { 0 }, 2],
        };
        (1 << 46) | ((stride as u64) << 32) | ((leading as u64) << 16) | ((swizzle as u64) << 61)
    }

    /// Returns the address increment in 16-byte units for an issue contracting 32 bytes.
    pub(super) fn offset(self, group: usize) -> usize {
        match self.storage {
            TileStorage::Cells([columns, contraction]) => self.column_offset / 8 * columns + group * 2 * contraction,
            TileStorage::Swizzled(_) if self.contiguous_columns => group * 16 * 8,
            TileStorage::Swizzled(rows) => group / 4 * rows * 8 + group % 4 * 2,
        }
    }
}

/// Layouts that support direct tensor core reads from a copy slot.
#[derive(Copy, Clone)]
enum TileStorage {
    /// Strides between cells along the output and contracting axes, in 16-byte units.
    Cells([usize; 2]),

    /// Number of rows in each 64-column group produced by a 128-byte-swizzled TMA transfer.
    Swizzled(usize),
}

impl MatrixPlan {
    /// Returns the layout for a product reading a complete tile from the copy ring.
    pub(super) fn product_tile(&self, id: InstructionId) -> Option<TileLayout> {
        self.tiles.get(&id).or_else(|| self.shared_tiles.get(&id)).copied()
    }
}

/// Recognizes a chain from one copied row to a right-hand side input. All shape changes stay local to the product's
/// region, so no layout metadata crosses control flow or changes the interpretation of another use.
pub(super) fn plan_tiles<Extension: KernelExtension + Into<GpuOperation>>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    uses: &[usize],
    matrix: &mut MatrixPlan,
    depths: &mut [u8],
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
        if !matrix.placement.contains(id)
            && !matches!(
                tmem_operation(instruction),
                Some(TmemOperation::Mma { .. } | TmemOperation::MmaFromTmem { .. })
            )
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
            && columns.is_multiple_of(MATRIX_COLUMNS)
            && matches!(
                region.atoms()[restored.index()].r#type().as_array_type().unwrap().data_type(),
                DataType::BF16 | DataType::F16
            )
        {
            let contiguous_columns = right == restored;
            let layout = TileLayout {
                source: ValueId::new(region.id(), restored),
                storage: TileStorage::Swizzled(rows),
                contraction: if contiguous_columns { rows } else { columns },
                contiguous_columns,
                column_offset: 0,
            };
            matrix.shared_tiles.insert(id, layout);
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

        // A block-scaled product can use the raw copy only in the pipeline. Its ordinary path still packs
        // the restored matrix. Consecutive FP8 cells span sixteen elements along the contracting axis.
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

    use ryft_core::ArrayType;
    use ryft_kernels::KernelSchedule;
    use ryft_macros::kernel;
    use ryft_mlir::{Context, Operation};

    use crate::kernels::gpu::authoring::tmem_matmul;
    use crate::kernels::gpu::lowering::Plan;
    use crate::kernels::gpu::lowering::tests::{assert_serializes, integer_constant, producer};
    use crate::kernels::gpu::tests::operations;
    use crate::kernels::gpu::{Compiler, Mma, Options, Target};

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
    fn test_plan_tiles() {
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(225 * 1024)
            .unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let rows = ArrayType::new_static(DataType::BF16, [3, 2048]);
        for (contraction, columns, stride, leading) in [(32, 64, 32, 8), (64, 32, 8, 32)] {
            let left = ArrayType::new_static(DataType::BF16, [128, contraction]);
            let output = ArrayType::new_static(DataType::F32, [128, columns]);
            let definition = product::definition::<8, 1>(&left, &rows, &output).unwrap();
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();

            // Only the left input needs packing. The right-hand side input has one ring, with no intermediate arrays.
            assert_eq!(plan.matrix.tiles.len(), 1);
            let (&id, &layout) = plan.matrix.tiles.iter().next().unwrap();
            let transport = ArrayType::new_static(DataType::BF16, [128 * contraction]);
            assert_eq!(plan.instruction_scratch, [(id, vec![transport])]);
            assert!(plan.storage.contains(&(layout.source(), ArrayType::new_static(DataType::U8, [3 * 4096]))));
            assert!(plan.storage.iter().all(|(_, array)| array.element_count().unwrap() != Some(2048)));

            let mlir_context = Context::new();
            let module = Compiler.module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
            let mut offsets = Vec::new();
            let mut copies = 0;
            for operation in operations(&module) {
                match operation.name().as_str().unwrap() {
                    "nvvm.cp.async.bulk.shared.cluster.global" => copies += 1,
                    "llvm.call_intrinsic" => {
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
            assert_eq!(offsets, (0..contraction / 16).map(|group| group * 2 * leading).collect::<Vec<_>>());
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
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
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
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(225 * 1024)
            .unwrap();
        let options = Options::default();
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
