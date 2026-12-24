//! Proves which tile loads a Mosaic GPU loop can issue ahead of their consumers.
//!
//! An eligible loop has a known counter range or a runtime limit that can only shorten that range. Each tile normally
//! comes from a read-only parameter and fits its mapped window or needs a whole tile of padding. A product pipeline
//! can also replace a tile in place when the iterations access disjoint windows. The compiler reconstructs element
//! starts from the future counter, unchanged inputs and read-only index tables. A product pipeline can eliminate
//! checked scalar conversions only when the full input range is valid.

use std::collections::HashMap;
use std::ops::Range;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayMemberType, ArrayOperation, ArrayType, Atom, AtomId,
    ComparisonDirection, Concretizable, DataType, DimensionOperation, EffectClass, Instruction, InstructionId,
    Operation, RegionRef, Typed, ValueId,
};
use ryft_kernels::{
    BoundaryPolicy, KernelDefinition, KernelExtension, KernelOperation, KernelParameterAccess, VerifiedKernel,
};
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::builtin::VectorTypeDimension;
use ryft_mlir::dialects::{arith, llvm, scf, vector};
use ryft_mlir::{Block, DetachedBlock, Type, Value};

use crate::kernels::gpu::lowering::{KernelValue, LoopLoad, Lowered, Lowering, Reference, append, arrays};
use crate::kernels::gpu::{Error, MAXIMUM_COPY_GROUPS};

/// Number of 16-bit elements across a 128-byte swizzle.
pub(super) const MATRIX_COLUMNS: usize = 64;

/// A 128-byte swizzle repeats every eight rows. Starting each matrix at a pattern boundary keeps its base offset zero.
pub(super) const MATRIX_ALIGNMENT: usize = 1024;

/// A strided matrix transfer from a complete parameter. Sibling loops can share its tensor map.
#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) struct MatrixCopy {
    /// Entry input that owns the tensor map.
    input: ValueId,

    /// Position of that input in the kernel call.
    parameter: usize,

    /// Number of rows and columns transferred per iteration.
    shape: [usize; 2],
}

impl MatrixCopy {
    /// Returns the entry input that owns the descriptor.
    pub(super) fn input(self) -> ValueId {
        self.input
    }

    /// Returns the parameter whose global address initializes the descriptor.
    pub(super) fn parameter(self) -> usize {
        self.parameter
    }

    /// Returns the tile shape before subdividing its columns into swizzle groups.
    pub(super) fn shape(self) -> [usize; 2] {
        self.shape
    }
}

/// A loop whose eligible loads share a single completion signal per iteration.
pub(super) struct Pipeline {
    /// Position of the induction variable in the loop state.
    counter: usize,

    /// Counter values before applying any runtime limit.
    range: Range<usize>,

    /// Position of the invariant exclusive runtime limit, if present.
    limit: Option<usize>,

    /// Number of slots per load.
    stages: usize,

    /// Number of transaction barrier slots reserved by enclosing loops.
    barrier_offset: usize,

    /// Read-only tables supplying indirect tile indices. All dependent loads share one lookup per copy group. Only a
    /// product pipeline can have more than one table.
    tables: Vec<IndexTable>,

    /// Eligible tiles in body instruction order.
    loads: Vec<PipelineLoad>,

    /// Combined transfer size when every tile supports a contiguous bulk copy or a matrix transfer.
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

    /// Returns the loads to issue together for each iteration, in source order.
    pub(super) fn loads(&self) -> &[PipelineLoad] {
        &self.loads
    }

    /// The transaction barrier has a 20-bit byte count. Keep ordinary copies when one 16-byte transfer per thread
    /// suffices for the whole iteration.
    pub(super) fn bulk_bytes(&self, threads: u32) -> Option<usize> {
        self.bulk_bytes.filter(|&bytes| bytes > 16 * threads as usize && bytes < 1 << 20)
    }

    /// Whether any tile has no legal row-wise transfer if the transaction barriers do not fit.
    pub(super) fn requires_bulk(&self) -> bool {
        self.loads.iter().any(|load| load.width.is_none())
    }

    /// Returns the maximum transaction size, excluding any locally written metadata.
    pub(super) fn total_bytes(&self) -> usize {
        self.bulk_bytes.unwrap()
    }

    /// Keeps the next slot aligned even when the copy issuer also publishes the table entry as a 32-bit word.
    pub(super) fn slot_bytes(&self) -> usize {
        let alignment = if self.loads.iter().any(|load| load.matrix.is_some()) { MATRIX_ALIGNMENT } else { 16 };
        (self.total_bytes() + 4 * self.tables.len()).next_multiple_of(alignment)
    }

    /// Product inputs appear in the slot in load order, regardless of the order of the products that use them.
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

    /// Each simulated stage needs a distinct transaction identity within the body, outside its source atoms.
    pub(super) fn barrier(&self, stage: usize) -> ValueId {
        ValueId::new(self.loads[0].output.region(), AtomId::new(usize::MAX - stage))
    }

    /// Places this loop's transaction barriers after those of its enclosing loops.
    pub(super) fn set_barrier_offset(&mut self, offset: usize) {
        self.barrier_offset = offset;
    }

    /// Narrows an exclusive matrix operand to the columns owned by this block and returns the new ring size.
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
}

/// An aligned tile read from an immutable global window.
pub(super) struct PipelineLoad {
    /// Load instruction in the body.
    instruction: InstructionId,

    /// Immutable tile produced by the load.
    output: ValueId,

    /// Position of the source reference in the loop state.
    source: usize,

    /// Type of one ring slot.
    tile: ArrayType,

    /// Tensor map for a matrix read directly in swizzled order by both orientations of a product.
    matrix: Option<MatrixCopy>,

    /// Elements per output channel in a partitioned copy, or zero for a complete tile.
    channel_stride: usize,

    /// Consecutive elements per row-wise transfer, absent for a tile requiring a bulk transfer.
    width: Option<usize>,

    /// First element along each axis, relative to the source window.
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

    /// Returns the descriptor geometry if the copy feeds a swizzled matrix operand.
    pub(super) fn matrix(&self) -> Option<MatrixCopy> {
        self.matrix
    }

    /// Returns the number of elements to copy per ordinary transfer.
    pub(super) fn width(&self) -> usize {
        self.width.unwrap()
    }

    /// Returns the size of one slot. Admission checks the size of the full ring before selecting bulk copies.
    pub(super) fn bytes(&self) -> usize {
        self.tile.element_count().unwrap().unwrap() * (self.tile.data_type().bit_width() / 8)
    }
}

/// Bounds scalar captures in the region containing the loop. Grid coordinates and the enclosing loop's counter
/// keep their bounds through exact conversions and arithmetic.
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
            // A captured dimension is already evaluated. Its verified bound also covers expressions such as
            // the quotient and remainder of a grid coordinate, which the copy issuer cannot reconstruct.
            starts[output.index()] = start(region, instruction, &starts, &[]).or_else(|| {
                let r#type = region.atoms()[output.index()].r#type();
                let ArrayIrType::Dimension(dimension) = r#type.as_ref() else { return None };
                Some(Start::new(Index::Capture, dimension.maximum_extent()?))
            });
        }
    }

    starts
}

/// Returns a plan only when at least two iterations can overlap. The caller supplies a single-use body in a
/// single-block cluster and the scalar bounds in the region containing the loop. Record why a packed tile or scale must
/// stay in the original iteration even if no other tile can run ahead.
pub(super) fn plan_loop<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
    bounds: (usize, Range<usize>, Option<usize>),
    requested: usize,
    captures: &[Option<Start>],
    bulk_threads: Option<u32>,
    decisions: &mut HashMap<InstructionId, LoopLoad>,
) -> Option<Pipeline> {
    let mut plan = |narrow| {
        plan_copies(kernel, id, bounds.clone(), requested, captures, CopySchedule::Ordinary { decisions, narrow })
    };
    let pipeline = plan(bulk_threads.is_some())?;
    if pipeline.requires_bulk() && pipeline.bulk_bytes(bulk_threads?).is_none() {
        return plan(false);
    }
    Some(pipeline)
}

/// A product pipeline must supply every tile in the body from a single contiguous ring. Its producer can fill wholly
/// invalid tiles and stores the index used by the row computations alongside the tiles.
pub(super) fn plan_product_loop<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
    requested: usize,
    entry: &[Option<Start>],
    swizzled: &[ValueId],
) -> Option<Pipeline> {
    plan_copies(kernel, id, kernel.loop_bounds(id)?, requested, entry, CopySchedule::Product { swizzled })
}

/// Proves the common bounds, index expressions and immutable storage for both copy schedules.
fn plan_copies<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
    bounds: (usize, Range<usize>, Option<usize>),
    requested: usize,
    captures: &[Option<Start>],
    mut schedule: CopySchedule<'_>,
) -> Option<Pipeline> {
    let program = kernel.definition().body();

    let (product, narrow, swizzled) = match &schedule {
        CopySchedule::Product { swizzled } => (true, false, *swizzled),
        CopySchedule::Ordinary { narrow, .. } => (false, *narrow, &[][..]),
    };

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
    if stages < 2 {
        return None;
    }

    // Evaluate each capture through its own loop input. An updated carry cannot supply a future address, even if its
    // initial value is a constant.
    let mut starts = literals(body);
    for (position, &input) in body.input_ids().iter().enumerate() {
        let capture = Index::Input(position);
        starts[input.index()] = if position == counter {
            Some(Start::new(Index::Counter, range.end - 1))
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

    let call = kernel.definition().operation();
    let mut comparisons = vec![None; body.atoms().len()];
    let mut loads = Vec::<PipelineLoad>::new();
    let mut bulk_bytes = Some(0usize);
    let mut tables = Vec::new();
    let mut selected = None;
    let mut ordinary = 0usize;
    let mut stores = Vec::<PipelineStore>::new();
    for (index, current) in body.instructions().iter().enumerate() {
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

            // Every lane writes consecutive elements in a complete tile. A vector store also needs a 16-byte
            // aligned base, including the physical row stride, mapped window and within-window offset.
            let (&width, leading) = block.split_last()?;
            let last = leading.len();
            let start = coordinates[last];
            if !store.transforms().is_empty()
                || leading.iter().any(|&size| size != 1)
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

            // Admit one store per parameter to disjoint tiles. A prefetched read must precede the store in the
            // original loop and cover exactly the same tile, even if two captures name the same parameter.
            if !coordinates
                .iter()
                .zip(block)
                .any(|(start, &size)| start.index == Index::Counter && start.scale >= size)
                || stores.iter().any(|store| instruction.inputs()[store.source] == root.atom())
                || loads.iter().any(|load| {
                    instruction.inputs()[load.source] == root.atom()
                        && (coordinates != load.starts || load.tile.static_dimensions().as_deref() != Some(block))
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
        let updated = product && parameter.access() == KernelParameterAccess::ReadWrite;
        if !(updated || parameter.access() == KernelParameterAccess::ReadOnly) {
            continue;
        }

        let instruction = InstructionId::new(body.id(), index);
        let tile = body.atoms()[output.index()].r#type().as_array_type().unwrap().clone();
        let mut fallback = |reason| {
            if let CopySchedule::Ordinary { decisions, .. } = &mut schedule
                && tile.data_type().bit_width() == 8
            {
                decisions.insert(instruction, LoopLoad::Fallback(reason));
            }
        };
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
                && start.scale.is_multiple_of(*size)
                && start.offset.is_multiple_of(*size)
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
            DataType::U8 | DataType::F8E4M3FN | DataType::F8E8M0FNU => 1,
            DataType::BF16 | DataType::F16 => 2,
            DataType::I32 | DataType::U32 | DataType::F32 => 4,
            DataType::I64 | DataType::U64 | DataType::F64 => 8,
            _ => continue,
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

        // A strided matrix enters the ring in groups of 64 columns. Each box extent must fit the tensor map,
        // and the slot and every preceding transfer must place the matrix at a swizzle pattern boundary.
        let matrix = if swizzled.contains(&ValueId::new(body.id(), *output)) {
            let &[rows, columns] = block else { return None };
            if updated
                || rows > 256
                || columns / MATRIX_COLUMNS > 256
                || !aligned(0, 8)
                || !aligned(1, MATRIX_COLUMNS)
                || !bulk_bytes?.is_multiple_of(MATRIX_ALIGNMENT)
                || mapping.block_shape() != shape.dimensions()
            {
                return None;
            }
            Some(MatrixCopy { input: root, parameter: position, shape: [rows, columns] })
        } else {
            None
        };

        let bulk = matrix.is_some()
            || contiguous && (width == Some(16 / bytes) || (size.is_multiple_of(16) && aligned(first, block[first])));
        if width.is_none() && !(bulk && (narrow || product && bytes == 1)) {
            fallback("tile rows are not aligned for a 4-byte copy");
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
            channel_stride: 0,
            width,
            starts: coordinates,
            padding,
        });
    }

    if !product {
        let instruction = selected.map(|index| tables[index].instruction);
        tables.retain(|table| Some(table.instruction) == instruction);

        // A word is itself eligible for a four-byte copy unless it supplies the dependent addresses.
        if let Some(table) = tables.first()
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

    (!loads.is_empty()).then_some(Pipeline {
        counter,
        range,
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
    /// Issues a single iteration from the copy lane after the preceding readers release the slot. Every issued tile
    /// shares the same transaction barrier. The ordinary stores of the table entry and padding precede its arrival.
    pub(super) fn issue_product_copies(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        carries: &[Option<Lowered<'c, 't>>],
        index: KernelValue<'c, 't>,
        slot: KernelValue<'c, 't>,
        ready: KernelValue<'c, 't>,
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

        self.issue_bulk_copies(block, pipeline, carry, index, &rows, &addresses, ready)
    }

    /// Both schedules use one transaction per iteration. Fill invalid tiles before arrival and charge the barrier
    /// only for the transfers that will issue.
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
                let destination = self.shared_pointer_at(body, address)?;
                if let Some(matrix) = load.matrix {
                    return self.copy_matrix(body, matrix, &starts, destination, ready);
                }

                let dimensions = load.tile.static_shape().unwrap();
                let source = self.window(body, source, &starts, dimensions.dimensions())?;
                self.bulk_copy(body, &source, destination, ready, load.bytes())
            };

            if let Some(valid) = valid {
                self.when(block, valid, copy)?;
            } else {
                copy(block)?;
            }
        }
        Ok(())
    }

    /// A padded load either transfers a whole tile or fills it locally. The same predicate controls the
    /// transfer and its contribution to the transaction count.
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
            // All lanes issue ordinary copies, but only the copy issuer fills an invalid slot.
            let issuer = self.index(block, self.copy_issuer() as usize)?;
            let elected =
                append(block, arith::cmpi(self.thread, issuer, IntegerComparisonPredicate::Equal, self.location)?)?;
            invalid = append(block, arith::andi(invalid, elected, self.location)?)?;
        }

        self.when(block, invalid, |body| self.fill_tile(body, load, address, padding))?;

        Ok(valid)
    }

    /// Reads the original table entry, including for an iteration whose dependent tile needed padding.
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

    /// The table words follow all copied tiles in their slot.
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

    /// The single producer lane fills an invalid tile with aligned stores of the original element bits.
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
        let value =
            append(block, vector::broadcast(vector::BroadcastArguments { source, result_type }, self.location)?)?;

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

    /// Reads the indirect indices inside the same trip-count guard as their dependent transfers.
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

    /// Reconstructs the proven element starts for one future counter without reading any mutable loop state.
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
        if load.channel_stride != 0 {
            self.shift_channels(block, &mut starts, load.channel_stride)?;
        }
        Ok(starts)
    }

    /// Emits a single coordinate. All scalar captures are immutable for the lifetime of the loop.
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

        let mut value = match start.index {
            Index::Capture => unreachable!(),
            Index::Counter => index,
            Index::Table(table, None) => rows[table],
            Index::Input(position) | Index::Table(_, Some(position)) => {
                let base = match carry(position) {
                    Lowered::Dimension(extent) => *extent,
                    Lowered::Array(input) => {
                        let zero = self.index(block, 0)?;
                        let scalar = self.load(block, input, zero)?;
                        append(block, arith::index_castui(scalar, self.mlir_context.index_type(), self.location)?)?
                    }
                    _ => unreachable!(),
                };
                if let Index::Table(table, _) = start.index {
                    append(block, arith::addi(base, rows[table], self.location)?)?
                } else {
                    base
                }
            }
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

/// How the loop handles a load that cannot run ahead.
enum CopySchedule<'a> {
    /// Keep the load in its own iteration and report the reason.
    Ordinary { decisions: &'a mut HashMap<InstructionId, LoopLoad>, narrow: bool },

    /// Require one contiguous ring for all product inputs, swizzling only the designated matrix operands.
    Product { swizzled: &'a [ValueId] },
}

/// A tile written by the computation warps in every iteration.
pub(super) struct PipelineStore {
    /// Stored array.
    value: AtomId,

    /// Position of the destination reference in the loop state.
    source: usize,

    /// Extents of the written window.
    block: Vec<usize>,

    /// First element along each axis, relative to the destination window.
    starts: Vec<Start>,
}

impl PipelineStore {
    /// Returns the stored array.
    pub(super) fn value(&self) -> AtomId {
        self.value
    }
}

/// An index read for each iteration's indirect tile coordinates.
struct IndexTable {
    /// Load instruction in the body.
    instruction: InstructionId,

    /// Index produced by the load.
    output: AtomId,

    /// Position of the table reference in the loop state.
    source: usize,

    /// Element type of the table.
    data_type: DataType,

    /// First element along each axis, relative to the source window.
    starts: Vec<Start>,
}

/// One coordinate available to the producer before the loop body runs.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Index {
    /// A bound in the enclosing region. The loop receives the computed value through one immutable input.
    Capture,

    /// Future induction value.
    Counter,

    /// Position of an unchanged dimension or scalar.
    Input(usize),

    /// The entry of the selected table for this iteration, optionally added to a fixed base input.
    Table(usize, Option<usize>),
}

/// A non-negative element start of the form `scale * index + offset`.
#[derive(Copy, Clone, PartialEq, Eq)]
pub(super) struct Start {
    /// Variable part of this coordinate.
    index: Index,

    /// Multiplier of the selected index. A zero multiplier represents a constant.
    scale: usize,

    /// Constant displacement.
    offset: usize,

    /// Inclusive upper bound over the entire counter range.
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

    /// Returns an exact constant independent of the loop state.
    fn constant(value: usize) -> Self {
        Self { index: Index::Counter, scale: 0, offset: value, maximum: value, limit: None }
    }

    /// Keep a cap only for indirect inputs. The window check must prove that the cap is the first invalid start.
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

/// Seeds the coordinates of constant atoms before processing the region in instruction order.
fn literals<Extension: KernelExtension>(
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

/// Follows a reference through single-use bounded loop bodies. An atom number identifies an input only within
/// its own region, and a shared body could receive a different parameter or scratch allocation at each call.
pub(super) fn source_parameter<Extension: KernelExtension>(
    definition: &KernelDefinition<Extension>,
    mut source: ValueId,
) -> Option<usize> {
    let program = definition.body();
    loop {
        let region = program.region(source.region()).ok()?;
        let position = region.input_ids().iter().position(|&input| input == source.atom())?;
        if source.region() == program.entry() {
            return Some(position);
        }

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
}

/// The authoring API can represent a literal as either a constant atom or a constant instruction.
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

/// Returns the non-negative value of a scalar integer literal, ignoring unrelated arrays in the body.
fn integer_literal(array: &Array) -> Option<usize> {
    let r#type = array.r#type();
    if r#type.rank() != 0 || !r#type.data_type().is_integer() {
        return None;
    }
    array.concretize().ok()
}

/// Propagates a single affine coordinate through pure arithmetic and proven scalar conversions. The bounds must hold at
/// each intermediate result, since a wrapped scalar or a failing conversion could change the source address.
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

                    // A captured sum needs only a bound. Inside the loop, the issuer must also reproduce the
                    // addition from an invariant base and the current table entry.
                    if constant.scale != 0 {
                        value.index = match (value.index, constant.index) {
                            (Index::Capture, Index::Capture) => Index::Capture,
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

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, Compare, Context as CoreContext, DimensionBounds, DimensionFromScalarOperation, DimensionVariable, Mul,
        ReferenceRead, Reshape, bf16,
    };
    use ryft_kernels::{
        Grid, GridAxis, KernelCallOperation, KernelCompiler, KernelContextExtension, KernelInstructionLocation,
        KernelParameter, KernelSchedule, KernelSetting, ParameterWindow,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{Context, Operation, Type, Value};

    use crate::kernels::gpu::lowering::tests::{assert_serializes, integer_constant, loop_id, producer};
    use crate::kernels::gpu::lowering::{Plan, module};
    use crate::kernels::gpu::tests::{named_operations, operations};
    use crate::kernels::gpu::{Compiler, Mma, Options, Target};

    use super::*;

    /// Plans the first loop in a test kernel with up to four stages.
    fn plan(definition: &KernelDefinition) -> Option<Pipeline> {
        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region_ref();
        let id = loop_id(definition);
        plan_loop(&kernel, id, kernel.loop_bounds(id)?, 4, &capture_starts(entry, None), Some(32), &mut HashMap::new())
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
        let pipeline =
            plan_loop(&kernel, id, kernel.loop_bounds(id).unwrap(), 4, &starts, Some(32), &mut HashMap::new()).unwrap();
        assert_eq!(pipeline.loads().len(), 1);
        assert_eq!(pipeline.loads()[0].source(), 2);
    }

    #[test]
    fn test_plan_loop_nested_counter() {
        /// The row stays fixed while the inner loop copies successive columns.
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
                    total += tiles.load([row, column, 0u32]);
                    column += 1u32;
                }
                row += 1u32;
            }
            output.store(total);
        }

        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = |rows| {
            let source = ArrayType::new_static(DataType::F32, [rows, 2, 4]);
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
        assert_eq!(starts[1].index, Index::Counter);
        assert_eq!(starts[1].maximum, 1);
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
        let (module, _, _, _) = module(&mlir_context, &kernel, &target, &Options::default(), &schedule).unwrap();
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
        let target = Target::new(10, 0).unwrap().with_threads_per_block(32).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let options = Options::default();
        let (bulk, _, _, bytes) = module(&context, &kernel, &target, &options, &schedule).unwrap();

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
        let (ordinary, _, _, _) = module(&context, &kernel, &target, &options, &schedule).unwrap();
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
                    7,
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

        // A later iteration could fail its checked conversion, skip a tile, or never execute.
        assert!(pipeline(223, 32, 1, false).is_none());
        assert!(pipeline(224, 32, 2, false).is_none());
        assert!(pipeline(224, 32, 1, true).is_none());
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
            plan_product_loop(&kernel, id, 4, &capture_starts(entry, None), &[])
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
            plan_product_loop(&kernel, loop_id(&definition), 2, &capture_starts(entry, None), &[])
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
            plan_product_loop(&kernel, loop_id(&definition), 2, &capture_starts(entry, None), &[])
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
            plan_product_loop(&kernel, loop_id(&definition), 2, &capture_starts(entry, None), &[])
        };

        // The second row must still be aligned. Iterations must write disjoint tiles, and prefetching a read
        // of the updated tile would fetch the old value.
        assert!(pipeline(256, false, false).is_some());
        assert!(pipeline(257, false, false).is_none());
        assert!(pipeline(256, true, false).is_none());
        assert!(pipeline(256, false, true).is_none());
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
        let target = Target::new(10, 0).unwrap().with_threads_per_block(192).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let (module, _, _, _) = module(&context, &kernel, &target, &options, &schedule).unwrap();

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
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(192)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let transfer = KernelSetting::Applied("cp.async.bulk.tensor".into());
        assert!(report.settings().values().any(|setting| *setting == transfer));
        let (module, _, _, _) = module(&context, &kernel, &target, &options, &schedule).unwrap();
        let [copy] = named_operations(&module, "nvvm.cp.async.bulk.tensor.shared.cluster.global");
        assert_eq!(copy.parent_operation().unwrap().unwrap().name().as_str(), Ok("scf.if"));
        assert_serializes(&module);

        // A partial final tile needs elementwise masking, so the ordinary lowering must retain the original layout.
        let partial = definition(63);
        let kernel = partial.verify().unwrap();
        assert!(!Plan::new(&kernel, &target, &options, &schedule).unwrap().pairs_products());
    }
}
