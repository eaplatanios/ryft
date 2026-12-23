//! Proves which tile loads a Mosaic GPU loop can issue ahead of their consumers.
//!
//! An eligible loop has a known counter range or a runtime limit that can only shorten that range. Each tile must come
//! from a read-only parameter and fit its mapped window for every iteration. The compiler reconstructs element starts
//! from the future counter, unchanged inputs and a read-only index table. The original ordered checks stay in place.

use std::ops::Range;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayMemberType, ArrayOperation, ArrayType, Atom, AtomId,
    ComparisonDirection, Concretizable, DataType, DimensionOperation, Instruction, InstructionId, RegionRef, Typed,
    ValueId,
};
use ryft_kernels::{KernelExtension, KernelOperation, KernelParameterAccess, VerifiedKernel};
use ryft_mlir::DetachedBlock;
use ryft_mlir::dialects::arith;

use crate::kernels::gpu::lowering::{KernelValue, Lowered, Lowering, append};
use crate::kernels::gpu::{Error, MAXIMUM_COPY_GROUPS};

/// A loop whose eligible loads share a single asynchronous copy group per iteration.
pub(super) struct Pipeline {
    /// Position of the induction variable in the loop state.
    counter: usize,

    /// Counter values before applying any runtime limit.
    range: Range<usize>,

    /// Position of the invariant exclusive runtime limit, if present.
    limit: Option<usize>,

    /// Number of slots per load.
    stages: usize,

    /// Read-only byte table supplying an indirect tile index. All dependent loads share one lookup per copy group.
    table: Option<(usize, Vec<Start>)>,

    /// Eligible tiles in body instruction order.
    loads: Vec<PipelineLoad>,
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

    /// Returns the loads to issue together for each iteration, in source order.
    pub(super) fn loads(&self) -> &[PipelineLoad] {
        &self.loads
    }

    /// Narrows an exclusive matrix operand to the columns owned by this block and returns the new ring size.
    pub(super) fn partition(&mut self, value: ValueId, width: usize, stride: usize) -> Option<usize> {
        let load = self.loads.iter_mut().find(|load| load.output == value)?;
        let rows = load.tile.static_shape()?.dimensions()[0];
        load.tile = ArrayType::new_static(load.tile.data_type(), [rows, width * stride]);
        load.channel_stride = stride;
        Some(rows * width * stride * 2 * self.stages)
    }
}

/// A complete, aligned tile read from an immutable global window.
pub(super) struct PipelineLoad {
    /// Load instruction in the body.
    instruction: InstructionId,

    /// Immutable tile produced by the load.
    output: ValueId,

    /// Position of the source reference in the loop state.
    source: usize,

    /// Type of one ring slot.
    tile: ArrayType,

    /// Elements per output channel in a partitioned copy, or zero for a complete tile.
    channel_stride: usize,

    /// Consecutive elements moved by each asynchronous transfer.
    width: usize,

    /// First element along each axis, relative to the source window.
    starts: Vec<Start>,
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

    /// Returns the number of elements to copy per transfer.
    pub(super) fn width(&self) -> usize {
        self.width
    }
}

/// Bounds the scalar captures shared by entry loops. A grid coordinate keeps its bounds through exact conversions and
/// arithmetic, while an arbitrary byte still indexes at most 256 tiles.
pub(super) fn entry_starts<Extension: KernelExtension>(
    entry: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
) -> Vec<Option<Start>> {
    let mut starts = literals(entry);
    for (position, &input) in entry.input_ids().iter().enumerate() {
        if let ArrayIrType::Dimension(dimension) = entry.atoms()[input.index()].r#type().as_ref()
            && let Some(maximum) = dimension.maximum_extent()
        {
            starts[input.index()] = Some(Start::new(Index::Input(position), maximum));
        }
    }

    for instruction in entry.instructions() {
        if let [output] = instruction.outputs() {
            starts[output.index()] = start(entry, instruction, &starts, &[]);
        }
    }

    starts
}

/// Returns a plan only when at least two iterations can overlap. The caller supplies a single-use body in the entry
/// region of a single-block cluster. Nested control flow and explicit copy groups retain their original schedules.
pub(super) fn plan_loop<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
    counted: Option<(usize, Range<usize>)>,
    requested: usize,
    entry: &[Option<Start>],
) -> Option<Pipeline> {
    let program = kernel.definition().body();
    let instruction = program.instruction(id).ok()?;
    let body = program.region_ref(instruction.regions()[1]).ok()?;
    let mut has_load = false;
    for instruction in body.instructions() {
        if !instruction.regions().is_empty() || matches!(instruction.operation(), KernelOperation::AsyncCopy(_)) {
            return None;
        }
        has_load |= matches!(instruction.operation(), KernelOperation::TileLoad(_));
    }
    if !has_load {
        return None;
    }

    let (counter, range, limit) = match counted {
        Some((counter, range)) => (counter, range, None),
        None => runtime_bounds(kernel, id)?,
    };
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
        } else if let Some(start) = entry[instruction.inputs()[position].index()] {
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
    let mut loads = Vec::new();
    let mut table = None;
    for (index, current) in body.instructions().iter().enumerate() {
        let [output] = current.outputs() else { continue };
        let inputs = current.inputs();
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

        // Scratch can have the same type as a parameter window. Require a direct binding to a read-only parameter and a
        // complete window for every program.
        let Some(source) = body.input_ids().iter().position(|input| *input == inputs[0]) else { continue };
        let root = instruction.inputs()[source];
        let Some(parameter) = program.input_ids().iter().position(|input| *input == root) else { continue };
        let parameter = &call.parameters()[parameter];
        let shape = parameter.r#type().static_shape().unwrap();
        let mapping = parameter.mapping();
        if parameter.access() != KernelParameterAccess::ReadOnly
            || !mapping.has_complete_tiles(call.grid(), shape.dimensions())
        {
            continue;
        }

        let Some(coordinates) =
            inputs[1..=block.len()].iter().map(|input| starts[input.index()]).collect::<Option<Vec<_>>>()
        else {
            continue;
        };

        if coordinates
            .iter()
            .zip(block)
            .zip(mapping.block_shape())
            .any(|((start, size), extent)| start.maximum.checked_add(*size).is_none_or(|end| end > *extent))
        {
            continue;
        }

        // Read a single byte only after proving its address. Keep the original load for the loop's own consumers.
        let tile = body.atoms()[output.index()].r#type().as_array_type().unwrap().clone();
        if table.is_none() && tile.data_type() == DataType::U8 && block.iter().all(|&size| size == 1) {
            table = Some((source, coordinates));
            starts[output.index()] = Some(Start::new(Index::Table(None), u8::MAX as usize));
            continue;
        }

        // Every row, mapped block and indexed tile must begin at a transfer boundary. No transfer crosses a row.
        let bytes = match tile.data_type() {
            DataType::BF16 | DataType::F16 => 2,
            DataType::I32 | DataType::U32 | DataType::F32 => 4,
            DataType::I64 | DataType::U64 | DataType::F64 => 8,
            _ => continue,
        };
        let last = block.len() - 1;
        let Some(width) =
            [16, 8, 4].into_iter().filter(|&size| size >= bytes).map(|size| size / bytes).find(|&width| {
                [
                    shape.dimensions()[last],
                    mapping.block_shape()[last],
                    block[last],
                    coordinates[last].scale,
                    coordinates[last].offset,
                ]
                .into_iter()
                .all(|elements| elements.is_multiple_of(width))
            })
        else {
            continue;
        };

        loads.push(PipelineLoad {
            instruction: InstructionId::new(body.id(), index),
            output: ValueId::new(body.id(), *output),
            source,
            tile,
            channel_stride: 0,
            width,
            starts: coordinates,
        });
    }

    let table = table.filter(|_| {
        loads
            .iter()
            .flat_map(|load| &load.starts)
            .any(|start| start.scale != 0 && matches!(start.index, Index::Table(_)))
    });

    (!loads.is_empty()).then_some(Pipeline { counter, range, limit, stages, table, loads })
}

impl<'c, 't> Lowering<'c, 't> {
    /// Reads the indirect index inside the same trip-count guard as its dependent transfers.
    pub(super) fn pipeline_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        carries: &[Lowered<'c, 't>],
        index: KernelValue<'c, 't>,
    ) -> Result<Option<KernelValue<'c, 't>>, Error> {
        let Some((source, starts)) = &pipeline.table else { return Ok(None) };
        let source = carries[*source].reference();
        let mut offset = source.offset;
        for (start, &stride) in starts.iter().zip(&source.strides) {
            let coordinate = self.pipeline_start(block, start, carries, index, None)?;
            let stride = self.index(block, stride)?;
            let step = append(block, arith::muli(coordinate, stride, self.location)?)?;
            offset = append(block, arith::addi(offset, step, self.location)?)?;
        }
        let value = self.load(block, &source.buffer, offset)?;
        Ok(Some(append(block, arith::index_castui(value, self.mlir_context.index_type(), self.location)?)?))
    }

    /// Reconstructs the proven element starts for one future counter without reading any mutable loop state.
    pub(super) fn pipeline_starts(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        load: &PipelineLoad,
        carries: &[Lowered<'c, 't>],
        index: KernelValue<'c, 't>,
        row: Option<KernelValue<'c, 't>>,
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let mut starts = load
            .starts
            .iter()
            .map(|start| self.pipeline_start(block, start, carries, index, row))
            .collect::<Result<Vec<_>, _>>()?;
        if load.channel_stride != 0 {
            self.shift_channels(block, &mut starts, load.channel_stride)?;
        }
        Ok(starts)
    }

    /// Emits a single coordinate. All scalar captures are immutable for the lifetime of the loop.
    fn pipeline_start(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        start: &Start,
        carries: &[Lowered<'c, 't>],
        index: KernelValue<'c, 't>,
        row: Option<KernelValue<'c, 't>>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        if start.scale == 0 {
            return self.index(block, start.offset);
        }

        let mut value = match start.index {
            Index::Counter => index,
            Index::Table(None) => row.unwrap(),
            Index::Input(position) | Index::Table(Some(position)) => {
                let base = match &carries[position] {
                    Lowered::Dimension(extent) => *extent,
                    Lowered::Array(input) => {
                        let zero = self.index(block, 0)?;
                        let scalar = self.load(block, input, zero)?;
                        append(block, arith::index_castui(scalar, self.mlir_context.index_type(), self.location)?)?
                    }
                    _ => unreachable!(),
                };
                if matches!(start.index, Index::Table(_)) {
                    append(block, arith::addi(base, row.unwrap(), self.location)?)?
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

/// One coordinate available to the producer before the loop body runs.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Index {
    /// Future induction value.
    Counter,

    /// Position of an unchanged dimension or scalar.
    Input(usize),

    /// The byte looked up for this iteration, optionally added to a fixed base input.
    Table(Option<usize>),
}

/// A non-negative element start of the form `scale * index + offset`.
#[derive(Copy, Clone)]
pub(super) struct Start {
    /// Variable part of this coordinate.
    index: Index,

    /// Multiplier of the selected index. A zero multiplier represents a constant.
    scale: usize,

    /// Constant displacement.
    offset: usize,

    /// Inclusive upper bound over the entire counter range.
    maximum: usize,
}

impl Start {
    /// Returns the coordinate before scaling or adding a constant.
    fn new(index: Index, maximum: usize) -> Self {
        Self { index, scale: 1, offset: 0, maximum }
    }

    /// Returns an exact constant independent of the loop state.
    fn constant(value: usize) -> Self {
        Self { index: Index::Counter, scale: 0, offset: value, maximum: value }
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

/// Recognizes zero-based loops bounded by an unchanged scalar in the loop state.
fn runtime_bounds<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
) -> Option<(usize, Range<usize>, Option<usize>)> {
    let program = kernel.definition().body();
    let instruction = program.instruction(id).ok()?;
    let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else { return None };
    let body = program.region_ref(instruction.regions()[1]).ok()?;

    // Replacing the predicate is safe only when the strict comparison is its entire computation.
    let condition = program.region_ref(instruction.regions()[0]).ok()?;
    let [comparison] = condition.instructions() else { return None };
    let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Compare(compare))) = comparison.operation()
    else {
        return None;
    };
    if compare.direction() != ComparisonDirection::LessThan || comparison.outputs() != condition.output_ids() {
        return None;
    }

    let [index, end] = comparison.inputs() else { return None };
    let counter = condition.input_ids().iter().position(|input| input == index)?;
    let limit = condition.input_ids().iter().position(|input| input == end)?;
    let r#type = condition.atoms()[index.index()].r#type();
    let array = r#type.as_array_type().ok()?;
    let maximum = match array.data_type() {
        DataType::I64 => i64::MAX as usize,
        DataType::U32 => u32::MAX as usize,
        _ => return None,
    };
    if array.rank() != 0
        || condition.atoms()[end.index()].r#type() != r#type
        || body.input_ids()[limit] != body.output_ids()[limit]
    {
        return None;
    }

    let constant = |value: ValueId| -> Option<usize> {
        let region = program.region(value.region()).ok()?;
        if let Atom::Constant(ArrayIrValue::Array(array)) = &region.atoms()[value.atom().index()] {
            return integer_literal(array);
        }
        let producer = program.instruction(program.producer(value).ok()??).ok()?;
        let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(value))) = producer.operation()
        else {
            return None;
        };
        integer_literal(value.value())
    };
    let next = program.producer(ValueId::new(body.id(), body.output_ids()[counter])).ok()??;
    let increment = program.instruction(next).ok()?;
    let [input, step] = increment.inputs() else { return None };
    if !matches!(increment.operation(), KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_))))
        || *input != body.input_ids()[counter]
        || constant(ValueId::new(id.region(), instruction.inputs()[counter]))? != 0
        || constant(ValueId::new(body.id(), *step))? != 1
    {
        return None;
    }

    // The counter stops at its same-type limit even if the iteration bound exceeds the largest such value.
    Some((counter, 0..operation.iteration_bound()?.min(maximum), Some(limit)))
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
            (range.contains(&start.offset) && range.contains(&start.maximum)).then_some(start)?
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
            let value = starts[value.index()]?;
            let limit = starts[limit.index()]?;
            (limit.scale == 0 && value.maximum <= limit.offset).then_some(value)?
        }
        (_, [left, right]) => {
            let (mut value, mut constant) = (starts[left.index()]?, starts[right.index()]?);
            if constant.scale != 0 && value.scale == 0 {
                (value, constant) = (constant, value);
            }
            match operation {
                ArrayIrOperation::Array(ArrayOperation::Add(_))
                | ArrayIrOperation::Dimension(DimensionOperation::Add(_)) => {
                    // Packed rows belonging to one head have a common base in the enclosing region.
                    if constant.scale != 0 {
                        let ((Index::Input(base), Index::Table(None)) | (Index::Table(None), Index::Input(base))) =
                            (value.index, constant.index)
                        else {
                            return None;
                        };
                        if value.scale != 1 || constant.scale != 1 {
                            return None;
                        }
                        value.index = Index::Table(Some(base));
                    }
                    value.offset = value.offset.checked_add(constant.offset)?;
                    value.maximum = value.maximum.checked_add(constant.maximum)?;
                }
                ArrayIrOperation::Array(ArrayOperation::Mul(_))
                | ArrayIrOperation::Dimension(DimensionOperation::Mul(_))
                    if constant.scale == 0 =>
                {
                    value.scale = value.scale.checked_mul(constant.offset)?;
                    value.offset = value.offset.checked_mul(constant.offset)?;
                    value.maximum = value.maximum.checked_mul(constant.offset)?;
                }
                ArrayIrOperation::Dimension(DimensionOperation::Min(_))
                    if constant.scale == 0 && value.maximum <= constant.offset => {}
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

    use ryft_core::{Add, Compare, Mul, ReferenceRead, bf16};
    use ryft_kernels::{
        Grid, GridAxis, KernelCallOperation, KernelContextExtension, KernelDefinition, KernelParameter, KernelSchedule,
        ParameterWindow,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{Context, Operation, Type, Value};

    use crate::kernels::gpu::lowering::module;
    use crate::kernels::gpu::lowering::tests::assert_serializes;
    use crate::kernels::gpu::tests::operations;
    use crate::kernels::gpu::{Options, Target};

    use super::*;

    /// Plans the only loop in a test kernel with up to four stages.
    fn plan(definition: &KernelDefinition) -> Option<Pipeline> {
        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region_ref();
        let (id, _) = entry
            .instructions_in_closure()
            .find(|(_, instruction)| {
                matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
            })
            .unwrap();
        plan_loop(&kernel, id, kernel.counted_loop(id), 4, &entry_starts(entry))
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
            context.for_loop(1..4, state, |index, state| {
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
    fn test_plan_loop_index_table() {
        /// Fetch two tiles from the same row of a packed window.
        #[kernel(crate = "ryft_kernels", grid(group = 2))]
        fn gather(
            #[input(data_type = U8, rank = 2)] table: &Array,
            #[input(data_type = U32, rank = 2)] left: &Array,
            #[input(data_type = U32, rank = 2)] right: &Array,
            #[output(data_type = U32, shape = [2, 4], block = [1, 4], index = [group, 0])] output: &mut Array,
        ) {
            let rows = table.tiles([1, 1]).pad(0);
            let x = left.tiles([1, 4]).pad(0);
            let y = right.tiles([1, 4]).pad(0);
            let head = group as u32;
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
            let table = ArrayType::new_static(DataType::U8, [2, slots]);
            let values = ArrayType::new_static(DataType::U32, [rows, 4]);
            gather::definition(&table, &values, &values).unwrap()
        };

        // The table must cover all three iterations and the last window must fit even when the byte is 255.
        assert!(plan(&definition(258, 1024)).is_none());
        assert!(plan(&definition(259, 1023)).is_none());
        let definition = definition(259, 1024);
        let pipeline = plan(&definition).unwrap();
        assert_eq!(pipeline.loads().len(), 2);
        assert_eq!(pipeline.loads()[0].starts[0].maximum, 1023);

        // Each issue reads just one byte for the two transfers, including during warmup.
        let mlir_context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::default().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let kernel = definition.verify().unwrap();
        let (module, _, _, _) = module(&mlir_context, &kernel, &target, &Options::default(), &schedule).unwrap();
        let byte = mlir_context.signless_integer_type(8).as_ref();
        let lookups = operations(&module)
            .into_iter()
            .filter(|operation| {
                operation.name().as_str() == Ok("arith.index_castui")
                    && operation.operand_value(0).unwrap().r#type().unwrap() == byte
            })
            .count();
        assert_eq!(lookups, 3);
        assert_serializes(&module);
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
        for (columns, width) in [(32, 8), (36, 4), (34, 2)] {
            let plan = pipeline(224, columns, 1, false).unwrap();
            assert_eq!(plan.counter(), 1);
            assert_eq!(plan.range(), 0..7);
            assert_eq!(plan.limit(), Some(2));
            assert_eq!(plan.stages(), 4);
            let load = &plan.loads()[0];
            assert_eq!(load.source(), 0);
            assert_eq!(load.width(), width);
        }
        assert!(pipeline(224, 33, 1, false).is_none());

        // A later iteration could fail its checked conversion, skip a tile, or never execute.
        assert!(pipeline(223, 32, 1, false).is_none());
        assert!(pipeline(224, 32, 2, false).is_none());
        assert!(pipeline(224, 32, 1, true).is_none());
    }
}
