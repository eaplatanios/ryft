//! Proves which tile loads a Mosaic GPU loop can issue ahead of their consumers.
//!
//! An eligible loop has a known counter range or a runtime limit that can only shorten that range. Each tile must come
//! from a read-only parameter and fit its mapped window for every iteration. The compiler reconstructs element starts
//! from the future counter and invariant dimensions. Index computations and their ordered checks stay in place.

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

/// Returns a plan only when at least two iterations can overlap. The caller supplies a single-use body in the entry
/// region of a single-block cluster. Nested control flow and explicit copy groups retain their original schedules.
pub(super) fn plan_loop<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
    requested: usize,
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

    let (counter, range, limit) = loop_bounds(kernel, id)?;
    let stages = requested.min(MAXIMUM_COPY_GROUPS).min(range.len());
    if stages < 2 {
        return None;
    }

    // Seed only the counter and unchanged dimensions. Memory reads and updates to other carries cannot supply a future
    // address, even if their values have the same type as the counter.
    let mut starts = vec![None; body.atoms().len()];
    for (position, &input) in body.input_ids().iter().enumerate() {
        if position == counter {
            starts[input.index()] = Some(Start { dimension: None, scale: 1, offset: 0, maximum: range.end - 1 });
        } else if body.output_ids()[position] == input
            && let ArrayIrType::Dimension(dimension) = body.atoms()[input.index()].r#type().as_ref()
            && let Some(maximum) = dimension.maximum_extent()
        {
            starts[input.index()] = Some(Start { dimension: Some(position), scale: 1, offset: 0, maximum });
        }
    }

    for (index, atom) in body.atoms().iter().enumerate() {
        if let Atom::Constant(value) = atom {
            starts[index] = match value {
                ArrayIrValue::Array(array) => integer_literal(array).map(Start::constant),
                ArrayIrValue::Dimension(value) => Some(Start::constant(value.extent())),
                ArrayIrValue::Reference(_) => None,
            };
        }
    }

    let call = kernel.definition().operation();
    let mut comparisons = vec![None; body.atoms().len()];
    let mut loads = Vec::new();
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

        let Some(starts) =
            inputs[1..=block.len()].iter().map(|input| starts[input.index()]).collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        if starts
            .iter()
            .zip(block)
            .zip(mapping.block_shape())
            .any(|((start, size), extent)| start.maximum.checked_add(*size).is_none_or(|end| end > *extent))
        {
            continue;
        }

        // Every row, mapped block and indexed tile must begin at a transfer boundary. No transfer crosses a row.
        let tile = body.atoms()[output.index()].r#type().as_array_type().unwrap().clone();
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
                    starts[last].scale,
                    starts[last].offset,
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
            width,
            starts,
        });
    }

    (!loads.is_empty()).then_some(Pipeline { counter, range, limit, stages, loads })
}

impl<'c, 't> Lowering<'c, 't> {
    /// Reconstructs the proven element starts for one future counter without reading any mutable loop state.
    pub(super) fn pipeline_starts(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        load: &PipelineLoad,
        carries: &[Lowered<'c, 't>],
        index: KernelValue<'c, 't>,
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        load.starts
            .iter()
            .map(|start| {
                if start.scale == 0 {
                    return self.index(block, start.offset);
                }

                let mut value = start.dimension.map_or(index, |position| carries[position].dimension());
                if start.scale != 1 {
                    let scale = self.index(block, start.scale)?;
                    value = append(block, arith::muli(value, scale, self.location)?)?;
                }
                if start.offset != 0 {
                    let offset = self.index(block, start.offset)?;
                    value = append(block, arith::addi(value, offset, self.location)?)?;
                }
                Ok(value)
            })
            .collect()
    }
}

/// A non-negative element start of the form `scale * index + offset`.
#[derive(Copy, Clone)]
struct Start {
    /// Position of an invariant dimension in the loop state. `None` selects the counter.
    dimension: Option<usize>,

    /// Multiplier of the selected index. A zero multiplier represents a constant.
    scale: usize,

    /// Constant displacement.
    offset: usize,

    /// Inclusive upper bound over the entire counter range.
    maximum: usize,
}

impl Start {
    /// Returns an exact constant independent of the loop state.
    fn constant(value: usize) -> Self {
        Self { dimension: None, scale: 0, offset: value, maximum: value }
    }
}

/// Recognizes counted loops and zero-based loops bounded by an unchanged scalar in the loop state.
fn loop_bounds<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
) -> Option<(usize, Range<usize>, Option<usize>)> {
    if let Some((counter, range)) = kernel.counted_loop(id) {
        return Some((counter, range, None));
    }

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
        (ArrayIrOperation::Array(ArrayOperation::Select(_)), [predicate, value, limit])
            if comparisons[predicate.index()] == Some(&inputs[1..])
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
            if constant.scale != 0 {
                return None;
            }
            let constant = constant.offset;
            match operation {
                ArrayIrOperation::Array(ArrayOperation::Add(_))
                | ArrayIrOperation::Dimension(DimensionOperation::Add(_)) => {
                    value.offset = value.offset.checked_add(constant)?;
                    value.maximum = value.maximum.checked_add(constant)?;
                }
                ArrayIrOperation::Array(ArrayOperation::Mul(_))
                | ArrayIrOperation::Dimension(DimensionOperation::Mul(_)) => {
                    value.scale = value.scale.checked_mul(constant)?;
                    value.offset = value.offset.checked_mul(constant)?;
                    value.maximum = value.maximum.checked_mul(constant)?;
                }
                ArrayIrOperation::Dimension(DimensionOperation::Min(_)) if value.maximum <= constant => {}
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
    use pretty_assertions::assert_eq;

    use ryft_core::{Add, Compare, Mul, ReferenceRead, bf16};
    use ryft_kernels::{
        Grid, GridAxis, KernelCallOperation, KernelContextExtension, KernelDefinition, KernelParameter, ParameterWindow,
    };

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
        plan_loop(&kernel, id, 4)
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
        assert_eq!(load.starts[0].dimension, Some(2));
        assert_eq!(load.starts[1].scale, 2);
        assert_eq!(load.starts[1].offset, 1);
        assert_eq!(load.starts[1].maximum, 7);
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
