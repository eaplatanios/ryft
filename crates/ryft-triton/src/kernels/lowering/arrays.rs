//! Typed elementwise operations and reductions on logical arrays with power-of-two physical tiles.

use ryft_core::{
    Accuracy, Array, ArrayOperation, ArrayType, ComparisonDirection, DOT_OPERATION_NAME, DataType, DotAlgorithm,
    DotAlgorithmPreset, DotDimensionNumbers, DotInputPrecision, DotOperation, DotPrecision, Operation as CoreOperation,
    ReductionKind,
};
use ryft_mlir::dialects::triton::tt;
use ryft_mlir::dialects::{arith, math};
use ryft_mlir::{Block, DetachedBlock, Operation, Type, Value};

use crate::kernels::Error;

use super::{Lowering, Native, append, shape, unsupported};

impl<'c, 't> Lowering<'c, 't> {
    /// Emits an exact typed zero or one and broadcasts it to the requested logical tile.
    pub(super) fn zero_or_one(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        data_type: DataType,
        shape: &[usize],
        one: bool,
    ) -> Result<Native<'c, 't>, Error> {
        let location = self.location;
        let scalar = match data_type {
            DataType::F16 | DataType::BF16 | DataType::F32 => {
                let value = if one { 1.0 } else { 0.0 };
                let attribute = match data_type {
                    DataType::F16 => self.context.float_attribute(self.context.float16_type(), value),
                    DataType::BF16 => self.context.float_attribute(self.context.bfloat16_type(), value),
                    _ => self.context.float_attribute(self.context.float32_type(), value),
                };
                append(block, arith::constant(attribute, location)?)?
            }
            DataType::I32 | DataType::U32 => append(
                block,
                arith::constant(
                    self.context.integer_attribute(self.context.signless_integer_type(32), i64::from(one)),
                    location,
                )?,
            )?,
            DataType::I64 => self.integer(block, i64::from(one))?,
            DataType::Boolean => self.boolean(block, one)?,
            _ => return Err(unsupported("array", "unsupported constant type")),
        };
        self.splat(block, scalar, data_type, shape)
    }

    /// Emits the coordinates of a tile of type `output` along `axis`. Coordinates in the physical padding exceed
    /// the logical extent, which is harmless because padding never reaches global memory.
    fn iota(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        operation: &ArrayOperation<Array>,
        axis: usize,
        output: &ArrayType,
    ) -> Result<Native<'c, 't>, Error> {
        let output_shape = shape(output)?;
        let coordinates = self.indices(block, &output_shape)?.0[axis];
        match output.data_type() {
            DataType::I64 => Ok(coordinates),
            DataType::I32 | DataType::U32 => append(
                block,
                arith::trunci(coordinates, self.r#type(output.data_type(), &output_shape)?, self.location)?,
            ),
            DataType::F32 => {
                append(block, arith::sitofp(coordinates, self.r#type(DataType::F32, &output_shape)?, self.location)?)
            }
            _ => Err(unsupported(operation.name(), "iota requires an F32, I32, U32 or I64 element type")),
        }
    }

    /// Broadcasts `input` to a tile of type `output`, where `output_axes` contains the output axis of each input axis.
    fn broadcast(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        operation: &ArrayOperation<Array>,
        input: Native<'c, 't>,
        input_type: &ArrayType,
        output_axes: &[usize],
        output: &ArrayType,
    ) -> Result<Native<'c, 't>, Error> {
        let output_shape = shape(output)?;
        if input_type.rank() == 0 {
            return self.splat(block, input, output.data_type(), &output_shape);
        }
        if output_axes.windows(2).any(|axes| axes[0] >= axes[1]) {
            return Err(unsupported(operation.name(), "broadcast axes must preserve source order"));
        }
        let source = shape(input_type)?;
        let mut expanded = vec![1; output_shape.len()];
        for (axis, output_axis) in output_axes.iter().enumerate() {
            expanded[*output_axis] = source[axis];
        }
        let reshaped = append(
            block,
            tt::reshape(input, false, false, self.r#type(output.data_type(), &expanded)?, self.location)?,
        )?;
        append(block, tt::broadcast(reshaped, self.r#type(output.data_type(), &output_shape)?, self.location)?)
    }

    /// Triton replaces a single F32 maximum combiner with `redux.sync.max.NaN.f32` on SM100. LLVM requires a family
    /// or architecture-specific target for that instruction. The plain `sm_100` target uses a shuffle reduction
    /// with this explicit combiner for both F32 and widened F16 inputs.
    fn maximum(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        left: Native<'c, 't>,
        right: Native<'c, 't>,
    ) -> Result<Native<'c, 't>, Error> {
        use arith::FloatingPointComparisonPredicate as FloatPredicate;

        let location = self.location;
        if !self.explicit_maximum {
            return append(block, arith::maximumf(left, right, location)?);
        }

        // An ordered comparison with a NaN on the right is false. Explicitly prefer a NaN on the left as well.
        let left_nan = append(block, arith::cmpf(left, left, FloatPredicate::NotEqual, location)?)?;
        let greater = append(block, arith::cmpf(left, right, FloatPredicate::GreaterThan, location)?)?;
        let take_left = append(block, arith::ori(left_nan, greater, location)?)?;
        let selected = append(block, arith::select(take_left, left, right, location)?)?;

        // Equal numbers have identical bits except for signed zeros. AND keeps the sign only for two negative zeros.
        let equal = append(block, arith::cmpf(left, right, FloatPredicate::Equal, location)?)?;
        let integer = self.context.signless_integer_type(32);
        let left = append(block, arith::bitcast(left, integer, location)?)?;
        let right = append(block, arith::bitcast(right, integer, location)?)?;
        let bits = append(block, arith::andi(left, right, location)?)?;
        let tied = append(block, arith::bitcast(bits, self.context.float32_type(), location)?)?;
        append(block, arith::select(equal, tied, selected, location)?)
    }

    /// Reduces pairs of values and logical indices. A NaN wins against every number, and equal candidates
    /// (including two NaNs or signed zeros) keep the lower index. Padded lanes take negative infinity with an
    /// index larger than any valid index, so even a row of negative infinities selects its first element.
    fn argmax(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        input: Native<'c, 't>,
        input_type: &ArrayType,
        axis: usize,
        output: &ArrayType,
    ) -> Result<Native<'c, 't>, Error> {
        use arith::FloatingPointComparisonPredicate as FloatPredicate;

        let location = self.location;
        let input_shape = shape(input_type)?;
        if input_type.data_type() != DataType::F32 || output.data_type() != DataType::I32 {
            return Err(unsupported("argmax", "requires F32 inputs and I32 indices"));
        }
        if input_shape.get(axis).is_none_or(|&extent| extent == 0 || extent > i32::MAX as usize) {
            return Err(unsupported("argmax", "requires a nonempty axis within signed 32-bit bounds"));
        }

        let (coordinates, valid) = self.indices(block, &input_shape)?;
        let indices =
            append(block, arith::trunci(coordinates[axis], self.r#type(DataType::I32, &input_shape)?, location)?)?;
        let float = self.context.float32_type();
        let low = append(block, arith::constant(self.context.float_attribute(float, f64::NEG_INFINITY), location)?)?;
        let low = self.splat(block, low, DataType::F32, &input_shape)?;
        let values = append(block, arith::select(valid, input, low, location)?)?;
        let pair = [(float.as_ref(), location), (self.context.signless_integer_type(32).as_ref(), location)];
        let mut combine = self.context.block(&[pair, pair].concat());
        let left = combine.argument(0)?.as_ref();
        let left_index = combine.argument(1)?.as_ref();
        let right = combine.argument(2)?.as_ref();
        let right_index = combine.argument(3)?.as_ref();
        let left_nan = append(&mut combine, arith::cmpf(left, left, FloatPredicate::NotEqual, location)?)?;
        let right_nan = append(&mut combine, arith::cmpf(right, right, FloatPredicate::NotEqual, location)?)?;
        let greater = append(&mut combine, arith::cmpf(left, right, FloatPredicate::GreaterThan, location)?)?;
        let equal = append(&mut combine, arith::cmpf(left, right, FloatPredicate::Equal, location)?)?;
        let both_nan = append(&mut combine, arith::andi(left_nan, right_nan, location)?)?;
        let tie = append(&mut combine, arith::ori(both_nan, equal, location)?)?;
        let better = append(&mut combine, arith::ori(left_nan, greater, location)?)?;
        let earlier = append(
            &mut combine,
            arith::cmpi(left_index, right_index, arith::IntegerComparisonPredicate::SignedLessThan, location)?,
        )?;
        let take_left = append(&mut combine, arith::select(tie, earlier, better, location)?)?;
        let value = append(&mut combine, arith::select(take_left, left, right, location)?)?;
        let index = append(&mut combine, arith::select(take_left, left_index, right_index, location)?)?;
        combine.append_operation(tt::reduce_return(&[value, index], location)?)?;
        let output_shape = shape(output)?;
        let result = block.append_operation(tt::reduce(
            &[values, indices],
            axis as i64,
            &[self.r#type(DataType::F32, &output_shape)?, self.r#type(DataType::I32, &output_shape)?],
            combine.try_into()?,
            location,
        )?)?;
        Ok(result.result(1)?.as_ref())
    }

    /// Constructs admitted arithmetic over canonical logical array types.
    pub(super) fn array(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        operation: &ArrayOperation<Array>,
        inputs: &[Native<'c, 't>],
        types: &[ArrayType],
        output: &ArrayType,
    ) -> Result<Native<'c, 't>, Error> {
        let output_shape = shape(output)?;
        // Keep F64 local to explicit widening, sum and narrowing. In particular, a new floating type must never
        // reach the integer comparison or Boolean constant fallbacks below.
        if (output.data_type() == DataType::F64 || types.iter().any(|input| input.data_type() == DataType::F64))
            && !matches!(operation, ArrayOperation::ConvertElementType(_) | ArrayOperation::Reduce(_))
        {
            return Err(unsupported(operation.name(), "F64 tiles support only conversions and sum reductions"));
        }
        let output_type = self.r#type(output.data_type(), &output_shape)?;
        let location = self.location;
        let mut values = inputs.to_vec();
        if matches!(
            operation,
            ArrayOperation::Add(_)
                | ArrayOperation::Sub(_)
                | ArrayOperation::Mul(_)
                | ArrayOperation::Div(_)
                | ArrayOperation::Max(_)
                | ArrayOperation::Compare(_)
                | ArrayOperation::Select(_)
        ) {
            // Canonical inference broadcasts elementwise operands and promotes their element types, but the native
            // operations require operands of one type and shape. Splat scalars and expand singleton dimensions
            // before arithmetic. The predicate of a select is Boolean by construction.
            for (value, r#type) in values.iter_mut().zip(types) {
                if r#type.rank() == 0 && !output_shape.is_empty() {
                    *value = self.splat(block, *value, r#type.data_type(), &output_shape)?;
                } else if shape(r#type)? != output_shape {
                    let axes = (output.rank() - r#type.rank()..output.rank()).collect::<Vec<_>>();
                    let expanded = ArrayType::new_static(r#type.data_type(), output_shape.clone());
                    *value = self.broadcast(block, operation, *value, r#type, &axes, &expanded)?;
                }
            }
            let data_types = if matches!(operation, ArrayOperation::Select(_)) { &types[1..] } else { types };
            if data_types.windows(2).any(|pair| pair[0].data_type() != pair[1].data_type()) {
                return Err(unsupported(operation.name(), "elementwise operands require equal element types"));
            }
        }
        Ok(match operation {
            ArrayOperation::Constant(operation) => self.constant(block, operation.value())?,
            ArrayOperation::Zero(_)
            | ArrayOperation::ZeroLike(_)
            | ArrayOperation::One(_)
            | ArrayOperation::OneLike(_) => {
                let one = matches!(operation, ArrayOperation::One(_) | ArrayOperation::OneLike(_));
                self.zero_or_one(block, output.data_type(), &output_shape, one)?
            }
            ArrayOperation::FillLike(operation) => {
                let scalar = self.constant(block, operation.value())?;
                self.splat(block, scalar, output.data_type(), &output_shape)?
            }
            ArrayOperation::Iota(iota) => self.iota(block, operation, iota.dimension(), output)?,
            ArrayOperation::IotaLike(iota) => self.iota(block, operation, iota.dimension(), output)?,
            ArrayOperation::ArgMax(reduction) => self.argmax(block, inputs[0], &types[0], reduction.axis(), output)?,
            ArrayOperation::Add(_) if output.data_type() == DataType::F32 => {
                append(block, arith::addf(values[0], values[1], location)?)?
            }
            ArrayOperation::Add(_) if matches!(output.data_type(), DataType::I64 | DataType::I32 | DataType::U32) => {
                append(block, arith::addi(values[0], values[1], location)?)?
            }
            ArrayOperation::Sub(_) if output.data_type() == DataType::F32 => {
                append(block, arith::subf(values[0], values[1], location)?)?
            }
            ArrayOperation::SaturatingSub(_) => {
                return Err(unsupported(operation.name(), "integer saturation has no portable Triton implementation"));
            }
            ArrayOperation::Mul(_) if output.data_type() == DataType::F32 => {
                append(block, arith::mulf(values[0], values[1], location)?)?
            }
            ArrayOperation::Mul(_) if matches!(output.data_type(), DataType::I32 | DataType::U32) => {
                append(block, arith::muli(values[0], values[1], location)?)?
            }
            ArrayOperation::Div(_) if output.data_type() == DataType::F32 => {
                append(block, arith::divf(values[0], values[1], location)?)?
            }
            ArrayOperation::Neg(_) if output.data_type() == DataType::F32 => {
                append(block, arith::negf(inputs[0], location)?)?
            }
            ArrayOperation::Max(_) if output.data_type() == DataType::F32 => {
                append(block, arith::maximumf(values[0], values[1], location)?)?
            }
            ArrayOperation::Rsqrt(rsqrt)
                if output.data_type() == DataType::F32 && rsqrt.accuracy() == Accuracy::Default =>
            {
                append(block, math::rsqrt(inputs[0], location)?)?
            }
            ArrayOperation::Exp(exp) if output.data_type() == DataType::F32 => {
                if exp.accuracy() != Accuracy::Default {
                    return Err(unsupported(operation.name(), "only default exponential accuracy is supported"));
                }
                append(block, math::exp(inputs[0], location)?)?
            }
            ArrayOperation::ConvertElementType(conversion) if !conversion.bitcast() => {
                match (types[0].data_type(), output.data_type()) {
                    (DataType::F16 | DataType::BF16, DataType::F32) | (DataType::F32, DataType::F64) => {
                        append(block, arith::extf(inputs[0], output_type, location)?)?
                    }
                    (DataType::F32, DataType::F16 | DataType::BF16) | (DataType::F64, DataType::F32) => {
                        append(block, arith::truncf(inputs[0], output_type, location)?)?
                    }
                    (DataType::I64, DataType::U32) => append(block, arith::trunci(inputs[0], output_type, location)?)?,
                    _ => return Err(unsupported(operation.name(), "unsupported tile element conversion")),
                }
            }
            ArrayOperation::Compare(operation) => {
                if matches!(types[0].data_type(), DataType::F16 | DataType::BF16 | DataType::F32) {
                    append(
                        block,
                        arith::cmpf(values[0], values[1], float_comparison(operation.direction()), location)?,
                    )?
                } else {
                    append(
                        block,
                        arith::cmpi(
                            values[0],
                            values[1],
                            integer_comparison(
                                operation.direction(),
                                matches!(types[0].data_type(), DataType::Boolean | DataType::U32),
                            ),
                            location,
                        )?,
                    )?
                }
            }
            ArrayOperation::Select(_) => append(block, arith::select(values[0], values[1], values[2], location)?)?,
            ArrayOperation::Reshape(_) => {
                let input_shape = shape(&types[0])?;
                // A singleton has no physical padding. Inserting or removing one leaves every padded and valid
                // lane at the same linear position, even when another axis has a non-power-of-two extent.
                let unpadded = input_shape.iter().chain(&output_shape).all(|extent| extent.is_power_of_two());
                if !unpadded && input_shape.iter().filter(|&&n| n != 1).ne(output_shape.iter().filter(|&&n| n != 1)) {
                    return Err(unsupported(operation.name(), "reshape would change the positions of padded lanes"));
                }
                if types[0].rank() == 0 {
                    self.splat(block, inputs[0], output.data_type(), &output_shape)?
                } else if output_shape.is_empty() {
                    append(block, tt::unsplat(inputs[0], output_type, location)?)?
                } else {
                    append(block, tt::reshape(inputs[0], false, false, output_type, location)?)?
                }
            }
            ArrayOperation::Broadcast(broadcast) => {
                self.broadcast(block, operation, inputs[0], &types[0], broadcast.output_axes(), output)?
            }
            ArrayOperation::BroadcastLike(broadcast) => {
                self.broadcast(block, operation, inputs[0], &types[0], broadcast.output_axes(), output)?
            }
            ArrayOperation::Transpose(operation) => {
                let permutation =
                    operation.permutation().normalize(output_shape.len()).map_err(ryft_core::ProgramError::from)?;
                append(
                    block,
                    tt::trans(
                        inputs[0],
                        &permutation.iter().map(|axis| *axis as i32).collect::<Vec<_>>(),
                        output_type,
                        location,
                    )?,
                )?
            }
            ArrayOperation::Reduce(operation)
                if matches!(
                    (operation.kind(), output.data_type()),
                    (ReductionKind::Sum | ReductionKind::Max, DataType::F16 | DataType::F32)
                        | (ReductionKind::Sum, DataType::F64)
                ) =>
            {
                if operation.axes().is_empty() {
                    return Ok(inputs[0]);
                }
                let mut current_shape = shape(&types[0])?;
                let (_, mask) = self.indices(block, &current_shape)?;
                let maximum = operation.kind() == ReductionKind::Max;
                // Narrow sums accumulate in F32 across all axes and round only the final result. Widening also
                // preserves the ordering of F16 values for maximum and lets both reductions share the same mask.
                let (input, accumulator) = if output.data_type() == DataType::F16 {
                    let wide = self.r#type(DataType::F32, &current_shape)?;
                    (append(block, arith::extf(inputs[0], wide, location)?)?, DataType::F32)
                } else {
                    (inputs[0], output.data_type())
                };
                let identity = if accumulator == DataType::F64 {
                    self.context.float_attribute(self.context.float64_type(), 0.0)
                } else {
                    let identity = if maximum { f64::NEG_INFINITY } else { 0.0 };
                    self.context.float_attribute(self.context.float32_type(), identity)
                };
                let identity = append(block, arith::constant(identity, location)?)?;
                let float = identity.r#type()?;
                let identity = self.splat(block, identity, accumulator, &current_shape)?;
                let mut result = append(block, arith::select(mask, input, identity, location)?)?;
                let mut axes = operation.axes().to_vec();
                axes.sort_unstable_by(|left, right| right.cmp(left));
                for axis in axes {
                    current_shape.remove(axis);
                    let mut combine = self.context.block(&[(float, location); 2]);
                    let left = combine.argument(0)?.as_ref();
                    let right = combine.argument(1)?.as_ref();
                    let combined = if maximum {
                        self.maximum(&mut combine, left, right)?
                    } else {
                        append(&mut combine, arith::addf(left, right, location)?)?
                    };
                    combine.append_operation(tt::reduce_return(&[combined], location)?)?;
                    result = append(
                        block,
                        tt::reduce(
                            &[result],
                            axis as i64,
                            &[self.r#type(accumulator, &current_shape)?],
                            combine.try_into()?,
                            location,
                        )?,
                    )?;
                }
                if accumulator == output.data_type() {
                    result
                } else {
                    append(block, arith::truncf(result, output_type, location)?)?
                }
            }
            ArrayOperation::Dot(operation) => {
                validate_dot(operation, types, output)?;
                if matches!(types[0].data_type(), DataType::F16 | DataType::BF16) {
                    return self.half_dot(block, inputs, types, &output_shape);
                }
                let zero = append(
                    block,
                    arith::constant(self.context.float_attribute(self.context.float32_type(), 0.0), location)?,
                )?;
                let mut operands = Vec::new();
                for (value, r#type) in inputs.iter().zip(types) {
                    let shape = shape(r#type)?;
                    let (_, mask) = self.indices(block, &shape)?;
                    let padding = self.splat(block, zero, DataType::F32, &shape)?;
                    operands.push(append(block, arith::select(mask, *value, padding, location)?)?);
                }
                let accumulator = self.splat(block, zero, DataType::F32, &output_shape)?;
                append(
                    block,
                    tt::dot(operands[0], operands[1], accumulator, tt::InputPrecision::Ieee, 0, output_type, location)?,
                )?
            }
            _ => {
                return Err(unsupported(
                    operation.name(),
                    "array operation or geometry is outside the portable Triton subset",
                ));
            }
        })
    }

    /// Computes a rank-two F16 or BF16 product with F32 accumulation. Replicate a short row tile to the minimum
    /// matrix height of 16 and select just the original rows afterward. Rows are independent, and this keeps
    /// each dot operand and the accumulator within the same construction limits as ordinary tiles.
    fn half_dot(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        inputs: &[Native<'c, 't>],
        types: &[ArrayType],
        output: &[usize],
    ) -> Result<Native<'c, 't>, Error> {
        let location = self.location;
        let element = types[0].data_type();
        let mut operands = Vec::new();
        for (input, r#type) in inputs.iter().zip(types) {
            let shape = shape(r#type)?;
            let (_, mask) = self.indices(block, &shape)?;
            let zero = self.zero_or_one(block, element, &shape, false)?;
            operands.push(append(block, arith::select(mask, *input, zero, location)?)?);
        }
        let [rows, depth] = self.physical(&shape(&types[0])?)?[..] else { unreachable!() };
        let columns = self.physical(output)?[1];
        if depth < 16 || columns < 16 {
            return Err(unsupported(
                DOT_OPERATION_NAME,
                &format!("{element:?} products require physical depth and width of at least 16"),
            ));
        }
        if rows < 16 {
            let input = self.r#type(element, &[1, rows, depth])?;
            let repeated = self.r#type(element, &[16 / rows, rows, depth])?;
            let tile = self.r#type(element, &[16, depth])?;
            let grouped = append(block, tt::reshape(operands[0], false, false, input, location)?)?;
            let repeated = append(block, tt::broadcast(grouped, repeated, location)?)?;
            operands[0] = append(block, tt::reshape(repeated, false, false, tile, location)?)?;
        }
        let accumulator = self.zero_or_one(block, DataType::F32, &[rows.max(16), columns], false)?;
        let result = append(
            block,
            tt::dot(
                operands[0],
                operands[1],
                accumulator,
                tt::InputPrecision::Ieee,
                0,
                accumulator.r#type()?,
                location,
            )?,
        )?;
        if rows >= 16 {
            return Ok(result);
        }

        let row = self.indices(block, output)?.0[0];
        let row = append(block, arith::trunci(row, self.r#type(DataType::I32, output)?, location)?)?;
        append(block, tt::gather(result, row, 0, false, self.r#type(DataType::F32, output)?, location)?)
    }
}

/// Accepts only a single product of the original operands with F32 accumulation. An algorithm that would
/// additionally round its operands, decompose them, or permit imprecise accumulation requires a different lowering.
pub(in crate::kernels) fn validate_dot(
    operation: &DotOperation,
    types: &[ArrayType],
    output: &ArrayType,
) -> Result<(), Error> {
    if operation.dimensions() != &DotDimensionNumbers::matmul() || types.iter().any(|r#type| r#type.rank() != 2) {
        return Err(unsupported(DOT_OPERATION_NAME, "only rank-2 matrix multiplications are supported"));
    }
    let element = types[0].data_type();
    if !matches!(element, DataType::F16 | DataType::BF16 | DataType::F32)
        || types[1].data_type() != element
        || output.data_type() != DataType::F32
        || operation.accumulation_type().is_some_and(|accumulation| accumulation != DataType::F32)
    {
        return Err(unsupported(
            DOT_OPERATION_NAME,
            "requires matching F16, BF16 or F32 operands and F32 accumulation and results",
        ));
    }
    let ieee = match operation.precision() {
        DotPrecision::Inputs { lhs, rhs } => [lhs, rhs]
            .into_iter()
            .all(|precision| matches!(precision, DotInputPrecision::Default | DotInputPrecision::Highest)),
        DotPrecision::Algorithm(algorithm) => algorithm == DotAlgorithm::new(element, element, DataType::F32),
        DotPrecision::Preset(preset) => matches!(
            (element, preset),
            (DataType::F16, DotAlgorithmPreset::F16_F16_F32)
                | (DataType::BF16, DotAlgorithmPreset::BF16_BF16_F32)
                | (DataType::F32, DotAlgorithmPreset::F32_F32_F32)
        ),
    };
    if !ieee {
        let precision = operation.precision();
        return Err(unsupported(
            DOT_OPERATION_NAME,
            &format!("precision `{precision}` requires conversions or accumulation other than an IEEE F32 dot"),
        ));
    }
    if operation.output_sharding().is_some() {
        return Err(unsupported(DOT_OPERATION_NAME, "output shardings are unsupported"));
    }
    Ok(())
}

/// Maps canonical integer predicates without changing signed ordering.
pub(super) fn integer_comparison(direction: ComparisonDirection, unsigned: bool) -> arith::IntegerComparisonPredicate {
    use arith::IntegerComparisonPredicate;
    match direction {
        ComparisonDirection::Equal => IntegerComparisonPredicate::Equal,
        ComparisonDirection::NotEqual => IntegerComparisonPredicate::NotEqual,
        ComparisonDirection::LessThan if unsigned => IntegerComparisonPredicate::UnsignedLessThan,
        ComparisonDirection::LessThan => IntegerComparisonPredicate::SignedLessThan,
        ComparisonDirection::LessThanOrEqual if unsigned => IntegerComparisonPredicate::UnsignedLessThanOrEqual,
        ComparisonDirection::LessThanOrEqual => IntegerComparisonPredicate::SignedLessThanOrEqual,
        ComparisonDirection::GreaterThan if unsigned => IntegerComparisonPredicate::UnsignedGreaterThan,
        ComparisonDirection::GreaterThan => IntegerComparisonPredicate::SignedGreaterThan,
        ComparisonDirection::GreaterThanOrEqual if unsigned => IntegerComparisonPredicate::UnsignedGreaterThanOrEqual,
        ComparisonDirection::GreaterThanOrEqual => IntegerComparisonPredicate::SignedGreaterThanOrEqual,
    }
}

/// Maps canonical floating predicates, retaining unordered inequality.
fn float_comparison(direction: ComparisonDirection) -> arith::FloatingPointComparisonPredicate {
    use arith::FloatingPointComparisonPredicate;
    match direction {
        ComparisonDirection::Equal => FloatingPointComparisonPredicate::Equal,
        ComparisonDirection::NotEqual => FloatingPointComparisonPredicate::NotEqual,
        ComparisonDirection::LessThan => FloatingPointComparisonPredicate::LessThan,
        ComparisonDirection::LessThanOrEqual => FloatingPointComparisonPredicate::LessThanOrEqual,
        ComparisonDirection::GreaterThan => FloatingPointComparisonPredicate::GreaterThan,
        ComparisonDirection::GreaterThanOrEqual => FloatingPointComparisonPredicate::GreaterThanOrEqual,
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{ArrayElement, Layout, StridedLayout, Typed, f16};
    use ryft_kernels::{KernelCompiler, KernelSchedule};
    use ryft_macros::kernel;
    use ryft_mlir::Context;

    use crate::kernels::{Compiler, Options, Target};

    use super::super::lower_for_target;
    use super::super::tests::{lower, lowered_module, rejection};
    use super::*;

    /// Reduces the last logical axis, including rows that require physical padding.
    #[kernel(crate = "ryft_kernels")]
    fn indices(
        #[input(data_type = F32, rank = 2)] input: &Array,
        #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        output.store(input.load().argmax(-1));
    }

    /// Computes a product without widening the operands before the dot or narrowing the accumulator.
    #[kernel(crate = "ryft_kernels")]
    fn product(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
    ) {
        output.store(left.load().dot::<f32>(right.load()));
    }

    /// Both the short-row and full-row paths must keep the product inputs in F16.
    #[kernel(crate = "ryft_kernels")]
    fn half_product(
        #[input(data_type = F16, rank = 2)] left: &Array,
        #[input(data_type = F16, rank = 2)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
    ) {
        output.store(left.load().dot::<f32>(right.load()));
    }

    /// Keeps the user-supplied fill distinct from the reduction identities in the physical padding.
    #[kernel(crate = "ryft_kernels", grid(i = 1))]
    fn half_reductions(
        #[input(data_type = F16, rank = 2, block = [2, 3], index = [i, 0], boundary = masked)] input: &Array,
        #[output(data_type = F16, shape = [])] sum: &mut Array,
        #[output(data_type = F16, shape = [2])] maximum: &mut Array,
        #[output(data_type = F32, shape = [2])] wide: &mut Array,
    ) {
        let tile = input.load_or(-1.0);
        sum.store(tile.sum([0, 1]));
        maximum.store(tile.reduce_max([1]));
        wide.store((tile as f32).sum([1]));
    }

    #[test]
    fn test_lower_argmax() {
        /// Uses the equivalent non-negative specialized axis.
        #[kernel(crate = "ryft_kernels")]
        fn specialized<const AXIS: usize>(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
        ) {
            output.store(input.load().argmax(AXIS));
        }

        let context = Context::new();
        let low = f32::NEG_INFINITY;
        let high = f32::INFINITY;
        let nan = f32::NAN;
        for (rows, columns, values, expected) in [
            (2, 3, vec![5.0, 5.0, 0.0, 3.0, 4.0, 6.0], vec![0i32, 2]),
            (2, 3, vec![high, -nan, nan, nan, high, -nan], vec![1, 0]),
            (3, 3, vec![-0.0, 0.0, -1.0, low, low, low, -3.0, high, high], vec![0, 0, 1]),
            (2, 1, vec![nan, low], vec![0, 0]),
            (0, 3, vec![], vec![]),
        ] {
            let input = Array::matrix(rows, columns, values).unwrap();
            let definition = indices::definition(&input.r#type()).unwrap();
            let expected = Array::vector(expected).unwrap();
            assert_eq!(definition.interpret(vec![input.clone()], 1), Ok(vec![expected.clone()]));
            let kernel = definition.verify().unwrap();
            let lowered = lower(&context, &kernel, &Options::default(), &KernelSchedule::default()).unwrap();
            assert_eq!(lowered.parameter_types, vec![input.r#type().into_owned(), expected.r#type().into_owned()]);
            let module = lowered.module.to_string();
            assert_eq!(module, lowered_module(&specialized::definition::<1>(&input.r#type()).unwrap()));
            assert!(module.contains("!tt.ptr<i32>"));
            assert!(module.contains("tt.reduce.return"));
            assert_eq!(module.matches("arith.cmpf une").count(), 2);
            assert!(module.contains("arith.cmpi slt"));
        }
        assert!(indices::definition(&ArrayType::new_static(DataType::F32, [2, 0])).is_err());
        assert!(specialized::definition::<2>(&ArrayType::new_static(DataType::F32, [2, 3])).is_err());
    }

    #[test]
    fn test_lower_argmax_first_axis() {
        /// The padding and coordinates must refer to the same axis even when reducing columns.
        #[kernel(crate = "ryft_kernels")]
        fn columns(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[output(data_type = I32, shape = [input.shape()[1]])] output: &mut Array,
        ) {
            output.store(input.load().argmax(0));
        }

        let matrix = Array::matrix(3, 2, vec![1.0f32, -0.0, f32::NAN, 0.0, -f32::NAN, -1.0]).unwrap();
        let definition = columns::definition(&matrix.r#type()).unwrap();
        assert_eq!(definition.interpret(vec![matrix], 1), Ok(vec![Array::vector(vec![1i32, 0]).unwrap()]));
        let module = lowered_module(&definition);
        assert!(module.contains("tensor<4x2xi32>"));
        assert!(module.contains("tensor<2xi32>"));
    }

    #[test]
    fn test_lower_bf16_dot() {
        let context = Context::new();
        for (rows, depth, columns) in [(4, 128, 16), (4, 128, 32), (4, 64, 128), (16, 16, 16)] {
            let left = ArrayType::new_static(DataType::BF16, [rows, depth]);
            let right = ArrayType::new_static(DataType::BF16, [depth, columns]);
            let output = ArrayType::new_static(DataType::F32, [rows, columns]);
            let definition = product::definition(&left, &right).unwrap();
            let kernel = definition.verify().unwrap();
            let lowered = lower(&context, &kernel, &Options::default(), &KernelSchedule::default()).unwrap();
            assert_eq!(lowered.parameter_types, vec![left, right, output]);
            let module = lowered.module.to_string();
            assert_eq!(module.matches("tt.dot").count(), 1);
            assert_eq!(module.matches("tt.gather").count(), usize::from(rows < 16));
            assert!(module.contains(&format!("tensor<16x{depth}xbf16>")));
            assert!(module.contains(&format!("tensor<16x{columns}xf32>")));
            assert!(!module.contains("arith.truncf"));
        }
        let left = ArrayType::new_static(DataType::BF16, [4, 8]);
        let right = ArrayType::new_static(DataType::BF16, [8, 16]);
        assert_eq!(
            rejection(&product::definition(&left, &right).unwrap()),
            ("dot", "BF16 products require physical depth and width of at least 16".to_owned()),
        );
    }

    #[test]
    fn test_lower_bf16_dot_precision() {
        let left = ArrayType::new_static(DataType::BF16, [4, 32]);
        let right = ArrayType::new_static(DataType::BF16, [32, 16]);
        let output = ArrayType::new_static(DataType::F32, [4, 16]);
        let operands = [left, right];
        let operation = DotOperation::matmul().with_accumulation_type(DataType::F32);
        let exact = operation.clone().with_precision(DotAlgorithmPreset::BF16_BF16_F32);
        validate_dot(&exact, &operands, &output).unwrap();
        for preset in [DotAlgorithmPreset::BF16_BF16_F32_X3, DotAlgorithmPreset::F32_F32_F32] {
            let operation = operation.clone().with_precision(preset);
            assert!(matches!(
                validate_dot(&operation, &operands, &output),
                Err(Error::Unsupported { operation: "dot", .. })
            ));
        }
    }

    #[test]
    fn test_lower_f16_dot() {
        let context = Context::new();
        for rows in [3, 16] {
            let left = ArrayType::new_static(DataType::F16, [rows, 17]);
            let right = ArrayType::new_static(DataType::F16, [17, 13]);
            let output = ArrayType::new_static(DataType::F32, [rows, 13]);
            let definition = half_product::definition(&left, &right).unwrap();
            let kernel = definition.verify().unwrap();
            let lowered = lower(&context, &kernel, &Options::default(), &KernelSchedule::default()).unwrap();
            assert_eq!(lowered.parameter_types, vec![left, right, output]);
            let module = lowered.module.to_string();
            let dot = module.lines().find(|line| line.contains("tt.dot")).unwrap();
            assert!(dot.contains("tensor<16x32xf16>"));
            assert!(dot.contains("tensor<32x16xf16>"));
            assert!(dot.contains("tensor<16x16xf32>"));
            assert_eq!(module.matches("tt.gather").count(), usize::from(rows < 16));
            assert!(!module.contains("arith.extf"));
            assert!(!module.contains("arith.truncf"));
        }
        let left = ArrayType::new_static(DataType::F16, [16, 16]);
        let narrow = ArrayType::new_static(DataType::F16, [16, 8]);
        assert_eq!(
            rejection(&half_product::definition(&left, &narrow).unwrap()),
            (DOT_OPERATION_NAME, "F16 products require physical depth and width of at least 16".to_owned()),
        );
        let transposed = left.clone().with_layout(Layout::Strided(StridedLayout::new(vec![2, 32])));
        assert_eq!(
            rejection(&half_product::definition(&left, &transposed).unwrap()),
            ("parameter", "requires unsharded dense row-major F16, BF16, F32, I32 or U32 device arrays".to_owned()),
        );
    }

    #[test]
    fn test_lower_f16_dot_precision() {
        let matrix = ArrayType::new_static(DataType::F16, [16, 16]);
        let output = ArrayType::new_static(DataType::F32, [16, 16]);
        let inputs = [matrix.clone(), matrix.clone()];
        let operation = DotOperation::matmul().with_accumulation_type(DataType::F32);
        for precision in [
            DotPrecision::from(DotAlgorithmPreset::F16_F16_F32),
            DotPrecision::from(DotAlgorithm::new(DataType::F16, DataType::F16, DataType::F32)),
        ] {
            validate_dot(&operation.clone().with_precision(precision), &inputs, &output).unwrap();
        }
        for preset in [DotAlgorithmPreset::F16_F16_F16, DotAlgorithmPreset::BF16_BF16_F32] {
            assert!(matches!(
                validate_dot(&operation.clone().with_precision(preset), &inputs, &output),
                Err(Error::Unsupported { operation: DOT_OPERATION_NAME, reason })
                    if reason == format!("precision `{preset}` requires conversions or accumulation other than an \
                                          IEEE F32 dot"),
            ));
        }
        for (operation, right, result) in [
            (operation.clone(), ArrayType::new_static(DataType::BF16, [16, 16]), &output),
            (operation.clone(), output.clone(), &output),
            (operation.with_accumulation_type(DataType::F16), matrix.clone(), &matrix),
        ] {
            assert!(matches!(
                validate_dot(&operation, &[matrix.clone(), right], result),
                Err(Error::Unsupported { operation: DOT_OPERATION_NAME, reason })
                    if reason == "requires matching F16, BF16 or F32 operands and F32 accumulation and results",
            ));
        }
    }

    #[test]
    fn test_lower_sm100_maximum() {
        /// A padded reduction across a full warp triggers Triton's floating-point reduction on SM100.
        #[kernel(crate = "ryft_kernels")]
        fn maxima<T: ArrayElement>(
            #[input(data_type = T, rank = 2)] input: &Array,
            #[output(data_type = T, shape = [input.shape()[0]])] output: &mut Array,
        ) {
            output.store(input.load().reduce_max([1]));
        }

        let context = Context::new();
        let target = Target::Cuda { major: 10, minor: 0 };
        let options = Options::default();
        let schedule = KernelSchedule::default();
        for definition in [
            maxima::definition::<f32>(&ArrayType::new_static(DataType::F32, [4, 127])).unwrap(),
            maxima::definition::<f16>(&ArrayType::new_static(DataType::F16, [4, 127])).unwrap(),
        ] {
            let kernel = definition.verify().unwrap();
            let lowered = lower_for_target(&context, &kernel, &target, &options, &schedule).unwrap();
            let module = lowered.module.to_string();
            assert_eq!(module.matches("arith.maximumf").count(), 0);
            assert_eq!(module.matches("arith.cmpf une").count(), 1);
            assert_eq!(module.matches("arith.cmpf ogt").count(), 1);
            assert_eq!(module.matches("arith.cmpf oeq").count(), 1);
            assert_eq!(module.matches("arith.bitcast").count(), 3);
            assert_eq!(lowered_module(&definition).matches("arith.maximumf").count(), 1);

            if std::env::var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() == Some("1") {
                Compiler::new().compile(&kernel, &target, &options, &schedule).unwrap();
            }
        }
    }

    #[test]
    fn test_lower_f16_reductions() {
        // The first row sums to 2049. Rounding that partial sum to F16 before combining rows would yield 2043.
        let input = Array::matrix(2, 2, [2048.0, 2.0, -2.0, -2.0].map(f16::from_f32).to_vec()).unwrap();
        let definition = half_reductions::definition(&input.r#type()).unwrap();
        let outputs = definition.interpret(vec![input], 1).unwrap();
        assert_eq!(outputs[0], Array::scalar(f16::from_f32(2044.0)).unwrap());
        assert_eq!(outputs[1], Array::vector(vec![f16::from_f32(2048.0), f16::NEG_ONE]).unwrap());
        assert_eq!(outputs[2], Array::vector(vec![2049.0f32, -5.0]).unwrap());
        let module = lowered_module(&definition);
        assert!(module.contains("!tt.ptr<f16>"));
        assert!(module.contains("i16 to f16"));
        assert_eq!(module.matches("arith.extf").count(), 3);
        assert_eq!(module.matches("arith.truncf").count(), 2);
        assert_eq!(module.matches("arith.addf").count(), 3);
        assert_eq!(module.matches("arith.maximumf").count(), 1);
        assert!(!module.lines().any(|line| line.contains("arith.addf") && line.contains("f16")));
    }

    #[test]
    fn test_lower_normalization() {
        /// Reshapes a padded row through its logical vector and divides by one scalar before narrowing.
        #[kernel(crate = "ryft_kernels")]
        fn normalize(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[input(data_type = F32, rank = 0)] denominator: &Array,
            #[output(data_type = BF16, shape = [input.shape()[1], 1])] output: &mut Array,
        ) {
            let numerator = input.load().reshape([input.shape()[1]]);
            output.store(((numerator / denominator.load().max(1.0)) as bf16).reshape([input.shape()[1], 1]));
        }

        /// Collapsing a padded inner dimension would move the second row into the first row's padding.
        #[kernel(crate = "ryft_kernels")]
        fn flatten(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[output(data_type = F32, shape = [6])] output: &mut Array,
        ) {
            output.store(input.load().reshape([6]));
        }

        for width in [2, 3, 24] {
            let row = ArrayType::new_static(DataType::F32, [1, width]);
            let definition = normalize::definition(&row, &ArrayType::scalar(DataType::F32)).unwrap();
            let module = lowered_module(&definition);
            assert_eq!(module.matches("arith.divf").count(), 1);
            assert_eq!(module.matches("arith.truncf").count(), 1);
            assert!(module.contains("!tt.ptr<bf16>"));
        }
        let matrix = ArrayType::new_static(DataType::F32, [2, 3]);
        assert_eq!(
            rejection(&flatten::definition(&matrix).unwrap()),
            ("reshape", "reshape would change the positions of padded lanes".to_owned()),
        );
    }

    #[test]
    fn test_lower_typed_arrays_native() {
        if std::env::var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() != Some("1") {
            return;
        }
        let compiler = Compiler::new();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        let target = Target::Cuda { major: 12, minor: 1 };
        for definition in [
            indices::definition(&ArrayType::new_static(DataType::F32, [2, 3])).unwrap(),
            product::definition(
                &ArrayType::new_static(DataType::BF16, [4, 128]),
                &ArrayType::new_static(DataType::BF16, [128, 16]),
            )
            .unwrap(),
            half_product::definition(
                &ArrayType::new_static(DataType::F16, [3, 17]),
                &ArrayType::new_static(DataType::F16, [17, 13]),
            )
            .unwrap(),
            half_reductions::definition(&ArrayType::new_static(DataType::F16, [2, 2])).unwrap(),
        ] {
            let kernel = definition.verify().unwrap();
            let compiled = compiler.compile(&kernel, &target, &options, &schedule).unwrap();
            assert_eq!(compiled.parameter_types().len(), definition.operation().parameters().len());
        }
    }
}
