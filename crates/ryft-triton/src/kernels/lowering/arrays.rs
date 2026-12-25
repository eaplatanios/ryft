//! Typed elementwise operations and reductions on logical arrays with power-of-two physical tiles.

use ryft_core::{
    ARG_MAX_OPERATION_NAME, Accuracy, Array, ArrayOperation, ArrayType, ComparisonDirection, DOT_OPERATION_NAME,
    DataType, DotAlgorithm, DotAlgorithmPreset, DotDimensionNumbers, DotInputPrecision, DotOperation, DotPrecision,
    Operation as CoreOperation, ProgramError, ReduceOperation, ReductionKind,
};
use ryft_mlir::dialects::triton::tt;
use ryft_mlir::dialects::{arith, math};
use ryft_mlir::{Block, DetachedBlock, Operation, Type, Value};

use crate::kernels::Error;

use super::{Lowering, Native, append, shape};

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
            _ => return Err(Error::Unsupported { operation: "array", reason: "unsupported constant type".into() }),
        };
        self.splat(block, scalar, data_type, shape)
    }

    /// Emits the coordinates of a tile of type `output` along `axis`. Coordinates in the physical padding exceed the
    /// logical extent, which is harmless because padding never reaches global memory.
    fn iota(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        operation: &ArrayOperation<Array>,
        axis: usize,
        output: &ArrayType,
    ) -> Result<Native<'c, 't>, Error> {
        let output_shape = shape(output)?;
        let coordinates = self.axis_indices(block, &output_shape, axis)?;
        match output.data_type() {
            DataType::I64 => Ok(coordinates),
            DataType::I32 | DataType::U32 => append(
                block,
                arith::trunci(coordinates, self.r#type(output.data_type(), &output_shape)?, self.location)?,
            ),
            DataType::F32 => {
                append(block, arith::sitofp(coordinates, self.r#type(DataType::F32, &output_shape)?, self.location)?)
            }
            _ => Err(Error::Unsupported {
                operation: operation.name(),
                reason: "iota requires an F32, I32, U32 or I64 element type".into(),
            }),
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
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: "broadcast axes must preserve source order".into(),
            });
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

    /// On SM10x and SM11x, Triton replaces a single `F32` maximum combiner with `redux.sync.max.NaN.f32`. LLVM requires
    /// a family or architecture-specific target for that instruction, which a kernel has after one of its products
    /// selected it. Before that, this explicit combiner keeps the shuffle reduction available on plain targets for
    /// both `F32` and widened `F16` inputs.
    fn maximum(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        left: Native<'c, 't>,
        right: Native<'c, 't>,
    ) -> Result<Native<'c, 't>, Error> {
        use arith::FloatingPointComparisonPredicate as FloatPredicate;

        let location = self.location;
        if !matches!(self.cuda_capability, Some((10 | 11, _))) || self.accelerated {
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

    /// Reduces pairs of values and logical indices. A NaN wins against every number, and equal candidates (including
    /// two NaNs or signed zeros) keep the lower index. Padded lanes take negative infinity with an index larger than
    /// any valid index, so even a row of negative infinities selects its first element.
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
            return Err(Error::Unsupported {
                operation: ARG_MAX_OPERATION_NAME,
                reason: "requires F32 inputs and I32 indices".into(),
            });
        }

        if input_shape.get(axis).is_none_or(|&extent| extent == 0 || extent > i32::MAX as usize) {
            return Err(Error::Unsupported {
                operation: ARG_MAX_OPERATION_NAME,
                reason: "requires a non-empty axis within signed 32-bit bounds".into(),
            });
        }

        // Only padding on the reduced axis can compete with valid candidates for an output index.
        let float = self.context.float32_type();
        let (coordinate, values) = if input_shape[axis].is_power_of_two() {
            (self.axis_indices(block, &input_shape, axis)?, input)
        } else {
            let (coordinates, valid) = self.indices(block, &input_shape)?;
            let low =
                append(block, arith::constant(self.context.float_attribute(float, f64::NEG_INFINITY), location)?)?;
            let low = self.splat(block, low, DataType::F32, &input_shape)?;
            (coordinates[axis], append(block, arith::select(valid, input, low, location)?)?)
        };

        let indices = append(block, arith::trunci(coordinate, self.r#type(DataType::I32, &input_shape)?, location)?)?;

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

        // Keep `F64` local to explicit widening, sum and narrowing. In particular, a new floating type must never reach
        // the integer comparison or Boolean constant fallbacks below.
        if (output.data_type() == DataType::F64 || types.iter().any(|input| input.data_type() == DataType::F64))
            && !matches!(operation, ArrayOperation::ConvertElementType(_) | ArrayOperation::Reduce(_))
        {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: "F64 tiles support only conversions and sum reductions".into(),
            });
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
                | ArrayOperation::Min(_)
                | ArrayOperation::Max(_)
                | ArrayOperation::Compare(_)
                | ArrayOperation::Select(_)
        ) {
            // Canonical inference broadcasts elementwise inputs and promotes their element types, but the native
            // operations require operands of one type and shape. Splat scalars and expand singleton dimensions before
            // arithmetic. The predicate of a select is Boolean by construction.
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
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "elementwise data inputs must have the same element type".into(),
                });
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
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "integer saturation has no portable Triton implementation".into(),
                });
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
            ArrayOperation::Min(_) if output.data_type() == DataType::I32 => {
                append(block, arith::minsi(values[0], values[1], location)?)?
            }
            ArrayOperation::Max(_) if output.data_type() == DataType::I32 => {
                append(block, arith::maxsi(values[0], values[1], location)?)?
            }
            ArrayOperation::Min(_) if output.data_type() == DataType::U32 => {
                append(block, arith::minui(values[0], values[1], location)?)?
            }
            ArrayOperation::Max(_) if output.data_type() == DataType::U32 => {
                append(block, arith::maxui(values[0], values[1], location)?)?
            }
            ArrayOperation::Rsqrt(rsqrt)
                if output.data_type() == DataType::F32 && rsqrt.accuracy() == Accuracy::Default =>
            {
                append(block, math::rsqrt(inputs[0], location)?)?
            }
            ArrayOperation::Exp(exp) if output.data_type() == DataType::F32 => {
                if exp.accuracy() != Accuracy::Default {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "only default exponential accuracy is supported".into(),
                    });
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
                    (DataType::I32, DataType::U32) | (DataType::U32, DataType::I32) => {
                        // Both use signless `i32` in TTIR. The consuming operation supplies the signedness.
                        inputs[0]
                    }
                    _ => {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "unsupported tile element conversion".into(),
                        });
                    }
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

                // A singleton has no physical padding. Inserting or removing one leaves every padded and valid lane at
                // the same linear position, even when another axis has a non-power-of-two extent.
                let unpadded = input_shape.iter().chain(&output_shape).all(|extent| extent.is_power_of_two());
                if !unpadded && input_shape.iter().filter(|&&n| n != 1).ne(output_shape.iter().filter(|&&n| n != 1)) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "reshape would change the positions of padded lanes".into(),
                    });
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
                let permutation = operation.permutation().normalize(output_shape.len()).map_err(ProgramError::from)?;

                // A scalar is represented by a native element. Only tensors can be operands of `tt.trans`.
                if permutation.iter().copied().eq(0..output_shape.len()) {
                    return Ok(inputs[0]);
                }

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
                self.reduce(block, operation, inputs[0], &types[0])?
            }
            ArrayOperation::Dot(operation) => {
                validate_dot(operation, types, output)?;
                self.dot(block, [inputs[0], inputs[1]], types, &output_shape)?
            }
            _ => {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "array operation or shape is outside the portable Triton subset".into(),
                });
            }
        })
    }

    /// Reduces the selected axes in descending order so that removing an axis preserves the remaining indices. `F16`
    /// sums accumulate in `F32` and round only once, after the last reduction. Widening also preserves the ordering of
    /// `F16` values for the maximum reduction.
    fn reduce(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        operation: &ReduceOperation,
        input: Native<'c, 't>,
        input_type: &ArrayType,
    ) -> Result<Native<'c, 't>, Error> {
        if operation.axes().is_empty() {
            return Ok(input);
        }

        let location = self.location;
        let mut current_shape = shape(input_type)?;
        let mut result = input;
        let mut accumulator = input_type.data_type();
        if accumulator == DataType::F16 {
            accumulator = DataType::F32;
            let wide = self.r#type(accumulator, &current_shape)?;
            result = append(block, arith::extf(input, wide, location)?)?;
        }

        // Padding may have become non-zero during a preceding operation (e.g., an exponential).
        let maximum = operation.kind() == ReductionKind::Max;
        let identity = if accumulator == DataType::F64 {
            self.context.float_attribute(self.context.float64_type(), 0.0)
        } else {
            let value = if maximum { f64::NEG_INFINITY } else { 0.0 };
            self.context.float_attribute(self.context.float32_type(), value)
        };

        let identity = append(block, arith::constant(identity, location)?)?;
        if current_shape.iter().any(|extent| !extent.is_power_of_two()) {
            let (_, mask) = self.indices(block, &current_shape)?;
            let padding = self.splat(block, identity, accumulator, &current_shape)?;
            result = append(block, arith::select(mask, result, padding, location)?)?;
        }

        let float = identity.r#type()?;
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

        // The eager sum starts from positive zero. Include it even when there are no padded lanes, so a sum of negative
        // zeros has the same sign for every tile width.
        if !maximum {
            let zero = self.splat(block, identity, accumulator, &current_shape)?;
            result = append(block, arith::addf(zero, result, location)?)?;
        }

        if accumulator != input_type.data_type() {
            let narrow = self.r#type(input_type.data_type(), &current_shape)?;
            result = append(block, arith::truncf(result, narrow, location)?)?;
        }

        Ok(result)
    }

    /// Computes a rank-2 matrix product with `F32` accumulation. For `F16` and `BF16`, repeat short tiles to reach 16
    /// rows, then select the original rows. Each row is independent, so repetition adds no terms to a sum.
    fn dot(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        mut operands: [Native<'c, 't>; 2],
        types: &[ArrayType],
        output: &[usize],
    ) -> Result<Native<'c, 't>, Error> {
        let location = self.location;
        let element = types[0].data_type();
        for (value, r#type) in operands.iter_mut().zip(types) {
            let shape = shape(r#type)?;
            if shape.iter().any(|extent| !extent.is_power_of_two()) {
                let (_, mask) = self.indices(block, &shape)?;
                let zero = self.zero_or_one(block, element, &shape, false)?;
                *value = append(block, arith::select(mask, *value, zero, location)?)?;
            }
        }

        let [rows, columns] = self.physical(output)?[..] else { unreachable!() };
        let mut height = rows;
        if element != DataType::F32 {
            let depth = self.physical(&shape(&types[0])?)?[1];
            if depth < 16 || columns < 16 {
                return Err(Error::Unsupported {
                    operation: DOT_OPERATION_NAME,
                    reason: format!("{element:?} products require physical depth and width of at least 16"),
                });
            }

            // Triton's supportMMA checks the padded shape. A 64-row multiple can use warp group matrix
            // instructions on SM90 or tensor memory on SM10x and SM11x. SM12x uses earlier instructions.
            self.accelerated |= matches!(self.cuda_capability, Some((9..=11, _))) && rows.is_multiple_of(64);

            if rows < 16 {
                height = 16;
                let input = self.r#type(element, &[1, rows, depth])?;
                let repeated = self.r#type(element, &[height / rows, rows, depth])?;
                let tile = self.r#type(element, &[height, depth])?;
                let grouped = append(block, tt::reshape(operands[0], false, false, input, location)?)?;
                let repeated = append(block, tt::broadcast(grouped, repeated, location)?)?;
                operands[0] = append(block, tt::reshape(repeated, false, false, tile, location)?)?;
            }
        }

        let accumulator = self.zero_or_one(block, DataType::F32, &[height, columns], false)?;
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

        if rows == height {
            return Ok(result);
        }

        let row = self.axis_indices(block, output, 0)?;
        let row = append(block, arith::trunci(row, self.r#type(DataType::I32, output)?, location)?)?;

        append(block, tt::gather(result, row, 0, false, self.r#type(DataType::F32, output)?, location)?)
    }
}

/// Accepts only a single product of the original inputs with `F32` accumulation. An algorithm that would additionally
/// round its inputs, decompose them, or permit imprecise accumulation requires a different lowering.
pub(in crate::kernels) fn validate_dot(
    operation: &DotOperation,
    types: &[ArrayType],
    output: &ArrayType,
) -> Result<(), Error> {
    if operation.dimensions() != &DotDimensionNumbers::matmul() || types.iter().any(|r#type| r#type.rank() != 2) {
        return Err(Error::Unsupported {
            operation: DOT_OPERATION_NAME,
            reason: "only rank-2 matrix multiplications are supported".into(),
        });
    }

    let element = types[0].data_type();
    if !matches!(element, DataType::F16 | DataType::BF16 | DataType::F32)
        || types[1].data_type() != element
        || output.data_type() != DataType::F32
        || operation.accumulation_type().is_some_and(|accumulation| accumulation != DataType::F32)
    {
        return Err(Error::Unsupported {
            operation: DOT_OPERATION_NAME,
            reason: "requires matching `F16`, `BF16` or `F32` inputs with `F32` accumulation and output".into(),
        });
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
        return Err(Error::Unsupported {
            operation: DOT_OPERATION_NAME,
            reason: format!("precision `{precision}` requires conversions or accumulation other than an IEEE F32 dot"),
        });
    }

    if operation.output_sharding().is_some() {
        return Err(Error::Unsupported {
            operation: DOT_OPERATION_NAME,
            reason: "output shardings are unsupported".into(),
        });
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
    #[cfg(feature = "cuda")]
    use std::env::var;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayElement, BroadcastLikeOperation, BroadcastOperation, CompareOperation, ConvertElementTypeOperation,
        ExpOperation, FillLikeOperation, IotaLikeOperation, IotaOperation, Layout, MaxOperation, MinOperation, Reduce,
        SelectOperation, StridedLayout, TransposeOperation, Typed, f16,
    };
    use ryft_kernels::KernelSchedule;
    use ryft_macros::kernel;
    use ryft_mlir::dialects::arith::{CmpiOperation, CmpiOperationRef, IntegerComparisonPredicate};
    use ryft_mlir::dialects::triton::tt::{END_ATTRIBUTE, START_ATTRIBUTE};
    use ryft_mlir::{Context, OpRef, OperationResultRef};

    #[cfg(feature = "cuda")]
    use ryft_kernels::KernelCompiler;

    use crate::kernels::lowering::lower_for_target;
    use crate::kernels::lowering::tests::{lower, lowered_module, lowering, rejection};
    use crate::kernels::{Options, Target};

    #[cfg(feature = "cuda")]
    use crate::kernels::{Artifact, Compiler};

    use super::*;

    /// Reduces the last logical axis, including rows that require physical padding.
    #[kernel(crate = "ryft_kernels")]
    fn indices(
        #[input(data_type = F32, rank = 2)] input: &Array,
        #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        output.store(input.load().argmax(-1));
    }

    /// Computes a product without widening the inputs before the dot or narrowing the accumulator.
    #[kernel(crate = "ryft_kernels")]
    fn product(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
    ) {
        output.store(left.load().dot::<f32>(right.load()));
    }

    /// Both the short-row and full-row paths must keep the product inputs in `F16`.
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

    /// Lowers an operation on typed block arguments and checks its inferred result type. Captures operation names,
    /// integer literals and range bounds for tests of constants and coordinates.
    fn lowered_array(
        operation: ArrayOperation<Array>,
        types: Vec<ArrayType>,
    ) -> Result<(Vec<String>, Vec<i64>), Error> {
        let context = Context::new();
        let mut lowering = lowering(&context);
        let arguments = types
            .iter()
            .map(|r#type| (lowering.r#type(r#type.data_type(), &shape(r#type).unwrap()).unwrap(), lowering.location))
            .collect::<Vec<_>>();
        let mut block = context.block(&arguments);
        let inputs = (0..types.len()).map(|index| block.argument(index).unwrap().as_ref()).collect::<Vec<_>>();
        let output = operation.infer_output_types(&types, &[]).unwrap().remove(0);
        let result = lowering.array(&mut block, &operation, &inputs, &types, &output)?;
        assert_eq!(result.r#type()?, lowering.r#type(output.data_type(), &shape(&output)?)?);

        let mut names = Vec::new();
        let mut literals = Vec::new();
        for native in block.operations()? {
            let native = native?;
            let name = native.name().as_str().unwrap().to_owned();
            if name == "arith.constant"
                && let Ok(attribute) = native.integer_attribute("value")
            {
                literals.push(attribute.signless_value());
            } else if name == "tt.make_range" {
                literals.push(native.integer_attribute(START_ATTRIBUTE)?.signless_value());
                literals.push(native.integer_attribute(END_ATTRIBUTE)?.signless_value());
            }
            names.push(name);
        }
        Ok((names, literals))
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
    fn test_lowering_array_boolean_comparison() {
        let context = Context::new();
        let mut lowering = lowering(&context);
        let mut block = context.block_with_no_arguments();
        let left = lowering.boolean(&mut block, false).unwrap();
        let right = lowering.boolean(&mut block, true).unwrap();
        let boolean = ArrayType::scalar(DataType::Boolean);

        lowering
            .array(
                &mut block,
                &ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan)),
                &[left, right],
                &[boolean.clone(), boolean.clone()],
                &boolean,
            )
            .unwrap();

        let operation = block.operations().unwrap().last().unwrap().unwrap();
        assert_eq!(operation.name().as_str().unwrap(), "arith.cmpi");
        let comparison = unsafe { operation.cast::<CmpiOperationRef>() }.unwrap();
        assert_eq!(comparison.predicate().unwrap(), IntegerComparisonPredicate::UnsignedLessThan);
    }

    #[test]
    fn test_lowering_array_scalar_broadcasting() {
        // Comparisons and selects broadcast rank-0 inputs, including the predicate, to the output shape.
        let tile = ArrayType::new_static(DataType::F32, [4]);
        let scalar = ArrayType::scalar(DataType::F32);
        let compare = ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::GreaterThan));
        assert_eq!(
            lowered_array(compare, vec![tile.clone(), scalar.clone()]).unwrap(),
            (vec!["tt.splat".to_owned(), "arith.cmpf".to_owned()], vec![]),
        );

        let select = ArrayOperation::Select(SelectOperation::new());
        assert_eq!(
            lowered_array(select, vec![ArrayType::scalar(DataType::Boolean), scalar, tile]).unwrap(),
            (vec!["tt.splat".to_owned(), "tt.splat".to_owned(), "arith.select".to_owned()], vec![]),
        );
    }

    #[test]
    fn test_lowering_array_integer_extrema() {
        for (data_type, converted, min, max) in [
            (DataType::I32, DataType::U32, "arith.minsi", "arith.maxsi"),
            (DataType::U32, DataType::I32, "arith.minui", "arith.maxui"),
        ] {
            let tile = ArrayType::new_static(data_type, [4]);
            for (operation, instruction) in
                [(ArrayOperation::Min(MinOperation::new()), min), (ArrayOperation::Max(MaxOperation::new()), max)]
            {
                let types = vec![tile.clone(), ArrayType::scalar(data_type)];
                assert_eq!(lowered_array(operation, types).unwrap().0, ["tt.splat", instruction]);
            }

            let cast = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(converted, false));
            assert!(lowered_array(cast, vec![tile]).unwrap().0.is_empty());
        }
    }

    #[test]
    fn test_lowering_array_mixed_element_types() {
        // Canonical inference promotes a Boolean input to `F32`, which the native comparison cannot express.
        assert!(matches!(
            lowered_array(
                ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan)),
                vec![ArrayType::new_static(DataType::F32, [4]), ArrayType::new_static(DataType::Boolean, [4])],
            ),
            Err(Error::Unsupported { operation: "compare", reason })
                if reason == "elementwise data inputs must have the same element type",
        ));
    }

    #[test]
    fn test_lowering_array_fill_like() {
        let fill = ArrayOperation::FillLike(FillLikeOperation::new(Array::scalar(2.5f32).unwrap()).unwrap());
        assert_eq!(
            lowered_array(fill, vec![ArrayType::new_static(DataType::F32, [2, 3])]).unwrap(),
            (
                vec!["arith.constant".to_owned(), "arith.bitcast".to_owned(), "tt.splat".to_owned()],
                vec![i64::from(2.5f32.to_bits() as i32)],
            ),
        );

        // Floating literals are emitted as integer bits, which preserves signs and NaN payloads exactly. Rank-0 outputs
        // keep the scalar itself.
        let nan = Array::scalar(f32::from_bits(0xffc0_0001)).unwrap();
        let fill = ArrayOperation::FillLike(FillLikeOperation::new(nan).unwrap());
        assert_eq!(
            lowered_array(fill, vec![ArrayType::scalar(DataType::F32)]).unwrap(),
            (vec!["arith.constant".to_owned(), "arith.bitcast".to_owned()], vec![i64::from(0xffc0_0001u32 as i32)]),
        );

        let fill = ArrayOperation::FillLike(FillLikeOperation::new(Array::scalar(-7i64).unwrap()).unwrap());
        assert_eq!(
            lowered_array(fill, vec![ArrayType::new_static(DataType::I64, [4])]).unwrap(),
            (vec!["arith.constant".to_owned(), "tt.splat".to_owned()], vec![-7]),
        );
    }

    #[test]
    fn test_lowering_array_iota() {
        // Only the selected axis needs a range, and the non-square shape makes its extent unambiguous.
        for data_type in [DataType::I64, DataType::F32] {
            let output = ArrayType::new_static(data_type, [2, 4]);
            let mut names = vec!["tt.make_range", "tt.reshape", "arith.extsi", "tt.broadcast"];
            if data_type == DataType::F32 {
                names.push("arith.sitofp");
            }
            let lowered = (names.into_iter().map(str::to_owned).collect::<Vec<_>>(), vec![0, 4]);

            assert_eq!(
                lowered_array(ArrayOperation::Iota(IotaOperation::new(output, 1).unwrap()), vec![]).unwrap(),
                lowered,
            );
            assert_eq!(
                lowered_array(
                    ArrayOperation::IotaLike(IotaLikeOperation::new(1, data_type).unwrap()),
                    vec![ArrayType::new_static(DataType::Boolean, [2, 4])],
                )
                .unwrap(),
                lowered,
            );
        }
    }

    #[test]
    fn test_lowering_array_iota_like_unsupported_data_type() {
        assert!(matches!(
            lowered_array(
                ArrayOperation::IotaLike(IotaLikeOperation::new(0, DataType::I16).unwrap()),
                vec![ArrayType::new_static(DataType::F32, [4])],
            ),
            Err(Error::Unsupported { operation: "array", reason })
                if reason == "unsupported tile element type",
        ));
    }

    #[test]
    fn test_lowering_array_exp_and_conversion_rejections() {
        let exponential = ArrayOperation::Exp(ExpOperation::new());
        assert!(matches!(
            lowered_array(exponential, vec![ArrayType::scalar(DataType::F64)]),
            Err(Error::Unsupported { operation: "exp", reason })
                if reason == "F64 tiles support only conversions and sum reductions"
        ));

        let accurate = ArrayOperation::Exp(ExpOperation::new().with_accuracy(Accuracy::Highest));
        assert!(matches!(
            lowered_array(accurate, vec![ArrayType::scalar(DataType::F32)]),
            Err(Error::Unsupported { operation: "exp", reason })
                if reason == "only default exponential accuracy is supported"
        ));

        let conversion = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::I64, false));
        assert!(matches!(
            lowered_array(conversion, vec![ArrayType::scalar(DataType::F32)]),
            Err(Error::Unsupported { reason, .. }) if reason == "unsupported tile element conversion"
        ));
    }

    #[test]
    fn test_lowering_array_broadcast_like() {
        // Replicating along a new leading axis and stretching a unit axis both reshape before broadcasting, and the
        // exemplar's element type does not matter.
        for (value, exemplar, output_axes) in [
            (ArrayType::new_static(DataType::F32, [4]), ArrayType::new_static(DataType::F32, [2, 4]), vec![1]),
            (ArrayType::new_static(DataType::I64, [1, 4]), ArrayType::new_static(DataType::F32, [2, 4]), vec![0, 1]),
        ] {
            let output = ArrayType::new_static(value.data_type(), [2, 4]);
            let lowered = (vec!["tt.reshape".to_owned(), "tt.broadcast".to_owned()], vec![]);

            assert_eq!(
                lowered_array(
                    ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(output_axes.clone())),
                    vec![value.clone(), exemplar],
                )
                .unwrap(),
                lowered,
            );
            assert_eq!(
                lowered_array(ArrayOperation::Broadcast(BroadcastOperation::new(output, output_axes)), vec![value])
                    .unwrap(),
                lowered,
            );
        }

        assert_eq!(
            lowered_array(
                ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(vec![])),
                vec![ArrayType::scalar(DataType::F32), ArrayType::new_static(DataType::F32, [2, 4])],
            )
            .unwrap(),
            (vec!["tt.splat".to_owned()], vec![]),
        );
    }

    #[test]
    fn test_lowering_array_broadcast_like_unordered_axes() {
        assert!(matches!(
            lowered_array(
                ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(vec![1, 0])),
                vec![ArrayType::new_static(DataType::F32, [4, 2]), ArrayType::new_static(DataType::F32, [2, 4])],
            ),
            Err(Error::Unsupported { operation: "broadcast_like", reason })
                if reason == "broadcast axes must preserve source order",
        ));
    }

    #[test]
    fn test_lowering_array_scalar_transpose() {
        let transpose = ArrayOperation::Transpose(TransposeOperation::default());
        assert_eq!(lowered_array(transpose, vec![ArrayType::scalar(DataType::F32)]).unwrap(), (vec![], vec![]));
    }

    #[test]
    fn test_lowering_reduce_sum_signed_zero() {
        let context = Context::new();
        let lowering = lowering(&context);
        let sum = ReduceOperation::new(vec![0], ReductionKind::Sum);
        for input in [
            Array::vector(vec![-0.0f32]).unwrap(),
            Array::vector(vec![-0.0f32; 2]).unwrap(),
            Array::vector(vec![-0.0f32; 3]).unwrap(),
            Array::vector(vec![f16::NEG_ZERO; 2]).unwrap(),
        ] {
            let expected = input.reduce_sum(&[0], None).unwrap();
            let input_type = input.r#type();
            let element = input_type.data_type();
            if element == DataType::F16 {
                assert_eq!(expected.elements::<f16>().unwrap()[0].to_bits(), 0);
            } else {
                assert_eq!(expected.elements::<f32>().unwrap()[0].to_bits(), 0);
            }

            // Trace the result back to the positive zero added to the reduced value, independently of padding.
            let tile = lowering.r#type(element, &shape(&input_type).unwrap()).unwrap();
            let mut block = context.block(&[(tile, lowering.location)]);
            let value = block.argument(0).unwrap().as_ref();
            let mut result = lowering.reduce(&mut block, &sum, value, &input_type).unwrap();
            if element == DataType::F16 {
                let narrow = result.cast::<OperationResultRef>().unwrap().operation().unwrap();
                assert_eq!(narrow.name().as_str().unwrap(), "arith.truncf");
                result = narrow.operand_value(0).unwrap();
            }

            let add = result.cast::<OperationResultRef>().unwrap().operation().unwrap();
            assert_eq!(add.name().as_str().unwrap(), "arith.addf");
            let identity = add.operand_value(0).unwrap().cast::<OperationResultRef>().unwrap();
            assert_eq!(identity.operation().unwrap().float_attribute("value").unwrap().value().to_bits(), 0);
            let reduction = add.operand_value(1).unwrap().cast::<OperationResultRef>().unwrap();
            assert_eq!(reduction.operation().unwrap().name().as_str().unwrap(), "tt.reduce");
        }

        let identity = ArrayOperation::Reduce(ReduceOperation::new(vec![], ReductionKind::Sum));
        assert_eq!(lowered_array(identity, vec![ArrayType::new_static(DataType::F32, [2])]).unwrap(), (vec![], vec![]));
    }

    #[test]
    fn test_lowering_array_dot() {
        let inputs = vec![ArrayType::new_static(DataType::F32, [2, 2]); 2];
        let default = lowered_array(ArrayOperation::Dot(DotOperation::matmul()), inputs.clone()).unwrap();
        assert_eq!(default.0, ["arith.constant", "tt.splat", "tt.dot"]);

        // Every precision that rounds the inputs or relaxes the `F32` accumulation is rejected.
        let f32 = DotAlgorithm::new(DataType::F32, DataType::F32, DataType::F32);
        for precision in [
            DotPrecision::from(DotInputPrecision::High),
            DotPrecision::from((DotInputPrecision::Highest, DotInputPrecision::High)),
            DotPrecision::from(DotAlgorithmPreset::BF16_BF16_F32),
            DotPrecision::from(DotAlgorithmPreset::TF32_TF32_F32),
            DotPrecision::from(DotAlgorithmPreset::BF16_BF16_F32_X3),
            DotPrecision::from(f32.with_imprecise_accumulation(true)),
            DotPrecision::from(f32.with_component_counts(2, 2).with_primitive_operation_count(3)),
        ] {
            assert!(matches!(
                lowered_array(ArrayOperation::Dot(DotOperation::matmul().with_precision(precision)), inputs.clone()),
                Err(Error::Unsupported { operation: "dot", reason }) if reason == format!(
                    "precision `{precision}` requires conversions or accumulation other than an IEEE F32 dot",
                ),
            ));
        }

        // `F32` is the default accumulation type for `F32` inputs. The compiler can represent `F16` and `I64` tiles,
        // but it cannot use either type as a dot accumulator.
        let explicit = ArrayOperation::Dot(DotOperation::matmul().with_accumulation_type(DataType::F32));
        assert_eq!(lowered_array(explicit, inputs.clone()).unwrap(), default);

        let narrow = ArrayOperation::Dot(DotOperation::matmul().with_accumulation_type(DataType::F16));
        assert!(matches!(
            lowered_array(narrow, inputs),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "requires matching `F16`, `BF16` or `F32` inputs with `F32` accumulation and output",
        ));
        assert!(matches!(
            lowered_array(
                ArrayOperation::Dot(DotOperation::matmul().with_accumulation_type(DataType::I64)),
                vec![ArrayType::new_static(DataType::I64, [2, 2]); 2],
            ),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "requires matching `F16`, `BF16` or `F32` inputs with `F32` accumulation and output",
        ));

        let batched = DotOperation::new(DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]));
        assert!(matches!(
            lowered_array(ArrayOperation::Dot(batched), vec![ArrayType::new_static(DataType::F32, [2, 2, 2]); 2]),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "only rank-2 matrix multiplications are supported",
        ));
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
    fn test_lower_accelerated_dot() {
        let context = Context::new();
        let options = Options::default();
        let schedule = KernelSchedule::default();

        // The first padded row count above 32 already gives Triton a physical height of 64.
        for (major, minor, rows, accelerated) in [
            (8, 0, 128, false),
            (9, 0, 128, true),
            (10, 0, 32, false),
            (10, 0, 33, true),
            (10, 0, 128, true),
            (10, 3, 128, true),
            (11, 0, 128, true),
            (12, 0, 128, false),
            (12, 1, 128, false),
        ] {
            let target = Target::Cuda { major, minor };
            let left = ArrayType::new_static(DataType::BF16, [rows, 128]);
            let right = ArrayType::new_static(DataType::BF16, [128, 128]);
            let definition = product::definition(&left, &right).unwrap();
            let kernel = definition.verify().unwrap();
            let lowered = lower_for_target(&context, &kernel, &target, &options, &schedule).unwrap();
            assert_eq!(lowered.accelerated, accelerated);

            #[cfg(feature = "cuda")]
            if accelerated
                && rows == 128
                && (major != 11 || cfg!(feature = "cuda-13"))
                && var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() == Some("1")
            {
                let compiled = Compiler::new().compile(&kernel, &target, &options, &schedule).unwrap();
                let instruction = if major == 9 { "wgmma.mma_async" } else { "tcgen05.mma" };
                assert!(matches!(compiled.artifact(), Artifact::Cuda(artifact)
                    if artifact.target_architecture() == format!("sm_{major}{minor}a")
                        && std::str::from_utf8(artifact.bytes()).unwrap().contains(instruction)));
            }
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

        // Exercise signed-zero ties in both orders, and a NaN in either input of the combiner.
        let input = Array::matrix(4, 2, vec![-0.0f32, 0.0, 0.0, -0.0, f32::NAN, 1.0, 1.0, f32::NAN]).unwrap();
        let definition = maxima::definition::<f32>(&input.r#type()).unwrap();
        let outputs = definition.interpret(vec![input], 1).unwrap();
        let values = outputs[0].elements::<f32>().unwrap();
        assert_eq!([values[0].to_bits(), values[1].to_bits()], [0, 0]);
        assert!(values[2].is_nan() && values[3].is_nan());

        let context = Context::new();
        let target = Target::Cuda { major: 10, minor: 0 };
        let options = Options::default();
        let schedule = KernelSchedule::default();
        for definition in [
            definition,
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

            #[cfg(feature = "cuda")]
            if var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() == Some("1") {
                Compiler::new().compile(&kernel, &target, &options, &schedule).unwrap();
            }
        }
    }

    #[test]
    fn test_lower_f16_reductions() {
        // The first row sums to 2049. Rounding that partial sum to `F16` before combining rows would yield 2043.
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
        assert_eq!(module.matches("arith.addf").count(), 5);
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
            output.store(((numerator / denominator.load().maximum(1.0)) as bf16).reshape([input.shape()[1], 1]));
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
            assert_eq!(module.matches("arith.maximumf").count(), 1);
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
    fn test_validate_dot_bf16_precision() {
        let left = ArrayType::new_static(DataType::BF16, [4, 32]);
        let right = ArrayType::new_static(DataType::BF16, [32, 16]);
        let output = ArrayType::new_static(DataType::F32, [4, 16]);
        let inputs = [left, right];
        let operation = DotOperation::matmul().with_accumulation_type(DataType::F32);
        let exact = operation.clone().with_precision(DotAlgorithmPreset::BF16_BF16_F32);
        validate_dot(&exact, &inputs, &output).unwrap();
        for preset in [DotAlgorithmPreset::BF16_BF16_F32_X3, DotAlgorithmPreset::F32_F32_F32] {
            let operation = operation.clone().with_precision(preset);
            assert!(matches!(
                validate_dot(&operation, &inputs, &output),
                Err(Error::Unsupported { operation: "dot", .. })
            ));
        }
    }

    #[test]
    fn test_validate_dot_f16_precision() {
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

        for (operation, right, output_type) in [
            (operation.clone(), ArrayType::new_static(DataType::BF16, [16, 16]), &output),
            (operation.clone(), output.clone(), &output),
            (operation.with_accumulation_type(DataType::F16), matrix.clone(), &matrix),
        ] {
            assert!(matches!(
                validate_dot(&operation, &[matrix.clone(), right], output_type),
                Err(Error::Unsupported { operation: DOT_OPERATION_NAME, reason })
                    if reason == "requires matching `F16`, `BF16` or `F32` inputs with `F32` accumulation and output",
            ));
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_lower_typed_arrays_native() {
        if var("RYFT_RUN_TRITON_COMPILER_TESTS").ok().as_deref() != Some("1") {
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
