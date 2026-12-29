//! Typed elementwise operations, reductions, slices and concatenation on logical arrays with power-of-two physical
//! tiles.
//!
//! The host interpreter in `ryft-core` defines the result of each operation. Where a native operation leaves a case
//! undefined, such as a zero divisor, the lowering selects the canonical result. Elementwise functions use `arith` and
//! `math` operations when Triton turns them into instructions. Others call LLVM intrinsics that both targets support.
//! The native compiler links no device math library, so functions that need one are rejected before compilation.

use ryft_core::{
    ARG_MAX_OPERATION_NAME, Accuracy, Array, ArrayOperation, ArrayType, ComparisonDirection, DOT_OPERATION_NAME,
    DataType, DotAlgorithm, DotAlgorithmPreset, DotDimensionNumbers, DotInputPrecision, DotOperation, DotPrecision,
    Operation as CoreOperation, ProgramError, ReduceOperation, ReductionKind, RoundingMethod, ShiftKind,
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

    /// Emits an integer or Boolean literal and broadcasts it to the requested logical tile.
    fn integer_tile(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: i64,
        data_type: DataType,
        shape: &[usize],
    ) -> Result<Native<'c, 't>, Error> {
        let element = match data_type {
            DataType::Boolean => self.context.signless_integer_type(1),
            DataType::I64 => self.context.signless_integer_type(64),
            _ => self.context.signless_integer_type(32),
        };
        let value = append(block, arith::constant(self.context.integer_attribute(element, value), self.location)?)?;
        self.splat(block, value, data_type, shape)
    }

    /// Emits an `F32` literal and broadcasts it to the requested logical tile.
    fn float_tile(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: f64,
        shape: &[usize],
    ) -> Result<Native<'c, 't>, Error> {
        let attribute = self.context.float_attribute(self.context.float32_type(), value);
        let value = append(block, arith::constant(attribute, self.location)?)?;
        self.splat(block, value, DataType::F32, shape)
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
    /// two NaNs or signed zeros) keep the lower index. Padded elements take negative infinity with an index larger
    /// than any valid index, so even a row of negative infinities selects its first element.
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

    /// Compares inputs of type `data_type`, ordering integers by their signedness. A NaN compares unequal to every
    /// number, and every other comparison with a NaN is false.
    fn compare(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        direction: ComparisonDirection,
        left: Native<'c, 't>,
        right: Native<'c, 't>,
        data_type: DataType,
    ) -> Result<Native<'c, 't>, Error> {
        if matches!(data_type, DataType::F16 | DataType::BF16 | DataType::F32) {
            append(block, arith::cmpf(left, right, float_comparison(direction), self.location)?)
        } else {
            let unsigned = matches!(data_type, DataType::Boolean | DataType::U32);
            append(block, arith::cmpi(left, right, integer_comparison(direction, unsigned), self.location)?)
        }
    }

    /// Computes an elementwise minimum or maximum. The `F32` forms propagate NaNs and order negative zero below
    /// positive zero.
    fn extremum(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        maximum: bool,
        left: Native<'c, 't>,
        right: Native<'c, 't>,
        data_type: DataType,
    ) -> Result<Native<'c, 't>, Error> {
        let location = self.location;
        match (data_type, maximum) {
            (DataType::F32, false) => append(block, arith::minimumf(left, right, location)?),
            (DataType::F32, true) => append(block, arith::maximumf(left, right, location)?),
            (DataType::U32, false) => append(block, arith::minui(left, right, location)?),
            (DataType::U32, true) => append(block, arith::maxui(left, right, location)?),
            (_, false) => append(block, arith::minsi(left, right, location)?),
            (_, true) => append(block, arith::maxsi(left, right, location)?),
        }
    }

    /// Computes the elementwise sign. Zeros keep their sign bit and NaNs pass through.
    fn sign(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: Native<'c, 't>,
        data_type: DataType,
        shape: &[usize],
    ) -> Result<Native<'c, 't>, Error> {
        let location = self.location;
        let zero = self.zero_or_one(block, data_type, shape, false)?;
        let one = self.zero_or_one(block, data_type, shape, true)?;
        let positive = self.compare(block, ComparisonDirection::GreaterThan, value, zero, data_type)?;
        let result = append(block, arith::select(positive, one, value, location)?)?;

        let minus_one = match data_type {
            DataType::U32 => return Ok(result),
            DataType::F32 => self.float_tile(block, -1.0, shape)?,
            _ => self.integer_tile(block, -1, data_type, shape)?,
        };

        let negative = self.compare(block, ComparisonDirection::LessThan, value, zero, data_type)?;
        append(block, arith::select(negative, minus_one, result, location)?)
    }

    /// Subtracts integers and saturates at the bounds of `data_type`.
    fn saturating_sub(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        left: Native<'c, 't>,
        right: Native<'c, 't>,
        data_type: DataType,
        shape: &[usize],
    ) -> Result<Native<'c, 't>, Error> {
        let location = self.location;
        if data_type == DataType::U32 {
            let bounded = append(block, arith::maxui(left, right, location)?)?;
            return append(block, arith::subi(bounded, right, location)?);
        }

        // Signed subtraction overflows only if the inputs have different signs and the wrapped difference does not
        // have the sign of the left input.
        let difference = append(block, arith::subi(left, right, location)?)?;
        let opposite_signs = append(block, arith::xori(left, right, location)?)?;
        let sign_changed = append(block, arith::xori(left, difference, location)?)?;
        let overflow = append(block, arith::andi(opposite_signs, sign_changed, location)?)?;
        let zero = self.zero_or_one(block, data_type, shape, false)?;
        let overflow = self.compare(block, ComparisonDirection::LessThan, overflow, zero, data_type)?;

        let minimum = i64::MIN >> (64 - data_type.bit_width());
        let negative = self.compare(block, ComparisonDirection::LessThan, left, zero, data_type)?;
        let maximum = self.integer_tile(block, !minimum, data_type, shape)?;
        let minimum = self.integer_tile(block, minimum, data_type, shape)?;
        let saturated = append(block, arith::select(negative, minimum, maximum, location)?)?;

        append(block, arith::select(overflow, saturated, difference, location)?)
    }

    /// Computes a truncating integer quotient or remainder. The native operations are undefined for a zero divisor and
    /// for the quotient of the signed minimum and -1. Dividing by one instead yields the canonical results of the
    /// latter, and a zero divisor selects a quotient with all bits set or the dividend as the remainder.
    fn integer_div_or_rem(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        remainder: bool,
        left: Native<'c, 't>,
        right: Native<'c, 't>,
        data_type: DataType,
        shape: &[usize],
    ) -> Result<Native<'c, 't>, Error> {
        let location = self.location;
        let unsigned = data_type == DataType::U32;
        let zero = self.zero_or_one(block, data_type, shape, false)?;
        let one = self.zero_or_one(block, data_type, shape, true)?;
        let minus_one = self.integer_tile(block, -1, data_type, shape)?;

        let zero_divisor = self.compare(block, ComparisonDirection::Equal, right, zero, data_type)?;
        let undefined = if unsigned {
            zero_divisor
        } else {
            let minimum = self.integer_tile(block, i64::MIN >> (64 - data_type.bit_width()), data_type, shape)?;
            let left_minimum = self.compare(block, ComparisonDirection::Equal, left, minimum, data_type)?;
            let right_minus_one = self.compare(block, ComparisonDirection::Equal, right, minus_one, data_type)?;
            let overflow = append(block, arith::andi(left_minimum, right_minus_one, location)?)?;
            append(block, arith::ori(zero_divisor, overflow, location)?)?
        };

        let divisor = append(block, arith::select(undefined, one, right, location)?)?;
        let result = match (remainder, unsigned) {
            (false, false) => append(block, arith::divsi(left, divisor, location)?)?,
            (false, true) => append(block, arith::divui(left, divisor, location)?)?,
            (true, false) => append(block, arith::remsi(left, divisor, location)?)?,
            (true, true) => append(block, arith::remui(left, divisor, location)?)?,
        };

        append(block, arith::select(zero_divisor, if remainder { left } else { minus_one }, result, location)?)
    }

    /// Computes `exp(value) - 1` on ROCm. For results near zero, multiplying the rounded difference by
    /// `value / log(exp(value))` cancels the rounding error of the exponential.
    fn exp_m1(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: Native<'c, 't>,
        shape: &[usize],
    ) -> Result<Native<'c, 't>, Error> {
        let location = self.location;
        let one = self.zero_or_one(block, DataType::F32, shape, true)?;
        let half = self.float_tile(block, 0.5, shape)?;
        let two = self.float_tile(block, 2.0, shape)?;

        let exponential = append(block, math::exp(value, location)?)?;
        let difference = append(block, arith::subf(exponential, one, location)?)?;
        let logarithm = append(block, math::log(exponential, location)?)?;
        let correction = append(block, arith::divf(value, logarithm, location)?)?;
        let corrected = append(block, arith::mulf(difference, correction, location)?)?;

        let above = self.compare(block, ComparisonDirection::GreaterThan, exponential, half, DataType::F32)?;
        let below = self.compare(block, ComparisonDirection::LessThan, exponential, two, DataType::F32)?;
        let near_zero = append(block, arith::andi(above, below, location)?)?;
        let result = append(block, arith::select(near_zero, corrected, difference, location)?)?;

        // The logarithm of one is zero. Returning the input also preserves signed zeros.
        let unit = self.compare(block, ComparisonDirection::Equal, exponential, one, DataType::F32)?;
        append(block, arith::select(unit, value, result, location)?)
    }

    /// Computes `log(1 + value)` on ROCm. Multiplying the logarithm by `value / ((1 + value) - 1)` cancels the rounding
    /// error of the sum.
    fn ln_1p(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: Native<'c, 't>,
        shape: &[usize],
    ) -> Result<Native<'c, 't>, Error> {
        let location = self.location;
        let one = self.zero_or_one(block, DataType::F32, shape, true)?;
        let infinity = self.float_tile(block, f64::INFINITY, shape)?;

        let sum = append(block, arith::addf(one, value, location)?)?;
        let logarithm = append(block, math::log(sum, location)?)?;
        let difference = append(block, arith::subf(sum, one, location)?)?;
        let correction = append(block, arith::divf(value, difference, location)?)?;
        let corrected = append(block, arith::mulf(logarithm, correction, location)?)?;

        // The correction is undefined for an infinite sum and for a sum of one. In the latter case, returning the input
        // also preserves signed zeros.
        let infinite = self.compare(block, ComparisonDirection::Equal, sum, infinity, DataType::F32)?;
        let result = append(block, arith::select(infinite, logarithm, corrected, location)?)?;
        let unit = self.compare(block, ComparisonDirection::Equal, sum, one, DataType::F32)?;
        append(block, arith::select(unit, value, result, location)?)
    }

    /// Computes `log(exp(left) + exp(right))` on ROCm from the larger input and the distance between the inputs.
    fn log_add_exp(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        left: Native<'c, 't>,
        right: Native<'c, 't>,
        shape: &[usize],
    ) -> Result<Native<'c, 't>, Error> {
        let location = self.location;
        let difference = append(block, arith::subf(left, right, location)?)?;
        let distance = append(block, math::absf(difference, location)?)?;
        let negated = append(block, arith::negf(distance, location)?)?;
        let ratio = append(block, math::exp(negated, location)?)?;
        let correction = self.ln_1p(block, ratio, shape)?;
        let larger = self.extremum(block, true, left, right, DataType::F32)?;
        let result = append(block, arith::addf(larger, correction, location)?)?;

        // The difference is NaN for a NaN input and for equal infinities. The sum of the inputs is correct for both.
        let sum = append(block, arith::addf(left, right, location)?)?;
        let undefined = self.compare(block, ComparisonDirection::NotEqual, difference, difference, DataType::F32)?;
        append(block, arith::select(undefined, sum, result, location)?)
    }

    /// Computes `1 / (1 + exp(-value))` from the exponential of a non-positive number, which cannot overflow.
    fn logistic(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        value: Native<'c, 't>,
        shape: &[usize],
    ) -> Result<Native<'c, 't>, Error> {
        let location = self.location;
        let zero = self.zero_or_one(block, DataType::F32, shape, false)?;
        let one = self.zero_or_one(block, DataType::F32, shape, true)?;

        let magnitude = append(block, math::absf(value, location)?)?;
        let negated = append(block, arith::negf(magnitude, location)?)?;
        let exponential = append(block, math::exp(negated, location)?)?;
        let non_negative = self.compare(block, ComparisonDirection::GreaterThanOrEqual, value, zero, DataType::F32)?;
        let numerator = append(block, arith::select(non_negative, one, exponential, location)?)?;
        let denominator = append(block, arith::addf(one, exponential, location)?)?;

        append(block, arith::divf(numerator, denominator, location)?)
    }

    /// Applies the scalar LLVM intrinsic `name` to each element. Triton lowers the corresponding `math` operations to
    /// calls into a device math library, which the native compiler rejects. Both targets select instructions for the
    /// intrinsics that this module uses.
    fn intrinsic(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        name: &str,
        inputs: &[Native<'c, 't>],
        output: &ArrayType,
    ) -> Result<Native<'c, 't>, Error> {
        let output_type = self.r#type(output.data_type(), &shape(output)?)?;
        append(block, tt::extern_elementwise(inputs, "", "", name, true, output_type, self.location)?)
    }

    /// Shifts integers by an unsigned number of bits. The native shifts are undefined for an amount of at least the bit
    /// width. Such an amount yields zero or, for an arithmetic right shift, copies of the most significant bit.
    fn shift(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        kind: ShiftKind,
        value: Native<'c, 't>,
        amount: Native<'c, 't>,
        data_type: DataType,
        shape: &[usize],
    ) -> Result<Native<'c, 't>, Error> {
        let location = self.location;
        let width = data_type.bit_width() as i64;
        let shifted = match kind {
            ShiftKind::Left => append(block, arith::shli(value, amount, location)?)?,
            ShiftKind::RightLogical => append(block, arith::shrui(value, amount, location)?)?,
            ShiftKind::RightArithmetic => {
                let last = self.integer_tile(block, width - 1, data_type, shape)?;
                let amount = append(block, arith::minui(amount, last, location)?)?;
                return append(block, arith::shrsi(value, amount, location)?);
            }
        };

        let width = self.integer_tile(block, width, data_type, shape)?;
        let zero = self.zero_or_one(block, data_type, shape, false)?;
        let in_range = integer_comparison(ComparisonDirection::LessThan, true);
        let in_range = append(block, arith::cmpi(amount, width, in_range, location)?)?;
        append(block, arith::select(in_range, shifted, zero, location)?)
    }

    /// Selects `extent` elements along `axis` of a tile with the logical shape `input_shape`, at the positions
    /// `start + stride * index`. Positions outside the input select its first or last element.
    #[allow(clippy::too_many_arguments)]
    fn gather(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        input: Native<'c, 't>,
        data_type: DataType,
        input_shape: &[usize],
        axis: usize,
        extent: usize,
        start: i64,
        stride: i64,
    ) -> Result<Native<'c, 't>, Error> {
        let mut output_shape = input_shape.to_vec();
        output_shape[axis] = extent;

        // Tiles with equal physical shapes differ only in their padding.
        let physical_shape = self.physical(&output_shape)?;
        if start == 0 && stride == 1 && physical_shape == self.physical(input_shape)? {
            return Ok(input);
        }

        let location = self.location;
        let mut position = self.axis_indices(block, &output_shape, axis)?;
        if stride != 1 {
            let stride = self.integer_tile(block, stride, DataType::I64, &output_shape)?;
            position = append(block, arith::muli(position, stride, location)?)?;
        }

        if start != 0 {
            let start = self.integer_tile(block, start, DataType::I64, &output_shape)?;
            position = append(block, arith::addi(position, start, location)?)?;
        }

        if start < 0 {
            let first = self.zero_or_one(block, DataType::I64, &output_shape, false)?;
            position = append(block, arith::maxsi(position, first, location)?)?;
        }

        // Even when every logical position is valid, the padding of the output can refer to a position after the input.
        let last = input_shape[axis].saturating_sub(1) as i64;
        let last = self.integer_tile(block, last, DataType::I64, &output_shape)?;
        position = append(block, arith::minsi(position, last, location)?)?;

        let position = append(block, arith::trunci(position, self.r#type(DataType::I32, &output_shape)?, location)?)?;
        append(
            block,
            tt::gather(input, position, axis as i64, false, self.r#type(data_type, &output_shape)?, location)?,
        )
    }

    /// Joins tiles along `axis`. Every input is gathered to the output shape because padding can separate the last
    /// element of one input from the first element of the next.
    fn concatenate(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        inputs: &[Native<'c, 't>],
        types: &[ArrayType],
        axis: usize,
        output: &ArrayType,
    ) -> Result<Native<'c, 't>, Error> {
        let output_shape = shape(output)?;
        let mut result = None;
        let mut offset = 0;
        for (input, r#type) in inputs.iter().zip(types) {
            let input_shape = shape(r#type)?;
            if input_shape[axis] == 0 {
                continue;
            }

            let part = self.gather(
                block,
                *input,
                output.data_type(),
                &input_shape,
                axis,
                output_shape[axis],
                -(offset as i64),
                1,
            )?;
            result = Some(match result {
                Some(previous) => {
                    let coordinates = self.axis_indices(block, &output_shape, axis)?;
                    let offset = self.integer_tile(block, offset as i64, DataType::I64, &output_shape)?;
                    let earlier =
                        self.compare(block, ComparisonDirection::LessThan, coordinates, offset, DataType::I64)?;
                    append(block, arith::select(earlier, previous, part, self.location)?)?
                }
                None => part,
            });
            offset += input_shape[axis];
        }

        // If every input is empty along the axis, then so is the output.
        Ok(result.unwrap_or(inputs[0]))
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
        // Differentiation has already handled the barrier. Forward the tile even for an intermediate `F64` sum.
        if matches!(operation, ArrayOperation::StopGradient(_)) {
            return Ok(inputs[0]);
        }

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

        // The native compiler resolves no external device functions. ROCm computes logarithms without a library.
        if matches!(
            operation,
            ArrayOperation::Pow(_)
                | ArrayOperation::Sin(_)
                | ArrayOperation::Cos(_)
                | ArrayOperation::Tan(_)
                | ArrayOperation::Tanh(_)
                | ArrayOperation::Atan2(_)
                | ArrayOperation::Erf(_)
        ) || self.cuda_capability.is_some()
            && matches!(
                operation,
                ArrayOperation::ExpM1(_)
                    | ArrayOperation::Log(_)
                    | ArrayOperation::Ln1p(_)
                    | ArrayOperation::LogAddExp(_)
            )
        {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: "requires a device math library, which the native compiler does not link".into(),
            });
        }

        let data_type = output.data_type();
        let is_float = data_type == DataType::F32;
        let is_integer = matches!(data_type, DataType::I32 | DataType::I64 | DataType::U32);
        let is_bitwise = is_integer || data_type == DataType::Boolean;
        let output_type = self.r#type(data_type, &output_shape)?;
        let location = self.location;

        let mut values = inputs.to_vec();
        if matches!(
            operation,
            ArrayOperation::Min(_)
                | ArrayOperation::Max(_)
                | ArrayOperation::Clamp(_)
                | ArrayOperation::Add(_)
                | ArrayOperation::Sub(_)
                | ArrayOperation::SaturatingSub(_)
                | ArrayOperation::Mul(_)
                | ArrayOperation::Div(_)
                | ArrayOperation::Rem(_)
                | ArrayOperation::LogAddExp(_)
                | ArrayOperation::And(_)
                | ArrayOperation::Or(_)
                | ArrayOperation::Xor(_)
                | ArrayOperation::Shift(_)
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
            ArrayOperation::Min(_) | ArrayOperation::Max(_) if is_float || is_integer => {
                let maximum = matches!(operation, ArrayOperation::Max(_));
                self.extremum(block, maximum, values[0], values[1], data_type)?
            }
            ArrayOperation::Clamp(_) if is_float || is_integer => {
                let raised = self.extremum(block, true, values[1], values[0], data_type)?;
                self.extremum(block, false, raised, values[2], data_type)?
            }
            ArrayOperation::Sign(_) if is_float || is_integer => {
                self.sign(block, inputs[0], data_type, &output_shape)?
            }
            ArrayOperation::Neg(_) if is_float => append(block, arith::negf(inputs[0], location)?)?,
            ArrayOperation::Neg(_) if is_integer => {
                let zero = self.zero_or_one(block, data_type, &output_shape, false)?;
                append(block, arith::subi(zero, inputs[0], location)?)?
            }
            ArrayOperation::Abs(_) if is_float => append(block, math::absf(inputs[0], location)?)?,
            ArrayOperation::Abs(_) if is_integer => append(block, math::absi(inputs[0], location)?)?,
            ArrayOperation::Add(_) if is_float => append(block, arith::addf(values[0], values[1], location)?)?,
            ArrayOperation::Add(_) if is_integer => append(block, arith::addi(values[0], values[1], location)?)?,
            ArrayOperation::Sub(_) if is_float => append(block, arith::subf(values[0], values[1], location)?)?,
            ArrayOperation::Sub(_) if is_integer => append(block, arith::subi(values[0], values[1], location)?)?,
            ArrayOperation::SaturatingSub(_) if is_integer => {
                self.saturating_sub(block, values[0], values[1], data_type, &output_shape)?
            }
            ArrayOperation::Mul(_) if is_float => append(block, arith::mulf(values[0], values[1], location)?)?,
            ArrayOperation::Mul(_) if is_integer => append(block, arith::muli(values[0], values[1], location)?)?,
            ArrayOperation::Div(_) if is_float => append(block, arith::divf(values[0], values[1], location)?)?,
            ArrayOperation::Rem(_) if is_float => append(block, arith::remf(values[0], values[1], location)?)?,
            ArrayOperation::Div(_) | ArrayOperation::Rem(_) if is_integer => {
                let remainder = matches!(operation, ArrayOperation::Rem(_));
                self.integer_div_or_rem(block, remainder, values[0], values[1], data_type, &output_shape)?
            }
            ArrayOperation::Sqrt(sqrt) if is_float => {
                // This form rounds correctly, unlike `math.sqrt`, which Triton approximates on CUDA.
                if matches!(sqrt.accuracy(), Accuracy::Tolerance(_)) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "Triton has no qualified error tolerance".into(),
                    });
                }
                append(block, tt::precise_sqrt(inputs[0], output_type, location)?)?
            }
            ArrayOperation::Rsqrt(rsqrt) if is_float && rsqrt.accuracy() == Accuracy::Default => {
                append(block, math::rsqrt(inputs[0], location)?)?
            }
            ArrayOperation::Exp(exp) if is_float => {
                validate_default_accuracy(operation.name(), exp.accuracy())?;
                append(block, math::exp(inputs[0], location)?)?
            }
            ArrayOperation::ExpM1(exp_m1) if is_float => {
                validate_default_accuracy(operation.name(), exp_m1.accuracy())?;
                self.exp_m1(block, inputs[0], &output_shape)?
            }
            ArrayOperation::Log(log) if is_float => {
                validate_default_accuracy(operation.name(), log.accuracy())?;
                append(block, math::log(inputs[0], location)?)?
            }
            ArrayOperation::Ln1p(ln_1p) if is_float => {
                validate_default_accuracy(operation.name(), ln_1p.accuracy())?;
                self.ln_1p(block, inputs[0], &output_shape)?
            }
            ArrayOperation::LogAddExp(_) if is_float => self.log_add_exp(block, values[0], values[1], &output_shape)?,
            ArrayOperation::Logistic(logistic) if is_float => {
                validate_default_accuracy(operation.name(), logistic.accuracy())?;
                self.logistic(block, inputs[0], &output_shape)?
            }
            ArrayOperation::Floor(_) if is_float => self.intrinsic(block, "llvm.floor.f32", &[inputs[0]], output)?,
            ArrayOperation::Ceil(_) if is_float => self.intrinsic(block, "llvm.ceil.f32", &[inputs[0]], output)?,
            ArrayOperation::Round(round) if is_float => {
                let name = match round.rounding_method() {
                    RoundingMethod::ToNearestEven => "llvm.roundeven.f32",
                    RoundingMethod::AwayFromZero => "llvm.round.f32",
                };
                self.intrinsic(block, name, &[inputs[0]], output)?
            }
            ArrayOperation::Not(_) if is_bitwise => {
                let ones = self.integer_tile(block, -1, data_type, &output_shape)?;
                append(block, arith::xori(inputs[0], ones, location)?)?
            }
            ArrayOperation::And(_) if is_bitwise => append(block, arith::andi(values[0], values[1], location)?)?,
            ArrayOperation::Or(_) if is_bitwise => append(block, arith::ori(values[0], values[1], location)?)?,
            ArrayOperation::Xor(_) if is_bitwise => append(block, arith::xori(values[0], values[1], location)?)?,
            ArrayOperation::Shift(shift) if is_integer => {
                self.shift(block, shift.kind(), values[0], values[1], data_type, &output_shape)?
            }
            ArrayOperation::CountLeadingZeros(_) if is_integer => {
                // The second input requests the bit width as the result for zero instead of an undefined value.
                let zero_is_undefined = self.zero_or_one(block, DataType::Boolean, &output_shape, false)?;
                let name = if data_type == DataType::I64 { "llvm.ctlz.i64" } else { "llvm.ctlz.i32" };
                self.intrinsic(block, name, &[inputs[0], zero_is_undefined], output)?
            }
            ArrayOperation::ArgMax(reduction) => self.argmax(block, inputs[0], &types[0], reduction.axis(), output)?,
            ArrayOperation::ConvertElementType(conversion) if !conversion.bitcast() => {
                match (types[0].data_type(), output.data_type()) {
                    (DataType::F16 | DataType::BF16, DataType::F32) | (DataType::F32, DataType::F64) => {
                        append(block, arith::extf(inputs[0], output_type, location)?)?
                    }
                    (DataType::F32, DataType::F16 | DataType::BF16) | (DataType::F64, DataType::F32) => {
                        append(block, arith::truncf(inputs[0], output_type, location)?)?
                    }
                    (DataType::Boolean, DataType::F32) => {
                        // A signed conversion would turn `true` into -1.
                        append(block, arith::uitofp(inputs[0], output_type, location)?)?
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
                self.compare(block, operation.direction(), values[0], values[1], types[0].data_type())?
            }
            ArrayOperation::Select(_) => append(block, arith::select(values[0], values[1], values[2], location)?)?,
            ArrayOperation::Reshape(_) => {
                let input_shape = shape(&types[0])?;

                // A singleton has no physical padding. Inserting or removing one leaves every padded and valid element
                // at the same linear position, even when another axis has a non-power-of-two extent.
                let unpadded = input_shape.iter().chain(&output_shape).all(|extent| extent.is_power_of_two());
                if !unpadded && input_shape.iter().filter(|&&n| n != 1).ne(output_shape.iter().filter(|&&n| n != 1)) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "reshape would change the positions of padded elements".into(),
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
            ArrayOperation::Concatenate(_) | ArrayOperation::Slice(_) if data_type == DataType::Boolean => {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "only numeric tiles can be gathered".into(),
                });
            }
            ArrayOperation::Concatenate(concatenation) => {
                self.concatenate(block, inputs, types, concatenation.axis(), output)?
            }
            ArrayOperation::Slice(slice) => {
                let mut value = inputs[0];
                let mut current_shape = shape(&types[0])?;
                for (axis, &extent) in output_shape.iter().enumerate() {
                    let start = slice.start_indices()[axis] as i64;
                    let stride = slice.strides()[axis] as i64;
                    value = self.gather(block, value, data_type, &current_shape, axis, extent, start, stride)?;
                    current_shape[axis] = extent;
                }
                value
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
                self.dot(block, operation.dimensions(), [inputs[0], inputs[1]], types, &output_shape)?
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

        // The eager sum starts from positive zero. Include it even when there are no padded elements, so a sum of
        // negative zeros has the same sign for every tile width.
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

    /// Computes a rank-2 matrix product with `F32` accumulation along the contracting axes in `dimensions`, which
    /// [`validate_dot`] has checked. For `F16` and `BF16`, repeat short tiles to reach 16 rows, then select the
    /// original rows. Each row is independent, so repetition adds no terms to a sum.
    fn dot(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        dimensions: &DotDimensionNumbers,
        mut operands: [Native<'c, 't>; 2],
        types: &[ArrayType],
        output: &[usize],
    ) -> Result<Native<'c, 't>, Error> {
        let location = self.location;
        let element = types[0].data_type();
        let left_axis = dimensions.lhs_contracting_dimensions()[0];
        let right_axis = dimensions.rhs_contracting_dimensions()[0];

        // `tt.dot` contracts the last axis of its left operand with the first axis of its right operand. Its result
        // then has the free axis of the left operand first, as in the array operation.
        for ((value, r#type), transposed) in operands.iter_mut().zip(types).zip([left_axis == 0, right_axis == 1]) {
            let mut shape = shape(r#type)?;
            if shape.iter().any(|extent| !extent.is_power_of_two()) {
                let (_, mask) = self.indices(block, &shape)?;
                let zero = self.zero_or_one(block, element, &shape, false)?;
                *value = append(block, arith::select(mask, *value, zero, location)?)?;
            }

            if transposed {
                shape.reverse();
                *value = append(block, tt::trans(*value, &[1, 0], self.r#type(element, &shape)?, location)?)?;
            }
        }

        let [rows, columns] = self.physical(output)?[..] else { unreachable!() };
        let mut height = rows;
        if element != DataType::F32 {
            let depth = self.physical(&shape(&types[0])?)?[left_axis];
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

/// Rejects explicit accuracy requests for functions that Triton approximates without a documented error bound.
fn validate_default_accuracy(operation: &'static str, accuracy: Accuracy) -> Result<(), Error> {
    if accuracy == Accuracy::Default {
        Ok(())
    } else {
        Err(Error::Unsupported { operation, reason: "only the default accuracy is supported".into() })
    }
}

/// Accepts only a single product of the original inputs with `F32` accumulation. Either input can be transposed. An
/// algorithm that would additionally round its inputs, decompose them, or permit imprecise accumulation requires a
/// different lowering.
pub(crate) fn validate_dot(operation: &DotOperation, types: &[ArrayType], output: &ArrayType) -> Result<(), Error> {
    // Type inference has already checked that both inputs have the same number of contracting and batching axes.
    let dimensions = operation.dimensions();
    if dimensions.lhs_contracting_dimensions().len() != 1
        || !dimensions.lhs_batching_dimensions().is_empty()
        || types.iter().any(|r#type| r#type.rank() != 2)
    {
        return Err(Error::Unsupported {
            operation: DOT_OPERATION_NAME,
            reason: "requires rank-2 inputs with one contracting axis each and no batching axes".into(),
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
        AbsOperation, AndOperation, ArrayElement, ArrayIrOperation, Atan2Operation, BroadcastLikeOperation,
        BroadcastOperation, CeilOperation, ClampOperation, CompareOperation, ConcatenateOperation,
        Context as CoreContext, ConvertElementTypeOperation, CosOperation, CountLeadingZerosOperation, DivOperation,
        ErfOperation, ExpM1Operation, ExpOperation, FillLikeOperation, FloorOperation, IotaLikeOperation,
        IotaOperation, Layout, Ln1pOperation, LogAddExpOperation, LogOperation, LogisticOperation, MaxOperation,
        MinOperation, NegOperation, NotOperation, OrOperation, PowOperation, Reduce, ReferenceRead, ReferenceWrite,
        RemOperation, RoundOperation, SaturatingSubOperation, SelectOperation, ShiftOperation, SignOperation,
        SinOperation, SliceOperation, SqrtOperation, StopGradientOperation, StridedLayout, SubOperation, TanOperation,
        TanhOperation, Tolerance, TransposeOperation, Typed, XorOperation, f16,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelDefinition, KernelParameter, KernelParameterAccess, KernelSchedule,
    };
    use ryft_macros::kernel;
    use ryft_mlir::dialects::arith::{CmpiOperation, CmpiOperationRef, IntegerComparisonPredicate};
    use ryft_mlir::dialects::triton::tt::{END_ATTRIBUTE, START_ATTRIBUTE, SYMBOL_ATTRIBUTE};
    use ryft_mlir::{Context, OpRef, OperationResultRef};

    #[cfg(feature = "cuda")]
    use ryft_kernels::KernelCompiler;

    use crate::kernels::lowering::lower_for_target;
    use crate::kernels::lowering::tests::{lower, lowered_module, lowering, rejection};
    use crate::kernels::{Options, Target};

    #[cfg(feature = "cuda")]
    use crate::kernels::{Artifact, Compiler};

    use super::*;

    /// Compute capability of the CUDA target in most tests.
    const CUDA: Option<(u32, u32)> = Some((12, 1));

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
    /// integer literals and range bounds for tests of constants and coordinates. A call to an external function is
    /// named after its symbol. A target without a CUDA capability is a ROCm target.
    fn lowered_array(
        cuda_capability: Option<(u32, u32)>,
        operation: ArrayOperation<Array>,
        types: Vec<ArrayType>,
    ) -> Result<(Vec<String>, Vec<i64>), Error> {
        let context = Context::new();
        let mut lowering = lowering(&context);
        lowering.cuda_capability = cuda_capability;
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
            let mut name = native.name().as_str().unwrap().to_owned();
            if name == "arith.constant"
                && let Ok(attribute) = native.integer_attribute("value")
            {
                literals.push(attribute.signless_value());
            } else if name == "tt.make_range" {
                literals.push(native.integer_attribute(START_ATTRIBUTE)?.signless_value());
                literals.push(native.integer_attribute(END_ATTRIBUTE)?.signless_value());
            } else if name == "tt.extern_elementwise" {
                name = native.string_attribute(SYMBOL_ATTRIBUTE)?.string().as_str().unwrap().to_owned();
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
    fn test_lowering_array_stop_gradient() {
        let stop = ArrayOperation::StopGradient(StopGradientOperation::new());
        let tile = ArrayType::new_static(DataType::F32, [2, 3]);
        assert_eq!(lowered_array(CUDA, stop.clone(), vec![tile]).unwrap(), (vec![], vec![]));
        assert_eq!(lowered_array(None, stop, vec![ArrayType::scalar(DataType::F64)]).unwrap(), (vec![], vec![]));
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
    fn test_lowering_array_elementwise() {
        // Rank-0 inputs keep the splats of literals out of the compositions.
        let (f32, i32, i64) = (DataType::F32, DataType::I32, DataType::I64);
        let (u32, boolean) = (DataType::U32, DataType::Boolean);
        let min = ArrayOperation::Min(MinOperation::new());
        let max = ArrayOperation::Max(MaxOperation::new());
        let clamp = ArrayOperation::Clamp(ClampOperation::new());
        let sign = ArrayOperation::Sign(SignOperation::new());
        let neg = ArrayOperation::Neg(NegOperation::new());
        let abs = ArrayOperation::Abs(AbsOperation::new());
        let sub = ArrayOperation::Sub(SubOperation::new());
        let saturating_sub = ArrayOperation::SaturatingSub(SaturatingSubOperation::new());
        let div = ArrayOperation::Div(DivOperation::new());
        let rem = ArrayOperation::Rem(RemOperation::new());
        let sqrt = ArrayOperation::Sqrt(SqrtOperation::new());
        let accurate_sqrt = ArrayOperation::Sqrt(SqrtOperation::new().with_accuracy(Accuracy::Highest));
        let logistic = ArrayOperation::Logistic(LogisticOperation::new());
        let floor = ArrayOperation::Floor(FloorOperation::new());
        let ceil = ArrayOperation::Ceil(CeilOperation::new());
        let round = ArrayOperation::Round(RoundOperation::new());
        let round_away = RoundOperation::new().with_rounding_method(RoundingMethod::AwayFromZero);
        let round_away = ArrayOperation::Round(round_away);
        let not = ArrayOperation::Not(NotOperation::new());
        let and = ArrayOperation::And(AndOperation::new());
        let or = ArrayOperation::Or(OrOperation::new());
        let xor = ArrayOperation::Xor(XorOperation::new());
        let shift_left = ArrayOperation::Shift(ShiftOperation::new(ShiftKind::Left));
        let shift_right_logical = ArrayOperation::Shift(ShiftOperation::new(ShiftKind::RightLogical));
        let shift_right_arithmetic = ArrayOperation::Shift(ShiftOperation::new(ShiftKind::RightArithmetic));
        let count_leading_zeros = ArrayOperation::CountLeadingZeros(CountLeadingZerosOperation::new());

        let (i32_min, i32_max) = (i64::from(i32::MIN), i64::from(i32::MAX));
        let saturating = "subi xori xori andi constant cmpi cmpi constant constant select select";
        let signed_div = "constant constant constant cmpi constant cmpi cmpi andi ori select divsi select";
        let signed_rem = "constant constant constant cmpi constant cmpi cmpi andi ori select remsi select";
        for (operation, inputs, names, literals) in [
            (&min, vec![f32; 2], "minimumf", vec![]),
            (&max, vec![f32; 2], "maximumf", vec![]),
            (&clamp, vec![f32; 3], "maximumf minimumf", vec![]),
            (&clamp, vec![i32; 3], "maxsi minsi", vec![]),
            (&clamp, vec![u32; 3], "maxui minui", vec![]),
            (&sign, vec![f32], "constant constant cmpf select constant cmpf select", vec![]),
            (&sign, vec![i32], "constant constant cmpi select constant cmpi select", vec![0, 1, -1]),
            (&sign, vec![u32], "constant constant cmpi select", vec![0, 1]),
            (&neg, vec![f32], "negf", vec![]),
            (&neg, vec![i32], "constant subi", vec![0]),
            (&abs, vec![f32], "math.absf", vec![]),
            (&abs, vec![i32], "math.absi", vec![]),
            (&sub, vec![u32; 2], "subi", vec![]),
            (&saturating_sub, vec![i32; 2], saturating, vec![0, i32_max, i32_min]),
            (&saturating_sub, vec![i64; 2], saturating, vec![0, i64::MAX, i64::MIN]),
            (&saturating_sub, vec![u32; 2], "maxui subi", vec![]),
            (&div, vec![f32; 2], "divf", vec![]),
            (&div, vec![i32; 2], signed_div, vec![0, 1, -1, i32_min]),
            (&div, vec![i64; 2], signed_div, vec![0, 1, -1, i64::MIN]),
            (&div, vec![u32; 2], "constant constant constant cmpi select divui select", vec![0, 1, -1]),
            (&rem, vec![f32; 2], "remf", vec![]),
            (&rem, vec![i32; 2], signed_rem, vec![0, 1, -1, i32_min]),
            (&rem, vec![u32; 2], "constant constant constant cmpi select remui select", vec![0, 1, -1]),
            (&sqrt, vec![f32], "tt.precise_sqrt", vec![]),
            (&accurate_sqrt, vec![f32], "tt.precise_sqrt", vec![]),
            (&logistic, vec![f32], "constant constant math.absf negf math.exp cmpf select addf divf", vec![]),
            (&floor, vec![f32], "llvm.floor.f32", vec![]),
            (&ceil, vec![f32], "llvm.ceil.f32", vec![]),
            (&round, vec![f32], "llvm.roundeven.f32", vec![]),
            (&round_away, vec![f32], "llvm.round.f32", vec![]),
            (&not, vec![i32], "constant xori", vec![-1]),
            (&not, vec![boolean], "constant xori", vec![-1]),
            (&and, vec![boolean; 2], "andi", vec![]),
            (&and, vec![u32; 2], "andi", vec![]),
            (&or, vec![boolean; 2], "ori", vec![]),
            (&or, vec![i64; 2], "ori", vec![]),
            (&xor, vec![boolean; 2], "xori", vec![]),
            (&xor, vec![i32; 2], "xori", vec![]),
            (&shift_left, vec![i32; 2], "shli constant constant cmpi select", vec![32, 0]),
            (&shift_right_logical, vec![i64; 2], "shrui constant constant cmpi select", vec![64, 0]),
            (&shift_right_arithmetic, vec![u32; 2], "constant minui shrsi", vec![31]),
            (&shift_right_arithmetic, vec![i64; 2], "constant minui shrsi", vec![63]),
            (&count_leading_zeros, vec![u32], "constant llvm.ctlz.i32", vec![0]),
            (&count_leading_zeros, vec![i64], "constant llvm.ctlz.i64", vec![0]),
        ] {
            let types = inputs.iter().map(|&data_type| ArrayType::scalar(data_type)).collect();
            let lowered = lowered_array(CUDA, operation.clone(), types).unwrap();
            assert_eq!(
                (lowered.0.join(" ").replace("arith.", "").as_str(), lowered.1),
                (names, literals),
                "{operation} on {inputs:?}",
            );
        }
    }

    #[test]
    fn test_lowering_array_logarithms() {
        // Only ROCm computes logarithms without a device math library.
        for (operation, input_count, names) in [
            (
                ArrayOperation::ExpM1(ExpM1Operation::new()),
                1,
                "constant constant constant math.exp subf math.log divf mulf cmpf cmpf andi select cmpf select",
            ),
            (ArrayOperation::Log(LogOperation::new()), 1, "math.log"),
            (
                ArrayOperation::Ln1p(Ln1pOperation::new()),
                1,
                "constant constant addf math.log subf divf mulf cmpf select cmpf select",
            ),
            (
                ArrayOperation::LogAddExp(LogAddExpOperation::new()),
                2,
                "subf math.absf negf math.exp constant constant addf math.log subf divf mulf cmpf select cmpf select \
                 maximumf addf addf cmpf select",
            ),
        ] {
            let types = vec![ArrayType::scalar(DataType::F32); input_count];
            let lowered = lowered_array(None, operation.clone(), types.clone()).unwrap();
            assert_eq!((lowered.0.join(" ").replace("arith.", "").as_str(), lowered.1), (names, vec![]));
            assert!(matches!(
                lowered_array(CUDA, operation.clone(), types),
                Err(Error::Unsupported { operation: name, reason })
                    if name == operation.name()
                        && reason == "requires a device math library, which the native compiler does not link",
            ));
        }
    }

    #[test]
    fn test_lowering_array_device_libraries() {
        for (operation, input_count) in [
            (ArrayOperation::Pow(PowOperation::new()), 2),
            (ArrayOperation::Sin(SinOperation::new()), 1),
            (ArrayOperation::Cos(CosOperation::new()), 1),
            (ArrayOperation::Tan(TanOperation::new()), 1),
            (ArrayOperation::Tanh(TanhOperation::new()), 1),
            (ArrayOperation::Atan2(Atan2Operation::new()), 2),
            (ArrayOperation::Erf(ErfOperation::new()), 1),
        ] {
            let types = vec![ArrayType::new_static(DataType::F32, [4]); input_count];
            for cuda_capability in [CUDA, None] {
                assert!(matches!(
                    lowered_array(cuda_capability, operation.clone(), types.clone()),
                    Err(Error::Unsupported { operation: name, reason })
                        if name == operation.name()
                            && reason == "requires a device math library, which the native compiler does not link",
                ));
            }
        }
    }

    #[test]
    fn test_lowering_array_accuracy_rejections() {
        let highest = Accuracy::Highest;
        let tolerance = Accuracy::Tolerance(Tolerance::new(0.0, 0.0, 1).unwrap());
        let default = "only the default accuracy is supported";
        for (operation, expected) in [
            (
                ArrayOperation::Sqrt(SqrtOperation::new().with_accuracy(tolerance)),
                "Triton has no qualified error tolerance",
            ),
            (ArrayOperation::ExpM1(ExpM1Operation::new().with_accuracy(highest)), default),
            (ArrayOperation::Log(LogOperation::new().with_accuracy(highest)), default),
            (ArrayOperation::Ln1p(Ln1pOperation::new().with_accuracy(tolerance)), default),
            (ArrayOperation::Logistic(LogisticOperation::new().with_accuracy(highest)), default),
        ] {
            assert!(matches!(
                lowered_array(None, operation.clone(), vec![ArrayType::scalar(DataType::F32)]),
                Err(Error::Unsupported { operation: name, reason }) if name == operation.name() && reason == expected,
            ));
        }
    }

    #[test]
    fn test_lowering_array_unsupported_element_types() {
        // Arithmetic on narrow floating types requires an explicit conversion to `F32`.
        assert!(matches!(
            lowered_array(CUDA, ArrayOperation::Abs(AbsOperation::new()), vec![ArrayType::scalar(DataType::BF16)]),
            Err(Error::Unsupported { operation: "abs", reason })
                if reason == "array operation or shape is outside the portable Triton subset",
        ));
    }

    #[test]
    fn test_lowering_array_scalar_broadcasting() {
        // Comparisons and selects broadcast rank-0 inputs, including the predicate, to the output shape.
        let tile = ArrayType::new_static(DataType::F32, [4]);
        let scalar = ArrayType::scalar(DataType::F32);
        let compare = ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::GreaterThan));
        assert_eq!(
            lowered_array(CUDA, compare, vec![tile.clone(), scalar.clone()]).unwrap(),
            (vec!["tt.splat".to_owned(), "arith.cmpf".to_owned()], vec![]),
        );

        let select = ArrayOperation::Select(SelectOperation::new());
        assert_eq!(
            lowered_array(CUDA, select, vec![ArrayType::scalar(DataType::Boolean), scalar, tile]).unwrap(),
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
                assert_eq!(lowered_array(CUDA, operation, types).unwrap().0, ["tt.splat", instruction]);
            }

            let cast = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(converted, false));
            assert!(lowered_array(CUDA, cast, vec![tile]).unwrap().0.is_empty());
        }
    }

    #[test]
    fn test_lowering_array_mixed_element_types() {
        // Canonical inference promotes a Boolean input to `F32`, which the native comparison cannot express.
        assert!(matches!(
            lowered_array(
                CUDA,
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
            lowered_array(CUDA, fill, vec![ArrayType::new_static(DataType::F32, [2, 3])]).unwrap(),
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
            lowered_array(CUDA, fill, vec![ArrayType::scalar(DataType::F32)]).unwrap(),
            (vec!["arith.constant".to_owned(), "arith.bitcast".to_owned()], vec![i64::from(0xffc0_0001u32 as i32)]),
        );

        let fill = ArrayOperation::FillLike(FillLikeOperation::new(Array::scalar(-7i64).unwrap()).unwrap());
        assert_eq!(
            lowered_array(CUDA, fill, vec![ArrayType::new_static(DataType::I64, [4])]).unwrap(),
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
                lowered_array(CUDA, ArrayOperation::Iota(IotaOperation::new(output, 1).unwrap()), vec![]).unwrap(),
                lowered,
            );
            assert_eq!(
                lowered_array(
                    CUDA,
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
                CUDA,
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
            lowered_array(CUDA, exponential, vec![ArrayType::scalar(DataType::F64)]),
            Err(Error::Unsupported { operation: "exp", reason })
                if reason == "F64 tiles support only conversions and sum reductions"
        ));

        let accurate = ArrayOperation::Exp(ExpOperation::new().with_accuracy(Accuracy::Highest));
        assert!(matches!(
            lowered_array(CUDA, accurate, vec![ArrayType::scalar(DataType::F32)]),
            Err(Error::Unsupported { operation: "exp", reason })
                if reason == "only the default accuracy is supported"
        ));

        let conversion = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::I64, false));
        assert!(matches!(
            lowered_array(CUDA, conversion, vec![ArrayType::scalar(DataType::F32)]),
            Err(Error::Unsupported { reason, .. }) if reason == "unsupported tile element conversion"
        ));
    }

    #[test]
    fn test_lowering_array_boolean_conversion() {
        // The unsigned conversion maps `true` to 1. Every other floating-point type remains unsupported.
        let predicate = ArrayType::new_static(DataType::Boolean, [4]);
        let conversion = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(DataType::F32, false));
        assert_eq!(lowered_array(CUDA, conversion, vec![predicate.clone()]).unwrap().0, ["arith.uitofp"]);

        for data_type in [DataType::F16, DataType::BF16, DataType::F64] {
            let conversion = ArrayOperation::ConvertElementType(ConvertElementTypeOperation::new(data_type, false));
            assert!(matches!(
                lowered_array(CUDA, conversion, vec![predicate.clone()]),
                Err(Error::Unsupported { operation: "convert_element_type", reason })
                    if reason == "unsupported tile element conversion",
            ));
        }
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
                    CUDA,
                    ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(output_axes.clone())),
                    vec![value.clone(), exemplar],
                )
                .unwrap(),
                lowered,
            );
            assert_eq!(
                lowered_array(
                    CUDA,
                    ArrayOperation::Broadcast(BroadcastOperation::new(output, output_axes)),
                    vec![value]
                )
                .unwrap(),
                lowered,
            );
        }

        assert_eq!(
            lowered_array(
                CUDA,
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
                CUDA,
                ArrayOperation::BroadcastLike(BroadcastLikeOperation::new(vec![1, 0])),
                vec![ArrayType::new_static(DataType::F32, [4, 2]), ArrayType::new_static(DataType::F32, [2, 4])],
            ),
            Err(Error::Unsupported { operation: "broadcast_like", reason })
                if reason == "broadcast axes must preserve source order",
        ));
    }

    #[test]
    fn test_lowering_array_concatenate() {
        // The physical output has 16 elements. Positions before or after an input select its first or last element, and
        // the final comparison takes the first three elements from the first input.
        let concatenate = ArrayOperation::Concatenate(ConcatenateOperation::<ArrayType>::new(0, 1).unwrap());
        let types = vec![ArrayType::new_static(DataType::F32, [3]), ArrayType::new_static(DataType::F32, [6])];
        let (names, literals) = lowered_array(CUDA, concatenate, types).unwrap();
        let coordinates = "tt.make_range tt.reshape arith.extsi tt.broadcast";
        assert_eq!(
            names.join(" "),
            format!(
                "{coordinates} arith.constant tt.splat arith.minsi arith.trunci tt.gather \
                 {coordinates} arith.constant tt.splat arith.addi arith.constant tt.splat arith.maxsi \
                 arith.constant tt.splat arith.minsi arith.trunci tt.gather \
                 {coordinates} arith.constant tt.splat arith.cmpi arith.select",
            ),
        );
        assert_eq!(literals, [0, 16, 2, 0, 16, -3, 0, 5, 0, 16, 3]);
    }

    #[test]
    fn test_lowering_array_slice() {
        // The first case only turns the last element into padding of a tile with the same physical shape.
        let coordinates = "tt.make_range tt.reshape arith.extsi tt.broadcast";
        let bounded = "arith.constant tt.splat arith.minsi arith.trunci tt.gather";
        for (extent, start, limit, stride, names, literals) in [
            (4, 0, 3, 1, String::new(), vec![]),
            (6, 0, 2, 1, format!("{coordinates} {bounded}"), vec![0, 2, 5]),
            (
                7,
                1,
                7,
                3,
                format!(
                    "{coordinates} arith.constant tt.splat arith.muli arith.constant tt.splat arith.addi {bounded}",
                ),
                vec![0, 2, 3, 1, 6],
            ),
        ] {
            let slice = SliceOperation::new(vec![start], vec![limit]).with_strides(vec![stride]).unwrap();
            let types = vec![ArrayType::new_static(DataType::F32, [extent])];
            let lowered = lowered_array(CUDA, ArrayOperation::Slice(slice), types).unwrap();
            assert_eq!((lowered.0.join(" "), lowered.1), (names, literals));
        }
    }

    #[test]
    fn test_lowering_array_boolean_gather() {
        for (operation, input_count) in [
            (ArrayOperation::Concatenate(ConcatenateOperation::<ArrayType>::new(0, 1).unwrap()), 2),
            (ArrayOperation::Slice(SliceOperation::new(vec![1], vec![3usize])), 1),
        ] {
            assert!(matches!(
                lowered_array(
                    CUDA,
                    operation.clone(),
                    vec![ArrayType::new_static(DataType::Boolean, [4]); input_count],
                ),
                Err(Error::Unsupported { operation: name, reason })
                    if name == operation.name() && reason == "only numeric tiles can be gathered",
            ));
        }
    }

    #[test]
    fn test_lowering_array_scalar_transpose() {
        let transpose = ArrayOperation::Transpose(TransposeOperation::default());
        assert_eq!(lowered_array(CUDA, transpose, vec![ArrayType::scalar(DataType::F32)]).unwrap(), (vec![], vec![]));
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
        assert_eq!(
            lowered_array(CUDA, identity, vec![ArrayType::new_static(DataType::F32, [2])]).unwrap(),
            (vec![], vec![])
        );
    }

    #[test]
    fn test_lowering_array_dot() {
        let inputs = vec![ArrayType::new_static(DataType::F32, [2, 2]); 2];
        let default = lowered_array(CUDA, ArrayOperation::Dot(DotOperation::matmul()), inputs.clone()).unwrap();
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
                lowered_array(
                    CUDA,
                    ArrayOperation::Dot(DotOperation::matmul().with_precision(precision)),
                    inputs.clone(),
                ),
                Err(Error::Unsupported { operation: "dot", reason }) if reason == format!(
                    "precision `{precision}` requires conversions or accumulation other than an IEEE F32 dot",
                ),
            ));
        }

        // `F32` is the default accumulation type for `F32` inputs. The compiler can represent `F16` and `I64` tiles,
        // but it cannot use either type as a dot accumulator.
        let explicit = ArrayOperation::Dot(DotOperation::matmul().with_accumulation_type(DataType::F32));
        assert_eq!(lowered_array(CUDA, explicit, inputs.clone()).unwrap(), default);

        let narrow = ArrayOperation::Dot(DotOperation::matmul().with_accumulation_type(DataType::F16));
        assert!(matches!(
            lowered_array(CUDA, narrow, inputs),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "requires matching `F16`, `BF16` or `F32` inputs with `F32` accumulation and output",
        ));
        assert!(matches!(
            lowered_array(
                CUDA,
                ArrayOperation::Dot(DotOperation::matmul().with_accumulation_type(DataType::I64)),
                vec![ArrayType::new_static(DataType::I64, [2, 2]); 2],
            ),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "requires matching `F16`, `BF16` or `F32` inputs with `F32` accumulation and output",
        ));

        // Batching axes, a second contracting axis and an input that is not a matrix need another lowering.
        for (dimensions, left, right) in [
            (DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]), vec![2, 2, 2], vec![2, 2, 2]),
            (DotDimensionNumbers::new(vec![1], vec![1], vec![0], vec![0]), vec![2, 2], vec![2, 2]),
            (DotDimensionNumbers::new(vec![0, 1], vec![0, 1], vec![], vec![]), vec![2, 2], vec![2, 2]),
            (DotDimensionNumbers::matmul(), vec![2, 2], vec![2]),
        ] {
            let types = [left, right].map(|shape| ArrayType::new_static(DataType::F32, shape)).to_vec();
            assert!(matches!(
                lowered_array(CUDA, ArrayOperation::Dot(DotOperation::new(dimensions)), types),
                Err(Error::Unsupported { operation: "dot", reason })
                    if reason == "requires rank-2 inputs with one contracting axis each and no batching axes",
            ));
        }
    }

    #[test]
    fn test_lowering_array_dot_transposed_inputs() {
        // Every case computes a 4 × 2 product with a depth of 8. Only inputs with the contracting axis in another
        // position than in a matrix multiplication are transposed.
        for (left_axis, right_axis, left, right, transposed) in
            [(1, 0, [4, 8], [8, 2], 0), (0, 0, [8, 4], [8, 2], 1), (1, 1, [4, 8], [2, 8], 1), (0, 1, [8, 4], [2, 8], 2)]
        {
            let dimensions = DotDimensionNumbers::new(vec![left_axis], vec![right_axis], vec![], vec![]);
            let types = [left, right].map(|shape| ArrayType::new_static(DataType::F32, shape)).to_vec();
            let (names, _) = lowered_array(CUDA, ArrayOperation::Dot(DotOperation::new(dimensions)), types).unwrap();
            let expected = [vec!["tt.trans"; transposed], vec!["arith.constant", "tt.splat", "tt.dot"]].concat();
            assert_eq!(names, expected);
        }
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
    fn test_lower_bf16_dot_transposed_inputs() {
        // The three rows, the depth of 17 and the width of 13 need padding, which is masked before the transpose. The
        // rows are then repeated as for a matrix multiplication.
        let types = [
            ArrayType::new_static(DataType::BF16, [17, 3]),
            ArrayType::new_static(DataType::BF16, [13, 17]),
            ArrayType::new_static(DataType::F32, [3, 13]),
        ];
        let accesses =
            [KernelParameterAccess::ReadOnly, KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly];
        let parameters = types.iter().cloned().zip(accesses);
        let parameters = parameters.map(|(r#type, access)| KernelParameter::whole_array(r#type, access).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.collect()).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let inputs = [references[0].read()?, references[1].read()?];
            let dot = DotOperation::new(DotDimensionNumbers::new(vec![0], vec![1], vec![], vec![]))
                .with_accumulation_type(DataType::F32);
            let operation = ArrayIrOperation::from(ArrayOperation::Dot(dot));
            references[2].write(&inputs[0].context().bind(operation, vec![], &inputs)?.remove(0))
        })
        .unwrap();

        let module = lowered_module(&definition);
        let lines = module.lines().map(str::trim).collect::<Vec<_>>();
        let transposes = lines.iter().filter(|line| line.contains("tt.trans")).collect::<Vec<_>>();
        assert_eq!(transposes.len(), 2);
        assert!(transposes[0].ends_with("tensor<32x4xbf16> -> tensor<4x32xbf16>"));
        assert!(transposes[1].ends_with("tensor<16x32xbf16> -> tensor<32x16xbf16>"));

        let dot = lines.iter().find(|line| line.contains("tt.dot")).unwrap();
        assert!(dot.ends_with("tensor<16x32xbf16> * tensor<32x16xbf16> -> tensor<16x16xf32>"));
        assert_eq!(module.matches("tt.gather").count(), 1);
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
            (
                "parameter",
                "requires unsharded dense row-major F16, BF16, F32, I32, I64 or U32 device arrays".to_owned()
            ),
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
            ("reshape", "reshape would change the positions of padded elements".to_owned()),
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
