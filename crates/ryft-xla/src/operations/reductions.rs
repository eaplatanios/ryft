use ryft_core::macros::check_count;
use ryft_core::{
    ArgMaxOperation, ArgMinOperation, ArrayType, ComparisonDirection, DataType, MeshAxisType, REDUCE_OPERATION_NAME,
    ReduceOperation, ReductionKind,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::dialects::stable_hlo::Accuracy;
use ryft_mlir::{
    Attribute, Block, BlockRef, Context as MlirContext, DenseElementsAttributeRef, DetachedRegion, LocationRef,
    Operation as MlirOperation, Region, Size as MlirSize, TensorTypeRef, Type as MlirType, Value as MlirValue,
    ValueRef,
};

use crate::operations::comparisons::ComparisonDirectionLoweringExtension;
use crate::operations::extrema::{FloatExtremumForm, lower_extremum};
use crate::{
    ArrayTypeExtension, ArrayTypeLoweringExtension, DataTypeLoweringExtension, Error, LowerableOperation,
    LoweringContext, LoweringError, ProgramLoweringOperation, ValueRefExtension,
};

/// Provides lowering support for reductions of different [`ReductionKind`]s to StableHLO.
pub(crate) trait ReductionKindLoweringExtension {
    /// Lowers an [`ArrayOperation::Reduce`](ryft_core::ArrayOperation::Reduce) dispatch using the reduction kind's
    /// scalar combiner and identity. [`ReductionKind::Mean`] divides a sum by the reduced element count (componentwise
    /// for complex values), while [`ReductionKind::LogSumExp`] uses a guarded expansion shifted by the maximum. The
    /// narrow floating-point sums, products, means, and logarithmic sums of exponentials that are supported compute
    /// in `f32`, as do `FP6` extrema, and their results convert back with the saturation of the reference conversion.
    /// One-bit integer sums and means compute in a `u8` carrier, because StableHLO treats `i1` as a predicate.
    /// Floating-point extrema, including the maximum of the expansion, use the form that
    /// [`FloatExtremumForm::for_combiner`] selects for `target_platform`. Without a target, the extrema of types
    /// with [`TotalOrderKeys`] reduce those keys with a single integer minimum or maximum that XLA can distribute.
    fn lower<'b, 'c: 'b, 't: 'c>(
        self,
        axes: &[usize],
        input_value: ValueRef<'b, 'c, 't>,
        output_array_type: &ArrayType,
        target_platform: Option<&str>,
        block: &mut BlockRef<'b, 'c, 't>,
        mlir_context: &'c MlirContext<'t>,
        location: LocationRef<'c, 't>,
    ) -> Result<ValueRef<'b, 'c, 't>, Error>;
}

impl ReductionKindLoweringExtension for ReductionKind {
    fn lower<'b, 'c: 'b, 't: 'c>(
        self,
        axes: &[usize],
        input_value: ValueRef<'b, 'c, 't>,
        output_array_type: &ArrayType,
        target_platform: Option<&str>,
        block: &mut BlockRef<'b, 'c, 't>,
        mlir_context: &'c MlirContext<'t>,
        location: LocationRef<'c, 't>,
    ) -> Result<ValueRef<'b, 'c, 't>, Error> {
        let form = FloatExtremumForm::for_combiner(target_platform);
        let element_type = output_array_type.data_type();
        let input_type = input_value.r#type()?;
        let input_tensor_type = input_type.cast::<TensorTypeRef>().ok_or_else(|| {
            Error::Lowering(LoweringError::UnsupportedOperation {
                operation: REDUCE_OPERATION_NAME.to_string(),
                reason: format!("`{REDUCE_OPERATION_NAME}` input has non-tensor MLIR type `{input_type}`"),
            })
        })?;

        let input_dimensions = input_tensor_type.dimensions().collect::<Vec<_>>();

        if matches!(self, ReductionKind::Sum | ReductionKind::Mean)
            && matches!(element_type, DataType::I1 | DataType::U1)
        {
            // The `i1` carrier that one-bit integers share with Booleans would add them as a disjunction, whereas they
            // wrap, so their sum is the parity of their set bits. That parity survives a wrapping `u8` sum, which XLA
            // can also distribute. A one-bit mean equals that sum wherever the reference defines it, which is for an
            // odd or zero element count. An odd count wraps to `1` for `u1`, and to `-1` for `i1`, which leaves a
            // zero sum unchanged and overflows for a sum of `-1`. An even count wraps to zero, which the reference
            // rejects as a division by zero, and so does not constrain the result here, like a dynamic count.
            let carrier_input_type = mlir_context.tensor_type(
                DataType::U8.lower(mlir_context)?,
                &input_dimensions,
                input_tensor_type.encoding()?,
                location,
            )?;
            let bits = block.append_operation(stable_hlo::convert(input_value, carrier_input_type, location)?)?;
            let carrier_output_type = output_array_type.clone().with_data_type(DataType::U8);
            let sum = ReductionKind::Sum.lower(
                axes,
                bits.result(0)?.as_ref(),
                &carrier_output_type,
                target_platform,
                block,
                mlir_context,
                location,
            )?;
            let one = carrier_output_type.lower_i64_splat(1, block, location)?;
            let parity = block.append_operation(stable_hlo::and(sum, one, location)?)?;
            let output_tensor_type = output_array_type.lower(mlir_context, location)?;
            let result = block.append_operation(stable_hlo::convert(
                parity.result(0)?.as_ref(),
                output_tensor_type,
                location,
            )?)?;
            return Ok(result.result(0)?.as_ref());
        }

        let widens = element_type.is_floating_point()
            && !matches!(element_type, DataType::F32 | DataType::F64)
            && match self {
                ReductionKind::Sum | ReductionKind::Mean => element_type != DataType::F8E8M0FNU,
                ReductionKind::Product => true,
                ReductionKind::LogSumExp => matches!(
                    element_type,
                    DataType::BF16 | DataType::F16 | DataType::F8E3M4 | DataType::F8E4M3 | DataType::F8E5M2,
                ),
                ReductionKind::Max | ReductionKind::Min => {
                    // XLA's CPU compiler aborts on `FP6` constants, including the identities of `FP6` extrema.
                    matches!(element_type, DataType::F6E2M3FN | DataType::F6E3M2FN)
                }
                ReductionKind::Any | ReductionKind::All => false,
            };

        if widens {
            // Keep both accumulation and mean normalization in `f32`, because rounding the sum or count first can
            // overflow. The conversion to `f32` is exact for every narrow format.
            let working_input_type = mlir_context.tensor_type(
                mlir_context.float32_type(),
                &input_dimensions,
                input_tensor_type.encoding()?,
                location,
            )?;
            let input = block.append_operation(stable_hlo::convert(input_value, working_input_type, location)?)?;
            let output = self.lower(
                axes,
                input.result(0)?.as_ref(),
                &output_array_type.clone().with_data_type(DataType::F32),
                target_platform,
                block,
                mlir_context,
                location,
            )?;
            let empty = axes.iter().any(|axis| input_dimensions.get(*axis) == Some(&MlirSize::Static(0)));
            return lower_narrow_float_output(output, output_array_type, empty, block, mlir_context, location);
        }

        if self == ReductionKind::LogSumExp {
            // Shift by the maximum real component to keep the exponentials in range. Use zero for an
            // infinite maximum so subtracting it cannot turn an all-infinite or empty slice into NaN.
            if !matches!(
                element_type,
                DataType::BF16
                    | DataType::F16
                    | DataType::F32
                    | DataType::F64
                    | DataType::F8E3M4
                    | DataType::F8E4M3
                    | DataType::F8E5M2
                    | DataType::C64
                    | DataType::C128
            ) {
                return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                    operation: REDUCE_OPERATION_NAME.to_string(),
                    reason: format!(
                        "`{}` with kind `{}` requires a format with negative infinity but got `{}`",
                        REDUCE_OPERATION_NAME,
                        ReductionKind::LogSumExp,
                        element_type,
                    ),
                }));
            }

            let (shift_element_type, maximum_input) = match element_type {
                DataType::C64 | DataType::C128 => (
                    if element_type == DataType::C64 { DataType::F32 } else { DataType::F64 },
                    block.append_operation(stable_hlo::real(input_value, location)?)?.result(0)?.as_ref(),
                ),
                _ => (element_type, input_value),
            };

            let shift_type = output_array_type.clone().with_data_type(shift_element_type);
            let maximum = ReductionKind::Max.lower(
                axes,
                maximum_input,
                &shift_type,
                target_platform,
                block,
                mlir_context,
                location,
            )?;
            let finite = block.append_operation(stable_hlo::is_finite(maximum, location)?)?;
            let finite = finite.result(0)?.as_ref();
            let zero = shift_type.lower_f64_splat(0.0, block, location)?;
            let shift = block.append_operation(stable_hlo::select(finite, maximum, zero, location)?)?;
            let shift = shift.result(0)?.as_ref();
            let shift = if element_type.is_complex() {
                block.append_operation(stable_hlo::complex(shift, zero, location)?)?.result(0)?.as_ref()
            } else {
                shift
            };
            let kept_axes = (0..input_tensor_type.rank()).filter(|axis| !axes.contains(axis)).collect::<Vec<_>>();
            let broadcast_shift = block.append_operation(stable_hlo::broadcast(
                shift,
                input_tensor_type,
                kept_axes.as_slice(),
                location,
            )?)?;
            let broadcast_shift = broadcast_shift.result(0)?.as_ref();
            let shifted = block.append_operation(stable_hlo::subtract(input_value, broadcast_shift, location)?)?;
            let shifted = shifted.result(0)?.as_ref();
            let exponentials =
                block.append_operation(stable_hlo::exponential(shifted, Accuracy::Default, location)?)?;
            let exponentials = exponentials.result(0)?.as_ref();
            let sum_initial_value =
                build_reduction_identity_constant(ReductionKind::Sum, element_type, block, mlir_context, location)?;
            let sum_body_region =
                build_reduce_body_region(ReductionKind::Sum, element_type, form, mlir_context, location)?;
            let total = block.append_operation(stable_hlo::reduce(
                &[exponentials],
                &[sum_initial_value],
                axes,
                sum_body_region,
                location,
            )?)?;
            let total = total.result(0)?.as_ref();
            let logarithm = block.append_operation(stable_hlo::log(total, Accuracy::Default, location)?)?;
            let logarithm = logarithm.result(0)?.as_ref();
            let result = block.append_operation(stable_hlo::add(logarithm, shift, location)?)?;
            return Ok(result.result(0)?.as_ref());
        }

        if matches!(self, ReductionKind::Max | ReductionKind::Min)
            && form == FloatExtremumForm::TotalOrder
            && let Some(keys) = TotalOrderKeys::of(element_type)
        {
            // Reduce integer total order keys with a single combiner that XLA can distribute. Give NaNs a key beyond
            // the identity so they win the reduction without changing the identity for padding.
            let maximum = self == ReductionKind::Max;

            /// Returns the array of `value`, of the data type of the keys, that has the shape of `like`.
            fn splat_like<'b, 'c: 'b, 't: 'c>(
                value: i64,
                like: ValueRef<'b, 'c, 't>,
                keys: TotalOrderKeys,
                block: &mut BlockRef<'b, 'c, 't>,
                mlir_context: &'c MlirContext<'t>,
                location: LocationRef<'c, 't>,
            ) -> Result<ValueRef<'b, 'c, 't>, Error> {
                let scalar_type = ArrayType::scalar(keys.data_type).lower(mlir_context, location)?;
                let elements = keys.data_type.lower_i64_splat_attribute(scalar_type, value, mlir_context)?;
                let scalar = block.append_operation(stable_hlo::constant(elements, location)?)?;
                let scalar = scalar.result(0)?.as_ref();
                let splat = block.append_operation(stable_hlo::clamp(scalar, like, scalar, location)?)?;
                Ok(splat.result(0)?.as_ref())
            }

            /// Maps bit patterns to keys and keys to bit patterns, which are the same map.
            fn convert<'b, 'c: 'b, 't: 'c>(
                values: ValueRef<'b, 'c, 't>,
                keys: TotalOrderKeys,
                block: &mut BlockRef<'b, 'c, 't>,
                mlir_context: &'c MlirContext<'t>,
                location: LocationRef<'c, 't>,
            ) -> Result<ValueRef<'b, 'c, 't>, Error> {
                let zero = splat_like(0, values, keys, block, mlir_context, location)?;
                let mask = splat_like(keys.maximum, values, keys, block, mlir_context, location)?;
                let negative = block.append_operation(stable_hlo::compare(
                    values,
                    zero,
                    stable_hlo::ComparisonDirection::LessThan,
                    stable_hlo::ComparisonType::Signed,
                    location,
                )?)?;
                let negative = negative.result(0)?.as_ref();
                let flipped = block.append_operation(stable_hlo::xor(values, mask, location)?)?;
                let flipped = flipped.result(0)?.as_ref();
                let converted = block.append_operation(stable_hlo::select(negative, flipped, values, location)?)?;
                Ok(converted.result(0)?.as_ref())
            }

            let input_keys_type = mlir_context.tensor_type(
                keys.data_type.lower(mlir_context)?,
                &input_dimensions,
                input_tensor_type.encoding()?,
                location,
            )?;
            let bits = block.append_operation(stable_hlo::bitcast_convert(input_value, input_keys_type, location)?)?;
            let bits = bits.result(0)?.as_ref();
            let input_keys = convert(bits, keys, block, mlir_context, location)?;

            // The keys of the negative infinity and of the negative quiet NaN are the complements of the keys of their
            // positive counterparts.
            let (identity_key, nan_key) =
                if maximum { (!keys.infinity, keys.quiet_nan) } else { (keys.infinity, !keys.quiet_nan) };
            let is_nan = block.append_operation(stable_hlo::compare(
                input_value,
                input_value,
                stable_hlo::ComparisonDirection::NotEqual,
                stable_hlo::ComparisonType::Float,
                location,
            )?)?;
            let is_nan = is_nan.result(0)?.as_ref();
            let nan_keys = splat_like(nan_key, input_keys, keys, block, mlir_context, location)?;
            let input_keys = block.append_operation(stable_hlo::select(is_nan, nan_keys, input_keys, location)?)?;
            let input_keys = input_keys.result(0)?.as_ref();

            let scalar_keys_type = ArrayType::scalar(keys.data_type).lower(mlir_context, location)?;
            let identity = keys.data_type.lower_i64_splat_attribute(scalar_keys_type, identity_key, mlir_context)?;
            let identity = block.append_operation(stable_hlo::constant(identity, location)?)?;
            let identity = identity.result(0)?.as_ref();

            // XLA's CPU compiler can materialize every key before reducing a tree of windows. Reducing the rows and
            // then the columns of each square tile lets it fuse key generation and both reductions, writing one key
            // per tile. With 16 rows LLVM can unroll the loop and load adjacent columns together.
            const TILE_SIDE: usize = 16;
            const TILE_SIZE: usize = TILE_SIDE * TILE_SIDE;

            let (input_keys, axes) = if target_platform.is_some_and(|platform| platform.eq_ignore_ascii_case("cpu"))
                && element_type == DataType::F32
                && axes.len() == input_dimensions.len()
                && let Some(count) =
                    input_dimensions.iter().try_fold(1usize, |count, size| count.checked_mul(size.value()?))
                && count >= TILE_SIZE
                && count <= i64::MAX as usize
            {
                // Padding a partial tile can add bounds checks to every load. Pass the remaining keys directly to
                // the final reduction so the first reduction only sees complete tiles.
                let tile_count = count / TILE_SIZE;
                let end = tile_count * TILE_SIZE;
                let (prefix, tail) = if end == count {
                    (input_keys, None)
                } else {
                    let flat = block.append_operation(stable_hlo::reshape(input_keys, &[count], location)?)?;
                    let flat = flat.result(0)?.as_ref();
                    let prefix = block.append_operation(stable_hlo::slice(flat, &[0], &[end], &[1], location)?)?;
                    let tail = block.append_operation(stable_hlo::slice(flat, &[end], &[count], &[1], location)?)?;
                    (prefix.result(0)?.as_ref(), Some(tail.result(0)?.as_ref()))
                };

                let shape = [tile_count, TILE_SIDE, TILE_SIDE];
                let tiles = block.append_operation(stable_hlo::reshape(prefix, &shape, location)?)?;
                let mut reduced = tiles.result(0)?.as_ref();

                // Both the integer identity and the key of the floating-point identity are neutral. Alternating them
                // keeps XLA from merging consecutive reductions. Each reduction removes axis 1, leaving the tile
                // index on axis 0.
                let integer_identity =
                    build_reduction_identity_constant(self, keys.data_type, block, mlir_context, location)?;
                for initial in [identity, integer_identity] {
                    let body = build_reduce_body_region(self, keys.data_type, form, mlir_context, location)?;
                    let result =
                        block.append_operation(stable_hlo::reduce(&[reduced], &[initial], &[1], body, location)?)?;
                    reduced = result.result(0)?.as_ref();
                }

                if let Some(tail) = tail {
                    let joined = block.append_operation(stable_hlo::concatenate(&[reduced, tail], 0, location)?)?;
                    reduced = joined.result(0)?.as_ref();
                }

                (reduced, &[0][..])
            } else {
                (input_keys, axes)
            };

            let body_region = build_reduce_body_region(self, keys.data_type, form, mlir_context, location)?;
            let reduced =
                block.append_operation(stable_hlo::reduce(&[input_keys], &[identity], axes, body_region, location)?)?;
            let reduced = reduced.result(0)?.as_ref();

            let bits = convert(reduced, keys, block, mlir_context, location)?;
            let output_tensor_type = output_array_type.lower(mlir_context, location)?;
            let result = block.append_operation(stable_hlo::bitcast_convert(bits, output_tensor_type, location)?)?;
            let result = result.result(0)?.as_ref();
            if maximum {
                return Ok(result);
            }

            // The NaN key of a minimum is that of the negative quiet NaN, whose sign is cleared here.
            let is_nan = block.append_operation(stable_hlo::compare(
                result,
                result,
                stable_hlo::ComparisonDirection::NotEqual,
                stable_hlo::ComparisonType::Float,
                location,
            )?)?;
            let is_nan = is_nan.result(0)?.as_ref();
            let positive = block.append_operation(stable_hlo::abs(result, location)?)?;
            let positive = positive.result(0)?.as_ref();
            let result = block.append_operation(stable_hlo::select(is_nan, positive, result, location)?)?;
            return Ok(result.result(0)?.as_ref());
        }

        let initial_value = build_reduction_identity_constant(self, element_type, block, mlir_context, location)?;
        let body_region = build_reduce_body_region(self, element_type, form, mlir_context, location)?;
        let reduced = block.append_operation(stable_hlo::reduce(
            &[input_value],
            &[initial_value],
            axes,
            body_region,
            location,
        )?)?;
        let reduced = reduced.result(0)?.as_ref();

        if !matches!(self, ReductionKind::Mean) {
            return Ok(reduced);
        }

        // Floating-point empty means use `0 / 0`, producing NaN. Integer means retain the zero identity by clamping
        // the count, since integer division has no NaN representation.
        let mut count = 1usize;
        for axis in axes {
            match input_dimensions.get(*axis) {
                Some(MlirSize::Static(size)) => count *= size,
                _ => {
                    return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                        operation: REDUCE_OPERATION_NAME.to_string(),
                        reason: format!("`{REDUCE_OPERATION_NAME}` mean over dynamically sized axis {axis}"),
                    }));
                }
            }
        }

        let count = if element_type.is_integer() { count.max(1) } else { count };
        if !element_type.is_complex() {
            let divisor = output_array_type.lower_f64_splat(count as f64, block, location)?;
            let mean = block.append_operation(stable_hlo::divide(reduced, divisor, location)?)?;
            return Ok(mean.result(0)?.as_ref());
        }

        // Complex division by `count + 0i` would meet an infinite component with the zero imaginary component of the
        // divisor and produce NaNs, whereas dividing by the real count is componentwise.
        let part_type = output_array_type.clone().with_data_type(if element_type == DataType::C64 {
            DataType::F32
        } else {
            DataType::F64
        });

        let divisor = part_type.lower_f64_splat(count as f64, block, location)?;
        let real = block.append_operation(stable_hlo::real(reduced, location)?)?;
        let real = block.append_operation(stable_hlo::divide(real.result(0)?.as_ref(), divisor, location)?)?;
        let imaginary = block.append_operation(stable_hlo::imag(reduced, location)?)?;
        let imaginary =
            block.append_operation(stable_hlo::divide(imaginary.result(0)?.as_ref(), divisor, location)?)?;
        let mean = block.append_operation(stable_hlo::complex(
            real.result(0)?.as_ref(),
            imaginary.result(0)?.as_ref(),
            location,
        )?)?;

        Ok(mean.result(0)?.as_ref())
    }
}

impl LowerableOperation for ReduceOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, 1, ProgramError);
        check_count!("input", input_types, 1, ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        let element_type = output_types[0].data_type();

        // The reduced dimensions can be sharded when the type of the input shards one of them over an explicit mesh
        // axis, and when its mesh has an auto axis with more than one device, over which the compiler places values
        // without the type describing it.
        let shardable_sharding = input_types[0].sharding().filter(|sharding| {
            self.axes().iter().any(|axis| sharding.dimensions()[*axis].has_explicit_axis(sharding.mesh()))
                || sharding.mesh().axes().iter().any(|axis| axis.r#type() == MeshAxisType::Auto && axis.size() > 1)
        });

        let mut input_value = input_values[0];
        let mut target_platform = context.target_platform();
        if let Some(sharding) = shardable_sharding {
            // XLA can only distribute a reduction whose combiner is a single operation. The platform-independent
            // lowering reduces integer keys with such a combiner even on targets that otherwise use native extrema
            // (e.g., to fuse them into Triton kernels on CUDA).
            if has_distributable_combiner(self.kind(), element_type) {
                target_platform = None;
            } else {
                // Replicate the input along the reduced dimensions so each device can apply the full combiner
                // locally. This gathers the shards where a distributed reduction would only exchange its results.
                input_value = context.lower_replication_constraint(
                    sharding,
                    input_value,
                    self.axes(),
                    &mut context.block(),
                    context.location(),
                )?;
            }
        }

        let value = self.kind().lower(
            self.axes(),
            input_value,
            &output_types[0],
            target_platform,
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )?;

        Ok(vec![value])
    }
}

impl LowerableOperation for ArgMaxOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, 1, ProgramError);
        check_count!("input", input_types, 1, ProgramError);
        check_count!("output", output_types, 1, ProgramError);
        Ok(vec![lower_index_reduction(
            true,
            self.axis(),
            input_values[0],
            &input_types[0],
            &output_types[0],
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )?])
    }
}

impl LowerableOperation for ArgMinOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, 1, ProgramError);
        check_count!("input", input_types, 1, ProgramError);
        check_count!("output", output_types, 1, ProgramError);
        Ok(vec![lower_index_reduction(
            false,
            self.axis(),
            input_values[0],
            &input_types[0],
            &output_types[0],
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )?])
    }
}

/// Signed integer keys whose order is the IEEE total order of the values of a floating-point data type. The key of
/// a value with a clear sign bit is its bit pattern, and the key of a value with a set sign bit is that pattern with
/// every other bit flipped, so that a larger magnitude gives a smaller key. The map is its own inverse, and it places
/// negative zero directly below positive zero, the infinities beyond every finite value, and the NaNs beyond the
/// infinity of their sign.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct TotalOrderKeys {
    /// Signed integer data type that has the width of the floating-point data type.
    data_type: DataType,

    /// Largest value of [`Self::data_type`], which is also the mask of the bits that the keys of negative values flip.
    maximum: i64,

    /// Bit pattern, and therefore key, of positive infinity.
    infinity: i64,

    /// Bit pattern, and therefore key, of the positive quiet NaN without a payload.
    quiet_nan: i64,
}

impl TotalOrderKeys {
    /// Returns the [`TotalOrderKeys`] of `element_type`, or [`None`] when it is not one of the IEEE binary interchange
    /// formats that have a signed integer data type of their width.
    fn of(element_type: DataType) -> Option<Self> {
        match element_type {
            DataType::F16 => {
                Some(Self { data_type: DataType::I16, maximum: i16::MAX as i64, infinity: 0x7C00, quiet_nan: 0x7E00 })
            }
            DataType::BF16 => {
                Some(Self { data_type: DataType::I16, maximum: i16::MAX as i64, infinity: 0x7F80, quiet_nan: 0x7FC0 })
            }
            DataType::F32 => Some(Self {
                data_type: DataType::I32,
                maximum: i32::MAX as i64,
                infinity: 0x7F80_0000,
                quiet_nan: 0x7FC0_0000,
            }),
            DataType::F64 => Some(Self {
                data_type: DataType::I64,
                maximum: i64::MAX,
                infinity: 0x7FF0_0000_0000_0000,
                quiet_nan: 0x7FF8_0000_0000_0000,
            }),
            _ => None,
        }
    }
}

/// Builds a scalar constant equal to the identity element for the given reduction kind, returned as an MLIR
/// `tensor<{element_type}>` value, which serves as the `initial_values` argument of `stablehlo.reduce`.
pub(crate) fn build_reduction_identity_constant<'b, 'c: 'b, 't: 'c>(
    kind: ReductionKind,
    element_type: DataType,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let scalar_array_type = ArrayType::scalar(element_type);
    let scalar_tensor_type = scalar_array_type.lower(mlir_context, location)?;

    if element_type.is_complex() {
        let real = match kind {
            ReductionKind::Sum | ReductionKind::Mean => 0.0,
            ReductionKind::Product => 1.0,
            ReductionKind::Max => f64::NEG_INFINITY,
            ReductionKind::Min => f64::INFINITY,
            ReductionKind::LogSumExp | ReductionKind::Any | ReductionKind::All => {
                return Err(Error::Lowering(LoweringError::UnsupportedDataType {
                    data_type: element_type,
                    context: format!("{kind} reduction identity"),
                }));
            }
        };

        let part_data_type = if element_type == DataType::C64 { DataType::F32 } else { DataType::F64 };
        let part_type = ArrayType::scalar(part_data_type);
        let real_value = part_type.lower_f64_splat(real, block, location)?;

        // Products use `1 + 0i`, while lexicographic extrema need both components at the same bound.
        let imaginary_value =
            if kind == ReductionKind::Product { part_type.lower_f64_splat(0.0, block, location)? } else { real_value };
        let complex = block.append_operation(stable_hlo::complex(real_value, imaginary_value, location)?)?;
        return Ok(complex.result(0)?.as_ref());
    }

    let attribute = if let Some((minimum, maximum)) = float_reduction_identity_bounds(element_type) {
        let identity = match kind {
            ReductionKind::Sum | ReductionKind::Mean if element_type != DataType::F8E8M0FNU => 0.0,
            ReductionKind::Product => 1.0,
            ReductionKind::Max => minimum,
            ReductionKind::Min => maximum,
            ReductionKind::Sum
            | ReductionKind::Mean
            | ReductionKind::LogSumExp
            | ReductionKind::Any
            | ReductionKind::All => {
                return Err(Error::Lowering(LoweringError::UnsupportedDataType {
                    data_type: element_type,
                    context: format!("{kind} reduction identity"),
                }));
            }
        };
        element_type.lower_f64_splat_attribute(scalar_tensor_type, identity, mlir_context)?
    } else if let Some((minimum, maximum)) = integer_reduction_identity_bounds(element_type) {
        let identity = match kind {
            ReductionKind::Sum | ReductionKind::Mean => 0,
            ReductionKind::Product => 1,
            ReductionKind::Max => minimum,
            ReductionKind::Min => maximum,
            ReductionKind::LogSumExp | ReductionKind::Any | ReductionKind::All => {
                return Err(Error::Lowering(LoweringError::UnsupportedDataType {
                    data_type: element_type,
                    context: format!("{kind} reduction identity"),
                }));
            }
        };
        element_type.lower_i64_splat_attribute(scalar_tensor_type, identity, mlir_context)?
    } else {
        let identity = match (kind, element_type) {
            (ReductionKind::Max | ReductionKind::Any, DataType::Boolean) => false,
            (ReductionKind::Min | ReductionKind::All, DataType::Boolean) => true,
            _ => {
                return Err(Error::Lowering(LoweringError::UnsupportedDataType {
                    data_type: element_type,
                    context: format!("{kind} reduction identity"),
                }));
            }
        };

        // Every dense Boolean elements attribute is a dense elements attribute, so this cast cannot fail.
        mlir_context
            .dense_bool_elements_attribute(scalar_tensor_type, &[identity])?
            .cast::<DenseElementsAttributeRef>()
            .unwrap()
    };

    let result = block.append_operation(stable_hlo::constant(attribute, location)?)?;
    Ok(result.result(0)?.as_ref())
}

/// Builds a reduction body region for [`stable_hlo::reduce`] over the given scalar `element_type`. The generated region
/// has one block taking two scalar tensor arguments of `tensor<{element_type}>` and produces one scalar result through
/// the combiner matching the reduction kind. Floating-point extrema use the provided [`FloatExtremumForm`], which no
/// other combiner depends on.
pub(crate) fn build_reduce_body_region<'c, 't>(
    kind: ReductionKind,
    element_type: DataType,
    form: FloatExtremumForm,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<DetachedRegion<'c, 't>, Error> {
    let scalar_array_type = ArrayType::scalar(element_type);
    let scalar_tensor_type = scalar_array_type.lower(mlir_context, location)?;
    let block = mlir_context.block(&[(scalar_tensor_type, location), (scalar_tensor_type, location)]);
    let mut region = mlir_context.region();
    let mut block_ref = region.append_block(block)?;
    let left = block_ref.argument(0)?.as_ref();
    let right = block_ref.argument(1)?.as_ref();
    let body_value = match kind {
        ReductionKind::Sum | ReductionKind::Mean => {
            block_ref.append_operation(stable_hlo::add(left, right, location)?)?.result(0)?.as_ref()
        }
        ReductionKind::Product => lower_product_combiner(left, right, element_type, &mut block_ref, location)?,
        ReductionKind::LogSumExp => {
            return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: REDUCE_OPERATION_NAME.to_string(),
                reason: format!(
                    "`{}` with kind `{}` requires a maximum-shifted expansion instead of a scalar combiner",
                    REDUCE_OPERATION_NAME,
                    ReductionKind::LogSumExp,
                ),
            }));
        }
        ReductionKind::Max | ReductionKind::Min => {
            lower_extremum(kind == ReductionKind::Max, element_type, left, right, form, &mut block_ref, location)?
        }
        ReductionKind::Any => block_ref.append_operation(stable_hlo::or(left, right, location)?)?.result(0)?.as_ref(),
        ReductionKind::All => block_ref.append_operation(stable_hlo::and(left, right, location)?)?.result(0)?.as_ref(),
    };
    block_ref.append_operation(stable_hlo::r#return(&[body_value], location)?)?;
    Ok(region)
}

/// Lowers the scalar product combiner of a `reduce` or `cumulative` body over `element_type`. Complex operands return
/// the other operand when one of them is exactly the `1 + 0i` identity that seeds every reduction and pads every
/// window, because multiplying by it is not exact under complex arithmetic. Its zero imaginary component meets the
/// other operand's infinite components as `0 · ∞ = NaN`. This is the same rule that `ryft-core`'s reference kernels
/// apply to every product, including inputs whose elements are themselves exactly `1 + 0i`, so the two backends agree.
/// Real products multiply directly.
pub(crate) fn lower_product_combiner<'b, 'c: 'b, 't: 'c>(
    left: ValueRef<'b, 'c, 't>,
    right: ValueRef<'b, 'c, 't>,
    element_type: DataType,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let product = block.append_operation(stable_hlo::multiply(left, right, location)?)?.result(0)?.as_ref();
    if !element_type.is_complex() {
        return Ok(product);
    }

    let one = ArrayType::scalar(element_type).lower_i64_splat(1, block, location)?;
    let mut identity_masks = Vec::with_capacity(2);
    for operand in [left, right] {
        let mask = block.append_operation(stable_hlo::compare(
            operand,
            one,
            stable_hlo::ComparisonDirection::Equal,
            stable_hlo::ComparisonType::Float,
            location,
        )?)?;
        identity_masks.push(mask.result(0)?.as_ref());
    }

    let guarded = block
        .append_operation(stable_hlo::select(identity_masks[1], left, product, location)?)?
        .result(0)?
        .as_ref();
    Ok(block
        .append_operation(stable_hlo::select(identity_masks[0], right, guarded, location)?)?
        .result(0)?
        .as_ref())
}

/// Returns the `(maximum identity, minimum identity)` pair for the given floating-point data type. Formats with
/// infinities use `(-inf, +inf)`, finite signed formats use their finite bounds, and [`DataType::F8E8M0FNU`] uses its
/// smallest and largest positive powers of two. Returns `None` for non-floating-point data types.
fn float_reduction_identity_bounds(data_type: DataType) -> Option<(f64, f64)> {
    match data_type {
        DataType::BF16
        | DataType::F16
        | DataType::F32
        | DataType::F64
        | DataType::F8E3M4
        | DataType::F8E4M3
        | DataType::F8E5M2 => Some((f64::NEG_INFINITY, f64::INFINITY)),
        DataType::F4E2M1FN => Some((-6.0, 6.0)),
        DataType::F6E2M3FN => Some((-7.5, 7.5)),
        DataType::F6E3M2FN => Some((-28.0, 28.0)),
        DataType::F8E4M3FN => Some((-448.0, 448.0)),
        DataType::F8E4M3FNUZ => Some((-240.0, 240.0)),
        DataType::F8E4M3B11FNUZ => Some((-30.0, 30.0)),
        DataType::F8E5M2FNUZ => Some((-57344.0, 57344.0)),
        DataType::F8E5M3FNU => Some((0.0, 114688.0)),
        DataType::F8E8M0FNU => Some((2f64.powi(-127), 2f64.powi(127))),
        _ => None,
    }
}

/// Returns the `(minimum, maximum)` values representable by the given integer data type,
/// used as the `Max` and `Min` reduction identities. The values are raw `i64` payloads for
/// [`DataTypeLoweringExtension::lower_i64_splat_attribute`], which encodes them at the type's width and
/// signedness. [`DataType::U64`]'s maximum therefore wraps to `-1`, whose two's complement bits are exactly
/// `u64::MAX`. Returns `None` for non-integer data types.
fn integer_reduction_identity_bounds(data_type: DataType) -> Option<(i64, i64)> {
    let width = data_type.bit_width();
    if data_type.is_signed() {
        Some((i64::MIN >> (64 - width), i64::MAX >> (64 - width)))
    } else if data_type.is_unsigned() {
        Some((0, (u64::MAX >> (64 - width)) as i64))
    } else {
        None
    }
}

/// Returns whether XLA can distribute the platform-independent lowering of `kind` over `element_type`. XLA reduces
/// each shard locally and then applies an all-reduce with the same combiner. Its backends only support combiners
/// that consist of a single recognized operation. This excludes lexicographic comparisons of complex values, the
/// complex product of [`lower_product_combiner`], and floating-point extrema without [`TotalOrderKeys`]. `FP6`
/// extrema reduce the keys of `f32` values, but are conservatively treated as not distributable.
fn has_distributable_combiner(kind: ReductionKind, element_type: DataType) -> bool {
    match kind {
        ReductionKind::Product => !element_type.is_complex(),
        ReductionKind::Max | ReductionKind::Min if element_type.is_complex() => false,
        ReductionKind::Max | ReductionKind::Min if element_type.is_floating_point() => {
            TotalOrderKeys::of(element_type).is_some()
        }
        ReductionKind::Max | ReductionKind::Min | ReductionKind::Any | ReductionKind::All => true,
        ReductionKind::Sum | ReductionKind::Mean | ReductionKind::LogSumExp => {
            // The maximum in the expansion of `LogSumExp` reduces the keys of `f32` or `f64` values.
            true
        }
    }
}

/// Converts the `f32` result `value` of a reduction that [`ReductionKindLoweringExtension::lower`] widened from the
/// narrow floating-point data type of `output_array_type` back to that type. `FP4` and `FP6` formats have no infinities
/// or NaNs, so an overflowing result saturates to the largest finite magnitude and a NaN (e.g., of an empty mean)
/// becomes the largest finite value, as in the reference conversion, where a plain `stablehlo.convert` produces zero.
/// XLA's CPU compiler aborts on `FP6` constants, so the result of a reduction over a statically `empty` axis, which
/// XLA would fold into one, passes through an optimization barrier first.
fn lower_narrow_float_output<'b, 'c: 'b, 't: 'c>(
    value: ValueRef<'b, 'c, 't>,
    output_array_type: &ArrayType,
    empty: bool,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let element_type = output_array_type.data_type();
    let mut value = value;
    let maximum = match element_type {
        DataType::F4E2M1FN => Some(6.0),
        DataType::F6E2M3FN => Some(7.5),
        DataType::F6E3M2FN => Some(28.0),
        _ => None,
    };

    if let Some(maximum) = maximum {
        let float_type = output_array_type.clone().with_data_type(DataType::F32);
        let scalar_type = ArrayType::scalar(DataType::F32);
        let lower_bound = scalar_type.lower_f64_splat(-maximum, block, location)?;
        let upper_bound = scalar_type.lower_f64_splat(maximum, block, location)?;
        let clamped = block.append_operation(stable_hlo::clamp(lower_bound, value, upper_bound, location)?)?;
        let is_nan = block.append_operation(stable_hlo::compare(
            value,
            value,
            stable_hlo::ComparisonDirection::NotEqual,
            stable_hlo::ComparisonType::Float,
            location,
        )?)?;
        let maximum = float_type.lower_f64_splat(maximum, block, location)?;
        let saturated = block.append_operation(stable_hlo::select(
            is_nan.result(0)?.as_ref(),
            maximum,
            clamped.result(0)?.as_ref(),
            location,
        )?)?;
        value = saturated.result(0)?.as_ref();
    }

    if empty && matches!(element_type, DataType::F6E2M3FN | DataType::F6E3M2FN) {
        let barrier = block.append_operation(stable_hlo::optimization_barrier(&[value], location)?)?;
        value = barrier.result(0)?.as_ref();
    }

    let output_tensor_type = output_array_type.lower(mlir_context, location)?;
    let result = block.append_operation(stable_hlo::convert(value, output_tensor_type, location)?)?;
    Ok(result.result(0)?.as_ref())
}

/// Lowers an [`ArgMaxOperation`] when `maximize` is `true`, or an [`ArgMinOperation`] otherwise, along `axis` to a
/// variadic `stablehlo.reduce` over the input and a `stablehlo.iota` of its indices along `axis`, returning the reduced
/// indices. The reduction starts from the extremum identity of the input data type (i.e., the lowest value for `argmax`
/// and the highest one for `argmin`) paired with index zero. Its comparator is commutative and associative, so that the
/// result does not depend on the order in which XLA combines elements. Narrow floating-point inputs compare in `f32`,
/// into which they convert exactly, including their NaNs and signed zeros. Signed one-bit inputs use a signed byte
/// carrier, because StableHLO treats `i1` as a predicate, and the other sub-byte integer inputs and indices use byte
/// carriers too, because XLA's CPU compiler requires every input of a variadic reduction to have the same layout and
/// packs some sub-byte types.
///
/// Bounded dynamic inputs are supported as well. XLA's bounded dynamic legalizer pads every input of a variadic
/// `stablehlo.reduce` along a dynamic reduced axis with that input's own initial value, so padded positions hold the
/// extremum identity paired with index zero. Such a pair never strictly beats a live element, and it ties with live
/// elements only when every live element equals the identity, in which case index zero is the correct result. Dynamic
/// axes that are not reduced pass through the reduction unchanged.
fn lower_index_reduction<'b, 'c: 'b, 't: 'c>(
    maximize: bool,
    axis: usize,
    input_value: ValueRef<'b, 'c, 't>,
    input_type: &ArrayType,
    output_type: &ArrayType,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let (value, value_data_type) = match input_type.data_type() {
        DataType::I1 => (input_value.widen_i1_to_i8(block, location)?, DataType::I8),
        data_type @ (DataType::I2 | DataType::I4 | DataType::U2 | DataType::U4) => {
            let working_data_type = if data_type.is_signed() { DataType::I8 } else { DataType::U8 };
            let working_type = ArrayType::new(working_data_type, input_type.shape().clone());
            let converted = block.append_operation(stable_hlo::convert(
                input_value,
                working_type.lower(mlir_context, location)?,
                location,
            )?)?;
            (converted.result(0)?.as_ref(), working_data_type)
        }
        data_type if data_type.is_floating_point() && !matches!(data_type, DataType::F32 | DataType::F64) => {
            let working_type =
                ArrayType::new(DataType::F32, input_type.shape().clone()).lower(mlir_context, location)?;
            let converted = block.append_operation(stable_hlo::convert(input_value, working_type, location)?)?;
            (converted.result(0)?.as_ref(), DataType::F32)
        }
        data_type => (input_value, data_type),
    };

    let index_data_type = match output_type.data_type() {
        DataType::I1 | DataType::I2 | DataType::I4 | DataType::U1 | DataType::U2 | DataType::U4 => DataType::I8,
        data_type => data_type,
    };

    // `stablehlo.reduce` requires its inputs to share one shape, so the index iota takes the bounded dynamic type of
    // the input. It is built at the physical bound of every dynamic axis and then receives the runtime extents of the
    // input. Statically shaped inputs need no refinement.
    let index_type = ArrayType::new(index_data_type, input_type.shape().clone());
    let physical_index_tensor_type = index_type.physical_bound_type()?.lower(mlir_context, location)?;
    let indices = block.append_operation(stable_hlo::iota(physical_index_tensor_type, axis, location)?)?;
    let indices = indices.result(0)?.as_ref();
    let extent_sources = (0..index_type.rank()).map(|axis| (input_value, axis)).collect::<Vec<_>>();
    let indices = index_type.restore_dynamic_dimensions(indices, &extent_sources, block, mlir_context, location)?;
    let identity_kind = if maximize { ReductionKind::Max } else { ReductionKind::Min };
    let value_identity =
        build_reduction_identity_constant(identity_kind, value_data_type, block, mlir_context, location)?;
    let scalar_index_type = ArrayType::scalar(index_data_type);
    let index_identity = scalar_index_type.lower_i64_splat(0, block, location)?;

    // NaNs outrank ordered values, while ties between NaNs or equivalent values pick the lower index.
    // This gives the same first index even if XLA reorders the comparisons.
    let body = {
        let value_tensor_type = ArrayType::scalar(value_data_type).lower(mlir_context, location)?;
        let index_tensor_type = ArrayType::scalar(index_data_type).lower(mlir_context, location)?;
        let block = mlir_context.block(&[
            (value_tensor_type, location),
            (index_tensor_type, location),
            (value_tensor_type, location),
            (index_tensor_type, location),
        ]);
        let mut region = mlir_context.region();
        let mut block_ref = region.append_block(block)?;
        let left_value = block_ref.argument(0)?.as_ref();
        let left_index = block_ref.argument(1)?.as_ref();
        let right_value = block_ref.argument(2)?.as_ref();
        let right_index = block_ref.argument(3)?.as_ref();
        let direction = if maximize { ComparisonDirection::GreaterThan } else { ComparisonDirection::LessThan };
        let mut better = direction.lower_comparison(left_value, right_value, &mut block_ref, location)?;
        let mut equivalent =
            ComparisonDirection::Equal.lower_comparison(left_value, right_value, &mut block_ref, location)?;

        if value_data_type.is_floating_point() {
            let left_is_nan =
                ComparisonDirection::NotEqual.lower_comparison(left_value, left_value, &mut block_ref, location)?;
            let right_is_nan =
                ComparisonDirection::NotEqual.lower_comparison(right_value, right_value, &mut block_ref, location)?;
            let right_is_ordered =
                ComparisonDirection::Equal.lower_comparison(right_value, right_value, &mut block_ref, location)?;
            let nan_beats_ordered =
                block_ref.append_operation(stable_hlo::and(left_is_nan, right_is_ordered, location)?)?;
            let nan_beats_ordered = nan_beats_ordered.result(0)?.as_ref();
            let both_nan = block_ref.append_operation(stable_hlo::and(left_is_nan, right_is_nan, location)?)?;
            let both_nan = both_nan.result(0)?.as_ref();
            better = block_ref
                .append_operation(stable_hlo::or(better, nan_beats_ordered, location)?)?
                .result(0)?
                .as_ref();
            equivalent =
                block_ref.append_operation(stable_hlo::or(equivalent, both_nan, location)?)?.result(0)?.as_ref();
        }

        let lower_index =
            ComparisonDirection::LessThan.lower_comparison(left_index, right_index, &mut block_ref, location)?;
        let tie = block_ref.append_operation(stable_hlo::and(equivalent, lower_index, location)?)?;
        let tie = tie.result(0)?.as_ref();
        let pick_left = block_ref.append_operation(stable_hlo::or(better, tie, location)?)?;
        let pick_left = pick_left.result(0)?.as_ref();
        let value = block_ref.append_operation(stable_hlo::select(pick_left, left_value, right_value, location)?)?;
        let value = value.result(0)?.as_ref();
        let index = block_ref.append_operation(stable_hlo::select(pick_left, left_index, right_index, location)?)?;
        let index = index.result(0)?.as_ref();
        block_ref.append_operation(stable_hlo::r#return(&[value, index], location)?)?;
        region
    };

    let reduced = block.append_operation(stable_hlo::reduce(
        &[value, indices],
        &[value_identity, index_identity],
        &[axis],
        body,
        location,
    )?)?;

    let reduced_indices = reduced.result(1)?.as_ref();
    if index_data_type == output_type.data_type() {
        return Ok(reduced_indices);
    }

    let output_tensor_type = output_type.lower(mlir_context, location)?;
    let converted = block.append_operation(stable_hlo::convert(reduced_indices, output_tensor_type, location)?)?;
    Ok(converted.result(0)?.as_ref())
}

#[cfg(test)]
mod tests {
    use half::{bf16, f16};
    use indoc::indoc;
    use num_complex::Complex;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArgMax, ArgMin, Array as CoreArray, ArrayOperation, ArrayOperations, BroadcastLike, ConvertElementType,
        ConvertElementTypeOperation, Cumulative, DeviceMesh, Dimension, DimensionBounds, DimensionVariable, Div,
        DomainTracer, Exp, Instruction, LogicalMesh, MeshAxis, Placeholder, ProgramError, ProjectedContext, Reduce,
        Shape, Sharding, ShardingDimension, Sub, UnreducedKind, composite,
    };
    use ryft_mlir::Location;

    use crate::lowering::tests::{
        MixedValue, ProgramBuilder, UnreducedApplication, UnreducedInput, dynamic_dimension, execute_mixed_program,
        lower_unreduced_application, lowered_unary_module, test_matrix_type, test_vector_type, unproject_plain_program,
    };
    use crate::sessions::tests::{domain_mesh, read_first_shard, replicated_vector_type, two_device_mesh};
    use crate::tests::{cpu_client, execution_client, replicated_array, values_from_bytes, values_to_bytes};
    use crate::{
        Array, ArrayConstant, CompilationOptions, CompiledFunction, LoweringOptions, ProgramLoweringExtension, Session,
        compile,
    };

    use super::*;

    /// Renders a one-instruction reduction over an input with the given data type and dimensions.
    fn lowered_reduce_module(
        data_type: DataType,
        kind: ReductionKind,
        axes: Vec<usize>,
        dimensions: Vec<usize>,
    ) -> Result<String, Error> {
        lowered_unary_module(ArrayOperation::Reduce(ReduceOperation::new(axes, kind)), data_type, dimensions)
    }

    #[test]
    fn test_reduction_kind_lower() -> Result<(), Error> {
        // `Mean` divides the sum by the static count of the reduced elements. The operations are rendered outside any
        // function, so their detached inputs print as unknown SSA values.
        let context = MlirContext::new();
        let location = context.unknown_location();
        let input_type = test_matrix_type(2, 3).lower(&context, location)?;
        let block = context.block(&[(input_type, location)]);
        let input = block.argument(0)?.as_ref();
        let output_type = test_vector_type(3);
        let mut block_ref = block.as_ref();
        let location = location.as_ref();
        let sum = ReductionKind::Sum.lower(&[0], input, &output_type, None, &mut block_ref, &context, location);
        let mean = ReductionKind::Mean.lower(&[0], input, &output_type, None, &mut block_ref, &context, location);
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(sum?, operations[1].result(0)?.as_ref());
        assert_eq!(mean?, operations[6].result(0)?.as_ref());
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                "%cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>",
                "%0 = stablehlo.reduce(<<UNKNOWN SSA VALUE>> init: <<UNKNOWN SSA VALUE>>) applies stablehlo.add across dimensions = [0] : (tensor<2x3xf32>, tensor<f32>) -> tensor<3xf32>",
                "%cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>",
                "%0 = stablehlo.reduce(<<UNKNOWN SSA VALUE>> init: <<UNKNOWN SSA VALUE>>) applies stablehlo.add across dimensions = [0] : (tensor<2x3xf32>, tensor<f32>) -> tensor<3xf32>",
                "%cst = stablehlo.constant dense<2.000000e+00> : tensor<f32>",
                "%0 = stablehlo.broadcast_in_dim <<UNKNOWN SSA VALUE>>, dims = [] : (tensor<f32>) -> tensor<3xf32>",
                "%0 = stablehlo.divide <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>> : tensor<3xf32>",
            ],
        );
        Ok(())
    }

    #[test]
    fn test_reduction_kind_lower_carriers_with_dynamic_extents() -> Result<(), Error> {
        // Reduces a narrow conversion of an `f64` input with a dynamic number of rows along `axis`, once per case,
        // and returns the results as `f64` arrays. Three of the four rows of the allocation are live.
        let reduce = |axis: usize, cases: &[(DataType, ReductionKind)]| -> Result<Vec<MixedValue>, Error> {
            let shape = Shape::new(vec![dynamic_dimension("rows", Some(5)), Dimension::Static(2)]);
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(ArrayType::new(DataType::F64, shape));
            let mut outputs = Vec::new();
            for (data_type, kind) in cases {
                let narrow = builder.add_instruction(
                    ConvertElementTypeOperation::new(*data_type, false),
                    Vec::new(),
                    vec![input],
                    None,
                )?[0];
                let reduced = builder.add_instruction(
                    ArrayOperation::Reduce(ReduceOperation::new(vec![axis], *kind)),
                    Vec::new(),
                    vec![narrow],
                    None,
                )?[0];
                outputs.push(
                    builder.add_instruction(
                        ConvertElementTypeOperation::new(DataType::F64, false),
                        Vec::new(),
                        vec![reduced],
                        None,
                    )?[0],
                );
            }
            let program =
                unproject_plain_program(builder.build(outputs, vec![Placeholder], vec![Placeholder; cases.len()])?);
            let input = MixedValue::Array(vec![1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 7.0, 7.0], vec![4, 2]);
            execute_mixed_program(execution_client(), &program, &[input], &[3], None)
        };

        // The `f32` carrier of narrow floating-point formats and the `u8` carrier of one-bit integers keep the bounds
        // of a dynamic reduced axis, so the padded row of the allocation never reaches the result. The one-bit sums
        // are the parities of the live rows, which the disjunction of the predicate carrier would not give.
        assert_eq!(
            reduce(
                0,
                &[
                    (DataType::BF16, ReductionKind::Sum),
                    (DataType::F6E2M3FN, ReductionKind::Max),
                    (DataType::U1, ReductionKind::Sum),
                ],
            )?,
            vec![
                MixedValue::Array(vec![3.0, 2.0], vec![2]),
                MixedValue::Array(vec![1.0, 1.0], vec![2]),
                MixedValue::Array(vec![1.0, 0.0], vec![2]),
            ],
        );

        // A dynamic axis that is kept passes through the carriers, the saturation of `FP4` results, and the division of
        // a mean with its runtime extent, which every output reports after the arrays.
        assert_eq!(
            reduce(
                1,
                &[
                    (DataType::F4E2M1FN, ReductionKind::Sum),
                    (DataType::F4E2M1FN, ReductionKind::Mean),
                    (DataType::F32, ReductionKind::Mean),
                    (DataType::U1, ReductionKind::Sum),
                ],
            )?,
            vec![
                MixedValue::Array(vec![1.0, 2.0, 2.0], vec![3]),
                MixedValue::Array(vec![0.5, 1.0, 1.0], vec![3]),
                MixedValue::Array(vec![0.5, 1.0, 1.0], vec![3]),
                MixedValue::Array(vec![1.0, 0.0, 0.0], vec![3]),
                MixedValue::Dimension(3),
                MixedValue::Dimension(3),
                MixedValue::Dimension(3),
                MixedValue::Dimension(3),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Dyadic inputs keep every floating-point result exact, including the division by the count of `Mean`.
        let input =
            replicated_array(&session, &mesh, DataType::F32, &[4], &values_to_bytes(&[0.5f32, 1.25, 2.0, 3.75]));
        let read = |kind: ReductionKind| -> Result<Vec<f32>, Error> {
            Ok(input.reduce(&[0], kind)?.copy_to_host()?.elements::<f32>()?)
        };
        assert_eq!(read(ReductionKind::Sum)?, vec![7.5]);
        assert_eq!(read(ReductionKind::Mean)?, vec![1.875]);
        assert_eq!(read(ReductionKind::Max)?, vec![3.75]);
        assert_eq!(read(ReductionKind::Min)?, vec![0.5]);

        // Integer `Mean` divides with truncation.
        let input = replicated_array(&session, &mesh, DataType::I32, &[4], &values_to_bytes(&[5i32, -2, 7, 0]));
        let read = |kind: ReductionKind| -> Result<Vec<i32>, Error> {
            Ok(input.reduce(&[0], kind)?.copy_to_host()?.elements::<i32>()?)
        };
        assert_eq!(read(ReductionKind::Sum)?, vec![10]);
        assert_eq!(read(ReductionKind::Mean)?, vec![2]);
        assert_eq!(read(ReductionKind::Max)?, vec![7]);
        assert_eq!(read(ReductionKind::Min)?, vec![-2]);
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_bf16_sum() -> Result<(), Error> {
        assert_eq!(
            lowered_reduce_module(DataType::BF16, ReductionKind::Sum, vec![0], vec![2, 3])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2x3xbf16>) -> tensor<3xbf16> {
                    %0 = stablehlo.convert %arg0 : (tensor<2x3xbf16>) -> tensor<2x3xf32>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %1 = stablehlo.reduce(%0 init: %cst) applies stablehlo.add across dimensions = [0] : (tensor<2x3xf32>, tensor<f32>) -> tensor<3xf32>
                    %2 = stablehlo.convert %1 : (tensor<3xf32>) -> tensor<3xbf16>
                    return %2 : tensor<3xbf16>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_f8e4m3fn_sum() -> Result<(), Error> {
        assert_eq!(
            lowered_reduce_module(DataType::F8E4M3FN, ReductionKind::Sum, vec![0], vec![4])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf8E4M3FN>) -> tensor<f8E4M3FN> {
                    %0 = stablehlo.convert %arg0 : (tensor<4xf8E4M3FN>) -> tensor<4xf32>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %1 = stablehlo.reduce(%0 init: %cst) applies stablehlo.add across dimensions = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
                    %2 = stablehlo.convert %1 : (tensor<f32>) -> tensor<f8E4M3FN>
                    return %2 : tensor<f8E4M3FN>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_i64_sum() -> Result<(), Error> {
        assert_eq!(
            lowered_reduce_module(DataType::I64, ReductionKind::Sum, vec![0], vec![4])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xi64>) -> tensor<i64> {
                    %c = stablehlo.constant dense<0> : tensor<i64>
                    %0 = stablehlo.reduce(%arg0 init: %c) applies stablehlo.add across dimensions = [0] : (tensor<4xi64>, tensor<i64>) -> tensor<i64>
                    return %0 : tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_bf16_product() -> Result<(), Error> {
        assert_eq!(
            lowered_reduce_module(DataType::BF16, ReductionKind::Product, vec![0], vec![2, 3])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2x3xbf16>) -> tensor<3xbf16> {
                    %0 = stablehlo.convert %arg0 : (tensor<2x3xbf16>) -> tensor<2x3xf32>
                    %cst = stablehlo.constant dense<1.000000e+00> : tensor<f32>
                    %1 = stablehlo.reduce(%0 init: %cst) applies stablehlo.multiply across dimensions = [0] : (tensor<2x3xf32>, tensor<f32>) -> tensor<3xf32>
                    %2 = stablehlo.convert %1 : (tensor<3xf32>) -> tensor<3xbf16>
                    return %2 : tensor<3xbf16>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_i64_product() -> Result<(), Error> {
        assert_eq!(
            lowered_reduce_module(DataType::I64, ReductionKind::Product, vec![0], vec![4])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xi64>) -> tensor<i64> {
                    %c = stablehlo.constant dense<1> : tensor<i64>
                    %0 = stablehlo.reduce(%arg0 init: %c) applies stablehlo.multiply across dimensions = [0] : (tensor<4xi64>, tensor<i64>) -> tensor<i64>
                    return %0 : tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_product_with_zero_factors() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let engine = Session::builder().client(client).build()?;
        let input_type = replicated_vector_type(&mesh, 3);
        // The traced closure cannot return errors, so a failed operation panics the test.
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            |value| value.reduce_product(&[0]).unwrap(),
            input_type.clone(),
            &engine,
            CompilationOptions::new(mesh.clone()),
        )?;
        let gradient = compiled.gradient(&engine)?;

        // A zero factor retains the product of the other factors in its derivative, while two zeros erase every term.
        for (values, expected, expected_gradient) in [
            ([2f32, 3., 4.], 24., vec![12., 8., 6.]),
            ([0f32, 3., 4.], 0., vec![12., 0., 0.]),
            ([0f32, 0., 4.], 0., vec![0., 0., 0.]),
        ] {
            let input =
                Array::from_host_buffer(&engine, input_type.clone(), mesh.clone(), None, values_to_bytes(&values))?;
            let output = compiled.executable().execute(&engine, input.clone())?;
            assert_eq!(read_first_shard::<f32>(client, &output), vec![expected]);
            let output = gradient.executable().execute(&engine, input)?;
            assert_eq!(read_first_shard::<f32>(client, &output), expected_gradient);
        }
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_product_sharded_gradient() -> Result<(), Error> {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let engine = Session::builder().client(client).build()?;
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])])?;
        let input_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding)?;

        // The traced closure cannot return errors, so a failed operation panics the test.
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            |value| value.reduce_product(&[0]).unwrap(),
            input_type.clone(),
            &engine,
            CompilationOptions::new(mesh.clone()),
        )?;
        let gradient = compiled.gradient(&engine)?;

        // Each input cotangent depends on factors held by the other device, including the sole zero's cotangent.
        for (values, expected) in
            [([2f32, 3., 4., 5.], vec![60f32, 40., 30., 24.]), ([0f32, 3., 4., 5.], vec![60f32, 0., 0., 0.])]
        {
            let input =
                Array::from_host_buffer(&engine, input_type.clone(), mesh.clone(), None, values_to_bytes(&values))?;
            let output = gradient.executable().execute(&engine, input)?;
            assert_eq!(Some(output.sharding()), input_type.sharding());
            assert_eq!(output.copy_to_host()?.elements::<f32>()?, expected);
        }
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_bf16_mean() -> Result<(), Error> {
        assert_eq!(
            lowered_reduce_module(DataType::BF16, ReductionKind::Mean, vec![1], vec![2, 3])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2x3xbf16>) -> tensor<2xbf16> {
                    %0 = stablehlo.convert %arg0 : (tensor<2x3xbf16>) -> tensor<2x3xf32>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %1 = stablehlo.reduce(%0 init: %cst) applies stablehlo.add across dimensions = [1] : (tensor<2x3xf32>, tensor<f32>) -> tensor<2xf32>
                    %cst_0 = stablehlo.constant dense<3.000000e+00> : tensor<f32>
                    %2 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<2xf32>
                    %3 = stablehlo.divide %1, %2 : tensor<2xf32>
                    %4 = stablehlo.convert %3 : (tensor<2xf32>) -> tensor<2xbf16>
                    return %4 : tensor<2xbf16>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_full_mean_without_broadcast() -> Result<(), Error> {
        assert_eq!(
            lowered_reduce_module(DataType::F32, ReductionKind::Mean, vec![0], vec![4])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<f32> {
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %0 = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.add across dimensions = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
                    %cst_0 = stablehlo.constant dense<4.000000e+00> : tensor<f32>
                    %1 = stablehlo.divide %0, %cst_0 : tensor<f32>
                    return %1 : tensor<f32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_i32_mean_with_integer_division() -> Result<(), Error> {
        assert_eq!(
            lowered_reduce_module(DataType::I32, ReductionKind::Mean, vec![1], vec![2, 3])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2x3xi32>) -> tensor<2xi32> {
                    %c = stablehlo.constant dense<0> : tensor<i32>
                    %0 = stablehlo.reduce(%arg0 init: %c) applies stablehlo.add across dimensions = [1] : (tensor<2x3xi32>, tensor<i32>) -> tensor<2xi32>
                    %c_0 = stablehlo.constant dense<3> : tensor<i32>
                    %1 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<i32>) -> tensor<2xi32>
                    %2 = stablehlo.divide %0, %1 : tensor<2xi32>
                    return %2 : tensor<2xi32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_empty_mean() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let engine = Session::builder().client(client).build()?;
        let input_type = replicated_vector_type(&mesh, 0);
        // The traced closure cannot return errors, so a failed operation panics the test.
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            |value| value.reduce(&[0], ReductionKind::Mean).unwrap(),
            input_type.clone(),
            &engine,
            CompilationOptions::new(mesh.clone()),
        )?;
        let input = Array::from_host_buffer(&engine, input_type, mesh, None, [])?;
        let output = compiled.executable().execute(&engine, input)?;
        assert!(read_first_shard::<f32>(client, &output)[0].is_nan());
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_narrow_floating_point_accumulation() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let engine = Session::builder().client(client).build()?;

        // Product retains the small growth of each factor, and the larger mean also needs a widened divisor. Read the
        // `F16` result directly so XLA cannot retain excess precision across a following conversion.
        for (kind, count, input, expected) in [
            (ReductionKind::Sum, 4096, 1f32, 4096f32),
            (ReductionKind::Product, 4096, 1.000_976_6_f32, 54.5f32),
            (ReductionKind::Mean, 4096, 1f32, 1f32),
            (ReductionKind::Mean, 70000, 1f32, 1f32),
            (ReductionKind::LogSumExp, 4096, 0f32, 8.3203125f32),
        ] {
            let input_type = replicated_vector_type(&mesh, count);
            // The traced closure cannot return errors, so a failed operation panics the test.
            let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
                |value| value.convert_element_type(DataType::F16).unwrap().reduce(&[0], kind).unwrap(),
                input_type.clone(),
                &engine,
                CompilationOptions::new(mesh.clone()),
            )?;
            let input =
                Array::from_host_buffer(&engine, input_type, mesh.clone(), None, values_to_bytes(&vec![input; count]))?;
            let output = compiled.executable().execute(&engine, input)?;
            assert_eq!(output.copy_to_host()?.elements::<f16>()?, vec![f16::from_f32(expected)]);
        }
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_fp4_and_fp6_match_reference_backend() -> Result<(), Error> {
        // `FP4` and `FP6` formats have no infinities or NaNs, so sums and products that overflow saturate, and the NaN
        // of an empty mean becomes the largest finite value. `FP6` extrema compute in `f32`, because XLA's CPU compiler
        // aborts on `FP6` constants, including the one that it would fold an empty reduction into.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Each format lists the encodings of its largest finite value, its negation, one, and negative zero.
        for (data_type, maximum, minimum, one, negative_zero) in [
            (DataType::F4E2M1FN, 0x07u8, 0x0f, 0x02, 0x08),
            (DataType::F6E2M3FN, 0x1f, 0x3f, 0x08, 0x20),
            (DataType::F6E3M2FN, 0x1f, 0x3f, 0x0c, 0x20),
        ] {
            let rows = vec![maximum, maximum, maximum, minimum, one, negative_zero, negative_zero, negative_zero];
            for (dimensions, bytes) in [([4, 2], rows), ([1, 0], Vec::new())] {
                let input = replicated_array(&session, &mesh, data_type, &dimensions, &bytes);
                let reference = CoreArray::from_logical_bytes(ArrayType::new_static(data_type, dimensions), &bytes)?;
                for kind in [
                    ReductionKind::Sum,
                    ReductionKind::Product,
                    ReductionKind::Mean,
                    ReductionKind::Max,
                    ReductionKind::Min,
                ] {
                    assert_eq!(
                        input.reduce(&[1], kind)?.copy_to_host_bytes()?,
                        reference.reduce(&[1], kind)?.logical_bytes(),
                        "{kind} over {data_type} with dimensions {dimensions:?}",
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_one_bit_integers_match_reference_backend() -> Result<(), Error> {
        // One-bit integers share the `i1` carrier of Booleans, but their sums wrap to the parity of their set bits,
        // and the set bit of a signed one-bit integer is `-1`, which reverses the order of its extrema. The rows of the
        // input have three, two, one, and no set bits. A mean over three elements divides by the count wrapped to the
        // data type, which is `1` for `u1` and `-1` for `i1`, whose division of `-1` overflows in the reference.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let bits = [1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0];
        let extrema_and_arithmetic =
            [ReductionKind::Sum, ReductionKind::Product, ReductionKind::Max, ReductionKind::Min];
        for (data_type, kinds) in [
            (DataType::I1, extrema_and_arithmetic.to_vec()),
            (DataType::U1, [extrema_and_arithmetic.as_slice(), &[ReductionKind::Mean]].concat()),
        ] {
            let input = replicated_array(&session, &mesh, data_type, &[4, 3], &bits);
            let reference = CoreArray::from_logical_bytes(ArrayType::new_static(data_type, [4, 3]), &bits)?;
            for kind in kinds {
                let output = input.reduce(&[1], kind)?;
                assert_eq!(output.data_type(), data_type);
                assert_eq!(
                    output.copy_to_host_bytes()?,
                    reference.reduce(&[1], kind)?.logical_bytes(),
                    "{kind} over {data_type}",
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_log_sum_exp() -> Result<(), Error> {
        // The expansion reduces the maximum over total order keys with the key of `-inf` as its identity, replaces
        // a nonfinite maximum with zero so that an all-`-inf` or empty slice shifts by zero instead of computing
        // `-inf - -inf`, broadcasts the safe maximum back over the reduced axis, and adds it to the logarithm of
        // the shifted exponential sum.
        assert_eq!(
            lowered_unary_module(
                ArrayOperation::Reduce(ReduceOperation::new(vec![1], ReductionKind::LogSumExp)),
                DataType::F32,
                vec![2, 3],
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x3xf32>) -> tensor<2xf32> {
                    %0 = stablehlo.bitcast_convert %arg0 : (tensor<2x3xf32>) -> tensor<2x3xi32>
                    %c = stablehlo.constant dense<0> : tensor<i32>
                    %1 = stablehlo.clamp %c, %0, %c : (tensor<i32>, tensor<2x3xi32>, tensor<i32>) -> tensor<2x3xi32>
                    %c_0 = stablehlo.constant dense<2147483647> : tensor<i32>
                    %2 = stablehlo.clamp %c_0, %0, %c_0 : (tensor<i32>, tensor<2x3xi32>, tensor<i32>) -> tensor<2x3xi32>
                    %3 = stablehlo.compare LT, %0, %1, SIGNED : (tensor<2x3xi32>, tensor<2x3xi32>) -> tensor<2x3xi1>
                    %4 = stablehlo.xor %0, %2 : tensor<2x3xi32>
                    %5 = stablehlo.select %3, %4, %0 : tensor<2x3xi1>, tensor<2x3xi32>
                    %6 = stablehlo.compare NE, %arg0, %arg0, FLOAT : \
                      (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xi1>
                    %c_1 = stablehlo.constant dense<2143289344> : tensor<i32>
                    %7 = stablehlo.clamp %c_1, %5, %c_1 : (tensor<i32>, tensor<2x3xi32>, tensor<i32>) -> tensor<2x3xi32>
                    %8 = stablehlo.select %6, %7, %5 : tensor<2x3xi1>, tensor<2x3xi32>
                    %c_2 = stablehlo.constant dense<-2139095041> : tensor<i32>
                    %9 = stablehlo.reduce(%8 init: %c_2) applies stablehlo.maximum across dimensions = [1] : \
                      (tensor<2x3xi32>, tensor<i32>) -> tensor<2xi32>
                    %c_3 = stablehlo.constant dense<0> : tensor<i32>
                    %10 = stablehlo.clamp %c_3, %9, %c_3 : (tensor<i32>, tensor<2xi32>, tensor<i32>) -> tensor<2xi32>
                    %c_4 = stablehlo.constant dense<2147483647> : tensor<i32>
                    %11 = stablehlo.clamp %c_4, %9, %c_4 : (tensor<i32>, tensor<2xi32>, tensor<i32>) -> tensor<2xi32>
                    %12 = stablehlo.compare LT, %9, %10, SIGNED : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi1>
                    %13 = stablehlo.xor %9, %11 : tensor<2xi32>
                    %14 = stablehlo.select %12, %13, %9 : tensor<2xi1>, tensor<2xi32>
                    %15 = stablehlo.bitcast_convert %14 : (tensor<2xi32>) -> tensor<2xf32>
                    %16 = stablehlo.is_finite %15 : (tensor<2xf32>) -> tensor<2xi1>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %17 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<2xf32>
                    %18 = stablehlo.select %16, %15, %17 : tensor<2xi1>, tensor<2xf32>
                    %19 = stablehlo.broadcast_in_dim %18, dims = [0] : (tensor<2xf32>) -> tensor<2x3xf32>
                    %20 = stablehlo.subtract %arg0, %19 : tensor<2x3xf32>
                    %21 = stablehlo.exponential %20 : tensor<2x3xf32>
                    %cst_5 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %22 = stablehlo.reduce(%21 init: %cst_5) applies stablehlo.add across dimensions = [1] : \
                      (tensor<2x3xf32>, tensor<f32>) -> tensor<2xf32>
                    %23 = stablehlo.log %22 : tensor<2xf32>
                    %24 = stablehlo.add %23, %18 : tensor<2xf32>
                    return %24 : tensor<2xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_log_sum_exp_requires_negative_infinity() -> Result<(), Error> {
        // A valid pairwise identity is insufficient for padding that is shifted by the maximum, including in unchecked
        // programs.
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new_static(DataType::F8E4M3FN, [4]));
        let output = builder.add_variable(ArrayType::scalar(DataType::F8E4M3FN));
        builder.add_instruction_unchecked(Instruction::new(
            ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::LogSumExp)),
            vec![input],
            vec![output],
            Vec::new(),
        ));
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        assert!(matches!(
            unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new().without_pruning()),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                if reason == "`reduce` with kind `log_sum_exp` requires a format with negative infinity but got \
                              `f8e4m3fn`",
        ));
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_log_sum_exp_gradient() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let engine = Session::builder().client(client).build()?;
        let input_type = ArrayType::new_static(DataType::F64, [2])
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))?;

        // The traced closure cannot return errors, so a failed operation panics the test.
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            |value| value.reduce_log_sum_exp(&[0]).unwrap(),
            input_type.clone(),
            &engine,
            CompilationOptions::new(mesh.clone()),
        )?;
        let gradient = compiled.gradient(&engine)?;

        // Rounding the primal output at a large offset must not erase the derivative's normalization.
        let input = Array::from_host_buffer(
            &engine,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes(&[1e20f64, 1e20]),
        )?;
        let output = gradient.executable().execute(&engine, input)?;
        assert_eq!(read_first_shard::<f32>(client, &output.convert_element_type(DataType::F32)?), vec![0.5, 0.5]);

        // The compiled guard for finite shifts must retain the undefined weight at an infinite input.
        let input = Array::from_host_buffer(&engine, input_type, mesh, None, values_to_bytes(&[f64::INFINITY, 0.]))?;
        let output = gradient.executable().execute(&engine, input)?;
        let values = read_first_shard::<f32>(client, &output.convert_element_type(DataType::F32)?);
        assert!(values[0].is_nan());
        assert_eq!(values[1], 0.);
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_log_sum_exp_narrow_jvp() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let engine = Session::builder().client(client).build()?;
        let input_type = ArrayType::new_static(DataType::F16, [65536])
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))?;

        // The traced closure cannot return errors, so a failed operation panics the test.
        let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
            |value| value.reduce_log_sum_exp(&[0]).unwrap(),
            input_type.clone(),
            &engine,
            CompilationOptions::new(mesh.clone()),
        )?;
        let differentiated = compiled.jvp(&engine)?;

        // The normalization count exceeds the largest finite `f16`, so derivative intermediates must stay widened.
        let input = Array::from_host_buffer(&engine, input_type, mesh, None, values_to_bytes(&vec![0x3c00u16; 65536]))?;
        let (_, tangent) = differentiated.executable().execute(&engine, (input.clone(), input))?;
        assert_eq!(read_first_shard::<f32>(client, &tangent.convert_element_type(DataType::F32)?), vec![1.]);
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_log_sum_exp_complex() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Complex inputs are shifted by the maximum of their real components, and `-∞ + 0i` padding contributes
        // a zero exponential. XLA's complex exponential and logarithm round differently from the host's.
        let first = Complex::new(1f32, 0.5);
        let second = Complex::new(3f32, -2.0);
        let shift = Complex::new(3f32, 0.0);
        let input = replicated_array(
            &session,
            &mesh,
            DataType::C64,
            &[3],
            values_to_bytes(&[first, second, Complex::new(f32::NEG_INFINITY, 0.0)]).as_slice(),
        );
        let output = input.reduce_log_sum_exp(&[0])?;
        let output = values_from_bytes::<Complex<f32>>(&output.copy_to_host_bytes()?);
        let expected = ((first - shift).exp() + (second - shift).exp()).ln() + shift;
        assert_eq!(output.len(), 1);
        assert!((output[0] - expected).norm() < 1e-5, "{} vs {expected}", output[0]);

        // Even without reduced axes, the principal logarithm wraps phases outside its branch.
        let input = replicated_array(
            &session,
            &mesh,
            DataType::C64,
            &[2],
            values_to_bytes(&[Complex::new(1f32, 4.0), Complex::new(2f32, -4.0)]).as_slice(),
        );
        let output = input.reduce_log_sum_exp(&[])?;
        let output = values_from_bytes::<Complex<f32>>(&output.copy_to_host_bytes()?);
        let expected = [
            Complex::new(1f32, 4.0 - 2.0 * std::f32::consts::PI),
            Complex::new(2f32, -4.0 + 2.0 * std::f32::consts::PI),
        ];
        assert_eq!(output.len(), expected.len());
        for (actual, expected) in output.into_iter().zip(expected) {
            assert!((actual - expected).norm() < 1e-5, "{actual} vs {expected}");
        }
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_extrema() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Boolean extrema use the `false` and `true` identities, including when the reduced axis is empty.
        let empty_booleans = replicated_array(&session, &mesh, DataType::Boolean, &[0], &[]);
        assert_eq!(empty_booleans.reduce(&[0], ReductionKind::Max)?.copy_to_host_bytes()?, vec![0]);
        assert_eq!(empty_booleans.reduce(&[0], ReductionKind::Min)?.copy_to_host_bytes()?, vec![1]);

        // Floating-point extrema propagate NaNs and order negative zero below positive zero.
        let nan = replicated_array(&session, &mesh, DataType::F32, &[2], &values_to_bytes(&[1f32, f32::NAN]));
        let maximum = nan.reduce(&[0], ReductionKind::Max)?.copy_to_host()?.elements::<f32>()?;
        assert_eq!(maximum.len(), 1);
        assert!(maximum[0].is_nan(), "{maximum:?}");
        let zeros = replicated_array(&session, &mesh, DataType::F32, &[2], &values_to_bytes(&[-0f32, 0.0]));
        assert_eq!(zeros.reduce(&[0], ReductionKind::Max)?.copy_to_host_bytes()?, 0f32.to_ne_bytes());
        assert_eq!(zeros.reduce(&[0], ReductionKind::Min)?.copy_to_host_bytes()?, (-0f32).to_ne_bytes());

        // The order of the zeros does not matter, and extrema of equal zeros keep their sign.
        for (zeros, maximum, minimum) in
            [([0f32, -0.0], 0f32, -0f32), ([-0.0, -0.0], -0.0, -0.0), ([0.0, 0.0], 0.0, 0.0)]
        {
            let zeros = replicated_array(&session, &mesh, DataType::F32, &[2], &values_to_bytes(&zeros));
            assert_eq!(zeros.reduce(&[0], ReductionKind::Max)?.copy_to_host_bytes()?, maximum.to_ne_bytes());
            assert_eq!(zeros.reduce(&[0], ReductionKind::Min)?.copy_to_host_bytes()?, minimum.to_ne_bytes());
        }

        // Narrower floating-point types order their signed zeros in the same way.
        let zeros =
            replicated_array(&session, &mesh, DataType::BF16, &[2], &values_to_bytes(&[bf16::NEG_ZERO, bf16::ZERO]));
        assert_eq!(zeros.reduce(&[0], ReductionKind::Max)?.copy_to_host_bytes()?, bf16::ZERO.to_bits().to_ne_bytes());
        assert_eq!(
            zeros.reduce(&[0], ReductionKind::Min)?.copy_to_host_bytes()?,
            bf16::NEG_ZERO.to_bits().to_ne_bytes(),
        );
        let zeros =
            replicated_array(&session, &mesh, DataType::F16, &[2], &values_to_bytes(&[f16::NEG_ZERO, f16::ZERO]));
        assert_eq!(zeros.reduce(&[0], ReductionKind::Max)?.copy_to_host_bytes()?, f16::ZERO.to_bits().to_ne_bytes());
        assert_eq!(
            zeros.reduce(&[0], ReductionKind::Min)?.copy_to_host_bytes()?,
            f16::NEG_ZERO.to_bits().to_ne_bytes(),
        );

        // A dimension that an explicit mesh axis shards reduces total order keys for every target, including the ones
        // whose form is otherwise native, with the same NaN propagation and order of the signed zeros.
        let explicit_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit)?])?;
        let device_mesh = DeviceMesh::new(explicit_mesh.clone(), mesh.devices().to_vec())?;
        let sharded = |data_type: DataType, bytes: Vec<u8>| -> Result<Array, Error> {
            let sharding = Sharding::new(explicit_mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
            let r#type = ArrayType::new_static(data_type, [4]).with_sharding(sharding)?;
            Array::from_host_buffer(&session, r#type, device_mesh.clone(), None, bytes)
        };
        let reduce = |input: &Array, kind: ReductionKind| -> Result<Vec<u8>, Error> {
            Ok(input.reduce(&[0], kind)?.copy_to_host_bytes()?)
        };
        let floats = sharded(DataType::F32, values_to_bytes(&[-0f32, -1.0, 0.0, -2.0]))?;
        assert_eq!(reduce(&floats, ReductionKind::Max)?, 0f32.to_ne_bytes());
        assert_eq!(reduce(&floats, ReductionKind::Min)?, (-2f32).to_ne_bytes());
        let floats = sharded(DataType::F32, values_to_bytes(&[0f32, 1.0, -0.0, f32::NAN]))?;
        assert_eq!(reduce(&floats, ReductionKind::Max)?, f32::NAN.to_ne_bytes());
        assert_eq!(reduce(&floats, ReductionKind::Min)?, f32::NAN.to_ne_bytes());
        let doubles = sharded(DataType::F64, values_to_bytes(&[0f64, -0.0, 1.0, -1.0]))?;
        assert_eq!(reduce(&doubles, ReductionKind::Max)?, 1f64.to_ne_bytes());
        let halves = [f16::ZERO, f16::NEG_ZERO, f16::from_f32(1.0), f16::from_f32(2.0)];
        let halves = sharded(DataType::F16, values_to_bytes(&halves))?;
        assert_eq!(reduce(&halves, ReductionKind::Min)?, f16::NEG_ZERO.to_bits().to_ne_bytes());
        let brains = [bf16::NEG_ZERO, bf16::from_f32(-1.0), bf16::ZERO, bf16::from_f32(-2.0)];
        let brains = sharded(DataType::BF16, values_to_bytes(&brains))?;
        assert_eq!(reduce(&brains, ReductionKind::Max)?, bf16::ZERO.to_bits().to_ne_bytes());
        let logits = sharded(DataType::F32, values_to_bytes(&[1f32.ln(), 2f32.ln(), 5f32.ln(), 8f32.ln()]))?;
        let total = values_from_bytes::<f32>(&reduce(&logits, ReductionKind::LogSumExp)?);
        assert!((total[0] - 16f32.ln()).abs() < 1e-6, "{total:?}");

        // The sign of an `f8e4m3fn` zero is its most significant bit.
        let zeros = replicated_array(&session, &mesh, DataType::F8E4M3FN, &[2], &[0x80, 0x00]);
        assert_eq!(zeros.reduce(&[0], ReductionKind::Max)?.copy_to_host_bytes()?, vec![0x00]);
        assert_eq!(zeros.reduce(&[0], ReductionKind::Min)?.copy_to_host_bytes()?, vec![0x80]);

        // Complex extrema compare `(real, imaginary)` lexicographically, and their identity has negative infinite
        // components.
        let complex = replicated_array(
            &session,
            &mesh,
            DataType::C64,
            &[3],
            &values_to_bytes(&[Complex::new(1f32, 5.0), Complex::new(2.0, -3.0), Complex::new(2.0, 4.0)]),
        );
        let read = |array: Array| -> Result<Vec<Complex<f32>>, Error> {
            Ok(values_from_bytes::<Complex<f32>>(&array.copy_to_host_bytes()?))
        };
        assert_eq!(read(complex.reduce(&[0], ReductionKind::Max)?)?, vec![Complex::new(2.0, 4.0)]);
        assert_eq!(read(complex.reduce(&[0], ReductionKind::Min)?)?, vec![Complex::new(1.0, 5.0)]);
        let empty_complex = replicated_array(&session, &mesh, DataType::C64, &[0], &[]);
        assert_eq!(
            read(empty_complex.reduce(&[0], ReductionKind::Max)?)?,
            vec![Complex::new(f32::NEG_INFINITY, f32::NEG_INFINITY)],
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_bf16_max() -> Result<(), Error> {
        assert_eq!(
            lowered_reduce_module(DataType::BF16, ReductionKind::Max, vec![1], vec![2, 3])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2x3xbf16>) -> tensor<2xbf16> {
                    %0 = stablehlo.bitcast_convert %arg0 : (tensor<2x3xbf16>) -> tensor<2x3xi16>
                    %c = stablehlo.constant dense<0> : tensor<i16>
                    %1 = stablehlo.clamp %c, %0, %c : (tensor<i16>, tensor<2x3xi16>, tensor<i16>) -> tensor<2x3xi16>
                    %c_0 = stablehlo.constant dense<32767> : tensor<i16>
                    %2 = stablehlo.clamp %c_0, %0, %c_0 : (tensor<i16>, tensor<2x3xi16>, tensor<i16>) -> tensor<2x3xi16>
                    %3 = stablehlo.compare LT, %0, %1, SIGNED : (tensor<2x3xi16>, tensor<2x3xi16>) -> tensor<2x3xi1>
                    %4 = stablehlo.xor %0, %2 : tensor<2x3xi16>
                    %5 = stablehlo.select %3, %4, %0 : tensor<2x3xi1>, tensor<2x3xi16>
                    %6 = stablehlo.compare NE, %arg0, %arg0, FLOAT : (tensor<2x3xbf16>, tensor<2x3xbf16>) -> tensor<2x3xi1>
                    %c_1 = stablehlo.constant dense<32704> : tensor<i16>
                    %7 = stablehlo.clamp %c_1, %5, %c_1 : (tensor<i16>, tensor<2x3xi16>, tensor<i16>) -> tensor<2x3xi16>
                    %8 = stablehlo.select %6, %7, %5 : tensor<2x3xi1>, tensor<2x3xi16>
                    %c_2 = stablehlo.constant dense<-32641> : tensor<i16>
                    %9 = stablehlo.reduce(%8 init: %c_2) applies stablehlo.maximum across dimensions = [1] : (tensor<2x3xi16>, tensor<i16>) -> tensor<2xi16>
                    %c_3 = stablehlo.constant dense<0> : tensor<i16>
                    %10 = stablehlo.clamp %c_3, %9, %c_3 : (tensor<i16>, tensor<2xi16>, tensor<i16>) -> tensor<2xi16>
                    %c_4 = stablehlo.constant dense<32767> : tensor<i16>
                    %11 = stablehlo.clamp %c_4, %9, %c_4 : (tensor<i16>, tensor<2xi16>, tensor<i16>) -> tensor<2xi16>
                    %12 = stablehlo.compare LT, %9, %10, SIGNED : (tensor<2xi16>, tensor<2xi16>) -> tensor<2xi1>
                    %13 = stablehlo.xor %9, %11 : tensor<2xi16>
                    %14 = stablehlo.select %12, %13, %9 : tensor<2xi1>, tensor<2xi16>
                    %15 = stablehlo.bitcast_convert %14 : (tensor<2xi16>) -> tensor<2xbf16>
                    return %15 : tensor<2xbf16>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_f16_min() -> Result<(), Error> {
        assert_eq!(
            lowered_reduce_module(DataType::F16, ReductionKind::Min, vec![0], vec![4])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf16>) -> tensor<f16> {
                    %0 = stablehlo.bitcast_convert %arg0 : (tensor<4xf16>) -> tensor<4xi16>
                    %c = stablehlo.constant dense<0> : tensor<i16>
                    %1 = stablehlo.clamp %c, %0, %c : (tensor<i16>, tensor<4xi16>, tensor<i16>) -> tensor<4xi16>
                    %c_0 = stablehlo.constant dense<32767> : tensor<i16>
                    %2 = stablehlo.clamp %c_0, %0, %c_0 : (tensor<i16>, tensor<4xi16>, tensor<i16>) -> tensor<4xi16>
                    %3 = stablehlo.compare LT, %0, %1, SIGNED : (tensor<4xi16>, tensor<4xi16>) -> tensor<4xi1>
                    %4 = stablehlo.xor %0, %2 : tensor<4xi16>
                    %5 = stablehlo.select %3, %4, %0 : tensor<4xi1>, tensor<4xi16>
                    %6 = stablehlo.compare NE, %arg0, %arg0, FLOAT : (tensor<4xf16>, tensor<4xf16>) -> tensor<4xi1>
                    %c_1 = stablehlo.constant dense<-32257> : tensor<i16>
                    %7 = stablehlo.clamp %c_1, %5, %c_1 : (tensor<i16>, tensor<4xi16>, tensor<i16>) -> tensor<4xi16>
                    %8 = stablehlo.select %6, %7, %5 : tensor<4xi1>, tensor<4xi16>
                    %c_2 = stablehlo.constant dense<31744> : tensor<i16>
                    %9 = stablehlo.reduce(%8 init: %c_2) applies stablehlo.minimum across dimensions = [0] : (tensor<4xi16>, tensor<i16>) -> tensor<i16>
                    %c_3 = stablehlo.constant dense<0> : tensor<i16>
                    %10 = stablehlo.clamp %c_3, %9, %c_3 : tensor<i16>
                    %c_4 = stablehlo.constant dense<32767> : tensor<i16>
                    %11 = stablehlo.clamp %c_4, %9, %c_4 : tensor<i16>
                    %12 = stablehlo.compare LT, %9, %10, SIGNED : (tensor<i16>, tensor<i16>) -> tensor<i1>
                    %13 = stablehlo.xor %9, %11 : tensor<i16>
                    %14 = stablehlo.select %12, %13, %9 : tensor<i1>, tensor<i16>
                    %15 = stablehlo.bitcast_convert %14 : (tensor<i16>) -> tensor<f16>
                    %16 = stablehlo.compare NE, %15, %15, FLOAT : (tensor<f16>, tensor<f16>) -> tensor<i1>
                    %17 = stablehlo.abs %15 : tensor<f16>
                    %18 = stablehlo.select %16, %17, %15 : tensor<i1>, tensor<f16>
                    return %18 : tensor<f16>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_f8e5m2_max_with_infinite_identity() -> Result<(), Error> {
        assert_eq!(
            lowered_reduce_module(DataType::F8E5M2, ReductionKind::Max, vec![0], vec![4])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf8E5M2>) -> tensor<f8E5M2> {
                    %cst = stablehlo.constant dense<0xFC> : tensor<f8E5M2>
                    %0 = stablehlo.reduce(%arg0 init: %cst) across dimensions = [0] : (tensor<4xf8E5M2>, tensor<f8E5M2>) -> tensor<f8E5M2>
                     reducer(%arg1: tensor<f8E5M2>, %arg2: tensor<f8E5M2>)  {
                      %1 = stablehlo.compare GT, %arg1, %arg2, TOTALORDER : (tensor<f8E5M2>, tensor<f8E5M2>) -> tensor<i1>
                      %2 = stablehlo.select %1, %arg1, %arg2 : tensor<i1>, tensor<f8E5M2>
                      %3 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f8E5M2>, tensor<f8E5M2>) -> tensor<i1>
                      %4 = stablehlo.compare NE, %arg2, %arg2, FLOAT : (tensor<f8E5M2>, tensor<f8E5M2>) -> tensor<i1>
                      %5 = stablehlo.select %4, %arg2, %2 : tensor<i1>, tensor<f8E5M2>
                      %6 = stablehlo.select %3, %arg1, %5 : tensor<i1>, tensor<f8E5M2>
                      stablehlo.return %6 : tensor<f8E5M2>
                    }
                    return %0 : tensor<f8E5M2>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_f8e4m3fn_max_with_finite_identity() -> Result<(), Error> {
        assert_eq!(
            lowered_reduce_module(DataType::F8E4M3FN, ReductionKind::Max, vec![0], vec![4])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf8E4M3FN>) -> tensor<f8E4M3FN> {
                    %cst = stablehlo.constant dense<-4.480000e+02> : tensor<f8E4M3FN>
                    %0 = stablehlo.reduce(%arg0 init: %cst) across dimensions = [0] : (tensor<4xf8E4M3FN>, tensor<f8E4M3FN>) -> tensor<f8E4M3FN>
                     reducer(%arg1: tensor<f8E4M3FN>, %arg2: tensor<f8E4M3FN>)  {
                      %1 = stablehlo.compare GT, %arg1, %arg2, TOTALORDER : (tensor<f8E4M3FN>, tensor<f8E4M3FN>) -> tensor<i1>
                      %2 = stablehlo.select %1, %arg1, %arg2 : tensor<i1>, tensor<f8E4M3FN>
                      %3 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f8E4M3FN>, tensor<f8E4M3FN>) -> tensor<i1>
                      %4 = stablehlo.compare NE, %arg2, %arg2, FLOAT : (tensor<f8E4M3FN>, tensor<f8E4M3FN>) -> tensor<i1>
                      %5 = stablehlo.select %4, %arg2, %2 : tensor<i1>, tensor<f8E4M3FN>
                      %6 = stablehlo.select %3, %arg1, %5 : tensor<i1>, tensor<f8E4M3FN>
                      stablehlo.return %6 : tensor<f8E4M3FN>
                    }
                    return %0 : tensor<f8E4M3FN>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_f4e2m1fn_min_with_finite_identity() -> Result<(), Error> {
        assert_eq!(
            lowered_reduce_module(DataType::F4E2M1FN, ReductionKind::Min, vec![0], vec![4])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf4E2M1FN>) -> tensor<f4E2M1FN> {
                    %cst = stablehlo.constant dense<6.000000e+00> : tensor<f4E2M1FN>
                    %0 = stablehlo.reduce(%arg0 init: %cst) across dimensions = [0] : (tensor<4xf4E2M1FN>, tensor<f4E2M1FN>) -> tensor<f4E2M1FN>
                     reducer(%arg1: tensor<f4E2M1FN>, %arg2: tensor<f4E2M1FN>)  {
                      %1 = stablehlo.compare LT, %arg1, %arg2, TOTALORDER : (tensor<f4E2M1FN>, tensor<f4E2M1FN>) -> tensor<i1>
                      %2 = stablehlo.select %1, %arg1, %arg2 : tensor<i1>, tensor<f4E2M1FN>
                      %3 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f4E2M1FN>, tensor<f4E2M1FN>) -> tensor<i1>
                      %4 = stablehlo.compare NE, %arg2, %arg2, FLOAT : (tensor<f4E2M1FN>, tensor<f4E2M1FN>) -> tensor<i1>
                      %5 = stablehlo.select %4, %arg2, %2 : tensor<i1>, tensor<f4E2M1FN>
                      %6 = stablehlo.select %3, %arg1, %5 : tensor<i1>, tensor<f4E2M1FN>
                      stablehlo.return %6 : tensor<f4E2M1FN>
                    }
                    return %0 : tensor<f4E2M1FN>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_f8e8m0fnu_supports_extrema_but_rejects_sum() -> Result<(), Error> {
        assert!(matches!(
            lowered_reduce_module(DataType::F8E8M0FNU, ReductionKind::Sum, vec![0], vec![4]).unwrap_err(),
            Error::Lowering(LoweringError::UnsupportedDataType { data_type: DataType::F8E8M0FNU, context })
                if context == "sum reduction identity",
        ));
        let maximum = lowered_reduce_module(DataType::F8E8M0FNU, ReductionKind::Max, vec![0], vec![0])?;
        assert_eq!(
            maximum,
            indoc! {r#"
            module {
              func.func @main(%arg0: tensor<0xf8E8M0FNU>) -> tensor<f8E8M0FNU> {
                %cst = stablehlo.constant dense<5.877470e-39> : tensor<f8E8M0FNU>
                %0 = stablehlo.reduce(%arg0 init: %cst) across dimensions = [0] : (tensor<0xf8E8M0FNU>, tensor<f8E8M0FNU>) -> tensor<f8E8M0FNU>
                 reducer(%arg1: tensor<f8E8M0FNU>, %arg2: tensor<f8E8M0FNU>)  {
                  %1 = stablehlo.compare GT, %arg1, %arg2, TOTALORDER : (tensor<f8E8M0FNU>, tensor<f8E8M0FNU>) -> tensor<i1>
                  %2 = stablehlo.select %1, %arg1, %arg2 : tensor<i1>, tensor<f8E8M0FNU>
                  %3 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f8E8M0FNU>, tensor<f8E8M0FNU>) -> tensor<i1>
                  %4 = stablehlo.compare NE, %arg2, %arg2, FLOAT : (tensor<f8E8M0FNU>, tensor<f8E8M0FNU>) -> tensor<i1>
                  %5 = stablehlo.select %4, %arg2, %2 : tensor<i1>, tensor<f8E8M0FNU>
                  %6 = stablehlo.select %3, %arg1, %5 : tensor<i1>, tensor<f8E8M0FNU>
                  stablehlo.return %6 : tensor<f8E8M0FNU>
                }
                return %0 : tensor<f8E8M0FNU>
              }
            }
            "#},
        );
        let minimum = lowered_reduce_module(DataType::F8E8M0FNU, ReductionKind::Min, vec![0], vec![0])?;
        assert_eq!(
            minimum,
            indoc! {r#"
            module {
              func.func @main(%arg0: tensor<0xf8E8M0FNU>) -> tensor<f8E8M0FNU> {
                %cst = stablehlo.constant dense<1.701410e+38> : tensor<f8E8M0FNU>
                %0 = stablehlo.reduce(%arg0 init: %cst) across dimensions = [0] : (tensor<0xf8E8M0FNU>, tensor<f8E8M0FNU>) -> tensor<f8E8M0FNU>
                 reducer(%arg1: tensor<f8E8M0FNU>, %arg2: tensor<f8E8M0FNU>)  {
                  %1 = stablehlo.compare LT, %arg1, %arg2, TOTALORDER : (tensor<f8E8M0FNU>, tensor<f8E8M0FNU>) -> tensor<i1>
                  %2 = stablehlo.select %1, %arg1, %arg2 : tensor<i1>, tensor<f8E8M0FNU>
                  %3 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f8E8M0FNU>, tensor<f8E8M0FNU>) -> tensor<i1>
                  %4 = stablehlo.compare NE, %arg2, %arg2, FLOAT : (tensor<f8E8M0FNU>, tensor<f8E8M0FNU>) -> tensor<i1>
                  %5 = stablehlo.select %4, %arg2, %2 : tensor<i1>, tensor<f8E8M0FNU>
                  %6 = stablehlo.select %3, %arg1, %5 : tensor<i1>, tensor<f8E8M0FNU>
                  stablehlo.return %6 : tensor<f8E8M0FNU>
                }
                return %0 : tensor<f8E8M0FNU>
              }
            }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_i32_max_with_min_identity() -> Result<(), Error> {
        assert_eq!(
            lowered_reduce_module(DataType::I32, ReductionKind::Max, vec![0], vec![4])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xi32>) -> tensor<i32> {
                    %c = stablehlo.constant dense<-2147483648> : tensor<i32>
                    %0 = stablehlo.reduce(%arg0 init: %c) applies stablehlo.maximum across dimensions = [0] : (tensor<4xi32>, tensor<i32>) -> tensor<i32>
                    return %0 : tensor<i32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_u8_min_with_max_identity() -> Result<(), Error> {
        assert_eq!(
            lowered_reduce_module(DataType::U8, ReductionKind::Min, vec![0], vec![4])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xui8>) -> tensor<ui8> {
                    %c = stablehlo.constant dense<255> : tensor<ui8>
                    %0 = stablehlo.reduce(%arg0 init: %c) applies stablehlo.minimum across dimensions = [0] : (tensor<4xui8>, tensor<ui8>) -> tensor<ui8>
                    return %0 : tensor<ui8>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_u64_min_with_max_identity() -> Result<(), Error> {
        assert_eq!(
            lowered_reduce_module(DataType::U64, ReductionKind::Min, vec![0], vec![4])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xui64>) -> tensor<ui64> {
                    %c = stablehlo.constant dense<18446744073709551615> : tensor<ui64>
                    %0 = stablehlo.reduce(%arg0 init: %c) applies stablehlo.minimum across dimensions = [0] : (tensor<4xui64>, tensor<ui64>) -> tensor<ui64>
                    return %0 : tensor<ui64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_boolean_max() -> Result<(), Error> {
        assert_eq!(
            lowered_reduce_module(DataType::Boolean, ReductionKind::Max, vec![0], vec![0])?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<0xi1>) -> tensor<i1> {
                    %c = stablehlo.constant dense<false> : tensor<i1>
                    %0 = stablehlo.reduce(%arg0 init: %c) applies stablehlo.maximum across dimensions = [0] : (tensor<0xi1>, tensor<i1>) -> tensor<i1>
                    return %0 : tensor<i1>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_complex_max() -> Result<(), Error> {
        // StableHLO has no primitive with JAX's complex ordering contract, so the reduction body explicitly compares
        // real components first and imaginary components only when the real components are equal.
        let stablehlo = lowered_reduce_module(DataType::C64, ReductionKind::Max, vec![0], vec![0])?;
        assert_eq!(
            stablehlo,
            indoc! {r#"
            module {
              func.func @main(%arg0: tensor<0xcomplex<f32>>) -> tensor<complex<f32>> {
                %cst = stablehlo.constant dense<0xFF800000> : tensor<f32>
                %0 = stablehlo.complex %cst, %cst : tensor<complex<f32>>
                %1 = stablehlo.reduce(%arg0 init: %0) across dimensions = [0] : (tensor<0xcomplex<f32>>, tensor<complex<f32>>) -> tensor<complex<f32>>
                 reducer(%arg1: tensor<complex<f32>>, %arg2: tensor<complex<f32>>)  {
                  %2 = stablehlo.real %arg1 : (tensor<complex<f32>>) -> tensor<f32>
                  %3 = stablehlo.real %arg2 : (tensor<complex<f32>>) -> tensor<f32>
                  %4 = stablehlo.imag %arg1 : (tensor<complex<f32>>) -> tensor<f32>
                  %5 = stablehlo.imag %arg2 : (tensor<complex<f32>>) -> tensor<f32>
                  %6 = stablehlo.compare EQ, %2, %3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  %7 = stablehlo.compare GT, %2, %3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  %8 = stablehlo.compare GT, %4, %5, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  %9 = stablehlo.select %6, %8, %7 : tensor<i1>, tensor<i1>
                  %10 = stablehlo.select %9, %arg1, %arg2 : tensor<i1>, tensor<complex<f32>>
                  stablehlo.return %10 : tensor<complex<f32>>
                }
                return %1 : tensor<complex<f32>>
              }
            }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_complex_executes() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let engine = Session::builder().client(client).build()?;

        // Complex storage interleaves the real and imaginary components. Means divide by the real count componentwise,
        // so an infinite component leaves the other one finite. Infinite real components force extrema to compare the
        // imaginary component against the identity rather than deciding on the real component.
        for (kind, components, expected) in [
            (ReductionKind::Product, vec![2f32, 4., 6., 8.], vec![-20f32, 40.]),
            (ReductionKind::Product, vec![], vec![1f32, 0.]),
            (ReductionKind::Mean, vec![2f32, 4., 6., 8.], vec![4f32, 6.]),
            (ReductionKind::Mean, vec![0f32, 0., 0., f32::INFINITY], vec![0f32, f32::INFINITY]),
            (ReductionKind::Max, vec![f32::NEG_INFINITY, -1., f32::NEG_INFINITY, -1.], vec![f32::NEG_INFINITY, -1.]),
            (ReductionKind::Min, vec![f32::INFINITY, 1., f32::INFINITY, 1.], vec![f32::INFINITY, 1.]),
        ] {
            let input_type = ArrayType::new_static(DataType::C64, [components.len() / 2])
                .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))?;
            // The traced closure cannot return errors, so a failed operation panics the test.
            let compiled: CompiledFunction<ArrayType, ArrayType> = compile(
                |value| value.reduce(&[0], kind).unwrap(),
                input_type.clone(),
                &engine,
                CompilationOptions::new(mesh.clone()),
            )?;
            let input = Array::from_host_buffer(&engine, input_type, mesh.clone(), None, values_to_bytes(&components))?;
            let output = compiled.executable().execute(&engine, input)?;
            assert_eq!(read_first_shard::<f32>(client, &output), expected);
        }
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_tiled_extrema_on_cpu() -> Result<(), Error> {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The maximum is at the end of the second tile and the minimum is at the end of the tail.
        let mut values = [-f32::from_bits(1); 514];
        values[511] = -0.0;
        values[513] = -f32::from_bits(2);
        let input = replicated_array(&session, &mesh, DataType::F32, &[2, 257], &values_to_bytes(&values));
        assert_eq!(input.reduce(&[0, 1], ReductionKind::Max)?.copy_to_host_bytes()?, (-0f32).to_ne_bytes());
        assert_eq!(input.reduce(&[0, 1], ReductionKind::Min)?.copy_to_host_bytes()?, values[513].to_ne_bytes());

        // A NaN at the start of the tail wins over both infinities in the first tile.
        values[0] = f32::INFINITY;
        values[1] = f32::NEG_INFINITY;
        values[512] = -f32::NAN;
        let input = replicated_array(&session, &mesh, DataType::F32, &[2, 257], &values_to_bytes(&values));
        assert_eq!(input.reduce(&[0, 1], ReductionKind::Max)?.copy_to_host_bytes()?, f32::NAN.to_ne_bytes());
        assert_eq!(input.reduce(&[0, 1], ReductionKind::Min)?.copy_to_host_bytes()?, f32::NAN.to_ne_bytes());
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_extrema_natively_for_cuda() -> Result<(), Error> {
        // XLA's GPU compiler fuses reductions into Triton kernels whose code generation fails on total order
        // comparisons, so a CUDA target lowers floating-point extrema to the native operations, which order the
        // signed zeros there, and keeps the explicit NaN propagation.
        let lowered = |kind: ReductionKind| -> Result<String, Error> {
            let input_type = ArrayType::new_static(DataType::F32, [2, 3]);
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(input_type.clone());
            let output = builder.add_instruction(
                ArrayOperation::Reduce(ReduceOperation::new(vec![1], kind)),
                Vec::new(),
                vec![input],
                None,
            )?[0];
            let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )?;
            Ok(unproject_plain_program(program)
                .to_mlir("main", &LoweringOptions::new().with_target_platform(Some("cuda")))?
                .into_stable_hlo())
        };
        assert_eq!(
            lowered(ReductionKind::Max)?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x3xf32>) -> tensor<2xf32> {
                    %cst = stablehlo.constant dense<0xFF800000> : tensor<f32>
                    %0 = stablehlo.reduce(%arg0 init: %cst) across dimensions = [1] : \
                      (tensor<2x3xf32>, tensor<f32>) -> tensor<2xf32>
                     reducer(%arg1: tensor<f32>, %arg2: tensor<f32>)  {
                      %1 = stablehlo.maximum %arg1, %arg2 : tensor<f32>
                      %2 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %3 = stablehlo.compare NE, %arg2, %arg2, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %4 = stablehlo.select %3, %arg2, %1 : tensor<i1>, tensor<f32>
                      %5 = stablehlo.select %2, %arg1, %4 : tensor<i1>, tensor<f32>
                      stablehlo.return %5 : tensor<f32>
                    }
                    return %0 : tensor<2xf32>
                  }
                }
            "},
        );
        assert_eq!(
            lowered(ReductionKind::Min)?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x3xf32>) -> tensor<2xf32> {
                    %cst = stablehlo.constant dense<0x7F800000> : tensor<f32>
                    %0 = stablehlo.reduce(%arg0 init: %cst) across dimensions = [1] : \
                      (tensor<2x3xf32>, tensor<f32>) -> tensor<2xf32>
                     reducer(%arg1: tensor<f32>, %arg2: tensor<f32>)  {
                      %1 = stablehlo.minimum %arg1, %arg2 : tensor<f32>
                      %2 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %3 = stablehlo.compare NE, %arg2, %arg2, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %4 = stablehlo.select %3, %arg2, %1 : tensor<i1>, tensor<f32>
                      %5 = stablehlo.select %2, %arg1, %4 : tensor<i1>, tensor<f32>
                      stablehlo.return %5 : tensor<f32>
                    }
                    return %0 : tensor<2xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_maximum_in_softmax() -> Result<(), Error> {
        // XLA's GPU backend fuses a maximum reduction that is followed by the rest of a softmax into one Triton kernel,
        // whose code generation rejects total order comparisons in the body of that reduction, so the maximum lowers
        // without them. The composite stages the softmax as one program, which the eager operations of the other
        // tests never do, and its rows are the softmax of the logarithms of `1`, `2`, and `5` in two orders.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let softmax =
            composite(|input: DomainTracer<ProjectedContext<Session, ArrayType>>| -> Result<_, ProgramError> {
                let maxima = input.reduce(&[1], ReductionKind::Max)?.broadcast_like(&input, &[0])?;
                let exponentials = input.sub(&maxima)?.exp()?;
                let sums = exponentials.reduce(&[1], ReductionKind::Sum)?.broadcast_like(&exponentials, &[0])?;
                exponentials.div(&sums)
            });
        let logits = [1f32.ln(), 2f32.ln(), 5f32.ln(), 5f32.ln(), 1f32.ln(), 2f32.ln()];
        let input = replicated_array(&session, &mesh, DataType::F32, &[2, 3], &values_to_bytes(&logits));

        // A dimension that an explicit mesh axis shards reduces total order keys for every target, so that XLA can
        // distribute the reduction. The mesh of this input has one device, which is enough to select the keys on
        // the execution platform of the test, where the same softmax has to compile around them.
        let explicit_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit)?])?;
        let sharding = Sharding::new(
            explicit_mesh.clone(),
            vec![ShardingDimension::Replicated, ShardingDimension::sharded(["x"])],
        )?;
        let sharded_input = Array::from_host_buffer(
            &session,
            ArrayType::new_static(DataType::F32, [2, 3]).with_sharding(sharding)?,
            DeviceMesh::new(explicit_mesh, mesh.devices().to_vec())?,
            None,
            values_to_bytes(&logits),
        )?;
        for input in [input, sharded_input] {
            let output = softmax.call(input)?.copy_to_host()?.elements::<f32>()?;
            assert_eq!(output.len(), 6);
            for (index, (actual, expected)) in
                output.iter().zip([0.125f32, 0.25, 0.625, 0.625, 0.125, 0.25]).enumerate()
            {
                assert!((actual - expected).abs() < 1e-6, "element {index} is {actual} but the softmax is {expected}");
            }
        }
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_extrema_over_sharded_dimensions() -> Result<(), Error> {
        // XLA partitions a reduction over a sharded dimension into a reduction of every shard that is followed by an
        // all-reduce with the same combiner, and its backends implement all-reduce only for the plain combiners that
        // they recognize. Floating-point extrema over two devices still propagate NaNs and order negative zero below
        // positive zero, wherever the shards hold them.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let mesh = DeviceMesh::new(logical_mesh.clone(), domain_mesh(client, "x", 2).devices().to_vec())?;
        let sharded =
            |data_type: DataType, dimensions: &[usize], axis: usize, bytes: Vec<u8>| -> Result<Array, Error> {
                let mut placements = vec![ShardingDimension::Replicated; dimensions.len()];
                placements[axis] = ShardingDimension::sharded(["x"]);
                let r#type = ArrayType::new_static(data_type, dimensions.to_vec())
                    .with_sharding(Sharding::new(logical_mesh.clone(), placements)?)?;
                Array::from_host_buffer(&session, r#type, mesh.clone(), None, bytes)
            };
        let reduce = |values: [f32; 4], kind: ReductionKind| -> Result<u32, Error> {
            let input = sharded(DataType::F32, &[4], 0, values_to_bytes(&values))?;
            Ok(input.reduce(&[0], kind)?.copy_to_host()?.elements::<f32>()?[0].to_bits())
        };
        let nan = f32::NAN;
        let infinity = f32::INFINITY;
        for (values, maximum, minimum) in [
            // The extremum may live in either shard.
            ([1.0, 3.0, 2.0, -1.0], 3.0, -1.0),
            ([-1.0, 2.0, 3.0, 1.0], 3.0, -1.0),
            ([-infinity, -infinity, -infinity, -infinity], -infinity, -infinity),
            ([infinity, 1.0, -infinity, 2.0], infinity, -infinity),
            // A NaN of either shard propagates, including next to an infinity.
            ([nan, 1.0, 2.0, 3.0], nan, nan),
            ([1.0, 2.0, 3.0, nan], nan, nan),
            ([infinity, -infinity, nan, 0.0], nan, nan),
            // Negative zero is below positive zero within one shard and across both.
            ([-0.0, -0.0, 0.0, -0.0], 0.0, -0.0),
            ([0.0, -0.0, -0.0, -0.0], 0.0, -0.0),
            ([0.0, 0.0, -0.0, 0.0], 0.0, -0.0),
            ([-0.0, -0.0, -0.0, -0.0], -0.0, -0.0),
            ([0.0, -1.0, -0.0, -2.0], 0.0, -2.0),
            ([-0.0, 1.0, 0.0, 2.0], 2.0, -0.0),
        ] {
            assert_eq!(reduce(values, ReductionKind::Max)?, maximum.to_bits(), "maximum of {values:?}");
            assert_eq!(reduce(values, ReductionKind::Min)?, minimum.to_bits(), "minimum of {values:?}");
        }

        // A reduction over the other dimension of a matrix keeps the sharded dimension, and one over both reduces
        // across the shards.
        let matrix = [1f32, -0.0, nan, 4.0, 0.5, 0.0, 2.0, -8.0];
        let matrix = sharded(DataType::F32, &[2, 4], 1, values_to_bytes(&matrix))?;
        let read = |axes: &[usize], kind: ReductionKind| -> Result<Vec<u32>, Error> {
            Ok(matrix
                .reduce(axes, kind)?
                .copy_to_host()?
                .elements::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        assert_eq!(read(&[0], ReductionKind::Max)?, [1f32, 0.0, nan, 4.0].map(f32::to_bits));
        assert_eq!(read(&[0], ReductionKind::Min)?, [0.5f32, -0.0, nan, -8.0].map(f32::to_bits));
        assert_eq!(read(&[1], ReductionKind::Max)?, [nan, 2.0].map(f32::to_bits));
        assert_eq!(read(&[1], ReductionKind::Min)?, [nan, -8.0].map(f32::to_bits));
        assert_eq!(read(&[0, 1], ReductionKind::Max)?, [nan.to_bits()]);

        // The other floating-point types that have keys order their signed zeros and propagate NaNs in the same way.
        let doubles = sharded(DataType::F64, &[4], 0, values_to_bytes(&[-0f64, -1.0, 0.0, -2.0]))?;
        assert_eq!(doubles.reduce(&[0], ReductionKind::Max)?.copy_to_host_bytes()?, 0f64.to_ne_bytes());
        assert_eq!(doubles.reduce(&[0], ReductionKind::Min)?.copy_to_host_bytes()?, (-2f64).to_ne_bytes());
        let doubles = sharded(DataType::F64, &[4], 0, values_to_bytes(&[1f64, 2.0, f64::NAN, -2.0]))?;
        assert_eq!(doubles.reduce(&[0], ReductionKind::Min)?.copy_to_host_bytes()?, f64::NAN.to_ne_bytes());
        let halves = [f16::NEG_ZERO, f16::from_f32(-1.0), f16::ZERO, f16::from_f32(-2.0)];
        let halves = sharded(DataType::F16, &[4], 0, values_to_bytes(&halves))?;
        assert_eq!(halves.reduce(&[0], ReductionKind::Max)?.copy_to_host_bytes()?, f16::ZERO.to_bits().to_ne_bytes());
        assert_eq!(
            halves.reduce(&[0], ReductionKind::Min)?.copy_to_host_bytes()?,
            f16::from_f32(-2.0).to_bits().to_ne_bytes(),
        );
        let brains = [bf16::ZERO, bf16::from_f32(1.0), bf16::NEG_ZERO, bf16::NAN];
        let brains = sharded(DataType::BF16, &[4], 0, values_to_bytes(&brains))?;
        assert_eq!(brains.reduce(&[0], ReductionKind::Max)?.copy_to_host_bytes()?, bf16::NAN.to_bits().to_ne_bytes());

        // Combiners that XLA cannot distribute reduce a replicated copy of the sharded dimension instead, which
        // keeps their results. They are the lexicographic complex extrema, the complex product, whose combiner
        // returns an infinite factor next to the `1 + 0i` identity as it is, and the extrema of the floating-point
        // types without keys.
        let complex =
            [Complex::new(1f32, 5.0), Complex::new(2.0, -3.0), Complex::new(2.0, 4.0), Complex::new(0.0, 0.0)];
        let complex = sharded(DataType::C64, &[4], 0, values_to_bytes(&complex))?;
        let read = |array: Array| -> Result<Vec<Complex<f32>>, Error> {
            Ok(values_from_bytes::<Complex<f32>>(&array.copy_to_host_bytes()?))
        };
        assert_eq!(read(complex.reduce(&[0], ReductionKind::Max)?)?, vec![Complex::new(2.0, 4.0)]);
        assert_eq!(read(complex.reduce(&[0], ReductionKind::Min)?)?, vec![Complex::new(0.0, 0.0)]);
        let factors = [Complex::new(1f32, 1.0), Complex::new(2.0, 0.0), Complex::new(0.0, 1.0), Complex::new(1.0, 0.0)];
        let factors = sharded(DataType::C64, &[4], 0, values_to_bytes(&factors))?;
        assert_eq!(read(factors.reduce(&[0], ReductionKind::Product)?)?, vec![Complex::new(-2.0, 2.0)]);
        let factors =
            [Complex::new(1f32, 0.0), Complex::new(1.0, 0.0), Complex::new(infinity, 0.0), Complex::new(1.0, 0.0)];
        let factors = sharded(DataType::C64, &[4], 0, values_to_bytes(&factors))?;
        assert_eq!(read(factors.reduce(&[0], ReductionKind::Product)?)?, vec![Complex::new(infinity, 0.0)]);
        let bytes = sharded(DataType::F8E5M2, &[4], 0, vec![0x80, 0x3C, 0x00, 0x40])?;
        assert_eq!(bytes.reduce(&[0], ReductionKind::Max)?.copy_to_host_bytes()?, vec![0x40]);
        assert_eq!(bytes.reduce(&[0], ReductionKind::Min)?.copy_to_host_bytes()?, vec![0x80]);

        // The compiler places values over auto mesh axes without their types describing it, so the same reductions
        // also keep their results for an input that only such a placement shards.
        let auto_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto)?])?;
        let placed = |data_type: DataType, bytes: Vec<u8>| -> Result<Array, Error> {
            Array::from_host_buffer(
                &session,
                ArrayType::new_static(data_type, [4]),
                DeviceMesh::new(auto_mesh.clone(), mesh.devices().to_vec())?,
                Some(Sharding::new(auto_mesh.clone(), vec![ShardingDimension::sharded(["x"])])?),
                bytes,
            )
        };
        let complex =
            [Complex::new(1f32, 5.0), Complex::new(2.0, -3.0), Complex::new(2.0, 4.0), Complex::new(0.5, 0.0)];
        let complex = placed(DataType::C64, values_to_bytes(&complex))?;
        assert_eq!(read(complex.reduce(&[0], ReductionKind::Max)?)?, vec![Complex::new(2.0, 4.0)]);
        assert_eq!(read(complex.reduce(&[0], ReductionKind::Min)?)?, vec![Complex::new(0.5, 0.0)]);
        let factors = [Complex::new(1f32, 1.0), Complex::new(2.0, 0.0), Complex::new(0.0, 1.0), Complex::new(1.0, 0.0)];
        let factors = placed(DataType::C64, values_to_bytes(&factors))?;
        assert_eq!(read(factors.reduce(&[0], ReductionKind::Product)?)?, vec![Complex::new(-2.0, 2.0)]);
        let bytes = placed(DataType::F8E5M2, vec![0x80, 0x3C, 0x00, 0x40])?;
        assert_eq!(bytes.reduce(&[0], ReductionKind::Max)?.copy_to_host_bytes()?, vec![0x40]);
        let floats = placed(DataType::F32, values_to_bytes(&[-0f32, nan, 0.0, 1.0]))?;
        assert_eq!(floats.reduce(&[0], ReductionKind::Max)?.copy_to_host_bytes()?, nan.to_bits().to_ne_bytes());
        let floats = placed(DataType::F32, values_to_bytes(&[-0f32, -1.0, 0.0, -2.0]))?;
        assert_eq!(floats.reduce(&[0], ReductionKind::Max)?.copy_to_host_bytes()?, 0f32.to_ne_bytes());

        // The maximum of a `LogSumExp` reduces across the shards as well.
        let logits = sharded(DataType::F32, &[4], 0, values_to_bytes(&[1f32.ln(), 2f32.ln(), 5f32.ln(), 8f32.ln()]))?;
        let total = logits.reduce(&[0], ReductionKind::LogSumExp)?;
        let total = total.copy_to_host()?.elements::<f32>()?;
        assert!((total[0] - 16f32.ln()).abs() < 1e-6, "{total:?}");
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_replicates_undistributable_reductions() -> Result<(), Error> {
        // XLA can only distribute a reduction whose combiner is a single operation, so the reduction of any other
        // combiner over a dimension that an explicit mesh axis shards first constrains its input to be replicated
        // along that dimension. The floating-point extrema that have total order keys reduce them with a single
        // integer operation for every target, including CUDA, whose native form is not such a combiner.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let sharding = |dimensions: Vec<ShardingDimension>| Sharding::new(mesh.clone(), dimensions);
        let x = ShardingDimension::sharded(["x"]);
        let lowered = |kind: ReductionKind,
                       data_type: DataType,
                       axis: usize,
                       target_platform: Option<&str>|
         -> Result<String, Error> {
            let input_sharding = sharding(vec![ShardingDimension::Replicated, x.clone()])?;
            let input_type = ArrayType::new_static(data_type, [2, 4]).with_sharding(input_sharding.clone())?;
            let output_dimensions = if axis == 1 { vec![ShardingDimension::Replicated] } else { vec![x.clone()] };
            let output_sharding = sharding(output_dimensions)?;
            let output_type = ArrayType::new_static(data_type, [if axis == 1 { 2 } else { 4 }])
                .with_sharding(output_sharding.clone())?;
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(input_type.clone());
            let output = builder.add_instruction(
                ArrayOperation::Reduce(ReduceOperation::new(vec![axis], kind)),
                Vec::new(),
                vec![input],
                None,
            )?[0];
            let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )?;
            Ok(unproject_plain_program(program)
                .to_mlir(
                    "main",
                    &LoweringOptions::new()
                        .without_pruning()
                        .with_input_types(&vec![input_type])
                        .with_output_types(&vec![output_type])
                        .without_boundary_shardings()
                        .with_exact_input_shardings(vec![Some(input_sharding)])
                        .with_exact_output_shardings(vec![Some(output_sharding)])
                        .with_target_platform(target_platform),
                )?
                .into_stable_hlo())
        };
        let constraint = r#"sdy.sharding_constraint %arg0 <@mesh, [{}, {}], replicated={"x"}>"#;
        for (kind, data_type, target_platform, constrained) in [
            (ReductionKind::Max, DataType::F32, Some("cuda"), false),
            (ReductionKind::LogSumExp, DataType::F32, Some("cuda"), false),
            (ReductionKind::Max, DataType::F32, None, false),
            (ReductionKind::LogSumExp, DataType::F32, None, false),
            (ReductionKind::Max, DataType::F8E5M2, None, true),
            (ReductionKind::Max, DataType::F8E5M2, Some("cuda"), true),
            (ReductionKind::Max, DataType::C64, None, true),
            (ReductionKind::Max, DataType::C64, Some("cuda"), true),
            (ReductionKind::Product, DataType::C64, None, true),
            (ReductionKind::Product, DataType::F32, None, false),
            (ReductionKind::Sum, DataType::C64, Some("cuda"), false),
            (ReductionKind::Max, DataType::I32, Some("cuda"), false),
        ] {
            let module = lowered(kind, data_type, 1, target_platform)?;
            assert_eq!(module.contains(constraint), constrained, "{kind} over {data_type}: {module}");

            // A reduction over the other dimension does not reduce across the shards.
            let module = lowered(kind, data_type, 0, target_platform)?;
            assert!(!module.contains("sdy.sharding_constraint"), "{kind} over {data_type}: {module}");
        }

        // A maximum for CUDA reduces keys over the sharded dimension and compares natively over the other one.
        let module = lowered(ReductionKind::Max, DataType::F32, 1, Some("cuda"))?;
        assert_eq!(
            module,
            indoc! {r#"
            module {
              sdy.mesh @mesh = <["x"=2]>
              func.func @main(%arg0: tensor<2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) -> (tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], replicated={"x"}>}) {
                %0 = stablehlo.bitcast_convert %arg0 : (tensor<2x4xf32>) -> tensor<2x4xi32>
                %c = stablehlo.constant dense<0> : tensor<i32>
                %1 = stablehlo.clamp %c, %0, %c : (tensor<i32>, tensor<2x4xi32>, tensor<i32>) -> tensor<2x4xi32>
                %c_0 = stablehlo.constant dense<2147483647> : tensor<i32>
                %2 = stablehlo.clamp %c_0, %0, %c_0 : (tensor<i32>, tensor<2x4xi32>, tensor<i32>) -> tensor<2x4xi32>
                %3 = stablehlo.compare LT, %0, %1, SIGNED : (tensor<2x4xi32>, tensor<2x4xi32>) -> tensor<2x4xi1>
                %4 = stablehlo.xor %0, %2 : tensor<2x4xi32>
                %5 = stablehlo.select %3, %4, %0 : tensor<2x4xi1>, tensor<2x4xi32>
                %6 = stablehlo.compare NE, %arg0, %arg0, FLOAT : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x4xi1>
                %c_1 = stablehlo.constant dense<2143289344> : tensor<i32>
                %7 = stablehlo.clamp %c_1, %5, %c_1 : (tensor<i32>, tensor<2x4xi32>, tensor<i32>) -> tensor<2x4xi32>
                %8 = stablehlo.select %6, %7, %5 : tensor<2x4xi1>, tensor<2x4xi32>
                %c_2 = stablehlo.constant dense<-2139095041> : tensor<i32>
                %9 = stablehlo.reduce(%8 init: %c_2) applies stablehlo.maximum across dimensions = [1] : (tensor<2x4xi32>, tensor<i32>) -> tensor<2xi32>
                %c_3 = stablehlo.constant dense<0> : tensor<i32>
                %10 = stablehlo.clamp %c_3, %9, %c_3 : (tensor<i32>, tensor<2xi32>, tensor<i32>) -> tensor<2xi32>
                %c_4 = stablehlo.constant dense<2147483647> : tensor<i32>
                %11 = stablehlo.clamp %c_4, %9, %c_4 : (tensor<i32>, tensor<2xi32>, tensor<i32>) -> tensor<2xi32>
                %12 = stablehlo.compare LT, %9, %10, SIGNED : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi1>
                %13 = stablehlo.xor %9, %11 : tensor<2xi32>
                %14 = stablehlo.select %12, %13, %9 : tensor<2xi1>, tensor<2xi32>
                %15 = stablehlo.bitcast_convert %14 : (tensor<2xi32>) -> tensor<2xf32>
                return %15 : tensor<2xf32>
              }
            }
            "#},
        );
        let module = lowered(ReductionKind::Max, DataType::F32, 0, Some("cuda"))?;
        assert_eq!(
            module,
            indoc! {r#"
            module {
              sdy.mesh @mesh = <["x"=2]>
              func.func @main(%arg0: tensor<2x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
                %cst = stablehlo.constant dense<0xFF800000> : tensor<f32>
                %0 = stablehlo.reduce(%arg0 init: %cst) across dimensions = [0] : (tensor<2x4xf32>, tensor<f32>) -> tensor<4xf32>
                 reducer(%arg1: tensor<f32>, %arg2: tensor<f32>)  {
                  %1 = stablehlo.maximum %arg1, %arg2 : tensor<f32>
                  %2 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  %3 = stablehlo.compare NE, %arg2, %arg2, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  %4 = stablehlo.select %3, %arg2, %1 : tensor<i1>, tensor<f32>
                  %5 = stablehlo.select %2, %arg1, %4 : tensor<i1>, tensor<f32>
                  stablehlo.return %5 : tensor<f32>
                }
                return %0 : tensor<4xf32>
              }
            }
            "#},
        );

        // The compiler may shard any dimension over an auto mesh axis with more than one device, which the type of
        // the input does not describe, so the constraint then closes the reduced dimension and leaves the other one
        // open. An auto axis with one device cannot shard anything.
        let lowered = |axis_size: usize| -> Result<String, Error> {
            let mesh = LogicalMesh::new(vec![MeshAxis::new("x", axis_size, MeshAxisType::Auto)?])?;
            let input_sharding = Sharding::replicated(mesh.clone(), 2);
            let input_type = ArrayType::new_static(DataType::C64, [2, 4]).with_sharding(input_sharding.clone())?;
            let output_sharding = Sharding::replicated(mesh, 1);
            let output_type = ArrayType::new_static(DataType::C64, [2]).with_sharding(output_sharding.clone())?;
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(input_type.clone());
            let output = builder.add_instruction(
                ArrayOperation::Reduce(ReduceOperation::new(vec![1], ReductionKind::Max)),
                Vec::new(),
                vec![input],
                None,
            )?[0];
            let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )?;
            Ok(unproject_plain_program(program)
                .to_mlir(
                    "main",
                    &LoweringOptions::new()
                        .without_pruning()
                        .with_input_types(&vec![input_type])
                        .with_output_types(&vec![output_type])
                        .without_boundary_shardings()
                        .with_exact_input_shardings(vec![Some(input_sharding)])
                        .with_exact_output_shardings(vec![Some(output_sharding)]),
                )?
                .into_stable_hlo())
        };
        assert_eq!(
            lowered(2)?,
            indoc! {r#"
            module {
              sdy.mesh @mesh = <["x"=2]>
              func.func @main(%arg0: tensor<2x4xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) -> (tensor<2xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                %0 = sdy.sharding_constraint %arg0 <@mesh, [{?}, {}]> : tensor<2x4xcomplex<f32>>
                %cst = stablehlo.constant dense<0xFF800000> : tensor<f32>
                %1 = stablehlo.complex %cst, %cst : tensor<complex<f32>>
                %2 = stablehlo.reduce(%0 init: %1) across dimensions = [1] : (tensor<2x4xcomplex<f32>>, tensor<complex<f32>>) -> tensor<2xcomplex<f32>>
                 reducer(%arg1: tensor<complex<f32>>, %arg2: tensor<complex<f32>>)  {
                  %3 = stablehlo.real %arg1 : (tensor<complex<f32>>) -> tensor<f32>
                  %4 = stablehlo.real %arg2 : (tensor<complex<f32>>) -> tensor<f32>
                  %5 = stablehlo.imag %arg1 : (tensor<complex<f32>>) -> tensor<f32>
                  %6 = stablehlo.imag %arg2 : (tensor<complex<f32>>) -> tensor<f32>
                  %7 = stablehlo.compare EQ, %3, %4, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  %8 = stablehlo.compare GT, %3, %4, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  %9 = stablehlo.compare GT, %5, %6, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  %10 = stablehlo.select %7, %9, %8 : tensor<i1>, tensor<i1>
                  %11 = stablehlo.select %10, %arg1, %arg2 : tensor<i1>, tensor<complex<f32>>
                  stablehlo.return %11 : tensor<complex<f32>>
                }
                return %2 : tensor<2xcomplex<f32>>
              }
            }
            "#},
        );
        assert_eq!(
            lowered(1)?,
            indoc! {r#"
            module {
              sdy.mesh @mesh = <["x"=1]>
              func.func @main(%arg0: tensor<2x4xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) -> (tensor<2xcomplex<f32>> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
                %cst = stablehlo.constant dense<0xFF800000> : tensor<f32>
                %0 = stablehlo.complex %cst, %cst : tensor<complex<f32>>
                %1 = stablehlo.reduce(%arg0 init: %0) across dimensions = [1] : (tensor<2x4xcomplex<f32>>, tensor<complex<f32>>) -> tensor<2xcomplex<f32>>
                 reducer(%arg1: tensor<complex<f32>>, %arg2: tensor<complex<f32>>)  {
                  %2 = stablehlo.real %arg1 : (tensor<complex<f32>>) -> tensor<f32>
                  %3 = stablehlo.real %arg2 : (tensor<complex<f32>>) -> tensor<f32>
                  %4 = stablehlo.imag %arg1 : (tensor<complex<f32>>) -> tensor<f32>
                  %5 = stablehlo.imag %arg2 : (tensor<complex<f32>>) -> tensor<f32>
                  %6 = stablehlo.compare EQ, %2, %3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  %7 = stablehlo.compare GT, %2, %3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  %8 = stablehlo.compare GT, %4, %5, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  %9 = stablehlo.select %6, %8, %7 : tensor<i1>, tensor<i1>
                  %10 = stablehlo.select %9, %arg1, %arg2 : tensor<i1>, tensor<complex<f32>>
                  stablehlo.return %10 : tensor<complex<f32>>
                }
                return %1 : tensor<2xcomplex<f32>>
              }
            }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_dynamic_axes() -> Result<(), Error> {
        let batch = DimensionVariable::new("batch", DimensionBounds::new(1, Some(5))?);
        let input_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(batch), Dimension::Static(3)]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let output = builder.add_instruction(
            ArrayOperation::Reduce(ReduceOperation::new(vec![1], ReductionKind::Sum)),
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        let stablehlo =
            unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new().without_pruning())?;
        assert_eq!(
            stablehlo,
            indoc! {r#"
            module {
              func.func @main(%arg0: tensor<4x3xf32>, %arg1: tensor<i32>) -> (tensor<?xf32, #stablehlo.bounds<4>>, tensor<i64>) {
                %0 = stablehlo.set_dimension_size %arg0, %arg1, dim = 0 : (tensor<4x3xf32>, tensor<i32>) -> tensor<?x3xf32, #stablehlo.bounds<4, ?>>
                %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                %1 = stablehlo.reduce(%0 init: %cst) applies stablehlo.add across dimensions = [1] : (tensor<?x3xf32, #stablehlo.bounds<4, ?>>, tensor<f32>) -> tensor<?xf32, #stablehlo.bounds<4>>
                %2 = stablehlo.get_dimension_size %1, dim = 0 : (tensor<?xf32, #stablehlo.bounds<4>>) -> tensor<i32>
                %3 = stablehlo.convert %2 : (tensor<i32>) -> tensor<i64>
                return %1, %3 : tensor<?xf32, #stablehlo.bounds<4>>, tensor<i64>
              }
            }
            "#},
        );

        // Mean needs the runtime extent of the removed axis as a divisor, which the reduce instruction does not take as
        // an input, so the lowering rejects a mean over a dynamically sized axis.
        let reduced = DimensionVariable::new("reduced", DimensionBounds::new(1, Some(5))?);
        let input_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(reduced), Dimension::Static(3)]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let output = builder.add_instruction(
            ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Mean)),
            Vec::new(),
            vec![input],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder],
            vec![Placeholder],
        )?;
        assert!(matches!(
            unproject_plain_program(program).to_rendered_mlir("main", &LoweringOptions::new().without_pruning()),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                if reason == "`reduce` mean over dynamically sized axis 0",
        ));
        Ok(())
    }

    #[test]
    fn test_reduce_operation_lower_unreduced_values() -> Result<(), Error> {
        // Reduction of one vector, of the kind that commutes with the pending reduction of the vector.
        struct Reduction(ReductionKind);

        impl UnreducedApplication for Reduction {
            fn apply<V: ArrayOperations>(&self, inputs: &[V]) -> Result<V, ProgramError> {
                inputs[0].reduce(&[0], self.0)
            }
        }

        // Each device contributes a vector whose reduction differs from that of the other device, with signed zeros
        // for the extrema. The `f32` maxima and minima reduce the integer keys of the total order, the mean divides
        // the sum by the element count, and the `bf16` sum accumulates in `f32`.
        let left = [1f32, 5.0, -0.0, 0.5];
        let right = [3f32, -1.0, 4.0, 0.0];
        let bf16_left = left.map(bf16::from_f32);
        let bf16_right = right.map(bf16::from_f32);
        let mut modules = Vec::new();
        for (kind, data_type, unreduced_kind) in [
            (ReductionKind::Max, DataType::F32, UnreducedKind::Max),
            (ReductionKind::Min, DataType::F32, UnreducedKind::Min),
            (ReductionKind::Mean, DataType::F32, UnreducedKind::Sum),
            (ReductionKind::Sum, DataType::BF16, UnreducedKind::Sum),
        ] {
            let input = if data_type == DataType::BF16 {
                UnreducedInput::new(data_type, &[4], Some(unreduced_kind), [&bf16_left, &bf16_right])
            } else {
                UnreducedInput::new(data_type, &[4], Some(unreduced_kind), [&left, &right])
            };
            let (module, outcomes, expected_outcomes) =
                // The fixture reports failures as strings, which do not convert into `Error`.
                lower_unreduced_application(&Reduction(kind), &[input]).unwrap().into_parts();
            assert_eq!(outcomes, expected_outcomes, "{kind} over {data_type}");
            modules.push(module);
        }
        assert_eq!(
            modules,
            [
                indoc! {r#"
                    module {
                      sdy.mesh @mesh = <["x"=2]>
                      func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced=max{"x"}>}) -> (tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, [], unreduced=max{"x"}>}) {
                        %0 = stablehlo.bitcast_convert %arg0 : (tensor<4xf32>) -> tensor<4xi32>
                        %1 = sdy.sharding_constraint %0 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xi32>
                        %c = stablehlo.constant dense<0> : tensor<i32>
                        %2 = stablehlo.clamp %c, %1, %c : (tensor<i32>, tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
                        %3 = sdy.sharding_constraint %2 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xi32>
                        %c_0 = stablehlo.constant dense<2147483647> : tensor<i32>
                        %4 = stablehlo.clamp %c_0, %1, %c_0 : (tensor<i32>, tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
                        %5 = sdy.sharding_constraint %4 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xi32>
                        %6 = stablehlo.compare LT, %1, %3, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
                        %7 = sdy.sharding_constraint %6 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xi1>
                        %8 = stablehlo.xor %1, %5 : tensor<4xi32>
                        %9 = sdy.sharding_constraint %8 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xi32>
                        %10 = stablehlo.select %7, %9, %1 : tensor<4xi1>, tensor<4xi32>
                        %11 = sdy.sharding_constraint %10 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xi32>
                        %12 = stablehlo.compare NE, %arg0, %arg0, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                        %13 = sdy.sharding_constraint %12 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xi1>
                        %c_1 = stablehlo.constant dense<2143289344> : tensor<i32>
                        %14 = stablehlo.clamp %c_1, %11, %c_1 : (tensor<i32>, tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
                        %15 = sdy.sharding_constraint %14 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xi32>
                        %16 = stablehlo.select %13, %15, %11 : tensor<4xi1>, tensor<4xi32>
                        %17 = sdy.sharding_constraint %16 <@mesh, [{}], unreduced=max{"x"}> : tensor<4xi32>
                        %c_2 = stablehlo.constant dense<-2139095041> : tensor<i32>
                        %18 = stablehlo.reduce(%17 init: %c_2) applies stablehlo.maximum across dimensions = [0] : (tensor<4xi32>, tensor<i32>) -> tensor<i32>
                        %19 = sdy.sharding_constraint %18 <@mesh, [], unreduced=max{"x"}> : tensor<i32>
                        %c_3 = stablehlo.constant dense<0> : tensor<i32>
                        %20 = stablehlo.clamp %c_3, %19, %c_3 : tensor<i32>
                        %21 = sdy.sharding_constraint %20 <@mesh, [], unreduced=max{"x"}> : tensor<i32>
                        %c_4 = stablehlo.constant dense<2147483647> : tensor<i32>
                        %22 = stablehlo.clamp %c_4, %19, %c_4 : tensor<i32>
                        %23 = sdy.sharding_constraint %22 <@mesh, [], unreduced=max{"x"}> : tensor<i32>
                        %24 = stablehlo.compare LT, %19, %21, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
                        %25 = sdy.sharding_constraint %24 <@mesh, [], unreduced=max{"x"}> : tensor<i1>
                        %26 = stablehlo.xor %19, %23 : tensor<i32>
                        %27 = sdy.sharding_constraint %26 <@mesh, [], unreduced=max{"x"}> : tensor<i32>
                        %28 = stablehlo.select %25, %27, %19 : tensor<i1>, tensor<i32>
                        %29 = sdy.sharding_constraint %28 <@mesh, [], unreduced=max{"x"}> : tensor<i32>
                        %30 = stablehlo.bitcast_convert %29 : (tensor<i32>) -> tensor<f32>
                        %31 = sdy.sharding_constraint %30 <@mesh, [], unreduced=max{"x"}> : tensor<f32>
                        return %31 : tensor<f32>
                      }
                    }
                "#},
                indoc! {r#"
                    module {
                      sdy.mesh @mesh = <["x"=2]>
                      func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced=min{"x"}>}) -> (tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, [], unreduced=min{"x"}>}) {
                        %0 = stablehlo.bitcast_convert %arg0 : (tensor<4xf32>) -> tensor<4xi32>
                        %1 = sdy.sharding_constraint %0 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xi32>
                        %c = stablehlo.constant dense<0> : tensor<i32>
                        %2 = stablehlo.clamp %c, %1, %c : (tensor<i32>, tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
                        %3 = sdy.sharding_constraint %2 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xi32>
                        %c_0 = stablehlo.constant dense<2147483647> : tensor<i32>
                        %4 = stablehlo.clamp %c_0, %1, %c_0 : (tensor<i32>, tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
                        %5 = sdy.sharding_constraint %4 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xi32>
                        %6 = stablehlo.compare LT, %1, %3, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
                        %7 = sdy.sharding_constraint %6 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xi1>
                        %8 = stablehlo.xor %1, %5 : tensor<4xi32>
                        %9 = sdy.sharding_constraint %8 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xi32>
                        %10 = stablehlo.select %7, %9, %1 : tensor<4xi1>, tensor<4xi32>
                        %11 = sdy.sharding_constraint %10 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xi32>
                        %12 = stablehlo.compare NE, %arg0, %arg0, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
                        %13 = sdy.sharding_constraint %12 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xi1>
                        %c_1 = stablehlo.constant dense<-2143289345> : tensor<i32>
                        %14 = stablehlo.clamp %c_1, %11, %c_1 : (tensor<i32>, tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
                        %15 = sdy.sharding_constraint %14 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xi32>
                        %16 = stablehlo.select %13, %15, %11 : tensor<4xi1>, tensor<4xi32>
                        %17 = sdy.sharding_constraint %16 <@mesh, [{}], unreduced=min{"x"}> : tensor<4xi32>
                        %c_2 = stablehlo.constant dense<2139095040> : tensor<i32>
                        %18 = stablehlo.reduce(%17 init: %c_2) applies stablehlo.minimum across dimensions = [0] : (tensor<4xi32>, tensor<i32>) -> tensor<i32>
                        %19 = sdy.sharding_constraint %18 <@mesh, [], unreduced=min{"x"}> : tensor<i32>
                        %c_3 = stablehlo.constant dense<0> : tensor<i32>
                        %20 = stablehlo.clamp %c_3, %19, %c_3 : tensor<i32>
                        %21 = sdy.sharding_constraint %20 <@mesh, [], unreduced=min{"x"}> : tensor<i32>
                        %c_4 = stablehlo.constant dense<2147483647> : tensor<i32>
                        %22 = stablehlo.clamp %c_4, %19, %c_4 : tensor<i32>
                        %23 = sdy.sharding_constraint %22 <@mesh, [], unreduced=min{"x"}> : tensor<i32>
                        %24 = stablehlo.compare LT, %19, %21, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
                        %25 = sdy.sharding_constraint %24 <@mesh, [], unreduced=min{"x"}> : tensor<i1>
                        %26 = stablehlo.xor %19, %23 : tensor<i32>
                        %27 = sdy.sharding_constraint %26 <@mesh, [], unreduced=min{"x"}> : tensor<i32>
                        %28 = stablehlo.select %25, %27, %19 : tensor<i1>, tensor<i32>
                        %29 = sdy.sharding_constraint %28 <@mesh, [], unreduced=min{"x"}> : tensor<i32>
                        %30 = stablehlo.bitcast_convert %29 : (tensor<i32>) -> tensor<f32>
                        %31 = sdy.sharding_constraint %30 <@mesh, [], unreduced=min{"x"}> : tensor<f32>
                        %32 = stablehlo.compare NE, %31, %31, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                        %33 = sdy.sharding_constraint %32 <@mesh, [], unreduced=min{"x"}> : tensor<i1>
                        %34 = stablehlo.abs %31 : tensor<f32>
                        %35 = sdy.sharding_constraint %34 <@mesh, [], unreduced=min{"x"}> : tensor<f32>
                        %36 = stablehlo.select %33, %35, %31 : tensor<i1>, tensor<f32>
                        %37 = sdy.sharding_constraint %36 <@mesh, [], unreduced=min{"x"}> : tensor<f32>
                        return %37 : tensor<f32>
                      }
                    }
                "#},
                indoc! {r#"
                    module {
                      sdy.mesh @mesh = <["x"=2]>
                      func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced={"x"}>}) -> (tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, [], unreduced={"x"}>}) {
                        %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                        %0 = stablehlo.reduce(%arg0 init: %cst) applies stablehlo.add across dimensions = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
                        %1 = sdy.sharding_constraint %0 <@mesh, [], unreduced={"x"}> : tensor<f32>
                        %cst_0 = stablehlo.constant dense<4.000000e+00> : tensor<f32>
                        %2 = stablehlo.divide %1, %cst_0 : tensor<f32>
                        %3 = sdy.sharding_constraint %2 <@mesh, [], unreduced={"x"}> : tensor<f32>
                        return %3 : tensor<f32>
                      }
                    }
                "#},
                indoc! {r#"
                    module {
                      sdy.mesh @mesh = <["x"=2]>
                      func.func @main(%arg0: tensor<4xbf16> {sdy.sharding = #sdy.sharding<@mesh, [{}], unreduced={"x"}>}) -> (tensor<bf16> {sdy.sharding = #sdy.sharding<@mesh, [], unreduced={"x"}>}) {
                        %0 = stablehlo.convert %arg0 : (tensor<4xbf16>) -> tensor<4xf32>
                        %1 = sdy.sharding_constraint %0 <@mesh, [{}], unreduced={"x"}> : tensor<4xf32>
                        %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                        %2 = stablehlo.reduce(%1 init: %cst) applies stablehlo.add across dimensions = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<f32>
                        %3 = sdy.sharding_constraint %2 <@mesh, [], unreduced={"x"}> : tensor<f32>
                        %4 = stablehlo.convert %3 : (tensor<f32>) -> tensor<bf16>
                        %5 = sdy.sharding_constraint %4 <@mesh, [], unreduced={"x"}> : tensor<bf16>
                        return %5 : tensor<bf16>
                      }
                    }
                "#},
            ],
        );
        Ok(())
    }

    #[test]
    fn test_arg_max_operation_lower() -> Result<(), Error> {
        // An argmax lowers to a variadic `stablehlo.reduce` over the input and an index iota, starting from the lowest
        // value paired with index zero. Its comparator picks the left pair when its value is greater or a NaN facing an
        // ordered value, or when the values are equivalent (i.e., equal under `FLOAT` semantics or both NaN) and the
        // left index is lower.
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), Dimension::Static(3)]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type.clone());
        let outputs = builder
            .add_instruction(ArgMaxOperation::new(1, DataType::I32), Vec::new(), vec![input], None)?
            .to_vec();
        let program =
            builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(outputs, vec![Placeholder], vec![Placeholder])?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;

        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2x3xf32>) -> tensor<2xi32> {
                    %0 = stablehlo.iota dim = 1 : tensor<2x3xi32>
                    %cst = stablehlo.constant dense<0xFF800000> : tensor<f32>
                    %c = stablehlo.constant dense<0> : tensor<i32>
                    %1:2 = stablehlo.reduce(%arg0 init: %cst), (%0 init: %c) across dimensions = [1] : (tensor<2x3xf32>, tensor<2x3xi32>, tensor<f32>, tensor<i32>) -> (tensor<2xf32>, tensor<2xi32>)
                     reducer(%arg1: tensor<f32>, %arg3: tensor<f32>) (%arg2: tensor<i32>, %arg4: tensor<i32>)  {
                      %2 = stablehlo.compare GT, %arg1, %arg3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %3 = stablehlo.compare EQ, %arg1, %arg3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %4 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %5 = stablehlo.compare NE, %arg3, %arg3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %6 = stablehlo.compare EQ, %arg3, %arg3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %7 = stablehlo.and %4, %6 : tensor<i1>
                      %8 = stablehlo.and %4, %5 : tensor<i1>
                      %9 = stablehlo.or %2, %7 : tensor<i1>
                      %10 = stablehlo.or %3, %8 : tensor<i1>
                      %11 = stablehlo.compare LT, %arg2, %arg4, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
                      %12 = stablehlo.and %10, %11 : tensor<i1>
                      %13 = stablehlo.or %9, %12 : tensor<i1>
                      %14 = stablehlo.select %13, %arg1, %arg3 : tensor<i1>, tensor<f32>
                      %15 = stablehlo.select %13, %arg2, %arg4 : tensor<i1>, tensor<i32>
                      stablehlo.return %14, %15 : tensor<f32>, tensor<i32>
                    }
                    return %1#1 : tensor<2xi32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_arg_min_operation_lower() -> Result<(), Error> {
        // An argmin starts from the highest value paired with index zero, and its comparator picks the left pair when
        // its value is smaller. Narrow floating-point inputs compare in `f32`.
        let input_type = ArrayType::new_static(DataType::BF16, [3]);
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type.clone());
        let outputs = builder
            .add_instruction(ArgMinOperation::new(0, DataType::I32), Vec::new(), vec![input], None)?
            .to_vec();
        let program =
            builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(outputs, vec![Placeholder], vec![Placeholder])?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
            module {
              func.func @main(%arg0: tensor<3xbf16>) -> tensor<i32> {
                %0 = stablehlo.convert %arg0 : (tensor<3xbf16>) -> tensor<3xf32>
                %1 = stablehlo.iota dim = 0 : tensor<3xi32>
                %cst = stablehlo.constant dense<0x7F800000> : tensor<f32>
                %c = stablehlo.constant dense<0> : tensor<i32>
                %2:2 = stablehlo.reduce(%0 init: %cst), (%1 init: %c) across dimensions = [0] : (tensor<3xf32>, tensor<3xi32>, tensor<f32>, tensor<i32>) -> (tensor<f32>, tensor<i32>)
                 reducer(%arg1: tensor<f32>, %arg3: tensor<f32>) (%arg2: tensor<i32>, %arg4: tensor<i32>)  {
                  %3 = stablehlo.compare LT, %arg1, %arg3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  %4 = stablehlo.compare EQ, %arg1, %arg3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  %5 = stablehlo.compare NE, %arg1, %arg1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  %6 = stablehlo.compare NE, %arg3, %arg3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  %7 = stablehlo.compare EQ, %arg3, %arg3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                  %8 = stablehlo.and %5, %7 : tensor<i1>
                  %9 = stablehlo.and %5, %6 : tensor<i1>
                  %10 = stablehlo.or %3, %8 : tensor<i1>
                  %11 = stablehlo.or %4, %9 : tensor<i1>
                  %12 = stablehlo.compare LT, %arg2, %arg4, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
                  %13 = stablehlo.and %11, %12 : tensor<i1>
                  %14 = stablehlo.or %10, %13 : tensor<i1>
                  %15 = stablehlo.select %14, %arg1, %arg3 : tensor<i1>, tensor<f32>
                  %16 = stablehlo.select %14, %arg2, %arg4 : tensor<i1>, tensor<i32>
                  stablehlo.return %15, %16 : tensor<f32>, tensor<i32>
                }
                return %2#1 : tensor<i32>
              }
            }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_total_order_keys_of() {
        assert_eq!(
            TotalOrderKeys::of(DataType::BF16),
            Some(TotalOrderKeys { data_type: DataType::I16, maximum: 0x7FFF, infinity: 0x7F80, quiet_nan: 0x7FC0 }),
        );
        assert_eq!(
            TotalOrderKeys::of(DataType::F64),
            Some(TotalOrderKeys {
                data_type: DataType::I64,
                maximum: i64::MAX,
                infinity: f64::INFINITY.to_bits() as i64,
                quiet_nan: f64::NAN.to_bits() as i64,
            }),
        );

        // Formats without a signed integer data type of their width have no keys.
        assert_eq!(TotalOrderKeys::of(DataType::F8E5M2), None);
        assert_eq!(TotalOrderKeys::of(DataType::I32), None);
    }

    #[test]
    fn test_lower_narrow_float_output() -> Result<(), Error> {
        // `FP6` results saturate their overflow and NaNs before the conversion, and the result of an empty reduction
        // passes through a barrier first, because XLA's CPU compiler aborts on the `FP6` constant that it would
        // otherwise fold the conversion into. Formats with infinities and NaNs convert directly. The operations are
        // rendered outside any function, so their detached inputs print as unknown SSA values.
        let context = MlirContext::new();
        let location = context.unknown_location();
        let input_type = ArrayType::scalar(DataType::F32).lower(&context, location)?;
        let block = context.block(&[(input_type, location)]);
        let input = block.argument(0)?.as_ref();
        let mut block_ref = block.as_ref();
        let location = location.as_ref();
        let fp6 = ArrayType::scalar(DataType::F6E2M3FN);
        let fp6 = lower_narrow_float_output(input, &fp6, true, &mut block_ref, &context, location)?;
        let bf16 = ArrayType::scalar(DataType::BF16);
        let bf16 = lower_narrow_float_output(input, &bf16, true, &mut block_ref, &context, location)?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(fp6, operations[7].result(0)?.as_ref());
        assert_eq!(bf16, operations[8].result(0)?.as_ref());
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                "%cst = stablehlo.constant dense<-7.500000e+00> : tensor<f32>",
                "%cst = stablehlo.constant dense<7.500000e+00> : tensor<f32>",
                "%0 = stablehlo.clamp <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>> : tensor<f32>",
                "%0 = stablehlo.compare NE, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>",
                "%cst = stablehlo.constant dense<7.500000e+00> : tensor<f32>",
                "%0 = stablehlo.select <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>>, <<UNKNOWN SSA VALUE>> : tensor<i1>, tensor<f32>",
                "%0 = stablehlo.optimization_barrier <<UNKNOWN SSA VALUE>> : tensor<f32>",
                "%0 = stablehlo.convert <<UNKNOWN SSA VALUE>> : (tensor<f32>) -> tensor<f6E2M3FN>",
                "%0 = stablehlo.convert <<UNKNOWN SSA VALUE>> : (tensor<f32>) -> tensor<bf16>",
            ],
        );
        Ok(())
    }

    #[test]
    fn test_build_reduction_identity_constant() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let mut region = context.region();
        let mut block = region.append_block(context.block_with_no_arguments())?;

        // Each identity is one scalar constant of the element type.
        for (kind, data_type) in [
            (ReductionKind::Sum, DataType::F32),
            (ReductionKind::Product, DataType::I32),
            (ReductionKind::Max, DataType::I32),
            (ReductionKind::Min, DataType::U8),
            (ReductionKind::Any, DataType::Boolean),
            (ReductionKind::All, DataType::Boolean),
        ] {
            build_reduction_identity_constant(kind, data_type, &mut block, &context, location)?;
        }
        assert_eq!(
            block.operations()?.map(|operation| Ok(operation?.to_string())).collect::<Result<Vec<_>, Error>>()?,
            vec![
                "%cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>",
                "%c = stablehlo.constant dense<1> : tensor<i32>",
                "%c = stablehlo.constant dense<-2147483648> : tensor<i32>",
                "%c = stablehlo.constant dense<255> : tensor<ui8>",
                "%c = stablehlo.constant dense<false> : tensor<i1>",
                "%c = stablehlo.constant dense<true> : tensor<i1>",
            ],
        );

        // Complex values have no identities for the Boolean reductions or for `LogSumExp`.
        for kind in [ReductionKind::Any, ReductionKind::All, ReductionKind::LogSumExp] {
            assert!(matches!(
                build_reduction_identity_constant(kind, DataType::C64, &mut block, &context, location),
                Err(Error::Lowering(LoweringError::UnsupportedDataType { data_type: DataType::C64, context }))
                    if context == format!("{kind} reduction identity"),
            ));
        }
        Ok(())
    }

    #[test]
    fn test_float_reduction_identity_bounds() -> Result<(), Error> {
        // The bounds are the identities of the reference extrema, which are the results of empty reductions.
        for data_type in [
            DataType::F4E2M1FN,
            DataType::F6E2M3FN,
            DataType::F6E3M2FN,
            DataType::F8E3M4,
            DataType::F8E4M3,
            DataType::F8E4M3FN,
            DataType::F8E4M3FNUZ,
            DataType::F8E4M3B11FNUZ,
            DataType::F8E5M2,
            DataType::F8E5M2FNUZ,
            DataType::F8E5M3FNU,
            DataType::F8E8M0FNU,
            DataType::BF16,
            DataType::F16,
            DataType::F32,
            DataType::F64,
        ] {
            let empty = CoreArray::from_logical_bytes(ArrayType::new_static(data_type, [0]), &[])?;
            let maximum_identity = empty.reduce(&[0], ReductionKind::Max)?.to_f64s()[0];
            let minimum_identity = empty.reduce(&[0], ReductionKind::Min)?.to_f64s()[0];
            assert_eq!(
                float_reduction_identity_bounds(data_type),
                Some((maximum_identity, minimum_identity)),
                "{data_type}",
            );
        }
        assert_eq!(float_reduction_identity_bounds(DataType::C64), None);
        assert_eq!(float_reduction_identity_bounds(DataType::I32), None);
        Ok(())
    }

    #[test]
    fn test_integer_reduction_identity_bounds() {
        assert_eq!(integer_reduction_identity_bounds(DataType::I1), Some((-1, 0)));
        assert_eq!(integer_reduction_identity_bounds(DataType::I8), Some((-128, 127)));
        assert_eq!(integer_reduction_identity_bounds(DataType::U4), Some((0, 15)));

        // The maximum of `u64` wraps to the `i64` payload whose bits are those of `u64::MAX`.
        assert_eq!(integer_reduction_identity_bounds(DataType::U64), Some((0, -1)));
        assert_eq!(integer_reduction_identity_bounds(DataType::Boolean), None);
        assert_eq!(integer_reduction_identity_bounds(DataType::F32), None);
    }

    #[test]
    fn test_build_reduce_body_region() {
        // `LogSumExp` has no scalar combiner, because it lowers to an expansion shifted by the maximum.
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        assert!(matches!(
            build_reduce_body_region(
                ReductionKind::LogSumExp,
                DataType::F32,
                FloatExtremumForm::TotalOrder,
                &context,
                location,
            ),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == "reduce"
                    && reason == "`reduce` with kind `log_sum_exp` requires a maximum-shifted expansion instead of a \
                                  scalar combiner",
        ));
    }

    #[test]
    fn test_lower_product_combiner() -> Result<(), Error> {
        // Complex products treat an exact `1 + 0i` operand as the identity, whether it is the identity that seeds a
        // reduction or pads a scan window, or an input element. Infinite components therefore never meet its zero
        // imaginary component as `0 · ∞ = NaN`, and a lone signed zero is returned exactly. Reductions and scans share
        // the combiner.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let vector = |values: &[Complex<f64>]| {
            replicated_array(&session, &mesh, DataType::C128, &[values.len()], values_to_bytes(values).as_slice())
        };
        let read = |array: Array| -> Result<Vec<Complex<f64>>, Error> {
            Ok(values_from_bytes::<Complex<f64>>(&array.copy_to_host_bytes()?))
        };

        let infinite_values = [Complex::new(f64::INFINITY, 1.0), Complex::new(1.0, 1.0)];
        assert_eq!(
            read(vector(&infinite_values).reduce_product(&[0])?)?,
            vec![Complex::new(f64::INFINITY, f64::INFINITY)],
        );
        assert_eq!(
            read(vector(&infinite_values).cumulative_product(0)?)?,
            vec![Complex::new(f64::INFINITY, 1.0), Complex::new(f64::INFINITY, f64::INFINITY)],
        );

        let identity_values = [Complex::new(f64::INFINITY, 0.0), Complex::new(1.0, 0.0)];
        assert_eq!(read(vector(&identity_values).reduce_product(&[0])?)?, vec![Complex::new(f64::INFINITY, 0.0)]);
        assert_eq!(
            read(vector(&identity_values).cumulative_product(0)?)?,
            vec![Complex::new(f64::INFINITY, 0.0), Complex::new(f64::INFINITY, 0.0)],
        );

        // Comparing bytes distinguishes the signs of the zero components.
        let negative_zero = [Complex::new(-0f64, -0.0)];
        assert_eq!(vector(&negative_zero).reduce_product(&[0])?.copy_to_host_bytes()?, values_to_bytes(&negative_zero));
        assert_eq!(
            vector(&negative_zero).cumulative_product(0)?.copy_to_host_bytes()?,
            values_to_bytes(&negative_zero),
        );
        Ok(())
    }

    #[test]
    fn test_has_distributable_combiner() {
        for (kind, data_type, expected) in [
            (ReductionKind::Sum, DataType::C64, true),
            (ReductionKind::Sum, DataType::U1, true),
            (ReductionKind::Product, DataType::F32, true),
            (ReductionKind::Product, DataType::C64, false),
            (ReductionKind::Mean, DataType::I32, true),
            (ReductionKind::LogSumExp, DataType::BF16, true),
            (ReductionKind::Max, DataType::F32, true),
            (ReductionKind::Max, DataType::C64, false),
            (ReductionKind::Min, DataType::F8E5M2, false),
            (ReductionKind::Min, DataType::F6E2M3FN, false),
            (ReductionKind::Max, DataType::I1, true),
            (ReductionKind::Any, DataType::Boolean, true),
            (ReductionKind::All, DataType::Boolean, true),
        ] {
            assert_eq!(has_distributable_combiner(kind, data_type), expected, "{kind} over {data_type}");
        }
    }

    #[test]
    fn test_lower_index_reduction() -> Result<(), Error> {
        // Narrow floating-point inputs compare in `f32` and signed one-bit inputs compare in a signed byte carrier. The
        // expected indices are the ones that JAX's `lax.argmax` and `lax.argmin` return for the data types that JAX
        // supports (its CPU compiler rejects `int2` and `uint2` inputs).
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let cases = [
            (
                DataType::BF16,
                values_to_bytes(&[
                    bf16::ONE,
                    bf16::NAN,
                    bf16::from_f32(3.0),
                    bf16::NEG_ZERO,
                    bf16::ZERO,
                    bf16::NEG_ONE,
                ]),
                1,
                DataType::U8,
                values_to_bytes(&[1u8, 0]),
                values_to_bytes(&[1u8, 2]),
            ),
            (
                DataType::I8,
                values_to_bytes(&[-3i8, 7, -128, 5, 5, 1]),
                0,
                DataType::I64,
                values_to_bytes(&[1i64, 0, 1]),
                values_to_bytes(&[0i64, 1, 0]),
            ),
            (
                DataType::U64,
                values_to_bytes(&[u64::MAX - 1, u64::MAX, 0, u64::MAX, u64::MAX, 1]),
                1,
                DataType::I32,
                values_to_bytes(&[1i32, 0]),
                values_to_bytes(&[2i32, 2]),
            ),
            (
                DataType::Boolean,
                vec![0, 1, 1, 0, 0, 0],
                1,
                DataType::I32,
                values_to_bytes(&[1i32, 0]),
                values_to_bytes(&[0i32, 0]),
            ),
            // The set bit of a signed one-bit integer encodes `-1`, so the rows are `[0, -1, 0]` and `[-1, -1, 0]`.
            (
                DataType::I1,
                vec![0, 1, 0, 1, 1, 0],
                1,
                DataType::I32,
                values_to_bytes(&[0i32, 2]),
                values_to_bytes(&[1i32, 0]),
            ),
            // Sub-byte integers and indices use byte carriers. The rows of the `i2` input are `[1, -2, -1]` and
            // `[0, 1, -2]`, and those of the `u4` input are `[15, 3, 15]` and `[0, 0, 7]`.
            (DataType::I2, vec![1, 2, 3, 0, 1, 2], 0, DataType::U1, vec![0, 1, 0], vec![1, 0, 1]),
            (DataType::U4, vec![15, 3, 15, 0, 0, 7], 1, DataType::I4, vec![0, 2], vec![1, 0]),
        ];
        for (data_type, bytes, axis, index_data_type, expected_argmax, expected_argmin) in cases {
            let input = replicated_array(&session, &mesh, data_type, &[2, 3], &bytes);
            assert_eq!(
                input.argmax_with_index_data_type(axis, index_data_type)?.copy_to_host_bytes()?,
                expected_argmax,
                "{data_type}",
            );
            assert_eq!(
                input.argmin_with_index_data_type(axis, index_data_type)?.copy_to_host_bytes()?,
                expected_argmin,
                "{data_type}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_lower_index_reduction_nans_and_signed_zeros() -> Result<(), Error> {
        // An axis that contains a NaN of either sign reports its first NaN, and ties between signed zeros select the
        // lowest index, as `jnp.argmax` and `jnp.argmin` do.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        for (values, expected_argmax, expected_argmin) in [
            (vec![1f32, f32::NAN, 3.0], 1i32, 1i32),
            (vec![1f32, -f32::NAN, f32::NAN], 1, 1),
            (vec![-0f32, 0.0, 5.0], 2, 0),
            (vec![0f32, -0.0, -5.0], 0, 2),
            (vec![-0f32, 0.0], 0, 0),
        ] {
            let input = replicated_array(&session, &mesh, DataType::F32, &[values.len()], &values_to_bytes(&values));
            assert_eq!(input.argmax(0)?.copy_to_host()?.elements::<i32>()?, vec![expected_argmax], "{values:?}");
            assert_eq!(input.argmin(0)?.copy_to_host()?.elements::<i32>()?, vec![expected_argmin], "{values:?}");
        }
        Ok(())
    }
}
