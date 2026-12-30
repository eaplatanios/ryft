use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, ComparisonDirection, ConvertElementTypeOperation, DOT_OPERATION_NAME, DataType, DotAlgorithmPreset,
    DotDimensionNumbers, DotInputPrecision, DotOperation, DotPrecision, ProgramError, RAGGED_DOT_OPERATION_NAME,
    RaggedDotMode, RaggedDotOperation, Shape,
};
use ryft_mlir::dialects::stable_hlo::Precision;
use ryft_mlir::dialects::{chlo, stable_hlo};
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, Float8TypeRef, FloatTypeRef, LocationRef, Operation as MlirOperation,
    Region, TensorTypeRef, Type as MlirType, Value as MlirValue, ValueRef,
};

use crate::operations::comparisons::ComparisonDirectionLoweringExtension;
use crate::{
    ArrayTypeExtension, ArrayTypeLoweringExtension, DataTypeLoweringExtension, Error, LowerableOperation,
    LoweringContext, LoweringError, PhysicalStoragePadding, ProgramLoweringOperation, RaggedDotLoweringStrategy,
    lower_u64_scalar_constant,
};

impl LowerableOperation for DotOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // Lower a dot to one `stablehlo.dot_general` that carries its per-input precisions and its algorithm. An
        // algorithm may compute with other element types than the inputs and the output have, in which case the inputs
        // are converted before the contraction and its result is converted after it.
        check_count!("input", input_values, 2, ProgramError);
        check_count!("input", input_types, 2, ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        // Algorithms also report default input precisions. Check the complete request before applying the module
        // default, and distinguish `F32` inputs from narrower inputs accumulated into `F32`.
        let precision = self.precision();
        let precision = if precision.is_default() && input_types.iter().all(|input| input.data_type() == DataType::F32)
        {
            context.default_f32_dot_precision().into()
        } else {
            precision
        };

        // XLA's CPU compiler silently ignores the algorithm of a dot, so a CPU target accepts only the presets whose
        // results it reproduces and rejects every other algorithm instead of computing something else. This is the
        // allowlist of JAX's `_handle_dot_precision`, without its `DEFAULT` preset, which is the default precision.
        let targets_cpu = context.target_platform().is_some_and(|platform| platform.eq_ignore_ascii_case("cpu"));
        let supported_on_cpu = matches!(
            precision,
            DotPrecision::Inputs { .. }
                | DotPrecision::Preset(
                    DotAlgorithmPreset::F16_F16_F16
                        | DotAlgorithmPreset::F32_F32_F32
                        | DotAlgorithmPreset::F64_F64_F64
                        | DotAlgorithmPreset::BF16_BF16_F32
                        | DotAlgorithmPreset::BF16_BF16_F32_X3
                        | DotAlgorithmPreset::BF16_BF16_F32_X6,
                ),
        );

        if targets_cpu && !supported_on_cpu {
            return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: DOT_OPERATION_NAME.to_string(),
                reason: format!("the algorithm `{precision}` is not supported on CPU"),
            }));
        }

        // The precision selects the element types that the contraction computes with. Per-input precisions keep the
        // types of the operation, so they emit no conversions.
        let output_type = &output_types[0];
        let (left_data_type, right_data_type, result_data_type) = precision.computation_types(
            input_types[0].data_type(),
            input_types[1].data_type(),
            output_type.data_type(),
        );

        // XLA's CPU compiler rounds the `f32` inputs of `BF16_BF16_F32` only for small contractions and contracts the
        // stored inputs of larger matrix products (e.g., of two `8 × 8` matrices), so a CPU target rounds them here.
        let rounds_f32_inputs =
            targets_cpu && matches!(precision, DotPrecision::Preset(DotAlgorithmPreset::BF16_BF16_F32));
        let computation_type = |data_type: DataType| match data_type {
            DataType::F32 if rounds_f32_inputs => DataType::BF16,
            _ => data_type,
        };
        let (left_data_type, right_data_type) = (computation_type(left_data_type), computation_type(right_data_type));

        let mut inputs = [input_values[0], input_values[1]];
        for ((input, input_type), computation_type) in
            inputs.iter_mut().zip(input_types).zip([left_data_type, right_data_type])
        {
            if input_type.data_type() != computation_type {
                let converted_type = context.lower_tensor_type(&input_type.clone().with_data_type(computation_type))?;
                let converted = context.block().append_operation(stable_hlo::convert(
                    *input,
                    converted_type,
                    context.location(),
                )?)?;
                *input = converted.result(0)?.as_ref();
            }
        }

        let (left_precision, right_precision) = precision.input_precisions();
        let mlir_context = context.mlir_context();

        // Per-input precisions need only the precision flags. Algorithms and presets also carry an attribute.
        let float_type = |data_type: DataType| {
            data_type.lower(mlir_context)?.cast::<FloatTypeRef>().ok_or_else(|| {
                Error::Lowering(LoweringError::UnsupportedOperation {
                    operation: DOT_OPERATION_NAME.to_string(),
                    reason: format!("the algorithm type `{data_type}` is not a floating-point type"),
                })
            })
        };

        let float8_type = |data_type: DataType| {
            data_type.lower(mlir_context)?.cast::<Float8TypeRef>().ok_or_else(|| {
                Error::Lowering(LoweringError::UnsupportedOperation {
                    operation: DOT_OPERATION_NAME.to_string(),
                    reason: format!("the algorithm input type `{data_type}` is not an 8-bit floating-point type"),
                })
            })
        };

        let algorithm = match precision {
            DotPrecision::Inputs { .. } => None,
            DotPrecision::Algorithm(algorithm) => Some(mlir_context.stable_hlo_dot_algorithm(
                float_type(algorithm.lhs_precision_type())?,
                float_type(algorithm.rhs_precision_type())?,
                float_type(algorithm.accumulation_type())?,
                algorithm.lhs_component_count(),
                algorithm.rhs_component_count(),
                algorithm.primitive_operation_count(),
                algorithm.allow_imprecise_accumulation(),
            )?),
            DotPrecision::Preset(preset) => {
                // The `Any_F8` presets name the 8-bit input types and declare `f32` accumulation, as JAX does for
                // all four. JAX allows imprecise accumulation only for the `F32` fast variant, so its `ANY` fast
                // variant is identical to the precise one.
                let preset = match preset {
                    DotAlgorithmPreset::Any_F8_Any_F8_F32 => stable_hlo::DotAlgorithmPreset::Any_F8_Any_F8_F32 {
                        lhs_precision_type: float8_type(left_data_type)?,
                        rhs_precision_type: float8_type(right_data_type)?,
                    },
                    DotAlgorithmPreset::Any_F8_Any_F8_F32_Fast_Accumulation => {
                        stable_hlo::DotAlgorithmPreset::Any_F8_Any_F8_F32_Fast_Accumulation {
                            lhs_precision_type: float8_type(left_data_type)?,
                            rhs_precision_type: float8_type(right_data_type)?,
                        }
                    }
                    DotAlgorithmPreset::Any_F8_Any_F8_Any => stable_hlo::DotAlgorithmPreset::Any_F8_Any_F8_Any {
                        lhs_precision_type: float8_type(left_data_type)?,
                        rhs_precision_type: float8_type(right_data_type)?,
                        accumulation_type: float_type(DataType::F32)?,
                    },
                    DotAlgorithmPreset::Any_F8_Any_F8_Any_Fast_Accumulation => {
                        stable_hlo::DotAlgorithmPreset::Any_F8_Any_F8_Any_Fast_Accumulation {
                            lhs_precision_type: float8_type(left_data_type)?,
                            rhs_precision_type: float8_type(right_data_type)?,
                            accumulation_type: float_type(DataType::F32)?,
                        }
                    }
                    DotAlgorithmPreset::F16_F16_F16 => stable_hlo::DotAlgorithmPreset::F16_F16_F16,
                    DotAlgorithmPreset::F16_F16_F32 => stable_hlo::DotAlgorithmPreset::F16_F16_F32,
                    DotAlgorithmPreset::BF16_BF16_BF16 => stable_hlo::DotAlgorithmPreset::BF16_BF16_BF16,
                    DotAlgorithmPreset::BF16_BF16_F32 => stable_hlo::DotAlgorithmPreset::BF16_BF16_F32,
                    DotAlgorithmPreset::BF16_BF16_F32_X3 => stable_hlo::DotAlgorithmPreset::BF16_BF16_F32_X3,
                    DotAlgorithmPreset::BF16_BF16_F32_X6 => stable_hlo::DotAlgorithmPreset::BF16_BF16_F32_X6,
                    DotAlgorithmPreset::BF16_BF16_F32_X9 => stable_hlo::DotAlgorithmPreset::BF16_BF16_F32_X9,
                    DotAlgorithmPreset::TF32_TF32_F32 => stable_hlo::DotAlgorithmPreset::TF32_TF32_F32,
                    DotAlgorithmPreset::TF32_TF32_F32_X3 => stable_hlo::DotAlgorithmPreset::TF32_TF32_F32_X3,
                    DotAlgorithmPreset::F32_F32_F32 => stable_hlo::DotAlgorithmPreset::F32_F32_F32,
                    DotAlgorithmPreset::F64_F64_F64 => stable_hlo::DotAlgorithmPreset::F64_F64_F64,
                };
                mlir_context.stable_hlo_dot_algorithm_from_preset(preset)?
            }
        };

        let result_type = output_type.clone().with_data_type(result_data_type);
        let result = lower_dot_general(
            context,
            inputs,
            [left_data_type, right_data_type],
            self.dimensions(),
            (lower_input_precision(left_precision), lower_input_precision(right_precision)),
            algorithm,
            &result_type,
        )?;

        if result_type.data_type() == output_type.data_type() {
            return Ok(vec![result]);
        }

        // The result converts like an explicit element type conversion, which saturates real values to the range of an
        // integer output (e.g., `2.0` becomes `0` for `i1`), where a plain `stablehlo.convert` tests for non-zero.
        ConvertElementTypeOperation::new(output_type.data_type(), false).lower(
            context,
            &[result],
            &[result_type],
            std::slice::from_ref(output_type),
        )
    }
}

impl LowerableOperation for RaggedDotOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // Lower a ragged dot either to its portable masked dense decomposition or to the opt-in CHLO instruction.
        check_count!("input", input_values, 3, ProgramError);
        check_count!("input", input_types, 3, ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        // Ragged dots carry no precision of their own, so `F32` inputs always use the module default.
        let precision = if input_types[..2].iter().all(|input| input.data_type() == DataType::F32) {
            context.default_f32_dot_precision()
        } else {
            DotInputPrecision::Default
        };

        let dimensions = self.dimensions();
        if context.ragged_dot_lowering_strategy() == RaggedDotLoweringStrategy::Instruction {
            // JAX applies an explicit transpose of the right-hand side input only for its TPU instruction path as
            // a backend layout workaround. Ryft emits the canonical CHLO contract and leaves target specific layout
            // selection to legalization.
            let dot = dimensions.dot_dimensions();
            let attribute = context.mlir_context().chlo_ragged_dot_dimensions(
                dot.lhs_batching_dimensions(),
                dot.rhs_batching_dimensions(),
                dot.lhs_contracting_dimensions(),
                dot.rhs_contracting_dimensions(),
                &[dimensions.lhs_ragged_dimension()],
                dimensions.rhs_group_dimension().as_slice(),
            )?;
            let precision = match precision {
                DotInputPrecision::Default => chlo::Precision::Default,
                DotInputPrecision::High => chlo::Precision::High,
                DotInputPrecision::Highest => chlo::Precision::Highest,
            };

            let result = context.block().append_operation(chlo::ragged_dot(
                input_values[0],
                input_values[1],
                input_values[2],
                attribute,
                Some((precision, precision)),
                output_types[0].lower(context.mlir_context(), context.location())?,
                context.location(),
            )?)?;
            return Ok(vec![result.result(0)?.as_ref()]);
        }

        let precision = lower_input_precision(precision);
        let left_type = &input_types[0];
        let right_type = &input_types[1];
        let group_sizes_type = &input_types[2];
        let mode = dimensions.mode(left_type.rank()).map_err(ProgramError::from)?;
        if mode == RaggedDotMode::Batch {
            return Ok(vec![lower_dot_general(
                context,
                [input_values[0], input_values[1]],
                [left_type.data_type(), right_type.data_type()],
                dimensions.dot_dimensions(),
                (precision, precision),
                None,
                &output_types[0],
            )?]);
        }

        let left_ragged_axis = dimensions.lhs_ragged_dimension();
        let left_prefix = dimensions.group_sizes_prefix_dimensions(left_type.rank()).map_err(ProgramError::from)?;

        // Physical bound types are static, because they reject unbounded dynamic dimensions.
        let physical_ragged_extent = left_type.physical_bound_type()?.dimension(left_ragged_axis).value().unwrap();

        // Accumulate group sizes into half-open intervals capped at the physical ragged extent. Clamp negative
        // sizes to zero and materialize bounded dynamic prefixes before the cumulative reduction.
        let group_sizes = input_values[2];
        let block = &mut context.block();
        let location = context.location();
        let physical_ragged_extent = physical_ragged_extent as u64;
        let mlir_context = block.context();
        let group_axis = group_sizes_type.rank() - 1;
        let group_count = group_sizes_type.dimension(group_axis).value().ok_or_else(|| {
            Error::Lowering(LoweringError::UnsupportedOperation {
                operation: RAGGED_DOT_OPERATION_NAME.to_string(),
                reason: "`ragged_dot` with a dynamically sized group axis".to_string(),
            })
        })?;

        let group_sizes = if group_sizes_type.data_type().is_signed() {
            // Subtracting the value from itself constructs a zero of the same shape in the source integer type.
            // That avoids unsigned sign extension without introducing a scalar constant that would need explicit
            // broadcasting across static or bounded dynamic metadata prefixes.
            let zero = block.append_operation(stable_hlo::subtract(group_sizes, group_sizes, location)?)?;
            let zero = zero.result(0)?.as_ref();
            let non_negative = block.append_operation(stable_hlo::maximum(group_sizes, zero, location)?)?;
            non_negative.result(0)?.as_ref()
        } else {
            group_sizes
        };

        let wide_group_sizes_type = group_sizes_type.clone().with_data_type(DataType::U64);
        let wide_group_sizes_tensor_type = wide_group_sizes_type.lower(mlir_context, location)?;
        let wide_group_sizes = if group_sizes_type.data_type() == DataType::U64 {
            group_sizes
        } else {
            let converted =
                block.append_operation(stable_hlo::convert(group_sizes, wide_group_sizes_tensor_type, location)?)?;
            converted.result(0)?.as_ref()
        };

        let wide_group_sizes = wide_group_sizes_type.lower_padded_physical_storage(
            wide_group_sizes,
            PhysicalStoragePadding::Constant(0.0),
            block,
            mlir_context,
            location,
        )?;

        let (group_starts, group_ends) = if group_count == 0 {
            (wide_group_sizes, wide_group_sizes)
        } else {
            let zero = lower_u64_scalar_constant(0, block, location)?;
            let extent = lower_u64_scalar_constant(physical_ragged_extent, block, location)?;

            // StableHLO may reassociate a reduction, so cap every leaf first to ensure every reducer operand is at most
            // the physical extent and the saturating reducer remains associative.
            let capped_group_sizes =
                block.append_operation(stable_hlo::clamp(zero, wide_group_sizes, extent, location)?)?;
            let capped_group_sizes = capped_group_sizes.result(0)?.as_ref();
            let scalar_tensor_type = ArrayType::scalar(DataType::U64).lower(mlir_context, location)?;
            let reducer_block = mlir_context.block(&[(scalar_tensor_type, location), (scalar_tensor_type, location)]);
            let mut reducer_region = mlir_context.region();
            let mut reducer_block = reducer_region.append_block(reducer_block)?;
            let left = reducer_block.argument(0)?.as_ref();
            let right = reducer_block.argument(1)?.as_ref();
            let reducer_extent = lower_u64_scalar_constant(physical_ragged_extent, &mut reducer_block, location)?;
            let remaining = reducer_block.append_operation(stable_hlo::subtract(reducer_extent, left, location)?)?;
            let remaining = remaining.result(0)?.as_ref();
            let increment = reducer_block.append_operation(stable_hlo::minimum(right, remaining, location)?)?;
            let increment = increment.result(0)?.as_ref();
            let end = reducer_block.append_operation(stable_hlo::add(left, increment, location)?)?;
            let end = end.result(0)?.as_ref();
            reducer_block.append_operation(stable_hlo::r#return(&[end], location)?)?;

            let rank = group_sizes_type.rank();
            let mut window_dimensions = vec![1; rank];
            window_dimensions[group_axis] = group_count;
            let mut padding = vec![(0, 0); rank];
            padding[group_axis] = (group_count - 1, 0);
            let group_ends = block.append_operation(stable_hlo::reduce_window(
                &[capped_group_sizes],
                &[zero],
                &window_dimensions,
                None,
                None,
                None,
                Some(&padding),
                reducer_region,
                location,
            )?)?;
            let group_ends = group_ends.result(0)?.as_ref();
            let mut edge_padding_low = vec![0; rank];
            edge_padding_low[group_axis] = 1;
            let mut edge_padding_high = vec![0; rank];
            edge_padding_high[group_axis] = -1;
            let interior_padding = vec![0; rank];
            let group_starts = block.append_operation(stable_hlo::pad(
                group_ends,
                zero,
                edge_padding_low.as_slice(),
                edge_padding_high.as_slice(),
                interior_padding.as_slice(),
                location,
            )?)?;
            let group_starts = group_starts.result(0)?.as_ref();
            (group_starts, group_ends)
        };

        let left = lower_ragged_dot_expansion(
            input_values[0],
            left_type,
            group_starts,
            group_ends,
            group_sizes_type,
            left_ragged_axis,
            left_prefix.as_slice(),
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )?;

        let shift = |axes: &[usize]| axes.iter().map(|axis| axis + 1).collect::<Vec<_>>();

        let dot = dimensions.dot_dimensions();
        let dense_dimensions = match mode {
            RaggedDotMode::NonContracting => {
                let mut left_contracting = shift(dot.lhs_contracting_dimensions());
                left_contracting.push(0);
                let mut right_contracting = dot.rhs_contracting_dimensions().to_vec();

                // Type inference requires a right-hand side group dimension for non-contracting ragged dimensions.
                right_contracting.push(dimensions.rhs_group_dimension().unwrap());
                DotDimensionNumbers::new(
                    left_contracting,
                    right_contracting,
                    shift(dot.lhs_batching_dimensions()),
                    dot.rhs_batching_dimensions().to_vec(),
                )
            }
            RaggedDotMode::Contracting => {
                // The ragged dimension of this mode is one of the contracting dimensions.
                let position =
                    dot.lhs_contracting_dimensions().iter().position(|axis| *axis == left_ragged_axis).unwrap();
                let right_ragged_axis = dot.rhs_contracting_dimensions()[position];
                let right_prefix = dot
                    .rhs_batching_dimensions()
                    .iter()
                    .copied()
                    .chain(dot.rhs_contracting_dimensions()[..position].iter().copied())
                    .collect::<Vec<_>>();
                let right = lower_ragged_dot_expansion(
                    input_values[1],
                    right_type,
                    group_starts,
                    group_ends,
                    group_sizes_type,
                    right_ragged_axis,
                    right_prefix.as_slice(),
                    &mut context.block(),
                    context.mlir_context(),
                    context.location(),
                )?;
                let mut left_batching = vec![0];
                left_batching.extend(shift(dot.lhs_batching_dimensions()));
                let mut right_batching = vec![0];
                right_batching.extend(shift(dot.rhs_batching_dimensions()));
                return Ok(vec![lower_dot_general(
                    context,
                    [left, right],
                    [left_type.data_type(), right_type.data_type()],
                    &DotDimensionNumbers::new(
                        shift(dot.lhs_contracting_dimensions()),
                        shift(dot.rhs_contracting_dimensions()),
                        left_batching,
                        right_batching,
                    ),
                    (precision, precision),
                    None,
                    &output_types[0],
                )?]);
            }
            RaggedDotMode::Batch => unreachable!(),
        };

        Ok(vec![lower_dot_general(
            context,
            [left, input_values[1]],
            [left_type.data_type(), right_type.data_type()],
            &dense_dimensions,
            (precision, precision),
            None,
            &output_types[0],
        )?])
    }
}

/// Returns the StableHLO precision of a dot input that requests `precision`.
fn lower_input_precision(precision: DotInputPrecision) -> Precision {
    match precision {
        DotInputPrecision::Default => Precision::Default,
        DotInputPrecision::High => Precision::High,
        DotInputPrecision::Highest => Precision::Highest,
    }
}

/// Emits one `stablehlo.dot_general` of `inputs`, whose element types are `input_data_types`, with the result type
/// `output_type`. Dense dots and the dense contractions of grouped dots share it. XLA contracts `i1` inputs as
/// predicates (i.e., as the disjunction of the conjunctions of their paired elements), which is right for Boolean
/// inputs but not for one-bit integers, whose products and sums wrap like those of every other integer type. One-bit
/// integer contractions therefore compute in a `u8` carrier, which holds every set bit as one, and retain the low bit
/// of each result. Because every product of two one-bit integers is zero or one, this is also right for signed inputs,
/// whose set bit means `-1`. XLA's CPU backend also fails to compile `FP4` contractions with other result types,
/// contractions with an `FP4` result, and `FP6` contractions with an `FP6` result, and its `FP6` results lose values
/// that overflow. `FP4` and `FP6` inputs therefore contract at `f32`, which represents them exactly, and an `FP4` or
/// `FP6` result is rounded once from `f32` like an explicit conversion, as the reference backend does. An `algorithm`
/// names the element types that the contraction computes with, so its `FP4` and `FP6` inputs and result keep their
/// types.
fn lower_dot_general<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
    context: &mut LoweringContext<'b, 'c, 't, O>,
    mut inputs: [ValueRef<'b, 'c, 't>; 2],
    input_data_types: [DataType; 2],
    dimensions: &DotDimensionNumbers,
    precision: (Precision, Precision),
    algorithm: Option<stable_hlo::DotAlgorithmAttributeRef<'c, 't>>,
    output_type: &ArrayType,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let has_algorithm = algorithm.is_some();
    let carrier_data_type = |data_type: DataType| match data_type {
        DataType::I1 | DataType::U1 => DataType::U8,
        DataType::F4E2M1FN | DataType::F6E2M3FN | DataType::F6E3M2FN if !has_algorithm => DataType::F32,
        _ => data_type,
    };

    let mlir_context = context.mlir_context();
    let location = context.location();
    let output_data_type = output_type.data_type();

    // One-bit inputs with a wider integer result already contract as integers, so only one-bit results need a carrier.
    let one_bit_result = matches!(output_data_type, DataType::I1 | DataType::U1);
    for (input, data_type) in inputs.iter_mut().zip(input_data_types) {
        let carrier = carrier_data_type(data_type);
        if carrier == data_type || (matches!(data_type, DataType::I1 | DataType::U1) && !one_bit_result) {
            continue;
        }
        let input_type = input.r#type()?;
        let tensor_type = input_type.cast::<TensorTypeRef>().ok_or_else(|| ProgramError::InvalidArgument {
            message: format!("expected a ranked tensor input of a dot, got `{input_type}`"),
        })?;
        let dimensions = tensor_type.dimensions().collect::<Vec<_>>();
        let carrier_type =
            mlir_context.tensor_type(carrier.lower(mlir_context)?, &dimensions, tensor_type.encoding()?, location)?;
        let converted = context.block().append_operation(stable_hlo::convert(*input, carrier_type, location)?)?;
        *input = converted.result(0)?.as_ref();
    }

    let result_type = output_type.clone().with_data_type(carrier_data_type(output_data_type));
    let dimensions = mlir_context.stable_hlo_dot_dimensions(
        dimensions.lhs_batching_dimensions(),
        dimensions.rhs_batching_dimensions(),
        dimensions.lhs_contracting_dimensions(),
        dimensions.rhs_contracting_dimensions(),
    )?;

    let result = context.block().append_operation(stable_hlo::dot_general(
        inputs[0],
        inputs[1],
        dimensions,
        Some(precision),
        algorithm,
        context.lower_tensor_type(&result_type)?,
        location,
    )?)?;

    let result = result.result(0)?.as_ref();
    if result_type.data_type() == output_data_type {
        return Ok(result);
    }

    // Integer narrowing retains the low bit of a one-bit result and real narrowing saturates `FP4` and `FP6` overflow.
    Ok(ConvertElementTypeOperation::new(output_data_type, false).lower(
        context,
        &[result],
        &[result_type],
        std::slice::from_ref(output_type),
    )?[0])
}

/// Expands one grouped dot input into a dense group axis whose elements outside each group are masked to zero. Group
/// intervals are accumulated in `u64` and capped at the physical ragged extent so metadata arithmetic and iota indices
/// cannot wrap. The intermediate order keeps the `group_sizes` prefix axes first so every broadcast dimension is
/// monotonic, and a final transpose, when necessary, produces `[group, original axes...]` for the dense dot.
#[allow(clippy::too_many_arguments)]
fn lower_ragged_dot_expansion<'b, 'c: 'b, 't: 'c>(
    input: ValueRef<'b, 'c, 't>,
    input_type: &ArrayType,
    group_starts: ValueRef<'b, 'c, 't>,
    group_ends: ValueRef<'b, 'c, 't>,
    group_sizes_type: &ArrayType,
    ragged_axis: usize,
    prefix_axes: &[usize],
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    let group_axis = group_sizes_type.rank() - 1;
    let group_count = group_sizes_type.dimension(group_axis);

    let remaining_axes = (0..input_type.rank()).filter(|axis| !prefix_axes.contains(axis)).collect::<Vec<_>>();
    let input_permutation = prefix_axes.iter().copied().chain(remaining_axes.iter().copied()).collect::<Vec<_>>();
    let input = if input_permutation.iter().enumerate().all(|(axis, source)| axis == *source) {
        input
    } else {
        let transpose =
            block.append_operation(stable_hlo::transpose(input, input_permutation.as_slice(), location)?)?;
        transpose.result(0)?.as_ref()
    };

    let mut intermediate_dimensions = prefix_axes.iter().map(|axis| input_type.dimension(*axis)).collect::<Vec<_>>();
    intermediate_dimensions.push(group_count.clone());
    intermediate_dimensions.extend(remaining_axes.iter().map(|axis| input_type.dimension(*axis)));
    let intermediate_type = input_type.clone().with_shape(Shape::new(intermediate_dimensions));
    let intermediate_tensor_type = intermediate_type.lower(mlir_context, location)?;
    let input_broadcast_dimensions =
        (0..prefix_axes.len()).chain((prefix_axes.len() + 1)..intermediate_type.rank()).collect::<Vec<_>>();
    let input = block.append_operation(stable_hlo::broadcast(
        input,
        intermediate_tensor_type,
        input_broadcast_dimensions.as_slice(),
        location,
    )?)?;
    let input = input.result(0)?.as_ref();

    let metadata_broadcast_dimensions =
        if group_sizes_type.rank() == 1 { vec![prefix_axes.len()] } else { (0..=prefix_axes.len()).collect() };
    let metadata_type = intermediate_type.clone().with_data_type(DataType::U64);
    let physical_metadata_type = metadata_type.physical_bound_type()?;
    let physical_metadata_tensor_type = physical_metadata_type.lower(mlir_context, location)?;
    let dimension_sources = (0..metadata_type.rank()).map(|axis| (input, axis)).collect::<Vec<_>>();
    let group_starts = block.append_operation(stable_hlo::broadcast(
        group_starts,
        physical_metadata_tensor_type,
        metadata_broadcast_dimensions.as_slice(),
        location,
    )?)?;
    let group_starts = group_starts.result(0)?.as_ref();
    let group_ends = block.append_operation(stable_hlo::broadcast(
        group_ends,
        physical_metadata_tensor_type,
        metadata_broadcast_dimensions.as_slice(),
        location,
    )?)?;
    let group_ends = group_ends.result(0)?.as_ref();

    // The ragged axis never indexes the `group_sizes` prefix, so it is one of the remaining axes.
    let ragged_intermediate_axis =
        prefix_axes.len() + 1 + remaining_axes.iter().position(|axis| *axis == ragged_axis).unwrap();
    let indices =
        block.append_operation(stable_hlo::iota(physical_metadata_tensor_type, ragged_intermediate_axis, location)?)?;
    let indices = indices.result(0)?.as_ref();
    let after_start = ComparisonDirection::LessThanOrEqual.lower_comparison(group_starts, indices, block, location)?;
    let before_end = ComparisonDirection::LessThan.lower_comparison(indices, group_ends, block, location)?;
    let mask = block.append_operation(stable_hlo::and(after_start, before_end, location)?)?;
    let mask = mask.result(0)?.as_ref();
    let mask = metadata_type.with_data_type(DataType::Boolean).restore_dynamic_dimensions(
        mask,
        dimension_sources.as_slice(),
        block,
        mlir_context,
        location,
    )?;

    let zero = if intermediate_type.static_shape().is_some() {
        intermediate_type.lower_i64_splat(0, block, location)?
    } else {
        let false_mask = block.append_operation(stable_hlo::xor(mask, mask, location)?)?;
        let false_mask = false_mask.result(0)?.as_ref();
        let zero = block.append_operation(stable_hlo::convert(false_mask, intermediate_tensor_type, location)?)?;
        zero.result(0)?.as_ref()
    };

    let masked = block.append_operation(stable_hlo::select(mask, input, zero, location)?)?;
    let masked = masked.result(0)?.as_ref();

    let labels = prefix_axes
        .iter()
        .copied()
        .map(Some)
        .chain(std::iter::once(None))
        .chain(remaining_axes.iter().copied().map(Some))
        .collect::<Vec<_>>();

    // The labels hold the group axis and every input axis exactly once by construction.
    let final_permutation = std::iter::once(labels.iter().position(Option::is_none).unwrap())
        .chain((0..input_type.rank()).map(|axis| labels.iter().position(|label| *label == Some(axis)).unwrap()))
        .collect::<Vec<_>>();

    if final_permutation.iter().enumerate().all(|(axis, source)| axis == *source) {
        Ok(masked)
    } else {
        let expanded =
            block.append_operation(stable_hlo::transpose(masked, final_permutation.as_slice(), location)?)?;
        Ok(expanded.result(0)?.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, ArrayOperation, Complex, ConvertElementType, Dimension, DimensionBounds, DimensionVariable,
        Dot, DotAlgorithm, Einsum, EinsumOptions, EinsumPathStep, EinsumPathStrategy, EinsumSpecification,
        MeshAxisType, Operation as CoreOperation, Placeholder, ProgramBuilder as ArrayIrProgramBuilder,
        ProjectedContext, RaggedDot, RaggedDotDimensionNumbers, Sharding, ShardingDimension, Typed, bf16,
        differentiate_at, einsum, f8e4m3fn, f8e5m2, f16,
    };
    use ryft_pjrt::{Error as PjrtError, Program as PjrtProgram};

    use crate::lowering::tests::{
        MixedValue, ProgramBuilder, dynamic_dimension, execute_mixed_program, unproject_plain_program,
    };
    use crate::sessions::tests::{domain_mesh, two_device_mesh};
    use crate::tests::{cpu_client, execution_client, replicated_array, test_compilation_options, values_to_bytes};
    use crate::{
        Array, ArrayConstant, ArrayTracer, CompilationOptions, Constant, LoweringOptions, Operation,
        ProgramLoweringExtension, Session, SessionCompilationOptions, TracedProgram, Type, trace,
    };

    use super::*;

    /// Lowers one dense dot of inputs with the provided types for the PJRT platform named `target_platform`.
    fn lowered_dot_module(
        operation: DotOperation,
        left_type: ArrayType,
        right_type: ArrayType,
        target_platform: Option<&str>,
    ) -> Result<String, Error> {
        lowered_dot_module_with_options(
            operation,
            left_type,
            right_type,
            LoweringOptions::new().with_target_platform(target_platform),
        )
    }

    /// Lowers a single contraction with the supplied module defaults.
    fn lowered_dot_module_with_options(
        operation: DotOperation,
        left_type: ArrayType,
        right_type: ArrayType,
        options: LoweringOptions,
    ) -> Result<String, Error> {
        let output_types = operation.infer_output_types(&[left_type.clone(), right_type.clone()], &[])?;
        let mut builder = ProgramBuilder::new();
        let left = builder.add_input(left_type.clone());
        let right = builder.add_input(right_type.clone());
        let output = builder.add_instruction(operation, Vec::new(), vec![left, right], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 2],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        let input_types = vec![left_type, right_type];
        program
            .to_mlir(
                "main",
                &options
                    .without_pruning()
                    .with_input_types(&input_types)
                    .with_output_types(&output_types)
                    .without_boundary_shardings(),
            )
            .map(|module| module.into_stable_hlo())
    }

    /// Lowers one grouped dot signature using `strategy`.
    fn lowered_ragged_dot_module_for(
        dimensions: RaggedDotDimensionNumbers,
        left_type: ArrayType,
        right_type: ArrayType,
        group_sizes_type: ArrayType,
        strategy: RaggedDotLoweringStrategy,
    ) -> Result<String, Error> {
        let options = LoweringOptions::new().with_ragged_dot_lowering_strategy(strategy);
        lowered_ragged_dot_module_with_options(dimensions, left_type, right_type, group_sizes_type, options)
    }

    /// Lowers one grouped dot signature using `options`.
    fn lowered_ragged_dot_module_with_options(
        dimensions: RaggedDotDimensionNumbers,
        left_type: ArrayType,
        right_type: ArrayType,
        group_sizes_type: ArrayType,
        options: LoweringOptions,
    ) -> Result<String, Error> {
        let mut builder = ProgramBuilder::new();
        let left = builder.add_input(left_type);
        let right = builder.add_input(right_type);
        let group_sizes = builder.add_input(group_sizes_type);
        let output = builder.add_instruction(
            ArrayOperation::RaggedDot(RaggedDotOperation::new(dimensions)),
            Vec::new(),
            vec![left, right, group_sizes],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 3],
            vec![Placeholder],
        )?;
        unproject_plain_program(program).to_rendered_mlir("main", &options.without_pruning())
    }

    /// Lowers the basic non-contracting grouped matrix form using `strategy`.
    fn lowered_ragged_dot_module(strategy: RaggedDotLoweringStrategy) -> Result<String, Error> {
        lowered_ragged_dot_module_for(
            RaggedDotDimensionNumbers::matmul(),
            ArrayType::new_static(DataType::F32, [5, 2]),
            ArrayType::new_static(DataType::F32, [3, 2, 1]),
            ArrayType::new_static(DataType::I32, [3]),
            strategy,
        )
    }

    #[test]
    fn test_dot_operation_lower() -> Result<(), Error> {
        // A batched matrix multiplication lowers to one `stablehlo.dot_general` with its batching and contracting
        // dimensions and default per-input precisions.
        let dimensions = DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]);
        assert_eq!(
            lowered_dot_module(
                DotOperation::new(dimensions.clone()),
                ArrayType::new_static(DataType::F32, [2, 2, 3]),
                ArrayType::new_static(DataType::F32, [2, 3, 2]),
                None,
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x2x3xf32>, %arg1: tensor<2x3x2xf32>) -> tensor<2x2x2xf32> {
                    %0 = stablehlo.dot_general %arg0, %arg1, batching_dims = [0] x [0], contracting_dims = [2] x [1], \
                    precision = [DEFAULT, DEFAULT] : (tensor<2x2x3xf32>, tensor<2x3x2xf32>) -> tensor<2x2x2xf32>
                    return %0 : tensor<2x2x2xf32>
                  }
                }
            "},
        );

        // Every product and sum below is exact, so both backends agree bit for bit.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let left_values = (0..12).map(|value| (value % 5) as f32 - 2.0).collect::<Vec<_>>();
        let right_values = (0..12).map(|value| (value % 3) as f32 - 1.0).collect::<Vec<_>>();
        let reference_left = CoreArray::from_elements(ArrayType::new_static(DataType::F32, [2, 2, 3]), &left_values)?;
        let reference_right = CoreArray::from_elements(ArrayType::new_static(DataType::F32, [2, 3, 2]), &right_values)?;
        let reference_product = reference_left.dot(&reference_right, &dimensions)?;
        let left = replicated_array(&session, &mesh, DataType::F32, &[2, 2, 3], &values_to_bytes(&left_values));
        let right = replicated_array(&session, &mesh, DataType::F32, &[2, 3, 2], &values_to_bytes(&right_values));
        let product = left.dot(&right, &dimensions)?;
        assert_eq!(product.r#type().shape(), reference_product.r#type().shape());
        assert_eq!(product.copy_to_host_bytes()?, reference_product.logical_bytes());
        Ok(())
    }

    #[test]
    fn test_dot_operation_lower_with_proven_dynamic_dimensions() -> Result<(), Error> {
        // A dynamic dimension whose bounds admit one extent contracts with the static dimension of that extent.
        let proven = DimensionVariable::new("proven", DimensionBounds::new(2, Some(3))?);
        let left_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), Dimension::Dynamic(proven)]));
        let right_type = ArrayType::new_static(DataType::F32, [2, 2]);
        let mut builder = ProgramBuilder::new();
        let left = builder.add_input(left_type.clone());
        let right = builder.add_input(right_type.clone());
        let operation = DotOperation::new(DotDimensionNumbers::matmul());
        let output = builder.add_instruction(operation, Vec::new(), vec![left, right], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 2],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>, %arg2: tensor<i32>) -> tensor<2x2xf32> {
                    %0 = stablehlo.set_dimension_size %arg0, %arg2, dim = 1 : (tensor<2x2xf32>, tensor<i32>) -> tensor<2x?xf32, #stablehlo.bounds<?, 2>>
                    %1 = stablehlo.dot_general %0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<2x?xf32, #stablehlo.bounds<?, 2>>, tensor<2x2xf32>) -> tensor<2x2xf32>
                    return %1 : tensor<2x2xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dot_operation_lower_with_dynamic_batching_dimensions() -> Result<(), Error> {
        // A bounded dynamic batching dimension contracts only its live batch items and keeps its runtime extent, even
        // when the padded batch items of the allocations hold garbage.
        let batch = dynamic_dimension("batch", Some(4));
        let dimensions = DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]);
        let mut builder = ProgramBuilder::new();
        let left =
            builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![batch.clone(), 1.into(), 2.into()])));
        let right = builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![batch, 2.into(), 1.into()])));
        let output = builder.add_instruction(DotOperation::new(dimensions), Vec::new(), vec![left, right], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 2],
            vec![Placeholder],
        )?;
        let outputs = execute_mixed_program(
            cpu_client(1),
            &unproject_plain_program(program),
            &[
                MixedValue::Array(vec![1.0, 2.0, 3.0, 4.0, 99.0, 99.0], vec![3, 1, 2]),
                MixedValue::Array(vec![5.0, 6.0, 7.0, 8.0, -99.0, -99.0], vec![3, 2, 1]),
            ],
            &[2, 2],
            None,
        )?;
        assert_eq!(outputs, [MixedValue::Array(vec![17.0, 53.0], vec![2, 1, 1]), MixedValue::Dimension(2)]);
        Ok(())
    }

    #[test]
    fn test_dot_operation_lower_with_accumulation_type() -> Result<(), Error> {
        // A dot with an accumulation type lowers to a `stablehlo.dot_general` whose result type is the accumulation
        // type, as XLA's `preferred_element_type` contract requires, with the operands kept at their narrow element
        // type.
        let input_type =
            ArrayType::new(DataType::F8E4M3FN, Shape::new(vec![Dimension::Static(2), Dimension::Static(2)]));
        let mut builder = ProgramBuilder::new();
        let left = builder.add_input(input_type.clone());
        let right = builder.add_input(input_type.clone());
        let operation = DotOperation::new(DotDimensionNumbers::matmul()).with_accumulation_type(DataType::F32);
        let output = builder.add_instruction(operation, Vec::new(), vec![left, right], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 2],
            vec![Placeholder],
        )?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;

        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2x2xf8E4M3FN>, %arg1: tensor<2x2xf8E4M3FN>) -> tensor<2x2xf32> {
                    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<2x2xf8E4M3FN>, tensor<2x2xf8E4M3FN>) -> tensor<2x2xf32>
                    return %0 : tensor<2x2xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dot_operation_lower_with_accumulation_type_matches_reference_backend() -> Result<(), Error> {
        // The inputs stay `f8e4m3fn` on device and the contraction accumulates at `f32`. Every value is exactly
        // representable in `f8e4m3fn` and every product and sum is exact in `f32`, so both backends are exact.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let input_type = ArrayType::new_static(DataType::F8E4M3FN, [2, 2]);
        let reference_left = CoreArray::from_elements(
            input_type.clone(),
            &[0.5f64, 1.0, 1.5, 2.0].into_iter().map(f8e4m3fn::from_f64).collect::<Result<Vec<_>, _>>()?,
        )?;
        let reference_right = CoreArray::from_elements(
            input_type,
            &[1f64, 0.5, 0.5, 1.0].into_iter().map(f8e4m3fn::from_f64).collect::<Result<Vec<_>, _>>()?,
        )?;
        let left = replicated_array(&session, &mesh, DataType::F8E4M3FN, &[2, 2], &reference_left.logical_bytes());
        let right = replicated_array(&session, &mesh, DataType::F8E4M3FN, &[2, 2], &reference_right.logical_bytes());

        let product = left.dot_with_accumulation_type(&right, &DotDimensionNumbers::matmul(), DataType::F32)?;
        let reference_product = reference_left.dot_with_accumulation_type(
            &reference_right,
            &DotDimensionNumbers::matmul(),
            DataType::F32,
        )?;
        assert_eq!(
            product.r#type().into_owned(),
            ArrayType::new_static(DataType::F32, [2, 2])
                .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 2))?,
        );
        assert_eq!(product.copy_to_host_bytes()?, values_to_bytes(&[1f32, 1.25, 2.5, 2.75]));
        assert_eq!(product.copy_to_host_bytes()?, reference_product.logical_bytes());
        Ok(())
    }

    #[test]
    fn test_dot_operation_lower_with_narrower_accumulation_type_matches_reference_backend() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The three terms `2⁻¹²` sum to three quarters of the distance from `1` to the next `f16` value, so a sum
        // that accumulates at `f32` and rounds once is `1 + 2⁻¹⁰`.
        let reference_left = CoreArray::vector(vec![1.0f32, 0.000_244_140_63, 0.000_244_140_63, 0.000_244_140_63])?;
        let reference_right = CoreArray::vector(vec![1.0f32; 4])?;
        let left = replicated_array(&session, &mesh, DataType::F32, &[4], &reference_left.logical_bytes());
        let right = replicated_array(&session, &mesh, DataType::F32, &[4], &reference_right.logical_bytes());
        let dimensions = DotDimensionNumbers::inner_product();
        let product = left.dot_with_accumulation_type(&right, &dimensions, DataType::F16)?;
        let reference_product =
            reference_left.dot_with_accumulation_type(&reference_right, &dimensions, DataType::F16)?;
        assert_eq!(product.copy_to_host_bytes()?, values_to_bytes(&[f16::from_f32(1.000_976_6)]));
        assert_eq!(product.copy_to_host_bytes()?, reference_product.logical_bytes());
        Ok(())
    }

    #[test]
    fn test_dot_operation_lower_with_distinct_f8_inputs_matches_reference_backend() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Two distinct 8-bit input types stay as they are on device and the contraction accumulates at the requested
        // type. Every value is exactly representable, so `[0.5, 1.0] · [2.0, 4.0] = 5` on both backends.
        let reference_left = CoreArray::from_elements(
            ArrayType::new_static(DataType::F8E4M3FN, [2]),
            &[0.5f64, 1.0].into_iter().map(f8e4m3fn::from_f64).collect::<Result<Vec<_>, _>>()?,
        )?;
        let reference_right = CoreArray::from_elements(
            ArrayType::new_static(DataType::F8E5M2, [2]),
            &[2.0f64, 4.0].into_iter().map(f8e5m2::from_f64).collect::<Result<Vec<_>, _>>()?,
        )?;
        let left = replicated_array(&session, &mesh, DataType::F8E4M3FN, &[2], &reference_left.logical_bytes());
        let right = replicated_array(&session, &mesh, DataType::F8E5M2, &[2], &reference_right.logical_bytes());
        let dimensions = DotDimensionNumbers::inner_product();
        let product = left.dot_with_accumulation_type(&right, &dimensions, DataType::BF16)?;
        let reference_product =
            reference_left.dot_with_accumulation_type(&reference_right, &dimensions, DataType::BF16)?;
        assert_eq!(product.copy_to_host_bytes()?, values_to_bytes(&[bf16::from_f32(5.0)]));
        assert_eq!(product.copy_to_host_bytes()?, reference_product.logical_bytes());
        Ok(())
    }

    #[test]
    fn test_dot_operation_lower_with_default_f32_dot_precision() -> Result<(), Error> {
        let options = LoweringOptions::new().with_default_f32_dot_precision(DotInputPrecision::Highest);
        let matrix = ArrayType::new_static(DataType::F32, [2, 2]);
        assert_eq!(
            lowered_dot_module_with_options(DotOperation::matmul(), matrix.clone(), matrix.clone(), options.clone())?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>) -> tensor<2x2xf32> {
                    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], \
                    precision = [HIGHEST, HIGHEST] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
                    return %0 : tensor<2x2xf32>
                  }
                }
            "},
        );

        // Preserve a complete precision request even when one or both per-input flags are default.
        for operation in [
            DotOperation::matmul().with_precision((DotInputPrecision::Default, DotInputPrecision::High)),
            DotOperation::matmul().with_precision(DotAlgorithmPreset::TF32_TF32_F32),
            DotOperation::matmul().with_precision(DotAlgorithm::new(DataType::F32, DataType::F32, DataType::F32)),
        ] {
            assert_eq!(
                lowered_dot_module_with_options(operation.clone(), matrix.clone(), matrix.clone(), options.clone())?,
                lowered_dot_module(operation, matrix.clone(), matrix.clone(), None)?,
            );
        }

        // An `F32` accumulator alone does not request `F32` input precision.
        let small = ArrayType::new_static(DataType::BF16, [2, 2]);
        let operation = DotOperation::matmul().with_accumulation_type(DataType::F32);
        assert_eq!(
            lowered_dot_module_with_options(operation.clone(), small.clone(), small.clone(), options)?,
            lowered_dot_module(operation, small.clone(), small, None)?,
        );
        Ok(())
    }

    #[test]
    fn test_dot_operation_lower_with_precision() -> Result<(), Error> {
        // Per-input precisions lower to the `precision_config` of the contraction without any conversions.
        let f32_type = ArrayType::new_static(DataType::F32, [2, 2]);
        assert_eq!(
            lowered_dot_module(
                DotOperation::matmul().with_precision((DotInputPrecision::High, DotInputPrecision::Highest)),
                f32_type.clone(),
                f32_type.clone(),
                None,
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>) -> tensor<2x2xf32> {
                    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], \
                    precision = [HIGH, HIGHEST] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
                    return %0 : tensor<2x2xf32>
                  }
                }
            "},
        );

        // A preset converts the inputs that it does not compute with, accumulates at its accumulation type, and
        // converts the result to the output type.
        let f64_type = ArrayType::new_static(DataType::F64, [2, 2]);
        assert_eq!(
            lowered_dot_module(
                DotOperation::matmul().with_precision(DotAlgorithmPreset::BF16_BF16_F32),
                f64_type.clone(),
                f64_type,
                None,
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x2xf64>, %arg1: tensor<2x2xf64>) -> tensor<2x2xf64> {
                    %0 = stablehlo.convert %arg0 : (tensor<2x2xf64>) -> tensor<2x2xbf16>
                    %1 = stablehlo.convert %arg1 : (tensor<2x2xf64>) -> tensor<2x2xbf16>
                    %2 = stablehlo.dot_general %0, %1, contracting_dims = [1] x [0], \
                    precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = bf16, \
                    rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, \
                    rhs_component_count = 1, num_primitive_operations = 1, \
                    allow_imprecise_accumulation = false> : (tensor<2x2xbf16>, tensor<2x2xbf16>) -> tensor<2x2xf32>
                    %3 = stablehlo.convert %2 : (tensor<2x2xf32>) -> tensor<2x2xf64>
                    return %3 : tensor<2x2xf64>
                  }
                }
            "},
        );

        // The `BF16_BF16_F32` preset computes with inputs that are stored as `f32`, so it emits no conversions for
        // them. A CPU target converts them non-etheless, because XLA's CPU compiler would otherwise contract the stored
        // inputs of larger matrix products.
        assert_eq!(
            lowered_dot_module(
                DotOperation::matmul().with_precision(DotAlgorithmPreset::BF16_BF16_F32),
                f32_type.clone(),
                f32_type.clone(),
                Some("cuda"),
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>) -> tensor<2x2xf32> {
                    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], \
                    precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = bf16, \
                    rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, \
                    rhs_component_count = 1, num_primitive_operations = 1, \
                    allow_imprecise_accumulation = false> : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
                    return %0 : tensor<2x2xf32>
                  }
                }
            "},
        );
        assert_eq!(
            lowered_dot_module(
                DotOperation::matmul().with_precision(DotAlgorithmPreset::BF16_BF16_F32),
                f32_type.clone(),
                f32_type.clone(),
                Some("cpu"),
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>) -> tensor<2x2xf32> {
                    %0 = stablehlo.convert %arg0 : (tensor<2x2xf32>) -> tensor<2x2xbf16>
                    %1 = stablehlo.convert %arg1 : (tensor<2x2xf32>) -> tensor<2x2xbf16>
                    %2 = stablehlo.dot_general %0, %1, contracting_dims = [1] x [0], \
                    precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = bf16, \
                    rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, \
                    rhs_component_count = 1, num_primitive_operations = 1, \
                    allow_imprecise_accumulation = false> : (tensor<2x2xbf16>, tensor<2x2xbf16>) -> tensor<2x2xf32>
                    return %2 : tensor<2x2xf32>
                  }
                }
            "},
        );

        // The `Any_F8` presets name the two 8-bit input types, declare `f32` accumulation, and produce a listed
        // output type directly.
        assert_eq!(
            lowered_dot_module(
                DotOperation::matmul()
                    .with_precision(DotAlgorithmPreset::Any_F8_Any_F8_F32_Fast_Accumulation)
                    .with_accumulation_type(DataType::BF16),
                ArrayType::new_static(DataType::F8E4M3FN, [2, 2]),
                ArrayType::new_static(DataType::F8E5M2, [2, 2]),
                None,
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x2xf8E4M3FN>, %arg1: tensor<2x2xf8E5M2>) -> tensor<2x2xbf16> {
                    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], \
                    precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = f8E4M3FN, \
                    rhs_precision_type = f8E5M2, accumulation_type = f32, lhs_component_count = 1, \
                    rhs_component_count = 1, num_primitive_operations = 1, \
                    allow_imprecise_accumulation = true> : (tensor<2x2xf8E4M3FN>, tensor<2x2xf8E5M2>) -> \
                    tensor<2x2xbf16>
                    return %0 : tensor<2x2xbf16>
                  }
                }
            "},
        );

        // An explicit algorithm converts the inputs to its precision types and lowers all of its fields.
        assert_eq!(
            lowered_dot_module(
                DotOperation::matmul().with_precision(
                    DotAlgorithm::new(DataType::BF16, DataType::BF16, DataType::F32).with_primitive_operation_count(3),
                ),
                f32_type.clone(),
                f32_type.clone(),
                None,
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>) -> tensor<2x2xf32> {
                    %0 = stablehlo.convert %arg0 : (tensor<2x2xf32>) -> tensor<2x2xbf16>
                    %1 = stablehlo.convert %arg1 : (tensor<2x2xf32>) -> tensor<2x2xbf16>
                    %2 = stablehlo.dot_general %0, %1, contracting_dims = [1] x [0], \
                    precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = bf16, \
                    rhs_precision_type = bf16, accumulation_type = f32, lhs_component_count = 1, \
                    rhs_component_count = 1, num_primitive_operations = 3, \
                    allow_imprecise_accumulation = false> : (tensor<2x2xbf16>, tensor<2x2xbf16>) -> tensor<2x2xf32>
                    return %2 : tensor<2x2xf32>
                  }
                }
            "},
        );

        // The `TensorFloat-32` presets lower to the `tf32` precision type, which no array element type represents.
        assert_eq!(
            lowered_dot_module(
                DotOperation::matmul().with_precision(DotAlgorithmPreset::TF32_TF32_F32_X3),
                f32_type.clone(),
                f32_type.clone(),
                Some("cuda"),
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>) -> tensor<2x2xf32> {
                    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], \
                    precision = [DEFAULT, DEFAULT], algorithm = <lhs_precision_type = tf32, \
                    rhs_precision_type = tf32, accumulation_type = f32, lhs_component_count = 1, \
                    rhs_component_count = 1, num_primitive_operations = 3, \
                    allow_imprecise_accumulation = false> : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
                    return %0 : tensor<2x2xf32>
                  }
                }
            "},
        );

        // StableHLO verifies that an algorithm is known to be supported on some hardware, so an explicit algorithm
        // outside that set fails the verification of the lowered module.
        assert!(matches!(
            lowered_dot_module(
                DotOperation::matmul().with_precision(
                    DotAlgorithm::new(DataType::F16, DataType::BF16, DataType::F32).with_component_counts(2, 3),
                ),
                f32_type.clone(),
                f32_type,
                None,
            ),
            Err(Error::Lowering(LoweringError::ModuleVerificationFailed { diagnostic }))
                if diagnostic == "dot algorithm not known to be supported on any hardware: {lhs:'f16', rhs:'bf16', \
                    accum:'f32', lhs_components:2, rhs_components:3, primitive_ops:1, imprecise:0}",
        ));
        Ok(())
    }

    #[test]
    fn test_dot_operation_lower_with_precision_matches_reference_backend() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The `bf16` preset rounds its `f64` inputs to `bf16`, where `1 + 2⁻¹⁰` becomes `1`, accumulates at `f32`,
        // and converts the result to the `f64` output type. Every remaining value is exact, so both backends are.
        let reference_left = CoreArray::vector(vec![1.0009765625f64, 2.0])?;
        let reference_right = CoreArray::vector(vec![1.0f64, 1.0])?;
        let left = replicated_array(&session, &mesh, DataType::F64, &[2], &reference_left.logical_bytes());
        let right = replicated_array(&session, &mesh, DataType::F64, &[2], &reference_right.logical_bytes());
        let dimensions = DotDimensionNumbers::inner_product();
        let product = left.dot_with_precision(&right, &dimensions, DotAlgorithmPreset::BF16_BF16_F32.into())?;
        let reference_product = reference_left.dot_with_precision(
            &reference_right,
            &dimensions,
            DotAlgorithmPreset::BF16_BF16_F32.into(),
        )?;
        assert_eq!(product.copy_to_host_bytes()?, values_to_bytes(&[3.0f64]));
        assert_eq!(product.copy_to_host_bytes()?, reference_product.logical_bytes());

        // The same preset also rounds inputs that are stored as `f32`, where the tie `33685504` rounds to `2²⁵` at
        // `bf16`.
        let reference_stored = CoreArray::vector(vec![33685504.0f32])?;
        let reference_unit = CoreArray::vector(vec![1.0f32])?;
        let stored = replicated_array(&session, &mesh, DataType::F32, &[1], &reference_stored.logical_bytes());
        let unit = replicated_array(&session, &mesh, DataType::F32, &[1], &reference_unit.logical_bytes());
        let product = stored.dot_with_precision(&unit, &dimensions, DotAlgorithmPreset::BF16_BF16_F32.into())?;
        let reference_product = reference_stored.dot_with_precision(
            &reference_unit,
            &dimensions,
            DotAlgorithmPreset::BF16_BF16_F32.into(),
        )?;
        assert_eq!(product.copy_to_host_bytes()?, values_to_bytes(&[33554432.0f32]));
        assert_eq!(product.copy_to_host_bytes()?, reference_product.logical_bytes());

        // XLA rounds such inputs on GPUs for every contraction. Its CPU compiler contracts the stored inputs of larger
        // matrix products (e.g., of two `8 × 8` matrices), which is why the lowering converts them for a CPU target.
        let reference_stored = CoreArray::matrix(8, 8, vec![1.0 + 2f32.powi(-10); 64])?;
        let reference_unit = CoreArray::matrix(8, 8, vec![1.0f32; 64])?;
        let stored = replicated_array(&session, &mesh, DataType::F32, &[8, 8], &reference_stored.logical_bytes());
        let unit = replicated_array(&session, &mesh, DataType::F32, &[8, 8], &reference_unit.logical_bytes());
        let matmul = DotDimensionNumbers::matmul();
        let product = stored.dot_with_precision(&unit, &matmul, DotAlgorithmPreset::BF16_BF16_F32.into())?;
        let reference_product =
            reference_stored.dot_with_precision(&reference_unit, &matmul, DotAlgorithmPreset::BF16_BF16_F32.into())?;
        assert_eq!(product.copy_to_host_bytes()?, values_to_bytes(&[8.0f32; 64]));
        assert_eq!(product.copy_to_host_bytes()?, reference_product.logical_bytes());

        // Per-input precisions are hints that the CPU backend ignores.
        let product = left.dot_with_precision(&right, &dimensions, DotInputPrecision::Highest.into())?;
        assert_eq!(product.copy_to_host_bytes()?, values_to_bytes(&[3.0009765625f64]));

        // A preset converts its result like an explicit conversion, which saturates `(-1) · (-1) + (-1) · (-1) = 2` to
        // `0` at `i1`, where a plain `stablehlo.convert` would test it for non-zero.
        let reference_bits = CoreArray::vector(vec![-1f32, -1.0])?.convert_element_type(DataType::I1)?;
        let bits = replicated_array(&session, &mesh, DataType::I1, &[2], &reference_bits.logical_bytes());
        let precision = DotPrecision::from(DotAlgorithmPreset::F32_F32_F32);
        let product = bits.dot_with_precision(&bits, &dimensions, precision)?;
        let reference_product = reference_bits.dot_with_precision(&reference_bits, &dimensions, precision)?;
        assert_eq!(reference_product, CoreArray::scalar(0f32)?.convert_element_type(DataType::I1)?);
        assert_eq!(product.copy_to_host_bytes()?, reference_product.logical_bytes());
        Ok(())
    }

    #[test]
    fn test_dot_operation_lower_rejects_unsupported_algorithms_on_cpu() -> Result<(), Error> {
        let f32_type = ArrayType::new_static(DataType::F32, [2, 2]);
        let f8_type = ArrayType::new_static(DataType::F8E4M3FN, [2, 2]);

        // The CPU compiler ignores algorithms, so a CPU target accepts only the presets whose results it reproduces.
        for preset in [
            DotAlgorithmPreset::F16_F16_F16,
            DotAlgorithmPreset::F32_F32_F32,
            DotAlgorithmPreset::F64_F64_F64,
            DotAlgorithmPreset::BF16_BF16_F32,
            DotAlgorithmPreset::BF16_BF16_F32_X3,
            DotAlgorithmPreset::BF16_BF16_F32_X6,
        ] {
            let operation = DotOperation::matmul().with_precision(preset);
            lowered_dot_module(operation, f32_type.clone(), f32_type.clone(), Some("cpu"))?;
        }
        for preset in [
            DotAlgorithmPreset::F16_F16_F32,
            DotAlgorithmPreset::BF16_BF16_BF16,
            DotAlgorithmPreset::BF16_BF16_F32_X9,
            DotAlgorithmPreset::TF32_TF32_F32,
            DotAlgorithmPreset::TF32_TF32_F32_X3,
        ] {
            let operation = DotOperation::matmul().with_precision(preset);
            assert!(matches!(
                lowered_dot_module(operation, f32_type.clone(), f32_type.clone(), Some("cpu")),
                Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                    if operation == DOT_OPERATION_NAME
                        && reason == format!("the algorithm `{preset}` is not supported on CPU"),
            ));
        }
        for preset in [
            DotAlgorithmPreset::Any_F8_Any_F8_F32,
            DotAlgorithmPreset::Any_F8_Any_F8_F32_Fast_Accumulation,
            DotAlgorithmPreset::Any_F8_Any_F8_Any,
            DotAlgorithmPreset::Any_F8_Any_F8_Any_Fast_Accumulation,
        ] {
            let operation = DotOperation::matmul().with_precision(preset).with_accumulation_type(DataType::F32);
            assert!(matches!(
                lowered_dot_module(operation, f8_type.clone(), f8_type.clone(), Some("cpu")),
                Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                    if operation == DOT_OPERATION_NAME
                        && reason == format!("the algorithm `{preset}` is not supported on CPU"),
            ));
        }

        // Explicit algorithms are rejected on CPU as well, while per-input precisions are always accepted.
        let algorithm = DotAlgorithm::new(DataType::F32, DataType::F32, DataType::F32);
        assert!(matches!(
            lowered_dot_module(
                DotOperation::matmul().with_precision(algorithm),
                f32_type.clone(),
                f32_type.clone(),
                Some("cpu"),
            ),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == DOT_OPERATION_NAME
                    && reason == format!("the algorithm `{algorithm}` is not supported on CPU"),
        ));
        let operation = DotOperation::matmul().with_precision(DotInputPrecision::Highest);
        lowered_dot_module(operation, f32_type.clone(), f32_type, Some("cpu"))?;
        Ok(())
    }

    #[test]
    fn test_ragged_dot_operation_lower() -> Result<(), Error> {
        let decomposition = lowered_ragged_dot_module(RaggedDotLoweringStrategy::Decomposition)?;
        assert_eq!(
            decomposition,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<5x2xf32>, \
                  %arg1: tensor<3x2x1xf32>, %arg2: tensor<3xi32>) -> tensor<5x1xf32> {
                    %0 = stablehlo.subtract %arg2, %arg2 : tensor<3xi32>
                    %1 = stablehlo.maximum %arg2, %0 : tensor<3xi32>
                    %2 = stablehlo.convert %1 : (tensor<3xi32>) -> tensor<3xui64>
                    %c = stablehlo.constant dense<0> : tensor<ui64>
                    %c_0 = stablehlo.constant dense<5> : tensor<ui64>
                    %3 = stablehlo.clamp %c, %2, %c_0 : \
                    (tensor<ui64>, tensor<3xui64>, tensor<ui64>) -> tensor<3xui64>
                    %4 = \"stablehlo.reduce_window\"(%3, %c) \
                    <{padding = dense<[[2, 0]]> : tensor<1x2xi64>, window_dimensions = array<i64: 3>}> ({
                    ^bb0(%arg3: tensor<ui64>, %arg4: tensor<ui64>):
                      %c_1 = stablehlo.constant dense<5> : tensor<ui64>
                      %16 = stablehlo.subtract %c_1, %arg3 : tensor<ui64>
                      %17 = stablehlo.minimum %arg4, %16 : tensor<ui64>
                      %18 = stablehlo.add %arg3, %17 : tensor<ui64>
                      stablehlo.return %18 : tensor<ui64>
                    }) : (tensor<3xui64>, tensor<ui64>) -> tensor<3xui64>
                    %5 = stablehlo.pad %4, %c, low = [1], high = [-1], interior = [0] : \
                    (tensor<3xui64>, tensor<ui64>) -> tensor<3xui64>
                    %6 = stablehlo.broadcast_in_dim %arg0, dims = [1, 2] : (tensor<5x2xf32>) -> tensor<3x5x2xf32>
                    %7 = stablehlo.broadcast_in_dim %5, dims = [0] : (tensor<3xui64>) -> tensor<3x5x2xui64>
                    %8 = stablehlo.broadcast_in_dim %4, dims = [0] : (tensor<3xui64>) -> tensor<3x5x2xui64>
                    %9 = stablehlo.iota dim = 1 : tensor<3x5x2xui64>
                    %10 = stablehlo.compare LE, %7, %9, UNSIGNED : \
                    (tensor<3x5x2xui64>, tensor<3x5x2xui64>) -> tensor<3x5x2xi1>
                    %11 = stablehlo.compare LT, %9, %8, UNSIGNED : \
                    (tensor<3x5x2xui64>, tensor<3x5x2xui64>) -> tensor<3x5x2xi1>
                    %12 = stablehlo.and %10, %11 : tensor<3x5x2xi1>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %13 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<3x5x2xf32>
                    %14 = stablehlo.select %12, %6, %13 : tensor<3x5x2xi1>, tensor<3x5x2xf32>
                    %15 = stablehlo.dot_general %14, %arg1, contracting_dims = [2, 0] x [1, 0], \
                    precision = [DEFAULT, DEFAULT] : \
                    (tensor<3x5x2xf32>, tensor<3x2x1xf32>) -> tensor<5x1xf32>
                    return %15 : tensor<5x1xf32>
                  }
                }
            "},
        );

        let instruction = lowered_ragged_dot_module(RaggedDotLoweringStrategy::Instruction)?;
        assert_eq!(
            instruction,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<5x2xf32>, \
                  %arg1: tensor<3x2x1xf32>, %arg2: tensor<3xi32>) -> tensor<5x1xf32> {
                    %0 = \"chlo.ragged_dot\"(%arg0, %arg1, %arg2) \
                    <{precision_config = [#chlo<precision DEFAULT>, #chlo<precision DEFAULT>], \
                    ragged_dot_dimension_numbers = \
                    #chlo.ragged_dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1], \
                    lhs_ragged_dimensions = [0], rhs_group_dimensions = [0]>}> : \
                    (tensor<5x2xf32>, tensor<3x2x1xf32>, tensor<3xi32>) -> tensor<5x1xf32>
                    return %0 : tensor<5x1xf32>
                  }
                }
            "},
        );

        let contracting_dimensions =
            RaggedDotDimensionNumbers::new(DotDimensionNumbers::new(vec![1], vec![0], Vec::new(), Vec::new()), 1, None);
        let contracting = lowered_ragged_dot_module_for(
            contracting_dimensions.clone(),
            ArrayType::new_static(DataType::F32, [2, 5]),
            ArrayType::new_static(DataType::F32, [5, 1]),
            ArrayType::new_static(DataType::I32, [3]),
            RaggedDotLoweringStrategy::Decomposition,
        )?;
        assert_eq!(
            contracting,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x5xf32>, \
                  %arg1: tensor<5x1xf32>, %arg2: tensor<3xi32>) -> tensor<3x2x1xf32> {
                    %0 = stablehlo.subtract %arg2, %arg2 : tensor<3xi32>
                    %1 = stablehlo.maximum %arg2, %0 : tensor<3xi32>
                    %2 = stablehlo.convert %1 : (tensor<3xi32>) -> tensor<3xui64>
                    %c = stablehlo.constant dense<0> : tensor<ui64>
                    %c_0 = stablehlo.constant dense<5> : tensor<ui64>
                    %3 = stablehlo.clamp %c, %2, %c_0 : \
                    (tensor<ui64>, tensor<3xui64>, tensor<ui64>) -> tensor<3xui64>
                    %4 = \"stablehlo.reduce_window\"(%3, %c) \
                    <{padding = dense<[[2, 0]]> : tensor<1x2xi64>, window_dimensions = array<i64: 3>}> ({
                    ^bb0(%arg3: tensor<ui64>, %arg4: tensor<ui64>):
                      %c_2 = stablehlo.constant dense<5> : tensor<ui64>
                      %25 = stablehlo.subtract %c_2, %arg3 : tensor<ui64>
                      %26 = stablehlo.minimum %arg4, %25 : tensor<ui64>
                      %27 = stablehlo.add %arg3, %26 : tensor<ui64>
                      stablehlo.return %27 : tensor<ui64>
                    }) : (tensor<3xui64>, tensor<ui64>) -> tensor<3xui64>
                    %5 = stablehlo.pad %4, %c, low = [1], high = [-1], interior = [0] : \
                    (tensor<3xui64>, tensor<ui64>) -> tensor<3xui64>
                    %6 = stablehlo.broadcast_in_dim %arg0, dims = [1, 2] : (tensor<2x5xf32>) -> tensor<3x2x5xf32>
                    %7 = stablehlo.broadcast_in_dim %5, dims = [0] : (tensor<3xui64>) -> tensor<3x2x5xui64>
                    %8 = stablehlo.broadcast_in_dim %4, dims = [0] : (tensor<3xui64>) -> tensor<3x2x5xui64>
                    %9 = stablehlo.iota dim = 2 : tensor<3x2x5xui64>
                    %10 = stablehlo.compare LE, %7, %9, UNSIGNED : \
                    (tensor<3x2x5xui64>, tensor<3x2x5xui64>) -> tensor<3x2x5xi1>
                    %11 = stablehlo.compare LT, %9, %8, UNSIGNED : \
                    (tensor<3x2x5xui64>, tensor<3x2x5xui64>) -> tensor<3x2x5xi1>
                    %12 = stablehlo.and %10, %11 : tensor<3x2x5xi1>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %13 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<3x2x5xf32>
                    %14 = stablehlo.select %12, %6, %13 : tensor<3x2x5xi1>, tensor<3x2x5xf32>
                    %15 = stablehlo.broadcast_in_dim %arg1, dims = [1, 2] : (tensor<5x1xf32>) -> tensor<3x5x1xf32>
                    %16 = stablehlo.broadcast_in_dim %5, dims = [0] : (tensor<3xui64>) -> tensor<3x5x1xui64>
                    %17 = stablehlo.broadcast_in_dim %4, dims = [0] : (tensor<3xui64>) -> tensor<3x5x1xui64>
                    %18 = stablehlo.iota dim = 1 : tensor<3x5x1xui64>
                    %19 = stablehlo.compare LE, %16, %18, UNSIGNED : \
                    (tensor<3x5x1xui64>, tensor<3x5x1xui64>) -> tensor<3x5x1xi1>
                    %20 = stablehlo.compare LT, %18, %17, UNSIGNED : \
                    (tensor<3x5x1xui64>, tensor<3x5x1xui64>) -> tensor<3x5x1xi1>
                    %21 = stablehlo.and %19, %20 : tensor<3x5x1xi1>
                    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %22 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<3x5x1xf32>
                    %23 = stablehlo.select %21, %15, %22 : tensor<3x5x1xi1>, tensor<3x5x1xf32>
                    %24 = stablehlo.dot_general %14, %23, batching_dims = [0] x [0], \
                    contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : \
                    (tensor<3x2x5xf32>, tensor<3x5x1xf32>) -> tensor<3x2x1xf32>
                    return %24 : tensor<3x2x1xf32>
                  }
                }
            "},
        );
        let contracting_instruction = lowered_ragged_dot_module_for(
            contracting_dimensions,
            ArrayType::new_static(DataType::F32, [2, 5]),
            ArrayType::new_static(DataType::F32, [5, 1]),
            ArrayType::new_static(DataType::I32, [3]),
            RaggedDotLoweringStrategy::Instruction,
        )?;
        assert_eq!(
            contracting_instruction,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x5xf32>, \
                  %arg1: tensor<5x1xf32>, %arg2: tensor<3xi32>) -> tensor<3x2x1xf32> {
                    %0 = \"chlo.ragged_dot\"(%arg0, %arg1, %arg2) \
                    <{precision_config = [#chlo<precision DEFAULT>, #chlo<precision DEFAULT>], \
                    ragged_dot_dimension_numbers = \
                    #chlo.ragged_dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0], \
                    lhs_ragged_dimensions = [1]>}> : \
                    (tensor<2x5xf32>, tensor<5x1xf32>, tensor<3xi32>) -> tensor<3x2x1xf32>
                    return %0 : tensor<3x2x1xf32>
                  }
                }
            "},
        );

        let batch_dimensions =
            RaggedDotDimensionNumbers::new(DotDimensionNumbers::new(vec![1], vec![1], vec![0], vec![0]), 0, None);
        let batch = lowered_ragged_dot_module_for(
            batch_dimensions.clone(),
            ArrayType::new_static(DataType::F32, [5, 2]),
            ArrayType::new_static(DataType::F32, [5, 2, 1]),
            ArrayType::new_static(DataType::I32, [3]),
            RaggedDotLoweringStrategy::Decomposition,
        )?;
        assert_eq!(
            batch,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<5x2xf32>, \
                  %arg1: tensor<5x2x1xf32>, %arg2: tensor<3xi32>) -> tensor<5x1xf32> {
                    %0 = stablehlo.dot_general %arg0, %arg1, batching_dims = [0] x [0], \
                    contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : \
                    (tensor<5x2xf32>, tensor<5x2x1xf32>) -> tensor<5x1xf32>
                    return %0 : tensor<5x1xf32>
                  }
                }
            "},
        );
        let batch_instruction = lowered_ragged_dot_module_for(
            batch_dimensions,
            ArrayType::new_static(DataType::F32, [5, 2]),
            ArrayType::new_static(DataType::F32, [5, 2, 1]),
            ArrayType::new_static(DataType::I32, [3]),
            RaggedDotLoweringStrategy::Instruction,
        )?;
        assert_eq!(
            batch_instruction,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<5x2xf32>, \
                  %arg1: tensor<5x2x1xf32>, %arg2: tensor<3xi32>) -> tensor<5x1xf32> {
                    %0 = \"chlo.ragged_dot\"(%arg0, %arg1, %arg2) \
                    <{precision_config = [#chlo<precision DEFAULT>, #chlo<precision DEFAULT>], \
                    ragged_dot_dimension_numbers = \
                    #chlo.ragged_dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], \
                    lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1], \
                    lhs_ragged_dimensions = [0]>}> : \
                    (tensor<5x2xf32>, tensor<5x2x1xf32>, tensor<3xi32>) -> tensor<5x1xf32>
                    return %0 : tensor<5x1xf32>
                  }
                }
            "},
        );

        let complex = lowered_ragged_dot_module_for(
            RaggedDotDimensionNumbers::matmul(),
            ArrayType::new_static(DataType::C64, [5, 2]),
            ArrayType::new_static(DataType::C64, [3, 2, 1]),
            ArrayType::new_static(DataType::I32, [3]),
            RaggedDotLoweringStrategy::Decomposition,
        )?;
        assert_eq!(
            complex,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<5x2xcomplex<f32>>, \
                  %arg1: tensor<3x2x1xcomplex<f32>>, %arg2: tensor<3xi32>) -> tensor<5x1xcomplex<f32>> {
                    %0 = stablehlo.subtract %arg2, %arg2 : tensor<3xi32>
                    %1 = stablehlo.maximum %arg2, %0 : tensor<3xi32>
                    %2 = stablehlo.convert %1 : (tensor<3xi32>) -> tensor<3xui64>
                    %c = stablehlo.constant dense<0> : tensor<ui64>
                    %c_0 = stablehlo.constant dense<5> : tensor<ui64>
                    %3 = stablehlo.clamp %c, %2, %c_0 : \
                    (tensor<ui64>, tensor<3xui64>, tensor<ui64>) -> tensor<3xui64>
                    %4 = \"stablehlo.reduce_window\"(%3, %c) \
                    <{padding = dense<[[2, 0]]> : tensor<1x2xi64>, window_dimensions = array<i64: 3>}> ({
                    ^bb0(%arg3: tensor<ui64>, %arg4: tensor<ui64>):
                      %c_2 = stablehlo.constant dense<5> : tensor<ui64>
                      %17 = stablehlo.subtract %c_2, %arg3 : tensor<ui64>
                      %18 = stablehlo.minimum %arg4, %17 : tensor<ui64>
                      %19 = stablehlo.add %arg3, %18 : tensor<ui64>
                      stablehlo.return %19 : tensor<ui64>
                    }) : (tensor<3xui64>, tensor<ui64>) -> tensor<3xui64>
                    %5 = stablehlo.pad %4, %c, low = [1], high = [-1], interior = [0] : \
                    (tensor<3xui64>, tensor<ui64>) -> tensor<3xui64>
                    %6 = stablehlo.broadcast_in_dim %arg0, dims = [1, 2] : \
                    (tensor<5x2xcomplex<f32>>) -> tensor<3x5x2xcomplex<f32>>
                    %7 = stablehlo.broadcast_in_dim %5, dims = [0] : (tensor<3xui64>) -> tensor<3x5x2xui64>
                    %8 = stablehlo.broadcast_in_dim %4, dims = [0] : (tensor<3xui64>) -> tensor<3x5x2xui64>
                    %9 = stablehlo.iota dim = 1 : tensor<3x5x2xui64>
                    %10 = stablehlo.compare LE, %7, %9, UNSIGNED : \
                    (tensor<3x5x2xui64>, tensor<3x5x2xui64>) -> tensor<3x5x2xi1>
                    %11 = stablehlo.compare LT, %9, %8, UNSIGNED : \
                    (tensor<3x5x2xui64>, tensor<3x5x2xui64>) -> tensor<3x5x2xi1>
                    %12 = stablehlo.and %10, %11 : tensor<3x5x2xi1>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %13 = stablehlo.complex %cst, %cst_1 : tensor<complex<f32>>
                    %14 = stablehlo.broadcast_in_dim %13, dims = [] : \
                    (tensor<complex<f32>>) -> tensor<3x5x2xcomplex<f32>>
                    %15 = stablehlo.select %12, %6, %14 : tensor<3x5x2xi1>, tensor<3x5x2xcomplex<f32>>
                    %16 = stablehlo.dot_general %15, %arg1, contracting_dims = [2, 0] x [1, 0], \
                    precision = [DEFAULT, DEFAULT] : \
                    (tensor<3x5x2xcomplex<f32>>, tensor<3x2x1xcomplex<f32>>) -> tensor<5x1xcomplex<f32>>
                    return %16 : tensor<5x1xcomplex<f32>>
                  }
                }
            "},
        );

        let prefix = lowered_ragged_dot_module_for(
            RaggedDotDimensionNumbers::new(DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![1]), 1, Some(0)),
            ArrayType::new_static(DataType::F32, [2, 3, 1]),
            ArrayType::new_static(DataType::F32, [2, 2, 1, 1]),
            ArrayType::new_static(DataType::I32, [2, 2]),
            RaggedDotLoweringStrategy::Instruction,
        )?;
        assert_eq!(
            prefix,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x3x1xf32>, \
                  %arg1: tensor<2x2x1x1xf32>, %arg2: tensor<2x2xi32>) -> tensor<2x3x1xf32> {
                    %0 = \"chlo.ragged_dot\"(%arg0, %arg1, %arg2) \
                    <{precision_config = [#chlo<precision DEFAULT>, #chlo<precision DEFAULT>], \
                    ragged_dot_dimension_numbers = \
                    #chlo.ragged_dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [1], \
                    lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [2], \
                    lhs_ragged_dimensions = [1], rhs_group_dimensions = [0]>}> : \
                    (tensor<2x3x1xf32>, tensor<2x2x1x1xf32>, tensor<2x2xi32>) -> tensor<2x3x1xf32>
                    return %0 : tensor<2x3x1xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_ragged_dot_operation_lower_with_default_f32_dot_precision() -> Result<(), Error> {
        // Both representations of every mode request the module default for `F32` inputs. Narrower inputs ignore it.
        for (dimensions, left_shape, right_shape) in [
            (RaggedDotDimensionNumbers::matmul(), vec![5, 2], vec![3, 2, 1]),
            (
                RaggedDotDimensionNumbers::new(
                    DotDimensionNumbers::new(vec![1], vec![0], Vec::new(), Vec::new()),
                    1,
                    None,
                ),
                vec![2, 5],
                vec![5, 1],
            ),
            (
                RaggedDotDimensionNumbers::new(DotDimensionNumbers::new(vec![1], vec![1], vec![0], vec![0]), 0, None),
                vec![5, 2],
                vec![5, 2, 1],
            ),
        ] {
            for strategy in [RaggedDotLoweringStrategy::Decomposition, RaggedDotLoweringStrategy::Instruction] {
                let lower = |data_type: DataType, precision: DotInputPrecision| {
                    lowered_ragged_dot_module_with_options(
                        dimensions.clone(),
                        ArrayType::new_static(data_type, left_shape.clone()),
                        ArrayType::new_static(data_type, right_shape.clone()),
                        ArrayType::new_static(DataType::I32, [3]),
                        LoweringOptions::new()
                            .with_ragged_dot_lowering_strategy(strategy)
                            .with_default_f32_dot_precision(precision),
                    )
                };

                assert_eq!(
                    lower(DataType::F32, DotInputPrecision::Highest)?,
                    lower(DataType::F32, DotInputPrecision::Default)?.replace("DEFAULT", "HIGHEST"),
                );
                assert_eq!(
                    lower(DataType::BF16, DotInputPrecision::Highest)?,
                    lower(DataType::BF16, DotInputPrecision::Default)?,
                );
            }
        }

        Ok(())
    }

    #[test]
    fn test_ragged_dot_operation_lower_strategy() -> Result<(), Error> {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let left_type = ArrayType::new_static(DataType::F32, [5, 2]);
        let right_type = ArrayType::new_static(DataType::F32, [3, 2, 1]);
        let group_sizes_type = ArrayType::new_static(DataType::I32, [3]);
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let left = builder.add_input(Type::Array(left_type));
        let right = builder.add_input(Type::Array(right_type));
        let group_sizes = builder.add_input(Type::Array(group_sizes_type));
        let output = builder.add_instruction(
            RaggedDotOperation::new(RaggedDotDimensionNumbers::matmul()),
            Vec::new(),
            vec![left, right, group_sizes],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 3], vec![Placeholder])?;
        let decomposition_options = CompilationOptions::new(mesh.clone());
        let instruction_options =
            CompilationOptions::new(mesh).with_ragged_dot_lowering_strategy(RaggedDotLoweringStrategy::Instruction);
        let decomposition = session.lower_program(&program, 0, &decomposition_options)?;
        let instruction = session.lower_program(&program, 0, &instruction_options)?;

        assert!(decomposition.stable_hlo().contains("stablehlo.dot_general"));
        assert!(!decomposition.stable_hlo().contains("chlo.ragged_dot"));
        assert_eq!(
            instruction.stable_hlo(),
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=1]>
                  func.func @main(%arg0: tensor<5x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}, %arg1: tensor<3x2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}, {}]>}, %arg2: tensor<3xi32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) -> (tensor<5x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
                    %0 = "chlo.ragged_dot"(%arg0, %arg1, %arg2) <{precision_config = [#chlo<precision DEFAULT>, #chlo<precision DEFAULT>], ragged_dot_dimension_numbers = #chlo.ragged_dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1], lhs_ragged_dimensions = [0], rhs_group_dimensions = [0]>}> : (tensor<5x2xf32>, tensor<3x2x1xf32>, tensor<3xi32>) -> tensor<5x1xf32>
                    return %0 : tensor<5x1xf32>
                  }
                }
            "#},
        );
        assert_ne!(decomposition.stable_hlo(), instruction.stable_hlo());
        assert_ne!(decomposition_options, instruction_options);
        let options_by_representation = HashMap::from([
            (decomposition_options.clone(), "decomposition"),
            (instruction_options.clone(), "instruction"),
        ]);
        assert_eq!(options_by_representation.len(), 2);
        assert_eq!(options_by_representation.get(&decomposition_options), Some(&"decomposition"));
        assert_eq!(options_by_representation.get(&instruction_options), Some(&"instruction"));

        // A session-level strategy applies to compilations that omit one, and a per-compilation override can revert it.
        let instruction_session = Session::builder()
            .client(client)
            .compilation_options(
                SessionCompilationOptions::new()
                    .with_ragged_dot_lowering_strategy(RaggedDotLoweringStrategy::Instruction),
            )
            .build()?;
        let inherited = instruction_session.lower_program(&program, 0, &decomposition_options)?;
        assert_eq!(inherited.stable_hlo(), instruction.stable_hlo());
        let reverted = instruction_session.lower_program(
            &program,
            0,
            &decomposition_options
                .clone()
                .with_ragged_dot_lowering_strategy(RaggedDotLoweringStrategy::Decomposition),
        )?;
        assert_eq!(reverted.stable_hlo(), decomposition.stable_hlo());
        Ok(())
    }

    #[test]
    fn test_ragged_dot_operation_lower_instruction_is_unsupported_on_cpu() -> Result<(), Error> {
        let module = lowered_ragged_dot_module(RaggedDotLoweringStrategy::Instruction)?;
        let client = cpu_client(1);
        assert!(matches!(
            client.compile(
                &PjrtProgram::Mlir { bytecode: module.into_bytes() },
                &test_compilation_options(client, None),
            ),
            Err(PjrtError::Unimplemented { message, .. })
                if message
                    == "HLO opcode `ragged-dot` is not supported by XLA:CPU ThunkEmitter. Standalone elemental and \
                        reduction operations must be wrapped into fusions by FusionWrapper.",
        ));
        Ok(())
    }

    #[test]
    fn test_ragged_dot_operation_lower_matches_reference_backend() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // The groups of a non-contracting ragged dot select consecutive rows of the left-hand side for each matrix of
        // the right-hand side, and rows past the last group produce zeros.
        let left_values = [1f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let right_values = [10f32, 1.0, 2.0, 3.0, 4.0, 5.0];
        let group_sizes_values = [1i32, 0, 3];
        let reference_left = CoreArray::matrix(5, 2, left_values.to_vec())?;
        let reference_right = CoreArray::from_elements(ArrayType::new_static(DataType::F32, [3, 2, 1]), &right_values)?;
        let reference_group_sizes = CoreArray::vector(group_sizes_values.to_vec())?;
        let dimensions = RaggedDotDimensionNumbers::matmul();
        let reference_output = reference_left.ragged_dot(&reference_right, &reference_group_sizes, &dimensions)?;
        assert_eq!(reference_output.elements::<f32>()?, [12f32, 32.0, 50.0, 68.0, 0.0]);
        let left = replicated_array(&session, &mesh, DataType::F32, &[5, 2], &values_to_bytes(&left_values));
        let right = replicated_array(&session, &mesh, DataType::F32, &[3, 2, 1], &values_to_bytes(&right_values));
        let group_sizes = replicated_array(&session, &mesh, DataType::I32, &[3], &values_to_bytes(&group_sizes_values));
        let output = left.ragged_dot(&right, &group_sizes, &dimensions)?;
        assert_eq!(output.copy_to_host_bytes()?, reference_output.logical_bytes());

        // The groups of a contracting ragged dot split the contracted axis, and each group produces one output matrix.
        let right_values = [10f32, 20.0, 30.0, 40.0, 50.0];
        let group_sizes_values = [2i32, 0, 3];
        let reference_left = CoreArray::matrix(2, 5, left_values.to_vec())?;
        let reference_right = CoreArray::matrix(5, 1, right_values.to_vec())?;
        let reference_group_sizes = CoreArray::vector(group_sizes_values.to_vec())?;
        let dimensions =
            RaggedDotDimensionNumbers::new(DotDimensionNumbers::new(vec![1], vec![0], Vec::new(), Vec::new()), 1, None);
        let reference_output = reference_left.ragged_dot(&reference_right, &reference_group_sizes, &dimensions)?;
        assert_eq!(reference_output.elements::<f32>()?, [50f32, 200.0, 0.0, 0.0, 500.0, 1_100.0]);
        let left = replicated_array(&session, &mesh, DataType::F32, &[2, 5], &values_to_bytes(&left_values));
        let right = replicated_array(&session, &mesh, DataType::F32, &[5, 1], &values_to_bytes(&right_values));
        let group_sizes = replicated_array(&session, &mesh, DataType::I32, &[3], &values_to_bytes(&group_sizes_values));
        let output = left.ragged_dot(&right, &group_sizes, &dimensions)?;
        assert_eq!(output.copy_to_host_bytes()?, reference_output.logical_bytes());
        Ok(())
    }

    #[test]
    fn test_ragged_dot_operation_lower_decomposition_clamps_signed_group_sizes_in_dynamic_prefix() -> Result<(), Error>
    {
        let batch = dynamic_dimension("batch", Some(4));
        let dimensions =
            RaggedDotDimensionNumbers::new(DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![1]), 1, Some(0));
        let module = lowered_ragged_dot_module_for(
            dimensions,
            ArrayType::new(DataType::F32, Shape::new(vec![batch.clone(), 3.into(), 1.into()])),
            ArrayType::new(DataType::F32, Shape::new(vec![2.into(), batch.clone(), 1.into(), 1.into()])),
            ArrayType::new(DataType::I32, Shape::new(vec![batch, 2.into()])),
            RaggedDotLoweringStrategy::Decomposition,
        )?;

        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<3x3x1xf32>, %arg1: tensor<2x3x1x1xf32>, %arg2: tensor<3x2xi32>, \
                      %arg3: tensor<i32>, %arg4: tensor<i32>, %arg5: tensor<i32>) -> (tensor<?x3x1xf32, \
                      #stablehlo.bounds<3, ?, ?>>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg3, dim = 0 : (tensor<3x3x1xf32>, tensor<i32>) -> \
                        tensor<?x3x1xf32, #stablehlo.bounds<3, ?, ?>>
                    %1 = stablehlo.set_dimension_size %arg1, %arg4, dim = 1 : (tensor<2x3x1x1xf32>, tensor<i32>) -> \
                        tensor<2x?x1x1xf32, #stablehlo.bounds<?, 3, ?, ?>>
                    %2 = stablehlo.set_dimension_size %arg2, %arg5, dim = 0 : (tensor<3x2xi32>, tensor<i32>) -> \
                        tensor<?x2xi32, #stablehlo.bounds<3, ?>>
                    %3 = stablehlo.subtract %2, %2 : tensor<?x2xi32, #stablehlo.bounds<3, ?>>
                    %4 = stablehlo.maximum %2, %3 : tensor<?x2xi32, #stablehlo.bounds<3, ?>>
                    %5 = stablehlo.convert %4 : (tensor<?x2xi32, #stablehlo.bounds<3, ?>>) -> tensor<?x2xui64, \
                        #stablehlo.bounds<3, ?>>
                    %6 = stablehlo.get_dimension_size %5, dim = 0 : (tensor<?x2xui64, #stablehlo.bounds<3, ?>>) -> \
                        tensor<i32>
                    %c = stablehlo.constant dense<3> : tensor<i32>
                    %7 = stablehlo.set_dimension_size %5, %c, dim = 0 : (tensor<?x2xui64, #stablehlo.bounds<3, ?>>, \
                        tensor<i32>) -> tensor<3x2xui64>
                    %8 = stablehlo.iota dim = 0 : tensor<3x2xi32>
                    %9 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<i32>) -> tensor<3x2xi32>
                    %10 = stablehlo.compare LT, %8, %9, SIGNED : (tensor<3x2xi32>, tensor<3x2xi32>) -> tensor<3x2xi1>
                    %c_0 = stablehlo.constant dense<0> : tensor<ui64>
                    %11 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<ui64>) -> tensor<3x2xui64>
                    %12 = stablehlo.select %10, %7, %11 : tensor<3x2xi1>, tensor<3x2xui64>
                    %c_1 = stablehlo.constant dense<0> : tensor<ui64>
                    %c_2 = stablehlo.constant dense<3> : tensor<ui64>
                    %13 = stablehlo.clamp %c_1, %12, %c_2 : (tensor<ui64>, tensor<3x2xui64>, tensor<ui64>) -> \
                        tensor<3x2xui64>
                    %14 = \"stablehlo.reduce_window\"(%13, %c_1) <{padding = dense<[[0, 0], [1, 0]]> : \
                        tensor<2x2xi64>, window_dimensions = array<i64: 1, 2>}> ({
                    ^bb0(%arg6: tensor<ui64>, %arg7: tensor<ui64>):
                      %c_3 = stablehlo.constant dense<3> : tensor<ui64>
                      %32 = stablehlo.subtract %c_3, %arg6 : tensor<ui64>
                      %33 = stablehlo.minimum %arg7, %32 : tensor<ui64>
                      %34 = stablehlo.add %arg6, %33 : tensor<ui64>
                      stablehlo.return %34 : tensor<ui64>
                    }) : (tensor<3x2xui64>, tensor<ui64>) -> tensor<3x2xui64>
                    %15 = stablehlo.pad %14, %c_1, low = [0, 1], high = [0, -1], interior = [0, 0] : \
                        (tensor<3x2xui64>, tensor<ui64>) -> tensor<3x2xui64>
                    %16 = stablehlo.broadcast_in_dim %0, dims = [0, 2, 3] : (tensor<?x3x1xf32, #stablehlo.bounds<3, \
                        ?, ?>>) -> tensor<?x2x3x1xf32, #stablehlo.bounds<3, ?, ?, ?>>
                    %17 = stablehlo.broadcast_in_dim %15, dims = [0, 1] : (tensor<3x2xui64>) -> tensor<3x2x3x1xui64>
                    %18 = stablehlo.broadcast_in_dim %14, dims = [0, 1] : (tensor<3x2xui64>) -> tensor<3x2x3x1xui64>
                    %19 = stablehlo.iota dim = 2 : tensor<3x2x3x1xui64>
                    %20 = stablehlo.compare LE, %17, %19, UNSIGNED : (tensor<3x2x3x1xui64>, tensor<3x2x3x1xui64>) -> \
                        tensor<3x2x3x1xi1>
                    %21 = stablehlo.compare LT, %19, %18, UNSIGNED : (tensor<3x2x3x1xui64>, tensor<3x2x3x1xui64>) -> \
                        tensor<3x2x3x1xi1>
                    %22 = stablehlo.and %20, %21 : tensor<3x2x3x1xi1>
                    %23 = stablehlo.get_dimension_size %16, dim = 0 : (tensor<?x2x3x1xf32, #stablehlo.bounds<3, ?, ?, \
                        ?>>) -> tensor<i32>
                    %24 = stablehlo.set_dimension_size %22, %23, dim = 0 : (tensor<3x2x3x1xi1>, tensor<i32>) -> \
                        tensor<?x2x3x1xi1, #stablehlo.bounds<3, ?, ?, ?>>
                    %25 = stablehlo.xor %24, %24 : tensor<?x2x3x1xi1, #stablehlo.bounds<3, ?, ?, ?>>
                    %26 = stablehlo.convert %25 : (tensor<?x2x3x1xi1, #stablehlo.bounds<3, ?, ?, ?>>) -> \
                        tensor<?x2x3x1xf32, #stablehlo.bounds<3, ?, ?, ?>>
                    %27 = stablehlo.select %24, %16, %26 : tensor<?x2x3x1xi1, #stablehlo.bounds<3, ?, ?, ?>>, \
                        tensor<?x2x3x1xf32, #stablehlo.bounds<3, ?, ?, ?>>
                    %28 = stablehlo.transpose %27, dims = [1, 0, 2, 3] : (tensor<?x2x3x1xf32, #stablehlo.bounds<3, ?, \
                        ?, ?>>) -> tensor<2x?x3x1xf32, #stablehlo.bounds<?, 3, ?, ?>>
                    %29 = stablehlo.dot_general %28, %1, batching_dims = [1] x [1], contracting_dims = [3, 0] x [2, \
                        0], precision = [DEFAULT, DEFAULT] : (tensor<2x?x3x1xf32, #stablehlo.bounds<?, 3, ?, ?>>, \
                        tensor<2x?x1x1xf32, #stablehlo.bounds<?, 3, ?, ?>>) -> tensor<?x3x1xf32, #stablehlo.bounds<3, \
                        ?, ?>>
                    %30 = stablehlo.get_dimension_size %29, dim = 0 : (tensor<?x3x1xf32, #stablehlo.bounds<3, ?, \
                        ?>>) -> tensor<i32>
                    %31 = stablehlo.convert %30 : (tensor<i32>) -> tensor<i64>
                    return %29, %31 : tensor<?x3x1xf32, #stablehlo.bounds<3, ?, ?>>, tensor<i64>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_ragged_dot_operation_lower_decomposition_clamps_negative_group_sizes_before_widening() -> Result<(), Error>
    {
        // A negative group size describes an empty group, where widening it to `u64` directly would describe a huge
        // one. The reference backend rejects negative group sizes instead, so the expected output is spelled out.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let left_values = [1f32, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0];
        let right_values = [2f32, 0.0, 3.0, 0.0, 5.0, 0.0];
        let left = replicated_array(&session, &mesh, DataType::F32, &[4, 2], &values_to_bytes(&left_values));
        let right = replicated_array(&session, &mesh, DataType::F32, &[3, 2, 1], &values_to_bytes(&right_values));
        let group_sizes = replicated_array(&session, &mesh, DataType::I32, &[3], &values_to_bytes(&[1i32, -1, 2]));
        let output = left.ragged_dot(&right, &group_sizes, &RaggedDotDimensionNumbers::matmul())?;
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, [2f32, 10.0, 15.0, 0.0]);
        Ok(())
    }

    #[test]
    fn test_ragged_dot_operation_lower_decomposition_broadcasts_shared_group_sizes_across_dynamic_prefix()
    -> Result<(), Error> {
        let batch = dynamic_dimension("batch", Some(4));
        let dimensions =
            RaggedDotDimensionNumbers::new(DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![1]), 1, Some(0));
        let module = lowered_ragged_dot_module_for(
            dimensions,
            ArrayType::new(DataType::F32, Shape::new(vec![batch.clone(), 3.into(), 1.into()])),
            ArrayType::new(DataType::F32, Shape::new(vec![2.into(), batch, 1.into(), 1.into()])),
            ArrayType::new_static(DataType::I32, [2]),
            RaggedDotLoweringStrategy::Decomposition,
        )?;

        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<3x3x1xf32>, %arg1: tensor<2x3x1x1xf32>, %arg2: tensor<2xi32>, \
                      %arg3: tensor<i32>, %arg4: tensor<i32>) -> (tensor<?x3x1xf32, #stablehlo.bounds<3, ?, ?>>, \
                      tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg3, dim = 0 : (tensor<3x3x1xf32>, tensor<i32>) -> \
                        tensor<?x3x1xf32, #stablehlo.bounds<3, ?, ?>>
                    %1 = stablehlo.set_dimension_size %arg1, %arg4, dim = 1 : (tensor<2x3x1x1xf32>, tensor<i32>) -> \
                        tensor<2x?x1x1xf32, #stablehlo.bounds<?, 3, ?, ?>>
                    %2 = stablehlo.subtract %arg2, %arg2 : tensor<2xi32>
                    %3 = stablehlo.maximum %arg2, %2 : tensor<2xi32>
                    %4 = stablehlo.convert %3 : (tensor<2xi32>) -> tensor<2xui64>
                    %c = stablehlo.constant dense<0> : tensor<ui64>
                    %c_0 = stablehlo.constant dense<3> : tensor<ui64>
                    %5 = stablehlo.clamp %c, %4, %c_0 : (tensor<ui64>, tensor<2xui64>, tensor<ui64>) -> tensor<2xui64>
                    %6 = \"stablehlo.reduce_window\"(%5, %c) <{padding = dense<[[1, 0]]> : tensor<1x2xi64>, \
                        window_dimensions = array<i64: 2>}> ({
                    ^bb0(%arg5: tensor<ui64>, %arg6: tensor<ui64>):
                      %c_1 = stablehlo.constant dense<3> : tensor<ui64>
                      %24 = stablehlo.subtract %c_1, %arg5 : tensor<ui64>
                      %25 = stablehlo.minimum %arg6, %24 : tensor<ui64>
                      %26 = stablehlo.add %arg5, %25 : tensor<ui64>
                      stablehlo.return %26 : tensor<ui64>
                    }) : (tensor<2xui64>, tensor<ui64>) -> tensor<2xui64>
                    %7 = stablehlo.pad %6, %c, low = [1], high = [-1], interior = [0] : (tensor<2xui64>, tensor<ui64>) \
                        -> tensor<2xui64>
                    %8 = stablehlo.broadcast_in_dim %0, dims = [0, 2, 3] : (tensor<?x3x1xf32, #stablehlo.bounds<3, \
                        ?, ?>>) -> tensor<?x2x3x1xf32, #stablehlo.bounds<3, ?, ?, ?>>
                    %9 = stablehlo.broadcast_in_dim %7, dims = [1] : (tensor<2xui64>) -> tensor<3x2x3x1xui64>
                    %10 = stablehlo.broadcast_in_dim %6, dims = [1] : (tensor<2xui64>) -> tensor<3x2x3x1xui64>
                    %11 = stablehlo.iota dim = 2 : tensor<3x2x3x1xui64>
                    %12 = stablehlo.compare LE, %9, %11, UNSIGNED : (tensor<3x2x3x1xui64>, tensor<3x2x3x1xui64>) -> \
                        tensor<3x2x3x1xi1>
                    %13 = stablehlo.compare LT, %11, %10, UNSIGNED : (tensor<3x2x3x1xui64>, tensor<3x2x3x1xui64>) -> \
                        tensor<3x2x3x1xi1>
                    %14 = stablehlo.and %12, %13 : tensor<3x2x3x1xi1>
                    %15 = stablehlo.get_dimension_size %8, dim = 0 : (tensor<?x2x3x1xf32, #stablehlo.bounds<3, ?, ?, \
                        ?>>) -> tensor<i32>
                    %16 = stablehlo.set_dimension_size %14, %15, dim = 0 : (tensor<3x2x3x1xi1>, tensor<i32>) -> \
                        tensor<?x2x3x1xi1, #stablehlo.bounds<3, ?, ?, ?>>
                    %17 = stablehlo.xor %16, %16 : tensor<?x2x3x1xi1, #stablehlo.bounds<3, ?, ?, ?>>
                    %18 = stablehlo.convert %17 : (tensor<?x2x3x1xi1, #stablehlo.bounds<3, ?, ?, ?>>) -> \
                        tensor<?x2x3x1xf32, #stablehlo.bounds<3, ?, ?, ?>>
                    %19 = stablehlo.select %16, %8, %18 : tensor<?x2x3x1xi1, #stablehlo.bounds<3, ?, ?, ?>>, \
                        tensor<?x2x3x1xf32, #stablehlo.bounds<3, ?, ?, ?>>
                    %20 = stablehlo.transpose %19, dims = [1, 0, 2, 3] : (tensor<?x2x3x1xf32, #stablehlo.bounds<3, ?, \
                        ?, ?>>) -> tensor<2x?x3x1xf32, #stablehlo.bounds<?, 3, ?, ?>>
                    %21 = stablehlo.dot_general %20, %1, batching_dims = [1] x [1], contracting_dims = [3, 0] x [2, \
                        0], precision = [DEFAULT, DEFAULT] : (tensor<2x?x3x1xf32, #stablehlo.bounds<?, 3, ?, ?>>, \
                        tensor<2x?x1x1xf32, #stablehlo.bounds<?, 3, ?, ?>>) -> tensor<?x3x1xf32, #stablehlo.bounds<3, \
                        ?, ?>>
                    %22 = stablehlo.get_dimension_size %21, dim = 0 : (tensor<?x3x1xf32, #stablehlo.bounds<3, ?, \
                        ?>>) -> tensor<i32>
                    %23 = stablehlo.convert %22 : (tensor<i32>) -> tensor<i64>
                    return %21, %23 : tensor<?x3x1xf32, #stablehlo.bounds<3, ?, ?>>, tensor<i64>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_ragged_dot_operation_lower_decomposition_executes_prefix_below_dynamic_bound() -> Result<(), Error> {
        let batch = dynamic_dimension("batch", Some(4));
        let dimensions =
            RaggedDotDimensionNumbers::new(DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![1]), 1, Some(0));
        let mut builder = ProgramBuilder::new();
        let left =
            builder.add_input(ArrayType::new(DataType::F64, Shape::new(vec![batch.clone(), 3.into(), 1.into()])));
        let right = builder
            .add_input(ArrayType::new(DataType::F64, Shape::new(vec![2.into(), batch.clone(), 1.into(), 1.into()])));
        let group_sizes = builder.add_input(ArrayType::new(DataType::I32, Shape::new(vec![batch, 2.into()])));
        let output = builder.add_instruction(
            ArrayOperation::RaggedDot(RaggedDotOperation::new(dimensions)),
            Vec::new(),
            vec![left, right, group_sizes],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 3],
            vec![Placeholder],
        )?;

        // The allocations deliberately carry garbage rather than zeros in every slot beyond the live prefix of the
        // bounded dynamic batch axis. Each batch position computes independently, so the live prefix can only stay
        // correct if the lowering itself confines the padded positions, rather than relying on the caller zeroing them.
        let outputs = execute_mixed_program(
            cpu_client(1),
            &unproject_plain_program(program),
            &[
                MixedValue::Array(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], vec![3, 3, 1]),
                MixedValue::Array(vec![10.0, 2.0, -9.0, 20.0, 3.0, -11.0], vec![2, 3, 1, 1]),
                MixedValue::Integers(vec![1, 2, 2, 1, 5, 7], vec![3, 2]),
            ],
            &[2, 2, 2],
            None,
        )?;
        assert_eq!(
            outputs,
            [MixedValue::Array(vec![10.0, 40.0, 60.0, 8.0, 10.0, 18.0], vec![2, 3, 1]), MixedValue::Dimension(2)],
        );
        Ok(())
    }

    #[test]
    fn test_ragged_dot_operation_lower_decomposition_widens_narrow_group_metadata_and_iota() -> Result<(), Error> {
        let module = lowered_ragged_dot_module_for(
            RaggedDotDimensionNumbers::matmul(),
            ArrayType::new_static(DataType::F32, [5, 2]),
            ArrayType::new_static(DataType::F32, [2, 2, 1]),
            ArrayType::new_static(DataType::U2, [2]),
            RaggedDotLoweringStrategy::Decomposition,
        )?;

        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<5x2xf32>, \
                  %arg1: tensor<2x2x1xf32>, %arg2: tensor<2xui2>) -> tensor<5x1xf32> {
                    %0 = stablehlo.convert %arg2 : (tensor<2xui2>) -> tensor<2xui64>
                    %c = stablehlo.constant dense<0> : tensor<ui64>
                    %c_0 = stablehlo.constant dense<5> : tensor<ui64>
                    %1 = stablehlo.clamp %c, %0, %c_0 : \
                    (tensor<ui64>, tensor<2xui64>, tensor<ui64>) -> tensor<2xui64>
                    %2 = \"stablehlo.reduce_window\"(%1, %c) \
                    <{padding = dense<[[1, 0]]> : tensor<1x2xi64>, window_dimensions = array<i64: 2>}> ({
                    ^bb0(%arg3: tensor<ui64>, %arg4: tensor<ui64>):
                      %c_1 = stablehlo.constant dense<5> : tensor<ui64>
                      %14 = stablehlo.subtract %c_1, %arg3 : tensor<ui64>
                      %15 = stablehlo.minimum %arg4, %14 : tensor<ui64>
                      %16 = stablehlo.add %arg3, %15 : tensor<ui64>
                      stablehlo.return %16 : tensor<ui64>
                    }) : (tensor<2xui64>, tensor<ui64>) -> tensor<2xui64>
                    %3 = stablehlo.pad %2, %c, low = [1], high = [-1], interior = [0] : \
                    (tensor<2xui64>, tensor<ui64>) -> tensor<2xui64>
                    %4 = stablehlo.broadcast_in_dim %arg0, dims = [1, 2] : (tensor<5x2xf32>) -> tensor<2x5x2xf32>
                    %5 = stablehlo.broadcast_in_dim %3, dims = [0] : (tensor<2xui64>) -> tensor<2x5x2xui64>
                    %6 = stablehlo.broadcast_in_dim %2, dims = [0] : (tensor<2xui64>) -> tensor<2x5x2xui64>
                    %7 = stablehlo.iota dim = 1 : tensor<2x5x2xui64>
                    %8 = stablehlo.compare LE, %5, %7, UNSIGNED : \
                    (tensor<2x5x2xui64>, tensor<2x5x2xui64>) -> tensor<2x5x2xi1>
                    %9 = stablehlo.compare LT, %7, %6, UNSIGNED : \
                    (tensor<2x5x2xui64>, tensor<2x5x2xui64>) -> tensor<2x5x2xi1>
                    %10 = stablehlo.and %8, %9 : tensor<2x5x2xi1>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %11 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<2x5x2xf32>
                    %12 = stablehlo.select %10, %4, %11 : tensor<2x5x2xi1>, tensor<2x5x2xf32>
                    %13 = stablehlo.dot_general %12, %arg1, contracting_dims = [2, 0] x [1, 0], \
                    precision = [DEFAULT, DEFAULT] : \
                    (tensor<2x5x2xf32>, tensor<2x2x1xf32>) -> tensor<5x1xf32>
                    return %13 : tensor<5x1xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_ragged_dot_operation_lower_decomposition_saturates_overflowing_group_intervals() -> Result<(), Error> {
        // The first group covers every row, so the group intervals saturate at the row count instead of wrapping.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let left_values = [1f32, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0];
        let right_values = [2f32, 0.0, 3.0, 0.0, 5.0, 0.0, 7.0, 0.0];
        let group_sizes_values = [u64::MAX, u64::MAX, 2, 1];
        let reference_left = CoreArray::matrix(4, 2, left_values.to_vec())?;
        let reference_right = CoreArray::from_elements(ArrayType::new_static(DataType::F32, [4, 2, 1]), &right_values)?;
        let reference_group_sizes = CoreArray::vector(group_sizes_values.to_vec())?;
        let dimensions = RaggedDotDimensionNumbers::matmul();
        let reference_output = reference_left.ragged_dot(&reference_right, &reference_group_sizes, &dimensions)?;
        assert_eq!(reference_output.elements::<f32>()?, [2f32, 4.0, 6.0, 8.0]);
        let left = replicated_array(&session, &mesh, DataType::F32, &[4, 2], &values_to_bytes(&left_values));
        let right = replicated_array(&session, &mesh, DataType::F32, &[4, 2, 1], &values_to_bytes(&right_values));
        let group_sizes = replicated_array(&session, &mesh, DataType::U64, &[4], &values_to_bytes(&group_sizes_values));
        let output = left.ragged_dot(&right, &group_sizes, &dimensions)?;
        assert_eq!(output.copy_to_host_bytes()?, reference_output.logical_bytes());
        Ok(())
    }

    #[test]
    fn test_lower_dot_general() -> Result<(), Error> {
        // A contraction of one-bit integers computes in a `u8` carrier and keeps the low bit of each result, because
        // XLA would contract their shared `i1` carrier as predicates.
        assert_eq!(
            lowered_dot_module(
                DotOperation::new(DotDimensionNumbers::inner_product()),
                ArrayType::new_static(DataType::U1, [2]),
                ArrayType::new_static(DataType::U1, [2]),
                None,
            )?,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2xi1>, %arg1: tensor<2xi1>) -> tensor<i1> {
                    %0 = stablehlo.convert %arg0 : (tensor<2xi1>) -> tensor<2xui8>
                    %1 = stablehlo.convert %arg1 : (tensor<2xi1>) -> tensor<2xui8>
                    %2 = stablehlo.dot_general %0, %1, contracting_dims = [0] x [0], \
                    precision = [DEFAULT, DEFAULT] : (tensor<2xui8>, tensor<2xui8>) -> tensor<ui8>
                    %3 = stablehlo.convert %2 : tensor<ui8>
                    %c = stablehlo.constant dense<1> : tensor<ui8>
                    %4 = stablehlo.and %3, %c : tensor<ui8>
                    %5 = stablehlo.convert %4 : (tensor<ui8>) -> tensor<i1>
                    return %5 : tensor<i1>
                  }
                }
            "},
        );

        // The products and sums of one-bit integers wrap, so two set pairs sum to zero, unlike for Boolean inputs.
        // Every product of two signed one-bit integers is `0` or `(-1) · (-1) = 1`, so they wrap alike. Dense and
        // grouped dots share this contraction.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let dimensions = DotDimensionNumbers::matmul();
        let group_sizes_values = [1i32, 1];
        let reference_group_sizes = CoreArray::vector(group_sizes_values.to_vec())?;
        let group_sizes = replicated_array(&session, &mesh, DataType::I32, &[2], &values_to_bytes(&group_sizes_values));
        for data_type in [DataType::Boolean, DataType::I1, DataType::U1] {
            // Signed one-bit integers hold `0` and `-1`.
            let set = if data_type == DataType::I1 { -1f32 } else { 1f32 };
            let bits = |values: [f32; 4]| {
                CoreArray::matrix(2, 2, values.map(|value| value * set).to_vec())?.convert_element_type(data_type)
            };
            let reference_left = bits([1.0, 1.0, 1.0, 0.0])?;
            let reference_right = bits([1.0, 0.0, 1.0, 1.0])?;
            let left = replicated_array(&session, &mesh, data_type, &[2, 2], &reference_left.logical_bytes());
            let right = replicated_array(&session, &mesh, data_type, &[2, 2], &reference_right.logical_bytes());
            let reference_product = reference_left.dot(&reference_right, &dimensions)?;
            let expected = if data_type == DataType::Boolean { [1.0, 1.0, 1.0, 0.0] } else { [0.0, 1.0, 1.0, 0.0] };
            assert_eq!(reference_product, bits(expected)?);
            assert_eq!(left.dot(&right, &dimensions)?.copy_to_host_bytes()?, reference_product.logical_bytes());
            if data_type == DataType::Boolean {
                // Grouped dots accept numeric inputs only.
                continue;
            }

            let reference_right = CoreArray::from_elements(ArrayType::new_static(DataType::F32, [2, 2, 2]), &[set; 8])?
                .convert_element_type(data_type)?;
            let right = replicated_array(&session, &mesh, data_type, &[2, 2, 2], &reference_right.logical_bytes());
            let reference_product = reference_left.ragged_dot(
                &reference_right,
                &reference_group_sizes,
                &RaggedDotDimensionNumbers::matmul(),
            )?;
            assert_eq!(reference_product, bits([0.0, 0.0, 1.0, 1.0])?);
            let product = left.ragged_dot(&right, &group_sizes, &RaggedDotDimensionNumbers::matmul())?;
            assert_eq!(product.copy_to_host_bytes()?, reference_product.logical_bytes());
        }
        Ok(())
    }

    #[test]
    fn test_lower_dot_general_with_fp4_and_fp6() -> Result<(), Error> {
        // `FP4` and `FP6` inputs contract at `f32`, which XLA compiles where it rejects some of those contractions, and
        // an `FP4` or `FP6` result rounds once from `f32`, saturating values that overflow (e.g., `13` becomes `7.5`
        // for `f6e2m3fn` and `7` becomes `6` for `f4e2m1fn`) where XLA would produce zero.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let dimensions = DotDimensionNumbers::inner_product();
        let cases = [
            (DataType::F6E2M3FN, None, vec![3f32, 2.0, 1.5], vec![2f32, 0.5, 4.0]),
            (DataType::F6E3M2FN, None, vec![1f32, 0.5, 0.0], vec![2f32, 4.0, 1.0]),
            (DataType::F4E2M1FN, Some(DataType::F32), vec![3f32, 2.0, 1.5], vec![2f32, 0.5, 4.0]),
            (DataType::F32, Some(DataType::F4E2M1FN), vec![3f32, 2.0, 0.0], vec![2f32, 0.5, 1.0]),
            (DataType::F32, Some(DataType::F6E3M2FN), vec![3f32, 2.0, 0.0], vec![2f32, 0.5, 1.0]),
        ];
        for (data_type, accumulation_type, left_values, right_values) in cases {
            let reference_left = CoreArray::vector(left_values)?.convert_element_type(data_type)?;
            let reference_right = CoreArray::vector(right_values)?.convert_element_type(data_type)?;
            let left = replicated_array(&session, &mesh, data_type, &[3], &reference_left.logical_bytes());
            let right = replicated_array(&session, &mesh, data_type, &[3], &reference_right.logical_bytes());
            let reference_product = reference_left.dot_with_configuration(
                &reference_right,
                &dimensions,
                DotPrecision::default(),
                accumulation_type,
                None,
                None,
            )?;
            let product = left.dot_with_configuration(
                &right,
                &dimensions,
                DotPrecision::default(),
                accumulation_type,
                None,
                None,
            )?;
            assert_eq!(product.copy_to_host_bytes()?, reference_product.logical_bytes(), "{data_type}");
        }
        assert_eq!(
            CoreArray::vector(vec![3f32, 2.0, 1.5])?.convert_element_type(DataType::F6E2M3FN)?.dot(
                &CoreArray::vector(vec![2f32, 0.5, 4.0])?.convert_element_type(DataType::F6E2M3FN)?,
                &dimensions,
            )?,
            CoreArray::scalar(7.5f32)?.convert_element_type(DataType::F6E2M3FN)?,
        );
        Ok(())
    }

    #[test]
    fn test_lower_ragged_dot_expansion() -> Result<(), Error> {
        // Group sizes with a prefix expand along a group axis that follows the prefix axes, so that every broadcast
        // stays monotonic, and a final transpose moves the group axis to the front.
        let dimensions =
            RaggedDotDimensionNumbers::new(DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![1]), 1, Some(0));
        let module = lowered_ragged_dot_module_for(
            dimensions.clone(),
            ArrayType::new_static(DataType::F32, [2, 3, 1]),
            ArrayType::new_static(DataType::F32, [2, 2, 1, 1]),
            ArrayType::new_static(DataType::I32, [2, 2]),
            RaggedDotLoweringStrategy::Decomposition,
        )?;

        assert_eq!(
            module,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<2x3x1xf32>, \
                  %arg1: tensor<2x2x1x1xf32>, %arg2: tensor<2x2xi32>) -> tensor<2x3x1xf32> {
                    %0 = stablehlo.subtract %arg2, %arg2 : tensor<2x2xi32>
                    %1 = stablehlo.maximum %arg2, %0 : tensor<2x2xi32>
                    %2 = stablehlo.convert %1 : (tensor<2x2xi32>) -> tensor<2x2xui64>
                    %c = stablehlo.constant dense<0> : tensor<ui64>
                    %c_0 = stablehlo.constant dense<3> : tensor<ui64>
                    %3 = stablehlo.clamp %c, %2, %c_0 : \
                    (tensor<ui64>, tensor<2x2xui64>, tensor<ui64>) -> tensor<2x2xui64>
                    %4 = \"stablehlo.reduce_window\"(%3, %c) \
                    <{padding = dense<[[0, 0], [1, 0]]> : tensor<2x2xi64>, \
                    window_dimensions = array<i64: 1, 2>}> ({
                    ^bb0(%arg3: tensor<ui64>, %arg4: tensor<ui64>):
                      %c_1 = stablehlo.constant dense<3> : tensor<ui64>
                      %17 = stablehlo.subtract %c_1, %arg3 : tensor<ui64>
                      %18 = stablehlo.minimum %arg4, %17 : tensor<ui64>
                      %19 = stablehlo.add %arg3, %18 : tensor<ui64>
                      stablehlo.return %19 : tensor<ui64>
                    }) : (tensor<2x2xui64>, tensor<ui64>) -> tensor<2x2xui64>
                    %5 = stablehlo.pad %4, %c, low = [0, 1], high = [0, -1], interior = [0, 0] : \
                    (tensor<2x2xui64>, tensor<ui64>) -> tensor<2x2xui64>
                    %6 = stablehlo.broadcast_in_dim %arg0, dims = [0, 2, 3] : \
                    (tensor<2x3x1xf32>) -> tensor<2x2x3x1xf32>
                    %7 = stablehlo.broadcast_in_dim %5, dims = [0, 1] : \
                    (tensor<2x2xui64>) -> tensor<2x2x3x1xui64>
                    %8 = stablehlo.broadcast_in_dim %4, dims = [0, 1] : \
                    (tensor<2x2xui64>) -> tensor<2x2x3x1xui64>
                    %9 = stablehlo.iota dim = 2 : tensor<2x2x3x1xui64>
                    %10 = stablehlo.compare LE, %7, %9, UNSIGNED : \
                    (tensor<2x2x3x1xui64>, tensor<2x2x3x1xui64>) -> tensor<2x2x3x1xi1>
                    %11 = stablehlo.compare LT, %9, %8, UNSIGNED : \
                    (tensor<2x2x3x1xui64>, tensor<2x2x3x1xui64>) -> tensor<2x2x3x1xi1>
                    %12 = stablehlo.and %10, %11 : tensor<2x2x3x1xi1>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %13 = stablehlo.broadcast_in_dim %cst, dims = [] : \
                    (tensor<f32>) -> tensor<2x2x3x1xf32>
                    %14 = stablehlo.select %12, %6, %13 : \
                    tensor<2x2x3x1xi1>, tensor<2x2x3x1xf32>
                    %15 = stablehlo.transpose %14, dims = [1, 0, 2, 3] : \
                    (tensor<2x2x3x1xf32>) -> tensor<2x2x3x1xf32>
                    %16 = stablehlo.dot_general %15, %arg1, batching_dims = [1] x [1], \
                    contracting_dims = [3, 0] x [2, 0], precision = [DEFAULT, DEFAULT] : \
                    (tensor<2x2x3x1xf32>, tensor<2x2x1x1xf32>) -> tensor<2x3x1xf32>
                    return %16 : tensor<2x3x1xf32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_einsum_matches_reference_backend() -> Result<(), Error> {
        // An einsum is staged as dots, sums, diagonals, squeezes, and transposes, which lower and execute like the
        // reference backend. Every input holds small integers, so all results are exact on both backends. Elements
        // are compared as values, because a dot without contracting dimensions keeps the sign of a zero product on
        // XLA, while the reference kernel adds every product to a positive zero.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let cases: &[(&str, &[&[usize]])] = &[
            ("ij,jk->ik", &[&[2, 3], &[3, 4]]),
            ("ijk,kl->jil", &[&[2, 3, 4], &[4, 2]]),
            ("...ij,...jk->...ik", &[&[2, 2, 3], &[2, 3, 2]]),
            ("ij,jk,kl->il", &[&[2, 3], &[3, 4], &[4, 2]]),
            ("ii->", &[&[3, 3]]),
            ("iij,j->i", &[&[2, 2, 3], &[3]]),
            ("ij,ij->ij", &[&[2, 3], &[1, 3]]),
            ("ij,k->i", &[&[2, 3], &[4]]),
            ("ab,bc,cd,de,ef->af", &[&[2, 3], &[3, 2], &[2, 3], &[3, 2], &[2, 2]]),
            ("ij->ji", &[&[2, 3]]),
        ];
        for (subscripts, shapes) in cases {
            let mut inputs = Vec::new();
            let mut reference_inputs = Vec::new();
            for (index, shape) in shapes.iter().enumerate() {
                let count = shape.iter().product::<usize>();
                let values = (0..count).map(|value| ((value * (index + 2)) % 7) as f32 - 3.0).collect::<Vec<_>>();
                reference_inputs
                    .push(CoreArray::from_elements(ArrayType::new_static(DataType::F32, shape.to_vec()), &values)?);
                inputs.push(replicated_array(&session, &mesh, DataType::F32, shape, &values_to_bytes(&values)));
            }
            let output = Einsum::einsum(subscripts, inputs.iter())?;
            let reference_output = CoreArray::einsum(subscripts, reference_inputs.iter())?;
            assert_eq!(output.r#type().shape(), reference_output.r#type().shape(), "{subscripts}");
            assert_eq!(output.copy_to_host()?.elements::<f32>()?, reference_output.elements::<f32>()?, "{subscripts}");
        }

        // An einsum of one input that ends with no sum reshards its output to a requested sharding.
        let values = (0..6).map(|value| value as f32).collect::<Vec<_>>();
        let input = replicated_array(&session, &mesh, DataType::F32, &[2, 3], &values_to_bytes(&values));
        let output_sharding = Sharding::replicated(mesh.logical_mesh().clone(), 2);
        let options = EinsumOptions::new().with_output_sharding(output_sharding.clone());
        let output = Einsum::einsum_with_options(&"ij->ji".parse()?, [&input], &options)?;
        assert_eq!(output.r#type().sharding(), Some(&output_sharding));
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);

        // The options select the path, the precision, and the accumulation type of the staged contractions.
        let values = [3.0f32, 0.5, 2.0, 4.0].map(bf16::from_f32);
        let reference = CoreArray::matrix(2, 2, values.to_vec())?;
        let input = replicated_array(&session, &mesh, DataType::BF16, &[2, 2], &reference.logical_bytes());
        let specification = "ij,jk,kl->il".parse::<EinsumSpecification>()?;
        let options = EinsumOptions::new()
            .with_path_strategy(EinsumPathStrategy::Unoptimized)
            .with_precision(DotAlgorithmPreset::BF16_BF16_F32)
            .with_accumulation_type(DataType::F32);
        let output = Einsum::einsum_with_options(&specification, [&input, &input, &input], &options)?;
        let reference_output =
            CoreArray::einsum_with_options(&specification, [&reference, &reference, &reference], &options)?;
        assert_eq!(reference_output.r#type().data_type(), DataType::F32);
        assert_eq!(output.copy_to_host_bytes()?, reference_output.logical_bytes());

        // Boolean and complex inputs, accumulation types of another kind than the inputs, algorithms over integers,
        // reductions in a path, and the dynamic programming search agree with the reference backend as well. Every
        // result is exact and no contraction is an outer product of signed zeros, so bytes are compared.
        let booleans = CoreArray::matrix(2, 2, vec![false, true, true, true])?;
        let fractions = CoreArray::matrix(2, 2, vec![1.5f32, 2.5, 0.5, 0.5])?;
        let integers = CoreArray::matrix(2, 2, vec![1u8, 2, 3, 4])?;
        let counted = EinsumOptions::new().with_accumulation_type(DataType::I32);
        let reduced = EinsumPathStrategy::Explicit(vec![
            EinsumPathStep::Reduction(0),
            EinsumPathStep::Contraction(0, 1),
            EinsumPathStep::Contraction(0, 1),
        ]);
        let complex = [(1.5f32, 0.5f32), (2.5, 0.25), (0.5, -1.0), (2.0, 0.0)];
        let complex = complex.map(|(real, imaginary)| Complex::new(real, imaginary));
        let complex = CoreArray::matrix(2, 2, complex.to_vec())?;
        let narrow = [1.0078125f32, 1.4140625, 0.5, 2.0].map(bf16::from_f32);
        let narrow = CoreArray::matrix(2, 2, narrow.to_vec())?;
        let truncated = EinsumOptions::new()
            .with_accumulation_type(DataType::I32)
            .with_precision(DotAlgorithmPreset::F32_F32_F32);
        let cases: Vec<(&str, &CoreArray, EinsumOptions)> = vec![
            ("ij,jk->ik", &booleans, EinsumOptions::new()),
            ("ij,jk,kl->il", &booleans, EinsumOptions::new()),
            ("ij,jk,kl->", &booleans, EinsumOptions::new()),
            ("ij->i", &booleans, EinsumOptions::new()),
            ("ij,jk,kl->il", &booleans, counted.clone()),
            ("ij,jk,kl->il", &fractions, counted.clone()),
            ("ij,jk->ik", &fractions, counted.clone()),
            ("ij,jk,kl->il", &integers, counted),
            (
                "ij,jk,kl->il",
                &fractions,
                EinsumOptions::new().with_path_strategy(EinsumPathStrategy::DynamicProgramming),
            ),
            ("ij,jk,kl->l", &fractions, EinsumOptions::new().with_path_strategy(reduced)),
            ("ij,jk->ik", &complex, EinsumOptions::new().with_accumulation_type(DataType::F32)),
            ("ij,jk->ik", &complex, EinsumOptions::new().with_accumulation_type(DataType::I32)),
            ("ij,jk->ik", &narrow, EinsumOptions::new().with_accumulation_type(DataType::C64)),
            ("ij,jk->ik", &narrow, truncated),
            ("ij,jk->ik", &integers, EinsumOptions::new().with_precision(DotAlgorithmPreset::F32_F32_F32)),
            ("ij,jk->ik", &booleans, EinsumOptions::new().with_precision(DotAlgorithmPreset::F32_F32_F32)),
            (
                "ij,jk,kl->il",
                &fractions,
                EinsumOptions::new()
                    .with_precision(DotAlgorithmPreset::F32_F32_F32)
                    .with_accumulation_type(DataType::C64),
            ),
        ];
        // Inputs of different element types are promoted before they are contracted.
        let lhs = replicated_array(&session, &mesh, DataType::U8, &[2, 2], &integers.logical_bytes());
        let rhs = replicated_array(&session, &mesh, DataType::F32, &[2, 2], &fractions.logical_bytes());
        let output = Einsum::einsum("ij,jk->ik", [&lhs, &rhs])?;
        let reference_output = CoreArray::einsum("ij,jk->ik", [&integers, &fractions])?;
        assert_eq!(reference_output.r#type().data_type(), DataType::F32);
        assert_eq!(output.copy_to_host_bytes()?, reference_output.logical_bytes());

        // An algorithm contracts its inputs as they are and converts its result to an accumulation type of any kind.
        // The `i16` inputs below are exact at `f32`, while `2049` rounds to `2048` at `f16`, so converting them to
        // the accumulation type first would produce zero. JAX computes one as well.
        let wide = CoreArray::vector(vec![2049i16, -2048])?;
        let ones = CoreArray::vector(vec![1i16, 1])?;
        let lhs = replicated_array(&session, &mesh, DataType::I16, &[2], &wide.logical_bytes());
        let rhs = replicated_array(&session, &mesh, DataType::I16, &[2], &ones.logical_bytes());
        let specification = "i,i->".parse::<EinsumSpecification>()?;
        let expected = [
            CoreArray::scalar(f16::from_f32(1.0))?,
            CoreArray::scalar(1i8)?,
            CoreArray::scalar(Complex::new(1.0f32, 0.0))?,
            CoreArray::scalar(true)?,
        ];
        for expected in expected {
            let accumulation_type = expected.r#type().data_type();
            let options = EinsumOptions::new()
                .with_precision(DotAlgorithmPreset::F32_F32_F32)
                .with_accumulation_type(accumulation_type);
            let output = Einsum::einsum_with_options(&specification, [&lhs, &rhs], &options)?;
            assert_eq!(output.r#type().data_type(), accumulation_type);
            assert_eq!(output.copy_to_host_bytes()?, expected.logical_bytes(), "{accumulation_type}");
            assert_eq!(CoreArray::einsum_with_options(&specification, [&wide, &ones], &options), Ok(expected));
        }

        // Inputs of different element types are rounded like the algorithm rounds them before they meet at a common
        // type. The `i32` input below rounds to `33816576` at `bf16`, where a direct conversion to `f32` would keep
        // `33685504`.
        let wide = CoreArray::vector(vec![33685505i32])?;
        let unit = CoreArray::vector(vec![1.0f32])?;
        let lhs = replicated_array(&session, &mesh, DataType::I32, &[1], &wide.logical_bytes());
        let rhs = replicated_array(&session, &mesh, DataType::F32, &[1], &unit.logical_bytes());
        let options = EinsumOptions::new()
            .with_precision(DotAlgorithmPreset::BF16_BF16_F32)
            .with_accumulation_type(DataType::F32);
        let expected = CoreArray::scalar(33816576.0f32)?;
        let output = Einsum::einsum_with_options(&specification, [&lhs, &rhs], &options)?;
        assert_eq!(output.copy_to_host_bytes()?, expected.logical_bytes());
        let output = Einsum::einsum_with_options(&specification, [&rhs, &lhs], &options)?;
        assert_eq!(output.copy_to_host_bytes()?, expected.logical_bytes());
        assert_eq!(CoreArray::einsum_with_options(&specification, [&wide, &unit], &options), Ok(expected));

        for (subscripts, reference, options) in cases {
            let input =
                replicated_array(&session, &mesh, reference.r#type().data_type(), &[2, 2], &reference.logical_bytes());
            let specification = subscripts.parse::<EinsumSpecification>()?;
            let count = specification.inputs().len();
            let output = Einsum::einsum_with_options(&specification, vec![&input; count], &options)?;
            let reference_output = CoreArray::einsum_with_options(&specification, vec![reference; count], &options)?;
            assert_eq!(output.r#type().data_type(), reference_output.r#type().data_type(), "{subscripts}");
            assert_eq!(output.copy_to_host_bytes()?, reference_output.logical_bytes(), "{subscripts} {options:?}");
        }
        Ok(())
    }

    #[test]
    fn test_einsum_output_sharding_matches_reference_backend() -> Result<(), Error> {
        // An einsum of more than one step with a requested output sharding runs inside a switch of the explicit mesh
        // axes to auto axes, like in JAX. The contracted axes of the first two inputs below are sharded alike over
        // two devices, which explicit placement of their contraction rejects as ambiguous.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build()?;
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let sharding = |dimensions: Vec<ShardingDimension>| Sharding::new(mesh.logical_mesh().clone(), dimensions);
        let shardings = [
            sharding(vec![ShardingDimension::Replicated, ShardingDimension::sharded(["x"])])?,
            sharding(vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated])?,
            sharding(vec![ShardingDimension::Replicated; 2])?,
        ];
        let mut inputs = Vec::new();
        let mut reference_inputs = Vec::new();
        for (index, sharding) in shardings.iter().enumerate() {
            let values = (0..16).map(|value| ((value * (index + 2)) % 7) as f32 - 3.0).collect::<Vec<_>>();
            let r#type = ArrayType::new_static(DataType::F32, [4, 4]);
            reference_inputs.push(CoreArray::from_elements(r#type.clone(), &values)?);
            let r#type = r#type.with_sharding(sharding.clone())?;
            inputs.push(Array::from_host_buffer(&session, r#type, mesh.clone(), None, values_to_bytes(&values))?);
        }
        let specification = "ij,jk,kl->il".parse::<EinsumSpecification>()?;
        let options = EinsumOptions::new()
            .with_path_strategy(EinsumPathStrategy::Unoptimized)
            .with_output_sharding(shardings[2].clone());
        let output = Einsum::einsum_with_options(&specification, inputs.iter(), &options)?;
        let reference_output = CoreArray::einsum("ij,jk,kl->il", reference_inputs.iter())?;
        assert_eq!(output.r#type().sharding(), Some(&shardings[2]));
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, reference_output.elements::<f32>()?);
        Ok(())
    }

    #[test]
    fn test_einsum_composite_matches_reference_backend() -> Result<(), Error> {
        // An einsum function with multiple steps executes each call as one eager dispatch of its whole body, where
        // the capability dispatches every step separately. Both agree with the reference backend.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let shapes: [&[usize]; 3] = [&[2, 3], &[3, 4], &[4, 2]];
        let mut inputs = Vec::new();
        let mut reference_inputs = Vec::new();
        for (index, shape) in shapes.iter().enumerate() {
            let count = shape.iter().product::<usize>();
            let values = (0..count).map(|value| ((value * (index + 2)) % 7) as f32 - 3.0).collect::<Vec<_>>();
            reference_inputs
                .push(CoreArray::from_elements(ArrayType::new_static(DataType::F32, shape.to_vec()), &values)?);
            inputs.push(replicated_array(&session, &mesh, DataType::F32, shape, &values_to_bytes(&values)));
        }
        let function = einsum::<ProjectedContext<Session, ArrayType>>("ij,jk,kl->il")?;
        let reference_output = CoreArray::einsum("ij,jk,kl->il", reference_inputs.iter())?;
        let dispatches = || {
            let statistics = session.eager_dispatch_statistics();
            (statistics.misses, statistics.hits)
        };

        let first = function.call(inputs.clone())?;
        assert_eq!(dispatches(), (1, 0));
        let second = function.call(inputs.clone())?;
        assert_eq!(dispatches(), (1, 1));
        for output in [first, second] {
            assert_eq!(output.r#type().shape(), reference_output.r#type().shape());
            assert_eq!(output.copy_to_host()?.elements::<f32>()?, reference_output.elements::<f32>()?);
        }
        let inline = Einsum::einsum("ij,jk,kl->il", inputs.iter())?;
        assert_eq!(dispatches(), (3, 1));
        assert_eq!(inline.copy_to_host()?.elements::<f32>()?, reference_output.elements::<f32>()?);

        // The derived rules differentiate the body of the call.
        let gradient = differentiate_at(inputs[0].clone())
            .with_captures((inputs[1].clone(), inputs[2].clone()))
            .gradient(|left, (middle, right)| function.call(vec![left, middle, right])?.einsum_with("il->", []))?;
        let reference_gradient = differentiate_at(reference_inputs[0].clone())
            .with_captures((reference_inputs[1].clone(), reference_inputs[2].clone()))
            .gradient(|left, (middle, right)| Einsum::einsum("ij,jk,kl->", [&left, &middle, &right]))?;
        assert_eq!(gradient.copy_to_host()?.elements::<f32>()?, reference_gradient.elements::<f32>()?);
        Ok(())
    }

    #[test]
    fn test_einsum_composite_lowering_shares_one_function() -> Result<(), Error> {
        // Calls of one einsum function with equal input types lower to calls of one shared function, which holds the
        // decomposition once.
        let function = einsum::<ProjectedContext<Session, ArrayType>>("ij,jk,kl->il")?;
        let traced: TracedProgram<Vec<ArrayType>, ArrayType> = trace(
            move |inputs: Vec<ArrayTracer>| {
                // The traced closure is infallible, so a failed call can only panic.
                let first = function.call(inputs.clone()).unwrap();
                function.call(vec![first, inputs[1].clone(), inputs[2].clone()]).unwrap()
            },
            vec![ArrayType::new_static(DataType::F32, [2, 2]); 3],
        )?;
        assert_eq!(
            traced.to_rendered_mlir("main", &LoweringOptions::new())?,
            indoc! {r#"
                module {
                  func.func private @ryft.einsum.v1(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>, %arg2: tensor<2x2xf32>) -> tensor<2x2xf32> {
                    %0 = stablehlo.dot_general %arg1, %arg0, contracting_dims = [0] x [1], precision = [DEFAULT, DEFAULT] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
                    %1 = stablehlo.dot_general %0, %arg2, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
                    return %1 : tensor<2x2xf32>
                  }
                  func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>, %arg2: tensor<2x2xf32>) -> tensor<2x2xf32> {
                    %0 = call @ryft.einsum.v1(%arg0, %arg1, %arg2) : (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
                    %1 = call @ryft.einsum.v1(%0, %arg1, %arg2) : (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
                    return %1 : tensor<2x2xf32>
                  }
                }
            "#},
        );
        Ok(())
    }
}
