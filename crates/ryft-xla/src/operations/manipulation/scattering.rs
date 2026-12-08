use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, ComparisonDirection, DataType, Dimension, Operation, ReductionKind, ScatterMode, ScatterOperation,
    ScatterReductionKind, Shape,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, DetachedRegion, LocationRef, Operation as MlirOperation, Region,
    Value as MlirValue, ValueRef,
};

use crate::operations::comparisons::ComparisonDirectionLoweringExtension;
use crate::operations::extrema::{FloatExtremumForm, lower_extremum};
use crate::operations::reductions::build_reduce_body_region;
use crate::{
    ArrayTypeExtension, ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, LoweringError,
    OpenDimensions, PhysicalStoragePadding, ProgramLoweringOperation, ValueRefExtension, lower_i64_vector,
    lower_index_constant,
};

impl LowerableOperation for ScatterOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, 3, ProgramError);
        check_count!("input", input_types, 3, ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        let block = &mut context.block();
        let mlir_context = context.mlir_context();
        let location = context.location();
        let dimensions = self.dimensions();
        let window_axes = (0..input_types[0].rank())
            .filter(|axis| {
                !dimensions.inserted_window_dimensions().contains(axis)
                    && !dimensions.input_batching_dimensions().contains(axis)
            })
            .collect::<Vec<_>>();
        for (&axis, &update_axis) in window_axes.iter().zip(dimensions.update_window_dimensions()) {
            let update_dimension = input_types[2].dimension(update_axis);
            if matches!(update_dimension, Dimension::Dynamic(_)) && update_dimension != input_types[0].dimension(axis) {
                return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                    operation: self.name().to_string(),
                    reason: format!(
                        "`scatter` dynamic update window axis {update_axis} must match input axis {axis}; independently \
                         sized dynamic windows are unsupported by XLA",
                    ),
                }));
            }
        }

        let index_vector_dimension = input_types[1].rank() - 1;
        let index_data_type = if input_types[1].data_type().is_unsigned() { DataType::U64 } else { DataType::I64 };
        let indices_type = input_types[1].clone().with_data_type(index_data_type);
        let mut indices = block
            .append_operation(stable_hlo::convert(
                input_values[1],
                indices_type.lower(mlir_context, location)?,
                location,
            )?)?
            .result(0)?
            .as_ref();
        if input_types[1].data_type() == DataType::I1 {
            indices = block.append_operation(stable_hlo::negate(indices, location)?)?.result(0)?.as_ref();
        }

        // Clip explicit starts in clip mode. Native scatter drops windows outside static allocation bounds, so
        // drop mode only adjusts indices when a dynamic bound requires checking against the runtime extent.
        let adjust_indices = self.mode() == ScatterMode::Clip
            || (self.mode() == ScatterMode::Drop && input_types[0].static_shape().is_none());
        if adjust_indices && !dimensions.scatter_dimensions_to_operand_dimensions().is_empty() {
            let shape_source = indices_type.static_shape().is_none().then_some(input_values[1]);
            let mut upper_bounds = Vec::new();
            let mut sentinels = Vec::new();
            for &axis in dimensions.scatter_dimensions_to_operand_dimensions() {
                let extent = input_values[0].widen_dimension_to_i64(axis, block, location)?;
                let window = match window_axes.iter().position(|window_axis| *window_axis == axis) {
                    Some(position) => input_values[2].widen_dimension_to_i64(
                        dimensions.update_window_dimensions()[position],
                        block,
                        location,
                    )?,
                    None => lower_index_constant(1, block, location)?,
                };

                // The bound is never negative on a nonempty axis, so it does not wrap when converted to an unsigned
                // index type, because type inference requires every static update window to fit the input extent, or
                // the guaranteed minimum extent of a dynamic input axis, and a dynamic update window must equal its
                // input extent (see above). An inserted axis takes a window of one, which exceeds only an empty axis,
                // whose output has no elements.
                upper_bounds
                    .push(block.append_operation(stable_hlo::subtract(extent, window, location)?)?.result(0)?.as_ref());
                if self.mode() == ScatterMode::Drop {
                    // Every dimension of a physical bound type is static.
                    let Dimension::Static(capacity) = input_types[0].physical_bound_type()?.shape().dimensions()[axis]
                    else {
                        unreachable!()
                    };
                    sentinels.push(lower_index_constant(capacity, block, location)?);
                }
            }

            let bound_type = ArrayType::new_static(index_data_type, [upper_bounds.len()]);
            let upper_bounds = lower_i64_vector(&upper_bounds, block, location)?;
            let upper_bounds = block
                .append_operation(stable_hlo::convert(
                    upper_bounds,
                    bound_type.lower(mlir_context, location)?,
                    location,
                )?)?
                .result(0)?
                .as_ref();
            let upper_bounds = lower_index_broadcast(
                upper_bounds,
                &indices_type,
                shape_source,
                &[index_vector_dimension],
                block,
                mlir_context,
                location,
            )?;
            let zero = ArrayType::scalar(index_data_type).lower_i64_splat(0, block, location)?;
            let zero = lower_index_broadcast(zero, &indices_type, shape_source, &[], block, mlir_context, location)?;
            if self.mode() == ScatterMode::Clip {
                indices = block.append_operation(stable_hlo::maximum(indices, zero, location)?)?.result(0)?.as_ref();
                indices =
                    block.append_operation(stable_hlo::minimum(indices, upper_bounds, location)?)?.result(0)?.as_ref();
            } else {
                let lower = ComparisonDirection::GreaterThanOrEqual.lower_comparison(indices, zero, block, location)?;
                let upper =
                    ComparisonDirection::LessThanOrEqual.lower_comparison(indices, upper_bounds, block, location)?;
                let mask = block.append_operation(stable_hlo::and(lower, upper, location)?)?.result(0)?.as_ref();
                let initial = ArrayType::scalar(DataType::Boolean).lower_i64_splat(1, block, location)?;
                let body = build_reduce_body_region(
                    ReductionKind::All,
                    DataType::Boolean,
                    FloatExtremumForm::TotalOrder,
                    mlir_context,
                    location,
                )?;
                let mask = block
                    .append_operation(stable_hlo::reduce(
                        &[mask],
                        &[initial],
                        &[index_vector_dimension],
                        body,
                        location,
                    )?)?
                    .result(0)?
                    .as_ref();
                let mask = lower_index_broadcast(
                    mask,
                    &indices_type.clone().with_data_type(DataType::Boolean),
                    shape_source,
                    &(0..index_vector_dimension).collect::<Vec<_>>(),
                    block,
                    mlir_context,
                    location,
                )?;
                let sentinels = lower_i64_vector(&sentinels, block, location)?;
                let sentinels = block
                    .append_operation(stable_hlo::convert(
                        sentinels,
                        bound_type.lower(mlir_context, location)?,
                        location,
                    )?)?
                    .result(0)?
                    .as_ref();
                let sentinels = lower_index_broadcast(
                    sentinels,
                    &indices_type,
                    shape_source,
                    &[index_vector_dimension],
                    block,
                    mlir_context,
                    location,
                )?;
                indices = block
                    .append_operation(stable_hlo::select(mask, indices, sentinels, location)?)?
                    .result(0)?
                    .as_ref();
            }
        }

        let attribute = mlir_context.stable_hlo_scatter_dimensions(
            dimensions.update_window_dimensions(),
            dimensions.inserted_window_dimensions(),
            dimensions.input_batching_dimensions(),
            dimensions.scatter_indices_batching_dimensions(),
            dimensions.scatter_dimensions_to_operand_dimensions(),
            index_vector_dimension,
        )?;

        let value = if context.target_platform() == Some("cuda")
            && output_types[0].data_type() == DataType::C128
            && self.kind() == ScatterReductionKind::Add
        {
            // GPU scatter with addition lacks a native complex128 atomic update. Accumulate its independent real
            // components using floating-point atomics, then reconstruct the complex result.
            let mut components = Vec::with_capacity(2);
            for imaginary in [false, true] {
                let input = if imaginary {
                    block.append_operation(stable_hlo::imag(input_values[0], location)?)?.result(0)?.as_ref()
                } else {
                    block.append_operation(stable_hlo::real(input_values[0], location)?)?.result(0)?.as_ref()
                };

                let updates = if imaginary {
                    block.append_operation(stable_hlo::imag(input_values[2], location)?)?.result(0)?.as_ref()
                } else {
                    block.append_operation(stable_hlo::real(input_values[2], location)?)?.result(0)?.as_ref()
                };

                let combiner =
                    build_scatter_combiner_region(ScatterReductionKind::Add, DataType::F64, mlir_context, location)?;
                components.push(
                    block
                        .append_operation(stable_hlo::scatter(
                            &[input],
                            indices,
                            &[updates],
                            attribute,
                            combiner,
                            !adjust_indices && self.indices_are_sorted(),
                            !adjust_indices && self.unique_indices(),
                            location,
                        )?)?
                        .result(0)?
                        .as_ref(),
                );
            }

            block
                .append_operation(stable_hlo::complex(components[0], components[1], location)?)?
                .result(0)?
                .as_ref()
        } else {
            let element_type = output_types[0].data_type();
            let combiner = build_scatter_combiner_region(self.kind(), element_type, mlir_context, location)?;

            // XLA promotes an `E8M0` scatter's storage to `f32`. Its smallest encoding then reaches the combiner as
            // an `f32` subnormal and can flush to zero before arithmetic. Scatter the byte encodings directly.
            let (input, updates) = if element_type == DataType::F8E8M0FNU {
                let input_type = input_types[0].clone().with_data_type(DataType::U8).lower(mlir_context, location)?;
                let updates_type = input_types[2].clone().with_data_type(DataType::U8).lower(mlir_context, location)?;
                let input =
                    block.append_operation(stable_hlo::bitcast_convert(input_values[0], input_type, location)?)?;
                let updates =
                    block.append_operation(stable_hlo::bitcast_convert(input_values[2], updates_type, location)?)?;
                (input.result(0)?.as_ref(), updates.result(0)?.as_ref())
            } else {
                (input_values[0], input_values[2])
            };

            // Clipping can merge formerly unique indices and change their lexicographic order, and masked sentinels
            // likewise introduce duplicates. Do not propagate either promise through that normalization.
            let scatter = block.append_operation(stable_hlo::scatter(
                &[input],
                indices,
                &[updates],
                attribute,
                combiner,
                !adjust_indices && self.indices_are_sorted(),
                !adjust_indices && self.unique_indices(),
                location,
            )?)?;

            let result = scatter.result(0)?.as_ref();
            if element_type == DataType::F8E8M0FNU {
                let output_type = output_types[0].lower(mlir_context, location)?;
                block
                    .append_operation(stable_hlo::bitcast_convert(result, output_type, location)?)?
                    .result(0)?
                    .as_ref()
            } else {
                result
            }
        };

        // Type inference gives the output type the requested sharding.
        let value = if self.output_sharding().is_some()
            && let Some(sharding) = output_types[0].sharding()
        {
            context.lower_sharding_constraint(sharding, value, OpenDimensions::All, block, location)?
        } else {
            value
        };

        Ok(vec![value])
    }
}

/// Broadcasts an index bound or mask while retaining the runtime query dimensions of an indices tensor.
fn lower_index_broadcast<'b, 'c: 'b, 't: 'c>(
    value: ValueRef<'b, 'c, 't>,
    output_type: &ArrayType,
    shape_source: Option<ValueRef<'b, 'c, 't>>,
    axes: &[usize],
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    if let Some(exemplar) = shape_source {
        let input_type = ArrayType::new(
            output_type.data_type(),
            Shape::new(axes.iter().map(|axis| output_type.shape().dimensions()[*axis].clone()).collect()),
        );
        let value = input_type.lower_padded_physical_storage(
            value,
            PhysicalStoragePadding::Constant(0.0),
            block,
            mlir_context,
            location,
        )?;
        let physical_type = output_type.physical_bound_type()?;
        let result = block
            .append_operation(stable_hlo::broadcast(
                value,
                physical_type.lower(mlir_context, location)?,
                axes,
                location,
            )?)?
            .result(0)?
            .as_ref();
        let sources = (0..output_type.rank()).map(|axis| (exemplar, axis)).collect::<Vec<_>>();
        output_type.restore_dynamic_dimensions(result, &sources, block, mlir_context, location)
    } else {
        Ok(block
            .append_operation(stable_hlo::broadcast(
                value,
                output_type.lower(mlir_context, location)?,
                axes,
                location,
            )?)?
            .result(0)?
            .as_ref())
    }
}

/// Builds the scalar combiner region of a `stablehlo.scatter` for the given [`ScatterReductionKind`], modeled on
/// [`build_reduce_body_region`]. The region's block takes the existing operand scalar and the update scalar and
/// returns the combined value. [`ScatterReductionKind::Overwrite`] returns the update directly without a combining
/// operation, arithmetic kinds apply the matching elementwise StableHLO operation, and extrema use [`lower_extremum`].
/// One-bit integers use bitwise operations, and FP6 and exponent-only values combine in a wider floating-point carrier
/// and round back after every update.
fn build_scatter_combiner_region<'c, 't>(
    kind: ScatterReductionKind,
    element_type: DataType,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<DetachedRegion<'c, 't>, Error> {
    let scalar_tensor_type = ArrayType::scalar(element_type).lower(mlir_context, location)?;

    let argument_type = if element_type == DataType::F8E8M0FNU {
        ArrayType::scalar(DataType::U8).lower(mlir_context, location)?
    } else {
        scalar_tensor_type
    };

    let block = mlir_context.block(&[(argument_type, location), (argument_type, location)]);

    let mut region = mlir_context.region();
    let mut block_ref = region.append_block(block)?;

    let left = block_ref.argument(0)?.as_ref();
    let right = block_ref.argument(1)?.as_ref();
    let (left, right) = if element_type == DataType::F8E8M0FNU {
        let left = block_ref.append_operation(stable_hlo::bitcast_convert(left, scalar_tensor_type, location)?)?;
        let right = block_ref.append_operation(stable_hlo::bitcast_convert(right, scalar_tensor_type, location)?)?;
        (left.result(0)?.as_ref(), right.result(0)?.as_ref())
    } else {
        (left, right)
    };

    let body_value = if element_type == DataType::Zero {
        left
    } else if matches!(element_type, DataType::I1 | DataType::U1) {
        // Predicate carriers need bitwise arithmetic modulo two. Signed I1 reverses the extrema order because its
        // set bit denotes -1, whereas U1's set bit denotes +1.
        match kind {
            ScatterReductionKind::Overwrite => right,
            ScatterReductionKind::Add => {
                block_ref.append_operation(stable_hlo::xor(left, right, location)?)?.result(0)?.as_ref()
            }
            ScatterReductionKind::Mul => {
                block_ref.append_operation(stable_hlo::and(left, right, location)?)?.result(0)?.as_ref()
            }
            ScatterReductionKind::Min | ScatterReductionKind::Max => {
                let use_or = (kind == ScatterReductionKind::Min) == (element_type == DataType::I1);
                if use_or {
                    block_ref.append_operation(stable_hlo::or(left, right, location)?)?.result(0)?.as_ref()
                } else {
                    block_ref.append_operation(stable_hlo::and(left, right, location)?)?.result(0)?.as_ref()
                }
            }
        }
    } else {
        // `FP6` arithmetic and comparisons fail to compile on CPU, and arithmetic on the exponent-only format runs in
        // `f32` there, which flushes its smallest value 2^-127 and turns an underflow into NaN. These formats combine
        // in the carrier of their elementwise arithmetic and round back after every update, as the reference does.
        let carrier = match (kind, element_type) {
            (ScatterReductionKind::Overwrite, _) => element_type,
            (_, DataType::F6E2M3FN | DataType::F6E3M2FN) => DataType::F32,
            (ScatterReductionKind::Add | ScatterReductionKind::Mul, DataType::F8E8M0FNU) => DataType::F64,
            _ => element_type,
        };

        let (left, right) = if carrier == element_type {
            (left, right)
        } else {
            let carrier_tensor_type = ArrayType::scalar(carrier).lower(mlir_context, location)?;
            let left = block_ref.append_operation(stable_hlo::convert(left, carrier_tensor_type, location)?)?;
            let left = left.result(0)?.as_ref();
            let right = block_ref.append_operation(stable_hlo::convert(right, carrier_tensor_type, location)?)?;
            (left, right.result(0)?.as_ref())
        };

        let combined = match kind {
            ScatterReductionKind::Overwrite => right,
            ScatterReductionKind::Add => {
                block_ref.append_operation(stable_hlo::add(left, right, location)?)?.result(0)?.as_ref()
            }
            ScatterReductionKind::Mul => {
                block_ref.append_operation(stable_hlo::multiply(left, right, location)?)?.result(0)?.as_ref()
            }
            ScatterReductionKind::Min | ScatterReductionKind::Max => lower_extremum(
                kind == ScatterReductionKind::Max,
                carrier,
                left,
                right,
                FloatExtremumForm::TotalOrder,
                &mut block_ref,
                location,
            )?,
        };

        if carrier == element_type {
            combined
        } else {
            // `FP6` has no infinities, so a sum or product that overflows saturates to the largest finite magnitude.
            // Extrema of `FP6` values are exact.
            let maximum = match (kind, element_type) {
                (ScatterReductionKind::Add | ScatterReductionKind::Mul, DataType::F6E2M3FN) => Some(7.5),
                (ScatterReductionKind::Add | ScatterReductionKind::Mul, DataType::F6E3M2FN) => Some(28.0),
                _ => None,
            };

            let combined = match maximum {
                Some(maximum) => {
                    let scalar_type = ArrayType::scalar(carrier);
                    let lower_bound = scalar_type.lower_f64_splat(-maximum, &mut block_ref, location)?;
                    let upper_bound = scalar_type.lower_f64_splat(maximum, &mut block_ref, location)?;
                    let clamped =
                        block_ref.append_operation(stable_hlo::clamp(lower_bound, combined, upper_bound, location)?)?;
                    clamped.result(0)?.as_ref()
                }
                None => combined,
            };

            let result = block_ref.append_operation(stable_hlo::convert(combined, scalar_tensor_type, location)?)?;
            result.result(0)?.as_ref()
        }
    };

    let body_value = if element_type == DataType::F8E8M0FNU {
        block_ref
            .append_operation(stable_hlo::bitcast_convert(body_value, argument_type, location)?)?
            .result(0)?
            .as_ref()
    } else {
        body_value
    };

    block_ref.append_operation(stable_hlo::r#return(&[body_value], location)?)?;

    Ok(region)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use indoc::indoc;
    use num_complex::Complex;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, ArrayBatch, ArrayBatchingPolicy, ArrayOperation, BatchAxis, BatchableOperation,
        BatchingContext, DimensionBounds, DimensionSize, DimensionVariable, DynamicArrayExtentBatchingPolicy,
        DynamicReshape, DynamicScatter, EmptyRegionDriver, FlatProgram, Linearization, LogicalMesh, MeshAxis,
        MeshAxisType, Placeholder, ProjectedContext, Reduce, Reshape, Scatter, ScatterDimensionNumbers, ScatterOptions,
        Sharding, ShardingDimension, TracingContext, TypeError, TypedProgram, ValueProjection, differentiate_at,
    };
    use ryft_pjrt::{BufferType, ExecutionDeviceInputs, ExecutionInput, Program as PjrtProgram};

    use crate::lowering::tests::{ProgramBuilder, unproject_plain_program};
    use crate::operations::Operation;
    use crate::sessions::tests::{domain_mesh, read_first_shard};
    use crate::tests::{
        execution_client, replicated_array, test_compilation_options, values_from_bytes, values_to_bytes,
    };
    use crate::{
        Array, ArrayConstant, CompilationOptions, Constant, ProgramLoweringExtension, ProgramLoweringOptions, Session,
        ToPjrt, Type, stage,
    };

    use super::*;
    use crate::operations::manipulation::tests::execute_primal_and_pullback;

    #[test]
    fn test_scatter_operation_lower() -> Result<(), Error> {
        // Scatter with addition row updates into a [3, 2] input at the row indices in a [2, 1] index array.
        // Output is [3, 2], and the Add combiner lowers to a `stablehlo.add` inside the scatter region.
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(3), Dimension::Static(2)]));
        let indices_type = ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Static(2), Dimension::Static(1)]));
        let updates_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(2), Dimension::Static(2)]));
        let operation =
            ScatterOperation::new(ScatterDimensionNumbers::new(vec![1], vec![0], vec![0]), ScatterReductionKind::Add);
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let indices = builder.add_input(indices_type);
        let updates = builder.add_input(updates_type);
        let output = builder.add_instruction(
            ArrayOperation::Scatter(operation),
            Vec::new(),
            vec![input, indices, updates],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder, Placeholder, Placeholder],
            vec![Placeholder],
        )?;
        let stablehlo = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;

        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<3x2xf32>, %arg1: tensor<2x1xi32>, %arg2: tensor<2x2xf32>) -> tensor<3x2xf32> {
                    %0 = stablehlo.convert %arg1 : (tensor<2x1xi32>) -> tensor<2x1xi64>
                    %1 = "stablehlo.scatter"(%arg0, %0, %arg2) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}> ({
                    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
                      %2 = stablehlo.add %arg3, %arg4 : tensor<f32>
                      stablehlo.return %2 : tensor<f32>
                    }) : (tensor<3x2xf32>, tensor<2x1xi64>, tensor<2x2xf32>) -> tensor<3x2xf32>
                    return %1 : tensor<3x2xf32>
                  }
                }
            "#},
        );

        // Complex scatter extrema share the explicit lexicographic combiner used by complex reductions.
        let input_type = ArrayType::new(DataType::C64, Shape::new(vec![Dimension::Static(3), Dimension::Static(2)]));
        let indices_type = ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Static(2), Dimension::Static(1)]));
        let updates_type = ArrayType::new(DataType::C64, Shape::new(vec![Dimension::Static(2), Dimension::Static(2)]));
        let operation =
            ScatterOperation::new(ScatterDimensionNumbers::new(vec![1], vec![0], vec![0]), ScatterReductionKind::Max);
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let indices = builder.add_input(indices_type);
        let updates = builder.add_input(updates_type);
        let output = builder.add_instruction(
            ArrayOperation::Scatter(operation),
            Vec::new(),
            vec![input, indices, updates],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder, Placeholder, Placeholder],
            vec![Placeholder],
        )?;
        let stablehlo = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<3x2xcomplex<f32>>, %arg1: tensor<2x1xi32>, %arg2: tensor<2x2xcomplex<f32>>) -> tensor<3x2xcomplex<f32>> {
                    %0 = stablehlo.convert %arg1 : (tensor<2x1xi32>) -> tensor<2x1xi64>
                    %1 = "stablehlo.scatter"(%arg0, %0, %arg2) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}> ({
                    ^bb0(%arg3: tensor<complex<f32>>, %arg4: tensor<complex<f32>>):
                      %2 = stablehlo.real %arg3 : (tensor<complex<f32>>) -> tensor<f32>
                      %3 = stablehlo.real %arg4 : (tensor<complex<f32>>) -> tensor<f32>
                      %4 = stablehlo.imag %arg3 : (tensor<complex<f32>>) -> tensor<f32>
                      %5 = stablehlo.imag %arg4 : (tensor<complex<f32>>) -> tensor<f32>
                      %6 = stablehlo.compare EQ, %2, %3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %7 = stablehlo.compare GT, %2, %3, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %8 = stablehlo.compare GT, %4, %5, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %9 = stablehlo.select %6, %8, %7 : tensor<i1>, tensor<i1>
                      %10 = stablehlo.select %9, %arg3, %arg4 : tensor<i1>, tensor<complex<f32>>
                      stablehlo.return %10 : tensor<complex<f32>>
                    }) : (tensor<3x2xcomplex<f32>>, tensor<2x1xi64>, tensor<2x2xcomplex<f32>>) -> tensor<3x2xcomplex<f32>>
                    return %1 : tensor<3x2xcomplex<f32>>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_scatter_operation_lower_dynamic_window() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new_static(DataType::F32, [3]));
        let indices = builder.add_input(ArrayType::new_static(DataType::I32, [1, 1]));
        let updates = builder.add_input(ArrayType::new(
            DataType::F32,
            Shape::new(vec![
                Dimension::Static(1),
                Dimension::Dynamic(DimensionVariable::new("window", DimensionBounds::new(0, Some(3))?)),
            ]),
        ));
        let output = builder.add_instruction(
            ScatterOperation::new(ScatterDimensionNumbers::new(vec![1], vec![], vec![0]), ScatterReductionKind::Add),
            Vec::new(),
            vec![input, indices, updates],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 3],
            vec![Placeholder],
        )?;
        assert!(matches!(
            unproject_plain_program(program).to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning()),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { reason, .. }))
                if reason == "`scatter` dynamic update window axis 1 must match input axis 0; independently sized dynamic \
                   windows are unsupported by XLA",
        ));
        Ok(())
    }

    #[test]
    fn test_scatter_operation_lower_index_modes() -> Result<(), Error> {
        let client = execution_client();
        for mode in [ScatterMode::Clip, ScatterMode::Drop] {
            for (unsigned, dynamic_input, dynamic_query) in
                [(false, false, false), (true, false, false), (false, true, false), (false, false, true)]
            {
                let input_values = [10i64, 20, 30, 40];
                let input_type = if dynamic_input {
                    ArrayType::new(
                        DataType::I64,
                        Shape::new(vec![Dimension::Dynamic(DimensionVariable::new(
                            "rows",
                            DimensionBounds::new(2, Some(5))?,
                        ))]),
                    )
                } else {
                    ArrayType::new_static(DataType::I64, [4])
                };
                let query = if dynamic_query {
                    Dimension::Dynamic(DimensionVariable::new("query", DimensionBounds::new(0, Some(5))?))
                } else {
                    Dimension::Static(4)
                };
                let index_data_type = if unsigned { DataType::U64 } else { DataType::I64 };
                let indices_type =
                    ArrayType::new(index_data_type, Shape::new(vec![query.clone(), Dimension::Static(1)]));
                let updates_type = ArrayType::new(DataType::I64, Shape::new(vec![query]));
                let mut builder = ProgramBuilder::new();
                let inputs = [input_type.clone(), indices_type.clone(), updates_type.clone()]
                    .into_iter()
                    .map(|r#type| builder.add_input(r#type))
                    .collect::<Vec<_>>();
                let operation = ScatterOperation::new(
                    ScatterDimensionNumbers::new(vec![], vec![0], vec![0]),
                    ScatterReductionKind::Add,
                )
                .with_mode(mode);
                let output = builder.add_instruction(operation, Vec::new(), inputs, None)?[0];
                let program = unproject_plain_program(builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                    vec![output],
                    vec![Placeholder; 3],
                    vec![Placeholder],
                )?);
                let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
                let executable = client.compile(
                    &PjrtProgram::Mlir { bytecode: module.into_bytes() },
                    &test_compilation_options(client, None),
                )?;
                let device = executable.addressable_devices()?.remove(0);
                let mut values = vec![
                    (values_to_bytes(&input_values), BufferType::I64, vec![4]),
                    (
                        if unsigned {
                            values_to_bytes(&[0u64, u64::MAX, u64::MAX, 1])
                        } else {
                            values_to_bytes(&[-2i64, -1, 4, 9])
                        },
                        index_data_type.to_pjrt(),
                        vec![4, 1],
                    ),
                    (values_to_bytes(&[1i64, 2, 3, 4]), BufferType::I64, vec![4]),
                ];
                if dynamic_input {
                    values.push((values_to_bytes(&[2i32]), BufferType::I32, vec![]));
                }
                if dynamic_query {
                    values.push((values_to_bytes(&[2i32]), BufferType::I32, vec![]));
                    values.push((values_to_bytes(&[2i32]), BufferType::I32, vec![]));
                }
                let inputs = values
                    .into_iter()
                    .map(|(bytes, data_type, shape)| {
                        let buffer =
                            client.buffer(bytes.as_slice(), data_type, shape.as_slice(), None, device.clone(), None)?;
                        Ok(ExecutionInput { buffer: Arc::new(buffer), donatable: false })
                    })
                    .collect::<Result<Vec<_>, Error>>()?;
                let outputs = executable
                    .execute(
                        vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }],
                        vec![],
                        0,
                        None,
                        None,
                        None,
                        None,
                        &[],
                    )?
                    .block_until_ready()?
                    .remove(0)
                    .outputs;
                let expected = match (mode, unsigned, dynamic_input, dynamic_query) {
                    (ScatterMode::Clip, true, _, _) => vec![11i64, 24, 30, 45],
                    (ScatterMode::Drop, true, _, _) => vec![11, 24, 30, 40],
                    (ScatterMode::Clip, _, true, _) => vec![13, 27],
                    (ScatterMode::Clip, _, _, true) => vec![13, 20, 30, 40],
                    (ScatterMode::Clip, _, _, _) => vec![13, 20, 30, 47],
                    (_, _, true, _) => vec![10, 20],
                    _ => vec![10, 20, 30, 40],
                };
                let bytes = outputs[0].copy_to_host(None)?.r#await()?;
                assert_eq!(
                    values_from_bytes::<i64>(&bytes[..expected.len() * 8]),
                    expected,
                    "mode={mode}, unsigned={unsigned}, dynamic_input={dynamic_input}, dynamic_query={dynamic_query}",
                );
            }
        }

        // A partially out-of-bounds update is dropped as a whole, whereas `Clip` moves the complete window into range.
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let input = replicated_array(&session, &mesh, DataType::I64, &[3], &values_to_bytes(&[0i64; 3]));
        let indices = replicated_array(&session, &mesh, DataType::I64, &[1, 1], &values_to_bytes(&[2i64]));
        let updates = replicated_array(&session, &mesh, DataType::I64, &[1, 2], &values_to_bytes(&[10i64, 20]));
        for (mode, expected) in [(ScatterMode::Clip, [0i64, 10, 20]), (ScatterMode::Drop, [0, 0, 0])] {
            let output = input.scatter(
                &indices,
                &updates,
                &ScatterDimensionNumbers::new(vec![1], vec![], vec![0]),
                ScatterReductionKind::Add,
                &ScatterOptions::default().with_mode(mode),
            )?;
            assert_eq!(output.copy_to_host_bytes()?, values_to_bytes(&expected), "mode={mode}");
        }
        Ok(())
    }

    #[test]
    fn test_scatter_operation_lower_window_exceeding_dynamic_extent() -> Result<(), Error> {
        // The lowering relies on every static update window fitting the guaranteed minimum extent of a dynamic input
        // axis, which `ryft-core` type inference enforces before a program can contain such a scatter.
        let input_type = ArrayType::new(
            DataType::I64,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("rows", DimensionBounds::new(1, Some(6))?))]),
        );
        for mode in [ScatterMode::PromiseInBounds, ScatterMode::Clip, ScatterMode::Drop] {
            let mut builder = ProgramBuilder::new();
            let inputs = [
                input_type.clone(),
                ArrayType::new_static(DataType::U64, [2, 1]),
                ArrayType::new_static(DataType::I64, [2, 3]),
            ]
            .into_iter()
            .map(|r#type| builder.add_input(r#type))
            .collect::<Vec<_>>();
            let operation = ScatterOperation::new(
                ScatterDimensionNumbers::new(vec![1], vec![], vec![0]),
                ScatterReductionKind::Add,
            )
            .with_mode(mode);
            assert_eq!(
                builder.add_instruction(operation, Vec::new(), inputs, None),
                Err(TypeError::invalid(
                    "`scatter` update window axis 1 extent 3 exceeds the guaranteed minimum extent 1 of dynamic input \
                     window axis 0",
                )
                .into()),
                "mode={mode}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_scatter_operation_lower_complex_add() -> Result<(), Error> {
        let client = execution_client();
        let execution_platform = client.platform_name()?;

        // CUDA lacks a native `complex128` scatter addition, so it accumulates the real and imaginary components with
        // two floating-point scatters, whereas `complex64` and other platforms keep one native complex scatter.
        for (data_type, platform, expected_module) in [
            (
                DataType::C128,
                Some("cuda"),
                indoc! {r#"
                    module {
                      func.func @main(%arg0: tensor<4xcomplex<f64>>, %arg1: tensor<2x1xi32>, %arg2: tensor<2xcomplex<f64>>) -> tensor<4xcomplex<f64>> {
                        %0 = stablehlo.convert %arg1 : (tensor<2x1xi32>) -> tensor<2x1xi64>
                        %1 = stablehlo.real %arg0 : (tensor<4xcomplex<f64>>) -> tensor<4xf64>
                        %2 = stablehlo.real %arg2 : (tensor<2xcomplex<f64>>) -> tensor<2xf64>
                        %3 = "stablehlo.scatter"(%1, %0, %2) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}> ({
                        ^bb0(%arg3: tensor<f64>, %arg4: tensor<f64>):
                          %8 = stablehlo.add %arg3, %arg4 : tensor<f64>
                          stablehlo.return %8 : tensor<f64>
                        }) : (tensor<4xf64>, tensor<2x1xi64>, tensor<2xf64>) -> tensor<4xf64>
                        %4 = stablehlo.imag %arg0 : (tensor<4xcomplex<f64>>) -> tensor<4xf64>
                        %5 = stablehlo.imag %arg2 : (tensor<2xcomplex<f64>>) -> tensor<2xf64>
                        %6 = "stablehlo.scatter"(%4, %0, %5) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}> ({
                        ^bb0(%arg3: tensor<f64>, %arg4: tensor<f64>):
                          %8 = stablehlo.add %arg3, %arg4 : tensor<f64>
                          stablehlo.return %8 : tensor<f64>
                        }) : (tensor<4xf64>, tensor<2x1xi64>, tensor<2xf64>) -> tensor<4xf64>
                        %7 = stablehlo.complex %3, %6 : tensor<4xcomplex<f64>>
                        return %7 : tensor<4xcomplex<f64>>
                      }
                    }
                "#},
            ),
            (
                DataType::C128,
                Some("cpu"),
                indoc! {r#"
                    module {
                      func.func @main(%arg0: tensor<4xcomplex<f64>>, %arg1: tensor<2x1xi32>, %arg2: tensor<2xcomplex<f64>>) -> tensor<4xcomplex<f64>> {
                        %0 = stablehlo.convert %arg1 : (tensor<2x1xi32>) -> tensor<2x1xi64>
                        %1 = "stablehlo.scatter"(%arg0, %0, %arg2) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}> ({
                        ^bb0(%arg3: tensor<complex<f64>>, %arg4: tensor<complex<f64>>):
                          %2 = stablehlo.add %arg3, %arg4 : tensor<complex<f64>>
                          stablehlo.return %2 : tensor<complex<f64>>
                        }) : (tensor<4xcomplex<f64>>, tensor<2x1xi64>, tensor<2xcomplex<f64>>) -> tensor<4xcomplex<f64>>
                        return %1 : tensor<4xcomplex<f64>>
                      }
                    }
                "#},
            ),
            (
                DataType::C64,
                Some("cuda"),
                indoc! {r#"
                    module {
                      func.func @main(%arg0: tensor<4xcomplex<f32>>, %arg1: tensor<2x1xi32>, %arg2: tensor<2xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
                        %0 = stablehlo.convert %arg1 : (tensor<2x1xi32>) -> tensor<2x1xi64>
                        %1 = "stablehlo.scatter"(%arg0, %0, %arg2) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}> ({
                        ^bb0(%arg3: tensor<complex<f32>>, %arg4: tensor<complex<f32>>):
                          %2 = stablehlo.add %arg3, %arg4 : tensor<complex<f32>>
                          stablehlo.return %2 : tensor<complex<f32>>
                        }) : (tensor<4xcomplex<f32>>, tensor<2x1xi64>, tensor<2xcomplex<f32>>) -> tensor<4xcomplex<f32>>
                        return %1 : tensor<4xcomplex<f32>>
                      }
                    }
                "#},
            ),
        ] {
            let input_types = [
                ArrayType::new_static(data_type, [4]),
                ArrayType::new_static(DataType::I32, [2, 1]),
                ArrayType::new_static(data_type, [2]),
            ];
            let mut builder = ProgramBuilder::new();
            let inputs = input_types.iter().cloned().map(|r#type| builder.add_input(r#type)).collect();
            let output = builder.add_instruction(
                ArrayOperation::Scatter(ScatterOperation::new(
                    ScatterDimensionNumbers::new(vec![], vec![0], vec![0]),
                    ScatterReductionKind::Add,
                )),
                Vec::new(),
                inputs,
                None,
            )?[0];
            let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder; 3],
                vec![Placeholder],
            )?;
            let module = (unproject_plain_program(program))
                .to_mlir("main", &ProgramLoweringOptions::new().with_target_platform(platform))?
                .into_stable_hlo();
            assert_eq!(module, expected_module, "{data_type} on {platform:?}");

            // Execute the selected backend's lowering as well as checking its rendering. In particular, the CUDA
            // double-precision complex path must sum real and imaginary updates through its two scatter kernels.
            if !platform.is_some_and(|platform| execution_platform.eq_ignore_ascii_case(platform)) {
                continue;
            }
            let executable = client.compile(
                &PjrtProgram::Mlir { bytecode: module.into_bytes() },
                &test_compilation_options(client, None),
            )?;
            let device = executable.addressable_devices()?.remove(0);
            let (input, updates, expected, buffer_type) = if data_type == DataType::C128 {
                (
                    values_to_bytes(&[1f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
                    values_to_bytes(&[10f64, -20.0, 30.0, -40.0]),
                    values_to_bytes(&[1f64, 2.0, 43.0, -56.0, 5.0, 6.0, 7.0, 8.0]),
                    BufferType::C128,
                )
            } else {
                (
                    values_to_bytes(&[1f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
                    values_to_bytes(&[10f32, -20.0, 30.0, -40.0]),
                    values_to_bytes(&[1f32, 2.0, 43.0, -56.0, 5.0, 6.0, 7.0, 8.0]),
                    BufferType::C64,
                )
            };
            let inputs = [
                (input, buffer_type, vec![4]),
                (values_to_bytes(&[1i32, 1]), BufferType::I32, vec![2, 1]),
                (updates, buffer_type, vec![2]),
            ]
            .into_iter()
            .map(|(bytes, data_type, shape)| {
                let buffer = client.buffer(bytes.as_slice(), data_type, &shape, None, device.clone(), None)?;
                Ok(ExecutionInput { buffer: Arc::new(buffer), donatable: false })
            })
            .collect::<Result<Vec<_>, Error>>()?;
            let output = executable
                .execute(
                    vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }],
                    Vec::new(),
                    0,
                    None,
                    None,
                    None,
                    None,
                    &[],
                )?
                .block_until_ready()?
                .remove(0)
                .outputs
                .remove(0);
            assert_eq!(output.copy_to_host(None)?.r#await()?, expected);
        }
        Ok(())
    }

    #[test]
    fn test_scatter_operation_lower_complex_max() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);

        // Complex extrema compare `(real, imaginary)` lexicographically, so the update `1 + 9i` replaces `1 + 5i`.
        let input = replicated_array(
            &session,
            &mesh,
            DataType::C64,
            &[3],
            &values_to_bytes(&[Complex::new(1f32, 5.0), Complex::new(2.0, -3.0), Complex::new(2.0, 4.0)]),
        );
        let indices = replicated_array(&session, &mesh, DataType::I32, &[1, 1], &values_to_bytes(&[0i32]));
        let updates =
            replicated_array(&session, &mesh, DataType::C64, &[1], &values_to_bytes(&[Complex::new(1f32, 9.0)]));
        let output = input.scatter(
            &indices,
            &updates,
            &ScatterDimensionNumbers::new(vec![], vec![0], vec![0]),
            ScatterReductionKind::Max,
            &ScatterOptions::default(),
        )?;
        assert_eq!(
            values_from_bytes::<Complex<f32>>(&output.copy_to_host_bytes()?),
            vec![Complex::new(1.0, 9.0), Complex::new(2.0, -3.0), Complex::new(2.0, 4.0)],
        );
        Ok(())
    }

    #[test]
    fn test_scatter_operation_lower_fp6_dynamic_extents() -> Result<(), Error> {
        // `FP6` scatters over a dynamic input, indices, and updates must not create `FP6` constants, which XLA's CPU
        // compiler aborts on. Three of the five allocated rows and three of the four allocated updates are live, and
        // the last live update is out of bounds and dropped.
        let client = execution_client();
        let input_bytes = [0x01u8, 0x20, 0x1f, 0x08, 0x3f];
        let index_values = [2i64, 0, 7, 1];
        let update_bytes = [0x08u8, 0x1f, 0x01, 0x20];
        for kind in [ScatterReductionKind::Overwrite, ScatterReductionKind::Add] {
            let rows = Dimension::Dynamic(DimensionVariable::new("rows", DimensionBounds::new(1, Some(6))?));
            let query = Dimension::Dynamic(DimensionVariable::new("query", DimensionBounds::new(0, Some(5))?));
            let operation = ScatterOperation::new(ScatterDimensionNumbers::new(vec![], vec![0], vec![0]), kind)
                .with_mode(ScatterMode::Drop);
            let mut builder = ProgramBuilder::new();
            let inputs = [
                ArrayType::new(DataType::F6E2M3FN, Shape::new(vec![rows])),
                ArrayType::new(DataType::I64, Shape::new(vec![query.clone(), Dimension::Static(1)])),
                ArrayType::new(DataType::F6E2M3FN, Shape::new(vec![query])),
            ]
            .into_iter()
            .map(|r#type| builder.add_input(r#type))
            .collect::<Vec<_>>();
            let output = builder.add_instruction(operation.clone(), Vec::new(), inputs, None)?[0];
            let program = unproject_plain_program(builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder; 3],
                vec![Placeholder],
            )?);
            let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
            let executable = client.compile(
                &PjrtProgram::Mlir { bytecode: module.into_bytes() },
                &test_compilation_options(client, None),
            )?;
            let device = executable.addressable_devices()?.remove(0);
            let inputs = [
                (input_bytes.to_vec(), DataType::F6E2M3FN.to_pjrt(), vec![5]),
                (values_to_bytes(&index_values), BufferType::I64, vec![4, 1]),
                (update_bytes.to_vec(), DataType::F6E2M3FN.to_pjrt(), vec![4]),
                (values_to_bytes(&[3i32]), BufferType::I32, vec![]),
                (values_to_bytes(&[3i32]), BufferType::I32, vec![]),
                (values_to_bytes(&[3i32]), BufferType::I32, vec![]),
            ]
            .into_iter()
            .map(|(bytes, data_type, shape)| {
                let buffer =
                    client.buffer(bytes.as_slice(), data_type, shape.as_slice(), None, device.clone(), None)?;
                Ok(ExecutionInput { buffer: Arc::new(buffer), donatable: false })
            })
            .collect::<Result<Vec<_>, Error>>()?;
            let outputs = executable
                .execute(
                    vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }],
                    vec![],
                    0,
                    None,
                    None,
                    None,
                    None,
                    &[],
                )?
                .block_until_ready()?
                .remove(0)
                .outputs;
            let reference =
                CoreArray::from_logical_bytes(ArrayType::new_static(DataType::F6E2M3FN, [3]), &input_bytes[..3])?;
            let reference_indices =
                CoreArray::from_elements(ArrayType::new_static(DataType::I64, [3, 1]), &index_values[..3])?;
            let reference_updates =
                CoreArray::from_logical_bytes(ArrayType::new_static(DataType::F6E2M3FN, [3]), &update_bytes[..3])?;
            let expected = reference
                .scatter(&reference_indices, &reference_updates, operation.dimensions(), kind, operation.options())?
                .logical_bytes();
            assert_eq!(outputs[0].copy_to_host(None)?.r#await()?[..3], expected, "{kind}");
            assert_eq!(values_from_bytes::<i64>(&outputs[1].copy_to_host(None)?.r#await()?), vec![3i64], "{kind}");
        }
        Ok(())
    }

    #[test]
    fn test_scatter_operation_lower_output_sharding() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])])?;
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new_static(DataType::F32, [4]));
        let indices = builder.add_input(ArrayType::new_static(DataType::I32, [2, 1]));
        let updates = builder.add_input(ArrayType::new_static(DataType::F32, [2]));
        let output = builder.add_instruction(
            ScatterOperation::new(ScatterDimensionNumbers::new(vec![], vec![0], vec![0]), ScatterReductionKind::Add)
                .with_output_sharding(sharding),
            Vec::new(),
            vec![input, indices, updates],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 3],
            vec![Placeholder],
        )?;
        let module = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning().without_boundary_shardings())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<2x1xi32>, %arg2: tensor<2xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.convert %arg1 : (tensor<2x1xi32>) -> tensor<2x1xi64>
                    %1 = "stablehlo.scatter"(%arg0, %0, %arg2) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}> ({
                    ^bb0(%arg3: tensor<f32>, %arg4: tensor<f32>):
                      %3 = stablehlo.add %arg3, %arg4 : tensor<f32>
                      stablehlo.return %3 : tensor<f32>
                    }) : (tensor<4xf32>, tensor<2x1xi64>, tensor<2xf32>) -> tensor<4xf32>
                    %2 = sdy.sharding_constraint %1 <@mesh, [{"x"}]> : tensor<4xf32>
                    return %2 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_scatter_operation_lower_jointly_mapped_over_possibly_empty_extent() -> Result<(), Error> {
        // Jointly mapping the input, the indices, and the updates of a scatter over a dynamic extent whose lower bound
        // is zero stages one scatter with paired batching axes. Its dual gather, built by the transpose of the additive
        // scatter and by the extremal JVP coefficient graph, then takes a zero batching window over that extent. This
        // runs the transformed programs on the test execution client at empty and nonempty mapped extents, through
        // both the primal and its pullback.
        type DynamicPolicy = ArrayBatchingPolicy<DynamicArrayExtentBatchingPolicy>;
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(0, Some(6))?));
        let staged_types = vec![
            ArrayType::new(DataType::F64, Shape::new(vec![extent.clone(), Dimension::Static(4)])),
            ArrayType::new(DataType::I32, Shape::new(vec![extent.clone(), Dimension::Static(1), Dimension::Static(1)])),
            ArrayType::new(DataType::F64, Shape::new(vec![extent, Dimension::Static(1)])),
        ];
        let dimensions = ScatterDimensionNumbers::new(vec![], vec![0], vec![0]);

        // The public `batch` entry runs under the static extent policy, which rejects a dynamic mapped axis before any
        // operation rule runs, so the joint rule is driven through the dynamic extent policy directly, with the mapped
        // extent read from the staged input. The staged and compiled closures cannot return errors, so they unwrap
        // them.
        let stage_scatter = |operation: ScatterOperation| -> Result<FlatProgram<Session>, Error> {
            Ok(stage::<Vec<ArrayType>, Vec<ArrayType>, _>(
                |inputs| {
                    let extent = inputs[0].dimension_size(0).unwrap();
                    let context = BatchingContext::<_, DynamicPolicy>::with_policy(
                        ProjectedContext::new(extent.context().clone()),
                        extent,
                    );
                    let batches = inputs
                        .iter()
                        .map(|input| ArrayBatch::new(input.clone(), BatchAxis::new(0)).unwrap())
                        .collect::<Vec<_>>();
                    let mut outputs = operation.batch(&context, &EmptyRegionDriver, &batches).unwrap();
                    assert_eq!(outputs.len(), 1);
                    assert_eq!(outputs[0].batch_axis(), BatchAxis::new(0));
                    vec![outputs.remove(0).into_value()]
                },
                staged_types.clone(),
                CompilationOptions::new(mesh.clone()),
            )?
            .into_inner()
            .source_program()
            .program()
            .clone())
        };

        // Specializes the primal at the concrete extent `size`, compiles the primal followed by its pullback at an
        // all-ones cotangent, runs it on the client, and returns the primal output, the input gradient, and the
        // updates gradient.
        let execute = |linearization: &Linearization<Constant, Operation>,
                       pullback: &FlatProgram<Session>,
                       size: usize,
                       values: &[f64],
                       indices: &[i32],
                       updates: &[f64]|
         -> Result<Vec<Vec<f64>>, Error> {
            let input_types = vec![
                ArrayType::new_static(DataType::F64, [size, 4]),
                ArrayType::new_static(DataType::I32, [size, 1, 1]),
                ArrayType::new_static(DataType::F64, [size, 1]),
                ArrayType::new_static(DataType::F64, [size, 4]),
            ];
            let specialized = linearization
                .primal()
                .as_ref()
                .clone()
                .specialize(&input_types[..3].iter().cloned().map(Type::from).collect::<Vec<_>>())
                .unwrap_or_else(|error| panic!("n={size} specialization: {error}\n{}", linearization.primal()));
            assert_eq!(specialized.output_types()[0], Type::from(input_types[0].clone()), "n={size}");
            let compiled = crate::compile::<Vec<ArrayType>, Vec<ArrayType>, _>(
                |inputs| {
                    let mut inputs = inputs.into_iter().map(|input| input.into_value()).collect::<Vec<_>>();
                    let cotangent = inputs.pop().unwrap();
                    let context = inputs[0].context().clone();
                    let mut outputs = linearization
                        .primal()
                        .interpret_in_context(&context, inputs)
                        .unwrap_or_else(|error| panic!("n={size} primal: {error}\n{}", linearization.primal()));
                    let mut pullback_inputs = vec![cotangent];
                    pullback_inputs.extend(outputs.split_off(1));
                    outputs.extend(
                        pullback
                            .interpret_in_context(&context, pullback_inputs)
                            .unwrap_or_else(|error| panic!("n={size} pullback: {error}\n{pullback}")),
                    );
                    outputs
                        .into_iter()
                        .map(|output| ValueProjection::<ArrayType>::into_projected(output).unwrap())
                        .collect()
                },
                input_types.clone(),
                &session,
                CompilationOptions::new(mesh.clone()),
            )
            .unwrap_or_else(|error| panic!("n={size} compilation: {error}"));
            let bytes = [
                values_to_bytes(values),
                values_to_bytes(indices),
                values_to_bytes(updates),
                values_to_bytes(&vec![1f64; size * 4]),
            ];
            let inputs = input_types
                .into_iter()
                .zip(bytes)
                .map(|(r#type, bytes)| Array::from_host_buffer(&session, r#type, mesh.clone(), None, bytes))
                .collect::<Result<Vec<_>, _>>()?;
            let outputs = compiled.executable().execute(&session, inputs)?;
            assert_eq!(outputs.len(), 3, "n={size}");
            for output in &outputs {
                assert_eq!(output.data_type(), DataType::F64);
                assert_eq!(output.mesh(), &mesh);
            }
            assert_eq!(outputs[0].shape().as_slice(), &[size, 4], "n={size}");
            assert_eq!(outputs[1].shape().as_slice(), &[size, 4], "n={size}");
            assert_eq!(outputs[2].shape().as_slice(), &[size, 1], "n={size}");
            Ok(outputs.iter().map(|output| read_first_shard::<f64>(client, output)).collect())
        };

        let all_indices = [1i32, 3, 0, 2, 3];

        // The additive scatter is linear, so its pullback is the dual gather over the paired batching axes with the
        // zero window, applied to the cotangent directly.
        let add = ScatterOperation::new(dimensions.clone(), ScatterReductionKind::Add).with_mode(ScatterMode::Clip);
        let program = stage_scatter(add)?;
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[n, 4], %1:i32[n, 1, 1], %2:f64[n, 1] .
                let %3:f64[n, 4] = scatter [
                    kind=add,
                    dimensions=(update_window=[], inserted_window=[1], scatter_to_operand=[1], operand_batching=[0], \
                        scatter_indices_batching=[0]),
                    mode=clip,
                ] %0 %1 %2
                in (%3)
            "}
            .trim_end(),
        );
        let linearization = program.linearize_with_respect_to(&[0, 2])?;
        let pullback = linearization.pullback()?.into_program();
        assert_eq!(
            pullback.to_string(),
            indoc! {"
                lambda %0:f64[n, 4], %1:i32[n, 1, 1] .
                let %2:f64[n, 1] = gather [
                    dimensions=(offset=[], collapsed_slice=[1], start_index_map=[1], batching=[(0, 0)]),
                    slice_sizes=[0, 1],
                    mode=clip,
                ] %0 %1
                in (%0, %2)
            "}
            .trim_end(),
        );
        let all_add_updates = [10f64, 20., 30., 40., 50.];
        for size in [0usize, 4, 5] {
            let values = (0..size * 4).map(|value| value as f64).collect::<Vec<_>>();
            let indices = &all_indices[..size];
            let updates = &all_add_updates[..size];
            let mut expected = values.clone();
            for (row, &index) in indices.iter().enumerate() {
                expected[row * 4 + index as usize] += updates[row];
            }
            let outputs = execute(&linearization, &pullback, size, &values, indices, updates)?;
            assert_eq!(outputs[0], expected, "add primal, n={size}");
            assert_eq!(outputs[1], vec![1f64; size * 4], "add input gradient, n={size}");
            assert_eq!(outputs[2], vec![1f64; size], "add updates gradient, n={size}");
        }

        // The minimum scatter is nonlinear, and its JVP coefficient graph reads each update's target back through the
        // shared dual gather, so the pullback routes the cotangent to whichever of the input and the update won.
        let minimum = ScatterOperation::new(dimensions, ScatterReductionKind::Min).with_mode(ScatterMode::Clip);
        let program = stage_scatter(minimum)?;
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[n, 4], %1:i32[n, 1, 1], %2:f64[n, 1] .
                let %3:f64[n, 4] = scatter [
                    kind=min,
                    dimensions=(update_window=[], inserted_window=[1], scatter_to_operand=[1], operand_batching=[0], \
                        scatter_indices_batching=[0]),
                    mode=clip,
                ] %0 %1 %2
                in (%3)
            "}
            .trim_end(),
        );
        let linearization = program.linearize_with_respect_to(&[0, 2])?;
        let pullback = linearization.pullback()?.into_program();
        assert_eq!(
            pullback.to_string(),
            indoc! {"
                lambda %0:f64[n, 4], %1:bool[n, 4], %2:bool[n, 1], %3:i32[n, 1, 1], %4:f64[n, 4] .
                let %5:f64[n, 4] = mul %4 %0
                    %6:f64[n, 1] = gather [
                        dimensions=(offset=[], collapsed_slice=[1], start_index_map=[1], batching=[(0, 0)]),
                        slice_sizes=[0, 1],
                        mode=clip,
                    ] %5 %3
                    %7:f64[n, 1] = zero_like %6
                    %8:f64[n, 1] = select %2 %6 %7
                    %9:f64[n, 1] = select %2 %7 %6
                    %10:f64[n, 4] = zero_like %5
                    %11:f64[n, 4] = select %1 %5 %10
                    %12:f64[n, 4] = select %1 %10 %5
                in (%11, %8)
            "}
            .trim_end(),
        );
        let all_min_updates = [-1f64, 100., -1., 100., -1.];
        for size in [0usize, 4, 5] {
            let values = (0..size * 4).map(|value| value as f64).collect::<Vec<_>>();
            let indices = &all_indices[..size];
            let updates = &all_min_updates[..size];
            let mut expected = values.clone();
            let mut input_gradient = vec![1f64; size * 4];
            let mut updates_gradient = vec![0f64; size];
            for (row, &index) in indices.iter().enumerate() {
                let position = row * 4 + index as usize;
                if updates[row] < values[position] {
                    expected[position] = updates[row];
                    input_gradient[position] = 0.;
                    updates_gradient[row] = 1.;
                }
            }
            let outputs = execute(&linearization, &pullback, size, &values, indices, updates)?;
            assert_eq!(outputs[0], expected, "min primal, n={size}");
            assert_eq!(outputs[1], input_gradient, "min input gradient, n={size}");
            assert_eq!(outputs[2], updates_gradient, "min updates gradient, n={size}");
        }
        Ok(())
    }

    #[test]
    fn test_scatter_operation_lower_symbolic_extent_pullback() -> Result<(), Error> {
        // Adding row updates at static queries into an input with a symbolic extent stages one clipped scatter. The
        // retained graph and its pullback are built once and replayed at two concrete extents, and repeated queries
        // accumulate their updates.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(4, Some(6))?));

        // The staged closure cannot return errors, so it unwraps them.
        let staged = stage::<Vec<ArrayType>, Vec<ArrayType>, _>(
            |inputs| {
                let indices = inputs[1].reshape(Shape::new(vec![Dimension::Static(3)])).unwrap();
                vec![
                    inputs[0]
                        .scatter_axis(&indices, &inputs[4], 0, ScatterReductionKind::Add, ScatterMode::Clip)
                        .unwrap(),
                ]
            },
            vec![
                ArrayType::new(DataType::F64, Shape::new(vec![extent, Dimension::Static(4)])),
                ArrayType::new_static(DataType::I32, [3, 1]),
                ArrayType::scalar(DataType::I32),
                ArrayType::scalar(DataType::I32),
                ArrayType::new_static(DataType::F64, [3, 4]),
            ],
            CompilationOptions::new(mesh),
        )?
        .into_inner();
        let program = staged.source_program().program().clone();
        let linearization = program.linearize_with_respect_to(&[0])?;
        let pullback = linearization.pullback()?.into_program();
        for size in [4usize, 5] {
            let mut expected = (0..size * 4).map(|value| value as f64).collect::<Vec<_>>();
            expected[4..8].iter_mut().for_each(|value| *value += 2.);
            expected[12..16].iter_mut().for_each(|value| *value += 1.);
            assert_eq!(
                execute_primal_and_pullback(&program, &linearization, &pullback, size, &[1, 1, 3], [3, 4], &[size, 4])?,
                (expected, vec![1f64; size * 4]),
                "n={size}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_scatter_operation_lower_dynamic_query_pullbacks() -> Result<(), Error> {
        // A symbolic query count reaches the scatter through `dynamic_scatter_axis`, both along the rows and along the
        // columns, whose updates then also carry the symbolic row extent. Replaying each graph with fewer queries drops
        // the last update from the primal, while the input gradient stays the identity.
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(4, Some(6))?));
        let queries = Dimension::Dynamic(DimensionVariable::new("queries", DimensionBounds::new(2, Some(4))?));
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![extent.clone(), Dimension::Static(4)]));
        let indices_type = ArrayType::new(DataType::I32, Shape::new(vec![queries.clone(), Dimension::Static(1)]));
        let trace = |axis: usize, updates_type: ArrayType| {
            TracingContext::<Constant, Operation>::trace(
                |inputs| {
                    let query_size = inputs[1].dimension_size(0)?;
                    let indices = inputs[1].dynamic_reshape(&[query_size])?;
                    Ok(vec![inputs[0].dynamic_scatter_axis(
                        &indices,
                        &inputs[4],
                        axis,
                        ScatterReductionKind::Add,
                        ScatterMode::Clip,
                    )?])
                },
                vec![
                    Type::from(input_type.clone()),
                    Type::from(indices_type.clone()),
                    Type::from(ArrayType::scalar(DataType::I32)),
                    Type::from(ArrayType::scalar(DataType::I32)),
                    Type::from(updates_type),
                ],
            )
        };

        // Row updates.
        let (_, program) =
            trace(0, ArrayType::new(DataType::F64, Shape::new(vec![queries.clone(), Dimension::Static(4)])))?;
        let linearization = program.linearize_with_respect_to(&[0])?;
        let pullback = linearization.pullback()?.into_program();
        for size in [4usize, 5] {
            let query_count = size - 2;
            let mut expected = (0..size * 4).map(|value| value as f64).collect::<Vec<_>>();
            expected[4..8].iter_mut().for_each(|value| *value += 2.);
            if query_count == 3 {
                expected[12..16].iter_mut().for_each(|value| *value += 1.);
            }
            assert_eq!(
                execute_primal_and_pullback(
                    &program,
                    &linearization,
                    &pullback,
                    size,
                    &[1, 1, 3][..query_count],
                    [query_count, 4],
                    &[size, 4],
                )?,
                (expected, vec![1f64; size * 4]),
                "rows, n={size}",
            );
        }

        // Column updates.
        let (_, program) = trace(1, ArrayType::new(DataType::F64, Shape::new(vec![extent, queries])))?;
        let linearization = program.linearize_with_respect_to(&[0])?;
        let pullback = linearization.pullback()?.into_program();
        for size in [4usize, 5] {
            let query_count = size - 2;
            let mut expected = (0..size * 4).map(|value| value as f64).collect::<Vec<_>>();
            for row in expected.as_chunks_mut::<4>().0 {
                row[1] += 2.;
                if query_count == 3 {
                    row[3] += 1.;
                }
            }
            assert_eq!(
                execute_primal_and_pullback(
                    &program,
                    &linearization,
                    &pullback,
                    size,
                    &[1, 1, 3][..query_count],
                    [size, query_count],
                    &[size, 4],
                )?,
                (expected, vec![1f64; size * 4]),
                "columns, n={size}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_scatter_operation_lower_differentiation_duplicate_overwrite() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let input = replicated_array(&session, &mesh, DataType::F32, &[2], &values_to_bytes(&[2f32, 5.0]));
        let indices = replicated_array(&session, &mesh, DataType::I32, &[2, 1], &values_to_bytes(&[0i32, 0]));
        let updates = replicated_array(&session, &mesh, DataType::F32, &[2], &values_to_bytes(&[7f32, 8.0]));

        // Duplicate overwrite may select either update. Its primal and pullback must select the same winner, and
        // untouched elements must retain their identity derivative regardless of device scheduling. The differentiated
        // closure cannot return errors, so it unwraps them.
        let (value, (input_gradient, updates_gradient)) = differentiate_at((input, updates))
            .with_captures(indices)
            .value_and_gradient(|(input, updates), indices| {
                input
                    .scatter(
                        &indices,
                        &updates,
                        &ScatterDimensionNumbers::new(vec![], vec![0], vec![0]),
                        ScatterReductionKind::Overwrite,
                        &ScatterOptions::default(),
                    )
                    .unwrap()
                    .reduce(&[0], ReductionKind::Sum)
                    .unwrap()
            })?;
        assert_eq!(input_gradient.copy_to_host()?.elements::<f32>()?, vec![0.0, 1.0]);
        let gradient = updates_gradient.copy_to_host()?.elements::<f32>()?;
        assert!(gradient == vec![1.0, 0.0] || gradient == vec![0.0, 1.0], "{gradient:?}");
        assert_eq!(value.copy_to_host()?.elements::<f32>()?, vec![5.0 + 7.0 * gradient[0] + 8.0 * gradient[1]]);
        Ok(())
    }

    #[test]
    fn test_build_scatter_combiner_region() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let dimensions = ScatterDimensionNumbers::new(vec![], vec![0], vec![0]);
        let kinds = [
            ScatterReductionKind::Overwrite,
            ScatterReductionKind::Add,
            ScatterReductionKind::Mul,
            ScatterReductionKind::Min,
            ScatterReductionKind::Max,
        ];

        // One-bit integers share the predicate carrier of Booleans but add modulo two, and the set bit of a signed
        // one-bit integer is -1, which reverses its extrema. Every pair of bits meets once, and the last element also
        // receives a duplicate update.
        let one_bit_cases =
            [(DataType::I1, kinds.as_slice()), (DataType::U1, kinds.as_slice()), (DataType::Boolean, &kinds[3..])];
        for (data_type, kinds) in one_bit_cases {
            let input_bytes = [0u8, 0, 1, 1];
            let update_bytes = [0u8, 1, 0, 1, 1];
            let index_values = [0i32, 1, 2, 3, 3];
            for &kind in kinds {
                // Duplicate overwrites may select either update, so overwrites use the first four updates only.
                let count = if kind == ScatterReductionKind::Overwrite { 4 } else { 5 };
                let input = replicated_array(&session, &mesh, data_type, &[4], &input_bytes);
                let indices = replicated_array(
                    &session,
                    &mesh,
                    DataType::I32,
                    &[count, 1],
                    &values_to_bytes(&index_values[..count]),
                );
                let updates = replicated_array(&session, &mesh, data_type, &[count], &update_bytes[..count]);
                let reference = CoreArray::from_logical_bytes(ArrayType::new_static(data_type, [4]), &input_bytes)?;
                let reference_indices =
                    CoreArray::from_elements(ArrayType::new_static(DataType::I32, [count, 1]), &index_values[..count])?;
                let reference_updates =
                    CoreArray::from_logical_bytes(ArrayType::new_static(data_type, [count]), &update_bytes[..count])?;
                let options = ScatterOptions::default();
                assert_eq!(
                    input.scatter(&indices, &updates, &dimensions, kind, &options)?.copy_to_host_bytes()?,
                    reference
                        .scatter(&reference_indices, &reference_updates, &dimensions, kind, &options)?
                        .logical_bytes(),
                    "{kind} over {data_type}",
                );
            }
        }

        // FP6 formats combine in `f32`, where sums and products that overflow saturate. The FP6 inputs hold the largest
        // finite value, its negation, one, and negative zero. The exponent-only format adds and multiplies in `f64`,
        // which keeps its smallest value 2^-127, products that underflow it, and the products 2^-127 and 2^-126 of
        // one with its two smallest values. Each update meets one input.
        let index_values = [0i32, 1, 2, 3];
        let indices = replicated_array(&session, &mesh, DataType::I32, &[4, 1], &values_to_bytes(&index_values));
        let reference_indices = CoreArray::from_elements(ArrayType::new_static(DataType::I32, [4, 1]), &index_values)?;
        for (data_type, input_bytes, update_bytes) in [
            (DataType::F6E2M3FN, [0x1fu8, 0x3f, 0x08, 0x20], [0x1fu8, 0x3f, 0x01, 0x20]),
            (DataType::F6E3M2FN, [0x1f, 0x3f, 0x0c, 0x20], [0x1f, 0x3f, 0x01, 0x20]),
            (DataType::F8E8M0FNU, [0x00, 0x0b, 0x00, 0x01], [0x00, 0x37, 0x7f, 0x7f]),
        ] {
            let input = replicated_array(&session, &mesh, data_type, &[4], &input_bytes);
            let updates = replicated_array(&session, &mesh, data_type, &[4], &update_bytes);
            let reference = CoreArray::from_logical_bytes(ArrayType::new_static(data_type, [4]), &input_bytes)?;
            let reference_updates =
                CoreArray::from_logical_bytes(ArrayType::new_static(data_type, [4]), &update_bytes)?;
            for kind in kinds {
                let options = ScatterOptions::default();
                assert_eq!(
                    input.scatter(&indices, &updates, &dimensions, kind, &options)?.copy_to_host_bytes()?,
                    reference
                        .scatter(&reference_indices, &reference_updates, &dimensions, kind, &options)?
                        .logical_bytes(),
                    "{kind} over {data_type}",
                );
            }
        }

        // Each quarter added to one rounds back to one. Narrowing only after both updates would round 1.5 to two.
        // The two products of the smallest encoding with one-half must each round back to that encoding.
        let input = replicated_array(&session, &mesh, DataType::F8E8M0FNU, &[4], &[0x7f, 0x00, 0x00, 0xff]);
        let indices = replicated_array(&session, &mesh, DataType::I32, &[4, 1], &values_to_bytes(&[0i32, 0, 2, 2]));
        let updates = replicated_array(&session, &mesh, DataType::F8E8M0FNU, &[4], &[0x7d, 0x7d, 0x7e, 0x7e]);
        for (kind, expected) in [
            (ScatterReductionKind::Add, [0x7f, 0x00, 0x7f, 0xff]),
            (ScatterReductionKind::Mul, [0x7b, 0x00, 0x00, 0xff]),
        ] {
            assert_eq!(
                input
                    .scatter(&indices, &updates, &dimensions, kind, &ScatterOptions::default())?
                    .copy_to_host_bytes()?,
                expected,
            );
        }
        Ok(())
    }

    #[test]
    fn test_lower_index_broadcast() -> Result<(), Error> {
        // Clipping indices with a dynamic query extent broadcasts the bounds through the physical allocation of the
        // indices and restores their runtime query extent, so that the clamps see operands of one type.
        let query = Dimension::Dynamic(DimensionVariable::new("query", DimensionBounds::new(0, Some(3))?));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new_static(DataType::F32, [4]));
        let indices =
            builder.add_input(ArrayType::new(DataType::I32, Shape::new(vec![query.clone(), Dimension::Static(1)])));
        let updates = builder.add_input(ArrayType::new(DataType::F32, Shape::new(vec![query])));
        let output = builder.add_instruction(
            ScatterOperation::new(ScatterDimensionNumbers::new(vec![], vec![0], vec![0]), ScatterReductionKind::Add)
                .with_mode(ScatterMode::Clip),
            Vec::new(),
            vec![input, indices, updates],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 3],
            vec![Placeholder],
        )?;
        let module = unproject_plain_program(program).to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<2x1xi32>, %arg2: tensor<2xf32>, %arg3: tensor<i32>, %arg4: tensor<i32>) -> tensor<4xf32> {
                    %0 = stablehlo.set_dimension_size %arg1, %arg3, dim = 0 : (tensor<2x1xi32>, tensor<i32>) -> tensor<?x1xi32, #stablehlo.bounds<2, ?>>
                    %1 = stablehlo.set_dimension_size %arg2, %arg4, dim = 0 : (tensor<2xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<2>>
                    %2 = stablehlo.convert %0 : (tensor<?x1xi32, #stablehlo.bounds<2, ?>>) -> tensor<?x1xi64, #stablehlo.bounds<2, ?>>
                    %3 = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<4xf32>) -> tensor<i32>
                    %4 = stablehlo.convert %3 : (tensor<i32>) -> tensor<i64>
                    %c = stablehlo.constant dense<1> : tensor<i64>
                    %5 = stablehlo.subtract %4, %c : tensor<i64>
                    %6 = stablehlo.reshape %5 : (tensor<i64>) -> tensor<1xi64>
                    %7 = stablehlo.convert %6 : tensor<1xi64>
                    %8 = stablehlo.broadcast_in_dim %7, dims = [1] : (tensor<1xi64>) -> tensor<2x1xi64>
                    %9 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?x1xi32, #stablehlo.bounds<2, ?>>) -> tensor<i32>
                    %10 = stablehlo.set_dimension_size %8, %9, dim = 0 : (tensor<2x1xi64>, tensor<i32>) -> tensor<?x1xi64, #stablehlo.bounds<2, ?>>
                    %c_0 = stablehlo.constant dense<0> : tensor<i64>
                    %11 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<i64>) -> tensor<2x1xi64>
                    %12 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?x1xi32, #stablehlo.bounds<2, ?>>) -> tensor<i32>
                    %13 = stablehlo.set_dimension_size %11, %12, dim = 0 : (tensor<2x1xi64>, tensor<i32>) -> tensor<?x1xi64, #stablehlo.bounds<2, ?>>
                    %14 = stablehlo.maximum %2, %13 : tensor<?x1xi64, #stablehlo.bounds<2, ?>>
                    %15 = stablehlo.minimum %14, %10 : tensor<?x1xi64, #stablehlo.bounds<2, ?>>
                    %16 = "stablehlo.scatter"(%arg0, %15, %1) <{indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = false}> ({
                    ^bb0(%arg5: tensor<f32>, %arg6: tensor<f32>):
                      %17 = stablehlo.add %arg5, %arg6 : tensor<f32>
                      stablehlo.return %17 : tensor<f32>
                    }) : (tensor<4xf32>, tensor<?x1xi64, #stablehlo.bounds<2, ?>>, tensor<?xf32, #stablehlo.bounds<2>>) -> tensor<4xf32>
                    return %16 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }
}
