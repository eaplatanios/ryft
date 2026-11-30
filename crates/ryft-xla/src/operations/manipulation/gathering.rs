use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, ComparisonDirection, ConvertElementType, DataType, Dimension, GatherMode, GatherOperation, ReductionKind,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::lowering::values::ArrayLiteralLoweringExtension;
use crate::operations::comparisons::ComparisonDirectionLoweringExtension;
use crate::operations::extrema::FloatExtremumForm;
use crate::operations::reductions::build_reduce_body_region;
use crate::{
    ArrayTypeExtension, ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, OpenDimensions,
    PhysicalStoragePadding, ProgramLoweringOperation, ValueRefExtension, lower_i64_vector, lower_index_constant,
};

impl LowerableOperation for GatherOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        check_count!("input", input_values, 2, ProgramError);
        check_count!("input", input_types, 2, ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        let block = &mut context.block();
        let mlir_context = context.mlir_context();
        let location = context.location();

        // Native gather expects integer indices, whereas the one-bit MLIR carrier denotes a predicate. Widen
        // every index family without changing its signedness and explicitly recover the numeric value of `I1`
        // (i.e., -1 or 0).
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

        let dimensions = self.dimensions();
        let (input_batching, indices_batching): (Vec<_>, Vec<_>) =
            dimensions.batching_dimensions().iter().copied().unzip();
        let index_vector_dimension = input_types[1].rank() - 1;
        let attribute = mlir_context.stable_hlo_gather_dimensions(
            dimensions.offset_dimensions(),
            dimensions.collapsed_slice_dimensions(),
            &input_batching,
            &indices_batching,
            dimensions.start_index_map(),
            index_vector_dimension,
        )?;

        // Paired axes select matching batch coordinates and do not contribute window coordinates. Use the canonical
        // window entry when the extent proves which form is valid, which is zero for an empty axis and one for a
        // non-empty axis. A retained symbolic batch may have used zero to admit an empty extent, and leaving that entry
        // zero after specialization to a nonempty batch can make XLA replace the entire gather with zeros. If the
        // extent can still be zero or positive, retain the original entry, because changing it to one would violate
        // the gather window bound on an input that is empty at runtime. This does not add support for unspecialized
        // batching over extents that are zero at runtime.
        let mut slice_sizes = self.slice_sizes().to_vec();
        for &(axis, _) in dimensions.batching_dimensions() {
            let bounds = input_types[0].dimension(axis).bounds();
            if bounds.upper() == Some(1) {
                slice_sizes[axis] = 0;
            } else if bounds.lower() > 0 {
                slice_sizes[axis] = 1;
            }
        }

        let result = block.append_operation(stable_hlo::gather(
            input_values[0],
            indices,
            attribute,
            &slice_sizes,
            self.indices_are_sorted(),
            location,
        )?)?;

        let result = result.result(0)?.as_ref();
        let value = if self.mode() == &GatherMode::PromiseInBounds
            || (self.mode() == &GatherMode::Clip && input_types[0].static_shape().is_some())
        {
            result
        } else {
            // Build predicates with static allocation types so scalar broadcasts need no runtime sizes.
            // Restore the query extents after adjusting the gather result.
            let comparison_type = indices_type.physical_bound_type()?;
            let physical_output_type = output_types[0].physical_bound_type()?;

            // Restoring the query extents below discards every padded position. XLA's CPU compiler aborts on `FP6`
            // constants, so `FP6` results expose their allocation without materializing a padding value.
            let fp6_output = matches!(output_types[0].data_type(), DataType::F6E2M3FN | DataType::F6E3M2FN);
            let indices = indices_type.lower_padded_physical_storage(
                indices,
                PhysicalStoragePadding::Constant(0.0),
                block,
                mlir_context,
                location,
            )?;

            // Widen before comparing, because a legal input extent can exceed the range of an `i8` or `u8` index. In
            // particular, converting `u64` indices to `i64` would turn the largest values into negative indices or wrap
            // a clipping operation. The bounds themselves are nonnegative because type inference requires each slice
            // to fit the input extent, or the guaranteed minimum extent of a dynamic input axis.
            let mut upper_bounds = Vec::with_capacity(dimensions.start_index_map().len());
            for &axis in dimensions.start_index_map() {
                let extent = match input_types[0].shape().dimensions()[axis] {
                    Dimension::Static(extent) => lower_index_constant(extent, block, location)?,
                    Dimension::Dynamic(_) => input_values[0].widen_dimension_to_i64(axis, block, location)?,
                };
                let window = lower_index_constant(self.slice_sizes()[axis], block, location)?;
                upper_bounds
                    .push(block.append_operation(stable_hlo::subtract(extent, window, location)?)?.result(0)?.as_ref());
            }
            let upper_bounds = lower_i64_vector(&upper_bounds, block, location)?;
            let upper_bounds_type = ArrayType::new_static(index_data_type, [dimensions.start_index_map().len()]);
            let upper_bounds = block
                .append_operation(stable_hlo::convert(
                    upper_bounds,
                    upper_bounds_type.lower(mlir_context, location)?,
                    location,
                )?)?
                .result(0)?
                .as_ref();
            let upper_bounds = block
                .append_operation(stable_hlo::broadcast(
                    upper_bounds,
                    comparison_type.lower(mlir_context, location)?,
                    &[index_vector_dimension],
                    location,
                )?)?
                .result(0)?
                .as_ref();

            let zero = comparison_type.lower_i64_splat(0, block, location)?;
            let adjusted = if self.mode() == &GatherMode::Clip {
                // Native gather clamps against allocation capacities, which can exceed a dynamic input's logical size.
                // Clamp explicitly before gathering, then carry query sizes from the original gather's result.
                let clipped =
                    block.append_operation(stable_hlo::maximum(indices, zero, location)?)?.result(0)?.as_ref();
                let clipped =
                    block.append_operation(stable_hlo::minimum(clipped, upper_bounds, location)?)?.result(0)?.as_ref();

                // Componentwise clamping can change the lexicographic order, so discard the sorting hint.
                let clipped = block
                    .append_operation(stable_hlo::gather(
                        input_values[0],
                        clipped,
                        attribute,
                        &slice_sizes,
                        false,
                        location,
                    )?)?
                    .result(0)?
                    .as_ref();

                if fp6_output {
                    output_types[0].lower_physical_storage(clipped, block, mlir_context, location)?
                } else {
                    output_types[0].lower_padded_physical_storage(
                        clipped,
                        PhysicalStoragePadding::Constant(0.0),
                        block,
                        mlir_context,
                        location,
                    )?
                }
            } else {
                // Fill mode masks whole windows with any out-of-bounds index.
                let upper_mask =
                    ComparisonDirection::LessThanOrEqual.lower_comparison(indices, upper_bounds, block, location)?;
                let lower_mask =
                    ComparisonDirection::GreaterThanOrEqual.lower_comparison(indices, zero, block, location)?;
                let mask =
                    block.append_operation(stable_hlo::and(lower_mask, upper_mask, location)?)?.result(0)?.as_ref();
                let initial = ArrayType::scalar(DataType::Boolean).lower_i64_splat(1, block, location)?;
                let reduction = build_reduce_body_region(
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
                        reduction,
                        location,
                    )?)?
                    .result(0)?
                    .as_ref();
                let batch_axes = (0..output_types[0].rank())
                    .filter(|axis| !dimensions.offset_dimensions().contains(axis))
                    .collect::<Vec<_>>();
                let mask_type = physical_output_type.clone().with_data_type(DataType::Boolean);
                let mask = block
                    .append_operation(stable_hlo::broadcast(
                        mask,
                        mask_type.lower(mlir_context, location)?,
                        &batch_axes,
                        location,
                    )?)?
                    .result(0)?
                    .as_ref();

                let data_type = output_types[0].data_type();
                let fill = self.options().resolved_fill_value(data_type)?;
                let scalar_type = ArrayType::scalar(data_type).lower(mlir_context, location)?;
                let fill = if matches!(data_type, DataType::F6E2M3FN | DataType::F6E3M2FN) {
                    // XLA's CPU compiler aborts on FP6 constants, including folded ones, so the fill value is an exact
                    // `f32` constant that converts behind an optimization barrier.
                    let fill = fill.convert_element_type(DataType::F32)?;
                    let float_type = ArrayType::scalar(DataType::F32).lower(mlir_context, location)?;
                    let fill = block.append_operation(stable_hlo::constant(
                        fill.lower_attribute(float_type, mlir_context)?,
                        location,
                    )?)?;
                    let fill = fill.result(0)?.as_ref();
                    let fill = block.append_operation(stable_hlo::optimization_barrier(&[fill], location)?)?;
                    let fill = fill.result(0)?.as_ref();
                    block.append_operation(stable_hlo::convert(fill, scalar_type, location)?)?.result(0)?.as_ref()
                } else {
                    block
                        .append_operation(stable_hlo::constant(
                            fill.lower_attribute(scalar_type, mlir_context)?,
                            location,
                        )?)?
                        .result(0)?
                        .as_ref()
                };
                let fill = block
                    .append_operation(stable_hlo::broadcast(
                        fill,
                        physical_output_type.lower(mlir_context, location)?,
                        &[],
                        location,
                    )?)?
                    .result(0)?
                    .as_ref();

                let physical_result = if fp6_output {
                    output_types[0].lower_physical_storage(result, block, mlir_context, location)?
                } else {
                    output_types[0].lower_padded_physical_storage(
                        result,
                        PhysicalStoragePadding::Constant(0.0),
                        block,
                        mlir_context,
                        location,
                    )?
                };

                block
                    .append_operation(stable_hlo::select(mask, physical_result, fill, location)?)?
                    .result(0)?
                    .as_ref()
            };

            let sources = (0..output_types[0].rank()).map(|axis| (result, axis)).collect::<Vec<_>>();
            output_types[0].restore_dynamic_dimensions(adjusted, &sources, block, mlir_context, location)?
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, ArrayBatch, ArrayBatchingPolicy, ArrayOperation, ArrayType, BatchAxis, BatchableOperation,
        BatchingContext, Complex, DataType, Diagonal, Dimension, DimensionBounds, DimensionSize, DimensionVariable,
        DynamicArrayExtentBatchingPolicy, DynamicGather, DynamicReshape, DynamicSliceWithDimensions, EmptyRegionDriver,
        FlatProgram, Gather, GatherDimensionNumbers, GatherMode, GatherOperation, GatherOptions, Linearization,
        LogicalMesh, MeshAxis, MeshAxisType, Placeholder, ProjectedContext, Reduce, ReductionKind, Reshape, Shape,
        Sharding, ShardingDimension, TracingContext, Typed, TypedProgram, ValueProjection, differentiate_at, i1,
    };
    use ryft_pjrt::{BufferType, ExecutionDeviceInputs, ExecutionInput, Program as PjrtProgram};

    use crate::lowering::tests::{ProgramBuilder, unproject_plain_program};
    use crate::operations::Operation;
    use crate::sessions::tests::{domain_mesh, read_first_shard};
    use crate::tests::{
        execution_client, replicated_array, test_compilation_options, values_from_bytes, values_to_bytes,
    };
    use crate::{
        Array, ArrayConstant, Constant, Error, Options, ProgramLoweringExtension, ProgramLoweringOptions, Session,
        ToPjrt, Type,
    };

    /// Specializes `program` at an `f64[size, 4]` input, compiles the primal of `linearization` followed by `pullback`
    /// at an all-ones output cotangent of `output_shape`, and returns the primal output and the gradient with respect
    /// to that input after checking their shapes. The input holds `0, 1, 2, ...` and the remaining inputs are
    /// `indices` with a trailing unit axis, the scalars one and zero, and all-ones updates of `updates_shape`.
    fn execute_primal_and_pullback(
        program: &FlatProgram<Session>,
        linearization: &Linearization<Constant, Operation>,
        pullback: &FlatProgram<Session>,
        size: usize,
        indices: &[i32],
        updates_shape: [usize; 2],
        output_shape: &[usize],
    ) -> Result<(Vec<f64>, Vec<f64>), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let output_type = ArrayType::new_static(DataType::F64, output_shape.to_vec());
        let input_types = vec![
            ArrayType::new_static(DataType::F64, [size, 4]),
            ArrayType::new_static(DataType::I32, [indices.len(), 1]),
            ArrayType::scalar(DataType::I32),
            ArrayType::scalar(DataType::I32),
            ArrayType::new_static(DataType::F64, updates_shape),
            output_type.clone(),
        ];
        let specialized =
            program.clone().specialize(&input_types[..5].iter().cloned().map(Type::from).collect::<Vec<_>>())?;
        assert_eq!(specialized.output_types(), vec![Type::from(output_type)], "n={size}");

        // The compiled closure cannot return errors, so it unwraps them.
        let compiled = crate::compile::<_, Vec<ArrayType>, Vec<ArrayType>>(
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
            Options::new(mesh.clone()),
        )?;
        let bytes = [
            values_to_bytes(&(0..size * 4).map(|value| value as f64).collect::<Vec<_>>()),
            values_to_bytes(indices),
            values_to_bytes(&[1i32]),
            values_to_bytes(&[0i32]),
            values_to_bytes(&vec![1f64; updates_shape.iter().product()]),
            values_to_bytes(&vec![1f64; output_shape.iter().product()]),
        ];
        let inputs = input_types
            .into_iter()
            .zip(bytes)
            .map(|(r#type, bytes)| Array::from_host_buffer(&session, r#type, mesh.clone(), None, bytes))
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = compiled.executable().execute(&session, inputs)?;
        assert_eq!(outputs.len(), 2, "n={size}");
        for output in &outputs {
            assert_eq!(output.data_type(), DataType::F64);
            assert_eq!(output.mesh(), &mesh);
        }
        assert_eq!(outputs[0].shape().as_slice(), output_shape, "n={size}");
        assert_eq!(outputs[1].shape().as_slice(), &[size, 4], "n={size}");
        Ok((read_first_shard::<f64>(client, &outputs[0]), read_first_shard::<f64>(client, &outputs[1])))
    }

    #[test]
    fn test_gather_operation_lower() -> Result<(), Error> {
        // Take whole rows of a [3, 2] matrix at the row indices in a [2, 1] index array. Offset axis 1 carries the
        // row with slice sizes [1, 2], and axis 0 is collapsed because the start indices select it. Output is [2, 2].
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(3), Dimension::Static(2)]));
        let indices_type = ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Static(2), Dimension::Static(1)]));
        let operation = GatherOperation::new(GatherDimensionNumbers::new(vec![1], vec![0], vec![0]), vec![1, 2]);
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let indices = builder.add_input(indices_type);
        let output =
            builder.add_instruction(ArrayOperation::Gather(operation), Vec::new(), vec![input, indices], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder, Placeholder],
            vec![Placeholder],
        )?;
        let stablehlo = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;

        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<3x2xf32>, %arg1: tensor<2x1xi32>) -> tensor<2x2xf32> {
                    %0 = stablehlo.convert %arg1 : (tensor<2x1xi32>) -> tensor<2x1xi64>
                    %1 = "stablehlo.gather"(%arg0, %0) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 2>}> : (tensor<3x2xf32>, tensor<2x1xi64>) -> tensor<2x2xf32>
                    return %1 : tensor<2x2xf32>
                  }
                }
            "#},
        );

        // Gather preserves the query batch extent reconstructed from the hidden boundary input.
        let query = DimensionVariable::new("query", DimensionBounds::new(1, Some(5))?);
        let indices_type =
            ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Dynamic(query), Dimension::Static(1)]));
        let operation = GatherOperation::new(GatherDimensionNumbers::new(vec![1], vec![0], vec![0]), vec![1, 2]);
        let mut builder = ProgramBuilder::new();
        let input = builder
            .add_input(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(3), Dimension::Static(2)])));
        let indices = builder.add_input(indices_type);
        let output =
            builder.add_instruction(ArrayOperation::Gather(operation), Vec::new(), vec![input, indices], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder, Placeholder],
            vec![Placeholder],
        )?;
        let stablehlo = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<3x2xf32>, %arg1: tensor<4x1xi32>, %arg2: tensor<i32>) -> (tensor<?x2xf32, #stablehlo.bounds<4, ?>>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg1, %arg2, dim = 0 : (tensor<4x1xi32>, tensor<i32>) -> tensor<?x1xi32, #stablehlo.bounds<4, ?>>
                    %1 = stablehlo.convert %0 : (tensor<?x1xi32, #stablehlo.bounds<4, ?>>) -> tensor<?x1xi64, #stablehlo.bounds<4, ?>>
                    %2 = "stablehlo.gather"(%arg0, %1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 2>}> : (tensor<3x2xf32>, tensor<?x1xi64, #stablehlo.bounds<4, ?>>) -> tensor<?x2xf32, #stablehlo.bounds<4, ?>>
                    %3 = stablehlo.get_dimension_size %2, dim = 0 : (tensor<?x2xf32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %4 = stablehlo.convert %3 : (tensor<i32>) -> tensor<i64>
                    return %2, %4 : tensor<?x2xf32, #stablehlo.bounds<4, ?>>, tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_gather_operation_lower_clip_mode() -> Result<(), Error> {
        // `Clip` is the default out-of-bounds behavior of StableHLO `gather`, so a gather in `Clip` mode lowers to the
        // bare `stablehlo.gather` without extra clamp operations, just like the in-bounds default, rather than
        // failing.
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(3), Dimension::Static(2)]));
        let indices_type = ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Static(2), Dimension::Static(1)]));
        let operation = GatherOperation::new(GatherDimensionNumbers::new(vec![1], vec![0], vec![0]), vec![1, 2])
            .with_mode(GatherMode::Clip);
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type);
        let indices = builder.add_input(indices_type);
        let output =
            builder.add_instruction(ArrayOperation::Gather(operation), Vec::new(), vec![input, indices], None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder, Placeholder],
            vec![Placeholder],
        )?;
        let stablehlo = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;

        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<3x2xf32>, %arg1: tensor<2x1xi32>) -> tensor<2x2xf32> {
                    %0 = stablehlo.convert %arg1 : (tensor<2x1xi32>) -> tensor<2x1xi64>
                    %1 = "stablehlo.gather"(%arg0, %0) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 2>}> : (tensor<3x2xf32>, tensor<2x1xi64>) -> tensor<2x2xf32>
                    return %1 : tensor<2x2xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_gather_operation_lower_fill_windows() -> Result<(), Error> {
        let client = execution_client();
        let input =
            CoreArray::from_elements(ArrayType::new_static(DataType::I64, [300]), &(0i64..300).collect::<Vec<_>>())?;
        let fill = 9_007_199_254_740_993i64;
        let windows = GatherOperation::new(GatherDimensionNumbers::new(vec![1], vec![], vec![0]), vec![3])
            .with_mode(GatherMode::Fill { value: None });
        let cases = [
            (
                CoreArray::scalar(7i64)?,
                CoreArray::from_elements(ArrayType::new_static(DataType::I32, [2, 0]), &[] as &[i32])?,
                GatherOperation::new(GatherDimensionNumbers::new(vec![], vec![], vec![]), vec![])
                    .with_mode(GatherMode::Fill { value: None }),
                values_to_bytes(&[7i64, 7]),
            ),
            (
                CoreArray::from_elements(ArrayType::new_static(DataType::I64, [2, 3]), &[10i64, 20, 30, 40, 50, 60])?,
                CoreArray::from_elements(ArrayType::new_static(DataType::I32, [2, 2, 1]), &[0i32, 2, 1, 3])?,
                GatherOperation::new(
                    GatherDimensionNumbers::new(vec![], vec![1], vec![1]).with_batching_dimensions(vec![(0, 0)]),
                    vec![1, 1],
                )
                .with_mode(GatherMode::Fill { value: None }),
                values_to_bytes(&[10i64, 30, 50, i64::MIN]),
            ),
            (
                input.clone(),
                CoreArray::from_elements(ArrayType::new_static(DataType::I1, [2, 1]), &[i1::new(-1)?, i1::new(0)?])?,
                windows.clone(),
                values_to_bytes(&[i64::MIN, i64::MIN, i64::MIN, 0, 1, 2]),
            ),
            (
                input.clone(),
                CoreArray::from_elements(ArrayType::new_static(DataType::I8, [3, 1]), &[-1i8, 0, 127])?,
                windows.clone().with_mode(GatherMode::Fill { value: Some(Box::new(CoreArray::scalar(fill)?)) }),
                values_to_bytes(&[fill, fill, fill, 0, 1, 2, 127, 128, 129]),
            ),
            (
                input.clone(),
                CoreArray::from_elements(ArrayType::new_static(DataType::U64, [3, 1]), &[0u64, 299, u64::MAX])?,
                windows.clone(),
                values_to_bytes(&[0i64, 1, 2, i64::MIN, i64::MIN, i64::MIN, i64::MIN, i64::MIN, i64::MIN]),
            ),
            (
                input,
                CoreArray::from_elements(ArrayType::new_static(DataType::I64, [2, 1]), &[297i64, 298])?,
                windows,
                values_to_bytes(&[297i64, 298, 299, i64::MIN, i64::MIN, i64::MIN]),
            ),
            (
                CoreArray::from_elements(ArrayType::new_static(DataType::C64, [1]), &[Complex::new(2.0f32, -3.0)])?,
                CoreArray::from_elements(ArrayType::new_static(DataType::I32, [2, 1]), &[0i32, 1])?,
                GatherOperation::new(GatherDimensionNumbers::new(vec![], vec![0], vec![0]), vec![1]).with_mode(
                    GatherMode::Fill { value: Some(Box::new(CoreArray::scalar(Complex::new(-0.0f32, 7.0))?)) },
                ),
                values_to_bytes(&[2.0f32, -3.0, -0.0, 7.0]),
            ),
        ];
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let upload = |value: &CoreArray| {
            Array::from_host_buffer(&session, value.r#type().into_owned(), mesh.clone(), None, value.logical_bytes())
        };
        for (input, indices, operation, expected) in cases {
            let output = upload(&input)?.gather(
                &upload(&indices)?,
                operation.dimensions(),
                operation.slice_sizes(),
                operation.options(),
            )?;
            assert_eq!(output.copy_to_host_bytes()?, expected, "{operation}");
        }
        // Bounds checks use logical input extents rather than padded allocation capacity.
        for mode in [GatherMode::Clip, GatherMode::Fill { value: None }] {
            let input_type = ArrayType::new(
                DataType::I64,
                Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("rows", DimensionBounds::new(1, Some(5))?))]),
            );
            let query = Dimension::Dynamic(DimensionVariable::new("query", DimensionBounds::new(0, Some(3))?));
            let indices_type = ArrayType::new(DataType::I64, Shape::new(vec![query.clone(), Dimension::Static(1)]));
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(input_type.clone());
            let indices = builder.add_input(indices_type.clone());
            let output = builder.add_instruction(
                GatherOperation::new(GatherDimensionNumbers::new(vec![], vec![0], vec![0]), vec![1])
                    .with_mode(mode.clone()),
                Vec::new(),
                vec![input, indices],
                None,
            )?[0];
            let program = unproject_plain_program(builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder; 2],
                vec![Placeholder],
            )?);
            let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
            let executable = client.compile(
                &PjrtProgram::Mlir { bytecode: module.into_bytes() },
                &test_compilation_options(client, None),
            )?;
            let device = executable.addressable_devices()?.remove(0);
            for query_size in [2i32, 1, 0] {
                let inputs = [
                    (values_to_bytes(&[10i64, 20, 30, 40]), BufferType::I64, vec![4]),
                    (values_to_bytes(&[1i64, 3]), BufferType::I64, vec![2, 1]),
                    (values_to_bytes(&[2i32]), BufferType::I32, vec![]),
                    (values_to_bytes(&[query_size]), BufferType::I32, vec![]),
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
                let expected = if mode == GatherMode::Clip { vec![20i64, 20] } else { vec![20, i64::MIN] };
                let bytes = outputs[0].copy_to_host(None)?.r#await()?;
                let actual = values_from_bytes::<i64>(&bytes[..query_size as usize * 8]);
                assert_eq!(actual, &expected[..query_size as usize]);
                assert_eq!(
                    values_from_bytes::<i64>(&outputs[1].copy_to_host(None)?.r#await()?),
                    vec![i64::from(query_size)],
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_gather_operation_lower_fill_fp6() -> Result<(), Error> {
        // XLA's CPU compiler aborts on FP6 constants, so FP6 fill values must not reach it as constants. The input
        // holds the smallest subnormal, negative zero, and the largest finite value of each format.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let index_values = [-1i32, 1, 2];
        let indices = replicated_array(&session, &mesh, DataType::I32, &[3, 1], &values_to_bytes(&index_values));
        let reference_indices = CoreArray::from_elements(ArrayType::new_static(DataType::I32, [3, 1]), &index_values)?;
        let dimensions = GatherDimensionNumbers::new(vec![1], vec![], vec![0]);
        for data_type in [DataType::F6E2M3FN, DataType::F6E3M2FN] {
            let bytes = [0x01u8, 0x20, 0x1f];
            let input = replicated_array(&session, &mesh, data_type, &[3], &bytes);
            let reference = CoreArray::from_logical_bytes(ArrayType::new_static(data_type, [3]), &bytes)?;
            let negative_zero = CoreArray::from_logical_bytes(ArrayType::scalar(data_type), &[0x20])?;
            for mode in [GatherMode::Fill { value: None }, GatherMode::Fill { value: Some(Box::new(negative_zero)) }] {
                let options = GatherOptions::default().with_mode(mode);
                assert_eq!(
                    input.gather(&indices, &dimensions, &[2], &options)?.copy_to_host_bytes()?,
                    reference.gather(&reference_indices, &dimensions, &[2], &options)?.logical_bytes(),
                    "{data_type} with {}",
                    options.mode(),
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_gather_operation_lower_fp6_dynamic_extents() -> Result<(), Error> {
        // Exposing the physical allocation of a dynamic FP6 result must not pad it with an FP6 constant, which XLA's CPU
        // compiler aborts on. Fill mode exposes its gathered windows, and clipping against a dynamic input exposes its
        // second gather. Three of the four allocated queries and three of the five allocated rows are live.
        let client = execution_client();
        let input_bytes = [0x01u8, 0x20, 0x1f, 0x08, 0x3f];
        let index_values = [2i64, -1, 1, 7];
        for (mode, dynamic_input) in [(GatherMode::Fill { value: None }, false), (GatherMode::Clip, true)] {
            let rows = if dynamic_input {
                Dimension::Dynamic(DimensionVariable::new("rows", DimensionBounds::new(1, Some(6))?))
            } else {
                Dimension::Static(5)
            };
            let query = Dimension::Dynamic(DimensionVariable::new("query", DimensionBounds::new(0, Some(5))?));
            let operation = GatherOperation::new(GatherDimensionNumbers::new(vec![], vec![0], vec![0]), vec![1])
                .with_mode(mode.clone());
            let mut builder = ProgramBuilder::new();
            let input = builder.add_input(ArrayType::new(DataType::F6E2M3FN, Shape::new(vec![rows])));
            let indices =
                builder.add_input(ArrayType::new(DataType::I64, Shape::new(vec![query, Dimension::Static(1)])));
            let output = builder.add_instruction(operation.clone(), Vec::new(), vec![input, indices], None)?[0];
            let program = unproject_plain_program(builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
                vec![output],
                vec![Placeholder; 2],
                vec![Placeholder],
            )?);
            let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
            let executable = client.compile(
                &PjrtProgram::Mlir { bytecode: module.into_bytes() },
                &test_compilation_options(client, None),
            )?;
            let device = executable.addressable_devices()?.remove(0);
            let mut values = vec![
                (input_bytes.to_vec(), DataType::F6E2M3FN.to_pjrt(), vec![5]),
                (values_to_bytes(&index_values), BufferType::I64, vec![4, 1]),
            ];
            if dynamic_input {
                values.push((values_to_bytes(&[3i32]), BufferType::I32, vec![]));
            }
            values.push((values_to_bytes(&[3i32]), BufferType::I32, vec![]));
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
            let row_count = if dynamic_input { 3 } else { 5 };
            let reference = CoreArray::from_logical_bytes(
                ArrayType::new_static(DataType::F6E2M3FN, [row_count]),
                &input_bytes[..row_count],
            )?;
            let reference_indices =
                CoreArray::from_elements(ArrayType::new_static(DataType::I64, [3, 1]), &index_values[..3])?;
            let expected = reference
                .gather(&reference_indices, operation.dimensions(), operation.slice_sizes(), operation.options())?
                .logical_bytes();
            assert_eq!(outputs[0].copy_to_host(None)?.r#await()?[..3], expected, "{mode}");
            assert_eq!(values_from_bytes::<i64>(&outputs[1].copy_to_host(None)?.r#await()?), vec![3i64], "{mode}");
        }
        Ok(())
    }

    #[test]
    fn test_gather_operation_lower_clip_batching_windows() -> Result<(), Error> {
        // The paired batching axis has a zero window, which lowering replaces with a window of one because the input
        // has at least one row. Clipping against the logical extents of a dynamic input gathers a second time, and
        // that gather must use the same windows.
        let rows = Dimension::Dynamic(DimensionVariable::new("rows", DimensionBounds::new(1, Some(5))?));
        let input_type = ArrayType::new(DataType::I64, Shape::new(vec![rows.clone(), Dimension::Static(4)]));
        let indices_type = ArrayType::new(DataType::I64, Shape::new(vec![rows.clone(), Dimension::Static(1)]));
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type.clone());
        let indices = builder.add_input(indices_type.clone());
        let output = builder.add_instruction(
            GatherOperation::new(
                GatherDimensionNumbers::new(vec![], vec![1], vec![1]).with_batching_dimensions(vec![(0, 0)]),
                vec![0, 1],
            )
            .with_mode(GatherMode::Clip),
            Vec::new(),
            vec![input, indices],
            None,
        )?[0];
        let program = unproject_plain_program(builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 2],
            vec![Placeholder],
        )?);
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4x4xi64>, %arg1: tensor<4x1xi64>, %arg2: tensor<i32>, %arg3: tensor<i32>) -> (tensor<?xi64, #stablehlo.bounds<4>>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg2, dim = 0 : (tensor<4x4xi64>, tensor<i32>) -> tensor<?x4xi64, #stablehlo.bounds<4, ?>>
                    %1 = stablehlo.set_dimension_size %arg1, %arg3, dim = 0 : (tensor<4x1xi64>, tensor<i32>) -> tensor<?x1xi64, #stablehlo.bounds<4, ?>>
                    %2 = stablehlo.convert %1 : tensor<?x1xi64, #stablehlo.bounds<4, ?>>
                    %3 = "stablehlo.gather"(%0, %2) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<?x4xi64, #stablehlo.bounds<4, ?>>, tensor<?x1xi64, #stablehlo.bounds<4, ?>>) -> tensor<?xi64, #stablehlo.bounds<4>>
                    %4 = stablehlo.get_dimension_size %2, dim = 0 : (tensor<?x1xi64, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %c = stablehlo.constant dense<4> : tensor<i32>
                    %5 = stablehlo.set_dimension_size %2, %c, dim = 0 : (tensor<?x1xi64, #stablehlo.bounds<4, ?>>, tensor<i32>) -> tensor<4x1xi64>
                    %6 = stablehlo.iota dim = 0 : tensor<4x1xi32>
                    %7 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<i32>) -> tensor<4x1xi32>
                    %8 = stablehlo.compare LT, %6, %7, SIGNED : (tensor<4x1xi32>, tensor<4x1xi32>) -> tensor<4x1xi1>
                    %c_0 = stablehlo.constant dense<0> : tensor<i64>
                    %9 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<i64>) -> tensor<4x1xi64>
                    %10 = stablehlo.select %8, %5, %9 : tensor<4x1xi1>, tensor<4x1xi64>
                    %c_1 = stablehlo.constant dense<4> : tensor<i64>
                    %c_2 = stablehlo.constant dense<1> : tensor<i64>
                    %11 = stablehlo.subtract %c_1, %c_2 : tensor<i64>
                    %12 = stablehlo.reshape %11 : (tensor<i64>) -> tensor<1xi64>
                    %13 = stablehlo.convert %12 : tensor<1xi64>
                    %14 = stablehlo.broadcast_in_dim %13, dims = [1] : (tensor<1xi64>) -> tensor<4x1xi64>
                    %c_3 = stablehlo.constant dense<0> : tensor<i64>
                    %15 = stablehlo.broadcast_in_dim %c_3, dims = [] : (tensor<i64>) -> tensor<4x1xi64>
                    %16 = stablehlo.maximum %10, %15 : tensor<4x1xi64>
                    %17 = stablehlo.minimum %16, %14 : tensor<4x1xi64>
                    %18 = "stablehlo.gather"(%0, %17) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<?x4xi64, #stablehlo.bounds<4, ?>>, tensor<4x1xi64>) -> tensor<4xi64>
                    %19 = stablehlo.get_dimension_size %18, dim = 0 : (tensor<4xi64>) -> tensor<i32>
                    %c_4 = stablehlo.constant dense<4> : tensor<i32>
                    %20 = stablehlo.set_dimension_size %18, %c_4, dim = 0 : (tensor<4xi64>, tensor<i32>) -> tensor<4xi64>
                    %21 = stablehlo.iota dim = 0 : tensor<4xi32>
                    %22 = stablehlo.broadcast_in_dim %19, dims = [] : (tensor<i32>) -> tensor<4xi32>
                    %23 = stablehlo.compare LT, %21, %22, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
                    %c_5 = stablehlo.constant dense<0> : tensor<i64>
                    %24 = stablehlo.broadcast_in_dim %c_5, dims = [] : (tensor<i64>) -> tensor<4xi64>
                    %25 = stablehlo.select %23, %20, %24 : tensor<4xi1>, tensor<4xi64>
                    %26 = stablehlo.get_dimension_size %3, dim = 0 : (tensor<?xi64, #stablehlo.bounds<4>>) -> tensor<i32>
                    %27 = stablehlo.set_dimension_size %25, %26, dim = 0 : (tensor<4xi64>, tensor<i32>) -> tensor<?xi64, #stablehlo.bounds<4>>
                    %28 = stablehlo.get_dimension_size %27, dim = 0 : (tensor<?xi64, #stablehlo.bounds<4>>) -> tensor<i32>
                    %29 = stablehlo.convert %28 : (tensor<i32>) -> tensor<i64>
                    return %27, %29 : tensor<?xi64, #stablehlo.bounds<4>>, tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_gather_operation_lower_fill_differentiation() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let input = replicated_array(&session, &mesh, DataType::F32, &[3], &values_to_bytes(&[10f32, 20.0, 30.0]));
        let indices = replicated_array(&session, &mesh, DataType::I32, &[4, 1], &values_to_bytes(&[-1i32, 1, 1, 3]));
        let options =
            GatherOptions::default().with_mode(GatherMode::Fill { value: Some(Box::new(CoreArray::scalar(7f32)?)) });

        // Out-of-bounds fill contributes to the primal, but never to an input cotangent. Repeated valid indices
        // accumulate their cotangents through the inverse scatter on the execution device. The differentiated closure
        // cannot return errors, so it unwraps them.
        let (value, gradient) =
            differentiate_at(input).with_captures(indices).value_and_gradient(|input, indices| {
                input
                    .gather(&indices, &GatherDimensionNumbers::new(vec![], vec![0], vec![0]), &[1], &options)
                    .unwrap()
                    .reduce(&[0], ReductionKind::Sum)
                    .unwrap()
            })?;
        assert_eq!(value.copy_to_host()?.elements::<f32>()?, vec![54.0]);
        assert_eq!(gradient.copy_to_host()?.elements::<f32>()?, vec![0.0, 2.0, 0.0]);
        Ok(())
    }

    #[test]
    fn test_gather_operation_lower_diagonal_matches_reference_backend() -> Result<(), Error> {
        // A diagonal is a slice of its two axes followed by one gather over iota indices, which lowers and executes
        // like the reference backend, including for offsets, axes with different extents, and empty diagonals.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let values = (0..18).map(|value| value as f32).collect::<Vec<_>>();
        let reference = CoreArray::from_elements(ArrayType::new_static(DataType::F32, [3, 2, 3]), values.as_slice())?;
        let input = replicated_array(&session, &mesh, DataType::F32, &[3, 2, 3], &values_to_bytes(&values));
        for (offset, axis1, axis2) in [(0, 0, 2), (0, 2, 0), (1, 0, 2), (-1, 0, 2), (1, 1, 2), (-2, 2, 1), (3, 0, 2)] {
            let diagonal = input.diagonal(offset, axis1, axis2)?;
            let reference_diagonal = reference.diagonal(offset, axis1, axis2)?;
            assert_eq!(
                diagonal.r#type().shape(),
                reference_diagonal.r#type().shape(),
                "diagonal({offset}, {axis1}, {axis2})",
            );
            assert_eq!(
                diagonal.copy_to_host_bytes()?,
                reference_diagonal.logical_bytes(),
                "diagonal({offset}, {axis1}, {axis2})",
            );
        }
        assert_eq!(input.diagonal(1, 0, 2)?.copy_to_host()?.elements::<f32>()?, vec![1.0, 4.0, 8.0, 11.0]);
        Ok(())
    }

    #[test]
    fn test_gather_operation_lower_output_sharding() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])])?;
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(ArrayType::new_static(DataType::F32, [4]));
        let indices = builder.add_input(ArrayType::new_static(DataType::I32, [2, 1]));
        let output = builder.add_instruction(
            GatherOperation::new(GatherDimensionNumbers::new(vec![], vec![0], vec![0]), vec![1])
                .with_output_sharding(sharding),
            Vec::new(),
            vec![input, indices],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![output],
            vec![Placeholder; 2],
            vec![Placeholder],
        )?;
        let module = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning().without_boundary_shardings())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<2x1xi32>) -> tensor<2xf32> {
                    %0 = stablehlo.convert %arg1 : (tensor<2x1xi32>) -> tensor<2x1xi64>
                    %1 = "stablehlo.gather"(%arg0, %0) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<4xf32>, tensor<2x1xi64>) -> tensor<2xf32>
                    %2 = sdy.sharding_constraint %1 <@mesh, [{"x"}]> : tensor<2xf32>
                    return %2 : tensor<2xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_gather_operation_lower_jointly_mapped_over_possibly_empty_extent() -> Result<(), Error> {
        // Jointly mapping the input and the indices of a gather over a dynamic extent whose lower bound is zero
        // stages one gather with paired batching axes and a zero batching window. This runs the transformed program
        // on the test execution client at empty and nonempty mapped extents, through both the primal and its
        // pullback.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(0, Some(6))?));
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![extent.clone(), Dimension::Static(4)]));
        let indices_type = ArrayType::new(DataType::I32, Shape::new(vec![extent, Dimension::Static(1)]));
        let operation = GatherOperation::new(GatherDimensionNumbers::new(vec![], vec![0], vec![0]), vec![1])
            .with_mode(GatherMode::Clip);

        // The public `batch` entry runs under the static extent policy, which rejects a dynamic mapped axis before any
        // operation rule runs, so the joint rule is driven through the dynamic extent policy directly, with the mapped
        // extent read from the staged input.
        // The staged closure cannot return errors, so it unwraps them.
        let staged = crate::stage::<_, Vec<ArrayType>, Vec<ArrayType>>(
            |inputs| {
                let extent = inputs[0].dimension_size(0).unwrap();
                let context = BatchingContext::<_, ArrayBatchingPolicy<DynamicArrayExtentBatchingPolicy>>::with_policy(
                    ProjectedContext::new(extent.context().clone()),
                    extent,
                );
                let batches = [
                    ArrayBatch::new(inputs[0].clone(), BatchAxis::new(0)).unwrap(),
                    ArrayBatch::new(inputs[1].clone(), BatchAxis::new(0)).unwrap(),
                ];
                let mut outputs = operation.batch(&context, &EmptyRegionDriver, &batches).unwrap();
                assert_eq!(outputs.len(), 1);
                assert_eq!(outputs[0].batch_axis(), BatchAxis::new(0));
                vec![outputs.remove(0).into_value()]
            },
            vec![input_type, indices_type],
            Options::new(mesh.clone()),
        )?
        .into_inner();
        let program = staged.source_program().program().clone();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[n, 4], %1:i32[n, 1] .
                let %2:f64[n] = gather [
                    dimensions=(offset=[], collapsed_slice=[1], start_index_map=[1], batching=[(0, 0)]),
                    slice_sizes=[0, 1],
                    mode=clip,
                ] %0 %1
                in (%2)
            "}
            .trim_end(),
        );

        let linearization = program.linearize_with_respect_to(&[0])?;
        let pullback = linearization.pullback()?.into_program();
        let all_indices = [1i32, 3, 0, 2, 3];
        for size in [0usize, 4, 5] {
            let values = (0..size * 4).map(|value| value as f64).collect::<Vec<_>>();
            let indices = &all_indices[..size];
            let expected =
                indices.iter().enumerate().map(|(row, &index)| values[row * 4 + index as usize]).collect::<Vec<_>>();
            let mut gradient = vec![0f64; size * 4];
            for (row, &index) in indices.iter().enumerate() {
                gradient[row * 4 + index as usize] = 1.;
            }
            let input_type = ArrayType::new_static(DataType::F64, [size, 4]);
            let output_type = ArrayType::new_static(DataType::F64, [size]);
            let input_types =
                vec![input_type.clone(), ArrayType::new_static(DataType::I32, [size, 1]), output_type.clone()];
            let specialized =
                program.clone().specialize(&input_types[..2].iter().cloned().map(Type::from).collect::<Vec<_>>())?;
            assert_eq!(specialized.output_types(), vec![Type::from(output_type.clone())], "n={size}");
            // The compiled closure cannot return errors, so it unwraps them.
            let compiled = crate::compile::<_, Vec<ArrayType>, Vec<ArrayType>>(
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
                Options::new(mesh.clone()),
            )
            .unwrap_or_else(|error| panic!("n={size} compilation: {error}"));
            let bytes = [values_to_bytes(&values), values_to_bytes(indices), values_to_bytes(&vec![1f64; size])];
            let inputs = input_types
                .into_iter()
                .zip(bytes)
                .map(|(r#type, bytes)| Array::from_host_buffer(&session, r#type, mesh.clone(), None, bytes))
                .collect::<Result<Vec<_>, _>>()?;
            let outputs = compiled.executable().execute(&session, inputs)?;
            assert_eq!(outputs.len(), 2);
            for output in &outputs {
                assert_eq!(output.data_type(), DataType::F64);
                assert_eq!(output.mesh(), &mesh);
            }
            assert_eq!(outputs[0].shape().as_slice(), &[size]);
            assert_eq!(read_first_shard::<f64>(client, &outputs[0]), expected, "n={size}");
            assert_eq!(outputs[1].shape().as_slice(), &[size, 4]);
            assert_eq!(read_first_shard::<f64>(client, &outputs[1]), gradient, "pullback, n={size}");
        }

        Ok(())
    }

    #[test]
    fn test_gather_operation_lower_symbolic_extent_pullback() -> Result<(), Error> {
        // Gathering whole rows of an input with a symbolic extent at static queries stages one clipped gather. The
        // retained graph and its pullback are built once and replayed at two concrete extents, and repeated queries
        // accumulate their cotangents.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(4, Some(6))?));

        // The staged closure cannot return errors, so it unwraps them.
        let staged = crate::stage::<_, Vec<ArrayType>, Vec<ArrayType>>(
            |inputs| {
                let indices = inputs[1].reshape(Shape::new(vec![Dimension::Static(3)])).unwrap();
                vec![inputs[0].gather_axis(&indices, 0, GatherMode::Clip).unwrap()]
            },
            vec![
                ArrayType::new(DataType::F64, Shape::new(vec![extent, Dimension::Static(4)])),
                ArrayType::new_static(DataType::I32, [3, 1]),
                ArrayType::scalar(DataType::I32),
                ArrayType::scalar(DataType::I32),
                ArrayType::new_static(DataType::F64, [3, 4]),
            ],
            Options::new(mesh),
        )?
        .into_inner();
        let program = staged.source_program().program().clone();
        let linearization = program.linearize_with_respect_to(&[0])?;
        let pullback = linearization.pullback()?.into_program();
        for size in [4usize, 5] {
            let values = (0..size * 4).map(|value| value as f64).collect::<Vec<_>>();
            let mut gradient = vec![0f64; size * 4];
            gradient[4..8].fill(2.);
            gradient[12..16].fill(1.);
            assert_eq!(
                execute_primal_and_pullback(&program, &linearization, &pullback, size, &[1, 1, 3], [3, 4], &[3, 4])?,
                ([&values[4..8], &values[4..8], &values[12..16]].concat(), gradient),
                "n={size}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_gather_operation_lower_dynamic_query_pullback() -> Result<(), Error> {
        // A symbolic query count reaches the gather through `dynamic_gather_axis`, which pairs each broadcast query
        // with the untouched axis as a batching axis. Replaying the graph with fewer queries drops the last query from
        // both the primal and its pullback.
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(4, Some(6))?));
        let queries = Dimension::Dynamic(DimensionVariable::new("queries", DimensionBounds::new(2, Some(4))?));
        let input_types = vec![
            Type::from(ArrayType::new(DataType::F64, Shape::new(vec![extent, Dimension::Static(4)]))),
            Type::from(ArrayType::new(DataType::I32, Shape::new(vec![queries.clone(), Dimension::Static(1)]))),
            Type::from(ArrayType::scalar(DataType::I32)),
            Type::from(ArrayType::scalar(DataType::I32)),
            Type::from(ArrayType::new(DataType::F64, Shape::new(vec![queries, Dimension::Static(4)]))),
        ];
        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |inputs| {
                let query_size = inputs[1].dimension_size(0)?;
                let indices = inputs[1].dynamic_reshape(&[query_size])?;
                Ok(vec![inputs[0].dynamic_gather_axis(&indices, 0, GatherMode::Clip)?])
            },
            input_types,
        )?;
        let linearization = program.linearize_with_respect_to(&[0])?;
        let pullback = linearization.pullback()?.into_program();
        for size in [4usize, 5] {
            let query_count = size - 2;
            let values = (0..size * 4).map(|value| value as f64).collect::<Vec<_>>();
            let mut expected = [&values[4..8], &values[4..8]].concat();
            let mut gradient = vec![0f64; size * 4];
            gradient[4..8].fill(2.);
            if query_count == 3 {
                expected.extend_from_slice(&values[12..16]);
                gradient[12..16].fill(1.);
            }
            assert_eq!(
                execute_primal_and_pullback(
                    &program,
                    &linearization,
                    &pullback,
                    size,
                    &[1, 1, 3][..query_count],
                    [query_count, 4],
                    &[query_count, 4],
                )?,
                (expected, gradient),
                "n={size}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_gather_operation_lower_column_queries_over_possibly_empty_extent() -> Result<(), Error> {
        // Taking columns, slicing an axis, and indexing an axis of an input whose row extent may be empty each stage a
        // gather along the columns that is batched over the rows with a zero window. Each graph replays at empty and
        // nonempty extents through both the primal and its pullback.
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(0, Some(6))?));
        let input_types = vec![
            Type::from(ArrayType::new(DataType::F64, Shape::new(vec![extent, Dimension::Static(4)]))),
            Type::from(ArrayType::new_static(DataType::I32, [3, 1])),
            Type::from(ArrayType::scalar(DataType::I32)),
            Type::from(ArrayType::scalar(DataType::I32)),
            Type::from(ArrayType::new_static(DataType::F64, [3, 4])),
        ];

        // Repeated column queries accumulate their cotangents.
        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |inputs| {
                let query_size = inputs[1].dimension_size(0)?;
                let indices = inputs[1].dynamic_reshape(&[query_size])?;
                Ok(vec![inputs[0].dynamic_gather_axis(&indices, 1, GatherMode::Clip)?])
            },
            input_types.clone(),
        )?;
        let linearization = program.linearize_with_respect_to(&[0])?;
        let pullback = linearization.pullback()?.into_program();
        for size in [0usize, 4, 5] {
            let values = (0..size * 4).map(|value| value as f64).collect::<Vec<_>>();
            assert_eq!(
                execute_primal_and_pullback(&program, &linearization, &pullback, size, &[1, 1, 3], [3, 4], &[size, 3])?,
                (
                    values.as_chunks::<4>().0.iter().flat_map(|row| [row[1], row[1], row[3]]).collect(),
                    (0..size).flat_map(|_| [0., 2., 0., 1.]).collect(),
                ),
                "take, n={size}",
            );
        }

        // Slicing columns one and two gathers them at iota queries.
        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |inputs| Ok(vec![inputs[0].dynamic_slice_axis(1, 1, 3, 1)?]),
            input_types.clone(),
        )?;
        let linearization = program.linearize_with_respect_to(&[0])?;
        let pullback = linearization.pullback()?.into_program();
        for size in [0usize, 4, 5] {
            let values = (0..size * 4).map(|value| value as f64).collect::<Vec<_>>();
            assert_eq!(
                execute_primal_and_pullback(&program, &linearization, &pullback, size, &[1, 1, 3], [3, 4], &[size, 2])?,
                (
                    values.as_chunks::<4>().0.iter().flat_map(|row| [row[1], row[2]]).collect(),
                    (0..size).flat_map(|_| [0., 1., 1., 0.]).collect(),
                ),
                "slice, n={size}",
            );
        }

        // Indexing column one also removes the column axis with a dynamic reshape of the gathered column.
        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |inputs| Ok(vec![inputs[0].dynamic_index_axis(1, 1, false)?]),
            input_types,
        )?;
        let linearization = program.linearize_with_respect_to(&[0])?;
        let pullback = linearization.pullback()?.into_program();
        for size in [0usize, 4, 5] {
            let values = (0..size * 4).map(|value| value as f64).collect::<Vec<_>>();
            assert_eq!(
                execute_primal_and_pullback(&program, &linearization, &pullback, size, &[1, 1, 3], [3, 4], &[size])?,
                (
                    values.as_chunks::<4>().0.iter().map(|row| row[1]).collect(),
                    (0..size).flat_map(|_| [0., 1., 0., 0.]).collect(),
                ),
                "index, n={size}",
            );
        }
        Ok(())
    }
}
