use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, ConcatenateOperation, DataType, Dimension, DimensionAddOperation, DimensionSizeOperation, DimensionType,
    EffectClass, Operation, ProgramError, Shape,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, LocationRef, Operation as MlirOperation, Type as MlirType,
    Value as MlirValue, ValueRef,
};

use crate::operations::assertions::{
    ASSERT_ACTOR_ATTRIBUTE, ASSERT_CONCATENATE_KIND, ASSERT_DETAIL_ATTRIBUTE, ASSERT_KIND_ATTRIBUTE,
    lower_assertion_custom_call, lower_deliberately_false_assertion_predicate,
};
use crate::{
    ArrayTypeExtension, ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, PhysicalStoragePadding,
    ProgramLoweringOperation, Type, ValueRefExtension, dimension_extent_to_i32, dimension_extent_to_i64,
    lower_index_constant,
};

impl LowerableOperation for ConcatenateOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        Ok(vec![lower_concatenate(input_values, self.axis(), &mut context.block(), context.location())?])
    }
}

impl LowerableOperation for ConcatenateOperation<Type> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let mlir_context = context.mlir_context();
        let location = context.location();
        let block = &mut context.block();
        let effect_tokens = context.effect_tokens_mut();

        check_count!("input", input_types, input_values.len(), ProgramError);
        check_count!("output", output_types, 1, ProgramError);

        let (Some((output_extent, array_inputs)), Some((output_extent_type, array_input_types))) =
            (input_values.split_last(), input_types.split_last())
        else {
            return Err(ProgramError::InvalidInputCount { expected: 2, actual: 0 }.into());
        };
        if array_inputs.is_empty() {
            return Err(ProgramError::InvalidInputCount { expected: 2, actual: input_values.len() }.into());
        }

        <&DimensionType>::try_from(output_extent_type)?;
        let output_type = <&ArrayType>::try_from(&output_types[0])?;

        if self.effects().classes().contains(EffectClass::OrderedAssertion) {
            // The callback receives every concrete logical input extent and computes their checked sum on the
            // host. This avoids both overflow in a speculative StableHLO sum and false rejection from conservative
            // declared maxima. A type-derived proof omits this entire assertion path for static signatures.
            let mut input_extents = Vec::with_capacity(array_inputs.len());
            for (input, r#type) in array_inputs.iter().zip(array_input_types) {
                let r#type = <&ArrayType>::try_from(r#type)?;
                let extent = match r#type.shape().dimensions()[self.axis()] {
                    Dimension::Static(extent) => lower_index_constant(extent, block, location)?,
                    Dimension::Dynamic(_) => input.widen_dimension_to_i64(self.axis(), block, location)?,
                };
                input_extents.push(extent);
            }

            // The explicit output extent must equal the sum of the input extents.
            let actual = *output_extent;
            let predicate = lower_deliberately_false_assertion_predicate(actual, block, location)?;
            let axis = self.axis().to_string();
            let backend_configuration = mlir_context.dictionary_attribute(&[
                mlir_context.named_attribute(
                    mlir_context.identifier(ASSERT_ACTOR_ATTRIBUTE),
                    mlir_context.string_attribute("concatenate"),
                ),
                mlir_context.named_attribute(
                    mlir_context.identifier(ASSERT_KIND_ATTRIBUTE),
                    mlir_context.string_attribute(ASSERT_CONCATENATE_KIND),
                ),
                mlir_context.named_attribute(
                    mlir_context.identifier(ASSERT_DETAIL_ATTRIBUTE),
                    mlir_context.string_attribute(axis.as_str()),
                ),
            ]);
            let observed = std::iter::once(actual).chain(input_extents.iter().copied()).collect::<Vec<_>>();
            lower_assertion_custom_call(
                predicate,
                observed.as_slice(),
                backend_configuration,
                effect_tokens,
                block,
                mlir_context,
                location,
            )?;
        }

        // The explicit extent may refine the sum's bound or even prove a static output. Native concatenate infers its
        // own bound from its inputs, so reconcile that physical type with the declared output.
        let mut result = lower_concatenate(array_inputs, self.axis(), block, location)?;
        let expected_type = output_type.lower(mlir_context, location)?;
        if result.r#type()? != expected_type.as_ref() {
            let inputs = array_input_types.iter().map(<&ArrayType>::try_from).collect::<Result<Vec<_>, _>>()?;
            let mut inferred_extent = DimensionSizeOperation::new(inputs[0], self.axis())
                .map_err(ProgramError::from)?
                .output_type()
                .clone();
            for input in &inputs[1..] {
                let extent = DimensionSizeOperation::new(input, self.axis()).map_err(ProgramError::from)?;
                let sum =
                    DimensionAddOperation::new(&inferred_extent, extent.output_type()).map_err(ProgramError::from)?;
                inferred_extent = DimensionType::new(sum.output_name(), sum.output_bounds());
            }
            let mut inferred_dimensions = output_type.shape().dimensions().to_vec();

            // Native concatenation keeps the axis dynamic even when its bounds prove a singleton extent.
            inferred_dimensions[self.axis()] = Dimension::Dynamic(inferred_extent.to_variable());

            let inferred_type = output_type.clone().with_shape(Shape::new(inferred_dimensions));
            let physical_input_type = inferred_type.physical_bound_type()?;
            let physical_output_type = output_type.physical_bound_type()?;

            // Physical bound types are static, so both allocation extents are known.
            let input_bound = physical_input_type.dimension(self.axis()).value().unwrap();
            let output_bound = physical_output_type.dimension(self.axis()).value().unwrap();
            dimension_extent_to_i32(output_bound)?;
            let logical_result = result;

            // Concatenate has already packed logical input extents contiguously. Expose its bounded storage, resize
            // only its trailing padding, then restore the logical dimensions. Reshape cannot change an allocation bound
            // in XLA, even when its runtime element count stays unchanged.
            let padding = lower_storage_padding(output_type.data_type(), block, mlir_context, location)?;
            result = inferred_type.lower_padded_physical_storage(
                result,
                PhysicalStoragePadding::Scalar(padding),
                block,
                mlir_context,
                location,
            )?;

            let mut high_padding = vec![0; output_type.rank()];
            high_padding[self.axis()] = dimension_extent_to_i64(output_bound)? - dimension_extent_to_i64(input_bound)?;
            if high_padding[self.axis()] != 0 {
                let resized = block.append_operation(stable_hlo::pad(
                    result,
                    padding,
                    &vec![0; output_type.rank()],
                    &high_padding,
                    &vec![0; output_type.rank()],
                    location,
                )?)?;
                result = resized.result(0)?.as_ref();
            }

            result = output_type.restore_dynamic_dimensions(
                result,
                &(0..output_type.rank()).map(|axis| (logical_result, axis)).collect::<Vec<_>>(),
                block,
                mlir_context,
                location,
            )?;
        }

        Ok(vec![result])
    }
}

/// Joins inputs using a bounded fan-in tree so very wide concatenations do not create pathological compiler work.
fn lower_concatenate<'b, 'c: 'b, 't: 'c>(
    inputs: &[ValueRef<'b, 'c, 't>],
    axis: usize,
    block: &mut BlockRef<'b, 'c, 't>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    if inputs.is_empty() {
        return Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }.into());
    }

    let mut values = inputs.to_vec();
    while values.len() > 1 {
        values = values
            .chunks(16)
            .map(|chunk| {
                if chunk.len() == 1 {
                    return Ok(chunk[0]);
                }
                let joined = block.append_operation(stable_hlo::concatenate(chunk, axis, location)?)?;
                Ok(joined.result(0)?.as_ref())
            })
            .collect::<Result<Vec<_>, Error>>()?;
    }

    Ok(values[0])
}

/// Emits the scalar that fills allocation positions outside the logical extent of a refined concatenation. Any value
/// is correct there, so this picks one that every data type can represent and that XLA can compile. The float format
/// that only has exponent bits has no zero, so it uses one. XLA aborts on any `FP6` constant, including one that it
/// creates by folding a conversion, so `FP6` converts an `f32` zero behind an optimization barrier.
fn lower_storage_padding<'b, 'c: 'b, 't: 'c>(
    data_type: DataType,
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<ValueRef<'b, 'c, 't>, Error> {
    match data_type {
        DataType::F6E2M3FN | DataType::F6E3M2FN => {
            let zero = ArrayType::scalar(DataType::F32).lower_i64_splat(0, block, location)?;
            let barrier = block.append_operation(stable_hlo::optimization_barrier(&[zero], location)?)?;
            let padding = block.append_operation(stable_hlo::convert(
                barrier.result(0)?.as_ref(),
                ArrayType::scalar(data_type).lower(mlir_context, location)?,
                location,
            )?)?;
            Ok(padding.result(0)?.as_ref())
        }
        DataType::F8E8M0FNU => ArrayType::scalar(data_type).lower_i64_splat(1, block, location),
        _ => ArrayType::scalar(data_type).lower_i64_splat(0, block, location),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, Concatenate, ConstantOperation, Device, DeviceMesh, DimensionBounds, DimensionOperation,
        DimensionValue, DimensionVariable, EffectClasses, Error as CoreError, LogicalMesh, MeshAxis, MeshAxisType,
        Placeholder, ProgramBuilder as ArrayIrProgramBuilder, Sharding, ShardingDimension, Typed, TypedProgram,
        ValueProjection,
    };
    use ryft_mlir::Location;
    use ryft_pjrt::{BufferType, ExecutionDeviceInputs, ExecutionInput, Program as PjrtProgram};

    use crate::lowering::tests::{
        MixedValue, ProgramBuilder, dynamic_dimension, execute_mixed_program, test_matrix_type, test_vector_type,
        unproject_plain_program,
    };
    use crate::operations::assertions::ensure_assertion_handler_registered;
    use crate::sessions::tests::{domain_mesh, read_first_shard};
    use crate::tests::{
        cpu_client, execution_client, replicated_array, test_compilation_options, values_from_bytes, values_to_bytes,
    };
    use crate::{
        Array, ArrayConstant, ArrayShard, CompiledFunction, Constant, FromPjrt, Operation, Options,
        ProgramLoweringExtension, ProgramLoweringOptions, Session, ToPjrt, compile,
    };

    use super::*;

    #[test]
    fn test_concatenate_operation_lower() -> Result<(), Error> {
        let mut builder = ProgramBuilder::new();
        let first = builder.add_input(test_matrix_type(1, 2));
        let second = builder.add_input(test_matrix_type(3, 2));
        let joined = builder.add_instruction(
            ConcatenateOperation::<ArrayType>::new(0, 2)?,
            Vec::new(),
            vec![first, second],
            None,
        )?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![joined],
            vec![Placeholder; 2],
            vec![Placeholder],
        )?;
        assert_eq!(
            unproject_plain_program(program)
                .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<1x2xf32>, %arg1: tensor<3x2xf32>) -> tensor<4x2xf32> {
                    %0 = stablehlo.concatenate %arg0, %arg1, dim = 0 : (tensor<1x2xf32>, tensor<3x2xf32>) -> tensor<4x2xf32>
                    return %0 : tensor<4x2xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_concatenate_operation_lower_explicit_sharding() -> Result<(), Error> {
        let client = cpu_client(2);
        let devices = client.addressable_devices()?;
        let mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?,
            devices.iter().map(|device| Device::from_pjrt(device)).collect::<Result<Vec<_>, _>>()?,
        )?;
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])])?;
        let input_type = ArrayType::new_static(DataType::I64, vec![4]).with_sharding(sharding.clone())?;
        let session = Session::builder().client(client).build()?;
        let compiled: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
            // The traced closure of `compile` is infallible, so it unwraps.
            |(first, second)| first.concatenate_with([&second], 0).unwrap(),
            (input_type.clone(), input_type.clone()),
            &session,
            Options::new(mesh.clone()),
        )?;
        let first = Array::from_host_buffer(
            &session,
            input_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes(&[1i64, 2, 3, 4]),
        )?;
        let second = Array::from_host_buffer(&session, input_type, mesh, None, values_to_bytes(&[5i64, 6, 7, 8]))?;
        let output = compiled.executable().execute(&session, (first, second))?;
        assert_eq!(output.r#type().sharding(), Some(&sharding));

        // Shards follow the device order of the mesh.
        let shards = output.shards().iter().map(ArrayShard::copy_to_host_bytes).collect::<Result<Vec<_>, _>>()?;
        assert_eq!(
            shards.iter().map(|bytes| values_from_bytes::<i64>(bytes)).collect::<Vec<_>>(),
            vec![vec![1i64, 2, 3, 4], vec![5, 6, 7, 8]],
        );

        Ok(())
    }

    #[test]
    fn test_concatenate_operation_lower_matches_reference_backend() -> Result<(), Error> {
        // Concatenation only moves bits, so the compiled results must equal the reference backend byte for byte for
        // every data type, including one-bit integers on the shared `i1` carrier and sub-byte formats. Every element is
        // finite because XLA canonicalizes NaN payloads of some 8-bit float formats, as it does for JAX. `FP6` is left
        // out because the XLA CPU concatenation kernel rejects it along the major axis.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        for data_type in [
            DataType::Boolean,
            DataType::I1,
            DataType::I2,
            DataType::I4,
            DataType::I8,
            DataType::I16,
            DataType::I32,
            DataType::I64,
            DataType::U1,
            DataType::U2,
            DataType::U4,
            DataType::U8,
            DataType::U16,
            DataType::U32,
            DataType::U64,
            DataType::F4E2M1FN,
            DataType::F8E3M4,
            DataType::F8E4M3,
            DataType::F8E4M3FN,
            DataType::F8E4M3FNUZ,
            DataType::F8E4M3B11FNUZ,
            DataType::F8E5M2,
            DataType::F8E5M2FNUZ,
            DataType::F8E8M0FNU,
            DataType::BF16,
            DataType::F16,
            DataType::F32,
            DataType::F64,
            DataType::C64,
            DataType::C128,
        ] {
            let width = data_type.bit_width();
            let mask = match data_type {
                DataType::Boolean => 1,
                _ if width < 8 => (1u8 << width) - 1,
                _ => 0x3f,
            };

            let bytes = |seed: u8, count: usize| {
                (0..count * width.div_ceil(8))
                    .map(|index| seed.wrapping_add((index as u8).wrapping_mul(23)) & mask)
                    .collect::<Vec<_>>()
            };

            let (first_bytes, second_bytes) = (bytes(17, 3), bytes(6, 1));

            let first = replicated_array(&session, &mesh, data_type, &[3], &first_bytes);
            let second = replicated_array(&session, &mesh, data_type, &[1], &second_bytes);
            let empty = replicated_array(&session, &mesh, data_type, &[0], &[]);

            let reference_first = CoreArray::from_logical_bytes(ArrayType::new_static(data_type, [3]), &first_bytes)?;
            let reference_second = CoreArray::from_logical_bytes(ArrayType::new_static(data_type, [1]), &second_bytes)?;
            let reference_empty = CoreArray::from_logical_bytes(ArrayType::new_static(data_type, [0]), &[])?;

            assert_eq!(
                first.concatenate_with([&empty, &second, &first], 0)?.copy_to_host_bytes()?,
                CoreArray::concatenate([&reference_first, &reference_empty, &reference_second, &reference_first], 0)?
                    .logical_bytes(),
                "{data_type}",
            );
        }

        Ok(())
    }

    #[test]
    fn test_concatenate_operation_lower_proven_extent() -> Result<(), Error> {
        // Static input types prove the explicit output extent, so the operation is pure and lowers without an assertion
        // or any dimension size machinery.
        let first_type = test_matrix_type(1, 2);
        let second_type = test_matrix_type(3, 2);
        let output_extent = DimensionValue::constant(4)?;
        let operation = ConcatenateOperation::<Type>::new(
            0,
            &[first_type.clone().into(), second_type.clone().into(), output_extent.r#type().into_owned().into()],
        )?;
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let first = builder.add_input(first_type.into());
        let second = builder.add_input(second_type.into());
        let output_extent = builder.add_instruction(
            DimensionOperation::from(ConstantOperation::new(output_extent)),
            Vec::new(),
            Vec::new(),
            None,
        )?[0];
        let joined = builder.add_instruction(operation, Vec::new(), vec![first, second, output_extent], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![joined], vec![Placeholder; 2], vec![Placeholder])?;
        assert_eq!(program.effects().classes(), EffectClasses::NONE);
        assert_eq!(
            program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<1x2xf32>, %arg1: tensor<3x2xf32>) -> tensor<4x2xf32> {
                    %0 = stablehlo.concatenate %arg0, %arg1, dim = 0 : (tensor<1x2xf32>, tensor<3x2xf32>) -> tensor<4x2xf32>
                    return %0 : tensor<4x2xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_concatenate_operation_lower_runtime_extent() -> Result<(), Error> {
        // A dynamic explicit extent is checked against the concrete logical input extents on the ordered assertion
        // chain, and only the arrays reach the StableHLO concatenation.
        let first_type =
            ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("first", Some(5)), Dimension::Static(2)]));
        let second_type =
            ArrayType::new(DataType::F32, Shape::new(vec![dynamic_dimension("second", Some(5)), Dimension::Static(2)]));
        let first_size_operation = DimensionSizeOperation::new(&first_type, 0)?;
        let second_size_operation = DimensionSizeOperation::new(&second_type, 0)?;
        let add_operation =
            DimensionAddOperation::new(first_size_operation.output_type(), second_size_operation.output_type())?;
        let output_extent_type = DimensionType::new(add_operation.output_name(), add_operation.output_bounds());
        let concatenate_operation = ConcatenateOperation::<Type>::new(
            0,
            &[first_type.clone().into(), second_type.clone().into(), output_extent_type.into()],
        )?;
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let first = builder.add_input(first_type.into());
        let second = builder.add_input(second_type.into());
        let first_size = builder.add_instruction(first_size_operation, Vec::new(), vec![first], None)?[0];
        let second_size = builder.add_instruction(second_size_operation, Vec::new(), vec![second], None)?[0];
        let output_extent = builder.add_instruction(
            DimensionOperation::Add(add_operation),
            Vec::new(),
            vec![first_size, second_size],
            None,
        )?[0];
        let joined =
            builder.add_instruction(concatenate_operation, Vec::new(), vec![first, second, output_extent], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![joined], vec![Placeholder; 2], vec![Placeholder])?;
        assert_eq!(
            program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4x2xf32>, %arg1: tensor<4x2xf32>, %arg2: tensor<i32>, %arg3: tensor<i32>) -> (tensor<?x2xf32, #stablehlo.bounds<8, ?>>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg2, dim = 0 : (tensor<4x2xf32>, tensor<i32>) -> tensor<?x2xf32, #stablehlo.bounds<4, ?>>
                    %1 = stablehlo.set_dimension_size %arg1, %arg3, dim = 0 : (tensor<4x2xf32>, tensor<i32>) -> tensor<?x2xf32, #stablehlo.bounds<4, ?>>
                    %2 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?x2xf32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %3 = stablehlo.convert %2 : (tensor<i32>) -> tensor<i64>
                    %4 = stablehlo.get_dimension_size %1, dim = 0 : (tensor<?x2xf32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %5 = stablehlo.convert %4 : (tensor<i32>) -> tensor<i64>
                    %6 = stablehlo.add %3, %5 : tensor<i64>
                    %7 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?x2xf32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %8 = stablehlo.convert %7 : (tensor<i32>) -> tensor<i64>
                    %9 = stablehlo.get_dimension_size %1, dim = 0 : (tensor<?x2xf32, #stablehlo.bounds<4, ?>>) -> tensor<i32>
                    %10 = stablehlo.convert %9 : (tensor<i32>) -> tensor<i64>
                    %c = stablehlo.constant dense<0> : tensor<i64>
                    %11 = stablehlo.compare LT, %6, %c, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %12 = stablehlo.after_all  : !stablehlo.token
                    %13 = stablehlo.custom_call @ryft.assert(%11, %6, %8, %10, %12) {api_version = 4 : i32, backend_config = {actor = "concatenate", detail = "0", kind = "concatenate"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %14 = stablehlo.concatenate %0, %1, dim = 0 : (tensor<?x2xf32, #stablehlo.bounds<4, ?>>, tensor<?x2xf32, #stablehlo.bounds<4, ?>>) -> tensor<?x2xf32, #stablehlo.bounds<8, ?>>
                    %15 = stablehlo.get_dimension_size %14, dim = 0 : (tensor<?x2xf32, #stablehlo.bounds<8, ?>>) -> tensor<i32>
                    %16 = stablehlo.convert %15 : (tensor<i32>) -> tensor<i64>
                    return %14, %16 : tensor<?x2xf32, #stablehlo.bounds<8, ?>>, tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_concatenate_operation_lower_mixed_static_and_dynamic_inputs() -> Result<(), Error> {
        // The allocation padding of a bounded dynamic input never lands between live elements, whichever side
        // of a static input it is on, and an empty dynamic input contributes nothing.
        let client = execution_client();
        let static_type = ArrayType::new_static(DataType::F64, [2]);
        let dynamic_type = ArrayType::new(DataType::F64, Shape::new(vec![dynamic_dimension("rows", Some(5))]));
        for dynamic_first in [false, true] {
            let input_types = if dynamic_first { [&dynamic_type, &static_type] } else { [&static_type, &dynamic_type] };
            let first_size_operation = DimensionSizeOperation::new(input_types[0], 0)?;
            let second_size_operation = DimensionSizeOperation::new(input_types[1], 0)?;
            let add_operation =
                DimensionAddOperation::new(first_size_operation.output_type(), second_size_operation.output_type())?;
            let output_extent_type = DimensionType::new(add_operation.output_name(), add_operation.output_bounds());
            let operation = ConcatenateOperation::<Type>::new(
                0,
                &[input_types[0].clone().into(), input_types[1].clone().into(), output_extent_type.into()],
            )?;
            let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
            let first = builder.add_input(input_types[0].clone().into());
            let second = builder.add_input(input_types[1].clone().into());
            let first_size = builder.add_instruction(first_size_operation, Vec::new(), vec![first], None)?[0];
            let second_size = builder.add_instruction(second_size_operation, Vec::new(), vec![second], None)?[0];
            let output_extent = builder.add_instruction(
                DimensionOperation::Add(add_operation),
                Vec::new(),
                vec![first_size, second_size],
                None,
            )?[0];
            let joined = builder.add_instruction(operation, Vec::new(), vec![first, second, output_extent], None)?[0];
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![joined], vec![Placeholder; 2], vec![Placeholder])?;
            let static_values = vec![10f64, 11.0];
            let dynamic_storage = vec![1f64, 2.0, 3.0, 4.0];
            for dynamic_extent in [0i32, 3] {
                let live = &dynamic_storage[..dynamic_extent as usize];
                let (inputs, expected) = if dynamic_first {
                    (
                        [
                            MixedValue::Array(dynamic_storage.clone(), vec![4]),
                            MixedValue::Array(static_values.clone(), vec![2]),
                        ],
                        [live, &static_values].concat(),
                    )
                } else {
                    (
                        [
                            MixedValue::Array(static_values.clone(), vec![2]),
                            MixedValue::Array(dynamic_storage.clone(), vec![4]),
                        ],
                        [&static_values, live].concat(),
                    )
                };
                let length = expected.len();
                assert_eq!(
                    execute_mixed_program(client, &program, &inputs, &[dynamic_extent])?,
                    vec![MixedValue::Array(expected, vec![length as u64]), MixedValue::Dimension(length as i64)],
                    "dynamic_first={dynamic_first}, dynamic_extent={dynamic_extent}",
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_concatenate_operation_lower_symbolic_extent_pullback() -> Result<(), Error> {
        // Concatenating an input with a symbolic extent with itself takes the output extent from dimension arithmetic
        // on that input. The retained graph and its pullback are built once and replayed at two concrete extents, and
        // the pullback adds the cotangents of both halves.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?.with_device_mesh(mesh.clone());
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(4, Some(6))?));
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![extent, Dimension::Static(4)]));
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        builder.add_input(ArrayType::new_static(DataType::I32, [3, 1]).into());
        builder.add_input(ArrayType::scalar(DataType::I32).into());
        builder.add_input(ArrayType::scalar(DataType::I32).into());
        builder.add_input(ArrayType::new_static(DataType::F64, [3, 4]).into());
        let extent_operation = DimensionSizeOperation::new(&input_type, 0)?;
        let extent_type = extent_operation.output_type().clone();
        let extent = builder.add_instruction(extent_operation, Vec::new(), vec![input], None)?[0];
        let addition = DimensionAddOperation::new(&extent_type, &extent_type)?;
        let doubled =
            builder.add_instruction(DimensionOperation::Add(addition), Vec::new(), vec![extent, extent], None)?[0];
        let operation = ConcatenateOperation::<Type>::new(
            0,
            &[
                input_type.clone().into(),
                input_type.clone().into(),
                builder.atoms()[doubled.index()].r#type().into_owned(),
            ],
        )?;
        let output = builder.add_instruction(operation, Vec::new(), vec![input, input, doubled], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 5], vec![Placeholder])?;
        let linearization = program.linearize_with_respect_to(&[0])?;
        let pullback = linearization.pullback()?.into_program();
        for size in [4usize, 5] {
            let values = (0..size * 4).map(|value| value as f64).collect::<Vec<_>>();
            let output_type = ArrayType::new_static(DataType::F64, [2 * size, 4]);
            let input_types = vec![
                ArrayType::new_static(DataType::F64, [size, 4]),
                ArrayType::new_static(DataType::I32, [3, 1]),
                ArrayType::scalar(DataType::I32),
                ArrayType::scalar(DataType::I32),
                ArrayType::new_static(DataType::F64, [3, 4]),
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
                values_to_bytes(&values),
                values_to_bytes(&[1i32, 1, 3]),
                values_to_bytes(&[1i32]),
                values_to_bytes(&[0i32]),
                values_to_bytes(&[1f64; 12]),
                values_to_bytes(&vec![1f64; size * 8]),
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
            assert_eq!(outputs[0].shape().as_slice(), &[2 * size, 4], "n={size}");
            assert_eq!(read_first_shard::<f64>(client, &outputs[0]), [values.clone(), values].concat(), "n={size}");
            assert_eq!(outputs[1].shape().as_slice(), &[size, 4], "n={size}");
            assert_eq!(read_first_shard::<f64>(client, &outputs[1]), vec![2f64; size * 4], "pullback, n={size}");
        }
        Ok(())
    }

    #[test]
    fn test_concatenate_operation_lower_refined_output_extents() -> Result<(), Error> {
        let client = execution_client();
        ensure_assertion_handler_registered(client)?;

        // The actual sum is three, while the input allocation bounds sum to eight. Both tighter and wider declared
        // output bounds must preserve the logical concatenation, including a fully static output refinement.
        for data_type in [DataType::I64, DataType::C64] {
            let element = if data_type == DataType::I64 { "i64" } else { "complex<f32>" };
            for extent in [
                DimensionValue::constant(3)?,
                DimensionValue::new(DimensionType::new("result", DimensionBounds::new(0, Some(5))?), 3)?,
                DimensionValue::new(DimensionType::new("result", DimensionBounds::new(0, Some(11))?), 3)?,
            ] {
                let first_type = ArrayType::new(data_type, Shape::new(vec![dynamic_dimension("first", Some(5))]));
                let second_type = ArrayType::new(data_type, Shape::new(vec![dynamic_dimension("second", Some(5))]));
                let extent_type = extent.r#type().into_owned();
                let operation = ConcatenateOperation::<Type>::new(
                    0,
                    &[first_type.clone().into(), second_type.clone().into(), extent_type.into()],
                )?;
                let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
                let first = builder.add_input(first_type.clone().into());
                let second = builder.add_input(second_type.clone().into());
                let extent = builder.add_instruction(
                    DimensionOperation::from(ConstantOperation::new(extent)),
                    Vec::new(),
                    Vec::new(),
                    None,
                )?[0];
                let result = builder.add_instruction(operation, Vec::new(), vec![first, second, extent], None)?[0];
                let program = builder.build::<Vec<Constant>, Vec<Constant>>(
                    vec![result],
                    vec![Placeholder; 2],
                    vec![Placeholder],
                )?;
                let output_type = <&ArrayType>::try_from(&program.output_types()[0])?.clone();
                let module = program.to_rendered_mlir("concatenate_dynamic", &ProgramLoweringOptions::new())?;

                // Physical bound types are static, so the bound is known.
                let bound = output_type.physical_bound_type()?.dimension(0).value().unwrap();

                // Inputs carry static storage plus hidden `i32` extents, and dynamic outputs also return hidden `i64`
                // extents.
                let storage_type = format!("tensor<{bound}x{element}>");
                let body = if output_type.static_shape().is_some() {
                    format!(
                        indoc! {r#"
                        %result = func.call @concatenate_dynamic(%left, %right, %left_size, %right_size)
                            : (tensor<4x{element}>, tensor<4x{element}>, tensor<i32>, tensor<i32>) -> {storage_type}
                        return %result : {storage_type}
                    "#},
                        element = element,
                        storage_type = storage_type,
                    )
                } else {
                    let result_type = format!("tensor<?x{element}, #stablehlo.bounds<{bound}>>");
                    format!(
                        indoc! {r#"
                        %result, %extent = func.call @concatenate_dynamic(%left, %right, %left_size, %right_size)
                            : (tensor<4x{element}>, tensor<4x{element}>, tensor<i32>, tensor<i32>)
                                -> ({result_type}, tensor<i64>)
                        %bound = stablehlo.constant dense<{bound}> : tensor<i32>
                        %storage = stablehlo.set_dimension_size %result, %bound, dim = 0
                            : ({result_type}, tensor<i32>) -> {storage_type}
                        return %storage : {storage_type}
                    "#},
                        element = element,
                        result_type = result_type,
                        bound = bound,
                        storage_type = storage_type,
                    )
                };

                // Every rendered module ends with the closing brace of its `module` operation.
                let prefix = module
                    .strip_suffix("}\n")
                    .unwrap()
                    .replace("func.func @concatenate_dynamic", "func.func private @concatenate_dynamic");
                let module = format!(
                    indoc! {r#"
                    {prefix}
                    func.func @main(%left: tensor<4x{element}>, %right: tensor<4x{element}>,
                                    %left_size: tensor<i32>, %right_size: tensor<i32>) -> {storage_type} {{
                      {body}
                    }}
                    }}
                "#},
                    prefix = prefix,
                    element = element,
                    storage_type = storage_type,
                    body = body,
                );
                let executable = client.compile(
                    &PjrtProgram::Mlir { bytecode: module.into_bytes() },
                    &test_compilation_options(client, None),
                )?;
                let device = executable.addressable_devices()?.remove(0);

                // Decode complex fixture bytes as opaque words so assertions compare the exact bits of signed zeros
                // and imaginary parts.
                let left = if data_type == DataType::I64 {
                    vec![i64::MAX, 13, 14, 15]
                } else {
                    values_from_bytes::<i64>(&values_to_bytes(&[1f32, -2.0, -0.0, 0.0, 3.0, -4.0, 5.0, -6.0]))
                };

                let right = if data_type == DataType::I64 {
                    vec![i64::MIN, 9_007_199_254_740_993, 17, 18]
                } else {
                    values_from_bytes::<i64>(&values_to_bytes(&[-0f32, 0.0, 7.0, -8.0, 9.0, -10.0, 11.0, -12.0]))
                };

                for (left_size, right_size) in [(1i32, 2i32), (0, 3), (2, 2)] {
                    let inputs = vec![
                        ExecutionInput {
                            buffer: Arc::new(client.buffer(
                                values_to_bytes(&left).as_slice(),
                                data_type.to_pjrt(),
                                [4],
                                None,
                                device.clone(),
                                None,
                            )?),
                            donatable: false,
                        },
                        ExecutionInput {
                            buffer: Arc::new(client.buffer(
                                values_to_bytes(&right).as_slice(),
                                data_type.to_pjrt(),
                                [4],
                                None,
                                device.clone(),
                                None,
                            )?),
                            donatable: false,
                        },
                        ExecutionInput {
                            buffer: Arc::new(client.buffer(
                                values_to_bytes(&[left_size]).as_slice(),
                                BufferType::I32,
                                [],
                                None,
                                device.clone(),
                                None,
                            )?),
                            donatable: false,
                        },
                        ExecutionInput {
                            buffer: Arc::new(client.buffer(
                                values_to_bytes(&[right_size]).as_slice(),
                                BufferType::I32,
                                [],
                                None,
                                device.clone(),
                                None,
                            )?),
                            donatable: false,
                        },
                    ];
                    let execution = executable
                        .execute(
                            vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }],
                            Vec::new(),
                            0,
                            None,
                            Some(file!()),
                            None,
                            None,
                            &[],
                        )
                        .and_then(|execution| execution.block_until_ready());
                    if left_size + right_size != 3 {
                        let expected_error = "`concatenate` result extent must equal the sum of input axis 0 \
                                              extents; expected 4 but got 3";
                        assert_eq!(
                            execution.map(|_| ()).map_err(|error| error.to_string()),
                            Err(expected_error.to_string()),
                        );
                        continue;
                    }
                    let execution = execution?.remove(0);
                    let observed = execution.outputs[0].copy_to_host(None)?.r#await()?;
                    let expected = left[..left_size as usize]
                        .iter()
                        .chain(&right[..right_size as usize])
                        .copied()
                        .collect::<Vec<_>>();
                    assert_eq!(&values_from_bytes::<i64>(observed.as_slice())[..3], expected.as_slice());
                }
            }
        }

        Ok(())
    }

    #[test]
    fn test_concatenate_operation_lower_refined_fp6_output_extent() -> Result<(), Error> {
        // XLA aborts the whole process on any FP6 constant, so the storage padding of a refined FP6 concatenation must
        // come from a conversion that XLA cannot fold. The concatenated axis is the minor one because the XLA CPU
        // concatenation kernel rejects FP6 along the major axis.
        let client = execution_client();
        let data_type = DataType::F6E2M3FN;
        let extent = DimensionValue::new(DimensionType::new("result", DimensionBounds::new(0, Some(11))?), 3)?;
        let first_type =
            ArrayType::new(data_type, Shape::new(vec![Dimension::Static(2), dynamic_dimension("first", Some(5))]));
        let second_type =
            ArrayType::new(data_type, Shape::new(vec![Dimension::Static(2), dynamic_dimension("second", Some(5))]));
        let operation = ConcatenateOperation::<Type>::new(
            1,
            &[first_type.clone().into(), second_type.clone().into(), extent.r#type().into_owned().into()],
        )?;
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let first = builder.add_input(first_type.into());
        let second = builder.add_input(second_type.into());
        let extent = builder.add_instruction(
            DimensionOperation::from(ConstantOperation::new(extent)),
            Vec::new(),
            Vec::new(),
            None,
        )?[0];
        let result = builder.add_instruction(operation, Vec::new(), vec![first, second, extent], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![result], vec![Placeholder; 2], vec![Placeholder])?;
        let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2x4xf6E2M3FN>, %arg1: tensor<2x4xf6E2M3FN>, %arg2: tensor<i32>, %arg3: tensor<i32>) -> tensor<2x3xf6E2M3FN> {
                    %0 = stablehlo.set_dimension_size %arg0, %arg2, dim = 1 : (tensor<2x4xf6E2M3FN>, tensor<i32>) -> tensor<2x?xf6E2M3FN, #stablehlo.bounds<?, 4>>
                    %1 = stablehlo.set_dimension_size %arg1, %arg3, dim = 1 : (tensor<2x4xf6E2M3FN>, tensor<i32>) -> tensor<2x?xf6E2M3FN, #stablehlo.bounds<?, 4>>
                    %c = stablehlo.constant dense<3> : tensor<i64>
                    %2 = stablehlo.get_dimension_size %0, dim = 1 : (tensor<2x?xf6E2M3FN, #stablehlo.bounds<?, 4>>) -> tensor<i32>
                    %3 = stablehlo.convert %2 : (tensor<i32>) -> tensor<i64>
                    %4 = stablehlo.get_dimension_size %1, dim = 1 : (tensor<2x?xf6E2M3FN, #stablehlo.bounds<?, 4>>) -> tensor<i32>
                    %5 = stablehlo.convert %4 : (tensor<i32>) -> tensor<i64>
                    %c_0 = stablehlo.constant dense<0> : tensor<i64>
                    %6 = stablehlo.compare LT, %c, %c_0, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %7 = stablehlo.after_all  : !stablehlo.token
                    %8 = stablehlo.custom_call @ryft.assert(%6, %c, %3, %5, %7) {api_version = 4 : i32, backend_config = {actor = "concatenate", detail = "1", kind = "concatenate"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %9 = stablehlo.concatenate %0, %1, dim = 1 : (tensor<2x?xf6E2M3FN, #stablehlo.bounds<?, 4>>, tensor<2x?xf6E2M3FN, #stablehlo.bounds<?, 4>>) -> tensor<2x?xf6E2M3FN, #stablehlo.bounds<?, 8>>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %10 = stablehlo.optimization_barrier %cst : tensor<f32>
                    %11 = stablehlo.convert %10 : (tensor<f32>) -> tensor<f6E2M3FN>
                    %12 = stablehlo.get_dimension_size %9, dim = 1 : (tensor<2x?xf6E2M3FN, #stablehlo.bounds<?, 8>>) -> tensor<i32>
                    %c_1 = stablehlo.constant dense<8> : tensor<i32>
                    %13 = stablehlo.set_dimension_size %9, %c_1, dim = 1 : (tensor<2x?xf6E2M3FN, #stablehlo.bounds<?, 8>>, tensor<i32>) -> tensor<2x8xf6E2M3FN>
                    %14 = stablehlo.iota dim = 1 : tensor<2x8xi32>
                    %15 = stablehlo.broadcast_in_dim %12, dims = [] : (tensor<i32>) -> tensor<2x8xi32>
                    %16 = stablehlo.compare LT, %14, %15, SIGNED : (tensor<2x8xi32>, tensor<2x8xi32>) -> tensor<2x8xi1>
                    %17 = stablehlo.broadcast_in_dim %11, dims = [] : (tensor<f6E2M3FN>) -> tensor<2x8xf6E2M3FN>
                    %18 = stablehlo.select %16, %13, %17 : tensor<2x8xi1>, tensor<2x8xf6E2M3FN>
                    %19 = stablehlo.pad %18, %11, low = [0, 0], high = [0, -5], interior = [0, 0] : (tensor<2x8xf6E2M3FN>, tensor<f6E2M3FN>) -> tensor<2x3xf6E2M3FN>
                    return %19 : tensor<2x3xf6E2M3FN>
                  }
                }
            "#},
        );
        client
            .compile(&PjrtProgram::Mlir { bytecode: module.into_bytes() }, &test_compilation_options(client, None))?;
        Ok(())
    }

    #[test]
    fn test_lower_concatenate_tree() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location();
        let input_type = test_vector_type(1).lower(&context, location)?;
        let block = context.block(&[(input_type, location)]);
        assert!(matches!(
            lower_concatenate(&[], 0, &mut block.as_ref(), location.as_ref()),
            Err(Error::Core(error)) if matches!(
                error.as_ref(),
                CoreError::Program(ProgramError::InvalidInputCount { expected: 1, actual: 0 }),
            ),
        ));

        let mut builder = ProgramBuilder::new();
        let inputs = (0..33).map(|_| builder.add_input(test_vector_type(1))).collect::<Vec<_>>();
        let joined =
            builder.add_instruction(ConcatenateOperation::<ArrayType>::new(0, 1)?, Vec::new(), inputs, None)?[0];
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            vec![joined],
            vec![Placeholder; 33],
            vec![Placeholder],
        )?;
        let module = unproject_plain_program(program)
            .to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;

        // The 33 inputs are joined as two full chunks of 16 followed by one chunk of the two partial results
        // and the last input.
        let parameters = (0..33).map(|index| format!("%arg{index}: tensor<1xf32>")).collect::<Vec<_>>().join(", ");
        let first = (0..16).map(|index| format!("%arg{index}")).collect::<Vec<_>>().join(", ");
        let second = (16..32).map(|index| format!("%arg{index}")).collect::<Vec<_>>().join(", ");
        let sixteen = vec!["tensor<1xf32>"; 16].join(", ");
        assert_eq!(
            module,
            formatdoc! {"
                module {{
                  func.func @main({parameters}) -> tensor<33xf32> {{
                    %0 = stablehlo.concatenate {first}, dim = 0 : ({sixteen}) -> tensor<16xf32>
                    %1 = stablehlo.concatenate {second}, dim = 0 : ({sixteen}) -> tensor<16xf32>
                    %2 = stablehlo.concatenate %0, %1, %arg32, dim = 0 : (tensor<16xf32>, tensor<16xf32>, tensor<1xf32>) -> tensor<33xf32>
                    return %2 : tensor<33xf32>
                  }}
                }}
            "},
        );
        Ok(())
    }

    #[test]
    fn test_lower_storage_padding() -> Result<(), Error> {
        // Ordinary types pad with a zero constant and the exponent-only float format with one. `FP6` converts an `f32`
        // zero behind a barrier, because XLA aborts on every `FP6` constant, including one folded from a conversion.
        // The operations are rendered outside any function, so their detached inputs print as unknown SSA values.
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let block = context.block_with_no_arguments();
        let mut block_ref = block.as_ref();
        for data_type in [DataType::I32, DataType::F8E8M0FNU, DataType::F6E2M3FN] {
            lower_storage_padding(data_type, &mut block_ref, &context, location)?;
        }
        assert_eq!(
            block.operations()?.map(|operation| Ok(operation?.to_string())).collect::<Result<Vec<_>, Error>>()?,
            vec![
                "%c = stablehlo.constant dense<0> : tensor<i32>",
                "%cst = stablehlo.constant dense<1.000000e+00> : tensor<f8E8M0FNU>",
                "%cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>",
                "%0 = stablehlo.optimization_barrier <<UNKNOWN SSA VALUE>> : tensor<f32>",
                "%0 = stablehlo.convert <<UNKNOWN SSA VALUE>> : (tensor<f32>) -> tensor<f6E2M3FN>",
            ],
        );
        Ok(())
    }
}
