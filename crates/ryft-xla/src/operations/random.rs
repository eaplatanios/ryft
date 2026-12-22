use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, DROPOUT_OPERATION_NAME, DataType, Dimension, DropoutOperation, Memory, Operation, ProgramError,
    RNG_BIT_GENERATOR_OPERATION_NAME, RandomAlgorithm, RngBitGeneratorOperation,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{
    Block, BlockRef, Context as MlirContext, LocationRef, Operation as MlirOperation, Value as MlirValue, ValueRef,
};

use crate::operations::assertions::lower_output_extent_validation;
use crate::{
    ArrayTypeLoweringExtension, Error, LowerableOperation, LoweringContext, LoweringError, MemoryLoweringExtension,
    ProgramLoweringOperation, Type,
};

impl LowerableOperation for RngBitGeneratorOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        lower_bit_generator(
            self.algorithm(),
            self.output_type(),
            input_values,
            &mut context.block(),
            context.mlir_context(),
            context.location(),
        )
    }
}

impl LowerableOperation for RngBitGeneratorOperation<Type> {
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

        // Type inference refines the declared dynamic output axes whose extents are exact (e.g., those of eager
        // dimension values) to static axes, so only the refined bits type decides whether the generator can be lowered.
        // Their extent inputs can be omitted after validating symbolic inputs against the refined extents.
        let [_, bits_type] = output_types else {
            return Err(ProgramError::InvalidOutputCount { expected: 2, actual: output_types.len() }.into());
        };

        let bits_type = <&ArrayType>::try_from(bits_type)?;
        if bits_type.static_shape().is_none() {
            return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: self.name().to_string(),
                reason: format!(
                    "`{RNG_BIT_GENERATOR_OPERATION_NAME}` with dynamic output extents cannot lower by generating the \
                     physical upper-bound shape because that would advance its functional state by the physical \
                     rather than logical element count",
                ),
            }));
        }

        let expected_input_count = 1 + self
            .output_type()
            .shape()
            .dimensions()
            .iter()
            .filter(|dimension| matches!(dimension, Dimension::Dynamic(_)))
            .count();

        check_count!("input", input_values, expected_input_count, ProgramError);
        check_count!("input", input_types, expected_input_count, ProgramError);

        lower_output_extent_validation(
            std::slice::from_ref(self.output_type()),
            &input_values[1..],
            &input_types[1..],
            std::slice::from_ref(bits_type),
            context.effect_tokens_mut(),
            block,
            mlir_context,
            location,
        )?;

        lower_bit_generator(self.algorithm(), bits_type, &input_values[..1], block, mlir_context, location)
    }
}

impl LowerableOperation for DropoutOperation {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // This is the portable lowering that `DropoutOperation::drop_threshold` documents, which draws the same mask as
        // the eager `Array` implementation. It draws one `u32` word per mask element from the provided state, or from
        // the fixed `[0, 0]` ThreeFry state, keeps the elements whose words reach the drop threshold, broadcasts that
        // mask along the broadcast axes, and selects between the scaled input and zero, which keeps dropped non-finite
        // elements at zero.
        check_count!("input", input_types, input_values.len(), ProgramError);
        check_count!("output", output_types, input_values.len(), ProgramError);

        let (input, input_type) = match (input_values, input_types) {
            ([input, ..], [input_type, ..]) if input_values.len() <= 2 => (*input, input_type),
            _ => {
                // The operation takes its input and an optional state, so report the closest valid count.
                let expected = input_values.len().clamp(1, 2);
                return Err(ProgramError::InvalidInputCount { expected, actual: input_values.len() }.into());
            }
        };

        if input_type.static_shape().is_none() {
            return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: self.name().to_string(),
                reason: format!("`{DROPOUT_OPERATION_NAME}` with dynamic input extents"),
            }));
        }

        let mlir_context = context.mlir_context();
        let location = context.location();
        let block = &mut context.block();
        let (algorithm, state) = match input_values.get(1) {
            Some(state) => (RandomAlgorithm::from_state_type(&input_types[1])?, *state),
            None => {
                let state_type = RandomAlgorithm::ThreeFry.state_type();
                let state = state_type.lower_i64_splat(0, block, location)?;
                (RandomAlgorithm::ThreeFry, state)
            }
        };

        let mask_type = self.mask_type(input_type)?;
        let generated = lower_unplaced_bit_generator(algorithm, &mask_type, &[state], block, mlir_context, location)?;
        let threshold = mask_type.lower_i64_splat(i64::from(self.drop_threshold()), block, location)?;
        let keep = block
            .append_operation(stable_hlo::compare(
                generated[1],
                threshold,
                stable_hlo::ComparisonDirection::GreaterThanOrEqual,
                stable_hlo::ComparisonType::Unsigned,
                location,
            )?)?
            .result(0)?
            .as_ref();

        let keep = if mask_type.shape() == input_type.shape() {
            keep
        } else {
            let keep_type = input_type.clone().with_data_type(DataType::Boolean).with_layout(None);
            let keep_tensor_type = keep_type.lower(mlir_context, location)?;
            let dimensions = (0..input_type.rank()).collect::<Vec<_>>();
            block
                .append_operation(stable_hlo::broadcast(keep, keep_tensor_type, &dimensions, location)?)?
                .result(0)?
                .as_ref()
        };

        let scale = input_type.lower_f64_splat(self.scale(), block, location)?;
        let zero = input_type.lower_f64_splat(0.0, block, location)?;

        // A rate of one drops every element, after drawing the words that advance the state as for any other rate.
        if self.drops_everything() {
            return Ok(std::iter::once(zero).chain(input_values.get(1).map(|_| generated[0])).collect());
        }

        let scaled = block.append_operation(stable_hlo::multiply(input, scale, location)?)?.result(0)?.as_ref();
        let output = block.append_operation(stable_hlo::select(keep, scaled, zero, location)?)?.result(0)?.as_ref();

        Ok(std::iter::once(output).chain(input_values.get(1).map(|_| generated[0])).collect())
    }
}

/// Lowers one random bit generation like [`lower_unplaced_bit_generator`] and applies the declared memory placement
/// of `bits_type` to the generated bits when that placement is not the device memory. The advanced state keeps the
/// placement of the input state.
fn lower_bit_generator<'b, 'c: 'b, 't: 'c>(
    algorithm: RandomAlgorithm,
    bits_type: &ArrayType,
    input_values: &[ValueRef<'b, 'c, 't>],
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    let mut generated =
        lower_unplaced_bit_generator(algorithm, bits_type, input_values, block, mlir_context, location)?;
    let memory = bits_type.memory();
    if memory != Memory::Device {
        generated[1] = memory.lower_transfer(&[generated[1]], block, mlir_context, location)?[0];
    }
    Ok(generated)
}

/// Lowers one random bit generation with this algorithm to a `stablehlo.rng_bit_generator` that produces bits of
/// type `bits_type`, mapping the algorithm to the corresponding StableHLO algorithm attribute. The two results are
/// the advanced generator state and the bits. The bits type is the instruction's output type, which may be refined,
/// rather than the operation's declared one, whose dynamic axes exact extent inputs may have refined to static
/// axes. The bits stay in the memory where they are generated, which suits callers that consume them inside their
/// own lowering.
fn lower_unplaced_bit_generator<'b, 'c: 'b, 't: 'c>(
    algorithm: RandomAlgorithm,
    bits_type: &ArrayType,
    input_values: &[ValueRef<'b, 'c, 't>],
    block: &mut BlockRef<'b, 'c, 't>,
    mlir_context: &'c MlirContext<'t>,
    location: LocationRef<'c, 't>,
) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
    check_count!("input", input_values, 1, ProgramError);
    let algorithm = match algorithm {
        RandomAlgorithm::ThreeFry => stable_hlo::RngAlgorithm::ThreeFry,
        RandomAlgorithm::Philox => stable_hlo::RngAlgorithm::Philox,
    };
    let output_type = bits_type.lower(mlir_context, location)?;
    let generated =
        block.append_operation(stable_hlo::rng_bit_generator(input_values[0], algorithm, output_type, location)?)?;
    Ok(vec![generated.result(0)?.as_ref(), generated.result(1)?.as_ref()])
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array as CoreArray, Axes, CategoricalSamplingMode, ConvertElementType, ConvertElementTypeOperation, DeviceMesh,
        DimensionBounds, DimensionType, DimensionValue, DimensionVariable, Dropout, Error as CoreError, Placeholder,
        ProgramBuilder as ArrayIrProgramBuilder, RandomState, Shape, TypedProgram, ZeroOperation,
    };
    use ryft_mlir::Location;

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{MixedValue, ProgramBuilder, execute_mixed_program, unproject_plain_program};
    use crate::operations::assertions::ensure_assertion_handler_is_registered;
    use crate::sessions::tests::domain_mesh;
    use crate::tests::{execution_client, replicated_array, values_from_bytes, values_to_bytes};
    use crate::{
        Array, ArrayConstant, CompilationOptions, Constant, LoweringOptions, Operation, PlacementOptions,
        ProgramLoweringExtension, Session, jit,
    };

    use super::*;

    /// Uploads one generator state to the device and builds the same state on the reference backend.
    fn generator_states(
        session: &Session,
        mesh: &DeviceMesh,
        algorithm: RandomAlgorithm,
        state_values: &[u64],
    ) -> Result<(RandomState<Array>, RandomState<CoreArray>), Error> {
        let bytes = values_to_bytes(state_values);
        let state = replicated_array(session, mesh, DataType::U64, &[state_values.len()], bytes.as_slice());
        let reference_state = CoreArray::from_elements(algorithm.state_type(), state_values)?;
        Ok((RandomState::new(state), RandomState::new(reference_state)))
    }

    #[test]
    fn test_rng_bit_generator_operation_lower() -> Result<(), Error> {
        let state_type = ArrayType::new(DataType::U64, Shape::new(vec![Dimension::Static(2)]));
        let bits_type = ArrayType::new(DataType::U32, Shape::new(vec![Dimension::Static(4)]));
        let mut builder = ProgramBuilder::new();
        let state = builder.add_input(state_type.clone());
        let outputs = builder
            .add_instruction(
                RngBitGeneratorOperation::new(RandomAlgorithm::ThreeFry, bits_type.clone()),
                Vec::new(),
                vec![state],
                None,
            )?
            .to_vec();
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            outputs,
            vec![Placeholder],
            vec![Placeholder; 2],
        )?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;

        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2xui64>) -> (tensor<2xui64>, tensor<4xui32>) {
                    %output_state, %output = stablehlo.rng_bit_generator %arg0, algorithm = THREE_FRY : (tensor<2xui64>) -> (tensor<2xui64>, tensor<4xui32>)
                    return %output_state, %output : tensor<2xui64>, tensor<4xui32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_rng_bit_generator_operation_lower_memory_placement() -> Result<(), Error> {
        // The generator produces its bits in device memory. Bits that are declared in host memory are therefore
        // transferred there, while the advanced state keeps the placement of the input state.
        let state_type = ArrayType::new(DataType::U64, Shape::new(vec![Dimension::Static(2)]));
        let bits_type = ArrayType::new(DataType::U32, Shape::new(vec![Dimension::Static(4)]))
            .with_memory(Memory::Host { pinned: true });
        let mut builder = ProgramBuilder::new();
        let state = builder.add_input(state_type.clone());
        let outputs = builder
            .add_instruction(
                RngBitGeneratorOperation::new(RandomAlgorithm::ThreeFry, bits_type.clone()),
                Vec::new(),
                vec![state],
                None,
            )?
            .to_vec();
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            outputs,
            vec![Placeholder],
            vec![Placeholder; 2],
        )?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;

        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2xui64>) -> (tensor<2xui64>, tensor<4xui32> {mhlo.memory_kind = "pinned_host"}) {
                    %output_state, %output = stablehlo.rng_bit_generator %arg0, algorithm = THREE_FRY : (tensor<2xui64>) -> (tensor<2xui64>, tensor<4xui32>)
                    %0 = stablehlo.custom_call @annotate_device_placement(%output) {backend_config = "", has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = "pinned_host"}} : (tensor<4xui32>) -> tensor<4xui32>
                    return %output_state, %0 : tensor<2xui64>, tensor<4xui32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_rng_bit_generator_operation_lower_with_exact_output_extent() -> Result<(), Error> {
        // An exact extent refines the declared dynamic bits axis to a static one, so the generator lowers at that
        // static shape and its redundant extent input does not reach `stablehlo.rng_bit_generator`.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9))?);
        let bits_type = ArrayType::new(DataType::U32, Shape::new(vec![Dimension::Dynamic(extent.clone())]));
        let state_type = RandomAlgorithm::ThreeFry.state_type();
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let state = builder.add_input(state_type.clone().into());
        let extent = builder.add_constant(Constant::Dimension(DimensionValue::new(DimensionType::from(extent), 3)?));
        let outputs = builder
            .add_instruction(
                Operation::RngBitGenerator(RngBitGeneratorOperation::new(RandomAlgorithm::ThreeFry, bits_type)),
                Vec::new(),
                vec![state, extent],
                None,
            )?
            .to_vec();
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder; 2])?;
        let bits_type = ArrayType::new_static(DataType::U32, [3]);
        assert_eq!(program.output_types()[1], Type::Array(bits_type.clone()));
        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2xui64>) -> (tensor<2xui64>, tensor<3xui32>) {
                    %output_state, %output = stablehlo.rng_bit_generator %arg0, algorithm = THREE_FRY : (tensor<2xui64>) -> (tensor<2xui64>, tensor<3xui32>)
                    return %output_state, %output : tensor<2xui64>, tensor<3xui32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_rng_bit_generator_operation_lower_mixed_repeated_extents() -> Result<(), Error> {
        // An exact input makes both repeated bits axes static, but the symbolic peer must still equal that extent.
        // The two generators cover both input orders and consume the same state, so they produce the same bits.
        let size = DimensionVariable::new("size", DimensionBounds::new(0, Some(9))?);
        let bits_type = ArrayType::new(DataType::U32, Shape::new(vec![size.clone().into(), size.clone().into()]));
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let symbolic = builder.add_input(DimensionType::from(size).into());
        let exact = builder.add_constant(Constant::Dimension(DimensionValue::constant(3)?));
        let state = builder.add_instruction(
            ZeroOperation::new(RandomAlgorithm::ThreeFry.state_type()),
            Vec::new(),
            Vec::new(),
            None,
        )?[0];
        let mut outputs = Vec::new();
        for inputs in [vec![state, symbolic, exact], vec![state, exact, symbolic]] {
            let bits = builder.add_instruction(
                Operation::RngBitGenerator(RngBitGeneratorOperation::new(RandomAlgorithm::ThreeFry, bits_type.clone())),
                Vec::new(),
                inputs,
                None,
            )?[1];
            outputs.push(
                builder.add_instruction(
                    ConvertElementTypeOperation::<ArrayType>::new(DataType::F64, false),
                    Vec::new(),
                    vec![bits],
                    None,
                )?[0],
            );
        }
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder; 2])?;
        let module = program.to_rendered_mlir(
            "main",
            &LoweringOptions::new()
                .with_input_types(&vec![ArrayType::scalar(DataType::I64)])
                .with_output_types(&vec![ArrayType::new_static(DataType::F64, [3, 3]); 2]),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i64>) -> (tensor<3x3xf64>, tensor<3x3xf64>) {
                    %c = stablehlo.constant dense<0> : tensor<ui64>
                    %0 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<ui64>) -> tensor<2xui64>
                    %c_0 = stablehlo.constant dense<3> : tensor<i64>
                    %1 = stablehlo.compare EQ, %arg0, %c_0, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %2 = stablehlo.after_all  : !stablehlo.token
                    %3 = stablehlo.custom_call @ryft.assert(%1, %arg0, %2) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "size", label_count = 1 : i64, message = "input dimension `size` expected 3"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %output_state, %output = stablehlo.rng_bit_generator %0, algorithm = THREE_FRY : (tensor<2xui64>) -> (tensor<2xui64>, tensor<3x3xui32>)
                    %4 = stablehlo.convert %output : (tensor<3x3xui32>) -> tensor<3x3xf64>
                    %c_1 = stablehlo.constant dense<3> : tensor<i64>
                    %5 = stablehlo.compare EQ, %arg0, %c_1, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                    %6 = stablehlo.custom_call @ryft.assert(%5, %arg0, %3) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "size", label_count = 1 : i64, message = "input dimension `size` expected 3"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                    %output_state_2, %output_3 = stablehlo.rng_bit_generator %0, algorithm = THREE_FRY : (tensor<2xui64>) -> (tensor<2xui64>, tensor<3x3xui32>)
                    %7 = stablehlo.convert %output_3 : (tensor<3x3xui32>) -> tensor<3x3xf64>
                    return %4, %7 : tensor<3x3xf64>, tensor<3x3xf64>
                  }
                }
            "#},
        );
        let client = execution_client();
        ensure_assertion_handler_is_registered(client)?;

        // The bits are deterministic for the fixed all-zero generator state, and JAX's `lax.rng_bit_generator` draws
        // the same bits from that state.
        let bits = vec![
            1797259609.0,
            1351547692.0,
            1688610540.0,
            2579123966.0,
            3235790642.0,
            4229293427.0,
            3098264785.0,
            2892874427.0,
            1447157908.0,
        ];
        assert_eq!(
            execute_mixed_program(client, &program, &[MixedValue::Dimension(3)], &[], None)?,
            vec![MixedValue::Array(bits.clone(), vec![3, 3]), MixedValue::Array(bits, vec![3, 3])],
        );
        assert!(matches!(
            execute_mixed_program(client, &program, &[MixedValue::Dimension(4)], &[], None),
            Err(error) if error.to_string().contains("input dimension `size` expected 3"),
        ));

        Ok(())
    }

    #[test]
    fn test_rng_bit_generator_operation_lower_rejects_missing_input_types() -> Result<(), Error> {
        // Input types are validated before they are split into the state type and the extent input types.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9))?);
        let operation = RngBitGeneratorOperation::<Type>::new(
            RandomAlgorithm::ThreeFry,
            ArrayType::new(DataType::U32, Shape::new(vec![extent.into()])),
        );
        let state_type = RandomAlgorithm::ThreeFry.state_type();
        let context = MlirContext::new();
        let location = context.unknown_location();
        let block = context.block(&[
            (state_type.lower(&context, location)?, location),
            (ArrayType::scalar(DataType::I64).lower(&context, location)?, location),
        ]);
        let inputs = vec![block.argument(0)?.as_ref(), block.argument(1)?.as_ref()];
        let mut lowering_context: LoweringContext<'_, '_, '_, Operation> =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location.as_ref());
        let output_types = vec![state_type.into(), ArrayType::new_static(DataType::U32, [3]).into()];
        assert!(matches!(
            operation.lower(&mut lowering_context, &inputs, &[], &output_types),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidInputCount { expected: 2, actual: 0 }),
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_rng_bit_generator_operation_lower_rejects_dynamic_output_extents() -> Result<(), Error> {
        // Generating the physical upper-bound shape would advance the state by the physical element count, so bits
        // whose refined type remains dynamic cannot be lowered.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9))?);
        let bits_type = ArrayType::new(DataType::U32, Shape::new(vec![extent.into()]));
        let operation = RngBitGeneratorOperation::<Type>::new(RandomAlgorithm::ThreeFry, bits_type.clone());
        let state_type = RandomAlgorithm::ThreeFry.state_type();
        let context = MlirContext::new();
        let location = context.unknown_location();
        let block = context.block(&[
            (state_type.lower(&context, location)?, location),
            (ArrayType::scalar(DataType::I64).lower(&context, location)?, location),
        ]);
        let inputs = vec![block.argument(0)?.as_ref(), block.argument(1)?.as_ref()];
        let mut lowering_context: LoweringContext<'_, '_, '_, Operation> =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location.as_ref());
        let input_types = vec![state_type.clone().into(), ArrayType::scalar(DataType::I64).into()];
        let output_types = vec![state_type.into(), bits_type.into()];
        assert!(matches!(
            operation.lower(&mut lowering_context, &inputs, &input_types, &output_types),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == "rng_bit_generator"
                    && reason
                        == "`rng_bit_generator` with dynamic output extents cannot lower by generating the physical \
                            upper-bound shape because that would advance its functional state by the physical rather \
                            than logical element count",
        ));
        Ok(())
    }

    #[test]
    fn test_rng_bit_generator_operation_lower_matches_reference_backend() -> Result<(), Error> {
        // Bits and advanced states are byte-identical on both backends. Five 32-bit words exercise the padded counter
        // blocks and the truncated word layout. For outputs narrower than 64 bits, XLA's ThreeFry expansion splits the
        // first even-sized axis of the output, or else its first largest axis, and advances the counter by the size
        // of the resulting half shape, which the last group covers at several shapes and every narrow width.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        for (algorithm, state_values, outputs) in [
            (RandomAlgorithm::ThreeFry, vec![42u64, 7], vec![(DataType::U32, vec![5]), (DataType::U64, vec![3])]),
            (RandomAlgorithm::Philox, vec![42u64, 7, 9], vec![(DataType::U32, vec![5]), (DataType::U64, vec![3])]),
            (
                RandomAlgorithm::ThreeFry,
                vec![(1u64 << 32) | 42, u64::from(u32::MAX)],
                vec![
                    (DataType::U32, vec![]),
                    (DataType::U32, vec![2, 3]),
                    (DataType::U32, vec![3, 4]),
                    (DataType::U32, vec![3, 5]),
                    (DataType::U32, vec![3, 3]),
                    (DataType::U32, vec![3, 2, 5]),
                    (DataType::U16, vec![2, 3]),
                    (DataType::U8, vec![3, 3]),
                ],
            ),
        ] {
            let (state, reference_state) = generator_states(&session, &mesh, algorithm, &state_values)?;
            for (data_type, dimensions) in outputs {
                let output_type = ArrayType::new_static(data_type, dimensions);
                let (device_advanced_state, device_bits) = state.clone().rng_bit_generator(algorithm, &output_type)?;
                let (reference_advanced_state, reference_bits) =
                    reference_state.clone().rng_bit_generator(algorithm, &output_type)?;
                assert_eq!(
                    device_advanced_state.value().copy_to_host_bytes()?,
                    reference_advanced_state.value().logical_bytes(),
                    "{algorithm} state for {output_type}",
                );
                assert_eq!(
                    device_bits.copy_to_host_bytes()?,
                    reference_bits.logical_bytes(),
                    "{algorithm} bits for {output_type}",
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_rng_bit_generator_operation_lower_matches_reference_backend_at_counter_boundaries() -> Result<(), Error> {
        // Empty outputs preserve the state, and counter advancement wraps at the counter width of the algorithm while
        // the bits stay byte-identical with the reference backend for every output width.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        for (algorithm, state_values) in [
            (RandomAlgorithm::ThreeFry, vec![42u64, u64::MAX - 1]),
            (RandomAlgorithm::Philox, vec![42u64, u64::MAX - 1, 7]),
            (RandomAlgorithm::Philox, vec![42u64, u64::MAX - 1, u64::MAX]),
        ] {
            let (state, reference_state) = generator_states(&session, &mesh, algorithm, &state_values)?;
            for data_type in [DataType::U8, DataType::U16, DataType::U32, DataType::U64] {
                for dimensions in [vec![2, 0, 3], vec![5]] {
                    // The empty shape runs no cipher invocations. Five elements run enough invocations to cross the
                    // low counter boundary, and Philox carries into the high half, which can itself wrap to zero.
                    let element_count = dimensions.iter().product::<usize>();
                    let invocation_count = match (algorithm, data_type) {
                        (RandomAlgorithm::ThreeFry, DataType::U64) => element_count,
                        (RandomAlgorithm::ThreeFry, _) => element_count.div_ceil(2),
                        (RandomAlgorithm::Philox, DataType::U64) => element_count.div_ceil(2),
                        (RandomAlgorithm::Philox, _) => element_count.div_ceil(4),
                    };
                    let (low_counter, carry) = state_values[1].overflowing_add(invocation_count as u64);
                    let mut expected_state = vec![state_values[0], low_counter];
                    if algorithm == RandomAlgorithm::Philox {
                        expected_state.push(state_values[2].wrapping_add(u64::from(carry)));
                    }

                    let output_type = ArrayType::new_static(data_type, dimensions);
                    let (device_advanced_state, device_bits) =
                        state.clone().rng_bit_generator(algorithm, &output_type)?;
                    let (_, reference_bits) = reference_state.clone().rng_bit_generator(algorithm, &output_type)?;
                    assert_eq!(
                        device_advanced_state.value().copy_to_host()?.elements::<u64>()?,
                        expected_state,
                        "{algorithm} state for {output_type}",
                    );
                    assert_eq!(
                        device_bits.copy_to_host_bytes()?,
                        reference_bits.logical_bytes(),
                        "{algorithm} bits for {output_type}",
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_split_rng_key_matches_reference_backend() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let (state, reference_state) = generator_states(&session, &mesh, RandomAlgorithm::ThreeFry, &[11u64, 3])?;

        let (device_advanced_state, device_keys) = state.split_rng_key(2)?;
        let (reference_advanced_state, reference_keys) = reference_state.split_rng_key(2)?;
        assert_eq!(
            device_advanced_state.value().copy_to_host_bytes()?,
            reference_advanced_state.value().logical_bytes(),
        );
        assert_eq!(
            device_keys.iter().map(|key| key.value().copy_to_host_bytes()).collect::<Result<Vec<_>, _>>()?,
            reference_keys.iter().map(|key| key.value().logical_bytes()).collect::<Vec<_>>(),
        );
        Ok(())
    }

    #[test]
    fn test_random_uniform_matches_reference_backend() -> Result<(), Error> {
        // Every step of the composition is exact arithmetic over byte-identical ThreeFry bits, so the samples keep
        // their exact encodings on both backends, including the narrow floating-point types.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let (state, reference_state) = generator_states(&session, &mesh, RandomAlgorithm::ThreeFry, &[11u64, 3])?;
        for data_type in [DataType::F32, DataType::BF16, DataType::F16] {
            let sample_type = ArrayType::new_static(data_type, [8]);
            let (device_advanced_state, device_samples) = state.clone().random_uniform(&sample_type)?;
            let (reference_advanced_state, reference_samples) = reference_state.clone().random_uniform(&sample_type)?;
            assert_eq!(device_samples.data_type(), data_type);
            assert_eq!(device_samples.copy_to_host_bytes()?, reference_samples.logical_bytes(), "{data_type}");
            assert_eq!(
                device_advanced_state.value().copy_to_host_bytes()?,
                reference_advanced_state.value().logical_bytes(),
                "{data_type}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_random_uniform_threads_state_across_jit_executions() -> Result<(), Error> {
        let session = Session::builder().client(execution_client()).build()?;
        let sample_type = ArrayType::new_static(DataType::F32, [5]);
        let draw = jit::<(), RandomState<ArrayType>, (RandomState<ArrayType>, ArrayType), _>(
            |(), state| Ok(state.random_uniform(&sample_type)?),
            &session,
            CompilationOptions::new(session.mesh([])?),
        );

        let reference_state = RandomState::from_seed(RandomAlgorithm::ThreeFry, 42)?;
        let state = session.place(reference_state.clone(), PlacementOptions::default())?;
        let (state, first) = draw.execute((), state)?;
        let (state, second) = draw.execute((), state)?;

        let (reference_state, reference_first) = reference_state.random_uniform(&sample_type)?;
        let (reference_state, reference_second) = reference_state.random_uniform(&sample_type)?;
        assert_eq!(first.copy_to_host_bytes()?, reference_first.logical_bytes());
        assert_eq!(second.copy_to_host_bytes()?, reference_second.logical_bytes());
        assert_eq!(state.value().copy_to_host_bytes()?, reference_state.value().logical_bytes());
        Ok(())
    }

    #[test]
    fn test_random_normal_matches_reference_backend() -> Result<(), Error> {
        // The Box-Muller transform goes through transcendental functions, whose last bits may differ between the
        // backends. Complex samples consist of two independently drawn components.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let (state, reference_state) = generator_states(&session, &mesh, RandomAlgorithm::ThreeFry, &[11u64, 3])?;
        for (data_type, component_count, tolerance) in
            [(DataType::F32, 8, 1e-5f64), (DataType::C64, 16, 1e-5), (DataType::C128, 16, 1e-12)]
        {
            let sample_type = ArrayType::new_static(data_type, [8]);
            let (device_advanced_state, device_samples) = state.clone().random_normal(&sample_type)?;
            let (reference_advanced_state, reference_samples) = reference_state.clone().random_normal(&sample_type)?;
            assert_eq!(device_samples.data_type(), data_type);
            assert_eq!(
                device_advanced_state.value().copy_to_host_bytes()?,
                reference_advanced_state.value().logical_bytes(),
                "{data_type}",
            );
            let device_bytes = device_samples.copy_to_host_bytes()?;
            let reference_bytes = reference_samples.logical_bytes();
            let (device_components, reference_components) = if data_type == DataType::C128 {
                (values_from_bytes::<f64>(&device_bytes), values_from_bytes::<f64>(&reference_bytes))
            } else {
                (
                    values_from_bytes::<f32>(&device_bytes).into_iter().map(f64::from).collect::<Vec<_>>(),
                    values_from_bytes::<f32>(&reference_bytes).into_iter().map(f64::from).collect::<Vec<_>>(),
                )
            };
            assert_eq!(device_components.len(), component_count);
            assert_eq!(reference_components.len(), component_count);
            for (index, (device_component, reference_component)) in
                device_components.iter().zip(&reference_components).enumerate()
            {
                assert!(
                    (device_component - reference_component).abs() < tolerance,
                    "{data_type} component {index} is {device_component} but the reference backend computed \
                     {reference_component}",
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_random_categorical_matches_reference_backend() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let (state, reference_state) = generator_states(&session, &mesh, RandomAlgorithm::ThreeFry, &[11u64, 3])?;
        let logit_values = [0f32, 10.0, -3.0, 2.0];
        let logits = replicated_array(&session, &mesh, DataType::F32, &[4], values_to_bytes(&logit_values).as_slice());
        let reference_logits = CoreArray::from_elements(ArrayType::new_static(DataType::F32, [4]), &logit_values)?;
        let (device_advanced_state, device_samples) = state.random_categorical(&logits, 0)?;
        let (reference_advanced_state, reference_samples) = reference_state.random_categorical(&reference_logits, 0)?;
        assert_eq!(device_samples.copy_to_host()?.elements::<i32>()?, vec![1]);
        assert_eq!(device_samples.copy_to_host_bytes()?, reference_samples.logical_bytes());
        assert_eq!(
            device_advanced_state.value().copy_to_host_bytes()?,
            reference_advanced_state.value().logical_bytes(),
        );
        Ok(())
    }

    #[test]
    fn test_random_categorical_with_mode_matches_reference_backend() -> Result<(), Error> {
        // High-precision sampling never selects a category masked with `-inf` and advances the same state on both
        // backends.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        for (algorithm, state_values) in
            [(RandomAlgorithm::ThreeFry, vec![11u64, 3]), (RandomAlgorithm::Philox, vec![11u64, 3, 0])]
        {
            let (state, reference_state) = generator_states(&session, &mesh, algorithm, &state_values)?;
            for data_type in [DataType::F32, DataType::F64] {
                let reference_logits =
                    CoreArray::matrix(2, 3, vec![f64::NEG_INFINITY, 2000.0, 0.0, f64::NEG_INFINITY, 0.0, 2000.0])?
                        .convert_element_type(data_type)?;
                let logits =
                    replicated_array(&session, &mesh, data_type, &[2, 3], reference_logits.logical_bytes().as_slice());
                let (device_advanced_state, device_samples) =
                    state.clone().random_categorical_with_mode(&logits, -1, CategoricalSamplingMode::HighPrecision)?;
                let (reference_advanced_state, _) = reference_state.clone().random_categorical_with_mode(
                    &reference_logits,
                    -1,
                    CategoricalSamplingMode::HighPrecision,
                )?;
                assert_eq!(device_samples.copy_to_host()?.elements::<i32>()?, vec![1, 2], "{algorithm} {data_type}");
                assert_eq!(
                    device_advanced_state.value().copy_to_host_bytes()?,
                    reference_advanced_state.value().logical_bytes(),
                    "{algorithm} {data_type}",
                );
            }
        }

        // A zero first uniform exercises the rare tail where an ordinary `log(1 - x)` loses the distinction from zero.
        let (state, _) = generator_states(&session, &mesh, RandomAlgorithm::ThreeFry, &[0u64, 0x1badd8a64e5859ae])?;
        let logits = replicated_array(&session, &mesh, DataType::F32, &[2], values_to_bytes(&[-16f32, 0.0]).as_slice());
        for (mode, expected) in
            [(CategoricalSamplingMode::LowPrecision, 1i32), (CategoricalSamplingMode::HighPrecision, 0)]
        {
            let (_, samples) = state.clone().random_categorical_with_mode(&logits, 0, mode)?;
            assert_eq!(samples.copy_to_host()?.elements::<i32>()?, vec![expected], "{mode:?}");
        }
        Ok(())
    }

    #[test]
    fn test_dropout_operation_lower() -> Result<(), Error> {
        // The mask is drawn at the input shape with the broadcast axes replaced by one, compared against the drop
        // threshold, and broadcast to the input shape before it selects between the scaled input and zero.
        let input_type = ArrayType::new_static(DataType::F32, [2, 3]);
        let state_type = RandomAlgorithm::Philox.state_type();
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type.clone());
        let state = builder.add_input(state_type.clone());
        let outputs = builder
            .add_instruction(DropoutOperation::new(0.25, [0]), Vec::new(), vec![input, state], None)?
            .to_vec();
        let program = builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(
            outputs,
            vec![Placeholder; 2],
            vec![Placeholder; 2],
        )?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3xui64>) -> (tensor<2x3xf32>, tensor<3xui64>) {
                    %output_state, %output = stablehlo.rng_bit_generator %arg1, algorithm = PHILOX : (tensor<3xui64>) -> (tensor<3xui64>, tensor<1x3xui32>)
                    %c = stablehlo.constant dense<1073741824> : tensor<ui32>
                    %0 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<ui32>) -> tensor<1x3xui32>
                    %1 = stablehlo.compare GE, %output, %0, UNSIGNED : (tensor<1x3xui32>, tensor<1x3xui32>) -> tensor<1x3xi1>
                    %2 = stablehlo.broadcast_in_dim %1, dims = [0, 1] : (tensor<1x3xi1>) -> tensor<2x3xi1>
                    %cst = stablehlo.constant dense<1.33333337> : tensor<f32>
                    %3 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
                    %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %4 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<2x3xf32>
                    %5 = stablehlo.multiply %arg0, %3 : tensor<2x3xf32>
                    %6 = stablehlo.select %2, %5, %4 : tensor<2x3xi1>, tensor<2x3xf32>
                    return %6, %output_state : tensor<2x3xf32>, tensor<3xui64>
                  }
                }
            "#},
        );

        // Without a state, the mask is drawn from the fixed all-zero ThreeFry state, and complex scales and zeros
        // combine real parts with zero imaginary parts.
        let input_type = ArrayType::new_static(DataType::C64, [4]);
        let mut builder = ProgramBuilder::new();
        let input = builder.add_input(input_type.clone());
        let outputs = builder
            .add_instruction(DropoutOperation::new(0.5, Axes::default()), Vec::new(), vec![input], None)?
            .to_vec();
        let program =
            builder.build::<Vec<ArrayConstant>, Vec<ArrayConstant>>(outputs, vec![Placeholder], vec![Placeholder])?;
        let program = unproject_plain_program(program);
        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
                    %c = stablehlo.constant dense<0> : tensor<ui64>
                    %0 = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<ui64>) -> tensor<2xui64>
                    %output_state, %output = stablehlo.rng_bit_generator %0, algorithm = THREE_FRY : (tensor<2xui64>) -> (tensor<2xui64>, tensor<4xui32>)
                    %c_0 = stablehlo.constant dense<2147483648> : tensor<ui32>
                    %1 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<ui32>) -> tensor<4xui32>
                    %2 = stablehlo.compare GE, %output, %1, UNSIGNED : (tensor<4xui32>, tensor<4xui32>) -> tensor<4xi1>
                    %cst = stablehlo.constant dense<2.000000e+00> : tensor<f32>
                    %cst_1 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %3 = stablehlo.complex %cst, %cst_1 : tensor<complex<f32>>
                    %4 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<complex<f32>>) -> tensor<4xcomplex<f32>>
                    %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %cst_3 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %5 = stablehlo.complex %cst_2, %cst_3 : tensor<complex<f32>>
                    %6 = stablehlo.broadcast_in_dim %5, dims = [] : (tensor<complex<f32>>) -> tensor<4xcomplex<f32>>
                    %7 = stablehlo.multiply %arg0, %4 : tensor<4xcomplex<f32>>
                    %8 = stablehlo.select %2, %7, %6 : tensor<4xi1>, tensor<4xcomplex<f32>>
                    return %8 : tensor<4xcomplex<f32>>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_dropout_operation_lower_matches_reference_backend() -> Result<(), Error> {
        // Compiled dropout draws exactly the masks and advanced states of the eager `Array` implementation, with and
        // without a state, with broadcast axes, and for a mask shape without even extents, for which ThreeFry splits
        // its largest axis.
        let input_type = ArrayType::new_static(DataType::F64, [4, 8]);
        let state_type = RandomAlgorithm::Philox.state_type();
        let values = (0..32).map(|value| f64::from(value) - 7.5).collect::<Vec<_>>();
        let mut builder = ArrayIrProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(input_type.clone().into());
        let odd_input = builder.add_input(ArrayType::new_static(DataType::F64, [3, 5]).into());
        let state = builder.add_instruction(ZeroOperation::new(state_type), Vec::new(), Vec::new(), None)?[0];
        let outputs = builder
            .add_instruction(DropoutOperation::new(0.5, Axes::default()), Vec::new(), vec![input, state], None)?
            .to_vec();
        let advanced_state = builder.add_instruction(
            ConvertElementTypeOperation::<ArrayType>::new(DataType::F64, false),
            Vec::new(),
            vec![outputs[1]],
            None,
        )?[0];
        let broadcast = builder.add_instruction(DropoutOperation::new(0.25, [0]), Vec::new(), vec![input], None)?[0];
        let odd =
            builder.add_instruction(DropoutOperation::new(0.5, Axes::default()), Vec::new(), vec![odd_input], None)?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![outputs[0], advanced_state, broadcast, odd],
            vec![Placeholder; 2],
            vec![Placeholder; 4],
        )?;

        let odd_values = (0..15).map(|value| f64::from(value) + 0.5).collect::<Vec<_>>();
        let odd_output = CoreArray::from_elements(ArrayType::new_static(DataType::F64, [3, 5]), &odd_values)?
            .dropout(0.5, None)?
            .0;
        let input = CoreArray::from_elements(input_type, &values)?;
        let state = RandomState::from_seed(RandomAlgorithm::Philox, 0)?;
        let (output, advanced_state) = input.dropout(0.5, Some(state))?;
        let (broadcast, _) = input.dropout_with_broadcast_axes(0.25, [0], None)?;
        let advanced_state = advanced_state
            .map(|state| state.value().elements::<u64>())
            .transpose()?
            .unwrap_or_default()
            .into_iter()
            .map(|value| value as f64)
            .collect();

        assert_eq!(
            execute_mixed_program(
                execution_client(),
                &program,
                &[MixedValue::Array(values, vec![4, 8]), MixedValue::Array(odd_values, vec![3, 5])],
                &[],
                None,
            )?,
            vec![
                MixedValue::Array(output.to_f64s(), vec![4, 8]),
                MixedValue::Array(advanced_state, vec![3]),
                MixedValue::Array(broadcast.to_f64s(), vec![4, 8]),
                MixedValue::Array(odd_output.to_f64s(), vec![3, 5]),
            ],
        );
        Ok(())
    }

    #[test]
    fn test_dropout_operation_lower_matches_reference_backend_at_edge_rates() -> Result<(), Error> {
        // Rates of zero and one keep and drop every element, respectively, and both still advance the state by the
        // drawn words. Dropped non-finite elements become zero, while kept ones remain non-finite, and kept signed
        // zeros keep their signs.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let (state, reference_state) = generator_states(&session, &mesh, RandomAlgorithm::ThreeFry, &[11u64, 3])?;
        let values = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 1.5, -2.5];
        let input = replicated_array(&session, &mesh, DataType::F32, &[6], values_to_bytes(&values).as_slice());
        let reference_input = CoreArray::from_elements(ArrayType::new_static(DataType::F32, [6]), &values)?;
        for rate in [0.0, 0.5, 1.0] {
            let (output, advanced_state) = input.dropout(rate, Some(state.clone()))?;
            let (reference_output, reference_advanced_state) =
                reference_input.dropout(rate, Some(reference_state.clone()))?;
            assert_eq!(output.copy_to_host_bytes()?, reference_output.logical_bytes(), "rate {rate}");
            assert_eq!(
                advanced_state.map(|state| state.value().copy_to_host_bytes()).transpose()?,
                reference_advanced_state.map(|state| state.value().logical_bytes()),
                "rate {rate}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_dropout_operation_lower_rejects_dynamic_input_extents() -> Result<(), Error> {
        // Dynamic extents are allowed along broadcast axes, but the mask would then be drawn at the physical rather
        // than the logical shape of the input.
        let input_type = ArrayType::new(
            DataType::F32,
            Shape::new(vec![
                Dimension::Dynamic(DimensionVariable::new("rows", DimensionBounds::new(1, Some(9))?)),
                Dimension::Static(3),
            ]),
        );
        let context = MlirContext::new();
        let location = context.unknown_location();
        let block = context.block(&[(input_type.lower(&context, location)?, location)]);
        let inputs = vec![block.argument(0)?.as_ref()];
        let mut lowering_context: LoweringContext<'_, '_, '_, Operation> =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location.as_ref());
        assert!(matches!(
            DropoutOperation::new(0.5, [0]).lower(
                &mut lowering_context,
                &inputs,
                std::slice::from_ref(&input_type),
                std::slice::from_ref(&input_type),
            ),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == "dropout" && reason == "`dropout` with dynamic input extents",
        ));
        Ok(())
    }

    #[test]
    fn test_lower_bit_generator() -> Result<(), Error> {
        // Bits declared in host memory are transferred there, and bits declared in device memory stay where they are
        // generated.
        let context = MlirContext::new();
        let location = context.unknown_location();
        let block = context.block(&[(RandomAlgorithm::ThreeFry.state_type().lower(&context, location)?, location)]);
        let state = block.argument(0)?.as_ref();
        let mut block_ref = block.as_ref();
        let location = location.as_ref();
        let bits_type = ArrayType::new_static(DataType::U32, [4]);
        let device =
            lower_bit_generator(RandomAlgorithm::ThreeFry, &bits_type, &[state], &mut block_ref, &context, location)?;
        let host = lower_bit_generator(
            RandomAlgorithm::ThreeFry,
            &bits_type.with_memory(Memory::Host { pinned: false }),
            &[state],
            &mut block_ref,
            &context,
            location,
        )?;
        let operations = block.operations()?.collect::<Result<Vec<_>, _>>()?;
        assert_eq!(device, vec![operations[0].result(0)?.as_ref(), operations[0].result(1)?.as_ref()]);
        assert_eq!(host, vec![operations[1].result(0)?.as_ref(), operations[2].result(0)?.as_ref()]);
        assert_eq!(
            operations.iter().map(ToString::to_string).collect::<Vec<_>>(),
            vec![
                "%output_state, %output = stablehlo.rng_bit_generator <<UNKNOWN SSA VALUE>>, algorithm = THREE_FRY : \
                 (tensor<2xui64>) -> (tensor<2xui64>, tensor<4xui32>)",
                "%output_state, %output = stablehlo.rng_bit_generator <<UNKNOWN SSA VALUE>>, algorithm = THREE_FRY : \
                 (tensor<2xui64>) -> (tensor<2xui64>, tensor<4xui32>)",
                "%0 = stablehlo.custom_call @annotate_device_placement(<<UNKNOWN SSA VALUE>>) {backend_config = \"\", \
                 has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = \"unpinned_host\"}} : \
                 (tensor<4xui32>) -> tensor<4xui32>",
            ],
        );
        Ok(())
    }

    #[test]
    fn test_lower_unplaced_bit_generator() -> Result<(), Error> {
        // Each algorithm maps to the StableHLO algorithm attribute of the same name, and the bits stay in device memory
        // even when they are declared elsewhere.
        let context = MlirContext::new();
        let location = context.unknown_location();
        let block = context.block(&[
            (RandomAlgorithm::ThreeFry.state_type().lower(&context, location)?, location),
            (RandomAlgorithm::Philox.state_type().lower(&context, location)?, location),
        ]);
        let states = [block.argument(0)?.as_ref(), block.argument(1)?.as_ref()];
        let mut block_ref = block.as_ref();
        let location = location.as_ref();
        let bits_type = ArrayType::new_static(DataType::U64, [3]).with_memory(Memory::Host { pinned: true });
        for (algorithm, state) in [RandomAlgorithm::ThreeFry, RandomAlgorithm::Philox].into_iter().zip(states) {
            lower_unplaced_bit_generator(algorithm, &bits_type, &[state], &mut block_ref, &context, location)?;
        }
        assert_eq!(
            block.operations()?.map(|operation| Ok(operation?.to_string())).collect::<Result<Vec<_>, Error>>()?,
            vec![
                "%output_state, %output = stablehlo.rng_bit_generator <<UNKNOWN SSA VALUE>>, algorithm = THREE_FRY : \
                 (tensor<2xui64>) -> (tensor<2xui64>, tensor<3xui64>)",
                "%output_state, %output = stablehlo.rng_bit_generator <<UNKNOWN SSA VALUE>>, algorithm = PHILOX : \
                 (tensor<3xui64>) -> (tensor<3xui64>, tensor<3xui64>)",
            ],
        );

        // A generator consumes exactly one state.
        assert!(matches!(
            lower_unplaced_bit_generator(
                RandomAlgorithm::ThreeFry,
                &bits_type,
                &states,
                &mut block_ref,
                &context,
                location,
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidInputCount { expected: 1, actual: 2 }),
            ),
        ));
        Ok(())
    }
}
