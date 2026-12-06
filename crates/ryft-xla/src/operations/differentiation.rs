use std::borrow::Cow;

use ryft_core::macros::check_count;
use ryft_core::{
    ArrayType, EffectClass, LINEAR_CALL_OPERATION_NAME, LinearCallOperation, Operation, ProgramError,
    REMATERIALIZE_OPERATION_NAME, RematerializeOperation, StopGradientOperation, TypedProgram,
};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::lowering::programs::ProgramInlineLoweringExtension;
use crate::{Error, LowerableOperation, LoweringContext, LoweringError, ProgramLoweringOperation, Type};

impl LowerableOperation for LinearCallOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // Array dispatch calls this rule if the operation bypasses promotion to its backend variant.
        let _ = (context, input_values, input_types, output_types);
        Err(ProgramError::UnsupportedOperation {
            message: format!(
                "higher-order operation `{}` must be stored directly in the enclosing backend operation family",
                self.name(),
            ),
        }
        .into())
    }
}

impl LowerableOperation for LinearCallOperation<Type> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);

        // The forward region is traced as a nested program, so it shares the enclosing capture scope. The transpose
        // region is dormant under lowering.
        if context.regions().len() != 2 {
            return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: self.name().to_string(),
                reason: format!(
                    "`{}` expected 2 attached regions but got {}",
                    LINEAR_CALL_OPERATION_NAME,
                    context.regions().len(),
                ),
            }));
        }
        context.lower_region_inline(0, input_values)
    }
}

impl LowerableOperation for RematerializeOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // Array dispatch calls this rule if the operation bypasses promotion to its backend variant.
        let _ = (context, input_values, input_types, output_types);
        Err(ProgramError::UnsupportedOperation {
            message: "higher-order operation must be stored directly in the enclosing backend operation family"
                .to_string(),
        }
        .into())
    }
}

impl LowerableOperation for RematerializeOperation<Type> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        let _ = (input_types, output_types);
        let mut block = context.block();
        let location = context.location();
        let regions = context.replace_regions(Vec::new());
        let [body] = regions.as_slice() else {
            return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: self.name().to_string(),
                reason: format!(
                    "`{}` expected 1 attached region but got {}",
                    REMATERIALIZE_OPERATION_NAME,
                    regions.len(),
                ),
            }));
        };

        let mut inputs = Cow::Borrowed(input_values);
        if self.differentiated() {
            check_count!("input", input_values, body.input_count(), ProgramError);
            let selected = (0..input_values.len()).filter(|&index| self.optimization_barrier().selects(index));
            let mut barrier_inputs = selected.clone().map(|index| input_values[index]).collect::<Vec<_>>();
            if !barrier_inputs.is_empty() {
                // A single barrier prevents XLA from merging the recomputation with the primal or scheduling it before
                // the selected inputs are available. Threading all live tokens through the same barrier also orders the
                // body's effects after those inputs. The results mirror the inputs in order.
                let first_token = barrier_inputs.len();
                let live_tokens = [EffectClass::OrderedAssertion, EffectClass::OrderedIo]
                    .map(|class| context.effect_tokens().get(class).map(|token| (class, token)))
                    .into_iter()
                    .flatten();
                barrier_inputs.extend(live_tokens.clone().map(|(_, token)| token));
                let barrier = block.append_operation(stable_hlo::optimization_barrier(&barrier_inputs, location)?)?;

                for (result, index) in selected.enumerate() {
                    inputs.to_mut()[index] = barrier.result(result)?.as_ref();
                }

                for (result, (class, _)) in (first_token..).zip(live_tokens) {
                    context.effect_tokens_mut().set(class, barrier.result(result)?.as_ref());
                }
            }
        }

        // Like composite bodies, rematerialized bodies have fresh tracing roots. They inherit only the session
        // constants visible in the enclosing scope.
        let session_constant_values = context.session_constant_values().into();
        let captured_values = context.replace_captured_values(session_constant_values);
        let outputs = body.lower_inline(context, &inputs);
        context.replace_captured_values(captured_values);
        outputs
    }
}

impl LowerableOperation for StopGradientOperation<ArrayType> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[ArrayType],
        output_types: &[ArrayType],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // `stop_gradient` only affects differentiation, so by lowering time it is the identity and every input is
        // forwarded without emitting any MLIR operation, which matches JAX's lowering.
        let _ = (context, input_types, output_types);
        Ok(input_values.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        AddOperation, ArrayOperation, AssertOperation, CaptureReference, Context, ConvertElementType, CosOperation,
        DataType, Differentiate, DomainTracingContext, Dot, DotDimensionNumbers, ErasedOperation, Error as CoreError,
        EverythingSavable, FlatProgram, ImportingContext, LogicalMesh, Memory, MeshAxis, MeshAxisType, Mul,
        MulOperation, NothingSavable, Placeholder, PrintOperation, ProgramBuilder,
        RematerializationOptimizationBarrier, ReshapeOperation, ResidualCandidate, ResidualDecision, ResidualPolicy,
        ResidualPolicyError, ResidualPolicyReference, ResidualRejection, ResidualStorage, SaveAndOffloadOnlyTheseNames,
        Sharding, ShardingDimension, Sin, SinOperation, StopGradient, Tag, TagOperation, Tracer as CoreTracer,
        TracingContext, Typed, UnreducedKind, Value as _, ValueProjection, differentiate_at, rematerialize,
    };
    use ryft_mlir::{Context as MlirContext, Location};

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::test_vector_type;
    use crate::sessions::tests::{domain_mesh, read_first_shard, replicated_scalar_type, replicated_vector_type};
    use crate::tests::{execution_client, replicated_array, values_to_bytes};
    use crate::{
        Array, ArrayTypeLoweringExtension, CompilationOptions, CompiledFunction, Constant, Operation,
        ProgramLoweringExtension, ProgramLoweringOptions, Session, ThroughSession, Tracer, Value, compile,
    };

    use super::*;

    type Body = CoreTracer<TracingContext<Constant, Operation>>;

    #[test]
    fn test_linear_call_operation_lower() -> Result<(), Error> {
        // A linear call lowers only its forward program, which the multiply marks here, and never its transpose.
        let vector_type = test_vector_type(4);
        let forward = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let tangent = builder.add_input(vector_type.clone().into());
            let residual = builder.add_input(vector_type.clone().into());
            let output = builder.add_instruction(MulOperation::new(), Vec::new(), vec![tangent, residual], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?
        };
        let transpose = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let residual = builder.add_input(vector_type.clone().into());
            let cotangent = builder.add_input(vector_type.clone().into());
            let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![residual, cotangent], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let forward = builder.import_region(forward.entry_region_ref());
        let transpose = builder.import_region(transpose.entry_region_ref());
        let tangent = builder.add_input(vector_type.clone().into());
        let residual = builder.add_input(vector_type.into());
        let output = builder.add_instruction(
            Operation::LinearCall(LinearCallOperation::new(1)),
            vec![forward, transpose],
            vec![tangent, residual],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        assert_eq!(
            program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.multiply %arg0, %arg1 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_linear_call_operation_lower_rejects_malformed_instructions() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let block = context.block_with_no_arguments();

        // The plain array family cannot carry the forward and transpose regions.
        let mut lowering_context = LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location)
            .with_regions(Vec::<FlatProgram<Session>>::new());
        let expected_message =
            "higher-order operation `linear_call` must be stored directly in the enclosing backend operation family";
        assert!(matches!(
            LinearCallOperation::<ArrayType>::new(1).lower(&mut lowering_context, &[], &[], &[]),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if *message == expected_message,
            ),
        ));

        // An array IR call needs exactly its forward and transpose regions.
        assert!(matches!(
            LinearCallOperation::<Type>::new(1).lower(&mut lowering_context, &[], &[], &[]),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == "linear_call" && reason == "`linear_call` expected 2 attached regions but got 0",
        ));
        Ok(())
    }

    #[test]
    fn test_rematerialize_operation_lower() -> Result<(), Error> {
        // Only a differentiated call whose optimization barrier is enabled wraps its inputs in a barrier, which keeps
        // XLA from merging the recomputation with the original computation.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone().into());
            let output = builder.add_instruction(SinOperation::new(), Vec::new(), vec![input], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?
        };
        let lower = |operation: RematerializeOperation<Type>| -> Result<String, Error> {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let body = builder.import_region(body.entry_region_ref());
            let input = builder.add_input(scalar_type.clone().into());
            let output =
                builder.add_instruction(Operation::Rematerialize(operation), vec![body], vec![input], None)?[0];
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
            program.to_rendered_mlir("main", &ProgramLoweringOptions::new())
        };
        let operation = RematerializeOperation::new(ResidualPolicyReference::new(NothingSavable));
        assert_eq!(
            lower(operation.clone().with_differentiated(true))?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f64>) -> tensor<f64> {
                    %0 = stablehlo.optimization_barrier %arg0 : tensor<f64>
                    %1 = stablehlo.sine %0 : tensor<f64>
                    %cst = stablehlo.constant dense<2.2250738585072014E-308> : tensor<f64>
                    %2 = stablehlo.abs %0 : tensor<f64>
                    %3 = stablehlo.compare LT, %2, %cst, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                    %4 = stablehlo.select %3, %0, %1 : tensor<i1>, tensor<f64>
                    return %4 : tensor<f64>
                  }
                }
            "#},
        );
        let unbarriered = indoc! {r#"
            module {
              func.func @main(%arg0: tensor<f64>) -> tensor<f64> {
                %0 = stablehlo.sine %arg0 : tensor<f64>
                %cst = stablehlo.constant dense<2.2250738585072014E-308> : tensor<f64>
                %1 = stablehlo.abs %arg0 : tensor<f64>
                %2 = stablehlo.compare LT, %1, %cst, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                %3 = stablehlo.select %2, %arg0, %0 : tensor<i1>, tensor<f64>
                return %3 : tensor<f64>
              }
            }
        "#};
        assert_eq!(lower(operation.clone())?, unbarriered);
        assert_eq!(
            lower(
                operation
                    .with_differentiated(true)
                    .with_optimization_barrier(RematerializationOptimizationBarrier::None),
            )?,
            unbarriered,
        );
        Ok(())
    }

    #[test]
    fn test_rematerialize_operation_lower_with_imported_session_constants() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 3);
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let array = |r#type: &ArrayType, values: &[f32]| {
            Array::from_host_buffer(
                &session,
                r#type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(values).as_slice(),
            )
            .unwrap()
        };
        let read = |value: Value| {
            read_first_shard::<f32>(client, &ValueProjection::<ArrayType>::into_projected(value).unwrap())
        };

        // XLA's elementary functions may differ from the host ones in the last bit.
        let assert_close = |actual: Vec<f32>, expected: Vec<f32>| {
            assert_eq!(actual.len(), expected.len());
            assert!(
                actual.iter().zip(&expected).all(|(actual, expected)| (actual - expected).abs() < 1e-6),
                "expected {expected:?} but got {actual:?}",
            );
        };

        // `x ↦ sin(x · w)` closes over the runtime array `w`, which every trace of its body imports as a session
        // constant through `ThroughSession`. The constant is not differentiated, so the gradient is `cos(x · w) w`.
        let x = [0.1f32, 0.2, 0.3];
        let w = [2.0f32, -1.0, 0.5];
        let dot = x.iter().zip(&w).map(|(x, w)| x * w).sum::<f32>();
        let gradient = w.iter().map(|w| dot.cos() * w).collect::<Vec<_>>();
        let weights = array(&vector_type, &w);
        let function = rematerialize(|x: Body| {
            let w = ImportingContext::<Session, ThroughSession>::import(x.context(), Value::Array(weights.clone()))?;
            let x = ValueProjection::<ArrayType>::into_projected(x)?;
            let w = ValueProjection::<ArrayType>::into_projected(w)?;
            Ok(x.dot(&w, &DotDimensionNumbers::new(vec![0], vec![0], vec![], vec![]))?.sin()?.into_value())
        });

        // Eager calls and eager differentiation resolve the session constant on the session.
        assert_close(read(function.call(Value::Array(array(&vector_type, &x))).unwrap()), vec![dot.sin()]);
        let (value, eager_gradient) = session
            .differentiate_at(Value::Array(array(&vector_type, &x)))
            .value_and_gradient(|x| function.call(x))
            .unwrap();
        assert_close(read(value), vec![dot.sin()]);
        assert_close(read(eager_gradient), gradient.clone());

        // A compiled pullback receives the session constant as a hidden input of its executable.
        let compiled: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> = compile(
            |(x, cotangent)| {
                let x = x.into_value();
                let context = x.context().clone();
                let (output, pullback) = context.differentiate_at(x).vjp(|x| function.call(x)).unwrap();
                let gradient = pullback.apply_materialized(cotangent.into_value()).unwrap();
                (
                    ValueProjection::<ArrayType>::into_projected(output).unwrap(),
                    ValueProjection::<ArrayType>::into_projected(gradient).unwrap(),
                )
            },
            (vector_type.clone(), scalar_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let (output, compiled_gradient) = compiled
            .executable()
            .execute(&session, (array(&vector_type, &x), array(&scalar_type, &[2.0])))
            .unwrap();
        assert_close(read_first_shard::<f32>(client, &output), vec![dot.sin()]);
        assert_close(
            read_first_shard::<f32>(client, &compiled_gradient),
            gradient.iter().map(|gradient| 2.0 * gradient).collect(),
        );
    }

    #[test]
    fn test_rematerialize_operation_lower_rejects_malformed_instructions() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let scalar_type = ArrayType::scalar(DataType::F64);
        let tensor_type = scalar_type.lower(&context, location)?;
        let block = context.block(&[(tensor_type, location)]);
        let operation = RematerializeOperation::<Type>::new(ResidualPolicyReference::new(NothingSavable));

        // The plain array family cannot carry the body region.
        let mut lowering_context = LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location)
            .with_regions(Vec::<FlatProgram<Session>>::new());
        assert!(matches!(
            RematerializeOperation::<ArrayType>::new(ResidualPolicyReference::new(NothingSavable))
                .lower(&mut lowering_context, &[], &[], &[]),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if *message == "higher-order operation must be stored directly in the enclosing backend operation \
                        family",
            ),
        ));

        // An array IR call needs exactly its body region.
        assert!(matches!(
            operation.lower(&mut lowering_context, &[], &[], &[]),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == "rematerialize" && reason == "`rematerialize` expected 1 attached region but got 0",
        ));

        // A differentiated call checks its arity before emitting a barrier into the enclosing block.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(scalar_type.clone().into());
        let body = builder.build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])?;
        let mut lowering_context = lowering_context.with_regions(vec![body]);
        let input = block.argument(0)?.as_ref();
        let input_types = [Type::Array(scalar_type.clone()), Type::Array(scalar_type)];
        assert!(matches!(
            operation.with_differentiated(true).lower(
                &mut lowering_context,
                &[input, input],
                &input_types,
                &input_types[..1],
            ),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidInputCount { expected: 1, actual: 2 }),
            ),
        ));
        assert!(block.is_empty());
        Ok(())
    }

    #[test]
    fn test_rematerialize_operation_lower_rejects_capture_constants_in_its_body() -> Result<(), Error> {
        // Rematerialized bodies are traced through contexts with fresh roots and can therefore never legally reference
        // the enclosing function's captures. A capture constant smuggled into such a body must fail loudly instead of
        // silently resolving against the enclosing function's capture prefix, which would alias whichever captured
        // value happens to occupy the referenced slot.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone().into());
            let captured =
                builder.add_constant(Constant::Captured(CaptureReference::new(0, Type::Array(scalar_type.clone()))));
            let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, captured], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let body = builder.import_region(body.entry_region_ref());
        let input = builder.add_input(scalar_type.clone().into());
        let output = builder.add_instruction(
            Operation::Rematerialize(RematerializeOperation::new(ResidualPolicyReference::new(NothingSavable))),
            vec![body],
            vec![input],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;

        // The enclosing function's capture prefix has a matching slot #0, which the body must not resolve against.
        let result = program.to_rendered_mlir(
            "main",
            &ProgramLoweringOptions::new()
                .without_pruning()
                .with_capture_types(vec![scalar_type.clone()])
                .with_input_types(&scalar_type)
                .with_output_types(&scalar_type)
                .without_boundary_shardings(),
        );
        assert!(matches!(result, Err(Error::Lowering(LoweringError::MissingCapturedConstant { index: 0 }))));
        Ok(())
    }

    #[test]
    fn test_rematerialize_operation_lower_inlines_body_effects_on_the_enclosing_token_chain() -> Result<(), Error> {
        // The differentiated call selects the printed value. Its barrier must also thread both live token chains,
        // including the one for assertions on the unselected predicate.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let predicate_type = ArrayType::scalar(DataType::Boolean);
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone().into());
            let predicate = builder.add_input(predicate_type.clone().into());
            builder.add_instruction(AssertOperation::<Type>::new("body"), Vec::new(), vec![predicate], None)?;
            let output =
                builder.add_instruction(PrintOperation::<ArrayType>::new("body"), Vec::new(), vec![input], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let body = builder.import_region(body.entry_region_ref());
        let input = builder.add_input(scalar_type.into());
        let predicate = builder.add_input(predicate_type.into());
        builder.add_instruction(AssertOperation::<Type>::new("before"), Vec::new(), vec![predicate], None)?;
        let before =
            builder.add_instruction(PrintOperation::<ArrayType>::new("before"), Vec::new(), vec![input], None)?[0];
        let rematerialized = builder.add_instruction(
            Operation::Rematerialize(
                RematerializeOperation::new(ResidualPolicyReference::new(NothingSavable))
                    .with_differentiated(true)
                    .with_optimization_barrier(RematerializationOptimizationBarrier::Inputs(vec![true, false])),
            ),
            vec![body],
            vec![before, predicate],
            None,
        )?[0];
        builder.add_instruction(AssertOperation::<Type>::new("after"), Vec::new(), vec![predicate], None)?;
        let output = builder.add_instruction(
            PrintOperation::<ArrayType>::new("after"),
            Vec::new(),
            vec![rematerialized],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        let stablehlo = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;

        assert_eq!(
            stablehlo,
            indoc! {"
                module {
                  func.func @main(%arg0: tensor<f64>, %arg1: tensor<i1>) -> tensor<f64> {
                    %0 = stablehlo.after_all  : !stablehlo.token
                    %1 = stablehlo.custom_call @ryft.assert(%arg1, %0) {api_version = 4 : i32, backend_config = {kind \
                        = \"generic\", label_count = 0 : i64, message = \"before\"}, has_side_effect = true} : \
                        (tensor<i1>, !stablehlo.token) -> !stablehlo.token
                    %2 = stablehlo.after_all  : !stablehlo.token
                    %3 = stablehlo.custom_call @ryft.print(%arg0, %2) {api_version = 4 : i32, backend_config = {label \
                        = \"before\"}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>, dense<> : \
                        tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<f64>, \
                        !stablehlo.token) -> !stablehlo.token
                    %4:3 = stablehlo.optimization_barrier %arg0, %1, %3 : tensor<f64>, !stablehlo.token, \
                        !stablehlo.token
                    %5 = stablehlo.custom_call @ryft.assert(%arg1, %4#1) {api_version = 4 : i32, backend_config = \
                        {kind = \"generic\", label_count = 0 : i64, message = \"body\"}, has_side_effect = true} : \
                        (tensor<i1>, !stablehlo.token) -> !stablehlo.token
                    %6 = stablehlo.custom_call @ryft.print(%4#0, %4#2) {api_version = 4 : i32, backend_config = {label \
                        = \"body\"}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>, dense<> : \
                        tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<f64>, \
                        !stablehlo.token) -> !stablehlo.token
                    %7 = stablehlo.custom_call @ryft.assert(%arg1, %5) {api_version = 4 : i32, backend_config = {kind \
                        = \"generic\", label_count = 0 : i64, message = \"after\"}, has_side_effect = true} : \
                        (tensor<i1>, !stablehlo.token) -> !stablehlo.token
                    %8 = stablehlo.custom_call @ryft.print(%4#0, %6) {api_version = 4 : i32, backend_config = {label = \
                        \"after\"}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>, dense<> : \
                        tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<f64>, \
                        !stablehlo.token) -> !stablehlo.token
                    return %4#0 : tensor<f64>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_rematerialize_operation_lower_preserves_pending_reductions_per_barrier_result() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("d", 2, MeshAxisType::Auto)?,
            MeshAxis::new("x", 2, MeshAxisType::Explicit)?,
        ])?;
        let replicated = Sharding::replicated(mesh, 1);
        let sum = replicated.clone().with_unreduced_axes(["x"])?;
        let max = sum.clone().with_unreduced_kind(UnreducedKind::Max)?;
        let lower = |shardings: [Sharding; 2]| -> Result<String, Error> {
            let types = [
                test_vector_type(4).with_sharding(shardings[0].without_auto_axes())?,
                test_vector_type(4).with_sharding(shardings[1].without_auto_axes())?,
            ];
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let [x, y] = types.clone().map(|r#type| builder.add_input(r#type.into()));
            let doubled = builder.add_instruction(AddOperation::new(), Vec::new(), vec![x, x], None)?[0];
            let body = builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![doubled, y],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )?;

            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let body = builder.import_region(body.entry_region_ref());
            let inputs = types.map(|r#type| builder.add_input(r#type.into())).to_vec();
            let operation =
                RematerializeOperation::new(ResidualPolicyReference::new(NothingSavable)).with_differentiated(true);
            let outputs =
                builder.add_instruction(Operation::Rematerialize(operation), vec![body], inputs, None)?.to_vec();
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])?;
            program.to_rendered_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .without_pruning()
                    .with_input_shardings(shardings.to_vec())
                    .with_output_shardings(shardings.to_vec()),
            )
        };

        // The addition consumes the replicated result directly. The second result alone carries the pending sum
        // over x and retains the split over d that only its input sharding records.
        let split_sum = sum.with_dimensions(vec![ShardingDimension::sharded(["d"])])?;
        assert_eq!(
            lower([replicated, split_sum])?,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["d"=2, "x"=2]>
                  func.func @main(%arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], replicated={"x"}>}, %arg1: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"d"}], unreduced={"x"}>}) -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}], replicated={"x"}>}, tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"d"}], unreduced={"x"}>}) {
                    %0 = sdy.sharding_constraint %arg1 <@mesh, [{"d"}], unreduced={"x"}> : tensor<4xf32>
                    %1:2 = stablehlo.optimization_barrier %arg0, %0 : tensor<4xf32>, tensor<4xf32>
                    %2 = stablehlo.add %1#0, %1#0 : tensor<4xf32>
                    %3 = sdy.sharding_constraint %1#1 <@mesh, [{"d"}], unreduced={"x"}> : tensor<4xf32>
                    return %2, %3 : tensor<4xf32>, tensor<4xf32>
                  }
                }
            "#},
        );
        assert!(matches!(
            lower([sum, max]),
            Err(Error::Lowering(LoweringError::UnsupportedOperation { operation, reason }))
                if operation == "stablehlo.optimization_barrier"
                    && reason == "Shardy cannot represent pending reductions of different kinds `sum` and `max` on \
                                  the results of one optimization barrier",
        ));
        Ok(())
    }

    #[test]
    fn test_rematerialize_operation_lower_keeps_pending_reductions_off_effect_tokens() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit)?])?;
        let sum = Sharding::replicated(mesh, 0).with_unreduced_axes(["x"])?;
        let max = sum.clone().with_unreduced_kind(UnreducedKind::Max)?;
        let sum_type = ArrayType::scalar(DataType::F32).with_sharding(sum)?;
        let max_type = ArrayType::scalar(DataType::F32).with_sharding(max)?;
        let rematerialize = RematerializeOperation::new(ResidualPolicyReference::new(NothingSavable));

        // The nested barrier must order the print of the max after the print of the sum. Only its tensor result
        // carries the pending max.
        let mut inner = ProgramBuilder::<Constant, Operation>::new();
        let max = inner.add_input(max_type.clone().into());
        let printed_max =
            inner.add_instruction(PrintOperation::<ArrayType>::new("max"), Vec::new(), vec![max], None)?[0];
        let inner =
            inner.build::<Vec<Constant>, Vec<Constant>>(vec![printed_max], vec![Placeholder], vec![Placeholder])?;
        let mut body = ProgramBuilder::<Constant, Operation>::new();
        let inner = body.import_region(inner.entry_region_ref());
        let sum = body.add_input(sum_type.clone().into());
        let max = body.add_input(max_type.clone().into());
        body.add_instruction(PrintOperation::<ArrayType>::new("sum"), Vec::new(), vec![sum], None)?;
        let output = body.add_instruction(
            Operation::Rematerialize(rematerialize.clone().with_differentiated(true)),
            vec![inner],
            vec![max],
            None,
        )?[0];
        let body = body.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let body = builder.import_region(body.entry_region_ref());
        let inputs = [sum_type, max_type].map(|r#type| builder.add_input(r#type.into())).to_vec();
        let output = builder.add_instruction(Operation::Rematerialize(rematerialize), vec![body], inputs, None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        let lowered = program.to_rendered_mlir("main", &ProgramLoweringOptions::new().without_pruning())?;
        assert_eq!(
            lowered,
            indoc! {"
                module {
                  sdy.mesh @mesh = <[\"x\"=2]>
                  func.func @main(%arg0: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, [], unreduced={\"x\"}>}, \
                      %arg1: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, [], unreduced=max{\"x\"}>}) -> \
                      (tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, [], unreduced=max{\"x\"}>}) {
                    %0 = stablehlo.after_all  : !stablehlo.token
                    %1 = stablehlo.iota dim = 0 : tensor<2xi64>
                    %2 = sdy.manual_computation(%arg0, %0, %1) in_shardings=[<@mesh, []>, <@mesh, []>, <@mesh, \
                        [{\"x\"}]>] out_shardings=[<@mesh, []>] manual_axes={\"x\"} (%arg2: tensor<f32>, %arg3: \
                        !stablehlo.token, %arg4: tensor<1xi64>) {
                      %c = stablehlo.constant dense<0> : tensor<1xi64>
                      %8 = stablehlo.compare EQ, %arg4, %c, SIGNED : (tensor<1xi64>, tensor<1xi64>) -> tensor<1xi1>
                      %9 = stablehlo.reshape %8 : (tensor<1xi1>) -> tensor<i1>
                      %10 = \"stablehlo.if\"(%9) ({
                        %11 = stablehlo.custom_call @ryft.print(%arg2, %arg3) {api_version = 4 : i32, backend_config \
                            = {label = \"sum\"}, has_side_effect = true, operand_layouts = [dense<> : \
                            tensor<0xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : \
                            tensor<0xindex>]} : (tensor<f32>, !stablehlo.token) -> !stablehlo.token
                        stablehlo.return %11 : !stablehlo.token
                      }, {
                        %11 = stablehlo.after_all %arg3 : !stablehlo.token
                        stablehlo.return %11 : !stablehlo.token
                      }) : (tensor<i1>) -> !stablehlo.token
                      sdy.return %10 : !stablehlo.token
                    } : (tensor<f32>, !stablehlo.token, tensor<2xi64>) -> !stablehlo.token
                    %3 = sdy.sharding_constraint %arg0 <@mesh, [], unreduced={\"x\"}> : tensor<f32>
                    %4:2 = stablehlo.optimization_barrier %arg1, %2 : tensor<f32>, !stablehlo.token
                    %5 = stablehlo.iota dim = 0 : tensor<2xi64>
                    %6 = sdy.manual_computation(%4#0, %4#1, %5) in_shardings=[<@mesh, []>, <@mesh, []>, <@mesh, \
                        [{\"x\"}]>] out_shardings=[<@mesh, []>] manual_axes={\"x\"} (%arg2: tensor<f32>, %arg3: \
                        !stablehlo.token, %arg4: tensor<1xi64>) {
                      %c = stablehlo.constant dense<0> : tensor<1xi64>
                      %8 = stablehlo.compare EQ, %arg4, %c, SIGNED : (tensor<1xi64>, tensor<1xi64>) -> tensor<1xi1>
                      %9 = stablehlo.reshape %8 : (tensor<1xi1>) -> tensor<i1>
                      %10 = \"stablehlo.if\"(%9) ({
                        %11 = stablehlo.custom_call @ryft.print(%arg2, %arg3) {api_version = 4 : i32, backend_config \
                            = {label = \"max\"}, has_side_effect = true, operand_layouts = [dense<> : \
                            tensor<0xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : \
                            tensor<0xindex>]} : (tensor<f32>, !stablehlo.token) -> !stablehlo.token
                        stablehlo.return %11 : !stablehlo.token
                      }, {
                        %11 = stablehlo.after_all %arg3 : !stablehlo.token
                        stablehlo.return %11 : !stablehlo.token
                      }) : (tensor<i1>) -> !stablehlo.token
                      sdy.return %10 : !stablehlo.token
                    } : (tensor<f32>, !stablehlo.token, tensor<2xi64>) -> !stablehlo.token
                    %7 = sdy.sharding_constraint %4#0 <@mesh, [], unreduced=max{\"x\"}> : tensor<f32>
                    return %7 : tensor<f32>
                  }
                }
            "},
        );
        Ok(())
    }

    #[test]
    fn test_rematerialize_operation_lower_gradient_with_an_input_barrier_on_its_recomputation() -> Result<(), Error> {
        // `jit(grad(rematerialize(x ↦ sin(x²))))` saves only `x`, so the backward computation recomputes `cos(x²)`
        // inside the differentiated call. Its optimization barrier, which is placed on the inputs of that call unless
        // it is disabled, keeps XLA from reusing the forward computation instead. When the barrier selects no input of
        // the function, it still covers the cotangent that the backward computation receives.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let lower = |optimization_barrier: RematerializationOptimizationBarrier| -> Result<String, Error> {
            let function = rematerialize(|x: Tracer| -> Result<Tracer, ProgramError> {
                let context = x.context();
                let square =
                    context.bind(ArrayOperation::Mul(MulOperation::new()), Vec::new(), &[x.clone(), x.clone()])?;
                Ok(context.bind(ArrayOperation::Sin(SinOperation::new()), Vec::new(), &square)?.remove(0))
            })
            .with_optimization_barrier(optimization_barrier);
            let (_, program) = DomainTracingContext::<Session>::trace(
                |x: Tracer| Ok(differentiate_at(x).gradient(|x| function.call(x))?),
                Type::from(scalar_type.clone()),
            )?;
            program.to_rendered_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .without_pruning()
                    .with_input_types(&scalar_type)
                    .with_output_types(&scalar_type),
            )
        };
        assert_eq!(
            lower(RematerializationOptimizationBarrier::All)?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f64>) -> tensor<f64> {
                    %0 = stablehlo.multiply %arg0, %arg0 : tensor<f64>
                    %1 = stablehlo.sine %0 : tensor<f64>
                    %cst = stablehlo.constant dense<2.2250738585072014E-308> : tensor<f64>
                    %2 = stablehlo.abs %0 : tensor<f64>
                    %3 = stablehlo.compare LT, %2, %cst, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                    %4 = stablehlo.select %3, %0, %1 : tensor<i1>, tensor<f64>
                    %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                    %5:2 = stablehlo.optimization_barrier %cst_0, %arg0 : tensor<f64>, tensor<f64>
                    %6 = stablehlo.multiply %5#1, %5#1 : tensor<f64>
                    %7 = stablehlo.cosine %6 : tensor<f64>
                    %8 = stablehlo.multiply %7, %5#0 : tensor<f64>
                    %9 = stablehlo.multiply %5#1, %8 : tensor<f64>
                    %10 = stablehlo.multiply %5#1, %8 : tensor<f64>
                    %11 = stablehlo.add %9, %10 : tensor<f64>
                    return %11 : tensor<f64>
                  }
                }
            "#},
        );
        assert_eq!(
            lower(RematerializationOptimizationBarrier::Inputs(vec![false]))?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f64>) -> tensor<f64> {
                    %0 = stablehlo.multiply %arg0, %arg0 : tensor<f64>
                    %1 = stablehlo.sine %0 : tensor<f64>
                    %cst = stablehlo.constant dense<2.2250738585072014E-308> : tensor<f64>
                    %2 = stablehlo.abs %0 : tensor<f64>
                    %3 = stablehlo.compare LT, %2, %cst, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                    %4 = stablehlo.select %3, %0, %1 : tensor<i1>, tensor<f64>
                    %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                    %5 = stablehlo.optimization_barrier %cst_0 : tensor<f64>
                    %6 = stablehlo.multiply %arg0, %arg0 : tensor<f64>
                    %7 = stablehlo.cosine %6 : tensor<f64>
                    %8 = stablehlo.multiply %7, %5 : tensor<f64>
                    %9 = stablehlo.multiply %arg0, %8 : tensor<f64>
                    %10 = stablehlo.multiply %arg0, %8 : tensor<f64>
                    %11 = stablehlo.add %9, %10 : tensor<f64>
                    return %11 : tensor<f64>
                  }
                }
            "#},
        );
        assert_eq!(
            lower(RematerializationOptimizationBarrier::None)?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f64>) -> tensor<f64> {
                    %0 = stablehlo.multiply %arg0, %arg0 : tensor<f64>
                    %1 = stablehlo.sine %0 : tensor<f64>
                    %cst = stablehlo.constant dense<2.2250738585072014E-308> : tensor<f64>
                    %2 = stablehlo.abs %0 : tensor<f64>
                    %3 = stablehlo.compare LT, %2, %cst, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                    %4 = stablehlo.select %3, %0, %1 : tensor<i1>, tensor<f64>
                    %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                    %5 = stablehlo.multiply %arg0, %arg0 : tensor<f64>
                    %6 = stablehlo.cosine %5 : tensor<f64>
                    %7 = stablehlo.multiply %6, %cst_0 : tensor<f64>
                    %8 = stablehlo.multiply %arg0, %7 : tensor<f64>
                    %9 = stablehlo.multiply %arg0, %7 : tensor<f64>
                    %10 = stablehlo.add %8, %9 : tensor<f64>
                    return %10 : tensor<f64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_rematerialize_operation_lower_higher_order_derivatives_with_their_input_barriers() -> Result<(), Error> {
        // Differentiating the staged gradient of `rematerialize(x ↦ sin(x²))` again, in forward mode (i.e., a
        // forward over reverse Hessian-vector product) or in reverse mode (i.e., the gradient of the gradient), keeps
        // differentiated calls, whose recomputations therefore stay behind optimization barriers.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let function = rematerialize(|x: Tracer| -> Result<Tracer, ProgramError> {
            let context = x.context();
            let square = context.bind(ArrayOperation::Mul(MulOperation::new()), Vec::new(), &[x.clone(), x.clone()])?;
            Ok(context.bind(ArrayOperation::Sin(SinOperation::new()), Vec::new(), &square)?.remove(0))
        });
        let (_, gradient) = DomainTracingContext::<Session>::trace(
            |x: Tracer| Ok(differentiate_at(x).gradient(|x| function.call(x))?),
            Type::from(scalar_type.clone()),
        )?;
        let gradient = gradient.into_flat_program();
        let lower = |program: &FlatProgram<Session>| -> Result<String, Error> {
            let array_types = |types: Vec<Type>| {
                types
                    .iter()
                    .map(|r#type| <&ArrayType>::try_from(r#type).cloned().map_err(ProgramError::from))
                    .collect::<Result<Vec<_>, _>>()
            };
            let input_types = array_types(program.input_types().into_owned())?;
            let output_types = array_types(program.output_types().into_owned())?;
            program.to_rendered_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .without_pruning()
                    .with_input_types(&input_types)
                    .with_output_types(&output_types),
            )
        };
        assert_eq!(
            lower(&gradient.jvp()?)?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f64>, %arg1: tensor<f64>) -> (tensor<f64>, tensor<f64>) {
                    %0 = stablehlo.multiply %arg0, %arg0 : tensor<f64>
                    %1 = stablehlo.multiply %arg0, %arg1 : tensor<f64>
                    %2 = stablehlo.multiply %arg0, %arg1 : tensor<f64>
                    %3 = stablehlo.add %1, %2 : tensor<f64>
                    %4 = stablehlo.sine %0 : tensor<f64>
                    %cst = stablehlo.constant dense<2.2250738585072014E-308> : tensor<f64>
                    %5 = stablehlo.abs %0 : tensor<f64>
                    %6 = stablehlo.compare LT, %5, %cst, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                    %7 = stablehlo.select %6, %0, %4 : tensor<i1>, tensor<f64>
                    %8 = stablehlo.cosine %0 : tensor<f64>
                    %9 = stablehlo.multiply %8, %3 : tensor<f64>
                    %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                    %10:3 = stablehlo.optimization_barrier %cst_0, %arg0, %arg1 : tensor<f64>, tensor<f64>, tensor<f64>
                    %11 = stablehlo.multiply %10#1, %10#1 : tensor<f64>
                    %12 = stablehlo.multiply %10#1, %10#2 : tensor<f64>
                    %13 = stablehlo.multiply %10#1, %10#2 : tensor<f64>
                    %14 = stablehlo.add %12, %13 : tensor<f64>
                    %15 = stablehlo.cosine %11 : tensor<f64>
                    %16 = stablehlo.sine %11 : tensor<f64>
                    %cst_1 = stablehlo.constant dense<2.2250738585072014E-308> : tensor<f64>
                    %17 = stablehlo.abs %11 : tensor<f64>
                    %18 = stablehlo.compare LT, %17, %cst_1, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                    %19 = stablehlo.select %18, %11, %16 : tensor<i1>, tensor<f64>
                    %20 = stablehlo.multiply %19, %14 : tensor<f64>
                    %21 = stablehlo.negate %20 : tensor<f64>
                    %22 = stablehlo.multiply %15, %10#0 : tensor<f64>
                    %23 = stablehlo.multiply %10#0, %21 : tensor<f64>
                    %24 = stablehlo.multiply %10#1, %22 : tensor<f64>
                    %25 = stablehlo.multiply %22, %10#2 : tensor<f64>
                    %26 = stablehlo.multiply %10#1, %23 : tensor<f64>
                    %27 = stablehlo.add %25, %26 : tensor<f64>
                    %28 = stablehlo.multiply %10#1, %22 : tensor<f64>
                    %29 = stablehlo.multiply %22, %10#2 : tensor<f64>
                    %30 = stablehlo.multiply %10#1, %23 : tensor<f64>
                    %31 = stablehlo.add %29, %30 : tensor<f64>
                    %32 = stablehlo.add %24, %28 : tensor<f64>
                    %33 = stablehlo.add %27, %31 : tensor<f64>
                    return %32, %33 : tensor<f64>, tensor<f64>
                  }
                }
            "#},
        );
        assert_eq!(
            lower(&gradient.linearize()?.pullback()?.into_program())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f64>, %arg1: tensor<f64>, %arg2: tensor<f64>, %arg3: tensor<f64>) -> tensor<f64> {
                    %0:3 = stablehlo.optimization_barrier %arg0, %arg1, %arg3 : tensor<f64>, tensor<f64>, tensor<f64>
                    %1 = stablehlo.multiply %0#1, %0#0 : tensor<f64>
                    %2 = stablehlo.multiply %0#1, %0#1 : tensor<f64>
                    %3 = stablehlo.cosine %2 : tensor<f64>
                    %4 = stablehlo.multiply %3, %0#2 : tensor<f64>
                    %5 = stablehlo.multiply %4, %0#0 : tensor<f64>
                    %6 = stablehlo.multiply %0#1, %0#0 : tensor<f64>
                    %7 = stablehlo.add %1, %6 : tensor<f64>
                    %8 = stablehlo.multiply %0#2, %7 : tensor<f64>
                    %9 = stablehlo.negate %8 : tensor<f64>
                    %10 = stablehlo.sine %2 : tensor<f64>
                    %cst = stablehlo.constant dense<2.2250738585072014E-308> : tensor<f64>
                    %11 = stablehlo.abs %2 : tensor<f64>
                    %12 = stablehlo.compare LT, %11, %cst, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                    %13 = stablehlo.select %12, %2, %10 : tensor<i1>, tensor<f64>
                    %14 = stablehlo.multiply %13, %9 : tensor<f64>
                    %15 = stablehlo.multiply %0#1, %14 : tensor<f64>
                    %16 = stablehlo.add %5, %15 : tensor<f64>
                    %17 = stablehlo.multiply %0#1, %14 : tensor<f64>
                    %18 = stablehlo.add %16, %17 : tensor<f64>
                    %19 = stablehlo.multiply %4, %0#0 : tensor<f64>
                    %20 = stablehlo.add %18, %19 : tensor<f64>
                    return %20 : tensor<f64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_rematerialize_operation_lower_gradient_with_rounded_bf16_residuals() -> Result<(), Error> {
        // Saving everything for `x ↦ sin(x)²` over `bf16` saves `sin(x)`, which the forward computation also squares.
        // It is rounded to `bf16` right after it is computed, so that XLA cannot use a more precise value for the
        // forward computation than the one that the backward computation receives.
        let scalar_type = ArrayType::scalar(DataType::BF16);
        let function = rematerialize(|x: Tracer| -> Result<Tracer, ProgramError> {
            let context = x.context().clone();
            let sine = context.bind(ArrayOperation::Sin(SinOperation::new()), Vec::new(), &[x])?.remove(0);
            Ok(context.bind(ArrayOperation::Mul(MulOperation::new()), Vec::new(), &[sine.clone(), sine])?.remove(0))
        })
        .with_policy(EverythingSavable);
        let (_, gradient) = DomainTracingContext::<Session>::trace(
            |x: Tracer| Ok(differentiate_at(x).gradient(|x| function.call(x))?),
            Type::from(scalar_type.clone()),
        )?;
        assert_eq!(
            gradient.to_rendered_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .without_pruning()
                    .with_input_types(&scalar_type)
                    .with_output_types(&scalar_type),
            )?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<bf16>) -> tensor<bf16> {
                    %0 = stablehlo.convert %arg0 : (tensor<bf16>) -> tensor<f32>
                    %1 = stablehlo.sine %0 : tensor<f32>
                    %2 = stablehlo.convert %1 : (tensor<f32>) -> tensor<bf16>
                    %cst = stablehlo.constant dense<1.175490e-38> : tensor<bf16>
                    %3 = stablehlo.abs %arg0 : tensor<bf16>
                    %4 = stablehlo.compare LT, %3, %cst, FLOAT : (tensor<bf16>, tensor<bf16>) -> tensor<i1>
                    %5 = stablehlo.select %4, %arg0, %2 : tensor<i1>, tensor<bf16>
                    %6 = stablehlo.reduce_precision %5, format = e8m7 : tensor<bf16>
                    %7 = stablehlo.convert %6 : (tensor<bf16>) -> tensor<f32>
                    %8 = stablehlo.convert %6 : (tensor<bf16>) -> tensor<f32>
                    %9 = stablehlo.multiply %7, %8 : tensor<f32>
                    %10 = stablehlo.convert %9 : (tensor<f32>) -> tensor<bf16>
                    %11 = stablehlo.convert %arg0 : (tensor<bf16>) -> tensor<f32>
                    %12 = stablehlo.cosine %11 : tensor<f32>
                    %13 = stablehlo.convert %12 : (tensor<f32>) -> tensor<bf16>
                    %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<bf16>
                    %14:3 = stablehlo.optimization_barrier %cst_0, %13, %6 : tensor<bf16>, tensor<bf16>, tensor<bf16>
                    %15 = stablehlo.convert %14#2 : (tensor<bf16>) -> tensor<f32>
                    %16 = stablehlo.convert %14#0 : (tensor<bf16>) -> tensor<f32>
                    %17 = stablehlo.multiply %15, %16 : tensor<f32>
                    %18 = stablehlo.convert %17 : (tensor<f32>) -> tensor<bf16>
                    %19 = stablehlo.convert %14#2 : (tensor<bf16>) -> tensor<f32>
                    %20 = stablehlo.convert %14#0 : (tensor<bf16>) -> tensor<f32>
                    %21 = stablehlo.multiply %19, %20 : tensor<f32>
                    %22 = stablehlo.convert %21 : (tensor<f32>) -> tensor<bf16>
                    %23 = stablehlo.convert %18 : (tensor<bf16>) -> tensor<f32>
                    %24 = stablehlo.convert %22 : (tensor<bf16>) -> tensor<f32>
                    %25 = stablehlo.add %23, %24 : tensor<f32>
                    %26 = stablehlo.convert %25 : (tensor<f32>) -> tensor<bf16>
                    %27 = stablehlo.convert %14#1 : (tensor<bf16>) -> tensor<f32>
                    %28 = stablehlo.convert %26 : (tensor<bf16>) -> tensor<f32>
                    %29 = stablehlo.multiply %27, %28 : tensor<f32>
                    %30 = stablehlo.convert %29 : (tensor<f32>) -> tensor<bf16>
                    return %30 : tensor<bf16>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_rematerialize_operation_lower_gradient_with_residuals_rounded_by_custom_storage() {
        /// [`ResidualStorage`] that stores a residual of shape `[8]` with shape `[8, 1]` and restores it by reshaping
        /// it back, which reproduces the stored value exactly.
        #[derive(Clone, Debug)]
        struct ReshapeStorage;

        impl ResidualStorage<Type> for ReshapeStorage {
            fn name(&self) -> String {
                "reshape".to_owned()
            }

            fn store_payloads(&self, residual_type: &Type) -> Result<Vec<ErasedOperation>, ResidualPolicyError> {
                let _ = residual_type;
                Ok(vec![ErasedOperation::new(ReshapeOperation::new(vec![8], vec![8, 1]))])
            }

            fn restore_payloads(
                &self,
                stored_type: &Type,
                residual_type: &Type,
            ) -> Result<Vec<ErasedOperation>, ResidualPolicyError> {
                let _ = (stored_type, residual_type);
                Ok(vec![ErasedOperation::new(ReshapeOperation::new(vec![8, 1], vec![8]))])
            }
        }

        /// [`ResidualPolicy`] that saves the value tagged `y` through a [`ReshapeStorage`] and recomputes everything
        /// else.
        #[derive(Clone)]
        struct SaveTaggedThroughReshape;

        impl ResidualPolicy<Type> for SaveTaggedThroughReshape {
            type Storage = ReshapeStorage;

            fn name(&self) -> &str {
                "save_tagged_through_reshape"
            }

            fn classify(
                &self,
                candidate: &ResidualCandidate<'_, Type>,
            ) -> Result<ResidualDecision<ReshapeStorage>, ResidualRejection> {
                let saved = candidate
                    .producers()
                    .iter()
                    .any(|producer| producer.payload::<TagOperation<ArrayType>>().is_some_and(|tag| tag.key() == "y"));
                Ok(if saved { ResidualDecision::SaveWith(ReshapeStorage) } else { ResidualDecision::Recompute })
            }
        }

        // `(x, s) ↦ f32(y) · s` with `y = tag(bf16(x) · bf16(x), "y")` and `x` excluded from differentiation saves `y`
        // through a `ReshapeStorage`, while the forward computation also converts `y` to `f32`. XLA may compute `y` in
        // `f32`, so `y` must be rounded to `bf16` before it is stored. With `s` and the seed set to one, the forward
        // output is the value of `y` that the forward computation uses, and the gradient with respect to `s` is the
        // value of `y` that the backward computation restores, so the two must agree bit for bit. Three of the squares
        // below are not representable in `bf16`.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 8);
        let array = |values: &[f32]| {
            Array::from_host_buffer(
                &session,
                vector_type.clone(),
                mesh.clone(),
                None,
                values_to_bytes::<f32>(values).as_slice(),
            )
            .unwrap()
        };
        let function = rematerialize(|(x, s): (Body, Body)| {
            let x = ValueProjection::<ArrayType>::into_projected(x)?
                .stop_gradient()?
                .convert_element_type(DataType::BF16)?;
            let y = x.mul(&x)?.tag("y")?.convert_element_type(DataType::F32)?;
            Ok(y.mul(&ValueProjection::<ArrayType>::into_projected(s)?)?.into_value())
        })
        .with_policy(SaveTaggedThroughReshape);
        let outer: CompiledFunction<(ArrayType, ArrayType, ArrayType), (ArrayType, ArrayType)> = compile(
            |(x, s, seed)| {
                let x = x.into_value();
                let context = x.context().clone();
                let (output, pullback) =
                    context.differentiate_at((x, s.into_value())).vjp(|(x, s)| function.call((x, s))).unwrap();
                let (_, s_gradient) = pullback.apply_materialized(seed.into_value()).unwrap();
                (
                    ValueProjection::<ArrayType>::into_projected(output).unwrap(),
                    ValueProjection::<ArrayType>::into_projected(s_gradient).unwrap(),
                )
            },
            (vector_type.clone(), vector_type.clone(), vector_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let ones = [1f32; 8];
        let (output, s_gradient) = outer
            .executable()
            .execute(
                &session,
                (array(&[1.0078125, 1.125, 1.375, 1.1015625, 3.25, 2.75, 1.5, 1.0625]), array(&ones), array(&ones)),
            )
            .unwrap();
        let bits = |values: Vec<f32>| values.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let expected = bits(vec![1.015625, 1.265625, 1.890625, 1.2109375, 10.5625, 7.5625, 2.25, 1.125]);
        assert_eq!(bits(read_first_shard::<f32>(client, &output)), expected);
        assert_eq!(bits(read_first_shard::<f32>(client, &s_gradient)), expected);
    }

    #[test]
    fn test_rematerialize_operation_lower_gradient_with_offloaded_residuals() -> Result<(), Error> {
        // Offloading the value tagged `sine` of `x ↦ cos(tag(sin(x), "sine"))` to pinned host memory moves it to the
        // host once it is computed and back to the device right before the backward computation uses it.
        let scalar_type = ArrayType::scalar(DataType::F32);
        let function = rematerialize(|x: Tracer| -> Result<Tracer, ProgramError> {
            let context = x.context().clone();
            let sine = context.bind(ArrayOperation::Sin(SinOperation::new()), Vec::new(), &[x])?;
            let sine = context.bind(ArrayOperation::Tag(TagOperation::new("sine")), Vec::new(), &sine)?;
            Ok(context.bind(ArrayOperation::Cos(CosOperation::new()), Vec::new(), &sine)?.remove(0))
        })
        .with_policy(SaveAndOffloadOnlyTheseNames::new(
            Vec::<String>::new(),
            ["sine"],
            Memory::Host { pinned: true },
        )?);
        let (_, gradient) = DomainTracingContext::<Session>::trace(
            |x: Tracer| Ok(differentiate_at(x).gradient(|x| function.call(x))?),
            Type::from(scalar_type.clone()),
        )?;
        assert_eq!(
            gradient.to_rendered_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .without_pruning()
                    .with_input_types(&scalar_type)
                    .with_output_types(&scalar_type)
            )?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f32>) -> tensor<f32> {
                    %0 = stablehlo.sine %arg0 : tensor<f32>
                    %cst = stablehlo.constant dense<1.17549435E-38> : tensor<f32>
                    %1 = stablehlo.abs %arg0 : tensor<f32>
                    %2 = stablehlo.compare LT, %1, %cst, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                    %3 = stablehlo.select %2, %arg0, %0 : tensor<i1>, tensor<f32>
                    %4 = stablehlo.cosine %3 : tensor<f32>
                    %5 = stablehlo.custom_call @annotate_device_placement(%3) {backend_config = "", has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = "pinned_host"}} : (tensor<f32>) -> tensor<f32>
                    %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
                    %6:3 = stablehlo.optimization_barrier %cst_0, %arg0, %5 : tensor<f32>, tensor<f32>, tensor<f32>
                    %7 = stablehlo.negate %6#0 : tensor<f32>
                    %8 = stablehlo.custom_call @annotate_device_placement(%6#2) {backend_config = "", has_side_effect = true, mhlo.frontend_attributes = {_xla_buffer_placement = "device"}} : (tensor<f32>) -> tensor<f32>
                    %9 = stablehlo.sine %8 : tensor<f32>
                    %cst_1 = stablehlo.constant dense<1.17549435E-38> : tensor<f32>
                    %10 = stablehlo.abs %8 : tensor<f32>
                    %11 = stablehlo.compare LT, %10, %cst_1, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                    %12 = stablehlo.select %11, %8, %9 : tensor<i1>, tensor<f32>
                    %13 = stablehlo.multiply %12, %7 : tensor<f32>
                    %14 = stablehlo.cosine %6#1 : tensor<f32>
                    %15 = stablehlo.multiply %14, %13 : tensor<f32>
                    return %15 : tensor<f32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_stop_gradient_operation_lower() -> Result<(), Error> {
        // A gradient barrier is the identity by lowering time, so it forwards every input without emitting anything.
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let scalar_type = ArrayType::scalar(DataType::F32);
        let tensor_type = scalar_type.lower(&context, location)?;
        let block = context.block(&[(tensor_type, location), (tensor_type, location)]);
        let inputs = [block.as_ref().argument(0)?.as_ref(), block.as_ref().argument(1)?.as_ref()];
        let mut lowering_context = LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location)
            .with_regions(Vec::<FlatProgram<Session>>::new());
        let types = [scalar_type.clone(), scalar_type];
        assert_eq!(
            StopGradientOperation::<ArrayType>::new().lower(&mut lowering_context, &inputs, &types, &types)?,
            inputs.to_vec(),
        );
        assert!(block.as_ref().is_empty());
        Ok(())
    }

    #[test]
    fn test_stop_gradient_operation_lower_executes_as_the_identity() -> Result<(), Error> {
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let values = [0f32, 0.5, 1.0, 1.5];
        let other_values = [4f32, 3.0, 2.0, 1.0];
        let input = replicated_array(&session, &mesh, DataType::F32, &[4], &values_to_bytes(&values));
        let other_input = replicated_array(&session, &mesh, DataType::F32, &[4], &values_to_bytes(&other_values));
        let input_type = input.r#type().into_owned();

        let compiled = CompiledFunction::<ArrayType, ArrayType>::compile(
            |_, _, x| Ok(x.clone() * x.stop_gradient()?),
            Vec::new(),
            input_type.clone(),
            &session,
            CompilationOptions::new(mesh.clone()),
        )?;
        let output = compiled.executable().execute(&session, input.clone())?;
        assert_eq!(output.copy_to_host()?.elements::<f32>()?, [0f32, 0.25, 1.0, 2.25]);

        // Lowering preserves every output of one variadic barrier without materializing an MLIR operation.
        let variadic = CompiledFunction::<(ArrayType, ArrayType), (ArrayType, ArrayType)>::compile(
            |_, _, (first, second)| {
                let context = first.domain();
                let mut outputs = context.bind(StopGradientOperation::new(), Vec::new(), &[first, second])?;
                let second = outputs.remove(1);
                let first = outputs.remove(0);
                Ok((first, second))
            },
            Vec::new(),
            (input_type.clone(), input_type),
            &session,
            CompilationOptions::new(mesh),
        )?;
        let (first, second) = variadic.executable().execute(&session, (input, other_input))?;
        assert_eq!(first.copy_to_host()?.elements::<f32>()?, values);
        assert_eq!(second.copy_to_host()?.elements::<f32>()?, other_values);
        Ok(())
    }
}
