use std::hash::Hash;

use ryft_core::{
    ArrayType, COMPOSITE_OPERATION_NAME, COMPOSITE_TRANSPOSE_OPERATION_NAME, CompositeOperation,
    CompositeTransposeOperation, CustomRuleSource, DifferentiableType, Operation, Parameter, ProgramError, Typed,
};
use ryft_mlir::ValueRef;

use crate::lowering::programs::ProgramInlineLoweringExtension;
use crate::operations::calls::{NamedFunctionKey, lower_private_function_call, lower_shared_call};
use crate::{Error, LowerableOperation, LoweringContext, ProgramLoweringOperation, Type};

impl<V: Typed + Parameter, RegionOperation, S: CustomRuleSource<V, RegionOperation>> LowerableOperation
    for CompositeOperation<V, RegionOperation, S>
where
    V::Type: Eq + Hash + DifferentiableType + Into<Type>,
    Self: Operation<Type = V::Type>,
{
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Self::Type],
        output_types: &[Self::Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // A lowering rule that replaces a named composite call lowers it in place of this implementation (refer to
        // `ProgramLoweringOptions::with_named_composite_lowering_rule`). Any other named composite call lowers to a
        // call of the shared function that implements its body, if it has one, before falling back to inlining its
        // body.
        if let Some(key) = self.key() {
            let input_types = input_types.iter().cloned().map(Into::into).collect::<Vec<Type>>();
            let output_types = output_types.iter().cloned().map(Into::into).collect::<Vec<Type>>();

            // Calls whose key and boundary are shared by calls with another body have no function under that key and
            // boundary, so they find their shared function by their own body instead, as `NamedFunctionKey` explains.
            let (mut block, mlir_context, location) = (context.block(), context.mlir_context(), context.location());
            let named_key = NamedFunctionKey::new(key.clone(), input_types.clone(), output_types.clone());
            if let Some(function) = context.shared_function(&named_key) {
                let symbol = function.symbol();
                return lower_private_function_call(
                    symbol,
                    &output_types,
                    input_values,
                    &mut block,
                    mlir_context,
                    location,
                );
            }

            if let Some(primal) = context.regions().first()
                && let Some(outputs) = lower_shared_call(context, primal, 0, input_values)?
            {
                return Ok(outputs);
            }
        }

        let [_, ..] = context.regions() else {
            return Err(Error::from(ProgramError::MalformedProgram(format!(
                "`{COMPOSITE_OPERATION_NAME}` expected a primal region but got no regions",
            ))));
        };

        if context.regions().len() != self.region_slots().len() {
            return Err(Error::from(ProgramError::MalformedProgram(format!(
                "`{}` expected {} attached regions but got {}",
                COMPOSITE_OPERATION_NAME,
                self.region_slots().len(),
                context.regions().len(),
            ))));
        }

        // Composite call regions are traced through contexts with fresh roots whose local capture tables are discarded,
        // so they can never legally reference the enclosing function's captures, because the trace boundary rejects
        // bodies that register captures. Lowering the primal region with an empty capture namespace turns any constant
        // that references a capture and still sneaks in into a loud `MissingCapturedConstant` error instead of silently
        // aliasing whatever value occupies the referenced slot of the enclosing capture prefix. The body inherits the
        // session constant bindings visible in the enclosing scope. Lowering visits only the primal region because
        // attached rules are dormant and retained rules are callbacks. Regions traced as nested programs (i.e.,
        // those of `while`, `scan`, `condition`, and `linear_call`) share the enclosing capture scope.
        let regions = context.replace_regions(Vec::new());
        let session_constant_values = context.session_constant_values().into();
        let captured_values = context.replace_captured_values(session_constant_values);
        let outputs = regions[0].lower_inline(context, input_values);
        context.replace_captured_values(captured_values);
        outputs
    }
}

impl<V: Typed + Parameter, RegionOperation, S> LowerableOperation for CompositeTransposeOperation<V, RegionOperation, S>
where
    Self: Operation,
{
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Self::Type],
        output_types: &[Self::Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // Array and backend dispatch reject this carrier if it survives transposition.
        let _ = (context, input_values, input_types, output_types);
        Err(ProgramError::UnsupportedOperation {
            message: format!(
                "a `{COMPOSITE_TRANSPOSE_OPERATION_NAME}` has no forward program and cannot be lowered to \
                 StableHLO; transpose it before lowering",
            ),
        }
        .into())
    }
}

/// Returns the backend-local input types of a named decomposition after boundary validation and differentiation,
/// which are `input_types` with their varying manual axes cleared. Private decomposition functions contain local array
/// computations and bind no manual axes. Manual variation has already determined the explicit transitions and adjoints
/// of the enclosing program, so it must not trigger new transitions when expanding these functions. Retain mesh
/// placement and reduction state, and keep the original types in the
/// [`NamedCompositionKey`](crate::NamedCompositionKey) so the external
/// operation contract remains unchanged.
pub(crate) fn named_composition_input_types(input_types: &[ArrayType]) -> Result<Vec<Type>, Error> {
    input_types
        .iter()
        .map(|input| {
            let sharding = input
                .sharding()
                .map(|sharding| sharding.clone().with_varying_manual_axes(Vec::<String>::new()))
                .transpose()?;
            Ok(Type::from(input.clone().with_sharding(sharding)?))
        })
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        AddOperation, Array as CoreArray, BatchAxis, BatchingLevelExtent, Compare, ComparisonDirection,
        CompositeJvpRule, CompositeKey, CustomRuleDefinition, CustomRuleRegistration, DataType, DimensionBounds,
        DimensionValue, DimensionVariable, DomainTracer, Error as CoreError, FlatProgram, LogicalMesh, MeshAxis,
        MeshAxisType, Mul, MulOperation, NamedComposite, NamedCompositeOperation, Placeholder, PrintOperation, Program,
        ProgramBuilder, ProjectedContext, Reduce, Shape, Sharding, ShardingDimension, Softmax, batch, composite,
        differentiate_at, softmax, softmax_cross_entropy_with_target_logits,
    };
    use ryft_mlir::dialects::stable_hlo;
    use ryft_mlir::{Block, Context as MlirContext, Location, Operation as MlirOperation, Value as MlirValue};

    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::rules::tests::test_lowering_rules;
    use crate::lowering::tests::test_vector_type;
    use crate::sessions::tests::{
        domain_mesh, read_first_shard, read_sharded_f32_array, replicated_scalar_type, replicated_vector_type,
        two_device_mesh,
    };
    use crate::tests::{cpu_client, execution_client, replicated_array, values_to_bytes};
    use crate::{
        Array, CompilationOptions, CompiledFunction, CompositeReplacement, Constant, LoweringRule, LoweringRuleContext,
        Operation, ProgramLoweringExtension, ProgramLoweringOptions, Session, compile,
    };

    use super::*;

    /// Value that composite rules see when a composite executes through the projection of the session onto arrays.
    type ArrayTracer = DomainTracer<ProjectedContext<Session, ArrayType>>;

    /// [`LoweringRule`] that squares the input of version 1 calls of its named composite on `platform`.
    /// [`test_lowering_rules`] registers it for `ryft.tests.xla_named_square` on CUDA and for
    /// `ryft.tests.xla_cpu_named_square` on CPU.
    pub(crate) struct SquareLoweringRule {
        /// Platform on which the rule replaces calls.
        pub(crate) platform: &'static str,
    }

    impl LoweringRule for SquareLoweringRule {
        fn lower<'b, 'c: 'b, 't: 'c>(
            &self,
            context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
        ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
            let input = context.input_values()[0];
            let location = context.location();
            let square = context.block().append_operation(stable_hlo::multiply(input, input, location)?)?;
            Ok(vec![square.result(0)?.as_ref()])
        }

        fn replacement(
            &self,
            key: &CompositeKey,
            input_types: &[Type],
            output_types: &[Type],
            target_platform: Option<&str>,
        ) -> Result<CompositeReplacement, Error> {
            let _ = (input_types, output_types);
            if key.version() == 1 && target_platform == Some(self.platform) {
                Ok(CompositeReplacement::Optional)
            } else {
                Ok(CompositeReplacement::None)
            }
        }
    }

    /// Returns a program that applies `calls` named composite calls of `rules` to the same input, each attaching the
    /// interned `body`, and returns their outputs.
    fn named_calls_program(
        rules: &CustomRuleRegistration<Constant, Operation>,
        body: &Arc<Program<Constant, Operation, Vec<Constant>, Vec<Constant>>>,
        calls: usize,
    ) -> Result<FlatProgram<Session>, Error> {
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(test_vector_type(4).into());
        let outputs = (0..calls)
            .map(|_| {
                let operation = Operation::Composite(CompositeOperation::new(rules.reference()));
                let regions = vec![builder.intern_callee(body, None)?];
                Ok(builder.add_instruction(operation, regions, vec![input], None)?[0])
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder; calls])?)
    }

    /// Returns a named composite definition `x ↦ x + x` with the provided key name and version.
    fn named_rules_with_version(key: &str, version: u32) -> CustomRuleRegistration<Constant, Operation> {
        let key = CompositeKey::new(key.to_string(), version);
        let output_types = |types: &[Type]| Ok(types.to_vec());
        let named = NamedComposite::new(key, output_types, |inputs| Ok(vec![inputs[0].clone() + inputs[0].clone()]));
        CustomRuleRegistration::new(CustomRuleDefinition::new("doubled").with_named_composite(named))
    }

    /// Returns the program `x ↦ x + x` over the test vector type, shared as a named composite body.
    fn doubled_body() -> Result<Arc<Program<Constant, Operation, Vec<Constant>, Vec<Constant>>>, Error> {
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(test_vector_type(4).into());
        let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None)?[0];
        Ok(Arc::new(builder.build(vec![output], vec![Placeholder], vec![Placeholder])?))
    }

    /// Lowers `program`, whose outputs all have the test vector type, for `target_platform`.
    fn lower_named_calls(program: &FlatProgram<Session>, target_platform: Option<&str>) -> Result<String, Error> {
        let input_types = vec![test_vector_type(4)];
        let output_types = vec![test_vector_type(4); program.output_ids().len()];
        program
            .to_mlir(
                "main",
                &ProgramLoweringOptions::new()
                    .without_pruning()
                    .with_input_types(&input_types)
                    .with_output_types(&output_types)
                    .without_boundary_shardings()
                    .with_target_platform(target_platform)
                    .with_lowering_rules(test_lowering_rules()),
            )
            .map(|module| module.into_stable_hlo())
    }

    #[test]
    fn test_composite_operation_lower() -> Result<(), Error> {
        // A retained `composite` call lowers only its primal program and threads its effects onto the enclosing
        // ordered I/O chain, for every rule layout. Nothing from the rule programs that the user supplies, which the
        // multiplies on the tangent and cotangent sides mark here, reaches the emitted module.
        let vector_type = test_vector_type(4);
        let primal = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let printed =
                builder.add_instruction(PrintOperation::<ArrayType>::new("primal"), Vec::new(), vec![input], None)?[0];
            let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![printed, printed], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?
        };
        let jvp = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let tangent = builder.add_input(vector_type.clone().into());
            let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None)?[0];
            let output_tangent =
                builder.add_instruction(MulOperation::new(), Vec::new(), vec![tangent, tangent], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![output, output_tangent],
                vec![Placeholder, Placeholder],
                vec![Placeholder, Placeholder],
            )?
        };
        let forward = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![output, input],
                vec![Placeholder],
                vec![Placeholder, Placeholder],
            )?
        };
        let backward = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let residual = builder.add_input(vector_type.clone().into());
            let cotangent = builder.add_input(vector_type.clone().into());
            let input_cotangent =
                builder.add_instruction(MulOperation::new(), Vec::new(), vec![residual, cotangent], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![input_cotangent],
                vec![Placeholder, Placeholder],
                vec![Placeholder],
            )?
        };
        for (operation, rules) in [
            (CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, false), vec![&jvp]),
            (CompositeOperation::from_rule_regions(CompositeJvpRule::Absent, true), vec![&forward, &backward]),
            (CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, true), vec![&jvp, &forward, &backward]),
        ] {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let mut regions = vec![builder.import_region(primal.entry_region_ref())];
            regions.extend(rules.into_iter().map(|rule| builder.import_region(rule.entry_region_ref())));
            let input = builder.add_input(vector_type.clone().into());
            let output = builder.add_instruction(Operation::Composite(operation), regions, vec![input], None)?[0];
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
            let module = program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?;

            assert_eq!(
                module,
                indoc! {r#"
                    module {
                      func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                        %0 = stablehlo.after_all  : !stablehlo.token
                        %1 = stablehlo.custom_call @ryft.print(%arg0, %0) {api_version = 4 : i32, backend_config = {label = "primal"}, has_side_effect = true, operand_layouts = [dense<0> : tensor<1xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<4xf32>, !stablehlo.token) -> !stablehlo.token
                        %2 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                        return %2 : tensor<4xf32>
                      }
                    }
                "#},
            );
        }
        Ok(())
    }

    #[test]
    fn test_composite_operation_lower_custom_rule_inlines_only_the_primal_program() -> Result<(), Error> {
        // A custom rule call lowers only its primal program, because its derivative rules are retained callbacks, not
        // regions.
        let vector_type = test_vector_type(4);
        let rules = CustomRuleRegistration::new(CustomRuleDefinition::<Constant, Operation>::new("doubled"));
        let primal = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let primal_region = builder.import_region(primal.entry_region_ref());
        let input = builder.add_input(vector_type.clone().into());
        let output = builder.add_instruction(
            Operation::Composite(CompositeOperation::new(rules.reference())),
            vec![primal_region],
            vec![input],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        assert_eq!(
            program.to_rendered_mlir("main", &ProgramLoweringOptions::new())?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_composite_operation_lower_rejects_malformed_instructions() -> Result<(), Error> {
        // A call without a key lowers its primal region, so it needs the primal region and one region per rule slot.
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let block = context.block_with_no_arguments();
        let operation = CompositeOperation::<Constant, Operation>::from_rule_regions(CompositeJvpRule::Explicit, false);
        let mut lowering_context = LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location)
            .with_regions(Vec::<FlatProgram<Session>>::new());
        assert!(matches!(
            operation.lower(&mut lowering_context, &[], &[], &[]),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if *message == "`composite` expected a primal region but got no regions",
            ),
        ));
        let mut lowering_context = LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location)
            .with_regions(vec![doubled_body()?.as_ref().clone()]);
        assert!(matches!(
            operation.lower(&mut lowering_context, &[], &[], &[]),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if *message == "`composite` expected 2 attached regions but got 1",
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_composite_operation_lower_named_composite_shares_one_function_per_specialization() -> Result<(), Error> {
        // Repeated named composite calls with one body specialization lower to calls of one shared private function
        // named after the definition, while a single call inlines its body.
        let rules = named_rules_with_version("ryft.tests.xla_named_shared", 1);
        let body = doubled_body()?;
        assert_eq!(
            lower_named_calls(&named_calls_program(&rules, &body, 2)?, None)?,
            indoc! {r#"
                module {
                  func.func private @ryft.tests.xla_named_shared.v1(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
                    %0 = call @ryft.tests.xla_named_shared.v1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %1 = call @ryft.tests.xla_named_shared.v1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    return %0, %1 : tensor<4xf32>, tensor<4xf32>
                  }
                }
            "#},
        );
        assert_eq!(
            lower_named_calls(&named_calls_program(&rules, &body, 1)?, None)?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_composite_operation_lower_named_composite_selects_backend_implementations() -> Result<(), Error> {
        // A backend implementation replaces the calls on its target, which then need no shared function, and calls
        // lower their body elsewhere.
        let rules = named_rules_with_version("ryft.tests.xla_named_square", 1);
        let body = doubled_body()?;
        let program = named_calls_program(&rules, &body, 2)?;
        assert_eq!(
            lower_named_calls(&program, Some("cuda"))?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
                    %0 = stablehlo.multiply %arg0, %arg0 : tensor<4xf32>
                    %1 = stablehlo.multiply %arg0, %arg0 : tensor<4xf32>
                    return %0, %1 : tensor<4xf32>, tensor<4xf32>
                  }
                }
            "#},
        );
        assert_eq!(
            lower_named_calls(&program, None)?,
            indoc! {r#"
                module {
                  func.func private @ryft.tests.xla_named_square.v1(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
                    %0 = call @ryft.tests.xla_named_square.v1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %1 = call @ryft.tests.xla_named_square.v1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    return %0, %1 : tensor<4xf32>, tensor<4xf32>
                  }
                }
            "#},
        );

        // Calls of definitions that no backend implementation recognizes lower their body on every target.
        let rules = named_rules_with_version("ryft.tests.xla_named_unrecognized", 1);
        let program = named_calls_program(&rules, &body, 1)?;
        assert_eq!(
            lower_named_calls(&program, Some("cuda"))?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_composite_operation_lower_named_composite_with_registered_lowering_rule() -> Result<(), Error> {
        // A rule that the lowering options register replaces the calls that it accepts, which then need no shared
        // function, and the calls that it declines lower their body.
        let rules = named_rules_with_version("ryft.tests.xla_named_registered", 1);
        let body = doubled_body()?;
        let program = named_calls_program(&rules, &body, 2)?;
        let lower = |target_platform: Option<&str>| {
            let types = vec![test_vector_type(4)];
            let options = ProgramLoweringOptions::new()
                .without_pruning()
                .with_input_types(&types)
                .with_output_types(&[types[0].clone(), types[0].clone()])
                .without_boundary_shardings()
                .with_named_composite_lowering_rule(
                    "ryft.tests.xla_named_registered",
                    SquareLoweringRule { platform: "cpu" },
                )
                .with_target_platform(target_platform);
            program.to_mlir("main", &options).map(|module| module.into_stable_hlo())
        };
        assert_eq!(
            lower(Some("cpu"))?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
                    %0 = stablehlo.multiply %arg0, %arg0 : tensor<4xf32>
                    %1 = stablehlo.multiply %arg0, %arg0 : tensor<4xf32>
                    return %0, %1 : tensor<4xf32>, tensor<4xf32>
                  }
                }
            "#},
        );
        assert_eq!(
            lower(Some("cuda"))?,
            indoc! {r#"
                module {
                  func.func private @ryft.tests.xla_named_registered.v1(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
                    %0 = call @ryft.tests.xla_named_registered.v1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %1 = call @ryft.tests.xla_named_registered.v1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    return %0, %1 : tensor<4xf32>, tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_composite_operation_lower_named_composite_selects_backends_per_key_of_a_shared_body() -> Result<(), Error> {
        // Calls of two versions share one interned body region, but only the first version has a backend implementation
        // on CUDA. The second version's calls must still share a function of their own instead of following the first
        // version's selection.
        let replaced = named_rules_with_version("ryft.tests.xla_named_square", 1);
        let lowered = named_rules_with_version("ryft.tests.xla_named_square", 2);
        let body = doubled_body()?;
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(test_vector_type(4).into());
        let outputs = [&replaced, &lowered, &lowered]
            .into_iter()
            .map(|rules| {
                let operation = Operation::Composite(CompositeOperation::new(rules.reference()));
                let regions = vec![builder.intern_callee(&body, None)?];
                Ok(builder.add_instruction(operation, regions, vec![input], None)?[0])
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder; 3])?;
        assert_eq!(
            lower_named_calls(&program, Some("cuda"))?,
            indoc! {r#"
                module {
                  func.func private @ryft.tests.xla_named_square.v2(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
                    %0 = stablehlo.multiply %arg0, %arg0 : tensor<4xf32>
                    %1 = call @ryft.tests.xla_named_square.v2(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %2 = call @ryft.tests.xla_named_square.v2(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    return %0, %1, %2 : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_composite_operation_lower_named_composite_separates_conflicting_bodies() -> Result<(), Error> {
        // Two separately registered definitions share one key and boundary but carry different bodies (e.g., because
        // their named axes differ). Each call must still lower to the shared function of its own body.
        let first = named_rules_with_version("ryft.tests.xla_named_conflict", 1);
        let second = named_rules_with_version("ryft.tests.xla_named_conflict", 1);
        let doubled = doubled_body()?;
        let squared = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(test_vector_type(4).into());
            let output = builder.add_instruction(MulOperation::new(), Vec::new(), vec![input, input], None)?[0];
            Arc::new(builder.build(vec![output], vec![Placeholder], vec![Placeholder])?)
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(test_vector_type(4).into());
        let outputs = [(&first, &doubled), (&second, &squared), (&first, &doubled), (&second, &squared)]
            .into_iter()
            .map(|(rules, body)| {
                let operation = Operation::Composite(CompositeOperation::new(rules.reference()));
                let regions = vec![builder.intern_callee(body, None)?];
                Ok(builder.add_instruction(operation, regions, vec![input], None)?[0])
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder; 4])?;
        assert_eq!(
            lower_named_calls(&program, None)?,
            indoc! {r#"
                module {
                  func.func private @ryft.tests.xla_named_conflict.v1(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func private @ryft.tests.xla_named_conflict.v1_1(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.multiply %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
                    %0 = call @ryft.tests.xla_named_conflict.v1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %1 = call @ryft.tests.xla_named_conflict.v1_1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %2 = call @ryft.tests.xla_named_conflict.v1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %3 = call @ryft.tests.xla_named_conflict.v1_1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    return %0, %1, %2, %3 : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_composite_operation_lower_named_composite_separates_bodies_calling_other_versions() -> Result<(), Error> {
        // Two definitions with one key have bodies that differ only in the version of the named composite that they
        // call. Their renderings include that version, so their bodies are not merged and each keeps its own call. The
        // nested calls of both versions have structurally equal bodies, which share one function named after the first.
        let inner_body = doubled_body()?;
        let outer_body = |version: u32| -> Result<_, Error> {
            let inner = named_rules_with_version("ryft.tests.xla_named_inner", version);
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(test_vector_type(4).into());
            let regions = vec![builder.intern_callee(&inner_body, None)?];
            let operation = Operation::Composite(CompositeOperation::new(inner.reference()));
            let output = builder.add_instruction(operation, regions, vec![input], None)?[0];
            Ok((inner, Arc::new(builder.build(vec![output], vec![Placeholder], vec![Placeholder])?)))
        };
        let (_first_inner, first_body) = outer_body(1)?;
        let (_second_inner, second_body) = outer_body(2)?;
        assert_ne!(first_body.to_string(), second_body.to_string());
        let first = named_rules_with_version("ryft.tests.xla_named_outer", 1);
        let second = named_rules_with_version("ryft.tests.xla_named_outer", 1);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(test_vector_type(4).into());
        let outputs = [(&first, &first_body), (&second, &second_body), (&first, &first_body), (&second, &second_body)]
            .into_iter()
            .map(|(rules, body)| {
                let operation = Operation::Composite(CompositeOperation::new(rules.reference()));
                let regions = vec![builder.intern_callee(body, None)?];
                Ok(builder.add_instruction(operation, regions, vec![input], None)?[0])
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder; 4])?;
        assert_eq!(
            lower_named_calls(&program, None)?,
            indoc! {r#"
                module {
                  func.func private @ryft.tests.xla_named_inner.v1(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func private @ryft.tests.xla_named_outer.v1(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = call @ryft.tests.xla_named_inner.v1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func private @ryft.tests.xla_named_outer.v1_1(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = call @ryft.tests.xla_named_inner.v1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
                    %0 = call @ryft.tests.xla_named_outer.v1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %1 = call @ryft.tests.xla_named_outer.v1_1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %2 = call @ryft.tests.xla_named_outer.v1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %3 = call @ryft.tests.xla_named_outer.v1_1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    return %0, %1, %2, %3 : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_composite_operation_lower_named_composite_shares_bodies_with_constants() -> Result<(), Error> {
        // Two definitions share one key and boundary, and the body of the first holds a constant. Each body is shared
        // as a function of its own, and each call calls the function of its own body.
        let first = named_rules_with_version("ryft.tests.xla_named_constant", 1);
        let second = named_rules_with_version("ryft.tests.xla_named_constant", 1);
        let with_constant = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(test_vector_type(4).into());
            builder.add_constant(Constant::Dimension(DimensionValue::constant(3)?));
            let output = builder.add_instruction(MulOperation::new(), Vec::new(), vec![input, input], None)?[0];
            Arc::new(builder.build(vec![output], vec![Placeholder], vec![Placeholder])?)
        };
        let doubled = doubled_body()?;
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(test_vector_type(4).into());
        let outputs = [(&first, &with_constant), (&second, &doubled), (&first, &with_constant), (&second, &doubled)]
            .into_iter()
            .map(|(rules, body)| {
                let operation = Operation::Composite(CompositeOperation::new(rules.reference()));
                let regions = vec![builder.intern_callee(body, None)?];
                Ok(builder.add_instruction(operation, regions, vec![input], None)?[0])
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder], vec![Placeholder; 4])?;
        assert_eq!(
            lower_named_calls(&program, None)?,
            indoc! {r#"
                module {
                  func.func private @ryft.tests.xla_named_constant.v1(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.multiply %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func private @ryft.tests.xla_named_constant.v1_1(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                  func.func @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
                    %0 = call @ryft.tests.xla_named_constant.v1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %1 = call @ryft.tests.xla_named_constant.v1_1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %2 = call @ryft.tests.xla_named_constant.v1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    %3 = call @ryft.tests.xla_named_constant.v1_1(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
                    return %0, %1, %2, %3 : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_composite_operation_lower_named_composite_through_a_wrapping_family() -> Result<(), Error> {
        // A family that wraps this backend's family answers for the named composite calls that it holds, so the
        // analysis of the program and the lowering of the call select the same implementation. On CUDA the call is
        // replaced and its body is never visited, and elsewhere the call lowers its body.

        /// Downstream operation family that holds the operations of this backend in a nested family.
        #[derive(Clone, Debug, ryft_macros::Operation)]
        #[ryft(crate = "ryft_core", type(Type), constant(Constant))]
        enum WrappingOperation {
            #[ryft(family)]
            Xla(Box<Operation>),
        }

        impl LowerableOperation for WrappingOperation {
            fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
                &self,
                context: &mut LoweringContext<'b, 'c, 't, O>,
                input_values: &[ValueRef<'b, 'c, 't>],
                input_types: &[Type],
                output_types: &[Type],
            ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
                let Self::Xla(operation) = self;
                operation.lower(context, input_values, input_types, output_types)
            }
        }

        let rules = named_rules_with_version("ryft.tests.xla_named_square", 1);
        let wrap = |operation: Operation| WrappingOperation::Xla(Box::new(operation));
        let body = {
            let mut builder = ProgramBuilder::<Constant, WrappingOperation>::new();
            let input = builder.add_input(test_vector_type(4).into());
            let add = wrap(Operation::from(AddOperation::<ArrayType>::new()));
            let output = builder.add_instruction(add, Vec::new(), vec![input, input], None)?[0];
            Arc::new(builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )?)
        };
        let mut builder = ProgramBuilder::<Constant, WrappingOperation>::new();
        let input = builder.add_input(test_vector_type(4).into());
        let call = wrap(Operation::Composite(CompositeOperation::new(rules.reference())));
        assert_eq!(call.composite_key(), rules.reference().key());
        let regions = vec![builder.intern_callee(&body, None)?];
        let output = builder.add_instruction(call, regions, vec![input], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let lower = |target_platform: Option<&str>| {
            let options = ProgramLoweringOptions::new()
                .without_pruning()
                .with_target_platform(target_platform)
                .with_lowering_rules(test_lowering_rules());
            program.to_rendered_mlir("main", &options)
        };
        assert_eq!(
            lower(Some("cuda"))?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.multiply %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );
        assert_eq!(
            lower(None)?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
                    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
                    return %0 : tensor<4xf32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_composite_operation_lower_executes_batching_rule() -> Result<(), Error> {
        // A composite with a custom batching rule executes through the projection of the session onto arrays,
        // which lifts the regions of the calls that it binds. Its unbatched derivative differentiates the primal `x²`,
        // while batching it, before or after differentiating it, applies the rule, which computes `2x²` so that its use
        // is observable.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let input = replicated_array(&session, &mesh, DataType::F32, &[3], &values_to_bytes(&[0.5f32, 1.0, 1.5]));
        let tangent = replicated_array(&session, &mesh, DataType::F32, &[3], &values_to_bytes(&[1f32, 1.0, 1.0]));
        let function = composite(|x: ArrayTracer| Ok(x.clone() * x)).with_batching(
            |x: ArrayTracer, axis: BatchAxis, _: BatchingLevelExtent<ArrayTracer>| {
                Ok((x.clone() * x.clone() + x.clone() * x, axis))
            },
        );

        let (value, derivative) = differentiate_at(input.clone()).jvp(tangent.clone(), |x| function.call(x))?;
        assert_eq!(value.copy_to_host()?.elements::<f32>()?, vec![0.25f32, 1.0, 2.25]);
        assert_eq!(derivative.copy_to_host()?.elements::<f32>()?, vec![1f32, 2.0, 3.0]);

        let batched: Array = batch(|x| function.call(x), input.clone(), BatchAxis::new(0), BatchAxis::new(0), None)?;
        assert_eq!(batched.copy_to_host()?.elements::<f32>()?, vec![0.5f32, 2.0, 4.5]);

        let (value, derivative): (Array, Array) = batch(
            |(x, tangent)| Ok(differentiate_at(x).jvp(tangent, |x| function.call(x))?),
            (input, tangent),
            (BatchAxis::new(0), BatchAxis::new(0)),
            (BatchAxis::new(0), BatchAxis::new(0)),
            None,
        )?;
        assert_eq!(value.copy_to_host()?.elements::<f32>()?, vec![0.5f32, 2.0, 4.5]);
        assert_eq!(derivative.copy_to_host()?.elements::<f32>()?, vec![2f32, 4.0, 6.0]);
        Ok(())
    }

    #[test]
    fn test_composite_operation_lower_executes_broadcast_sensitive_batching_rule() -> Result<(), Error> {
        // A batching rule that is sensitive to broadcasting depends on the batch axes of its inputs (i.e., it computes
        // `2xy` when both inputs are mapped and `3xy` otherwise). Batching the derivative with a replicated `y` whose
        // tangent is mapped yields the exact tangents `3(ẋy + xẏ)` of each batch item, which requires taking a
        // diagonal on device.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let function = composite(|(x, y): (ArrayTracer, ArrayTracer)| Ok(x * y)).with_broadcast_sensitive_batching(
            |(x, y): (ArrayTracer, ArrayTracer),
             (x_axis, y_axis): (BatchAxis, BatchAxis),
             _: BatchingLevelExtent<ArrayTracer>| {
                let product = x * y;
                let scaled = match x_axis.is_replicated() || y_axis.is_replicated() {
                    true => product.clone() + product.clone() + product,
                    false => product.clone() + product,
                };
                Ok((scaled, if x_axis.is_replicated() { y_axis } else { x_axis }))
            },
        );
        let x = replicated_array(&session, &mesh, DataType::F32, &[3], &values_to_bytes(&[1f32, 2.0, 3.0]));
        let y = replicated_array(&session, &mesh, DataType::F32, &[], &values_to_bytes(&[4f32]));
        let x_tangent = replicated_array(&session, &mesh, DataType::F32, &[3], &values_to_bytes(&[1f32, 0.5, 0.25]));
        let y_tangent = replicated_array(&session, &mesh, DataType::F32, &[3], &values_to_bytes(&[2f32, 3.0, 4.0]));
        let (value, derivative): (Array, Array) = batch(
            |((x, y), (x_tangent, y_tangent))| {
                Ok(differentiate_at((x, y)).jvp((x_tangent, y_tangent), |inputs| function.call(inputs))?)
            },
            ((x, y), (x_tangent, y_tangent)),
            ((BatchAxis::new(0), BatchAxis::replicated()), (BatchAxis::new(0), BatchAxis::new(0))),
            (BatchAxis::new(0), BatchAxis::new(0)),
            None,
        )?;
        assert_eq!(value.copy_to_host()?.elements::<f32>()?, vec![12f32, 24.0, 36.0]);
        assert_eq!(derivative.copy_to_host()?.elements::<f32>()?, vec![18f32, 24.0, 39.0]);
        Ok(())
    }

    #[test]
    fn test_composite_operation_lower_executes_softmax_as_one_eager_dispatch() -> Result<(), Error> {
        // A held softmax function executes each eager call as one dispatch of its whole body, where the capability
        // dispatches every operation of the same decomposition separately. Both compute the same probabilities bit for
        // bit, including the rows with NaN, positive infinity, only excluded classes, ties, and a saturated maximum.
        // NaN results are compared as NaN, because their payloads are not part of the contract.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        let (nan, infinity) = (f32::NAN, f32::INFINITY);
        let values = [
            nan, 0.0, 1.0, infinity, 0.0, 1.0, -infinity, -infinity, -infinity, 0.0, 0.0, 0.0, -infinity, 0.0, 1.0,
            9.0, -9.0, -9.0,
        ];
        let logits = replicated_array(&session, &mesh, DataType::F32, &[6, 3], &values_to_bytes(&values));
        let function = softmax::<ProjectedContext<Session, ArrayType>>(-1);
        let dispatches = || {
            let statistics = session.eager_dispatch_statistics();
            (statistics.misses, statistics.hits)
        };

        let first = function.call(logits.clone())?;
        assert_eq!(dispatches(), (1, 0));
        let second = function.call(logits.clone())?;
        assert_eq!(dispatches(), (1, 1));
        // The capability dispatches its 21 operations one by one, and 8 of them reuse the programs that earlier ones of
        // equal types compiled.
        let primitive = logits.softmax(-1)?;
        assert_eq!(dispatches(), (14, 9));
        let assert_same = |actual: &Array, expected: &[f32]| -> Result<(), Error> {
            let actual = actual.copy_to_host()?.elements::<f32>()?;
            assert_eq!(actual.len(), expected.len());
            for (actual, expected) in actual.iter().zip(expected) {
                assert!(
                    (actual.is_nan() && expected.is_nan()) || actual.to_bits() == expected.to_bits(),
                    "{actual} differs from {expected}",
                );
            }
            Ok(())
        };
        let probabilities = primitive.copy_to_host()?.elements::<f32>()?;
        assert_same(&first, &probabilities)?;
        assert_same(&second, &probabilities)?;
        assert!(probabilities[..9].iter().all(|probability| probability.is_nan()));
        // The saturated maximum rounds to the largest value below one on the CPU and to one on CUDA, whose exponential
        // is less accurate.
        assert!((0.99999994..=1.0).contains(&probabilities[15]), "{}", probabilities[15]);

        // The derivatives are those of the capability, because both differentiate the same decomposition.
        let weights = (0..18).map(|index| index as f32 - 8.0).collect::<Vec<_>>();
        let weights = replicated_array(&session, &mesh, DataType::F32, &[6, 3], &values_to_bytes(&weights));
        let gradient = differentiate_at(logits.clone())
            .with_captures(weights.clone())
            .gradient(|logits, weights| function.call(logits)?.mul(&weights)?.reduce_sum(&[0, 1], None))?;
        let expected = differentiate_at(logits)
            .with_captures(weights)
            .gradient(|logits, weights| logits.softmax(-1)?.mul(&weights)?.reduce_sum(&[0, 1], None))?;
        assert_same(&gradient, &expected.copy_to_host()?.elements::<f32>()?)?;
        Ok(())
    }

    #[test]
    fn test_composite_operation_lower_executes_softmax_non_finite_rows_after_other_programs() -> Result<(), Error> {
        // XLA's CPU backend on aarch64 Linux returned garbage instead of NaN for the non-finite rows of a compiled
        // softmax once other programs had been compiled on the same client, when the body applied `exp` to a constant
        // NaN. The softmax now selects the NaN after its exponential. Compiling the one-bit integer comparisons of
        // `test_compare_operation_lower_one_bit_integers` first was one known trigger.
        let client = execution_client();
        let session = Session::builder().client(client).build()?;
        let mesh = domain_mesh(client, "x", 1);
        for data_type in [DataType::Boolean, DataType::I1, DataType::U1] {
            let left = replicated_array(&session, &mesh, data_type, &[4], &[0, 0, 1, 1]);
            let right = replicated_array(&session, &mesh, data_type, &[4], &[0, 1, 0, 1]);
            let signed = data_type == DataType::I1;
            for (direction, expected) in [
                (ComparisonDirection::Equal, [true, false, false, true]),
                (ComparisonDirection::NotEqual, [false, true, true, false]),
                (ComparisonDirection::LessThan, [false, !signed, signed, false]),
                (ComparisonDirection::LessThanOrEqual, [true, !signed, signed, true]),
                (ComparisonDirection::GreaterThan, [false, signed, !signed, false]),
                (ComparisonDirection::GreaterThanOrEqual, [true, signed, !signed, true]),
            ] {
                assert_eq!(
                    left.compare(&right, direction)?.copy_to_host()?.elements::<bool>()?,
                    expected,
                    "{data_type} {direction:?}",
                );
            }
        }

        // Rows with NaN, with positive infinity, and with only excluded classes are NaN, and a finite row is not.
        let (nan, infinity) = (f32::NAN, f32::INFINITY);
        let values = [nan, 0.0, 1.0, infinity, 0.0, 1.0, -infinity, -infinity, -infinity, 0.0, 0.0, 0.0];
        let logits = replicated_array(&session, &mesh, DataType::F32, &[4, 3], &values_to_bytes(&values));
        let function = softmax::<ProjectedContext<Session, ArrayType>>(-1);
        let probabilities = function.call(logits)?.copy_to_host()?.elements::<f32>()?;
        assert!(probabilities[..9].iter().all(|probability| probability.is_nan()), "{probabilities:?}");
        assert!(
            probabilities[9..].iter().all(|probability| (probability - 1.0 / 3.0).abs() < 1e-7),
            "{probabilities:?}",
        );
        Ok(())
    }

    #[test]
    fn test_composite_operation_lower_executes_stable_cross_entropy_gradients() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 3);
        let label_type = replicated_scalar_type(&mesh, DataType::I32);
        let soft_target = softmax_cross_entropy_with_target_logits::<ProjectedContext<Session, ArrayType>>(-1);

        // Compile each complete stabilized derivative so optimizer rewrites cannot hide behind eager operation
        // boundaries. Integer labels and teacher logits parameterize their respective losses without differentiation.
        let compiled: CompiledFunction<
            (ArrayType, ArrayType, ArrayType, ArrayType),
            (ArrayType, ArrayType, ArrayType),
        > = compile(
            move |(logits, labels, student, teacher)| {
                let (loss, hard_gradient) = differentiate_at(logits)
                    .with_captures(labels)
                    .value_and_gradient(|logits, labels| logits.softmax_cross_entropy_with_integer_labels(&labels, 0))
                    .unwrap();
                let soft_gradient = differentiate_at(student)
                    .with_captures(teacher)
                    .gradient(|student, teacher| soft_target.call(student, teacher))
                    .unwrap();
                (loss, hard_gradient, soft_gradient)
            },
            (vector_type.clone(), label_type.clone(), vector_type.clone(), vector_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let student_values = [2.0f32 - 1e-7, 1.0f32 + 1e-7, 0.0];
        let logits = Array::from_host_buffer(
            &session,
            vector_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes(&[9.0f32, -9.0, -9.0]),
        )
        .unwrap();
        let labels =
            Array::from_host_buffer(&session, label_type, mesh.clone(), None, values_to_bytes(&[0i32])).unwrap();
        let student = Array::from_host_buffer(
            &session,
            vector_type.clone(),
            mesh.clone(),
            None,
            values_to_bytes(&student_values),
        )
        .unwrap();
        let teacher =
            Array::from_host_buffer(&session, vector_type, mesh, None, values_to_bytes(&[2.0f32, 1.0, 0.0])).unwrap();
        let (loss, hard_gradient, soft_gradient) =
            compiled.executable().execute(&session, (logits, labels, student, teacher)).unwrap();

        let tail = (-18.0f64).exp();
        let loss = read_first_shard::<f32>(client, &loss)[0] as f64;
        assert!((loss - (2.0 * tail).ln_1p()).abs() < 1e-13);
        let hard_gradient = read_first_shard::<f32>(client, &hard_gradient);
        let expected = tail / (1.0 + 2.0 * tail);
        assert!((f64::from(hard_gradient[0]) + 2.0 * expected).abs() < 1e-13);
        assert!((f64::from(hard_gradient[1]) - expected).abs() < 1e-13);
        assert!((f64::from(hard_gradient[2]) - expected).abs() < 1e-13);
        assert!((hard_gradient.iter().map(|&value| f64::from(value)).sum::<f64>()).abs() < 1e-13);

        // Use the represented f32 logits in the f64 oracle so the comparison measures probability cancellation,
        // rather than a discrepancy between intended and representable student perturbations.
        let student_denominator = student_values.iter().map(|&value| (f64::from(value) - 2.0).exp()).sum::<f64>();
        let teacher_denominator = 1.0 + (-1.0f64).exp() + (-2.0f64).exp();
        let soft_gradient = read_first_shard::<f32>(client, &soft_gradient);
        assert_eq!(soft_gradient.len(), 3);
        for (class, actual) in soft_gradient.into_iter().enumerate() {
            let expected = (f64::from(student_values[class]) - 2.0).exp() / student_denominator
                - (-(class as f64)).exp() / teacher_denominator;
            assert!((f64::from(actual) - expected).abs() < 1e-13, "class {class}: {actual} differs from {expected}");
        }
    }

    #[test]
    fn test_composite_operation_lower_executes_softmax_over_sharded_class_axis() {
        // A class axis sharded over two devices normalizes across both shards. The partitioner combines the argmax
        // and the sums across the devices, the probabilities keep the input's sharding, and the loss and gradient of
        // a replicated integer label match the unsharded arithmetic.
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let logits_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding.clone()).unwrap();
        let label_type = replicated_scalar_type(&mesh, DataType::I32);
        let compiled: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType, ArrayType)> = compile(
            |(logits, labels)| {
                let probabilities = logits.softmax(0).unwrap();
                let (loss, gradient) = differentiate_at(logits)
                    .with_captures(labels)
                    .value_and_gradient(|logits, labels| logits.softmax_cross_entropy_with_integer_labels(&labels, 0))
                    .unwrap();
                (probabilities, loss, gradient)
            },
            (logits_type.clone(), label_type.clone()),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let values = [9.0f32, -9.0, 1.0, -9.0];
        let logits =
            Array::from_host_buffer(&session, logits_type, mesh.clone(), None, values_to_bytes(&values)).unwrap();
        let labels = Array::from_host_buffer(&session, label_type, mesh, None, values_to_bytes(&[2i32])).unwrap();
        let (probabilities, loss, gradient) = compiled.executable().execute(&session, (logits, labels)).unwrap();
        assert_eq!(probabilities.sharding(), &sharding);
        assert_eq!(gradient.sharding(), &sharding);
        let denominator = values.iter().map(|&value| (f64::from(value) - 9.0).exp()).sum::<f64>();
        let expected_probabilities =
            values.iter().map(|&value| (f64::from(value) - 9.0).exp() / denominator).collect::<Vec<_>>();
        for (actual, expected) in read_sharded_f32_array(&probabilities).into_iter().zip(&expected_probabilities) {
            assert!((f64::from(actual) - expected).abs() < 1e-7, "{actual} differs from {expected}");
        }
        let expected_loss = 8.0 + denominator.ln();
        assert!((f64::from(read_first_shard::<f32>(client, &loss)[0]) - expected_loss).abs() < 1e-5);
        for (class, actual) in read_sharded_f32_array(&gradient).into_iter().enumerate() {
            let expected = expected_probabilities[class] - if class == 2 { 1.0 } else { 0.0 };
            assert!((f64::from(actual) - expected).abs() < 1e-7, "class {class}: {actual} differs from {expected}");
        }
    }

    #[test]
    fn test_composite_operation_lower_executes_softmax_over_dynamic_shapes_like_the_reference_backend() {
        // One compiled program normalizes dynamic batch and class extents at their runtime sizes. For dynamic shapes
        // the normalization stages its class coordinates, fills, and broadcasts relative to the logits, whose
        // runtime extents the lowered program reads.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let batch = DimensionVariable::new("batch", DimensionBounds::new(1, Some(5)).unwrap());
        let classes = DimensionVariable::new("classes", DimensionBounds::new(1, Some(5)).unwrap());
        let replicated = |r#type: ArrayType| {
            let rank = r#type.rank();
            r#type.with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), rank)).unwrap()
        };
        let logits_type =
            replicated(ArrayType::new(DataType::F32, Shape::new(vec![batch.clone().into(), classes.into()])));
        let labels_type = replicated(ArrayType::new(DataType::I32, Shape::new(vec![batch.into()])));
        let compiled: CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)> = compile(
            |(logits, labels)| {
                let log_probabilities = logits.log_softmax(1).unwrap();
                let loss = logits.softmax_cross_entropy_with_integer_labels(&labels, 1).unwrap();
                (log_probabilities, loss)
            },
            (logits_type, labels_type),
            &session,
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        for (rows, columns) in [(2, 3), (1, 4), (4, 1)] {
            let values = (0..rows * columns).map(|index| 3.0 * (0.75 * index as f32).sin()).collect::<Vec<_>>();
            let label_values = (0..rows).map(|row| (row % columns) as i32).collect::<Vec<_>>();
            let logits = Array::from_host_buffer(
                &session,
                replicated(ArrayType::new_static(DataType::F32, [rows, columns])),
                mesh.clone(),
                None,
                values_to_bytes(&values),
            )
            .unwrap();
            let labels = Array::from_host_buffer(
                &session,
                replicated(ArrayType::new_static(DataType::I32, [rows])),
                mesh.clone(),
                None,
                values_to_bytes(&label_values),
            )
            .unwrap();
            let (log_probabilities, loss) = compiled.executable().execute(&session, (logits, labels)).unwrap();

            // The reference arrays compute the same functions at the static runtime shape.
            let expected_logits = CoreArray::matrix(rows, columns, values).unwrap();
            let expected_labels = CoreArray::vector(label_values).unwrap();
            let expected_log_probabilities = expected_logits.log_softmax(1).unwrap().elements::<f32>().unwrap();
            let expected_loss = expected_logits
                .softmax_cross_entropy_with_integer_labels(&expected_labels, 1)
                .unwrap()
                .elements::<f32>()
                .unwrap();
            let log_probabilities = read_first_shard::<f32>(client, &log_probabilities);
            let loss = read_first_shard::<f32>(client, &loss);
            assert_eq!(log_probabilities.len(), expected_log_probabilities.len());
            assert_eq!(loss.len(), expected_loss.len());
            for (actual, expected) in log_probabilities.iter().zip(&expected_log_probabilities) {
                assert!((actual - expected).abs() < 1e-5, "{actual} differs from {expected}");
            }
            for (actual, expected) in loss.iter().zip(&expected_loss) {
                assert!((actual - expected).abs() < 1e-5, "{actual} differs from {expected}");
            }
        }
    }

    #[test]
    fn test_composite_transpose_operation_lower() -> Result<(), Error> {
        // A composite transpose with an attached backward rule exists only in reverse mode and must be transposed away
        // before lowering, so lowering it is rejected.
        let vector_type = test_vector_type(4);
        let backward = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let residual = builder.add_input(vector_type.clone().into());
            let cotangent = builder.add_input(vector_type.clone().into());
            let output = builder.add_instruction(MulOperation::new(), Vec::new(), vec![residual, cotangent], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![output],
                vec![Placeholder, Placeholder],
                vec![Placeholder],
            )?
        };
        let operation = CompositeTransposeOperation::<Constant, Operation>::from_backward_region(
            1,
            vec![Type::Array(vector_type.clone())],
            vec![Type::Array(vector_type.clone())],
        );
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let backward_region = builder.import_region(backward.entry_region_ref());
        let tangent = builder.add_input(vector_type.clone().into());
        let residual = builder.add_input(vector_type.clone().into());
        let output = builder.add_instruction(
            Operation::CompositeTranspose(operation),
            vec![backward_region],
            vec![tangent, residual],
            None,
        )?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![output],
            vec![Placeholder, Placeholder],
            vec![Placeholder],
        )?;

        assert!(matches!(
            program.to_rendered_mlir("main", &ProgramLoweringOptions::new()),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if *message == "a `composite_transpose` has no forward program and cannot be lowered to \
                        StableHLO; transpose it before lowering",
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_named_composition_input_types() -> Result<(), Error> {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("varying", 2, MeshAxisType::Manual)?,
            MeshAxis::new("placed", 2, MeshAxisType::Explicit)?,
            MeshAxis::new("reduced", 2, MeshAxisType::Manual)?,
            MeshAxis::new("unreduced", 2, MeshAxisType::Explicit)?,
        ])?;
        let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["placed"])])?
            .with_reduced_axes(["reduced"])?
            .with_unreduced_axes(["unreduced"])?;
        let local = ArrayType::new(DataType::F32, Shape::new(vec![4.into()])).with_sharding(sharding.clone())?;
        let boundary = local.clone().with_sharding(sharding.with_varying_manual_axes(["varying"])?)?;
        let unsharded = ArrayType::scalar(DataType::F32);

        assert_eq!(
            named_composition_input_types(&[boundary, unsharded.clone()])?,
            vec![Type::from(local), Type::from(unsharded)],
        );
        Ok(())
    }
}
