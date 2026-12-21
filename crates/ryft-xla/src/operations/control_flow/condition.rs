use ryft_core::macros::check_count;
use ryft_core::{ArrayType, ConditionOperation, Operation, ProgramError, TypedProgram};
use ryft_mlir::dialects::stable_hlo;
use ryft_mlir::{Block, Operation as MlirOperation, Value as MlirValue, ValueRef};

use crate::lowering::effects::EffectClassesExtension;
use crate::lowering::types::lower_to_dynamic_shape;
use crate::operations::control_flow::{
    lower_control_flow_region, lower_explicit_sharding_constraints, lower_region_guard, lowered_effect_classes,
    set_threaded_effect_tokens,
};
use crate::{Error, LowerableOperation, LoweringContext, ProgramLoweringOperation, Type};

impl LowerableOperation for ConditionOperation<ArrayType> {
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

impl LowerableOperation for ConditionOperation<Type> {
    fn lower<'b, 'c: 'b, 't: 'c, O: ProgramLoweringOperation>(
        &self,
        context: &mut LoweringContext<'b, 'c, 't, O>,
        input_values: &[ValueRef<'b, 'c, 't>],
        input_types: &[Type],
        output_types: &[Type],
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // A condition lowers to one `stablehlo.if` on its predicate, which is the first of its `1 + n` inputs, followed
        // by the `n` inputs of both branches. The branch regions take no arguments. Each one is inlined over the
        // lowered branch inputs, which it captures implicitly, and returns the condition's `output_types` followed by
        // one trailing token for each ordered effect class that either branch threads. The lowering proceeds in order:
        //
        //   1. Each branch input is converted from its actual type to the shared declared type of its branch input.
        //   2. An entry guard checks the input relationships that the actual input types leave unproven, before the
        //      branch tokens are captured, so that the effects of either branch are ordered after the check.
        //   3. Each branch is lowered with the entry tokens of the threaded effect classes and normalizes its outputs
        //      to the condition's refined `output_types`, so both branches return identical output types.
        //   4. The trailing token results of the `stablehlo.if` become the current tokens of the enclosing scope,
        //      and each result whose type places it over an explicit mesh axis is constrained to that placement.
        //
        // The program that attaches the condition validated its region and input counts, so a mismatch here is an
        // internal error, reported as the operation's own region contract and input count would report it.
        context.validate_pending_reductions_across_regions(self.name(), input_types, output_types)?;
        self.validate_region_count(context.regions().len())?;

        let (mut block, mlir_context, location) = (context.block(), context.mlir_context(), context.location());

        // The tokens of the enclosing scope are advanced on a copy, which is written back once the conditional is
        // emitted, so that the branches can read the context while the tokens change.
        let regions = context.replace_regions(Vec::new());
        let mut scope_effect_tokens = *context.effect_tokens();
        let effect_tokens = &mut scope_effect_tokens;
        let (true_branch, false_branch) = (&regions[0], &regions[1]);
        let branch_input_types = true_branch.input_types();

        check_count!("input", input_values, branch_input_types.len() + 1, ProgramError);
        check_count!("input", input_types, branch_input_types.len() + 1, ProgramError);

        // Branch inputs only need to refine the branch input types, so each one is converted to the lowered type of its
        // branch input first.
        let branch_inputs = input_values[1..]
            .iter()
            .zip(&input_types[1..])
            .zip(branch_input_types.iter())
            .map(|((value, input_type), branch_input_type)| {
                lower_to_dynamic_shape(*value, input_type, branch_input_type, &mut block, mlir_context, location)
            })
            .collect::<Result<Vec<_>, _>>()?;

        // Both branches declare the same inputs, so guarding their shared entry before the conditional checks exactly
        // what eager entry validation checks for the selected branch. The guard runs before the branch tokens are
        // captured.
        lower_region_guard(
            self.name(),
            &branch_input_types,
            &input_types[1..],
            &input_values[1..],
            effect_tokens,
            &mut block,
            mlir_context,
            location,
        )?;

        // Each ordered class used by either branch is captured and returned independently. Both branches carry the
        // union so their result signatures agree, returning an entry token unchanged when that branch is pure for the
        // class.
        let threaded_effects = lowered_effect_classes(true_branch)?.union(lowered_effect_classes(false_branch)?);
        let mut entry_effect_tokens = *effect_tokens;
        for effect in threaded_effects.threaded_token_classes() {
            let token = effect_tokens.get_or_create(effect, &mut block, location)?;
            entry_effect_tokens.set(effect, token);
        }

        // The declared branch outputs may differ (e.g., `f64[extent]` and `f64[3]`) while agreeing after input
        // refinement, so each branch normalizes its outputs to the condition's output types.
        let [true_branch_region, false_branch_region] = [true_branch, false_branch].map(|branch| {
            lower_control_flow_region(
                branch,
                &*context,
                &branch_inputs,
                output_types,
                entry_effect_tokens,
                threaded_effects,
            )
        });

        let operation = block.append_operation(stable_hlo::r#if(
            input_values[0],
            true_branch_region?,
            false_branch_region?,
            location,
        )?)?;

        let output_count = output_types.len();
        let outputs = (0..output_count)
            .map(|index| Ok(operation.result(index)?.as_ref()))
            .collect::<Result<Vec<_>, Error>>()?;
        let tokens = (output_count..operation.result_count())
            .map(|index| Ok(operation.result(index)?.as_ref()))
            .collect::<Result<Vec<_>, Error>>()?;

        set_threaded_effect_tokens(effect_tokens, threaded_effects, |offset| tokens[offset]);
        *context.effect_tokens_mut() = scope_effect_tokens;

        lower_explicit_sharding_constraints(context, outputs, output_types, &mut block, location)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, AddOperation, ArrayOperation, AssertOperation, BatchAxis, BatchedProgram, Compare, CompareOperation,
        ComparisonDirection, CompositeTransposeOperation, Condition, Context, DataType, Device, DeviceMesh, Dimension,
        DimensionBounds, DimensionSizeOperation, DimensionType, DimensionValue, DimensionVariable,
        DynamicBroadcastOperation, Error as CoreError, GuardOperation, MeshAxisType, Mul, MulOperation, NegOperation,
        OneLikeOperation, OneOperation, ParallelReduce, Placeholder, PrintOperation, ProgramBatchingOutputAxesPolicy,
        ProgramBuilder, Reduce, ReduceOperation, ReductionKind, ScanOperation, Shape, ShardMapBoundary,
        ShardMapOperation, ShardMapOptions, Sharding, ShardingDimension, StaticShape, SubOperation,
        TransposedProgramCotangent, Typed, WhileOperation, ZeroLike, ZeroOperation, batch, differentiate_in_parent_at,
        shard_map,
    };
    use ryft_mlir::{Context as MlirContext, Location};
    use ryft_pjrt::{BufferType, ExecutionDeviceInputs, ExecutionInput, Program as PjrtProgram};

    use crate::distributed::tests::{run_cpu_processes, test_process};
    use crate::lowering::contexts::ProgramLoweringContext;
    use crate::lowering::tests::{
        MixedValue, dynamic_dimension, execute_mixed_program, identity_branch, neg_branch, test_manual_mesh,
        unproject_plain_program,
    };
    use crate::operations::Operation;
    use crate::operations::assertions::ensure_assertion_handler_is_registered;
    use crate::operations::control_flow::tests::{
        compare, execute_on_two_devices, lowered_mixed_module, positive, two_device_mesh,
    };
    use crate::operations::debugging::{PrintCapture, ensure_print_handler_is_registered};
    use crate::sessions::tests::{
        boolean_scalar, domain_mesh, f32_scalar, f32_vector, program_array, read_first_shard, read_sharded_f32_array,
        replicated_scalar_type, replicated_vector_type,
    };
    use crate::tests::{
        PrintCaptureExecution, cpu_client, execution_client, replicated_array, test_compilation_options,
        values_to_bytes,
    };
    use crate::{
        Array, ArrayTracer, CompilationOptions, CompiledFunction, Constant, FromPjrt, LoweringOptions,
        ProgramLoweringExtension, Session, Value,
    };

    use super::*;

    /// Compiles the StableHLO `module`, whose function returns no outputs, executes it once on `client` with one scalar
    /// input per entry of `inputs`, given as its native-endian bytes and buffer type, and returns the lines that its
    /// prints emit.
    fn execute_module_without_outputs(
        client: &'static ryft_pjrt::Client<'static>,
        module: &str,
        inputs: &[(&[u8], BufferType)],
    ) -> Result<Vec<String>, Error> {
        ensure_print_handler_is_registered(client)?;
        let executable = client.compile(
            &PjrtProgram::Mlir { bytecode: module.as_bytes().to_vec() },
            &test_compilation_options(client, None),
        )?;
        let device = executable.addressable_devices()?.remove(0);
        let inputs = inputs
            .iter()
            .map(|(bytes, buffer_type)| {
                Ok(ExecutionInput {
                    buffer: Arc::new(client.buffer(*bytes, *buffer_type, [], None, device.clone(), None)?),
                    donatable: false,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let prints = PrintCapture::new();
        let capture = PrintCaptureExecution::new(client, &prints)?;
        let outputs = executable
            .execute(
                vec![ExecutionDeviceInputs { inputs: &inputs, ..Default::default() }],
                Vec::new(),
                0,
                Some(capture.context()?),
                Some(file!()),
                None,
                None,
                capture.options(),
            )?
            .block_until_ready()?;
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].outputs.len(), 0);
        Ok(prints.take_lines())
    }

    #[test]
    fn test_condition_operation_lower() -> Result<(), Error> {
        let predicate_type = ArrayType::scalar(DataType::Boolean);
        let input_type = ArrayType::scalar(DataType::F32);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_region = builder.import_program(unproject_plain_program(neg_branch(input_type.clone())));
        let false_region = builder.import_program(unproject_plain_program(identity_branch(input_type.clone())));
        let predicate = builder.add_input(predicate_type.clone().into());
        let input = builder.add_input(input_type.clone().into());
        let output = builder.add_instruction(
            Operation::Condition(ConditionOperation::new()),
            vec![true_region, false_region],
            vec![predicate, input],
            None,
        )?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![output],
            vec![Placeholder, Placeholder],
            vec![Placeholder],
        )?;
        let stablehlo = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i1>, %arg1: tensor<f32>) -> tensor<f32> {
                    %0 = "stablehlo.if"(%arg0) ({
                      %1 = stablehlo.negate %arg1 : tensor<f32>
                      stablehlo.return %1 : tensor<f32>
                    }, {
                      stablehlo.return %arg1 : tensor<f32>
                    }) : (tensor<i1>) -> tensor<f32>
                    return %0 : tensor<f32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_rejects_malformed_instructions() -> Result<(), Error> {
        let context = MlirContext::new();
        let location = context.unknown_location().as_ref();
        let block = context.block_with_no_arguments();
        let branch = unproject_plain_program(identity_branch(ArrayType::scalar(DataType::F32)));

        // The plain array family cannot carry branch regions, so conditions lower only from the array IR family.
        let mut lowering_context = LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location)
            .with_regions(vec![branch.clone(); 2]);
        let expected_message = concat!(
            "higher-order operation `condition` must be stored directly ",
            "in the enclosing backend operation family",
        );
        assert!(matches!(
            ConditionOperation::<ArrayType>::new().lower(&mut lowering_context, &[], &[], &[]),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::UnsupportedOperation { message })
                    if *message == expected_message,
            ),
        ));

        // An array IR condition needs exactly one region per branch.
        let mut lowering_context = LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location)
            .with_regions(vec![branch.clone()]);
        assert!(matches!(
            ConditionOperation::<Type>::new().lower(&mut lowering_context, &[], &[], &[]),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::MalformedProgram(message))
                    if *message == "operation `condition` declares 2 region slots but 1 regions were attached",
            ),
        ));

        // It also needs the predicate followed by one input per branch input.
        let mut lowering_context =
            LoweringContext::new(ProgramLoweringContext::new(), block.as_ref(), location).with_regions(vec![branch; 2]);
        assert!(matches!(
            ConditionOperation::<Type>::new().lower(&mut lowering_context, &[], &[], &[]),
            Err(Error::Core(core_error)) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::InvalidInputCount { expected: 2, actual: 0 }),
            ),
        ));
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_threads_the_io_dependency_of_a_guard_out_of_its_branches() -> Result<(), Error> {
        // Each branch's only effect is an entry guard, which joins its assertion token into the ordered I/O chain so
        // that later I/O follows the check. The conditional must thread that chain out of its branches, so the print
        // after it consumes an I/O token that the conditional returns.
        let declared_dimension = DimensionType::new("n", DimensionBounds::positive(Some(8))?);
        let input_dimension = DimensionType::new("m", DimensionBounds::positive(Some(8))?);
        let array_type = ArrayType::new_static(DataType::F64, [2]);
        let branch = || {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let dimension = builder.add_input(input_dimension.clone().into());
            let array = builder.add_input(array_type.clone().into());
            let declared: Vec<Type> = vec![
                declared_dimension.clone().into(),
                ArrayType::new(DataType::F64, Shape::new(vec![declared_dimension.simplified_dimension()])).into(),
            ];
            builder.add_instruction(
                GuardOperation::new("branch", declared),
                Vec::new(),
                vec![dimension, array],
                None,
            )?;
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![array], vec![Placeholder; 2], vec![Placeholder])
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_region = builder.import_region(branch()?.entry_region_ref());
        let false_region = builder.import_region(branch()?.entry_region_ref());
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let dimension = builder.add_input(input_dimension.clone().into());
        let array = builder.add_input(array_type.clone().into());
        let selected = builder.add_instruction(
            Operation::Condition(ConditionOperation::new()),
            vec![true_region, false_region],
            vec![predicate, dimension, array],
            None,
        )?[0];
        let printed =
            builder.add_instruction(PrintOperation::<ArrayType>::new("value"), Vec::new(), vec![selected], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![printed], vec![Placeholder; 3], vec![Placeholder])?;
        let module = program.to_rendered_mlir(
            "main",
            &LoweringOptions::new()
                .with_input_types(&[
                    ArrayType::scalar(DataType::Boolean),
                    ArrayType::scalar(DataType::I64),
                    array_type.clone(),
                ])
                .with_output_types(&[array_type]),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i1>, %arg1: tensor<i64>, %arg2: tensor<2xf64>) -> tensor<2xf64> {
                    %0 = stablehlo.after_all  : !stablehlo.token
                    %1 = stablehlo.after_all  : !stablehlo.token
                    %2:3 = "stablehlo.if"(%arg0) ({
                      %c = stablehlo.constant dense<2> : tensor<i64>
                      %4 = stablehlo.compare EQ, %c, %arg1, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      %5 = stablehlo.custom_call @ryft.assert(%4, %arg1, %c, %0) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "expected", label_1 = "actual", label_count = 2 : i64, message = "input dimension `n` must have one extent at the entry of `branch`"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                      %6 = stablehlo.after_all %1, %5 : !stablehlo.token
                      %7:3 = stablehlo.optimization_barrier %arg1, %arg2, %5 : tensor<i64>, tensor<2xf64>, !stablehlo.token
                      stablehlo.return %arg2, %5, %6 : tensor<2xf64>, !stablehlo.token, !stablehlo.token
                    }, {
                      %c = stablehlo.constant dense<2> : tensor<i64>
                      %4 = stablehlo.compare EQ, %c, %arg1, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      %5 = stablehlo.custom_call @ryft.assert(%4, %arg1, %c, %0) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "expected", label_1 = "actual", label_count = 2 : i64, message = "input dimension `n` must have one extent at the entry of `branch`"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                      %6 = stablehlo.after_all %1, %5 : !stablehlo.token
                      %7:3 = stablehlo.optimization_barrier %arg1, %arg2, %5 : tensor<i64>, tensor<2xf64>, !stablehlo.token
                      stablehlo.return %arg2, %5, %6 : tensor<2xf64>, !stablehlo.token, !stablehlo.token
                    }) : (tensor<i1>) -> (tensor<2xf64>, !stablehlo.token, !stablehlo.token)
                    %3 = stablehlo.custom_call @ryft.print(%2#0, %2#2) {api_version = 4 : i32, backend_config = {label = "value"}, has_side_effect = true, operand_layouts = [dense<0> : tensor<1xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<2xf64>, !stablehlo.token) -> !stablehlo.token
                    return %2#0 : tensor<2xf64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_threads_the_io_dependency_of_guards_that_lowering_synthesizes()
    -> Result<(), Error> {
        // The outer branches are pure in the source program, but each contains an inner conditional whose mixed entry
        // (i.e., a symbolic `dimension<m>` and an exact `f64[2]` entering `[dimension<n>, f64[n]]`) gains an entry
        // guard during lowering. The outer conditional must thread that guard's I/O dependency out of its branches too,
        // so the print after it consumes an I/O token that the outer conditional returns.
        let declared_dimension = DimensionType::new("n", DimensionBounds::positive(Some(8))?);
        let input_dimension = DimensionType::new("m", DimensionBounds::positive(Some(8))?);
        let array_type = ArrayType::new_static(DataType::F64, [2]);
        let inner_branch = || {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            builder.add_input(declared_dimension.clone().into());
            let array = builder.add_input(
                ArrayType::new(DataType::F64, Shape::new(vec![declared_dimension.simplified_dimension()])).into(),
            );
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![array], vec![Placeholder; 2], vec![Placeholder])
        };
        let outer_branch = || {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let true_region = builder.import_region(inner_branch()?.entry_region_ref());
            let false_region = builder.import_region(inner_branch()?.entry_region_ref());
            let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
            let dimension = builder.add_input(input_dimension.clone().into());
            let array = builder.add_input(array_type.clone().into());
            let selected = builder.add_instruction(
                Operation::Condition(ConditionOperation::new()),
                vec![true_region, false_region],
                vec![predicate, dimension, array],
                None,
            )?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![selected], vec![Placeholder; 3], vec![Placeholder])
        };
        assert!(outer_branch()?.effects().classes().is_empty());
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_region = builder.import_region(outer_branch()?.entry_region_ref());
        let false_region = builder.import_region(outer_branch()?.entry_region_ref());
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let dimension = builder.add_input(input_dimension.clone().into());
        let array = builder.add_input(array_type.clone().into());
        let selected = builder.add_instruction(
            Operation::Condition(ConditionOperation::new()),
            vec![true_region, false_region],
            vec![predicate, predicate, dimension, array],
            None,
        )?[0];
        let printed =
            builder.add_instruction(PrintOperation::<ArrayType>::new("after"), Vec::new(), vec![selected], None)?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![printed], vec![Placeholder; 3], vec![Placeholder])?;
        let module = program.to_rendered_mlir(
            "main",
            &LoweringOptions::new()
                .with_input_types(&[
                    ArrayType::scalar(DataType::Boolean),
                    ArrayType::scalar(DataType::I64),
                    array_type.clone(),
                ])
                .with_output_types(&[array_type]),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i1>, %arg1: tensor<i64>, %arg2: tensor<2xf64>) -> tensor<2xf64> {
                    %0 = stablehlo.after_all  : !stablehlo.token
                    %1 = stablehlo.after_all  : !stablehlo.token
                    %2:3 = "stablehlo.if"(%arg0) ({
                      %c = stablehlo.constant dense<2> : tensor<i32>
                      %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                      %4 = stablehlo.pad %arg2, %cst, low = [0], high = [5], interior = [0] : (tensor<2xf64>, tensor<f64>) -> tensor<7xf64>
                      %5 = stablehlo.set_dimension_size %4, %c, dim = 0 : (tensor<7xf64>, tensor<i32>) -> tensor<?xf64, #stablehlo.bounds<7>>
                      %c_0 = stablehlo.constant dense<2> : tensor<i64>
                      %6 = stablehlo.compare EQ, %c_0, %arg1, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      %7 = stablehlo.custom_call @ryft.assert(%6, %arg1, %c_0, %0) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "expected", label_1 = "actual", label_count = 2 : i64, message = "input dimension `n` must have one extent at the entry of `condition`"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                      %8 = stablehlo.after_all %1, %7 : !stablehlo.token
                      %9 = "stablehlo.if"(%arg0) ({
                        %c_1 = stablehlo.constant dense<7> : tensor<i32>
                        %10 = stablehlo.set_dimension_size %5, %c_1, dim = 0 : (tensor<?xf64, #stablehlo.bounds<7>>, tensor<i32>) -> tensor<7xf64>
                        %11 = stablehlo.slice %10 [0:2] : (tensor<7xf64>) -> tensor<2xf64>
                        stablehlo.return %11 : tensor<2xf64>
                      }, {
                        %c_1 = stablehlo.constant dense<7> : tensor<i32>
                        %10 = stablehlo.set_dimension_size %5, %c_1, dim = 0 : (tensor<?xf64, #stablehlo.bounds<7>>, tensor<i32>) -> tensor<7xf64>
                        %11 = stablehlo.slice %10 [0:2] : (tensor<7xf64>) -> tensor<2xf64>
                        stablehlo.return %11 : tensor<2xf64>
                      }) : (tensor<i1>) -> tensor<2xf64>
                      stablehlo.return %9, %7, %8 : tensor<2xf64>, !stablehlo.token, !stablehlo.token
                    }, {
                      %c = stablehlo.constant dense<2> : tensor<i32>
                      %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                      %4 = stablehlo.pad %arg2, %cst, low = [0], high = [5], interior = [0] : (tensor<2xf64>, tensor<f64>) -> tensor<7xf64>
                      %5 = stablehlo.set_dimension_size %4, %c, dim = 0 : (tensor<7xf64>, tensor<i32>) -> tensor<?xf64, #stablehlo.bounds<7>>
                      %c_0 = stablehlo.constant dense<2> : tensor<i64>
                      %6 = stablehlo.compare EQ, %c_0, %arg1, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      %7 = stablehlo.custom_call @ryft.assert(%6, %arg1, %c_0, %0) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "expected", label_1 = "actual", label_count = 2 : i64, message = "input dimension `n` must have one extent at the entry of `condition`"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                      %8 = stablehlo.after_all %1, %7 : !stablehlo.token
                      %9 = "stablehlo.if"(%arg0) ({
                        %c_1 = stablehlo.constant dense<7> : tensor<i32>
                        %10 = stablehlo.set_dimension_size %5, %c_1, dim = 0 : (tensor<?xf64, #stablehlo.bounds<7>>, tensor<i32>) -> tensor<7xf64>
                        %11 = stablehlo.slice %10 [0:2] : (tensor<7xf64>) -> tensor<2xf64>
                        stablehlo.return %11 : tensor<2xf64>
                      }, {
                        %c_1 = stablehlo.constant dense<7> : tensor<i32>
                        %10 = stablehlo.set_dimension_size %5, %c_1, dim = 0 : (tensor<?xf64, #stablehlo.bounds<7>>, tensor<i32>) -> tensor<7xf64>
                        %11 = stablehlo.slice %10 [0:2] : (tensor<7xf64>) -> tensor<2xf64>
                        stablehlo.return %11 : tensor<2xf64>
                      }) : (tensor<i1>) -> tensor<2xf64>
                      stablehlo.return %9, %7, %8 : tensor<2xf64>, !stablehlo.token, !stablehlo.token
                    }) : (tensor<i1>) -> (tensor<2xf64>, !stablehlo.token, !stablehlo.token)
                    %3 = stablehlo.custom_call @ryft.print(%2#0, %2#2) {api_version = 4 : i32, backend_config = {label = "after"}, has_side_effect = true, operand_layouts = [dense<0> : tensor<1xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<2xf64>, !stablehlo.token) -> !stablehlo.token
                    return %2#0 : tensor<2xf64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_keeps_constant_predicates() -> Result<(), Error> {
        // A condition whose predicate input is fed by a staged constant still lowers to `stablehlo.if`. Folding the
        // constant predicate away is the backend's job (i.e., StableHLO canonicalization and XLA's conditional
        // simplification), not ryft's.
        let predicate_type = ArrayType::scalar(DataType::Boolean);
        let input_type = ArrayType::scalar(DataType::F32);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_region = builder.import_program(unproject_plain_program(neg_branch(input_type.clone())));
        let false_region = builder.import_program(unproject_plain_program(identity_branch(input_type.clone())));
        let input = builder.add_input(input_type.clone().into());
        let predicate = builder.add_instruction(OneOperation::new(predicate_type), Vec::new(), vec![], None)?[0];
        let output = builder.add_instruction(
            Operation::Condition(ConditionOperation::new()),
            vec![true_region, false_region],
            vec![predicate, input],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        let stablehlo = program.to_rendered_mlir("main", &LoweringOptions::new())?;

        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f32>) -> tensor<f32> {
                    %c = stablehlo.constant dense<true> : tensor<i1>
                    %0 = "stablehlo.if"(%c) ({
                      %1 = stablehlo.negate %arg0 : tensor<f32>
                      stablehlo.return %1 : tensor<f32>
                    }, {
                      stablehlo.return %arg0 : tensor<f32>
                    }) : (tensor<i1>) -> tensor<f32>
                    return %0 : tensor<f32>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_forwards_dimension_extents() -> Result<(), Error> {
        // Both branches take the runtime extent of a bounded dynamic vector as a first-class dimension input and
        // broadcast a scalar to it, so the extent reaches each branch as an implicitly captured `i64` value.
        let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(9))?);
        let extent_type = DimensionType::from(extent.clone());
        let dynamic_vector_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent.clone())]));
        let scalar_type = ArrayType::scalar(DataType::F32);
        let predicate_type = ArrayType::scalar(DataType::Boolean);

        let branch = |negate: bool| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let branch_extent = builder.add_input(extent_type.clone().into());
            let scalar = builder.add_input(scalar_type.clone().into());
            let scalar = if negate {
                builder.add_instruction(NegOperation::new(), Vec::new(), vec![scalar], None)?[0]
            } else {
                scalar
            };
            let output = builder.add_instruction(
                DynamicBroadcastOperation::new(Vec::new()),
                Vec::new(),
                vec![scalar, branch_extent],
                None,
            )?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![output],
                vec![Placeholder, Placeholder],
                vec![Placeholder],
            )
        };

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_region = builder.import_region(branch(false)?.entry_region_ref());
        let false_region = builder.import_region(branch(true)?.entry_region_ref());
        let vector = builder.add_input(dynamic_vector_type.clone().into());
        let predicate = builder.add_input(predicate_type.clone().into());
        let scalar = builder.add_input(scalar_type.clone().into());
        let extent = builder.add_instruction(
            DimensionSizeOperation::new(&dynamic_vector_type, 0)?,
            Vec::new(),
            vec![vector],
            None,
        )?[0];
        let output = builder.add_instruction(
            Operation::Condition(ConditionOperation::new()),
            vec![true_region, false_region],
            vec![predicate, extent, scalar],
            None,
        )?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![output],
            vec![Placeholder, Placeholder, Placeholder],
            vec![Placeholder],
        )?;
        let stablehlo = program.to_rendered_mlir("main", &LoweringOptions::new())?;

        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<8xf32>, %arg1: tensor<i1>, %arg2: tensor<f32>, %arg3: tensor<i32>) -> (tensor<?xf32, #stablehlo.bounds<8>>, tensor<i64>) {
                    %0 = stablehlo.set_dimension_size %arg0, %arg3, dim = 0 : (tensor<8xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>
                    %1 = stablehlo.get_dimension_size %0, dim = 0 : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
                    %2 = stablehlo.convert %1 : (tensor<i32>) -> tensor<i64>
                    %3 = "stablehlo.if"(%arg1) ({
                      %6 = stablehlo.broadcast_in_dim %arg2, dims = [] : (tensor<f32>) -> tensor<8xf32>
                      %7 = stablehlo.convert %2 : (tensor<i64>) -> tensor<i32>
                      %8 = stablehlo.set_dimension_size %6, %7, dim = 0 : (tensor<8xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>
                      stablehlo.return %8 : tensor<?xf32, #stablehlo.bounds<8>>
                    }, {
                      %6 = stablehlo.negate %arg2 : tensor<f32>
                      %7 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<8xf32>
                      %8 = stablehlo.convert %2 : (tensor<i64>) -> tensor<i32>
                      %9 = stablehlo.set_dimension_size %7, %8, dim = 0 : (tensor<8xf32>, tensor<i32>) -> tensor<?xf32, #stablehlo.bounds<8>>
                      stablehlo.return %9 : tensor<?xf32, #stablehlo.bounds<8>>
                    }) : (tensor<i1>) -> tensor<?xf32, #stablehlo.bounds<8>>
                    %4 = stablehlo.get_dimension_size %3, dim = 0 : (tensor<?xf32, #stablehlo.bounds<8>>) -> tensor<i32>
                    %5 = stablehlo.convert %4 : (tensor<i32>) -> tensor<i64>
                    return %3, %5 : tensor<?xf32, #stablehlo.bounds<8>>, tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_execution_forwards_dimension_inputs() -> Result<(), Error> {
        // Both branches broadcast a scalar to the extent of a first-class dimension input, and both predicate values
        // share one compiled program.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?;
        let extent = DimensionValue::constant(3)?;
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);

        let branch = |negate: bool| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let extent = builder.add_input(extent.r#type().into_owned().into());
            let scalar = builder.add_input(scalar_type.clone().into());
            let scalar = if negate {
                builder.add_instruction(NegOperation::new(), Vec::new(), vec![scalar], None).unwrap()[0]
            } else {
                scalar
            };
            let output = builder
                .add_instruction(DynamicBroadcastOperation::new(Vec::new()), Vec::new(), vec![scalar, extent], None)
                .unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder, Placeholder], vec![Placeholder])
                .unwrap()
        };
        let operation = Operation::Condition(ConditionOperation::new());
        let scalar = f32_scalar(&session, &mesh, 2.0);

        let true_outputs = session.bind(
            operation.clone(),
            [branch(false), branch(true)],
            &[
                Value::Array(boolean_scalar(&session, &mesh, true)),
                Value::Dimension(crate::Dimension::new(extent.clone(), session.clone())),
                Value::Array(scalar.clone()),
            ],
        )?;
        assert_eq!(program_array(&true_outputs[0]).shape(), StaticShape::new(vec![3]));
        assert_eq!(read_first_shard::<f32>(client, program_array(&true_outputs[0])), vec![2.0; 3]);

        let false_outputs = session.bind(
            operation,
            [branch(false), branch(true)],
            &[
                Value::Array(boolean_scalar(&session, &mesh, false)),
                Value::Dimension(crate::Dimension::new(extent, session.clone())),
                Value::Array(scalar),
            ],
        )?;
        assert_eq!(read_first_shard::<f32>(client, program_array(&false_outputs[0])), vec![-2.0; 3]);
        assert_eq!(session.cached_program_count(), 1, "both branch selections must share one compiled executable");
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_returns_branch_effect_tokens() -> Result<(), Error> {
        // A print inside one condition branch makes the lowered `stablehlo.if` return the branch's final effect
        // token as one extra trailing result. Both branches capture the entry token implicitly, the effectful branch
        // returns its print custom call's token, and the pure branch returns the entry token unchanged.
        let predicate_type = ArrayType::scalar(DataType::Boolean);
        let input_type = ArrayType::scalar(DataType::F64);
        let mut true_builder = ProgramBuilder::<Constant, Operation>::new();
        let true_input = true_builder.add_input(input_type.clone().into());
        let printed = true_builder.add_instruction(
            PrintOperation::<ArrayType>::new("taken"),
            Vec::new(),
            vec![true_input],
            None,
        )?[0];
        let negated = true_builder.add_instruction(NegOperation::new(), Vec::new(), vec![printed], None)?[0];
        let true_branch =
            true_builder.build::<Vec<Constant>, Vec<Constant>>(vec![negated], vec![Placeholder], vec![Placeholder])?;

        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_region = builder.import_region(true_branch.entry_region_ref());
        let false_region = builder.import_program(unproject_plain_program(identity_branch(input_type.clone())));
        let predicate = builder.add_input(predicate_type.clone().into());
        let input = builder.add_input(input_type.clone().into());
        let output = builder.add_instruction(
            Operation::Condition(ConditionOperation::new()),
            vec![true_region, false_region],
            vec![predicate, input],
            None,
        )?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![output],
            vec![Placeholder, Placeholder],
            vec![Placeholder],
        )?;
        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;

        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i1>, %arg1: tensor<f64>) -> tensor<f64> {
                    %0 = stablehlo.after_all  : !stablehlo.token
                    %1:2 = "stablehlo.if"(%arg0) ({
                      %2 = stablehlo.custom_call @ryft.print(%arg1, %0) {api_version = 4 : i32, backend_config = {label = "taken"}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<f64>, !stablehlo.token) -> !stablehlo.token
                      %3 = stablehlo.negate %arg1 : tensor<f64>
                      stablehlo.return %3, %2 : tensor<f64>, !stablehlo.token
                    }, {
                      stablehlo.return %arg1, %0 : tensor<f64>, !stablehlo.token
                    }) : (tensor<i1>) -> (tensor<f64>, !stablehlo.token)
                    return %1#0 : tensor<f64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_threads_the_union_of_branch_effect_classes() -> Result<(), Error> {
        // Each branch uses a different ordered class. StableHLO requires identical branch result signatures, so both
        // branches return the union's two tokens while forwarding the untouched entry token for the unused class.
        let scalar_type = ArrayType::scalar(DataType::I64);
        let true_branch = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone().into());
            let predicate = builder.add_instruction(
                Operation::Array(ArrayOperation::Compare(CompareOperation::<ArrayType>::new(
                    ComparisonDirection::Equal,
                ))),
                Vec::new(),
                vec![input, input],
                None,
            )?[0];
            builder.add_instruction(
                AssertOperation::<Type>::new("scalar must equal itself").with_labels(vec!["scalar".to_owned()]),
                Vec::new(),
                vec![predicate, input],
                None,
            )?;
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])?
        };
        let false_branch = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone().into());
            let output =
                builder.add_instruction(PrintOperation::<ArrayType>::new("false"), Vec::new(), vec![input], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_region = builder.import_region(true_branch.entry_region_ref());
        let false_region = builder.import_region(false_branch.entry_region_ref());
        let predicate = builder.add_input(ArrayType::scalar(DataType::Boolean).into());
        let input = builder.add_input(scalar_type.clone().into());
        let output = builder.add_instruction(
            Operation::Condition(ConditionOperation::new()),
            vec![true_region, false_region],
            vec![predicate, input],
            None,
        )?[0];
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![output],
            vec![Placeholder, Placeholder],
            vec![Placeholder],
        )?;
        let stablehlo = program.to_rendered_mlir("main", &LoweringOptions::new())?;

        assert_eq!(
            stablehlo,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i1>, %arg1: tensor<i64>) -> tensor<i64> {
                    %0 = stablehlo.after_all  : !stablehlo.token
                    %1 = stablehlo.after_all  : !stablehlo.token
                    %2:3 = "stablehlo.if"(%arg0) ({
                      %3 = stablehlo.compare EQ, %arg1, %arg1, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      %4 = stablehlo.custom_call @ryft.assert(%3, %arg1, %0) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "scalar", label_count = 1 : i64, message = "scalar must equal itself"}, has_side_effect = true} : (tensor<i1>, tensor<i64>, !stablehlo.token) -> !stablehlo.token
                      stablehlo.return %arg1, %4, %1 : tensor<i64>, !stablehlo.token, !stablehlo.token
                    }, {
                      %3 = stablehlo.custom_call @ryft.print(%arg1, %1) {api_version = 4 : i32, backend_config = {label = "false"}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<i64>, !stablehlo.token) -> !stablehlo.token
                      stablehlo.return %arg1, %0, %3 : tensor<i64>, !stablehlo.token, !stablehlo.token
                    }) : (tensor<i1>) -> (tensor<i64>, !stablehlo.token, !stablehlo.token)
                    return %2#0 : tensor<i64>
                  }
                }
            "#},
        );
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_execution() -> Result<(), Error> {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?;
        let vector_type = replicated_vector_type(&mesh, 4);

        let doubled = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 1], vec![Placeholder; 1])?
        };
        let squared = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let output = builder.add_instruction(MulOperation::new(), Vec::new(), vec![input, input], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 1], vec![Placeholder; 1])?
        };
        let operation = Operation::Condition(ConditionOperation::new());

        let input = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]);
        let true_outputs = session.bind(
            operation.clone(),
            [doubled.clone(), squared.clone()],
            &[Value::Array(boolean_scalar(&session, &mesh, true)), Value::Array(input.clone())],
        )?;
        assert_eq!(read_first_shard::<f32>(client, program_array(&true_outputs[0])), vec![2.0, 4.0, 6.0, 8.0]);

        let false_outputs = session.bind(
            operation,
            [doubled, squared],
            &[Value::Array(boolean_scalar(&session, &mesh, false)), Value::Array(input)],
        )?;
        assert_eq!(read_first_shard::<f32>(client, program_array(&false_outputs[0])), vec![1.0, 4.0, 9.0, 16.0]);
        assert_eq!(session.cached_program_count(), 1, "both predicate values must share one compiled executable");
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_execution_transposed_without_cotangent_outputs_runs_backward_effects()
    -> Result<(), Error> {
        let scalar_type = ArrayType::scalar(DataType::F64);
        let predicate_type = ArrayType::scalar(DataType::Boolean);
        let branch = |label| {
            let mut backward = ProgramBuilder::<Constant, Operation>::new();
            let seed = backward.add_input(scalar_type.clone().into());
            backward.add_instruction(PrintOperation::<ArrayType>::new(label), Vec::new(), vec![seed], None)?;
            let zero = backward.add_instruction(ZeroOperation::new(scalar_type.clone()), Vec::new(), vec![], None)?[0];
            let backward =
                backward.build::<Vec<Constant>, Vec<Constant>>(vec![zero], vec![Placeholder], vec![Placeholder])?;
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let backward = builder.import_region(backward.entry_region_ref());
            let input = builder.add_input(scalar_type.clone().into());
            let output = builder.add_instruction(
                CompositeTransposeOperation::<Constant, Operation>::from_backward_region(
                    0,
                    vec![scalar_type.clone().into()],
                    vec![scalar_type.clone().into()],
                ),
                vec![backward],
                vec![input],
                None,
            )?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_branch = builder.import_region(branch("true backward")?.entry_region_ref());
        let false_branch = builder.import_region(branch("false backward")?.entry_region_ref());
        let predicate = builder.add_input(predicate_type.clone().into());
        let input = builder.add_input(scalar_type.clone().into());
        let output = builder.add_instruction(
            Operation::Condition(ConditionOperation::new()),
            vec![true_branch, false_branch],
            vec![predicate, input],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        let transposed = program.entry_region_ref().transpose(&[1], &[], &[])?;
        assert_eq!(transposed.cotangents(), &[TransposedProgramCotangent::Zero]);
        let program = transposed.into_program();
        assert_eq!(
            program.to_string(),
            indoc! {r#"
                lambda %0:f64[], %1:bool[] .
                let () = condition %1 %0 [
                    true={
                        lambda %0:f64[] .
                        let %1:f64[] = print [label=true backward] %0
                            %2:f64[] = zero [type=f64[]]
                        in ()
                    },
                    false={
                        lambda %0:f64[] .
                        let %1:f64[] = print [label=false backward] %0
                            %2:f64[] = zero [type=f64[]]
                        in ()
                    },
                ]
                in ()"#},
        );
        let module = program.as_ref().to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f64>, %arg1: tensor<i1>) {
                    %0 = stablehlo.after_all  : !stablehlo.token
                    %1 = "stablehlo.if"(%arg1) ({
                      %2 = stablehlo.custom_call @ryft.print(%arg0, %0) {api_version = 4 : i32, backend_config = {label = "true backward"}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<f64>, !stablehlo.token) -> !stablehlo.token
                      stablehlo.return %2 : !stablehlo.token
                    }, {
                      %2 = stablehlo.custom_call @ryft.print(%arg0, %0) {api_version = 4 : i32, backend_config = {label = "false backward"}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<f64>, !stablehlo.token) -> !stablehlo.token
                      stablehlo.return %2 : !stablehlo.token
                    }) : (tensor<i1>) -> !stablehlo.token
                    return
                  }
                }
                "#},
        );
        let client = execution_client();
        for (predicate, expected) in [(true, "true backward: 7.0"), (false, "false backward: 7.0")] {
            assert_eq!(
                execute_module_without_outputs(
                    client,
                    &module,
                    &[(&7f64.to_ne_bytes(), BufferType::F64), (&[u8::from(predicate)], BufferType::Predicate)],
                )?,
                vec![expected],
            );
        }
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_execution_without_outputs_keeps_selected_effects_in_order() -> Result<(), Error> {
        // An empty data flow boundary must retain the selected branch's effects and sequence later effects after it.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let branch = |label| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone().into());
            builder.add_instruction(PrintOperation::<ArrayType>::new(label), Vec::new(), vec![input], None)?;
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![], vec![Placeholder], vec![])
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_branch = builder.import_region(branch("true")?.entry_region_ref());
        let false_branch = builder.import_region(branch("false")?.entry_region_ref());
        let predicate_type = ArrayType::scalar(DataType::Boolean);
        let predicate = builder.add_input(predicate_type.clone().into());
        let input = builder.add_input(scalar_type.clone().into());
        let outputs = builder.add_instruction(
            Operation::Condition(ConditionOperation::new()),
            vec![true_branch, false_branch],
            vec![predicate, input],
            None,
        )?;
        assert_eq!(outputs.len(), 0);
        builder.add_instruction(PrintOperation::<ArrayType>::new("after"), Vec::new(), vec![input], None)?;
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(vec![], vec![Placeholder; 2], vec![])?;
        let module = program.to_rendered_mlir("main", &LoweringOptions::new())?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<i1>, %arg1: tensor<f64>) {
                    %0 = stablehlo.after_all  : !stablehlo.token
                    %1 = "stablehlo.if"(%arg0) ({
                      %3 = stablehlo.custom_call @ryft.print(%arg1, %0) {api_version = 4 : i32, backend_config = {label = "true"}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<f64>, !stablehlo.token) -> !stablehlo.token
                      stablehlo.return %3 : !stablehlo.token
                    }, {
                      %3 = stablehlo.custom_call @ryft.print(%arg1, %0) {api_version = 4 : i32, backend_config = {label = "false"}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<f64>, !stablehlo.token) -> !stablehlo.token
                      stablehlo.return %3 : !stablehlo.token
                    }) : (tensor<i1>) -> !stablehlo.token
                    %2 = stablehlo.custom_call @ryft.print(%arg1, %1) {api_version = 4 : i32, backend_config = {label = "after"}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<f64>, !stablehlo.token) -> !stablehlo.token
                    return
                  }
                }
            "#},
        );
        let client = execution_client();
        for (predicate, expected) in [(true, "true: 7.0"), (false, "false: 7.0")] {
            assert_eq!(
                execute_module_without_outputs(
                    client,
                    &module,
                    &[(&[u8::from(predicate)], BufferType::Predicate), (&7f64.to_ne_bytes(), BufferType::F64)],
                )?,
                vec![expected, "after: 7.0"],
            );
        }
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_converts_a_refined_static_branch_input_to_its_bounded_branch_input_type()
    -> Result<(), Error> {
        // A branch input only needs to refine its branch input type, so a static `f64[3]` input feeds a branch input
        // with the bounded dynamic type `f64[rows]`. The output takes the static extent that the inputs establish for
        // `rows`, so the bounded branch output is sliced back to `f64[3]`. The taken branch computes `a + b`.
        let static_type = ArrayType::new_static(DataType::F64, [3]);
        let branch_input_type = ArrayType::new(DataType::F64, Shape::new(vec![dynamic_dimension("rows", Some(5))]));
        let branch = |add: bool| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let first = builder.add_input(branch_input_type.clone().into());
            let second = builder.add_input(branch_input_type.clone().into());
            let output = if add {
                builder.add_instruction(AddOperation::<ArrayType>::new(), Vec::new(), vec![first, second], None)?[0]
            } else {
                first
            };
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_branch = builder.import_region(branch(true)?.entry_region_ref());
        let false_branch = builder.import_region(branch(false)?.entry_region_ref());
        let predicate = builder.add_constant(Constant::Boolean(true));
        let dynamic_input = builder.add_input(branch_input_type.clone().into());
        let static_input = builder.add_input(static_type.into());
        let output = builder.add_instruction(
            Operation::Condition(ConditionOperation::new()),
            vec![true_branch, false_branch],
            vec![predicate, dynamic_input, static_input],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        assert_eq!(program.output_types(), vec![Type::Array(ArrayType::new_static(DataType::F64, [3]))]);
        assert_eq!(
            execute_mixed_program(
                execution_client(),
                &program,
                &[
                    MixedValue::Array(vec![1.0, 2.0, 3.0, 0.0], vec![4]),
                    MixedValue::Array(vec![10.0, 20.0, 30.0], vec![3]),
                ],
                &[3],
                None,
            )?,
            vec![MixedValue::Array(vec![11.0, 22.0, 33.0], vec![3])],
        );
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_execution_eagerly_converts_refined_static_branch_inputs() -> Result<(), Error> {
        // Eager compilation attaches the branches as provided. Their bounded `f32[rows]` input type is refined by the
        // static `f32[4]` input, so the eagerly executed output takes the refined static type rather than the bounded
        // branch output type.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?;
        let rows = DimensionVariable::new("rows", DimensionBounds::positive(Some(8))?);
        let branch_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(rows)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))?;
        let branch = |squares: bool| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(branch_type.clone().into());
            let output = if squares {
                builder.add_instruction(MulOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0]
            } else {
                builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0]
            };
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 1], vec![Placeholder; 1])
                .unwrap()
        };

        let outputs = session.bind(
            Operation::Condition(ConditionOperation::new()),
            [branch(false), branch(true)],
            &[
                Value::Array(boolean_scalar(&session, &mesh, false)),
                Value::Array(f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0])),
            ],
        )?;
        assert_eq!(program_array(&outputs[0]).shape(), StaticShape::new(vec![4]));
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![1.0, 4.0, 9.0, 16.0]);
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_execution_normalizes_retained_branch_signatures() -> Result<(), Error> {
        let extent_type = DimensionType::new("extent", DimensionBounds::positive(Some(8))?);
        let dynamic_type = ArrayType::new(DataType::F64, Shape::new(vec![extent_type.dimension().clone()]));
        let static_type = ArrayType::new_static(DataType::F64, [3]);
        let client = execution_client();
        ensure_assertion_handler_is_registered(client)?;
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        builder.add_input(extent_type.clone().into());
        let input = builder.add_input(dynamic_type.clone().into());
        let true_branch =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder; 2], vec![Placeholder])?;
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        builder.add_input(extent_type.clone().into());
        builder.add_input(dynamic_type.into());
        let output = builder.add_instruction(ZeroOperation::new(static_type.clone()), Vec::new(), Vec::new(), None)?[0];
        let false_branch =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        for predicate_value in [false, true] {
            // The broad first-class dimension and static array share an extent relationship that structural
            // specialization cannot replace. Direct construction retains both declared branch programs, whose declared
            // outputs (i.e., `f64[extent]` and `f64[3]`) agree only after input refinement.
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let regions = vec![
                builder.import_region(true_branch.entry_region_ref()),
                builder.import_region(false_branch.entry_region_ref()),
            ];
            let predicate = builder.add_constant(Constant::Boolean(predicate_value));
            let extent = builder.add_input(extent_type.clone().into());
            let input = builder.add_input(static_type.clone().into());
            let output =
                builder.add_instruction(ConditionOperation::new(), regions, vec![predicate, extent, input], None)?[0];
            let program =
                builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
            assert_eq!(program.output_types(), vec![Type::Array(static_type.clone())]);
            let expected = if predicate_value { vec![1.0, 2.0, 3.0] } else { vec![0.0; 3] };
            assert_eq!(
                execute_mixed_program(
                    client,
                    &program,
                    &[MixedValue::Dimension(3), MixedValue::Array(vec![1.0, 2.0, 3.0], vec![3])],
                    &[],
                    None,
                )?,
                vec![MixedValue::Array(expected, vec![3])],
            );

            // Lowering retypes each branch input independently, so only the entry guard rejects a dimension that
            // disagrees with the static array extent, before either branch runs.
            let error = execute_mixed_program(
                client,
                &program,
                &[MixedValue::Dimension(4), MixedValue::Array(vec![1.0, 2.0, 3.0], vec![3])],
                &[],
                None,
            )
            .unwrap_err()
            .to_string();
            // The runtime appends its own context to the assertion message.
            assert!(
                error.contains("input dimension `extent` must have one extent at the entry of `condition`"),
                "{error}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_execution_bounded_dynamic_and_zero_space_outputs() -> Result<(), Error> {
        // Both branches return a bounded dynamic `f64[extent]` and an empty `f64[0]`. The dynamic output keeps its
        // runtime extent at every extent that its bound admits, including zero and the largest one, and the empty
        // output stays empty whichever branch runs.
        let extent_type = DimensionType::new("extent", DimensionBounds::non_negative(Some(9))?);
        let scalar_type = ArrayType::scalar(DataType::F64);
        let empty_type = ArrayType::new_static(DataType::F64, [0]);
        let branch = |negate: bool| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let extent = builder.add_input(extent_type.clone().into());
            let scalar = builder.add_input(scalar_type.clone().into());
            let (scalar, empty) = if negate {
                let scalar = builder.add_instruction(NegOperation::new(), Vec::new(), vec![scalar], None)?[0];
                let empty =
                    builder.add_instruction(ZeroOperation::new(empty_type.clone()), Vec::new(), Vec::new(), None)?[0];
                (scalar, empty)
            } else {
                let empty =
                    builder.add_instruction(OneOperation::new(empty_type.clone()), Vec::new(), Vec::new(), None)?[0];
                (scalar, empty)
            };
            let vector = builder.add_instruction(
                DynamicBroadcastOperation::new(Vec::new()),
                Vec::new(),
                vec![scalar, extent],
                None,
            )?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![vector, empty],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_region = builder.import_region(branch(false)?.entry_region_ref());
        let false_region = builder.import_region(branch(true)?.entry_region_ref());
        let selector = builder.add_input(scalar_type.clone().into());
        let extent = builder.add_input(extent_type.into());
        let scalar = builder.add_input(scalar_type.into());
        let predicate = positive(&mut builder, selector)?;
        let outputs = builder
            .add_instruction(
                Operation::Condition(ConditionOperation::new()),
                vec![true_region, false_region],
                vec![predicate, extent, scalar],
                None,
            )?
            .to_vec();
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 3], vec![Placeholder; 2])?;
        assert_eq!(
            program.to_string(),
            indoc! {r#"
                lambda %0:f64[], %1:dimension<extent ∈ [0, 9)>, %2:f64[] .
                let %3:f64[] = zero_like %0
                    %4:bool[] = compare [direction=GreaterThan] %0 %3
                    %5:f64[extent], %6:f64[0] = condition %4 %1 %2 [
                        true={
                            lambda %0:dimension<extent ∈ [0, 9)>, %1:f64[] .
                            let %2:f64[0] = one [type=f64[0]]
                                %3:f64[extent] = broadcast [output_axes=[]] %1 %0
                            in (%3, %2)
                        },
                        false={
                            lambda %0:dimension<extent ∈ [0, 9)>, %1:f64[] .
                            let %2:f64[] = neg %1
                                %3:f64[0] = zero [type=f64[0]]
                                %4:f64[extent] = broadcast [output_axes=[]] %2 %0
                            in (%4, %3)
                        },
                    ]
                in (%5, %6)"#},
        );
        assert_eq!(
            lowered_mixed_module(&program)?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f64>, %arg1: tensor<i64>, %arg2: tensor<f64>) -> (tensor<?xf64, #stablehlo.bounds<8>>, tensor<0xf64>, tensor<i64>) {
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %0 = stablehlo.compare GT, %arg0, %cst, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                    %1:2 = "stablehlo.if"(%0) ({
                      %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                      %4 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f64>) -> tensor<0xf64>
                      %5 = stablehlo.broadcast_in_dim %arg2, dims = [] : (tensor<f64>) -> tensor<8xf64>
                      %6 = stablehlo.convert %arg1 : (tensor<i64>) -> tensor<i32>
                      %7 = stablehlo.set_dimension_size %5, %6, dim = 0 : (tensor<8xf64>, tensor<i32>) -> tensor<?xf64, #stablehlo.bounds<8>>
                      stablehlo.return %7, %4 : tensor<?xf64, #stablehlo.bounds<8>>, tensor<0xf64>
                    }, {
                      %4 = stablehlo.negate %arg2 : tensor<f64>
                      %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                      %5 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f64>) -> tensor<0xf64>
                      %6 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f64>) -> tensor<8xf64>
                      %7 = stablehlo.convert %arg1 : (tensor<i64>) -> tensor<i32>
                      %8 = stablehlo.set_dimension_size %6, %7, dim = 0 : (tensor<8xf64>, tensor<i32>) -> tensor<?xf64, #stablehlo.bounds<8>>
                      stablehlo.return %8, %5 : tensor<?xf64, #stablehlo.bounds<8>>, tensor<0xf64>
                    }) : (tensor<i1>) -> (tensor<?xf64, #stablehlo.bounds<8>>, tensor<0xf64>)
                    %2 = stablehlo.get_dimension_size %1#0, dim = 0 : (tensor<?xf64, #stablehlo.bounds<8>>) -> tensor<i32>
                    %3 = stablehlo.convert %2 : (tensor<i32>) -> tensor<i64>
                    return %1#0, %1#1, %3 : tensor<?xf64, #stablehlo.bounds<8>>, tensor<0xf64>, tensor<i64>
                  }
                }
            "#},
        );
        let client = execution_client();
        for (selector, value) in [(1.0, 7.0), (-1.0, -7.0)] {
            for extent in [0, 1, 8] {
                assert_eq!(
                    execute_mixed_program(
                        client,
                        &program,
                        &[
                            MixedValue::Array(vec![selector], vec![]),
                            MixedValue::Dimension(extent),
                            MixedValue::Array(vec![7.0], vec![]),
                        ],
                        &[],
                        None,
                    )?,
                    vec![
                        MixedValue::Array(vec![value; extent as usize], vec![extent as u64]),
                        MixedValue::Array(Vec::new(), vec![0]),
                        MixedValue::Dimension(extent),
                    ],
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_execution_returns_equal_bounded_dynamic_outputs() -> Result<(), Error> {
        // Each branch returns one bounded dynamic value twice, and the program returns both condition outputs. Each
        // output must keep its own runtime extent at the executable boundary.
        let extent_type = DimensionType::new("extent", DimensionBounds::non_negative(Some(9))?);
        let scalar_type = ArrayType::scalar(DataType::F64);
        let branch = |negate: bool| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let extent = builder.add_input(extent_type.clone().into());
            let scalar = builder.add_input(scalar_type.clone().into());
            let scalar = if negate {
                builder.add_instruction(NegOperation::new(), Vec::new(), vec![scalar], None)?[0]
            } else {
                scalar
            };
            let vector = builder.add_instruction(
                DynamicBroadcastOperation::new(Vec::new()),
                Vec::new(),
                vec![scalar, extent],
                None,
            )?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![vector, vector],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_region = builder.import_region(branch(false)?.entry_region_ref());
        let false_region = builder.import_region(branch(true)?.entry_region_ref());
        let selector = builder.add_input(scalar_type.clone().into());
        let extent = builder.add_input(extent_type.into());
        let scalar = builder.add_input(scalar_type.into());
        let predicate = positive(&mut builder, selector)?;
        let outputs = builder
            .add_instruction(
                Operation::Condition(ConditionOperation::new()),
                vec![true_region, false_region],
                vec![predicate, extent, scalar],
                None,
            )?
            .to_vec();
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 3], vec![Placeholder; 2])?;
        assert_eq!(
            program.to_string(),
            indoc! {r#"
                lambda %0:f64[], %1:dimension<extent ∈ [0, 9)>, %2:f64[] .
                let %3:f64[] = zero_like %0
                    %4:bool[] = compare [direction=GreaterThan] %0 %3
                    %5:f64[extent], %6:f64[extent] = condition %4 %1 %2 [
                        true={
                            lambda %0:dimension<extent ∈ [0, 9)>, %1:f64[] .
                            let %2:f64[extent] = broadcast [output_axes=[]] %1 %0
                            in (%2, %2)
                        },
                        false={
                            lambda %0:dimension<extent ∈ [0, 9)>, %1:f64[] .
                            let %2:f64[] = neg %1
                                %3:f64[extent] = broadcast [output_axes=[]] %2 %0
                            in (%3, %3)
                        },
                    ]
                in (%5, %6)"#},
        );
        assert_eq!(
            lowered_mixed_module(&program)?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f64>, %arg1: tensor<i64>, %arg2: tensor<f64>) -> (tensor<?xf64, #stablehlo.bounds<8>>, tensor<?xf64, #stablehlo.bounds<8>>, tensor<i64>, tensor<i64>) {
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %0 = stablehlo.compare GT, %arg0, %cst, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                    %1:2 = "stablehlo.if"(%0) ({
                      %7 = stablehlo.broadcast_in_dim %arg2, dims = [] : (tensor<f64>) -> tensor<8xf64>
                      %8 = stablehlo.convert %arg1 : (tensor<i64>) -> tensor<i32>
                      %9 = stablehlo.set_dimension_size %7, %8, dim = 0 : (tensor<8xf64>, tensor<i32>) -> tensor<?xf64, #stablehlo.bounds<8>>
                      stablehlo.return %9, %9 : tensor<?xf64, #stablehlo.bounds<8>>, tensor<?xf64, #stablehlo.bounds<8>>
                    }, {
                      %7 = stablehlo.negate %arg2 : tensor<f64>
                      %8 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f64>) -> tensor<8xf64>
                      %9 = stablehlo.convert %arg1 : (tensor<i64>) -> tensor<i32>
                      %10 = stablehlo.set_dimension_size %8, %9, dim = 0 : (tensor<8xf64>, tensor<i32>) -> tensor<?xf64, #stablehlo.bounds<8>>
                      stablehlo.return %10, %10 : tensor<?xf64, #stablehlo.bounds<8>>, tensor<?xf64, #stablehlo.bounds<8>>
                    }) : (tensor<i1>) -> (tensor<?xf64, #stablehlo.bounds<8>>, tensor<?xf64, #stablehlo.bounds<8>>)
                    %2:2 = stablehlo.optimization_barrier %1#0, %1#1 : tensor<?xf64, #stablehlo.bounds<8>>, tensor<?xf64, #stablehlo.bounds<8>>
                    %3 = stablehlo.get_dimension_size %1#0, dim = 0 : (tensor<?xf64, #stablehlo.bounds<8>>) -> tensor<i32>
                    %4 = stablehlo.convert %3 : (tensor<i32>) -> tensor<i64>
                    %5 = stablehlo.get_dimension_size %1#1, dim = 0 : (tensor<?xf64, #stablehlo.bounds<8>>) -> tensor<i32>
                    %6 = stablehlo.convert %5 : (tensor<i32>) -> tensor<i64>
                    return %2#0, %2#1, %4, %6 : tensor<?xf64, #stablehlo.bounds<8>>, tensor<?xf64, #stablehlo.bounds<8>>, tensor<i64>, tensor<i64>
                  }
                }
            "#},
        );
        let client = execution_client();
        for (selector, extent, value) in [(1.0, 3, 7.0), (-1.0, 5, -7.0)] {
            assert_eq!(
                execute_mixed_program(
                    client,
                    &program,
                    &[
                        MixedValue::Array(vec![selector], vec![]),
                        MixedValue::Dimension(extent),
                        MixedValue::Array(vec![7.0], vec![]),
                    ],
                    &[],
                    None,
                )?,
                vec![
                    MixedValue::Array(vec![value; extent as usize], vec![extent as u64]),
                    MixedValue::Array(vec![value; extent as usize], vec![extent as u64]),
                    MixedValue::Dimension(extent),
                    MixedValue::Dimension(extent),
                ],
            );
        }
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_execution_skips_assertions_of_the_untaken_branch() -> Result<(), Error> {
        // The `false` branch asserts that the selector is positive, which fails exactly when that branch is selected.
        // The assertion must not run when the `true` branch is selected.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let true_branch = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let selector = builder.add_input(scalar_type.clone().into());
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![selector], vec![Placeholder], vec![Placeholder])?
        };
        let false_branch = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let selector = builder.add_input(scalar_type.clone().into());
            let predicate = positive(&mut builder, selector)?;
            builder.add_instruction(
                AssertOperation::<Type>::new("selector must be positive").with_labels(vec!["selector".to_owned()]),
                Vec::new(),
                vec![predicate, selector],
                None,
            )?;
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![selector], vec![Placeholder], vec![Placeholder])?
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_region = builder.import_region(true_branch.entry_region_ref());
        let false_region = builder.import_region(false_branch.entry_region_ref());
        let selector = builder.add_input(scalar_type.into());
        let predicate = positive(&mut builder, selector)?;
        let output = builder.add_instruction(
            Operation::Condition(ConditionOperation::new()),
            vec![true_region, false_region],
            vec![predicate, selector],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        assert_eq!(
            program.to_string(),
            indoc! {r#"
                lambda %0:f64[] .
                let %1:f64[] = zero_like %0
                    %2:bool[] = compare [direction=GreaterThan] %0 %1
                    %3:f64[] = condition %2 %0 [
                        true={
                            lambda %0:f64[] .
                            in (%0)
                        },
                        false={
                            lambda %0:f64[] .
                            let %1:f64[] = zero_like %0
                                %2:bool[] = compare [direction=GreaterThan] %0 %1
                                () = assert [message="selector must be positive", labels=["selector"]] %2 %0
                            in (%0)
                        },
                    ]
                in (%3)"#},
        );
        assert_eq!(
            lowered_mixed_module(&program)?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f64>) -> tensor<f64> {
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %0 = stablehlo.compare GT, %arg0, %cst, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                    %1 = stablehlo.after_all  : !stablehlo.token
                    %2 = stablehlo.after_all  : !stablehlo.token
                    %3:3 = "stablehlo.if"(%0) ({
                      stablehlo.return %arg0, %1, %2 : tensor<f64>, !stablehlo.token, !stablehlo.token
                    }, {
                      %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                      %4 = stablehlo.compare GT, %arg0, %cst_0, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                      %5 = stablehlo.custom_call @ryft.assert(%4, %arg0, %1) {api_version = 4 : i32, backend_config = {kind = "generic", label_0 = "selector", label_count = 1 : i64, message = "selector must be positive"}, has_side_effect = true} : (tensor<i1>, tensor<f64>, !stablehlo.token) -> !stablehlo.token
                      stablehlo.return %arg0, %5, %2 : tensor<f64>, !stablehlo.token, !stablehlo.token
                    }) : (tensor<i1>) -> (tensor<f64>, !stablehlo.token, !stablehlo.token)
                    return %3#0 : tensor<f64>
                  }
                }
            "#},
        );
        let client = execution_client();
        assert_eq!(
            execute_mixed_program(client, &program, &[MixedValue::Array(vec![2.0], vec![])], &[], None)?,
            vec![MixedValue::Array(vec![2.0], vec![])],
        );
        let error = execute_mixed_program(client, &program, &[MixedValue::Array(vec![-2.0], vec![])], &[], None)
            .unwrap_err()
            .to_string();
        // The runtime appends its own context to the assertion message.
        assert!(error.contains("assertion failed: selector must be positive; selector=-2"), "{error}");
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_execution_nested_in_while() -> Result<(), Error> {
        // A loop body selects one of two printing branches per iteration. The loop must thread the ordered I/O token
        // through the condition, so that the prints appear once per iteration and in iteration order.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let print_branch = |label| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let index = builder.add_input(scalar_type.clone().into());
            let index =
                builder.add_instruction(PrintOperation::<ArrayType>::new(label), Vec::new(), vec![index], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![index], vec![Placeholder], vec![Placeholder])
        };
        let loop_condition = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let index = builder.add_input(scalar_type.clone().into());
            let limit = builder.add_input(scalar_type.clone().into());
            let predicate = builder.add_instruction(
                compare(ComparisonDirection::LessThan),
                Vec::new(),
                vec![index, limit],
                None,
            )?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![predicate], vec![Placeholder; 2], vec![Placeholder])?
        };
        let loop_body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let first_region = builder.import_region(print_branch("first")?.entry_region_ref());
            let later_region = builder.import_region(print_branch("later")?.entry_region_ref());
            let index = builder.add_input(scalar_type.clone().into());
            let limit = builder.add_input(scalar_type.clone().into());
            let one = builder.add_instruction(OneLikeOperation::<ArrayType>::new(), Vec::new(), vec![index], None)?[0];
            let is_first =
                builder.add_instruction(compare(ComparisonDirection::LessThan), Vec::new(), vec![index, one], None)?[0];
            let index = builder.add_instruction(
                Operation::Condition(ConditionOperation::new()),
                vec![first_region, later_region],
                vec![is_first, index],
                None,
            )?[0];
            let next = builder.add_instruction(AddOperation::new(), Vec::new(), vec![index, one], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![next, limit],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )?
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let condition_region = builder.import_region(loop_condition.entry_region_ref());
        let body_region = builder.import_region(loop_body.entry_region_ref());
        let index = builder.add_input(scalar_type.clone().into());
        let limit = builder.add_input(scalar_type.into());
        let output = builder.add_instruction(
            Operation::While(WhileOperation::new()),
            vec![condition_region, body_region],
            vec![index, limit],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        assert_eq!(
            program.to_string(),
            indoc! {r#"
                lambda %0:f64[], %1:f64[] .
                let %2:f64[], %3:f64[] = while %0 %1 [
                    condition={
                        lambda %0:f64[], %1:f64[] .
                        let %2:bool[] = compare [direction=LessThan] %0 %1
                        in (%2)
                    },
                    body={
                        lambda %0:f64[], %1:f64[] .
                        let %2:f64[] = one_like %0
                            %3:bool[] = compare [direction=LessThan] %0 %2
                            %4:f64[] = condition %3 %0 [
                                true={
                                    lambda %0:f64[] .
                                    let %1:f64[] = print [label=first] %0
                                    in (%1)
                                },
                                false={
                                    lambda %0:f64[] .
                                    let %1:f64[] = print [label=later] %0
                                    in (%1)
                                },
                            ]
                            %5:f64[] = add %4 %2
                        in (%5, %1)
                    },
                ]
                in (%2)"#},
        );
        assert_eq!(
            lowered_mixed_module(&program)?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f64>, %arg1: tensor<f64>) -> tensor<f64> {
                    %0 = stablehlo.after_all  : !stablehlo.token
                    %1:3 = stablehlo.while(%iterArg = %arg0, %iterArg_0 = %arg1, %iterArg_1 = %0) : tensor<f64>, tensor<f64>, !stablehlo.token
                    cond {
                      %2 = stablehlo.compare LT, %iterArg, %iterArg_0, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                      stablehlo.return %2 : tensor<i1>
                    } do {
                      %cst = stablehlo.constant dense<1.000000e+00> : tensor<f64>
                      %2 = stablehlo.compare LT, %iterArg, %cst, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                      %3:2 = "stablehlo.if"(%2) ({
                        %5 = stablehlo.custom_call @ryft.print(%iterArg, %iterArg_1) {api_version = 4 : i32, backend_config = {label = "first"}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<f64>, !stablehlo.token) -> !stablehlo.token
                        stablehlo.return %iterArg, %5 : tensor<f64>, !stablehlo.token
                      }, {
                        %5 = stablehlo.custom_call @ryft.print(%iterArg, %iterArg_1) {api_version = 4 : i32, backend_config = {label = "later"}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<f64>, !stablehlo.token) -> !stablehlo.token
                        stablehlo.return %iterArg, %5 : tensor<f64>, !stablehlo.token
                      }) : (tensor<i1>) -> (tensor<f64>, !stablehlo.token)
                      %4 = stablehlo.add %3#0, %cst : tensor<f64>
                      stablehlo.return %4, %iterArg_0, %3#1 : tensor<f64>, tensor<f64>, !stablehlo.token
                    }
                    return %1#0 : tensor<f64>
                  }
                }
            "#},
        );
        let client = execution_client();
        ensure_print_handler_is_registered(client)?;
        let prints = PrintCapture::new();
        let outputs = execute_mixed_program(
            client,
            &program,
            &[MixedValue::Array(vec![0.0], vec![]), MixedValue::Array(vec![3.0], vec![])],
            &[],
            Some(&prints),
        );
        let lines = prints.take_lines();
        assert_eq!(outputs?, vec![MixedValue::Array(vec![3.0], vec![])]);
        assert_eq!(lines, vec!["first: 0.0", "later: 1.0", "later: 2.0"]);
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_execution_nested_in_scan() -> Result<(), Error> {
        // A scan body adds positive items to its carry and subtracts the others, printing each item from the selected
        // branch. The scan must thread the ordered I/O token through the condition, so that the prints appear in item
        // order.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let branch = |label, add: bool| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let carry = builder.add_input(scalar_type.clone().into());
            let item = builder.add_input(scalar_type.clone().into());
            let item =
                builder.add_instruction(PrintOperation::<ArrayType>::new(label), Vec::new(), vec![item], None)?[0];
            let carry = if add {
                builder.add_instruction(AddOperation::new(), Vec::new(), vec![carry, item], None)?[0]
            } else {
                builder.add_instruction(SubOperation::new(), Vec::new(), vec![carry, item], None)?[0]
            };
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![carry], vec![Placeholder; 2], vec![Placeholder])
        };
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let true_region = builder.import_region(branch("positive", true)?.entry_region_ref());
            let false_region = builder.import_region(branch("non_positive", false)?.entry_region_ref());
            builder.add_input(ArrayType::scalar(DataType::I64).into());
            let carry = builder.add_input(scalar_type.clone().into());
            let item = builder.add_input(scalar_type.clone().into());
            let predicate = positive(&mut builder, item)?;
            let carry = builder.add_instruction(
                Operation::Condition(ConditionOperation::new()),
                vec![true_region, false_region],
                vec![predicate, carry, item],
                None,
            )?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(
                vec![carry, carry],
                vec![Placeholder; 3],
                vec![Placeholder; 2],
            )?
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let body_region = builder.import_region(body.entry_region_ref());
        let initial = builder.add_input(scalar_type.into());
        let items = builder.add_input(ArrayType::new_static(DataType::F64, [3]).into());
        let outputs = builder
            .add_instruction(Operation::Scan(ScanOperation::new(1, 3)), vec![body_region], vec![initial, items], None)?
            .to_vec();
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(outputs, vec![Placeholder; 2], vec![Placeholder; 2])?;
        assert_eq!(
            program.to_string(),
            indoc! {r#"
                lambda %0:f64[], %1:f64[3] .
                let %2:f64[], %3:f64[3] = scan [carry_count=1, iteration_count=3, reverse=false] %0 %1 [
                    body={
                        lambda %0:i64[], %1:f64[], %2:f64[] .
                        let %3:f64[] = zero_like %2
                            %4:bool[] = compare [direction=GreaterThan] %2 %3
                            %5:f64[] = condition %4 %1 %2 [
                                true={
                                    lambda %0:f64[], %1:f64[] .
                                    let %2:f64[] = print [label=positive] %1
                                        %3:f64[] = add %0 %2
                                    in (%3)
                                },
                                false={
                                    lambda %0:f64[], %1:f64[] .
                                    let %2:f64[] = print [label=non_positive] %1
                                        %3:f64[] = sub %0 %2
                                    in (%3)
                                },
                            ]
                        in (%5, %5)
                    },
                ]
                in (%2, %3)"#},
        );
        assert_eq!(
            lowered_mixed_module(&program)?,
            indoc! {r#"
                module {
                  func.func @main(%arg0: tensor<f64>, %arg1: tensor<3xf64>) -> (tensor<f64>, tensor<3xf64>) {
                    %c = stablehlo.constant dense<0> : tensor<i64>
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f64>) -> tensor<3xf64>
                    %1 = stablehlo.after_all  : !stablehlo.token
                    %2:5 = stablehlo.while(%iterArg = %c, %iterArg_0 = %arg0, %iterArg_1 = %arg1, %iterArg_2 = %0, %iterArg_3 = %1) : tensor<i64>, tensor<f64>, tensor<3xf64>, tensor<3xf64>, !stablehlo.token
                    cond {
                      %c_4 = stablehlo.constant dense<3> : tensor<i64>
                      %3 = stablehlo.compare LT, %iterArg, %c_4, SIGNED : (tensor<i64>, tensor<i64>) -> tensor<i1>
                      stablehlo.return %3 : tensor<i1>
                    } do {
                      %3 = stablehlo.dynamic_slice %iterArg_1, %iterArg, sizes = [1] : (tensor<3xf64>, tensor<i64>) -> tensor<1xf64>
                      %4 = stablehlo.reshape %3 : (tensor<1xf64>) -> tensor<f64>
                      %cst_4 = stablehlo.constant dense<0.000000e+00> : tensor<f64>
                      %5 = stablehlo.compare GT, %4, %cst_4, FLOAT : (tensor<f64>, tensor<f64>) -> tensor<i1>
                      %6:2 = "stablehlo.if"(%5) ({
                        %10 = stablehlo.custom_call @ryft.print(%4, %iterArg_3) {api_version = 4 : i32, backend_config = {label = "positive"}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<f64>, !stablehlo.token) -> !stablehlo.token
                        %11 = stablehlo.add %iterArg_0, %4 : tensor<f64>
                        stablehlo.return %11, %10 : tensor<f64>, !stablehlo.token
                      }, {
                        %10 = stablehlo.custom_call @ryft.print(%4, %iterArg_3) {api_version = 4 : i32, backend_config = {label = "non_positive"}, has_side_effect = true, operand_layouts = [dense<> : tensor<0xindex>, dense<> : tensor<0xindex>], result_layouts = [dense<> : tensor<0xindex>]} : (tensor<f64>, !stablehlo.token) -> !stablehlo.token
                        %11 = stablehlo.subtract %iterArg_0, %4 : tensor<f64>
                        stablehlo.return %11, %10 : tensor<f64>, !stablehlo.token
                      }) : (tensor<i1>) -> (tensor<f64>, !stablehlo.token)
                      %7 = stablehlo.reshape %6#0 : (tensor<f64>) -> tensor<1xf64>
                      %8 = stablehlo.dynamic_update_slice %iterArg_2, %7, %iterArg : (tensor<3xf64>, tensor<1xf64>, tensor<i64>) -> tensor<3xf64>
                      %c_5 = stablehlo.constant dense<1> : tensor<i64>
                      %9 = stablehlo.add %iterArg, %c_5 : tensor<i64>
                      stablehlo.return %9, %6#0, %iterArg_1, %8, %6#1 : tensor<i64>, tensor<f64>, tensor<3xf64>, tensor<3xf64>, !stablehlo.token
                    }
                    return %2#1, %2#3 : tensor<f64>, tensor<3xf64>
                  }
                }
            "#},
        );
        let client = execution_client();
        ensure_print_handler_is_registered(client)?;
        let prints = PrintCapture::new();
        let outputs = execute_mixed_program(
            client,
            &program,
            &[MixedValue::Array(vec![0.0], vec![]), MixedValue::Array(vec![1.0, -2.0, 3.0], vec![3])],
            &[],
            Some(&prints),
        );
        let lines = prints.take_lines();
        assert_eq!(
            outputs?,
            vec![MixedValue::Array(vec![6.0], vec![]), MixedValue::Array(vec![1.0, 3.0, 6.0], vec![3])],
        );
        assert_eq!(lines, vec!["positive: 1.0", "non_positive: -2.0", "positive: 3.0"]);
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_execution_batched() -> Result<(), Error> {
        // The condition negates its input when the selector is positive and doubles it otherwise.
        let scalar_type = ArrayType::scalar(DataType::F64);
        let branch = |negate: bool| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone().into());
            let output = if negate {
                builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None)?[0]
            } else {
                builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None)?[0]
            };
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_region = builder.import_region(branch(true)?.entry_region_ref());
        let false_region = builder.import_region(branch(false)?.entry_region_ref());
        let selector = builder.add_input(scalar_type.clone().into());
        let input = builder.add_input(scalar_type.into());
        let predicate = positive(&mut builder, selector)?;
        let output = builder.add_instruction(
            Operation::Condition(ConditionOperation::new()),
            vec![true_region, false_region],
            vec![predicate, input],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        let client = execution_client();
        let batch_type = DimensionType::from(Dimension::Static(3));

        // A replicated predicate selects one branch for the whole batch, so the batched program keeps the condition.
        let (batched, output_axes) = program
            .batched_with_threaded_extent(
                batch_type.clone(),
                ShardingDimension::replicated(),
                &[BatchAxis::replicated(), BatchAxis::new(0)],
                ProgramBatchingOutputAxesPolicy::Natural,
            )?
            .into_parts();
        assert_eq!(output_axes, vec![BatchAxis::new(0)]);
        assert_eq!(
            batched.to_string(),
            indoc! {r#"
                lambda %0:dimension<3>, %1:f64[], %2:f64[3] .
                let %3:f64[] = zero [type=f64[]]
                    %4:bool[] = compare [direction=GreaterThan] %1 %3
                    %5:f64[3] = condition %4 %0 %2 [
                        true={
                            lambda %0:dimension<3>, %1:f64[3] .
                            let %2:f64[3] = neg %1
                            in (%2)
                        },
                        false={
                            lambda %0:dimension<3>, %1:f64[3] .
                            let %2:f64[3] = add %1 %1
                            in (%2)
                        },
                    ]
                in (%0, %5)"#},
        );
        for (selector, expected) in [(1.0, vec![-1.0, -2.0, -3.0]), (-1.0, vec![2.0, 4.0, 6.0])] {
            assert_eq!(
                execute_mixed_program(
                    client,
                    &batched,
                    &[
                        MixedValue::Dimension(3),
                        MixedValue::Array(vec![selector], vec![]),
                        MixedValue::Array(vec![1.0, 2.0, 3.0], vec![3]),
                    ],
                    &[],
                    None,
                )?,
                vec![MixedValue::Dimension(3), MixedValue::Array(expected, vec![3])],
            );
        }

        // A mapped predicate selects a branch per batch item, so both branches run on every item and their outputs are
        // selected per item.
        let (batched, output_axes) = program
            .batched_with_threaded_extent(
                batch_type,
                ShardingDimension::replicated(),
                &[BatchAxis::new(0), BatchAxis::new(0)],
                ProgramBatchingOutputAxesPolicy::Natural,
            )?
            .into_parts();
        assert_eq!(output_axes, vec![BatchAxis::new(0)]);
        assert_eq!(
            batched.to_string(),
            indoc! {r#"
                lambda %0:dimension<3>, %1:f64[3], %2:f64[3] .
                let %3:f64[3] = zero [type=f64[3]]
                    %4:bool[3] = compare [direction=GreaterThan] %1 %3
                    %5:f64[3] = stop_gradient %2
                    %6:f64[3] = select %4 %2 %5
                    %7:f64[3] = neg %6
                    %8:f64[3] = select %4 %5 %2
                    %9:f64[3] = add %8 %8
                    %10:f64[3] = select %4 %7 %9
                in (%0, %10)"#},
        );
        assert_eq!(
            execute_mixed_program(
                client,
                &batched,
                &[
                    MixedValue::Dimension(3),
                    MixedValue::Array(vec![1.0, -1.0, 1.0], vec![3]),
                    MixedValue::Array(vec![1.0, 2.0, 3.0], vec![3]),
                ],
                &[],
                None,
            )?,
            vec![MixedValue::Dimension(3), MixedValue::Array(vec![-1.0, 4.0, -3.0], vec![3])],
        );
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_execution_batched_under_eager_parent() -> Result<(), Error> {
        // Batching over eager array IR values binds the batched condition through eager dispatch, which compiles it as
        // a standalone program whose outputs must all be arrays. Neither predicate kind may therefore return the batch
        // extent that array IR batching threads through the batched branches.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build()?;
        let value = |data_type: DataType, dimensions: &[usize], bytes: &[u8]| {
            Value::Array(replicated_array(&session, &mesh, data_type, dimensions, bytes))
        };
        let read = |value: Value| {
            let array = program_array(&value);
            (array.shape().dimensions().to_vec(), read_first_shard::<f32>(client, array))
        };
        let inputs = value(DataType::F32, &[3], values_to_bytes(&[1f32, 2.0, 3.0]).as_slice());

        // A mapped predicate selects a branch per batch item, doubling the first and last items and squaring the
        // second one.
        let predicates = value(DataType::Boolean, &[3], &[1, 0, 1]);
        let outputs = batch(
            |(predicate, input)| predicate.condition(|input| input.add(&input), |input| input.mul(&input), input),
            (predicates, inputs.clone()),
            (BatchAxis::new(0), BatchAxis::new(0)),
            BatchAxis::new(0),
            None,
        )?;
        assert_eq!(read(outputs), (vec![3], vec![2.0, 4.0, 6.0]));

        // A replicated predicate selects the same branch for every batch item.
        let predicate = value(DataType::Boolean, &[], &[0]);
        let outputs = batch(
            |(predicate, input)| predicate.condition(|input| input.add(&input), |input| input.mul(&input), input),
            (predicate, inputs),
            (BatchAxis::replicated(), BatchAxis::new(0)),
            BatchAxis::new(0),
            None,
        )?;
        assert_eq!(read(outputs), (vec![3], vec![1.0, 4.0, 9.0]));
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_execution_differentiated() -> Result<(), Error> {
        // The `true` branch broadcasts the sum of `x` back to the extent of `x`, so its tangent needs that extent as a
        // residual `dimension<n>`, while the `false` branch squares `x`, so its tangent needs `x` as a residual. Each
        // branch fills the residual slots of its peer with placeholders. The `false` branch captures the extent from
        // its known input `x`, and the `true` branch builds a zero of the extent of `x`.
        let extent_type = DimensionType::new("n", DimensionBounds::non_negative(Some(5))?);
        let scalar_type = ArrayType::scalar(DataType::F64);
        let vector_type = ArrayType::new(DataType::F64, Shape::new(vec![extent_type.dimension().clone()]));
        let true_branch = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let sum = builder.add_instruction(
                ReduceOperation::new(vec![0], ReductionKind::Sum),
                Vec::new(),
                vec![input],
                None,
            )?[0];
            let extent = builder.add_instruction(
                DimensionSizeOperation::new(&vector_type, 0)?,
                Vec::new(),
                vec![input],
                None,
            )?[0];
            let output = builder.add_instruction(
                DynamicBroadcastOperation::new(Vec::new()),
                Vec::new(),
                vec![sum, extent],
                None,
            )?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?
        };
        let false_branch = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let output = builder.add_instruction(MulOperation::new(), Vec::new(), vec![input, input], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_region = builder.import_region(true_branch.entry_region_ref());
        let false_region = builder.import_region(false_branch.entry_region_ref());
        let selector = builder.add_input(scalar_type.clone().into());
        let input = builder.add_input(vector_type.clone().into());
        let predicate = positive(&mut builder, selector)?;
        let output = builder.add_instruction(
            Operation::Condition(ConditionOperation::new()),
            vec![true_region, false_region],
            vec![predicate, input],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        let linearization = program.linearize_with_respect_to(&[1])?;
        assert_eq!(
            linearization.primal().to_string(),
            indoc! {r#"
                lambda %0:f64[], %1:f64[n] .
                let %2:f64[] = zero_like %0
                    %3:bool[] = compare [direction=GreaterThan] %0 %2
                    %4:f64[n], %5:dimension<n ∈ [0, 5)>, %6:dimension<n ∈ [0, 5)>, %7:f64[n] = condition %3 %1 [
                        true={
                            lambda %0:f64[n] .
                            let %1:f64[] = reduce [kind=sum, axes=[0]] %0
                                %2:dimension<n ∈ [0, 5)> = dimension_size [axis=0] %0
                                %3:dimension<n ∈ [0, 5)> = dimension_size [axis=0] %0
                                %4:f64[n] = broadcast [output_axes=[]] %1 %3
                                %5:dimension<n ∈ [0, 5)> = dimension_size [axis=0] %0
                                %6:f64[n] = zero [type=f64[n]] %5
                            in (%4, %2, %3, %6)
                        },
                        false={
                            lambda %0:f64[n] .
                            let %1:f64[n] = mul %0 %0
                                %2:dimension<n ∈ [0, 5)> = dimension_size [axis=0] %0
                                %3:dimension<n ∈ [0, 5)> = dimension_size [axis=0] %0
                            in (%1, %2, %3, %0)
                        },
                    ]
                in (%4, %3, %5, %6, %7)"#},
        );
        let pullback = linearization.pullback()?.into_program();
        assert_eq!(
            pullback.to_string(),
            indoc! {r#"
                lambda %0:f64[n], %1:bool[], %2:dimension<n ∈ [0, 5)>, %3:dimension<n ∈ [0, 5)>, %4:f64[n] .
                let %5:f64[n] = condition %1 %0 %2 %3 %4 [
                    true={
                        lambda %0:f64[n], %1:dimension<n ∈ [0, 5)>, %2:dimension<n ∈ [0, 5)>, %3:f64[n] .
                        let %4:f64[] = reduce [kind=sum, axes=[0]] %0
                            %5:f64[n] = linear_call [residual_count=1] %1 %4 [
                                forward={
                                    lambda %0:dimension<n ∈ [0, 5)>, %1:f64[] .
                                    let %2:f64[n] = broadcast [output_axes=[]] %1 %0
                                    in (%2)
                                },
                                transpose={
                                    lambda %0:dimension<n ∈ [0, 5)>, %1:f64[n] .
                                    let %2:f64[] = reduce [kind=sum, axes=[0]] %1
                                    in (%2)
                                },
                            ]
                        in (%5)
                    },
                    false={
                        lambda %0:f64[n], %1:dimension<n ∈ [0, 5)>, %2:dimension<n ∈ [0, 5)>, %3:f64[n] .
                        let %4:f64[n] = mul %3 %0
                            %5:f64[n] = mul %3 %0
                            %6:f64[n] = add %4 %5
                        in (%6)
                    },
                ]
                in (%5)"#},
        );

        // The primal and the pullback run in one program, which keeps the boolean predicate residual inside it.
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let selector = builder.add_input(scalar_type.into());
        let input = builder.add_input(vector_type.clone().into());
        let cotangent = builder.add_input(vector_type.into());
        let primal_outputs = builder.splice_program(linearization.primal(), &[selector, input])?;
        let mut pullback_inputs = vec![cotangent];
        pullback_inputs.extend_from_slice(&primal_outputs[1..]);
        let gradient = builder.splice_program(&pullback, &pullback_inputs)?;
        let program = builder.build::<Vec<Constant>, Vec<Constant>>(
            vec![primal_outputs[0], gradient[0]],
            vec![Placeholder; 3],
            vec![Placeholder; 2],
        )?;
        assert_eq!(
            program.to_string(),
            indoc! {r#"
                lambda %0:f64[], %1:f64[n], %2:f64[n] .
                let %3:f64[] = zero_like %0
                    %4:bool[] = compare [direction=GreaterThan] %0 %3
                    %5:f64[n], %6:dimension<n ∈ [0, 5)>, %7:dimension<n ∈ [0, 5)>, %8:f64[n] = condition %4 %1 [
                        true={
                            lambda %0:f64[n] .
                            let %1:f64[] = reduce [kind=sum, axes=[0]] %0
                                %2:dimension<n ∈ [0, 5)> = dimension_size [axis=0] %0
                                %3:dimension<n ∈ [0, 5)> = dimension_size [axis=0] %0
                                %4:f64[n] = broadcast [output_axes=[]] %1 %3
                                %5:dimension<n ∈ [0, 5)> = dimension_size [axis=0] %0
                                %6:f64[n] = zero [type=f64[n]] %5
                            in (%4, %2, %3, %6)
                        },
                        false={
                            lambda %0:f64[n] .
                            let %1:f64[n] = mul %0 %0
                                %2:dimension<n ∈ [0, 5)> = dimension_size [axis=0] %0
                                %3:dimension<n ∈ [0, 5)> = dimension_size [axis=0] %0
                            in (%1, %2, %3, %0)
                        },
                    ]
                    %9:f64[n] = condition %4 %2 %6 %7 %8 [
                        true={
                            lambda %0:f64[n], %1:dimension<n ∈ [0, 5)>, %2:dimension<n ∈ [0, 5)>, %3:f64[n] .
                            let %4:f64[] = reduce [kind=sum, axes=[0]] %0
                                %5:f64[n] = linear_call [residual_count=1] %1 %4 [
                                    forward={
                                        lambda %0:dimension<n ∈ [0, 5)>, %1:f64[] .
                                        let %2:f64[n] = broadcast [output_axes=[]] %1 %0
                                        in (%2)
                                    },
                                    transpose={
                                        lambda %0:dimension<n ∈ [0, 5)>, %1:f64[n] .
                                        let %2:f64[] = reduce [kind=sum, axes=[0]] %1
                                        in (%2)
                                    },
                                ]
                            in (%5)
                        },
                        false={
                            lambda %0:f64[n], %1:dimension<n ∈ [0, 5)>, %2:dimension<n ∈ [0, 5)>, %3:f64[n] .
                            let %4:f64[n] = mul %3 %0
                                %5:f64[n] = mul %3 %0
                                %6:f64[n] = add %4 %5
                            in (%6)
                        },
                    ]
                in (%5, %9)"#},
        );
        let client = execution_client();
        for (selector, expected_value, expected_gradient) in
            [(1.0, vec![6.0, 6.0, 6.0], vec![3.0, 3.0, 3.0]), (-1.0, vec![1.0, 4.0, 9.0], vec![2.0, 4.0, 6.0])]
        {
            assert_eq!(
                execute_mixed_program(
                    client,
                    &program,
                    &[
                        MixedValue::Array(vec![selector], vec![]),
                        MixedValue::Array(vec![1.0, 2.0, 3.0, 0.0], vec![4]),
                        MixedValue::Array(vec![1.0, 1.0, 1.0, 0.0], vec![4]),
                    ],
                    &[3, 3],
                    None,
                )?,
                vec![
                    MixedValue::Array(expected_value, vec![3]),
                    MixedValue::Array(expected_gradient, vec![3]),
                    MixedValue::Dimension(3),
                    MixedValue::Dimension(3),
                ],
            );
        }
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_constrains_explicit_output_shardings() -> Result<(), Error> {
        // The `true` branch negates a vector sharded over the explicit mesh axis `x`, and the `false` branch forwards
        // it. The result of the `stablehlo.if` is constrained to the placement that its type states.
        let (client, mesh) = two_device_mesh(MeshAxisType::Explicit)?;
        let selector_sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let vector_sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])])?;
        let selector_type = ArrayType::scalar(DataType::F32).with_sharding(selector_sharding.clone())?;
        let vector_type = ArrayType::new_static(DataType::F32, [8]).with_sharding(vector_sharding.clone())?;
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_region = builder.import_program(unproject_plain_program(neg_branch(vector_type.clone())));
        let false_region = builder.import_program(unproject_plain_program(identity_branch(vector_type.clone())));
        let selector = builder.add_input(selector_type.clone().into());
        let input = builder.add_input(vector_type.clone().into());
        let predicate = positive(&mut builder, selector)?;
        let output = builder.add_instruction(
            Operation::Condition(ConditionOperation::new()),
            vec![true_region, false_region],
            vec![predicate, input],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        assert_eq!(
            program.to_string(),
            indoc! {r#"
                lambda %0:f32[][sharding={mesh<['x'=2:explicit]>, []}], %1:f32[8][sharding={mesh<['x'=2:explicit]>, [{'x'}]}] .
                let %2:f32[][sharding={mesh<['x'=2:explicit]>, []}] = zero_like %0
                    %3:bool[][sharding={mesh<['x'=2:explicit]>, []}] = compare [direction=GreaterThan] %0 %2
                    %4:f32[8][sharding={mesh<['x'=2:explicit]>, [{'x'}]}] = condition %3 %1 [
                        true={
                            lambda %0:f32[8][sharding={mesh<['x'=2:explicit]>, [{'x'}]}] .
                            let %1:f32[8][sharding={mesh<['x'=2:explicit]>, [{'x'}]}] = neg %0
                            in (%1)
                        },
                        false={
                            lambda %0:f32[8][sharding={mesh<['x'=2:explicit]>, [{'x'}]}] .
                            in (%0)
                        },
                    ]
                in (%4)"#},
        );
        let module = program.to_rendered_mlir(
            "main",
            &LoweringOptions::new()
                .without_pruning()
                .with_input_types(&vec![selector_type.clone(), vector_type.clone()])
                .with_output_types(&vec![vector_type.clone()])
                .without_boundary_shardings()
                .with_exact_input_shardings(vec![Some(selector_sharding), Some(vector_sharding.clone())])
                .with_exact_output_shardings(vec![Some(vector_sharding)]),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<f32> {sdy.sharding = #sdy.sharding<@mesh, [], replicated={"x"}>}, %arg1: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
                    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                    %0 = sdy.sharding_constraint %cst <@mesh, [], replicated={"x"}> : tensor<f32>
                    %1 = stablehlo.compare GT, %arg0, %0, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                    %2 = "stablehlo.if"(%1) ({
                      %4 = stablehlo.negate %arg1 : tensor<8xf32>
                      stablehlo.return %4 : tensor<8xf32>
                    }, {
                      stablehlo.return %arg1 : tensor<8xf32>
                    }) : (tensor<i1>) -> tensor<8xf32>
                    %3 = sdy.sharding_constraint %2 <@mesh, [{"x"}]> : tensor<8xf32>
                    return %3 : tensor<8xf32>
                  }
                }
            "#},
        );
        let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        for (selector, expected) in [
            (1.0, vec![vec![vec![-1.0, -2.0, -3.0, -4.0]], vec![vec![-5.0, -6.0, -7.0, -8.0]]]),
            (-1.0, vec![vec![vec![1.0, 2.0, 3.0, 4.0]], vec![vec![5.0, 6.0, 7.0, 8.0]]]),
        ] {
            assert_eq!(
                execute_on_two_devices(
                    client,
                    &mesh,
                    &module,
                    &[(&selector_type, None, &[selector]), (&vector_type, None, &values)],
                    None,
                )?,
                expected,
                "selector {selector}",
            );
        }
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_execution_prints_once_on_two_devices() -> Result<(), Error> {
        // The `true` branch prints a vector sharded over two devices before negating it. Lowering moves the print into
        // a computation that runs it on the first device only, so the selected branch prints its global value once and
        // the untaken branch prints nothing.
        let (client, mesh) = two_device_mesh(MeshAxisType::Explicit)?;
        let selector_sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
        let vector_sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])])?;
        let selector_type = ArrayType::scalar(DataType::F32).with_sharding(selector_sharding.clone())?;
        let vector_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(vector_sharding.clone())?;
        let true_branch = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let printed =
                builder.add_instruction(PrintOperation::<ArrayType>::new("taken"), Vec::new(), vec![input], None)?[0];
            let negated = builder.add_instruction(NegOperation::new(), Vec::new(), vec![printed], None)?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![negated], vec![Placeholder], vec![Placeholder])?
        };
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let true_region = builder.import_region(true_branch.entry_region_ref());
        let false_region = builder.import_program(unproject_plain_program(identity_branch(vector_type.clone())));
        let selector = builder.add_input(selector_type.clone().into());
        let input = builder.add_input(vector_type.clone().into());
        let predicate = positive(&mut builder, selector)?;
        let output = builder.add_instruction(
            Operation::Condition(ConditionOperation::new()),
            vec![true_region, false_region],
            vec![predicate, input],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])?;
        let module = program.to_rendered_mlir(
            "main",
            &LoweringOptions::new()
                .without_pruning()
                .with_input_types(&vec![selector_type.clone(), vector_type.clone()])
                .with_output_types(&vec![vector_type.clone()])
                .without_boundary_shardings()
                .with_exact_input_shardings(vec![Some(selector_sharding), Some(vector_sharding.clone())])
                .with_exact_output_shardings(vec![Some(vector_sharding)]),
        )?;
        ensure_print_handler_is_registered(client)?;
        let values = [1.0, 2.0, 3.0, 4.0];
        for (selector, expected_outputs, expected_lines) in [
            (1.0, vec![vec![vec![-1.0, -2.0]], vec![vec![-3.0, -4.0]]], vec!["taken: [1.0, 2.0, 3.0, 4.0]"]),
            (-1.0, vec![vec![vec![1.0, 2.0]], vec![vec![3.0, 4.0]]], Vec::new()),
        ] {
            let prints = PrintCapture::new();
            let outputs = execute_on_two_devices(
                client,
                &mesh,
                &module,
                &[(&selector_type, None, &[selector]), (&vector_type, None, &values)],
                Some(&prints),
            );
            let lines = prints.take_lines();
            assert_eq!(outputs?, expected_outputs, "selector {selector}");
            assert_eq!(lines, expected_lines, "selector {selector}");
        }
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_execution_in_shard_map() -> Result<(), Error> {
        // Each of the two devices of a manual `shard_map` negates its own entry of an `f32[2]` vector when that entry
        // is positive and doubles it otherwise. The predicate varies over `x`, so the two devices take different
        // branches of the same `stablehlo.if` inside the manual computation.
        let (client, mesh) = two_device_mesh(MeshAxisType::Manual)?;
        let logical_mesh = mesh.logical_mesh().clone();
        let manual_axes = vec!["x".to_string()];
        let sharding = Sharding::new(logical_mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let vector_type = ArrayType::new_static(DataType::F32, [2]).with_sharding(sharding.clone())?;
        let local_type =
            ArrayType::new_static(DataType::F32, [1]).with_sharding(sharding.local_sharding(&manual_axes)?)?;
        let branch = |negate: bool| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(local_type.clone().into());
            let output = if negate {
                builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None)?[0]
            } else {
                builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None)?[0]
            };
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
        };
        let shard_map_body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let true_region = builder.import_region(branch(true)?.entry_region_ref());
            let false_region = builder.import_region(branch(false)?.entry_region_ref());
            let input = builder.add_input(local_type.clone().into());
            let sum = builder.add_instruction(
                ReduceOperation::new(vec![0], ReductionKind::Sum),
                Vec::new(),
                vec![input],
                None,
            )?[0];
            let predicate = positive(&mut builder, sum)?;
            let output = builder.add_instruction(
                Operation::Condition(ConditionOperation::new()),
                vec![true_region, false_region],
                vec![predicate, input],
                None,
            )?[0];
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?
        };
        let shardings = vec![sharding];
        let operation = ShardMapOperation::from_program(
            &shard_map_body,
            vec![vector_type.clone().into()],
            ShardMapBoundary::new(logical_mesh, shardings.clone(), shardings.clone(), manual_axes)
                .map_err(ProgramError::from)?,
        )
        .map_err(ProgramError::from)?;
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let shard_map_body_region = builder.import_program(shard_map_body);
        let input = builder.add_input(vector_type.clone().into());
        let output = builder.add_instruction(
            Operation::ShardMap(Box::new(operation)),
            vec![shard_map_body_region],
            vec![input],
            None,
        )?[0];
        let program =
            builder.build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])?;
        assert_eq!(
            program.to_string(),
            indoc! {r#"
                lambda %0:f32[2][sharding={mesh<['x'=2:manual]>, [{'x'}]}] .
                let %1:f32[2][sharding={mesh<['x'=2:manual]>, [{'x'}]}] = shard_map [
                    mesh=['x'=2:manual],
                    input_shardings=[{mesh<['x'=2:manual]>, [{'x'}]}],
                    output_shardings=[{mesh<['x'=2:manual]>, [{'x'}]}],
                    manual_axes=['x'],
                    global_input_types=[f32[2][sharding={mesh<['x'=2:manual]>, [{'x'}]}]],
                    global_output_types=[f32[2][sharding={mesh<['x'=2:manual]>, [{'x'}]}]],
                ] %0 [
                    body={
                        lambda %0:f32[1][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] .
                        let %1:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %0
                            %2:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = zero_like %1
                            %3:bool[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = compare [direction=GreaterThan] %1 %2
                            %4:f32[1][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = condition %3 %0 [
                                true={
                                    lambda %0:f32[1][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] .
                                    let %1:f32[1][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = neg %0
                                    in (%1)
                                },
                                false={
                                    lambda %0:f32[1][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] .
                                    let %1:f32[1][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = add %0 %0
                                    in (%1)
                                },
                            ]
                        in (%4)
                    },
                ]
                in (%1)"#},
        );
        let types = vec![vector_type.clone()];
        let module = program.to_rendered_mlir(
            "main",
            &LoweringOptions::new()
                .without_pruning()
                .with_input_types(&types)
                .with_output_types(&types)
                .without_boundary_shardings()
                .with_exact_input_shardings(shardings.iter().cloned().map(Some).collect())
                .with_exact_output_shardings(shardings.iter().cloned().map(Some).collect()),
        )?;
        assert_eq!(
            module,
            indoc! {r#"
                module {
                  sdy.mesh @mesh = <["x"=2]>
                  func.func @main(%arg0: tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
                    %0 = sdy.manual_computation(%arg0) in_shardings=[<@mesh, [{"x"}]>] out_shardings=[<@mesh, [{"x"}]>] manual_axes={"x"} (%arg1: tensor<1xf32>) {
                      %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                      %1 = stablehlo.reduce(%arg1 init: %cst) applies stablehlo.add across dimensions = [0] : (tensor<1xf32>, tensor<f32>) -> tensor<f32>
                      %cst_0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
                      %2 = sdy.sharding_constraint %cst_0 <@mesh, []> : tensor<f32>
                      %3 = stablehlo.compare GT, %1, %2, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
                      %4 = "stablehlo.if"(%3) ({
                        %5 = stablehlo.negate %arg1 : tensor<1xf32>
                        stablehlo.return %5 : tensor<1xf32>
                      }, {
                        %5 = stablehlo.add %arg1, %arg1 : tensor<1xf32>
                        stablehlo.return %5 : tensor<1xf32>
                      }) : (tensor<i1>) -> tensor<1xf32>
                      sdy.return %4 : tensor<1xf32>
                    } : (tensor<2xf32>) -> tensor<2xf32>
                    return %0 : tensor<2xf32>
                  }
                }
            "#},
        );
        assert_eq!(
            execute_on_two_devices(client, &mesh, &module, &[(&vector_type, None, &[3.0, -2.0])], None)?,
            vec![vec![vec![-3.0]], vec![vec![-4.0]]],
        );
        Ok(())
    }

    #[test]
    #[ignore = "entry point of `test_condition_operation_lower_varying_predicate_gradient`"]
    fn test_condition_operation_lower_gradient_cpu_process_helper() -> Result<(), Error> {
        if test_process().is_none() {
            return Ok(());
        }
        let client = cpu_client(4);
        let session = Session::builder().client(client).build()?;
        let mesh = test_manual_mesh("x", 4);
        let devices = client.addressable_devices()?.iter().map(Device::from_pjrt).collect::<Result<Vec<_>, _>>()?;
        let device_mesh = DeviceMesh::new(mesh.clone(), devices)?;
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let sharded = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])?;
        let values_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharded.clone())?;

        let weighted_sum = |(weight, values): (ArrayTracer, ArrayTracer)| {
            let sum = values.reduce(&[0], ReductionKind::Sum)?;
            let predicate = sum.compare(&sum.zero_like()?, ComparisonDirection::GreaterThan)?;
            let output = predicate.condition(
                |(weight, values)| weight.mul(&values),
                |(_, values)| Ok(values),
                (weight, values),
            )?;
            output.reduce(&[0], ReductionKind::Sum)?.parallel_reduce(ReductionKind::Sum, "x")
        };
        let compiled: CompiledFunction<(ArrayType, ArrayType), (ArrayType, (ArrayType, ArrayType))> =
            CompiledFunction::compile(
                |_, _, inputs| {
                    Ok(differentiate_in_parent_at(inputs).value_and_gradient(|inputs| {
                        Ok(shard_map(
                            weighted_sum,
                            inputs,
                            mesh.clone(),
                            (replicated.clone(), sharded.clone()),
                            Sharding::replicated(mesh.clone(), 0),
                            ShardMapOptions::new(),
                        )?)
                    })?)
                },
                Vec::new(),
                (replicated_vector_type(&device_mesh, 1), values_type.clone()),
                &session,
                CompilationOptions::new(device_mesh.clone()),
            )?;

        // Only the positive entries contribute to the weight gradient. Every device must receive their sum.
        let weight = f32_vector(&session, &device_mesh, &[2.0]);
        let values = Array::from_host_buffer(
            &session,
            values_type,
            device_mesh,
            None,
            values_to_bytes(&[1.0f32, -2.0, 3.0, -4.0]),
        )?;
        let (value, (weight_gradient, values_gradient)) = compiled.executable().execute(&session, (weight, values))?;
        assert_eq!(value.sharding(), &Sharding::replicated(mesh, 0));
        assert_eq!(weight_gradient.sharding(), &replicated);
        assert_eq!(values_gradient.sharding(), &sharded);
        assert_eq!(read_sharded_f32_array(&value), vec![2.0; 4]);
        assert_eq!(read_sharded_f32_array(&weight_gradient), vec![4.0; 4]);
        assert_eq!(read_sharded_f32_array(&values_gradient), vec![2.0, 1.0, 2.0, 1.0]);
        Ok(())
    }

    #[test]
    fn test_condition_operation_lower_varying_predicate_gradient() {
        // Run in a worker with a deadline. Summing the weight cotangent inside the positive branch would leave two
        // devices waiting for the other two to enter the collective.
        run_cpu_processes(
            "operations::control_flow::condition::tests::test_condition_operation_lower_gradient_cpu_process_helper",
            1,
        );
    }
}
