// ANCHOR: imports
use ryft::mlir::dialects::stable_hlo;
use ryft::mlir::{Block, Operation as _, Value as _, ValueRef};
use ryft::xla::{
    ArrayCompilationTracer, ArrayTracer, ArrayTypeLoweringExtension,
    CompilationOptions, CompositeReplacement, Error, LoweringError,
    LoweringRule, LoweringRuleContext, PlacementOptions, Platform, Session,
    Type, Value,
};
use ryft::{
    ABS_OPERATION_NAME, Abs, Array, ArrayType, CompositeKey, DataType, Mul,
    ProgramError, Reduce, StagedFunction, Typed, ValueProjection, composite,
};
// ANCHOR_END: imports

// ANCHOR: lower_and_run
/// Lowers `function` for the type of `input` in `session`, prints the names
/// of the StableHLO operations in the module that the session produces, runs
/// the compiled program on `input` and copies its output to the host.
fn lower_and_run(
    session: &Session,
    input: Array,
    function: impl FnOnce(
        ArrayCompilationTracer,
    ) -> Result<ArrayCompilationTracer, ProgramError>,
) -> Result<Array, Error> {
    // Stage the function for the type of the input, and lower it.
    let options = CompilationOptions::new(session.mesh([])?);
    let input_type = Type::from(input.r#type().into_owned());
    let staged = StagedFunction::<Session, Type, Type>::stage(
        |_, _, input| {
            let input = ValueProjection::<ArrayType>::into_projected(input)?;
            Ok(function(input)?.into_value())
        },
        Vec::new(),
        input_type,
        options,
    )?;
    let lowered = staged.lower(session)?;
    let module = lowered.lowered_program().stable_hlo();
    let operations = module
        .lines()
        .filter_map(|line| line.split_once("stablehlo.").map(|(_, rest)| rest))
        .map(|rest| rest.split([' ', '(']).next().unwrap_or(rest))
        .collect::<Vec<_>>();
    println!("  StableHLO operations: {operations:?}");

    // Compile the lowered program and run it on the input.
    let input = session.place(input, PlacementOptions::default())?;
    let compiled = lowered.compile(session)?.into_executable();
    let output = compiled.execute(session, Value::from(input))?;
    let output = ValueProjection::<ArrayType>::into_projected(output)?;
    Ok(output.copy_to_host()?)
}
// ANCHOR_END: lower_and_run

// ANCHOR: abs_rule
/// Lowers `abs` to the larger of each element and its negation. The rule
/// handles floating-point inputs only and reports any other input.
struct AbsAsMaximum;

impl LoweringRule for AbsAsMaximum {
    fn lower<'b, 'c: 'b, 't: 'c>(
        &self,
        context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // Check the input before appending anything to the block.
        let data_type = match &context.input_types()[0] {
            Type::Array(input_type) => input_type.data_type(),
            _ => DataType::Token,
        };
        if !data_type.is_floating_point() {
            return Err(Error::Lowering(LoweringError::UnsupportedOperation {
                operation: ABS_OPERATION_NAME.to_string(),
                reason: format!(
                    "`AbsAsMaximum` does not support `{data_type}`"
                ),
            }));
        }

        // Feed the result of the negation to the maximum in the same block.
        let input = context.input_values()[0];
        let location = context.location();
        let negated = stable_hlo::negate(input, location)?;
        let negated = context.block().append_operation(negated)?;
        let maximum = stable_hlo::maximum(input, negated.result(0)?, location)?;
        let maximum = context.block().append_operation(maximum)?;
        Ok(vec![maximum.result(0)?.as_ref()])
    }
}
// ANCHOR_END: abs_rule

// ANCHOR: energy_rule
/// Replaces the sum of squares of three `F32` samples with their dot product.
struct EnergyAsDot;

impl LoweringRule for EnergyAsDot {
    fn lower<'b, 'c: 'b, 't: 'c>(
        &self,
        context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
    ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
        // Use the output type promised by the composite.
        let samples = context.input_values()[0];
        let (mlir_context, location) =
            (context.mlir_context(), context.location());
        let output_type = <&ArrayType>::try_from(&context.output_types()[0])?;
        let output_type = output_type.lower(mlir_context, location)?;
        // Contract axis 0 of the samples with itself to get a scalar.
        let dimensions =
            mlir_context.stable_hlo_dot_dimensions(&[], &[], &[0], &[0])?;
        let dot = stable_hlo::dot_general(
            samples,
            samples,
            dimensions,
            None,
            None,
            output_type,
            location,
        )?;
        let dot = context.block().append_operation(dot)?;
        Ok(vec![dot.result(0)?.as_ref()])
    }

    fn replacement(
        &self,
        key: &CompositeKey,
        input_types: &[Type],
        output_types: &[Type],
        target_platform: Option<&str>,
    ) -> Result<CompositeReplacement, Error> {
        let _ = target_platform;

        // Match the name, version and attributes as well as both types.
        // The mean square has the same types but a different key.
        let energy = CompositeKey::new("guide.energy", 1);
        let input = Type::from(ArrayType::new_static(DataType::F32, [3]));
        let output = Type::from(ArrayType::scalar(DataType::F32));
        let supported = input_types == [input] && output_types == [output];
        if key == &energy && supported {
            Ok(CompositeReplacement::Optional)
        } else {
            Ok(CompositeReplacement::None)
        }
    }
}
// ANCHOR_END: energy_rule

// ANCHOR: main
fn main() -> Result<(), Error> {
    // Create two CPU sessions. The first lowers with the built-in rules.
    // The second also registers a rule for the `abs` operation and a rule
    // for the named composite `guide.energy`. The rules apply to everything
    // that the second session lowers and to nothing that the first lowers.
    let builtin = Session::builder().platform(Platform::Cpu).build()?;
    let custom = Session::builder()
        .platform(Platform::Cpu)
        .lowering_rule(ABS_OPERATION_NAME, AbsAsMaximum)
        .named_composite_lowering_rule("guide.energy", EnergyAsDot)
        .build()?;

    // Define two named composites. Both reduce the first dimension, so
    // they share an output type rule. Give the mean square a distinct key
    // because its body also divides by the number of samples.
    let output_type = |samples: Type| -> Result<Type, ProgramError> {
        let samples = <&ArrayType>::try_from(&samples)?;
        Ok(Type::from(samples.without_dimension(0)?.0))
    };
    let key = CompositeKey::new("guide.energy", 1);
    let mean_key = key.clone().with_attribute("mean", true);
    let named_energy = composite(|samples: ArrayTracer| energy(samples))
        .with_named_composite(key, output_type);
    let mean_square =
        composite(|samples: ArrayTracer| samples.mul(&samples)?.mean(&[0]))
            .with_named_composite(mean_key, output_type);

    // Compare both sessions on the same input. Check that the mean
    // square still divides the energy by three in the custom session.
    let samples = Array::vector(vec![-2.0f32, 0.0, 3.0])?;
    let mut results = Vec::new();
    for (name, session) in [("built-in", &builtin), ("custom", &custom)] {
        println!("{name} rules:");
        let magnitudes = lower_and_run(session, samples.clone(), |x| x.abs())?;
        let magnitudes = magnitudes.elements::<f32>()?;
        println!("  abs = {magnitudes:?}");
        assert_eq!(magnitudes, [2.0, 0.0, 3.0]);

        // Hold the types fixed and change only the composite key and body.
        let energy =
            lower_and_run(session, samples.clone(), |x| named_energy.call(x))?;
        let energy = energy.elements::<f32>()?;
        println!("  energy = {energy:?}");
        let mean =
            lower_and_run(session, samples.clone(), |x| mean_square.call(x))?;
        let mean = mean.elements::<f32>()?;
        println!("  mean square = {mean:?}");
        assert_eq!(energy, [13.0]);
        assert_eq!(mean, [13.0 / 3.0]);
        results.push((magnitudes, energy, mean));
    }
    assert_eq!(results[0], results[1]);

    // Lower the energies of three signals at once, one in each column of
    // a matrix, because `energy` sums over the first dimension. The rule
    // declines rank-2 inputs, so the call lowers its body instead.
    println!("custom rules, rank-2 input:");
    let signals = Array::matrix(2, 3, vec![-2.0f32, 0.0, 3.0, 1.0, 2.0, 2.0])?;
    let energies = lower_and_run(&custom, signals, |x| named_energy.call(x))?;
    let energies = energies.elements::<f32>()?;
    println!("  energies = {energies:?}");
    assert_eq!(energies, vec![5.0, 4.0, 13.0]);

    // Lower `abs` for an integer input. The rule fails, and so does the
    // lowering, without falling back to the built-in lowering.
    println!("custom rules, integer input:");
    let counts = Array::vector(vec![-2i32, 0, 3])?;
    match lower_and_run(&custom, counts, |x| x.abs()) {
        Err(Error::Lowering(error)) => {
            assert!(matches!(
                error,
                LoweringError::UnsupportedOperation { .. }
            ));
            println!("  error: {error}");
        }
        Err(error) => return Err(error),
        Ok(_) => panic!("the rule accepted an integer input"),
    }

    Ok(())
}
// ANCHOR_END: main
