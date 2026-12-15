//! Recognizes complete, already staged regions. Restricting the match to the final flat program keeps the
//! transformation rules of the ordinary operations in force until selection and leaves no users outside the region.

use ryft_core::{ArrayOperation, DataType, DotDimensionNumbers, DotOperation, FlatProgram, Memory, Typed};
use ryft_kernels::{KernelContract, KernelNumerics, KernelPattern};

use crate::{CompilationOptions, Operation, Session, Type};

/// After the first release, increment this version when changes to the proof, generated kernel or discovery report
/// invalidate previously cached measurements.
pub(super) const VERSION: &str = "whole-region-v1";

/// Reject placement decisions that are absent from the staged array types. A feedback profile for the
/// ordinary computation cannot be applied to a different graph.
pub(super) fn validate_options(options: &CompilationOptions) -> Result<(), &'static str> {
    if options.input_shardings().is_some()
        || options.output_shardings().is_some()
        || options.input_placements().is_some()
        || options.capture_placements().is_some()
        || options.automatic_input_layouts().contains(&true)
        || options.automatic_output_layouts().contains(&true)
    {
        return Err("kernel outlining requires default placement and layouts");
    }

    if options.feedback_directed_profile().is_some() || options.input_extent_bucketing().is_some() {
        return Err("kernel outlining requires a fixed signature without a feedback profile");
    }

    Ok(())
}

/// A match must consume the declared inputs in order, make exactly the specified intermediate values and return
/// the final result unchanged. Matching just operation names would conflate distinct contractions on square tiles.
pub(super) fn recognize(
    program: &FlatProgram<Session>,
    contract: &KernelContract,
) -> Result<KernelPattern, &'static str> {
    if !program.effects().is_pure()
        || program.instructions().iter().any(|instruction| !instruction.regions().is_empty())
    {
        return Err("kernel outlining requires a pure region without nested computations");
    }

    if !contract.aliases().is_empty() || !matches!(contract.numerics(), KernelNumerics::Exact) {
        return Err("kernel outlining requires exact results without input aliases");
    }

    let [output] = contract.output_types() else {
        return Err("kernel outlining requires one result");
    };

    if output.data_type() != DataType::F32
        || output.layout().is_some()
        || output.sharding().is_some()
        || output.memory() != Memory::Device
    {
        return Err("kernel outlining requires an F32 result with default placement and layout");
    }

    if program.input_ids().len() != contract.input_types().len()
        || program.output_ids().len() != 1
        || program
            .inputs()
            .zip(contract.input_types())
            .chain(program.outputs().zip(contract.output_types()))
            .any(|(atom, expected)| !matches!(atom.r#type().as_ref(), Type::Array(actual) if actual == expected))
    {
        return Err("kernel outlining requires the declared array boundary without captures or hidden state");
    }

    // Normalize a transpose on the keys to the equivalent contraction over the two last axes. No reassociation,
    // commuting of operands or movement of the scale across the accumulation is permitted.
    let (pattern, dot, operands, dimensions, multiply) = match (program.input_ids(), program.instructions()) {
        ([left, right], [dot]) => {
            (KernelPattern::MatrixProduct, dot, [*left, *right], DotDimensionNumbers::matmul(), None)
        }
        ([queries, keys, scale], [dot, multiply]) => (
            KernelPattern::ScaledScores,
            dot,
            [*queries, *keys],
            DotDimensionNumbers::new(vec![1], vec![1], vec![], vec![]),
            Some((multiply, *scale)),
        ),
        ([queries, keys, scale], [transpose, dot, multiply]) => {
            let Operation::Array(ArrayOperation::Transpose(operation)) = transpose.operation() else {
                return Err("expected a transpose of the keys");
            };
            let [transposed] = transpose.outputs() else { return Err("expected one transposed key matrix") };
            if transpose.inputs() != [*keys] || !operation.permutation().normalize(2).is_ok_and(|axes| axes == [1, 0]) {
                return Err("expected the two axes of the keys to be swapped");
            }
            (
                KernelPattern::ScaledScores,
                dot,
                [*queries, *transposed],
                DotDimensionNumbers::matmul(),
                Some((multiply, *scale)),
            )
        }
        _ => return Err("no whole-region kernel pattern matches this computation"),
    };

    let Operation::Array(ArrayOperation::Dot(operation)) = dot.operation() else {
        return Err("expected a matrix product");
    };

    if dot.inputs() != operands || *operation != DotOperation::new(dimensions).with_accumulation_type(DataType::F32) {
        return Err("matrix operands, contraction, precision or accumulation differ from the kernel");
    }

    let [product] = dot.outputs() else { return Err("expected a single matrix product") };

    let result = if let Some((multiply, scale)) = multiply {
        if !matches!(multiply.operation(), Operation::Array(ArrayOperation::Mul(_)))
            || multiply.inputs() != [*product, scale]
        {
            return Err("expected the product multiplied by the input scale");
        }
        multiply.outputs()
    } else {
        dot.outputs()
    };

    if program.output_ids() != result {
        return Err("kernel outlining requires returning the final result unchanged");
    }

    pattern
        .validate_inputs(contract.input_types())
        .map_err(|_| "unsupported kernel input types, shapes or placement")?;

    Ok(pattern)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, ArrayType, Assert, Compare, Condition, ConvertElementType, DataType, Dot, DotDimensionNumbers,
        DotInputPrecision, EffectClass, FlatProgram, Layout, Mul, Placeholder, ProgramBuilder, ProgramError,
        ReferenceFreeze, ReferenceNew, TiledLayout, Tolerance, Transpose, TypedProgram, ValueProjection,
    };
    use ryft_kernels::{KernelContract, KernelEnvironment, KernelNumerics, KernelPattern};

    use crate::tests::device_mesh_2x2;
    use crate::{ArrayTracer, CompilationOptions, FeedbackDirectedProfile, Session, Type, trace_with_context};

    use super::{recognize, validate_options};

    /// Traces an ordinary array computation through the same operation family as the region tuner.
    fn stage<const N: usize>(
        inputs: [ArrayType; N],
        function: impl FnOnce([ArrayTracer; N]) -> Result<ArrayTracer, ProgramError>,
    ) -> FlatProgram<Session> {
        trace_with_context(|_, inputs| function(inputs), inputs).unwrap().into_flat_program()
    }

    /// Derives the contract from the final program so a changed signature cannot cause a spurious mismatch.
    fn contract(program: &FlatProgram<Session>) -> KernelContract {
        let arrays =
            |types: &[Type]| types.iter().map(|r#type| <&ArrayType>::try_from(r#type).unwrap().clone()).collect();
        KernelContract::new(
            "ordinary",
            1,
            KernelEnvironment::Interpreter,
            KernelNumerics::Exact,
            arrays(&program.input_types()),
            arrays(&program.output_types()),
            vec![],
        )
        .unwrap()
    }

    /// Multiplies two BF16 matrices with the default precision and an F32 accumulator.
    fn product([left, right]: [ArrayTracer; 2]) -> Result<ArrayTracer, ProgramError> {
        left.dot_with_accumulation_type(&right, &DotDimensionNumbers::matmul(), DataType::F32)
    }

    /// Applies the runtime scale after contracting the last dimension of each input.
    fn scores([queries, keys, scale]: [ArrayTracer; 3]) -> Result<ArrayTracer, ProgramError> {
        let dimensions = DotDimensionNumbers::new(vec![1], vec![1], vec![], vec![]);
        queries.dot_with_accumulation_type(&keys, &dimensions, DataType::F32)?.mul(&scale)
    }

    #[test]
    fn test_validate_options() {
        let options = CompilationOptions::new(device_mesh_2x2());
        assert_eq!(validate_options(&options), Ok(()));
        let automatic = options.clone().with_automatic_input_layouts(vec![false, true]);
        assert_eq!(validate_options(&automatic), Err("kernel outlining requires default placement and layouts"));
        let profiled = options.with_feedback_directed_profile(FeedbackDirectedProfile::new(vec![1, 2, 3]));
        assert_eq!(
            validate_options(&profiled),
            Err("kernel outlining requires a fixed signature without a feedback profile"),
        );
    }

    #[test]
    fn test_recognize() {
        let left = ArrayType::new_static(DataType::BF16, [128, 32]);
        let right = ArrayType::new_static(DataType::BF16, [32, 64]);
        let matrix = stage([left.clone(), right], product);
        assert_eq!(recognize(&matrix, &contract(&matrix)), Ok(KernelPattern::MatrixProduct));

        let keys = ArrayType::new_static(DataType::BF16, [64, 32]);
        let inputs = [left, keys, ArrayType::scalar(DataType::F32)];
        let direct = stage(inputs.clone(), scores);
        let transposed =
            stage(inputs, |[queries, keys, scale]| product([queries, keys.transpose([1, 0])?])?.mul(&scale));
        let contract = contract(&direct);
        assert_eq!(recognize(&direct, &contract), Ok(KernelPattern::ScaledScores));
        assert_eq!(recognize(&transposed, &contract), Ok(KernelPattern::ScaledScores));
    }

    #[test]
    fn test_recognize_input_restrictions() {
        let matrix = ArrayType::new_static(DataType::BF16, [64, 64]);
        let partial = stage([matrix.clone(), ArrayType::new_static(DataType::BF16, [64, 63])], product);
        let placed = matrix.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])));
        let layout = stage([placed, matrix.clone()], product);
        let broadcast = stage([matrix.clone(), matrix, ArrayType::new_static(DataType::F32, [1])], scores);
        let expected = Err("unsupported kernel input types, shapes or placement");
        assert_eq!(recognize(&partial, &contract(&partial)), expected);
        assert_eq!(recognize(&layout, &contract(&layout)), expected);
        assert_eq!(recognize(&broadcast, &contract(&broadcast)), expected);
    }

    #[test]
    fn test_recognize_contract() {
        let matrix = ArrayType::new_static(DataType::BF16, [64, 64]);
        let inputs = [matrix.clone(), matrix.clone()];
        let product = stage(inputs.clone(), product);
        let output = ArrayType::new_static(DataType::F32, [64, 64]);
        let boundary = |inputs, numerics, aliases| {
            KernelContract::new(
                "ordinary",
                1,
                KernelEnvironment::Interpreter,
                numerics,
                inputs,
                vec![output.clone()],
                aliases,
            )
            .unwrap()
        };
        let tolerance = Tolerance::new(0.0, 0.0, 1).unwrap();
        let relaxed = boundary(inputs.to_vec(), KernelNumerics::Approximate(tolerance), vec![]);
        let expected = Err("kernel outlining requires exact results without input aliases");
        assert_eq!(recognize(&product, &relaxed), expected);

        // The leading lifted input is absent from the public contract.
        let captured = boundary(vec![matrix], KernelNumerics::Exact, vec![]);
        assert_eq!(
            recognize(&product, &captured),
            Err("kernel outlining requires the declared array boundary without captures or hidden state"),
        );

        // Even a pure trace can declare that its output replaces a same-typed input.
        let update = stage([output.clone()], |[input]| Ok(input));
        let aliased = boundary(vec![output.clone()], KernelNumerics::Exact, vec![(0, 0)]);
        assert_eq!(recognize(&update, &aliased), expected);
    }

    #[test]
    fn test_recognize_operand_order() {
        // Square inputs leave every wiring error below invisible in the result type.
        let matrix = ArrayType::new_static(DataType::BF16, [64, 64]);
        let inputs = [matrix.clone(), matrix.clone()];
        let swapped = stage(inputs.clone(), |[left, right]| product([right, left]));
        let repeated = stage(inputs, |[left, _]| product([left.clone(), left]));
        let expected = Err("matrix operands, contraction, precision or accumulation differ from the kernel");
        assert_eq!(recognize(&swapped, &contract(&swapped)), expected);
        assert_eq!(recognize(&repeated, &contract(&repeated)), expected);

        let inputs = [matrix.clone(), matrix, ArrayType::scalar(DataType::F32)];
        let wrong_axis = stage(inputs.clone(), |[queries, keys, scale]| product([queries, keys])?.mul(&scale));
        let swapped = stage(inputs.clone(), |[queries, keys, scale]| scores([keys, queries, scale]));
        assert_eq!(recognize(&wrong_axis, &contract(&wrong_axis)), expected);
        assert_eq!(recognize(&swapped, &contract(&swapped)), expected);

        let transposed =
            stage(inputs.clone(), |[queries, keys, scale]| product([queries.transpose([1, 0])?, keys])?.mul(&scale));
        let reversed = stage(inputs, |[queries, keys, scale]| scale.mul(&product([queries, keys.transpose([1, 0])?])?));
        assert_eq!(
            recognize(&transposed, &contract(&transposed)),
            Err("expected the two axes of the keys to be swapped")
        );
        assert_eq!(
            recognize(&reversed, &contract(&reversed)),
            Err("expected the product multiplied by the input scale")
        );
    }

    #[test]
    fn test_recognize_unscaled_return() {
        // Replay every instruction of the expected computation but return the identically typed intermediate product.
        let matrix = ArrayType::new_static(DataType::BF16, [64, 64]);
        let scaled = stage([matrix.clone(), matrix, ArrayType::scalar(DataType::F32)], scores);
        let mut builder = ProgramBuilder::new();
        let inputs = scaled.input_types().iter().map(|r#type| builder.add_input(r#type.clone())).collect::<Vec<_>>();
        builder.splice_program(&scaled, &inputs).unwrap();
        let unscaled = builder.instructions()[0].outputs().to_vec();
        let replayed = builder.build(unscaled, vec![Placeholder; 3], vec![Placeholder]).unwrap();
        assert_eq!(
            recognize(&replayed, &contract(&scaled)),
            Err("kernel outlining requires returning the final result unchanged"),
        );
    }

    #[test]
    fn test_recognize_precision() {
        let matrix = ArrayType::new_static(DataType::BF16, [64, 64]);
        let inputs = [matrix.clone(), matrix];
        let dimensions = DotDimensionNumbers::matmul();
        let precise = stage(inputs.clone(), |[left, right]| {
            left.dot_with_configuration(
                &right,
                &dimensions,
                DotInputPrecision::Highest.into(),
                Some(DataType::F32),
                None,
            )
        });
        let widened = stage(inputs, |[left, right]| left.dot(&right, &dimensions)?.convert_element_type(DataType::F32));
        let contract = contract(&precise);
        assert_eq!(
            recognize(&precise, &contract),
            Err("matrix operands, contraction, precision or accumulation differ from the kernel"),
        );
        assert_eq!(recognize(&widened, &contract), Err("no whole-region kernel pattern matches this computation"));
    }

    #[test]
    fn test_recognize_ordered_assertion_and_control_flow() {
        let matrix = ArrayType::new_static(DataType::BF16, [64, 64]);
        let inputs = [matrix.clone(), matrix, ArrayType::scalar(DataType::F32)];
        let checked = stage(inputs.clone(), |[queries, keys, scale]| {
            scale.equal(&scale)?.into_value().assert("scale must not be NaN", &[])?;
            scores([queries, keys, scale])
        });
        assert!(checked.effects().classes().contains(EffectClass::OrderedAssertion));
        let expected = Err("kernel outlining requires a pure region without nested computations");
        assert_eq!(recognize(&checked, &contract(&checked)), expected);

        let conditional = stage(inputs, |[queries, keys, scale]| {
            let value = scores([queries, keys, scale.clone()])?;
            let predicate = scale.equal(&scale)?.into_value();
            let result = predicate.condition(Ok, |value| value.add(&value), value.into_value())?;
            Ok(ValueProjection::<ArrayType>::into_projected(result)?)
        });
        assert_eq!(recognize(&conditional, &contract(&conditional)), expected);
    }

    #[test]
    fn test_recognize_after_transformation() {
        let matrix = ArrayType::new_static(DataType::BF16, [64, 64]);
        let local = stage([matrix.clone(), matrix], |inputs| product(inputs)?.reference_new()?.freeze());
        let exact = contract(&local);
        assert_eq!(
            recognize(&local, &exact),
            Err("kernel outlining requires a pure region without nested computations")
        );

        // Discharge eliminates the local allocation without changing the public boundary. Differentiating the result
        // retains the original product but adds tangent computations that a single product cannot replace.
        let pure = local.discharge_references(0).unwrap().into_program_without_external_references().unwrap();
        assert_eq!(recognize(&pure, &exact), Ok(KernelPattern::MatrixProduct));
        let differentiated = pure.jvp().unwrap().into_simplified().unwrap();
        assert_eq!(recognize(&differentiated, &contract(&differentiated)), Err("kernel outlining requires one result"));
    }
}
