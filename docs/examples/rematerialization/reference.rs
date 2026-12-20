// ANCHOR: imports
use ryft::{
    Array, ArrayOperation, ArrayType, DataType, DomainTracer, Dot,
    DotDimensionNumbers, DotsSavable, EagerContext, EverythingSavable, Memory,
    Mul, NoStorage, NothingSavable, ProgramError, Reduce,
    RematerializationPolicyFn, ResidualDecision, ResidualPolicy,
    ResidualRejection, SaveAndOffloadOnlyTheseNames, SaveOnlyTheseNames,
    SavedResidual, Sin, SinOperation, Tag, differentiate_at, rematerialize,
    saved_residuals,
};
// ANCHOR_END: imports

// ANCHOR: main
/// Value that a rematerialized function receives for reference arrays.
type ArrayTracer = DomainTracer<EagerContext<Array, ArrayOperation<Array>>>;

/// Returns the types of the input `x` and the weights `w` of `layer`.
fn input_types() -> (ArrayType, ArrayType) {
    (
        ArrayType::new_static(DataType::F32, [4]),
        ArrayType::new_static(DataType::F32, [4, 3]),
    )
}

/// Returns the input `x` and the weights `w` of `layer`.
fn inputs() -> Result<(Array, Array), ProgramError> {
    let x = Array::vector(vec![0.1f32, 0.2, 0.3, 0.4])?;
    let weights =
        vec![0.5f32, -0.1, 0.2, 0.3, 0.4, -0.2, -0.6, 0.1, 0.3, 0.2, -0.3, 0.1];
    Ok((x, Array::matrix(4, 3, weights)?))
}

/// Prints the values that differentiation saves under the name `name`.
fn print_saved(name: &str, saved: Vec<SavedResidual<ArrayType>>) {
    println!("{name}:");
    for residual in saved {
        println!("  {residual}");
    }
}

/// Prints what differentiation saves for `layer` under `policy`, and checks
/// that the gradient does not depend on the policy.
fn report<P: Clone + ResidualPolicy<ArrayType>>(
    policy: P,
    expected: &(Array, Array),
) -> Result<(), Box<dyn std::error::Error>> {
    let name = policy.name().to_owned();
    let function =
        rematerialize(|(x, w): (ArrayTracer, ArrayTracer)| layer(x, w))
            .with_policy(policy);
    let saved = saved_residuals(|inputs| function.call(inputs), input_types())?;
    print_saved(&name, saved);
    let gradient =
        differentiate_at(inputs()?).gradient(|inputs| function.call(inputs))?;
    assert_eq!(&gradient, expected);

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Differentiate `layer` without rematerialization, and list the values
    // that the backward computation receives.
    let expected =
        differentiate_at(inputs()?).gradient(|(x, w)| layer(x, w))?;
    let saved = saved_residuals(
        |(x, w): (ArrayTracer, ArrayTracer)| layer(x, w),
        input_types(),
    )?;
    print_saved("without rematerialize", saved);

    // Compare the built-in policies, including one that saves values by name.
    report(NothingSavable, &expected)?;
    report(EverythingSavable, &expected)?;
    report(DotsSavable, &expected)?;
    report(SaveOnlyTheseNames::new(["hidden"]), &expected)?;

    // Define a policy that saves the outputs of `sin` and recomputes
    // everything else.
    let save_sines = RematerializationPolicyFn::new::<ArrayType>(|candidate| {
        let saved = candidate.producers().iter().any(|producer| {
            producer.payload::<SinOperation<ArrayType>>().is_some()
        });
        let decision = if saved {
            ResidualDecision::<NoStorage>::Save
        } else {
            ResidualDecision::Recompute
        };
        Ok::<_, ResidualRejection>(decision)
    })
    .with_name("save_sines");
    report(save_sines, &expected)?;

    // Request pinned host memory for the saved value tagged `hidden`.
    // The reference backend changes its type without moving the data.
    let host = Memory::Host { pinned: true };
    let names = Vec::<String>::new();
    report(
        SaveAndOffloadOnlyTheseNames::new(names, ["hidden"], host)?,
        &expected,
    )?;

    Ok(())
}
// ANCHOR_END: main
