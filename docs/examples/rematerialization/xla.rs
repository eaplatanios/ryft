// ANCHOR: imports
use ryft::xla::{PlacementOptions, Session};
use ryft::{
    Array, ArrayType, DataType, DomainTracer, Dot, DotDimensionNumbers,
    DotsSavable, EverythingSavable, Memory, Mul, NoStorage, NothingSavable,
    ProgramError, ProjectedContext, Reduce, RematerializationPolicyFn,
    ResidualDecision, ResidualPolicy, ResidualRejection,
    SaveAndOffloadOnlyTheseNames, SaveOnlyTheseNames, SavedResidual, Sin,
    SinOperation, Tag, differentiate_at, rematerialize, saved_residuals,
};
// ANCHOR_END: imports

// ANCHOR: main
/// Value that a rematerialized function receives for XLA arrays.
type ArrayTracer = DomainTracer<ProjectedContext<Session, ArrayType>>;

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
/// that the gradient does not depend on the policy beyond rounding.
fn report<P: Clone + ResidualPolicy<ArrayType>>(
    session: &Session,
    policy: P,
    expected: &(Vec<f32>, Vec<f32>),
) -> Result<(), Box<dyn std::error::Error>> {
    let name = policy.name().to_owned();
    let function =
        rematerialize(|(x, w): (ArrayTracer, ArrayTracer)| layer(x, w))
            .with_policy(policy);
    let saved = saved_residuals(|inputs| function.call(inputs), input_types())?;
    print_saved(&name, saved);
    let inputs = session.place(inputs()?, PlacementOptions::default())?;
    let (x, w) =
        differentiate_at(inputs).gradient(|inputs| function.call(inputs))?;
    let x = x.copy_to_host()?.elements::<f32>()?;
    let w = w.copy_to_host()?.elements::<f32>()?;

    // A recomputed value can round differently from a saved one on some
    // devices, so the gradients are compared with a tolerance of 1e-6.
    assert_eq!(x.len(), expected.0.len());
    assert_eq!(w.len(), expected.1.len());
    let actual = x.iter().chain(&w);
    let expected = expected.0.iter().chain(&expected.1);
    assert!(actual.zip(expected).all(|(a, b)| (a - b).abs() <= 1e-6));

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a session, which connects this program to the devices that
    // XLA can run on.
    let session = Session::new()?;

    // Differentiate `layer` without rematerialization, and list the values
    // that the backward computation receives.
    let inputs = session.place(inputs()?, PlacementOptions::default())?;
    let (x, w) = differentiate_at(inputs).gradient(|(x, w)| layer(x, w))?;
    let x = x.copy_to_host()?.elements::<f32>()?;
    let w = w.copy_to_host()?.elements::<f32>()?;
    let expected = (x, w);
    let saved = saved_residuals(
        |(x, w): (ArrayTracer, ArrayTracer)| layer(x, w),
        input_types(),
    )?;
    print_saved("without rematerialize", saved);

    // Compare the built-in policies, including one that saves values by name.
    report(&session, NothingSavable, &expected)?;
    report(&session, EverythingSavable, &expected)?;
    report(&session, DotsSavable, &expected)?;
    report(&session, SaveOnlyTheseNames::new(["hidden"]), &expected)?;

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
    report(&session, save_sines, &expected)?;

    // ANCHOR: offload
    // Request pinned host memory for the saved value tagged `hidden`.
    // The residual list shows the request even on a CPU.
    let host = Memory::Host { pinned: true };
    let names = Vec::<String>::new();
    report(
        &session,
        SaveAndOffloadOnlyTheseNames::new(names, ["hidden"], host)?,
        &expected,
    )?;
    // ANCHOR_END: offload

    Ok(())
}
// ANCHOR_END: main
