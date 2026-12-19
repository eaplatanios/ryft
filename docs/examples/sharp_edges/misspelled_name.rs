// ANCHOR: imports
use ryft::{
    Array, ArrayOperation, ArrayType, DataType, DomainTracer, Dot,
    DotDimensionNumbers, EagerContext, Mul, NothingSavable, ProgramError,
    Reduce, ResidualPolicy, SaveOnlyTheseNames, Sin, Tag, rematerialize,
    saved_residuals,
};
// ANCHOR_END: imports

// ANCHOR: main
/// Value that a rematerialized function receives for arrays of the
/// reference backend.
type ArrayTracer = DomainTracer<EagerContext<Array, ArrayOperation<Array>>>;

/// Lists the values that differentiation saves for `layer` under `policy`.
fn saved<P: Clone + ResidualPolicy<ArrayType>>(
    policy: P,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let function =
        rematerialize(|(x, w): (ArrayTracer, ArrayTracer)| layer(x, w))
            .with_policy(policy);
    let types = (
        ArrayType::new_static(DataType::F32, [4]),
        ArrayType::new_static(DataType::F32, [4, 3]),
    );
    let saved = saved_residuals(|inputs| function.call(inputs), types)?;
    Ok(saved.iter().map(ToString::to_string).collect())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // List what the policy saves for the name of the tag in `layer` and for
    // a misspelling of it.
    for name in ["hidden", "hiden"] {
        println!("save only {name:?}:");
        for residual in saved(SaveOnlyTheseNames::new([name]))? {
            println!("  {residual}");
        }
    }

    // Check that the misspelled policy saves what `NothingSavable` saves.
    let misspelled = saved(SaveOnlyTheseNames::new(["hiden"]))?;
    assert_eq!(misspelled, saved(NothingSavable)?);

    Ok(())
}
// ANCHOR_END: main
