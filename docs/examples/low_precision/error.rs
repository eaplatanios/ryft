// ANCHOR: imports
use ryft::{ArrayOperations, ProgramError, ReductionKind};
// ANCHOR_END: imports

// ANCHOR: error
/// Largest relative error of the vector `approximation` with respect
/// to the vector `exact`, whose elements must not be zero.
fn max_relative_error<A: ArrayOperations>(
    approximation: &A,
    exact: &A,
) -> Result<A, ProgramError> {
    let errors =
        (approximation.clone() - exact.clone()).abs()? / exact.abs()?;
    errors.reduce(&[0], ReductionKind::Max)
}
// ANCHOR_END: error
