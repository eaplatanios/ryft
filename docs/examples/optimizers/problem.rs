// ANCHOR: imports
use ryft::{
    Array, ArrayOperations, Parameter, Parameterized, ProgramError,
    differentiate_at,
};
use ryft_optimizers::{Adam, Optimizable, Optimizer, UpdateArguments};
// ANCHOR_END: imports

// ANCHOR: point
/// A point in the plane. Each coordinate is a leaf that the optimizer
/// updates.
#[derive(Clone, Parameterized)]
struct Point<P: Parameter> {
    x: P,
    y: P,
}

/// Squared distance between the point and `(target, target)`.
fn loss<A: ArrayOperations>(
    point: &Point<A>,
    target: &A,
) -> Result<A, ProgramError> {
    let dx = point.x.clone() - target.clone();
    let dy = point.y.clone() - target.clone();
    Ok(dx.clone() * dx + dy.clone() * dy)
}
// ANCHOR_END: point

// ANCHOR: coordinates
impl Point<Array> {
    /// Reads both coordinates as Rust values.
    fn coordinates(&self) -> Result<[f32; 2], ProgramError> {
        Ok([self.x.elements::<f32>()?[0], self.y.elements::<f32>()?[0]])
    }
}
// ANCHOR_END: coordinates
