// ANCHOR: point
/// A point in the plane with one parameter per coordinate.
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

// ANCHOR: xla-coordinates
impl Point<xla::Array> {
    /// Copies both coordinates to the host and reads them as Rust values.
    fn coordinates(&self) -> Result<[f32; 2], xla::Error> {
        let x = self.x.copy_to_host()?.elements::<f32>()?[0];
        let y = self.y.copy_to_host()?.elements::<f32>()?[0];
        Ok([x, y])
    }
}
// ANCHOR_END: xla-coordinates

// ANCHOR: state
/// Everything that the next training step depends on.
#[derive(Clone, Parameterized)]
struct TrainingState<P: Parameter> {
    point: Point<P>,
    random: P,
}
// ANCHOR_END: state
