// ANCHOR: state
/// Everything that the next training step depends on.
#[derive(Clone, Parameterized)]
struct TrainingState<P: Parameter> {
    point: Point<P>,
    optimizer: AdamState<P, Point<P>>,
    random: P,
}
// ANCHOR_END: state
