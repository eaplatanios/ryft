// ANCHOR: state
/// The arrays that change from one training step to the next.
#[derive(Clone, Parameterized)]
struct TrainingState<P: Parameter> {
    point: Point<P>,
    optimizer: AdamState<P, Point<P>>,
    random: RandomState<P>,
}
// ANCHOR_END: state
