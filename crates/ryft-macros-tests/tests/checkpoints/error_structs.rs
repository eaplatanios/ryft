use ryft::Checkpointable;

#[derive(Checkpointable)]
struct Tuple(u64);

#[derive(Checkpointable)]
struct Empty {}

#[derive(Checkpointable)]
enum State {
    Step(u64),
}

#[derive(Checkpointable)]
#[checkpoint(json)]
struct Invalid {
    step: u64,
}

fn main() {}
