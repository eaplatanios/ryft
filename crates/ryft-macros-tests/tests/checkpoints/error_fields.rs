use ryft::Checkpointable;

#[derive(Checkpointable)]
struct Ambiguous {
    #[checkpoint(json, stateful)]
    cursor: u32,
}

#[derive(Checkpointable)]
struct PerProcess {
    #[checkpoint(per_process)]
    cursor: u32,
}

#[derive(Checkpointable)]
struct Duplicate {
    step: u64,
    #[checkpoint(name = "Step")]
    iteration: u64,
}

#[derive(Checkpointable)]
struct Path {
    #[checkpoint(name = "../model")]
    weight: u64,
}

#[derive(Checkpointable)]
struct Unknown {
    #[checkpoint(skip)]
    field: u64,
}

fn main() {}
