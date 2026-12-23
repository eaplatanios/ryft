// ANCHOR: imports
use ryft::checkpoints::{Context, SaveOptions};
use ryft::optimizers::{Adam, AdamState, Optimizable, Optimizer};
use ryft::{
    Array, ArrayOperations, ArrayType, DataType, FillLike, Parameter,
    Parameterized, ProgramError, RandomAlgorithm, RandomState,
    differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create the initial state of the Checkpointing chapter.
    let optimizer = Adam::new(0.1);
    let point = Point { x: Array::scalar(0f32)?, y: Array::scalar(1f32)? };
    let initial = TrainingState {
        optimizer: optimizer.initialize(&point)?,
        point,
        random: RandomState::from_seed(RandomAlgorithm::ThreeFry, 42)?,
    };

    // Train for six steps without interruption, for comparison.
    let mut expected = initial.clone();
    for _ in 0..6 {
        expected = train_step(&optimizer, expected)?;
    }

    // Train for four steps and save only the point.
    let mut state = initial.clone();
    for _ in 0..4 {
        state = train_step(&optimizer, state)?;
    }
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("point");
    let context = Context::default();
    context.save(&path, &state.point, &SaveOptions::new())?;

    // Resume from the saved point. The optimizer state and the random state
    // were not saved, so they start again from their initial values.
    let point = context.load(&path, state.point.parameter_types()?)?;
    let mut state = TrainingState {
        optimizer: optimizer.initialize(&point)?,
        point,
        random: initial.random,
    };
    for _ in 0..2 {
        state = train_step(&optimizer, state)?;
    }

    let resumed = state.point.coordinates()?;
    let uninterrupted = expected.point.coordinates()?;
    println!("point only:    point = {resumed:.4?}");
    println!("uninterrupted: point = {uninterrupted:.4?}");
    assert_ne!(resumed, uninterrupted);

    Ok(())
}
// ANCHOR_END: main
