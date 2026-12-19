// ANCHOR: imports
use std::sync::Arc;

use ryft::checkpoints::{
    Checkpointer, CheckpointerOptions, Context, LatestN, ParameterizedHandler,
    SafetensorsFormat, SaveOptions, StepMetadata, XlaArrayHandler,
};
use ryft::xla::{self, PlacementOptions, Session};
use ryft::{
    Array, ArrayOperations, ArrayType, DataType, FillLike, Parameter,
    Parameterized, ProgramError, Random, RandomAlgorithm, differentiate_at,
};
use ryft_optimizers::{
    Adam, AdamState, Optimizable, Optimizer, UpdateArguments,
};
// ANCHOR_END: imports

// ANCHOR: step
/// Draws a target between 2 and 4 and takes one Adam step toward it.
fn train_step(
    optimizer: &Adam<f64>,
    state: TrainingState<xla::Array>,
) -> Result<TrainingState<xla::Array>, ProgramError> {
    // Draw a sample from the generator state, which also returns
    // the advanced state for the next draw.
    let sample_type = ArrayType::scalar(DataType::F32);
    let (random, sample) = state.random.random_uniform(&sample_type)?;
    let two = sample.fill_like(2f32)?;
    let target = sample * two.clone() + two;

    // Compute the gradients and take one Adam step.
    let (_, gradients) = differentiate_at(state.point.clone())
        .with_captures(target)
        .value_and_gradient(|point, target| loss(&point, &target))?;
    let (updates, optimizer_state) = optimizer.update(
        gradients,
        state.optimizer,
        &state.point,
        &UpdateArguments::new(),
    )?;
    let point = state.point.apply_updates(updates)?;

    Ok(TrainingState { point, optimizer: optimizer_state, random })
}
// ANCHOR_END: step

// ANCHOR: main
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a session, which connects this program to the devices that
    // XLA can run on, and copy the point and the generator state to a
    // device. The generator state of the ThreeFry algorithm is two `u64`
    // words, here seeded with 42.
    let session = Session::new()?;
    let point = Point { x: Array::scalar(0f32)?, y: Array::scalar(1f32)? };
    let random_type = RandomAlgorithm::ThreeFry.state_type();
    let random = Array::from_elements(random_type, &[42u64, 0])?;
    let (point, random) =
        session.place((point, random), PlacementOptions::default())?;

    // Create the initial state on the same device.
    let optimizer = Adam::new(0.1);
    let initial = TrainingState {
        optimizer: optimizer.initialize(&point)?,
        point,
        random,
    };

    // Train for six steps without interruption, for comparison.
    let mut expected = initial.clone();
    for _ in 0..6 {
        expected = train_step(&optimizer, expected)?;
    }

    // Open a run directory with a checkpointer, which saves the state under
    // the number of each step and keeps the latest two saves. The handler
    // copies device arrays to safetensors files and loads them back onto
    // the device mesh that holds the initial state.
    let directory = tempfile::tempdir()?;
    let mesh = initial.point.x.mesh().clone();
    let arrays = XlaArrayHandler::new(&session, mesh);
    let handler =
        ParameterizedHandler::new(arrays, Arc::new(SafetensorsFormat));
    let open = || {
        let context = Context::new(handler.clone());
        let options = CheckpointerOptions::new()
            .with_preservation_policy(LatestN::new(2));
        Checkpointer::new(directory.path(), context, options)
    };

    // Train for four steps, save after each one, and stop.
    let mut checkpointer = open()?;
    let mut state = initial.clone();
    for step in 1..=4 {
        state = train_step(&optimizer, state)?;
        checkpointer.save(step, &state, &SaveOptions::new())?;
    }
    checkpointer.close()?;

    // Open the run again and load the latest step into the parameter types
    // of the initial state.
    let mut checkpointer = open()?;
    let steps: Vec<u64> =
        checkpointer.checkpoints().iter().map(StepMetadata::step).collect();
    let latest = checkpointer.latest().ok_or("no saved step")?.step();
    println!("saved steps = {steps:?}, resuming after step {latest}");
    assert_eq!(steps, [3, 4]);
    assert_eq!(latest, 4);
    let mut state =
        checkpointer.load(Some(latest), initial.parameter_types()?)?;

    // Take the remaining steps. Each save replaces the oldest checkpoint.
    for step in latest + 1..=6 {
        state = train_step(&optimizer, state)?;
        checkpointer.save(step, &state, &SaveOptions::new())?;
    }
    let steps: Vec<u64> =
        checkpointer.checkpoints().iter().map(StepMetadata::step).collect();
    assert_eq!(steps, [5, 6]);
    checkpointer.close()?;

    // Compare both coordinates at full precision with the uninterrupted run.
    let resumed = state.point.coordinates()?;
    let uninterrupted = expected.point.coordinates()?;
    println!("resumed:       point = {resumed:.4?}");
    println!("uninterrupted: point = {uninterrupted:.4?}");
    assert_eq!(resumed, uninterrupted);

    Ok(())
}
// ANCHOR_END: main
