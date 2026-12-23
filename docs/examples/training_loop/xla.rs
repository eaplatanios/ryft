// ANCHOR: imports
use std::error::Error;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use tempfile::tempdir;

use ryft::checkpoints::{
    Checkpointables, Checkpointer, CheckpointerOptions, Context,
    FixedIntervalPolicy, ParameterizedHandler, SafetensorsFormat, SaveOptions,
    StatefulHandler, XlaArrayHandler,
};
use ryft::datasets::{
    DataLoader, DatasetError, FixedPlanner, PlacedDataLoader, Remainder,
};
use ryft::optimizers::{Adam, AdamState, Optimizable, Optimizer};
use ryft::xla::{
    Array as DeviceArray, ArrayCompilationTracer, CompilationOptions,
    Error as XlaError, PlacementOptions, Session, jit,
};
use ryft::{
    Array, ArrayOperations, ArrayType, DeviceMesh, DotDimensionNumbers,
    MeshAxis, MeshAxisType, Parameter, Parameterized, Placement, ProgramError,
    ReductionKind, Sharding, differentiate_at,
};
// ANCHOR_END: imports

// ANCHOR: step
/// The model and the Adam state, which every step updates.
type TrainingState<P> = (Mlp<P>, AdamState<P, Mlp<P>>);

/// The training state and one mini-batch of inputs and targets.
type StepInputs<P> = (TrainingState<P>, P, P);

/// The next training state and the loss of the mini-batch.
type StepOutputs<P> = (TrainingState<P>, P);

/// The checkpointer of the training state on an XLA device.
type DeviceCheckpointer = Checkpointer<ParameterizedHandler<XlaArrayHandler>>;

/// The loader of the inputs and targets, which it places on the device.
type DeviceLoader = PlacedDataLoader<DataLoader<(Array, Array)>>;

/// Number of examples in the dataset.
const EXAMPLE_COUNT: usize = 32;

/// Number of examples in each mini-batch.
const BATCH_SIZE: usize = 8;

/// Number of passes over the dataset, with four updates each.
const EPOCH_COUNT: u64 = 50;

/// Performs one training step on the tracers of a compiled function.
fn train_step(
    optimizer: &Adam<f64>,
    ((model, state), inputs, targets): StepInputs<ArrayCompilationTracer>,
) -> Result<StepOutputs<ArrayCompilationTracer>, ProgramError> {
    // Differentiate the loss with respect to the model, using the
    // mini-batch as captured data.
    let (loss, gradients) = differentiate_at(model.clone())
        .with_captures((inputs, targets))
        .value_and_gradient(|model, (inputs, targets)| {
            loss(&model, &inputs, &targets)
        })?;

    // Update both the model and the running statistics of Adam.
    let (update, state) = optimizer.update(&model, gradients, state)?;
    let model = model.apply_update(update)?;

    Ok(((model, state), loss))
}

/// Returns the inputs and the target of example `index`, which is near one
/// of the four corners of the XOR problem.
fn example(index: usize) -> ([f32; 2], f32) {
    // Visit the four corners in turn and move each visit a little closer to
    // the origin.
    let scale = 1.0 - 0.05 * (index / 4) as f32;
    let x1 = if index % 2 == 0 { -scale } else { scale };
    let x2 = if index / 2 % 2 == 0 { -scale } else { scale };
    ([x1, x2], if (x1 < 0.0) == (x2 < 0.0) { -1.0 } else { 1.0 })
}

// ANCHOR: loader
/// Creates the loader of the training data for all epochs.
fn loader(
    session: &Session,
    mesh: DeviceMesh,
) -> Result<DeviceLoader, DatasetError> {
    // Assign one example to each of the eight rows of a mini-batch.
    let examples = (0..EXAMPLE_COUNT).map(example).collect::<Vec<_>>();
    let planner = FixedPlanner::new(&examples, 1, BATCH_SIZE, Remainder::Drop)?;

    // Turn the example of each row into arrays on worker threads.
    let loader = DataLoader::new(examples, planner, |_, examples| {
        let (inputs, target) = examples[0];
        let inputs =
            Array::vector(inputs.to_vec()).map_err(DatasetError::custom)?;
        let targets =
            Array::vector(vec![target]).map_err(DatasetError::custom)?;
        Ok((inputs, targets))
    })?;

    // Stack the rows and copy each mini-batch to the devices along the mesh
    // axis `data` before the training loop asks for it.
    let loader = loader.with_epoch_count(EPOCH_COUNT);
    PlacedDataLoader::new(loader, session, mesh, "data")
}
// ANCHOR_END: loader

/// Performs the updates in `updates` on `state` with the next mini-batches
/// of `loader`. Offers the state after each update to `checkpointer`.
fn train(
    step: &impl Fn(
        StepInputs<DeviceArray>,
    ) -> Result<StepOutputs<DeviceArray>, XlaError>,
    checkpointer: &mut DeviceCheckpointer,
    loader: &mut DeviceLoader,
    mut state: TrainingState<DeviceArray>,
    updates: Range<u64>,
) -> Result<TrainingState<DeviceArray>, Box<dyn Error>> {
    let context = checkpointer.context().clone();
    for index in updates {
        // ANCHOR: batch
        // Take the next mini-batch. The loader usually has it on the device
        // already and continues with the ones that follow.
        let batch = loader.next().transpose()?.ok_or("no mini-batch")?;
        let (inputs, targets) = batch.into_value();
        // ANCHOR_END: batch

        // Run the compiled step, which takes the state by value and
        // returns the next one.
        let (next_state, loss) = step((state, inputs, targets))?;
        state = next_state;

        // Print the loss of every 50th update. Reading it on the host waits
        // for the step that computed it.
        let update = index + 1;
        if update % 50 == 0 {
            let loss = loss.copy_to_host()?.elements::<f32>()?[0];
            println!("update {update:>3}: loss = {loss:.4}");
        }

        // ANCHOR: save
        // Offer the state and the position of the loader to the
        // checkpointer, whose policy decides whether to save them. A save
        // copies the arrays to the host before it returns, so the next step
        // can reuse their buffers.
        let entries = Checkpointables::new()
            .with("state", context.handler(), &state)
            .with("loader", &StatefulHandler::Replicated, loader);
        let options = SaveOptions::new();
        if checkpointer.save_checkpointables(update, &entries, &options)? {
            println!("saved the state after update {update}");
        }
        // ANCHOR_END: save
    }

    Ok(state)
}

/// Checks both counts after `step` updates and copies the model and its
/// two sets of Adam moments to the host for comparison.
fn snapshot(
    (model, optimizer): &TrainingState<DeviceArray>,
    step: u64,
) -> Result<Vec<f32>, XlaError> {
    // Check that bias correction and the schedule advanced together.
    let adam = optimizer.adam();
    for count in [adam.count(), optimizer.learning_rate().count()] {
        let value = count.copy_to_host()?.elements::<i32>()?[0];
        assert_eq!(value as u64, step);
    }

    // Visit the weights and biases in the same order in all three groups.
    let mut values = Vec::<f32>::new();
    for group in [model, adam.first_moments(), adam.second_moments()] {
        for array in group.parameters() {
            values.extend(array.copy_to_host()?.elements::<f32>()?);
        }
    }
    assert_eq!(values.len(), 3 * 17);
    assert!(values.iter().all(|value| value.is_finite()));

    Ok(values)
}
// ANCHOR_END: step

// ANCHOR: main
fn main() -> Result<(), Box<dyn Error>> {
    // Keep the four exact XOR examples for the final prediction check.
    let (model, inputs, targets) = xor_problem()?;

    // Create a session, which connects this program to the devices that
    // XLA can run on, and a mesh with one of them. A mesh with more devices
    // along `data` would split each mini-batch between them.
    let session = Session::new()?;
    let mesh = session.mesh([MeshAxis::new("data", 1, MeshAxisType::Auto)?])?;

    // Copy the model and the four XOR examples to every device of the mesh.
    let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 0);
    let placement = Placement::new(mesh.clone(), sharding)?;
    let (model, inputs, targets) = session
        .place((model, inputs, targets), PlacementOptions::to(placement))?;

    // Create the optimizer and its initial state for this model.
    let optimizer = Adam::new(0.05);
    let state = optimizer.initialize(&model)?;
    let training = (model, state);

    // Compile the whole step for this mesh. Donating the training state
    // lets XLA reuse its buffers for the next training state.
    let options = CompilationOptions::new(mesh.clone()).with_donation_flags((
        vec![true; training.parameter_count()],
        false,
        false,
    ));
    let dispatcher = jit::<_, StepInputs<ArrayType>, StepOutputs<ArrayType>, _>(
        |(), inputs| Ok(train_step(&optimizer, inputs)?),
        &session,
        options,
    );
    let step = |inputs| dispatcher.execute((), inputs);

    // ANCHOR: checkpointer
    // Create a checkpointer in a temporary directory. Its XLA array handler
    // copies device arrays to the host to save them and places restored
    // arrays on the mesh. The policy saves after every 50th update.
    let directory = tempdir()?;
    let handler = XlaArrayHandler::new(&session, mesh.clone());
    let format = Arc::new(SafetensorsFormat);
    let context = Context::new(ParameterizedHandler::new(handler, format));
    let options = CheckpointerOptions::new()
        .with_save_decision_policy(FixedIntervalPolicy::new(50)?);
    let mut checkpointer =
        Checkpointer::new(directory.path(), context, options)?;
    // ANCHOR_END: checkpointer

    // Train for 101 updates and keep a host snapshot for comparison.
    let mut batches = loader(&session, mesh.clone())?;
    let training =
        train(&step, &mut checkpointer, &mut batches, training, 0..101)?;
    let uninterrupted = snapshot(&training, 101)?;

    // ANCHOR: resume
    // Keep the array types so the checkpointer knows what to restore.
    let types = training.parameter_types()?;

    // Stop prefetching and release the device state before restarting.
    drop((batches, training));

    // Restore the state and the position of a new loader from the latest
    // checkpoint.
    let saved = checkpointer.latest().ok_or("no checkpoint")?.step();
    assert_eq!(saved, 100);
    let mut batches = loader(&session, mesh)?;
    let context = checkpointer.context().clone();
    let requests = (
        ("state", context.handler(), types),
        ("loader", StatefulHandler::Replicated, &mut batches),
    );
    let (training, ()) =
        checkpointer.load_checkpointables(Some(saved), requests)?;
    println!("restored the state after update {saved}");

    // Repeat the update that follows the checkpoint.
    let updates = saved..saved + 1;
    let training =
        train(&step, &mut checkpointer, &mut batches, training, updates)?;
    let resumed = snapshot(&training, saved + 1)?;

    // Compare every parameter and moment after the repeated update.
    assert_eq!(uninterrupted.len(), resumed.len());
    let difference = uninterrupted
        .iter()
        .zip(&resumed)
        .map(|(uninterrupted, resumed)| (uninterrupted - resumed).abs())
        .fold(0.0f32, f32::max);
    println!("largest difference after update {}: {difference}", saved + 1);
    assert!(difference <= 1e-6);
    // ANCHOR_END: resume

    // ANCHOR: timing
    // Time updates 102 through 200. Wait at both ends so earlier work
    // is excluded and every timed step finishes before the clock stops.
    session.synchronize()?;
    let start = Instant::now();
    let updates = saved + 1..200;
    let (model, _) =
        train(&step, &mut checkpointer, &mut batches, training, updates)?;
    session.synchronize()?;
    eprintln!("updates {}..=200 took {:?}", saved + 2, start.elapsed());
    // ANCHOR_END: timing

    // Close the run after the final save and propagate any error.
    checkpointer.close()?;

    // Check the predictions for the four XOR examples.
    let predictions = model.forward(&inputs)?.copy_to_host()?;
    let predictions = predictions.elements::<f32>()?;
    let targets = targets.copy_to_host()?.elements::<f32>()?;
    println!("predictions = {predictions:.3?}");
    assert_eq!(predictions.len(), targets.len());
    for (prediction, target) in predictions.iter().zip(targets) {
        assert!((prediction - target).abs() < 0.1);
    }

    // Count dispatch misses. The restored step counts of Adam have different
    // types, so the first update after them needs a second specialization.
    let statistics = dispatcher.statistics();
    println!(
        "dispatch misses = {}, hits = {}",
        statistics.dispatch_misses, statistics.dispatch_hits,
    );
    assert_eq!(
        (statistics.dispatch_misses, statistics.dispatch_hits),
        (2, 199),
    );

    Ok(())
}
// ANCHOR_END: main
