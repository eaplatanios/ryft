// ANCHOR: imports
use std::collections::VecDeque;
use std::error::Error;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use ryft::ArrayType;
use ryft::checkpoints::{
    Checkpointer, CheckpointerOptions, Context, FixedIntervalPolicy,
    ParameterizedHandler, SafetensorsFormat, SaveOptions, XlaArrayHandler,
};
use ryft::xla::{
    self, ArrayCompilationTracer, CompilationOptions, PlacementOptions,
    Session, jit,
};
// ANCHOR_END: imports

// ANCHOR: step
/// The model and the Adam state, which every step updates.
type TrainingState<P> = (Mlp<P>, ryft_optimizers::AdamState<P, Mlp<P>>);

/// The training state and one mini-batch of inputs and targets.
type StepInputs<P> = (TrainingState<P>, P, P);

/// The next training state and the loss of the mini-batch.
type StepOutputs<P> = (TrainingState<P>, P);

/// The checkpointer of the training state on an XLA device.
type DeviceCheckpointer = Checkpointer<ParameterizedHandler<XlaArrayHandler>>;

/// Number of examples in each mini-batch.
const BATCH_SIZE: usize = 8;

/// Number of mini-batches in the dataset, which the loop visits in turn.
const BATCH_COUNT: usize = 4;

/// Limit on queued mini-batches, including the next one to submit.
const PREFETCH: u64 = 2;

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
    let (updates, state) =
        optimizer.update(gradients, state, &model, &UpdateArguments::new())?;
    let model = model.apply_updates(updates)?;

    Ok(((model, state), loss))
}

/// Returns mini-batch `index` of a dataset of 32 examples near the four
/// corners of the XOR problem.
fn mini_batch(index: usize) -> Result<(Array, Array), ProgramError> {
    let mut inputs = Vec::with_capacity(2 * BATCH_SIZE);
    let mut targets = Vec::with_capacity(BATCH_SIZE);
    for example in index * BATCH_SIZE..(index + 1) * BATCH_SIZE {
        // Visit the four corners in turn and move each visit a little
        // closer to the origin.
        let scale = 1.0 - 0.05 * (example / 4) as f32;
        let x1 = if example % 2 == 0 { -scale } else { scale };
        let x2 = if example / 2 % 2 == 0 { -scale } else { scale };
        inputs.extend([x1, x2]);
        targets.push(if (x1 < 0.0) == (x2 < 0.0) { -1.0f32 } else { 1.0 });
    }
    Ok((
        Array::matrix(BATCH_SIZE, 2, inputs)?,
        Array::matrix(BATCH_SIZE, 1, targets)?,
    ))
}

/// Performs the updates in `updates` on `state` and offers the state after
/// each update to `checkpointer`.
fn train(
    session: &Session,
    step: &impl Fn(
        StepInputs<xla::Array>,
    ) -> Result<StepOutputs<xla::Array>, xla::Error>,
    checkpointer: &mut DeviceCheckpointer,
    mut state: TrainingState<xla::Array>,
    updates: Range<u64>,
) -> Result<TrainingState<xla::Array>, Box<dyn Error>> {
    let mut batches = VecDeque::new();
    let mut next = updates.start;
    for index in updates.clone() {
        // ANCHOR: prefetch
        // Queue up to `PREFETCH` mini-batches. A copy for a later step
        // can overlap the current step. Earlier steps may still be running.
        while next < updates.end && next < index + PREFETCH {
            let batch = mini_batch(next as usize % BATCH_COUNT)?;
            let options = PlacementOptions::default();
            batches.push_back(session.place(batch, options)?);
            next += 1;
        }
        let (inputs, targets) = batches.pop_front().ok_or("no mini-batch")?;
        // ANCHOR_END: prefetch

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
        // Offer the state to the checkpointer, whose policy decides whether
        // to save it. A save copies the arrays to the host before it
        // returns, so the next step can reuse their buffers.
        if checkpointer.save(update, &state, &SaveOptions::new())? {
            println!("saved the state after update {update}");
        }
        // ANCHOR_END: save
    }

    Ok(state)
}

/// Checks both counts after `step` updates and copies the model and its
/// two sets of Adam moments to the host for comparison.
fn snapshot(
    (model, optimizer): &TrainingState<xla::Array>,
    step: u64,
) -> Result<Vec<f32>, xla::Error> {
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
    // XLA can run on, and copy the model and the four XOR examples to a
    // device.
    let session = Session::new()?;
    let (model, inputs, targets) =
        session.place((model, inputs, targets), PlacementOptions::default())?;

    // Create the optimizer and its initial state for this model.
    let optimizer = Adam::new(0.05);
    let state = optimizer.initialize(&model)?;
    let training = (model, state);

    // Compile the whole step for one device. Donating the training state
    // lets XLA reuse its buffers for the next training state.
    let mesh = session.mesh([])?;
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
    let directory = tempfile::tempdir()?;
    let handler = XlaArrayHandler::new(&session, mesh);
    let format = Arc::new(SafetensorsFormat);
    let context = Context::new(ParameterizedHandler::new(handler, format));
    let options = CheckpointerOptions::new()
        .with_save_decision_policy(FixedIntervalPolicy::new(50)?);
    let mut checkpointer =
        Checkpointer::new(directory.path(), context, options)?;
    // ANCHOR_END: checkpointer

    // Train for 101 updates and keep a host snapshot for comparison.
    let training = train(&session, &step, &mut checkpointer, training, 0..101)?;
    let uninterrupted = snapshot(&training, 101)?;

    // ANCHOR: resume
    // Keep the array types so the checkpointer knows what to restore.
    let types = training.parameter_types()?;

    // Release the device state to simulate losing it in an interruption.
    drop(training);

    // Restore the latest checkpoint and repeat the update that follows it.
    let saved = checkpointer.latest().ok_or("no checkpoint")?.step();
    assert_eq!(saved, 100);
    let training = checkpointer.load(Some(saved), types)?;
    println!("restored the state after update {saved}");
    let training =
        train(&session, &step, &mut checkpointer, training, saved..saved + 1)?;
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
    let (model, _) =
        train(&session, &step, &mut checkpointer, training, saved + 1..200)?;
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

    // Count dispatch misses. The restored state has different input types,
    // so its first update needs a second specialization.
    let statistics = dispatcher.statistics();
    println!(
        "dispatch misses = {}, hits = {}",
        statistics.dispatch_misses, statistics.dispatch_hits
    );
    assert_eq!(
        (statistics.dispatch_misses, statistics.dispatch_hits),
        (2, 199)
    );

    Ok(())
}
// ANCHOR_END: main
