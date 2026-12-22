// ANCHOR: imports
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use ryft::checkpoints::{
    CheckpointError, Context, JsonHandler, MultiprocessingOptions,
    ParameterizedHandler, SafetensorsFormat, SaveOptions,
    StatefulCheckpointable, XlaArrayHandler, XlaProcessBarrier,
};
use ryft::xla::{self, DistributedRuntime, Session};
use ryft::{
    Checkpointable, DeviceMesh, FileSystemPath, Parameter, Parameterized,
};
// ANCHOR_END: imports

// ANCHOR: save
/// Each process saves its shards and restores the same checkpoint.
fn save_and_restore(
    runtime: DistributedRuntime,
    session: Session,
    mesh: DeviceMesh,
    directory: &Path,
    training: TrainingState<xla::Array>,
) -> Result<(), Box<dyn std::error::Error>> {
    // Save the model by itself. The barrier coordinates all writers.
    let model = &training.model;
    let path = directory.join("model");
    let barrier = Arc::new(XlaProcessBarrier::new(runtime.clone()));
    let processes = MultiprocessingOptions::new(
        barrier.process_index(),
        barrier.process_count(),
    )?
    .with_barrier(barrier.clone())
    .with_attempt_id("run-1")
    .with_barrier_timeout(Some(Duration::from_secs(600)));
    let handler = ParameterizedHandler::new(
        XlaArrayHandler::new(&session, mesh),
        Arc::new(SafetensorsFormat),
    );
    let context = Context::new(handler).with_multiprocessing_options(processes);
    let mut response =
        context.save_async(&path, model.clone(), SaveOptions::new())?;

    // Prepare the next batch here. Wait before the next step so the worker
    // releases its share of the device buffers.
    response.result(None)?;

    // Share reads of the model among the processes that hold replicas.
    let restored =
        context.load_and_broadcast(&path, model.parameter_types()?)?;
    assert_eq!(restored.weight.shape(), model.weight.shape());

    // Save the full training state to a separate checkpoint. Each loader
    // writes its cursor under the name for its own process.
    let path = directory.join("training");
    context.save_checkpointables(
        &path,
        &training.checkpointables(&context),
        &SaveOptions::new(),
    )?;

    // Restore device arrays and each process's cursor in one request.
    let model_types = training.model.parameter_types()?;
    let optimizer_types = training.optimizer.parameter_types()?;
    let loader = Loader { cursor: Vec::new() };
    let request = TrainingState::<xla::Array>::checkpoint_loads(
        &context,
        model_types,
        optimizer_types,
        loader,
    );
    let restored =
        context.load_checkpointables_and_broadcast(&path, request)?;
    assert_eq!(restored.step, training.step);
    assert_eq!(restored.loader.cursor, training.loader.cursor);

    // Read only the weights and the step from this same checkpoint.
    let model_types = training.model.parameter_types()?;
    let requests = (
        ("state", context.handler(), model_types),
        ("step", JsonHandler::default(), ()),
    );
    let (weights, step) =
        context.load_checkpointables_and_broadcast(&path, requests)?;
    assert_eq!(step.as_u64(), Some(training.step));
    assert_eq!(weights.weight.shape(), training.model.weight.shape());

    Ok(())
}
// ANCHOR_END: save
