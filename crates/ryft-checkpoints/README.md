<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-checkpoints-wordmark.svg"
    alt="ryft-checkpoints" width="626">
</p>

---

<p align="center">
  Saving and Restoring Model Parameters and Training State in Ryft
</p>

---

<p align="center">
  <a href="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml"><img
    src="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://crates.io/crates/ryft-checkpoints"><img
    src="https://img.shields.io/crates/v/ryft-checkpoints.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/ryft-checkpoints"><img
    src="https://docs.rs/ryft-checkpoints/badge.svg" alt="API Reference"></a>
  <a href="https://platanios.ai/ryft/"><img
    src="https://img.shields.io/badge/guide-platanios.ai%2Fryft-blue" alt="Guide"></a>
</p>

`ryft-checkpoints` saves and restores model parameters and other training state. You can save a model on a cluster,
inspect a single parameter on your laptop and resume training on a different device mesh. You can also checkpoint a data
loader on its own. The library draws on [Orbax](https://orbax.readthedocs.io/en/latest/) and uses the `Parameterized`
trait from [`ryft-core`][ryft-core] for structures of arrays.

- [Save one checkpoint](#example) or [save by step](#saving-by-step).
- [Run in the background](#saving-and-loading-in-the-background), [group named values](#saving-and-loading-named-values)
  or [save in stages and edit a checkpoint](#saving-in-stages-and-editing-a-checkpoint).
- [Choose storage](#choosing-storage-and-placement), [write indexed safetensors](#writing-indexed-safetensors),
  [configure Zarr](#choosing-a-zarr-layout) and [limit memory use](#limiting-and-measuring-transfers).
- [Save sharded arrays](#saving-sharded-arrays), [restore on a different mesh](#restoring-sharded-arrays)
  or [resize arrays](#changing-shapes-and-placement).
- [Handle preemption](#preemption-and-restart) or [recover between durable saves](#recovering-between-durable-saves).
- [Import released weights](#importing-released-weights) or [export a model](#exporting-models) for other libraries.

For a step-by-step introduction, read [Checkpointing][guide-checkpointing] in the [Ryft guide][guide].

## Example

Suppose a layer has two weights and one bias. After saving both, can we read back just the weights?

The `checkpoints` feature of `ryft` exposes this crate as `ryft::checkpoints`. This example uses only host arrays, so
you can skip XLA. Run `cargo add ryft --no-default-features --features checkpoints` and `cargo add tempfile` in a Rust
project. Put the following code in `src/main.rs` and run `cargo run`. The temporary directory lets you run it again
without overwriting any data.

```rust
use ryft::checkpoints::{Context, ParameterizedHandler, ParameterizedOptions, SaveOptions};
use ryft::{Array, ArrayType, DataType};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("layer");
    let context = Context::default();
    let layer = (Array::vector(vec![2.0f32, -1.0])?, Array::scalar(0.5f32)?);
    context.save(&path, &layer, &SaveOptions::new())?;

    // Inspect the shape of the weights without reading either array.
    let saved = context.state_metadata(&path)?;
    assert_eq!(saved.metadata().parameters()[0].shape(), &[2]);

    // Use the same pair as in `layer`, with an `ArrayType` in place of each array.
    let weights_type = ArrayType::new_static(DataType::F32, [2]);
    let bias_type = ArrayType::scalar(DataType::F32);
    let structure = (weights_type.clone(), bias_type);
    assert_eq!(context.load(&path, structure)?, layer);

    // The first element of the saved pair has path `$.0`. Allow the bias to remain unread.
    let options = ParameterizedOptions::new().with_prefix("$.0").with_partial_load(true);
    let weights_only = Context::new(ParameterizedHandler::default().with_options(options));
    let mut response = weights_only.load_async(&path, weights_type)?;
    assert_eq!(response.result(None)?, layer.0);

    Ok(())
}
```

`context.save` writes both arrays to `layer/state/parameters.safetensors`. Their names, `$.0` and `$.1`, come from their
positions in the pair. You can inspect the paths, shapes and data types of both parameters in `layer/state/_METADATA`
without opening the safetensors file. The `data_type` field uses the Ryft `DataType` variant name. For example, a
Boolean parameter appears as `"Boolean"` in `_METADATA` and `"BOOL"` in the safetensors header.

Pass `context.load` a parameterized structure of array types. In the first call, Ryft uses `weights_type` to check the
vector at `$.0` and `bias_type` to check the scalar at `$.1`. If both shapes and data types match, the function returns
the two arrays as a pair.

The second context uses a `ParameterizedHandler` configured for partial loading. The prefix selects `$.0` and lets Ryft
skip the bias. The load runs in the background. Change the prefix to `$.1` and `response.result(None)?` returns an error
because the bias is a scalar. To read the bias instead, request `ArrayType::scalar(DataType::F32)` with that prefix.
Ranks must always match. Changing a dimension requires an explicit [fill value](#changing-shapes-and-placement).

If you do not have the model definition, `context.load_parameters(&path, "state")?` returns a `BTreeMap` from each
original `ParameterPath` to its array. Ryft records container paths, including empty containers, in
`ParameterizedMetadata::container_paths()`. The paths can tell you where a container belongs but cannot distinguish an
empty vector from an empty map. To reconstruct a Rust type, supply a parameterized structure or implement an `Importer`.
Ryft never instantiates a type by name from a checkpoint.

## Saving by Step

Pass a `Context` to `Checkpointer::new` to organize checkpoints by step. The step can count updates, batches or another
increasing quantity. A `SaveDecisionPolicy` chooses when to save and a `PreservationPolicy` chooses which steps to keep.
Use a separate directory for each run because retention also applies to previous saves in that directory. Even with
`SaveOptions::with_force(true)`, the step must exceed the latest saved step. Forcing a save bypasses only the policy.

This program changes the bias of the [example layer](#example) at each step. The default policy saves every new step.
`LatestN` keeps the latest two. `layer.parameter_types()` keeps each array's layout and sharding.

```rust
use ryft::checkpoints::{Checkpointer, CheckpointerOptions, Context, LatestN, SaveOptions};
use ryft::{Array, Parameterized};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let options = CheckpointerOptions::new().with_preservation_policy(LatestN::new(2)).with_background_deletion(true);
    let mut checkpointer = Checkpointer::new(directory.path(), Context::default(), options)?;
    let mut layer = (Array::vector(vec![2.0f32, -1.0])?, Array::scalar(0.0f32)?);

    for step in 1..=3 {
        layer.1 = Array::scalar(0.5 * step as f32)?;
        assert!(checkpointer.save(step, &layer, &SaveOptions::new())?);
    }

    // Wait for deletion of step 1 before checking the history.
    checkpointer.wait()?;
    let steps = checkpointer.checkpoints().iter().map(|entry| entry.step()).collect::<Vec<_>>();
    assert_eq!(steps, [2, 3]);

    let structure = layer.parameter_types()?;
    assert_eq!(checkpointer.load(Some(2), structure.clone())?.1, Array::scalar(1.0f32)?);
    assert_eq!(checkpointer.load(None, structure)?, layer);
    Ok(())
}
```

Each step has a `<step>/_CHECKPOINT_METADATA` file and a `<step>/state/` directory. Use `None` to load the latest step
or `Some(2)` for step 2. `checkpointer.load_async` waits for a pending save or deletion before choosing the step. Call
`response.result(None)?` to collect the restored state. The checkpointer waits for readers before removing a step.
Coordinate readers in other jobs or checkpointers separately.

Use `CustomSteps` to protect particular steps, `LatestDuration` for a trailing time window or `EveryNStepsClosest` to
keep the closest checkpoints to periodic targets. `AnyPreservationPolicy::for_continuous_checkpointing` keeps exact
interval matches and the two newest steps. To rank checkpoints by several metrics, supply a scoring function to
`BestN::from_metric`. The newest step always survives retention.

To delete a step explicitly in the background, call `checkpointer.delete_async(step)?`. With
`with_background_deletion(true)`, even a synchronous save can return before pruning finishes. The cached history can
still include old steps until `checkpointer.wait()?` collects the result. Call `checkpointer.close()?` before exiting to
report outstanding save or deletion errors.

For metrics alone, read `checkpointer.checkpoints()` even while a save is running. To inspect step 2 without loading
arrays, call `checkpointer.state_metadata(2)?`. The returned `StepMetadata<ParameterizedMetadata>` adds `step()` and
dereferences to `CheckpointMetadata<ParameterizedMetadata>`. Use `checkpointer.checkpointables_metadata(2)?` to list
entry names and handlers or `checkpointer.checkpointable_metadata(2, "state", &handler)?` to inspect one entry. These
three queries wait for a pending change.

Pass shared run metadata as JSON to `CheckpointerOptions::with_custom_metadata`. Ryft writes it only if the run has no
root metadata yet. `checkpointer.root_metadata()?` reads the saved `RootMetadata` without waiting for a pending save or
deletion and returns `None` if the file is absent.

## Changing Shapes and Placement

A vocabulary grows by one token. The checkpoint holds a pair of arrays, an embedding table at `$.0` and its optimizer
state at `$.1`. How can you keep the two rows of the table, `[1, 2]` and `[3, 4]`, add a third row and leave the
optimizer state unread?

In the [example project](#example), enable `xla` alongside `checkpoints` on `ryft`. Keep `tempfile`, the signature of
`main` and its final `Ok(())`. Replace the imports and the rest of the function body with the following lines. The mesh
has one local device, so `copy_to_host` can read the entire table.

```rust
use std::sync::Arc;

use ryft::checkpoints::{
    Context, ParameterizedHandler, ParameterizedOptions, SafetensorsFormat, SaveOptions, XlaArrayHandler,
};
use ryft::xla::Session;
use ryft::{Array, ArrayType, DataType, Sharding};

// Save a table of two embeddings and their optimizer state on the host.
let directory = tempfile::tempdir()?;
let path = directory.path().join("original");
let table = Array::matrix(2, 2, vec![1f32, 2.0, 3.0, 4.0])?;
let moments = Array::matrix(2, 2, vec![0f32; 4])?;
Context::default().save(&path, &(table, moments), &SaveOptions::new())?;

// Create a session and replicate the table on a mesh of one device.
let session = Session::new()?;
let mesh = session.mesh([])?;
let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 2);

// Restore the first array of the pair and fill the new row with zeros.
let options = ParameterizedOptions::new()
    .with_prefix("$.0")
    .with_partial_load(true)
    .with_shape_adjustment(Array::scalar(0.0f32)?);
let arrays = XlaArrayHandler::new(&session, mesh);
let handler = ParameterizedHandler::new(arrays, Arc::new(SafetensorsFormat)).with_options(options);
let target = ArrayType::new_static(DataType::F32, [3, 2]).with_sharding(sharding)?;
let context = Context::new(handler);
let embeddings = context.load(&path, target)?;
let expected = vec![1f32, 2.0, 3.0, 4.0, 0.0, 0.0];
assert_eq!(embeddings.copy_to_host()?.elements::<f32>()?, expected);
```

The first two rows keep their values. The new row starts at zero because `with_shape_adjustment` supplies a zero fill.
The same rule adds 128 rows to a table of 32,000 rows and 768 columns when the target shape is `[32_128, 768]`. For a
large table, inspect only the new rows to avoid copying the whole table back to the host.

Shrinking the table keeps its first rows. On each axis Ryft keeps indices from zero up to the smaller extent, so one
axis can grow while another shrinks. Name mapping happens first. Changing shape is opt-in. Ryft requires a scalar in the
destination data type for every array whose shape changes. If the saved table holds `BF16` values, also enable
`with_data_type_conversion(true)`. The fill remains `F32`.

For a mixed-precision model, use `with_shape_adjustment_fn` to choose a scalar from the parameter path and requested
array type. Return `None` for parameters that must keep their stored shape.

For changes that require computation, use an `Importer`. For example, an importer can split a combined projection,
read weights from two sources or initialize a layer that has no saved parameters.

## Saving and Loading in the Background

Use `context.load_async` to read a checkpoint while you do other work. It takes the same path and input as
`context.load`. To keep training during a save, pass owned state and options to `context.save_async`. Keep the
checkpoint intact until the worker finishes.

Both return an `AsyncResponse`. Call `response.result(None)?` to collect the result, including errors or
`CheckpointError::WorkerPanicked` if the worker panicked. After a timeout from `response.result(Some(timeout))`, the
worker keeps running and you can try again. Dropping the response waits and discards the result.

When saving by step, `checkpointer.save_async` returns `Ok(true)` if a worker started or `Ok(false)` if the step was
skipped. The checkpointer keeps the worker to update its history. Call `checkpointer.check_for_errors()?` to collect a
finished save without blocking on one in progress.

To request cancellation, call `response.cancel()` or `checkpointer.cancel(step)` for a managed save.
`Cancellation::Requested` means that the worker received the request. `Cancellation::TooLate` means that the worker
finished, passed its last cancellation point or has no pending save for that step. Running handlers can delay
cancellation. Still call `response.result(None)` or `checkpointer.wait()`. Successful cancellation returns
`CheckpointError::Canceled`. A failed cleanup can leave unpublished files behind.

A worker can outlive its caller, so values sent to or from the worker must be `Send` and `'static`. Both host and XLA
handlers support background saves and loads. `XlaArrayHandler` keeps a clone of the session handle. The worker uses the
same XLA client and compilation cache.

Use `checkpointer.save_async_with(step, options, || Ok(state.clone()))?` to clone the state only when the checkpointer
accepts the step. The closure runs on the caller's thread after the previous save succeeds and Ryft checks the
destination. If any writer fails to prepare its state, the whole group abandons that save.

To prepare several named values this way, return `OwnedCheckpointables` from the closure of
`checkpointer.save_checkpointables_async_with(step, options, ...)`. For example, copy the training state to host memory
and record the position of the data loader, so that the next training step can already reuse the device buffers.

If you pass `state.clone()` to `save_async`, the XLA arrays share their device buffers with the worker. A training step
can request buffer donation so XLA can reuse input buffers for its outputs. Ryft skips donation for arrays whose buffers
are still shared. The next step may then need space for both the saved state and its replacement, increasing peak device
memory usage.

For a managed XLA save, borrow the training state and give higher scores to parameters you want to donate first.
Continue [the embedding example](#changing-shapes-and-placement) before `Ok(())`. The resized table is now the whole
state, so its path is the root `$`. Reset the handler's load options to remove the `$.0` prefix before saving and
restoring the table by step.

```rust
use ryft::checkpoints::{Checkpointer, CheckpointerOptions};
use ryft::{ParameterPath, Parameterized};

// Reset the load options because the table now occupies the root.
let handler = context.handler().clone().with_options(ParameterizedOptions::new());

// Create a checkpointer to save the resized table by step.
let mut checkpointer =
    Checkpointer::new(directory.path().join("resized"), Context::new(handler), CheckpointerOptions::new())?;

// Stage the table before returning so the next update can donate it.
let state = embeddings;
let step = 1;
let will_donate = ParameterPath::is_root;
let options = SaveOptions::new();
let started = checkpointer.save_staged_async(step, &state, options, |path, _| {
    usize::from(will_donate(path))
})?;

// Start the next update here, then check for any save error.
if started {
    checkpointer.wait()?;
}

// Restore the staged snapshot and check that the new row survived.
assert!(started);
let restored = checkpointer.load(Some(step), state.parameter_types()?)?;
assert_eq!(restored.copy_to_host()?.elements::<f32>()?, expected);
checkpointer.close()?;
```

Every writer offers the same step with `save_staged_async`. A skipped step does no staging. For an accepted step, the
callers agree on tile ownership before downloading data. Each caller copies only its assigned pieces, even when several
devices hold the same values. Ties follow parameter order. A zero score leaves that parameter's downloads to the worker.

Retained host tiles share up to half of a finite write budget across saves. The rest stays available for downloads,
encoding and storage. For example, with a 64 MiB write limit, up to 32 MiB can stay staged while the worker writes.
The transfer limit applies to each download and can be smaller than a tile. Allow enough working space for the format,
including complete arrays if the format assembles them in memory. With an unlimited write budget, all selected tiles
can stay in host memory. The worker shares device buffers for parameters whose local tiles could not be staged.

For a standalone `context.save_async`, `XlaArrayHandler::stage_for_save` creates a caller-owned snapshot that preserves
the local replicas and sharding. Each selected parameter must fit in one transfer and have a supported host placement.
Budget separately for that snapshot because the helper releases its reservations when it returns.

`XlaArrayHandler::with_pinned_staging(true)` requests pinned host memory. During a streamed save, Ryft reuses one
download buffer per tile and falls back to ordinary host memory if the device cannot register it for direct access. Even
after cancellation, Ryft waits for an outstanding copy before releasing the buffer and its reservation.

If memory is tight, use `save` or wait for the worker before starting the next step. For `context.save_async`, call
`response.result(None)?`. For `checkpointer.save_async`, call `checkpointer.wait()?`. A background load can allocate
device buffers before you collect the result, so release any unneeded arrays before calling `load_async`.

## Saving and Loading Named Values

For a model and its optimizer, `save` and `load` are usually enough. The two can share one parameterized structure,
which Ryft saves as `state`. To attach a small JSON value such as the current epoch, use
`SaveOptions::with_custom_metadata`.

Use `save_checkpointables` to save a data loader's position alongside the model. Implement `StatefulCheckpointable` on
the loader. In `save`, write the cursor to a file in the directory Ryft provides. In `load`, read the cursor back into
the existing loader so it can resume with its worker threads running and its network connections open.

When you add the loader to `Checkpointables`, choose a `StatefulHandler` based on how the processes read the dataset.

- If every process has the same cursor, use `StatefulHandler::Replicated`. The primary writes one copy that all
  processes read.
- If each process reads a different shard, use `StatefulHandler::per_process(context.multiprocessing_options())`. This
  constructs `StatefulHandler::PerProcess` with the context's process index and count. For an entry named `loader`, two
  processes write to `loader/process-0-of-2/` and `loader/process-1-of-2/`. On an object store, each process must write
  at least one file so its directory exists when loading. Restore with the same shard assignment. Ryft rejects an
  invalid index or a different process count before updating the loader.

To restore the cursor, pass `(("loader", &handler, &mut loader),)` to `context.load_checkpointables`. Ryft checks all
the names before running the first handler. Restore mutable cursors last because Ryft cannot undo changes made in place
if a later handler fails.

To save a model configuration alongside the arrays, give `state` and `config` separate entries. The synchronous
`context.save_checkpointables` borrows both values through publication. For a background save, move each handler and
value into `OwnedCheckpointables`.

To try it, run `cargo add serde_json` in the [example project](#example). In the `ryft::checkpoints` import at the top
of the file, replace `ParameterizedHandler` and `ParameterizedOptions` with `JsonHandler` and `OwnedCheckpointables`.
Replace the code between the `layer` declaration and `Ok(())` with the following lines.

```rust
let entries = OwnedCheckpointables::new()
    .with("state", context.handler().clone(), layer)
    .with("config", JsonHandler::default(), serde_json::json!({"width": 2}));
context.save_checkpointables_async(&path, entries, SaveOptions::new())?.result(None)?;

let structure = (ArrayType::new_static(DataType::F32, [2]), ArrayType::scalar(DataType::F32));
let requests = (("state", context.handler().clone(), structure), ("config", JsonHandler::default(), ()));
let (restored, config) = context.load_checkpointables_async(&path, requests)?.result(None)?;
assert_eq!(config["width"], 2);
assert_eq!(restored.1, Array::scalar(0.5f32)?);
```

A tuple groups up to twelve requests and returns values in request order. To read just the configuration before
building the model, call `context.load_checkpointables(&path, (("config", JsonHandler::default(), ()),))?`. Then pass
the model structure to `context.load` or `context.load_async`. An empty request tuple `()` checks only finalization and
readability of the checkpoint record. With a `Checkpointer`, supply a step number for saves and `Some(step)` or `None`
for loads.

For a shared batch number alone, use `Context::new(JsonHandler::default())`. Save a JSON value such as
`serde_json::json!({"next_batch": 42})` or another value that implements `serde::Serialize`. Load with
`context.load(&path, ())?` to get a `serde_json::Value`. To name this entry `loader` instead of `state`, use
`Context::without_handler()` and supply a JSON handler in `save_checkpointables`.

### Deriving a Mixed Checkpoint

When the same fields travel together at every step, derive `Checkpointable` to declare their names and handlers once.
This example saves a model, its optimizer, the step number and a data loader's cursor. The model and optimizer are
generic so the same definitions also work with XLA arrays.

Use the `checkpoints` feature and `tempfile` as in the [example](#example). Replace `src/main.rs` with the next two
blocks and run `cargo run`.

```rust
use ryft::checkpoints::{CheckpointError, Context, SaveOptions, StatefulCheckpointable};
use ryft::{Array, Checkpointable, FileSystemPath, Parameter, Parameterized};

/// A single weight, saved as an array under the model's name.
#[derive(Clone, Parameterized)]
struct Model<P: Parameter> {
    weight: P,
}

/// The momentum for that weight, saved separately from the model.
#[derive(Clone, Parameterized)]
struct Optimizer<P: Parameter> {
    momentum: P,
}

/// A loader that saves its position in the dataset.
struct Loader {
    cursor: Vec<u8>,
}

impl StatefulCheckpointable for Loader {
    fn save(&self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        directory.join("cursor").write(&self.cursor)?;

        Ok(())
    }

    fn load(&mut self, directory: &FileSystemPath) -> Result<(), CheckpointError> {
        self.cursor = directory.join("cursor").read()?;

        Ok(())
    }
}

/// A model, its optimizer, a JSON counter and one cursor per process.
#[derive(Checkpointable)]
struct TrainingState<P: Parameter> {
    #[checkpoint(name = "state")]
    model: Model<P>,

    optimizer: Optimizer<P>,

    #[checkpoint(json)]
    step: u64,

    #[checkpoint(stateful, per_process)]
    loader: Loader,
}
```

Each field uses its Rust name unless you supply `name`. Keeping the model under `state` lets an inference job continue
to load just the model with `context.load`. The model and optimizer each use the context's default handler. The JSON
field must support Serde serialization and owned deserialization. Use `#[checkpoint(stateful)]` without `per_process`
for a shared cursor.

At step 10 the loader has reached position 6. Start the new loader with an empty cursor and check that restoring the
checkpoint returns it to position 6. Then read the model alone from the same path.

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a context that stores host arrays in safetensors files.
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("mixed");
    let context = Context::default();
    let state = TrainingState {
        model: Model { weight: Array::scalar(2f32)? },
        optimizer: Optimizer { momentum: Array::scalar(-0.5f32)? },
        step: 10,
        loader: Loader { cursor: vec![6] },
    };

    // Save all four entries to the same checkpoint.
    context.save_checkpointables(&path, &state.checkpointables(&context), &SaveOptions::new())?;

    // Supply the requested array types and a loader with an empty cursor.
    let model_types = state.model.parameter_types()?;
    let optimizer_types = state.optimizer.parameter_types()?;
    let loader = Loader { cursor: Vec::new() };
    let request = TrainingState::<Array>::checkpoint_loads(&context, model_types, optimizer_types, loader);
    let restored = context.load_checkpointables(&path, request)?;
    assert_eq!(restored.step, state.step);
    assert_eq!(restored.loader.cursor, state.loader.cursor);
    assert_eq!(restored.model.weight, state.model.weight);
    assert_eq!(restored.optimizer.momentum, state.optimizer.momentum);

    // Read the named model alone through the default entry.
    let model = context.load(&path, state.model.parameter_types()?)?;
    assert_eq!(model.weight, state.model.weight);

    Ok(())
}
```

Pass non-JSON inputs in declaration order. Supply an initialized `loader` with the dataset and connections to
keep. The request takes ownership of it and returns it as `restored.loader` with the saved cursor. Ryft validates all
names against one checkpoint generation and restores stateful fields last. If a loader fails, earlier external effects
cannot be undone. Use manual requests to restore into a borrowed loader.

For background work, pass `state.into_checkpointables(&context)` to `save_checkpointables_async` and the same kind of
request to `load_checkpointables_async`. The values and handlers that move to a worker must be `Send` and `'static`.
With a `Checkpointer`, build the entries and requests with `checkpointer.context()` and supply a step in place of the
path. The generated functions clone the default handler when they need it. Use `Context::without_handler()` when
every field has an explicit handler.

If you depend on `ryft-checkpoints` directly, import `ryft_checkpoints::Checkpointable` and place
`#[checkpoint(crate = "ryft_checkpoints")]` below the derive. For a renamed `ryft` facade, use
`#[ryft(crate = "my_ryft")]` instead.

### Inspecting Metadata

Call `context.state_metadata(&path)?` to inspect `state` with the default handler. A `ParameterizedHandler` reads
`state/_METADATA` for the storage format and each parameter's path, shape and data type. To inspect several entries from
the same checkpoint, call `context.inspect_checkpointables(&path, (("model", handler), ("optimizer", handler)))?` with a
shared reference to a `ParameterizedHandler`. The result contains a pair in request order. Each handler must implement
`CheckpointableInspector`. With `JsonHandler` the entire value is in one file, so load it directly.

Standalone functions use the operation attached to a `FileSystemPath`. A plain path has default memory limits and no
statistics reporter. Use the context functions above for
[shared limits and reporting](#limiting-and-measuring-transfers).

- `checkpointables_metadata(&path)?` lists the entry names and handlers in `_CHECKPOINT_METADATA`. This works even if
  there is no `state` entry.
- `checkpointable_metadata(&path, "model", context.handler())?` inspects a named entry with the given handler.
- `parameterized_metadata(&path, "model")?` reads parameter descriptions without a handler, even when the original
  device runtime or storage format is unavailable.

Each query also returns the checkpoint path, timestamps, metrics and custom metadata. Call `into_metadata()` to keep
just the requested details. `metric("loss")` returns `None` if no loss was recorded. The `with_*` functions on
`CheckpointMetadata` update only the in-memory result.

`initialization_time()` returns the start of the save as a `SystemTime`. `commit_time()` returns `Some(time)` if Ryft
recorded a commit timestamp or `None` for checkpoints published with a commit file. `time()` returns the commit time
when available and the start time otherwise.

## Saving in Stages and Editing a Checkpoint

If only one layer fits in memory at a time, save each layer separately. The session borrows the handlers until
publication, but each value can go out of scope as soon as its save returns. The following program uses the
[example project](#example). It saves two layers under `state` and a separate batch number.

```rust
use ryft::checkpoints::{Context, JsonHandler, SaveOptions};
use ryft::{Array, ArrayType, DataType, ParameterPath};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("1");
    let context = Context::default();
    let handler = context.handler();
    let json = JsonHandler::default();
    let mut save = context.begin_save(&path, "initial", SaveOptions::new())?;

    for index in 0..2 {
        let prefix = ParameterPath::root().index(index);
        let layer = Array::scalar(index as f32)?;
        save.save_parameters("state", prefix, handler, &layer)?;
    }

    save.save("batch", &json, &42u64)?;
    assert_eq!(save.load("batch", &json, ())?, 42);
    save.finalize()?;

    // Publish an inference checkpoint without the batch number. Keep the original available for training.
    let inference = directory.path().join("inference");
    let mut edit = context.begin_edit(&path, &inference, "export")?;
    edit.remove("batch")?;
    edit.finalize()?;

    let structure = vec![ArrayType::scalar(DataType::F32); 2];
    let layers = context.load(&inference, structure)?;
    assert_eq!(layers[1], Array::scalar(1.0f32)?);
    Ok(())
}
```

Ordinary loads and step discovery see the checkpoint only after `finalize` publishes it. Before then, use
`save.load_parameters("state", &prefix, handler, input)` to read one completed subtree with its original structure. Each
prefix must be disjoint. Ryft reserves each entry's directory before writing so two names cannot overwrite one another
on file systems that treat them as equivalent.

Ryft records completed contributions in a manifest. Before publication, the primary checks the file names and sizes of
each whole entry. This catches missing or truncated files. A change that preserves the file size can go undetected. For
parameter subtrees, the primary checks the saved arrays and streams the parts into the selected safetensors files or
Zarr chunks. Allow space for the parts and the assembled entry. The primary runs each saved entry's finalization hook
after publication.

Choose a fresh attempt identifier for each session. All writers must use the same identifier and perform the same
changes in order. You can correct a rejected name before writing. If a write fails, call `abort`. If `finalize` fails,
check whether the destination was published before retrying. Dropping the session leaves its staging directory intact.
After a crash or failed finalization, stop all writers for the attempt. Use `context.cleanup_session(&path, "initial")?`
with a fresh coordination context to remove the staging files, even if setup stopped before Ryft wrote the attempt
marker.

To edit in place, pass `&path` as both arguments to `begin_edit`. For a separate copy, choose a destination outside the
source. Call `edit.save("batch", &json, &value)?` to replace the batch number. A set of parameter subtrees replaces an
entire named entry. To remove the last entry, use `context.delete` or `checkpointer.delete`.

Both forms copy every untouched entry, including all of its chunks. Keep the source available until the edit completes.
On object stores, publication also copies staged files into the final generation. If an object is also a directory
prefix, as with `state/a` and `state/a/b`, Ryft rejects the copy to avoid losing an object.

Ryft recognizes two views of the same object store when they share an `Arc`. If you open separate clients for the same
bucket, give both views the same identifier with `ObjectStoreFileSystem::with_storage_id("s3://my-bucket")`. Choose a
unique name for the storage root, excluding any key prefix. Include the endpoint if bucket names can repeat. Ryft
compares identifiers literally. Without a shared handle or matching identifiers, it cannot detect a destination nested
inside the source across clients.

Sessions need conditional writes. In-place edits switch `_CHECKPOINT_METADATA` under an exclusive local file lock or
with a conditional object-store update. If another editor publishes first, the stale edit fails.

On local and shared mounts, each writer needs permission to create and reopen a writable sibling ending in `.ryft-lock`.
The mount must support atomic replacement and honor exclusive file locks across all writers. Stop writers using the
older directory-lock protocol before upgrading. The two protocols cannot coordinate with each other.

Closing the handle or exiting the process releases the lock. Leave the empty lock file in place between writes so all
writers lock the same file. A later writer can reclaim a partial `.ryft-pending` file under that lock. Ryft reserves
both suffixes for checkpoint storage. Removing the checkpoint also removes its lock files.

One grouped read uses one generation throughout. Separate calls can see different generations. Use Ryft's loading
functions or `PersistedCheckpointMetadata::entry_directory` to locate the active files. After an edit, the original
`state` directory under the checkpoint root can still hold the previous values.

Old generations and failed edits can occupy as much space as a full checkpoint each. Stop editors and wait for
independent readers before calling `context.cleanup_generations(&path)?`. For a managed step, call
`checkpointer.wait()?` before editing and `checkpointer.reload()?` afterward to refresh the history. Use
`checkpointer.cleanup_generations(step)?` to wait for its own readers before cleanup. Coordinate readers in other jobs
or checkpointers separately.

## Choosing Storage and Placement

`Context::new(handler)` uses `handler` for `save`, `load` and their asynchronous counterparts. Use
`context.with_handler(other)` to change the handler while keeping the same process and publication settings. The path
selects the file system for every checkpoint.

If you implement `FileSystem`, use `storage_location` to pair a normalized path with a shared handle to its storage.
A wrapper can delegate this to the underlying file system. Implement `list` to return sorted `DirectoryEntry` values.
`FileSystemPath::list()` uses `ListingMode::Discovery` to find checkpoint names among unrelated files. Staging and
copying use `ListingMode::Strict`, which must fail if any child would be lost. Include file sizes when available so Ryft
can validate a directory without querying each file separately.

For a model, `ParameterizedHandler::new(parameter_handler, format)` pairs a `ParameterHandler` that moves parameters to
and from host arrays with an `ArrayFormat` that stores those arrays. Pass the resulting handler to `Context::new`.

With a local path, `Context::default()` uses `HostArrayHandler`, `SafetensorsFormat` and the local file system. The
`ryft-checkpoints` crate enables only `safetensors` by default and uses `ryft-core` and `ryft-macros`.

- `safetensors` supports one file per structure or indexed shards. Without this feature, choose a format explicitly with
  `ParameterizedHandler::new`. You can still use `JsonHandler`, `StatefulHandler` and `Context::without_handler()` with
  all optional features disabled.
- `xla` adds [`ryft-pjrt`][ryft-pjrt] and [`ryft-xla`][ryft-xla]. `XlaArrayHandler` restores arrays onto a device mesh.
  A process barrier coordinates saves through the distributed XLA runtime. Each platform feature of `ryft-xla` (i.e.,
  `cuda-12`, `cuda-13`, `rocm-10`, `tpu`, `neuron`, `metal`, and `mps`) is available under the same name and enables
  `xla`.
- `object-store` adds a dependency on [`object_store`](https://docs.rs/object_store) and a file system for S3, GCS,
  Azure Blob Storage, and other object stores. Streaming writers upload files larger than 64 MiB one part at a time.
  To use a cloud backend, enable the `aws`, `gcp`, or `azure` feature of `object_store` in your project.
- `hugging-face` adds a file system for repositories on the [Hugging Face Hub](https://huggingface.co). Pass its paths
  to the functions that read Safetensors files to load the weights of a model without downloading them first, or
  [export a model](#exporting-models) to the Hub.
- `zarr` stores each structure in a [Zarr](https://zarr.dev/) version 3 group with one array per parameter. You can
  choose a chunk shape for each array and group several chunks into one indexed storage shard.
- `zstd` enables `zarr` and adds Zstandard compression. The writer leaves chunks uncompressed unless you call
  `ZarrFormat::with_zstd`. Reading compressed chunks also requires this feature.

The `checkpoints` feature of the `ryft` crate exposes `ryft::checkpoints` with safetensors support. With `xla`,
which `ryft` enables by default, it includes the XLA array handler and the process barrier. The `hugging-face`,
`object-store`, `zarr`, and `zstd` features have the same names in both crates. In `ryft`, `zarr` and `zstd`
enable `checkpoints`, but `hugging-face` and `object-store` do not.

On local disks, Ryft publishes a checkpoint by renaming a temporary directory in one step (`PublicationMode::Atomic`).
On the Hugging Face Hub, the same mode publishes all files in a single commit. Only one process can save there. The
Hub keeps the files of every commit, even after you delete a checkpoint, so object stores suit frequent saves better.
Object stores cannot rename directories atomically, so Ryft writes a commit file last (`PublicationMode::CommitFile`).
Use `Context::with_publication_mode` to override the file system's default. Readers recognize both modes.

By default, the destination must be absent. When overwriting on a local disk or an object store, Ryft removes the
previous checkpoint before writing its replacement. A failed save can leave neither version available. Use a fresh path
if you need the old checkpoint until the new one succeeds. On the Hub, the default mode replaces the old checkpoint in
the same commit.

Local paths use `LocalFileSynchronization::Files` by default. This synchronizes completed files, but a crash can still
lose the rename that publishes a checkpoint. To synchronize directory entries too, pass
`durable_path("checkpoints/100")` to `context.save` and `context.load`. When [saving by step](#saving-by-step), give
`Checkpointer::new` the root `durable_path("checkpoints")` and pass `100` to `checkpointer.save`.

```rust
use std::path::PathBuf;
use std::sync::Arc;

use ryft::{FileSystemPath, LocalFileSynchronization, LocalFileSystem};

fn durable_path(path: impl Into<PathBuf>) -> FileSystemPath {
    let filesystem = LocalFileSystem.with_synchronization(LocalFileSynchronization::FilesAndDirectories);
    FileSystemPath::new(Arc::new(filesystem), path)
}
```

Directory synchronization requires Unix and support from the underlying file system. A failure may leave a visible
checkpoint. Import `CheckpointDirectory` and call `is_checkpoint_finalized()?` on the returned path before retrying. On
Apple platforms, Ryft uses `fsync`, which can leave data in the drive cache. For disposable snapshots,
`LocalFileSynchronization::None` skips synchronization while retaining buffered writes, locks and atomic publication. A
crash can then lose file contents too.

When you delete a checkpoint, Ryft removes its commit marker and `_CHECKPOINT_METADATA` before deleting the arrays. On
an object store, Ryft collects the remaining keys recursively so the provider can delete them in batches. Renaming a
directory copies several objects at once and deletes the originals only after every copy succeeds.

On an object store, `ObjectStoreFileSystem::with_concurrency` sets the maximum number of concurrent read requests per
batch and object copies per rename. The default is eight. Set it to one for sequential reads and copies. Each call has
its own limit, even when several calls share the same store.

For nearby ranges on a remote store, you can trade a few extra bytes for fewer requests. With
`ObjectStoreFileSystem::with_maximum_extra_read_bytes(4096)`, `FileSystemPath::read_ranges_into` can fetch up to 4 KiB
of gaps across all batches in one call. Safetensors uses this same allowance for a whole gather. Ryft counts the extra
bytes in the transfer report and charges the combined buffer to the read budget. If the buffer would exceed the budget,
Ryft reads the requested ranges directly. Leave the allowance at zero for sparse access.

When called from Tokio, the object store backend uses one helper thread per file system operation, even for a whole
batch of reads. `FileSystemPath::read_ranges_into` requires a `Send` iterator. `ArrayCheckpoint::read_ranges_into` also
accepts iterators that borrow data local to the calling thread.

## Writing Indexed Safetensors

Use `IndexedSafetensorsFormat` to split a structure across files or let several processes upload final objects in
parallel. The default `SafetensorsFormat` still writes a single `parameters.safetensors` file.

```rust
use std::sync::Arc;

use ryft::checkpoints::{Context, HostArrayHandler, IndexedSafetensorsFormat, ParameterizedHandler};

let format = IndexedSafetensorsFormat::new().with_shard_byte_size(1 << 30);
let context = Context::new(ParameterizedHandler::new(HostArrayHandler, Arc::new(format)));
```

The example targets 1 GiB per file. The default is 5,000,000,000 bytes. Only array bytes count toward the target. Each
writer packs its arrays in order and starts a new file when the next array would exceed the target. A single oversized
array can share its file with empty arrays. Writers pack empty arrays alongside payloads when possible. If all arrays
are empty, one writer creates a single file. The target controls file size independently of transfer and memory limits.

The files have the same layout as a model on the Hugging Face Hub. For a save with one file, the `state` directory
contains `model.safetensors` alongside Ryft's `_METADATA`. For a save with two files, it contains
`model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors` and `model.safetensors.index.json` instead.
The index maps each parameter name to its file in `weight_map` and records the combined payload size in
`metadata.total_size`. The names are the same Ryft parameter paths that `SafetensorsFormat` uses, so other libraries
need an [exported model](#exporting-models). Load with an `IndexedSafetensorsFormat` handler, or open the index directly
with `IndexedSafetensorsCheckpoint`. Readers can use a different size target.

For [distributed XLA saves](#saving-sharded-arrays), replace `HostArrayHandler` with the XLA handler. A writer streams a
complete array directly when its tiles already cover the array in row-major order. Several local row slices can qualify.
Column slices that require interleaving and arrays split across writers can need temporary tiles. Participants take
turns assembling these arrays in bounded reads. Each participant writes its own final files, and the primary writes the
index once every participant reports success. The usual checkpoint publication step still determines when readers can
load the checkpoint.

A single writer on an object store or the Hub can assemble these arrays directly from the devices. With memory limits,
it can still need temporary tiles. The Hub cannot read large uploads before the commit, so if a save needs such tiles,
save to local storage first and use `Context::export_checkpoint` to upload the weights.

## Choosing a Zarr Layout

Suppose you often read 128 rows at a time from a matrix of 1,024 columns. A chunk of 128 × 1,024 elements lets you read
an aligned batch in one request. If that creates too many files, pack four chunks per storage shard. This example also
enables compression with the `zstd` feature. Pass the resulting format to `ParameterizedHandler::new`.

```rust
use std::sync::Arc;

use ryft::checkpoints::{HostArrayHandler, ParameterizedHandler, ZarrFormat};

let format = ZarrFormat::new()
    .with_chunk_shape("$.weights", [128, 1024])
    .with_shard_shape("$.weights", [512, 1024])
    .with_zstd(3);
let handler = ParameterizedHandler::new(HostArrayHandler, Arc::new(format));
```

Use the final parameter name, including the leading `$`. For example, if you stage a layer under `$.model`, configure
its weights as `$.model.weights`. Ryft uses that layout both when staging the layer and when assembling the checkpoint.
You can still read the staged layer with its original structure.

To choose chunks by size, set `with_chunk_byte_size(Some(bytes))`. The default split keeps whole rows. To split columns
first, then rows if a single column is too large, add `with_preferred_split_axes("$.weights", [1, 0])`. An explicit
chunk shape takes precedence. Both explicit shapes and preferred axes must meet the byte target, including edge padding.

A storage shard groups chunks of **one array**. It is independent of the slices held by XLA devices. Each shard extent
must be a multiple of the chunk extent. Ryft writes a little-endian index and a CRC32C checksum at the end of each
`sharding_indexed` object. The reader fetches that index and the ranges it needs. With compression, it decodes each
intersecting chunk in full, even for one element. The writer pads edges with zeros. Missing data inside the array causes
a read error, even when the Zarr metadata specifies a fill value.

When saving an indexed shard, allow space for one padded storage object, its index, one inner chunk and any compressed
output. The input transfer and a multipart upload can overlap with these buffers. On load, the read budget covers index
validation and one compressed and decoded chunk alongside any conversion or upload buffer. Expanding an empty array uses
only the fill value and needs no decoder space. Logical byte offsets stay the same across layouts.

## Limiting and Measuring Transfers

Multiple workers can hold temporary buffers at the same time. To share one budget, configure a context once and clone
it, or pass clones of the same `MemoryLimits` to several contexts. For example, this context allows up to 128 MiB each
for reads and writes. Device transfers also count against a shared 64 MiB limit.

```rust
use ryft::MemoryLimits;
use ryft::checkpoints::Context;

let limits = MemoryLimits::new()
    .with_read_bytes(128 << 20)
    .with_write_bytes(128 << 20)
    .with_transfer_bytes(64 << 20);
let context = Context::default().with_memory_limits(limits).with_statistics_reporter(|report| {
    println!(
        "{:?} {:?} took {:?}, blocked the caller for {:?} and reserved up to {} bytes",
        report.operation(),
        report.outcome(),
        report.completion_time(),
        report.blocking_time(),
        report.peak_reserved_bytes(),
    );
});
```

The callback receives a report even for a skipped step or an error. It can run on a worker thread. The byte and request
counts describe logical file transfers and exclude storage retries. Compare `barrier_time()`, `publication_time()` and
`retention_time()` to see where a save spent time. These intervals can overlap. Each operation reports its own time
waiting for other processes, even when several operations share the same `MultiprocessingOptions`.

The limits cover temporary array payloads managed by Ryft, including conversion buffers and multipart uploads. They
exclude the original state, restored outputs, metadata, device memory and allocations inside third-party libraries. With
a finite write limit, writers take turns and Zarr writes chunks sequentially. A writer holding only its exclusive write
space can wait for a load to release read or transfer space. Other nested reservations must fit immediately to prevent
two workers from waiting on each other.

Device transfers use fixed limits by default. With a finite transfer limit, add `with_adaptive_transfers(true)` to
`MemoryLimits` to share space among competing workers. After a wait, Ryft uses the observed peak and number of active
and waiting workers to size later transfers. A lone worker can grow back toward the configured cap. A shard that fits in
one upload under the fixed limits still uses one upload, even if the adaptive target is smaller.

If you write a custom handler, manage its buffers and derive file paths from the directory Ryft gives you. These paths
share its `TransferContext`, so transfers on helper threads count toward the same report. Between chunks, call
`directory.context().validate_not_canceled()?`. Join any helpers before returning. Starting a separate save or load
inside the handler gives it its own report and cancellation decision, even on the same thread. Use
`CheckpointError::custom(error)` to preserve a typed failure. Recover it with `error.downcast_custom::<E>()`.

Run the [timing example][timing] from the workspace root to compare local safetensors and Zarr transfers.

```sh
cargo run --release -p ryft --no-default-features --features zarr --example checkpoints_timing -- 20
```

The example verifies each round trip and prints CSV rows for 10,000 small arrays and a single 64 MiB array. Compare
caller time, total time and throughput on the same machine and storage device. For a separate run with request counts,
byte totals and peak reservations, replace `20` with `1 --statistics`. To compare plain and indexed chunks with and
without compression on the same weights and two optimizer slots, run the layout comparison.

```sh
cargo run --release -p ryft --no-default-features --features zstd --example checkpoints_timing -- 20 --layouts
```

## Restoring Sharded Arrays

Pair `XlaArrayHandler::new(&session, mesh)` with either `SafetensorsFormat` or `ZarrFormat` in
`ParameterizedHandler::new`. Set the sharding on each requested `ArrayType` or select it by parameter path with
`XlaArrayHandler::with_shardings`. Background loads can call the same selector concurrently, so the closure must be
`Send + Sync + 'static`. Without a sharding, the handler replicates the array. The mesh and sharding can differ from
those used to save the checkpoint.

To reuse a saved partition, call `let saved = context.state_metadata(&path)?;` and construct the handler with
`XlaArrayHandler::new(&session, mesh).with_saved_shardings(saved.metadata())?`. Ryft stores logical mesh axes and
partitions alongside each parameter. Physical devices can change. The axis names, sizes, types and order must still
match. If placement is missing or the topology changes, choose a new sharding or load on the host. A name mapping
selects the saved placement by the original array name.

Each process requests the elements its devices need. Local replicas share reads. For example, splitting a matrix by
columns reads just the local columns of each row. Ryft gathers those ranges before converting the elements and waits for
each upload before starting the next. `XlaArrayHandler::with_chunk_byte_size` limits each transfer to 64 MiB by default,
independently of the Zarr chunk size.

Converting from `F64` to `F32` with a 24-byte transfer size allows three elements per upload. A 24-byte shared memory
limit allows only two because each element needs eight bytes of input and four bytes of output at the same time.

- **Safetensors** reads ranges in batches, combining adjacent ranges and skipping gaps by default. Local reads open the
  file once per batch. On an object store, each response streams directly into its part of the upload buffer, so
  requests can finish in any order. As soon as one finishes, the next can start, even for large ranges.
- **Zarr** combines rows of the same chunk. For example, the local columns of many rows can arrive in one request if the
  chunk boundaries follow the column sharding. The reader removes any intervening padding in place and skips gaps that
  would make a request read more padding than data. Compression requires reading whole intersecting chunks.

If either the stored or converted shard exceeds the upload size limit, loading requires dense row-major device storage
and a PJRT plugin that supports partial uploads.

### Sharing Reads Across Processes

When several hosts need the same slices of a model, they can share the reads. Run the following excerpts on every
participant after [Saving Sharded Arrays](#saving-sharded-arrays). The checkpoint at `path` contains just the model.
Import `ryft::Parameterized` to request the same array types and check the shape of the restored weight.

```rust
let restored = context.load_and_broadcast(&path, model.parameter_types()?)?;
assert_eq!(restored.weight.shape(), model.weight.shape());
```

With a `Checkpointer`, call `checkpointer.load_and_broadcast(None, model.parameter_types()?)?` for the latest step or
pass `Some(step)`. Each participant waits for pending changes and checks that all selected the same checkpoint. The
background variant, `checkpointer.load_and_broadcast_async`, keeps the checkpoint in use until the worker finishes.

To restore several entries together, pass the same requests you would give to `load_checkpointables`. First save the
[full training state](#deriving-a-mixed-checkpoint) to a fresh path on the shared file system. Each process restores the
model and optimizer on XLA devices and resumes its own loader.

```rust
use ryft::xla;

let path = directory.join("training");
context.save_checkpointables(&path, &training.checkpointables(&context), &SaveOptions::new())?;

// Restore device arrays and each process's cursor in one request.
let model_types = training.model.parameter_types()?;
let optimizer_types = training.optimizer.parameter_types()?;
let loader = Loader { cursor: Vec::new() };
let request = TrainingState::<xla::Array>::checkpoint_loads(&context, model_types, optimizer_types, loader);
let restored = context.load_checkpointables_and_broadcast(&path, request)?;
assert_eq!(restored.step, training.step);
assert_eq!(restored.loader.cursor, training.loader.cursor);
```

A tuple can restore just the model and counter from this second checkpoint. Request the model types again because the
previous request took ownership of them. Passing `()` to `JsonHandler` returns the counter as a `serde_json::Value`. The
derived request above decodes it directly as a `u64`.

```rust
use ryft::checkpoints::JsonHandler;

let model_types = training.model.parameter_types()?;
let requests = (("state", context.handler(), model_types), ("step", JsonHandler::default(), ()));
let (weights, step) = context.load_checkpointables_and_broadcast(&path, requests)?;
assert_eq!(step.as_u64(), Some(training.step));
assert_eq!(weights.weight.shape(), training.model.weight.shape());
```

With the `xla` feature, both `Context` and `Checkpointer` provide `load_checkpointables_and_broadcast` and
`load_checkpointables_and_broadcast_async`. For background loads, move owned handlers into the tuple. With a
`Checkpointer`, pass a step or `None` in place of the path. Use the same names, order and handlers on every process.
Ryft checks the entire list against one generation before loading any entry.

Reader assignments carry across all XLA entries. The primary reads each requested JSON file and sends its bytes in
chunks of at most 1 MiB. Every process decodes the file locally. Host arrays and stateful objects load independently
on each process. Use `StatefulHandler::per_process` with the current process settings for a partitioned cursor.
A failure stops the group at the next agreement. Changes already made to a mutable object cannot be undone.

Each process opens the metadata. Ryft assigns each destination slice to the participant holding a replica with the
fewest converted bytes assigned so far, breaking ties in mesh order. For example, two processes restoring a replicated
model take turns reading equal-sized parameters. The totals reset on each load. Different slices may still touch the
same compressed storage chunk.

Participants must agree on the checkpoint generation, parameter order, types, fills, mesh and shardings. They use the
smallest supported chunk size across the group. A process outside the selected subset makes no calls and receives no
buffers. Use a shared primary even if a different process will read the data.

On accelerators, only the source device receives a host upload for a slice shared across processes. XLA broadcasts
the typed shard to its replicas and the restored array uses the output buffers directly. Allow device space for both
the input and output of the current broadcast. Receivers allocate temporary input buffers on the device without
uploading data to them. Local-only replicas share a host chunk. Host memory uses the same transfer budget as an
ordinary load.

Distributed CPU clients lack a common compilation topology, so the barrier exchanges up to 1 MiB per round before
upload. For replicated chunks, allow space for ten copies for CPU exchange buffers and encoding. Ordinary `context.load`
avoids these transfers and coordination costs and works well when processes read disjoint slices.

For a background restore, use `context.load_and_broadcast_async` and wait for `response.result(None)?` on every
participant before starting another collective restore. Cancellation takes effect at the next agreement. A barrier
timeout cannot interrupt an active device collective. If a process crashes during one, restart the distributed job
with a fresh attempt identifier.

## Saving Sharded Arrays

Enable `xla` and `checkpoints` and use the [training state types](#deriving-a-mixed-checkpoint). Each participant
supplies a distributed XLA `runtime`, its `session`, a device `mesh` and a `TrainingState<ryft::xla::Array>` named
`training`. Pass the same fresh directory on shared storage to every process as `directory: &std::path::Path`.

Start the save on every participant. This writes just the model to the `state` entry of the checkpoint at
`directory.join("model")`. Cloning the model lets the worker share its device buffers. The barrier supplies the process
index and count and gives each process up to ten minutes to wait for the others at each synchronization point. The
default timeout is 24 hours per wait.

```rust
use std::sync::Arc;
use std::time::Duration;

use ryft::checkpoints::{
    Context, MultiprocessingOptions, ParameterizedHandler, SafetensorsFormat, SaveOptions, XlaArrayHandler,
    XlaProcessBarrier,
};

let model = &training.model;
let path = directory.join("model");
let barrier = Arc::new(XlaProcessBarrier::new(runtime.clone()));
let processes = MultiprocessingOptions::new(barrier.process_index(), barrier.process_count())?
    .with_barrier(barrier.clone())
    .with_attempt_id("run-1")
    .with_barrier_timeout(Some(Duration::from_secs(600)));
let handler = ParameterizedHandler::new(XlaArrayHandler::new(&session, mesh), Arc::new(SafetensorsFormat));
let context = Context::new(handler).with_multiprocessing_options(processes);
let mut response = context.save_async(&path, model.clone(), SaveOptions::new())?;

// Prepare the next batch here. Wait before the next step so the worker
// releases its share of the device buffers.
response.result(None)?;
```

Use the same binary on all processes so handler names agree. Participants must agree on the order of saves, the global
state structure, the storage format and its options. Complete any pending reductions and resolve any manual variation
within a slice before saving.

By default, all processes participate. To use a subset, call `with_participants([0, 2])` on the multiprocessing options
of processes 0 and 2 and start the save only on those processes. Include the primary and at least one replica of every
non-empty slice. To use a different primary, set it before selecting participants. A participant can have no local data.
Per-process state keeps the original indices. In a four-process job, process 2 still saves its loader cursor under
`process-2-of-4`. Cursors on excluded processes are absent. Use a fresh attempt identifier when changing participants.

During each exchange, `XlaProcessBarrier` stores one contribution per participant and a reader count in the coordination
service. The last reader removes all of these entries, including those for steps that the save policy skips. A process
that reaches the same key again waits for the previous exchange to finish before publishing its next contribution.

If a process crashes or an exchange fails, the service can still hold entries for that attempt. Once all its writers
have stopped, one process can call `barrier.cleanup_attempt("run-1")?` to remove them. Pass the identifier you supplied
to `with_attempt_id`, or `""` for the default. This removes entries for all groups using that identifier on the runtime.
It leaves checkpoint files untouched. Use a fresh identifier when restarting, even if cleanup succeeded.

A custom `ProcessBarrier::exchange` receives `&MultiprocessingOptions`. Return contributions in `participants()` order.
Use `participant_index()` to locate the caller in that list and `process_index()` to identify its devices and data.

For independent saves, call `with_primary_process(None)?` and give each process its own destination. Independent writers
do not use the barrier even if one was supplied. Each needs a local copy of every slice it saves.

Ryft assigns each replicated slice to the eligible process with the fewest bytes assigned so far. To divide large
replicas among processes, set `XlaArrayHandler::with_replica_split_threshold(Some(64 << 20))`. This example splits
slices of at least 64 MiB along the first dimension with more than one element. Each process downloads only its share.
Partial readback requires dense row-major storage and a compatible PJRT plugin. Leave the threshold at `None` to keep
each slice intact. When processes choose devices independently and each has a local value, only the primary supplies
that value.

On a shared mount accessed through `LocalFileSystem`, each process can write its ranges directly into the safetensors
file or plain Zarr chunks. The primary writes the metadata and publishes the checkpoint once all writers finish. This
requires space for just one copy of the payload. Splitting a matrix by columns can require a separate write per row.

Object stores require one writer per object. With `ZarrFormat::new()`, each process streams its shards directly to the
final chunk keys when they form a regular grid along any combination of dimensions. Each distinct non-empty shard gets
one chunk. For example, splitting a 3 × 5 matrix across a 2 × 2 mesh produces four 2 × 3 chunks. The bottom and right
edges include padding, which the reader skips. The array can be restored with a different sharding.

Other layouts keep one chunk per non-empty array. For example, a split into three, two and two rows would require one
object per row to align every boundary. An explicit [Zarr layout](#choosing-a-zarr-layout) takes precedence.

Each compressed chunk or indexed storage shard needs one writer, even on a shared mount. When a tile covers whole
objects in write order, its owner can write them directly. Otherwise the processes stage just that array and divide its
objects among them. With single-file safetensors on object stores, the processes stage all arrays and the primary
streams the output file. [Indexed safetensors](#writing-indexed-safetensors) let several writers upload final files
directly. Allow space for one extra copy of staged arrays until the primary removes the tiles.

On a single process, Ryft copies one whole array at a time when every array fits the transfer size, downloads have no
shared limit and pinned staging is off. Otherwise, the same tile streaming rules apply as for a distributed save. A
shard larger than the transfer limit requires dense row-major device storage and a PJRT plugin that supports partial
readback. A format without a direct writer can require one temporary copy on disk.

A streaming object writer buffers up to 64 MiB for an upload part. With a finite write limit, Ryft allows up to half of
that budget for the part. For encoded Zarr objects, Ryft accounts for encoding buffers first, then divides the rest
between the input and upload, favoring a 5 MiB part when it fits. Leave enough space for your provider's minimum part
size and at least one input element after encoding.

## Preemption and Restart

Have your scheduler notify a `PreemptionSignal` when the job is about to stop. Only set the flag in a signal handler.
Let the training loop save a consistent state between updates. For example, combine the usual interval with
`PreemptionCheckpointingPolicy` and keep a clone of the signal for the scheduler.

```rust
use ryft::checkpoints::{
    AnySavePolicy, CheckpointerOptions, FixedIntervalPolicy, PreemptionCheckpointingPolicy, PreemptionSignal,
};

let signal = PreemptionSignal::new();
let policy = AnySavePolicy::default().with(FixedIntervalPolicy::new(100)?).with(PreemptionCheckpointingPolicy);
let options = CheckpointerOptions::new().with_save_decision_policy(policy).with_preemption_signal(signal.clone());
```

Pass these options to `Checkpointer::new`. When the scheduler calls `signal.notify()`, the next new step can be saved
even if it falls between multiples of 100. Every process must offer each proposed step by calling
`checkpointer.save_async(step, state.clone(), SaveOptions::new())?`. `should_save` sees only local information. Using it
to skip the call on one process can leave other processes waiting.

The primary considers notices from every participant and evaluates the policy once using its own clock. A notice that
arrives after a process submits its proposal may take effect on the next step. Keep the writers together until they
agree to stop. Call `checkpointer.wait()?` on every process before exiting. Allow time for any pending worker and the
final save. Set a barrier timeout that fits your scheduler's grace period. It applies to each wait separately and cannot
interrupt an ongoing storage request.

If a participant disappears, stop all writers. Give all processes the same fresh
`MultiprocessingOptions::with_attempt_id` value before restarting, especially if the coordination service still holds
messages from the old job. Reopen the checkpointer to discover finalized steps. A save can report an error after
publication, so check the recovered history before deciding which step to repeat. Use
`with_cleanup_temporary_directories(true)` only when the old writers have stopped.

To inspect a run without creating or cleaning any directories, call `options.step_name_format().find_latest(&root)?`
with a `FileSystemPath`. Ryft checks step numbers from highest to lowest and stops at the first finalized checkpoint.
Use `find_step(&root, step)` for a known step or `history(&root)` for all finalized steps. Opening a `Checkpointer`
loads the full history so its policies can consider earlier steps.

## Recovering Between Durable Saves

Suppose a job stops after update 59. It saves to durable storage every 20 updates, so restarting from step 40 means
repeating 19 updates. A local snapshot every five updates can cut that to four. With two verified copies of step 55 on
different nodes, either node can fail and the other still has the model, optimizer and data loader cursors.

The [recovery example][recovery] simulates both failures in temporary directories. It compares every replayed batch,
loss, weight and momentum value with uninterrupted training. Run it from the Ryft repository. The second command adds
two 1024 × 2048 `F32` arrays (16 MiB total) to each checkpoint and checks every restored element after each failure.

```sh
cargo run --release -p ryft --no-default-features --features checkpoints --example checkpoints_recovery
cargo run --release -p ryft --no-default-features --features checkpoints --example checkpoints_recovery -- --large
```

Append `-- --async-replication` to the first command to overlap local replication with training or `-- --async-save` to
move the entire save to a worker. With the second command, add either flag after `--large`. Each run compares 59 updates
with synchronous durable saves alone and with both tiers. The timer includes the final wait. Restart time covers
reopening the checkpointer through the first update. The larger example reuses the arrays across updates so the training
computation stays the same.

Use `MultiTierCheckpointer` when the reduction in lost work justifies the cost of copying and verifying every file. Set
a target for lost updates and restart time, then measure both on your storage. On a tiny model the file operations can
take far longer than the updates themselves. Ordinary `Checkpointer` saves incur none of this replication work.

### Choosing the Two Schedules

In this example, each node can hold up to 64 GiB for the run. Ryft creates an `experiment-7` directory under each of
`/mnt/node-a`, `/mnt/node-b` and `/mnt/durable`. For a new job, choose a fresh name if `experiment-7` already exists
under any of the three roots. Retention can delete older checkpoints from a previous job with the same run name.

```rust
use ryft::checkpoints::{
    CheckpointerOptions, Context, FixedIntervalPolicy, LatestN, MultiTierCheckpointer, SnapshotOptions,
};

let nodes = [("a", "/mnt/node-a"), ("b", "/mnt/node-b")];
let snapshots = SnapshotOptions::new("experiment-7", nodes, 64 << 30).with_interval(5).with_max_to_keep(2);
let durable = CheckpointerOptions::new()
    .with_save_decision_policy(FixedIntervalPolicy::new(20)?)
    .with_preservation_policy(LatestN::new(3));
let mut writer = MultiTierCheckpointer::new("/mnt/durable", Context::default(), durable, snapshots)?;
```

`Context::default()` configures a single writer. For a distributed save, pass the context with a shared barrier from
[Saving Sharded Arrays](#saving-sharded-arrays) in its place on each process. Otherwise each writer acts as the primary.
Call `writer.close()?` on every participant at shutdown to wait for pending work and report any final errors.

Give all participants access to the same durable root and the same ordered list of at least two stores. Each
store must support conditional writes for snapshot announcements. The durable root needs only the usual checkpoint
publication operations. Keep the run directories separate and reserve them for one writer group. Choose independent
failure domains. Two directories on one disk cannot protect against losing that disk. Use three stores to tolerate
losing two nodes.

Offer every step to `writer.save(step, &state, &options)?` or use `save_checkpointables` for
[named values](#saving-and-loading-named-values). All processes write their assigned tiles and loader state to the first
store. The primary computes SHA-256 digests while copying files to the first peer and checks logical array ranges on the
source. It reads each peer's files back independently and compares their paths, sizes and digests with the source
inventory. Only then does it publish the same `_SNAPSHOT` manifest on every store.

Ryft reserves the name `_SNAPSHOT` and limits the manifest to 100,000,000 bytes. Each handler must write at least one
file per entry, keep all files within that entry and leave them unchanged after publication.

The result of a save tells you which copies are ready.

| `SaveOutcome` | What the caller knows |
|---|---|
| `Skipped` | Neither tier saved the step. |
| `Saving` | A worker took ownership of the state. Neither tier has confirmed publication. |
| `Replicating` | All writers finished the first store. A worker is copying and verifying the snapshot. |
| `Local` | All local copies are ready. The durable policy declined the step. |
| `Promoting` | The local copies are ready. Call `writer.wait()?` to confirm the durable commit. |
| `Durable` | A direct durable save committed without a local snapshot, including a forced save between snapshots. |

Allow room for retained snapshots and their replacement. The first store needs space for one new checkpoint before Ryft
knows its size. If local space runs out, replication times out or a peer's files differ from the expected inventory
before publication, a step accepted by the durable policy can still be saved directly. Handlers must support saving the
same value again. Use `SnapshotOptions::with_timeout` to change the one-minute replication deadline. Ryft checks between
transfers. Set separate storage and barrier timeouts for blocked calls.

Copies share the [read and write budgets](#limiting-and-measuring-transfers). Allow additional memory for file digests
and array inventories. For Zarr, Ryft checks the logical arrays on the source for missing chunks. Once the files match,
peers and durable promotions can reuse that check. On restart each participant verifies a full copy, including logical
coverage, because the inventory now comes from storage.

Ryft runs one worker at a time. The next accepted save waits for it before it can replace local copies. All processes
must use the same form of save for each step. To overlap saves with training across processes, use a barrier that
supports concurrent exchanges on different keys. Between local snapshots, the primary can decline an offer while its
durable worker runs. A new local snapshot always waits for the previous worker.

### Replicating Across Node-Local Disks

If each node has private NVMe storage, run an S3-compatible service on each node backed by that node's disk. Each
service needs its own bucket on independent storage. Two addresses for the same bucket would lose both copies if that
bucket failed. Keep the durable root on separate storage that survives loss of either node.

Give every process access to both services over the job's private network. Use TLS, restrict access to the job and
supply credentials through the environment. Allow listing, reading ranges, writing, deleting and completing or aborting
multipart uploads under the run prefix. Require consistent reads and listings after writes and conditional creation
that rejects an existing key. Keep the services running across worker restarts and disable expiry of active snapshots.

Enable `checkpoints` and `object-store` on `ryft` and `aws` on `object_store` 0.14. Create a bucket named `snapshots` on
each server. In [the schedule example](#choosing-the-two-schedules), replace the `let nodes` line with
`let nodes = snapshot_nodes()?;` and add these functions. Use the same server order, bucket and prefix on every process.
Set the storage identifier to the endpoint and bucket so independent clients of one bucket agree on its identity.

```rust
use std::sync::Arc;

use object_store::aws::{AmazonS3Builder, AmazonS3ConfigKey};

use ryft::{FileSystemPath, ObjectStoreFileSystem};

fn node(endpoint: &str) -> Result<FileSystemPath, Box<dyn std::error::Error>> {
    let store = AmazonS3Builder::from_env()
        .with_config(AmazonS3ConfigKey::S3Endpoint, endpoint)
        .with_bucket_name("snapshots")
        .build()?;
    let filesystem = ObjectStoreFileSystem::new(Arc::new(store))?.with_storage_id(format!("{endpoint}/snapshots"));
    Ok(FileSystemPath::new(Arc::new(filesystem), "training"))
}

fn snapshot_nodes() -> Result<[(&'static str, FileSystemPath); 2], Box<dyn std::error::Error>> {
    Ok([("a", node("https://node-a:9000")?), ("b", node("https://node-b:9000")?)])
}
```

All writers send their assigned data to the first server. The primary reads that copy, streams it to the second
server and reads the second copy back for verification. Place the primary near the first server and budget for the
return traffic. During [recovery](#restarting-from-a-surviving-copy), each participant reads a complete copy for
verification before loading its state. Replace a failed server with an empty store and keep the surviving prefix
unchanged. Ryft opens the stores you supply. Your launcher starts the services and manages their lifetime.

### Overlapping Local Replication With Training

By default `save` waits for all local copies. To resume training after writing the first store, add
`.with_async_replication(true)` to the `SnapshotOptions` above. The worker reads files, so the next update can reuse or
donate device buffers. Steps that both tiers skip can proceed while local replication runs.

With this option, the durable policy decides before staging. In the example, steps 5, 10 and 15 can replicate in the
background. At step 20 the caller waits for local verification so Ryft can still use the borrowed state if it needs to
save directly to durable storage. After local success the worker promotes step 20 as usual.

After `Replicating`, call `writer.wait_for_replication()?` to collect `Some(SaveOutcome::Local)` or
`Some(SaveOutcome::Skipped)`. It returns `None` when no local result remains. Use `writer.is_replication_in_progress()`
to poll first. If you only need errors, `writer.check_for_errors()?` collects finished work without blocking on a
running worker. If an error is still pending on any writer, the next accepted save or recovery reports it on every
participant. Call `writer.wait()?` before shutdown to collect any remaining errors. Dropping the writer waits but
discards the result.

Cancellation on any writer before its local publication vote prevents announcement. Canceling promotion before the
durable commit vote leaves the verified local copies available. Call `writer.cancel(step)` and then `writer.wait()?` to
learn the result. If a job fails after update 59 while step 55 is still unannounced, step 50 may be the newest surviving
snapshot. That means repeating nine updates. The example waits for step 55 before simulating failure, so it repeats only
four after losing one node.

### Saving Owned State in the Background

Use `save_async` when training can give the worker its own copy of the state. At step 20 the worker writes the first
store, verifies the replicas and promotes the snapshot. If a disk fills up or replication times out, the worker can
still save the original values directly to durable storage. This works with the default `SnapshotOptions`.

```rust
use ryft::checkpoints::{SaveOptions, SaveOutcome};

let outcome = writer.save_async(20, state.clone(), SaveOptions::new())?;
assert_eq!(outcome, SaveOutcome::Saving);

// Training can continue here while the worker saves step 20.
writer.wait()?;
```

For named entries, pass `OwnedCheckpointables` to `writer.save_checkpointables_async`. Copy the data loader cursor for
this step so the worker sees the same batch position even if training advances. The worker releases the values after
staging a local-only snapshot or after verifying local copies when both tiers accept. Until then, cloned XLA arrays can
prevent buffer donation and increase peak device memory. Use a borrowed save if the next update needs those buffers
immediately.

For a step accepted by the durable policy, `writer.wait()?` confirms the durable commit. For a local-only step, call
`writer.wait_for_replication()?` first to distinguish `Local` from `Skipped`. It returns `None` for a step accepted by
both tiers. Canceling after the local vote can still stop the durable write.

### Restarting From a Surviving Copy

Stop all old writers. Reopen the run with a fresh [attempt identifier](#preemption-and-restart) and replace failed
stores with empty ones. Keep the surviving stores. The durable root must be reachable so Ryft can discover its latest
steps even when local copies survive.

Call `writer.recover()?` on every participant. For a fresh run it returns `None`. Otherwise the participants try the
newest announced snapshots and committed durable steps first. Every participant must verify a complete copy of the same
generation. A missing or corrupt file causes Ryft to try another copy, then an older generation. Recovery fails if none
of the available candidates can be used.

You can adopt an existing run by choosing its parent as the durable root and its directory name as the run name. For
example, `/mnt/durable/experiment-7/40` can hold a finalized checkpoint saved by `Checkpointer` or `Context`. Ryft
builds an inventory on each process when recovering an ordinary checkpoint. All processes must agree on the contents.
Ryft has no original checksums to compare against, so it cannot detect every change to the contents. Durable steps saved
by `MultiTierCheckpointer` require their `_SNAPSHOT` manifest.

Pass `step.path()` from the returned `StepMetadata` to `writer.context().load` or `load_checkpointables` before resuming
saves. Arrays can [change meshes](#restoring-sharded-arrays). Per-process state requires the original global process
count, participating indices and assignment of data to indices. A replacement worker can take the failed worker's index.
Ryft recognizes the `process-I-of-N` directory layout used by `StatefulHandler::PerProcess`. Custom handlers using this
layout must provide one such directory per participant and no other subdirectories at the entry root. Handlers that
store per-process values in another layout must validate the mapping themselves.

Before the first local save after opening a run, the primary removes abandoned local generations without `_SNAPSHOT` and
their temporary directories. A failed acknowledgment can leave a complete snapshot visible on another node. Ryft keeps
announced generations until normal retention can remove them.

## Importing Released Weights

Released weights often use different names from the fields of a Ryft model. A manifest can verify the files and an
importer can map stored arrays to model parameters. The crate also provides codecs for packed `NVFP4`, `MXFP8`, and
`MXFP4` weights. If you want to inspect the arrays before choosing a model, you can keep the original names as map keys.

If the release splits weights across files, pass the path of `model.safetensors.index.json` to
`IndexedSafetensorsCheckpoint::open`. It checks each shard's header against the index without reading array elements.
Use the same `ArrayCheckpoint` functions as for a single file. For example, `checkpoint.read_leading("weights", 0..2)`
loads just the first two rows of `weights` from its shard.

Use `Manifest::from_checkpoint` to capture the array table of a known release and `to_json` to save it. Each
`ArrayDescriptor` uses the same `DataType` variant names as `_METADATA`. For example, the manifest records `"F8E4M3FN"`
for a safetensors array tagged `"F8_E4M3"`. To check another copy, load the manifest with `Manifest::from_json` and call
`validate_checkpoint`. This checks the array names, data types, shapes and byte ranges without reading the elements.

For a standalone JSON file, `Manifest::from_json` and `to_json` check for duplicate file paths, duplicate array names
and invalid byte ranges. If supplied, SHA-256 digests must use 64 lowercase hexadecimal digits. `to_json` puts each file
or array on its own line so you can review changes to individual records. You can also embed a `Manifest` in another
Serde value. Direct Serde calls skip these checks and use the enclosing format.

The [Hugging Face example][hugging-face] imports the arrays of a GPT-2 safetensors file, saves three steps, keeps the
latest two, and reloads the last one. The run directory must be empty or absent so that the retention policy cannot
delete checkpoints from a previous run. Run these commands from a Ryft checkout.

```sh
hf download openai-community/gpt2 model.safetensors --local-dir gpt2
cargo run --release -p ryft --no-default-features --features checkpoints --example checkpoints_hugging_face -- \
  gpt2/model.safetensors runs/gpt2
```

The example preserves each stored array name as a `BTreeMap<String, Array>` key, including any dots. Each
`ArraySpecification` identifies a source array and its expected type. `import_arrays` checks one array at a time before
calling the placement function. The example keeps the arrays on the host. To load the weights into a struct, derive
`Parameterized` on the struct and implement `Importer` to map the stored names to its fields.

The example uses the [same retention policy](#saving-by-step) as the three-step run above. It records a different loss
at each step while keeping the weights fixed. It releases the imported arrays before calling
`checkpointer.load_parameters(None, "state")?` so it never holds both copies in memory. To restore the original map,
pass `checkpointer.load` a map with the same keys and an `ArrayType` for each value.

## Exporting Models

To share a model with another library, export its parameters as Safetensors files with the names the library expects.
This example uses the `checkpoints` feature of `ryft` and the `tempfile` crate.

```rust
use ryft::checkpoints::{ArrayCheckpoint, Context, ExportOptions, SafetensorsCheckpoint};
use ryft::{Array, Parameter, Parameterized};

#[derive(Clone, Parameterized)]
struct Layer<P: Parameter> {
    kernel: P,
    bias: P,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("model");
    let layers = vec![Layer { kernel: Array::matrix(1, 2, vec![0.5f32, 2.0])?, bias: Array::vector(vec![1.0f32])? }];
    let options = ExportOptions::new()
        .with_names(|path| {
            let name = ExportOptions::default_name(path);
            Some(format!("model.layers.{}", name.replace("kernel", "weight")))
        })
        .with_file("config.json", r#"{"model_type": "linear"}"#);
    Context::default().export(&path, &layers, &options)?;

    let exported = SafetensorsCheckpoint::open(path.join("model.safetensors"))?;
    assert_eq!(exported.read("model.layers.0.weight")?, layers[0].kernel);

    Ok(())
}
```

`ExportOptions::with_names` maps the first kernel to `model.layers.0.weight`. Return `None` to leave out a parameter,
such as the state of an optimizer. The export writes `model.safetensors` when one file suffices. Add
`.with_file_byte_size(8)` to the options above and the 8-byte kernel and 4-byte bias occupy separate files. An index
then maps each name to its file. Use `with_file` to supply `config.json`, the files of the tokenizer or a model card.
Each path must be relative to the export directory and avoid the names of the weights and their index.

To export an existing checkpoint, call `Context::export_checkpoint` with its path. It copies the arrays in chunks and
does not load the whole model.

With the `hugging-face` feature, the path can be `FileSystemPath::new(Arc::new(repository), "")` for the
`HuggingFaceFileSystem` of a model repository. The export then creates one commit with all files. It replaces the
weights of an earlier export and keeps the other files. Ryft uploads the arrays directly, without a copy on the local
disk. The repository must exist, and the file system needs an access token with write permission.

[guide]: https://platanios.ai/ryft/
[guide-checkpointing]: https://platanios.ai/ryft/training/checkpointing.html
[hugging-face]: https://docs.rs/crate/ryft/latest/source/examples/checkpoints/hugging_face.rs
[ryft-core]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md
[ryft-pjrt]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-pjrt/README.md
[ryft-xla]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md
[recovery]: https://docs.rs/crate/ryft/latest/source/examples/checkpoints/recovery.rs
[timing]: https://docs.rs/crate/ryft/latest/source/examples/checkpoints/timing.rs

#### License

<sup>
Licensed under either
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-APACHE">Apache License, Version 2.0</a> or
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
</sub>
