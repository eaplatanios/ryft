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

`ryft-checkpoints` saves and restores model parameters and other training state. You can save a model on a cluster,
inspect a single parameter on your laptop and resume training on a different device mesh. You can also checkpoint a data
loader on its own. The library draws on [Orbax](https://orbax.readthedocs.io/en/latest/) and uses the `Parameterized`
trait from [`ryft-core`][ryft-core] for structures of arrays.

For [one checkpoint](#example), call `save` and `load` on a [`Context`](#choosing-storage-and-placement). To [save by
step](#importing-weights-and-saving-by-step), pass the context to a `Checkpointer`. You choose what the step number
counts, such as training updates or batches processed. Set a `SaveDecisionPolicy` to choose when to save and a
`PreservationPolicy` to choose which checkpoints to keep.

Both APIs can [save and load in the background](#saving-and-loading-in-the-background) or [store several named values
together](#saving-and-loading-named-values). You can also [save across several processes](#saving-sharded-arrays) and
[restore the arrays on a different mesh](#restoring-sharded-arrays).

## Example

Suppose a layer has two weights and one bias. After saving both, can we read back just the weights?

Ryft includes checkpointing by default. This example uses only host arrays, so you can skip XLA. Run
`cargo add ryft --no-default-features --features checkpoints` and `cargo add tempfile` in a Rust project. Put the
following code in `src/main.rs` and run `cargo run`. The temporary directory lets you run it again without overwriting
any data.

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
Shapes must always match.

## Saving and Loading in the Background

Use `context.load_async` when you have other work to do while Ryft reads a checkpoint. It takes the same path and input
as `context.load`. To keep training while Ryft writes a checkpoint, use `context.save_async`. The worker takes ownership
of the state and the save options. Keep the checkpoint intact until the operation finishes.

Both methods return an `AsyncResponse` once the worker starts. Call `response.result(None)?` to wait for the restored
state or for the save to finish. If `response.result(Some(timeout))` times out, the worker keeps running and you can
try again. Dropping the response waits for the worker and discards the result, including any error.

If the worker returns an error, `response.result` passes it through unchanged. If the worker panics, `response.result`
returns `CheckpointError::WorkerPanicked` without resuming the panic on the calling thread.

When you save by step, `checkpointer.save_async` returns `Ok(true)` if the save starts and `Ok(false)` if the
checkpointer skips it. The checkpointer keeps the worker so it can update the checkpoint history. Call
`checkpointer.check_for_errors()?` to collect a finished save without waiting for one in progress.

A worker can outlive its caller, so values sent to or from the worker must be `Send` and `'static`. Both host and XLA
arrays meet these requirements. With the `xla` feature, `XlaArrayHandler::new(&session, mesh)` clones the session
handle. The worker uses the same XLA client and compilation cache.

If you pass `state.clone()` to `save_async`, the XLA arrays share their device buffers with the worker. A training step
can request buffer donation so XLA can reuse input buffers for its outputs. Ryft skips donation for arrays whose buffers
are still shared. The next step may then need space for both the saved state and its replacement, increasing peak device
memory usage.

If memory is tight, use `save` or wait for the worker before starting the next step. For `context.save_async`, call
`response.result(None)?`. For `checkpointer.save_async`, call `checkpointer.wait()?`. A background load can allocate
device buffers before you collect the result, so release any unneeded arrays before calling `load_async`.

## Saving and Loading Named Values

For a model and its optimizer, `save` and `load` are usually enough. The two can share one parameterized structure,
which Ryft saves as `state`. To attach a small JSON value such as the current epoch, use
`SaveOptions::with_custom_metadata`.

Use `save_checkpointables` to save a data loader's position alongside the model. Implement `StatefulCheckpointable`
on the loader. In `save`, write the cursor to a file in the directory Ryft provides. In `load`, read the cursor back
into the existing loader so it can resume with its worker threads running and its network connections open.

When you add the loader to `Checkpointables`, choose a `StatefulHandler` based on how the processes read the dataset.

- If every process has the same cursor, use `StatefulHandler::Replicated`. The primary writes one copy that all
  processes read.
- If each process reads a different shard, use `StatefulHandler::per_process(context.multiprocessing_options())`.
  This constructs `StatefulHandler::PerProcess` with the context's process index and count. For an entry named
  `loader`, two processes write to `loader/process-0-of-2/` and `loader/process-1-of-2/`. On an object store, each
  process must write at least one file so its directory exists when loading. Restore with the same shard assignment.
  Ryft rejects an invalid index or a different process count before updating the loader.

To resume, pass the entry name, the same handler and `&mut loader` to `load_checkpointable`.

You can also store a model configuration as a separate file. Give `state` and `config` separate entries in
`Checkpointables`. With `Context::default()`, pass `context.handler()` for the arrays and a `JsonHandler` for the
configuration. The call to `context.save_checkpointables` borrows both values and waits for Ryft to publish them
together.

On startup, use `load_checkpointable` with the JSON handler to read just `config`. Once you know which model to build,
pass its structure to `context.load` or `context.load_async` to restore `state`. Each named value can have its own input
and result types.

You can inspect a finalized checkpoint without loading its values. Each query returns the checkpoint path, timestamps,
metrics and custom metadata. Call `into_metadata()` on the result to keep just the details you asked for.

- `checkpointables_metadata(&path)?` lists every entry in `_CHECKPOINT_METADATA`. Here the map pairs `state`
  with `ParameterizedHandler` and `config` with `JsonHandler`. This query also works if you save only `config`.
- `context.state_metadata(&path)?` asks the default handler to describe `state`. Here `ParameterizedHandler` reads
  `state/_METADATA` for the storage format and each parameter's path, shape and data type.
- `checkpointable_metadata(&path, "model", context.handler())?` uses the same handler if you saved the weights under
  the name `model`. You can also supply a different handler that implements `CheckpointableInspector`.
- `parameterized_metadata(&path, "model")?` reads the same parameter descriptions without a handler.
  You can use it even if the device runtime or storage format used to save the model is unavailable.

`context.state_metadata` is available when the default handler implements `CheckpointableInspector`. With `JsonHandler`,
the file contains the entire value, so use `context.load(&path, ())` to read it.

On any query result, call `metric("loss")` to look up the recorded loss. You get `None` if the checkpoint has no such
metric. The `with_*` methods on `CheckpointMetadata` update only the result in memory. For example, `with_metrics(None)`
removes the metrics from the result and leaves the saved checkpoint unchanged.

Use `initialization_time()` to get the start of the save as a `SystemTime`. The `commit_time()` method returns
`Some(time)` if Ryft recorded a commit timestamp. It returns `None` for checkpoints published with a commit file.
If you need a single time for either publication mode, `time()` returns the commit time when available and the start
time otherwise.

If you only need a shared batch number, use `JsonHandler` as the default handler for `state`. Add `serde_json` to the
[example project](#example) and use the following program to save the next batch number. Pass `()` on load because the
JSON file describes the whole value.

```rust
use ryft::checkpoints::{Context, JsonHandler, SaveOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("checkpoint");
    let context = Context::new(JsonHandler::default());
    let position = serde_json::json!({"next_batch": 42});
    context.save(&path, &position, &SaveOptions::new())?;
    assert_eq!(context.load(&path, ())?, position);
    Ok(())
}
```

Pass this context to `Checkpointer::new` to save the position by step. Call `checkpointer.load(None, ())` to read it
from the latest step. To name the entry `loader` instead of `state`, use `Context::without_handler()` and supply the
JSON handler for `loader` in `save_checkpointables`.
Use `checkpointer.load_checkpointable(None, "loader", &json, ())` to read it back.

## Choosing Storage and Placement

`Context::new(handler)` uses `handler` for `save`, `load` and their asynchronous counterparts. Use
`context.with_handler(other)` to change the handler while keeping the same process and publication settings. The path
selects the file system for every checkpoint.

For a model, `ParameterizedHandler::new(parameter_handler, format)` pairs a `ParameterHandler` that moves parameters to
and from host arrays with an `ArrayFormat` that stores those arrays. Pass the resulting handler to `Context::new`.

By default, the destination must be absent. Overwriting removes the old checkpoint before the replacement is ready.
Use a fresh path for each step if you need to keep the previous checkpoint until the new one succeeds.

With a local path, `Context::default()` uses `HostArrayHandler`, `SafetensorsFormat` and the local file system.
The `ryft-checkpoints` crate enables only `safetensors` by default and depends on just one Ryft crate, `ryft-core`.

- `safetensors` writes one file per structure. Without this feature, choose a format explicitly with
  `ParameterizedHandler::new`. You can still use `JsonHandler`, `StatefulHandler` and `Context::without_handler()`
  with all optional features disabled.
- `xla` adds a dependency on [`ryft-xla`][ryft-xla]. `XlaArrayHandler` restores arrays onto a device mesh. A process
  barrier coordinates saves through the distributed XLA runtime. Each platform feature of `ryft-xla` (i.e., `cuda-12`,
  `cuda-13`, `rocm-10`, `tpu`, `neuron`, `metal`, and `mps`) is available under the same name and enables `xla`.
- `object-store` adds a dependency on [`object_store`](https://docs.rs/object_store) and a file system for S3, GCS,
  Azure Blob Storage, and other object stores. Streaming writers upload files larger than 64 MiB one part at a time.
  To use a cloud backend, enable the `aws`, `gcp`, or `azure` feature of `object_store` in your project.
- `zarr` stores each structure in an uncompressed [Zarr](https://zarr.dev/) version 3 group with one array per
  parameter. Distributed saves can split arrays into chunks along any combination of dimensions.

The `ryft` crate enables `checkpoints` and `xla` by default. Together they expose `ryft::checkpoints` with safetensors
support, the XLA array handler and the process barrier. Enable `object-store` or `zarr` for the corresponding storage
options.

On local disks, Ryft publishes a checkpoint by renaming a temporary directory in one step
(i.e., `PublicationMode::AtomicRename`). Object stores cannot rename directories atomically, so Ryft writes a commit
file last (i.e., `PublicationMode::CommitFile`). Use `Context::with_publication_mode` to override the file system's
default. Readers recognize both modes. Overwriting removes the previous checkpoint before writing its replacement,
so a failed save can leave neither version available.

When you delete a checkpoint, Ryft removes its commit marker and `_CHECKPOINT_METADATA` before deleting the arrays. On
an object store, Ryft collects the remaining keys recursively so the provider can delete them in batches. Renaming a
directory copies several objects at once and deletes the originals only after every copy succeeds.

On an object store, `ObjectStoreFileSystem::with_concurrency` sets the maximum number of concurrent read requests per
batch and object copies per rename. The default is eight. Set it to one for sequential reads and copies. Each call has
its own limit, even when several calls share the same store.

When called from Tokio, the object store backend uses one helper thread per file system operation, even for a whole
batch of reads. `CheckpointPath::read_ranges_into` requires a `Send` iterator. `ArrayCheckpoint::read_ranges_into`
also accepts iterators that borrow data local to the calling thread.

## Restoring Sharded Arrays

Pair `XlaArrayHandler::new(&session, mesh)` with either `SafetensorsFormat` or `ZarrFormat` in
`ParameterizedHandler::new`. Set the sharding on each requested `ArrayType` or select it by parameter path with
`XlaArrayHandler::with_shardings`. Background loads can call the same selector concurrently, so the closure must be
`Send + Sync + 'static`. Without a sharding, the handler replicates the array. The mesh and sharding can differ from
those used to save the checkpoint.

Each process reads only the byte ranges needed by its devices. Local replicas share reads. For example, splitting a
matrix by columns reads just the local columns of each row. The handler stages the data in host memory and waits for
each upload before reading the next chunk. `XlaArrayHandler::with_chunk_byte_size` limits each read and upload to 64 MiB
by default, independently of the Zarr chunk size. Gathering columns and converting data types can use several buffers of
that size. The whole parameter need not fit in host memory.

When the stored and requested data types match, Ryft passes the ranges for each upload to the format together. Data type
conversion reads one contiguous range at a time to limit host memory usage.

- **Safetensors** reads ranges in batches, combining adjacent ranges and skipping unrequested columns. Local reads open
  the file once per batch. On an object store, each response streams directly into its part of the upload buffer, so
  requests can finish in any order. As soon as one finishes, the next can start, even for large ranges.
- **Zarr** combines rows of the same chunk. For example, the local columns of many rows can arrive in one request if the
  chunk boundaries follow the column sharding. The reader removes any intervening padding in place and skips gaps that
  would make a request read more padding than data.

If either the stored or converted shard exceeds the upload size limit, loading requires dense row-major device storage
and a PJRT plugin that supports partial uploads.

## Saving Sharded Arrays

To save one checkpoint across processes, use the same path on shared storage and start the save on every process. This
excerpt assumes you have a distributed XLA runtime, a session, a mesh and a training state of XLA arrays. The barrier
supplies the process index and count and gives each process up to ten minutes to wait for the others at each
synchronization point.

```rust
let barrier = Arc::new(XlaProcessBarrier::new(runtime.clone()));
let processes = MultiprocessingOptions::new(barrier.process_index(), barrier.process_count())?
    .with_barrier(barrier)
    .with_barrier_timeout(Some(Duration::from_secs(600)));
let handler = ParameterizedHandler::new(XlaArrayHandler::new(&session, mesh), Arc::new(SafetensorsFormat));
let context = Context::new(handler).with_multiprocessing_options(processes);
let mut response = context.save_async(&path, state.clone(), SaveOptions::new())?;

// Prepare the next batch here. Wait before the next step so the worker releases its share of the device buffers.
response.result(None)?;
```

All processes must agree on the order of saves, the structure of the global state, the storage format and its options.
Complete any pending reductions and resolve any manual variation within a slice before saving. Each distinct tile has
one writer, even when several devices hold replicas. You can restore the checkpoint with a different mesh or on the
host.

On a shared mount accessed through `LocalFileSystem`, each process writes its ranges directly into the safetensors file
or Zarr chunks. The primary writes the metadata and publishes the checkpoint once all writers finish. This requires
space for just one copy of the payload. Splitting a matrix by columns can require a separate write per row.

Object stores require one writer per object. With `ZarrFormat::new()`, each process streams its shards directly to the
final chunk keys when they form a regular grid along any combination of dimensions. Each distinct nonempty shard gets
one chunk. For example, splitting a 3 × 5 matrix across a 2 × 2 mesh produces four 2 × 3 chunks. The bottom and right
edges include padding, which the reader skips. The array can be restored with a different sharding.

Other layouts keep one chunk per nonempty array. For example, a split into three, two and two rows would require one
object per row to align every boundary. An explicit `ZarrFormat::with_chunk_byte_size(Some(bytes))` takes precedence
and splits only the leading dimension. Shards can still stream directly if each spans whole chunks.

If any chunk crosses a shard boundary, the processes stage just that array and divide its chunks among them. For
safetensors, the processes stage all arrays and the primary streams the single output file. Allow space for one extra
copy of the staged arrays until the primary removes the temporary tiles before publication.

`XlaArrayHandler::with_chunk_byte_size` bounds device readbacks and reads of staged data independently of the Zarr chunk
size. A larger shard needs dense row-major device storage and a PJRT plugin that supports partial readback. Streaming to
an object store can also buffer one 64 MiB upload part per writer. A single-process save still copies one whole array at
a time.

## Importing Weights and Saving by Step

Released weights often use different names from the fields of a Ryft model. A manifest can verify the files and an
importer can map stored arrays to model parameters. The crate also provides codecs for packed `NVFP4` and `MXFP8`
weights. If you want to inspect the arrays before choosing a model, you can keep the original names as map keys.

If the release splits weights across files, pass the path of `model.safetensors.index.json` to
`IndexedSafetensorsCheckpoint::open`. It checks each shard's header against the index without reading array elements.
Use the same `ArrayCheckpoint` functions as for a single file. For example, `checkpoint.read_leading("weights", 0..2)`
loads just the first two rows of `weights` from its shard.

Use `Manifest::from_checkpoint` to capture the array table of a known release and `to_json` to save it. Each
`ArrayDescriptor` uses the same `DataType` variant names as `_METADATA`. For example, the manifest records `"F8E4M3FN"`
for a safetensors array tagged `"F8_E4M3"`. To check another copy, load the manifest with `Manifest::from_json` and call
`validate_checkpoint`. This checks the array names, data types, shapes and byte ranges without reading the elements.

For a standalone JSON file, `Manifest::from_json` and `to_json` check for duplicate file paths, duplicate array names
and invalid byte ranges. `to_json` puts each file or array on its own line so you can review changes to individual
records. You can also embed a `Manifest` in a larger document with Serde. Direct Serde calls skip these checks and use
the enclosing document's formatting.

The [Hugging Face example][hugging-face] imports the arrays of a GPT-2 safetensors file, saves three steps, keeps the
latest two, and reloads the last one. The run directory must be empty or absent so that the retention policy cannot
delete checkpoints from a previous run. Run these commands from a Ryft checkout.

```sh
hf download openai-community/gpt2 model.safetensors --local-dir gpt2
cargo run --release -p ryft --no-default-features --features checkpoints --example checkpoints_hugging_face -- \
  gpt2/model.safetensors runs/gpt2
```

For a standalone project, download the same file with the first command and use the `ryft` dependency from the
[local example](#example). This program needs neither `tempfile` nor XLA.

```rust
use std::collections::BTreeMap;
use std::error::Error;
use std::fs;

use ryft::checkpoints::{
    ArrayCheckpoint, ArraySpecification, CheckpointError, Checkpointer, CheckpointerOptions, Context, LatestN,
    SafetensorsCheckpoint, SaveOptions, import_arrays,
};
use ryft::{Array, ArrayType};

fn main() -> Result<(), Box<dyn Error>> {
    let (model_path, run_directory) = ("gpt2/model.safetensors", "runs/gpt2");

    // The retention policy would also delete checkpoints from a previous run in this directory.
    if fs::exists(run_directory)? && fs::read_dir(run_directory)?.next().transpose()?.is_some() {
        return Err(format!("run directory `{run_directory}` must be empty").into());
    }

    // Opening the file reads only its header, which names every array and gives its data type and shape.
    let checkpoint = SafetensorsCheckpoint::open(model_path)?;
    for array in checkpoint.arrays() {
        println!("{:<48} {:<5} {:?}", array.name(), array.data_type().to_string(), array.shape());
    }

    // Each specification names a stored array and gives its expected type. `import_arrays` reads and checks one array
    // at a time. The last function keeps it on the host here, but could upload it to an accelerator instead.
    let specifications = checkpoint
        .arrays()
        .iter()
        .map(|array| (array.name().to_string(), ArraySpecification::new(array.name(), array.array_type())))
        .collect::<BTreeMap<_, _>>();
    let state: BTreeMap<String, Array> = import_arrays(
        specifications,
        |specification| checkpoint.read(specification.name()),
        |_path, array| Ok::<_, CheckpointError>(array),
    )?;

    // Saving step 3 will retire step 1 once the new checkpoint is complete.
    let options = CheckpointerOptions::new().with_preservation_policy(LatestN::new(2));
    let mut checkpointer = Checkpointer::new(run_directory, Context::default(), options)?;

    for step in 1..=3 {
        // A training step would update `state` here.
        let metrics = BTreeMap::from([("loss".to_string(), 1.0 / step as f64)]);
        if checkpointer.save(step, &state, &SaveOptions::new().with_metrics(metrics))? {
            println!("saved the checkpoint of step {step}");
        }
    }

    // Release the imported weights before loading them again so we do not hold two copies in memory.
    drop(state);

    // Build the same map with an `ArrayType` in place of each `Array`. Passing `None` selects the latest step.
    let structure = checkpoint
        .arrays()
        .iter()
        .map(|array| (array.name().to_string(), array.array_type()))
        .collect::<BTreeMap<String, ArrayType>>();
    let mut response = checkpointer.load_async(None, structure)?;

    // The checkpointer caches the metrics, so we can inspect them while the worker reads the arrays.
    for checkpoint in checkpointer.checkpoints() {
        println!("step {} at `{}` with metrics {:?}", checkpoint.step(), checkpoint.path(), checkpoint.metrics());
    }

    let loaded = response.result(None)?;
    println!("loaded {} arrays from the latest checkpoint", loaded.len());

    Ok(())
}
```

After step 3, the run directory contains checkpoints for steps 2 and 3. Each has a `<step>/_CHECKPOINT_METADATA` file
and a `<step>/state/` directory. Passing `None` to `checkpointer.load_async` selects step 3. Pass `Some(2)` to restore
step 2, or use `checkpointer.load` if you need the arrays immediately.

To inspect step 2 without loading its arrays, call `checkpointer.state_metadata(2)?`. The result is a
`StepMetadata<ParameterizedMetadata>`. It adds `step()` to the accessors you get from `context.state_metadata(&path)?`.
If a function takes `&ryft::checkpoints::CheckpointMetadata<ParameterizedMetadata>`, you can pass a reference to either
result.

Use `checkpointer.checkpointables_metadata(2)?` to list the saved names and their handlers. To inspect one entry with
your own handler, call `checkpointer.checkpointable_metadata(2, "state", &handler)?`. All three queries wait for a
pending save. For metrics alone, you can read the cached history with `checkpointer.checkpoints()` while a save is in
progress.

For metadata shared across steps, pass a JSON value to `CheckpointerOptions::with_custom_metadata`. The checkpointer
writes it only if the run has no root metadata yet. Call `checkpointer.root_metadata()?` to read the saved
`RootMetadata` without waiting for a pending save. It returns `None` if the file is absent.

If a save is in progress, `checkpointer.load_async` waits for it before selecting a step. The call reports a failed save
or a missing step before it starts a worker. Call `response.result` to collect the restored state or a read error. The
checkpointer waits for readers before saving or deleting a step, so its retention policy cannot remove a checkpoint
while you are loading it.

The loss changes in this example, but the weights stay fixed. In a training loop, update the weights before each save.

To load the weights into a struct, derive `Parameterized` on the struct and implement `Importer` to map the released
array names to its fields. The importer chooses the checkpoint source and the type of value it decodes. For GPT-2, you
can reuse `import_arrays` to check each array's data type and shape before passing it to your placement function.

[hugging-face]: https://docs.rs/crate/ryft/latest/source/examples/checkpoints/hugging_face.rs
[ryft-core]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md
[ryft-xla]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md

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
