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
together](#saving-and-loading-named-values). You can also [limit host memory](#limiting-and-measuring-transfers), [save
across several processes](#saving-sharded-arrays), [restore on a different mesh](#restoring-sharded-arrays) and [resume
after an interruption](#preemption-and-restart). You can [resize arrays](#changing-shapes-and-placement) on load or
[edit individual entries](#saving-in-stages-and-editing-a-checkpoint).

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
Ranks must always match. Changing a dimension requires an explicit [fill value](#changing-shapes-and-placement).

If you do not have the model definition, `context.load_parameters(&path, "state")?` returns a `BTreeMap` from each
original `ParameterPath` to its array. This also works with older checkpoints. New saves record container paths,
including empty containers, in `ParameterizedMetadata::container_paths()`. The paths can tell you where a container
belongs but cannot distinguish an empty vector from an empty map. To reconstruct a Rust type, supply a parameterized
structure or implement an `Importer`. Ryft never instantiates a type by name from a checkpoint.

## Changing Shapes and Placement

Suppose `state` holds a pair of an embedding table and its optimizer state. A new vocabulary adds 128 tokens to a table
of 32,000 rows and 768 columns. To load only the table, select `$.0` and allow the optimizer arrays to remain unread.
The following excerpt uses the `xla` feature, an existing session, a new device mesh and a `Sharding` for the larger
table on that mesh.

```rust
use std::sync::Arc;

use ryft::checkpoints::{Context, ParameterizedHandler, ParameterizedOptions, SafetensorsFormat, XlaArrayHandler};
use ryft::{Array, ArrayType, DataType};

let options = ParameterizedOptions::new()
    .with_prefix("$.0")
    .with_partial_load(true)
    .with_shape_adjustment(Array::scalar(0.0f32)?);
let arrays = XlaArrayHandler::new(&session, mesh);
let handler = ParameterizedHandler::new(arrays, Arc::new(SafetensorsFormat)).with_options(options);
let target = ArrayType::new_static(DataType::F32, [32_128, 768]).with_sharding(sharding)?;
let embeddings = Context::new(handler).load(&path, target)?;
```

Rows 0 through 31,999 keep their values. The last 128 rows start at zero. Shrinking the table keeps its first rows.
On each axis Ryft keeps indices from zero up to the smaller extent, so one axis can grow while another shrinks. Name
mapping happens first. Changing shape is opt-in. Ryft requires a scalar in the destination data type for every array
whose shape changes. If the saved table holds `BF16` values, also enable `with_data_type_conversion(true)`. The fill
remains `F32`.

For changes that require computation, use an `Importer`. For example, an importer can split a combined projection,
read weights from two sources or initialize a layer that has no saved parameters.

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

To stop a pending operation, call `response.cancel()` or `checkpointer.cancel(step)` for a managed save.
`Cancellation::Requested` means that the worker received your request. `Cancellation::TooLate` means that the worker
finished, passed its last cancellation point or has no pending save for that step. A handler already running can delay
cancellation. Still call `response.result(None)` or `checkpointer.wait()`. Successful cancellation returns
`CheckpointError::Cancelled`. A failed cleanup can leave unpublished files behind.

A worker can outlive its caller, so values sent to or from the worker must be `Send` and `'static`. Both host and XLA
handlers support background saves and loads. `XlaArrayHandler` keeps a clone of the session handle. The worker uses the
same XLA client and compilation cache.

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
pass its structure to `context.load` or `context.load_async` to restore `state`.

If you know the structure, load both entries together. Add `serde_json` to the project with `cargo add serde_json`. In
the [first example](#example), replace the code between the `layer` declaration and `Ok(())` with the following lines.
The background save takes ownership of each handler and value.

```rust
use ryft::checkpoints::{JsonHandler, OwnedCheckpointables};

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

A grouped load accepts a tuple of zero to twelve requests. Each result occupies the same position as its request.
Calling `context.load_checkpointables(&path, ())?` checks that the checkpoint is finalized and its metadata is
readable. It leaves the contents of the individual entries unchecked.

For borrowed values, use `load_checkpointables`. Ryft checks all the names before running the first handler, but it
cannot undo changes a loader made in place if a later handler fails. Restore mutable cursors last. The same functions
on `Checkpointer` take a step number for saves and `Some(step)` or `None` for loads.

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
- `context.inspect_checkpointables(&path, (("model", handler), ("optimizer", handler)))?` reads both descriptions
  from the same published checkpoint. Here `handler` is a shared reference to a `ParameterizedHandler`. The result
  contains a pair in request order. Only the checkpoint record and each entry's metadata need to be read.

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

## Saving in Stages and Editing a Checkpoint

If only one layer fits in memory at a time, save each layer separately. The session borrows the handlers until
publication, but each value can go out of scope as soon as its save returns. The following program uses the
[example project](#example) with `serde_json`. It saves two layers under `state` and a separate batch number.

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
    save.save("batch", &json, &serde_json::json!(42))?;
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
`save.load_parameters("state", &prefix, handler, input)` to read one completed subtree with its original structure.
Each prefix must be disjoint. Ryft reserves each entry's directory before writing so two names cannot overwrite
one another on file systems that treat them as equivalent.

Ryft records completed contributions in a manifest. Before publication, the primary checks the file names and sizes
of each whole entry. This catches missing or truncated files. A change that preserves the file size can go undetected.
For parameter subtrees, the primary checks the saved arrays and streams the parts into one safetensors file or writes
the final Zarr chunks. Allow space for the parts and the assembled entry. The primary runs each saved entry's
finalization hook after publication.

Choose a fresh attempt identifier for each session. All participating writers must use the same identifier and
perform the same changes in order. After a failed contribution, call `abort`. Dropping the session leaves its staging
directory for recovery. Once that attempt's writers have stopped, `context.cleanup_session(&path, "initial")?` removes
only their staging files. This also works if setup stopped before Ryft finished writing the attempt marker.

After a failed `finalize`, check whether the destination was published before retrying. An interrupted local
replacement can leave `_CHECKPOINT_METADATA.ryft-pending`. After all editors stop, verify that this is the abandoned
file before removing it. Ryft leaves an existing file at that path untouched.

To edit in place, pass `&path` as both arguments to `begin_edit`. For a separate copy, choose a destination outside
the source. Call `edit.save("batch", &json, &value)?` to replace the batch number. A set of parameter subtrees
replaces an entire named entry. To remove the last entry, use `context.delete` or `checkpointer.delete`.

Both forms copy every untouched entry byte for byte, including all of its chunks. Keep the source available until
the edit completes. On object stores, publication also copies staged files into the final generation. If an object
is also a directory prefix, as with `state/a` and `state/a/b`, Ryft rejects the copy to avoid losing an object.
When using multiple prefixes in the same store, share the underlying `Arc` so Ryft can recognize nested destinations.
Separate clients for the same bucket appear as distinct stores.

Sessions need conditional writes. In-place edits switch `_CHECKPOINT_METADATA` under an exclusive local lock or
with a conditional object-store update. If another editor publishes first, the stale edit fails. One grouped read
uses one generation throughout. Separate calls can see different generations. Use Ryft's loading functions or
`PersistedCheckpointMetadata::entry_directory` to locate the active files. After an edit, the original `state`
directory under the checkpoint root can still hold the previous values.

Old generations and failed edits can occupy as much space as a full checkpoint each. Stop editors and
wait for independent readers before calling `context.cleanup_generations(&path)?`. For a managed step, call
`checkpointer.wait()?` before editing and `checkpointer.reload()?` afterwards to refresh the history. Use
`checkpointer.cleanup_generations(step)?` to wait for its own readers before cleanup. Coordinate readers
in other jobs or checkpointers separately.

## Choosing Storage and Placement

`Context::new(handler)` uses `handler` for `save`, `load` and their asynchronous counterparts. Use
`context.with_handler(other)` to change the handler while keeping the same process and publication settings. The path
selects the file system for every checkpoint.

If you implement `FileSystem`, use `storage_location` to pair a normalized path with a shared handle to its storage.
A wrapper can delegate this to the underlying file system. Implement `list` to return sorted `DirectoryEntry` values.
`CheckpointPath::list()` uses `ListingMode::Discovery` to find checkpoint names among unrelated files. Staging and
copying use `ListingMode::Strict`, which must fail if any child would be lost. Include file sizes when available
so Ryft can validate a directory without querying each file separately.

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

## Limiting and Measuring Transfers

Multiple workers can hold temporary buffers at the same time. To share one budget, configure a context once and clone
it, or pass clones of the same `MemoryLimits` to several contexts. For example, this context allows up to 128 MiB each
for reads and writes. Device transfers also count against a shared 64 MiB limit.

```rust
use ryft::checkpoints::{Context, MemoryLimits};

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

The limits cover temporary array payloads managed by Ryft, including conversion buffers and multipart uploads. They
exclude the original state, restored outputs, metadata, device memory and allocations inside third-party libraries.
Custom handlers manage their own buffers. Ryft splits a transfer when possible and returns an error if even one required
unit cannot fit. With a finite write limit, writers take turns holding temporary buffers and Zarr writes chunks
sequentially.

The callback receives one report for the operation, including a skipped step or an error. It can run on a worker thread.
The byte and request counts describe logical file transfers and exclude storage retries. Compare `barrier_time()`,
`publication_time()` and `retention_time()` to see where a save spent time. These intervals can overlap. Each operation
reports its own time waiting for other processes, even when several operations share the same `MultiprocessingOptions`.

If you write a custom handler, derive file paths from the directory Ryft gives you. These paths share its
`CheckpointOperationContext`, so file transfers on helper threads count toward the same report. Between chunks, call
`directory.context().check_cancellation()?`. Join any helpers before returning. Starting a separate save or load inside
the handler gives it its own report and cancellation decision, even on the same thread.

Run the [timing example][timing] from the workspace root to compare local safetensors and Zarr transfers.

```sh
cargo run --release -p ryft --no-default-features --features zarr --example checkpoints_timing -- 20
```

The example verifies each round trip and prints CSV rows for 10,000 small arrays and a single 64 MiB array. Compare
caller time, total time and throughput on the same machine and storage device. For a separate run with request counts,
byte totals and peak reservations, replace `20` with `1 --statistics`.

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

Each process reads only the byte ranges needed by its devices. Local replicas share reads. For example, splitting a
matrix by columns reads just the local columns of each row. Ryft gathers those ranges before converting the elements and
waits for each upload before starting the next. `XlaArrayHandler::with_chunk_byte_size` limits each transfer to 64 MiB
by default, independently of the Zarr chunk size.

Converting from `F64` to `F32` with a 24-byte transfer size allows three elements per upload. A 24-byte shared memory
limit allows only two because each element needs eight bytes of input and four bytes of output at the same time.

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

On a single process, Ryft copies one whole array at a time when every array fits the transfer size and downloads have no
shared limit. Otherwise, the same tile streaming rules apply as for a distributed save. A shard larger than the transfer
limit requires dense row-major device storage and a PJRT plugin that supports partial readback. A format without a
direct writer can require one temporary copy on disk.

A streaming object writer buffers up to 64 MiB for an upload part. With a finite write limit, Ryft allows up to half of
that budget for the part so there is room for input buffers. Choose a limit large enough for your provider's minimum
part size.

## Preemption and Restart

Have your scheduler notify a `PreemptionSignal` when the job is about to stop. Only set the flag in a signal handler.
Let the training loop save a consistent state between updates. For example, combine the usual interval with
`PreemptionCheckpointingPolicy` and keep a clone of the signal for the scheduler.

```rust
use ryft::checkpoints::{
    AnySavePolicy, CheckpointerOptions, FixedIntervalPolicy, PreemptionCheckpointingPolicy, PreemptionSignal,
};

let signal = PreemptionSignal::new();
let options = CheckpointerOptions::new()
    .with_save_decision_policy(AnySavePolicy::new(vec![
        Box::new(FixedIntervalPolicy::new(100)?),
        Box::new(PreemptionCheckpointingPolicy),
    ]))
    .with_preemption_signal(signal.clone());
```

Pass these options to `Checkpointer::new`. When the scheduler calls `signal.notify()`, the next new step can be saved
even if it falls between multiples of 100. Every process must call `checkpointer.save_async(step, state.clone(),
SaveOptions::new())?` for each proposed step. `should_save` sees only local information. Using it to skip the call on
one process can leave other processes waiting.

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
with a `CheckpointPath`. Ryft checks step numbers from highest to lowest and stops at the first finalized checkpoint.
Use `find_step(&root, step)` for a known step or `history(&root)` for all finalized steps. Opening a `Checkpointer`
loads the full history so its policies can consider earlier steps.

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

use ryft::Array;
use ryft::checkpoints::{
    ArrayCheckpoint, ArraySpecification, CheckpointError, Checkpointer, CheckpointerOptions, Context, LatestN,
    SafetensorsCheckpoint, SaveOptions, import_arrays,
};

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

    // Saving and retention are separate decisions. The default policy saves every step. Once step 3 is committed,
    // `LatestN` keeps steps 2 and 3 and removes step 1, regardless of the recorded loss.
    let options = CheckpointerOptions::new().with_preservation_policy(LatestN::new(2)).with_background_deletion(true);
    let context = Context::default().with_statistics_reporter(|report| {
        println!(
            "{:?} took {:?}, including {:?} for retention",
            report.operation(),
            report.completion_time(),
            report.retention_time(),
        );
    });

    let mut checkpointer = Checkpointer::new(run_directory, context, options)?;

    for step in 1..=3 {
        // A training step would update `state` here.
        let metrics = BTreeMap::from([("loss".to_string(), 1.0 / step as f64)]);
        if checkpointer.save(step, &state, &SaveOptions::new().with_metrics(metrics))? {
            println!("saved the checkpoint of step {step}");
        }
    }

    // Release the imported weights before loading them again so we do not hold two copies in memory.
    drop(state);

    // The last save published step 3. Collect any error from removing step 1 before starting the read.
    checkpointer.wait()?;

    for checkpoint in checkpointer.checkpoints() {
        println!("step {} at `{}` with metrics {:?}", checkpoint.step(), checkpoint.path(), checkpoint.metrics());
    }

    // The saved metadata supplies the original paths, data types and shapes. A reader can restore the arrays
    // without the source file or a Rust model definition.
    let loaded = checkpointer.load_parameters(None, "state")?;
    println!("loaded {} arrays from the latest checkpoint", loaded.len());

    Ok(())
}
```

After step 3, the run directory contains checkpoints for steps 2 and 3. Each has a `<step>/_CHECKPOINT_METADATA` file
and a `<step>/state/` directory. Passing `None` to `checkpointer.load_parameters` selects step 3. Pass `Some(2)` to
restore step 2. The result maps each `ParameterPath` to an array. A path includes the original map key, so a dot in
a tensor name stays part of the key.

To restore the original `BTreeMap<String, Array>`, pass a map with the same keys and an `ArrayType` for each value
to `checkpointer.load`. Use `checkpointer.load_async` with that structure to read in the background while you inspect
the cached metrics.

To inspect step 2 without loading its arrays, call `checkpointer.state_metadata(2)?`. The result is a
`StepMetadata<ParameterizedMetadata>`. It adds `step()` to the accessors you get from `context.state_metadata(&path)?`.
If a function takes `&ryft::checkpoints::CheckpointMetadata<ParameterizedMetadata>`, you can pass a reference to either
result.

Use `checkpointer.checkpointables_metadata(2)?` to list the saved names and their handlers. To inspect one entry with
your own handler, call `checkpointer.checkpointable_metadata(2, "state", &handler)?`. All three queries wait for a
pending change. For metrics alone, you can read the cached history with `checkpointer.checkpoints()` while a save is in
progress.

For metadata shared across steps, pass a JSON value to `CheckpointerOptions::with_custom_metadata`. The checkpointer
writes it only if the run has no root metadata yet. Call `checkpointer.root_metadata()?` to read the saved
`RootMetadata` without waiting for a pending save or deletion. It returns `None` if the file is absent.

Use `CustomSteps` to protect particular steps, `LatestDuration` for a trailing time window or `EveryNStepsClosest` to
keep the closest checkpoints to periodic targets. `AnyPreservationPolicy::for_continuous_checkpointing` keeps exact
interval matches and the two newest steps. To rank checkpoints by several metrics, supply a scoring function to
`BestN::from_metric`. The newest step always survives retention.

Call `checkpointer.delete_async(step)?` to remove a checkpoint in the background. To let synchronous saves return before
pruning finishes, enable `CheckpointerOptions::with_background_deletion(true)`. The cached history can still include the
old steps until `checkpointer.wait()?` collects the result. Call `checkpointer.close()?` before exiting to report any
outstanding save or deletion error.

`checkpointer.load_async` waits for a pending save or deletion before selecting a step. Call `response.result` to
collect the restored state or a read error. The checkpointer waits for readers before removing a step. If another
checkpointer or job reads the same directory, coordinate its readers separately.

The loss changes in this example, but the weights stay fixed. In a training loop, update the weights before each save.

To load the weights into a struct, derive `Parameterized` on the struct and implement `Importer` to map the released
array names to its fields. The importer chooses the checkpoint source and the type of value it decodes. For GPT-2, you
can reuse `import_arrays` to check each array's data type and shape before passing it to your placement function.

[hugging-face]: https://docs.rs/crate/ryft/latest/source/examples/checkpoints/hugging_face.rs
[ryft-core]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md
[ryft-xla]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md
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
