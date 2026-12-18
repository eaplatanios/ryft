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
[edit individual entries](#saving-in-stages-and-editing-a-checkpoint). For large checkpoints, you can also
[choose a Zarr layout](#choosing-a-zarr-layout) to match the slices you read. If durable saves are too far apart,
[replicate local snapshots](#recovering-between-durable-saves) to limit how much work you repeat.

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

To release selected device buffers before submitting a save, stage a clone with the same `XlaArrayHandler` you used to
construct the context. This example prioritizes parameters that the next update will donate. The application supplies
`will_donate`.

```rust
let snapshot = arrays.stage_for_save(state.clone(), context.memory_limits(), |path, _| {
    if will_donate(path) { 1 } else { 0 }
})?;
let mut response = context.save_async(&path, snapshot, SaveOptions::new())?;
```

Staging blocks the caller while it copies the selected parameters to host memory. Higher scores go first and zero skips
the parameter. Each parameter's local shards must fit the handler's transfer size. Together, the staged copies must fit
the configured write and transfer limits. They belong to the returned snapshot and stay live through the save.
Parameters that do not fit or have no supported host placement keep sharing their device buffers. Staging happens before
distributed assignment, so it can copy replicas that the save would otherwise skip.

`XlaArrayHandler::with_pinned_staging(true)` requests pinned host memory. During a streamed save, Ryft reuses one
download buffer per tile and falls back to ordinary host memory if the device cannot register it for direct access.
Even after cancellation, Ryft waits for an outstanding copy before releasing the buffer and its reservation.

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

Ryft recognizes two views of the same object store when they share an `Arc`. If you open separate clients for the
same bucket, give both views the same identifier with `ObjectStoreFileSystem::with_storage_id("s3://my-bucket")`.
Choose a unique name for the storage root, excluding any key prefix. Include the endpoint if bucket names can repeat.
Ryft compares identifiers literally. Without a shared handle or matching identifiers, it cannot detect a destination
nested inside the source across clients.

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
- `zarr` stores each structure in a [Zarr](https://zarr.dev/) version 3 group with one array per parameter.
  You can choose a chunk shape for each array and group several chunks into one indexed storage shard.
- `zstd` enables `zarr` and adds Zstandard compression. The writer leaves chunks uncompressed unless you call
  `ZarrFormat::with_zstd`. Reading compressed chunks also requires this feature.

The `ryft` crate enables `checkpoints` and `xla` by default. Together they expose `ryft::checkpoints` with safetensors
support, the XLA array handler and the process barrier. The `object-store`, `zarr` and `zstd` features have the same
names in both crates.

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

For nearby ranges on a remote store, you can trade a few extra bytes for fewer requests. With
`ObjectStoreFileSystem::with_maximum_extra_read_bytes(4096)`, `CheckpointPath::read_ranges_into` can fetch up to
4 KiB of gaps across all batches in one call. Safetensors uses this same allowance for a whole gather. Ryft counts
the extra bytes in the transfer report and charges the combined buffer to the read budget. If the buffer would
exceed the budget, Ryft reads the requested ranges directly. Leave the allowance at zero for sparse access.

When called from Tokio, the object store backend uses one helper thread per file system operation, even for a whole
batch of reads. `CheckpointPath::read_ranges_into` requires a `Send` iterator. `ArrayCheckpoint::read_ranges_into`
also accepts iterators that borrow data local to the calling thread.

## Choosing a Zarr Layout

Suppose you often read 128 rows at a time from a matrix of 1,024 columns. A chunk of 128 × 1,024 elements lets you
read an aligned batch in one request. If that creates too many files, pack four chunks per storage shard. This example
also enables compression with the `zstd` feature. Pass the resulting format to `ParameterizedHandler::new`.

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
intersecting chunk in full, even for one element. The writer pads edges with zeros. Missing data inside the array
causes a read error, even when the Zarr metadata specifies a fill value.

When saving an indexed shard, allow space for one padded storage object, its index, one inner chunk and any compressed
output. The input transfer and a multipart upload can overlap with these buffers. On load, the read budget covers index
validation and one compressed and decoded chunk alongside any conversion or upload buffer. Expanding an empty array
uses only the fill value and needs no decoder space. Logical byte offsets stay the same across layouts.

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

The callback receives one report for the operation, including a skipped step or an error. It can run on a worker thread.
The byte and request counts describe logical file transfers and exclude storage retries. Compare `barrier_time()`,
`publication_time()` and `retention_time()` to see where a save spent time. These intervals can overlap. Each operation
reports its own time waiting for other processes, even when several operations share the same `MultiprocessingOptions`.

The limits cover temporary array payloads managed by Ryft, including conversion buffers and multipart uploads. They
exclude the original state, restored outputs, metadata, device memory and allocations inside third-party libraries.
With a finite write limit, writers take turns and Zarr writes chunks sequentially. A writer holding only its exclusive
write space can wait for a load to release read or transfer space. Other nested reservations must fit immediately
to prevent two workers from waiting on each other.

Device transfers use fixed limits by default. With a finite transfer limit, add `with_adaptive_transfers(true)` to
`MemoryLimits` to share space among competing workers. After a wait, Ryft uses the observed peak and number of active
and waiting workers to size later transfers. A lone worker can grow back toward the configured cap. A shard that fits
in one upload under the fixed limits still uses one upload, even if the adaptive target is smaller.

If you write a custom handler, manage its buffers and derive file paths from the directory Ryft gives you. These paths
share its `CheckpointOperationContext`, so transfers on helper threads count toward the same report. Between chunks,
call `directory.context().check_cancellation()?`. Join any helpers before returning. Starting a separate save or load
inside the handler gives it its own report and cancellation decision, even on the same thread.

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
columns reads just the local columns of each row. Ryft gathers those ranges before converting the elements and
waits for each upload before starting the next. `XlaArrayHandler::with_chunk_byte_size` limits each transfer to 64 MiB
by default, independently of the Zarr chunk size.

Converting from `F64` to `F32` with a 24-byte transfer size allows three elements per upload. A 24-byte shared memory
limit allows only two because each element needs eight bytes of input and four bytes of output at the same time.

- **Safetensors** reads ranges in batches, combining adjacent ranges and skipping gaps by default. Local reads open
  the file once per batch. On an object store, each response streams directly into its part of the upload buffer, so
  requests can finish in any order. As soon as one finishes, the next can start, even for large ranges.
- **Zarr** combines rows of the same chunk. For example, the local columns of many rows can arrive in one request if the
  chunk boundaries follow the column sharding. The reader removes any intervening padding in place and skips gaps that
  would make a request read more padding than data. Compression requires reading whole intersecting chunks.

If either the stored or converted shard exceeds the upload size limit, loading requires dense row-major device storage
and a PJRT plugin that supports partial uploads.

## Saving Sharded Arrays

To save across processes, use the same path on shared storage and start the save on every participating process. This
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

All participants must agree on the order of saves, the global state structure, the storage format and its options.
Complete any pending reductions and resolve any manual variation within a slice before saving.

By default, all processes participate. To use a subset, call `with_participants([0, 2])` on the multiprocessing options
of processes 0 and 2 and start the save only on those processes. Include the primary and at least one replica of every
nonempty slice. To use a different primary, set it before selecting participants. A participant can have no local data.
Per-process state keeps the original indices. In a four-process job, process 2 still saves its loader cursor under
`process-2-of-4`. Cursors on excluded processes are absent. Use a fresh attempt identifier when changing participants.

A custom `ProcessBarrier::exchange` receives `&MultiprocessingOptions`. Return contributions in `participants()` order.
Use `participant_index()` to locate the caller in that list and `process_index()` to identify its devices and data.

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
final chunk keys when they form a regular grid along any combination of dimensions. Each distinct nonempty shard gets
one chunk. For example, splitting a 3 × 5 matrix across a 2 × 2 mesh produces four 2 × 3 chunks. The bottom and right
edges include padding, which the reader skips. The array can be restored with a different sharding.

Other layouts keep one chunk per nonempty array. For example, a split into three, two and two rows would require one
object per row to align every boundary. An explicit [Zarr layout](#choosing-a-zarr-layout) takes precedence.

Each compressed chunk or indexed storage shard needs one writer, even on a shared mount. When a tile covers whole
objects in write order, its owner can write them directly. Otherwise the processes stage just that array and divide
its objects among them. For safetensors on object stores, the processes stage all arrays and the primary streams the
single output file. Allow space for one extra copy of staged arrays until the primary removes the tiles.

On a single process, Ryft copies one whole array at a time when every array fits the transfer size, downloads have no
shared limit and pinned staging is off. Otherwise, the same tile streaming rules apply as for a distributed save. A
shard larger than the transfer limit requires dense row-major device storage and a PJRT plugin that supports partial
readback. A format without a direct writer can require one temporary copy on disk.

A streaming object writer buffers up to 64 MiB for an upload part. With a finite write limit, Ryft allows up to half
of that budget for the part. For encoded Zarr objects, Ryft accounts for encoding buffers first, then divides the rest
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

## Recovering Between Durable Saves

Suppose a job stops after update 59. It saves to durable storage every 20 updates, so restarting from step 40 means
repeating 19 updates. A local snapshot every five updates can cut that to four. With two verified copies of step 55
on different nodes, either node can fail and the other still has the model, optimizer and data loader cursors.

The [recovery example][recovery] simulates both failures in temporary directories. It compares every replayed batch,
loss, weight and momentum value with uninterrupted training. Run it from the Ryft repository. The second command adds
two 1024 × 2048 `F32` arrays (16 MiB total) to each checkpoint and checks every restored element after each failure.

```sh
cargo run --release -p ryft --no-default-features --features checkpoints --example checkpoints_recovery
cargo run --release -p ryft --no-default-features --features checkpoints --example checkpoints_recovery -- --large
```

Append `-- --async-replication` to the first command to overlap local replication with training or `-- --async-save`
to move the entire save to a worker. With the second command, add either flag after `--large`. Each run compares 59
updates with synchronous durable saves alone and with both tiers. The timer includes the final wait. Restart time
covers reopening the checkpointer through the first update. The larger example reuses the arrays across updates so
the training computation stays the same.

Use `MultiTierCheckpointer` when the reduction in lost work justifies the cost of copying and verifying every file.
Set a target for lost updates and restart time, then measure both on your storage. On a tiny model the file operations
can take far longer than the updates themselves. Ordinary `Checkpointer` saves incur none of this replication work.

### Choosing the Two Schedules

In this example, each node can hold up to 64 GiB for the run. Use a different run name for each independent job.
The run name becomes a directory under both mounts and the durable root.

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

Every process needs access to the same ordered mounts. Give each node an independent failure domain. Two directories
on one disk cannot protect against losing that disk. To tolerate losing two nodes, supply three mounts. Each must
support conditional writes. Only one group of writers may own the run at a time.

Offer every step to `writer.save(step, &state, &options)?` or use `save_checkpointables` for
[named values](#saving-and-loading-named-values). The processes save their assigned tiles and loader state on the
first mount. The primary computes SHA-256 digests while copying files to the first peer and checks logical array ranges
on the source. It reads each peer's files back independently and compares their paths, sizes and digests with the source
inventory. Only then does it publish the same `_SNAPSHOT` manifest on every mount. This name is reserved. Handlers must
write self-contained entries and leave the files unchanged after publication.

- `SaveOutcome::Saving` means a worker took ownership of the values. Use `save_async` or `save_checkpointables_async`
  to [move the entire save to a worker](#saving-owned-state-in-the-background).
- `SaveOutcome::Replicating` means all writers finished on the first mount and a worker is copying the files. The
  snapshot becomes a recovery point only after verification and publication.
- `SaveOutcome::Local` means all local copies are ready. The durable history stays unchanged.
- `SaveOutcome::Promoting` means a worker is copying that snapshot to durable storage. Call `writer.wait()?` to
  confirm the durable commit before stopping. The worker reads files, so training can reuse its device buffers.
  A new snapshot waits for the worker before pruning the local copies. Calling `writer.cancel(step)` can stop
  promotion before the commit vote. Collect the result with `wait` even after requesting cancellation.
- `SaveOutcome::Durable` means the durable policy accepted a step without a local snapshot and the direct save
  committed. This also covers a forced durable save between local snapshots.
- `SaveOutcome::Skipped` means neither tier saved the step.

Allow room for the retained snapshots and their replacement. The first mount needs workspace for one new checkpoint
before Ryft knows its size. If local space runs out or replication exceeds its deadline, a step accepted by the durable
policy can still be saved directly. A direct save can invoke the handlers again. Set `SnapshotOptions::with_timeout` to
change the one-minute replication deadline. Ryft checks between transfers. Set separate storage and barrier timeouts for
blocked calls. Copies share the [read and write budgets](#limiting-and-measuring-transfers). Allow additional memory for
file digests and array inventories. For Zarr, Ryft reads the logical arrays on the source to detect missing chunks. Once
the files match, peers and durable promotions can reuse that check. On restart Ryft checks logical coverage again
because the inventory now comes from storage.

### Overlapping Local Replication With Training

By default `save` waits for all local copies. To resume training after writing the first mount, add
`.with_async_replication(true)` to the `SnapshotOptions` above. The worker reads files, so the next update can reuse or
donate device buffers. Steps that both tiers skip can proceed while the worker runs. The next accepted save waits for
the worker. On a shared run, the barrier must support concurrent exchanges on different keys.

With this option, the durable policy decides before staging. In the example, steps 5, 10 and 15 can replicate in the
background. At step 20 the caller waits for local verification so Ryft can still use the borrowed state if it needs to
save directly to durable storage. After local success the worker promotes step 20 as usual.

After `Replicating`, call `writer.wait_for_replication()?` to collect `Some(SaveOutcome::Local)` or
`Some(SaveOutcome::Skipped)`. It returns `None` when no local result remains. Use `writer.is_replication_in_progress()`
to poll first. If you only need errors, `writer.check_for_errors()?` collects finished work without blocking on a
running worker. Call `writer.wait()?` before shutdown to collect any remaining errors. Dropping the writer waits but
discards the result.

A cancellation on any writer before its publication vote prevents announcement. Call `writer.cancel(step)` and then
`writer.wait()?` to learn the result. If a job fails after update 59 while step 55 is still unannounced, step 50 may be
the newest surviving snapshot. That means repeating nine updates. The example waits for step 55 before simulating
failure, so it repeats only four after losing one node.

### Saving Owned State in the Background

Use `save_async` when training can give the worker its own copy of the state. At step 20 the worker writes the first
mount, verifies the replicas and promotes the snapshot. If a disk fills up or replication times out, the worker can
still save the original values directly to durable storage. This works with the default `SnapshotOptions`.

```rust
use ryft::checkpoints::{SaveOptions, SaveOutcome};

let outcome = writer.save_async(20, state.clone(), SaveOptions::new())?;
assert_eq!(outcome, SaveOutcome::Saving);
// Training can continue here while the worker saves step 20.
writer.wait()?;
```

For named entries, pass `OwnedCheckpointables` to `writer.save_checkpointables_async`. Copy the data loader cursor
for this step so the worker sees the same batch position even if training advances. The worker releases the values
after staging a local-only snapshot or after verifying local copies when both tiers accept. Until then, cloned XLA
arrays can prevent buffer donation and increase peak device memory. Use a borrowed save if the next update needs
those buffers immediately.

`Saving` confirms that the worker started. If the durable policy accepted the step, `writer.wait()?` confirms the
durable commit. For a local-only step, call `writer.wait_for_replication()?` first to distinguish `Local` from
`Skipped`. It returns `None` for a step accepted by both tiers. Canceling after the local vote can still stop the
durable write while leaving the local snapshot available for recovery.

Ryft runs one worker at a time. The next accepted save waits for it. All processes must use the same form of save
for each step and a barrier that supports concurrent exchanges on different keys. Shared writers also wait for a
pending durable save before deciding whether to skip the next step.

### Restarting From a Surviving Copy

Stop all old writers. Reopen the run with a fresh [attempt identifier](#preemption-and-restart) and replace failed
mounts with empty ones. Keep the surviving mounts. Call `writer.recover()?` on every participant. For a fresh run it
returns `None`. Otherwise the participants try the newest announced snapshots and committed durable steps first.
They must all verify a complete copy of the same generation. If a file is missing or corrupt, Ryft tries another copy,
then an older generation. It reports an error if none of the available candidates can be used.

Pass `step.path()` from the returned `StepMetadata` to `writer.context().load` or `load_checkpointables` before
resuming saves. Arrays can [change meshes](#restoring-sharded-arrays). Per-process loader state requires the original
global process count, participating indices and assignment of data to indices. A replacement worker can take the
failed worker's index. Ryft reports incompatible process mappings if no compatible generation survives.

A crash can leave unannounced directories on the mounts. These count toward the space limit. With all workers stopped,
remove only incomplete attempts you have identified under the run directory. Keep every announced generation until
you have verified a replacement. A failed acknowledgment can leave a complete snapshot visible on another node.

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
