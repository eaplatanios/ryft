<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-checkpoints-wordmark.svg"
    alt="ryft-checkpoints" width="626">
</p>

---

<p align="center">
  Checkpointing for Model Parameters and Training State
</p>

---

`ryft-checkpoints` is a checkpointing library for Ryft inspired by [Orbax](https://orbax.readthedocs.io/en/latest/). Use
`save` and `load` to store and restore a parameter structure from [`ryft-core`][ryft-core]. A `Context` selects how to
convert and store its leaves. To save other values alongside the parameters, give each value a name and a handler with
`save_checkpointables`.

For a training run, `training::Checkpointer` manages one checkpoint per saved step. Its policies decide when to save and
which steps to keep. You can save on a background thread and coordinate saves across processes. To start from released
weights, use a manifest to verify the files and an importer to map their arrays to model parameters. The crate also
provides codecs for packed `NVFP4` and `MXFP8` weights.

The default configuration enables only `safetensors` and works with host arrays on the local file system. Its only Ryft
dependency is `ryft-core`.

- `safetensors` stores all arrays of a parameter structure in one file. Without this feature, pass an `ArrayFormat` to
  `Context::new` to select a format explicitly.
- `xla` adds a dependency on [`ryft-xla`][ryft-xla]. Its leaf handler restores arrays onto a device mesh. A process
  barrier coordinates saves through the distributed XLA runtime. Each platform feature of `ryft-xla` (i.e., `cuda-12`,
  `cuda-13`, `rocm-10`, `tpu`, `neuron`, `metal`, and `mps`) is available under the same name and enables `xla`.
- `object-store` adds a dependency on [`object_store`](https://docs.rs/object_store) and a file system for S3, GCS,
  Azure Blob Storage, and other object stores. Streaming writers upload files larger than 64 MiB one part at a time. A
  commit file publishes the checkpoint because object stores cannot rename directories atomically. To use a cloud
  backend, enable the `aws`, `gcp`, or `azure` feature of `object_store` in your project.
- `zarr` stores the arrays of each parameter structure in an uncompressed [Zarr](https://zarr.dev/) version 3 group with
  one array per leaf. Distributed saves can split arrays into chunks along any combination of dimensions.

The `ryft` crate re-exports this library as `ryft::checkpoints` with the `checkpoints` feature, which includes
safetensors support. Enable `object-store` or `zarr` for the corresponding storage options. Enabling both `checkpoints`
and `xla` also enables the XLA leaf handler and process barrier.

## Restoring Sharded Arrays

Pass `XlaLeafHandler::new(&session, mesh)` to `Context::new` with either `SafetensorsFormat` or `ZarrFormat`. Set the
sharding on each requested `ArrayType` or select it by parameter path with `XlaLeafHandler::with_shardings`. Without a
sharding, the handler replicates the array. The mesh and sharding can differ from those used to save the checkpoint.

Each process reads only the byte ranges needed by its devices. Local replicas share reads. For example, splitting a
matrix by columns reads just the local columns of each row. The handler stages the data in host memory and waits for
each upload before reading the next chunk. `XlaLeafHandler::with_chunk_byte_size` limits each read and upload to 64 MiB
by default, independently of the Zarr chunk size. Gathering columns and converting data types can use several buffers of
that size. The whole parameter need not fit in host memory.

When the stored and requested data types match, Zarr combines rows of the same chunk within each upload. For example,
the local columns of many rows can arrive in one request if the chunk boundaries follow the column sharding. The
reader removes any intervening padding in place and skips gaps that would make a request read more padding than data.

If either the stored or converted shard exceeds the limit, loading requires dense row-major device storage and a PJRT
plugin that supports partial uploads.

## Saving Sharded Arrays

To save one checkpoint across processes, use the same path on shared storage and call `save` on every process. Configure
the context with the process index and count of the distributed XLA runtime and a shared barrier.

```rust
let barrier = Arc::new(XlaProcessBarrier::new(runtime.clone()));
let processes = MultiprocessingOptions::new(barrier.process_index(), barrier.process_count())?
    .with_barrier(barrier)
    .with_barrier_timeout(Some(Duration::from_secs(600)));
let context = Context::new(XlaLeafHandler::new(&session, mesh), Arc::new(SafetensorsFormat))
    .with_multiprocessing_options(processes);
save(&path, &state, &SaveOptions::default(), &context)?;
```

Use the same format, options, and global parameter structure on every process. Complete any pending reductions and
resolve any manual variation within a slice before saving. Each distinct tile has one writer, even when several devices
hold replicas. You can restore the checkpoint with a different mesh or on the host.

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

`XlaLeafHandler::with_chunk_byte_size` bounds device readbacks and reads of staged data independently of the Zarr chunk
size. A larger shard needs dense row-major device storage and a PJRT plugin that supports partial readback. Streaming to
an object store can also buffer one 64 MiB upload part per writer. A single-process save still copies one whole leaf at
a time.

## Example

The `examples/hugging_face.rs` example imports the arrays of a GPT-2 safetensors file, saves three steps, keeps the
latest two, and reloads the last one. The run directory must be empty or absent so that the retention policy cannot
delete checkpoints from a previous run. Run these commands from a Ryft checkout.

```sh
hf download openai-community/gpt2 model.safetensors --local-dir gpt2
cargo run --release -p ryft-checkpoints --example hugging_face -- gpt2/model.safetensors runs/gpt2
```

In your own project, add `ryft` with `default-features = false` and `features = ["checkpoints"]`. The example uses host
arrays and needs no XLA runtime.

```rust
use std::collections::BTreeMap;
use std::error::Error;
use std::fs;

use ryft::checkpoints::training::{Checkpointer, CheckpointerOptions, LatestN};
use ryft::checkpoints::{
    ArraySpecification, Checkpoint, CheckpointError, Context, SafetensorsCheckpoint, SaveOptions, import_arrays,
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

    // The leaves to import are described by a parameter structure of array specifications. `import_arrays` reads one
    // array at a time, checks its type, and hands it to the last function, which decides where the leaf lives (e.g., it
    // could upload the array to an accelerator and drop the host copy).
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

    // A training checkpointer keeps one checkpoint per saved step in the run directory. Its policies decide which steps
    // are saved and which checkpoints are kept, and every checkpoint is finalized atomically.
    let options = CheckpointerOptions::new().with_preservation_policy(LatestN::new(2));
    let mut checkpointer = Checkpointer::new(run_directory, Context::default(), options)?;

    for step in 1..=3 {
        // A training step would update `state` here.
        let metrics = BTreeMap::from([("loss".to_string(), 1.0 / step as f64)]);
        if checkpointer.save(step, &state, &SaveOptions::new().with_metrics(metrics))? {
            println!("saved the checkpoint of step {step}");
        }
    }
    drop(state);

    // Loading is driven by an abstract state, which has the structure of the state and an array type in place of every
    // leaf. With `None` for the step, the latest checkpoint is loaded.
    let abstract_state = checkpoint
        .arrays()
        .iter()
        .map(|array| (array.name().to_string(), array.array_type()))
        .collect::<BTreeMap<String, ArrayType>>();
    let loaded = checkpointer.load(None, abstract_state)?;
    println!("loaded {} arrays from the latest checkpoint", loaded.len());
    Ok(())
}
```

Every checkpoint is a directory of named checkpointables that is finalized atomically, so the run directory above holds
`<step>/_CHECKPOINT_METADATA` and `<step>/state/` for each kept step. A real model describes its parameters as a struct
that derives `Parameterized` instead of a map, and maps the array names of a released checkpoint to its leaves in an
`Importer`. Checkpoints that are not tied to training steps are saved and loaded with the `save` and `load` functions,
and `save_checkpointables` stores further named values (e.g., a JSON configuration) next to the parameters.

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
