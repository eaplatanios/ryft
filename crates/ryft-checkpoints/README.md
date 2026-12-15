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
- `xla` adds a dependency on [`ryft-xla`][ryft-xla]. Its leaf handler loads each array directly into XLA device buffers
  with the requested sharding and reads it back for saving. A process barrier coordinates saves through the distributed
  XLA runtime. Each platform feature of `ryft-xla` (i.e., `cuda-12`, `cuda-13`, `rocm-10`, `tpu`, `neuron`, `metal`, and
  `mps`) is available under the same name and enables `xla`.
- `object-store` adds a dependency on [`object_store`](https://docs.rs/object_store) and a file system for S3, GCS,
  Azure Blob Storage, and other object stores. The writer buffers each file in host memory before uploading it and
  publishes the checkpoint with a commit file because object stores cannot rename directories atomically. To use a cloud
  backend, enable the `aws`, `gcp`, or `azure` feature of `object_store` in your project.
- `zarr` stores the arrays of each parameter structure in an uncompressed [Zarr](https://zarr.dev/) version 3 group with
  one array per leaf. Large arrays can be split into chunks along the leading dimension.

The `ryft` crate re-exports this library as `ryft::checkpoints` with the `checkpoints` feature, which includes
safetensors support. Enable `checkpoints-object-store` or `checkpoints-zarr` for the corresponding storage options.
Enabling both `checkpoints` and `xla` also enables the XLA leaf handler and process barrier.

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
