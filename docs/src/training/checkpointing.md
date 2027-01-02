# Checkpointing

A training run should pick up where it stopped, even if a machine fails. To repeat the next update, save the model, the
optimizer state, the step number and the state of the random number generator. Keep the training configuration too. This
example reuses the same optimizer after reopening the run. In a new process, recreate Adam with the original learning
rate of 0.1 and load its saved averages and counts.

This chapter continues the point from [Optimizers](optimizers.md), which Adam moves toward a target. Here each step
draws its target at random. You will save the training state after every step, stop after four steps, restart from the
last save and check that the resumed run ends exactly where an uninterrupted run ends. Then you will look inside one
checkpoint and see which saves a run keeps.

## Example

Each step draws a sample $u$ in $[0, 1)$ and takes one Adam step toward the target $t = 2 + 2u$. The targets average 3,
so the point drifts toward $(3, 3)$ as before, but which targets it sees depends on the generator state. Pick the
backend you want to run. Each choice has its own dependency entries and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

Enable the `checkpoints` and `optimizers` features of `ryft`. Set `default-features = false` to run without XLA. The
program uses `tempfile` for the directory that holds the checkpoints.

```toml
{{#include ../../generated/checkpointing-resume-reference.toml}}
```

```rust
{{#include ../../examples/checkpointing/reference.rs:imports}}

{{#include ../../examples/optimizers/problem.rs:point}}

{{#include ../../examples/optimizers/problem.rs:coordinates}}

{{#include ../../examples/checkpointing/model.rs:state}}

{{#include ../../examples/checkpointing/reference.rs:step}}

{{#include ../../examples/checkpointing/reference.rs:main}}
```

### XLA

Enable `xla` on `ryft` alongside `checkpoints` and `optimizers`.

```toml
{{#include ../../generated/checkpointing-resume-xla.toml}}
```

The training step is the same with `xla::Array` in place of `Array`. `main` places the initial point and generator state
on a device, and the checkpointer uses a handler for device arrays, which [Saving Device Arrays](#saving-device-arrays)
explains.

```rust
{{#include ../../examples/checkpointing/xla.rs:imports}}

{{#include ../../examples/optimizers/problem.rs:point}}

{{#include ../../examples/optimizers/xla.rs:coordinates}}

{{#include ../../examples/checkpointing/model.rs:state}}

{{#include ../../examples/checkpointing/xla.rs:step}}

{{#include ../../examples/checkpointing/xla.rs:main}}
```

</div>

### What You Should See

The reference program and XLA CPU printed the same lines with `cargo run`.

```text
{{#include ../../examples/checkpointing/output.txt}}
```

The program compares both coordinates at full precision for exact equality within each run. At restart, steps 3 and 4
remain on disk. Saving steps 5 and 6 displaces both of them.

## How Resuming Works

### Everything the Next Step Reads

`TrainingState` collects the three inputs of `train_step` that change from one step to the next. Because it derives
`Parameterized`, Ryft can save and load all of it as one parameterized structure, whose leaves are the two coordinates,
the Adam statistics and counts, and the generator state.

The `random` field holds a [`RandomState<P>`](../api/ryft/struct.RandomState.html), itself a parameterized structure.
Its only leaf is an array of two `U64` values, the key and counter of the ThreeFry generator. Each call to
`random_uniform` consumes the state and returns the advanced state with the sample. Saving the advanced state records
exactly where to resume in the sequence of targets.

Try each of these changes separately in the [Reference program](#reference), just after `checkpointer.load` returns.

- Insert `state.random = initial.random.clone();`. Steps 5 and 6 repeat the targets of steps 1 and 2. The resumed point
  ends at `[0.5802, 1.5606]`, close enough to the uninterrupted `[0.5803, 1.5610]` to look right in a log.
- Insert `state.optimizer = optimizer.initialize(&state.point)?;`. Adam's averages and counts restart from zero, so step
  5 uses the [first update formula](xor.md#the-first-adam-update). The resumed point ends at `[0.5857, 1.5712]`.

Both variations fail the final assertion. Remove the inserted line to recover the original result. The checkpointer
stores the step number separately from `TrainingState`, so `checkpointer.latest()` still tells both variations where to
resume.

### One Structure in One Directory

[`Context::save`](../api/ryft_checkpoints/contexts/struct.Context.html#method.save) writes a structure to one directory
and [`Context::load`](../api/ryft_checkpoints/contexts/struct.Context.html#method.load) reads it back. A _checkpointer_
adds step numbers and retention on top of these two calls. To look inside one checkpoint, use the Reference backend and
save the state after two steps. The program below loads the entire state, then tries to load just the point.

<details>
<summary>Complete Reference Program for Saving and Loading a Single Checkpoint</summary>

```toml
{{#include ../../generated/checkpointing-round-trip.toml}}
```

```rust
{{#include ../../examples/checkpointing/round_trip.rs:imports}}

{{#include ../../examples/optimizers/problem.rs:point}}

{{#include ../../examples/optimizers/problem.rs:coordinates}}

{{#include ../../examples/checkpointing/model.rs:state}}

{{#include ../../examples/checkpointing/reference.rs:step}}

{{#include ../../examples/checkpointing/round_trip.rs:main}}
```

</details>

In the output of `cargo run`, compare the first path, `$.point.x`, with the path in the error near the end. The last
line shows the point after the program corrects the path.

```text
{{#include ../../examples/checkpointing/round_trip_output.txt}}
```

The default context saves the structure as one named value called `state`. It writes three files in this directory.

```text
checkpoint/
├── _CHECKPOINT_METADATA
└── state/
    ├── _METADATA
    └── parameters.safetensors
```

`parameters.safetensors` holds the arrays. `state/_METADATA` lists the path, data type and shape of each leaf, which
[`state_metadata`](../api/ryft_checkpoints/contexts/struct.Context.html#method.state_metadata) reads without touching
the arrays. Each path comes from the field names. The first moment of `x` is at `$.optimizer.adam.first_moments.x`
because `TrainingState` keeps Adam's state in the field `optimizer`. The generator array is at `$.random.value` because
the `random` field holds a `RandomState` whose leaf is named `value`.

If an existing checkpoint stores the array directly at `$.random`, keep the field type `P` to preserve that path. Wrap
the loaded array with `RandomState::new` before drawing and use `into_value()` to extract the advanced array before
saving.

To load, pass the same structure with an array type in place of each array, which is what `parameter_types` returns.
Ryft finds each array by its path and checks its data type and shape. Loading only the point fails because `Point` on
its own has the paths `$.x` and `$.y`, and the checkpoint has no array at `$.x`. The remedy is
[`ParameterizedOptions`](../api/ryft_checkpoints/handlers/parameterized/struct.ParameterizedOptions.html).
`with_prefix("$.point")` selects the point inside the saved structure, and `with_partial_load(true)` lets the other
leaves stay unread. This is how you read a trained model for inference from a checkpoint that also holds the optimizer
state.

### Which Saves Survive

[`Checkpointer`](../api/ryft_checkpoints/management/struct.Checkpointer.html) saves each step in its own directory under
the run directory, named after the step. Two policies decide what happens around a save. A
[`SaveDecisionPolicy`](../api/ryft_checkpoints/management/trait.SaveDecisionPolicy.html) decides whether to save a step
at all. With synchronous saves, the default policy accepts every new step in this loop. Each step number must exceed the
latest saved one. A [`PreservationPolicy`](../api/ryft_checkpoints/management/trait.PreservationPolicy.html) decides
which saved steps to keep after each save. [`LatestN::new(2)`](../api/ryft_checkpoints/management/struct.LatestN.html)
deletes all but the newest two, which is why only steps 3 and 4 remain when the program opens the run again. Other
policies keep the best steps by a recorded metric, specific steps or a trailing window of time, as the [management
module](../api/ryft_checkpoints/management/index.html#choosing-which-checkpoints-to-keep) describes.

Opening the run with `Checkpointer::new` reads the steps already saved there, so retention also applies to saves from
earlier runs in the same directory. Use a separate directory for each run. If you switch to asynchronous saves,
`latest()` can return a provisional step while its save is still running. Call
[`checkpointer.wait()?`](../api/ryft_checkpoints/management/struct.Checkpointer.html#method.wait) before relying on the
cached history. At the end of the run, `checkpointer.close()?` waits for outstanding work and reports any error that a
save left behind.

To save several named values together, call
[`save_checkpointables_async_with`](../api/ryft_checkpoints/management/struct.Checkpointer.html#method.save_checkpointables_async_with).
Its closure runs on the calling thread only after the policy accepts the step, the previous save succeeds and the
destination passes its checks. Copy the training state to the host and record the loader position there. Only the
returned `OwnedCheckpointables` move to the worker, so the next update can reuse the device buffers. If any shared
writer fails to prepare its values, none of the writers starts the save.

### Saving Device Arrays

The default context reads host arrays. With XLA, the arrays live on a device, so the program builds a
[`ParameterizedHandler`](../api/ryft_checkpoints/handlers/parameterized/struct.ParameterizedHandler.html) from two
parts. [`XlaArrayHandler`](../api/ryft_checkpoints/xla/struct.XlaArrayHandler.html) copies device arrays to the host
when saving and places restored arrays on a _mesh_, an arrangement of devices. Here it is the mesh of the device that
holds the initial state. [`SafetensorsFormat`](../api/ryft_checkpoints/safetensors/struct.SafetensorsFormat.html) stores
the arrays, as the default context does. Because each array is saved as one logical array, a checkpoint saved on one
mesh can be restored on another, or as host arrays. This chapter does not run either case.

## Formats, Storage and Imported Weights

The example uses the defaults for everything that does not change the result. Each default can be replaced on its own.
These were not run for this chapter.

- **Formats.** An [`ArrayFormat`](../api/ryft_checkpoints/formats/trait.ArrayFormat.html) decides how arrays are stored.
  Safetensors is the default. [`ZarrFormat`](../api/ryft_checkpoints/zarr/struct.ZarrFormat.html), with the `zarr`
  feature, stores one array per parameter in chunks that you choose, and
  [`IndexedSafetensorsFormat`](../api/ryft_checkpoints/safetensors/struct.IndexedSafetensorsFormat.html) writes
  `model.safetensors` when the arrays fit in one file. When it splits them across files, it adds an index.
- **Object storage.** The run directory can be any
  [`FileSystem`](../api/ryft_core/filesystems/trait.FileSystem.html). With the `object-store` feature,
  [`ObjectStoreFileSystem`](../api/ryft_core/filesystems/objects/struct.ObjectStoreFileSystem.html) writes to S3, GCS,
  Azure Blob Storage and other stores. With the `s3` feature,
  [`FileSystemPath::parse`](../api/ryft_core/filesystems/struct.FileSystemPath.html#method.parse) opens URLs such as
  `s3://bucket/runs`. A local save becomes visible by renaming a temporary directory, and an object store save becomes
  visible when Ryft writes a commit file last.
- **Hugging Face Hub.** With the `hugging-face` feature,
  [`HuggingFaceFileSystem`](../api/ryft_core/filesystems/hugging_face/struct.HuggingFaceFileSystem.html) reads the
  safetensors files of a model repository on demand. It can also write files, with one commit per save. Object stores
  suit frequent saves better, because the Hub keeps every commit.
- **Model export.** To load the model in another library, use `Context::export` in the
  [`exports` module](../api/ryft_checkpoints/exports/index.html) to write safetensors files with the parameter names
  that the library expects.
- **Weight import.** Released weights often use names that differ from the paths of your model. An
  [`Importer`](../api/ryft_checkpoints/importers/trait.Importer.html) maps stored array names to parameters and can
  split, combine or initialize them, and a [`Manifest`](../api/ryft_checkpoints/manifests/struct.Manifest.html) checks
  the array names, data types, shapes and byte ranges of a known release without reading the arrays.

## Further Examples

- The [`ryft-checkpoints` README](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-checkpoints/README.md)
  covers saving in the background, named values such as a training configuration, resharding on a different mesh and
  recovery after preemption.
- The [Hugging Face
  example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/checkpoints/hugging_face.rs) imports the
  arrays of a released GPT-2 file and saves them by step. It needs a download.
- [A Complete Training Loop](complete-training-loop.md) checkpoints a compiled training step and verifies the next
  update after resuming.
