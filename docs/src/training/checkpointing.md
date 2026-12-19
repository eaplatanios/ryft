# Checkpointing

A training run that stops, whether by choice or because a machine fails, should continue as if it had never stopped.
That requires saving everything the next step reads. For the runs in this guide, that is the model, the optimizer state,
the number of the step and the state of the random number generator.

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

The dependencies are `ryft` with the `checkpoints` feature, `ryft-optimizers` and `tempfile`, which provides the
temporary directory that holds the run.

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

Add the `xla` feature to the `ryft` dependency and keep the other dependencies.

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

`cargo run` prints the same lines on both backends.

```text
{{#include ../../examples/checkpointing/output.txt}}
```

The program requires the resumed point to equal the uninterrupted one exactly, not only to the four printed decimals.
The run saved steps 1 through 4 and kept only the latest two.

## How Resuming Works

### Everything the Next Step Reads

`TrainingState` collects the three inputs of `train_step` that change from one step to the next. Because it derives
`Parameterized`, Ryft can save and load all of it as one parameterized structure, whose leaves are the two coordinates,
the Adam statistics and counts, and the generator state.

Randomness in Ryft is functional. A generator state is an ordinary `u64` array, the same state always draws the same
sample, and `random_uniform` returns the advanced state together with the sample. Nothing outside `TrainingState`
remembers which targets have been drawn, so saving `random` saves the position in the sequence of targets. The
alternatives fail in ways that are easy to miss:

- If the restarted program creates `random` from the seed again, steps 5 and 6 repeat the targets of steps 1 and 2. The
  resumed point ends at `[0.5802, 1.5606]` instead of `[0.5803, 1.5610]`, close enough to look right in a log.
- If the restarted program initializes the optimizer again, Adam's averages and counts restart from zero, and step 5 is
  a first update of the full learning rate. The resumed point ends at `[0.5857, 1.5712]`.

Both variations fail the final assertion. The step itself is not part of `TrainingState`. The checkpointer stores each
save under its step number, and `checkpointer.latest()` tells the restarted program where to continue.

### One Structure in One Directory

[`Context::save`](../api/ryft_checkpoints/contexts/struct.Context.html#method.save) writes a structure to one directory
and [`Context::load`](../api/ryft_checkpoints/contexts/struct.Context.html#method.load) reads it back. A _checkpointer_
adds step numbers and retention on top of these two calls. To look inside one checkpoint, keep everything above `main`
in the reference program, and replace the imports and `main` with these excerpts:

```rust
{{#include ../../examples/checkpointing/round_trip.rs:imports}}
```

```rust
{{#include ../../examples/checkpointing/round_trip.rs:main}}
```

```text
{{#include ../../examples/checkpointing/round_trip_output.txt}}
```

The default context saves the structure as one named value called `state`. It writes three files:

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
because `TrainingState` keeps Adam's state in the field `optimizer`.

To load, pass the same structure with an array type in place of each array, which is what `parameter_types` returns.
Ryft finds each array by its path and checks its data type and shape. That is why loading only the point fails: `Point`
on its own has the paths `$.x` and `$.y`, and the checkpoint has no array at `$.x`. The remedy is
[`ParameterizedOptions`](../api/ryft_checkpoints/handlers/parameterized/struct.ParameterizedOptions.html).
`with_prefix("$.point")` selects the point inside the saved structure, and `with_partial_load(true)` lets the other
leaves stay unread. This is how you read a trained model for inference from a checkpoint that also holds the optimizer
state.

### Which Saves Survive

[`Checkpointer`](../api/ryft_checkpoints/management/struct.Checkpointer.html) saves each step in its own directory under
the run directory, named after the step. Two policies decide what happens around a save. A
[`SaveDecisionPolicy`](../api/ryft_checkpoints/management/trait.SaveDecisionPolicy.html) decides whether to save a step
at all. The default saves every step offered to it, and each new step must be greater than the latest saved one. A
[`PreservationPolicy`](../api/ryft_checkpoints/management/trait.PreservationPolicy.html) decides which saved steps to
keep after each save. [`LatestN::new(2)`](../api/ryft_checkpoints/management/struct.LatestN.html) deletes all but the
newest two, which is why only steps 3 and 4 remain when the program opens the run again. Other policies keep the best
steps by a recorded metric, specific steps or a trailing window of time, as the [management
module](../api/ryft_checkpoints/management/index.html#choosing-which-checkpoints-to-keep) describes.

Opening the run with `Checkpointer::new` reads the steps already saved there, so retention also applies to saves from
earlier runs in the same directory. Use a separate directory for each run. `checkpointer.close()` waits for outstanding
work and reports any error that a save left behind.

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
  [`IndexedSafetensorsFormat`](../api/ryft_checkpoints/safetensors/struct.IndexedSafetensorsFormat.html) splits a
  structure across several safetensors files with an index.
- **Object storage.** The run directory can be any
  [`FileSystem`](../api/ryft_checkpoints/filesystems/trait.FileSystem.html). With the `object-store` feature,
  [`ObjectStoreFileSystem`](../api/ryft_checkpoints/filesystems/objects/struct.ObjectStoreFileSystem.html) writes to S3,
  GCS, Azure Blob Storage and other stores. A local save becomes visible by renaming a temporary directory, and an
  object store save becomes visible when Ryft writes a commit file last.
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
