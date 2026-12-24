# A Complete Training Loop

If a training run stops after update 101 and the last checkpoint holds update 100, can you recover the lost update? This
chapter builds a training loop for the two-layer XOR model with XLA. You will reuse a compiled step, let a data loader
prepare the next mini-batch while the device works and save a checkpoint every 50 updates. Then you will repeat update
101 from the checkpoint and compare the weights and Adam state with the uninterrupted run.

Start with the [XOR tutorial](xor.md) for the model, loss and Adam update, [Datasets](datasets.md)
for the loader and [Checkpointing](checkpointing.md) for an eager run that saves and restores the optimizer state.
[Compiling a Training Step](../compilation/just-in-time-compilation.md#compiling-a-training-step) shows how to compile
the XOR update. Here you will see how restoring arrays can change their types even if the values match, and what that
means for reusing a compiled step.

## Example

Enable the `xla`, `checkpoints`, `datasets` and `optimizers` features of `ryft`. The program uses `tempfile` for the
directory that holds the checkpoints. The first build downloads a native library of about 160 MB unless a copy is
already cached.

```toml
{{#include ../../generated/training-loop-xla.toml}}
```

The model and the loss are those of the XOR tutorial, except that `Linear` and `Mlp` also derive `PartialEq`, `Eq` and
`Hash`. A compiled function compares the structure of its inputs with those it has compiled for, and [When a Structure
Cannot Be a Key](../compilation/just-in-time-compilation.md#when-a-structure-cannot-be-a-key) shows the error without
these derives.

```rust
{{#include ../../examples/training_loop/xla.rs:imports}}

{{#include ../../examples/jit/xor_step.rs:model}}

{{#include ../../examples/xor/model.rs:forward}}

{{#include ../../examples/jit/xor_step.rs:functions}}

{{#include ../../examples/training_loop/xla.rs:step}}

{{#include ../../examples/training_loop/xla.rs:main}}
```

### What You Should See

On XLA CPU, `cargo run` prints the following lines.

```text
{{#include ../../examples/training_loop/xla_output.txt}}
```

The program also prints one line to standard error, `updates 102..=200 took` followed by a duration. The duration
differs from run to run, so it is kept apart from the checked output.

Compare the resumed update with the uninterrupted update on the same device. Losses and predictions can vary across
devices. An earlier version of this program, which placed the same mini-batches without a data loader, also ran on a DGX
Spark with one NVIDIA GB10 and the CUDA 13.4 runtime libraries. It measured a loss of `0.4860` at update 50 and a
maximum difference of `0` in the model parameters after the resumed update.

The dataset holds 32 examples near the four corners of the XOR square, moved closer to the origin by up to 35%. The loop
trains on mini-batches of eight and then checks the four exact corners, so the predictions are close to the targets
without matching them as closely as in the XOR tutorial. The program requires each to be within `0.1`.

## How the Loop Works

### One Compiled Step

`train_step` is the update of the XOR tutorial written for the tracers of a compiled function. It takes the training
state and one mini-batch and returns the next training state and the loss before the update. The dispatcher that `jit`
returns looks up the step by input types. Changing the values in a mini-batch leaves those types unchanged.

The model and its Adam state together hold 14 arrays. The four arrays of weights and biases each have a first moment and
a second moment, and Adam also keeps two step counts. The program passes the state by value and offers all 14 buffers
for [donation](../compilation/just-in-time-compilation.md#donating-the-model-and-the-state). XLA can reuse eligible
buffers for the next state. The program leaves both arrays of the mini-batch out of the donation request.

### Feeding Mini-Batches

The dataset holds 32 examples, and each update reads eight of them. One epoch is therefore four updates, and the loader
stops after 50 epochs.

```rust
{{#include ../../examples/training_loop/xla.rs:loader}}
```

[`FixedPlanner`](../api/ryft_datasets/planners/struct.FixedPlanner.html) and
[`DataLoader`](../api/ryft_datasets/loaders/struct.DataLoader.html) work as in [Datasets][loading]. The function
returns two host arrays for each row, one with shape `[2]` for the inputs and one with shape `[1]` for the target.
A [`PlacedDataLoader`](../api/ryft_datasets/xla/struct.PlacedDataLoader.html) stacks the eight rows and copies the
result to the device, so the step receives arrays with the shapes `[8, 2]` and `[8, 1]`.

```rust
{{#include ../../examples/training_loop/xla.rs:batch}}
```

A thread of the loader starts the copy of the next mini-batch before the loop asks for it, so the copy and the current
step can overlap. By default, one more mini-batch waits on the device, and `with_device_prefetch_count` changes that
number. Taking a mini-batch from the loader lets the loop submit its step. Earlier transfers and steps can still be
using their buffers, so more than two mini-batches can occupy device memory.

The mesh has one device, and the loader splits the rows along the mesh axis `data`. With two devices along this axis,
each of them would receive four rows. [Meshes and Sharded Arrays](../sharding/meshes-and-sharded-arrays.md) explains how
a compiled step uses such arrays.

The planner keeps the order of the dataset, so every epoch has the same four mini-batches. A real run should shuffle its
examples. Add `Order` to the imports from `ryft::datasets` and `.with_order(Order::Shuffled { seed: 42 })` to the
planner. The losses change, but the resumed update still matches the uninterrupted one, because the checkpoint contains
the position of the loader.

To limit the loop to two outstanding steps, insert `if update % 2 == 0 { loss.block_until_ready()?; }` just after
`let update = index + 1;` in `train`. The host now waits for both steps before submitting the next pair, which can
reduce overlap. Remove the wait before timing the original loop. [Buffers and Data
Transfers](../arrays/buffers-and-data-transfers.md) explains when a buffer is ready.

### Handling a Short Mini-Batch

Every mini-batch here has shape `[8, 2]` for the inputs and `[8, 1]` for the targets. A final mini-batch with fewer
examples would give the dispatcher new input types. With `Remainder::Pad`, the planner adds rows without examples
instead, and the function of the loader has to return arrays for them. The ordinary mean in `loss` would still divide by
eight. Even a row of zero inputs can produce a non-zero prediction because the model has biases.

Pass an `F32` mask of shape `[8, 1]` with a 1 for each valid row and a 0 for each padding row. Multiply the errors by
this mask before squaring them. Sum the squares over axes `[0, 1]` and divide by the sum of the mask over the same axes.
For three valid errors `[1, 2, 0]` and five padding rows, the result is $(1^2 + 2^2 + 0^2) / 3 = 5/3$. Skip a mini-batch
with no valid rows before calling the step. When accumulating gradients,
[weight each part by its valid count](optimizers.md#accumulate-gradients-across-batches).

What happens if the fourth error is 3 and you change just its mask entry to 1? The sum grows to 14 and the count to
four. The dispatcher can reuse its executable because the two columns still have shape `[8, 1]`.

<details>
<summary>Show the Complete Program for a Padded Mini-Batch</summary>

Run this smaller example in its own project. It starts with the errors you would get from subtracting the targets from
the predictions. The last row holds `1e20`, a finite `F32` value whose square would overflow. Multiplying the error by
zero first avoids that overflow. Keep errors in the padding finite, since a zero mask cannot remove a NaN or infinity.

```toml
{{#include ../../generated/training-loop-masked-loss.toml}}
```

```rust
{{#include ../../examples/training_loop/masked_loss.rs:imports}}

{{#include ../../examples/training_loop/masked_loss.rs:loss}}

{{#include ../../examples/training_loop/masked_loss.rs:main}}
```

`cargo run` prints the two means and checks that the second call hit the dispatch cache.

```text
{{#include ../../examples/training_loop/masked_loss_output.txt}}
```

</details>

To use this loss in the training loop, append the mask to `StepInputs`, give it a donation flag of `false` and capture
it alongside the inputs and targets when differentiating. The training state occupies flat input indices 0 through 13,
so the inputs, targets and mask have indices 14, 15 and 16.

For many different batch sizes, [Dynamic Shapes and Padding](../compilation/dynamic-shapes-and-padding.md) shows how to group several sizes in one bucket with
[`with_input_extent_bucketing`][bucketing]. Group the batch axes `(14, 0)`,`(15, 0)` and `(16, 0)` together. Keep the
masked sum and valid count because
[XLA rejects a mean over a dynamic dimension](../compilation/dynamic-shapes-and-padding.md#limits).
To train on several devices, compile the buckets
[for static shapes](../compilation/dynamic-shapes-and-padding.md#compiling-buckets-for-static-shapes).

### Saving the State

The checkpointer is built as in the XLA program of [Checkpointing](checkpointing.md#saving-device-arrays), with an
[`XlaArrayHandler`](../api/ryft_checkpoints/xla/struct.XlaArrayHandler.html) that copies the device arrays to the host
and places restored arrays on the mesh of the compiled step. Checkpointing saved every step and kept the latest two.
This loop keeps every save and instead lets a [save decision policy](checkpointing.md#which-saves-survive) decide which
updates to save. [`FixedIntervalPolicy`](../api/ryft_checkpoints/management/struct.FixedIntervalPolicy.html) accepts
every update number that is a multiple of 50.

```rust
{{#include ../../examples/training_loop/xla.rs:checkpointer}}
```

The loop offers the state after every update and prints a message for each accepted save.

```rust
{{#include ../../examples/training_loop/xla.rs:save}}
```

A checkpoint has two entries. `state` holds the model and the Adam state. `loader` holds the epoch and step of the next
mini-batch. [`Checkpointer::save_checkpointables`][save] borrows both. If the policy accepts the update, the function
writes the checkpoint and returns `true`. The output shows saves after updates 50, 100, 150 and 200.

The save finishes reading the arrays before it returns, so the next step can safely donate them. A background save that
keeps a clone of the state works differently. The clone shares the device buffers, so Ryft skips donation while those
buffers remain shared. [`Checkpointer::save_staged_async`][staged-save] copies selected data to the host before it
returns. The worker keeps shared device buffers only for data it still needs to copy. This program uses synchronous
saves throughout.

### Resuming and Checking the Next Update

The first run stops after update 101, one update past the latest checkpoint. The program keeps a snapshot on the host
for comparison and drops the loader and the device state. It keeps the session and the dispatcher alive.

```rust
{{#include ../../examples/training_loop/xla.rs:resume}}
```

As in [Checkpointing](checkpointing.md#one-structure-in-one-directory), `parameter_types` provides the structure and the
array types to restore. The program also creates a new loader. [`Checkpointer::load_checkpointables`][load] restores its
position along with the arrays. The first run had already taken the mini-batch of update 101, but the checkpoint holds
the position after update 100. The next update is therefore 101, and it uses the first mini-batch of epoch 25 as it did
in the first run.

Follow the first hidden weight from [the XOR tutorial](xor.md#the-first-adam-update). At update 100, the checkpoint
holds it in element `[0, 0]` of `$.0.hidden.weights` and its two running averages at the same position in
`$.1.adam.first_moments.hidden.weights` and `$.1.adam.second_moments.hidden.weights`. Update 101 combines the new
gradient with those two averages. Restoring the weight alone would lose the history used in that calculation.

After each version of update 101, `snapshot` checks that both counts equal 101. It then reads 17 weights and biases, 17
first moments and 17 second moments. To inspect that one weight and its moments, print
`[resumed[0], resumed[17], resumed[34]]` and the same entries of `uninterrupted`. The program checks for finite values
and equal lengths before measuring the largest absolute difference across all 51 entries. The CPU run printed `0`. The
assertion allows a difference of at most `1e-6`.

A real restart runs the same code in a new process, which opens the directory with `Checkpointer::new` and finds the
step to resume from with `checkpointer.latest()`, as the second half of the Checkpointing program does. The temporary
directory of this program is deleted when the program ends, so use a lasting directory for a real run.

### Timing the Loop

A compiled call can return its outputs before the device has finished computing them. A clock stopped just after the
last call can miss the time the device spends finishing the work.

```rust
{{#include ../../examples/training_loop/xla.rs:timing}}
```

[`Session::synchronize`](../api/ryft_xla/sessions/struct.Session.html#method.synchronize) waits for the work already
registered with the session. The first wait excludes work from earlier updates. The second includes the device work of
all 99 timed updates. Here the save after update 200 has already waited for the last step because it reads the arrays.
To wait for a particular array, use
[`Array::block_until_ready`](../api/ryft_xla/arrays/struct.Array.html#method.block_until_ready).

This timing includes any time spent waiting for the loader, reading the losses and writing two checkpoints. To see how
much of it the loader caused, compare `batches.wait_time()` before and after the updates. To time repeated calls to
`step` alone, take the batches from the loader and warm up the dispatcher with the same input types before the first
wait. Between the waits, call `step` in a loop and carry each returned training state into the next call. Leave out
logging and checkpointing. The measured time still includes dispatch and the final wait.

## A Second Dispatch Miss After Restoring

The last line of the output reports two dispatch misses and 199 hits for 201 calls. The [dispatch
statistics](../api/ryft_xla/compilation/functions/struct.CompiledFunctionDispatcher.html#method.statistics) count each
call that found a matching specialization as a hit. A miss sends a request to the session's [compilation
cache](../compilation/compilation-cache.md), which can reuse an executable. To see why the second miss happened, install
a miss reporter on the dispatcher with [`with_miss_reporter`][reporter] and print each explanation. The first report
says that no specialization is retained. The second appears right after the restore and names the two step counts of
Adam. It says that the type of each is `i32[][sharding={mesh<['data'=1:auto]>, []}]` now and `i32[]` before.

The program places the model on the mesh, so the types of the weights, the biases and their moments include the mesh
from the start. `optimizer.initialize` creates the two counts itself, without a placement. The checkpointer places every
restored array on the mesh, and the counts then have different types. This difference is enough to change the dispatch
key. To avoid the second miss, place the new state on the mesh as well before the first update. To measure how many
compilations the resumed step caused, read `session.compilation_cache().statistics().compilations` immediately before
and after the call to `train` that repeats update 101. Taking the difference excludes earlier work such as initializing
the optimizer.

## Further Examples

- The [Inkling 2 trainer](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-experiments/src/inkling_2.rs) of the
  repository's experiments runs the same pattern on a large decoder. It validates each batch before donating the state,
  records its seed and precision settings in the checkpoint metadata, and reports how long each step took and whether
  the dispatcher requested a compilation. It is a tool for experiments in the repository.
- [Checkpointing](checkpointing.md) covers what a checkpoint holds, which saves survive and how device arrays are saved.
- The API reference for [`Checkpointer`](../api/ryft_checkpoints/management/struct.Checkpointer.html) and
  [`jit`](../api/ryft_xla/compilation/functions/fn.jit.html) defines the contracts this loop relies on.

[loading]: datasets.md#how-loading-works
[bucketing]: ../api/ryft_xla/compilation/options/struct.CompilationOptions.html#method.with_input_extent_bucketing
[save]: ../api/ryft_checkpoints/management/struct.Checkpointer.html#method.save_checkpointables
[staged-save]: ../api/ryft_checkpoints/management/struct.Checkpointer.html#method.save_staged_async
[load]: ../api/ryft_checkpoints/management/struct.Checkpointer.html#method.load_checkpointables
[reporter]: ../api/ryft_xla/compilation/functions/struct.CompiledFunctionDispatcher.html#method.with_miss_reporter
