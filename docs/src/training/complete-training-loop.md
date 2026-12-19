# A Complete Training Loop

A training run that lasts hours has to do more than repeat an update. It compiles the update once and reuses it, keeps
the device busy while the next mini-batch arrives, saves its state from time to time and resumes from a saved state
without changing the result. This chapter builds such a loop for the two-layer XOR model with XLA, interrupts it and
checks that the first update after resuming matches the update of the uninterrupted run.

It assumes the [XOR tutorial](xor.md), whose model, loss and Adam update it reuses, and
[Checkpointing](checkpointing.md), which saves the model and the optimizer state of an eager run, resumes it and checks
that it ends where an uninterrupted run ends. This chapter does the same for a _compiled_ function, which is traced once
for the types of its inputs and then runs as one XLA executable. [Compiling a Training
Step](../compilation/just-in-time-compilation.md#compiling-a-training-step) compiles the same XOR step, and this chapter
adds the data, the checkpoints and the timing around it.

## Example

The program needs XLA and the checkpoint support of `ryft`, the optimizer crate, and `tempfile` for the directory that
holds the checkpoints. The first build downloads a native library of about 160 MB unless a copy is already cached.

```toml
{{#include ../../generated/training-loop-xla.toml}}
```

The model and the loss are those of the XOR tutorial, except that `Linear` and `Mlp` also derive `PartialEq`, `Eq` and
`Hash`. A compiled function compares the structure of its inputs with those it has compiled for, and [When a Structure
Cannot Be a Key](../compilation/just-in-time-compilation.md#when-a-structure-cannot-be-a-key) shows the error without
these derives.

```rust
{{#include ../../examples/training_loop/xla.rs:imports}}
{{#include ../../examples/xor/model.rs:imports}}

{{#include ../../examples/jit/xor_step.rs:model}}

{{#include ../../examples/xor/model.rs:forward}}

{{#include ../../examples/jit/xor_step.rs:functions}}

{{#include ../../examples/training_loop/xla.rs:step}}

{{#include ../../examples/training_loop/xla.rs:main}}
```

### What You Should See

`cargo run` prints the following lines.

```text
{{#include ../../examples/training_loop/xla_output.txt}}
```

The program also prints one line to standard error, `updates 102..200 took` followed by a duration. The duration differs
from run to run, so it is kept apart from the checked output.

On a DGX Spark with one NVIDIA GB10 and the CUDA 13.4 runtime libraries, the program passed its assertions and printed
a difference of `0` after the resumed update, but its losses and predictions differed from the lines above, for example
a loss of `0.4860` instead of `0.2516` after update 50.

The dataset holds 32 examples near the four corners of the XOR square, moved closer to the origin by up to 35%. The loop
trains on mini-batches of eight and then checks the four exact corners, so the predictions are close to the targets
without matching them as closely as in the XOR tutorial. The program requires each to be within `0.1`.

## How the Loop Works

### One Compiled Step

`train_step` is the update of the XOR tutorial written for the tracers of a compiled function. It takes the training
state and one mini-batch and returns the next training state and the loss. `jit` compiles it on the first call and
reuses the executable for every later call whose inputs have the same types.

The training state is the pair of the model and its Adam state, which together hold 14 arrays: four in the model, four
first moments, four second moments and two step counts. The donation flags mark those 14 arrays as donated and leave the
two arrays of the mini-batch alone, as [Donating the Model and the
State](../compilation/just-in-time-compilation.md#donating-the-model-and-the-state) explains. A donated array can no
longer be read after the call, which the program expresses by passing the state by value.

### Feeding Mini-Batches

Each step reads one mini-batch, and the loop visits the four mini-batches in turn, so update $n$ (counting from 1) uses
mini-batch $(n - 1) \bmod 4$. The mini-batch of an update depends only on the update number, which is what lets a
resumed run continue the data stream exactly where the saved state left it.

```rust
{{#include ../../examples/training_loop/xla.rs:prefetch}}
```

[`Session::place`](../api/ryft_xla/sessions/struct.Session.html#method.place) copies a host structure to the device and
returns arrays that may still be waiting for their copy. The loop places the mini-batch of the next update before it
runs the current one, so the copy and the step can overlap. Ryft has no separate prefetching API. A queue of placed
mini-batches is the prefetcher, and `PREFETCH` bounds how many of them occupy device memory at once. With
`PREFETCH = 2`, one mini-batch is in use and one is on its way. The chapter on
[Buffers and Data Transfers](../arrays/buffers-and-data-transfers.md) explains placement and when a buffer is ready.

Every mini-batch here has the same shape, `[8, 2]` for the inputs and `[8, 1]` for the targets, so one executable serves
all of them. A mini-batch with a different number of examples would be a new input type and a new compilation. For data
that comes in varying sizes,
[`with_input_extent_bucketing`](../api/ryft_xla/compilation/options/struct.CompilationOptions.html#method.with_input_extent_bucketing)
groups extents into a few compiled sizes, and [Dynamic Shapes and Padding](../compilation/dynamic-shapes-and-padding.md)
shows how to pad and mask them.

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

The loop offers the state after every update and lets the policy decide:

```rust
{{#include ../../examples/training_loop/xla.rs:save}}
```

[`Checkpointer::save`](../api/ryft_checkpoints/management/struct.Checkpointer.html#method.save) borrows the state and
returns after the checkpoint is written, with `true` when the policy accepted the update number. The output shows saves
after updates 50, 100, 150 and 200. Because the save has finished reading the arrays when it returns, donating them to
the next step is safe. A background save that keeps a clone of the state works differently. The clone shares the device
buffers, so Ryft skips the donation of those arrays while the save runs, and the next step needs fresh buffers.
[`Checkpointer::save_staged_async`](../api/ryft_checkpoints/management/struct.Checkpointer.html#method.save_staged_async)
copies selected arrays to the host before it returns, so that the next step can donate their buffers again. This program
does not run a background save.

### Resuming and Checking the Next Update

The first run stops after update 101, one update past the latest checkpoint. The program then pretends that the process
died, which leaves nothing but the checkpoint on disk.

```rust
{{#include ../../examples/training_loop/xla.rs:resume}}
```

As in [Checkpointing](checkpointing.md#one-structure-in-one-directory), `parameter_types` gives
[`Checkpointer::load`](../api/ryft_checkpoints/management/struct.Checkpointer.html#method.load) the structure and the
array types to restore. The restored state is the state after update 100, so the next update is 101, and it uses
mini-batch 0 as it did in the first run. The program compares the model parameters after both versions of update 101
element by element. On the CPU they agree to the last bit and the difference prints as `0`. The program allows `1e-6`,
because bitwise reproducibility is what this run showed, not what the API promises on every platform.

A real restart runs the same code in a new process, which opens the directory with `Checkpointer::new` and finds the
step to resume from with `checkpointer.latest()`, as the second half of the Checkpointing program does. The temporary
directory of this program is deleted when the program ends, so use a lasting directory for a real run.

### Timing the Loop

A compiled call can return its outputs before the device has finished computing them. Reading a clock right after the
last call would then measure how quickly the host submitted the work, not how long the work took.

```rust
{{#include ../../examples/training_loop/xla.rs:timing}}
```

[`Session::synchronize`](../api/ryft_xla/sessions/struct.Session.html#method.synchronize) blocks until all work that the
session has submitted is complete, so the elapsed time covers the device work of all 99 updates. In this program the
save after update 200 has already waited for the last step, because it reads the arrays. A loop that ends without
reading anything depends on `synchronize`. To wait for particular arrays instead of the whole session, use
[`Array::block_until_ready`](../api/ryft_xla/arrays/struct.Array.html#method.block_until_ready). The measured time also
includes the loss readings and the two saves in that range. For a measurement of the step alone, time a stretch of
updates that reads nothing.

## A Second Compilation After Restoring

The last line of the output reports two compilations for 201 calls, where the uninterrupted loop needs one. The
[dispatch statistics](../api/ryft_xla/compilation/functions/struct.CompiledFunctionDispatcher.html#method.statistics)
count each call that found a compiled step as a hit and each call that had to compile as a miss. To see why the second
miss happened, install a miss reporter on the dispatcher with
[`with_miss_reporter`](../api/ryft_xla/compilation/functions/struct.CompiledFunctionDispatcher.html#method.with_miss_reporter)
and print each explanation. The first report says that no step was compiled yet. The second appears right after the
restore and names all 14 arrays of the training state. For the hidden weights it says that the type is
`f32[2, 4][sharding={mesh<[]>, [{}, {}]}]` now and `f32[2, 4]` before.

The arrays that the checkpointer restores carry their placement on the mesh in their types, while the arrays that the
program placed itself and the outputs of the compiled step do not. The dispatcher keys compiled steps by input types, so
the restored state needs its own executable. The results are unaffected, as the comparison of update 101 shows, and the
cost in this program is one extra compilation.

## Further Examples

- The [Inkling 2 trainer](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-experiments/src/inkling_2.rs) of the
  repository's experiments runs the same pattern on a large decoder. It validates each batch before donating the state,
  records its seed and precision settings in the checkpoint metadata, and reports whether each step compiled and how
  long it took. It is a repository tool, not part of the public API.
- [Checkpointing](checkpointing.md) covers what a checkpoint holds, which saves survive and how device arrays are saved.
- The API reference for [`Checkpointer`](../api/ryft_checkpoints/management/struct.Checkpointer.html) and
  [`jit`](../api/ryft_xla/compilation/functions/fn.jit.html) defines the contracts this loop relies on.
