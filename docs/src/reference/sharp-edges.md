# Sharp Edges

This page lists surprises that Ryft users run into, such as mistakes that run without an error and errors whose message
or location does not point at the cause. Each entry gives the symptom, its cause and the fix, and names the chapter
whose checked program shows it. Read the entries of the area you are working in, or search the page for the message you
see.

## Arrays and Operators

### An Operator Panics Where a Function Returns an Error

`x + y` on two built-in arrays whose shapes do not broadcast exits with code 101 and the panic message ``failed to
broadcast shape `[3]` to shape `[2]` ``, and the reported location is inside `ryft-core` rather than on your line. An
operator has to return an array, so it has nowhere to put an error. Use the fallible form, `x.add(&y)?`, wherever shapes
come from data, and run with `RUST_BACKTRACE=1` to find the operator that panicked. Inside `trace` the same operator
records the error instead and `trace` returns it, while inside `differentiate_at` it panics as well. [Errors and
Operators](../concepts/errors-and-operators.md#where-an-invalid-operator-fails) shows all three.

### A Rust Number Takes the Data Type of the Array

Adding `0.7` to an `I32` array leaves it unchanged. A Rust number in arithmetic is converted to the data type of the
array first, so 0.7 becomes the integer 0, and nothing is promoted:

```rust
{{#include ../../examples/jax/scalars.rs:main}}
```

```text
{{#include ../../examples/jax/scalars_output.txt}}
```

To compute in another data type, add an array of that type, which promotes the integers as the last line shows, or
convert the array with `convert_element_type`. [Creating
Arrays](../arrays/creating-arrays.md#rust-numbers-in-arithmetic) shows the same conversion.

### Narrow Floating Point Types Do Not Promote

Adding an `F32` array to an `F8E4M3FN` array fails. The reference backend reports ``cannot promote types `f32` and
`f8e4m3fn` to a common type``, and XLA reports only `` `add` input types are not broadcast-compatible ``, which looks
like a shape problem but is not one. The 4-bit, 6-bit and 8-bit floating point types take part in no promotion. Convert
one input explicitly with `convert_element_type`. [Creating
Arrays](../arrays/creating-arrays.md#data-types-that-do-not-promote) shows both messages and the conversion.

## Random Numbers

### A Reused State Repeats Its Samples

Two layers initialized from the same state receive the same weights, `[0.5521919, 1.7816848]`, and nothing fails. A draw
borrows its state and returns the advanced state with the samples, and Ryft does not track which states a program has
used. A discarded state, `let (_, samples) = ...`, followed by another draw from the same value is the sign of it.
Unless you mean to repeat its numbers, use every state for exactly one draw or one split. Pass the returned state to the
next draw, or split a fresh state once per consumer with `split_rng_key`, and do not split a state that a draw has
already used, because the split starts from the same key and counter as that draw. [Random
Numbers](../operations/random-numbers.md#reusing-a-state-by-mistake) shows the repeated weights and the fix.

### Dropout Without a State Repeats Its Mask

On the backends that Ryft provides, `dropout` called with `None` instead of a state draws its mask from a fixed state,
so it drops the same elements in every call and at every training step. Pass a state, and the advanced state that
`dropout` returns, whenever each call needs a fresh mask. [Random
Numbers](../operations/random-numbers.md#building-a-dropout-mask) checks that two calls without a state agree.

## Differentiation

### `select` Computes Both Branches and Can Give a NaN Gradient

`select` of $\sqrt{x}$ for $x > 1$ and a tangent line elsewhere has the value `[-1.5, 2.0]` at $x = (-4, 4)$, but the
gradient `[NaN, 0.25]`. `select` computes both inputs, and reverse mode sends a zero cotangent into the branch it
discarded, which multiplies that zero by the derivative of $\sqrt{x}$ at $-4$, a NaN. Guard the input of the undefined
operation, here by replacing every $x \le 1$ with 1 before the square root, and the gradient becomes `[0.5, 0.25]`.
[Control Flow](../operations/control-flow.md) shows the guard, and [Custom
Derivatives](../differentiation/custom-derivatives.md) shows the same NaN in `softplus` at 100 and a custom rule that
avoids it.

### A `condition` Branch That Ignores Its Input Fails to Differentiate

The same function written with `condition` differentiates correctly, but not when one branch returns a value that does
not depend on its input. With `x.zero_like()` as the false branch, the eager gradient on the reference backend fails
with a `MalformedProgram` error which says that linearization produced a known tangent output. The XLA backend has not
been checked for it, and no workaround has been checked. [Control
Flow](../operations/control-flow.md#one-branch-with-condition) describes the failure.

### Reverse Mode Does Not Pass Through a Traced `while`

The gradient of a function that runs `r#while` fails inside `trace` or `jit` with `` `while` does not support
transposition ``, although the same function differentiates eagerly. A traced loop has no iteration count to run
backward over. Give the loop `WhileOptions::new().with_iteration_bound(20)`, which stages it as a `scan` that reverse
mode can pass through, and choose a bound that the expected inputs never reach, because the loop stops there even if its
condition still holds. [Control Flow](../operations/control-flow.md#reverse-mode-in-a-traced-loop) shows both.

### A Gradient Needs a Rank-0 Output

`gradient` of a function that returns a vector fails with `gradient output must be a rank-0 scalar but got f32[3]`. A
gradient has one weight for one output value. Use `vjp` with a weight shaped like the output, or `jvp` for a direction
of the input. Summing the output first gives the gradient of a different function.
[Differentiation](../differentiation/differentiation.md#when-the-output-is-not-a-scalar) shows the error.

### A Composite with Only Reverse Mode Rules Rejects Forward Mode

`jvp` of a composite built with `with_vjp` alone fails with ``cannot apply forward mode differentiation to a `composite`
call that has only reverse mode rules``. Ryft could differentiate the closure instead, but that derivative might
contradict the backward rule you wrote. Add a forward mode rule with `with_jvp`, or allow the closure's own derivative
with `with_jvp_from_primal`. [Custom
Derivatives](../differentiation/custom-derivatives.md#forward-mode-needs-a-jvp-rule) shows the error and both remedies.

### Differentiating Through a Compiled Call Needs `differentiate_in_parent_at`

A gradient whose closure calls a compiled function with `call` does not compile, and rustc reports `error[E0271]: type
mismatch resolving` with `DifferentiationTracer` and `ProjectedContext`. The tracers of `differentiate_at` belong to a
differentiation context, and `call` accepts only values whose context is a view of a richer one, such as the tracers of
`differentiate_in_parent_at`. Use `differentiate_in_parent_at`, which offers the same derivatives without captures or
auxiliary output. [Nested Differentiation and Other
Transforms](../differentiation/nested-differentiation-and-other-transforms.md#across-an-xla-compilation-boundary) shows
the failing call and the fix.

### A Misspelled Name in a Policy Saves Nothing Extra

A rematerialization policy that names a tag that does not exist is not an error. The policy then saves only the inputs,
the gradient stays correct, and the only symptom is more recomputation. The following program lists what
`SaveOnlyTheseNames` saves for the tag `hidden` of the layer in
[Rematerialization](../differentiation/rematerialization.md) and for the misspelling `hiden`:

```rust
{{#include ../../examples/sharp_edges/misspelled_name.rs:main}}
```

```text
{{#include ../../examples/sharp_edges/misspelled_name_output.txt}}
```

The misspelled policy saves exactly what `NothingSavable` saves, which the assertion checks. Check a policy with
`saved_residuals` whenever you change the names in a model or in a policy.

### A Pure Fallback Never Runs the Kernel

A derivative of a kernel call that has a pure fallback prints the right values, yet contains no `kernel_call` at all.
Ryft differentiates the fallback, an ordinary program with the same inputs and outputs, in place of the kernel. A test
that differentiates such a call therefore says nothing about the compiled kernel, so check the kernel with an ordinary
call as well. [Using Kernels in Programs](../kernels/using-kernels-in-programs.md#derivative-rules-and-pure-fallbacks)
shows the derivative program.

## Batching

### A Batched Condition with an Effect Is Rejected

`batch` over a function whose `condition` prints in one branch, with a predicate that differs between batch items, fails
with ``cannot batch a `condition` with a batch-varying predicate and branches that have effects or deferred work``. A
batched condition runs both branches for every batch item, so the print would fire for items that did not take that
branch. Move the effect out of the branches, for example by printing after the condition. [Batching Rules and
Limits](../batching/batching-rules-and-limits.md#rejected-effects) shows the error.

## Compilation

### A Dispatcher Created in a Loop Never Reuses Its Versions

`jit` returns a dispatcher that keeps the versions it compiled. A dispatcher created inside a loop starts empty at every
iteration, so every call traces and lowers the function again. The session's compilation cache still finds the
executable, which hides the cost from the XLA compilation count:

```rust
{{#include ../../examples/sharp_edges/dispatcher_in_loop.rs:main}}
```

```text
{{#include ../../examples/sharp_edges/dispatcher_in_loop_output.txt}}
```

Create the dispatcher once, before the loop, and keep it as long as you call the function. [Just-In-Time
Compilation](../compilation/just-in-time-compilation.md#dispatch-misses-and-xla-compilations) explains the two counts.

### A Model Passed to `jit` Needs `Eq` and `Hash`

Passing a model that derives only `Clone` and `Parameterized` to `jit` fails to compile with ``the trait bound
`Mlp<Placeholder>: Eq` is not satisfied`` and the same for `Hash`. `jit` uses the structure of its input, the model with
each leaf replaced by a `Placeholder`, as part of its cache key. Derive `PartialEq`, `Eq` and `Hash` on every structure
that you pass to `jit`. [Just-In-Time
Compilation](../compilation/just-in-time-compilation.md#when-a-structure-cannot-be-a-key) shows the error and the
derives.

### An Eager Call on a Model Trained by a Compiled Step Fails

After the compiled XOR training step of Just-In-Time Compilation, calling `model.forward(&inputs)` eagerly on the
trained model fails with a `mesh mismatch` error that names two meshes, one with a `device` axis and one without axes.
Compiling the forward pass for the mesh of the step, as the program's `predict` function does, runs. [Just-In-Time
Compilation](../compilation/just-in-time-compilation.md#logging-outside-the-compiled-function) describes the failure.

### A Compiled Function Accepts Only Its Shapes

An executable compiled ahead of time for three samples fails on four with ``runtime input type `f32[4]` does not refine
declared type `f32[3]` ``. A traced program replayed with four samples fails as well, with `encountered input type
f32[4] which is incompatible with the region's declared type f32[3]`. A program records the types of its inputs. Compile
one function per shape, use `jit`, which compiles a version per input type, or pad the inputs. [Staging and
Ahead-of-Time Compilation](../compilation/staging-and-ahead-of-time-compilation.md#calling-with-another-shape) and
[Transforms and Programs](../concepts/transforms-and-programs.md#replaying-a-program) show the two errors, and [Dynamic
Shapes and Padding](../compilation/dynamic-shapes-and-padding.md) shows padding and bucketing.

### Restored Arrays Compile the Step Again

A training loop that resumes from a checkpoint reports `compiled 2 times, reused 199 times` rather than one compilation.
The arrays that the checkpointer restores carry their placement on the mesh in their types, while the arrays that the
program placed itself and the outputs of the compiled step do not, so the first step after the restore misses. The
results are unaffected, and in that program the cost is one extra compilation. [A Complete Training
Loop](../training/complete-training-loop.md#a-second-compilation-after-restoring) shows the miss.

## Training

### `Masked` Applies Raw Gradients to the Other Leaves

`Masked` around Adam with a mask that selects only `x` gives the update `[0.1000, -4.0000]`. `Masked` transforms the
selected leaves and passes the updates of the others through unchanged, and at the start of a step those are the raw
gradients. Applying them moves `y` away from the target, and nothing reports an error. To train only some leaves, use
`Partition::selective`, or put `Masked::freeze` last in the chain.
[Optimizers](../training/optimizers.md#train-only-some-leaves) shows both updates.

### Restoring Only the Model Changes the Next Steps

Training resumed from a checkpoint that holds only the model runs without an error but ends at a different point. The
optimizer state starts again from zero, so the next step is a first Adam update of the full learning rate, and a random
state seeded again repeats targets that the run already drew. The following program continues the training of
[Checkpointing](../training/checkpointing.md), with the `TrainingState` and `train_step` of that chapter, from a saved
point with both states reset:

```rust
{{#include ../../examples/sharp_edges/model_only_restore.rs:main}}
```

```text
{{#include ../../examples/sharp_edges/model_only_restore_output.txt}}
```

Save everything the next step reads, the model, the optimizer state and the random state, in one structure.
[Checkpointing](../training/checkpointing.md#everything-the-next-step-reads) does that and resumes to the same point as
the uninterrupted run.

## Sharding

### A Replicated Output Differs Across Devices

A `shard_map` that returns a value computed from local data through a replicated output sharding fails before anything
runs with ``ShardMapError::OutputVaryingAlongUntiledManualAxis`` and the message ``body output #0 varies along active
manual axis `x`, which its output sharding does not tile``. A replicated output must be the same on every device. Reduce
the value with a collective such as `parallel_reduce` if it is one value for the whole mesh, or declare an output
sharding that splits a dimension over the axis if each device holds a piece. [Manual Parallelism with
`shard_map`](../sharding/manual-parallelism-with-shard-map.md#an-output-that-differs-across-devices) shows the error and
describes both fixes.
