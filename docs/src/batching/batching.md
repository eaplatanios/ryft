# Batching

A training step usually needs one gradient for the whole batch, the gradient of the mean loss. You may also want to clip
or weight each example's gradient separately. Which examples would increase a particular weight, and which would
decrease it?

This chapter computes the four gradients of the [XOR model](../training/xor.md) with one call to
[`batch`](../api/ryft/fn.batch.html) and averages them over a named batch axis. It checks each gradient against a loop
over the examples and checks their mean against the gradient of the full batch.

It assumes you have read [Training a Network on XOR](../training/xor.md), whose `Linear`, `Mlp`, `loss` and
`xor_problem` the program reuses unchanged. The [Quickstart](../getting-started/quickstart.md) introduces `batch` with a
single weights array. Here you will choose an axis for every input and output, replicate a model with four parameter
arrays, and name the batch axis so that the function can reduce across it.

## Example

Pick the backend you want to run. Each choice has its own dependency entries and a complete program for `src/main.rs`.
The model and the batched function are the same on both backends.

<div class="tabs" data-tabs-key="backend">

### Reference

The only dependency is `ryft`, and `default-features = false` runs the example without XLA.

```toml
{{#include ../../generated/batching-per-example-gradients.toml}}
```

```rust
{{#include ../../examples/batching/reference.rs:imports}}

{{#include ../../examples/xor/model.rs:model}}

{{#include ../../examples/batching/reference.rs:assert_close}}

{{#include ../../examples/batching/reference.rs:main}}
```

### XLA

Add `features = ["xla"]` to the `ryft` dependency. The first build downloads a native library of about 160 MB unless a
copy is already cached.

```toml
{{#include ../../generated/batching-per-example-gradients-xla.toml}}
```

The program adds one import and replaces `main`. [What Changes with XLA](#what-changes-with-xla) explains the
differences.

```rust
{{#include ../../examples/batching/xla.rs:imports}}
{{#include ../../examples/batching/reference.rs:imports}}

{{#include ../../examples/xor/model.rs:model}}

{{#include ../../examples/batching/reference.rs:assert_close}}

{{#include ../../examples/batching/xla.rs:main}}
```

</div>

### What You Should See

Run `cargo run` on either backend. Look for the extra axis in `per example` and compare the signs of the four gradients.
Which way will the first weight move under gradient descent on the full batch?

```text
{{#include ../../examples/batching/reference_output.txt}}
```

The first three lines are the types of `hidden.weights` and its two gradients. A leading axis of extent 4 indexes one
`[2, 4]` gradient per example. The last two lines follow the first weight, `hidden.weights[0][0]`. Two gradients are
negative, so a step on either of those examples alone would increase the weight. The other two would decrease it. The
mean is positive, so the full batch would decrease the weight. The value 0.2016 matches the gradient in the [first Adam
update](../training/xor.md#the-first-adam-update) of the XOR tutorial.

## How Batching Works

### Choosing an Axis for Each Input

The second argument of `batch` is the input, `(model, inputs, targets)`. The third gives a _batch axis_ for each of its
_leaves_, the arrays in that structure. [`BatchAxis::new(0)`](../api/ryft/struct.BatchAxis.html#method.new) marks axis 0
of `inputs` and `targets` as the axis that indexes the batch items, so batch item $i$ sees row $i$ of each.
[`BatchAxis::replicated()`](../api/ryft/struct.BatchAxis.html#method.replicated) passes a leaf unchanged to every batch
item. One `BatchAxis` stands for every leaf below it, so the single replicated axis covers all four parameter arrays of
the model. Ryft infers the number of batch items, four, from the mapped leaves.

| Leaf | Batch axis | Packed shape | Shape inside the function |
|---|---|---|---|
| `model.hidden.weights` | replicated | `[2, 4]` | `[2, 4]` |
| `model.hidden.bias` | replicated | `[4]` | `[4]` |
| `model.output.weights` | replicated | `[4, 1]` | `[4, 1]` |
| `model.output.bias` | replicated | `[1]` | `[1]` |
| `inputs` | `BatchAxis::new(0)` | `[4, 2]` | `[2]` |
| `targets` | `BatchAxis::new(0)` | `[4, 1]` | `[1]` |

### Writing the Function for One Example

The closure is written for a single batch item. Its `input` has shape `[2]`, one row of the inputs, and `loss` expects
a matrix with one row per example, so `expand_dimensions(0)` turns the row into a `[1, 2]` matrix. The rest is the
gradient call of the XOR tutorial applied to one example.

Ryft calls the closure once, not four times. `batch` is a _transform_, which runs a function so that it computes
something other than its ordinary result. The arguments of the closure are _tracers_, values that stand in for arrays
and pass each operation to the batching transform. The transform rewrites every operation so that it acts on all four
batch items at once, and it keeps track of which leaves are mapped and which are replicated. The differentiation inside
the closure runs on top of the batching transform, so each operation of the backward pass is batched as well.
[Transforms and Programs](../concepts/transforms-and-programs.md) shows how transforms stack like this.

### Choosing an Axis for Each Output

The fourth argument of `batch` gives a batch axis for each leaf of the output, `(gradient, mean)`. `BatchAxis::new(0)`
stacks the per-example gradients along a new leading axis, which turns the `[2, 4]` gradient of `hidden.weights` into
the `[4, 2, 4]` array that the program prints. A positive axis other than 0 places that new axis elsewhere, and `-1`
places it last. `BatchAxis::replicated()` asks for one value shared by all batch items, which is what the mean is.

### Naming the Axis

The last argument is a [`BatchAxisSpecification`](../api/ryft/struct.BatchAxisSpecification.html). Passing `None`
instead leaves the axis anonymous. `BatchAxisSpecification::named("examples")` gives it a name, and operations inside
the function can then refer to the batch axis by that name.
[`parallel_reduce`](../api/ryft/trait.ParallelReduce.html#tymethod.parallel_reduce) is one of those operations. It
combines the values of all batch items, and with `ReductionKind::Mean` every batch item receives the mean of the four
gradients. `try_map_parameters` applies it to each of the four gradient arrays.

The XOR loss is the mean of the four per-example losses $\ell_i$. Differentiating the sum gives the sum of the
gradients, so averaging the four gradients gives the full-batch gradient.

$$
\nabla L = \nabla \frac{1}{4} \sum_{i=1}^{4} \ell_i = \frac{1}{4} \sum_{i=1}^{4} \nabla \ell_i .
$$

For `hidden.weights[0][0]`, the four printed values $-0.7222$, $0.8038$, $-0.0907$ and $0.8155$ sum to $0.8064$.
Dividing by four gives $0.2016$, the value on the last line.

A name that no enclosing `batch` binds is an error. Change `"examples"` to `"example"` in the call to `parallel_reduce`,
and `batch` returns `Error: Axis(UnboundAxisName { name: "example" })`. Restore `"examples"` to match the name passed to
`BatchAxisSpecification::named`.

### Checking Against a Loop

The loop computes the gradient of each example separately. `slice_axis(0, example, example + 1, 1)` takes row `example`
of the inputs and the targets as one-row matrices, so `loss` receives the same shapes as inside the batched function.
`index_axis(0, example, false)` takes the matching gradient out of each per-example array and removes the batch axis.
`assert_close` then compares every element of the two gradients and allows a difference of `1e-6`. After the loop, the
program computes the gradient of the loss over all four examples and compares it with the mean in the same way.

## Replicating the Weights

Only the data should be mapped. Replace the input axes `(BatchAxis::replicated(), BatchAxis::new(0), BatchAxis::new(0))`
with a single `BatchAxis::new(0)`, which maps every leaf of the input, including the model. `batch` then returns

```text
Error: MismatchedBatchSizes { expected: 2, actual: 4 }
```

Axis 0 of `model.hidden.weights` has two entries and axis 0 of `model.hidden.bias` has four, so there is no single
number of batch items. Even if the extents agreed, each batch item would receive a slice of every parameter array.
Restore the original input axes to give every example the whole model.

Requesting the wrong output axis fails as well. Replace the output axes with a single `BatchAxis::replicated()`, and
`batch` returns `Error: MismatchedOutputAxes { expected: BatchAxis(None), actual: BatchAxis(Some(Axis(0))) }`. The
gradient has a mapped axis, so requesting a replicated result fails even if all the gradients happen to be equal. Ryft
checks the axes without comparing the values.

Restore the original output axes to keep the per-example gradients. To get one shared value, reduce the mapped values
inside the function with `parallel_reduce` as the program does for the mean. If you batch a recorded program directly,
[you can also keep the axes chosen by its batching rules](batching-rules-and-limits.md#changing-the-output-axes-policy).

## What Changes with XLA

The [XLA program](#xla) differs from the reference one in three places.

- `Session::new()?` creates a session, which connects the program to the devices that XLA can run on, and
  `session.place` copies the model, the inputs and the targets to a device in one call.
- `batch` runs eagerly, so each batched operation runs on the device as the closure reaches it. The batched call itself
  is unchanged.
- The device arrays are copied to the host with `copy_to_host` before `assert_close` compares them and before the
  program prints their elements. Reading a value on the host waits for the device to finish computing it.

## Further Examples

- [Batching Rules and Limits](batching-rules-and-limits.md) batches control flow and explains which axes and effects
  `batch` rejects.
- [Nested Differentiation and Other Transforms](../differentiation/nested-differentiation-and-other-transforms.md)
  checks a higher derivative and shows which transforms still apply across an XLA compilation boundary.
- [Tracing a Batched Function][tracing-batched] in the `ryft-core` README prints the program of a batched function and
  shows how the batching rule moves the axis of a sum.
- The API reference for [`batch`](../api/ryft/fn.batch.html) and [`BatchingError`](../api/ryft/enum.BatchingError.html)
  defines how input and output axes are broadcast and every error that `batch` can return.

[tracing-batched]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md#tracing-a-batched-function
