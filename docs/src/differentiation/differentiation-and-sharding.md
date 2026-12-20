# Differentiation and Sharding

When samples are split across devices and the weights are shared, each device can compute the gradient of its own
samples. How does it get the gradient of the shared weights? This chapter differentiates a quadratic loss on the four
CPU devices that the XLA CPU plugin creates by default. You will read where each gradient is placed, look for the
collective that sums contributions to the gradient of the weights, and keep the loss unreduced to omit a collective.

You should know [`differentiate_at`](../api/ryft/fn.differentiate_at.html), as [Differentiation](differentiation.md)
introduces it, and the mesh, sharding and `shard_map` concepts of
[Meshes and Sharded Arrays](../sharding/meshes-and-sharded-arrays.md) and
[Manual Parallelism with `shard_map`](../sharding/manual-parallelism-with-shard-map.md). The chapter applies to the
XLA backend only, and all of its programs run on those four devices.

## Example

The loss is the sum of the squared predictions of a linear model,

$$
L(w, S) = \sum_{i=1}^{8} (s_i \cdot w)^2,
$$

where $S$ is a matrix of shape `[8, 2]` whose rows $s_i$ are the samples and $w$ holds two weights. Its gradients are
$\partial L / \partial s_i = 2 (s_i \cdot w) \, w$ for each sample and
$\partial L / \partial w = 2 \sum_i (s_i \cdot w) \, s_i$ for the weights. The first involves one sample only, while the
second adds a term for every sample.

The program splits the samples by rows over a mesh with one explicit axis `x`, replicates the weights and compiles
each gradient. It uses `print_shards` from [Meshes and Sharded Arrays](../sharding/meshes-and-sharded-arrays.md):

```toml
{{#include ../../generated/sharding-gradients.toml}}
```

```rust
{{#include ../../examples/sharding/gradients.rs:imports}}

{{#include ../../examples/sharding/gradients.rs:loss}}

{{#include ../../examples/sharding/meshes.rs:print_shards}}

{{#include ../../examples/sharding/gradients.rs:compile_gradient}}

{{#include ../../examples/sharding/gradients.rs:main}}
```

Compare the two `all-reduce` lines and the shapes on device 0. Each device holds two rows of the gradient of the samples
but both elements of the gradient of the weights.

```text
{{#include ../../examples/sharding/gradients_output.txt}}
```

## How Gradients Are Placed

### A Partitioned Input

The samples are _partitioned_, which means that each device holds two of the eight rows and no other device holds them.
The gradient with respect to the samples has the type of the samples, `f32[8, 2]` split over `x`, and each device holds
the gradient of its own rows. For example, device 0 holds the rows $(-2, -1)$ and $(0, 1)$, whose predictions are $-2$
and $1$, so its device shard is $2 \cdot (-2) \cdot (0.5, 1) = (-2, -4)$ followed by $(1, 2)$. Each device can compute
its shard from data that it already has, so this formula needs no communication.

### A Replicated Input

The weights are replicated, and so is their gradient. Every device holds the full gradient $(14, 30)$, but each device
can only compute the terms of its own two samples. The four partial sums have to be added across the devices.

### Finding the Communication

`compile_gradient` stages and compiles each gradient with
[`StagedFunction::stage`](../api/ryft_xla/compilation/functions/struct.StagedFunction.html#method.stage) and
[`Session::compile_staged_function`](../api/ryft_xla/sessions/struct.Session.html#method.compile_staged_function). XLA
then partitions the program over the devices and adds the collectives that the shardings require. An _all-reduce_
combines values across a group of devices and gives every device in the group the result. Here the reduction is a sum.

`has_all_reduce` searches the bytes returned by
[`CompiledProgram::optimized`](../api/ryft_xla/compilation/programs/struct.CompiledProgram.html#method.optimized) for
`all-reduce`. On the CPU plugin it finds the name for the gradient of the weights only, as the formulas suggest. Treat
this as a clue. The search neither parses the instructions nor rules out other communication, and another plugin can use
a different program format.

The checks compute the same gradients on the host with the `Array` of the reference backend, and the assertions compare
them element by element.

## Gradients Through `shard_map`

Inside a `shard_map`, you write the collectives yourself, and differentiation adds the collectives of the gradient to
the program before XLA sees it. The next program computes the same loss with a `shard_map` over a manual axis `x`. Each
device computes the loss of its own two samples. The program either sums these losses across devices with
`parallel_reduce`, which makes the result replicated, or keeps the loss _unreduced_ along `x`. In this example the
reduction is a sum, so the unreduced value consists of one partial sum per device.

[`CompiledFunction::gradient`](../api/ryft_xla/compilation/functions/struct.CompiledFunction.html#method.gradient)
derives a new program for both gradients from the staged program that the compiled loss retains. The example counts
occurrences of `stablehlo.all_reduce` in the StableHLO that
[`Session::export_staged_function`](../api/ryft_xla/sessions/struct.Session.html#method.export_staged_function) exports
for the loss and its gradients.

```toml
{{#include ../../generated/sharding-shard-map-gradients.toml}}
```

```rust
{{#include ../../examples/sharding/shard_map_gradients.rs:imports}}

{{#include ../../examples/sharding/gradients.rs:loss}}

{{#include ../../examples/sharding/shard_map_gradients.rs:main}}
```

Compare the two `all_reduce` counts in each block. Keeping the loss unreduced removes one collective from the loss
program. Why does the gradient program still have one?

```text
{{#include ../../examples/sharding/shard_map_gradients_output.txt}}
```

### Collectives in the Lowered Program

With the replicated loss, the loss program has one all-reduce, the `parallel_reduce` of the body. The gradient program
also has one. It sums the `f32[2]` gradient of the weights over the four devices. The weights enter the body as an
invariant value, the same on every device, and their uses inside the body vary along `x`. Differentiation turns that
change of variation into a sum over `x` in the gradient, as the formula for $\partial L / \partial w$ requires. The
gradient of the samples stays split over `x` without a collective, as in the first program.

### Unreduced Values

The output sharding `partial` marks the axis `x` as unreduced. Each device calls
[`parallel_cast`](../api/ryft/trait.ParallelCast.html) on its local loss and returns it without a collective. The four
partial sums are 5, 1.25, 10.25 and 2. In this program only
[`Array::copy_to_host`](../api/ryft_xla/arrays/struct.Array.html#method.copy_to_host) needs the total. It adds the four
values to get 18.5, the same loss as in the replicated case.

The gradient program still needs to sum the contributions to the gradient of the replicated weights. Reverse mode starts
from a weight of 1 on the loss, its _cotangent_ as [Differentiation](differentiation.md#derivatives-in-one-direction)
calls it. Each local contribution enters the sum with coefficient 1, so the cotangent is 1 everywhere along `x`. Seeding
it needs no communication.

[`Sharding::cotangent`](../api/ryft/struct.Sharding.html#method.cotangent) swaps the unreduced and the _reduced_ axes of
a sharding. A reduced value is the same along its reduced axes, and its cotangent is unreduced along those axes. Only
sums have this duality, so `cotangent` returns an error for a sharding whose
[`UnreducedKind`](../api/ryft/enum.UnreducedKind.html) is `Max` or `Min`.

## Further Examples

- [Multiple Processes](../sharding/multiple-processes.md) runs a `shard_map` with a collective whose devices belong
  to two processes.
- The [`Sharding`](../api/ryft/struct.Sharding.html) reference defines unreduced, reduced and varying axes, and
  [`ParallelCastTarget`](../api/ryft/enum.ParallelCastTarget.html) lists the transitions between them and their
  adjoints.
- [Just-In-Time Compilation](../compilation/just-in-time-compilation.md) compiles a complete training step, with its
  gradient, on one device.
