# Ryft for JAX Users

This page is for readers who know JAX. It maps the JAX functions and libraries you use to the Ryft functions that do the
same job, says in one sentence what differs, and links to the chapter that teaches each one. The second half lists the
differences that most often surprise a JAX user. The page assumes that you have read the [Quickstart](quickstart.md).

Ryft is a Rust library. There is no Python and no global configuration such as `jax.config`, and errors are values
rather than exceptions. You write a function over generic array arguments, and a transform calls it with values that
record or differentiate its operations, as the [Introduction](../index.md) shows. Where Ryft has only a partial
equivalent of a JAX tool, the mapping below says so.

## The Same Program in JAX and Ryft

The Quickstart draws weights from a random key, differentiates the squared error of a linear model on one example and
batches it over four examples. With the data of the Quickstart in `first`, `features` and `targets`, the same steps in
JAX read as follows. This Python program is for comparison only, and the guide does not run it:

```python
import jax
import jax.numpy as jnp


def squared_error(weights, example):
    features, target = example
    error = jnp.dot(weights, features) - target
    return error * error


keys = jax.random.split(jax.random.key(42), 2)
weights = jax.random.normal(keys[0], (3,))
loss, gradient = jax.value_and_grad(squared_error)(weights, first)
losses = jax.vmap(squared_error, in_axes=(None, 0))(weights, (features, targets))
```

The Ryft program of the [Quickstart](quickstart.md#example) takes the same three steps. It splits a seeded state into
two states, draws weights from the first one and checks that a clone reproduces the weights.

```rust
{{#include ../../examples/quickstart/reference.rs:random}}
```

`differentiate_at` names the value to differentiate, and `with_captures` passes the example without differentiating it,
where JAX differentiates the first argument by default. Every step returns a `Result`, which `?` passes on:

```rust
{{#include ../../examples/quickstart/reference.rs:gradient}}
```

`batch` takes the input axes, the output axis and an optional axis name as required arguments. `BatchAxis::replicated()`
plays the role of `None` in `in_axes`:

```rust
{{#include ../../examples/quickstart/reference.rs:batch}}
```

## Where Each JAX Tool Lives

Each entry names the JAX tool, the Ryft function or type that does its job, what differs and the chapter to read.

### Transforms

- `jax.grad` is [`differentiate_at`](../api/ryft/fn.differentiate_at.html) followed by
  [`gradient`](../api/ryft/struct.DifferentiationBuilder.html#method.gradient). Only the active input given to
  `differentiate_at` is differentiated, and other inputs are captures rather than positions excluded by `argnums`. See
  [Differentiation](../differentiation/differentiation.md).
- `jax.value_and_grad` is
  [`value_and_gradient`](../api/ryft/struct.DifferentiationBuilder.html#method.value_and_gradient), and `has_aux=True`
  is a call to [`with_auxiliary_output`](../api/ryft/struct.DifferentiationBuilder.html#method.with_auxiliary_output)
  before it. Rust needs the type of the auxiliary output named in the closure.
- `jax.jvp`, `jax.linearize` and `jax.vjp` are [`jvp`](../api/ryft/struct.DifferentiationBuilder.html#method.jvp),
  [`linearize`](../api/ryft/struct.DifferentiationBuilder.html#method.linearize) and
  [`vjp`](../api/ryft/struct.DifferentiationBuilder.html#method.vjp) on the same builder. The point comes from
  `differentiate_at`, and the [`Pullback`](../api/ryft/struct.Pullback.html) that `vjp` returns can give its zero
  cotangents as structural zeros instead of arrays.
- `jax.jacfwd`, `jax.jacrev` and `jax.hessian` are
  [`jacobian_forward`](../api/ryft/struct.DifferentiationBuilder.html#method.jacobian_forward),
  [`jacobian_reverse`](../api/ryft/struct.DifferentiationBuilder.html#method.jacobian_reverse) and
  [`hessian`](../api/ryft/struct.DifferentiationBuilder.html#method.hessian). The result is a
  [`Jacobian`](../api/ryft/struct.Jacobian.html) with one block per output leaf and input leaf, or a
  [`Hessian`](../api/ryft/struct.Hessian.html) with one block per output leaf and pair of input leaves, read by
  parameter path. See [Jacobians and Hessians](../differentiation/jacobians-and-hessians.md).
- `jax.lax.stop_gradient` is [`stop_gradient`](../api/ryft/trait.StopGradient.html). A stopped input still receives a
  zero gradient, while a capture receives none.
- `jax.vmap` is [`batch`](../api/ryft/fn.batch.html), whose axes form a structure that mirrors the input, as `in_axes`
  does. One [`BatchAxis`](../api/ryft/struct.BatchAxis.html) stands for every leaf below it. The output axes are
  required, and Ryft never reduces a mapped output for you. See [Batching](../batching/batching.md).
- `jax.make_jaxpr` is [`trace`](../api/ryft/fn.trace.html), which returns a program that you can print and replay. See
  [Transforms and Programs](../concepts/transforms-and-programs.md).
- `jax.custom_jvp` and `jax.custom_vjp` are [`composite`](../api/ryft/fn.composite.html) with
  [`with_jvp`](../api/ryft/struct.Composite.html#method.with_jvp) or `with_vjp`. As in JAX, a function with only reverse
  mode rules rejects forward mode. See [Custom Derivatives](../differentiation/custom-derivatives.md).
- `jax.checkpoint` with a policy, `checkpoint_name` and `print_saved_residuals` are
  [`rematerialize`](../api/ryft/fn.rematerialize.html) with `with_policy`, [`tag`](../api/ryft/trait.Tag.html) and
  [`saved_residuals`](../api/ryft/fn.saved_residuals.html). The built-in policies
  [`NothingSavable`](../api/ryft/struct.NothingSavable.html),
  [`EverythingSavable`](../api/ryft/struct.EverythingSavable.html), [`DotsSavable`](../api/ryft/struct.DotsSavable.html)
  and [`SaveOnlyTheseNames`](../api/ryft/struct.SaveOnlyTheseNames.html) correspond to `nothing_saveable`,
  `everything_saveable`, `dots_saveable` and `save_only_these_names` in `jax.checkpoint_policies`. See
  [Rematerialization](../differentiation/rematerialization.md).

### Structures, Random Numbers and Control Flow

- A pytree is a [parameterized structure](../concepts/parameter-structures.md), a type that derives
  [`Parameterized`](../api/ryft/derive.Parameterized.html). The structure declares its leaf type as a type parameter,
  and every leaf has a path such as `$.hidden.weights`. Functions such as
  [`map_parameters`](../api/ryft/trait.Parameterized.html#method.map_parameters) take the place of `jax.tree.map`.
- `x.at[i].get()` and `x.at[i].set(v)` are `get` and `set` on `x.at(&index![i])`, whose options choose what happens to
  out-of-range indices. See [Indexing and Manipulation](../arrays/indexing-and-manipulation.md).
- The counterpart of `jax.random.key` is
  [`RandomState::from_seed`](../api/ryft/struct.RandomState.html#method.from_seed), which takes a
  [`RandomAlgorithm`](../api/ryft/enum.RandomAlgorithm.html) and a seed. Every draw consumes the state and returns the
  advanced state with its samples. See [Random Numbers](../operations/random-numbers.md).
- `jax.lax.cond` and `jnp.where` are [`condition`](../api/ryft/trait.Condition.html) and
  [`select`](../api/ryft/trait.Select.html). See [Control Flow](../operations/control-flow.md).
- `jax.lax.while_loop` is [`r#while`](../api/ryft/fn.while.html) with
  [`WhileOptions`](../api/ryft/struct.WhileOptions.html). Eager differentiation follows the iterations that ran.
  Ryft also supports reverse mode through a traced loop with an iteration bound or, as an extension to
  `jax.lax.while_loop`, through an [additive loop](../operations/control-flow.md#reverse-mode-in-a-traced-loop)
  without a bound.
- `jax.lax.scan` is [`scan`](../api/ryft/fn.scan.html), whose body also receives the iteration index.

### Compilation and Devices

- `jax.jit` is [`ryft::xla::jit`](../api/ryft_xla/compilation/functions/fn.jit.html), which returns a dispatcher bound
  to a [`Session`](../api/ryft_xla/sessions/struct.Session.html). The first argument of the closure is the static input,
  which replaces `static_argnums`, and donation is one flag per leaf in
  [`with_donation_flags`](../api/ryft_xla/compilation/options/struct.CompilationOptions.html#method.with_donation_flags).
  See [Just-In-Time Compilation](../compilation/just-in-time-compilation.md).
- `jax.jit(f).lower(...).compile()` is [`stage`](../api/ryft_xla/compilation/functions/fn.stage.html) followed by
  [`compile_staged_function`](../api/ryft_xla/sessions/struct.Session.html#method.compile_staged_function). See [Staging
  and Ahead-of-Time Compilation](../compilation/staging-and-ahead-of-time-compilation.md).
- `jax.export` is
  [`export_staged_function`](../api/ryft_xla/sessions/struct.Session.html#method.export_staged_function), which returns
  an [`ExportedFunction`](../api/ryft_xla/export/functions/struct.ExportedFunction.html) that you can serialize. See
  [Exporting Functions](../compilation/exporting-functions.md).
- `jax.device_put`, `jax.device_get` and `block_until_ready` are
  [`place`](../api/ryft_xla/sessions/struct.Session.html#method.place),
  [`copy_to_host`](../api/ryft_xla/arrays/struct.Array.html#method.copy_to_host) and
  [`block_until_ready`](../api/ryft_xla/arrays/struct.Array.html#method.block_until_ready). `place` takes a whole
  parameterized structure. See [Buffers and Data Transfers](../arrays/buffers-and-data-transfers.md).
- A JAX mesh and `NamedSharding` are a mesh from
  [`Session::mesh`](../api/ryft_xla/sessions/struct.Session.html#method.mesh) with
  [`MeshAxis`](../api/ryft/struct.MeshAxis.html) values, a [`Sharding`](../api/ryft/struct.Sharding.html) and a
  [`Placement`](../api/ryft/struct.Placement.html). Ryft moves an array with [`reshard`](../api/ryft/trait.Reshard.html)
  along explicit axes and constrains it with [`constrain_sharding`](../api/ryft/trait.ConstrainSharding.html) only along
  auto axes. See [Meshes and Sharded Arrays](../sharding/meshes-and-sharded-arrays.md).
- `shard_map` and `jax.lax.psum` are [`shard_map`](../api/ryft/fn.shard_map.html) and
  [`parallel_reduce`](../api/ryft/trait.ParallelReduce.html). Ryft rejects a replicated output that may differ across
  devices before anything runs. See [Manual Parallelism with
  `shard_map`](../sharding/manual-parallelism-with-shard-map.md).
- `jax.distributed.initialize` is
  [`DistributedRuntime::initialize`](../api/ryft_xla/distributed/struct.DistributedRuntime.html#method.initialize),
  whose result a session takes through
  [`distributed_runtime`](../api/ryft_xla/sessions/struct.SessionBuilder.html#method.distributed_runtime). See [Multiple
  Processes](../sharding/multiple-processes.md).
- `jax.debug.print` is [`print`](../api/ryft/trait.Print.html#method.print) on a value, and an
  [`assert`](../api/ryft/trait.Assert.html#tymethod.assert) stops a compiled call with an error. See
  [Debugging](../xla/debugging.md).
- XLA reads `XLA_FLAGS` once, when it initializes, as it does under JAX. Ryft does not read
  `XLA_PYTHON_CLIENT_MEM_FRACTION` or `XLA_PYTHON_CLIENT_PREALLOCATE`, so set the allocator in code. See [Configuration
  Flags](../xla/configuration-flags.md) and [GPU Memory](../xla/gpu-memory.md).

### Libraries

- Use `ryft-optimizers` for the role Optax plays in JAX. [`Optimizer`](../api/ryft_optimizers/trait.Optimizer.html)
  provides `initialize` and `update`. Import [`Optimizable`](../api/ryft_optimizers/trait.Optimizable.html) to call
  `model.apply_update(update)` and get the next model. Combinators such as
  [`Chain`](../api/ryft_optimizers/combinators/chain/struct.Chain.html) and
  [`Masked`](../api/ryft_optimizers/combinators/masking/struct.Masked.html) build an update rule. See
  [Optimizers](../training/optimizers.md).
- Orbax is the `checkpoints` feature of `ryft`. [`Context`](../api/ryft_checkpoints/contexts/struct.Context.html) saves
  and loads one structure, and a [`Checkpointer`](../api/ryft_checkpoints/management/struct.Checkpointer.html) adds step
  numbers and retention. A load takes the parameter types of the structure to restore. See
  [Checkpointing](../training/checkpointing.md).
- Pallas has a partial equivalent in the [`#[kernel]`](../api/ryft/attr.kernel.html) macro, which describes one block of
  an array and maps it over a grid. The kernel compiles with cuTile, Triton or Mosaic GPU, and a host
  interpreter checks it without a GPU. See [The Kernel Language](../kernels/kernel-language.md). Ryft can also
  [derive the gradient of many kernels](../kernels/using-kernels-in-programs.md#differentiating-a-kernel)
  from their bodies.
- `jax.ffi` has a partial equivalent in a custom call, a StableHLO operation that calls a native handler.
  See [Custom Calls and Native Code](../extending/custom-calls-and-native-code.md).

## Differences That Surprise a JAX User

### Errors Are Values

Every fallible array function returns a `Result` whose error is a [`ProgramError`](../api/ryft/enum.ProgramError.html),
and transforms return their own error types, such as a differentiation error from `gradient`. The operators `+`, `-`,
`*` and `/` cannot return an error, so an invalid operator panics on a built-in array and inside `differentiate_at`.
Inside `trace` it records a poisoned value instead, and the error surfaces when `trace` returns. Use the fallible form
wherever shapes come from data. [Errors and Operators](../concepts/errors-and-operators.md) shows each case.

### Backends and Sessions Are Explicit

There is no default device and no global backend. A built-in [`Array`](../api/ryft/struct.Array.html) lives in host
memory and runs each operation immediately. An XLA array belongs to the
[`Session`](../api/ryft_xla/sessions/struct.Session.html) that placed it, and `jit` takes the session as an argument. A
transform finds its _context_, the object that decides what applying an operation means, from its inputs, so a function
that creates arrays without inputs needs the context named. [Backends and
Contexts](../concepts/backends-and-contexts.md) shows both.

### Structures Are Declared, and `jit` Hashes Them

Ryft does not discover the leaves of an arbitrary value. A model is a struct that derives `Parameterized`, and its leaf
type is a type parameter. `jit` uses the static input and the structure of the dynamic input as part of its cache key,
so both must implement `Eq` and `Hash`. A model that only derives `Clone` and `Parameterized` fails to compile when
passed to `jit`, as [When a Structure Cannot Be a
Key](../compilation/just-in-time-compilation.md#when-a-structure-cannot-be-a-key) shows.

### Each Draw Consumes Its State

JAX returns only samples from a draw, and you split a key to get another. In Ryft, pass the advanced state from one draw
to the next to continue a sequence. Use `split` when separate parts of the program need their own sequences. The split
also returns an advanced parent state, so you can derive more states later.

Both calls take ownership of the state. Rust rejects a second use of the same value. Clone the state before a draw to
replay it deliberately. [Random Numbers](../operations/random-numbers.md#reusing-a-state-by-mistake) shows how cloning a
state for two layers gives them identical weights.

### Data Types Follow Rust Types

Ryft needs no counterpart of `jax.config.update("jax_enable_x64", True)`. An array takes its data type from the Rust
type of its elements, so `f64` elements give `F64`. JAX promotes an integer array and a Python float to a floating point
type. In Ryft, arithmetic with a Rust number first converts the number to the data type of the array. Compare the two
additions in this reference program.

```toml
{{#include ../../generated/jax-scalars.toml}}
```

```rust
{{#include ../../examples/jax/scalars.rs:imports}}

{{#include ../../examples/jax/scalars.rs:main}}
```

Look at the data type and the first element of each sum.

```text
{{#include ../../examples/jax/scalars_output.txt}}
```

The last line shows that adding an `F32` array instead promotes the integers. [Creating
Arrays](../arrays/creating-arrays.md#how-data-types-combine) lists the promotion rules.

### Operations on XLA Arrays Run Eagerly

An operation on XLA arrays outside `jit` runs at once. The session compiles a small program for each operation and input
type the first time it sees them and reuses it after that. The call returns while the device may still be working, and
`copy_to_host` waits for the result. `==` on two XLA arrays compares their storage rather than their elements, so
compare host copies. [Eager Execution](../xla/eager-execution.md) compares this with a compiled step.

### Rust Control Flow Runs While Tracing

As in a function under `jax.jit`, a Rust `if` inside a traced function can depend on the shape of an input but not on
its elements, and a Rust loop with a fixed count runs once, while the function is traced, leaving only the operations it
applied. Use `condition`, `select`, `r#while` and `scan` for control flow that depends on values. [Transforms and
Programs](../concepts/transforms-and-programs.md#reading-a-program) explains why.

## Where to Go Next

- [Sharp Edges](../reference/sharp-edges.md) lists the mistakes above and others, each with its symptom and its fix.
- [Training a Network on XOR](../training/xor.md) puts the differentiation and the optimizer together in one training
  loop.
- [Glossary](../reference/glossary.md) defines the terms that this page uses, such as leaf, capture and dispatcher.
