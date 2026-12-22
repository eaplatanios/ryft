# Quickstart

Compute the loss of a linear model on one example, then check that the same loss appears first when you batch four
examples together. You will draw the weights from an explicit random state, handle a shape error and differentiate the
loss. With XLA, you will also compile the batched loss once and run it twice.

Start with the project from [Installation](installation.md). You can [run the example](#example) first or follow [the
walkthrough](#how-the-program-works) one step at a time.

## Example

A linear model predicts $w \cdot x$ for an example with features $x$ and weights $w$. Its squared error on an example
with target $y$, and the gradient of that error with respect to the weights, are

$$
\begin{aligned}
\ell(w; x, y) &= (w \cdot x - y)^2 \\
\nabla_w\,\ell &= 2\,(w \cdot x - y)\,x .
\end{aligned}
$$

The data are four examples with three features each. The following excerpt holds the data and the function that
computes the loss of one example. Both programs below share it:

```rust
{{#include ../../examples/quickstart/model.rs:model}}
```

As with `energy` in the Introduction, the bounds `Mul + Sub + Reduce` name the three operations that the body uses.
The example arrives as one pair, so the function can be passed directly to `value_and_gradient`, which calls it with
the weights and a pair of captured values.

Choose a backend. If you used the same backend in Installation, keep your `Cargo.toml`. Otherwise replace the
`[dependencies.ryft]` section with the one below. Replace `src/main.rs` with the complete program and run `cargo run`.
Compare the number after `loss =` with the first number after `losses =`.

<div class="tabs" data-tabs-key="backend">

### Reference

The reference program uses the built-in `Array`, which lives in host memory and runs every operation as soon as the
program reaches it. It needs no native library.

```toml
{{#include ../../generated/quickstart-reference.toml}}
```

```rust
{{#include ../../examples/quickstart/reference.rs:imports}}

{{#include ../../examples/quickstart/model.rs:model}}

{{#include ../../examples/quickstart/reference.rs:main}}
```

`cargo run` prints the following:

```text
{{#include ../../examples/quickstart/reference_output.txt}}
```

### XLA

The XLA program runs the same steps on device arrays and then compiles the batched loss, which
[Compiling with XLA](#compiling-with-xla) explains. The first build downloads a native library of about 160 MB unless
a copy is already cached, and it needs no GPU.

```toml
{{#include ../../generated/quickstart-xla.toml}}
```

```rust
{{#include ../../examples/quickstart/xla.rs:imports}}

{{#include ../../examples/quickstart/model.rs:model}}

{{#include ../../examples/quickstart/xla.rs:main}}
```

`cargo run` prints the same eight lines as the reference program, followed by three lines from the compiled calls:

```text
{{#include ../../examples/quickstart/xla_output.txt}}
```

Apart from the compiled calls, the program differs from the reference one in three ways:

- `session.place` copies host arrays, including the random state, to a device that the session manages.
- `copy_to_host` brings a result back so that Rust can print it, and waits for the device to finish computing it.
- `==` on device arrays compares their storage rather than their elements, so the program compares host copies of the
  weights.

</div>

## How the Program Works

The excerpts in this section come from the reference program. The XLA program performs the same steps on placed arrays.

### Creating Arrays

```rust
{{#include ../../examples/quickstart/reference.rs:arrays}}
```

`Array::matrix` takes the number of rows, the number of columns and the elements in row-major order. The four rows of
`FEATURES` therefore become a rank-2 array of shape `[4, 3]`, and `Array::vector` makes the rank-1 targets. The
constructors return a `Result`, because the number of elements must match the shape. The function `r#type` returns
the type of an array, which prints as its data type followed by its shape, `f32[4, 3]`. Its name carries the `r#`
prefix because `type` is a Rust keyword. `elements::<f32>()` copies the elements into a `Vec<f32>` and returns an error
if the array holds another data type.

[Creating Arrays](../arrays/creating-arrays.md) builds a scalar, a vector and a matrix, reads their types and elements,
and shows what happens when an operation mixes data types or converts to a narrower one.

### Drawing Weights from a Random State

```rust
{{#include ../../examples/quickstart/reference.rs:random}}
```

Ryft keeps no hidden generator state. [`RandomState::from_seed`](../api/ryft/struct.RandomState.html#method.from_seed)
creates a ThreeFry state with key 42 and counter 0. `split` consumes it and returns the advanced parent state and two
independent states, `initial` and `other`. Rust infers the number of states from the pattern `[initial, other]`. The
program discards the advanced parent with `_`.

`random_normal` consumes `initial` and returns an advanced state and an array of type `f32[3]`. The array holds three
weights drawn from the standard normal distribution. To continue the sequence, pass the advanced state to the next draw.
To reproduce the weights, the program saves a clone of `initial` before the draw. The reference program also checks that
`other` gives different weights in this example.

Change the seed to `43`. On the reference backend and on XLA CPU the weights become `[0.7978, -1.0444, 0.2407]` and the
first loss becomes 5.2483. The third entry of the gradient stays zero because the first example's third feature is zero.
Restore `42` to follow the calculations below.

[Random Numbers](../operations/random-numbers.md) passes the advanced state from one draw to the next, shows how Rust
catches an attempt to reuse a state and builds a dropout mask.

### Handling an Error

```rust
{{#include ../../examples/quickstart/reference.rs:error}}
```

Array operations return a `Result` whose error type is [`ProgramError`](../api/ryft/enum.ProgramError.html). The
product of a three-element array and a two-element array is not defined, so `mul` returns the
[`ProgramError::Type`](../api/ryft/enum.ProgramError.html#variant.Type) variant, and the `?` operator inside
`squared_error` passes it to the caller. The program matches that variant and prints its message. Success would be a
mistake in this program, so the other arm panics.

Why does the next call succeed with even fewer features? An extent of 1 broadcasts against any extent. The single
feature $1$ multiplies all three weights, so the prediction is their sum and the loss is $3.0476$. If the model requires
three independent features, check that extent when you read the data. Broadcasting cannot tell whether you intended to
share one feature across the weights.

`main` returns `Result<(), Box<dyn std::error::Error>>` so that `?` can propagate several error types, including
`ProgramError` from array operations, `DifferentiationError` from `value_and_gradient` and `BatchingError` from `batch`.
[Errors and Operators](../concepts/errors-and-operators.md) compares fallible calls such as `mul` with operators such as
`*` and shows where an invalid operation fails on arrays, in traced functions and in differentiated ones.

### Differentiating the Loss

```rust
{{#include ../../examples/quickstart/reference.rs:gradient}}
```

[`differentiate_at`](../api/ryft/fn.differentiate_at.html) selects the weights as the value to differentiate with
respect to. `with_captures(first)` passes the first example to the function without asking for its gradient.
`value_and_gradient` calls `squared_error` with both and returns the loss together with a gradient of the same shape as
the weights.

The first example has $x = (1, 2, 0)$ and $y = 1$. With the weights above,

$$
\begin{aligned}
w \cdot x - y &= 0.9877 + 2 \cdot 0.9361 - 1 \\
&\approx 1.86 .
\end{aligned}
$$

The loss is therefore about $1.86^2 \approx 3.46$, and the gradient is about $2 \cdot 1.86 \cdot (1, 2, 0)$, which is
$(3.72, 7.44, 0)$. The third feature of this example is zero, so the third weight does not affect its loss and receives
a zero gradient. After the excerpt, the program checks every entry of the gradient against the formula with a
tolerance of $10^{-5}$.

[Differentiation](../differentiation/differentiation.md) checks `gradient` and `value_and_gradient` against a finite
difference, pushes a direction forward with `jvp` and `linearize`, pulls one backward with `vjp`, and chooses which
inputs receive derivatives.

### Batching over Examples

```rust
{{#include ../../examples/quickstart/reference.rs:batch}}
```

[`batch`](../api/ryft/fn.batch.html) maps `squared_error` over the leading axis of the examples. Its input,
`(weights, (features, targets))`, has the structure of the function's arguments. Each array in such a structure is
a _leaf_, and the batch axes follow the same structure. `BatchAxis::replicated()` passes the weights unchanged to every
example. `BatchAxis::new(0)` applies to both leaves of the example pair, so each example is one row of `features` and
one entry of `targets`. Inside the function, the features have shape `[3]` and the target is rank-0, exactly as in the
gradient call.

Ryft runs the function once over the whole batch rather than once per example. The output axis `BatchAxis::new(0)`
stacks the four losses along a leading axis, `[3.4588, 1.2411, 0.6357, 5.0434]`. The first loss is the one that the
gradient call printed. The loop that follows calls the function once per example and checks that the losses agree.

Every mapped leaf must have the same extent along its batch axis. Replace `TARGETS.to_vec()` with
`TARGETS[..3].to_vec()` when creating the array. With four feature rows and only three targets, `batch` returns
[`BatchingError::MismatchedBatchSizes`](../api/ryft/enum.BatchingError.html#variant.MismatchedBatchSizes) with
`expected: 4` and `actual: 3`. Restore the fourth target before compiling the function.

[Batching](../batching/batching.md) computes one gradient per example for the XOR model, chooses an axis for every
input and output, and names the batch axis to average the gradients.

## Compiling with XLA

This section applies to the [XLA program](#xla) only, because compilation needs the `xla` feature. The reference
program has no equivalent step. The program wraps the batched call from the previous section in a compiled function:

```rust
{{#include ../../examples/quickstart/xla.rs:compile}}
```

`jit` creates a _dispatcher_ that requests compilation on demand and keeps the resulting executables for later calls.
The type arguments describe the input as a weights array and an example pair, and the output as one array. The first
argument of the closure, `()`, holds static parameters, which this function does not need. A _mesh_ names the devices
that a compiled function may use. A mesh with no axes holds a single device, so
`CompilationOptions::new(session.mesh([])?)` compiles for one device.

The first call to `execute` traces the closure with the types of its inputs, compiles the result and runs it. The
executable computes all four losses in one call, and the program checks that they agree with the eager ones. The second
call passes weights drawn from `other`. Its inputs have different values but the same types, `f32[3]`, `f32[4, 3]` and
`f32[4]`, so the dispatcher reuses the executable. The statistics show one dispatch miss and one hit. Changing the
number of examples would cause a second miss. The session checks its own compilation cache on each request, so the
number of actual compilations can be smaller than the number of misses.

[Just-In-Time Compilation](../compilation/just-in-time-compilation.md) shows which calls reuse an executable, explains
each call that compiles again, for example because an input has another shape, and compiles a whole training step.
[Sessions and Platforms](../xla/sessions-and-platforms.md) shows which platform and devices a session selected.

## Where to Go Next

- [Training a Network on XOR](../training/xor.md) uses the same skills to train a two-layer network with Adam, on
  built-in arrays and with XLA.
- The [MLP program](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/models/mlp.rs) writes one generic
  training function and runs it on plain arrays and on array IR values.
- The API reference for [`RandomState`](../api/ryft/struct.RandomState.html) and
  [`RandomAlgorithm`](../api/ryft/enum.RandomAlgorithm.html) lists the distributions and the state type of each
  algorithm.
