# Nested Differentiation and Other Transforms

A derivative can itself be differentiated, computed once per batch item or compiled. You will check a third derivative
by hand, compare two orders of batching and differentiation, and use the counters of two XLA dispatchers to see which
program gets compiled.

This chapter assumes you have read [Differentiation](differentiation.md) and know what
[`batch`](../api/ryft/fn.batch.html) does from [Batching](../batching/batching.md) or the
[Quickstart](../getting-started/quickstart.md).

## Two Functions

The first function is $f(x) = \ln(1 + x^2)$ for a scalar $x$, the distance of one sample from a reference of zero. Its
first three derivatives are

$$
\begin{aligned}
f'(x) &= \frac{2x}{1 + x^2} , \\
f''(x) &= \frac{2(1 - x^2)}{(1 + x^2)^2} , \\
f'''(x) &= \frac{4x(x^2 - 3)}{(1 + x^2)^3} .
\end{aligned}
$$

At $x = 2$ they are $4/5 = 0.8$, $-6/25 = -0.24$ and $8/125 = 0.064$.

```rust
{{#include ../../examples/nested/log_energy.rs:log_energy}}
```

The second function is `distance` from [Differentiation](differentiation.md), which compares a signal with a reference
signal. This time we differentiate with respect to the reference $r = (-1, 0, 1)$. Two signals share this reference,
$(-2, 0, 3)$ and $(1, 2, 2)$. With $d = x - r$ and $E = \sum_i d_i^2$, the gradient is $-2d / (1 + E)$.
That is $(1/3, 0, -2/3)$ for the first signal, where $E = 5$, and $(-0.4, -0.4, -0.2)$ for the second, where
$d = (2, 2, 1)$ and $E = 9$.

## Example

Pick the backend you want to run. Each choice has its own dependency entries and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The only dependency is `ryft`. Setting `default-features = false` runs the example without XLA.

```toml
{{#include ../../generated/nested-reference.toml}}
```

```rust
{{#include ../../examples/nested/reference.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/differentiation/distance.rs:distance}}

{{#include ../../examples/nested/log_energy.rs:log_energy}}

{{#include ../../examples/nested/reference.rs:main}}
```

### XLA

Add `features = ["xla"]` to the `ryft` dependency. The first build downloads a native library of about 160 MB unless a
copy is already cached.

```toml
{{#include ../../generated/nested-xla.toml}}
```

The program places its inputs on a device and copies each result to the host before reading it. Every transform runs
eagerly, one operation at a time.

```rust
{{#include ../../examples/nested/xla.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/differentiation/distance.rs:distance}}

{{#include ../../examples/nested/log_energy.rs:log_energy}}

{{#include ../../examples/nested/xla.rs:main}}
```

</div>

### What You Should See

Run `cargo run` on either backend. Average the first entries of the two gradients, $1/3$ and $-0.4$, and compare the
result with the first entry on the last line.

```text
{{#include ../../examples/nested/output.txt}}
```

The three derivatives match $f'(2)$, $f''(2)$ and $f'''(2)$ within $10^{-6}$, which the program asserts. The line
labeled `per signal` contains the two rows computed above. The first entry of their average is $-1/30 \approx -0.0333$.
The `-0.0000` is a negative zero, which the negation in $-2d$ produces from a zero difference.

## How Nested Transforms Work

### Differentiating a Derivative

The outer `gradient` calls its closure with a _tracer_, a value that stands in for an array and records what happens to
it. The inner `differentiate_at` accepts that tracer as its active input like any other value, so the inner gradient
becomes part of what the outer one differentiates. Each additional level differentiates everything inside it, including
the work of the levels below.

The outer `gradient` accepts a scalar or a `Result` with error type `ProgramError`. The inner `gradient` returns a
`Result` with error type `DifferentiationError`, so the example uses `map_err(ProgramError::from)` to convert the error.

Nesting `gradient` works for a scalar function of a scalar. For a function of several inputs, the second derivatives
form a matrix, and [`hessian`](../api/ryft/struct.DifferentiationBuilder.html#method.hessian) computes all of them at
once, as [Jacobians and Hessians](jacobians-and-hessians.md) shows.

### Per-Example Gradients and the Gradient of the Mean

`batch` and `gradient` compose in either order, and the order decides what you get.

- `batch` around `gradient` computes a gradient for each signal. The signals are mapped along axis 0 and the reference
  is replicated with `BatchAxis::replicated()`, so each batch item differentiates the distance of one signal with
  respect to the same reference. The result has shape `[2, 3]`, one gradient per row.
- `gradient` around `batch` differentiates the mean of the two distances. `batch` computes both distances inside the
  differentiated function, and the result has the shape `[3]` of the reference.

The derivative of a mean is the mean of the derivatives, so the second result is the average of the rows of the first,
which the program checks. A training step uses the second form. Per-example gradients are useful when each example needs
its own treatment, such as clipping. [Batching](../batching/batching.md) computes both for the XOR model and averages
the per-example gradients with a named axis instead.

## Across an XLA Compilation Boundary

[`jit`](../api/ryft_xla/compilation/functions/fn.jit.html) creates a _dispatcher_ for a function. The dispatcher can
request compilation of the function for particular inputs or stage a call for a surrounding transform. This XLA program
creates one dispatcher for the second derivative, `curvature`, and another for the original function, `primal`. Predict
which one requests compilation.

```toml
{{#include ../../generated/nested-compiled.toml}}
```

```rust
{{#include ../../examples/nested/compiled.rs:imports}}

{{#include ../../examples/nested/log_energy.rs:log_energy}}

{{#include ../../examples/nested/compiled.rs:main}}
```

The first line gives the two derivatives. The next two show each dispatcher's misses in its cache of staged programs and
its compilation requests.

```text
{{#include ../../examples/nested/compiled_output.txt}}
```

`curvature.execute((), x)` takes a concrete array. On the first call the dispatcher traces its closure, including both
calls to `gradient`. It lowers the resulting program and requests compilation once. The executable computes the second
derivative directly. [Just-In-Time Compilation](../compilation/just-in-time-compilation.md) compiles a whole training
step this way.

`primal.call((), x)` takes a tracer from the surrounding `gradient`. The dispatcher misses once in its separate cache of
staged programs, traces `log_energy` and binds a single call operation in the surrounding context. The transform
differentiates that staged program. The dispatcher makes zero compilation requests. Other eager operations in the
session can still trigger compilation.

Use [`execute`](../api/ryft_xla/compilation/functions/struct.CompiledFunctionDispatcher.html#method.execute) to run on
concrete arrays and [`call`](../api/ryft_xla/compilation/functions/struct.CompiledFunctionDispatcher.html#method.call)
to compose with a transform. XLA binds the call in the session's array IR context, whose values can represent dimensions
and references as well as arrays. An XLA array is a view of one of those values.
[`differentiate_in_parent_at`](../api/ryft/fn.differentiate_in_parent_at.html) differentiates in that parent context,
where Ryft knows how to differentiate the call operation. The closure receives an array view of the tracer, and the
gradient comes back as an XLA array. The builder offers the same terminal functions as `differentiate_at`, without
captures or auxiliary output. [`batch_in_parent`](../api/ryft/fn.batch_in_parent.html) is its counterpart for batching.

Try differentiating `primal.call((), x)` with `differentiate_at(x)`. The following XLA program deliberately fails to
compile.

<details>
<summary>Complete XLA Program That Reproduces the Type Error</summary>

```toml
{{#include ../../generated/nested-through-call.toml}}
```

```rust
{{#include ../../examples/nested/through_call.rs:imports}}

{{#include ../../examples/nested/log_energy.rs:log_energy}}

{{#include ../../examples/nested/through_call.rs:main}}
```

</details>

The compiler rejects the call with
`error[E0271]: type mismatch resolving <DifferentiationTracer<_, _> as Value>::Domain == ProjectedContext<_, _>` and
points at `call` with expected `ProjectedContext<_, ArrayType>`, found `DifferentiationContext<_, _>`. The tracers of
`differentiate_at` live in a differentiation context over XLA arrays. `call` needs a context that projects the array
member of a richer value. Restore the `differentiate_in_parent_at` import and use `differentiate_in_parent_at(x)` to
construct the gradient.

## Further Examples

- [Jacobians and Hessians](jacobians-and-hessians.md) computes all second derivatives of a function of several
  parameters with forward over reverse mode.
- [Batching](../batching/batching.md) checks per-example gradients of the XOR model against a loop.
- [Just-In-Time Compilation](../compilation/just-in-time-compilation.md) explains how `jit` decides when to compile and
  when to reuse a compiled function.
- The API reference for [`differentiate_in_parent_at`](../api/ryft/fn.differentiate_in_parent_at.html) and
  [`batch`](../api/ryft/fn.batch.html) defines the contracts this chapter relies on.
