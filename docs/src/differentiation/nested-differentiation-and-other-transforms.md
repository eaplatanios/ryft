# Nested Differentiation and Other Transforms

The derivative entry points of Ryft run ordinary Rust functions on values that stand in for arrays, and they accept
those values as inputs too. A derivative can therefore be differentiated again, computed once per batch item, or
compiled. Below, a third derivative is checked by hand, per-example gradients are computed in two orders, and an XLA
program shows which transforms can reach across a compilation boundary.

This chapter assumes you have read [Differentiation](differentiation.md) and know what
[`batch`](../api/ryft/fn.batch.html) does from [Batching](../batching/batching.md) or the
[Quickstart](../getting-started/quickstart.md).

## Two Functions

The first function is $f(x) = \ln(1 + x^2)$ for a scalar $x$, the distance of one sample from a reference of zero. Its
first three derivatives are

$$
f'(x) = \frac{2x}{1 + x^2} , \qquad f''(x) = \frac{2(1 - x^2)}{(1 + x^2)^2} , \qquad
f'''(x) = \frac{4x(x^2 - 3)}{(1 + x^2)^3} .
$$

At $x = 2$ they are $4/5 = 0.8$, $-6/25 = -0.24$ and $8/125 = 0.064$.

```rust
{{#include ../../examples/nested/log_energy.rs:log_energy}}
```

The second function is `distance` from [Differentiation](differentiation.md), which compares a signal with a reference
signal. This time the reference is the value to differentiate, and it is shared by two signals, $(-2, 0, 3)$ and
$(1, 2, 2)$. With $d = x - r$ and $E = \sum_i d_i^2$, the gradient with respect to the reference is $-2d / (1 + E)$.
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

`cargo run` prints the same lines on both backends:

```text
{{#include ../../examples/nested/output.txt}}
```

The three derivatives match $f'(2)$, $f''(2)$ and $f'''(2)$ within $10^{-6}$, which the program asserts. The six
elements of the per signal gradients are the two rows computed above, one per signal, and the gradient of the mean is
the average of those two rows. The `-0.0000` is a negative zero, which the negation in $-2d$ produces from a zero
difference.

## How Nested Transforms Work

### Differentiating a Derivative

The outer `gradient` calls its closure with a _tracer_, a value that stands in for an array and records what happens to
it. The inner `differentiate_at` accepts that tracer as its active input like any other value, so the inner gradient
becomes part of what the outer one differentiates. Each additional level differentiates everything inside it, including
the work of the levels below.

A closure passed to `gradient` returns its result with the error type `ProgramError`. The inner `gradient` returns a
`DifferentiationError`, and `map_err(ProgramError::from)` converts one into the other.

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

[`jit`](../api/ryft_xla/compilation/functions/fn.jit.html) turns a function into a compiled function, and a transform
can meet it on either side of that boundary. This program needs the XLA backend:

```toml
{{#include ../../generated/nested-compiled.toml}}
```

```rust
{{#include ../../examples/nested/compiled.rs:imports}}

{{#include ../../examples/nested/log_energy.rs:log_energy}}

{{#include ../../examples/nested/compiled.rs:main}}
```

```text
{{#include ../../examples/nested/compiled_output.txt}}
```

Inside the boundary, `jit` traces its closure, and both gradients run during that trace, so the compiled program
computes the second derivative directly. [Just-In-Time Compilation](../compilation/just-in-time-compilation.md) compiles
a whole training step this way.

Outside the boundary, the function must be called with
[`call`](../api/ryft_xla/compilation/functions/struct.CompiledFunctionDispatcher.html#method.call) rather than
[`execute`](../api/ryft_xla/compilation/functions/struct.CompiledFunctionDispatcher.html#method.execute). `execute`
takes concrete arrays and runs the compiled code, so a tracer cannot pass through it. `call` records the compiled
function as a single call operation in the program that surrounds it. Each XLA array is a view of an _array IR value_
of the session, a value that can also be a dimension or a reference, and the call operation exists only for array IR
values. [`differentiate_in_parent_at`](../api/ryft/fn.differentiate_in_parent_at.html) differentiates with those
values while the closure still receives and returns arrays. It offers the same terminal functions as `differentiate_at`,
without captures or auxiliary output. [`batch_in_parent`](../api/ryft/fn.batch_in_parent.html) is its counterpart for
batching.

Starting from `differentiate_at` instead does not compile. Replace `main` with this excerpt and keep the rest:

```rust
{{#include ../../examples/nested/through_call.rs:main}}
```

The compiler rejects the call with
`error[E0271]: type mismatch resolving <DifferentiationTracer<_, _> as Value>::Domain == ProjectedContext<_, _>` and
points at `call` with expected `ProjectedContext<_, ArrayType>`, found `DifferentiationContext<_, _>`. The tracers of
`differentiate_at` live in a differentiation context over XLA arrays, and `call` accepts only values whose context is a
view of a richer one. Use `differentiate_in_parent_at` when the differentiated function calls a compiled function.

## Further Examples

- [Jacobians and Hessians](jacobians-and-hessians.md) computes all second derivatives of a function of several
  parameters with forward over reverse mode.
- [Batching](../batching/batching.md) checks per-example gradients of the XOR model against a loop.
- [Just-In-Time Compilation](../compilation/just-in-time-compilation.md) explains how `jit` decides when to compile and
  when to reuse a compiled function.
- The API reference for [`differentiate_in_parent_at`](../api/ryft/fn.differentiate_in_parent_at.html) and
  [`batch`](../api/ryft/fn.batch.html) defines the contracts this chapter relies on.
