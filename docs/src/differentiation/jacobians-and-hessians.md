# Jacobians and Hessians

A gradient gives one derivative per input element for a scalar output. A _Jacobian_ gives one partial derivative for
every pair of an output element and an input element. The second partial derivatives of a scalar function form its
_Hessian_. Ryft materializes both as blocks of arrays.

This chapter assumes you have read [Differentiation](differentiation.md), which introduces forward mode, reverse mode
and captures. You will compute the same Jacobian in both modes, see why one mode does less work for a given function,
and read the blocks of a Hessian by the paths of the parameters they relate.

## Two Functions

The first function computes the energy of several signals at once, one signal per row of a matrix. For a matrix $x$ with
rows $k$ and samples $i$,

$$
\begin{aligned}
E_k &= \sum_i x_{k,i}^2 \\
\frac{\partial E_k}{\partial x_{l,i}} &= \begin{cases} 2 x_{k,i} & k = l \\ 0 & k \neq l \end{cases} .
\end{aligned}
$$

For the two signals $(-2, 0, 3)$ and $(1, 2, 2)$ from the [Introduction](../index.md), the energies are 13 and 9. Six
input elements and two output elements give 12 partial derivatives. Each energy depends only on its own row, so the six
derivatives with respect to the other row are always zero. There is one more zero at these particular inputs.

```rust
{{#include ../../examples/jacobians/functions.rs:energies}}
```

The second function is the mean squared error of a linear layer with two inputs and one output, defined like the layers
in [Training a Network on XOR](../training/xor.md). For examples $X$, targets $t$, weights $w$ and bias $b$, the loss
over $N$ examples is

$$ L(w, b) = \frac{1}{N} \sum_{n=1}^{N} \bigl(X_n w + b - t_n\bigr)^2 . $$

The loss is quadratic in $w$ and $b$, so its Hessian is constant. For $N = 3$ and the inputs $(1, 0)$, $(0, 1)$ and
$(1, 1)$, it is

$$
\begin{aligned}
\frac{\partial^2 L}{\partial w^2} &= \frac{2}{N} X^\top X
= \frac{1}{3} \begin{pmatrix} 4 & 2 \\ 2 & 4 \end{pmatrix} , \\
\frac{\partial^2 L}{\partial w \, \partial b} &= \frac{2}{N} X^\top \mathbf{1}
= \frac{1}{3} \begin{pmatrix} 4 \\ 4 \end{pmatrix} , \\
\frac{\partial^2 L}{\partial b^2} &= 2 .
\end{aligned}
$$

```rust
{{#include ../../examples/jacobians/functions.rs:linear}}
```

## Example

The functions and the calculation are the same on both backends. Pick the backend you want to run. Each choice has its
own dependency entries and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The only dependency is `ryft`. Setting `default-features = false` runs the example without XLA.

```toml
{{#include ../../generated/jacobians-reference.toml}}
```

```rust
{{#include ../../examples/jacobians/reference.rs:imports}}

{{#include ../../examples/jacobians/functions.rs:energies}}

{{#include ../../examples/jacobians/functions.rs:linear}}

{{#include ../../examples/jacobians/reference.rs:main}}
```

### XLA

Add `features = ["xla"]` to the `ryft` dependency. The first build downloads a native library of about 160 MB unless a
copy is already cached.

```toml
{{#include ../../generated/jacobians-xla.toml}}
```

The program places the signals, the layer and the examples on a device and copies each result to the host before
printing it. The derivative calls are unchanged.

```rust
{{#include ../../examples/jacobians/xla.rs:imports}}

{{#include ../../examples/jacobians/functions.rs:energies}}

{{#include ../../examples/jacobians/functions.rs:linear}}

{{#include ../../examples/jacobians/xla.rs:main}}
```

</div>

### What You Should See

Run `cargo run` on either backend. Look for the two rows of zeros in each Jacobian and the zero between `-4.0` and
`6.0`. The remaining four lines show the Hessian blocks.

```text
{{#include ../../examples/jacobians/output.txt}}
```

Both modes produce the same Jacobian, which the program asserts. In reverse mode the product of a zero and the negative
sample $-2$ prints as `-0.0`. A negative zero compares equal to zero. The Hessian blocks match the fractions above, and
the program checks the block for the weights and the bias.

## How Jacobians and Hessians Work

### Reading a Jacobian

[`jacobian_forward`](../api/ryft/struct.DifferentiationBuilder.html#method.jacobian_forward) and
[`jacobian_reverse`](../api/ryft/struct.DifferentiationBuilder.html#method.jacobian_reverse) return a
[`Jacobian`](../api/ryft/struct.Jacobian.html) with one _block_ per pair of an output leaf and an input leaf. Each is a
single array here, so there is one block. It places the output axes before the input axes. The output has shape `[2]`
and the input `[2, 3]`, so the block has shape `[2, 2, 3]`. Entry $[k, l, i]$ is $\partial E_k / \partial x_{l,i}$.

The first block row, `[[-4.0, 0.0, 6.0], [0.0, 0.0, 0.0]]`, gives the gradient of the first energy. The first three
entries are twice the samples of the first signal. Predict which zero disappears if you change the middle sample of that
signal to `1.0` in `signals` and run the program again. Only entry `[0, 0, 1]` changes, from 0 to 2. The six zeros for
the other row follow from the independence of the two signals and remain zero.

### Choosing a Mode

Each mode builds the Jacobian from a set of basis directions. Forward mode pushes one direction through the function for
every input element, and each direction produces one column of partial derivatives. Reverse mode pulls one weight back
through the function for every output element, and each weight produces one row. For $n$ input elements and $m$ output
elements, forward mode therefore needs $n$ directions and reverse mode needs $m$. Ryft packs all directions into one
array and evaluates them together, which can shorten the run time, but the total work still grows with the number of
directions.

Trace `jacobian_forward` and `jacobian_reverse` on the same pair of signals to see how many directions each uses.

<details>
<summary>Complete Reference Program for Tracing Both Jacobians</summary>

```toml
{{#include ../../generated/jacobians-directions.toml}}
```

```rust
{{#include ../../examples/jacobians/directions.rs:imports}}

{{#include ../../examples/jacobians/functions.rs:energies}}

{{#include ../../examples/jacobians/directions.rs:main}}
```

</details>

Compare the shapes at `%8` in the two programs, then check the shape of each final output.

```text
{{#include ../../examples/jacobians/directions_output.txt}}
```

[`trace`](../api/ryft/fn.trace.html) records each operation that runs into a _program_, a list of operations on numbered
values. In both programs, `%3` to `%8` build an identity matrix of basis directions. The forward mode program builds a
`[6, 6]` identity, one direction per sample, and the reverse mode program builds a `[2, 2]` identity, one weight per
energy. The remaining operations multiply those directions by $x$ twice and add the products, which is the derivative of
$x \cdot x$, and arrange the result into the shape of the block.

For real arrays, prefer `jacobian_reverse` when there are fewer output elements than input elements, as here. Use
`jacobian_forward` when there are at least as many output elements as input elements. The API reference for each
function gives its cost model, including the memory it keeps for directions, and the restrictions on complex values.

### Reading a Hessian by Path

For a scalar loss, [`hessian`](../api/ryft/struct.DifferentiationBuilder.html#method.hessian) computes the Jacobian of
the gradient. It runs reverse mode for the gradient with one weight on the loss, then forward mode over that gradient
with one direction per input element. For a function with several output elements, the inner reverse mode calculation
uses one weight vector per output element to compute the Jacobian, and the outer transform differentiates that Jacobian.

The result is a [`Hessian`](../api/ryft/struct.Hessian.html) with one block for every output leaf and every ordered pair
of input leaves. The layer has two leaves, so there are four blocks. Each leaf has a _parameter path_, which
`#[derive(Parameterized)]` derives from the field names. `$` is the root of the structure, so `$.weights` is the
`weights` field of the layer. A block places the output axes first, followed by the axes of the first leaf and then
those of the second. The loss is a scalar and the weights have shape `[2, 1]`, so the block for `$.weights` and `$.bias`
has shape `[2, 1, 1]`.

[`iter_blocks`](../api/ryft/struct.Hessian.html#method.iter_blocks) visits the blocks in order, and
[`block`](../api/ryft/struct.Hessian.html#method.block) finds one by its paths. A
[`ParameterPath`](../api/ryft/struct.ParameterPath.html) is built from the root, so
`ParameterPath::root().field("bias")` names the bias. The loss is the whole output, so its path is the root itself. The
captured examples and targets are not part of the active input, so the Hessian has no blocks for them.

The two mixed blocks hold the same numbers in different shapes, `[2, 1, 1]` and `[1, 2, 1]`, because the order of
differentiation does not change the second derivative of a smooth function. This loss is also a quadratic polynomial in
the parameters, so each second derivative is constant. Change the weights or the targets and the program prints the same
Hessian. The examples alone determine it.

### Limits

A materialized Jacobian has one element per pair of an output element and an input element, and a Hessian of a scalar
function has one element per pair of parameter elements. The XOR model has 17 parameters, so its Hessian has 289
elements, but a model with a million parameters would need $10^{12}$. When only some of those numbers are needed, use
`jvp`, `linearize` or `vjp` from [Differentiation](differentiation.md), which compute products with the Jacobian without
storing it.

Try changing the samples to integers. In either complete [example](#example), replace the vector passed to
`Array::matrix` for `signals` with `vec![-2i32, 0, 3, 1, 2, 2]`. The first call to `jacobian_forward` fails because an
integer input has no tangent directions.

The `?` propagates the error to `main`, so `cargo run` shows the [`NonDifferentiableParameter`][non-differentiable]
variant and its fields. Look for `JacobianForward`, the input path `$` and the type `i32[2, 3]`. The path is the root
because the entire input is one array. Restore the original `F32` vector to compute the Jacobian. In a function with
several inputs, you can pass integer data that should remain fixed as a capture.

[non-differentiable]: ../api/ryft/enum.DifferentiationError.html#variant.NonDifferentiableParameter

## Further Examples

- [Nested Differentiation and Other Transforms](nested-differentiation-and-other-transforms.md) differentiates a
  derivative directly and combines differentiation with batching and compilation.
- [Parameter Structures](../concepts/parameter-structures.md) shows how leaf paths arise from a derived structure.
- The API reference for [`Jacobian`](../api/ryft/struct.Jacobian.html), [`Hessian`](../api/ryft/struct.Hessian.html) and
  [`DifferentiationBuilder`](../api/ryft/struct.DifferentiationBuilder.html) defines the block order and the cost model
  of each mode.
