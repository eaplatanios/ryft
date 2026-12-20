# Differentiation

A derivative tells you how a result responds to a small change in an input. You can use the same generic Rust function
to compute a value, its gradient or its derivative along a direction. This chapter checks the answers by hand and
against a finite difference.

This chapter assumes you have run the [Introduction](../index.md) and read [Training a Network on
XOR](../training/xor.md), which call `differentiate_at`, `with_captures` and `value_and_gradient`. You will compare
`gradient`, `value_and_gradient` and a finite difference, push a direction forward with `jvp` and `linearize`, pull a
weight backward with `vjp`, and decide which inputs receive derivatives with captures, `stop_gradient` and auxiliary
output.

## The Function to Differentiate

The function compares a signal $x$ with a reference signal $r$. It sums the squared differences, which is the energy $E$
from the Introduction applied to $x - r$, and takes $\ln(1 + E)$ so that the result grows more slowly for large
differences. With $d_i = x_i - r_i$,

$$
\begin{aligned}
f(x) &= \ln(1 + E) , \\
E &= \sum_i d_i^2 , \\
\frac{\partial f}{\partial x_i} &= \frac{2 d_i}{1 + E} .
\end{aligned}
$$

For the samples $x = (-2, 0, 3)$ and the reference $r = (-1, 0, 1)$, the differences are $d = (-1, 0, 2)$ and
$E = 1 + 0 + 4 = 5$. The value is $\ln 6 \approx 1.7918$ and the gradient is $(-2, 0, 4) / 6 = (-1/3, 0, 2/3)$. Unlike
the energy alone, $f$ is not quadratic, so a finite difference only approximates its derivative.

The function reuses `energy` from the Introduction.

```rust
{{#include ../../examples/differentiation/distance.rs:distance}}
```

The bounds `Sub` and `Ln1p` name the operations for subtraction and for $\ln(1 + x)$, which stays accurate when $x$ is
close to zero.

## Example

The function and the calculation are the same on both backends. Pick the backend you want to run. Each choice has its
own dependency entries and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The only dependency is `ryft`. Setting `default-features = false` runs the example without XLA.

```toml
{{#include ../../generated/differentiation-gradient-reference.toml}}
```

```rust
{{#include ../../examples/differentiation/reference.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/differentiation/distance.rs:distance}}

{{#include ../../examples/differentiation/reference.rs:main}}
```

### XLA

Add `features = ["xla"]` to the `ryft` dependency. The first build downloads a native library of about 160 MB unless a
copy is already cached.

```toml
{{#include ../../generated/differentiation-gradient-xla.toml}}
```

The program places both signals and every perturbed signal on a device, and copies each result to the host before
reading it. The functions and the derivative calls are unchanged.

```rust
{{#include ../../examples/differentiation/xla.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/differentiation/distance.rs:distance}}

{{#include ../../examples/differentiation/xla.rs:main}}
```

</div>

### What You Should See

Run `cargo run` on either backend and compare the last two lines. Each estimate agrees with the corresponding gradient
entry to four decimal places.

```text
{{#include ../../examples/differentiation/output.txt}}
```

The value is $\ln 6$ and the gradient is $(-1/3, 0, 2/3)$. The program checks each gradient entry to within $10^{-6}$ of
its exact value and each finite difference to within $10^{-3}$. The last sample has twice the slope of the first, with
the opposite sign.

Does the middle sample matter? Its derivative is zero here because the sample equals its reference. Moving it by $h$
still adds $h^2$ to the energy, so the distance becomes $\ln(6 + h^2)$. The change is invisible to first order. For
example, moving that sample from 0 to 1 increases the distance to $\ln 7$.

## How Differentiation Works

### Gradient and Value

`differentiate_at` takes the _active input_, the value whose derivatives you want. `value_and_gradient` then calls
`distance` once, with a _tracer_ in place of each array. A tracer is a value that stands in for an array while a
transform runs and records what happens to it, and a _transform_ turns a function into a related function, here its
derivative. `distance` accepts tracers because it asks only for capabilities, which tracers provide just as `Array`
does. The result is the value of the function and a gradient with the same structure as the active input, here one array
of three elements.

[`gradient`](../api/ryft/struct.DifferentiationBuilder.html#method.gradient) runs the same calculation and discards the
value. Use [`value_and_gradient`](../api/ryft/struct.DifferentiationBuilder.html#method.value_and_gradient) when you
need both, as in a training loop that logs its loss, so that the function runs once rather than twice.

Both are _reverse mode_ calculations. Ryft records how each operation contributes to the output and then works backward
from a weight of 1 on the output, so a single pass produces the partial derivatives for every input.

### Checking Against a Finite Difference

A central finite difference estimates each partial derivative from two evaluations of the function itself,

$$ \frac{\partial f}{\partial x_i} \approx \frac{f(x + h\,e_i) - f(x - h\,e_i)}{2h} , $$

where $e_i$ is the vector with 1 in position $i$ and 0 elsewhere and $h$ is the step. The program uses $h = 0.01$. The
estimate for the last sample is 0.66666, which is within $7 \times 10^{-6}$ of $2/3$. The error has two sources. The
formula itself is off by a term that shrinks like $h^2$, and each evaluation is rounded to `F32`, which loses more of
the difference as the two evaluations get closer.

A smaller step can make the estimate worse. Change `step` to `1e-6f32` and the estimates on the reference backend become
−0.2980, 0 and 0.6557. The assertion with a tolerance of $10^{-3}$ fails. The gradient from Ryft is unaffected because
it applies the derivative rule of each operation. Restore `step` to `1e-2f32` to check the gradient with a finite
difference that is accurate enough here.

### Derivatives in One Direction

The gradient answers how the output responds to each input separately. Three more entry points answer related questions
with the same function. To run them, keep everything above `main` in the reference program and replace `main` with this
excerpt.

```rust
{{#include ../../examples/differentiation/products.rs:main}}
```

```text
{{#include ../../examples/differentiation/products_output.txt}}
```

[`jvp`](../api/ryft/struct.DifferentiationBuilder.html#method.jvp) computes a _Jacobian-Vector Product_, the derivative
of the output in a given direction $v$ of the input. It is a _forward mode_ calculation, which carries a tangent next to
every value through the function in one pass. With $v = (1, 1, 1)$ the derivative is the sum of the partial derivatives,
$-1/3 + 0 + 2/3 = 1/3$.

[`linearize`](../api/ryft/struct.DifferentiationBuilder.html#method.linearize) also runs forward mode, but splits the
work. It evaluates the function once, keeps the intermediate values that the derivative needs, and returns a
[`Pushforward`](../api/ryft/struct.Pushforward.html), a linear map that you can apply to as many directions as you like.
Each application repeats only the linear part. The two directions each move one sample and give back the first and the
last partial derivative.

[`vjp`](../api/ryft/struct.DifferentiationBuilder.html#method.vjp) computes a _Vector-Jacobian Product_. It returns a
[`Pullback`](../api/ryft/struct.Pullback.html), which maps a weight on the output to the corresponding weights on the
inputs. Such a weight is called a _cotangent_, which is why the program names the result `cotangent`. A weight of 1
gives the gradient, and a weight of 3 gives three times the gradient, because the map is linear. `gradient` is this
calculation with the weight fixed at 1.
[`apply_materialized`](../api/ryft/struct.Pullback.html#method.apply_materialized) returns arrays.
[`apply`](../api/ryft/struct.Pullback.html#method.apply) returns [`MaybeZero`](../api/ryft/enum.MaybeZero.html) leaves
instead, which can mark an input that does not affect the output as zero without allocating an array for it.

The excerpts in this chapter use the reference backend. The same calls work on arrays that a session placed on a device,
as in the XLA program, and print the same values once copied to the host.

### Choosing What Is Differentiated

The original program passes the reference signal as a _capture_. The function reads the signal, but Ryft holds it fixed
during differentiation and returns no gradient for it. What happens if you make both signals active and call
`stop_gradient` on the reference inside the function? Compare the first two lines of output.

<details>
<summary>Complete Reference Program for Choosing Which Inputs to Differentiate</summary>

```toml
{{#include ../../generated/differentiation-captures.toml}}
```

```rust
{{#include ../../examples/differentiation/captures.rs:imports}}
{{#include ../../examples/differentiation/reference.rs:imports}}

{{#include ../../examples/introduction/energy.rs:energy}}

{{#include ../../examples/differentiation/distance.rs:distance}}

{{#include ../../examples/differentiation/captures.rs:main}}
```

</details>

```text
{{#include ../../examples/differentiation/captures_output.txt}}
```

The first call makes both signals active. The input is a pair, so the gradient is a pair as well, and the reference
gradient is the negation of the samples gradient, $-2d/(1 + E)$. Its middle entry prints as `-0.0000` because negating a
zero gives a negative zero.

[`stop_gradient`](../api/ryft/trait.StopGradient.html) returns its input unchanged and blocks the derivatives that would
flow through it. The reference is still an active input, so its gradient has the same shape as before, but it is zero. A
capture, in contrast, is not part of the active input and has no gradient at all. Prefer a capture for data such as
inputs and targets, and use `stop_gradient` for a value computed inside the function that must be treated as a constant.
[`StopGradients`](../api/ryft/trait.StopGradients.html) applies it to every leaf of a parameterized structure.

[`with_auxiliary_output`](../api/ryft/struct.DifferentiationBuilder.html#method.with_auxiliary_output) lets the function
return a pair. The first element is differentiated and the second is returned as it was computed, here the energy
$E = 5$. Use it to report intermediate results, such as the predictions behind a loss, without running the function a
second time. Rust cannot infer the type of the auxiliary output from the closure, so the program names it.

### When the Output Is Not a Scalar

The last call asks for the gradient of $x - r$, which has shape `[3]`. `gradient` requires a rank-0 scalar output. Even
a vector of shape `[1]` has rank 1 and fails this check. Ryft returns
[`DifferentiationError::NonScalarGradientOutput`][non-scalar] with the message on the last line. Sum the elements first
if you want the gradient of their sum.

[non-scalar]: ../api/ryft/enum.DifferentiationError.html#variant.NonScalarGradientOutput

For a vector output, call `vjp` and apply the pullback to a vector with one weight per output element. If the function
returns several arrays, pass a matching structure of cotangents, one array per output array. To push an input direction
forward instead, call `jvp`. To get every partial derivative of every output, see [Jacobians and
Hessians](jacobians-and-hessians.md).

## Further Examples

- [Jacobians and Hessians](jacobians-and-hessians.md) materializes all partial derivatives of a function with several
  outputs, in forward mode and in reverse mode, and reads second derivatives by parameter path.
- [Nested Differentiation and Other Transforms](nested-differentiation-and-other-transforms.md) differentiates a
  derivative and combines differentiation with batching and compilation.
- [Custom Derivatives](custom-derivatives.md) replaces the derivative rule of a function with your own.
- [Rematerialization](rematerialization.md) chooses which values reverse mode keeps and which it recomputes.
- [Differentiation and Sharding](differentiation-and-sharding.md) reads where the gradients of arrays split over
  several devices are placed and which collectives combine them.
- The API reference for [`differentiate_at`](../api/ryft/fn.differentiate_at.html) and
  [`DifferentiationBuilder`](../api/ryft/struct.DifferentiationBuilder.html) defines the contracts this chapter relies
  on, including captures and auxiliary outputs of any parameterized structure.
