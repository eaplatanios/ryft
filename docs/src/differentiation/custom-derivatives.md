# Custom Derivatives

Sometimes a function computes the right value but its automatic derivative does not. Ryft lets you keep the function and
supply the derivative yourself. Below, a gradient that comes out as NaN is replaced by a rule that gives the correct
answer, the rule is checked against a finite difference, and the same derivative is written a second way for reverse
mode alone.

This chapter assumes you have read [Differentiation](differentiation.md), which introduces `gradient`, forward mode
with `jvp`, reverse mode with `vjp`, and captures. You will attach a forward mode rule with `with_jvp`, attach reverse
mode rules and their saved values with `with_vjp`, see the error that a reverse mode rule gives in forward mode, and
write a rule that skips the work for inputs whose tangents are known to be zero.

## Softplus and Its Derivative

The function is _softplus_, a smooth version of $\max(x, 0)$ that is common as an activation function. Its derivative is
the logistic function $\sigma$:

$$
\begin{aligned}
\operatorname{softplus}(x) &= \ln(1 + e^x) , \\
\frac{d}{dx} \operatorname{softplus}(x) &= \frac{e^x}{1 + e^x} \\
&= \sigma(x) = \frac{1}{1 + e^{-x}} .
\end{aligned}
$$

For large $x$, $e^x$ overflows. In `F32` the largest finite value is about $3.4 \times 10^{38} \approx e^{88.7}$, so
$e^{100}$ is $\infty$ and $\ln(1 + e^{100})$ is $\infty$ as well, while the true value is $100 + \ln(1 + e^{-100})$,
which rounds to 100. The program therefore returns $x$ itself above 30, where the two agree to `F32` precision:

```rust
{{#include ../../examples/custom_derivatives/softplus.rs:softplus}}
```

The value is now right at large inputs as well. The derivative of this function is not, as the example shows. The second
function is the rule that will replace it. It returns the value together with the _tangent_, the derivative times the
input direction $\dot x$, and it computes $\sigma(x)$ with `logistic`, which stays finite for every $x$:

```rust
{{#include ../../examples/custom_derivatives/softplus.rs:softplus_jvp}}
```

## Example

The functions and the calculation are the same on both backends. Each choice has its own dependency entries and a
complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The only dependency is `ryft`. Setting `default-features = false` runs the example without XLA.

```toml
{{#include ../../generated/custom-derivatives-reference.toml}}
```

```rust
{{#include ../../examples/custom_derivatives/reference.rs:imports}}

{{#include ../../examples/custom_derivatives/softplus.rs:softplus}}

{{#include ../../examples/custom_derivatives/softplus.rs:softplus_jvp}}

{{#include ../../examples/custom_derivatives/reference.rs:main}}
```

### XLA

Add `features = ["xla"]` to the `ryft` dependency. The first build downloads a native library of about 160 MB unless a
copy is already cached.

```toml
{{#include ../../generated/custom-derivatives-xla.toml}}
```

The program places its inputs on a device and copies each result to the host before reading it. `ArrayTracer` names the
tracer type that the composite and its rules receive for XLA arrays. The functions and the composites are unchanged.

```rust
{{#include ../../examples/custom_derivatives/xla.rs:imports}}

{{#include ../../examples/custom_derivatives/softplus.rs:softplus}}

{{#include ../../examples/custom_derivatives/softplus.rs:softplus_jvp}}

{{#include ../../examples/custom_derivatives/xla.rs:main}}
```

</div>

### What You Should See

On either backend, compare the automatic gradient with the two custom gradients. The last two lines show why forward
mode fails with a reverse mode rule alone and the tangent after the program adds a forward rule.

```text
{{#include ../../examples/custom_derivatives/output.txt}}
```

Differentiating `softplus` as written gives the right value, 100, and a NaN gradient. Both composites give the gradient
1, which is $\sigma(100)$ rounded to `F32`. At 0.5 the rule agrees with a central finite difference, and both are
$\sigma(0.5) \approx 0.6225$. The program checks that the two are within $10^{-3}$.

## How a Custom Derivative Works

### Where the NaN Comes From

Reverse mode starts from a weight of 1 on the output and passes weights backward through each operation. `select` sends
the weight 1 to $x$, the branch it chose, and 0 to the branch it discarded. The derivative of $\ln(1 + u)$ multiplies
that 0 by $1 / (1 + u)$, which is still 0, but the derivative of $u = e^x$ then multiplies it by $e^{100} = \infty$, and
$0 \cdot \infty$ is NaN. The total is $1 + \text{NaN} = \text{NaN}$. The discarded branch was never used for the value,
yet its derivative still reaches the gradient.

Forward mode happens to survive this function. The tangent of the discarded branch is also NaN, but `select` drops it,
and `jvp` of `softplus` as written at 100 returns 1. That depends on how the operations combine, and a rule should not
rely on it.

### A JVP Rule Serves Both Modes

[`composite`](../api/ryft/fn.composite.html) turns a closure into a _composite_, a function that carries its own rules
for some transforms. The closure defines the _primal_, the function you want to evaluate. Its `ArrayTracer` annotation
tells Rust which backend's arrays the composite accepts. That is why the alias differs between the two programs.

[`with_jvp`](../api/ryft/struct.Composite.html#method.with_jvp) attaches a rule $(x, \dot x) \mapsto (y, \dot y)$ for
the Jacobian-Vector Product. Differentiation replays that rule instead of differentiating the primal. Forward mode uses
it directly, and reverse mode transposes the linear map $\dot x \mapsto \sigma(x)\,\dot x$ that it computes, so one rule
fixes both the gradient and the tangent. The rule is traced the first time a derivative needs it, so a program that is
never differentiated never runs it.

Ryft checks the structure and types of the outputs. You must ensure that the first output equals the primal and the
second is its derivative applied to the input direction. In particular, the second output must be linear in that
direction. Doubling the tangent must double the resulting tangent while leaving the primal unchanged. The example also
compares the rule with a finite difference at an input where `softplus` is accurate.

### Reverse Mode Rules and Residuals

[`with_vjp`](../api/ryft/struct.Composite.html#method.with_vjp) takes two closures instead of one. The forward rule
computes the output and the _residuals_, the values that the backward computation will need. Here it returns a pair
$(y, r)$ containing the output and one residual. The backward rule receives $r$ and the weight $\bar y$ on the output
and returns the weight $\bar x$ on the input.

$$
\begin{gathered}
x \mapsto (\operatorname{softplus}(x), \sigma(x)) , \\
(r, \bar y) \mapsto r\,\bar y .
\end{gathered}
$$

Here the residual is $\sigma(x)$ itself, so the backward rule only multiplies. A residual is kept alive from the forward
computation until the backward computation runs. Choosing small residuals matters for memory, and
[Rematerialization](rematerialization.md) shows how to recompute values instead of keeping them.

Reach for reverse mode rules when only the backward computation is natural to write, for example when it solves a linear
system instead of differentiating through the steps of a solver. Prefer `with_jvp` when the function has a tangent you
can write, because that one rule covers every mode.

### Calling Kernels From a Rule

Suppose a kernel squares each sample in place. Ryft cannot derive a pullback for an `inout` parameter. Wrap the call
in `composite` and use `with_vjp`. The forward rule can call the kernel and return the squares together with the
original samples as its residual. The backward rule multiplies the weight on each square by twice the original sample.
Saving only the squares would lose the sign. For a weight of 1, both $-2$ and $2$ give a square of 4, but their
gradients are $-4$ and $4$.

Both rules can call kernels in a [host program][host-kernels] over `KernelOperation` without an extension. Build the
composite in the program that calls the kernel. Ryft rejects `KernelOperation::Composite` and
`KernelOperation::CompositeTranspose` inside a kernel body and cannot serialize either instruction. A composite carried
by `KernelOperation::Portable` only has array rules and cannot be differentiated in this program.

If the backward rule calls a kernel that visits many tiles, you can [inline a tile pullback][tile-pullback] inside that
kernel. The rule then controls which values to save across the two passes, while the kernel controls how to sum the
contributions from different tiles.

[host-kernels]: ../kernels/using-kernels-in-programs.md#differentiating-the-whole-program-on-the-host
[tile-pullback]: ../kernels/using-kernels-in-programs.md#inlining-a-tile-pullback

### Forward Mode Needs a JVP Rule

A composite with only reverse mode rules rejects forward mode differentiation through an active input. Automatically
differentiating its primal could contradict the backward rule you wrote. The program catches this error from `jvp` and
prints it.

The program then calls `reverse.with_jvp_from_primal()` to derive the forward rule explicitly and keep the custom
reverse rule. The last assertion checks that the tangent is 1. To provide the rule yourself, replace
`reverse.with_jvp_from_primal()` with `reverse.with_jvp(softplus_jvp)` and update the label in the final `println!`. The
same assertion should pass.

The table shows which rule applies to an active input of an unnamed composite such as `softplus`.

| Configuration | Forward mode | Reverse mode |
|---|---|---|
| Primal only | Derivative of the primal | Transposed derivative of the primal |
| `with_jvp` | JVP rule | Transposed JVP rule |
| `with_vjp` | Rejected | Forward and backward rules |
| `with_jvp` and `with_vjp` | JVP rule | Forward and backward rules |
| `with_jvp_from_primal` and `with_vjp` | Derivative of the primal | Forward and backward rules |

A [named composite](../extending/lowering-rules-and-runtime-extensions.md#replacing-a-named-composite) requires an
explicit choice. Differentiation fails when the named composite has no derivative rule. Add `with_jvp_from_primal()` to
differentiate its body or supply custom rules.

### Structural Zeros

When Ryft knows a tangent is zero before it evaluates the rule, it can represent the tangent as a _structural zero_.
[`MaybeZero::Zero`](../api/ryft/enum.MaybeZero.html) holds just the type, which avoids allocating an array of zeros. An
array that happens to be filled with zeros still counts as a value, because Ryft knows a structural zero from the
program alone, without reading any element. JAX calls a structural zero a symbolic zero, which explains the name
[`with_symbolic_zero_jvp`](../api/ryft/struct.Composite.html#method.with_symbolic_zero_jvp).

This rule receives each tangent as a `MaybeZero`. For $s \cdot \operatorname{softplus}(x)$, the product rule gives two
terms, $\dot s \cdot \operatorname{softplus}(x)$ and $s\,\sigma(x)\,\dot x$. First hold $s = 3$ fixed as a capture and
differentiate with respect to $x$ alone. Which term can you skip? Then differentiate with respect to both inputs.

<details>
<summary>Complete Reference Program for Structural Zeros</summary>

```toml
{{#include ../../generated/custom-derivatives-symbolic-zeros.toml}}
```

```rust
{{#include ../../examples/custom_derivatives/symbolic_zeros.rs:imports}}

{{#include ../../examples/custom_derivatives/softplus.rs:softplus}}

{{#include ../../examples/custom_derivatives/symbolic_zeros.rs:main}}
```

</details>

Compare the `rule traced` lines. Only the scale tangent changes from a structural zero to a value.

```text
{{#include ../../examples/custom_derivatives/symbolic_zeros_output.txt}}
```

With a captured scale, the rule skips the first term and keeps $s\,\sigma(x)\,\dot x$. A unit direction gives
$3\,\sigma(0.5) \approx 1.8674$. The rule still computes the primal. Making the scale active adds the derivative
$\operatorname{softplus}(0.5) \approx 0.9741$ with respect to the scale and leaves the derivative with respect to $x$
unchanged. The program checks both.

Ryft traces the rule separately for the two patterns of structural zeros above, which explains the two `rule traced`
lines. If both input tangents are structural zeros, Ryft can skip this rule entirely, compute the primal and keep the
output tangent as a structural zero. Returning `MaybeZero::Zero` when neither term contributes preserves that
information if the rule does run.

[`with_symbolic_zero_vjp`](../api/ryft/struct.Composite.html#method.with_symbolic_zero_vjp) lets a backward rule receive
the weights on unused outputs as structural zeros.

## Further Examples

- [Rematerialization](rematerialization.md) decides which values reverse mode keeps for the backward computation, and
  explains how it treats composite calls.
- The [kernel rules example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/rules.rs) gives
  a square kernel a JVP rule with `composite`. It computes both results with ordinary array operations. Compare it with
  the [kernels that Ryft derives](../kernels/using-kernels-in-programs.md#differentiating-a-kernel) without a rule.
- The API reference for [`composite`](../api/ryft/fn.composite.html#transform-semantics) explains how composites
  interact with batching, partial evaluation and rematerialization, and lists the remaining configurations, including
  batching rules.
