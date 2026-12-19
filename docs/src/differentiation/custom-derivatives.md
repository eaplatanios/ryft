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
\operatorname{softplus}(x) = \ln(1 + e^x) , \qquad
\frac{d}{dx} \operatorname{softplus}(x) = \frac{e^x}{1 + e^x} = \sigma(x) = \frac{1}{1 + e^{-x}} .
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
context of XLA arrays instead of the context of reference arrays. The functions and the composites are unchanged.

```rust
{{#include ../../examples/custom_derivatives/xla.rs:imports}}

{{#include ../../examples/custom_derivatives/softplus.rs:softplus}}

{{#include ../../examples/custom_derivatives/softplus.rs:softplus_jvp}}

{{#include ../../examples/custom_derivatives/xla.rs:main}}
```

</div>

### What You Should See

`cargo run` prints the same lines on both backends:

```text
{{#include ../../examples/custom_derivatives/output.txt}}
```

Differentiating `softplus` as written gives the right value, 100, and a NaN gradient. Both composites give the gradient
1, which is $\sigma(100)$ rounded to `F32`. At 0.5 the rule agrees with a central finite difference, and both are
$\sigma(0.5) \approx 0.6225$. The program checks that the two are within $10^{-3}$. The composite with only reverse mode
rules refuses forward mode with the error on the last line.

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
for some transforms. Every call and every transform without a rule runs the closure itself, the _primal_, with one
exception described below. The closure annotates its input with `ArrayTracer`, the tracer type that composites use for
the arrays of a backend. That annotation tells Rust which arrays the composite accepts and is why the alias differs
between the two programs.

[`with_jvp`](../api/ryft/struct.Composite.html#method.with_jvp) attaches a rule $(x, \dot x) \mapsto (y, \dot y)$ for
the Jacobian-Vector Product. Differentiation replays that rule instead of differentiating the primal. Forward mode uses
it directly, and reverse mode transposes the linear map $\dot x \mapsto \sigma(x)\,\dot x$ that it computes, so one rule
fixes both the gradient and the tangent. The rule is traced the first time a derivative needs it, so a program that is
never differentiated never runs it.

Ryft checks that the rule returns values with the right structure and types. It does not check that the rule computes
the derivative of the primal, or that its first output equals the primal's. Both are your responsibility, which is why
the program compares the rule with a finite difference at an input where `softplus` is accurate.

### Reverse Mode Rules and Residuals

[`with_vjp`](../api/ryft/struct.Composite.html#method.with_vjp) takes two closures instead of one. The forward rule
computes the output and the _residuals_, the values that the backward computation will need. The backward rule receives
the residuals and the weight $\bar y$ on the output, and returns the weight on the input:

$$
\text{forward:}\; x \mapsto (y, r) = (\operatorname{softplus}(x), \sigma(x)) \qquad
\text{backward:}\; (r, \bar y) \mapsto \bar x = r\,\bar y .
$$

Here the residual is $\sigma(x)$ itself, so the backward rule only multiplies. A residual is kept alive from the forward
computation until the backward computation runs. Choosing small residuals matters for memory, and
[Rematerialization](rematerialization.md) shows how to recompute values instead of keeping them.

Reach for reverse mode rules when only the backward computation is natural to write, for example when it solves a linear
system instead of differentiating through the steps of a solver. Prefer `with_jvp` when the function has a tangent you
can write, because that one rule covers every mode.

### Forward Mode Needs a JVP Rule

A composite with only reverse mode rules rejects forward mode. Ryft could differentiate the primal instead, but that
derivative might contradict the backward rule you wrote, so it reports an error rather than guess. The program catches
the error from `jvp` and prints it.

To support both modes, configure a forward mode rule as well, as in
`composite(...).with_jvp(softplus_jvp).with_vjp(...)`. Make that change to `reverse` and the `jvp` call returns the
tangent 1, so `expect_err` panics instead. `with_jvp_from_primal()` in place of `with_jvp(softplus_jvp)` also returns 1
here, because it differentiates the primal in forward mode, which survives this function as described above. Each mode
uses exactly one rule:

| Configuration | Forward mode | Reverse mode |
|---|---|---|
| Primal only | Derivative of the primal | Transposed derivative of the primal |
| `with_jvp` | JVP rule | Transposed JVP rule |
| `with_vjp` | Rejected | Forward and backward rules |
| `with_jvp` and `with_vjp` | JVP rule | Forward and backward rules |
| `with_jvp_from_primal` and `with_vjp` | Derivative of the primal | Forward and backward rules |

### Structural Zeros

An input that is not differentiated has a tangent that is zero before the rule runs. Ryft represents it as a _structural
zero_, a [`MaybeZero::Zero`](../api/ryft/enum.MaybeZero.html) that holds only the type of the zero, so that no array of
zeros is created. JAX calls this a symbolic zero, which is where the name
[`with_symbolic_zero_jvp`](../api/ryft/struct.Composite.html#method.with_symbolic_zero_jvp) comes from. That function
passes each tangent to the rule as a `MaybeZero`, so the rule can recognize a structural zero and skip the work it would
cause. The excerpt below differentiates $s \cdot \operatorname{softplus}(x)$ first with respect to $x$ alone, with the
scale $s = 3$ as a capture, and then with respect to both. To run it, add `Add`, `MaybeZero` and `Typed` to the imports
of the reference program, remove `softplus_jvp`, which it does not use, and replace `main` with:

```rust
{{#include ../../examples/custom_derivatives/symbolic_zeros.rs:main}}
```

```text
{{#include ../../examples/custom_derivatives/symbolic_zeros_output.txt}}
```

The capture's tangent reaches the rule as a structural zero, so the rule computes only the term
$s\,\sigma(x)\,\dot x = 3\,\sigma(0.5) \approx 1.8674$. Each pattern of zero tangents is traced as a separate version
of the rule, which is why the second request prints a second line. The rule returns `MaybeZero::Zero` for an output
only when no term contributes, which keeps that output's tangent structural for the transforms that consume it.
[`with_symbolic_zero_vjp`](../api/ryft/struct.Composite.html#method.with_symbolic_zero_vjp) does the same for a backward
rule, whose weights on unused outputs arrive as structural zeros.

## Further Examples

- [Rematerialization](rematerialization.md) decides which values reverse mode keeps for the backward computation, and
  explains how it treats composite calls.
- The [kernel rules example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/kernels/rules.rs) gives
  a kernel a JVP rule with `composite`, so that Ryft can differentiate a call it cannot look inside.
- The API reference for [`composite`](../api/ryft/fn.composite.html#transform-semantics) explains how composites
  interact with batching, partial evaluation and rematerialization, and lists the remaining configurations, including
  batching rules.
