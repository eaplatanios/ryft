# Optimizers

An optimizer turns gradients into changes to a model's parameters. Ryft returns those changes, called _updates_,
together with the state that the optimizer needs for its next step. You decide when to apply the updates and where to
keep the state.

This chapter moves a point in the plane toward $(3, 3)$ with Adam. The problem is small enough that you can check every
number by hand. It assumes you have read [Training a Network on XOR](xor.md), which follows one weight through its first
Adam update. You will follow the three calls of a training step through two updates, change the learning rate between
them, and then change the update rule itself in three ways: chain two rules, train only part of a model and accumulate
gradients across batches.

## Example

The point starts at $(x, y) = (0, 1)$. The loss is its squared distance to $(t, t)$ with target $t = 3$,

$$ L(x, y) = (x - t)^2 + (y - t)^2 , $$

whose gradient is $\big(2(x - t),\ 2(y - t)\big)$. The loss reaches zero at $(3, 3)$. Pick the backend you want to run.
Each choice has its own dependency entries and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

The dependencies are `ryft` and `ryft-optimizers`. Setting `default-features = false` on `ryft` runs the example without
XLA.

```toml
{{#include ../../generated/optimizers-point-reference.toml}}
```

```rust
{{#include ../../examples/optimizers/problem.rs:imports}}

{{#include ../../examples/optimizers/problem.rs:point}}

{{#include ../../examples/optimizers/problem.rs:coordinates}}

{{#include ../../examples/optimizers/reference.rs:main}}
```

### XLA

Add `features = ["xla"]` to the `ryft` dependency and keep the same optimizer dependency.

```toml
{{#include ../../generated/optimizers-point-xla.toml}}
```

The program adds one import. Its `coordinates` copies each coordinate to the host before reading it, and `main` places
the point and the target on a device. The optimizer calls are the same as in the reference program.

```rust
{{#include ../../examples/optimizers/xla.rs:imports}}
{{#include ../../examples/optimizers/problem.rs:imports}}

{{#include ../../examples/optimizers/problem.rs:point}}

{{#include ../../examples/optimizers/xla.rs:coordinates}}

{{#include ../../examples/optimizers/xla.rs:main}}
```

</div>

### What You Should See

`cargo run` prints the same lines on both backends.

```text
{{#include ../../examples/optimizers/output.txt}}
```

The program requires both coordinates to be within `0.001` of 3 after 200 updates. On the way, Adam overshoots, and at
step 50 the point is past the target in both coordinates.

`#[derive(Parameterized)]` makes `Point` a _parameterized structure_ whose _leaves_ are the two rank-0 arrays `x` and
`y`. Ryft names each leaf by its path from the root, `$.x` and `$.y`. The gradients, the updates and every statistic
that Adam keeps are structures with the same leaves.

Before the loop, [`initialize`](../api/ryft_optimizers/trait.Optimizer.html#tymethod.initialize) creates Adam's state
for `point`. On each iteration, [`update`](../api/ryft_optimizers/trait.Optimizer.html#tymethod.update) borrows the
point, consumes the gradients and the old state, and returns the updates and the next state. Adam needs no other
inputs, so the program passes empty [`UpdateArguments`](../api/ryft_optimizers/struct.UpdateArguments.html).

Import [`Optimizable`](../api/ryft_optimizers/trait.Optimizable.html) to call
[`point.apply_updates(updates)`](../api/ryft_optimizers/trait.Optimizable.html#method.apply_updates). It adds each
update to the leaf at the same path and returns the next point. Carry both the next point and the next state into
the following iteration.

## How Adam Chooses an Update

### The First Step

The first gradient is $(2(0 - 3),\ 2(1 - 3)) = (-6, -4)$. The two gradients differ in size, yet both coordinates move by
0.1.

| Leaf | Start | Gradient | First update | After the step |
|---|---:|---:|---:|---:|
| `$.x` | 0 | −6 | +0.1 | 0.1 |
| `$.y` | 1 | −4 | +0.1 | 1.1 |

As [The First Adam Update](xor.md#the-first-adam-update) derives, Adam's bias-corrected averages after one step are the
gradient $g$ and its square $g^2$. The first update is therefore $-\alpha\, g / (\lvert g \rvert + \epsilon)$, which is
the learning rate $\alpha = 0.1$ with the opposite sign of the gradient, up to the constant $\epsilon = 10^{-8}$.

### What the Second Step Remembers

The second update depends on what the state carries. To see it, keep `Point`, `loss` and `coordinates`, and replace the
imports and `main` with these excerpts. The program also lowers the learning rate for the second update, which the next
section explains.

```rust
{{#include ../../examples/optimizers/two_updates.rs:imports}}
```

```rust
{{#include ../../examples/optimizers/two_updates.rs:main}}
```

```text
{{#include ../../examples/optimizers/two_updates_output.txt}}
```

[`AdamState`](../api/ryft_optimizers/optimizers/adam/struct.AdamState.html) holds two running averages per leaf and two
step counts. With decay rates $\beta_1 = 0.9$ and $\beta_2 = 0.999$, the averages after step $k$ are

$$ m_k = \beta_1 m_{k-1} + (1 - \beta_1)\, g_k \qquad\qquad v_k = \beta_2 v_{k-1} + (1 - \beta_2)\, g_k^2 , $$

starting from zero. The first step leaves $m_1 = 0.1 \cdot (-6) = -0.6$ and $v_1 = 0.001 \cdot 36 = 0.036$ for `$.x`,
which are the first moments and second moments that the program prints. At $x = 0.1$ the second gradient is $-5.8$, so
$m_2 = 0.9 \cdot (-0.6) + 0.1 \cdot (-5.8) = -1.12$ and $v_2 = 0.999 \cdot 0.036 + 0.001 \cdot 33.64 = 0.069604$.

The state stores these averages before bias correction. Adam corrects them with the step count $k = 2$ when it computes
the update:

$$ \hat m_2 = \frac{m_2}{1 - \beta_1^2} = -5.895 \qquad \hat v_2 = \frac{v_2}{1 - \beta_2^2} = 34.82 \qquad
\frac{\hat m_2}{\sqrt{\hat v_2} + \epsilon} = -0.999 . $$

The ratio stays close to −1 because the gradients of both steps have the same sign and almost the same size. It shrinks
when the gradients change sign or become small, as they do near the target. That is why the state must survive from one
step to the next. A fresh state would make every update a first update of size $\alpha$.

### A Learning Rate That Changes

The two step counts are separate. Adam's count sets the bias correction. The count of the learning rate selects the rate
for the next update. A [`Schedule`](../api/ryft_optimizers/schedules/trait.Schedule.html) maps that count to a rate, and
the first update uses count 0. A plain `f64`, such as the `0.1` of the example, is a schedule that returns the same
value at every count.

[`LinearSchedule::new(0.1, 0.05, 1)`](../api/ryft_optimizers/schedules/struct.LinearSchedule.html) returns 0.1 at count
0 and moves to 0.05 in one step, where it stays. The second update is therefore $-0.05 \cdot (-0.999) = 0.04995$ for
`$.x`, half the size it would have been. With `LinearSchedule::new(0.1, 0.1, 1)`, which keeps the rate at 0.1, the same
program prints the second update `[0.09990, 0.09983]` and the same moments and counts. A schedule changes only the last
scaling of an update, never the averages. After two updates, both counts are 2, so a third update would use the rate at
count 2. The [`schedules`](../api/ryft_optimizers/schedules/index.html) module lists warmup, decay and cyclic schedules.

## Changing the Update Rule

### Chain Transformations

Without weight decay, Adam is itself two stages,
[`ScaleByAdam`](../api/ryft_optimizers/transformations/adam/struct.ScaleByAdam.html), which corrects both averages and
divides the first by the root of the second, and
[`ScaleBySchedule`](../api/ryft_optimizers/transformations/scaling/struct.ScaleBySchedule.html), which multiplies by the
negative learning rate. Every stage implements the same `Optimizer` trait, and
[`Chain`](../api/ryft_optimizers/combinators/chain/struct.Chain.html) passes the updates of one stage to the next as its
gradients. This excerpt limits the length of the gradient to 1 with
[`ClipByGlobalNorm`](../api/ryft_optimizers/transformations/clipping/struct.ClipByGlobalNorm.html) before a plain
gradient descent step with [`Sgd`](../api/ryft_optimizers/optimizers/sgd/struct.Sgd.html).

```rust
{{#include ../../examples/optimizers/chaining.rs:imports}}
```

```rust
{{#include ../../examples/optimizers/chaining.rs:main}}
```

```text
{{#include ../../examples/optimizers/chaining_output.txt}}
```

The gradient $(-6, -4)$ has length $\sqrt{52} \approx 7.21$. Clipping divides it by that length, and the descent step
multiplies by $-0.1$, which gives $(0.0832, 0.0555)$. Unlike Adam, this rule keeps the direction of the gradient.

The state of a chain is a pair, so its leaves start with `$.0` for the first stage and `$.1` for the second. Clipping
keeps no state, and `Sgd` without momentum keeps only the count of its learning rate. Appending a third stage with
[`then`](../api/ryft_optimizers/combinators/chain/struct.Chain.html#method.then) nests the pair, so the paths of the
first two stages move under `$.0`. A saved state can be restored only into a chain with the same stages and nesting.

### Train Only Some Leaves

Suppose you want to train `x` and keep `y` where it is. The obvious tool,
[`Masked`](../api/ryft_optimizers/combinators/masking/struct.Masked.html), applies an optimizer to the leaves that a
mask selects by path. It does not freeze the others. Their incoming updates pass through unchanged, and at the start of
a step those are the raw gradients.

```rust
{{#include ../../examples/optimizers/masking.rs:imports}}
```

```rust
{{#include ../../examples/optimizers/masking.rs:main}}
```

```text
{{#include ../../examples/optimizers/masking_output.txt}}
```

The masked update for `y` is −4, its gradient. Adding it would move `y` from 1 to −3, away from the target, and nothing
reports an error. If a leaf that should stay fixed changes after a step, or moves in the direction of its gradient,
check whether a mask passes its gradient through. The state shows the other side of the mask. Adam keeps averages only
for `$.x`, under the prefix `$.inner_state`.

To freeze a leaf, send it to a rule that returns zeros.
[`Partition::selective`](../api/ryft_optimizers/combinators/partition/struct.Partition.html#method.selective) does that
for the leaves its mask selects and trains all other leaves with the given optimizer. Within a chain,
[`Masked::freeze`](../api/ryft_optimizers/combinators/masking/struct.Masked.html#method.freeze) as the last stage zeros
the selected updates after the earlier stages have seen their gradients. `Masked` remains the right tool for a rule that
should add to the updates of some leaves only, such as weight decay on the weights of a layer and not on its bias.

### Accumulate Gradients Across Batches

When a batch is too large to process at once, you can split it and average the gradients of the parts before updating.
[`MultiSteps`](../api/ryft_optimizers/wrappers/accumulation/struct.MultiSteps.html) does this around another optimizer.
In this excerpt, the two parts of the batch pull the point toward $(2, 2)$ and $(4, 4)$. At $(0, 1)$ their gradients are
$(-4, -2)$ and $(-8, -6)$, and their average is the gradient $(-6, -4)$ of the original problem.

```rust
{{#include ../../examples/optimizers/accumulation.rs:imports}}
```

```rust
{{#include ../../examples/optimizers/accumulation.rs:main}}
```

```text
{{#include ../../examples/optimizers/accumulation_output.txt}}
```

The first call returns zero updates, keeps the running mean of the gradients in
[`MultiStepsState`](../api/ryft_optimizers/wrappers/accumulation/struct.MultiStepsState.html) and leaves Adam's state
alone. The second call completes the window of two. Adam takes one step with the mean, so its first moments are
$0.1 \cdot (-6, -4) = (-0.6, -0.4)$ and the update is the familiar $(0.1, 0.1)$. The accumulator then resets to zero for
the next window. Adam's step count and its learning rate schedule advance once per window, not once per call.

## Further Examples

- The [composition
  example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/optimizers/composition.rs) combines all
  three changes. It accumulates two batches, clips their mean, decays one leaf through a mask and schedules both the
  decay and the learning rate.
- [Checkpointing](checkpointing.md) saves the point together with the optimizer state, so that training can resume with
  the same averages and counts.
- [Training a Network on XOR](xor.md) uses the same three calls on a two-layer model.
- The API reference for [`combinators`](../api/ryft_optimizers/combinators/index.html) and
  [`wrappers`](../api/ryft_optimizers/wrappers/index.html) lists the other ways to select leaves and to control when an
  update runs.
