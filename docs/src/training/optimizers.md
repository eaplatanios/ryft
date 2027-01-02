# Optimizers

An optimizer turns gradients into changes to a model's parameters. Ryft returns those changes, called _updates_,
together with the state that the optimizer needs for its next step. You decide when to apply the updates and where to
keep the state.

In [Training a Network on XOR](xor.md), you followed one weight through its first Adam update. Here you will move a
point toward $(3, 3)$ and work out the *second* update by hand. Then you will change the learning rate, chain two rules,
train only part of a model and accumulate gradients across batches.

## Example

The point starts at $(x, y) = (0, 1)$. The loss is its squared distance to $(t, t)$ with target $t = 3$,

$$ L(x, y) = (x - t)^2 + (y - t)^2 , $$

whose gradient is $\big(2(x - t),\ 2(y - t)\big)$. The loss reaches zero at $(3, 3)$. Pick the backend you want to run.
Each choice has its own dependency entries and a complete program for `src/main.rs`.

<div class="tabs" data-tabs-key="backend">

### Reference

Enable the `optimizers` feature of `ryft`. Set `default-features = false` to run the example without XLA.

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

Enable both `optimizers` and `xla` on `ryft`.

```toml
{{#include ../../generated/optimizers-point-xla.toml}}
```

The program adds one import. Its `coordinates` copies each coordinate to the host before reading it, and `main` places
the point and the target on a device. The optimizer calls are the same as in the reference program.

```rust
{{#include ../../examples/optimizers/xla.rs:imports}}

{{#include ../../examples/optimizers/problem.rs:point}}

{{#include ../../examples/optimizers/xla.rs:coordinates}}

{{#include ../../examples/optimizers/xla.rs:main}}
```

</div>

### What You Should See

The reference program and XLA CPU printed the same lines with `cargo run`.

```text
{{#include ../../examples/optimizers/output.txt}}
```

The program requires both coordinates to be within `0.001` of 3 after 200 updates. On the way, Adam overshoots, and at
step 50 the point is past the target in both coordinates.

`#[derive(Parameterized)]` makes `Point` a _parameterized structure_ with two parameters, the rank-0 arrays `x` and `y`.
Their paths from the root are `$.x` and `$.y`. The gradients, updates and each of Adam's two running averages have the
same structure as `Point`. Adam also keeps two counts shared by both coordinates.

Before the loop, [`initialize`](../api/ryft_optimizers/trait.Optimizer.html#tymethod.initialize) creates Adam's state
for `point`. On each iteration, [`update`](../api/ryft_optimizers/trait.Optimizer.html#method.update) borrows the point,
consumes the gradients and the old state, and returns the update and the next state. Adam takes the gradients directly.

Use [`UpdateArguments`](../api/ryft_optimizers/struct.UpdateArguments.html) to pass the current loss to rules such as
[`ReduceOnPlateau`](../api/ryft_optimizers/transformations/plateau/struct.ReduceOnPlateau.html). Keep both results of
`value_and_gradient` as `(loss, gradients)`. Set `arguments` to `UpdateArguments::new(gradients).with_value(&loss)?` and
call `optimizer.update(&point, arguments, state)?`. The call to `with_value` checks that the loss is a rank-0 signed
floating-point array.

Import [`Optimizable`](../api/ryft_optimizers/trait.Optimizable.html) to call
[`point.apply_update(update)`](../api/ryft_optimizers/trait.Optimizable.html#method.apply_update). It adds each change
to the parameter at the same path and returns the next point. Carry both the next point and the next state into the
following iteration.

## How Adam Chooses an Update

### The First Step

The first gradient is $(2(0 - 3),\ 2(1 - 3)) = (-6, -4)$. The two entries differ in size, yet both coordinates move by
about 0.1.

| Parameter | Start | Gradient | First update | After the step |
|---|---:|---:|---:|---:|
| `$.x` | 0 | −6 | +0.1 | 0.1 |
| `$.y` | 1 | −4 | +0.1 | 1.1 |

As [The First Adam Update](xor.md#the-first-adam-update) derives, Adam's bias-corrected averages after one step are the
gradient $g$ and its square $g^2$. The first update is therefore $-\alpha\, g / (\lvert g \rvert + \epsilon)$, which is
close to the learning rate $\alpha = 0.1$ here because both gradient magnitudes are much larger than
$\epsilon = 10^{-8}$.

### What the Second Step Remembers

The second gradient for `x` is $-5.8$. How much of the first gradient, $-6$, still influences the update? Run two steps
and inspect the averages that Adam keeps. This program halves the learning rate after the first step so you can see
where the rate enters the calculation.

The rest of this chapter uses **Reference**. If you started with XLA, replace the dependencies and the entire program
with the ones below. The `coordinates` function here reads a `Point<Array>` directly on the host.

<details>
<summary>Complete Reference Program for Two Adam Updates</summary>

```toml
{{#include ../../generated/optimizers-point-two-updates.toml}}
```

```rust
{{#include ../../examples/optimizers/two_updates.rs:imports}}

{{#include ../../examples/optimizers/problem.rs:point}}

{{#include ../../examples/optimizers/problem.rs:coordinates}}

{{#include ../../examples/optimizers/two_updates.rs:main}}
```

</details>

`cargo run` prints the gradients, updates and state for both steps.

```text
{{#include ../../examples/optimizers/two_updates_output.txt}}
```

[`AdamState`](../api/ryft_optimizers/optimizers/adam/struct.AdamState.html) holds two running averages per parameter and
two shared step counts. With decay rates $\beta_1 = 0.9$ and $\beta_2 = 0.999$, the averages after step $k$ are

$$
\begin{aligned}
m_k &= \beta_1 m_{k-1} + (1 - \beta_1)\, g_k , \\
v_k &= \beta_2 v_{k-1} + (1 - \beta_2)\, g_k^2 ,
\end{aligned}
$$

starting from zero. The first step leaves $m_1 = 0.1 \cdot (-6) = -0.6$ and $v_1 = 0.001 \cdot 36 = 0.036$ for `$.x`,
which are the first moments and second moments that the program prints. At $x = 0.1$ the second gradient is $-5.8$, so
$m_2 = 0.9 \cdot (-0.6) + 0.1 \cdot (-5.8) = -1.12$ and $v_2 = 0.999 \cdot 0.036 + 0.001 \cdot 33.64 = 0.069604$.

The state stores these averages before bias correction. Adam corrects them with the step count $k = 2$ when it computes
the update.

$$
\begin{gathered}
\hat m_2 = \frac{m_2}{1 - \beta_1^2} \approx -5.895 , \\
\hat v_2 = \frac{v_2}{1 - \beta_2^2} \approx 34.82 , \\
\frac{\hat m_2}{\sqrt{\hat v_2} + \epsilon} \approx -0.99897 .
\end{gathered}
$$

The ratio stays close to −1 because the gradients of both steps have the same sign and almost the same size. The same
calculation for `y` gives $-0.99834$. Near the target, gradients of opposite signs can cancel in the first moment while
their squares still contribute to the second. The updates can then shrink. Resetting Adam loses that history.

### A Learning Rate That Changes

The two step counts are separate. Adam's count sets the bias correction. The count of the learning rate selects the rate
for the next update. A [`Schedule`](../api/ryft_optimizers/schedules/trait.Schedule.html) maps that count to a rate, and
the first update uses count 0. A plain `f64`, such as the `0.1` of the example, is a schedule that returns the same
value at every count.

[`PolynomialSchedule::linear(0.1, second_rate, 1)`][linear] starts at 0.1 and reaches `second_rate` in one step, where
it stays. For `$.x`, the second update is therefore $-0.05 \cdot (-0.99897) \approx 0.04995$.

[linear]: ../api/ryft_optimizers/schedules/struct.PolynomialSchedule.html#method.linear

Change `let second_rate = 0.05;` to `let second_rate = 0.1;`. Predict which lines will change before running again. The
second update doubles to `[0.09990, 0.09983]` and the point reaches `[0.19990, 1.19983]`. The assertions use the new
rate. Both runs see the same gradients through step 2, so the moments and counts agree. At step 3 they would evaluate
the gradient at different points, and the moments could diverge. The
[`schedules`](../api/ryft_optimizers/schedules/index.html) module lists warmup, decay and cyclic schedules.

## Changing the Update Rule

Each experiment starts at the same point, $(0, 1)$, and uses the same squared distance for the loss. Expand the program
you want to try, copy its dependencies and complete `src/main.rs`, then use `cargo run`. If you already ran the
[two-update program](#what-the-second-step-remembers), you can keep its dependencies and replace just `src/main.rs`.

### Chain Transformations

Without weight decay, Adam is itself two stages,
[`ScaleByAdam`](../api/ryft_optimizers/transformations/adam/struct.ScaleByAdam.html), which corrects both averages and
divides the first by the square root of the second plus $\epsilon$, and
[`ScaleBySchedule`](../api/ryft_optimizers/transformations/scaling/struct.ScaleBySchedule.html), which multiplies by the
negative learning rate. Each stage implements `Optimizer`.
[`Chain`](../api/ryft_optimizers/combinators/chain/struct.Chain.html) calls
[`transform`](../api/ryft_optimizers/trait.Optimizer.html#tymethod.transform) on each stage in order, passing the
updates from one stage to the next. This program limits the length of the gradient to 1 with
[`ClipByGlobalNorm`](../api/ryft_optimizers/transformations/clipping/struct.ClipByGlobalNorm.html) before a plain
gradient descent step with [`Sgd`](../api/ryft_optimizers/optimizers/sgd/struct.Sgd.html).

Inside `shard_map`, each device clips its local gradients by default. If the model is sharded along `model`, use
[`ClipByGlobalNorm::new(1.0)?.with_mesh_axes(["model"])?`][mesh-clipping] to share one clipping factor. Enable
manual variation checking so that replicated gradients count once and disjoint shards contribute to the same norm.
Sum partial gradients from different data batches before clipping.

[mesh-clipping]: ../api/ryft_optimizers/transformations/clipping/struct.ClipByGlobalNorm.html#method.with_mesh_axes

<details>
<summary>Complete Reference Program for Clipping Before Gradient Descent</summary>

```toml
{{#include ../../generated/optimizers-point-chain.toml}}
```

```rust
{{#include ../../examples/optimizers/chaining.rs:imports}}

{{#include ../../examples/optimizers/problem.rs:point}}

{{#include ../../examples/optimizers/problem.rs:coordinates}}

{{#include ../../examples/optimizers/chaining.rs:main}}
```

</details>

Which stage of the chain contributes the only state leaf? Look for its index in the path on the second line.

```text
{{#include ../../examples/optimizers/chaining_output.txt}}
```

The gradient $(-6, -4)$ has length $\sqrt{52} \approx 7.21$. Clipping divides it by that length, and the descent step
multiplies by $-0.1$, which gives $(0.0832, 0.0555)$. Clipping preserves the gradient's direction. The update points
directly downhill because `Sgd` reverses that direction.

The state of a chain is a pair, so the paths to its leaves start with `$.0` for the first stage and `$.1` for the
second. Clipping keeps no state, and `Sgd` without momentum keeps only the count of its learning rate. Appending a third
stage with [`then`](../api/ryft_optimizers/combinators/chain/struct.Chain.html#method.then) nests the pair, so the paths
of the first two stages move under `$.0`. Recreate the same stages in the same order and nesting when you resume
training. Two different rules can have identical state paths, so a successful load alone cannot tell you that the rule
matches.

### Train Only Some Parameters

Suppose you want to train `x` and keep `y` fixed.
[`Masked`](../api/ryft_optimizers/combinators/masking/struct.Masked.html) applies an optimizer to the parameters its
mask selects by path. For every other parameter, it passes the incoming update through unchanged. At the start of a
step, that update is the raw gradient.

<details>
<summary>Complete Reference Program for Masking and Freezing</summary>

```toml
{{#include ../../generated/optimizers-point-mask.toml}}
```

```rust
{{#include ../../examples/optimizers/masking.rs:imports}}

{{#include ../../examples/optimizers/problem.rs:point}}

{{#include ../../examples/optimizers/problem.rs:coordinates}}

{{#include ../../examples/optimizers/masking.rs:main}}
```

</details>

Compare the second coordinate of the two updates. Which one would leave `y` at 1?

```text
{{#include ../../examples/optimizers/masking_output.txt}}
```

The masked update for `y` is −4, its gradient. Adding it would move `y` from 1 to −3, away from the target, and nothing
reports an error. If a parameter that should stay fixed changes after a step or moves in the direction of its gradient,
check whether a mask passes its gradient through. The state paths show that Adam keeps averages only for `$.x`, under
the prefix `$.inner_state`.

To freeze a parameter, give it a zero update.
[`Partition::selective`](../api/ryft_optimizers/combinators/partition/struct.Partition.html#method.selective) freezes
the parameters its mask selects and trains the rest with the given optimizer. In a chain, put
[`Masked::freeze`](../api/ryft_optimizers/combinators/masking/struct.Masked.html#method.freeze) last to zero the
selected updates after earlier stages have seen their gradients. Use `Masked` when a rule should change only some
updates. For example, apply weight decay to a layer's weights while leaving its bias update unchanged.

### Accumulate Gradients Across Batches

When a batch is too large to process at once, split it into equal parts.
[`MultiSteps`](../api/ryft_optimizers/combinators/accumulation/struct.MultiSteps.html) averages their gradients before
passing them to the optimizer. In this program, the two parts of the batch pull the point toward $(2, 2)$ and $(4, 4)$.
At $(0, 1)$ their gradients are $(-4, -2)$ and $(-8, -6)$, and their average is the gradient $(-6, -4)$ of the original
problem.

<details>
<summary>Complete Reference Program for Gradient Accumulation</summary>

```toml
{{#include ../../generated/optimizers-point-accumulation.toml}}
```

```rust
{{#include ../../examples/optimizers/accumulation.rs:imports}}

{{#include ../../examples/optimizers/problem.rs:point}}

{{#include ../../examples/optimizers/problem.rs:coordinates}}

{{#include ../../examples/optimizers/accumulation.rs:main}}
```

</details>

Follow the first gradient into the accumulator. When do Adam's first moments change?

```text
{{#include ../../examples/optimizers/accumulation_output.txt}}
```

The first call returns zero updates, keeps the running mean of the gradients in
[`MultiStepsState`](../api/ryft_optimizers/combinators/accumulation/struct.MultiStepsState.html) and leaves Adam's state
alone. The second call completes the window of two. Adam takes one step with the mean, so its first moments are
$0.1 \cdot (-6, -4) = (-0.6, -0.4)$ and the update is the familiar $(0.1, 0.1)$. The accumulator then resets to zero for
the next window. Adam's step count and its learning rate schedule advance once per window.

What if the first part has eight examples with target 2 and the last has just one with target 4? For a mean loss, the
two gradients in the output stay the same. `MultiSteps` gives each call equal weight, so that last example would
contribute half the gradient. Its share of the full batch should be $1/9$. The correct mean is

$$ \frac{8(-4, -2) + (-8, -6)}{9} = \frac{(-40, -22)}{9} . $$

The second loop multiplies the two mean losses by $8/9$ and $1/9$ before differentiation. With
`with_gradient_mean(false)`, `MultiSteps` adds the resulting gradients. The last line shows the first moments,
`[-0.4444, -0.2444]`, one tenth of the correct gradient. Try removing `.with_gradient_mean(false)`. Averaging the two
weighted contributions divides the gradient by two again, so the moments halve and the final check fails. Restore the
call to sum the contributions. If you pad the last part, exclude the padding from both the loss and the count, as in [A
Complete Training Loop](complete-training-loop.md#handling-a-short-mini-batch).

## Further Examples

- The [composition
  example](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/optimizers/composition.rs) combines all
  three changes. It accumulates two batches, clips their mean, uses a mask to decay only the weight and schedules both
  the decay and the learning rate.
- [Checkpointing](checkpointing.md) saves the point together with the optimizer state, so that training can resume with
  the same averages and counts.
- [Training a Network on XOR](xor.md) uses the same three calls on a two-layer model.
- The [`combinators` API reference](../api/ryft_optimizers/combinators/index.html) lists other ways to select
  parameters and control when an optimizer advances its state.
