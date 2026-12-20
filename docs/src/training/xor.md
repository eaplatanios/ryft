# Training a Network on XOR

Given two numbers, each either −1 or 1, predict 1 when their signs differ and −1 when they match. There are only four
possible inputs, so you can check the entire result by eye, including the order of the predictions.

This tutorial trains a two-layer network on that problem with Adam. It assumes you have run the
[Introduction](../index.md) and know what a gradient is. You will see how the model's structure determines the structure
of its gradients, follow one weight through its first update, and run the same loop on built-in arrays and with XLA.

## The Problem

Draw the four inputs on a square. The two examples with target 1 sit on one diagonal and the two with target −1 sit on
the other.

```text
                 x₂
                 │
   target  1     │     target −1
     (−1, 1)     │     (1, 1)
                 │
  ───────────────┼─────────────── x₁
                 │
     (−1, −1)    │     (1, −1)
   target −1     │     target  1
```

A straight line cannot put both positive examples on one side and both negative examples on the other. A linear model
predicts the sign of $w_1 x_1 + w_2 x_2 + b$, where $w_1$ and $w_2$ are its weights and $b$ is its bias. The two
positive examples require

$$
\begin{aligned}
-w_1 + w_2 + b &> 0 \\
w_1 - w_2 + b &> 0 ,
\end{aligned}
$$

and adding the two inequalities gives $b > 0$. The two negative examples require

$$
\begin{aligned}
-w_1 - w_2 + b &< 0 \\
w_1 + w_2 + b &< 0 ,
\end{aligned}
$$

and adding those gives $b < 0$. No choice of weights satisfies both. The hidden layer in the model below gives it a
non-linear way to combine its inputs.

## Example

The model, the loss and the training loop are the same on both backends. Pick the backend you want to run. Each choice
has its own dependency entries and a complete program for `src/main.rs`. Start with the reference version if you have
not built Ryft with XLA before.

<div class="tabs" data-tabs-key="backend">

### Reference

The dependencies are `ryft` and `ryft-optimizers`. Setting `default-features = false` on `ryft` runs the example without
XLA.

```toml
{{#include ../../generated/xor-reference.toml}}
```

```rust
{{#include ../../examples/xor/model.rs:imports}}

{{#include ../../examples/xor/model.rs:model}}

{{#include ../../examples/xor/reference.rs:main}}
```

### XLA

Add `features = ["xla"]` to the `ryft` dependency and keep the same optimizer dependency. The first build downloads a
native library of about 160 MB unless a copy is already cached.

```toml
{{#include ../../generated/xor-xla.toml}}
```

The program adds one import and replaces `main`. `Linear`, `Mlp`, `loss` and `xor_problem` are unchanged. [What Changes
with XLA](#what-changes-with-xla) explains the two places where `main` differs.

```rust
{{#include ../../examples/xor/xla.rs:imports}}
{{#include ../../examples/xor/model.rs:imports}}

{{#include ../../examples/xor/model.rs:model}}

{{#include ../../examples/xor/xla.rs:main}}
```

</div>

### What You Should See

The reference program and the XLA CPU program print these lines with `cargo run`.

```text
{{#include ../../examples/xor/output.txt}}
```

Treat this as representative output. The program itself requires all four predictions to be within `0.01` of their
targets. The loss shown at step 0 is the loss of the initial model, even though the line is printed after the first
update. The predictions use the model after 200 updates. A displayed loss of `0.0000` can still be positive.

`#[derive(Parameterized)]` lets Ryft visit all four arrays inside the two layers.
[`value_and_gradient`](../api/ryft/struct.DifferentiationBuilder.html#method.value_and_gradient) returns both a scalar
loss and an `Mlp` that holds the gradient for each of those arrays. Changing the forward function changes what Ryft
differentiates. Adam uses these gradients together with the model and its running state.

## How a Training Step Works

### From Two Inputs to One Prediction

This excerpt from the program shows how the two layers compute a prediction.

```rust
{{#include ../../examples/xor/model.rs:forward}}
```

Each row of `inputs` is a different example. A bias has one entry per output feature and broadcasts across the four
rows. With the initial weights, the first hidden value for the input `[-1, -1]` is
$\tanh(-0.5 + 0.3 + 0) = \tanh(-0.2) \approx -0.197$. Changing the number of rows changes the batch size and leaves the
layer parameters alone.

| Expression | What happens | Result shape |
|---|---|---|
| `inputs` | Stack the four pairs of signs. | `[4, 2]` |
| `hidden.forward`, then `tanh` | Multiply by `[2, 4]` weights, add `[4]` bias and apply the non-linearity. | `[4, 4]` |
| `output.forward` | Multiply by `[4, 1]` weights and add `[1]` bias. | `[4, 1]` |
| `loss` | Subtract `[4, 1]` targets, square each error and average over both axes. | `[]` |

### From a Loss to the Next Model

[`differentiate_at`](../api/ryft/fn.differentiate_at.html) selects the model as the value to differentiate with respect
to. `with_captures` passes the inputs and targets to the calculation without asking for their gradients. These values
can change across calls, and taking a capture does not make a value a compile-time constant. The clones let the program
keep values that a consuming call or an arithmetic operator takes by value.

```text
model, inputs, targets  ──►  loss and gradients   ──►  loss for logging
                                   │ gradients
                                   ▼
model, Adam state       ──►  optimizer.update    ──►  next Adam state
                                   │ update
                                   ▼
model                   ──►  model.apply_update  ──►  next model
```

`optimizer.update` borrows the model, consumes the gradients and old state and returns the update and the next state.
Import `Optimizable` to call `model.apply_update(update)`, which adds each change to the corresponding parameter. Carry
the resulting model and the next state into the following iteration.

### The First Adam Update

Follow the entry at `[0, 0]` of `model.hidden.weights`, which starts at 0.5. Adam keeps two running averages per
parameter element, one of the gradient $g$ and one of its square. With decay rates $\beta_1$ and $\beta_2$, both
averages start at zero, so after one step they are $m_1 = (1 - \beta_1)\,g$ and $v_1 = (1 - \beta_2)\,g^2$. Adam
corrects that startup bias before using them.

$$
\begin{aligned}
\hat m_1 &= \frac{m_1}{1 - \beta_1} = g \\
\hat v_1 &= \frac{v_1}{1 - \beta_2} = g^2
\end{aligned}
$$

With learning rate $\alpha$ and a small constant $\epsilon$ for numerical stability, the first update is

$$
\Delta\theta = -\alpha\,\frac{\hat m_1}{\sqrt{\hat v_1} + \epsilon} = -\alpha\,\frac{g}{\lvert g \rvert + \epsilon} .
$$

When $\lvert g \rvert$ is much larger than $\epsilon$, this weight moves by almost the learning rate, opposite to the
gradient. If $\lvert g \rvert = \epsilon$, it moves by half the rate. If $g = 0$, it stays put. Here $\alpha = 0.05$ and
Adam's default is $\epsilon = 10^{-8}$. Start with the [Reference program](#reference), keep everything above `main` and
replace `main` with this excerpt.

```rust
{{#include ../../examples/xor/first_update.rs:main}}
```

```text
{{#include ../../examples/xor/first_update_output.txt}}
```

The gradient is about 0.2016, much larger than $10^{-8}$. The update rounds to −0.05 and the weight moves from 0.5 to
0.45. The output bias illustrates the other extreme. Initially both layers have zero bias, so negating both inputs
negates the prediction because `tanh` is odd. The four predictions sum to zero, as do the targets. The derivative with
respect to the output bias is twice the mean prediction error, so it vanishes on this step.

### Keep the State

Restore the original Reference `main`. Try replacing `state = next_state;` with `state = optimizer.initialize(&model)?;`
and changing `let (update, next_state)` to `let (update, _)`. Every iteration now starts from zero averages. Even as the
gradients shrink, entries with gradients much larger in magnitude than $\epsilon$ still move by nearly 0.05. On the
reference backend the loss stalls near 0.0194, the predictions end at `[-0.929, 0.954, 0.739, -0.954]` and the
prediction check fails. Undo both edits and run again to recover the original predictions.

[Optimizers](optimizers.md#what-the-second-step-remembers) works through the second update. [A Complete Training
Loop](complete-training-loop.md#resuming-and-checking-the-next-update) follows this same weight and its two averages
through a checkpoint and a restart.

## What Changes with XLA

The [XLA program](#xla) differs from the reference one in two places.

- `Session::new()?` creates a session on an available platform, and `session.place` transfers the model and both data
  arrays to a device in one call. [Sessions and Platforms](../xla/sessions-and-platforms.md) shows how to see which
  platform that was.
- `copy_to_host` brings back the loss every 50 steps and the predictions after training. Reading a value on the host
  waits for the device to finish computing it, so printing on every step would make the host wait on every step.

The call to `optimizer.initialize` is the same line in both programs. Here it receives the placed model, so Adam's state
lives on the same device.

This program runs eagerly, which means that each XLA operation runs as the loop reaches it. Compiling the whole step
into one function is the subject of [Compiling a Training
Step](../compilation/just-in-time-compilation.md#compiling-a-training-step).

## Further Examples

- The [MLP program](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/models/mlp.rs) writes one generic
  training function and runs it on plain arrays and on array IR values. It uses its own 300-step gradient descent loop.
- The [optimizer crate](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-optimizers/README.md) shows how to
  change the update rule.
- The API reference for [`Adam`](../api/ryft_optimizers/optimizers/adam/struct.Adam.html) and the
  [`Parameterized`](../api/ryft/derive.Parameterized.html) derive defines the contracts this tutorial relies on.
