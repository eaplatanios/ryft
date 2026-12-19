# Training a Network on XOR

Given two numbers, each either −1 or 1, predict 1 when their signs differ and −1 when they match. There are
only four possible inputs, so you can check the entire result by eye, including the order of the predictions.

This tutorial trains a two-layer network on that problem with gradient descent. It assumes you have run the
[Introduction](../index.md) and know what a gradient is. You will see how the model's structure determines the structure
of its gradients, follow one weight through its first update, and run the same loop on built-in arrays and with XLA.

## The Problem

Draw the four inputs on a square. The two examples with target 1 sit on one diagonal and the two with target −1 sit
on the other:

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

$$ -w_1 + w_2 + b > 0 \qquad\text{and}\qquad w_1 - w_2 + b > 0 , $$

and adding the two inequalities gives $b > 0$. The two negative examples require

$$ -w_1 - w_2 + b < 0 \qquad\text{and}\qquad w_1 + w_2 + b < 0 , $$

and adding those gives $b < 0$. No choice of weights satisfies both. The hidden layer in the model below gives it a
non-linear way to combine its inputs.

## Example

The model, the loss and the training loop are the same on both backends. Pick the backend you want to run. Each
choice has its own dependency entries and a complete program for `src/main.rs`. Start with the reference version
if you have not built Ryft with XLA before.

<div class="tabs" data-tabs-key="backend">

### Reference

Setting `default-features = false` on `ryft` runs the example without XLA.

```toml
{{#include ../../generated/xor-reference.toml}}
```

```rust
{{#include ../../examples/xor/model.rs:imports}}

{{#include ../../examples/xor/model.rs:model}}

{{#include ../../examples/xor/reference.rs:main}}
```

### XLA

Add `features = ["xla"]` to the `ryft` dependency. The first build downloads a native library of about 160 MB unless a
copy is already cached.

```toml
{{#include ../../generated/xor-xla.toml}}
```

The program adds one import and replaces `main`. `Linear`, `Mlp`, `loss` and `xor_problem` are unchanged. [What Changes
with XLA](#what-changes-with-xla) explains how the data moves between the host and the device.

```rust
{{#include ../../examples/xor/xla.rs:imports}}
{{#include ../../examples/xor/model.rs:imports}}

{{#include ../../examples/xor/model.rs:model}}

{{#include ../../examples/xor/xla.rs:main}}
```

</div>

### What You Should See

`cargo run` prints the same lines on both backends.

```text
{{#include ../../examples/xor/output.txt}}
```

Treat this as representative output. The program itself requires all four predictions to be within `0.01` of their
targets. The loss shown at step 0 is the loss of the initial model, even though the line is printed after the first
update. The predictions use the model after 200 updates. A displayed loss of `0.0000` can still be positive.

`#[derive(Parameterized)]` lets Ryft visit all four arrays inside the two layers.
[`value_and_gradient`](../api/ryft/struct.DifferentiationBuilder.html#method.value_and_gradient) returns both a scalar
loss and an `Mlp` that holds the gradient for each of those arrays. For example, `gradients.hidden.weights` holds the
derivatives of the loss with respect to `model.hidden.weights`.

## How a Training Step Works

### From Two Inputs to One Prediction

This excerpt from the program is the forward pass of both layers:

```rust
{{#include ../../examples/xor/model.rs:forward}}
```

Each row of `inputs` is a different example. A bias has one entry per output feature and broadcasts across the four
rows. With the initial weights, the first hidden value for the input `[-1, -1]` is
$\tanh(-0.5 + 0.3 + 0) = \tanh(-0.2) \approx -0.197$. Changing the number of rows changes the batch size and leaves
the layer parameters alone.

| Expression | What happens | Result shape |
|---|---|---|
| `inputs` | Stack the four pairs of signs. | `[4, 2]` |
| `hidden.forward`, then `tanh` | Multiply by `[2, 4]` weights, add `[4]` bias and apply the non-linearity. | `[4, 4]` |
| `output.forward` | Multiply by `[4, 1]` weights and add `[1]` bias. | `[4, 1]` |
| `loss` | Subtract `[4, 1]` targets, square each error and average over both axes. | `[]` |

### From a Loss to the Next Model

[`differentiate_at`](../api/ryft/fn.differentiate_at.html) selects the model as the value to differentiate with
respect to. `with_captures` passes the inputs and targets to the calculation without asking for their gradients.
These values can change across calls, and taking a capture does not make a value a compile-time constant.
The clones let the program keep values that a consuming call or an arithmetic operator takes by value.

```text
model, inputs, targets  ──►  loss and gradients   ──►  loss for logging
                                   │ gradients
                                   ▼
learning rate           ──►  scale each gradient
                                   │ scaled gradients
                                   ▼
model                   ──►  subtract by path     ──►  next model
```

Wrapping the gradients in [`Parameterwise`](../api/ryft/struct.Parameterwise.html) lets you multiply every gradient
array by the same scalar learning rate. Subtraction pairs each array of the model with the scaled gradient at the same
path. `into_inner()` returns the updated `Mlp` for the next iteration.

### The First Gradient Descent Update

Follow the first weight in `hidden.weights`, which starts at 0.5. If its gradient is $g$ and the learning rate is
$\alpha$, gradient descent changes the weight by $-\alpha g$. A positive gradient means that increasing the weight a
little would increase the loss, so the update decreases the weight.

To check the numbers at the learning rate of 0.2, keep everything above `main` in the reference program and replace
`main` with this excerpt.

```rust
{{#include ../../examples/xor/first_update.rs:main}}
```

```text
{{#include ../../examples/xor/first_update_output.txt}}
```

The gradient rounds to 0.2016. Multiplying by −0.2 gives an update of about −0.0403, so the weight moves from 0.5 to
0.4597. The gradient of the output bias is zero for this initial model, so that parameter stays in place on the first
step.

Try setting the learning rate to zero in the full program. Each update is then zero, the loss stays at 1.3196 and the
final assertion fails. Check that the loop assigns `next.into_inner()` to `model` if you see the same behavior with a
nonzero learning rate.

## What Changes with XLA

The [XLA program](#xla) creates a session on the best available platform with `Session::new()?`. The call to
`session.place` transfers the model, inputs, targets and learning rate to the same device. [Sessions and
Platforms](../xla/sessions-and-platforms.md) shows how to identify the selected platform.

The two calls to `copy_to_host` bring a loss and the predictions back so Rust can print them. Reading a value on the
host waits for the device to finish computing it, so printing on every step would make the host wait on every step.

This program runs eagerly, which means that each XLA operation runs as the loop reaches it. Compiling the whole step
into one function is the subject of [Compiling a Training
Step](../compilation/just-in-time-compilation.md#compiling-a-training-step).

## Further Examples

- The [MLP program](https://github.com/eaplatanios/ryft/blob/main/crates/ryft/examples/models/mlp.rs) writes one
  generic training function and runs it on plain arrays and on array IR values. It uses its own 300-step gradient
  descent loop.
- [Parameter Structures](../concepts/parameter-structures.md#selecting-leaves-by-path) shows how to update only the
  output layer.
- The [`Parameterized` derive](../api/ryft/derive.Parameterized.html) describes the fields that Ryft visits in each
  layer.
