<h1 align="center">
  <picture>
    <source
      media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-dark.svg">
    <img
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft.svg"
      alt="Ryft" width="288">
  </picture>
</h1>

Ryft is a Rust framework for numerical computing and machine learning inspired by
[JAX](https://docs.jax.dev/en/latest/index.html). Write a function once and use it to compute a result, take
derivatives, or process a batch of inputs. Ryft can trace the operations in that function into a program and
compile it just in time for a CPU or accelerator.

## Crates

The Ryft ecosystem consists of several crates that provide different functionalities. Some of the most important crates
are organized here into categories based on their primary purpose.

### Programs and Transformations

- [<picture>
    <source media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mark-dark.svg">
    <img alt="" width="20" height="20" align="absmiddle"
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mark.svg">
  </picture> `ryft`](#feature-flags) re-exports the core APIs and macros, with XLA enabled by default.
- [<picture>
    <source media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-core-dark.svg">
    <img alt="" width="20" height="20" align="absmiddle"
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-core.svg">
  </picture> `ryft-core`][ryft-core] provides CPU arrays, tracing, automatic differentiation, and batching.
- [<picture>
    <source media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-macros-dark.svg">
    <img alt="" width="20" height="20" align="absmiddle"
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-macros.svg">
  </picture> `ryft-macros`][ryft-macros] generates Rust code for parameter traversal, operation dispatch, and kernels.

### Compilation and Execution

- [<picture>
    <source media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-xla-dark.svg">
    <img alt="" width="20" height="20" align="absmiddle"
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-xla.svg">
  </picture> `ryft-xla`][ryft-xla] compiles traced programs with XLA and manages arrays on CPUs and accelerators.
- [<picture>
    <source media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mlir-dark.svg">
    <img alt="" width="20" height="20" align="absmiddle"
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mlir.svg">
  </picture> `ryft-mlir`][ryft-mlir] lets you build and transform MLIR programs in dialects such as StableHLO.
- [<picture>
    <source media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-pjrt-dark.svg">
    <img alt="" width="20" height="20" align="absmiddle"
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-pjrt.svg">
  </picture> `ryft-pjrt`][ryft-pjrt] uses device plugins to compile programs, manage buffers, and run executables.
- [<picture>
    <source media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-xla-sys-dark.svg">
    <img alt="" width="20" height="20" align="absmiddle"
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-xla-sys.svg">
  </picture> `ryft-xla-sys`][ryft-xla-sys] provides the native libraries and C API bindings for MLIR and PJRT.

### Custom Kernels

- [<picture>
    <source media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-kernels-dark.svg">
    <img alt="" width="20" height="20" align="absmiddle"
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-kernels.svg">
  </picture> `ryft-kernels`][ryft-kernels]
  verifies portable kernels and provides a reference interpreter and a compiler interface.
- [<picture>
    <source media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-cuda-dark.svg">
    <img alt="" width="20" height="20" align="absmiddle"
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-cuda.svg">
  </picture> `ryft-cuda`][ryft-cuda] loads and launches CUDA kernels and can compile Ryft kernels with cuTile.
- [<picture>
    <source media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mosaic-dark.svg">
    <img alt="" width="20" height="20" align="absmiddle"
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mosaic.svg">
  </picture> `ryft-mosaic`][ryft-mosaic] provides an experimental compiler adapter for Mosaic GPU.
- [<picture>
    <source media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-triton-dark.svg">
    <img alt="" width="20" height="20" align="absmiddle"
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-triton.svg">
  </picture> `ryft-triton`][ryft-triton] compiles Ryft kernels for NVIDIA and AMD GPUs through Triton.
- [<picture>
    <source media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-rocm-dark.svg">
    <img alt="" width="20" height="20" align="absmiddle"
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-rocm.svg">
  </picture> `ryft-rocm`][ryft-rocm] loads AMD GPU kernels and launches them through HIP.

### Models and Training

- [<picture>
    <source media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-models-dark.svg">
    <img alt="" width="20" height="20" align="absmiddle"
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-models.svg">
  </picture> `ryft-models`][ryft-models] provides neural networks, tokenizers, and importers for pretrained weights.
- [<picture>
    <source media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-optimizers-dark.svg">
    <img alt="" width="20" height="20" align="absmiddle"
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-optimizers.svg">
  </picture> `ryft-optimizers`][ryft-optimizers]
  computes parameter updates from gradients and tracks optimizer state.
- [<picture>
    <source media="(prefers-color-scheme: dark)"
      srcset="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-checkpoints-dark.svg">
    <img alt="" width="20" height="20" align="absmiddle"
      src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-checkpoints.svg">
  </picture> `ryft-checkpoints`][ryft-checkpoints] saves and restores model parameters and training state.

## Example

Let's train a neural network to compute exclusive OR (XOR). Given two numbers, each either −1 or +1, the network should
predict +1 when their signs differ and −1 when they match. There are only four possible inputs, so we can check every
prediction.

Add `ryft` with `default-features = false` and `ryft-optimizers` to your Cargo project. This uses Ryft's built-in CPU
arrays and skips building XLA. Put the following in `src/main.rs` and run `cargo run`.

```rust
use ryft::{
    Array, ArrayOperations, DotDimensionNumbers, Parameter, Parameterized, ProgramError, ReductionKind,
    differentiate_at,
};
use ryft_optimizers::{Adam, Optimizer, UpdateArguments, apply_updates};

#[derive(Clone, Parameterized)]
struct Linear<P: Parameter> {
    weights: P,
    bias: P,
}

#[derive(Clone, Parameterized)]
struct Mlp<P: Parameter> {
    hidden: Linear<P>,
    output: Linear<P>,
}

impl<A: ArrayOperations> Linear<A> {
    fn forward(&self, inputs: &A) -> Result<A, ProgramError> {
        Ok(inputs.dot(&self.weights, &DotDimensionNumbers::matmul())? + self.bias.clone())
    }
}

impl<A: ArrayOperations> Mlp<A> {
    fn forward(&self, inputs: &A) -> Result<A, ProgramError> {
        self.output.forward(&self.hidden.forward(inputs)?.tanh()?)
    }
}

/// Mean squared error of the model predictions.
fn loss<A: ArrayOperations>(model: &Mlp<A>, inputs: &A, targets: &A) -> Result<A, ProgramError> {
    let errors = model.forward(inputs)? - targets.clone();
    (errors.clone() * errors).reduce(&[0, 1], ReductionKind::Mean)
}

/// An initial model, and the four examples of the XOR problem with their targets.
fn xor_problem() -> Result<(Mlp<Array>, Array, Array), ProgramError> {
    let inputs = Array::matrix(4, 2, vec![-1.0f32, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0])?;
    let targets = Array::matrix(4, 1, vec![-1.0f32, 1.0, 1.0, -1.0])?;
    let model = Mlp {
        hidden: Linear {
            weights: Array::matrix(2, 4, vec![0.5f32, -0.4, 0.3, 0.2, -0.3, 0.6, 0.2, -0.5])?,
            bias: Array::vector(vec![0.0f32; 4])?,
        },
        output: Linear {
            weights: Array::matrix(4, 1, vec![0.4f32, -0.5, 0.3, 0.2])?,
            bias: Array::vector(vec![0.0f32])?,
        },
    };
    Ok((model, inputs, targets))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut model, inputs, targets) = xor_problem()?;

    let optimizer = Adam::new(0.05);
    let mut state = optimizer.initialize(&model)?;
    for step in 0..200 {
        let (loss, gradients) = differentiate_at(model.clone())
            .with_captures((inputs.clone(), targets.clone()))
            .value_and_gradient(|model, (inputs, targets)| loss(&model, &inputs, &targets))?;
        let (updates, next_state) = optimizer.update(gradients, state, &model, &UpdateArguments::new())?;
        model = apply_updates(model, updates)?;
        state = next_state;
        if step % 50 == 0 {
            println!("step {step:>3}: loss = {:.4}", loss.elements::<f32>()?[0]);
        }
    }

    let predictions = model.forward(&inputs)?.elements::<f32>()?;
    println!("predictions = {predictions:.3?}");
    assert_eq!(predictions.len(), 4);
    for (prediction, target) in predictions.iter().zip([-1.0f32, 1.0, 1.0, -1.0]) {
        assert!((prediction - target).abs() < 0.01);
    }

    Ok(())
}
```

`#[derive(Parameterized)]` tells Ryft how to find the weights and biases inside the two layers. `value_and_gradient`
returns the loss and another `Mlp` with a gradient in place of each parameter. For example, `gradients.hidden.weights`
holds the derivative of the loss with respect to each entry of `model.hidden.weights`.

A typical run prints the following values:

```text
step   0: loss = 1.3196
step  50: loss = 0.0767
step 100: loss = 0.0001
step 150: loss = 0.0000
predictions = [-1.000, 1.000, 1.000, -1.000]
```

Each loss measures the model **before** that step's update. Step 0 shows how the initial weights perform, and `0.0000`
is rounded to four decimal places. The final check uses the model **after** 200 updates and requires all four
predictions to be within `0.01` of their targets.

## How a Training Step Works

### From Two Inputs to One Prediction

Plot the four inputs as the corners of a square and label each corner with its target:

```text
    Second input
         ▲
+1       │     +1             −1
         │
         │
−1       │     −1             +1
         └────────────────────────► First input
               −1             +1
```

The two positive examples sit diagonally opposite each other. No straight line separates them from both negative
examples. Two linear layers with biases still give a straight decision boundary. The `tanh` between the layers lets the
network bend that boundary. Try removing `.tanh()?` from `Mlp::forward`. With these starting weights, the predictions
approach zero and the final check fails.

| Expression                    | Calculation                                                  | Shape    |
|-------------------------------|--------------------------------------------------------------|----------|
| `inputs`                      | One row for each pair of signs                               | `[4, 2]` |
| `hidden.forward`, then `tanh` | Multiply by `[2, 4]` weights, add a `[4]` bias, apply `tanh` | `[4, 4]` |
| `output.forward`              | Multiply by `[4, 1]` weights and add a `[1]` bias            | `[4, 1]` |
| `loss`                        | Square the four errors and average over both axes            | `[]`     |

For the first row, `[-1, -1]`, the first hidden unit computes `tanh(−0.5 + 0.3 + 0) = tanh(−0.2)`. The output layer
combines all four hidden values into the first prediction, about `−0.0606`. Its target is `−1`, so this row contributes
`(−0.0606 + 1)² ≈ 0.882` to the sum of squared errors. Averaging all four squared errors gives the initial loss of
`1.3196`.

Each bias has one entry per output feature. Ryft adds it to every row, so changing the batch size changes the number
of predictions while the weights and biases keep their shapes.

### From a Loss to Four Gradients

The bound [`A: ArrayOperations`][core-array-operations] lets the same Rust code work with arrays and with _tracers_.
At the end of training, `model.forward(&inputs)` computes predictions on arrays. During differentiation, Ryft calls
`loss` with tracers that record how each operation depends on the parameters.
[Reverse mode differentiation][core-differentiation] works backward from the scalar
loss to compute derivatives for all 17 numbers in the four parameter arrays.

`differentiate_at(model.clone())` selects the model for differentiation. `with_captures` supplies the inputs and targets
as additional arguments. They can change from batch to batch, and Ryft skips computing their gradients. The calls take
ownership of their arguments, so the loop passes clones to keep the originals for the next step. Cloning a
[built-in array][core-array] shares its storage.

### From Gradients to the Next Model

```text
Model + inputs + targets  ──► `value_and_gradient`  ──► Loss for logging
                                        │ Gradients
                                        ▼
Model + Adam state        ──► `optimizer.update`    ──► Next Adam state
                                        │ Updates
                                        ▼
Model                     ──► `apply_updates`       ──► Next model
```

[Adam][optimizers-adam] keeps running averages of the gradients and their squares. Initialize that state once. Each call
to `optimizer.update` returns a change for each parameter and the state to pass into the next step. Reinitializing Adam
inside the loop would discard the history of earlier gradients.

For example, the first hidden weight starts at `0.5`. Its gradient at step 0 is about `0.2016`. On the first step,
Adam's bias correction gives the gradient and its square as the two averages. Adam divides the first by the square root
of the second plus a small constant, giving almost `1`. With a learning rate of `0.05`, the update is about `−0.05`.
`apply_updates` adds that change to the weight, so the next forward pass uses `0.45`.

## Running the Same Model with XLA

Enable the default `xla` feature of `ryft` by removing `default-features = false`. On the first build,
[`ryft-xla-sys`][xla-sys-example] may download native libraries. The CPU runtime is included.

Add `use ryft::xla::{PlacementOptions, Session};` to the imports. Replace the first line inside `main` with the
following code, leaving Adam's initialization immediately after it:

```rust
let (model, inputs, targets) = xor_problem()?;

let session = Session::new()?;
let (mut model, inputs, targets) = session.place((model, inputs, targets), PlacementOptions::default())?;
```

Replace both occurrences of `.elements::<f32>()?` with `.copy_to_host()?.elements::<f32>()?`.

`Session::new()` tries enabled accelerators and falls back to the CPU. `session.place` moves the model and training data
to the selected device together. Adam initializes its state from the placed model. Only the logged losses and final
predictions need to come back to the host. Each read can wait for device work to finish.

This version runs operations eagerly. To compile a function as a unit and reuse the executable across calls, see the
[just-in-time compilation example][xla-example].

## Feature Flags

The [`ryft` crate][lib] always exposes `ryft::core`, `ryft::macros` and `ryft::kernels`. It also re-exports the core
APIs and macros at the crate root, which is why the example can import `Array` and `Parameterized` directly from `ryft`.

- **`xla`** is enabled by default. It adds [`ryft::xla`][ryft-xla] for placement and compilation,
  [`ryft::mlir`][ryft-mlir] for building and transforming compiler programs, and [`ryft::pjrt`][ryft-pjrt]
  for device access and execution.
- **`cuda-12`, `cuda-13`, `rocm-10`, `tpu`, `neuron`, `metal` and `mps`** enable XLA and request the corresponding
  device plugins. Check the [platform requirements][xla-sys-dependencies] and
  [device selection rules][xla-accelerators].
- **`cutile`** enables XLA and exposes the cuTile kernel compiler and its XLA integration through `ryft::cuda`.
  Select a CUDA plugin separately to run the resulting kernels through XLA.

## Extending Ryft

The training loop uses `ryft-optimizers` as a separate dependency. You can use the same approach to add checkpointing,
pretrained models or a kernel compiler to a project:

- **Define a Model:** [`ryft-core`][ryft-core] supplies array operations and transformations.
  [`ryft-macros`][macros-lib] derives the [`Parameterized`][core-parameters] implementation that lets optimizers and
  [checkpoints][ryft-checkpoints] work with your own structs. [`ryft-models`][ryft-models] uses these interfaces for
  larger networks.
- **Add an Optimizer:** Implement [`Optimizer`][optimizers-lib] to choose the updates and state that flow through the
  loop. The [experiments][experiments] combine models and optimizers with XLA.
- **Add an Operation:** Start with a [composition of existing operations][core-composites]. To control how an operation
  translates to compiler instructions, supply an XLA [`LoweringRule`][xla-lowering-rules].
- **Write a Kernel:** Start with [`#[kernel]`][kernel-example] to describe how each program reads and writes tiles.
  Share arithmetic with a [Rust helper][kernel-helpers] or write it in kernel syntax with
  [`#[kernel(inline)]`][kernel-inline]. Specialize element types, axes and tile sizes while tracing, or
  [choose a bounded grid][kernel-grid] for an existing definition. Use a [bounded `while` loop][kernel-loop] when an
  input determines how long to run. [`ryft-kernels`][ryft-kernels] verifies the definition and runs portable kernels on
  the host. The [`KernelCompiler`][kernels-compiler] adapters in [`ryft-cuda`][ryft-cuda], [`ryft-mosaic`][ryft-mosaic]
  and [`ryft-triton`][ryft-triton] compile verified kernels. [`ryft-cuda`][ryft-cuda] and [`ryft-rocm`][ryft-rocm] also
  provide GPU launchers.

## Further Examples

- The [multilayer perceptron][mlp] uses a generic training function and 300 steps of gradient descent. It shows how to
  run the same computation on arrays and record it as an array program.
- The [optimizer example][ryft-optimizers] uses AdamW to minimize a quadratic with a known solution.
- The [cuTile example][cutile-example] compares a kernel's host and GPU results.
- The [kernel rules example][kernel-rules] supplies a forward derivative for a native kernel in an XLA trace.
- The [paged attention example][paged-decode] uses a page table to read keys and values. It compares a fixed number
  of loop iterations with a loop that stops at the last live page.
- The [StableHLO matrix multiplication example][stablehlo-matmul] builds a matrix product operation directly in MLIR,
  compiles it through PJRT and checks the result on the CPU.

## Why "Ryft"?

The name comes from **Rust + Lift**. Tracing “lifts” a computation into a program that Ryft can transform for automatic
differentiation and just-in-time compilation. That suggested **`rift`**. Since the name was already taken, I chose
**`ryft`**. The short spelling also reflects the project's goal of fast, efficient execution.

[core-array]: https://docs.rs/crate/ryft-core/latest/source/src/arrays/arrays.rs
[core-array-operations]: https://docs.rs/crate/ryft-core/latest/source/src/arrays/operations.rs
[core-composites]: https://docs.rs/crate/ryft-core/latest/source/src/operations/composites/
[core-differentiation]: https://docs.rs/crate/ryft-core/latest/source/src/differentiation/mod.rs
[core-parameters]: https://docs.rs/crate/ryft-core/latest/source/src/parameters.rs
[cutile-example]: https://docs.rs/crate/ryft/latest/source/examples/cutile_kernel.rs
[experiments]: https://github.com/eaplatanios/ryft/tree/16620ac374eccd9a9c968bf43b10f51372a5369f/crates/ryft-experiments
[kernel-adapters]: https://crates.io/crates/ryft-kernels#gpu-adapter-results
[kernel-example]: https://crates.io/crates/ryft-kernels#example
[kernel-grid]: https://crates.io/crates/ryft-kernels#specializing-a-grid
[kernel-helpers]: https://crates.io/crates/ryft-macros#calling-a-rust-helper
[kernel-inline]: https://crates.io/crates/ryft-macros#writing-an-inline-helper
[kernel-loop]: https://crates.io/crates/ryft-macros#combining-a-generic-helper-with-a-runtime-loop
[kernel-rules]: https://docs.rs/crate/ryft/latest/source/examples/kernel_rules.rs
[kernel-schedules]: https://crates.io/crates/ryft-kernels#comparing-schedules
[kernels-compiler]: https://docs.rs/crate/ryft-kernels/latest/source/src/compilation.rs
[lib]: https://docs.rs/crate/ryft/latest/source/src/lib.rs
[macros-lib]: https://docs.rs/crate/ryft-macros/latest/source/src/lib.rs
[mlp]: https://docs.rs/crate/ryft/latest/source/examples/mlp.rs
[optimizers-adam]: https://docs.rs/crate/ryft-optimizers/latest/source/src/optimizers/adam.rs
[optimizers-lib]: https://docs.rs/crate/ryft-optimizers/latest/source/src/lib.rs
[paged-decode]: https://docs.rs/crate/ryft/latest/source/examples/paged_decode/main.rs
[ryft-checkpoints]: https://crates.io/crates/ryft-checkpoints
[ryft-core]: https://crates.io/crates/ryft-core
[ryft-cuda]: https://crates.io/crates/ryft-cuda
[ryft-experimental]: https://github.com/eaplatanios/ryft/tree/16620ac374eccd9a9c968bf43b10f51372a5369f/crates/experimental
[ryft-kernels]: https://crates.io/crates/ryft-kernels
[ryft-macros]: https://crates.io/crates/ryft-macros
[ryft-macros-tests]: https://github.com/eaplatanios/ryft/tree/16620ac374eccd9a9c968bf43b10f51372a5369f/crates/ryft-macros-tests
[ryft-mlir]: https://crates.io/crates/ryft-mlir
[ryft-models]: https://crates.io/crates/ryft-models
[ryft-mosaic]: https://crates.io/crates/ryft-mosaic
[ryft-optimizers]: https://crates.io/crates/ryft-optimizers
[ryft-pjrt]: https://crates.io/crates/ryft-pjrt
[ryft-rocm]: https://crates.io/crates/ryft-rocm
[ryft-triton]: https://crates.io/crates/ryft-triton
[ryft-xla]: https://crates.io/crates/ryft-xla
[ryft-xla-sys]: https://crates.io/crates/ryft-xla-sys
[stablehlo-matmul]: https://docs.rs/crate/ryft/latest/source/examples/stable_hlo_matmul.rs
[xla-accelerators]: https://crates.io/crates/ryft-xla#running-on-an-accelerator
[xla-example]: https://crates.io/crates/ryft-xla#example
[xla-lowering-rules]: https://docs.rs/crate/ryft-xla/latest/source/src/lowering/rules.rs
[xla-sys-dependencies]: https://crates.io/crates/ryft-xla-sys#dependencies
[xla-sys-example]: https://crates.io/crates/ryft-xla-sys#example

#### License

<sup>
Licensed under either
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-APACHE">Apache License, Version 2.0</a> or
<a href="https://github.com/eaplatanios/ryft/blob/main/LICENSE-MIT">MIT license</a> at your option.
</sup>

<br>

<sub>
Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in this crate by you,
as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
</sub>

#### Acknowledgements

<sup>
Thanks to <a href="https://runs-on.com/">RunsOn</a> for providing our GitHub Actions runners infrastructure.
</sup>
