<p align="center">
  <img
    src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft.svg"
    alt="Ryft" width="288">
</p>

---

<p align="center">
  A Rust Framework for Tracing, Automatic Differentiation, and Just-In-Time Compilation
</p>

---

Ryft is a Rust framework for numerical computing and machine learning inspired by [JAX][jax]. Write a function once
using array operations. Ryft can run it directly, trace it into a reusable program, compute its derivatives, or apply it
to a batch of inputs.

**These transformations compose.** Given a loss function for a single input, you can compute a gradient for each item in
a batch and compile the whole computation for a CPU or accelerator with [XLA](https://openxla.org/xla).

This document has the following sections:

- **[Example:](#example)** Trace, differentiate, and compile a function that computes the energy of a sampled signal.
- **[Crates:](#crates)** Find the crates that handle array operations, compilation, custom kernels, and model training.
- **[Feature Flags:](#feature-flags)** Choose which libraries and hardware backends to enable in Cargo.
- **[Extending Ryft:](#extending-ryft)** Define your own model, optimizer, operation, or kernel.
- **[Further Examples:](#further-examples)** Run a training loop, restore a checkpoint, or compare CPU and GPU results.
- **[Why "Ryft"?](#why-ryft)** See how tracing inspired the name.

## Example

The energy of a sampled signal can be computed as the sum of its squared samples. We will use the same `energy` function
to see how each sample affects the energy and to process a batch of signals in one compiled call.

Run `cargo add ryft` in a Rust project, put the following in `src/main.rs`, and run `cargo run`. The default `xla`
feature includes CPU support. The first build may [download native libraries][xla-sys-example].

If the build reports that `rustc_unicode::UNICODE_VERSION` differs from `char::UNICODE_VERSION`, try the Rust toolchain
Ryft uses. Run `rustup toolchain install 1.100.1` and then `cargo +1.100.1 run` in your project.

```rust
use ryft::xla::{CompilationOptions, Error, PlacementOptions, Session, jit};
use ryft::{Array, ArrayType, BatchAxis, Mul, ProgramError, Reduce, ReductionKind, batch, differentiate_at, trace};

/// Computes the energy of one signal.
fn energy<A: Mul + Reduce>(samples: A) -> Result<A, ProgramError> {
    samples.mul(&samples)?.reduce(&[0], ReductionKind::Sum)
}

fn main() -> Result<(), Error> {
    let first = [-2.0f32, 0.0, 3.0];
    let second = [1.0f32, 2.0, 2.0];
    let samples = Array::vector(first.to_vec())?;
    assert_eq!(energy(samples.clone())?, Array::scalar(13.0f32)?);

    // Trace once, then replay the program on different samples.
    let (_, program) = trace(energy, samples.clone())?;
    let next = Array::vector(second.to_vec())?;
    assert_eq!(program.interpret(next)?, Array::scalar(9.0f32)?);

    // Differentiate with respect to every sample in the first signal.
    let gradient = differentiate_at(samples).gradient(energy)?;
    assert_eq!(gradient.elements::<f32>()?, vec![-4.0, 0.0, 6.0]);

    // Compile a version that computes one energy per row.
    let session = Session::new()?;
    let options = CompilationOptions::new(session.mesh([])?);
    let rows = BatchAxis::new(0);
    let energies = jit::<_, ArrayType, ArrayType, _>(
        |(), signals| Ok(batch(energy, signals, rows, rows, None)?),
        &session,
        options,
    );

    let signals = Array::matrix(2, 3, [first, second].concat())?;
    let input = session.place(signals, PlacementOptions::default())?;
    let output = energies.execute((), input)?;
    assert_eq!(output.copy_to_host()?.elements::<f32>()?, vec![13.0, 9.0]);

    Ok(())
}
```

The first signal has energy `4 + 0 + 9 = 13`. Each sample contributes its square to the total, so the derivative with
respect to that sample is twice its value. The gradient `[-4, 0, 6]` tells us that a small increase in the last sample
raises the energy more than the same increase in either of the others. Increasing the first sample toward zero lowers
the energy.

The bounds `Mul + Reduce` let `energy` work with both arrays and _tracers_. With the built-in `Array`, the product and
sum run immediately. During [`trace`][core-example], Ryft passes a tracer that records those operations for a given
shape and element type. The program can replay them on the second signal because both signals have three `F32` samples.

In the last assertion, `[13, 9]` contains one energy per row. The first `rows` argument to `batch` identifies each row
as a separate signal. The second stacks the scalar results into a vector. Because `batch` runs inside `jit`, the first
call to `execute` traces the whole batch and XLA compiles it as one program. Another batch with the same shape and
element type on the same device can [reuse the compiled code][xla-example].

## Crates

Start with `ryft` for the array operations, transformations, and XLA integration shown above. You can also use the
individual crates directly or add libraries for [models and training](#models-and-training).

### Programs and Transformations

- <img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mark.svg"
    alt="" width="20" height="20" align="absmiddle">
  [`ryft`](#feature-flags) re-exports the core APIs and macros. XLA, checkpointing, and optimizers are on by default.
- <img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-core.svg"
    alt="" width="20" height="20" align="absmiddle">
  [`ryft-core`][ryft-core] provides CPU arrays, tracing, automatic differentiation, and batching.
- <img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-macros.svg"
    alt="" width="20" height="20" align="absmiddle">
  [`ryft-macros`][ryft-macros] generates Rust code for parameter traversal, operation dispatch, and kernels.

### Compilation and Execution

- <img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-xla.svg"
    alt="" width="20" height="20" align="absmiddle">
  [`ryft-xla`][ryft-xla] compiles traced programs with XLA and manages arrays on CPUs and accelerators.
- <img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mlir.svg"
    alt="" width="20" height="20" align="absmiddle">
  [`ryft-mlir`][ryft-mlir] lets you build and transform MLIR programs in dialects such as StableHLO.
- <img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-pjrt.svg"
    alt="" width="20" height="20" align="absmiddle">
  [`ryft-pjrt`][ryft-pjrt] uses device plugins to compile programs, manage buffers, and run executables.
- <img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-xla-sys.svg"
    alt="" width="20" height="20" align="absmiddle">
  [`ryft-xla-sys`][ryft-xla-sys] provides the native libraries and C API bindings for MLIR and PJRT.

### Custom Kernels

- <img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-kernels.svg"
    alt="" width="20" height="20" align="absmiddle">
  [`ryft-kernels`][ryft-kernels] verifies portable kernels and provides a reference interpreter and a compiler
  interface.
- <img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-cuda.svg"
    alt="" width="20" height="20" align="absmiddle">
  [`ryft-cuda`][ryft-cuda] loads and launches CUDA kernels and can compile Ryft kernels with cuTile.
- <img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mosaic.svg"
    alt="" width="20" height="20" align="absmiddle">
  [`ryft-mosaic`][ryft-mosaic] provides an experimental compiler for Mosaic GPU.
- <img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-triton.svg"
    alt="" width="20" height="20" align="absmiddle">
  [`ryft-triton`][ryft-triton] compiles Ryft kernels for NVIDIA and AMD GPUs through Triton.
- <img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-rocm.svg"
    alt="" width="20" height="20" align="absmiddle">
  [`ryft-rocm`][ryft-rocm] loads AMD GPU kernels and launches them through HIP.

### Models and Training

- <img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-models.svg"
    alt="" width="20" height="20" align="absmiddle">
  [`ryft-models`][ryft-models] provides neural networks, tokenizers, and importers for pretrained weights.
- <img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-optimizers.svg"
    alt="" width="20" height="20" align="absmiddle">
  [`ryft-optimizers`][ryft-optimizers] computes parameter updates from gradients and tracks optimizer state.
- <img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-checkpoints.svg"
    alt="" width="20" height="20" align="absmiddle">
  [`ryft-checkpoints`][ryft-checkpoints] saves and restores model parameters and training state.

## Feature Flags

The [`ryft` crate][lib] always exposes `ryft::core`, `ryft::macros`, and `ryft::kernels`. It also re-exports the core
APIs and macros at the crate root. By default, Ryft enables `xla`, `checkpoints`, and `optimizers`. Set
`default-features = false` if you only need the built-in arrays and transformations. The [core example][core-example]
runs `energy` this way.

- **`xla`** adds [`ryft::xla`][ryft-xla] for placement and compilation, [`ryft::mlir`][ryft-mlir] for building and
  transforming compiler programs, and [`ryft::pjrt`][ryft-pjrt] for device access and execution.
- **`checkpoints`** exposes [`ryft::checkpoints`][ryft-checkpoints] with safetensors support. With `xla`, you can save
  device arrays and restore them with a different sharding.
- **`optimizers`** exposes gradient transformations and optimizers through [`ryft::optimizers`][ryft-optimizers].
- **`object-store` and `zarr`** enable `checkpoints` and add object storage and Zarr support, respectively.
- **`cuda` and `rocm`** expose the GPU launchers through [`ryft::cuda`][ryft-cuda] and [`ryft::rocm`][ryft-rocm].
  Disable default features to use either launcher on its own. With `xla`, each launcher also provides an XLA adapter.
- **`cuda-12` and `cuda-13`** enable `cuda` and `xla` and select the corresponding CUDA PJRT plugin.
- **`rocm-10`** enables `rocm` and `xla` and selects the ROCm PJRT plugin.
- **`tpu`, `neuron`, `metal` and `mps`** enable XLA and request the corresponding device plugins.
- **`cutile`** enables `cuda` and `xla` and exposes the cuTile kernel compiler through `ryft::cuda::kernels::cutile`.
- **`mosaic`** enables XLA and exposes the Mosaic compiler through [`ryft::mosaic`][ryft-mosaic].
- **`triton`** exposes [`ryft::triton`][ryft-triton]. Enable `cuda`, `rocm` or both to select the artifact backends.
  With `xla`, Triton can embed their artifacts in XLA programs. On Linux, `triton,cuda-13,rocm` uses the CUDA 13 archive
  to compile for both target families without installing the ROCm PJRT plugin.

To run a compiled kernel through XLA, enable the matching platform feature alongside the compiler feature. For example,
`cargo add ryft --no-default-features --features cutile,cuda-13` includes the cuTile compiler, CUDA launcher, XLA and
CUDA 13 PJRT plugin. Check the [platform requirements][xla-sys-dependencies] and [device selection
rules][xla-accelerators].

## Extending Ryft

- **Define a Model:** Derive [`Parameterized`][macros-parameters] on your Rust structs so Ryft can find their weights
  and biases. Gradients have the same structure as the model, and [optimizers][ryft-optimizers] and
  [checkpoints][ryft-checkpoints] can work with those parameters directly.
- **Add an Optimizer:** Implement [`Optimizer`][optimizers-lib] to turn gradients and optimizer state into parameter
  updates and the next state. The [experiments][experiments] combine models and optimizers with XLA.
- **Add an Operation:** Start with a [composition of existing operations][core-composites]. To control how an operation
  translates to compiler instructions, supply an XLA [`LoweringRule`][xla-lowering-rules].
- **Write a Kernel:** Use [`#[kernel]`][kernel-example] to describe how a program reads and writes tiles. Share
  arithmetic with a [Rust helper][kernel-helpers] or use [`#[kernel(inline)]`][kernel-inline]. You can [specialize the
  grid][kernel-grid] or use a [bounded loop][kernel-loop] when an input determines how long to run. Run the verified
  kernel on the host or compile it with a [`KernelCompiler`][kernels-compiler].

## Further Examples

- The [multilayer perceptron][mlp] learns XOR by differentiating a loss with respect to the model parameters. Its
  `parity` mode compares the losses and predictions for arrays and array IR values on each backend.
- The [Transformer benchmark][transformer-benchmark] compares eager execution with a compiled forward pass.
- The [optimizer example][optimizer-example] uses AdamW to minimize a quadratic with a known solution.
- The [Hugging Face example][hugging-face] imports a safetensors file, saves three steps with `Checkpointer`, keeps the
  latest two checkpoints and restores the newest one.
- The [checkpoint timing example][checkpoint-timing] compares safetensors and Zarr. It shows how long each asynchronous
  save or load blocks the caller and how long it takes to finish.
- The [cuTile example][cutile-example] compares a kernel's host and GPU results.
- The [kernel rules example][kernel-rules] uses a projected composite to differentiate a native kernel in an XLA trace.
- The [kernel selection example][kernel-selection] shows how Ryft selects an implementation on a CPU without a native
  kernel compiler.
- The [paged attention example][paged-decode] splits a sequence into page ranges, then merges the partial attention
  results. Run it with `--fused` to see how one kernel can do both steps without storing intermediate arrays.
- The [StableHLO matrix multiplication example][stablehlo-matmul] builds a matrix product operation directly in MLIR,
  compiles it through PJRT and checks the result on the CPU.

## Why "Ryft"?

The name comes from **Rust + Lift**. Tracing “lifts” a computation into a program that Ryft can transform for automatic
differentiation and just-in-time compilation. That suggested **`rift`**. Since the name was already taken, I chose
**`ryft`**. The short spelling also reflects the project's goal of fast, efficient execution.

[checkpoint-timing]: https://docs.rs/crate/ryft/latest/source/examples/checkpoints/timing.rs
[core-composites]: https://docs.rs/crate/ryft-core/latest/source/src/operations/composites/
[core-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md#example
[cutile-example]: https://docs.rs/crate/ryft/latest/source/examples/kernels/cutile.rs
[experiments]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-experiments/README.md
[hugging-face]: https://docs.rs/crate/ryft/latest/source/examples/checkpoints/hugging_face.rs
[jax]: https://docs.jax.dev/en/latest/
[kernel-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#example
[kernel-grid]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md#specializing-a-grid
[kernel-helpers]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-macros/README.md#calling-a-rust-helper
[kernel-inline]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-macros/README.md#writing-an-inline-helper
[kernel-loop]:
  https://github.com/eaplatanios/ryft/blob/main/crates/ryft-macros/README.md#using-a-generic-helper-in-a-runtime-loop
[kernel-rules]: https://docs.rs/crate/ryft/latest/source/examples/kernels/rules.rs
[kernel-selection]: https://docs.rs/crate/ryft/latest/source/examples/kernels/selection.rs
[kernels-compiler]: https://docs.rs/crate/ryft-kernels/latest/source/src/compilation.rs
[lib]: https://docs.rs/crate/ryft/latest/source/src/lib.rs
[macros-parameters]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-macros/README.md#parameters
[mlp]: https://docs.rs/crate/ryft/latest/source/examples/models/mlp.rs
[optimizer-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-optimizers/README.md#example
[optimizers-lib]: https://docs.rs/crate/ryft-optimizers/latest/source/src/lib.rs
[paged-decode]: https://docs.rs/crate/ryft/latest/source/examples/kernels/paged_decode/main.rs
[ryft-checkpoints]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-checkpoints/README.md
[ryft-core]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md
[ryft-cuda]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/README.md
[ryft-kernels]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md
[ryft-macros]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-macros/README.md
[ryft-mlir]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mlir/README.md
[ryft-models]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-models/README.md
[ryft-mosaic]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mosaic/README.md
[ryft-optimizers]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-optimizers/README.md
[ryft-pjrt]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-pjrt/README.md
[ryft-rocm]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-rocm/README.md
[ryft-triton]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-triton/README.md
[ryft-xla]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md
[ryft-xla-sys]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md
[stablehlo-matmul]: https://docs.rs/crate/ryft/latest/source/examples/mlir/stable_hlo_matmul.rs
[transformer-benchmark]: https://docs.rs/crate/ryft/latest/source/examples/models/transformer_benchmark.rs
[xla-accelerators]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md#running-on-an-accelerator
[xla-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md#example
[xla-lowering-rules]: https://docs.rs/crate/ryft-xla/latest/source/src/lowering/rules.rs
[xla-sys-dependencies]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md#dependencies
[xla-sys-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md#example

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
