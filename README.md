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

<p align="center">
  <a href="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml"><img
    src="https://github.com/eaplatanios/ryft/actions/workflows/ci.yaml/badge.svg?branch=main" alt="CI on main"></a>
  <a href="https://crates.io/crates/ryft"><img src="https://img.shields.io/crates/v/ryft.svg" alt="Crates.io"></a>
  <a href="https://docs.rs/ryft"><img src="https://docs.rs/ryft/badge.svg" alt="API Reference"></a>
  <a href="https://platanios.ai/ryft/"><img
    src="https://img.shields.io/badge/guide-platanios.ai%2Fryft-blue" alt="Guide"></a>
</p>

Ryft is a Rust framework for numerical computing and machine learning. Like [JAX][jax], it lets you compose automatic
differentiation, batching, and just-in-time compilation. **You can trace a generic Rust function and compile it for a
CPU, GPU, TPU, etc. without needing a Python runtime.** Trait bounds tell the Rust compiler which array operations the
function needs. Derive [`Parameterized`][macros-parameters] on a layer with `weight` and `bias` fields, and you can read
its gradients as `gradients.weight` and `gradients.bias`.

[Guide][guide] · [API Reference][api-reference] · [Example](#example) · [Overview](#what-you-can-do-with-ryft) ·
[Feature Flags](#feature-flags) · [Extending Ryft](#extending-ryft) · [Further Examples](#further-examples) ·
[Why "Ryft"?](#why-ryft)

## Example

The energy of a sampled signal can be computed as the sum of its squared samples. We will use the same `energy` function
to see how each sample affects the energy and to process a batch of signals in one compiled call.

Run `cargo add ryft` in a Rust project, put the following in `src/main.rs`, and run `cargo run`. The default `xla`
feature includes CPU support. The first build may [download native libraries][xla-sys-example].

If the build reports that `rustc_unicode::UNICODE_VERSION` differs from `char::UNICODE_VERSION`, try the Rust toolchain
Ryft uses. Run `rustup toolchain install 1.100.1` and then `cargo +1.100.1 run` in your project.

```rust
use ryft::xla::{CompilationOptions, Error, PlacementOptions, Session, jit};
use ryft::{Array, ArrayType, BatchAxis, Mul, ProgramError, Reduce, batch, differentiate_at, trace};

/// Computes the energy of one signal.
fn energy<A: Mul + Reduce>(samples: A) -> Result<A, ProgramError> {
    samples.mul(&samples)?.sum(&[0])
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

On concrete arrays and tracers, `(&samples * &samples).sum(&[0])?` computes the same energy without consuming `samples`.
Use `.mean(&[0])?` in place of `.sum(&[0])?` for the mean square.

In the last assertion, `[13, 9]` contains one energy per row. The first `rows` argument to `batch` identifies each row
as a separate signal. The second stacks the scalar results into a vector. Because `batch` runs inside `jit`, the first
call to `execute` traces the whole batch and XLA compiles it as one program. Another batch with the same shape and
element type on the same device can [reuse the compiled code][xla-example].

## What You Can Do with Ryft

Start with the <img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mark.svg"
  alt="" width="20" height="20" align="absmiddle">&nbsp;[`ryft`](#feature-flags) crate for array operations,
transformations and macros. It enables XLA by default. Other features add tokenizers and conversation renderers,
datasets, checkpointing, optimizers, and kernel compilers. You can also depend directly on the crates below.

### Transform a Function

Write a loss function for one training example. Differentiate it, then apply the gradient function to a batch to get one
gradient per example. You can [run these transformations on CPU arrays][core-example] without XLA or trace the
computation into a reusable program.

<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-core.svg"
  alt="" width="20" height="20" align="absmiddle">&nbsp;[`ryft-core`][ryft-core] ·
<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-macros.svg"
  alt="" width="20" height="20" align="absmiddle">&nbsp;[`ryft-macros`][ryft-macros]

### Train and Run Models

Import pretrained weights from a [safetensors file][hugging-face], [tokenize a prompt][tokenizer-example] or [render a
conversation][renderer-example], and generate text. To train a model, [load shuffled batches of
examples][datasets-training] and use an optimizer such as [AdamW][optimizer-example] to turn gradients into parameter
updates. Save the model, optimizer state and position of the data loader together so you can [resume training from a
checkpoint][checkpoint-recovery].

<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-models.svg"
  alt="" width="20" height="20" align="absmiddle">&nbsp;[`ryft-models`][ryft-models] ·
<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-sequences.svg"
  alt="" width="20" height="20" align="absmiddle">&nbsp;[`ryft-sequences`][ryft-sequences] ·
<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-optimizers.svg"
  alt="" width="20" height="20" align="absmiddle">&nbsp;[`ryft-optimizers`][ryft-optimizers] ·
<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-datasets.svg"
  alt="" width="20" height="20" align="absmiddle">&nbsp;[`ryft-datasets`][ryft-datasets] ·
<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-checkpoints.svg"
  alt="" width="20" height="20" align="absmiddle">&nbsp;[`ryft-checkpoints`][ryft-checkpoints]

### Compile for CPUs, GPUs and Other Accelerators

Compile a training step with [XLA](https://openxla.org/xla). Batches with the same shapes and element types on the same
device can [reuse the executable][xla-example]. You can also use Ryft's Rust bindings to [build a StableHLO
program][stablehlo-matmul] in MLIR and run it through a PJRT device plugin.

<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-xla.svg"
  alt="" width="20" height="20" align="absmiddle">&nbsp;[`ryft-xla`][ryft-xla] ·
<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mlir.svg"
  alt="" width="20" height="20" align="absmiddle">&nbsp;[`ryft-mlir`][ryft-mlir] ·
<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-pjrt.svg"
  alt="" width="20" height="20" align="absmiddle">&nbsp;[`ryft-pjrt`][ryft-pjrt] ·
<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-xla-sys.svg"
  alt="" width="20" height="20" align="absmiddle">&nbsp;[`ryft-xla-sys`][ryft-xla-sys]

### Write Custom GPU Kernels

Write a [kernel in Rust][kernel-example] with `#[kernel]` and check its results on the CPU. Compile supported kernels
for NVIDIA GPUs with cuTile or the experimental Mosaic GPU compiler. Triton targets both NVIDIA and AMD GPUs. You can
also launch existing kernels on your own CUDA or HIP stream.

<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-kernels.svg"
  alt="" width="20" height="20" align="absmiddle">&nbsp;[`ryft-kernels`][ryft-kernels] ·
<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-cuda.svg"
  alt="" width="20" height="20" align="absmiddle">&nbsp;[`ryft-cuda`][ryft-cuda] ·
<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-mosaic.svg"
  alt="" width="20" height="20" align="absmiddle">&nbsp;[`ryft-mosaic`][ryft-mosaic] ·
<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-triton.svg"
  alt="" width="20" height="20" align="absmiddle">&nbsp;[`ryft-triton`][ryft-triton] ·
<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-rocm.svg"
  alt="" width="20" height="20" align="absmiddle">&nbsp;[`ryft-rocm`][ryft-rocm]

### Tools in the Repository

One unpublished crate runs only from a checkout of the [Ryft repository](https://github.com/eaplatanios/ryft). Use it to
run a training step, measure how long a decoder takes to produce its next token, or benchmark compilation and dispatch.

<img src="https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-experiments.svg"
  alt="" width="20" height="20" align="absmiddle">&nbsp;[`ryft-experiments`][experiments]

## Feature Flags

The [`ryft` crate][lib] always exposes `ryft::core`, `ryft::macros`, and `ryft::kernels`. It also re-exports the core
APIs and macros at the crate root. By default, Ryft enables only `xla`. Set `default-features = false` if you only need
the built-in arrays and transformations. The [core example][core-example] runs `energy` this way. To train a model and
save its state, run `cargo add ryft --features checkpoints,optimizers`.

- **`xla`** adds [`ryft::xla`][ryft-xla] for placement and compilation, [`ryft::mlir`][ryft-mlir] for building and
  transforming compiler programs, and [`ryft::pjrt`][ryft-pjrt] for device access and execution.
- **`checkpoints`** exposes [`ryft::checkpoints`][ryft-checkpoints] with safetensors support. With `xla`, you can save
  device arrays and restore them with a different sharding.
- **`datasets`** exposes [`ryft::datasets`][ryft-datasets] for shuffling, packing and loading training examples from
  JSON Lines, Parquet and Arrow files. With `xla`, it also places batches on devices. Enable `checkpoints` as well to
  save and restore the position of a loader.
- **`models`** exposes [`ryft::models`][ryft-models] for training and running language models. Enable `mosaic` as well
  to select the Mosaic GPU kernels for grouped `NVFP4` expert projections.
- **`optimizers`** exposes gradient transformations and optimizers through [`ryft::optimizers`][ryft-optimizers].
- **`sequences`** exposes [`ryft::sequences`][ryft-sequences] for tokenizing text and rendering conversations.
  [Tokenizing Text and Conversations][sequences-guide] shows how to keep a prompt separate from its completion.
- **`zarr`** enables `checkpoints` and adds Zarr support. **`zstd`** enables `zarr` and adds optional Zstandard
  compression for individual chunks.
- **`object-store`** exposes `ryft::ObjectStoreFileSystem` for S3, GCS, Azure Blob Storage and other object stores.
  Enable `checkpoints` as well to save checkpoints there. **`s3`** enables `object-store` and lets
  `ryft::FileSystemPath::parse` open URLs such as `s3://bucket/path`.
- **`hugging-face`** exposes `ryft::HuggingFaceFileSystem` for models and datasets on the Hugging Face Hub. Enable
  `checkpoints` as well to load and export the weights of a model, or `datasets` to open a dataset by its name and to
  upload one.
- **`cuda` and `rocm`** expose the GPU launchers through [`ryft::cuda`][ryft-cuda] and [`ryft::rocm`][ryft-rocm].
  Disable default features to use either launcher on its own. With `xla`, each launcher also provides an XLA adapter.
- **`cuda-12` and `cuda-13`** enable `cuda` and `xla` and select the corresponding CUDA PJRT plugin.
- **`rocm-10`** enables `rocm` and `xla` and selects the ROCm PJRT plugin.
- **`tpu`, `neuron`, `metal` and `mps`** enable XLA and request the corresponding device plugins.
- **`cutile`** enables `cuda` and `xla` and exposes the cuTile kernel compiler through `ryft::cuda::kernels::cutile`.
- **`ptx`** enables `cuda` and exposes `ryft::cuda::kernels::ptx` for writing CUDA kernels in Rust, at the level of PTX
  instructions. A kernel controls its warps, shared memory, bulk copies and tensor cores. Assembling it needs `ptxas`
  from the CUDA toolkit.
- **`mosaic`** enables XLA and exposes the Mosaic compiler through [`ryft::mosaic`][ryft-mosaic]. A kernel author can
  select loads and products in a verified loop and attach a schedule to that kernel.
- **`triton`** exposes [`ryft::triton`][ryft-triton]. Enable `cuda`, `rocm` or both to select the artifact backends.
  With `xla`, Triton can embed their artifacts in XLA programs. On Linux, `triton,cuda-13,rocm` uses the CUDA 13 archive
  to compile for both target families without installing the ROCm PJRT plugin. Even without `xla`, `triton` depends on
  [`ryft-xla-sys`][ryft-xla-sys], so the first build downloads its native archive.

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
- The [batched tracing example][core-batched-tracing] traces `energy` inside `batch` and prints the program that the
  batching rule records.
- The [Transformer benchmark][transformer-benchmark] compares eager execution with a compiled forward pass.
- The [Inkling 2 import example][inkling-2-import] checks the text decoder of an Inkling 2 Mini or Small release
  against its pinned file sizes and digests. Download the release first and pass the directory that contains its
  configuration files, index and shards.
- The [optimizer example][optimizer-example] uses AdamW to minimize a quadratic with a known solution.
- The [optimizer composition example][optimizer-composition] averages two batches of gradients, clips their global norm
  and decays only the weight. It needs only host arrays.
- The [Hugging Face example][hugging-face] imports a safetensors file, saves three steps with `Checkpointer`, keeps the
  latest two checkpoints and restores the newest one.
- The [checkpoint recovery example][checkpoint-recovery] measures how much training a job repeats after losing one local
  snapshot or all local copies. It checks replay against uninterrupted training. Pass `--large` to measure the cost of
  saving and verifying an additional 16 MiB of arrays per checkpoint. Use `--async-replication` to copy local-only
  snapshots in the background or `--async-save` to let a worker write the entire checkpoint.
- The [checkpoint timing example][checkpoint-timing] compares safetensors and Zarr. It shows how long each asynchronous
  save or load blocks the caller and how long it takes to finish.
- The [dataset example][datasets-training] fits a line to shuffled batches and saves the position of the loader with the
  weights. A second run continues from there with the same batches.
- The [Hugging Face dataset example][datasets-hugging-face] packs math problems from the Hub into rows of a fixed length
  and reports how much padding that saves.
- The [cuTile example][cutile-example] compares a kernel's host and GPU results.
- The [PTX matrix product][ptx-product] accumulates a Gram matrix on B200.
- The [FlashAttention-4 tutorial][attention-tutorial] follows one query through two tiles of keys and derives the
  gradients. Run the [Rust example][flash-attention-4] on a CPU and compare the PTX for derived and explicit
  gradients on B200 and DGX Spark. The [benchmark guide][attention-benchmark] shows how to time both passes on shared
  inputs.
- The [batched product][mosaic-batched] and [guided attention][guided-attention] examples show how to schedule matrix
  products and overlap them with data transfers in Mosaic GPU.
- The [kernel rules example][kernel-rules] uses a projected composite to differentiate a native kernel in an XLA trace.
- The [kernel selection example][kernel-selection] shows how Ryft selects an implementation on a CPU without a native
  kernel compiler.
- The [paged attention example][paged-decode] splits a sequence into page ranges, then merges the partial attention
  results. Run it with `--fused` to see how one kernel can do both steps without storing intermediate arrays.
- The [StableHLO matrix multiplication example][stablehlo-matmul] builds a matrix product operation directly in MLIR,
  compiles it through PJRT and checks the result on the CPU.
- The [tile size example][tile-sizes] compares several cuTile kernels with an XLA matrix product on one NVIDIA GPU.

## Why "Ryft"?

The name comes from **Rust + Lift**. Tracing “lifts” a computation into a program that Ryft can transform for automatic
differentiation and just-in-time compilation. That suggested **`rift`**. Since the name was already taken, I chose
**`ryft`**. The short spelling also reflects the project's goal of fast, efficient execution.

[api-reference]: https://docs.rs/ryft
[checkpoint-recovery]: https://docs.rs/crate/ryft/latest/source/examples/checkpoints/recovery.rs
[checkpoint-timing]: https://docs.rs/crate/ryft/latest/source/examples/checkpoints/timing.rs
[core-batched-tracing]: https://docs.rs/crate/ryft/latest/source/examples/core/batched_tracing.rs
[core-composites]: https://docs.rs/crate/ryft-core/latest/source/src/operations/composites/
[core-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md#example
[cutile-example]: https://docs.rs/crate/ryft/latest/source/examples/kernels/cutile.rs
[datasets-hugging-face]: https://docs.rs/crate/ryft/latest/source/examples/datasets/hugging_face.rs
[datasets-training]: https://docs.rs/crate/ryft/latest/source/examples/datasets/training.rs
[experiments]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-experiments/README.md
[guide]: https://platanios.ai/ryft/
[guided-attention]: https://docs.rs/crate/ryft/latest/source/examples/kernels/guided_attention/main.rs
[hugging-face]: https://docs.rs/crate/ryft/latest/source/examples/checkpoints/hugging_face.rs
[inkling-2-import]: https://docs.rs/crate/ryft/latest/source/examples/models/inkling_2_import.rs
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
[mosaic-batched]: https://docs.rs/crate/ryft/latest/source/examples/kernels/mosaic_batched.rs
[optimizer-composition]: https://docs.rs/crate/ryft/latest/source/examples/optimizers/composition.rs
[optimizer-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-optimizers/README.md#example
[optimizers-lib]: https://docs.rs/crate/ryft-optimizers/latest/source/src/lib.rs
[paged-decode]: https://docs.rs/crate/ryft/latest/source/examples/kernels/paged_decode/main.rs
[renderer-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-sequences/README.md#renderer-example
[attention-benchmark]: https://platanios.ai/ryft/kernels/flash-attention-4.html
[attention-tutorial]: https://github.com/eaplatanios/ryft/blob/main/assets/articles/flash-attention-4/article.md
[flash-attention-4]: https://docs.rs/crate/ryft/latest/source/examples/kernels/flash_attention_4.rs
[ptx-product]: https://docs.rs/crate/ryft/latest/source/examples/kernels/ptx_matrix_product.rs
[ryft-checkpoints]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-checkpoints/README.md
[ryft-core]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md
[ryft-cuda]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/README.md
[ryft-datasets]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-datasets/README.md
[ryft-kernels]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md
[ryft-macros]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-macros/README.md
[ryft-mlir]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mlir/README.md
[ryft-models]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-models/README.md
[ryft-mosaic]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mosaic/README.md
[ryft-optimizers]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-optimizers/README.md
[ryft-pjrt]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-pjrt/README.md
[ryft-rocm]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-rocm/README.md
[ryft-sequences]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-sequences/README.md
[ryft-triton]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-triton/README.md
[ryft-xla]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md
[ryft-xla-sys]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md
[sequences-guide]: https://platanios.ai/ryft/training/sequences.html
[stablehlo-matmul]: https://docs.rs/crate/ryft/latest/source/examples/mlir/stable_hlo_matmul.rs
[tile-sizes]: https://docs.rs/crate/ryft/latest/source/examples/kernels/tile_sizes.rs
[tokenizer-example]: https://github.com/eaplatanios/ryft/blob/main/crates/ryft-sequences/README.md#tokenizer-example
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

#### Acknowledgments

<sup>
Thanks to <a href="https://runs-on.com/">RunsOn</a> for providing our GitHub Actions runners infrastructure.
</sup>
