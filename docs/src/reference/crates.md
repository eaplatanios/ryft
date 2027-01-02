# Crates

The Ryft workspace contains 17 libraries and four unpublished crates that run from a checkout of the
[repository](https://github.com/eaplatanios/ryft). `ryft-models` is not ready for release, and this guide does not cover
it yet. This page lists each remaining crate with its purpose, Cargo features, README, the chapters that use it and its
[API reference](api-reference.md). The details come from the manifests and READMEs at the commit that this guide
documents.

## Start with `ryft`

Most programs need one dependency, the `ryft` crate. It always includes `ryft-core`, `ryft-macros` and `ryft-kernels`
and re-exports the APIs of the first two at its root. Use `ryft::Array` for the built-in array and enable `xla` to use
`ryft::xla::Session` through the same dependency.
[Installation](../getting-started/installation.md#which-code-the-dependency-entries-install) explains the dependency
entries.

| Feature of `ryft` | What it adds | Where the reader finds it |
|---|---|---|
| None | `ryft-core`, `ryft-macros` and `ryft-kernels` | The crate root, `ryft::core`, `ryft::macros` and `ryft::kernels` |
| `xla` (default) | `ryft-xla`, `ryft-mlir` and `ryft-pjrt`, which bring in `ryft-xla-sys` | `ryft::xla`, `ryft::mlir` and `ryft::pjrt` |
| `ryft-mlir` and `ryft-pjrt` | The individual low-level bindings, each of which brings in `ryft-xla-sys` | `ryft::mlir` and `ryft::pjrt` |
| `optimizers` | `ryft-optimizers` | `ryft::optimizers` |
| `checkpoints` | `ryft-checkpoints` with Safetensors support | `ryft::checkpoints` |
| `datasets` | `ryft-datasets` with support for Parquet, Arrow and compressed files | `ryft::datasets` |
| `sequences` | `ryft-sequences` for tokenizing text and rendering conversations | `ryft::sequences` |
| `zarr` and `zstd` | `checkpoints` with Zarr support and Zstandard compression | `ryft::checkpoints` |
| `object-store` | The object store file system of `ryft-core`, which `checkpoints` and `datasets` can also use | `ryft::ObjectStoreFileSystem` |
| `s3` | `object-store` and support for `s3://` URLs | `ryft::FileSystemPath::parse` |
| `hugging-face` | The file system of `ryft-core` for repositories on the Hugging Face Hub, which `checkpoints` and `datasets` can also use | `ryft::HuggingFaceFileSystem` |
| `cuda` and `rocm` | `ryft-cuda` and `ryft-rocm` | `ryft::cuda` and `ryft::rocm` |
| `cuda-12`, `cuda-13` and `rocm-10` | `cuda` or `rocm`, `xla` and the matching PJRT plugin | `ryft::xla` with `Platform::Cuda` or `Platform::Rocm` |
| `tpu`, `neuron`, `metal` and `mps` | `xla` and the matching PJRT plugin | `ryft::xla` with the matching `Platform` |
| `cutile` | `cuda`, `xla` and the cuTile compiler of `ryft-cuda` | `ryft::cuda::kernels::cutile` |
| `ptx` | `cuda` and [PTX generation](../kernels/cuda.md#writing-ptx-in-rust) without XLA | `ryft::cuda::kernels::ptx` |
| `transformer-engine` | `cuda`, `xla` and NVFP4 quantization with NVIDIA Transformer Engine | `ryft::cuda::xla::TransformerEngineQuantizer` |
| `mosaic` | `xla` and `ryft-mosaic` | `ryft::mosaic` |
| `triton` | `ryft-triton` | `ryft::triton` |

`ryft` does not re-export `ryft-xla-sys`. You can also depend on individual crates when you need finer control over
their features. For example, `ryft-datasets` lets you enable `parquet` and `compression` independently.

The [feature flags](https://github.com/eaplatanios/ryft/blob/main/README.md#feature-flags) of the root README describe
each feature in more detail, and [Platform Support](platform-support.md) records which platform features have been run.

## Libraries

The libraries fall into the four groups of the [root README](https://github.com/eaplatanios/ryft/blob/main/README.md),
and `ryft` combines them. The purpose of each crate is the subtitle of its README, without a closing "for Ryft" or "in
Ryft". A crate with no features in the table has none of its own. The versions are those in the manifests at this
commit.

| Crate | Version | Purpose | Guide | API |
|---|---|---|---|---|
| [`ryft`](https://github.com/eaplatanios/ryft/blob/main/README.md) | `0.0.6` | A Rust framework for tracing, automatic differentiation, and just-in-time compilation | [Introduction](../index.md), [Installation](../getting-started/installation.md), [Quickstart](../getting-started/quickstart.md) | [`ryft`](../api/ryft/index.html) |

### Transform a Function

| Crate | Version | Purpose | Features | Guide | API |
|---|---|---|---|---|---|
| [`ryft-core`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-core/README.md) | `0.0.6` | Arrays, tracing, composable program transformations, and file systems | `hugging-face`, `object-store`, `s3` | [Backends and Contexts](../concepts/backends-and-contexts.md), [Transforms and Programs](../concepts/transforms-and-programs.md), [Differentiation](../differentiation/differentiation.md), [Batching](../batching/batching.md), [Built-In Operations](../operations/built-in-operations.md) | [`ryft_core`](../api/ryft_core/index.html) |
| [`ryft-macros`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-macros/README.md) | `0.0.6` | Procedural macros for parameters, operations, and kernels | | [Parameter Structures](../concepts/parameter-structures.md), [Adding a New Operation](../operations/adding-a-new-operation.md), [The Kernel Language](../kernels/kernel-language.md) | [`ryft_macros`](../api/ryft_macros/index.html) |

### Train and Run Models

| Crate | Version | Purpose | Features | Guide | API |
|---|---|---|---|---|---|
| [`ryft-sequences`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-sequences/README.md) | `0.0.2` | Sequence processors like tokenizers and renderers | `parallel`, `benchmark-allocations` | [Tokenizing Text and Conversations](../training/sequences.md) | [`ryft_sequences`](../api/ryft_sequences/index.html) |
| [`ryft-optimizers`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-optimizers/README.md) | `0.0.3` | Composable gradient-based optimizers | | [Optimizers](../training/optimizers.md), [Training a Network on XOR](../training/xor.md) | [`ryft_optimizers`](../api/ryft_optimizers/index.html) |
| [`ryft-checkpoints`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-checkpoints/README.md) | `0.0.3` | Saving and restoring model parameters and training state | `safetensors` (default), `hugging-face`, `object-store`, `zarr`, `zstd`, `xla` and the accelerator features | [Checkpointing](../training/checkpointing.md), [A Complete Training Loop](../training/complete-training-loop.md) | [`ryft_checkpoints`](../api/ryft_checkpoints/index.html) |
| [`ryft-datasets`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-datasets/README.md) | `0.0.2` | Datasets for training models | `checkpoints`, `compression`, `hugging-face`, `object-store`, `parquet`, `xla` and the accelerator features | [Datasets](../training/datasets.md), [A Complete Training Loop](../training/complete-training-loop.md) | [`ryft_datasets`](../api/ryft_datasets/index.html) |

### Compile for CPUs, GPUs and Other Accelerators

| Crate | Version | Purpose | Features | Guide | API |
|---|---|---|---|---|---|
| [`ryft-xla`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla/README.md) | `0.0.4` | Device arrays and just-in-time compilation with XLA | The accelerator features | [Sessions and Platforms](../xla/sessions-and-platforms.md), [Just-In-Time Compilation](../compilation/just-in-time-compilation.md), [Meshes and Sharded Arrays](../sharding/meshes-and-sharded-arrays.md) | [`ryft_xla`](../api/ryft_xla/index.html) |
| [`ryft-mlir`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mlir/README.md) | `0.0.6` | Rust APIs for building and transforming MLIR programs | | [Low-Level Bindings](low-level-bindings.md) | Not on this site |
| [`ryft-pjrt`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-pjrt/README.md) | `0.0.6` | Rust APIs for compiling and running programs with PJRT | The accelerator features | [Low-Level Bindings](low-level-bindings.md) | [`ryft_pjrt`](../api/ryft_pjrt/index.html) |
| [`ryft-xla-sys`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-xla-sys/README.md) | `0.0.6` | Native libraries and Rust bindings for XLA, MLIR, and PJRT | The accelerator features, `triton` and `generate-bindings` | [Installation](../getting-started/installation.md) | [`ryft_xla_sys`](../api/ryft_xla_sys/index.html) |

The accelerator features are `cuda-12`, `cuda-13`, `rocm-10`, `tpu`, `neuron`, `metal` and `mps`. Each one asks
`ryft-xla-sys` for the PJRT plugin of that accelerator. On Linux with a CUDA or ROCm feature, the `triton` feature of
`ryft-xla-sys` selects the GPU native archive, which contains the Triton compiler, and `generate-bindings` regenerates
the C API bindings during an XLA upgrade. The API reference on this site has no pages for `ryft-mlir`, for the reason
that [API Reference](api-reference.md#coverage-and-features) gives.

### Write Custom GPU Kernels

| Crate | Version | Purpose | Features | Guide | API |
|---|---|---|---|---|---|
| [`ryft-kernels`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-kernels/README.md) | `0.0.4` | Writing and verifying portable compute kernels in Rust | | [The Kernel Language](../kernels/kernel-language.md), [Using Kernels in Programs](../kernels/using-kernels-in-programs.md) | [`ryft_kernels`](../api/ryft_kernels/index.html) |
| [`ryft-cuda`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-cuda/README.md) | `0.0.3` | CUDA kernel loading, compilation, and execution support | `kernels`, `collectives`, `cutile`, `ptx`, `transformer-engine`, `xla`, `cuda-12` and `cuda-13` | [CUDA](../kernels/cuda.md), [FlashAttention-4](../kernels/flash-attention-4.md), [Custom Calls and Native Code](../extending/custom-calls-and-native-code.md) | [`ryft_cuda`](../api/ryft_cuda/index.html) |
| [`ryft-mosaic`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-mosaic/README.md) | `0.0.3` | Compiling and running Ryft kernels with Mosaic GPU | `xla` | [Mosaic GPU](../kernels/mosaic-gpu.md) | [`ryft_mosaic`](../api/ryft_mosaic/index.html) |
| [`ryft-triton`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-triton/README.md) | `0.0.3` | Compiling and running Ryft kernels using Triton on NVIDIA and AMD GPUs | `cuda`, `rocm`, `xla`, `cuda-12`, `cuda-13` and `rocm-10` | [Triton](../kernels/triton.md) | [`ryft_triton`](../api/ryft_triton/index.html) |
| [`ryft-rocm`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-rocm/README.md) | `0.0.3` | ROCm kernel loading and execution support | `xla` and `rocm-10` | [Triton](../kernels/triton.md) | [`ryft_rocm`](../api/ryft_rocm/index.html) |

`ryft-kernels` defines and verifies a kernel and runs it in the host interpreter. The other four compile a verified
kernel for a GPU or launch a compiled one. In each of them the `xla` feature adds the adapter that embeds the kernel
in an XLA program. A platform feature of `ryft`, such as `cuda-13`, selects the PJRT plugin that runs that program.

## Tools in the Repository

These crates are not published. Run them from the root of a checkout with `cargo run -p <crate>` or
`cargo test -p <crate>`, as their READMEs describe. The root README lists the first one as a tool. The other two check
this guide and the macros.

| Crate | Directory | Purpose | Features |
|---|---|---|---|
| [`ryft-experiments`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-experiments/README.md) | `crates/ryft-experiments` | End-to-end training and evaluation with Ryft | `safetensors` (default), `zarr`, `performance-benchmarking`, `cutile` and the accelerator features |
| [`ryft-docs`](https://github.com/eaplatanios/ryft/blob/main/crates/ryft-docs/README.md) | `crates/ryft-docs` | Checks, builds, and previews the Ryft guide | |
| [`ryft-macros-tests`](https://github.com/eaplatanios/ryft/tree/main/crates/ryft-macros-tests) | `crates/ryft-macros-tests` | Tests for Ryft macros | |

`ryft-macros-tests` has no README. It compiles programs that use the derives and attribute macros against `ryft`,
including programs that must fail to compile. `ryft-docs` depends on no other Ryft crate. It checks the examples as
downstream Cargo projects, using the local checkout for Ryft dependencies so it can test changes before publication. The
published dependency entries pin the corresponding Git commit.

## How the Crates Depend on Each Other

The following table lists the dependencies of each of these libraries on other Ryft crates. An optional dependency is
enabled by the feature in parentheses. The dependencies point from the integrations toward the core:

| Crate | Ryft dependencies | Optional Ryft dependencies |
|---|---|---|
| `ryft-macros` | None | None |
| `ryft-core` | `ryft-macros` | None |
| `ryft-kernels` | `ryft-core`, `ryft-macros` | None |
| `ryft-optimizers` | `ryft-core`, `ryft-macros` | None |
| `ryft-sequences` | None | None |
| `ryft-checkpoints` | `ryft-core`, `ryft-macros` | `ryft-pjrt`, `ryft-xla` (`xla`) |
| `ryft-datasets` | `ryft-core` | `ryft-checkpoints` (`checkpoints`), `ryft-pjrt`, `ryft-xla` (`xla`) |
| `ryft-xla-sys` | None | None |
| `ryft-mlir` | `ryft-xla-sys` | None |
| `ryft-pjrt` | `ryft-xla-sys` | None |
| `ryft-xla` | `ryft-core`, `ryft-kernels`, `ryft-macros`, `ryft-mlir`, `ryft-pjrt`, `ryft-xla-sys` | None |
| `ryft-cuda` | None | `ryft-core`, `ryft-kernels`, `ryft-macros` (`kernels`), `ryft-pjrt`, `ryft-xla` (`xla`) |
| `ryft-rocm` | None | `ryft-core`, `ryft-kernels`, `ryft-pjrt`, `ryft-xla` (`xla`) |
| `ryft-mosaic` | `ryft-core`, `ryft-kernels`, `ryft-macros`, `ryft-mlir`, `ryft-xla-sys` | `ryft-pjrt`, `ryft-xla` (`xla`) |
| `ryft-triton` | `ryft-core`, `ryft-kernels`, `ryft-macros`, `ryft-mlir`, `ryft-xla-sys` | `ryft-cuda` (`cuda`), `ryft-rocm` (`rocm`), `ryft-pjrt`, `ryft-xla` (`xla`) |
| `ryft` | `ryft-core`, `ryft-kernels`, `ryft-macros` | The others except `ryft-xla-sys`, through the features above |

Two consequences follow for a project. First, `ryft` with `default-features = false` builds without any native code,
because none of its three required crates depends on `ryft-xla-sys`. Second, a build that includes `ryft-triton` or
`ryft-mosaic` includes `ryft-xla-sys`, whose build script downloads the native archive on the first build. That is why
the `triton` feature of `ryft` downloads the archive even without `xla`.
[Architecture and Extensibility](../extending/architecture-and-extensibility.md) follows a computation through these
crates.
