# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

## [0.0.7] - 2027-01-02

### Added

- Added `kernels_flash_attention_4`, a single-file tour of causal attention. It checks the output, log normalizers and
  three gradients against an `f64` reference and can compare the PTX of derived and explicit gradients on both GPUs.

### Changed

- Moved the PTX attention benchmark to `ryft-cuda/benchmarks`. Run
  `cargo bench -p ryft-cuda --features ptx,kernels --bench flash_attention_4` from a checkout.
  It shares the tour's causal definitions and preserves the file format, timing options and handwritten formulas.
  The tour and matrix product example share `cuda::kernels::ptx::Device`.

## [0.0.6] - 2027-01-01

### Added

- Added the `s3` feature, which enables `object-store` and lets `ryft::FileSystemPath::parse` open `s3://` URLs.
- Added the `ptx` feature, which enables `cuda` and exposes `ryft::cuda::kernels::ptx` for writing CUDA kernels in Rust,
  at the level of PTX instructions. The `kernels_ptx_matrix_product` example introduces it with a Gram matrix product,
  and the `kernels_ptx_attention` example uses it for attention and its pullback, with a causal mask or for sequences
  with padding. Both run on a B200, and the attention with a causal mask also runs on a DGX Spark.

## [0.0.5] - 2026-12-30

### Added

- Added the `hugging-face` feature, which exposes `ryft::HuggingFaceFileSystem` for reading models and datasets on the
  Hugging Face Hub. Enable `checkpoints` as well to load Safetensors files from a model repository.
- Added the `datasets` feature, which exposes the new `ryft-datasets` crate through `ryft::datasets`. The `checkpoints`,
  `hugging-face`, `object-store`, and `xla` features extend it if they are enabled as well.
- Added the `sequences` feature, which exposes the new `ryft-sequences` crate through `ryft::sequences`. The crate
  contains tokenizers and conversation renderers for language models.
- Added the `transformer-engine` feature, which enables the Transformer Engine quantizer of `ryft-cuda` for `NVFP4`
  training.
- Added the `models_mixed_precision` example, which uses a custom reverse rule to quantize only the inputs of
  a projection's weight gradient to `FP8`.
- Added the `kernels_prompt_tree_attention` example for grouped-query attention over shared prompt prefixes. It checks
  the output and all three gradients with `BF16` products or reconstructed `NVFP4` inputs. On a B200 it also supports
  native `MXFP8` and `NVFP4` products and a mixed mode that uses `NVFP4` for scores and `MXFP8` for the other products.
  The optional `--online` schedule combines normalization with the output and approximates the backward correction.
- Added the `kernels_mosaic_schedule` example. It runs a portable kernel on the host and compiles it with a three-stage
  copy pipeline for Mosaic GPU.

### Changed

- Only `xla` is enabled by default. Add `checkpoints` to the features of `ryft` to keep using `ryft::checkpoints`
  and `#[derive(Checkpointable)]`, and add `optimizers` to keep using `ryft::optimizers`.
- The `object-store` feature now exposes `ryft::ObjectStoreFileSystem` without enabling `checkpoints`.
  Enable both features to save checkpoints to object stores.

## [0.0.4] - 2026-12-21

### Added

- Added `ryft::checkpoints`, which re-exports the new `ryft-checkpoints` crate.
- Added `ryft::mosaic`, which re-exports the new `ryft-mosaic` crate.
- Added `ryft::triton`, which re-exports the new `ryft-triton` crate.
- Added `ryft::cuda`, which re-exports the new `ryft-cuda` crate.
- Added `ryft::rocm`, which re-exports the new `ryft-rocm` crate.
- Added the default `checkpoints` feature to expose the checkpointing API through `ryft::checkpoints`.
- Added the `cuda` and `rocm` features to expose the launchers through `ryft::cuda` and `ryft::rocm` without requiring
  XLA. The `cuda` feature includes `ryft::cuda::collectives`. Enabling `xla` also exposes the custom call adapters.
- Added the optional `mosaic` and `triton` features to expose the kernel compilers through `ryft::mosaic` and
  `ryft::triton`. Triton follows the selected `cuda`, `rocm` and `xla` features, including versioned PJRT plugins.

### Changed

- The `cuda-12` and `cuda-13` features now enable `cuda`, and `rocm-10` enables `rocm`. Each includes the matching
  launcher and its XLA adapter alongside the PJRT plugin.

## [0.0.3] - 2026-12-14

### Added

- Added `ryft::kernels`, which re-exports the new `ryft-kernels` crate.
- Added `ryft::xla`, which re-exports the new `ryft-xla` crate.
- Added propagation for the `mps` feature of `ryft-xla-sys`.

### Changed

- Updated the `ryft-core`, `ryft-mlir`, `ryft-pjrt`, and `ryft-xla-sys` dependencies.

## [0.0.2] - 2026-03-02

### Changed

- Significantly enhanced the `Parameterized` trait.
- Updated the `ryft-pjrt` and `ryft-xla-sys` dependencies.

## [0.0.1] - 2026-02-22

### Added

- Initial release.

<!-- next-url -->
[0.0.1]: https://github.com/eaplatanios/ryft/compare/v0.0.1...HEAD
