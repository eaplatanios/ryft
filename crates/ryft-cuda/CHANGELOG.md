# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Added `CudaKernelArtifact::with_pointer_alignment`. Launches and command buffers reject device pointers that do not
  have the declared alignment.
- Added cuTile `Options::with_remarks` and `CompiledKernel::remarks`, which return the optimization remarks of
  `tileiras`.
- Added cuTile `Options::with_clamped_indices` to compile kernels with indices that need a runtime check. The kernel
  limits each such index to its valid range, and the compiler report lists it as `Emulated`.
- The cuTile compiler report now has a `partition[i]` setting for each array parameter that the kernel accesses.
  It tells whether all accesses use partition views, and otherwise which access does not and why.
- The cuTile compiler report now lists each loop's explicit pipeline hint as `Ignored`, including when using
  specialized PTX.
- The CUDA guide now shows how to check compiled kernels against the interpreter and how to check the tuner's reference
  against independent results.
- cuTile now supports `atomic_accumulate` and `reduce_sum` on tile views, including overlapping and clipped windows.
- cuTile now lowers rounding to the nearest integer, log-add-exp, integer shifts, leading zero counts, `argmin`, slices,
  concatenations, `stop_gradient` and `tag`. Slices and concatenations join up to 16 aligned blocks per axis.
- Added `CudaPeerKernel::submit_with_protocol` to order whole launches with counted signals and waits. A pair of devices
  can also copy disjoint windows between accessible outputs before publishing them.
- Added `xla::Mxfp8Quantizer` for `sm_100a`. One launch reads a `bf16` or `f32` matrix and quantizes its rows and
  columns independently for the forward and backward products, with either standard MXFP8 scales or scales rounded
  up to prevent clipping.
- Added `xla::Nvfp4Quantizer` for fused block scaling, ThreeFry stochastic rounding and packing on `sm_100a`. Training
  can pack rows and Hadamard-transformed columns directly from `bf16` and write both orientations of local weight tiles
  in one pass.
- Added `xla::Nvfp4Recipe` and `Nvfp4Quantizer::with_recipe`. `Nvfp4Recipe::Native` rounds the output cotangent with the
  stochastic conversion instruction of `sm_100a`, one ThreeFry word per four elements and reciprocal scales. Its codes
  differ from those of the portable implementation.
- `Nvfp4Recipe::Native` now contracts the packed operands with cuBLASLt, which scales and converts each result in the
  same call. The paired packer stores block scales in the order the product reads for activations and cotangents whose
  dimensions are multiples of 128.
- Added the `transformer-engine` feature with `xla::TransformerEngineQuantizer` and
  `xla::transformer_engine_runtime_provider`. They quantize the operands of `NVFP4` training with a
  Transformer Engine 2.22 library that the session loads from a trusted path, and contract them with cuBLASLt.

### Changed

- cuTile kernels now assume that every array starts at a multiple of 16 bytes, which lets `tileiras` load and store
  tiles with the Tensor Memory Accelerator. Buffers from XLA and CUDA allocations qualify. A direct launch with a
  misaligned pointer (e.g., to a subview) returns an error.
- `CuTileBinding::new` now accepts kernels with runtime checks that compilation has proven or replaced by limiting the
  index.
- cuTile kernels now use partition views for complete tiles of arrays of any rank, for tiles with an extent of 1 and for
  tiles of slices that start at a multiple of the tile.
- `Options::with_pointer_loads` now accepts read-only arrays of any rank.
- cuTile now ends a zero-based, unit-step `U32` loop at the smaller of its invariant runtime limit and its bound.
- cuTile can accumulate a matrix product directly into a loop-carried sum when the addition is its only use. This can
  change floating-point rounding.
- cuTile now retries strict `F32` atomic additions in smaller groups, starting from a device-scoped load.

### Fixed

- Fixed the DGX Spark launch benchmark to keep overlapping views aligned to 16 bytes and apply the graph crossover patch
  with GNU `patch`.
- Fixed the error for a counted loop whose index selects a tile inside a nested condition or loop.
- On macOS, cuTile no longer reports a spurious permission error when the compiler exits as the supervisor stops its
  process group.
- `atomic_accumulate` now preserves subnormal `F32` operands and results.
- `Nvfp4Quantizer` initializes random words for idle threads of partial tiles. Its native recipe handles overflowing
  reciprocals of tiny scales in both orientations. Recompile the PTX from `Nvfp4Quantizer::SOURCE` to use these fixes.
- `TransformerEngineQuantizer` computes current scales after rounding weights to `BF16`. Its forward and backward
  preparations use the same measured maximum, including when gathering weights across devices.
- The `NVFP4` packers and cuBLASLt products retain replicated meshes and manual variation. A random key alone cannot
  add variation to a scale. Unsupported output strides use the portable contraction. The runtime checks buffer alignment
  and the stream's CUDA context before submitting a product.

## [0.0.1] - 2026-12-21

### Added

- Initial release.
