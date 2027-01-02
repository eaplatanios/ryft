# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- next-header -->
## [Unreleased] - Release Date

## [0.0.4] - 2027-01-02

### Added

- Added `xla::Nvfp4Recipe::TransformerEngine`, which packs a `bf16` activation together with its Hadamard transform into
  the codes, block scales and global scales of NVIDIA Transformer Engine 2.22 with Ryft's own kernels, without loading
  the library. A tile maxima kernel reads the input once through tensor maps, and a paired packer computes the transform
  with tensor core products and stores 32 bytes per instruction. Stochastic rounding reads the state as the seed and
  offset of the library's Philox generator. The recipe contracts with cuBLASLt and returns an error for requests that
  it cannot serve. Weights are packed in square tiles with the library's tile arithmetic after rounding to `bf16`, and
  the quantizer declares `bf16` as their precision.
- Added `kernels::ptx::attention` with the `ptx` and `kernels` features. Lower verified forward, row statistics and
  backward definitions for B200 or DGX Spark, inspect the resulting PTX and replay the assembled pass in a CUDA graph.
- The `flash_attention_4` Cargo benchmark runs handwritten, explicit and derived formulas against the same inputs.
  It uses the same causal definitions as the `kernels_flash_attention_4` tour.
- Added `kernels::ptx::Device` for PTX callers that need a CUDA context, stream and device memory.

### Changed

- `xla::Mxfp8Quantizer` packs a `bf16` matrix whose dimensions are multiples of 128 in blocks of 128 × 128 that
  write their scales in the tiled order of cuBLASLt. Both encodings now keep the input order, and cuBLASLt reads a
  column-blocked operand in that order, so a product of two packed inputs neither transposes elements nor rearranges
  scales. A `bf16` product that requests `bf16` accumulation over complete tiles of 128 × 128, like the forward
  product, now also uses cuBLASLt and accumulates in `f32`.

## [0.0.3] - 2027-01-01

### Added

- Added the `ptx` feature and `kernels::ptx` for writing CUDA kernels in Rust, at the level of PTX instructions.
  The author schedules warps, instructions and synchronization directly. The module checks complete programs, prints
  deterministic PTX for `sm_100a` and `sm_121` and assembles it. `AssembledKernel::artifact` returns the
  `CudaKernelArtifact`. See the `kernels_ptx_matrix_product` example of `ryft`.
- Added the `kernels` feature, which `collectives` includes. Together with `ptx`, it adds `kernels::ptx::Elementwise`
  for PTX kernels that take their formulas from a verified portable definition, and `kernels::ptx::PTX_LANGUAGE_SHA256`,
  a digest of the module for the configuration keys of their compilers.
- Added `CudaTensorMap` and `CudaKernelArgument::TensorMap` for kernels that take tensor maps by value. Describe the
  tiles with `CudaTensorMapLayout` and encode them with `CudaKernelLauncher::encode_tensor_map`.
- Added `CudaKernelArtifact::with_cluster`. Launches and captured graphs reject an image that requires a different
  cluster shape and a grid that does not consist of whole clusters. XLA custom calls and cuTile kernels bound to a PTX
  entry preserve the declaration.
- Added `CudaKernelParameterBinding::TensorMap` for artifacts with tensor maps in XLA programs. The handler encodes the
  map for the buffer of each execution. An array can now supply several arguments of one kernel.
- Added `CudaKernelLauncher::resources`, which reports the registers, local memory, shared memory, thread limit and
  cluster shape of a loaded kernel.

### Changed

- `CudaKernelArgument`, `CudaKernelParameterType` and `CudaKernelParameterBinding` each have the new variant
  `TensorMap`, so exhaustive matches need another arm.
- `CudaKernelArgument::r#type` now borrows the argument.
- `CudaKernelParameterBinding` no longer implements `Copy`, and `CudaKernelParameterBinding::r#type` borrows the
  binding.
- Loading a kernel that must run in clusters without fixing their shape now fails with `Error::InvalidArgument`. A
  launch previously failed with `Error::Submission`. A block with more threads than the loaded kernel supports is also
  rejected before it is enqueued.

## [0.0.2] - 2026-12-30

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
  Atomic additions preserve subnormal `F32` inputs and results. Strict `F32` additions start from a device-scoped load
  and retry in groups of at most 512 elements.
- cuTile now lowers rounding to the nearest integer, log-add-exp, integer shifts, leading zero counts, `argmin`, slices,
  concatenations, `stop_gradient` and `tag`. Slices and concatenations join up to 16 aligned blocks per axis.
- Added `xla::Mxfp8Quantizer` for `sm_100a`. One launch reads a `bf16` or `f32` matrix and quantizes its rows and
  columns independently for the forward and backward products, with either standard MXFP8 scales or scales rounded
  up to prevent clipping.
- `xla::Mxfp8Quantizer` now contracts the packed inputs of each product that accumulates in `f32` over whole tiles of
  128 contracted elements with cuBLASLt, which writes the result at its final data type. A quantized backward product
  with a `bf16` cotangent no longer stores a full-size `f32` result and converts it.
- Added `xla::Nvfp4Quantizer` for fused block scaling, ThreeFry stochastic rounding and packing on `sm_100a`. Training
  can pack rows and Hadamard-transformed columns directly from `bf16` and write both orientations of local weight tiles
  in one pass. The packed arrays retain replicated meshes and manual variation. A random key alone cannot add variation
  to a scale.
- Added `xla::Nvfp4Recipe` and `Nvfp4Quantizer::with_recipe`. `Nvfp4Recipe::Native` rounds the output cotangent with the
  stochastic conversion instruction of `sm_100a`, one ThreeFry word per four elements and reciprocal scales. It divides
  by tiny scales whose reciprocals overflow. Its codes differ from those of the portable implementation.
- `Nvfp4Recipe::Native` now contracts the packed inputs with cuBLASLt, which scales and converts each result in the same
  call. The paired packer stores block scales in the order the product reads for activations and cotangents whose
  dimensions are multiples of 128. The products retain replicated meshes and manual variation, and unsupported output
  strides use the portable contraction. The runtime checks buffer alignment and the stream's CUDA context before
  submitting a product.
- Added the `transformer-engine` feature with `xla::TransformerEngineQuantizer` and
  `xla::transformer_engine_runtime_provider`. They quantize the inputs of `NVFP4` training with a Transformer Engine
  2.22 library that the session loads from a trusted path, and contract them with cuBLASLt. The quantizer declares
  `BF16` as its weight precision, so its products compute current scales after rounding weights to `BF16`. Their forward
  and backward preparations use the same measured maximum, including when gathering weights across devices.
- `CudaPeerKernel` now supports rings of two to eight GPUs. Each rank reads immutable inputs on the preceding GPU and
  writes exclusive outputs on the next GPU.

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
- `Nvfp4Quantizer` now divides pairs of values together when packing both orientations. For tiled scales, the column
  pass reuses the input staged by the row pass in shared memory.

### Fixed

- Fixed cuTile kernels that load an output again after storing it (e.g., `output.store(output.load_or(0.0) + product)`
  in a sequential grid step). They could read the elements from before the store because `tileiras` does not invalidate
  the first level cache after a store that uses the Tensor Memory Accelerator. Ryft now disables the accelerator for
  every store whose array a later load can read.
- Fixed cuTile kernels that load a tile of an output through element pointers and store to the same elements again after
  moving its elements to other positions (e.g., `window.store(window.load().transpose([1, 0]))` for an 8x8 slice that
  does not start at a multiple of 8) or after combining a tile of fewer than 128 elements with row or column reductions
  (e.g., `output.store(output.load_or(0.0) + sums.broadcast([16, 2], [1]))`). They could return wrong numbers because
  `tileiras` omits a barrier for some tile shapes (e.g., 8x8, 16x4 and 32x2). Ryft now loads such a tile through a view
  that starts at the tile. In-place updates of small tiles with row or column reductions can take up to 2.6 times as
  long as before.
- Loading a kernel that needs more than 512 KiB of local memory per thread now returns an error with the required size.
  Some cuTile kernels with 128x128 tiles and row sums compile to such code, and each launch failed with
  `CUDA_ERROR_INVALID_VALUE`.
- Fixed the DGX Spark launch benchmark to keep overlapping views aligned to 16 bytes and apply the graph crossover patch
  with GNU `patch`.
- Fixed the error for a counted loop whose index selects a tile inside a nested condition or loop.
- On macOS, cuTile no longer reports a spurious permission error when the compiler exits as the supervisor stops its
  process group.

## [0.0.1] - 2026-12-21

### Added

- Initial release.
