# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

## [0.0.7] - 2027-01-02

### Changed

- Repackaged the native bindings for Ryft 0.0.7 with the same OpenXLA revision and precompiled archives.

## [0.0.6] - 2027-01-01

### Changed

- Repackaged the existing native bindings for Ryft 0.0.6 with the same OpenXLA revision.

## [0.0.5] - 2026-12-30

### Added

- Added `XLA_BUILD`, the number of the native build for `XLA_COMMIT`. Native archives are now released as
  `ryft-xla-sys-<XLA_COMMIT>-<XLA_BUILD>`, so a commit can be rebuilt without replacing published archives.
- Added Protobuf fields for the GPU compilation target, memory bus width, tiling, collective operations and graph
  splitting. The compilation target can select CUDA feature extensions independently of the physical device.
- Added bindings for `XLA_FFI_LogicalDeviceInfo_Get`, `mlirRegionGetParentOperation` and the MLIR PDL functions that
  read and return blocks and regions.

### Changed

- Updated OpenXLA to `4bc010d082a216b3ff04aad7b22fb94312f26b4c` and Triton to
  `7b35e54aea340b84b74a02c2cbf010e385bea89e`. Both CUDA builds use NCCL 2.32.7.
- Updated JAX to `0b6c3c1920bbb531972484e135636c0bf6dd0c19` for Mosaic GPU resource version 6. The handler accepts
  a memory mode for each buffer and can reuse the collective address table across launches.
- Updated the TPU and Neuron PJRT plugins to `libtpu` version `0.0.55` and `libneuronxla` version
  `3.0.14080.0+c36166a1`, respectively.
- Regenerated the bindings with `bindgen` 0.73.2. The opaque XLA FFI and LLVM types no longer implement `Copy`
  or `Clone`.

### Fixed

- Fixed linking on Apple Silicon when XNNPACK's Arm SME kernels require Clang runtime support.
- Preserved pending reductions when importing XLA shardings and exporting Shardy conversions at call boundaries.
- Fixed deserialization of the NVVM barrier phase in Mosaic GPU kernels.
- The Triton compiler accepts accelerated CUDA targets such as `9.0a` and `10.3a` and rejects architectures that XLA
  would downgrade for the selected PTX version.
- Fixed duplicate Zstandard symbols on Linux by linking XLA and other Rust dependencies to the same `zstd-sys` library.
- Added an XLA patch that makes the threshold of the Jacobi rotations of the `Eigh` custom call depend on the data type
  of its input. The previous threshold limited the accuracy of `f64` eigendecompositions.

## [0.0.4] - 2026-12-21

### Added

- Added distributed runtime bindings for atomic counter increments and recursive key deletion.

## [0.0.3] - 2026-12-14

### Added

- Added CUDA 12, CUDA 13, and ROCm 10 static archives to the native release workflow. Triton builds select the
  corresponding GPU archive when a GPU feature is enabled.
- Added native bindings for converting XProf `XSpace` traces into XLA feedback-directed optimization profiles and
  aggregating multiple instruction profiles at a configurable percentile.
- Added support for Linux AArch64.
- Added C++ bindings for the `affine`, `arith`, `bufferization`, `builtin`, `complex`, `gpu`, `llvm`, `mosaic_gpu`,
  `mosaic_tpu`, `nvgpu`, `shape`, `sparse_tensor`, `transform`, Triton `tt` and `ttg`, and `ub` MLIR dialects.
- Added the `mps` feature for loading the `jax-mps` PJRT plugin (version `0.10.10`) on macOS AArch64.
- Added the `cuda` module for launching precompiled CUDA kernels through `ryft-cuda` using PJRT clients and XLA FFI
  buffers and streams. Includes client CUDA version queries and launcher construction, plus unsafe buffer and stream
  adapters, behind the `cuda-12` and `cuda-13` features.
- Added Mosaic GPU type ID and serde-pass bindings, versioned bytecode/resource constants, CUDA-only `mosaic_gpu_v2`
  runtime registration, upstream Complex attribute bindings, and a source-owned UB poison attribute C API bridge.
- Added a native C ABI and Rust bindings for direct verified Triton module compilation in GPU-configured archives,
  with typed resource metadata, owned outputs, and explicit compiler availability on CPU archives.

### Changed

- Upgraded OpenXLA to `81e0dbf11b269cffad51cfc546dab6f078249227` with its LLVM, StableHLO, Shardy, and Triton
  revisions. Adapted JAX `9564ca1d3df0d312cad4346458b8d41ce5204ff7` to XLA's relocated GPU lowering APIs
  and LLVM's target-specific command-line options.
- Migrated the native build to Bazel 9.3.3 modules. CPU and CUDA builds use the glibc 2.31 sysroot for C++20 support.
  The CUDA 13 configuration uses SDK 13.4.1. ROCm builds use TheRock 10.2.0 and the glibc 2.35 sysroot.
- Synchronized the Protobuf definitions for unsigned FP8, scheduler estimates and debug options, including the
  retirement of debug option 475. Updated the generated XLA FFI and MLIR bindings and exposed Shardy's
  elementwise classification to inline lowering.
- Used LLVM's `bit_cast` in the Triton NVIDIA lowering to support the pinned Linux standard library.
- Initialized the OpenXLA GPU client's stream options explicitly to support the pinned Linux standard library.
- Limited CUDA Triton output to PTX 9.0 for the qualified CUDA 13.0 assembler.
- Updated the JAX Mosaic GPU serde pass to compile with the NVVM barrier's new builder signature.
- Updated the ROCm plugin feature, artifact names, environment variables and path accessor to ROCm 10.
- Removed the obsolete `enable_libnvjitlink_support` Bazel flag following XLA's unconditional nvJitLink support.
- Removed the CUDA 12 `sm_50` target because the pinned Eigen headers require compute capability 6.0 or newer.
- Used the shared Bash copy recipe for LLVM operation shards on Windows and preserved copied C++ source bytes.
- Retained absolute junctions in the Windows LLVM source overlay by opting it out of Bazel's reproducible repository
  contents caching, whose relative link rewriting made sources inaccessible through the execroot junction.
- Avoided Windows SDK floating-point classification overloads in XNNPACK integer min/max reductions while preserving
  floating-point NaN handling.
- Preserved the target triple in XLA's embedded constant objects so macOS archives include platform version
  commands and link without missing-platform warnings.
- Regenerated native bindings for XLA FFI custom options, split GPU pass registrations and the LLVM C API changes,
  including the additional DI string type character-type argument and removal of obsolete MHLO domain attributes.
- Synchronized XLA Protobuf fields, enums and optional-presence semantics, including BLASLt algorithm configurations,
  target-machine options, GPU device metadata, memory statistics, compiler variants and profiler multipass settings.
- Replaced the LLVM dialect token type C++ bindings (`mlirTypeIsALlvmTokenType` and `mlirLlvmTokenTypeGet`) with
  builtin dialect token type bindings (`mlirTypeIsAToken` and `mlirTokenTypeGet`) following the upstream MLIR
  replacement of `!llvm.token` with the builtin `token` type.
- Updated the `sdyTensorShardingAttrGet` binding for the new trailing reduction operation argument and added the
  `sdyTensorShardingAttrGetReductionOp` binding.
- Synchronized mirrored XLA protobuf definitions with the new OpenXLA pin: added the `F6E3M2FN` and `F6E2M3FN` buffer
  types, the mesh iota transform, the named sharding reduction operation, new GPU topology and GPU device information
  fields, new `DebugOptions` fields and support types, and the `OpMetadata` payload message, and removed fields whose
  tags are now reserved upstream.
- Updated CUDA 12 and ROCm 10 Bazel build configuration for the new OpenXLA toolchain dependencies, including the
  inherited `rules_ml_toolchain` revision and hermetic ROCm distribution.
- Updated the PJRT TPU plugin to `libtpu` version `0.0.47`.
- Updated the PJRT Neuron plugin to `libneuronxla` version `3.0.5356.0+c743c3ec`.
- Synchronized mirrored XLA protobuf definitions for command buffer command types, autotune backends, debug options,
  and GPU deviceless CUB mode.
- Synchronized StableHLO C API bindings with upstream mesh and sub-axis attributes.
- Pinned macOS Bazel artifacts to a macOS `11.0` deployment target so the published static library remains linkable
  from Rust consumers that target the workspace baseline.
- Compiled the native XLA/MLIR archive with hidden C++ symbol visibility while explicitly exporting source-owned C API
  entry points, avoiding symbol interposition with PJRT plugins that bundle their own XLA/MLIR copy.
- Generated the native compiler's XLA, JAX, and Triton version metadata from the Bazel source pins, with Bazel
  verifying the Triton revision against OpenXLA.

### Fixed

- Fixed the distributed runtime key-value lookups (i.e., `PJRT_Distributed_Runtime_Client_Blocking_Key_Value_Get` and
  `PJRT_Distributed_Runtime_Client_Key_Value_Try_Get`) returning a native value that their caller could not release.
  Their argument structs now return a `value_deleter` for it.

## [0.0.2] - 2026-03-02

### Changed

- Upgraded the OpenXLA dependency pin to commit `15bc20b490170c25a4f4669d10573c6a601c0077`.
- Updated bindgen input headers to include `pjrt_c_api_abi_version_extension.h`.
- Synchronized `DebugOptions` protobuf definitions with upstream `xla.proto` additions at tags `455`, `456`, and `457`.

## [0.0.1] - 2026-02-22

### Added

- Initial release.

<!-- next-url -->
[0.0.1]: https://github.com/eaplatanios/ryft/compare/v0.0.1...HEAD
