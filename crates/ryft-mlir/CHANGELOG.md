# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

## [0.0.7] - 2027-01-02

### Changed

- Updated the dependency on `ryft-xla-sys` to 0.0.7.

## [0.0.6] - 2027-01-01

### Changed

- Updated the dependency on `ryft-xla-sys` to 0.0.6.

## [0.0.5] - 2026-12-30

### Added

- Added `mosaic_gpu.cumulative_reduction` and `CumulativeReductionKind` for inclusive scans in either direction.
- Added `commit_a_read_only` to `mosaic_gpu.tcgen05_commit_arrive` to track completion of reads of operand A.

### Changed

- Updated StableHLO to 1.27.6. Shape refinement now handles bitcasts that change the element width, and the interpreter
  preserves unsigned indices when evaluating slices, gathers and scatters.
- The inline LLVM memory intrinsics now take the byte count as a constant operand. Mosaic TPU loads and stores take
  their sublane mask as a vector operand.

### Removed

- Removed `mosaic_gpu.reinterpret_cast` from the Mosaic GPU wrappers following its removal from JAX.
- Removed `bufferization.clone` following its removal from MLIR.

## [0.0.4] - 2026-12-21

### Added

- Added support for LLVM intrinsics that return void, by allowing for `None` as the result type
  in `llvm::call_intrinsic`.

## [0.0.3] - 2026-12-14

### Added

- Added `ryft_mlir::Error` and converted instances of panics throughout the library to fallible functions.
- Added typed attribute accessor functions like `Operation::dense_integer_32_array_attribute`.
- Added `TensorTypeRef::element_type`.
- Added missing `affine` dialect operations.
- Added missing `arith` dialect operations.
- Added support for the `async` dialect.
- Added support for the `bufferization` dialect.
- Added support for the `complex` dialect.
- Added support for the `emit_c` dialect.
- Added support for the `gpu` dialect.
- Added support for the `linalg` dialect.
- Added support for the `llvm` dialect.
- Added support for the `math` dialect.
- Added support for the `memref` dialect.
- Added support for the `nvgpu` dialect.
- Added support for the `nvvm` dialect.
- Added support for the `pdl` dialect.
- Added support for the `scf` dialect.
- Added support for the `shape` dialect.
- Added support for the `sparse_tensor` dialect.
- Added support for the `tensor` dialect.
- Added support for the `transform` dialect.
- Added support for the `ub` dialect.
- Added support for the `vector` dialect.
- Added support for the Triton `tt` and `ttg` dialects.
- Added support for the Mosaic GPU dialect.
- Added support for the Mosaic TPU dialect.
- Added support for the `erf` operation from the `chlo` dialect.
- Added support for the `real_dynamic_slice` operation from the `stablehlo` dialect.
- Added StableHLO mesh and sub-axis attribute wrappers.
- Added StableHLO `exp2`, `log2`, and `fma` operation wrappers.
- Added signless and unsigned integer `Context` constructors for widths `1`, `2`, `4`, `8`, `16`, `32`, `64`, and
  `128`, plus `bool_type` as an alias for `i1_type`.
- Added the builtin `TokenTypeRef` and `Context::token_type` for the new builtin `token` type.
- Added a wrapper for the new Triton `tt.atomic_poll` operation.
- Added support for the new optional `result_tilings` attribute of the StableHLO `custom_call` operation.
- Added the StableHLO `collective_reduce` operation and CHLO `top_k` (including `is_stable`), `scan`, and `mulhi`
  operations.
- Added the Shardy `ReductionOperation` enum along with the new reduction operation accessors and constructor
  parameters for tensor sharding attributes and the `all_reduce` and `reduce_scatter` operations.
- Added `shardy::is_elementwise` for querying Shardy's sharding propagation behavior on MLIR operations.
- Exposed the GPU object-selection constructor and destructor priority and the `gpu-attach-select-object` pass.
- Added typed wrappers for the Triton `tt.clmul` and `tt.fpsan_compact_exp2` operations.
- Extended StableHLO `dot_general` to accept extra operands and typed block scaling and sparsity configurations.

### Changed

- Upgraded to the LLVM, StableHLO (v1.27.2), Shardy, and Triton revisions pinned by OpenXLA commit
  `81e0dbf11b269cffad51cfc546dab6f078249227` and JAX commit `9564ca1d3df0d312cad4346458b8d41ce5204ff7`.
- Changed all `OperationBuilder::add_*` functions to return `Result<Self, Error>` and report context mismatches
  immediately. Callers must now handle each addition's result (for example, using `?` in builder chains). A failed
  addition consumes the builder and destroys its owned regions, including any rejected regions passed to that addition.
- Updated the StableHLO `composite` operation to support regions.
- Updated StableHLO `collective_broadcast` to accept multiple data tensors and optional dynamic roots. Both new
  collective root APIs exclude the root-index tensor from their inferred results.
- Minor performance optimizations for some of the `shardy` dialect builders.
- Updated GPU target-attachment passes for LLVM's split native registration families while preserving bulk registration.
- Made LLVM masked load, store, gather, and scatter alignments optional `i64` attributes. Omitting alignment selects
  the element type's ABI alignment.
- Updated canonical printer expectations for module visibility, function calls, LLVM operations, Mosaic GPU
  properties, and Vector operations.
- Updated Index, NVVM, NVGPU, and `sparse_tensor` enum attributes to the LLVM enum attribute syntax.

### Removed

- Removed the LLVM `strip.invariant.group` operation deleted upstream.
- Removed the LLVM dialect `TokenTypeRef` and `Context::llvm_token_type` following the upstream MLIR replacement of
  `!llvm.token` with the builtin `token` type, which is now wrapped by the builtin `TokenTypeRef` and
  `Context::token_type`. Note that builtin token values cannot cross function boundaries (producing operations must
  have the MLIR `TokenProducerTrait` and consuming operations must have the `TokenConsumerTrait`).
- Removed the EmitC `apply` operation wrapper following the upstream removal of the deprecated `emitc.apply`
  operation, whose functionality is covered by the existing `address_of` and `dereference` operation wrappers.
- Removed the 22 named Linalg elementwise operations deleted upstream. Use `linalg.elementwise` with `ElementwiseKind`.
- Removed Mosaic GPU `wait` and temporary `arrive_dyn_expect_tx_supported` wrappers removed by the pinned JAX revision.

## [0.0.2] - 2026-03-02

## Changed

- Upgraded the XLA dependency to a newer version.

## [0.0.1] - 2026-02-22

### Added

- Initial release.

<!-- next-url -->
[0.0.1]: https://github.com/eaplatanios/ryft/compare/v0.0.1...HEAD
