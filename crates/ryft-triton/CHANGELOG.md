# Changelog

## [Unreleased] - Release Date

### Added

- Support CUDA compute capability `10.0` (SM100) for direct Triton compilation and XLA execution. F32 and F16
  maximum reductions preserve NaNs and signed zeros without requiring architecture-specific warp instructions.
- Support CUDA 12.9 direct compilation with assembler 12.9.86 and PTX 8.8.
- Direct typed Triton lowering and native compiler invocation for portable Ryft kernels.
- Report effective compiler stages, rejected buffering overrides, ignored producer warp counts, layout and precision
  choices, and copies implemented with private snapshots.
- Insert a workgroup barrier when reading a slice after a whole write to the same write-only window in a straight-line
  parallel grid.
- Promote whole private F32 scratch windows to local values and support waited copies from read-only inputs.
- Order a masked swap with a workgroup barrier when its old value goes directly to a separate output window.
- Lower F32 exponentials and explicit F64 accumulation for sum reductions, masking physical padding before the sum.
- Support BF16, I32 and U32 device parameters and typed loads and stores alongside F32.
- Support elementwise minimum and maximum on I32 and U32 values and conversions between them. Kernels can
  clamp a signed index before using it as an unsigned tile coordinate.
- Support dense F16 parameters, masked loads and stores, F32 conversions, comparisons, sum and maximum reductions,
  and F16 matrix products with F32 accumulation.
- Lower F32 `argmax` with I32 results, selecting the first NaN or first maximum.
- Support masked, indirect page loads, F32 maximum and reciprocal square root, and BF16 matrix products with F32
  accumulation, including the four-row tiles in the paged attention example.
- Lower provably disjoint, clipped tile stores through dynamically indexed read-write windows.
- Lower flat block indices combining parallel workers and sequential steps when the shared mixed-radix tiling proof
  establishes disjoint windows, including masked tails.
- Preserve source strides when copying from a read-only window projected along singleton batch axes.
- Identify rejected instructions and their source scopes in compiler diagnostics when available.
- XLA integration in `ryft_triton::xla` behind the `xla` feature, including `TritonCustomCallAdapter`, which moved from
  `ryft-xla` (whose `triton` feature was removed). It adapts ROCm artifacts through `ryft_rocm::xla`.

### Changed

- Ignore comments and whitespace between Rust tokens in the lowering digest, including the shared kernel analyses.
  Regenerate compiler configurations, AOT bundles and tuning records once for the new digest.
- Use the schedule from the compiler report for code generation keys. Scratch limits still distinguish tuning
  trials even when they produce identical code.
- Report the native kernel's dynamic shared memory requirement and the configured limit when it exceeds the budget.
- Include the shared kernel analyses in the compiler configuration digest.
- Updated ROCm PJRT platform admission to HIP 7.17 from TheRock 10.2.0.
- Updated CUDA 13 compiler and PJRT platform admission to CUDA 13.4, retaining PTX 9.0 for assembler 13.0.88.
- Compile through the standard `ryft-xla-sys` C ABI using a cloned typed MLIR module instead of a standalone executable.
- Record source/toolchain identity and linked capabilities in schema 1; remove executable paths, hashes and protocols.
- Use cooperative cancellation around synchronous compilation, retaining bounded artifacts and diagnostics.
- Reject `gfx908` before native lowering because the pinned Triton compiler lacks that target.
