# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Initial release.
- Added cuTile lowering for F32 `argmax` with I32 results, selecting the first NaN or first maximum.
- Added dynamic reference indices, clipped tile updates and checked tile coordinates with provable bounds.
- Extended cuTile copies into private scratch to handle read-only windows projected along singleton batch axes.
- Split large whole-array elementwise kernels across CUDA blocks automatically when the grid has no axes.
  Direct launches and CUDA graphs preserve shifted inputs, using ordered sections to reduce temporary storage
  for large contiguous maps. The launcher reuses CUDA graph nodes for sections that need copies, even when
  buffer addresses change. Allocating scratch inside the graph lets CUDA reuse memory across stream waits
  without changing the application's memory pool settings. CUDA custom calls record `snapshot_inputs` explicitly
  so extracted artifacts retain their input overlap policy. Ambiguous snapshot bindings require the annotated
  kernel call for extraction.
- Added `CudaKernelLauncher::prepare` to load a module and upload eligible private graphs before the first launch
  without running kernels or copying device data. Alternating two synchronized streams preserves both graphs.
  A failed completion record no longer prevents reclamation on other streams.
- Preserved the failing instruction and its source scopes in cuTile diagnostics when available.
- Report ignored cuTile pipeline hints, rejected scratch budgets, layout and precision choices, and copies
  implemented with private snapshots.
- Added `CudaKernelGraph` for direct single-stream replay with private modules, fixed bindings, stream completion
  and explicit teardown. The ordinary launcher and XLA provider continue to reject capturing streams.

### Changed

- The `cutile` feature now includes both compilation and manifest validation. The feature merge preserves existing
  cuTile manifests, ahead-of-time bundles, and tuning records. Schedule tuning now finds the intermediate build's
  measurements automatically on a cache miss. Its ahead-of-time bundles still require the original configuration.

### Fixed

- Encode uniform cuTile constants with one element, including Boolean tiles. Preserve negative zero at the start
  of a floating-point sum scan.
- Reject changed toolkit files and expired compilation results before publishing a cubin.
- Reject truncated compiler version output and bound diagnostics after replacing invalid UTF-8.
- Reject unsupported one-bit integer buffers and malformed CUDA argument metadata when restoring XLA calls.
- Retain the CUDA launcher through XLA execution and require exact agreement on ordered assertion effects.
- Reject unresolved transformation obligations when constructing a CUDA kernel custom call.
- Recognize legacy PTX targets in the 11.x family and exclude the optional PTX terminator from the cache budget.
