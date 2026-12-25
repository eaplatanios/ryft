# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Added CUDA compute capabilities `9.0`, `10.3`, `11.0` and `12.0`. Compute capability `11.0` requires CUDA 13.
- Added support for replacement tile stores in loops and loads from the same window, including clipped tiles.
- The CUDA 13 compiler now accepts `ptxas` 13.2.51 for PTX 9.0.
- Added support for `atomic_accumulate` and `reduce_sum` on tile views, masked atomic additions and atomic additions
  to `I32` and `U32` parameters.
- Added support for `#[pipeline(stages = N)]` on bounded loops with a known trip count or an invariant runtime limit.
  The compiler report identifies forwarded and ignored hints. Tuning distinguishes the stage count of each loop that
  receives a hint.

### Changed

- CUDA now retries strict `F32` atomic additions per thread. With `ptxas` 13.4.92 and compute capability 9.0 or
  newer, Triton compiles these additions into a cubin with native non-flushing instructions. The driver can load
  the cubin even if its JIT cannot parse PTX 9.4.
- Triton now lowers bounded loops with a proven trip count to `scf.for` even without a pipeline hint. Only explicit
  hints set `tt.num_stages` on the loop.

### Fixed

- Eligible `BF16` and `F16` matrix products request accelerated CUDA targets so LLVM can select warp group and tensor
  memory instructions. This requires a native archive with support for the requested target.
- `atomic_accumulate` now preserves subnormal `F32` operands and results.
- Successive atomic additions now preserve program order even when different threads perform the updates.

## [0.0.1] - 2026-12-21

### Added

- Initial release.
