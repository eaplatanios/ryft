# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Added tensor memory operations in bounded loop bodies. A loop can keep an accumulator across iterations or allocate
  and release it in each iteration.
- Added `TmemOperation::Store` to write a whole array into tensor memory and `TmemOperation::AllocateInput` and
  `TmemOperation::MmaFromTmem` to reuse a left input there across products.
- Added support for dynamic shared memory above 48 KiB per block. XLA checks the target limit against each selected
  device.
- Added prefetching of complete tiles from read-only inputs across loop iterations. The compiler report identifies
  loads that must stay in their original iteration.
- Added a 192-thread launch for tensor memory products with separate warps for matrix instructions and copies.
- Added direct matrix reads of tiles packed in 8 × 8 cells, including transposed tiles.
- Added `Mma::Tmem` for portable matrix products with `F32` accumulation. The compiler reports where it places the
  left-hand side input and how it splits the output channels to fit the memory budget.

## [0.0.1] - 2026-12-21

### Added

- Initial release.
