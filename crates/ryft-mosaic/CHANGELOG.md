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
- Added per-loop pipeline stages and reports of each loop's shared and tensor memory use. Requesting more than
  one stage on a loop diagnoses tile loads that cannot run ahead. Sequential loops can reuse storage across
  different tile shapes and depths. Nested loops keep their live slots and barriers separate.
- Added a 192-thread launch for tensor memory products with separate warps for matrix instructions and copies.
- Added direct matrix reads of tiles packed in 8 × 8 cells, including transposed tiles.
- Added `Mma::Tmem` for portable matrix products with `F32` accumulation. The compiler reports where it places the
  left-hand side input and how it splits the output channels to fit the memory budget.
- Added `cp.async.bulk` for large contiguous tiles in pipelined loops. The compiler report identifies these loads.
- Added pipelining for pairs of dependent `Mma::Tmem` products. A 192-thread block can keep a rescaled sum in tensor
  memory while overlapping copies, matrix products and independent row operations.

### Changed

- Portable loops can retain an invariant input and a running sum in tensor memory across products. Independent array
  calculations can overlap a product, and uniform scalars can stay in registers.
- Reduced shared memory use for row reductions and final stores that normalize rows or convert the element type.

## [0.0.1] - 2026-12-21

### Added

- Initial release.
