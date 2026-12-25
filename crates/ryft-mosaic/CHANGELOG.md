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
- Added pipelining for one or two independent `Mma::Tmem` products feeding an accumulating product. A 192-thread block
  can keep a rescaled sum in tensor memory while overlapping copies, matrix products and independent row operations.
- Added support for reshaping a pipelined product into a complete contiguous output tile and for writing large
  shared memory tiles to global memory with `cp.async.bulk`.
- Added `tmem_scaled_matmul` for native `MXFP8` and packed `NVFP4` products. The compiler places both scale arrays,
  splits wide outputs with their scales and can prefetch the four inputs across loop iterations.
- Added tile quantization and reconstruction for both formats. Pass `Nvfp4GlobalScaling` and `Nvfp4ScaleSelection`
  to `nvfp4_quantize` to choose how rows share an outer scale and whether to compare two targets per block. Use
  `nvfp4_quantize_with_maximum` to share an outer scale across weight tiles.
- Added `Options::with_approximate_exp` to opt into hardware approximation for default-accuracy `F32` exponentials.
- Added atomic `F32` and `U32` tile additions to global arrays, including runtime destinations in bounded loops.
  A single addition to an entire `U32` parameter can use an asynchronous bulk reduction.
- Added bulk `F32` tile reductions with `reduce_sum` and a relaxed element-wise fallback for partial tiles.
  Two-block schedules share projections between two tensor memory accumulators and a reduction, including collective
  products with up to 512 channels. The collective schedule accepts `BF16` products, `BF16` or `F8E4M3FN` projections
  with `F8E4M3FN` updates, and `MXFP8` or `NVFP4` projections with `MXFP8` updates.
- Added ordinary `F8E4M3FN` updates after a block-scaled projection. Collective projections and sums also support an
  `F8E4M3FN` left-hand side input with an `F8E5M2` right-hand side input.
- Added `Target::with_ptx_version` to enable native `F32` atomic addition with subnormal support on compatible targets.
- Added `Mma::Warp` to multiply `BF16` matrices with `F32` accumulation in 16 × 8 warp fragments.

### Changed

- The compiler now packs contiguous `MXFP8` inputs in 16-byte vectors. A loop can pack an invariant left input once
  even when its block scales change on each iteration.
- A loop can pack invariant `NVFP4` elements with their scale signs once, prefetch changing scales and keep a sum of
  products with separate row and column factors in tensor memory.
- The 192-thread pipeline can now stage rows for a single product, read several index tables and write complete tiles
  in loop order when the writes cannot interfere with other accesses.
- Loops with native block-scaled products can now defer pointwise arithmetic and reuse a product's storage for its last
  pointwise consumer before quantization. A wide sum can accumulate directly in a separate tensor memory allocation
  when the other products and scales leave too little room in the first allocation.
- Synchronization checks now replay every loop tail through four rotations of the input buffers and check space for both
  projections in each intermediate slot.
- Portable loops can retain an invariant input and a running sum in tensor memory across products. Independent array
  calculations can overlap a product, and uniform scalars can stay in registers.
- Reduced shared memory use for row reductions and final stores that scale or normalize rows or convert the element
  type. Multiple warps can now reduce a shared `NVFP4` maximum before encoding a tile.
- A product pipeline can now use TMA to load strided `BF16` and `F16` windows directly for either orientation of a
  right-hand side input.
- A `BF16` product pipeline can now divide a wide sum across blocks and keep part of an invariant input in shared
  memory. Two projections feeding the same update can each produce 16 columns.
- The block-scaled product pipeline can now rescale an exclusive sum by row before adding an `MXFP8` product. Loops with
  a separate sum can retain more invariant scales in spare tensor memory columns.
- A warp encoding a 64-element `NVFP4` row with its own outer scale now computes each input once and packs two
  consecutive values per lane. For wider `BF16` rows with a multiple of 64 elements and their own outer scale, each
  lane packs a pair after the row maximum is known.

## [0.0.1] - 2026-12-21

### Added

- Initial release.
