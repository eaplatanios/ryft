# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Added tensor memory operations in bounded loop bodies. A loop can keep an accumulator across iterations or allocate
  and release it in each iteration.
- Added `TmemOperation::Store` to write a whole array into tensor memory and `TmemOperation::AllocateInput` and the
  `left_in_tmem` field of `TmemOperation::Mma` to reuse an `F32`, `F16`, `BF16`, `I8`, `F8E4M3FN` or `F8E5M2` left input
  there across products. The allocation also holds packed `E2M1` pairs for block-scaled products. `TmemOperation::Load`
  can return these inputs and block scales as arrays.
- Added `TmemOperation::LoadReduce` to load an `F32` or `I32` accumulator or an `F32` left input together with the
  minimum or maximum of each row.
- Added support for dynamic shared memory above 48 KiB per block. XLA checks the target limit against each selected
  device.
- Added prefetching of complete tiles from read-only inputs across loop iterations. The compiler report identifies
  loads that must stay in their original iteration.
- Added per-loop pipeline stages and reports of each loop's shared and tensor memory use. Requesting more than
  one stage on a loop diagnoses tile loads that cannot run ahead. Sequential loops can reuse storage across
  different tile shapes and depths. Nested loops keep their live slots and barriers separate.
- Added overlapping copies and products for counted loops that accumulate explicit tensor memory products of tiles,
  with one or two blocks per cluster. Request at least two stages with `KernelSchedule::with_pipeline_stages` and enable
  `Options::with_tma`. The compiler report gives the stages of each loop or the reason why its steps do not overlap.
  The product before the loop overlaps too if it reads the preceding tiles.
- Added direct masked stores of tensor memory loads whose mask selects whole rows. They need no shared memory for the
  tile.
- Added asynchronous stores of explicit tensor memory products. With `Options::with_tma` and 128 threads per block, the
  compiler writes complete `F16` and `BF16` output tiles in slabs of 64 columns through up to two shared slots of 16 KiB
  if they fit. The compiler report lists each such store.
- Added sharing of explicit accumulators and left-hand side inputs in tensor memory between the programs of a block.
  On a dynamic grid or with persistent workers, the block allocates them once instead of once for each program.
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
- Added bulk `F32` tile reductions with `reduce_sum` and a relaxed element-wise fallback for partial tiles. The compiler
  report identifies each atomic update or reduction that uses a bulk transfer outside the paired product schedules.
  Two-block schedules share projections between two tensor memory accumulators and a reduction, including collective
  products with up to 512 channels. The collective schedule accepts `BF16` products, `BF16` or `F8E4M3FN` projections
  with `F8E4M3FN` updates, and `MXFP8` or `NVFP4` projections with `MXFP8` updates.
- Added ordinary `F8E4M3FN` updates after a block-scaled projection. Collective projections and sums also support an
  `F8E4M3FN` left-hand side input with an `F8E5M2` right-hand side input.
- Added `Target::with_ptx_version` to enable native `F32` atomic addition with subnormal support on compatible targets.
- Added `Mma::Warp` to multiply `BF16` matrices with `F32` accumulation in 16 × 8 warp fragments.
- Added `Options::with_loop_schedule` to require a product pipeline or keep ordinary lowering. The compiler report
  identifies the selected schedule, the order of its products and the storage used by each copy ring.
- Added `Schedule` for assigning products, copies and warp roles to verified work. `Schedule::ordinary` keeps the
  lowering of each product and combines copy rings, prefetches, product groups, warp roles, WGMMA commits, a dynamic
  grid, a dependent launch, barrier tests and register limits through its `with_*` methods. `Schedule::pipeline`,
  `Schedule::independent` and `Schedule::collective` select the product schedules. Authors can pin storage, change the
  issue order and select when to publish a result. The collective schedule checks arrivals, waits and storage lifetimes
  across both blocks.
- Added `ExplicitKernel::trace` for assigning reference reads, writes and arithmetic to warps, including branches,
  bounded loops, and tile pipelines. It returns a `Schedule` that accepts further choices. `MatrixRef` selects panels,
  layout transforms and tensor memory inputs. `WarpRoles::assign_strip` keeps intermediate values in registers.
- Added the unsafe `NativeBlock` for calling pure LLVM intrinsics on `F32` elements. A kernel that uses it requires
  `Schedule::with_unverified_native_code` and compiles only for the device.
- Added `ExplicitKernel::exchange` to exchange values with other devices in the middle of a kernel.
  `MosaicGpuCustomCallAdapter::bind_peers` now accepts explicit kernels, up to eight devices when a kernel accesses only
  its own arrays, and several blocks per device when the protocol starts with the kernel.
- Added runtime tile selection along leading axes of read-only inputs for asynchronous copies.
  `ExplicitKernel::warp_specialized_pipeline` can delay scratch reuse independently for each input.
- Added tile prefetches into L2, dependent grid signals and Blackwell cluster launch control for distributing work.
- Added `AtomicOperation` for integer extrema and bitwise updates, and packed `F16` and `BF16` additions and extrema on
  global parameters.
- Added `format_tmem_sparse_metadata`, `TmemOperation::CopySparseMetadata` and `TmemOperation::MmaSparse` for 2:4 sparse
  products on Blackwell with one or two blocks. `TmemOperation::MmaSparseBlockScaled` accepts FP8 inputs with one scale
  per 64 logical contraction positions, and packed `E2M1` inputs with signed `F8E4M3FN` scales per 32 logical elements
  or `F8E8M0FNU` scales per 32 or 64. With `left_in_tmem`, `TmemOperation::MmaSparse` reads the retained values from
  tensor memory.
- `TmemOperation::MmaBlockScaled` now accepts any pair of `F8E4M3FN` and `F8E5M2` matrices and `TmemOperation::MmaNvfp4`
  accepts `F8E8M0FNU` scales per 16 or 32 elements. With `left_in_tmem`, both read the left input from tensor memory.
  Products of different widths can share one allocation of right scales with 128 or 256 rows. Host interpretation of
  these products follows the rounding measured on compute capability 10.0.
- Explicit Hopper warpgroup products now accept mixed `F8E4M3FN` and `F8E5M2` inputs.
  `GpuOperation::Wgmma { accumulate: true }` starts from a supplied accumulator and `Schedule::with_wgmma` controls
  issue, commit and wait positions within each product.
- Explicit Hopper and Blackwell products now accept two signed `I8` matrices with an `I32` sum, and `F16`, `F8E4M3FN`
  or `F8E5M2` matrices with an `F16` sum. The accumulator selects the type through the new `data_type` field of
  `TmemOperation::Allocate`. `TmemOperation::Mma` also multiplies any pair of `F8E4M3FN` and `F8E5M2` matrices without
  block scales, and two `F32` matrices as `TF32`. Host interpretation of the `TF32` products matches the results
  measured on compute capability 10.0 bit for bit.
- Added tensor memory products with 64 rows per block, for a total of 64 rows in one block or 128 rows in two.
  Two blocks also support block scales in this form.
- Explicit tensor memory products now accept output widths that are not powers of two, down to 8 columns. One block can
  also compute 512 columns in a dense product.
- Added signed `I8` storage, bit-preserving array operations and conversion to `F32` for mixed matrix products.
- Added array lowerings for `clamp`, `sign`, `abs`, `pow`, `exp_m1`, square roots, logarithms, rounding, trigonometric,
  hyperbolic, logistic and error functions, shifts, leading zero counts, slices and concatenations. Division and
  remainder accept signed, unsigned and floating-point elements with any divisor.
- Added `GpuOperation::WarpMma` for warp products with an initial `F32` accumulator and host interpretation of GPU
  operations, including tensor memory products.
- Added `Compiler::interpret` to check admission before host replay. It rejects unchecked native code, unsafe register
  redistribution and collective orders that skip verification.
- Added `MosaicGpuCustomCallAdapter::bind_peers` for kernels on a pair of devices that read and write each other's
  buffers directly. Each device runs one block, with the signals, waits and transfers of the protocol before and after
  the whole kernel body.

### Changed

- `TmemOperation::Mma`, `TmemOperation::MmaBlockScaled` and `TmemOperation::MmaNvfp4` now require a `left_in_tmem`
  field. Set it to `false` to keep passing the left input as an immutable array.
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
- Array operations, complete writes, tile stores and loads of other accumulators can now synchronize the block between
  the commit and the wait of a tensor memory operation. A kernel can store one result while the next product runs.
- A `BF16` product pipeline can now divide a wide sum across blocks and keep part of an invariant input in shared
  memory. Two projections feeding the same update can each produce 16 columns.
- The block-scaled product pipeline can now rescale an exclusive sum by row before adding an `MXFP8` product. Loops with
  a separate sum can retain more invariant scales in spare tensor memory columns.
- A warp encoding a 64-element `NVFP4` row with its own outer scale now computes each input once and packs two
  consecutive values per lane. For wider `BF16` rows with a multiple of 64 elements and their own outer scale, each
  lane packs a pair after the row maximum is known.
- Loops whose predicate compares the induction variable with an unchanged runtime limit now use `scf.for`. The threads
  hold the limit and the other unchanged scalars in registers instead of shared memory.
- A tile load of a single element from a read-only parameter now stays in a register of each thread if the load has no
  dynamic index and the kernel only reshapes it to a scalar. Neither the load nor arithmetic on such scalars needs a
  barrier.
- The two blocks of a cluster no longer wait for each other after a tensor memory product completes. They also skip the
  closing pair of barriers of a program that already ends with such a pair.

### Fixed

- Local tensor memory accelerator (TMA) copies on Hopper and GB10 no longer request a block group that requires tensor
  memory matrix instructions. LLVM can now select the ordinary copy instruction on both targets.

## [0.0.1] - 2026-12-21

### Added

- Initial release.
