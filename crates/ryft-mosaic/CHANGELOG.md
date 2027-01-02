# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- next-header -->
## [Unreleased] - Release Date

## [0.0.4] - 2027-01-02

### Added

- The compiler report now describes the threads of a block under `thread_roles` and the shared memory of each lifetime
  under `shared_scope[scope]`. For a rejected kernel it lists every constraint that rejects the kernel on its own under
  `blocker[constraint]`. If no relaxed request admits the kernel, `blocker[kernel]` has the first error. The report also
  marks every native product instruction that the target lacks, not only the first one.
- Added `F16` inputs to portable `Mma::Warp` products and `GpuOperation::WarpMma`.
- Loops of `Mma::Warp` products with at least two pipeline stages can now keep their products and sums in registers on
  compute capabilities 12.0 and 12.1, while an additional warp copies the tiles of the next iterations. The five kernels
  of prompt tree attention fit into the 99 KiB of these targets with two stages and tiles of 32 by 32, 32 by 16, or 16
  by 32. Loops that do not qualify or do not fit keep the previous schedule. If that does not fit either, the largest
  tile can arrive in two halves along the contraction, and `schedule_fallback` in the report gives the shared memory
  that the other schedules lack.
- `Mma::Wgmma` now accepts portable products with any positive multiple of 64 rows. Each 64 rows take their own sequence
  of WGMMA instructions. This path has only been compiled, not run on a device.
- A kernel with `Mma::Wgmma` whose only loop projects tiles, updates a running sum or does both can now keep the sum in
  registers. A separate warp copies the tiles of later iterations into shared memory, and the products read them there
  without repacking. The compiler selects this schedule with two or more pipeline stages for 64 or 128 rows and reports
  `wgmma` under `product_pipeline`. `product_registers` compares the estimated registers per thread with the limit,
  which wide products of 128 rows can exceed. The estimate is not exact, so measure the registers for 128 rows. The
  schedule has only been compiled, not run on a device.
- Added `Compiler::report_assembly`, which reads the log of the assembler and adds the measured registers and spills of
  a kernel to its report under `assembled_registers`.
- Added `Compiler::native_regions` to propose the matrix families of one or more tile variants of a kernel to
  `KernelTuner::prepare_contract`. The selection report gives the reason for each rejected combination.

### Changed

- The compiler now reduces a larger shared memory declaration to 227 KiB on compute capability 9.0 and to 99 KiB on 12.0
  and 12.1, as it already did for 10.0. XLA already rejects such targets for devices that report these capacities.
- `schedule_fallback` now lists the reason for every product schedule and launch that the compiler skipped. It also
  appears if no candidate fits.
- The errors for WGMMA and native `NVFP4` products now name either the compute capability or the number of threads,
  instead of both. Those for dynamic grids and register limits name either the compute capability or the PTX version.
- A rejected kernel no longer reports its native instructions as applied.
- With `MosaicGpuCustomCallAdapter::bind_multimem_peers` on more than two devices, the devices now read each other's
  inputs of up to 32 MiB from collective memory if they share no other buffer outside of it. XLA first copies inputs of
  the program there, which takes less time than exchanging their addresses in every call. On eight B200s, a call of a
  direct reduce-scatter with inputs of 4.5 MiB takes about 31 µs less (10%).
- The configuration key of the compiler now covers every source file that affects generated code. Existing compiled
  kernels and tuning results are therefore invalidated once.
- Kernels with `Mma::Wgmma` products now defer element-wise operations to their consumers, which usually lowers their
  peak shared memory. If a kernel does not fit that way, the compiler stores the results as before and gives the reason
  under `schedule_fallback`. Outside of the new pipeline, the products still write their results to shared memory.
- Masked kernels with native products on compute capability 10.0 now branch once per iteration and warp on a
  conservative proof that no column of the rows is masked. This requires a mask with known bounds and applies to
  single-block loops that publish the first columns of an update separately and to split products that publish their
  rows in fragments.
- Row warps of those single-block loops now add reassociated row sums after both publications if the rows have no mask
  or the proof succeeds, so the sums no longer delay the products. Otherwise the sums stay ahead of the publications.
- Documented that tensor memory on compute capability 10.3 is checked through native compilation and has not run on a
  device.

### Fixed

- `I32` kernels no longer return wrong values for expressions such as `x.maximum(0 - y).maximum(y)`, also if they
  convert the values to `I64` first. Version 0.0.2 only fixed the negations of `Neg` and `Abs`. With `ptxas` 12.8
  through 13.2, two nested maxima or minima that a kernel writes as comparisons and selections can still lose a negation
  such as `0 - y`. Use `-y` there.

## [0.0.3] - 2027-01-01

### Added

- `MosaicGpuCustomCallAdapter::bind_peers` and `bind_multimem_peers` now accept a mesh whose devices belong to several
  processes if the devices only access the outputs of each other and can map the memory of each other (e.g., over NVLink
  within one machine).

### Changed

- Replaced `Options::with_approximate_exp` and `Options::approximate_exp` with `Options::with_exponential` and
  `Options::exponential`. Use `Exponential::Approximate` for the previous `true` setting and `Exponential::Default`
  for `false`. Compare the selected policy with `Exponential::Default` to check whether approximation is enabled.

### Fixed

- Fixed compilation of the GPU lowering tests when the `xla` feature is disabled.

## [0.0.2] - 2026-12-30

### Added

- Added tensor memory operations in bounded loop bodies. A loop can keep an accumulator across iterations or allocate
  and release it in each iteration.
- Added `TmemOperation::Store` to write a whole array into tensor memory and `TmemOperation::AllocateInput` and the
  `left_in_tmem` field of `TmemOperation::Mma` to reuse an `F32`, `F16`, `BF16`, `I8`, `F8E4M3FN` or `F8E5M2` left input
  there across products. The allocation also holds packed `E2M1` pairs for block-scaled products. `TmemOperation::Load`
  can return these inputs and block scales as arrays.
- Added `TmemOperation::LoadReduce` to load an `F32`, `I32` or `U32` accumulator or an `F32` left input together with
  the minimum or maximum of each row. `TmemOperation::Allocate` accepts `U32` for a stored tile whose elements compare
  as unsigned integers.
- Added support for dynamic shared memory above 48 KiB per block. XLA checks the target limit against each selected
  device.
- Added prefetching of complete tiles from read-only inputs across loop iterations. The compiler report identifies loads
  that must stay in their original iteration. An unsigned minimum can bound a runtime limit or offset.
- Added per-loop pipeline stages and reports of each loop's shared and tensor memory use. Requesting more than
  one stage on a loop diagnoses tile loads that cannot run ahead. Sequential loops can reuse storage across
  different tile shapes and depths. Nested loops keep their live slots and barriers separate.
- Added overlapping copies and products for counted loops that accumulate explicit tensor memory products of tiles,
  with one or two blocks per cluster. With `Options::with_tma(true)`, `LoopSchedule::Auto` tries up to three stages for
  eligible loops, or six for longer contractions. A stage hint overrides this choice. The compiler report gives the
  depth of each loop or the reason its steps do not overlap. The product before the loop overlaps too if it reads the
  preceding tiles.
- Added direct masked stores of tensor memory loads whose mask selects whole rows. They need no shared memory for the
  tile.
- Added asynchronous stores of explicit tensor memory products. With `Options::with_tma` and 128 threads per block, the
  compiler writes complete `F16` and `BF16` output tiles in slabs of 64 columns through up to two shared slots of 16 KiB
  if they fit. The compiler report lists each such store.
- Added sharing of explicit accumulators and left-hand side inputs in tensor memory between the programs of a block.
  On a dynamic grid or with persistent workers, the block allocates them once instead of once for each program.
- Added joint issue of two consecutive explicit tensor memory products that accumulate into the same tile. Both share
  one commit and one wait. The compiler report marks the first product of each pair.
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
  Two-block schedules share projections between two tensor memory accumulators and a reduction, including split products
  with up to 512 channels. The split-product schedule accepts `BF16` products, `BF16` or `F8E4M3FN` projections with
  `F8E4M3FN` updates, and `MXFP8` or `NVFP4` projections with `MXFP8` updates.
- Added ordinary `F8E4M3FN` updates after a block-scaled projection. Split-product projections and sums also support an
  `F8E4M3FN` left-hand side input with an `F8E5M2` right-hand side input.
- Added `Target::with_ptx_version` to enable native `F32` atomic addition with subnormal support on compatible targets.
  Admission rejects WGMMA if the declared version is older than 8.0.
- Added `Mma::Warp` to multiply `BF16` matrices with `F32` accumulation in 16 × 8 warp fragments. Portable products can
  have fewer than 16 rows. Automatic launches distribute output fragments across up to 16 warps.
- Added `Options::with_loop_schedule` to require a product pipeline or keep ordinary lowering. The compiler report
  identifies the selected schedule, the order of its products and the storage used by each copy ring.
- Added `Schedule` for assigning products, copies and warp roles to verified work. `Schedule::ordinary` keeps the
  lowering of each product and combines copy rings, prefetches, product groups, warp roles, WGMMA commits, a dynamic
  grid, a dependent launch, barrier tests and register limits through its `with_*` methods. `Schedule::single_block`,
  `Schedule::whole_products` and `Schedule::split_products` select the product schedules. Authors can pin storage,
  change the issue order and select when to publish a result. The split schedule checks arrivals, waits and storage
  lifetimes across both blocks.
- Added `ExplicitKernel::trace` for assigning reference reads, writes and arithmetic to warps, including branches,
  bounded loops, and tile pipelines. It returns a `Schedule` that accepts further choices. `MatrixRef` selects panels,
  layout transforms and tensor memory inputs. `WarpRoles::assign_strip` keeps intermediate values in registers.
- Added the unsafe `NativeBlock` for calling pure LLVM intrinsics on `F32` elements. A kernel that uses it requires
  `Schedule::with_unverified_native_code` and compiles only for the device.
- Added `MosaicGpuCustomCallAdapter::bind_peers` for direct peer reads and writes around rings of two to eight devices.
  A single block can signal, wait and transfer data before and after the body and at each `ExplicitKernel::exchange`.
  Publishing and receiving the same peer output at a single exchange lets its owner read it without a local copy. A grid
  of independent blocks can run the body first and coordinate across devices when the last block finishes.
- Added `MosaicGpuCustomCallAdapter::bind_multimem_peers` for native multicast stores and integer reductions across the
  mesh. A multicast of any element type qualifies if its windows are disjoint and consist of aligned groups of 16 bytes.
- Peer kernels with one block can share long transfers before the first run among up to one block per processor. These
  blocks use ordinary stores instead of `multimem` instructions. The compilation report shows their number as
  `peer_transfer_blocks`, and `KernelSchedule::with_persistent_workers` limits it.
- A peer kernel skips its final rendezvous if the steps of its protocol already keep every device from returning too
  early.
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
- `Options::with_tma` now also applies to Hopper warpgroup products of `F16` or `BF16` matrices. TMA copies inputs from
  read-only parameters directly into the shared layout of the instruction, which replaces the packing code and one
  shared copy of each input. The compiler report lists the read or load of such an input as `cp.async.bulk.tensor`.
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
  redistribution and split-product orders that skip verification.
- Added `trace_event` to record event IDs and device timestamps in bounded per-program windows. The count reports
  overflow without overwriting earlier records.
- Added a PyTorch example that imports contiguous CUDA tensors, checks alignment and aliasing, and runs a compiled
  kernel in place or with a separate output.
- Added floating-point conversions to signed and unsigned 8-, 32- and 64-bit integers. Values truncate toward zero,
  overflow saturates and NaNs convert to zero. On targets with tensor memory, `F32` values can also convert to
  `F8E4M3FN` if constant bounds clamp them to [-448, 448].
- Added conversions of Booleans to `F32` and `F64` and zeros of half-precision and packed types. Derivatives of maximum
  reductions and `BF16` products need them.
- Added floating-point powers with mixed precision or integer exponents. Integer exponents round to the base type.
- Overlapped output transfers with the next tensor memory product on persistent and dynamic grids. Eligible kernels can
  use a second warpgroup to store the preceding result while the first computes the next.
- Added product streams, which overlap the copies and products of one program with the stores of the preceding one in a
  block or a cluster of two blocks. `Auto` can select them on compute capability 10.0 for at least 256 programs. Pin 192
  threads per block to select one for fewer programs. For kernels that do not qualify, the compiler gives the reason. It
  rejects them with two blocks per cluster and otherwise runs their programs one after the other. The compiler report
  describes the stream under `product_stream`.
- Added support for clusters of four, six or eight blocks. Each pair runs a separate program, including when persistent
  workers revisit the grid or cluster launch control assigns more work.
- Added `Launch::with_blocks_per_program` to run one program in each block of a two-block cluster. The blocks share the
  copies of tiles that both programs load in a pipelined loop. The report and the keys for generated code contain the
  new setting `blocks_per_program` for every launch.
- Added tensor memory lowering for compute capabilities 10.3 and 10.7. On 10.7, packed products accept `F8E5M3FNU`
  scales and use individual 2:4 selectors for sparse inputs. The compiler can use one scale row per lane, allocate 544
  or 576 columns exclusively and release the left input early in two-stage loops.
- Added `Accumulation::Runtime` to let a tensor memory product start a sum on the first iteration of a counted loop and
  add to it on later iterations.
- Added `TmemOperation::with_slice` to select columns at a fixed offset or with a bounded runtime index. It returns a
  `TmemAccess`, and `TmemAccess::issue` issues a product with these slices. Products can share scale storage and select
  half a tile of sparse metadata. Left inputs now accept rows of 16 or 48 bytes.

### Changed

- `TmemOperation::Mma`, `TmemOperation::MmaBlockScaled` and `TmemOperation::MmaNvfp4` now require a `left_in_tmem`
  field. Set it to `false` to keep passing the left input as an immutable array. All five tensor memory products
  now take an `Accumulation` in the `accumulate` field. Use `Accumulation::Constant(value)` for a fixed choice.
- `GpuOperation::Tmem` now holds a `TmemAccess`, which is a `TmemOperation` with optional slices. Pass
  `operation.into()` to access whole allocations.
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
- `TmemOperation::Store` now limits the elements that a thread loads ahead of its stores. Storing 512 columns of 32-bit
  elements no longer spills registers in a block with 128 threads.
- Tensor memory products now load faster and wait less. Threads group the loads of `F16` and `BF16` inputs, `F32`
  outputs with a multiple of 32 columns leave tensor memory in pairs of columns, and a single block skips barriers that
  it does not need.
- Several blocks that use tensor memory can now run on one processor at the same time, which shortens launches with more
  blocks than processors. Each block lets the next one allocate right after its own last allocation. A block that
  allocates in a loop still holds the others back until its end.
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
  barrier. The same applies to a read of a scalar parameter that only feeds array operations, such as the index of a
  tensor memory slice.
- A masked load with a literal mask and fill, such as `load_or(0.0)`, now needs no more shared memory and barriers than
  a tile load. Derivatives of tiled kernels load their windows this way.
- The two blocks of a cluster no longer wait for each other after a tensor memory product completes. They also skip the
  closing pair of barriers of a program that already ends with such a pair.
- The barriers between the two blocks of a cluster no longer order global memory if the programs of a kernel cannot
  exchange data through it. This shortens copies and tensor memory products in clusters of two or more blocks. It needs
  PTX 8.6, which `Target::with_ptx_version` has to declare on compute capability 9.0. The blocks also no longer meet
  after they release tensor memory.
- Every thread of a block now waits itself for the bulk copies of a pipelined loop, which saves a barrier in each
  iteration. The loop also computes its slots with 32-bit integers if its range permits it.
- Loads, stores and elementwise expressions of tiles now process up to 16 elements per thread and iteration. Neighboring
  elements of one thread fill eight bytes, so that the device compiler can combine their accesses.
- Loops over tiles now evaluate the pointwise operations that lead to the new value of a loop variable in registers.
  They no longer store intermediate arrays such as the product in `total += left * right`.
- Loops now issue bulk copies from a thread that its warp elects once at the start of the kernel, and the whole warp
  takes the branch of each issue. This shortens loops with few computations between their copies. The first thread
  still issues the copies if two blocks share tiles or if the last warp of a block is incomplete.
- Explicit TMA copies now share one join of the block or cluster at the start of the program. Another join is only
  needed before a copy that reuses a destination. Every thread waits for a copy itself, so a wait needs no join. Native
  transfers of images and gathered rows follow the same protocol.
- A pair of blocks no longer meets after a loop over tiles that only computes values from its own copies. Adjacent
  stores to different outputs that the kernel does not read share the join of the last one.
- A pair of blocks splitting a pointwise output now defaults to two outstanding copy groups. Its first wait publishes
  both groups. Set `KernelSchedule::with_buffering_depth` to one to serialize the transfers.
- Automatic launches for pointwise kernels now use the output window size, also if the kernel stages an input in shared
  memory first. Matching reads, elementwise expressions and a final update can stay in registers, including comparisons
  against a scalar bound.
- `Target` describes device capabilities and resource limits. Use `Options::with_launch` to require a particular number
  of threads per block and blocks per cluster. `CompiledKernel::launch` reports the selected dimensions.
  `ExplicitKernel::trace` takes a `Launch` and records it in the schedule.
- Use `LoopSchedule::Products` with `ProductSchedule::SingleBlock`, `WholeProducts` or `SplitProducts` to require a
  decomposition without specifying the launch dimensions.
- The compiler now requires extensions to be verified as `GpuOperation`. Portable kernels without extensions still
  compile directly. Use `ExplicitKernel::exchange` to construct an exchange with counts derived from its references.
- `LoopWork` and the two-block product schedules now use `VerifiedKernel::producers` to identify additions to loop
  carries. This changes the compiler cache key while preserving the kernel's semantic key.
- Added support for either contracting axis of each matrix in portable `Mma::Warp` and `Mma::Tmem` products.
  Single-block `F16` and `BF16` tensor memory products can also compute 64 or 256 output rows.
- When a `Mma::Warp` or ordinary `Mma::Tmem` kernel exceeds the shared memory budget, the compiler can read immutable
  matrices on demand and split a loop sum and its tile reductions across blocks. Derived attention gradients can use
  native products for separate groups of output channels while preserving full-width contractions. Tensor memory
  products can share packing buffers and round single-use results on load so that fewer groups repeat those
  contractions.
- `LoopSchedule::Auto` can assign more channel groups to a tensor memory update when the extra blocks can use idle
  processors. Use `Target::with_multiprocessor_count` to specify how many streaming multiprocessors are available.
  The compiler reports the chosen group count and width.
- The GPU compiler now reuses shared memory across temporaries with disjoint lifetimes and evaluates more single-use
  expressions directly in their consumers. A product sum split across blocks can also save its unnormalized output
  alongside the normalized result.
- Independent blocks that execute one grid step can exit after waiting for their TMA copies. Repeated steps and clusters
  still invalidate their transaction barriers.
- Peer transfers use kernel arguments for buffers accessed only on the local device. With `bind_multimem_peers`, the
  private counters share the collective memory space of the symmetric outputs. The runtime can reuse the address table
  when the remaining buffers are local.

### Fixed

- Local tensor memory accelerator (TMA) copies on Hopper and GB10 no longer request a block group that requires tensor
  memory matrix instructions. LLVM can now select the ordinary copy instruction on both targets.
- The two blocks of a cluster now meet before they allocate tensor memory together, since the instruction requires both
  blocks to run. Waits for completions that the other block signals now have cluster scope.
- Two blocks that run one program each and share tiles now meet before they end, so that neither of them exits while its
  copies to the other one are still running.
- A `trace_event` between the read of a matrix and its tensor memory product now separates the two. The compiler used to
  read the matrix at the product, so the time of the read counted toward the wrong interval. Such a product now needs
  more shared memory, because it keeps a copy of the matrix besides the packed one.
- `Options::with_tma(true)` no longer makes a kernel with a `trace_event` fail to compile by overlapping its product
  loop.
- `I32` kernels no longer return wrong values for expressions such as `x.abs().maximum(y)`. The device compiler can
  drop the negation of a value that takes part in a maximum or minimum of three values, so `Neg` and `Abs` now use
  instructions that it keeps. A negation written as `0 - x` or `x * -1` can still be affected.

## [0.0.1] - 2026-12-21

### Added

- Initial release.
