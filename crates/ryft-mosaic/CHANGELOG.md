# Changelog

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Initial release.
- Lower window masks through sliced, indexed and batched references without reading their storage.
- Added ordered reductions including mean and log-sum-exp, saturating subtraction, integer conversions and
  equal-width bitcasts.
- Allow two independent TMA transfers to finish in either order. Pack tensor maps into one launch argument.
- Allow one independent array operation between a tensor memory commit and its wait on one or two blocks.
- Enabled portable peer kernels via XLA's `stage_peer_kernel`. XLA exchanges inputs and results around an
  ordinary local Mosaic call on each device.
- Added `tmem_matmul_sum` for a fixed sequence of products in one F32 accumulator. Eligible F16 or BF16 loads
  can overlap the previous product on one block. All warps share the copies by default. A kernel schedule can
  dedicate one to three warps to the copies.
- Enabled native asynchronous copies from complete cyclic windows. The compiler checks source bounds and
  the alignment of F16 or BF16 pairs across all workers, rounds and offsets.
- Added `with_tmem_accumulator` and `TmemAccumulator` to accumulate multiple products before loading and releasing
  one tensor memory allocation. Each additional product waits for the previous one. Use `TmemAccumulator::wait`
  to finish a pending product before staging work that needs a block barrier.
- Added asynchronous copies from statically selected batched windows to private scratch across programs with
  disjoint writes.
- Added F32 `argmax` with I32 results, selecting the first NaN or first maximum.
- Added clipped tile stores through dynamic views and scalar lowering of BF16 matrix products with explicit F32
  accumulation for paged attention.
- Preserved the failing instruction and its source scopes in compiler diagnostics when available.
- Report which pipeline stages, copy groups and memory limits affect each body. Exclude inactive choices
  from the tuning identity while retaining the full configuration for artifact compatibility.
- Added static global source selections and aligned F16 or BF16 pairs with scalar tail handling for asynchronous copies.
- Enabled cooperative work on independent tiles while newer copy groups remain in flight. Set the buffering
  depth to two for a double buffer. By default a new copy waits for the previous group.
- Added asynchronous copies of dynamically indexed F32, F16 and BF16 tiles in bounded loops. Each iteration
  finishes its transfers before reusing the same shared memory for the next window.
- Lower verified unit-step ranges to counted loops and reuse storage for exclusive accumulator updates.
  An ordinary dot can feed an adjacent addition directly while preserving the separate reduction and addition.
- Group independent reads of small dynamically indexed BF16 matrices from global memory.

### Changed

- Keep the Mosaic GPU compiler configuration key at schema 1 until release. The lowering and shared kernel analysis
  digests now ignore comments and whitespace between Rust tokens. Regenerate ahead-of-time bundles and tuning records
  once for the new key.
- Avoided reading discarded swap results and repeated searches through array literals. Limited the effective
  buffering depth to the number of copy groups that can overlap. WGMMA reports at most as many pipeline stages
  as the longest contraction can use.
- Forwarded single-use tensor memory operands and final results directly between complete, aligned global
  windows and the native matrix operations, including across two-dimensional grids. Two-block MXFP8 and
  NVFP4 products can pack both operands directly and store each block's own rows.
  Grouped tensor memory loads to reduce the number of waits. Consecutive, equally shaped products with eligible
  F16 or BF16 reads reuse shared storage after the matching wait.
- Reuse the existing compiler report when computing a GPU code generation key. Tuning no longer repeats the
  analysis of active instructions, memory limits and ignored hints for that key.
- Reduced shared memory and copies in bounded loops by reserving snapshots only for arrays forwarded to a different
  carry position.
- Included the ordinary copy depth in compiler configuration keys. The synchronization checker now tracks
  the number of outstanding groups in `WaitGroup` and checks their reservations across `PipelineBarrier` events.

### Fixed

- Rejected dynamic indexing into empty reference axes, including sliced views and window masks.
- Reported rejected WGMMA and TMA settings at the responsible instruction, including copies that exceed the
  kernel argument budget.
- Checked tensor memory ownership during distributed copies and WGMMA issues. The synchronization simulator
  now requires fresh fences after intervening accumulator accesses or distributed writes to shared memory.
- Preserved WGMMA layouts across serialization and checked the source kernel identity at the XLA boundary.
- Ordered shared predicate reuse and clustered updates. Partitioned left scales by block in cooperative products.
- Checked tensor memory allocation order, unsupported transfer overlap, transformed masks and explicit exponential
  tolerances during admission. Handled empty shapes without multiplying unused strides.
- Preserved tensor memory matrix instruction settings across Mosaic GPU serialization. The runtime can now
  reconstruct the product on Blackwell without relying on unsupported NVVM attribute deserialization.
