# Changelog

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Initial release.
- Added `tmem_matmul_sum` for a fixed sequence of products in one F32 accumulator. Eligible F16 or BF16 loads
  can overlap the previous product on one block. All warps share the copies by default. A kernel schedule can
  dedicate one to three warps to the copies.
- Enabled native asynchronous copies from complete cyclic windows. The compiler checks source bounds and
  the alignment of F16 or BF16 pairs across all workers, rounds and offsets.
- Added `with_tmem_accumulator` and `TmemAccumulator` to accumulate multiple products before loading and releasing
  one tensor memory allocation. Each additional product waits for the previous one.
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

- Forwarded single-use tensor memory operands and final results directly between complete, aligned global
  windows and the native matrix operations, including across two-dimensional grids.
  Grouped tensor memory loads to reduce the number of waits. Consecutive, equally shaped products with eligible
  F16 or BF16 reads reuse shared storage after the matching wait.
- Reuse the existing compiler report when computing a GPU code generation key. Tuning no longer repeats the
  analysis of active instructions, memory limits and ignored hints for that key.
- Reduced shared memory and copies in bounded loops by reserving snapshots only for arrays forwarded to a different
  carry position.
- Included the ordinary copy depth in compiler configuration keys. The synchronization checker now tracks
  the number of outstanding groups in `WaitGroup` and checks their reservations across `PipelineBarrier` events.

### Fixed

- Preserved tensor memory matrix instruction settings across Mosaic GPU serialization. The runtime can now
  reconstruct the product on Blackwell without relying on unsupported NVVM attribute deserialization.
