# Changelog

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Initial release.
- Added `with_tmem_accumulator` and `TmemAccumulator` to accumulate multiple products before loading and releasing
  one tensor memory allocation. Each additional product waits for the previous one.
- Added asynchronous copies from statically selected batched windows to private scratch across programs with
  disjoint writes.
- Added F32 `argmax` with I32 results, selecting the first NaN or first maximum.
- Added clipped tile stores through dynamic views and scalar lowering of BF16 matrix products with explicit F32
  accumulation for paged attention.
- Preserved the failing instruction and its source scopes in compiler diagnostics when available.

### Changed

- Reduced shared memory and copies in bounded loops by reserving snapshots only for arrays forwarded to a different
  carry position.
