# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/) and this project adheres to
[Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Initial release.
- Added support for `&dyn Checkpoint` in `Manifest::from_checkpoint`, `Manifest::validate_checkpoint`, and
  `Importer::import`. Pass `checkpoint.as_ref()` for a checkpoint returned by `ArrayFormat::open`.
- Added `LeafHandler::restore`. With `XlaLeafHandler`, safetensors and Zarr restores read only local shards and limit
  host staging with `with_chunk_byte_size`. Zarr uses `Checkpoint::read_ranges_into` to combine strided reads from the
  same chunk within each upload when the stored and requested data types match.
- Added distributed saves of sharded XLA arrays to safetensors and Zarr. Processes write disjoint ranges directly on
  shared file systems and stream aligned Zarr chunks directly to object stores. On object stores, Zarr defaults to one
  chunk per shard for regular grids along any combination of dimensions, allowing smaller shards at the edges.
