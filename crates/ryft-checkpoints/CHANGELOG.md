# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Initial release.
- Added `LeafHandler::restore`. With `XlaLeafHandler`, safetensors and Zarr restores read only local shards and limit
  host staging with `with_chunk_byte_size`.
- Added distributed saves of sharded XLA arrays to safetensors and Zarr. Processes stage each tile once and stream
  the final files in bounded chunks. Object stores use multipart uploads for large files.
