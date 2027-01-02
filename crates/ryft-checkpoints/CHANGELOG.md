# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/) and this project adheres to
[Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

## [0.0.4] - 2027-01-02

### Added

- Added `Checkpointer::save_checkpointables_async_with`, which prepares named values for a background save only after
  the checkpointer accepts the step. It is the counterpart of `Checkpointer::save_async_with` for several values.
- Added `ShardWriter::additional_writers`, which lets a format write several chunks at once during a distributed save.

### Changed

- Distributed saves in the `ZarrFormat` to an object store now upload up to `ZarrFormat::write_concurrency` shards at
  once in each process, unless the context has memory limits. `ZarrCheckpoint` also fetches up to 16 chunks of an array
  at once from such a store.

## [0.0.3] - 2027-01-01

### Changed

- Updated the Hugging Face checkpoint tests to include file identifiers in repository listings.

## [0.0.2] - 2026-12-30

### Added

- Added the `CheckpointDirectory` trait with the methods of `CheckpointPath` that are specific to checkpoints (e.g.,
  `is_checkpoint_finalized` and `remove_checkpoint`).
- Added the `hugging-face` feature, which enables the `ryft-core` feature with the same name. Use it to load Safetensors
  files directly from a model repository on the Hugging Face Hub, or to save checkpoints and export models there.
- Added `Context::export` and `Context::export_checkpoint`, which write the parameters of a model as Safetensors files
  that other libraries can load. `ExportOptions` selects and renames the parameters and adds files such as
  `config.json`.

### Changed

- Moved `Nvfp4ScaleSelection` to `ryft-core`. Import it from `ryft_core` or `ryft` when calling `encode_nvfp4`.
- Moved the file systems and `MemoryLimits` to `ryft-core`. Import them from `ryft_core` or `ryft`. The `object-store`
  feature now enables the `ryft-core` feature with the same name.
- Renamed `CheckpointPath` to `FileSystemPath` and `CheckpointOperationContext` to `TransferContext`. The
  `from_checkpoint_path` constructors of the Safetensors checkpoints are now called `from_file_system_path`.
- Methods of `FileSystem` and `FileSystemPath` now return `FileSystemError`. `CheckpointError::FileSystem` replaces the
  `Io`, `Allocation`, `Conflict` and `Unsupported` variants. The `?` operator converts between the two error types.
- Renamed `PublicationMode::AtomicRename` to `PublicationMode::Atomic`, which now works on every file system that
  supports publications. Unfinished saves on local disks now have the suffix `.ryft-publication`. Remove directories
  with the former suffix `.ryft-checkpoint-tmp` yourself if an earlier version left any behind.
- `IndexedSafetensorsFormat` now follows the layout of models on the Hugging Face Hub. If all arrays fit into one file,
  it writes `model.safetensors` without an index. The header of each file contains the metadata `format: pt`. Existing
  checkpoints stay readable, but version 0.0.1 cannot open new ones with a single file because it expects the index.
- A single process that saves sharded arrays to an object store no longer writes temporary files there, unless the
  context has memory limits.

## [0.0.1] - 2026-12-21

### Added

- Initial release.
