# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/) and this project adheres to
[Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Added the `CheckpointDirectory` trait with the methods of `CheckpointPath` that are specific to checkpoints (e.g.,
  `is_checkpoint_finalized` and `remove_checkpoint`).
- Added the `hugging-face` feature, which enables the `ryft-core` feature with the same name. Use it to load Safetensors
  files directly from a model repository on the Hugging Face Hub.

### Changed

- Moved the file systems and `MemoryLimits` to `ryft-core`. Import them from `ryft_core` or `ryft`. The `object-store`
  feature now enables the `ryft-core` feature with the same name.
- Renamed `CheckpointPath` to `FileSystemPath` and `CheckpointOperationContext` to `TransferContext`. The
  `from_checkpoint_path` constructors of the Safetensors checkpoints are now called `from_file_system_path`.
- Methods of `FileSystem` and `FileSystemPath` now return `FileSystemError`. `CheckpointError::FileSystem` replaces the
  `Io`, `Allocation`, `Conflict` and `Unsupported` variants. The `?` operator converts between the two error types.

## [0.0.1] - 2026-12-21

### Added

- Initial release.
