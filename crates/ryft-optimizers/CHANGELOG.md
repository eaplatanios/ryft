# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

## [0.0.4] - 2027-01-02

### Added

- Added `ClipByGlobalNorm::with_mesh_axes` to share one clipping factor across selected manual axes in `shard_map`.
  Replicated gradients count once, even when other gradients are sharded. This requires manual variation checking.
  By default, each device still clips its local gradients independently.

## [0.0.3] - 2027-01-01

### Changed

- Updated the dependency on `ryft-core` to 0.0.6.

## [0.0.2] - 2026-12-30

### Added

- Added `MuonPreconditioning::Spectral` for dividing each matrix by its largest singular value before the Newton–Schulz
  iterations.

## [0.0.1] - 2026-12-21

### Added

- Initial release.
