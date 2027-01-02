# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

## [0.0.3] - 2027-01-02

### Changed

- Updated the dependencies on `ryft-checkpoints`, `ryft-core`, `ryft-pjrt` and `ryft-xla`.

## [0.0.2] - 2027-01-01

### Changed

- `HuggingFaceDataset::key` now identifies the contents of the files in the split instead of the commit, so commits that
  only change other files keep the key. Statistics can therefore be in a hidden directory in the same branch as the
  examples. Statistics and indices with the previous keys are computed again, and loaders with these keys cannot resume
  from earlier states.

## [0.0.1] - 2026-12-30

### Added

- Initial release.
