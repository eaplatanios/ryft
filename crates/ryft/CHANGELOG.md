# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

### Changed

- Updated the `kernel_rules` example to differentiate an ordinary kernel with `composite` and check
  the primal and tangent on the host.
- Added `ryft-xla`.
- Updated the `ryft-core`, `ryft-mlir`, `ryft-pjrt`, and `ryft-xla-sys` dependencies.
- Added propagation for the `mps` feature of `ryft-xla-sys`.
- Added `ryft::xla`, which re-exports the new `ryft-xla` crate.

## [0.0.2] - 2026-03-02

### Changed

- Significantly enhanced the `Parameterized` trait.
- Updated the `ryft-pjrt` and `ryft-xla-sys` dependencies.

## [0.0.1] - 2026-02-22

### Added

- Initial release.

<!-- next-url -->
[0.0.1]: https://github.com/eaplatanios/ryft/compare/v0.0.1...HEAD
