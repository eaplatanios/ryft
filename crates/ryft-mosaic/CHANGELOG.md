# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Added tensor memory operations in bounded loop bodies. A loop can keep an accumulator across iterations or allocate
  and release it in each iteration.
- Added `TmemOperation::Store` to write a whole array into tensor memory and `TmemOperation::AllocateInput` and
  `TmemOperation::MmaFromTmem` to reuse a left input there across products.

## [0.0.1] - 2026-12-21

### Added

- Initial release.
