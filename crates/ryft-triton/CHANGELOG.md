# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Triton now supports `#[pipeline(stages = N)]` on bounded loops with a known trip count or an invariant runtime
  limit. The compiler report identifies forwarded and ignored hints. Tuning distinguishes the stage count of each
  loop that receives a hint.

### Changed

- Triton now lowers bounded loops with a proven trip count to `scf.for` even without a pipeline hint. Only explicit
  hints set `tt.num_stages` on the loop.

## [0.0.1] - 2026-12-21

### Added

- Initial release.
