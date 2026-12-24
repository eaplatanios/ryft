# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Initial release.
- Added [`Nvfp4ExpertProjector`](src/experts.rs) for grouped expert training with four-over-six `NVFP4` activations and
  weights, `bf16` gradient products, and selectable `bf16` final layers. Use `with_grouped_kernel` to specialize
  supported shapes and keep the portable projection for the others.
