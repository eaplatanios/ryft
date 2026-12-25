# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Initial release.
- Added [`Gemma4Configuration::nvfp4_training`](src/gemma/decoder.rs) for training the dense feed-forward projections
  of selected layers with NVIDIA's `NVFP4` recipe. Use `Gemma4Training::with_quantizer` to specialize operand
  preparation for the target device.
- Added [`Nvfp4ExpertProjector`](src/experts.rs) for grouped expert training with four-over-six `NVFP4` activations and
  weights, `bf16` gradient products, and selectable `bf16` final layers. Use `with_grouped_kernel` to specialize
  supported shapes and keep the portable projection for the others.
- Added [`MosaicNvfp4ExpertKernel`](src/mosaic.rs) behind the optional `mosaic` feature for grouped `NVFP4`
  projections and their gradients on Mosaic GPU.
