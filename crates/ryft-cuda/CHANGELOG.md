# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Initial release.
- `CudaDeviceReader`, a stream-ordered device to host copy for host callbacks such as the XLA `print` and
  assertion handlers.
- XLA integration in `ryft_cuda::xla` behind the `xla` feature includes `CudaKernelCustomCallAdapter`,
  `CuTileCustomCallAdapter` (with `cutile`), and the CUDA kernel `runtime_provider`, which moved from `ryft-xla`.
  It also includes the `ClientExtension`,
  `FfiBufferExtension`, and `FfiExecutionContextExtension` launcher adapters, which moved from `ryft-pjrt`. The
  `cuda-12` and `cuda-13` features include `xla` and select the corresponding PJRT plugin.
