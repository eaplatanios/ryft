# Changelog

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Concrete pointer-only HSACO artifact and HIP 7.13 launch ownership for the optional direct Triton backend.
- Support HIP 7.17 from TheRock 10.2.0 in the direct launcher alongside HIP 7.13.
- Bounded module retention, context restoration and explicit asynchronous cleanup contracts.
- `RocmDeviceReader`, a stream-ordered device to host copy for host callbacks such as the XLA `print` handler.
- XLA integration in `ryft_rocm::xla` behind the `xla` feature, including `RocmKernelCustomCallAdapter`,
  `ROCM_KERNEL_CUSTOM_CALL_TARGET`, and `runtime_provider`, which moved from `ryft-xla` (whose `rocm` feature was
  removed). Sessions no longer install the ROCm kernel runtime by default. The `rocm-10` feature selects the ROCm PJRT
  plugin through `ryft-xla`.
