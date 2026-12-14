# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Added `KernelTuner::prepare_contract` to qualify alternatives and publish warmed programs under the same
  `KernelContract` used for catalog selection.
- Added `Session::kernel_environment` to build a device environment from a mesh and the session's runtime capabilities.
  Its `KernelExecutionKey` preserves the existing encoding used for tuning.
- Added `KernelCompilationReport::compiler_report` and `KernelCandidateReport::compiler_reports` to inspect compiler
  decisions for standalone kernels and region candidates.
- Added `KernelCompilerBinding::code_generation_key` to identify equivalent tuning candidates for one kernel.

### Changed

- Renamed `KernelExecutionFacts::configuration_key` to `execution_key`. It now returns a `KernelExecutionKey`.
  Use `InvocationMetadata::kernel_execution_key` to borrow the recorded key and `as_bytes` to access its encoding.
- Persistent executables now use schema version 2 and record `kernel_execution_key`. The new field name also changes
  persistent compilation keys, so the session rebuilds cached executables on first use.
- Compiled kernels now require `compiler_report` and selection records require `compiler_reports`. Contract tuning
  identifies compiler configurations per candidate and measures the alternatives again on first use.
- `PreparedKernel::upload` and `PreparedKernel::submit_host` now queue independent input transfers together.
  Both still wait for every upload before the kernel can run.

## [0.0.1] - 2026-12-14

### Added

- Initial release.
