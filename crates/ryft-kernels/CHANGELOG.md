# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Added `KernelCompilerReport` and `KernelSetting` to inspect compiler decisions and require individual settings.
- Added `KernelCompiler::code_generation_key` to identify equivalent choices when tuning the same verified kernel.
  `KernelCompiler::configuration_key` still identifies the full configuration for artifact compatibility checks.
- Added `KernelFamily` to check the placed signature, allowed updates and per-output agreement of a kernel or region
  against a versioned reference computation.
- Added `KernelContextExtension::tile_pipeline` to stage bounded sequences of tile copies, waits and consumers in
  one region with at most two scratch buffers. Use `tile_pipeline_with_stages` to choose the number of buffers or
  `tile_pipeline_loop` to carry state through bounded windows of tiles.
- Added prepared input batches and dispatch slots, separate packet admission and handoff, and
  `KernelPagePool::submit_with_inputs` for fixed-size argument lists. Discarded readbacks release their destination
  as soon as the transfer drains.
- Added `KernelInputGroup` for packing several prepared requests into one reusable packet with aligned field offsets.
  `KernelPagePool::submit_group` reserves their pages for one invocation and `KernelPageSubmission::await_group` returns
  independent updates after completion.

## [0.0.1] - 2026-12-14

### Added

- Initial release of the portable kernel subsystem (e.g., kernel operations, grids, block mappings, authoring support,
  verification, host interpretation, serialization, transforms, scheduling, and the `KernelCompiler` contract).
