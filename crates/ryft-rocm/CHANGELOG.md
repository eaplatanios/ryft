# Changelog

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Initial release.
- Report failures during or after a native launch as `Error::Submission` so callers can account for pending work.

### Changed

- Use `from_c_api` and `to_c_api` for borrowed device pointers and streams.
- Return `Error::Unavailable` when a new module would exceed the remaining cache capacity. Call `clear_cache`
  between workloads to free space without closing the launcher.
- Require the typed GPU custom call extension for ROCm XLA handler registration.

### Fixed

- Reject unresolved transformation obligations when constructing a ROCm kernel custom call.
- Restore the caller's HIP device and synchronize the owning device before unloading submitted modules.
- Check kernel and descriptor load mappings and accept the unconstrained workgroup default.
- Retain the launcher through XLA execution and validate runtime requirements and equivalent dense layouts.
- Keep the original HSACO allocation live until its module is released, including during failed cleanup.
- Check agreement between ELF metadata views, explicit architecture features and per-axis grid limits.
- Honor both spellings of the AMDGPU workgroup limits and reject conflicting values.
- Reject initializer and finalizer kernels and managed globals before loading a HIP module.
- Reject conflicting GPU handlers and separate the launcher's native type from earlier runtime registrations.
