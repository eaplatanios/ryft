# Changelog

<!-- next-header -->
## [Unreleased] - Release Date

### Added

- Initial release.
- Report failures during or after a native launch as `Error::Submission` so callers can account for pending work.

### Fixed

- Reject unresolved transformation obligations when constructing a ROCm kernel custom call.
- Restore the caller's HIP device and synchronize the owning device before unloading modules.
- Check kernel and descriptor load mappings and accept the unconstrained workgroup default.
- Retain the launcher through XLA execution and validate runtime requirements and equivalent dense layouts.
