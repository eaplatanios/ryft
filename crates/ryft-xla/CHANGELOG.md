# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

## [0.0.5] - 2027-01-02

### Changed

- `PeerKernelBinding::new` now takes the indices of the inputs that XLA must allocate in collective memory, before those
  of the outputs. Pass an empty slice to keep the previous behavior.

## [0.0.4] - 2027-01-01

### Added

- `DiskCache::with_key_file` now sets the key that authenticates cached executables and kernels, in place of
  `~/.ryft/cache.key`. Machines with the same key can reuse each other's entries. Building a session returns `Error::Io`
  if the file cannot be used.

### Fixed

- Creating a value through the `domain()` of an `Array` whose mesh spans several processes (e.g., the step counter that
  an optimizer creates in `initialize`) no longer returns an error if the session of the array has no mesh. The value is
  now placed on the mesh of the array.
- Programs with native kernels can now run on a mesh that spans several processes. They returned an error before.
  This includes a `PeerKernelBinding` whose kernel only accesses the outputs of other devices, if these devices can map
  the memory of each other (e.g., over NVLink within one machine).

## [0.0.3] - 2026-12-30

### Added

- Added the lowering of `TriangularSolveOperation` to `stablehlo.triangular_solve`.
- Added the lowering of `CholeskyOperation` to `stablehlo.cholesky`.
- Added the lowering of `QrOperation` to XLA's Householder custom calls. Each device decomposes only its own matrices
  when the mesh axes of its type split the batch evenly.
- Added the lowering of `HermitianEigendecompositionOperation` to XLA's `Eigh` custom call, with outputs of `NaN` for
  matrices whose decomposition does not converge.
- Added `KernelCompilerBinding::with_kernel` to assign a compiler to one kernel definition. Calls with the same semantic
  key use the same binding. Each selected binding can reuse its own disk cache entries, and bindings with the same
  runtime identifier share one private runtime.
- Added support for kernel extensions in `KernelTuner::prepare_contract`. Stage the calls with `KernelRegion::new`
  and provide a compiler binding for each extension family.
- Added `KernelStagingContext::stage_peer_protocol` to transfer or reduce windows of completed outputs between kernel
  calls on a manual mesh axis. Both this method and `stage_peer_kernel` support kernel extensions. A transfer can also
  read an input of the kernel.
- Forward differentiation of a pure portable kernel can now stage a single call for both primal and tangent outputs.
  Linearization and reverse mode stage the original call and derived kernels that compute the tangents or cotangents.
  Forward differentiation does the same if a single call does not support the body (e.g., a tiled matrix product).
  Aliased calls and native peer calls still need explicit rules.
- Kernel batching supports scalar prefetch values shared by all items or mapped per item. Native compilation requires
  host specialization of those values.
- Added `PeerKernelBinding` for compilers that let kernels access buffers on neighboring devices directly. The binding
  and `stage_peer_kernel` support rings of two to eight devices. Each rank reads peer inputs from its predecessor and
  writes peer outputs to its successor. Native protocols can signal, wait and transfer data before and after the kernel
  body and at its exchange points.
- Added collective memory placement for the unaliased outputs that native Mosaic GPU peer kernels access through
  symmetric addresses. The private counters keep their ordinary storage on each device.
- Added the lowering of `SingularValueDecompositionOperation` to a loop of one-sided Jacobi rotations, with outputs of
  `NaN` for matrices whose decomposition does not converge.
- Added the lowering of `ShiftOperation` to `stablehlo.shift_left`, `stablehlo.shift_right_logical` and
  `stablehlo.shift_right_arithmetic`, and the lowering of `CountLeadingZerosOperation` to
  `stablehlo.count_leading_zeros`. `Array` and `Value` also support `<<` and `>>`.
- Added `DistributedRuntime::reserve_key_prefix` for libraries that coordinate processes through the key-value store.
- Added `InputExtentBucketing::with_static_shapes` to compile each bucket for the static extents at its bounds.
  Buckets support functions that call portable kernels and inputs split unevenly across several devices.
- Added support for `UpdateSliceOperation` with updates that span whole dynamic axes. The result keeps the input's
  runtime extents, including when a slice pullback writes a strided window along another axis.
- Added support for `DynamicSliceOperation` and `DynamicUpdateSliceOperation` with windows spanning whole dynamic
  axes. Partial windows still clamp their runtime starts against the logical input extents.

### Changed

- Persistent compilation keys now include `ryft_xla_sys::XLA_BUILD`, so executables from another native build of the
  same OpenXLA commit are not reused.
- XLA now compiles calls with the same kernel semantic key and loop pipeline hints once per program compilation.
  Hints distinguish compiled artifacts and tuning requests while preserving compiler assignments. Each call keeps
  its own placement and source locations. Staged calls without an exact key bypass both kernel caches. The compiler
  may still require a key.
- Moving a loop to a different source line preserves cached contract measurements. Compiler reports on a cache hit
  use the current source locations.
- `with_default_f32_dot_precision` now also applies to ragged dots with two `F32` inputs. They previously used the
  backend default, which can round inputs before multiplying them. Tuning records made with a non-default precision are
  measured again.
- `PeerKernelBinding::new` accepts the private counter result immediately after the ordinary outputs in
  `collective_outputs`. XLA places both sides of its alias in collective memory.

### Fixed

- Calls of a program with a native peer kernel now copy each input that shares a buffer with an earlier one, such as an
  array that is passed twice. A device could read the wrong input of its peer, or XLA could abort the process.
- `ReducePrecision` preserves NaNs when reducing to zero mantissa bits, matching the reference backend.

## [0.0.2] - 2026-12-21

### Added

- Added borrowed operands and numeric scalars on either side of `+`, `-`, `*`, `/`, and `%` for eager `Array` and
  array-valued `Value` operands. Scalars follow the array's element type and device placement.
- Added `KernelTuner::prepare_contract` to qualify alternatives and publish warmed programs under the same
  `KernelContract` used for catalog selection.
- Added `Session::kernel_environment` to build a device environment from a mesh and the session's runtime capabilities.
  Its `KernelExecutionKey` preserves the existing encoding used for tuning.
- Added `KernelCompilationReport::compiler_report` and `KernelCandidateReport::compiler_reports` to inspect compiler
  decisions for standalone kernels and region candidates.
- Added `KernelCompilerBinding::code_generation_key` to compute a key from the compiler report and the bound custom call
  adapter configuration without reconstructing or verifying the kernel definition.
- Added `with_default_f32_dot_precision` to `SessionCompilationOptions`, `CompilationOptions` and `LoweringOptions`.
  Ordinary dots with two `F32` inputs and default precision can now request full `F32` products for a kernel reference.
  Changing the effective precision separates tuning records. The backend default reuses existing records.
- Added `KernelStagingContext::stage_peer_kernel` to execute peer kernels over a checked manual axis. XLA gathers,
  sums or exchanges the arrays around an ordinary local kernel call and owns all intermediate buffers.
- Added `Array::from_host_reader` to read only the elements needed by local shards and upload them in bounded chunks.
  `Array::from_host_chunk_reader` supplies the ranges of each upload together so readers can combine storage requests.
- Added `Array::with_addressable_buffers` to import fresh buffers with an existing array's type and placement.
- Added `PreparedKernel::bind` and `LoadedKernel::bind` to reuse placed input buffers across `BoundKernel::submit`
  calls. A binding never donates an input. Each call tracks its own completion and producer failures.
- Added `SessionBuilder::kernel_compiler` and `KernelTarget::runtime`. A `KernelCompilerBinding` can supply a
  private `KernelRuntime` for locally compiled calls without granting access to handwritten or restored native code.
- Added authenticated disk caching for XLA executables and managed Triton and cuTile kernels on Unix. The live
  compiler binding supplies the launcher on a cache hit. Adapters can opt in through
  `KernelCustomCallAdapter::accepts_cached_call`.

### Changed

- `KernelCustomCall` and `KernelCustomCallAdapter` now require `Extension: ryft_kernels::KernelExtension`, matching the
  source definition and the verified kernel passed to `custom_call`. Converting a `ryft_kernels::KernelOperation` into
  an XLA `KernelOperation` requires the same bound on the source family.
- For XLA operation regions, use `RegionRef::reference_view_analysis` to check reference lifetimes and access paths.
  Kernel validation and swap classification operate on the reconstructed `ryft_kernels::KernelOperation` body.
- Region selection verifies each portable call once and reuses its compiler report for the code generation key.
  Both tuners use `KernelCompilerReport::tuning_key` to identify requests that can share one measurement.
- `KernelTuningRequest` includes explicit producer warp counts in the measurement cache key. Schedules that omit the
  hint retain their existing encoding.
- Renamed `KernelExecutionFacts::configuration_key` to `execution_key`. It now returns a `KernelExecutionKey`.
  Use `InvocationMetadata::kernel_execution_key` to borrow the recorded key and `as_bytes` to access its encoding.
- Persistent executables now use schema version 2 and record `kernel_execution_key`. The new field name also changes
  persistent compilation keys, so the session rebuilds cached executables on first use.
- Compiled kernels now require `compiler_report` and selection records require `compiler_reports`. Contract tuning
  includes compiler reports in candidate identities so distinct scratch limits remain separate even for identical
  lowerings. The tuner measures the alternatives again on first use.
- `PreparedKernel::upload` and `PreparedKernel::submit_host` now queue independent input transfers together.
  Both still wait for every upload before the kernel can run.
- Unsigned executable cache entries now cause a miss. If Ryft cannot access a private key outside the disk cache,
  it skips native disk reuse and continues to support local compilation and in-memory caching.

## [0.0.1] - 2026-12-14

### Added

- Initial release.
