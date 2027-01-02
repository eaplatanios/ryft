# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/) and this project adheres to
[Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

## [0.0.5] - 2027-01-02

### Added

- Added `KernelDefinition::inline_pullback_for_accumulation` to compose tile pullbacks inside a kernel.
  It pairs output positions with seeds and saved values and returns cotangents in the requested input order.

## [0.0.4] - 2027-01-01

### Added

- Programs over `KernelOperation` without an extension now support forward and reverse mode differentiation, so the
  gradients of functions that call kernels can be computed on the host without XLA. Calls without a derivative rule use
  kernels that are derived from their bodies.
- Added `KernelOperation::Composite` and `KernelOperation::CompositeTranspose` for composites whose derivative rules
  call kernels. Kernel bodies cannot contain them, and they cannot be serialized.
- Added `KernelCallOperation::jvp_in_family`, `KernelCallOperation::transpose_in_family` and
  `KernelCallOperation::fold_or_residualize_in_family` for operation types of other crates that contain kernel calls.

### Changed

- Partial evaluation of a program over `KernelOperation` now runs a kernel call early if all its inputs are known,
  like other operations. It always kept the call in the residual program before. Specialization with an eager context
  still does.

## [0.0.3] - 2026-12-30

### Added

- Added `TileStream::blocks` for static block coordinates, `TileStream::dynamic_blocks` for runtime block coordinates
  and `TileStream::indexed` for runtime tile indices. Each stream can delay refills of its scratch slots with
  `TileStream::with_release_delay`.
- Added `KernelContextExtension::tile_pipeline_phases` to run several groups of tile streams in sequence over shared
  slots. The callback waits for each input with `TileStep::wait` and frees its slot with `TileStep::release`.
- Added `PeerKernel::verify_protocol` and `PeerProtocol::interpret` for counted signals, partial waits, peer and
  multicast transfers, and load-reductions over output windows. Verification checks cycles, initialization and
  conflicting accesses. A `PeerKernel` can also use the same operation extension on each device. Backends can use
  `PeerAccess::elements` and `PeerTransfer::read` to read the same windows in rank order. The unsafe
  `PeerKernel::unverified_protocol` skips the proof that conflicting accesses are ordered.
- Transfers of a `PeerProtocol` can read local inputs of the kernel, which `PeerAccess::buffer` identifies. Before the
  first run, they can also write outputs that every body only uses after its first exchange point. A gather or a
  reduction then needs no local copy.
- Added `PeerProtocol::requires_final_rendezvous`, which returns whether a device can complete its steps while another
  device can still access its buffers.
- Added exchange points, at which the body of a `PeerKernel` pauses while its protocol exchanges values with other
  devices. Operation extensions declare a point through `KernelExtensionMemorySemantics::Exchange`. A body with `P`
  points takes `P + 1` `PeerStep::Run` steps per rank. `PeerKernel::exchange_points` returns their number. At a single
  point a verified protocol can hand a peer output directly to its owner for local reads.
- Kernel bodies can now pass dimensions to Rust and inline helpers and use the dimensions they return.
- Added `VerifiedKernel::loop_bounds` to identify unit-step loops with a constant or invariant runtime limit.
- Added `VerifiedKernel::producers` to look up instructions by output and identify direct additions to loop carries.
- Kernel bodies support `left.scaled_dot(right, left_scales, right_scales)` through `ryft_core::ScaledDot`. Each
  scale tile determines its own block size. The default accumulation type is `F32`.
- Added `tiles.atomic_accumulate([indices], value)` and `KernelContextExtension::tile_atomic_accumulate` to add into
  an initialized tile, clipping at the view and window boundaries. Use `tiles.reduce_sum([indices], value)` (alias
  `tiles.sum`) or `KernelContextExtension::tile_reduce_sum` for `F32` sums observed only at kernel completion.
- Added `KernelContextExtension::snake_tile_indices` for traversing a grid in alternating strips and
  `KernelContextExtension::image_windows` for reading padded image windows.
- Kernel bodies support integer shifts and leading zero counts through `ryft_core::Shift` and
  `ryft_core::CountLeadingZeros`.
- Added `KernelDefinition::scheduled` to verify a definition and build its schedule with a Rust function over the
  `VerifiedKernel`.
- Tile helpers can use dimensions for indices with `TileRead<V, I>` and `TileWrite<V, I>`. The index type `I` defaults
  to the array type `V`.
- Added `VerifiedKernel::jvp` to compute a portable kernel's outputs and their forward derivatives in one launch,
  including loops and branches that load tiles at positions read from a table.
- Added `VerifiedKernel::pushforward`, `VerifiedKernel::transpose`, and `VerifiedKernel::pullback` to compute only the
  tangents of a kernel or the cotangents of its inputs. They support bodies that consist of array IR, tile loads and
  masked loads and stores. The steps of a sequential grid axis can share an output window if they accumulate into it
  (e.g., in a tiled matrix product). Transposes and pullbacks are a `KernelTranspose`, which adds up the cotangents of
  input elements that several grid points read.
- Batching a staged kernel call now supports scalar prefetch inputs shared across the batch or mapped per item.
  `GridAxis::with_prefetch` lets each item supply its own bounded grid extent through one of those inputs.
- Direct peer bindings now form a ring of two to eight ranks. `PeerKernel::peer_permutation` returns the sender and
  receiver ranks for each edge in sender order.
- Added `KernelExtension::read_condition_input` for operations that conditionally read a destination before writing it.
  A loop can initialize a reference when a counter comparison proves the body executes at least once.
- Added `KernelExtension::reference_slice` to describe a contiguous range of a reference along one axis. Verification
  and interpretation use that range to check initialization and conflicts with pending accesses.
- Added pullbacks of additive loops and tile loads at positions read from a table. Overlapping contributions use atomic
  `F32` additions. The order of additions can vary between runs.
- Added `VerifiedKernel::pullback_with_saved_outputs` to reuse selected results of a forward call when computing
  gradients.

### Changed

- `KernelContextExtension::for_loop` now takes `unroll_factor` after the range. Pass `None` for a plain loop or
  `Some(n)` to group up to `n` consecutive steps. The body must implement `FnMut` because tracing can call it
  more than once.
- `KernelContextExtension::while_loop` now takes `pipeline_stages` after the bound. Pass `None` to inherit the
  kernel schedule or `Some(stages)` to override it for this loop. Compiler reports identify ignored hints.
- `KernelContextExtension::tile_pipeline` now takes `stages` after the tile bound. Pass `None` for the default of
  two stages or `Some(n)` to choose a positive stage count.
- Kernel source version 2 adds loop pipeline hints, tile store modes and grid axes bound to scalar prefetch inputs.
  Version 1 remains readable in JSON. Migrate positional binary formats that omit field counts with the original reader.
  The semantic key stays at version 1.
- Artifact caches must account for `KernelDefinition::loop_pipeline_stages` alongside the semantic key and
  compiler configuration. Kernel assignments still match across different loop schedules.
- `KernelContextExtension::tile_load` now takes optional padding. With `None`, every index must select a complete tile.
  Tracing rejects indices whose bounds exclude all complete tiles and stages a runtime check when the bounds admit both
  valid and invalid indices.
- Residual policies now classify a kernel launch as one producer. A rematerialized computation can recreate its known
  outputs from the inputs when the launch has only confined, deterministic reference effects.
- Rust helpers now access tile views through `TileRead` and `TileWrite`, which replace the tile functions of
  `KernelRead` and `KernelWrite`. Implementations must provide `tile_atomic_accumulate` and `tile_reduce_sum`.
- `BlockMapping::has_complete_tiles` now also accepts other block indices whose bounds keep every block inside the
  array. Compilers can then access tiles that follow a snake traversal without staging or masking them.
- Batching a read-only input can now reuse a mixed-radix tiling proof across batch items without enumerating the grid.

### Fixed

- A `KernelSubmission` now waits for the remaining stages before releasing the selected program if an earlier stage's
  error mapper panics.
- `BlockMapping::new` now rejects remapped instructions whose signatures disagree with the index program.
- `KernelDefinition::verify` now checks the inputs and outputs of remapped extensions against their new signatures.
- Interpreter checks for infinities and NaNs now cover the elements updated by atomic additions in kernel extensions.

## [0.0.2] - 2026-12-21

### Added

- Added `KernelCompilerReport` and `KernelSetting` to inspect compiler decisions and require individual settings.
- Added `KernelCompilerConfiguration::code_generation_key` to identify code generation choices from the target, options
  and compiler report. The query needs no kernel body or extension type.
- Added `KernelCompilerReport::tuning_key` to combine the code generation key, effective schedule and requested scratch
  limit into one `KernelTuningKey`. A rejected or unreported decision yields no key.
- Added `KernelEffects` in `contracts` to distinguish confined reference accesses, ordered assertions, unresolved
  transformation obligations and unsupported effects at a kernel boundary.
- Added `VerifiedKernel::counted_loop` so compilers can lower a proven unit-step range directly. A one-tile pipeline
  window now uses the loop index without extra multiplication or addition.
- Added `KernelContract` for qualification, tuning and catalog selection. The contract includes the reference version,
  placed array types, environment, permitted updates and numerical policy.
- Added `Serialize` for `KernelNumerics` so measurement caches can include the complete numerical policy in their keys.
- Added `KernelExecutionKey` to identify the runtime and device capabilities shared by a contract's implementations. It
  serializes as the original byte sequence and rejects empty sequences on deserialization.
- Added `KernelContextExtension::tile_pipeline` to stage bounded sequences of tile copies, waits and consumers in one
  region with at most two scratch buffers. Use `tile_pipeline_with_stages` to choose the number of buffers or
  `tile_pipeline_loop` to carry state through bounded windows of tiles.
- Added prepared input batches and dispatch slots. Packet admission and handoff can now run separately. Discarded
  readbacks release their destination as soon as the transfer drains.
- Added support for passing arrays and other collections that yield an exact-size iterator to `KernelPagePool::submit`.
  Fixed-size argument lists no longer require a separate vector.
- Added `KernelInputGroup` for packing several prepared requests into one reusable packet with aligned field offsets.
  `KernelPagePool::submit_group` reserves their pages for one invocation and `KernelPageSubmission::await_group` returns
  independent updates after completion.
- Added partial packing and typed field recovery to `KernelInputGroup`. Vacant lanes receive explicit padding.
- Added `KernelPagePool::reserve`, `KernelPageUpdate::bindings` and `KernelPageUpdate::commit_group` to let callers bind
  pages directly and publish accepted requests atomically after completion.
- Added `KernelReadbackBuffers` and `KernelReadbackBuffer` to reuse a bounded number of transfer destinations.
- Added `KernelDefinition::interpret_interleaving` to validate a single instruction order and replay it with the same
  limits and diagnostics as sampled schedules. This also accepts orders from failed runs.
- Added support for `#[kernel]` cyclic grids with checked task indices shared by block mappings and kernel bodies.
- Added `BlockMapping::tiling_counts` to bound the block positions along each array axis for separable and mixed-radix
  tilings. Grid axes that repeat a window are allowed when checking bounds. Disjointness checks still require every
  varying coordinate to contribute.
- Added `KernelPending::await_with_polling` and `KernelPipeline::complete_with_polling` for callers that can spend CPU
  time to reduce wakeup latency. An `Execution` can now be used directly as a pending kernel request.
- Added `KernelSchedule::with_producer_warps` to request dedicated copy warps in a matrix pipeline. Call
  `report.require_applied("producer_warps")` to require the requested count.
- Added `KernelSchedule::with_persistent_workers` to request an upper bound on physical workers per launch without
  changing the logical grid.
- Added `KernelPending::cancel` so pipelines can drain submissions without publishing results in resident storage.
- Added `PeerKernel` and `PeerBinding` to read immutable inputs or write exclusive outputs on the other device of a
  pair. Host interpretation returns results in receiving device order. Serialized definitions retain the bindings and
  validate them again on load.
- Added `BlockMapping::has_complete_tiles` to prove that mapped tiles are aligned and in bounds.
- Added `KernelContextExtension::unrolled_for_loop` to stage consecutive steps of a range in groups, with a shorter
  final group when needed. Each step preserves the types and reference identities of the loop state.
- Added support for grouped parallel grid axes. Block mappings and kernel bodies use the same logical coordinates after
  splitting an axis into groups.
- Added `PeerKernel::new_with_ranks`, `PeerKernel::gathered_type_for_ranks` and `PeerKernel::ranks` for gathers across
  two to eight devices. Input validation and host interpretation check the group size. Serialized peer kernels require
  an explicit `ranks` field, including for pairs.
- Added `PeerKernel::programs_per_shard` to identify independent ranges of a gathered input in a parallel grid.
- Added `PeerBinding::StagedInput` and `PeerKernel::staged_inputs` to validate copy and publication bounds for multiple
  peer inputs. `PeerKernel::staging` returns the first in parameter order. Programs can use local copies when every
  staged window is ready or read the immutable sources directly. Windows can span partial rows when they tile each shard
  exactly and each contiguous run in row-major order covers whole chunks.
- Added `PeerBinding::GatheredInput`, `PeerKernel::gathered_type` and `PeerKernel::gathered_input` for reading inputs as
  one array in rank order. Each device receives the gathered array before the declared outputs. A pair can publish
  chunks during execution instead of copying the remote input before launch.
- Added `PeerBinding::SummedInput` and `PeerKernel::summed_input` for reading an elementwise `I32` or `U32` sum across
  two to eight devices. Addition wraps modulo 2³². Each device receives only the declared outputs.
- Added `PeerBinding::MulticastOutput` and `PeerKernel::multicast_output` for writing one `I32` or `U32` shard per
  device. All participants receive the combined output in rank order after every writer completes successfully.
- Added `KernelPipeline::resident` and `try_submit_resident` for bounded submission of independent calls on device
  inputs. Resident calls can also share a pipeline with uploads.
- Added `TileStream`, `tile_pipeline_group` and `tile_pipeline_group_loop` for coordinated copies from multiple inputs.
  `tile_pipeline_map` buffers completed arrays independently of the input tiles. `VerifiedKernel::private_scratch`
  now accepts static indices and unit-stride slices of read-only source windows.

### Changed

- `KERNEL_ANALYSIS_SHA256` now ignores comments and whitespace between Rust tokens. Compilers that include it in their
  configuration keys need to regenerate persisted records once.
- `KernelOperation`, `KernelDefinition`, `VerifiedKernel` and `KernelCompiler` now require `Extension: KernelExtension`.
  The same bound applies to the destination family of `with_extension` and `map_extension`. Portable kernels continue to
  use `NoKernelExtension` by default.
- `RegionRefKernelValidationExtension::validate_kernel_body` now accepts only regions of `KernelOperation`s. Swap
  recognition is internal to `KernelOperation`. Validation requires each portable or masked swap to have exactly one
  output of the selected view's type. Use `RegionRef::reference_view_analysis` to check reference lifetimes and access
  paths in other programs.
- Moved `Target`, `Options`, `Error` and `configuration_key` to `KernelCompilerConfiguration`. Implement this supertrait
  once per compiler and import it to call either key method on a concrete compiler. `KernelCompiler<Extension>` retains
  `Output`, `report`, `admit` and `compile` for each supported extension.
- The `execution` field of `KernelEnvironment::Device` now takes a `KernelExecutionKey`. Its constructor rejects empty
  encodings before a contract is built.
- Removed `compiler` from `KernelEnvironment::Device`. Programs built by different compilers can now share a contract
  and compete in the same catalog on a given mesh and runtime.
- Catalog publication, lookup and invalidation now distinguish reference versions and output-to-input aliases. Use
  `KernelEnvironment` to identify where the programs were qualified and `KernelContractError` for errors.
- Renamed the shared kernel analysis digest to `KERNEL_ANALYSIS_SHA256`. It covers private scratch, counted loops, block
  mappings and the memory, reference and initialization contracts they depend on.

## [0.0.1] - 2026-12-14

### Added

- Initial release of the portable kernel subsystem (e.g., kernel operations, grids, block mappings, authoring support,
  verification, host interpretation, serialization, transforms, scheduling, and the `KernelCompiler` contract).
