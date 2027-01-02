# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/).

<!-- next-header -->
## [Unreleased] - Release Date

## [0.0.7] - 2027-01-02

### Changed

- Updated the dependency on `ryft-xla-sys` to 0.0.7.

## [0.0.6] - 2027-01-01

### Changed

- Updated the dependency on `ryft-xla-sys` to 0.0.6.

## [0.0.5] - 2026-12-30

### Added

- Added `Executable::try_clone` to acquire another reference to a compiled program on PJRT 0.121 or later.
- Added `FfiExecutionContext::logical_device_info` to query the replica and partition of a handler invocation and the
  number of replicas and partitions in the executable's device assignment.
- Added `MultiSliceConfig::is_unique` to query whether PJRT holds a single reference to a configuration.

### Changed

- Updated the PJRT C API to 0.123 and the XLA FFI API to 0.6.
- Updated CPU tests for the new `swap` memory space and the compilation options retained when reloading an executable.

## [0.0.4] - 2026-12-21

### Added

- Added `DistributedRuntimeClient::key_value_increment` and `DistributedRuntimeClient::key_value_delete` to count
  readers and reclaim coordination entries once all readers have finished.

### Changed

- `ExecutionFence` now publishes one result after native cleanup so polling and blocking waiters can observe completion
  without acquiring the callback registration lock.

### Fixed

- Kept literal layouts and process error messages alive through their PJRT calls. Serialized layouts now own the bytes
  supplied to `SerializedLayout::from_str`.
- Kept the data and deleter of a received `Chunk` valid after the send callback returns. Host transfers now retain their
  storage even when a plugin omits a completion event.
- Released the receive notifier when a plugin lacks the deprecated cross-host transfer extension.
- Kept FFI type information alive through registration so XLA can reliably call the registered deleter when releasing
  a compiled kernel's state.
- `ExecutionFence::ready` now returns the completed result if a callback takes the previous task's waker while a new
  task is polling the fence.
- `Buffer::copy_to_host` and `Buffer::copy_raw_to_host` now initialize the destination bytes before borrowing them as
  a mutable slice for PJRT.

## [0.0.3] - 2026-12-14

### Added

- Added shared `ExecutionFence` and `Execution<Output>` wrappers for explicit whole-execution readiness and
  asynchronous error observation. `LoadedExecutable::execute` now returns an `Execution<Vec<ExecutionDeviceOutputs>>`
  whose fence joins the per-device completion events of the launch, and `ExecutionDeviceOutputs` no longer exposes a
  per-device `done` event.
- Added `ExecutionFence::on_ready` for notification with the joined execution result. Callbacks run inline when the
  fence is already complete, and registered callbacks survive dropping every public fence handle.
- Added `LoadedExecutable::submit` to distinguish a rejected launch from an accepted launch with malformed output
  handles. The latter returns the execution fence so callers can account for donated inputs and effects.
- Added the asynchronous `ExecutionFence::ready` for awaiting the joined execution result without parking the calling
  thread, in contrast to `ExecutionFence::block_until_ready`. A pending fence suspends the task and wakes it from
  the thread that completes the last participating event.
- Added `Plugin::initialize` for initializing a plugin explicitly and observing an initialization failure as an `Error`.
  The other `Plugin` functions still initialize the plugin on first use and panic if that fails, so call this function
  first to handle the failure (e.g., to fall back to another plugin).
- Added `PartialEq` and `Eq` implementations for `Plugin`, under which two plugins are equal when they refer to the same
  PJRT API (e.g., when they were loaded from the same shared library).
- Added support for the new `PJRT_Buffer_Bitcast` C API function.
- Added support for the new `PJRT_Device_ClearMemoryStats` C API function.
- Added support for the new `PJRT_Error_ForEachPayload` C API function and for providing payload-aware safe Rust
  wrappers for error buffers and execution poisoning.
- Added support for the new `PJRT_TopologyDescription_Fingerprint` C API function.
- Added support for the new `PJRT_Executable_ParameterMemoryKinds` C API function.
- Added support for the new `PJRT_TopologyDescription_MakeCanonicalShapeForMemorySpace` C API function.
- Added support for the new `PJRT_TopologyDescription_GetMemorySpaceKindIds` C API function.
- Added support for the new `PJRT_LoadOptions`.
- Added support for the new `PJRT_HostMemoryAllocator` extension and its owned host-memory allocation wrapper.
- Added support for the new `PJRT_Xla_Transform` extension through a safe `XlaTransform` trait API.
- Added the `mps` feature and `load_mps_plugin()` for loading the `jax-mps` PJRT plugin.
- Added `BufferType::element_size_in_bytes`.
- Added a `Hash` implementation for `Version`.
- Added the `BufferType::F6E3M2FN` and `BufferType::F6E2M3FN` 6-bit microscaling floating-point buffer types.
- Added `CpuClientOptions::process_id` and `GpuClientOptions::maximum_in_flight_computations` for the new
  OpenXLA client creation options. Existing explicit option literals must supply the new fields or use
  `..Default::default()`.
- Added the `FeedbackDirectedProfile` wrapper for OpenXLA's XProf-to-feedback-directed-profile conversion and
  deterministic multi-profile aggregation used by profile-guided latency estimation, owning the profile bytes
  produced by the native profiler bridge.
- Added `MemoryStatistics::peak_allocated_bytes` for the new `peak_allocated_bytes` device memory statistics fields.
- Added support for PJRT HLO output callbacks through the new `HloOutputCallback` and `HloOutputOperand` wrappers
  and a new `hlo_output_callbacks` parameter on `LoadedExecutable::execute`. In contrast to send and receive
  callbacks, HLO output callbacks are provided as a single flat list that handles invocations across all replicas
  and partitions of an execution.
- Added `XlaTransformExtension::clear_transform` together with `Client::clear_xla_transform` and
  `Plugin::clear_xla_transform` for the new `PJRT_Clear_Xla_Transform` extension function.
- Added `XlaTransformExtension::hlo_pass_pipeline_trace` to run the HLO pass pipeline on a serialized `HloModuleProto`
  and return an owned serialized `HloModuleMetadataProto` trace, releasing the plugin-owned trace storage.
- Added `Error::MissingFunction`.
- Added `HostDestination` and `HostDestinationSlice`, a host allocation that several concurrent device-to-host copies
  fill in place through disjoint owned slices (e.g., every shard of an array copied directly into its range of the
  array's dense host representation), whose bytes become accessible once every slice has been released.
- Added per-execution `custom_options` to `LoadedExecutable::execute` and `FfiExecutionContext::custom_options` for
  reading them from an XLA FFI invocation, separately from static call attributes.
- Added optional recording handlers to `GpuCustomCallTypedHandler` and explicit recording capability detection for
  GPU custom call registrations.
- Added optional serialized `HloModuleConfigProto` input to `XlaTransform::transform_module`, preserving compatibility
  with callbacks invoked by plugins whose argument struct predates that field.
- Added live task incarnation snapshots to cross-host send/receive APIs and explicit cancellation notifier admission
  to the deprecated receive API. Deprecated sends now provide the native descriptor destructor and keep descriptor
  data alive independently from completion callback state.
- Added `Client::host_to_device_transfer_manager_with_default_layouts`, which creates a `HostToDeviceTransferManager`
  whose buffers use the default device layouts of the PJRT plugin.
- Added `HostToDeviceTransferManager::supports_transfer_data` and
  `HostToDeviceTransferManager::supports_transfer_literal` for checking whether the PJRT plugin provides the
  corresponding transfer functions before any data is transferred.
- Added a `Send` implementation for `HostToDeviceTransferManager`, so that a transfer manager can be created on one
  thread and moved to another thread that transfers its data. It is deliberately not `Sync`.
- Added the unsigned `F8E5M3FNU` type to PJRT buffers and XLA FFI buffers and attributes.
- Added `Client::borrowed_on_device_buffer_with_mutability` for explicitly permitting in-place donation of a borrowed
  device buffer. The existing constructor requests the default read-only view.
- Added the reserved `EXECUTION_CONTEXT_OPTION` execute option, which marks an execution that carries an
  `ExecutionContext` so that XLA FFI handlers may look up user data. `LoadedExecutable::execute` rejects the option when
  no context is supplied.
- Added the unsafe `FfiExecutionContext::user_data_unchecked` for integrations that guarantee a live execution context
  themselves, without the `EXECUTION_CONTEXT_OPTION` marker.
- Added `FfiBuffer::validate_type_and_shape` to check an XLA FFI buffer's element type and dimensions without
  accessing its data.

### Changed

- Updated our PJRT C API bindings for version `0.120` and XLA FFI bindings for version `0.5`, including
  GPU handler traits, the recording stage, invocation extensions, and preservation of native FFI error codes.
  FFI state access now rejects both execution and recording stages before calling native code, and invocation
  extensions validate their generic header before exposing borrowed backend data. `FfiHandlerBundle::new` now requires
  a `record` argument, and `GpuCustomCallTypedHandler::new` now requires a `traits` argument.
- Updated the StableHLO version expectations to 1.27.2 for the new OpenXLA pin.
- Updated ROCm support to version 10 with the `rocm-10` feature and `load_rocm_10_plugin` loader.
- Renamed `GpuClientOptions::use_tfrt_gpu_client` to `use_async_dispatch` to reflect upstream's asynchronous host
  dispatch behavior in the Stream Executor client. The serialized native option key remains `use_tfrt_gpu_client`.
- Made PJRT events, execution fences, executions, and buffers thread-safe through shared ownership and narrow native
  handle wrappers that reflect PJRT's thread-safety contracts. Event callbacks now require `Send + 'static`, the
  unsafe `EventHandle` was replaced by the safe shared-ownership `EventPromise`, and asynchronous host-buffer
  ownership uses `Arc` instead of `Rc<RefCell<_>>`. `Client::event` and `Plugin::event` now return an
  `(Event, EventPromise)` pair in which the non-clonable `EventPromise` is the only way to set/trigger the event and
  is consumed by `set`, structurally enforcing the PJRT C API's `PJRT_Event_Set` contract (only events created through
  `PJRT_Event_Create` may be set, at most once). `Event` is `Send` but deliberately not `Sync` because the PJRT C API
  does not guarantee that overlapping consumer calls are thread-safe, and dropping a pending `Event` releases the task
  waker registered through its `Future` implementation. `Client::borrowed_mut_buffer` is now explicitly `unsafe` because
  callers must prevent safe access to the shared host allocation while PJRT may mutate it. Buffer external
  reference-count operations now document their exceptional external-synchronization requirement.
- Changed host-buffer and host-to-device-transfer keep-alive closures to be leaked instead of released when a failure
  occurs after the data pointer has been handed to a successful PJRT call, so that the shared host data can never be
  freed while an in-flight transfer may still be reading it.
- Required `KeyValueStore` implementations to be `Send + Sync` because PJRT may invoke their callbacks concurrently.
  `Client` now obtains its thread-safety structurally through a narrow native-handle wrapper instead of whole-type
  unsafe `Send` and `Sync` implementations.
- Changed `Buffer::copy_to_host` to fall back to the buffer's reported on-device byte size when a PJRT plugin
  returns a successful host-copy size query without populating `dst_size`.
- Changed `BufferSpecification` to carry a concrete `Layout`, materializing dense defaults during construction and
  parsing before values cross layout-sensitive PJRT C API calls.
- Expanded executable compiled-memory statistics support to include total allocator bytes, indefinite allocations,
  and peak unpadded heap bytes.
- Changed `TiledLayout::minor_to_major` to `Vec<u64>` from `Vec<i64>`.
- Changed `ExecutionInput::buffer` to an `Arc<Buffer<'o>>` instead of a `Buffer<'o>`.
- Changed execution fences to join completion through native event callbacks and share the terminal result across
  readiness queries, blocking waiters, and callbacks. Fence construction can wait when callback registration fails;
  if neither native callback registration nor native await is available, a pending fence cannot observe completion.
- Reduced execution overhead by caching device/output counts, flattening input-handle storage, skipping empty callback
  allocations, avoiding fence allocations and callback registrations for already completed successful executions,
  and allocating event waker storage only when a pending event is polled.
- Changed `Memory` equality to fall back to memory-kind strings when a PJRT plugin does not implement memory kind IDs.
- Corrected `Topology::proto` and `SerializedTopology::proto` to return the complete `protos::Topology` envelope,
  preserving platform metadata and its opaque `Any` payload. Removed the obsolete `TopologyProto` enum and the
  platform-specific decoder guessing that rejected valid CPU topologies or silently misidentified them as GPU data.
- Switched to using `Error::MissingFunction` instead of `Error::Unimplemented` for PJRT dispatch failures,
  distinguishing unavailable functions from native calls that return an unimplemented status.
- Error buffers now pass their layout through the new `device_layout` field.
- Changed `LoadedExecutable::execute` to release send, receive, and HLO output callbacks only after every participating
  device completes, instead of releasing per-device callbacks as each device completes. Executions that supply an
  execution context or callbacks now require native `PJRT_Event_OnReady` or `PJRT_Event_Await` support and return
  `Error::MissingFunction` before submission when neither is available.
- Changed `HostToDeviceTransferManager` to validate its calls before they reach the PJRT plugin, which only checks
  them in debug builds or aborts the process. Buffer indices must be in range, each buffer can be retrieved once, a
  buffer accepts nothing after its last transfer or an error, a buffer accepts either raw data transfers or one
  literal transfer but not both, and `HostToDeviceTransferManager::transfer_data` rejects data that does not fit in
  the buffer. `Client::host_to_device_transfer_manager` rejects invalid element types and shapes whose dimensions or
  size in bytes overflow a signed 64-bit integer.
- Changed `HostToDeviceTransferManager::transfer_literal` to require a literal that matches the element type and the
  dimensions of the buffer that it is transferred into, a dense layout whose minor-to-major order is a valid
  permutation (i.e., strided and tiled layouts are rejected), and data of exactly the size in bytes of that literal.
  Token literals must be empty.
- Removed `FfiAttribute::String`. Every native string attribute is now an `FfiAttribute::Bytes` holding its raw payload,
  and the new `FfiAttribute::string` accessor decodes that payload as UTF-8 on request. Reading an attribute therefore
  no longer validates its payload, and the variant no longer depends on the payload's contents.
- Changed `FfiExecutionContext::user_data` to return an `InvalidArgument` error unless the execution carries the
  `EXECUTION_CONTEXT_OPTION` execute option. The native lookup dereferences the PJRT execution context without checking
  it, so a handler invoked by an execution without a context previously crashed the process. Callers that submit an
  `ExecutionContext` with user data must now also pass this option.

### Fixed

- Fixed dangling native pointers to temporary buffer-layout descriptors and executable compilation options.
- Preserved valid zero generated-code sizes instead of reporting them as unavailable.
- Required the full function-pointer field to be present before reading it from PJRT API and extension tables,
  preventing out-of-bounds reads from truncated tables.
- Omit array layouts for native `BufferType::Token` buffers in asynchronous host-to-device transfers.
- Fixed `LoadedExecutable::execute` destroying its `ExecutionContext` when the call returned, even though PJRT only
  borrows the context while execution may still be running. The returned `ExecutionFence` now owns the context until
  every participating device completes and destroys it before reporting readiness.
- Fixed a use-after-free when dropping the event of a pending `Buffer::copy_to_host` or `Buffer::copy_raw_to_host`
  before the copy completed, which freed the host destination while PJRT could still write into it. The destination
  is now retained by a native completion callback until the copy completes, so dropping the event neither frees it
  nor blocks. If that callback cannot be registered, the destination is leaked rather than freed.
- Changed `Buffer::copy_to_host_buffer` and `Buffer::copy_raw_to_host_buffer` to take ownership of their host
  destination (any `AsMut<[u8]> + Send + 'static` buffer, e.g., a reused or pinned allocation) and return it from
  the completed event, instead of borrowing it. The borrowing versions were unsound, because PJRT writes into the
  destination until the copy completes, independently of the returned event (which safe code may drop or leak). The
  destination is retained like that of `Buffer::copy_to_host`, and `Buffer::copy_to_host_buffer` rejects an undersized
  destination before starting the copy.
- Made `Buffer::copy_raw_to_host_buffer_future` `unsafe`, because PJRT writes into the destination that its closure
  receives until the copy completes, which nothing ties to the returned event. Its closure now fails the transfer with
  an error instead of passing an undersized destination to PJRT.
- Fixed `LoadedExecutable::execute` releasing launch resources early when a failure occurred after successful native
  submission. It now waits for every participating device to complete before returning the error.
- Fixed out-of-bounds reads of host data in `HostToDeviceTransferManager::transfer_literal`, which passed the data to
  PJRT without checking it against the size of the literal, and out-of-bounds accesses for invalid buffer indices in
  the other `HostToDeviceTransferManager` functions.
- Fixed process aborts in `HostToDeviceTransferManager` for sequences of calls that the PJRT plugin enforces with fatal
  checks (e.g., setting an error twice, transferring data after an error, or transferring a literal after a partial
  raw data transfer), which now return an `Error` instead.
- Fixed `DistributedRuntimeClient::blocking_key_value_get` and `DistributedRuntimeClient::key_value_try_get` leaking
  the native copy of every value that they returned, which also affected `DistributedKeyValueStore`. They now release
  it with the deleter that the native lookup returns, which requires native archives that include this fix.
- Fixed XLA FFI string attributes with a zero length and a null data pointer being rejected. They now decode as empty
  strings.
- Fixed negative native attribute counts being converted to large unsigned lengths in `FfiAttributes` and in
  `FfiCallFrame::attribute_count` and `FfiCallFrame::attribute`. They are now read as empty.

### Removed

- Removed the deprecated PJRT Host-Allocator and Triton extension wrappers, their FFI definitions, and associated APIs.
  Host allocation remains available through `Client::host_memory_allocate` and `HostMemoryAllocation`.

## [0.0.2] - 2026-03-02

### Added

- Added support for `BufferType::S1` and `BufferType::U1`.
- Added support for the new `PJRT_Device_GetAttributes` C API function.
- Added support for the new `PJRT_Client_Load` C API function.
- Added support for the new `PJRT_LoadedExecutable_AddressableDeviceLogicalIds` C API function.

### Changed

- Updated our PJRT C API bindings for version `0.97`.
- Updated the layouts extension bindings to version `4` and added support for executable parameter layout queries.
- Updated the FFI extension bindings to version `3` and added support for setting and getting the execution context
  for specific execution stages.

## [0.0.1] - 2026-02-22

### Added

- Initial release.

<!-- next-url -->
[0.0.1]: https://github.com/eaplatanios/ryft/compare/v0.0.1...HEAD
