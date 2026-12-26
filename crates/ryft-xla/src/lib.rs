#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-xla.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-xla.svg"
)]

//! Ryft's [XLA] backend for eager execution and compilation of array programs.
//!
//! For a step-by-step introduction, read [Sessions and Platforms][guide-sessions-and-platforms] in the
//! [Ryft guide][guide].
//!
//! [`ryft-core`](ryft_core) defines the [`Program`](ryft_core::Program) representation, the transformations that act
//! on programs, and the [compilation lifecycle](ryft_core::compilation) shared by backends. This crate supplies the
//! XLA [`Operation`] family and implements [`ryft_core::Domain`] for [`Session`]. It lowers programs to [MLIR] using
//! [StableHLO] for array computations and [Shardy] for sharding, then compiles and executes them through [PJRT].
//!
//! # Sessions and Eager Execution
//!
//! A session runs on one PJRT [`Client`](ryft_pjrt::Client). [`Session::new`] creates a client for the best
//! available [`Platform`]. [`Session::builder`] returns a [`SessionBuilder`] that lets you select a platform or
//! [plugin](SessionBuilder::plugin), or supply an [existing client](SessionBuilder::client) that lives for the rest
//! of the process.
//!
//! Clones of a session share its [`CompilationCache`](ryft_core::CompilationCache) and runtime extensions. By default,
//! a new session has its own cache, even on the same client. The session initializes each extension the first time a
//! program needs it. A [`KernelCompilerBinding`] can supply a private launcher for locally compiled kernels.
//! Providers configured through [`RuntimeExtensions`] take precedence.
//!
//! A [`Value`] holds a device [`Array`], a runtime [`Dimension`], or a mutable array [`Reference`]. All three retain
//! their session, so eager operations and transforms recover their execution context from their inputs. The session
//! evaluates dimension arithmetic on the host. For an eager operation that needs device computation, the session
//! builds a program with a single instruction and uses the same compilation cache as it does for whole functions.
//!
//! # Staging, Compilation, and Execution
//!
//! Choose a [`compilation`] entry point based on when the input types are known and when you need an executable:
//!
//!   - [`stage`] traces a function for explicit input types and returns a [`StagedFunction`]. You can compose it into
//!     a larger program, transform it, or compile it later with [`Session::compile_staged_function`].
//!   - [`compile`] builds a [`CompiledFunction`] for one explicit input signature. Obtain its
//!     [`ExecutableFunction`] with [`CompiledFunction::executable`] and run it with [`ExecutableFunction::execute`].
//!   - [`jit`] returns a [`CompiledFunctionDispatcher`]. [`CompiledFunctionDispatcher::execute`] selects a
//!     specialization from the runtime inputs. The first call for a specialization requests compilation. Later calls
//!     reuse the executable that the dispatcher retains.
//!
//! [`CompilationOptions`] specifies the device mesh and sharding overrides for all three entry points. During
//! [`lowering`], the backend records which logical inputs and outputs occupy slots in the executable. During
//! [`execution`], the session uses this [`BoundaryMapping`] to pass buffers to PJRT and assemble the output arrays.
//!
//! # Kernels, Export, and Distributed Execution
//!
//! The [`kernels`] module keeps a kernel call and its body in the staged program so that transformations can act on
//! them. During lowering, the backend uses the compiler and adapter in the [`KernelCompilerBinding`] to compile the
//! body and replace the kernel call with a custom call.
//!
//! To compile a standalone kernel, use [`Session::compile_kernel`]. It returns a [`CompiledKernel`] on success and
//! a [`CompiledKernelError`] on failure. The [`errors`] module explains how to propagate such failures through the
//! backend's common [`Error`] type.
//!
//! Use [`Session::export_staged_function`] to produce a portable [`ExportedFunction`] that another process can
//! [load and compile](Session::load_exported_function) for its own device mesh. The [`export`] module describes
//! the artifact and its compatibility requirements.
//!
//! For a computation that spans processes, each process connects to the same coordination service through
//! [`DistributedRuntime::initialize`] and supplies its handle to [`SessionBuilder::distributed_runtime`].
//!
//! [XLA]: https://openxla.org/xla
//! [MLIR]: https://mlir.llvm.org/docs/LangRef/
//! [StableHLO]: https://openxla.org/stablehlo/spec
//! [Shardy]: https://openxla.org/shardy/sdy_dialect
//! [PJRT]: https://openxla.org/xla/pjrt
//! [guide]: https://platanios.ai/ryft/
//! [guide-sessions-and-platforms]: https://platanios.ai/ryft/xla/sessions-and-platforms.html

pub mod arrays;
pub mod compilation;
pub mod devices;
pub mod distributed;
pub mod errors;
pub mod execution;
pub mod export;
pub mod kernels;
pub mod lowering;
pub mod operations;
pub mod pjrt;
pub mod sessions;
pub mod tracing;
pub mod types;
pub mod values;

pub use arrays::{
    Array, ArrayError, ArrayShard, ArrayShardStorage, ArrayStatistics, HostConstant, LiveArray, PlaceInput, Placeable,
    PlacementOptions, RetainedArray, SessionPlacementRequestParameter, ShardDescriptor, ShardIndex, ShardLayout,
    block_until_ready, ready,
};
pub use compilation::{
    AnalysisValue, ArrayCompilationTracer, BoundaryPosition, BoundarySide, CompilationAnalysis, CompilationError,
    CompilationKey, CompilationOptions, CompiledFunction, CompiledFunctionDispatcher, CompiledProgram, DispatchKey,
    ExecutableFunction, ExtentBucketing, FeedbackDirectedProfile, InputExtentBucketing, InvocationMetadata,
    LoweredProgram, MemoryAnalysis, OptimizedProgram, OptimizedProgramFormat, ProfileGuidedOptimizationOptions,
    ProfileGuidedOptimizationPhase, ProfileGuidedOptimizationStatistics, SessionCompilationOptions, StagedFunction,
    StatefulCompiledFunction, StatefulCompiledFunctionDispatcher, compile, compile_statefully, infer_output_types, jit,
    jit_statefully, stage, with_input_shardings,
};
pub use distributed::DistributedRuntime;
pub use errors::Error;
pub use execution::{ExecutionArguments, ExecutionError};
pub use export::{ExportError, ExportOptions, ExportedFunction};
pub use kernels::{
    BoundKernel, ClientKernelExtension, CompiledKernel, CompiledKernelError, CustomCallOperationKernelExtension,
    DistributedKernel, DistributedKernelError, DistributedKernelOptions, KernelCallError, KernelCallOperationExtension,
    KernelCandidateReport, KernelCompilationReport, KernelCompilerBinding, KernelCustomCall, KernelCustomCallAdapter,
    KernelDeviceFacts, KernelExecutionFacts, KernelExtension, KernelOperation, KernelRegion, KernelRuntime,
    KernelSelectionOptions, KernelSelectionReport, KernelStagingContext, KernelTarget, KernelTuner, KernelTuningBudget,
    KernelTuningError, KernelTuningRequest, KernelTuningResult, KernelTuningRunner, LoadedKernel, PeerKernelBinding,
    PreparedKernel, SessionKernelTuningRunner,
};
pub use lowering::{
    ArrayTypeLoweringExtension, BoundaryInputDimension, BoundaryMapping, BoundaryOutputDimension, CompositeReplacement,
    DataTypeLoweringExtension, DimensionExtension, EntryShardingOverride, LogicalMeshExtension, LowerableOperation,
    LoweringContext, LoweringError, LoweringOptions, LoweringRule, LoweringRuleContext, MemberLowerableOperation,
    MemoryLoweringExtension, MlirProgram, NamedCompositionKey, OpenDimensions, PhysicalStoragePadding,
    ProgramLoweringExtension, ProgramLoweringOperation, RaggedDotLoweringStrategy, SHARDY_MESH_SYMBOL_NAME,
    ShardingExtension, TypeLoweringExtension, UnreducedKindExtension, ValueRefExtension, dimension_extent_to_i32,
    dimension_extent_to_i64, lower_i64_vector, lower_index_constant, lower_u64_scalar_constant,
};
pub use operations::{
    ComparisonDirectionLoweringExtension, EXPORTED_CALL_OPERATION_NAME, ExportedCallOperation, Operation,
    PRINT_CUSTOM_CALL_TARGET, PRINT_LABEL_ATTRIBUTE, PrintCapture, PrintSink, custom_call_layout,
    ensure_print_handler_is_registered,
};
pub use pjrt::{FromPjrt, OpShardingExtension, ToPjrt};
pub use sessions::{
    CustomCallOperationExtension, EXECUTION_CONTEXT_OPTION, ExecutionResources, FfiCallFrameExtension,
    MAX_RUNTIME_REQUIREMENTS_BYTES, ORDERED_IO_RUNTIME_IDENTIFIER, Platform, RUNTIME_REQUIREMENTS_ATTRIBUTE,
    RuntimeError, RuntimeExtension, RuntimeExtensions, RuntimeProvider, RuntimeRequirement, Session, SessionBuilder,
    SessionError, Target, TargetDevice, ThroughSession, Tracer, encode_bounded_metadata,
    normalize_runtime_requirements, ordered_io_runtime_provider,
};
pub use tracing::{ArrayTracer, TracedProgram, trace, trace_with_context};
pub use types::ArrayTypeExtension;
pub use values::{ArrayConstant, Constant, Dimension, Reference, Type, Value};

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::RefCell;
    use std::hash::{DefaultHasher, Hash, Hasher};
    use std::mem::MaybeUninit;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex, Once, OnceLock, PoisonError};

    use ryft_core::{
        ArrayType, DataType, Device, DeviceMesh, Dimension, LogicalMesh, MeshAxis, MeshAxisType, Shape, Sharding,
        ShardingDimension, StaticShape,
    };
    use ryft_pjrt::extensions::ffi::{
        FfiAttribute, FfiBufferType, FfiCallFrame, FfiError, FfiExecutionStage, FfiHandler, FfiHandlerTraits, FfiInput,
        FfiOutput, FfiScalar, FfiTypeId, FfiUserData, XLA_FFI_Buffer, XLA_FFI_Handler,
    };
    use ryft_pjrt::protos::{CompilationOptions as PjrtCompilationOptions, ExecutableCompilationOptions};
    use ryft_pjrt::{Client, ClientOptions, CpuClientOptions, ExecutionContext, NamedValue, load_cpu_plugin};

    #[cfg(feature = "cuda-13")]
    use ryft_pjrt::{GpuClientOptions, GpuMemoryAllocator, GpuPlatform};

    use crate::compilation::options::ClientShardyExtension;
    use crate::operations::debugging::PRINT_SINK_TYPE_ID;
    use crate::sessions::runtimes::execution_context_options;
    use crate::sessions::tests::DeclareRemoteDevices;
    use crate::{Array, Error, FromPjrt, PrintCapture, PrintSink, Session, ensure_print_handler_is_registered};

    #[cfg(any(feature = "cuda-13", feature = "mps"))]
    use crate::Platform;

    /// Returns a CPU client with `device_count` addressable devices, for tests that need a fixed device count or that
    /// exercise CPU-only behavior. Tests that only need some single device use [`execution_client`] instead.
    ///
    /// Clients live for the rest of the process and are pooled. A thread keeps the client of each device count that
    /// it requests until it exits, and so repeated calls in one test return the same client while concurrently running
    /// tests never share one. That matters because the CPU plugin executes a small program inline only when its
    /// inputs are already available, and transfers that other tests queue on a shared client would delay them.
    pub(crate) fn cpu_client(device_count: usize) -> &'static Client<'static> {
        /// Clients that no thread currently holds, with their device counts.
        static IDLE_CLIENTS: Mutex<Vec<(usize, &'static Client<'static>)>> = Mutex::new(Vec::new());

        /// Clients that the current thread holds, which return to [`IDLE_CLIENTS`] when the thread exits.
        struct HeldClients(Vec<(usize, &'static Client<'static>)>);

        impl Drop for HeldClients {
            fn drop(&mut self) {
                IDLE_CLIENTS.lock().unwrap_or_else(PoisonError::into_inner).append(&mut self.0);
            }
        }

        thread_local! {
            static HELD_CLIENTS: RefCell<HeldClients> = const { RefCell::new(HeldClients(Vec::new())) };
        }

        HELD_CLIENTS.with(|held| {
            let held = &mut held.borrow_mut().0;
            if let Some((_, client)) = held.iter().find(|(count, _)| *count == device_count) {
                return *client;
            }
            let idle = {
                let mut idle = IDLE_CLIENTS.lock().unwrap_or_else(PoisonError::into_inner);
                idle.iter().position(|(count, _)| *count == device_count).map(|index| idle.swap_remove(index).1)
            };
            let client = idle.unwrap_or_else(|| {
                let options =
                    ClientOptions::CPU(CpuClientOptions { device_count: Some(device_count), ..Default::default() });
                Box::leak(Box::new(load_cpu_plugin().unwrap().client(options).unwrap()))
            });
            held.push((device_count, client));
            client
        })
    }

    /// Returns a process-wide CPU client with `device_count` addressable devices that is distinct from every client
    /// that [`cpu_client`] and [`execution_client`] return, for tests of behavior across two clients. All tests that
    /// request the same device count share one such client.
    pub(crate) fn other_cpu_client(device_count: usize) -> &'static Client<'static> {
        static CLIENTS: Mutex<Vec<(usize, &'static Client<'static>)>> = Mutex::new(Vec::new());
        let mut clients = CLIENTS.lock().unwrap();
        if let Some((_, client)) = clients.iter().find(|(count, _)| *count == device_count) {
            return client;
        }
        let options = ClientOptions::CPU(CpuClientOptions { device_count: Some(device_count), ..Default::default() });
        let client: &'static Client<'static> = Box::leak(Box::new(load_cpu_plugin().unwrap().client(options).unwrap()));
        clients.push((device_count, client));
        client
    }

    /// Returns a session of `client` that declares `remote_devices` as the devices of other processes (refer to
    /// [`DeclareRemoteDevices`]), for tests that describe arrays and placements over devices of other processes, which
    /// a client without peers does not list. These tests simulate ranks independently, so there is no peer making
    /// comparing calls in the same order.
    pub(crate) fn session_with_remote_devices<D: IntoIterator<Item = Device>>(
        client: &'static Client<'static>,
        remote_devices: D,
    ) -> Session {
        Session::builder()
            .client(client)
            .remote_devices(remote_devices)
            .value_comparison(false)
            .build()
            .unwrap()
    }

    /// Returns a loopback address with a free port that the operating system assigned, for tests that start a
    /// coordination service on it. The port is released before the service binds it, so the test fails if another
    /// process takes the port in between, as it does when the environment denies binding a loopback port.
    pub(crate) fn loopback_address() -> String {
        TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string()
    }

    /// Returns the addressable devices of every client of `clients` other than `client`, which stand for the
    /// processes of one run, as the devices of other processes that a session of `client` declares (refer to
    /// [`DeclareRemoteDevices`]).
    pub(crate) fn peer_devices(client: &Client<'_>, clients: &[&'static Client<'static>]) -> Vec<Device> {
        clients
            .iter()
            .filter(|peer| !std::ptr::addr_eq(**peer, client))
            .flat_map(|peer| peer.addressable_devices().unwrap())
            .map(|device| Device::from_pjrt(&device).unwrap())
            .collect()
    }

    /// Returns one session for each of `clients`, which stand for the processes of one run, that declares the devices
    /// of the other clients (refer to [`peer_devices`]).
    pub(crate) fn sessions_of_processes<const N: usize>(clients: [&'static Client<'static>; N]) -> [Session; N] {
        clients.map(|client| session_with_remote_devices(client, peer_devices(client, &clients)))
    }

    /// Returns a session of `client` that writes the lines of its `print` operations to the returned [`PrintCapture`]
    /// instead of standard error. Sessions capture independently, so tests that capture this way can run in parallel.
    /// Read the lines after the executions that print complete (e.g., after `session.synchronize()`).
    pub(crate) fn session_with_print_capture(
        client: &'static Client<'static>,
    ) -> Result<(Session, PrintCapture), Error> {
        let prints = PrintCapture::new();
        let session = Session::builder().client(client).print_sink(prints.clone()).build()?;
        Ok((session, prints))
    }

    /// Execution contexts and custom options that make the executables that PJRT runs directly on a client (i.e.,
    /// outside of any session) write the lines of their `print` custom calls to a [`PrintCapture`] instead of standard
    /// error. Pass [`Self::context`] and [`Self::options`] to
    /// [`LoadedExecutable::execute`](ryft_pjrt::LoadedExecutable::execute), with a new context for each execution (the
    /// handler ignores a context without the options). The contexts point to the sink that this value owns, so keep it
    /// alive until those executions complete (e.g., until `block_until_ready` returns).
    pub(crate) struct PrintCaptureExecution {
        /// Client that creates the execution contexts.
        client: &'static Client<'static>,

        /// Sink that the execution contexts point to, boxed so that its address stays fixed when this value moves.
        sink: Box<Arc<dyn PrintSink>>,

        /// Custom options that mark an execution as carrying an execution context.
        options: [NamedValue; 1],
    }

    impl PrintCaptureExecution {
        /// Registers the print handler with `client` and prepares execution contexts that write to `prints`.
        pub(crate) fn new(client: &'static Client<'static>, prints: &PrintCapture) -> Result<Self, Error> {
            ensure_print_handler_is_registered(client)?;
            let sink: Arc<dyn PrintSink> = Arc::new(prints.clone());
            Ok(Self { client, sink: Box::new(sink), options: execution_context_options() })
        }

        /// Returns a new execution context for one execution, which carries the sink.
        pub(crate) fn context(&self) -> Result<ExecutionContext, Error> {
            let context = self.client.execution_context()?;
            let data = std::ptr::from_ref(&*self.sink).cast_mut().cast();
            // SAFETY: `data` points to the `Arc<dyn PrintSink>` that the print handler expects under
            // `PRINT_SINK_TYPE_ID`. The box keeps its address fixed, and the caller keeps this value alive until every
            // execution that uses the context completes.
            unsafe { context.add_ffi_user_data(FfiUserData::new(PRINT_SINK_TYPE_ID, data)) }?;
            Ok(context)
        }

        /// Returns the custom options to pass to each execution that uses a context of [`Self::context`].
        pub(crate) fn options(&self) -> &[NamedValue] {
            &self.options
        }
    }

    /// Returns the process-wide CUDA client for tests that explicitly exercise the CUDA plugin.
    #[cfg(feature = "cuda-13")]
    pub(crate) fn cuda_client() -> &'static Client<'static> {
        Platform::Cuda
            .client(Some(ClientOptions::GPU(GpuClientOptions {
                platform: Some(GpuPlatform::CUDA),
                allocator: GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
                ..Default::default()
            })))
            .unwrap()
    }

    /// Returns the process-wide MPS client for tests that explicitly exercise the MPS plugin.
    #[cfg(feature = "mps")]
    pub(crate) fn mps_client() -> &'static Client<'static> {
        Platform::Mps.client(None).unwrap()
    }

    /// Returns the execution client selected by `RYFT_TEST_EXECUTION_PLATFORM`, which is a [`cpu_client`] with one
    /// device or the process-wide CUDA client.
    ///
    /// The default is `cpu`; `cuda-13` explicitly requires the corresponding feature, plugin, and a CUDA device.
    /// Selection errors fail the test instead of silently falling back to CPU or skipping GPU coverage.
    pub(crate) fn execution_client() -> &'static Client<'static> {
        let platform = std::env::var("RYFT_TEST_EXECUTION_PLATFORM").unwrap_or_else(|_| "cpu".to_string());
        let client = match platform.as_str() {
            "cpu" => cpu_client(1),
            #[cfg(feature = "cuda-13")]
            "cuda-13" => cuda_client(),
            _ => panic!("unsupported execution platform `{platform}`; CUDA testing requires `--features cuda-13`"),
        };
        let expected = if platform == "cpu" { "cpu" } else { "cuda" };
        assert!(client.platform_name().unwrap().eq_ignore_ascii_case(expected));
        let devices = client.addressable_devices().unwrap();
        assert!(!devices.is_empty(), "execution platform `{platform}` has no addressable devices");
        static REPORTED_PLATFORM: Once = Once::new();
        REPORTED_PLATFORM.call_once(|| {
            eprintln!("execution test platform: {platform}; addressable devices: {devices:?}");
        });
        client
    }

    /// Builds options for tests that call [`Client::compile`] directly, preserving the client's Shardy defaults.
    /// `partition_count` selects Shardy SPMD partitioning when supplied. `None` selects single-device compilation.
    pub(crate) fn test_compilation_options(
        client: &'static Client<'static>,
        partition_count: Option<usize>,
    ) -> PjrtCompilationOptions {
        let mut options = PjrtCompilationOptions {
            executable_build_options: Some(ExecutableCompilationOptions {
                device_ordinal: -1,
                replica_count: 1,
                partition_count: partition_count.unwrap_or(1) as i64,
                use_spmd_partitioning: partition_count.is_some(),
                use_shardy_partitioner: partition_count.is_some(),
                ..Default::default()
            }),
            ..Default::default()
        };
        client.resolve_shardy_debug_options(&mut options);
        options
    }

    /// Returns the `f64` vector type with four elements that staged program fixtures use for their values.
    pub(crate) fn vector_type() -> ArrayType {
        ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(4)]))
    }

    /// Returns a mesh with one auto axis `x` over the four addressable CPU devices of `client`.
    pub(crate) fn four_device_mesh_x(client: &ryft_pjrt::Client<'_>) -> DeviceMesh {
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        DeviceMesh::new(LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Auto).unwrap()]).unwrap(), devices)
            .unwrap()
    }

    /// Returns a logical mesh with the auto axes `x` and `y`, each of size two.
    pub(crate) fn logical_mesh_2x2() -> LogicalMesh {
        LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap()
    }

    /// Returns a logical mesh with the auto axes `x`, `y`, and `z` of sizes three, two, and one.
    pub(crate) fn logical_mesh_3x2x1() -> LogicalMesh {
        LogicalMesh::new(vec![
            MeshAxis::new("x", 3, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Auto).unwrap(),
            MeshAxis::new("z", 1, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap()
    }

    /// Returns the mesh with the manual axis `m`, the explicit axis `x`, and the auto axis `y`, each of size two.
    pub(crate) fn mixed_axis_mesh() -> LogicalMesh {
        LogicalMesh::new(vec![
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Auto).unwrap(),
        ])
        .unwrap()
    }

    /// Returns an `f32[4, 2]` type sharded along `x` on its first dimension on [`mixed_axis_mesh`].
    pub(crate) fn mixed_axis_matrix_type() -> ArrayType {
        let sharding =
            Sharding::new(mixed_axis_mesh(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])
                .unwrap();
        ArrayType::new_static(DataType::F32, [4, 2]).with_sharding(sharding).unwrap()
    }

    /// Returns [`logical_mesh_2x2`] over devices 0 and 1 of process 0 and devices 2 and 3 of process 1.
    pub(crate) fn device_mesh_2x2() -> DeviceMesh {
        DeviceMesh::new(
            logical_mesh_2x2(),
            vec![Device::new(0, 0), Device::new(1, 0), Device::new(2, 1), Device::new(3, 1)],
        )
        .unwrap()
    }

    /// Uploads `bytes` as an [`Array`] of element type `data_type` and shape `dimensions` that is replicated over
    /// `mesh`. Read it back with [`Array::copy_to_host`] and [`values_from_bytes`].
    pub(crate) fn replicated_array(
        session: &Session,
        mesh: &DeviceMesh,
        data_type: DataType,
        dimensions: &[usize],
        bytes: &[u8],
    ) -> Array {
        let r#type = ArrayType::new(data_type, StaticShape::new(dimensions.to_vec()).into())
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), dimensions.len()))
            .unwrap();
        Array::from_host_buffer(session, r#type, mesh.clone(), None, bytes).unwrap()
    }

    /// Returns the native-endian bytes of `values`, in order.
    pub(crate) fn values_to_bytes<V: Copy>(values: &[V]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(size_of_val(values));
        for value in values {
            let value_bytes = unsafe { std::slice::from_raw_parts(value as *const V as *const u8, size_of::<V>()) };
            bytes.extend_from_slice(value_bytes);
        }
        bytes
    }

    /// Decodes `bytes` as consecutive native-endian values of type `V`. Panics if the length of `bytes` is not a
    /// multiple of the size of `V`.
    pub(crate) fn values_from_bytes<V: Copy>(bytes: &[u8]) -> Vec<V> {
        assert_eq!(bytes.len() % size_of::<V>(), 0);
        bytes
            .chunks_exact(size_of::<V>())
            .map(|chunk| {
                let mut value = MaybeUninit::<V>::uninit();
                unsafe {
                    std::ptr::copy_nonoverlapping(chunk.as_ptr(), value.as_mut_ptr() as *mut u8, size_of::<V>());
                    value.assume_init()
                }
            })
            .collect()
    }

    /// Returns the elements of the buffer of every shard of `array` that the current process addresses, in mesh order.
    pub(crate) fn read_addressable_f32s(array: &Array) -> Vec<Vec<f32>> {
        array
            .addressable_shards()
            .map(|shard| {
                let bytes = shard.buffer().unwrap().copy_to_host(None).unwrap().r#await().unwrap();
                values_from_bytes::<f32>(bytes.as_slice())
            })
            .collect()
    }

    /// Returns the `f32` values that the devices of `array` hold, in the device order of its mesh.
    pub(crate) fn shard_values(array: &Array) -> Vec<Vec<f32>> {
        array
            .shards()
            .iter()
            .map(|shard| values_from_bytes::<f32>(&shard.copy_to_host_bytes().unwrap()))
            .collect()
    }

    /// Returns the native addresses of the buffers that the devices of `array` hold, in the device order of its mesh,
    /// once they are ready. Two arrays that are both alive share storage exactly when they share such an address, which
    /// the identity of the handles of their buffers does not show.
    pub(crate) fn native_buffer_addresses(array: &Array) -> Vec<usize> {
        array
            .shards()
            .iter()
            .map(|shard| {
                let buffer = shard.buffer().unwrap();
                buffer.ready().unwrap().r#await().unwrap();

                // The buffer is ready and stays alive while `array` does, and its address is only compared and never
                // dereferenced.
                unsafe { buffer.unsafe_pointer().unwrap() }
            })
            .collect()
    }

    /// Compiles only when `T` is both [`Send`] and [`Sync`], so that tests can pin these auto traits of a type.
    pub(crate) fn assert_send_sync<T: Send + Sync>() {}

    /// Returns the hash of `value` under the standard library's default hasher, so that tests can check that equal
    /// values hash equally. `value` may be unsized (e.g., a trait object whose [`Hash`] implementation must agree with
    /// that of an owned type that borrows as it).
    pub(crate) fn hash_of<T: ?Sized + Hash>(value: &T) -> u64 {
        let mut hasher = DefaultHasher::new();
        value.hash(&mut hasher);
        hasher.finish()
    }

    /// Returns an XLA FFI buffer descriptor of `r#type` and `dimensions` over `bytes`. The descriptor points into
    /// `bytes` and `dimensions`, so callers keep both alive while any view of it is in use.
    pub(super) fn ffi_buffer(r#type: FfiBufferType, bytes: &[u8], dimensions: &[i64]) -> XLA_FFI_Buffer {
        XLA_FFI_Buffer {
            struct_size: size_of::<XLA_FFI_Buffer>(),
            extension_start: std::ptr::null_mut(),
            // SAFETY: Converting a buffer type to its C enumeration value reads no memory.
            data_type: unsafe { r#type.to_c_api() },
            data: bytes.as_ptr().cast_mut().cast(),
            rank: dimensions.len() as i64,
            dimensions: dimensions.as_ptr(),
        }
    }

    /// Name of the XLA custom call target registered by [`ensure_add_one_handler_registered`]. It names an elementwise
    /// `f32` kernel computing `x + increment`, where `increment` is an optional `f64` backend config attribute
    /// defaulting to `1`, and is used to exercise the traced custom call path, including typed attribute decoding, end
    /// to end.
    pub(crate) const ADD_ONE_CUSTOM_CALL_TARGET: &str = "ryft.test.add_one";

    /// Registers the [`ADD_ONE_CUSTOM_CALL_TARGET`] XLA FFI handler with the plugin backing the provided client.
    /// Registration is idempotent and process-global, because the XLA runtime rejects registering the same target name
    /// again, so the outcome is cached in a [`OnceLock`](std::sync::OnceLock).
    pub(crate) fn ensure_add_one_handler_registered(client: &ryft_pjrt::Client<'_>) -> Result<(), ryft_pjrt::Error> {
        static ADD_ONE_HANDLER_REGISTRATION: OnceLock<Result<(), ryft_pjrt::Error>> = OnceLock::new();
        ADD_ONE_HANDLER_REGISTRATION
            .get_or_init(|| {
                let platform_name = client.platform_name()?.into_owned();
                client.register_ffi_handler(
                    ADD_ONE_CUSTOM_CALL_TARGET,
                    platform_name,
                    FfiHandler::from(add_one_handler as XLA_FFI_Handler),
                    FfiHandlerTraits::NONE,
                )
            })
            .clone()
    }

    /// XLA FFI handler for [`ADD_ONE_CUSTOM_CALL_TARGET`] custom calls, which reads one `f32` input buffer and writes
    /// `input + increment` elementwise into the single `f32` output buffer. Tests may pass a second `i32` extent
    /// buffer, which the handler validates against the leading batch and trailing packed axes.
    unsafe extern "C" fn add_one_handler(
        call_frame: *mut ryft_pjrt::extensions::ffi::XLA_FFI_CallFrame,
    ) -> *mut ryft_pjrt::extensions::ffi::XLA_FFI_Error {
        // SAFETY: The XLA runtime passes a call frame that is valid for the duration of this invocation, and all
        // further unsafe access to it is localized in the safe `FfiCallFrame` wrapper and
        // `handle_add_one_call_frame`.
        unsafe {
            match FfiCallFrame::from_c_api(call_frame) {
                Err(_) => std::ptr::null_mut(),
                Ok(call_frame) if call_frame.register_metadata(FfiTypeId::default()) => std::ptr::null_mut(),
                Ok(call_frame) if call_frame.stage() != FfiExecutionStage::Execution => std::ptr::null_mut(),
                Ok(call_frame) => match call_frame.api() {
                    Err(_) => std::ptr::null_mut(),
                    Ok(api) => match handle_add_one_call_frame(&call_frame) {
                        Ok(()) => std::ptr::null_mut(),
                        Err(error) => error.to_c_api(api),
                    },
                },
            }
        }
    }

    /// Decodes an [`ADD_ONE_CUSTOM_CALL_TARGET`] call frame and fills its output buffer with `input + increment`,
    /// where `increment` is decoded from the optional `f64` backend-config attribute of the same name and
    /// defaults to `1`.
    fn handle_add_one_call_frame(
        call_frame: &ryft_pjrt::extensions::ffi::FfiCallFrame<'_>,
    ) -> Result<(), ryft_pjrt::extensions::ffi::FfiError> {
        let mut increment = 1.0f32;
        for attribute in call_frame.attributes() {
            let (name, attribute) = attribute?;
            if name == "increment" {
                let FfiAttribute::Scalar { scalar: FfiScalar::F64(value) } = attribute else {
                    return Err(FfiError::invalid_argument(format!(
                        "expected the `increment` attribute of the `{ADD_ONE_CUSTOM_CALL_TARGET}` custom call to \
                         be an `f64` scalar"
                    )));
                };
                increment = value as f32;
            }
        }

        let mut inputs = call_frame.inputs();
        let Some(Ok(FfiInput::Buffer { buffer: input })) = inputs.next() else {
            return Err(FfiError::invalid_argument(format!(
                "expected the `{ADD_ONE_CUSTOM_CALL_TARGET}` custom call to have an input buffer"
            )));
        };

        let mut extents = None;
        for input in inputs {
            let FfiInput::Buffer { buffer } = input?;
            // Side-effecting calls carry a hidden ordered-I/O token after their explicit operands. It is part of the
            // FFI frame but not part of this handler's public array contract.
            if buffer.element_type() == FfiBufferType::Token {
                continue;
            }

            if extents.replace(buffer).is_some() {
                return Err(FfiError::invalid_argument(format!(
                    "expected the `{ADD_ONE_CUSTOM_CALL_TARGET}` custom call to have at most one extent input"
                )));
            }
        }

        let mut outputs = call_frame.outputs();
        let Some(Ok(FfiOutput::Buffer { buffer: output })) = outputs.next() else {
            return Err(FfiError::invalid_argument(format!(
                "expected the `{ADD_ONE_CUSTOM_CALL_TARGET}` custom call to have one output buffer"
            )));
        };

        if input.element_type() != FfiBufferType::F32
            || output.element_type() != FfiBufferType::F32
            || input.dimensions() != output.dimensions()
        {
            return Err(FfiError::invalid_argument(format!(
                "expected the `{ADD_ONE_CUSTOM_CALL_TARGET}` custom call input and output to be `f32` buffers with \
                 matching shapes"
            )));
        }

        let count = input.dimensions().iter().map(|&dimension| dimension.max(0) as usize).product::<usize>();
        if let Some(extents) = extents {
            let dimensions = input.dimensions();
            if extents.element_type() != FfiBufferType::I32
                || dimensions.len() != 2
                || extents.dimensions() != [dimensions[0]]
            {
                return Err(FfiError::invalid_argument(format!(
                    "expected the optional extent input of the `{ADD_ONE_CUSTOM_CALL_TARGET}` custom call to be an \
                     `i32` vector matching the data buffer's leading axis"
                )));
            }
            let extent_count = dimensions[0].max(0) as usize;
            let packed_bound = dimensions[1].max(0) as i32;

            // SAFETY: The runtime-owned extent buffer is valid for the duration of this FFI handler.
            let extent_data = unsafe { extents.data() } as *const i32;
            if extent_count > 0 && extent_data.is_null() {
                return Err(FfiError::internal(format!(
                    "encountered null extent pointer in the `{ADD_ONE_CUSTOM_CALL_TARGET}` custom call"
                )));
            }

            // SAFETY: The XLA runtime owns the optional extent buffer for the duration of the call and the checks
            // above establish an `i32[extent_count]` allocation.
            for index in 0..extent_count {
                let extent = unsafe { *extent_data.add(index) };
                if !(0..=packed_bound).contains(&extent) {
                    return Err(FfiError::invalid_argument(format!(
                        "extent {extent} at batch item {index} lies outside the packed bound {packed_bound}"
                    )));
                }
            }
        }

        // SAFETY: Both data pointers are provided by the XLA runtime, are valid for the duration of the handler
        // invocation, and, per the element type and shape equality checks above, are backed by allocations of at
        // least `count` `f32` elements. The elementwise loop is also valid when the output aliases the input because
        // it reads each element before overwriting that same element.
        unsafe {
            let source = input.data() as *const f32;
            let destination = output.data() as *mut f32;
            if count > 0 && (source.is_null() || destination.is_null()) {
                return Err(FfiError::internal(format!(
                    "encountered null data pointer in the `{ADD_ONE_CUSTOM_CALL_TARGET}` custom call"
                )));
            }
            for index in 0..count {
                *destination.add(index) = *source.add(index) + increment;
            }
        }

        Ok(())
    }
}
