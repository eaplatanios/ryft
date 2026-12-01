//! XLA sessions and the shared resources used to stage, compile, and execute array programs. A [`Session`] implements
//! [`Domain`] over [`Type`], with [`Value`]s that hold device arrays, checked dimensions, or mutable references.
//! Values retain their session, so eager operations and transforms recover the execution context from their inputs.
//! [`Constant`] and [`Operation`] provide the corresponding families of stored constants and operations for traced
//! programs.
//!
//! # Sessions
//!
//! A [`Session`] executes on one PJRT [`Client`] and is a cheap handle to the resources that it creates for
//! that client, which are its compilation cache, runtime extension resources, and default compilation options.
//! [`Session::new`] creates a session on a client that it creates for the best available [`Platform`], and
//! [`Session::builder`] allows configuring everything in detail. Clone a session wherever another handle is
//! needed. Clones share its resources, while creating another session gives an independent cache and effect
//! scope, even on the same client. Refer to [`RuntimeExtensions`] for how sessions configure providers and
//! initialize the runtime extensions required by compiled programs.
//!
//! [`Options`] supplies the execution [`DeviceMesh`], sharding overrides, donation flags, and backend compilation
//! policies for a staged function. The session's default [`CompilationOptions`] supply the underlying PJRT compiler
//! settings. [`Target`] describes the client's platform and devices without retaining live device handles.
//!
//! Traces whose capture tables hold constants rather than runtime values refer to runtime arrays through
//! [`RetainedArray`] handles. [`ThroughSession`] imports runtime [`Value`]s into such traces as handles
//! that retain their arrays, which keeps each array alive for as long as any handle to it exists.
//!
//! # Compilation and Execution
//!
//! The [`crate::compilation`] module implements compilation for a session and [`crate::execution`] implements
//! execution. Use [`compile`](crate::compile) for a compiled function or [`jit`](crate::jit) for a retained
//! dispatcher that specializes on its runtime inputs. The backend also implements the generic lifecycle in
//! [`ryft_core::compilation`]. When staging directly through [`ryft_core::StagedFunction::stage`], apply
//! [`with_input_shardings`](crate::with_input_shardings) to the input types first if the options specify
//! input sharding overrides.
//!
//! [`LoweredProgram`](crate::LoweredProgram) contains StableHLO and the metadata needed for compilation.
//! [`CompiledProgram`](crate::CompiledProgram) contains the loaded executable and its invocation contract. These flat
//! artifacts are distinct from the typed function handles in [`crate::compilation::functions`], which also retain input
//! and output container structures. The session's [`CompilationCache`] coordinates artifact reuse, and
//! [`CompilationKey`](crate::CompilationKey) records the exact computation and compilation configuration.
//! [`CompilationAnalysis`](crate::CompilationAnalysis) and [`OptimizedProgram`](crate::OptimizedProgram)
//! expose compiler diagnostics for a compiled program.
//!
//! # Eager Execution
//!
//! [`Session`] implements [`Context`] by executing operations as they are bound, in the style of JAX's op-by-op
//! dispatch. Operations that need no device computation never reach the device. [`Context::bind`] executes them on the
//! host instead, without compiling a program. These are the reference operations, which act on shared handles, and the
//! dimension operations, dimension casts and comparisons, and conversions between dimensions and scalars, which are
//! evaluated directly and upload only their array outputs. A nullary additive or multiplicative identity (i.e., a
//! [`ZeroOperation`] or a [`OneOperation`](ryft_core::OneOperation)) on a session with a concrete mesh materializes
//! its constant directly through the PJRT client. Every other operation is built into a flat program with a single
//! instruction over the physical [`ArrayType`]s of its inputs, which is then lowered, compiled through the compilation
//! cache of the session, and executed on the client of the session.
//!
//! An eager operation runs on the devices of its array inputs, which must be the same devices. The arrays that the
//! regions of the operation capture (i.e., [`RetainedArray`] session constants) take part in this like inputs. When
//! the inputs are on different devices, uncommitted inputs follow committed inputs and captures, as in JAX, so they
//! are moved to the devices of those before the operation is built (refer to [`Array::is_committed`]). Without
//! committed inputs, uncommitted inputs move to the default mesh of the session, which is its mesh or, without one,
//! the first device of its client. Inputs that are not replicated and are sharded over another logical mesh, inputs
//! that are not fully addressable, and inputs whose target mesh has devices of other processes never move, and
//! committed inputs on different devices are rejected. The outputs of an operation are committed when one of its
//! inputs or captures is, the outputs of an operation without array inputs are committed when the session has a
//! default mesh, and the outputs of an operation that executes on more than one device are always committed, so an
//! uncommitted output always lives on a single device.
//!
//! Each session retains the compiled programs of eager applications in its eager dispatch cache, keyed by the
//! operation, the structure of its attached regions, its inputs, the execution mesh, and the compilation options.
//! A cache hit only revalidates the placement of its inputs, so a repeated application skips program construction,
//! lowering, and compilation key construction. [`Session::eager_dispatch_statistics`] reports the activity of this
//! cache and [`Session::clear_cache`] clears it together with the compilation cache.
//!
//! Outputs belong to the session that produced them, so chained eager operations and transforms over them keep the same
//! session, effect scope, and compilation options.
//!
//! # Diagnostics
//!
//! A session counts the logical arrays that are created through it, which [`Session::array_statistics`] reports, and
//! a session built with [`SessionBuilder::live_array_tracking`] also describes each of its live arrays through
//! [`Session::live_arrays`] and totals their device bytes through [`Session::live_array_bytes_by_device`].
//! [`Session::device_memory_statistics`] reports the allocator statistics of the devices of the session's client for
//! PJRT plugins that provide them. Refer to the documentation of [`ArrayStatistics`] and [`LiveArray`] for what these
//! represent.
//!
//! # Effects and Completion
//!
//! Cloned sessions share effect ordering. [`Session::with_new_effect_scope`] starts an independent sequence while
//! retaining the shared resources of the session. Cached programs contain no session or effect scope, so execution
//! uses the invoking session's scope. Mutable references also retain their own coordination across calls, based on
//! their identities.
//!
//! Array readiness observes completion of the work that produced that array. [`Session::synchronize`] waits for
//! computations, their effects, and transfers across all handles of the session, even if their outputs were discarded.
//! [`Session::effects_barrier`] waits for effects and reports failures in the calling handle's scope for recovery with
//! [`Session::acknowledge_effect_errors`]. The client of a session lives for the rest of the process, as in JAX,
//! so sessions and their values carry no lifetime and can be stored and moved across threads freely.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::convert::Infallible;
use std::fmt::Debug;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use ryft_core::macros::check_count;
use ryft_core::{
    Array as CoreArray, ArrayIrValue, ArrayOperation, ArrayType, Atom, AttachedRegions, COMPOSITE_OPERATION_NAME,
    CallOperation, CapturePlacement, CapturePlacementContext, CapturingContext, CastType, Compare, CompilationCache,
    Concretizable, Constant as CoreConstant, ConstantOperation, Context, DataType, Device, DeviceId, DeviceMesh,
    DimensionFromScalar, DimensionOperation, DimensionSize, DimensionType, DimensionValue, DiskCache, Domain,
    DomainTracer, EagerContext, EffectClass, EmptyRegionDriver, FlatProgram, ImportingContext, InputRegionProvenance,
    InterpretableOperation, LogicalMesh, MeshAxis, MeshAxisType, MeshContext, NamedAxes, NamedAxis,
    NamedCompositeOperation, NestedTracingContext, Operation as CoreOperation, OperationProvider, Placeholder,
    Placement, ProcessIndex, ProgramBuilder, ProgramError, Provenance, ProvenanceScope, Region, RegionDriver,
    RegionKey, RegionPlacementRequests, RegionRole, RequestedPlacement, Sharding, SpecializationCache,
    SpecializationCacheEntry, SpecializationCacheStatistics, TracingContext, Transform, TransformArtifact,
    Type as CoreType, TypeError, Typed, TypedProgram, ValueProjection, Zero, ZeroOperation, decode_logical_bytes,
};
use ryft_pjrt::protos::CompilationOptions;
use ryft_pjrt::{Client, ClientOptions, Error as PjrtError, MemoryStatistics, Plugin};

use crate::arrays::host::{HostUploadWorkers, ValueComparison, validate_mesh_devices};
use crate::arrays::placement::place_operation_bindings;
use crate::arrays::statistics::ArrayTracker;
use crate::compilation::keys::{EagerDispatchKey, EagerDispatchKeyView, EagerDispatchQuery};
use crate::compilation::placements::{imported_constant, placed_constant};
use crate::compilation::programs::EagerDispatchProgram;
use crate::lowering::programs::{
    CallTraversal, ProgramSessionConstants, RegionLoweringExtension, RegionPlacementRequestsExtension,
    RegionReadAnalysis, merge_requested_placement,
};
use crate::lowering::rules::{LoweringRule, LoweringRules};
use crate::operations::calls::{CallEagerExtension, EagerCallDecision};
use crate::operations::debugging::print_runtime_provider;
use crate::sessions::effects::{EffectReservation, EffectScope, ensure_effect_dispatch_is_allowed};
use crate::sessions::platforms::client_for_plugin;
use crate::sessions::runtimes::RuntimeRegistry;
use crate::sessions::synchronization::{SessionWorkTracker, WorkReservation};
use crate::{
    Array, ArrayError, ArrayShard, ArrayStatistics, ArrayTypeExtension, CompositeReplacement, Constant, Dimension,
    DistributedRuntime, Error, FromPjrt, LiveArray, Operation, Options, PRINT_CUSTOM_CALL_TARGET, PrintSink,
    ProgramLoweringOperation, RetainedArray, Type, Value,
};

pub mod effects;
pub mod platforms;
pub mod runtimes;
pub mod synchronization;
pub mod targets;

pub use platforms::Platform;
pub use runtimes::{
    CustomCallOperationExtension, EXECUTION_CONTEXT_OPTION, ExecutionResources, MAX_RUNTIME_REQUIREMENTS_BYTES,
    ORDERED_IO_RUNTIME_IDENTIFIER, RUNTIME_REQUIREMENTS_ATTRIBUTE, RuntimeError, RuntimeExtension, RuntimeExtensions,
    RuntimeProvider, RuntimeRequirement, normalize_runtime_requirements, ordered_io_runtime_provider,
};
pub use targets::{Target, TargetDevice};

/// Represents errors produced while selecting a [`Platform`] or configuring the PJRT client for a [`Session`],
/// or while using a session that lacks something that an operation needs.
#[derive(Clone, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum SessionError {
    #[error("platform `{platform}` is unavailable because `ryft-xla` was built without its `{feature}` feature")]
    UnavailablePlatform { platform: Platform, feature: &'static str },

    #[error("invalid client options: {reason}")]
    InvalidClientOptions { reason: String },

    #[error(
        "a session of a distributed runtime requires an explicit platform, plugin, or client, \
         because `Platform::Auto` can select different platforms on different processes"
    )]
    UnspecifiedDistributedPlatform,

    #[error("session has no device mesh")]
    MissingMesh,

    #[error("placement comparison requires a shared native PJRT topology without explicit remote device declarations")]
    PlacementComparisonUnavailable,

    #[error(
        "default device `{device}` belongs to process {}, but this session runs in process {process_index} and its \
         default device must be one of its own; use `Session::with_device_mesh` for a device of another process",
        device.process_index(),
    )]
    ForeignDefaultDevice { device: Device, process_index: usize },

    #[error(
        "device `{device}` was declared as a remote device, but it belongs to process {process_index}, which is the \
         process of this session; declare only the devices of other processes as remote"
    )]
    LocalRemoteDevice { device: Device, process_index: usize },
}

/// Default maximum number of compiled operation applications retained in a session's eager dispatch cache, which
/// [`SessionBuilder::eager_dispatch_cache_capacity`] overrides.
const DEFAULT_EAGER_DISPATCH_CACHE_CAPACITY: usize = 4096;

/// Stateful backend that materializes, lowers, compiles, and executes traced XLA programs against a live PJRT
/// [`Client`]. A session is the handle through which Ryft's XLA backend executes on a client. Every [`Array`] carries
/// the session that it belongs to, so eager operations and transforms recover their execution context from their
/// inputs, and first-class dimensions can produce arrays (e.g., when compared or converted to scalars) without an
/// explicit context. Handles are cheap to clone. Build one session per client and derive every other handle from it
/// (i.e., through [`Clone`], [`Self::with_device_mesh`], or [`Self::with_new_effect_scope`]) so that all arrays on
/// that client share one compilation cache and one set of runtime extensions. Separate sessions remain independent,
/// even on the same client, so building a second session is an explicit request for an isolated cache and effect
/// ordering. Cached executables retain neither sessions nor arrays, so the ownership graph has no cycle between
/// caches and sessions.
///
/// The same type covers both staging and eager execution. Every session is backed by a live PJRT client. Tracing only
/// uses the session as a type witness and never needs an instance without a client, while compiling ahead of time
/// without devices requires an abstraction of compilation targets rather than a session without a client.
///
/// # Construction
///
/// [`Self::new`] creates a session with the default configuration, which runs on a client that the session
/// creates for the best available [`Platform`]. [`Self::builder`] returns a [`SessionBuilder`] for everything else.
/// [`SessionBuilder::platform`], [`SessionBuilder::plugin`], and [`SessionBuilder::client_options`] select and
/// configure the client that the session creates. Clients that are created this way are shared by the sessions that
/// request the same configuration. [`SessionBuilder::client`] instead takes a client that the caller created, which
/// is the extension point for clients that Ryft's XLA backend cannot directly create. Every client of a session lives
/// for the rest of the process and is never destroyed, which is why sessions and their values carry no lifetime for
/// their underlying clients. [`Self::mesh`] creates device meshes over the devices of the client. The session is the
/// authority on which devices exist: [`Self::devices`] lists every device that it knows, which are the devices that
/// its client lists and the devices of other processes that it learns from its distributed runtime (e.g., using
/// [`SessionBuilder::distributed_runtime`]), and every function that accepts a [`Device`] rejects any other one.
///
/// # Shared and Selected State
///
/// All handles of one session share its compilation cache, its eager dispatch cache, its runtime extensions, its
/// retained constants, and its default [`CompilationOptions`]. Each handle additionally selects an effect scope and
/// an optional [`DeviceMesh`]. Clones share their scope, while [`Self::with_new_effect_scope`] starts an independent
/// sequence and retains everything else. Cached programs retain no session, so execution always uses the invoking
/// session's scope, including for cache hits and retained compiled functions.
///
/// # Compilation Caching
///
/// Each session owns one [`CompilationCache`], which its builder configures. By default, it keeps compiled programs
/// only in memory. [`SessionBuilder::disk_cache`] adds a persistent [`DiskCache`] so that later processes restart
/// warm, and [`SessionBuilder::disk_cache_from_env`] adds the one that the [`DiskCache::ENV_VAR`] environment variable
/// configures, which sessions never read otherwise. [`SessionBuilder::compilation_cache`] supplies a whole context
/// (e.g., one with a bounded in-memory tier or, for multi-process programs, one with an exchange from
/// [`DistributedRuntime::new_compilation_artifact_exchange`]). Refer to the documentation of [`CompilationCache`]
/// for more information.
///
/// # Effects and Completion
///
/// Ordered I/O dependencies gate the successor computation's entire launch, including its pure work. The backend may
/// execute inline or asynchronously. Use unordered printing when debugging code whose throughput matters and whose
/// ordering does not. Before the process exits, finish submitting work and call [`Self::synchronize`] to wait for
/// registered work, including effects across all handles of the session. Use [`Self::effects_barrier`] to wait for
/// effects in one scope and inspect its failures. Destruction of the last handle waits for launches borrowing
/// extension resources before releasing those resources. Ordinary execution adds no implicit destruction barrier,
/// and backend behavior with unfinished device work is specific to each plugin.
///
/// Custom calls and prints declaring [`EffectClass::DeviceOrderedIo`] may execute separately on each device inside
/// manual computation regions on CPU, while occurrences of [`EffectClass::OrderedIo`] keep the program on one device.
/// Tokens retain the dependencies of each device without a device rendezvous across Ryft. The backend can impose
/// additional scheduling dependencies, including serialization of multi-device launches. Opaque registered handlers
/// must not reenter dispatch or barriers. Managed print and assertion handlers reject such reentrancy before acquiring
/// scope locks.
///
/// # Example
///
/// ```
/// # use ryft_core::{ArrayType, DataType, Print};
/// # use ryft_xla::{Array, Platform, Session};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let session = Session::builder().platform(Platform::Cpu).build()?;
/// let value = Array::from_host_buffer(&session, ArrayType::scalar(DataType::F64), None, None, 1.0f64.to_ne_bytes())?;
/// value.print("value");
/// session.synchronize()?;
/// # Ok(())
/// # }
/// ```
///
/// The client of a session must live for the rest of the process, so a client that is dropped cannot be supplied:
///
/// ```compile_fail
/// # use ryft_xla::Session;
/// fn escaped(client: ryft_pjrt::Client<'_>) {
///     let session = Session::builder().client(&client).build().unwrap();
///     drop(client);
///     session.synchronize().unwrap();
/// }
/// ```
pub struct Session {
    /// State of this session that contains resources shared by every handle of this session.
    state: Arc<SessionState>,

    /// Default device mesh of this handle, which eager binds without array inputs execute on, together with how it
    /// was chosen.
    default_mesh: DefaultMesh,

    /// Selected ordering and completion scope, which clones of this handle share and which
    /// [`Self::with_new_effect_scope`] replaces.
    effect_scope: Arc<EffectScope>,
}

impl Session {
    /// Returns a [`SessionBuilder`] with the default configuration, which, by default, builds a session on the best
    /// available [`Platform`], with an empty in-memory compilation cache, the built-in runtime extensions, and the
    /// default compilation options.
    #[inline]
    pub fn builder() -> SessionBuilder {
        SessionBuilder {
            client_source: ClientSource::Platform(Platform::Auto),
            client_options: None,
            distributed_runtime: None,
            compilation_options: CompilationOptions::default(),
            compilation_cache: CompilationCache::new(),
            disk_cache: None,
            eager_dispatch_cache_capacity: DEFAULT_EAGER_DISPATCH_CACHE_CAPACITY,
            live_array_tracking: false,
            runtime_extensions: RuntimeExtensions::new(),
            print_sink: None,
            lowering_rules: LoweringRules::default(),
            value_comparison: true,
            remote_devices: Vec::new(),
        }
    }

    /// Creates a new independent [`Session`] with the default configuration, which runs on a client that the session
    /// creates for the best available [`Platform`] and has an empty in-memory compilation cache, the built-in runtime
    /// extensions, and the default compilation options. This is a shorthand for a [`SessionBuilder`] that is built
    /// without any configuration.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Pjrt`] if no client can be created, which requires even the built-in CPU plugin to fail.
    #[inline]
    pub fn new() -> Result<Self, Error> {
        Self::builder().build()
    }

    /// Returns a handle of this session whose default mesh is `mesh`. Host uploads through [`Array::from_host_buffer`]
    /// and eager operations without array inputs, such as creating constants or zeros, use this mesh when none is
    /// specified, and their outputs are then [committed](Array::is_committed) to it and are not locally assigned, also
    /// on the anonymous mesh of one device, which is a mesh that every process shares like any other (a process-local
    /// default device is [`Self::with_default_device`]). The handle also exposes it through
    /// [`MeshContext::default_mesh`] for calls like `shard_map(.., None, ..)`. The handle
    /// shares the resources and the effect scope of this session.
    ///
    /// In a distributed run, `mesh` must be the same on every process, because the arrays that it places are treated
    /// as arrays whose devices every process knows. A choice of devices that differs between processes is expressible
    /// only by naming no device (e.g., a session without a default mesh) or by a default device of each process (refer
    /// to [`Self::with_default_device`]), which leaves the choice to each process. Every device of `mesh` must be a
    /// device that this session knows (refer to [`Self::devices`]). This function does not query the client, so the
    /// uploads, eager operations, and compilations that use `mesh` check its devices, and they reject a device that
    /// this session does not know with [`ArrayError::UnknownDevice`] before they submit any work. On a shared mesh of
    /// one device, pure eager operations with static output shapes run on the owner. Other processes construct output
    /// metadata and retain the producer dependencies they hold. A nonowner reports an error for effectful operations
    /// and outputs whose shapes depend on device execution. This also applies when an eager input selects the
    /// singleton mesh.
    ///
    /// When `mesh` is a named mesh (i.e., any mesh other than the anonymous mesh of one device,
    /// [`LogicalMesh::single_device`]), the handle places eager operations as `jax.set_mesh` does. Every operation that
    /// it binds and that has array inputs or captured arrays moves its uncommitted inputs onto `mesh` where they can
    /// move (i.e., when they are replicated or already over the logical mesh of `mesh`), and returns outputs that are
    /// committed to the devices of `mesh` and are not locally assigned. Before any work is submitted, it rejects an
    /// input that is committed to other devices, an uncommitted input that cannot move onto those devices, and, when
    /// either mesh has an explicit axis, an input that is over another named mesh on the same devices, whether it is
    /// committed there or stays there because it is split along the axes of that mesh. An output is over `mesh`,
    /// unless an input is over another mesh on the same devices that this rule admits (i.e., one without explicit axes
    /// when `mesh` has none either, or the anonymous mesh of the device of a `mesh` of one device), which the output
    /// is then over. An operation that names its own devices keeps its own rule and wins (i.e., a call of a compiled
    /// function, a placement, a `shard_map`, and an operation whose regions request a placement onto devices), and
    /// operations that are decided on the host (e.g., the size of a dimension) move nothing. The handle reports that
    /// values follow the computation (refer to [`CapturePlacementContext::capture_placement`]), so the regions of an
    /// operation (e.g., the body of a `scan`) are traced at the relocatable types of its uncommitted inputs, which name
    /// no mesh, and receive the arrays that they close over without the placement that those only happen to have. Such
    /// inputs and arrays move onto `mesh` whatever their logical mesh. A region that was traced at the type of an
    /// uncommitted input over another logical mesh (i.e., one split along the axes of that mesh) is rejected before
    /// any work is submitted, because the move would change that type. Place such an input on `mesh` first. Refer to
    /// [Where Compiled Functions Run](crate::compilation::functions#where-compiled-functions-run) for the analogous
    /// rule of compiled functions.
    #[inline]
    pub fn with_device_mesh(&self, mesh: DeviceMesh) -> Self {
        Self { default_mesh: DefaultMesh::Shared(mesh), ..self.clone() }
    }

    /// Returns a handle of this session whose default device is `device`, a device of this process, whose default
    /// mesh is the anonymous mesh of `device` (i.e., [`LogicalMesh::single_device`]) as for [`Self::with_device_mesh`].
    /// It places values as `jax.default_device(device)` does within its scope. Values that nothing commits go to
    /// `device` and stay [uncommitted](Array::is_committed). These are host uploads through [`Array::from_host_buffer`]
    /// without a mesh, the outputs of eager operations without array inputs (e.g., constants and zeros), and the
    /// outputs of eager operations whose inputs are all uncommitted, which first move onto `device`. A committed input
    /// is not moved, so the outputs of an operation with one stay on its devices, committed, and the uncommitted inputs
    /// follow it there. A placement without a target leaves its input where it is, and one with a target places it
    /// there, committed. A call of a compiled function runs where its function and inputs say (e.g., a function
    /// compiled for the mesh of `device` runs there, and its outputs are uncommitted unless an input is committed).
    /// [`Self::place`] uploads a host value without a destination onto `device` as well. Because nothing that the
    /// handle places is committed, `device` may differ between the processes of a distributed run, and the values that
    /// it places are locally assigned, like those of a handle without a default mesh. Only this process can hold such
    /// values, so each process passes a device of its own. A device that every process names alike is a mesh that
    /// they share, which [`Self::with_device_mesh`] places on with its anonymous mesh, committed, on every process
    /// alike.
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::ForeignDefaultDevice`] if `device` belongs to another process,
    /// [`ArrayError::NonAddressableDevice`] if it is not one of the [addressable devices](Self::addressable_devices),
    /// [`Error::Pjrt`] if the devices of the client cannot be queried, and a
    /// [`ShardingError`](ryft_core::ShardingError) if the anonymous mesh of `device` cannot be formed.
    pub fn with_default_device(&self, device: Device) -> Result<Self, Error> {
        let process_index = self.client().process_index()?;
        if device.process_index() != process_index {
            return Err(SessionError::ForeignDefaultDevice { device, process_index }.into());
        }
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![device])?;
        validate_mesh_devices(self, &mesh)?;
        Ok(Self { default_mesh: DefaultMesh::Device(mesh), ..self.clone() })
    }

    /// Returns an internal handle whose default mesh and assignment come from `source`. It places host uploads and
    /// eager operations without array inputs or captures on that mesh. Other eager operations follow their inputs
    /// without applying the placement rules of a user-selected mesh or default device.
    #[inline]
    pub(crate) fn with_derived_mesh(&self, source: &Array) -> Self {
        let default_mesh =
            DefaultMesh::Internal { mesh: source.mesh().clone(), locally_assigned: source.is_locally_assigned() };
        Self { default_mesh, ..self.clone() }
    }

    /// Returns a handle of this session with a new and empty effect scope, which shares the resources of this session
    /// and keeps the mesh of this handle. Handles that share a scope run their ordered effects (e.g., prints) one after
    /// another in submission order, a failed ordered effect blocks further ones until it is observed and acknowledged,
    /// and a scope stays on the devices that its first ordered effect ran on. A new scope lifts all three for
    /// independent work, such as another thread or request, or work on other devices. References retain their
    /// own coordination, based on their identities.
    #[inline]
    pub fn with_new_effect_scope(&self) -> Self {
        Self { effect_scope: Arc::new(EffectScope::default()), ..self.clone() }
    }

    /// Returns the PJRT [`Client`] of this [`Session`].
    #[inline]
    pub fn client(&self) -> &'static Client<'static> {
        self.state.client
    }

    /// Returns every device that this session knows, sorted by their process indices and then by their identifiers.
    /// These are the devices that the client of the session lists and, for a client that does not list the devices
    /// of other processes, the devices that the session learned from its distributed runtime (e.g., using
    /// [`SessionBuilder::distributed_runtime`]). They are the only devices that the functions of the session accept
    /// (e.g., in the meshes of uploads, placements, and compiled functions). Obtain devices from this function or
    /// from [`Self::addressable_devices`] rather than constructing them, so that they name devices that exist.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Pjrt`] if the devices of the client cannot be queried.
    pub fn devices(&self) -> Result<Vec<Device>, Error> {
        let mut devices = self
            .client()
            .devices()?
            .iter()
            .map(Device::from_pjrt)
            .chain(self.remote_devices().iter().copied().map(Ok))
            .collect::<Result<Vec<_>, PjrtError>>()?;
        devices.sort_by_key(|device| (device.process_index(), device.id()));
        Ok(devices)
    }

    /// Returns the devices of this process that this session can address, in the order in which the client
    /// of the session enumerates them. A value that only this process holds (e.g., on the device of
    /// [`Self::with_default_device`]) must be on one of these devices.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Pjrt`] if the devices of the client cannot be queried.
    #[inline]
    pub fn addressable_devices(&self) -> Result<Vec<Device>, Error> {
        Ok(self.client().addressable_devices()?.iter().map(Device::from_pjrt).collect::<Result<Vec<_>, _>>()?)
    }

    /// Returns the devices of other processes that the client of this session does not list and that the session
    /// learned from its distributed runtime (e.g., using [`SessionBuilder::distributed_runtime`]), sorted by
    /// identifier. A session with such devices has no native PJRT topology across its processes.
    #[inline]
    pub(crate) fn remote_devices(&self) -> &[Device] {
        &self.state.remote_devices
    }

    /// Returns the [`DistributedRuntime`] of the job that this session takes part in, if it was built with one (e.g.,
    /// using [`SessionBuilder::distributed_runtime`]), for the other coordination protocols of that job.
    #[inline]
    pub fn distributed_runtime(&self) -> Option<&DistributedRuntime> {
        self.state.distributed_runtime.as_ref()
    }

    /// Returns whether this session has no declared or listed peers and its client has no coordination store.
    /// A standalone cross-client bridge may treat distinct process indices as two names for the current process.
    ///
    /// # Parameters
    ///
    ///   - `process_index`: The already queried process index of this session's client.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Pjrt`] if the client's devices or their process indices cannot be queried.
    pub(crate) fn is_standalone(&self, process_index: ProcessIndex) -> Result<bool, Error> {
        let client = self.client();

        if !self.remote_devices().is_empty() || client.key_value_store().is_some() {
            return Ok(false);
        }

        for device in client.devices()? {
            if device.process_index()? != process_index {
                return Ok(false);
            }
        }

        Ok(true)
    }

    /// Returns the default [`CompilationOptions`] that every compilation of this [`Session`] forwards to
    /// [`Client::compile`]. Every compilation of the session, including those of eager operations, starts with these
    /// options, unless its [`Options`] supply their own using [`Options::with_compilation_options`]. Lowering then
    /// overlays the settings that it derives for each program (i.e., the replica and partition counts, the partitioner
    /// selection, the assignment of the program to the devices of its mesh, and the feedback-directed profile of its
    /// options). The default options therefore suit settings that hold for every program of the session (e.g., operand
    /// precisions and environment option overrides) rather than settings of one specific program signature (e.g., input
    /// layouts).
    #[inline]
    pub fn compilation_options(&self) -> &CompilationOptions {
        &self.state.compilation_options
    }

    /// Returns the [`CompilationCache`] that all handles of this [`Session`] share.
    #[inline]
    pub fn compilation_cache(&self) -> &CompilationCache<'static, Self> {
        &self.state.compilation_cache
    }

    /// Returns the number of compiled programs currently cached in the in-memory tier.
    #[inline]
    pub fn cached_program_count(&self) -> usize {
        self.state.compilation_cache.program_count()
    }

    /// Returns the [`RuntimeRegistry`] of this [`Session`].
    #[inline]
    pub(crate) fn runtimes(&self) -> &RuntimeRegistry {
        &self.state.runtimes
    }

    /// Returns the [`ArrayTracker`] that counts the logical arrays created through this [`Session`]. Array storage
    /// registers with it when it is created.
    #[inline]
    pub(crate) fn array_tracker(&self) -> &Arc<ArrayTracker> {
        &self.state.array_tracker
    }

    /// Returns the [`Target`] of this [`Session`]'s [`Client`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Pjrt`] if querying the platform, plugin, or device facts from the client failed.
    /// The failure is retained, so every later call returns the same error.
    #[inline]
    pub fn target(&self) -> Result<&Target, Error> {
        self.state
            .target
            .get_or_init(|| Target::from_client(self.state.client))
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Returns the default [`DeviceMesh`] of this [`Session`], or [`SessionError::MissingMesh`] if this session has
    /// no default mesh. Host uploads without a mesh and eager operations without array inputs or captured arrays are
    /// placed on this mesh. Eager operations with such inputs run where their inputs are, unless this mesh is a named
    /// mesh that was set through [`Self::with_device_mesh`], which then places those operations as that function
    /// describes.
    #[inline]
    pub fn device_mesh(&self) -> Result<&DeviceMesh, Error> {
        self.default_mesh.mesh().ok_or_else(|| Error::from(SessionError::MissingMesh))
    }

    /// Returns the mesh of the default device of this handle (refer to [`Self::with_default_device`]), which is its
    /// mesh when the user gave it through that function, or [`None`] otherwise. It reads only that recorded choice,
    /// never which process owns the device, so a handle that [`Self::with_device_mesh`] gave the anonymous mesh of
    /// one device is a mesh that every process shares, on the process that owns the device and on the others alike.
    #[inline]
    pub(crate) fn default_device_mesh(&self) -> Option<&DeviceMesh> {
        match &self.default_mesh {
            DefaultMesh::Device(mesh) => Some(mesh),
            _ => None,
        }
    }

    /// Returns whether the process locally chose the default device used by `mesh`.
    #[inline]
    pub(crate) fn uses_local_default_device(&self, mesh: &DeviceMesh) -> bool {
        self.default_mesh.is_locally_assigned()
            && self.default_mesh.mesh().is_some_and(|default| default.devices() == mesh.devices())
    }

    /// Creates a [`Placement`] for `sharding` on this session's [default mesh](Self::device_mesh). Use the placement
    /// as a source or destination of [`Self::place`], [`Array::to_placement`], or [`Array::into_placement`]. These
    /// entry points extend a sharding with replicated trailing dimensions when the value has higher rank.
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::MissingMesh`] when the session has no default mesh, or
    /// [`ShardingError::MeshMismatch`](ryft_core::ShardingError::MeshMismatch) when the sharding describes a different
    /// logical topology.
    #[inline]
    pub fn placement(&self, sharding: Sharding) -> Result<Placement, Error> {
        Ok(Placement::new(self.device_mesh()?.clone(), sharding)?)
    }

    /// Resolves the concrete [`DeviceMesh`] that a value is placed on when its caller names none. A value that is
    /// computed from `inputs` is placed where they live, so the first input's mesh takes precedence over the mesh
    /// configured on this handle. Without either, `logical_mesh` is laid out over addressable devices in enumeration
    /// order. If all three are absent, the first addressable device forms a mesh with a single device. Eager operations
    /// derive `logical_mesh` from the first sharded output. This lets transforms place nullary constants through
    /// [`Zero`], [`One`](ryft_core::One), [`Fill`](ryft_core::Fill), and [`Iota`](ryft_core::Iota) on sessions without
    /// a configured mesh. [`Array::from_host_buffer`] uses the effective sharding when the caller omits the mesh.
    /// Whether the value is committed to the resolved mesh is decided by [`Self::commits_placement`].
    pub(crate) fn device_mesh_for(
        &self,
        inputs: &[Array],
        logical_mesh: Option<&LogicalMesh>,
    ) -> Result<DeviceMesh, ProgramError> {
        // Eager dispatch selects its input mesh in `Context::bind` and uses the same mesh to key and lower the
        // compiled operation. It only calls this helper when the inputs supply no mesh.
        if let Some(mesh) = inputs.first().map(Array::mesh).or(self.default_mesh.mesh()) {
            return Ok(mesh.clone());
        }

        let devices = self
            .client()
            .addressable_devices()
            .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?;

        if let Some(logical_mesh) = logical_mesh {
            let device_count = logical_mesh.device_count();
            if devices.len() < device_count {
                return Err(ProgramError::InvalidArgument {
                    message: format!(
                        "eager XLA placement of a value without array inputs over mesh {:?} requires \
                         {} addressable device(s) but the client only has {}",
                        logical_mesh,
                        device_count,
                        devices.len(),
                    ),
                });
            }

            let devices = devices
                .iter()
                .take(device_count)
                .map(|device| {
                    Device::from_pjrt(device)
                        .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })
                })
                .collect::<Result<Vec<_>, _>>()?;

            return DeviceMesh::new(logical_mesh.clone(), devices)
                .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() });
        }

        let device = devices.first().ok_or_else(|| ProgramError::InvalidArgument {
            message: "eager XLA execution requires at least one addressable device".to_string(),
        })?;
        let device =
            Device::from_pjrt(device).map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?;
        DeviceMesh::new(LogicalMesh::single_device(), vec![device])
            .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })
    }

    /// Returns whether a value that is computed from the array inputs `inputs` and the captured arrays
    /// `captures`, and placed where [`Self::device_mesh_for`] places it, is committed to its devices (refer to
    /// [`Array::is_committed`]). [`Array::commit_if`] extends this rule for eager outputs and host uploads without a
    /// mesh, which it also commits when they live on more than one device. The value is committed when its mesh was
    /// chosen on purpose, which is the case when an input or a capture is committed or, without array inputs, when
    /// this handle has a configured mesh that is not a default device (refer to [`Self::with_default_device`]), whose
    /// values stay uncommitted as under `jax.default_device`. It is uncommitted when its mesh is only a fallback, which
    /// is the case when all inputs and captures are uncommitted or, without array inputs and committed captures, when
    /// this handle has no mesh and the value is placed on devices that the client enumerates first. An internal handle
    /// whose mesh comes from a locally assigned array likewise treats that mesh as a fallback. Values with array inputs
    /// are placed on the mesh of their inputs rather than on the mesh of this handle, so that mesh does not commit
    /// them, except that an eager operation that a named mesh of the user places is committed to it by
    /// `Session::bind` (refer to [`Self::with_device_mesh`]).
    pub(crate) fn commits_placement<'a, I: IntoIterator<Item = &'a Array>>(
        &self,
        inputs: I,
        captures: &[RetainedArray],
    ) -> bool {
        let mut inputs = inputs.into_iter().peekable();
        let committed = if inputs.peek().is_some() {
            inputs.any(Array::is_committed)
        } else {
            self.default_mesh.mesh().is_some() && !self.default_mesh.is_locally_assigned()
        };
        committed || captures.iter().any(RetainedArray::is_committed)
    }

    /// Returns whether a value that is computed from the array inputs `inputs` and the captured arrays `captures` lives
    /// on devices that this process chose on its own (i.e., [`Array::is_locally_assigned`] returns `true`), which is
    /// decided by what selected those devices. This is the one rule of every eager application, including eager calls
    /// of compiled functions (refer to `CallEagerExtension::eager_decision`), so that a later transfer of the value to
    /// another process is planned as a shared transfer whenever every process takes part in it. The value is locally
    /// assigned only when everything that could have selected its devices was itself locally assigned, which errs in
    /// the safe direction: a value that is wrongly marked as shared costs a transfer plan in which every process takes
    /// part, while a value that is wrongly marked as locally assigned is placed by each process on its own, so that a
    /// process that holds no part of it never sends its data to the others.
    ///
    ///   - When a boundary named the devices (i.e., `named` is set because a call of a function that names devices or
    ///     a live placement request of a region of the operation names devices, whether or not it was needed to select
    ///     them, e.g., when a committed input already lives where the request places a value, or because a named mesh
    ///     of the user placed the operation, refer to [`Self::with_device_mesh`]), they are information that every
    ///     process shares, so the value is not locally assigned, as a value that a placement onto a device is not.
    ///   - When uncommitted inputs moved to the devices of the application (i.e., `moved` is set, refer to
    ///     `Self::place_uncommitted_inputs`), those devices are the devices of the committed inputs and captures, whose
    ///     facts the value takes, or, without committed ones, the [default mesh](Self::device_mesh) of this handle,
    ///     which is shared when explicitly named and local when derived from a locally assigned array or specified
    ///     with [`Self::with_default_device`]. Without a configured mesh, this process chooses the first device
    ///     of the client. A moved input keeps the fact of the array that it was moved from, which therefore says
    ///     nothing here.
    ///   - Otherwise the operation runs on the devices of its array inputs, which its committed captures share (an
    ///     input on other devices would have moved or would have been rejected), so the value is locally assigned
    ///     exactly when all of its inputs and committed captures are. Without array inputs, it runs on the devices of
    ///     its committed captures, whose facts it takes, or otherwise on the default mesh of this handle or, without
    ///     one, on the first device of the client, as for a default upload. Uncommitted captures select no devices,
    ///     because they move to the devices of the application.
    pub(crate) fn assigns_placement_locally<'a, I>(
        &self,
        inputs: I,
        captures: &[RetainedArray],
        named: bool,
        moved: bool,
    ) -> bool
    where
        I: IntoIterator<Item = &'a Array>,
    {
        if named {
            return false;
        }
        let mut inputs = inputs.into_iter().peekable();
        let mut committed_captures = captures.iter().filter(|capture| capture.is_committed());
        if !moved && inputs.peek().is_some() {
            return inputs.all(Array::is_locally_assigned)
                && committed_captures.all(RetainedArray::is_locally_assigned);
        }
        let mut committed = inputs
            .filter(|input| input.is_committed())
            .map(Array::is_locally_assigned)
            .chain(committed_captures.map(RetainedArray::is_locally_assigned))
            .peekable();
        if committed.peek().is_some() {
            committed.all(|local| local)
        } else {
            self.default_mesh.mesh().is_none() || self.default_mesh.is_locally_assigned()
        }
    }

    /// Returns whether `other` is a handle of the same underlying [`Session`] as this one (i.e., whether the two share
    /// their compilation cache, runtime extensions, and retained constants), irrespective of their meshes and effect
    /// scopes.
    #[inline]
    pub(crate) fn is_same_session(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }

    /// Returns a snapshot of the activity of this [`Session`]'s eager dispatch cache, which maps eager operation
    /// applications directly to compiled programs, ahead of program construction and lowering.
    #[inline]
    pub fn eager_dispatch_statistics(&self) -> SpecializationCacheStatistics {
        self.state.eager_dispatch_cache.statistics()
    }

    /// Removes every entry from the in-memory compilation cache and the eager dispatch cache of this [`Session`]. Eager
    /// dispatch cache hits do not re-read the `XLA_FLAGS` environment variable, although the miss path still records it
    /// in the compilation key, so call this function after changing it if the change must apply to eager operations
    /// that already ran. XLA itself reads the variable when it initializes its debug options.
    #[inline]
    pub fn clear_cache(&self) {
        self.compilation_cache().clear_cache();
        self.state.eager_dispatch_cache.clear();
    }

    /// Returns a snapshot of the number of logical arrays that were created through this [`Session`] and of how many of
    /// them are still alive. A logical array is the storage that an [`Array`] and all of its clones share, so cloning
    /// and dropping array handles changes nothing until the last handle of an array is dropped. All handles of the
    /// session share the counts, and independently built sessions count separately, even on the same PJRT client.
    ///
    /// An array counts towards the session that created its storage, even when another session dispatches operations
    /// on it. Each call to [`RetainedArray::to_array`] creates a logical array that counts towards the receiving
    /// session and shares the retained device buffers.
    ///
    /// The counts are maintained without locks and cost nothing when arrays are cloned or dropped, so they are always
    /// available. A count of live arrays that keeps growing across the steps of a loop indicates retained arrays, and
    /// the growth of the count of created arrays over one step is the number of arrays that the step allocated.
    #[inline]
    pub fn array_statistics(&self) -> ArrayStatistics {
        self.state.array_tracker.statistics()
    }

    /// Returns descriptions of the logical arrays that were created through this [`Session`] and are still alive,
    /// in the order in which they were created, or [`None`] if the session was built without
    /// [`SessionBuilder::live_array_tracking`]. Each [`LiveArray`] records the type and placement of an array and the
    /// sizes of its local device buffers. This corresponds to `jax.live_arrays()` and is the way to see which arrays
    /// hold device memory on PJRT plugins that provide no [`Self::device_memory_statistics`].
    ///
    /// The descriptions are metadata that is copied out of the session, so the result does not keep any array or
    /// device buffer alive. Which arrays count towards the session is described in [`Self::array_statistics`].
    #[inline]
    pub fn live_arrays(&self) -> Option<Vec<LiveArray>> {
        self.state.array_tracker.live_arrays()
    }

    /// Returns the number of logical payload bytes that the live arrays of this [`Session`] hold on each
    /// device of the current process, keyed by [`DeviceId`], or [`None`] if the session was built without
    /// [`SessionBuilder::live_array_tracking`]. The live arrays are the ones that [`Self::live_arrays`] describes.
    /// A device buffer that several of them share (e.g., an array and the array that [`RetainedArray::to_array`]
    /// creates from it) is counted once, like in the device memory profile of JAX, so the result is not the sum of
    /// [`LiveArray::addressable_size_in_bytes`] over the live arrays. Devices on which no live array holds a buffer
    /// are absent from the result.
    ///
    /// These are the bytes of the array payloads, which is a lower bound on what the arrays cost. The allocator of
    /// a device may round buffers up and holds memory for other purposes, which [`Self::device_memory_statistics`]
    /// reports where it is supported.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Pjrt`] if the element type of a live array has no dense storage size and
    /// [`Error::SizeLimitExceeded`] if a total does not fit in a [`usize`].
    #[inline]
    pub fn live_array_bytes_by_device(&self) -> Result<Option<HashMap<DeviceId, usize>>, Error> {
        self.state.array_tracker.live_array_bytes_by_device()
    }

    /// Returns the allocator statistics of every device that the client of this [`Session`] can address, in the order
    /// in which the client reports the devices and paired with their [`DeviceId`]s. The statistics of a device are
    /// [`None`] if its PJRT plugin or its memory allocator does not provide any, which is the case for the built-in
    /// CPU plugin.
    ///
    /// The statistics describe everything that the allocator of a device has handed out, including temporaries of
    /// running programs and buffers of other sessions on the same client, so they answer whether device memory is
    /// growing rather than which arrays hold it. Reading them queries the allocators and adds no cost to any other
    /// operation of the session.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Pjrt`] if the devices of the client cannot be queried or if a device fails to report its
    /// statistics for a reason other than not supporting them.
    pub fn device_memory_statistics(&self) -> Result<Vec<(DeviceId, Option<MemoryStatistics>)>, Error> {
        self.client()
            .addressable_devices()?
            .iter()
            .map(|device| {
                let statistics = match device.memory_statistics() {
                    Ok(statistics) => Some(statistics),
                    Err(PjrtError::MissingFunction { .. } | PjrtError::Unimplemented { .. }) => None,
                    Err(error) => return Err(error.into()),
                };
                Ok((device.id()?, statistics))
            })
            .collect()
    }

    /// Resets the allocator statistics of every device that the client of this [`Session`] can
    /// address, so that the peaks that [`Self::device_memory_statistics`] reports afterward (e.g.,
    /// [`MemoryStatistics::peak_bytes_in_use`]) cover only what happens after this call. This makes it possible to
    /// measure the peak memory of one step of a program. Devices that provide no statistics are skipped. The reset
    /// applies to the devices themselves, so it also affects other sessions on the same client.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Pjrt`] if the devices of the client cannot be queried or if a device fails to reset its
    /// statistics for a reason other than not supporting them.
    pub fn clear_device_memory_statistics(&self) -> Result<(), Error> {
        for device in self.client().addressable_devices()? {
            match device.clear_memory_statistics() {
                Ok(()) | Err(PjrtError::MissingFunction { .. } | PjrtError::Unimplemented { .. }) => {}
                Err(error) => return Err(error.into()),
            }
        }
        Ok(())
    }

    /// Creates a [`DeviceMesh`] with the provided `axes` over the first devices in [`Self::devices`] order.
    /// The inventory includes the devices of other processes, whether the client lists them or the session learned
    /// them from its distributed runtime.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Pjrt`] if the devices of the client cannot be queried, and a
    /// [`ShardingError`](ryft_core::ShardingError) if `axes` do not form a valid mesh or require more devices than
    /// this session knows.
    #[inline]
    pub fn mesh<A: IntoIterator<Item = MeshAxis>>(&self, axes: A) -> Result<DeviceMesh, Error> {
        let logical_mesh = LogicalMesh::new(axes.into_iter().collect())?;
        let devices = self.devices()?.into_iter().take(logical_mesh.device_count()).collect();
        Ok(DeviceMesh::new(logical_mesh, devices)?)
    }

    /// Blocks until the work registered with this session when the call takes its snapshot has finished. This includes
    /// compiled executions, their effects, and array transfers that Ryft issues on the calling process. It covers all
    /// handles of the session, including handles with independent effect scopes. Later registrations are handled by a
    /// subsequent synchronization. Cross-host transfers may still need another process to issue a matching operation.
    /// Independently built sessions have their own tracker even when they use the same PJRT client. Direct PJRT
    /// submissions, imported buffer readiness, and standalone shard readbacks use their own completion APIs.
    ///
    /// Use this function to wait for a batch of submissions. At process exit, finish submitting work and call it
    /// once per independently built session to wait for all of its registered work. To inspect failures in one
    /// effect scope, use [`Self::effects_barrier`] on that scope. Its report is required before recovery with
    /// [`Self::acknowledge_effect_errors`].
    ///
    /// # Errors
    ///
    /// Returns [`SynchronizationFailures`](crate::ExecutionError::SynchronizationFailures) in registration order
    /// after waiting for the snapshot. A failed launch or batch of copies contributes one error, including a failure
    /// to obtain a transfer's ready event. Synchronization reports each recorded failure once across the session's
    /// handles. Effect barriers and execution outputs retain their own results. Returns
    /// [`ReentrantDispatch`](crate::ExecutionError::ReentrantDispatch) from within a managed effect callback.
    #[inline]
    pub fn synchronize(&self) -> Result<(), Error> {
        ensure_effect_dispatch_is_allowed()?;
        self.state.work.synchronize()
    }

    /// Waits for the executions already reserved in this handle's effect scope to finish or be canceled. This includes
    /// ordered and unordered I/O, local assertions, and submissions still being prepared. Use this function when
    /// the host needs those effects to finish, even if there are no output arrays to wait on. A subsequent barrier
    /// covers later reservations. Handles created with [`Self::with_new_effect_scope`] have independent barriers.
    /// For process exit, [`Self::synchronize`] waits for all registered session work and its effects after submissions
    /// have stopped.
    ///
    /// If ordered I/O fails, inspect the failures reported by this function, then call
    /// [`Self::acknowledge_effect_errors`] on the same scope before resuming ordered submissions.
    ///
    /// # Errors
    ///
    /// Returns [`EffectSubmissionFailures`](crate::ExecutionError::EffectSubmissionFailures)
    /// with failures in reservation order. These failures remain in the scope until acknowledged. Returns
    /// [`ReentrantDispatch`](crate::ExecutionError::ReentrantDispatch) from within a managed effect callback.
    #[inline]
    pub fn effects_barrier(&self) -> Result<(), Error> {
        self.effect_scope.barrier()
    }

    /// Clears completed failures from this handle's effect scope after [`Self::effects_barrier`] has reported them.
    /// To recover from an ordered I/O failure, first call the barrier on the same scope and inspect the failures it
    /// returns. Then call this function to clear them and reset the failed ordered chain. After acknowledgment
    /// succeeds, the next ordered submission starts a new chain with fresh tokens.
    ///
    /// Existing arrays and executions retain their errors. Account for any effects or reference mutations that already
    /// occurred before retrying the failed execution.
    ///
    /// # Errors
    ///
    /// Returns [`PrematureAcknowledgment`](crate::ExecutionError::PrematureAcknowledgment) if a recorded failure has
    /// yet to be reported or if the scope has both a recorded ordered failure and pending ordered work. This can happen
    /// even after [`Self::effects_barrier`] returns. The barrier waits for the reservations in its snapshot. Work
    /// reserved afterward can fail before acknowledgment and still need to be reported, or later ordered work can still
    /// be pending when the barrier reports an earlier ordered failure. Call the barrier again on the same scope and
    /// retry acknowledgment. Returns [`ReentrantDispatch`](crate::ExecutionError::ReentrantDispatch) from within a
    /// managed effect callback.
    #[inline]
    pub fn acknowledge_effect_errors(&self) -> Result<(), Error> {
        self.effect_scope.acknowledge()
    }

    /// Reserves a place in this handle's effect scope before submitting a program with effects to PJRT. The reservation
    /// is visible to [`Self::effects_barrier`] during submission setup. Refer to [`EffectScope::reserve`] for device
    /// ordering and errors. Before submitting ordered I/O, check for input tokens with
    /// [`EffectReservation::wait_for_predecessor_tokens`]. Once PJRT accepts the submission, finish the
    /// handoff with [`EffectReservation::publish`]. Dropping the reservation before handoff cancels it.
    #[inline]
    pub(crate) fn reserve_effects(&self, devices: Option<&[DeviceId]>) -> Result<EffectReservation, Error> {
        self.effect_scope.reserve(devices)
    }

    /// Registers a PJRT execution or batch of transfers with the session and returns a [`WorkReservation`]. Call this
    /// before the first PJRT enqueue so a concurrent [`Self::synchronize`] includes the submission in its snapshot
    /// even if the submitting thread is still collecting completion fences or events. Attach each fence or event as
    /// soon as its work is enqueued. Dropping the reservation hands off completion tracking to the session, including
    /// when the submitting function returns early. The submission stays pending until the attached work finishes.
    /// If no work was attached, the reservation completes as soon as it is dropped.
    #[inline]
    pub(crate) fn reserve_work(&self) -> WorkReservation {
        self.state.work.reserve()
    }

    /// Returns the [`HostUploadWorkers`] that all handles of this session share, which run the host uploads that
    /// continue in the background after their destination buffers have been handed out.
    #[inline]
    pub(crate) fn host_upload_workers(&self) -> &HostUploadWorkers {
        &self.state.host_upload_workers
    }

    /// Returns the [`LoweringRule`]s that everything that this session lowers uses.
    #[inline]
    pub(crate) fn lowering_rules(&self) -> &LoweringRules {
        &self.state.lowering_rules
    }

    /// Returns whether placements of this session compare the values that the processes of a run place onto a
    /// destination that all of them share. Refer to [`SessionBuilder::value_comparison`] for more information.
    #[inline]
    pub(crate) fn compares_values_across_processes(&self) -> bool {
        self.state.value_comparison.enabled
    }

    /// Returns the participants and transport for comparisons of values of this session, which are discovered once.
    #[inline]
    pub(crate) fn value_comparison_participants(&self) -> Result<Option<&ValueComparison>, Error> {
        if let Some(comparison) = self.state.value_comparison.participants.get() {
            return Ok(comparison.as_ref());
        }
        let comparison = ValueComparison::discover(self)?;
        Ok(self.state.value_comparison.participants.get_or_init(|| comparison).as_ref())
    }

    /// Returns the position of the next comparison of values across processes in the sequence of comparisons of this
    /// session and advances it. Every process of a run that makes the same sequence of comparing placements assigns the
    /// same position to the same comparison, which its contributed digest binds.
    #[inline]
    pub(crate) fn next_value_comparison(&self) -> u64 {
        self.state.value_comparison.count.fetch_add(1, Ordering::Relaxed)
    }

    /// Moves the uncommitted arrays among `inputs` to the mesh that an eager operation runs on, given the arrays that
    /// the operation captures, `captures`. When it returns a replacement list, that list contains one array per input
    /// in the same order, including arrays that stayed in place.
    ///
    /// This is how uncommitted inputs follow committed inputs and captures (refer to [`Array::is_committed`]). Inputs
    /// and captures both take part in selecting the target mesh, which is the mesh of the first committed input or,
    /// without one, the first committed capture. Without committed inputs or captures, uncommitted inputs on different
    /// devices move to the default mesh of this session, as in JAX. That is the mesh of this handle or, without one,
    /// the mesh of the first device of the client (refer to [`Self::device_mesh_for`]). Uncommitted inputs on the same
    /// devices stay where they are. An uncommitted input moves if its mesh differs from the target mesh. It keeps its
    /// sharding when that sharding is over the logical mesh of the target, and it is replicated over that logical mesh
    /// when it is replicated. The move uses device work only, never donates the input, and shares the buffers of
    /// shards that stay on their devices, so an input on the same devices is not copied. The moved arrays stay
    /// uncommitted, even on more than one device, because they only serve as inputs of the operation, whose outputs
    /// [`Array::commit_if`] commits on more than one device. Captures are not moved here, because they are passed to
    /// the compiled program as constants, which execution places on the mesh of the program.
    ///
    /// Nothing moves when all inputs and captures share one mesh, which is the common case and costs one comparison of
    /// meshes for each of them, when one of them belongs to another PJRT client, when two committed ones live on
    /// different devices, when the session has no default mesh, and when an uncommitted input that would have to move
    /// cannot (i.e., when it is not replicated and is sharded over another logical mesh, or when it is not fully
    /// addressable, or when the target mesh has devices of other processes, unless this process owns one of them and
    /// the input lives on devices that this process chose on its own, refer to [`Array::is_locally_assigned`]).
    /// [`Self::validate_input_placement`] then reports inputs on different devices. Other moves onto devices of
    /// other processes are excluded because an uncommitted array lives on devices that each process chooses for itself,
    /// so the processes would not agree on the transfers of a move. An input that this process assigned locally moves
    /// with local work only, each process placing its own value on its own devices of the target, which requires every
    /// process to hold an equal value, as an explicit placement of that input onto the target does.
    ///
    /// Eager outputs and host uploads through [`Array::from_host_buffer`] on more than one device are committed, so an
    /// uncommitted input that is not replicated is usually an array on a single device whose sharding still names mesh
    /// axes (e.g., one that partitions a dimension along an axis of size one). An uncommitted input on more than one
    /// device only arises from crate internals that clear the commitment of an array explicitly, and the rules above
    /// still apply to it.
    ///
    /// `requested` is the mesh that the regions of an operation without committed inputs or captures request
    /// placements onto (refer to [`RegionPlacementRequestsExtension::requested_mesh`]), which is then the target mesh
    /// instead, so that every uncommitted input that lives elsewhere moves there by the rules above, as the uncommitted
    /// inputs of an eager call of a function that names devices move onto its mesh. It is also the mesh of this handle
    /// for an operation without committed inputs or captures that a named mesh of the user places.
    pub(crate) fn place_uncommitted_inputs(
        &self,
        inputs: &[Array],
        captures: &[RetainedArray],
        requested: Option<&DeviceMesh>,
    ) -> Result<Option<Vec<Array>>, ProgramError> {
        // Arrays produced by the same program, or cloned from one array, share their mesh allocation, so pointer
        // equality settles the common case without comparing meshes.
        let Some(first) = inputs.first() else {
            return Ok(None);
        };

        let first_mesh = first.mesh();
        let shares_mesh = |mesh: &DeviceMesh, other: &DeviceMesh| std::ptr::eq(mesh, other) || mesh == other;
        let other_meshes = || inputs.iter().skip(1).map(Array::mesh).chain(captures.iter().map(RetainedArray::mesh));
        let stays = match requested {
            Some(requested) => inputs.iter().all(|input| shares_mesh(input.mesh(), requested)),
            None => other_meshes().all(|mesh| shares_mesh(mesh, first_mesh)),
        };
        if stays {
            return Ok(None);
        }

        if inputs.iter().any(|input| !std::ptr::eq(input.client(), self.client()))
            || captures.iter().any(|capture| capture.validate_client(self.client()).is_err())
        {
            return Ok(None);
        }

        let device_ids = |mesh: &DeviceMesh| mesh.devices().iter().map(Device::id).collect::<Vec<_>>();
        let mut committed_meshes = inputs
            .iter()
            .filter(|input| input.is_committed())
            .map(Array::mesh)
            .chain(captures.iter().filter(|capture| capture.is_committed()).map(RetainedArray::mesh));
        let default_mesh;
        let target = match (requested, committed_meshes.next()) {
            (Some(requested), _) => requested,
            (None, Some(target)) => {
                let target_device_ids = device_ids(target);
                if committed_meshes.any(|mesh| device_ids(mesh) != target_device_ids) {
                    return Ok(None);
                }
                target
            }
            (None, None) => {
                let first_device_ids = device_ids(first_mesh);
                if other_meshes().all(|mesh| device_ids(mesh) == first_device_ids) {
                    return Ok(None);
                }
                let Ok(mesh) = self.device_mesh_for(&[], None) else {
                    return Ok(None);
                };
                default_mesh = mesh;
                &default_mesh
            }
        };

        let process_index = self
            .client()
            .process_index()
            .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?;

        // The placement of an input whose devices this process chose on its own (refer to `Array::is_locally_assigned`)
        // onto a target with devices of other processes sends nothing, because every process places its own value on
        // its own devices of the target with local work only (refer to `DevicePlacementStrategy::ProcessLocalValue`),
        // as an explicit placement of that input onto the target does, and it shares that placement's precondition that
        // every process holds an equal value. Any other input that moves would need transfers that the processes do not
        // agree on, because each one chooses the devices of its uncommitted arrays for itself, and a target without
        // a device of this process leaves this process no part of the operation, so nothing moves in either case.
        let is_local = |device: &Device| device.process_index() == process_index;
        if !target.devices().iter().all(is_local)
            && (!target.devices().iter().any(is_local)
                || inputs
                    .iter()
                    .any(|input| !input.is_committed() && input.mesh() != target && !input.is_locally_assigned()))
        {
            return Ok(None);
        }

        // Every move is decided before the first one starts, so that an input that cannot move leaves all of them
        // where they are instead of copying some of them for an operation that then fails.
        let mut shardings = Vec::with_capacity(inputs.len());
        for input in inputs {
            let sharding = if input.is_committed() || input.mesh() == target {
                None
            } else if !input.shards().iter().all(ArrayShard::is_addressable) {
                return Ok(None);
            } else if input.sharding().mesh() == target.logical_mesh() {
                Some(input.sharding().clone())
            } else if input.sharding().is_replicated() {
                Some(Sharding::replicated(target.logical_mesh().clone(), input.sharding().rank()))
            } else {
                return Ok(None);
            };
            shardings.push(sharding);
        }

        inputs
            .iter()
            .zip(shardings)
            .map(|(input, sharding)| match sharding {
                Some(sharding) => input
                    .clone()
                    .reshard_on_devices(self, target, &sharding, false)
                    .map(|input| input.with_committed(false))
                    .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() }),
                None => Ok(input.clone()),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
    }

    /// Validates that every input lives on this session's PJRT client, that all inputs share one device placement, and
    /// that every committed array among `captures` (i.e., the arrays that the operation captures) shares that device
    /// placement too, mirroring JAX's incompatible devices diagnostic for compiled computations on the eager path.
    /// Without inputs, the committed captures must share the device placement of the first of them. Uncommitted
    /// captures are not checked, because execution places them on the mesh of the program. Every [`Array`] belongs
    /// to a session whose client owns its addressable shard buffers, which is validated at construction, so client
    /// identity is exact and also rejects arrays with the same device IDs that a _different_ client owns. Eager
    /// binding calls it after [`Self::place_uncommitted_inputs`], so it rejects inputs on different devices
    /// only when they could not follow committed inputs or move to the default mesh of this session.
    pub(crate) fn validate_input_placement(
        &self,
        inputs: &[Array],
        captures: &[RetainedArray],
    ) -> Result<(), ProgramError> {
        let invalid_argument = |message: String| ProgramError::InvalidArgument { message };
        for (index, input) in inputs.iter().enumerate() {
            if !std::ptr::eq(input.client(), self.client()) {
                return Err(invalid_argument(format!(
                    "received incompatible devices for eager XLA execution: input #{index} is owned by a different \
                     PJRT client than this session's client",
                )));
            }
        }

        // Arrays produced by the same program, or cloned from one array, share their mesh allocation, so pointer
        // equality settles the common case without comparing devices.
        let shares_devices =
            |mesh: &DeviceMesh, other: &DeviceMesh| std::ptr::eq(mesh, other) || mesh.devices() == other.devices();
        if let Some(first) = inputs.first() {
            let first_mesh = first.mesh();
            for (index, input) in inputs.iter().enumerate().skip(1) {
                let mesh = input.mesh();
                if !shares_devices(mesh, first_mesh) {
                    return Err(invalid_argument(format!(
                        "received incompatible devices for eager XLA execution: input #{} is placed on devices [{}] \
                         but input #0 is placed on devices [{}]",
                        index,
                        mesh.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
                        first_mesh.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
                    )));
                }
            }
        }

        // Committed captures must share the devices of the inputs or, without inputs, of the first committed capture.
        let mut committed_captures = captures.iter().enumerate().filter(|(_, capture)| capture.is_committed());
        let (reference, reference_mesh) = match inputs.first() {
            Some(first) => ("input #0".to_string(), first.mesh()),
            None => match committed_captures.next() {
                Some((index, capture)) => (format!("captured array #{index}"), capture.mesh()),
                None => return Ok(()),
            },
        };

        for (index, capture) in committed_captures {
            let mesh = capture.mesh();
            if !shares_devices(mesh, reference_mesh) {
                return Err(invalid_argument(format!(
                    "received incompatible devices for eager XLA execution: captured array #{} is placed on devices \
                     [{}] but {} is placed on devices [{}]",
                    index,
                    mesh.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
                    reference,
                    reference_mesh.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
                )));
            }
        }

        Ok(())
    }
}

impl Clone for Session {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            state: Arc::clone(&self.state),
            default_mesh: self.default_mesh.clone(),
            effect_scope: Arc::clone(&self.effect_scope),
        }
    }
}

impl Domain for Session {
    type Type = Type;
    type Value = Value;
    type Constant = Constant;
    type Operation = Operation;
}

impl NamedAxes for Session {
    // A session is the root eager context. Its default mesh supplies placement, and transforms such as
    // `batch` and `shard_map` introduce named-axis bindings in their own scopes.

    #[inline]
    fn named_axis(&self, name: &str) -> Option<NamedAxis> {
        let _ = name;
        None
    }

    #[inline]
    fn named_axes(&self) -> Vec<(String, NamedAxis)> {
        Vec::new()
    }
}

impl MeshContext for Session {
    #[inline]
    fn default_mesh(&self) -> Option<LogicalMesh> {
        // A session handle that was given a device mesh through `Session::with_device_mesh` owns the logical view of
        // that mesh as its default, so eager code bound in it can omit meshes (e.g., `shard_map(.., None, ..)`), same
        // as under JAX's `jax.set_mesh`. A handle without a mesh has no default.
        self.default_mesh.mesh().map(|mesh| mesh.logical_mesh().clone())
    }
}

impl CapturePlacementContext for Session {
    #[inline]
    fn capture_placement(&self) -> CapturePlacement {
        // A named mesh that the user gave this handle places eager operations as `jax.set_mesh` does (refer to
        // `Self::with_device_mesh`), so the arrays that the regions of its eager operations close over follow the
        // operation onto that mesh, as JAX traces an uncommitted array of one device without a mesh.
        match self.default_mesh.mesh() {
            Some(mesh) if self.default_mesh.is_explicit() && mesh.logical_mesh().is_named() => {
                CapturePlacement::FollowCall
            }
            _ => CapturePlacement::Preserve,
        }
    }
}

impl Context for Session {
    fn lift(&self, constant: Constant) -> Result<Value, ProgramError> {
        // Immediate dimension extents materialize directly, Boolean literals upload a replicated scalar, and a
        // `Constant::Session` handle resolves to the array that it retains. A `Constant::Captured` payload is a
        // symbolic index into a compiled function's capture table carrying only a type and no data, so there is
        // nothing to materialize without the surrounding capture table and lifting it is always rejected.
        match constant {
            Constant::Captured(constant) => Err(TypeError::invalid(format!(
                "XLA captured constant `{constant}` requires a captured program capture table",
            ))
            .into()),
            // A capture of a compiled function whose type names no mesh follows the call that runs the function (refer
            // to `ArrayTypeExtension::captured_type`), so a session with a user-supplied mesh or a handle derived from
            // an array receives it on those devices.
            Constant::Session(constant) => match self.default_mesh.mesh() {
                Some(mesh) if constant.r#type().sharding().is_none() => {
                    placed_constant(self, &constant, mesh)
                        .and_then(|placed| {
                            // Reuse the placed capture for these devices, with the original capture's commitment,
                            // which is what the capture means to its function (a capture never commits the outputs of
                            // the function), but committed when it lives on more than one device, as every array that
                            // the session hands out there is (refer to `Array::commit_if`). View its buffers over the
                            // logical mesh of the session so that the operations that read it can combine them with
                            // their other inputs.
                            let array =
                                placed.as_ref().unwrap_or(&constant).to_array(self)?.commit_if(constant.is_committed());
                            let runtime = array.sharding().clone();
                            let unreduced_over_auto_axes = runtime
                                .unreduced_axes()
                                .iter()
                                .any(|axis| runtime.mesh().axis_type(axis) == Some(MeshAxisType::Auto));

                            // Leave a pending reduction over auto axes for the consuming operation to reject.
                            if unreduced_over_auto_axes || array.mesh() == mesh {
                                return Ok(array);
                            }

                            let sharding = if runtime.mesh().has_same_topology(mesh.logical_mesh()) {
                                runtime.with_mesh(mesh.logical_mesh().clone())?
                            } else {
                                Sharding::replicated(mesh.logical_mesh().clone(), constant.r#type().rank())
                            };

                            array.reshard_on_devices(self, mesh, &sharding, false)
                        })
                        .map(Value::Array)
                        .map_err(ProgramError::from)
                }
                _ => Ok(Value::Array(constant.to_array(self)?.commit_if(constant.is_committed()))),
            },
            Constant::Dimension(value) => Ok(Value::Dimension(Dimension::new(value, self.clone()))),
            Constant::Boolean(value) => {
                // A Boolean literal is uploaded as a replicated scalar with eager placement.
                Array::from_host_buffer(self, ArrayType::scalar(DataType::Boolean), None, None, [u8::from(value)])
                    .map(Value::Array)
                    .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })
            }
        }
    }

    fn bind<'r, P, R: Into<AttachedRegions<'r, Self::Constant, Self::Operation>>>(
        &self,
        operation: P,
        regions: R,
        inputs: &[Self::Value],
    ) -> Result<Vec<Self::Value>, ProgramError>
    where
        P: Into<Self::Operation>,
        Self::Constant: 'r,
        Self::Operation: 'r,
    {
        // Eagerly executes `operation` on the provided concrete inputs. An application is first looked up in the
        // session's eager dispatch cache, keyed by the operation, the structure of its attached regions, its inputs,
        // and the lowering mesh, which together form an `EagerDispatchKey`. A hit validates the input placement and
        // executes the cached program directly, skipping program construction, lowering, and compilation key
        // construction. On a miss, the operation is built into a flat program with a single instruction over the
        // physical array types of the inputs, including their shardings, compiled through this session's compilation
        // cache, and executed on this session's PJRT client. The compilation cache key contains the complete lowered
        // computation, its effective compilation options, and the derived mesh, so repeated eager binds of the same
        // lowering reuse one compiled executable without conflating distinct computations. Higher-order operations
        // (e.g., `condition`, `while`, `scan`, `call`, and `shard_map`) receive their nested programs as attached
        // regions and flow through this same path, and the compiler handles their control flow, so no host interpreter
        // loops are needed.
        //
        // Work that involves no device computation never reaches the compilation cache. Reference operations act on
        // handles on the host, while dimension operations, dimension casts and comparisons, and conversions between
        // dimensions and scalars are decided on the host. Only their array outputs are uploaded, as replicated scalars
        // with eager placement. A literal constant is host data already, so it is uploaded as well. A placement may
        // move its input to the devices of another mesh, so it is carried out like `Array::to_placement`, which
        // compiles a program only when the shards themselves change. Reference inputs of any other operation, and
        // reference state carried by attached regions, are rejected because XLA eager execution lowers each operation.

        ensure_effect_dispatch_is_allowed()
            .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?;

        let operation = operation.into();
        let regions = regions.into();

        operation.validate_region_interfaces(&regions.region_interfaces())?;

        // Reference operations act on shared handles rather than on device computations, so they run on the host
        // through the generic `ArrayIrValue` reference implementations in `ryft-core`, which own handle validation
        // and locking. Those implementations take values without sessions, which are only built once the operation
        // is known to be a reference operation, so every other operation pays for nothing but this match.
        let context = EagerContext::<ArrayIrValue<Array>>::new();
        let host_inputs = || inputs.iter().cloned().map(Value::into_array_ir_value).collect::<Vec<_>>();
        let host_outputs = match &operation {
            Operation::ReferenceNew(operation) => {
                Some(operation.interpret(&context, &EmptyRegionDriver, &host_inputs()))
            }
            Operation::ReferenceRead(operation) => {
                Some(operation.interpret(&context, &EmptyRegionDriver, &host_inputs()))
            }
            Operation::ReferenceWrite(operation) => {
                Some(operation.interpret(&context, &EmptyRegionDriver, &host_inputs()))
            }
            Operation::ReferenceSwap(operation) => {
                Some(operation.interpret(&context, &EmptyRegionDriver, &host_inputs()))
            }
            Operation::ReferenceAddUpdate(operation) => {
                Some(operation.interpret(&context, &EmptyRegionDriver, &host_inputs()))
            }
            Operation::ReferenceAtomicAddUpdate(operation) => {
                Some(operation.interpret(&context, &EmptyRegionDriver, &host_inputs()))
            }
            Operation::ReferenceFreeze(operation) => {
                Some(operation.interpret(&context, &EmptyRegionDriver, &host_inputs()))
            }
            _ => None,
        };

        if let Some(outputs) = host_outputs {
            // The outputs are associated with this session, including the references that the operation created.
            return Ok(outputs?.into_iter().map(|output| Value::from_array_ir_value(output, self)).collect());
        }

        // Every other operation is lowered, and lowering cannot bind reference inputs.
        if inputs.iter().any(|input| matches!(input, Value::Reference(_))) {
            return Err(ProgramError::UnsupportedOperation {
                message: "eager XLA execution lowers each operation and cannot bind a reference input; \
                          discharge references before lowering"
                    .to_string(),
            });
        }

        // Lowering and admission visit the attached computation regions and the regions below them that lowering emits
        // for the platform of this session (refer to `emitted_regions`). Dormant rule regions (e.g., derivative rules
        // that no transform calls) are skipped at every level, and so are the regions that lowering omits (refer to
        // `omits_regions`), all of them if this application is such an operation. Transforms that activate dormant
        // regions handle their references themselves. A call takes no platform (refer to its placement decision
        // below), and an operation without regions never queries it.
        let is_call = matches!(operation, Operation::Call(_));
        let target_platform = if is_call || regions.regions().next().is_none() {
            None
        } else {
            let target = self.target().map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?;
            Some(target.platform_name())
        };

        let omits_own_regions = !is_call
            && regions.regions().next().is_some_and(|primal| {
                operation.omits_regions(target_platform, self.lowering_rules(), || {
                    let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect();
                    (input_types, primal.interface().output_types().to_vec())
                })
            });

        let computation_regions = || {
            regions
                .regions()
                .enumerate()
                .filter(|(index, _)| {
                    !omits_own_regions && operation.region_role(*index) == Some(RegionRole::Computation)
                })
                .flat_map(move |(_, region)| {
                    region.emitted_regions(target_platform, self.lowering_rules(), CallTraversal::Enter)
                })
        };

        // The intrinsic operation effects alone would miss state carried by regions, while effect scans alone
        // would miss a pure pass-through or capture of a reference type. The corresponding program checks are
        // `ProgramLoweringAnalysisExtension::contains_unresolved_state` and `contains_unresolved_references`.
        if operation.effects().classes().contains(EffectClass::OrderedState)
            || computation_regions().any(|region| {
                region.atoms().iter().any(|atom| atom.r#type().is_reference())
                    || region.instructions().iter().any(|instruction| {
                        let effects = instruction.operation().effects();
                        effects.classes().contains(EffectClass::OrderedState) || effects.has_reference_effects()
                    })
            })
        {
            return Err(ProgramError::UnsupportedOperation {
                message: format!(
                    "`{}` carries reference state that XLA eager execution cannot lower; \
                     discharge references before lowering",
                    operation.name(),
                ),
            });
        }

        // A call takes its placement decision, which states where the call runs, which inputs it admits and where
        // they move, whether its inputs commit its outputs, and whether its devices were chosen by this process
        // alone (refer to `CallEagerExtension::eager_decision`). Nothing below derives any of these facts again
        // for a call.
        let decision = match &operation {
            Operation::Call(call) => Some(
                call.eager_decision(self, inputs, regions.region(0)?)
                    .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?,
            ),
            _ => None,
        };
        let inputs = decision.as_ref().map_or(inputs, EagerCallDecision::inputs);
        let has_regions = regions.region_count() > 0;

        let mut array_inputs = inputs
            .iter()
            .filter_map(|input| match input {
                Value::Array(array) => Some(array.clone()),
                Value::Dimension(_) | Value::Reference(_) => None,
            })
            .collect::<Vec<_>>();

        // Lowering passes the session constants of the lowered regions to the compiled program as hidden inputs,
        // which the arrays of `session_constants` supply. They are collected from the regions of this application and
        // not from a cached program, because a cached program may have been built from other handles of the same
        // arrays. Cache the metadata on each region. The dispatch key keeps storage-free identities so the cache
        // cannot extend the lifetime of arrays captured by a function.
        let dispatch_regions = regions
            .regions()
            .map(|region| {
                let Ok(artifact) = region.transform::<DispatchRegion, _, Infallible>((), |region, ()| {
                    let mut seen = HashSet::new();
                    let mut constants = Vec::<RetainedArray>::new();
                    for region in region.computation_regions() {
                        for atom in region.atoms() {
                            if let Some(Constant::Session(constant)) = atom.as_constant()
                                && seen.insert(constant.identity())
                            {
                                constants.push(constant.clone());
                            }
                        }
                    }
                    let has_constants = region
                        .contains_atom_in_closure(|atom| matches!(atom.as_constant(), Some(Constant::Session(_))));
                    let key = if has_constants {
                        let program = region.to_program();
                        let regions = program
                            .regions()
                            .iter()
                            .map(|region| {
                                let atoms = region
                                    .atoms()
                                    .iter()
                                    .map(|atom| match atom {
                                        Atom::Constant(Constant::Session(constant)) => {
                                            Atom::Constant(Constant::Session(constant.without_storage()))
                                        }
                                        atom => atom.clone(),
                                    })
                                    .collect();
                                Region::new(
                                    atoms,
                                    region.input_ids().to_vec(),
                                    region.output_ids().to_vec(),
                                    region.instructions().to_vec(),
                                )
                            })
                            .collect();

                        // Equal constants preserve every invariant that the region satisfied.
                        let program = FlatProgram::<Session>::new(
                            program.input_structure().clone(),
                            program.output_structure().clone(),
                            regions,
                            program.entry(),
                        )
                        .unwrap();

                        program.entry_region_ref().key()
                    } else {
                        region.key()
                    };
                    Ok(TransformArtifact::new(Vec::new(), DispatchRegion { key, constants: constants.into() }))
                });
                artifact.metadata().clone()
            })
            .collect::<Vec<_>>();
        let session_constants = dispatch_regions
            .iter()
            .enumerate()
            .filter(|(index, _)| operation.region_role(*index) == Some(RegionRole::Computation))
            .flat_map(|(_, region)| region.constants.iter().cloned())
            .collect::<Vec<_>>();

        // The arrays that the regions of an operation own and use take part in its placement like array inputs do
        // (refer to `OwnedSessionConstantsAnalysis`), as JAX evaluates the equations of a `lax.cond` or of a
        // `checkpoint` body with the constants that they use as inputs. A constant that only dead instructions use
        // is not used.
        // A constant of the callee of a call nested in a region belongs to that call, which never runs where the
        // arrays that its callee closes over are nor commits its outputs because of them (refer to
        // `CallEagerExtension::eager_decision`), and neither do the arrays that the callee of this application closes
        // over if it is a call, so execution places all of them on the devices of the application (refer to
        // `placed_constant`). A zero-iteration scan or a composite replaced on this platform contributes no arrays
        // from its body. Eager dispatch uses the primal region's output types to make the same decision for the
        // operation being bound. Each region caches its own constants per platform. Reference admission above already
        // queried the platform and determined whether lowering omits the operation's regions.
        let captures = if is_call || omits_own_regions {
            Vec::new()
        } else {
            let mut owned = regions
                .regions()
                .enumerate()
                .filter(|(index, _)| operation.region_role(*index) == Some(RegionRole::Computation))
                .map(|(_, region)| {
                    let Ok(artifact) = region.transform::<OwnedSessionConstantsAnalysis, _, Infallible>(
                        target_platform.map(str::to_owned),
                        |region, target_platform| {
                            let has_session_constants = region.computation_regions().any(|region| {
                                region
                                    .atoms()
                                    .iter()
                                    .any(|atom| matches!(atom.as_constant(), Some(Constant::Session(_))))
                            });

                            let constants = if has_session_constants {
                                let program = region.to_program();
                                let pruned =
                                    program.clone().into_pruned().and_then(|program| program.into_simplified());

                                // Use the original program if either transform fails so the analysis sees its captures.
                                let entry = pruned.as_ref().unwrap_or(&program).entry_region_ref();
                                let target_platform = target_platform.as_deref();
                                let regions =
                                    entry.emitted_regions(target_platform, self.lowering_rules(), CallTraversal::Skip);
                                Arc::from(
                                    ProgramSessionConstants::from_regions(
                                        regions,
                                        RegionReadAnalysis::new(target_platform, self.lowering_rules()),
                                    )
                                    .into_inputs(),
                                )
                            } else {
                                Arc::from([])
                            };
                            Ok(TransformArtifact::new(Vec::new(), constants))
                        },
                    );
                    artifact.metadata().clone()
                })
                .filter(|constants| !constants.is_empty());
            match (owned.next(), owned.next()) {
                (None, _) => Vec::new(),
                (Some(constants), None) => constants.to_vec(),
                (Some(first), Some(second)) => {
                    let mut seen = HashSet::new();
                    let mut captures = Vec::new();
                    for constants in [first, second].into_iter().chain(owned) {
                        for constant in constants.iter() {
                            if seen.insert(constant.identity().clone()) {
                                captures.push(constant.clone());
                            }
                        }
                    }
                    captures
                }
            }
        };

        // An operation with regions whose regions request placements onto devices names those devices, as a compiled
        // function that names devices does (refer to `RegionPlacementRequestsExtension::requested_mesh`), so without
        // committed inputs it runs on them. Committed inputs decide the mesh instead, and the compilation of the
        // program rejects a region that places a value onto other devices. An operation without regions, which is the
        // common case, pays for the first test alone, and one whose regions request no devices behaves as if they
        // requested none. Only the regions that lowering emits for the platform of this session request anything
        // (refer to `RegionPlacementRequests::requests`), so an operation whose regions lowering omits requests nothing.
        // The devices that each attached region requests depend on that region and on the platform alone, so they are
        // derived once for each region and retained with it (refer to `RequestedPlacementMesh`), and repeated
        // applications only look them up and merge them.
        let requested_mesh = if has_regions
            && !is_call
            && !omits_own_regions
            && !array_inputs.iter().any(Array::is_committed)
            && !captures.iter().any(RetainedArray::is_committed)
        {
            let mut requested = None;
            for (_, region) in regions
                .regions()
                .enumerate()
                .filter(|(index, _)| operation.region_role(*index) == Some(RegionRole::Computation))
            {
                region
                    .transform::<RequestedPlacementMesh, _, Error>(target_platform.map(str::to_owned), |region, _| {
                        let requested =
                            RegionPlacementRequests::for_lowering(region, target_platform, self.lowering_rules())
                                .requested_mesh()?;
                        Ok(TransformArtifact::new(Vec::new(), requested))
                    })
                    .and_then(|artifact| match artifact.metadata() {
                        Some((mesh, operation)) => {
                            merge_requested_placement(&mut requested, Cow::Owned(mesh.clone()), operation)
                        }
                        None => Ok(()),
                    })
                    .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?;
            }
            requested.map(|(mesh, _)| mesh.into_owned())
        } else {
            None
        };

        // A request of a region that names devices names them for every process, also when a committed input selects
        // the devices of the operation instead (e.g., a value committed in place in its memory whose regions place it
        // onto the device where it already is), so that a later transfer of the outputs to another process is planned
        // as a shared transfer (refer to `Self::assigns_placement_locally`). The requests are retained with each region
        // (refer to `RegionPlacementRequests::requests`), so this costs a look-up for each region and nothing without
        // regions.
        let named = requested_mesh.is_some()
            || (has_regions
                && !is_call
                && !omits_own_regions
                && regions
                    .regions()
                    .enumerate()
                    .filter(|(index, _)| operation.region_role(*index) == Some(RegionRole::Computation))
                    .any(|(_, region)| {
                        RegionPlacementRequests::for_lowering(region, target_platform, self.lowering_rules())
                            .requests()
                            .iter()
                            .any(|(request, _)| matches!(request, RequestedPlacement::Devices(_)))
                    }));

        // A named mesh that the user gave this handle places the operations that do not name their own devices, as
        // `jax.set_mesh` does (refer to `Self::with_device_mesh`). Operations that are decided on the host only read
        // their inputs, a placement and a `shard_map` name their own devices like a call does, and operations without
        // array inputs or captures are placed on the mesh of this handle already. Handles without a mesh that the user
        // chose pay for the first test alone. The inputs that are committed elsewhere are rejected here, before
        // anything moves, and the uncommitted ones move onto the mesh below, unless a committed input, which is on its
        // devices then, decides where they move. A default device that the user gave this handle (refer to
        // `Self::with_default_device`) places the same operations when none of their inputs is committed, as
        // `jax.default_device` does, by moving their uncommitted inputs onto it, and it neither commits their outputs
        // nor rejects anything.
        let placing_mesh = match self.default_mesh.mesh() {
            Some(mesh)
                if self.default_mesh.is_explicit()
                    && !is_call
                    && !named
                    && (!array_inputs.is_empty() || !captures.is_empty())
                    && !matches!(
                        operation,
                        Operation::Array(ArrayOperation::Place(_))
                            | Operation::ShardMap(_)
                            | Operation::DimensionSize(_)
                            | Operation::DimensionFromScalar(_)
                    )
                    && !matches!(&operation, Operation::Cast(cast) if matches!(cast.output_type(), Type::Dimension(_))) =>
            {
                Some(mesh)
            }
            _ => None,
        };
        let session_mesh = placing_mesh.filter(|mesh| mesh.logical_mesh().is_named());
        let default_device_target = placing_mesh.filter(|_| {
            self.default_device_mesh().is_some()
                && !array_inputs.iter().any(Array::is_committed)
                && !captures.iter().any(RetainedArray::is_committed)
        });

        // An input on the devices of the session mesh `mesh` over another named mesh `other` is rejected when either
        // mesh has an explicit axis, as `jax.set_mesh` rejects an input whose mesh differs from the mesh of the
        // context unless neither has one. Meshes without explicit axes carry no sharding in types, so the operation
        // runs over the mesh of the input then, and an input over the anonymous mesh of the device of a session mesh
        // of one device names no mesh and is kept. This one rule applies to committed inputs before anything moves and
        // to uncommitted inputs where they are after the move.
        let is_explicit =
            |logical_mesh: &LogicalMesh| logical_mesh.axes().iter().any(|axis| axis.r#type() == MeshAxisType::Explicit);
        let names_another_mesh = |mesh: &DeviceMesh, other: &DeviceMesh| {
            other.logical_mesh().is_named()
                && other.logical_mesh() != mesh.logical_mesh()
                && (is_explicit(other.logical_mesh()) || is_explicit(mesh.logical_mesh()))
        };
        let session_target = match session_mesh {
            Some(mesh) => {
                let shares_devices =
                    |other: &DeviceMesh| std::ptr::eq(other, mesh) || other.devices() == mesh.devices();
                let incompatible = |label: String, other: &DeviceMesh| ProgramError::InvalidArgument {
                    message: format!(
                        "received incompatible devices for eager XLA execution: {} is committed to devices [{}] \
                         but the session mesh is on devices [{}]",
                        label,
                        other.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
                        mesh.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
                    ),
                };

                let incompatible_mesh = |label: String, other: &DeviceMesh| ProgramError::InvalidArgument {
                    message: format!(
                        "received incompatible meshes for eager XLA execution: {} is committed to the mesh `{}` \
                         but the session mesh is `{}`",
                        label,
                        other.logical_mesh(),
                        mesh.logical_mesh(),
                    ),
                };

                for (index, input) in array_inputs.iter().enumerate() {
                    if input.is_committed() && !shares_devices(input.mesh()) {
                        return Err(incompatible(format!("input #{index}"), input.mesh()));
                    }
                    if input.is_committed() && names_another_mesh(mesh, input.mesh()) {
                        return Err(incompatible_mesh(format!("input #{index}"), input.mesh()));
                    }
                }

                for (index, capture) in captures.iter().enumerate() {
                    if capture.is_committed() && !shares_devices(capture.mesh()) {
                        return Err(incompatible(format!("captured array #{index}"), capture.mesh()));
                    }
                    if capture.is_committed() && names_another_mesh(mesh, capture.mesh()) {
                        return Err(incompatible_mesh(format!("captured array #{index}"), capture.mesh()));
                    }
                }

                let committed =
                    array_inputs.iter().any(Array::is_committed) || captures.iter().any(RetainedArray::is_committed);
                (!committed).then_some(mesh)
            }
            None => None,
        };

        // The regions of the operation were traced for the types that they declare for the inputs that they receive,
        // so an uncommitted input that a region receives with a type over another logical mesh than the one that the
        // regions request, or than the mesh of this handle that it moves onto, cannot be moved there, because the move
        // changes its type. A region that declares the input without a sharding receives it wherever it moves. This
        // includes inputs on the anonymous mesh of one device and any inputs whose relocatable types the handle uses
        // when it reports that values follow the computation (refer to `CapturePlacementContext for Session`).
        if let Some(target) = requested_mesh.as_ref().or(session_target).or(default_device_target) {
            for (region_index, region) in regions.regions().enumerate() {
                if operation.region_role(region_index) != Some(RegionRole::Computation) {
                    continue;
                }
                let region_input_types = region.input_types();
                for (region_input, region_input_type) in region_input_types.iter().enumerate() {
                    if let InputRegionProvenance::Input { index } =
                        operation.input_region_provenance(region_index, region_input)
                        && let Some(Value::Array(array)) = inputs.get(index)
                        && !array.is_committed()
                        && let Type::Array(region_input_type) = region_input_type
                        && let Some(declared) = region_input_type.sharding()
                        && declared.mesh() != target.logical_mesh()
                    {
                        let message = match requested_mesh {
                            Some(_) => format!(
                                "the regions of an eager `{}` request the mesh `{}`, but its uncommitted input #{} is \
                                 over the mesh `{}`, for whose type the regions were traced; place the input on the \
                                 mesh `{}` before the operation, or place the value onto a device in the regions",
                                operation.name(),
                                target.logical_mesh(),
                                index,
                                array.sharding().mesh(),
                                target.logical_mesh(),
                            ),
                            None => format!(
                                "the uncommitted input #{} of an eager `{}` is over the mesh `{}`, for whose type its \
                                 regions were traced, and cannot move onto the session mesh `{}`; place the input on \
                                 the session mesh before the operation",
                                index,
                                operation.name(),
                                array.sharding().mesh(),
                                target.logical_mesh(),
                            ),
                        };
                        return Err(ProgramError::InvalidArgument { message });
                    }
                }
            }
        }

        // Uncommitted inputs follow committed inputs and captures, so they are moved to the mesh of those before
        // anything observes their placement. Everything that follows, including type inference, the eager dispatch
        // cache key, and the mesh that `Self::device_mesh_for` selects, sees the inputs after the move. The decision
        // of a call has moved its inputs already.
        let moved_array_inputs = if is_call {
            None
        } else {
            let target = requested_mesh.as_ref().or(session_target).or(default_device_target);
            self.place_uncommitted_inputs(array_inputs.as_slice(), captures.as_slice(), target)?
        };

        // An uncommitted input that cannot move onto the mesh of this handle (refer to
        // `Self::place_uncommitted_inputs`) is rejected like an input committed elsewhere, rather than run where it is.
        // So is an uncommitted input or captured array that stays over another named mesh that the rule above does not
        // admit (e.g., one that is split along an axis of another mesh on the same devices), which would otherwise
        // commit the output to that mesh. An uncommitted input whose type records nothing beyond replication, whatever
        // logical mesh that replication names, follows the computation instead, by the one rule of relocatable values
        // (refer to `Array::relocatable_input_type`), as an uncommitted input moves onto `mesh` replicated and
        // execution places a captured array on the mesh of its program (e.g., a capture uploaded replicated over
        // another named mesh of the same device), so that operations without regions, region inputs, and captures
        // agree, as under `jax.set_mesh`. An input that cannot move leaves every input where it is, so nothing of
        // the operation has been submitted when either is rejected.
        if let Some(mesh) = session_mesh {
            let placed = moved_array_inputs.as_deref().unwrap_or(array_inputs.as_slice());
            if let Some(target) = session_target
                && let Some((index, input)) =
                    placed.iter().enumerate().find(|(_, input)| input.mesh().devices() != target.devices())
            {
                return Err(ProgramError::InvalidArgument {
                    message: format!(
                        "received incompatible devices for eager XLA execution: uncommitted input #{} on devices [{}] \
                         cannot move onto the session mesh on devices [{}]",
                        index,
                        input.mesh().devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
                        target.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
                    ),
                });
            }

            let incompatible_mesh = |label: String, other: &DeviceMesh| ProgramError::InvalidArgument {
                message: format!(
                    "received incompatible meshes for eager XLA execution: uncommitted {} over the mesh `{}` \
                     cannot move onto the session mesh `{}`",
                    label,
                    other.logical_mesh(),
                    mesh.logical_mesh(),
                ),
            };

            let stays_over_another_mesh = |other: &DeviceMesh, r#type: &ArrayType| {
                names_another_mesh(mesh, other) && r#type.sharding().is_some() && r#type.captured_type().is_none()
            };

            for (index, input) in placed.iter().enumerate() {
                if !input.is_committed() && stays_over_another_mesh(input.mesh(), &input.r#type()) {
                    return Err(incompatible_mesh(format!("input #{index}"), input.mesh()));
                }
            }

            for (index, capture) in captures.iter().enumerate() {
                if !capture.is_committed() && stays_over_another_mesh(capture.mesh(), &capture.r#type()) {
                    return Err(incompatible_mesh(format!("captured array #{index}"), capture.mesh()));
                }
            }
        }

        // Devices that the mesh of this handle selected are named for every process, as the devices that a region
        // requests are.
        let named = named || session_mesh.is_some();

        // What selected the devices decides whether this process alone chose them (refer to
        // `Self::assigns_placement_locally`), so this is decided before the moved inputs replace the original ones.
        let locally_assigned = match &decision {
            Some(decision) => decision.locally_assigned(),
            None => self.assigns_placement_locally(&array_inputs, &captures, named, moved_array_inputs.is_some()),
        };

        let moved_inputs = if let Some(moved_array_inputs) = moved_array_inputs {
            // Placement returns one replacement for each array in `inputs`, in order. Splitting at those slots
            // gives one run of non-array inputs before each replacement and one trailing run.
            check_count!("input", moved_array_inputs, array_inputs.len(), ProgramError);
            let mut moved_inputs = Vec::with_capacity(inputs.len());
            let mut non_array_inputs = inputs.split(|input| matches!(input, Value::Array(_)));
            for (preceding_inputs, array) in
                non_array_inputs.by_ref().take(moved_array_inputs.len()).zip(&moved_array_inputs)
            {
                moved_inputs.extend_from_slice(preceding_inputs);
                moved_inputs.push(Value::Array(array.clone()));
            }
            moved_inputs.extend(non_array_inputs.flatten().cloned());
            array_inputs = moved_array_inputs;
            Some(moved_inputs)
        } else {
            None
        };

        let inputs = moved_inputs.as_deref().unwrap_or(inputs);

        // These operations are decided on the host and return without compiling a program. `Context::bind` has already
        // rejected attached regions for the operations that declare no region slots, which includes all of them. Every
        // other operation falls through to the compiled path below.
        match &operation {
            Operation::Dimension(operation) => {
                let inputs = inputs
                    .iter()
                    .map(|input| {
                        <Value as ValueProjection<DimensionType>>::projected(input)
                            .map(|dimension| dimension.value().clone())
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let outputs = EagerContext::<DimensionValue, DimensionOperation<DimensionValue>>::new().bind(
                    operation.clone(),
                    Vec::new(),
                    inputs.as_slice(),
                )?;
                return Ok(outputs
                    .into_iter()
                    .map(|output| Value::Dimension(Dimension::new(output, self.clone())))
                    .collect());
            }
            Operation::DimensionSize(operation) => {
                check_count!("input", inputs, 1, ProgramError);
                operation.infer_output_types(&[inputs[0].r#type().into_owned()], &[])?;
                let array = <Value as ValueProjection<ArrayType>>::projected(&inputs[0])?;
                let extent = array.dimension_size(operation.axis())?;
                let value = DimensionValue::new(operation.output_type().clone(), extent)?;
                return Ok(vec![Value::Dimension(Dimension::new(value, self.with_derived_mesh(array)))]);
            }
            Operation::DimensionFromScalar(operation) => {
                check_count!("input", inputs, 1, ProgramError);
                operation.infer_output_types(&[inputs[0].r#type().into_owned()], &[])?;
                let array = <Value as ValueProjection<ArrayType>>::projected(&inputs[0])?;
                let value = array.to_dimension(operation.output_type().to_variable())?;
                return Ok(vec![Value::Dimension(Dimension::new(value, self.with_derived_mesh(array)))]);
            }
            Operation::DimensionToScalar(_) => {
                check_count!("input", inputs, 1, ProgramError);
                let dimension = <Value as ValueProjection<DimensionType>>::projected(&inputs[0])?;
                let extent = i64::try_from(dimension.value().extent()).unwrap();
                let output =
                    Array::from_host_buffer(self, ArrayType::scalar(DataType::I64), None, None, extent.to_ne_bytes())
                        .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?;
                return Ok(vec![Value::Array(output)]);
            }
            Operation::Compare(operation) if let [Value::Dimension(left), Value::Dimension(right)] = inputs => {
                // Both extents are concrete, so the predicate is decided on the host by the comparison of first-class
                // dimensions, which proves it from their types and extents, instead of compiling a program for each
                // pair of extents. Only the Boolean output is materialized in this session.
                let output =
                    Compare::<ArrayIrValue<CoreArray>>::compare(left.value(), right.value(), operation.direction())?;
                let output = Concretizable::<bool>::concretize(&output)?;
                let output =
                    Array::from_host_buffer(self, ArrayType::scalar(DataType::Boolean), None, None, [u8::from(output)])
                        .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?;
                return Ok(vec![Value::Array(output)]);
            }
            Operation::Array(ArrayOperation::Constant(operation))
                if cfg!(target_endian = "little") && operation.value().r#type().data_type() != DataType::Token =>
            {
                // Core arrays store little-endian element encodings and PJRT reads native ones, so the two only
                // coincide on little-endian targets. The other targets take the compiled path, whose lowering converts
                // between them, and so do token literals, which that lowering rejects. Also, a literal is host data
                // already, so it is uploaded like any other host buffer. Embedding it in a compiled program instead
                // would compile and retain one program for every distinct literal (e.g., for every value that `Fill`
                // is given).
                check_count!("input", inputs, 0, ProgramError);
                operation.infer_output_types(&[], &[])?;
                let literal = operation.value();
                let r#type = literal.r#type().into_owned();

                // The upload takes dense row-major bytes, which is how a literal without a layout is stored.
                let bytes = match r#type.layout() {
                    Some(_) => Cow::Owned(decode_logical_bytes(&r#type, literal.storage_bytes())?),
                    None => Cow::Borrowed(literal.storage_bytes()),
                };

                // The upload commits the literal when this handle has a mesh, and a literal whose sharding lays it out
                // over more than one device is committed to them like any other eager result.
                let output = Array::from_host_buffer(self, r#type, None, None, bytes)
                    .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?;
                return Ok(vec![Value::Array(output)]);
            }
            Operation::Array(ArrayOperation::Place(operation)) => {
                // A placement may move the input between meshes, which requires eager host dispatch. It uses the
                // same admission and completion rules as the member placement capability.
                check_count!("input", inputs, 1, ProgramError);
                let array = <Value as ValueProjection<ArrayType>>::into_projected(inputs[0].clone())?;
                return place_operation_bindings(vec![(self.clone(), array, operation.clone())])
                    .map(|outputs| outputs.into_iter().map(Value::Array).collect());
            }
            Operation::Cast(operation) if matches!(operation.output_type(), Type::Dimension(_)) => {
                // `Context::bind` rejects attached regions. Validate the original declaration before observing
                // every array witness producer, because the host dimension has no buffer that could retain those
                // dependencies. Eager values have exact types, so interpreted inference proves the relationship
                // or rejects it and never leaves a check to a backend.
                let values = inputs.iter().cloned().map(Value::into_array_ir_value).collect::<Vec<_>>();
                let input_types = values.iter().map(|value| value.r#type().into_owned()).collect::<Vec<_>>();
                let (_, interpreted) = Type::infer_cast_output_type(operation, &input_types)?;
                if interpreted.is_none() {
                    return Err(ProgramError::Concretization {
                        message: format!(
                            "`{}` cannot check symbolic type relationships during interpretation; \
                             bind the operation through its context",
                            operation.name(),
                        ),
                    });
                }
                self.validate_input_placement(&array_inputs, &captures)?;
                for input in &array_inputs {
                    input
                        .block_until_ready()
                        .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?;
                }
                return Ok(vec![Value::from_array_ir_value(values[0].clone(), self)]);
            }
            _ => {}
        }

        // A composite call whose concrete inputs refine the types that its primal region was traced over (e.g., a named
        // call staged in a bounded-dynamic program) replays its primal region, exactly as the interpretation rule of
        // composites does, because that region describes the call at its traced types rather than at the exact types
        // of its inputs. Calls at their traced types compile as one program, so backend implementations of named
        // composites (e.g., fused kernels) still apply to them. A named call that explicitly requests a backend
        // implementation reports that it cannot use it instead of silently replaying its body, and a named call
        // that requires an implementation that is unavailable for it reports the error of its rule.
        if operation.name() == COMPOSITE_OPERATION_NAME
            && let Some(primal) = regions.regions().next()
            && primal
                .interface()
                .input_types()
                .iter()
                .zip(inputs)
                .any(|(declared, input)| *declared != *input.r#type())
        {
            if let Some(key) = operation.composite_key() {
                let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();

                // A session whose target cannot be queried cannot compile the call either, so the failure is reported
                // here instead of silently selecting the portable body.
                let target =
                    self.target().map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?;
                let target_platform = Some(target.platform_name());
                let replacement = self.lowering_rules().named_composite_replacement(
                    key,
                    input_types.as_slice(),
                    primal.interface().output_types(),
                    target_platform,
                );
                match replacement {
                    Ok(CompositeReplacement::None | CompositeReplacement::Optional) => {}
                    Ok(CompositeReplacement::Required) => {
                        return Err(ProgramError::UnsupportedOperation {
                            message: format!(
                                "eager execution cannot use the backend implementation that `{}` requests, because it \
                                 replays the body of a call whose inputs refine the types at which it was staged; \
                                 execute the compiled program instead",
                                key.name(),
                            ),
                        });
                    }
                    Err(error) => return Err(ProgramError::UnsupportedOperation { message: error.to_string() }),
                }
            }

            return primal.interpret_in_context(self, inputs.to_vec());
        }

        // Applications go through the session's eager dispatch cache, which maps the operation, its attached
        // regions, and its inputs directly to a compiled program, so a repeated application skips program construction,
        // lowering, and compilation key construction and only revalidates its input placement. Hits are looked up
        // through a borrowed query, and the owned key is only built on a miss.
        let region_keys = dispatch_regions.into_iter().map(|region| region.key).collect::<Vec<_>>();

        // An ordinary operation runs on the mesh of its first array input. If that mesh is anonymous, an input
        // that names explicit axes on the same devices supplies the logical mesh for lowering. Without array inputs,
        // a committed capture decides where it runs. An operation whose regions request devices runs on those devices.
        // A call whose callee names devices or that has no array inputs runs on the mesh of its decision. Other calls
        // use the first array input the callee reads after the decision has placed the inputs.
        let call_mesh = match (&operation, &decision) {
            (Operation::Call(call), Some(decision)) if call.mesh().is_some() || array_inputs.is_empty() => {
                Some(decision.mesh())
            }
            (Operation::Call(_), Some(decision)) if let Some(unread) = decision.unread_captures() => Some(
                inputs
                    .iter()
                    .enumerate()
                    .find_map(|(index, input)| match input {
                        Value::Array(array) if unread.get(index) != Some(&true) => Some(array.mesh()),
                        _ => None,
                    })
                    .unwrap_or(decision.mesh()),
            ),
            _ => None,
        };
        let input_mesh = call_mesh.or(requested_mesh.as_ref()).or_else(|| {
            array_inputs
                .first()
                .map(|first| {
                    let mesh = first.mesh();
                    if !is_call && !mesh.logical_mesh().is_named() {
                        for input in &array_inputs[1..] {
                            let other = input.mesh();
                            if other.devices() == mesh.devices() && is_explicit(other.logical_mesh()) {
                                return other;
                            }
                        }
                    }
                    mesh
                })
                .or_else(|| captures.iter().find(|capture| capture.is_committed()).map(RetainedArray::mesh))
        });
        let query = EagerDispatchQuery::new(
            &operation,
            region_keys.as_slice(),
            inputs,
            // This is the mesh that the program runs on when it does not have to fall back to the mesh that
            // `Self::device_mesh_for` derives from the devices of the client, and it must stay in agreement with the
            // mesh that a miss selects below. The fallbacks depend only on the operation and the client, which the key
            // already covers, and leaving them out keeps cache hits free of device queries.
            input_mesh.or(self.default_mesh.mesh()),
        );

        let compiled = match self.state.eager_dispatch_cache.get(&query as &dyn EagerDispatchKeyView) {
            Some(compiled) => {
                // The decision of a call has admitted its inputs already.
                if !is_call {
                    self.validate_input_placement(array_inputs.as_slice(), captures.as_slice())?;
                }
                compiled
            }
            None => {
                // The query borrows `region_keys`, so the key takes them only after its last use of the query.
                let key_inputs = (0..inputs.len()).map(|index| query.input(index).into_owned()).collect();
                let key_mesh = query.mesh().cloned();
                let key = EagerDispatchKey::new(operation.clone(), region_keys.into(), key_inputs, key_mesh);
                let entry = self
                    .state
                    .eager_dispatch_cache
                    .try_entry(key)
                    .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?;
                match entry {
                    SpecializationCacheEntry::Occupied(compiled) => {
                        // The decision of a call has admitted its inputs already.
                        if !is_call {
                            self.validate_input_placement(array_inputs.as_slice(), captures.as_slice())?;
                        }
                        compiled
                    }
                    SpecializationCacheEntry::Vacant(producer) => {
                        // This application has not been compiled before. Build a program with a single instruction
                        // for it, attaching the provided region bodies to that instruction. The type rule of a call
                        // decides which inputs it accepts, and the program then runs its callee at the input types
                        // of the callee, as an execution of the callee does for every input that it accepts.
                        let region_input_types = vec![None; regions.region_count()];
                        let callee_input_types = match regions.regions().next() {
                            Some(callee) if is_call => {
                                let interface = callee.interface();
                                let input_types =
                                    inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
                                operation.infer_output_types(&input_types, std::slice::from_ref(interface))?;
                                Some(interface.input_types().to_vec())
                            }
                            _ => None,
                        };

                        // Inputs are placed as their runtime arrays are, including over the auto mesh axes that
                        // types never record. The inputs of a call are instead placed as an execution of its callee
                        // places them, which `CallEagerExtension::eager_input_placement` decides for every array input
                        // (e.g., a call that a program transform created leaves the residuals that the transform added
                        // where they are, rather than gathering them to the placement of their traced types). Either
                        // way the call returns what that execution returns. A capture that the callee never reads has
                        // no input to place (refer to `EagerCallDecision::unread_captures`).
                        let unread_captures = decision.as_ref().and_then(EagerCallDecision::unread_captures);
                        let is_unread = |index: usize| unread_captures.is_some_and(|unread| unread[index]);
                        let input_placements = match (&operation, &callee_input_types) {
                            (Operation::Call(call), Some(declared)) => Some(
                                inputs
                                    .iter()
                                    .zip(declared)
                                    .enumerate()
                                    .filter_map(|(index, (input, declared))| match input {
                                        Value::Array(_) if is_unread(index) => Some(None),
                                        Value::Array(array) => Some(call.eager_input_placement(index, array, declared)),
                                        Value::Dimension(_) | Value::Reference(_) => None,
                                    })
                                    .collect::<Arc<[_]>>(),
                            ),
                            _ if array_inputs.iter().any(|array| array.sharding().references_auto_axis()) => {
                                Some(array_inputs.iter().map(|array| Some(array.sharding().clone())).collect())
                            }
                            _ => None,
                        };

                        // An input override is the placement with which an input arrives, including a pending
                        // reduction over auto mesh axes that it states, which an executable keeps for an input
                        // sharding and drops for a runtime placement, because no runtime value of a program carries one
                        // (refer to `receivable_input_sharding`). The executable of a call whose callee has input
                        // overrides therefore declares every input as a direct execution of its callee does: an input
                        // with an override at that override, and every other input at its eager placement, or as its
                        // declared type places it (refer to `CallOperation::declared_input_sharding`), which the
                        // admission of the call has made free of such reductions (refer to
                        // `CallEagerExtension::eager_decision`).
                        let input_shardings = match (&operation, &callee_input_types, &input_placements, input_mesh) {
                            (Operation::Call(call), Some(declared), Some(placements), Some(mesh))
                                if (0..inputs.len()).any(|index| call.input_sharding(index).is_some()) =>
                            {
                                let declared = inputs
                                    .iter()
                                    .zip(declared)
                                    .filter_map(|(input, declared)| match (input, declared) {
                                        (Value::Array(_), Type::Array(declared)) => Some(Ok(declared)),
                                        (Value::Array(_), _) => Some(Err(ProgramError::MalformedProgram(
                                            "a call receives an array for a callee input that is not an array"
                                                .to_string(),
                                        ))),
                                        _ => None,
                                    })
                                    .collect::<Result<Vec<_>, _>>()?;
                                Some(
                                    placements
                                        .iter()
                                        .zip(declared)
                                        .map(|(placement, declared)| match placement {
                                            Some(placement) => placement.clone(),
                                            None => {
                                                CallOperation::declared_input_sharding(declared, mesh.logical_mesh())
                                            }
                                        })
                                        .collect::<Vec<_>>(),
                                )
                            }
                            _ => None,
                        };

                        // The output overrides of the callee of a call, which the options of the program take below.
                        let output_overrides = match (&operation, regions.regions().next()) {
                            (Operation::Call(call), Some(callee)) if is_call => {
                                (0..callee.interface().output_types().len())
                                    .map(|index| call.output_sharding(index).cloned())
                                    .collect::<Vec<_>>()
                            }
                            _ => Vec::new(),
                        };

                        let builder = Rc::new(RefCell::new(ProgramBuilder::<Constant, Operation>::new()));
                        let region_ids = regions.import_into(&builder, &region_input_types)?;
                        let output_atoms = {
                            let mut builder = builder.borrow_mut();

                            // Array inputs become inputs of the program, with their physical types and shardings, or
                            // with the input types of the callee of a call. Dimension inputs are baked in as constants
                            // instead, which is why their extents are part of the dispatch key. Eager dimension values
                            // have static types, which define no identities, so equal dimension inputs share one
                            // constant instruction.
                            let mut dimension_atoms = HashMap::new();
                            let input_atoms = inputs
                                .iter()
                                .enumerate()
                                .map(|(index, input)| match input {
                                    Value::Array(array) => {
                                        let r#type =
                                            match callee_input_types.as_ref().and_then(|types| types.get(index)) {
                                                Some(declared) => declared.clone(),
                                                None => Type::Array(array.r#type().into_owned()),
                                            };
                                        Ok(builder.add_input(r#type))
                                    }
                                    Value::Dimension(dimension) => {
                                        let dimension = dimension.value();
                                        if let Some(&atom) = dimension_atoms.get(dimension) {
                                            return Ok(atom);
                                        }
                                        let operation =
                                            DimensionOperation::Constant(ConstantOperation::new(dimension.clone()));
                                        let atom = builder.add_instruction(
                                            Operation::Dimension(operation),
                                            Vec::new(),
                                            Vec::new(),
                                            None,
                                        )?[0];
                                        dimension_atoms.insert(dimension, atom);
                                        Ok(atom)
                                    }
                                    Value::Reference(_) => {
                                        unreachable!("reference inputs are rejected before the dispatch cache lookup")
                                    }
                                })
                                .collect::<Result<Vec<_>, ProgramError>>()?;
                            builder.add_instruction(operation, region_ids, input_atoms, None)?.to_vec()
                        };

                        // Adding the instruction has inferred the output types, so type errors are reported before
                        // placement errors. The decision of a call has admitted its inputs already.
                        if !is_call {
                            self.validate_input_placement(array_inputs.as_slice(), captures.as_slice())?;
                        }
                        let builder =
                            Rc::try_unwrap(builder).map_err(|_| ProgramError::EscapedProgramBuilder)?.into_inner();

                        // An output that is a dimension with a static type is already known, so it is recorded as a
                        // host value and left out of the program. Every other output is an array that the compiled
                        // program returns.
                        let outputs = output_atoms
                            .iter()
                            .map(|atom| -> Result<_, ProgramError> {
                                Ok(match builder.atoms()[atom.index()].r#type().as_ref() {
                                    Type::Dimension(r#type) if let Some(extent) = r#type.extent() => {
                                        EagerDispatchOutput::Dimension(
                                            DimensionValue::constant(extent).map_err(TypeError::from)?,
                                        )
                                    }
                                    _ => EagerDispatchOutput::Array,
                                })
                            })
                            .collect::<Result<Arc<[_]>, _>>()?;
                        let array_output_atoms = output_atoms
                            .into_iter()
                            .zip(outputs.iter())
                            .filter_map(|(atom, output)| matches!(output, EagerDispatchOutput::Array).then_some(atom))
                            .collect::<Vec<_>>();
                        let output_count = array_output_atoms.len();
                        let program: FlatProgram<Session> = builder.build(
                            array_output_atoms,
                            vec![Placeholder; array_inputs.len()],
                            vec![Placeholder; output_count],
                        )?;

                        // The mesh is derived after the program is built, so that an operation without array inputs
                        // can fall back to the logical mesh of its inferred output shardings.
                        let output_types = program
                            .output_types()
                            .iter()
                            .map(<&ArrayType>::try_from)
                            .map(|result| result.cloned())
                            .collect::<Result<Vec<_>, _>>()?;
                        let logical_mesh =
                            output_types.iter().find_map(|r#type| r#type.sharding().map(|sharding| sharding.mesh()));
                        let mesh = match input_mesh {
                            Some(mesh) => mesh.clone(),
                            None => self.device_mesh_for(&[], logical_mesh)?,
                        };
                        let options = match (input_shardings, input_placements) {
                            (Some(input_shardings), _) => {
                                Options::new(mesh.clone()).with_input_shardings(input_shardings)
                            }
                            (None, Some(input_placements)) => {
                                Options::new(mesh.clone()).with_input_placements(input_placements)
                            }
                            (None, None) => Options::new(mesh.clone()),
                        };

                        // The program of a call returns each output as an execution of the callee returns it, so the
                        // output overrides of the callee are the output overrides of the program, which would otherwise
                        // place its outputs as its own exit places them (e.g., completing a pending sum over an auto
                        // mesh axis that an override states, which no type records). A direct execution and this
                        // program then return the same runtime placement. A callee states overrides for all of its
                        // outputs or for none of them, and the outputs without arrays leave the program.
                        let output_shardings = output_overrides
                            .iter()
                            .any(Option::is_some)
                            .then(|| {
                                outputs
                                    .iter()
                                    .zip(output_overrides)
                                    .filter(|(output, _)| matches!(output, EagerDispatchOutput::Array))
                                    .map(|(_, sharding)| sharding)
                                    .collect::<Option<Vec<_>>>()
                            })
                            .flatten();
                        let options = match output_shardings {
                            Some(output_shardings) => options.with_output_shardings(output_shardings),
                            None => options,
                        };

                        // A capture that the callee of a call never reads has no input in an executable of the
                        // callee, so it has none in the program of the call either, which would otherwise require its
                        // buffers for passing it on (refer to `EagerCallDecision::unread_captures`). The inputs of
                        // the program are the array inputs of the application, in order.
                        let options = match unread_captures {
                            Some(_) => options.with_unread_inputs(
                                inputs
                                    .iter()
                                    .enumerate()
                                    .filter(|(_, input)| matches!(input, Value::Array(_)))
                                    .map(|(index, _)| is_unread(index))
                                    .collect(),
                            ),
                            None => options,
                        };

                        let (program, constants) =
                            self.prepare_eager_program(&program, &options, &session_constants)?;
                        producer.insert(EagerDispatchEntry { program, constants: constants.into(), mesh, outputs })
                    }
                }
            }
        };

        // Execution produces outputs that belong to this session, so chained eager operations and transforms over them
        // keep executing in the same session and effect scope. Arrays of session constants precede the inputs. The
        // outputs are committed when the mesh was chosen on purpose, when an array that this application captures is
        // committed, as JAX commits the output of an eager operation on a committed array, or when the program runs on
        // more than one device (refer to `Array::commit_if`). Capture order and cache hits preserve that commitment.
        // An operation with regions also commits its outputs when a region requests a placement (refer to
        // `ProgramInvocationMetadata::committed_outputs`), as an execution of a compiled function commits them and as
        // JAX commits the output of a `lax.cond` whose branches place their values. The outputs of a call are committed
        // exactly as its decision states (refer to `CallEagerExtension::eager_decision`), so that neither the mesh of
        // this session nor a capture commits them. The commitment of the outputs of an operation without regions
        // follows its inputs alone, even when the operation is itself a placement request (e.g., a sharding
        // constraint).
        let mut logical_inputs = compiled
            .constants
            .iter()
            .map(|&slot| {
                let constant = session_constants.get(slot).ok_or_else(|| {
                    ProgramError::MalformedProgram(format!("eager application holds no session constant #{slot}"))
                })?;
                let placed = placed_constant(self, constant, &compiled.mesh)
                    .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?;
                placed.as_ref().unwrap_or(constant).to_array(self)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let committed = match &decision {
            Some(decision) => decision.committed(),
            None => session_mesh.is_some() || self.commits_placement(&array_inputs, &captures),
        };

        logical_inputs.extend(array_inputs);

        let mut arrays = match &compiled.program {
            EagerDispatchProgram::Local(program) => self.execute_program(program, logical_inputs),
            EagerDispatchProgram::Remote(program) => program.execute(self, &logical_inputs),
        }
        .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })?
        .into_iter()
        .zip(compiled.program.committed_outputs());

        compiled
            .outputs
            .iter()
            .map(|output| match output {
                EagerDispatchOutput::Array => {
                    let (array, &commits_output) = arrays.next().ok_or_else(|| {
                        ProgramError::MalformedProgram(
                            "eager program returned fewer arrays than its outputs".to_string(),
                        )
                    })?;

                    let committed = committed || (!is_call && has_regions && commits_output);
                    Ok(Value::Array(array.commit_if(committed).with_locally_assigned(locally_assigned)))
                }
                EagerDispatchOutput::Dimension(value) => {
                    Ok(Value::Dimension(Dimension::new(value.clone(), self.clone())))
                }
            })
            .collect()
    }

    fn is_eager(&self) -> bool {
        // Every `Session` is backed by a PJRT client, so it executes every bound operation for real and its concrete
        // arrays support host readback through `Concretizable<bool>` and `WhilePredicate`. Strategies that fold
        // data-dependent work through values visible on the host (i.e., the eager data-dependent `while` rules
        // and the unrolling of concretizable `while` loops) therefore always apply.
        true
    }

    #[inline]
    fn provenance(&self) -> Provenance {
        // `Session` is a terminal execution domain. It dispatches each operation to its own compiled program instead
        // of recording instructions, so there is nothing to attach provenance to and scopes are a deliberate no-op.
        // Programs traced _over_ this session attach provenance through their own tracing contexts.
        Provenance::unknown()
    }

    #[inline]
    fn invoke_with_provenance_origin<R, F: FnOnce() -> R>(&self, origin: Provenance, function: F) -> R {
        let _ = origin;
        function()
    }

    #[inline]
    fn invoke_with_provenance_scope<R, F: FnOnce() -> R>(&self, scope: ProvenanceScope, function: F) -> R {
        let _ = scope;
        function()
    }
}

impl Zero<Value> for Session {
    fn zero(&self, r#type: &Type) -> Result<Value, ProgramError> {
        // Transform machinery over this session (e.g., the batching rules of nullary constant operations and the
        // accumulator seeding of recursive higher-order rules) synthesizes constants through the `Zero`, `One`, `Fill`,
        // and `Iota` leaves of the active context, which are driven by types alone. The bind below goes through the
        // eager dispatch cache like any other operation, so a program is compiled for the first zero of each type and
        // reused afterwards. Dynamic array zeros are intentionally not available through this capability, because it
        // receives only a type and they require explicit first-class extent inputs.
        let mut outputs = self.bind(Operation::provide(ZeroOperation::new(r#type.clone()), &[])?, Vec::new(), &[])?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }
}

impl CoreConstant<Value, Constant> for Session {
    #[inline]
    fn constant(&self, value: Constant) -> Result<Value, ProgramError> {
        // Materialization delegates to `Context::lift` and therefore shares its semantics. An immediate dimension
        // extent materializes directly and a Boolean literal uploads a replicated scalar, while a `Constant::Captured`
        // payload carries only a type and no data and is always rejected outside a surrounding capture table. The
        // implementation exists because operation families that support interpretation and batching require a
        // `ryft_core::Constant` leaf on their contexts. Programs whose constants were compiled into capture
        // tables never take the captured path.
        self.lift(value)
    }
}

/// Resources that all handles of one [`Session`] share. Its caches and runtime instances are mutated through interior
/// mutability, while its configuration is immutable after construction.
struct SessionState {
    /// Client of the session, which lives for the rest of the process. It is either a client that the caller created
    /// or one of the clients that `ryft-xla` created.
    client: &'static Client<'static>,

    /// Compilation and execution target snapshot of [`Self::client`], read lazily and retained for the lifetime of the
    /// session, including a failed read.
    target: OnceLock<Result<Target, Error>>,

    /// Template of the options forwarded to [`Client::compile`], which every compilation of the session starts from.
    /// It is immutable because the eager dispatch cache does not key its entries on it.
    compilation_options: CompilationOptions,

    /// Compilation cache of the session, which [`Session::compilation_cache`] exposes. Cached artifacts contain no
    /// runtime execution association.
    compilation_cache: CompilationCache<'static, Session>,

    /// Compiled programs of eager operation applications, keyed ahead of program construction and lowering.
    /// Refer to the documentation of [`EagerDispatchKey`] for information on what the key captures.
    eager_dispatch_cache: SpecializationCache<EagerDispatchKey, EagerDispatchEntry>,

    /// Runtime extensions associated with the client, and ownership of launches borrowing their resources.
    runtimes: RuntimeRegistry,

    /// Pending work and synchronization failures shared by all handles of the session.
    work: SessionWorkTracker,

    /// Counts of the logical arrays created through the session, and descriptions of the live ones if the session
    /// tracks them. Array storage holds its own handle, which lets it update the counts when it is dropped.
    array_tracker: Arc<ArrayTracker>,

    /// Bounded workers that run the background host uploads of the session. They start lazily and exit once this state
    /// is dropped and their queued uploads have run.
    host_upload_workers: HostUploadWorkers,

    /// [`LoweringRule`]s that everything that the session lowers uses, which are the built-in rules unless
    /// [`SessionBuilder::named_composite_lowering_rule`] registered others.
    lowering_rules: LoweringRules,

    /// State of the comparison of the values that the processes of a run place onto a destination that they share.
    value_comparison: ValueComparisonState,

    /// Devices of other processes that the client does not list and that the session learned from its distributed
    /// runtime, sorted by identifier. It is non-empty exactly when the client has no native topology across the
    /// processes of the job.
    remote_devices: Box<[Device]>,

    /// Distributed runtime of the job that the session takes part in, if it was built with one.
    distributed_runtime: Option<DistributedRuntime>,
}

/// State of the comparison of the values that the processes of a run place onto a destination that all of them share,
/// which every handle of a [`Session`] shares. Refer to [`SessionBuilder::value_comparison`] for more information.
struct ValueComparisonState {
    /// Whether placements compare those values.
    enabled: bool,

    /// Participants and transport of value comparisons, discovered when a placement first needs them.
    participants: OnceLock<Option<ValueComparison>>,

    /// Number of comparisons of values across processes that placements of the session have submitted, which is the
    /// position of the next one in their sequence. Refer to [`Session::next_value_comparison`] for more information.
    count: AtomicU64,
}

/// Tracer shape used while staging XLA programs directly from types, which is the [`DomainTracer`] of a [`Session`].
pub type Tracer = DomainTracer<Session>;

/// Builder of [`Session`]s, which [`Session::builder`] returns and which is the one interface for configuring their
/// construction. [`Session::new`] is a shorthand for building a session without any configuration. A builder first
/// selects the PJRT [`Client`] of the session. By default, the session creates its own client for [`Platform::Auto`].
/// [`Self::platform`] requests a specific platform, [`Self::plugin`] uses a PJRT plugin that the Ryft XLA backend does
/// not know about, and [`Self::client_options`] configures the client that either of them creates. These clients live
/// for the rest of the process, and sessions that request the same plugin with equal client options share one client,
/// as the [`platforms`] module documents. [`Self::client`] instead supplies a client that the caller created. Each of
/// [`Self::platform`], [`Self::plugin`], and [`Self::client`] replaces the selection of the others. A process of a
/// distributed job adds [`Self::distributed_runtime`], which makes that client take part in the job and declares the
/// devices of the other processes. The remaining functions configure the resources that all handles of the session
/// share. The order in which a builder is configured does not matter otherwise.
///
/// # Example
///
/// ```no_run
/// # use ryft_core::DiskCache;
/// # use ryft_pjrt::{ClientOptions, CpuClientOptions};
/// # use ryft_xla::{Platform, Session};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // A session on the best available platform, whose compiled programs persist across processes.
/// let session = Session::builder().disk_cache(DiskCache::open("/tmp/ryft-cache")?).build()?;
///
/// // A session on a CPU client with four devices, e.g., for testing sharded programs.
/// let options = ClientOptions::CPU(CpuClientOptions { device_count: Some(4), ..Default::default() });
/// let session = Session::builder().platform(Platform::Cpu).client_options(options).build()?;
/// # Ok(())
/// # }
/// ```
pub struct SessionBuilder {
    /// Source of the [`Client`] of the session.
    client_source: ClientSource,

    /// Options of the [`Client`] that the Ryft XLA backend creates for the session, if the caller supplied any.
    client_options: Option<ClientOptions>,

    /// Distributed runtime of the job that the session takes part in, if any.
    /// Refer to [`Self::distributed_runtime`] for more information.
    distributed_runtime: Option<DistributedRuntime>,

    /// Template of the options that the session forwards to [`Client::compile`].
    compilation_options: CompilationOptions,

    /// Compilation cache of the session, before [`Self::disk_cache`] is applied to it.
    compilation_cache: CompilationCache<'static, Session>,

    /// Persistent tier that replaces the one of [`Self::compilation_cache`], if the caller requested one.
    disk_cache: Option<DiskCacheSource>,

    /// Maximum number of compiled operation applications that the eager dispatch cache of the session retains.
    eager_dispatch_cache_capacity: usize,

    /// Whether the session keeps descriptions of its live arrays for [`Session::live_arrays`] and
    /// [`Session::live_array_bytes_by_device`].
    live_array_tracking: bool,

    /// [`RuntimeExtensions`] of the session.
    runtime_extensions: RuntimeExtensions,

    /// [`PrintSink`] of the session, if the caller supplied one. Refer to [`Self::print_sink`] for more information.
    print_sink: Option<Arc<dyn PrintSink>>,

    /// [`LoweringRule`]s of the session. Refer to [`Self::named_composite_lowering_rule`] for more information.
    lowering_rules: LoweringRules,

    /// Whether placements of the session compare the values of the processes of a run.
    /// Refer to [`Self::value_comparison`] for more information.
    value_comparison: bool,

    /// Devices of other processes that the session declares beside the ones that it learns from
    /// [`Self::distributed_runtime`]. No public function sets them, so that the processes of a job cannot declare
    /// different devices. The tests of this crate declare them to stand for several processes without a job.
    remote_devices: Vec<Device>,
}

impl SessionBuilder {
    /// Requests a client that the Ryft XLA backend creates for `platform`. An explicit platform never falls back to
    /// another one, so building the session fails if `platform` is unavailable.
    #[inline]
    pub fn platform(mut self, platform: Platform) -> Self {
        self.client_source = ClientSource::Platform(platform);
        self
    }

    /// Requests a client that the Ryft XLA backend creates through `plugin`, for PJRT plugins that [`Platform`] does
    /// not name (e.g., one loaded with [`load_plugin`](ryft_pjrt::load_plugin)). The client is created with the options
    /// of [`Self::client_options`], or with the default [`ClientOptions`] if none are supplied.
    #[inline]
    pub fn plugin(mut self, plugin: Plugin) -> Self {
        self.client_source = ClientSource::Plugin(plugin);
        self
    }

    /// Supplies the options of the [`Client`] that the Ryft XLA backend creates for the session (e.g., the number of
    /// CPU devices, or the visible devices and the memory allocator of a GPU client) in place of the defaults of its
    /// platform. The options must fit the platform or plugin of the session, so they require an explicit one.
    #[inline]
    pub fn client_options(mut self, client_options: ClientOptions) -> Self {
        self.client_options = Some(client_options);
        self
    }

    /// Supplies a [`Client`] that the caller created, which must live for the rest of the process (e.g., a leaked
    /// client or one that is stored in a static) and which several sessions may share. This is the extension point
    /// for clients that the Ryft XLA backend cannot create (e.g., a client of a [`DistributedRuntime`], whose runtime
    /// must then live for the rest of the process as well).
    #[inline]
    pub fn client(mut self, client: &'static Client<'static>) -> Self {
        self.client_source = ClientSource::Client(client);
        self
    }

    /// Makes the session take part in the distributed job of `runtime`, which is what a process of such a job needs
    /// to configure beyond its platform. Every process of the job builds its session this way, with the same platform
    /// or plugin. This setting has three effects:
    ///
    ///   - **Client:** The client that the session creates for [`Self::platform`] or [`Self::plugin`] uses the
    ///     key-value store of `runtime`, which is what lets it take part in cross-host transfers and collectives.
    ///     It lives for the rest of the process, as does a handle of `runtime`, and sessions that request the same
    ///     runtime, plugin, and options share it. A platform is required, because [`Platform::Auto`] can select
    ///     different platforms on different processes.
    ///   - **Client Options:** The options of that client name the process of `runtime` and, where they have one, its
    ///     process count (refer to [`DistributedRuntime::new_client`]), so [`Self::client_options`] need not repeat
    ///     them and must not contradict them.
    ///   - **Devices:** When the client does not list a device of every process (e.g., a CPU client, which lists only
    ///     its own devices), every process publishes its devices through `runtime` and the session learns those of
    ///     the other processes (refer to [`Session::devices`]). This is the only way in which a session learns such
    ///     devices, so the processes of a job cannot disagree about them. Building the session then waits until every
    ///     other process has built its own, for the request timeout of `runtime`. Such a session has no native
    ///     topology across its processes, so it cannot compare their values (refer to [`Self::value_comparison`]).
    ///
    /// With [`Self::client`], the session uses the client of the caller, which must have been created through
    /// `runtime` for its process, and only the devices are taken from `runtime`. Sharing compiled programs between the
    /// processes remains a choice of [`Self::compilation_cache`], which takes the exchange of `runtime` (refer to
    /// [`DistributedRuntime::new_compilation_artifact_exchange`]).
    ///
    /// # Errors
    ///
    /// This function itself cannot fail, but it makes [`Self::build`] return
    /// [`SessionError::UnspecifiedDistributedPlatform`] without an explicit platform, plugin, or client, and
    /// [`Error::Pjrt`] if the client options contradict `runtime`, if the client reports another process than
    /// `runtime` has, or if another process does not publish its devices in time.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use ryft_xla::{DistributedRuntime, Error, Platform, Session};
    /// # fn build_session(process_count: usize, process_index: usize) -> Result<Session, Error> {
    /// let plugin = Platform::Cpu.plugin()?;
    /// let runtime = DistributedRuntime::initialize(&plugin, "10.0.0.1:24680", process_count, process_index)?;
    /// Session::builder().platform(Platform::Cpu).distributed_runtime(runtime).build()
    /// # }
    /// ```
    #[inline]
    pub fn distributed_runtime(mut self, runtime: DistributedRuntime) -> Self {
        self.distributed_runtime = Some(runtime);
        self
    }

    /// Supplies the template of the options that the session forwards to [`Client::compile`].
    /// Refer to [`Session::compilation_options`] for more information.
    #[inline]
    pub fn compilation_options(mut self, compilation_options: CompilationOptions) -> Self {
        self.compilation_options = compilation_options;
        self
    }

    /// Supplies the compilation cache of the session in place of the default one, which keeps up to its default
    /// number of compiled programs in memory. Refer to [`CompilationCache`] for information on its tiers, its
    /// artifact exchange, and its event reporting.
    #[inline]
    pub fn compilation_cache(mut self, compilation_cache: CompilationCache<'static, Session>) -> Self {
        self.compilation_cache = compilation_cache;
        self
    }

    /// Makes the compilation cache of the session also write through to `disk_cache`, with its size cap and write
    /// thresholds, so that later processes restart warm. This replaces the disk cache of a context that was supplied
    /// through [`Self::compilation_cache`].
    #[inline]
    pub fn disk_cache(mut self, disk_cache: DiskCache) -> Self {
        self.disk_cache = Some(DiskCacheSource::Explicit(disk_cache));
        self
    }

    /// Opts the session into the persistent [`DiskCache`] that the environment configures. Sessions never read the
    /// environment unless this function is called, so that a variable in the shell of a user cannot change how a
    /// program that did not ask for it compiles.
    ///
    /// When the session is built, it reads [`DiskCache::ENV_VAR`] (i.e., `RYFT_COMPILATION_CACHE_DIR`):
    ///
    ///   - If the variable is set, the compilation cache of the session also writes through to a disk cache in that
    ///     directory, exactly as if it had been passed to [`Self::disk_cache`]. The cache is capped when
    ///     [`DiskCache::MAX_BYTES_ENV_VAR`] is set as well.
    ///   - If the variable is not set, this function has no effect, and the cache stays as it is otherwise
    ///     configured (i.e., in memory only, unless [`Self::compilation_cache`] supplied a disk cache of its own).
    ///
    /// This function and [`Self::disk_cache`] replace each other, so the one that is called last applies.
    ///
    /// # Errors
    ///
    /// This function itself cannot fail, but it makes [`Self::build`] return [`Error::Io`] if the variable is set
    /// and its directory cannot be opened or the size cap is not a valid number of bytes.
    #[inline]
    pub fn disk_cache_from_env(mut self) -> Self {
        self.disk_cache = Some(DiskCacheSource::Environment);
        self
    }

    /// Sets the maximum number of compiled operation applications that the eager dispatch cache of the session retains,
    /// in place of its default of `4,096`. This cache maps eager operation applications directly to their compiled
    /// programs, in front of the compilation cache, whose own capacity is that of the session's [`CompilationCache`]
    /// (i.e., [`CompilationCache::with_capacity`], with a default of `8,192`). The two caches are bounded
    /// independently, like the corresponding caches of JAX, and a program stays alive for as long as
    /// either cache retains it.
    #[inline]
    pub fn eager_dispatch_cache_capacity(mut self, capacity: usize) -> Self {
        self.eager_dispatch_cache_capacity = capacity;
        self
    }

    /// Sets whether the session keeps a description of each of its live arrays, which [`Session::live_arrays`]
    /// then returns and [`Session::live_array_bytes_by_device`] totals. Tracking is disabled by default, in which
    /// case both functions return [`None`] and creating an array costs only the lock-free counting behind
    /// [`Session::array_statistics`]. An enabled session additionally takes a lock and allocates a small description
    /// whenever an array is created, and takes the lock again when the last clone of an array is dropped. Cloning and
    /// dropping other array handles stays free of bookkeeping either way. Enable tracking to find out which arrays
    /// hold device memory.
    #[inline]
    pub fn live_array_tracking(mut self, enabled: bool) -> Self {
        self.live_array_tracking = enabled;
        self
    }

    /// Sets the runtime extensions that programs of the session can use. A runtime extension is native support that
    /// a compiled program needs beyond what the PJRT plugin provides (e.g., the host callback behind `print` or the
    /// launcher of precompiled CUDA kernels), and `runtime_extensions` holds one [`RuntimeProvider`] for each
    /// extension that the session knows how to set up. Refer to [`RuntimeExtensions`] for more information.
    ///
    /// The default is [`RuntimeExtensions::new`], which contains the built-in providers. Call this function to
    /// add providers of your own to them, or to start from [`RuntimeExtensions::empty`] and choose every provider
    /// yourself. A program that needs an extension whose provider is missing fails to compile, load, or execute
    /// in the session with [`RuntimeError::MissingProvider`].
    ///
    /// Building the session sets up none of the extensions. The session sets each one up the first time that a
    /// program needs it and then keeps it for later programs, so a provider for an accelerator that is never used,
    /// never loads its drivers. Sessions that are built with the same `runtime_extensions` share the providers but
    /// each set up extensions of their own.
    #[inline]
    pub fn runtime_extensions(mut self, runtime_extensions: RuntimeExtensions) -> Self {
        self.runtime_extensions = runtime_extensions;
        self
    }

    /// Sets the [`PrintSink`] that receives the lines of the `print` operations that the session executes, in place
    /// of standard error, which is the default. Each session writes only to its own sink, so sessions that share a
    /// client, a configuration of [`Self::runtime_extensions`], or compiled programs never see each other's lines.
    ///
    /// The sink takes the place of whatever provider for `ryft.print` (i.e., [`PRINT_CUSTOM_CALL_TARGET`]) the
    /// session's [`RuntimeExtensions`] hold, including one that the caller installed, whether this function is called
    /// before or after [`Self::runtime_extensions`], and it is added to a configuration that has no such provider.
    /// When this function is called several times, the last sink applies. The session keeps the sink alive until its
    /// executions that print have completed, even if the caller drops their outputs. A session without a sink attaches
    /// nothing to its executions, so the default costs nothing.
    ///
    /// The sink receives the lines of the programs that declare the `ryft.print` runtime requirement, which every
    /// lowered `print` operation does, and a hand-written custom call must declare as well (refer to
    /// [`PRINT_CUSTOM_CALL_TARGET`]). The session passes the sink to the native handler through the execution context
    /// and the custom execute options of each execution, so on a platform whose plugin does not forward those options
    /// to FFI handlers, the lines go to standard error.
    ///
    /// # Example
    ///
    /// ```no_run
    /// # use ryft_xla::{Error, PrintCapture, Session};
    /// # fn run() -> Result<(), Error> {
    /// let prints = PrintCapture::new();
    /// let session = Session::builder().print_sink(prints.clone()).build()?;
    ///
    /// // Execute programs that print through `session`, and wait for them to complete.
    /// session.synchronize()?;
    /// for line in prints.take_lines() {
    ///     println!("{line}");
    /// }
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn print_sink<S: 'static + PrintSink>(mut self, sink: S) -> Self {
        self.print_sink = Some(Arc::new(sink));
        self
    }

    /// Registers `rule` as the [`LoweringRule`] that replaces the calls of the named composite whose definition
    /// is named `name` (i.e., [`CompositeKey::name`](ryft_core::CompositeKey::name)) in everything that the session
    /// lowers, in place of any rule that the session held for that named composite, including a built-in one. The rule
    /// replaces a call unless its [`LoweringRule::replacement`] returns [`CompositeReplacement::None`] for the key, the
    /// boundary, and the target platform of the call, and every such call runs its body. Compiled functions, eager
    /// operations, and the analyses that decide what they read and place all ask the same rule, so the body of a
    /// replaced call is never visited. A call for which the rule returns an error reports that error.
    #[inline]
    pub fn named_composite_lowering_rule<N: Into<String>, R: LoweringRule + 'static>(
        mut self,
        name: N,
        rule: R,
    ) -> Self {
        self.lowering_rules = self.lowering_rules.with_named_composite_rule(name.into(), Arc::new(rule));
        self
    }

    /// Sets whether the placements of the session check that the processes of a run place equal values onto a
    /// destination that all of them share, which is enabled by default. Every process uploads a host value, or places
    /// an array whose devices it chose on its own (e.g., one uploaded without a destination that names devices), onto
    /// its own devices of such a destination, so processes that pass different values would otherwise silently form an
    /// array that none of them holds. With the check, a call of [`Session::place`], [`Array::to_placement`], or
    /// [`Array::into_placement`] that places such values onto a mesh or sharding whose devices belong to exactly the
    /// processes known to the session compares their SHA-256 digests bit for bit with a compiled 64-byte maximum
    /// all-reduce. Each compared runtime array is read back on the calling thread. Host values are hashed from host
    /// memory. Different values, data types, or shapes produce a failed precondition on every process through the
    /// call or the readiness of its outputs.
    ///
    /// The all-reduce requires a common native PJRT device topology. The CPU plugin can enumerate only its local
    /// devices in a multi-process run, even when it uses a coordination service, so its session learns the devices
    /// of the other processes from its distributed runtime (refer to [`Self::distributed_runtime`]) and has no such
    /// topology. A placement that needs comparison on such a session returns
    /// [`SessionError::PlacementComparisonUnavailable`] before comparison readback or collective submission.
    /// Independent placements remain usable. Every participant must use the same comparison setting and make the
    /// same sequence of comparing calls (refer to [`Session::place`]). Runs of one process, destinations on a subset
    /// of the processes, device destinations, explicit host uploads, and traced values compare nothing. Disabling
    /// comparison leaves equality as an unchecked precondition.
    #[inline]
    pub fn value_comparison(mut self, enabled: bool) -> Self {
        self.value_comparison = enabled;
        self
    }

    /// Builds a [`Session`] with a fresh effect scope.
    ///
    /// # Errors
    ///
    /// Returns a [`SessionError`] if the requested platform is unavailable in this build or if client options were
    /// supplied for [`Platform::Auto`] or for a client that the caller created, [`Error::Pjrt`] if the plugin of the
    /// session cannot be loaded or initialized or its client cannot be created, [`Error::Io`] if the disk cache that
    /// the environment configures is invalid, and the errors of [`Self::distributed_runtime`] for a session of a
    /// distributed job, including [`ArrayError::DeviceProcessIndexMismatch`] if a device that another process
    /// published is one that the client lists for a different process. Building a session only from [`Self::client`]
    /// and resources that do not read the environment is infallible without a distributed runtime.
    pub fn build(self) -> Result<Session, Error> {
        let runtime = self.distributed_runtime;
        let client: &'static Client<'static> = match (self.client_source, self.client_options) {
            (ClientSource::Platform(platform), client_options) => match &runtime {
                None => platform.client(client_options)?,
                Some(_) if platform == Platform::Auto => {
                    return Err(SessionError::UnspecifiedDistributedPlatform.into());
                }
                Some(runtime) => {
                    let client_options = client_options.unwrap_or_else(|| platform.client_options());
                    client_for_plugin(&platform.plugin()?, client_options, Some(runtime))?
                }
            },
            (ClientSource::Plugin(plugin), client_options) => {
                client_for_plugin(&plugin, client_options.unwrap_or_default(), runtime.as_ref())?
            }
            (ClientSource::Client(client), None) => client,
            (ClientSource::Client(_), Some(_)) => {
                return Err(SessionError::InvalidClientOptions {
                    reason: "client options only configure a client that the session creates, but the session was \
                             given an existing client"
                        .to_string(),
                }
                .into());
            }
        };

        let compilation_cache = match self.disk_cache {
            None => self.compilation_cache,
            Some(DiskCacheSource::Explicit(disk_cache)) => self.compilation_cache.with_disk_cache(disk_cache),
            Some(DiskCacheSource::Environment) => self.compilation_cache.with_disk_cache_from_env()?,
        };

        // Keep the declared devices of the other processes sorted by identifier, with repeated declarations removed.
        // A device of this process is not remote, and a declared process must agree with the process that the client
        // lists for the device and with every other declaration of it. A client of a distributed runtime that does not
        // list the devices of the other processes learns them from the runtime, and the session declares them beside
        // the ones that the caller declared.
        let mut devices = self.remote_devices;
        if let Some(runtime) = &runtime {
            devices.extend(runtime.remote_devices(client)?);
        }

        let mut remote_devices = Vec::<Device>::with_capacity(devices.len());
        if !devices.is_empty() {
            let process_index = client.process_index()?;
            let listed_devices = client
                .devices()?
                .iter()
                .map(|device| Ok((device.id()?, device.process_index()?)))
                .collect::<Result<HashMap<_, _>, PjrtError>>()?;
            devices.sort_by_key(Device::id);
            for device in devices {
                if device.process_index() == process_index {
                    return Err(SessionError::LocalRemoteDevice { device, process_index }.into());
                }

                let listed = listed_devices.get(&device.id()).copied();
                let repeated = remote_devices.last().filter(|last| last.id() == device.id()).map(Device::process_index);
                if let Some(actual) = listed.or(repeated)
                    && actual != device.process_index()
                {
                    let (device_id, expected) = (device.id(), device.process_index());
                    return Err(ArrayError::DeviceProcessIndexMismatch { device_id, expected, actual }.into());
                }

                // A device that the client lists is part of its native topology, which a declaration never replaces.
                if listed.is_none() && repeated.is_none() {
                    remote_devices.push(device);
                }
            }
        }

        // The print runtime that carries the sink replaces the one of the configuration, which this builder owns, so
        // other sessions built from the same configuration keep theirs.
        let mut runtime_extensions = self.runtime_extensions;
        if let Some(sink) = self.print_sink {
            let provider = print_runtime_provider(Some(sink));
            runtime_extensions =
                if runtime_extensions.identifiers().any(|identifier| identifier == PRINT_CUSTOM_CALL_TARGET) {
                    runtime_extensions.with_replaced_provider(provider)?
                } else {
                    runtime_extensions.with_provider(provider)?
                };
        }

        Ok(Session {
            state: Arc::new(SessionState {
                client,
                target: OnceLock::new(),
                compilation_options: self.compilation_options,
                compilation_cache,
                eager_dispatch_cache: SpecializationCache::new(self.eager_dispatch_cache_capacity),
                runtimes: RuntimeRegistry::new(client, runtime_extensions),
                work: SessionWorkTracker::default(),
                array_tracker: Arc::new(ArrayTracker::new(self.live_array_tracking)),
                host_upload_workers: HostUploadWorkers::default(),
                lowering_rules: self.lowering_rules,
                value_comparison: ValueComparisonState {
                    enabled: self.value_comparison,
                    participants: OnceLock::new(),
                    count: AtomicU64::new(0),
                },
                remote_devices: remote_devices.into_boxed_slice(),
                distributed_runtime: runtime,
            }),
            default_mesh: DefaultMesh::None,
            effect_scope: Arc::new(EffectScope::default()),
        })
    }
}

/// Default device mesh of a [`Session`] handle together with how it was chosen, which decides how the mesh takes
/// part in eager placement.
#[derive(Clone)]
enum DefaultMesh {
    /// The handle has no default mesh.
    None,

    /// Mesh that the user gave through [`Session::with_device_mesh`]. Every process names it alike, including an
    /// anonymous mesh of one device, so it commits what is placed on it and can place eager inputs and outputs.
    Shared(DeviceMesh),

    /// Mesh of the default device that the user gave through [`Session::with_default_device`]. This process chose it
    /// on its own, so it can place eager inputs and outputs without committing them.
    Device(DeviceMesh),

    /// Fallback mesh of an internal handle (refer to [`Session::with_derived_mesh`]), which applies none of the
    /// placement rules of a mesh that the user chose.
    Internal {
        /// Mesh that the handle falls back to.
        mesh: DeviceMesh,

        /// Whether this process chose `mesh` on its own (i.e., whether it was derived from a locally assigned array).
        locally_assigned: bool,
    },
}

impl DefaultMesh {
    /// Returns the default [`DeviceMesh`], if there is one.
    #[inline]
    fn mesh(&self) -> Option<&DeviceMesh> {
        match self {
            Self::None => None,
            Self::Shared(mesh) | Self::Device(mesh) | Self::Internal { mesh, .. } => Some(mesh),
        }
    }

    /// Returns whether the user chose the mesh (i.e., through [`Session::with_device_mesh`] or
    /// [`Session::with_default_device`]), which lets it place eager inputs and outputs.
    #[inline]
    fn is_explicit(&self) -> bool {
        matches!(self, Self::Shared(_) | Self::Device(_))
    }

    /// Returns whether this process chose the mesh on its own, either through [`Session::with_default_device`]
    /// or by deriving it from a locally assigned array, rather than naming a mesh that every process shares.
    #[inline]
    fn is_locally_assigned(&self) -> bool {
        matches!(self, Self::Device(_) | Self::Internal { locally_assigned: true, .. })
    }
}

/// Key and session constants that [`Context::bind`] caches for an attached region. This type also identifies the
/// region's eager dispatch transform namespace.
#[derive(Clone, Debug, PartialEq)]
struct DispatchRegion {
    /// Key of the region in the eager dispatch cache, whose session constants keep no storage alive (refer to
    /// [`RetainedArray::without_storage`]).
    key: RegionKey<Constant, Operation>,

    /// Distinct session constants of the region and its emitted computation descendants, in the order in which
    /// lowering assigns their hidden inputs.
    constants: Arc<[RetainedArray]>,
}

impl Transform<Region<Constant, Operation>> for DispatchRegion {
    type Arguments = ();
    type Artifact = TransformArtifact<Constant, Operation, Self>;

    const DEFAULT_CACHE_CAPACITY: usize = 1;
}

/// [`Transform`] marker for the session constants that a region owns and uses on the platform named by its
/// arguments. The region cache holds the platform name as an owned [`String`].
struct OwnedSessionConstantsAnalysis;

impl Transform<Region<Constant, Operation>> for OwnedSessionConstantsAnalysis {
    type Arguments = Option<String>;
    type Artifact = TransformArtifact<Constant, Operation, Arc<[RetainedArray]>>;

    const DEFAULT_CACHE_CAPACITY: usize = 1;
}

/// Marker of the devices that the placement requests of one attached region and its computation
/// descendants name, together with the name of the operation that makes the first such request (refer to
/// `RegionPlacementRequestsExtension::requested_mesh`), for the target platform that its arguments name. They depend
/// on the contents of the region and on the platform alone, so eager dispatch derives them once for each region and
/// retains them with it, and an application of an operation with regions looks them up rather than walking its
/// regions.
struct RequestedPlacementMesh;

impl Transform<Region<Constant, Operation>> for RequestedPlacementMesh {
    type Arguments = Option<String>;
    type Artifact = TransformArtifact<Constant, Operation, Option<(DeviceMesh, &'static str)>>;

    const DEFAULT_CACHE_CAPACITY: usize = 1;
}

/// Import path of [`ImportingContext`] through which a trace whose capture table holds constants rather
/// than runtime values (i.e., one whose [`CapturingContext::Capture`] is [`Constant`], such as the body of a
/// [`rematerialize`](ryft_core::rematerialize) or [`composite`](ryft_core::composite) call) imports runtime XLA
/// [`Value`]s. Arrays enter the trace as [`Constant::Session`] handles, which retain them for as long as a handle
/// exists and which are equal for one array and one declared type. Under [`CapturePlacement::FollowCall`] (refer to
/// [`CapturePlacementContext::capture_placement`]), an array is declared with the type with which the compiled function
/// receives it, as an explicit capture is. Dimensions enter as immediate [`Constant::Dimension`]s, and references are
/// rejected because their state cannot be shared with a trace that outlives the current transform.
pub struct ThroughSession;

impl ImportingContext<Session, ThroughSession> for TracingContext<Constant, Operation, Constant> {
    #[inline]
    fn import(&self, value: Value) -> Result<Self::Value, ProgramError> {
        self.lift(imported_constant(value, self.capture_placement())?)
    }
}

impl<C: CapturingContext<Capture = Constant>> ImportingContext<Session, ThroughSession> for NestedTracingContext<C>
where
    Self: Context<Constant = Constant> + CapturePlacementContext,
{
    #[inline]
    fn import(&self, value: Value) -> Result<Self::Value, ProgramError> {
        self.lift(imported_constant(value, self.capture_placement())?)
    }
}

impl ImportingContext<Session, ThroughSession> for NestedTracingContext<Session> {
    #[inline]
    fn import(&self, value: Value) -> Result<Self::Value, ProgramError> {
        // The regions of an eager operation (e.g., the branches of an eager `condition`) are traced in a context nested
        // directly in a session, which holds runtime values rather than a capture table, so an array that such a region
        // imports (e.g., a capture of a compiled function that the region calls) enters it as a session constant too.
        self.lift(imported_constant(value, self.capture_placement())?)
    }
}

/// How one output of an eager operation application is obtained after its compiled program has run. Most outputs
/// are arrays that the program returns. An output whose value is already known when the application is compiled is
/// recorded here instead, and it is handed back on every execution without being computed on a device.
#[derive(Clone)]
enum EagerDispatchOutput {
    /// Array that the compiled program returns.
    Array,

    /// First-class dimension with a static type. Eager dimensions are host values with exact types, so such an output
    /// (e.g., the batch extent that a batched loop threads through its carry) is rebuilt from its type on the host
    /// rather than returned by the compiled program, which can only return arrays.
    Dimension(DimensionValue),
}

/// Entry of a session's eager dispatch cache for one [`EagerDispatchKey`]. It holds everything that is needed to
/// execute an eager operation application again without rebuilding or lowering its program (i.e., the compiled
/// program, the retained arrays that it takes as hidden inputs, and how its outputs are assembled).
#[derive(Clone)]
struct EagerDispatchEntry {
    /// Program of the eager application for this process.
    program: EagerDispatchProgram,

    /// Positions, among the session constants of the regions of the application (refer to [`DispatchRegion`]), of
    /// the constants whose arrays, placed where the program receives them (refer to `placed_constant`), the compiled
    /// program receives as hidden inputs ahead of the array inputs of the application, in that order. Applications
    /// with equal keys have equal regions, so the same positions name their own constants, and the entry holds no
    /// constant at all (the constants in the key keep no storage either), so that the cache never keeps a captured
    /// array alive after the programs that hold it are released.
    constants: Arc<[usize]>,

    /// Device mesh that the compiled program runs on.
    mesh: DeviceMesh,

    /// Outputs of the application, in order. The compiled program returns the [`EagerDispatchOutput::Array`]
    /// outputs, in order.
    outputs: Arc<[EagerDispatchOutput]>,
}

/// Where a [`SessionBuilder`] gets the PJRT client of its session from, as selected by the last call of
/// [`SessionBuilder::platform`], [`SessionBuilder::plugin`], or [`SessionBuilder::client`]. The builder only
/// records the choice, and [`SessionBuilder::build`] creates or looks up the client.
enum ClientSource {
    /// Process-wide client that `ryft-xla` creates for a platform.
    Platform(Platform),

    /// Process-wide client that `ryft-xla` creates through a plugin that the caller loaded.
    Plugin(Plugin),

    /// Client that the caller created.
    Client(&'static Client<'static>),
}

/// Where a [`SessionBuilder`] gets the disk cache of its session from, as selected by the last call of
/// [`SessionBuilder::disk_cache`] or [`SessionBuilder::disk_cache_from_env`]. The choice is recorded rather than
/// resolved at once because the environment is only read by [`SessionBuilder::build`].
enum DiskCacheSource {
    /// Disk cache that the caller supplied.
    Explicit(DiskCache),

    /// Disk cache that the [`DiskCache::ENV_VAR`] environment variable configures, if it is set.
    Environment,
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Arc;
    use std::thread;
    use std::time::Instant;

    #[cfg(feature = "cuda-13")]
    use std::convert::Infallible;

    use half::{bf16, f16};
    use indoc::formatdoc;
    use num_complex::Complex;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        AbsOperation, Add, AddOperation, AndOperation, Array as CoreArray, ArrayOperation, ArrayReference,
        Atan2Operation, AttachedRegions, BatchAxis, BatchingError, CallOperation, CaptureReference, Cast,
        CastOperation, CompareOperation, ComparisonDirection, CompilationCacheDomain, CompositeJvpRule, CompositeKey,
        CompositeOperation, Condition, ConditionOperation, ConstantOperation, ConstrainSharding, CustomRuleDefinition,
        CustomRuleRegistration, DataType, DenseDifferentiableType, Device, DifferentiableType, Differentiate,
        DifferentiationError, Dimension as CoreDimension, DimensionAddOperation, DimensionBounds,
        DimensionDivOperation, DimensionError, DimensionFromScalarOperation, DimensionSizeOperation, DimensionToScalar,
        DimensionToScalarOperation, DimensionValue, DimensionVariable, DivOperation, DomainTracer,
        DynamicBroadcastOperation, DynamicReshapeOperation, Error as CoreError, Exp, Fill, Layout, LinearizationTracer,
        Memory, MeshAxisType, Mul, MulOperation, NamedComposite, Neg, NegOperation, NothingSavable, OneOperation,
        ParallelReduceOperation, Place, PlaceDispatch, PlaceOperation, Placeholder, Placement, PlacementRequest, Print,
        ProjectedContext, ProjectedValue, Reduce, ReductionKind, ReferenceNewOperation, ReferenceReadOperation,
        ReferenceType, RematerializeOperation, Reshape, ResidualPolicyReference, Round, ScanOperation, ScanOptions,
        SelectOperation, Shape, ShardMapBoundary, ShardMapError, ShardMapOperation, ShardMapOptions, Sharding,
        ShardingDimension, ShardingError, Sin, StaticShape, StopGradient, SubOperation, TiledLayout,
        Tracer as CoreTracer, Typed, Value as CoreValue, WhileOperation, WhileOptions, ZeroOperation, batch,
        differentiate_at, i4, rematerialize, scan, shard_map, shard_map_along, shard_map_with_inferred_input_shardings,
        r#while,
    };
    use ryft_mlir::ValueRef;
    use ryft_pjrt::protos::Precision;
    use ryft_pjrt::{CpuClientOptions, ExecutionFence, load_cpu_plugin};

    #[cfg(feature = "cuda-13")]
    use ryft_core::{EffectClass, OneLike, ReferenceRead, ReferenceWrite};
    #[cfg(feature = "cuda-13")]
    use ryft_cuda::{
        CudaArtifactFormat, CudaKernelAbi, CudaKernelArtifact, CudaKernelLaunchDimensions, CudaKernelParameterType,
    };
    #[cfg(feature = "cuda-13")]
    use ryft_kernels::{KernelCompilationError, KernelCompiler, KernelDefinition, KernelSchedule, VerifiedKernel};
    #[cfg(feature = "cuda-13")]
    use ryft_pjrt::{GpuClientOptions, GpuMemoryAllocator, GpuPlatform};

    use crate::lowering::tests::test_manual_mesh;
    use crate::operations::composites::tests::SquareLoweringRule;
    use crate::sessions::effects::EffectCallbackGuard;
    use crate::sessions::runtimes::ORDERED_IO_RUNTIME_IDENTIFIER;
    use crate::tests::{
        assert_send_sync, cpu_client, device_mesh_2x2, execution_client, loopback_address, other_cpu_client,
        peer_devices, read_addressable_f32s, replicated_array, session_with_remote_devices, values_from_bytes,
        values_to_bytes,
    };
    use crate::{
        CompileTracer, CompiledFunction, CompiledFunctionDispatcher, Dimension, ExecutionError, FromPjrt,
        LoweringError, LoweringRuleContext, PlacementOptions, PrintCapture, Reference, compile, jit, stage,
    };

    #[cfg(feature = "cuda-13")]
    use crate::{CUDA_KERNEL_CUSTOM_CALL_TARGET, CudaKernelEmbedding, KernelCompilerBinding, Options, stage_kernel};

    use super::*;

    /// Runs a scalar body through eager rematerialization and reports its output placement and elements.
    fn bind_capture_test_body(
        session: &Session,
        body: FlatProgram<Session>,
        input: &Array,
    ) -> (Vec<Device>, bool, Vec<f32>) {
        let operation = RematerializeOperation::new(ResidualPolicyReference::new(NothingSavable));
        let outputs =
            session.bind(Operation::Rematerialize(operation), [body], &[Value::Array(input.clone())]).unwrap();
        assert_eq!(outputs.len(), 1);
        let output = program_array(&outputs[0]);
        let elements = output.copy_to_host().unwrap().elements::<f32>().unwrap();
        (output.mesh().devices().to_vec(), output.is_committed(), elements)
    }

    /// Declaration of the devices of other processes on a [`SessionBuilder`], for tests that stand for several
    /// processes of a job with clients that do not list each other and without a coordination service. Sessions
    /// outside of these tests learn such devices only from [`SessionBuilder::distributed_runtime`].
    pub(crate) trait DeclareRemoteDevices {
        /// Declares `devices` as the devices of the other processes, in place of any that were declared before.
        fn remote_devices<D: IntoIterator<Item = Device>>(self, devices: D) -> Self;
    }

    impl DeclareRemoteDevices for SessionBuilder {
        fn remote_devices<D: IntoIterator<Item = Device>>(mut self, devices: D) -> Self {
            self.remote_devices = devices.into_iter().collect();
            self
        }
    }

    /// Returns whether the session handles use the same effect scope.
    pub(crate) fn shares_effect_scope(first: &Session, second: &Session) -> bool {
        Arc::ptr_eq(&first.effect_scope, &second.effect_scope)
    }

    /// Builds a one-axis mesh from the client's addressable devices for domain tests.
    pub(crate) fn domain_mesh(client: &Client<'_>, axis: &str, axis_size: usize) -> DeviceMesh {
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new(axis, axis_size, MeshAxisType::Auto).unwrap()]).unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .into_iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        DeviceMesh::new(logical_mesh, devices).unwrap()
    }

    /// Creates a mesh of two devices with the axis interpretation required by the test.
    pub(crate) fn two_device_mesh(client: &Client<'_>, axis_type: MeshAxisType) -> DeviceMesh {
        let devices: Vec<Device> = client
            .addressable_devices()
            .unwrap()
            .iter()
            .take(2)
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect();
        DeviceMesh::new(LogicalMesh::new(vec![MeshAxis::new("x", 2, axis_type).unwrap()]).unwrap(), devices).unwrap()
    }

    /// Borrows the array carried by a test value, requiring the array variant.
    pub(crate) fn program_array(value: &Value) -> &Array {
        let Value::Array(array) = value else {
            panic!("expected an array IR value");
        };
        array
    }

    /// Constructs a rank-1 `f32` type replicated over `mesh`.
    pub(crate) fn replicated_vector_type(mesh: &DeviceMesh, size: usize) -> ArrayType {
        ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(size)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap()
    }

    /// Constructs a scalar of `data_type` replicated over `mesh`.
    pub(crate) fn replicated_scalar_type(mesh: &DeviceMesh, data_type: DataType) -> ArrayType {
        ArrayType::scalar(data_type)
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 0))
            .unwrap()
    }

    /// Uploads a replicated rank-1 `f32` test array.
    pub(crate) fn f32_vector(session: &Session, mesh: &DeviceMesh, values: &[f32]) -> Array {
        let r#type = replicated_vector_type(mesh, values.len());
        Array::from_host_buffer(session, r#type, mesh.clone(), None, values_to_bytes::<f32>(values).as_slice()).unwrap()
    }

    /// Uploads a vector using the session's default device.
    fn upload_derivative_vector(session: &Session, values: &[f32]) -> Array {
        Array::from_host_buffer(
            session,
            ArrayType::new_static(DataType::F32, [values.len()]),
            None,
            None,
            values_to_bytes(values),
        )
        .unwrap()
    }

    /// Returns the assignment and values of a single-device derivative result.
    fn observe_derivative_output(array: &Array) -> (Device, bool, Vec<f32>) {
        let [device] = array.mesh().devices() else { panic!("expected one device") };
        (*device, array.is_committed(), array.copy_to_host().unwrap().elements::<f32>().unwrap())
    }

    /// Creates a replicated placement on a named mesh of one device.
    fn derivative_singleton_placement(device: Device) -> Placement {
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("other", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh.clone(), vec![device]).unwrap();
        Placement::new(mesh, Sharding::replicated(logical_mesh, 1)).unwrap()
    }

    /// Uploads a replicated `f32` test scalar.
    pub(crate) fn f32_scalar(session: &Session, mesh: &DeviceMesh, value: f32) -> Array {
        let r#type = replicated_scalar_type(mesh, DataType::F32);
        Array::from_host_buffer(session, r#type, mesh.clone(), None, value.to_ne_bytes().as_slice()).unwrap()
    }

    /// Uploads a replicated rank-1 `f64` test array.
    pub(crate) fn f64_vector(session: &Session, mesh: &DeviceMesh, values: &[f64]) -> Array {
        let r#type = ArrayType::new(DataType::F64, Shape::new(vec![CoreDimension::Static(values.len())]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        Array::from_host_buffer(session, r#type, mesh.clone(), None, values_to_bytes::<f64>(values).as_slice()).unwrap()
    }

    /// Uploads a replicated rank-1 Boolean test array using one byte per element.
    pub(crate) fn boolean_vector(session: &Session, mesh: &DeviceMesh, values: &[bool]) -> Array {
        let r#type = ArrayType::new(DataType::Boolean, Shape::new(vec![CoreDimension::Static(values.len())]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let values = values.iter().copied().map(u8::from).collect::<Vec<_>>();
        Array::from_host_buffer(session, r#type, mesh.clone(), None, values.as_slice()).unwrap()
    }

    /// Uploads a replicated Boolean test scalar using one byte per element.
    pub(crate) fn boolean_scalar(session: &Session, mesh: &DeviceMesh, value: bool) -> Array {
        let r#type = replicated_scalar_type(mesh, DataType::Boolean);
        Array::from_host_buffer(session, r#type, mesh.clone(), None, [u8::from(value)]).unwrap()
    }

    /// Reads the first addressable shard of `array` as native-endian values of type `V`.
    pub(crate) fn read_first_shard<V: Copy>(client: &Client<'_>, array: &Array) -> Vec<V> {
        let device_id = client.addressable_devices().unwrap()[0].id().unwrap();
        let bytes = array
            .device_shard(device_id)
            .unwrap()
            .buffer()
            .unwrap()
            .copy_to_host(None)
            .unwrap()
            .r#await()
            .unwrap();
        values_from_bytes::<V>(bytes.as_slice())
    }

    /// Reads every device shard of `array` in mesh device order and concatenates their native-endian `f32` values.
    pub(crate) fn read_sharded_f32_array(array: &Array) -> Vec<f32> {
        let mut values = Vec::new();
        for device in array.mesh().devices() {
            let shard_bytes = array
                .device_shard(device.id())
                .unwrap()
                .buffer()
                .unwrap()
                .copy_to_host(None)
                .unwrap()
                .r#await()
                .unwrap();
            values.extend(values_from_bytes::<f32>(shard_bytes.as_slice()));
        }
        values
    }

    /// Reads the first addressable shard, interpreting each nonzero byte as `true`.
    pub(crate) fn read_booleans(client: &Client<'_>, array: &Array) -> Vec<bool> {
        read_first_shard::<u8>(client, array).into_iter().map(|value| value != 0).collect()
    }

    /// Adds the arrays in `captures` to `input` in a rematerialized function that captures them in that order, so that
    /// the eager application of the function refers to them as session constants of its region.
    fn add_captures(input: &Array, captures: &[Array]) -> Result<Array, ProgramError> {
        let function = rematerialize(|input: Tracer| {
            let captures = captures
                .iter()
                .map(|capture| {
                    ImportingContext::<Session, ThroughSession>::import(input.context(), Value::Array(capture.clone()))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut sum = ValueProjection::<ArrayType>::into_projected(input)?;
            for capture in captures {
                sum = sum.add(&ValueProjection::<ArrayType>::into_projected(capture)?)?;
            }
            Ok(sum.into_value())
        });
        Ok(ValueProjection::<ArrayType>::into_projected(function.call(Value::Array(input.clone()))?)?)
    }

    #[test]
    fn test_session_bind_places_only_the_session_constants_that_its_program_uses() {
        // An eager `rematerialize` on a value committed to CPU 1 that imports an array on CPU 0 that it does not use
        // before one that it uses places only the one that it uses, so its applications create as many arrays as those
        // without the dead import, and a dead import of an array of another client fails nothing.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [4]);
        let upload = |session: &Session| {
            Array::from_host_buffer(session, vector_type.clone(), None, None, values_to_bytes(&[1f32; 4])).unwrap()
        };
        let second = Device::from_pjrt(&client.addressable_devices().unwrap()[1]).unwrap();
        let input = upload(&session).place(&second, None).unwrap();
        let foreign = Session::builder().client(other_cpu_client(1)).build().unwrap();
        let mut created = Vec::new();
        for dead in [None, Some(upload(&session)), Some(upload(&foreign))] {
            let live = upload(&session);
            let function = rematerialize(|input: Tracer| {
                if let Some(dead) = &dead {
                    ImportingContext::<Session, ThroughSession>::import(input.context(), Value::Array(dead.clone()))?;
                }
                let live =
                    ImportingContext::<Session, ThroughSession>::import(input.context(), Value::Array(live.clone()))?;
                let input = ValueProjection::<ArrayType>::into_projected(input)?;
                Ok(input.add(&ValueProjection::<ArrayType>::into_projected(live)?)?.into_value())
            });
            let mut counts = Vec::new();
            for _ in 0..2 {
                let before = session.array_statistics().created_arrays;
                let output =
                    ValueProjection::<ArrayType>::into_projected(function.call(Value::Array(input.clone())).unwrap())
                        .unwrap();
                assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), [2.0; 4]);
                counts.push(session.array_statistics().created_arrays - before);
            }
            created.push(counts);
        }
        assert_eq!(created[1], created[0]);
        assert_eq!(created[2], created[0]);
    }

    #[test]
    fn test_session_error_display() {
        assert_eq!(
            SessionError::UnavailablePlatform { platform: Platform::Tpu, feature: "tpu" }.to_string(),
            "platform `tpu` is unavailable because `ryft-xla` was built without its `tpu` feature",
        );
        assert_eq!(
            SessionError::InvalidClientOptions { reason: "reason".to_string() }.to_string(),
            "invalid client options: reason",
        );
    }

    #[test]
    fn test_session_is_send_and_sync() {
        assert_send_sync::<Session>();
    }

    #[test]
    fn test_session_builder() {
        // A builder without any configuration builds what `Session::new` creates.
        let session: Session = Session::builder().build().unwrap();
        assert!(std::ptr::eq(session.client(), Session::new().unwrap().client()));
        assert_eq!(session.compilation_options(), &CompilationOptions::default());
        assert!(session.compilation_cache().disk_cache().is_none());
        assert_eq!(session.cached_program_count(), 0);
        assert!(matches!(session.device_mesh(), Err(Error::Session(SessionError::MissingMesh))));
    }

    #[test]
    fn test_session_builder_build_validates_declared_remote_devices() {
        // A declared device must belong to another process than the client, and to the process that the client lists
        // it for, or that an earlier declaration of the same device names. Repeated declarations of one device are
        // accepted, and a declared device that the client lists stays part of its native topology.
        let client = cpu_client(1);
        let local = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let build = |devices: Vec<Device>| {
            let session = Session::builder().client(client).remote_devices(devices).build();
            session.map(|session| session.devices().unwrap()).map_err(|error| error.to_string())
        };
        let remote = Device::new(local.id() + 1, local.process_index() + 1);
        assert_eq!(
            [
                build(vec![local]),
                build(vec![Device::new(local.id(), local.process_index() + 1)]),
                build(vec![remote, Device::new(remote.id(), remote.process_index() + 1)]),
                build(vec![remote, remote]),
            ],
            [
                Err(format!(
                    "device `{local}` was declared as a remote device, but it belongs to process {}, which is the \
                     process of this session; declare only the devices of other processes as remote",
                    local.process_index(),
                )),
                Err(format!(
                    "device {} reports process index {}, but expected {}",
                    local.id(),
                    local.process_index(),
                    local.process_index() + 1,
                )),
                Err(format!(
                    "device {} reports process index {}, but expected {}",
                    remote.id(),
                    remote.process_index(),
                    remote.process_index() + 1,
                )),
                Ok(vec![local, remote]),
            ],
        );
    }

    #[test]
    fn test_session_builder_distributed_runtime() {
        let plugin = load_cpu_plugin().unwrap();
        let runtime = DistributedRuntime::initialize(&plugin, &loopback_address(), 1, 0).unwrap();
        let options = |process_id| ClientOptions::CPU(CpuClientOptions { device_count: Some(1), process_id });
        let build = |builder: SessionBuilder, runtime: &DistributedRuntime| {
            builder.client_options(options(None)).distributed_runtime(runtime.clone()).build()
        };

        // The session creates its client through the key-value store of the runtime, with the process of the runtime,
        // and keeps the runtime. A client that lists every process leaves nothing to declare.
        let session = build(Session::builder().platform(Platform::Cpu), &runtime).unwrap();
        assert!(session.client().key_value_store().is_some());
        assert_eq!(session.client().process_index().unwrap(), 0);
        assert!(session.distributed_runtime().unwrap().is_same_runtime(&runtime));
        assert_eq!(session.remote_devices(), []);

        // Sessions share the client of one runtime, plugin, and options. A session of another runtime or without a
        // runtime gets a client of its own, also for equal options.
        let later = build(Session::builder().plugin(plugin.clone()), &runtime).unwrap();
        assert!(std::ptr::eq(later.client(), session.client()));
        let other_runtime = DistributedRuntime::initialize(&plugin, &loopback_address(), 1, 0).unwrap();
        let other = build(Session::builder().platform(Platform::Cpu), &other_runtime).unwrap();
        assert!(!std::ptr::eq(other.client(), session.client()));
        let local = Session::builder().platform(Platform::Cpu).client_options(options(Some(0))).build().unwrap();
        assert!(!std::ptr::eq(local.client(), session.client()));
        assert!(local.client().key_value_store().is_none());
        assert!(local.distributed_runtime().is_none());

        // A client of the caller that was created through the runtime is used as it is.
        let supplied = Session::builder().client(session.client()).distributed_runtime(runtime.clone()).build();
        assert!(std::ptr::eq(supplied.unwrap().client(), session.client()));

        // Without an explicit platform, the processes of a job could select different ones.
        assert!(matches!(
            Session::builder().distributed_runtime(runtime.clone()).build(),
            Err(Error::Session(SessionError::UnspecifiedDistributedPlatform)),
        ));

        // Client options that name another process, and a client that takes no part in the job, are rejected.
        let contradictory = Session::builder().platform(Platform::Cpu).client_options(options(Some(1)));
        assert!(matches!(
            contradictory.distributed_runtime(runtime.clone()).build(),
            Err(Error::Pjrt(PjrtError::InvalidArgument { message, .. }))
                if message == "client option `process_id` is 1, but its distributed runtime has 0",
        ));
        assert!(matches!(
            Session::builder().client(local.client()).distributed_runtime(runtime).build(),
            Err(Error::Pjrt(PjrtError::FailedPrecondition { message, .. }))
                if message == "client does not use the key-value store of its distributed runtime; create it with \
                               `DistributedRuntime::new_client`",
        ));
    }

    #[test]
    fn test_session_place_reports_the_local_nested_batch_item_error() {
        let client = cpu_client(1);
        let local = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let remote = Device::new(local.id() + 1, 1);
        let session = Session::builder().client(client).remote_devices([remote]).build().unwrap();
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh.clone(), vec![local, remote]).unwrap();
        let sharding = Sharding::new(logical_mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
        let target = Placement::new(mesh, sharding).unwrap();
        let input =
            Array::from_host_buffer(&session, ArrayType::new_static(DataType::U8, [2, 2, 3]), None, None, [1u8; 12])
                .unwrap();
        assert!(input.is_locally_assigned());
        let axis = BatchAxis::new(0);
        let result: Result<Array, BatchingError> = batch(
            |outer| {
                Ok(batch(
                    |item| session.place(item, PlacementOptions::to(target)).map_err(ProgramError::from),
                    outer,
                    axis,
                    axis,
                    None,
                )?)
            },
            input,
            axis,
            axis,
            None,
        );
        assert_eq!(
            result.unwrap_err(),
            BatchingError::Type(TypeError::invalid(
                "`place` target sharding splits dimension #0 with extent 3 into 2 shards, which do not divide it evenly",
            )),
        );
    }

    #[test]
    fn test_session_devices() {
        // A session lists the devices of its client and the devices of other processes that it declares, sorted by
        // process and identifier, as `jax.devices()` lists every device of a run, and only the devices of its client as
        // addressable, as `jax.local_devices()` does.
        let client = cpu_client(2);
        let local = client.addressable_devices().unwrap();
        let local = local.iter().map(|device| Device::from_pjrt(device).unwrap()).collect::<Vec<_>>();
        let session = Session::builder().client(client).build().unwrap();
        assert_eq!(
            (session.devices().unwrap(), session.addressable_devices().unwrap()),
            (local.clone(), local.clone())
        );
        let next_id = local.iter().map(Device::id).max().unwrap() + 1;
        let (first, second, third) =
            (Device::new(next_id, 2), Device::new(next_id + 1, 1), Device::new(next_id + 2, 1));
        let declared = session_with_remote_devices(client, [first, third, second]);
        let devices = [local.clone(), vec![second, third, first]].concat();
        assert_eq!((declared.devices().unwrap(), declared.addressable_devices().unwrap()), (devices, local));
    }

    #[test]
    fn test_session_new() {
        // Sessions that are created with the default configuration run on the process-wide client of the selected
        // platform, and they share nothing else.
        let session = Session::new().unwrap();
        let other = Session::new().unwrap();
        assert!(!session.target().unwrap().devices().is_empty());
        assert!(std::ptr::eq(session.client(), other.client()));
        assert!(!session.is_same_session(&other));
        assert!(!shares_effect_scope(&session, &other));
    }

    #[test]
    fn test_session_with_device_mesh() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let meshed = session.with_device_mesh(mesh.clone());
        assert_eq!(meshed.device_mesh().unwrap(), &mesh);
        assert!(meshed.is_same_session(&session));
        assert!(shares_effect_scope(&meshed, &session));

        // The handle that the mesh was added to is unaffected.
        assert!(matches!(session.device_mesh(), Err(Error::Session(SessionError::MissingMesh))));
    }

    #[test]
    fn test_session_with_default_device() {
        // Each row is a case that pinned JAX 0.12.0.1 runs within `jax.default_device(jax.devices()[2])` on four CPU
        // devices, where `u0` is uncommitted on the first device, `c0` is committed to it, and `c1` is committed to the
        // second device. The JAX results are in the comments.
        let client = cpu_client(4);
        let plain = Session::builder().client(client).build().unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let default = plain.with_default_device(devices[2]).unwrap();
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![devices[2]]).unwrap();
        assert_eq!(default.device_mesh().unwrap(), &mesh);
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let u0 = session_mesh_vector(&plain, &[1.0, 2.0]).with_session(&default).unwrap();
        let committed = |device: Device| {
            session_mesh_vector(&plain, &[1.0, 2.0])
                .place(&device, None)
                .unwrap()
                .with_session(&default)
                .unwrap()
        };
        let (c0, c1) = (committed(devices[0]), committed(devices[1]));
        let host = || CoreArray::vector(vec![1f32, 2.]).unwrap();
        let function: CompiledFunction<ArrayType, ArrayType> =
            compile(|x: CompileTracer| x.clone() + x, r#type.clone(), &default, Options::new(mesh.clone())).unwrap();
        let outcomes = vec![
            // `jax.device_put(np.array(..))` and `jnp.array(..)`: `[2] False`.
            session_mesh_facts::<Error>(Ok(session_mesh_vector(&default, &[1.0, 2.0]))),
            // `jnp.zeros(2)`: `[2] False`.
            session_mesh_value_facts(default.zero(&Type::Array(r#type.clone()))),
            // `u0 + u0`: `[2] False`, because uncommitted inputs move onto the default device.
            session_mesh_facts(u0.add(&u0)),
            // `c0 + c0`: `[0] True`, because a committed input is not moved.
            session_mesh_facts(c0.add(&c0)),
            // `u0 + c1`: `[1] True`, because uncommitted inputs follow the committed one.
            session_mesh_facts(u0.add(&c1)),
            // `jax.device_put(u0)` and `jax.device_put(c0)`: `[0] False` and `[0] True`.
            session_mesh_facts(default.place(u0.clone(), PlacementOptions::default())),
            session_mesh_facts(default.place(c0.clone(), PlacementOptions::default())),
            // `jax.device_put(u0, d[1])` and `jax.device_put(np.array(..), d[1])`: `[1] True`.
            session_mesh_facts(default.place(u0.clone(), PlacementOptions::to(devices[1]))),
            session_mesh_facts(default.place(host(), PlacementOptions::to(devices[1]))),
            // `jax.jit(lambda x: x + x)` at `u0` and at `c0`: `[2] False` and `[0] True`. The function is compiled for
            // the mesh of the default device, which each process chose for itself, so its output is locally assigned
            // like the output of the eager operation.
            session_mesh_facts(function.call(u0.clone())),
            session_mesh_facts(function.call(c0.clone())),
            // `jax.device_put(np.array(..))`: `[2] False`.
            session_mesh_facts(default.place(host(), PlacementOptions::default())),
        ];
        assert_eq!(
            outcomes,
            vec![
                session_mesh_outcome(&devices, &[2], false, true, &[1.0, 2.0]),
                session_mesh_outcome(&devices, &[2], false, true, &[0.0, 0.0]),
                session_mesh_outcome(&devices, &[2], false, true, &[2.0, 4.0]),
                session_mesh_outcome(&devices, &[0], true, false, &[2.0, 4.0]),
                session_mesh_outcome(&devices, &[1], true, false, &[2.0, 4.0]),
                session_mesh_outcome(&devices, &[0], false, true, &[1.0, 2.0]),
                session_mesh_outcome(&devices, &[0], true, false, &[1.0, 2.0]),
                session_mesh_outcome(&devices, &[1], true, false, &[1.0, 2.0]),
                session_mesh_outcome(&devices, &[1], true, false, &[1.0, 2.0]),
                session_mesh_outcome(&devices, &[2], false, true, &[2.0, 4.0]),
                session_mesh_outcome(&devices, &[0], true, false, &[2.0, 4.0]),
                session_mesh_outcome(&devices, &[2], false, true, &[1.0, 2.0]),
            ],
        );

        // The same anonymous mesh given through `Session::with_device_mesh` is a mesh that every process shares, so an
        // upload through that handle is committed to it and is not locally assigned (refer to
        // `test_session_with_default_device_is_process_local_while_a_mesh_of_one_device_is_shared`).
        let shared = plain.with_device_mesh(mesh.clone());
        assert_eq!(shared.default_device_mesh(), None);
        assert_eq!(default.default_device_mesh(), Some(&mesh));
        assert_eq!(
            session_mesh_facts::<Error>(Ok(session_mesh_vector(&shared, &[1.0, 2.0]))),
            session_mesh_outcome(&devices, &[2], true, false, &[1.0, 2.0]),
        );
    }

    #[test]
    fn test_session_with_default_device_is_process_local_while_a_mesh_of_one_device_is_shared() {
        // Two single-device clients stand for two processes, and both name the device of the first one. Through
        // `Session::with_device_mesh`, its anonymous mesh is a mesh that every process shares, so an upload without a
        // mesh, a constant, and an eager operation are committed to it and are not locally assigned on both processes,
        // while a host value that `Session::place` uploads without a destination goes to the own device of each process,
        // uncommitted and locally assigned, as `jax.device_put` keeps it on its default device under `jax.set_mesh`.
        // Through `Session::with_default_device`, the values of the owner stay uncommitted and locally assigned, and
        // the other process cannot make that device its default device. Before, both handles were a default device on
        // the owner and a shared mesh on the other process, which therefore planned later placements differently.
        let clients = [0, 1].map(|process| {
            let options = CpuClientOptions { device_count: Some(1), process_id: Some(process) };
            let client = load_cpu_plugin().unwrap().client(ClientOptions::CPU(options)).unwrap();
            let client: &'static Client<'static> = Box::leak(Box::new(client));
            client
        });
        let own_devices = clients.map(|client| Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap());
        let owner = own_devices[0];
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let facts =
            |array: &Array| (array.mesh().devices().to_vec(), array.is_committed(), array.is_locally_assigned());
        let observe = |handle: &Session| {
            let upload = session_mesh_vector(handle, &[1.0, 2.0]);
            let host = CoreArray::vector(vec![1f32, 2.]).unwrap();
            let placed = handle.place(host, PlacementOptions::default()).unwrap();
            let zero = handle.zero(&Type::Array(r#type.clone())).unwrap();
            let zero = program_array(&zero);
            let sum = upload.add(&upload).unwrap();
            assert_eq!(sum.sharding(), upload.sharding());
            assert_eq!(zero.sharding(), upload.sharding());
            assert_eq!(sum.r#type(), upload.r#type());
            assert_eq!(zero.r#type(), upload.r#type());
            let check = |array: &Array, expected: &[f32]| {
                array.block_until_ready().unwrap();
                let owns_device = handle.client().process_index().unwrap() == array.mesh().devices()[0].process_index();
                assert_eq!(array.addressable_shards().count(), usize::from(owns_device));
                if owns_device {
                    assert_eq!(read_first_shard::<f32>(handle.client(), array), expected);
                }
            };
            check(zero, &[0.0, 0.0]);
            check(&sum, &[2.0, 4.0]);
            (facts(&upload), facts(&placed), facts(zero), facts(&sum))
        };
        let outcomes = clients.map(|client| {
            let session = session_with_remote_devices(client, peer_devices(client, &clients));
            let shared = session.with_device_mesh(DeviceMesh::new(LogicalMesh::single_device(), vec![owner]).unwrap());
            let default = session.with_default_device(owner).map(|default| observe(&default));
            let shared_observation = observe(&shared);

            if client.process_index().unwrap() != owner.process_index() {
                assert_eq!(session.cached_program_count(), 0);
                // The cache hit represents a new computation with its own producer dependencies.
                let (event, promise) = client.event(()).unwrap();
                let input =
                    session_mesh_vector(&shared, &[1.0, 2.0]).with_execution_fence(ExecutionFence::new(vec![event]));
                let sum = input.add(&input).unwrap();
                let chained = sum.add(&sum).unwrap();
                assert_eq!(chained.addressable_shards().count(), 0);
                promise.set(Some(PjrtError::failed_precondition("remote input failed"))).unwrap();
                assert!(matches!(
                    chained.block_until_ready(),
                    Err(Error::Pjrt(PjrtError::FailedPrecondition { message, .. })) if message == "remote input failed",
                ));

                let undeclared = Session::builder()
                    .client(client)
                    .build()
                    .unwrap()
                    .with_device_mesh(shared.device_mesh().unwrap().clone());
                let error = undeclared.zero(&Type::Array(r#type.clone())).unwrap_err();
                assert!(matches!(error, ProgramError::Custom(_)));
                assert_eq!(
                    error.to_string(),
                    format!(
                        "device {} of process {} is not a device of the session; a session learns the devices of \
                         other processes that its PJRT client does not list from `SessionBuilder::distributed_runtime`",
                        owner.id(),
                        owner.process_index(),
                    ),
                );
            }

            (shared_observation, default.map_err(|error| error.to_string()))
        });
        let shared = |own: Device| {
            let computed = (vec![owner], true, false);
            (computed.clone(), (vec![own], false, true), computed.clone(), computed)
        };
        let local = (vec![owner], false, true);
        assert_eq!(
            outcomes,
            [
                (shared(own_devices[0]), Ok((local.clone(), local.clone(), local.clone(), local))),
                (
                    shared(own_devices[1]),
                    Err(format!(
                        "default device `{owner}` belongs to process 0, but this session runs in process 1 and its \
                         default device must be one of its own; use `Session::with_device_mesh` for a device of \
                         another process",
                    )),
                ),
            ],
        );

        // Each process makes its own device its default device. A function compiled for the mesh of that device runs
        // there on each process, on another device on each, so its output is locally assigned like the output of the
        // eager operation. Before, each process took the output of the call for an array that every process holds on
        // the same device, and planned a later placement of it across processes as a transfer between them.
        for (client, own) in clients.into_iter().zip(own_devices) {
            let default = Session::builder().client(client).build().unwrap().with_default_device(own).unwrap();
            let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![own]).unwrap();
            let upload = session_mesh_vector(&default, &[1.0, 2.0]);
            let function: CompiledFunction<ArrayType, ArrayType> =
                compile(|x: CompileTracer| x.clone() + x, r#type.clone(), &default, Options::new(mesh)).unwrap();
            let called = function.call(upload.clone()).unwrap();
            let executed = function.executable().execute(&default, upload.clone()).unwrap();
            let added = upload.add(&upload).unwrap();
            let locally_assigned = (vec![own], false, true);
            for output in [&called, &executed, &added] {
                assert_eq!(facts(output), locally_assigned);
            }
        }
    }

    #[test]
    fn test_dimension_derived_scalars_keep_process_local_assignment() {
        let clients = [0, 1].map(|rank| {
            let options = CpuClientOptions { device_count: Some(1), process_id: Some(rank) };
            let client = load_cpu_plugin().unwrap().client(ClientOptions::CPU(options)).unwrap();
            let client: &'static Client<'static> = Box::leak(Box::new(client));
            client
        });
        let devices = clients.map(|client| Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap());
        let axis = MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap();
        for (rank, client) in clients.into_iter().enumerate() {
            let session = Session::builder()
                .client(client)
                .remote_devices([devices[1 - rank]])
                .value_comparison(false)
                .build()
                .unwrap();
            let mesh = session.mesh([axis.clone()]).unwrap();
            assert_eq!(mesh.devices(), &devices);
            let target = Placement::new(mesh.clone(), Sharding::replicated(mesh.logical_mesh().clone(), 0)).unwrap();

            let default = session.with_default_device(devices[rank]).unwrap();
            let shared = session.with_device_mesh(default.device_mesh().unwrap().clone());
            for (handle, local) in [(&session, true), (&default, true), (&shared, false)] {
                let scalar =
                    Array::from_host_buffer(handle, ArrayType::scalar(DataType::I64), None, None, 2i64.to_ne_bytes())
                        .unwrap();
                let output_type = DimensionValue::constant(2).unwrap().r#type().into_owned();
                let from_scalar = handle
                    .bind(DimensionFromScalarOperation::new(output_type), Vec::new(), &[Value::Array(scalar)])
                    .unwrap()
                    .remove(0);
                let vector = session_mesh_vector(handle, &[1.0, 2.0]);
                let size = DimensionSizeOperation::new(vector.r#type().as_ref(), 0).unwrap();
                let vector = Value::Array(vector);
                let extent = vector.dimension_size(0).unwrap();
                let bound_extent = handle.bind(size, Vec::new(), &[vector]).unwrap().remove(0);
                for dimension in [from_scalar, extent, bound_extent] {
                    let scalar = dimension.to_scalar().unwrap();
                    let scalar = program_array(&scalar);
                    assert_eq!(scalar.mesh().devices(), &[devices[rank]]);
                    assert_eq!((scalar.is_committed(), scalar.is_locally_assigned()), (!local, local));
                    assert_eq!(read_first_shard::<i64>(client, scalar), vec![2]);
                    if local {
                        let replicated = scalar.to_placement(&session, target.clone()).unwrap();
                        assert_eq!(replicated.mesh(), &mesh);
                        assert_eq!(replicated.addressable_shards().count(), 1);
                        assert_eq!(read_first_shard::<i64>(client, &replicated), vec![2]);
                    }
                }
            }
        }
    }

    #[test]
    fn test_session_with_new_effect_scope() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let fork = session.with_new_effect_scope();
        assert!(fork.is_same_session(&session));
        assert!(!shares_effect_scope(&fork, &session));
        assert_eq!(fork.device_mesh().unwrap(), &mesh);

        // A barrier of the new scope does not wait for effects that are pending in the scope of the original handle.
        let _pending = session.reserve_effects(None).unwrap();
        fork.effects_barrier().unwrap();
    }

    #[test]
    fn test_session_client() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        assert!(std::ptr::eq(session.client(), client));
        assert!(std::ptr::eq(session.with_new_effect_scope().client(), client));
    }

    #[test]
    fn test_session_compilation_options() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let compilation_options =
            CompilationOptions { matrix_unit_operand_precision: Precision::Highest as i32, ..Default::default() };
        let session =
            Session::builder().client(client).compilation_options(compilation_options.clone()).build().unwrap();
        assert_eq!(
            Session::builder().client(client).build().unwrap().compilation_options(),
            &CompilationOptions::default()
        );

        // Every handle of a session returns the template that the session was built with.
        assert_eq!(session.compilation_options(), &compilation_options);
        assert_eq!(session.with_new_effect_scope().compilation_options(), &compilation_options);
        assert_eq!(session.with_device_mesh(mesh).compilation_options(), &compilation_options);
    }

    #[test]
    fn test_session_compilation_cache() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        assert!(std::ptr::eq(session.clone().compilation_cache(), session.compilation_cache()));
        assert!(std::ptr::eq(session.with_new_effect_scope().compilation_cache(), session.compilation_cache()));
        assert!(!std::ptr::eq(
            Session::builder().client(client).build().unwrap().compilation_cache(),
            session.compilation_cache()
        ));
    }

    #[test]
    fn test_session_cached_program_count() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector = f32_vector(&session, &mesh, &[1.0, 2.0]);
        assert_eq!(session.cached_program_count(), 0);
        Neg::neg(&vector).unwrap();
        assert_eq!(session.cached_program_count(), 1);

        // Repeating an eager operation compiles nothing, while an input of another type compiles another program.
        Neg::neg(&vector).unwrap();
        assert_eq!(session.cached_program_count(), 1);
        Neg::neg(&f32_vector(&session, &mesh, &[1.0, 2.0, 3.0])).unwrap();
        assert_eq!(session.cached_program_count(), 2);
    }

    #[test]
    fn test_session_target() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let target = session.target().unwrap();
        assert_eq!(target.platform_name(), client.platform_name().unwrap());
        assert_eq!(target.devices().len(), 2);

        // The target is read once and shared by all handles of the session.
        assert!(std::ptr::eq(session.with_new_effect_scope().target().unwrap(), target));
    }

    #[test]
    fn test_session_device_mesh() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        assert!(matches!(session.device_mesh(), Err(Error::Session(SessionError::MissingMesh))));
        assert_eq!(session.with_device_mesh(mesh.clone()).device_mesh().unwrap(), &mesh);
    }

    #[test]
    fn test_session_placement() {
        let session = Session::builder().client(cpu_client(1)).build().unwrap();
        let mesh = device_mesh_2x2();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        assert!(matches!(session.placement(sharding.clone()), Err(Error::Session(SessionError::MissingMesh))));
        let configured = session.with_device_mesh(mesh.clone());
        assert_eq!(configured.placement(sharding.clone()).unwrap(), Placement::new(mesh.clone(), sharding).unwrap());

        let other_mesh = LogicalMesh::new(vec![MeshAxis::new("z", 4, MeshAxisType::Auto).unwrap()]).unwrap();
        let error = configured.placement(Sharding::replicated(other_mesh.clone(), 1)).unwrap_err();
        assert!(matches!(
            &error,
            Error::Core(error) if matches!(
                error.as_ref(),
                CoreError::Sharding(ShardingError::MeshMismatch { expected, actual })
                    if expected == mesh.logical_mesh() && actual == &other_mesh,
            ),
        ));
        assert_eq!(
            error.to_string(),
            format!("mesh mismatch; expected `{:?}` but got `{other_mesh:?}`", mesh.logical_mesh()),
        );
    }

    #[test]
    fn test_session_device_mesh_for() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let wide_mesh = two_device_mesh(client, MeshAxisType::Auto);
        let first_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![wide_mesh.devices()[0]]).unwrap();
        let second_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![wide_mesh.devices()[1]]).unwrap();

        // Without inputs, a mesh of the handle, or a logical mesh, the first addressable device forms a mesh.
        assert_eq!(session.device_mesh_for(&[], None), Ok(first_mesh.clone()));

        // A logical mesh is laid out over the addressable devices, in the order in which the client reports them.
        assert_eq!(session.device_mesh_for(&[], Some(wide_mesh.logical_mesh())), Ok(wide_mesh.clone()));
        let large_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Auto).unwrap()]).unwrap();
        assert_eq!(
            session.device_mesh_for(&[], Some(&large_mesh)),
            Err(ProgramError::InvalidArgument {
                message: format!(
                    "eager XLA placement of a value without array inputs over mesh {large_mesh:?} requires 4 \
                     addressable device(s) but the client only has 2",
                ),
            }),
        );

        // The mesh of the handle takes precedence over a logical mesh, and the mesh of the first input over both.
        let meshed = session.with_device_mesh(second_mesh.clone());
        assert_eq!(meshed.device_mesh_for(&[], Some(wide_mesh.logical_mesh())), Ok(second_mesh));
        let input = f32_vector(&session, &first_mesh, &[1.0]);
        assert_eq!(meshed.device_mesh_for(&[input], Some(wide_mesh.logical_mesh())), Ok(first_mesh));
    }

    #[test]
    fn test_session_is_same_session() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        assert!(session.is_same_session(&session));
        assert!(session.is_same_session(&session.clone()));
        assert!(session.is_same_session(&session.with_new_effect_scope()));
        assert!(session.is_same_session(&session.with_device_mesh(mesh)));
        assert!(!session.is_same_session(&Session::builder().client(client).build().unwrap()));
    }

    #[test]
    fn test_session_eager_dispatch_statistics() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let statistics = session.eager_dispatch_statistics();
        assert_eq!((statistics.hits, statistics.misses), (0, 0));
        Neg::neg(&vector).unwrap();
        Neg::neg(&vector).unwrap();
        let statistics = session.eager_dispatch_statistics();
        assert_eq!((statistics.hits, statistics.misses), (1, 1));
    }

    #[test]
    fn test_session_clear_cache() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector = f32_vector(&session, &mesh, &[1.0, 2.0]);
        Neg::neg(&vector).unwrap();
        assert_eq!((session.state.eager_dispatch_cache.len(), session.cached_program_count()), (1, 1));

        // Clearing empties both the eager dispatch cache and the compilation cache, so the same operation misses again.
        session.clear_cache();
        assert_eq!((session.state.eager_dispatch_cache.len(), session.cached_program_count()), (0, 0));
        Neg::neg(&vector).unwrap();
        assert_eq!(session.eager_dispatch_statistics().misses, 2);
        assert_eq!((session.state.eager_dispatch_cache.len(), session.cached_program_count()), (1, 1));
    }

    #[test]
    fn test_session_array_statistics() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        assert_eq!(session.array_statistics(), ArrayStatistics { live_arrays: 0, created_arrays: 0 });

        // Creating an array counts one logical array, which its clones share.
        let vector = f32_vector(&session, &mesh, &[1.0, 2.0]);
        assert_eq!(session.array_statistics(), ArrayStatistics { live_arrays: 1, created_arrays: 1 });
        let clone = vector.clone();
        assert_eq!(session.array_statistics(), ArrayStatistics { live_arrays: 1, created_arrays: 1 });

        // The output of an eager operation is another logical array.
        let negated = Neg::neg(&vector).unwrap();
        assert_eq!(session.array_statistics(), ArrayStatistics { live_arrays: 2, created_arrays: 2 });

        // An array stays alive until its last clone is dropped, and dropped arrays stay counted as created.
        drop(vector);
        assert_eq!(session.array_statistics(), ArrayStatistics { live_arrays: 2, created_arrays: 2 });
        drop(clone);
        assert_eq!(session.array_statistics(), ArrayStatistics { live_arrays: 1, created_arrays: 2 });
        drop(negated);
        assert_eq!(session.array_statistics(), ArrayStatistics { live_arrays: 0, created_arrays: 2 });

        // All handles of a session share its counts, while another session on the same client counts separately. An
        // array keeps counting towards its original session after changing the session used for dispatch.
        let other_session = Session::builder().client(client).build().unwrap();
        let array = f32_vector(&session.with_new_effect_scope(), &mesh, &[1.0]);
        let retained = RetainedArray::new(&array);
        let array = array.with_session(&other_session).unwrap();
        assert_eq!(session.array_statistics(), ArrayStatistics { live_arrays: 1, created_arrays: 3 });
        assert_eq!(other_session.array_statistics(), ArrayStatistics { live_arrays: 0, created_arrays: 0 });

        // An array that is created from a retained array is a new logical array of the session that it is created in.
        // The retained array itself is not a logical array, even though it keeps the device buffers alive.
        let restored = retained.to_array(&other_session).unwrap();
        assert_eq!(other_session.array_statistics(), ArrayStatistics { live_arrays: 1, created_arrays: 1 });
        drop((array, restored));
        assert_eq!(session.array_statistics(), ArrayStatistics { live_arrays: 0, created_arrays: 3 });
        assert_eq!(other_session.array_statistics(), ArrayStatistics { live_arrays: 0, created_arrays: 1 });
        drop(retained);
    }

    #[test]
    fn test_session_live_arrays() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);

        // A session describes its live arrays only if it was built to track them.
        let session = Session::builder().client(client).build().unwrap();
        let vector = f32_vector(&session, &mesh, &[1.0, 2.0]);
        assert!(session.live_arrays().is_none());
        assert_eq!(session.array_statistics().live_arrays, 1);
        drop(vector);

        // All handles of a tracking session describe the same arrays.
        let session = Session::builder().client(client).live_array_tracking(true).build().unwrap();
        let vector = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let live_arrays = session.with_new_effect_scope().live_arrays().unwrap();
        assert_eq!(live_arrays.len(), 1);
        assert_eq!(live_arrays[0].r#type(), vector.r#type());
        assert_eq!(live_arrays[0].addressable_size_in_bytes().unwrap(), 8);

        // The descriptions hold neither the array nor its buffers, so the array can still donate its buffers while a
        // snapshot exists, and dropping the array releases it.
        assert!(vector.has_unique_shard_buffers());
        drop(vector);
        assert!(session.live_arrays().unwrap().is_empty());
        assert_eq!(live_arrays.len(), 1);
    }

    #[test]
    fn test_session_live_array_bytes_by_device() {
        let client = cpu_client(2);
        let mesh = domain_mesh(client, "x", 2);
        let device_ids = mesh.devices().iter().map(|device| device.id()).collect::<Vec<_>>();

        // A session totals the bytes of its live arrays only if it was built to track them.
        let session = Session::builder().client(client).build().unwrap();
        let vector = f32_vector(&session, &mesh, &[1.0, 2.0]);
        assert_eq!(session.live_array_bytes_by_device().unwrap(), None);
        drop(vector);

        // A replicated array holds its payload on every device, and buffers that two live arrays share count once.
        let session = Session::builder().client(client).live_array_tracking(true).build().unwrap();
        assert_eq!(session.live_array_bytes_by_device().unwrap(), Some(HashMap::new()));
        let vector = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let restored = RetainedArray::new(&vector).to_array(&session).unwrap();
        assert_eq!(session.live_arrays().unwrap().len(), 2);
        assert_eq!(
            session.with_new_effect_scope().live_array_bytes_by_device().unwrap(),
            Some(HashMap::from([(device_ids[0], 8), (device_ids[1], 8)])),
        );
        drop((vector, restored));
        assert_eq!(session.live_array_bytes_by_device().unwrap(), Some(HashMap::new()));
    }

    #[test]
    fn test_session_device_memory_statistics() {
        // The built-in CPU plugin provides no allocator statistics, so every addressable device reports none.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let device_ids =
            client.addressable_devices().unwrap().iter().map(|device| device.id().unwrap()).collect::<Vec<_>>();
        assert_eq!(session.device_memory_statistics().unwrap(), vec![(device_ids[0], None), (device_ids[1], None)]);
    }

    #[test]
    fn test_session_clear_device_memory_statistics() {
        // Devices that provide no allocator statistics are skipped, so the reset succeeds on the built-in CPU plugin.
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        assert!(session.clear_device_memory_statistics().is_ok());
    }

    #[test]
    fn test_session_mesh() {
        let client = cpu_client(4);
        let session = Session::builder().client(client).build().unwrap();
        let devices = session.devices().unwrap();
        let x = MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap();
        let y = MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap();

        // A mesh takes the first devices in the session inventory that its axes require.
        let mesh = session.mesh([x.clone(), y.clone()]).unwrap();
        assert_eq!(mesh.logical_mesh(), &LogicalMesh::new(vec![x.clone(), y]).unwrap());
        assert_eq!(mesh.devices(), devices.as_slice());
        let mesh = session.mesh([x.clone()]).unwrap();
        assert_eq!(mesh.devices(), &devices[..2]);

        // Creating a mesh does not make it the mesh of the session.
        assert!(matches!(session.device_mesh(), Err(Error::Session(SessionError::MissingMesh))));

        // Invalid axes and meshes that need more devices than the client has are rejected.
        assert!(matches!(
            session.mesh([x.clone(), x]),
            Err(Error::Core(error))
                if *error == CoreError::Sharding(ShardingError::DuplicateMeshAxisName { name: "x".to_string() }),
        ));
        assert!(matches!(
            session.mesh([MeshAxis::new("x", 8, MeshAxisType::Auto).unwrap()]),
            Err(Error::Core(error))
                if *error == CoreError::Sharding(ShardingError::DeviceCountMismatch { expected: 8, actual: 4 }),
        ));
    }

    #[test]
    fn test_session_synchronize() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let other = Session::builder().client(client).build().unwrap();
        let scope = session.with_new_effect_scope();
        let ready = ExecutionFence::new(Vec::new());
        let mut work = scope.reserve_work();
        let reservation = scope.reserve_effects(Some(&[0])).unwrap();
        work.track_fence(ready.clone());
        work.track_error(ryft_pjrt::Error::invalid_argument("effect outputs invalid").into());
        reservation.publish(Err(Arc::from("effect outputs invalid")), &ready);
        drop(work);

        // Synchronization spans all handles of one session, even when another session uses the same PJRT client.
        other.synchronize().unwrap();
        assert!(matches!(
            session.synchronize(),
            Err(Error::Execution(ExecutionError::SynchronizationFailures { failures }))
                if matches!(&failures[..], [(0, Error::Pjrt(ryft_pjrt::Error::InvalidArgument { message, .. }))]
                    if message == "effect outputs invalid"),
        ));
        scope.synchronize().unwrap();

        // The original scope's barrier succeeds because the failure belongs to the new scope. The new scope must
        // report the failure through its own barrier before acknowledgment.
        session.effects_barrier().unwrap();
        assert!(matches!(
            scope.acknowledge_effect_errors(),
            Err(Error::Execution(ExecutionError::PrematureAcknowledgment)),
        ));
        assert!(
            matches!(scope.reserve_effects(Some(&[0])), Err(Error::Execution(ExecutionError::ScopeNeedsRecovery)),)
        );
        assert!(matches!(
            scope.effects_barrier(),
            Err(Error::Execution(ExecutionError::EffectSubmissionFailures { failures }))
                if failures == vec![(0, Arc::from("effect outputs invalid"))],
        ));
        scope.acknowledge_effect_errors().unwrap();
        assert!(scope.reserve_effects(Some(&[1])).unwrap().wait_for_predecessor_tokens().unwrap().is_none());

        let _callback = EffectCallbackGuard::enter();
        assert!(matches!(session.synchronize(), Err(Error::Execution(ExecutionError::ReentrantDispatch))));
    }

    #[test]
    fn test_session_synchronize_tracks_execution_and_transfers() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 2);
        let source_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![mesh.devices()[0]]).unwrap();
        let scoped = session.with_new_effect_scope().with_device_mesh(source_mesh);

        let input = Array::from_host_buffer(
            &scoped,
            ArrayType::new_static(DataType::F32, [2]),
            None,
            None,
            values_to_bytes(&[1.0f32, 2.0]),
        )
        .unwrap();
        assert_eq!(session.state.work.snapshot(), 1);

        let output = Neg::neg(&input).unwrap();
        assert_eq!(session.state.work.snapshot(), 2);

        let placed = output.into_placement(&scoped, mesh.devices()[1]).unwrap();
        assert_eq!(session.state.work.snapshot(), 3);

        let bytes = placed.copy_to_host_bytes().unwrap();
        assert_eq!(session.state.work.snapshot(), 4);
        drop((input, placed));

        // The original handle can wait for the submissions made through the scoped handle.
        session.synchronize().unwrap();
        assert!(!session.state.work.has_pending_work());
        assert_eq!(bytes, values_to_bytes(&[-1.0f32, -2.0]));
    }

    #[test]
    fn test_session_effects_barrier() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();

        // A barrier reports the failures of earlier submissions, and keeps reporting them until they are acknowledged.
        let reservation = session.reserve_effects(None).unwrap();
        reservation.publish(Err(Arc::from("effect failed")), &ExecutionFence::new(Vec::new()));
        assert!(matches!(
            session.effects_barrier(),
            Err(Error::Execution(ExecutionError::EffectSubmissionFailures { failures }))
                if failures == vec![(0, Arc::from("effect failed"))],
        ));
        assert!(matches!(
            session.effects_barrier(),
            Err(Error::Execution(ExecutionError::EffectSubmissionFailures { failures }))
                if failures == vec![(0, Arc::from("effect failed"))],
        ));
    }

    #[test]
    fn test_session_acknowledge_effect_errors() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let reservation = session.reserve_effects(None).unwrap();
        reservation.publish(Err(Arc::from("effect failed")), &ExecutionFence::new(Vec::new()));

        // Failures can only be acknowledged after a barrier has reported them.
        assert!(matches!(
            session.acknowledge_effect_errors(),
            Err(Error::Execution(ExecutionError::PrematureAcknowledgment)),
        ));
        assert!(matches!(
            session.effects_barrier(),
            Err(Error::Execution(ExecutionError::EffectSubmissionFailures { failures }))
                if failures == vec![(0, Arc::from("effect failed"))],
        ));
        session.acknowledge_effect_errors().unwrap();
        session.effects_barrier().unwrap();
    }

    #[test]
    fn test_session_clone() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let clone = session.clone();
        assert!(clone.is_same_session(&session));
        assert!(shares_effect_scope(&clone, &session));
        assert_eq!(clone.device_mesh().unwrap(), &mesh);

        // The shared state of a session lives for as long as any of its handles.
        let state = Arc::downgrade(&session.state);
        drop(session);
        assert!(state.upgrade().is_some());
        drop(clone);
        assert!(state.upgrade().is_none());
    }

    #[test]
    fn test_session_named_axis() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Manual);
        assert!(session.named_axis("x").is_none());
        assert!(session.with_device_mesh(mesh).named_axis("x").is_none());
    }

    #[test]
    fn test_session_named_axes() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Manual);
        assert!(session.named_axes().is_empty());
        assert!(session.with_device_mesh(mesh).named_axes().is_empty());
    }

    #[test]
    fn test_session_default_mesh() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        assert_eq!(session.default_mesh(), None);
        assert_eq!(session.with_device_mesh(mesh.clone()).default_mesh(), Some(mesh.logical_mesh().clone()));
    }

    #[test]
    fn test_session_lift() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();

        // Immediate dimension extents materialize directly on the host, and Boolean literals upload a scalar.
        let extent = DimensionValue::constant(3).unwrap();
        assert_eq!(
            session.lift(Constant::Dimension(extent.clone())),
            Ok(Value::Dimension(Dimension::new(extent, session.clone()))),
        );
        let predicate = session.lift(Constant::Boolean(true)).unwrap();
        assert_eq!(program_array(&predicate).data_type(), DataType::Boolean);
        assert_eq!(program_array(&predicate).shape(), StaticShape::new(Vec::new()));
        assert_eq!(read_booleans(client, program_array(&predicate)), vec![true]);
        assert_eq!(session.cached_program_count(), 0);

        // A captured constant carries only a type, so it cannot be lifted without its capture table.
        let capture = CaptureReference::new(0, Type::Array(ArrayType::scalar(DataType::F32)));
        assert_eq!(
            session.lift(Constant::Captured(capture)),
            Err(TypeError::invalid(
                "XLA captured constant `capture#0:f32[]` requires a captured program capture table"
            )
            .into()),
        );
    }

    #[test]
    fn test_session_lift_commits_captures_that_it_places_on_more_than_one_device() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let first_device = DeviceMesh::new(LogicalMesh::single_device(), vec![mesh.devices()[0]]).unwrap();
        let scalar_type = ArrayType::scalar(DataType::F32);
        let upload = Array::from_host_buffer(&session, scalar_type.clone(), None, None, 3f32.to_ne_bytes()).unwrap();
        assert!(!upload.is_committed());
        let constant = || Constant::Session(RetainedArray::new(&upload).with_declared_type(scalar_type.clone()));

        // A session that runs on two devices receives the uncommitted capture placed on both of them, and an array on
        // more than one device is always committed, so an executable on one device rejects it rather than moving it.
        let lifted = session.with_device_mesh(mesh.clone()).lift(constant()).unwrap();
        let lifted = program_array(&lifted);
        assert_eq!(lifted.mesh().devices(), mesh.devices());
        assert!(lifted.is_committed());
        let identity = compile::<_, ArrayType, ArrayType>(
            |x| x,
            scalar_type.clone(),
            &session,
            Options::new(first_device.clone()),
        )
        .unwrap();
        assert!(matches!(
            identity.executable().execute(&session, lifted.clone()),
            Err(Error::Execution(ExecutionError::CommittedInputDeviceMismatch { index: 0, ref actual, ref expected }))
                if *actual == vec![0, 1] && *expected == vec![0],
        ));

        // On one device, the lifted capture keeps the commitment of the capture.
        let lifted = session.with_device_mesh(first_device).lift(constant()).unwrap();
        assert!(!program_array(&lifted).is_committed());
        assert_eq!(read_first_shard::<f32>(client, program_array(&lifted)), vec![3.0]);

        // A capture of another client is rejected with the same typed error with and without a session mesh.
        let foreign_session = Session::builder().client(other_cpu_client(1)).build().unwrap();
        let foreign = Array::from_host_buffer(&foreign_session, scalar_type.clone(), None, None, 3f32.to_ne_bytes());
        let foreign = RetainedArray::new(&foreign.unwrap()).with_declared_type(scalar_type);
        let expected = Err(TypeError::invalid(format!(
            "session constant `{foreign}` retains an array of a different PJRT client than the client of this session",
        ))
        .into());
        assert_eq!(session.lift(Constant::Session(foreign.clone())), expected);
        assert_eq!(session.with_device_mesh(mesh).lift(Constant::Session(foreign)), expected);
    }

    #[test]
    fn test_session_bind() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let domain = ProjectedContext::<Session, ArrayType>::new(Session::builder().client(client).build().unwrap());

        // A unary operation executes on its input.
        let input = f32_vector(domain.parent(), &mesh, &[1.0, -2.0, 3.5, 0.0]);
        let outputs = domain.bind(NegOperation::new(), Vec::new(), &[input]).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![-1.0, 2.0, -3.5, 0.0]);

        // A binary operation executes on both of its inputs.
        let left = f32_vector(domain.parent(), &mesh, &[1.0, 2.0, 3.0, 4.0]);
        let right = f32_vector(domain.parent(), &mesh, &[10.0, 20.0, 30.0, 40.0]);
        let outputs = domain.bind(AddOperation::new(), Vec::new(), &[left, right]).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![11.0, 22.0, 33.0, 44.0]);
    }

    #[test]
    fn test_session_assigns_placement_locally() {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let meshed_session = session.with_device_mesh(domain_mesh(client, "x", 1));
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let bytes = values_to_bytes(&[1f32, 2.]);
        let local = Array::from_host_buffer(&session, r#type.clone(), None, None, bytes.as_slice()).unwrap();
        let shared = Array::from_host_buffer(&session, r#type, domain_mesh(client, "x", 1), None, bytes).unwrap();

        // An operation runs on the devices of its array inputs, where its committed captures are too, so its outputs
        // are locally assigned exactly when all of them are, whatever the mesh of the session. A committed capture on
        // the devices of the inputs selected those devices as much as the inputs did, and an uncommitted capture
        // selects nothing.
        assert!(meshed_session.assigns_placement_locally(std::slice::from_ref(&local), &[], false, false));
        let committed_local = RetainedArray::new(&local.clone().with_committed(true));
        let inputs = std::slice::from_ref(&local);
        assert!(session.assigns_placement_locally(inputs, std::slice::from_ref(&committed_local), false, false));
        assert!(session.assigns_placement_locally(inputs, &[RetainedArray::new(&local)], false, false));
        let captures = [RetainedArray::new(&shared)];
        assert!(!session.assigns_placement_locally(&[local.clone(), local.clone()], &captures, false, false));
        assert!(!session.assigns_placement_locally(&[local.clone(), shared.clone()], &[], false, false));

        // Without array inputs, the committed captures decide where it runs, and otherwise the session does, which
        // chooses the first device of its client on its own only when it has no mesh.
        assert!(session.assigns_placement_locally(&[], &[], false, false));
        assert!(!meshed_session.assigns_placement_locally(&[], &[], false, false));
        assert!(!meshed_session.assigns_placement_locally(&[], &[RetainedArray::new(&local)], false, false));
        assert!(meshed_session.assigns_placement_locally(&[], std::slice::from_ref(&committed_local), false, false));
        let captures = [RetainedArray::new(&shared), committed_local.clone()];
        assert!(!session.assigns_placement_locally(&[], &captures, false, false));
        let reversed = [committed_local.clone(), RetainedArray::new(&shared)];
        assert!(!session.assigns_placement_locally(&[], &reversed, false, false));

        // Devices that a boundary or a placement request named are named for every process, whatever the inputs are.
        assert!(!session.assigns_placement_locally(std::slice::from_ref(&local), &[], true, false));
        assert!(!session.assigns_placement_locally(&[], &[], true, false));

        // After uncommitted inputs moved, the committed inputs and captures that they followed decide, inputs before
        // captures, and without committed ones the default devices do, which this process chose only without a mesh.
        assert!(!session.assigns_placement_locally(&[local.clone(), shared.clone()], &[], false, true));
        assert!(!session.assigns_placement_locally(std::slice::from_ref(&local), &captures, false, true));
        let committed = [local.clone(), local.clone().with_committed(true)];
        assert!(session.assigns_placement_locally(&committed, &[RetainedArray::new(&local)], false, true));
        assert!(session.assigns_placement_locally(&[local.clone(), local.clone()], &[], false, true));
        assert!(!meshed_session.assigns_placement_locally(&[local.clone(), local], &[], false, true));
    }

    #[test]
    fn test_session_assigns_placement_locally_to_outputs_of_regions_with_committed_captures() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let input = Array::from_host_buffer(&session, ArrayType::scalar(DataType::F32), None, None, 7f32.to_ne_bytes())
            .unwrap();
        assert!(input.is_locally_assigned());
        let facts = |array: &Array| {
            let values = array.copy_to_host().unwrap().elements::<f32>().unwrap();
            (array.mesh().devices().to_vec(), array.is_committed(), array.is_locally_assigned(), values)
        };

        // A region that adds an array placed onto a device to an uncommitted upload runs on that device, whether the
        // upload has to move there (the second device) or already lives there (the first device), and its output has
        // the facts of the operation without regions that adds the two, including that every process knows its
        // devices, so that a later transfer to another process is planned as a shared transfer.
        for device in client.addressable_devices().unwrap() {
            let device = Device::from_pjrt(&device).unwrap();
            let captured = input.place(&device, None).unwrap();
            let expected = (vec![device], true, false, vec![14.0]);
            assert_eq!(facts(&input.add(&captured).unwrap()), expected);
            assert_eq!(facts(&add_captures(&input, std::slice::from_ref(&captured)).unwrap()), expected);
        }
    }

    #[test]
    fn test_session_assigns_placement_locally_to_outputs_of_regions_that_request_devices() {
        // A region that places a value onto a device names that device for every process, whether the request selects
        // the devices of the operation (an uncommitted input) or a committed input that already lives there does
        // (a value that a placement in its own memory committed in place, which this process alone placed, or one that
        // a placement onto the device committed), in one branch or in both, and in every operation with regions. Every
        // row therefore has the facts of a direct placement onto that device, including that a later transfer to a
        // device of another process is planned as a shared transfer. A request onto another device than a committed
        // input is rejected.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let upload = |r#type: ArrayType, bytes: Vec<u8>| Array::from_host_buffer(&session, r#type, None, None, bytes);
        let scalar =
            |value: f32| Value::Array(upload(ArrayType::scalar(DataType::F32), value.to_ne_bytes().to_vec()).unwrap());
        let input = upload(ArrayType::scalar(DataType::F32), 7f32.to_ne_bytes().to_vec()).unwrap();
        let predicate = Value::Array(upload(ArrayType::scalar(DataType::Boolean), vec![1]).unwrap());
        let facts = |value: &Value| {
            let array = program_array(value);
            let values = array.copy_to_host().unwrap().elements::<f32>().unwrap();
            (array.mesh().devices().to_vec(), array.is_committed(), array.is_locally_assigned(), values)
        };
        let direct = facts(&Value::Array(input.place(&devices[0], None).unwrap()));
        assert_eq!(direct, (vec![devices[0]], true, false, vec![7.0]));
        let in_place = input.place(&Memory::Device, None).unwrap();
        assert!(in_place.is_committed());
        assert!(in_place.is_locally_assigned());
        let inputs = [
            ("uncommitted", input.clone()),
            ("committed in place", in_place),
            ("committed by a placement", input.place(&devices[0], None).unwrap()),
        ];
        for (input_name, region_input) in inputs {
            let region_input = Value::Array(region_input);
            let rows = |device: Device| -> Vec<(&str, Result<Value, ProgramError>)> {
                vec![
                    (
                        "condition placing in both branches",
                        predicate.condition(
                            |value| value.place(&device, None),
                            |value| value.place(&device, None),
                            region_input.clone(),
                        ),
                    ),
                    (
                        "condition placing in one branch",
                        predicate.condition(
                            |value| value.place(&device, None),
                            |value| Ok(value),
                            region_input.clone(),
                        ),
                    ),
                    (
                        "while",
                        r#while(
                            |(count, limit, _)| count.less_than(&limit),
                            |(count, limit, value)| Ok((count.add(&count)?, limit, value.place(&device, None)?)),
                            (scalar(1.0), scalar(2.0), region_input.clone()),
                            WhileOptions::new(),
                        )
                        .map(|(_, _, value)| value),
                    ),
                    (
                        "scan",
                        scan(
                            |_, carry, ()| Ok((carry.place(&device, None)?, ())),
                            region_input.clone(),
                            (),
                            ScanOptions::new().with_iteration_count(2usize),
                        )
                        .map(|(value, ())| value),
                    ),
                    (
                        "rematerialize",
                        rematerialize(|value: Tracer| Ok(value.place(&device, None)?)).call(region_input.clone()),
                    ),
                ]
            };
            for (row, output) in rows(devices[0]) {
                assert_eq!((input_name, row, facts(&output.unwrap())), (input_name, row, direct.clone()));
            }
            if input_name != "uncommitted" {
                for (row, output) in rows(devices[1]) {
                    assert!(output.is_err(), "{input_name}, {row}: a request onto another device is rejected");
                }
            }
        }
    }

    #[test]
    fn test_session_bind_takes_devices_from_the_live_captures_that_its_regions_own() {
        // An eager operation with regions runs where the arrays that its own regions use are, as JAX evaluates the
        // equations of a `checkpoint` body with the constants that they use, so each row has the facts of the eager
        // computation without the region. An array that only dead instructions use selects nothing, as JAX traces a
        // jaxpr that holds only the constants that its equations use, and an array that a compiled function called in
        // a region captures belongs to that call, which runs where its input runs, as JAX ignores where the arrays
        // that a `jit` function closes over live. The captured array lives on the second device, committed. The region
        // compiles the call into its own computation, which runs where its input runs, so the call follows it as a
        // call nested in a compiled function does, whereas a direct call of the function, compiled for the anonymous
        // mesh of the first device, runs on that device, which its mesh names, so only the direct call of an
        // uncommitted input says that its devices are not locally assigned.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let r#type = ArrayType::scalar(DataType::F32);
        let input = Array::from_host_buffer(&session, r#type.clone(), None, None, 7f32.to_ne_bytes()).unwrap();
        let captured = input.place(&devices[1], None).unwrap();
        let first_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![devices[0]]).unwrap();
        let function: CompiledFunction<ArrayType, ArrayType> = crate::CompiledFunction::compile(
            |_, captures, input| Ok(input + captures[0].clone()),
            vec![captured.clone()],
            r#type,
            &session,
            Options::new(first_mesh),
        )
        .unwrap();
        let facts = |array: Result<Array, ProgramError>| {
            array.map(|array| {
                let values = array.copy_to_host().unwrap().elements::<f32>().unwrap();
                (array.mesh().devices().to_vec(), array.is_committed(), array.is_locally_assigned(), values)
            })
        };
        let project = |value: Result<Value, ProgramError>| Ok(ValueProjection::<ArrayType>::into_projected(value?)?);
        let import = |input: &Tracer| {
            let captured =
                ImportingContext::<Session, ThroughSession>::import(input.context(), Value::Array(captured.clone()))?;
            Ok::<_, ProgramError>(ValueProjection::<ArrayType>::into_projected(captured)?)
        };
        for call_input in [input.clone(), input.place(&devices[0], None).unwrap()] {
            let value = || Value::Array(call_input.clone());
            let nested = rematerialize(|input: Tracer| {
                Ok(function.call(ValueProjection::<ArrayType>::into_projected(input)?)?.into_value())
            });
            let dead = rematerialize(|input: Tracer| {
                let captured = import(&input)?;
                let input = ValueProjection::<ArrayType>::into_projected(input)?;
                let _unused = input.add(&captured)?;
                Ok(input.sin()?.into_value())
            });
            let live = rematerialize(|input: Tracer| {
                let captured = import(&input)?;
                Ok(ValueProjection::<ArrayType>::into_projected(input)?.add(&captured)?.into_value())
            });
            let rows = [
                ("nested call", facts(project(nested.call(value()))), facts(function.call(call_input.clone()))),
                ("dead import", facts(project(dead.call(value()))), facts(Ok(call_input.sin().unwrap()))),
                ("live import", facts(project(live.call(value()))), facts(call_input.add(&captured))),
            ];
            for (row, region, eager) in rows {
                let committed = call_input.is_committed();
                match row {
                    "live import" if committed => assert!(region.is_err() && eager.is_err()),
                    "nested call" if !committed => {
                        let expected = |local| Ok::<_, ProgramError>((vec![devices[0]], false, local, vec![14.0]));
                        assert_eq!((region, eager), (expected(true), expected(false)));
                    }
                    _ => assert_eq!((committed, row, region), (committed, row, eager)),
                }
            }
        }
    }

    #[test]
    fn test_session_bind_skips_captures_in_composite_bodies_that_the_target_replaces() {
        // When the nested composite lowers to a square, the enclosing operation stays on the input device.
        // With the portable body it uses the committed capture and runs there. The session registers the rule that
        // replaces the composite, so eager dispatch, its analyses, and lowering all ask the same rule.
        let session = Session::builder()
            .client(cpu_client(2))
            .named_composite_lowering_rule("ryft.tests.xla_session_square", SquareLoweringRule { platform: "cpu" })
            .build()
            .unwrap();
        let devices = session.devices().unwrap();
        let input = session.place(3f32, PlacementOptions::default()).unwrap();
        let captured = session.place(2f32, PlacementOptions::to(devices[1])).unwrap();
        let scalar_type = Type::Array(ArrayType::scalar(DataType::F32));
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone());
            let constant = builder.add_constant(Constant::Session(RetainedArray::new(&captured)));
            let output =
                builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, constant], None).unwrap()[0];
            Arc::new(builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap())
        };
        let cases = [(1, (vec![devices[0]], false, vec![9.0])), (2, (vec![devices[1]], true, vec![5.0]))];
        for (version, expected) in cases {
            let key = CompositeKey::new("ryft.tests.xla_session_square".to_string(), version);
            let named =
                NamedComposite::new(key, |types: &[Type]| Ok(types.to_vec()), |inputs| Ok(vec![inputs[0].clone()]));
            let rules = CustomRuleRegistration::new(CustomRuleDefinition::new("adding").with_named_composite(named));
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let value = builder.add_input(scalar_type.clone());
            let operation = Operation::Composite(CompositeOperation::new(rules.reference()));
            let regions = vec![builder.intern_callee(&body, None).unwrap()];
            let output = builder.add_instruction(operation, regions, vec![value], None).unwrap()[0];
            let program = builder.build(vec![output], vec![Placeholder], vec![Placeholder]).unwrap();
            assert_eq!(bind_capture_test_body(&session, program, &input), expected);
        }
    }

    #[test]
    fn test_session_bind_skips_captures_in_scans_without_iterations() {
        // Only an iteration of the nested scan reads the capture. The enclosing region negates the final carry
        // in both cases, so even the zero-iteration case executes on the device chosen by eager placement.
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let devices = session.devices().unwrap();
        let input = session.place(3f32, PlacementOptions::default()).unwrap();
        let captured = session.place(2f32, PlacementOptions::to(devices[1])).unwrap();
        let scalar_type = Type::Array(ArrayType::scalar(DataType::F32));
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            builder.add_input(ArrayType::scalar(DataType::I64).into());
            let carry = builder.add_input(scalar_type.clone());
            let constant = builder.add_constant(Constant::Session(RetainedArray::new(&captured)));
            let output =
                builder.add_instruction(AddOperation::new(), Vec::new(), vec![carry, constant], None).unwrap()[0];
            Arc::new(builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder]).unwrap())
        };
        let program = |length: usize| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone());
            let regions = vec![builder.intern_callee(&body, None).unwrap()];
            let scan = ScanOperation::<Type>::new(1, length);
            let carry = builder.add_instruction(scan, regions, vec![input], None).unwrap()[0];
            let output = builder.add_instruction(NegOperation::new(), Vec::new(), vec![carry], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        assert_eq!(bind_capture_test_body(&session, program(0), &input), (vec![devices[0]], false, vec![-3.0]));
        assert_eq!(bind_capture_test_body(&session, program(1), &input), (vec![devices[1]], true, vec![-5.0]));
    }

    #[test]
    fn test_session_bind_skips_captures_that_nested_calls_never_read() {
        // A capture forwarded to a nested call affects eager placement only if the callee reads it.
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let devices = session.devices().unwrap();
        let input = session.place(3f32, PlacementOptions::default()).unwrap();
        let captured = session.place(2f32, PlacementOptions::to(devices[1])).unwrap();
        let scalar_type = Type::Array(ArrayType::scalar(DataType::F32));
        let callee = |reads_capture: bool| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let capture = builder.add_input(scalar_type.clone());
            let input = builder.add_input(scalar_type.clone());
            let output = match reads_capture {
                true => builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, capture], None),
                false => builder.add_instruction(NegOperation::new(), Vec::new(), vec![input], None),
            }
            .unwrap()[0];
            Arc::new(builder.build(vec![output], vec![Placeholder; 2], vec![Placeholder]).unwrap())
        };
        let program = |reads_capture: bool| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(scalar_type.clone());
            let constant = builder.add_constant(Constant::Session(RetainedArray::new(&captured)));
            let regions = vec![builder.intern_callee(&callee(reads_capture), None).unwrap()];
            let operation = Operation::Call(CallOperation::new(1));
            let output = builder.add_instruction(operation, regions, vec![constant, input], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
                .unwrap()
        };
        assert_eq!(bind_capture_test_body(&session, program(false), &input), (vec![devices[0]], false, vec![-3.0]));
        assert_eq!(bind_capture_test_body(&session, program(true), &input), (vec![devices[1]], true, vec![5.0]));
    }

    #[test]
    fn test_session_bind_calls_compiled_functions_in_regions_as_it_calls_them_directly() {
        // A compiled function called in a branch of an eager `condition` keeps its own placement boundary, so the
        // output has the facts of the direct call, for a function that places its value onto a device (which names it)
        // and, up to whether the devices are locally assigned, for one that captures an array on the other device
        // (which selects nothing). A direct call of the latter runs on the device of the anonymous mesh that it was
        // compiled for, which that mesh names for every process, while the `condition` compiles the call into its own
        // computation, which runs where its uncommitted input runs, as a call nested in a compiled function does.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let r#type = ArrayType::scalar(DataType::F32);
        let input = Array::from_host_buffer(&session, r#type.clone(), None, None, 7f32.to_ne_bytes()).unwrap();
        let predicate =
            Array::from_host_buffer(&session, ArrayType::scalar(DataType::Boolean), None, None, [1]).unwrap();
        let first_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![devices[0]]).unwrap();
        let placing: CompiledFunction<ArrayType, ArrayType> = compile(
            |input: CompileTracer| input.place(&devices[0], None).unwrap(),
            r#type.clone(),
            &session,
            Options::new(first_mesh.clone()),
        )
        .unwrap();
        let capturing: CompiledFunction<ArrayType, ArrayType> = crate::CompiledFunction::compile(
            |_, captures, input| Ok(input + captures[0].clone()),
            vec![input.place(&devices[1], None).unwrap()],
            r#type,
            &session,
            Options::new(first_mesh),
        )
        .unwrap();
        let facts = |array: Array| {
            let values = array.copy_to_host().unwrap().elements::<f32>().unwrap();
            (array.mesh().devices().to_vec(), array.is_committed(), array.is_locally_assigned(), values)
        };
        for (function, expected, conditional_expected) in [
            (placing, (vec![devices[0]], true, false, vec![7.0]), (vec![devices[0]], true, false, vec![7.0])),
            (capturing, (vec![devices[0]], false, false, vec![14.0]), (vec![devices[0]], false, true, vec![14.0])),
        ] {
            let conditional = Value::Array(predicate.clone())
                .condition(
                    |value| Ok(function.call(ValueProjection::<ArrayType>::into_projected(value)?)?.into_value()),
                    |value| Ok(function.call(ValueProjection::<ArrayType>::into_projected(value)?)?.into_value()),
                    Value::Array(input.clone()),
                )
                .unwrap();
            assert_eq!(facts(function.call(input.clone()).unwrap()), expected);
            assert_eq!(facts(program_array(&conditional).clone()), conditional_expected);
        }
    }

    #[test]
    fn test_session_bind_joins_condition_branches_that_call_compiled_functions() {
        // The output of a compiled function that names no devices records no sharding, while an eager array records the
        // replicated sharding of its single-device mesh, so a branch that calls the function and one that returns its
        // input or places it directly return types that differ in untracked placement only. The condition joins them in
        // either branch order. It runs as one computation that contains the call, which names its device, so its
        // output has the facts of the direct call whichever branch the predicate selects (all three branches return
        // `7`).
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let r#type = ArrayType::scalar(DataType::F32);
        let predicate_type = ArrayType::scalar(DataType::Boolean);
        let input = Array::from_host_buffer(&session, r#type.clone(), None, None, 7f32.to_ne_bytes()).unwrap();
        let first_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![devices[0]]).unwrap();
        let placing: CompiledFunction<ArrayType, ArrayType> = compile(
            |input: CompileTracer| input.place(&devices[0], None).unwrap(),
            r#type.clone(),
            &session,
            Options::new(first_mesh.clone()),
        )
        .unwrap();
        let facts = |array: &Array| {
            let values = array.copy_to_host().unwrap().elements::<f32>().unwrap();
            (array.mesh().devices().to_vec(), array.is_committed(), array.is_locally_assigned(), values)
        };
        // A branch traces one of the three bodies over the value that it receives, which is a tracer whose type
        // differs between the eager and the compiled condition, so the bodies are expanded in place.
        macro_rules! branch {
            ($branch:expr, $value:expr) => {{
                let value = $value;
                match $branch {
                    "call" => Ok(placing.call(ValueProjection::<ArrayType>::into_projected(value)?)?.into_value()),
                    "identity" => Ok(value),
                    _ => value.place(&devices[0], None),
                }
            }};
        }
        let direct = facts(&placing.call(input.clone()).unwrap());
        assert_eq!(direct, (vec![devices[0]], true, false, vec![7.0]));
        for predicate_value in [true, false] {
            let predicate =
                Array::from_host_buffer(&session, predicate_type.clone(), None, None, [u8::from(predicate_value)])
                    .unwrap();
            for other in ["call", "identity", "place"] {
                for branches in [["call", other], [other, "call"]] {
                    let conditional = Value::Array(predicate.clone())
                        .condition(
                            |value| branch!(branches[0], value),
                            |value| branch!(branches[1], value),
                            Value::Array(input.clone()),
                        )
                        .unwrap();
                    assert_eq!(facts(program_array(&conditional)), direct, "{predicate_value}, {branches:?}");
                }
            }

            // A compiled caller stages the same condition, whose output records no sharding.
            for branches in [["call", "identity"], ["identity", "call"]] {
                let caller: CompiledFunction<(ArrayType, ArrayType), ArrayType> = compile(
                    |(x, predicate): (CompileTracer, CompileTracer)| {
                        let output = predicate
                            .into_value()
                            .condition(|x| branch!(branches[0], x), |x| branch!(branches[1], x), x.into_value())
                            .unwrap();
                        ValueProjection::<ArrayType>::into_projected(output).unwrap()
                    },
                    (r#type.clone(), predicate_type.clone()),
                    &session,
                    Options::new(first_mesh.clone()),
                )
                .unwrap();
                let output = caller.call((input.clone(), predicate.clone())).unwrap();
                assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![7.0]);
                assert_eq!(output.mesh().devices(), &[devices[0]]);
            }
        }
    }

    #[test]
    fn test_session_bind_calls_functions_with_input_overrides_that_state_a_pending_reduction() {
        // An input override is the placement with which an input arrives, so a direct execution of a function whose
        // override states a pending sum over an auto mesh axis admits an input that carries that sum and completes it
        // where the input enters. An output that returns the input is the completed value, as an output that is
        // computed from it is, so its runtime sharding states no pending reduction and its consumers accept it. An
        // eager call, the interpretation of a staged caller, and the eager operations whose regions call the function
        // return the same.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let sharding = replicated.clone().with_unreduced_axes(["x"]).unwrap();
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let shards = mesh.devices().iter().map(|device| (device.id(), Arc::<[u8]>::from(values_to_bytes(&[1f32, 2.]))));
        let input =
            Array::from_host_shards(&session, r#type.clone(), mesh.clone(), Some(sharding.clone()), shards).unwrap();
        let predicate_type = ArrayType::scalar(DataType::Boolean);
        let predicate = Array::from_host_buffer(&session, predicate_type, mesh.clone(), None, [1u8]).unwrap();
        let read = |array: Result<Array, String>| {
            let array = array?;
            let sine = array.sin().map_err(|error| error.to_string())?;
            Ok::<_, String>((array.sharding().to_string(), read_addressable_f32s(&array), sine.sharding().to_string()))
        };
        let read_value = |value: Result<Value, ProgramError>| {
            let array = value.and_then(|value| Ok(ValueProjection::<ArrayType>::into_projected(value)?));
            read(array.map_err(|error| error.to_string()))
        };
        for (doubled, values) in [(false, [2f32, 4.]), (true, [4., 8.])] {
            let function: CompiledFunction<ArrayType, ArrayType> = crate::compile(
                move |input: CompileTracer| if doubled { input.clone() + input } else { input },
                r#type.clone(),
                &session,
                crate::Options::new(mesh.clone()).with_input_shardings(vec![sharding.clone()]),
            )
            .unwrap();
            let expected = Ok((replicated.to_string(), vec![values.to_vec(); 2], replicated.to_string()));
            let executed = function.executable().execute(&session, input.clone()).map_err(|error| error.to_string());
            assert_eq!(read(executed), expected);
            assert_eq!(read(function.call(input.clone()).map_err(|error| error.to_string())), expected);
            let staged: crate::StagedFunction<ArrayType, ArrayType> =
                stage(|input| function.call(input).unwrap(), r#type.clone(), crate::Options::new(mesh.clone()))
                    .unwrap();
            let program = staged.source_program().to_program_with_lifted_captures().unwrap();
            let interpreted = program.interpret_in_context(&session, vec![Value::Array(input.clone())]);
            assert_eq!(read_value(interpreted.map(|mut outputs| outputs.remove(0))), expected);

            // An eager operation with regions runs one program, which receives its inputs as their runtime arrays are
            // placed, without the pending reductions over auto mesh axes that no value of a program carries, as a
            // compiled caller of the function does. It rejects such an input where the program receives it, whatever
            // the boundary of a call inside its regions states (registered as "An eager operation with regions admits
            // its inputs at the entry of its own program").
            let rejected = |index: usize| {
                Err(format!(
                    "public input #{index} is unreduced along the mesh axes [\"x\"], which the executable cannot \
                     receive because a staged type does not record a pending reduction over auto mesh axes; reduce the \
                     input (e.g., with `Array::to_placement` onto a sharding without unreduced axes), or place it \
                     over explicit mesh axes, before passing it to a compiled function or an eager operation"
                ))
            };
            let rematerialized = rematerialize(|value: crate::Tracer| {
                Ok(function.call(ValueProjection::<ArrayType>::into_projected(value)?)?.into_value())
            });
            assert_eq!(read_value(rematerialized.call(Value::Array(input.clone()))), rejected(0));
            let conditional = Value::Array(predicate.clone()).condition(
                |value| Ok(function.call(ValueProjection::<ArrayType>::into_projected(value)?)?.into_value()),
                |value| Ok(function.call(ValueProjection::<ArrayType>::into_projected(value)?)?.into_value()),
                Value::Array(input.clone()),
            );
            assert_eq!(read_value(conditional), rejected(1));
            let caller: CompiledFunction<ArrayType, ArrayType> =
                compile(|input| function.call(input).unwrap(), r#type.clone(), &session, Options::new(mesh.clone()))
                    .unwrap();
            let executed = caller.executable().execute(&session, input.clone()).map_err(|error| error.to_string());
            assert_eq!(read(executed), rejected(0));
        }
    }

    #[test]
    fn test_session_bind_calls_functions_with_output_overrides_that_state_reduction_state() {
        // An output override can state reduction state over an auto mesh axis, which no type records, and a direct
        // execution returns its output with that runtime placement. An eager call, the interpretation of a staged
        // caller, and the interpretation rule of the call return the same placement and the same shards, because the
        // program of an eager call returns each output with the override of the callee rather than as its own exit
        // would place it.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let replicated = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let input = Array::from_host_buffer(
            &session,
            r#type.clone(),
            mesh.clone(),
            Some(replicated.clone()),
            values_to_bytes(&[2f32, 3.]),
        )
        .unwrap();
        let observe =
            |array: Array| (array.sharding().to_string(), read_addressable_f32s(&array), array.is_committed());
        for (sharding, shards) in [
            (replicated.clone().with_unreduced_axes(["x"]).unwrap(), vec![vec![2f32, 3.], vec![0., 0.]]),
            (replicated.clone().with_reduced_axes(["x"]).unwrap(), vec![vec![2., 3.], vec![2., 3.]]),
            (replicated.clone(), vec![vec![2., 3.], vec![2., 3.]]),
        ] {
            let function: CompiledFunction<ArrayType, ArrayType> = crate::compile(
                |input: CompileTracer| input,
                r#type.clone(),
                &session,
                crate::Options::new(mesh.clone()).with_output_shardings(vec![sharding.clone()]),
            )
            .unwrap();
            let expected = (sharding.to_string(), shards, true);
            assert_eq!(observe(function.executable().execute(&session, input.clone()).unwrap()), expected);
            assert_eq!(observe(function.call(input.clone()).unwrap()), expected);

            let staged: crate::StagedFunction<ArrayType, ArrayType> =
                stage(|input| function.call(input).unwrap(), r#type.clone(), crate::Options::new(mesh.clone()))
                    .unwrap();
            let program = staged.source_program().to_program_with_lifted_captures().unwrap();
            let interpreted = program.interpret_in_context(&session, vec![Value::Array(input.clone())]).unwrap();
            assert_eq!(observe(program_array(&interpreted[0]).clone()), expected);

            let caller = staged.source_program().program().entry_region_ref();
            let instruction = caller
                .instructions()
                .iter()
                .find(|instruction| matches!(instruction.operation(), Operation::Call(_)))
                .unwrap();
            let Operation::Call(call) = instruction.operation() else { unreachable!() };
            let regions = AttachedRegions::Owned(
                instruction.regions().iter().map(|&id| caller.with_id(id).unwrap().to_program()).collect(),
            );
            let driver = ryft_core::EagerInterpretationDriver::new(&regions);
            let inputs = [Value::Array(input.clone())];
            let applied = ryft_core::InterpretableOperation::interpret(call, &session, &driver, &inputs);
            assert_eq!(observe(program_array(&applied.unwrap()[0]).clone()), expected);
        }
    }

    #[test]
    fn test_session_bind_commits_outputs_whose_placement_was_chosen() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let meshed_session = session.with_device_mesh(mesh.clone());
        let literal = || ConstantOperation::new(CoreArray::scalar(1.5f32).unwrap());
        let r#type = Type::Array(ArrayType::new_static(DataType::F32, [2]));
        let negate = |session: &Session, input: &Value| {
            let operation = Operation::Array(NegOperation::new().into());
            session.bind(operation, Vec::new(), std::slice::from_ref(input)).unwrap().remove(0)
        };

        // Without array inputs, an output is committed when the mesh of the session decides where it lives, and it is
        // uncommitted when it lives on the first device of the client only because the session has no mesh.
        let constant = session.bind(literal(), Vec::new(), &[]).unwrap().remove(0);
        assert!(!program_array(&constant).is_committed());
        assert!(program_array(&meshed_session.bind(literal(), Vec::new(), &[]).unwrap()[0]).is_committed());
        assert!(!program_array(&session.zero(&r#type).unwrap()).is_committed());
        assert!(program_array(&meshed_session.zero(&r#type).unwrap()).is_committed());
        assert!(!program_array(&session.lift(Constant::Boolean(true)).unwrap()).is_committed());
        assert!(program_array(&meshed_session.lift(Constant::Boolean(true)).unwrap()).is_committed());

        // With array inputs, an output is committed when one of its inputs is or when a named mesh of the session
        // placed it (refer to `Session::with_device_mesh`), which moves an uncommitted input onto that mesh.
        assert!(!program_array(&negate(&session, &constant)).is_committed());
        assert!(program_array(&negate(&meshed_session, &constant)).is_committed());
        let committed = Value::Array(f32_scalar(&session, &mesh, 2.0));
        assert!(program_array(&negate(&session, &committed)).is_committed());

        // An output computed from default uploads lives on devices that this process chose on its own, while an output
        // computed from an array placed on an explicit mesh does not.
        assert!(program_array(&negate(&session, &constant)).is_locally_assigned());
        assert!(!program_array(&negate(&session, &committed)).is_locally_assigned());
    }

    #[test]
    fn test_session_bind_commits_outputs_on_multiple_devices() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let sharded_type = r#type
            .clone()
            .with_sharding(Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap())
            .unwrap();
        let negate = |input: &Array| {
            let operation = Operation::Array(NegOperation::new().into());
            let mut outputs = session.bind(operation, Vec::new(), &[Value::Array(input.clone())]).unwrap();
            let Value::Array(output) = outputs.remove(0) else {
                panic!("expected an array output");
            };
            output
        };

        // An upload without a mesh lays the logical mesh of its sharding over the first devices of the client, and it is
        // committed to them because it spans both. An operation on an uncommitted array on both devices executes on
        // both devices, so its output is committed to them.
        let sharded =
            Array::from_host_buffer(&session, sharded_type.clone(), None, None, values_to_bytes(&[1f32, 2.])).unwrap();
        assert_eq!(sharded.mesh(), &mesh);
        assert!(sharded.is_committed());
        let sharded = sharded.with_committed(false);
        let output = negate(&sharded);
        assert_eq!(output.mesh(), &mesh);
        assert!(output.is_committed());
        assert_eq!(read_sharded_f32_array(&output), vec![-1.0, -2.0]);

        // The same operation on a single device leaves its output uncommitted.
        let unsharded = Array::from_host_buffer(&session, r#type, None, None, values_to_bytes(&[1f32, 2.])).unwrap();
        let output = negate(&unsharded);
        assert_eq!(output.mesh().devices(), [mesh.devices()[0]]);
        assert!(!output.is_committed());
        assert_eq!(read_sharded_f32_array(&output), vec![-1.0, -2.0]);

        // Without array inputs, an output whose sharding spans both devices is committed to them as well, whether it is
        // computed by a compiled program or uploaded from a literal.
        let zero = session.zero(&Type::Array(sharded_type.clone())).unwrap();
        assert_eq!(program_array(&zero).mesh(), &mesh);
        assert!(program_array(&zero).is_committed());
        let literal = ConstantOperation::new(CoreArray::from_elements(sharded_type, &[1f32, 2.]).unwrap());
        let constant = session.bind(literal, Vec::new(), &[]).unwrap().remove(0);
        assert_eq!(program_array(&constant).mesh(), &mesh);
        assert!(program_array(&constant).is_committed());
        assert_eq!(read_sharded_f32_array(program_array(&constant)), vec![1.0, 2.0]);
    }

    #[test]
    fn test_session_bind_commits_outputs_of_regions_that_request_a_placement() {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let upload = |r#type: ArrayType, bytes: Vec<u8>| {
            Value::Array(Array::from_host_buffer(&session, r#type, None, None, bytes).unwrap())
        };
        let input = upload(ArrayType::scalar(DataType::F32), 7f32.to_ne_bytes().to_vec());
        let predicate = upload(ArrayType::scalar(DataType::Boolean), vec![1]);
        assert!(!program_array(&input).is_committed());
        assert!(!program_array(&predicate).is_committed());
        let target =
            Placement::new(program_array(&input).mesh().clone(), program_array(&input).sharding().clone()).unwrap();
        let output = |value: Value| {
            let array = program_array(&value);
            assert_eq!(array.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![7.0]);
            array.is_committed()
        };

        // A region operation on uncommitted inputs whose regions request a placement commits its outputs, as the
        // execution of a compiled function that requests one does, and as JAX commits the output of a `lax.cond`
        // whose branches place their values on a device.
        let placed = predicate
            .condition(|value| value.place(&target, None), |value| value.place(&target, None), input.clone())
            .unwrap();
        assert!(output(placed));
        let (placed, ()) = scan(
            |_, carry, ()| Ok((carry.place(&target, None)?, ())),
            input.clone(),
            (),
            ScanOptions::new().with_iteration_count(2usize),
        )
        .unwrap();
        assert!(output(placed));

        // A region operation whose regions request no placement, and an operation without regions, leave the
        // commitment of their outputs to their inputs.
        let unplaced = predicate.condition(|value| Ok(value), |value| Ok(value), input.clone()).unwrap();
        assert!(!output(unplaced));
        let constrained = input.constrain_sharding(target.sharding()).unwrap();
        assert!(!output(constrained));
    }

    #[test]
    fn test_session_bind_rejects_moves_of_region_inputs_onto_another_logical_mesh() {
        // Regions that request a named mesh of one device cannot move an uncommitted value whose type tracks a
        // different mesh. An uncommitted anonymous input has no sharding in its type and can follow the region.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let named = LogicalMesh::new(vec![MeshAxis::new("a", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let second = Device::from_pjrt(&client.addressable_devices().unwrap()[1]).unwrap();
        let target =
            Placement::new(DeviceMesh::new(named.clone(), vec![second]).unwrap(), Sharding::replicated(named, 0))
                .unwrap();
        let scalar = ArrayType::scalar(DataType::F32);
        let input = Array::from_host_buffer(&session, scalar.clone(), None, None, 7f32.to_ne_bytes()).unwrap();
        let first = input.mesh().devices()[0];
        let other = LogicalMesh::new(vec![MeshAxis::new("b", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let other = DeviceMesh::new(other, vec![first]).unwrap();
        let named_input = Value::Array(
            Array::from_host_buffer(&session, scalar, other, None, 7f32.to_ne_bytes())
                .unwrap()
                .with_committed(false),
        );
        let predicate = Value::Array(
            Array::from_host_buffer(&session, ArrayType::scalar(DataType::Boolean), None, None, [1]).unwrap(),
        );
        assert_eq!(
            predicate
                .condition(|value| value.place(&target, None), |value| value.place(&target, None), named_input)
                .unwrap_err()
                .to_string(),
            "the regions of an eager `condition` request the mesh `['a'=1:explicit]`, but its uncommitted input #1 is over \
             the mesh `['b'=1:explicit]`, for whose type the regions were traced; place the input on the mesh \
             `['a'=1:explicit]` before the operation, or place the value onto a device in the regions",
        );
        let output = predicate
            .condition(|value| value.place(&target, None), |value| value.place(&target, None), Value::Array(input))
            .unwrap();
        assert_eq!(program_array(&output).mesh().devices(), [second]);
    }

    #[test]
    fn test_session_bind_runs_regions_on_the_devices_that_they_request() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let upload = |r#type: ArrayType, bytes: Vec<u8>| {
            Value::Array(Array::from_host_buffer(&session, r#type, None, None, bytes).unwrap())
        };
        let scalar = |value: f32| upload(ArrayType::scalar(DataType::F32), value.to_ne_bytes().to_vec());
        let input = scalar(7.0);
        let predicate = upload(ArrayType::scalar(DataType::Boolean), vec![1]);
        let devices = program_array(&input).mesh().devices().to_vec();
        let client_devices = client.addressable_devices().unwrap();
        assert_eq!(devices, vec![Device::from_pjrt(&client_devices[0]).unwrap()]);
        assert!(!program_array(&input).is_committed());
        let other_device = Device::from_pjrt(&client_devices[1]).unwrap();
        let target_on = |device: Device| {
            let array = program_array(&input);
            let mesh = DeviceMesh::new(array.mesh().logical_mesh().clone(), vec![device]).unwrap();
            Placement::new(mesh, array.sharding().clone()).unwrap()
        };
        let target = target_on(other_device);
        let read = |value: &Value| {
            let array = program_array(value);
            let values = array.copy_to_host().unwrap().elements::<f32>().unwrap();
            (array.mesh().devices().to_vec(), array.is_committed(), values)
        };
        let expected = (vec![other_device], true, vec![7.0]);

        // Without committed inputs, an operation whose regions place a value onto other devices runs on them, as
        // JAX runs a `lax.cond` over an uncommitted predicate and value whose branches both `device_put` the value
        // onto another device, and commits its outputs there.
        let placed = predicate
            .condition(|value| value.place(&target, None), |value| value.place(&target, None), input.clone())
            .unwrap();
        assert_eq!(read(&placed), expected);
        let (placed, ()) = scan(
            |_, carry, ()| Ok((carry.place(&target, None)?, ())),
            input.clone(),
            (),
            ScanOptions::new().with_iteration_count(2usize),
        )
        .unwrap();
        assert_eq!(read(&placed), expected);
        let (count, _, placed) = r#while(
            |(count, limit, _)| count.less_than(&limit),
            |(count, limit, value)| Ok((count.add(&count)?, limit, value.place(&target, None)?)),
            (scalar(1.0), scalar(2.0), input.clone()),
            WhileOptions::new(),
        )
        .unwrap();
        assert_eq!(read(&placed), expected);
        assert_eq!(read(&count), (vec![other_device], true, vec![2.0]));

        // Committed inputs keep deciding where the operation runs, so a region that places a value elsewhere is
        // rejected when the operation is compiled.
        let committed_input = Value::Array(program_array(&input).clone().with_committed(true));
        let committed_predicate = Value::Array(program_array(&predicate).clone().with_committed(true));
        let error = committed_predicate
            .condition(|value| value.place(&target, None), |value| value.place(&target, None), committed_input)
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "cannot `place` a value on the devices [1] of mesh `['device'=1:auto]` inside a program compiled for \
             the devices [0] of mesh `['device'=1:auto]`",
        );

        // Regions that request placements onto devices that do not form one mesh are rejected.
        let error = predicate
            .condition(
                |value| value.place(&target, None),
                |value| value.place(&target_on(devices[0]), None),
                input.clone(),
            )
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "cannot lower `place`: it requests a placement onto the devices [0], while another placement request of the \
             same program names the devices [1], and the two do not form one mesh",
        );
    }

    #[test]
    fn test_session_bind_ignores_the_bodies_of_scans_without_iterations() {
        // Lowering emits nothing of the body of a scan that admits no iteration (refer to `omits_regions`), so the
        // placement requests of that body select no devices for an eager scan, which runs on the devices of its inputs
        // and leaves its outputs uncommitted like them, as the compiled scan and eager and compiled JAX do, both when
        // the requests do not form one mesh and when a request would move an unchanged carry. A scan that iterates
        // still runs on the devices that its body requests and rejects requests that do not form one mesh.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![devices[0]]).unwrap();
        let carry_type = ArrayType::new_static(DataType::I32, [2]);
        let carry = Array::from_host_buffer(&session, carry_type.clone(), None, None, values_to_bytes(&[-7i32, 21]));
        let carry = carry.unwrap();
        let facts = |array: &Array| (array.mesh().devices()[0].id(), array.is_committed());
        let carry_facts = |array: &Array| (facts(array), array.copy_to_host().unwrap().elements::<i32>().unwrap());
        let conflict = "cannot lower `place`: it requests a placement onto the devices [1], while another placement \
                        request of the same program names the devices [0], and the two do not form one mesh";
        let outside = "cannot `place` a value on the device 1 inside a program compiled for the devices [0] of \
                       mesh `['device'=1:auto]`";
        for length in [0usize, 1] {
            let slices_type = ArrayType::new_static(DataType::F32, [length, 4]);
            let slices = Array::from_host_buffer(&session, slices_type.clone(), None, None, vec![0; length * 16]);
            let slices = slices.unwrap();
            assert!(!slices.is_committed() && !carry.is_committed());

            // The body places each slice on both devices.
            let eager = scan(
                |_, (), slice| Ok(((), (slice.clone().place(&devices[0], None)?, slice.place(&devices[1], None)?))),
                (),
                slices.clone(),
                ScanOptions::new(),
            )
            .map(|((), (first, second))| (facts(&first), facts(&second)))
            .map_err(|error| error.to_string());
            let compiled: Result<CompiledFunction<ArrayType, (ArrayType, ArrayType)>, _> = compile(
                |slices: CompileTracer| {
                    scan(
                        |_, (), slice| {
                            Ok(((), (slice.clone().place(&devices[0], None)?, slice.place(&devices[1], None)?)))
                        },
                        (),
                        slices,
                        ScanOptions::new(),
                    )
                    .unwrap()
                    .1
                },
                slices_type.clone(),
                &session,
                Options::new(mesh.clone()),
            );
            let compiled = compiled
                .and_then(|function| function.executable().execute(&session, slices.clone()))
                .map(|(first, second)| (facts(&first).0, facts(&second).0))
                .map_err(|error| error.to_string());
            if length == 0 {
                assert_eq!(eager, Ok(((0, false), (0, false))));
                assert_eq!(compiled, Ok((0, 0)));
            } else {
                assert_eq!(eager, Err(conflict.to_string()));
                assert_eq!(compiled, Err(outside.to_string()));
            }

            // The body places each slice on the second device and returns the carry unchanged.
            let eager = scan(
                |_, carry, slice| Ok((carry, slice.place(&devices[1], None)?)),
                carry.clone(),
                slices.clone(),
                ScanOptions::new(),
            )
            .map(|(carry, placed)| (carry_facts(&carry), facts(&placed)))
            .map_err(|error| error.to_string());
            let compiled: Result<CompiledFunction<(ArrayType, ArrayType), (ArrayType, ArrayType)>, _> = compile(
                |(carry, slices): (CompileTracer, CompileTracer)| {
                    scan(
                        |_, carry, slice| Ok((carry, slice.place(&devices[1], None)?)),
                        carry,
                        slices,
                        ScanOptions::new(),
                    )
                    .unwrap()
                },
                (carry_type.clone(), slices_type),
                &session,
                Options::new(mesh.clone()),
            );
            let compiled = compiled
                .and_then(|function| function.executable().execute(&session, (carry.clone(), slices)))
                .map(|(carry, placed)| (carry_facts(&carry).0.0, carry_facts(&carry).1, facts(&placed).0))
                .map_err(|error| error.to_string());
            if length == 0 {
                assert_eq!(eager, Ok((((0, false), vec![-7, 21]), (0, false))));
                assert_eq!(compiled, Ok((0, vec![-7, 21], 0)));
            } else {
                assert_eq!(eager, Ok((((1, true), vec![-7, 21]), (1, true))));
                assert_eq!(compiled, Err(outside.to_string()));
            }
        }
    }

    #[test]
    fn test_session_bind_rejects_managed_callbacks() {
        let session = Session::builder().client(execution_client()).build().unwrap();
        let _guard = EffectCallbackGuard::enter();
        assert!(matches!(
            session.bind(OneOperation::new(ArrayType::scalar(DataType::F32)), Vec::new(), &[]),
            Err(ProgramError::InvalidArgument { message })
                if message == "execution and effect barriers cannot be entered from a managed callback",
        ));
    }

    #[test]
    fn test_session_bind_identity_rejects_unrepresentable_type() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let array_type = ArrayType::scalar(DataType::Token);

        assert!(matches!(
            session.bind(OneOperation::new(array_type.clone()), Vec::new(), &[]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "data type `token` cannot represent one"
        ));
    }

    #[test]
    fn test_session_bind_identity_rejects_attached_regions() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh);
        let array_type = ArrayType::scalar(DataType::F32);
        let operations = [
            Operation::provide(ZeroOperation::new(Type::Array(array_type.clone())), &[]).unwrap(),
            OneOperation::new(array_type).into(),
        ];

        for operation in operations {
            let name = operation.name();
            let attached_region = ProgramBuilder::<Constant, Operation>::new()
                .build::<Vec<Constant>, Vec<Constant>>(Vec::new(), Vec::new(), Vec::new())
                .unwrap();
            assert_eq!(
                session.bind(operation, vec![attached_region], &[]),
                Err(ProgramError::MalformedProgram(format!(
                    "operation `{name}` declares no region slots but 1 regions were attached",
                ))),
            );
        }
    }

    #[test]
    fn test_session_bind_rejects_unresolved_references_before_special_cases_or_program_construction() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        // Top-level reference operations execute eagerly on their handles on the host, so they validate their inputs
        // like the core reference implementations do. The `values` tests cover their full lifecycle.
        assert_eq!(
            session.bind(Operation::ReferenceNew(ReferenceNewOperation::new()), Vec::new(), &[]),
            Err(ProgramError::InvalidInputCount { expected: 1, actual: 0 }),
        );

        let reference =
            Value::Reference(Reference::new(ArrayReference::new(f32_vector(&session, &mesh, &[1.0])), session.clone()));
        assert_eq!(
            session.bind(AddOperation::new(), Vec::new(), &[reference]),
            Err(ProgramError::UnsupportedOperation {
                message: "eager XLA execution lowers each operation and cannot bind a reference input; discharge \
                          references before lowering"
                    .to_string(),
            }),
        );

        // State carried by regions must be rejected too. Control-flow operations report pure intrinsic effects, so the
        // guard also scans the closures of their attached regions to see a reference operation inside a loop body.
        let condition = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let predicate = builder
                .add_instruction(ZeroOperation::new(ArrayType::scalar(DataType::Boolean)), Vec::new(), Vec::new(), None)
                .unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![predicate], Vec::new(), vec![Placeholder])
                .unwrap()
        };
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let state = builder
                .add_instruction(ZeroOperation::new(ArrayType::scalar(DataType::F32)), Vec::new(), Vec::new(), None)
                .unwrap()[0];
            let reference =
                builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![state], None).unwrap()[0];
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap();
            builder.build::<Vec<Constant>, Vec<Constant>>(Vec::new(), Vec::new(), Vec::new()).unwrap()
        };
        assert_eq!(
            session.bind(Operation::While(WhileOperation::new()), vec![condition, body], &[]),
            Err(ProgramError::UnsupportedOperation {
                message: "`while` carries reference state that XLA eager execution cannot lower; discharge \
                          references before lowering"
                    .to_string(),
            }),
        );

        // Reference state confined to a dormant custom derivative rule region is admitted, because lowering emits only
        // the computation regions of an application, and the compiler admits such a program as well. The rule would
        // only run under a transform, which discharges or rejects its references itself.
        let input = f32_scalar(&session, &mesh, 2.0);
        let input_type = input.r#type().into_owned();
        let primal = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let state = builder.add_input(input_type.clone().into());
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![state], vec![Placeholder; 1], vec![Placeholder; 1])
                .unwrap()
        };
        let rule = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let state = builder.add_input(input_type.clone().into());
            let state_tangent = builder.add_input(input_type.clone().into());
            let reference =
                builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![state], None).unwrap()[0];
            let output =
                builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(
                    vec![output, state_tangent],
                    vec![Placeholder; 2],
                    vec![Placeholder; 2],
                )
                .unwrap()
        };
        let outputs = session
            .bind(
                Operation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, false)),
                vec![primal.clone(), rule],
                &[Value::Array(input.clone())],
            )
            .unwrap();
        assert_eq!(read_sharded_f32_array(program_array(&outputs[0])), vec![2.0]);

        // The same holds for a pure capture of a reference type in the dormant rule, without an `OrderedState` effect.
        let pure_reference_rule = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let state = builder.add_input(input_type.clone().into());
            let state_tangent = builder.add_input(input_type.into());
            builder.add_constant(Constant::Captured(CaptureReference::new(
                0,
                Type::Reference(ReferenceType::new(ArrayType::scalar(DataType::F32))),
            )));
            builder
                .build::<Vec<Constant>, Vec<Constant>>(
                    vec![state, state_tangent],
                    vec![Placeholder; 2],
                    vec![Placeholder; 2],
                )
                .unwrap()
        };
        let outputs = session
            .bind(
                Operation::Composite(CompositeOperation::from_rule_regions(CompositeJvpRule::Explicit, false)),
                vec![primal, pure_reference_rule],
                &[Value::Array(input)],
            )
            .unwrap();
        assert_eq!(read_sharded_f32_array(program_array(&outputs[0])), vec![2.0]);

        // Lowering emits nothing of the body of a scan that admits no iteration (refer to `omits_regions`), so
        // reference state there is admitted and the scan returns its initial carry, while the same body is rejected
        // when the scan iterates.
        let input = f32_scalar(&session, &mesh, 2.0);
        let scalar_type = input.r#type().into_owned();
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            builder.add_input(ArrayType::scalar(DataType::I64).into());
            let state = builder.add_input(scalar_type.into());
            let reference =
                builder.add_instruction(ReferenceNewOperation::new(), Vec::new(), vec![state], None).unwrap()[0];
            let output =
                builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 2], vec![Placeholder])
                .unwrap()
        };
        let scan = |length: usize| {
            let operation = Operation::Scan(ScanOperation::new(1, length));
            session.bind(operation, vec![body.clone()], &[Value::Array(input.clone())])
        };
        assert_eq!(read_sharded_f32_array(program_array(&scan(0).unwrap()[0])), vec![2.0]);
        assert_eq!(
            scan(1),
            Err(ProgramError::UnsupportedOperation {
                message: "`scan` carries reference state that XLA eager execution cannot lower; discharge references \
                          before lowering"
                    .to_string(),
            }),
        );
    }

    #[test]
    fn test_session_bind_dimension_operations_run_on_the_host_without_compilation() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh);
        let left = DimensionValue::constant(2).unwrap();
        let right = DimensionValue::constant(3).unwrap();
        let add = DimensionAddOperation::new(left.r#type().as_ref(), right.r#type().as_ref()).unwrap();

        let output = session
            .bind(
                Operation::Dimension(DimensionOperation::Add(add)),
                Vec::new(),
                &[
                    Value::Dimension(Dimension::new(left, session.clone())),
                    Value::Dimension(Dimension::new(right, session.clone())),
                ],
            )
            .unwrap()
            .remove(0);
        let Value::Dimension(output) = output else {
            panic!("dimension arithmetic must produce a dimension value");
        };
        assert_eq!(output.value().extent(), 5);
        assert_eq!(session.cached_program_count(), 0);

        let scalar = session
            .bind(DimensionToScalarOperation, Vec::new(), &[Value::Dimension(output.clone())])
            .unwrap()
            .remove(0);
        let Value::Array(scalar) = scalar else {
            panic!("dimension_to_scalar must produce an array");
        };
        assert_eq!(read_first_shard::<i64>(client, &scalar), vec![5]);
        assert_eq!(session.cached_program_count(), 0);

        let from_scalar = session
            .bind(DimensionFromScalarOperation::new(output.r#type().into_owned()), Vec::new(), &[Value::Array(scalar)])
            .unwrap()
            .remove(0);
        let Value::Dimension(from_scalar) = from_scalar else {
            panic!("dimension_from_scalar must produce a dimension value");
        };
        assert_eq!(from_scalar.value().extent(), 5);
        assert_eq!(session.cached_program_count(), 0);
    }

    #[test]
    fn test_session_bind_uploads_literal_constants_without_compilation() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();

        // A literal is uploaded from its host bytes, which hold one element per byte for the sub-byte data types.
        let outputs = session
            .bind(ConstantOperation::new(CoreArray::vector(vec![1.5f32, -2.0, 0.25]).unwrap()), Vec::new(), &[])
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![1.5, -2.0, 0.25]);
        let predicates = session
            .bind(ConstantOperation::new(CoreArray::vector(vec![true, false]).unwrap()), Vec::new(), &[])
            .unwrap();
        assert_eq!(read_booleans(client, program_array(&predicates[0])), vec![true, false]);
        let nibbles = CoreArray::vector(vec![i4::new(-8).unwrap(), i4::new(7).unwrap()]).unwrap();
        let nibbles = session.bind(ConstantOperation::new(nibbles), Vec::new(), &[]).unwrap();
        assert_eq!(program_array(&nibbles[0]).data_type(), DataType::I4);
        assert_eq!(program_array(&nibbles[0]).copy_to_host_bytes().unwrap(), vec![0x08, 0x07]);

        // A literal with a layout is stored in the order of that layout and is uploaded in logical row-major order.
        let layout = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        let r#type = ArrayType::new_static(DataType::F64, [2, 3]).with_layout(layout.clone());
        let literal = CoreArray::from_elements(r#type, &[1f64, 2., 3., 4., 5., 6.]).unwrap();
        assert_ne!(literal.storage_bytes(), literal.logical_bytes().as_slice());
        let outputs = session.bind(ConstantOperation::new(literal), Vec::new(), &[]).unwrap();
        assert_eq!(program_array(&outputs[0]).layout(), Some(&layout));
        assert_eq!(
            program_array(&outputs[0]).copy_to_host().unwrap().elements::<f64>().unwrap(),
            vec![1., 2., 3., 4., 5., 6.],
        );

        // None of the literals above compiled a program, and a literal takes no inputs.
        assert_eq!((session.state.eager_dispatch_cache.len(), session.cached_program_count()), (0, 0));
        assert_eq!(
            session.bind(ConstantOperation::new(CoreArray::scalar(1f32).unwrap()), Vec::new(), &outputs),
            Err(ProgramError::InvalidInputCount { expected: 0, actual: 1 }),
        );

        // Every value that `Fill` is given therefore shares the one program that broadcasts its literal.
        let context = ProjectedContext::<Session, ArrayType>::new(session.clone());
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        assert_eq!(read_first_shard::<f32>(client, &context.fill(&r#type, 2.5f32).unwrap()), vec![2.5, 2.5]);
        assert_eq!(read_first_shard::<f32>(client, &context.fill(&r#type, 3.5f32).unwrap()), vec![3.5, 3.5]);
        assert_eq!(session.cached_program_count(), 1);
    }

    #[test]
    fn test_session_bind_place() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let first_mesh = DeviceMesh::new(logical_mesh.clone(), vec![devices[0]]).unwrap();
        let second_mesh = DeviceMesh::new(logical_mesh.clone(), vec![devices[1]]).unwrap();
        let replicated = Sharding::replicated(logical_mesh, 1);
        let input = f32_vector(&session, &first_mesh, &[1.0, 2.0, 3.0, 4.0]);
        let source = Placement::new(first_mesh.clone(), replicated.clone()).unwrap();
        let output_type = |operation: PlaceOperation| operation.infer_output_types(&[input.r#type().into_owned()], &[]);

        // The array moves to the device of the target mesh, and its type is the one that type inference returns.
        let target = Placement::new(second_mesh.clone(), replicated.clone()).unwrap();
        let moved = input.place(&target, None).unwrap();
        assert_eq!(moved.mesh(), &second_mesh);
        assert_eq!(moved.sharding(), &replicated);
        assert_eq!(
            vec![moved.r#type().into_owned()],
            output_type(PlaceOperation::new(target.clone(), source.clone())).unwrap(),
        );
        assert_eq!(moved.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);

        // A target memory is recorded in the type of the output and selects the memory of its buffers.
        let memory = Memory::Host { pinned: true };
        let pinned = input.place(&target.clone().with_memory(memory), None).unwrap();
        assert_eq!(pinned.r#type().memory(), memory);
        assert_eq!(pinned.shards()[0].buffer().unwrap().memory().unwrap().kind().unwrap(), "pinned_host");
        assert_eq!(pinned.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);

        // A target over both devices replicates the array on them.
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let target = Placement::new(mesh.clone(), Sharding::replicated(mesh.logical_mesh().clone(), 1)).unwrap();
        let replicated = input.place(&target, None).unwrap();
        assert_eq!(replicated.mesh(), &mesh);
        assert_eq!(read_first_shard::<f32>(client, &replicated), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(replicated.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);

        // Whole shards moved in all of the placements above, so none of them compiled a program.
        assert_eq!((session.state.eager_dispatch_cache.len(), session.cached_program_count()), (0, 0));

        // The array is moved from where it actually lives, whatever devices the source names.
        let other_source = Placement::new(second_mesh.clone(), source.sharding().clone()).unwrap();
        assert_eq!(input.place(&target, Some(&other_source)).unwrap().mesh(), &mesh);
        assert_eq!(input.place(&target, Some(&source)).unwrap().mesh(), &mesh);

        // A layout that the target omits is kept, also when the shards themselves change.
        let layout = Layout::Tiled(TiledLayout::new(vec![0], vec![]));
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let sharded = Array::from_host_buffer(
            &session,
            ArrayType::new_static(DataType::F32, [4]).with_layout(layout.clone()),
            mesh.clone(),
            Some(sharding.clone()),
            values_to_bytes(&[1f32, 2.0, 3.0, 4.0]),
        )
        .unwrap();
        let target =
            Placement::new(first_mesh.clone(), Sharding::replicated(first_mesh.logical_mesh().clone(), 1)).unwrap();
        let gathered = sharded.place(&target, None).unwrap();
        assert_eq!(gathered.mesh(), &first_mesh);
        assert_eq!(gathered.layout(), Some(&layout));
        assert_eq!(
            vec![gathered.r#type().into_owned()],
            PlaceOperation::new(target, Placement::new(mesh, sharding).unwrap().with_layout(layout))
                .infer_output_types(&[sharded.r#type().into_owned()], &[])
                .unwrap(),
        );
        assert_eq!(gathered.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_session_bind_place_commits_outputs_with_a_target() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let input = Array::from_host_buffer(&session, r#type, None, None, values_to_bytes(&[1f32, 2.])).unwrap();
        let target = Placement::new(input.mesh().clone(), input.sharding().clone()).unwrap();
        let place = |operation: PlaceOperation, input: &Array| {
            let outputs = session.bind(operation, Vec::new(), &[Value::Array(input.clone())]).unwrap();
            program_array(&outputs[0]).clone()
        };
        assert!(!input.is_committed());

        // A placement with a target commits its output, even one that leaves the array where it is.
        assert!(place(PlaceOperation::new(target.clone(), None), &input).is_committed());
        assert!(place(PlaceOperation::new(target, None).with_may_alias(false), &input).is_committed());

        // A placement without a target keeps the commitment of its input, also when it copies the input.
        assert!(!place(PlaceOperation::new(None, None), &input).is_committed());
        assert!(!place(PlaceOperation::new(None, None).with_may_alias(false), &input).is_committed());
        let committed = input.with_committed(true);
        assert!(place(PlaceOperation::new(None, None), &committed).is_committed());
    }

    #[test]
    fn test_session_bind_place_may_alias() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let first_mesh = DeviceMesh::new(logical_mesh.clone(), vec![mesh.devices()[0]]).unwrap();
        let input = f32_vector(&session, &first_mesh, &[1.0, 2.0, 3.0, 4.0]);
        let place = |target: &Placement, may_alias: bool| {
            let target = PlacementRequest::Resolved(target.clone());
            <Array as CoreValue>::Dispatch::place(&input, Some(&target), None, may_alias).unwrap()
        };
        let shares_input_buffer = |array: &Array| {
            array
                .shards()
                .iter()
                .map(|shard| Arc::ptr_eq(shard.buffer().unwrap(), input.shards()[0].buffer().unwrap()))
                .collect::<Vec<_>>()
        };

        // A placement that leaves the array where it is returns the array itself unless it must not alias its input,
        // in which case it returns a copy of its buffers with the same type, placement, and values.
        let target = Placement::new(first_mesh.clone(), Sharding::replicated(logical_mesh, 1)).unwrap();
        assert_eq!(shares_input_buffer(&place(&target, true)), vec![true]);
        let copied = place(&target, false);
        assert_eq!(copied.r#type(), input.r#type());
        assert_eq!(copied.mesh(), &first_mesh);
        assert_eq!(shares_input_buffer(&copied), vec![false]);
        assert_eq!(copied.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);

        // A shard that stays on its device keeps the buffer of the input unless the output must not alias its input.
        let target = Placement::new(mesh.clone(), Sharding::replicated(mesh.logical_mesh().clone(), 1)).unwrap();
        assert_eq!(shares_input_buffer(&place(&target, true)), vec![true, false]);
        let copied = place(&target, false);
        assert_eq!(copied.mesh(), &mesh);
        assert_eq!(shares_input_buffer(&copied), vec![false, false]);
        assert_eq!(read_first_shard::<f32>(client, &copied), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(copied.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_session_bind_place_device_target() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let first_mesh = DeviceMesh::new(logical_mesh.clone(), vec![mesh.devices()[0]]).unwrap();
        let second_mesh = DeviceMesh::new(logical_mesh.clone(), vec![mesh.devices()[1]]).unwrap();
        let replicated = Sharding::replicated(logical_mesh, 1);
        let unreduced = replicated.clone().with_unreduced_axes(["x"]).unwrap();
        let r#type = ArrayType::new_static(DataType::F32, [2]).with_sharding(unreduced).unwrap();
        let replicated_type = ArrayType::new_static(DataType::F32, [2]).with_sharding(replicated.clone()).unwrap();
        let bytes = values_to_bytes::<f32>(&[1.0, 2.0]);
        let input =
            Array::from_host_buffer(&session, r#type.clone(), first_mesh.clone(), None, bytes.as_slice()).unwrap();
        let place = |target: PlacementRequest, input: &Array| {
            let outputs = session.bind(PlaceOperation::new(target, None), Vec::new(), &[Value::Array(input.clone())]);
            outputs.map(|mut outputs| {
                let Value::Array(output) = outputs.remove(0) else {
                    unreachable!("placements of arrays return arrays");
                };
                output
            })
        };
        let inferred = |target: PlacementRequest| {
            PlaceOperation::new(target, None).infer_output_types(&[r#type.clone()], &[]).unwrap().remove(0)
        };

        // The array keeps its logical mesh and its sharding without its pending reduction along `x`, which one device
        // completes, and, without a memory in the target, its memory, on its own device and on another device. That is
        // the type that the type rule of a device target records, so the output can be reduced no further and `exp`
        // applies to it, and it is how a bare device destination of `Session::place` places the array.
        let output = place(PlacementRequest::from(mesh.devices()[0]), &input).unwrap();
        assert_eq!(output.r#type().as_ref(), &replicated_type);
        assert_eq!(output.r#type().into_owned(), inferred(PlacementRequest::from(mesh.devices()[0])));
        assert_eq!(output.mesh(), &first_mesh);
        assert_eq!(output.sharding(), &replicated);
        assert!(output.is_committed());
        assert_eq!(output.shards()[0].copy_to_host_bytes().unwrap(), bytes);
        let memory = Memory::Host { pinned: true };
        let target = PlacementRequest::Device { device: mesh.devices()[1], memory: Some(memory), layout: None };
        let output = place(target.clone(), &input).unwrap();
        assert_eq!(output.r#type().as_ref(), &replicated_type.clone().with_memory(memory));
        assert_eq!(output.r#type().into_owned(), inferred(target));
        assert_eq!(output.mesh(), &second_mesh);
        assert_eq!(output.sharding(), &replicated);
        assert!(output.is_committed());
        assert_eq!(output.shards()[0].copy_to_host_bytes().unwrap(), bytes);
        let output = place(PlacementRequest::from(mesh.devices()[1]), &input).unwrap();
        let direct = session.place(input.clone(), PlacementOptions::to(mesh.devices()[1])).unwrap();
        assert_eq!(
            (output.mesh(), output.sharding(), output.r#type()),
            (direct.mesh(), direct.sharding(), direct.r#type()),
        );
        assert_eq!((output.mesh(), output.sharding()), (&second_mesh, &replicated));
        let exponential = output.exp().unwrap().copy_to_host().unwrap();
        assert_eq!(exponential.elements::<f32>().unwrap(), vec![1f32.exp(), 2f32.exp()]);

        // An array on more devices cannot keep its sharding on one device, so it is gathered onto the target device,
        // as a bare device destination of `Session::place` gathers it.
        let input = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let output = place(PlacementRequest::from(mesh.devices()[0]), &input).unwrap();
        assert_eq!(output.mesh().devices(), &mesh.devices()[..1]);
        assert!(output.sharding().is_replicated());
        assert!(output.is_committed());
        assert_eq!(output.shards().len(), 1);
        assert_eq!(output.shards()[0].copy_to_host_bytes().unwrap(), bytes);
    }

    #[test]
    fn test_session_bind_place_in_place_target() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = two_device_mesh(client, MeshAxisType::Explicit);
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let r#type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding.clone()).unwrap();
        let bytes = values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]);
        let input = Array::from_host_buffer(&session, r#type.clone(), mesh.clone(), None, bytes.as_slice()).unwrap();
        let place = |target: PlacementRequest, input: &Array| {
            let outputs = session.bind(PlaceOperation::new(target, None), Vec::new(), &[Value::Array(input.clone())]);
            outputs.map(|mut outputs| {
                let Value::Array(output) = outputs.remove(0) else {
                    unreachable!("placements of arrays return arrays");
                };
                output
            })
        };

        // The array keeps its mesh and its sharding, and its buffers move to the memory that the target names, which
        // is the type that the type rule of an in-place target records and how a bare memory destination of
        // `Session::place` places the array. The output is committed.
        let pinned = Memory::Host { pinned: true };
        let target = PlacementRequest::from(pinned);
        let output = place(target.clone(), &input).unwrap();
        assert_eq!(output.r#type().as_ref(), &r#type.clone().with_memory(pinned));
        assert_eq!(
            output.r#type().into_owned(),
            PlaceOperation::new(target, None).infer_output_types(&[r#type.clone()], &[]).unwrap().remove(0),
        );
        assert_eq!(output.mesh(), &mesh);
        assert_eq!(output.sharding(), &sharding);
        assert!(output.is_committed());
        for shard in output.shards() {
            assert_eq!(shard.buffer().unwrap().memory().unwrap().kind().unwrap(), "pinned_host");
        }
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        let direct = session.place(input.clone(), PlacementOptions::to(pinned)).unwrap();
        assert_eq!(
            (output.mesh(), output.sharding(), output.r#type()),
            (direct.mesh(), direct.sharding(), direct.r#type()),
        );

        // Without a memory, the array keeps its own memory, here the memory that the first placement selected.
        let layout = Layout::Tiled(TiledLayout::new(vec![0], vec![]));
        let output = place(PlacementRequest::InPlace { memory: None, layout: Some(layout.clone()) }, &output).unwrap();
        assert_eq!(output.r#type().as_ref(), &r#type.with_memory(pinned).with_layout(layout));
        assert_eq!(output.mesh(), &mesh);
        assert_eq!(output.sharding(), &sharding);
        assert_eq!(output.shards()[0].buffer().unwrap().memory().unwrap().kind().unwrap(), "pinned_host");
        assert_eq!(output.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_session_bind_place_rejects_arrays_of_other_clients() {
        // Both clients have a device with ID 0, so only the identity of the client tells the two arrays apart.
        let client = cpu_client(1);
        let other_client = other_cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let other_session = Session::builder().client(other_client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let other_mesh = domain_mesh(other_client, "x", 1);
        assert_eq!(mesh, other_mesh);
        let target = Placement::new(mesh.clone(), Sharding::replicated(mesh.logical_mesh().clone(), 1)).unwrap();
        let input = f32_vector(&other_session, &other_mesh, &[1.0, 2.0]);
        assert_eq!(
            session.bind(PlaceOperation::new(target, None), Vec::new(), &[Value::Array(input)]),
            Err(ProgramError::InvalidArgument {
                message: "received incompatible devices for eager XLA execution: input #0 is owned by a different \
                          PJRT client than this session's client"
                    .to_owned(),
            }),
        );
    }

    #[test]
    fn test_session_bind_mixed_shape_operations_specialize_dimensions_and_share_the_array_kernel_cache() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let input = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        let extent = session
            .bind(
                DimensionSizeOperation::new(input.r#type().as_ref(), 0).unwrap(),
                Vec::new(),
                &[Value::Array(input.clone())],
            )
            .unwrap()
            .remove(0);
        let Value::Dimension(extent) = extent else {
            panic!("dimension_size must produce a dimension value");
        };
        assert_eq!(extent.value().extent(), 6);
        assert_eq!(session.cached_program_count(), 0);

        let two = DimensionValue::constant(2).unwrap();
        let division = DimensionDivOperation::new(extent.r#type().as_ref(), two.r#type().as_ref()).unwrap();
        let three = session
            .bind(
                Operation::Dimension(DimensionOperation::Div(division)),
                Vec::new(),
                &[Value::Dimension(extent), Value::Dimension(Dimension::new(two.clone(), session.clone()))],
            )
            .unwrap()
            .remove(0);
        let Value::Dimension(three) = three else {
            panic!("dimension division must produce a dimension value");
        };
        assert_eq!(three.value().extent(), 3);
        assert_eq!(session.cached_program_count(), 0);

        let reshape_inputs = [
            Value::Array(input),
            Value::Dimension(Dimension::new(two.clone(), session.clone())),
            Value::Dimension(three.clone()),
        ];
        let reshaped = session.bind(DynamicReshapeOperation::new(), Vec::new(), &reshape_inputs).unwrap().remove(0);
        assert_eq!(program_array(&reshaped).shape().as_slice(), &[2, 3]);
        assert_eq!(session.cached_program_count(), 1);

        let four = DimensionValue::constant(4).unwrap();
        let broadcast_inputs = [
            reshaped,
            Value::Dimension(Dimension::new(four, session.clone())),
            Value::Dimension(Dimension::new(two, session.clone())),
            Value::Dimension(three),
        ];
        let broadcast = session
            .bind(DynamicBroadcastOperation::new(vec![1, 2]), Vec::new(), &broadcast_inputs)
            .unwrap()
            .remove(0);
        assert_eq!(program_array(&broadcast).shape().as_slice(), &[4, 2, 3]);
        assert_eq!(
            read_first_shard::<f32>(client, program_array(&broadcast)),
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0].repeat(4)
        );
        assert_eq!(session.cached_program_count(), 2);

        let repeated = session
            .bind(DynamicBroadcastOperation::new(vec![1, 2]), Vec::new(), &broadcast_inputs)
            .unwrap()
            .remove(0);
        assert_eq!(program_array(&repeated).shape().as_slice(), &[4, 2, 3]);
        assert_eq!(session.cached_program_count(), 2);
    }

    #[test]
    fn test_session_bind_executes_dimension_cast() {
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let selected = session.with_new_effect_scope();
        let value = Value::Dimension(Dimension::new(DimensionValue::constant(2).unwrap(), session.clone()));
        let output_type = Type::Dimension(DimensionType::from(CoreDimension::Static(2)));
        for checked in [true, false] {
            let output = if checked {
                value.cast(output_type.clone(), &[])
            } else {
                value.cast_unchecked(output_type.clone(), &[])
            }
            .unwrap();
            assert_eq!(output, value);
            assert!(output.session().is_same_session(&session));
            assert!(shares_effect_scope(output.session(), &session));

            let operation = if checked {
                CastOperation::checked(output_type.clone(), vec![output_type.clone()]).unwrap()
            } else {
                CastOperation::unchecked(output_type.clone(), vec![output_type.clone()]).unwrap()
            };
            let outputs = selected.bind(operation, Vec::new(), std::slice::from_ref(&value)).unwrap();
            assert_eq!(outputs, vec![value.clone()]);
            assert!(shares_effect_scope(outputs[0].session(), &selected));
        }
        assert_eq!(session.cached_program_count(), 0);
    }

    #[test]
    fn test_session_bind_dimension_cast_validates_declared_relationships() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let value = Value::Dimension(Dimension::new(DimensionValue::constant(2).unwrap(), session.clone()));
        let output_type = Type::Dimension(DimensionType::from(CoreDimension::Static(2)));
        let extent = DimensionVariable::new("extent", DimensionBounds::new(0, Some(5)).unwrap());
        let declared_types = vec![
            DimensionType::from(extent.clone()).into(),
            ArrayType::new(DataType::F32, Shape::new(vec![extent.into()])).into(),
        ];
        let valid = Value::Array(f32_vector(&session, &mesh, &[1.0, 2.0]));
        let invalid = Value::Array(f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]));
        for constructor in [CastOperation::checked, CastOperation::unchecked] {
            let operation = constructor(output_type.clone(), declared_types.clone()).unwrap();
            assert_eq!(
                session.bind(operation.clone(), Vec::new(), &[value.clone(), valid.clone()]),
                Ok(vec![value.clone()]),
            );
            assert_eq!(
                session.bind(operation.clone(), Vec::new(), &[value.clone(), invalid.clone()]),
                Err(ProgramError::Type(TypeError::custom(DimensionError::InputDimensionMismatch {
                    dimension: "extent".to_owned(),
                    expected: 2,
                    actual: 3,
                }))),
            );
            assert_eq!(
                session.bind(operation, Vec::new(), std::slice::from_ref(&value)),
                Err(TypeError::invalid("expected 2 inputs but got 1").into()),
            );
            let mismatch = Type::Dimension(DimensionType::from(CoreDimension::Static(3)));
            assert_eq!(
                session.bind(
                    constructor(mismatch, vec![output_type.clone()]).unwrap(),
                    Vec::new(),
                    std::slice::from_ref(&value)
                ),
                Err(TypeError::invalid("`cast` cannot convert type `dimension<2>` to unrelated type `dimension<3>`")
                    .into()),
            );
        }
        let region = ProgramBuilder::<Constant, Operation>::new()
            .build::<Vec<Constant>, Vec<Constant>>(Vec::new(), Vec::new(), Vec::new())
            .unwrap();
        assert_eq!(
            session.bind(
                CastOperation::checked(output_type.clone(), vec![output_type]).unwrap(),
                vec![region],
                &[value],
            ),
            Err(ProgramError::MalformedProgram(
                "operation `cast` declares no region slots but 1 regions were attached".to_owned(),
            )),
        );
        assert_eq!(session.cached_program_count(), 0);
    }

    #[test]
    fn test_session_bind_dimension_cast_preserves_witness_errors() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let value = Value::Dimension(Dimension::new(DimensionValue::constant(2).unwrap(), session.clone()));
        let output_type = Type::Dimension(DimensionType::from(CoreDimension::Static(2)));
        for data_type in [DataType::F32, DataType::Zero] {
            let (event, promise) = client.event(()).unwrap();
            promise.set(Some(ryft_pjrt::Error::invalid_argument("cast witness failed"))).unwrap();
            let bytes = if data_type.is_zero() { Vec::new() } else { values_to_bytes::<f32>(&[1.0, 2.0]) };
            let witness = Value::Array(
                Array::from_host_buffer(&session, ArrayType::new_static(data_type, [2]), mesh.clone(), None, bytes)
                    .unwrap()
                    .with_execution_fence(ExecutionFence::new(vec![event])),
            );
            for checked in [true, false] {
                let wrapped = ArrayIrValue::<Array>::Dimension(DimensionValue::constant(2).unwrap());
                let Value::Array(array) = &witness else { unreachable!() };
                let witnesses = [ArrayIrValue::Array(array.clone())];
                let result = if checked {
                    wrapped.cast(output_type.clone(), &witnesses)
                } else {
                    wrapped.cast_unchecked(output_type.clone(), &witnesses)
                };
                assert_eq!(
                    result,
                    Err(ProgramError::Concretization {
                        message: "host dimension `cast` cannot retain an array witness producer; bind the cast \
                                  through an array IR context"
                            .to_owned(),
                    })
                );
                let result = if checked {
                    value.cast(output_type.clone(), std::slice::from_ref(&witness))
                } else {
                    value.cast_unchecked(output_type.clone(), std::slice::from_ref(&witness))
                };
                assert_eq!(result, Err(ProgramError::InvalidArgument { message: "cast witness failed".to_owned() }),);
            }
        }
        assert_eq!(session.cached_program_count(), 0);
    }

    #[test]
    fn test_session_bind_dispatch_cache_skips_program_construction_and_lowering() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let left = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let right = f32_vector(&session, &mesh, &[3.0, 4.0]);
        let inputs = [Value::Array(left), Value::Array(right)];

        let first = session.bind(Operation::Array(AddOperation::new().into()), Vec::new(), &inputs).unwrap();
        let second = session.bind(Operation::Array(AddOperation::new().into()), Vec::new(), &inputs).unwrap();
        assert_eq!(read_first_shard::<f32>(client, program_array(&first[0])), vec![4.0, 6.0]);
        assert_eq!(read_first_shard::<f32>(client, program_array(&second[0])), vec![4.0, 6.0]);
        let statistics = session.eager_dispatch_statistics();
        assert_eq!((statistics.misses, statistics.hits, statistics.productions), (1, 1, 1));

        // The hit never reached the compilation cache, so it skipped program construction, lowering, and key
        // construction.
        let compilation_statistics = session.compilation_cache().statistics();
        assert_eq!((compilation_statistics.misses, compilation_statistics.memory_hits), (1, 0));
        assert_eq!(compilation_statistics.compilations, 1);
    }

    #[test]
    fn test_session_bind_dispatch_cache_keys_every_lowering_input() {
        let client = cpu_client(2);
        let mesh = domain_mesh(client, "x", 2);
        let session = Session::builder().client(client).build().unwrap();
        fn negate(session: &Session, input: Array) {
            let inputs = [Value::Array(input)];
            session.bind(Operation::Array(NegOperation::new().into()), Vec::new(), &inputs).unwrap();
        }
        let misses = |session: &Session| session.eager_dispatch_statistics().misses;

        let vector = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]);
        negate(&session, vector.clone());
        negate(&session, vector.clone());
        assert_eq!(misses(&session), 1);

        // A different shape, element type, or sharding is a different key. That includes runtime placements over auto
        // mesh axes, which array types do not record.
        negate(&session, f32_vector(&session, &mesh, &[1.0, 2.0]));
        assert_eq!(misses(&session), 2);
        let f64_type = ArrayType::new(DataType::F64, Shape::new(vec![CoreDimension::Static(4)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        negate(
            &session,
            Array::from_host_buffer(&session, f64_type, mesh.clone(), None, values_to_bytes(&[1f64; 4])).unwrap(),
        );
        assert_eq!(misses(&session), 3);
        let sharded = Array::from_host_buffer(
            &session,
            ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(4)])),
            mesh.clone(),
            Some(Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap()),
            values_to_bytes(&[1f32; 4]),
        )
        .unwrap();
        assert_eq!(sharded.r#type(), vector.r#type());
        negate(&session, sharded);
        assert_eq!(misses(&session), 4);

        // Dimension inputs are keyed by their extents, because eager binding bakes them into the built program as
        // constants of exact types. Dynamic reshapes execute on a single device, so this part uses a session with a
        // single device.
        let single_device_client = cpu_client(1);
        let single_device_mesh = domain_mesh(single_device_client, "x", 1);
        let single_device_session = Session::builder().client(single_device_client).build().unwrap();
        let single_device_vector = f32_vector(&single_device_session, &single_device_mesh, &[1.0, 2.0, 3.0, 4.0]);
        let reshape = |rows: &DimensionValue, columns: &DimensionValue| {
            let inputs = [
                Value::Array(single_device_vector.clone()),
                Value::Dimension(Dimension::new(rows.clone(), single_device_session.clone())),
                Value::Dimension(Dimension::new(columns.clone(), single_device_session.clone())),
            ];
            single_device_session.bind(DynamicReshapeOperation::new(), Vec::new(), &inputs).unwrap().remove(0)
        };
        let rows = DimensionValue::constant(2).unwrap();
        let columns = DimensionValue::constant(2).unwrap();
        assert_eq!(program_array(&reshape(&rows, &columns)).shape().as_slice(), &[2, 2]);
        assert_eq!(program_array(&reshape(&rows, &columns)).shape().as_slice(), &[2, 2]);
        assert_eq!(misses(&single_device_session), 1);
        let one = DimensionValue::constant(1).unwrap();
        let four = DimensionValue::constant(4).unwrap();
        assert_eq!(program_array(&reshape(&one, &four)).shape().as_slice(), &[1, 4]);
        assert_eq!(misses(&single_device_session), 2);
        // A separately created dimension value with the same extent, and hence a distinct identity, is the same key.
        let other_rows = DimensionValue::constant(2).unwrap();
        assert_eq!(program_array(&reshape(&other_rows, &columns)).shape().as_slice(), &[2, 2]);
        assert_eq!(misses(&single_device_session), 2);
    }

    #[test]
    fn test_session_bind_dispatch_cache_keys_attached_regions_structurally() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 2);
        let branch = |operation: Operation| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let output = builder.add_instruction(operation, Vec::new(), vec![input, input], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 1], vec![Placeholder; 1])
                .unwrap()
        };
        let inputs = [
            Value::Array(boolean_scalar(&session, &mesh, true)),
            Value::Array(f32_vector(&session, &mesh, &[1.0, 2.0])),
        ];

        // Branches that are rebuilt for every application but are structurally equal share one cache entry.
        for _ in 0..2 {
            let branches = [
                branch(Operation::Array(AddOperation::new().into())),
                branch(Operation::Array(MulOperation::new().into())),
            ];
            let outputs = session.bind(Operation::Condition(ConditionOperation::new()), branches, &inputs).unwrap();
            assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![2.0, 4.0]);
        }
        let statistics = session.eager_dispatch_statistics();
        assert_eq!((statistics.misses, statistics.hits), (1, 1));

        // A structurally different branch is a different key.
        let branches = [
            branch(Operation::Array(SubOperation::new().into())),
            branch(Operation::Array(MulOperation::new().into())),
        ];
        let outputs = session.bind(Operation::Condition(ConditionOperation::new()), branches, &inputs).unwrap();
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![0.0, 0.0]);
        assert_eq!(session.eager_dispatch_statistics().misses, 2);
        assert_eq!(session.compilation_cache().statistics().compilations, 2);
    }

    #[test]
    fn test_session_bind_dispatch_cache_does_not_retain_failures() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let inputs = [
            Value::Array(f32_vector(&session, &mesh, &[1.0, 2.0])),
            Value::Array(f32_vector(&session, &mesh, &[1.0, 2.0, 3.0])),
        ];
        for _ in 0..2 {
            assert_eq!(
                session.bind(Operation::Array(AddOperation::new().into()), Vec::new(), &inputs),
                Err(TypeError::invalid("`add` input types are not broadcast-compatible").into()),
            );
        }
        let statistics = session.eager_dispatch_statistics();
        assert_eq!((statistics.misses, statistics.hits), (2, 0));
        assert_eq!((statistics.productions, statistics.abandoned_productions), (0, 2));
    }

    #[test]
    fn test_session_bind_dispatch_cache_hits_still_validate_placement() {
        let client = execution_client();
        let other_client = other_cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let other_session = Session::builder().client(other_client).build().unwrap();
        let local = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let foreign = f32_vector(&other_session, &mesh, &[3.0, 4.0]);
        let operation = Operation::Array(AddOperation::new().into());
        let local_inputs = [Value::Array(local.clone()), Value::Array(local.clone())];
        session.bind(operation.clone(), Vec::new(), &local_inputs).unwrap();

        // The second input's type and the first input's mesh match the cached entry, so this lookup hits the cache,
        // and placement validation must still reject the foreign input.
        let mixed_inputs = [Value::Array(local), Value::Array(foreign)];
        assert_eq!(
            session.bind(operation, Vec::new(), &mixed_inputs),
            Err(ProgramError::InvalidArgument {
                message: "received incompatible devices for eager XLA execution: input #1 is owned by a different \
                          PJRT client than this session's client"
                    .to_owned(),
            }),
        );
        assert_eq!(session.eager_dispatch_statistics().hits, 1);
    }

    #[test]
    fn test_session_bind_executes_on_the_mesh_of_its_inputs() {
        // An operation executes on the mesh of its array inputs, even when the handle has another default mesh on the
        // same devices, as long as neither mesh has an explicit axis. A named default mesh on other devices rejects an
        // input committed to them (refer to `Session::with_device_mesh`).
        let client = execution_client();
        let default_mesh = domain_mesh(client, "x", 1);
        let input_mesh = domain_mesh(client, "y", 1);
        let domain = ProjectedContext::<Session, ArrayType>::new(
            Session::builder().client(client).build().unwrap().with_device_mesh(default_mesh),
        );
        let input = f32_vector(domain.parent(), &input_mesh, &[1.0, -2.0]);
        let outputs = domain.bind(NegOperation::new(), Vec::new(), &[input]).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].r#type().into_owned(), replicated_vector_type(&input_mesh, 2));
        assert_eq!(outputs[0].mesh(), &input_mesh);
        assert_eq!(read_first_shard::<f32>(client, &outputs[0]), vec![-1.0, 2.0]);

        // The same holds for an input on fewer devices than the default mesh of the handle spans.
        let client = cpu_client(2);
        let default_mesh = two_device_mesh(client, MeshAxisType::Auto);
        let input_mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto).unwrap()]).unwrap(),
            vec![default_mesh.devices()[0]],
        )
        .unwrap();
        let domain = ProjectedContext::<Session, ArrayType>::new(
            Session::builder().client(client).build().unwrap().with_device_mesh(default_mesh),
        );
        let input = f32_vector(domain.parent(), &input_mesh, &[1.0, -2.0]);
        assert_eq!(
            domain.bind(NegOperation::new(), Vec::new(), &[input]).unwrap_err().to_string(),
            "received incompatible devices for eager XLA execution: input #0 is committed to devices [0] but \
             the session mesh is on devices [0, 1]",
        );

        // An input on a device other than the first one of the client too.
        let input_mesh = DeviceMesh::new(
            input_mesh.logical_mesh().clone(),
            vec![domain.parent().device_mesh().unwrap().devices()[1]],
        )
        .unwrap();
        let input = f32_vector(domain.parent(), &input_mesh, &[1.0, -2.0]);
        assert_eq!(
            domain.bind(NegOperation::new(), Vec::new(), &[input]).unwrap_err().to_string(),
            "received incompatible devices for eager XLA execution: input #0 is committed to devices [1] but \
             the session mesh is on devices [0, 1]",
        );
    }

    /// Devices, commitment, local assignment, and values of an eager `f32` output, or the rendered error.
    type SessionMeshFacts = Result<(Vec<Device>, bool, bool, Vec<f32>), String>;

    /// Returns the [`SessionMeshFacts`] of `array`.
    fn session_mesh_facts<E: std::fmt::Display>(array: Result<Array, E>) -> SessionMeshFacts {
        array.map_err(|error| error.to_string()).map(|array| {
            let values = array.copy_to_host().unwrap().elements::<f32>().unwrap();
            (array.mesh().devices().to_vec(), array.is_committed(), array.is_locally_assigned(), values)
        })
    }

    /// Returns the [`SessionMeshFacts`] of the array that `value` carries.
    fn session_mesh_value_facts<E: std::fmt::Display>(value: Result<Value, E>) -> SessionMeshFacts {
        session_mesh_facts(value.map(|value| program_array(&value).clone()))
    }

    /// Returns the devices of `client`, which has at least four, and two named session meshes: one of one device on the
    /// second device and one of two devices on the third and fourth.
    fn named_session_meshes(client: &Client<'_>) -> (Vec<Device>, [DeviceMesh; 2]) {
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let logical_mesh = |size| LogicalMesh::new(vec![MeshAxis::new("q", size, MeshAxisType::Explicit).unwrap()]);
        let one = DeviceMesh::new(logical_mesh(1).unwrap(), vec![devices[1]]).unwrap();
        let two = DeviceMesh::new(logical_mesh(2).unwrap(), vec![devices[2], devices[3]]).unwrap();
        (devices, [one, two])
    }

    /// Returns the [`SessionMeshFacts`] of an output on the devices of `devices` at `indices`.
    fn session_mesh_outcome(
        devices: &[Device],
        indices: &[usize],
        committed: bool,
        locally_assigned: bool,
        values: &[f32],
    ) -> SessionMeshFacts {
        let devices = indices.iter().map(|&index| devices[index]).collect();
        Ok((devices, committed, locally_assigned, values.to_vec()))
    }

    /// Uploads `values` as an `f32` vector through `session` without a destination.
    fn session_mesh_vector(session: &Session, values: &[f32]) -> Array {
        let r#type = ArrayType::new_static(DataType::F32, [values.len()]);
        Array::from_host_buffer(session, r#type, None, None, values_to_bytes(values)).unwrap()
    }

    #[test]
    fn test_session_eager_multiply_uses_explicit_sharding_mesh_on_shared_devices() {
        let client = cpu_client(4);
        let (devices, [mesh, _]) = named_session_meshes(client);
        let session = Session::builder().client(client).build().unwrap();
        let x = session_mesh_vector(&session, &[2.0, 3.0]).place(&devices[1], None).unwrap();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let placement = Placement::new(mesh.clone(), sharding.clone()).unwrap();
        let y = session_mesh_vector(&session, &[5.0, 7.0]).place(&placement, None).unwrap();

        for (left, right) in [(&x, &y), (&y, &x)] {
            let output = left.mul(right).unwrap();
            assert_eq!(output.mesh(), &mesh);
            assert_eq!(output.sharding(), &sharding);
            assert_eq!(
                session_mesh_facts(Ok::<_, ProgramError>(output)),
                session_mesh_outcome(&devices, &[1], true, false, &[10.0, 21.0]),
            );
        }
    }

    #[test]
    fn test_session_with_device_mesh_places_the_inputs_of_eager_operations() {
        // Under a named session mesh, eager operations without regions on inputs that are uncommitted elsewhere,
        // committed to the session mesh, and committed elsewhere, unary and binary, mixed, on a mesh of one device and
        // on one of two devices.
        let client = cpu_client(4);
        let (devices, meshes) = named_session_meshes(client);
        let plain = Session::builder().client(client).build().unwrap();
        let mut outcomes = Vec::new();
        for mesh in meshes {
            let mesh_devices = mesh.devices().to_vec();
            let meshed = plain.with_device_mesh(mesh);
            let uncommitted = || Value::Array(session_mesh_vector(&plain, &[1.0, 2.0]).with_session(&meshed).unwrap());
            let on_mesh = || Value::Array(session_mesh_vector(&meshed, &[10.0, 20.0]));
            let elsewhere = || {
                let array = session_mesh_vector(&plain, &[10.0, 20.0]).place(&devices[0], None).unwrap();
                Value::Array(array.with_session(&meshed).unwrap())
            };
            // An array over a mesh `r` on the devices of the session mesh, replicated or split along `r`, committed or
            // uncommitted.
            let over_r = |axis_type: MeshAxisType, split: bool, committed: bool| {
                let axis = MeshAxis::new("r", mesh_devices.len(), axis_type).unwrap();
                let mesh = DeviceMesh::new(LogicalMesh::new(vec![axis]).unwrap(), mesh_devices.clone()).unwrap();
                let sharding = split.then(|| {
                    Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["r"])]).unwrap()
                });
                let r#type = ArrayType::new_static(DataType::F32, [2]);
                let array = Array::from_host_buffer(&plain, r#type, mesh, sharding, values_to_bytes(&[10f32, 20.0]));
                Value::Array(array.unwrap().with_committed(committed).with_session(&meshed).unwrap())
            };
            let renamed = || over_r(MeshAxisType::Explicit, false, true);
            let bind = |operation: Operation, inputs: &[Value]| {
                let output = meshed.bind(operation, Vec::new(), inputs).map(|mut outputs| outputs.remove(0));
                session_mesh_value_facts(output)
            };
            let negate = || Operation::Array(NegOperation::new().into());
            let add = || Operation::Array(AddOperation::new().into());
            outcomes.push(vec![
                bind(negate(), &[renamed()]),
                bind(negate(), &[uncommitted()]),
                bind(negate(), &[on_mesh()]),
                bind(negate(), &[elsewhere()]),
                bind(add(), &[uncommitted(), uncommitted()]),
                bind(add(), &[uncommitted(), on_mesh()]),
                bind(add(), &[on_mesh(), uncommitted()]),
                bind(add(), &[uncommitted(), elsewhere()]),
                bind(add(), &[elsewhere(), on_mesh()]),
                bind(negate(), &[over_r(MeshAxisType::Explicit, false, false)]),
                bind(negate(), &[over_r(MeshAxisType::Explicit, true, false)]),
                bind(negate(), &[over_r(MeshAxisType::Auto, true, false)]),
                bind(add(), &[on_mesh(), over_r(MeshAxisType::Explicit, true, false)]),
            ]);
            let replicated = meshed.bind(negate(), Vec::new(), &[over_r(MeshAxisType::Explicit, false, false)]);
            let replicated = program_array(&replicated.unwrap()[0]).sharding().mesh().clone();
            assert_eq!(&replicated, meshed.device_mesh().unwrap().logical_mesh());
        }

        // Every operation runs on the session mesh and commits its outputs there, which every process knows, as under
        // `jax.set_mesh`: uncommitted inputs move there, and an input committed to other devices is rejected before
        // type inference (which rejected the ninth row for its meshes before the session mesh placed operations), and
        // so is an input committed to the devices of the session mesh over another named mesh (the first row). An
        // uncommitted input over another named mesh on those devices moves onto the session mesh when its type records
        // nothing beyond replication, which is when it is replicated (the tenth row, whose output is over the session
        // mesh) or split along an auto axis, which types do not record (the twelfth row), and is rejected like a
        // committed one when it is split along an explicit axis of that mesh, alone or beside a committed input (the
        // eleventh and the last row, which ran over that mesh and committed their outputs to it before this was
        // rejected, or failed type inference beside a committed input).
        let on = |indices: &[usize], values: &[f32]| session_mesh_outcome(&devices, indices, true, false, values);
        let rejected = |input: usize, mesh: &[usize]| {
            Err(format!(
                "received incompatible devices for eager XLA execution: input #{input} is committed to devices [0] but \
                 the session mesh is on devices {mesh:?}",
            ))
        };
        let split = |input: usize, axis_type: &str, size: usize| {
            Err(format!(
                "received incompatible meshes for eager XLA execution: uncommitted input #{input} over the mesh \
                 `['r'={size}:{axis_type}]` cannot move onto the session mesh `['q'={size}:explicit]`",
            ))
        };
        let expected = |mesh: &[usize]| {
            vec![
                Err(format!(
                    "received incompatible meshes for eager XLA execution: input #0 is committed to the mesh \
                     `['r'={size}:explicit]` but the session mesh is `['q'={size}:explicit]`",
                    size = mesh.len(),
                )),
                on(mesh, &[-1.0, -2.0]),
                on(mesh, &[-10.0, -20.0]),
                rejected(0, mesh),
                on(mesh, &[2.0, 4.0]),
                on(mesh, &[11.0, 22.0]),
                on(mesh, &[11.0, 22.0]),
                rejected(1, mesh),
                rejected(0, mesh),
                on(mesh, &[-10.0, -20.0]),
                split(0, "explicit", mesh.len()),
                on(mesh, &[-10.0, -20.0]),
                split(1, "explicit", mesh.len()),
            ]
        };
        assert_eq!(outcomes, vec![expected(&[1]), expected(&[2, 3])]);
    }

    #[test]
    fn test_session_with_device_mesh_places_the_inputs_of_region_operations() {
        // Under a named session mesh, region operations whose inputs are uncommitted on other devices, over the
        // canonical mesh of one device and over the logical mesh of the session. Each frontend traces its regions at
        // the relocatable types of its inputs before the operation is bound.
        let client = cpu_client(4);
        let (devices, meshes) = named_session_meshes(client);
        let plain = Session::builder().client(client).build().unwrap();
        let mut outcomes = Vec::new();
        for mesh in meshes {
            let meshed = plain.with_device_mesh(mesh.clone());
            let elsewhere =
                DeviceMesh::new(mesh.logical_mesh().clone(), devices[..mesh.devices().len()].to_vec()).unwrap();
            for over_session_logical_mesh in [false, true] {
                let upload = |data_type: DataType, bytes: Vec<u8>| {
                    let r#type = ArrayType::scalar(data_type);
                    let array = match over_session_logical_mesh {
                        true => Array::from_host_buffer(&plain, r#type, elsewhere.clone(), None, bytes),
                        false => Array::from_host_buffer(&plain, r#type, None, None, bytes),
                    };
                    Value::Array(array.unwrap().with_committed(false).with_session(&meshed).unwrap())
                };
                let scalar = |value: f32| upload(DataType::F32, value.to_ne_bytes().to_vec());
                let predicate = upload(DataType::Boolean, vec![1]);
                let rows = vec![
                    predicate.condition(|value| value.add(&value), |value| value.add(&value), scalar(3.0)),
                    scan(
                        |_, carry, ()| Ok((carry.add(&carry)?, ())),
                        scalar(3.0),
                        (),
                        ScanOptions::new().with_iteration_count(2usize),
                    )
                    .map(|(value, ())| value),
                    r#while(
                        |(count, limit, _)| count.less_than(&limit),
                        |(count, limit, value)| Ok((count.add(&count)?, limit, value.add(&value)?)),
                        (scalar(1.0), scalar(2.0), scalar(3.0)),
                        WhileOptions::new(),
                    )
                    .map(|(_, _, value)| value),
                    rematerialize(|value: Tracer| Ok(value.add(&value)?)).call(scalar(3.0)),
                ];
                outcomes.push(rows.into_iter().map(session_mesh_value_facts).collect::<Vec<_>>());
            }
        }

        // The regions are traced at the relocatable types of the inputs, which name no mesh, so an input moves
        // whatever its logical mesh, and every operation runs on the session mesh and commits its outputs there, as
        // `cond`, `scan`, `while_loop` and `checkpoint` do under `jax.set_mesh` for an uncommitted input on another
        // device. Inputs over the canonical mesh were rejected with a remedy before the frontends traced their regions
        // at those types, and every row ran where its inputs were before the session mesh placed operations.
        let moved = |mesh: &[usize]| {
            [6.0, 12.0, 6.0, 6.0]
                .into_iter()
                .map(|value| session_mesh_outcome(&devices, mesh, true, false, &[value]))
                .collect::<Vec<_>>()
        };
        assert_eq!(outcomes, vec![moved(&[1]), moved(&[1]), moved(&[2, 3]), moved(&[2, 3])]);
    }

    #[test]
    fn test_session_with_device_mesh_places_the_inputs_and_captures_of_region_operations() {
        // Under a named session mesh of one device on the second device, region operations whose inputs and captured
        // arrays are uncommitted on the first device, mirroring `jax.set_mesh` with `lax.scan` (a carry at lengths zero
        // and one, a capture that the body adds to itself, stacked inputs), `lax.cond`, `lax.while_loop`, and
        // `jax.checkpoint`, and a carry that is committed to the first device.
        let client = cpu_client(4);
        let (devices, [mesh, _]) = named_session_meshes(client);
        let plain = Session::builder().client(client).build().unwrap();
        let meshed = plain.with_device_mesh(mesh);
        let upload = |r#type: ArrayType, bytes: Vec<u8>| {
            let array = Array::from_host_buffer(&plain, r#type, None, None, bytes).unwrap();
            Value::Array(array.with_session(&meshed).unwrap())
        };
        let vector =
            |values: &[f32]| upload(ArrayType::new_static(DataType::F32, [values.len()]), values_to_bytes(values));
        let carry = || vector(&[1.0]);
        let capture = vector(&[3.0]);
        let limit = upload(ArrayType::scalar(DataType::F32), values_to_bytes(&[5f32]));
        let stacked = || upload(ArrayType::new_static(DataType::F32, [3, 1]), values_to_bytes(&[0f32, 1.0, 2.0]));
        let predicate = upload(ArrayType::scalar(DataType::Boolean), vec![1]);
        let committed = session_mesh_vector(&plain, &[1.0]).place(&devices[0], None).unwrap();
        let committed = Value::Array(committed.with_session(&meshed).unwrap());

        // A host upload replicated over the named mesh `r` of one device without a device mesh is uncommitted on the
        // first device, and it records nothing beyond replication, so it follows the computation as a capture, as a
        // region input, and as the input of an operation without regions alike.
        let r_mesh = LogicalMesh::new(vec![MeshAxis::new("r", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let replicated_over_r = |values: &[f32]| {
            let r#type = ArrayType::new_static(DataType::F32, [values.len()]);
            let sharding = Sharding::replicated(r_mesh.clone(), 1);
            let array = Array::from_host_buffer(&plain, r#type, None, Some(sharding), values_to_bytes(values)).unwrap();
            assert_eq!((array.mesh().devices(), array.is_committed()), (&devices[..1], false));
            Value::Array(array.with_session(&meshed).unwrap())
        };
        let length = |count: usize| ScanOptions::new().with_iteration_count(count);
        let doubled_carry = |carry: Value, count: usize| {
            scan(|_, carry, ()| Ok((carry.add(&carry)?, ())), carry, (), length(count)).map(|(carry, ())| carry)
        };
        let doubled_capture = |capture: &Value, count: usize| {
            scan(
                |_, carry, ()| {
                    let capture =
                        ImportingContext::<Session, ThroughSession>::import(carry.context(), capture.clone())?;
                    Ok((carry, capture.add(&capture)?))
                },
                carry(),
                (),
                length(count),
            )
            .map(|(_, outputs)| outputs)
        };
        let accumulated =
            || scan(|_, carry, x| Ok((carry.add(&x)?, x.add(&x)?)), carry(), stacked(), ScanOptions::new());
        let rows = vec![
            doubled_carry(carry(), 0),
            doubled_carry(carry(), 1),
            doubled_capture(&capture, 0),
            doubled_capture(&capture, 1),
            accumulated().map(|(carry, _)| carry),
            accumulated().map(|(_, outputs)| outputs),
            predicate.condition(
                |value| {
                    let capture =
                        ImportingContext::<Session, ThroughSession>::import(value.context(), capture.clone())?;
                    value.add(&capture)
                },
                |value| value.add(&value),
                carry(),
            ),
            r#while(
                |value| {
                    let limit = ImportingContext::<Session, ThroughSession>::import(value.context(), limit.clone())?;
                    value.less_than(&limit)
                },
                |value| value.add(&value),
                upload(ArrayType::scalar(DataType::F32), values_to_bytes(&[1f32])),
                WhileOptions::new(),
            ),
            rematerialize(|value: Tracer| {
                let capture = ImportingContext::<Session, ThroughSession>::import(value.context(), capture.clone())?;
                let capture = ValueProjection::<ArrayType>::into_projected(capture)?;
                let value = ValueProjection::<ArrayType>::into_projected(value)?;
                Ok(value.sin()?.add(&capture)?.into_value())
            })
            .call(carry()),
            doubled_capture(&replicated_over_r(&[3.0]), 1),
            doubled_carry(replicated_over_r(&[1.0]), 1),
            replicated_over_r(&[1.0]).add(&replicated_over_r(&[1.0])),
            doubled_carry(committed, 1),
        ];
        let outcomes = rows
            .into_iter()
            .map(|row| {
                let mesh = row.as_ref().ok().map(|value| {
                    let r#type = program_array(value).r#type();
                    r#type.sharding().map(|sharding| sharding.mesh().to_string())
                });
                (session_mesh_value_facts(row), mesh.flatten())
            })
            .collect::<Vec<_>>();

        // JAX moves every uncommitted input and captured array onto the session mesh and returns every output
        // committed there with a sharding over `q` (`regions.py` prints `NamedSharding(mesh=Mesh('q': 1, ...))` and
        // `True` for each), with the values `[1.0]`, `[2.0]`, `[]`, `[[6.0]]`, `[4.0]`, `[0.0, 2.0, 4.0]`, `[4.0]`,
        // `8.0` (`[8.0]` for a vector there), and `sin(1) + 3`, and rejects the carry that is committed to the first
        // device. Before the frontends traced regions at relocatable types, every input row was rejected with a
        // remedy because its input is over the canonical mesh of the first device. The capture that is replicated
        // over `r` was rejected as an uncommitted captured array over another mesh before it followed the computation
        // like the other uncommitted replicated inputs, which JAX moves as it moves any uncommitted array.
        let on = |values: &[f32]| {
            (session_mesh_outcome(&devices, &[1], true, false, values), Some("['q'=1:explicit]".to_string()))
        };
        assert_eq!(
            outcomes,
            vec![
                on(&[1.0]),
                on(&[2.0]),
                on(&[]),
                on(&[6.0]),
                on(&[4.0]),
                on(&[0.0, 2.0, 4.0]),
                on(&[4.0]),
                on(&[8.0]),
                on(&[1f32.sin() + 3.0]),
                on(&[6.0]),
                on(&[2.0]),
                on(&[2.0]),
                (
                    Err("received incompatible devices for eager XLA execution: input #0 is committed to devices [0] \
                         but the session mesh is on devices [1]"
                        .to_string()),
                    None,
                ),
            ],
        );
    }

    #[test]
    fn test_session_with_device_mesh_places_eager_transforms() {
        // Under a named session mesh, eager JVP, VJP, and `vmap` at a value that is uncommitted elsewhere, whose
        // transform contexts recover the session from that value. The VJP seeds are committed to the session mesh and
        // uncommitted elsewhere.
        let client = cpu_client(4);
        let (devices, meshes) = named_session_meshes(client);
        let plain = Session::builder().client(client).build().unwrap();
        let mut outcomes = Vec::new();
        for mesh in meshes {
            let meshed = plain.with_device_mesh(mesh);
            let elsewhere = |values: &[f32]| session_mesh_vector(&plain, values).with_session(&meshed).unwrap();
            let mut rows = Vec::new();
            let jvp: Result<(Array, Array), _> =
                differentiate_at(elsewhere(&[1.0, 2.0])).jvp(elsewhere(&[1.0, 1.0]), |x| x.mul(&x));
            match jvp {
                Ok((value, tangent)) => {
                    rows.push(session_mesh_facts::<ProgramError>(Ok(value)));
                    rows.push(session_mesh_facts::<ProgramError>(Ok(tangent)));
                }
                Err(error) => rows.push(Err(error.to_string())),
            }
            match differentiate_at(elsewhere(&[1.0, 2.0])).vjp(|x| x.mul(&x)) {
                Ok((value, pullback)) => {
                    rows.push(session_mesh_facts::<ProgramError>(Ok(value)));
                    let seed = session_mesh_vector(&meshed, &[1.0, 1.0]);
                    rows.push(session_mesh_facts(pullback.apply_materialized(seed)));
                    rows.push(session_mesh_facts(pullback.apply_materialized(elsewhere(&[1.0, 1.0]))));
                }
                Err(error) => rows.push(Err(error.to_string())),
            }
            let batched: Result<Array, _> =
                batch(|x| Ok(x.clone() * x), elsewhere(&[1.0, 2.0]), BatchAxis::new(0), BatchAxis::new(0), None);
            rows.push(session_mesh_facts(batched));
            outcomes.push(rows);
        }

        // Every value, tangent, and cotangent comes back on the session mesh, committed, as under `jax.set_mesh`.
        // Before the session mesh placed operations, everything ran where the value was, and the pullback rejected the
        // seed on the session mesh, because the output that it seeds was recorded over the canonical mesh.
        let expected = |mesh: &[usize]| {
            [[1.0, 4.0], [2.0, 4.0], [1.0, 4.0], [2.0, 4.0], [2.0, 4.0], [1.0, 4.0]]
                .iter()
                .map(|values| session_mesh_outcome(&devices, mesh, true, false, values))
                .collect::<Vec<_>>()
        };
        assert_eq!(outcomes, vec![expected(&[1]), expected(&[2, 3])]);
    }

    #[test]
    fn test_session_with_device_mesh_keeps_the_rules_of_calls_and_maps() {
        // Under a named session mesh, a call of a function compiled for the session mesh, for another named mesh, and
        // for the anonymous mesh, and a `shard_map`, at an input that is uncommitted elsewhere, keep their own
        // rules.
        let client = cpu_client(4);
        let (devices, [mesh, _]) = named_session_meshes(client);
        let plain = Session::builder().client(client).build().unwrap();
        let meshed = plain.with_device_mesh(mesh.clone());
        let r#type = ArrayType::scalar(DataType::F32);
        let other_logical_mesh = LogicalMesh::new(vec![MeshAxis::new("r", 1, MeshAxisType::Explicit).unwrap()]);
        let other = DeviceMesh::new(other_logical_mesh.unwrap(), vec![devices[2]]).unwrap();
        let anonymous = DeviceMesh::new(LogicalMesh::single_device(), vec![devices[3]]).unwrap();
        let mut outcomes = Vec::new();
        for function_mesh in [mesh, other, anonymous] {
            let function: CompiledFunction<ArrayType, ArrayType> =
                compile(|x: CompileTracer| x.clone() + x, r#type.clone(), &meshed, Options::new(function_mesh))
                    .unwrap();
            let input = Array::from_host_buffer(&plain, r#type.clone(), None, None, 3f32.to_ne_bytes()).unwrap();
            outcomes.push(session_mesh_facts(function.call(input.with_session(&meshed).unwrap())));
        }

        // The map is over the logical mesh of a session mesh of two devices, and its input is uncommitted on two
        // other devices, or committed there.
        let logical_mesh = test_manual_mesh("x", 2);
        let replicated = Sharding::replicated(logical_mesh.clone(), 1);
        let meshed = plain.with_device_mesh(DeviceMesh::new(logical_mesh.clone(), devices[2..].to_vec()).unwrap());
        let elsewhere = DeviceMesh::new(logical_mesh.clone(), devices[..2].to_vec()).unwrap();
        for committed in [false, true] {
            let r#type = ArrayType::new_static(DataType::F32, [2]);
            let input = Array::from_host_buffer(&plain, r#type, elsewhere.clone(), None, values_to_bytes(&[1f32, 2.]))
                .unwrap()
                .with_committed(committed)
                .with_session(&meshed)
                .unwrap();
            outcomes.push(session_mesh_facts(shard_map(
                |x: ProjectedValue<ArrayType, DomainTracer<Session>>| Ok(x.clone() + x),
                input,
                logical_mesh.clone(),
                replicated.clone(),
                replicated.clone(),
                ShardMapOptions::new(),
            )));
        }
        let on = |indices: &[usize], committed, values: &[f32]| {
            session_mesh_outcome(&devices, indices, committed, false, values)
        };
        assert_eq!(
            outcomes,
            vec![
                on(&[1], true, &[6.0]),
                on(&[2], true, &[6.0]),
                on(&[3], false, &[6.0]),
                on(&[0, 1], true, &[2.0, 4.0]),
                on(&[0, 1], true, &[2.0, 4.0]),
            ],
        );
    }

    #[test]
    fn test_session_with_device_mesh_places_host_uploads_without_a_destination() {
        // A host upload without a destination through a handle with a named mesh, and the first eager operation on it.
        // The upload is committed to the session mesh, where JAX would leave it uncommitted on the default device until
        // the first operation moves it, so the operation finds it there and every row ends where JAX ends.
        let client = cpu_client(4);
        let (devices, [mesh, _]) = named_session_meshes(client);
        let meshed = Session::builder().client(client).build().unwrap().with_device_mesh(mesh);
        let upload = session_mesh_vector(&meshed, &[1.0, 2.0]);
        assert_eq!(
            vec![session_mesh_facts::<ProgramError>(Ok(upload.clone())), session_mesh_facts(upload.add(&upload))],
            vec![
                session_mesh_outcome(&devices, &[1], true, false, &[1.0, 2.0]),
                session_mesh_outcome(&devices, &[1], true, false, &[2.0, 4.0]),
            ],
        );
    }

    #[test]
    fn test_session_with_device_mesh_places_arrays_of_a_mesh_that_only_names_axes() {
        // A handle with a named mesh of two devices, used to name axes, whose arrays live on another device, committed
        // by an upload onto that device or uncommitted.
        let client = cpu_client(4);
        let (devices, _) = named_session_meshes(client);
        let plain = Session::builder().client(client).build().unwrap();
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        let meshed = plain.with_device_mesh(DeviceMesh::new(logical_mesh, devices[2..].to_vec()).unwrap());
        let first = DeviceMesh::new(LogicalMesh::single_device(), vec![devices[0]]).unwrap();
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let committed = Array::from_host_buffer(&meshed, r#type, first, None, values_to_bytes(&[1f32, 2.])).unwrap();
        let uncommitted = session_mesh_vector(&plain, &[1.0, 2.0]).with_session(&meshed).unwrap();
        assert_eq!(
            vec![
                session_mesh_facts(committed.add(&committed)),
                session_mesh_facts(uncommitted.add(&uncommitted)),
                session_mesh_facts(uncommitted.sin()),
            ],
            // Before the session mesh placed operations, all three ran on the first device, and the uncommitted ones
            // left their outputs uncommitted there.
            vec![
                Err(String::from(
                    "received incompatible devices for eager XLA execution: input #0 is committed to devices [0] but \
                     the session mesh is on devices [2, 3]",
                )),
                session_mesh_outcome(&devices, &[2, 3], true, false, &[2.0, 4.0]),
                session_mesh_outcome(&devices, &[2, 3], true, false, &[0.84147096, 0.9092974]),
            ],
        );
    }

    #[test]
    fn test_session_with_device_mesh_is_not_set_by_internal_handles() {
        // The handles that carry a mesh without a choice of the user (the session that `Value::domain` derives from a
        // value of a handle without a mesh, and the session of a dimension output) leave an eager operation on an
        // input that is uncommitted elsewhere where that input is.
        let client = cpu_client(4);
        let (devices, [mesh, _]) = named_session_meshes(client);
        let plain = Session::builder().client(client).build().unwrap();
        let negate = |session: &Session| {
            let input = Value::Array(session_mesh_vector(&plain, &[1.0, 2.0]));
            let operation = Operation::Array(NegOperation::new().into());
            let output = session.bind(operation, Vec::new(), &[input]).map(|mut outputs| outputs.remove(0));
            session_mesh_value_facts(output)
        };
        let r#type = ArrayType::new_static(DataType::F32, [2]);
        let on_mesh = Array::from_host_buffer(&plain, r#type, mesh.clone(), None, [0u8; 8]).unwrap();
        let derived = Value::Array(on_mesh.clone()).domain();
        let operation = DimensionSizeOperation::new(on_mesh.r#type().as_ref(), 0).unwrap();
        let Value::Dimension(dimension) =
            plain.bind(operation, Vec::new(), &[Value::Array(on_mesh)]).unwrap().remove(0)
        else {
            panic!("expected a dimension");
        };
        assert_eq!((derived.device_mesh().unwrap(), dimension.session().device_mesh().unwrap()), (&mesh, &mesh));
        assert_eq!(
            vec![negate(&derived), negate(dimension.session())],
            vec![session_mesh_outcome(&devices, &[0], false, true, &[-1.0, -2.0]); 2],
        );

        // A region that closes over an array committed to the second device runs where the committed array is, on an
        // uncommitted input, and rejects an input committed to the first device.
        let captured = session_mesh_vector(&plain, &[10.0, 20.0]).place(&devices[1], None).unwrap();
        let inputs = [
            session_mesh_vector(&plain, &[1.0, 2.0]),
            session_mesh_vector(&plain, &[1.0, 2.0]).place(&devices[0], None).unwrap(),
        ];
        let outcomes = inputs
            .iter()
            .map(|input| session_mesh_facts(add_captures(input, std::slice::from_ref(&captured))))
            .collect::<Vec<_>>();
        assert_eq!(
            outcomes,
            vec![
                session_mesh_outcome(&devices, &[1], true, false, &[11.0, 22.0]),
                Err("received incompatible devices for eager XLA execution: captured array #0 is placed on devices [1] \
                     but input #0 is placed on devices [0]"
                    .to_string()),
            ],
        );
    }

    #[test]
    fn test_session_bind_executes_promoted_and_broadcast_elementwise_operations() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let domain = ProjectedContext::<Session, ArrayType>::new(Session::builder().client(client).build().unwrap());

        let scalar = f32_scalar(domain.parent(), &mesh, 2.0);
        let vector = f64_vector(domain.parent(), &mesh, &[1.0, 2.0, 4.0, 8.0]);

        let divide = domain.bind(DivOperation::new(), Vec::new(), &[scalar.clone(), vector.clone()]).unwrap();
        assert_eq!(read_first_shard::<f64>(client, &divide[0]), vec![2.0, 1.0, 0.5, 0.25]);

        let atan2 = domain.bind(Atan2Operation::new(), Vec::new(), &[vector.clone(), scalar.clone()]).unwrap();
        for (actual, expected) in read_first_shard::<f64>(client, &atan2[0]).into_iter().zip([
            1.0f64.atan2(2.0),
            2.0f64.atan2(2.0),
            4.0f64.atan2(2.0),
            8.0f64.atan2(2.0),
        ]) {
            assert!((actual - expected).abs() < 1e-12, "got {actual}, expected {expected}");
        }

        let compare = domain
            .bind(CompareOperation::new(ComparisonDirection::LessThan), Vec::new(), &[scalar.clone(), vector.clone()])
            .unwrap();
        assert_eq!(read_booleans(client, &compare[0]), vec![false, false, true, true]);

        let select = domain
            .bind(SelectOperation::new(), Vec::new(), &[boolean_scalar(domain.parent(), &mesh, true), scalar, vector])
            .unwrap();
        assert_eq!(read_first_shard::<f64>(client, &select[0]), vec![2.0, 2.0, 2.0, 2.0]);

        let boolean_vector = boolean_vector(domain.parent(), &mesh, &[true, false, true, false]);
        let and = domain
            .bind(AndOperation::new(), Vec::new(), &[boolean_scalar(domain.parent(), &mesh, true), boolean_vector])
            .unwrap();
        assert_eq!(read_booleans(client, &and[0]), vec![true, false, true, false]);
    }

    #[test]
    fn test_session_bind_executes_elementwise_operation_on_sharded_inputs() {
        let client = cpu_client(2);
        let mesh = domain_mesh(client, "x", 2);
        let domain = ProjectedContext::<Session, ArrayType>::new(Session::builder().client(client).build().unwrap());

        // A vector sharded over a mesh with 2 devices executes eagerly through SPMD compilation of the operation, and
        // each device adds its own shard of 2 elements.
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(4)]));
        let input = Array::from_host_buffer(
            domain.parent(),
            input_type,
            mesh.clone(),
            Some(sharding.clone()),
            values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]).as_slice(),
        )
        .unwrap();
        let outputs = domain.bind(AddOperation::new(), Vec::new(), &[input.clone(), input.clone()]).unwrap();

        assert_eq!(outputs.len(), 1);
        let output = &outputs[0];

        // The input placement propagates to the output, so the output stays sharded over the same mesh axis, while
        // its type, like that of the input, records no placement over that auto mesh axis.
        assert_eq!(output.r#type(), input.r#type());
        assert_eq!(output.sharding(), &sharding);
        assert_eq!(output.shape(), StaticShape::new(vec![4]));
        assert_eq!(output.shards().len(), 2);
        let shard_values = output
            .addressable_shards()
            .map(|shard| {
                let bytes = shard.copy_to_host_bytes().unwrap();
                values_from_bytes::<f32>(bytes.as_slice())
            })
            .collect::<Vec<_>>();
        assert_eq!(shard_values, vec![vec![2.0, 4.0], vec![6.0, 8.0]]);

        // An operation that changes the element type, here the complex absolute value, keeps the runtime placement of
        // its input while its type records the new element type.
        let input_type = ArrayType::new(DataType::C64, Shape::new(vec![CoreDimension::Static(4)]));
        let values =
            [Complex::new(3f32, 4.0), Complex::new(5.0, 12.0), Complex::new(8.0, 15.0), Complex::new(7.0, 24.0)];
        let input = Array::from_host_buffer(
            domain.parent(),
            input_type,
            mesh.clone(),
            Some(sharding.clone()),
            values_to_bytes(&values).as_slice(),
        )
        .unwrap();
        let outputs = domain.bind(AbsOperation::new(), Vec::new(), &[input]).unwrap();
        assert_eq!(outputs.len(), 1);
        let output = &outputs[0];
        let expected_type = ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(4)]))
            .with_sharding(sharding.without_auto_axes())
            .unwrap();
        assert_eq!(output.r#type().as_ref(), &expected_type);
        assert_eq!(output.sharding(), &sharding);

        // XLA computes complex magnitudes with a scaled square root that may differ from the exact value in the last
        // bit (e.g., `|5 + 12i|` evaluates to `12.999999`).
        let magnitudes = output.copy_to_host().unwrap().elements::<f32>().unwrap();
        assert_eq!(magnitudes.len(), 4);
        for (actual, expected) in magnitudes.into_iter().zip([5f32, 13.0, 17.0, 25.0]) {
            assert!((actual - expected).abs() <= 1e-5 * expected, "expected {expected} but got {actual}");
        }
    }

    #[test]
    fn test_session_bind_surfaces_shape_mismatch_as_type_error() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let domain = ProjectedContext::<Session, ArrayType>::new(Session::builder().client(client).build().unwrap());

        // Mismatched input shapes fail at bind time through type inference on the built program with a single
        // instruction, and never reach PJRT compilation or execution.
        let left = f32_vector(domain.parent(), &mesh, &[1.0, 2.0]);
        let right = f32_vector(domain.parent(), &mesh, &[1.0, 2.0, 3.0]);
        assert!(matches!(
            domain.bind(AddOperation::new(), Vec::new(), &[left, right]),
            Err(ProgramError::Type(TypeError::Invalid { message }))
                if message == "`add` input types are not broadcast-compatible",
        ));
    }

    #[test]
    fn test_session_bind_rejects_collective_outside_a_mapping_context() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let domain = ProjectedContext::<Session, ArrayType>::new(Session::builder().client(client).build().unwrap());

        // A collective on a concrete array outside any `batch` or `shard_map` binder has no axis to resolve against,
        // mirroring JAX's "unbound axis name" error for a top-level `psum`. The `ParallelReduce` capability of values
        // is not even implemented for `Array`, because its session carries no environment of named axes, so this binds
        // the operation directly and asserts the failure to resolve the axis that surfaces at compile time.
        let input = f32_vector(domain.parent(), &mesh, &[1.0, 2.0]);
        let operation = ParallelReduceOperation::new(ReductionKind::Sum, "i".to_string());
        assert_eq!(
            domain.bind(operation, Vec::new(), &[input]).unwrap_err(),
            ProgramError::UnsupportedOperation {
                message: "collective over axis `i` can only be lowered inside a `shard_map` manual region".into(),
            },
        );
    }

    #[test]
    fn test_session_bind_shares_one_constant_for_repeated_dimension_inputs() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]);
        let two = DimensionValue::constant(2).unwrap();
        let inputs = [
            Value::Array(vector),
            Value::Dimension(Dimension::new(two.clone(), session.clone())),
            Value::Dimension(Dimension::new(two, session.clone())),
        ];
        let output = session.bind(DynamicReshapeOperation::new(), Vec::new(), &inputs).unwrap().remove(0);
        let output = program_array(&output);
        assert_eq!(output.shape().as_slice(), &[2, 2]);
        assert_eq!(read_first_shard::<f32>(client, output), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_session_bind_defines_separate_constants_for_distinct_dimension_identities() {
        // Dimension values compare by extent, but each distinct identity still needs its own constant, because a
        // constant defines its identity and the operation's type refers to both identities.
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let bounds = DimensionBounds::new(1, Some(5)).unwrap();
        let rows = DimensionVariable::new("rows", bounds);
        let columns = DimensionVariable::new("columns", bounds);
        let operation = OneOperation::new(ArrayType::new(
            DataType::F32,
            Shape::new(vec![CoreDimension::Dynamic(rows.clone()), CoreDimension::Dynamic(columns.clone())]),
        ));
        let inputs = [
            Value::Dimension(Dimension::new(
                DimensionValue::new(DimensionType::from(rows), 2).unwrap(),
                session.clone(),
            )),
            Value::Dimension(Dimension::new(
                DimensionValue::new(DimensionType::from(columns), 2).unwrap(),
                session.clone(),
            )),
        ];
        let output = session.bind(operation, Vec::new(), &inputs).unwrap().remove(0);
        let output = program_array(&output);
        assert_eq!(output.shape().as_slice(), &[2, 2]);
        assert_eq!(read_first_shard::<f32>(client, output), vec![1.0; 4]);
    }

    #[test]
    fn test_session_bind_executes_condition_with_concrete_predicate() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 4);

        let doubled = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 1], vec![Placeholder; 1])
                .unwrap()
        };
        let squared = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let output = builder.add_instruction(MulOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 1], vec![Placeholder; 1])
                .unwrap()
        };
        let operation = Operation::Condition(ConditionOperation::new());

        let input = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]);
        let true_outputs = session
            .bind(
                operation.clone(),
                [doubled.clone(), squared.clone()],
                &[Value::Array(boolean_scalar(&session, &mesh, true)), Value::Array(input.clone())],
            )
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, program_array(&true_outputs[0])), vec![2.0, 4.0, 6.0, 8.0]);

        let false_outputs = session
            .bind(
                operation,
                [doubled, squared],
                &[Value::Array(boolean_scalar(&session, &mesh, false)), Value::Array(input)],
            )
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, program_array(&false_outputs[0])), vec![1.0, 4.0, 9.0, 16.0]);
        assert_eq!(session.cached_program_count(), 1, "both predicate values must share one compiled executable");
    }

    #[test]
    fn test_session_bind_executes_condition_over_branches_refined_by_its_inputs() {
        // Eager compilation attaches the branches as provided. Their bounded `f32[rows]` input type is refined by the
        // static `f32[4]` input, so the eagerly executed output takes the refined static type rather than the bounded
        // branch output type.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let rows = DimensionVariable::new("rows", DimensionBounds::positive(Some(8)).unwrap());
        let branch_type = ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Dynamic(rows)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let branch = |squares: bool| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(branch_type.clone().into());
            let output = if squares {
                builder.add_instruction(MulOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0]
            } else {
                builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0]
            };
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 1], vec![Placeholder; 1])
                .unwrap()
        };

        let outputs = session
            .bind(
                Operation::Condition(ConditionOperation::new()),
                [branch(false), branch(true)],
                &[
                    Value::Array(boolean_scalar(&session, &mesh, false)),
                    Value::Array(f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0])),
                ],
            )
            .unwrap();
        assert_eq!(program_array(&outputs[0]).shape(), StaticShape::new(vec![4]));
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![1.0, 4.0, 9.0, 16.0]);
    }

    #[test]
    fn test_session_bind_replays_composites_refined_by_their_inputs() {
        /// [`LoweringRule`] that replaces the calls of version 1 of its named composite as required and those of
        /// version 2 optionally, declines those of version 3, and reports that an implementation of every other
        /// version is unavailable.
        struct VersionedLoweringRule;

        impl LoweringRule for VersionedLoweringRule {
            fn lower<'b, 'c: 'b, 't: 'c>(
                &self,
                context: &mut dyn LoweringRuleContext<'b, 'c, 't>,
            ) -> Result<Vec<ValueRef<'b, 'c, 't>>, Error> {
                context.lower_default()
            }

            fn replacement(
                &self,
                key: &CompositeKey,
                input_types: &[Type],
                output_types: &[Type],
                target_platform: Option<&str>,
            ) -> Result<CompositeReplacement, Error> {
                let _ = (input_types, output_types, target_platform);
                match key.version() {
                    1 => Ok(CompositeReplacement::Required),
                    2 => Ok(CompositeReplacement::Optional),
                    3 => Ok(CompositeReplacement::None),
                    version => Err(Error::Lowering(LoweringError::UnsupportedOperation {
                        operation: key.name().to_string(),
                        reason: format!("version {version} is unavailable"),
                    })),
                }
            }
        }

        // The bounded `f32[rows]` input type of the body is refined by the static `f32[4]` input, so eager execution
        // replays the body of the call instead of compiling the call at its staged types.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder()
            .client(client)
            .named_composite_lowering_rule("ryft.tests.xla_session_versioned", VersionedLoweringRule)
            .build()
            .unwrap();
        let rows = DimensionVariable::new("rows", DimensionBounds::positive(Some(8)).unwrap());
        let body_type = ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Dynamic(rows)]))
            .with_sharding(Sharding::replicated(mesh.logical_mesh().clone(), 1))
            .unwrap();
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(body_type.into());
            let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 1], vec![Placeholder; 1])
                .unwrap()
        };
        let input = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]);
        let bind = |version: u32| {
            let key = CompositeKey::new("ryft.tests.xla_session_versioned".to_string(), version);
            let named =
                NamedComposite::new(key, |types: &[Type]| Ok(types.to_vec()), |inputs| Ok(vec![inputs[0].clone()]));
            let rules = CustomRuleRegistration::new(CustomRuleDefinition::new("doubling").with_named_composite(named));
            let operation = Operation::Composite(CompositeOperation::new(rules.reference()));
            session.bind(operation, [body.clone()], &[Value::Array(input.clone())])
        };

        // A call that requires its backend implementation reports that eager execution cannot use it, and a call that
        // requires an implementation that is unavailable for it reports the error of its rule.
        assert!(matches!(
            bind(1),
            Err(ProgramError::UnsupportedOperation { message })
                if message
                    == "eager execution cannot use the backend implementation that `ryft.tests.xla_session_versioned` \
                        requests, because it replays the body of a call whose inputs refine the types at which it was \
                        staged; execute the compiled program instead",
        ));
        assert!(matches!(
            bind(4),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "cannot lower `ryft.tests.xla_session_versioned`: version 4 is unavailable",
        ));

        // A call whose body is an equivalent substitute and a declined call replay the body.
        for version in [2, 3] {
            let outputs = bind(version).unwrap();
            assert_eq!(program_array(&outputs[0]).shape(), StaticShape::new(vec![4]));
            assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![2.0, 4.0, 6.0, 8.0]);
        }
    }

    #[test]
    fn test_session_bind_condition_branches_consume_forwarded_dimension_authority() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let extent = DimensionValue::constant(3).unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);

        let branch = |negate: bool| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let extent = builder.add_input(extent.r#type().into_owned().into());
            let scalar = builder.add_input(scalar_type.clone().into());
            let scalar = if negate {
                builder.add_instruction(NegOperation::new(), Vec::new(), vec![scalar], None).unwrap()[0]
            } else {
                scalar
            };
            let output = builder
                .add_instruction(DynamicBroadcastOperation::new(Vec::new()), Vec::new(), vec![scalar, extent], None)
                .unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder, Placeholder], vec![Placeholder])
                .unwrap()
        };
        let operation = Operation::Condition(ConditionOperation::new());
        let scalar = f32_scalar(&session, &mesh, 2.0);

        let true_outputs = session
            .bind(
                operation.clone(),
                [branch(false), branch(true)],
                &[
                    Value::Array(boolean_scalar(&session, &mesh, true)),
                    Value::Dimension(Dimension::new(extent.clone(), session.clone())),
                    Value::Array(scalar.clone()),
                ],
            )
            .unwrap();
        assert_eq!(program_array(&true_outputs[0]).shape(), StaticShape::new(vec![3]));
        assert_eq!(read_first_shard::<f32>(client, program_array(&true_outputs[0])), vec![2.0; 3]);

        let false_outputs = session
            .bind(
                operation,
                [branch(false), branch(true)],
                &[
                    Value::Array(boolean_scalar(&session, &mesh, false)),
                    Value::Dimension(Dimension::new(extent, session.clone())),
                    Value::Array(scalar),
                ],
            )
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, program_array(&false_outputs[0])), vec![-2.0; 3]);
        assert_eq!(session.cached_program_count(), 1, "both branch selections must share one compiled executable");
    }

    #[test]
    fn test_session_bind_executes_bounded_while() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);

        // Loop `state = state + 1` while `state < 3`, starting from `0`.
        let condition = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let state = builder.add_input(scalar_type.clone().into());
            let literal = CoreArray::from_elements(scalar_type.clone(), &[3.0f32]).unwrap();
            let limit = builder.add_instruction(ConstantOperation::new(literal), Vec::new(), vec![], None).unwrap()[0];
            let predicate = builder
                .add_instruction(
                    Operation::Array(ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan))),
                    Vec::new(),
                    vec![state, limit],
                    None,
                )
                .unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![predicate], vec![Placeholder; 1], vec![Placeholder; 1])
                .unwrap()
        };
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let state = builder.add_input(scalar_type.clone().into());
            let one =
                builder.add_instruction(OneOperation::new(scalar_type.clone()), Vec::new(), vec![], None).unwrap()[0];
            let next = builder.add_instruction(AddOperation::new(), Vec::new(), vec![state, one], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![next], vec![Placeholder; 1], vec![Placeholder; 1])
                .unwrap()
        };
        let operation = Operation::While(WhileOperation::new());

        let outputs = session
            .bind(operation, vec![condition, body], &[Value::Array(f32_scalar(&session, &mesh, 0.0))])
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![3.0]);
    }

    #[test]
    fn test_session_bind_executes_scan_with_per_step_outputs() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);

        // Scan body `(index, carry) -> (carry + 1, carry + 1)` with only a carry. The first output is the next carry
        // and the second is the stacked output of each step, so scanning 4 steps from `0` yields the cumulative sums
        // `[1, 2, 3, 4]`.
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            builder.add_input(ArrayType::scalar(DataType::I64).into());
            let carry = builder.add_input(scalar_type.clone().into());
            let one =
                builder.add_instruction(OneOperation::new(scalar_type.clone()), Vec::new(), vec![], None).unwrap()[0];
            let next = builder.add_instruction(AddOperation::new(), Vec::new(), vec![carry, one], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![next, next], vec![Placeholder; 2], vec![Placeholder; 2])
                .unwrap()
        };
        let scan = ScanOperation::new(1, 4);

        let outputs = session
            .bind(Operation::Scan(scan), [body], &[Value::Array(f32_scalar(&session, &mesh, 0.0))])
            .unwrap();
        assert_eq!(outputs.len(), 2);
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![4.0]);
        assert_eq!(program_array(&outputs[1]).shape(), StaticShape::new(vec![4]));
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[1])), vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_session_bind_executes_scan_with_explicit_slice_index() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = ArrayType::scalar(DataType::I64);
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let index = builder.add_input(scalar_type.clone().into());
            builder.add_input(scalar_type.clone().into());
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![index, index], vec![Placeholder; 2], vec![Placeholder; 2])
                .unwrap()
        };

        // The carry records the last visited index, and stacked outputs retain slice order even when visits reverse.
        // Check the same contract for looped lowering, partially unrolled lowering with and without remaining
        // iterations after the loop, and fully unrolled lowering.
        for (reverse, unroll, last_index) in [
            (false, 1, 3),
            (true, 1, 0),
            (false, 2, 3),
            (true, 2, 0),
            (false, 3, 3),
            (true, 3, 0),
            (false, 4, 3),
            (true, 4, 0),
            (false, 8, 3),
            (true, 8, 0),
            (false, usize::MAX, 3),
            (true, usize::MAX, 0),
        ] {
            let initial =
                Array::from_host_buffer(&session, scalar_type.clone(), mesh.clone(), None, (-1i64).to_ne_bytes())
                    .unwrap();
            let scan = ScanOperation::new(1, 4).with_reverse(reverse).with_unroll(unroll).unwrap();
            let outputs = session.bind(Operation::Scan(scan), [body.clone()], &[Value::Array(initial)]).unwrap();
            assert_eq!(read_first_shard::<i64>(client, program_array(&outputs[0])), vec![last_index]);
            assert_eq!(read_first_shard::<i64>(client, program_array(&outputs[1])), vec![0, 1, 2, 3]);
        }
    }

    #[test]
    fn test_session_bind_executes_scan_with_dynamic_scalar_ssa_length() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = replicated_scalar_type(&mesh, DataType::F32);
        let length_type = DimensionType::new("length", DimensionBounds::new(0, Some(9)).unwrap());
        let length = DimensionValue::new(length_type.clone(), 3).unwrap();

        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            builder.add_input(ArrayType::scalar(DataType::I64).into());
            let carry = builder.add_input(scalar_type.clone().into());
            let one =
                builder.add_instruction(OneOperation::new(scalar_type.clone()), Vec::new(), vec![], None).unwrap()[0];
            let next = builder.add_instruction(AddOperation::new(), Vec::new(), vec![carry, one], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![next], vec![Placeholder, Placeholder], vec![Placeholder])
                .unwrap()
        };
        // An unroll factor that does not divide the runtime length runs the remaining iterations in a second loop, and
        // factors beyond the length's upper bound are clamped to it.
        for unroll in [1, 2, 4, usize::MAX] {
            let scan = ScanOperation::new(1, length_type.simplified_dimension()).with_unroll(unroll).unwrap();
            let outputs = session
                .bind(
                    Operation::Scan(scan),
                    [body.clone()],
                    &[
                        Value::Array(f32_scalar(&session, &mesh, 0.0)),
                        Value::Dimension(Dimension::new(length.clone(), session.clone())),
                    ],
                )
                .unwrap();
            assert_eq!(outputs.len(), 1);
            assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![3.0]);
        }
    }

    #[test]
    fn test_session_bind_executes_scan_with_stacked_inputs() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = ArrayType::scalar(DataType::F32);

        // Cumulative sum scan body `(index, carry, x) -> (carry + x, carry + x)` over the stacked input `[1, 2, 3, 4]`
        // starting from carry `0`. The final carry is the total `10` and the stacked outputs of the steps are the
        // running sums `[1, 3, 6, 10]`. The declared types of the body carry no metadata and are refined by the
        // concrete input types, which carry normalized shardings, so the scan binds eagerly despite the metadata
        // mismatch.
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            builder.add_input(ArrayType::scalar(DataType::I64).into());
            let carry = builder.add_input(scalar_type.clone().into());
            let x = builder.add_input(scalar_type.clone().into());
            let sum = builder.add_instruction(AddOperation::new(), Vec::new(), vec![carry, x], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![sum, sum], vec![Placeholder; 3], vec![Placeholder; 2])
                .unwrap()
        };
        let scan = ScanOperation::new(1, 4);

        let carry = f32_scalar(&session, &mesh, 0.0);
        let xs = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]);
        let outputs =
            session.bind(Operation::Scan(scan), vec![body], &[Value::Array(carry), Value::Array(xs)]).unwrap();
        assert_eq!(outputs.len(), 2);
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![10.0]);
        assert_eq!(program_array(&outputs[1]).shape(), StaticShape::new(vec![4]));
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[1])), vec![1.0, 3.0, 6.0, 10.0]);
    }

    #[test]
    fn test_session_bind_executes_scan_with_sharded_stacked_inputs() {
        let client = cpu_client(2);
        let mesh = domain_mesh(client, "x", 2);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = ArrayType::scalar(DataType::F32);

        // The same cumulative sum scan as above, but with the stacked input sharded over the scanned leading axis of a
        // mesh with 2 devices. SPMD compilation of the operation handles the slicing across shards, and the inferred
        // scan output types leave shardings unspecified, so the outputs come back replicated over the mesh.
        let body = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            builder.add_input(ArrayType::scalar(DataType::I64).into());
            let carry = builder.add_input(scalar_type.clone().into());
            let x = builder.add_input(scalar_type.clone().into());
            let sum = builder.add_instruction(AddOperation::new(), Vec::new(), vec![carry, x], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![sum, sum], vec![Placeholder; 3], vec![Placeholder; 2])
                .unwrap()
        };
        let scan = ScanOperation::new(1, 4);

        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let xs_type = ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(4)]));
        let xs = Array::from_host_buffer(
            &session,
            xs_type,
            mesh.clone(),
            Some(sharding),
            values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]).as_slice(),
        )
        .unwrap();
        let carry = f32_scalar(&session, &mesh, 0.0);
        let outputs =
            session.bind(Operation::Scan(scan), vec![body], &[Value::Array(carry), Value::Array(xs)]).unwrap();
        assert_eq!(outputs.len(), 2);
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![10.0]);
        assert_eq!(program_array(&outputs[1]).shape(), StaticShape::new(vec![4]));
        assert_eq!(program_array(&outputs[1]).sharding(), &Sharding::replicated(mesh.logical_mesh().clone(), 1),);
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[1])), vec![1.0, 3.0, 6.0, 10.0]);
    }

    #[test]
    fn test_session_bind_executes_call_and_reuses_cached_executable() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let vector_type = replicated_vector_type(&mesh, 4);

        // A `call` operation with the callee `x -> x * x`, bound eagerly on concrete arrays, dispatches straight
        // through the compiled eager path, mirroring JAX calling a JIT-compiled function from eager code.
        let callee = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(vector_type.clone().into());
            let output = builder.add_instruction(MulOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 1], vec![Placeholder; 1])
                .unwrap()
        };
        let operation = Operation::Call(CallOperation::new(0));
        let callee = Arc::new(callee);

        let input = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0]);
        let first = session
            .bind(
                operation.clone(),
                AttachedRegions::Callees(std::slice::from_ref(&callee)),
                &[Value::Array(input.clone())],
            )
            .unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!(read_first_shard::<f32>(client, program_array(&first[0])), vec![1.0, 4.0, 9.0, 16.0]);
        assert_eq!(session.cached_program_count(), 1);

        // A repeated eager `call` at the same input signature is a dispatch cache hit.
        let second = session.bind(operation, AttachedRegions::Callees(&[callee]), &[Value::Array(input)]).unwrap();
        assert_eq!(read_first_shard::<f32>(client, program_array(&second[0])), vec![1.0, 4.0, 9.0, 16.0]);
        assert_eq!(session.cached_program_count(), 1, "a repeated eager `call` must be a compilation cache hit");
    }

    #[test]
    fn test_session_bind_executes_shard_map_over_sharded_inputs() {
        let client = cpu_client(2);
        let devices = client
            .addressable_devices()
            .unwrap()
            .into_iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh.clone(), devices).unwrap();
        let session = Session::builder().client(client).build().unwrap();

        // Manual `shard_map` body `local -> local + local` over `f32[4]` sharded across the mesh with 2 devices. Each
        // device doubles its own shard of 2 elements inside the manual region.
        let sharding = Sharding::new(logical_mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let global_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharding.clone()).unwrap();
        let local_type = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(sharding.local_sharding(&["x".to_string()]).unwrap())
            .unwrap();
        let body_program = {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input = builder.add_input(local_type.clone().into());
            let output = builder.add_instruction(AddOperation::new(), Vec::new(), vec![input, input], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 1], vec![Placeholder; 1])
                .unwrap()
        };
        let operation = ShardMapOperation::from_program(
            &body_program,
            vec![global_type.into()],
            ShardMapBoundary::new(logical_mesh, vec![sharding.clone()], vec![sharding.clone()], vec!["x".to_string()])
                .unwrap(),
        )
        .unwrap();
        let operation = Operation::ShardMap(Box::new(operation));
        let body_region = body_program;

        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(4)]))
            .with_sharding(sharding.clone())
            .unwrap();
        let input = Array::from_host_buffer(
            &session,
            input_type,
            mesh.clone(),
            None,
            values_to_bytes::<f32>(&[1.0, 2.0, 3.0, 4.0]).as_slice(),
        )
        .unwrap();
        let outputs = session.bind(operation, vec![body_region], &[Value::Array(input)]).unwrap();

        assert_eq!(outputs.len(), 1);
        let output = program_array(&outputs[0]);
        assert_eq!(output.sharding(), &sharding);
        assert_eq!(output.shards().len(), 2);
        let shard_values = output
            .addressable_shards()
            .map(|shard| {
                let bytes = shard.copy_to_host_bytes().unwrap();
                values_from_bytes::<f32>(bytes.as_slice())
            })
            .collect::<Vec<_>>();
        assert_eq!(shard_values, vec![vec![2.0, 4.0], vec![6.0, 8.0]]);
    }

    #[test]
    fn test_session_bind_executes_shard_map_frontends() {
        // The frontend functions apply to concrete arrays of the XLA backend, which executes each map eagerly. A
        // sharded input meets a replicated one, the input shardings can be inferred from the input types, and a map
        // along `x` places the dimension that its axes select. Repeating a map at the same signature hits the dispatch
        // cache.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let logical_mesh = test_manual_mesh("x", 2);
        let devices = client.addressable_devices().unwrap();
        let mesh = DeviceMesh::new(
            logical_mesh.clone(),
            devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect(),
        )
        .unwrap();
        let sharded = Sharding::new(logical_mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(logical_mesh.clone(), 1);
        let upload = |sharding: &Sharding, values: &[f32]| {
            let r#type = ArrayType::new_static(DataType::F32, [values.len()]).with_sharding(sharding.clone()).unwrap();
            Array::from_host_buffer(&session, r#type, mesh.clone(), None, values_to_bytes(values)).unwrap()
        };
        let left = upload(&sharded, &[1.0, 2.0, 3.0, 4.0]);
        let right = upload(&replicated, &[10.0, 20.0]);
        let add = |left, right| {
            shard_map(
                |(left, right): (
                    ProjectedValue<ArrayType, DomainTracer<Session>>,
                    ProjectedValue<ArrayType, DomainTracer<Session>>,
                )| Ok(left + right),
                (left, right),
                logical_mesh.clone(),
                (sharded.clone(), replicated.clone()),
                sharded.clone(),
                ShardMapOptions::new(),
            )
            .unwrap()
        };
        let sum = add(left.clone(), right.clone());
        assert_eq!(sum.r#type().sharding(), Some(&sharded));
        assert_eq!(read_addressable_f32s(&sum), vec![vec![11.0, 22.0], vec![13.0, 24.0]]);
        let program_count = session.cached_program_count();
        assert_eq!(read_addressable_f32s(&add(left.clone(), right.clone())), vec![vec![11.0, 22.0], vec![13.0, 24.0]]);
        assert_eq!(session.cached_program_count(), program_count);

        let inferred = shard_map_with_inferred_input_shardings(
            |(left, right): (
                ProjectedValue<ArrayType, DomainTracer<Session>>,
                ProjectedValue<ArrayType, DomainTracer<Session>>,
            )| Ok(left * right),
            (left.clone(), right),
            logical_mesh.clone(),
            sharded.clone(),
            ShardMapOptions::new(),
        )
        .unwrap();
        assert_eq!(read_addressable_f32s(&inferred), vec![vec![10.0, 40.0], vec![30.0, 80.0]]);

        let doubled = shard_map_along(
            |x: ProjectedValue<ArrayType, DomainTracer<Session>>| Ok(x.clone() + x),
            left,
            logical_mesh,
            "x",
            Some(0),
            Some(0),
        )
        .unwrap();
        assert_eq!(doubled.r#type().sharding(), Some(&sharded));
        assert_eq!(read_addressable_f32s(&doubled), vec![vec![2.0, 4.0], vec![6.0, 8.0]]);
    }

    #[test]
    fn test_session_bind_executes_shard_map_over_the_default_mesh() {
        // An eager map over `x` of a `2x2` mesh runs a nested map without a mesh, which is defined over the mesh of the
        // enclosing map (its context's default mesh) and makes the remaining axis `y` manual, as JAX's
        // `shard_map(mesh=None)` does inside a `shard_map` body. Outside of every manual region, a map needs a mesh.
        let client = cpu_client(4);
        let session = Session::builder().client(client).build().unwrap();
        let logical_mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let devices = client.addressable_devices().unwrap();
        let mesh = DeviceMesh::new(
            logical_mesh.clone(),
            devices.iter().map(|device| Device::from_pjrt(device).unwrap()).collect(),
        )
        .unwrap();
        let sharded = Sharding::new(logical_mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(logical_mesh.clone(), 1);
        let r#type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharded.clone()).unwrap();
        let input =
            Array::from_host_buffer(&session, r#type.clone(), mesh.clone(), None, values_to_bytes(&[1f32, 2., 3., 4.]))
                .unwrap();
        let doubled = shard_map(
            |x: ProjectedValue<ArrayType, DomainTracer<Session>>| {
                Ok(shard_map(
                    |x: ProjectedValue<ArrayType, DomainTracer<Session>>| Ok(x.clone() + x),
                    x,
                    None,
                    replicated.clone(),
                    replicated.clone(),
                    ShardMapOptions::new(),
                )?)
            },
            input.clone(),
            logical_mesh,
            sharded.clone(),
            sharded.clone(),
            ShardMapOptions::new().with_manual_axes(["x"]),
        )
        .unwrap();
        assert_eq!(
            read_addressable_f32s(&doubled),
            vec![vec![2.0, 4.0], vec![2.0, 4.0], vec![6.0, 8.0], vec![6.0, 8.0]]
        );
        let missing = shard_map(
            |x: ProjectedValue<ArrayType, DomainTracer<Session>>| Ok(x),
            input,
            None,
            sharded.clone(),
            sharded.clone(),
            ShardMapOptions::new(),
        );
        assert!(matches!(missing, Err(ShardMapError::MissingMesh)));

        // A session that was given a device mesh owns its logical view as the default mesh, so a top-level map in it
        // can omit the mesh, as under JAX's `jax.set_mesh`.
        let meshed_session = session.with_device_mesh(mesh.clone());
        let input =
            Array::from_host_buffer(&meshed_session, r#type, mesh, None, values_to_bytes(&[1f32, 2., 3., 4.])).unwrap();
        let doubled = shard_map(
            |x: ProjectedValue<ArrayType, DomainTracer<Session>>| Ok(x.clone() + x),
            input,
            None,
            sharded.clone(),
            sharded,
            ShardMapOptions::new().with_manual_axes(["x"]),
        )
        .unwrap();
        assert_eq!(
            read_addressable_f32s(&doubled),
            vec![vec![2.0, 4.0], vec![2.0, 4.0], vec![6.0, 8.0], vec![6.0, 8.0]]
        );
    }

    #[test]
    fn test_session_bind_shares_compilation_cache_across_independent_arrays() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        // Arrays constructed independently of each other in one session dispatch through their own recovered sessions,
        // which share that session's compilation cache so that the same eager operation compiles exactly once.
        let first = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let second = f32_vector(&session, &mesh, &[3.0, 4.0]);
        let first_sum = first.add(&first).unwrap();
        let second_sum = second.add(&second).unwrap();
        let first_domain = first_sum.domain();
        let second_domain = second_sum.domain();
        assert!(std::ptr::eq(first_domain.parent().compilation_cache(), second_domain.parent().compilation_cache(),));
        assert_eq!(first_domain.parent().compilation_cache().statistics().compilations, 1);
        assert_eq!(read_first_shard::<f32>(client, &first_sum), vec![2.0, 4.0]);
        assert_eq!(read_first_shard::<f32>(client, &second_sum), vec![6.0, 8.0]);

        // Eager outputs belong to the client and session of their inputs, so they feed further eager operations that
        // dispatch through the same cache.
        assert!(std::ptr::eq(first_sum.client(), client));
        assert!(first_sum.session().is_same_session(&session));
        let product = first_sum.mul(&second).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &product), vec![6.0, 16.0]);
        assert!(std::ptr::eq(product.client(), client));
        assert!(product.session().is_same_session(&session));
        assert_eq!(session.cached_program_count(), 2);
    }

    #[test]
    fn test_session_bind_rejects_inputs_placed_on_a_foreign_device() {
        let domain_client = cpu_client(1);
        let foreign_client = cpu_client(2);
        let foreign_mesh = domain_mesh(foreign_client, "x", 2);
        let domain =
            ProjectedContext::<Session, ArrayType>::new(Session::builder().client(domain_client).build().unwrap());
        let foreign_session = Session::builder().client(foreign_client).build().unwrap();

        // An input that belongs to a session over a different client is rejected by client identity.
        let input = f32_vector(&foreign_session, &foreign_mesh, &[1.0, 2.0]);
        assert!(matches!(
            domain.bind(NegOperation::new(), Vec::new(), std::slice::from_ref(&input)),
            Err(ProgramError::InvalidArgument { message })
                if message == "received incompatible devices for eager XLA execution: input #0 is owned by a \
                    different PJRT client than this session's client",
        ));
        // Casts that produce dimensions execute on the host but still require array witnesses from the selected client.
        let dimension_type = Type::Dimension(DimensionType::from(CoreDimension::Static(2)));
        let dimension = Value::Dimension(Dimension::new(DimensionValue::constant(2).unwrap(), domain.parent().clone()));
        assert_eq!(
            domain.parent().bind(
                CastOperation::checked(
                    dimension_type.clone(),
                    vec![dimension_type, input.r#type().into_owned().into()],
                )
                .unwrap(),
                Vec::new(),
                &[dimension, Value::Array(input)],
            ),
            Err(ProgramError::InvalidArgument {
                message: "received incompatible devices for eager XLA execution: input #0 is owned by a different \
                          PJRT client than this session's client"
                    .to_owned(),
            }),
        );
    }

    #[test]
    fn test_session_bind_rejects_inputs_placed_on_different_devices() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let wide_mesh = two_device_mesh(client, MeshAxisType::Auto);
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let first_mesh = DeviceMesh::new(logical_mesh.clone(), vec![wide_mesh.devices()[0]]).unwrap();
        let second_mesh = DeviceMesh::new(logical_mesh, vec![wide_mesh.devices()[1]]).unwrap();
        let inputs = [
            Value::Array(f32_vector(&session, &first_mesh, &[1.0])),
            Value::Array(f32_vector(&session, &second_mesh, &[2.0])),
        ];
        assert_eq!(
            session.bind(Operation::Array(AddOperation::new().into()), Vec::new(), &inputs),
            Err(ProgramError::InvalidArgument {
                message: format!(
                    "received incompatible devices for eager XLA execution: input #1 is placed on devices {:?} but \
                     input #0 is placed on devices {:?}",
                    vec![second_mesh.devices()[0].id()],
                    vec![first_mesh.devices()[0].id()],
                ),
            }),
        );
    }

    #[test]
    fn test_session_bind_moves_uncommitted_inputs_to_the_devices_of_committed_inputs() {
        // A host scalar placed without a destination lives on the first device without being committed to it, so an
        // operation with an array that is committed to the second device runs on that device, in both input orders.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let wide_mesh = two_device_mesh(client, MeshAxisType::Auto);
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let second_mesh = DeviceMesh::new(logical_mesh, vec![wide_mesh.devices()[1]]).unwrap();
        let scalar = session.place(2f32, PlacementOptions::default()).unwrap();
        let committed = f32_scalar(&session, &second_mesh, 3.0);
        let operation = Operation::Array(AddOperation::new().into());
        let inputs = [Value::Array(scalar.clone()), Value::Array(committed.clone())];
        let outputs = session.bind(operation.clone(), Vec::new(), &inputs).unwrap();
        assert_eq!(program_array(&outputs[0]).mesh(), &second_mesh);
        assert!(program_array(&outputs[0]).is_committed());
        assert_eq!(read_sharded_f32_array(program_array(&outputs[0])), vec![5.0]);
        let inputs = [Value::Array(committed), Value::Array(scalar.clone())];
        let outputs = session.bind(operation, Vec::new(), &inputs).unwrap();
        assert_eq!(program_array(&outputs[0]).mesh(), &second_mesh);
        assert!(program_array(&outputs[0]).is_committed());
        assert_eq!(read_sharded_f32_array(program_array(&outputs[0])), vec![5.0]);

        // The eager dispatch cache sees the inputs after the move, so both orders share one compiled program.
        assert_eq!(session.eager_dispatch_statistics().hits, 1);
        assert_eq!(session.cached_program_count(), 1);

        // The uncommitted input itself stays where it was.
        assert_eq!(scalar.mesh().devices(), [wide_mesh.devices()[0]]);
        assert!(!scalar.is_committed());
    }

    #[test]
    fn test_session_bind_moves_uncommitted_inputs_without_copying_buffers_that_stay_on_their_devices() {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let canonical_mesh = DeviceMesh::new(LogicalMesh::single_device(), mesh.devices().to_vec()).unwrap();
        let operation = Operation::Array(AddOperation::new().into());

        // An uncommitted input that already lives on the mesh of the committed input (here, the canonical mesh of one
        // device, which an upload without a mesh uses) is used as it is, so the only array that the operation creates
        // is its result.
        let committed = f32_scalar(&session, &canonical_mesh, 3.0);
        let uncommitted =
            Array::from_host_buffer(&session, ArrayType::scalar(DataType::F32), None, None, 2f32.to_ne_bytes())
                .unwrap();
        assert_eq!(uncommitted.mesh(), &canonical_mesh);
        assert!(!uncommitted.is_committed());
        let created_arrays = session.array_statistics().created_arrays;
        let inputs = [Value::Array(uncommitted), Value::Array(committed.clone())];
        let outputs = session.bind(operation.clone(), Vec::new(), &inputs).unwrap();
        assert_eq!(session.array_statistics().created_arrays, created_arrays + 1);
        assert!(program_array(&outputs[0]).is_committed());
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![5.0]);

        // An uncommitted input on the same device but on a mesh with another axis moves to the mesh of the committed
        // input, and its shard keeps its buffer.
        let committed = f32_scalar(&session, &mesh, 3.0);
        let uncommitted = session.place(2f32, PlacementOptions::default()).unwrap();
        assert_ne!(uncommitted.mesh(), &mesh);
        assert_eq!(uncommitted.mesh().devices(), mesh.devices());
        let moved = session
            .place_uncommitted_inputs(&[uncommitted.clone(), committed.clone()], &[], None)
            .unwrap()
            .unwrap();
        assert_eq!(moved[0].mesh(), &mesh);
        assert!(!moved[0].is_committed());
        assert!(Arc::ptr_eq(moved[0].shards()[0].buffer().unwrap(), uncommitted.shards()[0].buffer().unwrap()));
        assert_eq!(moved[1], committed);
        let inputs = [Value::Array(uncommitted), Value::Array(committed)];
        let outputs = session.bind(operation, Vec::new(), &inputs).unwrap();
        assert_eq!(program_array(&outputs[0]).mesh(), &mesh);
        assert!(program_array(&outputs[0]).is_committed());
        assert_eq!(read_first_shard::<f32>(client, program_array(&outputs[0])), vec![5.0]);
    }

    #[test]
    fn test_session_bind_moves_uncommitted_inputs_on_different_devices_to_the_default_mesh() {
        // Without a committed input, uncommitted inputs on different devices move to the default mesh of the session,
        // which is its first device when the session has no mesh, in both input orders, and the output stays
        // uncommitted.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let wide_mesh = two_device_mesh(client, MeshAxisType::Auto);
        let first_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![wide_mesh.devices()[0]]).unwrap();
        let second_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![wide_mesh.devices()[1]]).unwrap();
        let first = Array::from_host_buffer(&session, ArrayType::scalar(DataType::F32), None, None, 1f32.to_ne_bytes())
            .unwrap();
        let second = f32_scalar(&session, &second_mesh, 2.0).with_committed(false);
        assert_eq!(first.mesh(), &first_mesh);
        assert!(!first.is_committed());
        let operation = Operation::Array(AddOperation::new().into());
        let inputs = [Value::Array(first.clone()), Value::Array(second.clone())];
        let outputs = session.bind(operation.clone(), Vec::new(), &inputs).unwrap();
        assert_eq!(program_array(&outputs[0]).mesh(), &first_mesh);
        assert!(!program_array(&outputs[0]).is_committed());
        assert_eq!(read_sharded_f32_array(program_array(&outputs[0])), vec![3.0]);
        let inputs = [Value::Array(second.clone()), Value::Array(first.clone())];
        let outputs = session.bind(operation.clone(), Vec::new(), &inputs).unwrap();
        assert_eq!(program_array(&outputs[0]).mesh(), &first_mesh);
        assert!(!program_array(&outputs[0]).is_committed());
        assert_eq!(read_sharded_f32_array(program_array(&outputs[0])), vec![3.0]);

        // A session handle with a mesh moves them to that mesh instead.
        let meshed_session = session.with_device_mesh(second_mesh.clone());
        let inputs = [Value::Array(first.clone()), Value::Array(second.clone())];
        let outputs = meshed_session.bind(operation.clone(), Vec::new(), &inputs).unwrap();
        assert_eq!(program_array(&outputs[0]).mesh(), &second_mesh);
        assert!(!program_array(&outputs[0]).is_committed());
        assert_eq!(read_sharded_f32_array(program_array(&outputs[0])), vec![3.0]);

        // Uncommitted inputs on the same devices stay there, and the output is uncommitted.
        let inputs = [Value::Array(second.clone()), Value::Array(second)];
        let outputs = session.bind(operation, Vec::new(), &inputs).unwrap();
        assert_eq!(program_array(&outputs[0]).mesh(), &second_mesh);
        assert!(!program_array(&outputs[0]).is_committed());
        assert_eq!(read_sharded_f32_array(program_array(&outputs[0])), vec![4.0]);
    }

    #[test]
    fn test_session_bind_rejects_uncommitted_inputs_that_cannot_move() {
        let client = cpu_client(2);
        let devices = client
            .addressable_devices()
            .unwrap()
            .iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let remote = Device::new(devices[1].id() + 1, devices[1].process_index() + 1);
        let session = session_with_remote_devices(client, [remote]);
        let operation = Operation::Array(AddOperation::new().into());

        // An uncommitted input that is sharded over a mesh other than the mesh of the committed input keeps its
        // placement, because its sharding means nothing on that mesh, so the operation fails as it did before the
        // input could move (here, already in type inference), and no array is moved.
        let sharded_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharded_type = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::new(sharded_mesh, vec![ShardingDimension::sharded(["x"])]).unwrap())
            .unwrap();
        let sharded = Array::from_host_buffer(&session, sharded_type, None, None, values_to_bytes(&[1f32, 2.]))
            .unwrap()
            .with_committed(false);
        let committed_mesh = DeviceMesh::new(
            LogicalMesh::new(vec![MeshAxis::new("y", 1, MeshAxisType::Explicit).unwrap()]).unwrap(),
            vec![devices[1]],
        )
        .unwrap();
        let committed = f32_vector(&session, &committed_mesh, &[3.0, 4.0]);
        let created_arrays = session.array_statistics().created_arrays;
        assert!(matches!(
            session.bind(operation.clone(), Vec::new(), &[Value::Array(sharded), Value::Array(committed)]),
            Err(ProgramError::Type(_)),
        ));
        assert_eq!(session.array_statistics().created_arrays, created_arrays);

        // An uncommitted input does not move to a committed input with shards in other processes, because each process
        // chooses the devices of its uncommitted arrays for itself, so the operation fails with the placement error.
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let remote_mesh = DeviceMesh::new(logical_mesh.clone(), vec![remote]).unwrap();
        let r#type = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(logical_mesh, 1))
            .unwrap();
        let remote_array =
            Array::from_addressable_buffers(&session, r#type.clone(), remote_mesh, None, Vec::new()).unwrap();
        let uncommitted = Array::from_host_buffer(&session, r#type, None, None, values_to_bytes(&[1f32, 2.])).unwrap();
        assert!(!uncommitted.is_committed());
        assert_eq!(
            session.bind(
                operation.clone(),
                Vec::new(),
                &[Value::Array(uncommitted.clone()), Value::Array(remote_array.clone())],
            ),
            Err(ProgramError::InvalidArgument {
                message: format!(
                    "received incompatible devices for eager XLA execution: input #1 is placed on devices [{}] but \
                     input #0 is placed on devices [{}]",
                    remote,
                    uncommitted.mesh().devices()[0],
                ),
            }),
        );

        // Without a committed input, an uncommitted input with shards in other processes does not move to the default
        // mesh of the session either.
        let inputs = [Value::Array(uncommitted.clone()), Value::Array(remote_array.with_committed(false))];
        assert_eq!(
            session.bind(operation, Vec::new(), &inputs),
            Err(ProgramError::InvalidArgument {
                message: format!(
                    "received incompatible devices for eager XLA execution: input #1 is placed on devices [{}] but \
                     input #0 is placed on devices [{}]",
                    remote,
                    uncommitted.mesh().devices()[0],
                ),
            }),
        );
    }

    #[test]
    fn test_session_place_uncommitted_inputs_onto_meshes_with_devices_of_other_processes() {
        // An uncommitted input whose devices this process chose on its own follows a committed input whose mesh also
        // has a device of another process with local work only, each process placing its own value on its own devices
        // of that mesh, as an explicit placement of the input onto that mesh does. A mesh without a device of this
        // process still moves nothing (refer to `test_session_bind_rejects_uncommitted_inputs_that_cannot_move`).
        let client = cpu_client(1);
        let local = Device::from_pjrt(&client.addressable_devices().unwrap()[0]).unwrap();
        let remote = Device::new(local.id() + 1, local.process_index() + 1);
        let session = session_with_remote_devices(client, [remote]);
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("q", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh.clone(), vec![local, remote]).unwrap();
        let replicated = Sharding::replicated(logical_mesh, 0);
        let scalar_type = ArrayType::scalar(DataType::F32);
        let uncommitted = Array::from_host_buffer(&session, scalar_type.clone(), None, None, 2f32.to_ne_bytes());
        let uncommitted = uncommitted.unwrap();
        let committed =
            Array::from_host_buffer(&session, scalar_type, mesh.clone(), Some(replicated.clone()), 3f32.to_ne_bytes());
        let committed = committed.unwrap();
        assert!(!uncommitted.is_committed() && uncommitted.is_locally_assigned() && committed.is_committed());
        let moved = session.place_uncommitted_inputs(&[uncommitted, committed.clone()], &[], None).unwrap().unwrap();
        let facts = |array: &Array| {
            let values = array.copy_to_host().unwrap().elements::<f32>().unwrap();
            let placement = (array.mesh().clone(), array.sharding().clone());
            (placement, array.is_committed(), array.is_locally_assigned(), array.addressable_shards().count(), values)
        };
        // An array with shards that this process cannot address is never locally assigned (refer to
        // `Array::with_locally_assigned`).
        assert_eq!(facts(&moved[0]), ((mesh, replicated), false, false, 1, vec![2.0]));
        assert_eq!(facts(&moved[1]), facts(&committed));
    }

    #[test]
    fn test_session_bind_moves_uncommitted_inputs_to_the_devices_of_committed_captures() {
        // A captured array that is committed to the second device decides where a computation runs, like a committed
        // input does, so the uncommitted input moves to that device and the output is committed to it.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let wide_mesh = two_device_mesh(client, MeshAxisType::Auto);
        let first_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![wide_mesh.devices()[0]]).unwrap();
        let second_mesh = DeviceMesh::new(LogicalMesh::single_device(), vec![wide_mesh.devices()[1]]).unwrap();
        let input = Array::from_host_buffer(&session, ArrayType::scalar(DataType::F32), None, None, 2f32.to_ne_bytes())
            .unwrap();
        let captured = f32_scalar(&session, &second_mesh, 3.0);
        assert_eq!(input.mesh(), &first_mesh);
        assert!(!input.is_committed());
        let output = add_captures(&input, std::slice::from_ref(&captured)).unwrap();
        assert_eq!(output.mesh(), &second_mesh);
        assert!(output.is_committed());
        assert_eq!(read_sharded_f32_array(&output), vec![5.0]);

        // An uncommitted captured array follows a committed input instead.
        let committed = f32_scalar(&session, &first_mesh, 2.0);
        let output = add_captures(&committed, &[captured.with_committed(false)]).unwrap();
        assert_eq!(output.mesh(), &first_mesh);
        assert!(output.is_committed());
        assert_eq!(read_sharded_f32_array(&output), vec![5.0]);
    }

    #[test]
    fn test_session_bind_rejects_inputs_and_captures_committed_to_different_devices() {
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let wide_mesh = two_device_mesh(client, MeshAxisType::Auto);
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Auto).unwrap()]).unwrap();
        let first_mesh = DeviceMesh::new(logical_mesh.clone(), vec![wide_mesh.devices()[0]]).unwrap();
        let second_mesh = DeviceMesh::new(logical_mesh, vec![wide_mesh.devices()[1]]).unwrap();
        let input = f32_scalar(&session, &first_mesh, 2.0);
        let captured = f32_scalar(&session, &second_mesh, 3.0);
        assert_eq!(
            add_captures(&input, &[captured]),
            Err(ProgramError::InvalidArgument {
                message: format!(
                    "received incompatible devices for eager XLA execution: captured array #0 is placed on devices \
                     {:?} but input #0 is placed on devices {:?}",
                    vec![second_mesh.devices()[0].id()],
                    vec![first_mesh.devices()[0].id()],
                ),
            }),
        );
    }

    #[test]
    fn test_session_bind_commits_outputs_independently_of_capture_order_and_cache_history() {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let input = session.place(1f32, PlacementOptions::default()).unwrap();
        let committed = input.clone().with_committed(true);
        assert!(!input.is_committed());

        // Capturing an uncommitted array and its committed alias commits the output in either capture order.
        let output = add_captures(&input, &[input.clone(), committed.clone()]).unwrap();
        assert!(output.is_committed());
        assert_eq!(read_sharded_f32_array(&output), vec![3.0]);
        let output = add_captures(&input, &[committed.clone(), input.clone()]).unwrap();
        assert!(output.is_committed());
        assert_eq!(read_sharded_f32_array(&output), vec![3.0]);

        // Capture commitment distinguishes eager dispatch entries. Both entries lower to the same executable, and
        // repeating the original capture hits its eager entry.
        session.clear_cache();
        let hits = session.eager_dispatch_statistics().hits;
        assert!(!add_captures(&input, std::slice::from_ref(&input)).unwrap().is_committed());
        assert!(add_captures(&input, std::slice::from_ref(&committed)).unwrap().is_committed());
        assert!(!add_captures(&input, std::slice::from_ref(&input)).unwrap().is_committed());
        assert_eq!(session.eager_dispatch_statistics().hits, hits + 1);
        assert_eq!(session.cached_program_count(), 1);
    }

    #[test]
    fn test_session_bind_executes_jvp() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let x = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);
        let tangent = f32_vector(&session, &mesh, &[1.0, 1.0, 1.0]);
        let (value, tangent): (Array, Array) = differentiate_at(x).jvp(tangent, |x| x.mul(&x)).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &value), vec![1.0, 4.0, 9.0]);
        assert_eq!(read_first_shard::<f32>(client, &tangent), vec![2.0, 4.0, 6.0]);
    }

    #[test]
    fn test_session_bind_jvp_preserves_independent_assignments() {
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let devices = session.addressable_devices().unwrap();
        let primal = upload_derivative_vector(&session, &[1., 2.]);
        let tangent = upload_derivative_vector(&session, &[3., 4.]).place(&devices[1], None).unwrap();

        for (value, derivative) in [
            differentiate_at(primal.clone()).jvp(tangent.clone(), Ok).unwrap(),
            differentiate_at(primal).jvp(tangent, |x| x.reshape([1, 2])).unwrap(),
        ] {
            assert_eq!(observe_derivative_output(&value), (devices[0], false, vec![1., 2.]));
            assert_eq!(observe_derivative_output(&derivative), (devices[1], true, vec![3., 4.]));
        }
    }

    #[test]
    fn test_session_bind_jvp_preserves_independent_clients() {
        let session = Session::builder().client(cpu_client(1)).build().unwrap();
        let other_session = Session::builder().client(other_cpu_client(1)).build().unwrap();
        let primal = upload_derivative_vector(&session, &[1., 2.]);
        let tangent = upload_derivative_vector(&other_session, &[3., 4.]);
        let (value, derivative) = differentiate_at(primal).jvp(tangent, |x| x.add(&x)).unwrap();
        assert_eq!(observe_derivative_output(&value), (session.addressable_devices().unwrap()[0], false, vec![2., 4.]));
        assert_eq!(
            observe_derivative_output(&derivative),
            (other_session.addressable_devices().unwrap()[0], false, vec![6., 8.]),
        );
        assert!(std::ptr::eq(value.client(), session.client()));
        assert!(std::ptr::eq(derivative.client(), other_session.client()));
    }

    #[test]
    fn test_session_bind_jvp_with_structural_zero_on_primal_devices() {
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let devices = session.addressable_devices().unwrap();
        let primal = upload_derivative_vector(&session, &[1., 2.]);
        let tangent = upload_derivative_vector(&session, &[3., 4.]).place(&devices[1], None).unwrap();
        let (value, derivative) = differentiate_at(primal).jvp(tangent, |x| x.round()).unwrap();
        assert_eq!(observe_derivative_output(&value), (devices[0], false, vec![1., 2.]));
        assert_eq!(observe_derivative_output(&derivative), (devices[0], false, vec![0., 0.]));
    }

    #[test]
    fn test_session_bind_jvp_evaluates_primal_and_tangent_on_separate_devices() {
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let devices = session.addressable_devices().unwrap();
        let primal = upload_derivative_vector(&session, &[1., 2.]);
        let tangent = upload_derivative_vector(&session, &[3., 4.]).place(&devices[1], None).unwrap();

        // The primal computation receives only the primal inputs. The tangent computations can use the
        // committed tangent's device, including when multiplication also reads an uncommitted primal coefficient.
        let (value, derivative) = differentiate_at(primal.clone()).jvp(tangent.clone(), |x| x.add(&x)).unwrap();
        assert_eq!(observe_derivative_output(&value), (devices[0], false, vec![2., 4.]));
        assert_eq!(observe_derivative_output(&derivative), (devices[1], true, vec![6., 8.]));

        let (value, derivative) = differentiate_at(primal).jvp(tangent.clone(), |x| x.mul(&x)).unwrap();
        assert_eq!(observe_derivative_output(&value), (devices[0], false, vec![1., 4.]));
        assert_eq!(observe_derivative_output(&derivative), (devices[1], true, vec![6., 16.]));

        let primal = upload_derivative_vector(&session, &[0., 0.]);
        let (value, derivative) = differentiate_at(primal).jvp(tangent, |x| x.sin()).unwrap();
        assert_eq!(observe_derivative_output(&value), (devices[0], false, vec![0., 0.]));
        assert_eq!(observe_derivative_output(&derivative), (devices[1], true, vec![3., 4.]));
    }

    #[test]
    fn test_session_bind_pushforward_add_follows_its_committed_tangent() {
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let devices = session.addressable_devices().unwrap();
        let primal = upload_derivative_vector(&session, &[1., 2.]);
        let tangent = upload_derivative_vector(&session, &[3., 4.]).place(&devices[1], None).unwrap();
        let (value, pushforward) = differentiate_at(primal).linearize(|x| x.add(&x)).unwrap();
        assert_eq!(observe_derivative_output(&value), (devices[0], false, vec![2., 4.]));
        assert_eq!(observe_derivative_output(&pushforward.apply(tangent).unwrap()), (devices[1], true, vec![6., 8.]));
    }

    #[test]
    fn test_session_bind_jvp_keeps_the_tangent_independent_of_a_stopped_primal() {
        let session = Session::builder().client(cpu_client(3)).build().unwrap();
        let devices = session.addressable_devices().unwrap();
        let primal = upload_derivative_vector(&session, &[1., 2.]);
        let tangent = upload_derivative_vector(&session, &[3., 4.]);
        let fixed_primal = primal.place(&devices[1], None).unwrap();
        let ignored = tangent.place(&devices[2], None).unwrap();
        let input = (fixed_primal, primal);

        let (value, derivative) = differentiate_at(input.clone())
            .jvp((ignored.clone(), tangent.clone()), |(fixed, movable)| fixed.stop_gradient()?.add(&movable))
            .unwrap();
        assert_eq!(observe_derivative_output(&value), (devices[1], true, vec![2., 4.]));
        assert_eq!(observe_derivative_output(&derivative), (devices[0], false, vec![3., 4.]));
        let (_, pushforward) =
            differentiate_at(input).linearize(|(fixed, movable)| fixed.stop_gradient()?.add(&movable)).unwrap();
        assert_eq!(
            observe_derivative_output(&pushforward.apply((ignored, tangent)).unwrap()),
            (devices[0], false, vec![3., 4.]),
        );
    }

    #[test]
    fn test_session_bind_jvp_preserves_named_tangent_placement() {
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let devices = session.addressable_devices().unwrap();
        let source = derivative_singleton_placement(devices[1]);
        let primal = upload_derivative_vector(&session, &[1., 2.]);
        let tangent = upload_derivative_vector(&session, &[3., 4.]);
        let named_primal = primal.place(&source, None).unwrap();
        let named_tangent = tangent.place(&source, None).unwrap();
        let (value, derivative) = differentiate_at(named_primal).jvp(named_tangent, |x| x.add(&x)).unwrap();
        assert_eq!(observe_derivative_output(&value), (devices[1], true, vec![2., 4.]));
        assert_eq!(observe_derivative_output(&derivative), (devices[1], true, vec![6., 8.]));
        assert_eq!(derivative.mesh(), source.mesh());
        assert_eq!(derivative.sharding(), source.sharding());

        let same_device_primal = primal.place(&devices[0], None).unwrap();
        let (_, derivative) = differentiate_at(same_device_primal).jvp(tangent, |x| x.add(&x)).unwrap();
        assert_eq!(observe_derivative_output(&derivative), (devices[0], false, vec![6., 8.]));
    }

    #[test]
    fn test_session_bind_jvp_rejects_committed_named_and_anonymous_type_mismatches() {
        let session = Session::builder().client(cpu_client(1)).build().unwrap();
        let device = session.addressable_devices().unwrap()[0];
        let target = derivative_singleton_placement(device);
        let primal = upload_derivative_vector(&session, &[1., 2.]);
        let tangent = upload_derivative_vector(&session, &[3., 4.]);
        let named_primal = primal.place(&target, None).unwrap();
        let named_tangent = tangent.place(&target, None).unwrap();
        let anonymous_primal = primal.place(&device, None).unwrap();
        let anonymous_tangent = tangent.place(&device, None).unwrap();
        let (_, pushforward) = differentiate_at(named_primal.clone()).linearize(|x| x.add(&x)).unwrap();
        assert!(matches!(
            pushforward.apply(anonymous_tangent.clone()),
            Err(ProgramError::MalformedProgram(message))
                if message == "pushforward tangent 0 has type f32[2] but its primal boundary requires tangent type \
                               f32[2][sharding={mesh<['other'=1:explicit]>, [{}]}]",
        ));
        assert!(matches!(
            differentiate_at(named_primal).jvp(anonymous_tangent, |x| x.add(&x)),
            Err(DifferentiationError::Program(ProgramError::Type(TypeError::Invalid { message })))
                if message == "tangent type f32[2] does not match type \
                               f32[2][sharding={mesh<['other'=1:explicit]>, [{}]}] required by primal type \
                               f32[2][sharding={mesh<['other'=1:explicit]>, [{}]}]",
        ));
        assert!(matches!(
            differentiate_at(anonymous_primal).jvp(named_tangent, |x| x.add(&x)),
            Err(DifferentiationError::Program(ProgramError::Type(TypeError::Invalid { message })))
                if message == "tangent type f32[2][sharding={mesh<['other'=1:explicit]>, [{}]}] \
                               does not match type f32[2] required by primal type f32[2]",
        ));
    }

    #[test]
    fn test_session_bind_pushforward_assigns_devices_from_its_dependencies() {
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let devices = session.addressable_devices().unwrap();
        let source = derivative_singleton_placement(devices[1]);
        let primal = upload_derivative_vector(&session, &[1., 2.]).place(&source, None).unwrap();
        let tangent = upload_derivative_vector(&session, &[3., 4.]);

        let (_, pushforward) = differentiate_at(primal).linearize(|x| x.add(&x)).unwrap();
        assert_eq!(
            observe_derivative_output(&pushforward.apply(tangent.clone()).unwrap()),
            (devices[0], false, vec![6., 8.]),
        );
        let primal = upload_derivative_vector(&session, &[0., 0.]).place(&source, None).unwrap();
        let (_, pushforward) = differentiate_at(primal).linearize(|x| x.sin()).unwrap();
        assert_eq!(observe_derivative_output(&pushforward.apply(tangent).unwrap()), (devices[1], true, vec![3., 4.]));
    }

    #[test]
    fn test_session_bind_jvp_rejects_incompatible_meshes_during_tangent_alignment() {
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let devices = session.addressable_devices().unwrap();
        let source = derivative_singleton_placement(devices[1]);
        let primal = upload_derivative_vector(&session, &[1., 2.]).place(&source, None).unwrap();
        let tangent = upload_derivative_vector(&session, &[3., 4.]);
        for result in [
            differentiate_at(primal.clone()).jvp(tangent.clone(), |x| x.add(&x)),
            differentiate_at(primal).jvp(tangent, |x| x.sin()),
        ] {
            let DifferentiationError::Program(error) = result.unwrap_err() else { unreachable!() };
            assert_eq!(
                error.downcast_custom(),
                Some(&LoweringError::MeshTopologyMismatch {
                    expected: LogicalMesh::single_device(),
                    actual: source.mesh().logical_mesh().clone(),
                }),
            );
            assert_eq!(
                error.to_string(),
                "mesh `['other'=1:explicit]` does not have the topology of the module mesh `['device'=1:auto]`",
            );
        }
    }

    #[test]
    fn test_session_bind_jvp_rejects_a_derivative_operation_with_committed_inputs_on_different_devices() {
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let devices = session.addressable_devices().unwrap();
        let primal = upload_derivative_vector(&session, &[1., 2.]).place(&devices[1], None).unwrap();
        let tangent = upload_derivative_vector(&session, &[3., 4.]).place(&devices[0], None).unwrap();
        assert!(matches!(
            differentiate_at(primal.clone()).jvp(tangent.clone(), |x| x.sin()),
            Err(DifferentiationError::Program(ProgramError::InvalidArgument { message }))
                if message == "received incompatible devices for eager XLA execution: input #1 is placed on \
                               devices [0] but input #0 is placed on devices [1]",
        ));
        let (_, pushforward) = differentiate_at(primal).linearize(|x| x.sin()).unwrap();
        assert!(matches!(
            pushforward.apply(tangent),
            Err(ProgramError::InvalidArgument { message })
                if message == "received incompatible devices for eager XLA execution: input #1 is placed on \
                               devices [0] but input #0 is placed on devices [1]",
        ));
    }

    #[test]
    fn test_session_bind_pushforward_keeps_independent_output_placement() {
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let devices = session.addressable_devices().unwrap();
        let source = derivative_singleton_placement(devices[1]);
        let primal = upload_derivative_vector(&session, &[1., 2.]).place(&source, None).unwrap();
        let tangent = upload_derivative_vector(&session, &[3., 4.]);
        let (_, pushforward) = differentiate_at((primal.clone(), primal))
            .linearize(|(identity, placed)| Ok((identity, placed.place(&source, None)?)))
            .unwrap();
        let (identity, placed) = pushforward.apply((tangent.clone(), tangent.clone())).unwrap();
        assert_eq!(observe_derivative_output(&identity), (devices[0], false, vec![3., 4.]));
        assert_eq!(observe_derivative_output(&placed), (devices[1], true, vec![3., 4.]));

        let wrong_shape = upload_derivative_vector(&session, &[3.]);
        assert!(matches!(
            pushforward.apply((wrong_shape, tangent)),
            Err(ProgramError::MalformedProgram(message))
                if message == "pushforward tangent 0 has type f32[1] but its primal boundary requires tangent type \
                               f32[2][sharding={mesh<['other'=1:explicit]>, [{}]}]",
        ));
    }

    #[test]
    fn test_session_bind_jvp_rejects_a_derivative_operation_with_inputs_on_different_clients() {
        let session = Session::builder().client(cpu_client(1)).build().unwrap();
        let other_session = Session::builder().client(other_cpu_client(1)).build().unwrap();
        let primal = upload_derivative_vector(&session, &[1., 2.]);
        let tangent = upload_derivative_vector(&other_session, &[3., 4.]);
        assert!(matches!(
            differentiate_at(primal).jvp(tangent, |x| x.sin()),
            Err(DifferentiationError::Program(ProgramError::InvalidArgument { message }))
                if message == "received incompatible devices for eager XLA execution: input #1 is owned by a \
                               different PJRT client than this session's client",
        ));
    }

    #[test]
    fn test_session_bind_jvp_preserves_process_local_assignment() {
        let session = Session::builder().client(cpu_client(2)).build().unwrap();
        let devices = session.addressable_devices().unwrap();
        let local_session = session.with_default_device(devices[1]).unwrap();
        let primal = upload_derivative_vector(&local_session, &[0., 0.]).place(&Memory::Device, None).unwrap();
        assert!(primal.is_committed() && primal.is_locally_assigned());
        let tangent = upload_derivative_vector(&session, &[3., 4.]);
        let (primal, derivative) = differentiate_at(primal).jvp(tangent, |x| x.sin()).unwrap();
        for (value, expected) in [(&primal, vec![0., 0.]), (&derivative, vec![3., 4.])] {
            assert_eq!(observe_derivative_output(value), (devices[1], true, expected));
            assert!(value.is_locally_assigned());
        }

        let client = other_cpu_client(2);
        let peer = Device::new(1000, 1);
        let destination = session_with_remote_devices(client, [peer]);
        let local = destination.addressable_devices().unwrap()[0];
        let logical_mesh =
            LogicalMesh::new(vec![MeshAxis::new("destination", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh.clone(), vec![local, peer]).unwrap();
        let target = Placement::new(mesh.clone(), Sharding::replicated(logical_mesh, 1)).unwrap();
        let result = derivative.to_placement(&destination, target).unwrap();
        assert_eq!(result.mesh(), &mesh);
        assert!(result.is_committed() && !result.is_locally_assigned());
        assert_eq!(read_addressable_f32s(&result), vec![vec![3., 4.]]);
    }

    #[test]
    fn test_session_bind_executes_value_and_gradient() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let x = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);
        let (value, gradient) = differentiate_at(x.clone())
            .value_and_gradient(|x| x.mul(&x).unwrap().reduce(&[0], ReductionKind::Sum).unwrap())
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &value), vec![14.0]);
        assert_eq!(read_first_shard::<f32>(client, &gradient), vec![2.0, 4.0, 6.0]);

        // An auxiliary output is evaluated at the primal and returned beside the value without being differentiated.
        let ((value, auxiliary), gradient): ((Array, Array), Array) = differentiate_at(x)
            .with_auxiliary_output()
            .value_and_gradient(|x| {
                let auxiliary = x.add(&x).unwrap();
                (x.mul(&x).unwrap().reduce(&[0], ReductionKind::Sum).unwrap(), auxiliary)
            })
            .unwrap();
        assert_eq!(read_first_shard::<f32>(client, &value), vec![14.0]);
        assert_eq!(read_first_shard::<f32>(client, &auxiliary), vec![2.0, 4.0, 6.0]);
        assert_eq!(read_first_shard::<f32>(client, &gradient), vec![2.0, 4.0, 6.0]);
    }

    #[test]
    fn test_session_bind_executes_vjp() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let x = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);
        let (value, pullback) = differentiate_at(x).vjp(|x| x.mul(&x)).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &value), vec![1.0, 4.0, 9.0]);

        // The pullback executes in the session that built it and maps the cotangent `w` to `2x · w`.
        let cotangent = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);
        let input_cotangent = pullback.apply_materialized(cotangent).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &input_cotangent), vec![2.0, 8.0, 18.0]);
    }

    #[test]
    fn test_session_bind_executes_linearize_and_jacobian_forward_at_uncommitted_inputs() {
        // An uncommitted input enters the linearization at its relocatable type (refer to
        // `Value::relocatable_type`), whose tangent type has no sharding, so its pushforward accepts a tangent with
        // any placement and runs where the tangent and the input meet, as an eager operation does. The input
        // committed to the second device is the control, whose pushforward accepts tangents of its own type.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let second_device = Device::from_pjrt(&client.addressable_devices().unwrap()[1]).unwrap();
        let vector_type = ArrayType::new_static(DataType::F32, [2]);
        let upload = |values: &[f32]| {
            Array::from_host_buffer(&session, vector_type.clone(), None, None, values_to_bytes(values)).unwrap()
        };
        let square = |x: LinearizationTracer<Session>| -> Result<LinearizationTracer<Session>, ProgramError> {
            let x = ValueProjection::<ArrayType>::into_projected(x)?;
            Ok(x.mul(&x)?.into_value())
        };
        let observe = |value: Result<Value, ProgramError>| {
            value.map_err(|error| error.to_string()).map(|value| {
                let array = program_array(&value);
                let devices = array.mesh().devices().iter().map(|device| device.id()).collect::<Vec<_>>();
                let values = array.copy_to_host().unwrap().elements::<f32>().unwrap();
                (devices, array.is_committed(), array.r#type().to_string(), values)
            })
        };
        let tangent = upload(&[1.0, 1.0]);
        let committed_tangent = upload(&[3.0, 5.0]).to_placement(&session, second_device).unwrap();
        let mut outcomes = Vec::new();
        for input in [upload(&[1.0, 2.0]), upload(&[1.0, 2.0]).to_placement(&session, second_device).unwrap()] {
            let differentiation = session.differentiate_at(Value::Array(input));
            let (output, pushforward) = differentiation.clone().linearize(square).unwrap();
            let jacobian = differentiation.jacobian_forward(square).unwrap();
            outcomes.push(vec![
                observe(Ok(output)),
                observe(pushforward.apply(Value::Array(tangent.clone()))),
                observe(pushforward.apply(Value::Array(committed_tangent.clone()))),
                observe(Ok(jacobian.iter_blocks().next().unwrap().value().clone())),
            ]);
        }

        // The columns are the output, the tangents for the uncommitted tangent on the first device and for the tangent
        // committed to the second device, and the Jacobian.
        let vector = "f32[2]".to_string();
        let matrix = "f32[2, 2]".to_string();
        let on = |device: usize, committed: bool, r#type: &String, values: &[f32]| {
            Ok::<_, String>((vec![device], committed, r#type.clone(), values.to_vec()))
        };
        assert_eq!(
            outcomes,
            vec![
                vec![
                    on(0, false, &vector, &[1.0, 4.0]),
                    on(0, false, &vector, &[2.0, 4.0]),
                    on(1, true, &vector, &[6.0, 20.0]),
                    on(0, false, &matrix, &[2.0, 0.0, 0.0, 4.0]),
                ],
                vec![
                    on(1, true, &vector, &[1.0, 4.0]),
                    on(1, true, &vector, &[2.0, 4.0]),
                    on(1, true, &vector, &[6.0, 20.0]),
                    on(1, true, &matrix, &[2.0, 0.0, 0.0, 4.0]),
                ],
            ],
        );
    }

    #[test]
    fn test_session_bind_leaves_call_inputs_that_a_transform_added_where_they_are() {
        // The pullback of a call of `sum(sin(place(x, split)))` calls the transposed callee with the cosine residual,
        // which the forward call returns split along the auto mesh axis. The executable of that eager call must take
        // the residual where it is instead of gathering it to the replicated placement of its traced type.
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let target = Placement::new(mesh.clone(), split.clone()).unwrap();
        let r#type = ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(4)]));
        let x = Array::from_host_buffer(
            &session,
            r#type.clone(),
            mesh.clone(),
            Some(split.clone()),
            values_to_bytes(&[0f32, 1.0, 2.0, 3.0]).as_slice(),
        )
        .unwrap();
        let inner: CompiledFunction<ArrayType, ArrayType> = compile(
            |x: CompileTracer| x.place(&target, None).unwrap().sin().unwrap().reduce_sum(&[0], None).unwrap(),
            r#type,
            &session,
            Options::new(mesh.clone()),
        )
        .unwrap();
        let (output, pullback) = session
            .differentiate_at(Value::Array(x))
            .vjp(|x| Ok(inner.call(ValueProjection::<ArrayType>::into_projected(x)?)?.into_value()))
            .unwrap();
        let Value::Array(cotangent) = pullback.apply_materialized(output).unwrap() else {
            panic!("expected an array cotangent");
        };
        assert_eq!(cotangent.sharding(), &split);

        // The only eager program with two inputs is the transposed call, which takes the seed replicated and the
        // residual split.
        let cache = &session.state.eager_dispatch_cache;
        let input_shardings = cache
            .keys()
            .iter()
            .filter_map(|key| cache.get(key))
            .map(|entry| match &entry.program {
                EagerDispatchProgram::Local(program) => program.invocation().expected_input_shardings().to_vec(),
                EagerDispatchProgram::Remote(_) => {
                    panic!("an eager program on the local client must have an executable")
                }
            })
            .filter(|shardings| shardings.len() == 2)
            .collect::<Vec<_>>();
        assert_eq!(input_shardings, vec![vec![Sharding::replicated(mesh.logical_mesh().clone(), 0), split]]);
    }

    #[test]
    fn test_session_bind_differentiation_preserves_capture_sharding() {
        // Sharding over two devices requires a CPU client with two devices.
        let client = cpu_client(2);
        let mesh = domain_mesh(client, "x", 2);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let r#type = ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(4)]));
        let primal = Array::from_host_buffer(
            &session,
            r#type.clone(),
            mesh.clone(),
            Some(sharding.clone()),
            values_to_bytes(&[1f32, 2.0, 3.0, 4.0]).as_slice(),
        )
        .unwrap();
        let capture = Array::from_host_buffer(
            &session,
            r#type,
            mesh.clone(),
            Some(sharding.clone()),
            values_to_bytes(&[4f32, 5.0, 6.0, 7.0]).as_slice(),
        )
        .unwrap();

        // The gradient of `sum(x * c)` is the capture `c`, and it keeps the sharding and session of the capture.
        let (value, gradient) = differentiate_at(primal.clone())
            .with_captures(capture.clone())
            .value_and_gradient(|input, capture| input.mul(&capture).unwrap().reduce(&[0], ReductionKind::Sum).unwrap())
            .unwrap();
        assert_eq!(value.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![60.0]);
        assert_eq!(gradient.copy_to_host().unwrap().elements::<f32>().unwrap(), vec![4.0, 5.0, 6.0, 7.0]);
        assert_eq!(gradient.sharding(), &sharding);
        assert!(gradient.session().is_same_session(&session));

        // Linearization keeps the capture as a residual on its devices, with its sharding and session. Residual order
        // is not part of the contract, so the residual is found by its contents.
        let (_, pushforward) = differentiate_at(primal)
            .with_captures(capture)
            .linearize(|input, capture| input.mul(&capture))
            .unwrap();
        let capture_residual = pushforward
            .residuals()
            .iter()
            .find(|residual| residual.copy_to_host().unwrap().elements::<f32>().unwrap() == vec![4.0, 5.0, 6.0, 7.0])
            .unwrap();
        assert_eq!(capture_residual.sharding(), &sharding);
        assert!(capture_residual.session().is_same_session(&session));
    }

    #[test]
    fn test_session_bind_executes_coordinate_basis() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();

        // Low precision leaves build exact identity bases of their own element type.
        let values = [f16::from_f32(1.0), f16::from_f32(2.0), f16::from_f32(3.0)];
        let array = replicated_array(&session, &mesh, DataType::F16, &[3], values_to_bytes(&values).as_slice());
        let r#type = array.r#type().into_owned();
        let basis =
            <ArrayType as DenseDifferentiableType<_>>::coordinate_basis(&array.domain(), &r#type, &r#type, 0, 3)
                .unwrap()
                .into_value();
        let (one, zero) = (f16::ONE, f16::ZERO);
        assert_eq!(basis.data_type(), DataType::F16);
        assert_eq!(basis.shape(), StaticShape::new(vec![3, 3]));
        assert_eq!(
            basis.copy_to_host().unwrap().elements::<f16>().unwrap(),
            vec![one, zero, zero, zero, one, zero, zero, zero, one],
        );

        let values = [bf16::from_f32(1.0), bf16::from_f32(2.0), bf16::from_f32(3.0)];
        let array = replicated_array(&session, &mesh, DataType::BF16, &[3], values_to_bytes(&values).as_slice());
        let r#type = array.r#type().into_owned();
        let basis =
            <ArrayType as DenseDifferentiableType<_>>::coordinate_basis(&array.domain(), &r#type, &r#type, 0, 3)
                .unwrap()
                .into_value();
        let (one, zero) = (bf16::ONE, bf16::ZERO);
        assert_eq!(basis.data_type(), DataType::BF16);
        assert_eq!(basis.shape(), StaticShape::new(vec![3, 3]));
        assert_eq!(
            basis.copy_to_host().unwrap().elements::<bf16>().unwrap(),
            vec![one, zero, zero, zero, one, zero, zero, zero, one],
        );

        // A rank-2 leaf at packed offset 1 of 8 basis items places its six coordinates in items 1 through 6, which
        // exercises the rectangular basis construction and its final reshape.
        let values = [1f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let matrix = replicated_array(&session, &mesh, DataType::F32, &[2, 3], values_to_bytes(&values).as_slice());
        let r#type = matrix.r#type().into_owned();
        let basis =
            <ArrayType as DenseDifferentiableType<_>>::coordinate_basis(&matrix.domain(), &r#type, &r#type, 1, 8)
                .unwrap()
                .into_value();
        let mut expected = vec![0f32; 48];
        for coordinate in 0..6 {
            expected[(coordinate + 1) * 6 + coordinate] = 1.0;
        }
        assert_eq!(basis.shape(), StaticShape::new(vec![8, 2, 3]));
        assert_eq!(basis.copy_to_host().unwrap().elements::<f32>().unwrap(), expected);

        // Complex leaves select typed complex ones and zeros.
        let values = [Complex::new(2f32, 1.0), Complex::new(-1.0, 3.0)];
        let array = replicated_array(&session, &mesh, DataType::C64, &[2], values_to_bytes(&values).as_slice());
        let r#type = array.r#type().into_owned();
        let basis =
            <ArrayType as DenseDifferentiableType<_>>::coordinate_basis(&array.domain(), &r#type, &r#type, 0, 2)
                .unwrap()
                .into_value();
        let (one, zero) = (Complex::new(1f32, 0.0), Complex::new(0f32, 0.0));
        assert_eq!(basis.data_type(), DataType::C64);
        assert_eq!(values_from_bytes::<Complex<f32>>(&basis.copy_to_host_bytes().unwrap()), vec![one, zero, zero, one]);
    }

    #[test]
    fn test_session_bind_executes_jacobian_forward() {
        // Sharding over two devices requires a CPU client with two devices.
        let client = cpu_client(2);
        let mesh = domain_mesh(client, "x", 2);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();

        // The batched basis tangents carry the sharding of the primal, with a replicated batch axis, so that their
        // replay matches the sharded input types of the tangent program. The Jacobian stays in the input session.
        let r#type = ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(4)]));
        let bytes = values_to_bytes(&[1f32, 2.0, 3.0, 4.0]);
        let x =
            Array::from_host_buffer(&session, r#type, mesh.clone(), Some(sharding.clone()), bytes.as_slice()).unwrap();
        let jacobian = differentiate_at(x).jacobian_forward(|x| x.mul(&x)).unwrap();
        let block = jacobian.iter_blocks().next().unwrap();
        assert_eq!(block.output_type().static_shape().unwrap().as_slice(), &[4]);
        assert_eq!(block.input_type().static_shape().unwrap().as_slice(), &[4]);
        assert!(block.value().session().is_same_session(&session));
        assert_eq!(block.value().shape(), StaticShape::new(vec![4, 4]));
        assert_eq!(
            block.value().copy_to_host().unwrap().elements::<f32>().unwrap(),
            vec![2.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 8.0],
        );

        // Half-precision primals produce exact half-precision Jacobians.
        let r#type = ArrayType::new(DataType::F16, Shape::new(vec![CoreDimension::Static(4)]));
        let bytes = values_to_bytes(&[1f32, 2.0, 3.0, 4.0].map(f16::from_f32));
        let x = Array::from_host_buffer(&session, r#type, mesh, Some(sharding), bytes.as_slice()).unwrap();
        let jacobian = differentiate_at(x).jacobian_forward(|x| x.mul(&x)).unwrap();
        let block = jacobian.iter_blocks().next().unwrap();
        assert_eq!(block.value().data_type(), DataType::F16);
        assert_eq!(
            block.value().copy_to_host().unwrap().elements::<f16>().unwrap(),
            [2f32, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 8.0]
                .map(f16::from_f32)
                .to_vec(),
        );
    }

    #[test]
    fn test_session_bind_executes_jacobian_reverse() {
        // Sharding over two devices requires a CPU client with two devices.
        let client = cpu_client(2);
        let mesh = domain_mesh(client, "x", 2);
        let session = Session::builder().client(client).build().unwrap();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let r#type = ArrayType::new(DataType::F32, Shape::new(vec![CoreDimension::Static(4)]));
        let bytes = values_to_bytes(&[1f32, 2.0, 3.0, 4.0]);
        let x = Array::from_host_buffer(&session, r#type, mesh, Some(sharding), bytes.as_slice()).unwrap();

        // The one-hot cotangent basis replays through the pullback on the sharded primal.
        let jacobian = differentiate_at(x).jacobian_reverse(|x| x.mul(&x)).unwrap();
        let block = jacobian.iter_blocks().next().unwrap();
        assert_eq!(block.output_type().static_shape().unwrap().as_slice(), &[4]);
        assert_eq!(block.input_type().static_shape().unwrap().as_slice(), &[4]);
        assert_eq!(
            block.value().copy_to_host().unwrap().elements::<f32>().unwrap(),
            vec![2.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 8.0],
        );
    }

    #[test]
    fn test_session_bind_executes_jacobian_reverse_on_joined_condition_outputs() {
        // The compiled branch and the identity branch join at an unspecified sharding. The public pullback
        // validates seed sharding against the concretely replicated result of execution. The branches are traced at
        // the type of the input, so the input is committed, because an uncommitted input would enter the
        // linearization at its type without a sharding (refer to `Value::relocatable_type`), which those branch inputs
        // do not accept.
        let client = cpu_client(2);
        let session = Session::builder().client(client).build().unwrap();
        let scalar_type = ArrayType::scalar(DataType::F32);
        // The identity branch needs a tracked input type for the join to combine two different declarations.
        let device = session.addressable_devices().unwrap()[0];
        let logical_mesh = LogicalMesh::new(vec![MeshAxis::new("branch", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical_mesh, vec![device]).unwrap();
        let x = f32_scalar(&session, &mesh, 3.0);
        let square: CompiledFunction<ArrayType, ArrayType> = compile(
            |x: CompileTracer| x.mul(&x).unwrap().place(&device, None).unwrap(),
            scalar_type.clone(),
            &session,
            Options::new(x.mesh().clone()),
        )
        .unwrap();
        let wrong_seed = f32_scalar(&session, &two_device_mesh(client, MeshAxisType::Explicit), 1.0);
        let branch_input_types = vec![Type::from(x.r#type().into_owned())];
        let (_, square_branch) = NestedTracingContext::trace(
            session.clone(),
            |mut inputs| Ok(square.call(ValueProjection::<ArrayType>::into_projected(inputs.remove(0))?)?.into_value()),
            branch_input_types.clone(),
        )
        .unwrap();
        let (_, identity_branch) =
            NestedTracingContext::trace(session.clone(), Ok, branch_input_types.clone()).unwrap();

        assert_eq!(square_branch.output_types().as_ref(), &[Type::from(scalar_type.clone())]);
        assert_eq!(identity_branch.output_types().as_ref(), branch_input_types.as_slice());
        assert_ne!(square_branch.output_types(), identity_branch.output_types());
        for (square_first, branches) in
            [(true, [square_branch.clone(), identity_branch.clone()]), (false, [identity_branch, square_branch])]
        {
            for predicate in [false, true] {
                let predicate_array = Array::from_host_buffer(
                    &session,
                    ArrayType::scalar(DataType::Boolean),
                    None,
                    None,
                    [u8::from(predicate)],
                )
                .unwrap();
                let function = |x: LinearizationTracer<Session>, predicate: LinearizationTracer<Session>| {
                    let context = x.context().clone();
                    let outputs = context.bind(ConditionOperation::new(), branches.clone(), &[predicate, x])?;
                    Ok(outputs.into_iter().next().unwrap())
                };
                let (expected_output, expected_derivative) =
                    if predicate == square_first { (9.0, 6.0) } else { (3.0, 1.0) };
                let differentiation =
                    session.differentiate_at(Value::Array(x.clone())).with_captures(Value::Array(predicate_array));
                let (output, pullback) = differentiation.clone().vjp(function).unwrap();
                let output = program_array(&output);
                assert_eq!(read_first_shard::<f32>(client, output), vec![expected_output]);
                assert_eq!(output.r#type().sharding(), Some(output.sharding()));
                assert_eq!(pullback.linear_program().output_types().as_ref(), &[Type::from(scalar_type.clone())]);

                let jacobian = differentiation.jacobian_reverse(function).unwrap();
                let block = program_array(jacobian.iter_blocks().next().unwrap().value());
                assert_eq!(read_first_shard::<f32>(client, block), vec![expected_derivative]);

                let seed = Value::Array(f32_scalar(&session, output.mesh(), 1.0));
                let cotangent = pullback.apply_materialized(seed).unwrap();
                assert_eq!(read_first_shard::<f32>(client, program_array(&cotangent)), vec![expected_derivative]);

                let expected_type = output.r#type().cotangent().unwrap();
                let wrong_type = wrong_seed.r#type();
                assert!(matches!(
                    pullback.apply(Value::Array(wrong_seed.clone())),
                    Err(ProgramError::MalformedProgram(message)) if message == format!(
                        "pullback cotangent 0 has type {wrong_type} but its primal boundary requires cotangent type {expected_type}",
                    ),
                ));
            }
        }
    }

    #[test]
    fn test_session_bind_executes_hessian() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let x = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);
        let hessian = differentiate_at(x).hessian(|x| x.mul(&x)?.reduce(&[0], ReductionKind::Sum)).unwrap();
        let block = hessian.iter_blocks().next().unwrap();
        assert_eq!(block.output_type().static_shape().unwrap().as_slice(), &[] as &[usize]);
        assert_eq!(block.first_input_type().static_shape().unwrap().as_slice(), &[3]);
        assert_eq!(block.second_input_type().static_shape().unwrap().as_slice(), &[3]);
        assert_eq!(
            block.value().copy_to_host().unwrap().elements::<f32>().unwrap(),
            vec![2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0],
        );
    }

    #[test]
    fn test_session_bind_executes_holomorphic_jacobians() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let z = Complex::new(1f32, 2.0);
        let input = replicated_array(&session, &mesh, DataType::C64, &[], values_to_bytes(&[z]).as_slice());

        // The holomorphic gradient seeds the pullback with a complex one and recovers the derivative `2z` of `z²`.
        let (value, gradient) = differentiate_at(input.clone())
            .holomorphic()
            .value_and_gradient(|input| input.mul(&input).unwrap())
            .unwrap();
        assert_eq!(values_from_bytes::<Complex<f32>>(&value.copy_to_host_bytes().unwrap()), vec![z * z]);
        assert_eq!(values_from_bytes::<Complex<f32>>(&gradient.copy_to_host_bytes().unwrap()), vec![z + z]);

        let forward =
            differentiate_at(input.clone()).holomorphic().jacobian_forward(|input| input.mul(&input)).unwrap();
        let reverse =
            differentiate_at(input.clone()).holomorphic().jacobian_reverse(|input| input.mul(&input)).unwrap();
        let hessian = differentiate_at(input).holomorphic().hessian(|input| input.mul(&input)).unwrap();
        assert_eq!(
            values_from_bytes::<Complex<f32>>(
                &forward.iter_blocks().next().unwrap().value().copy_to_host_bytes().unwrap()
            ),
            vec![z + z],
        );
        assert_eq!(
            values_from_bytes::<Complex<f32>>(
                &reverse.iter_blocks().next().unwrap().value().copy_to_host_bytes().unwrap()
            ),
            vec![z + z],
        );
        assert_eq!(
            values_from_bytes::<Complex<f32>>(
                &hessian.iter_blocks().next().unwrap().value().copy_to_host_bytes().unwrap()
            ),
            vec![Complex::new(2.0, 0.0)],
        );
    }

    #[test]
    fn test_session_bind_executes_batch() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input = f32_vector(&session, &mesh, &[1.0, 2.0, 3.0]);

        // The free `batch` recovers the session from its array input and squares each batch item through eager
        // dispatch.
        let output: Array = batch(|x| Ok(x.clone() * x), input, BatchAxis::new(0), BatchAxis::new(0), None).unwrap();
        assert_eq!(read_first_shard::<f32>(client, &output), vec![1.0, 4.0, 9.0]);
    }

    // Measures eager dispatch overhead. Compares repeated eager `add` calls against a warm JIT dispatcher over the same
    // input, and then times each step of the eager dispatch path (i.e., program construction, lowering, compilation
    // key construction, compilation cache lookup, and execution) in isolation.
    #[test]
    #[ignore = "benchmark of the eager dispatch overhead"]
    fn test_session_bind_dispatch_overhead() {
        const REPETITIONS: usize = 10_000;
        let measure = |label: &str, function: &mut dyn FnMut()| {
            for _ in 0..100 {
                function();
            }
            let start = Instant::now();
            for _ in 0..REPETITIONS {
                function();
            }
            let mean = start.elapsed().as_secs_f64() * 1e6 / REPETITIONS as f64;
            println!("eager dispatch overhead: {label}: {mean:.2} us/op");
        };

        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let input = f32_vector(&session, &mesh, &[1.0; 8]);

        measure("eager add (end to end)", &mut || {
            input.add(&input).unwrap();
        });
        let function: CompiledFunctionDispatcher<_, (), ArrayType, ArrayType> =
            jit(|_, value: CompileTracer| Ok(value.add(&value)?), &session, Options::new(mesh.clone()));
        measure("JIT add (warm dispatch)", &mut || {
            function.execute((), input.clone()).unwrap();
        });
        let vector_type = Type::Array(input.r#type().into_owned());
        let branch = |operation: Operation| {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let value = builder.add_input(vector_type.clone());
            let output = builder.add_instruction(operation, Vec::new(), vec![value, value], None).unwrap()[0];
            builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder; 1], vec![Placeholder; 1])
                .unwrap()
        };
        let condition_inputs = [Value::Array(boolean_scalar(&session, &mesh, true)), Value::Array(input.clone())];
        measure("eager condition with freshly built branches (end to end)", &mut || {
            let branches = [
                branch(Operation::Array(AddOperation::new().into())),
                branch(Operation::Array(MulOperation::new().into())),
            ];
            session.bind(Operation::Condition(ConditionOperation::new()), branches, &condition_inputs).unwrap();
        });

        let array_type = Type::Array(input.r#type().into_owned());
        let build_program = || -> FlatProgram<Session> {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let left = builder.add_input(array_type.clone());
            let right = builder.add_input(array_type.clone());
            let operation = Operation::Array(AddOperation::new().into());
            let outputs = builder.add_instruction(operation, Vec::new(), vec![left, right], None).unwrap().to_vec();
            builder.build(outputs, vec![Placeholder; 2], vec![Placeholder; 1]).unwrap()
        };
        let program = build_program();
        let options = Options::new(mesh.clone());
        let lowered = session.lower_program(&program, 0, &options).unwrap();
        let compiled = session.compilation_cache().compile(&session, &lowered).unwrap();
        measure("step: build one-instruction program", &mut || {
            build_program();
        });
        measure("step: lower to StableHLO", &mut || {
            session.lower_program(&program, 0, &options).unwrap();
        });
        measure("step: build compilation key", &mut || {
            session.compilation_key(&lowered).unwrap();
        });
        measure("step: cached compilation (hit)", &mut || {
            session.compilation_cache().compile(&session, &lowered).unwrap();
        });
        measure("step: execute", &mut || {
            session.execute_program(&compiled, vec![input.clone(), input.clone()]).unwrap();
        });
    }

    #[test]
    fn test_session_is_eager() {
        assert!(Session::builder().client(execution_client()).build().unwrap().is_eager());
    }

    #[test]
    fn test_session_provenance() {
        // A session records no instructions, so it has no provenance to report.
        assert_eq!(Session::builder().client(execution_client()).build().unwrap().provenance(), Provenance::unknown());
    }

    #[test]
    fn test_session_invoke_with_provenance_origin() {
        // The origin is ignored, so the function runs as it would without one.
        let session = Session::builder().client(execution_client()).build().unwrap();
        assert_eq!(session.invoke_with_provenance_origin(Provenance::unknown(), || 7), 7);
    }

    #[test]
    fn test_session_invoke_with_provenance_scope() {
        // The scope is ignored, so the provenance inside it is still unknown.
        let session = Session::builder().client(execution_client()).build().unwrap();
        assert_eq!(
            session.invoke_with_provenance_scope(ProvenanceScope::new("scope"), || session.provenance()),
            Provenance::unknown(),
        );
    }

    #[test]
    fn test_session_zero() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let r#type = Type::Array(ArrayType::new_static(DataType::F32, [2]));

        // A zero is an ordinary eager operation with or without a mesh, so one program is compiled for each type.
        for session in [
            Session::builder().client(client).build().unwrap().with_device_mesh(mesh),
            Session::builder().client(client).build().unwrap(),
        ] {
            let zero = session.zero(&r#type).unwrap();
            assert_eq!(read_first_shard::<f32>(client, program_array(&zero)), vec![0.0, 0.0]);
            session.zero(&r#type).unwrap();
            assert_eq!(session.cached_program_count(), 1);

            // A zero of the structural zero data type needs no storage.
            let zero = session.zero(&Type::Array(ArrayType::new_static(DataType::Zero, [3]))).unwrap();
            assert!(program_array(&zero).addressable_shards().next().unwrap().buffer().is_none());
        }
    }

    #[test]
    fn test_session_constant() {
        // Materializing a constant lifts it, with the same results and the same errors.
        let session = Session::builder().client(execution_client()).build().unwrap();
        let extent = DimensionValue::constant(3).unwrap();
        assert_eq!(
            CoreConstant::constant(&session, Constant::Dimension(extent.clone())),
            Ok(Value::Dimension(Dimension::new(extent, session.clone()))),
        );
        let capture = CaptureReference::new(0, Type::Array(ArrayType::scalar(DataType::F32)));
        assert_eq!(
            CoreConstant::constant(&session, Constant::Captured(capture)),
            Err(TypeError::invalid(
                "XLA captured constant `capture#0:f32[]` requires a captured program capture table"
            )
            .into()),
        );
    }

    #[test]
    fn test_session_builder_platform() {
        // Sessions that `ryft-xla` creates clients for can be `'static`, and they share the client of their platform
        // without sharing any session state.
        let session: Session = Session::builder().platform(Platform::Cpu).build().unwrap();
        let other: Session = Session::builder().platform(Platform::Cpu).build().unwrap();
        assert!(session.target().unwrap().platform_name().eq_ignore_ascii_case("cpu"));
        assert!(std::ptr::eq(session.client(), other.client()));
        assert!(!session.is_same_session(&other));
    }

    #[cfg(not(feature = "tpu"))]
    #[test]
    fn test_session_builder_platform_rejects_platforms_without_their_feature() {
        assert!(matches!(
            Session::builder().platform(Platform::Tpu).build(),
            Err(Error::Session(SessionError::UnavailablePlatform { platform: Platform::Tpu, feature: "tpu" })),
        ));
    }

    #[test]
    fn test_session_builder_plugin() {
        // A plugin that the caller loaded creates a process-wide client like a platform does, and it shares the client
        // of its platform when their client options are equal.
        let options = ClientOptions::CPU(CpuClientOptions { device_count: Some(2), ..Default::default() });
        let session = Session::builder()
            .plugin(load_cpu_plugin().unwrap())
            .client_options(options.clone())
            .build()
            .unwrap();
        let other = Session::builder().platform(Platform::Cpu).client_options(options).build().unwrap();
        assert_eq!(session.target().unwrap().devices().len(), 2);
        assert!(std::ptr::eq(session.client(), other.client()));
    }

    #[test]
    fn test_session_builder_client_options() {
        let options = ClientOptions::CPU(CpuClientOptions { device_count: Some(4), ..Default::default() });
        let session = Session::builder().platform(Platform::Cpu).client_options(options.clone()).build().unwrap();
        let default_session = Session::builder().platform(Platform::Cpu).build().unwrap();
        assert_eq!(session.target().unwrap().devices().len(), 4);
        assert!(!std::ptr::eq(session.client(), default_session.client()));

        // Client options cannot configure a client that already exists, and they require an explicit platform.
        let client = cpu_client(1);
        assert!(matches!(
            Session::builder().client(client).client_options(options.clone()).build(),
            Err(Error::Session(SessionError::InvalidClientOptions { reason }))
                if reason == "client options only configure a client that the session creates, but the session was \
                              given an existing client",
        ));
        assert!(matches!(
            Session::builder().client_options(options).build(),
            Err(Error::Session(SessionError::InvalidClientOptions { reason }))
                if reason == "client options require an explicit platform or plugin, because the platforms that \
                              `Platform::Auto` selects among take different options",
        ));
    }

    #[test]
    fn test_session_builder_client() {
        // A session over a client of the caller borrows it, and the last source that a builder is given wins.
        let client = cpu_client(1);
        let session = Session::builder().platform(Platform::Cpu).client(client).build().unwrap();
        assert!(std::ptr::eq(session.client(), client));
        let session = Session::builder().client(client).platform(Platform::Cpu).build().unwrap();
        assert!(!std::ptr::eq(session.client(), client));
    }

    #[test]
    fn test_session_builder_compilation_options() {
        let client = execution_client();
        let compilation_options = CompilationOptions { compile_portable_executable: true, ..Default::default() };
        let session =
            Session::builder().client(client).compilation_options(compilation_options.clone()).build().unwrap();
        assert_eq!(session.compilation_options(), &compilation_options);
    }

    #[test]
    fn test_session_builder_compilation_cache() {
        // The session compiles through the supplied context, whose in-memory tier here retains a single program.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder()
            .client(client)
            .compilation_cache(CompilationCache::with_capacity(1))
            .build()
            .unwrap();
        Neg::neg(&f32_vector(&session, &mesh, &[1.0, 2.0])).unwrap();
        Neg::neg(&f32_vector(&session, &mesh, &[1.0, 2.0, 3.0])).unwrap();
        assert_eq!(session.cached_program_count(), 1);
        assert_eq!(session.compilation_cache().statistics().compilations, 2);
    }

    #[test]
    fn test_session_builder_disk_cache() {
        let client = execution_client();
        let directory = tempfile::tempdir().unwrap();
        let session = Session::builder()
            .client(client)
            .disk_cache(DiskCache::open(directory.path()).unwrap())
            .build()
            .unwrap();
        let expected_directory = DiskCache::open(directory.path()).unwrap().directory().to_path_buf();
        assert_eq!(session.compilation_cache().disk_cache().unwrap().directory(), expected_directory);

        // An explicit disk cache replaces the one of a supplied compilation cache, irrespective of their order.
        let context_directory = tempfile::tempdir().unwrap();
        let session = Session::builder()
            .client(client)
            .disk_cache(DiskCache::open(directory.path()).unwrap())
            .compilation_cache(
                CompilationCache::new().with_disk_cache(DiskCache::open(context_directory.path()).unwrap()),
            )
            .build()
            .unwrap();
        assert_eq!(session.compilation_cache().disk_cache().unwrap().directory(), expected_directory);
    }

    #[test]
    fn test_session_builder_disk_cache_from_env() {
        // The session adds the disk cache that the environment configures, if any, when it is built. This test does not
        // modify the environment of the test process, and so it compares against whatever the environment configures.
        let client = execution_client();
        let session = Session::builder().client(client).disk_cache_from_env().build().unwrap();
        assert_eq!(
            session.compilation_cache().disk_cache().map(|disk_cache| disk_cache.directory().to_path_buf()),
            DiskCache::from_env().unwrap().map(|disk_cache| disk_cache.directory().to_path_buf()),
        );
    }

    #[test]
    fn test_session_builder_eager_dispatch_cache_capacity() {
        // The eager dispatch cache retains at most the configured number of applications, independently of the
        // compilation cache, which keeps its own default capacity.
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).eager_dispatch_cache_capacity(1).build().unwrap();
        Neg::neg(&f32_vector(&session, &mesh, &[1.0, 2.0])).unwrap();
        Neg::neg(&f32_vector(&session, &mesh, &[1.0, 2.0, 3.0])).unwrap();
        assert_eq!((session.state.eager_dispatch_cache.len(), session.cached_program_count()), (1, 2));
    }

    #[test]
    fn test_session_builder_live_array_tracking() {
        // Sessions describe their live arrays only when they are asked to, which is not the default.
        let client = execution_client();
        assert!(Session::builder().client(client).build().unwrap().live_arrays().is_none());
        let session = Session::builder().client(client).live_array_tracking(false).build().unwrap();
        assert!(session.live_arrays().is_none());
        let session = Session::builder().client(client).live_array_tracking(true).build().unwrap();
        assert!(session.live_arrays().unwrap().is_empty());
    }

    #[test]
    fn test_session_builder_runtime_extensions() {
        // The supplied configuration replaces the built-in providers, so a session with an empty configuration cannot
        // satisfy a requirement that the default configuration satisfies.
        let client = execution_client();
        let requirement = RuntimeRequirement::builtin(ORDERED_IO_RUNTIME_IDENTIFIER);
        let session = Session::builder().client(client).build().unwrap();
        session.runtimes().ensure(std::slice::from_ref(&requirement)).unwrap();
        let session = Session::builder().client(client).runtime_extensions(RuntimeExtensions::empty()).build().unwrap();
        assert!(matches!(
            session.runtimes().ensure(&[requirement]),
            Err(Error::Runtime(RuntimeError::MissingProvider { identifier })) if identifier == ORDERED_IO_RUNTIME_IDENTIFIER,
        ));
    }

    #[test]
    fn test_session_builder_print_sink() -> Result<(), Error> {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);

        // The sink applies whether it is set before or after the runtime extensions, and sessions that are built from
        // one configuration keep their own sinks.
        let extensions = RuntimeExtensions::new();
        let (first_prints, second_prints) = (PrintCapture::new(), PrintCapture::new());
        let first = Session::builder()
            .client(client)
            .print_sink(first_prints.clone())
            .runtime_extensions(extensions.clone())
            .build()?;
        let second = Session::builder()
            .client(client)
            .runtime_extensions(extensions)
            .print_sink(second_prints.clone())
            .build()?;
        f64_vector(&first, &mesh, &[1.0]).print("first")?;
        f64_vector(&second, &mesh, &[2.0]).print("second")?;
        first.synchronize()?;
        second.synchronize()?;
        assert_eq!(first_prints.take_lines(), vec!["first: [1.0]"]);
        assert_eq!(second_prints.take_lines(), vec!["second: [2.0]"]);

        // The last sink wins.
        let (replaced_prints, last_prints) = (PrintCapture::new(), PrintCapture::new());
        let session = Session::builder()
            .client(client)
            .print_sink(replaced_prints.clone())
            .print_sink(last_prints.clone())
            .build()?;
        f64_vector(&session, &mesh, &[3.0]).print("last")?;
        session.synchronize()?;
        assert_eq!(replaced_prints.take_lines(), Vec::<String>::new());
        assert_eq!(last_prints.take_lines(), vec!["last: [3.0]"]);

        // The sink also takes the place of a print provider that the caller installed.
        let (installed_prints, sink_prints) = (PrintCapture::new(), PrintCapture::new());
        let installed: Arc<dyn PrintSink> = Arc::new(installed_prints.clone());
        let extensions = RuntimeExtensions::new().with_replaced_provider(print_runtime_provider(Some(installed)))?;
        let session = Session::builder()
            .client(client)
            .runtime_extensions(extensions)
            .print_sink(sink_prints.clone())
            .build()?;
        f64_vector(&session, &mesh, &[4.0]).print("sink")?;
        session.synchronize()?;
        assert_eq!(installed_prints.take_lines(), Vec::<String>::new());
        assert_eq!(sink_prints.take_lines(), vec!["sink: [4.0]"]);
        Ok(())
    }

    #[test]
    fn test_session_builder_print_sink_isolates_concurrent_sessions() -> Result<(), Error> {
        // Two sessions that print concurrently on one client receive only their own lines, in their own order.
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let (first_prints, second_prints) = (PrintCapture::new(), PrintCapture::new());
        let first = Session::builder().client(client).print_sink(first_prints.clone()).build()?;
        let second = Session::builder().client(client).print_sink(second_prints.clone()).build()?;
        thread::scope(|threads| -> Result<(), Error> {
            let handles = [(&first, "first"), (&second, "second")].map(|(session, label)| {
                let mesh = &mesh;
                threads.spawn(move || -> Result<(), Error> {
                    for index in 0..8 {
                        f64_vector(session, mesh, &[f64::from(index)]).print(label)?;
                    }
                    session.synchronize()
                })
            });
            for handle in handles {
                // Joining fails only if the thread panicked, which then fails the test.
                handle.join().unwrap()?;
            }
            Ok(())
        })?;
        let expected = |label| (0..8).map(|index| format!("{label}: [{index}.0]")).collect::<Vec<_>>();
        assert_eq!(first_prints.take_lines(), expected("first"));
        assert_eq!(second_prints.take_lines(), expected("second"));
        Ok(())
    }

    #[test]
    fn test_session_builder_print_sink_attaches_no_context_by_default() -> Result<(), Error> {
        // A session without a sink attaches nothing to its executions, while a session with one attaches its sink.
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let requirements = [RuntimeRequirement::builtin(PRINT_CUSTOM_CALL_TARGET)];
        let session = Session::builder().client(client).build()?;
        let (context, options, retained) = session.runtimes().prepare(&requirements, &mesh)?.into_parts();
        assert!(context.is_none());
        assert_eq!(options, Vec::new());
        assert!(retained.is_none());
        let session = Session::builder().client(client).print_sink(PrintCapture::new()).build()?;
        let (context, options, _) = session.runtimes().prepare(&requirements, &mesh)?.into_parts();
        assert!(context.is_some());
        assert_eq!(options.len(), 1);
        Ok(())
    }

    #[test]
    fn test_session_builder_print_sink_with_empty_runtime_extensions() -> Result<(), Error> {
        // A configuration without a print provider gains one that carries the sink.
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let requirements = [RuntimeRequirement::builtin(PRINT_CUSTOM_CALL_TARGET)];
        let session = Session::builder()
            .client(client)
            .runtime_extensions(RuntimeExtensions::empty())
            .print_sink(PrintCapture::new())
            .build()?;
        let (context, _, _) = session.runtimes().prepare(&requirements, &mesh)?.into_parts();
        assert!(context.is_some());
        Ok(())
    }

    #[test]
    fn test_session_builder_build() {
        // Every build creates an independent session with a fresh effect scope and empty caches, even on one client.
        let client = execution_client();
        let session = Session::builder().client(client).build().unwrap();
        let other = Session::builder().client(client).build().unwrap();
        assert!(std::ptr::eq(session.client(), other.client()));
        assert!(!session.is_same_session(&other));
        assert!(!shares_effect_scope(&session, &other));
        assert_eq!((session.cached_program_count(), session.state.eager_dispatch_cache.len()), (0, 0));
    }

    #[test]
    fn test_through_session_import() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let session = Session::builder().client(client).build().unwrap();
        let array = f32_vector(&session, &mesh, &[1.0, 2.0]);
        let array_type = Type::Array(replicated_vector_type(&mesh, 2));
        let dimension = Value::Dimension(Dimension::new(DimensionValue::constant(3).unwrap(), session.clone()));
        let reference_error: ProgramError =
            TypeError::invalid("cannot import an XLA reference into a trace whose capture table holds constants")
                .into();

        // A root trace stages an imported array as a session constant and an imported dimension as an immediate
        // dimension constant, without adding any inputs to the traced program.
        let (output_types, program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<CoreTracer<TracingContext<Constant, Operation>>>| {
                let context = inputs[0].context();
                Ok(vec![
                    ImportingContext::<Session, ThroughSession>::import(context, Value::Array(array.clone()))?,
                    ImportingContext::<Session, ThroughSession>::import(context, dimension.clone())?,
                ])
            },
            vec![Type::Array(ArrayType::scalar(DataType::F32))],
        )
        .unwrap();
        assert_eq!(output_types, vec![array_type.clone(), dimension.r#type().into_owned()]);
        assert_eq!(
            program.to_string(),
            formatdoc! {"
                lambda %0:f32[] .
                let %1:{array_type} = const session:{array_type}
                    %2:dimension<3> = const 3
                in (%1, %2)
            "}
            .trim_end(),
        );

        // References are rejected because their state cannot be shared with the trace.
        let root = TracingContext::<Constant, Operation>::new();
        let reference = Reference::new(ArrayReference::new(array.clone()), session.clone());
        assert_eq!(
            ImportingContext::<Session, ThroughSession>::import(&root, Value::Reference(reference.clone())).err(),
            Some(reference_error.clone()),
        );

        // A trace that is nested in such a trace imports values in the same way.
        let nested = NestedTracingContext::new(root);
        let imported =
            ImportingContext::<Session, ThroughSession>::import(&nested, Value::Array(array.clone())).unwrap();
        assert_eq!(imported.r#type().into_owned(), array_type);
        assert_eq!(
            ImportingContext::<Session, ThroughSession>::import(&nested, Value::Reference(reference)).err(),
            Some(reference_error),
        );

        // An eager region has a session as its parent. Its import also preserves the declared array type.
        let eager_region = NestedTracingContext::new(session);
        let imported = ImportingContext::<Session, ThroughSession>::import(&eager_region, Value::Array(array)).unwrap();
        assert_eq!(imported.r#type().into_owned(), array_type);
    }

    #[cfg(feature = "cuda-13")]
    #[test]
    fn test_session_cuda_kernel_execution_and_persistence() {
        let client = Platform::Cuda
            .client(Some(ClientOptions::GPU(GpuClientOptions {
                platform: Some(GpuPlatform::CUDA),
                allocator: GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
                ..Default::default()
            })))
            .unwrap();
        let mesh = domain_mesh(&client, "x", 1);
        let session = Session::builder().client(&client).build().unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(crate::kernels::tests::definition().operation().clone(), |(references, _)| {
                let value = ProjectedValue::new(references[0].read()?, ArrayType::scalar(DataType::I32));
                references[0].write(value.add(&value.one_like()?)?.value())?;
                Ok(())
            })
            .unwrap();

        // The observable scalar increment must execute through the handler. Keeping inputs live verifies that XLA
        // preserves functional array semantics while supplying an initialized aliased writable result.
        let artifact = CudaKernelArtifact::new(
            CudaArtifactFormat::Ptx,
            b".version 7.0\n.target sm_80\n.address_size 64\n.visible .entry increment(.param .u64 data) {\n\
              .reg .b64 pointer;\n.reg .b32 value;\nld.param.u64 pointer, [data];\nld.global.u32 value, [pointer];\n\
              add.u32 value, value, 1;\nst.global.u32 [pointer], value;\nret;\n}\n"
                .to_vec(),
            "increment",
            "compute_80",
            CudaKernelLaunchDimensions::new([1; 3], [1; 3], 0).unwrap(),
            CudaKernelAbi::new("ryft.kernel.pointer", 1, vec![CudaKernelParameterType::DevicePointer]).unwrap(),
        )
        .unwrap();

        /// Hand-authored artifact fixture admitted only for the exact verified scalar increment body.
        struct IncrementCompiler {
            artifact: CudaKernelArtifact,
            semantic: String,
        }

        /// PTX fixture target requiring the actual CUDA platform, FFI ABI, and supported device architecture.
        struct IncrementTarget;

        impl crate::kernels::KernelTarget for IncrementTarget {
            fn admit_execution(
                &self,
                facts: &crate::kernels::KernelExecutionFacts,
            ) -> Result<(), crate::kernels::KernelEmbeddingError> {
                let supported_devices = !facts.devices().is_empty()
                    && facts.devices().iter().all(|device| match device.attributes().get("compute_capability") {
                        Some(ryft_pjrt::Value::String(capability)) => capability
                            .split('.')
                            .next()
                            .and_then(|major| major.parse::<usize>().ok())
                            .is_some_and(|major| major >= 8),
                        _ => false,
                    });
                if !facts.platform_name().eq_ignore_ascii_case("cuda")
                    || !facts.has_ffi_extension()
                    || facts.pjrt_version().major != ryft_pjrt::VERSION.major
                    || facts.pjrt_version().minor < ryft_pjrt::VERSION.minor
                    || !supported_devices
                {
                    return Err(crate::kernels::KernelEmbeddingError::Invalid {
                        message:
                            "increment fixture requires CUDA compute capability 8.0 or newer and compatible PJRT FFI"
                                .to_owned(),
                    });
                }
                Ok(())
            }
        }

        impl KernelCompiler for IncrementCompiler {
            type Target = IncrementTarget;
            type Options = ();
            type Output = CudaKernelArtifact;
            type Error = Infallible;

            fn admit(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &IncrementTarget,
                options: &(),
                schedule: &KernelSchedule,
            ) -> Result<(), KernelCompilationError<Infallible>> {
                let _ = (target, options, schedule);
                if kernel.definition().semantic_key().unwrap() != self.semantic {
                    return Err(KernelCompilationError::Incompatible {
                        message: "increment fixture body changed".to_owned(),
                    });
                }
                Ok(())
            }

            fn configuration_key(
                &self,
                target: &IncrementTarget,
                options: &(),
                schedule: &KernelSchedule,
            ) -> Result<Vec<u8>, KernelCompilationError<Infallible>> {
                let _ = (target, options, schedule);
                let mut key = b"increment-fixture-v1;compute_80;pointer-abi-v1;grid1;block1;shared0".to_vec();
                key.extend_from_slice(self.artifact.bytes());
                Ok(key)
            }

            fn compile(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &IncrementTarget,
                options: &(),
                schedule: &KernelSchedule,
            ) -> Result<CudaKernelArtifact, KernelCompilationError<Infallible>> {
                let _ = (kernel, target, options, schedule);
                Ok(self.artifact.clone())
            }
        }

        let compiler = KernelCompilerBinding::new(
            IncrementCompiler { artifact, semantic: definition.semantic_key().unwrap() },
            IncrementTarget,
            (),
            KernelSchedule::default(),
            CudaKernelEmbedding::new(CUDA_KERNEL_CUSTOM_CALL_TARGET.to_owned(), vec![0]),
            1,
        )
        .unwrap();
        let scalar = ArrayType::scalar(DataType::I32);
        let (_, program) = TracingContext::<Constant, Operation>::trace(
            |inputs: Vec<CoreTracer<TracingContext<Constant, Operation>>>| {
                stage_kernel(inputs[0].context(), &definition, &inputs)
            },
            definition.operation().input_types(),
        )
        .unwrap();
        assert!(program.effects().classes().contains(EffectClass::OrderedState));

        let options = Options::new(mesh.clone()).with_kernel_compiler(compiler);
        let lowered = session.lower_program(&program, 0, &options).unwrap();
        assert!(
            lowered
                .invocation()
                .runtime_requirements()
                .iter()
                .any(|requirement| requirement.identifier() == "ryft.kernel.cuda")
        );
        assert!(lowered.invocation().kernel_execution_facts().is_some());
        assert!(!lowered.invocation().boundary_mapping().has_effects());

        let compiled = session.compile_program(&lowered).unwrap();
        let input = Array::from_host_buffer(&session, scalar, None, None, 42i32.to_ne_bytes()).unwrap();
        let outputs = session.execute_program(&compiled, vec![input.clone()]).unwrap();
        let bytes = compiled.serialize().unwrap().unwrap();
        let restored_session = Session::builder().client(&client).build().unwrap();
        let restored = restored_session.restore_compiled_program(&lowered, &bytes).unwrap().unwrap();
        assert!(
            restored
                .invocation()
                .runtime_requirements()
                .iter()
                .any(|requirement| requirement.identifier() == "ryft.kernel.cuda")
        );

        let restored_outputs = restored_session.execute_program(&restored, vec![outputs[0].clone()]).unwrap();
        for (array, expected) in [(&input, 42), (&outputs[0], 43), (&restored_outputs[0], 44)] {
            assert_eq!(array.copy_to_host().unwrap().elements::<i32>().unwrap(), vec![expected]);
        }
        drop(outputs);
        drop(restored_outputs);

        // Both sessions retain their native launchers until the final queued execution completes, even though
        // neither this call's outputs nor the session's public handles are retained by the caller.
        drop(session.execute_program(&compiled, vec![input.clone()]).unwrap());
        drop(restored_session.execute_program(&restored, vec![input.clone()]).unwrap());
        drop(input);
        drop(restored_session);
        drop(session);
    }
}
