use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::fmt::{Debug, Formatter};
use std::io::Write;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::ThreadId;

use serde::{Deserialize, Deserializer, Serialize};

use ryft_core::{CustomCallAttribute, CustomCallOperation, DeviceMesh};
use ryft_pjrt::extensions::ffi::{FfiCallFrame, FfiError, FfiExecutionContext, FfiTypeId, FfiUserData};
use ryft_pjrt::{Client, ExecutionContext, ExecutionFence, NamedValue};

pub use ryft_pjrt::EXECUTION_CONTEXT_OPTION;

use crate::operations::assertions::assertion_runtime_provider;
use crate::operations::debugging::print_runtime_provider;
use crate::{Error, KernelRuntime, Platform};

/// Represents errors produced while declaring [`RuntimeRequirement`]s, configuring [`RuntimeExtensions`], initializing
/// a [`RuntimeExtension`], or attaching native user data to [`ExecutionResources`]. Runtime APIs return these errors
/// through [`Error::Runtime`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum RuntimeError {
    #[error("invalid runtime requirement: {reason}")]
    InvalidRequirement { reason: String },

    #[error("conflicting requirements for runtime extension `{identifier}`")]
    ConflictingRequirements { identifier: String },

    #[error("no provider is configured for runtime extension `{identifier}`")]
    MissingProvider { identifier: String },

    #[error("a provider is already configured for runtime extension `{identifier}`")]
    DuplicateProvider { identifier: String },

    #[error("runtime extension `{identifier}` does not support ABI version {version}")]
    UnsupportedVersion { identifier: String, version: u32 },

    #[error("runtime extension `{identifier}` does not support platform `{platform}`")]
    UnsupportedPlatform { identifier: String, platform: String },

    #[error("invalid configuration for runtime extension `{identifier}`: {reason}")]
    InvalidConfiguration { identifier: String, reason: String },

    #[error("recursive initialization of runtime extension `{identifier}`")]
    RecursiveInitialization { identifier: String },

    #[error("execution context already contains user data for FFI type {type_id}")]
    DuplicateUserData { type_id: i64 },
}

/// Reserved attribute of a source operation that holds canonical runtime requirements. XLA lowering consumes this
/// attribute and does not forward it to the native custom call handler. Other custom call attributes retain their
/// usual meaning.
pub const RUNTIME_REQUIREMENTS_ATTRIBUTE: &str = "ryft.runtime.requirements";

/// Maximum size of one encoded runtime requirement annotation, in bytes.
pub const MAX_RUNTIME_REQUIREMENTS_BYTES: usize = 1024 * 1024;

/// Immutable, portable identity of a runtime extension contract. Identifiers must be non-empty and contain no
/// NUL characters. Each provider defines the invocation contract of every ABI version it supports. Compiled programs
/// retain only these requirements. The invoking [`Session`](crate::Session) resolves them through its configured
/// [`RuntimeProvider`]s, so cached executables retain no producing session or initialized extensions.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuntimeRequirement {
    /// Namespaced identity of the runtime contract.
    #[serde(deserialize_with = "RuntimeRequirement::deserialize_identifier")]
    identifier: String,

    /// Version of the extension's invocation ABI.
    abi_version: u32,
}

impl RuntimeRequirement {
    /// ABI version shared by the built-in runtime providers.
    const BUILTIN_ABI_VERSION: u32 = 1;

    /// Creates a [`RuntimeRequirement`] after validating its identifier.
    #[inline]
    pub fn new(identifier: impl Into<String>, abi_version: u32) -> Result<Self, Error> {
        let identifier = identifier.into();
        validate_identifier(&identifier)?;
        Ok(Self { identifier, abi_version })
    }

    /// Creates a requirement for a known built-in contract identifier using the built-in ABI version, which is the
    /// ABI version of the runtime providers of this crate and of the platform crates that integrate with it (e.g., the
    /// CUDA kernel runtime of `ryft-cuda`). A provider of such a requirement checks it with [`Self::validate_builtin`].
    ///
    /// # Panics
    ///
    /// Panics if `identifier` is not a valid identifier (refer to [`Self::new`]), which a known built-in contract
    /// identifier always is.
    #[inline]
    pub fn builtin(identifier: &str) -> Self {
        Self::new(identifier, Self::BUILTIN_ABI_VERSION).unwrap()
    }

    /// Validates that this requirement names `identifier` and uses the built-in ABI version (refer to
    /// [`Self::builtin`]). A [`RuntimeProvider`] of a built-in contract calls this function before it initializes
    /// its runtime, and it returns [`RuntimeError::InvalidRequirement`] for another identifier and
    /// [`RuntimeError::UnsupportedVersion`] for another ABI version.
    #[inline]
    pub fn validate_builtin(&self, identifier: &str) -> Result<(), Error> {
        if self.identifier() != identifier {
            return Err(RuntimeError::InvalidRequirement {
                reason: format!("expected runtime extension `{identifier}`"),
            }
            .into());
        }

        if self.abi_version() != Self::BUILTIN_ABI_VERSION {
            return Err(RuntimeError::UnsupportedVersion {
                identifier: identifier.into(),
                version: self.abi_version(),
            }
            .into());
        }

        Ok(())
    }

    /// Returns the namespaced runtime contract identifier.
    #[inline]
    pub fn identifier(&self) -> &str {
        &self.identifier
    }

    /// Returns the requested invocation ABI version.
    #[inline]
    pub fn abi_version(&self) -> u32 {
        self.abi_version
    }

    /// Deserializes a runtime identifier and applies the same validation as [`Self::new`].
    fn deserialize_identifier<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
        let identifier = String::deserialize(deserializer)?;
        validate_identifier(&identifier).map_err(serde::de::Error::custom)?;
        Ok(identifier)
    }
}

/// Sorts and deduplicates the provided [`RuntimeRequirement`]s, rejecting incompatible declarations for one identifier.
pub fn normalize_runtime_requirements<R: IntoIterator<Item = RuntimeRequirement>>(
    requirements: R,
) -> Result<Vec<RuntimeRequirement>, Error> {
    let mut canonical = BTreeMap::new();
    for requirement in requirements {
        validate_identifier(requirement.identifier())?;
        if let Some(previous) = canonical.get(requirement.identifier()) {
            if previous != &requirement {
                return Err(RuntimeError::ConflictingRequirements { identifier: requirement.identifier.clone() }.into());
            }
        } else {
            canonical.insert(requirement.identifier.clone(), requirement);
        }
    }
    Ok(canonical.into_values().collect())
}

/// Encoding version emitted by [`CustomCallOperationExtension::with_runtime_requirements`].
const RUNTIME_REQUIREMENTS_ENCODING_VERSION: u32 = 1;

/// XLA runtime requirement annotations for a [`CustomCallOperation`].
pub trait CustomCallOperationExtension: Sized {
    /// Declares the native runtime contracts a custom call needs by encoding its [`RuntimeRequirement`]s in the
    /// [`RUNTIME_REQUIREMENTS_ATTRIBUTE`] for XLA lowering. Identical requirements deduplicate. An empty list skips
    /// annotation. XLA lowering consumes the annotation and excludes it from the attributes passed to the native
    /// Foreign Function Interface (FFI) handler.
    ///
    /// # Errors
    ///
    /// Returns an error if the operation already has an annotation, if requirements conflict, or if the encoded
    /// annotation exceeds [`MAX_RUNTIME_REQUIREMENTS_BYTES`].
    fn with_runtime_requirements<R: IntoIterator<Item = RuntimeRequirement>>(
        self,
        requirements: R,
    ) -> Result<Self, Error>;

    /// Reads and validates the [`RUNTIME_REQUIREMENTS_ATTRIBUTE`] of a custom call and returns its canonical
    /// [`RuntimeRequirement`]s. Returns an empty list when the attribute is absent.
    ///
    /// # Errors
    ///
    /// Returns an error for duplicate annotations, invalid or unsupported encodings, conflicting requirements,
    /// or annotations that exceed [`MAX_RUNTIME_REQUIREMENTS_BYTES`].
    fn runtime_requirements(&self) -> Result<Vec<RuntimeRequirement>, Error>;
}

impl CustomCallOperationExtension for CustomCallOperation {
    fn with_runtime_requirements<R: IntoIterator<Item = RuntimeRequirement>>(
        self,
        requirements: R,
    ) -> Result<Self, Error> {
        if self.attributes().iter().any(|(name, _)| name == RUNTIME_REQUIREMENTS_ATTRIBUTE) {
            return Err(
                RuntimeError::InvalidRequirement { reason: "duplicate runtime-requirement annotation".into() }.into()
            );
        }

        let requirements = normalize_runtime_requirements(requirements)?;
        if requirements.is_empty() {
            return Ok(self);
        }

        let encoded = encode_bounded_metadata(
            &(RUNTIME_REQUIREMENTS_ENCODING_VERSION, requirements),
            MAX_RUNTIME_REQUIREMENTS_BYTES,
        )
        .map_err(|error| RuntimeError::InvalidRequirement { reason: error.to_string() })?
        .ok_or_else(|| Error::SizeLimitExceeded {
            message: "runtime requirements exceed the metadata size limit".into(),
        })?;

        Ok(self.with_attribute(RUNTIME_REQUIREMENTS_ATTRIBUTE, encoded))
    }

    fn runtime_requirements(&self) -> Result<Vec<RuntimeRequirement>, Error> {
        let mut annotations = self.attributes().iter().filter(|(name, _)| name == RUNTIME_REQUIREMENTS_ATTRIBUTE);
        let Some((_, attribute)) = annotations.next() else {
            return Ok(Vec::new());
        };

        if annotations.next().is_some() {
            return Err(
                RuntimeError::InvalidRequirement { reason: "duplicate runtime-requirement annotation".into() }.into()
            );
        }

        let CustomCallAttribute::String(encoded) = attribute else {
            return Err(RuntimeError::InvalidRequirement {
                reason: "runtime requirements must be encoded as a string".into(),
            }
            .into());
        };

        if encoded.len() > MAX_RUNTIME_REQUIREMENTS_BYTES {
            return Err(Error::SizeLimitExceeded {
                message: "runtime requirements exceed the metadata size limit".into(),
            });
        }

        let (version, requirements): (u32, Vec<RuntimeRequirement>) = serde_json::from_str(encoded)
            .map_err(|error| RuntimeError::InvalidRequirement { reason: error.to_string() })?;
        if version != RUNTIME_REQUIREMENTS_ENCODING_VERSION {
            return Err(RuntimeError::InvalidRequirement {
                reason: format!("unsupported runtime-requirement encoding version {version}"),
            }
            .into());
        }

        normalize_runtime_requirements(requirements)
    }
}

/// Extends [`FfiCallFrame`] with access to data supplied by a session's [`RuntimeExtension`]s.
pub trait FfiCallFrameExtension<'o> {
    /// Returns the invocation context and the non-null pointer registered under `type_id` through
    /// [`ExecutionResources::add_ffi_user_data`]. The session keeps the data alive through execution completion.
    /// A handler may interpret the pointer only as the type its provider registered. `owner` names the runtime
    /// in error messages.
    ///
    /// # Errors
    ///
    /// Returns [`FfiError::InvalidArgument`] if the invocation lacks a marked execution context, if looking up
    /// the runtime data fails, or if the registered pointer is null.
    fn session_runtime_data(
        &self,
        type_id: FfiTypeId,
        owner: &str,
    ) -> Result<(FfiExecutionContext<'o>, *mut c_void), FfiError>;
}

impl<'o> FfiCallFrameExtension<'o> for FfiCallFrame<'o> {
    fn session_runtime_data(
        &self,
        type_id: FfiTypeId,
        owner: &str,
    ) -> Result<(FfiExecutionContext<'o>, *mut c_void), FfiError> {
        let missing = || FfiError::invalid_argument(format!("missing session {owner} runtime"));
        let context = self.context().map_err(|_| missing())?;
        let data = context.user_data(type_id).map_err(|_| missing())?.data;
        if data.is_null() {
            return Err(missing());
        }
        Ok((context, data))
    }
}

/// Encodes a portable runtime or custom call annotation as compact JSON while enforcing its byte limit during
/// serialization. Returns [`None`] when the encoded data would exceed `maximum_bytes`. Each metadata owner chooses
/// the limit and reports it in its own error type.
///
/// # Errors
///
/// Returns the JSON serialization error if `value` cannot be encoded.
pub fn encode_bounded_metadata<T: ?Sized + Serialize>(
    value: &T,
    maximum_bytes: usize,
) -> Result<Option<String>, serde_json::Error> {
    /// Accumulates only complete writes that fit the caller's metadata budget.
    struct Annotation {
        /// Encoded JSON bytes.
        bytes: Vec<u8>,

        /// Maximum number of encoded bytes accepted.
        maximum_bytes: usize,

        /// Distinguishes a size rejection from other serialization errors.
        exceeded: bool,
    }

    impl Write for Annotation {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if bytes.len() > self.maximum_bytes - self.bytes.len() {
                self.exceeded = true;
                return Err(std::io::Error::other("metadata size limit exceeded"));
            }
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let mut encoded = Annotation { bytes: Vec::new(), maximum_bytes, exceeded: false };
    let result = serde_json::to_writer(&mut encoded, value);

    if encoded.exceeded {
        return Ok(None);
    }

    result?;

    Ok(Some(String::from_utf8(encoded.bytes).expect("JSON serialization writes UTF-8")))
}

/// Factory for one named runtime contract, configured before a session is constructed. Providers use the invoking
/// client to validate their settings, the requested ABI, and the client's native capabilities before returning an
/// instance. Instances must not retain an owning session handle. Reentry into an unfinished initializer is rejected.
/// A nested initialization also cannot wait for another thread's initializer in the same session, which prevents
/// dependency cycles between concurrent providers.
///
/// Providers register native types with explicit IDs from [`FfiTypeId::from_name`] and handlers through PJRT during
/// initialization. Type registration is idempotent, and XLA accepts re-registration of an identical handler. Each
/// session's providers can therefore register again without bookkeeping that is global to the process, while native
/// handlers look up their user data with the same constant ID.
///
/// Providers and extensions own their state, and they may hold the client, which lives for the rest of the process.
/// See [`RuntimeExtensions`] for how a session configures providers and uses its initialized extensions.
///
/// # Example
///
/// ```no_run
/// # use std::sync::Arc;
/// #
/// # use ryft_core::CustomCallOperation;
/// # use ryft_pjrt::Client;
/// # use ryft_xla::sessions::{
/// #     CustomCallOperationExtension, RuntimeExtension, RuntimeExtensions, RuntimeProvider, RuntimeRequirement,
/// # };
/// # use ryft_xla::{Error, RuntimeError, Session};
///
/// struct Runtime { client: &'static Client<'static> }
///
/// impl RuntimeExtension for Runtime {}
///
/// struct Provider;
///
/// impl RuntimeProvider for Provider {
///     fn identifier(&self) -> &str { "example.runtime" }
///
///     fn initialize(
///         &self,
///         client: &'static Client<'static>,
///         requirement: &RuntimeRequirement,
///     ) -> Result<Arc<dyn RuntimeExtension>, Error> {
///         if requirement.abi_version() != 1 {
///             return Err(RuntimeError::UnsupportedVersion {
///                 identifier: self.identifier().into(), version: requirement.abi_version(),
///             }.into());
///         }
///
///         // Validate provider settings and client capabilities, then register this contract's native handlers here.
///         Ok(Arc::new(Runtime { client }))
///     }
/// }
///
/// fn configure(client: &'static Client<'static>) -> Result<Session, Error> {
///     let providers = RuntimeExtensions::new().with_provider(Arc::new(Provider))?;
///     let requirement = RuntimeRequirement::new("example.runtime", 1)?;
///     let operation = CustomCallOperation::new("example.call", vec![]).with_runtime_requirements([requirement])?;
///
///     // Apply `operation` in the staged program. XLA consumes its reserved runtime annotation during lowering.
///     Session::builder().client(client).runtime_extensions(providers).build()
/// }
/// ```
pub trait RuntimeProvider: Send + Sync {
    /// Returns the contract identifier that this provider implements.
    fn identifier(&self) -> &str;

    /// Validates and initializes one contract instance associated with `client`. A failed initialization may be
    /// retried, so registration steps that are global to the plugin must be idempotent and preserve compatible partial
    /// progress.
    fn initialize(
        &self,
        client: &'static Client<'static>,
        requirement: &RuntimeRequirement,
    ) -> Result<Arc<dyn RuntimeExtension>, Error>;
}

/// Live extension instance shared by calls through one [`Session`](crate::Session). The session initializes one
/// instance for each [`RuntimeRequirement`] before it first compiles, loads, or executes a program that needs the
/// requirement. Later calls reuse the instance. The session keeps its stable allocation alive until all executions
/// borrowing extension data have completed. Implementations must synchronize native handler access across devices and
/// threads. Extensions that only register native handlers may use the default preparation behavior, which does not
/// create an execution context. A runtime cannot borrow a client that does not live for the rest of the process:
///
/// ```compile_fail
/// # use std::sync::Arc;
/// #
/// # use ryft_pjrt::Client;
/// # use ryft_xla::sessions::RuntimeExtension;
///
/// struct BorrowedRuntime<'c>(&'c Client<'c>);
///
/// impl<'c> RuntimeExtension for BorrowedRuntime<'c> {}
///
/// fn escaped<'c>(client: Client<'c>) -> Arc<dyn RuntimeExtension + 'c> {
///     Arc::new(BorrowedRuntime(&client))
/// }
/// ```
pub trait RuntimeExtension: Send + Sync {
    /// Checks device and participant restrictions for the invocation's mesh before native submission.
    /// Extensions that need live device information can retain the client they received during initialization.
    #[inline]
    fn validate(&self, mesh: &DeviceMesh) -> Result<(), Error> {
        let _ = mesh;
        Ok(())
    }

    /// Attaches invocation data before native submission and retains any additional resources needed through completion.
    /// The session calls this method on each required extension with the same [`ExecutionResources`] for the
    /// invocation.
    #[inline]
    fn prepare(&self, resources: &mut ExecutionResources) -> Result<(), Error> {
        let _ = resources;
        Ok(())
    }
}

/// Identifier of the built-in runtime provider for programs that carry an ordered I/O token across their executable
/// boundary. Lowering records this identifier in their [`RuntimeRequirement`]s.
pub const ORDERED_IO_RUNTIME_IDENTIFIER: &str = "ryft.ordered-io";

/// Platforms on which Ryft has verified that an ordered I/O token can cross the executable boundary (i.e., that a
/// program can take a token as an executable input and return one as an executable output, so that the effects of one
/// execution are ordered after those of the previous one). PJRT has no query for this capability, and a plugin that
/// lacks it may fail in ways that cannot be recovered from, so a platform is admitted by name. Add a platform here once
/// the ordered I/O execution tests pass on its plugin (e.g., the tests of `sessions/effects.rs` and the ordered print
/// tests of `operations/debugging.rs`, run with that platform as the execution platform).
///
/// CPU and CUDA are verified by those tests. ROCm is admitted on the evidence of XLA's source and has not been run on
/// an AMD GPU. Its plugin uses the same client, executor, and FFI custom call implementation as the CUDA plugin, with
/// no branch on the platform in any of them. The Metal and MPS plugins are not admitted, because the former rejects
/// tokens in function signatures and neither implements the FFI extension that ordered effects such as `print` need.
const VERIFIED_ORDERED_IO_PLATFORMS: [Platform; 3] = [Platform::Cpu, Platform::Cuda, Platform::Rocm];

/// Returns the built-in [`RuntimeProvider`] of [`ORDERED_IO_RUNTIME_IDENTIFIER`], which admits a session to programs
/// that carry an ordered I/O token across their executable boundary. It admits the platforms on which Ryft has verified
/// that (i.e., CPU, CUDA, and ROCm) and the additional `platforms`, which are platform names as
/// [`Client::platform_name`] reports them, compared without regard to case. On any other platform, such a program
/// fails with [`RuntimeError::UnsupportedPlatform`] when the session first needs the extension.
///
/// [`RuntimeExtensions::new`] holds this provider with no additional platforms. Pass `platforms` only for a platform
/// on whose plugin you have verified that tokens cross the executable boundary, because the provider does not check
/// it, and install the result with [`RuntimeExtensions::with_replaced_provider`].
///
/// # Example
///
/// ```no_run
/// # use ryft_pjrt::Client;
/// # use ryft_xla::sessions::{RuntimeExtensions, ordered_io_runtime_provider};
/// # use ryft_xla::{Error, Session};
/// fn configure(client: &'static Client<'static>) -> Result<Session, Error> {
///     // The caller has verified ordered I/O on the plugin whose platform name is `metal`.
///     let extensions = RuntimeExtensions::new().with_replaced_provider(ordered_io_runtime_provider(["metal"]))?;
///     Session::builder().client(client).runtime_extensions(extensions).build()
/// }
/// ```
#[inline]
pub fn ordered_io_runtime_provider<P: Into<String>>(
    platforms: impl IntoIterator<Item = P>,
) -> Arc<dyn RuntimeProvider> {
    Arc::new(OrderedIoRuntimeProvider { platforms: platforms.into_iter().map(Into::into).collect() })
}

/// Built-in provider that checks whether the platform supports ordered I/O token transport.
struct OrderedIoRuntimeProvider {
    /// Names of the platforms that the caller admits in addition to [`VERIFIED_ORDERED_IO_PLATFORMS`].
    platforms: Vec<String>,
}

impl OrderedIoRuntimeProvider {
    /// Returns whether this provider admits the platform that a client reports as `platform_name`.
    fn admits(&self, platform_name: &str) -> bool {
        VERIFIED_ORDERED_IO_PLATFORMS
            .iter()
            .any(|platform| platform_name.eq_ignore_ascii_case(&platform.to_string()))
            || self.platforms.iter().any(|platform| platform_name.eq_ignore_ascii_case(platform))
    }
}

impl RuntimeProvider for OrderedIoRuntimeProvider {
    fn identifier(&self) -> &str {
        ORDERED_IO_RUNTIME_IDENTIFIER
    }

    fn initialize(
        &self,
        client: &'static Client<'static>,
        requirement: &RuntimeRequirement,
    ) -> Result<Arc<dyn RuntimeExtension>, Error> {
        requirement.validate_builtin(self.identifier())?;
        let platform_name = client.platform_name()?;
        if !self.admits(&platform_name) {
            return Err(RuntimeError::UnsupportedPlatform {
                identifier: self.identifier().to_string(),
                platform: platform_name.into_owned(),
            }
            .into());
        }
        Ok(Arc::new(OrderedIoRuntime))
    }
}

/// Runtime for ordered I/O token transport, which requires no per-invocation resources.
struct OrderedIoRuntime;

impl RuntimeExtension for OrderedIoRuntime {}

/// Invocation data and retained resources for one native submission. Retain stable allocations such as `Arc<T>`
/// before attaching pointers into them. If preparation fails, the context is destroyed before the retained resources.
/// After submission, the session keeps the resources alive through the joined execution fence, including when callers
/// discard the outputs. Extensions share one execution context, created on the first native user data attachment.
/// Ordinary execution and extensions that only register native handlers need no extra destruction barrier.
pub struct ExecutionResources {
    /// Client receiving this invocation's context.
    client: &'static Client<'static>,

    /// [`ExecutionContext`], allocated only when invocation data is first attached. Fields drop in declaration order,
    /// so this context is destroyed before the retained resources, including when preparation fails.
    context: Option<ExecutionContext>,

    /// Type identifiers installed for this invocation.
    user_data: HashSet<FfiTypeId>,

    /// Additional resources held through execution. After submission this holds resources of completed executions
    /// until the caller has released its work reservations and reference guards.
    retained: RetainedExecutionResources,
}

impl ExecutionResources {
    /// Returns the client receiving the invocation.
    #[inline]
    pub fn client(&self) -> &'static Client<'static> {
        self.client
    }

    /// Keeps a resource alive until the whole execution completes. The session collects completed resources during
    /// later submissions or at teardown. If the resource needs to refer back to its owning session, use a weak
    /// reference to avoid an ownership cycle. When native user data points into the resource, use an allocation such
    /// as [`Arc`] or [`Box`] to keep the pointee's address stable when moving the resource into this method.
    #[inline]
    pub fn retain<T: 'static + Send + Sync>(&mut self, resource: T) {
        self.retained.push(Box::new(resource));
    }

    /// Adds one borrowed native user data binding to this invocation, creating the context lazily. `data` pairs a
    /// native [`FfiTypeId`] with a raw pointer, which the native handlers of this invocation look up by that type ID
    /// and dereference during execution. A native handler must not look up user data in an execution that has no
    /// execution context (e.g., one that PJRT runs directly without one), because XLA dereferences the missing context
    /// without checking for it and crashes. Handlers that require session data can use
    /// [`FfiCallFrameExtension::session_runtime_data`], which checks for the [`EXECUTION_CONTEXT_OPTION`] that the
    /// session passes with every context.
    ///
    /// # Safety
    ///
    /// Neither the pointer nor its pointee is checked. The pointer must point to a value of the type registered under
    /// its native type ID and remain stable until completion. The session's runtime instance or a resource held through
    /// [`Self::retain`] must keep the pointee alive. Native handlers may access it concurrently on several devices, so
    /// the pointee must support those accesses. The function is public so that third-party FFI integrations can attach
    /// their own data, and its `unsafe` boundary keeps native pointer insertion explicit.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::DuplicateUserData`] if this invocation already holds user data for the same type ID,
    /// and an [`Error`] if the execution context cannot be created or the native insertion fails.
    pub unsafe fn add_ffi_user_data(&mut self, data: FfiUserData) -> Result<(), Error> {
        let type_id = data.type_id;
        if self.user_data.contains(&type_id) {
            return Err(RuntimeError::DuplicateUserData { type_id: type_id.into() }.into());
        }

        if self.context.is_none() {
            self.context = Some(self.client.execution_context()?);
        }

        unsafe { self.context.as_ref().unwrap().add_ffi_user_data(data) }?;

        // The type ID is recorded only after the native insertion succeeds, so that a failed call can be retried.
        self.user_data.insert(type_id);

        Ok(())
    }

    /// Takes the native context and its execute options for submission. The resources it borrows stay with this
    /// invocation if submission fails. On success, pass the returned borrow to [`RuntimeRegistry::retain`] so they
    /// outlive the fence. Even a context without additional resources needs tracking because it can borrow from a
    /// runtime instance.
    pub(crate) fn take_for_submission(
        &mut self,
    ) -> (Option<ExecutionContext>, Vec<NamedValue>, Option<&mut RetainedExecutionResources>) {
        let context = self.context.take();
        let options = if context.is_some() { execution_context_options().into() } else { Vec::new() };
        let resources = (context.is_some() || !self.retained.is_empty()).then_some(&mut self.retained);
        (context, options, resources)
    }
}

/// Invocation resources retained by the session through execution.
pub(crate) type RetainedExecutionResources = Vec<Box<dyn Send + Sync>>;

/// Configures the runtime extensions available to a [`Session`](crate::Session), such as native print handlers and
/// precompiled kernel launchers.
///
/// Supply this configuration through [`SessionBuilder::runtime_extensions`](super::SessionBuilder::runtime_extensions)
/// before building a session. [`Self::new`] includes the built-in providers, and [`Self::with_provider`] adds another
/// [`RuntimeProvider`] under its contract identifier. Programs declare the native support they need through
/// [`RuntimeRequirement`]s, each of which names a provider and specifies the required ABI version.
///
/// On first use of a requirement during compilation, loading, or execution, the session calls the matching
/// [`RuntimeProvider::initialize`] with its PJRT [`Client`]. The session reuses the resulting [`RuntimeExtension`]
/// for later calls that need the same requirement. Sessions built from the same configuration each initialize their
/// own instances. Compiled programs carry the requirements so another compatible session can resolve them through
/// its own providers.
///
/// Before each native submission, the session calls [`RuntimeExtension::validate`] for the invocation's mesh and
/// [`RuntimeExtension::prepare`] to attach any invocation data to shared [`ExecutionResources`]. The session keeps
/// those resources alive until execution completes, even if callers discard the outputs.
///
/// The [provider example](RuntimeProvider#example) shows how to implement a provider, add it to a session,
/// and annotate the custom calls that require it.
#[derive(Clone)]
pub struct RuntimeExtensions {
    /// [`RuntimeProvider`]s keyed by their public contract identifiers.
    providers: BTreeMap<String, Arc<dyn RuntimeProvider>>,
}

impl RuntimeExtensions {
    /// Creates the built-in [`RuntimeExtensions`], with providers for assertions (i.e., `ryft.assert`), ordered I/O
    /// (i.e., `ryft.ordered-io`), and printing (i.e., `ryft.print`). A compiler [binding](crate::KernelCompilerBinding)
    /// can supply a private launcher for locally compiled kernels. Use [`Self::with_provider`] for trusted native
    /// calls or restored executables. Explicit providers take precedence. The session initializes runtime extensions
    /// on demand. Creating this configuration does not load accelerator drivers.
    pub fn new() -> Self {
        let mut configuration = Self::empty();
        for provider in [
            ordered_io_runtime_provider(std::iter::empty::<String>()),
            print_runtime_provider(None),
            assertion_runtime_provider(),
        ] {
            configuration = configuration.with_provider(provider).unwrap();
        }
        configuration
    }

    /// Creates an empty provider configuration for explicit integrations.
    #[inline]
    pub fn empty() -> Self {
        Self { providers: BTreeMap::new() }
    }

    /// Adds a provider, rejecting a duplicate identifier.
    pub fn with_provider(mut self, provider: Arc<dyn RuntimeProvider>) -> Result<Self, Error> {
        validate_identifier(provider.identifier())?;
        let identifier = provider.identifier().to_owned();
        if self.providers.contains_key(&identifier) {
            return Err(RuntimeError::DuplicateProvider { identifier }.into());
        }
        self.providers.insert(identifier, provider);
        Ok(self)
    }

    /// Explicitly replaces a configured provider before session construction. This does not replace an incompatible
    /// native registration that is global to the plugin and does not mutate existing sessions using a cloned
    /// configuration.
    pub fn with_replaced_provider(mut self, provider: Arc<dyn RuntimeProvider>) -> Result<Self, Error> {
        validate_identifier(provider.identifier())?;
        let identifier = provider.identifier().to_owned();
        if !self.providers.contains_key(&identifier) {
            return Err(RuntimeError::MissingProvider { identifier }.into());
        }
        self.providers.insert(identifier, provider);
        Ok(self)
    }

    /// Returns configured [`RuntimeProvider`] identifiers in deterministic order.
    #[inline]
    pub fn identifiers(&self) -> impl Iterator<Item = &str> {
        self.providers.keys().map(String::as_str)
    }
}

impl Default for RuntimeExtensions {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Debug for RuntimeExtensions {
    #[inline]
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RuntimeExtensions")
            .field("identifiers", &self.identifiers().collect::<Vec<_>>())
            .finish()
    }
}

/// Resolves [`RuntimeRequirement`]s for one [`Session`](crate::Session) and keeps its extension resources alive through
/// native execution. The registry uses [`RuntimeExtensions`] to look up providers and caches the [`RuntimeExtension`]
/// instances they initialize. It gathers invocation resources before submission and tracks the resulting fences so
/// native handlers can use those resources even if the caller drops the outputs.
pub(crate) struct RuntimeRegistry {
    /// PJRT [`Client`] borrowed for the life of the process and passed to each [`RuntimeProvider::initialize`] call.
    client: &'static Client<'static>,

    /// [`RuntimeExtensions`] supplied when the session was built. Its providers stay fixed for this registry.
    extensions: RuntimeExtensions,

    /// One slot per [`RuntimeRequirement`], including its ABI version. Each slot coordinates initialization and holds
    /// the instance once it is ready.
    instances: Mutex<HashMap<RuntimeRequirement, Arc<RuntimeInitializationSlot>>>,

    /// Fences and retained resources for submissions with an execution context or additional invocation resources.
    pending: Mutex<Vec<PendingExecution>>,
}

impl RuntimeRegistry {
    /// Creates a [`RuntimeRegistry`] for `client` using the providers in `extensions`. Each registry initializes its
    /// own instances on demand, even when several registries share the same providers.
    pub(crate) fn new(client: &'static Client<'static>, extensions: RuntimeExtensions) -> Self {
        Self { client, extensions, instances: Mutex::new(HashMap::new()), pending: Mutex::new(Vec::new()) }
    }

    /// Whether the caller explicitly installed the provider, independently of any locally compiled program.
    #[inline]
    pub(crate) fn has_provider(&self, identifier: &str) -> bool {
        self.extensions.providers.contains_key(identifier)
    }

    /// Makes the required [`RuntimeExtension`] instances available before the [`Session`](crate::Session) compiles
    /// or loads an executable. Duplicate requirements share one instance. For example, the first program that needs
    /// `ryft.print` causes the provider to register its native handler, and later programs reuse the initialized
    /// extension.
    ///
    /// # Errors
    ///
    /// Propagates errors from normalizing `requirements` or resolving an extension through [`Self::instance`].
    pub(crate) fn ensure(&self, requirements: &[RuntimeRequirement]) -> Result<(), Error> {
        self.ensure_with_kernels(requirements, &[])
    }

    /// Resolves ordinary providers and, for a local compilation, its private kernel runtimes.
    pub(crate) fn ensure_with_kernels(
        &self,
        requirements: &[RuntimeRequirement],
        kernels: &[KernelRuntime],
    ) -> Result<(), Error> {
        for requirement in normalize_runtime_requirements(requirements.iter().cloned())? {
            self.instance(&requirement, kernels)?;
        }
        Ok(())
    }

    /// Prepares a shared [`ExecutionResources`] for a native invocation. For each distinct requirement, it resolves
    /// an instance, validates the invocation's `mesh`, and lets the instance attach data or retain resources. The
    /// instances share one execution context, created when the first instance attaches Foreign Function Interface (FFI)
    /// user data. For example, the CUDA extension attaches a pointer to its runtime instance for the native handler to
    /// use during execution.
    ///
    /// # Errors
    ///
    /// Propagates errors from normalizing the requirements, resolving an instance, validating the mesh, or preparing
    /// resources.
    pub(crate) fn prepare(
        &self,
        requirements: &[RuntimeRequirement],
        mesh: &DeviceMesh,
        kernels: &[KernelRuntime],
    ) -> Result<ExecutionResources, Error> {
        let mut resources =
            ExecutionResources { client: self.client, context: None, user_data: HashSet::new(), retained: Vec::new() };
        for requirement in normalize_runtime_requirements(requirements.iter().cloned())? {
            let runtime = self.instance(&requirement, kernels)?;
            runtime.validate(mesh)?;
            runtime.prepare(&mut resources)?;
        }
        Ok(resources)
    }

    /// Retains invocation resources after a successful submission. Call this before reconstructing outputs so that the
    /// resources outlive native execution even if reconstruction fails. [`ExecutionResources::take_for_submission`]
    /// supplies [`Some`] when the invocation has resources or an execution context. The context can borrow from an
    /// extension instance, so it needs tracking even without additional resources. This function moves the resources
    /// of completed submissions into the caller's storage. Their destructors can synchronize the session or access a
    /// reference, so the caller releases that storage after publishing the submission and releasing its guards.
    pub(crate) fn retain(&self, fence: &ExecutionFence, resources: Option<&mut RetainedExecutionResources>) {
        let Some(resources) = resources else {
            return;
        };

        let mut pending = self.pending.lock().unwrap_or_else(|poisoned| {
            // An interrupted pass leaves unfinished submissions in the list with their resources.
            self.pending.clear_poison();
            poisoned.into_inner()
        });

        // Record the submission before polling fences so the registry still owns its resources if a poll panics.
        pending.push(PendingExecution { fence: fence.clone(), resources: std::mem::take(resources) });
        for execution in pending.extract_if(.., |execution| !matches!(execution.fence.is_ready(), Ok(false))) {
            resources.extend(execution.resources);
        }
    }

    /// Returns the cached instance for `requirement` or initializes it through the matching [`RuntimeProvider`]. The
    /// provider runs outside the registry and slot locks. If it returns an error or panics, the slot becomes available
    /// for a later attempt.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::MissingProvider`] if the session has no matching provider and propagates any error
    /// from initialization. To prevent deadlocks, a thread already initializing an extension in this registry receives
    /// [`RuntimeError::RecursiveInitialization`] if resolving the requirement would make it wait for an initializer.
    fn instance(
        &self,
        requirement: &RuntimeRequirement,
        kernels: &[KernelRuntime],
    ) -> Result<Arc<dyn RuntimeExtension>, Error> {
        // Check the current invocation before consulting the cache. A previous launch can leave a live launcher
        // in the slot, but a hand-authored call or a deserialized program cannot use it by naming its identifier.
        let provider = self
            .extensions
            .providers
            .get(requirement.identifier())
            .or_else(|| {
                kernels.iter().map(KernelRuntime::provider).find(|p| p.identifier() == requirement.identifier())
            })
            .ok_or_else(|| RuntimeError::MissingProvider { identifier: requirement.identifier.clone() })?;

        let slot = {
            let mut instances = self.instances.lock().expect("runtime registry mutex poisoned");
            Arc::clone(instances.entry(requirement.clone()).or_insert_with(|| {
                Arc::new(RuntimeInitializationSlot {
                    state: Mutex::new(RuntimeInitializationState::Empty),
                    state_changed: Condvar::new(),
                })
            }))
        };

        let current = std::thread::current().id();
        let mut state = slot.state.lock().expect("runtime initialization mutex poisoned");
        loop {
            match &*state {
                RuntimeInitializationState::Ready(runtime) => return Ok(Arc::clone(runtime)),
                RuntimeInitializationState::Running(owner) if *owner == current => {
                    return Err(
                        RuntimeError::RecursiveInitialization { identifier: requirement.identifier.clone() }.into()
                    );
                }
                RuntimeInitializationState::Running(_) => {
                    // Do not wait while this thread initializes another descriptor in the same registry. Two
                    // providers could otherwise each wait for the other's thread indefinitely. Release this slot
                    // before inspecting other slots so concurrent dependency checks never invert their lock order.
                    drop(state);
                    let slots = self
                        .instances
                        .lock()
                        .expect("runtime registry mutex poisoned")
                        .values()
                        .cloned()
                        .collect::<Vec<_>>();
                    let initializing = slots.iter().any(|slot| {
                        matches!(
                            *slot.state.lock().expect("runtime initialization mutex poisoned"),
                            RuntimeInitializationState::Running(owner) if owner == current
                        )
                    });
                    state = slot.state.lock().expect("runtime initialization mutex poisoned");
                    if matches!(*state, RuntimeInitializationState::Running(_)) {
                        if initializing {
                            return Err(RuntimeError::RecursiveInitialization {
                                identifier: requirement.identifier.clone(),
                            }
                            .into());
                        }
                        state = slot
                            .state_changed
                            .wait(state)
                            .expect("runtime initialization mutex poisoned while waiting");
                    }
                }
                RuntimeInitializationState::Empty => {
                    *state = RuntimeInitializationState::Running(current);
                    break;
                }
            }
        }

        // The slot stays marked as running while the provider initializes. Release its lock so nested lookups,
        // publication, and rollback can acquire it.
        drop(state);

        let guard = RuntimeInitializationGuard { slot: &slot, active: true };
        let runtime = provider.initialize(self.client, requirement)?;
        guard.publish(&runtime);
        Ok(runtime)
    }
}

impl Drop for RuntimeRegistry {
    fn drop(&mut self) {
        // Wait for tracked submissions to finish before dropping their resources and the initialized extensions.
        // Teardown has exclusive access to the pending list, even if its mutex was poisoned.
        let pending = std::mem::take(self.pending.get_mut().unwrap_or_else(PoisonError::into_inner));
        for execution in pending {
            // Failure is terminal too, and its diagnostics remain in the caller's fence and in effect and reference
            // state.
            match execution.fence.block_until_ready() {
                Ok(()) | Err(_) => {}
            }
        }
    }
}

/// State of a [`RuntimeInitializationSlot`] for one [`RuntimeRequirement`].
enum RuntimeInitializationState {
    /// The slot is available for an attempt. It starts here and returns here if initialization fails or unwinds.
    Empty,

    /// One thread is initializing the extension. Its ID lets the registry detect recursive initialization.
    Running(ThreadId),

    /// The initialized extension, reused by subsequent callers.
    Ready(Arc<dyn RuntimeExtension>),
}

/// Allows one thread at a time to initialize the extension for a given [`RuntimeRequirement`] in a session. A caller
/// claims an empty slot under its mutex and releases the mutex before invoking the provider. Other callers can wait
/// on the slot's condition variable and recheck its state when they wake. The [`RuntimeInitializationGuard`] wakes
/// waiters after publishing the extension or resetting the slot if the provider returns an error or unwinds. A caller
/// can reuse the published extension or retry initialization if the slot is empty. Each requirement has its own slot,
/// so different requirements can initialize concurrently.
struct RuntimeInitializationSlot {
    /// Protects state transitions and access to the initialized extension.
    state: Mutex<RuntimeInitializationState>,

    /// Signaled when the slot becomes [`RuntimeInitializationState::Ready`] or rolls back to
    /// [`RuntimeInitializationState::Empty`]. Woken callers recheck the state.
    state_changed: Condvar,
}

/// Rolls back a claimed [`RuntimeInitializationSlot`] if the provider returns an error or unwinds. Dropping an active
/// guard resets the slot to [`RuntimeInitializationState::Empty`], clears any poison on the slot mutex, and wakes
/// waiters so they can retry.
struct RuntimeInitializationGuard<'o> {
    /// Slot claimed by the current initializer.
    slot: &'o RuntimeInitializationSlot,

    /// Whether dropping the guard should roll back the attempt. [`Self::publish`] takes ownership of the guard, which
    /// still drops when `publish` returns. Clearing this flag after storing the extension lets the destructor skip
    /// reacquiring the slot mutex.
    active: bool,
}

impl RuntimeInitializationGuard<'_> {
    /// Stores the initialized extension and clears `active` so dropping the guard leaves the slot in
    /// [`RuntimeInitializationState::Ready`]. Wakes callers waiting for the slot.
    fn publish(mut self, runtime: &Arc<dyn RuntimeExtension>) {
        *self.slot.state.lock().expect("runtime initialization mutex poisoned") =
            RuntimeInitializationState::Ready(Arc::clone(runtime));
        self.active = false;
        self.slot.state_changed.notify_all();
    }
}

impl Drop for RuntimeInitializationGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            let mut state = self.slot.state.lock().unwrap_or_else(PoisonError::into_inner);
            *state = RuntimeInitializationState::Empty;
            self.slot.state.clear_poison();

            // Release the repaired slot before waking waiters so they can retry initialization.
            drop(state);

            self.slot.state_changed.notify_all();
        }
    }
}

/// One execution that uses extensions and whose resources outlive discarded output handles.
struct PendingExecution {
    /// Completion of every participating device and native context cleanup.
    fence: ExecutionFence,

    /// Borrowed invocation resources retained until the fence is terminal.
    resources: RetainedExecutionResources,
}

/// Returns the custom execute options that mark an execution that carries an [`ExecutionContext`].
/// Refer to [`EXECUTION_CONTEXT_OPTION`] for more information.
#[inline]
pub(crate) fn execution_context_options() -> [NamedValue; 1] {
    [NamedValue::new(EXECUTION_CONTEXT_OPTION, true)]
}

/// Validates an extension identifier at a public configuration boundary.
fn validate_identifier(identifier: &str) -> Result<(), Error> {
    if identifier.len() > MAX_RUNTIME_REQUIREMENTS_BYTES {
        return Err(Error::SizeLimitExceeded { message: "runtime identifier exceeds the metadata size limit".into() });
    }

    if identifier.is_empty() || identifier.contains('\0') {
        return Err(RuntimeError::InvalidRequirement {
            reason: "identifier must be non-empty and contain no NUL".into(),
        }
        .into());
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc::{self, RecvTimeoutError};
    use std::sync::{Arc, Barrier, Condvar, Mutex, OnceLock, PoisonError, Weak};
    use std::thread;
    use std::time::{Duration, Instant};

    use indoc::{formatdoc, indoc};
    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayType, CompilationCacheDomain, CompilationDomain, CustomCall, DataType, StagedFunction};
    use ryft_pjrt::extensions::ffi::{
        FfiBufferType, FfiExecutionStage, FfiHandler, FfiHandlerTraits, FfiInput, FfiOutput, FfiTypeInformation,
        XLA_FFI_CallFrame, XLA_FFI_Error, XLA_FFI_Handler,
    };
    use ryft_pjrt::{Error as PjrtError, ExecutionDeviceInputs, Program as PjrtProgram};
    use ryft_xla_sys::bindings::XLA_FFI_GetApi;

    use crate::sessions::tests::{domain_mesh, program_array, read_first_shard};
    use crate::tests::{cpu_client, execution_client, test_compilation_options};
    use crate::{Array, CompilationOptions, Session, Type, Value};

    use super::*;

    /// Native target of the custom call that adds the states of both [`StateProvider`]s to its input.
    const ADD_STATES_TARGET: &str = "ryft.test.runtime_extensions.add_states";

    /// Identifier of the first runtime requirement of [`ADD_STATES_TARGET`], which is also the name of the native
    /// type of its state.
    const LEFT_STATE_IDENTIFIER: &str = "ryft.test.runtime_extensions.left";

    /// Identifier of the second runtime requirement of [`ADD_STATES_TARGET`], which is also the name of the native
    /// type of its state.
    const RIGHT_STATE_IDENTIFIER: &str = "ryft.test.runtime_extensions.right";

    /// Provider that counts initialization attempts and can fail the next attempt.
    struct CountingProvider {
        /// Identifier of the contract provided by this fixture.
        identifier: &'static str,

        /// Number of calls to the initializer.
        calls: AtomicUsize,

        /// Whether the next initializer call should return an error.
        fail: AtomicBool,
    }

    impl CountingProvider {
        /// Creates a provider with no initialization attempts or scheduled failures.
        fn new(identifier: &'static str) -> Self {
            Self { identifier, calls: AtomicUsize::new(0), fail: AtomicBool::new(false) }
        }
    }

    impl RuntimeProvider for CountingProvider {
        fn identifier(&self) -> &str {
            self.identifier
        }

        fn initialize(
            &self,
            client: &'static Client<'static>,
            requirement: &RuntimeRequirement,
        ) -> Result<Arc<dyn RuntimeExtension>, Error> {
            let _ = (client, requirement);
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail.swap(false, Ordering::SeqCst) {
                return Err(Error::custom(std::io::Error::other("fixture initialization failed")));
            }
            Ok(Arc::new(RegistrationOnlyRuntime))
        }
    }

    /// Runtime that needs no invocation context or retained resources.
    struct RegistrationOnlyRuntime;

    impl RuntimeExtension for RegistrationOnlyRuntime {}

    /// Resource that increments a counter when the registry releases it.
    struct DropCounter(Arc<AtomicUsize>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// Prepares one single-device invocation without runtime requirements.
    fn prepare_without_requirements(registry: &RuntimeRegistry) -> ExecutionResources {
        let client = registry.client;
        registry.prepare(&[], &domain_mesh(client, "x", 1), &[]).unwrap()
    }

    /// Poisons `mutex` by unwinding while holding its lock.
    fn poison_mutex<T>(mutex: &Mutex<T>) {
        let panic = catch_unwind(|| {
            let _guard = mutex.lock().unwrap();
            panic!("fixture poisoned the mutex");
        });
        assert_eq!(panic.unwrap_err().downcast_ref::<&str>(), Some(&"fixture poisoned the mutex"));
        assert!(mutex.is_poisoned());
    }

    /// Lifecycle events of a [`StateProvider`], which the provider shares with the [`State`]s that it initializes.
    #[derive(Default)]
    struct StateStatistics {
        /// Number of [`State`]s that the provider initialized.
        initialized: AtomicUsize,

        /// Number of invocations that a [`State`] of the provider prepared.
        prepared: AtomicUsize,

        /// Number of native calls that read a [`State`] of the provider.
        called: AtomicUsize,
    }

    /// Provider of one of the two states that [`ADD_STATES_TARGET`] reads.
    struct StateProvider {
        /// Identifier of the runtime requirement that this provider implements.
        identifier: &'static str,

        /// Name of the native type under which the [`State`]s of this provider are bound.
        type_name: &'static str,

        /// Value of the first [`State`] of this provider. The state of initialization `n` holds `n` times this value,
        /// so that states of different sessions differ.
        weight: i32,

        /// Lifecycle events of this provider and of its states.
        statistics: Arc<StateStatistics>,
    }

    impl RuntimeProvider for StateProvider {
        fn identifier(&self) -> &str {
            self.identifier
        }

        fn initialize(
            &self,
            client: &'static Client<'static>,
            requirement: &RuntimeRequirement,
        ) -> Result<Arc<dyn RuntimeExtension>, Error> {
            assert!(client.platform_name()?.eq_ignore_ascii_case("cpu"));
            assert_eq!(requirement, &RuntimeRequirement::new(self.identifier, 1).unwrap());

            // Both native types belong to the ABI of the handler, so each provider registers both of them before the
            // handler. Registering them again for every session is accepted, because their identifiers are explicit.
            for name in [LEFT_STATE_IDENTIFIER, RIGHT_STATE_IDENTIFIER] {
                client.register_ffi_type(name, FfiTypeId::from_name(name), FfiTypeInformation::new(None))?;
            }
            client.register_ffi_handler(
                ADD_STATES_TARGET,
                "cpu",
                FfiHandler::from(add_states_handler as XLA_FFI_Handler),
                FfiHandlerTraits::NONE,
            )?;
            let generation = self.statistics.initialized.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(Arc::new(State {
                type_id: FfiTypeId::from_name(self.type_name),
                value: self.weight * generation as i32,
                statistics: Arc::clone(&self.statistics),
            }))
        }
    }

    /// State of one session that [`ADD_STATES_TARGET`] borrows for one invocation.
    struct State {
        /// Identifier of the native type under which this state is bound.
        type_id: FfiTypeId,

        /// Value that the native call adds to its input.
        value: i32,

        /// Lifecycle events of the provider of this state.
        statistics: Arc<StateStatistics>,
    }

    impl RuntimeExtension for State {
        fn prepare(&self, resources: &mut ExecutionResources) -> Result<(), Error> {
            self.statistics.prepared.fetch_add(1, Ordering::SeqCst);
            // SAFETY: The session keeps this extension, and with it this state, alive until the execution completes.
            unsafe {
                resources.add_ffi_user_data(FfiUserData::new(self.type_id, (self as *const Self).cast_mut().cast()))
            }
        }
    }

    /// Adds the values of both [`State`]s of the invocation to the scalar `i32` input of `frame`.
    fn add_states(frame: &FfiCallFrame<'_>) -> Result<(), FfiError> {
        if frame.input_count() != 1 || frame.output_count() != 1 || frame.attributes().next().is_some() {
            return Err(FfiError::invalid_argument("expected one input, one output, and no native attributes"));
        }

        let context = frame.context()?;
        let mut increment = 0;
        for name in [LEFT_STATE_IDENTIFIER, RIGHT_STATE_IDENTIFIER] {
            let data = context.user_data(FfiTypeId::from_name(name))?.data;
            if data.is_null() {
                return Err(FfiError::invalid_argument("missing runtime state"));
            }

            // SAFETY: Only `State::prepare` binds user data of these types, and its session keeps the state alive
            // until the execution completes.
            let state = unsafe { &*data.cast::<State>() };
            state.statistics.called.fetch_add(1, Ordering::SeqCst);
            increment += state.value;
        }

        let FfiInput::Buffer { buffer: input } = frame.input(0)?;
        let FfiOutput::Buffer { buffer: output } = frame.output(0)?;
        if input.element_type() != FfiBufferType::I32
            || output.element_type() != FfiBufferType::I32
            || !input.dimensions().is_empty()
            || !output.dimensions().is_empty()
        {
            return Err(FfiError::invalid_argument("expected scalar `i32` buffers"));
        }

        // SAFETY: The CPU handler receives one live and aligned `i32` in each buffer, and XLA makes the input ready
        // and gives exclusive access to the output.
        unsafe {
            let input = input.data().cast::<i32>();
            let output = output.data().cast::<i32>();
            if input.is_null() || output.is_null() {
                return Err(FfiError::invalid_argument("missing scalar buffer"));
            }
            *output = *input + increment;
        }

        Ok(())
    }

    /// Native entry point of [`ADD_STATES_TARGET`], which also answers the metadata query of its registration.
    unsafe extern "C" fn add_states_handler(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
        let Ok(frame) = (unsafe { FfiCallFrame::from_c_api(frame) }) else {
            return std::ptr::null_mut();
        };

        if frame.register_metadata(FfiTypeId::UNKNOWN) || frame.stage() != FfiExecutionStage::Execution {
            return std::ptr::null_mut();
        }

        match add_states(&frame) {
            Ok(()) => std::ptr::null_mut(),
            Err(error) => match frame.api() {
                Ok(api) => unsafe { error.to_c_api(api) },
                Err(_) => std::ptr::null_mut(),
            },
        }
    }

    /// Returns the two [`StateProvider`]s of [`ADD_STATES_TARGET`], whose states have the values 3 and 20 in the first
    /// session that initializes them. With `duplicate_binding`, both providers bind their state under the native type
    /// of the first one.
    fn state_providers(
        left: &Arc<StateStatistics>,
        right: &Arc<StateStatistics>,
        duplicate_binding: bool,
    ) -> RuntimeExtensions {
        RuntimeExtensions::empty()
            .with_provider(Arc::new(StateProvider {
                identifier: LEFT_STATE_IDENTIFIER,
                type_name: LEFT_STATE_IDENTIFIER,
                weight: 3,
                statistics: Arc::clone(left),
            }))
            .unwrap()
            .with_provider(Arc::new(StateProvider {
                identifier: RIGHT_STATE_IDENTIFIER,
                type_name: if duplicate_binding { LEFT_STATE_IDENTIFIER } else { RIGHT_STATE_IDENTIFIER },
                weight: 20,
                statistics: Arc::clone(right),
            }))
            .unwrap()
    }

    /// Returns the runtime requirements of [`ADD_STATES_TARGET`].
    fn state_requirements() -> Vec<RuntimeRequirement> {
        vec![
            RuntimeRequirement::new(LEFT_STATE_IDENTIFIER, 1).unwrap(),
            RuntimeRequirement::new(RIGHT_STATE_IDENTIFIER, 1).unwrap(),
        ]
    }

    /// Stages a function over `mesh` that applies a custom call of [`ADD_STATES_TARGET`] with `requirements` to its
    /// scalar `i32` input.
    fn stage_add_states(
        mesh: DeviceMesh,
        requirements: Vec<RuntimeRequirement>,
    ) -> StagedFunction<Session, Type, Type> {
        let r#type = ArrayType::scalar(DataType::I32);
        let operation = CustomCallOperation::new(ADD_STATES_TARGET, vec![r#type.clone()])
            .with_runtime_requirements(requirements)
            .unwrap();
        StagedFunction::stage(
            move |_, _, input| Ok(CustomCall::custom_call(&operation, [&input])?.remove(0)),
            Vec::new(),
            Type::Array(r#type),
            CompilationOptions::new(mesh),
        )
        .unwrap()
    }

    /// Returns the scalar `i32` array of `session` that holds `value`.
    fn i32_scalar(session: &Session, value: i32) -> Value {
        Value::Array(
            Array::from_host_buffer(session, ArrayType::scalar(DataType::I32), None, None, value.to_ne_bytes())
                .unwrap(),
        )
    }

    #[test]
    fn test_runtime_requirement_new() {
        let requirement = RuntimeRequirement::new("test.provider", 2).unwrap();
        assert_eq!(requirement.identifier(), "test.provider");
        assert_eq!(requirement.abi_version(), 2);

        // Runtime contract identifiers must be non-empty, fit within the metadata limit, and contain no NUL.
        assert!(matches!(
            RuntimeRequirement::new("", 1),
            Err(Error::Runtime(RuntimeError::InvalidRequirement { reason }))
                if reason == "identifier must be non-empty and contain no NUL",
        ));
        assert!(matches!(
            RuntimeRequirement::new("invalid\0identifier", 1),
            Err(Error::Runtime(RuntimeError::InvalidRequirement { reason }))
                if reason == "identifier must be non-empty and contain no NUL",
        ));
        assert!(matches!(
            RuntimeRequirement::new("x".repeat(MAX_RUNTIME_REQUIREMENTS_BYTES + 1), 1),
            Err(Error::SizeLimitExceeded { message })
                if message == "runtime identifier exceeds the metadata size limit",
        ));
    }

    #[test]
    fn test_runtime_requirement_builtin() {
        assert_eq!(RuntimeRequirement::builtin("test.builtin"), RuntimeRequirement::new("test.builtin", 1).unwrap());
    }

    #[test]
    fn test_runtime_requirement_validate_builtin() {
        RuntimeRequirement::builtin("test.builtin").validate_builtin("test.builtin").unwrap();
        assert!(matches!(
            RuntimeRequirement::builtin("test.other").validate_builtin("test.builtin"),
            Err(Error::Runtime(RuntimeError::InvalidRequirement { reason }))
                if reason == "expected runtime extension `test.builtin`",
        ));
        assert!(matches!(
            RuntimeRequirement::new("test.builtin", 2).unwrap().validate_builtin("test.builtin"),
            Err(Error::Runtime(RuntimeError::UnsupportedVersion { identifier, version }))
                if identifier == "test.builtin" && version == 2,
        ));
    }

    #[test]
    fn test_runtime_requirement_deserialize() {
        let encoded = serde_json::json!({"identifier": "test.provider", "abi_version": 2});
        let requirement = RuntimeRequirement::new("test.provider", 2).unwrap();
        assert_eq!(serde_json::from_value::<RuntimeRequirement>(encoded.clone()).unwrap(), requirement);
        assert_eq!(serde_json::to_value(&requirement).unwrap(), encoded);

        // Deserialization applies the same identifier rules as the constructor.
        assert_eq!(
            serde_json::from_value::<RuntimeRequirement>(serde_json::json!({"identifier": "", "abi_version": 1}),)
                .unwrap_err()
                .to_string(),
            "invalid runtime requirement: identifier must be non-empty and contain no NUL",
        );

        // Serialized contracts carry only an identifier and an ABI version.
        assert_eq!(
            serde_json::from_value::<RuntimeRequirement>(serde_json::json!({
                "identifier": "test.provider",
                "abi_version": 2,
                "configuration": [],
            }))
            .unwrap_err()
            .to_string(),
            "unknown field `configuration`, expected `identifier` or `abi_version`",
        );
    }

    #[test]
    fn test_normalize_runtime_requirements() {
        let first = RuntimeRequirement::builtin("test.a");
        let second = RuntimeRequirement::builtin("test.b");
        assert_eq!(
            normalize_runtime_requirements([second.clone(), first.clone(), second.clone()]).unwrap(),
            vec![first.clone(), second],
        );

        // Each provider can supply only one ABI version to a compiled program.
        assert!(matches!(
            normalize_runtime_requirements([first, RuntimeRequirement::new("test.a", 2).unwrap()]),
            Err(Error::Runtime(RuntimeError::ConflictingRequirements { identifier })) if identifier == "test.a",
        ));
    }

    #[test]
    fn test_encode_bounded_metadata() {
        let text = "\"".repeat(32);
        let expected = serde_json::to_string(&text).unwrap();
        assert_eq!(encode_bounded_metadata(&text, expected.len() - 1).unwrap(), None);
        assert_eq!(encode_bounded_metadata(&text, expected.len()).unwrap(), Some(expected));
        let result = encode_bounded_metadata(&BTreeMap::from([(vec![1], 2)]), 128);
        assert!(matches!(result, Err(error) if error.to_string() == "key must be a string"));
    }

    #[test]
    fn test_custom_call_operation_with_runtime_requirements() {
        let call = CustomCallOperation::new("test.call", vec![]).with_attribute("enabled", true);
        let first = RuntimeRequirement::builtin("test.a");
        let second = RuntimeRequirement::new("test.b", 2).unwrap();
        let annotated = call.clone().with_runtime_requirements([second.clone(), first.clone(), second]).unwrap();
        assert_eq!(
            annotated.attributes(),
            &[
                ("enabled".into(), CustomCallAttribute::from(true)),
                (
                    RUNTIME_REQUIREMENTS_ATTRIBUTE.into(),
                    CustomCallAttribute::from(concat!(
                        r#"[1,[{"identifier":"test.a","abi_version":1},"#,
                        r#"{"identifier":"test.b","abi_version":2}]]"#,
                    )),
                ),
            ],
        );

        // Empty requirements leave the original operation intact.
        assert_eq!(call.clone().with_runtime_requirements([]).unwrap(), call);

        // Each operation accepts one runtime-requirement annotation.
        assert!(matches!(
            annotated.with_runtime_requirements([first]),
            Err(Error::Runtime(RuntimeError::InvalidRequirement { reason }))
                if reason == "duplicate runtime-requirement annotation",
        ));

        // The size limit applies to the combined encoding of all requirements.
        let first = RuntimeRequirement::new("a".repeat(MAX_RUNTIME_REQUIREMENTS_BYTES / 2), 1).unwrap();
        let second = RuntimeRequirement::new("b".repeat(MAX_RUNTIME_REQUIREMENTS_BYTES / 2), 1).unwrap();
        assert!(matches!(
            call.with_runtime_requirements([first, second]),
            Err(Error::SizeLimitExceeded { message })
                if message == "runtime requirements exceed the metadata size limit",
        ));
    }

    #[test]
    fn test_custom_call_operation_runtime_requirements() {
        let call = CustomCallOperation::new("test.call", vec![]).with_attribute("enabled", true);
        assert_eq!(call.runtime_requirements().unwrap(), Vec::new());

        // Readers normalize persisted annotations, including ones written in a different order.
        let annotated = call.clone().with_attribute(
            RUNTIME_REQUIREMENTS_ATTRIBUTE,
            indoc! {r#"
                [1, [
                    {"identifier": "test.b", "abi_version": 2},
                    {"identifier": "test.a", "abi_version": 1},
                    {"identifier": "test.b", "abi_version": 2}
                ]]
            "#},
        );
        assert_eq!(
            annotated.runtime_requirements().unwrap(),
            vec![RuntimeRequirement::builtin("test.a"), RuntimeRequirement::new("test.b", 2).unwrap()],
        );

        // The annotation must be a JSON string with a supported encoding version.
        assert!(matches!(
            call.clone().with_attribute(RUNTIME_REQUIREMENTS_ATTRIBUTE, true).runtime_requirements(),
            Err(Error::Runtime(RuntimeError::InvalidRequirement { reason }))
                if reason == "runtime requirements must be encoded as a string",
        ));
        assert!(matches!(
            call.clone().with_attribute(RUNTIME_REQUIREMENTS_ATTRIBUTE, "[2,[]]").runtime_requirements(),
            Err(Error::Runtime(RuntimeError::InvalidRequirement { reason }))
                if reason == "unsupported runtime-requirement encoding version 2",
        ));
        // The parser supplies the reason for malformed JSON.
        assert!(matches!(
            call.clone().with_attribute(RUNTIME_REQUIREMENTS_ATTRIBUTE, "not json").runtime_requirements(),
            Err(Error::Runtime(RuntimeError::InvalidRequirement { .. })),
        ));
        let duplicate = annotated.with_attribute(RUNTIME_REQUIREMENTS_ATTRIBUTE, "[1,[]]");
        assert!(matches!(
            duplicate.runtime_requirements(),
            Err(Error::Runtime(RuntimeError::InvalidRequirement { reason }))
                if reason == "duplicate runtime-requirement annotation",
        ));

        // The size limit takes precedence over JSON parsing.
        assert!(matches!(
            call.with_attribute(RUNTIME_REQUIREMENTS_ATTRIBUTE, " ".repeat(MAX_RUNTIME_REQUIREMENTS_BYTES + 1))
                .runtime_requirements(),
            Err(Error::SizeLimitExceeded { message })
                if message == "runtime requirements exceed the metadata size limit",
        ));
    }

    #[test]
    fn test_ffi_call_frame_session_runtime_data() {
        // SAFETY: Zero selects the instantiation stage and initializes the remaining integers and pointers.
        let mut frame: XLA_FFI_CallFrame = unsafe { std::mem::zeroed() };
        frame.struct_size = size_of::<XLA_FFI_CallFrame>();

        // SAFETY: The linked CPU runtime owns this static API table.
        frame.api = unsafe { XLA_FFI_GetApi().cast() };

        // SAFETY: The frame and API remain live for the lookup.
        let frame = unsafe { FfiCallFrame::from_c_api(&mut frame) }.unwrap();
        assert!(matches!(
            frame.session_runtime_data(FfiTypeId::UNKNOWN, "test"),
            Err(FfiError::InvalidArgument { message, .. }) if message == "missing session test runtime",
        ));

        // Exercise the lookup through a CPU custom call with user data attached by the submitting caller.
        const TARGET: &str = "ryft.tests.session_runtime_data";
        const RUNTIME_TYPE_ID: FfiTypeId = FfiTypeId::new(0x5259_4654_0000_0099);
        static OBSERVED: AtomicUsize = AtomicUsize::new(0);
        static REGISTRATION: OnceLock<()> = OnceLock::new();

        /// Reads the runtime value while the submitting test still owns the execution context.
        unsafe extern "C" fn runtime_data_handler(call_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: XLA owns `call_frame` for the duration of this handler invocation.
            unsafe {
                FfiHandler::dispatch(call_frame, FfiTypeId::UNKNOWN, |frame| {
                    if frame.stage() != FfiExecutionStage::Execution {
                        return Ok(());
                    }
                    let (_, pointer) = frame.session_runtime_data(RUNTIME_TYPE_ID, "test")?;
                    // SAFETY: The test registers a pointer to a live `usize` value on the stack.
                    let value = *(pointer as *const usize);
                    OBSERVED.store(value, Ordering::SeqCst);
                    Ok(())
                })
            }
        }

        let client = cpu_client(1);
        REGISTRATION.get_or_init(|| {
            client
                .register_ffi_handler(
                    TARGET,
                    client.platform_name().unwrap(),
                    FfiHandler::from(runtime_data_handler as XLA_FFI_Handler),
                    FfiHandlerTraits::NONE,
                )
                .unwrap();
        });
        let mlir = formatdoc! {"
            module {{
              func.func @main() {{
                stablehlo.custom_call @{TARGET}() {{api_version = 4 : i32, has_side_effect = true}} : () -> ()
                return
              }}
            }}
        "};
        let executable = client
            .compile(&PjrtProgram::Mlir { bytecode: mlir.into_bytes() }, &test_compilation_options(client, None))
            .unwrap();

        // Valid non-null user data succeeds and exposes the registered pointer.
        let mut payload = 12345usize;
        let context = client.execution_context().unwrap();

        // SAFETY: `payload` stays alive until `execution` completes below.
        unsafe {
            context
                .add_ffi_user_data(FfiUserData::new(RUNTIME_TYPE_ID, (&mut payload as *mut usize).cast()))
                .unwrap();
        }
        let custom_options = execution_context_options();
        let execution = executable
            .execute(
                vec![ExecutionDeviceInputs::default()],
                vec![],
                0,
                Some(context),
                None,
                None,
                None,
                &custom_options,
            )
            .unwrap();
        execution.block_until_ready().unwrap();
        assert_eq!(OBSERVED.load(Ordering::SeqCst), 12345);

        // A registered null user data pointer is rejected with the missing-runtime diagnostic.
        let null_context = client.execution_context().unwrap();

        // SAFETY: Registering a null pointer exercises the null check in `session_runtime_data`.
        unsafe {
            null_context.add_ffi_user_data(FfiUserData::new(RUNTIME_TYPE_ID, std::ptr::null_mut())).unwrap();
        }
        let error = executable
            .execute(
                vec![ExecutionDeviceInputs::default()],
                vec![],
                0,
                Some(null_context),
                None,
                None,
                None,
                &custom_options,
            )
            .and_then(|execution| execution.block_until_ready())
            .map(|_| ())
            .unwrap_err();
        assert!(matches!(
            error,
            PjrtError::InvalidArgument { message, .. } if message.contains("missing session test runtime"),
        ));
    }

    #[test]
    fn test_ordered_io_runtime_provider() -> Result<(), Error> {
        let client = cpu_client(1);
        let provider = ordered_io_runtime_provider(std::iter::empty::<String>());
        assert_eq!(provider.identifier(), ORDERED_IO_RUNTIME_IDENTIFIER);
        provider.initialize(client, &RuntimeRequirement::builtin(ORDERED_IO_RUNTIME_IDENTIFIER))?;

        let requirement = RuntimeRequirement::new(ORDERED_IO_RUNTIME_IDENTIFIER, 2)?;
        assert!(matches!(
            provider.initialize(client, &requirement),
            Err(Error::Runtime(RuntimeError::UnsupportedVersion { identifier, version: 2 }))
                if identifier == ORDERED_IO_RUNTIME_IDENTIFIER,
        ));

        // A provider with additional platforms takes the place of the built-in one in a configuration.
        let extensions = RuntimeExtensions::new().with_replaced_provider(ordered_io_runtime_provider(["metal"]))?;
        assert!(extensions.identifiers().any(|identifier| identifier == ORDERED_IO_RUNTIME_IDENTIFIER));
        Ok(())
    }

    #[test]
    fn test_ordered_io_runtime_provider_admits() {
        // The verified platforms are admitted under any spelling of their names, and every other platform is admitted
        // only when the caller names it.
        let provider = OrderedIoRuntimeProvider { platforms: Vec::new() };
        assert!(provider.admits("cpu"));
        assert!(provider.admits("CUDA"));
        assert!(provider.admits("rocm"));
        assert!(!provider.admits("metal"));
        assert!(!provider.admits("mps"));
        assert!(!provider.admits(""));

        let provider = OrderedIoRuntimeProvider { platforms: vec!["Metal".to_string()] };
        assert!(provider.admits("cpu"));
        assert!(provider.admits("metal"));
        assert!(!provider.admits("mps"));
    }

    #[test]
    fn test_execution_resources_client() {
        let client = execution_client();
        let registry = RuntimeRegistry::new(client, RuntimeExtensions::empty());
        let resources = prepare_without_requirements(&registry);
        assert!(std::ptr::eq(resources.client(), client));
    }

    #[test]
    fn test_execution_resources_retain() {
        let registry = RuntimeRegistry::new(execution_client(), RuntimeExtensions::empty());
        let mut resources = prepare_without_requirements(&registry);
        let drops = Arc::new(AtomicUsize::new(0));
        resources.retain(DropCounter(Arc::clone(&drops)));
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(resources);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_execution_resources_add_ffi_user_data() {
        let client = execution_client();
        let registry = RuntimeRegistry::new(client, RuntimeExtensions::empty());
        let mut resources = prepare_without_requirements(&registry);
        let name = "ryft.test.execution_resources";
        let type_id = FfiTypeId::from_name(name);
        assert_eq!(client.register_ffi_type(name, type_id, FfiTypeInformation::new(None)).unwrap(), type_id);
        assert!(resources.context.is_none());

        let value = Arc::new(42i32);
        let pointer = Arc::as_ptr(&value).cast_mut().cast();
        resources.retain(value);
        // SAFETY: The retained Arc keeps the registered value alive at a stable address.
        unsafe { resources.add_ffi_user_data(FfiUserData::new(type_id, pointer)) }.unwrap();
        assert!(resources.context.is_some());
        // SAFETY: The same Arc still owns the value for this duplicate binding attempt.
        assert!(matches!(
            unsafe { resources.add_ffi_user_data(FfiUserData::new(type_id, pointer)) },
            Err(Error::Runtime(RuntimeError::DuplicateUserData { type_id: actual })) if actual == i64::from(type_id),
        ));
    }

    #[test]
    fn test_execution_resources_take_for_submission() {
        let client = execution_client();
        let registry = RuntimeRegistry::new(client, RuntimeExtensions::empty());
        let mut resources = prepare_without_requirements(&registry);
        let (context, options, retained) = resources.take_for_submission();
        assert!(context.is_none());
        assert_eq!(options, Vec::new());
        assert!(retained.is_none());

        // An execution context can borrow from an extension even without an additional resource, and the options
        // that mark it come with it.
        let mut resources = prepare_without_requirements(&registry);
        resources.context = Some(client.execution_context().unwrap());
        let (context, options, retained) = resources.take_for_submission();
        assert!(context.is_some());
        assert_eq!(options, vec![NamedValue::new(EXECUTION_CONTEXT_OPTION, true)]);
        assert!(retained.unwrap().is_empty());

        let mut resources = prepare_without_requirements(&registry);
        let drops = Arc::new(AtomicUsize::new(0));
        resources.retain(DropCounter(Arc::clone(&drops)));
        let (context, options, retained) = resources.take_for_submission();
        assert!(context.is_none());
        assert_eq!(options, Vec::new());
        let retained = retained.unwrap();
        assert_eq!(retained.len(), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(resources);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_runtime_extensions_new() {
        let expected = ["ryft.assert", "ryft.ordered-io", "ryft.print"];
        assert_eq!(RuntimeExtensions::new().identifiers().collect::<Vec<_>>(), expected);
        assert_eq!(RuntimeExtensions::default().identifiers().collect::<Vec<_>>(), expected);
    }

    #[test]
    fn test_runtime_extensions_empty() {
        assert_eq!(RuntimeExtensions::empty().identifiers().count(), 0);
    }

    #[test]
    fn test_runtime_extensions_with_provider() {
        let provider: Arc<dyn RuntimeProvider> = Arc::new(CountingProvider::new("test.provider"));
        let configuration = RuntimeExtensions::empty().with_provider(Arc::clone(&provider)).unwrap();
        assert!(Arc::ptr_eq(&configuration.providers["test.provider"], &provider));
        assert!(matches!(
            configuration.with_provider(provider),
            Err(Error::Runtime(RuntimeError::DuplicateProvider { identifier })) if identifier == "test.provider",
        ));
        assert!(matches!(
            RuntimeExtensions::empty().with_provider(Arc::new(CountingProvider::new(""))),
            Err(Error::Runtime(RuntimeError::InvalidRequirement { reason }))
                if reason == "identifier must be non-empty and contain no NUL",
        ));
    }

    #[test]
    fn test_runtime_extensions_with_replaced_provider() {
        let original: Arc<dyn RuntimeProvider> = Arc::new(CountingProvider::new("test.provider"));
        let replacement: Arc<dyn RuntimeProvider> = Arc::new(CountingProvider::new("test.provider"));
        let configuration = RuntimeExtensions::empty().with_provider(Arc::clone(&original)).unwrap();
        let replaced = configuration.clone().with_replaced_provider(Arc::clone(&replacement)).unwrap();
        assert!(Arc::ptr_eq(&replaced.providers["test.provider"], &replacement));
        assert!(Arc::ptr_eq(&configuration.providers["test.provider"], &original));
        assert!(matches!(
            RuntimeExtensions::empty().with_replaced_provider(replacement),
            Err(Error::Runtime(RuntimeError::MissingProvider { identifier })) if identifier == "test.provider",
        ));
        assert!(matches!(
            RuntimeExtensions::empty().with_replaced_provider(Arc::new(CountingProvider::new(""))),
            Err(Error::Runtime(RuntimeError::InvalidRequirement { reason }))
                if reason == "identifier must be non-empty and contain no NUL",
        ));
    }

    #[test]
    fn test_runtime_extensions_identifiers() {
        let configuration = RuntimeExtensions::empty()
            .with_provider(Arc::new(CountingProvider::new("test.b")))
            .unwrap()
            .with_provider(Arc::new(CountingProvider::new("test.a")))
            .unwrap();
        assert_eq!(configuration.identifiers().collect::<Vec<_>>(), vec!["test.a", "test.b"]);
    }

    #[test]
    fn test_runtime_extensions_debug() {
        let configuration =
            RuntimeExtensions::empty().with_provider(Arc::new(CountingProvider::new("test.provider"))).unwrap();
        assert_eq!(format!("{:?}", RuntimeExtensions::empty()), "RuntimeExtensions { identifiers: [] }");
        assert_eq!(format!("{configuration:?}"), r#"RuntimeExtensions { identifiers: ["test.provider"] }"#);
    }

    #[test]
    fn test_runtime_registry_ensure() {
        let client = execution_client();
        let provider = Arc::new(CountingProvider::new("test.provider"));
        let configuration = RuntimeExtensions::empty().with_provider(provider.clone()).unwrap();
        let first = RuntimeRegistry::new(client, configuration.clone());
        let second = RuntimeRegistry::new(client, configuration);
        let requirements = [RuntimeRequirement::builtin("test.provider")];
        assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
        first.ensure(&requirements).unwrap();
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        first.ensure(&requirements).unwrap();
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);

        // Each registry keeps its own instance, and each instance implements one ABI version.
        second.ensure(&requirements).unwrap();
        assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
        first.ensure(&[RuntimeRequirement::new("test.provider", 2).unwrap()]).unwrap();
        first.ensure(&requirements).unwrap();
        assert_eq!(provider.calls.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn test_runtime_registry_ensure_with_kernels() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let provider = Arc::new(CountingProvider::new("test.kernel"));
        let other = Arc::new(CountingProvider::new("test.other"));

        // SAFETY: These registration-only providers count initializations and launch no native code.
        let runtimes =
            unsafe { [KernelRuntime::new::<(), ()>(provider.clone()), KernelRuntime::new::<(), ()>(other.clone())] };
        let requirements = [RuntimeRequirement::builtin("test.kernel"), RuntimeRequirement::builtin("test.other")];
        let registry = RuntimeRegistry::new(client, RuntimeExtensions::empty());
        registry.ensure_with_kernels(&requirements, &runtimes).unwrap();
        registry.prepare(&requirements, &mesh, &runtimes).unwrap();
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        assert_eq!(other.calls.load(Ordering::SeqCst), 1);

        // Warming the cache authorizes neither a later raw call nor a different requirement in the same program.
        assert!(matches!(registry.ensure(&requirements), Err(Error::Runtime(RuntimeError::MissingProvider { .. }))));
        assert!(matches!(
            registry.prepare(&requirements, &mesh, &[]),
            Err(Error::Runtime(RuntimeError::MissingProvider { .. }))
        ));
        assert!(matches!(
            registry.ensure_with_kernels(&requirements, &runtimes[..1]),
            Err(Error::Runtime(RuntimeError::MissingProvider { identifier })) if identifier == "test.other"
        ));

        let explicit = Arc::new(CountingProvider::new("test.kernel"));
        let configuration = RuntimeExtensions::empty().with_provider(explicit.clone()).unwrap();
        let registry = RuntimeRegistry::new(client, configuration);
        registry.ensure_with_kernels(&requirements, &runtimes).unwrap();
        assert_eq!(explicit.calls.load(Ordering::SeqCst), 1);
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_runtime_registry_ensure_retries_failed_initialization() {
        let client = execution_client();
        let provider = Arc::new(CountingProvider::new("test.provider"));
        provider.fail.store(true, Ordering::SeqCst);
        let configuration = RuntimeExtensions::empty().with_provider(provider.clone()).unwrap();
        let registry = RuntimeRegistry::new(client, configuration);
        let requirements = [RuntimeRequirement::builtin("test.provider")];
        assert!(matches!(
            registry.ensure(&requirements),
            Err(error) if error.downcast_custom::<std::io::Error>()
                .is_some_and(|error| error.to_string() == "fixture initialization failed"),
        ));
        registry.ensure(&requirements).unwrap();
        registry.ensure(&requirements).unwrap();
        assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn test_runtime_registry_ensure_preserves_custom_initializer_errors() {
        /// Error of [`FailingProvider`].
        #[derive(Debug, PartialEq, thiserror::Error)]
        #[error("downstream provider is unavailable")]
        struct ProviderFailure;

        /// Provider whose initializer fails with a [`ProviderFailure`].
        struct FailingProvider;

        impl RuntimeProvider for FailingProvider {
            fn identifier(&self) -> &str {
                "ryft.test.runtime_extensions.failure"
            }

            fn initialize(
                &self,
                client: &'static Client<'static>,
                requirement: &RuntimeRequirement,
            ) -> Result<Arc<dyn RuntimeExtension>, Error> {
                let _ = (client, requirement);
                Err(Error::custom(ProviderFailure))
            }
        }

        // Compilation initializes the provider, and it reports the error of the initializer as it is.
        let client = cpu_client(1);
        let configuration = RuntimeExtensions::empty().with_provider(Arc::new(FailingProvider)).unwrap();
        let session = Session::builder().client(client).runtime_extensions(configuration).build().unwrap();
        let requirement = RuntimeRequirement::new("ryft.test.runtime_extensions.failure", 1).unwrap();
        let lowered = stage_add_states(domain_mesh(client, "x", 1), vec![requirement]).lower(&session).unwrap();
        let error = lowered.compile(&session).err().unwrap();
        assert_eq!(error.downcast_custom::<ProviderFailure>(), Some(&ProviderFailure));
        assert_eq!(error.to_string(), "downstream provider is unavailable");
    }

    #[test]
    fn test_runtime_registry_ensure_initializes_once_under_concurrent_calls() {
        /// Provider whose first initializer waits for the test to allow publication.
        struct BlockingProvider {
            /// Number of calls to the initializer.
            calls: AtomicUsize,

            /// Notifies the test that the first initializer has started.
            started: mpsc::Sender<()>,

            /// Blocks the first initializer until the competing calls are in progress.
            publish: Mutex<mpsc::Receiver<()>>,
        }

        impl RuntimeProvider for BlockingProvider {
            fn identifier(&self) -> &str {
                "test.concurrent"
            }

            fn initialize(
                &self,
                client: &'static Client<'static>,
                requirement: &RuntimeRequirement,
            ) -> Result<Arc<dyn RuntimeExtension>, Error> {
                let _ = (client, requirement);
                if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    self.started.send(()).unwrap();
                    self.publish.lock().unwrap().recv_timeout(Duration::from_secs(5)).unwrap();
                }
                Ok(Arc::new(RegistrationOnlyRuntime))
            }
        }

        let client = execution_client();
        let (started, initializing) = mpsc::channel();
        let (publish, publication) = mpsc::channel();
        let provider =
            Arc::new(BlockingProvider { calls: AtomicUsize::new(0), started, publish: Mutex::new(publication) });
        let configuration = RuntimeExtensions::empty().with_provider(provider.clone()).unwrap();
        let registry = Arc::new(RuntimeRegistry::new(client, configuration));
        let start = Arc::new(Barrier::new(2));
        let (finished, completed) = mpsc::channel();
        let spawn = || {
            let (registry, start, finished) = (registry.clone(), start.clone(), finished.clone());
            thread::spawn(move || {
                start.wait();
                finished.send(registry.ensure(&[RuntimeRequirement::builtin("test.concurrent")])).unwrap();
            })
        };
        let first = spawn();
        let second = spawn();
        let started = initializing.recv_timeout(Duration::from_secs(5));
        // The barrier lets both callers start. Sample their results while the provider is still blocked.
        let before_publication = completed.recv_timeout(Duration::from_millis(100));
        publish.send(()).unwrap();
        started.unwrap();
        assert!(matches!(before_publication, Err(RecvTimeoutError::Timeout)));
        completed.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        completed.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        first.join().unwrap();
        second.join().unwrap();
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_runtime_registry_ensure_retries_after_recursion_and_unwind() {
        /// Provider that first reenters the registry and then panics before succeeding.
        struct ReentrantProvider {
            /// Registry to reenter during the first initialization attempt.
            registry: OnceLock<Weak<RuntimeRegistry>>,

            /// Number of attempts, selecting the fixture's successive failure modes.
            calls: AtomicUsize,
        }

        impl RuntimeProvider for ReentrantProvider {
            fn identifier(&self) -> &str {
                "test.recursive"
            }

            fn initialize(
                &self,
                client: &'static Client<'static>,
                requirement: &RuntimeRequirement,
            ) -> Result<Arc<dyn RuntimeExtension>, Error> {
                let _ = client;
                match self.calls.fetch_add(1, Ordering::SeqCst) {
                    0 => self.registry.get().unwrap().upgrade().unwrap().ensure(std::slice::from_ref(requirement))?,
                    1 => panic!("fixture initializer unwound"),
                    _ => {}
                }
                Ok(Arc::new(RegistrationOnlyRuntime))
            }
        }

        let client = execution_client();
        let provider = Arc::new(ReentrantProvider { registry: OnceLock::new(), calls: AtomicUsize::new(0) });
        let configuration = RuntimeExtensions::empty().with_provider(provider.clone()).unwrap();
        let registry = Arc::new(RuntimeRegistry::new(client, configuration));
        provider.registry.set(Arc::downgrade(&registry)).unwrap();
        let requirements = [RuntimeRequirement::builtin("test.recursive")];
        let ensure = || registry.ensure(&requirements);
        // Both a returned error and a panic must release the initialization slot for another attempt.
        assert!(matches!(
            ensure(),
            Err(Error::Runtime(RuntimeError::RecursiveInitialization { identifier })) if identifier == "test.recursive",
        ));
        let panic = catch_unwind(AssertUnwindSafe(ensure)).unwrap_err();
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"fixture initializer unwound"));
        ensure().unwrap();
        ensure().unwrap();
        assert_eq!(provider.calls.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn test_runtime_registry_ensure_rejects_concurrent_initialization_cycles() {
        /// Two providers that attempt to initialize each other on separate threads.
        struct DependentProvider {
            /// This provider's public contract identifier.
            identifier: &'static str,

            /// The other provider requested during its first initialization.
            dependency: &'static str,

            /// Registry to reenter during the first initialization attempt.
            registry: OnceLock<Weak<RuntimeRegistry>>,

            /// Rendezvous ensuring both outer initializers have started before either reenters.
            started: Arc<Barrier>,

            /// Dependencies are requested once so a rejected attempt can be retried independently.
            reenter: AtomicBool,
        }

        impl RuntimeProvider for DependentProvider {
            fn identifier(&self) -> &str {
                self.identifier
            }

            fn initialize(
                &self,
                client: &'static Client<'static>,
                requirement: &RuntimeRequirement,
            ) -> Result<Arc<dyn RuntimeExtension>, Error> {
                let _ = (client, requirement);
                if self.reenter.swap(false, Ordering::SeqCst) {
                    self.started.wait();
                    let registry = self.registry.get().unwrap().upgrade().unwrap();
                    registry.ensure(&[RuntimeRequirement::builtin(self.dependency)])?;
                }
                Ok(Arc::new(RegistrationOnlyRuntime))
            }
        }

        let client = execution_client();
        let started = Arc::new(Barrier::new(2));
        let left = Arc::new(DependentProvider {
            identifier: "test.left",
            dependency: "test.right",
            registry: OnceLock::new(),
            started: Arc::clone(&started),
            reenter: AtomicBool::new(true),
        });
        let right = Arc::new(DependentProvider {
            identifier: "test.right",
            dependency: "test.left",
            registry: OnceLock::new(),
            started,
            reenter: AtomicBool::new(true),
        });
        let configuration = RuntimeExtensions::empty()
            .with_provider(left.clone())
            .unwrap()
            .with_provider(right.clone())
            .unwrap();
        let registry = Arc::new(RuntimeRegistry::new(client, configuration));
        left.registry.set(Arc::downgrade(&registry)).unwrap();
        right.registry.set(Arc::downgrade(&registry)).unwrap();
        let (finished, completed) = mpsc::channel();
        let spawn = |identifier, dependency| {
            let (registry, finished) = (registry.clone(), finished.clone());
            thread::spawn(move || {
                let result = registry.ensure(&[RuntimeRequirement::builtin(identifier)]);
                finished.send((dependency, result)).unwrap();
            })
        };
        let left = spawn("test.left", "test.right");
        let right = spawn("test.right", "test.left");
        // One or both initializers can observe the cycle, depending on when the rejected attempt rolls back.
        let mut rejected = 0;
        for _ in 0..2 {
            let (dependency, result) = completed.recv_timeout(Duration::from_secs(5)).unwrap();
            if let Err(error) = result {
                assert!(matches!(
                    error,
                    Error::Runtime(RuntimeError::RecursiveInitialization { identifier }) if identifier == dependency,
                ));
                rejected += 1;
            }
        }
        left.join().unwrap();
        right.join().unwrap();
        assert!(rejected > 0);
        registry
            .ensure(&[RuntimeRequirement::builtin("test.left"), RuntimeRequirement::builtin("test.right")])
            .unwrap();
    }

    #[test]
    fn test_runtime_registry_ensure_rejects_missing_provider() {
        let client = execution_client();
        let registry = RuntimeRegistry::new(client, RuntimeExtensions::empty());
        assert!(matches!(
            registry.ensure(&[RuntimeRequirement::builtin("test.missing")]),
            Err(Error::Runtime(RuntimeError::MissingProvider { identifier })) if identifier == "test.missing",
        ));
    }

    #[test]
    fn test_runtime_registry_ensure_rejects_missing_provider_before_compilation_and_submission() {
        let client = cpu_client(1);
        let left = Arc::new(StateStatistics::default());
        let right = Arc::new(StateStatistics::default());
        let configuration = state_providers(&left, &right, false);
        let session = Session::builder().client(client).runtime_extensions(configuration).build().unwrap();
        let lowered = stage_add_states(domain_mesh(client, "x", 1), state_requirements()).lower(&session).unwrap();
        let missing = Session::builder().client(client).runtime_extensions(RuntimeExtensions::empty()).build().unwrap();

        // A session without the providers rejects the compilation before any provider is initialized.
        assert!(matches!(
            lowered.compile(&missing),
            Err(Error::Runtime(RuntimeError::MissingProvider { identifier })) if identifier == LEFT_STATE_IDENTIFIER,
        ));
        assert_eq!(left.initialized.load(Ordering::SeqCst), 0);
        assert_eq!(right.initialized.load(Ordering::SeqCst), 0);

        // It also rejects a program that another session compiled, before the native target is called.
        let compiled = lowered.compile(&session).unwrap();
        assert!(matches!(
            missing.execute(compiled.program(), vec![i32_scalar(&missing, 7)]),
            Err(Error::Runtime(RuntimeError::MissingProvider { identifier })) if identifier == LEFT_STATE_IDENTIFIER,
        ));
        assert_eq!(left.called.load(Ordering::SeqCst), 0);
        assert_eq!(right.called.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn test_runtime_registry_prepare() {
        let client = execution_client();
        let mesh = domain_mesh(client, "x", 1);
        let provider = Arc::new(CountingProvider::new("test.provider"));
        let configuration = RuntimeExtensions::empty().with_provider(provider.clone()).unwrap();
        let registry = RuntimeRegistry::new(client, configuration);
        let requirements = [RuntimeRequirement::builtin("test.provider")];
        let mut resources = registry.prepare(&requirements, &mesh, &[]).unwrap();
        let (context, _, retained) = resources.take_for_submission();

        // A registration-only extension still initializes, but its invocation needs no context or retained resources.
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        assert!(context.is_none());
        assert!(retained.is_none());
    }

    #[test]
    fn test_runtime_registry_keeps_registered_extension_through_fence() {
        let client = cpu_client(1);
        let providers = state_providers(&Arc::default(), &Arc::default(), false);
        let registry = RuntimeRegistry::new(client, providers);
        let requirement = RuntimeRequirement::builtin(LEFT_STATE_IDENTIFIER);
        let runtime = Arc::downgrade(&registry.instance(&requirement, &[]).unwrap());
        let mut resources = registry.prepare(&[requirement], &domain_mesh(client, "x", 1), &[]).unwrap();
        let (context, _, retained) = resources.take_for_submission();
        assert!(context.is_some());
        let (event, promise) = client.event(()).unwrap();
        registry.retain(&ExecutionFence::new(vec![event]), retained);
        let (started, waiting) = mpsc::channel();
        let (released, completed) = mpsc::channel();
        let teardown = thread::spawn(move || {
            started.send(()).unwrap();
            drop(registry);
            released.send(()).unwrap();
        });
        waiting.recv_timeout(Duration::from_secs(5)).unwrap();
        let before_completion = completed.recv_timeout(Duration::from_millis(100));
        let live_before_completion = runtime.upgrade().is_some();
        drop(context);
        promise.set(None).unwrap();
        completed.recv_timeout(Duration::from_secs(5)).unwrap();
        teardown.join().unwrap();
        assert_eq!(before_completion, Err(RecvTimeoutError::Timeout));
        assert!(live_before_completion);
        assert!(runtime.upgrade().is_none());
    }

    #[test]
    fn test_runtime_registry_prepare_validates_invocation_mesh() {
        /// Provider for the runtime that checks the invocation's mesh.
        struct MeshCheckingProvider;

        impl RuntimeProvider for MeshCheckingProvider {
            fn identifier(&self) -> &str {
                "test.mesh"
            }

            fn initialize(
                &self,
                client: &'static Client<'static>,
                requirement: &RuntimeRequirement,
            ) -> Result<Arc<dyn RuntimeExtension>, Error> {
                let _ = requirement;
                Ok(Arc::new(MeshCheckingRuntime { client }))
            }
        }

        /// Extension that rejects the invocation mesh before preparing launch resources.
        struct MeshCheckingRuntime {
            /// Client that initialized the runtime.
            client: &'static Client<'static>,
        }

        impl RuntimeExtension for MeshCheckingRuntime {
            fn validate(&self, mesh: &DeviceMesh) -> Result<(), Error> {
                assert_eq!(mesh, &domain_mesh(self.client, "invocation", 1));
                Err(Error::custom(std::io::Error::other("fixture rejected the invocation mesh")))
            }

            fn prepare(&self, resources: &mut ExecutionResources) -> Result<(), Error> {
                let _ = resources;
                panic!("invocation preparation ran after mesh validation failed");
            }
        }

        let client = execution_client();
        let configuration = RuntimeExtensions::empty().with_provider(Arc::new(MeshCheckingProvider)).unwrap();
        let registry = RuntimeRegistry::new(client, configuration);
        let mesh = domain_mesh(client, "invocation", 1);
        assert!(matches!(
            registry.prepare(&[RuntimeRequirement::builtin("test.mesh")], &mesh, &[]),
            Err(error) if error.downcast_custom::<std::io::Error>()
                .is_some_and(|error| error.to_string() == "fixture rejected the invocation mesh"),
        ));
    }

    #[test]
    fn test_runtime_registry_prepare_binds_states_of_composed_providers() {
        let client = cpu_client(1);
        let mesh = domain_mesh(client, "x", 1);
        let left = Arc::new(StateStatistics::default());
        let right = Arc::new(StateStatistics::default());
        let configuration = state_providers(&left, &right, false);
        let first = Session::builder().client(client).runtime_extensions(configuration.clone()).build().unwrap();

        // Lowering records the requirements, and compilation initializes one state for each provider.
        let lowered = stage_add_states(mesh, state_requirements()).lower(&first).unwrap();
        assert_eq!(lowered.lowered_program().invocation().runtime_requirements(), state_requirements());
        assert_eq!(left.initialized.load(Ordering::SeqCst), 0);
        assert_eq!(right.initialized.load(Ordering::SeqCst), 0);
        let compiled = lowered.compile(&first).unwrap();
        assert_eq!(compiled.program().invocation().runtime_requirements(), state_requirements());
        assert_eq!(left.initialized.load(Ordering::SeqCst), 1);
        assert_eq!(right.initialized.load(Ordering::SeqCst), 1);

        // Every invocation binds both states, whose values are 3 and 20, and the native target reads them.
        for _ in 0..2 {
            let output = compiled.executable().execute(&first, i32_scalar(&first, 7)).unwrap();
            assert_eq!(read_first_shard::<i32>(client, program_array(&output)), vec![30]);
        }
        assert_eq!(left.initialized.load(Ordering::SeqCst), 1);
        assert_eq!(right.initialized.load(Ordering::SeqCst), 1);
        assert_eq!(left.prepared.load(Ordering::SeqCst), 2);
        assert_eq!(right.prepared.load(Ordering::SeqCst), 2);
        assert_eq!(left.called.load(Ordering::SeqCst), 2);
        assert_eq!(right.called.load(Ordering::SeqCst), 2);

        // A second session with the same providers initializes states of its own when it loads the serialized
        // program, before its first invocation. Their values are 6 and 40.
        let bytes = first.serialize_program(compiled.program()).unwrap().unwrap();
        let second = Session::builder().client(client).runtime_extensions(configuration).build().unwrap();
        assert_eq!(left.initialized.load(Ordering::SeqCst), 1);
        assert_eq!(right.initialized.load(Ordering::SeqCst), 1);
        let restored = second.deserialize_program(lowered.lowered_program(), &bytes).unwrap().unwrap();
        assert_eq!(restored.invocation().runtime_requirements(), state_requirements());
        assert_eq!(left.initialized.load(Ordering::SeqCst), 2);
        assert_eq!(right.initialized.load(Ordering::SeqCst), 2);
        let output = second.execute(&restored, vec![i32_scalar(&second, 7)]).unwrap().remove(0);
        assert_eq!(read_first_shard::<i32>(client, program_array(&output)), vec![53]);
        assert_eq!(left.called.load(Ordering::SeqCst), 3);
        assert_eq!(right.called.load(Ordering::SeqCst), 3);

        // A session without the providers does not load the serialized program.
        let missing = Session::builder().client(client).runtime_extensions(RuntimeExtensions::empty()).build().unwrap();
        assert!(matches!(
            missing.deserialize_program(lowered.lowered_program(), &bytes),
            Err(Error::Runtime(RuntimeError::MissingProvider { identifier })) if identifier == LEFT_STATE_IDENTIFIER,
        ));
    }

    #[test]
    fn test_runtime_registry_prepare_rejects_duplicate_native_bindings_before_submission() {
        // Both providers bind their state under the same native type, which the invocation rejects before the native
        // target is called.
        let client = cpu_client(1);
        let left = Arc::new(StateStatistics::default());
        let right = Arc::new(StateStatistics::default());
        let configuration = state_providers(&left, &right, true);
        let session = Session::builder().client(client).runtime_extensions(configuration).build().unwrap();
        let lowered = stage_add_states(domain_mesh(client, "x", 1), state_requirements()).lower(&session).unwrap();
        let compiled = lowered.compile(&session).unwrap();
        let type_id = FfiTypeId::from_name(LEFT_STATE_IDENTIFIER);
        assert!(matches!(
            compiled.executable().execute(&session, i32_scalar(&session, 7)),
            Err(Error::Runtime(RuntimeError::DuplicateUserData { type_id: actual })) if actual == i64::from(type_id),
        ));
        assert_eq!(left.called.load(Ordering::SeqCst), 0);
        assert_eq!(right.called.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn test_runtime_registry_retain() {
        let client = execution_client();
        let registry = RuntimeRegistry::new(client, RuntimeExtensions::empty());
        let drops = Arc::new(AtomicUsize::new(0));
        let mut resources = prepare_without_requirements(&registry);
        resources.retain(DropCounter(Arc::clone(&drops)));
        let (_, _, retained) = resources.take_for_submission();
        let (event, promise) = client.event(()).unwrap();
        let fence = ExecutionFence::new(vec![event]);

        registry.retain(&fence, None);
        let pending_without_resources = registry.pending.lock().unwrap().len();

        // A submission can still be running when its resources reach a poisoned pending list.
        poison_mutex(&registry.pending);
        registry.retain(&fence, retained);
        let pending_before_completion = registry.pending.lock().unwrap().len();
        let drops_before_completion = drops.load(Ordering::SeqCst);
        promise.set(None).unwrap();
        fence.block_until_ready().unwrap();
        assert_eq!(pending_without_resources, 0);
        assert_eq!(pending_before_completion, 1);
        assert_eq!(drops_before_completion, 0);

        // Retaining a new submission releases completed resources, including the new ones if its fence is ready.
        let mut resources = prepare_without_requirements(&registry);
        resources.retain(DropCounter(Arc::clone(&drops)));
        let (_, _, retained) = resources.take_for_submission();
        registry.retain(&ExecutionFence::new(vec![]), retained);
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(resources);
        assert_eq!(drops.load(Ordering::SeqCst), 2);
        assert!(registry.pending.lock().unwrap().is_empty());
    }

    #[test]
    fn test_runtime_registry_retain_tracks_context_without_additional_resources() {
        let client = execution_client();
        let registry = RuntimeRegistry::new(client, RuntimeExtensions::empty());
        let mut resources = prepare_without_requirements(&registry);
        resources.context = Some(client.execution_context().unwrap());
        let (_context, _, retained) = resources.take_for_submission();

        let (event, promise) = client.event(()).unwrap();
        let fence = ExecutionFence::new(vec![event]);
        registry.retain(&fence, retained);
        let pending_before_completion = registry.pending.lock().unwrap().len();
        promise.set(None).unwrap();
        fence.block_until_ready().unwrap();
        assert_eq!(pending_before_completion, 1);
    }

    #[test]
    fn test_runtime_registry_drop_waits_for_all_events_with_poisoned_pending_mutex() {
        let client = execution_client();
        let registry = RuntimeRegistry::new(client, RuntimeExtensions::empty());
        let drops = Arc::new(AtomicUsize::new(0));
        let mut resources = prepare_without_requirements(&registry);
        resources.retain(DropCounter(Arc::clone(&drops)));
        let (_, _, retained) = resources.take_for_submission();
        let (first, first_promise) = client.event(()).unwrap();
        let (second, second_promise) = client.event(()).unwrap();
        let fence = ExecutionFence::new(vec![first, second]);
        registry.retain(&fence, retained);
        drop(fence);
        first_promise.set(Some(ryft_pjrt::Error::aborted("test execution failed"))).unwrap();

        poison_mutex(&registry.pending);

        let (started, waiting) = mpsc::channel();
        let (released, completed) = mpsc::channel();
        let teardown = thread::spawn(move || {
            started.send(()).unwrap();
            drop(registry);
            released.send(()).unwrap();
        });
        let started = waiting.recv_timeout(Duration::from_secs(5));
        let before_completion = completed.recv_timeout(Duration::from_millis(100));
        let drops_before_completion = drops.load(Ordering::SeqCst);
        // Release the last event even if teardown finished early, so a failing assertion cannot strand a waiter.
        second_promise.set(None).unwrap();

        started.unwrap();
        assert_eq!(before_completion, Err(RecvTimeoutError::Timeout));
        assert_eq!(drops_before_completion, 0);
        completed.recv_timeout(Duration::from_secs(5)).unwrap();
        teardown.join().unwrap();
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_runtime_initialization_guard_drop_repairs_poisoned_slot() {
        let slot = RuntimeInitializationSlot {
            state: Mutex::new(RuntimeInitializationState::Running(thread::current().id())),
            state_changed: Condvar::new(),
        };
        let guard = RuntimeInitializationGuard { slot: &slot, active: true };
        let (started, waiting) = mpsc::channel();

        thread::scope(|threads| {
            let waiter = threads.spawn(|| {
                let mut state = slot.state.lock().unwrap();
                started.send(()).unwrap();
                let deadline = Instant::now() + Duration::from_secs(5);
                while matches!(*state, RuntimeInitializationState::Running(_)) {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    let (next, timeout) =
                        slot.state_changed.wait_timeout(state, remaining).unwrap_or_else(PoisonError::into_inner);
                    assert!(!timeout.timed_out(), "rollback did not wake the waiter");
                    state = next;
                }
                assert!(matches!(*state, RuntimeInitializationState::Empty));
            });

            waiting.recv_timeout(Duration::from_secs(5)).unwrap();
            poison_mutex(&slot.state);

            drop(guard);
            waiter.join().unwrap();
        });

        assert!(matches!(*slot.state.lock().unwrap(), RuntimeInitializationState::Empty));
    }
}
