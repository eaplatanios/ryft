use std::marker::PhantomData;
use std::ops::{BitOr, BitOrAssign};
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::extensions::ffi::buffers::{self, FfiBuffer};
use crate::extensions::ffi::context::FfiExecutionContext;
use crate::extensions::ffi::errors::FfiError;
use crate::extensions::ffi::futures::FfiFuture;
use crate::extensions::ffi::versions::Version;
use crate::extensions::ffi::{FfiTypeId, VERSION, XLA_FFI_Error};

/// Wrapper of a [`XLA_FFI_Api`](ffi::XLA_FFI_Api) handle that can be used to interact with the XLA FFI API.
#[derive(Copy, Clone)]
pub struct FfiApi {
    /// Handle that represents this [`FfiApi`] in the XLA FFI API.
    handle: *const ffi::XLA_FFI_Api,
}

impl FfiApi {
    /// Constructs a new [`FfiApi`] from the provided [`XLA_FFI_Api`](ffi::XLA_FFI_Api) handle
    /// that came from a function in the XLA FFI API.
    pub(crate) unsafe fn from_c_api(handle: *const ffi::XLA_FFI_Api) -> Result<Self, FfiError> {
        if handle.is_null() {
            Err(FfiError::invalid_argument("the provided XLA FFI API handle is a null pointer"))
        } else {
            Ok(Self { handle })
        }
    }

    /// Returns the [`XLA_FFI_Api`](ffi::XLA_FFI_Api) that corresponds to this [`FfiApi`] and
    /// which can be passed to functions in the XLA FFI API.
    #[allow(clippy::wrong_self_convention)]
    pub(crate) unsafe fn to_c_api(&self) -> *const ffi::XLA_FFI_Api {
        self.handle
    }

    /// Returns the XLA FFI API [`Version`] that this [`FfiApi`] supports.
    pub fn version(&self) -> Version {
        let handle = unsafe { &(*self.to_c_api()).api_version };
        Version { major: handle.major_version as usize, minor: handle.minor_version as usize }
    }
}

/// Represents the _execution stage_ of an XLA [`FfiHandler`] invocation. The XLA FFI runtime has multiple execution
/// stages, and it supports using different [`FfiHandler`]s for each stage by using [`FfiHandlerBundle`]s.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FfiExecutionStage {
    /// [`FfiHandler`]s registered for this [`FfiExecutionStage`] are invoked when an XLA executable is instantiated.
    /// Every call site will have its own "instance" of the [`FfiHandler`] and it is possible to attach an arbitrary
    /// user-defined state to the [`FfiHandler`] instance, and be able to access it during other [`FfiExecutionStage`]s.
    /// Any such state that is constructed during this stage is owned by the XLA runtime and will eventually be
    /// destroyed together with the parent executable.
    Instantiation,

    /// [`FfiHandler`]s registered for this [`FfiExecutionStage`] are invoked before the execution of an executable in
    /// order to enable any necessary preparation, including requesting resources from the XLA runtime (e.g., in the
    /// XLA GPU backend the preparation stage might be used to request collective cliques).
    Preparation,

    /// [`FfiHandler`]s registered for this [`FfiExecutionStage`] are invoked before the execution of an executable and
    /// after all resources from the preparation stage have been acquired.
    Initialization,

    /// [`FfiHandler`]s registered for this [`FfiExecutionStage`] are invoked when the corresponding custom call
    /// operation in the StableHLO program being executed, needs to be executed (i.e., when its inputs become ready).
    /// For GPU backends, [`FfiHandler`]s typically run on the host CPU and enqueue device work using the stream that
    /// they can obtain from the [`FfiExecutionContext`]. Note that, [`FfiHandler`]s may run during command-buffer
    /// capture (or CUDA graph capture), in which case the argument/input buffers may contain uninitialized values.
    /// This means that handlers should use the arguments as _device addresses_ to wire into enqueue GPU operations,
    /// and not as host-readable values. Specifically, handlers can obtain input shapes, data types, and other
    /// attributes from the XLA [`FfiCallFrame`], and then enqueue operations to the stream they obtain from the
    /// [`FfiExecutionContext`], but they *must not* attempt to dereference any input device buffers. This also means
    /// that they cannot have host-side control flow depend on the runtime values of those buffers.
    Execution,

    /// Records a command buffer without reading or modifying argument buffers.
    Recording,
}

impl FfiExecutionStage {
    /// Constructs a new [`FfiExecutionStage`] from the provided [`XLA_FFI_ExecutionStage`](ffi::XLA_FFI_ExecutionStage)
    /// that came from a function in the XLA FFI API.
    pub fn from_c_api(stage: ffi::XLA_FFI_ExecutionStage) -> Self {
        match stage {
            ffi::XLA_FFI_ExecutionStage::XLA_FFI_ExecutionStage_INSTANTIATE => Self::Instantiation,
            ffi::XLA_FFI_ExecutionStage::XLA_FFI_ExecutionStage_PREPARE => Self::Preparation,
            ffi::XLA_FFI_ExecutionStage::XLA_FFI_ExecutionStage_INITIALIZE => Self::Initialization,
            ffi::XLA_FFI_ExecutionStage::XLA_FFI_ExecutionStage_EXECUTE => Self::Execution,
            ffi::XLA_FFI_ExecutionStage::XLA_FFI_ExecutionStage_RECORD => Self::Recording,
        }
    }

    /// Returns the [`XLA_FFI_ExecutionStage`](ffi::XLA_FFI_ExecutionStage) that corresponds to this
    /// [`FfiExecutionStage`] and which can be passed to functions in the XLA FFI API.
    pub fn to_c_api(&self) -> ffi::XLA_FFI_ExecutionStage {
        match self {
            Self::Instantiation => ffi::XLA_FFI_ExecutionStage::XLA_FFI_ExecutionStage_INSTANTIATE,
            Self::Preparation => ffi::XLA_FFI_ExecutionStage::XLA_FFI_ExecutionStage_PREPARE,
            Self::Initialization => ffi::XLA_FFI_ExecutionStage::XLA_FFI_ExecutionStage_INITIALIZE,
            Self::Execution => ffi::XLA_FFI_ExecutionStage::XLA_FFI_ExecutionStage_EXECUTE,
            Self::Recording => ffi::XLA_FFI_ExecutionStage::XLA_FFI_ExecutionStage_RECORD,
        }
    }
}

/// Input to an [`FfiHandler`] that appears as part of the [`FfiCallFrame`] it is invoked with.
pub enum FfiInput<'o> {
    Buffer { buffer: FfiBuffer<'o> },
}

impl FfiInput<'_> {
    /// Constructs a new [`FfiInput`] from the provided [`XLA_FFI_ArgType`](ffi::XLA_FFI_ArgType)
    /// and raw data pointer that came from a function in the XLA FFI API.
    pub unsafe fn from_c_api(r#type: ffi::XLA_FFI_ArgType, value: *mut std::ffi::c_void) -> Result<Self, FfiError> {
        unsafe {
            match r#type {
                ffi::XLA_FFI_ArgType_BUFFER => {
                    let buffer = value as *const buffers::ffi::XLA_FFI_Buffer;
                    if buffer.is_null() {
                        return Err(FfiError::invalid_argument("encountered null buffer pointer for XLA FFI input"));
                    }
                    Ok(Self::Buffer { buffer: FfiBuffer::from_c_api(buffer)? })
                }
                _ => Err(FfiError::invalid_argument(format!("invalid XLA FFI input type `{}`", r#type))),
            }
        }
    }
}

/// Pre-allocated output of an [`FfiHandler`] that appears as part of the [`FfiCallFrame`] it is invoked with.
pub enum FfiOutput<'o> {
    Buffer { buffer: FfiBuffer<'o> },
}

impl FfiOutput<'_> {
    /// Constructs a new [`FfiOutput`] from the provided [`XLA_FFI_RetType`](ffi::XLA_FFI_RetType)
    /// and raw data pointer that came from a function in the XLA FFI API.
    pub unsafe fn from_c_api(r#type: ffi::XLA_FFI_RetType, value: *mut std::ffi::c_void) -> Result<Self, FfiError> {
        unsafe {
            match r#type {
                ffi::XLA_FFI_RetType_BUFFER => {
                    let buffer = value as *const buffers::ffi::XLA_FFI_Buffer;
                    if buffer.is_null() {
                        return Err(FfiError::invalid_argument("encountered null buffer pointer for XLA FFI output"));
                    }
                    Ok(Self::Buffer { buffer: FfiBuffer::from_c_api(buffer)? })
                }
                _ => Err(FfiError::invalid_argument(format!("invalid XLA FFI output type `{}`", r#type))),
            }
        }
    }
}

/// Represents an XLA FFI call frame for a single [`FfiHandler`] invocation (i.e., the full context in which the handler
/// is invoked along with its input buffers and pre-allocated output buffers).
pub struct FfiCallFrame<'o> {
    /// Handle that represents this [`FfiCallFrame`] in the XLA FFI API.
    handle: *mut ffi::XLA_FFI_CallFrame,

    /// [`PhantomData`] used to track the lifetime of the owner of this [`FfiCallFrame`].
    owner: PhantomData<&'o ()>,
}

impl<'o> FfiCallFrame<'o> {
    /// Constructs a new [`FfiCallFrame`] from the provided [`XLA_FFI_CallFrame`](ffi::XLA_FFI_CallFrame)
    /// handle that came from a function in the XLA FFI API.
    ///
    /// # Safety
    ///
    /// The frame and its borrowed handles must be valid for the invocation. A frame carrying the reserved
    /// [`EXECUTION_CONTEXT_OPTION`](crate::EXECUTION_CONTEXT_OPTION) option must have a live PJRT execution context.
    pub unsafe fn from_c_api(handle: *mut ffi::XLA_FFI_CallFrame) -> Result<Self, FfiError> {
        if handle.is_null() {
            Err(FfiError::invalid_argument("the provided XLA FFI call frame handle is a null pointer"))
        } else {
            Ok(Self { handle, owner: PhantomData })
        }
    }

    /// Returns the [`XLA_FFI_CallFrame`](ffi::XLA_FFI_CallFrame) that corresponds to this [`FfiCallFrame`]
    /// and which can be passed to functions in the XLA FFI API.
    pub(crate) unsafe fn to_c_api(&self) -> *mut ffi::XLA_FFI_CallFrame {
        self.handle
    }

    /// Returns the underlying XLA [`FfiApi`].
    pub fn api(&self) -> Result<FfiApi, FfiError> {
        unsafe { FfiApi::from_c_api((*self.handle).api) }
    }

    /// Returns the current [`FfiExecutionContext`] of this [`FfiCallFrame`].
    pub fn context(&self) -> Result<FfiExecutionContext<'o>, FfiError> {
        unsafe { FfiExecutionContext::from_c_api((*self.handle).context, self.api()?) }
    }

    /// Returns the current [`FfiExecutionStage`] of this [`FfiCallFrame`].
    pub fn stage(&self) -> FfiExecutionStage {
        FfiExecutionStage::from_c_api(unsafe { (*self.handle).stage })
    }

    /// Returns the number of inputs/arguments of this [`FfiCallFrame`].
    pub fn input_count(&self) -> usize {
        unsafe { (*self.handle).args.size as usize }
    }

    /// Returns the `index`-th input of this [`FfiCallFrame`], and an [`FfiError`] if the provided index is out of
    /// bounds, if the XLA runtime reports an unknown input type value, or if the runtime reports invalid metadata
    /// for that input.
    pub fn input(&self, index: usize) -> Result<FfiInput<'o>, FfiError> {
        unsafe {
            let inputs = &(*self.handle).args;
            let count = self.input_count();
            if index >= count {
                return Err(FfiError::invalid_argument(format!(
                    "input index {index} is out of bounds for an XLA FFI call frame with {count} inputs",
                )));
            }
            if inputs.types.is_null() {
                return Err(FfiError::invalid_argument("encountered null input types pointer in XLA FFI call frame"));
            }
            if inputs.args.is_null() {
                return Err(FfiError::invalid_argument("encountered null input values pointer in XLA FFI call frame"));
            }
            FfiInput::from_c_api(*inputs.types.add(index), *inputs.args.add(index))
        }
    }

    /// Returns an [`Iterator`] over the inputs of this [`FfiCallFrame`].
    pub fn inputs(&self) -> impl Iterator<Item = Result<FfiInput<'o>, FfiError>> {
        (0..self.input_count()).map(|index| self.input(index))
    }

    /// Returns the number of outputs/results of this [`FfiCallFrame`].
    pub fn output_count(&self) -> usize {
        unsafe { (*self.handle).rets.size as usize }
    }

    /// Returns the `index`-th output of this [`FfiCallFrame`], and an [`FfiError`] if the provided index is out of
    /// bounds, if the XLA runtime reports an unknown output type value, or if the runtime reports invalid metadata
    /// for that output.
    pub fn output(&self, index: usize) -> Result<FfiOutput<'o>, FfiError> {
        unsafe {
            let outputs = &(*self.handle).rets;
            let count = self.output_count();
            if index >= count {
                return Err(FfiError::invalid_argument(format!(
                    "output index {index} is out of bounds for an XLA FFI call frame with {count} outputs"
                )));
            }
            if outputs.types.is_null() {
                return Err(FfiError::invalid_argument("encountered null output types pointer in XLA FFI call frame"));
            }
            if outputs.rets.is_null() {
                return Err(FfiError::invalid_argument("encountered null output values pointer in XLA FFI call frame"));
            }
            FfiOutput::from_c_api(*outputs.types.add(index), *outputs.rets.add(index))
        }
    }

    /// Returns an [`Iterator`] over the outputs of this [`FfiCallFrame`].
    pub fn outputs(&self) -> impl Iterator<Item = Result<FfiOutput<'o>, FfiError>> {
        (0..self.output_count()).map(|index| self.output(index))
    }

    /// Returns the [`FfiFuture`] associated with this [`FfiCallFrame`], if present. [`FfiHandler`] implementations can
    /// use the returned [`FfiFuture`] to signal the result of an asynchronous computation to the XLA runtime. Note that
    /// the XLA runtime will keep all inputs/arguments, outputs/results, and attributes alive until the [`FfiFuture`] is
    /// completed.
    pub fn future(&self) -> Result<Option<FfiFuture>, FfiError> {
        unsafe {
            let handle = (*self.handle).future;
            if handle.is_null() { Ok(None) } else { FfiFuture::from_c_api(handle, self.api()?).map(Some) }
        }
    }

    /// Attempts to register metadata about the current [`FfiHandler`] with the XLA runtime. This is accomplished by
    /// checking whether this [`FfiCallFrame`] carries with it the XLA FFI metadata extension. If it does, then the
    /// current XLA FFI API [`VERSION`] will be registered with it along with the [`FfiTypeId`] for its state (if
    /// stateful; [`FfiTypeId::UNKNOWN`] or [`FfiTypeId::default()`] must be used for stateless handlers). If the
    /// registration is successful, then this function will return `true` and the caller must immediately return a null
    /// pointer from the FFI handler since that invocation is not expected to be an actual runtime invocation of that
    /// handler. FFI handler call frames only carry with them the XLA FFI metadata extension during handler registration
    /// with the XLA runtime.
    ///
    /// Refer to the documentation of [`FfiHandler`] for how to properly use this function.
    pub fn register_metadata(&self, handler_state_type_id: FfiTypeId) -> bool {
        unsafe {
            let mut extension = (*self.handle).extension_start;
            while !extension.is_null() {
                if (*extension).r#type == ffi::XLA_FFI_InternalExtension_Type_Metadata {
                    let metadata = (*(extension as *mut ffi::XLA_FFI_Metadata_Extension)).metadata;
                    if !metadata.is_null() {
                        (*metadata).api_version.major_version = VERSION.major as std::ffi::c_int;
                        (*metadata).api_version.minor_version = VERSION.minor as std::ffi::c_int;
                        (*metadata).state_type_id = handler_state_type_id.to_c_api();
                        return true;
                    }
                }
                extension = (*extension).next;
            }
            false
        }
    }
}

/// [`FfiHandler`]s are functions that can be invoked by the XLA runtime at the various [`FfiExecutionStage`]s,
/// and are typically associated with custom call operations in StableHLO programs.
///
/// Use [`FfiHandler::dispatch`] to register the handler's state type and handle errors at the FFI boundary.
/// For example, a handler that needs no state and accepts no inputs can be implemented as follows.
///
/// ```rust
/// # use ryft_pjrt::extensions::ffi::{FfiError, FfiHandler, FfiTypeId, XLA_FFI_CallFrame, XLA_FFI_Error};
///
/// unsafe extern "C" fn custom_call(frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
///     // SAFETY: XLA supplies a live call frame for this invocation.
///     unsafe {
///         FfiHandler::dispatch(frame, FfiTypeId::UNKNOWN, |frame| {
///             if frame.input_count() != 0 {
///                 return Err(FfiError::invalid_argument("expected no inputs"));
///             }
///             Ok(())
///         })
///     }
/// }
/// ```
#[derive(Copy, Clone)]
pub struct FfiHandler {
    /// Underlying C function that will be invoked when this [`FfiHandler`] is invoked by the XLA runtime.
    callback: ffi::XLA_FFI_Handler,
}

impl FfiHandler {
    /// Constructs a new [`FfiHandler`] from the provided [`XLA_FFI_Handler`](ffi::XLA_FFI_Handler).
    pub(crate) fn from_c_api(callback: ffi::XLA_FFI_Handler) -> Self {
        Self { callback }
    }

    /// Returns the [`XLA_FFI_Handler`](ffi::XLA_FFI_Handler) that corresponds to this
    /// [`FfiHandler`] and which can be passed to functions in the XLA FFI API.
    pub(crate) fn to_c_api(self) -> ffi::XLA_FFI_Handler {
        self.callback
    }

    /// Registers `state_type_id` for a metadata request. For other invocations, passes the call frame to `callback`,
    /// which selects the execution stages it handles. A panic unwinding out of `callback` becomes an
    /// [`FfiError::Internal`]. XLA takes ownership of any returned native error.
    ///
    /// Returns a null pointer on success. If the frame is null, its API is missing, or the API cannot create errors,
    /// this function skips the callback and returns a null pointer because it cannot report a native error.
    ///
    /// # Safety
    ///
    /// A non-null `frame` must satisfy the requirements of [`FfiCallFrame::from_c_api`]. XLA must keep the frame
    /// and its borrowed handles live for the invocation.
    pub unsafe fn dispatch(
        frame: *mut ffi::XLA_FFI_CallFrame,
        state_type_id: FfiTypeId,
        callback: impl FnOnce(&FfiCallFrame<'_>) -> Result<(), FfiError>,
    ) -> *mut XLA_FFI_Error {
        // SAFETY: The caller supplies XLA's live frame for this invocation.
        let Ok(frame) = (unsafe { FfiCallFrame::from_c_api(frame) }) else { return std::ptr::null_mut() };
        if frame.register_metadata(state_type_id) {
            return std::ptr::null_mut();
        }

        let Ok(api) = frame.api() else { return std::ptr::null_mut() };

        // Do not invoke a handler with side effects when XLA cannot receive its errors.
        if api.error_create().is_none() {
            return std::ptr::null_mut();
        }

        let outcome = catch_unwind(AssertUnwindSafe(|| callback(&frame))).unwrap_or_else(|payload| {
            let message = catch_unwind(AssertUnwindSafe(move || {
                let message = if let Some(message) = payload.downcast_ref::<&str>() {
                    format!("FFI handler panicked: {message}")
                } else if let Some(message) = payload.downcast_ref::<String>() {
                    format!("FFI handler panicked: {message}")
                } else {
                    "FFI handler panicked".to_owned()
                };
                drop(payload);
                message
            }))
            .unwrap_or_else(|nested_payload| {
                // Dropping this second payload could panic again and unwind across the FFI boundary.
                std::mem::forget(nested_payload);
                "FFI handler panicked while dropping panic payload".to_owned()
            });
            Err(FfiError::internal(message))
        });

        match outcome {
            Ok(()) => std::ptr::null_mut(),
            Err(error) => unsafe {
                // SAFETY: The frame's API remains live and the caller transfers the returned error to XLA.
                error.to_c_api(api)
            },
        }
    }
}

impl From<ffi::XLA_FFI_Handler> for FfiHandler {
    fn from(value: ffi::XLA_FFI_Handler) -> Self {
        Self::from_c_api(value)
    }
}

/// Bundle of [`FfiHandler`]s that associates a potentially different [`FfiHandler`] for each [`FfiExecutionStage`].
#[derive(Copy, Clone)]
pub struct FfiHandlerBundle {
    /// Optional [`FfiHandler`] to use for the [`FfiExecutionStage::Instantiation`] stage.
    instantiate: Option<FfiHandler>,

    /// Optional [`FfiHandler`] to use for the [`FfiExecutionStage::Preparation`] stage.
    prepare: Option<FfiHandler>,

    /// Optional [`FfiHandler`] to use for the [`FfiExecutionStage::Initialization`] stage.
    initialize: Option<FfiHandler>,

    /// [`FfiHandler`] to use for the [`FfiExecutionStage::Execution`] stage.
    execute: FfiHandler,

    /// Optional handler for command-buffer recording.
    record: Option<FfiHandler>,
}

impl FfiHandlerBundle {
    /// Constructs a new [`FfiHandlerBundle`].
    pub fn new(
        instantiate: Option<FfiHandler>,
        prepare: Option<FfiHandler>,
        initialize: Option<FfiHandler>,
        execute: FfiHandler,
        record: Option<FfiHandler>,
    ) -> Self {
        Self { instantiate, prepare, initialize, execute, record }
    }

    /// Returns the [`XLA_FFI_Handler_Bundle`](ffi::XLA_FFI_Handler_Bundle) that corresponds to this
    /// [`FfiHandlerBundle`] and which can be passed to functions in the XLA FFI API.
    pub fn to_c_api(self) -> ffi::XLA_FFI_Handler_Bundle {
        ffi::XLA_FFI_Handler_Bundle {
            instantiate: self.instantiate.map(|handler| handler.to_c_api()),
            prepare: self.prepare.map(|handler| handler.to_c_api()),
            initialize: self.initialize.map(|handler| handler.to_c_api()),
            execute: self.execute.to_c_api(),
            record: self.record.map(|handler| handler.to_c_api()),
        }
    }
}

/// [`FfiHandlerTraits`] describe optional behavioral traits of [`FfiHandler`]s using a bit flag representation.
/// [`FfiHandlerTraits`] instances can be combined using [`BitOr`] in order to obtain an [`FfiHandlerTraits`] instance
/// that has the union of the traits of the other instances.
#[derive(Copy, Clone, Default, Debug, PartialEq, Eq, Hash)]
pub struct FfiHandlerTraits {
    /// Underlying [`XLA_FFI_Handler_TraitsBits`](ffi::XLA_FFI_Handler_TraitsBits) backing this [`FfiHandlerTraits`].
    bits: ffi::XLA_FFI_Handler_TraitsBits,
}

impl FfiHandlerTraits {
    /// Returns the [`XLA_FFI_Handler_TraitsBits`](ffi::XLA_FFI_Handler_TraitsBits) that corresponds to this
    /// [`FfiHandlerTraits`] instance and which can be passed to functions in the XLA FFI API.
    pub(crate) const fn to_c_api(self) -> ffi::XLA_FFI_Handler_TraitsBits {
        self.bits
    }

    /// Default trait that assigns no behavioral traits to [`FfiHandler`]s.
    pub const NONE: Self = Self { bits: 0 };

    /// Trait which indicates that calls to this handler are safe to trace into a command buffer. It means that calls to
    /// the corresponding [`FfiHandler`] always launch exactly the same device operations (which may depend on attribute
    /// values) that can be captured and then replayed.
    pub const COMMAND_BUFFER_COMPATIBLE: Self =
        Self { bits: ffi::XLA_FFI_Handler_TraitsBits_COMMAND_BUFFER_COMPATIBLE };

    /// Constructs an [`FfiHandlerTraits`] instance from the bitwise representation of the provided `u32` value.
    pub const fn from_bits(bits: u32) -> Self {
        Self { bits: bits as ffi::XLA_FFI_Handler_TraitsBits }
    }

    /// Returns the underlying bitwise representation of this [`FfiHandlerTraits`] instance as a `u32` value.
    pub const fn bits(self) -> u32 {
        self.bits
    }

    /// Returns `true` if and only if all traits that are present in the provided [`FfiHandlerTraits`] instance are also
    /// present in this [`FfiHandlerTraits`] instance.
    pub const fn contains(self, other: Self) -> bool {
        (self.bits & other.bits) == other.bits
    }
}

impl BitOr for FfiHandlerTraits {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self { bits: self.bits | rhs.bits }
    }
}

impl BitOrAssign for FfiHandlerTraits {
    fn bitor_assign(&mut self, rhs: Self) {
        self.bits |= rhs.bits;
    }
}

#[allow(dead_code, non_camel_case_types, non_snake_case, non_upper_case_globals)]
pub(crate) mod ffi {
    use std::marker::{PhantomData, PhantomPinned};

    use crate::extensions::ffi::attributes::ffi::{XLA_FFI_Attrs, XLA_FFI_ByteSpan};
    use crate::extensions::ffi::context::ffi::{
        XLA_FFI_CustomOptions_Get, XLA_FFI_DeviceMemory_Allocate, XLA_FFI_DeviceMemory_Free, XLA_FFI_DeviceOrdinal_Get,
        XLA_FFI_InvokeContext, XLA_FFI_InvokeContext_FindExtension, XLA_FFI_InvokeContext_Get,
        XLA_FFI_LogicalDeviceInfo_Get, XLA_FFI_RunId_Get, XLA_FFI_State_Get, XLA_FFI_State_Set, XLA_FFI_Stream_Get,
        XLA_FFI_ThreadPool_NumThreads, XLA_FFI_ThreadPool_Schedule,
    };
    use crate::extensions::ffi::errors::ffi::{
        XLA_FFI_Error, XLA_FFI_Error_Create, XLA_FFI_Error_Destroy, XLA_FFI_Error_GetDetails,
    };
    use crate::extensions::ffi::futures::ffi::{
        XLA_FFI_Future, XLA_FFI_Future_Create, XLA_FFI_Future_SetAvailable, XLA_FFI_Future_SetError,
    };
    use crate::extensions::ffi::types::ffi::{XLA_FFI_Type_Register, XLA_FFI_TypeId};
    use crate::extensions::ffi::versions::ffi::XLA_FFI_Api_Version;

    pub type XLA_FFI_InternalExtension_Type = std::ffi::c_uint;
    pub const XLA_FFI_InternalExtension_Type_Metadata: XLA_FFI_InternalExtension_Type = 1;

    #[repr(C)]
    pub struct XLA_FFI_Metadata_Extension {
        pub extension_base: XLA_FFI_InternalExtension,
        pub metadata: *mut XLA_FFI_Metadata,
    }

    #[repr(C)]
    pub struct XLA_FFI_Metadata {
        pub struct_size: usize,
        pub api_version: XLA_FFI_Api_Version,
        pub traits: XLA_FFI_Handler_Traits,
        pub state_type_id: XLA_FFI_TypeId,
    }

    #[repr(C)]
    pub struct XLA_FFI_InternalExtension {
        pub struct_size: usize,
        pub r#type: XLA_FFI_InternalExtension_Type,
        pub next: *mut XLA_FFI_InternalExtension,
    }

    // We represent opaque C types as structs with a particular structure that is following the convention
    // suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
    #[repr(C)]
    pub struct XLA_FFI_InternalApi {
        _data: [u8; 0],
        _marker: PhantomData<(*mut u8, PhantomPinned)>,
    }

    #[repr(C)]
    pub struct XLA_FFI_Api {
        pub struct_size: usize,
        pub extension_start: *mut XLA_FFI_InternalExtension,
        pub api_version: XLA_FFI_Api_Version,
        pub internal_api: *const XLA_FFI_InternalApi,
        pub XLA_FFI_Error_Create: Option<XLA_FFI_Error_Create>,
        pub XLA_FFI_Error_GetDetails: Option<XLA_FFI_Error_GetDetails>,
        pub XLA_FFI_Error_Destroy: Option<XLA_FFI_Error_Destroy>,
        pub XLA_FFI_Handler_Register: Option<XLA_FFI_Handler_Register>,
        pub XLA_FFI_Stream_Get: Option<XLA_FFI_Stream_Get>,
        pub XLA_FFI_Type_Register: Option<XLA_FFI_Type_Register>,
        pub XLA_FFI_InvokeContext_Get: Option<XLA_FFI_InvokeContext_Get>,
        pub XLA_FFI_State_Set: Option<XLA_FFI_State_Set>,
        pub XLA_FFI_State_Get: Option<XLA_FFI_State_Get>,
        pub XLA_FFI_DeviceMemory_Allocate: Option<XLA_FFI_DeviceMemory_Allocate>,
        pub XLA_FFI_DeviceMemory_Free: Option<XLA_FFI_DeviceMemory_Free>,
        pub XLA_FFI_ThreadPool_Schedule: Option<XLA_FFI_ThreadPool_Schedule>,
        pub XLA_FFI_ThreadPool_NumThreads: Option<XLA_FFI_ThreadPool_NumThreads>,
        pub XLA_FFI_Future_Create: Option<XLA_FFI_Future_Create>,
        pub XLA_FFI_Future_SetAvailable: Option<XLA_FFI_Future_SetAvailable>,
        pub XLA_FFI_Future_SetError: Option<XLA_FFI_Future_SetError>,
        pub XLA_FFI_RunId_Get: Option<XLA_FFI_RunId_Get>,
        pub XLA_FFI_DeviceOrdinal_Get: Option<XLA_FFI_DeviceOrdinal_Get>,
        pub XLA_FFI_InvokeContext_FindExtension: Option<XLA_FFI_InvokeContext_FindExtension>,
        pub XLA_FFI_CustomOptions_Get: Option<XLA_FFI_CustomOptions_Get>,
        pub XLA_FFI_LogicalDeviceInfo_Get: Option<XLA_FFI_LogicalDeviceInfo_Get>,
    }

    #[repr(C)]
    #[derive(Copy, Clone, PartialEq, Eq, Hash)]
    pub enum XLA_FFI_ExecutionStage {
        XLA_FFI_ExecutionStage_INSTANTIATE = 0,
        XLA_FFI_ExecutionStage_PREPARE = 1,
        XLA_FFI_ExecutionStage_INITIALIZE = 2,
        XLA_FFI_ExecutionStage_EXECUTE = 3,
        XLA_FFI_ExecutionStage_RECORD = 4,
    }

    pub type XLA_FFI_ArgType = std::ffi::c_uint;
    pub const XLA_FFI_ArgType_BUFFER: XLA_FFI_ArgType = 1;

    #[repr(C)]
    pub struct XLA_FFI_Args {
        pub struct_size: usize,
        pub extension_start: *mut XLA_FFI_InternalExtension,
        pub size: i64,
        pub types: *mut XLA_FFI_ArgType,
        pub args: *mut *mut std::ffi::c_void,
    }

    pub type XLA_FFI_RetType = std::ffi::c_uint;
    pub const XLA_FFI_RetType_BUFFER: XLA_FFI_RetType = 1;

    #[repr(C)]
    pub struct XLA_FFI_Rets {
        pub struct_size: usize,
        pub extension_start: *mut XLA_FFI_InternalExtension,
        pub size: i64,
        pub types: *mut XLA_FFI_RetType,
        pub rets: *mut *mut std::ffi::c_void,
    }

    #[repr(C)]
    pub struct XLA_FFI_CallFrame {
        pub struct_size: usize,
        pub extension_start: *mut XLA_FFI_InternalExtension,
        pub api: *const XLA_FFI_Api,
        pub context: *mut XLA_FFI_InvokeContext,
        pub stage: XLA_FFI_ExecutionStage,
        pub args: XLA_FFI_Args,
        pub rets: XLA_FFI_Rets,
        pub attributes: XLA_FFI_Attrs,
        pub future: *mut XLA_FFI_Future,
    }

    pub type XLA_FFI_Handler = unsafe extern "C" fn(call_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error;

    #[repr(C)]
    pub struct XLA_FFI_Handler_Bundle {
        pub instantiate: Option<XLA_FFI_Handler>,
        pub prepare: Option<XLA_FFI_Handler>,
        pub initialize: Option<XLA_FFI_Handler>,
        pub execute: XLA_FFI_Handler,
        pub record: Option<XLA_FFI_Handler>,
    }

    pub type XLA_FFI_Handler_TraitsBits = std::ffi::c_uint;
    pub const XLA_FFI_Handler_TraitsBits_COMMAND_BUFFER_COMPATIBLE: XLA_FFI_Handler_TraitsBits = 1;

    pub type XLA_FFI_Handler_Traits = u32;

    #[repr(C)]
    pub struct XLA_FFI_Handler_Register_Args {
        pub struct_size: usize,
        pub extension_start: *mut XLA_FFI_InternalExtension,
        pub name: XLA_FFI_ByteSpan,
        pub platform: XLA_FFI_ByteSpan,
        pub bundle: XLA_FFI_Handler_Bundle,
        pub traits: XLA_FFI_Handler_Traits,
    }

    pub type XLA_FFI_Handler_Register =
        unsafe extern "C" fn(args: *mut XLA_FFI_Handler_Register_Args) -> *mut XLA_FFI_Error;
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_xla_sys::bindings;

    use crate::extensions::ffi::errors::FfiError;
    use crate::extensions::ffi::tests::{test_ffi_api, with_test_ffi_call_frame};
    use crate::extensions::ffi::types::FfiTypeId;

    use super::*;

    #[test]
    fn test_ffi_execution_stage_recording() {
        assert_eq!(FfiExecutionStage::Recording.to_c_api() as u32, 4);
        assert_eq!(
            FfiExecutionStage::from_c_api(FfiExecutionStage::Recording.to_c_api()),
            FfiExecutionStage::Recording,
        );
    }

    #[test]
    fn test_ffi_call_frame() {
        with_test_ffi_call_frame(|call_frame| {
            assert!(call_frame.api().is_ok());
            assert!(call_frame.context().is_ok());
            assert_eq!(call_frame.stage(), FfiExecutionStage::Execution);
            assert_eq!(call_frame.input_count(), 1);
            assert!(matches!(call_frame.input(0), Ok(FfiInput::Buffer { .. })));
            assert!(matches!(call_frame.input(1), Err(FfiError::InvalidArgument { .. })));
            assert!(matches!(
                call_frame.inputs().collect::<Result<Vec<_>, _>>(),
                Ok(inputs) if inputs.len() == 1));
            assert_eq!(call_frame.output_count(), 1);
            assert!(matches!(call_frame.output(0), Ok(FfiOutput::Buffer { .. })));
            assert!(matches!(call_frame.output(1), Err(FfiError::InvalidArgument { .. })));
            assert!(matches!(call_frame.outputs().collect::<Result<Vec<_>, _>>(), Ok(outputs) if outputs.len() == 1));
            assert!(call_frame.future().is_ok());
            assert!(!call_frame.register_metadata(FfiTypeId::default()));
        });
    }

    /// Returns a frame with no operands or context and the linked CPU runtime's error API.
    fn empty_ffi_frame() -> ffi::XLA_FFI_CallFrame {
        // SAFETY: Zero is the instantiation stage. The remaining fields are integers or pointers.
        let mut frame: ffi::XLA_FFI_CallFrame = unsafe { std::mem::zeroed() };
        frame.struct_size = size_of::<ffi::XLA_FFI_CallFrame>();
        // SAFETY: The linked runtime owns this static API table.
        frame.api = unsafe { test_ffi_api().to_c_api() };
        frame
    }

    #[test]
    fn test_ffi_handler_dispatch() {
        let mut frame = empty_ffi_frame();
        // SAFETY: The frame and API remain live for the duration of the call.
        let error = unsafe { FfiHandler::dispatch(&mut frame, FfiTypeId::UNKNOWN, |_| Ok(())) };
        assert!(error.is_null());

        // Callback error is converted into an owned XLA FFI error.
        let mut frame = empty_ffi_frame();
        // SAFETY: The frame and API remain live and the callback only returns an error.
        let error = unsafe {
            FfiHandler::dispatch(&mut frame, FfiTypeId::UNKNOWN, |_| Err(FfiError::invalid_argument("fixture")))
        };
        // SAFETY: Dispatch transfers ownership of the error created by the test API.
        assert!(matches!(
            unsafe { FfiError::from_c_api(error, test_ffi_api()) },
            Ok(Some(FfiError::InvalidArgument { message, .. })) if message == "fixture",
        ));
    }

    #[test]
    fn test_ffi_handler_dispatch_invalid_frame() {
        // SAFETY: Both tables contain only integers, raw pointers, and optional function pointers.
        let [mut table, mut short_table]: [ffi::XLA_FFI_Api; 2] = unsafe { std::mem::zeroed() };
        table.struct_size = size_of::<ffi::XLA_FFI_Api>();

        // A populated slot outside the advertised API size must be treated as absent.
        short_table.struct_size = std::mem::offset_of!(ffi::XLA_FFI_Api, XLA_FFI_Error_Create);
        short_table.XLA_FFI_Error_Create = test_ffi_api().error_create();

        let mut without_api = empty_ffi_frame();
        without_api.api = std::ptr::null();
        let mut without_error_create = empty_ffi_frame();
        without_error_create.api = &table;
        let mut short_api = empty_ffi_frame();
        short_api.api = &short_table;
        for frame in [std::ptr::null_mut(), &mut without_api, &mut without_error_create, &mut short_api] {
            let mut invoked = false;
            // SAFETY: Each non-null frame and its optional API table remain live for the call.
            let error = unsafe {
                FfiHandler::dispatch(frame, FfiTypeId::UNKNOWN, |_| {
                    invoked = true;
                    Ok(())
                })
            };
            assert!(error.is_null());
            assert!(!invoked);
        }
    }

    #[test]
    fn test_ffi_handler_dispatch_metadata() {
        // SAFETY: All metadata fields are integers or raw pointers. XLA fills in the version and state type.
        let mut metadata: ffi::XLA_FFI_Metadata = unsafe { std::mem::zeroed() };
        metadata.struct_size = size_of::<ffi::XLA_FFI_Metadata>();
        let mut extension = ffi::XLA_FFI_Metadata_Extension {
            extension_base: ffi::XLA_FFI_InternalExtension {
                struct_size: size_of::<ffi::XLA_FFI_Metadata_Extension>(),
                r#type: ffi::XLA_FFI_InternalExtension_Type_Metadata,
                next: std::ptr::null_mut(),
            },
            metadata: &mut metadata,
        };
        let mut metadata_frame = empty_ffi_frame();
        // Metadata registration must work before the runtime supplies an API.
        metadata_frame.api = std::ptr::null();
        metadata_frame.extension_start = (&mut extension as *mut ffi::XLA_FFI_Metadata_Extension).cast();
        let state_type_id = FfiTypeId::new(77);
        let mut invoked = false;
        // SAFETY: `metadata_frame`, `extension`, and `metadata` remain live for the duration of the call.
        let error = unsafe {
            FfiHandler::dispatch(&mut metadata_frame, state_type_id, |_| {
                invoked = true;
                Ok(())
            })
        };
        assert!(error.is_null());
        assert!(!invoked);
        assert_eq!(metadata.state_type_id.type_id, 77);
    }

    #[test]
    fn test_ffi_handler_dispatch_panics() {
        /// Exercises unwind containment when destroying the callback's panic payload also panics.
        struct PanickingDropPayload;

        impl Drop for PanickingDropPayload {
            fn drop(&mut self) {
                panic!("drop boom");
            }
        }

        // `&str`, `String`, non-string, and drop-panicking payloads inside the callback are caught and converted into
        // `FfiError::Internal` without unwinding across `extern "C"`.
        for (panic_case, expected_message) in [
            (0usize, "FFI handler panicked: boom"),
            (1usize, "FFI handler panicked: owned boom"),
            (2usize, "FFI handler panicked"),
            (3usize, "FFI handler panicked while dropping panic payload"),
        ] {
            let mut frame = empty_ffi_frame();
            // SAFETY: The frame and API remain live and the panic is contained inside `FfiHandler::dispatch`.
            let error = unsafe {
                FfiHandler::dispatch(&mut frame, FfiTypeId::UNKNOWN, |_| match panic_case {
                    0 => panic!("boom"),
                    1 => panic!("{}", "owned boom".to_owned()),
                    2 => std::panic::panic_any(42usize),
                    _ => std::panic::panic_any(PanickingDropPayload),
                })
            };
            // SAFETY: Dispatch transfers ownership of the error created by the test API.
            assert!(matches!(
                unsafe { FfiError::from_c_api(error, test_ffi_api()) },
                Ok(Some(FfiError::Internal { message, .. })) if message == expected_message,
            ));
        }
    }

    #[test]
    fn test_ffi_handler_bundle_layout() {
        assert_eq!(size_of::<ffi::XLA_FFI_Handler_Bundle>(), size_of::<bindings::XLA_FFI_Handler_Bundle>());
        assert_eq!(
            std::mem::offset_of!(ffi::XLA_FFI_Handler_Bundle, record),
            std::mem::offset_of!(bindings::XLA_FFI_Handler_Bundle, record),
        );
        assert_eq!(
            size_of::<ffi::XLA_FFI_Handler_Register_Args>(),
            size_of::<bindings::XLA_FFI_Handler_Register_Args>(),
        );
        assert_eq!(
            std::mem::offset_of!(ffi::XLA_FFI_Handler_Register_Args, traits),
            std::mem::offset_of!(bindings::XLA_FFI_Handler_Register_Args, traits),
        );
    }
}
