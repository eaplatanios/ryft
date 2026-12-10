//! Producer-neutral CUDA cubin/PTX artifact loading and kernel launch support.
//!
//! This crate launches producer-independent CUDA artifacts on streams borrowed from external runtimes. By default, it
//! does not depend on PJRT or XLA. Default features require neither a CUDA toolkit nor compiler dependencies. Enable
//! `cutile` for the cuTile lowering and artifact validation and `cutile-compiler` for optional ahead-of-time
//! compilation with the pinned `tileiras`. The optional cuTile APIs live under [`kernels`]. The `xla` feature adds
//! the `xla` module, which embeds CUDA artifacts in XLA programs, provides their session runtime, and adapts PJRT
//! clients and XLA FFI resources to the launcher. The `cuda-12` and `cuda-13` features include `xla` and select its
//! PJRT plugin.
//!
//! # Type and Ownership Model
//!
//! - [`CudaKernelArtifact`] represents immutable, shareable producer output. It owns cubin/PTX bytes, a kernel symbol,
//!   a target architecture, default [`CudaKernelLaunchDimensions`], and a versioned [`CudaKernelAbi`]. The ABI is a
//!   flattened sequence of [`CudaKernelParameterType`] values, whose scalar cases use [`CudaScalarType`]. Cubin bytes
//!   are inspected statically. Their ELF64 header must describe an NVIDIA CUDA object whose SM number agrees with
//!   the recorded `sm_<N>` target (see [`CudaKernelArtifact::cubin_architecture`]).
//! - [`CudaKernelLaunch`] is one execution frame. It borrows an external [`CudaStream`] and contains ordered
//!   [`CudaKernelArgument`] values. Device-pointer arguments borrow [`CudaDevicePointer`] values, while scalar
//!   arguments own [`CudaScalarValue`] storage bits.
//! - [`CudaKernelLauncher`] is configured with a required [`CudaVersion`], loads a compatible NVIDIA driver API,
//!   validates artifacts and launch frames, checks the artifact target against the compute capability of the current
//!   device on every launch, and caches loaded modules per context and device. It never owns the
//!   external CUDA contexts, streams, or device allocations.
//! - Internally, `CudaDriverApi` separates cache/lifecycle policy from CUDA calls so tests can use a deterministic
//!   mock. `CudaDriver` adapts the raw, version-aware Foreign Function Interface (FFI) table.
//!
//! CUDA 12 and CUDA 13 use the same canonical system driver (`libcuda.so.1` or `nvcuda.dll`). Each launcher retains
//! its required CUDA version and rejects an older driver.
//! Operational entry points are resolved through
//! `cuGetProcAddress_v2` at the exact CUDA 12.0 ABI represented by this module's function-pointer definitions.
//!
//! # Supported Launches
//!
//! Ordinary cubins support the same major and a greater or equal minor compute capability. Restricted architecture
//! targets are validated by CUDA itself. PTX for ordinary targets can be JIT-compiled for newer devices. Header and
//! parameter metadata checks do not establish the safety of executable code or verify its actual kernel signature.
//! [`CudaKernelArtifact::with_launch_dimensions`] changes launch resources without copying or rehashing the image, so
//! grid and thread-block changes reuse the same cached function while a different dynamic shared-memory size selects
//! its own configured function.
//!
//! Launches accept explicitly owned non-default streams, non-null device pointers, and the listed scalar types.
//! Null/default stream handles, optional null pointer arguments, by-value aggregates, cooperative launches, and runtime
//! cluster configuration are outside this API. The launcher rejects a capturing launch stream before cache mutation.
//! Callers must exclude graph references to launcher-managed modules and capture on every stream of a context
//! synchronized during explicit or destructor cleanup.
//!
//! # Resource Lifetime and Completion
//!
//! The following integration function assumes the artifact has exactly an output-pointer parameter and a `u32`
//! parameter, and that its kernel writes within the supplied allocation. The framework owns the context, stream,
//! and allocation throughout this function. Its synchronization callback must wait for the submitted work and report
//! asynchronous errors. Calling code must satisfy every requirement of [`CudaKernelLauncher::launch`].
//!
//! ```no_run
//! use ryft_cuda::{
//!     CudaDevicePointer, CudaKernelArgument, CudaKernelArtifact, CudaKernelLaunch,
//!     CudaKernelLauncher, CudaScalarValue, CudaStream, CudaVersion, Error,
//! };
//!
//! unsafe fn run<'o>(
//!     artifact: &CudaKernelArtifact,
//!     stream: CudaStream<'o>,
//!     output: CudaDevicePointer<'o>,
//!     synchronize: impl FnOnce() -> Result<(), Error>,
//! ) -> Result<(), Error> {
//!     let mut launcher = CudaKernelLauncher::new(CudaVersion::from_encoded(12_000)?)?;
//!     let launch = CudaKernelLaunch::new(stream, [
//!         CudaKernelArgument::DevicePointer(output),
//!         CudaKernelArgument::Scalar(CudaScalarValue::U32(41)),
//!     ]);
//!     unsafe { launcher.launch(artifact, &launch) }?;
//!     // Enqueue success does not make device output ready or release the external allocation borrow.
//!     synchronize()?;
//!     unsafe { launcher.shutdown() }?;
//!     Ok(())
//! }
//! ```
//!
//! Explicit cleanup returns every failure to its caller. A failure before module unload can be retried while the
//! context remains live. Once the driver has been asked to unload a module, the launcher retires its handle even on
//! error. The context owner can release any remaining resources by destroying the context. Call
//! [`Error::take_cleanup_errors`] to observe destructor failures.

// TODO(eaplatanios): Review this.

mod artifacts;
mod drivers;
mod errors;
pub mod kernels;
mod launchers;
mod launches;
mod versions;
#[cfg(feature = "xla")]
pub mod xla;

#[cfg(any(feature = "cutile", feature = "xla"))]
pub use artifacts::CudaKernelParameterBinding;
pub use artifacts::{
    CudaArtifactFormat, CudaKernelAbi, CudaKernelArtifact, CudaKernelLaunchDimensions, CudaKernelParameterType,
    CudaScalarType,
};
pub use errors::Error;
pub use launchers::{CudaKernelCacheLimits, CudaKernelCacheStatistics, CudaKernelLauncher};
pub use launches::{CudaDevicePointer, CudaKernelArgument, CudaKernelLaunch, CudaScalarValue, CudaStream};
pub use versions::CudaVersion;

// TODO(eaplatanios): Review this module.

pub(crate) mod ffi {
    //! Raw CUDA Driver API bindings and version-aware dynamic loading.
    //!
    //! Signatures follow the [CUDA 12.0 Driver API](https://docs.nvidia.com/cuda/archive/12.0.1/cuda-driver-api/).
    //! Operational entry points retain that ABI even when the installed driver supports newer CUDA versions.

    use std::ffi::{CStr, CString, c_char, c_void};
    use std::marker::{PhantomData, PhantomPinned};

    use libloading::Library;

    use crate::{CudaVersion, Error};

    // We represent opaque C types as structs with a particular structure that is following the convention
    // suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
    #[repr(C)]
    pub struct CUctx_st {
        _data: [u8; 0],
        _marker: PhantomData<(*mut u8, PhantomPinned)>,
    }

    // We represent opaque C types as structs with a particular structure that is following the convention
    // suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
    #[repr(C)]
    pub struct CUmod_st {
        _data: [u8; 0],
        _marker: PhantomData<(*mut u8, PhantomPinned)>,
    }

    // We represent opaque C types as structs with a particular structure that is following the convention
    // suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
    #[repr(C)]
    pub struct CUfunc_st {
        _data: [u8; 0],
        _marker: PhantomData<(*mut u8, PhantomPinned)>,
    }

    // We represent opaque C types as structs with a particular structure that is following the convention
    // suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
    #[repr(C)]
    pub struct CUstream_st {
        _data: [u8; 0],
        _marker: PhantomData<(*mut u8, PhantomPinned)>,
    }

    // We represent opaque C types as structs with a particular structure that is following the convention
    // suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
    #[repr(C)]
    pub struct CUevent_st {
        _data: [u8; 0],
        _marker: PhantomData<(*mut u8, PhantomPinned)>,
    }

    /// `CUDA_SUCCESS` from the CUDA Driver API result enumeration.
    pub const SUCCESS: i32 = 0;

    /// CUDA API version matching every function-pointer typedef in this module.
    ///
    /// This must remain tied to the typedefs rather than to the version reported by the loaded driver.
    pub const ENTRY_POINT_ABI_VERSION: i32 = 12_000;

    /// Resolves entry points with legacy default-stream behavior. Explicit streams retain their semantics.
    const GET_PROC_ADDRESS_DEFAULT: u64 = 0;

    /// `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK` from `CUdevice_attribute`.
    pub const DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: i32 = 8;

    /// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR` from the CUDA Driver API `CUdevice_attribute` enumeration.
    pub const DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;

    /// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR` from the CUDA Driver API `CUdevice_attribute` enumeration.
    pub const DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;

    /// `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN` from `CUdevice_attribute`.
    pub const DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: i32 = 97;

    /// `CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES` from `CUfunction_attribute`.
    pub const FUNCTION_ATTRIBUTE_SHARED_SIZE_BYTES: i32 = 1;

    /// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` from `CUfunction_attribute`.
    pub const FUNCTION_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;

    /// `CU_STREAM_CAPTURE_STATUS_NONE` from `CUstreamCaptureStatus`.
    pub const STREAM_CAPTURE_STATUS_NONE: i32 = 0;

    /// Signature of `cuInit` at the selected CUDA ABI version.
    pub type CuInit = unsafe extern "C" fn(flags: u32) -> i32;

    /// Signature of `cuDriverGetVersion` at the selected CUDA ABI version.
    pub type CuDriverGetVersion = unsafe extern "C" fn(driver_version: *mut i32) -> i32;

    /// Signature of `cuGetProcAddress_v2` at the selected CUDA ABI version.
    pub type CuGetProcAddressV2 = unsafe extern "C" fn(
        symbol: *const c_char,
        function: *mut *mut c_void,
        cuda_version: i32,
        flags: u64,
        symbol_status: *mut i32,
    ) -> i32;

    /// Signature of `cuDeviceGetAttribute` at the selected CUDA ABI version.
    pub type CuDeviceGetAttribute = unsafe extern "C" fn(value: *mut i32, attribute: i32, device: i32) -> i32;

    /// Signature of `cuCtxGetCurrent` at the selected CUDA ABI version.
    pub type CuCtxGetCurrent = unsafe extern "C" fn(context: *mut *mut CUctx_st) -> i32;

    /// Signature of `cuCtxGetId` at the selected CUDA ABI version.
    pub type CuCtxGetId = unsafe extern "C" fn(context: *mut CUctx_st, id: *mut u64) -> i32;

    /// Signature of `cuCtxGetDevice` at the selected CUDA ABI version.
    pub type CuCtxGetDevice = unsafe extern "C" fn(device: *mut i32) -> i32;

    /// Signature of `cuCtxSetCurrent` at the selected CUDA ABI version.
    pub type CuCtxSetCurrent = unsafe extern "C" fn(context: *mut CUctx_st) -> i32;

    /// Signature of `cuCtxSynchronize` at the selected CUDA ABI version.
    pub type CuCtxSynchronize = unsafe extern "C" fn() -> i32;

    /// Signature of `cuStreamGetCtx` at the selected CUDA ABI version.
    pub type CuStreamGetCtx = unsafe extern "C" fn(stream: *mut CUstream_st, context: *mut *mut CUctx_st) -> i32;

    /// Signature of `cuStreamIsCapturing` at the selected CUDA ABI version.
    pub type CuStreamIsCapturing = unsafe extern "C" fn(stream: *mut CUstream_st, status: *mut i32) -> i32;

    /// Signature of `cuStreamGetId`, whose result distinguishes recycled stream handles.
    pub type CuStreamGetId = unsafe extern "C" fn(stream: *mut CUstream_st, id: *mut u64) -> i32;

    /// Signature of `cuEventCreate`.
    pub type CuEventCreate = unsafe extern "C" fn(event: *mut *mut CUevent_st, flags: u32) -> i32;

    /// Signature of `cuEventRecord`.
    pub type CuEventRecord = unsafe extern "C" fn(event: *mut CUevent_st, stream: *mut CUstream_st) -> i32;

    /// Signature of `cuEventQuery`.
    pub type CuEventQuery = unsafe extern "C" fn(event: *mut CUevent_st) -> i32;

    /// Signature of `cuEventDestroy`.
    pub type CuEventDestroy = unsafe extern "C" fn(event: *mut CUevent_st) -> i32;

    /// `CU_EVENT_DISABLE_TIMING` for events that observe completion only.
    pub const EVENT_DISABLE_TIMING: u32 = 2;

    /// `CUDA_ERROR_NOT_READY` from a nonblocking event query.
    pub const NOT_READY: i32 = 600;

    /// Signature of `cuFuncGetAttribute` at the selected CUDA ABI version.
    pub type CuFuncGetAttribute =
        unsafe extern "C" fn(value: *mut i32, attribute: i32, function: *mut CUfunc_st) -> i32;

    /// Signature of `cuFuncSetAttribute` at the selected CUDA ABI version.
    pub type CuFuncSetAttribute = unsafe extern "C" fn(function: *mut CUfunc_st, attribute: i32, value: i32) -> i32;

    /// Signature of `cuModuleLoadDataEx` at the selected CUDA ABI version.
    pub type CuModuleLoadDataEx = unsafe extern "C" fn(
        module: *mut *mut CUmod_st,
        image: *const c_void,
        option_count: u32,
        options: *mut u32,
        option_values: *mut *mut c_void,
    ) -> i32;

    /// Signature of `cuModuleUnload` at the selected CUDA ABI version.
    pub type CuModuleUnload = unsafe extern "C" fn(module: *mut CUmod_st) -> i32;

    /// Signature of `cuModuleGetFunction` at the selected CUDA ABI version.
    pub type CuModuleGetFunction =
        unsafe extern "C" fn(function: *mut *mut CUfunc_st, module: *mut CUmod_st, name: *const c_char) -> i32;

    /// Signature of `cuLaunchKernel` at the selected CUDA ABI version.
    pub type CuLaunchKernel = unsafe extern "C" fn(
        function: *mut CUfunc_st,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        block_x: u32,
        block_y: u32,
        block_z: u32,
        shared_memory_bytes: u32,
        stream: *mut CUstream_st,
        parameters: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> i32;

    /// Signature of `cuGetErrorName` at the selected CUDA ABI version.
    pub type CuGetErrorName = unsafe extern "C" fn(error: i32, name: *mut *const c_char) -> i32;

    /// Signature of `cuGetErrorString` at the selected CUDA ABI version.
    pub type CuGetErrorString = unsafe extern "C" fn(error: i32, message: *mut *const c_char) -> i32;

    /// Declares the typed driver table and its version-pinned resolution from one list of entry points.
    macro_rules! driver_api {
        ($(#[doc = $description:literal] $field:ident: $signature:ty = $name:literal),+ $(,)?) => {
            /// Loaded CUDA functions and the library that owns them.
            pub(super) struct Api {
                /// Retains every function pointer in the table.
                _library: Library,

                /// Bootstrap functions that resolve entry points and interpret error codes.
                bootstrap: BootstrapApi,

                $(
                    #[doc = $description]
                    $field: $signature,
                )+
            }

            impl Api {
                /// Loads the canonical CUDA driver library and resolves the exact API table required by this module.
                ///
                /// # Errors
                ///
                /// Returns an error if the driver cannot be loaded or initialized, its version is insufficient, or a
                /// required entry point is absent.
                pub(super) fn load(required_driver_version: i32) -> Result<Self, Error> {
                    let library = load_library()?;
                    let initialize = unsafe { load_bootstrap_symbol::<CuInit>(&library, b"cuInit\0")? };
                    let driver_get_version =
                        unsafe { load_bootstrap_symbol::<CuDriverGetVersion>(&library, b"cuDriverGetVersion\0")? };
                    let bootstrap = BootstrapApi {
                        get_proc_address: unsafe { load_bootstrap_symbol(&library, b"cuGetProcAddress_v2\0")? },
                        get_error_name: unsafe { load_bootstrap_symbol(&library, b"cuGetErrorName\0")? },
                        get_error_string: unsafe { load_bootstrap_symbol(&library, b"cuGetErrorString\0")? },
                    };

                    bootstrap.check(unsafe { initialize(0) }, "cuInit")?;
                    let mut driver_version = 0;
                    bootstrap.check(unsafe { driver_get_version(&mut driver_version) }, "cuDriverGetVersion")?;
                    validate_driver_version(required_driver_version, driver_version)?;

                    Self::from_bootstrap(library, bootstrap)
                }

                /// Resolves all required functions for the CUDA ABI represented by the typedefs.
                fn from_bootstrap(library: Library, bootstrap: BootstrapApi) -> Result<Self, Error> {
                    Ok(Self {
                        $(
                            // SAFETY: Each declared symbol and typedef describes the same entry point at CUDA 12.0.
                            $field: unsafe { bootstrap.resolve($name)? },
                        )+
                        bootstrap,
                        _library: library,
                    })
                }

                $(
                    #[doc = $description]
                    pub(super) fn $field(&self) -> $signature { self.$field }
                )+

                /// Converts a result code using this driver's diagnostic functions.
                pub(super) fn check(&self, code: i32, operation: &str) -> Result<(), Error> {
                    self.bootstrap.check(code, operation)
                }
            }
        };
    }

    driver_api! {
        /// Queries a numeric device attribute.
        device_get_attribute: CuDeviceGetAttribute = "cuDeviceGetAttribute",
        /// Reads the context bound to the calling host thread.
        context_get_current: CuCtxGetCurrent = "cuCtxGetCurrent",
        /// Queries the process-unique identity of a context.
        context_get_id: CuCtxGetId = "cuCtxGetId",
        /// Queries the current context's device ordinal.
        context_get_device: CuCtxGetDevice = "cuCtxGetDevice",
        /// Changes the context bound to the calling host thread.
        context_set_current: CuCtxSetCurrent = "cuCtxSetCurrent",
        /// Waits for all preceding work in the current context.
        context_synchronize: CuCtxSynchronize = "cuCtxSynchronize",
        /// Queries the context owning a stream.
        stream_get_context: CuStreamGetCtx = "cuStreamGetCtx",
        /// Queries the process-unique stream identity.
        stream_get_id: CuStreamGetId = "cuStreamGetId",
        /// Creates a completion event.
        event_create: CuEventCreate = "cuEventCreate",
        /// Records an event on a stream.
        event_record: CuEventRecord = "cuEventRecord",
        /// Queries completion without blocking.
        event_query: CuEventQuery = "cuEventQuery",
        /// Releases an event.
        event_destroy: CuEventDestroy = "cuEventDestroy",
        /// Inspects stream capture without changing its state.
        stream_is_capturing: CuStreamIsCapturing = "cuStreamIsCapturing",
        /// Queries a loaded function's resource requirements.
        function_get_attribute: CuFuncGetAttribute = "cuFuncGetAttribute",
        /// Configures a loaded function's resource allowance.
        function_set_attribute: CuFuncSetAttribute = "cuFuncSetAttribute",
        /// Loads a CUDA image with optional JIT settings.
        module_load_data_ex: CuModuleLoadDataEx = "cuModuleLoadDataEx",
        /// Releases a loaded module.
        module_unload: CuModuleUnload = "cuModuleUnload",
        /// Resolves a kernel symbol in a loaded module.
        module_get_function: CuModuleGetFunction = "cuModuleGetFunction",
        /// Enqueues a function with explicit dimensions and host argument storage.
        launch_kernel: CuLaunchKernel = "cuLaunchKernel",
    }

    /// Bootstrap entry points resolved directly from the canonical CUDA driver library.
    struct BootstrapApi {
        /// Version-aware driver symbol resolver.
        get_proc_address: CuGetProcAddressV2,

        /// Driver error-name lookup.
        get_error_name: CuGetErrorName,

        /// Driver error-description lookup.
        get_error_string: CuGetErrorString,
    }

    impl BootstrapApi {
        /// Resolves `name` for the exact CUDA version represented by the requested function-pointer type.
        ///
        /// # Safety
        ///
        /// If `name` resolves, `T` must be its exact function-pointer type at [`ENTRY_POINT_ABI_VERSION`], and the
        /// driver library must remain loaded while the returned pointer is used. CUDA exposes untyped symbols, so this
        /// unchecked correspondence is necessary to construct the typed table.
        unsafe fn resolve<T: Copy>(&self, name: &str) -> Result<T, Error> {
            if size_of::<T>() != size_of::<*mut c_void>() {
                return Err(Error::internal(format!(
                    "CUDA entry point `{name}` has an unsupported function-pointer representation",
                )));
            }
            let name =
                CString::new(name).map_err(|_| Error::internal("CUDA entry point name must not contain a NUL byte"))?;
            let mut function = std::ptr::null_mut();
            let mut symbol_status = 0;
            self.check(
                unsafe {
                    (self.get_proc_address)(
                        name.as_ptr(),
                        &mut function,
                        ENTRY_POINT_ABI_VERSION,
                        GET_PROC_ADDRESS_DEFAULT,
                        &mut symbol_status,
                    )
                },
                "cuGetProcAddress_v2",
            )?;
            if symbol_status != 0 || function.is_null() {
                return Err(Error::unavailable(format!(
                    "CUDA driver could not resolve required entry point `{}` at API version {}: {}",
                    name.to_string_lossy(),
                    CudaVersion::display_encoded(ENTRY_POINT_ABI_VERSION),
                    proc_address_status_description(symbol_status),
                )));
            }
            Ok(unsafe { std::mem::transmute_copy(&function) })
        }

        /// Converts a CUDA result code into the module's structured error representation.
        fn check(&self, code: i32, operation: &str) -> Result<(), Error> {
            if code == SUCCESS {
                return Ok(());
            }
            Err(driver_error(code, operation, self.get_error_name, self.get_error_string))
        }
    }

    /// Describes a `CUdriverProcAddressQueryResult` value without exposing the raw enum.
    fn proc_address_status_description(status: i32) -> String {
        match status {
            0 => "the driver returned a null pointer despite reporting success".to_string(),
            1 => "the symbol was not found".to_string(),
            2 => "the requested API version is insufficient for the symbol".to_string(),
            _ => format!("the driver reported unknown query status {status}"),
        }
    }

    /// Loads one bootstrap entry point directly from `library`.
    ///
    /// # Safety
    ///
    /// `T` must match the exported function signature named by `name`. The caller must retain `library` for every
    /// use of the returned pointer. These bootstrap functions are needed before CUDA's typed version lookup exists.
    unsafe fn load_bootstrap_symbol<T: Copy>(library: &Library, name: &'static [u8]) -> Result<T, Error> {
        unsafe { library.get::<T>(name) }.map(|symbol| *symbol).map_err(|error| {
            let name = String::from_utf8_lossy(name).trim_end_matches('\0').to_string();
            Error::unavailable(format!("failed to resolve CUDA driver bootstrap entry point `{name}`: {error}"))
        })
    }

    /// Constructs a structured CUDA driver error using the driver's diagnostic entry points.
    fn driver_error(
        code: i32,
        operation: &str,
        get_error_name: CuGetErrorName,
        get_error_string: CuGetErrorString,
    ) -> Error {
        let mut name = std::ptr::null();
        let name_status = unsafe { get_error_name(code, &mut name) };
        let name = if name_status == SUCCESS && !name.is_null() {
            unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned()
        } else {
            "CUDA_ERROR_UNKNOWN".to_string()
        };
        let mut message = std::ptr::null();
        let message_status = unsafe { get_error_string(code, &mut message) };
        let message = if message_status == SUCCESS && !message.is_null() {
            unsafe { CStr::from_ptr(message) }.to_string_lossy().into_owned()
        } else {
            "unknown CUDA driver error".to_string()
        };
        Error::driver(operation, code, name, message)
    }

    /// Requires the loaded driver to support the CUDA version requested by the framework integration.
    fn validate_driver_version(required: i32, loaded: i32) -> Result<(), Error> {
        if loaded < required {
            return Err(Error::unavailable(format!(
                "the integration requires CUDA {}, but the loaded CUDA driver supports CUDA {}",
                CudaVersion::display_encoded(required),
                CudaVersion::display_encoded(loaded),
            )));
        }
        Ok(())
    }

    /// Returns canonical CUDA driver library names for the current platform.
    #[cfg(target_os = "linux")]
    fn library_candidates() -> &'static [&'static str] {
        &["libcuda.so.1"]
    }

    /// Returns canonical CUDA driver library names for the current platform.
    #[cfg(target_os = "windows")]
    fn library_candidates() -> &'static [&'static str] {
        &["nvcuda.dll"]
    }

    /// Returns canonical CUDA driver library names for the current platform.
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    fn library_candidates() -> &'static [&'static str] {
        &[]
    }

    /// Loads the canonical CUDA driver library for the current platform.
    fn load_library() -> Result<Library, Error> {
        let candidates = library_candidates();
        if candidates.is_empty() {
            return Err(Error::unavailable(format!(
                "the CUDA driver API is unavailable on `{}`",
                std::env::consts::OS,
            )));
        }
        let mut errors = Vec::new();
        for candidate in candidates {
            match unsafe { Library::new(*candidate) } {
                Ok(library) => return Ok(library),
                Err(error) => errors.push(format!("`{candidate}`: {error}")),
            }
        }
        Err(Error::unavailable(format!("failed to load the canonical CUDA driver library; {}", errors.join("; "),)))
    }

    #[cfg(test)]
    pub(super) mod tests {
        use std::cell::RefCell;

        use pretty_assertions::assert_eq;

        use super::*;

        /// Builds the adapter through the normal symbol resolver, using a table of deterministic test functions.
        pub(crate) fn stub_api(
            get_proc_address: CuGetProcAddressV2,
            get_error_name: CuGetErrorName,
            get_error_string: CuGetErrorString,
        ) -> Api {
            #[cfg(unix)]
            let library = libloading::os::unix::Library::this().into();
            #[cfg(windows)]
            let library = libloading::os::windows::Library::this().unwrap().into();
            Api::from_bootstrap(library, BootstrapApi { get_proc_address, get_error_name, get_error_string }).unwrap()
        }

        /// Resolver outputs and recorded calls isolated to the current test thread.
        #[derive(Default)]
        struct TestBootstrapState {
            /// CUDA return code from symbol resolution.
            result: i32,

            /// Symbol query status returned independently from the CUDA result.
            symbol_status: i32,

            /// Whether a successful resolver lookup returns a null address.
            null_function: bool,

            /// Names, ABI versions, and flags supplied to the resolver.
            queries: Vec<(String, i32, u64)>,

            /// Error diagnostic result code and whether returned strings are null.
            diagnostic_result: i32,

            /// Whether error lookups return null despite reporting success.
            null_diagnostics: bool,
        }

        thread_local! {
            /// Bootstrap functions execute synchronously on the same thread as their tests.
            static STATE: RefCell<TestBootstrapState> = RefCell::new(TestBootstrapState::default());
        }

        /// Constructs the real bootstrap adapter with deterministic C functions.
        fn test_bootstrap() -> BootstrapApi {
            STATE.with_borrow_mut(|state| *state = TestBootstrapState::default());
            BootstrapApi { get_proc_address, get_error_name, get_error_string }
        }

        /// Resolved function with a distinctive return value to verify the pointer is callable.
        unsafe extern "C" fn initialize(flags: u32) -> i32 {
            100 + flags as i32
        }

        /// Records the requested exact symbol spelling, ABI version, and stream semantics.
        unsafe extern "C" fn get_proc_address(
            symbol: *const c_char,
            function: *mut *mut c_void,
            cuda_version: i32,
            flags: u64,
            symbol_status: *mut i32,
        ) -> i32 {
            STATE.with_borrow_mut(|state| unsafe {
                state.queries.push((CStr::from_ptr(symbol).to_string_lossy().into_owned(), cuda_version, flags));
                *symbol_status = state.symbol_status;
                *function = if state.null_function { std::ptr::null_mut() } else { initialize as *mut c_void };
                state.result
            })
        }

        /// Returns a stable CUDA error name or an injected failure/null output.
        unsafe extern "C" fn get_error_name(_error: i32, name: *mut *const c_char) -> i32 {
            STATE.with_borrow(|state| unsafe {
                *name = if state.null_diagnostics { std::ptr::null() } else { c"CUDA_ERROR_TEST".as_ptr() };
                state.diagnostic_result
            })
        }

        /// Returns a stable CUDA diagnostic or an injected failure/null output.
        unsafe extern "C" fn get_error_string(_error: i32, message: *mut *const c_char) -> i32 {
            STATE.with_borrow(|state| unsafe {
                *message = if state.null_diagnostics { std::ptr::null() } else { c"injected test failure".as_ptr() };
                state.diagnostic_result
            })
        }

        #[test]
        fn test_bootstrap_api_resolve() {
            let bootstrap = test_bootstrap();
            let function = unsafe { bootstrap.resolve::<CuInit>("cuInit") }.unwrap();
            assert_eq!(unsafe { function(7) }, 107);
            assert_eq!(STATE.with_borrow(|state| state.queries.clone()), [("cuInit".to_string(), 12_000, 0)]);
        }

        #[test]
        fn test_bootstrap_api_resolve_invalid_name() {
            let bootstrap = test_bootstrap();
            assert!(matches!(
                unsafe { bootstrap.resolve::<CuInit>("cuInit\0suffix") },
                Err(Error::Internal { message, .. })
                    if message == "CUDA entry point name must not contain a NUL byte",
            ));
            assert_eq!(STATE.with_borrow(|state| state.queries.len()), 0);
        }

        #[test]
        fn test_bootstrap_api_resolve_query_status() {
            let bootstrap = test_bootstrap();
            STATE.with_borrow_mut(|state| state.symbol_status = 1);
            assert!(matches!(
                unsafe { bootstrap.resolve::<CuInit>("cuInit") },
                Err(Error::Unavailable { message, .. })
                    if message ==
                        "CUDA driver could not resolve required entry point `cuInit` at API version 12.0: the symbol \
                         was not found",
            ));
            STATE.with_borrow_mut(|state| state.symbol_status = 2);
            assert!(matches!(
                unsafe { bootstrap.resolve::<CuInit>("cuInit") },
                Err(Error::Unavailable { message, .. })
                    if message ==
                        "CUDA driver could not resolve required entry point `cuInit` at API version 12.0: the \
                         requested API version is insufficient for the symbol",
            ));
            STATE.with_borrow_mut(|state| state.symbol_status = 42);
            assert!(matches!(
                unsafe { bootstrap.resolve::<CuInit>("cuInit") },
                Err(Error::Unavailable { message, .. })
                    if message ==
                        "CUDA driver could not resolve required entry point `cuInit` at API version 12.0: the driver \
                         reported unknown query status 42",
            ));
        }

        #[test]
        fn test_bootstrap_api_resolve_null_function() {
            let bootstrap = test_bootstrap();
            STATE.with_borrow_mut(|state| state.null_function = true);
            assert!(matches!(
                unsafe { bootstrap.resolve::<CuInit>("cuInit") },
                Err(Error::Unavailable { message, .. })
                    if message ==
                        "CUDA driver could not resolve required entry point `cuInit` at API version 12.0: the driver \
                         returned a null pointer despite reporting success",
            ));
        }

        #[test]
        fn test_bootstrap_api_resolve_driver_failure() {
            let bootstrap = test_bootstrap();
            STATE.with_borrow_mut(|state| state.result = 701);
            assert!(matches!(
                unsafe { bootstrap.resolve::<CuInit>("cuInit") },
                Err(Error::Driver { operation, code: 701, name, message, .. })
                    if operation == "cuGetProcAddress_v2"
                        && name == "CUDA_ERROR_TEST"
                        && message == "injected test failure",
            ));
        }

        #[test]
        fn test_bootstrap_api_check() {
            let bootstrap = test_bootstrap();
            assert_eq!(bootstrap.check(SUCCESS, "cuInit"), Ok(()));
            assert!(matches!(
                bootstrap.check(701, "cuInit"),
                Err(Error::Driver { operation, code: 701, name, message, .. })
                    if operation == "cuInit"
                        && name == "CUDA_ERROR_TEST"
                        && message == "injected test failure",
            ));
        }

        #[test]
        fn test_driver_error() {
            let bootstrap = test_bootstrap();
            let error = driver_error(701, "cuInit", bootstrap.get_error_name, bootstrap.get_error_string);
            assert!(matches!(
                error,
                Error::Driver { operation, code: 701, name, message, .. }
                    if operation == "cuInit"
                        && name == "CUDA_ERROR_TEST"
                        && message == "injected test failure",
            ));
        }

        #[test]
        fn test_driver_error_diagnostic_failures() {
            let bootstrap = test_bootstrap();
            STATE.with_borrow_mut(|state| state.diagnostic_result = 1);
            let error = driver_error(701, "cuInit", bootstrap.get_error_name, bootstrap.get_error_string);
            assert!(matches!(
                error,
                Error::Driver { operation, code: 701, name, message, .. }
                    if operation == "cuInit"
                        && name == "CUDA_ERROR_UNKNOWN"
                        && message == "unknown CUDA driver error",
            ));
            STATE.with_borrow_mut(|state| {
                state.diagnostic_result = 0;
                state.null_diagnostics = true;
            });
            let error = driver_error(702, "cuInit", bootstrap.get_error_name, bootstrap.get_error_string);
            assert!(matches!(
                error,
                Error::Driver { operation, code: 702, name, message, .. }
                    if operation == "cuInit"
                        && name == "CUDA_ERROR_UNKNOWN"
                        && message == "unknown CUDA driver error",
            ));
        }

        #[test]
        fn test_validate_driver_version() {
            assert_eq!(validate_driver_version(12_090, 12_090), Ok(()));
            assert_eq!(validate_driver_version(12_090, 13_000), Ok(()));
            assert!(matches!(
                validate_driver_version(13_000, 12_090),
                Err(Error::Unavailable { message, .. })
                    if message == "the integration requires CUDA 13.0, but the loaded CUDA driver supports CUDA 12.9",
            ));
        }

        #[test]
        fn test_library_candidates() {
            #[cfg(target_os = "linux")]
            assert_eq!(library_candidates(), ["libcuda.so.1"]);
            #[cfg(target_os = "windows")]
            assert_eq!(library_candidates(), ["nvcuda.dll"]);
            #[cfg(not(any(target_os = "linux", target_os = "windows")))]
            assert!(library_candidates().is_empty());
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    //! Shared immutable fixtures for owner-module tests.

    use std::sync::Mutex;

    use crate::{
        CudaArtifactFormat, CudaKernelAbi, CudaKernelArtifact, CudaKernelLaunchDimensions, CudaKernelParameterType,
    };

    /// Serializes tests that drain process-wide cleanup errors while allowing other tests to record failures.
    pub(crate) static CLEANUP_ERROR_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Creates an artifact with the standard test symbol, resources, and supplied cubin image and ABI.
    pub(crate) fn test_artifact_with_bytes(
        bytes: Vec<u8>,
        parameters: Vec<CudaKernelParameterType>,
    ) -> CudaKernelArtifact {
        CudaKernelArtifact::new(
            CudaArtifactFormat::Cubin,
            bytes,
            "test_kernel",
            "sm_100",
            CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 128).unwrap(),
            CudaKernelAbi::new("ryft.test", 1, parameters).unwrap(),
        )
        .unwrap()
    }

    /// Creates the standard synthetic cubin artifact with the supplied flattened parameters.
    pub(crate) fn test_artifact(parameters: Vec<CudaKernelParameterType>) -> CudaKernelArtifact {
        test_artifact_with_bytes(test_cubin(100, &[1, 2, 3]), parameters)
    }

    /// Creates a synthetic CUDA ELF64 image with the supplied `payload`. Its ABI v7 header records `architecture`
    /// in the low byte of `e_flags` and uses NVIDIA CUDA machine number 190.
    pub(crate) fn test_cubin(architecture: u32, payload: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0u8; 64];
        bytes[..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
        bytes[4] = 2;
        bytes[5] = 1;
        bytes[6] = 1;
        bytes[7] = 51;
        bytes[8] = 7;
        bytes[16..18].copy_from_slice(&2u16.to_le_bytes());
        bytes[18..20].copy_from_slice(&190u16.to_le_bytes());
        bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
        bytes[48..52].copy_from_slice(&(architecture & 0xff).to_le_bytes());
        bytes[52..54].copy_from_slice(&64u16.to_le_bytes());
        bytes.extend_from_slice(payload);
        bytes
    }
}
