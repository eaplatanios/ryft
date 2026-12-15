//! Runtime bindings for the [NCCL 2](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api.html) and
//! [cuBLAS 13](https://docs.nvidia.com/cuda/cublas/) operations used by the two-rank provider.
//!
//! The vendor libraries own the layouts of both opaque types. In each Rust declaration, `_data` occupies no storage
//! and `_marker` prevents automatic implementations of `Send`, `Sync` and `Unpin`.

use std::ffi::c_void;
use std::marker::{PhantomData, PhantomPinned};

use libloading::Library;

use crate::Error;
use crate::ffi::CUstream_st;

// We represent opaque C types as structs with a particular structure that is following the convention
// suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
#[repr(C)]
pub(super) struct NcclComm {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

// We represent opaque C types as structs with a particular structure that is following the convention
// suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
#[repr(C)]
pub(super) struct CublasContext {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Declares each vendor symbol alongside its C signature. All function pointers stay private to the provider.
macro_rules! library {
    // Each symbol supplies the documentation and signature for both the field and its accessor.
    ($table:ident, $library:literal,
        $(#[doc = $description:literal] $field:ident: $signature:ty = $name:literal),+ $(,)?
    ) => {
        /// Loaded entry points of one vendor library, retained through the last possible asynchronous use.
        pub(super) struct $table {
            /// Keeps the library loaded for the lifetime of its function pointers.
            _library: Library,

            $(
                #[doc = $description]
                $field: $signature,
            )+
        }

        impl $table {
            $(
                #[doc = $description]
                pub(super) fn $field(&self) -> $signature {
                    self.$field
                }
            )+

            /// Loads all required symbols before either rank acquires device resources.
            pub(super) fn load() -> Result<Self, Error> {
                // SAFETY: Load only the specified vendor ABI from the process's trusted library search path.
                let library = unsafe { Library::new($library) }
                    .map_err(|error| Error::unavailable(format!("failed to load {}: {error}", $library)))?;

                Ok(Self {
                    $(
                        // SAFETY: The signatures below match the vendor headers. The table retains the library.
                        $field: *unsafe { library.get::<$signature>($name.as_bytes()) }
                            .map_err(|error| Error::unavailable(format!("failed to resolve {}: {error}", $name)))?,
                    )+
                    _library: library,
                })
            }
        }
    };
}

library! {
    Nccl, "libnccl.so.2",

    /// Queries the loaded NCCL version to check support for `BF16` inputs.
    version: unsafe extern "C" fn(*mut i32) -> i32 = "ncclGetVersion",

    /// Creates one communicator per device in the supplied rank order.
    initialize: unsafe extern "C" fn(*mut *mut NcclComm, i32, *const i32) -> i32 = "ncclCommInitAll",

    /// Opens a group so one host thread can submit work for both ranks.
    start: unsafe extern "C" fn() -> i32 = "ncclGroupStart",

    /// Gathers equally sized contributions from all ranks into the receive buffer in rank order.
    gather: unsafe extern "C" fn(
        *const c_void, *mut c_void, usize, i32, *mut NcclComm, *mut CUstream_st,
    ) -> i32 = "ncclAllGather",

    /// Closes the group and submits its operations to the participating streams.
    end: unsafe extern "C" fn() -> i32 = "ncclGroupEnd",

    /// Queries the communicator for asynchronous failures while the collective is in flight.
    status: unsafe extern "C" fn(*mut NcclComm, *mut i32) -> i32 = "ncclCommGetAsyncError",

    /// Releases one rank's communicator after both ranks have finished.
    destroy: unsafe extern "C" fn(*mut NcclComm) -> i32 = "ncclCommDestroy",
}

library! {
    Cublas, "libcublas.so.13",

    /// Creates a cuBLAS handle in the current CUDA context.
    create: unsafe extern "C" fn(*mut *mut CublasContext) -> i32 = "cublasCreate_v2",

    /// Binds the handle to the stream that will execute both matrix products.
    set_stream: unsafe extern "C" fn(*mut CublasContext, *mut CUstream_st) -> i32 = "cublasSetStream_v2",

    /// Computes a matrix product with explicit input, output and accumulation types.
    multiply: unsafe extern "C" fn(
        *mut CublasContext, i32, i32, i32, i32, i32, *const c_void, *const c_void, i32, i32,
        *const c_void, i32, i32, *const c_void, *mut c_void, i32, i32, i32, i32,
    ) -> i32 = "cublasGemmEx",

    /// Releases the cuBLAS handle before its compute stream is destroyed.
    destroy: unsafe extern "C" fn(*mut CublasContext) -> i32 = "cublasDestroy_v2",
}
