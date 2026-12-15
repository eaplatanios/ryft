//! Runtime bindings for the [NCCL 2](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api.html) and
//! [cuBLAS 13](https://docs.nvidia.com/cuda/cublas/) operations used by the two-rank provider.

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
    // Each field names the Rust accessor, its function pointer type and the symbol to resolve in the library.
    ($table:ident, $library:literal, $($field:ident: $signature:ty = $name:literal),+ $(,)?) => {
        /// Loaded entry points of one vendor library, retained through the last possible asynchronous use.
        pub(super) struct $table {
            _library: Library,
            $($field: $signature,)+
        }

        impl $table {
            $(
                #[doc = concat!("Returns the `", $name, "` entry point.")]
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
    version: unsafe extern "C" fn(*mut i32) -> i32 = "ncclGetVersion",
    initialize: unsafe extern "C" fn(*mut *mut NcclComm, i32, *const i32) -> i32 = "ncclCommInitAll",
    start: unsafe extern "C" fn() -> i32 = "ncclGroupStart",
    gather: unsafe extern "C" fn(
        *const c_void, *mut c_void, usize, i32, *mut NcclComm, *mut CUstream_st,
    ) -> i32 = "ncclAllGather",
    end: unsafe extern "C" fn() -> i32 = "ncclGroupEnd",
    status: unsafe extern "C" fn(*mut NcclComm, *mut i32) -> i32 = "ncclCommGetAsyncError",
    destroy: unsafe extern "C" fn(*mut NcclComm) -> i32 = "ncclCommDestroy",
}

library! {
    Cublas, "libcublas.so.13",
    create: unsafe extern "C" fn(*mut *mut CublasContext) -> i32 = "cublasCreate_v2",
    set_stream: unsafe extern "C" fn(*mut CublasContext, *mut CUstream_st) -> i32 = "cublasSetStream_v2",
    multiply: unsafe extern "C" fn(
        *mut CublasContext, i32, i32, i32, i32, i32, *const c_void, *const c_void, i32, i32,
        *const c_void, i32, i32, *const c_void, *mut c_void, i32, i32, i32, i32,
    ) -> i32 = "cublasGemmEx",
    destroy: unsafe extern "C" fn(*mut CublasContext) -> i32 = "cublasDestroy_v2",
}
