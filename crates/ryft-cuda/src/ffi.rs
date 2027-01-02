//! Raw CUDA Driver API bindings and version-aware dynamic loading.
//!
//! Signatures follow the [CUDA 12.0 Driver API](https://docs.nvidia.com/cuda/archive/12.0.1/cuda-driver-api/).
//! The optional [multicast API] uses CUDA 12.3 signatures. Standalone devices use the CUDA 11.0 signature of
//! `cuCtxCreate`. Each table retains its ABI even on newer drivers.
//!
//! [multicast API]: https://docs.nvidia.com/cuda/archive/12.3.0/cuda-driver-api/group__CUDA__MULTICAST.html

use std::ffi::{CStr, CString, c_char, c_void};
use std::marker::{PhantomData, PhantomPinned};
use std::sync::OnceLock;

use libloading::Library;

use crate::{CudaVersion, Error};

// We represent opaque C types as structs with a particular structure that is following the convention
// suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
#[repr(C)]
pub(crate) struct CUctx_st {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

// We represent opaque C types as structs with a particular structure that is following the convention
// suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
#[repr(C)]
pub(crate) struct CUmod_st {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

// We represent opaque C types as structs with a particular structure that is following the convention
// suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
#[repr(C)]
pub(crate) struct CUfunc_st {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

// We represent opaque C types as structs with a particular structure that is following the convention
// suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
#[repr(C)]
pub(crate) struct CUstream_st {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

// We represent opaque C types as structs with a particular structure that is following the convention
// suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
#[repr(C)]
pub(crate) struct CUevent_st {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

// We represent opaque C types as structs with a particular structure that is following the convention
// suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
#[repr(C)]
pub(crate) struct CUgraph_st {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

// We represent opaque C types as structs with a particular structure that is following the convention
// suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
#[repr(C)]
pub(crate) struct CUgraphExec_st {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

// We represent opaque C types as structs with a particular structure that is following the convention
// suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
#[repr(C)]
pub(crate) struct CUgraphNode_st {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// `CUDA_SUCCESS` from the CUDA Driver API result enumeration.
pub(crate) const SUCCESS: i32 = 0;

/// CUDA API version for ordinary driver functions.
///
/// This must remain tied to the typedefs rather than to the version reported by the loaded driver.
pub(crate) const ENTRY_POINT_ABI_VERSION: i32 = 12_000;

/// CUDA 11.0 selects the three-argument `cuCtxCreate_v2`, before the addition of execution affinity parameters.
#[cfg(feature = "ptx")]
const DEVICE_ABI_VERSION: i32 = 11_000;

/// CUDA API version for the optional multicast functions, including the original five-argument bind by address.
#[cfg(feature = "cutile")]
pub(crate) const MULTICAST_ABI_VERSION: i32 = 12_030;

/// `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK` from `CUdevice_attribute`.
pub(crate) const DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: i32 = 8;

/// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR` from the CUDA Driver API `CUdevice_attribute` enumeration.
pub(crate) const DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;

/// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR` from the CUDA Driver API `CUdevice_attribute` enumeration.
pub(crate) const DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;

/// `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN` from `CUdevice_attribute`.
pub(crate) const DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: i32 = 97;

/// `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` from `CUdevice_attribute`.
#[cfg(feature = "cutile")]
pub(crate) const DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: i32 = 102;

/// `CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED` from `CUdevice_attribute`.
#[cfg(feature = "cutile")]
pub(crate) const DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED: i32 = 132;

/// `CU_MULTICAST_GRANULARITY_MINIMUM` requests the required alignment for a multicast object and its members.
#[cfg(feature = "cutile")]
pub(crate) const MULTICAST_GRANULARITY_MINIMUM: u32 = 0;

/// `CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK` from `CUfunction_attribute`.
pub(crate) const FUNCTION_ATTRIBUTE_MAX_THREADS_PER_BLOCK: i32 = 0;

/// `CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES` from `CUfunction_attribute`.
pub(crate) const FUNCTION_ATTRIBUTE_SHARED_SIZE_BYTES: i32 = 1;

/// `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` from `CUfunction_attribute`.
pub(crate) const FUNCTION_ATTRIBUTE_LOCAL_SIZE_BYTES: i32 = 3;

/// `CU_FUNC_ATTRIBUTE_NUM_REGS` from `CUfunction_attribute`.
pub(crate) const FUNCTION_ATTRIBUTE_NUM_REGS: i32 = 4;

/// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` from `CUfunction_attribute`.
pub(crate) const FUNCTION_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;

/// `CU_FUNC_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET` from `CUfunction_attribute`.
pub(crate) const FUNCTION_ATTRIBUTE_CLUSTER_SIZE_MUST_BE_SET: i32 = 10;

/// `CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH` from `CUfunction_attribute`.
pub(crate) const FUNCTION_ATTRIBUTE_REQUIRED_CLUSTER_WIDTH: i32 = 11;

/// `CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT` from `CUfunction_attribute`.
pub(crate) const FUNCTION_ATTRIBUTE_REQUIRED_CLUSTER_HEIGHT: i32 = 12;

/// `CU_FUNC_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH` from `CUfunction_attribute`.
pub(crate) const FUNCTION_ATTRIBUTE_REQUIRED_CLUSTER_DEPTH: i32 = 13;

/// `CU_STREAM_CAPTURE_STATUS_NONE` from `CUstreamCaptureStatus`.
pub(crate) const STREAM_CAPTURE_STATUS_NONE: i32 = 0;

/// Restrict unsafe operations on the capturing thread until it ends capture.
pub(crate) const STREAM_CAPTURE_MODE_THREAD_LOCAL: i32 = 1;

/// CUDA device memory, excluding host and array storage.
pub(crate) const MEMORY_TYPE_DEVICE: u32 = 2;

/// `CU_MEM_ALLOCATION_TYPE_PINNED` for physical memory local to the specified location.
pub(crate) const MEMORY_ALLOCATION_TYPE_PINNED: u32 = 1;

/// `CU_MEM_LOCATION_TYPE_DEVICE` identifies a device by its ordinal.
pub(crate) const MEMORY_LOCATION_TYPE_DEVICE: u32 = 1;

/// `CU_MEM_ALLOC_GRANULARITY_MINIMUM` requests the minimum physical allocation and mapping alignment.
#[cfg(feature = "cutile")]
pub(crate) const MEMORY_ALLOCATION_GRANULARITY_MINIMUM: u32 = 0;

/// `CU_MEM_ACCESS_FLAGS_PROT_READ` grants read-only access at one location.
#[cfg(feature = "cutile")]
pub(crate) const MEMORY_ACCESS_READ: u32 = 1;

/// `CU_MEM_ACCESS_FLAGS_PROT_READWRITE` grants read and write access at one location.
#[cfg(feature = "cutile")]
pub(crate) const MEMORY_ACCESS_READ_WRITE: u32 = 3;

/// Context that allocated a device address.
pub(crate) const POINTER_ATTRIBUTE_CONTEXT: i32 = 1;

/// Memory type of a CUDA allocation.
pub(crate) const POINTER_ATTRIBUTE_MEMORY_TYPE: i32 = 2;

/// Process-unique identity of an allocation, independent of address reuse.
pub(crate) const POINTER_ATTRIBUTE_BUFFER_ID: i32 = 7;

/// Whether an allocation can migrate between host and device.
pub(crate) const POINTER_ATTRIBUTE_IS_MANAGED: i32 = 8;

/// Ordinal of the device that owns a CUDA allocation.
pub(crate) const POINTER_ATTRIBUTE_DEVICE_ORDINAL: i32 = 9;

/// `CU_EVENT_DISABLE_TIMING` for events that observe completion only.
pub(crate) const EVENT_DISABLE_TIMING: u32 = 2;

/// `CUDA_ERROR_NOT_READY` from a non-blocking event query.
pub(crate) const NOT_READY: i32 = 600;

/// `CUDA_ERROR_NOT_SUPPORTED` when a device cannot provide an optional operation.
pub(crate) const NOT_SUPPORTED: i32 = 801;

/// Signature of `cuDeviceGetAttribute` at the selected CUDA ABI version.
pub(crate) type CuDeviceGetAttribute = unsafe extern "C" fn(value: *mut i32, attribute: i32, device: i32) -> i32;

/// Signature of `cuDeviceCanAccessPeer` for checking a directed peer mapping.
#[cfg(feature = "collectives")]
pub(crate) type CuDeviceCanAccessPeer = unsafe extern "C" fn(accessible: *mut i32, device: i32, peer: i32) -> i32;

/// Signature of `cuCtxGetCurrent` at the selected CUDA ABI version.
pub(crate) type CuCtxGetCurrent = unsafe extern "C" fn(context: *mut *mut CUctx_st) -> i32;

/// Signature of `cuCtxGetId` at the selected CUDA ABI version.
pub(crate) type CuCtxGetId = unsafe extern "C" fn(context: *mut CUctx_st, id: *mut u64) -> i32;

/// Signature of `cuCtxGetDevice` at the selected CUDA ABI version.
pub(crate) type CuCtxGetDevice = unsafe extern "C" fn(device: *mut i32) -> i32;

/// Signature of `cuCtxSetCurrent` at the selected CUDA ABI version.
pub(crate) type CuCtxSetCurrent = unsafe extern "C" fn(context: *mut CUctx_st) -> i32;

/// Signature of `cuCtxSynchronize` at the selected CUDA ABI version.
pub(crate) type CuCtxSynchronize = unsafe extern "C" fn() -> i32;

/// Signature of `cuStreamGetCtx` at the selected CUDA ABI version.
pub(crate) type CuStreamGetCtx = unsafe extern "C" fn(stream: *mut CUstream_st, context: *mut *mut CUctx_st) -> i32;

/// Signature of `cuStreamIsCapturing` at the selected CUDA ABI version.
pub(crate) type CuStreamIsCapturing = unsafe extern "C" fn(stream: *mut CUstream_st, status: *mut i32) -> i32;

/// Signature of `cuStreamGetId`, whose result distinguishes recycled stream handles.
pub(crate) type CuStreamGetId = unsafe extern "C" fn(stream: *mut CUstream_st, id: *mut u64) -> i32;

/// Signature of `cuEventCreate` at the selected CUDA ABI version.
pub(crate) type CuEventCreate = unsafe extern "C" fn(event: *mut *mut CUevent_st, flags: u32) -> i32;

/// Signature of `cuEventRecord` at the selected CUDA ABI version.
pub(crate) type CuEventRecord = unsafe extern "C" fn(event: *mut CUevent_st, stream: *mut CUstream_st) -> i32;

/// Signature of `cuEventQuery` at the selected CUDA ABI version.
pub(crate) type CuEventQuery = unsafe extern "C" fn(event: *mut CUevent_st) -> i32;

/// Signature of `cuEventDestroy` at the selected CUDA ABI version.
pub(crate) type CuEventDestroy = unsafe extern "C" fn(event: *mut CUevent_st) -> i32;

/// Signature of `cuMemAllocAsync` at the selected CUDA ABI version.
pub(crate) type CuMemAllocAsync =
    unsafe extern "C" fn(pointer: *mut u64, bytes: usize, stream: *mut CUstream_st) -> i32;

/// Signature of `cuMemcpyDtoDAsync` at the selected CUDA ABI version.
pub(crate) type CuMemcpyDtoDAsync =
    unsafe extern "C" fn(destination: u64, source: u64, bytes: usize, stream: *mut CUstream_st) -> i32;

/// Signature of `cuMemFreeAsync` at the selected CUDA ABI version.
pub(crate) type CuMemFreeAsync = unsafe extern "C" fn(pointer: u64, stream: *mut CUstream_st) -> i32;

/// Signature of `cuFuncGetAttribute` at the selected CUDA ABI version.
pub(crate) type CuFuncGetAttribute =
    unsafe extern "C" fn(value: *mut i32, attribute: i32, function: *mut CUfunc_st) -> i32;

/// Signature of `cuFuncSetAttribute` at the selected CUDA ABI version.
pub(crate) type CuFuncSetAttribute = unsafe extern "C" fn(function: *mut CUfunc_st, attribute: i32, value: i32) -> i32;

/// Signature of `cuModuleLoadDataEx` at the selected CUDA ABI version.
pub(crate) type CuModuleLoadDataEx = unsafe extern "C" fn(
    module: *mut *mut CUmod_st,
    image: *const c_void,
    option_count: u32,
    options: *mut u32,
    option_values: *mut *mut c_void,
) -> i32;

/// Signature of `cuModuleUnload` at the selected CUDA ABI version.
pub(crate) type CuModuleUnload = unsafe extern "C" fn(module: *mut CUmod_st) -> i32;

/// Signature of `cuModuleGetFunction` at the selected CUDA ABI version.
pub(crate) type CuModuleGetFunction =
    unsafe extern "C" fn(function: *mut *mut CUfunc_st, module: *mut CUmod_st, name: *const c_char) -> i32;

/// Signature of `cuLaunchKernel` at the selected CUDA ABI version.
pub(crate) type CuLaunchKernel = unsafe extern "C" fn(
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

/// Signature of `cuPointerGetAttributes` for 64-bit device pointers.
pub(crate) type CuPointerGetAttributes =
    unsafe extern "C" fn(count: u32, attributes: *mut i32, outputs: *mut *mut c_void, address: u64) -> i32;

/// Signature of `cuStreamBeginCapture` at the selected CUDA ABI version.
pub(crate) type CuStreamBeginCapture = unsafe extern "C" fn(stream: *mut CUstream_st, mode: i32) -> i32;

/// Signature of `cuStreamEndCapture` at the selected CUDA ABI version.
pub(crate) type CuStreamEndCapture = unsafe extern "C" fn(stream: *mut CUstream_st, graph: *mut *mut CUgraph_st) -> i32;

/// `CUtensorMap`, an opaque descriptor that only the driver can encode. `cuTensorMapEncodeTiled` and device code need
/// an alignment of 64 bytes. The CUDA 12 headers declare exactly that, while the CUDA 13 headers declare 128 bytes even
/// though the documented requirement of the function is still 64.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CudaTensorMapDescriptor(pub(crate) [u64; 16]);

/// Signature of `cuTensorMapEncodeTiled` at the selected CUDA ABI version.
pub(crate) type CuTensorMapEncodeTiled = unsafe extern "C" fn(
    map: *mut CudaTensorMapDescriptor,
    data_type: u32,
    rank: u32,
    address: *mut c_void,
    dimensions: *const u64,
    strides: *const u64,
    tile: *const u32,
    steps: *const u32,
    interleave: u32,
    swizzle: u32,
    l2_promotion: u32,
    out_of_bounds_fill: u32,
) -> i32;

/// `CUmemAllocationProp_v1` with the device location inlined. The final eight bytes hold the optional compression,
/// GPUDirect RDMA and usage flags and four reserved bytes. Ordinary allocations leave them all zero.
#[cfg(feature = "cutile")]
#[repr(C)]
#[derive(Default)]
pub(crate) struct CudaMemoryAllocationProperties {
    pub(crate) allocation_type: u32,
    pub(crate) handle_types: u32,
    pub(crate) location_type: u32,
    pub(crate) device: i32,
    pub(crate) windows_security_attributes: *mut c_void,
    pub(crate) allocation_flags: [u8; 8],
}

/// `CUmulticastObjectProp_v1` for an object confined to this process. Only the device count and size are set.
#[cfg(feature = "cutile")]
#[repr(C)]
#[derive(Default)]
pub(crate) struct CudaMulticastProperties {
    pub(crate) devices: u32,
    pub(crate) bytes: usize,
    pub(crate) handle_types: u64,
    pub(crate) flags: u64,
}

/// `CUmemAccessDesc_v1` with the device location inlined.
#[cfg(feature = "cutile")]
#[repr(C)]
pub(crate) struct CudaMemoryAccessDescriptor {
    pub(crate) location_type: u32,
    pub(crate) device: i32,
    pub(crate) flags: u32,
}

/// `CUDA_MEM_ALLOC_NODE_PARAMS_v1` with the fields of `CUmemPoolProps_v1` and its location inlined. CUDA 12.0 reserves
/// 64 bytes after the Windows security attributes. Later drivers use part of that space for additional pool properties,
/// all of which must be zero for this ABI.
#[repr(C)]
pub(crate) struct CudaMemoryAllocationNodeParameters {
    pub(crate) allocation_type: u32,
    pub(crate) handle_types: u32,
    pub(crate) location_type: u32,
    pub(crate) device: i32,
    pub(crate) windows_security_attributes: *mut c_void,
    pub(crate) reserved: [u8; 64],
    pub(crate) access_descriptors: *const c_void,
    pub(crate) access_descriptor_count: usize,
    pub(crate) bytes: usize,
    pub(crate) pointer: u64,
}

/// `CUDA_MEMCPY3D_v2`. Each endpoint starts with the byte offset, row, slice and mip level. A linear device copy leaves
/// the offsets, pitches, array handles and host pointers zeroed.
#[repr(C)]
#[derive(Default)]
pub(crate) struct CudaMemoryCopy {
    pub(crate) source_offsets: [usize; 4],
    pub(crate) source_memory_type: u32,
    pub(crate) source_host: *const c_void,
    pub(crate) source_device: u64,
    pub(crate) source_array: *mut c_void,
    pub(crate) reserved_source: *mut c_void,
    pub(crate) source_pitch: usize,
    pub(crate) source_height: usize,
    pub(crate) destination_offsets: [usize; 4],
    pub(crate) destination_memory_type: u32,
    pub(crate) destination_host: *mut c_void,
    pub(crate) destination_device: u64,
    pub(crate) destination_array: *mut c_void,
    pub(crate) reserved_destination: *mut c_void,
    pub(crate) destination_pitch: usize,
    pub(crate) destination_height: usize,
    pub(crate) width_in_bytes: usize,
    pub(crate) height: usize,
    pub(crate) depth: usize,
}

/// `CUDA_KERNEL_NODE_PARAMS_v2`. The driver ignores the library kernel and context when a function is supplied.
#[repr(C)]
#[derive(Default)]
pub(crate) struct CudaKernelNodeParameters {
    pub(crate) function: *mut CUfunc_st,
    pub(crate) grid: [u32; 3],
    pub(crate) block: [u32; 3],
    pub(crate) shared_memory_bytes: u32,
    pub(crate) parameters: *mut *mut c_void,
    pub(crate) extra: *mut *mut c_void,
    pub(crate) kernel: *mut c_void,
    pub(crate) context: *mut CUctx_st,
}

/// Signature of `cuGraphCreate` at the selected CUDA ABI version.
pub(crate) type CuGraphCreate = unsafe extern "C" fn(graph: *mut *mut CUgraph_st, flags: u32) -> i32;

/// Signature of `cuGraphAddMemAllocNode` at the selected CUDA ABI version.
pub(crate) type CuGraphAddMemAllocNode = unsafe extern "C" fn(
    node: *mut *mut CUgraphNode_st,
    graph: *mut CUgraph_st,
    dependencies: *const *mut CUgraphNode_st,
    count: usize,
    parameters: *mut CudaMemoryAllocationNodeParameters,
) -> i32;

/// Signature of `cuGraphAddMemcpyNode` at the selected CUDA ABI version.
pub(crate) type CuGraphAddMemcpyNode = unsafe extern "C" fn(
    node: *mut *mut CUgraphNode_st,
    graph: *mut CUgraph_st,
    dependencies: *const *mut CUgraphNode_st,
    count: usize,
    copy: *const CudaMemoryCopy,
    context: *mut CUctx_st,
) -> i32;

/// Signature of `cuGraphAddKernelNode` at the selected CUDA ABI version.
pub(crate) type CuGraphAddKernelNode = unsafe extern "C" fn(
    node: *mut *mut CUgraphNode_st,
    graph: *mut CUgraph_st,
    dependencies: *const *mut CUgraphNode_st,
    count: usize,
    parameters: *const CudaKernelNodeParameters,
) -> i32;

/// Signature of `cuGraphAddMemFreeNode` at the selected CUDA ABI version.
pub(crate) type CuGraphAddMemFreeNode = unsafe extern "C" fn(
    node: *mut *mut CUgraphNode_st,
    graph: *mut CUgraph_st,
    dependencies: *const *mut CUgraphNode_st,
    count: usize,
    pointer: u64,
) -> i32;

/// Signature of `cuGraphExecMemcpyNodeSetParams` at the selected CUDA ABI version.
pub(crate) type CuGraphExecMemcpyNodeSetParams = unsafe extern "C" fn(
    executable: *mut CUgraphExec_st,
    node: *mut CUgraphNode_st,
    copy: *const CudaMemoryCopy,
    context: *mut CUctx_st,
) -> i32;

/// Signature of `cuGraphExecKernelNodeSetParams` at the selected CUDA ABI version.
pub(crate) type CuGraphExecKernelNodeSetParams = unsafe extern "C" fn(
    executable: *mut CUgraphExec_st,
    node: *mut CUgraphNode_st,
    parameters: *const CudaKernelNodeParameters,
) -> i32;

/// Signature of `cuGraphGetNodes` at the selected CUDA ABI version.
pub(crate) type CuGraphGetNodes =
    unsafe extern "C" fn(graph: *mut CUgraph_st, nodes: *mut *mut CUgraphNode_st, count: *mut usize) -> i32;

/// The explicit three-argument `cuGraphInstantiateWithFlags` entry point avoids the older five-argument ABI.
pub(crate) type CuGraphInstantiateWithFlags =
    unsafe extern "C" fn(executable: *mut *mut CUgraphExec_st, graph: *mut CUgraph_st, flags: u64) -> i32;

/// Signature of `cuGraphUpload` at the selected CUDA ABI version.
pub(crate) type CuGraphUpload = unsafe extern "C" fn(executable: *mut CUgraphExec_st, stream: *mut CUstream_st) -> i32;

/// Signature of `cuGraphLaunch` at the selected CUDA ABI version.
pub(crate) type CuGraphLaunch = unsafe extern "C" fn(executable: *mut CUgraphExec_st, stream: *mut CUstream_st) -> i32;

/// Signature of `cuStreamSynchronize` at the selected CUDA ABI version.
pub(crate) type CuStreamSynchronize = unsafe extern "C" fn(stream: *mut CUstream_st) -> i32;

/// Signature of `cuGraphExecDestroy` at the selected CUDA ABI version.
pub(crate) type CuGraphExecDestroy = unsafe extern "C" fn(executable: *mut CUgraphExec_st) -> i32;

/// Signature of `cuGraphDestroy` at the selected CUDA ABI version.
pub(crate) type CuGraphDestroy = unsafe extern "C" fn(graph: *mut CUgraph_st) -> i32;

/// Signature of `cuGetErrorName` at the selected CUDA ABI version.
pub(crate) type CuGetErrorName = unsafe extern "C" fn(error: i32, name: *mut *const c_char) -> i32;

/// Signature of `cuGetErrorString` at the selected CUDA ABI version.
pub(crate) type CuGetErrorString = unsafe extern "C" fn(error: i32, message: *mut *const c_char) -> i32;

/// Declares typed CUDA driver tables and their version-pinned resolution from lists of entry points.
macro_rules! driver_api {
    // Resolve an optional group of functions on demand from the same library.
    (@optional $table:ident, $load:ident, $version:expr,
        $(#[doc = $description:literal] $field:ident: $signature:ty = $name:literal),+ $(,)?
    ) => {
        /// Additional CUDA functions. The owning [`Api`] keeps the driver loaded.
        pub(crate) struct $table {
            $(
                #[doc = $description]
                $field: $signature,
            )+
        }

        impl $table {
            $(
                #[doc = $description]
                pub(crate) fn $field(&self) -> $signature {
                    self.$field
                }
            )+
        }

        impl Api {
            /// Resolves a group of optional functions. Ordinary launches do not require these symbols.
            pub(crate) fn $load(&self) -> Result<$table, Error> {
                Ok($table {
                    $(
                        // SAFETY: Each signature matches this table's ABI. The caller retains the API and library.
                        $field: unsafe { self.bootstrap.resolve_version($name, $version)? },
                    )+
                })
            }
        }
    };

    // Generates `Api` fields, version-checked bootstrap loading, typed accessors, and status validation.
    ($(#[doc = $description:literal] $field:ident: $signature:ty = $name:literal),+ $(,)?) => {
        /// Loaded CUDA functions and the library that owns them.
        pub(crate) struct Api {
            /// Retains every function pointer in the table.
            _library: Library,

            /// Bootstrap functions that resolve entry points and interpret error codes.
            bootstrap: BootstrapApi,

            /// Only direct launches with a copy per section need graph node updates.
            section_graphs: OnceLock<Option<Box<(GraphApi, GraphNodeApi)>>>,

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
            pub(crate) fn load<E: From<Error>>(
                required_version: CudaVersion,
                library_error: impl FnOnce(Error) -> E,
            ) -> Result<Self, E> {
                let library = load_library().map_err(library_error)?;

                // SAFETY: `library` remains owned by `Self` through teardown and each bootstrap typedef matches the
                // canonical CUDA Driver API symbol of the same name.
                let initialize = unsafe { load_bootstrap_symbol::<CuInit>(&library, b"cuInit\0")? };

                // SAFETY: Same lifetime and signature guarantee as `cuInit` above.
                let driver_get_version =
                    unsafe { load_bootstrap_symbol::<CuDriverGetVersion>(&library, b"cuDriverGetVersion\0")? };

                // SAFETY: Same lifetime and signature guarantee as `cuInit` above.
                let get_error_name = unsafe { load_bootstrap_symbol::<CuGetErrorName>(&library, b"cuGetErrorName\0")? };

                // SAFETY: Same lifetime and signature guarantee as `cuInit` above.
                let get_error_string =
                    unsafe { load_bootstrap_symbol::<CuGetErrorString>(&library, b"cuGetErrorString\0")? };

                let bootstrap = initialize_driver(
                    required_version.encoded() as i32,
                    initialize,
                    driver_get_version,
                    get_error_name,
                    get_error_string,
                    // SAFETY: Same lifetime and signature guarantee as `cuInit` above.
                    || unsafe { load_bootstrap_symbol(&library, b"cuGetProcAddress_v2\0") },
                )?;

                Ok(Self::from_bootstrap(library, bootstrap)?)
            }

            /// Resolves all required functions for the CUDA ABI represented by the typedefs.
            fn from_bootstrap(library: Library, bootstrap: BootstrapApi) -> Result<Self, Error> {
                Ok(Self {
                    $(
                        // SAFETY: Each declared symbol and typedef describes the same entry point at CUDA 12.0, and
                        // `_library` retains the driver while these pointers are used.
                        $field: unsafe { bootstrap.resolve($name)? },
                    )+
                    bootstrap,
                    _library: library,
                    section_graphs: OnceLock::new(),
                })
            }

            $(
                #[doc = $description]
                pub(crate) fn $field(&self) -> $signature {
                    self.$field
                }
            )+

            /// Validates a CUDA result code using this driver's diagnostic functions.
            pub(crate) fn validate_status(&self, code: i32, operation: &str) -> Result<(), Error> {
                self.bootstrap.validate_status(code, operation)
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

    /// Reserves stream-ordered device storage for overlapping inputs.
    memory_allocate_async: CuMemAllocAsync = "cuMemAllocAsync",

    /// Copies device bytes on the launch stream.
    memory_copy_async: CuMemcpyDtoDAsync = "cuMemcpyDtoDAsync",

    /// Releases storage after its last use on the stream.
    memory_free_async: CuMemFreeAsync = "cuMemFreeAsync",

    /// Queries a loaded function's resource requirements.
    function_get_attribute: CuFuncGetAttribute = "cuFuncGetAttribute",

    /// Configures a loaded function's resource allowance.
    function_set_attribute: CuFuncSetAttribute = "cuFuncSetAttribute",

    /// Loads a CUDA image with optional JIT compilation settings.
    module_load_data_ex: CuModuleLoadDataEx = "cuModuleLoadDataEx",

    /// Releases a loaded module.
    module_unload: CuModuleUnload = "cuModuleUnload",

    /// Resolves a kernel symbol in a loaded module.
    module_get_function: CuModuleGetFunction = "cuModuleGetFunction",

    /// Enqueues a function with explicit dimensions and host argument storage.
    launch_kernel: CuLaunchKernel = "cuLaunchKernel",
}

driver_api! {
    @optional GraphApi, graph_api, ENTRY_POINT_ABI_VERSION,

    /// Queries the attributes of a single device pointer.
    pointer_get_attributes: CuPointerGetAttributes = "cuPointerGetAttributes",

    /// Starts recording commands on one explicit stream.
    stream_begin_capture: CuStreamBeginCapture = "cuStreamBeginCapture",

    /// Ends capture and returns the source graph.
    stream_end_capture: CuStreamEndCapture = "cuStreamEndCapture",

    /// Queries the number of captured nodes when passed a null node array.
    graph_get_nodes: CuGraphGetNodes = "cuGraphGetNodes",

    /// Instantiates the source graph with flags.
    graph_instantiate: CuGraphInstantiateWithFlags = "cuGraphInstantiateWithFlags",

    /// Prepares the executable for later submissions.
    graph_upload: CuGraphUpload = "cuGraphUpload",

    /// Enqueues the executable on the bound stream.
    graph_launch: CuGraphLaunch = "cuGraphLaunch",

    /// Waits for prior work in one stream.
    stream_synchronize: CuStreamSynchronize = "cuStreamSynchronize",

    /// Releases an instantiated graph.
    graph_exec_destroy: CuGraphExecDestroy = "cuGraphExecDestroy",

    /// Releases a captured source graph.
    graph_destroy: CuGraphDestroy = "cuGraphDestroy",
}

driver_api! {
    @optional GraphNodeApi, graph_node_api, ENTRY_POINT_ABI_VERSION,

    /// Creates an empty source graph.
    graph_create: CuGraphCreate = "cuGraphCreate",

    /// Adds an allocation and returns its stable device address.
    graph_add_allocation: CuGraphAddMemAllocNode = "cuGraphAddMemAllocNode",

    /// Adds a device copy and its dependencies.
    graph_add_copy: CuGraphAddMemcpyNode = "cuGraphAddMemcpyNode",

    /// Adds a kernel and its dependencies.
    graph_add_kernel: CuGraphAddKernelNode = "cuGraphAddKernelNode",

    /// Releases a graph allocation after its final use.
    graph_add_free: CuGraphAddMemFreeNode = "cuGraphAddMemFreeNode",

    /// Rebinds a copy for subsequent launches.
    graph_update_copy: CuGraphExecMemcpyNodeSetParams = "cuGraphExecMemcpyNodeSetParams",

    /// Rebinds a kernel for subsequent launches.
    graph_update_kernel: CuGraphExecKernelNodeSetParams = "cuGraphExecKernelNodeSetParams",
}

driver_api! {
    @optional TensorMapApi, tensor_map_api, ENTRY_POINT_ABI_VERSION,

    /// Encodes a descriptor of a tiled region without accessing the region.
    encode_tiled: CuTensorMapEncodeTiled = "cuTensorMapEncodeTiled",
}

#[cfg(feature = "ptx")]
driver_api! {
    @optional DeviceApi, device_api, DEVICE_ABI_VERSION,

    /// Counts visible GPUs.
    device_count: unsafe extern "C" fn(*mut i32) -> i32 = "cuDeviceGetCount",

    /// Looks up a visible GPU by ordinal.
    device_get: unsafe extern "C" fn(*mut i32, i32) -> i32 = "cuDeviceGet",

    /// Creates and activates a private context.
    context_create: unsafe extern "C" fn(*mut *mut CUctx_st, u32, i32) -> i32 = "cuCtxCreate",

    /// Destroys a private context and releases its remaining allocations.
    context_destroy: unsafe extern "C" fn(*mut CUctx_st) -> i32 = "cuCtxDestroy",

    /// Creates a private stream.
    stream_create: unsafe extern "C" fn(*mut *mut CUstream_st, u32) -> i32 = "cuStreamCreate",

    /// Waits for the private stream.
    stream_synchronize: CuStreamSynchronize = "cuStreamSynchronize",

    /// Reserves device storage.
    allocate: unsafe extern "C" fn(*mut u64, usize) -> i32 = "cuMemAlloc",

    /// Clears device storage on the private stream.
    fill: unsafe extern "C" fn(u64, u8, usize, *mut CUstream_st) -> i32 = "cuMemsetD8Async",

    /// Releases device storage.
    free: unsafe extern "C" fn(u64) -> i32 = "cuMemFree",

    /// Copies a host slice to device storage.
    upload: unsafe extern "C" fn(u64, *const c_void, usize) -> i32 = "cuMemcpyHtoD",

    /// Copies device storage into a host slice.
    download: unsafe extern "C" fn(*mut c_void, u64, usize) -> i32 = "cuMemcpyDtoH",
}

#[cfg(feature = "collectives")]
driver_api! {
    @optional CollectiveApi, collective_api, ENTRY_POINT_ABI_VERSION,

    /// Checks whether a device can access another device's memory.
    can_access_peer: CuDeviceCanAccessPeer = "cuDeviceCanAccessPeer",

    /// Retains the primary context for a device.
    retain: unsafe extern "C" fn(*mut *mut CUctx_st, i32) -> i32 = "cuDevicePrimaryCtxRetain",

    /// Drops a reference to a primary context.
    release: unsafe extern "C" fn(i32) -> i32 = "cuDevicePrimaryCtxRelease",

    /// Creates a private stream.
    stream_create: unsafe extern "C" fn(*mut *mut CUstream_st, u32) -> i32 = "cuStreamCreate",

    /// Makes subsequent work depend on an event.
    stream_wait: unsafe extern "C" fn(*mut CUstream_st, *mut CUevent_st, u32) -> i32 = "cuStreamWaitEvent",

    /// Waits for staged host transfers on the default stream.
    stream_synchronize: CuStreamSynchronize = "cuStreamSynchronize",

    /// Destroys a private stream.
    stream_destroy: unsafe extern "C" fn(*mut CUstream_st) -> i32 = "cuStreamDestroy",

    /// Reserves device storage.
    allocate: unsafe extern "C" fn(*mut u64, usize) -> i32 = "cuMemAlloc",

    /// Releases device storage.
    free: unsafe extern "C" fn(u64) -> i32 = "cuMemFree",

    /// Copies a host slice to device storage.
    upload: unsafe extern "C" fn(u64, *const c_void, usize) -> i32 = "cuMemcpyHtoD",

    /// Copies device storage into a host slice.
    download: unsafe extern "C" fn(*mut c_void, u64, usize) -> i32 = "cuMemcpyDtoH",
}

#[cfg(feature = "cutile")]
driver_api! {
    @optional VirtualMemoryApi, virtual_memory_api, ENTRY_POINT_ABI_VERSION,

    /// Checks whether a device can access another device's memory.
    can_access_peer: CuDeviceCanAccessPeer = "cuDeviceCanAccessPeer",

    /// Queries the allocation granularity for a device and its memory properties.
    granularity: unsafe extern "C" fn(*mut usize, *const CudaMemoryAllocationProperties, u32) -> i32 =
        "cuMemGetAllocationGranularity",

    /// Reserves a range of virtual addresses.
    reserve: unsafe extern "C" fn(*mut u64, usize, usize, u64, u64) -> i32 = "cuMemAddressReserve",

    /// Frees a previously reserved and unmapped virtual address range.
    free: unsafe extern "C" fn(u64, usize) -> i32 = "cuMemAddressFree",

    /// Creates physical storage and returns a generic allocation handle.
    create: unsafe extern "C" fn(*mut u64, usize, *const CudaMemoryAllocationProperties, u64) -> i32 = "cuMemCreate",

    /// Releases a handle without disturbing any outstanding mappings.
    release: unsafe extern "C" fn(u64) -> i32 = "cuMemRelease",

    /// Maps physical storage at a reserved address.
    map: unsafe extern "C" fn(u64, usize, usize, u64, u64) -> i32 = "cuMemMap",

    /// Sets access permissions for the mapped range on each listed device.
    set_access: unsafe extern "C" fn(u64, usize, *const CudaMemoryAccessDescriptor, usize) -> i32 = "cuMemSetAccess",

    /// Clears the active bytes of a mapped flag array on the owning device's stream.
    fill: unsafe extern "C" fn(u64, u8, usize, *mut CUstream_st) -> i32 = "cuMemsetD8Async",

    /// Removes the mapping and returns the range to the reserved state.
    unmap: unsafe extern "C" fn(u64, usize) -> i32 = "cuMemUnmap",
}

#[cfg(feature = "cutile")]
driver_api! {
    @optional MulticastApi, multicast_api, MULTICAST_ABI_VERSION,

    /// Queries the minimum alignment of the multicast object and its participating allocations.
    granularity: unsafe extern "C" fn(*mut usize, *const CudaMulticastProperties, u32) -> i32 =
        "cuMulticastGetGranularity",

    /// Creates one multicast object for a fixed number of devices.
    create: unsafe extern "C" fn(*mut u64, *const CudaMulticastProperties) -> i32 = "cuMulticastCreate",

    /// Adds a member before any storage is bound.
    add_device: unsafe extern "C" fn(u64, i32) -> i32 = "cuMulticastAddDevice",

    /// Associates a local virtual address with part of the multicast object.
    bind: unsafe extern "C" fn(u64, usize, u64, usize, u64) -> i32 = "cuMulticastBindAddr",

    /// Removes a member's binding before releasing its local storage.
    unbind: unsafe extern "C" fn(u64, i32, usize, usize) -> i32 = "cuMulticastUnbind",
}

impl Api {
    /// Caches optional graph support per driver. Missing symbols select ordinary submission. A CUDA failure during
    /// lookup can report earlier asynchronous work and must reach the caller.
    pub(crate) fn section_graph_api(&self) -> Result<Option<&(GraphApi, GraphNodeApi)>, Error> {
        if let Some(api) = self.section_graphs.get() {
            return Ok(api.as_deref());
        }

        let api = match self.graph_api().and_then(|graph| self.graph_node_api().map(|nodes| (graph, nodes))) {
            Ok(api) => Some(Box::new(api)),
            Err(Error::Unavailable { .. }) => None,
            Err(error) => return Err(error),
        };

        Ok(self.section_graphs.get_or_init(|| api).as_deref())
    }
}

/// Resolves entry points with legacy default stream behavior while explicit streams retain their own semantics.
const GET_PROCEDURE_ADDRESS_DEFAULT: u64 = 0;

/// Signature of `cuInit` at the selected CUDA ABI version.
type CuInit = unsafe extern "C" fn(flags: u32) -> i32;

/// Signature of `cuDriverGetVersion` at the selected CUDA ABI version.
type CuDriverGetVersion = unsafe extern "C" fn(driver_version: *mut i32) -> i32;

/// Signature of `cuGetProcAddress_v2` at the selected CUDA ABI version.
type CuGetProcAddressV2 = unsafe extern "C" fn(
    symbol: *const c_char,
    function: *mut *mut c_void,
    cuda_version: i32,
    flags: u64,
    symbol_status: *mut i32,
) -> i32;

/// Bootstrap entry points resolved directly from the canonical CUDA driver library.
struct BootstrapApi {
    /// Version-aware driver symbol resolver.
    get_procedure_address: CuGetProcAddressV2,

    /// Driver error name lookup.
    get_error_name: CuGetErrorName,

    /// Driver error description lookup.
    get_error_string: CuGetErrorString,
}

impl BootstrapApi {
    /// Resolves `name` for the exact CUDA version represented by the requested function pointer type.
    ///
    /// # Safety
    ///
    /// If `name` resolves, `T` must be its exact function pointer type at [`ENTRY_POINT_ABI_VERSION`], and the driver
    /// library must remain loaded while the returned pointer is used. CUDA exposes untyped symbols, so this unchecked
    /// correspondence is necessary to construct the typed table.
    unsafe fn resolve<T: Copy>(&self, name: &str) -> Result<T, Error> {
        // SAFETY: The caller requires the ordinary driver ABI for this symbol.
        unsafe { self.resolve_version(name, ENTRY_POINT_ABI_VERSION) }
    }

    /// Resolves a symbol at the version selected by its typed table.
    ///
    /// # Safety
    ///
    /// The caller must supply the exact signature `T` at `version` and keep the driver loaded while using it.
    unsafe fn resolve_version<T: Copy>(&self, name: &str, version: i32) -> Result<T, Error> {
        if size_of::<T>() != size_of::<*mut c_void>() {
            return Err(Error::internal(format!(
                "the CUDA entry point `{name}` has an unsupported function pointer representation",
            )));
        }

        let name =
            CString::new(name).map_err(|_| Error::internal("a CUDA entry point name must not contain a NUL byte"))?;
        let mut function = std::ptr::null_mut();
        let mut symbol_status = 0;

        self.validate_status(
            // SAFETY: `name` is NUL-terminated and both output pointers reference valid local stack variables.
            unsafe {
                (self.get_procedure_address)(
                    name.as_ptr(),
                    &mut function,
                    version,
                    GET_PROCEDURE_ADDRESS_DEFAULT,
                    &mut symbol_status,
                )
            },
            "cuGetProcAddress_v2",
        )?;

        if symbol_status != 0 || function.is_null() {
            return Err(Error::unavailable(format!(
                "the CUDA driver could not resolve entry point `{}` at API version {}: {}",
                name.to_string_lossy(),
                CudaVersion::display_encoded(version),
                procedure_address_status_description(symbol_status),
            )));
        }

        // SAFETY: `size_of::<T>()` was verified to equal `size_of::<*mut c_void>()`, `function` is non-null, and the
        // caller guarantees `T` matches `name` at `version`.
        Ok(unsafe { std::mem::transmute_copy(&function) })
    }

    /// Validates a CUDA result code and converts failures into structured driver errors.
    fn validate_status(&self, code: i32, operation: &str) -> Result<(), Error> {
        validate_driver_status(code, operation, self.get_error_name, self.get_error_string)
    }
}

/// Initializes the loaded CUDA driver, checks that its supported CUDA version meets `required_driver_version`, and only
/// then resolves `cuGetProcAddress_v2` so older drivers report a version mismatch rather than a missing symbol.
fn initialize_driver<F>(
    required_driver_version: i32,
    initialize: CuInit,
    driver_get_version: CuDriverGetVersion,
    get_error_name: CuGetErrorName,
    get_error_string: CuGetErrorString,
    load_get_procedure_address: F,
) -> Result<BootstrapApi, Error>
where
    F: FnOnce() -> Result<CuGetProcAddressV2, Error>,
{
    // SAFETY: `cuInit(0)` is CUDA's global idempotent initialization entry point with valid flag `0`.
    validate_driver_status(unsafe { initialize(0) }, "cuInit", get_error_name, get_error_string)?;

    let mut driver_version = 0;

    validate_driver_status(
        // SAFETY: `driver_version` is a valid writable output `i32`.
        unsafe { driver_get_version(&mut driver_version) },
        "cuDriverGetVersion",
        get_error_name,
        get_error_string,
    )?;

    validate_driver_version(required_driver_version, driver_version)?;

    Ok(BootstrapApi { get_procedure_address: load_get_procedure_address()?, get_error_name, get_error_string })
}

/// Loads one bootstrap entry point directly from `library`.
///
/// # Safety
///
/// `T` must match the exported function signature named by `name`. The caller must retain `library` for every use of
/// the returned pointer. These bootstrap functions are needed before CUDA's typed version lookup exists.
unsafe fn load_bootstrap_symbol<T: Copy>(library: &Library, name: &'static [u8]) -> Result<T, Error> {
    // SAFETY: Guaranteed by the caller's contract on `library`, `name`, and `T`.
    unsafe { library.get::<T>(name) }.map(|symbol| *symbol).map_err(|error| {
        let name = String::from_utf8_lossy(name).trim_end_matches('\0').to_string();
        Error::unavailable(format!("failed to resolve CUDA driver bootstrap entry point `{name}`: {error}"))
    })
}

/// Describes a `CUdriverProcAddressQueryResult` value without exposing the raw enum.
fn procedure_address_status_description(status: i32) -> String {
    match status {
        0 => "the driver returned a null pointer despite reporting success".to_string(),
        1 => "the symbol was not found".to_string(),
        2 => "the requested API version is insufficient for the symbol".to_string(),
        _ => format!("the driver reported unknown query status {status}"),
    }
}

/// Validates a CUDA result code using the supplied diagnostic lookup functions.
#[inline]
fn validate_driver_status(
    code: i32,
    operation: &str,
    get_error_name: CuGetErrorName,
    get_error_string: CuGetErrorString,
) -> Result<(), Error> {
    if code == SUCCESS {
        return Ok(());
    }
    Err(driver_error(code, operation, get_error_name, get_error_string))
}

/// Constructs a structured CUDA driver error using the driver's diagnostic entry points.
fn driver_error(
    code: i32,
    operation: &str,
    get_error_name: CuGetErrorName,
    get_error_string: CuGetErrorString,
) -> Error {
    let mut name = std::ptr::null();

    // SAFETY: `name` is a valid output pointer for `cuGetErrorName`.
    let name_status = unsafe { get_error_name(code, &mut name) };
    let name = if name_status == SUCCESS && !name.is_null() {
        // SAFETY: `cuGetErrorName` returns a static NUL-terminated string on `CUDA_SUCCESS`.
        unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned()
    } else {
        "CUDA_ERROR_UNKNOWN".to_string()
    };

    let mut message = std::ptr::null();

    // SAFETY: `message` is a valid output pointer for `cuGetErrorString`.
    let message_status = unsafe { get_error_string(code, &mut message) };
    let message = if message_status == SUCCESS && !message.is_null() {
        // SAFETY: `cuGetErrorString` returns a static NUL-terminated string on `CUDA_SUCCESS`.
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
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub(crate) fn library_candidates() -> &'static [&'static str] {
    &["libcuda.so.1"]
}

/// Returns canonical CUDA driver library names for the current platform.
#[cfg(all(target_os = "windows", target_pointer_width = "64"))]
pub(crate) fn library_candidates() -> &'static [&'static str] {
    &["nvcuda.dll"]
}

/// Returns canonical CUDA driver library names for the current platform.
#[cfg(not(any(
    all(target_os = "linux", target_pointer_width = "64"),
    all(target_os = "windows", target_pointer_width = "64"),
)))]
pub(crate) fn library_candidates() -> &'static [&'static str] {
    &[]
}

/// Loads the canonical CUDA driver library for the current platform.
fn load_library() -> Result<Library, Error> {
    let candidates = library_candidates();
    if candidates.is_empty() {
        return Err(Error::unavailable(format!("the CUDA Driver API is unavailable on `{}`", std::env::consts::OS)));
    }

    let mut errors = Vec::new();

    // SAFETY: Loading a dynamic library executes its platform loader initialization routines, and `candidates` contains
    // only the canonical system CUDA Driver API library names for the current target OS.
    for candidate in candidates {
        match unsafe { Library::new(*candidate) } {
            Ok(library) => return Ok(library),
            Err(error) => errors.push(format!("`{candidate}`: {error}")),
        }
    }

    Err(Error::unavailable(format!("failed to load the canonical CUDA driver library; {}", errors.join("; "))))
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::RefCell;

    #[cfg(target_pointer_width = "64")]
    use std::mem::offset_of;

    use pretty_assertions::assert_eq;

    use crate::drivers::tests::resolve;

    use super::*;

    /// Builds the adapter through the normal symbol resolver, using a table of deterministic test functions.
    pub(crate) fn stub_api(get_error_name: CuGetErrorName, get_error_string: CuGetErrorString) -> Api {
        #[cfg(unix)]
        let library = libloading::os::unix::Library::this().into();

        #[cfg(windows)]
        let library = libloading::os::windows::Library::this().unwrap().into();

        let bootstrap = BootstrapApi { get_procedure_address: resolve, get_error_name, get_error_string };

        Api::from_bootstrap(library, bootstrap).unwrap()
    }

    /// Resolver outputs and recorded calls isolated to the current test thread.
    #[derive(Default)]
    struct TestBootstrapState {
        /// CUDA return code from symbol resolution or bootstrap initialization.
        result: i32,

        /// Driver version reported during bootstrap initialization.
        driver_version: i32,

        /// CUDA return code from `cuDriverGetVersion`.
        driver_version_result: i32,

        /// Symbol query status returned independently from the CUDA result.
        symbol_status: i32,

        /// Whether a successful resolver lookup returns a null address.
        null_function: bool,

        /// Names, ABI versions, and flags supplied to the resolver.
        queries: Vec<(String, i32, u64)>,

        /// Status codes supplied to the error name and description lookups, in order.
        diagnostic_queries: Vec<(&'static str, i32)>,

        /// Error diagnostic result code.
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
        BootstrapApi { get_procedure_address, get_error_name, get_error_string }
    }

    /// Resolved function with a distinctive return value to verify that the pointer is callable.
    unsafe extern "C" fn initialize(flags: u32) -> i32 {
        100 + flags as i32
    }

    /// Bootstrap `cuInit` stub returning the configured status code.
    unsafe extern "C" fn bootstrap_initialize(_flags: u32) -> i32 {
        STATE.with_borrow(|state| state.result)
    }

    /// Bootstrap `cuDriverGetVersion` stub writing the configured version.
    unsafe extern "C" fn bootstrap_driver_get_version(version: *mut i32) -> i32 {
        STATE.with_borrow(|state| {
            unsafe { *version = state.driver_version };
            state.driver_version_result
        })
    }

    /// Records resolver arguments and supplies a typed pointer only for `cuInit`.
    unsafe extern "C" fn get_procedure_address(
        symbol: *const c_char,
        function: *mut *mut c_void,
        cuda_version: i32,
        flags: u64,
        symbol_status: *mut i32,
    ) -> i32 {
        // SAFETY: The bootstrap caller provides a NUL-terminated name and writable function and status slots.
        STATE.with_borrow_mut(|state| unsafe {
            let symbol = CStr::from_ptr(symbol);
            state.queries.push((symbol.to_string_lossy().into_owned(), cuda_version, flags));
            *symbol_status = state.symbol_status;
            *function = if state.null_function || symbol != c"cuInit" {
                std::ptr::null_mut()
            } else {
                initialize as CuInit as *mut c_void
            };
            state.result
        })
    }

    /// Returns a stable CUDA error name or an injected failure or null output.
    unsafe extern "C" fn get_error_name(error: i32, name: *mut *const c_char) -> i32 {
        STATE.with_borrow_mut(|state| {
            state.diagnostic_queries.push(("cuGetErrorName", error));

            // SAFETY: The adapter supplies a writable output slot and the returned string is static.
            unsafe { *name = if state.null_diagnostics { std::ptr::null() } else { c"CUDA_ERROR_TEST".as_ptr() } };

            state.diagnostic_result
        })
    }

    /// Returns a stable CUDA diagnostic or an injected failure or null output.
    unsafe extern "C" fn get_error_string(error: i32, message: *mut *const c_char) -> i32 {
        STATE.with_borrow_mut(|state| {
            state.diagnostic_queries.push(("cuGetErrorString", error));

            // SAFETY: The adapter supplies a writable output slot and the returned string is static.
            unsafe {
                *message = if state.null_diagnostics { std::ptr::null() } else { c"injected test failure".as_ptr() }
            };

            state.diagnostic_result
        })
    }

    #[test]
    fn test_cuda_tensor_map_descriptor_layout() {
        assert_eq!(size_of::<CudaTensorMapDescriptor>(), 128);
        assert_eq!(align_of::<CudaTensorMapDescriptor>(), 64);
    }

    #[cfg(all(feature = "cutile", target_pointer_width = "64"))]
    #[test]
    fn test_cuda_memory_allocation_properties_layout() {
        assert_eq!(size_of::<CudaMemoryAllocationProperties>(), 32);
        assert_eq!(align_of::<CudaMemoryAllocationProperties>(), 8);
        assert_eq!(offset_of!(CudaMemoryAllocationProperties, allocation_type), 0);
        assert_eq!(offset_of!(CudaMemoryAllocationProperties, handle_types), 4);
        assert_eq!(offset_of!(CudaMemoryAllocationProperties, location_type), 8);
        assert_eq!(offset_of!(CudaMemoryAllocationProperties, device), 12);
        assert_eq!(offset_of!(CudaMemoryAllocationProperties, windows_security_attributes), 16);
        assert_eq!(offset_of!(CudaMemoryAllocationProperties, allocation_flags), 24);
    }

    #[cfg(all(feature = "cutile", target_pointer_width = "64"))]
    #[test]
    fn test_cuda_multicast_properties_layout() {
        assert_eq!(size_of::<CudaMulticastProperties>(), 32);
        assert_eq!(align_of::<CudaMulticastProperties>(), 8);
        assert_eq!(offset_of!(CudaMulticastProperties, devices), 0);
        assert_eq!(offset_of!(CudaMulticastProperties, bytes), 8);
        assert_eq!(offset_of!(CudaMulticastProperties, handle_types), 16);
        assert_eq!(offset_of!(CudaMulticastProperties, flags), 24);
    }

    #[cfg(all(feature = "cutile", target_pointer_width = "64"))]
    #[test]
    fn test_cuda_memory_access_descriptor_layout() {
        assert_eq!(size_of::<CudaMemoryAccessDescriptor>(), 12);
        assert_eq!(align_of::<CudaMemoryAccessDescriptor>(), 4);
        assert_eq!(offset_of!(CudaMemoryAccessDescriptor, location_type), 0);
        assert_eq!(offset_of!(CudaMemoryAccessDescriptor, device), 4);
        assert_eq!(offset_of!(CudaMemoryAccessDescriptor, flags), 8);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn test_cuda_memory_allocation_node_parameters_layout() {
        assert_eq!(size_of::<CudaMemoryAllocationNodeParameters>(), 120);
        assert_eq!(align_of::<CudaMemoryAllocationNodeParameters>(), 8);
        assert_eq!(offset_of!(CudaMemoryAllocationNodeParameters, allocation_type), 0);
        assert_eq!(offset_of!(CudaMemoryAllocationNodeParameters, handle_types), 4);
        assert_eq!(offset_of!(CudaMemoryAllocationNodeParameters, location_type), 8);
        assert_eq!(offset_of!(CudaMemoryAllocationNodeParameters, device), 12);
        assert_eq!(offset_of!(CudaMemoryAllocationNodeParameters, windows_security_attributes), 16);
        assert_eq!(offset_of!(CudaMemoryAllocationNodeParameters, reserved), 24);
        assert_eq!(offset_of!(CudaMemoryAllocationNodeParameters, access_descriptors), 88);
        assert_eq!(offset_of!(CudaMemoryAllocationNodeParameters, access_descriptor_count), 96);
        assert_eq!(offset_of!(CudaMemoryAllocationNodeParameters, bytes), 104);
        assert_eq!(offset_of!(CudaMemoryAllocationNodeParameters, pointer), 112);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn test_cuda_memory_copy_layout() {
        assert_eq!(size_of::<CudaMemoryCopy>(), 200);
        assert_eq!(align_of::<CudaMemoryCopy>(), 8);
        assert_eq!(offset_of!(CudaMemoryCopy, source_offsets), 0);
        assert_eq!(offset_of!(CudaMemoryCopy, source_memory_type), 32);
        assert_eq!(offset_of!(CudaMemoryCopy, source_host), 40);
        assert_eq!(offset_of!(CudaMemoryCopy, source_device), 48);
        assert_eq!(offset_of!(CudaMemoryCopy, source_array), 56);
        assert_eq!(offset_of!(CudaMemoryCopy, reserved_source), 64);
        assert_eq!(offset_of!(CudaMemoryCopy, source_pitch), 72);
        assert_eq!(offset_of!(CudaMemoryCopy, source_height), 80);
        assert_eq!(offset_of!(CudaMemoryCopy, destination_offsets), 88);
        assert_eq!(offset_of!(CudaMemoryCopy, destination_memory_type), 120);
        assert_eq!(offset_of!(CudaMemoryCopy, destination_host), 128);
        assert_eq!(offset_of!(CudaMemoryCopy, destination_device), 136);
        assert_eq!(offset_of!(CudaMemoryCopy, destination_array), 144);
        assert_eq!(offset_of!(CudaMemoryCopy, reserved_destination), 152);
        assert_eq!(offset_of!(CudaMemoryCopy, destination_pitch), 160);
        assert_eq!(offset_of!(CudaMemoryCopy, destination_height), 168);
        assert_eq!(offset_of!(CudaMemoryCopy, width_in_bytes), 176);
        assert_eq!(offset_of!(CudaMemoryCopy, height), 184);
        assert_eq!(offset_of!(CudaMemoryCopy, depth), 192);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn test_cuda_kernel_node_parameters_layout() {
        assert_eq!(size_of::<CudaKernelNodeParameters>(), 72);
        assert_eq!(align_of::<CudaKernelNodeParameters>(), 8);
        assert_eq!(offset_of!(CudaKernelNodeParameters, function), 0);
        assert_eq!(offset_of!(CudaKernelNodeParameters, grid), 8);
        assert_eq!(offset_of!(CudaKernelNodeParameters, block), 20);
        assert_eq!(offset_of!(CudaKernelNodeParameters, shared_memory_bytes), 32);
        assert_eq!(offset_of!(CudaKernelNodeParameters, parameters), 40);
        assert_eq!(offset_of!(CudaKernelNodeParameters, extra), 48);
        assert_eq!(offset_of!(CudaKernelNodeParameters, kernel), 56);
        assert_eq!(offset_of!(CudaKernelNodeParameters, context), 64);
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
                if message == "a CUDA entry point name must not contain a NUL byte",
        ));
        assert_eq!(STATE.with_borrow(|state| state.queries.len()), 0);
    }

    #[test]
    fn test_bootstrap_api_resolve_invalid_representation() {
        let bootstrap = test_bootstrap();
        assert!(matches!(
            unsafe { bootstrap.resolve::<[usize; 2]>("cuInit") },
            Err(Error::Internal { message, .. })
                if message == "the CUDA entry point `cuInit` has an unsupported function pointer representation",
        ));
    }

    #[test]
    fn test_bootstrap_api_resolve_query_status() {
        let bootstrap = test_bootstrap();
        STATE.with_borrow_mut(|state| state.symbol_status = 1);
        assert!(matches!(
            unsafe { bootstrap.resolve::<CuInit>("cuInit") },
            Err(Error::Unavailable { message, .. })
                if message ==
                    "the CUDA driver could not resolve entry point `cuInit` at API version 12.0: the symbol \
                     was not found",
        ));
        STATE.with_borrow_mut(|state| state.symbol_status = 2);
        assert!(matches!(
            unsafe { bootstrap.resolve::<CuInit>("cuInit") },
            Err(Error::Unavailable { message, .. })
                if message ==
                    "the CUDA driver could not resolve entry point `cuInit` at API version 12.0: the \
                     requested API version is insufficient for the symbol",
        ));
        STATE.with_borrow_mut(|state| state.symbol_status = 42);
        assert!(matches!(
            unsafe { bootstrap.resolve::<CuInit>("cuInit") },
            Err(Error::Unavailable { message, .. })
                if message ==
                    "the CUDA driver could not resolve entry point `cuInit` at API version 12.0: the driver \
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
                    "the CUDA driver could not resolve entry point `cuInit` at API version 12.0: the driver \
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
    fn test_initialize_driver() {
        // Older CUDA 11.x drivers lack `cuGetProcAddress_v2` and must fail with a version mismatch before resolving it.
        STATE.with_borrow_mut(|state| {
            *state = TestBootstrapState { driver_version: 11_080, ..TestBootstrapState::default() };
        });

        let result = initialize_driver(
            12_000,
            bootstrap_initialize,
            bootstrap_driver_get_version,
            get_error_name,
            get_error_string,
            || panic!("`cuGetProcAddress_v2` must not be resolved before validating the driver version"),
        );
        assert!(matches!(
            result,
            Err(Error::Unavailable { message, .. })
                if message == "the integration requires CUDA 12.0, but the loaded CUDA driver supports CUDA 11.8",
        ));

        // Compatible drivers proceed to resolve `cuGetProcAddress_v2` and propagate resolver lookup failures.
        STATE.with_borrow_mut(|state| state.driver_version = 12_090);
        assert!(matches!(
            initialize_driver(
                12_000,
                bootstrap_initialize,
                bootstrap_driver_get_version,
                get_error_name,
                get_error_string,
                || Err(Error::unavailable("missing cuGetProcAddress_v2")),
            ),
            Err(Error::Unavailable { message, .. }) if message == "missing cuGetProcAddress_v2",
        ));

        let bootstrap = initialize_driver(
            12_000,
            bootstrap_initialize,
            bootstrap_driver_get_version,
            get_error_name,
            get_error_string,
            || Ok(get_procedure_address),
        )
        .unwrap();
        let resolved = unsafe { bootstrap.resolve::<CuInit>("cuInit") }.unwrap();
        assert_eq!(unsafe { resolved(3) }, 103);

        // `cuDriverGetVersion` failures are reported before resolving `cuGetProcAddress_v2`.
        STATE.with_borrow_mut(|state| state.driver_version_result = 101);
        let result = initialize_driver(
            12_000,
            bootstrap_initialize,
            bootstrap_driver_get_version,
            get_error_name,
            get_error_string,
            || panic!("`cuGetProcAddress_v2` must not be resolved after `cuDriverGetVersion` fails"),
        );

        assert!(matches!(
            result,
            Err(Error::Driver { operation, code: 101, .. }) if operation == "cuDriverGetVersion",
        ));

        // `cuInit` failures are reported before querying the driver version or procedure resolver.
        STATE.with_borrow_mut(|state| state.result = 100);
        let result = initialize_driver(
            12_000,
            bootstrap_initialize,
            bootstrap_driver_get_version,
            get_error_name,
            get_error_string,
            || panic!("`cuGetProcAddress_v2` must not be resolved after `cuInit` fails"),
        );

        assert!(matches!(
            result,
            Err(Error::Driver { operation, code: 100, .. }) if operation == "cuInit",
        ));
    }

    #[test]
    fn test_load_bootstrap_symbol() {
        #[cfg(unix)]
        let library: Library = libloading::os::unix::Library::this().into();
        #[cfg(windows)]
        let library: Library = libloading::os::windows::Library::this().unwrap().into();
        assert!(matches!(
            unsafe { load_bootstrap_symbol::<CuInit>(&library, b"ryft_missing_bootstrap_symbol\0") },
            Err(Error::Unavailable { message, .. })
                if message.starts_with(
                    "failed to resolve CUDA driver bootstrap entry point `ryft_missing_bootstrap_symbol`: ",
                ),
        ));
    }

    #[test]
    fn test_validate_driver_status() {
        STATE.with_borrow_mut(|state| *state = TestBootstrapState::default());
        assert_eq!(validate_driver_status(SUCCESS, "cuInit", get_error_name, get_error_string), Ok(()));
        assert!(STATE.with_borrow(|state| state.diagnostic_queries.is_empty()));

        assert!(matches!(
            validate_driver_status(701, "cuInit", get_error_name, get_error_string),
            Err(Error::Driver { operation, code: 701, name, message, .. })
                if operation == "cuInit" && name == "CUDA_ERROR_TEST" && message == "injected test failure",
        ));
        assert_eq!(
            STATE.with_borrow(|state| state.diagnostic_queries.clone()),
            [("cuGetErrorName", 701), ("cuGetErrorString", 701)],
        );
    }

    #[test]
    fn test_driver_error() {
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
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        assert_eq!(library_candidates(), ["libcuda.so.1"]);
        #[cfg(all(target_os = "windows", target_pointer_width = "64"))]
        assert_eq!(library_candidates(), ["nvcuda.dll"]);
        #[cfg(not(any(
            all(target_os = "linux", target_pointer_width = "64"),
            all(target_os = "windows", target_pointer_width = "64"),
        )))]
        {
            assert!(library_candidates().is_empty());
            assert!(matches!(
                load_library(),
                Err(Error::Unavailable { message, .. })
                    if message == format!("the CUDA Driver API is unavailable on `{}`", std::env::consts::OS),
            ));
        }
    }
}
