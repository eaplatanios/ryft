//! HIP ABI used by the concrete launcher.
//!
//! HIP 7.13 and 7.17 declare the same versioned device properties layout and native entry points used here. The crate
//! README identifies the exact headers used to verify these declarations.

use std::ffi::{c_char, c_void};

// TODO(eaplatanios): Review this module.

/// Native device properties returned by `hipGetDevicePropertiesR0600`.
///
/// Field names, types and order mirror `hipDeviceProp_tR0600` in the pinned HIP 7.13 and 7.17 headers. HIP writes the
/// entire structure. Only the fields read by the launcher are exposed outside this module.
#[allow(non_snake_case)]
#[repr(C)]
pub(super) struct HipDeviceProperties {
    name: [c_char; 256],
    uuid: [c_char; 16],
    luid: [c_char; 8],
    luidDeviceNodeMask: u32,
    totalGlobalMem: usize,

    /// Maximum combined static and dynamic shared memory per block in bytes.
    pub(super) sharedMemPerBlock: usize,

    regsPerBlock: i32,

    /// Threads per wavefront.
    pub(super) warpSize: i32,

    memPitch: usize,

    /// Maximum number of threads in one block.
    pub(super) maxThreadsPerBlock: i32,

    /// Upper bounds on the three block dimensions.
    pub(super) maxThreadsDim: [i32; 3],

    /// Upper bounds on the three grid dimensions.
    pub(super) maxGridSize: [i32; 3],

    clockRate: i32,
    totalConstMem: usize,
    major: i32,
    minor: i32,
    textureAlignment: usize,
    texturePitchAlignment: usize,
    deviceOverlap: i32,
    multiProcessorCount: i32,
    kernelExecTimeoutEnabled: i32,
    integrated: i32,
    canMapHostMemory: i32,
    computeMode: i32,
    maxTexture1D: i32,
    maxTexture1DMipmap: i32,
    maxTexture1DLinear: i32,
    maxTexture2D: [i32; 2],
    maxTexture2DMipmap: [i32; 2],
    maxTexture2DLinear: [i32; 3],
    maxTexture2DGather: [i32; 2],
    maxTexture3D: [i32; 3],
    maxTexture3DAlt: [i32; 3],
    maxTextureCubemap: i32,
    maxTexture1DLayered: [i32; 2],
    maxTexture2DLayered: [i32; 3],
    maxTextureCubemapLayered: [i32; 2],
    maxSurface1D: i32,
    maxSurface2D: [i32; 2],
    maxSurface3D: [i32; 3],
    maxSurface1DLayered: [i32; 2],
    maxSurface2DLayered: [i32; 3],
    maxSurfaceCubemap: i32,
    maxSurfaceCubemapLayered: [i32; 2],
    surfaceAlignment: usize,
    concurrentKernels: i32,
    ECCEnabled: i32,
    pciBusID: i32,
    pciDeviceID: i32,
    pciDomainID: i32,
    tccDriver: i32,
    asyncEngineCount: i32,
    unifiedAddressing: i32,
    memoryClockRate: i32,
    memoryBusWidth: i32,
    l2CacheSize: i32,
    persistingL2CacheMaxSize: i32,
    maxThreadsPerMultiProcessor: i32,
    streamPrioritiesSupported: i32,
    globalL1CacheSupported: i32,
    localL1CacheSupported: i32,
    sharedMemPerMultiprocessor: usize,
    regsPerMultiprocessor: i32,
    managedMemory: i32,
    isMultiGpuBoard: i32,
    multiGpuBoardGroupID: i32,
    hostNativeAtomicSupported: i32,
    singleToDoublePrecisionPerfRatio: i32,
    pageableMemoryAccess: i32,
    concurrentManagedAccess: i32,
    computePreemptionSupported: i32,
    canUseHostPointerForRegisteredMem: i32,
    cooperativeLaunch: i32,
    cooperativeMultiDeviceLaunch: i32,
    sharedMemPerBlockOptin: usize,
    pageableMemoryAccessUsesHostPageTables: i32,
    directManagedMemAccessFromHost: i32,
    maxBlocksPerMultiProcessor: i32,
    accessPolicyMaxWindowSize: i32,
    reservedSharedMemPerBlock: usize,
    hostRegisterSupported: i32,
    sparseHipArraySupported: i32,
    hostRegisterReadOnlySupported: i32,
    timelineSemaphoreInteropSupported: i32,
    memoryPoolsSupported: i32,
    gpuDirectRDMASupported: i32,
    gpuDirectRDMAFlushWritesOptions: u32,
    gpuDirectRDMAWritesOrdering: i32,
    memoryPoolSupportedHandleTypes: u32,
    deferredMappingHipArraySupported: i32,
    ipcEventSupported: i32,
    clusterLaunch: i32,
    unifiedFunctionPointers: i32,
    reserved: [i32; 63],
    hipReserved: [i32; 32],

    /// Null terminated architecture name and optional target features.
    pub(super) gcnArchName: [c_char; 256],

    maxSharedMemoryPerMultiProcessor: usize,
    clockInstructionRate: i32,

    /// The bitfields of `hipDeviceArch_t` occupy one unsigned integer. We never inspect individual bits.
    arch: u32,

    hdpMemFlushCntl: *mut u32,
    hdpRegFlushCntl: *mut u32,
    cooperativeMultiDeviceUnmatchedFunc: i32,
    cooperativeMultiDeviceUnmatchedGridDim: i32,
    cooperativeMultiDeviceUnmatchedBlockDim: i32,
    cooperativeMultiDeviceUnmatchedSharedMem: i32,
    isLargeBar: i32,
    asicRevision: i32,
}

/// Native module launch function with pointer-array argument packing.
pub(super) type HipModuleLaunchKernel = unsafe extern "C" fn(
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use std::mem::offset_of;

    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_hip_device_properties_layout() {
        assert_eq!(size_of::<HipDeviceProperties>(), 1472);
        assert_eq!(align_of::<HipDeviceProperties>(), 8);
        assert_eq!(offset_of!(HipDeviceProperties, sharedMemPerBlock), 296);
        assert_eq!(offset_of!(HipDeviceProperties, warpSize), 308);
        assert_eq!(offset_of!(HipDeviceProperties, maxThreadsPerBlock), 320);
        assert_eq!(offset_of!(HipDeviceProperties, maxThreadsDim), 324);
        assert_eq!(offset_of!(HipDeviceProperties, maxGridSize), 336);
        assert_eq!(offset_of!(HipDeviceProperties, gcnArchName), 1160);
    }
}
