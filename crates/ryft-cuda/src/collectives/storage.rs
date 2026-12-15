//! Virtual memory shared by a pair of CUDA devices.
//!
//! Both contexts use one address for each allocation. Only the owner can write an input. Only the sender can
//! write a remote output or a staged copy. The owner clears staging flags before either kernel starts. Only the
//! sender can set them during execution. Uploads finish before either launch and readback starts after both kernels
//! complete. Unknown completion leaves the mapping intact until process exit.

use ryft_kernels::KernelParameterAccess;

use crate::drivers::{CudaDriver, CudaDriverApi};
use crate::{Error, ffi};

/// A reserved address range and its physical backing. The pair coordinates release explicitly because destroying one
/// rank alone cannot establish that the other has finished reading.
pub(super) struct Storage {
    /// Device address common to the owner and peer.
    address: u64,

    /// Size of the reservation rounded up to the device allocation granularity.
    bytes: usize,

    /// A mapped reservation must be unmapped before its address range can be freed.
    mapped: bool,
}

impl Storage {
    /// Allocates on the first device and grants access to the second device. The peer's access mode
    /// determines which of the two devices can write the mapping. Retain both contexts until release.
    pub(super) fn new(
        driver: &CudaDriver,
        devices: [i32; 2],
        bytes: usize,
        access: KernelParameterAccess,
    ) -> Result<Self, Error> {
        let permissions = match access {
            KernelParameterAccess::ReadOnly => [ffi::MEMORY_ACCESS_READ_WRITE, ffi::MEMORY_ACCESS_READ],
            KernelParameterAccess::WriteOnly => [ffi::MEMORY_ACCESS_READ, ffi::MEMORY_ACCESS_READ_WRITE],
            KernelParameterAccess::ReadWrite => {
                return Err(Error::invalid_argument("a peer mapping requires one writer"));
            }
        };

        Self::allocate(driver, devices, bytes, permissions)
    }

    /// The owner resets the flags and the peer sets them. Their writes occur in separate stream phases.
    pub(super) fn flags(driver: &CudaDriver, devices: [i32; 2], bytes: usize) -> Result<Self, Error> {
        Self::allocate(driver, devices, bytes, [ffi::MEMORY_ACCESS_READ_WRITE; 2])
    }

    /// Reserves a single range of device addresses and maps it with the selected access on each device.
    fn allocate(driver: &CudaDriver, devices: [i32; 2], bytes: usize, permissions: [u32; 2]) -> Result<Self, Error> {
        if bytes == 0 {
            return Err(Error::invalid_argument("peer storage requires a nonempty allocation"));
        }

        let api = driver.api();
        let memory = api.virtual_memory_api()?;
        let properties = ffi::CudaMemoryAllocationProperties {
            allocation_type: ffi::MEMORY_ALLOCATION_TYPE_PINNED,
            location_type: ffi::MEMORY_LOCATION_TYPE_DEVICE,
            device: devices[0],
            ..Default::default()
        };
        let mut granularity = 0;

        // SAFETY: The properties and writable output slot both live through the call.
        api.validate_status(
            unsafe {
                (memory.granularity())(&mut granularity, &properties, ffi::MEMORY_ALLOCATION_GRANULARITY_MINIMUM)
            },
            "cuMemGetAllocationGranularity",
        )?;
        if !granularity.is_power_of_two() {
            return Err(Error::internal("the CUDA driver returned an invalid memory allocation granularity"));
        }

        let bytes = bytes
            .checked_next_multiple_of(granularity)
            .ok_or_else(|| Error::invalid_argument("peer storage size overflows after alignment"))?;
        let mut address = 0;

        // SAFETY: Both size and alignment satisfy the allocation granularity. No fixed address is requested.
        api.validate_status(
            unsafe { (memory.reserve())(&mut address, bytes, granularity, 0, 0) },
            "cuMemAddressReserve",
        )?;

        let mut storage = Self { address, bytes, mapped: false };
        if let Err(error) = storage.map(api, &memory, &properties, devices[1], permissions) {
            return match storage.free(api, &memory) {
                Ok(()) => Err(error),
                Err(cleanup) => Err(Error::combine(vec![error, cleanup]).unwrap()),
            };
        }

        Ok(storage)
    }

    /// Returns the shared address while this allocation is live.
    pub(super) fn address(&self) -> u64 {
        self.address
    }

    /// Releases a completed pair's mapping at most once, including after a cleanup failure.
    pub(super) fn release(&mut self, driver: &CudaDriver) -> Result<(), Error> {
        let api = driver.api();
        self.free(api, &api.virtual_memory_api()?)
    }

    /// Installs one allocation over the full reservation and relinquishes its temporary creation handle.
    fn map(
        &mut self,
        api: &ffi::Api,
        memory: &ffi::VirtualMemoryApi,
        properties: &ffi::CudaMemoryAllocationProperties,
        peer: i32,
        permissions: [u32; 2],
    ) -> Result<(), Error> {
        if self.address == 0 {
            return Err(Error::internal("the CUDA driver reserved a null peer address"));
        }

        let mut handle = 0;

        // SAFETY: The size was rounded for these exact properties and the handle output slot is live.
        api.validate_status(unsafe { (memory.create())(&mut handle, self.bytes, properties, 0) }, "cuMemCreate")?;

        // SAFETY: This reservation and allocation are fresh, aligned and exactly the same size. A successful map
        // retains the backing storage independently of the handle, so release the handle on both paths.
        let result = unsafe { (memory.map())(self.address, self.bytes, 0, handle, 0) };
        self.mapped = result == ffi::SUCCESS;
        let mapped = api.validate_status(result, "cuMemMap");

        // SAFETY: The creation handle is ours and has not yet been released.
        let released = api.validate_status(unsafe { (memory.release())(handle) }, "cuMemRelease");
        if let Some(error) = Error::combine([mapped, released].into_iter().filter_map(Result::err).collect()) {
            return Err(error);
        }

        let permissions = [
            ffi::CudaMemoryAccessDescriptor {
                location_type: ffi::MEMORY_LOCATION_TYPE_DEVICE,
                device: properties.device,
                flags: permissions[0],
            },
            ffi::CudaMemoryAccessDescriptor {
                location_type: ffi::MEMORY_LOCATION_TYPE_DEVICE,
                device: peer,
                flags: permissions[1],
            },
        ];

        // SAFETY: The full range is mapped. The descriptor count matches the live array.
        api.validate_status(
            unsafe { (memory.set_access())(self.address, self.bytes, permissions.as_ptr(), permissions.len()) },
            "cuMemSetAccess",
        )
    }

    /// Frees the exact original range. A failed unmap leaves ownership uncertain, so retain the reservation.
    fn free(&mut self, api: &ffi::Api, memory: &ffi::VirtualMemoryApi) -> Result<(), Error> {
        let bytes = std::mem::take(&mut self.bytes);
        if bytes == 0 {
            return Ok(());
        }

        let address = std::mem::take(&mut self.address);
        if self.mapped {
            // SAFETY: The pair has completed or no launch used this mapping. Unmap the entire range exactly once.
            api.validate_status(unsafe { (memory.unmap())(address, bytes) }, "cuMemUnmap")?;
        }

        // SAFETY: This reservation is no longer mapped and the original base and size are unchanged.
        api.validate_status(unsafe { (memory.free())(address, bytes) }, "cuMemAddressFree")
    }
}

/// Checks the kernel target and both access directions before allocating storage. CUDA's peer query does not identify
/// the interconnect, so the caller must separately establish that the devices share an NVLink fabric.
pub(super) fn validate_pair(driver: &CudaDriver, devices: [i32; 2], target: &str) -> Result<(), Error> {
    if devices[0] == devices[1] || devices.iter().any(|&device| device < 0) {
        return Err(Error::invalid_argument("expected two distinct nonnegative CUDA device ordinals"));
    }

    let api = driver.api();
    let memory = api.virtual_memory_api()?;

    for [device, peer] in [devices, [devices[1], devices[0]]] {
        let capability = driver.device_compute_capability(device)?;
        if !matches!((capability.major(), capability.minor()), (10, 0 | 3)) {
            return Err(Error::unavailable("cuTile peer access requires compute capability 10.0 or 10.3"));
        }
        if capability.architecture() != target {
            return Err(Error::invalid_argument("both devices must match the cuTile peer kernel target"));
        }

        let mut supported = 0;

        // SAFETY: The driver validates both device ordinals. The output slot remains live through both queries.
        api.validate_status(
            unsafe {
                (api.device_get_attribute())(
                    &mut supported,
                    ffi::DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                    device,
                )
            },
            "cuDeviceGetAttribute",
        )?;
        if supported != 1 {
            return Err(Error::unavailable("peer storage requires CUDA virtual memory management on both devices"));
        }

        // SAFETY: The output slot is live and the two ordinals are distinct.
        api.validate_status(
            unsafe { (memory.can_access_peer())(&mut supported, device, peer) },
            "cuDeviceCanAccessPeer",
        )?;
        if supported != 1 {
            return Err(Error::unavailable("cuTile peer kernels require bidirectional device access"));
        }
    }

    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use std::ffi::c_void;

    use pretty_assertions::assert_eq;

    use crate::drivers::tests::{calls, fail, graph_driver, record, test_driver};
    use crate::tests::test_artifact;

    use super::*;

    /// Extends the driver fixture with memory management for one physical allocation.
    pub(crate) fn resolve(name: &[u8]) -> Option<*mut c_void> {
        Some(match name {
            b"cuDeviceCanAccessPeer" => can_access_peer as ffi::CuDeviceCanAccessPeer as *mut c_void,
            b"cuMemGetAllocationGranularity" => granularity as *mut c_void,
            b"cuMemAddressReserve" => reserve as *mut c_void,
            b"cuMemAddressFree" => free as *mut c_void,
            b"cuMemCreate" => create as *mut c_void,
            b"cuMemRelease" => release as *mut c_void,
            b"cuMemMap" => map as *mut c_void,
            b"cuMemSetAccess" => set_access as *mut c_void,
            b"cuMemsetD8Async" => fill as *mut c_void,
            b"cuMemUnmap" => unmap as *mut c_void,
            _ => return None,
        })
    }

    /// Device 3 cannot read its peer, even though the reverse direction works.
    unsafe extern "C" fn can_access_peer(accessible: *mut i32, device: i32, _peer: i32) -> i32 {
        // SAFETY: The caller supplies a live output slot.
        unsafe { *accessible = i32::from(device != 3) };
        record("cuDeviceCanAccessPeer")
    }

    /// Uses a fixed page size and rejects queries for a different allocation type.
    unsafe extern "C" fn granularity(
        size: *mut usize,
        properties: *const ffi::CudaMemoryAllocationProperties,
        option: u32,
    ) -> i32 {
        // SAFETY: The resolver is used only by `Storage::new`, which supplies both slots.
        unsafe {
            *size = 4096;
            if option != 0 || (*properties).allocation_type != 1 || (*properties).device != 2 {
                return 1;
            }
        }
        record("cuMemGetAllocationGranularity")
    }

    /// The one-page fixture reports a null base on success. The normal case rounds 4097 bytes to two pages.
    unsafe extern "C" fn reserve(address: *mut u64, size: usize, alignment: usize, hint: u64, flags: u64) -> i32 {
        if (alignment, hint, flags) != (4096, 0, 0) {
            return 1;
        }

        let base = match size {
            4096 => 0,
            8192 => 0x10000,
            _ => return 1,
        };

        // SAFETY: The caller provides a writable output slot.
        unsafe { *address = base };
        record("cuMemAddressReserve")
    }

    /// Checks the original reservation is returned intact.
    unsafe extern "C" fn free(address: u64, size: usize) -> i32 {
        if !matches!((address, size), (0, 4096) | (0x10000, 8192)) {
            return 1;
        }
        record("cuMemAddressFree")
    }

    /// Returns a handle for allocation on the test's first rank.
    unsafe extern "C" fn create(
        handle: *mut u64,
        size: usize,
        properties: *const ffi::CudaMemoryAllocationProperties,
        flags: u64,
    ) -> i32 {
        // SAFETY: Both pointers refer to live storage for this call.
        unsafe {
            if (size, (*properties).location_type, (*properties).device, flags) != (8192, 1, 2, 0) {
                return 1;
            }
            *handle = 41;
        }
        record("cuMemCreate")
    }

    /// Discards the creation handle independently of mapping lifetime.
    unsafe extern "C" fn release(handle: u64) -> i32 {
        if handle != 41 {
            return 1;
        }
        record("cuMemRelease")
    }

    /// Accepts only a full mapping at the reserved address.
    unsafe extern "C" fn map(address: u64, size: usize, offset: usize, handle: u64, flags: u64) -> i32 {
        if (address, size, offset, handle, flags) != (0x10000, 8192, 0, 41, 0) {
            return 1;
        }
        record("cuMemMap")
    }

    /// Devices five and six receive input and output access. Device seven shares a flag array with its owner.
    unsafe extern "C" fn set_access(
        address: u64,
        size: usize,
        descriptors: *const ffi::CudaMemoryAccessDescriptor,
        count: usize,
    ) -> i32 {
        if (address, size, count) != (0x10000, 8192, 2) {
            return 1;
        }

        // SAFETY: The caller supplies a live array of two access descriptors.
        let (owner, peer) = unsafe { (&*descriptors, &*descriptors.add(1)) };
        if (owner.location_type, owner.device, peer.location_type) != (1, 2, 1)
            || !matches!((peer.device, owner.flags, peer.flags), (5, 3, 1) | (6, 1, 3) | (7, 3, 3))
        {
            return 1;
        }
        record("cuMemSetAccess")
    }

    /// Checks that only the active flags are cleared on a private stream.
    unsafe extern "C" fn fill(address: u64, value: u8, bytes: usize, stream: *mut ffi::CUstream_st) -> i32 {
        if (address, value, bytes) != (0x10000, 0, 4100) || stream.is_null() {
            return 1;
        }
        record("cuMemsetD8Async")
    }

    /// Unmaps exactly the pages supplied to the map call.
    unsafe extern "C" fn unmap(address: u64, size: usize) -> i32 {
        if (address, size) != (0x10000, 8192) {
            return 1;
        }
        record("cuMemUnmap")
    }

    #[test]
    fn test_storage_new() {
        let driver = test_driver();
        let mut storage = Storage::new(&driver, [2, 5], 4097, KernelParameterAccess::ReadOnly).unwrap();
        assert_eq!(storage.address(), 0x10000);
        assert_eq!(
            calls(),
            [
                "cuMemGetAllocationGranularity",
                "cuMemAddressReserve",
                "cuMemCreate",
                "cuMemMap",
                "cuMemRelease",
                "cuMemSetAccess",
            ],
        );

        assert_eq!(storage.release(&driver), Ok(()));
        assert_eq!(storage.release(&driver), Ok(()));
        assert_eq!(calls()[6..], ["cuMemUnmap", "cuMemAddressFree"]);
    }

    #[test]
    fn test_storage_new_output() {
        let driver = test_driver();
        let mut output = Storage::new(&driver, [2, 6], 4097, KernelParameterAccess::WriteOnly).unwrap();
        assert_eq!(output.release(&driver), Ok(()));
        assert!(matches!(Storage::new(&driver, [2, 6], 4097, KernelParameterAccess::ReadWrite),
            Err(Error::InvalidArgument { message, .. }) if message == "a peer mapping requires one writer"));
    }

    #[test]
    fn test_storage_new_null_address() {
        let driver = test_driver();
        assert!(matches!(
            Storage::new(&driver, [2, 5], 4096, KernelParameterAccess::ReadOnly),
            Err(Error::Internal { message, .. })
                if message == "the CUDA driver reserved a null peer address",
        ));
        assert_eq!(calls(), ["cuMemGetAllocationGranularity", "cuMemAddressReserve", "cuMemAddressFree"]);
    }

    #[test]
    fn test_storage_new_invalid_size() {
        let driver = test_driver();
        assert!(matches!(
            Storage::new(&driver, [2, 5], 0, KernelParameterAccess::ReadOnly),
            Err(Error::InvalidArgument { message, .. })
                if message == "peer storage requires a nonempty allocation",
        ));
        assert!(matches!(
            Storage::new(&driver, [2, 5], usize::MAX, KernelParameterAccess::ReadOnly),
            Err(Error::InvalidArgument { message, .. })
                if message == "peer storage size overflows after alignment",
        ));
        assert_eq!(calls(), ["cuMemGetAllocationGranularity"]);
    }

    #[test]
    fn test_storage_new_rollback() {
        let driver = test_driver();
        fail("cuMemMap", [1]);
        assert!(matches!(
            Storage::new(&driver, [2, 5], 4097, KernelParameterAccess::ReadOnly),
            Err(Error::Driver { operation, code: 1, .. })
                if operation == "cuMemMap",
        ));
        assert_eq!(calls()[3..], ["cuMemMap", "cuMemRelease", "cuMemAddressFree"]);

        let driver = test_driver();
        fail("cuMemRelease", [2]);
        assert!(matches!(
            Storage::new(&driver, [2, 5], 4097, KernelParameterAccess::ReadOnly),
            Err(Error::Driver { operation, code: 2, .. })
                if operation == "cuMemRelease",
        ));
        assert_eq!(calls()[4..], ["cuMemRelease", "cuMemUnmap", "cuMemAddressFree"]);

        let driver = test_driver();
        fail("cuMemSetAccess", [1]);
        fail("cuMemUnmap", [2]);
        assert!(matches!(
            Storage::new(&driver, [2, 5], 4097, KernelParameterAccess::ReadOnly),
            Err(Error::Multiple { errors })
                if matches!(errors.as_slice(), [Error::Driver { code: 1, .. }, Error::Driver { code: 2, .. }]),
        ));
        assert_eq!(calls()[5..], ["cuMemSetAccess", "cuMemUnmap"]);
    }

    #[test]
    fn test_storage_flags() {
        let driver = test_driver();
        let mut flags = Storage::flags(&driver, [2, 7], 4100).unwrap();
        let memory = driver.api().virtual_memory_api().unwrap();

        // SAFETY: The test driver checks only the stream identity and allocation bounds.
        let status = unsafe { (memory.fill())(flags.address(), 0, 4100, std::ptr::dangling_mut()) };
        assert_eq!(status, ffi::SUCCESS);
        assert_eq!(flags.release(&driver), Ok(()));
        assert_eq!(calls()[5..], ["cuMemSetAccess", "cuMemsetD8Async", "cuMemUnmap", "cuMemAddressFree"]);
    }

    #[test]
    fn test_validate_pair() {
        let driver = test_driver();
        for devices in [[-1, 0], [0, -1], [1, 1]] {
            assert!(matches!(validate_pair(&driver, devices, "sm_100"), Err(Error::InvalidArgument { message, .. })
                if message == "expected two distinct nonnegative CUDA device ordinals"));
        }
        assert!(calls().is_empty());

        assert!(matches!(validate_pair(&driver, [2, 5], "sm_90"), Err(Error::Unavailable { message, .. })
            if message == "cuTile peer access requires compute capability 10.0 or 10.3"));

        let driver = graph_driver(&test_artifact(vec![]));
        assert_eq!(validate_pair(&driver, [2, 5], "sm_100"), Ok(()));
        assert!(matches!(validate_pair(&driver, [2, 5], "sm_103"), Err(Error::InvalidArgument { message, .. })
            if message == "both devices must match the cuTile peer kernel target"));
        assert!(matches!(validate_pair(&driver, [2, 3], "sm_100"), Err(Error::Unavailable { message, .. })
            if message == "cuTile peer kernels require bidirectional device access"));
    }
}
