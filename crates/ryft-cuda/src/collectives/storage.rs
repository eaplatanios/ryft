//! Virtual memory shared by a group of CUDA devices.
//!
//! All contexts use one address for each allocation. Only the owner can write its local inputs. For an unchunked gather
//! the owner copies each remote shard into a disjoint region of its own allocation. All peers can read it. Only the
//! preceding rank can write a peer output. On a pair, the owner initializes staging flags before launch and only
//! the sender can set them during execution. Uploads finish before any launch and readback starts after all kernels
//! complete. Unknown completion leaves the mapping intact until process exit.
//!
//! A [multicast object](Multicast) maps one address across all devices. A reduction reads contributions uploaded
//! through the local mappings. An output writes disjoint shards through the multicast address and each device reads
//! back the full result through its local mapping. Every member joins before the first binding. CUDA can block a bind
//! or map until all devices join the [team](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MULTICAST.html).

use ryft_kernels::KernelParameterAccess;

use crate::drivers::{CudaDriver, CudaDriverApi};
use crate::{Error, ffi};

/// A reserved address range and its physical backing. The group coordinates release explicitly because destroying one
/// rank alone cannot establish that every peer has finished reading.
pub(super) struct Storage {
    /// Device address common to the owner and all peers.
    address: u64,

    /// Size of the reservation rounded up to the device allocation granularity.
    bytes: usize,

    /// A mapped reservation must be unmapped before its address range can be freed.
    mapped: bool,
}

impl Storage {
    /// Allocates on the given owner rank. Inputs are readable on every rank. Only the preceding rank can write an
    /// output, and the owner reads it after all launches complete. Retain every context until release.
    pub(super) fn new(
        driver: &CudaDriver,
        devices: &[i32],
        owner: usize,
        bytes: usize,
        access: KernelParameterAccess,
    ) -> Result<Self, Error> {
        match access {
            KernelParameterAccess::ReadOnly => {
                let permissions = [ffi::MEMORY_ACCESS_READ_WRITE, ffi::MEMORY_ACCESS_READ];
                Self::allocate(driver, devices, owner, bytes, 1, permissions)
            }
            KernelParameterAccess::WriteOnly if devices.len() >= 2 => {
                let writer = (owner + devices.len() - 1) % devices.len();
                let permissions = [ffi::MEMORY_ACCESS_READ, ffi::MEMORY_ACCESS_READ_WRITE];
                Self::allocate(driver, &[devices[owner], devices[writer]], 0, bytes, 1, permissions)
            }
            KernelParameterAccess::WriteOnly | KernelParameterAccess::ReadWrite => {
                Err(Error::invalid_argument("a peer mapping requires one writer"))
            }
        }
    }

    /// Both devices can write. The owner and peer write disjoint shards of a gathered input and update publication
    /// flags in separate stream phases.
    pub(super) fn bidirectional(
        driver: &CudaDriver,
        devices: &[i32],
        owner: usize,
        bytes: usize,
    ) -> Result<Self, Error> {
        if devices.len() != 2 {
            return Err(Error::invalid_argument("staged peer mappings require two devices"));
        }
        Self::allocate(driver, devices, owner, bytes, 1, [ffi::MEMORY_ACCESS_READ_WRITE; 2])
    }

    /// Reserves a single range of device addresses and maps it with the selected access on each device.
    fn allocate(
        driver: &CudaDriver,
        devices: &[i32],
        owner: usize,
        bytes: usize,
        alignment: usize,
        permissions: [u32; 2],
    ) -> Result<Self, Error> {
        if bytes == 0 {
            return Err(Error::invalid_argument("peer storage requires a non-empty allocation"));
        }

        let api = driver.api();
        let memory = api.virtual_memory_api()?;
        let properties = ffi::CudaMemoryAllocationProperties {
            allocation_type: ffi::MEMORY_ALLOCATION_TYPE_PINNED,
            location_type: ffi::MEMORY_LOCATION_TYPE_DEVICE,
            device: devices[owner],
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

        let mut storage = Self::reserve(api, &memory, bytes, granularity.max(alignment))?;
        if let Err(error) = storage.map(api, &memory, &properties, devices, permissions) {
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

    /// Releases a completed group's mapping at most once, including after a cleanup failure.
    pub(super) fn release(&mut self, driver: &CudaDriver) -> Result<(), Error> {
        let api = driver.api();
        self.free(api, &api.virtual_memory_api()?)
    }

    /// Reserves a range aligned to both the physical allocation and any multicast binding.
    fn reserve(api: &ffi::Api, memory: &ffi::VirtualMemoryApi, bytes: usize, alignment: usize) -> Result<Self, Error> {
        let bytes = bytes
            .checked_next_multiple_of(alignment)
            .ok_or_else(|| Error::invalid_argument("peer storage size overflows after alignment"))?;
        let mut address = 0;

        // SAFETY: Both size and alignment satisfy the allocation granularity. No fixed address is requested.
        api.validate_status(
            unsafe { (memory.reserve())(&mut address, bytes, alignment, 0, 0) },
            "cuMemAddressReserve",
        )?;

        let mut storage = Self { address, bytes, mapped: false };
        if address == 0 {
            let error = Error::internal("the CUDA driver reserved a null peer address");
            return match storage.free(api, memory) {
                Ok(()) => Err(error),
                Err(cleanup) => Err(Error::combine(vec![error, cleanup]).unwrap()),
            };
        }

        Ok(storage)
    }

    /// Installs one allocation over the full reservation and relinquishes its temporary creation handle.
    fn map(
        &mut self,
        api: &ffi::Api,
        memory: &ffi::VirtualMemoryApi,
        properties: &ffi::CudaMemoryAllocationProperties,
        devices: &[i32],
        permissions: [u32; 2],
    ) -> Result<(), Error> {
        let mut handle = 0;

        // SAFETY: The size was rounded for these exact properties and the handle output slot is live.
        api.validate_status(unsafe { (memory.create())(&mut handle, self.bytes, properties, 0) }, "cuMemCreate")?;

        // Mapping retains the backing storage independently. Release the creation handle on both paths.
        let mapped = self.map_handle(api, memory, handle);

        // SAFETY: The creation handle is ours and has not yet been released.
        let released = api.validate_status(unsafe { (memory.release())(handle) }, "cuMemRelease");
        if let Some(error) = Error::combine([mapped, released].into_iter().filter_map(Result::err).collect()) {
            return Err(error);
        }

        let [local, remote] = permissions;
        let permissions = devices
            .iter()
            .map(|&device| ffi::CudaMemoryAccessDescriptor {
                location_type: ffi::MEMORY_LOCATION_TYPE_DEVICE,
                device,
                flags: if device == properties.device { local } else { remote },
            })
            .collect::<Vec<_>>();

        self.set_access(api, memory, &permissions)
    }

    /// Maps an owned allocation or multicast handle without consuming the reference held by the caller.
    fn map_handle(&mut self, api: &ffi::Api, memory: &ffi::VirtualMemoryApi, handle: u64) -> Result<(), Error> {
        // SAFETY: The fresh reservation matches the full size and alignment of this live handle.
        let result = unsafe { (memory.map())(self.address, self.bytes, 0, handle, 0) };
        self.mapped = result == ffi::SUCCESS;
        api.validate_status(result, "cuMemMap")
    }

    /// Grants access to the entire mapped range on the specified devices.
    fn set_access(
        &self,
        api: &ffi::Api,
        memory: &ffi::VirtualMemoryApi,
        permissions: &[ffi::CudaMemoryAccessDescriptor],
    ) -> Result<(), Error> {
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
            // SAFETY: All ranks have completed or no launch used this mapping. Unmap the entire range exactly once.
            api.validate_status(unsafe { (memory.unmap())(address, bytes) }, "cuMemUnmap")?;
        }

        // SAFETY: This reservation is no longer mapped and the original base and size are unchanged.
        api.validate_status(unsafe { (memory.free())(address, bytes) }, "cuMemAddressFree")
    }
}

/// One multicast mapping and a separate local mapping per device. Only one of the two aliases is writable. The handle
/// outlives all bindings. The launcher retains every primary context until teardown is complete.
pub(super) struct Multicast {
    /// Driver entry points used only for multicast bindings.
    functions: ffi::MulticastApi,

    /// Reference returned by `cuMulticastCreate`. Mapping this object retains an additional reference.
    handle: u64,

    /// Shared virtual address for the kernel.
    view: Storage,

    /// Device ordinals and local mappings for host transfers in rank order.
    members: Vec<(i32, Storage)>,

    /// Number of successful bindings. During rollback the final allocation may still be unbound.
    bound: usize,
}

impl Multicast {
    /// Creates a multicast view over equally sized local allocations. The caller supplies the checked rank order,
    /// the kernel's access to the multicast view and a way to select each retained context.
    pub(super) fn new(
        driver: &CudaDriver,
        memory: &ffi::VirtualMemoryApi,
        devices: &[i32],
        bytes: usize,
        access: KernelParameterAccess,
        select: impl Fn(usize) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let (local_access, multicast_access) = match access {
            KernelParameterAccess::ReadOnly => (ffi::MEMORY_ACCESS_READ_WRITE, ffi::MEMORY_ACCESS_READ),
            KernelParameterAccess::WriteOnly => (ffi::MEMORY_ACCESS_READ, ffi::MEMORY_ACCESS_READ_WRITE),
            KernelParameterAccess::ReadWrite => {
                return Err(Error::invalid_argument(
                    "a multicast mapping requires a read-only or write-only parameter",
                ));
            }
        };

        let api = driver.api();
        let functions = api.multicast_api()?;
        for &device in devices {
            let mut supported = 0;
            // SAFETY: Every ordinal passed device validation and the output slot lives through the query.
            api.validate_status(
                unsafe {
                    (api.device_get_attribute())(&mut supported, ffi::DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, device)
                },
                "cuDeviceGetAttribute",
            )?;
            if supported != 1 {
                return Err(Error::unavailable(format!("CUDA device {device} does not support multicast")));
            }
        }

        select(0)?;
        let mut properties =
            ffi::CudaMulticastProperties { devices: devices.len() as u32, bytes, ..Default::default() };
        let mut alignment = 0;

        // SAFETY: The group has at most eight devices. The input and output slots are valid through the call.
        api.validate_status(
            unsafe { (functions.granularity())(&mut alignment, &properties, ffi::MULTICAST_GRANULARITY_MINIMUM) },
            "cuMulticastGetGranularity",
        )?;

        if !alignment.is_power_of_two() {
            return Err(Error::internal("the CUDA driver returned an invalid multicast granularity"));
        }

        let mut view = Storage::reserve(api, memory, bytes, alignment)?;
        properties.bytes = view.bytes;
        let mut handle = 0;

        // SAFETY: The object size meets the required granularity. The handle is owned only on success.
        let status = unsafe { (functions.create())(&mut handle, &properties) };
        if let Err(error) = api.validate_status(status, "cuMulticastCreate") {
            return match view.free(api, memory) {
                Ok(()) => Err(error),
                Err(cleanup) => Err(Error::combine(vec![error, cleanup]).unwrap()),
            };
        }

        let mut group = Self { functions, handle, view, members: Vec::with_capacity(devices.len()), bound: 0 };
        let result = (|| {
            // A bind can block until every device has joined. Complete this loop before touching any binding.
            for (rank, &device) in devices.iter().enumerate() {
                select(rank)?;
                // SAFETY: The handle is live. Each distinct device joins exactly once.
                api.validate_status(unsafe { (group.functions.add_device())(handle, device) }, "cuMulticastAddDevice")?;
            }

            for (rank, &device) in devices.iter().enumerate() {
                select(rank)?;
                let local = Storage::allocate(driver, &[device], 0, group.view.bytes, alignment, [local_access; 2])?;
                let address = local.address();
                group.members.push((device, local));

                // SAFETY: The allocation is local to this member and maps at least the full object size. The address
                // and length satisfy both allocation and multicast granularity.
                api.validate_status(
                    unsafe { (group.functions.bind())(handle, 0, address, group.view.bytes, 0) },
                    "cuMulticastBindAddr",
                )?;

                group.bound += 1;
            }

            group.view.map_handle(api, memory, handle)?;
            for (rank, &device) in devices.iter().enumerate() {
                select(rank)?;
                let access = ffi::CudaMemoryAccessDescriptor {
                    location_type: ffi::MEMORY_LOCATION_TYPE_DEVICE,
                    device,
                    flags: multicast_access,
                };
                group.view.set_access(api, memory, &[access])?;
            }

            Ok(())
        })();

        if let Err(error) = result {
            return match group.release(driver, memory, select) {
                Ok(()) => Err(error),
                Err(cleanup) => Err(Error::combine(vec![error, cleanup]).unwrap()),
            };
        }

        Ok(group)
    }

    /// Returns the base of the multicast view shared by all ranks.
    pub(super) fn address(&self) -> u64 {
        self.view.address()
    }

    /// Returns the address for one rank's upload or readback.
    pub(super) fn local(&self, rank: usize) -> u64 {
        self.members[rank].1.address()
    }

    /// Drops the shared mapping before unbinding each local allocation. A failed acquisition owns only the successful
    /// prefix of bindings. All independent cleanup attempts precede release of the object itself.
    pub(super) fn release(
        mut self,
        driver: &CudaDriver,
        memory: &ffi::VirtualMemoryApi,
        select: impl Fn(usize) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let api = driver.api();
        let bytes = self.view.bytes;
        let mut errors = Vec::new();
        let mut record = |result: Result<(), Error>| {
            if let Err(error) = result {
                errors.push(error);
            }
        };

        record(select(0));
        record(self.view.free(api, memory));
        for (rank, (device, mut local)) in self.members.into_iter().enumerate() {
            record(select(rank));
            if rank < self.bound {
                // SAFETY: This ordinal owns a successful binding of the entire object. No grid is live.
                let status = unsafe { (self.functions.unbind())(self.handle, device, 0, bytes) };
                record(api.validate_status(status, "cuMulticastUnbind"));
            }
            record(local.free(api, memory));
        }

        // SAFETY: The original creation handle remains ours through the last unbind attempt.
        record(api.validate_status(unsafe { (memory.release())(self.handle) }, "cuMemRelease"));
        Error::combine(errors).map_or(Ok(()), Err)
    }
}

/// Checks each device against the kernel target and each directed peer connection before allocating storage.
/// CUDA's peer query does not identify the interconnect, so the caller must separately establish an NVLink fabric.
pub(super) fn validate_devices(driver: &CudaDriver, devices: &[i32], target: &str) -> Result<(), Error> {
    if devices.iter().enumerate().any(|(index, &device)| device < 0 || devices[..index].contains(&device)) {
        return Err(Error::invalid_argument("expected distinct non-negative CUDA device ordinals"));
    }

    let api = driver.api();
    let memory = api.virtual_memory_api()?;

    for &device in devices {
        let capability = driver.device_compute_capability(device)?;
        if !matches!((capability.major(), capability.minor()), (10, 0 | 3)) {
            return Err(Error::unavailable("cuTile peer access requires compute capability 10.0 or 10.3"));
        }

        // An architecture-specific image requires the exact same major and minor revision on every rank.
        if capability.architecture() != target.strip_suffix('a').unwrap_or(target) {
            return Err(Error::invalid_argument("all devices must match the cuTile peer kernel target"));
        }

        let mut supported = 0;

        // SAFETY: The driver validates the device ordinal. The output slot remains live through the query.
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
            return Err(Error::unavailable("peer storage requires CUDA virtual memory management on all devices"));
        }

        for &peer in devices {
            if device == peer {
                continue;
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
    }

    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::RefCell;
    use std::ffi::c_void;

    use pretty_assertions::assert_eq;

    use crate::drivers::tests::{calls, fail, graph_driver, record, test_driver};
    use crate::tests::test_artifact;

    use super::*;

    /// Extends the driver fixture with virtual memory and multicast mappings.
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
            b"cuMulticastGetGranularity" => multicast_granularity as *mut c_void,
            b"cuMulticastCreate" => multicast_create as *mut c_void,
            b"cuMulticastAddDevice" => multicast_add as *mut c_void,
            b"cuMulticastBindAddr" => multicast_bind as *mut c_void,
            b"cuMulticastUnbind" => multicast_unbind as *mut c_void,
            _ => return None,
        })
    }

    /// Device 3 cannot read device 2, even though the reverse direction works.
    unsafe extern "C" fn can_access_peer(accessible: *mut i32, device: i32, peer: i32) -> i32 {
        // SAFETY: The caller supplies a live output slot.
        unsafe { *accessible = i32::from(device != peer && (device, peer) != (3, 2)) };
        record("cuDeviceCanAccessPeer")
    }

    /// Uses a fixed page size and rejects queries for a different allocation type.
    unsafe extern "C" fn granularity(
        size: *mut usize,
        properties: *const ffi::CudaMemoryAllocationProperties,
        option: u32,
    ) -> i32 {
        // SAFETY: The allocator supplies both slots.
        unsafe {
            *size = 4096;
            if option != 0 || (*properties).allocation_type != 1 || !matches!((*properties).device, 2 | 5) {
                return 1;
            }
        }
        record("cuMemGetAllocationGranularity")
    }

    /// The one-page fixture reports a null base on success. The normal case rounds 4097 bytes to two pages.
    unsafe extern "C" fn reserve(address: *mut u64, size: usize, alignment: usize, hint: u64, flags: u64) -> i32 {
        let base = match (size, alignment, hint, flags) {
            (4096, 4096, 0, 0) => 0,
            (8192, 4096, 0, 0) => 0x10000,
            (16384, 16384, 0, 0) => {
                let index = calls().iter().filter(|&&call| call == "cuMemAddressReserve").count();
                0x20000 + 0x10000 * index as u64
            }
            _ => return 1,
        };

        // SAFETY: The caller provides a writable output slot.
        unsafe { *address = base };
        record("cuMemAddressReserve")
    }

    /// Checks the original reservation is returned intact.
    unsafe extern "C" fn free(address: u64, size: usize) -> i32 {
        if !matches!((address, size), (0, 4096) | (0x10000, 8192) | (0x20000 | 0x30000 | 0x40000, 16384)) {
            return 1;
        }
        record("cuMemAddressFree")
    }

    /// Returns a handle unique to the size and physical device of the allocation.
    unsafe extern "C" fn create(
        handle: *mut u64,
        size: usize,
        properties: *const ffi::CudaMemoryAllocationProperties,
        flags: u64,
    ) -> i32 {
        // SAFETY: Both pointers refer to live storage for this call.
        unsafe {
            *handle = match (size, (*properties).location_type, (*properties).device, flags) {
                (8192, 1, 2, 0) => 41,
                (16384, 1, 5, 0) => 42,
                (16384, 1, 2, 0) => 43,
                _ => return 1,
            };
        }
        record("cuMemCreate")
    }

    /// Discards the creation handle independently of mapping lifetime.
    unsafe extern "C" fn release(handle: u64) -> i32 {
        if !matches!(handle, 41..=43 | 71) {
            return 1;
        }
        record("cuMemRelease")
    }

    /// Accepts only a full mapping at the reserved address.
    unsafe extern "C" fn map(address: u64, size: usize, offset: usize, handle: u64, flags: u64) -> i32 {
        if !matches!(
            (address, size, offset, handle, flags),
            (0x10000, 8192, 0, 41, 0)
                | (0x20000, 16384, 0, 71, 0)
                | (0x30000, 16384, 0, 42, 0)
                | (0x40000, 16384, 0, 43, 0)
        ) {
            return 1;
        }
        record("cuMemMap")
    }

    /// Distinguishes the permissions of a multicast output from those of a summed input on both aliases.
    unsafe extern "C" fn set_access(
        address: u64,
        size: usize,
        descriptors: *const ffi::CudaMemoryAccessDescriptor,
        count: usize,
    ) -> i32 {
        // SAFETY: The caller supplies a live array of exactly `count` descriptors.
        let devices = unsafe { std::slice::from_raw_parts(descriptors, count) }
            .iter()
            .map(|descriptor| (descriptor.location_type, descriptor.device, descriptor.flags))
            .collect::<Vec<_>>();
        match (address, size, devices.as_slice()) {
            (0x10000, 8192, [(1, 2, 3), (1, 5, 1)])
            | (0x10000, 8192, [(1, 2, 1), (1, 6, 3)])
            | (0x10000, 8192, [(1, 2, 3), (1, 7, 3)])
            | (0x10000, 8192, [(1, 7, 1), (1, 6, 1), (1, 2, 3), (1, 5, 1)]) => record("cuMemSetAccess"),
            (0x20000, 16384, [(1, 5 | 2, 1)]) | (0x30000, 16384, [(1, 5, 3)]) | (0x40000, 16384, [(1, 2, 3)]) => {
                record("cuMemSetAccess(sum)")
            }
            (0x20000, 16384, [(1, 5 | 2, 3)]) | (0x30000, 16384, [(1, 5, 1)]) | (0x40000, 16384, [(1, 2, 1)]) => {
                record("cuMemSetAccess(output)")
            }
            _ => 1,
        }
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
        if !matches!((address, size), (0x10000, 8192) | (0x20000 | 0x30000 | 0x40000, 16384)) {
            return 1;
        }
        record("cuMemUnmap")
    }

    /// The multicast view and both unicast allocations require four pages of alignment.
    unsafe extern "C" fn multicast_granularity(
        size: *mut usize,
        properties: *const ffi::CudaMulticastProperties,
        option: u32,
    ) -> i32 {
        // SAFETY: The launcher supplies a live input and output slot.
        unsafe {
            if (*properties).devices != 2 || (*properties).bytes != 4097 || option != 0 {
                return 1;
            }
            *size = 16384;
        }
        record("cuMulticastGetGranularity")
    }

    /// Rejects any handle export request or size that does not match the rounded allocation.
    unsafe extern "C" fn multicast_create(handle: *mut u64, properties: *const ffi::CudaMulticastProperties) -> i32 {
        // SAFETY: The launcher supplies a live input and output slot.
        unsafe {
            let properties = &*properties;
            if (properties.devices, properties.bytes, properties.handle_types, properties.flags) != (2, 16384, 0, 0) {
                return 1;
            }
            *handle = 71;
        }
        record("cuMulticastCreate")
    }

    /// Adds devices in the reversed order used by the multicast fixture.
    unsafe extern "C" fn multicast_add(handle: u64, device: i32) -> i32 {
        let count = calls().iter().filter(|&&call| call == "cuMulticastAddDevice").count();
        if !matches!((handle, count, device), (71, 0, 5) | (71, 1, 2)) {
            return 1;
        }
        record("cuMulticastAddDevice")
    }

    /// A real bind could block indefinitely if the second device has not joined.
    unsafe extern "C" fn multicast_bind(handle: u64, offset: usize, address: u64, size: usize, flags: u64) -> i32 {
        if (handle, offset, size, flags) != (71, 0, 16384, 0)
            || !matches!(address, 0x30000 | 0x40000)
            || calls().iter().filter(|&&call| call == "cuMulticastAddDevice").count() != 2
        {
            return 1;
        }
        record("cuMulticastBindAddr")
    }

    /// Checks which allocations are unbound, including after a failure on the second binding.
    unsafe extern "C" fn multicast_unbind(handle: u64, device: i32, offset: usize, size: usize) -> i32 {
        let count = calls().iter().filter(|&&call| call == "cuMulticastUnbind").count();
        if (handle, offset, size) != (71, 0, 16384) || !matches!((count, device), (0, 5) | (1, 2)) {
            return 1;
        }
        record("cuMulticastUnbind")
    }

    #[test]
    fn test_storage_new() {
        let driver = test_driver();
        let mut storage = Storage::new(&driver, &[2, 5], 0, 4097, KernelParameterAccess::ReadOnly).unwrap();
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
    fn test_storage_new_group() {
        let driver = test_driver();
        let devices = [7, 6, 2, 5];
        assert!(matches!(Storage::bidirectional(&driver, &devices, 2, 4097),
            Err(Error::InvalidArgument { message, .. }) if message == "staged peer mappings require two devices"));
        assert!(calls().is_empty());

        let mut storage = Storage::new(&driver, &devices, 2, 4097, KernelParameterAccess::ReadOnly).unwrap();
        assert_eq!(storage.release(&driver), Ok(()));
        assert_eq!(calls()[5..], ["cuMemSetAccess", "cuMemUnmap", "cuMemAddressFree"]);
    }

    #[test]
    fn test_storage_new_output() {
        // In each ordering the driver must grant device 2 read access and device 6 exclusive write access.
        for (devices, owner) in [(&[2, 6][..], 0), (&[7, 6, 2, 5], 2), (&[2, 5, 6], 0)] {
            let driver = test_driver();
            let mut output = Storage::new(&driver, devices, owner, 4097, KernelParameterAccess::WriteOnly).unwrap();
            assert_eq!(output.release(&driver), Ok(()));
        }

        let driver = test_driver();
        assert!(matches!(Storage::new(&driver, &[2, 6], 0, 4097, KernelParameterAccess::ReadWrite),
            Err(Error::InvalidArgument { message, .. }) if message == "a peer mapping requires one writer"));
    }

    #[test]
    fn test_storage_new_null_address() {
        let driver = test_driver();
        assert!(matches!(
            Storage::new(&driver, &[2, 5], 0, 4096, KernelParameterAccess::ReadOnly),
            Err(Error::Internal { message, .. })
                if message == "the CUDA driver reserved a null peer address",
        ));
        assert_eq!(calls(), ["cuMemGetAllocationGranularity", "cuMemAddressReserve", "cuMemAddressFree"]);
    }

    #[test]
    fn test_storage_new_invalid_size() {
        let driver = test_driver();
        assert!(matches!(
            Storage::new(&driver, &[2, 5], 0, 0, KernelParameterAccess::ReadOnly),
            Err(Error::InvalidArgument { message, .. })
                if message == "peer storage requires a non-empty allocation",
        ));
        assert!(matches!(
            Storage::new(&driver, &[2, 5], 0, usize::MAX, KernelParameterAccess::ReadOnly),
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
            Storage::new(&driver, &[2, 5], 0, 4097, KernelParameterAccess::ReadOnly),
            Err(Error::Driver { operation, code: 1, .. })
                if operation == "cuMemMap",
        ));
        assert_eq!(calls()[3..], ["cuMemMap", "cuMemRelease", "cuMemAddressFree"]);

        let driver = test_driver();
        fail("cuMemRelease", [2]);
        assert!(matches!(
            Storage::new(&driver, &[2, 5], 0, 4097, KernelParameterAccess::ReadOnly),
            Err(Error::Driver { operation, code: 2, .. })
                if operation == "cuMemRelease",
        ));
        assert_eq!(calls()[4..], ["cuMemRelease", "cuMemUnmap", "cuMemAddressFree"]);

        let driver = test_driver();
        fail("cuMemSetAccess", [1]);
        fail("cuMemUnmap", [2]);
        assert!(matches!(
            Storage::new(&driver, &[2, 5], 0, 4097, KernelParameterAccess::ReadOnly),
            Err(Error::Multiple { errors })
                if matches!(errors.as_slice(), [Error::Driver { code: 1, .. }, Error::Driver { code: 2, .. }]),
        ));
        assert_eq!(calls()[5..], ["cuMemSetAccess", "cuMemUnmap"]);
    }

    #[test]
    fn test_storage_bidirectional() {
        let driver = test_driver();
        let mut flags = Storage::bidirectional(&driver, &[2, 7], 0, 4100).unwrap();
        let memory = driver.api().virtual_memory_api().unwrap();

        // SAFETY: The test driver checks only the stream identity and allocation bounds.
        let status = unsafe { (memory.fill())(flags.address(), 0, 4100, std::ptr::dangling_mut()) };
        assert_eq!(status, ffi::SUCCESS);
        assert_eq!(flags.release(&driver), Ok(()));
        assert_eq!(calls()[5..], ["cuMemSetAccess", "cuMemsetD8Async", "cuMemUnmap", "cuMemAddressFree"]);
    }

    #[test]
    fn test_multicast_new() {
        let driver = test_driver();
        let memory = driver.api().virtual_memory_api().unwrap();
        let selected = RefCell::new(Vec::new());
        let select = |rank| {
            selected.borrow_mut().push(rank);
            Ok(())
        };
        let group = Multicast::new(&driver, &memory, &[5, 2], 4097, KernelParameterAccess::ReadOnly, select).unwrap();
        assert_eq!(calls().iter().filter(|&&call| call == "cuMemSetAccess(sum)").count(), 4);
        assert_eq!(group.address(), 0x20000);
        assert_eq!(group.local(0), 0x30000);
        assert_eq!(group.local(1), 0x40000);
        assert_eq!(selected.take(), [0, 0, 1, 0, 1, 0, 1]);

        let start = calls().len();
        assert_eq!(group.release(&driver, &memory, select), Ok(()));
        assert_eq!(selected.take(), [0, 0, 1]);
        assert_eq!(
            calls()[start..],
            [
                "cuMemUnmap",
                "cuMemAddressFree",
                "cuMulticastUnbind",
                "cuMemUnmap",
                "cuMemAddressFree",
                "cuMulticastUnbind",
                "cuMemUnmap",
                "cuMemAddressFree",
                "cuMemRelease",
            ],
        );
    }

    #[test]
    fn test_multicast_new_output() {
        let driver = test_driver();
        let memory = driver.api().virtual_memory_api().unwrap();
        let access = KernelParameterAccess::WriteOnly;
        let group = Multicast::new(&driver, &memory, &[5, 2], 4097, access, |_| Ok(())).unwrap();
        assert_eq!(calls().iter().filter(|&&call| call == "cuMemSetAccess(output)").count(), 4);
        assert_eq!(group.release(&driver, &memory, |_| Ok(())), Ok(()));

        // A failure on the final rank must unwind the already mapped multicast view and both backing stores.
        let driver = test_driver();
        let memory = driver.api().virtual_memory_api().unwrap();
        fail("cuMemSetAccess(output)", [0, 0, 0, 1]);
        let result = Multicast::new(&driver, &memory, &[5, 2], 4097, access, |_| Ok(()));
        assert!(matches!(result, Err(Error::Driver { operation, code: 1, .. }) if operation == "cuMemSetAccess"));
        assert_eq!(calls().iter().filter(|&&call| call == "cuMulticastUnbind").count(), 2);
        assert_eq!(calls().iter().filter(|&&call| call == "cuMemAddressFree").count(), 3);
        assert_eq!(calls().last(), Some(&"cuMemRelease"));
    }

    #[test]
    fn test_multicast_new_unsupported() {
        let driver = test_driver();
        let memory = driver.api().virtual_memory_api().unwrap();
        let result = Multicast::new(&driver, &memory, &[5, 2], 4097, KernelParameterAccess::ReadWrite, |_| Ok(()));
        assert!(matches!(result, Err(Error::InvalidArgument { message, .. })
            if message == "a multicast mapping requires a read-only or write-only parameter"));
        assert!(calls().is_empty());

        let result = Multicast::new(&driver, &memory, &[5, 3], 4097, KernelParameterAccess::ReadOnly, |_| {
            panic!("device selected before validation")
        });
        assert!(matches!(result, Err(Error::Unavailable { message, .. })
            if message == "CUDA device 3 does not support multicast"));
        assert_eq!(calls(), ["cuDeviceGetAttribute", "cuDeviceGetAttribute"]);
    }

    #[test]
    fn test_multicast_new_rollback() {
        let driver = test_driver();
        let memory = driver.api().virtual_memory_api().unwrap();
        fail("cuMulticastAddDevice", [0, 1]);
        let result = Multicast::new(&driver, &memory, &[5, 2], 4097, KernelParameterAccess::ReadOnly, |_| Ok(()));
        assert!(matches!(result, Err(Error::Driver { operation, code: 1, .. })
            if operation == "cuMulticastAddDevice"));
        assert_eq!(calls()[5..], ["cuMulticastAddDevice", "cuMulticastAddDevice", "cuMemAddressFree", "cuMemRelease"]);

        let driver = test_driver();
        let memory = driver.api().virtual_memory_api().unwrap();
        fail("cuMulticastBindAddr", [0, 1]);
        fail("cuMulticastUnbind", [2]);
        let result = Multicast::new(&driver, &memory, &[5, 2], 4097, KernelParameterAccess::ReadOnly, |_| Ok(()));
        assert!(matches!(result, Err(Error::Multiple { errors })
            if matches!(errors.as_slice(), [Error::Driver { code: 1, .. }, Error::Driver { code: 2, .. }])));
        let calls = calls();
        assert_eq!(
            calls[calls.len() - 7..],
            [
                "cuMemAddressFree",
                "cuMulticastUnbind",
                "cuMemUnmap",
                "cuMemAddressFree",
                "cuMemUnmap",
                "cuMemAddressFree",
                "cuMemRelease",
            ],
        );
    }

    #[test]
    fn test_validate_devices() {
        let driver = test_driver();
        for devices in [[-1, 0], [0, -1], [1, 1]] {
            assert!(
                matches!(validate_devices(&driver, &devices, "sm_100"), Err(Error::InvalidArgument { message, .. })
                if message == "expected distinct non-negative CUDA device ordinals")
            );
        }
        assert!(calls().is_empty());

        assert!(matches!(validate_devices(&driver, &[2, 5], "sm_90"), Err(Error::Unavailable { message, .. })
            if message == "cuTile peer access requires compute capability 10.0 or 10.3"));

        let driver = graph_driver(&test_artifact(vec![]));
        assert_eq!(validate_devices(&driver, &[2, 5], "sm_100"), Ok(()));
        assert!(matches!(validate_devices(&driver, &[2, 5], "sm_103"), Err(Error::InvalidArgument { message, .. })
            if message == "all devices must match the cuTile peer kernel target"));
        assert!(matches!(validate_devices(&driver, &[2, 3], "sm_100"), Err(Error::Unavailable { message, .. })
            if message == "cuTile peer kernels require bidirectional device access"));
    }

    #[test]
    fn test_validate_devices_group() {
        let driver = graph_driver(&test_artifact(vec![]));
        assert!(matches!(validate_devices(&driver, &[7, 6, 2, 6], "sm_100"),
            Err(Error::InvalidArgument { message, .. })
                if message == "expected distinct non-negative CUDA device ordinals"));
        assert!(calls().is_empty());

        assert_eq!(validate_devices(&driver, &[7, 6, 2, 5], "sm_100"), Ok(()));
        assert_eq!(calls().iter().filter(|&&call| call == "cuDeviceCanAccessPeer").count(), 12);
        assert!(matches!(validate_devices(&driver, &[7, 6, 2, 3], "sm_100"), Err(Error::Unavailable { message, .. })
            if message == "cuTile peer kernels require bidirectional device access"));
    }
}
