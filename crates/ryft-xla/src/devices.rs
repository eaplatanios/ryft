//! PJRT device conversion and memory placement. A `ryft-core` [`Device`] records the device identifier and owning
//! process index. Transfers use the live PJRT device to resolve a [`Memory`] placement to a native memory handle.
//! Note that a [`Device`] is a plain value, so nothing stops a caller from naming one that does not exist. The
//! [`Session`](crate::Session) is the authority on which devices exist: it knows the devices that its PJRT
//! client lists and the devices of other processes that it learned from its distributed runtime (e.g., using
//! [`SessionBuilder::distributed_runtime`](crate::SessionBuilder::distributed_runtime)). Eager placement checks
//! its destination against that inventory. An abstract tracer's destination is checked by the compiling session.
//! Forward source devices are advisory until a transpose uses them as a destination. Obtain devices from
//! [`Session::devices`](crate::Session::devices) and
//! [`Session::addressable_devices`](crate::Session::addressable_devices) rather than constructing them.

use std::borrow::Cow;
use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

use libloading::Library;

use ryft_core::{Device, Memory};
use ryft_pjrt::extensions::ffi::{FfiBuffer, FfiCallFrame, FfiError, FfiStream};
use ryft_pjrt::{Device as PjrtDevice, Memory as PjrtMemory};

use crate::{ArrayError, Error, FromPjrt};

/// Returns whether `devices` contains devices with different [`Device::process_index`] values. An empty collection
/// or a collection whose devices all belong to one process returns `false`.
pub fn devices_span_processes<'a>(devices: impl IntoIterator<Item = &'a Device>) -> bool {
    let mut processes = devices.into_iter().map(Device::process_index);
    let first = processes.next();
    processes.any(|process| Some(process) != first)
}

impl FromPjrt<PjrtDevice<'_>> for Device {
    type Output = Result<Self, ryft_pjrt::Error>;

    #[inline]
    fn from_pjrt(value: PjrtDevice<'_>) -> Self::Output {
        Self::from_pjrt(&value)
    }
}

impl FromPjrt<&PjrtDevice<'_>> for Device {
    // Converts a PJRT device into the coordinates of a `ryft-core` `Device` (i.e., its device identifier and its
    // process index), without the PJRT client that owns it. Device coordinates make placements and programs portable
    // across clients, so a converted device names those coordinates rather than that PJRT device: every client with a
    // device at the same coordinates resolves it to its own device, and a `Session` resolves every `Device` that it is
    // given against its own client. Converting the device of another client (e.g., device 0 of a second CPU client) and
    // placing a value through a session therefore places it on the device of the session's client with those
    // coordinates, not on the device of the other client. A session rejects a device of its own process that its client
    // does not address (using `ArrayError::NonAddressableDevice`) and a device of another process that it does not know
    // (using `ArrayError::UnknownDevice`), and the devices of other processes are resolved by the processes that own
    // them. An array of another PJRT client moves through a host round trip when it is placed through a session of the
    // destination client onto a destination that names devices (refer to `Array::to_placement`), as JAX's `device_put`
    // transfers an array to a device of another platform.

    type Output = Result<Self, ryft_pjrt::Error>;

    #[inline]
    fn from_pjrt(value: &PjrtDevice<'_>) -> Self::Output {
        Ok(Self::new(value.id()?, value.process_index()?))
    }
}

/// Resolves `ryft-core` memory placements on PJRT devices for XLA uploads and copies.
pub(crate) trait PjrtDeviceExtension {
    /// Returns the PJRT memory corresponding to `memory` on this device. [`Memory::Device`] selects the device's
    /// default memory. [`Memory::Host`] selects its `pinned_host` or `unpinned_host` memory.
    ///
    /// # Errors
    ///
    /// Returns [`ArrayError::UnsupportedMemory`] through [`Error::Array`] if the requested host memory kind is
    /// unavailable. PJRT lookup failures are returned through [`Error::Pjrt`].
    fn memory(&self, memory: Memory) -> Result<PjrtMemory<'_>, Error>;
}

impl PjrtDeviceExtension for PjrtDevice<'_> {
    fn memory(&self, memory: Memory) -> Result<PjrtMemory<'_>, Error> {
        match memory {
            Memory::Device => Ok(self.default_memory()?),
            Memory::Host { .. } => {
                let kind = memory.placement_kind();
                for candidate in self.addressable_memories()? {
                    if candidate.kind()? == kind {
                        return Ok(candidate);
                    }
                }
                Err(ArrayError::UnsupportedMemory { device_id: self.id()?, memory }.into())
            }
        }
    }
}

/// Extends [`Memory`] with its XLA placement kind.
pub(crate) trait MemoryExtension {
    /// Returns the XLA memory kind used by `mhlo.memory_kind` signature attributes and the `_xla_buffer_placement`
    /// frontend attribute on `annotate_device_placement` custom calls. PJRT uses the same names for host memories and
    /// resolves [`Memory::Device`] through the device's default memory.
    fn placement_kind(self) -> &'static str;
}

impl MemoryExtension for Memory {
    #[inline]
    fn placement_kind(self) -> &'static str {
        match self {
            Self::Device => "device",
            Self::Host { pinned: true } => "pinned_host",
            Self::Host { pinned: false } => "unpinned_host",
        }
    }
}

/// System driver used by print and assertion callbacks, including direct PJRT invocations without Ryft session data.
/// Each callback receives an invocation stream and borrowed device addresses. A read fences that stream before copying
/// and uses a transfer that finishes reading the source within the driver call.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum DeviceDriver {
    /// NVIDIA CUDA driver.
    Cuda,

    /// AMD HIP runtime.
    Rocm,
}

impl DeviceDriver {
    /// Returns the name of this driver for diagnostics.
    #[inline]
    fn name(self) -> &'static str {
        match self {
            Self::Cuda => "CUDA",
            Self::Rocm => "ROCm",
        }
    }

    /// Returns the entry points of this driver, loading its library on the first call. A failure to load it is returned
    /// as an error, and the next call tries again.
    fn entry_points(self) -> Result<&'static DriverEntryPoints, FfiError> {
        static CUDA: OnceLock<DriverEntryPoints> = OnceLock::new();
        static ROCM: OnceLock<DriverEntryPoints> = OnceLock::new();

        let (entry_points, library_name) = match self {
            Self::Cuda => (&CUDA, if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" }),
            Self::Rocm => (&ROCM, "libamdhip64.so"),
        };

        if let Some(entry_points) = entry_points.get() {
            return Ok(entry_points);
        }

        let unavailable = |error: libloading::Error| {
            FfiError::unavailable(format!(
                "failed to load the {} driver from `{}`: {}",
                self.name(),
                library_name,
                error
            ))
        };

        // SAFETY: The library is the system driver of the platform, which the PJRT plugin that invokes the handler
        // has already loaded and initialized, so loading it again runs no new initialization.
        let library = unsafe { Library::new(library_name) }.map_err(unavailable)?;

        // SAFETY: The signatures below are those that the driver headers declare for these entry points, and the
        // library is stored next to the copied function pointers, so it outlives them.
        let loaded = unsafe {
            // Use the CUDA 12.8 ABI, including its failIdx argument. CUDA 13 exports its newer ABI under
            // `cuMemcpyBatchAsync_v2`. Drivers without the source access order contract cannot read borrowed operands.
            let (copy_to_host, synchronize) = match self {
                Self::Cuda => (
                    CopyToHost::Cuda(*library.get(b"cuMemcpyBatchAsync\0").map_err(|error| {
                        FfiError::unavailable(format!(
                            "reading CUDA print and assertion operands requires the CUDA 12.8 driver entry point \
                             `cuMemcpyBatchAsync`: {error}"
                        ))
                    })?),
                    *library.get(b"cuStreamSynchronize\0").map_err(unavailable)?,
                ),
                Self::Rocm => (
                    CopyToHost::Rocm {
                        copy: *library.get(b"hipMemcpyWithStream\0").map_err(unavailable)?,
                        pointer_attribute: *library.get(b"hipPointerGetAttribute\0").map_err(unavailable)?,
                        stream_device: *library.get(b"hipStreamGetDevice\0").map_err(unavailable)?,
                    },
                    *library.get(b"hipStreamSynchronize\0").map_err(unavailable)?,
                ),
            };
            DriverEntryPoints { copy_to_host, synchronize, _library: library }
        };

        Ok(entry_points.get_or_init(|| loaded))
    }

    /// Copies the sources into host vectors in order. A zero-byte source may be null and an all-empty read needs no
    /// driver. The initial stream fence makes earlier writes visible before the driver accesses a borrowed source.
    ///
    /// XLA's [custom call thunk] lends slices of its buffer allocations only for the invocation. The CUDA reader uses
    /// [access during the API call] so that even an error from the final stream fence cannot leave a pending source
    /// read. HIP [recognizes unregistered host destinations]. The placement checks keep HIP's [copy command] on the
    /// invocation stream. [HIP's synchronous stream copy] validates before enqueue and [waits for the enqueued command]
    /// before returning. Neither transfer depends on the allocator keeping the device range mapped after the invocation
    /// returns.
    ///
    /// [custom call thunk]: https://github.com/openxla/xla/blob/81e0dbf11b269cffad51cfc546dab6f078249227/xla/backends/gpu/runtime/custom_call_thunk.cc#L338-L385
    /// [access during the API call]: https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__MEM.html
    /// [recognizes unregistered host destinations]: https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/clr/hipamd/src/hip_memory.cpp#L4057-L4092
    /// [copy command]: https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/clr/hipamd/src/hip_memory.cpp#L626-L696
    /// [HIP's synchronous stream copy]: https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/clr/hipamd/src/hip_memory.cpp#L721-L931
    /// [waits for the enqueued command]: https://github.com/ROCm/rocm-systems/blob/43fa692e568e65a1fb84f2d1c74415b042839f10/projects/clr/rocclr/platform/commandqueue.cpp#L141-L157
    ///
    /// # Safety
    ///
    /// A non-empty read requires a live stream owned by the invocation. Its owner must exclude starting capture on it
    /// during the read. XLA owns this stream and the print and assertion handlers register without command buffer
    /// compatibility. Each non-empty source must be readable for its stated size through this invocation.
    unsafe fn copy_to_host(
        self,
        stream: FfiStream,
        sources: &[(*mut c_void, usize)],
    ) -> Result<Vec<Vec<u8>>, FfiError> {
        if sources.iter().all(|(_, byte_count)| *byte_count == 0) {
            return Ok(sources.iter().map(|_| Vec::new()).collect());
        }

        if stream.addr() <= 2 {
            // CUDA and HIP reserve null, 1 and 2 for default streams.
            return Err(FfiError::failed_precondition(
                "reading device operands requires an explicit invocation stream",
            ));
        }

        let entry_points = self.entry_points()?;

        // The read does not query whether the stream is capturing a graph, and on HIP it does not relax the capture
        // mode of this thread. XLA invokes a handler during capture only if the handler was registered as compatible
        // with command buffers, and the print and assertion handlers are not. A fence or a copy issued here therefore
        // never lands in a capture, and the safety contract of this function covers any other owner of the stream.
        copy_buffers(
            stream,
            sources,
            |stream, transfers| {
                // SAFETY: The invocation supplies the source ranges and stream. Each destination holds its stated
                // writable byte count and `copy_buffers` keeps all destinations alive until writes have completed.
                unsafe { entry_points.copy_to_host.copy(stream, transfers) }
            },
            |stream| {
                // SAFETY: The caller guarantees the stream remains valid through both fences.
                self.check(unsafe { (entry_points.synchronize)(stream) }, "stream synchronization")
            },
        )
    }

    /// Converts a non-zero driver status code for `operation` into [`FfiError::Internal`].
    fn check(self, status: c_int, operation: &str) -> Result<(), FfiError> {
        if status == 0 {
            Ok(())
        } else {
            Err(FfiError::internal(format!("{} `{operation}` failed with driver error {status}", self.name())))
        }
    }
}

/// Memory holding the input buffers of an XLA FFI invocation.
#[derive(Copy, Clone)]
pub(crate) enum FfiBufferMemory {
    /// Host buffers that the callback can read directly.
    Host,

    /// Device buffers that the callback reads through its device driver and the invocation's stream.
    Device(DeviceDriver, FfiStream),
}

impl FfiBufferMemory {
    /// Obtains the invocation stream for `driver`, or selects host memory when no driver is supplied.
    pub(crate) fn from_call_frame(
        call_frame: &FfiCallFrame<'_>,
        driver: Option<DeviceDriver>,
    ) -> Result<Self, FfiError> {
        match driver {
            Some(driver) => Ok(Self::Device(driver, call_frame.context()?.stream()?)),
            None => Ok(Self::Host),
        }
    }

    /// Reads one input, borrowing host bytes or copying device bytes. Empty inputs need no data pointer. A null pointer
    /// for a non-empty input produces `null_error`.
    ///
    /// # Safety
    ///
    /// `byte_count` must fit in `isize`. If the pointer is non-null, `buffer` must hold at least `byte_count`
    /// initialized and readable bytes in this memory. Host bytes must stay immutable until the borrow ends. Device
    /// bytes and the stream for this driver must belong to the same invocation and remain valid through the copy.
    pub(crate) unsafe fn read_array<'a>(
        self,
        buffer: &'a FfiBuffer<'_>,
        byte_count: usize,
        null_error: impl FnOnce() -> FfiError,
    ) -> Result<Cow<'a, [u8]>, FfiError> {
        if byte_count == 0 {
            return Ok(Cow::Borrowed(&[]));
        }

        // SAFETY: The descriptor remains valid for the lifetime of the buffer view.
        let data = unsafe { buffer.data() };
        if data.is_null() {
            return Err(null_error());
        }

        match self {
            Self::Host => {
                // SAFETY: The caller guarantees the readable, immutable range, and the result is tied to `buffer`.
                Ok(Cow::Borrowed(unsafe { std::slice::from_raw_parts(data.cast::<u8>(), byte_count) }))
            }
            Self::Device(driver, stream) => {
                // SAFETY: The caller guarantees the device address, count, and invocation stream.
                let mut bytes = unsafe { driver.copy_to_host(stream, &[(data, byte_count)]) }?;
                Ok(Cow::Owned(
                    bytes.pop().ok_or_else(|| FfiError::internal("the device read returned no operand bytes"))?,
                ))
            }
        }
    }

    /// Copies validated inputs into host vectors in input order. Device reads share the invocation stream.
    ///
    /// # Safety
    ///
    /// Each non-empty source must point to a readable, initialized allocation in this memory for its stated byte
    /// count, which must fit in `isize`. Host sources must stay immutable during the read. Device sources and the
    /// stream for this driver must belong to the same invocation and remain valid through the copy.
    pub(crate) unsafe fn read_arrays(self, sources: &[(*mut c_void, usize)]) -> Result<Vec<Vec<u8>>, FfiError> {
        match self {
            Self::Host => Ok(sources
                .iter()
                .map(|&(data, byte_count)| {
                    if byte_count == 0 {
                        Vec::new()
                    } else {
                        // SAFETY: The caller guarantees the readable, immutable range during the copy.
                        unsafe { std::slice::from_raw_parts(data.cast::<u8>(), byte_count).to_vec() }
                    }
                })
                .collect()),
            Self::Device(driver, stream) => {
                // SAFETY: The caller guarantees each device address and count and the validity of the
                // invocation stream.
                unsafe { driver.copy_to_host(stream, sources) }
            }
        }
    }
}

/// Symbols from one system driver, retained with the library that owns them.
struct DriverEntryPoints {
    /// Entry point that copies device buffers to host memory on an invocation stream.
    copy_to_host: CopyToHost,

    /// Entry point that waits for all work enqueued on an invocation stream to complete.
    synchronize: unsafe extern "system" fn(FfiStream) -> c_int,

    /// Loaded system driver library, which must outlive the entry points above.
    _library: Library,
}

/// Driver entry points that copy device buffers to host memory while finishing source reads before returning.
enum CopyToHost {
    /// `cuMemcpyBatchAsync`, which copies a batch of non-empty ranges on an invocation stream while reading every
    /// source during the driver call.
    Cuda(
        unsafe extern "system" fn(
            *mut u64,
            *mut u64,
            *mut usize,
            usize,
            *mut CudaCopyAttributes,
            *mut usize,
            usize,
            *mut usize,
            FfiStream,
        ) -> c_int,
    ),

    /// HIP runtime entry points that validate pointer placement on the invocation device and copy each range
    /// synchronously on the invocation stream.
    Rocm {
        /// `hipMemcpyWithStream`, which copies one validated device range to host memory on the invocation stream.
        copy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, FfiStream) -> c_int,

        /// `hipPointerGetAttribute`, used to verify host destination memory type and device ordinal placement.
        pointer_attribute: unsafe extern "C" fn(*mut c_void, c_int, *mut c_void) -> c_int,

        /// `hipStreamGetDevice`, used to query the device ordinal of the invocation stream.
        stream_device: unsafe extern "C" fn(FfiStream, *mut c_int) -> c_int,
    },
}

impl CopyToHost {
    /// Copies a batch of non-empty `(source, destination, byte_count)` ranges on `stream`. Both drivers finish
    /// reading every source before returning, while CUDA may still be writing the host destinations until `stream`
    /// is synchronized.
    ///
    /// # Safety
    ///
    /// The caller provides live, disjoint source and destination ranges for each entry's `byte_count` bytes and a
    /// valid explicit invocation stream. Every destination must stay allocated until writes to it have completed.
    unsafe fn copy(&self, stream: FfiStream, transfers: &[(*mut c_void, *mut c_void, usize)]) -> Result<(), FfiError> {
        if transfers.is_empty() {
            return Ok(());
        }
        match self {
            Self::Cuda(copy) => {
                const CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL: c_int = 2;

                let mut attributes = CudaCopyAttributes {
                    source_access_order: CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL,
                    source_location_hint: [0; 2],
                    destination_location_hint: [0; 2],
                    flags: 0,
                };

                let mut sources = transfers.iter().map(|&(source, _, _)| source.addr() as u64).collect::<Vec<_>>();
                let mut destinations = transfers
                    .iter()
                    .map(|&(_, destination, _)| destination.expose_provenance() as u64)
                    .collect::<Vec<_>>();
                let mut sizes = transfers.iter().map(|&(_, _, byte_count)| byte_count).collect::<Vec<_>>();
                let mut first_copy = 0;
                let mut failed_copy = usize::MAX;

                // SAFETY: All three transfer arrays have `transfers.len()` entries, and the single attribute applies
                // from copy index zero across the entire batch.
                let status = unsafe {
                    copy(
                        destinations.as_mut_ptr(),
                        sources.as_mut_ptr(),
                        sizes.as_mut_ptr(),
                        transfers.len(),
                        &mut attributes,
                        &mut first_copy,
                        1,
                        &mut failed_copy,
                        stream,
                    )
                };

                DeviceDriver::Cuda.check(status, "device-to-host copy")
            }
            Self::Rocm { copy, pointer_attribute, stream_device } => {
                const HIP_POINTER_ATTRIBUTE_MEMORY_TYPE: c_int = 2;
                const HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL: c_int = 9;
                const HIP_MEMORY_TYPE_UNREGISTERED: c_int = 0;
                const HIP_MEMORY_TYPE_HOST: c_int = 1;
                const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;

                let attribute = |pointer, attribute| {
                    let mut value = 0i32;

                    // SAFETY: Both queried attributes return a single integer, and both pointers are live.
                    let status =
                        unsafe { pointer_attribute(std::ptr::from_mut(&mut value).cast(), attribute, pointer) };
                    DeviceDriver::Rocm.check(status, "pointer attribute query")?;
                    Ok::<_, FfiError>(value)
                };

                let mut device = -1;

                // SAFETY: The caller provides a live explicit stream and device holds the output ordinal.
                let status = unsafe { stream_device(stream, &mut device) };

                DeviceDriver::Rocm.check(status, "stream device query")?;

                for &(source, destination, byte_count) in transfers {
                    // HIP may treat a device-to-device copy as host-asynchronous even through hipMemcpyWithStream.
                    // A custom global allocator can back a Rust vector with device-accessible storage.
                    let memory_type = attribute(destination, HIP_POINTER_ATTRIBUTE_MEMORY_TYPE)?;
                    if !matches!(memory_type, HIP_MEMORY_TYPE_UNREGISTERED | HIP_MEMORY_TYPE_HOST) {
                        return Err(FfiError::failed_precondition(
                            "HIP device reads require a host memory destination",
                        ));
                    }

                    // HIP redirects reads of peer allocations onto the owning device's default stream.
                    if attribute(source, HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL)? != device {
                        return Err(FfiError::failed_precondition(
                            "HIP device reads require a source on the invocation device",
                        ));
                    }

                    // When both ranges are HIP allocations, a copy involving a host allocation registered on a peer
                    // can also be redirected onto that peer's default stream.
                    if memory_type == HIP_MEMORY_TYPE_HOST
                        && attribute(destination, HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL)? != device
                    {
                        return Err(FfiError::failed_precondition(
                            "HIP device reads require a registered host destination on the invocation device",
                        ));
                    }

                    // SAFETY: Both ranges are live and have the placement required for a synchronous stream copy.
                    let status = unsafe { copy(destination, source, byte_count, HIP_MEMCPY_DEVICE_TO_HOST, stream) };
                    DeviceDriver::Rocm.check(status, "device-to-host copy")?;
                }

                Ok(())
            }
        }
    }
}

/// Layout of CUDA's `CUmemcpyAttributes_v1`, where each `CUmemLocation_v1` consists of a location type and device ID.
#[repr(C)]
struct CudaCopyAttributes {
    /// Ordering constraint for when the source buffer may be read relative to the API call.
    source_access_order: c_int,

    /// Optional `[type, id]` location hint for the source operand.
    source_location_hint: [c_int; 2],

    /// Optional `[type, id]` location hint for the destination operand.
    destination_location_hint: [c_int; 2],

    /// Additional `CUmemcpyFlags` bitmask (zero for default behavior).
    flags: u32,
}

/// Performs a batch on the invocation stream. A failed initial fence issues no copies. After a copy is attempted,
/// a failed final fence leaves the host destinations allocated because CUDA may still write them. The transfers
/// finish accessing each source during their respective API calls.
fn copy_buffers(
    stream: FfiStream,
    sources: &[(*mut c_void, usize)],
    copy: impl FnOnce(FfiStream, &[(*mut c_void, *mut c_void, usize)]) -> Result<(), FfiError>,
    mut synchronize: impl FnMut(FfiStream) -> Result<(), FfiError>,
) -> Result<Vec<Vec<u8>>, FfiError> {
    synchronize(stream)?;

    let mut destinations = sources.iter().map(|(_, size)| vec![0; *size]).collect::<Vec<_>>();
    let transfers = sources
        .iter()
        .zip(&mut destinations)
        .filter(|((_, size), _)| *size > 0)
        .map(|(&(source, size), destination)| (source, destination.as_mut_ptr().cast(), size))
        .collect::<Vec<_>>();

    let copied = if transfers.is_empty() { Ok(()) } else { copy(stream, &transfers) };
    if let Err(fence_error) = synchronize(stream) {
        std::mem::forget(destinations);
        return Err(match copied {
            Err(copy_error) => {
                FfiError::internal(format!("{copy_error}. The final stream fence also failed ({fence_error})"))
            }
            Ok(()) => fence_error,
        });
    }

    copied?;

    Ok(destinations)
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use pretty_assertions::assert_eq;

    use ryft_pjrt::extensions::ffi::{FfiBufferType, XLA_FFI_Buffer};

    use crate::tests::{cpu_client, execution_client, ffi_buffer};

    use super::*;

    #[test]
    fn test_devices_span_processes() {
        let first = Device::new(0, 0);
        let same_process = Device::new(1, 0);
        let other_process = Device::new(2, 1);
        assert!(!devices_span_processes([]));
        assert!(!devices_span_processes([&first]));
        assert!(!devices_span_processes([&first, &same_process]));
        assert!(devices_span_processes([&first, &same_process, &other_process]));
    }

    #[test]
    fn test_device_from_pjrt() {
        let client = execution_client();
        let devices = client.addressable_devices().unwrap();
        let expected = Device::new(devices[0].id().unwrap(), devices[0].process_index().unwrap());
        assert_eq!(Device::from_pjrt(&devices[0]), Ok(expected));
        assert_eq!(Device::from_pjrt(devices[0].clone()), Ok(expected));
    }

    #[test]
    fn test_pjrt_device_memory() {
        let devices = cpu_client(1).addressable_devices().unwrap();
        let device = &devices[0];
        assert_eq!(device.memory(Memory::Device).unwrap(), device.default_memory().unwrap());
        assert_eq!(device.memory(Memory::Host { pinned: true }).unwrap().kind().unwrap(), "pinned_host");
        assert_eq!(device.memory(Memory::Host { pinned: false }).unwrap().kind().unwrap(), "unpinned_host");
    }

    #[test]
    fn test_memory_placement_kind() {
        assert_eq!(Memory::Device.placement_kind(), "device");
        assert_eq!(Memory::Host { pinned: true }.placement_kind(), "pinned_host");
        assert_eq!(Memory::Host { pinned: false }.placement_kind(), "unpinned_host");
    }

    #[test]
    fn test_device_driver_copy_to_host() {
        // Empty sources are never read, so they need no driver and may have null addresses.
        for driver in [DeviceDriver::Cuda, DeviceDriver::Rocm] {
            // SAFETY: No source has bytes to read, so neither the stream nor the addresses are used.
            let output = unsafe {
                driver.copy_to_host(std::ptr::null_mut(), &[(std::ptr::null_mut(), 0), (std::ptr::null_mut(), 0)])
            };
            assert_eq!(output, Ok(vec![Vec::new(), Vec::new()]));
            for reserved in 0..=2 {
                // SAFETY: A reserved stream is rejected before the driver or source pointer can be touched.
                let output = unsafe {
                    driver.copy_to_host(
                        std::ptr::without_provenance_mut(reserved),
                        &[(std::ptr::dangling_mut::<u8>().cast(), 1)],
                    )
                };
                assert!(matches!(output, Err(FfiError::FailedPrecondition { .. })));
            }
        }
    }

    #[test]
    fn test_ffi_buffer_memory() -> Result<(), FfiError> {
        let storage = [7u8, 9];
        let dimensions = [2];
        let descriptor = ffi_buffer(FfiBufferType::U8, &storage, &dimensions);

        // SAFETY: The descriptor, extent, and storage outlive the view.
        let buffer = unsafe { FfiBuffer::from_c_api(&descriptor) }?;
        let memory = FfiBufferMemory::Host;

        // SAFETY: The byte count covers the live immutable host array.
        let bytes = unsafe { memory.read_array(&buffer, storage.len(), || panic!("missing host buffer")) }?;
        assert!(matches!(bytes, Cow::Borrowed(bytes) if std::ptr::eq(bytes, storage.as_slice())));

        let empty_dimensions = [0];
        let empty =
            XLA_FFI_Buffer { data: std::ptr::null_mut(), ..ffi_buffer(FfiBufferType::U8, &[], &empty_dimensions) };

        // SAFETY: The empty descriptor and its extent outlive the view.
        let empty = unsafe { FfiBuffer::from_c_api(&empty) }?;
        assert_eq!(
            // SAFETY: An empty read touches no storage.
            unsafe { memory.read_array(&empty, 0, || panic!("checked the pointer of an empty buffer")) },
            Ok(Cow::Borrowed(&[][..])),
        );
        assert!(matches!(
            // SAFETY: A null pointer for a non-empty read returns the supplied error before reading memory.
            unsafe { memory.read_array(&empty, 1, || FfiError::invalid_argument("missing host buffer")) },
            Err(FfiError::InvalidArgument { message, .. }) if message == "missing host buffer",
        ));

        let last = [4u8];
        let sources = [
            (storage.as_ptr().cast_mut().cast(), storage.len()),
            (std::ptr::null_mut(), 0),
            (last.as_ptr().cast_mut().cast(), last.len()),
        ];
        assert_eq!(
            // SAFETY: The non-empty sources are immutable host arrays covering their declared lengths.
            unsafe { memory.read_arrays(&sources) },
            Ok(vec![vec![7, 9], vec![], vec![4]]),
        );

        Ok(())
    }

    #[test]
    fn test_device_copy_entry_points() {
        thread_local! { static CUDA_CALLS: Cell<usize> = const { Cell::new(0) }; }

        // Both stubs validate the actual call arguments before writing a byte. Return driver errors for malformed
        // calls so a test failure can be reported outside the FFI boundary.
        unsafe extern "system" fn cuda(
            destinations: *mut u64,
            sources: *mut u64,
            sizes: *mut usize,
            count: usize,
            attributes: *mut CudaCopyAttributes,
            indices: *mut usize,
            attribute_count: usize,
            failed_copy: *mut usize,
            stream: FfiStream,
        ) -> c_int {
            CUDA_CALLS.set(CUDA_CALLS.get() + 1);

            // SAFETY: The CUDA wrapper supplies `count`-entry arrays and an initialized attribute and output slot.
            unsafe {
                if !matches!(count, 1 | 2)
                    || attribute_count != 1
                    || *indices != 0
                    || failed_copy.is_null()
                    || stream.addr() != 3
                    || (*attributes).source_access_order != 2
                    || (*attributes).flags != 0
                    || (*attributes).source_location_hint != [0, 0]
                    || (*attributes).destination_location_hint != [0, 0]
                {
                    return -1;
                }

                for index in 0..count {
                    if *sources.add(index) != 123 + index as u64 || *sizes.add(index) != 1 {
                        return -1;
                    }
                    std::ptr::with_exposed_provenance_mut::<u8>(*destinations.add(index) as usize)
                        .write(42 + index as u8);
                }
            }

            0
        }

        unsafe extern "C" fn rocm(
            destination: *mut c_void,
            source: *const c_void,
            size: usize,
            kind: c_int,
            stream: FfiStream,
        ) -> c_int {
            if stream.addr() != 3
                || !matches!(source.addr(), 123 | 124)
                || destination.addr() <= 126
                || size != 1
                || kind != 2
            {
                return -1;
            }

            // SAFETY: The test supplies a writable byte as the destination.
            unsafe { destination.cast::<u8>().write(42 + (source.addr() - 123) as u8) };

            0
        }

        unsafe extern "C" fn pointer_attribute<const HOST_MEMORY_TYPE: c_int>(
            value: *mut c_void,
            attribute: c_int,
            pointer: *mut c_void,
        ) -> c_int {
            let result = match (attribute, pointer.addr()) {
                (2, 125) => 2, // A custom allocator's device destination.
                (2, 126) => 1, // Host memory registered on a peer.
                (2, _) => HOST_MEMORY_TYPE,
                (9, 123 | 124) => 3,
                (9, 127 | 126) => 4,
                (9, _) if HOST_MEMORY_TYPE == 1 => 3,
                _ => return -1,
            };

            // SAFETY: The wrapper supplies a live integer slot to receive the attribute.
            unsafe { value.cast::<c_int>().write(result) };
            0
        }
        unsafe extern "C" fn stream_device(stream: FfiStream, device: *mut c_int) -> c_int {
            // SAFETY: The wrapper supplies a live integer slot to receive the device ordinal.
            unsafe { device.write(stream.addr() as c_int) };
            0
        }

        let hip = |pointer_attribute| CopyToHost::Rocm { copy: rocm, pointer_attribute, stream_device };

        // ROCm reports 0 for ordinary host memory and 1 for registered host memory, while CUDA batches both ranges
        // into a single `cuMemcpyBatchAsync` driver call.
        CUDA_CALLS.set(0);

        for copy in [CopyToHost::Cuda(cuda), hip(pointer_attribute::<0>), hip(pointer_attribute::<1>)] {
            let mut first = 0u8;
            let mut second = 0u8;

            // SAFETY: The stubs recognize this stream and source addresses and only write to the live destination bytes.
            let status = unsafe {
                copy.copy(
                    std::ptr::without_provenance_mut(3),
                    &[
                        (std::ptr::without_provenance_mut(123), std::ptr::from_mut(&mut first).cast(), 1),
                        (std::ptr::without_provenance_mut(124), std::ptr::from_mut(&mut second).cast(), 1),
                    ],
                )
            };

            assert_eq!(status, Ok(()));
            assert_eq!([first, second], [42, 43]);
        }

        assert_eq!(CUDA_CALLS.get(), 1);

        let hip = hip(pointer_attribute::<0>);
        let mut destination = 0u8;
        for (source, output) in [
            (123, std::ptr::without_provenance_mut(125)),
            (123, std::ptr::without_provenance_mut(126)),
            (127, std::ptr::from_mut(&mut destination).cast()),
        ] {
            // SAFETY: The stubs only query these sentinel addresses. The copy must be rejected before writing.
            let result = unsafe {
                hip.copy(std::ptr::without_provenance_mut(3), &[(std::ptr::without_provenance_mut(source), output, 1)])
            };

            assert!(matches!(result, Err(FfiError::FailedPrecondition { .. })));
        }

        assert_eq!(destination, 0);
    }

    #[test]
    fn test_copy_buffers_use_only_the_invocation_stream() {
        let invocation = std::ptr::without_provenance_mut(3);
        let bytes = [4u8, 7];
        let sources = [
            (std::ptr::from_ref(&bytes[0]).cast_mut().cast(), 1),
            (std::ptr::null_mut(), 0),
            (std::ptr::from_ref(&bytes[1]).cast_mut().cast(), 1),
        ];
        let fences = Cell::new(0);
        let output = copy_buffers(
            invocation,
            &sources,
            |stream, transfers| {
                assert_eq!(stream, invocation);
                assert_eq!(fences.get(), 1);
                assert_eq!(transfers.len(), 2);
                for &(source, destination, size) in transfers {
                    // SAFETY: Each non-empty source is one byte of `bytes`, and each destination is a fresh allocation.
                    unsafe { std::ptr::copy_nonoverlapping(source.cast::<u8>(), destination.cast::<u8>(), size) };
                }
                Ok(())
            },
            |stream| {
                assert_eq!(stream, invocation, "reading must not wait for a peer or a default stream");
                fences.set(fences.get() + 1);
                Ok(())
            },
        );
        assert_eq!(output, Ok(vec![vec![4], vec![], vec![7]]));
        assert_eq!(fences.get(), 2);
    }

    #[test]
    fn test_copy_buffers_fence_before_copy() {
        // A failed initial fence issues no copy, since earlier writes to the sources may not have completed.
        let fences = Cell::new(0);
        let output = copy_buffers(
            std::ptr::without_provenance_mut(3),
            &[(std::ptr::dangling_mut::<u8>().cast(), 1)],
            |_, _| panic!("issued a copy after a failed fence"),
            |_| {
                fences.set(fences.get() + 1);
                Err(FfiError::internal("initial fence failed"))
            },
        );
        assert_eq!(fences.get(), 1);
        assert!(matches!(output, Err(FfiError::Internal { message, .. }) if message == "initial fence failed"));
    }

    #[test]
    fn test_copy_buffers_preserve_copy_and_fence_errors() {
        for (fail_copy, fail_fence) in [(true, false), (false, true), (true, true)] {
            let destination = Cell::new(std::ptr::null_mut::<u8>());
            let fences = Cell::new(0);
            let copies = Cell::new(0);
            let source = 4u8;
            let range = (std::ptr::from_ref(&source).cast_mut().cast(), 1);
            let output = copy_buffers(
                std::ptr::without_provenance_mut(3),
                &[range, range],
                |_, transfers| {
                    copies.set(copies.get() + 1);
                    assert_eq!(transfers.len(), 2);
                    destination.set(transfers[0].1.cast());
                    if fail_copy {
                        return Err(FfiError::internal("copy failed"));
                    }
                    Ok(())
                },
                |_| {
                    fences.set(fences.get() + 1);
                    if fail_fence && fences.get() == 2 { Err(FfiError::internal("fence failed")) } else { Ok(()) }
                },
            );
            let error = output.unwrap_err().to_string();
            assert_eq!(error.contains("copy failed"), fail_copy);
            assert_eq!(error.contains("fence failed"), fail_fence);
            assert_eq!(copies.get(), 1);
            assert_eq!(fences.get(), 2);
            if fail_fence {
                // SAFETY: An attempted copy followed by a failed fence preserves this allocation for the driver.
                unsafe { destination.get().write(7) };
            }
        }
    }
}
