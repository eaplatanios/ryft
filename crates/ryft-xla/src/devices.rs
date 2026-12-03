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

/// Platform driver through which the host callbacks of built-in operations (i.e., `print` and runtime assertions)
/// read device memory. An XLA FFI handler on a GPU platform receives device pointers and the stream of its invocation,
/// and XLA offers no host copy of a handler operand inside a program. The handlers of the built-in operations therefore
/// copy their operands to the host themselves with the two calls of the platform driver that this needs (i.e., an
/// asynchronous copy from device to host on the stream, followed by a synchronization of the stream). These calls are
/// made directly through the system driver library, which is loaded on the first read and kept for the lifetime of the
/// process. It is a library handle and not configuration, and keeping it outside of any session runtime lets a handler
/// read its operands without an execution context, as the default print sink and a module executed directly through
/// PJRT require. Note that this is not a kernel integration. Kernel runtimes belong to platform-specific crates.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum DeviceDriver {
    /// CUDA driver (i.e., `cuMemcpyDtoHAsync` and `cuStreamSynchronize`).
    Cuda,

    /// HIP runtime of ROCm (i.e., `hipMemcpyDtoHAsync` and `hipStreamSynchronize`).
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
            let copy_to_host = match self {
                Self::Cuda => CopyToHost::Cuda(*library.get(b"cuMemcpyDtoHAsync_v2\0").map_err(unavailable)?),
                Self::Rocm => CopyToHost::Rocm(*library.get(b"hipMemcpyDtoHAsync\0").map_err(unavailable)?),
            };
            let synchronize = match self {
                Self::Cuda => *library.get(b"cuStreamSynchronize\0").map_err(unavailable)?,
                Self::Rocm => *library.get(b"hipStreamSynchronize\0").map_err(unavailable)?,
            };
            DriverEntryPoints { copy_to_host, synchronize, _library: library }
        };

        Ok(entry_points.get_or_init(|| loaded))
    }

    /// Copies each of the `sources` into a new host vector and waits for all of the copies to complete. Each source is
    /// a device address and the number of bytes to read from it, and the result holds one vector for each source, in
    /// order. A source of zero bytes is not read and may have a null address, and no driver call is made when every
    /// source is empty. The copies are enqueued on `stream`, so they observe every device write ordered before the
    /// invoking custom call. Refer to [`copy_buffers`] for what happens when a driver call fails.
    ///
    /// # Safety
    ///
    /// `stream` must be the stream of the current FFI invocation of a plugin of this driver, and each source of a
    /// non-zero number of bytes must be a device allocation of at least that many bytes that stays valid until this
    /// function returns.
    unsafe fn copy_to_host(
        self,
        stream: FfiStream,
        sources: &[(*mut c_void, usize)],
    ) -> Result<Vec<Vec<u8>>, FfiError> {
        if sources.iter().all(|(_, byte_count)| *byte_count == 0) {
            return Ok(sources.iter().map(|_| Vec::new()).collect());
        }

        let entry_points = self.entry_points()?;

        let check = |status: c_int, operation: &str| {
            if status == 0 {
                Ok(())
            } else {
                Err(FfiError::internal(format!("{} `{}` failed with driver error {}", self.name(), operation, status)))
            }
        };

        copy_buffers(
            sources,
            |source, destination, byte_count| {
                // SAFETY: The caller guarantees that `source` holds `byte_count` bytes and that `stream` is valid,
                // `destination` is a host allocation of `byte_count` bytes, and the synchronization that follows
                // completes the copy before `destination` can be observed or released.
                let status = unsafe {
                    match entry_points.copy_to_host {
                        CopyToHost::Cuda(copy) => copy(destination, source.addr() as u64, byte_count, stream),
                        CopyToHost::Rocm(copy) => copy(destination, source, byte_count, stream),
                    }
                };
                check(status, "device-to-host copy")
            },
            || {
                // SAFETY: The caller guarantees that `stream` is valid until this function returns.
                check(unsafe { (entry_points.synchronize)(stream) }, "stream synchronization")
            },
        )
    }
}

/// Entry points of one loaded driver library.
struct DriverEntryPoints {
    /// Enqueues a copy from device to host on a stream.
    copy_to_host: CopyToHost,

    /// Waits for all work that was enqueued on a stream.
    synchronize: unsafe extern "C" fn(FfiStream) -> c_int,

    /// Loaded library, which must outlive the entry points above.
    _library: Library,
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

    /// Copies validated inputs into host vectors in input order, synchronizing once for a batch of device buffers.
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

/// Entry point that enqueues a copy from device to host, with the device address type of its driver.
enum CopyToHost {
    /// `cuMemcpyDtoHAsync(destination, source, byte_count, stream)`, whose source is an integer device address.
    Cuda(unsafe extern "C" fn(*mut c_void, u64, usize, FfiStream) -> c_int),

    /// `hipMemcpyDtoHAsync(destination, source, byte_count, stream)`, whose source is a device pointer.
    Rocm(unsafe extern "C" fn(*mut c_void, *mut c_void, usize, FfiStream) -> c_int),
}

/// Copies a group of buffers, draining queued transfers even when a later enqueue fails. A source of zero bytes
/// is not enqueued, and neither function is called when every source is empty. The destinations remain allocated if
/// synchronization fails because completion of asynchronous writes cannot then be established. This exceptional leak
/// prevents a driver failure from becoming a host use-after-free.
fn copy_buffers<E, S>(
    sources: &[(*mut c_void, usize)],
    mut enqueue: E,
    synchronize: S,
) -> Result<Vec<Vec<u8>>, FfiError>
where
    E: FnMut(*mut c_void, *mut c_void, usize) -> Result<(), FfiError>,
    S: FnOnce() -> Result<(), FfiError>,
{
    let mut destinations = sources.iter().map(|(_, size)| vec![0; *size]).collect::<Vec<_>>();

    if sources.iter().all(|(_, size)| *size == 0) {
        return Ok(destinations);
    }

    let copied = sources.iter().zip(&mut destinations).try_for_each(|((source, size), destination)| {
        if *size == 0 { Ok(()) } else { enqueue(*source, destination.as_mut_ptr().cast(), *size) }
    });

    if let Err(error) = synchronize() {
        std::mem::forget(destinations);
        return Err(error);
    }

    copied?;

    Ok(destinations)
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};

    use pretty_assertions::assert_eq;

    use ryft_pjrt::extensions::ffi::{FfiBufferType, XLA_FFI_Buffer};

    use crate::tests::{cpu_client, execution_client};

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
        }
    }

    #[test]
    fn test_ffi_buffer_memory() -> Result<(), FfiError> {
        let storage = [7u8, 9];
        let dimensions = [2];
        let descriptor = XLA_FFI_Buffer {
            struct_size: size_of::<XLA_FFI_Buffer>(),
            extension_start: std::ptr::null_mut(),
            // SAFETY: Conversion to the C enum neither reads nor writes the buffer.
            data_type: unsafe { FfiBufferType::U8.to_c_api() },
            data: storage.as_ptr().cast_mut().cast(),
            rank: 1,
            dimensions: dimensions.as_ptr(),
        };

        // SAFETY: The descriptor, extent, and storage outlive the view.
        let buffer = unsafe { FfiBuffer::from_c_api(&descriptor) }?;
        let memory = FfiBufferMemory::Host;

        // SAFETY: The byte count covers the live immutable host array.
        let bytes = unsafe { memory.read_array(&buffer, storage.len(), || panic!("missing host buffer")) }?;
        assert!(matches!(bytes, Cow::Borrowed(bytes) if std::ptr::eq(bytes, storage.as_slice())));

        let empty_dimensions = [0];
        let empty = XLA_FFI_Buffer { data: std::ptr::null_mut(), dimensions: empty_dimensions.as_ptr(), ..descriptor };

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
    fn test_copy_buffers() {
        for failed_enqueue in [None, Some(1)] {
            let queued = RefCell::new(Vec::new());
            let synchronized = Cell::new(0);
            let source = [4u8, 7];
            let sources =
                source.iter().map(|value| (std::ptr::from_ref(value).cast_mut().cast(), 1)).collect::<Vec<_>>();
            let output = copy_buffers(
                &sources,
                |source, destination, size| {
                    if failed_enqueue == Some(queued.borrow().len()) {
                        return Err(FfiError::internal("mock enqueue failure"));
                    }
                    queued.borrow_mut().push((source, destination, size));
                    Ok(())
                },
                || {
                    synchronized.set(synchronized.get() + 1);
                    for (source, destination, size) in queued.borrow().iter().copied() {
                        // SAFETY: Each source is one byte of `source`, which outlives the call, and each destination
                        // is a distinct host allocation of `size` bytes that `copy_buffers` keeps alive until
                        // synchronization returns.
                        unsafe { std::ptr::copy_nonoverlapping(source.cast::<u8>(), destination.cast::<u8>(), size) };
                    }
                    Ok(())
                },
            );

            assert_eq!(synchronized.get(), 1);

            if failed_enqueue.is_some() {
                assert!(matches!(
                    output,
                    Err(FfiError::Internal { message, .. }) if message == "mock enqueue failure",
                ));
                assert_eq!(queued.borrow().len(), 1);
            } else {
                assert_eq!(output, Ok(vec![vec![4], vec![7]]));
            }
        }

        assert_eq!(
            copy_buffers(&[], |_, _, _| panic!("unexpected copy"), || panic!("unexpected synchronization")),
            Ok(Vec::new()),
        );

        // An empty source between two others is skipped and still has a result.
        let source = [4u8, 7];
        let sources = [
            (std::ptr::from_ref(&source[0]).cast_mut().cast(), 1),
            (std::ptr::null_mut(), 0),
            (std::ptr::from_ref(&source[1]).cast_mut().cast(), 1),
        ];

        let output = copy_buffers(
            &sources,
            |source, destination, size| {
                // SAFETY: Each enqueued source is one byte of `source` and each destination holds `size` bytes.
                unsafe { std::ptr::copy_nonoverlapping(source.cast::<u8>(), destination.cast::<u8>(), size) };
                Ok(())
            },
            || Ok(()),
        );

        assert_eq!(output, Ok(vec![vec![4], vec![], vec![7]]));
    }

    #[test]
    fn test_copy_buffers_failed_synchronization() {
        let destination = Cell::new(std::ptr::null_mut::<u8>());
        let source = 4u8;
        let output = copy_buffers(
            &[(std::ptr::from_ref(&source).cast_mut().cast(), 1)],
            |_, buffer, _| {
                destination.set(buffer.cast());
                Ok(())
            },
            || Err(FfiError::internal("mock synchronization failure")),
        );
        assert!(matches!(
            output,
            Err(FfiError::Internal { message, .. }) if message == "mock synchronization failure",
        ));

        // The failed synchronization leaves the allocation alive for a potentially outstanding asynchronous write.
        // SAFETY: `destination` points to the one-byte host allocation that `copy_buffers` deliberately leaked when
        // synchronization failed, so it stays valid for the rest of the process.
        let written = unsafe {
            destination.get().write(7);
            destination.get().read()
        };

        assert_eq!(written, 7);
    }
}
