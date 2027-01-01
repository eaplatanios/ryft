//! CUDA context, stream and memory of the PTX kernel examples.
//!
//! The launcher and the graphs of `ryft-cuda` borrow these resources from the runtime that owns them, which is
//! normally XLA or another framework. The examples have no such runtime, so [`Device`] calls the CUDA driver directly.

use std::cell::RefCell;
use std::collections::HashMap;
use std::error::Error;
use std::ffi::{CStr, c_void};
use std::fmt::{Display, Formatter};
use std::ptr::null_mut;

use libloading::Library;

use ryft::cuda::kernels::ptx::Target;
use ryft::cuda::{CudaComputeCapability, CudaDevicePointer, CudaStream};

/// Shared library of the driver.
const DRIVER: &str = if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" };

/// Status `CUDA_ERROR_NO_DEVICE` of the driver.
const ERROR_NO_DEVICE: i32 = 100;

/// Device attributes `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR` and `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR`
/// of the driver.
const COMPUTE_CAPABILITY_ATTRIBUTES: [i32; 2] = [75, 76];

/// Error of [`Device::new`] on a machine without a CUDA driver or without a visible GPU.
#[derive(Debug)]
pub(super) enum NoDevice {
    /// The library of the driver does not load. The cause tells a missing driver from a broken installation.
    Driver(libloading::Error),

    /// The driver finds no GPU.
    Gpu,
}

impl Display for NoDevice {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Driver(cause) => {
                // The source of the error holds the message of the loader, which names the file and the reason.
                write!(formatter, "the CUDA driver did not load: {}", cause.source().unwrap_or(cause))
            }
            Self::Gpu => formatter.write_str("the CUDA driver found no GPU"),
        }
    }
}

impl Error for NoDevice {}

/// First visible GPU with its own context and stream. Allocations live until the device is dropped.
pub(super) struct Device {
    /// Driver that provides every function.
    library: Library,

    /// Context that owns the stream and the memory. It stays current on the thread that created it, because
    /// [`Self::new`] never replaces a context and the device cannot move to another thread.
    context: *mut c_void,

    /// Stream that orders the launches.
    stream: *mut c_void,

    /// Version of the architecture.
    compute_capability: CudaComputeCapability,

    /// Address and size in bytes of every allocation.
    allocations: RefCell<HashMap<usize, usize>>,
}

impl Device {
    /// Creates a context on the first visible GPU and makes it current.
    ///
    /// # Errors
    ///
    /// Returns [`NoDevice`] if the driver does not load or finds no GPU. Returns another error if the driver fails or
    /// if the thread already has a current context, e.g. that of another device. All functions of a device need its
    /// own context to be the current one.
    pub(super) fn new() -> Result<Self, Box<dyn Error>> {
        // SAFETY: The initializers of the CUDA driver have no preconditions.
        let library = unsafe { Library::new(DRIVER) }.map_err(NoDevice::Driver)?;
        let mut device = Self {
            library,
            context: null_mut(),
            stream: null_mut(),
            compute_capability: CudaComputeCapability::new(1, 0)?,
            allocations: RefCell::new(HashMap::new()),
        };

        // SAFETY: The function types follow the declarations of the CUDA driver API. All outputs live throughout the
        // calls, and each call receives the results of the previous ones.
        unsafe {
            let initialize = device.function::<unsafe extern "C" fn(u32) -> i32>(c"cuInit")?;
            match initialize(0) {
                ERROR_NO_DEVICE => return Err(NoDevice::Gpu.into()),
                status => check(status, "cuInit")?,
            }

            let mut current = null_mut();
            let get = device.function::<unsafe extern "C" fn(*mut *mut c_void) -> i32>(c"cuCtxGetCurrent")?;
            check(get(&mut current), "cuCtxGetCurrent")?;
            if !current.is_null() {
                return Err("the thread already has a current CUDA context".into());
            }

            let mut ordinal = 0;
            let get = device.function::<unsafe extern "C" fn(*mut i32, i32) -> i32>(c"cuDeviceGet")?;
            check(get(&mut ordinal, 0), "cuDeviceGet")?;

            let get = device.function::<unsafe extern "C" fn(*mut i32, i32, i32) -> i32>(c"cuDeviceGetAttribute")?;
            let mut revisions = [0; 2];
            for (revision, attribute) in revisions.iter_mut().zip(COMPUTE_CAPABILITY_ATTRIBUTES) {
                check(get(revision, attribute, ordinal), "cuDeviceGetAttribute")?;
            }

            let [major, minor] = revisions.map(|revision| revision as u32);
            device.compute_capability = CudaComputeCapability::new(major, minor)?;

            let create =
                device.function::<unsafe extern "C" fn(*mut *mut c_void, u32, i32) -> i32>(c"cuCtxCreate_v2")?;
            check(create(&mut device.context, 0, ordinal), "cuCtxCreate_v2")?;

            let create = device.function::<unsafe extern "C" fn(*mut *mut c_void, u32) -> i32>(c"cuStreamCreate")?;
            check(create(&mut device.stream, 0), "cuStreamCreate")?;
        }

        Ok(device)
    }

    /// Returns the target for kernels that run on the GPU.
    ///
    /// # Errors
    ///
    /// Returns an error if the PTX language has no target for the GPU.
    pub(super) fn target(&self) -> Result<Target, Box<dyn Error>> {
        let error = || format!("no kernels for GPUs with compute capability {}", self.compute_capability).into();
        Target::for_device(self.compute_capability).ok_or_else(error)
    }

    /// Returns the stream of all launches.
    pub(super) fn stream(&self) -> CudaStream<'_> {
        // SAFETY: The device owns the stream and its context throughout the borrow.
        unsafe { CudaStream::from_c_api(self.stream) }.unwrap()
    }

    /// Allocates device memory with undefined contents.
    ///
    /// # Errors
    ///
    /// Returns an error if the driver fails, e.g. because `size_bytes` is zero or exceeds the free memory.
    pub(super) fn allocate(&self, size_bytes: usize) -> Result<CudaDevicePointer<'_>, Box<dyn Error>> {
        // SAFETY: The function type follows the driver API. The context of the device is current, so it owns the
        // memory throughout the borrow.
        unsafe {
            let mut address = 0u64;
            let allocate = self.function::<unsafe extern "C" fn(*mut u64, usize) -> i32>(c"cuMemAlloc_v2")?;
            check(allocate(&mut address, size_bytes), "cuMemAlloc_v2")?;
            self.allocations.borrow_mut().insert(address as usize, size_bytes);
            Ok(CudaDevicePointer::from_c_api(address as usize as *mut c_void)?)
        }
    }

    /// Copies the first `size_bytes` bytes of an allocation to the host, after the work on the stream.
    ///
    /// # Errors
    ///
    /// Returns an error if the device has no allocation at `source` with `size_bytes` bytes, or if the driver fails.
    pub(super) fn read(&self, source: CudaDevicePointer<'_>, size_bytes: usize) -> Result<Vec<u8>, Box<dyn Error>> {
        let source = self.address(source, size_bytes)?;
        self.synchronize()?;

        let mut bytes = vec![0; size_bytes];
        // SAFETY: The function type follows the driver API. The allocation is large enough. It belongs to the context
        // of the device, which is current, and the synchronous copy fills exactly `bytes`.
        unsafe {
            let copy = self.function::<unsafe extern "C" fn(*mut c_void, u64, usize) -> i32>(c"cuMemcpyDtoH_v2")?;
            check(copy(bytes.as_mut_ptr().cast(), source, size_bytes), "cuMemcpyDtoH_v2")?;
        }

        Ok(bytes)
    }

    /// Copies `bytes` to the start of an allocation, after the work on the stream.
    ///
    /// # Errors
    ///
    /// Returns an error if the device has no allocation at `target` with room for `bytes`, or if the driver fails.
    pub(super) fn write(&self, target: CudaDevicePointer<'_>, bytes: &[u8]) -> Result<(), Box<dyn Error>> {
        let target = self.address(target, bytes.len())?;
        self.synchronize()?;

        // SAFETY: The function type follows the driver API. The allocation is large enough. It belongs to the context
        // of the device, which is current, and the synchronous copy reads only `bytes`.
        unsafe {
            let copy = self.function::<unsafe extern "C" fn(u64, *const c_void, usize) -> i32>(c"cuMemcpyHtoD_v2")?;
            check(copy(target, bytes.as_ptr().cast(), bytes.len()), "cuMemcpyHtoD_v2")
        }
    }

    /// Waits for the work on the stream.
    ///
    /// # Errors
    ///
    /// Returns an error if that work or the driver fails.
    pub(super) fn synchronize(&self) -> Result<(), Box<dyn Error>> {
        // SAFETY: The function type follows the driver API. The device owns the stream, and its context is current.
        unsafe {
            let synchronize = self.function::<unsafe extern "C" fn(*mut c_void) -> i32>(c"cuStreamSynchronize")?;
            check(synchronize(self.stream), "cuStreamSynchronize")
        }
    }

    /// Returns the address of an allocation of the device with at least `size_bytes` bytes that starts at `pointer`.
    fn address(&self, pointer: CudaDevicePointer<'_>, size_bytes: usize) -> Result<u64, Box<dyn Error>> {
        // SAFETY: Only the address is used. The callers access the memory after the lookup has confirmed its size.
        let address = unsafe { pointer.to_c_api() }.addr();
        match self.allocations.borrow().get(&address) {
            Some(available) if *available >= size_bytes => Ok(address as u64),
            Some(available) => {
                Err(format!("a copy of {size_bytes} bytes exceeds an array of {available} bytes").into())
            }
            None => Err("the pointer is not the start of an array of the device".into()),
        }
    }

    /// Returns a function of the driver.
    ///
    /// # Safety
    ///
    /// `T` must be the type of the function `name` in the CUDA driver API, and the result must not outlive the device.
    unsafe fn function<T: Copy>(&self, name: &CStr) -> Result<T, libloading::Error> {
        // SAFETY: The caller provides the correct type.
        unsafe { self.library.get::<T>(name.to_bytes_with_nul()) }.map(|function| *function)
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        if self.context.is_null() {
            return;
        }

        // SAFETY: Every borrower of the stream and the memory has ended. The context releases both.
        let status = unsafe {
            self.function::<unsafe extern "C" fn(*mut c_void) -> i32>(c"cuCtxDestroy_v2")
                .map(|destroy| destroy(self.context))
        };

        // A failed kernel leaves the context unusable, and its own error has already been reported.
        if !matches!(status, Ok(0)) {
            eprintln!("`cuCtxDestroy_v2` did not release the context: {status:?}");
        }
    }
}

/// Converts the status of the driver function `name` to an error.
fn check(status: i32, name: &str) -> Result<(), Box<dyn Error>> {
    if status == 0 { Ok(()) } else { Err(format!("`{name}` failed with status {status}").into()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a GPU"]
    fn test_device_new() {
        let first = Device::new().unwrap();

        // The context of a second device would own what the first one allocates from here on, and free it too early.
        let error = Device::new().err().unwrap();
        assert!(!error.is::<NoDevice>());
        assert_eq!(error.to_string(), "the thread already has a current CUDA context");
        let pointer = first.allocate(4).unwrap();
        first.write(pointer, &[1, 2, 3, 4]).unwrap();
        assert_eq!(first.read(pointer, 4).unwrap(), [1, 2, 3, 4]);

        // The thread has no context once the device ends, so the next one can follow.
        drop(first);
        Device::new().unwrap();
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn test_device_read() {
        let device = Device::new().unwrap();
        let pointer = device.allocate(4).unwrap();
        device.write(pointer, &[1, 2, 3, 4]).unwrap();
        assert_eq!(device.read(pointer, 3).unwrap(), [1, 2, 3]);
        assert_eq!(device.read(pointer, 5).unwrap_err().to_string(), "a copy of 5 bytes exceeds an array of 4 bytes");
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn test_device_write() {
        let device = Device::new().unwrap();
        let pointer = device.allocate(4).unwrap();
        assert_eq!(
            device.write(pointer, &[0; 5]).unwrap_err().to_string(),
            "a copy of 5 bytes exceeds an array of 4 bytes"
        );

        // SAFETY: Nothing accesses the memory at this address, which belongs to no allocation.
        let unknown = unsafe { CudaDevicePointer::from_c_api(std::ptr::dangling_mut::<c_void>()) }.unwrap();
        let error = device.write(unknown, &[0]).unwrap_err().to_string();
        assert_eq!(error, "the pointer is not the start of an array of the device");
    }
}
