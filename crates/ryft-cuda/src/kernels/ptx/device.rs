//! First visible CUDA device for standalone PTX programs. Framework integrations can instead supply their own
//! [stream](CudaStream) and [allocations](CudaDevicePointer) to the [launcher](crate::CudaKernelLauncher).

use std::cell::RefCell;
use std::collections::HashMap;
use std::ptr::null_mut;

use crate::drivers::{CudaDriver, CudaDriverApi};
use crate::kernels::ptx::targets::Target;
use crate::{CudaComputeCapability, CudaDevicePointer, CudaStream, CudaVersion, Error as CudaError, ffi};

/// Reason that a CUDA device could not be opened.
#[derive(Debug, thiserror::Error)]
pub enum DeviceError {
    #[error("the CUDA driver did not load: {0}")]
    NoDriver(#[source] CudaError),

    #[error("the CUDA driver found no GPU")]
    NoDevice,

    #[error(transparent)]
    Cuda(#[from] CudaError),
}

impl DeviceError {
    /// Returns whether the host lacks a loadable driver or a visible GPU.
    pub fn is_unavailable(&self) -> bool {
        matches!(self, Self::NoDriver(_) | Self::NoDevice)
    }
}

/// First visible GPU with a private CUDA context and stream. The context stays current on the creating thread.
/// Its handles make the device thread-affine. Drop the device to release its stream and allocations after the
/// [launchers](crate::CudaKernelLauncher) and [graphs](crate::CudaKernelGraph) using them have shut down.
///
/// The driver loads on [construction](Self::new). Tracing, emitting and assembling PTX do not require this owner.
pub struct Device {
    /// Retains the library behind both function tables.
    driver: CudaDriver,

    /// Additional functions for creating the context and transferring memory.
    api: ffi::DeviceApi,

    /// Context owning the stream and allocations.
    context: *mut ffi::CUctx_st,

    /// Non-default stream for initialization and launches.
    stream: *mut ffi::CUstream_st,

    /// Version of the architecture.
    compute_capability: CudaComputeCapability,

    /// Start address and byte size of every live allocation.
    allocations: RefCell<HashMap<u64, usize>>,
}

impl Device {
    /// Creates a context on the first visible GPU and makes it current.
    ///
    /// # Errors
    ///
    /// Use [`DeviceError::is_unavailable`] to detect hosts without a driver or GPU. Returns a
    /// [driver error](CudaError) for initialization failures, an incompatible driver, or an existing current
    /// context on this thread. The device never replaces another context.
    pub fn new() -> Result<Self, DeviceError> {
        // CUDA_ERROR_NO_DEVICE may be reported by cuInit before device enumeration is available.
        let driver =
            CudaDriver::load_with(CudaVersion::CUDA_12_0, DeviceError::NoDriver).map_err(|error| match error {
                DeviceError::Cuda(CudaError::Driver { code: 100, .. }) => DeviceError::NoDevice,
                _ => error,
            })?;
        Self::open(driver)
    }

    /// Returns the target for kernels that run on the GPU.
    ///
    /// # Errors
    ///
    /// Returns an error if the PTX language has no target for this GPU.
    pub fn target(&self) -> Result<Target, CudaError> {
        Target::for_device(self.compute_capability).ok_or_else(|| {
            CudaError::unavailable(format!("no kernels for GPUs with compute capability {}", self.compute_capability))
        })
    }

    /// Borrows the private stream for a launch or graph capture in this device's current context.
    pub fn stream(&self) -> CudaStream<'_> {
        // SAFETY: Construction validated this handle. The context and stream outlive the borrow.
        unsafe { CudaStream::from_c_api(self.stream.cast()) }.unwrap()
    }

    /// Allocates `size_bytes` bytes until the device is dropped. The device clears them on its stream before
    /// any subsequent launch or host access.
    ///
    /// # Errors
    ///
    /// Returns an error if the size is zero, the context is no longer current, or the driver fails.
    pub fn allocate(&self, size_bytes: usize) -> Result<CudaDevicePointer<'_>, CudaError> {
        if size_bytes == 0 {
            return Err(CudaError::invalid_argument("a CUDA allocation requires at least one byte"));
        }

        self.validate_context()?;

        let mut address = 0;

        // SAFETY: The context is current and the output slot is writable.
        self.driver
            .api()
            .validate_status(unsafe { (self.api.allocate())(&mut address, size_bytes) }, "cuMemAlloc")?;

        // SAFETY: The address belongs to this device for the lifetime of the borrow.
        let pointer = unsafe { CudaDevicePointer::from_c_api(address as usize as *mut _) }?;

        // SAFETY: This fresh allocation holds exactly size_bytes. No caller can use it before initialization.
        let status = unsafe { (self.api.fill())(address, 0, size_bytes, self.stream) };
        if let Err(error) = self.driver.api().validate_status(status, "cuMemsetD8Async") {
            self.release(address);
            return Err(error);
        }

        self.allocations.borrow_mut().insert(address, size_bytes);

        Ok(pointer)
    }

    /// Starts a group of allocations that can be released together after a graph shuts down.
    #[cfg(feature = "kernels")]
    pub(super) fn allocations(&self) -> Allocations<'_> {
        Allocations { device: self, addresses: RefCell::new(Vec::new()) }
    }

    /// Copies the first `size_bytes` bytes of an allocation to the host after the work on the stream.
    ///
    /// # Errors
    ///
    /// Returns an error if `source` is not the start of a sufficiently large allocation of this device,
    /// the context is no longer current, or the driver fails.
    pub fn read(&self, source: CudaDevicePointer<'_>, size_bytes: usize) -> Result<Vec<u8>, CudaError> {
        let source = self.address(source, size_bytes)?;
        self.synchronize()?;

        let mut bytes = vec![0; size_bytes];

        // SAFETY: The source has been initialized, its stream is idle and the copy fits both allocations.
        let status = unsafe { (self.api.download())(bytes.as_mut_ptr().cast(), source, size_bytes) };
        self.driver.api().validate_status(status, "cuMemcpyDtoH")?;

        Ok(bytes)
    }

    /// Copies `bytes` to the start of an allocation after the work on the stream.
    ///
    /// # Errors
    ///
    /// Returns an error if `target` is not the start of a sufficiently large allocation of this device,
    /// the context is no longer current, or the driver fails.
    pub fn write(&self, target: CudaDevicePointer<'_>, bytes: &[u8]) -> Result<(), CudaError> {
        let target = self.address(target, bytes.len())?;
        self.synchronize()?;

        // SAFETY: The allocation is large enough and idle. The host slice outlives the synchronous copy.
        let status = unsafe { (self.api.upload())(target, bytes.as_ptr().cast(), bytes.len()) };
        self.driver.api().validate_status(status, "cuMemcpyHtoD")
    }

    /// Waits for work on the stream.
    ///
    /// # Errors
    ///
    /// Returns an error if the context is no longer current, stream capture is active, or the driver fails.
    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.validate_context()?;

        // SAFETY: The device owns the stream and its context is current.
        self.driver
            .api()
            .validate_status(unsafe { (self.api.stream_synchronize())(self.stream) }, "cuStreamSynchronize")
    }

    /// Opens a device using the loaded driver. Once the context exists, the owner handles partial initialization
    /// failures as well as normal shutdown.
    fn open(driver: CudaDriver) -> Result<Self, DeviceError> {
        let api = driver.api().device_api()?;
        let mut current = null_mut();

        // SAFETY: The output slot is valid and the driver has been initialized.
        driver
            .api()
            .validate_status(unsafe { (driver.api().context_get_current())(&mut current) }, "cuCtxGetCurrent")?;

        if !current.is_null() {
            return Err(CudaError::invalid_argument("the thread already has a current CUDA context").into());
        }

        let mut count = 0;

        // SAFETY: The output slot is valid.
        driver.api().validate_status(unsafe { (api.device_count())(&mut count) }, "cuDeviceGetCount")?;

        if count == 0 {
            return Err(DeviceError::NoDevice);
        }

        let mut ordinal = 0;

        // SAFETY: The first ordinal exists and the output slot is valid.
        driver.api().validate_status(unsafe { (api.device_get())(&mut ordinal, 0) }, "cuDeviceGet")?;

        let compute_capability = driver.device_compute_capability(ordinal)?;

        let mut context = null_mut();

        // SAFETY: The ordinal identifies a visible device, the thread has no context and the output slot is valid.
        driver
            .api()
            .validate_status(unsafe { (api.context_create())(&mut context, 0, ordinal) }, "cuCtxCreate")?;

        if context.is_null() {
            return Err(CudaError::internal("the CUDA driver created a null context").into());
        }

        let mut device = Self {
            driver,
            api,
            context,
            stream: null_mut(),
            compute_capability,
            allocations: RefCell::new(HashMap::new()),
        };

        let mut stream = null_mut();

        // SAFETY: The new context is current on this thread and the output slot is valid.
        device
            .driver
            .api()
            .validate_status(unsafe { (device.api.stream_create())(&mut stream, 0) }, "cuStreamCreate")?;

        // SAFETY: The new context owns the stream. Reject a null or default handle before publishing the device.
        unsafe { CudaStream::from_c_api(stream.cast()) }?;

        device.stream = stream;

        Ok(device)
    }

    /// Checks that the device's stream still belongs to the current context and is outside capture.
    fn validate_context(&self) -> Result<(), CudaError> {
        // SAFETY: The stream and context remain live until the device is dropped.
        unsafe { self.driver.context_for_stream(self.stream) }?;
        Ok(())
    }

    /// Returns the address of an allocation of the device with at least `size_bytes` bytes that starts at `pointer`.
    fn address(&self, pointer: CudaDevicePointer<'_>, size_bytes: usize) -> Result<u64, CudaError> {
        // SAFETY: Only the address is used here. The lookup validates ownership and size before any copy.
        let address = unsafe { pointer.to_c_api() }.addr() as u64;
        match self.allocations.borrow().get(&address) {
            Some(available) if *available >= size_bytes => Ok(address),
            Some(available) => Err(CudaError::invalid_argument(format!(
                "a copy of {size_bytes} bytes exceeds an array of {available} bytes"
            ))),
            None => Err(CudaError::invalid_argument("the pointer is not the start of an array of the device")),
        }
    }

    /// Releases an allocation after its last use. The context reclaims any allocation the driver cannot free.
    fn release(&self, address: u64) {
        self.allocations.borrow_mut().remove(&address);

        // SAFETY: The allocation belongs to this context and no caller can use it again.
        let status = unsafe { (self.api.free())(address) };

        if let Err(error) = self.driver.api().validate_status(status, "cuMemFree") {
            error.record_cleanup_error();
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        if !self.stream.is_null()
            && let Err(error) = self.synchronize()
        {
            error.record_cleanup_error();
        }

        // SAFETY: All borrows have ended. Context destruction also reclaims the private stream, outstanding
        // allocations and any resources whose individual shutdown failed.
        let status = unsafe { (self.api.context_destroy())(self.context) };
        if let Err(error) = self.driver.api().validate_status(status, "cuCtxDestroy") {
            error.record_cleanup_error();
        }
    }
}

/// Storage owned by a single pass. The graph must finish using its addresses before the group is released.
#[cfg(feature = "kernels")]
pub(super) struct Allocations<'d> {
    /// Device that owns the CUDA context.
    device: &'d Device,

    /// Allocations to release once the pass has completed.
    addresses: RefCell<Vec<u64>>,
}

#[cfg(feature = "kernels")]
impl<'d> Allocations<'d> {
    /// Allocates storage for one pass.
    ///
    /// # Safety
    ///
    /// The pointer carries the device lifetime so a graph and its storage can share one owner. The caller must
    /// stop using it before dropping this group or call [`Self::retain`] if completion is uncertain.
    pub(super) unsafe fn allocate(&self, size_bytes: usize) -> Result<CudaDevicePointer<'d>, CudaError> {
        let pointer = self.device.allocate(size_bytes)?;

        // SAFETY: Only the address is recorded, and this group owns the new allocation.
        self.addresses.borrow_mut().push(unsafe { pointer.to_c_api() }.addr() as u64);

        Ok(pointer)
    }

    /// Leaves allocations to context destruction when a graph might still use them.
    pub(super) fn retain(&mut self) {
        self.addresses.get_mut().clear();
    }
}

#[cfg(feature = "kernels")]
impl Drop for Allocations<'_> {
    fn drop(&mut self) {
        if self.addresses.get_mut().is_empty() {
            return;
        }

        if let Err(error) = self.device.synchronize() {
            error.record_cleanup_error();
            return;
        }

        for address in self.addresses.get_mut().drain(..) {
            self.device.release(address);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::c_void;

    use pretty_assertions::assert_eq;

    use crate::drivers::tests::{calls, device_driver, fail, set_stream, test_driver};

    use super::*;

    #[test]
    #[ignore = "requires a GPU"]
    fn test_device_new() {
        let first = Device::new().unwrap();

        // The context of a second device would own what the first one allocates from here on, and free it too early.
        let error = Device::new().err().unwrap();
        assert!(!error.is_unavailable());
        assert_eq!(error.to_string(), "the thread already has a current CUDA context");
        let pointer = first.allocate(4).unwrap();
        assert_eq!(first.read(pointer, 4).unwrap(), [0; 4]);
        first.write(pointer, &[1, 2, 3, 4]).unwrap();
        assert_eq!(first.read(pointer, 4).unwrap(), [1, 2, 3, 4]);

        // The thread has no context once the device ends, so the next one can follow.
        drop(first);
        Device::new().unwrap();
    }

    #[test]
    fn test_device_new_context_ownership() {
        let error = Device::open(test_driver()).err().unwrap();
        assert!(matches!(
            &error,
            DeviceError::Cuda(CudaError::InvalidArgument { message, .. })
                if message == "the thread already has a current CUDA context"
        ));
        assert_eq!(calls(), ["cuCtxGetCurrent"]);

        let driver = device_driver();
        fail("cuStreamCreate", [123]);
        let error = Device::open(driver).err().unwrap();
        assert!(matches!(
            &error,
            DeviceError::Cuda(CudaError::Driver { operation, code: 123, .. }) if operation == "cuStreamCreate"
        ));
        assert!(calls().ends_with(&["cuStreamCreate", "cuCtxDestroy"]));
    }

    #[cfg(not(any(
        all(target_os = "linux", target_pointer_width = "64"),
        all(target_os = "windows", target_pointer_width = "64"),
    )))]
    #[test]
    fn test_device_new_without_driver() {
        let error = Device::new().err().unwrap();
        assert!(matches!(
            &error,
            DeviceError::NoDriver(CudaError::Unavailable { message, .. })
                if message == &format!("the CUDA Driver API is unavailable on `{}`", std::env::consts::OS)
        ));
    }

    #[test]
    fn test_device_target() {
        let device = Device::open(device_driver()).unwrap();
        assert_eq!(device.target().unwrap(), Target::Sm100a);
    }

    #[test]
    fn test_device_allocate() {
        let device = Device::open(device_driver()).unwrap();
        assert!(matches!(
            device.allocate(0),
            Err(CudaError::InvalidArgument { message, .. }) if message == "a CUDA allocation requires at least one byte"
        ));
        fail("cuMemsetD8Async", [123]);
        assert!(matches!(
            device.allocate(4),
            Err(CudaError::Driver { operation, code: 123, .. }) if operation == "cuMemsetD8Async"
        ));
        assert!(calls().ends_with(&["cuMemAlloc", "cuMemsetD8Async", "cuMemFree"]));
        assert!(device.allocations.borrow().is_empty());

        let pointer = device.allocate(4).unwrap();
        assert!(calls().ends_with(&["cuMemAlloc", "cuMemsetD8Async"]));
        device.write(pointer, &[1, 2, 3, 4]).unwrap();
        assert!(calls().ends_with(&["cuStreamSynchronize", "cuMemcpyHtoD"]));
        device.read(pointer, 4).unwrap();
        assert!(calls().ends_with(&["cuStreamSynchronize", "cuMemcpyDtoH"]));
        drop(device);
        assert!(calls().ends_with(&["cuStreamSynchronize", "cuCtxDestroy"]));
    }

    #[cfg(feature = "kernels")]
    #[test]
    fn test_device_allocations() {
        let device = Device::open(device_driver()).unwrap();
        let storage = device.allocations();
        // SAFETY: No pointer escapes the group.
        unsafe { storage.allocate(4) }.unwrap();
        drop(storage);
        assert!(calls().ends_with(&["cuStreamSynchronize", "cuMemFree"]));
        assert!(device.allocations.borrow().is_empty());

        // A failed shutdown can leave a graph referring to its storage until context teardown.
        let mut storage = device.allocations();
        // SAFETY: The pointer stays live until device destruction.
        unsafe { storage.allocate(4) }.unwrap();
        storage.retain();
        drop(storage);
        assert!(calls().ends_with(&["cuMemAlloc", "cuMemsetD8Async"]));
        assert_eq!(device.allocations.borrow().len(), 1);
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
    }

    #[test]
    fn test_device_write_unknown_address() {
        let device = Device::open(device_driver()).unwrap();
        // SAFETY: The opaque mock address never reaches CUDA.
        let unknown = unsafe { CudaDevicePointer::from_c_api(std::ptr::dangling_mut::<c_void>()) }.unwrap();
        assert!(matches!(
            device.write(unknown, &[0]),
            Err(CudaError::InvalidArgument { message, .. })
                if message == "the pointer is not the start of an array of the device"
        ));
    }

    #[test]
    fn test_device_synchronize() {
        let device = Device::open(device_driver()).unwrap();
        set_stream(1, 0);
        assert!(matches!(
            device.synchronize(),
            Err(CudaError::Unavailable { message, .. })
                if message == "CUDA kernel launches on capturing streams are unsupported"
        ));
        assert!(calls().ends_with(&["cuStreamIsCapturing"]));
        set_stream(0, 0);
        device.synchronize().unwrap();
        assert!(calls().ends_with(&["cuStreamSynchronize"]));
    }
}
