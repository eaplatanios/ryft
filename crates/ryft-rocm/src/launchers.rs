//! Asynchronous submission and bounded module retention across HIP devices.
//!
//! A [`RocmKernelLauncher`] serializes module lookup, submission and eviction. A cache hit reuses the loaded function
//! and device limits, but each invocation can supply different dimensions and pointers. Eviction and shutdown wait on
//! the owning device before releasing modules that may still be in use.

use std::sync::Mutex;

use crate::drivers::{HipDeviceLimits, HipDriver, HipFunction, HipModule};
use crate::{Error, RocmKernelArtifact, RocmKernelLaunch};

// TODO(eaplatanios): Review this module.

/// A HIP launcher with a shared budget for modules in the devices' primary contexts.
///
/// The cache holds at most 128 modules and 256 MiB of source images by default. The latter bounds the sum of the image
/// lengths and does not predict the native memory used by HIP. Only a miss that needs eviction or a
/// [shutdown](Self::shutdown) waits for outstanding work. Both can wait for unrelated streams on the same device.
///
/// Drop attempts shutdown and reports failures through [`Error::take_cleanup_errors`]. Call [`Self::shutdown`]
/// explicitly before tearing down the embedding runtime to allow cleanup to be retried.
pub struct RocmKernelLauncher {
    /// Driver retained through the lifetime of all loaded modules.
    driver: HipDriver,

    /// Module ownership and recency order, shared by all submitting threads.
    state: Mutex<RocmKernelLauncherState>,

    /// Maximum number of modules retained across all devices.
    maximum_entries: usize,

    /// Maximum sum of source image lengths across all devices.
    maximum_artifact_bytes: usize,
}

impl RocmKernelLauncher {
    /// Initializes HIP and creates an empty launcher with the default cache limits.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unavailable`] for unsupported platforms, missing symbols or incompatible HIP versions, or
    /// [`Error::Driver`] if the runtime query or initialization fails.
    pub fn new() -> Result<Self, Error> {
        Self::with_cache_limits(128, 256 * 1024 * 1024)
    }

    /// Initializes the supplied driver and starts accepting launches.
    fn from_driver(driver: HipDriver, maximum_entries: usize, maximum_artifact_bytes: usize) -> Result<Self, Error> {
        driver.initialize()?;

        Ok(Self {
            driver,
            state: Mutex::new(RocmKernelLauncherState { kernels: Vec::new(), closed: false }),
            maximum_entries,
            maximum_artifact_bytes,
        })
    }

    /// Creates a launcher with explicit limits on module count and total source image bytes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] for a zero limit or the same initialization errors as [`Self::new`].
    pub fn with_cache_limits(maximum_entries: usize, maximum_artifact_bytes: usize) -> Result<Self, Error> {
        if maximum_entries == 0 || maximum_artifact_bytes == 0 {
            return Err(Error::invalid_argument("rocm cache limits must be positive"));
        }
        Self::from_driver(HipDriver::new()?, maximum_entries, maximum_artifact_bytes)
    }

    /// Submits a trusted kernel to the borrowed stream. The embedding runtime controls ordering and completion.
    ///
    /// # Errors
    ///
    /// Validation, capture, cache, device selection and module errors can prevent submission. A failure during or after
    /// the native launch returns [`Error::Submission`] with the original cause. Work may already be queued in that
    /// case. Keep the stream and buffers alive until completion and avoid blind retries. If restoring the caller's
    /// device fails, the launcher accepts only cleanup requests.
    ///
    /// # Safety
    ///
    /// The caller must trust the executable image and supply its actual pointer ABI, grid, block and dynamic shared
    /// memory requirements. Artifact checks cannot establish these from machine code. All addresses must satisfy the
    /// kernel's bounds, alignment, access permissions and aliasing rules. Ensure input readiness and keep the stream
    /// and allocations valid on the same primary context through asynchronous completion.
    ///
    /// Keep the HIP runtime and all devices used by this launcher valid without reset through shutdown or drop. Exclude
    /// HIP graph capture throughout the process during this call and cleanup, including drop. Eviction can synchronize
    /// a device and invalidate captures on other devices. No graph may reference the modules. Callbacks that can block
    /// device completion must not reenter the launcher.
    pub unsafe fn launch(&self, artifact: &RocmKernelArtifact, launch: &RocmKernelLaunch<'_>) -> Result<(), Error> {
        if launch.arguments().len() != artifact.parameter_count() {
            return Err(Error::invalid_argument("rocm launch argument count does not match the artifact"));
        }
        let bytes = artifact.image().len();
        if bytes > self.maximum_artifact_bytes {
            return Err(Error::invalid_argument("rocm artifact exceeds the launcher cache byte budget"));
        }

        let mut state = self.state.lock().expect("rocm launcher mutex poisoned");
        if state.closed {
            return Err(Error::unavailable("rocm launcher is shut down"));
        }

        let device = self.driver.stream_device(launch.stream())?;
        let content_hash = artifact.content_hash();
        let dimensions = artifact.launch_dimensions();
        let index = state.kernels.iter().rposition(|kernel| {
            kernel.device == device && kernel.content_hash == content_hash && kernel.function.is_some()
        });

        // Geometry is independent of the image digest. Reject incompatible launches before changing cache order.
        let limits = if let Some(index) = index {
            state.kernels[index].function.as_ref().unwrap().validate(dimensions)?;
            state.kernels[index..].rotate_left(1);
            None
        } else {
            // Finish any evictions on their owning devices before selecting the incoming device.
            let limits = self.driver.device_limits(device, artifact)?;
            state.make_room(&self.driver, self.maximum_entries, self.maximum_artifact_bytes - bytes)?;
            Some(limits)
        };

        let RocmKernelLauncherState { kernels, closed } = &mut *state;
        let mut submitted = false;
        let result = self.driver.with_device(device, closed, || {
            if let Some(limits) = limits {
                // SAFETY: The caller supplies a complete, trusted image for the selected device.
                unsafe { self.load(kernels, device, artifact, limits) }?;
            }

            let function = kernels.last().unwrap().function.as_ref().unwrap();

            // From here on even a failed device restoration can leave work in flight.
            submitted = true;

            // SAFETY: The selected function remains loaded and the caller guarantees the launch ABI and lifetimes.
            unsafe { self.driver.launch(function, dimensions, launch) }
        });

        result.map_err(|error| if submitted { Error::Submission { source: Box::new(error) } } else { error })
    }

    /// Closes the launcher to new submissions, waits on affected devices and unloads their modules. Calling this again
    /// retries incomplete cleanup. A successful shutdown has no further work to do.
    ///
    /// # Errors
    ///
    /// Returns the HIP error if device selection, synchronization, unloading or restoration fails.
    ///
    /// # Safety
    ///
    /// The runtime owns the primary contexts. They must remain valid without reset through cleanup. Exclude HIP graph
    /// capture throughout the process and ensure no graph references a cached module. Callbacks that can block
    /// synchronization must not reenter this launcher.
    pub unsafe fn shutdown(&self) -> Result<(), Error> {
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        state.closed = true;
        let count = state.kernels.len();
        state.drain(&self.driver, count)
    }

    /// Loads and validates a function before admitting it to the cache.
    ///
    /// # Safety
    ///
    /// The device must be current and the caller must guarantee a complete, trusted image.
    unsafe fn load(
        &self,
        kernels: &mut Vec<RocmLoadedKernel>,
        device: i32,
        artifact: &RocmKernelArtifact,
        limits: HipDeviceLimits,
    ) -> Result<(), Error> {
        let mut kernel = RocmLoadedKernel {
            device,
            content_hash: artifact.content_hash(),
            bytes: artifact.image().len(),
            // SAFETY: The caller guarantees a trusted image for this device.
            module: unsafe { self.driver.load(artifact) }?,
            function: None,
        };

        match self.driver.function(&kernel.module, artifact, limits) {
            Ok(function) => {
                kernel.function = Some(function);
                kernels.push(kernel);
                Ok(())
            }
            Err(error) => {
                // SAFETY: No work was submitted from this module. Retain it for cleanup if unloading fails.
                if let Err(cleanup) = unsafe { self.driver.unload(&kernel.module) } {
                    cleanup.record_cleanup();
                    kernels.insert(0, kernel);
                }

                Err(error)
            }
        }
    }
}

impl Drop for RocmKernelLauncher {
    fn drop(&mut self) {
        // SAFETY: A launch requires valid devices and capture exclusion through teardown.
        if let Err(error) = unsafe { self.shutdown() } {
            error.record_cleanup();

            // Keep the library alive if native work could still reference one of its modules.
            if !self.state.get_mut().unwrap_or_else(|error| error.into_inner()).kernels.is_empty() {
                self.driver.keep_library_loaded();
            }
        }
    }
}

/// Cache state protected by the launcher's submission lock.
struct RocmKernelLauncherState {
    /// Owned modules ordered from least to most recently used.
    kernels: Vec<RocmLoadedKernel>,

    /// Whether shutdown has begun or device restoration has failed.
    closed: bool,
}

impl RocmKernelLauncherState {
    /// Retains the most recent entries that fit alongside the incoming module. Failed rollbacks are always at the front
    /// and get another cleanup attempt before the next load.
    fn make_room(
        &mut self,
        driver: &HipDriver,
        maximum_entries: usize,
        mut remaining_bytes: usize,
    ) -> Result<(), Error> {
        let mut count = self.kernels.len();
        for kernel in self.kernels.iter().rev().take(maximum_entries - 1) {
            if kernel.function.is_none() || kernel.bytes > remaining_bytes {
                break;
            }
            remaining_bytes -= kernel.bytes;
            count -= 1;
        }

        self.drain(driver, count)
    }

    /// Unloads the oldest `count` modules with at most one wait per affected device. Remove each module as soon as
    /// unloading succeeds so that a later error cannot cause a second unload.
    fn drain(&mut self, driver: &HipDriver, mut count: usize) -> Result<(), Error> {
        while count > 0 {
            let device = self.kernels[0].device;
            driver.with_device(device, &mut self.closed, || {
                let mut synchronized = false;
                let mut index = 0;

                while index < count {
                    let kernel = &self.kernels[index];
                    if kernel.device != device {
                        index += 1;
                        continue;
                    }

                    if !synchronized && kernel.function.is_some() {
                        driver.synchronize()?;
                        synchronized = true;
                    }

                    // SAFETY: All prior work has completed or this module never launched. The lock excludes users.
                    unsafe { driver.unload(&kernel.module) }?;
                    self.kernels.remove(index);
                    count -= 1;
                }

                Ok(())
            })?;
        }

        Ok(())
    }
}

/// A module charged against both cache budgets until HIP releases it.
struct RocmLoadedKernel {
    /// Device ordinal identifying the primary context for the module's lifetime.
    device: i32,

    /// Image and entry identity independent of launch dimensions.
    content_hash: [u8; 32],

    /// Source image length charged against the byte limit.
    bytes: usize,

    /// Native module owned by the launcher.
    module: HipModule,

    /// Resolved entry, absent only if loading the function and the compensating unload both failed.
    function: Option<HipFunction>,
}

#[cfg(test)]
pub(crate) mod tests {
    use std::ptr;
    use std::sync::Arc;

    use pretty_assertions::assert_eq;

    use crate::drivers::tests::{Call, DEVICE, driver, fail, set_capture, take_calls};
    use crate::tests::{dot_artifact, vector_artifact};
    use crate::{RocmDevicePointer, RocmKernelLaunchDimensions, RocmStream};

    use super::*;

    /// Creates an empty launcher for testing the XLA runtime's ownership without native submission.
    #[cfg(feature = "xla")]
    pub(crate) fn test_launcher() -> RocmKernelLauncher {
        let (_guard, driver) = driver();
        RocmKernelLauncher::from_driver(driver, 1, 1024 * 1024).unwrap()
    }

    /// Exercises a destructor failure under the shared driver test lock held by the cleanup queue test.
    pub(crate) fn drop_with_unload_failure(driver: HipDriver) {
        let launcher = RocmKernelLauncher::from_driver(driver, 1, 1024 * 1024).unwrap();
        unsafe { launcher.launch(&vector_artifact(), &launch(0)) }.unwrap();
        fail([Call::Unload(0, 16)]);
    }

    /// Supplies opaque stream and allocation addresses that only the injected driver receives.
    fn launch(device: usize) -> RocmKernelLaunch<'static> {
        // SAFETY: No address is passed to HIP or dereferenced by the injected driver.
        unsafe {
            RocmKernelLaunch::new(
                RocmStream::from_raw(ptr::without_provenance_mut(8 + device)).unwrap(),
                [16, 32, 48].map(|address| RocmDevicePointer::from_raw(ptr::without_provenance_mut(address)).unwrap()),
            )
        }
    }

    /// Keeps just the operations that establish module lifetime and device ordering.
    fn module_calls() -> Vec<Call> {
        take_calls()
            .into_iter()
            .filter(|call| matches!(call, Call::Load(_) | Call::Synchronize(_) | Call::Unload(_, _)))
            .collect::<Vec<_>>()
    }

    /// Expected native arguments for the first vector submission on a given device.
    fn vector_launch(device: i32) -> Call {
        Call::Launch {
            device,
            function: 16,
            grid: [1; 3],
            block: [256, 1, 1],
            shared_memory_bytes: 0,
            stream: 8 + device as usize,
            arguments: [16, 32, 48],
        }
    }

    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    #[test]
    fn test_rocm_kernel_launcher_new() {
        assert!(matches!(RocmKernelLauncher::new(), Err(Error::Unavailable { message })
            if message == "rocm kernel execution requires 64-bit Linux"));
    }

    #[test]
    fn test_rocm_kernel_launcher_with_cache_limits() {
        for (entries, bytes) in [(0, 1), (1, 0)] {
            assert!(matches!(
                RocmKernelLauncher::with_cache_limits(entries, bytes),
                Err(Error::InvalidArgument { message }) if message == "rocm cache limits must be positive"
            ));
        }
    }

    #[test]
    fn test_rocm_kernel_launcher_launch() {
        let (_guard, driver) = driver();
        let launcher = RocmKernelLauncher::from_driver(driver, 1, 1024 * 1024).unwrap();
        let artifact = vector_artifact();

        assert_eq!(unsafe { launcher.launch(&artifact, &launch(0)) }, Ok(()));
        assert_eq!(
            take_calls(),
            [
                Call::Version,
                Call::Initialize,
                Call::Capture,
                Call::Properties(0),
                Call::GetDevice,
                Call::Load(0),
                Call::Function,
                Call::Attribute(0),
                Call::Attribute(1),
                vector_launch(0),
            ]
        );

        // Changing dimensions reuses the same function and resource queries.
        let dimensions = RocmKernelLaunchDimensions::new([2, 3, 4], [64, 2, 2], 4096).unwrap();
        let changed = artifact.with_launch_dimensions(dimensions).unwrap();
        assert_eq!(unsafe { launcher.launch(&changed, &launch(0)) }, Ok(()));
        assert_eq!(
            take_calls(),
            [
                Call::Capture,
                Call::GetDevice,
                Call::Launch {
                    device: 0,
                    function: 16,
                    grid: [2, 3, 4],
                    block: [64, 2, 2],
                    shared_memory_bytes: 4096,
                    stream: 8,
                    arguments: [16, 32, 48],
                },
            ]
        );
    }

    #[test]
    fn test_rocm_kernel_launcher_launch_rejections() {
        let (_guard, driver) = driver();
        let artifact = vector_artifact();
        let launcher = RocmKernelLauncher::from_driver(driver, 1, artifact.image().len()).unwrap();
        let empty = RocmKernelLaunch::new(launch(0).stream(), []);

        assert_eq!(
            unsafe { launcher.launch(&artifact, &empty) },
            Err(Error::invalid_argument("rocm launch argument count does not match the artifact"))
        );
        assert_eq!(
            unsafe { launcher.launch(&dot_artifact(), &launch(0)) },
            Err(Error::invalid_argument("rocm artifact exceeds the launcher cache byte budget"))
        );

        set_capture(1);
        assert_eq!(
            unsafe { launcher.launch(&artifact, &launch(0)) },
            Err(Error::unavailable("rocm graph capture is unsupported"))
        );
        assert_eq!(take_calls(), [Call::Version, Call::Initialize, Call::Capture]);
    }

    #[test]
    fn test_rocm_kernel_launcher_launch_cached_limits() {
        let (_guard, driver) = driver();
        let launcher = RocmKernelLauncher::from_driver(driver, 2, 1024 * 1024).unwrap();
        let artifact = vector_artifact();

        unsafe { launcher.launch(&artifact, &launch(0)) }.unwrap();
        unsafe { launcher.launch(&dot_artifact(), &launch(0)) }.unwrap();

        for (grid, block, bytes, message) in [
            ([1, 65536, 1], [256, 1, 1], 0, "rocm launch dimensions exceed device limits"),
            ([1; 3], [1, 1, 128], 0, "rocm launch dimensions exceed device limits"),
            ([1; 3], [256, 1, 1], 65537, "rocm shared memory exceeds device limits"),
            ([1; 3], [256, 1, 1], 64513, "rocm static and dynamic shared memory exceed device limits"),
        ] {
            let dimensions = RocmKernelLaunchDimensions::new(grid, block, bytes).unwrap();
            let changed = artifact.with_launch_dimensions(dimensions).unwrap();
            assert_eq!(unsafe { launcher.launch(&changed, &launch(0)) }, Err(Error::invalid_argument(message)));
        }

        // Invalid attempts must not promote the entry or change the caller's device.
        assert_eq!(launcher.state.lock().unwrap().kernels[0].content_hash, artifact.content_hash());
        assert_eq!(take_calls().last(), Some(&Call::Capture));

        let dimensions = RocmKernelLaunchDimensions::new([1; 3], [256, 1, 1], 64512).unwrap();
        let changed = artifact.with_launch_dimensions(dimensions).unwrap();
        assert_eq!(unsafe { launcher.launch(&changed, &launch(0)) }, Ok(()));
    }

    #[test]
    fn test_rocm_kernel_launcher_launch_invalid_initial_limits() {
        let (_guard, driver) = driver();
        let launcher = RocmKernelLauncher::from_driver(driver, 1, 1024 * 1024).unwrap();
        let dimensions = RocmKernelLaunchDimensions::new([1; 3], [256, 1, 1], 65536).unwrap();
        let artifact = vector_artifact().with_launch_dimensions(dimensions).unwrap();

        assert_eq!(
            unsafe { launcher.launch(&artifact, &launch(0)) },
            Err(Error::invalid_argument("rocm static and dynamic shared memory exceed device limits"))
        );
        assert!(launcher.state.lock().unwrap().kernels.is_empty());
        assert!(take_calls().ends_with(&[Call::Attribute(1), Call::Unload(0, 16)]));
    }

    #[test]
    fn test_rocm_kernel_launcher_launch_eviction() {
        let (_guard, driver) = driver();
        let launcher = RocmKernelLauncher::from_driver(driver, 1, 1024 * 1024).unwrap();
        let artifact = vector_artifact();
        DEVICE.set(2);

        unsafe { launcher.launch(&artifact, &launch(0)) }.unwrap();
        assert_eq!(DEVICE.get(), 2);
        unsafe { launcher.launch(&artifact, &launch(1)) }.unwrap();
        assert_eq!(DEVICE.get(), 2);
        unsafe { launcher.shutdown() }.unwrap();
        assert_eq!(DEVICE.get(), 2);

        assert_eq!(
            module_calls(),
            [
                Call::Load(0),
                Call::Synchronize(0),
                Call::Unload(0, 16),
                Call::Load(1),
                Call::Synchronize(1),
                Call::Unload(1, 32),
            ]
        );
    }

    #[test]
    fn test_rocm_kernel_launcher_launch_byte_budget() {
        let (_guard, driver) = driver();
        let artifact = vector_artifact();
        let launcher = RocmKernelLauncher::from_driver(driver, 3, 2 * artifact.image().len()).unwrap();

        // The second use of device 0 promotes it ahead of device 1. Only the byte budget forces an eviction.
        for device in [0, 1, 0, 2] {
            assert_eq!(unsafe { launcher.launch(&artifact, &launch(device)) }, Ok(()));
        }

        assert_eq!(
            module_calls(),
            [Call::Load(0), Call::Load(1), Call::Synchronize(1), Call::Unload(1, 32), Call::Load(2)]
        );
    }

    #[test]
    fn test_rocm_kernel_launcher_launch_incomplete_module() {
        let (_guard, driver) = driver();
        let launcher = RocmKernelLauncher::from_driver(driver, 2, 1024 * 1024).unwrap();
        let artifact = vector_artifact();

        // A failed lookup needs no device wait. If its unload fails too, retain ownership until the next miss.
        fail([Call::Function, Call::Unload(0, 16)]);
        assert_eq!(
            unsafe { launcher.launch(&artifact, &launch(0)) },
            Err(Error::Driver { operation: "hipModuleGetFunction", code: 700 })
        );
        assert_eq!(Error::take_cleanup_errors(), [Error::Driver { operation: "hipModuleUnload", code: 700 }]);
        assert_eq!(launcher.state.lock().unwrap().kernels.len(), 1);

        assert_eq!(unsafe { launcher.launch(&artifact, &launch(0)) }, Ok(()));
        assert_eq!(launcher.state.lock().unwrap().kernels.len(), 1);
        assert_eq!(module_calls(), [Call::Load(0), Call::Unload(0, 16), Call::Unload(0, 16), Call::Load(0)]);
    }

    #[test]
    fn test_rocm_kernel_launcher_launch_submission_failure() {
        let (_guard, driver) = driver();
        let launcher = RocmKernelLauncher::from_driver(driver, 1, 1024 * 1024).unwrap();

        // A secondary restoration error must not hide the original submission failure.
        fail([vector_launch(1), Call::SetDevice(0)]);
        assert_eq!(
            unsafe { launcher.launch(&vector_artifact(), &launch(1)) },
            Err(Error::Submission {
                source: Box::new(Error::Driver { operation: "hipModuleLaunchKernel", code: 700 })
            })
        );
        assert_eq!(Error::take_cleanup_errors(), [Error::Driver { operation: "hipSetDevice", code: 700 }]);

        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        assert!(take_calls().ends_with(&[Call::Synchronize(1), Call::Unload(1, 16)]));
    }

    #[test]
    fn test_rocm_kernel_launcher_launch_restoration_failure() {
        let (_guard, driver) = driver();
        let launcher = RocmKernelLauncher::from_driver(driver, 1, 1024 * 1024).unwrap();
        let artifact = vector_artifact();

        fail([Call::SetDevice(0)]);
        assert_eq!(
            unsafe { launcher.launch(&artifact, &launch(1)) },
            Err(Error::Submission { source: Box::new(Error::Driver { operation: "hipSetDevice", code: 700 }) })
        );
        assert!(take_calls().ends_with(&[vector_launch(1), Call::SetDevice(0)]));

        assert_eq!(
            unsafe { launcher.launch(&artifact, &launch(1)) },
            Err(Error::unavailable("rocm launcher is shut down"))
        );

        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        assert_eq!(take_calls(), [Call::GetDevice, Call::Synchronize(1), Call::Unload(1, 16)]);
    }

    #[test]
    fn test_rocm_kernel_launcher_launch_concurrent() {
        let (_guard, driver) = driver();
        let launcher = Arc::new(RocmKernelLauncher::from_driver(driver, 1, 1024 * 1024).unwrap());
        let first = Arc::clone(&launcher);
        let second = Arc::clone(&launcher);

        let first = std::thread::spawn(move || unsafe { first.launch(&vector_artifact(), &launch(0)) });
        let second = std::thread::spawn(move || unsafe { second.launch(&vector_artifact(), &launch(0)) });
        assert_eq!(first.join().unwrap(), Ok(()));
        assert_eq!(second.join().unwrap(), Ok(()));

        let calls = take_calls();
        assert_eq!(calls.iter().filter(|call| **call == Call::Load(0)).count(), 1);
        assert_eq!(calls.iter().filter(|call| **call == vector_launch(0)).count(), 2);
    }

    #[test]
    fn test_rocm_kernel_launcher_shutdown() {
        let (_guard, driver) = driver();
        let launcher = RocmKernelLauncher::from_driver(driver, 2, 1024 * 1024).unwrap();
        unsafe { launcher.launch(&vector_artifact(), &launch(0)) }.unwrap();
        unsafe { launcher.launch(&dot_artifact(), &launch(0)) }.unwrap();

        // Both modules are idle after one device wait.
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        assert!(take_calls().ends_with(&[Call::Synchronize(0), Call::Unload(0, 16), Call::Unload(0, 32)]));
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        assert!(take_calls().is_empty());
    }

    #[test]
    fn test_rocm_kernel_launcher_shutdown_failure() {
        for (failure, operation) in
            [(Call::Synchronize(0), "hipDeviceSynchronize"), (Call::Unload(0, 16), "hipModuleUnload")]
        {
            let (_guard, driver) = driver();
            let launcher = RocmKernelLauncher::from_driver(driver, 1, 1024 * 1024).unwrap();
            let artifact = vector_artifact();
            unsafe { launcher.launch(&artifact, &launch(0)) }.unwrap();

            fail([failure]);
            assert_eq!(unsafe { launcher.shutdown() }, Err(Error::Driver { operation, code: 700 }));
            assert_eq!(launcher.state.lock().unwrap().kernels.len(), 1);

            assert_eq!(
                unsafe { launcher.launch(&artifact, &launch(0)) },
                Err(Error::unavailable("rocm launcher is shut down"))
            );

            assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
            assert!(launcher.state.lock().unwrap().kernels.is_empty());
        }
    }

    #[test]
    fn test_rocm_kernel_launcher_shutdown_restoration_failure() {
        let (_guard, driver) = driver();
        let launcher = RocmKernelLauncher::from_driver(driver, 1, 1024 * 1024).unwrap();
        unsafe { launcher.launch(&vector_artifact(), &launch(1)) }.unwrap();
        fail([Call::SetDevice(0)]);
        assert_eq!(unsafe { launcher.shutdown() }, Err(Error::Driver { operation: "hipSetDevice", code: 700 }));
        assert!(take_calls().ends_with(&[Call::Unload(1, 16), Call::SetDevice(0)]));

        // The successful unload is final even though restoration failed.
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        assert!(take_calls().is_empty());
    }
}
