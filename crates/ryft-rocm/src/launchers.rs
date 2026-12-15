//! Asynchronous submission and bounded module retention across HIP devices.
//!
//! A [`RocmKernelLauncher`] serializes module lookup, submission and cleanup. A cache hit reuses the loaded function
//! and device limits, but each invocation can supply different dimensions and pointers. At capacity the launcher
//! refuses a miss. Evicting a module could require waiting for work that depends on the new submission.
//!
//! At a point where all queued work can complete, [clear the cache](RocmKernelLauncher::clear_cache) to admit new
//! modules or [shut down](RocmKernelLauncher::shutdown) to release the launcher permanently.

use std::sync::Mutex;

use crate::drivers::{HipDeviceLimits, HipDriver, HipFunction, HipModule};
use crate::{Error, RocmKernelArtifact, RocmKernelLaunch};

/// A HIP launcher with a shared budget for modules in the devices' primary contexts.
///
/// The cache holds at most 128 modules and 256 MiB of source images by default. The latter bounds the sum of the image
/// lengths and does not predict the native memory used by HIP. Modules retain their original image allocations until
/// unloaded. A full cache continues to serve hits. Call [`Self::clear_cache`] between workloads when no outstanding
/// work depends on a future submission.
///
/// Drop attempts shutdown and reports failures through [`Error::take_cleanup_errors`]. Call [`Self::shutdown`]
/// explicitly before tearing down the embedding runtime to allow cleanup to be retried.
pub struct RocmKernelLauncher {
    /// Driver retained through the lifetime of all loaded modules.
    driver: HipDriver,

    /// Modules owned by the launcher, shared by all submitting threads.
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
    /// Returns [`Error::InvalidArgument`] for a wrong argument count or an image larger than the entire byte budget.
    /// If a new module would exceed the remaining capacity, returns [`Error::Unavailable`] without evicting a module
    /// or submitting the kernel. Validation, capture, device selection and module errors can also prevent submission.
    /// A failed device restoration or an ambiguous module load closes the launcher.
    ///
    /// A failure during or after the native launch returns [`Error::Submission`] with the original cause. Work may
    /// already be queued in that case. Keep the stream and buffers alive until completion and avoid blind retries.
    ///
    /// # Safety
    ///
    /// Supply a trusted image with no managed globals or automatic work on load or unload. The caller must supply the
    /// actual pointer ABI, grid, block and dynamic shared memory requirements. Artifact checks cannot establish these
    /// from machine code. All addresses must satisfy the kernel's bounds, alignment, access permissions and aliasing
    /// rules. Ensure input readiness and keep the stream and allocations valid on the same primary context through
    /// asynchronous completion.
    ///
    /// If other code registers static managed globals with HIP, the first kernel launch on a device can initialize them
    /// on the default stream while holding the launcher lock. Arrange that first launch before blocking streams depend
    /// on further submissions through this launcher, even on other devices.
    ///
    /// Use one HIP runtime for the launcher, streams and allocations. Keep it and all devices valid without reset
    /// through shutdown or drop. Exclude HIP graph capture throughout the process during this call and cleanup,
    /// including drop. No graph may reference the modules. All device work must be able to complete independently of
    /// the launcher during cleanup, including rollback of a failed load.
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

        // Keep the latest function last for repeated lookups. On a miss, loading appends it in the same position.
        let limits = if let Some(index) = index {
            // Geometry is independent of the image digest. Check it before changing the cache.
            state.kernels[index].function.as_ref().unwrap().validate(dimensions)?;
            let last = state.kernels.len() - 1;
            if index != last {
                state.kernels.swap(index, last);
            }
            None
        } else {
            // A failed rollback owns a module that never submitted work. Only that module can be unloaded here.
            if state.kernels.first().is_some_and(|kernel| kernel.function.is_none()) {
                state.drain(&self.driver, 1)?;
            }

            // A device-wide wait here could depend on this very launch, for example through a collective.
            if state.kernels.len() >= self.maximum_entries
                || state.kernels.iter().map(|kernel| kernel.module.image_bytes()).sum::<usize>()
                    > self.maximum_artifact_bytes - bytes
            {
                return Err(Error::unavailable("rocm launcher cache is full"));
            }

            Some(self.driver.device_limits(device, artifact)?)
        };

        let RocmKernelLauncherState { kernels, closed } = &mut *state;
        let mut submitted = false;
        let result = self.driver.with_device(device, closed, |closed| {
            if let Some(limits) = limits {
                // SAFETY: The caller supplies a complete, trusted image for the selected device.
                unsafe { self.load(kernels, closed, device, artifact, limits) }?;
            }

            let function = kernels.last().unwrap().function.as_ref().unwrap();

            // From here on even a failed device restoration can leave work in flight.
            submitted = true;

            // SAFETY: The selected function remains loaded and the caller guarantees the launch ABI and lifetimes.
            unsafe { self.driver.launch(function, dimensions, launch) }
        });

        result.map_err(|error| if submitted { Error::Submission { source: Box::new(error) } } else { error })
    }

    /// Waits for outstanding work and releases the cached modules. A successful clear allows an open launcher to load a
    /// new set of kernels. It never reopens a launcher closed by a previous failure or [`Self::shutdown`].
    ///
    /// # Errors
    ///
    /// A device selection, synchronization, unload or restoration failure closes the launcher to new submissions.
    /// Call [`Self::shutdown`] to retry incomplete cleanup.
    ///
    /// # Safety
    ///
    /// All streams on the affected devices must be able to finish without another submission or callback into the
    /// launcher. Keep the runtime and primary contexts valid without reset. Exclude HIP graph capture throughout the
    /// process and ensure no graph references a cached module.
    pub unsafe fn clear_cache(&self) -> Result<(), Error> {
        let mut state = self.state.lock().expect("rocm launcher mutex poisoned");
        let count = state.kernels.len();
        state.drain(&self.driver, count).inspect_err(|_| state.closed = true)
    }

    /// Closes the launcher to new submissions, waits on affected devices and unloads their modules. Subsequent calls
    /// retry incomplete cleanup and do nothing after success.
    ///
    /// HIP can report a device error after unloading a module. Retries then rely on HIP rejecting the released handle
    /// without reusing it. The launcher retains the image indefinitely if HIP never confirms success.
    ///
    /// # Errors
    ///
    /// Returns the HIP error if device selection, synchronization, unloading or restoration fails.
    ///
    /// # Safety
    ///
    /// Follow the same device lifetime, progress and graph capture requirements as [`Self::clear_cache`].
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
        closed: &mut bool,
        device: i32,
        artifact: &RocmKernelArtifact,
        limits: HipDeviceLimits,
    ) -> Result<(), Error> {
        let mut kernel = RocmLoadedKernel {
            device,
            content_hash: artifact.content_hash(),
            // SAFETY: The caller guarantees a trusted image for this device.
            module: unsafe { self.driver.load(artifact, closed) }?,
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

            // A live module may still reference its original image. Preserve both the images and HIP itself.
            let state = self.state.get_mut().unwrap_or_else(|error| error.into_inner());
            if !state.kernels.is_empty() {
                for kernel in state.kernels.drain(..) {
                    std::mem::forget(kernel.module);
                }
                self.driver.keep_library_loaded();
            }
        }
    }
}

/// Cache state protected by the launcher's submission lock.
struct RocmKernelLauncherState {
    /// The last entry is the latest successful lookup. A failed rollback, if any, is always first.
    kernels: Vec<RocmLoadedKernel>,

    /// Whether shutdown has begun or a failure prevents further submissions.
    closed: bool,
}

impl RocmKernelLauncherState {
    /// Unloads the first `count` modules with at most one wait per affected device. Remove each module as soon as
    /// unloading succeeds so that a later error cannot cause a second unload.
    fn drain(&mut self, driver: &HipDriver, mut count: usize) -> Result<(), Error> {
        while count > 0 {
            let device = self.kernels[0].device;
            driver.with_device(device, &mut self.closed, |_| {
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

                    // SAFETY: The lock excludes users and all prior work has finished. We retry in the same primary
                    // context, relying on HIP to reject a released handle after a device error.
                    unsafe { driver.unload(&kernel.module) }?;

                    // The next entry shifts into this slot. Shrink the prefix without advancing the index.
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

    /// Native module owned by the launcher.
    module: HipModule,

    /// Resolved entry, absent only if loading the function and the compensating unload both failed.
    function: Option<HipFunction>,
}

#[cfg(test)]
pub(crate) mod tests {
    use std::ptr;
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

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
        let artifact = vector_artifact();
        let image = Arc::downgrade(&artifact.shared_image());

        unsafe { launcher.launch(&artifact, &launch(0)) }.unwrap();
        drop(artifact);

        fail([Call::Unload(0, 16)]);
        drop(launcher);
        assert_eq!(image.strong_count(), 1);
    }

    /// Supplies opaque stream and allocation addresses that only the injected driver receives.
    fn launch(device: usize) -> RocmKernelLaunch<'static> {
        // SAFETY: No address is passed to HIP or dereferenced by the injected driver.
        unsafe {
            RocmKernelLaunch::new(
                RocmStream::from_c_api(ptr::without_provenance_mut(8 + device)).unwrap(),
                [16, 32, 48]
                    .map(|address| RocmDevicePointer::from_c_api(ptr::without_provenance_mut(address)).unwrap()),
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
            arguments: vec![16, 32, 48],
        }
    }

    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    #[test]
    fn test_rocm_kernel_launcher_new() {
        assert!(matches!(
            RocmKernelLauncher::new(),
            Err(Error::Unavailable { message }) if message == "rocm kernel execution requires 64-bit Linux",
        ));
    }

    #[test]
    fn test_rocm_kernel_launcher_with_cache_limits() {
        for (entries, bytes) in [(0, 1), (1, 0)] {
            assert!(matches!(
                RocmKernelLauncher::with_cache_limits(entries, bytes),
                Err(Error::InvalidArgument { message }) if message == "rocm cache limits must be positive",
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
                Call::StreamDevice,
                Call::Capture,
                Call::Properties(0),
                Call::GetDevice,
                Call::Load(0),
                Call::Function,
                Call::Attribute(0),
                Call::Attribute(1),
                vector_launch(0),
            ],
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
            Err(Error::invalid_argument("rocm launch argument count does not match the artifact")),
        );
        assert_eq!(
            unsafe { launcher.launch(&dot_artifact(), &launch(0)) },
            Err(Error::invalid_argument("rocm artifact exceeds the launcher cache byte budget")),
        );

        // Membership must be checked before querying capture on a stream from another runtime.
        fail([Call::StreamDevice]);
        assert_eq!(
            unsafe { launcher.launch(&artifact, &launch(0)) },
            Err(Error::internal("hip returned an invalid stream device")),
        );
        assert_eq!(take_calls(), [Call::Version, Call::Initialize, Call::StreamDevice]);

        // Both active and invalidated captures must end before the stream is usable.
        for capture in [1, 2] {
            set_capture(capture);
            assert_eq!(
                unsafe { launcher.launch(&artifact, &launch(0)) },
                Err(Error::unavailable("rocm graph capture is unsupported")),
            );
            assert_eq!(take_calls(), [Call::StreamDevice, Call::Capture]);
        }
    }

    #[test]
    fn test_rocm_kernel_launcher_launch_cached_limits() {
        let (_guard, driver) = driver();
        let launcher = RocmKernelLauncher::from_driver(driver, 2, 1024 * 1024).unwrap();
        let artifact = vector_artifact();

        unsafe { launcher.launch(&artifact, &launch(0)) }.unwrap();
        unsafe { launcher.launch(&dot_artifact(), &launch(0)) }.unwrap();

        take_calls();
        DEVICE.set(1);
        for (grid, block, bytes, message) in [
            ([1, 65536, 1], [256, 1, 1], 0, "rocm launch dimensions exceed device limits"),
            ([1; 3], [1, 1, 128], 0, "rocm launch dimensions exceed device limits"),
            ([1; 3], [256, 1, 1], 65537, "rocm shared memory exceeds device limits"),
            ([1; 3], [256, 1, 1], 64513, "rocm static and dynamic shared memory exceed device limits"),
        ] {
            let dimensions = RocmKernelLaunchDimensions::new(grid, block, bytes).unwrap();
            let changed = artifact.with_launch_dimensions(dimensions).unwrap();
            assert_eq!(unsafe { launcher.launch(&changed, &launch(0)) }, Err(Error::invalid_argument(message)));
            assert_eq!(take_calls(), [Call::StreamDevice, Call::Capture]);
            assert_eq!(DEVICE.get(), 1);
        }

        // A rejected launch must leave the original entry in place.
        assert_eq!(launcher.state.lock().unwrap().kernels[0].content_hash, artifact.content_hash());

        // Reuse the older function with new pointers and dimensions at the exact combined shared memory limit.
        let dimensions = RocmKernelLaunchDimensions::new([2, 3, 4], [64, 2, 2], 64512).unwrap();
        let changed = artifact.with_launch_dimensions(dimensions).unwrap();
        let arguments = [101, 102, 103].map(|address| {
            // SAFETY: The injected driver records the opaque addresses without dereferencing them.
            unsafe { RocmDevicePointer::from_c_api(ptr::without_provenance_mut(address)) }.unwrap()
        });
        let invocation = RocmKernelLaunch::new(launch(0).stream(), arguments);

        assert_eq!(unsafe { launcher.launch(&changed, &invocation) }, Ok(()));
        assert_eq!(
            take_calls(),
            [
                Call::StreamDevice,
                Call::Capture,
                Call::GetDevice,
                Call::SetDevice(0),
                Call::Launch {
                    device: 0,
                    function: 16,
                    grid: [2, 3, 4],
                    block: [64, 2, 2],
                    shared_memory_bytes: 64512,
                    stream: 8,
                    arguments: vec![101, 102, 103],
                },
                Call::SetDevice(1),
            ],
        );
    }

    #[test]
    fn test_rocm_kernel_launcher_launch_invalid_initial_limits() {
        let (_guard, driver) = driver();
        let launcher = RocmKernelLauncher::from_driver(driver, 1, 1024 * 1024).unwrap();
        let artifact = vector_artifact();

        // Device limits are available before loading the module.
        let dimensions = RocmKernelLaunchDimensions::new([1, 65536, 1], [256, 1, 1], 0).unwrap();
        let changed = artifact.with_launch_dimensions(dimensions).unwrap();
        assert_eq!(
            unsafe { launcher.launch(&changed, &launch(0)) },
            Err(Error::invalid_argument("rocm launch dimensions exceed device limits")),
        );
        assert_eq!(
            take_calls(),
            [Call::Version, Call::Initialize, Call::StreamDevice, Call::Capture, Call::Properties(0)],
        );

        // Static LDS is known only after resolving the function. Roll back without a device wait.
        let dimensions = RocmKernelLaunchDimensions::new([1; 3], [256, 1, 1], 65536).unwrap();
        let changed = artifact.with_launch_dimensions(dimensions).unwrap();
        assert_eq!(
            unsafe { launcher.launch(&changed, &launch(0)) },
            Err(Error::invalid_argument("rocm static and dynamic shared memory exceed device limits")),
        );
        assert!(launcher.state.lock().unwrap().kernels.is_empty());
        assert_eq!(module_calls(), [Call::Load(0), Call::Unload(0, 16)]);
    }

    #[test]
    fn test_rocm_kernel_launcher_launch_cache_limits() {
        let artifact = vector_artifact();
        let bytes = artifact.image().len();

        // Exhaust each budget independently. Device 0 could be waiting on work that needs device 1.
        for (entries, budget) in [(1, 2 * bytes), (2, bytes)] {
            let (_guard, driver) = driver();
            let launcher = RocmKernelLauncher::from_driver(driver, entries, budget).unwrap();
            unsafe { launcher.launch(&artifact, &launch(0)) }.unwrap();
            take_calls();

            assert_eq!(
                unsafe { launcher.launch(&artifact, &launch(1)) },
                Err(Error::unavailable("rocm launcher cache is full")),
            );
            assert_eq!(take_calls(), [Call::StreamDevice, Call::Capture]);

            // Capacity failures leave existing modules available.
            assert_eq!(unsafe { launcher.launch(&artifact, &launch(0)) }, Ok(()));
            assert!(module_calls().is_empty());
        }
    }

    #[test]
    fn test_rocm_kernel_launcher_launch_incomplete_module() {
        let (_guard, driver) = driver();
        let launcher = RocmKernelLauncher::from_driver(driver, 2, 1024 * 1024).unwrap();
        let artifact = vector_artifact();
        let image = Arc::downgrade(&artifact.shared_image());
        let cached = dot_artifact();

        unsafe { launcher.launch(&cached, &launch(0)) }.unwrap();
        take_calls();

        // A failed lookup needs no device wait. If its unload fails too, retain ownership until the next miss.
        fail([Call::Function, Call::Unload(0, 32), Call::Unload(0, 32)]);
        assert_eq!(
            unsafe { launcher.launch(&artifact, &launch(0)) },
            Err(Error::Driver { operation: "hipModuleGetFunction", code: 700 }),
        );
        assert_eq!(Error::take_cleanup_errors(), [Error::Driver { operation: "hipModuleUnload", code: 700 }]);
        drop(artifact);
        assert_eq!(module_calls(), [Call::Load(0), Call::Unload(0, 32)]);

        // Another failed unload blocks a miss but leaves the other function available.
        assert_eq!(
            unsafe { launcher.launch(&vector_artifact(), &launch(0)) },
            Err(Error::Driver { operation: "hipModuleUnload", code: 700 }),
        );
        assert_eq!(image.strong_count(), 1);
        assert_eq!(unsafe { launcher.launch(&cached, &launch(0)) }, Ok(()));
        assert_eq!(module_calls(), [Call::Unload(0, 32)]);

        assert_eq!(unsafe { launcher.launch(&vector_artifact(), &launch(0)) }, Ok(()));
        assert_eq!(image.strong_count(), 0);
        assert_eq!(module_calls(), [Call::Unload(0, 32), Call::Load(0)]);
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
                source: Box::new(Error::Driver { operation: "hipModuleLaunchKernel", code: 700 }),
            }),
        );
        assert_eq!(Error::take_cleanup_errors(), [Error::Driver { operation: "hipSetDevice", code: 700 }]);

        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        assert_eq!(module_calls(), [Call::Load(1), Call::Synchronize(1), Call::Unload(1, 16)]);
    }

    #[test]
    fn test_rocm_kernel_launcher_launch_restoration_failure() {
        let (_guard, driver) = driver();
        let launcher = RocmKernelLauncher::from_driver(driver, 1, 1024 * 1024).unwrap();
        let artifact = vector_artifact();

        unsafe { launcher.launch(&artifact, &launch(1)) }.unwrap();
        take_calls();

        fail([Call::SetDevice(0)]);
        assert_eq!(
            unsafe { launcher.launch(&artifact, &launch(1)) },
            Err(Error::Submission { source: Box::new(Error::Driver { operation: "hipSetDevice", code: 700 }) }),
        );
        assert_eq!(
            take_calls(),
            [
                Call::StreamDevice,
                Call::Capture,
                Call::GetDevice,
                Call::SetDevice(1),
                vector_launch(1),
                Call::SetDevice(0),
            ],
        );

        assert_eq!(
            unsafe { launcher.launch(&artifact, &launch(1)) },
            Err(Error::unavailable("rocm launcher is shut down")),
        );

        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        assert_eq!(take_calls(), [Call::GetDevice, Call::Synchronize(1), Call::Unload(1, 16)]);
    }

    #[test]
    fn test_rocm_kernel_launcher_launch_concurrent() {
        let (_guard, driver) = driver();
        let launcher = Arc::new(RocmKernelLauncher::from_driver(driver, 1, 1024 * 1024).unwrap());

        // Both callers must be ready to submit before either can populate the cache.
        let (ready, started) = mpsc::channel();
        let state = launcher.state.lock().unwrap();
        let threads = [0, 1].map(|_| {
            let launcher = Arc::clone(&launcher);
            let ready = ready.clone();
            std::thread::spawn(move || {
                let artifact = vector_artifact();
                ready.send(()).unwrap();
                unsafe { launcher.launch(&artifact, &launch(0)) }
            })
        });
        for _ in &threads {
            started.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        drop(state);

        for thread in threads {
            assert_eq!(thread.join().unwrap(), Ok(()));
        }

        let calls = take_calls();
        assert_eq!(calls.iter().filter(|call| **call == Call::Load(0)).count(), 1);
        assert_eq!(calls.iter().filter(|call| **call == vector_launch(0)).count(), 2);
    }

    #[test]
    fn test_rocm_kernel_launcher_clear_cache() {
        let (_guard, driver) = driver();
        let launcher = RocmKernelLauncher::from_driver(driver, 1, 1024 * 1024).unwrap();
        let artifact = vector_artifact();
        let image = Arc::downgrade(&artifact.shared_image());
        DEVICE.set(2);

        unsafe { launcher.launch(&artifact, &launch(0)) }.unwrap();
        drop(artifact);
        assert_eq!(DEVICE.get(), 2);

        // An equal image at another address must not replace the allocation borrowed by HIP.
        unsafe { launcher.launch(&vector_artifact(), &launch(0)) }.unwrap();
        assert_eq!(image.strong_count(), 1);
        assert_eq!(unsafe { launcher.clear_cache() }, Ok(()));
        assert_eq!(image.strong_count(), 0);
        assert_eq!(DEVICE.get(), 2);

        assert_eq!(unsafe { launcher.launch(&vector_artifact(), &launch(1)) }, Ok(()));
        assert_eq!(DEVICE.get(), 2);
        assert_eq!(module_calls(), [Call::Load(0), Call::Synchronize(0), Call::Unload(0, 16), Call::Load(1)]);
    }

    #[test]
    fn test_rocm_kernel_launcher_shutdown() {
        let (_guard, driver) = driver();
        let launcher = RocmKernelLauncher::from_driver(driver, 2, 1024 * 1024).unwrap();

        unsafe { launcher.launch(&vector_artifact(), &launch(0)) }.unwrap();
        take_calls();

        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        assert_eq!(module_calls(), [Call::Synchronize(0), Call::Unload(0, 16)]);

        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        assert_eq!(
            unsafe { launcher.launch(&vector_artifact(), &launch(0)) },
            Err(Error::unavailable("rocm launcher is shut down")),
        );
        assert!(take_calls().is_empty());
    }

    #[test]
    fn test_rocm_kernel_launcher_shutdown_after_failed_clear() {
        let (_guard, driver) = driver();
        let launcher = RocmKernelLauncher::from_driver(driver, 3, 1024 * 1024).unwrap();
        let first = vector_artifact();
        let second = vector_artifact();
        let third = dot_artifact();
        let images = [&first, &second, &third].map(|artifact| Arc::downgrade(&artifact.shared_image()));
        DEVICE.set(2);

        // The two modules on device 0 must share one wait even though their cache entries are separated.
        unsafe { launcher.launch(&first, &launch(0)) }.unwrap();
        unsafe { launcher.launch(&second, &launch(1)) }.unwrap();
        unsafe { launcher.launch(&third, &launch(0)) }.unwrap();

        drop((first, second, third));
        take_calls();

        // A failed wait preserves every entry and closes the launcher to further submissions.
        fail([Call::Synchronize(0), Call::Unload(1, 32)]);
        assert_eq!(
            unsafe { launcher.clear_cache() },
            Err(Error::Driver { operation: "hipDeviceSynchronize", code: 700 }),
        );
        assert_eq!(module_calls(), [Call::Synchronize(0)]);
        assert_eq!(DEVICE.get(), 2);
        assert_eq!(images.each_ref().map(|image| image.strong_count()), [1, 1, 1]);
        assert_eq!(
            unsafe { launcher.launch(&vector_artifact(), &launch(0)) },
            Err(Error::unavailable("rocm launcher is shut down")),
        );

        // Only the module that failed to unload on device 1 should survive for the next retry.
        assert_eq!(unsafe { launcher.shutdown() }, Err(Error::Driver { operation: "hipModuleUnload", code: 700 }));
        assert_eq!(DEVICE.get(), 2);
        assert_eq!(images.each_ref().map(|image| image.strong_count()), [0, 1, 0]);
        assert_eq!(
            module_calls(),
            [Call::Synchronize(0), Call::Unload(0, 16), Call::Unload(0, 48), Call::Synchronize(1), Call::Unload(1, 32)],
        );

        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        assert_eq!(DEVICE.get(), 2);
        assert_eq!(images[1].strong_count(), 0);
        assert_eq!(module_calls(), [Call::Synchronize(1), Call::Unload(1, 32)]);
    }

    #[test]
    fn test_rocm_kernel_launcher_shutdown_restoration_failure() {
        let (_guard, driver) = driver();
        let launcher = RocmKernelLauncher::from_driver(driver, 1, 1024 * 1024).unwrap();

        unsafe { launcher.launch(&vector_artifact(), &launch(1)) }.unwrap();
        take_calls();

        fail([Call::SetDevice(0)]);
        assert_eq!(unsafe { launcher.shutdown() }, Err(Error::Driver { operation: "hipSetDevice", code: 700 }));
        assert_eq!(
            take_calls(),
            [Call::GetDevice, Call::SetDevice(1), Call::Synchronize(1), Call::Unload(1, 16), Call::SetDevice(0)],
        );

        // The successful unload is final even though restoration failed.
        assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        assert!(take_calls().is_empty());
    }
}
