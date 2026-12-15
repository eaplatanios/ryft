//! HIP entry points and the lifetime of native modules on each device.
//!
//! The driver resolves a single HIP runtime and validates its version before using the properties ABI. The launcher
//! selects the stream's device for loading and submission, then selects each module's owning device again to wait for
//! outstanding work and unload it.

use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;
use std::sync::Arc;

use libloading::Library;

use crate::artifacts::MAXIMUM_PARAMETER_COUNT;
use crate::ffi::{HipDeviceProperties, HipModuleLaunchKernel};
use crate::{Error, RocmKernelArtifact, RocmKernelLaunch, RocmKernelLaunchDimensions, RocmStream};

/// Resolved entry points whose library remains alive until all modules are released.
pub(super) struct HipDriver {
    /// Native library, absent only for deterministic injected-driver tests.
    library: Option<Arc<Library>>,

    /// Queries runtime version before any versioned structure crosses the boundary.
    runtime_version: unsafe extern "C" fn(*mut i32) -> i32,

    /// Initializes HIP without creating a stream or allocation.
    initialize: unsafe extern "C" fn(u32) -> i32,

    /// Returns the physical device ordinal associated with a stream.
    stream_device: unsafe extern "C" fn(*mut c_void) -> i32,

    /// Queries stream graph-capture state.
    stream_capture: unsafe extern "C" fn(*mut c_void, *mut i32) -> i32,

    /// Reads the device selected by the calling thread.
    get_device: unsafe extern "C" fn(*mut i32) -> i32,

    /// Selects a device for subsequent HIP calls on this thread.
    set_device: unsafe extern "C" fn(i32) -> i32,

    /// Waits for all streams on the selected device before module destruction.
    synchronize: unsafe extern "C" fn() -> i32,

    /// Fills the exact `hipDeviceProp_tR0600` layout.
    properties: unsafe extern "C" fn(*mut HipDeviceProperties, i32) -> i32,

    /// Loads a complete HSACO image into the current context.
    module_load: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32,

    /// Resolves a kernel symbol in a loaded module.
    module_function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32,

    /// Releases a module after its context has finished using it.
    module_unload: unsafe extern "C" fn(*mut c_void) -> i32,

    /// Queries the native kernel's static resource requirements.
    function_attribute: unsafe extern "C" fn(*mut i32, i32, *mut c_void) -> i32,

    /// Submits one explicit pointer-array launch.
    launch: HipModuleLaunchKernel,
}

impl HipDriver {
    /// Loads the selected HIP major/minor ABI and all required entry points.
    pub(super) fn new() -> Result<Self, Error> {
        if !cfg!(all(target_os = "linux", target_pointer_width = "64")) {
            return Err(Error::unavailable("rocm kernel execution requires 64-bit Linux"));
        }

        // SAFETY: The embedding runtime supplies the trusted system HIP library and its dependencies.
        let library = unsafe { Library::new("libamdhip64.so") }
            .map_err(|error| Error::unavailable(format!("failed to load `libamdhip64.so`: {error}")))?;

        // SAFETY: Every signature comes from the pinned HIP headers. The library outlives all copied function pointers.
        unsafe {
            Ok(Self {
                runtime_version: Self::symbol(&library, c"hipRuntimeGetVersion")?,
                initialize: Self::symbol(&library, c"hipInit")?,
                stream_device: Self::symbol(&library, c"hipGetStreamDeviceId")?,
                stream_capture: Self::symbol(&library, c"hipStreamIsCapturing")?,
                get_device: Self::symbol(&library, c"hipGetDevice")?,
                set_device: Self::symbol(&library, c"hipSetDevice")?,
                synchronize: Self::symbol(&library, c"hipDeviceSynchronize")?,
                properties: Self::symbol(&library, c"hipGetDevicePropertiesR0600")?,
                module_load: Self::symbol(&library, c"hipModuleLoadData")?,
                module_function: Self::symbol(&library, c"hipModuleGetFunction")?,
                module_unload: Self::symbol(&library, c"hipModuleUnload")?,
                function_attribute: Self::symbol(&library, c"hipFuncGetAttribute")?,
                launch: Self::symbol(&library, c"hipModuleLaunchKernel")?,
                library: Some(Arc::new(library)),
            })
        }
    }

    /// Checks the runtime encoding before any device properties or module operations are used.
    pub(super) fn initialize(&self) -> Result<(), Error> {
        let mut version = 0;

        // SAFETY: The version query writes a single integer using the unversioned HIP ABI.
        Self::validate_status(unsafe { (self.runtime_version)(&mut version) }, "hipRuntimeGetVersion")?;
        if !matches!(version / 100_000, 713 | 717) {
            return Err(Error::unavailable(format!(
                "hip runtime version `{version}` is outside the supported HIP 7.13 and 7.17 releases",
            )));
        }

        // SAFETY: HIP requires zero initialization flags.
        Self::validate_status(unsafe { (self.initialize)(0) }, "hipInit")
    }

    /// Validates the explicit stream's device before HIP inspects the stream for graph capture.
    pub(super) fn stream_device(&self, stream: RocmStream<'_>) -> Result<i32, Error> {
        // The device query checks membership in this runtime. The capture query assumes membership.

        // SAFETY: The caller borrows an explicit stream from this HIP runtime throughout both queries.
        let device = unsafe { (self.stream_device)(stream.to_c_api()) };
        if device < 0 {
            return Err(Error::internal("hip returned an invalid stream device"));
        }

        let mut capture = -1;

        // SAFETY: The stream remains live and HIP writes one capture status.
        Self::validate_status(
            unsafe { (self.stream_capture)(stream.to_c_api(), &mut capture) },
            "hipStreamIsCapturing",
        )?;
        if capture != 0 {
            return Err(Error::unavailable("rocm graph capture is unsupported"));
        }

        Ok(device)
    }

    /// Runs an operation on the requested device, restoring the thread's original selection even during unwinding. A
    /// failed restoration closes the launcher to further submissions.
    pub(super) fn with_device(
        &self,
        device: i32,
        closed: &mut bool,
        operation: impl FnOnce(&mut bool) -> Result<(), Error>,
    ) -> Result<(), Error> {
        // Popping a HIP context does not restore the thread's selected device on the supported runtimes.
        let mut previous = -1;

        // SAFETY: The initialized runtime writes one ordinal to the provided integer.
        Self::validate_status(unsafe { (self.get_device)(&mut previous) }, "hipGetDevice")?;
        if previous < 0 {
            return Err(Error::internal("hip returned an invalid current device"));
        }
        if previous == device {
            return operation(closed);
        }

        // HIP can report an asynchronous error after changing the device. Restore the caller's selection even when the
        // initial switch fails, and never run the operation after a failed switch.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: Both ordinals come from HIP. The caller excludes device reset while we hold modules.
            Self::validate_status(unsafe { (self.set_device)(device) }, "hipSetDevice")?;
            operation(closed)
        }));

        // SAFETY: Restoration runs on the same thread with the previously selected device.
        if let Err(error) = Self::validate_status(unsafe { (self.set_device)(previous) }, "hipSetDevice") {
            *closed = true;
            if matches!(result, Ok(Ok(()))) {
                return Err(error);
            }
            error.record_cleanup();
        }

        match result {
            Ok(result) => result,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    /// Checks the architecture and retains only the device properties used to validate subsequent launches.
    pub(super) fn device_limits(&self, device: i32, artifact: &RocmKernelArtifact) -> Result<HipDeviceLimits, Error> {
        // SAFETY: All fields of the pinned C layout admit zero, including the reserved fields HIP may leave alone.
        let mut properties: HipDeviceProperties = unsafe { std::mem::zeroed() };

        // SAFETY: Initialization verified the versioned ABI. The output has the full native size and alignment.
        Self::validate_status(unsafe { (self.properties)(&mut properties, device) }, "hipGetDevicePropertiesR0600")?;

        let bytes = properties.gcnArchName.map(|byte| byte as u8);
        let architecture = CStr::from_bytes_until_nul(&bytes)
            .map_err(|_| Error::internal("hip architecture name is not terminated"))?
            .to_str()
            .map_err(|_| Error::internal("hip architecture name is not UTF-8"))?;
        artifact.validate_device(architecture)?;

        if properties.warpSize != 64 {
            return Err(Error::invalid_argument("rocm kernels require 64-thread wavefronts"));
        }

        let limits = HipDeviceLimits {
            maximum_threads: properties.maxThreadsPerBlock,
            maximum_block: properties.maxThreadsDim,
            maximum_grid: properties.maxGridSize,
            shared_memory_bytes: properties.sharedMemPerBlock,
        };

        limits.validate(artifact.launch_dimensions())?;
        Ok(limits)
    }

    /// Loads the HSACO image on the selected device and retains its backing allocation for the HSA reader.
    ///
    /// # Safety
    ///
    /// HIP reads an image without a length parameter. Supply a complete, trusted code object that requires no automatic
    /// work on load or unload. Keep the returned module alive until a successful unload.
    pub(super) unsafe fn load(&self, artifact: &RocmKernelArtifact, closed: &mut bool) -> Result<HipModule, Error> {
        let image = artifact.shared_image();
        let mut module = ptr::null_mut();

        // SAFETY: The image is complete and remains at this address until HIP releases its reader.
        let status = unsafe { (self.module_load)(&mut module, image.as_ptr().cast()) };
        if let Err(error) = Self::validate_status(status, "hipModuleLoadData") {
            // HIP can publish a module before reporting a GPU error. We cannot safely unload an unconfirmed handle or
            // release storage it may reference. Stop admitting launches so this loss is bounded.
            if !module.is_null() {
                *closed = true;
                std::mem::forget((image, self.library.clone()));
            }
            return Err(error);
        }

        if module.is_null() {
            return Err(Error::internal("hip returned a null module"));
        }

        Ok(HipModule { handle: module as usize, image })
    }

    /// Resolves the kernel and its fixed resource requirements while its owning module is live.
    pub(super) fn function(
        &self,
        module: &HipModule,
        artifact: &RocmKernelArtifact,
        limits: HipDeviceLimits,
    ) -> Result<HipFunction, Error> {
        const HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: i32 = 0;
        const HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: i32 = 1;

        let entry = CString::new(artifact.entry_name()).unwrap();
        let mut function = ptr::null_mut();

        // SAFETY: The launcher owns the module on this device and the terminated entry name spans the query.
        Self::validate_status(
            unsafe { (self.module_function)(&mut function, module.handle as *mut c_void, entry.as_ptr()) },
            "hipModuleGetFunction",
        )?;

        if function.is_null() {
            return Err(Error::internal("hip returned a null function"));
        }

        let maximum_threads = self.attribute(function, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?;

        // HIP reports static LDS separately from the dynamic bytes requested by each launch.
        let static_shared_memory_bytes = self.attribute(function, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?;
        let function = HipFunction { handle: function as usize, limits, maximum_threads, static_shared_memory_bytes };
        function.validate_kernel_limits(artifact.launch_dimensions())?;
        Ok(function)
    }

    /// Submits a kernel on its owning device. HIP copies the argument values during the call.
    ///
    /// # Safety
    ///
    /// The function must belong to a live module and match the argument ABI, stream and launch dimensions. The
    /// embedding runtime must meet the requirements of [`launch`](crate::RocmKernelLauncher::launch).
    pub(super) unsafe fn launch(
        &self,
        function: &HipFunction,
        dimensions: RocmKernelLaunchDimensions,
        launch: &RocmKernelLaunch<'_>,
    ) -> Result<(), Error> {
        let grid = dimensions.grid();
        let block = dimensions.block();

        // HIP takes an array of pointers to argument values. Artifact admission bounds the pointer count.
        let mut values = [ptr::null_mut(); MAXIMUM_PARAMETER_COUNT];
        let mut arguments = [ptr::null_mut(); MAXIMUM_PARAMETER_COUNT];
        for (index, pointer) in launch.arguments().iter().enumerate() {
            // SAFETY: The caller keeps every allocation live through completion on the stream's device.
            values[index] = unsafe { pointer.to_c_api() };
            arguments[index] = ptr::from_mut(&mut values[index]).cast();
        }

        // SAFETY: The two arrays live through the synchronous parameter copy. The caller owns all device lifetimes.
        Self::validate_status(
            unsafe {
                (self.launch)(
                    function.handle as *mut c_void,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    dimensions.dynamic_shared_memory_bytes(),
                    launch.stream().to_c_api(),
                    arguments.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "hipModuleLaunchKernel",
        )
    }

    /// Waits for outstanding work on all streams of the selected device.
    pub(super) fn synchronize(&self) -> Result<(), Error> {
        // SAFETY: The launcher has selected the owning device and the caller excludes capture during cleanup.
        Self::validate_status(unsafe { (self.synchronize)() }, "hipDeviceSynchronize")
    }

    /// Unloads an idle module. The launcher retains the image on error because HIP may still reference it.
    ///
    /// # Safety
    ///
    /// Select the module's original device and exclude all users of the module and its functions. Retry a failed unload
    /// only in the original context. If HIP reports an error after releasing the handle, retries rely on the runtime
    /// rejecting that handle without first reassigning it to another module.
    pub(super) unsafe fn unload(&self, module: &HipModule) -> Result<(), Error> {
        // SAFETY: The caller has excluded all users of the module.
        Self::validate_status(unsafe { (self.module_unload)(module.handle as *mut c_void) }, "hipModuleUnload")
    }

    /// Prevents unloading HIP if final cleanup left modules that could still be in use.
    pub(super) fn keep_library_loaded(&mut self) {
        std::mem::forget(self.library.take());
    }

    /// Resolves one entry point with the exact function pointer ABI from the pinned headers.
    ///
    /// # Safety
    ///
    /// `T` must match the signature of `name`. The library must outlive every copy of the returned pointer.
    unsafe fn symbol<T: Copy>(library: &Library, name: &CStr) -> Result<T, Error> {
        // SAFETY: The caller supplies the symbol's ABI and retains the library.
        unsafe { library.get::<T>(name.to_bytes_with_nul()) }.map(|symbol| *symbol).map_err(|error| {
            Error::unavailable(format!("missing HIP entry point `{}`: {error}", name.to_string_lossy()))
        })
    }

    /// Reads one integer attribute of a function resolved on the selected device.
    fn attribute(&self, function: *mut c_void, attribute: i32) -> Result<i32, Error> {
        let mut value = 0;

        // SAFETY: The function was just resolved and the module remains loaded throughout the query.
        Self::validate_status(
            unsafe { (self.function_attribute)(&mut value, attribute, function) },
            "hipFuncGetAttribute",
        )?;
        Ok(value)
    }

    /// Converts a native status without discarding its owning operation.
    fn validate_status(code: i32, operation: &'static str) -> Result<(), Error> {
        if code == 0 { Ok(()) } else { Err(Error::Driver { operation, code }) }
    }
}

/// The launcher owns each module until a successful unload on the same device.
pub(super) struct HipModule {
    /// Opaque module handle on its owning device.
    handle: usize,

    /// Original allocation passed to `hipModuleLoadData`, borrowed by the native code object reader.
    image: Arc<[u8]>,
}

impl HipModule {
    /// Returns the size charged to the launcher's image budget.
    pub(super) fn image_bytes(&self) -> usize {
        self.image.len()
    }
}

/// Immutable resource limits for a device with 64 threads per wavefront.
pub(super) struct HipDeviceLimits {
    /// Maximum threads across all axes of a block.
    maximum_threads: i32,

    /// Per-axis block limits.
    maximum_block: [i32; 3],

    /// Per-axis grid limits.
    maximum_grid: [i32; 3],

    /// Maximum combined static and dynamic LDS per block.
    shared_memory_bytes: usize,
}

impl HipDeviceLimits {
    /// Checks the mutable launch parameters against the device limits.
    fn validate(&self, dimensions: RocmKernelLaunchDimensions) -> Result<(), Error> {
        let block = dimensions.block();
        if i64::from(block.iter().product::<u32>()) > i64::from(self.maximum_threads)
            || block.into_iter().zip(self.maximum_block).any(|(size, limit)| i64::from(size) > i64::from(limit))
            || dimensions
                .grid()
                .into_iter()
                .zip(self.maximum_grid)
                .any(|(size, limit)| i64::from(size) > i64::from(limit))
        {
            return Err(Error::invalid_argument("rocm launch dimensions exceed device limits"));
        }

        if dimensions.dynamic_shared_memory_bytes() as usize > self.shared_memory_bytes {
            return Err(Error::invalid_argument("rocm shared memory exceeds device limits"));
        }

        Ok(())
    }
}

/// A resolved function and the fixed limits that apply to each launch from its parent module.
pub(super) struct HipFunction {
    /// Opaque native entry point.
    handle: usize,

    /// Limits of the device on which the module was loaded.
    limits: HipDeviceLimits,

    /// Kernel specific upper bound on threads per block.
    maximum_threads: i32,

    /// Static LDS reported by the loaded kernel.
    static_shared_memory_bytes: i32,
}

impl HipFunction {
    /// Rechecks the current geometry and dynamic LDS even when the module was already cached.
    pub(super) fn validate(&self, dimensions: RocmKernelLaunchDimensions) -> Result<(), Error> {
        self.limits.validate(dimensions)?;
        self.validate_kernel_limits(dimensions)
    }

    /// Checks the additional limits available only after HIP resolves the function.
    fn validate_kernel_limits(&self, dimensions: RocmKernelLaunchDimensions) -> Result<(), Error> {
        if i64::from(dimensions.block().iter().product::<u32>()) > i64::from(self.maximum_threads) {
            return Err(Error::invalid_argument("rocm thread block exceeds kernel limits"));
        }

        if self.static_shared_memory_bytes < 0
            || self.static_shared_memory_bytes as u64 + u64::from(dimensions.dynamic_shared_memory_bytes())
                > self.limits.shared_memory_bytes as u64
        {
            return Err(Error::invalid_argument("rocm static and dynamic shared memory exceed device limits"));
        }

        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::cell::Cell;
    use std::collections::VecDeque;
    use std::sync::{Mutex, MutexGuard};

    use pretty_assertions::assert_eq;

    use crate::RocmDevicePointer;
    use crate::tests::vector_artifact;

    use super::*;

    /// Observations at the injected HIP boundary. Loads, waits and unloads record the selected device.
    #[derive(Debug, PartialEq, Eq)]
    pub(crate) enum Call {
        Version,
        Initialize,
        StreamDevice,
        Capture,
        GetDevice,
        SetDevice(i32),
        Properties(i32),
        Load(i32),
        Function,
        Attribute(i32),
        Launch {
            device: i32,
            function: usize,
            grid: [u32; 3],
            block: [u32; 3],
            shared_memory_bytes: u32,
            stream: usize,
            arguments: Vec<usize>,
        },
        Synchronize(i32),
        Unload(i32, usize),
    }

    /// Serializes tests using the injected functions, including the test that submits from two threads.
    static TEST_LOCK: Mutex<()> = Mutex::new(());
    static STATE: Mutex<DriverState> = Mutex::new(DriverState::new());

    thread_local! {
        // HIP selects a device per host thread independently of the device that owns an explicit stream.
        pub(crate) static DEVICE: Cell<i32> = const { Cell::new(0) };
    }

    /// Shared HIP observations and outcomes for one test.
    struct DriverState {
        /// All calls since the previous observation.
        calls: Vec<Call>,

        /// Matching calls fail once in the supplied order.
        failures: VecDeque<Call>,

        /// Next module identity, also used as its function handle.
        next_module: usize,

        /// Encoded HIP runtime version.
        version: i32,

        /// Capture status returned for the next stream queries.
        capture: i32,
    }

    impl DriverState {
        /// Starts with HIP 7.17 and an idle stream.
        const fn new() -> Self {
            Self { calls: Vec::new(), failures: VecDeque::new(), next_module: 16, version: 71_726_434, capture: 0 }
        }
    }

    /// Supplies a driver whose functions never dereference device addresses.
    pub(crate) fn driver() -> (MutexGuard<'static, ()>, HipDriver) {
        let guard = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        *STATE.lock().unwrap() = DriverState::new();
        DEVICE.set(0);

        let driver = HipDriver {
            library: None,
            runtime_version,
            initialize,
            stream_device,
            stream_capture,
            get_device,
            set_device,
            synchronize,
            properties,
            module_load,
            module_function,
            module_unload,
            function_attribute,
            launch: launch::<3>,
        };
        (guard, driver)
    }

    /// Takes all calls since the last observation in submission order.
    pub(crate) fn take_calls() -> Vec<Call> {
        std::mem::take(&mut STATE.lock().unwrap().calls)
    }

    /// Fails the next occurrence of each supplied call.
    pub(crate) fn fail(calls: impl IntoIterator<Item = Call>) {
        STATE.lock().unwrap().failures.extend(calls);
    }

    /// Sets the capture state returned by the injected stream query.
    pub(crate) fn set_capture(capture: i32) {
        STATE.lock().unwrap().capture = capture;
    }

    /// Records the call and returns an error if it matches the next scheduled failure.
    fn call(call: Call) -> i32 {
        let mut state = STATE.lock().unwrap();
        let fail = state.failures.front() == Some(&call);
        state.calls.push(call);
        if fail {
            state.failures.pop_front();
            700
        } else {
            0
        }
    }

    /// Returns the configured runtime version.
    unsafe extern "C" fn runtime_version(output: *mut i32) -> i32 {
        // SAFETY: The driver supplies a writable integer for the runtime version.
        unsafe { output.write(STATE.lock().unwrap().version) };
        call(Call::Version)
    }

    /// Records initialization.
    unsafe extern "C" fn initialize(_: u32) -> i32 {
        call(Call::Initialize)
    }

    /// Each device has one stream at address `8 + device`.
    unsafe extern "C" fn stream_device(stream: *mut c_void) -> i32 {
        if call(Call::StreamDevice) != 0 {
            return -1;
        }
        stream as i32 - 8
    }

    /// Reports the requested capture status.
    unsafe extern "C" fn stream_capture(_: *mut c_void, output: *mut i32) -> i32 {
        // SAFETY: The driver supplies a writable integer for the capture status.
        unsafe { output.write(STATE.lock().unwrap().capture) };
        call(Call::Capture)
    }

    /// Reports the device selected by this thread.
    unsafe extern "C" fn get_device(output: *mut i32) -> i32 {
        // SAFETY: The driver supplies a writable integer for the device ordinal.
        unsafe { output.write(DEVICE.get()) };
        call(Call::GetDevice)
    }

    /// Changes the thread's selection only when the call succeeds.
    unsafe extern "C" fn set_device(device: i32) -> i32 {
        let status = call(Call::SetDevice(device));
        if status == 0 {
            DEVICE.set(device);
        }
        status
    }

    /// Records which device was drained before unloading modules.
    unsafe extern "C" fn synchronize() -> i32 {
        call(Call::Synchronize(DEVICE.get()))
    }

    /// Supplies bounded properties matching the compiler fixtures' architecture.
    unsafe extern "C" fn properties(output: *mut HipDeviceProperties, device: i32) -> i32 {
        // SAFETY: The driver passes a fully initialized, writable properties structure.
        let properties = unsafe { &mut *output };
        properties.maxThreadsPerBlock = 1024;
        properties.maxThreadsDim = [1024, 1024, 64];
        properties.maxGridSize = [i32::MAX, 65535, 65535];
        properties.sharedMemPerBlock = 64 * 1024;
        properties.warpSize = 64;

        for (target, byte) in properties.gcnArchName.iter_mut().zip(b"gfx942:sramecc+:xnack-") {
            *target = *byte as c_char;
        }
        call(Call::Properties(device))
    }

    /// Assigns a distinct module identity on the currently selected device.
    unsafe extern "C" fn module_load(output: *mut *mut c_void, _: *const c_void) -> i32 {
        let status = call(Call::Load(DEVICE.get()));
        if status == 0 {
            let mut state = STATE.lock().unwrap();

            // SAFETY: The driver supplies a writable host slot for the opaque module handle.
            unsafe { output.write(ptr::without_provenance_mut(state.next_module)) };
            state.next_module += 16;
        }
        status
    }

    /// Uses the module identity for its single function.
    unsafe extern "C" fn module_function(output: *mut *mut c_void, module: *mut c_void, name: *const c_char) -> i32 {
        // SAFETY: The driver keeps the terminated entry name alive through this call.
        if name.is_null() || unsafe { CStr::from_ptr(name) } != c"ryft_kernel" {
            return 1;
        }

        // SAFETY: The driver supplies a writable host slot for the opaque function handle.
        unsafe { output.write(module) };
        call(Call::Function)
    }

    /// Records the selected device and the module being released.
    unsafe extern "C" fn module_unload(module: *mut c_void) -> i32 {
        call(Call::Unload(DEVICE.get(), module as usize))
    }

    /// Models a 256 thread limit and 1 KiB of static LDS to exercise the combined memory check.
    unsafe extern "C" fn function_attribute(output: *mut i32, attribute: i32, _: *mut c_void) -> i32 {
        // SAFETY: The driver supplies a writable integer for the requested attribute.
        unsafe { output.write(if attribute == 0 { 256 } else { 1024 }) };
        call(Call::Attribute(attribute))
    }

    /// Reads exactly the number of pointer arguments declared by the simulated function.
    unsafe extern "C" fn launch<const COUNT: usize>(
        function: *mut c_void,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        block_x: u32,
        block_y: u32,
        block_z: u32,
        shared_memory_bytes: u32,
        stream: *mut c_void,
        arguments: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> i32 {
        // HIP requires a single argument representation. The launcher uses the pointer array.
        if arguments.is_null() || !extra.is_null() {
            return 1;
        }

        let mut addresses = vec![0; COUNT];
        for (index, address) in addresses.iter_mut().enumerate() {
            // SAFETY: Every simulated function fits the driver's fixed argument array, initialized to null.
            let slot = unsafe { *arguments.add(index) };
            if slot.is_null() {
                return 1;
            }

            // SAFETY: Each populated slot points to a live host variable containing a device address.
            *address = unsafe { *slot.cast::<*mut c_void>() } as usize;
        }

        call(Call::Launch {
            device: DEVICE.get(),
            function: function as usize,
            grid: [grid_x, grid_y, grid_z],
            block: [block_x, block_y, block_z],
            shared_memory_bytes,
            stream: stream as usize,
            arguments: addresses,
        })
    }

    #[test]
    fn test_hip_driver_initialize() {
        let (_guard, driver) = driver();
        assert_eq!(driver.initialize(), Ok(()));
        assert_eq!(take_calls(), [Call::Version, Call::Initialize]);

        STATE.lock().unwrap().version = 71_399_004;
        assert_eq!(driver.initialize(), Ok(()));
        assert_eq!(take_calls(), [Call::Version, Call::Initialize]);

        STATE.lock().unwrap().version = 71_600_000;
        assert_eq!(
            driver.initialize(),
            Err(Error::unavailable(
                "hip runtime version `71600000` is outside the supported HIP 7.13 and 7.17 releases",
            )),
        );
        assert_eq!(take_calls(), [Call::Version]);
    }

    #[test]
    fn test_hip_driver_with_device() {
        let (_guard, driver) = driver();
        let mut closed = false;

        assert_eq!(driver.with_device(0, &mut closed, |_| Ok(())), Ok(()));
        assert_eq!(take_calls(), [Call::GetDevice]);

        let error = Error::invalid_argument("test operation failed");
        assert_eq!(driver.with_device(1, &mut closed, |_| Err(error.clone())), Err(error));
        assert_eq!(take_calls(), [Call::GetDevice, Call::SetDevice(1), Call::SetDevice(0)]);
        assert_eq!(DEVICE.get(), 0);
        assert!(!closed);
    }

    #[test]
    fn test_hip_driver_with_device_selection_failure() {
        /// HIP can return an asynchronous error after a successful device change.
        unsafe extern "C" fn select_then_report(device: i32) -> i32 {
            DEVICE.set(device);
            call(Call::SetDevice(device))
        }

        let (_guard, mut driver) = driver();
        for select in [set_device as unsafe extern "C" fn(i32) -> i32, select_then_report] {
            driver.set_device = select;
            let mut closed = false;
            fail([Call::SetDevice(1)]);

            assert_eq!(
                driver.with_device(1, &mut closed, |_| panic!("operation must not run")),
                Err(Error::Driver { operation: "hipSetDevice", code: 700 }),
            );
            assert_eq!(take_calls(), [Call::GetDevice, Call::SetDevice(1), Call::SetDevice(0)]);
            assert_eq!(DEVICE.get(), 0);
            assert!(!closed);
        }
    }

    #[test]
    fn test_hip_driver_with_device_unwind() {
        let (_guard, driver) = driver();

        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            driver.with_device(1, &mut false, |_| panic!("injected operation panic"))
        }));
        assert_eq!(panic.unwrap_err().downcast_ref::<&str>(), Some(&"injected operation panic"));
        assert_eq!(take_calls(), [Call::GetDevice, Call::SetDevice(1), Call::SetDevice(0)]);
        assert_eq!(DEVICE.get(), 0);
    }

    #[test]
    fn test_hip_driver_device_limits() {
        /// Device 0 has the wrong architecture. Device 1 has the correct architecture but smaller wavefronts.
        unsafe extern "C" fn incompatible(output: *mut HipDeviceProperties, device: i32) -> i32 {
            // SAFETY: The driver supplies a writable properties structure for this query.
            let status = unsafe { properties(output, device) };

            // SAFETY: The same structure remains exclusively available until the query returns.
            let properties = unsafe { &mut *output };
            if device == 0 {
                properties.gcnArchName[5] = b'1' as c_char;
            } else {
                properties.warpSize = 32;
            }
            status
        }

        let (_guard, mut driver) = driver();
        driver.properties = incompatible;
        let artifact = vector_artifact();

        assert!(matches!(
            driver.device_limits(0, &artifact),
            Err(Error::InvalidArgument { message })
                if message == "rocm device architecture does not match the artifact",
        ));
        assert!(matches!(
            driver.device_limits(1, &artifact),
            Err(Error::InvalidArgument { message }) if message == "rocm kernels require 64-thread wavefronts",
        ));
    }

    #[test]
    fn test_hip_driver_load() {
        /// Return the address received by HIP as the opaque handle so the test can compare it after the call.
        unsafe extern "C" fn load(output: *mut *mut c_void, image: *const c_void) -> i32 {
            // SAFETY: The driver supplies a writable host slot. The handle is never dereferenced.
            unsafe { output.write(image.cast_mut()) };
            0
        }

        let (_guard, mut driver) = driver();
        driver.module_load = load;
        let artifact = vector_artifact();

        // SAFETY: The injected loader only records the address of this complete fixture.
        let module = unsafe { driver.load(&artifact, &mut false) }.unwrap();
        assert_eq!(module.handle, artifact.image().as_ptr() as usize);
        assert_eq!(module.handle, module.image.as_ptr() as usize);
        assert_eq!(unsafe { driver.unload(&module) }, Ok(()));
    }

    #[test]
    fn test_hip_driver_load_invalid_outputs() {
        /// Simulates an ordinary error, a missing handle on success and a late error after publication.
        unsafe extern "C" fn load(output: *mut *mut c_void, _: *const c_void) -> i32 {
            if DEVICE.get() == 2 {
                // SAFETY: The driver supplies a writable host slot for the returned module.
                unsafe { output.write(ptr::without_provenance_mut(16)) };
            }
            call(Call::Load(DEVICE.get()))
        }

        let (_guard, mut driver) = driver();
        driver.module_load = load;
        let artifact = vector_artifact();
        let image = Arc::downgrade(&artifact.shared_image());
        let mut closed = false;
        fail([Call::Load(0), Call::Load(2)]);

        assert!(matches!(
            unsafe { driver.load(&artifact, &mut closed) },
            Err(Error::Driver { operation: "hipModuleLoadData", code: 700 }),
        ));
        assert!(!closed);

        DEVICE.set(1);
        assert!(matches!(
            unsafe { driver.load(&artifact, &mut closed) },
            Err(Error::Internal { message }) if message == "hip returned a null module",
        ));
        assert!(!closed);
        assert_eq!(image.strong_count(), 1);

        DEVICE.set(2);
        assert!(matches!(
            unsafe { driver.load(&artifact, &mut closed) },
            Err(Error::Driver { operation: "hipModuleLoadData", code: 700 }),
        ));
        drop(artifact);
        assert!(closed);
        assert_eq!(image.strong_count(), 1);
        assert_eq!(take_calls(), [Call::Load(0), Call::Load(1), Call::Load(2)]);
    }

    #[test]
    fn test_hip_driver_function_null_handle() {
        /// Leaves the output slot untouched despite returning success.
        unsafe extern "C" fn missing(_: *mut *mut c_void, _: *mut c_void, _: *const c_char) -> i32 {
            call(Call::Function)
        }

        let (_guard, mut driver) = driver();
        driver.module_function = missing;
        let artifact = vector_artifact();
        let limits = driver.device_limits(0, &artifact).unwrap();
        let module = unsafe { driver.load(&artifact, &mut false) }.unwrap();

        assert!(matches!(
            driver.function(&module, &artifact, limits),
            Err(Error::Internal { message }) if message == "hip returned a null function",
        ));
        assert_eq!(unsafe { driver.unload(&module) }, Ok(()));
        assert_eq!(take_calls(), [Call::Properties(0), Call::Load(0), Call::Function, Call::Unload(0, 16)]);
    }

    #[test]
    fn test_hip_driver_launch() {
        let (_guard, mut driver) = driver();
        let artifact = vector_artifact();
        let function = HipFunction {
            handle: 16,
            limits: driver.device_limits(0, &artifact).unwrap(),
            maximum_threads: 256,
            static_shared_memory_bytes: 0,
        };
        take_calls();

        // Set a high bit to catch narrowed pointers and vary the low bits to catch reordering at both arity limits.
        let base = 1usize << (usize::BITS - 2);
        for (count, submit) in [(1, launch::<1> as HipModuleLaunchKernel), (64, launch::<64>)] {
            driver.launch = submit;
            let addresses = (1..=count).map(|index| base + 16 * index).collect::<Vec<_>>();
            let pointers = addresses.iter().map(|&address| {
                // SAFETY: The injected function copies the pointer values without dereferencing them.
                unsafe { RocmDevicePointer::from_c_api(ptr::without_provenance_mut(address)) }.unwrap()
            });

            // SAFETY: The stream is an opaque identifier used only by the injected driver.
            let stream = unsafe { RocmStream::from_c_api(ptr::without_provenance_mut(8)) }.unwrap();
            let invocation = RocmKernelLaunch::new(stream, pointers);

            // SAFETY: The simulated function reads exactly the supplied number of pointer arguments.
            assert_eq!(unsafe { driver.launch(&function, artifact.launch_dimensions(), &invocation) }, Ok(()));
            assert!(matches!(take_calls().as_slice(), [Call::Launch { arguments, .. }] if *arguments == addresses));
        }
    }

    #[test]
    fn test_hip_function_validate() {
        let (_guard, driver) = driver();
        let function = HipFunction {
            handle: 16,
            limits: driver.device_limits(0, &vector_artifact()).unwrap(),
            maximum_threads: 128,
            static_shared_memory_bytes: 0,
        };

        // Both blocks fit the device. Only the first fits this function's thread budget.
        let exact = RocmKernelLaunchDimensions::new([1; 3], [64, 2, 1], 0).unwrap();
        let larger = RocmKernelLaunchDimensions::new([1; 3], [43, 3, 1], 0).unwrap();
        assert_eq!(function.validate(exact), Ok(()));
        assert_eq!(function.validate(larger), Err(Error::invalid_argument("rocm thread block exceeds kernel limits")));
    }
}
