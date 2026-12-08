//! Dynamically resolved HIP operations, explicit primary-context activation, and stream-ordered device reads.

use std::ffi::{CStr, c_char, c_void};
use std::sync::Arc;

use libloading::Library;

use crate::ffi::{HipDeviceProperties, HipModuleLaunchKernel};
use crate::{Error, RocmDevicePointer, RocmStream};

// TODO(eaplatanios): Review this module.

/// Resolved entry points whose library remains alive through all module and context ownership.
pub(crate) struct HipDriver {
    /// Native library, absent only for deterministic injected-driver tests.
    pub(crate) _library: Option<Library>,

    /// Queries runtime version before any versioned structure crosses the boundary.
    pub(crate) runtime_version: unsafe extern "C" fn(*mut i32) -> i32,

    /// Initializes HIP without creating a stream or allocation.
    pub(crate) initialize: unsafe extern "C" fn(u32) -> i32,

    /// Returns the physical device ordinal associated with a stream.
    pub(crate) stream_device: unsafe extern "C" fn(*mut c_void) -> i32,

    /// Queries stream graph-capture state.
    pub(crate) stream_capture: unsafe extern "C" fn(*mut c_void, *mut i32) -> i32,

    /// Retains the primary context of one device.
    pub(crate) context_retain: unsafe extern "C" fn(*mut *mut c_void, i32) -> i32,

    /// Releases one primary-context retain.
    pub(crate) context_release: unsafe extern "C" fn(i32) -> i32,

    /// Pushes a borrowed context onto the current thread's stack.
    pub(crate) context_push: unsafe extern "C" fn(*mut c_void) -> i32,

    /// Restores the previous current context.
    pub(crate) context_pop: unsafe extern "C" fn(*mut *mut c_void) -> i32,

    /// Waits for every stream in the current context before module destruction.
    pub(crate) synchronize: unsafe extern "C" fn() -> i32,

    /// Fills the exact `hipDeviceProp_tR0600` layout.
    pub(crate) properties: unsafe extern "C" fn(*mut HipDeviceProperties, i32) -> i32,

    /// Loads a complete HSACO image into the current context.
    pub(crate) module_load: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32,

    /// Resolves a kernel symbol in a loaded module.
    pub(crate) module_function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32,

    /// Releases a module after its context has finished using it.
    pub(crate) module_unload: unsafe extern "C" fn(*mut c_void) -> i32,

    /// Queries the native kernel's static resource requirements.
    pub(crate) function_attribute: unsafe extern "C" fn(*mut i32, i32, *mut c_void) -> i32,

    /// Submits one explicit pointer-array launch.
    pub(crate) launch: HipModuleLaunchKernel,

    /// Enqueues a device to host copy on a stream (i.e., `hipMemcpyDtoHAsync(dst, src, sizeBytes, stream)`).
    pub(crate) copy_to_host: unsafe extern "C" fn(*mut c_void, *mut c_void, usize, *mut c_void) -> i32,

    /// Waits for all work that was enqueued on one stream.
    pub(crate) stream_synchronize: unsafe extern "C" fn(*mut c_void) -> i32,
}

impl HipDriver {
    /// Loads the selected HIP major/minor ABI and all required entry points.
    pub(crate) fn new() -> Result<Arc<Self>, Error> {
        if !cfg!(all(target_os = "linux", target_pointer_width = "64")) {
            return Err(Error::unavailable("rocm kernel execution requires 64-bit Linux"));
        }
        let library = unsafe { Library::new("libamdhip64.so") }
            .map_err(|error| Error::unavailable(format!("failed to load `libamdhip64.so`: {error}")))?;
        // Every signature comes from the pinned HIP headers. The library outlives all copied function pointers.
        unsafe {
            Ok(Arc::new(Self {
                runtime_version: Self::symbol(&library, b"hipRuntimeGetVersion\0")?,
                initialize: Self::symbol(&library, b"hipInit\0")?,
                stream_device: Self::symbol(&library, b"hipGetStreamDeviceId\0")?,
                stream_capture: Self::symbol(&library, b"hipStreamIsCapturing\0")?,
                context_retain: Self::symbol(&library, b"hipDevicePrimaryCtxRetain\0")?,
                context_release: Self::symbol(&library, b"hipDevicePrimaryCtxRelease\0")?,
                context_push: Self::symbol(&library, b"hipCtxPushCurrent\0")?,
                context_pop: Self::symbol(&library, b"hipCtxPopCurrent\0")?,
                synchronize: Self::symbol(&library, b"hipCtxSynchronize\0")?,
                properties: Self::symbol(&library, b"hipGetDevicePropertiesR0600\0")?,
                module_load: Self::symbol(&library, b"hipModuleLoadData\0")?,
                module_function: Self::symbol(&library, b"hipModuleGetFunction\0")?,
                module_unload: Self::symbol(&library, b"hipModuleUnload\0")?,
                function_attribute: Self::symbol(&library, b"hipFuncGetAttribute\0")?,
                launch: Self::symbol(&library, b"hipModuleLaunchKernel\0")?,
                copy_to_host: Self::symbol(&library, b"hipMemcpyDtoHAsync\0")?,
                stream_synchronize: Self::symbol(&library, b"hipStreamSynchronize\0")?,
                _library: Some(library),
            }))
        }
    }

    /// Checks the runtime encoding before any device properties or module operations are used.
    pub(crate) fn initialize(&self) -> Result<(), Error> {
        let mut version = 0;
        Self::check(unsafe { (self.runtime_version)(&mut version) }, "hipRuntimeGetVersion")?;
        if !matches!(version / 100_000, 713 | 717) {
            return Err(Error::unavailable(format!(
                "hip runtime version `{version}` is outside the supported HIP 7.13 and 7.17 releases"
            )));
        }
        Self::check(unsafe { (self.initialize)(0) }, "hipInit")
    }

    /// Runs an operation inside a temporarily retained primary context and restores the calling thread.
    pub(crate) fn with_context<T>(
        self: &Arc<Self>,
        device: i32,
        operation: impl FnOnce(*mut c_void) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let mut context = std::ptr::null_mut();
        Self::check(unsafe { (self.context_retain)(&mut context, device) }, "hipDevicePrimaryCtxRetain")?;
        if context.is_null() {
            if let Err(error) = Self::check(unsafe { (self.context_release)(device) }, "hipDevicePrimaryCtxRelease") {
                std::mem::forget(Arc::clone(self));
                return Err(error);
            }
            return Err(Error::internal("hip returned a null primary context"));
        }
        if let Err(error) = Self::check(unsafe { (self.context_push)(context) }, "hipCtxPushCurrent") {
            if let Err(cleanup) = Self::check(unsafe { (self.context_release)(device) }, "hipDevicePrimaryCtxRelease") {
                std::mem::forget(Arc::clone(self));
                cleanup.record_cleanup();
            }
            return Err(error);
        }
        // Internal operation panics still restore the native calling-thread context before resuming unwinding.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| operation(context)));
        let mut popped = std::ptr::null_mut();
        let restoration = Self::check(unsafe { (self.context_pop)(&mut popped) }, "hipCtxPopCurrent").and_then(|()| {
            if popped == context { Ok(()) } else { Err(Error::internal("hip restored an unexpected context")) }
        });
        if let Err(error) = restoration {
            // The context may remain current after a failed pop. Retain its library and primary-context reference;
            // releasing them could invalidate native work or a thread-local context that HIP still owns.
            std::mem::forget(Arc::clone(self));
            match result {
                Ok(Err(operation_error)) => operation_error.record_cleanup(),
                Err(payload) => {
                    error.record_cleanup();
                    std::panic::resume_unwind(payload);
                }
                Ok(Ok(_)) => {}
            }
            return Err(error);
        }
        let release = Self::check(unsafe { (self.context_release)(device) }, "hipDevicePrimaryCtxRelease");
        if release.is_err() {
            // HIP still owns the failed release's reference even though it is no longer current on this thread.
            std::mem::forget(Arc::clone(self));
        }
        let result = match result {
            Ok(result) => result,
            Err(payload) => {
                if let Err(cleanup) = release {
                    cleanup.record_cleanup();
                }
                std::panic::resume_unwind(payload);
            }
        };
        match (result, release) {
            (Err(error), Err(cleanup)) => {
                cleanup.record_cleanup();
                Err(error)
            }
            (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
            (Ok(value), Ok(())) => Ok(value),
        }
    }

    /// Resolves one exact function-pointer ABI from the retained native library.
    unsafe fn symbol<T: Copy>(library: &Library, name: &[u8]) -> Result<T, Error> {
        unsafe { library.get::<T>(name) }.map(|symbol| *symbol).map_err(|error| {
            Error::unavailable(format!(
                "missing HIP entry point `{}`: {error}",
                CStr::from_bytes_with_nul(name).unwrap().to_string_lossy()
            ))
        })
    }

    /// Converts a native return code without discarding its owning operation.
    pub(crate) fn check(code: i32, operation: &'static str) -> Result<(), Error> {
        if code == 0 { Ok(()) } else { Err(Error::Driver { operation, code }) }
    }
}

/// HIP reader that copies device memory to host memory through a borrowed stream, for host callbacks of an embedding
/// runtime (e.g., an XLA FFI handler that prints its operand) that are handed device pointers and a stream.
///
/// A read is one `hipMemcpyDtoHAsync` on the borrowed stream for every source, followed by one `hipStreamSynchronize`
/// of that stream, so it observes every device write ordered before it on the stream. The reader neither checks the
/// runtime version nor calls `hipInit`, because the copy uses no versioned structure and the embedding runtime has
/// already initialized HIP for the device that owns the stream. It also neither retains nor pushes a context, because
/// both calls act on the device of the stream and not on the current context of the calling thread.
///
/// This reader has been type checked and tested against an injected fake driver, but it has never been run on an AMD
/// GPU. Native execution is available only on 64-bit Linux.
pub struct RocmDeviceReader {
    /// Resolved driver, whose library stays loaded while this reader exists.
    driver: Arc<HipDriver>,
}

impl RocmDeviceReader {
    /// Loads `libamdhip64.so` and resolves the entry points of the HIP driver contract of this crate.
    pub fn new() -> Result<Self, Error> {
        Ok(Self { driver: HipDriver::new()? })
    }

    /// Copies each of the `sources` into a new host vector and waits for all of the copies to complete. Each source
    /// is a device pointer and the number of bytes to read from it, and the result holds one vector for each source,
    /// in order. A source of zero bytes is not read, and no HIP call is made when every source is empty.
    ///
    /// If enqueueing one of the copies fails, the remaining ones are not enqueued, but the stream is still
    /// synchronized so that the earlier ones complete before their destinations are released. If the stream
    /// synchronization fails, a copy may still be pending and write to its host destination later, so this function
    /// leaks the destinations instead of releasing them, and returns the synchronization error.
    ///
    /// # Safety
    ///
    /// Each source must address at least its number of readable bytes on the device of `stream`, and all of them must
    /// stay valid until this function returns. The caller must order the writes of every source before this call on
    /// `stream`. The function is unsafe because raw device addresses and streams that an embedding runtime owns cannot
    /// be checked.
    pub unsafe fn copy_to_host(
        &self,
        stream: RocmStream<'_>,
        sources: &[(RocmDevicePointer<'_>, usize)],
    ) -> Result<Vec<Vec<u8>>, Error> {
        let mut destinations = sources.iter().map(|(_, byte_count)| vec![0u8; *byte_count]).collect::<Vec<_>>();
        if sources.iter().all(|(_, byte_count)| *byte_count == 0) {
            return Ok(destinations);
        }
        let copied = sources.iter().zip(&mut destinations).try_for_each(|((source, byte_count), destination)| {
            if *byte_count == 0 {
                return Ok(());
            }
            // SAFETY: The host destination holds `byte_count` bytes, the caller guarantees the same for `source`, and
            // the synchronization below completes the copy before the destination is returned or released.
            let code = unsafe {
                (self.driver.copy_to_host)(
                    destination.as_mut_ptr().cast(),
                    source.as_raw(),
                    *byte_count,
                    stream.as_raw(),
                )
            };
            HipDriver::check(code, "hipMemcpyDtoHAsync")
        });
        // SAFETY: The caller guarantees that `stream` is a valid HIP stream until this function returns.
        let synchronization = unsafe { (self.driver.stream_synchronize)(stream.as_raw()) };
        if let Err(error) = HipDriver::check(synchronization, "hipStreamSynchronize") {
            // An enqueued copy may still write to its destination, so the destinations must never be released.
            std::mem::forget(destinations);
            return Err(error);
        }
        copied?;
        Ok(destinations)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::{Mutex, MutexGuard};

    use super::*;

    /// Serializes tests that intentionally inject native context/module state.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Deterministic native state; no fake function dereferences a device address.
    pub(crate) static STATE: Mutex<FakeState> = Mutex::new(FakeState {
        calls: Vec::new(),
        contexts: Vec::new(),
        retained: 0,
        next_module: 16,
        failure: None,
        failure_once: false,
        version: 71_726_434,
        capture: 0,
        device: 0,
        argument: 0,
        copies: Vec::new(),
    });

    /// Observable native ownership and explicitly injected failures.
    pub(crate) struct FakeState {
        /// Native function call order.
        pub(crate) calls: Vec<&'static str>,

        /// Current thread's context stack.
        pub(crate) contexts: Vec<usize>,

        /// Outstanding primary-context retains.
        pub(crate) retained: i32,

        /// Next distinct module identity.
        pub(crate) next_module: usize,

        /// Native function that must fail until cleared.
        pub(crate) failure: Option<&'static str>,

        /// Whether the selected failure clears itself after its first matching call.
        pub(crate) failure_once: bool,

        /// Encoded runtime ABI version.
        pub(crate) version: i32,

        /// Current stream capture status.
        pub(crate) capture: i32,

        /// Current stream device ordinal.
        pub(crate) device: i32,

        /// First pointer value copied by the last native launch.
        pub(crate) argument: usize,

        /// Source address, byte count and stream of every enqueued device to host copy.
        pub(crate) copies: Vec<(usize, usize, usize)>,
    }

    /// Records a native operation and applies a deterministic failure before mutation.
    fn call(name: &'static str) -> i32 {
        let mut state = STATE.lock().unwrap();
        state.calls.push(name);
        if state.failure == Some(name) {
            if state.failure_once {
                state.failure = None;
            }
            700
        } else {
            0
        }
    }

    /// Creates one isolated fake driver and resets its native ownership state.
    pub(crate) fn driver() -> (MutexGuard<'static, ()>, Arc<HipDriver>) {
        let guard = TEST_LOCK.lock().unwrap_or_else(|error| error.into_inner());
        *STATE.lock().unwrap() = FakeState {
            calls: Vec::new(),
            contexts: Vec::new(),
            retained: 0,
            next_module: 16,
            failure: None,
            failure_once: false,
            version: 71_726_434,
            capture: 0,
            device: 0,
            argument: 0,
            copies: Vec::new(),
        };
        (
            guard,
            Arc::new(HipDriver {
                _library: None,
                runtime_version,
                initialize,
                stream_device,
                stream_capture,
                context_retain,
                context_release,
                context_push,
                context_pop,
                synchronize,
                properties,
                module_load,
                module_function,
                module_unload,
                function_attribute,
                launch,
                copy_to_host,
                stream_synchronize,
            }),
        )
    }

    /// Returns the selected encoded runtime version.
    unsafe extern "C" fn runtime_version(output: *mut i32) -> i32 {
        let status = call("version");
        if status == 0 {
            unsafe {
                *output = STATE.lock().unwrap().version;
            }
        }
        status
    }

    /// Records native initialization without creating a context.
    unsafe extern "C" fn initialize(_: u32) -> i32 {
        call("initialize")
    }

    /// Returns the stream's physical device ordinal.
    unsafe extern "C" fn stream_device(_: *mut c_void) -> i32 {
        STATE.lock().unwrap().device
    }

    /// Returns the selected capture status.
    unsafe extern "C" fn stream_capture(_: *mut c_void, output: *mut i32) -> i32 {
        let status = call("capture");
        if status == 0 {
            unsafe {
                *output = STATE.lock().unwrap().capture;
            }
        }
        status
    }

    /// Retains a stable fake primary context.
    unsafe extern "C" fn context_retain(output: *mut *mut c_void, device: i32) -> i32 {
        let status = call("retain");
        if status == 0 {
            STATE.lock().unwrap().retained += 1;
            unsafe {
                *output = std::ptr::without_provenance_mut(100 + device as usize);
            }
        }
        status
    }

    /// Releases exactly one fake primary-context retain.
    unsafe extern "C" fn context_release(_: i32) -> i32 {
        let status = call("release");
        if status == 0 {
            STATE.lock().unwrap().retained -= 1;
        }
        status
    }

    /// Activates a fake context on the test thread.
    unsafe extern "C" fn context_push(context: *mut c_void) -> i32 {
        let status = call("push");
        if status == 0 {
            STATE.lock().unwrap().contexts.push(context as usize);
        }
        status
    }

    /// Restores the previous fake context.
    unsafe extern "C" fn context_pop(output: *mut *mut c_void) -> i32 {
        let status = call("pop");
        if status == 0 {
            let context = STATE.lock().unwrap().contexts.pop().unwrap();
            unsafe {
                *output = std::ptr::without_provenance_mut(context);
            }
        }
        status
    }

    /// Records completion before a module may be released.
    unsafe extern "C" fn synchronize() -> i32 {
        call("synchronize")
    }

    /// Supplies bounded properties for the compiler fixture's AMD architecture.
    unsafe extern "C" fn properties(output: *mut HipDeviceProperties, _: i32) -> i32 {
        let status = call("properties");
        if status == 0 {
            unsafe {
                output.write(std::mem::zeroed());
                (*output).maxThreadsPerBlock = 1024;
                (*output).maxThreadsDim = [1024; 3];
                (*output).maxGridSize = [i32::MAX; 3];
                (*output).sharedMemPerBlock = 64 * 1024;
                (*output).warpSize = 64;
                for (index, byte) in b"gfx942:sramecc+:xnack-".iter().enumerate() {
                    (*output).gcnArchName[index] = *byte as c_char;
                }
            }
        }
        status
    }

    /// Assigns a distinct loaded module identity.
    unsafe extern "C" fn module_load(output: *mut *mut c_void, _: *const c_void) -> i32 {
        let status = call("load");
        if status == 0 {
            let mut state = STATE.lock().unwrap();
            unsafe {
                *output = std::ptr::without_provenance_mut(state.next_module);
            }
            state.next_module += 16;
        }
        status
    }

    /// Resolves a stable fake function within its module.
    unsafe extern "C" fn module_function(output: *mut *mut c_void, module: *mut c_void, _: *const c_char) -> i32 {
        let status = call("function");
        if status == 0 {
            unsafe {
                *output = module;
            }
        }
        status
    }

    /// Releases one loaded module after synchronization.
    unsafe extern "C" fn module_unload(_: *mut c_void) -> i32 {
        call("unload")
    }

    /// Reports no additional static LDS allocation for the fake vector kernel.
    unsafe extern "C" fn function_attribute(output: *mut i32, attribute: i32, _: *mut c_void) -> i32 {
        let status = call("attribute");
        if status == 0 {
            unsafe {
                *output = if attribute == 0 { 1024 } else { 0 };
            }
        }
        status
    }

    /// Copies the first pointer argument from host argument storage without accessing device memory.
    unsafe extern "C" fn launch(
        _: *mut c_void,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: *mut c_void,
        arguments: *mut *mut c_void,
        _: *mut *mut c_void,
    ) -> i32 {
        let status = call("launch");
        if status == 0 {
            STATE.lock().unwrap().argument = unsafe { *(*arguments).cast::<*mut c_void>() } as usize;
        }
        status
    }

    /// Records the copy and fills the host destination with its byte offsets, without accessing device memory.
    unsafe extern "C" fn copy_to_host(
        destination: *mut c_void,
        source: *mut c_void,
        byte_count: usize,
        stream: *mut c_void,
    ) -> i32 {
        let status = call("copy");
        if status == 0 {
            STATE.lock().unwrap().copies.push((source as usize, byte_count, stream as usize));
            for index in 0..byte_count {
                unsafe {
                    *destination.cast::<u8>().add(index) = index as u8;
                }
            }
        }
        status
    }

    /// Records the completion of all work enqueued on a stream.
    unsafe extern "C" fn stream_synchronize(_: *mut c_void) -> i32 {
        call("stream_synchronize")
    }

    #[test]
    fn test_hip_driver_initialize() {
        let (_guard, driver) = driver();
        assert_eq!(driver.initialize(), Ok(()));
        assert_eq!(STATE.lock().unwrap().calls, ["version", "initialize"]);
        STATE.lock().unwrap().version = 71_399_004;
        assert_eq!(driver.initialize(), Ok(()));
        STATE.lock().unwrap().version = 71_600_000;
        assert_eq!(
            driver.initialize(),
            Err(Error::unavailable(
                "hip runtime version `71600000` is outside the supported HIP 7.13 and 7.17 releases"
            ))
        );
    }

    #[test]
    fn test_hip_driver_with_context() {
        let (_guard, driver) = driver();
        assert_eq!(driver.with_context(0, |context| Ok(context as usize)), Ok(100));
        assert_eq!(STATE.lock().unwrap().calls, ["retain", "push", "pop", "release"]);
        assert_eq!(STATE.lock().unwrap().retained, 0);
        let error = Error::invalid_argument("test operation failed");
        assert_eq!(driver.with_context::<()>(0, |_| Err(error.clone())), Err(error));
        assert!(STATE.lock().unwrap().contexts.is_empty());
        assert_eq!(STATE.lock().unwrap().retained, 0);
    }

    #[test]
    fn test_hip_driver_with_context_push_failure() {
        let (_guard, driver) = driver();
        STATE.lock().unwrap().failure = Some("push");
        assert_eq!(
            driver.with_context::<()>(0, |_| panic!("operation must not run")),
            Err(Error::Driver { operation: "hipCtxPushCurrent", code: 700 })
        );
        assert_eq!(STATE.lock().unwrap().calls, ["retain", "push", "release"]);
        assert_eq!(STATE.lock().unwrap().retained, 0);
    }

    #[test]
    fn test_hip_driver_with_context_unwind() {
        let (_guard, driver) = driver();
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            driver.with_context::<()>(0, |_| panic!("injected operation panic"))
        }));
        assert!(panic.is_err());
        assert_eq!(STATE.lock().unwrap().calls, ["retain", "push", "pop", "release"]);
        assert_eq!(STATE.lock().unwrap().retained, 0);
        assert!(STATE.lock().unwrap().contexts.is_empty());
    }

    #[test]
    fn test_rocm_device_reader_new() {
        if !cfg!(all(target_os = "linux", target_pointer_width = "64")) {
            assert!(matches!(RocmDeviceReader::new(), Err(Error::Unavailable { message })
                if message == "rocm kernel execution requires 64-bit Linux"));
        }
    }

    #[test]
    fn test_rocm_device_reader_copy_to_host() {
        let (_guard, driver) = driver();
        let reader = RocmDeviceReader { driver };
        let stream = unsafe { RocmStream::from_raw(std::ptr::without_provenance_mut(8)) }.unwrap();
        let source =
            |address| unsafe { RocmDevicePointer::from_raw(std::ptr::without_provenance_mut(address)) }.unwrap();
        assert_eq!(
            unsafe { reader.copy_to_host(stream, &[(source(16), 4), (source(32), 0), (source(48), 2)]) },
            Ok(vec![vec![0, 1, 2, 3], Vec::new(), vec![0, 1]]),
        );

        // The empty source is not read, and one synchronization covers both copies.
        {
            let state = STATE.lock().unwrap();
            assert_eq!(state.calls, ["copy", "copy", "stream_synchronize"]);
            assert_eq!(state.copies, [(16, 4, 8), (48, 2, 8)]);

            // The copies neither retain nor activate a context of the calling thread.
            assert_eq!(state.retained, 0);
            assert!(state.contexts.is_empty());
        }

        // A read that copies no bytes makes no HIP call.
        STATE.lock().unwrap().calls.clear();
        assert_eq!(unsafe { reader.copy_to_host(stream, &[]) }, Ok(Vec::new()));
        assert_eq!(unsafe { reader.copy_to_host(stream, &[(source(16), 0)]) }, Ok(vec![Vec::new()]));
        assert!(STATE.lock().unwrap().calls.is_empty());
    }

    #[test]
    fn test_rocm_device_reader_copy_to_host_copy_failure() {
        let (_guard, driver) = driver();
        let reader = RocmDeviceReader { driver };
        let stream = unsafe { RocmStream::from_raw(std::ptr::without_provenance_mut(8)) }.unwrap();
        let source =
            |address| unsafe { RocmDevicePointer::from_raw(std::ptr::without_provenance_mut(address)) }.unwrap();
        STATE.lock().unwrap().failure = Some("copy");
        assert_eq!(
            unsafe { reader.copy_to_host(stream, &[(source(16), 4), (source(32), 4)]) },
            Err(Error::Driver { operation: "hipMemcpyDtoHAsync", code: 700 }),
        );

        // The copy after the failed one is not enqueued, and the stream is still synchronized, so that a copy that
        // was enqueued before the failed one completes before its destination is released.
        assert_eq!(STATE.lock().unwrap().calls, ["copy", "stream_synchronize"]);
        assert!(STATE.lock().unwrap().copies.is_empty());
    }

    #[test]
    fn test_rocm_device_reader_copy_to_host_synchronize_failure() {
        let (_guard, driver) = driver();
        let reader = RocmDeviceReader { driver };
        let stream = unsafe { RocmStream::from_raw(std::ptr::without_provenance_mut(8)) }.unwrap();
        let source = unsafe { RocmDevicePointer::from_raw(std::ptr::without_provenance_mut(16)) }.unwrap();
        STATE.lock().unwrap().failure = Some("stream_synchronize");
        assert_eq!(
            unsafe { reader.copy_to_host(stream, &[(source, 4)]) },
            Err(Error::Driver { operation: "hipStreamSynchronize", code: 700 }),
        );
        assert_eq!(STATE.lock().unwrap().calls, ["copy", "stream_synchronize"]);
    }
}
