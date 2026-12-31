//! Owns the CUDA resources shared by both builds in a single benchmark process.
//!
//! Each process uses a private context, a non-blocking stream and a guarded allocation. Both builds borrow the same
//! pointers. Stream events measure execution independently of the host clock around submission.

use std::ffi::c_void;
use std::marker::{PhantomData, PhantomPinned};
use std::ptr;
use std::time::Instant;

use ryft::{cuda as candidate, cuda_before as baseline};

use super::{ELEMENTS, Result};

macro_rules! opaque_type {
    // Declare a distinct pointee for each kind of driver handle.
    ($visibility:vis $name:ident) => {
        // We represent opaque C types as structs with a particular structure that is following the convention
        // suggested in [the Rustonomicon](https://doc.rust-lang.org/nomicon/ffi.html#representing-opaque-structs).
        #[repr(C)]
        $visibility struct $name {
            _data: [u8; 0],
            _marker: PhantomData<(*mut u8, PhantomPinned)>,
        }
    };
}

opaque_type!(CUctx_st);
opaque_type!(CUstream_st);
opaque_type!(CUevent_st);
opaque_type!(pub(super) CUmemoryPool_st);

// Link only the benchmark executable to the Linux driver. No CUDA toolkit headers or runtime library are needed.
#[link(name = "libcuda.so.1", modifiers = "+verbatim")]
unsafe extern "C" {
    fn cuInit(flags: u32) -> i32;
    fn cuCtxCreate_v2(context: *mut *mut CUctx_st, flags: u32, device: i32) -> i32;
    fn cuCtxDestroy_v2(context: *mut CUctx_st) -> i32;
    fn cuStreamCreate(stream: *mut *mut CUstream_st, flags: u32) -> i32;
    fn cuStreamSynchronize(stream: *mut CUstream_st) -> i32;
    fn cuMemAlloc_v2(address: *mut u64, bytes: usize) -> i32;
    fn cuMemcpyHtoD_v2(address: u64, source: *const c_void, bytes: usize) -> i32;
    fn cuMemcpyDtoH_v2(destination: *mut c_void, address: u64, bytes: usize) -> i32;
    fn cuEventCreate(event: *mut *mut CUevent_st, flags: u32) -> i32;
    fn cuEventRecord(event: *mut CUevent_st, stream: *mut CUstream_st) -> i32;
    fn cuEventElapsedTime(milliseconds: *mut f32, start: *mut CUevent_st, end: *mut CUevent_st) -> i32;
    fn cuDeviceGetMemPool(pool: *mut *mut CUmemoryPool_st, device: i32) -> i32;
    fn cuMemPoolGetAttribute(pool: *mut CUmemoryPool_st, attribute: i32, value: *mut c_void) -> i32;
}

/// The context owns the allocation, stream and timing events until all borrowed launches and graphs have retired.
pub(super) struct Device {
    context: *mut CUctx_st,
    stream: *mut CUstream_st,
    address: u64,
    words: usize,
    start: *mut CUevent_st,
    end: *mut CUevent_st,
}

macro_rules! define_frame {
    // The two copies of the crate have distinct Rust types but must bind exactly the same physical arguments.
    ($name:ident, $cuda:ident) => {
        /// Binds a verified complement kernel at the given input and output offsets, measured in words.
        pub(super) fn $name(
            &self,
            kernel: &$cuda::kernels::cutile::CompiledKernel,
            offsets: [usize; 2],
        ) -> Result<$cuda::CudaKernelLaunch<'_>> {
            assert_eq!(kernel.parameter_types().len(), offsets.len());
            let mut arguments = Vec::with_capacity(kernel.arguments().len());
            for binding in kernel.arguments() {
                arguments.push(match *binding {
                    $cuda::CudaKernelParameterBinding::Array(index) => {
                        assert!(offsets[index] <= self.words - ELEMENTS);
                        let address = self.address as usize + offsets[index] * size_of::<i64>();

                        // SAFETY: Each complete array lies in this allocation. The launch borrows its owner.
                        unsafe { $cuda::CudaDevicePointer::from_c_api(address as *mut c_void)? }.into()
                    }
                    $cuda::CudaKernelParameterBinding::Scalar(value) => $cuda::CudaKernelArgument::from(value),
                    #[allow(unreachable_patterns)]
                    _ => {
                        // The baseline can precede tensor map bindings, which compiled kernels never use.
                        unreachable!()
                    }
                });
            }

            // SAFETY: The context owns this non-default stream for the lifetime of the frame.
            let stream = unsafe { $cuda::CudaStream::from_c_api(self.stream.cast())? };
            Ok($cuda::CudaKernelLaunch::new(stream, arguments))
        }
    };
}

impl Device {
    /// Creates the only context in the process on the first visible device.
    pub(super) fn new(words: usize) -> Self {
        const NON_BLOCKING: u32 = 1;
        assert!(words >= ELEMENTS);

        let mut device = Self {
            context: ptr::null_mut(),
            stream: ptr::null_mut(),
            address: 0,
            words,
            start: ptr::null_mut(),
            end: ptr::null_mut(),
        };

        // SAFETY: All output slots match the 64-bit driver ABI. Context creation makes it current on this thread.
        unsafe {
            assert_eq!(cuInit(0), 0);
            assert_eq!(cuCtxCreate_v2(&mut device.context, 0, 0), 0);
            assert_eq!(cuStreamCreate(&mut device.stream, NON_BLOCKING), 0);
            assert_eq!(cuMemAlloc_v2(&mut device.address, words.checked_mul(size_of::<i64>()).unwrap()), 0);
            assert_eq!(cuEventCreate(&mut device.start, 0), 0);
            assert_eq!(cuEventCreate(&mut device.end, 0), 0);
        }
        device
    }

    /// Returns the user allocation's virtual address for comparisons across processes.
    pub(super) fn address(&self) -> u64 {
        self.address
    }

    define_frame!(baseline_frame, baseline);
    define_frame!(candidate_frame, candidate);

    /// Returns the current pool identity and release threshold without changing the application's policy.
    pub(super) fn pool(&self) -> (*mut CUmemoryPool_st, u64) {
        const RELEASE_THRESHOLD: i32 = 4;
        let mut pool = ptr::null_mut();
        let mut threshold = 0u64;

        // SAFETY: Device zero has a live context. The release threshold attribute takes a pointer to a `u64`.
        unsafe {
            assert_eq!(cuDeviceGetMemPool(&mut pool, 0), 0);
            assert_eq!(cuMemPoolGetAttribute(pool, RELEASE_THRESHOLD, ptr::from_mut(&mut threshold).cast()), 0);
        }
        (pool, threshold)
    }

    /// Restores all user data and guards between synchronized batches.
    pub(super) fn write(&self, values: &[i64]) {
        assert_eq!(values.len(), self.words);

        // SAFETY: The input spans the allocation. Finish the default stream copy before using the non-blocking stream.
        unsafe {
            assert_eq!(cuMemcpyHtoD_v2(self.address, values.as_ptr().cast(), size_of_val(values)), 0);
            assert_eq!(cuStreamSynchronize(ptr::null_mut()), 0);
        }
    }

    /// Checks every word, including untouched inputs and guards around each rotating region.
    pub(super) fn check(&self, case: &str, expected: &[i64], readback: &mut [i64]) {
        assert_eq!(expected.len(), self.words);
        assert_eq!(readback.len(), self.words);

        // SAFETY: The submission stream has completed and the destination holds the entire allocation.
        unsafe {
            assert_eq!(cuMemcpyDtoH_v2(readback.as_mut_ptr().cast(), self.address, size_of_val(readback)), 0);
        }
        if let Some(index) = readback.iter().zip(expected).position(|(actual, expected)| actual != expected) {
            assert_eq!(readback[index], expected[index], "{case} at word {index}");
        }
    }

    /// Waits for all earlier submissions on this stream.
    pub(super) fn wait(&self) {
        // SAFETY: This stream and its context remain live and current.
        assert_eq!(unsafe { cuStreamSynchronize(self.stream) }, 0);
    }

    /// Returns stream, submission and synchronized wall times in microseconds per invocation.
    pub(super) fn sample(&self, count: usize, mut launch: impl FnMut() -> Result<()>) -> Result<[f64; 3]> {
        // SAFETY: Both events belong to this stream's context and are reused only after the preceding wait.
        assert_eq!(unsafe { cuEventRecord(self.start, self.stream) }, 0);
        let start = Instant::now();
        for _ in 0..count {
            launch()?;
        }
        let submission = start.elapsed();

        // SAFETY: The wait completes both events before reading the elapsed interval.
        let mut milliseconds = 0f32;
        unsafe {
            assert_eq!(cuEventRecord(self.end, self.stream), 0);
            self.wait();
            assert_eq!(cuEventElapsedTime(&mut milliseconds, self.start, self.end), 0);
        }

        let wall = start.elapsed();
        let times = [f64::from(milliseconds) * 1e3, submission.as_secs_f64() * 1e6, wall.as_secs_f64() * 1e6];
        Ok(times.map(|time| time / count as f64))
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        if !self.context.is_null() {
            // SAFETY: All borrowers have retired. Destroying the private context also releases its resources if graph
            // or launcher cleanup failed and the driver could not establish completion.
            let status = unsafe { cuCtxDestroy_v2(self.context) };
            if !std::thread::panicking() {
                assert_eq!(status, 0);
            }
        }
    }
}
