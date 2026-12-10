//! Adapts CUDA PJRT clients and XLA FFI resources for launching precompiled kernels with this crate's launcher.
//!
//! [`ClientExtension::cuda_version`] reads the CUDA runtime version of a PJRT [`Client`], and
//! [`ClientExtension::cuda_kernel_launcher`] creates a [`CudaKernelLauncher`] using a compatible system driver.
//! Artifact validation, argument packing, module caching, and CUDA driver calls remain in this crate's launcher.
//!
//! Inside an XLA FFI handler, [`FfiBufferExtension::cuda_kernel_argument`] borrows a buffer's device address and
//! [`FfiExecutionContextExtension::cuda_kernel_launch`] combines ordered arguments with the invocation's CUDA stream.
//! The resulting [`CudaKernelLaunch`] can be submitted with [`CudaKernelLauncher::launch`] and a separately supplied
//! [`CudaKernelArtifact`](crate::CudaKernelArtifact). Buffer shapes, strides, and scalar parameters must be supplied
//! explicitly when the artifact's Application Binary Interface (ABI) requires them, because a buffer argument
//! contributes only its device address.
//!
//! # Ownership and Completion
//!
//! These adapters borrow resources owned by XLA and PJRT. They neither allocate device memory nor take ownership of
//! buffers, streams, or CUDA contexts. Constructing a launch frame does not submit work, and successful submission
//! does not establish device completion. The enclosing runtime must preserve input readiness, output dependencies,
//! and resource lifetimes through completion of the enqueued work. Rust borrows alone do not enforce these
//! asynchronous obligations.
//!
//! Keep the launcher available for reuse, then call [`CudaKernelLauncher::shutdown`] while the CUDA contexts it has
//! used are still alive and its cleanup requirements can be satisfied. Launcher construction does not retain the
//! [`Client`] or bind the launcher to one device. Each launch must satisfy the launcher's current-context, stream,
//! allocation, access, and graph-capture requirements.
//!
//! # Errors
//!
//! The adapters use this crate's [`Error`] so construction and submission share the launcher's error type. Failures
//! querying PJRT or XLA metadata become [`Error::Integration`]. Invalid device pointers, unsupported stream handles,
//! and version encodings retain the errors produced by this crate's own validation. No adapter can establish that an
//! arbitrary raw address belongs to a live CUDA allocation or that an FFI context actually represents a CUDA
//! invocation.

use ryft_pjrt::Client;
use ryft_pjrt::extensions::ffi::{FfiBuffer, FfiExecutionContext};

use crate::{
    CudaDevicePointer, CudaKernelArgument, CudaKernelLaunch, CudaKernelLauncher, CudaStream, CudaVersion, Error,
};

/// CUDA launcher support for PJRT [`Client`]s.
pub trait ClientExtension {
    /// Returns the CUDA runtime [`CudaVersion`] reported by this [`Client`]'s PJRT plugin. This is not a minimum
    /// driver version or a query of the device's compute capability. The platform name must be `cuda`
    /// (case-insensitive), and its version must have the form `cuda <encoded-version>`, where CUDA encodes versions as
    /// `1000 * major + 10 * minor`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Integration`] for a non-CUDA client, failed platform queries, or an unparseable version
    /// string. Parsed values are validated by [`CudaVersion::from_encoded`], which requires a supported encoding.
    fn cuda_version(&self) -> Result<CudaVersion, Error>;

    /// Creates a [`CudaKernelLauncher`] requiring the major-version baseline of this client's CUDA runtime, following
    /// [NVIDIA's rules](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html). For
    /// example, a CUDA 13.2 runtime requires a driver supporting CUDA 13.0 for this launcher's API. Artifacts using
    /// newer PTX or driver features may still fail during loading or execution, and their driver errors are preserved.
    ///
    /// Loads the system CUDA driver and creates an empty module cache with the launcher's default limits. The launcher
    /// does not retain the client or select a device, because CUDA contexts and streams are supplied at launch time.
    /// Reuse the launcher across invocations and shut it down before destroying contexts whose modules it caches.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::cuda_version`] and [`CudaKernelLauncher::new`], including an unavailable or
    /// incompatible driver. No kernel is compiled, loaded, or submitted by this function.
    fn cuda_kernel_launcher(&self) -> Result<CudaKernelLauncher, Error>;
}

impl ClientExtension for Client<'_> {
    fn cuda_version(&self) -> Result<CudaVersion, Error> {
        let platform_name = self
            .platform_name()
            .map_err(|error| Error::integration(format!("failed to query the PJRT client platform name: {error}")))?;

        // Reject other platforms before interpreting their unrelated version metadata as a CUDA runtime version.
        if !platform_name.eq_ignore_ascii_case("cuda") {
            return Err(Error::integration(format!(
                "CUDA kernel launchers require a CUDA PJRT client, but the provided client uses platform \
                 `{platform_name}`",
            )));
        }

        let platform_version = self.platform_version().map_err(|error| {
            Error::integration(format!("failed to query the PJRT client platform version: {error}"))
        })?;

        // The plugin reports CUDA's integer encoding, and the launcher owns its supported version validation.
        let encoded_version = platform_version
            .strip_prefix("cuda ")
            .and_then(|version| version.parse::<u32>().ok())
            .ok_or_else(|| {
                Error::integration(format!(
                    "invalid CUDA PJRT platform version `{platform_version}`; expected `cuda <encoded-version>`",
                ))
            })?;

        CudaVersion::from_encoded(encoded_version)
    }

    #[inline]
    fn cuda_kernel_launcher(&self) -> Result<CudaKernelLauncher, Error> {
        let version = CudaVersion::from_encoded(self.cuda_version()?.major() * 1000)?;
        CudaKernelLauncher::new(version)
    }
}

/// CUDA launch arguments for XLA [`FfiBuffer`]s.
pub trait FfiBufferExtension<'o> {
    /// Creates a [`CudaKernelArgument::DevicePointer`] borrowing this [`FfiBuffer`]'s device address. Does not copy
    /// data, extend the allocation's lifetime, or add shape or stride arguments.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when the buffer has a null address, including an empty buffer.
    ///
    /// # Safety
    ///
    /// The buffer must belong to a CUDA XLA FFI invocation. Its device allocation must remain live for `'o` and through
    /// completion of every enqueued kernel that accesses it. The caller must satisfy the memory access, aliasing,
    /// Application Binary Interface (ABI), and ordering requirements of [`CudaKernelLauncher::launch`].
    ///
    /// This function exposes XLA's raw device address to the launcher for interoperability. It is unsafe because
    /// the FFI buffer does not encode the CUDA allocation's ownership or asynchronous lifetime in its Rust type.
    unsafe fn cuda_kernel_argument(&self) -> Result<CudaKernelArgument<'o>, Error>;
}

impl<'o> FfiBufferExtension<'o> for FfiBuffer<'o> {
    #[inline]
    unsafe fn cuda_kernel_argument(&self) -> Result<CudaKernelArgument<'o>, Error> {
        // SAFETY: The caller guarantees that the address belongs to a live CUDA allocation for `'o`. The pointer is
        // wrapped without copying or retaining the allocation, which the runtime owns.
        let pointer = unsafe { CudaDevicePointer::from_c_api(self.data()) }?;
        Ok(CudaKernelArgument::DevicePointer(pointer))
    }
}

/// CUDA launch frames for XLA [`FfiExecutionContext`]s.
pub trait FfiExecutionContextExtension<'o> {
    /// Creates a [`CudaKernelLaunch`] borrowing this [`FfiExecutionContext`]'s CUDA stream. The frame owns the ordered
    /// argument list and scalar values, while device addresses and the stream remain borrowed. This function only
    /// constructs the frame. The launcher validates it against the artifact at submission.
    ///
    /// # Parameters
    ///
    ///   - `arguments`: Flattened [`CudaKernelArgument`]s in the order required by the artifact's Application Binary
    ///     Interface (ABI). Include explicit scalar, shape, or stride arguments where required. Device pointers must
    ///     satisfy their allocation and access contracts.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Integration`] if stream discovery fails and [`Error::InvalidArgument`] for a null or
    /// unsupported default stream handle.
    ///
    /// # Safety
    ///
    /// This context must belong to a CUDA XLA FFI invocation. Its stream, owning CUDA context, and referenced
    /// allocations must remain live for `'o` and through completion of the enqueued work. The owning CUDA context
    /// must be current when required by [`CudaKernelLauncher::launch`], and the caller must satisfy that function's
    /// access, ordering, and graph capture requirements.
    ///
    /// This function exposes the runtime-owned raw stream to the launcher for interoperability. It is unsafe because
    /// the FFI handle does not prove that it is a CUDA stream or retain the external resources until GPU completion.
    unsafe fn cuda_kernel_launch<A: Into<Box<[CudaKernelArgument<'o>]>>>(
        &self,
        arguments: A,
    ) -> Result<CudaKernelLaunch<'o>, Error>;
}

impl<'o> FfiExecutionContextExtension<'o> for FfiExecutionContext<'o> {
    #[inline]
    unsafe fn cuda_kernel_launch<A: Into<Box<[CudaKernelArgument<'o>]>>>(
        &self,
        arguments: A,
    ) -> Result<CudaKernelLaunch<'o>, Error> {
        // Use the invocation's stream so submission participates in the runtime's existing dependency ordering.
        let stream = self
            .stream()
            .map_err(|error| Error::integration(format!("failed to get the XLA FFI CUDA stream: {error}")))?;

        // SAFETY: The caller guarantees that this context belongs to a CUDA invocation whose stream outlives `'o`.
        // Null and default handles are rejected without taking ownership of the stream or its CUDA context.
        let stream = unsafe { CudaStream::from_c_api(stream) }?;
        Ok(CudaKernelLaunch::new(stream, arguments))
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::ffi::c_void;

    use pretty_assertions::assert_eq;
    use ryft_pjrt::extensions::ffi::{
        FfiCallFrame, XLA_FFI_Api, XLA_FFI_Buffer, XLA_FFI_CallFrame, XLA_FFI_DataType_S32, XLA_FFI_Error,
        XLA_FFI_Stream_Get_Args,
    };
    use ryft_pjrt::{ClientOptions, CpuClientOptions, load_cpu_plugin};

    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    use ryft_pjrt::{GpuClientOptions, GpuMemoryAllocator};

    use crate::{CudaKernelParameterType, CudaScalarValue};

    use super::*;

    /// Returns a CPU client, which every adapter must reject as a source of CUDA launchers.
    fn cpu_client() -> Client<'static> {
        load_cpu_plugin().unwrap().client(ClientOptions::CPU(CpuClientOptions::default())).unwrap()
    }

    /// Opens only the CUDA major selected for device testing, and propagates a selected plugin's failures.
    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    fn cuda_client() -> Result<Option<(u32, Client<'static>)>, ryft_pjrt::Error> {
        let (major, plugin) = match std::env::var("RYFT_TEST_EXECUTION_PLATFORM").as_deref() {
            #[cfg(feature = "cuda-12")]
            Ok("cuda-12") => (12, ryft_pjrt::load_cuda_12_plugin()?),
            #[cfg(feature = "cuda-13")]
            Ok("cuda-13") => (13, ryft_pjrt::load_cuda_13_plugin()?),
            #[cfg(not(feature = "cuda-12"))]
            Ok("cuda-12") => {
                return Err(ryft_pjrt::Error::invalid_argument("CUDA 12 tests require the cuda-12 feature"));
            }
            #[cfg(not(feature = "cuda-13"))]
            Ok("cuda-13") => {
                return Err(ryft_pjrt::Error::invalid_argument("CUDA 13 tests require the cuda-13 feature"));
            }
            _ => return Ok(None),
        };
        let options = ClientOptions::GPU(GpuClientOptions {
            allocator: GpuMemoryAllocator::CudaAsync { memory_fraction_to_preallocate: None },
            ..Default::default()
        });
        Ok(Some((major, plugin.client(options)?)))
    }

    /// Returns a synthetic call frame that carries `api` and an execution context that points to `stream`, which
    /// [`stream_get`] reads. The frame borrows both without tracking their lifetimes.
    fn call_frame(api: &XLA_FFI_Api, stream: &Cell<*mut c_void>) -> XLA_FFI_CallFrame {
        // All C fields are integers or pointers, so zero initialization is valid.
        let mut frame: XLA_FFI_CallFrame = unsafe { std::mem::zeroed() };
        frame.struct_size = size_of::<XLA_FFI_CallFrame>();
        frame.api = api;
        frame.context = stream.as_ptr().cast();
        frame
    }

    /// Reads the synthetic stream handle stored behind a test execution context.
    unsafe extern "C" fn stream_get(arguments: *mut XLA_FFI_Stream_Get_Args) -> *mut XLA_FFI_Error {
        // SAFETY: The caller passes valid arguments, and only this callback reads the synthetic context, which points
        // to a live local stream handle variable.
        let arguments = unsafe { &mut *arguments };
        arguments.stream = unsafe { *arguments.context.cast::<*mut c_void>() };
        std::ptr::null_mut()
    }

    #[test]
    fn test_client_extension_cuda_version() -> Result<(), ryft_pjrt::Error> {
        assert!(matches!(
            cpu_client().cuda_version(),
            Err(Error::Integration { message, .. })
                if message == "CUDA kernel launchers require a CUDA PJRT client, but the provided client uses \
                               platform `cpu`",
        ));
        #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
        if let Some((major, client)) = cuda_client()? {
            let version = client.cuda_version().unwrap();
            assert_eq!(version.major(), major);
            assert_eq!(client.platform_version().unwrap(), format!("cuda {}", version.encoded()));
        }
        Ok(())
    }

    #[test]
    fn test_client_extension_cuda_kernel_launcher() -> Result<(), ryft_pjrt::Error> {
        assert!(matches!(
            cpu_client().cuda_kernel_launcher(),
            Err(Error::Integration { message, .. })
                if message == "CUDA kernel launchers require a CUDA PJRT client, but the provided client uses \
                               platform `cpu`",
        ));
        #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
        if let Some((_, client)) = cuda_client()? {
            let mut launcher = client.cuda_kernel_launcher().unwrap();
            assert_eq!(launcher.cuda_version().encoded(), client.cuda_version().unwrap().major() * 1000);
            // No work has been submitted, and the client still owns any external CUDA contexts.
            assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        }
        Ok(())
    }

    #[test]
    fn test_ffi_buffer_extension_cuda_kernel_argument() {
        // This descriptor exercises address adaptation only. No device pointer is dereferenced or submitted to CUDA.
        let mut raw_buffer = XLA_FFI_Buffer {
            struct_size: size_of::<XLA_FFI_Buffer>(),
            extension_start: std::ptr::null_mut(),
            data_type: XLA_FFI_DataType_S32,
            data: 0x1234usize as *mut c_void,
            rank: 0,
            dimensions: std::ptr::null(),
        };
        let buffer = unsafe { FfiBuffer::from_c_api(&raw_buffer) }.unwrap();
        assert_eq!(
            unsafe { buffer.cuda_kernel_argument() },
            Ok(CudaKernelArgument::DevicePointer(unsafe { CudaDevicePointer::from_c_api(raw_buffer.data).unwrap() })),
        );
        assert_eq!(unsafe { buffer.cuda_kernel_argument() }.unwrap().r#type(), CudaKernelParameterType::DevicePointer);

        // An FFI descriptor can carry a null address, but the launch ABI requires non-null pointer arguments.
        raw_buffer.data = std::ptr::null_mut();
        let buffer = unsafe { FfiBuffer::from_c_api(&raw_buffer) }.unwrap();
        assert!(matches!(
            unsafe { buffer.cuda_kernel_argument() },
            Err(Error::InvalidArgument { message, .. }) if message == "CUDA kernel device pointer is a null pointer",
        ));
    }

    #[test]
    fn test_ffi_execution_context_extension_cuda_kernel_launch() {
        // A synthetic API table implements only stream discovery. All C fields are integers, pointers, or optional
        // function pointers, so zero initialization is valid.
        let mut table: XLA_FFI_Api = unsafe { std::mem::zeroed() };
        table.struct_size = size_of::<XLA_FFI_Api>();
        table.XLA_FFI_Stream_Get = Some(stream_get);

        // The callback reads this local handle through the execution context, and these frames are never submitted
        // to a CUDA driver.
        let stream = Cell::new(0x40usize as *mut c_void);
        let mut raw = call_frame(&table, &stream);
        let frame = unsafe { FfiCallFrame::from_c_api(&mut raw) }.unwrap();
        let context = frame.context().unwrap();
        let arguments = [
            CudaKernelArgument::Scalar(CudaScalarValue::U32(42)),
            CudaKernelArgument::Scalar(CudaScalarValue::I64(-7)),
        ];
        assert_eq!(context.stream(), Ok(stream.get()));
        assert_eq!(unsafe { context.cuda_kernel_launch(arguments) }.unwrap().arguments(), &arguments);
        assert_eq!(unsafe { context.cuda_kernel_launch([]) }.unwrap().arguments(), &[]);

        // Invalid stream handles must fail during adaptation before a frame could reach the launcher.
        stream.set(std::ptr::null_mut());
        assert_eq!(context.stream(), Ok(stream.get()));
        assert!(matches!(
            unsafe { context.cuda_kernel_launch(arguments) },
            Err(Error::InvalidArgument { message, .. }) if message == "CUDA stream handle is a null pointer",
        ));
        for default_stream in [1usize, 2] {
            stream.set(default_stream as *mut c_void);
            assert_eq!(context.stream(), Ok(stream.get()));
            assert!(matches!(
                unsafe { context.cuda_kernel_launch(arguments) },
                Err(Error::InvalidArgument { message, .. }) if message == "CUDA default stream handles are unsupported",
            ));
        }

        // A missing FFI entry point remains an integration error instead of being mistaken for a null stream.
        let missing = XLA_FFI_Api { XLA_FFI_Stream_Get: None, ..table };
        let mut raw = call_frame(&missing, &stream);
        let frame = unsafe { FfiCallFrame::from_c_api(&mut raw) }.unwrap();
        let context = frame.context().unwrap();
        assert!(matches!(
            unsafe { context.cuda_kernel_launch(arguments) },
            Err(Error::Integration { message, .. })
                if message == format!(
                    "failed to get the XLA FFI CUDA stream: \
                     `XLA_FFI_Stream_Get` is not implemented in the loaded XLA FFI API (version {})",
                    frame.api().unwrap().version(),
                ),
        ));
    }
}
