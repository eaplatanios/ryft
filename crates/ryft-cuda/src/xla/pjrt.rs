//! Adapts CUDA PJRT clients, devices, and XLA FFI resources for launching precompiled kernels with
//! [`CudaKernelLauncher`].
//!
//! [`ClientExtension::cuda_version`] reads the CUDA runtime [`CudaVersion`] of a PJRT [`Client`],
//! [`ClientExtension::cuda_kernel_launcher`] and [`ClientExtension::cuda_kernel_launcher_with_cache_limits`] create a
//! [`CudaKernelLauncher`] using a compatible system driver, and [`DeviceExtension::cuda_compute_capability`] parses the
//! [`CudaComputeCapability`] reported by a PJRT [`Device`]. Artifact validation, argument packing, module caching, and
//! CUDA driver calls remain in [`CudaKernelLauncher`].
//!
//! Inside an XLA FFI handler, [`FfiBufferExtension::cuda_kernel_argument`] borrows a buffer's device address and
//! [`FfiExecutionContextExtension::cuda_kernel_launch`] combines ordered arguments with the invocation's CUDA stream.
//! The resulting [`CudaKernelLaunch`] can be submitted with [`CudaKernelLauncher::launch`] and a separately supplied
//! [`CudaKernelArtifact`](crate::CudaKernelArtifact). Buffer shapes, strides, and scalar parameters must be supplied
//! explicitly when the artifact's ABI requires them, because a buffer argument contributes only its device address.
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
//! [`Client`] or bind the launcher to one device. Each launch must satisfy the launcher's current context, stream,
//! allocation, access, and graph capture requirements.
//!
//! # Errors
//!
//! The adapters use this crate's [`Error`] so construction and submission share the launcher's error type. Failures
//! querying PJRT or XLA metadata become [`Error::Integration`], while non-CUDA clients, devices without CUDA
//! capability attributes, invalid device pointers, unsupported stream handles, and unsupported version encodings
//! produce [`Error::InvalidArgument`]. No adapter can establish that an arbitrary raw address belongs to a live CUDA
//! allocation or that an FFI context actually represents a CUDA invocation.

use std::str::FromStr;

use ryft_pjrt::extensions::ffi::{FfiBuffer, FfiBufferType, FfiExecutionContext};
use ryft_pjrt::{Client, Device, Error as PjrtError, Value as PjrtValue};

use crate::{
    CudaComputeCapability, CudaDevicePointer, CudaKernelArgument, CudaKernelCacheLimits, CudaKernelLaunch,
    CudaKernelLauncher, CudaStream, CudaVersion, Error,
};

/// CUDA version and launcher support for PJRT [`Client`]s.
pub trait ClientExtension {
    /// Returns the CUDA runtime [`CudaVersion`] reported by this [`Client`]'s PJRT plugin. This is neither a minimum
    /// driver version nor a query of any device's compute capability. The platform name must match `cuda` ignoring
    /// ASCII case, and its version string must match `cuda <encoded-version>` ignoring leading and trailing whitespace
    /// and ASCII case on the `cuda` prefix, where CUDA encodes versions as `1000 * major + 10 * minor`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] for a non-CUDA client or an unsupported encoded version and
    /// [`Error::Integration`] for failed platform queries or an unparseable platform version string.
    fn cuda_version(&self) -> Result<CudaVersion, Error>;

    /// Creates a [`CudaKernelLauncher`] with default module cache limits requiring the major version baseline of this
    /// client's CUDA runtime, following [NVIDIA's minor version compatibility
    /// rules](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html). For example, a CUDA
    /// 13.2 runtime requires a driver supporting at least CUDA 13.0 for this launcher's API. Artifacts using newer PTX
    /// or driver features may still fail during loading or execution, and their driver errors are preserved.
    ///
    /// Loads the system CUDA driver and creates an empty module cache with [`CudaKernelCacheLimits::default`]. The
    /// launcher does not retain the client or select a device, because CUDA contexts and streams are supplied at launch
    /// time. Reuse the launcher across invocations and shut it down before destroying contexts whose modules it caches.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::cuda_version`] and [`CudaKernelLauncher::new`], including an unavailable or
    /// incompatible driver. No kernel is compiled, loaded, or submitted by this function.
    fn cuda_kernel_launcher(&self) -> Result<CudaKernelLauncher, Error>;

    /// Creates a [`CudaKernelLauncher`] with explicit per-context and device module cache `limits`, requiring the major
    /// version baseline of this client's CUDA runtime as described on [`Self::cuda_kernel_launcher`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::cuda_version`] and [`CudaKernelLauncher::with_cache_limits`], including an
    /// unavailable or incompatible driver.
    fn cuda_kernel_launcher_with_cache_limits(
        &self,
        limits: CudaKernelCacheLimits,
    ) -> Result<CudaKernelLauncher, Error>;
}

impl ClientExtension for Client<'_> {
    fn cuda_version(&self) -> Result<CudaVersion, Error> {
        let platform_name = self
            .platform_name()
            .map_err(|error| Error::integration(format!("failed to query the PJRT client platform name: {error}")))?;

        // Reject other platforms before querying or interpreting unrelated version metadata as a CUDA runtime version.
        if !platform_name.eq_ignore_ascii_case("cuda") {
            return Err(Error::invalid_argument(format!(
                "CUDA version queries require a CUDA PJRT client, but the provided client uses platform \
                 `{platform_name}`",
            )));
        }

        let platform_version = self.platform_version().map_err(|error| {
            Error::integration(format!("failed to query the PJRT client platform version: {error}"))
        })?;
        parse_cuda_version(&platform_name, &platform_version)
    }

    #[inline]
    fn cuda_kernel_launcher(&self) -> Result<CudaKernelLauncher, Error> {
        self.cuda_kernel_launcher_with_cache_limits(CudaKernelCacheLimits::default())
    }

    #[inline]
    fn cuda_kernel_launcher_with_cache_limits(
        &self,
        limits: CudaKernelCacheLimits,
    ) -> Result<CudaKernelLauncher, Error> {
        let version = CudaVersion::new(self.cuda_version()?.major(), 0)?;
        CudaKernelLauncher::with_cache_limits(version, limits)
    }
}

/// CUDA architecture queries for PJRT [`Device`]s.
pub trait DeviceExtension {
    /// Returns the [`CudaComputeCapability`] reported by this [`Device`]'s `compute_capability` PJRT attribute.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when the device does not report a `compute_capability` attribute or when its
    /// `<major>.<minor>` string is invalid, and [`Error::Integration`] when querying PJRT device attributes fails or
    /// returns a non-string attribute value.
    fn cuda_compute_capability(&self) -> Result<CudaComputeCapability, Error>;
}

impl DeviceExtension for Device<'_> {
    fn cuda_compute_capability(&self) -> Result<CudaComputeCapability, Error> {
        let attribute = match self.attribute("compute_capability") {
            Ok(value) => Some(value),
            Err(PjrtError::NotFound { .. }) => None,
            Err(error) => {
                return Err(Error::integration(format!(
                    "failed to query the PJRT device `compute_capability` attribute: {error}",
                )));
            }
        };
        parse_cuda_compute_capability(attribute)
    }
}

/// CUDA launch arguments for XLA [`FfiBuffer`]s.
pub trait FfiBufferExtension<'o> {
    /// Creates a [`CudaKernelArgument::DevicePointer`] borrowing this [`FfiBuffer`]'s device address. Does not copy
    /// data, extend the allocation's lifetime, or add shape or stride arguments.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when the buffer has an [`FfiBufferType::Invalid`] or [`FfiBufferType::Token`]
    /// element type, an invalid or zero element count, or a null device address.
    ///
    /// # Safety
    ///
    /// The buffer must belong to a CUDA XLA FFI invocation. Its device allocation must remain live for `'o` and through
    /// completion of every enqueued kernel that accesses it. The caller must satisfy the memory access, aliasing, ABI,
    /// and ordering requirements of [`CudaKernelLauncher::launch`].
    ///
    /// This function exposes XLA's raw device address as a [`CudaKernelArgument`] for interoperability with
    /// [`CudaKernelLauncher`]. It is unsafe because the FFI buffer does not encode the CUDA allocation's ownership or
    /// asynchronous lifetime in its Rust type.
    unsafe fn cuda_kernel_argument(&self) -> Result<CudaKernelArgument<'o>, Error>;
}

impl<'o> FfiBufferExtension<'o> for FfiBuffer<'o> {
    #[inline]
    unsafe fn cuda_kernel_argument(&self) -> Result<CudaKernelArgument<'o>, Error> {
        if matches!(self.element_type(), FfiBufferType::Invalid | FfiBufferType::Token) {
            return Err(Error::invalid_argument(format!(
                "CUDA kernel pointer arguments do not support `{}` FFI buffers",
                self.element_type(),
            )));
        }
        let count = self.element_count().map_err(|error| Error::invalid_argument(error.to_string()))?;
        if count == 0 {
            return Err(Error::invalid_argument("CUDA kernel pointer arguments require non-empty FFI buffers"));
        }
        // SAFETY: The caller guarantees that the address belongs to a live CUDA allocation for `'o`, so we wrap the
        // pointer without copying or retaining the allocation owned by the runtime.
        let pointer = unsafe { CudaDevicePointer::from_c_api(self.data()) }?;
        Ok(CudaKernelArgument::DevicePointer(pointer))
    }
}

/// CUDA launch frames for XLA [`FfiExecutionContext`]s.
pub trait FfiExecutionContextExtension<'o> {
    /// Creates a [`CudaKernelLaunch`] borrowing this [`FfiExecutionContext`]'s CUDA stream. The frame owns the ordered
    /// argument list and scalar values, while device addresses and the stream remain borrowed. This function only
    /// constructs the frame, and [`CudaKernelLauncher::launch`] validates it against the artifact at submission.
    ///
    /// # Parameters
    ///
    ///   - `arguments`: Flattened [`CudaKernelArgument`]s in the order required by the artifact's ABI. Include explicit
    ///     scalar, shape, or stride arguments where required. Device pointers must satisfy their allocation and access
    ///     contracts.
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
    /// This function exposes the raw stream owned by the runtime inside a [`CudaKernelLaunch`] for interoperability
    /// with [`CudaKernelLauncher`]. It is unsafe because the FFI handle neither proves that it is a CUDA stream nor
    /// retains the external resources until GPU completion.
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

/// Parses and validates a PJRT `platform_name` and `platform_version` pair as a [`CudaVersion`].
pub(super) fn parse_cuda_version(platform_name: &str, platform_version: &str) -> Result<CudaVersion, Error> {
    if !platform_name.eq_ignore_ascii_case("cuda") {
        return Err(Error::invalid_argument(format!(
            "CUDA version queries require a CUDA PJRT client, but the provided client uses platform `{platform_name}`",
        )));
    }
    let trimmed = platform_version.trim();
    let digits = trimmed
        .get(..5)
        .filter(|prefix| prefix.eq_ignore_ascii_case("cuda "))
        .map(|_| &trimmed[5..])
        .filter(|version| {
            !version.is_empty()
                && !(version.len() > 1 && version.starts_with('0'))
                && version.bytes().all(|byte| byte.is_ascii_digit())
        })
        .ok_or_else(|| {
            Error::integration(format!(
                "invalid CUDA PJRT platform version `{platform_version}`, expected `cuda <encoded-version>`",
            ))
        })?;
    let encoded_version = digits.parse::<u32>().map_err(|_| {
        Error::invalid_argument("the encoded CUDA version cannot be represented by the CUDA Driver API")
    })?;
    CudaVersion::from_encoded(encoded_version)
}

/// Parses a PJRT device `compute_capability` attribute value into a [`CudaComputeCapability`].
fn parse_cuda_compute_capability(attribute: Option<&PjrtValue>) -> Result<CudaComputeCapability, Error> {
    match attribute {
        Some(PjrtValue::String(capability)) => CudaComputeCapability::from_str(capability),
        Some(value) => Err(Error::integration(format!(
            "invalid PJRT device `compute_capability` attribute {value}, expected a `<major>.<minor>` string",
        ))),
        None => Err(Error::invalid_argument("PJRT device does not report a CUDA `compute_capability` attribute")),
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::ffi::c_void;
    use std::{mem, ptr};

    use pretty_assertions::assert_eq;
    use ryft_pjrt::extensions::ffi::{
        FfiCallFrame, XLA_FFI_Api, XLA_FFI_Buffer, XLA_FFI_CallFrame, XLA_FFI_DataType_INVALID, XLA_FFI_DataType_S32,
        XLA_FFI_DataType_TOKEN, XLA_FFI_Error, XLA_FFI_Stream_Get_Args,
    };
    use ryft_xla::Platform;

    #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
    use crate::xla::tests::cuda_client;
    use crate::{CudaKernelParameterType, CudaScalarValue};

    use super::*;

    /// Returns a shared CPU PJRT client, which every CUDA adapter must reject.
    fn cpu_client() -> &'static Client<'static> {
        Platform::Cpu.client(None).unwrap()
    }

    /// Returns a synthetic call frame carrying `api` and an execution context pointing to `stream`, which
    /// [`stream_get`] reads without taking ownership.
    fn call_frame(api: &XLA_FFI_Api, stream: &Cell<*mut c_void>) -> XLA_FFI_CallFrame {
        // SAFETY: All C fields are integers or pointers, so zero initialization is valid.
        let mut frame: XLA_FFI_CallFrame = unsafe { mem::zeroed() };
        frame.struct_size = size_of::<XLA_FFI_CallFrame>();
        frame.api = api;
        frame.context = stream.as_ptr().cast();
        frame
    }

    /// Reads the synthetic stream handle stored behind a test execution context.
    unsafe extern "C" fn stream_get(arguments: *mut XLA_FFI_Stream_Get_Args) -> *mut XLA_FFI_Error {
        // SAFETY: The caller passes valid arguments, and only this callback reads the synthetic context, which points
        // to a live local stream handle cell.
        let arguments = unsafe { &mut *arguments };
        // SAFETY: `call_frame` initialized `context` with `stream.as_ptr().cast()`, which outlives the callback.
        arguments.stream = unsafe { *arguments.context.cast::<*mut c_void>() };
        ptr::null_mut()
    }

    #[test]
    fn test_client_extension_cuda_version() -> Result<(), PjrtError> {
        assert!(matches!(
            cpu_client().cuda_version(),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA version queries require a CUDA PJRT client, but the provided client uses \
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
    fn test_client_extension_cuda_kernel_launcher() -> Result<(), PjrtError> {
        assert!(matches!(
            cpu_client().cuda_kernel_launcher(),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA version queries require a CUDA PJRT client, but the provided client uses \
                               platform `cpu`",
        ));
        #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
        if let Some((major, client)) = cuda_client()? {
            let mut launcher = client.cuda_kernel_launcher().unwrap();
            assert_eq!(launcher.cuda_version(), CudaVersion::new(major, 0).unwrap());
            // SAFETY: No modules were preloaded or launched into this fresh launcher.
            assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        }
        Ok(())
    }

    #[test]
    fn test_client_extension_cuda_kernel_launcher_with_cache_limits() -> Result<(), PjrtError> {
        let limits = CudaKernelCacheLimits::new(4, 1024).unwrap();
        assert!(matches!(
            cpu_client().cuda_kernel_launcher_with_cache_limits(limits),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA version queries require a CUDA PJRT client, but the provided client uses \
                               platform `cpu`",
        ));
        #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
        if let Some((major, client)) = cuda_client()? {
            let mut launcher = client.cuda_kernel_launcher_with_cache_limits(limits).unwrap();
            assert_eq!(launcher.cuda_version(), CudaVersion::new(major, 0).unwrap());
            // SAFETY: No modules were preloaded or launched into this fresh launcher.
            assert_eq!(unsafe { launcher.shutdown() }, Ok(()));
        }
        Ok(())
    }

    #[test]
    fn test_device_extension_cuda_compute_capability() -> Result<(), PjrtError> {
        let cpu_device = cpu_client().addressable_devices()?.remove(0);
        assert!(matches!(
            cpu_device.cuda_compute_capability(),
            Err(Error::InvalidArgument { message, .. })
                if message == "PJRT device does not report a CUDA `compute_capability` attribute",
        ));
        #[cfg(any(feature = "cuda-12", feature = "cuda-13"))]
        if let Some((_, client)) = cuda_client()? {
            let device = client.addressable_devices()?.remove(0);
            let capability = device.cuda_compute_capability().unwrap();
            assert!(capability.major() >= 8);
            assert_eq!(device.attribute("compute_capability")?, &PjrtValue::String(capability.to_string()));
        }
        Ok(())
    }

    #[test]
    fn test_ffi_buffer_extension_cuda_kernel_argument() {
        // This descriptor exercises address adaptation only, without dereferencing or submitting the pointer to CUDA.
        let mut raw_buffer = XLA_FFI_Buffer {
            struct_size: size_of::<XLA_FFI_Buffer>(),
            extension_start: ptr::null_mut(),
            data_type: XLA_FFI_DataType_S32,
            data: ptr::without_provenance_mut(0x1234),
            rank: 0,
            dimensions: ptr::null(),
        };
        // SAFETY: `raw_buffer` is a valid stack descriptor whose `dimensions` pointer is null only while `rank == 0`.
        let buffer = unsafe { FfiBuffer::from_c_api(&raw_buffer) }.unwrap();
        // SAFETY: The sentinel address is only inspected as a handle value and never dereferenced on host or device.
        assert_eq!(
            unsafe { buffer.cuda_kernel_argument() },
            Ok(CudaKernelArgument::DevicePointer(unsafe { CudaDevicePointer::from_c_api(raw_buffer.data).unwrap() })),
        );
        // SAFETY: As above, the sentinel address is never dereferenced.
        assert_eq!(unsafe { buffer.cuda_kernel_argument() }.unwrap().r#type(), CudaKernelParameterType::DevicePointer);

        // An FFI descriptor can carry a null address, whereas the launch ABI requires non-null pointer arguments.
        raw_buffer.data = ptr::null_mut();
        // SAFETY: `raw_buffer` remains a valid rank-0 descriptor.
        let buffer = unsafe { FfiBuffer::from_c_api(&raw_buffer) }.unwrap();
        // SAFETY: Null pointer rejection happens before constructing a `CudaDevicePointer`.
        assert!(matches!(
            unsafe { buffer.cuda_kernel_argument() },
            Err(Error::InvalidArgument { message, .. }) if message == "CUDA kernel device pointer is a null pointer",
        ));

        // FFI buffers with invalid or token element types, zero elements, or negative extents are rejected even with a
        // non-null sentinel pointer.
        raw_buffer.data = ptr::without_provenance_mut(0x1234);
        for (data_type, expected_name) in [(XLA_FFI_DataType_INVALID, "invalid"), (XLA_FFI_DataType_TOKEN, "token")] {
            raw_buffer.data_type = data_type;
            // SAFETY: `raw_buffer` remains a valid rank-0 descriptor.
            let buffer = unsafe { FfiBuffer::from_c_api(&raw_buffer) }.unwrap();
            // SAFETY: Invalid/token element types are rejected before constructing a `CudaDevicePointer`.
            assert!(matches!(
                unsafe { buffer.cuda_kernel_argument() },
                Err(Error::InvalidArgument { message, .. })
                    if message == format!("CUDA kernel pointer arguments do not support `{expected_name}` FFI buffers"),
            ));
        }
        raw_buffer.data_type = XLA_FFI_DataType_S32;
        let zero_dimensions = [0i64];
        raw_buffer.rank = 1;
        raw_buffer.dimensions = zero_dimensions.as_ptr();
        // SAFETY: `zero_dimensions` outlives `buffer` and has length `raw_buffer.rank`.
        let buffer = unsafe { FfiBuffer::from_c_api(&raw_buffer) }.unwrap();
        // SAFETY: Zero-element buffers are rejected before constructing a `CudaDevicePointer`.
        assert!(matches!(
            unsafe { buffer.cuda_kernel_argument() },
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA kernel pointer arguments require non-empty FFI buffers",
        ));
        let negative_dimensions = [-1i64];
        raw_buffer.dimensions = negative_dimensions.as_ptr();
        // SAFETY: `negative_dimensions` outlives `buffer` and has length `raw_buffer.rank`.
        let buffer = unsafe { FfiBuffer::from_c_api(&raw_buffer) }.unwrap();
        // SAFETY: Negative extents are rejected before constructing a `CudaDevicePointer`.
        assert!(matches!(
            unsafe { buffer.cuda_kernel_argument() },
            Err(Error::InvalidArgument { message, .. }) if message == "invalid XLA FFI buffer extent -1",
        ));
    }

    #[test]
    fn test_ffi_execution_context_extension_cuda_kernel_launch() {
        // SAFETY: A synthetic API table implements only stream discovery. All C fields are integers, pointers, or
        // optional function pointers, so zero initialization is valid.
        let mut table: XLA_FFI_Api = unsafe { mem::zeroed() };
        table.struct_size = size_of::<XLA_FFI_Api>();
        table.XLA_FFI_Stream_Get = Some(stream_get);

        // The callback reads this local handle through the execution context without submitting to a CUDA driver.
        let raw_stream = ptr::without_provenance_mut(0x40);
        let stream = Cell::new(raw_stream);
        let mut raw = call_frame(&table, &stream);
        // SAFETY: `raw` references `table` and `stream`, both of which outlive `frame`.
        let frame = unsafe { FfiCallFrame::from_c_api(&mut raw) }.unwrap();
        let context = frame.context().unwrap();
        let arguments = [
            CudaKernelArgument::Scalar(CudaScalarValue::U32(42)),
            CudaKernelArgument::Scalar(CudaScalarValue::I64(-7)),
        ];
        assert_eq!(context.stream(), Ok(raw_stream));
        // SAFETY: The sentinel stream handle is only wrapped and compared, never submitted to a CUDA driver.
        let launch = unsafe { context.cuda_kernel_launch(arguments) }.unwrap();
        // SAFETY: As above, `raw_stream` is a non-null, non-default sentinel handle inspected only on the host.
        assert_eq!(launch.stream(), unsafe { CudaStream::from_c_api(raw_stream) }.unwrap());
        assert_eq!(launch.arguments(), &arguments);
        // SAFETY: As above, `raw_stream` is never submitted to a CUDA driver.
        assert_eq!(unsafe { context.cuda_kernel_launch([]) }.unwrap().arguments(), &[]);

        // Invalid stream handles must fail during adaptation before a frame can reach the launcher.
        stream.set(ptr::null_mut());
        // SAFETY: Null stream handles are rejected before constructing a `CudaStream`.
        assert!(matches!(
            unsafe { context.cuda_kernel_launch(arguments) },
            Err(Error::InvalidArgument { message, .. }) if message == "CUDA stream handle is a null pointer",
        ));
        for default_stream in [1usize, 2] {
            stream.set(ptr::without_provenance_mut(default_stream));
            // SAFETY: Default stream sentinels are rejected before constructing a `CudaStream`.
            assert!(matches!(
                unsafe { context.cuda_kernel_launch(arguments) },
                Err(Error::InvalidArgument { message, .. }) if message == "CUDA default stream handles are unsupported",
            ));
        }

        // A missing FFI entry point remains an integration error rather than being mistaken for a null stream.
        let missing = XLA_FFI_Api { XLA_FFI_Stream_Get: None, ..table };
        let mut raw = call_frame(&missing, &stream);
        // SAFETY: `raw` references `missing` and `stream`, both of which outlive `frame`.
        let frame = unsafe { FfiCallFrame::from_c_api(&mut raw) }.unwrap();
        let context = frame.context().unwrap();
        // SAFETY: Missing `XLA_FFI_Stream_Get` is rejected before constructing a `CudaStream`.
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

    #[test]
    fn test_parse_cuda_version() {
        assert_eq!(parse_cuda_version("cuda", "cuda 12000"), Ok(CudaVersion::CUDA_12_0));
        assert_eq!(parse_cuda_version("CUDA", "CUDA 12090"), Ok(CudaVersion::new(12, 9).unwrap()));
        assert_eq!(parse_cuda_version("Cuda", "  cUdA 13040\n"), Ok(CudaVersion::new(13, 4).unwrap()));

        for platform in ["cpu", "rocm", "tpu", ""] {
            assert!(matches!(
                parse_cuda_version(platform, "cuda 13040"),
                Err(Error::InvalidArgument { message, .. })
                    if message == format!(
                        "CUDA version queries require a CUDA PJRT client, but the provided client uses platform \
                         `{platform}`",
                    ),
            ));
        }

        for malformed in
            ["", "12090", "cuda", "cuda ", "cuda  12090", "cuda +12090", "cuda 012000", "cuda 13.4", "rocm 12090"]
        {
            assert!(matches!(
                parse_cuda_version("cuda", malformed),
                Err(Error::Integration { message, .. })
                    if message == format!(
                        "invalid CUDA PJRT platform version `{malformed}`, expected `cuda <encoded-version>`",
                    ),
            ));
        }

        for (unsupported, expected) in [
            ("cuda 11080", "encoded CUDA version `11080` is below CUDA 12.0"),
            ("cuda 12005", "encoded CUDA version `12005` must be a multiple of 10"),
            ("cuda 3000000000", "the encoded CUDA version cannot be represented by the CUDA Driver API"),
            ("cuda 9999999999", "the encoded CUDA version cannot be represented by the CUDA Driver API"),
        ] {
            assert!(matches!(
                parse_cuda_version("cuda", unsupported),
                Err(Error::InvalidArgument { message, .. }) if message == expected,
            ));
        }
    }

    #[test]
    fn test_parse_cuda_compute_capability() {
        for (raw, major, minor) in [("8.0", 8, 0), ("9.0", 9, 0), ("10.0", 10, 0), ("12.1", 12, 1)] {
            assert_eq!(
                parse_cuda_compute_capability(Some(&PjrtValue::String(raw.to_owned()))),
                Ok(CudaComputeCapability::new(major, minor).unwrap()),
            );
        }

        assert!(matches!(
            parse_cuda_compute_capability(None),
            Err(Error::InvalidArgument { message, .. })
                if message == "PJRT device does not report a CUDA `compute_capability` attribute",
        ));
        assert!(matches!(
            parse_cuda_compute_capability(Some(&PjrtValue::I64(90))),
            Err(Error::Integration { message, .. })
                if message == "invalid PJRT device `compute_capability` attribute 90, expected a `<major>.<minor>` \
                               string",
        ));

        for (invalid, expected) in [
            ("", "invalid CUDA compute capability ``; expected `<major>.<minor>`"),
            ("sm_90", "invalid CUDA compute capability `sm_90`; expected `<major>.<minor>`"),
            ("0.0", "CUDA compute capability major revision must be positive"),
            ("9.10", "CUDA compute capability minor revision `10` must be less than 10"),
            ("09.0", "invalid CUDA compute capability `09.0`; expected `<major>.<minor>`"),
            ("9.00", "invalid CUDA compute capability `9.00`; expected `<major>.<minor>`"),
            ("9", "invalid CUDA compute capability `9`; expected `<major>.<minor>`"),
        ] {
            assert!(matches!(
                parse_cuda_compute_capability(Some(&PjrtValue::String(invalid.to_owned()))),
                Err(Error::InvalidArgument { message, .. }) if message == expected,
            ));
        }
    }
}
