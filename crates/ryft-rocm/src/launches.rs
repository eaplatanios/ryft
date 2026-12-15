//! Streams and device addresses borrowed from the embedding runtime.
//!
//! A [`RocmKernelLaunch`] groups these handles for one submission. HIP copies the argument values during the call. The
//! runtime must retain the actual allocations and stream until execution completes, even if it drops the launch frame
//! as soon as [`launch`](crate::RocmKernelLauncher::launch) returns.

use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr::NonNull;

use crate::Error;

// TODO(eaplatanios): Review this module.

/// Non-null device allocation borrowed from the embedding runtime.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RocmDevicePointer<'o> {
    /// Native device address.
    pointer: NonNull<c_void>,

    /// Lifetime of the external allocation owner.
    owner: PhantomData<&'o c_void>,
}

impl<'o> RocmDevicePointer<'o> {
    /// Borrows an externally owned HIP device address.
    ///
    /// Raw addresses let callers reuse HIP allocations owned by another runtime.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] for a null pointer.
    ///
    /// # Safety
    ///
    /// The caller chooses `'o` because a raw address carries no lifetime. The allocation must remain valid on the
    /// stream device for that borrow and through completion of any submitted work, including after a submission error.
    /// The address must satisfy the kernel's alignment, bounds, permissions and aliasing requirements.
    pub unsafe fn from_c_api(pointer: *mut c_void) -> Result<Self, Error> {
        Ok(Self {
            pointer: NonNull::new(pointer).ok_or_else(|| Error::invalid_argument("rocm device pointer is null"))?,
            owner: PhantomData,
        })
    }

    /// Returns the borrowed device address for use with HIP.
    ///
    /// # Safety
    ///
    /// Keep the allocation live and respect its bounds, permissions, aliasing and stream ordering while using the
    /// address. The returned pointer carries no lifetime.
    pub unsafe fn to_c_api(&self) -> *mut c_void {
        self.pointer.as_ptr()
    }
}

/// Explicit non-default HIP stream owned by its device's primary context.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RocmStream<'o> {
    /// Native stream handle.
    pointer: NonNull<c_void>,

    /// Lifetime of the external stream owner.
    owner: PhantomData<&'o c_void>,
}

impl<'o> RocmStream<'o> {
    /// Borrows a HIP stream from an embedding runtime so that kernels run in the caller's stream order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] for the null, legacy or per-thread default stream handle.
    ///
    /// # Safety
    ///
    /// The caller chooses `'o` because a raw handle carries no lifetime. Use an explicit stream from the same HIP
    /// runtime instance as the launcher. It must belong to its device's primary context and remain valid for the borrow
    /// and through completion of all submitted work, including after a submission error. The caller owns ordering and
    /// completion.
    pub unsafe fn from_c_api(pointer: *mut c_void) -> Result<Self, Error> {
        if (pointer as usize) <= 2 {
            return Err(Error::invalid_argument("rocm stream must be an explicit non-default stream"));
        }
        Ok(Self { pointer: NonNull::new(pointer).unwrap(), owner: PhantomData })
    }

    /// Returns the borrowed stream handle for use with HIP.
    ///
    /// # Safety
    ///
    /// Use the handle only with the HIP runtime that owns it and keep the stream live until its work completes.
    /// The returned pointer carries no lifetime.
    pub unsafe fn to_c_api(&self) -> *mut c_void {
        self.pointer.as_ptr()
    }
}

/// Pointer values copied into one asynchronous native submission.
#[derive(Clone, Debug)]
pub struct RocmKernelLaunch<'o> {
    /// Stream receiving the invocation.
    stream: RocmStream<'o>,

    /// Physical arguments in compiler-established order.
    arguments: Vec<RocmDevicePointer<'o>>,
}

impl<'o> RocmKernelLaunch<'o> {
    /// Collects the arguments in native order. The launcher checks their count against the artifact.
    pub fn new(stream: RocmStream<'o>, arguments: impl IntoIterator<Item = RocmDevicePointer<'o>>) -> Self {
        Self { stream, arguments: arguments.into_iter().collect() }
    }

    /// Returns the borrowed invocation stream.
    pub fn stream(&self) -> RocmStream<'o> {
        self.stream
    }

    /// Returns physical arguments in their native order.
    pub fn arguments(&self) -> &[RocmDevicePointer<'o>] {
        &self.arguments
    }
}

#[cfg(test)]
mod tests {
    use std::ptr;

    use pretty_assertions::assert_eq;

    use super::*;

    // All addresses in these tests are opaque stand-ins. They never reach HIP or get dereferenced.

    #[test]
    fn test_rocm_device_pointer_from_c_api() {
        let pointer = ptr::without_provenance_mut(16);
        let argument = unsafe { RocmDevicePointer::from_c_api(pointer) }.unwrap();
        assert_eq!(unsafe { RocmDevicePointer::from_c_api(pointer) }, Ok(argument));
        assert_ne!(unsafe { RocmDevicePointer::from_c_api(ptr::without_provenance_mut(32)) }.unwrap(), argument);
        assert_eq!(
            format!("{argument:?}"),
            format!("RocmDevicePointer {{ pointer: {pointer:p}, owner: {:?} }}", PhantomData::<&c_void>),
        );

        assert_eq!(
            unsafe { RocmDevicePointer::from_c_api(ptr::null_mut()) },
            Err(Error::invalid_argument("rocm device pointer is null")),
        );
    }

    #[test]
    fn test_rocm_device_pointer_to_c_api() {
        let pointer = ptr::without_provenance_mut(16);
        let argument = unsafe { RocmDevicePointer::from_c_api(pointer) }.unwrap();
        assert_eq!(unsafe { argument.to_c_api() }, pointer);
    }

    #[test]
    fn test_rocm_stream_from_c_api() {
        for address in 0..=2 {
            assert_eq!(
                unsafe { RocmStream::from_c_api(ptr::without_provenance_mut(address)) },
                Err(Error::invalid_argument("rocm stream must be an explicit non-default stream")),
            );
        }

        let pointer = ptr::without_provenance_mut(16);
        let stream = unsafe { RocmStream::from_c_api(pointer) }.unwrap();
        assert_eq!(unsafe { RocmStream::from_c_api(pointer) }, Ok(stream));
        assert_ne!(unsafe { RocmStream::from_c_api(ptr::without_provenance_mut(32)) }.unwrap(), stream);
        assert_eq!(
            format!("{stream:?}"),
            format!("RocmStream {{ pointer: {pointer:p}, owner: {:?} }}", PhantomData::<&c_void>),
        );
    }

    #[test]
    fn test_rocm_stream_to_c_api() {
        let pointer = ptr::without_provenance_mut(16);
        let stream = unsafe { RocmStream::from_c_api(pointer) }.unwrap();
        assert_eq!(unsafe { stream.to_c_api() }, pointer);
    }

    #[test]
    fn test_rocm_kernel_launch_new() {
        let stream = unsafe { RocmStream::from_c_api(ptr::without_provenance_mut(16)) }.unwrap();
        let argument = unsafe { RocmDevicePointer::from_c_api(ptr::without_provenance_mut(32)) }.unwrap();
        let mut arguments = std::iter::once(argument);
        let launch = RocmKernelLaunch::new(stream, &mut arguments);

        assert_eq!(arguments.next(), None);
        assert_eq!(launch.arguments(), &[argument]);
    }

    #[test]
    fn test_rocm_kernel_launch_stream() {
        let stream = unsafe { RocmStream::from_c_api(ptr::without_provenance_mut(16)) }.unwrap();
        assert_eq!(RocmKernelLaunch::new(stream, []).stream(), stream);
    }

    #[test]
    fn test_rocm_kernel_launch_arguments() {
        let stream = unsafe { RocmStream::from_c_api(ptr::without_provenance_mut(16)) }.unwrap();
        let first = unsafe { RocmDevicePointer::from_c_api(ptr::without_provenance_mut(32)) }.unwrap();
        let second = unsafe { RocmDevicePointer::from_c_api(ptr::without_provenance_mut(64)) }.unwrap();
        assert_eq!(RocmKernelLaunch::new(stream, [first, second]).arguments(), &[first, second]);
    }
}
