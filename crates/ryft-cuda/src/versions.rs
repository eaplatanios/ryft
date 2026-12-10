//! CUDA version encoding, validation, and presentation.

// TODO(eaplatanios): Review this.

use std::fmt::{Display, Formatter};

use crate::{Error, ffi};

// TODO(eaplatanios): Review this module.

/// CUDA version required by a [`CudaKernelLauncher`](crate::CudaKernelLauncher).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CudaVersion {
    /// CUDA's integer encoding of `1000 * major + 10 * minor`.
    encoded: i32,
}

impl CudaVersion {
    /// Creates a CUDA version from the driver's integer encoding of `1000 * major + 10 * minor`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when the value exceeds the driver's signed integer range, is below
    /// CUDA 12.0, or has a nonzero units digit.
    pub fn from_encoded(encoded: u32) -> Result<Self, Error> {
        let encoded = i32::try_from(encoded).map_err(|_| {
            Error::invalid_argument("the encoded CUDA version cannot be represented by the CUDA Driver API")
        })?;
        if encoded < ffi::ENTRY_POINT_ABI_VERSION {
            return Err(Error::invalid_argument(format!("encoded CUDA version `{encoded}` is below CUDA 12.0")));
        }
        if encoded % 10 != 0 {
            return Err(Error::invalid_argument(format!("encoded CUDA version `{encoded}` must be a multiple of 10",)));
        }
        Ok(Self { encoded })
    }

    /// Returns the CUDA major version.
    pub fn major(self) -> u32 {
        (self.encoded / 1000) as u32
    }

    /// Returns the CUDA minor version.
    pub fn minor(self) -> u32 {
        (self.encoded.rem_euclid(1000) / 10) as u32
    }

    /// Returns CUDA's integer version encoding of `1000 * major + 10 * minor`.
    pub fn encoded(self) -> u32 {
        self.encoded as u32
    }

    /// Formats a raw driver version for diagnostics, including drivers older than the supported minimum.
    pub(super) fn display_encoded(encoded: i32) -> impl Display {
        std::fmt::from_fn(move |formatter| {
            if encoded < 0 {
                write!(formatter, "invalid ({encoded})")
            } else {
                write!(formatter, "{}.{}", encoded / 1000, (encoded % 1000) / 10)
            }
        })
    }
}

impl Display for CudaVersion {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        Self::display_encoded(self.encoded).fmt(formatter)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_cuda_version_from_encoded() {
        assert_eq!(CudaVersion::from_encoded(12_000), Ok(CudaVersion { encoded: 12_000 }));
        assert_eq!(CudaVersion::from_encoded(13_000), Ok(CudaVersion { encoded: 13_000 }));
    }

    #[test]
    fn test_cuda_version_from_encoded_invalid() {
        assert!(matches!(
            CudaVersion::from_encoded(11_080),
            Err(Error::InvalidArgument { message, .. })
                if message == "encoded CUDA version `11080` is below CUDA 12.0",
        ));
        assert!(matches!(
            CudaVersion::from_encoded(12_091),
            Err(Error::InvalidArgument { message, .. })
                if message == "encoded CUDA version `12091` must be a multiple of 10",
        ));
        assert!(matches!(
            CudaVersion::from_encoded(u32::MAX),
            Err(Error::InvalidArgument { message, .. })
                if message == "the encoded CUDA version cannot be represented by the CUDA Driver API",
        ));
    }

    #[test]
    fn test_cuda_version_major() {
        assert_eq!(CudaVersion::from_encoded(12_090).unwrap().major(), 12);
        assert_eq!(CudaVersion::from_encoded(13_000).unwrap().major(), 13);
    }

    #[test]
    fn test_cuda_version_minor() {
        assert_eq!(CudaVersion::from_encoded(12_090).unwrap().minor(), 9);
        assert_eq!(CudaVersion::from_encoded(13_000).unwrap().minor(), 0);
    }

    #[test]
    fn test_cuda_version_encoded() {
        assert_eq!(CudaVersion::from_encoded(12_090).unwrap().encoded(), 12_090);
    }

    #[test]
    fn test_cuda_version_display_encoded() {
        assert_eq!(CudaVersion::display_encoded(-1).to_string(), "invalid (-1)");
        assert_eq!(CudaVersion::display_encoded(11_080).to_string(), "11.8");
        assert_eq!(CudaVersion::display_encoded(13_000).to_string(), "13.0");
        assert_eq!(CudaVersion::display_encoded(13_030).to_string(), "13.3");
    }

    #[test]
    fn test_cuda_version_display_and_debug() {
        let version = CudaVersion::from_encoded(12_090).unwrap();
        assert_eq!(version.to_string(), "12.9");
        assert_eq!(format!("{version:?}"), "CudaVersion { encoded: 12090 }");
    }

    #[test]
    fn test_cuda_version_equality_ordering_and_hash() {
        let version = CudaVersion::from_encoded(12_090).unwrap();
        let newer = CudaVersion::from_encoded(13_000).unwrap();
        assert_eq!(version, version);
        assert_ne!(version, newer);
        assert!(version < newer);
        let versions = HashMap::from([(version, "cuda 12.9")]);
        assert_eq!(versions.get(&CudaVersion::from_encoded(12_090).unwrap()), Some(&"cuda 12.9"));
        assert_eq!(versions.get(&newer), None);
    }
}
