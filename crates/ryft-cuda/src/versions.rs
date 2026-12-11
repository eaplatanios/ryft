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
    /// CUDA 12.0 baseline version.
    pub const CUDA_12_0: Self = Self { encoded: 12_000 };

    /// CUDA 13.0 baseline version.
    pub const CUDA_13_0: Self = Self { encoded: 13_000 };

    /// Creates a CUDA version from explicit major and minor version numbers.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when `minor` is `100` or greater, `major` is below `12`, or the encoded
    /// `1000 * major + 10 * minor` value exceeds the CUDA Driver API signed integer range.
    pub fn new(major: u32, minor: u32) -> Result<Self, Error> {
        if minor >= 100 {
            return Err(Error::invalid_argument(format!("CUDA minor version `{minor}` must be less than 100")));
        }
        if major < 12 {
            return Err(Error::invalid_argument(format!("CUDA version `{major}.{minor}` is below CUDA 12.0")));
        }
        let encoded = major
            .checked_mul(1_000)
            .and_then(|value| value.checked_add(minor * 10))
            .and_then(|value| i32::try_from(value).ok())
            .ok_or_else(|| Error::invalid_argument("the CUDA version cannot be represented by the CUDA Driver API"))?;
        Ok(Self { encoded })
    }

    /// Creates a CUDA version from the driver's integer encoding of `1000 * major + 10 * minor`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when the value exceeds the driver's signed integer range, is below
    /// CUDA 12.0, or has a non-zero units digit.
    pub fn from_encoded(encoded: u32) -> Result<Self, Error> {
        let encoded = i32::try_from(encoded).map_err(|_| {
            Error::invalid_argument("the encoded CUDA version cannot be represented by the CUDA Driver API")
        })?;
        if encoded < ffi::ENTRY_POINT_ABI_VERSION {
            return Err(Error::invalid_argument(format!("encoded CUDA version `{encoded}` is below CUDA 12.0")));
        }
        if encoded % 10 != 0 {
            return Err(Error::invalid_argument(format!("encoded CUDA version `{encoded}` must be a multiple of 10")));
        }
        Ok(Self { encoded })
    }

    /// Returns the CUDA major version.
    pub const fn major(self) -> u32 {
        (self.encoded / 1_000) as u32
    }

    /// Returns the CUDA minor version.
    pub const fn minor(self) -> u32 {
        ((self.encoded % 1_000) / 10) as u32
    }

    /// Returns CUDA's integer version encoding of `1000 * major + 10 * minor`.
    pub const fn encoded(self) -> u32 {
        self.encoded as u32
    }

    /// Formats a raw driver version for diagnostics, including drivers older than the supported minimum.
    pub(super) fn display_encoded(encoded: i32) -> impl Display {
        std::fmt::from_fn(move |formatter| {
            if encoded < 1_000 || encoded % 10 != 0 {
                write!(formatter, "invalid ({encoded})")
            } else {
                write!(formatter, "{}.{}", encoded / 1_000, (encoded % 1_000) / 10)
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
    fn test_cuda_version_constants() {
        assert_eq!(CudaVersion::CUDA_12_0, CudaVersion::new(12, 0).unwrap());
        assert_eq!(CudaVersion::CUDA_12_0.encoded(), 12_000);
        assert_eq!(CudaVersion::CUDA_13_0, CudaVersion::new(13, 0).unwrap());
        assert_eq!(CudaVersion::CUDA_13_0.encoded(), 13_000);
    }

    #[test]
    fn test_cuda_version_new() {
        assert_eq!(CudaVersion::new(12, 9), Ok(CudaVersion { encoded: 12_090 }));
        assert_eq!(CudaVersion::new(13, 3), Ok(CudaVersion { encoded: 13_030 }));
        assert_eq!(CudaVersion::new(13, 99), Ok(CudaVersion { encoded: 13_990 }));
    }

    #[test]
    fn test_cuda_version_new_invalid() {
        assert!(matches!(
            CudaVersion::new(12, 100),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA minor version `100` must be less than 100",
        ));
        assert!(matches!(
            CudaVersion::new(11, 8),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA version `11.8` is below CUDA 12.0",
        ));
        assert!(matches!(
            CudaVersion::new(u32::MAX, 0),
            Err(Error::InvalidArgument { message, .. })
                if message == "the CUDA version cannot be represented by the CUDA Driver API",
        ));
        assert!(matches!(
            CudaVersion::new((i32::MAX as u32) / 1_000 + 1, 0),
            Err(Error::InvalidArgument { message, .. })
                if message == "the CUDA version cannot be represented by the CUDA Driver API",
        ));
    }

    #[test]
    fn test_cuda_version_from_encoded() {
        assert_eq!(CudaVersion::from_encoded(12_000), Ok(CudaVersion::CUDA_12_0));
        assert_eq!(CudaVersion::from_encoded(13_000), Ok(CudaVersion::CUDA_13_0));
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
        assert_eq!(CudaVersion::new(12, 9).unwrap().major(), 12);
        assert_eq!(CudaVersion::CUDA_13_0.major(), 13);
    }

    #[test]
    fn test_cuda_version_minor() {
        assert_eq!(CudaVersion::new(12, 9).unwrap().minor(), 9);
        assert_eq!(CudaVersion::CUDA_13_0.minor(), 0);
    }

    #[test]
    fn test_cuda_version_encoded() {
        assert_eq!(CudaVersion::new(12, 9).unwrap().encoded(), 12_090);
    }

    #[test]
    fn test_cuda_version_display_encoded() {
        assert_eq!(CudaVersion::display_encoded(-1).to_string(), "invalid (-1)");
        assert_eq!(CudaVersion::display_encoded(0).to_string(), "invalid (0)");
        assert_eq!(CudaVersion::display_encoded(12_095).to_string(), "invalid (12095)");
        assert_eq!(CudaVersion::display_encoded(11_080).to_string(), "11.8");
        assert_eq!(CudaVersion::display_encoded(13_000).to_string(), "13.0");
        assert_eq!(CudaVersion::display_encoded(13_030).to_string(), "13.3");
    }

    #[test]
    fn test_cuda_version_display_and_debug() {
        let version = CudaVersion::new(12, 9).unwrap();
        assert_eq!(version.to_string(), "12.9");
        assert_eq!(format!("{version:?}"), "CudaVersion { encoded: 12090 }");
    }

    #[test]
    fn test_cuda_version_equality_ordering_and_hash() {
        let version = CudaVersion::new(12, 9).unwrap();
        let newer = CudaVersion::CUDA_13_0;
        assert_eq!(version, version);
        assert_ne!(version, newer);
        assert!(version < newer);
        let versions = HashMap::from([(version, "cuda 12.9")]);
        assert_eq!(versions.get(&CudaVersion::from_encoded(12_090).unwrap()), Some(&"cuda 12.9"));
        assert_eq!(versions.get(&newer), None);
    }
}
