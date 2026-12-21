#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-rocm.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-rocm.svg"
)]

//! Loading and launching AMD HSA code objects on HIP.
//!
//! For a step-by-step introduction, read [Using Kernels in Programs][guide-using-kernels-in-programs] in the
//! [Ryft guide][guide].
//!
//! A compiler supplies a trusted image and its [`RocmKernelLaunchDimensions`]. Construct a [`RocmKernelArtifact`] to
//! check the image format and pointer ABI. For each invocation, borrow a [`RocmStream`] and the ordered
//! [`RocmDevicePointer`] arguments from the embedding runtime and pass that [`RocmKernelLaunch`] to
//! [`RocmKernelLauncher::launch`].
//!
//! The launcher retains each loaded module and its image. Use [`RocmKernelLauncher::clear_cache`] between workloads to
//! free space and [`RocmKernelLauncher::shutdown`] before device teardown. The runtime owns its primary contexts,
//! streams, allocations and completion fences. Keep them valid through asynchronous execution, including on
//! [`Error::Submission`]. Native execution requires 64-bit Linux and has yet to be qualified on AMD hardware.
//!
//! The optional `xla` feature adds custom calls and a session runtime in the `xla` module. The `rocm-10` feature
//! includes `xla` and selects the ROCm PJRT plugin. The default build is independent of PJRT and XLA.
//!
//! [guide]: https://platanios.ai/ryft/
//! [guide-using-kernels-in-programs]: https://platanios.ai/ryft/kernels/using-kernels-in-programs.html

use std::sync::Mutex;

use thiserror::Error;

/// Validation, availability, or native execution failure produced by this crate.
#[derive(Error, Clone, Debug, PartialEq, Eq)]
pub enum Error {
    #[error("{message}")]
    InvalidArgument { message: String },

    #[error("{message}")]
    Unavailable { message: String },

    #[error("hip function `{operation}` failed with error code `{code}`")]
    Driver { operation: &'static str, code: i32 },

    #[error("rocm kernel work may have been submitted: {source}")]
    Submission { source: Box<Error> },

    #[error("{message}")]
    Internal { message: String },
}

pub mod artifacts;
pub mod drivers;
pub mod ffi;
pub mod launchers;
pub mod launches;

#[cfg(feature = "xla")]
pub mod xla;

pub use artifacts::{RocmKernelArtifact, RocmKernelLaunchDimensions};
pub use launchers::RocmKernelLauncher;
pub use launches::{RocmDevicePointer, RocmKernelLaunch, RocmStream};

/// Cleanup failures awaiting explicit observation by the application.
static CLEANUP_ERRORS: Mutex<Vec<Error>> = Mutex::new(Vec::new());

impl Error {
    /// Creates an invalid request diagnostic.
    pub(crate) fn invalid_argument(message: impl Into<String>) -> Self {
        Self::InvalidArgument { message: message.into() }
    }

    /// Creates an unavailable runtime diagnostic.
    pub(crate) fn unavailable(message: impl Into<String>) -> Self {
        Self::Unavailable { message: message.into() }
    }

    /// Creates a violated native invariant diagnostic.
    pub(crate) fn internal(message: impl Into<String>) -> Self {
        Self::Internal { message: message.into() }
    }

    /// Takes cleanup errors recorded across all launchers since the previous call.
    ///
    /// This includes destructor failures and secondary failures when another error was already being returned.
    pub fn take_cleanup_errors() -> Vec<Self> {
        std::mem::take(&mut *CLEANUP_ERRORS.lock().unwrap_or_else(|error| error.into_inner()))
    }

    /// Preserves a cleanup failure when it cannot be returned directly.
    pub(crate) fn record_cleanup(self) {
        CLEANUP_ERRORS.lock().unwrap_or_else(|error| error.into_inner()).push(self);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use pretty_assertions::assert_eq;

    use crate::drivers::tests::driver;

    use super::*;

    /// Compiler output shared by the valid fixture and its intentionally modified variants.
    pub(super) const VECTOR_IMAGE: &[u8] = include_bytes!("../tests/fixtures/vector-gfx942.hsaco");

    /// Returns the vector addition fixture with its original launch dimensions.
    pub(super) fn vector_artifact() -> RocmKernelArtifact {
        artifact(VECTOR_IMAGE, 0)
    }

    /// Returns the matrix multiplication fixture with the required dynamic shared memory.
    pub(super) fn dot_artifact() -> RocmKernelArtifact {
        artifact(include_bytes!("../tests/fixtures/dot-gfx942.hsaco"), 4096)
    }

    /// Both fixtures use the same entry, pointer count and block dimensions.
    fn artifact(image: &[u8], dynamic_shared_memory_bytes: u32) -> RocmKernelArtifact {
        RocmKernelArtifact::new(
            Arc::from(image),
            "ryft_kernel",
            "gfx942",
            3,
            RocmKernelLaunchDimensions::new([1; 3], [256, 1, 1], dynamic_shared_memory_bytes).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn test_error_take_cleanup_errors() {
        let (_guard, driver) = driver();
        launchers::tests::drop_with_unload_failure(driver);
        assert_eq!(Error::take_cleanup_errors(), [Error::Driver { operation: "hipModuleUnload", code: 700 }]);
        assert!(Error::take_cleanup_errors().is_empty());
    }
}
