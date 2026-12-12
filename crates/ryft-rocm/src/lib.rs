#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/\
        a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-rocm.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/\
        a147b302390761c00361a12ea9e63c90e226791b/assets/logos/ryft-rocm.svg"
)]

//! Concrete HIP HSACO loading and asynchronous kernel submission.
//!
//! The caller owns device allocations, streams and execution completion. The launcher retains loaded modules and
//! their primary contexts until synchronized eviction or shutdown. It creates neither streams nor outer buffers.
//! Native execution is available only on 64-bit Linux and has not yet been qualified on AMD hardware.
//!
//! By default, this crate does not depend on PJRT or XLA. The optional `xla` feature adds the XLA integration in the
//! `xla` module, which embeds HSACO artifacts in XLA programs and provides their session runtime. The `rocm-10`
//! feature includes `xla` and selects the ROCm PJRT plugin.

use std::sync::Mutex;

use thiserror::Error;

// TODO(eaplatanios): Promote ROCm errors to dedicated `ryft_xla::Error` variants after
//  this support leaves experimental status.
/// Validation, availability, or native execution failure produced by this crate.
#[derive(Error, Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The artifact or launch request violates the supported contract.
    #[error("{message}")]
    InvalidArgument { message: String },

    /// The required platform, runtime version or entry point is unavailable.
    #[error("{message}")]
    Unavailable { message: String },

    /// A HIP function returned a nonzero error code.
    #[error("hip function `{operation}` failed with error code `{code}`")]
    Driver { operation: &'static str, code: i32 },

    /// A successful native call returned an invalid handle or resource fact.
    #[error("{message}")]
    Internal { message: String },
}

mod artifacts;
mod drivers;
mod ffi;
mod launchers;
mod launches;
#[cfg(feature = "xla")]
pub mod xla;

pub use artifacts::{RocmKernelArtifact, RocmKernelLaunchDimensions};
pub use launchers::RocmKernelLauncher;
pub use launches::{RocmDevicePointer, RocmKernelLaunch, RocmStream};

// TODO(eaplatanios): Review this module.

/// Destructor failures awaiting explicit observation by the application.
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

    /// Takes cleanup failures recorded by destructors since the previous call.
    pub fn take_cleanup_errors() -> Vec<Self> {
        std::mem::take(&mut *CLEANUP_ERRORS.lock().unwrap_or_else(|error| error.into_inner()))
    }

    /// Records a fallible destructor operation without discarding its error.
    pub(crate) fn record_cleanup(self) {
        CLEANUP_ERRORS.lock().unwrap_or_else(|error| error.into_inner()).push(self);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_error_take_cleanup_errors() {
        let error = Error::Driver { operation: "hipModuleUnload", code: 400 };
        error.clone().record_cleanup();
        assert_eq!(Error::take_cleanup_errors(), vec![error]);
        assert!(Error::take_cleanup_errors().is_empty());
    }
}
