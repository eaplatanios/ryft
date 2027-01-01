//! Errors from authoring, verifying and assembling PTX kernels.

use std::io;
use std::panic::Location;
use std::path::PathBuf;

use thiserror::Error;

use crate::Error as CudaError;

/// Error produced while tracing, verifying, emitting or assembling a PTX kernel.
///
/// Authoring functions such as `a + b` return values directly. The builder keeps the first mistake with the source
/// line that made it, and [`Program::trace`](super::Program::trace) returns it.
#[derive(Debug, Error)]
pub enum Error {
    #[error("{message}")]
    InvalidSignature {
        /// Violated expectation.
        message: String,
    },

    #[error("{message}")]
    InvalidLayout {
        /// Violated expectation.
        message: String,
    },

    #[error(
        "invalid `{instruction}`{} at `{location}`: {message}",
        .role.as_ref().map(|role| format!(" in role `{role}`")).unwrap_or_default(),
    )]
    InvalidInstruction {
        /// PTX mnemonic or the name of the control flow construct.
        instruction: String,

        /// Role whose program contains the instruction, or [`None`] for code that all warps execute.
        role: Option<String>,

        /// Rust call that recorded the instruction.
        location: &'static Location<'static>,

        /// Violated expectation.
        message: String,
    },

    #[error("`{}` is unavailable: {source}", .path.display())]
    Unavailable {
        /// Path of the tool.
        path: PathBuf,

        /// Reason that the operating system reported.
        source: io::Error,
    },

    #[error("{message}")]
    UnsupportedVersion {
        /// Required and available versions.
        message: String,
    },

    #[error("`ptxas` {reason}\nstdout:\n{stdout}\nstderr:\n{stderr}")]
    Assembler {
        /// Failure of the process.
        reason: String,

        /// Captured standard output.
        stdout: String,

        /// Captured standard error.
        stderr: String,
    },

    #[error("{message}")]
    InvalidArtifact {
        /// Violated expectation.
        message: String,
    },

    #[error(transparent)]
    Cuda(#[from] CudaError),

    #[error(transparent)]
    Io(#[from] io::Error),
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use super::*;

    #[test]
    fn test_error_display() {
        let location = Location::caller();
        let error = |role: Option<&str>| Error::InvalidInstruction {
            instruction: "bar.sync".to_string(),
            role: role.map(str::to_string),
            location,
            message: "some warps can be missing".to_string(),
        };
        assert_eq!(error(None).to_string(), format!("invalid `bar.sync` at `{location}`: some warps can be missing"));
        assert_eq!(
            error(Some("Load")).to_string(),
            format!("invalid `bar.sync` in role `Load` at `{location}`: some warps can be missing"),
        );
    }
}
