//! Errors from artifact validation, driver calls, submission, and resource cleanup.
//!
//! Explicit cleanup returns its failures to the caller. Destructors record unreturned cleanup failures in a
//! process-wide queue that callers can drain with [`Error::take_cleanup_errors`].

use std::backtrace::Backtrace;
use std::sync::{Mutex, PoisonError};

use thiserror::Error;

// TODO(eaplatanios): Review this module.

// TODO(eaplatanios): Review this.

// TODO(eaplatanios): Promote CUDA errors to dedicated `ryft_xla::Error` variants after
//  this support leaves experimental status.
/// Error produced while validating, loading, or launching a CUDA kernel artifact.
///
/// Variants distinguish caller-side validation mistakes (i.e., [`Self::InvalidArgument`]), missing drivers, platforms,
/// or cache capacity (i.e., [`Self::Unavailable`]), framework resource mismatches (i.e., [`Self::Integration`]),
/// violated CUDA driver invariants (i.e., [`Self::Internal`]), and structured Driver API failures (i.e.,
/// [`Self::Driver`]). [`Self::Submission`] wraps failures occurring once kernel enqueue may have happened, so retrying
/// the launch could repeat device writes. [`Self::Multiple`] preserves ordered compound failures across execution and
/// cleanup. Captured backtraces are stored as formatted strings so errors remain [`Clone`], [`Eq`], and [`Hash`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum Error {
    #[error("{message}")]
    InvalidArgument { message: String, backtrace: String },

    #[error("{message}")]
    Unavailable { message: String, backtrace: String },

    #[error("{message}")]
    Integration { message: String, backtrace: String },

    #[error("{message}")]
    Internal { message: String, backtrace: String },

    #[error("the CUDA driver function `{operation}` failed with `{name}` ({code}): {message}")]
    Driver { operation: String, code: i32, name: String, message: String, backtrace: String },

    #[error("the CUDA kernel may have been submitted: {cause}")]
    Submission {
        #[source]
        cause: Box<Self>,
    },

    #[error("{}", .errors.iter().map(ToString::to_string).collect::<Vec<_>>().join("; "))]
    Multiple { errors: Vec<Self> },
}

impl Error {
    /// Creates an error for an invalid artifact or launch request.
    pub(crate) fn invalid_argument<M: Into<String>>(message: M) -> Self {
        Self::InvalidArgument { message: message.into(), backtrace: Backtrace::capture().to_string() }
    }

    /// Creates an error for unavailable CUDA resources or launcher state.
    pub(crate) fn unavailable<M: Into<String>>(message: M) -> Self {
        Self::Unavailable { message: message.into(), backtrace: Backtrace::capture().to_string() }
    }

    /// Creates an integration error for a framework-owned CUDA resource.
    #[cfg(any(test, feature = "xla"))]
    pub(crate) fn integration<M: Into<String>>(message: M) -> Self {
        Self::Integration { message: message.into(), backtrace: Backtrace::capture().to_string() }
    }

    /// Creates an error for a violated driver invariant.
    pub(crate) fn internal<M: Into<String>>(message: M) -> Self {
        Self::Internal { message: message.into(), backtrace: Backtrace::capture().to_string() }
    }

    /// Creates a driver error preserving the operation, numeric code, name, and diagnostic.
    pub(crate) fn driver<O: Into<String>, N: Into<String>, M: Into<String>>(
        operation: O,
        code: i32,
        name: N,
        message: M,
    ) -> Self {
        Self::Driver {
            operation: operation.into(),
            code,
            name: name.into(),
            message: message.into(),
            backtrace: Backtrace::capture().to_string(),
        }
    }

    /// Describes a failure once submission has been attempted, when retrying could repeat writes by the kernel.
    pub(crate) fn submission(cause: Self) -> Self {
        Self::Submission { cause: Box::new(cause) }
    }

    /// Preserves a single failure's category and returns multiple independent failures in operation order.
    pub(crate) fn combine(errors: Vec<Self>) -> Option<Self> {
        /// Flattens nested failure lists in order while preserving wrappers such as [`Error::Submission`].
        fn collect(error: Error, causes: &mut Vec<Error>) {
            match error {
                Error::Multiple { errors } => {
                    for nested in errors {
                        collect(nested, causes);
                    }
                }
                error => causes.push(error),
            }
        }

        let mut causes = Vec::new();
        for error in errors {
            collect(error, &mut causes);
        }
        match causes.len() {
            0 => None,
            1 => causes.pop(),
            _ => Some(Self::Multiple { errors: causes }),
        }
    }

    /// Takes all unobserved destructor cleanup failures recorded by this crate in the current process.
    ///
    /// Prefer explicit launcher cleanup, which returns failures directly. Destructors record otherwise unreportable
    /// failures here without writing to standard error or panicking. Concurrent destructors may record new failures
    /// after this snapshot, and each recorded failure is returned to exactly one caller.
    pub fn take_cleanup_errors() -> Vec<Self> {
        let mut errors = CLEANUP_ERRORS.lock().unwrap_or_else(PoisonError::into_inner);
        std::mem::take(&mut *errors)
    }

    /// Records a destructor failure for later observation without performing fallible output operations.
    pub(crate) fn record_cleanup_error(self) {
        if let Some(combined) = Self::combine(vec![self]) {
            let mut recorded = CLEANUP_ERRORS.lock().unwrap_or_else(PoisonError::into_inner);
            match combined {
                Self::Multiple { errors } => recorded.extend(errors),
                error => recorded.push(error),
            }
        }
    }
}

/// Cleanup failures that could not be returned because a resource was being dropped.
static CLEANUP_ERRORS: Mutex<Vec<Error>> = Mutex::new(Vec::new());

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use pretty_assertions::assert_eq;

    use crate::tests::CLEANUP_ERROR_TEST_LOCK;

    use super::*;

    #[test]
    fn test_error_invalid_argument() {
        let error = Error::invalid_argument("test diagnostic");
        assert!(matches!(error, Error::InvalidArgument { ref message, .. } if message == "test diagnostic"));
        assert_eq!(error.to_string(), "test diagnostic");
    }

    #[test]
    fn test_error_unavailable() {
        let error = Error::unavailable("test diagnostic");
        assert!(matches!(error, Error::Unavailable { ref message, .. } if message == "test diagnostic"));
        assert_eq!(error.to_string(), "test diagnostic");
    }

    #[test]
    fn test_error_integration() {
        let error = Error::integration("test diagnostic");
        assert!(matches!(error, Error::Integration { ref message, .. } if message == "test diagnostic"));
        assert_eq!(error.to_string(), "test diagnostic");
    }

    #[test]
    fn test_error_internal() {
        let error = Error::internal("test diagnostic");
        assert!(matches!(error, Error::Internal { ref message, .. } if message == "test diagnostic"));
        assert_eq!(error.to_string(), "test diagnostic");
    }

    #[test]
    fn test_error_driver() {
        let error = Error::driver("cuInit", 999, "CUDA_ERROR_UNKNOWN", "test diagnostic");
        assert_eq!(
            error.to_string(),
            "the CUDA driver function `cuInit` failed with `CUDA_ERROR_UNKNOWN` (999): test diagnostic",
        );
        assert!(matches!(
            error,
            Error::Driver { operation, code: 999, name, message, .. }
                if operation == "cuInit" && name == "CUDA_ERROR_UNKNOWN" && message == "test diagnostic",
        ));
    }

    #[test]
    fn test_error_submission() {
        let cause = Error::internal("event record failed");
        let error = Error::submission(cause.clone());
        assert_eq!(error.to_string(), "the CUDA kernel may have been submitted: event record failed");
        assert_eq!(std::error::Error::source(&error).map(ToString::to_string).as_deref(), Some("event record failed"));
        assert_eq!(error, Error::Submission { cause: Box::new(cause) });
    }

    #[test]
    fn test_error_combine() {
        let first = Error::internal("first");
        let second = Error::unavailable("second");
        let third = Error::invalid_argument("third");
        assert_eq!(Error::combine(vec![]), None);
        assert_eq!(Error::combine(vec![Error::Multiple { errors: vec![Error::Multiple { errors: vec![] }] }]), None);
        assert_eq!(Error::combine(vec![first.clone()]), Some(first.clone()));
        let pair = Error::combine(vec![first.clone(), second.clone()]).unwrap();
        let combined = Error::combine(vec![pair, third.clone()]).unwrap();
        assert_eq!(combined.to_string(), "first; second; third");
        assert_eq!(combined, Error::Multiple { errors: vec![first, second, third] });
    }

    #[test]
    fn test_error_take_cleanup_errors() {
        let _guard = CLEANUP_ERROR_TEST_LOCK.lock().unwrap();
        let single = Error::internal("cleanup observation single");
        let first = Error::internal("cleanup observation first");
        let second = Error::internal("cleanup observation second");
        Error::Multiple { errors: vec![Error::Multiple { errors: vec![] }] }.record_cleanup_error();
        single.clone().record_cleanup_error();
        Error::Multiple { errors: vec![first.clone(), second.clone()] }.record_cleanup_error();

        // Other modules may record destructor failures concurrently. Only our injected errors have this prefix.
        let errors = Error::take_cleanup_errors()
            .into_iter()
            .filter(|error| error.to_string().starts_with("cleanup observation "))
            .collect::<Vec<_>>();
        assert_eq!(errors, [single, first, second]);
        assert!(
            Error::take_cleanup_errors()
                .iter()
                .all(|error| !error.to_string().starts_with("cleanup observation ")),
        );
    }

    #[test]
    fn test_error_display_and_debug() {
        let error = Error::Driver {
            operation: "cuModuleLoadDataEx".to_string(),
            code: 209,
            name: "CUDA_ERROR_NO_BINARY_FOR_GPU".to_string(),
            message: "no kernel image is available for execution on the device".to_string(),
            backtrace: "test backtrace".to_string(),
        };
        assert_eq!(
            error.to_string(),
            "the CUDA driver function `cuModuleLoadDataEx` failed with `CUDA_ERROR_NO_BINARY_FOR_GPU` (209): \
             no kernel image is available for execution on the device",
        );
        assert_eq!(
            format!("{error:?}"),
            "Driver { operation: \"cuModuleLoadDataEx\", code: 209, name: \"CUDA_ERROR_NO_BINARY_FOR_GPU\", \
             message: \"no kernel image is available for execution on the device\", backtrace: \"test backtrace\" }",
        );
    }

    #[test]
    fn test_error_equality_and_hash() {
        let error = Error::InvalidArgument { message: "bad input".to_string(), backtrace: "bt".to_string() };
        let other = Error::Unavailable { message: "bad input".to_string(), backtrace: "bt".to_string() };
        assert_eq!(error, error.clone());
        assert_ne!(error, other);
        let map = HashMap::from([(error.clone(), 42)]);
        assert_eq!(map.get(&error), Some(&42));
        assert_eq!(map.get(&other), None);
    }
}
