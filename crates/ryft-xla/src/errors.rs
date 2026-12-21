//! Errors reported by the Ryft XLA backend.
//!
//! [`Error`] groups failures from different stages of a computation, including [`LoweringError`] and
//! [`CompilationError`]. It preserves the original error types from [`ryft-core`](ryft_core), [`ryft-pjrt`](ryft_pjrt),
//! and [`ryft-mlir`](ryft_mlir). Extensions can wrap a typed error with [`Error::custom`] and recover it from
//! [`Error::Custom`] with [`Error::downcast_custom`].
//!
//! Some functions return a more specific error directly. For example, [`compile`](crate::compile) returns [`Error`]
//! on failure, while [`Session::compile_kernel`](crate::Session::compile_kernel) returns [`CompiledKernelError`].
//! A caller that returns `Result<_, Error>` can propagate either failure with `?`.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use ryft_core::{
    AxisError, BatchingError, BroadcastingError, DataTypeError, DifferentiationError, DimensionError,
    Error as CoreError, LayoutError, ParameterError, ProgramError, ReferenceError, ShardMapError, ShardingError,
    TypeError,
};
use ryft_kernels::KernelError;
use ryft_mlir::Error as MlirError;
use ryft_pjrt::Error as PjrtError;

use crate::{
    ArrayError, CompilationError, CompiledKernelError, DistributedKernelError, ExecutionError, ExportError,
    KernelCallError, KernelTuningError, LoweringError, RuntimeError, SessionError,
};

/// Represents errors that can occur in the Ryft XLA backend. This type groups errors such as [`ArrayError`] and
/// [`LoweringError`] in dedicated variants. Errors from `ryft-core`, PJRT, and MLIR retain their original types.
/// Batching, differentiation, and [`shard_map`](fn@ryft_core::shard_map) errors first convert through [`ProgramError`],
/// preserving the normalized core error. Core, array, compiled kernel, and distributed kernel errors are boxed to keep
/// this type compact. Boxing compiled and distributed kernel errors also allows each of them to carry an XLA error.
///
/// Errors compare and hash by value. Payloads without value equality (e.g., [`Self::Io`] and [`Self::Custom`])
/// compare and hash by identity, so clones of one error compare equal.
#[derive(Clone, Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Core(Box<CoreError>),

    #[error(transparent)]
    Pjrt(#[from] PjrtError),

    #[error(transparent)]
    Mlir(#[from] MlirError),

    #[error(transparent)]
    Array(Box<ArrayError>),

    #[error(transparent)]
    Lowering(#[from] LoweringError),

    #[error(transparent)]
    Compilation(#[from] CompilationError),

    #[error(transparent)]
    Kernel(#[from] KernelError),

    #[error(transparent)]
    KernelCall(#[from] KernelCallError),

    #[error(transparent)]
    KernelTuning(#[from] KernelTuningError),

    #[error(transparent)]
    CompiledKernel(Box<CompiledKernelError>),

    #[error(transparent)]
    DistributedKernel(Box<DistributedKernelError>),

    #[error(transparent)]
    Execution(#[from] ExecutionError),

    #[error(transparent)]
    Export(#[from] ExportError),

    #[error(transparent)]
    Runtime(#[from] RuntimeError),

    #[error(transparent)]
    Session(#[from] SessionError),

    #[error(transparent)]
    Io(Arc<std::io::Error>),

    #[error("{message}")]
    SizeLimitExceeded { message: String },

    #[error("{0}")]
    Custom(#[source] Arc<dyn std::error::Error + Send + Sync>),
}

impl Error {
    /// Wraps a typed extension or experimental subsystem error in [`Self::Custom`]. The payload is shared when this
    /// error is cloned and can be recovered by [`Self::downcast_custom`].
    #[inline]
    pub fn custom(error: impl 'static + std::error::Error + Send + Sync) -> Self {
        Self::Custom(Arc::new(error))
    }

    /// Returns the original custom payload when this error is [`Self::Custom`] and its concrete type is `T`.
    /// Returns [`None`] for another payload type or any other variant.
    #[inline]
    pub fn downcast_custom<T: 'static + std::error::Error>(&self) -> Option<&T> {
        match self {
            // Downcast the payload rather than the `Arc` that shares it.
            Self::Custom(custom) => (&**custom as &dyn std::error::Error).downcast_ref::<T>(),
            _ => None,
        }
    }

    /// Converts a background upload failure to the error reported by its destination buffers. Existing PJRT errors
    /// retain their status, and other errors become internal PJRT errors with the original display message.
    #[inline]
    pub(crate) fn into_pjrt_error(self) -> PjrtError {
        match self {
            Self::Pjrt(error) => error,
            error => PjrtError::internal(error.to_string()),
        }
    }
}

impl PartialEq for Error {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Core(left), Self::Core(right)) => left == right,
            (Self::Pjrt(left), Self::Pjrt(right)) => left == right,
            (Self::Mlir(left), Self::Mlir(right)) => left == right,
            (Self::Array(left), Self::Array(right)) => left == right,
            (Self::Lowering(left), Self::Lowering(right)) => left == right,
            (Self::Compilation(left), Self::Compilation(right)) => left == right,
            (Self::Kernel(left), Self::Kernel(right)) => left == right,
            (Self::KernelCall(left), Self::KernelCall(right)) => left == right,
            (Self::KernelTuning(left), Self::KernelTuning(right)) => left == right,
            (Self::CompiledKernel(left), Self::CompiledKernel(right)) => left == right,
            (Self::DistributedKernel(left), Self::DistributedKernel(right)) => left == right,
            (Self::Execution(left), Self::Execution(right)) => left == right,
            (Self::Export(left), Self::Export(right)) => left == right,
            (Self::Runtime(left), Self::Runtime(right)) => left == right,
            (Self::Session(left), Self::Session(right)) => left == right,
            (Self::Io(left), Self::Io(right)) => Arc::ptr_eq(left, right),
            (Self::SizeLimitExceeded { message: left }, Self::SizeLimitExceeded { message: right }) => left == right,
            (Self::Custom(left), Self::Custom(right)) => {
                // Only the addresses are compared, because the same payload can be reached through
                // different virtual tables.
                std::ptr::addr_eq(Arc::as_ptr(left), Arc::as_ptr(right))
            }
            _ => false,
        }
    }
}

impl Eq for Error {}

impl Hash for Error {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Core(error) => error.hash(state),
            Self::Pjrt(error) => error.hash(state),
            Self::Mlir(error) => error.hash(state),
            Self::Array(error) => error.hash(state),
            Self::Lowering(error) => error.hash(state),
            Self::Compilation(error) => error.hash(state),
            Self::Kernel(error) => error.hash(state),
            Self::KernelCall(error) => error.hash(state),
            Self::KernelTuning(error) => error.hash(state),
            Self::CompiledKernel(error) => error.hash(state),
            Self::DistributedKernel(error) => error.hash(state),
            Self::Execution(error) => error.hash(state),
            Self::Export(error) => error.hash(state),
            Self::Runtime(error) => error.hash(state),
            Self::Session(error) => error.hash(state),
            Self::Io(error) => Arc::as_ptr(error).hash(state),
            Self::SizeLimitExceeded { message } => message.hash(state),
            Self::Custom(error) => Arc::as_ptr(error).cast::<()>().hash(state),
        }
    }
}

impl From<CoreError> for Error {
    #[inline]
    fn from(error: CoreError) -> Self {
        Self::Core(Box::new(error))
    }
}

impl From<ArrayError> for Error {
    #[inline]
    fn from(error: ArrayError) -> Self {
        Self::Array(Box::new(error))
    }
}

impl From<ParameterError> for Error {
    #[inline]
    fn from(error: ParameterError) -> Self {
        Self::from(CoreError::from(error))
    }
}

impl From<DataTypeError> for Error {
    #[inline]
    fn from(error: DataTypeError) -> Self {
        Self::from(CoreError::from(error))
    }
}

impl From<LayoutError> for Error {
    #[inline]
    fn from(error: LayoutError) -> Self {
        Self::from(CoreError::from(error))
    }
}

impl From<BroadcastingError> for Error {
    #[inline]
    fn from(error: BroadcastingError) -> Self {
        Self::from(CoreError::from(error))
    }
}

impl From<ShardingError> for Error {
    #[inline]
    fn from(error: ShardingError) -> Self {
        Self::from(CoreError::from(error))
    }
}

impl From<AxisError> for Error {
    #[inline]
    fn from(error: AxisError) -> Self {
        Self::from(CoreError::from(error))
    }
}

impl From<TypeError> for Error {
    #[inline]
    fn from(error: TypeError) -> Self {
        Self::from(CoreError::from(error))
    }
}

impl From<DimensionError> for Error {
    #[inline]
    fn from(error: DimensionError) -> Self {
        Self::from(TypeError::from(error))
    }
}

impl From<ReferenceError> for Error {
    #[inline]
    fn from(error: ReferenceError) -> Self {
        Self::from(CoreError::from(error))
    }
}

impl From<ProgramError> for Error {
    #[inline]
    fn from(error: ProgramError) -> Self {
        Self::from(CoreError::from(error))
    }
}

impl From<BatchingError> for Error {
    #[inline]
    fn from(error: BatchingError) -> Self {
        Self::from(ProgramError::from(error))
    }
}

impl From<DifferentiationError> for Error {
    #[inline]
    fn from(error: DifferentiationError) -> Self {
        Self::from(ProgramError::from(error))
    }
}

impl From<ShardMapError> for Error {
    #[inline]
    fn from(error: ShardMapError) -> Self {
        Self::from(ProgramError::from(error))
    }
}

impl From<std::io::Error> for Error {
    #[inline]
    fn from(error: std::io::Error) -> Self {
        Self::Io(Arc::new(error))
    }
}

impl From<Error> for ProgramError {
    fn from(error: Error) -> Self {
        match error {
            Error::Core(error) => match *error {
                CoreError::Parameter(error) => error.into(),
                CoreError::DataType(error) => Self::custom(error),
                CoreError::Layout(error) => Self::custom(error),
                CoreError::Broadcasting(error) => Self::custom(error),
                CoreError::Sharding(error) => TypeError::from(error).into(),
                CoreError::Axis(error) => error.into(),
                CoreError::Type(error) => error.into(),
                CoreError::Reference(error) => error.into(),
                CoreError::Program(error) => error,
                CoreError::Custom(error) => Self::Custom(error),
            },
            Error::Pjrt(error) => Self::custom(error),
            Error::Mlir(error) => Self::custom(error),
            Error::Array(error) => Self::custom(*error),
            Error::Lowering(error) => Self::custom(error),
            Error::Compilation(error) => Self::custom(error),
            Error::Kernel(error) => Self::custom(error),
            error @ (Error::KernelCall(_)
            | Error::KernelTuning(_)
            | Error::CompiledKernel(_)
            | Error::DistributedKernel(_)) => {
                // Retain the XLA error and its equality semantics across the program boundary.
                Self::custom(error)
            }
            Error::Execution(error) => Self::custom(error),
            Error::Export(error) => Self::custom(error),
            Error::Runtime(error) => Self::custom(error),
            Error::Session(error) => Self::custom(error),
            error @ (Error::Io(_) | Error::Custom(_)) => {
                // Retain the XLA error and its equality semantics across the program boundary.
                Self::custom(error)
            }
            Error::SizeLimitExceeded { message } => Self::custom(SizeLimitExceeded { message }),
        }
    }
}

/// Size-limit failure carried by [`ProgramError`].
#[derive(Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("{message}")]
struct SizeLimitExceeded {
    message: String,
}

#[cfg(test)]
mod tests {
    use std::error::Error as StandardError;
    use std::hash::DefaultHasher;
    use std::io;

    use pretty_assertions::assert_eq;

    use ryft_kernels::BlockMappingError;

    use crate::BoundarySide;

    use super::*;

    #[test]
    fn test_error_size() {
        // Keep the shared carrier below Clippy's default large-error threshold.
        assert!(size_of::<Error>() < 128, "XLA error occupies {} bytes", size_of::<Error>());
    }

    #[test]
    fn test_error_eq() {
        fn hash(error: &Error) -> u64 {
            let mut hasher = DefaultHasher::new();
            error.hash(&mut hasher);
            hasher.finish()
        }

        // Errors with value equality compare and hash by value.
        let array = Error::from(ArrayError::MissingDefaultDevice);
        let execution = Error::from(ExecutionError::ExecutableClientMismatch);
        assert_eq!(array, Error::from(ArrayError::MissingDefaultDevice));
        assert_eq!(hash(&array), hash(&Error::from(ArrayError::MissingDefaultDevice)));
        assert_eq!(execution, Error::from(ExecutionError::ExecutableClientMismatch));
        assert_eq!(hash(&execution), hash(&Error::from(ExecutionError::ExecutableClientMismatch)));
        assert_ne!(array, execution);
        assert_ne!(
            Error::from(ExecutionError::DonationFlagCountMismatch { expected: 1, actual: 2 }),
            Error::from(ExecutionError::DonationFlagCountMismatch { expected: 1, actual: 3 }),
        );
        assert_eq!(
            Error::SizeLimitExceeded { message: "too large".into() },
            Error::SizeLimitExceeded { message: "too large".into() },
        );

        let invalid_kernel_call = || KernelCallError::Invalid { message: "invalid launch payload".into() };
        let kernel = Error::from(invalid_kernel_call());
        assert_eq!(kernel, Error::from(invalid_kernel_call()));
        assert_eq!(hash(&kernel), hash(&Error::from(invalid_kernel_call())));

        let tuning = Error::from(KernelTuningError::Busy);
        assert_eq!(tuning, Error::from(KernelTuningError::Busy));
        assert_eq!(hash(&tuning), hash(&Error::from(KernelTuningError::Busy)));
        assert_ne!(tuning, Error::from(KernelTuningError::Timeout));

        let invalid_compiled_kernel =
            || Error::from(CompiledKernelError::Invalid { message: "incompatible device".into() });
        let compiled_kernel = invalid_compiled_kernel();
        assert_eq!(compiled_kernel, invalid_compiled_kernel());
        assert_eq!(hash(&compiled_kernel), hash(&invalid_compiled_kernel()));

        let participant =
            |process| Error::from(DistributedKernelError::Participant { process, message: "failed".into() });
        let distributed = participant(1);
        assert_eq!(distributed, participant(1));
        assert_eq!(hash(&distributed), hash(&participant(1)));
        assert_ne!(distributed, participant(2));

        // Opaque sources retain their identity across a clone.
        let compiler = || Error::from(KernelCallError::Compiler(Arc::new(io::Error::other("compiler failure"))));
        let original = compiler();
        assert_eq!(original, original.clone());
        assert_eq!(hash(&original), hash(&original.clone()));
        assert_ne!(original, compiler());

        let io = Error::from(io::Error::other("I/O failure"));
        assert_eq!(io, io.clone());
        assert_eq!(hash(&io), hash(&io.clone()));
        assert_ne!(io, Error::from(io::Error::other("I/O failure")));
        let custom = Error::custom(io::Error::other("extension failure"));
        assert_eq!(custom, custom.clone());
        assert_eq!(hash(&custom), hash(&custom.clone()));
        assert_ne!(custom, Error::custom(io::Error::other("extension failure")));
        assert_ne!(io, custom);
    }

    #[test]
    fn test_error_custom() {
        /// Extension payload that deliberately implements neither equality nor cloning.
        #[derive(Debug, thiserror::Error)]
        #[error("extension rejected input `{input}`")]
        struct ExtensionError {
            /// Exact invalid input retained for typed recovery.
            input: String,
        }

        let error = Error::custom(ExtensionError { input: "sample".into() });
        assert_eq!(error.to_string(), "extension rejected input `sample`");
        assert_eq!(format!("{error:?}"), "Custom(ExtensionError { input: \"sample\" })");
        assert_eq!(error.downcast_custom::<ExtensionError>().unwrap().input, "sample");

        let cloned = error.clone();
        assert!(std::ptr::eq(
            error.downcast_custom::<ExtensionError>().unwrap(),
            cloned.downcast_custom::<ExtensionError>().unwrap(),
        ));
        assert_eq!(error.source().unwrap().to_string(), "extension rejected input `sample`");

        let error = Error::Custom(Arc::new(io::Error::new(io::ErrorKind::PermissionDenied, "extension is unreadable")));
        let payload = error.downcast_custom::<io::Error>().unwrap();
        assert_eq!(payload.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(payload.to_string(), "extension is unreadable");
        assert!(error.downcast_custom::<PjrtError>().is_none());
        assert!(Error::from(ArrayError::MissingDefaultDevice).downcast_custom::<io::Error>().is_none());
        assert!(Error::from(io::Error::other("ordinary I/O failure")).downcast_custom::<io::Error>().is_none());
    }

    #[test]
    fn test_error_from_core_errors() {
        let source = ParameterError::MissingParameters { expected_count: 1, paths: None };
        let original = CoreError::from(BroadcastingError::ParameterError(source.clone()));
        let message = original.to_string();
        let debug = format!("Core({original:?})");
        let boxed = Error::from(original.clone());
        let Error::Core(inner) = &boxed else { unreachable!() };
        assert_eq!(inner.as_ref(), &original);
        assert_eq!(boxed.to_string(), message);
        assert_eq!(format!("{boxed:?}"), debug);
        assert_eq!(boxed.source().unwrap().downcast_ref::<ParameterError>(), Some(&source));

        let cloned = boxed.clone();
        let Error::Core(cloned_inner) = &cloned else { unreachable!() };
        assert_eq!(cloned_inner, inner);
        assert!(!std::ptr::eq(cloned_inner.as_ref(), inner.as_ref()));
        assert_eq!(cloned.to_string(), message);
        assert_eq!(format!("{cloned:?}"), debug);
        assert_eq!(cloned.source().unwrap().downcast_ref::<ParameterError>(), Some(&source));

        let core = Error::from(ProgramError::PoisonedValue);
        assert!(matches!(
            &core,
            Error::Core(core_error) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::PoisonedValue),
            ),
        ));
        assert_eq!(core.to_string(), "encountered poisoned value where a live value was required");
        assert_eq!(format!("{core:?}"), "Core(Program(PoisonedValue))");

        let reference = Error::from(ReferenceError::Frozen);
        assert!(matches!(
            &reference,
            Error::Core(core_error) if matches!(
                core_error.as_ref(),
                CoreError::Reference(ReferenceError::Frozen),
            ),
        ));
        assert_eq!(reference.to_string(), "reference is frozen");

        // Errors of the individual core components convert into the corresponding core error.
        let parameter = ParameterError::MissingParameters { expected_count: 2, paths: None };
        let layout = LayoutError::InvalidLayout { message: "tile is empty".into() };
        let sharding = ShardingError::EmptyMeshAxisName;
        let axis = AxisError::DuplicateAxis { axis: 1 };
        let r#type = TypeError::invalid("type is invalid");
        for (error, expected) in [
            (Error::from(parameter.clone()), CoreError::from(parameter)),
            (Error::from(layout.clone()), CoreError::from(layout)),
            (Error::from(sharding.clone()), CoreError::from(sharding)),
            (Error::from(axis.clone()), CoreError::from(axis)),
            (Error::from(r#type.clone()), CoreError::from(r#type)),
        ] {
            let Error::Core(core_error) = error else { unreachable!() };
            assert_eq!(*core_error, expected);
        }

        let dimension =
            DimensionError::ExtentExceedsBackendWidth { value: i32::MAX as usize + 1, maximum: i32::MAX as usize };
        let error = Error::from(dimension.clone());
        let Error::Core(core_error) = error else { unreachable!() };
        let CoreError::Type(type_error) = *core_error else { unreachable!() };
        assert_eq!(type_error.downcast_custom::<DimensionError>(), Some(&dimension));

        let batching = Error::from(BatchingError::EmptyBatch);
        let Error::Core(core_error) = batching else { unreachable!() };
        let CoreError::Program(program) = *core_error else { unreachable!() };
        assert_eq!(program.downcast_custom::<BatchingError>(), Some(&BatchingError::EmptyBatch));

        let differentiation = Error::from(DifferentiationError::EmptyInput);
        let Error::Core(core_error) = differentiation else { unreachable!() };
        let CoreError::Program(program) = *core_error else { unreachable!() };
        assert_eq!(program.downcast_custom::<DifferentiationError>(), Some(&DifferentiationError::EmptyInput));

        for error in [
            Error::from(BatchingError::Program(ProgramError::PoisonedValue)),
            Error::from(DifferentiationError::Program(ProgramError::PoisonedValue)),
        ] {
            assert!(matches!(
                error,
                Error::Core(core_error) if matches!(
                    core_error.as_ref(),
                    CoreError::Program(ProgramError::PoisonedValue),
                ),
            ));
        }
    }

    #[test]
    fn test_error_from_kernel_error() {
        let kernel_error = KernelError::Mapping(BlockMappingError::RankMismatch { block_rank: 2, array_rank: 3 });
        let error = Error::from(kernel_error.clone());
        assert_eq!(error.to_string(), "block shape has rank 2 but the array has rank 3");
        assert_eq!(error, Error::Kernel(kernel_error.clone()));
        assert_eq!(ProgramError::from(error).downcast_custom::<KernelError>(), Some(&kernel_error));
    }

    #[test]
    fn test_program_error_from_backend_errors() {
        let compilation = CompilationError::ShardingCountMismatch { side: BoundarySide::Input, expected: 2, actual: 1 };
        let error = ProgramError::from(Error::from(compilation.clone()));
        assert_eq!(error.downcast_custom::<CompilationError>(), Some(&compilation));
        assert_eq!(error, ProgramError::from(Error::from(compilation)));
        assert_eq!(ProgramError::from(Error::from(ProgramError::PoisonedValue)), ProgramError::PoisonedValue);

        let source = DimensionError::ExtentExceedsBackendWidth { value: 8, maximum: 7 };
        let backend = ArrayError::InvalidShardDimension { shard_index: 3, dimension: 1, source: source.clone() };
        let error = ProgramError::from(Error::from(backend.clone()));
        assert_eq!(error.downcast_custom::<ArrayError>(), Some(&backend));
        assert_eq!(error, ProgramError::from(Error::from(backend.clone())));
        assert_eq!(error.to_string(), backend.to_string());
        assert_eq!(error.source().unwrap().downcast_ref::<DimensionError>(), Some(&source));

        let backend = ExecutionError::DonationFlagCountMismatch { expected: 1, actual: 2 };
        let error = ProgramError::from(Error::from(backend.clone()));
        assert_eq!(error.downcast_custom::<ExecutionError>(), Some(&backend));
        assert_eq!(error, ProgramError::from(Error::from(backend.clone())));
        assert_eq!(error.to_string(), backend.to_string());
        assert!(error.source().is_none());

        let backend = Error::from(io::Error::other("I/O failure"));
        let error = ProgramError::from(backend.clone());
        assert_eq!(error.downcast_custom::<Error>(), Some(&backend));
        assert_eq!(error.to_string(), "I/O failure");
        assert_eq!(error, ProgramError::from(backend));
        assert_ne!(error, ProgramError::from(Error::from(io::Error::other("I/O failure"))));

        let backend = Error::from(KernelCallError::Invalid { message: "invalid launch payload".into() });
        let error = ProgramError::from(backend.clone());
        assert_eq!(error.downcast_custom::<Error>(), Some(&backend));
        assert_eq!(error.to_string(), "invalid kernel custom call: invalid launch payload");
        assert_eq!(error, ProgramError::from(backend));

        let backend = Error::from(KernelTuningError::Timeout);
        let error = ProgramError::from(backend.clone());
        assert_eq!(error.downcast_custom::<Error>(), Some(&backend));
        assert_eq!(error.to_string(), "kernel tuning time budget expired");
        assert_eq!(error, ProgramError::from(backend));

        for backend in [
            Error::from(CompiledKernelError::Invalid { message: "incompatible device".into() }),
            Error::from(DistributedKernelError::Canceled),
        ] {
            let error = ProgramError::from(backend.clone());
            assert_eq!(error.downcast_custom::<Error>(), Some(&backend));
            assert_eq!(error.to_string(), backend.to_string());
            assert_eq!(error, ProgramError::from(backend));
        }
    }

    #[test]
    fn test_error_from_backend_errors() {
        let pjrt = PjrtError::invalid_argument("runtime rejected input");
        let debug = format!("Pjrt({pjrt:?})");
        let pjrt = Error::from(pjrt);
        assert!(matches!(pjrt, Error::Pjrt(PjrtError::InvalidArgument { .. })));
        assert_eq!(pjrt.to_string(), "runtime rejected input");
        assert_eq!(format!("{pjrt:?}"), debug);

        let mlir = MlirError::invalid_argument("invalid tensor type");
        let debug = format!("Mlir({mlir:?})");
        let mlir = Error::from(mlir);
        assert!(matches!(mlir, Error::Mlir(MlirError::InvalidArgument { .. })));
        assert_eq!(mlir.to_string(), "invalid tensor type");
        assert_eq!(format!("{mlir:?}"), debug);

        let dimension =
            DimensionError::ExtentExceedsBackendWidth { value: i32::MAX as usize + 1, maximum: i32::MAX as usize };
        let cause = ArrayError::InvalidShardDimension { shard_index: 3, dimension: 1, source: dimension.clone() };
        let debug = format!("Array({cause:?})");
        let array = Error::from(cause);
        let Error::Array(inner) = &array else { unreachable!() };
        assert!(matches!(inner.as_ref(),
            ArrayError::InvalidShardDimension { shard_index: 3, dimension: 1, source } if source == &dimension,
        ));
        assert_eq!(array.to_string(), format!("cross-host transfer for shard #3, dimension #1: {dimension}"));
        assert_eq!(format!("{array:?}"), debug);
        assert_eq!(array.source().unwrap().downcast_ref::<DimensionError>(), Some(&dimension));
        assert!(array.downcast_custom::<DimensionError>().is_none());

        let cloned = array.clone();
        assert_eq!(cloned.to_string(), array.to_string());
        assert_eq!(format!("{cloned:?}"), debug);
        assert_eq!(cloned.source().unwrap().downcast_ref::<DimensionError>(), Some(&dimension));

        let lowering = Error::from(LoweringError::InvalidFunctionName { function_name: "bad name".into() });
        assert!(matches!(lowering,
            Error::Lowering(LoweringError::InvalidFunctionName { function_name }) if function_name == "bad name",
        ));

        let compilation =
            Error::from(CompilationError::ShardingCountMismatch { side: BoundarySide::Input, expected: 2, actual: 1 });
        assert!(matches!(
            compilation,
            Error::Compilation(CompilationError::ShardingCountMismatch {
                side: BoundarySide::Input,
                expected: 2,
                actual: 1
            }),
        ));

        let execution = Error::from(ExecutionError::DonationFlagCountMismatch { expected: 2, actual: 1 });
        assert!(matches!(
            execution,
            Error::Execution(ExecutionError::DonationFlagCountMismatch { expected: 2, actual: 1 }),
        ));

        let source = io::Error::new(io::ErrorKind::PermissionDenied, "profile is unreadable");
        let debug = format!("Io({source:?})");
        let error = Error::from(source);
        let cloned = error.clone();
        assert_eq!(error.to_string(), "profile is unreadable");
        assert_eq!(format!("{error:?}"), debug);
        let (Error::Io(original), Error::Io(cloned)) = (error, cloned) else { unreachable!() };
        assert_eq!(original.kind(), io::ErrorKind::PermissionDenied);
        assert!(Arc::ptr_eq(&original, &cloned));
    }
}
