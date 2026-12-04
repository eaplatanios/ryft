//! Compilation of staged programs for the XLA [`Session`](crate::Session). This module mirrors
//! [`ryft_core::compilation`]. [`functions`] holds the typed entry points (i.e., [`stage`], [`compile`], and [`jit`])
//! and the function handles that they return. [`domains`] implements the lifecycle of [`ryft_core::CompilationDomain`]
//! for the session, which lowers a staged program into a [`LoweredProgram`] and compiles it into a [`CompiledProgram`],
//! both of which are defined in [`programs`] together with the invocation contract that they share. [`placements`]
//! holds the rules by which lowering places the inputs, the captures, and the outputs of an executable. [`options`]
//! configures a compilation, [`keys`] identifies retained specializations and cached artifacts, [`persistence`]
//! serializes compiled programs, [`analysis`] exposes compiler diagnostics, and [`profile_guided`] based on a
//! function from execution profiles. Compilation and StableHLO export share placement preparation and analysis
//! through the [`lowering`](crate::lowering) module.

use std::fmt::{Display, Formatter};

use ryft_core::{CALL_OPERATION_NAME, Device, DeviceMesh, PLACE_OPERATION_NAME};

pub mod analysis;
pub mod domains;
pub mod functions;
pub mod keys;
pub mod options;
pub mod persistence;
pub mod placements;
pub mod profile_guided;
pub mod programs;

pub use analysis::{AnalysisValue, CompilationAnalysis, MemoryAnalysis, OptimizedProgram};
pub use functions::{
    CompileTracer, CompiledFunction, CompiledFunctionDispatcher, ExecutableFunction, StagedFunction,
    StatefulCompileTracer, StatefulCompiledFunction, StatefulCompiledFunctionDispatcher, StatefulValue, compile,
    compile_statefully, infer_output_types, jit, jit_statefully, stage,
};
pub use keys::{CompilationKey, DispatchKey};
pub use options::{CompilationOptions, FeedbackDirectedProfile, InputExtentBucketing, SessionCompilationOptions};
pub use placements::with_input_shardings;
pub use profile_guided::{
    AdaptiveProfileGuidedFunction, AdaptiveProfileGuidedOptions, AdaptiveProfileGuidedState,
    AdaptiveProfileGuidedStatistics,
};
pub use programs::{CompiledProgram, LoweredProgram, ProgramInvocationMetadata};

/// Errors from validating compilation [`CompilationOptions`] and program boundaries, checking executable compatibility,
/// encoding or restoring compilation artifacts, and interpreting [`CompilationAnalysis`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum CompilationError {
    #[error("invalid compilation options: {reason}")]
    InvalidOptions { reason: String },

    #[error("unsupported XLA reference ABI: {reason}")]
    UnsupportedReferenceAbi { reason: String },

    #[error("invalid {side} sharding count; expected {expected} but got {actual}")]
    ShardingCountMismatch { side: ProgramBoundarySide, expected: usize, actual: usize },

    #[error(
        "the sharding of {position} splits dimension {dimension} of extent {extent} into {shard_count} shards, but \
         the boundary of an executable requires shards of equal extent, while XLA pads the last shards of an uneven \
         split"
    )]
    UnevenBoundarySharding { position: ProgramBoundaryPosition, dimension: usize, extent: usize, shard_count: usize },

    #[error("device {device} is not visible to the compilation target")]
    UnknownTargetDevice { device: Device },

    #[error(
        "cannot `{}` a value on the devices [{}] of mesh `{}` inside a program compiled for the devices [{}] of mesh \
         `{}`",
        PLACE_OPERATION_NAME,
        .target.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
        .target.logical_mesh(),
        .program_mesh.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
        .program_mesh.logical_mesh(),
    )]
    PlacementMeshMismatch { target: DeviceMesh, program_mesh: DeviceMesh },

    #[error(
        "cannot `{}` a value on the device {} inside a program compiled for the devices [{}] of mesh `{}`",
        PLACE_OPERATION_NAME,
        .device,
        .program_mesh.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
        .program_mesh.logical_mesh(),
    )]
    PlacementDeviceMismatch { device: Device, program_mesh: DeviceMesh },

    #[error(
        "cannot `{}` a function compiled for the devices [{}] of mesh `{}` inside a program compiled for the devices \
         [{}] of mesh `{}`",
        CALL_OPERATION_NAME,
        .callee.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
        .callee.logical_mesh(),
        .program_mesh.devices().iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
        .program_mesh.logical_mesh(),
    )]
    CalleeMeshMismatch { callee: DeviceMesh, program_mesh: DeviceMesh },

    #[error("incompatible XLA executable: {reason}")]
    IncompatibleExecutable { reason: String },

    #[error(
        "incompatible XLA executable: executable {side} {index} uses memory kind `{actual}` but its type declares \
         `{expected}`"
    )]
    ExecutableMemoryKindMismatch { side: ProgramBoundarySide, index: usize, expected: String, actual: String },

    #[error("failed to encode compilation data: {reason}")]
    EncodingFailed { reason: String },

    #[error("invalid persistent XLA executable: {reason}")]
    InvalidPersistentExecutable { reason: String },

    #[error("invalid XLA compilation analysis: {reason}")]
    InvalidAnalysis { reason: String },
}

/// The input or output side of a compiled program's boundary.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ProgramBoundarySide {
    /// Inputs to the program.
    Input,

    /// Outputs from the program.
    Output,
}

impl Display for ProgramBoundarySide {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input => formatter.write_str("input"),
            Self::Output => formatter.write_str("output"),
        }
    }
}

/// A value whose sharding is checked at the program boundary. Each index is zero-based within its own group.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ProgramBoundaryPosition {
    /// An input in the public signature.
    Input(usize),

    /// An output in the public signature.
    Output(usize),

    /// An explicit capture of the program.
    Capture(usize),

    /// An array retained as a session constant.
    RetainedArray(usize),
}

impl Display for ProgramBoundaryPosition {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input(index) => write!(formatter, "input {index}"),
            Self::Output(index) => write!(formatter, "output {index}"),
            Self::Capture(index) => write!(formatter, "capture {index}"),
            Self::RetainedArray(index) => write!(formatter, "retained array {index}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use ryft_core::{ArrayType, FlatProgram, Placeholder, ProgramBuilder, ReferenceReadOperation, ReferenceType};

    use crate::{Constant, Operation, Session, Type};

    /// Builds a flat program that reads and returns one externally supplied reference.
    pub(super) fn external_reference_read_program(referent_type: ArrayType) -> FlatProgram<Session> {
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let reference = builder.add_input(Type::Reference(ReferenceType::new(referent_type)));
        let output =
            builder.add_instruction(ReferenceReadOperation::new(), Vec::new(), vec![reference], None).unwrap()[0];
        builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![output], vec![Placeholder], vec![Placeholder])
            .unwrap()
    }
}
