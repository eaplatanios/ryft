//! Portable export of staged XLA functions, which is the counterpart of
//! [`jax.export`](https://docs.jax.dev/en/latest/export/export.html) in Ryft.
//!
//! An export turns a [`StagedFunction`](crate::StagedFunction) into an [`ExportedFunction`] that no longer depends on
//! the process, the machine, or the StableHLO revision that produced it. [`Session::export_staged_function`] lowers the
//! staged function for one or several target platforms, which [`ExportOptions`] lists, and records the StableHLO module
//! together with the contract by which callers invoke it. [`ExportedFunction::serialize`] writes it as bytes, which
//! another process reads back with [`ExportedFunction::deserialize`], and [`Session::load_exported_function`] compiles
//! it for a [`DeviceMesh`](ryft_core::DeviceMesh) of that session into an
//! [`ExecutableFunction`](crate::ExecutableFunction) whose results equal those of compiling the staged function
//! directly through [`Session::compile_staged_function`]. There is no global export function, because a function
//! without captures has no input from which to recover a session.
//!
//! ```text
//!  StagedFunction ──export_staged_function──▶ ExportedFunction ──serialize──▶ bytes
//!                                                     ▲                         │
//!                                                     └───────deserialize───────┘
//!  ExportedFunction + DeviceMesh ──load_exported_function──▶ ExecutableFunction<Vec<ArrayType>, Vec<ArrayType>>
//! ```
//!
//! # Artifact
//!
//! A serialized exported function is an envelope that consists of a fixed magic header, the little-endian length of a
//! JSON record, that record, and the module. The envelope format is shared with the stored executables of
//! [`compilation::persistence`](crate::compilation::persistence). The module is a
//! [StableHLO portable artifact](https://openxla.org/stablehlo/compatibility) for the version that the four week
//! compatibility requirement selects, as JAX uses, with the Shardy meshes, shardings, and operations of the module kept
//! as plain MLIR bytecode next to the versioned StableHLO operations, which is what JAX calls mixed serialization. The
//! record holds a schema version and a calling convention version, both of which are 1 in this version of Ryft, the
//! StableHLO version of the module, the size and SHA-256 digest of the module, the logical input and output types with
//! their shared dimension variables, the mapping between logical values and executable slots, the effects and runtime
//! requirements, the target platforms, the logical mesh and the device count, the shardings of the inputs and outputs
//! over that logical mesh, whether the module is partitioned by Shardy, and the donation flags. It names no devices,
//! and the shardings of the module are positional over the mesh, so an exported function runs on whatever devices
//! the mesh that loads it provides, as the exported functions of JAX do.
//!
//! # Calling Convention
//!
//! Calling convention 1 is the executable boundary of the compiled functions of a [`Session`]. The entry function
//! `main` of the module takes the arrays of the logical inputs that it reads, in logical order and without the
//! statically shaped arrays of the zero data type, then one `i32` extent for each bounded dynamic dimension of those
//! inputs, then the ordered I/O token when the function has ordered effects, and then the index of the platform that
//! executes the module, as an `i32` scalar, when it was exported for several platforms. It returns the arrays of the
//! logical outputs, then one `i64` extent for each bounded dynamic dimension of those outputs, and then the ordered
//! I/O token. Loading selects the position of the platform of the session among the exported platforms as the
//! platform index, and every execution passes it.
//!
//! A loaded function takes and returns flat [`Vec`]s of arrays in logical order, because the Rust structure of the
//! inputs and outputs is not recorded. Export follows the options of the staged function, so by default the module
//! drops the inputs that it never reads (refer to [`Options::with_keep_unused`](crate::Options::with_keep_unused)),
//! as JAX records the indices of the arguments that it keeps. The loaded function still takes every declared input
//! and ignores the dropped ones, so its signature is the declared one either way.
//!
//! # Validation
//!
//! Deserialization validates everything that it reads from the record without trusting any of it, because executions
//! trust the result. It checks the versions, the size and digest of the module, the internal consistency of the
//! contract (i.e., that the slot mapping is the one that the logical types and effects determine, that shardings are
//! over the logical mesh, that effects declare their runtime requirements, and that the platform index is present
//! exactly when there are several platforms), and that the StableHLO version is one that this build reads. Loading
//! rejects a mesh with another device count or logical mesh, a session whose platform is not among the exported
//! platforms, and a Shardy module on a platform without Shardy. It then deserializes the module and checks that the
//! types and boundary shardings of its entry function are those that the contract describes, before compiling it with
//! the compilation options of the session for the devices of the mesh. A module is therefore never compiled for a
//! mesh, platform, or device count that its record does not describe. The body of the module is compiled as it is,
//! so exported functions must come from trusted producers, like any executable code.
//!
//! # Limitations
//!
//! A function cannot be exported in this version when it has captures, when its lowering binds session constants,
//! when it binds external reference state, when it embeds kernels whose executables depend on facts of the machine,
//! and when it has bounded dynamic shapes and runs on several devices, which Shardy cannot partition. Each case is
//! rejected with its own [`ExportError`]. Calling an exported function inside another compiled function, structured
//! signatures, exporting derivatives, shape polymorphism, persistent caching of loaded functions (whose platform index
//! the stored executable format does not record), disabling safety checks, and device count polymorphism are not
//! supported yet.
//!
//! [`Session`]: crate::Session
//! [`Session::export_staged_function`]: crate::Session::export_staged_function
//! [`Session::load_exported_function`]: crate::Session::load_exported_function
//! [`Session::compile_staged_function`]: crate::Session::compile_staged_function

// TODO(eaplatanios): Review this module.

use ryft_core::LogicalMesh;

pub mod functions;
pub mod serialization;

pub use functions::{ExportOptions, ExportedFunction};

use serialization::{EXPORT_CALLING_CONVENTION_VERSION, EXPORT_SCHEMA_VERSION};

/// Represents errors produced while exporting a staged function, reading a serialized [`ExportedFunction`], or loading
/// one into a [`Session`](crate::Session).
#[derive(Clone, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum ExportError {
    #[error("malformed exported function: {reason}")]
    MalformedArtifact { reason: String },

    #[error("truncated exported function: {reason}")]
    TruncatedArtifact { reason: String },

    #[error(
        "unsupported exported function schema version {version}; this build supports version {}",
        EXPORT_SCHEMA_VERSION
    )]
    UnsupportedSchemaVersion { version: u32 },

    #[error(
        "unsupported exported function calling convention version {version}; this build supports version {}",
        EXPORT_CALLING_CONVENTION_VERSION
    )]
    UnsupportedCallingConventionVersion { version: u32 },

    #[error(
        "the exported module targets StableHLO version `{version}`, but this build reads the versions from `{minimum}` \
         to `{current}`"
    )]
    UnsupportedStableHloVersion { version: String, minimum: String, current: String },

    #[error("invalid export platforms: {reason}")]
    InvalidPlatforms { reason: String },

    #[error(
        "the function was exported for the platforms [{}], which do not include platform `{platform}` of this session",
        .platforms.iter().map(|platform| format!("`{platform}`")).collect::<Vec<_>>().join(", "),
    )]
    UnsupportedPlatform { platform: String, platforms: Vec<String> },

    #[error("the function was exported for {expected} device(s), but the mesh that loads it has {actual}")]
    DeviceCountMismatch { expected: usize, actual: usize },

    #[error("the function was exported for the logical mesh `{expected}`, but the mesh that loads it is `{actual}`")]
    MeshMismatch { expected: LogicalMesh, actual: LogicalMesh },

    #[error(
        "the exported module is partitioned by Shardy, which the plugin for platform `{platform}` cannot compile with"
    )]
    UnsupportedShardy { platform: String },

    #[error("cannot export a function with {count} capture(s), because exported functions take no captures")]
    UnsupportedCaptures { count: usize },

    #[error(
        "cannot export a function whose lowering binds {count} session constant(s), because exported functions take no \
         captures"
    )]
    UnsupportedSessionConstants { count: usize },

    #[error("cannot export a function with external reference state")]
    UnsupportedReferenceState,

    #[error("cannot export a function that embeds kernels whose executables depend on facts of the machine")]
    UnsupportedKernels,

    #[error(
        "cannot export or load a function with bounded dynamic shapes on {device_count} devices, because Shardy cannot \
         partition dynamic shapes"
    )]
    UnsupportedDynamicMultiDevice { device_count: usize },
}

#[cfg(test)]
mod tests {
    use ryft_core::{ArrayType, DataType, Dimension, Shape, Sin};

    use crate::sessions::tests::domain_mesh;
    use crate::tests::cpu_client;
    use crate::{Options, Session, StagedFunction};

    /// Returns a session of a CPU client with one device and a function staged on the mesh `x` of that device, which
    /// computes the elementwise sine of an `f32` vector with four elements.
    pub(super) fn sine_function() -> (Session, StagedFunction<ArrayType, ArrayType>) {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let staged = crate::stage::<_, ArrayType, ArrayType>(
            |input| input.sin().unwrap(),
            input_type,
            Options::new(domain_mesh(client, "x", 1)),
        )
        .unwrap();
        (session, staged)
    }
}
