//! Portable export of staged XLA functions, which is the Ryft counterpart of JAX's
//! [`jax.export`](https://docs.jax.dev/en/latest/export/export.html).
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
//!  ExportedFunction + DeviceMesh + structures ──load_exported_function──▶ ExecutableFunction<Input, Output>
//! ```
//!
//! # Artifact
//!
//! A serialized exported function is an envelope that consists of a fixed magic header, the little-endian length of a
//! JSON record, that record, and a payload that holds the module followed by the bytes of the hidden inputs and, for a
//! function exported with a positive Vector-Jacobian Product (VJP) order (i.e., via [`ExportOptions::with_vjp_order`]),
//! by the serialized exported function that computes its VJP, whose own envelope holds the higher orders. The envelope
//! format is shared with the stored executables of [`compilation::persistence`](crate::compilation::persistence). The
//! module is a [StableHLO portable artifact](https://openxla.org/stablehlo/compatibility) for the version that the four
//! week compatibility requirement selects, with the Shardy meshes, shardings, and operations of the module kept as
//! plain MLIR bytecode next to the versioned StableHLO operations, which is what JAX calls mixed serialization. The
//! record holds a schema version and a calling convention version, the StableHLO version of the module, the size and
//! SHA-256 digest of the module, the logical types of all inputs, hidden ones first, and of the outputs with their
//! shared dimension variables, the node and leaf paths of the parameter structures of the public inputs and outputs,
//! the mapping between logical values and executable slots, the effects and runtime requirements, the target platforms,
//! the logical mesh and the device count, the shardings of the inputs and outputs over that logical mesh, whether the
//! module is partitioned by Shardy, the donation flags, the sharding, location in the payload, size, and SHA-256 digest
//! of each hidden input, and the location, size, and SHA-256 digest of the serialized VJP, if any. It names no devices,
//! and the shardings of the module are positional over the mesh, so an exported function runs on whatever devices the
//! mesh that loads it provides.
//!
//! The hidden inputs are the arrays that the staged function captures, followed by the session constants that its
//! lowering binds, as for the functions that a session compiles. Their dense row-major bytes are stored as payload
//! sections rather than as constants of the module, which would grow the module, repeat the data in the body of each
//! platform, and turn sharded data into literals of the full array. An exported function holds each of them on the
//! host as a [`HostConstant`](crate::HostConstant), with its recorded sharding and its digest, which deserialization
//! computes once while it validates the payload. A call of the function inside another function passes them to the
//! caller as host constants, which lowering turns into hidden inputs of the caller rather than into literals, and
//! exporting that caller records their host values as hidden inputs of its own without reading them back from devices.
//!
//! # Calling Convention
//!
//! The export record stores `1` in `calling_convention_version` for Ryft's first executable calling convention.
//! This version specifies the argument and result slots of a function compiled by a [`Session`]. The entry function
//! `main` takes the arrays of the logical inputs that it reads, with the hidden inputs before the public ones and the
//! statically shaped arrays of the zero data type omitted. The remaining arguments are one `i32` extent for each
//! bounded dynamic input dimension, the ordered I/O token when the function has ordered effects, and an `i32` platform
//! index when the module was exported for several platforms. It returns the arrays of the logical outputs, then one
//! `i64` extent for each bounded dynamic output dimension, and then the ordered I/O token. Loading selects the session
//! platform's position among the exported platforms as the platform index, and every execution passes it. Loading
//! also uploads the hidden inputs once with their recorded shardings, and every execution passes them before its
//! public inputs. Hidden inputs are never donated.
//!
//! The Rust structure of the inputs and outputs cannot be rebuilt from recorded data, because a parameter structure
//! also carries fields that are not parameters, the lengths of vectors, and the variants of enums. The caller of
//! [`Session::load_exported_function`] therefore supplies the structures, which loading checks against the recorded
//! paths, and the flat view of one leaf per public input or output is accepted for every exported function. Export
//! follows the options of the staged function, so by default the module drops the inputs that it never reads. The
//! loaded function still takes every declared input and ignores the dropped ones, so its signature is the declared
//! one either way.
//!
//! # Validation
//!
//! Deserialization validates everything that it reads from the record without trusting any of it, because executions
//! trust the result. It checks the versions, the sizes and digests of the module, of the hidden inputs, and of the
//! VJP and that they fill the payload, the VJP itself and that it matches the signature, the platforms, and the mesh
//! of the function, the internal consistency of the contract (i.e., that the slot mapping is the one that the logical
//! types and effects determine, that shardings are over the logical mesh with its axis types, that effects declare
//! their runtime requirements, that the platform index is present exactly when there are several platforms, and that
//! the hidden inputs are static values of their types), and that the StableHLO version is one that this build reads.
//! Loading rejects structures that are neither the recorded ones nor the flat view, a mesh with another device count
//! or logical mesh, a session whose platform is not among the exported platforms, and a Shardy module on a platform
//! without Shardy. It then deserializes the module and checks that the types and boundary shardings of its entry
//! function are those that the contract describes, before compiling it with the compilation options of the session for
//! the devices of the mesh. A module is therefore never compiled for a mesh, platform, or device count that its record
//! does not describe. The body of the module is compiled as it is, so exported functions must come from trusted
//! producers, like any executable code.
//!
//! # Limitations
//!
//! A function cannot be exported in this version when it captures values that are not arrays, when it binds external
//! reference state, when it embeds kernels whose executables depend on facts of the machine, and when it has bounded
//! dynamic shapes and runs on several devices, which Shardy cannot partition. Each case is rejected with its own
//! [`ExportError`]. Whether Shardy partitions the module is decided by the plugin of the exporting session, not by the
//! target platforms, so a module exported from a session whose plugin compiles with Shardy loads only on platforms
//! whose plugins do too. Persistent caching of loaded functions (whose platform index the stored executable format
//! does not record), disabling safety checks, and device count polymorphism are not supported yet.
//!
//! An exported function can also be called inside another function, eagerly, and under transforms through
//! [`ExportedFunction::call`], which binds an [`ExportedCallOperation`](crate::ExportedCallOperation) whose
//! lowering imports the module of the exported function into the module of the caller. Such calls support reverse mode
//! differentiation to the VJP order that the function was exported with and reject forward mode differentiation and
//! batching. The [`operations::calls`](crate::operations::calls) module describes their own limitations.
//!
//! Shape polymorphism differs from JAX by design, because it belongs to the dimension system. JAX exports symbolic
//! dimensions that can be unbounded, carry arithmetic relations between dimensions inside types, and take constraints
//! from the user, and it specializes the module for the concrete shapes of each call. An exported Ryft function keeps
//! the bounded dimension variables of its types with their shared identities and bounds, computes with first-class
//! dimension values rather than with dimension expressions inside types, and checks the extents of its inputs when
//! it runs.
//!
//! [`Session`]: crate::Session
//! [`Session::export_staged_function`]: crate::Session::export_staged_function
//! [`Session::load_exported_function`]: crate::Session::load_exported_function
//! [`Session::compile_staged_function`]: crate::Session::compile_staged_function

use ryft_core::LogicalMesh;

use crate::compilation::BoundarySide;

pub mod functions;
pub mod serialization;

pub use functions::{ExportOptions, ExportedFunction};

/// Represents errors produced while exporting a staged function, reading a serialized [`ExportedFunction`], loading
/// one into a [`Session`](crate::Session), or calling one from another function. [`Self::MeshMismatch`] compares whole
/// logical meshes when a function is loaded and only their topologies when it is called.
#[derive(Clone, Debug, PartialEq, Eq, Hash, thiserror::Error)]
pub enum ExportError {
    #[error("invalid export platforms: {reason}")]
    InvalidPlatforms { reason: String },

    #[error(
        "cannot export a function with {count} capture(s) that are not arrays, because exported functions store only \
         array captures"
    )]
    UnsupportedCaptures { count: usize },

    #[error("cannot export a function with external reference state")]
    UnsupportedReferenceState,

    #[error("cannot export a function that embeds kernels whose executables depend on facts of the machine")]
    UnsupportedKernels,

    #[error(
        "cannot export a function with bounded dynamic shapes on {device_count} devices, because Shardy cannot \
         partition dynamic shapes"
    )]
    UnsupportedDynamicShapes { device_count: usize },

    #[error("failed to encode the exported function: {reason}")]
    EncodingFailed { reason: String },

    #[error("malformed exported function: {reason}")]
    MalformedArtifact { reason: String },

    #[error("truncated exported function: {reason}")]
    TruncatedArtifact { reason: String },

    #[error(
        "unsupported exported function schema version {version}; this build supports version {}",
        serialization::EXPORT_SCHEMA_VERSION
    )]
    UnsupportedSchemaVersion { version: u32 },

    #[error(
        "unsupported exported function calling convention version {version}; this build supports version {}",
        serialization::EXPORT_CALLING_CONVENTION_VERSION
    )]
    UnsupportedCallingConventionVersion { version: u32 },

    #[error(
        "the exported module targets StableHLO version `{version}`, but this build reads the versions from `{minimum}` \
         to `{current}`"
    )]
    UnsupportedStableHloVersion { version: String, minimum: String, current: String },

    #[error("the {side} structure does not match the {side} structure of the exported function: {reason}")]
    StructureMismatch { side: BoundarySide, reason: String },

    #[error("the function was exported for {expected} device(s), but the mesh that loads it has {actual}")]
    DeviceCountMismatch { expected: usize, actual: usize },

    #[error(
        "the function was exported for the logical mesh `{expected}`, which does not match the mesh `{actual}` that \
         loads or calls it"
    )]
    MeshMismatch { expected: LogicalMesh, actual: LogicalMesh },

    #[error(
        "the function was exported for the platforms [{}], which do not include platform `{platform}` of this session",
        .exported_platforms.iter().map(|platform| format!("`{platform}`")).collect::<Vec<_>>().join(", "),
    )]
    UnsupportedPlatform { platform: String, exported_platforms: Vec<String> },

    #[error(
        "the exported module is partitioned by Shardy, which the plugin for platform `{platform}` cannot compile with"
    )]
    UnsupportedShardy { platform: String },
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayType, DataType, DeviceMesh, Dimension, MeshAxis, MeshAxisType, Shape, Sin};

    use crate::sessions::tests::{domain_mesh, f32_vector};
    use crate::tests::cpu_client;
    use crate::{CompilationOptions, Session, StagedFunction, stage};

    use super::*;

    /// Returns a session of a CPU client with one device and a function staged on the mesh `x` of that device, which
    /// computes the elementwise sine of an `f32` vector with four elements.
    pub(super) fn sine_function() -> (Session, StagedFunction<ArrayType, ArrayType>) {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)]));
        let staged = stage::<ArrayType, ArrayType, _>(
            |input| input.sin().unwrap(),
            input_type,
            CompilationOptions::new(domain_mesh(client, "x", 1)),
        )
        .unwrap();
        (session, staged)
    }

    /// Returns a session of a CPU client with one device, the mesh `x` of that device, and a function staged on that
    /// mesh, which adds the captured `f32` vector `[1, 2, 3, 4]` to its input.
    pub(super) fn add_capture_function() -> (Session, DeviceMesh, StagedFunction<ArrayType, ArrayType>) {
        let client = cpu_client(1);
        let session = Session::builder().client(client).build().unwrap();
        let mesh = domain_mesh(client, "x", 1);
        let staged = StagedFunction::<ArrayType, ArrayType>::stage(
            |_, captures, input| Ok(captures[0].clone() + input),
            vec![f32_vector(&session, &mesh, &[1.0, 2.0, 3.0, 4.0])],
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Static(4)])),
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        (session, mesh, staged)
    }

    #[test]
    fn test_export_error_display() {
        assert_eq!(
            ExportError::InvalidPlatforms { reason: "a platform name is empty".to_string() }.to_string(),
            "invalid export platforms: a platform name is empty",
        );
        assert_eq!(
            ExportError::UnsupportedCaptures { count: 2 }.to_string(),
            "cannot export a function with 2 capture(s) that are not arrays, because exported functions store only \
             array captures",
        );
        assert_eq!(
            ExportError::UnsupportedDynamicShapes { device_count: 4 }.to_string(),
            "cannot export a function with bounded dynamic shapes on 4 devices, because Shardy cannot partition \
             dynamic shapes",
        );

        // The messages of unsupported versions name the version that this build supports.
        assert_eq!(
            ExportError::UnsupportedSchemaVersion { version: 2 }.to_string(),
            "unsupported exported function schema version 2; this build supports version 1",
        );
        assert_eq!(
            ExportError::UnsupportedCallingConventionVersion { version: 2 }.to_string(),
            "unsupported exported function calling convention version 2; this build supports version 1",
        );
        assert_eq!(
            ExportError::UnsupportedStableHloVersion {
                version: "999.0.0".to_string(),
                minimum: "1.0.0".to_string(),
                current: "1.13.0".to_string(),
            }
            .to_string(),
            "the exported module targets StableHLO version `999.0.0`, but this build reads the versions from `1.0.0` \
             to `1.13.0`",
        );

        // The messages of mismatches name the side, the meshes, and the platforms that they compare.
        assert_eq!(
            ExportError::StructureMismatch {
                side: BoundarySide::Input,
                reason: "it has 2 leaves, but the exported structure has 3".to_string(),
            }
            .to_string(),
            "the input structure does not match the input structure of the exported function: it has 2 leaves, but the \
             exported structure has 3",
        );
        assert_eq!(
            ExportError::DeviceCountMismatch { expected: 4, actual: 2 }.to_string(),
            "the function was exported for 4 device(s), but the mesh that loads it has 2",
        );
        let expected = LogicalMesh::new(vec![MeshAxis::new("x", 4, MeshAxisType::Auto).unwrap()]).unwrap();
        let actual = LogicalMesh::new(vec![MeshAxis::new("y", 4, MeshAxisType::Auto).unwrap()]).unwrap();
        assert_eq!(
            ExportError::MeshMismatch { expected: expected.clone(), actual: actual.clone() }.to_string(),
            format!(
                "the function was exported for the logical mesh `{expected}`, which does not match the mesh `{actual}` \
                 that loads or calls it",
            ),
        );
        assert_eq!(
            ExportError::UnsupportedPlatform {
                platform: "rocm".to_string(),
                exported_platforms: vec!["cuda".to_string(), "cpu".to_string()],
            }
            .to_string(),
            "the function was exported for the platforms [`cuda`, `cpu`], which do not include platform `rocm` of this \
             session",
        );
        assert_eq!(
            ExportError::UnsupportedShardy { platform: "metal".to_string() }.to_string(),
            "the exported module is partitioned by Shardy, which the plugin for platform `metal` cannot compile with",
        );
    }
}
