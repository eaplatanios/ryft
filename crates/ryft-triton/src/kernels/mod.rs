//! Compiles verified Ryft kernels to NVIDIA PTX or AMD HSA code objects through typed Triton IR (TTIR).
//!
//! Pass a [`Compiler`], [`Target`], [`Options`] and [`KernelSchedule`](ryft_kernels::KernelSchedule) to
//! [`VerifiedKernel::compile`](ryft_kernels::VerifiedKernel::compile). The compiler checks that it can implement the
//! kernel's semantics, builds TTIR and invokes the linked native compiler without creating a GPU context.
//!
//! Triton admits static dense F16, BF16, F32, I32 and U32 arrays, masked windows, private F32 scratch, reductions,
//! bounded control flow, sequential grid axes, and in-place and atomic updates. It inserts workgroup barriers for
//! supported cross-thread accesses. F16, BF16 and F32 dot products accumulate in F32. Unsupported effects fail before
//! native compilation.
//!
//! The resulting [`CompiledKernel`] owns its [`Artifact`] and records the logical parameter types in launch order.
//! Execution uses the corresponding platform runtime. To check compatibility at deployment without probing the native
//! toolchain, pass the [configuration key](CompiledKernel::configuration_key) to [`Compiler::from_configuration`].

use ryft_core::{ArrayType, InstructionId, ProgramError, Provenance, TypeError};
use ryft_kernels::{KERNEL_ANALYSIS_SHA256, KernelInstructionLocation};
use ryft_macros::sources_sha256;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Configuration, portable admission, native compilation and artifact failures.
#[derive(Debug, Error)]
pub enum Error {
    #[error("{source} at {location}")]
    Instruction {
        /// Exact instruction and its recorded source scopes.
        location: KernelInstructionLocation,

        /// Original compiler diagnostic.
        #[source]
        source: Box<Self>,
    },

    #[error("invalid Triton configuration: {message}")]
    Invalid { message: String },

    #[error("triton compiler is unavailable: {message}")]
    Unavailable { message: String },

    #[error("compiler installation differs from the qualified source and toolchain contract")]
    IncompatibleVersions,

    #[error("triton cannot lower `{operation}`: {reason}")]
    Unsupported {
        /// Canonical operation name.
        operation: &'static str,

        /// Missing semantic contract.
        reason: String,
    },

    #[error("triton compilation failed: {message}")]
    Compilation {
        /// Bounded native diagnostics.
        message: String,
    },

    #[error("triton compilation cancelled")]
    Cancelled,

    #[error("invalid Triton artifact: {message}")]
    Artifact { message: String },

    #[error(transparent)]
    Json(#[from] serde_json::Error),

    #[error(transparent)]
    Mlir(#[from] ryft_mlir::Error),

    #[error(transparent)]
    Program(#[from] ProgramError),

    #[error(transparent)]
    Type(#[from] TypeError),

    #[error(transparent)]
    Cuda(#[from] ryft_cuda::Error),

    #[error(transparent)]
    Rocm(#[from] ryft_rocm::Error),
}

impl Error {
    /// Extracts the original compiler error once its location has been recorded separately.
    fn into_cause(self) -> Self {
        match self {
            Self::Instruction { source, .. } => *source,
            error => error,
        }
    }

    /// Preserves the innermost failing instruction when an enclosing control-flow operation propagates its error.
    fn at_instruction(self, instruction: InstructionId, provenance: &Provenance) -> Self {
        match self {
            Self::Instruction { .. } => self,
            source => Self::Instruction {
                location: KernelInstructionLocation::new(instruction, provenance.clone()),
                source: Box::new(source),
            },
        }
    }
}

mod compiler;
mod lowering;

pub use compiler::Compiler;

// TODO(eaplatanios): Review this module.

/// Returns the hexadecimal SHA-256 digest of this Triton compiler's non-test Rust sources and the
/// [shared kernel analyses](KERNEL_ANALYSIS_SHA256). Compiler configurations record native tool versions separately.
pub fn lowering_sha256() -> String {
    lowering_sha256_with_analysis(KERNEL_ANALYSIS_SHA256)
}

/// Version of the typed lowering, native bridge and physical argument contract.
///
/// This version stays at 1 until the first release of this crate, and unreleased format changes reuse it. Recorded
/// configurations from earlier development builds are rejected by their contents (e.g., their source revisions), not by
/// this number. After the first release, every incompatible change to the recorded configuration increments it.
pub const COMPILER_SCHEMA_VERSION: u32 = 1;

/// Source revision that owns the native pipeline and its Triton patches.
pub const XLA_VERSION: &str = ryft_xla_sys::XLA_COMMIT;

/// Triton revision selected by the pinned XLA workspace.
pub const TRITON_VERSION: &str = ryft_xla_sys::TRITON_COMMIT;

/// GPU architecture for compilation. Admission validates the target without creating a runtime context.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Target {
    /// NVIDIA CUDA compute capability accepted by the pinned Triton lowering (i.e., `8.0`, `10.0` or `12.1`).
    Cuda {
        /// Major compute capability.
        major: u32,

        /// Minor compute capability.
        minor: u32,
    },

    /// AMD GPU architecture accepted by the pinned Triton lowering (i.e., `gfx90a` or `gfx942`).
    Rocm {
        /// Exact processor name, without feature overrides.
        architecture: String,
    },
}

impl Target {
    /// Checks the source and compiler-qualified architecture set.
    pub(crate) fn validate(&self) -> Result<(), Error> {
        match self {
            Self::Cuda { major, minor } if matches!((*major, *minor), (8, 0) | (10, 0) | (12, 1)) => Ok(()),
            Self::Cuda { major, minor } => {
                Err(Error::Invalid { message: format!("unqualified CUDA compute capability `{major}.{minor}`") })
            }

            // The HIP launcher can also load prebuilt `gfx908` images. Triton cannot lower to that processor.
            Self::Rocm { architecture } if matches!(architecture.as_str(), "gfx90a" | "gfx942") => Ok(()),
            Self::Rocm { architecture } => {
                Err(Error::Invalid { message: format!("unqualified ROCm architecture `{architecture}`") })
            }
        }
    }
}

/// Compiler options for a [`Target`]. The warp count affects generated code. The size limits can change whether
/// admission or compilation succeeds, so the [configuration key](CompiledKernel::configuration_key) records them
/// alongside the warp count. The [schedule](ryft_kernels::KernelSchedule) selects the pipeline depth, which defaults to
/// two stages.
#[derive(Clone, Debug)]
pub struct Options {
    /// Requested warps per program. Native compilation may require additional warps.
    warp_count: u32,

    /// Work budget for constructing TTIR.
    maximum_instructions: usize,

    /// Maximum physical elements in any power-of-two tile.
    maximum_tile_elements: usize,

    /// Maximum native artifact size.
    maximum_artifact_bytes: usize,

    /// Maximum bytes retained from native diagnostics.
    maximum_diagnostic_bytes: usize,
}

impl Options {
    /// Requests `count` warps per program. The default is four.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] unless `count` is one, two, four or eight.
    pub fn with_warp_count(mut self, count: u32) -> Result<Self, Error> {
        if !matches!(count, 1 | 2 | 4 | 8) {
            return Err(Error::Invalid { message: "warp count must be one, two, four or eight".into() });
        }

        self.warp_count = count;
        Ok(self)
    }

    /// Limits TTIR construction work and the number of physical elements in any tile. Both limits default to 65,536.
    ///
    /// The `instructions` budget counts parameters, grid axes, atoms, instructions, literal elements, reference
    /// transforms and inserted barriers as lowering proceeds. A single instruction may emit multiple TTIR operations.
    /// The `tile_elements` limit applies after rounding each tile extent up to a power of two.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if either limit is zero, `instructions` exceeds 1,000,000 or `tile_elements` exceeds
    /// 1,048,576.
    pub fn with_construction_limits(mut self, instructions: usize, tile_elements: usize) -> Result<Self, Error> {
        if instructions == 0 || tile_elements == 0 || instructions > 1_000_000 || tile_elements > 1_048_576 {
            return Err(Error::Invalid {
                message: "construction limits must be positive and at most one million instructions \
                          and 1048576 tile elements"
                    .into(),
            });
        }

        self.maximum_instructions = instructions;
        self.maximum_tile_elements = tile_elements;
        Ok(self)
    }

    /// Limits the native artifact and diagnostic sizes in bytes. The defaults are 64 MiB for the artifact and 1 MiB for
    /// diagnostics. Exceeding either limit during native compilation fails the request.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if either limit is zero, `artifact_bytes` exceeds 256 MiB or `diagnostic_bytes`
    /// exceeds 8 MiB.
    pub fn with_output_limits(mut self, artifact_bytes: usize, diagnostic_bytes: usize) -> Result<Self, Error> {
        if artifact_bytes == 0
            || diagnostic_bytes == 0
            || artifact_bytes > 256 * 1024 * 1024
            || diagnostic_bytes > 8 * 1024 * 1024
        {
            return Err(Error::Invalid {
                message: "output limits must be positive and at most 256 MiB for artifacts and 8 MiB for diagnostics"
                    .into(),
            });
        }

        self.maximum_artifact_bytes = artifact_bytes;
        self.maximum_diagnostic_bytes = diagnostic_bytes;
        Ok(self)
    }

    /// Returns the requested number of warps per program.
    pub fn warp_count(&self) -> u32 {
        self.warp_count
    }

    /// Returns the work budget described by [`Self::with_construction_limits`].
    pub fn maximum_instructions(&self) -> usize {
        self.maximum_instructions
    }

    /// Returns the physical tile element limit.
    pub fn maximum_tile_elements(&self) -> usize {
        self.maximum_tile_elements
    }

    /// Returns the maximum artifact size in bytes.
    pub fn maximum_artifact_bytes(&self) -> usize {
        self.maximum_artifact_bytes
    }

    /// Returns the diagnostic capture limit in bytes.
    pub fn maximum_diagnostic_bytes(&self) -> usize {
        self.maximum_diagnostic_bytes
    }
}

impl Default for Options {
    fn default() -> Self {
        Self {
            warp_count: 4,
            maximum_instructions: 65_536,
            maximum_tile_elements: 65_536,
            maximum_artifact_bytes: 64 * 1024 * 1024,
            maximum_diagnostic_bytes: 1024 * 1024,
        }
    }
}

/// Validated device image and launch ABI owned by the corresponding runtime adapter.
#[derive(Clone, Debug)]
pub enum Artifact {
    /// NVIDIA PTX artifact.
    Cuda(ryft_cuda::CudaKernelArtifact),

    /// AMD HSA code object.
    Rocm(ryft_rocm::RocmKernelArtifact),
}

/// Validated concrete producer output. Each logical parameter corresponds to one physical global pointer.
#[derive(Clone, Debug)]
pub struct CompiledKernel {
    /// Immutable concrete image and physical ABI.
    artifact: Artifact,

    /// Canonical parameter types, in physical pointer order.
    parameter_types: Vec<ArrayType>,

    /// Exact portable definition identity.
    semantic_key: String,

    /// Compiler, target, options and schedule identity verified during compilation.
    configuration_key: Vec<u8>,

    /// Bounded native diagnostics.
    diagnostics: String,
}

impl CompiledKernel {
    /// Returns the concrete artifact used by its platform launcher.
    pub fn artifact(&self) -> &Artifact {
        &self.artifact
    }

    /// Returns logical parameter types in physical argument order.
    pub fn parameter_types(&self) -> &[ArrayType] {
        &self.parameter_types
    }

    /// Returns the portable definition identity.
    pub fn semantic_key(&self) -> &str {
        &self.semantic_key
    }

    /// Returns exact compiler, target, options and schedule identity.
    pub fn configuration_key(&self) -> &[u8] {
        &self.configuration_key
    }

    /// Returns the compiler's bounded diagnostics.
    pub fn diagnostics(&self) -> &str {
        &self.diagnostics
    }
}

/// Hashes the two fixed-width hexadecimal source digests in compiler and analysis order.
fn lowering_sha256_with_analysis(analysis: &str) -> String {
    let local = sources_sha256!(
        include_str!("mod.rs"),
        include_str!("lowering/mod.rs"),
        include_str!("lowering/arrays.rs"),
        include_str!("lowering/memory.rs"),
        include_str!("compiler.rs")
    );
    let digest = Sha256::new().chain_update(local).chain_update(analysis).finalize();
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::DataType;
    use ryft_cuda::{
        CudaArtifactFormat, CudaKernelAbi, CudaKernelArtifact, CudaKernelLaunchDimensions, CudaKernelParameterType,
    };
    use serde_json::{Value, json};

    use super::*;

    /// Recorded schema 1 configuration of the subprocess compiler at `7197043f1`, including its protocol and executable
    /// hash. The linked compiler reuses schema 1 for a different record until the first release.
    pub(crate) fn historical_configuration() -> Value {
        json!({
            "schema": 1,
            "versions": {
                "schema": 1, "protocol": 1, "xla": "eb6b90ed013f511eca088c52f541f3c0819f919e",
                "jax": "a7606f995e1a92707cbeb257e487fa53e7abe84b", "triton": "a77e7c793abc0d0c923a9afb275058e2fe57a198",
                "rocm_device_libs": "53996464fa8d94b182ac4aaa7dc3a109ab524f45",
                "cuda_toolkit_version": 13020, "assembler_version": "13.0.88",
            },
            "executable_sha256": "a".repeat(64), "target": Target::Cuda { major: 12, minor: 1 }, "warp_count": 4,
            "pipeline_stages": 2, "maximum_scratch_bytes": null,
        })
    }

    /// Linked source and toolchain versions for the CUDA 13.4 compiler fixture.
    pub(super) fn versions() -> Value {
        json!({
            "schema": COMPILER_SCHEMA_VERSION, "xla": XLA_VERSION, "jax": ryft_xla_sys::JAX_COMMIT,
            "triton": TRITON_VERSION, "rocm_device_libs": "53996464fa8d94b182ac4aaa7dc3a109ab524f45",
            "cuda_available": true, "rocm_available": true, "cuda_toolkit_version": 13040,
            "assembler_version": "13.0.88",
        })
    }

    /// Recorded configuration for the default options and schedule on CUDA compute capability 12.1.
    pub(crate) fn recorded_configuration() -> Value {
        json!({
            "schema": COMPILER_SCHEMA_VERSION, "versions": versions(), "lowering_sha256": lowering_sha256(),
            "target": Target::Cuda { major: 12, minor: 1 }, "warp_count": 4,
            "pipeline_stages": 2, "maximum_scratch_bytes": null,
            "limits": {
                "maximum_instructions": 65_536, "maximum_tile_elements": 65_536,
                "maximum_artifact_bytes": 67_108_864, "maximum_diagnostic_bytes": 1_048_576,
            },
        })
    }

    /// Constructs CUDA metadata for the supplied logical boundary without invoking a compiler or GPU runtime.
    pub(crate) fn fixture_output(semantic_key: String, parameter_types: Vec<ArrayType>) -> CompiledKernel {
        CompiledKernel {
            artifact: Artifact::Cuda(
                CudaKernelArtifact::new(
                    CudaArtifactFormat::Ptx,
                    b".version 9.0".to_vec(),
                    "ryft_kernel",
                    "sm_121",
                    CudaKernelLaunchDimensions::new([1; 3], [128, 1, 1], 0).unwrap(),
                    CudaKernelAbi::new(
                        "triton global pointers",
                        1,
                        vec![CudaKernelParameterType::DevicePointer; parameter_types.len()],
                    )
                    .unwrap(),
                )
                .unwrap(),
            ),
            parameter_types,
            semantic_key,
            configuration_key: vec![1, 2],
            diagnostics: "diagnostic".into(),
        }
    }

    /// Returns a single-parameter kernel for the [`CompiledKernel`] accessor tests.
    fn output() -> CompiledKernel {
        fixture_output("semantic".into(), vec![ArrayType::new_static(DataType::F32, [1])])
    }

    #[test]
    fn test_lowering_sha256() {
        let mut expected_hash = Sha256::new();
        for source in [
            include_str!("mod.rs"),
            include_str!("lowering/mod.rs"),
            include_str!("lowering/arrays.rs"),
            include_str!("lowering/memory.rs"),
            include_str!("compiler.rs"),
        ] {
            let normalized = source.replace("\r\n", "\n");
            let production = match normalized.find("\n#[cfg(test)]\n") {
                Some(index) => &normalized[..index + 1],
                None => normalized.as_str(),
            };
            expected_hash.update((production.len() as u64).to_le_bytes());
            expected_hash.update(production.as_bytes());
        }

        let local: String = expected_hash.finalize().iter().map(|byte| format!("{byte:02x}")).collect();
        let digest = Sha256::digest(format!("{local}{KERNEL_ANALYSIS_SHA256}"));
        let expected: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(lowering_sha256(), expected);
        assert_ne!(lowering_sha256(), lowering_sha256_with_analysis(&"0".repeat(64)));
    }

    #[test]
    fn test_target_validate() {
        for (major, minor) in [(8, 0), (10, 0), (12, 1)] {
            Target::Cuda { major, minor }.validate().unwrap();
        }

        for (major, minor) in [(9, 0), (10, 1)] {
            assert!(matches!(
                Target::Cuda { major, minor }.validate(),
                Err(Error::Invalid { message })
                    if message == format!("unqualified CUDA compute capability `{major}.{minor}`"),
            ));
        }

        for architecture in ["gfx90a", "gfx942"] {
            Target::Rocm { architecture: architecture.into() }.validate().unwrap();
        }

        for architecture in ["gfx908", "gfx942:xnack+"] {
            assert!(matches!(
                Target::Rocm { architecture: architecture.into() }.validate(),
                Err(Error::Invalid { message })
                    if message == format!("unqualified ROCm architecture `{architecture}`"),
            ));
        }
    }

    #[test]
    fn test_options_with_warp_count() {
        assert_eq!(Options::default().with_warp_count(8).unwrap().warp_count(), 8);

        assert!(matches!(Options::default().with_warp_count(3), Err(Error::Invalid { message })
            if message == "warp count must be one, two, four or eight"));
    }

    #[test]
    fn test_options_with_construction_limits() {
        let options = Options::default().with_construction_limits(1_000_000, 1_048_576).unwrap();
        assert_eq!((options.maximum_instructions(), options.maximum_tile_elements()), (1_000_000, 1_048_576));

        for (instructions, elements) in [(0, 1), (1, 0), (1_000_001, 1), (1, 1_048_577)] {
            assert!(matches!(
                Options::default().with_construction_limits(instructions, elements),
                Err(Error::Invalid { message })
                    if message == "construction limits must be positive and at most one million instructions \
                                   and 1048576 tile elements"
            ));
        }
    }

    #[test]
    fn test_options_with_output_limits() {
        let options = Options::default().with_output_limits(256 * 1024 * 1024, 8 * 1024 * 1024).unwrap();
        assert_eq!(
            (options.maximum_artifact_bytes(), options.maximum_diagnostic_bytes()),
            (256 * 1024 * 1024, 8 * 1024 * 1024)
        );

        for (artifact, diagnostic) in [(0, 1), (1, 0), (256 * 1024 * 1024 + 1, 1), (1, 8 * 1024 * 1024 + 1)] {
            assert!(
                matches!(Options::default().with_output_limits(artifact, diagnostic), Err(Error::Invalid { message })
                if message == "output limits must be positive and at most 256 MiB for artifacts \
                               and 8 MiB for diagnostics")
            );
        }
    }

    #[test]
    fn test_options_warp_count() {
        assert_eq!(Options::default().warp_count(), 4);
    }

    #[test]
    fn test_options_maximum_instructions() {
        assert_eq!(Options::default().maximum_instructions(), 65_536);
    }

    #[test]
    fn test_options_maximum_tile_elements() {
        assert_eq!(Options::default().maximum_tile_elements(), 65_536);
    }

    #[test]
    fn test_options_maximum_artifact_bytes() {
        assert_eq!(Options::default().maximum_artifact_bytes(), 64 * 1024 * 1024);
    }

    #[test]
    fn test_options_maximum_diagnostic_bytes() {
        assert_eq!(Options::default().maximum_diagnostic_bytes(), 1024 * 1024);
    }

    #[test]
    fn test_compiled_kernel_artifact() {
        let output = output();
        let Artifact::Cuda(artifact) = output.artifact() else { panic!("expected CUDA artifact") };
        assert_eq!(artifact.symbol(), "ryft_kernel");
    }

    #[test]
    fn test_compiled_kernel_parameter_types() {
        assert_eq!(output().parameter_types(), &[ArrayType::new_static(DataType::F32, [1])]);
    }

    #[test]
    fn test_compiled_kernel_semantic_key() {
        assert_eq!(output().semantic_key(), "semantic");
    }

    #[test]
    fn test_compiled_kernel_configuration_key() {
        assert_eq!(output().configuration_key(), &[1, 2]);
    }

    #[test]
    fn test_compiled_kernel_diagnostics() {
        assert_eq!(output().diagnostics(), "diagnostic");
    }
}
