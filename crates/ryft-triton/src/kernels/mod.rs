//! Compiles verified Ryft kernels to NVIDIA PTX, CUDA cubins, or AMD HSA code objects through typed Triton IR (TTIR).
//!
//! Pass a [`Compiler`], [`Target`], [`Options`] and [`KernelSchedule`](ryft_kernels::KernelSchedule) to
//! [`VerifiedKernel::compile`](ryft_kernels::VerifiedKernel::compile). The compiler checks that it can implement the
//! kernel's semantics, builds TTIR and invokes the linked native compiler without creating a GPU context.
//!
//! Triton admits static dense `F16`, `BF16`, `F32`, `I32` and `U32` arrays, masked windows, private `F32` scratch,
//! reductions, bounded control flow, sequential grid axes, and in-place and atomic updates. It inserts workgroup
//! barriers for supported cross-thread accesses. `F16`, `BF16` and `F32` dot products accumulate in `F32`.
//! Unsupported effects fail before native compilation.
//!
//! The resulting [`CompiledKernel`] owns its [`Artifact`] and records the logical parameter types in launch order.
//! Execution uses the corresponding platform runtime. To check compatibility at deployment without probing the native
//! toolchain, pass the [configuration key](CompiledKernel::configuration_key) to [`Compiler::from_configuration`].

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use ryft_core::{ArrayType, InstructionId, ProgramError, Provenance, TypeError};
use ryft_kernels::{KERNEL_ANALYSIS_SHA256, KernelInstructionLocation};
use ryft_macros::sources_sha256;

/// Configuration, portable admission, native compilation and artifact failures.
#[derive(Debug, Error)]
pub enum Error {
    #[error("{source} at {location}")]
    Instruction {
        location: KernelInstructionLocation,

        #[source]
        source: Box<Self>,
    },

    #[error("invalid Triton configuration: {message}")]
    Invalid { message: String },

    #[error("Triton compiler is unavailable: {message}")]
    Unavailable { message: String },

    #[error("compiler installation differs from the qualified source and toolchain contract")]
    IncompatibleVersions,

    #[error("Triton cannot lower `{operation}`: {reason}")]
    Unsupported { operation: &'static str, reason: String },

    #[error("Triton compilation failed: {message}")]
    Compilation { message: String },

    #[error("Triton compilation canceled")]
    Canceled,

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

    #[cfg(feature = "cuda")]
    #[error(transparent)]
    Cuda(#[from] ryft_cuda::Error),

    #[cfg(feature = "rocm")]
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

pub mod compiler;
pub mod lowering;

pub use compiler::Compiler;

/// Returns the hexadecimal SHA-256 digest of the production Rust tokens in this compiler and the
/// [shared kernel analyses](KERNEL_ANALYSIS_SHA256). Both digests ignore comments and whitespace between tokens.
/// Compiler configurations record native tool versions separately.
pub fn lowering_sha256() -> String {
    let local = sources_sha256!(
        rust,
        include_str!("mod.rs"),
        include_str!("lowering/mod.rs"),
        include_str!("lowering/arrays.rs"),
        include_str!("lowering/memory.rs"),
        include_str!("compiler.rs"),
    );
    let digest = Sha256::new().chain_update(local).chain_update(KERNEL_ANALYSIS_SHA256).finalize();
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Version of the typed lowering, native bridge and physical argument contract.
///
/// This version stays at 1 until the first release of this crate, and unreleased format changes reuse it. Recorded
/// configurations from earlier development builds are rejected by their contents (e.g., their source revisions), not
/// by this number. After the first release, every incompatible change to the recorded configuration increments it.
pub const COMPILER_SCHEMA_VERSION: u32 = 1;

/// Source revision that owns the native pipeline and its Triton patches.
pub const XLA_VERSION: &str = ryft_xla_sys::XLA_COMMIT;

/// Triton revision selected by the pinned XLA workspace.
pub const TRITON_VERSION: &str = ryft_xla_sys::TRITON_COMMIT;

/// GPU architecture for compilation. Admission validates the target without creating a runtime context.
///
/// Both targets are available for analysis and recorded configuration inspection. Producing or executing an
/// [artifact](Artifact) requires the corresponding `cuda` or `rocm` feature.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Target {
    /// NVIDIA CUDA compute capability (i.e., `8.0`, `9.0`, `10.0`, `10.3`, `11.0`, `12.0` or `12.1`). Compute
    /// capability `11.0` requires CUDA 13. The compiler selects architecture-specific instructions for eligible
    /// matrix products.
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
    /// Checks the Rust artifact support independently of the targets provided by the linked native archive.
    pub(crate) fn validate_backend(&self) -> Result<(), Error> {
        match self {
            Self::Cuda { .. } if !cfg!(feature = "cuda") => Err(self.unavailable_backend()),
            Self::Rocm { .. } if !cfg!(feature = "rocm") => Err(self.unavailable_backend()),
            _ => Ok(()),
        }
    }

    /// Checks the source and compiler-qualified architecture set.
    pub(crate) fn validate(&self) -> Result<(), Error> {
        match self {
            Self::Cuda { major: 8 | 9 | 11, minor: 0 }
            | Self::Cuda { major: 10, minor: 0 | 3 }
            | Self::Cuda { major: 12, minor: 0 | 1 } => Ok(()),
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

    /// Identifies the missing artifact feature even when the native archive supports this target.
    fn unavailable_backend(&self) -> Error {
        let message = match self {
            Self::Cuda { .. } => "CUDA artifacts require the `cuda` feature of `ryft-triton`",
            Self::Rocm { .. } => "ROCm artifacts require the `rocm` feature of `ryft-triton`",
        };
        Error::Unavailable { message: message.into() }
    }
}

/// Compiler options for a [`Target`]. The warp count affects generated code. The size limits can change whether
/// admission or compilation succeeds, so the [configuration key](CompiledKernel::configuration_key) records them
/// alongside the warp count. The [schedule](ryft_kernels::KernelSchedule) selects the pipeline depth, which defaults
/// to two stages.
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
                          and 1,048,576 tile elements"
                    .into(),
            });
        }
        self.maximum_instructions = instructions;
        self.maximum_tile_elements = tile_elements;
        Ok(self)
    }

    /// Limits the native artifact and diagnostic sizes in bytes. The defaults are 64 MiB for the artifact and 1 MiB
    /// for diagnostics. Exceeding either limit during native compilation fails the request.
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
    #[inline]
    pub fn warp_count(&self) -> u32 {
        self.warp_count
    }

    /// Returns the work budget described by [`Self::with_construction_limits`].
    #[inline]
    pub fn maximum_instructions(&self) -> usize {
        self.maximum_instructions
    }

    /// Returns the physical tile element limit.
    #[inline]
    pub fn maximum_tile_elements(&self) -> usize {
        self.maximum_tile_elements
    }

    /// Returns the maximum artifact size in bytes.
    #[inline]
    pub fn maximum_artifact_bytes(&self) -> usize {
        self.maximum_artifact_bytes
    }

    /// Returns the diagnostic capture limit in bytes.
    #[inline]
    pub fn maximum_diagnostic_bytes(&self) -> usize {
        self.maximum_diagnostic_bytes
    }
}

impl Default for Options {
    #[inline]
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
    /// NVIDIA PTX or a cubin assembled for the target architecture.
    #[cfg(feature = "cuda")]
    Cuda(ryft_cuda::CudaKernelArtifact),

    /// AMD HSA code object.
    #[cfg(feature = "rocm")]
    Rocm(ryft_rocm::RocmKernelArtifact),
}

/// Number of PTX instructions of each kind that decides how fast a CUDA kernel moves and multiplies tiles. A kernel
/// that multiplies matrices on Blackwell is expected to report tensor memory products, asynchronous copies in its
/// pipelined loops, and no scalar accesses of global memory for the tiles that it loads and stores.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct InstructionCounts {
    /// Matrix products that accumulate in tensor memory (`tcgen05.mma`).
    tensor_memory_products: usize,

    /// Matrix products of warp groups (`wgmma.mma_async`).
    warp_group_products: usize,

    /// Matrix products of single warps (`mma.sync`).
    warp_products: usize,

    /// Copies from global to shared memory that do not block the thread (`cp.async`).
    asynchronous_copies: usize,

    /// Loads of two or four elements from global memory.
    vector_global_loads: usize,

    /// Loads of one element from global memory.
    scalar_global_loads: usize,

    /// Stores of two or four elements to global memory.
    vector_global_stores: usize,

    /// Stores of one element to global memory.
    scalar_global_stores: usize,
}

impl InstructionCounts {
    /// Counts the instructions among the `tokens` of a PTX module.
    pub(crate) fn of(tokens: &[&str]) -> Self {
        let mut counts = Self::default();
        for token in tokens {
            let vector = token.split('.').any(|part| matches!(part, "v2" | "v4"));
            let counter = if token.starts_with("tcgen05.mma") {
                &mut counts.tensor_memory_products
            } else if token.starts_with("wgmma.mma_async") {
                &mut counts.warp_group_products
            } else if token.starts_with("mma.sync") {
                &mut counts.warp_products
            } else if token.starts_with("cp.async.ca.") || token.starts_with("cp.async.cg.") {
                &mut counts.asynchronous_copies
            } else if token.starts_with("ld.global") && vector {
                &mut counts.vector_global_loads
            } else if token.starts_with("ld.global") {
                &mut counts.scalar_global_loads
            } else if token.starts_with("st.global") && vector {
                &mut counts.vector_global_stores
            } else if token.starts_with("st.global") {
                &mut counts.scalar_global_stores
            } else {
                continue;
            };

            *counter += 1;
        }

        counts
    }

    /// Returns the number of matrix products that accumulate in tensor memory (`tcgen05.mma`).
    #[inline]
    pub fn tensor_memory_products(&self) -> usize {
        self.tensor_memory_products
    }

    /// Returns the number of matrix products of warp groups (`wgmma.mma_async`).
    #[inline]
    pub fn warp_group_products(&self) -> usize {
        self.warp_group_products
    }

    /// Returns the number of matrix products of single warps (`mma.sync`).
    #[inline]
    pub fn warp_products(&self) -> usize {
        self.warp_products
    }

    /// Returns the number of copies from global to shared memory that do not block the thread (`cp.async`).
    #[inline]
    pub fn asynchronous_copies(&self) -> usize {
        self.asynchronous_copies
    }

    /// Returns the number of loads of two or four elements from global memory.
    #[inline]
    pub fn vector_global_loads(&self) -> usize {
        self.vector_global_loads
    }

    /// Returns the number of loads of one element from global memory.
    #[inline]
    pub fn scalar_global_loads(&self) -> usize {
        self.scalar_global_loads
    }

    /// Returns the number of stores of two or four elements to global memory.
    #[inline]
    pub fn vector_global_stores(&self) -> usize {
        self.vector_global_stores
    }

    /// Returns the number of stores of one element to global memory.
    #[inline]
    pub fn scalar_global_stores(&self) -> usize {
        self.scalar_global_stores
    }
}

/// Compiled Triton kernel with one global pointer per declared kernel parameter.
#[derive(Clone, Debug)]
pub struct CompiledKernel {
    /// Immutable concrete image and physical ABI.
    artifact: Artifact,

    /// Full array types in parameter declaration order.
    parameter_types: Vec<ArrayType>,

    /// Exact portable definition identity.
    semantic_key: String,

    /// Compiler, target, options and schedule identity verified during compilation.
    configuration_key: Vec<u8>,

    /// Bounded native diagnostics.
    diagnostics: String,

    /// Instruction counts of a kernel compiled to PTX.
    instructions: Option<InstructionCounts>,
}

impl CompiledKernel {
    /// Returns the concrete artifact used by its platform launcher.
    #[inline]
    pub fn artifact(&self) -> &Artifact {
        &self.artifact
    }

    /// Returns the array types in parameter declaration order. A read-write parameter contributes one pointer to the
    /// native launch even though it is both a call input and a call output.
    #[inline]
    pub fn parameter_types(&self) -> &[ArrayType] {
        &self.parameter_types
    }

    /// Returns the portable definition identity.
    #[inline]
    pub fn semantic_key(&self) -> &str {
        &self.semantic_key
    }

    /// Returns exact compiler, target, options and schedule identity.
    #[inline]
    pub fn configuration_key(&self) -> &[u8] {
        &self.configuration_key
    }

    /// Returns the compiler's bounded diagnostics.
    #[inline]
    pub fn diagnostics(&self) -> &str {
        &self.diagnostics
    }

    /// Returns the instruction counts of a CUDA kernel, and `None` for other targets. The counts tell whether Triton
    /// selected tensor memory products, asynchronous copies and vector accesses for the kernel.
    #[inline]
    pub fn instruction_counts(&self) -> Option<InstructionCounts> {
        self.instructions
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use pretty_assertions::assert_eq;

    #[cfg(feature = "cuda")]
    use ryft_core::DataType;
    #[cfg(feature = "cuda")]
    use ryft_cuda::{
        CudaArtifactFormat, CudaKernelAbi, CudaKernelArtifact, CudaKernelLaunchDimensions, CudaKernelParameterType,
    };

    use super::*;

    /// Returns one representative architecture for each enabled artifact backend.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn native_targets() -> impl Iterator<Item = Target> {
        [
            #[cfg(feature = "cuda")]
            Target::Cuda { major: 12, minor: 1 },
            #[cfg(feature = "rocm")]
            Target::Rocm { architecture: "gfx942".into() },
        ]
        .into_iter()
    }

    /// Constructs CUDA metadata for the supplied logical boundary without invoking a compiler or GPU runtime.
    #[cfg(feature = "cuda")]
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
            instructions: Some(InstructionCounts { tensor_memory_products: 2, ..Default::default() }),
        }
    }

    /// Returns a single-parameter kernel for the [`CompiledKernel`] accessor tests.
    #[cfg(feature = "cuda")]
    fn output() -> CompiledKernel {
        fixture_output("semantic".into(), vec![ArrayType::new_static(DataType::F32, [1])])
    }

    #[test]
    fn test_lowering_sha256() {
        let local = sources_sha256!(
            rust,
            include_str!("mod.rs"),
            include_str!("lowering/mod.rs"),
            include_str!("lowering/arrays.rs"),
            include_str!("lowering/memory.rs"),
            include_str!("compiler.rs"),
        );
        let digest = Sha256::digest([local, KERNEL_ANALYSIS_SHA256].concat());
        let expected: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(lowering_sha256(), expected);
    }

    #[test]
    fn test_target_validate() {
        for (major, minor) in [(8, 0), (9, 0), (10, 0), (10, 3), (11, 0), (12, 0), (12, 1)] {
            Target::Cuda { major, minor }.validate().unwrap();
        }

        for (major, minor) in [(9, 1), (10, 1), (10, 7), (12, 2)] {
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
                                   and 1,048,576 tile elements"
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

    #[cfg(feature = "cuda")]
    #[test]
    fn test_compiled_kernel_artifact() {
        let output = output();
        match output.artifact() {
            Artifact::Cuda(artifact) => assert_eq!(artifact.symbol(), "ryft_kernel"),
            #[cfg(feature = "rocm")]
            Artifact::Rocm(_) => panic!("expected CUDA artifact"),
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_compiled_kernel_parameter_types() {
        assert_eq!(output().parameter_types(), &[ArrayType::new_static(DataType::F32, [1])]);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_compiled_kernel_semantic_key() {
        assert_eq!(output().semantic_key(), "semantic");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_compiled_kernel_configuration_key() {
        assert_eq!(output().configuration_key(), &[1, 2]);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_compiled_kernel_instruction_counts() {
        assert_eq!(output().instruction_counts().unwrap().tensor_memory_products(), 2);
    }

    #[test]
    fn test_instruction_counts() {
        let tokens = [
            "tcgen05.mma.cta_group::1.kind::f16",
            "tcgen05.wait::ld.sync.aligned",
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16",
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
            "cp.async.cg.shared.global",
            "cp.async.ca.shared.global",
            "cp.async.commit_group",
            "ld.global.v4.b32",
            "ld.global.nc.v2.b32",
            "ld.global.b16",
            "st.global.v4.b32",
            "st.global.b16",
            "st.global.b16",
            "ld.shared.v2.b32",
        ];

        assert_eq!(
            InstructionCounts::of(&tokens),
            InstructionCounts {
                tensor_memory_products: 1,
                warp_group_products: 1,
                warp_products: 1,
                asynchronous_copies: 2,
                vector_global_loads: 2,
                scalar_global_loads: 1,
                vector_global_stores: 1,
                scalar_global_stores: 2,
            },
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_compiled_kernel_diagnostics() {
        assert_eq!(output().diagnostics(), "diagnostic");
    }
}
