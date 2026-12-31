//! Verified portable kernels compiled with the CUDA toolkit.
//!
//! [`Compiler`] implements [`KernelCompiler`](ryft_kernels::KernelCompiler) for CUDA. The [lowering] writes Tile IR
//! bytecode directly from a [`VerifiedKernel`], so compilation needs neither Python nor the cuTile Python distribution.
//! Physical arguments use `cutile_python_v2`, the calling convention of the kernels that the cuTile Python frontend
//! exports, with a device pointer followed by signed `i32` shape extents and element strides encoded through
//! [`CudaKernelParameterBinding`]. Static constraints do not remove shape or stride arguments. Writable references bind
//! to the execution integration's result buffers, and repeated read-only arguments may alias. The lowering can split a
//! whole-array map across blocks even with no logical grid axes. The launcher and graph capture use the information in
//! [`CompiledKernel::artifact`] to preserve overlapping inputs automatically.
//!
//! [`Compiler`] normally invokes `tileiras` from a CUDA toolkit meeting [`MINIMUM_CUDA_TOOLKIT_VERSION`] to produce
//! a [`CompiledKernel`] for the selected [`Target`] and [`Options`]. Compilation owns no CUDA runtime resources.
//! [`CudaKernelArtifact`] and [`CudaKernelLauncher`](crate::CudaKernelLauncher) retain responsibility for artifact
//! loading and execution.
//!
//! With the `xla` feature, `CuTileCustomCallAdapter` embeds a compiled kernel in an XLA program. For repeated
//! standalone launches, `CuTileBinding` pins resident XLA inputs and returns each result as a fresh XLA array.
//!
//! [Peer kernels](PeerKernel) use [unicast pointers] for immutable inputs on the previous GPU and exclusive outputs on
//! the next GPU in [rank order](PeerKernel::peer_permutation). Compile them separately with [`Compiler::compile_peer`]
//! on CUDA 13.5 or newer. Parameter positions count all inputs and outputs in declaration order. Restoring a
//! [`CompiledPeerKernel`] checks every [`PeerBinding`], including the source of each peer input and the destination
//! of each output. The binary and manifest contain no device addresses.
//!
//! The launcher makes inputs available before any rank starts and waits for all ranks before publishing outputs. Each
//! output element has only one writer rank. Ordinary loads and stores use [weak ordering]. With
//! [bounded staging](ryft_kernels::PeerStaging), a producer copies one chunk of a local input to the peer's scratch
//! allocation and publishes one flag with system release. The consumer uses system acquire to check every flag for all
//! its windows once. If any flag is missing, the consumer reads all staged inputs directly from the peer. The two ranks
//! use the same virtual address for each shared allocation.
//!
//! A [gathered input](PeerBinding::GatheredInput) places the shards in rank order in one allocation per device. By
//! default the launcher copies each missing shard before its first use. On a pair with chunked copies the local flags
//! are ready at launch. A fallback load uses the same offset in the peer's immutable shard. Every rank receives the
//! complete array after all kernels finish.
//!
//! A [summed input](PeerBinding::SummedInput) uses a read-only multicast mapping. Each complete tile load sums the
//! corresponding elements across all ranks with wrapping 32-bit integer addition. A
//! [multicast output](PeerBinding::MulticastOutput) gives each rank a write-only shard. Each [multicast store] writes
//! that shard's tile to every device. The full result concatenates the shards along the first axis in rank order.
//! Groups of three to eight devices support direct bindings or one summed input, multicast output or unchunked gather.
//!
//! Every manifest records the SHA-256 digest of the Tile IR bytecode or PTX from which its cubin was compiled.
//! Restoration via [`CompiledKernel::from_manifest`] lowers the [`VerifiedKernel`] again with the [`Target`], code
//! generation [`Options`] and [`KernelSchedule`] recorded in the manifest. The current lowering must reproduce the
//! source digest, target architecture, thread block dimensions and dynamic shared memory requirement.
//!
//! XLA ahead-of-time bundles include the portable kernel definition and verify it on deserialization. Loading the
//! stored executable checks the compiler binding and execution environment without emitting Tile IR again. Both binding
//! validation and tuning lookup use the compiler configuration key, which includes the lowering digest, the SHA-256
//! digests of the installed `tileiras`, `ptxas`, and `libnvvm` files, the target, and the code generation options. It
//! excludes host paths.
//!
//! [Restoring a configuration](Compiler::from_configuration) requires an exact match with [`lowering_sha256`]. A change
//! to any hashed input invalidates earlier configurations, manifests, and tuning records.
//!
//! When an elementwise floating-point product feeds only an addition or subtraction, the lowering can contract them
//! into a [fused multiply-add](https://docs.nvidia.com/cuda/tile-ir/13.3/sections/operations.html#cuda-tile-fma). This
//! rounds once. For example, `f32::MAX * 2.0 - f32::MAX` then yields `f32::MAX`. If another live instruction needs the
//! product, its separate rounding can overflow to infinity. Global `F32` additions preserve subnormal inputs and
//! results for `atomic_accumulate`. A `reduce_sum` may flush them to zero.
//!
//! For a loop update such as `total += left.dot::<f32>(right)`, the lowering can use the previous total as the matrix
//! accumulator. This can change the rounding of the sum. A product that another operation also uses or that needs a
//! separate conversion keeps its own accumulator.
//!
//! # Explicit Implementations
//!
//! Use `#[kernel(extension = TileIntrinsic)]` for a kernel that needs the explicit [fused multiply-add](fma) or
//! [matrix multiply-accumulate](mma) operation. A custom [extension family](CuTileExtension) can map its operations
//! to these same typed instructions. Tile IR owns register allocation and synchronization.
//!
//! The [Blackwell module](blackwell) provides PTX entry points, warp matrix instructions, asynchronous copies, barriers
//! and tensor-memory operations. Use these primitives to implement a verified kernel for a specific target. The caller
//! chooses the layout and schedule and checks the complete definition before binding it.
//!
//! To supply a complete native alternative, bind trusted PTX to the definition with [`PtxKernel::bind`] or
//! [`PtxKernel::bind_peer`] and select [`Options::with_ptx`]. The default compiler always emits Tile IR.
//! For example, the [PTX module](ptx) shows how to supply a complete kernel from a downstream crate.
//! A binding includes the semantic identity, any peer roles, the target, entry point, source and launch geometry.
//! Supply the same binding on restoration. No external PTX is inferred from a schedule or operation pattern.
//!
//! # Overlapping a Gather with Computation
//!
//! [`Options::with_per_shard_launches`] splits a verified parallel grid into equal consecutive ranges, one per
//! device. It requires a [shard-local gather](PeerKernel::programs_per_shard). In this example each device supplies
//! `[M, K]` and `[K, N]` matrices and receives a gathered `[2 * M, K]` matrix and its own `[2 * M, N]` product. Use a
//! positive multiple of 256 for `M` and positive multiples of 128 for `K` and `N`. The following definition uses the
//! same row index for the input window and the output tile. Each launch can therefore compute a disjoint range of rows
//! without waiting for the other product.
//!
//! By default, each block owns one result tile. Use [persistent workers](KernelSchedule::with_persistent_workers) to
//! reuse blocks across tiles in the same shard. For example, four workers cover six tiles per shard below. The first
//! worker computes tiles 0 and 4, the second computes 1 and 5, and the other two compute one tile each. The launch
//! never uses more workers than tiles.
//!
//! ```no_run
//! use ryft_core::{Array, ArrayType, DataType};
//! use ryft_cuda::kernels::cutile::{Compiler, Target};
//! use ryft_kernels::KernelSchedule;
//! use ryft_macros::kernel;
//!
//! #[kernel(
//!     crate = "ryft_kernels",
//!     grid(row = grouped(2 * (left.shape()[0] / 128), 2), column = right.shape()[1] / 128),
//! )]
//! fn multiply(
//!     #[input(data_type = BF16, rank = 2)] left: &Array,
//!     #[input(data_type = BF16, rank = 2)] right: &Array,
//!     #[input(gather = left, block = [128, left.shape()[1]], index = [row, 0])] gathered: &Array,
//!     #[output(data_type = F32, shape = [2 * left.shape()[0], right.shape()[1]],
//!              block = [128, 128], index = [row, column])]
//!     output: &mut Array,
//! ) {
//!     let rows = gathered.tiles([128, 128]).pad(0.0);
//!     let columns = right.tiles([128, 128]).pad(0.0);
//!     let mut total = zeros::<f32>([128, 128]);
//!     for step in 0..left.shape()[1] / 128 {
//!         total += rows.load([0, step]).dot::<f32>(columns.load([step, column]));
//!     }
//!     output.store(total);
//! }
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let left = ArrayType::new_static(DataType::BF16, [256, 640]);
//! let right = ArrayType::new_static(DataType::BF16, [640, 384]);
//! let kernel = multiply::definition(&left, &right)?;
//! let schedule = KernelSchedule::new()
//!     .with_persistent_workers(4.try_into()?);
//! let options = ryft_cuda::kernels::cutile::Options::new().with_per_shard_launches(true);
//! let compiled = Compiler::from_env().compile_peer_with_options(&kernel, Target::new(10, 0)?, &options, &schedule)?;
//! assert!(compiled.uses_per_shard_launches());
//! assert_eq!(compiled.artifact().launch_dimensions().grid(), [4, 1, 1]);
//! # Ok(())
//! # }
//! ```
//!
//! [`CudaPeerKernel::submit`](crate::collectives::CudaPeerKernel::submit) overlaps the first launch with the incoming
//! copy. The second launch waits for the copy on the device. Neither input needs host packing. Other kernels, including
//! chunked gathers, retain their ordinary Tile IR implementation.
//!
//! [unicast pointers]: https://docs.nvidia.com/cuda/tile-ir/13.5/sections/prog_model.html#multi-gpu-communication
//! [multicast store]:
//!   https://docs.nvidia.com/cuda/tile-ir/13.5/sections/operations.html#cuda-tile-multimem-store-view-tko
//! [weak ordering]: https://docs.nvidia.com/cuda/tile-ir/13.5/sections/memory_model.html#scopes

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::time::Duration;

use cutile_ir::bytecode::BytecodeVersion;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use ryft_core::{
    ArrayType, DataType, InstructionId, Memory, MeshAxisType, ProgramError, Provenance, ShardingDimension, TypeError,
    Typed,
};
use ryft_kernels::{
    KERNEL_ANALYSIS_SHA256, KERNEL_CALL_OPERATION_NAME, KernelExtension, KernelInitializationError,
    KernelInstructionLocation, KernelParameterAccess, KernelSchedule, PeerBinding, PeerKernel, VerifiedKernel,
};
use ryft_macros::sources_sha256;

use crate::kernels::CUTILE_BLOCK_ELEMENTS;
use crate::{
    CudaArtifactFormat, CudaComputeCapability, CudaKernelAbi, CudaKernelArtifact, CudaKernelLaunchDimensions,
    CudaKernelParameterBinding, CudaKernelParameterType, CudaScalarType, Error as CudaError,
};

pub mod blackwell;
pub mod compiler;
pub mod intrinsics;
pub mod lowering;
pub mod ptx;
pub mod tiles;

#[cfg(feature = "xla")]
pub mod execution;
#[cfg(feature = "xla")]
pub mod xla;

pub use compiler::Compiler;
pub use intrinsics::{CuTileExtension, TileIntrinsic, fma, mma};
pub use ptx::{PtxKernel, PtxTensorMap};

#[cfg(feature = "xla")]
pub use execution::{CuTileBinding, CuTileSubmission};
#[cfg(feature = "xla")]
pub use xla::CuTileCustomCallAdapter;

/// Compiler configuration, capability, subprocess, and artifact failures.
#[derive(Debug, Error)]
pub enum Error {
    #[error("{source} at {location}")]
    Instruction {
        location: KernelInstructionLocation,

        #[source]
        source: Box<Self>,
    },

    #[error("invalid cuTile configuration: {message}")]
    Invalid { message: String },

    #[error("cuTile cannot lower `{operation}`: {reason}")]
    Unsupported { operation: &'static str, reason: String },

    #[error("cuTile compiler {reason}\nstdout:\n{stdout}\nstderr:\n{stderr}")]
    Tool { reason: String, stdout: String, stderr: String },

    #[error("cuTile tool `{path}` is unavailable: {source}")]
    Unavailable { path: PathBuf, source: std::io::Error },

    #[error("cuTile compiler dependency is unavailable: {message}")]
    MissingDependency { message: String },

    #[error("incompatible cuTile compiler: {message}")]
    Incompatible { message: String },

    #[error("invalid cuTile artifact: {message}")]
    Artifact { message: String },

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error(transparent)]
    Json(#[from] serde_json::Error),

    #[error(transparent)]
    Program(#[from] ProgramError),

    #[error(transparent)]
    Initialization(#[from] KernelInitializationError),

    #[error(transparent)]
    Type(#[from] TypeError),

    #[error(transparent)]
    Cuda(#[from] CudaError),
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

/// Minimum CUDA toolkit `(major, minor)` for local kernels. [Peer kernels](PeerKernel) require 13.5 or later.
pub const MINIMUM_CUDA_TOOLKIT_VERSION: (u32, u32) = {
    let version = bytecode_version(&[]);
    (version.major as u32, version.minor as u32)
};

/// Version of the lowering, manifest, and validated output contract. It stays at 1 until the first release of this
/// crate. Restoration checks the required fields and [lowering digest](lowering_sha256) to reject incompatible records
/// from earlier development builds.
pub const COMPILER_SCHEMA_VERSION: u32 = 1;

/// Returns the hexadecimal SHA-256 digest of this compiler's production Rust tokens, Tile IR contract,
/// [shared kernel analyses](KERNEL_ANALYSIS_SHA256) and number of elements per block of a subdivided map. Both Rust
/// source digests ignore comments and whitespace between tokens. Explicit PTX has a separate digest.
#[inline]
pub fn lowering_sha256() -> String {
    let local = sources_sha256!(
        rust,
        include_str!("mod.rs"),
        include_str!("lowering/mod.rs"),
        include_str!("lowering/memory.rs"),
        include_str!("lowering/reductions.rs"),
        include_str!("lowering/staging.rs"),
        include_str!("intrinsics.rs"),
        include_str!("ptx.rs"),
        include_str!("blackwell.rs"),
        include_str!("tiles.rs"),
        include_str!("compiler.rs"),
    );
    hex::encode(
        Sha256::new()
            .chain_update(local)
            .chain_update("cutile-ir=0.5.1")
            .chain_update(COMPILER_SCHEMA_VERSION.to_le_bytes())
            .chain_update(KERNEL_ANALYSIS_SHA256)
            .chain_update((CUTILE_BLOCK_ELEMENTS as u64).to_le_bytes())
            .finalize(),
    )
}

/// Exact CUDA target architecture, independent of any runtime device or CUDA context.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "TargetRecord", into = "TargetRecord")]
pub struct Target {
    /// CUDA architecture revision (e.g., `12.1`).
    compute_capability: CudaComputeCapability,
}

impl Target {
    /// Constructs a CUDA target architecture admitted by Tile IR `13.3`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] when `(major, minor)` is not a supported Tile IR architecture.
    pub fn new(major: u32, minor: u32) -> Result<Self, Error> {
        if !matches!(
            (major, minor),
            (8, 0) | (8, 6) | (8, 7) | (8, 8) | (8, 9) | (9, 0) | (10, 0) | (10, 3) | (11, 0) | (12, 0) | (12, 1),
        ) {
            return Err(Error::Invalid { message: format!("unsupported compute capability `{major}.{minor}`") });
        }
        Ok(Self { compute_capability: CudaComputeCapability::new(major, minor).unwrap() })
    }

    /// Returns the exact CUDA `(major, minor)` compute capability.
    pub const fn compute_capability(self) -> (u32, u32) {
        (self.compute_capability.major(), self.compute_capability.minor())
    }

    /// Returns the `sm_<N>` target spelling consumed by `tileiras`.
    pub fn architecture(self) -> String {
        self.compute_capability.architecture()
    }
}

/// Code generation controls, bounded Tile IR construction limits, and subprocess supervision deadlines.
///
/// [`Self::optimization_level`], [`Self::line_info`], [`Self::worker_warps`], [`Self::occupancy`],
/// [`Self::pointer_loads`], [`Self::tma_stores`] and [`Self::clamped_indices`] affect generated Tile IR or cubin output
/// and participate in the relocatable compiler configuration key. Construction budgets, timeouts and byte limits govern
/// host admission and subprocess execution.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Options {
    /// Assembler optimization level in `0..=3`.
    optimization_level: u8,

    /// Whether the assembler should emit source line information.
    line_info: bool,

    /// Optional worker warps per CTA hint (i.e., `num_worker_warps_per_cta`).
    worker_warps: Option<u32>,

    /// Optional CTA occupancy hint (i.e., `occupancy`).
    occupancy: Option<u32>,

    /// Sorted, distinct indices of inputs to load through element pointers.
    pointer_loads: Vec<usize>,

    /// Whether the assembler may use the Tensor Memory Accelerator for stores through partition views.
    tma_stores: bool,

    /// Whether to limit indices to their valid range instead of rejecting kernels that would have to check them.
    clamped_indices: bool,

    /// Compile a separate range of the flattened grid for each rank of a gather.
    per_shard: bool,

    /// Specialize view dimensions to the verified argument shapes.
    static_shapes: bool,

    /// Number of cooperating CTAs in each cluster.
    cluster_size: Option<u32>,

    /// Complete native implementation supplied by the caller.
    ptx: Option<PtxKernel>,

    /// Maximum admitted canonical instruction and literal element work.
    maximum_instructions: usize,

    /// Deadline of the assembler invocation, shorter than the outer process deadline.
    compiler_timeout: Duration,

    /// Total wall-clock deadline of one admission or compilation, including toolchain probes.
    process_timeout: Duration,

    /// Whether to keep the optimization remarks of the assembler.
    remarks: bool,

    /// Maximum bytes retained from each child output stream.
    maximum_diagnostic_bytes: usize,

    /// Maximum accepted cubin size, checked before reading it.
    maximum_artifact_bytes: usize,
}

impl Options {
    /// Creates compilation options with default optimization settings, instruction budget, deadlines, and size limits.
    pub fn new() -> Self {
        Self {
            optimization_level: 3,
            line_info: false,
            worker_warps: None,
            occupancy: None,
            pointer_loads: Vec::new(),
            tma_stores: true,
            clamped_indices: false,
            per_shard: false,
            static_shapes: false,
            cluster_size: None,
            ptx: None,
            maximum_instructions: 16_384,
            compiler_timeout: Duration::from_secs(120),
            process_timeout: Duration::from_secs(150),
            remarks: false,
            maximum_diagnostic_bytes: MAXIMUM_DIAGNOSTIC_BYTES,
            maximum_artifact_bytes: MAXIMUM_ARTIFACT_BYTES,
        }
    }

    /// Sets the assembler optimization level (i.e., `-O0` through `-O3`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] when `level` exceeds `3`.
    pub fn with_optimization_level(mut self, level: u8) -> Result<Self, Error> {
        if level > 3 {
            return Err(Error::Invalid { message: "optimization level must be between 0 and 3".into() });
        }
        self.optimization_level = level;
        Ok(self)
    }

    /// Controls whether the assembler should emit source line information.
    pub fn with_line_info(mut self, enabled: bool) -> Self {
        self.line_info = enabled;
        self
    }

    /// Sets the optional `num_worker_warps_per_cta` Tile IR optimization hint, or `None` to leave warp selection to
    /// `tileiras`.
    ///
    /// Admitted toolkits support different effective ranges for this hint. CUDA 13.3 clamps requested values to `4` or
    /// `8`, CUDA 13.4 accepts `4` and `8` in its hint definition, and CUDA 13.5 accepts all six powers of two from `1`
    /// to `32`. The compiler configuration key records the exact requested hint so tuning results distinguish requested
    /// values across toolkits.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] when `warps` is `Some` and not one of `1`, `2`, `4`, `8`, `16`, or `32`.
    pub fn with_worker_warps(mut self, warps: Option<u32>) -> Result<Self, Error> {
        if warps.is_some_and(|warps| !matches!(warps, 1 | 2 | 4 | 8 | 16 | 32)) {
            return Err(Error::Invalid { message: "worker warps must be 1, 2, 4, 8, 16, or 32".into() });
        }
        self.worker_warps = warps;
        Ok(self)
    }

    /// Sets the optional `occupancy` Tile IR optimization hint in CTAs per SM, or `None` to leave occupancy selection
    /// to `tileiras`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] when `occupancy` is `Some` and outside `1..=32`.
    pub fn with_occupancy(mut self, occupancy: Option<u32>) -> Result<Self, Error> {
        if occupancy.is_some_and(|occupancy| !(1..=32).contains(&occupancy)) {
            return Err(Error::Invalid { message: "occupancy must be between 1 and 32".into() });
        }
        self.occupancy = occupancy;
        Ok(self)
    }

    /// Selects read-only arrays to load through element pointers even when the whole tile fits a partition view.
    /// This lets the assembler schedule different copy instructions for the two inputs of a dot. For example,
    /// `Options::new().with_pointer_loads([1])` keeps the first input eligible for a partition load and computes
    /// element addresses for the second. The assembler chooses the instructions and their overlap.
    ///
    /// Indices start at zero and count reference parameters in declaration order, including outputs, mutable inputs and
    /// peer references. Prefetched scalars are excluded. Each call replaces the previous selection. An empty selection
    /// restores the default. Compilation rejects missing parameters and writable references. The choice affects neither
    /// staging copies nor publication flags.
    ///
    /// See [`Compiler`] for the `partition[i]` settings in the [compiler report](ryft_kernels::KernelCompiler::report).
    pub fn with_pointer_loads(mut self, parameters: impl IntoIterator<Item = usize>) -> Self {
        self.pointer_loads = parameters.into_iter().collect();
        self.pointer_loads.sort_unstable();
        self.pointer_loads.dedup();
        self
    }

    /// Controls whether the assembler may use the Tensor Memory Accelerator (TMA) for stores through partition views.
    /// The default allows TMA except for stores to an array that a later load can read, whose result could otherwise
    /// miss the stored elements. Disabling it can free shared memory for input tiles when a kernel also copies large
    /// tiles to an output. Loads, multicast stores, pointer stores, atomics and publication flags keep their original
    /// lowering.
    pub fn with_tma_stores(mut self, enabled: bool) -> Self {
        self.tma_stores = enabled;
        self
    }

    /// Controls what happens to an index that must be checked while the kernel runs, such as the index of a tile load
    /// without padding that comes from a table. A running cuTile kernel cannot report a failure, so compilation rejects
    /// such a kernel by default. When enabled, the kernel limits the index to its valid range instead.
    ///
    /// A kernel compiled with this option never uses an invalid index to access memory outside an array, but it
    /// accesses a different tile than requested and reports no error. For example, a load of tile `-1` returns tile
    /// `0`, and a store through a negative tile index overwrites tile `0`. Enable it only if all indices are known to
    /// be valid. The [interpreter](ryft_kernels::KernelDefinition::interpret) returns an error for an invalid index and
    /// can verify this. The compiler report lists each limited index as
    /// [`Emulated`](ryft_kernels::KernelSetting::Emulated). Indices that are proven to be valid (e.g., by the range of
    /// a loop) are not affected.
    pub fn with_clamped_indices(mut self, enabled: bool) -> Self {
        self.clamped_indices = enabled;
        self
    }

    /// Splits a [gather](PeerKernel::programs_per_shard) into one launch per rank. Compilation rejects any other
    /// kernel when enabled. The launcher can overlap the local launch with copies of the remaining shards.
    pub fn with_per_shard_launches(mut self, enabled: bool) -> Self {
        self.per_shard = enabled;
        self
    }

    /// Emits static tensor view dimensions. The argument ABI still carries the verified shape and strides.
    pub fn with_static_shapes(mut self, enabled: bool) -> Self {
        self.static_shapes = enabled;
        self
    }

    /// Requests `num_cta_in_cga` cooperating thread blocks per tile block. The compiler chooses their roles.
    /// The grid still counts tile blocks. Use [`None`] to leave the choice to the compiler.
    ///
    /// # Errors
    ///
    /// Rejects values other than powers of two through 16. Compilation also checks the target.
    pub fn with_cluster_size(mut self, size: Option<u32>) -> Result<Self, Error> {
        if size.is_some_and(|size| !matches!(size, 1 | 2 | 4 | 8 | 16)) {
            return Err(Error::Invalid { message: "cluster size must be a power of two from 1 to 16".into() });
        }
        self.cluster_size = size;
        Ok(self)
    }

    /// Selects an explicitly bound native implementation, including its per-shard launch policy. Compilation rejects
    /// incompatible definitions, targets, grids and Tile IR tuning options. Use ordinary [`Options`] as a separate
    /// fallback candidate. Native code is never selected implicitly.
    pub fn with_ptx(mut self, kernel: PtxKernel) -> Self {
        self.per_shard = kernel.uses_per_shard_launches();
        self.ptx = Some(kernel);
        self
    }

    /// Bounds admitted instructions and literal expansion between `1` and `1_000_000`. A generated uniform zero or one
    /// tile stores a single element regardless of the number of lanes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] when `maximum` is zero or exceeds `1_000_000`.
    pub fn with_maximum_instructions(mut self, maximum: usize) -> Result<Self, Error> {
        if !(1..=MAXIMUM_INSTRUCTIONS).contains(&maximum) {
            return Err(Error::Invalid { message: "instruction budget must be between 1 and 1000000".into() });
        }
        self.maximum_instructions = maximum;
        Ok(self)
    }

    /// Sets the deadline of the assembler invocation and the total deadline of one admission or compilation, including
    /// toolchain probes and artifact validation. The total deadline must exceed the positive compiler deadline and be
    /// at most 86,400 seconds. A blocking system call, lowering, or process cleanup can delay timeout reporting.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] when the deadlines do not satisfy these bounds.
    pub fn with_timeouts(mut self, compiler: Duration, process: Duration) -> Result<Self, Error> {
        if compiler.is_zero() || process <= compiler || process > MAXIMUM_PROCESS_TIMEOUT {
            return Err(Error::Invalid {
                message: "process timeout must exceed the positive compiler timeout and be at most 86400 seconds"
                    .into(),
            });
        }
        self.compiler_timeout = compiler;
        self.process_timeout = process;
        Ok(self)
    }

    /// Controls whether [`CompiledKernel::remarks`] returns the optimization remarks of `tileiras`, which tell whether
    /// it copies tiles with the Tensor Memory Accelerator and which tensor core instructions it selects. The generated
    /// code is the same with and without them, so this option does not take part in the configuration key.
    /// A [native implementation](Self::with_ptx) has no remarks. The remarks count toward the
    /// [diagnostic limit](Self::with_maximum_diagnostic_bytes).
    pub fn with_remarks(mut self, enabled: bool) -> Self {
        self.remarks = enabled;
        self
    }

    /// Limits stdout and stderr separately for each tool invocation, including version probes. The supervisor stops the
    /// process group if either stream exceeds `maximum` bytes. Exceeding the limit during capture or after replacing
    /// invalid UTF-8 sequences returns [`Error::Tool`] with each diagnostic clipped at a character boundary.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if the limit is zero or greater than 1 MiB.
    pub fn with_maximum_diagnostic_bytes(mut self, maximum: usize) -> Result<Self, Error> {
        if !(1..=MAXIMUM_DIAGNOSTIC_BYTES).contains(&maximum) {
            return Err(Error::Invalid { message: "diagnostic limit must be between 1 byte and 1 MiB".into() });
        }
        self.maximum_diagnostic_bytes = maximum;
        Ok(self)
    }

    /// Sets the maximum number of cubin bytes accepted from the compiler.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Invalid`] if the limit is zero or greater than the restoration ceiling of 64 MiB.
    pub fn with_maximum_artifact_bytes(mut self, maximum: usize) -> Result<Self, Error> {
        if !(1..=MAXIMUM_ARTIFACT_BYTES).contains(&maximum) {
            return Err(Error::Invalid { message: "artifact limit must be between 1 byte and 64 MiB".into() });
        }
        self.maximum_artifact_bytes = maximum;
        Ok(self)
    }

    /// Returns the assembler optimization level in `0..=3`.
    pub fn optimization_level(&self) -> u8 {
        self.optimization_level
    }

    /// Returns whether the assembler should emit source line information.
    pub fn line_info(&self) -> bool {
        self.line_info
    }

    /// Returns the optional worker warps per CTA optimization hint.
    pub fn worker_warps(&self) -> Option<u32> {
        self.worker_warps
    }

    /// Returns the optional CTA occupancy optimization hint.
    pub fn occupancy(&self) -> Option<u32> {
        self.occupancy
    }

    /// Returns the sorted, distinct parameter indices selected by [`Self::with_pointer_loads`].
    pub fn pointer_loads(&self) -> &[usize] {
        &self.pointer_loads
    }

    /// Returns whether partition stores may use the Tensor Memory Accelerator.
    pub fn tma_stores(&self) -> bool {
        self.tma_stores
    }

    /// Returns whether the kernel limits indices that it cannot check to their valid range.
    pub fn clamped_indices(&self) -> bool {
        self.clamped_indices
    }

    /// Returns the Tile IR construction budget.
    pub fn maximum_instructions(&self) -> usize {
        self.maximum_instructions
    }

    /// Returns the native assembler invocation timeout.
    pub fn compiler_timeout(&self) -> Duration {
        self.compiler_timeout
    }

    /// Returns the total timeout for one admission or compilation, including toolchain probes.
    pub fn process_timeout(&self) -> Duration {
        self.process_timeout
    }

    /// Returns whether compilation keeps the optimization remarks of the assembler.
    pub fn remarks(&self) -> bool {
        self.remarks
    }

    /// Returns the maximum retained bytes per output stream.
    pub fn maximum_diagnostic_bytes(&self) -> usize {
        self.maximum_diagnostic_bytes
    }

    /// Returns the maximum accepted cubin size.
    pub fn maximum_artifact_bytes(&self) -> usize {
        self.maximum_artifact_bytes
    }

    /// Checks the selection against the full signature, including any peer references.
    fn validate_pointer_loads<E: CuTileExtension>(&self, kernel: &VerifiedKernel<'_, E>) -> Result<(), Error> {
        let parameters = kernel.definition().operation().parameters();
        for &index in &self.pointer_loads {
            if parameters.get(index).is_none_or(|parameter| parameter.access() != KernelParameterAccess::ReadOnly) {
                return Err(Error::Invalid {
                    message: format!("pointer loads require a read-only array at parameter {index}"),
                });
            }
        }
        Ok(())
    }
}

impl Default for Options {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Immutable compiler output whose construction keeps physical argument bindings paired with the validated
/// [`CudaKernelArtifact`] ABI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledKernel {
    /// Canonical CUDA binary and launch contract.
    artifact: CudaKernelArtifact,

    /// Validated physical argument sequence.
    arguments: Vec<CudaKernelParameterBinding>,

    /// Logical programs per launch when the grid is partitioned by rank.
    programs_per_shard: Option<u32>,

    /// Parameters whose tensor maps follow the ordinary arguments.
    tensor_maps: Vec<PtxTensorMap>,

    /// Canonical full array types in logical parameter order.
    parameter_types: Vec<ArrayType>,

    /// Relocatable producer compatibility key.
    configuration_key: Vec<u8>,

    /// Exact body identity checked during artifact reconstruction.
    semantic_key: String,

    /// Ryft manifest retained for reload without invoking the assembler.
    manifest: Vec<u8>,

    /// Optimization remarks of the assembler, if the options requested them.
    remarks: Option<String>,
}

impl CompiledKernel {
    /// Reconstructs an artifact from a Ryft manifest and cubin without invoking any external tool.
    ///
    /// The caller supplies the verified body whose ABI and exact semantic identity must agree with the manifest.
    /// Restoration lowers that body again with the [`Target`], code generation [`Options`], and [`KernelSchedule`]
    /// recorded in the manifest, so it applies the current admission policy and requires the assembler input to match
    /// the recorded digest. Restoration uses the absolute [instruction budget](Options::with_maximum_instructions) of
    /// `1_000_000` because the producer's per-invocation limit is excluded from compiler identity. These checks
    /// establish structural integrity while the caller remains responsible for the provenance of native executable
    /// code.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Json`] for a malformed manifest (e.g., one without a source digest) and [`Error::Artifact`]
    /// when the current lowering emits different assembler input or the manifest or cubin fails validation. Propagates
    /// lowering errors, including [`Error::Instruction`] with the location and cause of a rejected instruction.
    #[inline]
    pub fn from_manifest<E: CuTileExtension>(
        kernel: &VerifiedKernel<'_, E>,
        manifest: &[u8],
        cubin: Vec<u8>,
    ) -> Result<Self, Error> {
        Self::restore(kernel, None, manifest, cubin, None)
    }

    /// Restores a [native implementation](PtxKernel) using the original binding.
    ///
    /// # Errors
    ///
    /// In addition to [`Self::from_manifest`] errors, rejects a different PTX binding.
    pub fn from_manifest_with_ptx<E: CuTileExtension>(
        kernel: &VerifiedKernel<'_, E>,
        manifest: &[u8],
        cubin: Vec<u8>,
        ptx: &PtxKernel,
    ) -> Result<Self, Error> {
        Self::restore(kernel, None, manifest, cubin, Some(ptx))
    }

    /// Repeats lowering with the supplied bindings, including when an ordinary kernel has the same physical ABI.
    fn restore<E: CuTileExtension>(
        kernel: &VerifiedKernel<'_, E>,
        peer: Option<&PeerKernel>,
        manifest: &[u8],
        cubin: Vec<u8>,
        ptx: Option<&PtxKernel>,
    ) -> Result<Self, Error> {
        let peers = peer.map_or(&[][..], PeerKernel::peers);
        Self::validate_size(manifest.len(), cubin.len())?;
        let parsed: Manifest = serde_json::from_slice(manifest)?;
        let configuration: Configuration = serde_json::from_slice(&parsed.configuration_key)?;
        let expected_configuration_key = serde_json::to_vec(&configuration)?;

        if parsed.schema != COMPILER_SCHEMA_VERSION
            || !parsed.versions.is_compatible(bytecode_version(peers))
            || parsed.versions.nvvm_sha256 != configuration.toolchain.nvvm_sha256
            || configuration.ptx_sha256 != ptx.map(PtxKernel::digest)
            || parsed.symbol != ptx.map_or("ryft_cutile_kernel", |binding| binding.artifact().symbol())
            || parsed.calling_convention != "cutile_python_v2"
            || parsed.size_bytes != cubin.len()
            || configuration.validate().is_err()
            || parsed.configuration_key != expected_configuration_key
            || parsed.sha256 != hex::encode(Sha256::digest(&cubin))
        {
            return Err(Error::Artifact {
                message: "manifest does not match the kernel, ABI, toolchain, or bytes".into(),
            });
        }

        let semantic_key = semantic_key(kernel, peer)?;
        if parsed.semantic_digest != hex::encode(Sha256::digest(&semantic_key)) {
            return Err(Error::Artifact { message: "manifest does not match the canonical kernel identity".into() });
        }

        let assembly = Assembly::new(
            kernel,
            peer,
            configuration.target,
            &Options { ptx: ptx.cloned(), ..configuration.lowering_options() },
            &configuration.schedule(),
        )?;

        if parsed.target != assembly.target
            || parsed.block != assembly.block
            || parsed.shared_memory_bytes != assembly.shared_memory_bytes
        {
            return Err(Error::Artifact {
                message: "manifest does not match the kernel, ABI, toolchain, or bytes".into(),
            });
        }

        if parsed.source_sha256 != hex::encode(Sha256::digest(assembly.source())) {
            return Err(Error::Artifact {
                message: "manifest source digest does not match the current cuTile lowering".into(),
            });
        }

        if parsed.staging_bytes != staging_bytes(peer) {
            return Err(Error::Artifact { message: "manifest does not match the peer staging storage".into() });
        }

        if parsed.parameters != assembly.tile_ir.parameters() || parsed.grid != assembly.grid {
            return Err(Error::Artifact { message: "manifest does not match the lowered parameters or grid".into() });
        }

        Self::new(kernel, peer, parsed, manifest.to_vec(), cubin, semantic_key, assembly.programs_per_shard, ptx)
    }

    /// Serializes the manifest once while the compiler still owns the validated lowering and its digests.
    fn from_compilation<E: CuTileExtension>(
        kernel: &VerifiedKernel<'_, E>,
        peer: Option<&PeerKernel>,
        manifest: Manifest,
        cubin: Vec<u8>,
        semantic_key: String,
        programs_per_shard: Option<u32>,
        ptx: Option<&PtxKernel>,
    ) -> Result<Self, Error> {
        let encoded = serde_json::to_vec(&manifest)?;
        Self::validate_size(encoded.len(), cubin.len())?;
        Self::new(kernel, peer, manifest, encoded, cubin, semantic_key, programs_per_shard, ptx)
    }

    /// Builds the physical argument mapping and checks the cubin and launch contract for both fresh and restored
    /// kernels. The compiler supplies the lowered parameters directly and restoration verifies them by lowering again.
    fn new<E: CuTileExtension>(
        kernel: &VerifiedKernel<'_, E>,
        peer: Option<&PeerKernel>,
        parsed: Manifest,
        manifest: Vec<u8>,
        cubin: Vec<u8>,
        semantic_key: String,
        programs_per_shard: Option<u32>,
        ptx: Option<&PtxKernel>,
    ) -> Result<Self, Error> {
        let tensor_maps = ptx.map_or_else(Vec::new, |binding| binding.tensor_maps().to_vec());
        let mut arguments = Vec::new();
        for (index, parameter) in parsed.parameters.into_iter().enumerate() {
            arguments.push(CudaKernelParameterBinding::Array(index));
            arguments
                .extend(parameter.shape.into_iter().chain(parameter.strides).map(CudaKernelParameterBinding::from));
        }

        // Derive the ABI from the checked bindings. Different numbers of staged inputs can have the same total storage
        // size. Each input binds its local and remote replicas followed by its local and remote flags.
        let first = kernel.definition().operation().parameters().len();
        let count = peer.map_or(0, |definition| definition.staged_inputs().len());
        arguments.extend((first..first + 4 * count).map(CudaKernelParameterBinding::Array));
        arguments.extend((first..first + tensor_maps.len()).map(CudaKernelParameterBinding::Array));

        let mut abi = arguments.iter().map(|argument| argument.r#type()).collect::<Vec<_>>();
        if programs_per_shard.is_some() {
            abi.push(CudaKernelParameterType::Scalar(CudaScalarType::I32));
        }
        let parameter_types = kernel
            .definition()
            .operation()
            .parameters()
            .iter()
            .map(|parameter| parameter.r#type().into_owned())
            .collect();

        // Generated code assumes aligned arrays, whereas a PTX entry states its own requirement. The peer launcher
        // checks its addresses itself, because the flags of a staged input only need the alignment of a `u32`.
        let pointer_alignment = match ptx {
            Some(binding) => binding.artifact().pointer_alignment(),
            None if peer.is_some() => 1,
            None => PARAMETER_ALIGNMENT,
        };

        let artifact = CudaKernelArtifact::new(
            CudaArtifactFormat::Cubin,
            cubin,
            parsed.symbol,
            parsed.target,
            CudaKernelLaunchDimensions::new(parsed.grid, parsed.block, parsed.shared_memory_bytes)
                .map_err(|error| Error::Artifact { message: error.to_string() })?,
            CudaKernelAbi::new("cutile_python_v2", 2, abi)
                .map_err(|error| Error::Artifact { message: error.to_string() })?,
        )
        .and_then(|artifact| artifact.with_pointer_alignment(pointer_alignment))
        .and_then(|artifact| match ptx.and_then(|binding| binding.artifact().cluster()) {
            Some(cluster) => artifact.with_cluster(cluster),
            None => Ok(artifact),
        })
        .map_err(|error| Error::Artifact { message: error.to_string() })?;

        // Only automatic subdivision turns a single logical invocation into multiple physical blocks. Both compilation
        // and manifest restoration have verified the grid and the body before reaching this point.
        let artifact = if parsed.grid[0] > 1 && kernel.definition().operation().grid().rank() == 0 {
            artifact
                .with_input_snapshots(kernel, &arguments)
                .map_err(|error| Error::Artifact { message: error.to_string() })?
        } else {
            artifact
        };

        Ok(Self {
            artifact,
            arguments,
            programs_per_shard,
            tensor_maps,
            parameter_types,
            configuration_key: parsed.configuration_key,
            semantic_key,
            manifest,
            remarks: None,
        })
    }

    /// Returns the shared runtime's validated [`CudaKernelArtifact`].
    ///
    /// For whole-array maps split automatically across blocks, [`CudaKernelLauncher`](crate::CudaKernelLauncher) and
    /// [`CudaKernelGraph`](crate::CudaKernelGraph) snapshot an input if another block could overwrite it. Disjoint
    /// buffers and exact in-place updates need no copy. The check compares device address ranges and assumes that
    /// overlapping storage uses the same virtual mapping.
    ///
    /// The generated code assumes that every array starts at a multiple of 16 bytes, which holds for buffers from XLA
    /// and for CUDA allocations. A direct launch or a command buffer rejects any other pointer, such as one to a
    /// subview that starts at an arbitrary element. Copy such a subview to an aligned allocation first. For a
    /// [native implementation](PtxKernel), respect the entry point's declared alignment requirements. Declare them with
    /// [`CudaKernelArtifact::with_pointer_alignment`] on the artifact of the binding to have launches check them.
    ///
    /// Keep this artifact or restore it with [`Self::from_manifest`]. Constructing a new [`CudaKernelArtifact`] from
    /// the image and flattened ABI alone loses the array spans needed for these checks. An explicit grid retains its
    /// original partition and the caller remains responsible for ordering accesses across blocks.
    pub fn artifact(&self) -> &CudaKernelArtifact {
        &self.artifact
    }

    /// Returns the physical argument mapping into canonical parameter order.
    pub fn arguments(&self) -> &[CudaKernelParameterBinding] {
        &self.arguments
    }

    /// Returns the full canonical parameter types used to construct the signature.
    pub fn parameter_types(&self) -> &[ArrayType] {
        &self.parameter_types
    }

    /// Returns the relocatable producer configuration identity.
    pub fn configuration_key(&self) -> &[u8] {
        &self.configuration_key
    }

    /// Returns the exact checked portable body identity.
    pub fn semantic_key(&self) -> &str {
        &self.semantic_key
    }

    /// Returns the Ryft manifest for artifact reload without invoking the assembler.
    pub fn manifest(&self) -> &[u8] {
        &self.manifest
    }

    /// Returns the optimization remarks that `tileiras` printed for this kernel. Returns [`None`] for a native PTX
    /// implementation, a kernel restored from a manifest or cache, or a compilation that did not
    /// [request remarks](Options::with_remarks). Their text can change with each release of `tileiras`, so avoid
    /// relying on it in code.
    pub fn remarks(&self) -> Option<&str> {
        self.remarks.as_deref()
    }

    /// Enforces the same size bounds before decoding a persisted manifest and before publishing a fresh artifact.
    fn validate_size(manifest_bytes: usize, cubin_bytes: usize) -> Result<(), Error> {
        if manifest_bytes > MAXIMUM_MANIFEST_BYTES || cubin_bytes > MAXIMUM_ARTIFACT_BYTES {
            return Err(Error::Artifact { message: "manifest or cubin exceeds the artifact size limit".into() });
        }
        Ok(())
    }
}

/// Alignment in bytes that generated code assumes for the start of every array, because `tileiras` only copies tiles in
/// bulk from and to aligned arrays. The publication flags of a peer launch need only `u32` alignment.
pub(crate) const PARAMETER_ALIGNMENT: u64 = 16;

/// A cubin paired with the checked group signature used by [`Compiler::compile_peer`].
///
/// The owner of a launch must keep inputs immutable and reserve each output element for its writer until all kernels
/// complete. Use the original peer bindings to supply the corresponding device addresses at launch time. Each staged
/// input adds four arguments in parameter order. Bind the local array, remote destination shard, local flags and remote
/// signals. Both ranks must use the same virtual address for each staged allocation because the generated code has no
/// alias fence. Before either launch, clear incoming flags and mark a gathered input's local flags ready. Wait for both
/// ranks to finish before resetting flags or releasing storage.
///
/// The [peer launcher](crate::collectives::CudaPeerKernel) checks that data pointers are aligned to 16 bytes and flag
/// pointers to four bytes. For [per-shard launches](Self::uses_per_shard_launches) the launcher supplies any
/// tensor maps and the first logical program index. All launches use the original array bases. A multicast output
/// binds the rank's aligned shard within a shared multicast allocation. Read the local
/// replica only after every rank has completed.
#[derive(Clone, Debug)]
pub struct CompiledPeerKernel {
    /// Physical program and peer bindings shared by all ranks.
    definition: PeerKernel,

    /// The binary and physical ABI shared by all ranks.
    compiled: CompiledKernel,
}

impl CompiledPeerKernel {
    /// Restores a peer kernel without running the assembler. The caller supplies the original peer definition and
    /// remains responsible for the provenance of the native code.
    ///
    /// # Errors
    ///
    /// Propagates verification and [manifest validation](CompiledKernel::from_manifest) errors. Rejects a manifest with
    /// a different binding even if both source inputs share the same type.
    pub fn from_manifest(kernel: &PeerKernel, manifest: &[u8], cubin: Vec<u8>) -> Result<Self, Error> {
        let verified = kernel.definition().verify()?;
        let compiled = CompiledKernel::restore(&verified, Some(kernel), manifest, cubin, None)?;
        Ok(Self { definition: kernel.clone(), compiled })
    }

    /// Restores a peer kernel with its original [native binding](PtxKernel::bind_peer).
    ///
    /// # Errors
    ///
    /// In addition to [`Self::from_manifest`] errors, rejects a different PTX binding.
    pub fn from_manifest_with_ptx(
        kernel: &PeerKernel,
        manifest: &[u8],
        cubin: Vec<u8>,
        ptx: &PtxKernel,
    ) -> Result<Self, Error> {
        let verified = kernel.definition().verify()?;
        let compiled = CompiledKernel::restore(&verified, Some(kernel), manifest, cubin, Some(ptx))?;
        Ok(Self { definition: kernel.clone(), compiled })
    }

    /// Returns the checked bindings and the physical program that runs on all devices.
    #[inline]
    pub fn definition(&self) -> &PeerKernel {
        &self.definition
    }

    /// Returns the CUDA image and launch dimensions. The caller must bind the peer buffers on an NVLink fabric.
    #[inline]
    pub fn artifact(&self) -> &CudaKernelArtifact {
        self.compiled().artifact()
    }

    /// Returns the address-independent manifest for [`Self::from_manifest`].
    #[inline]
    pub fn manifest(&self) -> &[u8] {
        self.compiled().manifest()
    }

    /// Returns the [optimization remarks](CompiledKernel::remarks) of the assembler, if the options requested them.
    pub fn remarks(&self) -> Option<&str> {
        self.compiled().remarks()
    }

    /// Returns whether each physical launch covers a separate [shard](PeerKernel::programs_per_shard).
    /// The launcher supplies the starting logical program index after the ordinary arguments and any tensor maps.
    pub fn uses_per_shard_launches(&self) -> bool {
        self.compiled.programs_per_shard.is_some()
    }

    /// Number of logical programs per shard, independent of the persistent worker count.
    pub(crate) fn programs_per_shard(&self) -> Option<u32> {
        self.compiled.programs_per_shard
    }

    /// Parameters with read-only tensor map arguments, in physical argument order.
    pub(crate) fn tensor_maps(&self) -> &[PtxTensorMap] {
        &self.compiled.tensor_maps
    }

    /// Shares the validated ABI with the peer launcher without admitting a peer kernel to local execution.
    pub(crate) fn compiled(&self) -> &CompiledKernel {
        &self.compiled
    }
}

/// Maximum admitted instruction and literal element budget.
const MAXIMUM_INSTRUCTIONS: usize = 1_000_000;

/// Maximum outer process supervision timeout (i.e., 24 hours).
const MAXIMUM_PROCESS_TIMEOUT: Duration = Duration::from_secs(86_400);

/// Maximum serialized manifest or configuration size.
const MAXIMUM_MANIFEST_BYTES: usize = 1024 * 1024;

/// Maximum number of bytes retained per subprocess stream.
const MAXIMUM_DIAGNOSTIC_BYTES: usize = 1024 * 1024;

/// Absolute ceiling on a produced or restored cubin.
const MAXIMUM_ARTIFACT_BYTES: usize = 64 * 1024 * 1024;

/// Serialized architecture record shared across compiler configuration keys.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TargetRecord {
    /// CUDA architecture revision (e.g., `(12, 1)`).
    compute_capability: (u32, u32),
}

impl TryFrom<TargetRecord> for Target {
    type Error = Error;

    fn try_from(value: TargetRecord) -> Result<Self, Error> {
        Self::new(value.compute_capability.0, value.compute_capability.1)
    }
}

impl From<Target> for TargetRecord {
    fn from(value: Target) -> Self {
        Self { compute_capability: value.compute_capability() }
    }
}

/// Relocatable SHA-256 digests of the native compiler binaries and companion library, computed without launching
/// compiler subprocesses.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Toolchain {
    /// Lowercase hexadecimal SHA-256 digest of the `tileiras` executable.
    tileiras_sha256: String,

    /// Lowercase hexadecimal SHA-256 digest of the companion `ptxas` executable.
    ptxas_sha256: String,

    /// Lowercase hexadecimal SHA-256 digest of the companion `libnvvm` library.
    nvvm_sha256: String,
}

impl Toolchain {
    /// Returns whether all three component digests are lowercase 64-character hexadecimal SHA-256 strings.
    fn is_valid(&self) -> bool {
        [&self.tileiras_sha256, &self.ptxas_sha256, &self.nvvm_sha256]
            .into_iter()
            .all(|digest| digest.len() == 64 && digest.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')))
    }
}

/// Relocatable producer identity serialized independently of host paths, process controls, and invocation values.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Configuration {
    /// Lowering and contract schema.
    schema: u32,

    /// Digest of the producer's lowering, computed by [`lowering_sha256`].
    lowering_sha256: String,

    /// SHA-256 digests of the installed `tileiras`, `ptxas`, and `libnvvm` files without host paths.
    toolchain: Toolchain,

    /// Exact compiler target.
    target: Target,

    /// Assembler optimization level in `0..=3`.
    optimization_level: u8,

    /// Whether the assembler should emit source line information.
    line_info: bool,

    /// Optional worker warps per CTA hint (i.e., `num_worker_warps_per_cta`).
    worker_warps: Option<u32>,

    /// Optional CTA occupancy hint (i.e., `occupancy`).
    occupancy: Option<u32>,

    /// Sorted, distinct indices of read-only array parameters lowered with element pointers.
    pointer_loads: Vec<usize>,

    /// Whether the assembler may use the Tensor Memory Accelerator for partition stores.
    tma_stores: bool,

    /// Whether indices that would need a runtime check are limited to their valid range.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    clamped_indices: bool,

    /// Whether to split the launch by rank.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    per_shard: bool,

    /// Whether input shapes are static in tensor views.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    static_shapes: bool,

    /// Requested number of cooperating CTAs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cluster_size: Option<u32>,

    /// Native source, trusted definition, target, entry point, maps and launch dimensions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ptx_sha256: Option<String>,

    /// Requested upper bound on the physical block count of each launch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    persistent_workers: Option<NonZeroUsize>,

    /// Explicit scratch resource bound from the canonical schedule.
    maximum_scratch_bytes: Option<usize>,
}

impl Configuration {
    /// Creates the relocatable producer identity from the toolchain digests, target, code generation options, and
    /// canonical schedule.
    fn new(toolchain: Toolchain, target: Target, options: &Options, schedule: &KernelSchedule) -> Self {
        Self {
            schema: COMPILER_SCHEMA_VERSION,
            lowering_sha256: lowering_sha256(),
            toolchain,
            target,
            optimization_level: options.optimization_level(),
            line_info: options.line_info(),
            worker_warps: options.worker_warps(),
            occupancy: options.occupancy(),
            pointer_loads: options.pointer_loads().to_vec(),
            tma_stores: options.tma_stores(),
            clamped_indices: options.clamped_indices(),
            per_shard: options.per_shard,
            static_shapes: options.static_shapes,
            cluster_size: options.cluster_size,
            ptx_sha256: options.ptx.as_ref().map(PtxKernel::digest),
            persistent_workers: schedule.persistent_workers(),
            maximum_scratch_bytes: schedule.maximum_scratch_bytes(),
        }
    }

    /// Returns whether this recorded configuration matches the requested `target`, `options`, and `schedule` without
    /// requiring a live `tileiras` installation.
    fn matches(&self, target: Target, options: &Options, schedule: &KernelSchedule) -> bool {
        self.target == target
            && self.optimization_level == options.optimization_level()
            && self.line_info == options.line_info()
            && self.worker_warps == options.worker_warps()
            && self.occupancy == options.occupancy()
            && self.pointer_loads == options.pointer_loads()
            && self.tma_stores == options.tma_stores()
            && self.clamped_indices == options.clamped_indices()
            && self.per_shard == options.per_shard
            && self.static_shapes == options.static_shapes
            && self.cluster_size == options.cluster_size
            && self.ptx_sha256 == options.ptx.as_ref().map(PtxKernel::digest)
            && self.persistent_workers == schedule.persistent_workers()
            && self.maximum_scratch_bytes == schedule.maximum_scratch_bytes()
    }

    /// Validates a deserialized producer configuration against the current compiler schema, lowering digest, toolchain
    /// digests, and option bounds.
    fn validate(&self) -> Result<(), Error> {
        if self.schema != COMPILER_SCHEMA_VERSION {
            return Err(Error::Invalid {
                message: format!(
                    "unsupported compiler configuration schema `{}` (expected `{COMPILER_SCHEMA_VERSION}`)",
                    self.schema,
                ),
            });
        }
        if self.lowering_sha256 != lowering_sha256() {
            return Err(Error::Invalid {
                message: "recorded compiler configuration belongs to a different cuTile lowering".into(),
            });
        }

        if !self.toolchain.is_valid() {
            return Err(Error::Invalid { message: "invalid recorded compiler toolchain".into() });
        }

        if self.optimization_level > 3
            || self.worker_warps.is_some_and(|warps| !matches!(warps, 1 | 2 | 4 | 8 | 16 | 32))
            || self.occupancy.is_some_and(|occupancy| !(1..=32).contains(&occupancy))
            || !self.pointer_loads.is_sorted_by(|a, b| a < b)
            || self.cluster_size.is_some_and(|size| !matches!(size, 1 | 2 | 4 | 8 | 16))
            || self.ptx_sha256.as_ref().is_some_and(|hash| hash.len() != 64 || hex::decode(hash).is_err())
        {
            return Err(Error::Invalid { message: "invalid recorded compiler options".into() });
        }
        Ok(())
    }

    /// Reconstructs the recorded code generation [`Options`] with the largest instruction budget a producer can use.
    fn lowering_options(&self) -> Options {
        Options {
            optimization_level: self.optimization_level,
            line_info: self.line_info,
            worker_warps: self.worker_warps,
            occupancy: self.occupancy,
            pointer_loads: self.pointer_loads.clone(),
            tma_stores: self.tma_stores,
            clamped_indices: self.clamped_indices,
            per_shard: self.per_shard,
            static_shapes: self.static_shapes,
            cluster_size: self.cluster_size,
            maximum_instructions: MAXIMUM_INSTRUCTIONS,
            ..Options::new()
        }
    }

    /// Reconstructs the compilation [`KernelSchedule`] recorded in this configuration.
    fn schedule(&self) -> KernelSchedule {
        let mut schedule = KernelSchedule::default();
        if let Some(workers) = self.persistent_workers {
            schedule = schedule.with_persistent_workers(workers);
        }
        if let Some(bytes) = self.maximum_scratch_bytes {
            schedule = schedule.with_maximum_scratch_bytes(bytes);
        }
        schedule
    }
}

/// Input to the toolkit assembler with the launch dimensions required by that source. Ordinary Tile IR lowering
/// validates the kernel and determines its parameter layout and grid for both assemblers.
struct Assembly {
    /// Checked portable lowering and physical ABI.
    tile_ir: lowering::TileIr,

    /// Explicit implementation with a matching definition and launch.
    ptx: Option<PtxKernel>,

    /// Number of blocks in one physical launch.
    grid: [u32; 3],

    /// Logical program count per independent shard.
    programs_per_shard: Option<u32>,

    /// Actual assembler target, including any architecture-specific suffix.
    target: String,

    /// Threads per block in each dimension.
    block: [u32; 3],

    /// Dynamic shared memory requested per block.
    shared_memory_bytes: u32,
}

impl Assembly {
    /// Selects the same source and launch contract for fresh compilation and manifest restoration.
    fn new<E: CuTileExtension>(
        kernel: &VerifiedKernel<'_, E>,
        peer: Option<&PeerKernel>,
        target: Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<Self, Error> {
        let tile_ir = lowering::lower_with_peers(kernel, peer, target, options, schedule)?;
        let grid = tile_ir.grid();
        let programs_per_shard = tile_ir.programs_per_shard();
        let ptx = options.ptx.clone();
        let (target, block, shared_memory_bytes) = if let Some(binding) = &ptx {
            binding.validate(&semantic_key(kernel, peer)?, target, options)?;
            let artifact = binding.artifact();
            let launch = artifact.launch_dimensions();
            if launch.grid() != grid {
                return Err(Error::Invalid { message: "PTX grid differs from the verified launch grid".into() });
            }
            (artifact.target_architecture().to_owned(), launch.block(), launch.dynamic_shared_memory_bytes())
        } else {
            (target.architecture(), [1, 1, 1], 0)
        };
        Ok(Self { tile_ir, ptx, grid, programs_per_shard, target, block, shared_memory_bytes })
    }

    /// Returns the exact bytes to hash and pass to the selected assembler.
    fn source(&self) -> &[u8] {
        self.ptx.as_ref().map_or_else(|| self.tile_ir.bytecode(), |binding| binding.artifact().image())
    }
}

/// Explicit array constraints shared by the lowering and runtime artifact reconstruction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameter {
    /// Name of the public cuTile data type.
    #[serde(rename = "dtype")]
    data_type: String,

    /// Static shape in signed `i32` ABI units.
    shape: Vec<i32>,

    /// Dense element strides in signed `i32` ABI units.
    strides: Vec<i32>,
}

impl Parameter {
    /// Builds pointer-free array constraints from canonical static array metadata.
    fn from_type(array_type: &ArrayType) -> Result<Self, Error> {
        if array_type.memory() != Memory::Device || !array_type.has_contiguous_row_major_layout() {
            return Err(Error::Unsupported {
                operation: "parameter",
                reason: "requires dense row-major device arrays".into(),
            });
        }

        validate_local_sharding(array_type)?;
        let data_type = data_type_name(array_type.data_type())
            .ok_or_else(|| Error::Unsupported {
                operation: "parameter",
                reason: format!("unsupported data type `{}`", array_type.data_type()),
            })?
            .to_owned();

        let shape = array_type.static_shape().ok_or_else(|| Error::Unsupported {
            operation: "parameter",
            reason: "requires static array shapes".into(),
        })?;
        if shape.dimensions().contains(&0) {
            return Err(Error::Unsupported {
                operation: "parameter",
                reason: "zero-sized external arrays have no admitted CUDA pointer contract".into(),
            });
        }

        if shape.dimensions().iter().any(|&extent| extent > i32::MAX as usize) {
            return Err(Error::Unsupported {
                operation: "parameter",
                reason: "array shape exceeds the signed `i32` ABI".into(),
            });
        }

        if !matches!(shape.element_count(), Ok(count) if count <= i32::MAX as usize) {
            return Err(Error::Unsupported {
                operation: "parameter",
                reason: "array size exceeds the signed `i32` ABI".into(),
            });
        }

        // A rank-0 logical array has one physical element in the public ahead-of-time partition view contract.
        if shape.dimensions().is_empty() {
            return Ok(Self { data_type, shape: vec![1], strides: vec![1] });
        }

        let strides = shape.row_major_strides().into_iter().map(|stride| stride as i32).collect();
        let shape = shape.dimensions().iter().map(|&extent| extent as i32).collect();

        Ok(Self { data_type, shape, strides })
    }
}

/// Installed toolchain, probed by the compiler before compilation and checked on restoration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Versions {
    /// Version that the selected `tileiras` reports.
    tileiras: String,

    /// Version that the `ptxas` beside the selected `tileiras` reports.
    ptxas: String,

    /// SHA-256 digest of the `libnvvm` that the selected `tileiras` loads, which reports no version.
    nvvm_sha256: String,
}

impl Versions {
    /// Reports both companion versions when either cannot assemble the required bytecode.
    fn validate(&self, minimum: BytecodeVersion) -> Result<(), Error> {
        if !self.is_compatible(minimum) {
            return Err(Error::Incompatible {
                message: format!(
                    "requires CUDA toolkit `{}` or newer, found `tileiras` `{}` and `ptxas` `{}`",
                    minimum, self.tileiras, self.ptxas,
                ),
            });
        }

        Ok(())
    }

    /// Checks the recorded compiler versions and NVVM digest against the bytecode being assembled.
    fn is_compatible(&self, minimum: BytecodeVersion) -> bool {
        for version in [&self.tileiras, &self.ptxas] {
            let mut components = version.split('.');
            let (Some(major), Some(minor), Some(patch), None) =
                (components.next(), components.next(), components.next(), components.next())
            else {
                return false;
            };

            if ![major, minor, patch]
                .into_iter()
                .all(|part| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
            {
                return false;
            }

            let (Ok(major), Ok(minor), Ok(_)) = (major.parse::<u32>(), minor.parse::<u32>(), patch.parse::<u32>())
            else {
                return false;
            };
            if (major, minor) < (u32::from(minimum.major), u32::from(minimum.minor)) {
                return false;
            }
        }

        self.nvvm_sha256.len() == 64 && self.nvvm_sha256.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    }
}

/// Ryft manifest, distinct from upstream compiler output formats.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    /// Ryft manifest schema version.
    schema: u32,

    /// Installed toolchain that compiled the cubin.
    versions: Versions,

    /// SHA-256 digest of the canonical body identity and any peer bindings.
    semantic_digest: String,

    /// Relocatable producer and target identity.
    configuration_key: Vec<u8>,

    /// Requested native GPU architecture.
    target: String,

    /// Exported entry symbol.
    symbol: String,

    /// Versioned public argument convention.
    calling_convention: String,

    /// Explicit array constraints in canonical parameter order.
    parameters: Vec<Parameter>,

    /// Staged array and flag bytes per device including any local shard, before CUDA allocation rounding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    staging_bytes: Option<[usize; 2]>,

    /// Physical tile grid.
    grid: [u32; 3],

    /// Required CUDA thread block dimensions.
    block: [u32; 3],

    /// Dynamic shared memory launch size.
    shared_memory_bytes: u32,

    /// Expected cubin byte count.
    size_bytes: usize,

    /// Expected cubin digest.
    sha256: String,

    /// Digest of the Tile IR bytecode or PTX from which the cubin was compiled.
    source_sha256: String,
}

/// Returns the allocation sizes derived from a checked peer binding. The portable bounds cover every shard.
fn staging_bytes(kernel: Option<&PeerKernel>) -> Option<[usize; 2]> {
    let staged = kernel?.staged_inputs();
    if staged.is_empty() {
        return None;
    }
    let data = staged.iter().map(|layout| layout.data_bytes() * layout.shards()).sum();
    let flags = staged.iter().map(|layout| layout.flag_bytes() * layout.shards()).sum();
    Some([data, flags])
}

/// Ordinary kernels retain the original bytecode contract. Peer access uses the Tile IR 13.5 pointer attributes.
const fn bytecode_version(peers: &[PeerBinding]) -> BytecodeVersion {
    if peers.is_empty() { BytecodeVersion::V13_3 } else { BytecodeVersion::V13_5 }
}

/// Two parameter bindings may read different inputs even when they produce identical Tile IR and ABI.
fn semantic_key<E: KernelExtension>(
    kernel: &VerifiedKernel<'_, E>,
    peer: Option<&PeerKernel>,
) -> Result<String, Error> {
    let key = kernel.definition().semantic_key()?;
    let Some(peer) = peer else { return Ok(key) };
    // Multicast views describe one shard. Identical Tile IR can sum different numbers of inputs or write different
    // numbers of replicas.
    if peer.summed_input().is_some() || peer.multicast_output().is_some() {
        Ok(serde_json::to_string(&(key, peer.peers(), peer.ranks()))?)
    } else {
        Ok(serde_json::to_string(&(key, peer.peers()))?)
    }
}

/// Checks whether all sharding placement is local to the manually partitioned program.
fn validate_local_sharding(array_type: &ArrayType) -> Result<(), Error> {
    if let Some(sharding) = array_type.sharding() {
        let mesh = sharding.mesh();
        let dimensions_local = sharding.dimensions().iter().all(|dimension| match dimension {
            ShardingDimension::Replicated => true,
            ShardingDimension::Sharded(names) => {
                names.iter().all(|name| mesh.axis_type(name) == Some(MeshAxisType::Manual))
            }
            ShardingDimension::Unconstrained => false,
        });

        let axes_local = sharding
            .varying_manual_axes()
            .iter()
            .chain(sharding.unreduced_axes())
            .chain(sharding.reduced_axes())
            .all(|name| mesh.axis_type(name) == Some(MeshAxisType::Manual));

        if !dimensions_local || !axes_local {
            return Err(Error::Unsupported {
                operation: "parameter",
                reason: "requires local manual-only sharding".into(),
            });
        }
    }
    Ok(())
}

/// Returns the manifest data type name of `data_type`, or [`None`] when cuTile parameters do not admit it.
fn data_type_name(data_type: DataType) -> Option<&'static str> {
    match data_type {
        DataType::Boolean => Some("bool_"),
        DataType::I8 => Some("int8"),
        DataType::I16 => Some("int16"),
        DataType::I32 => Some("int32"),
        DataType::I64 => Some("int64"),
        DataType::U8 => Some("uint8"),
        DataType::U16 => Some("uint16"),
        DataType::U32 => Some("uint32"),
        DataType::U64 => Some("uint64"),
        DataType::F8E4M3FN => Some("float8_e4m3fn"),
        DataType::F8E5M2 => Some("float8_e5m2"),
        DataType::BF16 => Some("bfloat16"),
        DataType::F16 => Some("float16"),
        DataType::F32 => Some("float32"),
        DataType::F64 => Some("float64"),
        _ => None,
    }
}

/// Flattens the logical parallel axes into a launch grid. Lowering can further subdivide a whole-array map when the
/// logical grid has no axes.
fn launch_grid<E: KernelExtension>(kernel: &VerifiedKernel<'_, E>) -> Result<[u32; 3], Error> {
    let count = kernel.definition().operation().grid().parallel_count().ok_or_else(|| Error::Unsupported {
        operation: KERNEL_CALL_OPERATION_NAME,
        reason: "requires a statically specialized grid".into(),
    })?;
    if count > i32::MAX as usize {
        return Err(Error::Unsupported {
            operation: KERNEL_CALL_OPERATION_NAME,
            reason: "parallel grid exceeds the signed `i32` launch range".into(),
        });
    }

    Ok([count.max(1) as u32, 1, 1])
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashSet;

    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use ryft_core::{
        ArrayIrOperation, ArrayOperation, Context, Dimension, DimensionBounds, DimensionVariable, DotAlgorithmPreset,
        DotOperation, Layout, LogicalMesh, MeshAxis, ReferenceRead, ReferenceWrite, Shape, Sharding, TiledLayout,
    };
    use ryft_kernels::{
        Grid, GridAxis, KernelCallOperation, KernelContextExtension, KernelDefinition, KernelParameter,
        KernelParameterAccess,
    };
    use ryft_macros::kernel;

    use crate::tests::test_cubin;

    use super::*;

    /// Restores a structurally valid cuTile output for artifact and adapter tests.
    pub(super) fn fixture_output() -> (KernelDefinition, CompiledKernel) {
        let definition = definition(false);
        let verified = definition.verify().unwrap();
        let output = fixture_output_for(&verified);
        (definition, output)
    }

    /// Restores a structurally valid cuTile output for `verified`.
    pub(crate) fn fixture_output_for<E: CuTileExtension>(verified: &VerifiedKernel<'_, E>) -> CompiledKernel {
        fixture_output_with_options(verified, &Options::default())
    }

    /// Restores a structurally valid cuTile output for `verified` compiled with `options`.
    pub(super) fn fixture_output_with_options<E: CuTileExtension>(
        verified: &VerifiedKernel<'_, E>,
        options: &Options,
    ) -> CompiledKernel {
        let bytes = cubin();
        let manifest = serde_json::to_vec(&manifest_with_options(verified, &bytes, options)).unwrap();
        CompiledKernel::from_manifest(verified, &manifest, bytes).unwrap()
    }

    /// A whole-array copy with separate input and output pointers and automatic subdivision.
    pub(crate) fn split_copy(elements: usize) -> KernelDefinition {
        let vector = ArrayType::new_static(DataType::I64, [elements]);
        let input = KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let output = KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap();
        KernelDefinition::trace(call, |(references, _)| references[1].write(&references[0].read()?)).unwrap()
    }

    /// The tiled product with partial rows, columns and contraction tiles.
    pub(super) fn partial_matmul() -> KernelDefinition {
        #[kernel(crate = "ryft_kernels", requires = left.shape()[1] == right.shape()[0])]
        fn matmul(
            #[input(data_type = F32, rank = 2)] left: &ryft_core::Array,
            #[input(data_type = F32, rank = 2)] right: &ryft_core::Array,
            #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]], tile = [32, 32], boundary = masked)]
            output: &mut ryft_core::Array,
        ) {
            let [row, column] = output.tile_index();
            let left_tiles = left.tiles([32, 32]).pad(0.0);
            let right_tiles = right.tiles([32, 32]).pad(0.0);
            let mut accumulator = zeros::<f32>([32, 32]);

            for depth in 0..left.shape()[1].div_ceil(32) {
                let left_tile = left_tiles.load([row, depth]);
                let right_tile = right_tiles.load([depth, column]);
                accumulator += left_tile.dot(right_tile);
            }
            output.store(accumulator);
        }

        let left = ArrayType::new_static(DataType::F32, [33, 35]);
        let right = ArrayType::new_static(DataType::F32, [35, 34]);
        matmul::definition(&left, &right).unwrap()
    }

    /// Copies the pair of matrix rows that a runtime index selects. Each pair is a complete tile and has no padding.
    pub(super) fn selected_rows() -> KernelDefinition {
        #[kernel(crate = "ryft_kernels")]
        fn select(
            #[input(data_type = I32, rank = 0)] index: &Array,
            #[input(data_type = F32, rank = 2)] values: &Array,
            #[output(data_type = F32, shape = [2, 4])] output: &mut Array,
        ) {
            let rows = values.tiles([2, 4]);
            output.store(rows.load([index.load(), 0i32]));
        }

        select::definition(&ArrayType::scalar(DataType::I32), &ArrayType::new_static(DataType::F32, [4, 4])).unwrap()
    }

    /// A `BF16` product followed by an `F32` fused multiply-add, both staged as explicit cuTile intrinsics.
    pub(super) fn intrinsic_product() -> KernelDefinition<TileIntrinsic> {
        #[kernel(crate = "ryft_kernels", extension = TileIntrinsic)]
        fn multiply(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = F32, rank = 2)] addend: &Array,
            #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
        ) {
            let value = addend.load();
            let result = mma(left.load(), right.load(), value);
            output.store(fma(result, value, value));
        }

        let left = ArrayType::new_static(DataType::BF16, [64, 32]);
        let right = ArrayType::new_static(DataType::BF16, [32, 128]);
        let addend = ArrayType::new_static(DataType::F32, [64, 128]);
        multiply::definition(&left, &right, &addend).unwrap()
    }

    /// Two clipped four-element tiles update only the selected six-element cache row.
    pub(super) fn cache_update() -> KernelDefinition {
        #[kernel(crate = "ryft_kernels")]
        fn update_cache(
            #[input(data_type = I32, rank = 0)] row: &ryft_core::Array,
            #[input(data_type = I32, rank = 1)] values: &ryft_core::Array,
            #[inout(data_type = I32, rank = 2)] cache: &mut ryft_core::Array,
        ) {
            let destination = cache.dynamic_index(0, row.load()).tiles([4]);
            let source = values.tiles([4]).pad(0);
            destination.store([0i32], source.load([0i32]));
            destination.store([1i32], source.load([1i32]));
        }

        update_cache::definition(
            &ArrayType::scalar(DataType::I32),
            &ArrayType::new_static(DataType::I32, [6]),
            &ArrayType::new_static(DataType::I32, [3, 6]),
        )
        .unwrap()
    }

    /// Creates a verified mutable tile with identical ABI and two distinguishable effectful bodies.
    pub(super) fn definition(twice: bool) -> KernelDefinition {
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::I32, [2, 3]),
                    KernelParameterAccess::ReadWrite,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            let value = references[0].read()?;
            references[0].write(&value)?;
            if twice {
                references[0].write(&value)?;
            }
            Ok(())
        })
        .unwrap()
    }

    /// Minimal CUDA ELF metadata used for structural validation.
    pub(super) fn cubin() -> Vec<u8> {
        test_cubin(121, &[])
    }

    /// Builds compiler metadata independently of the compiler subprocess.
    fn manifest<E: CuTileExtension>(kernel: &VerifiedKernel<'_, E>, bytes: &[u8]) -> Manifest {
        manifest_with_options(kernel, bytes, &Options::default())
    }

    /// Returns the shared test toolchain digests.
    pub(super) fn test_toolchain() -> Toolchain {
        Toolchain {
            tileiras_sha256: hex::encode(Sha256::digest("tileiras")),
            ptxas_sha256: hex::encode(Sha256::digest("ptxas")),
            nvvm_sha256: hex::encode(Sha256::digest("nvvm")),
        }
    }

    /// Returns the shared test toolchain versions.
    fn test_versions() -> Versions {
        Versions {
            tileiras: "13.3.36".into(),
            ptxas: "13.3.73".into(),
            nvvm_sha256: hex::encode(Sha256::digest("nvvm")),
        }
    }

    /// Builds compiler metadata with explicit code generation `options`.
    fn manifest_with_options<E: CuTileExtension>(
        kernel: &VerifiedKernel<'_, E>,
        bytes: &[u8],
        options: &Options,
    ) -> Manifest {
        let target = Target::new(12, 1).unwrap();
        let schedule = KernelSchedule::default();
        let versions = test_versions();
        let configuration = Configuration::new(test_toolchain(), target, options, &schedule);

        let lowered = lowering::lower(kernel, target, options, &schedule).unwrap();
        Manifest {
            schema: COMPILER_SCHEMA_VERSION,
            versions,
            semantic_digest: hex::encode(Sha256::digest(kernel.definition().semantic_key().unwrap())),
            configuration_key: serde_json::to_vec(&configuration).unwrap(),
            target: target.architecture(),
            symbol: "ryft_cutile_kernel".into(),
            calling_convention: "cutile_python_v2".into(),
            parameters: lowered.parameters().to_vec(),
            staging_bytes: None,
            grid: lowered.grid(),
            block: [1, 1, 1],
            shared_memory_bytes: 0,
            size_bytes: bytes.len(),
            sha256: hex::encode(Sha256::digest(bytes)),
            source_sha256: hex::encode(Sha256::digest(lowered.bytecode())),
        }
    }

    /// Copies 67 elements through a private slot, publishing the snapshot at the corresponding wait.
    pub(super) fn private_copy() -> KernelDefinition {
        let vector = ArrayType::new_static(DataType::F32, [67]);
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();

            let slot = context.scratch::<f32>([67], 16)?;
            let token = context.async_copy(&references[0], &slot)?;
            context.wait(&token)?;
            references[1].write(&slot.read()?)
        })
        .unwrap()
    }

    /// Copies one scalar from a peer. Either local scalar has the right shape to supply the peer input.
    pub(super) fn peer_copy(source: usize) -> PeerKernel {
        let input =
            KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadOnly).unwrap();
        let output =
            KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![input.clone(), output, input.clone(), input]).unwrap();
        let definition =
            KernelDefinition::trace(call, |(references, _)| references[1].write(&references[3].read()?)).unwrap();
        PeerKernel::new(definition, vec![PeerBinding::Input { parameter: 3, source }]).unwrap()
    }

    /// The same eight-element tiles can sum different group sizes. Six-element tiles require padding.
    pub(super) fn summed_input<const RANKS: usize, const WIDTH: usize>() -> PeerKernel {
        #[kernel(crate = "ryft_kernels", grid(row = 2))]
        fn reduce<const N: usize, const SIZE: usize>(
            #[input(data_type = U32, rank = 2)] local: &Array,
            #[input(sum = local, ranks = N, block = [1, SIZE], index = [0, row])] total: &Array,
            #[output(data_type = U32, shape = [1, SIZE * 2], block = [1, SIZE], index = [0, row])] result: &mut Array,
        ) {
            result.store(total.load());
        }

        reduce::definition::<RANKS, WIDTH>(&ArrayType::new_static(DataType::U32, [1, 16])).unwrap()
    }

    /// Writes one fixed-size shard without reading a previous value or depending on the number of ranks.
    pub(super) fn multicast_output<const RANKS: usize, const WIDTH: usize>() -> PeerKernel {
        #[kernel(crate = "ryft_kernels")]
        fn clear<const N: usize, const SIZE: usize>(
            #[output(multicast, ranks = N, data_type = I32, shape = [SIZE])] result: &mut Array,
        ) {
            result.store(zeros::<i32>([SIZE]));
        }

        clear::definition::<RANKS, WIDTH>().unwrap()
    }

    /// The second grid axis selects the window. Four consumers share two chunks, each supplied by one producer.
    pub(super) fn staged_copy() -> PeerKernel {
        #[kernel(crate = "ryft_kernels", grid(group = 4, row = 3))]
        fn copy(
            #[input(data_type = F32, rank = 2)] local: &Array,
            #[input(peer = local, chunk_elements = 8, block = [2, 8], index = [row, 0])] remote: &Array,
            #[output(data_type = F32, shape = [6, 32], block = [2, 8], index = [row, group])] out: &mut Array,
        ) {
            out.store(remote.load());
        }
        copy::definition(&ArrayType::new_static(DataType::F32, [6, 8])).unwrap()
    }

    /// Each row window stays within one shard. The dot and the stored values are independent of the absolute row.
    #[kernel(
        crate = "ryft_kernels",
        grid(row = grouped(2 * (left.shape()[0] / 128), 2), column = right.shape()[1] / 128),
    )]
    fn gathered_product(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[input(gather = left, block = [128, left.shape()[1]], index = [row, 0])] gathered: &Array,
        #[output(
            data_type = F32, shape = [2 * left.shape()[0], right.shape()[1]],
            block = [128, 128], index = [row, column],
        )]
        product: &mut Array,
    ) {
        let tiles = gathered.tiles([128, 128]).pad(0.0);
        let weights = right.tiles([128, 128]).pad(0.0);
        let mut total = zeros::<f32>([128, 128]);
        for step in 0..left.shape()[1] / 128 {
            total += tiles.load([0, step]).dot::<f32>(weights.load([step, column]));
        }
        product.store(total);
    }

    /// A gathered product with four independent programs per shard and two read-only matrix inputs.
    pub(super) fn ptx_product() -> PeerKernel {
        let matrix = ArrayType::new_static(DataType::BF16, [256, 256]);
        gathered_product::definition(&matrix, &matrix).unwrap()
    }

    /// Declares a PTX entry for binding and manifest checks. Never assemble or execute this image.
    pub(super) fn ptx_artifact(abi: CudaKernelAbi, blocks: u32) -> CudaKernelArtifact {
        CudaKernelArtifact::new(
            CudaArtifactFormat::Ptx,
            b".version 8.8".as_slice(),
            "ryft_cutile_kernel",
            "sm_100a",
            CudaKernelLaunchDimensions::from_1d(blocks, 192).unwrap(),
            abi,
        )
        .unwrap()
    }

    /// Creates an unsharded product of two 32×32 `F32` inputs that applies `operation`.
    pub(super) fn dot_definition(operation: DotOperation) -> KernelDefinition {
        let r#type = ArrayType::new_static(DataType::F32, [32, 32]);
        let call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(r#type.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(r#type, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let inputs = [references[0].read()?, references[1].read()?];

            let operation = ArrayIrOperation::from(ArrayOperation::Dot(operation));
            references[2].write(&inputs[0].context().bind(operation, vec![], &inputs)?.remove(0))
        })
        .unwrap()
    }

    #[test]
    fn test_error_display() {
        assert_eq!(
            Error::Invalid { message: "bad option".into() }.to_string(),
            "invalid cuTile configuration: bad option",
        );
        assert_eq!(
            Error::Unsupported { operation: "dot", reason: "unsupported precision".into() }.to_string(),
            "cuTile cannot lower `dot`: unsupported precision",
        );
        assert_eq!(
            Error::Tool { reason: "timed out".into(), stdout: "out".into(), stderr: "err".into() }.to_string(),
            indoc! {"
                cuTile compiler timed out
                stdout:
                out
                stderr:
                err"},
        );
        assert_eq!(
            Error::Unavailable {
                path: PathBuf::from("/missing/tileiras"),
                source: std::io::Error::new(std::io::ErrorKind::NotFound, "missing"),
            }
            .to_string(),
            "cuTile tool `/missing/tileiras` is unavailable: missing",
        );
        assert_eq!(
            Error::MissingDependency { message: "missing `libnvvm`".into() }.to_string(),
            "cuTile compiler dependency is unavailable: missing `libnvvm`",
        );
        assert_eq!(
            Error::Incompatible { message: "too old".into() }.to_string(),
            "incompatible cuTile compiler: too old",
        );
        assert_eq!(
            Error::Artifact { message: "corrupt cubin".into() }.to_string(),
            "invalid cuTile artifact: corrupt cubin",
        );

        let io_error = Error::from(std::io::Error::other("disk failure"));
        assert!(matches!(io_error, Error::Io(_)));
        assert_eq!(io_error.to_string(), "disk failure");

        let raw_json_error = serde_json::from_slice::<Manifest>(b"{").unwrap_err();
        let expected_json = raw_json_error.to_string();
        let json_error = Error::from(raw_json_error);
        assert!(matches!(json_error, Error::Json(_)));
        assert_eq!(json_error.to_string(), expected_json);

        let program_error = Error::from(ProgramError::InvalidArgument { message: "bad program".into() });
        assert!(matches!(program_error, Error::Program(_)));
        assert_eq!(program_error.to_string(), "bad program");

        let type_error = Error::from(TypeError::invalid("bad type"));
        assert!(matches!(type_error, Error::Type(_)));
        assert_eq!(type_error.to_string(), "bad type");

        let cuda_error = Error::from(CudaError::invalid_argument("bad launch"));
        assert!(matches!(cuda_error, Error::Cuda(_)));
        assert_eq!(cuda_error.to_string(), "bad launch");
    }

    #[test]
    fn test_lowering_sha256() {
        let local = sources_sha256!(
            rust,
            include_str!("mod.rs"),
            include_str!("lowering/mod.rs"),
            include_str!("lowering/memory.rs"),
            include_str!("lowering/reductions.rs"),
            include_str!("lowering/staging.rs"),
            include_str!("intrinsics.rs"),
            include_str!("ptx.rs"),
            include_str!("blackwell.rs"),
            include_str!("tiles.rs"),
            include_str!("compiler.rs"),
        );
        let mut combined = local.as_bytes().to_vec();
        combined.extend(b"cutile-ir=0.5.1");
        combined.extend(COMPILER_SCHEMA_VERSION.to_le_bytes());
        combined.extend(KERNEL_ANALYSIS_SHA256.as_bytes());
        combined.extend(1024u64.to_le_bytes());
        assert_eq!(lowering_sha256(), hex::encode(Sha256::digest(combined)));
    }

    #[test]
    fn test_target_new() {
        for (major, minor) in
            [(8, 0), (8, 6), (8, 7), (8, 8), (8, 9), (9, 0), (10, 0), (10, 3), (11, 0), (12, 0), (12, 1)]
        {
            let compute_capability = CudaComputeCapability::new(major, minor).unwrap();
            assert_eq!(Target::new(major, minor).unwrap(), Target { compute_capability });
        }

        for (major, minor) in [(7, 5), (8, 5), (9, 9), (12, 2)] {
            assert!(matches!(
                Target::new(major, minor),
                Err(Error::Invalid { message })
                    if message == format!("unsupported compute capability `{major}.{minor}`"),
            ));
        }
    }

    #[test]
    fn test_target_compute_capability() {
        let target = Target::new(10, 0).unwrap();
        assert_eq!(target.compute_capability(), (10, 0));
    }

    #[test]
    fn test_target_architecture() {
        for (major, minor, architecture) in [
            (8, 0, "sm_80"),
            (8, 6, "sm_86"),
            (8, 7, "sm_87"),
            (8, 8, "sm_88"),
            (8, 9, "sm_89"),
            (9, 0, "sm_90"),
            (10, 0, "sm_100"),
            (10, 3, "sm_103"),
            (11, 0, "sm_110"),
            (12, 0, "sm_120"),
            (12, 1, "sm_121"),
        ] {
            assert_eq!(Target::new(major, minor).unwrap().architecture(), architecture);
        }
    }

    #[test]
    fn test_target_serialization_and_identity() {
        let target = Target::new(12, 1).unwrap();
        let copied = target;
        assert_eq!(copied, target);

        let record = r#"{"compute_capability":[12,1]}"#;
        assert_eq!(serde_json::to_string(&target).unwrap(), record);
        let restored: Target = serde_json::from_str(record).unwrap();
        assert_eq!(restored, target);

        let set = HashSet::from([target]);
        assert!(set.contains(&restored));
        assert!(!set.contains(&Target::new(12, 0).unwrap()));
        assert_eq!(
            serde_json::from_str::<Target>(r#"{"compute_capability":[9,9]}"#).unwrap_err().to_string(),
            "invalid cuTile configuration: unsupported compute capability `9.9`",
        );
    }

    #[test]
    fn test_options_new() {
        let options = Options::new();
        assert_eq!(options, Options::default());
        let set = HashSet::from([options]);
        assert!(set.contains(&Options::default()));
        assert!(!set.contains(&Options::default().with_line_info(true)));
    }

    #[test]
    fn test_options_with_optimization_level() {
        for level in 0..=3 {
            assert_eq!(Options::default().with_optimization_level(level).unwrap().optimization_level(), level);
        }
        assert!(matches!(
            Options::default().with_optimization_level(4),
            Err(Error::Invalid { message }) if message == "optimization level must be between 0 and 3",
        ));
    }

    #[test]
    fn test_options_with_line_info() {
        assert!(Options::default().with_line_info(true).line_info());
        assert!(!Options::default().with_line_info(true).with_line_info(false).line_info());
    }

    #[test]
    fn test_options_with_worker_warps() {
        assert_eq!(Options::default().with_worker_warps(None).unwrap().worker_warps(), None);
        for warps in [1, 2, 4, 8, 16, 32] {
            assert_eq!(Options::default().with_worker_warps(Some(warps)).unwrap().worker_warps(), Some(warps));
        }
        for invalid in [0, 3, 6, 64] {
            assert!(matches!(
                Options::default().with_worker_warps(Some(invalid)),
                Err(Error::Invalid { message }) if message == "worker warps must be 1, 2, 4, 8, 16, or 32",
            ));
        }
    }

    #[test]
    fn test_options_with_occupancy() {
        assert_eq!(Options::default().with_occupancy(None).unwrap().occupancy(), None);
        for occupancy in [1, 2, 16, 32] {
            assert_eq!(Options::default().with_occupancy(Some(occupancy)).unwrap().occupancy(), Some(occupancy));
        }
        for invalid in [0, 33] {
            assert!(matches!(
                Options::default().with_occupancy(Some(invalid)),
                Err(Error::Invalid { message }) if message == "occupancy must be between 1 and 32",
            ));
        }
    }

    #[test]
    fn test_options_with_pointer_loads() {
        let options = Options::default().with_pointer_loads([2, 1, 2]);
        assert_eq!(options.pointer_loads(), &[1, 2]);
        assert_eq!(options, Options::default().with_pointer_loads([1, 2]));
        assert_eq!(options.with_pointer_loads([]), Options::default());
    }

    #[test]
    fn test_options_with_tma_stores() {
        assert!(Options::default().tma_stores());
        let options = Options::default().with_tma_stores(false);
        assert!(!options.tma_stores());
        assert_eq!(options.with_tma_stores(true), Options::default());
    }

    #[test]
    fn test_options_with_clamped_indices() {
        assert!(!Options::default().clamped_indices());
        let options = Options::default().with_clamped_indices(true);
        assert!(options.clamped_indices());
        assert_eq!(options.with_clamped_indices(false), Options::default());
    }

    #[test]
    fn test_options_with_per_shard_launches() {
        let options = Options::default().with_per_shard_launches(true);
        assert!(options.per_shard);
        assert_eq!(options.with_per_shard_launches(false), Options::default());
    }

    #[test]
    fn test_options_with_static_shapes() {
        let options = Options::default().with_static_shapes(true);
        assert!(options.static_shapes);
        assert_eq!(options.with_static_shapes(false), Options::default());
    }

    #[test]
    fn test_options_with_cluster_size() {
        for size in [1, 2, 4, 8, 16] {
            let options = Options::new().with_cluster_size(Some(size)).unwrap();
            assert_eq!(options.cluster_size, Some(size));
            assert_eq!(options.with_cluster_size(None).unwrap(), Options::default());
        }
        for invalid in [0, 3, 32] {
            assert!(matches!(
                Options::new().with_cluster_size(Some(invalid)),
                Err(Error::Invalid { message }) if message == "cluster size must be a power of two from 1 to 16",
            ));
        }
    }

    #[test]
    fn test_options_with_ptx() {
        let peer = ptx_product();
        let kernel = peer.definition().verify().unwrap();
        let mut options = Options::new();
        for (per_shard, blocks) in [(true, 4), (false, 8)] {
            let artifact = ptx_artifact(PtxKernel::abi(&kernel, per_shard, 0).unwrap(), blocks);
            // SAFETY: The binding is only stored in compiler options. The entry is never executed.
            let binding = unsafe { PtxKernel::bind_peer(&peer, artifact, per_shard, vec![]) }.unwrap();
            options = options.with_ptx(binding.clone());
            assert_eq!(options.per_shard, per_shard);
            assert_eq!(options.ptx.as_ref(), Some(&binding));
        }
    }

    #[test]
    fn test_options_with_maximum_instructions() {
        assert_eq!(Options::default().with_maximum_instructions(1).unwrap().maximum_instructions(), 1);
        assert_eq!(
            Options::default().with_maximum_instructions(MAXIMUM_INSTRUCTIONS).unwrap().maximum_instructions(),
            MAXIMUM_INSTRUCTIONS,
        );

        for invalid in [0, MAXIMUM_INSTRUCTIONS + 1] {
            assert!(matches!(
                Options::default().with_maximum_instructions(invalid),
                Err(Error::Invalid { message }) if message == "instruction budget must be between 1 and 1000000",
            ));
        }
    }

    #[test]
    fn test_options_with_timeouts() {
        let options = Options::default().with_timeouts(Duration::from_millis(1), Duration::from_millis(2)).unwrap();
        assert_eq!(options.compiler_timeout(), Duration::from_millis(1));
        assert_eq!(options.process_timeout(), Duration::from_millis(2));
        let maximum = Options::default().with_timeouts(Duration::from_secs(1), MAXIMUM_PROCESS_TIMEOUT).unwrap();
        assert_eq!(maximum.process_timeout(), MAXIMUM_PROCESS_TIMEOUT);

        for (inner, outer) in [(0, 1), (1, 1), (2, 1), (1, 86_401)] {
            assert!(matches!(
                Options::default().with_timeouts(Duration::from_secs(inner), Duration::from_secs(outer)),
                Err(Error::Invalid { message })
                    if message
                        == "process timeout must exceed the positive compiler timeout and be at most 86400 seconds",
            ));
        }
    }

    #[test]
    fn test_options_with_remarks() {
        assert!(!Options::default().remarks());
        assert!(Options::default().with_remarks(true).remarks());
        assert_eq!(Options::default().with_remarks(true).with_remarks(false), Options::default());
    }

    #[test]
    fn test_options_with_maximum_diagnostic_bytes() {
        assert_eq!(Options::default().with_maximum_diagnostic_bytes(32).unwrap().maximum_diagnostic_bytes(), 32);
        let maximum = Options::default().with_maximum_diagnostic_bytes(MAXIMUM_DIAGNOSTIC_BYTES).unwrap();
        assert_eq!(maximum.maximum_diagnostic_bytes(), MAXIMUM_DIAGNOSTIC_BYTES);
        for invalid in [0, MAXIMUM_DIAGNOSTIC_BYTES + 1] {
            assert!(matches!(
                Options::default().with_maximum_diagnostic_bytes(invalid),
                Err(Error::Invalid { message }) if message == "diagnostic limit must be between 1 byte and 1 MiB",
            ));
        }
    }

    #[test]
    fn test_options_with_maximum_artifact_bytes() {
        assert_eq!(Options::default().with_maximum_artifact_bytes(32).unwrap().maximum_artifact_bytes(), 32);
        let maximum = Options::default().with_maximum_artifact_bytes(MAXIMUM_ARTIFACT_BYTES).unwrap();
        assert_eq!(maximum.maximum_artifact_bytes(), MAXIMUM_ARTIFACT_BYTES);
        for invalid in [0, MAXIMUM_ARTIFACT_BYTES + 1] {
            assert!(matches!(
                Options::default().with_maximum_artifact_bytes(invalid),
                Err(Error::Invalid { message }) if message == "artifact limit must be between 1 byte and 64 MiB",
            ));
        }
    }

    #[test]
    fn test_options_optimization_level() {
        assert_eq!(Options::default().optimization_level(), 3);
    }

    #[test]
    fn test_options_line_info() {
        assert!(!Options::default().line_info());
    }

    #[test]
    fn test_options_worker_warps() {
        assert_eq!(Options::default().worker_warps(), None);
    }

    #[test]
    fn test_options_occupancy() {
        assert_eq!(Options::default().occupancy(), None);
    }

    #[test]
    fn test_options_maximum_instructions() {
        assert_eq!(Options::default().maximum_instructions(), 16_384);
    }

    #[test]
    fn test_options_compiler_timeout() {
        assert_eq!(Options::default().compiler_timeout(), Duration::from_secs(120));
    }

    #[test]
    fn test_options_process_timeout() {
        assert_eq!(Options::default().process_timeout(), Duration::from_secs(150));
    }

    #[test]
    fn test_options_maximum_diagnostic_bytes() {
        assert_eq!(Options::default().maximum_diagnostic_bytes(), MAXIMUM_DIAGNOSTIC_BYTES);
    }

    #[test]
    fn test_options_maximum_artifact_bytes() {
        assert_eq!(Options::default().maximum_artifact_bytes(), MAXIMUM_ARTIFACT_BYTES);
    }

    #[test]
    fn test_compiled_kernel_from_manifest() {
        let definition = definition(false);
        let kernel = definition.verify().unwrap();
        let bytes = cubin();
        let encoded = serde_json::to_vec(&manifest(&kernel, &bytes)).unwrap();
        let output = CompiledKernel::from_manifest(&kernel, &encoded, bytes.clone()).unwrap();
        let reloaded =
            CompiledKernel::from_manifest(&kernel, output.manifest(), output.artifact().bytes().to_vec()).unwrap();
        assert_eq!(reloaded, output);
        assert_eq!(reloaded.manifest(), encoded);
        assert_eq!(reloaded.artifact().bytes(), bytes);
        assert_eq!(reloaded.configuration_key(), output.configuration_key());

        // Code generation hints recorded in the configuration are replayed during manifest restoration.
        let hinted = Options::default()
            .with_optimization_level(2)
            .unwrap()
            .with_line_info(true)
            .with_worker_warps(Some(8))
            .unwrap()
            .with_occupancy(Some(2))
            .unwrap();
        let hinted_manifest = serde_json::to_vec(&manifest_with_options(&kernel, &bytes, &hinted)).unwrap();
        let hinted_output = CompiledKernel::from_manifest(&kernel, &hinted_manifest, bytes).unwrap();
        assert_ne!(hinted_output, output);
    }

    #[test]
    fn test_compiled_kernel_from_manifest_scalar_abi() {
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
            references[0].write(&references[0].read()?)?;
            Ok(())
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let bytes = cubin();
        let mut metadata = manifest(&kernel, &bytes);
        metadata.parameters = vec![Parameter { data_type: "int32".into(), shape: vec![1], strides: vec![1] }];
        let output = CompiledKernel::from_manifest(&kernel, &serde_json::to_vec(&metadata).unwrap(), bytes).unwrap();

        assert_eq!(output.parameter_types(), &[ArrayType::scalar(DataType::I32)]);
        assert_eq!(
            output.arguments(),
            &[
                CudaKernelParameterBinding::Array(0),
                CudaKernelParameterBinding::from(1i32),
                CudaKernelParameterBinding::from(1i32),
            ],
        );

        assert_eq!(
            output.artifact().abi().parameters(),
            &[
                CudaKernelParameterType::DevicePointer,
                CudaKernelParameterType::Scalar(CudaScalarType::I32),
                CudaKernelParameterType::Scalar(CudaScalarType::I32),
            ],
        );
    }

    #[test]
    fn test_compiled_kernel_from_manifest_rejects_mismatch() {
        let base = definition(false);
        let kernel = base.verify().unwrap();
        let bytes = cubin();
        let original = manifest(&kernel, &bytes);
        let valid_manifest = serde_json::to_vec(&original).unwrap();
        let fields = serde_json::to_value(&original).unwrap();

        for (field, replacement, expected) in [
            (
                "schema",
                serde_json::json!(COMPILER_SCHEMA_VERSION + 1),
                "manifest does not match the kernel, ABI, toolchain, or bytes",
            ),
            (
                "versions",
                serde_json::json!({
                    "tileiras": "13.2.99",
                    "ptxas": "13.3.73",
                    "nvvm_sha256": hex::encode(Sha256::digest("nvvm")),
                }),
                "manifest does not match the kernel, ABI, toolchain, or bytes",
            ),
            (
                "versions",
                serde_json::json!({
                    "tileiras": "13.4.0",
                    "ptxas": "13.4.0",
                    "nvvm_sha256": hex::encode(Sha256::digest("other-nvvm")),
                }),
                "manifest does not match the kernel, ABI, toolchain, or bytes",
            ),
            ("semantic_digest", serde_json::json!("changed"), "manifest does not match the canonical kernel identity"),
            ("target", serde_json::json!("changed"), "manifest does not match the kernel, ABI, toolchain, or bytes"),
            ("symbol", serde_json::json!("changed"), "manifest does not match the kernel, ABI, toolchain, or bytes"),
            (
                "calling_convention",
                serde_json::json!("changed"),
                "manifest does not match the kernel, ABI, toolchain, or bytes",
            ),
            ("parameters", serde_json::json!([]), "manifest does not match the lowered parameters or grid"),
            ("grid", serde_json::json!([2, 1, 1]), "manifest does not match the lowered parameters or grid"),
            ("block", serde_json::json!([2, 1, 1]), "manifest does not match the kernel, ABI, toolchain, or bytes"),
            (
                "shared_memory_bytes",
                serde_json::json!(4),
                "manifest does not match the kernel, ABI, toolchain, or bytes",
            ),
            (
                "size_bytes",
                serde_json::json!(bytes.len() + 1),
                "manifest does not match the kernel, ABI, toolchain, or bytes",
            ),
            ("sha256", serde_json::json!("changed"), "manifest does not match the kernel, ABI, toolchain, or bytes"),
        ] {
            let mut value = fields.clone();
            value[field] = replacement;
            assert!(
                matches!(
                    CompiledKernel::from_manifest(&kernel, &serde_json::to_vec(&value).unwrap(), bytes.clone()),
                    Err(Error::Artifact { message }) if message == expected,
                ),
                "{field}",
            );
        }

        // Non-canonical `configuration_key` JSON (e.g., with trailing whitespace) deserializes to the same
        // `Configuration` but fails canonical key comparison.
        let mut non_canonical = original;
        non_canonical.configuration_key.push(b' ');
        assert!(matches!(
            CompiledKernel::from_manifest(&kernel, &serde_json::to_vec(&non_canonical).unwrap(), bytes.clone()),
            Err(Error::Artifact { message })
                if message == "manifest does not match the kernel, ABI, toolchain, or bytes",
        ));

        // Corrupt cubin bytes whose size and SHA-256 agree with the manifest still fail artifact validation with
        // `Error::Artifact`.
        let corrupt = b"not a valid CUDA ELF64 cubin".to_vec();
        let corrupt_manifest = serde_json::to_vec(&manifest(&kernel, &corrupt)).unwrap();
        assert!(matches!(
            CompiledKernel::from_manifest(&kernel, &corrupt_manifest, corrupt),
            Err(Error::Artifact { message })
                if message == "CUDA cubin bytes do not start with a little-endian ELF64 header",
        ));

        let different = definition(true);
        let different = different.verify().unwrap();
        assert!(matches!(
            CompiledKernel::from_manifest(&different, &valid_manifest, bytes),
            Err(Error::Artifact { message }) if message == "manifest does not match the canonical kernel identity",
        ));
    }

    #[test]
    fn test_compiled_kernel_from_manifest_size_limit() {
        let definition = definition(false);
        let kernel = definition.verify().unwrap();
        let bytes = cubin();
        let mut encoded = serde_json::to_vec(&manifest(&kernel, &bytes)).unwrap();
        encoded.resize(MAXIMUM_MANIFEST_BYTES, b' ');
        let restored = CompiledKernel::from_manifest(&kernel, &encoded, bytes).unwrap();
        assert_eq!(restored.manifest(), encoded);

        // Reject an oversized manifest even before decoding its invalid JSON.
        encoded.push(b'!');
        assert!(matches!(
            CompiledKernel::from_manifest(&kernel, &encoded, Vec::new()),
            Err(Error::Artifact { message }) if message == "manifest or cubin exceeds the artifact size limit",
        ));
    }

    #[test]
    fn test_compiled_kernel_from_manifest_rejects_inadmissible_kernel() {
        // Multi-pass emulated dot presets are rejected by admission, and restoration must enforce the same check.
        let default = dot_definition(DotOperation::matmul());
        let default = default.verify().unwrap();
        let definition = dot_definition(DotOperation::matmul().with_precision(DotAlgorithmPreset::BF16_BF16_F32_X3));
        let kernel = definition.verify().unwrap();
        let bytes = cubin();
        let mut metadata = manifest(&default, &bytes);
        metadata.semantic_digest = hex::encode(Sha256::digest(definition.semantic_key().unwrap()));
        metadata.parameters =
            vec![Parameter { data_type: "float32".into(), shape: vec![32, 32], strides: vec![32, 1] }; 3];

        let result = CompiledKernel::from_manifest(&kernel, &serde_json::to_vec(&metadata).unwrap(), bytes);
        let Err(Error::Instruction { location, source }) = result else {
            panic!("expected restoration to reject the dot instruction");
        };
        assert_eq!(location.instruction(), InstructionId::new(definition.body().entry_region_ref().id(), 2));
        assert!(matches!(
            *source,
            Error::Unsupported { operation: "dot", reason }
                if reason == "precision `bf16_bf16_f32_x3` has no qualified cuTile MMA conversion",
        ));
    }

    #[test]
    fn test_compiled_kernel_from_manifest_rejects_source_mismatch() {
        // The current lowering admits this kernel, but the manifest records bytecode that it does not emit (e.g., the
        // bytecode of an earlier lowering).
        let definition = definition(false);
        let kernel = definition.verify().unwrap();
        let bytes = cubin();
        let mut metadata = manifest(&kernel, &bytes);
        metadata.source_sha256 = hex::encode(Sha256::digest("TileIR"));
        assert!(matches!(
            CompiledKernel::from_manifest(&kernel, &serde_json::to_vec(&metadata).unwrap(), bytes.clone()),
            Err(Error::Artifact { message })
                if message == "manifest source digest does not match the current cuTile lowering",
        ));

        // A manifest without a source digest is malformed.
        let mut value = serde_json::to_value(manifest(&kernel, &bytes)).unwrap();
        value.as_object_mut().unwrap().remove("source_sha256");
        let value = serde_json::to_vec(&value).unwrap();
        assert!(matches!(
            CompiledKernel::from_manifest(&kernel, &value, bytes),
            Err(Error::Json(error))
                if error.to_string() == format!("missing field `source_sha256` at line 1 column {}", value.len()),
        ));
    }

    #[test]
    fn test_compiled_kernel_from_manifest_rejects_missing_or_incompatible_lowering_digest() {
        let definition = definition(false);
        let kernel = definition.verify().unwrap();
        let bytes = cubin();
        let mut metadata = manifest(&kernel, &bytes);

        let mut configuration = serde_json::from_slice::<serde_json::Value>(&metadata.configuration_key).unwrap();
        configuration.as_object_mut().unwrap().remove("lowering_sha256");
        metadata.configuration_key = serde_json::to_vec(&configuration).unwrap();
        let column = metadata.configuration_key.len();

        assert!(matches!(
            CompiledKernel::from_manifest(&kernel, &serde_json::to_vec(&metadata).unwrap(), bytes.clone()),
            Err(Error::Json(error))
                if error.to_string() == format!("missing field `lowering_sha256` at line 1 column {column}"),
        ));

        let mut stale = manifest(&kernel, &bytes);
        let mut stale_configuration = serde_json::from_slice::<Configuration>(&stale.configuration_key).unwrap();
        stale_configuration.lowering_sha256 = "0".repeat(64);
        stale.configuration_key = serde_json::to_vec(&stale_configuration).unwrap();
        assert!(matches!(
            CompiledKernel::from_manifest(&kernel, &serde_json::to_vec(&stale).unwrap(), bytes),
            Err(Error::Artifact { message })
                if message == "manifest does not match the kernel, ABI, toolchain, or bytes",
        ));
    }

    #[test]
    fn test_compiled_kernel_artifact() {
        let (_, output) = fixture_output();
        assert_eq!(output.artifact().bytes(), cubin());
        assert_eq!(output.artifact().pointer_alignment(), 16);
        assert_eq!(
            output.artifact().abi().parameters(),
            &[
                CudaKernelParameterType::DevicePointer,
                CudaKernelParameterType::Scalar(CudaScalarType::I32),
                CudaKernelParameterType::Scalar(CudaScalarType::I32),
                CudaKernelParameterType::Scalar(CudaScalarType::I32),
                CudaKernelParameterType::Scalar(CudaScalarType::I32),
            ],
        );
    }

    #[test]
    fn test_compiled_kernel_arguments() {
        let (_, output) = fixture_output();
        assert_eq!(
            output.arguments(),
            &[
                CudaKernelParameterBinding::Array(0),
                CudaKernelParameterBinding::from(2i32),
                CudaKernelParameterBinding::from(3i32),
                CudaKernelParameterBinding::from(3i32),
                CudaKernelParameterBinding::from(1i32),
            ],
        );
    }

    #[test]
    fn test_compiled_kernel_parameter_types() {
        let (_, output) = fixture_output();
        assert_eq!(output.parameter_types(), &[ArrayType::new_static(DataType::I32, [2, 3])]);
    }

    #[test]
    fn test_compiled_kernel_configuration_key() {
        let (_, output) = fixture_output();
        let target = Target::new(12, 1).unwrap();
        let expected = Configuration::new(test_toolchain(), target, &Options::default(), &KernelSchedule::default());
        assert_eq!(output.configuration_key(), serde_json::to_vec(&expected).unwrap());
    }

    #[test]
    fn test_compiled_kernel_semantic_key() {
        let (definition, output) = fixture_output();
        assert_eq!(output.semantic_key(), definition.semantic_key().unwrap());
    }

    #[test]
    fn test_compiled_kernel_manifest() {
        let (definition, output) = fixture_output();
        let kernel = definition.verify().unwrap();
        let expected = serde_json::to_vec(&manifest(&kernel, &cubin())).unwrap();
        assert_eq!(output.manifest(), expected);
    }

    #[test]
    fn test_compiled_kernel_validate_size() {
        // Exercise the shared publication and restoration check without allocating a 64 MiB cubin.
        CompiledKernel::validate_size(MAXIMUM_MANIFEST_BYTES, MAXIMUM_ARTIFACT_BYTES).unwrap();
        assert!(matches!(
            CompiledKernel::validate_size(MAXIMUM_MANIFEST_BYTES, MAXIMUM_ARTIFACT_BYTES + 1),
            Err(Error::Artifact { message }) if message == "manifest or cubin exceeds the artifact size limit",
        ));
    }

    /// Matches the peer compiler's metadata without requiring a native toolchain.
    fn peer_manifest(peer: &PeerKernel, cubin: &[u8]) -> Manifest {
        let kernel = peer.definition().verify().unwrap();
        let mut metadata = manifest(&kernel, cubin);
        let target = Target::new(10, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new();
        let configuration = Configuration::new(test_toolchain(), target, &options, &schedule);
        let source = lowering::lower_with_peers(&kernel, Some(peer), target, &options, &schedule).unwrap();
        metadata.staging_bytes = staging_bytes(Some(peer));
        metadata.grid = source.grid();
        metadata.versions.tileiras = "13.5.0".into();
        metadata.versions.ptxas = "13.5.1".into();
        metadata.target = target.architecture();
        metadata.configuration_key = serde_json::to_vec(&configuration).unwrap();
        metadata.source_sha256 = hex::encode(Sha256::digest(source.bytecode()));
        metadata.semantic_digest = hex::encode(Sha256::digest(semantic_key(&kernel, Some(peer)).unwrap()));
        metadata
    }

    #[test]
    fn test_compiled_peer_kernel_from_manifest() {
        let peer = peer_copy(0);
        let kernel = peer.definition().verify().unwrap();
        let cubin = test_cubin(100, &[]);
        let mut metadata = peer_manifest(&peer, &cubin);
        let manifest = serde_json::to_vec(&metadata).unwrap();
        let restored = CompiledPeerKernel::from_manifest(&peer, &manifest, cubin.clone()).unwrap();
        assert_eq!(restored.manifest(), manifest);
        assert_eq!(restored.definition().peers(), &[PeerBinding::Input { parameter: 3, source: 0 }]);

        // Rebinding to another input of the same type preserves the bytecode. Moving the output to the other rank
        // preserves the ABI. Both changes invalidate the manifest.
        let remote = PeerKernel::new(
            peer.definition().clone(),
            vec![PeerBinding::Input { parameter: 3, source: 0 }, PeerBinding::Output { parameter: 1 }],
        )
        .unwrap();
        for error in [
            CompiledPeerKernel::from_manifest(&peer_copy(2), &manifest, cubin.clone()).unwrap_err(),
            CompiledPeerKernel::from_manifest(&remote, &manifest, cubin.clone()).unwrap_err(),
            CompiledKernel::from_manifest(&kernel, &manifest, cubin.clone()).unwrap_err(),
        ] {
            assert!(matches!(error, Error::Artifact { message }
                if message == "manifest does not match the canonical kernel identity"));
        }
        metadata.versions.tileiras = "13.4.0".into();
        assert!(matches!(
            CompiledPeerKernel::from_manifest(&peer, &serde_json::to_vec(&metadata).unwrap(), cubin),
            Err(Error::Artifact { message })
                if message == "manifest does not match the kernel, ABI, toolchain, or bytes",
        ));
    }

    #[test]
    fn test_compiled_peer_kernel_from_manifest_gathered_input() {
        #[kernel(crate = "ryft_kernels", grid(row = 6))]
        fn copy(
            #[input(data_type = F32, rank = 2)] local: &Array,
            #[input(gather = local, chunk_elements = 4, block = [1, 8], index = [row, 0])] rows: &Array,
            #[output(data_type = F32, shape = [6, 8], block = [1, 8], index = [row, 0])] out: &mut Array,
        ) {
            out.store(rows.load());
        }

        let peer = copy::definition(&ArrayType::new_static(DataType::F32, [3, 8])).unwrap();
        let cubin = test_cubin(100, &[]);
        let mut metadata = peer_manifest(&peer, &cubin);

        // Six consumers and six producers. Only the incoming half of each array is published during the launch.
        assert_eq!(metadata.grid, [12, 1, 1]);
        assert_eq!(metadata.staging_bytes, Some([192, 48]));
        let encoded = serde_json::to_vec(&metadata).unwrap();
        let restored = CompiledPeerKernel::from_manifest(&peer, &encoded, cubin.clone()).unwrap();
        assert_eq!(restored.definition().staging(), peer.staging());

        let binding = PeerBinding::GatheredInput { parameter: 1, source: 0, chunk_elements: None };
        let streamed = PeerKernel::new(peer.definition().clone(), vec![binding]).unwrap();
        assert!(matches!(
            CompiledPeerKernel::from_manifest(&streamed, &encoded, cubin.clone()),
            Err(Error::Artifact { message }) if message == "manifest does not match the canonical kernel identity",
        ));
        let stream_metadata = peer_manifest(&streamed, &cubin);
        assert_eq!(stream_metadata.grid, [6, 1, 1]);
        assert_eq!(stream_metadata.staging_bytes, None);
        let stream_manifest = serde_json::to_vec(&stream_metadata).unwrap();
        let restored = CompiledPeerKernel::from_manifest(&streamed, &stream_manifest, cubin.clone()).unwrap();
        assert_eq!(restored.compiled().arguments().len(), 15);

        metadata.staging_bytes = Some([96, 24]);
        let encoded = serde_json::to_vec(&metadata).unwrap();
        assert!(matches!(
            CompiledPeerKernel::from_manifest(&peer, &encoded, cubin),
            Err(Error::Artifact { message }) if message == "manifest does not match the peer staging storage",
        ));
    }

    #[test]
    fn test_compiled_peer_kernel_uses_per_shard_launches() {
        let left = ArrayType::new_static(DataType::BF16, [256, 512]);
        let right = ArrayType::new_static(DataType::BF16, [512, 384]);
        let peer = gathered_product::definition(&left, &right).unwrap();
        let kernel = peer.definition().verify().unwrap();
        let cubin = test_cubin(100, &[]);
        let mut metadata = peer_manifest(&peer, &cubin);
        let ordinary = serde_json::to_vec(&metadata).unwrap();
        let restored = CompiledPeerKernel::from_manifest(&peer, &ordinary, cubin.clone()).unwrap();
        assert!(!restored.uses_per_shard_launches());
        assert_eq!(restored.artifact().launch_dimensions().grid(), [12, 1, 1]);
        assert_eq!(restored.compiled().arguments().len(), 20);

        let target = Target::new(10, 0).unwrap();
        let options = Options::new().with_per_shard_launches(true);
        let schedule = KernelSchedule::new();
        let configuration = Configuration::new(test_toolchain(), target, &options, &schedule);
        let assembly = Assembly::new(&kernel, Some(&peer), target, &options, &schedule).unwrap();
        metadata.configuration_key = serde_json::to_vec(&configuration).unwrap();
        metadata.source_sha256 = hex::encode(Sha256::digest(assembly.source()));
        metadata.target = assembly.target;
        metadata.block = assembly.block;
        metadata.shared_memory_bytes = assembly.shared_memory_bytes;
        // Using the full grid with a shard offset would repeat work and overrun the last range.
        let oversized = serde_json::to_vec(&metadata).unwrap();
        assert!(matches!(
            CompiledPeerKernel::from_manifest(&peer, &oversized, cubin.clone()),
            Err(Error::Artifact { message }) if message == "manifest does not match the lowered parameters or grid",
        ));

        metadata.grid = assembly.grid;
        let encoded = serde_json::to_vec(&metadata).unwrap();
        let restored = CompiledPeerKernel::from_manifest(&peer, &encoded, cubin).unwrap();
        assert!(restored.uses_per_shard_launches());
        assert_eq!(restored.artifact().launch_dimensions().grid(), [6, 1, 1]);
        assert_eq!(restored.compiled().arguments().len(), 20);
        assert_eq!(restored.artifact().abi().parameters().len(), 21);
        assert_eq!(restored.programs_per_shard(), Some(6));

        let binding = PeerBinding::GatheredInput { parameter: 2, source: 0, chunk_elements: Some(128) };
        let staged = PeerKernel::new(peer.definition().clone(), vec![binding]).unwrap();
        let schedule = schedule.with_persistent_workers(NonZeroUsize::MIN);
        assert!(Assembly::new(&kernel, Some(&staged), target, &options, &schedule).is_err());
        let ordinary = Assembly::new(&kernel, Some(&staged), target, &Options::new(), &KernelSchedule::new()).unwrap();
        assert_eq!(ordinary.grid, [12 + 256 * 512 / 128, 1, 1]);
        assert_eq!(ordinary.programs_per_shard, None);
    }

    #[test]
    fn test_compiled_peer_kernel_from_manifest_with_ptx() {
        let peer = ptx_product();
        let kernel = peer.definition().verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new();
        let maps = [PtxTensorMap::new(2, [128, 64]), PtxTensorMap::new(1, [128, 64])];
        let artifact = ptx_artifact(PtxKernel::abi(&kernel, true, maps.len()).unwrap(), 4);
        let artifact = artifact.with_pointer_alignment(64).unwrap().with_cluster([2, 1, 1]).unwrap();
        // SAFETY: The fixture exercises manifest restoration without assembling or executing the entry.
        let binding = unsafe { PtxKernel::bind_peer(&peer, artifact.clone(), true, maps.to_vec()) }.unwrap();
        let options = Options::new().with_ptx(binding.clone());
        let configuration = Configuration::new(test_toolchain(), target, &options, &schedule);
        let assembly = Assembly::new(&kernel, Some(&peer), target, &options, &schedule).unwrap();
        let cubin = test_cubin(100, &[]);
        let mut metadata = peer_manifest(&peer, &cubin);
        metadata.configuration_key = serde_json::to_vec(&configuration).unwrap();
        metadata.source_sha256 = hex::encode(Sha256::digest(assembly.source()));
        metadata.target = assembly.target;
        metadata.block = assembly.block;
        metadata.grid = assembly.grid;
        let encoded = serde_json::to_vec(&metadata).unwrap();

        let compiled = CompiledPeerKernel::from_manifest_with_ptx(&peer, &encoded, cubin.clone(), &binding).unwrap();
        assert_eq!(compiled.tensor_maps(), &maps);
        assert_eq!(compiled.programs_per_shard(), Some(4));
        assert_eq!(compiled.artifact().abi().parameters().len(), 23);
        assert_eq!(compiled.artifact().pointer_alignment(), 64);
        assert_eq!(compiled.artifact().cluster(), Some([2, 1, 1]));

        // The ABI and the PTX bytes alone cannot identify the order or transfer shape of the maps.
        let smaller = PtxTensorMap::new(2, [32, 64]);
        for changed in [[maps[1], maps[0]], [smaller, maps[1]]] {
            // SAFETY: Only the metadata is compared. Neither binding can reach a device.
            let other = unsafe { PtxKernel::bind_peer(&peer, artifact.clone(), true, changed.to_vec()) }.unwrap();
            assert!(matches!(
                CompiledPeerKernel::from_manifest_with_ptx(&peer, &encoded, cubin.clone(), &other),
                Err(Error::Artifact { message })
                    if message == "manifest does not match the kernel, ABI, toolchain, or bytes",
            ));
        }
        assert!(matches!(
            CompiledPeerKernel::from_manifest(&peer, &encoded, cubin),
            Err(Error::Artifact { message })
                if message == "manifest does not match the kernel, ABI, toolchain, or bytes",
        ));
    }

    #[test]
    fn test_compiled_peer_kernel_from_manifest_persistent_workers() {
        let left = ArrayType::new_static(DataType::BF16, [256, 640]);
        let right = ArrayType::new_static(DataType::BF16, [640, 384]);
        let peer = gathered_product::definition(&left, &right).unwrap();
        let kernel = peer.definition().verify().unwrap();
        let cubin = test_cubin(100, &[]);
        let mut metadata = peer_manifest(&peer, &cubin);
        let target = Target::new(10, 0).unwrap();
        let options = Options::new().with_per_shard_launches(true);
        let pipeline = KernelSchedule::new();

        // The logical grid has twelve tiles. Each launch covers six of them and has its own cyclic traversal.
        for (workers, blocks) in [(1, 1), (4, 4), (6, 6), (usize::MAX, 6)] {
            let schedule = pipeline.with_persistent_workers(NonZeroUsize::new(workers).unwrap());
            let configuration = Configuration::new(test_toolchain(), target, &options, &schedule);
            let assembly = Assembly::new(&kernel, Some(&peer), target, &options, &schedule).unwrap();
            assert_eq!(assembly.grid, [blocks, 1, 1]);
            metadata.configuration_key = serde_json::to_vec(&configuration).unwrap();
            metadata.source_sha256 = hex::encode(Sha256::digest(assembly.source()));
            metadata.target = assembly.target;
            metadata.block = assembly.block;
            metadata.shared_memory_bytes = assembly.shared_memory_bytes;
            metadata.grid = assembly.grid;

            let encoded = serde_json::to_vec(&metadata).unwrap();
            let restored = CompiledPeerKernel::from_manifest(&peer, &encoded, cubin.clone()).unwrap();
            assert!(restored.uses_per_shard_launches());
            assert_eq!(restored.artifact().launch_dimensions().grid(), [blocks, 1, 1]);
        }

        // Changing the number of workers requires the corresponding loop bounds and physical grid.
        let schedule = pipeline.with_persistent_workers(NonZeroUsize::new(4).unwrap());
        let configuration = Configuration::new(test_toolchain(), target, &options, &schedule);
        metadata.configuration_key = serde_json::to_vec(&configuration).unwrap();
        assert!(matches!(
            CompiledPeerKernel::from_manifest(&peer, &serde_json::to_vec(&metadata).unwrap(), cubin),
            Err(Error::Artifact { message })
                if message == "manifest source digest does not match the current cuTile lowering",
        ));
    }

    #[test]
    fn test_compiled_peer_kernel_from_manifest_summed_input() {
        let peer = summed_input::<4, 8>();
        // The same array shapes and cubin cannot establish how many inputs contribute to the sum.
        let cubin = test_cubin(100, &[]);
        let metadata = peer_manifest(&peer, &cubin);
        let encoded = serde_json::to_vec(&metadata).unwrap();
        let restored = CompiledPeerKernel::from_manifest(&peer, &encoded, cubin.clone()).unwrap();
        assert_eq!(restored.definition().ranks(), 4);
        let pair = summed_input::<2, 8>();
        assert!(matches!(
            CompiledPeerKernel::from_manifest(&pair, &encoded, cubin),
            Err(Error::Artifact { message }) if message == "manifest does not match the canonical kernel identity",
        ));
    }

    #[test]
    fn test_compiled_peer_kernel_from_manifest_multicast_output() {
        let peer = multicast_output::<4, 8>();
        let cubin = test_cubin(100, &[]);
        let metadata = peer_manifest(&peer, &cubin);
        let encoded = serde_json::to_vec(&metadata).unwrap();
        let restored = CompiledPeerKernel::from_manifest(&peer, &encoded, cubin.clone()).unwrap();
        let combined = ArrayType::new_static(DataType::I32, [32]);
        assert_eq!(restored.definition().multicast_output(), Some((0, &combined)));

        // The physical program describes just one shard. Reusing it for a different group would change the result.
        let pair = multicast_output::<2, 8>();
        assert!(matches!(
            CompiledPeerKernel::from_manifest(&pair, &encoded, cubin),
            Err(Error::Artifact { message }) if message == "manifest does not match the canonical kernel identity",
        ));
    }

    #[test]
    fn test_compiled_peer_kernel_from_manifest_staged_inputs() {
        #[kernel(crate = "ryft_kernels", grid(row = 2, column = 2))]
        fn add(
            #[input(data_type = F32, rank = 2)] local: &Array,
            #[input(peer = local, chunk_elements = 2, block = [2, 4], index = [row, column])] left: &Array,
            #[input(peer = local, chunk_elements = 4, block = [2, 4], index = [column, row])] right: &Array,
            #[output(data_type = F32, shape = [4, 8], block = [2, 4], index = [row, column])] result: &mut Array,
        ) {
            result.store(left.load() + right.load());
        }

        let peer = add::definition(&ArrayType::new_static(DataType::F32, [4, 8])).unwrap();
        let cubin = test_cubin(100, &[]);
        let metadata = peer_manifest(&peer, &cubin);
        assert_eq!(metadata.staging_bytes, Some([256, 96]));
        assert_eq!(metadata.grid, [28, 1, 1]);
        let encoded = serde_json::to_vec(&metadata).unwrap();
        let restored = CompiledPeerKernel::from_manifest(&peer, &encoded, cubin).unwrap();
        let scratch = [4, 5, 6, 7, 8, 9, 10, 11].map(CudaKernelParameterBinding::Array);
        assert_eq!(&restored.compiled().arguments()[20..], &scratch);
    }

    #[test]
    fn test_compiled_peer_kernel_from_manifest_staging() {
        let peer = staged_copy();
        let cubin = test_cubin(100, &[]);
        let mut metadata = peer_manifest(&peer, &cubin);
        let encoded = serde_json::to_vec(&metadata).unwrap();
        let restored = CompiledPeerKernel::from_manifest(&peer, &encoded, cubin.clone()).unwrap();
        assert_eq!(metadata.staging_bytes, Some([192, 24]));
        assert_eq!(metadata.grid, [18, 1, 1]);
        let scratch = [3, 4, 5, 6].map(CudaKernelParameterBinding::Array);
        assert_eq!(&restored.compiled().arguments()[15..], &scratch);

        for sizes in [None, Some([192, 20]), Some([128, 24])] {
            metadata.staging_bytes = sizes;
            let encoded = serde_json::to_vec(&metadata).unwrap();
            assert!(matches!(
                CompiledPeerKernel::from_manifest(&peer, &encoded, cubin.clone()),
                Err(Error::Artifact { message }) if message == "manifest does not match the peer staging storage",
            ));
        }

        let changed = PeerKernel::new(
            peer.definition().clone(),
            vec![PeerBinding::StagedInput { parameter: 1, source: 0, chunk_elements: 4 }],
        )
        .unwrap();
        assert!(matches!(
            CompiledPeerKernel::from_manifest(&changed, &encoded, cubin),
            Err(Error::Artifact { message }) if message == "manifest does not match the canonical kernel identity",
        ));
    }

    #[test]
    fn test_configuration_matches() {
        let target = Target::new(12, 1).unwrap();
        let options = Options::default()
            .with_optimization_level(2)
            .unwrap()
            .with_line_info(true)
            .with_worker_warps(Some(8))
            .unwrap()
            .with_occupancy(Some(4))
            .unwrap();
        let schedule = KernelSchedule::default().with_maximum_scratch_bytes(2048);

        let configuration = Configuration::new(test_toolchain(), target, &options, &schedule);
        assert!(configuration.matches(target, &options, &schedule));
        assert!(!configuration.matches(Target::new(10, 0).unwrap(), &options, &schedule));
        assert!(!configuration.matches(target, &Options::default(), &schedule));
        assert!(!configuration.matches(target, &options.clone().with_pointer_loads([1]), &schedule));
        assert!(!configuration.matches(target, &options.clone().with_tma_stores(false), &schedule));
        assert!(!configuration.matches(target, &options, &KernelSchedule::default()));

        // The default leaves no trace in the serialized key, and the manifest restores the enabled option.
        assert!(!serde_json::to_string(&configuration).unwrap().contains("clamped_indices"));
        let options = options.with_clamped_indices(true);
        assert!(!configuration.matches(target, &options, &schedule));
        let configuration = Configuration::new(test_toolchain(), target, &options, &schedule);
        assert!(serde_json::to_string(&configuration).unwrap().contains(r#""clamped_indices":true"#));
        assert!(configuration.lowering_options().clamped_indices());
    }

    #[test]
    fn test_configuration_matches_grid_options() {
        let target = Target::new(10, 0).unwrap();
        let options = Options::new()
            .with_static_shapes(true)
            .with_per_shard_launches(true)
            .with_cluster_size(Some(2))
            .unwrap();
        let schedule = KernelSchedule::new().with_persistent_workers(NonZeroUsize::new(4).unwrap());
        let configuration = Configuration::new(test_toolchain(), target, &options, &schedule);
        configuration.validate().unwrap();
        assert_eq!(configuration.schedule(), schedule);
        assert!(configuration.matches(target, &options, &schedule));
        assert!(!configuration.matches(target, &options, &KernelSchedule::new()));
        assert!(!configuration.matches(target, &options.clone().with_per_shard_launches(false), &schedule));
        assert!(!configuration.matches(target, &options.clone().with_static_shapes(false), &schedule));
        assert!(!configuration.matches(target, &options.clone().with_cluster_size(None).unwrap(), &schedule));
    }

    #[test]
    fn test_configuration_validate() {
        let valid = Configuration::new(
            test_toolchain(),
            Target::new(12, 1).unwrap(),
            &Options::default(),
            &KernelSchedule::default(),
        );
        valid.validate().unwrap();

        let wrong_schema = Configuration { schema: COMPILER_SCHEMA_VERSION + 1, ..valid.clone() };
        assert!(matches!(
            wrong_schema.validate(),
            Err(Error::Invalid { message })
                if message == format!(
                    "unsupported compiler configuration schema `{}` (expected `{COMPILER_SCHEMA_VERSION}`)",
                    wrong_schema.schema,
                ),
        ));

        let wrong_digest = Configuration { lowering_sha256: "0".repeat(64), ..valid.clone() };
        assert!(matches!(
            wrong_digest.validate(),
            Err(Error::Invalid { message })
                if message == "recorded compiler configuration belongs to a different cuTile lowering",
        ));

        let wrong_toolchain = Configuration {
            toolchain: Toolchain { tileiras_sha256: "invalid".into(), ..test_toolchain() },
            ..valid.clone()
        };
        assert!(matches!(
            wrong_toolchain.validate(),
            Err(Error::Invalid { message }) if message == "invalid recorded compiler toolchain",
        ));

        for invalid in [
            Configuration { optimization_level: 4, ..valid.clone() },
            Configuration { worker_warps: Some(3), ..valid.clone() },
            Configuration { occupancy: Some(0), ..valid.clone() },
            Configuration { pointer_loads: vec![1, 0], ..valid.clone() },
            Configuration { pointer_loads: vec![1, 1], ..valid.clone() },
            Configuration { cluster_size: Some(3), ..valid.clone() },
            Configuration { ptx_sha256: Some("short".into()), ..valid.clone() },
            Configuration { occupancy: Some(33), ..valid },
        ] {
            assert!(matches!(
                invalid.validate(),
                Err(Error::Invalid { message }) if message == "invalid recorded compiler options",
            ));
        }
    }

    #[test]
    fn test_configuration_lowering_options() {
        let options = Options::default()
            .with_maximum_instructions(1)
            .unwrap()
            .with_line_info(true)
            .with_pointer_loads([1]);
        let configuration =
            Configuration::new(test_toolchain(), Target::new(12, 1).unwrap(), &options, &KernelSchedule::default());
        assert_eq!(configuration.lowering_options(), options.with_maximum_instructions(MAXIMUM_INSTRUCTIONS).unwrap());
    }

    #[test]
    fn test_assembly_new_rejects_full_grid_for_per_shard_ptx() {
        let peer = ptx_product();
        let kernel = peer.definition().verify().unwrap();
        let artifact = ptx_artifact(PtxKernel::abi(&kernel, true, 0).unwrap(), 8);
        // SAFETY: Assembly checks the grid before any compilation or launch. The fixture is never executed.
        let binding = unsafe { PtxKernel::bind_peer(&peer, artifact, true, vec![]) }.unwrap();
        let options = Options::new().with_ptx(binding);
        assert!(matches!(
            Assembly::new(&kernel, Some(&peer), Target::new(10, 0).unwrap(), &options, &KernelSchedule::new()),
            Err(Error::Invalid { message }) if message == "PTX grid differs from the verified launch grid",
        ));
    }

    #[test]
    fn test_parameter_from_type() {
        assert_eq!(
            Parameter::from_type(&ArrayType::new_static(DataType::F32, [2, 3])).unwrap(),
            Parameter { data_type: "float32".into(), shape: vec![2, 3], strides: vec![3, 1] },
        );
        assert_eq!(
            Parameter::from_type(&ArrayType::scalar(DataType::I64)).unwrap(),
            Parameter { data_type: "int64".into(), shape: vec![1], strides: vec![1] },
        );

        assert!(matches!(
            Parameter::from_type(
                &ArrayType::new_static(DataType::F32, [2, 3]).with_memory(Memory::Host { pinned: false }),
            ),
            Err(Error::Unsupported { operation: "parameter", reason })
                if reason == "requires dense row-major device arrays",
        ));

        let column_major = Layout::Tiled(TiledLayout::new(vec![0, 1], vec![]));
        assert!(matches!(
            Parameter::from_type(&ArrayType::new_static(DataType::F32, [2, 3]).with_layout(column_major)),
            Err(Error::Unsupported { operation: "parameter", reason })
                if reason == "requires dense row-major device arrays",
        ));
        assert!(matches!(
            Parameter::from_type(&ArrayType::new_static(DataType::C64, [2, 3])),
            Err(Error::Unsupported { operation: "parameter", reason }) if reason == "unsupported data type `c64`",
        ));

        let dynamic = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::unbounded()));
        assert!(matches!(
            Parameter::from_type(&ArrayType::new(DataType::F32, Shape::new(vec![dynamic]))),
            Err(Error::Unsupported { operation: "parameter", reason }) if reason == "requires static array shapes",
        ));

        assert!(matches!(
            Parameter::from_type(&ArrayType::new_static(DataType::I32, [i32::MAX as usize + 1])),
            Err(Error::Unsupported { operation: "parameter", reason })
                if reason == "array shape exceeds the signed `i32` ABI",
        ));
        assert!(matches!(
            Parameter::from_type(&ArrayType::new_static(DataType::I32, [i32::MAX as usize, 2])),
            Err(Error::Unsupported { operation: "parameter", reason })
                if reason == "array size exceeds the signed `i32` ABI",
        ));
    }

    #[test]
    fn test_parameter_from_type_empty() {
        assert!(matches!(
            Parameter::from_type(&ArrayType::new_static(DataType::F32, [2, 0])),
            Err(Error::Unsupported { operation: "parameter", reason })
                if reason == "zero-sized external arrays have no admitted CUDA pointer contract",
        ));
    }

    #[test]
    fn test_versions_is_compatible() {
        let nvvm_sha256 = hex::encode(Sha256::digest("nvvm"));
        for (tileiras, ptxas) in
            [("13.3.0", "13.3.0"), ("13.3.36", "13.3.73"), ("13.4.0", "13.4.12"), ("14.0.0", "14.1.0")]
        {
            let versions =
                Versions { tileiras: tileiras.into(), ptxas: ptxas.into(), nvvm_sha256: nvvm_sha256.clone() };
            assert!(versions.is_compatible(BytecodeVersion::V13_3), "{tileiras} / {ptxas}");
        }

        for (tileiras, ptxas, digest) in [
            ("13.2.99", "13.3.73", nvvm_sha256.as_str()),
            ("13.3.36", "12.9.0", nvvm_sha256.as_str()),
            ("+13.3.36", "13.3.73", nvvm_sha256.as_str()),
            ("13.3", "13.3.73", nvvm_sha256.as_str()),
            ("13.3.36.1", "13.3.73", nvvm_sha256.as_str()),
            ("13.3.36", "13.3.73", "short"),
            ("13.3.36", "13.3.73", &"A".repeat(64)),
        ] {
            let versions = Versions { tileiras: tileiras.into(), ptxas: ptxas.into(), nvvm_sha256: digest.into() };
            assert!(!versions.is_compatible(BytecodeVersion::V13_3), "{tileiras} / {ptxas} / {digest}");
        }
    }

    #[test]
    fn test_validate_local_sharding() {
        let base = ArrayType::new_static(DataType::F32, [4]);
        let manual_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let explicit_mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();

        for local_sharding in [
            Sharding::new(manual_mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap(),
            Sharding::replicated(manual_mesh.clone(), 1).with_varying_manual_axes(["x"]).unwrap(),
            Sharding::replicated(manual_mesh.clone(), 1).with_unreduced_axes(["x"]).unwrap(),
            Sharding::replicated(manual_mesh.clone(), 1).with_reduced_axes(["x"]).unwrap(),
        ] {
            validate_local_sharding(&base.clone().with_sharding(local_sharding).unwrap()).unwrap();
        }

        for non_local_sharding in [
            Sharding::new(explicit_mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap(),
            Sharding::new(manual_mesh, vec![ShardingDimension::Unconstrained]).unwrap(),
            Sharding::replicated(explicit_mesh.clone(), 1).with_unreduced_axes(["x"]).unwrap(),
            Sharding::replicated(explicit_mesh, 1).with_reduced_axes(["x"]).unwrap(),
        ] {
            assert!(matches!(
                validate_local_sharding(&base.clone().with_sharding(non_local_sharding).unwrap()),
                Err(Error::Unsupported { operation: "parameter", reason })
                    if reason == "requires local manual-only sharding",
            ));
        }
    }

    #[test]
    fn test_data_type_name() {
        for (data_type, expected) in [
            (DataType::Boolean, Some("bool_")),
            (DataType::I8, Some("int8")),
            (DataType::I16, Some("int16")),
            (DataType::I32, Some("int32")),
            (DataType::I64, Some("int64")),
            (DataType::U8, Some("uint8")),
            (DataType::U16, Some("uint16")),
            (DataType::U32, Some("uint32")),
            (DataType::U64, Some("uint64")),
            (DataType::F8E4M3FN, Some("float8_e4m3fn")),
            (DataType::F8E5M2, Some("float8_e5m2")),
            (DataType::BF16, Some("bfloat16")),
            (DataType::F16, Some("float16")),
            (DataType::F32, Some("float32")),
            (DataType::F64, Some("float64")),
            (DataType::I4, None),
            (DataType::F8E4M3, None),
            (DataType::C64, None),
        ] {
            assert_eq!(data_type_name(data_type), expected, "{data_type}");
        }
    }

    #[test]
    fn test_launch_grid() {
        for zero in [GridAxis::parallel(0usize), GridAxis::sequential(0usize)] {
            let grid = Grid::new(vec![GridAxis::parallel(65_536usize), GridAxis::parallel(65_536usize), zero]).unwrap();
            let operation = KernelCallOperation::new(grid, vec![]).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
            let kernel = definition.verify().unwrap();
            assert_eq!(launch_grid(&kernel).unwrap(), [1, 1, 1]);
        }

        let oversized = Grid::new(vec![GridAxis::parallel(65_536usize), GridAxis::parallel(32_768usize)]).unwrap();
        let operation = KernelCallOperation::new(oversized, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
        let kernel = definition.verify().unwrap();
        assert!(matches!(
            launch_grid(&kernel),
            Err(Error::Unsupported { operation: KERNEL_CALL_OPERATION_NAME, reason })
                if reason == "parallel grid exceeds the signed `i32` launch range",
        ));
    }
}
