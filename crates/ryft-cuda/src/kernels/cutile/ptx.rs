//! Explicit PTX implementations of verified kernels.
//!
//! Use an ordinary kernel definition as the reference and supply the alternative with
//! [`Options::with_ptx`](super::Options::with_ptx). The compiler checks the binding before invoking `ptxas`. Keep
//! the default options as a separate candidate for selection on other targets or when the native candidate loses.
//!
//! For example, a downstream crate can supply `include_bytes!("copy.ptx")` as the image of a one-block implementation.
//!
//! ```no_run
//! use ryft_cuda::{CudaArtifactFormat, CudaKernelArtifact, CudaKernelLaunchDimensions};
//! use ryft_cuda::kernels::cutile::{Options, PtxKernel};
//! use ryft_kernels::VerifiedKernel;
//!
//! # unsafe fn copy(kernel: &VerifiedKernel<'_>, image: &[u8]) -> Result<Options, Box<dyn std::error::Error>> {
//! let artifact = CudaKernelArtifact::new(
//!     CudaArtifactFormat::Ptx,
//!     image,
//!     "copy",
//!     "sm_100",
//!     CudaKernelLaunchDimensions::from_1d(1, 32)?,
//!     PtxKernel::abi(kernel, false, 0)?,
//! )?;
//!
//! // SAFETY: The caller supplies a trusted implementation of this exact copy with the declared ABI and launch.
//! let binding = unsafe { PtxKernel::bind(kernel, artifact)? };
//! let options = Options::new().with_ptx(binding);
//! # Ok(options)
//! # }
//! ```

use sha2::{Digest, Sha256};

use ryft_core::{DataType, Typed};
use ryft_kernels::{KernelExtension, KernelParameterAccess, PeerKernel, VerifiedKernel};

use crate::kernels::cutile::{Error, Options, Parameter, Target, semantic_key};
use crate::{CudaArtifactFormat, CudaKernelAbi, CudaKernelArtifact, CudaKernelParameterType, CudaScalarType};

/// A tiled read of a dense, read-only `F16`, `BF16` or `F32` matrix by a per-shard PTX entry.
///
/// The map covers the entire matrix, with no interleaving, unit element strides, a 128-byte shared-memory
/// swizzle, 256-byte L2 promotion and zero fill outside the array. Both the matrix row stride and the transfer
/// width must be multiples of 16 bytes. The transfer width cannot exceed the swizzle span.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct PtxTensorMap {
    /// Zero-based index of the matrix in the kernel's parameter list.
    pub parameter: usize,

    /// Transfer shape in elements, in row and column order. Each dimension must be between 1 and 256.
    pub tile_shape: [u32; 2],
}

/// A complete PTX entry point bound to one logical definition. Clones share the source image.
///
/// The entry uses the same flattened arguments as Tile IR. Each array contributes a device pointer followed by its
/// signed 32-bit shape and element strides. Scalars have physical shape and stride `[1]`.
/// [Per-shard launches](PeerKernel::programs_per_shard) append the requested
/// tensor map pointers and a signed 32-bit offset into the flattened parallel grid. All array pointers and tensor maps
/// address the full arrays. A persistent block visits programs starting at its block index plus the offset in steps of
/// the launch grid width, within this shard only.
///
/// The compiler compares the declared ABI and launch dimensions. It cannot establish that the machine instructions
/// obey them or compute the declared function. Qualify each implementation against the portable kernel.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PtxKernel {
    /// Declared entry point and resource requirements.
    pub(super) artifact: CudaKernelArtifact,

    /// Exact digest of the definition including peer roles.
    semantic_digest: [u8; 32],

    /// Whether the last physical argument supplies a logical program offset.
    pub(super) per_shard: bool,

    /// Read-only parameters whose tensor maps follow the array arguments, in the declared order.
    pub(super) tensor_maps: Vec<PtxTensorMap>,
}

impl PtxKernel {
    /// Returns the expected argument types of an ordinary or per-shard entry. Each tensor map adds a device pointer.
    ///
    /// # Errors
    ///
    /// Rejects unsupported parameter types, more maps than parameters or maps without per-shard launches.
    pub fn abi<E: KernelExtension>(
        kernel: &VerifiedKernel<'_, E>,
        per_shard: bool,
        tensor_maps: usize,
    ) -> Result<CudaKernelAbi, Error> {
        let parameters = kernel.definition().operation().parameters();
        if tensor_maps > parameters.len() || (!per_shard && tensor_maps != 0) {
            return Err(Error::Invalid { message: "invalid number of per-shard tensor maps".into() });
        }

        let mut types = Vec::new();
        for parameter in parameters {
            types.push(CudaKernelParameterType::DevicePointer);
            types.extend(std::iter::repeat_n(
                CudaKernelParameterType::Scalar(CudaScalarType::I32),
                2 * Parameter::from_type(&parameter.r#type())?.shape.len(),
            ));
        }

        if per_shard {
            types.extend(std::iter::repeat_n(CudaKernelParameterType::DevicePointer, tensor_maps));
            types.push(CudaKernelParameterType::Scalar(CudaScalarType::I32));
        }

        Ok(CudaKernelAbi::new("cutile_python_v2", 2, types)?)
    }

    /// Binds a PTX artifact to a local kernel. Use [`Self::abi`] with `false` and zero tensor maps.
    ///
    /// # Errors
    ///
    /// Rejects a non-PTX artifact, a different parameter ABI or a kernel without a semantic key.
    ///
    /// # Safety
    ///
    /// The trusted entry must implement this exact definition for all admitted arguments, including aliases,
    /// alignment, effects, bounds, synchronization and launch dimensions. Its parameter types must match the ABI.
    /// For an automatically subdivided whole-array map, the entry must support the launcher's
    /// [input snapshots](crate::CudaKernelArtifact) and section launches with adjusted pointers and a smaller grid.
    #[inline]
    pub unsafe fn bind<E: KernelExtension>(
        kernel: &VerifiedKernel<'_, E>,
        artifact: CudaKernelArtifact,
    ) -> Result<Self, Error> {
        Self::new(kernel, None, artifact, false, vec![])
    }

    /// Binds a PTX artifact to an unstaged peer kernel. A per-shard entry may request [tensor maps](PtxTensorMap)
    /// in the same order as the corresponding pointer arguments. Array addresses are 16-byte aligned.
    ///
    /// # Errors
    ///
    /// In addition to [`Self::bind`] errors, rejects staged exchanges, unproved shard ranges and invalid maps.
    ///
    /// # Safety
    ///
    /// The requirements of [`Self::bind`] apply to every participant. Each launch must access only its assigned
    /// programs, including while other shards are being written. Respect all peer ownership and completion rules.
    pub unsafe fn bind_peer(
        peer: &PeerKernel,
        artifact: CudaKernelArtifact,
        per_shard: bool,
        tensor_maps: Vec<PtxTensorMap>,
    ) -> Result<Self, Error> {
        if !peer.staged_inputs().is_empty() || (per_shard && peer.programs_per_shard().is_none()) {
            return Err(Error::Invalid {
                message: "PTX requires an unstaged peer kernel with valid launch ranges".into(),
            });
        }
        let kernel = peer.definition().verify()?;
        Self::new(&kernel, Some(peer), artifact, per_shard, tensor_maps)
    }

    /// Validate the physical signature before recording the trusted implementation.
    fn new<E: KernelExtension>(
        kernel: &VerifiedKernel<'_, E>,
        peer: Option<&PeerKernel>,
        artifact: CudaKernelArtifact,
        per_shard: bool,
        tensor_maps: Vec<PtxTensorMap>,
    ) -> Result<Self, Error> {
        if artifact.format() != CudaArtifactFormat::Ptx
            || artifact.abi() != &Self::abi(kernel, per_shard, tensor_maps.len())?
        {
            return Err(Error::Invalid { message: "expected PTX with the verified kernel ABI".into() });
        }

        let parameters = kernel.definition().operation().parameters();
        for &PtxTensorMap { parameter: index, tile_shape: [height, width] } in &tensor_maps {
            let valid = parameters.get(index).is_some_and(|parameter| {
                let array = parameter.r#type();
                let alignment = match array.data_type() {
                    DataType::BF16 | DataType::F16 => 8,
                    DataType::F32 => 4,
                    _ => return false,
                };
                parameter.access() == KernelParameterAccess::ReadOnly
                    && (1..=256).contains(&height)
                    && (1..=8 * alignment).contains(&width)
                    && width.is_multiple_of(alignment)
                    && array.static_dimensions().is_some_and(
                        |shape| matches!(shape[..], [_, columns] if columns.is_multiple_of(alignment as usize)),
                    )
            });
            if !valid {
                return Err(Error::Invalid { message: format!("invalid tensor map at parameter {index}") });
            }
        }

        let semantic_digest = Sha256::digest(semantic_key(kernel, peer)?).into();

        Ok(Self { artifact, semantic_digest, per_shard, tensor_maps })
    }

    /// Identify all native inputs without copying the PTX into manifests or tuning keys.
    pub(super) fn digest(&self) -> String {
        let launch = self.artifact.launch_dimensions();

        let mut digest = Sha256::new();

        digest.update(self.semantic_digest);
        digest.update(Sha256::digest(self.artifact.image()));
        digest.update(Sha256::digest(self.artifact.symbol()));
        digest.update(Sha256::digest(self.artifact.target_architecture()));

        for dimension in launch.grid().into_iter().chain(launch.block()) {
            digest.update(dimension.to_le_bytes());
        }

        digest.update(launch.dynamic_shared_memory_bytes().to_le_bytes());
        digest.update([u8::from(self.per_shard)]);

        for map in &self.tensor_maps {
            digest.update((map.parameter as u64).to_le_bytes());
            for size in map.tile_shape {
                digest.update(size.to_le_bytes());
            }
        }

        hex::encode(digest.finalize())
    }

    /// Checks the logical selection without emitting Tile IR. Admission separately checks the physical grid,
    /// which may depend on automatic subdivision during lowering.
    pub(super) fn validate(&self, semantic_key: &str, target: Target, options: &Options) -> Result<(), Error> {
        if options.static_shapes
            || options.cluster_size.is_some()
            || options.worker_warps().is_some()
            || options.occupancy().is_some()
            || !options.pointer_loads().is_empty()
            || !options.tma_stores()
        {
            return Err(Error::Invalid { message: "explicit PTX does not accept Tile IR tuning options".into() });
        }

        let architecture = self.artifact.target_architecture();
        if !self.tensor_maps.is_empty() && target.compute_capability().0 < 9 {
            return Err(Error::Invalid { message: "tensor maps require compute capability 9.0 or newer".into() });
        }

        if self.semantic_digest != <[u8; 32]>::from(Sha256::digest(semantic_key))
            || (architecture != target.architecture() && architecture != format!("{}a", target.architecture()))
            || self.per_shard != options.per_shard
        {
            return Err(Error::Invalid {
                message: "PTX binding differs from the kernel, target or shard policy".into(),
            });
        }

        Ok(())
    }
}
