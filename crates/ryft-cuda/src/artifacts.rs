//! Immutable CUDA images, parameter ABIs, and launch resource metadata.
//!
//! A [`CudaKernelArtifact`] shares the producer's bytes, symbol, target and [`CudaKernelAbi`] across variants with
//! different [`CudaKernelLaunchDimensions`]. The launcher caches loaded functions by image, symbol and dynamic shared
//! memory size. It checks the target and argument types separately on each launch.

use std::fmt::{Display, Formatter};
use std::hash::{Hash, Hasher};
use std::str::FromStr;
use std::sync::Arc;

use sha2::{Digest, Sha256};

#[cfg(any(feature = "cutile", feature = "xla"))]
use serde::{Deserialize, Serialize};

#[cfg(any(feature = "cutile", feature = "xla"))]
use ryft_core::{ArrayAddressing, DataType, Typed};
#[cfg(any(feature = "cutile", feature = "xla"))]
use ryft_kernels::{KernelExtension, KernelParameterAccess, VerifiedKernel};

use crate::Error;
use crate::kernels::CUTILE_BLOCK_ELEMENTS;

#[cfg(any(feature = "cutile", feature = "xla"))]
use crate::{CudaScalarValue, CudaTensorMapLayout};

/// Binary representation carried by a [`CudaKernelArtifact`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CudaArtifactFormat {
    /// Device machine code packaged as an ELF64 image.
    Cubin,

    /// Virtual assembly compiled by the CUDA driver when loaded.
    Ptx,

    /// Multi-architecture CUDA binary container packaged with a fatbin header.
    Fatbin,
}

impl Display for CudaArtifactFormat {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Cubin => "cubin",
            Self::Ptx => "ptx",
            Self::Fatbin => "fatbin",
        })
    }
}

/// Compute capability of a CUDA device (e.g., `9.0` for Hopper or `10.0` for Blackwell).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CudaComputeCapability {
    /// Major architecture revision.
    major: u32,

    /// Minor architecture revision.
    minor: u32,
}

impl CudaComputeCapability {
    /// Creates a CUDA compute capability from explicit major and minor architecture revisions.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when `major` is zero or `minor` is `10` or greater.
    pub fn new(major: u32, minor: u32) -> Result<Self, Error> {
        if major == 0 {
            return Err(Error::invalid_argument("CUDA compute capability major revision must be positive"));
        }
        if minor >= 10 {
            return Err(Error::invalid_argument(format!(
                "CUDA compute capability minor revision `{minor}` must be less than 10",
            )));
        }
        Ok(Self { major, minor })
    }

    /// Returns the major architecture revision.
    pub const fn major(self) -> u32 {
        self.major
    }

    /// Returns the minor architecture revision.
    pub const fn minor(self) -> u32 {
        self.minor
    }

    /// Returns the real architecture target spelling used by CUDA compilers (e.g., `sm_90` for `9.0`).
    pub fn architecture(self) -> String {
        format!("sm_{}", self.number())
    }

    /// Returns the SM number that names this capability in `sm_<N>` and `compute_<N>` targets (e.g., `90` for `9.0`).
    fn number(self) -> u64 {
        u64::from(self.major) * 10 + u64::from(self.minor)
    }
}

impl Display for CudaComputeCapability {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}.{}", self.major, self.minor)
    }
}

impl FromStr for CudaComputeCapability {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if let Some((major, minor)) = value.split_once('.')
            && [major, minor].into_iter().all(|part| {
                !part.is_empty()
                    && (part.len() == 1 || !part.starts_with('0'))
                    && part.bytes().all(|byte| byte.is_ascii_digit())
            })
            && let Ok(major) = major.parse()
            && let Ok(minor) = minor.parse()
        {
            return Self::new(major, minor);
        }

        Err(Error::invalid_argument(format!("invalid CUDA compute capability `{value}`; expected `<major>.<minor>`")))
    }
}

/// Scalar types accepted by CUDA kernel launch arguments.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(any(feature = "cutile", feature = "xla"), derive(Serialize, Deserialize))]
pub enum CudaScalarType {
    /// 8-bit boolean value using `0` for `false` and `1` for `true`.
    Bool,

    /// Signed 8-bit integer.
    I8,

    /// Signed 16-bit integer.
    I16,

    /// Signed 32-bit integer.
    I32,

    /// Signed 64-bit integer.
    I64,

    /// Unsigned 8-bit integer.
    U8,

    /// Unsigned 16-bit integer.
    U16,

    /// Unsigned 32-bit integer.
    U32,

    /// Unsigned 64-bit integer.
    U64,

    /// Finite-only 4-bit floating-point value with 2 exponent bits and 1 mantissa bit.
    F4E2M1FN,

    /// Finite-only 6-bit floating-point value with 2 exponent bits and 3 mantissa bits.
    F6E2M3FN,

    /// Finite-only 6-bit floating-point value with 3 exponent bits and 2 mantissa bits.
    F6E3M2FN,

    /// 8-bit floating-point value with 3 exponent bits and 4 mantissa bits.
    F8E3M4,

    /// 8-bit floating-point value with 4 exponent bits and 3 mantissa bits.
    F8E4M3,

    /// Finite-only 8-bit floating-point value with 4 exponent bits and 3 mantissa bits.
    F8E4M3FN,

    /// Finite-only, unsigned-zero 8-bit floating-point value with 4 exponent bits and 3 mantissa bits.
    F8E4M3FNUZ,

    /// Finite-only, unsigned-zero 8-bit floating-point value with 4 exponent bits, 3 mantissa bits, and bias 11.
    F8E4M3B11FNUZ,

    /// 8-bit floating-point value with 5 exponent bits and 2 mantissa bits.
    F8E5M2,

    /// Finite-only, unsigned-zero 8-bit floating-point value with 5 exponent bits and 2 mantissa bits.
    F8E5M2FNUZ,

    /// Finite-only, unsigned 8-bit floating-point value with 5 exponent bits and 3 mantissa bits.
    F8E5M3FNU,

    /// Finite-only, unsigned 8-bit floating-point value with 8 exponent bits and no mantissa bits.
    F8E8M0FNU,

    /// 16-bit floating-point value with 8 exponent bits and 7 mantissa bits.
    BF16,

    /// IEEE 16-bit floating-point value with 5 exponent bits and 10 mantissa bits.
    F16,

    /// IEEE 32-bit floating-point value.
    F32,

    /// IEEE 64-bit floating-point value.
    F64,
}

impl Display for CudaScalarType {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Bool => "bool",
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::F4E2M1FN => "f4e2m1fn",
            Self::F6E2M3FN => "f6e2m3fn",
            Self::F6E3M2FN => "f6e3m2fn",
            Self::F8E3M4 => "f8e3m4",
            Self::F8E4M3 => "f8e4m3",
            Self::F8E4M3FN => "f8e4m3fn",
            Self::F8E4M3FNUZ => "f8e4m3fnuz",
            Self::F8E4M3B11FNUZ => "f8e4m3b11fnuz",
            Self::F8E5M2 => "f8e5m2",
            Self::F8E5M2FNUZ => "f8e5m2fnuz",
            Self::F8E5M3FNU => "f8e5m3fnu",
            Self::F8E8M0FNU => "f8e8m0fnu",
            Self::BF16 => "bf16",
            Self::F16 => "f16",
            Self::F32 => "f32",
            Self::F64 => "f64",
        })
    }
}

#[cfg(any(feature = "cutile", feature = "xla"))]
impl TryFrom<DataType> for CudaScalarType {
    type Error = Error;

    fn try_from(data_type: DataType) -> Result<Self, Self::Error> {
        match data_type {
            DataType::Token
            | DataType::Zero
            | DataType::I1
            | DataType::I2
            | DataType::I4
            | DataType::U1
            | DataType::U2
            | DataType::U4
            | DataType::C64
            | DataType::C128 => Err(Error::invalid_argument(format!(
                "data type `{data_type}` is not supported as a CUDA kernel scalar parameter",
            ))),
            DataType::Boolean => Ok(Self::Bool),
            DataType::I8 => Ok(Self::I8),
            DataType::I16 => Ok(Self::I16),
            DataType::I32 => Ok(Self::I32),
            DataType::I64 => Ok(Self::I64),
            DataType::U8 => Ok(Self::U8),
            DataType::U16 => Ok(Self::U16),
            DataType::U32 => Ok(Self::U32),
            DataType::U64 => Ok(Self::U64),
            DataType::F4E2M1FN => Ok(Self::F4E2M1FN),
            DataType::F6E2M3FN => Ok(Self::F6E2M3FN),
            DataType::F6E3M2FN => Ok(Self::F6E3M2FN),
            DataType::F8E3M4 => Ok(Self::F8E3M4),
            DataType::F8E4M3 => Ok(Self::F8E4M3),
            DataType::F8E4M3FN => Ok(Self::F8E4M3FN),
            DataType::F8E4M3FNUZ => Ok(Self::F8E4M3FNUZ),
            DataType::F8E4M3B11FNUZ => Ok(Self::F8E4M3B11FNUZ),
            DataType::F8E5M2 => Ok(Self::F8E5M2),
            DataType::F8E5M2FNUZ => Ok(Self::F8E5M2FNUZ),
            DataType::F8E5M3FNU => Ok(Self::F8E5M3FNU),
            DataType::F8E8M0FNU => Ok(Self::F8E8M0FNU),
            DataType::BF16 => Ok(Self::BF16),
            DataType::F16 => Ok(Self::F16),
            DataType::F32 => Ok(Self::F32),
            DataType::F64 => Ok(Self::F64),
        }
    }
}

/// Immutable ABI type of one flattened CUDA kernel parameter.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CudaKernelParameterType {
    /// Non-null device address represented by one native pointer parameter.
    DevicePointer,

    /// One by-value scalar with the specified native representation.
    Scalar(CudaScalarType),

    /// One by-value `CUtensorMap` of 128 bytes aligned to 64 bytes (i.e., `.param .align 64 .b8 name[128]` in PTX).
    /// Entries that declare `.align 128`, like those compiled with the CUDA 13 headers, also match. A kernel that reads
    /// a descriptor from device memory takes a [`Self::DevicePointer`] instead.
    TensorMap,
}

impl Display for CudaKernelParameterType {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DevicePointer => formatter.write_str("device_pointer"),
            Self::Scalar(scalar_type) => Display::fmt(scalar_type, formatter),
            Self::TensorMap => formatter.write_str("tensor_map"),
        }
    }
}

/// Supplies a physical CUDA kernel argument from a logical array or a static scalar value. Several arguments can come
/// from the same array.
#[cfg(any(feature = "cutile", feature = "xla"))]
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum CudaKernelParameterBinding {
    /// Device address of the logical array at this index in canonical kernel parameter order.
    Array(usize),

    /// Static scalar stored directly in the launch frame, including static shape and stride components.
    Scalar(CudaScalarValue),

    /// Tensor map that is encoded for the address of a logical array on each launch and passed by value. Stores round
    /// the end of the innermost dimension up to 16 bytes, so these bytes must also lie inside the array, even if the
    /// kernel only loads.
    TensorMap {
        /// Index of the logical array in canonical kernel parameter order.
        array: usize,

        /// Description of the tiles, which has the element type and rank of the array and stays inside it.
        layout: CudaTensorMapLayout,
    },
}

#[cfg(any(feature = "cutile", feature = "xla"))]
impl CudaKernelParameterBinding {
    /// Returns the immutable CUDA ABI type represented by this parameter binding.
    pub const fn r#type(&self) -> CudaKernelParameterType {
        match self {
            Self::Array(_) => CudaKernelParameterType::DevicePointer,
            Self::Scalar(value) => CudaKernelParameterType::Scalar(value.r#type()),
            Self::TensorMap { .. } => CudaKernelParameterType::TensorMap,
        }
    }
}

#[cfg(any(feature = "cutile", feature = "xla"))]
impl From<CudaScalarValue> for CudaKernelParameterBinding {
    fn from(value: CudaScalarValue) -> Self {
        Self::Scalar(value)
    }
}

/// Immutable description of a CUDA kernel's launch resources.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CudaKernelLaunchDimensions {
    /// CUDA grid dimensions.
    grid: [u32; 3],

    /// CUDA thread block dimensions.
    block: [u32; 3],

    /// Dynamic shared memory requested for each thread block.
    dynamic_shared_memory_bytes: u32,
}

impl CudaKernelLaunchDimensions {
    /// Creates launch dimensions after validating that all grid and thread block dimensions are non-zero.
    ///
    /// CUDA checks device limits and kernel resource requirements at launch time.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when any grid or block dimension is zero.
    pub fn new(grid: [u32; 3], block: [u32; 3], dynamic_shared_memory_bytes: u32) -> Result<Self, Error> {
        if grid.contains(&0) {
            return Err(Error::invalid_argument("CUDA grid dimensions must be non-zero"));
        }
        if block.contains(&0) {
            return Err(Error::invalid_argument("CUDA thread block dimensions must be non-zero"));
        }
        Ok(Self { grid, block, dynamic_shared_memory_bytes })
    }

    /// Creates 1D launch dimensions with unit `y` and `z` extents and zero dynamic shared memory.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when `grid_x` or `block_x` is zero.
    pub fn from_1d(grid_x: u32, block_x: u32) -> Result<Self, Error> {
        Self::new([grid_x, 1, 1], [block_x, 1, 1], 0)
    }

    /// Creates 2D launch dimensions with unit `z` extents and zero dynamic shared memory.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when any grid or block dimension is zero.
    pub fn from_2d(grid: [u32; 2], block: [u32; 2]) -> Result<Self, Error> {
        Self::new([grid[0], grid[1], 1], [block[0], block[1], 1], 0)
    }

    /// Creates 3D launch dimensions with zero dynamic shared memory.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when any grid or block dimension is zero.
    pub fn from_3d(grid: [u32; 3], block: [u32; 3]) -> Result<Self, Error> {
        Self::new(grid, block, 0)
    }

    /// Returns launch dimensions with updated CUDA grid extents.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when any grid dimension is zero.
    pub fn with_grid(self, grid: [u32; 3]) -> Result<Self, Error> {
        Self::new(grid, self.block, self.dynamic_shared_memory_bytes)
    }

    /// Returns launch dimensions with updated CUDA thread block extents.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when any block dimension is zero.
    pub fn with_block(self, block: [u32; 3]) -> Result<Self, Error> {
        Self::new(self.grid, block, self.dynamic_shared_memory_bytes)
    }

    /// Returns launch dimensions with updated per-block dynamic shared memory bytes.
    pub const fn with_dynamic_shared_memory_bytes(self, dynamic_shared_memory_bytes: u32) -> Self {
        Self { dynamic_shared_memory_bytes, ..self }
    }

    /// Returns the CUDA grid dimensions.
    pub const fn grid(self) -> [u32; 3] {
        self.grid
    }

    /// Returns the CUDA thread block dimensions.
    pub const fn block(self) -> [u32; 3] {
        self.block
    }

    /// Returns the dynamic shared memory requested for each thread block.
    pub const fn dynamic_shared_memory_bytes(self) -> u32 {
        self.dynamic_shared_memory_bytes
    }
}

/// Immutable, versioned ABI description for a flattened CUDA kernel parameter list.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CudaKernelAbi {
    /// Name of the ABI schema.
    schema: String,

    /// Version of the ABI schema.
    version: u32,

    /// Flattened kernel parameter types in launch order.
    parameters: Box<[CudaKernelParameterType]>,
}

impl CudaKernelAbi {
    /// Creates an immutable CUDA kernel ABI description with a non-empty schema name.
    ///
    /// The schema and version are producer metadata. Parameter types describe the flattened native argument order used
    /// during launch validation, and the producer owns the correspondence to the executable signature.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] for an empty or whitespace-only schema name.
    pub fn new<S: Into<String>, P: Into<Box<[CudaKernelParameterType]>>>(
        schema: S,
        version: u32,
        parameters: P,
    ) -> Result<Self, Error> {
        let schema = schema.into();
        if schema.trim().is_empty() {
            return Err(Error::invalid_argument("CUDA kernel ABI schema must not be empty"));
        }
        Ok(Self { schema, version, parameters: parameters.into() })
    }

    /// Returns the ABI schema name.
    pub fn schema(&self) -> &str {
        self.schema.as_str()
    }

    /// Returns the ABI schema version.
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Returns the flattened kernel parameter types in launch order.
    pub fn parameters(&self) -> &[CudaKernelParameterType] {
        self.parameters.as_ref()
    }
}

/// Immutable CUDA artifact and its backend-neutral launch metadata.
///
/// Equality compares [`Self::format`], canonical image bytes (i.e., treating NUL-terminated and unterminated PTX
/// text identically), [`Self::symbol`], [`Self::target_architecture`], [`Self::launch_dimensions`], [`Self::abi`],
/// [`Self::pointer_alignment`], [`Self::cluster`] and any input snapshot requirements supplied by the compiler.
/// Hashing uses a precomputed digest of the format, canonical image and symbol alongside the other metadata.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CudaKernelArtifact {
    /// Shared immutable artifact payload, including the digest used to identify a loaded function.
    payload: Arc<CudaKernelArtifactPayload>,

    /// Per-variant execution defaults, independent of the shared compiled image.
    launch_dimensions: CudaKernelLaunchDimensions,

    /// Power-of-two alignment in bytes that every device pointer of a launch must have.
    pointer_alignment: u64,

    /// Blocks per cluster that the image requires, if the producer declared them.
    cluster: Option<[u32; 3]>,

    /// Dense array spans for maps that require a snapshot when an input partially overlaps the output.
    snapshots: Option<Arc<CudaInputSnapshots>>,
}

impl CudaKernelArtifact {
    /// Creates an immutable CUDA kernel artifact.
    ///
    /// A cubin must have a little-endian ELF64 executable header for NVIDIA CUDA, with program and section tables and
    /// their file data inside the image. A target beginning with `compute_` is invalid for cubins. The SM number of a
    /// recognized `sm_<N>` target must agree with [`Self::cubin_architecture`]. For an unrecognized target spelling
    /// (e.g., `hopper`), the launcher checks a cubin against its ELF SM number and defers PTX and fatbin compatibility
    /// to CUDA. Unrecognized lowercase feature suffixes defer compatibility to CUDA for all formats.
    ///
    /// A fatbin must begin with a valid CUDA fatbin header whose declared payload fits within `bytes`. For PTX, the
    /// launcher ignores an optional trailing NUL byte for cache identity and byte accounting. [`Self::bytes`] preserves
    /// the exact input. Callers are responsible for the executable code and ABI requirements of
    /// [`CudaKernelLauncher::launch`](crate::CudaKernelLauncher::launch).
    ///
    /// # Parameters
    ///
    ///   - `format`: Binary representation of `bytes`.
    ///   - `bytes`: Cubin, PTX, or fatbin bytes. PTX must not contain an interior NUL byte.
    ///   - `symbol`: Exported kernel symbol.
    ///   - `target_architecture`: Producer-recorded target such as `sm_100` or `compute_90`.
    ///   - `launch_dimensions`: Grid, thread block, and dynamic shared memory requirements.
    ///   - `abi`: Immutable flattened parameter ABI.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] for an empty image, an empty symbol or target, leading or trailing whitespace
    /// in either, a NUL in the symbol or inside PTX, an invalid cubin target, or a cubin or fatbin whose static header
    /// validation fails.
    pub fn new<B: Into<Box<[u8]>>, S: Into<String>, T: Into<String>>(
        format: CudaArtifactFormat,
        bytes: B,
        symbol: S,
        target_architecture: T,
        launch_dimensions: CudaKernelLaunchDimensions,
        abi: CudaKernelAbi,
    ) -> Result<Self, Error> {
        let bytes = bytes.into();

        // PTX can include its C string terminator. Validate the text and retain the exact producer bytes.
        let image = match format {
            CudaArtifactFormat::Cubin => bytes.as_ref(),
            CudaArtifactFormat::Ptx => bytes.strip_suffix(&[0]).unwrap_or(&bytes),
            CudaArtifactFormat::Fatbin => bytes.as_ref(),
        };

        if image.is_empty() {
            return Err(Error::invalid_argument("CUDA kernel artifact bytes must not be empty"));
        }

        if format == CudaArtifactFormat::Ptx && image.contains(&0) {
            return Err(Error::invalid_argument("CUDA PTX must not contain an interior NUL byte"));
        }

        let symbol = symbol.into();
        if symbol.trim().is_empty() {
            return Err(Error::invalid_argument("CUDA kernel symbol must not be empty"));
        }

        if symbol.trim() != symbol {
            return Err(Error::invalid_argument("CUDA kernel symbol must not have leading or trailing whitespace"));
        }

        if symbol.as_bytes().contains(&0) {
            return Err(Error::invalid_argument("CUDA kernel symbol must not contain a NUL byte"));
        }

        let target_architecture = target_architecture.into();
        if target_architecture.trim().is_empty() {
            return Err(Error::invalid_argument("CUDA target architecture must not be empty"));
        }

        if target_architecture.trim() != target_architecture {
            return Err(Error::invalid_argument(
                "CUDA target architecture must not have leading or trailing whitespace",
            ));
        }

        let cubin_architecture = match format {
            CudaArtifactFormat::Cubin => {
                let architecture = cubin_elf_architecture(&bytes)?;
                if target_architecture.starts_with("compute_") {
                    return Err(Error::invalid_argument(format!(
                        "CUDA cubin target architecture `{target_architecture}` must name a real `sm_<N>` target, \
                         not a virtual `compute_<N>` target",
                    )));
                }

                if let Some(target) = CudaTargetArchitecture::parse(&target_architecture)
                    && target.number != architecture
                {
                    return Err(Error::invalid_argument(format!(
                        "CUDA cubin ELF header targets `sm_{architecture}`, but the artifact records target \
                         architecture `{target_architecture}`",
                    )));
                }

                Some(architecture)
            }
            CudaArtifactFormat::Ptx => None,
            CudaArtifactFormat::Fatbin => {
                validate_fatbin(&bytes)?;
                None
            }
        };

        Ok(Self {
            launch_dimensions,
            pointer_alignment: 1,
            cluster: None,
            snapshots: None,
            payload: Arc::new(CudaKernelArtifactPayload {
                image_digest: image_digest(format, image, &symbol),
                image_length: image.len(),
                format,
                bytes,
                symbol,
                target_architecture,
                cubin_architecture,
                abi,
            }),
        })
    }

    /// Returns an artifact variant with different execution defaults while sharing the original compiled image.
    ///
    /// This function neither copies nor rehashes the compiled image. Changing grid or thread block dimensions preserves
    /// the loaded resource cache identity, whereas changing `dynamic_shared_memory_bytes` selects a distinct content
    /// address so each dynamic shared memory configuration owns its own configured CUDA function. Device resource
    /// limits are checked when the variant is loaded and launched.
    ///
    /// Changing the grid does not repartition the compiled kernel. Preserve the grid of a cuTile map unless the new
    /// dimensions still cover the full logical domain. Fewer blocks can silently leave outputs unwritten.
    pub fn with_launch_dimensions(&self, launch_dimensions: CudaKernelLaunchDimensions) -> Self {
        Self { launch_dimensions, ..self.clone() }
    }

    /// Returns an artifact whose launches require every device pointer to be a multiple of `alignment` bytes.
    /// A new artifact accepts any address, which corresponds to an alignment of 1.
    ///
    /// Declare the alignment that the image assumes so the launcher can reject misaligned pointers. The cuTile compiler
    /// does this for arrays in kernels that it generates for a single device. If a launch needs a temporary copy of an
    /// overlapping input, the launcher can guarantee at most 256 bytes of alignment and rejects stricter requirements.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `alignment` is not a power of two.
    pub fn with_pointer_alignment(self, alignment: u64) -> Result<Self, Error> {
        if !alignment.is_power_of_two() {
            return Err(Error::invalid_argument(format!(
                "CUDA pointer alignment must be a power of two, got {alignment}",
            )));
        }
        Ok(Self { pointer_alignment: alignment, ..self })
    }

    /// Declares the blocks per cluster that the image requires through the PTX `.reqnctapercluster` directive.
    ///
    /// The image fixes this shape and CUDA forms the clusters on every launch. The declaration makes launches fail,
    /// before enqueueing any work, when the loaded function requires a different shape. Declare `[1, 1, 1]` to rule out
    /// a requirement. A new artifact declares nothing and accepts the shape of its image.
    ///
    /// The declaration also states that the grid counts blocks, so launches fail unless the grid consists of whole
    /// clusters. The grid of an image with the PTX `.blocksareclusters` directive counts clusters instead, and the
    /// driver does not report which of the two applies. Do not declare a cluster for such an image. XLA custom calls
    /// and cuTile kernels that are bound to a PTX entry preserve the declaration. The cuTile compiler never declares
    /// a cluster for code that it generates.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when any dimension is zero.
    pub fn with_cluster(self, cluster: [u32; 3]) -> Result<Self, Error> {
        if cluster.contains(&0) {
            return Err(Error::invalid_argument("CUDA cluster dimensions must be non-zero"));
        }
        Ok(Self { cluster: Some(cluster), ..self })
    }

    /// Binds the overlap checks for direct execution of a subdivided map.
    #[cfg(any(feature = "cutile", feature = "xla"))]
    pub(crate) fn with_input_snapshots<Extension: KernelExtension>(
        mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        bindings: &[CudaKernelParameterBinding],
    ) -> Result<Self, Error> {
        self.snapshots = CudaInputSnapshots::new(kernel, bindings)?.map(Arc::new);
        Ok(self)
    }

    /// Returns the spans to compare when binding this artifact to concrete device addresses.
    pub(crate) fn input_snapshots(&self) -> Option<&CudaInputSnapshots> {
        self.snapshots.as_deref()
    }

    /// Returns the artifact binary format.
    pub fn format(&self) -> CudaArtifactFormat {
        self.payload.format
    }

    /// Returns the artifact bytes exactly as supplied by its producer.
    pub fn bytes(&self) -> &[u8] {
        self.payload.bytes.as_ref()
    }

    /// Returns the canonical image used for cache identity and byte accounting, excluding an optional PTX terminator.
    pub(crate) fn image(&self) -> &[u8] {
        self.payload.image()
    }

    /// Returns the exported CUDA kernel symbol.
    pub fn symbol(&self) -> &str {
        self.payload.symbol.as_str()
    }

    /// Returns the producer-recorded target architecture. For compatibility checks alone, the launcher treats legacy
    /// PTX targets `sm_101`, `sm_101a` and `sm_101f` as `sm_110`, `sm_110a` and `sm_110f` respectively. The same
    /// applies to their `compute_` spellings. See NVIDIA's documentation of the PTX
    /// [`.target`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#ptx-module-directives-target)
    /// directive for details.
    pub fn target_architecture(&self) -> &str {
        self.payload.target_architecture.as_str()
    }

    /// Returns the SM number recorded in the ELF64 header of a cubin artifact (e.g., `90` for `sm_90`), or [`None`] for
    /// PTX and fatbin artifacts.
    ///
    /// A cubin is a little-endian ELF64 executable whose `e_machine` is `EM_CUDA` (i.e., `190`). Its `e_flags` field
    /// stores the SM number in the low byte for `EI_ABIVERSION` 7 (i.e., `ELFABIVERSION_CUDA_V1`, such as `0x5a` for
    /// `sm_90`) and in the second byte for `EI_ABIVERSION` 8 (i.e., `ELFABIVERSION_CUDA_V2`, such as `0x6400` for
    /// `sm_100`). Feature-specific variants such as `sm_90a` set separate accelerator flag bits that are not part of
    /// the returned number. This follows LLVM's
    /// [CUDA ELF definitions](https://github.com/llvm/llvm-project/blob/main/llvm/include/llvm/BinaryFormat/ELF.h).
    pub fn cubin_architecture(&self) -> Option<u32> {
        self.payload.cubin_architecture
    }

    /// Returns the default launch resources, which can be changed with [`Self::with_launch_dimensions`].
    pub fn launch_dimensions(&self) -> CudaKernelLaunchDimensions {
        self.launch_dimensions
    }

    /// Returns the alignment in bytes that every device pointer of a launch must have, which can be changed with
    /// [`Self::with_pointer_alignment`].
    pub fn pointer_alignment(&self) -> u64 {
        self.pointer_alignment
    }

    /// Returns the blocks per cluster declared with [`Self::with_cluster`], if any.
    pub fn cluster(&self) -> Option<[u32; 3]> {
        self.cluster
    }

    /// Returns the immutable flattened kernel ABI.
    pub fn abi(&self) -> &CudaKernelAbi {
        &self.payload.abi
    }

    /// Validates that this artifact can be loaded on a device with the provided compute capability.
    ///
    /// Ordinary cubins require the same major architecture and an equal or newer minor revision. Ordinary PTX and
    /// fatbin targets require at least the recorded capability. Architecture accelerated `a` targets require the exact
    /// major and minor revision, family specific `f` targets require the same major architecture and an equal or newer
    /// minor revision. Unrecognized target spellings follow the rules in [`Self::new`]. This check does not inspect
    /// instructions or accelerator flags. CUDA makes the final compatibility decision when loading the image.
    pub(super) fn validate_device_compatibility(
        &self,
        device: i32,
        capability: CudaComputeCapability,
    ) -> Result<(), Error> {
        let parsed = CudaTargetArchitecture::parse(self.target_architecture());
        let Some(number) = parsed.map(|target| target.number).or(self.cubin_architecture()) else {
            return Ok(());
        };

        // PTX ISA 9.0 renamed Thor from 10.1 to 11.0. Either the producer or the driver can use the older number. Keep
        // both original values for diagnostics and leave cubin and fatbin comparisons unchanged.
        let [target, actual] = [u64::from(number), capability.number()]
            .map(|value| if self.format() == CudaArtifactFormat::Ptx && value == 101 { 110 } else { value });

        let compatible = match parsed.map_or(CudaTargetRestriction::None, |target| target.restriction) {
            CudaTargetRestriction::None if self.format() != CudaArtifactFormat::Cubin => actual >= target,
            CudaTargetRestriction::Accelerated => actual == target,
            CudaTargetRestriction::None | CudaTargetRestriction::Family => {
                actual / 10 == target / 10 && actual >= target
            }
            CudaTargetRestriction::Other => true,
        };

        if compatible {
            return Ok(());
        }

        let description = match self.format() {
            CudaArtifactFormat::Cubin => {
                let target =
                    if parsed.is_some() { self.target_architecture().to_string() } else { format!("sm_{number}") };
                format!("CUDA cubin targets `{target}`")
            }
            CudaArtifactFormat::Ptx => format!("CUDA PTX targets `{}`", self.target_architecture()),
            CudaArtifactFormat::Fatbin => format!("CUDA fatbin targets `{}`", self.target_architecture()),
        };

        Err(Error::invalid_argument(format!(
            "{description}, but CUDA device {device} has compute capability {capability}",
        )))
    }

    /// Returns the content address used to identify the loaded CUDA resource.
    pub(super) fn content_address(&self) -> CudaKernelContentAddress {
        CudaKernelContentAddress {
            image_digest: self.payload.image_digest,
            dynamic_shared_memory_bytes: self.launch_dimensions.dynamic_shared_memory_bytes(),
        }
    }
}

/// Resources that a kernel requests from its launch and those that the driver reports for the loaded function.
///
/// The artifact supplies [`Self::launch_dimensions`] and [`Self::requested_cluster`]. The other values come from
/// the driver after it has loaded the image, so they also describe machine code that the driver compiled from PTX.
/// A compiler can compare them with its own register and memory budgets. They describe the function as it starts
/// and do not show how many registers its warps hold after they redistribute them.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CudaKernelResources {
    /// Requested grid, thread block and dynamic shared memory.
    launch_dimensions: CudaKernelLaunchDimensions,

    /// Requested blocks per cluster, if the artifact declares them.
    requested_cluster: Option<[u32; 3]>,

    /// Reported registers per thread at launch.
    registers_per_thread: u32,

    /// Reported limit on the threads of one block, given the registers of the function and the device.
    maximum_threads_per_block: u32,

    /// Reported local memory of one thread, which holds its stack and spilled registers.
    local_memory_bytes: u32,

    /// Reported shared memory that the image allocates statically for each block.
    static_shared_memory_bytes: u32,

    /// Reported blocks per cluster that the image requires, if any.
    required_cluster: Option<[u32; 3]>,
}

impl CudaKernelResources {
    /// Combines the requests of `artifact` with the values that the driver reported for its function.
    pub(crate) fn new(
        artifact: &CudaKernelArtifact,
        registers_per_thread: u32,
        maximum_threads_per_block: u32,
        local_memory_bytes: u32,
        static_shared_memory_bytes: u32,
        required_cluster: Option<[u32; 3]>,
    ) -> Self {
        Self {
            launch_dimensions: artifact.launch_dimensions(),
            requested_cluster: artifact.cluster(),
            registers_per_thread,
            maximum_threads_per_block,
            local_memory_bytes,
            static_shared_memory_bytes,
            required_cluster,
        }
    }

    /// Checks that the function supports the requests of `artifact`, another variant of the same image, and returns its
    /// resources with those requests.
    pub(crate) fn for_artifact(self, artifact: &CudaKernelArtifact) -> Result<Self, Error> {
        let launch_dimensions = artifact.launch_dimensions();
        let threads = launch_dimensions.block().into_iter().map(u128::from).product::<u128>();
        if threads > u128::from(self.maximum_threads_per_block) {
            return Err(Error::invalid_argument(format!(
                "CUDA kernel `{}` requests {} threads per block, but its loaded function uses {} registers per \
                 thread and supports at most {} threads",
                artifact.symbol(),
                threads,
                self.registers_per_thread,
                self.maximum_threads_per_block,
            )));
        }

        // A function without a requirement runs every block as its own cluster.
        let requested_cluster = artifact.cluster();
        if let Some(requested) = requested_cluster {
            let required = self.required_cluster.unwrap_or([1; 3]);
            if requested != required {
                return Err(Error::invalid_argument(format!(
                    "CUDA kernel `{}` declares a cluster of {:?} blocks, but its loaded function requires {:?}",
                    artifact.symbol(),
                    requested,
                    required,
                )));
            }

            let grid = launch_dimensions.grid();
            if grid.iter().zip(requested).any(|(blocks, extent)| !blocks.is_multiple_of(extent)) {
                return Err(Error::invalid_argument(format!(
                    "CUDA kernel `{}` declares a cluster of {:?} blocks, which does not divide its grid {:?}",
                    artifact.symbol(),
                    requested,
                    grid,
                )));
            }
        }

        Ok(Self { launch_dimensions, requested_cluster, ..self })
    }

    /// Returns the requested grid, thread block and dynamic shared memory.
    pub const fn launch_dimensions(self) -> CudaKernelLaunchDimensions {
        self.launch_dimensions
    }

    /// Returns the blocks per cluster that the artifact [declares](CudaKernelArtifact::with_cluster), if any.
    pub const fn requested_cluster(self) -> Option<[u32; 3]> {
        self.requested_cluster
    }

    /// Returns the reported number of registers that each thread holds at launch.
    pub const fn registers_per_thread(self) -> u32 {
        self.registers_per_thread
    }

    /// Returns the reported limit on the threads of one block. It depends on the registers of the function and on the
    /// device.
    pub const fn maximum_threads_per_block(self) -> u32 {
        self.maximum_threads_per_block
    }

    /// Returns the reported local memory of one thread. A kernel that declares no local variables and makes no calls
    /// has a non-zero value only if the assembler spilled registers.
    pub const fn local_memory_bytes(self) -> u32 {
        self.local_memory_bytes
    }

    /// Returns the reported shared memory that the image allocates statically for each block. The requested dynamic
    /// shared memory adds to it.
    pub const fn static_shared_memory_bytes(self) -> u32 {
        self.static_shared_memory_bytes
    }

    /// Returns the reported blocks per cluster that the image requires, or [`None`] without such a requirement.
    pub const fn required_cluster(self) -> Option<[u32; 3]> {
        self.required_cluster
    }
}

/// Content address of the fields that determine a loaded CUDA module and function resource.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct CudaKernelContentAddress {
    /// SHA-256 digest of the unambiguously delimited format, canonical image bytes, and symbol.
    image_digest: [u8; 32],

    /// Dynamic shared memory configured for each thread block.
    dynamic_shared_memory_bytes: u32,
}

/// Compatibility restriction encoded by a trailing suffix on a CUDA target architecture.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CudaTargetRestriction {
    /// Unqualified architecture target (e.g., `sm_90` or `compute_90`).
    None,

    /// Architecture accelerated `a` suffix (e.g., `sm_90a` or `compute_90a`), valid only on the exact SM revision.
    Accelerated,

    /// Family specific `f` suffix (e.g., `sm_100f` or `compute_120f`), valid within the major architecture family.
    Family,

    /// Unrecognized lowercase feature suffix whose compatibility rules are checked by CUDA.
    Other,
}

/// The parts of a producer's target used to check device compatibility. Cubins reject the `compute_` prefix before
/// parsing, even if the rest of the spelling is unrecognized.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct CudaTargetArchitecture {
    /// SM number following the `sm_` or `compute_` prefix.
    number: u32,

    /// Compatibility restriction encoded by the optional feature suffix.
    restriction: CudaTargetRestriction,
}

impl CudaTargetArchitecture {
    /// Parses `sm_<N>` and `compute_<N>` targets, classifying optional lowercase feature suffixes such as `a` and `f`.
    /// Returns [`None`] for other representations so that unknown target encodings remain accepted.
    fn parse(target: &str) -> Option<Self> {
        let revision = target.strip_prefix("sm_").or_else(|| target.strip_prefix("compute_"))?;
        let (digits, suffix) = revision.split_at(revision.bytes().take_while(u8::is_ascii_digit).count());
        let number = digits.parse().ok()?;
        let restriction = match suffix {
            "" => CudaTargetRestriction::None,
            "a" => CudaTargetRestriction::Accelerated,
            "f" => CudaTargetRestriction::Family,
            _ if suffix.bytes().all(|byte| byte.is_ascii_lowercase()) => CudaTargetRestriction::Other,
            _ => return None,
        };

        Some(Self { number, restriction })
    }
}

/// Pointer slots and dense byte lengths for a whole-array map with one final store.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(crate) struct CudaInputSnapshots {
    /// Physical pointer slot and byte length of the sole destination.
    output: (usize, usize),

    /// Physical pointer slot and byte length of each other parameter the kernel reads.
    inputs: Vec<(usize, usize)>,

    /// Full element count for a map that can restart at a section boundary.
    section_elements: Option<usize>,
}

impl CudaInputSnapshots {
    /// Bound the number of submissions and reuse one quarter of the input's storage as scratch.
    pub(crate) const SECTIONS: u32 = 4;

    /// Derives the physical argument positions and byte lengths for a subdivided whole-array map. Its single final
    /// write can read its own parameter in place. Only reads through other parameters can need snapshots.
    ///
    /// A snapshot or a section replaces the address in one pointer slot. The written array must therefore have a single
    /// slot, and tensor maps are rejected because they contain an address that would keep its original value.
    #[cfg(any(feature = "cutile", feature = "xla"))]
    pub(crate) fn new<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        bindings: &[CudaKernelParameterBinding],
    ) -> Result<Option<Self>, Error> {
        let definition = kernel.definition();
        let mut output = None;
        let mut inputs = Vec::new();
        let mut has_read_write_parameter = false;

        for (slot, binding) in bindings.iter().enumerate() {
            let index = match binding {
                CudaKernelParameterBinding::Array(index) => *index,
                CudaKernelParameterBinding::Scalar(_) => continue,
                CudaKernelParameterBinding::TensorMap { .. } => {
                    return Err(Error::invalid_argument("CUDA snapshots do not support tensor maps"));
                }
            };

            let reference = definition
                .references()
                .parameter(index)
                .ok_or_else(|| Error::invalid_argument("CUDA snapshot binding must identify a kernel parameter"))?;
            if reference.modes().is_empty() {
                continue;
            }

            let array = definition.operation().parameters()[index].r#type();
            let addressing =
                ArrayAddressing::new(array.into_owned()).map_err(|error| Error::invalid_argument(error.to_string()))?;
            let bytes = addressing.logical_byte_len();

            has_read_write_parameter |= reference.access() == KernelParameterAccess::ReadWrite;
            if reference.is_mutated() {
                if output.replace((slot, bytes, addressing.element_count())).is_some() {
                    return Err(Error::invalid_argument(
                        "CUDA snapshots require a single pointer to a written parameter",
                    ));
                }
            } else {
                inputs.push((slot, bytes));
            }
        }

        if let Some((slot, bytes, elements)) = output
            && !inputs.is_empty()
        {
            // Automatic subdivision uses identical shapes and fills the innermost axes first. A power-of-two element
            // count implies every extent is a power of two, so there are no masked tails. Keep small maps on one launch
            // because extra submissions cost more than the shorter copies save.
            let sections = !has_read_write_parameter
                && bytes >= 8 * 1024 * 1024
                && elements.is_power_of_two()
                && matches!(inputs.as_slice(), [(_, length)] if *length == bytes);

            Ok(Some(Self { output: (slot, bytes), inputs, section_elements: sections.then_some(elements) }))
        } else {
            Ok(None)
        }
    }

    /// Returns the output slot only for the unmodified launch of an eligible map.
    pub(crate) fn section_output(&self, dimensions: CudaKernelLaunchDimensions) -> Option<usize> {
        // An XLA envelope can carry a grid override. Check the blocks against the verified shape independently of the
        // supplied launch dimensions.
        let elements = self.section_elements?;
        let [blocks, 1, 1] = dimensions.grid() else { return None };
        (dimensions.block() == [1; 3]
            && dimensions.dynamic_shared_memory_bytes() == 0
            && blocks.is_multiple_of(Self::SECTIONS)
            && (blocks as usize).checked_mul(CUTILE_BLOCK_ELEMENTS) == Some(elements))
        .then_some(self.output.0)
    }

    /// Yields only inputs whose original contents another block could overwrite. Equal starts are safe only when
    /// corresponding elements have the same width. Subtract addresses to avoid overflowing an end address.
    pub(crate) fn conflicts(&self, address: impl Fn(usize) -> usize) -> impl Iterator<Item = (usize, usize, usize)> {
        let (slot, bytes) = self.output;
        let output = address(slot);
        self.inputs.iter().filter_map(move |&(slot, length)| {
            let input = address(slot);
            let overlaps = if input < output { output - input < length } else { input - output < bytes };
            (overlaps && (input != output || length != bytes)).then_some((slot, input, length))
        })
    }
}

/// Shared producer image and metadata that identify and describe one compiled function.
#[derive(Debug)]
struct CudaKernelArtifactPayload {
    /// Digest of the canonical image, format and symbol, shared across launch variants.
    image_digest: [u8; 32],

    /// Length of the canonical image within `bytes`, excluding an optional PTX terminator.
    image_length: usize,

    /// Representation of the compiled image.
    format: CudaArtifactFormat,

    /// Exact producer-supplied image.
    bytes: Box<[u8]>,

    /// Exported kernel entry point.
    symbol: String,

    /// Producer-recorded target architecture.
    target_architecture: String,

    /// SM number decoded from a cubin header, absent for PTX and fatbin images.
    cubin_architecture: Option<u32>,

    /// Declared flattened parameter ABI.
    abi: CudaKernelAbi,
}

impl CudaKernelArtifactPayload {
    /// Returns the same slice that was hashed at construction.
    fn image(&self) -> &[u8] {
        &self.bytes[..self.image_length]
    }
}

impl PartialEq for CudaKernelArtifactPayload {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
            || (self.format == other.format
                && self.symbol == other.symbol
                && self.target_architecture == other.target_architecture
                && self.abi == other.abi
                && self.image() == other.image())
    }
}

impl Eq for CudaKernelArtifactPayload {}

impl Hash for CudaKernelArtifactPayload {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.image_digest.hash(state);
        self.target_architecture.hash(state);
        self.abi.hash(state);
    }
}

/// Hashes the format, canonical image and symbol with explicit lengths so their boundaries are unambiguous.
fn image_digest(format: CudaArtifactFormat, image: &[u8], symbol: &str) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"ryft.cuda.kernel.v1\0");
    digest.update([match format {
        CudaArtifactFormat::Cubin => 0,
        CudaArtifactFormat::Ptx => 1,
        CudaArtifactFormat::Fatbin => 2,
    }]);
    digest.update(u64::try_from(image.len()).unwrap().to_le_bytes());
    digest.update(image);
    digest.update(u64::try_from(symbol.len()).unwrap().to_le_bytes());
    digest.update(symbol.as_bytes());
    digest.finalize().into()
}

/// Checks the ELF64 header, both header tables, and every file-backed segment and section. Returns the SM number stored
/// in the low byte of `e_flags` for CUDA ABI 7 or the second byte for ABI 8 while ignoring accelerator flag bits. The
/// architecture encoding follows LLVM's
/// [CUDA ELF definitions](https://github.com/llvm/llvm-project/blob/main/llvm/include/llvm/BinaryFormat/ELF.h).
fn cubin_elf_architecture(bytes: &[u8]) -> Result<u32, Error> {
    const ELF64_HEADER_SIZE: usize = 64;
    const ELF_TYPE_EXECUTABLE: u16 = 2;
    const ELF_MACHINE_CUDA: u16 = 190;
    const PROGRAM_HEADER_SIZE: usize = 56;
    const SECTION_HEADER_SIZE: usize = 64;

    if bytes.len() < ELF64_HEADER_SIZE || !bytes.starts_with(b"\x7fELF\x02\x01") {
        return Err(Error::invalid_argument("CUDA cubin bytes do not start with a little-endian ELF64 header"));
    }

    if bytes[6] != 1 {
        return Err(Error::invalid_argument(format!("unsupported CUDA cubin ELF identifier version `{}`", bytes[6])));
    }

    let elf_type = u16::from_le_bytes(bytes[16..18].try_into().unwrap());
    if elf_type != ELF_TYPE_EXECUTABLE {
        return Err(Error::invalid_argument(format!(
            "CUDA cubin ELF header has `e_type` {elf_type}, expected {ELF_TYPE_EXECUTABLE} (executable)",
        )));
    }

    let machine = u16::from_le_bytes(bytes[18..20].try_into().unwrap());
    if machine != ELF_MACHINE_CUDA {
        return Err(Error::invalid_argument(format!(
            "CUDA cubin ELF header has `e_machine` {machine}, expected {ELF_MACHINE_CUDA} (NVIDIA CUDA)",
        )));
    }

    let elf_version = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
    if elf_version != 1 {
        return Err(Error::invalid_argument(format!("unsupported CUDA cubin ELF object version `{elf_version}`")));
    }

    let header_size = u16::from_le_bytes(bytes[52..54].try_into().unwrap());
    if usize::from(header_size) != ELF64_HEADER_SIZE {
        return Err(Error::invalid_argument("invalid CUDA cubin ELF64 header size"));
    }

    let flags = u32::from_le_bytes(bytes[48..52].try_into().unwrap());
    let abi_version = bytes[8];
    let architecture = match abi_version {
        7 => flags & 0xff,
        8 => (flags >> 8) & 0xff,
        version => return Err(Error::invalid_argument(format!("unsupported CUDA cubin ELF ABI version `{version}`"))),
    };

    // NVIDIA's 12.9 assembler writes `0x33` and `7` for `sm_80` and `0x41` and `8` for `sm_100`, while 13.0 writes
    // `0x41` and `8` for both. LLVM defines `ELFOSABI_CUDA_V2` as decimal `41`, and both V2 spellings use the same
    // SM field.
    let os_abi = bytes[7];
    if !matches!((abi_version, os_abi), (7, 0x33) | (8, 41 | 0x41)) {
        return Err(Error::invalid_argument(format!(
            "unsupported CUDA cubin ELF OS ABI `{os_abi:#04x}` for ABI version `{abi_version}`",
        )));
    }

    if architecture == 0 {
        return Err(Error::invalid_argument("CUDA cubin ELF header does not record a target architecture"));
    }

    if architecture < 10 {
        return Err(Error::invalid_argument(format!(
            "CUDA cubin ELF header records invalid target architecture `sm_{architecture}`",
        )));
    }

    let range = |offset: u64, length: u64, name: &str| {
        if let Some(end) = offset.checked_add(length)
            && let (Ok(offset), Ok(end)) = (usize::try_from(offset), usize::try_from(end))
            && let Some(contents) = bytes.get(offset..end)
        {
            return Ok(contents);
        }
        Err(Error::invalid_argument(format!("CUDA cubin ELF {name} exceeds the image")))
    };

    let table = |offset, count: u64, entry_size: u16, expected: usize, name: &str| {
        if count == 0 {
            return Ok(&bytes[..0]);
        }
        if offset < ELF64_HEADER_SIZE as u64 || usize::from(entry_size) != expected {
            return Err(Error::invalid_argument(format!("invalid CUDA cubin ELF {name} offset or entry size")));
        }

        let length = count
            .checked_mul(expected as u64)
            .ok_or_else(|| Error::invalid_argument(format!("CUDA cubin ELF {name} exceeds the image")))?;
        range(offset, length, name)
    };

    let program_offset = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
    let section_offset = u64::from_le_bytes(bytes[40..48].try_into().unwrap());
    let program_entry_size = u16::from_le_bytes(bytes[54..56].try_into().unwrap());
    let mut program_count = u64::from(u16::from_le_bytes(bytes[56..58].try_into().unwrap()));
    let section_entry_size = u16::from_le_bytes(bytes[58..60].try_into().unwrap());
    let mut section_count = u64::from(u16::from_le_bytes(bytes[60..62].try_into().unwrap()));

    // ELF extended numbering stores large section and program counts in section zero's `sh_size` and `sh_info`.
    if (section_count == 0 && section_offset != 0) || program_count == 0xffff {
        let section_zero = table(section_offset, 1, section_entry_size, SECTION_HEADER_SIZE, "section header table")?;
        if u32::from_le_bytes(section_zero[4..8].try_into().unwrap()) != 0 {
            return Err(Error::invalid_argument(
                "CUDA cubin ELF extended header numbering requires an `SHT_NULL` section zero",
            ));
        }

        if section_count == 0 {
            section_count = u64::from_le_bytes(section_zero[32..40].try_into().unwrap());
            if section_offset != 0 && section_count == 0 {
                return Err(Error::invalid_argument("CUDA cubin ELF extended section count must be positive"));
            }
        }

        if program_count == 0xffff {
            program_count = u64::from(u32::from_le_bytes(section_zero[44..48].try_into().unwrap()));
        }
    }

    let programs =
        table(program_offset, program_count, program_entry_size, PROGRAM_HEADER_SIZE, "program header table")?;
    for program in programs.as_chunks::<PROGRAM_HEADER_SIZE>().0 {
        // A `PT_NULL` record is unused, while other segments must satisfy `p_memsz >= p_filesz` and stay in bounds.
        if u32::from_le_bytes(program[0..4].try_into().unwrap()) != 0 {
            let size = u64::from_le_bytes(program[32..40].try_into().unwrap());
            if u64::from_le_bytes(program[40..48].try_into().unwrap()) < size {
                return Err(Error::invalid_argument(
                    "CUDA cubin ELF segment memory size is smaller than its file size",
                ));
            }

            if size != 0 {
                range(u64::from_le_bytes(program[8..16].try_into().unwrap()), size, "segment")?;
            }
        }
    }

    let sections =
        table(section_offset, section_count, section_entry_size, SECTION_HEADER_SIZE, "section header table")?;
    for section in sections.as_chunks::<SECTION_HEADER_SIZE>().0 {
        // Neither `SHT_NULL` nor `SHT_NOBITS` names file data.
        let section_type = u32::from_le_bytes(section[4..8].try_into().unwrap());
        if !matches!(section_type, 0 | 8) {
            let offset = u64::from_le_bytes(section[24..32].try_into().unwrap());
            let size = u64::from_le_bytes(section[32..40].try_into().unwrap());
            range(offset, size, "section")?;
        }
    }

    Ok(architecture)
}

/// Validates the 16-byte CUDA fatbin container header and verifies that its declared payload fits within `bytes`.
fn validate_fatbin(bytes: &[u8]) -> Result<(), Error> {
    const FATBIN_HEADER_MIN_SIZE: usize = 16;
    const FATBIN_MAGIC: u32 = 0xba55_ed50;
    const FATBIN_VERSION: u16 = 1;

    if bytes.len() < FATBIN_HEADER_MIN_SIZE {
        return Err(Error::invalid_argument("CUDA fatbin bytes are shorter than the 16-byte fatbin header"));
    }

    let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    if magic != FATBIN_MAGIC {
        return Err(Error::invalid_argument(format!(
            "CUDA fatbin header has magic `{magic:#010x}`, expected `{FATBIN_MAGIC:#010x}`",
        )));
    }

    let version = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
    if version != FATBIN_VERSION {
        return Err(Error::invalid_argument(format!("unsupported CUDA fatbin header version `{version}`")));
    }

    let header_size = u16::from_le_bytes(bytes[6..8].try_into().unwrap());
    if usize::from(header_size) < FATBIN_HEADER_MIN_SIZE || !header_size.is_multiple_of(8) {
        return Err(Error::invalid_argument(format!("invalid CUDA fatbin header size `{header_size}`")));
    }

    let fat_size = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    if fat_size == 0 {
        return Err(Error::invalid_argument("CUDA fatbin payload must not be empty"));
    }

    let total_size = u64::from(header_size)
        .checked_add(fat_size)
        .and_then(|size| usize::try_from(size).ok())
        .ok_or_else(|| Error::invalid_argument("CUDA fatbin payload exceeds the image"))?;
    if total_size > bytes.len() {
        return Err(Error::invalid_argument("CUDA fatbin payload exceeds the image"));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use pretty_assertions::assert_eq;

    #[cfg(any(feature = "cutile", feature = "xla"))]
    use ryft_core::{ArrayType, ReferenceRead, ReferenceWrite};
    #[cfg(any(feature = "cutile", feature = "xla"))]
    use ryft_kernels::{Grid, KernelCallOperation, KernelDefinition, KernelParameter};

    use crate::tests::{test_artifact, test_artifact_with_bytes, test_cubin, test_fatbin, test_resources};

    use super::*;

    /// Builds a valid artifact with an empty parameter list for image and target validation.
    fn test_image(format: CudaArtifactFormat, bytes: Vec<u8>, target: &str) -> Result<CudaKernelArtifact, Error> {
        CudaKernelArtifact::new(
            format,
            bytes,
            "kernel",
            target,
            CudaKernelLaunchDimensions::new([1, 1, 1], [1, 1, 1], 0).unwrap(),
            CudaKernelAbi::new("test", 1, Vec::new()).unwrap(),
        )
    }

    /// Builds a minimal PTX metadata fixture without invoking the CUDA parser.
    fn test_ptx_artifact(target: &str) -> CudaKernelArtifact {
        test_image(CudaArtifactFormat::Ptx, b".version 8.0".to_vec(), target).unwrap()
    }

    #[test]
    fn test_cuda_artifact_format_display_equality_and_hash() {
        for (format, expected) in [
            (CudaArtifactFormat::Cubin, "cubin"),
            (CudaArtifactFormat::Ptx, "ptx"),
            (CudaArtifactFormat::Fatbin, "fatbin"),
        ] {
            assert_eq!(format.to_string(), expected);
        }

        let format = CudaArtifactFormat::Cubin;
        assert_eq!(format!("{format:?}"), "Cubin");
        let formats = HashMap::from([(format, "cubin")]);
        assert_eq!(format, CudaArtifactFormat::Cubin);
        assert_ne!(format, CudaArtifactFormat::Ptx);
        assert_ne!(format, CudaArtifactFormat::Fatbin);
        assert_eq!(formats.get(&CudaArtifactFormat::Cubin), Some(&"cubin"));
        assert_eq!(formats.get(&CudaArtifactFormat::Ptx), None);
    }

    #[test]
    fn test_cuda_compute_capability_new() {
        let capability = CudaComputeCapability::new(12, 1).unwrap();
        assert_eq!(capability, CudaComputeCapability { major: 12, minor: 1 });
    }

    #[test]
    fn test_cuda_compute_capability_new_invalid() {
        assert!(matches!(
            CudaComputeCapability::new(0, 0),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA compute capability major revision must be positive",
        ));
        assert!(matches!(
            CudaComputeCapability::new(9, 10),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA compute capability minor revision `10` must be less than 10",
        ));
    }

    #[test]
    fn test_cuda_compute_capability_major() {
        assert_eq!(CudaComputeCapability::new(12, 1).unwrap().major(), 12);
    }

    #[test]
    fn test_cuda_compute_capability_minor() {
        assert_eq!(CudaComputeCapability::new(12, 1).unwrap().minor(), 1);
    }

    #[test]
    fn test_cuda_compute_capability_architecture() {
        assert_eq!(CudaComputeCapability::new(9, 0).unwrap().architecture(), "sm_90");
        assert_eq!(CudaComputeCapability::new(12, 1).unwrap().architecture(), "sm_121");
    }

    #[test]
    fn test_cuda_compute_capability_number() {
        assert_eq!(CudaComputeCapability::new(12, 1).unwrap().number(), 121);
    }

    #[test]
    fn test_cuda_compute_capability_display_and_debug() {
        let capability = CudaComputeCapability::new(12, 1).unwrap();
        assert_eq!(capability.to_string(), "12.1");
        assert_eq!(format!("{capability:?}"), "CudaComputeCapability { major: 12, minor: 1 }");
    }

    #[test]
    fn test_cuda_compute_capability_from_str() {
        assert_eq!("9.0".parse::<CudaComputeCapability>(), Ok(CudaComputeCapability::new(9, 0).unwrap()));
        assert_eq!("12.1".parse::<CudaComputeCapability>(), Ok(CudaComputeCapability::new(12, 1).unwrap()));
    }

    #[test]
    fn test_cuda_compute_capability_from_str_invalid() {
        let invalid = ["", "90", "9.", ".0", "9.0.0", " 9.0", "9.0 ", "+9.0", "9.+0", "-9.0", "09.0", "9.00", "sm_90"];
        for value in invalid {
            assert!(matches!(
                value.parse::<CudaComputeCapability>(),
                Err(Error::InvalidArgument { message, .. })
                    if message == format!("invalid CUDA compute capability `{value}`; expected `<major>.<minor>`"),
            ));
        }

        assert!(matches!(
            "0.0".parse::<CudaComputeCapability>(),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA compute capability major revision must be positive",
        ));
        assert!(matches!(
            "9.10".parse::<CudaComputeCapability>(),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA compute capability minor revision `10` must be less than 10",
        ));
    }

    #[test]
    fn test_cuda_compute_capability_equality_ordering_and_hash() {
        let hopper = CudaComputeCapability::new(9, 0).unwrap();
        let blackwell = CudaComputeCapability::new(10, 0).unwrap();
        assert_eq!(hopper, hopper);
        assert_ne!(hopper, blackwell);
        assert!(hopper < blackwell);
        let capabilities = HashMap::from([(hopper, "hopper")]);
        assert_eq!(capabilities.get(&"9.0".parse::<CudaComputeCapability>().unwrap()), Some(&"hopper"));
        assert_eq!(capabilities.get(&blackwell), None);
    }

    #[test]
    fn test_cuda_scalar_type_display_equality_and_hash() {
        for (scalar, expected) in [
            (CudaScalarType::Bool, "bool"),
            (CudaScalarType::I8, "i8"),
            (CudaScalarType::I16, "i16"),
            (CudaScalarType::I32, "i32"),
            (CudaScalarType::I64, "i64"),
            (CudaScalarType::U8, "u8"),
            (CudaScalarType::U16, "u16"),
            (CudaScalarType::U32, "u32"),
            (CudaScalarType::U64, "u64"),
            (CudaScalarType::F4E2M1FN, "f4e2m1fn"),
            (CudaScalarType::F6E2M3FN, "f6e2m3fn"),
            (CudaScalarType::F6E3M2FN, "f6e3m2fn"),
            (CudaScalarType::F8E3M4, "f8e3m4"),
            (CudaScalarType::F8E4M3, "f8e4m3"),
            (CudaScalarType::F8E4M3FN, "f8e4m3fn"),
            (CudaScalarType::F8E4M3FNUZ, "f8e4m3fnuz"),
            (CudaScalarType::F8E4M3B11FNUZ, "f8e4m3b11fnuz"),
            (CudaScalarType::F8E5M2, "f8e5m2"),
            (CudaScalarType::F8E5M2FNUZ, "f8e5m2fnuz"),
            (CudaScalarType::F8E5M3FNU, "f8e5m3fnu"),
            (CudaScalarType::F8E8M0FNU, "f8e8m0fnu"),
            (CudaScalarType::BF16, "bf16"),
            (CudaScalarType::F16, "f16"),
            (CudaScalarType::F32, "f32"),
            (CudaScalarType::F64, "f64"),
        ] {
            assert_eq!(scalar.to_string(), expected);
        }

        let scalar = CudaScalarType::F8E4M3FN;
        assert_eq!(format!("{scalar:?}"), "F8E4M3FN");
        let scalars = HashMap::from([(scalar, 8)]);
        assert_eq!(scalar, CudaScalarType::F8E4M3FN);
        assert_ne!(scalar, CudaScalarType::F8E5M3FNU);
        assert_eq!(scalars.get(&CudaScalarType::F8E4M3FN), Some(&8));
        assert_eq!(scalars.get(&CudaScalarType::F8E5M3FNU), None);
    }

    #[cfg(any(feature = "cutile", feature = "xla"))]
    #[test]
    fn test_cuda_scalar_type_try_from_data_type() {
        for (data_type, expected) in [
            (DataType::Boolean, CudaScalarType::Bool),
            (DataType::I8, CudaScalarType::I8),
            (DataType::I16, CudaScalarType::I16),
            (DataType::I32, CudaScalarType::I32),
            (DataType::I64, CudaScalarType::I64),
            (DataType::U8, CudaScalarType::U8),
            (DataType::U16, CudaScalarType::U16),
            (DataType::U32, CudaScalarType::U32),
            (DataType::U64, CudaScalarType::U64),
            (DataType::F4E2M1FN, CudaScalarType::F4E2M1FN),
            (DataType::F6E2M3FN, CudaScalarType::F6E2M3FN),
            (DataType::F6E3M2FN, CudaScalarType::F6E3M2FN),
            (DataType::F8E3M4, CudaScalarType::F8E3M4),
            (DataType::F8E4M3, CudaScalarType::F8E4M3),
            (DataType::F8E4M3FN, CudaScalarType::F8E4M3FN),
            (DataType::F8E4M3FNUZ, CudaScalarType::F8E4M3FNUZ),
            (DataType::F8E4M3B11FNUZ, CudaScalarType::F8E4M3B11FNUZ),
            (DataType::F8E5M2, CudaScalarType::F8E5M2),
            (DataType::F8E5M2FNUZ, CudaScalarType::F8E5M2FNUZ),
            (DataType::F8E5M3FNU, CudaScalarType::F8E5M3FNU),
            (DataType::F8E8M0FNU, CudaScalarType::F8E8M0FNU),
            (DataType::BF16, CudaScalarType::BF16),
            (DataType::F16, CudaScalarType::F16),
            (DataType::F32, CudaScalarType::F32),
            (DataType::F64, CudaScalarType::F64),
        ] {
            assert_eq!(CudaScalarType::try_from(data_type), Ok(expected));
        }

        for unsupported in [
            DataType::Token,
            DataType::Zero,
            DataType::I1,
            DataType::I2,
            DataType::I4,
            DataType::U1,
            DataType::U2,
            DataType::U4,
            DataType::C64,
            DataType::C128,
        ] {
            assert!(matches!(
                CudaScalarType::try_from(unsupported),
                Err(Error::InvalidArgument { message, .. })
                    if message
                        == format!("data type `{unsupported}` is not supported as a CUDA kernel scalar parameter"),
            ));
        }
    }

    #[test]
    fn test_cuda_kernel_parameter_type_display_equality_and_hash() {
        assert_eq!(CudaKernelParameterType::DevicePointer.to_string(), "device_pointer");
        assert_eq!(CudaKernelParameterType::Scalar(CudaScalarType::Bool).to_string(), "bool");
        assert_eq!(CudaKernelParameterType::TensorMap.to_string(), "tensor_map");
        let parameter = CudaKernelParameterType::Scalar(CudaScalarType::U64);
        assert_eq!(format!("{parameter:?}"), "Scalar(U64)");
        let parameters = HashMap::from([(parameter, 64)]);
        assert_eq!(parameter, CudaKernelParameterType::Scalar(CudaScalarType::U64));
        assert_ne!(parameter, CudaKernelParameterType::DevicePointer);
        assert_eq!(parameters.get(&CudaKernelParameterType::Scalar(CudaScalarType::U64)), Some(&64));
        assert_eq!(parameters.get(&CudaKernelParameterType::DevicePointer), None);
    }

    #[cfg(any(feature = "cutile", feature = "xla"))]
    #[test]
    fn test_cuda_kernel_parameter_binding_type() {
        assert_eq!(CudaKernelParameterBinding::Array(1).r#type(), CudaKernelParameterType::DevicePointer);
        assert_eq!(
            CudaKernelParameterBinding::from(-1i32).r#type(),
            CudaKernelParameterType::Scalar(CudaScalarType::I32),
        );
        assert_eq!(
            CudaKernelParameterBinding::from(CudaScalarValue::Bool(true)).r#type(),
            CudaKernelParameterType::Scalar(CudaScalarType::Bool),
        );

        let layout = CudaTensorMapLayout::new(CudaScalarType::F32, [4], [], [4]);
        assert_eq!(
            CudaKernelParameterBinding::TensorMap { array: 1, layout }.r#type(),
            CudaKernelParameterType::TensorMap,
        );
    }

    #[cfg(any(feature = "cutile", feature = "xla"))]
    #[test]
    fn test_cuda_kernel_parameter_binding_from() {
        assert_eq!(
            CudaKernelParameterBinding::from(-7i32),
            CudaKernelParameterBinding::Scalar(CudaScalarValue::I32(-7)),
        );
        assert_eq!(
            CudaKernelParameterBinding::from(true),
            CudaKernelParameterBinding::Scalar(CudaScalarValue::Bool(true)),
        );
        assert_eq!(
            CudaKernelParameterBinding::from(2.5f64),
            CudaKernelParameterBinding::Scalar(CudaScalarValue::F64(2.5)),
        );
    }

    #[cfg(any(feature = "cutile", feature = "xla"))]
    #[test]
    fn test_cuda_kernel_parameter_binding_equality_and_hash() {
        let binding = CudaKernelParameterBinding::Array(0);
        assert_eq!(format!("{binding:?}"), "Array(0)");
        let nan_binding = CudaKernelParameterBinding::from(f32::from_bits(0x7fc0_1234));
        let bindings = HashMap::from([(binding.clone(), "array"), (nan_binding.clone(), "nan")]);
        assert_eq!(binding, CudaKernelParameterBinding::Array(0));
        assert_ne!(binding, CudaKernelParameterBinding::Array(1));
        assert_ne!(binding, CudaKernelParameterBinding::from(0i32));
        assert_eq!(nan_binding, nan_binding);
        assert_eq!(bindings.get(&CudaKernelParameterBinding::Array(0)), Some(&"array"));
        assert_eq!(bindings.get(&nan_binding), Some(&"nan"));
    }

    #[cfg(any(feature = "cutile", feature = "xla"))]
    #[test]
    fn test_cuda_kernel_parameter_binding_serde() {
        let nan_binding = CudaKernelParameterBinding::from(f32::from_bits(0x7fc0_1234));
        let encoded = serde_json::to_string(&nan_binding).unwrap();
        assert_eq!(encoded, r#"{"Scalar":{"F32":2143294004}}"#);
        assert_eq!(serde_json::from_str::<CudaKernelParameterBinding>(&encoded).unwrap(), nan_binding);

        let invalid = serde_json::json!({"Scalar": {"F4E2M1FN": 16}});
        assert_eq!(
            serde_json::from_value::<CudaKernelParameterBinding>(invalid).unwrap_err().to_string(),
            "CUDA `f4e2m1fn` scalar storage byte `0x10` has non-zero upper padding bits",
        );

        let layout = CudaTensorMapLayout::new(CudaScalarType::F32, [8], [], [4]);
        let map_binding = CudaKernelParameterBinding::TensorMap { array: 1, layout };
        let mut encoded = serde_json::to_value(&map_binding).unwrap();
        assert_eq!(serde_json::from_value::<CudaKernelParameterBinding>(encoded.clone()).unwrap(), map_binding);
        encoded["TensorMap"]["address"] = 16.into();
        assert_eq!(
            serde_json::from_value::<CudaKernelParameterBinding>(encoded).unwrap_err().to_string(),
            "unknown field `address`, expected `array` or `layout`",
        );
    }

    #[test]
    fn test_cuda_kernel_launch_dimensions_new() {
        assert_eq!(
            CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 128),
            Ok(CudaKernelLaunchDimensions { grid: [1, 2, 3], block: [4, 5, 6], dynamic_shared_memory_bytes: 128 }),
        );
        assert!(matches!(
            CudaKernelLaunchDimensions::new([0, 1, 1], [1, 1, 1], 0),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA grid dimensions must be non-zero",
        ));
        assert!(matches!(
            CudaKernelLaunchDimensions::new([1, 1, 1], [1, 0, 1], 0),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA thread block dimensions must be non-zero",
        ));
    }

    #[test]
    fn test_cuda_kernel_launch_dimensions_from_1d() {
        assert_eq!(
            CudaKernelLaunchDimensions::from_1d(8, 64),
            Ok(CudaKernelLaunchDimensions { grid: [8, 1, 1], block: [64, 1, 1], dynamic_shared_memory_bytes: 0 }),
        );
        assert!(matches!(
            CudaKernelLaunchDimensions::from_1d(0, 64),
            Err(Error::InvalidArgument { message, .. }) if message == "CUDA grid dimensions must be non-zero",
        ));
        assert!(matches!(
            CudaKernelLaunchDimensions::from_1d(8, 0),
            Err(Error::InvalidArgument { message, .. }) if message == "CUDA thread block dimensions must be non-zero",
        ));
    }

    #[test]
    fn test_cuda_kernel_launch_dimensions_from_2d() {
        assert_eq!(
            CudaKernelLaunchDimensions::from_2d([4, 8], [16, 8]),
            Ok(CudaKernelLaunchDimensions { grid: [4, 8, 1], block: [16, 8, 1], dynamic_shared_memory_bytes: 0 }),
        );
        assert!(matches!(
            CudaKernelLaunchDimensions::from_2d([4, 0], [16, 8]),
            Err(Error::InvalidArgument { message, .. }) if message == "CUDA grid dimensions must be non-zero",
        ));
        assert!(matches!(
            CudaKernelLaunchDimensions::from_2d([4, 8], [0, 8]),
            Err(Error::InvalidArgument { message, .. }) if message == "CUDA thread block dimensions must be non-zero",
        ));
    }

    #[test]
    fn test_cuda_kernel_launch_dimensions_from_3d() {
        assert_eq!(
            CudaKernelLaunchDimensions::from_3d([2, 3, 4], [8, 4, 2]),
            Ok(CudaKernelLaunchDimensions { grid: [2, 3, 4], block: [8, 4, 2], dynamic_shared_memory_bytes: 0 }),
        );
        assert!(matches!(
            CudaKernelLaunchDimensions::from_3d([2, 3, 0], [8, 4, 2]),
            Err(Error::InvalidArgument { message, .. }) if message == "CUDA grid dimensions must be non-zero",
        ));
    }

    #[test]
    fn test_cuda_kernel_launch_dimensions_with_grid() {
        let dimensions = CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 128).unwrap();
        assert_eq!(
            dimensions.with_grid([7, 8, 9]),
            Ok(CudaKernelLaunchDimensions { grid: [7, 8, 9], block: [4, 5, 6], dynamic_shared_memory_bytes: 128 }),
        );

        assert!(matches!(
            dimensions.with_grid([7, 0, 9]),
            Err(Error::InvalidArgument { message, .. }) if message == "CUDA grid dimensions must be non-zero",
        ));
    }

    #[test]
    fn test_cuda_kernel_launch_dimensions_with_block() {
        let dimensions = CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 128).unwrap();
        assert_eq!(
            dimensions.with_block([8, 8, 2]),
            Ok(CudaKernelLaunchDimensions { grid: [1, 2, 3], block: [8, 8, 2], dynamic_shared_memory_bytes: 128 }),
        );
        assert!(matches!(
            dimensions.with_block([0, 8, 2]),
            Err(Error::InvalidArgument { message, .. }) if message == "CUDA thread block dimensions must be non-zero",
        ));
    }

    #[test]
    fn test_cuda_kernel_launch_dimensions_with_dynamic_shared_memory_bytes() {
        let dimensions = CudaKernelLaunchDimensions::from_1d(4, 32).unwrap().with_dynamic_shared_memory_bytes(4096);
        assert_eq!(
            dimensions,
            CudaKernelLaunchDimensions { grid: [4, 1, 1], block: [32, 1, 1], dynamic_shared_memory_bytes: 4096 },
        );
    }

    #[test]
    fn test_cuda_kernel_launch_dimensions_grid() {
        assert_eq!(CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 128).unwrap().grid(), [1, 2, 3]);
    }

    #[test]
    fn test_cuda_kernel_launch_dimensions_block() {
        assert_eq!(CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 128).unwrap().block(), [4, 5, 6]);
    }

    #[test]
    fn test_cuda_kernel_launch_dimensions_dynamic_shared_memory_bytes() {
        assert_eq!(
            CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 128).unwrap().dynamic_shared_memory_bytes(),
            128,
        );
    }

    #[test]
    fn test_cuda_kernel_launch_dimensions_equality_hash_and_debug() {
        let dimensions = CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 128).unwrap();
        let other = CudaKernelLaunchDimensions::new([2, 2, 3], [4, 5, 6], 128).unwrap();
        assert_eq!(dimensions, dimensions);
        assert_ne!(dimensions, other);
        assert_eq!(HashMap::from([(dimensions, 7)]).get(&dimensions), Some(&7));
        assert_eq!(
            format!("{dimensions:?}"),
            "CudaKernelLaunchDimensions { grid: [1, 2, 3], block: [4, 5, 6], dynamic_shared_memory_bytes: 128 }",
        );
    }

    #[test]
    fn test_cuda_kernel_abi_new() {
        assert_eq!(
            CudaKernelAbi::new("test", 1, Vec::new()),
            Ok(CudaKernelAbi { schema: "test".into(), version: 1, parameters: Box::new([]) }),
        );

        for schema in ["", " \t"] {
            assert!(matches!(
                CudaKernelAbi::new(schema, 1, Vec::new()),
                Err(Error::InvalidArgument { message, .. })
                    if message == "CUDA kernel ABI schema must not be empty",
            ));
        }
    }

    #[test]
    fn test_cuda_kernel_abi_schema() {
        let abi = CudaKernelAbi::new("test", 7, vec![CudaKernelParameterType::DevicePointer]).unwrap();
        assert_eq!(abi.schema(), "test");
    }

    #[test]
    fn test_cuda_kernel_abi_version() {
        let abi = CudaKernelAbi::new("test", 7, vec![CudaKernelParameterType::DevicePointer]).unwrap();
        assert_eq!(abi.version(), 7);
    }

    #[test]
    fn test_cuda_kernel_abi_parameters() {
        let abi = CudaKernelAbi::new("test", 7, vec![CudaKernelParameterType::DevicePointer]).unwrap();
        assert_eq!(abi.parameters(), &[CudaKernelParameterType::DevicePointer]);
    }

    #[test]
    fn test_cuda_kernel_abi_equality_hash_and_debug() {
        let abi = CudaKernelAbi::new("test", 1, Vec::new()).unwrap();
        assert_eq!(abi, abi.clone());
        assert_ne!(abi, CudaKernelAbi::new("test", 2, Vec::new()).unwrap());
        assert_eq!(HashMap::from([(abi.clone(), 7)]).get(&abi), Some(&7));
        assert_eq!(format!("{abi:?}"), "CudaKernelAbi { schema: \"test\", version: 1, parameters: [] }");
    }

    #[test]
    fn test_cuda_kernel_artifact_new() {
        let artifact = test_artifact(Vec::new());
        assert!(Arc::ptr_eq(&artifact.payload, &artifact.clone().payload));

        let fatbin = test_image(CudaArtifactFormat::Fatbin, test_fatbin(&[1, 2, 3, 4, 5, 6, 7, 8]), "sm_90").unwrap();
        assert_eq!(fatbin.format(), CudaArtifactFormat::Fatbin);
        assert_eq!(fatbin.cubin_architecture(), None);
    }

    #[test]
    fn test_cuda_kernel_artifact_new_invalid_metadata() {
        let dimensions = CudaKernelLaunchDimensions::new([1, 1, 1], [1, 1, 1], 0).unwrap();
        for (format, bytes, symbol, target, expected) in [
            (CudaArtifactFormat::Cubin, Vec::new(), "kernel", "sm_100", "CUDA kernel artifact bytes must not be empty"),
            (
                CudaArtifactFormat::Fatbin,
                Vec::new(),
                "kernel",
                "sm_100",
                "CUDA kernel artifact bytes must not be empty",
            ),
            (
                CudaArtifactFormat::Ptx,
                b"a\0b".to_vec(),
                "kernel",
                "sm_100",
                "CUDA PTX must not contain an interior NUL byte",
            ),
            (CudaArtifactFormat::Cubin, test_cubin(100, &[]), "", "sm_100", "CUDA kernel symbol must not be empty"),
            (
                CudaArtifactFormat::Cubin,
                test_cubin(100, &[]),
                " \t\n",
                "sm_100",
                "CUDA kernel symbol must not be empty",
            ),
            (
                CudaArtifactFormat::Cubin,
                test_cubin(100, &[]),
                " kernel",
                "sm_100",
                "CUDA kernel symbol must not have leading or trailing whitespace",
            ),
            (
                CudaArtifactFormat::Cubin,
                test_cubin(100, &[]),
                "a\0b",
                "sm_100",
                "CUDA kernel symbol must not contain a NUL byte",
            ),
            (
                CudaArtifactFormat::Cubin,
                test_cubin(100, &[]),
                "kernel",
                " ",
                "CUDA target architecture must not be empty",
            ),
            (
                CudaArtifactFormat::Cubin,
                test_cubin(100, &[]),
                "kernel",
                " sm_90a ",
                "CUDA target architecture must not have leading or trailing whitespace",
            ),
        ] {
            assert!(matches!(
                CudaKernelArtifact::new(
                    format,
                    bytes,
                    symbol,
                    target,
                    dimensions,
                    CudaKernelAbi::new("test", 1, Vec::new()).unwrap(),
                ),
                Err(Error::InvalidArgument { message, .. })
                    if message == expected,
            ));
        }
    }

    #[test]
    fn test_cuda_kernel_artifact_new_ptx_terminator() {
        let plain = test_image(CudaArtifactFormat::Ptx, b"ret;".to_vec(), "compute_80").unwrap();
        let terminated = test_image(CudaArtifactFormat::Ptx, b"ret;\0".to_vec(), "compute_80").unwrap();
        assert_eq!(plain.bytes(), b"ret;");
        assert_eq!(terminated.bytes(), b"ret;\0");
        assert_eq!(plain.image(), b"ret;");
        assert_eq!(terminated.image(), b"ret;");
        assert_eq!(plain.content_address(), terminated.content_address());
        assert_eq!(plain, terminated);
        assert_eq!(HashMap::from([(plain, 7)]).get(&terminated), Some(&7));

        assert!(matches!(
            test_image(CudaArtifactFormat::Ptx, b"ret;\0\0".to_vec(), "compute_80"),
            Err(Error::InvalidArgument { message, .. }) if message == "CUDA PTX must not contain an interior NUL byte",
        ));
        assert!(matches!(
            test_image(CudaArtifactFormat::Ptx, vec![0], "compute_80"),
            Err(Error::InvalidArgument { message, .. }) if message == "CUDA kernel artifact bytes must not be empty",
        ));
    }

    #[test]
    fn test_cuda_kernel_artifact_new_invalid_cubin() {
        assert!(matches!(
            test_image(CudaArtifactFormat::Cubin, b"malformed".to_vec(), "sm_100"),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin bytes do not start with a little-endian ELF64 header",
        ));

        let mut big_endian = test_cubin(100, &[]);
        big_endian[5] = 2;
        assert!(matches!(
            test_image(CudaArtifactFormat::Cubin, big_endian, "sm_100"),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin bytes do not start with a little-endian ELF64 header",
        ));

        let mut x86_64 = test_cubin(100, &[]);
        x86_64[18..20].copy_from_slice(&62u16.to_le_bytes());
        assert!(matches!(
            test_image(CudaArtifactFormat::Cubin, x86_64, "sm_100"),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin ELF header has `e_machine` 62, expected 190 (NVIDIA CUDA)",
        ));

        for target in ["compute_100", "compute_"] {
            assert!(matches!(
                test_image(CudaArtifactFormat::Cubin, test_cubin(100, &[]), target),
                Err(Error::InvalidArgument { message, .. })
                    if message == format!(
                        "CUDA cubin target architecture `{target}` must name a real `sm_<N>` target, \
                         not a virtual `compute_<N>` target",
                    ),
            ));
        }

        for mismatched in ["sm_90", "sm_90a", "sm_120f"] {
            assert!(matches!(
                test_image(CudaArtifactFormat::Cubin, test_cubin(100, &[]), mismatched),
                Err(Error::InvalidArgument { message, .. })
                    if message == format!(
                        "CUDA cubin ELF header targets `sm_100`, but the artifact records target \
                         architecture `{mismatched}`",
                    ),
            ));
        }
    }

    #[test]
    fn test_cuda_kernel_artifact_new_invalid_fatbin() {
        assert!(matches!(
            test_image(CudaArtifactFormat::Fatbin, vec![1; 15], "sm_90"),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA fatbin bytes are shorter than the 16-byte fatbin header",
        ));

        let mut bad_magic = test_fatbin(&[1; 8]);
        bad_magic[0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        assert!(matches!(
            test_image(CudaArtifactFormat::Fatbin, bad_magic, "sm_90"),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA fatbin header has magic `0x12345678`, expected `0xba55ed50`",
        ));
    }

    #[test]
    fn test_cuda_kernel_artifact_with_launch_dimensions() {
        let artifact = test_artifact(Vec::new());
        let same_shared_memory = CudaKernelLaunchDimensions::new([8, 1, 1], [32, 1, 1], 128).unwrap();
        let grid_variant = artifact.with_launch_dimensions(same_shared_memory);
        assert_eq!(grid_variant.launch_dimensions(), same_shared_memory);
        assert_eq!(artifact.launch_dimensions().grid(), [1, 2, 3]);
        assert!(Arc::ptr_eq(&artifact.payload, &grid_variant.payload));
        assert_eq!(artifact.content_address(), grid_variant.content_address());

        let larger_shared_memory = CudaKernelLaunchDimensions::new([8, 1, 1], [32, 1, 1], 65_536).unwrap();
        let shared_memory_variant = artifact.with_launch_dimensions(larger_shared_memory);
        assert_eq!(shared_memory_variant.launch_dimensions(), larger_shared_memory);
        assert!(Arc::ptr_eq(&artifact.payload, &shared_memory_variant.payload));
        assert_ne!(artifact.content_address(), shared_memory_variant.content_address());
    }

    #[test]
    fn test_cuda_kernel_artifact_with_pointer_alignment() {
        let artifact = test_artifact(Vec::new());
        let aligned = artifact.clone().with_pointer_alignment(16).unwrap();
        assert_eq!(aligned.pointer_alignment(), 16);
        assert_eq!(aligned.with_launch_dimensions(artifact.launch_dimensions()), aligned);
        assert_ne!(aligned, artifact);
        assert_eq!(aligned.content_address(), artifact.content_address());
        for alignment in [0, 12] {
            assert!(matches!(
                artifact.clone().with_pointer_alignment(alignment),
                Err(Error::InvalidArgument { message, .. })
                    if message == format!("CUDA pointer alignment must be a power of two, got {alignment}"),
            ));
        }
    }

    #[test]
    fn test_cuda_kernel_artifact_with_cluster() {
        let artifact = test_artifact(Vec::new());
        let clustered = artifact.clone().with_cluster([2, 1, 1]).unwrap();
        assert_eq!(clustered.cluster(), Some([2, 1, 1]));
        assert_eq!(clustered.with_launch_dimensions(artifact.launch_dimensions()), clustered);
        assert_ne!(clustered, artifact);
        assert_eq!(clustered.content_address(), artifact.content_address());
        assert!(matches!(
            artifact.with_cluster([2, 0, 1]),
            Err(Error::InvalidArgument { message, .. }) if message == "CUDA cluster dimensions must be non-zero",
        ));
    }

    #[test]
    fn test_cuda_kernel_artifact_format() {
        assert_eq!(test_artifact(Vec::new()).format(), CudaArtifactFormat::Cubin);
    }

    #[test]
    fn test_cuda_kernel_artifact_bytes() {
        assert_eq!(test_artifact(Vec::new()).bytes(), test_cubin(100, &[1, 2, 3]));
    }

    #[test]
    fn test_cuda_kernel_artifact_image() {
        let cubin = test_cubin(100, &[0]);
        assert_eq!(test_image(CudaArtifactFormat::Cubin, cubin.clone(), "sm_100").unwrap().image(), cubin);
        let fatbin = test_fatbin(&[0; 8]);
        assert_eq!(test_image(CudaArtifactFormat::Fatbin, fatbin.clone(), "sm_100").unwrap().image(), fatbin);
    }

    #[test]
    fn test_cuda_kernel_artifact_symbol() {
        assert_eq!(test_artifact(Vec::new()).symbol(), "test_kernel");
    }

    #[test]
    fn test_cuda_kernel_artifact_target_architecture() {
        assert_eq!(test_artifact(Vec::new()).target_architecture(), "sm_100");
    }

    #[test]
    fn test_cuda_kernel_artifact_cubin_architecture() {
        // ELF ABI 7 stores the SM number in the low byte of `e_flags` and ABI 8 stores it in the second byte.
        // Accelerator flags and feature suffixes do not change the decoded SM number.
        assert_eq!(
            test_image(CudaArtifactFormat::Cubin, test_cubin(90, &[]), "sm_90").unwrap().cubin_architecture(),
            Some(90),
        );

        let mut abi_8 = test_cubin(90, &[]);
        abi_8[7] = 0x41;
        abi_8[8] = 8;
        abi_8[48..52].copy_from_slice(&(0x0000_6400u32 | 0x8).to_le_bytes());
        assert_eq!(test_image(CudaArtifactFormat::Cubin, abi_8, "sm_100a").unwrap().cubin_architecture(), Some(100));

        let mut accelerated_hopper = test_cubin(90, &[]);
        accelerated_hopper[48..52].copy_from_slice(&(0x5au32 | 0x800).to_le_bytes());
        assert_eq!(
            test_image(CudaArtifactFormat::Cubin, accelerated_hopper, "sm_90a").unwrap().cubin_architecture(),
            Some(90),
        );

        assert_eq!(test_ptx_artifact("compute_90").cubin_architecture(), None);
        assert_eq!(
            test_image(CudaArtifactFormat::Fatbin, test_fatbin(&[1; 8]), "sm_90").unwrap().cubin_architecture(),
            None,
        );
        assert_eq!(
            test_image(CudaArtifactFormat::Cubin, test_cubin(90, &[]), "hopper").unwrap().cubin_architecture(),
            Some(90),
        );
    }

    #[test]
    fn test_cuda_kernel_artifact_launch_dimensions() {
        assert_eq!(
            test_artifact(Vec::new()).launch_dimensions(),
            CudaKernelLaunchDimensions::new([1, 2, 3], [4, 5, 6], 128).unwrap(),
        );
    }

    #[test]
    fn test_cuda_kernel_artifact_pointer_alignment() {
        assert_eq!(test_artifact(Vec::new()).pointer_alignment(), 1);
    }

    #[test]
    fn test_cuda_kernel_artifact_cluster() {
        assert_eq!(test_artifact(Vec::new()).cluster(), None);
    }

    #[test]
    fn test_cuda_kernel_artifact_abi() {
        assert_eq!(
            test_artifact(vec![CudaKernelParameterType::DevicePointer]).abi(),
            &CudaKernelAbi::new("ryft.test", 1, vec![CudaKernelParameterType::DevicePointer]).unwrap(),
        );
    }

    #[test]
    fn test_cuda_kernel_artifact_validate_device_compatibility() {
        let cubin = test_artifact(Vec::new());

        assert_eq!(cubin.validate_device_compatibility(0, CudaComputeCapability::new(10, 0).unwrap()), Ok(()));
        assert_eq!(cubin.validate_device_compatibility(0, CudaComputeCapability::new(10, 3).unwrap()), Ok(()));
        assert!(matches!(
            cubin.validate_device_compatibility(1, CudaComputeCapability::new(9, 0).unwrap()),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin targets `sm_100`, but CUDA device 1 has compute capability 9.0",
        ));
        assert!(matches!(
            cubin.validate_device_compatibility(0, CudaComputeCapability::new(12, 0).unwrap()),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin targets `sm_100`, but CUDA device 0 has compute capability 12.0",
        ));

        let newer_minor = test_image(CudaArtifactFormat::Cubin, test_cubin(86, &[]), "sm_86").unwrap();
        assert!(matches!(
            newer_minor.validate_device_compatibility(0, CudaComputeCapability::new(8, 0).unwrap()),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin targets `sm_86`, but CUDA device 0 has compute capability 8.0",
        ));
    }

    #[test]
    fn test_cuda_kernel_artifact_validate_device_compatibility_ptx_and_fatbin() {
        let matching = CudaComputeCapability::new(9, 0).unwrap();
        let newer = CudaComputeCapability::new(10, 0).unwrap();
        let older = CudaComputeCapability::new(8, 9).unwrap();
        let ptx = test_ptx_artifact("compute_90");

        assert_eq!(ptx.validate_device_compatibility(0, matching), Ok(()));
        assert_eq!(ptx.validate_device_compatibility(0, newer), Ok(()));
        assert!(matches!(
            ptx.validate_device_compatibility(2, older),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA PTX targets `compute_90`, but CUDA device 2 has compute capability 8.9",
        ));

        assert_eq!(test_ptx_artifact("sm_90").validate_device_compatibility(0, newer), Ok(()));

        let fatbin = test_image(CudaArtifactFormat::Fatbin, test_fatbin(&[1; 8]), "sm_90").unwrap();
        assert_eq!(fatbin.validate_device_compatibility(0, matching), Ok(()));
        assert_eq!(fatbin.validate_device_compatibility(0, newer), Ok(()));
        assert!(matches!(
            fatbin.validate_device_compatibility(0, older),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA fatbin targets `sm_90`, but CUDA device 0 has compute capability 8.9",
        ));
    }

    #[test]
    fn test_cuda_kernel_artifact_validate_device_compatibility_accelerated() {
        let matching = CudaComputeCapability::new(9, 0).unwrap();
        let newer_major = CudaComputeCapability::new(10, 0).unwrap();
        let cubin = test_image(CudaArtifactFormat::Cubin, test_cubin(90, &[]), "sm_90a").unwrap();

        assert_eq!(cubin.validate_device_compatibility(0, matching), Ok(()));
        assert!(matches!(
            cubin.validate_device_compatibility(0, CudaComputeCapability::new(9, 2).unwrap()),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin targets `sm_90a`, but CUDA device 0 has compute capability 9.2",
        ));
        assert!(matches!(
            cubin.validate_device_compatibility(0, newer_major),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin targets `sm_90a`, but CUDA device 0 has compute capability 10.0",
        ));

        let ptx = test_ptx_artifact("compute_90a");
        assert_eq!(ptx.validate_device_compatibility(0, matching), Ok(()));
        assert!(matches!(
            ptx.validate_device_compatibility(0, newer_major),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA PTX targets `compute_90a`, but CUDA device 0 has compute capability 10.0",
        ));
    }

    #[test]
    fn test_cuda_kernel_artifact_validate_device_compatibility_family() {
        let matching = CudaComputeCapability::new(10, 0).unwrap();
        let newer_minor = CudaComputeCapability::new(10, 3).unwrap();
        let newer_major = CudaComputeCapability::new(12, 0).unwrap();
        let cubin = test_image(CudaArtifactFormat::Cubin, test_cubin(100, &[]), "sm_100f").unwrap();

        assert_eq!(cubin.validate_device_compatibility(0, matching), Ok(()));
        assert_eq!(cubin.validate_device_compatibility(0, newer_minor), Ok(()));
        assert!(matches!(
            cubin.validate_device_compatibility(0, newer_major),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin targets `sm_100f`, but CUDA device 0 has compute capability 12.0",
        ));

        let ptx = test_ptx_artifact("compute_100f");
        assert_eq!(ptx.validate_device_compatibility(0, matching), Ok(()));
        assert_eq!(ptx.validate_device_compatibility(0, newer_minor), Ok(()));
        assert!(matches!(
            ptx.validate_device_compatibility(0, newer_major),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA PTX targets `compute_100f`, but CUDA device 0 has compute capability 12.0",
        ));
        assert!(matches!(
            test_ptx_artifact("compute_103f").validate_device_compatibility(0, matching),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA PTX targets `compute_103f`, but CUDA device 0 has compute capability 10.0",
        ));
    }

    #[test]
    fn test_cuda_kernel_artifact_validate_device_compatibility_unknown_targets() {
        // When the target is unrecognized, only cubins have an ELF header to fall back on.
        let older = CudaComputeCapability::new(8, 0).unwrap();
        let cubin = test_image(CudaArtifactFormat::Cubin, test_cubin(90, &[]), "hopper").unwrap();

        assert_eq!(cubin.validate_device_compatibility(0, CudaComputeCapability::new(9, 0).unwrap()), Ok(()));
        assert!(matches!(
            cubin.validate_device_compatibility(0, older),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin targets `sm_90`, but CUDA device 0 has compute capability 8.0",
        ));

        assert_eq!(test_ptx_artifact("hopper").validate_device_compatibility(0, older), Ok(()));

        // An unrecognized suffix defers the check to CUDA even for a cubin with a known SM number.
        let custom_suffix = test_image(CudaArtifactFormat::Cubin, test_cubin(90, &[]), "sm_90x").unwrap();
        assert_eq!(custom_suffix.validate_device_compatibility(0, older), Ok(()));
        assert_eq!(test_ptx_artifact("sm_90x").validate_device_compatibility(0, older), Ok(()));
    }

    #[test]
    fn test_cuda_kernel_artifact_validate_device_compatibility_legacy_ptx_targets() {
        let older_device = CudaComputeCapability::new(10, 3).unwrap();
        let legacy_device = CudaComputeCapability::new(10, 1).unwrap();
        let target_device = CudaComputeCapability::new(11, 0).unwrap();

        for target in ["sm_101", "compute_101", "sm_101a", "compute_101a", "sm_101f", "compute_101f", "sm_110f"] {
            let artifact = test_ptx_artifact(target);
            assert_eq!(artifact.target_architecture(), target);
            assert_eq!(artifact.validate_device_compatibility(0, legacy_device), Ok(()));
            assert_eq!(artifact.validate_device_compatibility(0, target_device), Ok(()));
            assert!(matches!(
                artifact.validate_device_compatibility(0, older_device),
                Err(Error::InvalidArgument { message, .. })
                    if message == format!("CUDA PTX targets `{target}`, but CUDA device 0 has compute capability 10.3"),
            ));
        }

        assert!(matches!(
            test_ptx_artifact("sm_100f").validate_device_compatibility(0, legacy_device),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA PTX targets `sm_100f`, but CUDA device 0 has compute capability 10.1",
        ));

        // The PTX aliases do not change the SM number recorded in a cubin or a fatbin's declared target.
        let cubin = test_image(CudaArtifactFormat::Cubin, test_cubin(101, &[]), "sm_101").unwrap();
        assert_eq!(cubin.cubin_architecture(), Some(101));
        assert_eq!(cubin.validate_device_compatibility(0, older_device), Ok(()));
        let fatbin = test_image(CudaArtifactFormat::Fatbin, test_fatbin(&[1; 8]), "sm_101f").unwrap();
        assert_eq!(fatbin.validate_device_compatibility(0, older_device), Ok(()));
    }

    #[test]
    fn test_cuda_kernel_artifact_content_address() {
        let artifact = test_artifact(Vec::new());
        assert_eq!(
            artifact.content_address(),
            test_artifact(vec![CudaKernelParameterType::DevicePointer]).content_address(),
        );
        assert_ne!(
            artifact.content_address(),
            test_artifact_with_bytes(test_cubin(100, &[4]), Vec::new()).content_address(),
        );

        let other_target = CudaKernelArtifact::new(
            artifact.format(),
            artifact.bytes(),
            artifact.symbol(),
            "blackwell",
            artifact.launch_dimensions(),
            artifact.abi().clone(),
        )
        .unwrap();
        assert_eq!(artifact.content_address(), other_target.content_address());
    }

    #[test]
    fn test_cuda_kernel_artifact_equality_and_hash() {
        let artifact = test_artifact(Vec::new());
        let reconstructed = test_artifact(Vec::new());
        let different_abi = test_artifact(vec![CudaKernelParameterType::DevicePointer]);
        let different_dimensions = artifact.with_launch_dimensions(CudaKernelLaunchDimensions::from_1d(4, 32).unwrap());

        assert_eq!(artifact, reconstructed);
        assert_ne!(artifact, different_abi);
        assert_ne!(artifact, different_dimensions);

        let map = HashMap::from([(artifact, "cached")]);
        assert_eq!(map.get(&reconstructed), Some(&"cached"));
        assert_eq!(map.get(&different_abi), None);
        assert_eq!(map.get(&different_dimensions), None);
    }

    #[test]
    fn test_cuda_kernel_artifact_equality_and_hash_shared_memory_variant() {
        let artifact = test_artifact(Vec::new());
        let dimensions = artifact.launch_dimensions().with_dynamic_shared_memory_bytes(4096);
        let variant = artifact.with_launch_dimensions(dimensions);
        let reconstructed = CudaKernelArtifact::new(
            artifact.format(),
            artifact.bytes(),
            artifact.symbol(),
            artifact.target_architecture(),
            dimensions,
            artifact.abi().clone(),
        )
        .unwrap();

        assert_eq!(variant, reconstructed);
        assert_eq!(HashMap::from([(variant, 7)]).get(&reconstructed), Some(&7));
    }

    #[test]
    fn test_cuda_kernel_resources_for_artifact() {
        let artifact = test_artifact(Vec::new());
        let resources = test_resources(&artifact, None);
        assert_eq!(resources.for_artifact(&artifact), Ok(resources));

        let largest = artifact.with_launch_dimensions(CudaKernelLaunchDimensions::from_1d(3, 1_024).unwrap());
        assert_eq!(resources.for_artifact(&largest), Ok(test_resources(&largest, None)));
        let excessive = artifact.with_launch_dimensions(CudaKernelLaunchDimensions::from_1d(3, 1_025).unwrap());
        assert!(matches!(
            resources.for_artifact(&excessive),
            Err(Error::InvalidArgument { message, .. })
                if message ==
                    "CUDA kernel `test_kernel` requests 1025 threads per block, but its loaded function uses 16 \
                     registers per thread and supports at most 1024 threads",
        ));

        // Without a requirement every block forms its own cluster.
        let single = artifact.clone().with_cluster([1; 3]).unwrap();
        assert_eq!(resources.for_artifact(&single), Ok(test_resources(&single, None)));
        let clustered = artifact.with_cluster([1, 2, 1]).unwrap();
        assert!(matches!(
            resources.for_artifact(&clustered),
            Err(Error::InvalidArgument { message, .. })
                if message ==
                    "CUDA kernel `test_kernel` declares a cluster of [1, 2, 1] blocks, but its loaded function \
                     requires [1, 1, 1]",
        ));

        let resources = test_resources(&largest, Some([1, 2, 1]));
        assert_eq!(resources.for_artifact(&clustered), Ok(test_resources(&clustered, Some([1, 2, 1]))));
        assert!(matches!(
            resources.for_artifact(&largest.clone().with_cluster([1, 2, 1]).unwrap()),
            Err(Error::InvalidArgument { message, .. })
                if message ==
                    "CUDA kernel `test_kernel` declares a cluster of [1, 2, 1] blocks, which does not divide its grid \
                     [3, 1, 1]",
        ));

        // Without a declaration the grid may count clusters.
        assert_eq!(resources.for_artifact(&largest), Ok(resources));
    }

    #[test]
    fn test_cuda_kernel_resources_accessors() {
        let artifact = test_artifact(Vec::new()).with_cluster([1, 2, 1]).unwrap();
        let resources = CudaKernelResources::new(&artifact, 128, 512, 40, 1_024, Some([1, 2, 1]));
        assert_eq!(resources.launch_dimensions(), artifact.launch_dimensions());
        assert_eq!(resources.requested_cluster(), Some([1, 2, 1]));
        assert_eq!(resources.registers_per_thread(), 128);
        assert_eq!(resources.maximum_threads_per_block(), 512);
        assert_eq!(resources.local_memory_bytes(), 40);
        assert_eq!(resources.static_shared_memory_bytes(), 1_024);
        assert_eq!(resources.required_cluster(), Some([1, 2, 1]));
    }

    #[test]
    fn test_cuda_target_architecture_parse() {
        assert_eq!(
            CudaTargetArchitecture::parse("sm_100"),
            Some(CudaTargetArchitecture { number: 100, restriction: CudaTargetRestriction::None }),
        );
        assert_eq!(
            CudaTargetArchitecture::parse("compute_90"),
            Some(CudaTargetArchitecture { number: 90, restriction: CudaTargetRestriction::None }),
        );
        assert_eq!(
            CudaTargetArchitecture::parse("sm_90a"),
            Some(CudaTargetArchitecture { number: 90, restriction: CudaTargetRestriction::Accelerated }),
        );
        assert_eq!(
            CudaTargetArchitecture::parse("compute_120f"),
            Some(CudaTargetArchitecture { number: 120, restriction: CudaTargetRestriction::Family }),
        );
        assert_eq!(
            CudaTargetArchitecture::parse("sm_90x"),
            Some(CudaTargetArchitecture { number: 90, restriction: CudaTargetRestriction::Other }),
        );

        for target in ["sm_", "compute_", "sm_90A", "sm_9_0", "gfx942", "sm_99999999999999"] {
            assert_eq!(CudaTargetArchitecture::parse(target), None);
        }
    }

    #[cfg(any(feature = "cutile", feature = "xla"))]
    #[test]
    fn test_cuda_input_snapshots_new() {
        let parameters = [KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly]
            .map(|access| KernelParameter::whole_array(ArrayType::new_static(DataType::F32, [8]), access).unwrap());
        let operation = KernelCallOperation::new(Grid::new(vec![]).unwrap(), parameters.to_vec()).unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(operation, |(references, _)| references[1].write(&references[0].read()?)).unwrap();
        let kernel = definition.verify().unwrap();
        let [input, output] = [0, 1].map(CudaKernelParameterBinding::Array);

        // Every pointer to an input needs its own snapshot.
        let bindings = [input.clone(), 8i32.into(), output.clone(), input.clone()];
        assert_eq!(
            CudaInputSnapshots::new(&kernel, &bindings),
            Ok(Some(CudaInputSnapshots { output: (2, 32), inputs: vec![(0, 32), (3, 32)], section_elements: None })),
        );

        // A second address of the output would miss a section, and an encoded address cannot be replaced.
        let layout = CudaTensorMapLayout::new(CudaScalarType::F32, [8], [], [4]);
        let map = |array| CudaKernelParameterBinding::TensorMap { array, layout: layout.clone() };
        for (bindings, expected) in [
            (
                [input.clone(), output.clone(), output.clone()],
                "CUDA snapshots require a single pointer to a written parameter",
            ),
            ([input.clone(), output.clone(), map(0)], "CUDA snapshots do not support tensor maps"),
            ([input.clone(), output.clone(), map(1)], "CUDA snapshots do not support tensor maps"),
        ] {
            assert!(matches!(
                CudaInputSnapshots::new(&kernel, &bindings),
                Err(Error::InvalidArgument { message, .. }) if message == expected,
            ));
        }
    }

    #[test]
    fn test_cuda_input_snapshots_conflicts() {
        // Exact aliases and adjacent ranges are safe. One byte of overlap on either side requires a snapshot, as does
        // an input with the same start but a different element width.
        let snapshots = CudaInputSnapshots {
            output: (0, 16),
            inputs: vec![(1, 16), (2, 16), (3, 16), (4, 16), (5, 16), (6, 8)],
            section_elements: None,
        };

        let addresses = [100, 100, 84, 116, 85, 115, 100];
        assert_eq!(
            snapshots.conflicts(|slot| addresses[slot]).collect::<Vec<_>>(),
            [(4, 85, 16), (5, 115, 16), (6, 100, 8)],
        );
    }

    #[test]
    fn test_image_digest() {
        let digest = image_digest(CudaArtifactFormat::Cubin, b"abc", "kernel");
        assert_ne!(digest, image_digest(CudaArtifactFormat::Ptx, b"abc", "kernel"));
        assert_ne!(digest, image_digest(CudaArtifactFormat::Fatbin, b"abc", "kernel"));
        assert_ne!(digest, image_digest(CudaArtifactFormat::Cubin, b"abd", "kernel"));
        assert_ne!(digest, image_digest(CudaArtifactFormat::Cubin, b"abc", "other"));
        assert_ne!(
            image_digest(CudaArtifactFormat::Cubin, b"ab", "c"),
            image_digest(CudaArtifactFormat::Cubin, b"a", "bc"),
        );
    }

    #[test]
    fn test_cubin_elf_architecture() {
        assert_eq!(cubin_elf_architecture(&test_cubin(90, &[])), Ok(90));
        for (offset, value) in [(0, 0), (4, 1), (5, 2)] {
            let mut bytes = test_cubin(90, &[]);
            bytes[offset] = value;
            assert!(matches!(
                cubin_elf_architecture(&bytes),
                Err(Error::InvalidArgument { message, .. })
                    if message == "CUDA cubin bytes do not start with a little-endian ELF64 header",
            ));
        }

        assert!(matches!(
            cubin_elf_architecture(&[0; 63]),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin bytes do not start with a little-endian ELF64 header",
        ));

        let mut bad_identifier_version = test_cubin(90, &[]);
        bad_identifier_version[6] = 2;
        assert!(matches!(
            cubin_elf_architecture(&bad_identifier_version),
            Err(Error::InvalidArgument { message, .. })
                if message == "unsupported CUDA cubin ELF identifier version `2`",
        ));

        let mut relocatable = test_cubin(90, &[]);
        relocatable[16..18].copy_from_slice(&1u16.to_le_bytes());
        assert!(matches!(
            cubin_elf_architecture(&relocatable),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin ELF header has `e_type` 1, expected 2 (executable)",
        ));

        let mut bad_object_version = test_cubin(90, &[]);
        bad_object_version[20..24].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            cubin_elf_architecture(&bad_object_version),
            Err(Error::InvalidArgument { message, .. })
                if message == "unsupported CUDA cubin ELF object version `0`",
        ));

        let mut bad_header_size = test_cubin(90, &[]);
        bad_header_size[52..54].copy_from_slice(&56u16.to_le_bytes());
        assert!(matches!(
            cubin_elf_architecture(&bad_header_size),
            Err(Error::InvalidArgument { message, .. })
                if message == "invalid CUDA cubin ELF64 header size",
        ));

        assert!(matches!(
            cubin_elf_architecture(&test_cubin(0, &[])),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin ELF header does not record a target architecture",
        ));
        assert!(matches!(
            cubin_elf_architecture(&test_cubin(9, &[])),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin ELF header records invalid target architecture `sm_9`",
        ));
    }

    #[test]
    fn test_cubin_elf_architecture_rejects_unknown_abi() {
        let mut image = test_cubin(90, &[]);
        image[8] = 9;
        assert!(matches!(
            cubin_elf_architecture(&image),
            Err(Error::InvalidArgument { message, .. })
                if message == "unsupported CUDA cubin ELF ABI version `9`",
        ));
    }

    #[test]
    fn test_cubin_elf_architecture_os_abi() {
        let mut image = test_cubin(90, &[]);
        image[7] = 0;
        assert!(matches!(
            cubin_elf_architecture(&image),
            Err(Error::InvalidArgument { message, .. })
                if message == "unsupported CUDA cubin ELF OS ABI `0x00` for ABI version `7`",
        ));
        image[8] = 8;
        image[48..52].copy_from_slice(&(121u32 << 8).to_le_bytes());

        for os_abi in [41, 0x41] {
            image[7] = os_abi;
            assert_eq!(cubin_elf_architecture(&image), Ok(121));
        }
    }

    #[test]
    fn test_cubin_elf_architecture_header_and_file_ranges() {
        // The single program header and section header both refer to the last byte in the image.
        let mut image = test_cubin(90, &[0; 56 + 64 + 1]);
        image[32..40].copy_from_slice(&64u64.to_le_bytes());
        image[40..48].copy_from_slice(&120u64.to_le_bytes());
        image[54..56].copy_from_slice(&56u16.to_le_bytes());
        image[56..58].copy_from_slice(&1u16.to_le_bytes());
        image[58..60].copy_from_slice(&64u16.to_le_bytes());
        image[60..62].copy_from_slice(&1u16.to_le_bytes());
        image[64..68].copy_from_slice(&1u32.to_le_bytes());
        image[72..80].copy_from_slice(&184u64.to_le_bytes());
        image[96..104].copy_from_slice(&1u64.to_le_bytes());
        image[104..112].copy_from_slice(&1u64.to_le_bytes());
        image[124..128].copy_from_slice(&1u32.to_le_bytes());
        image[144..152].copy_from_slice(&184u64.to_le_bytes());
        image[152..160].copy_from_slice(&1u64.to_le_bytes());

        assert_eq!(cubin_elf_architecture(&image), Ok(90));
        assert!(matches!(
            cubin_elf_architecture(&image[..119]),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin ELF program header table exceeds the image",
        ));
        assert!(matches!(
            cubin_elf_architecture(&image[..184]),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin ELF segment exceeds the image",
        ));

        // Non-`PT_NULL` segments must reserve at least `p_filesz` bytes in memory.
        image[104..112].fill(0);
        assert!(matches!(
            cubin_elf_architecture(&image),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin ELF segment memory size is smaller than its file size",
        ));

        // A zero-sized segment consumes no file bytes while its section must still fit in the file.
        image[96..104].fill(0);
        assert!(matches!(
            cubin_elf_architecture(&image[..183]),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin ELF section header table exceeds the image",
        ));
        assert!(matches!(
            cubin_elf_architecture(&image[..184]),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin ELF section exceeds the image",
        ));
        image[144..152].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(
            cubin_elf_architecture(&image),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin ELF section exceeds the image",
        ));

        // `SHT_NOBITS` takes space only in memory.
        image[124..128].copy_from_slice(&8u32.to_le_bytes());
        assert_eq!(cubin_elf_architecture(&image[..184]), Ok(90));
        image[58..60].copy_from_slice(&8u16.to_le_bytes());
        assert!(matches!(
            cubin_elf_architecture(&image),
            Err(Error::InvalidArgument { message, .. })
                if message == "invalid CUDA cubin ELF section header table offset or entry size",
        ));
    }

    #[test]
    fn test_cubin_elf_architecture_extended_numbering() {
        let mut image = test_cubin(90, &[0; 64]);
        image[40..48].copy_from_slice(&64u64.to_le_bytes());
        image[58..60].copy_from_slice(&64u16.to_le_bytes());

        // Section zero's `sh_size` carries the extended section count.
        image[96..104].copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(cubin_elf_architecture(&image), Ok(90));

        // Section zero must not report a zero extended section count when `e_shoff` is non-zero.
        image[96..104].fill(0);
        assert!(matches!(
            cubin_elf_architecture(&image),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin ELF extended section count must be positive",
        ));

        // Section zero must have type `SHT_NULL`.
        image[96..104].copy_from_slice(&1u64.to_le_bytes());
        image[68..72].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            cubin_elf_architecture(&image),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin ELF extended header numbering requires an `SHT_NULL` section zero",
        ));

        image[68..72].fill(0);
        image[96..104].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(
            cubin_elf_architecture(&image),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin ELF section header table exceeds the image",
        ));

        // Section zero's `sh_info` carries the extended program header count when `e_phnum == 0xffff`.
        let mut extended_programs = test_cubin(90, &[0; 64 + 56]);
        extended_programs[32..40].copy_from_slice(&128u64.to_le_bytes());
        extended_programs[40..48].copy_from_slice(&64u64.to_le_bytes());
        extended_programs[54..56].copy_from_slice(&56u16.to_le_bytes());
        extended_programs[56..58].copy_from_slice(&0xffffu16.to_le_bytes());
        extended_programs[58..60].copy_from_slice(&64u16.to_le_bytes());
        extended_programs[60..62].copy_from_slice(&1u16.to_le_bytes());
        extended_programs[108..112].copy_from_slice(&1u32.to_le_bytes());

        assert_eq!(cubin_elf_architecture(&extended_programs), Ok(90));
        extended_programs[108..112].copy_from_slice(&2u32.to_le_bytes());
        assert!(matches!(
            cubin_elf_architecture(&extended_programs),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin ELF program header table exceeds the image",
        ));
    }

    #[test]
    fn test_validate_fatbin() {
        let fatbin = test_fatbin(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(validate_fatbin(&fatbin), Ok(()));

        // Trailing alignment padding after `header_size + fat_size` is permitted.
        let mut padded = fatbin.clone();
        padded.extend_from_slice(&[0; 8]);
        assert_eq!(validate_fatbin(&padded), Ok(()));

        let mut bad_version = fatbin.clone();
        bad_version[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert!(matches!(
            validate_fatbin(&bad_version),
            Err(Error::InvalidArgument { message, .. })
                if message == "unsupported CUDA fatbin header version `2`",
        ));

        for header_size in [8u16, 18u16] {
            let mut bad_header_size = fatbin.clone();
            bad_header_size[6..8].copy_from_slice(&header_size.to_le_bytes());
            assert!(matches!(
                validate_fatbin(&bad_header_size),
                Err(Error::InvalidArgument { message, .. })
                    if message == format!("invalid CUDA fatbin header size `{header_size}`"),
            ));
        }

        let mut zero_payload = fatbin.clone();
        zero_payload[8..16].fill(0);
        assert!(matches!(
            validate_fatbin(&zero_payload),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA fatbin payload must not be empty",
        ));

        let mut truncated = fatbin.clone();
        truncated[8..16].copy_from_slice(&9u64.to_le_bytes());
        assert!(matches!(
            validate_fatbin(&truncated),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA fatbin payload exceeds the image",
        ));

        let mut overflow = fatbin;
        overflow[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(
            validate_fatbin(&overflow),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA fatbin payload exceeds the image",
        ));
    }
}
