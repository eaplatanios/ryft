//! Immutable CUDA images, parameter ABIs, and launch resource metadata.

// TODO(eaplatanios): Review this.

use std::fmt::{Display, Formatter};
use std::sync::Arc;

use sha2::{Digest, Sha256};

use crate::Error;

// TODO(eaplatanios): Review this module.

/// Binary representation carried by a [`CudaKernelArtifact`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CudaArtifactFormat {
    /// Device machine code packaged as an ELF image.
    Cubin,

    /// Virtual assembly compiled by the CUDA driver when loaded.
    Ptx,
}

/// Scalar types accepted by CUDA kernel launch arguments.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CudaScalarType {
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

/// Immutable ABI type of one flattened CUDA kernel parameter.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CudaKernelParameterType {
    /// A non-null device address represented by one native pointer parameter.
    DevicePointer,

    /// One by-value scalar with the specified native representation.
    Scalar(CudaScalarType),
}

/// Supplies a physical CUDA kernel argument from a logical array or a static signed 32-bit scalar.
#[cfg(any(feature = "cutile", feature = "xla"))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum CudaKernelParameterBinding {
    /// Device address of the logical array at this index in canonical kernel parameter order.
    Array(usize),

    /// Scalar stored directly in the launch frame, including static shape and stride components.
    I32(i32),
}

#[cfg(any(feature = "cutile", feature = "xla"))]
impl CudaKernelParameterBinding {
    /// Returns the CUDA ABI type of this physical argument.
    pub(crate) fn parameter_type(self) -> CudaKernelParameterType {
        match self {
            Self::Array(_) => CudaKernelParameterType::DevicePointer,
            Self::I32(_) => CudaKernelParameterType::Scalar(CudaScalarType::I32),
        }
    }
}

/// Immutable description of a CUDA kernel's launch resources.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CudaKernelLaunchDimensions {
    /// CUDA grid dimensions.
    grid: [u32; 3],

    /// CUDA thread-block dimensions.
    block: [u32; 3],

    /// Dynamic shared memory requested for each thread block.
    dynamic_shared_memory_bytes: u32,
}

impl CudaKernelLaunchDimensions {
    /// Creates launch dimensions after validating that all grid and thread-block dimensions are nonzero.
    ///
    /// CUDA checks device limits and kernel resource requirements at launch time.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] when any grid or block dimension is zero.
    pub fn new(grid: [u32; 3], block: [u32; 3], dynamic_shared_memory_bytes: u32) -> Result<Self, Error> {
        if grid.contains(&0) {
            return Err(Error::invalid_argument("CUDA grid dimensions must be nonzero"));
        }
        if block.contains(&0) {
            return Err(Error::invalid_argument("CUDA thread-block dimensions must be nonzero"));
        }
        Ok(Self { grid, block, dynamic_shared_memory_bytes })
    }

    /// Returns the CUDA grid dimensions.
    pub fn grid(&self) -> [u32; 3] {
        self.grid
    }

    /// Returns the CUDA thread-block dimensions.
    pub fn block(&self) -> [u32; 3] {
        self.block
    }

    /// Returns the dynamic shared memory requested for each thread block.
    pub fn dynamic_shared_memory_bytes(&self) -> u32 {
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
    /// Creates an immutable CUDA kernel ABI description with a nonempty schema name.
    ///
    /// The schema and version are producer metadata. Parameter types describe the flattened native argument order
    /// used during launch validation. The producer owns the correspondence to the executable signature.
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
#[derive(Clone, Debug)]
pub struct CudaKernelArtifact {
    /// Shared immutable artifact state, including its loaded-resource content address.
    payload: Arc<CudaKernelArtifactPayload>,

    /// Per-variant execution defaults, independent of the shared compiled image.
    launch_dimensions: CudaKernelLaunchDimensions,
}

impl CudaKernelArtifact {
    /// Creates an immutable CUDA kernel artifact.
    ///
    /// A cubin must have a little-endian ELF64 header for NVIDIA CUDA, with program and section tables and their file
    /// data inside the image. Its recorded SM number must agree with an `sm_<N>` target. Refer to
    /// [`Self::cubin_architecture`] for the header encoding. Callers are responsible for the executable code and ABI
    /// requirements of [`CudaKernelLauncher::launch`](crate::CudaKernelLauncher::launch).
    ///
    /// # Parameters
    ///
    ///   - `format`: Binary representation of `bytes`.
    ///   - `bytes`: Cubin or PTX bytes. PTX must not contain an interior NUL byte.
    ///   - `symbol`: Exported kernel symbol.
    ///   - `target_architecture`: Producer-recorded target such as `sm_100` or `compute_90`.
    ///   - `launch_dimensions`: Grid, thread-block, and dynamic shared-memory requirements.
    ///   - `abi`: Immutable flattened parameter ABI.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] for empty image bytes or target metadata, an empty or NUL-containing
    /// symbol, an interior NUL in PTX, or a cubin whose ELF metadata fails validation.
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
        };
        if image.is_empty() {
            return Err(Error::invalid_argument("CUDA kernel artifact bytes must not be empty"));
        }
        if format == CudaArtifactFormat::Ptx && image.contains(&0) {
            return Err(Error::invalid_argument("CUDA PTX must not contain an interior NUL byte"));
        }
        let symbol = symbol.into();
        if symbol.is_empty() {
            return Err(Error::invalid_argument("CUDA kernel symbol must not be empty"));
        }
        if symbol.as_bytes().contains(&0) {
            return Err(Error::invalid_argument("CUDA kernel symbol must not contain a NUL byte"));
        }
        let target_architecture = target_architecture.into();
        if target_architecture.trim().is_empty() {
            return Err(Error::invalid_argument("CUDA target architecture must not be empty"));
        }
        let cubin_architecture = match format {
            CudaArtifactFormat::Cubin => {
                let architecture = cubin_elf_architecture(&bytes)?;
                if let Some(CudaTargetArchitecture::Real(recorded) | CudaTargetArchitecture::Restricted(recorded)) =
                    CudaTargetArchitecture::parse(&target_architecture)
                    && target_architecture.starts_with("sm_")
                    && recorded != architecture
                {
                    return Err(Error::invalid_argument(format!(
                        "CUDA cubin ELF header targets `sm_{architecture}`, but the artifact records target \
                         architecture `{target_architecture}`",
                    )));
                }
                Some(architecture)
            }
            CudaArtifactFormat::Ptx => None,
        };
        let content_address =
            CudaKernelContentAddress::new(format, &bytes, &symbol, launch_dimensions.dynamic_shared_memory_bytes());
        Ok(Self {
            launch_dimensions,
            payload: Arc::new(CudaKernelArtifactPayload {
                content_address,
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
    /// This function neither copies nor rehashes the compiled image. Changing grid or thread-block dimensions preserves
    /// the loaded-resource cache identity, whereas changing `dynamic_shared_memory_bytes` selects a distinct content
    /// address so each dynamic shared-memory configuration owns its own configured CUDA function. Device resource limits
    /// are checked when the variant is loaded and launched.
    pub fn with_launch_dimensions(&self, launch_dimensions: CudaKernelLaunchDimensions) -> Self {
        Self { payload: self.payload.clone(), launch_dimensions }
    }

    /// Returns the artifact binary format.
    pub fn format(&self) -> CudaArtifactFormat {
        self.payload.format
    }

    /// Returns the artifact bytes exactly as supplied by its producer.
    pub fn bytes(&self) -> &[u8] {
        self.payload.bytes.as_ref()
    }

    /// Returns the exported CUDA kernel symbol.
    pub fn symbol(&self) -> &str {
        self.payload.symbol.as_str()
    }

    /// Returns the producer-recorded target architecture.
    pub fn target_architecture(&self) -> &str {
        self.payload.target_architecture.as_str()
    }

    /// Returns the SM number recorded in the ELF64 header of a cubin artifact (e.g., `90` for `sm_90`), or [`None`]
    /// for PTX artifacts.
    ///
    /// A cubin is a little-endian ELF64 image whose `e_machine` is `EM_CUDA` (190). Its `e_flags` field stores the SM
    /// number in the low byte for `EI_ABIVERSION` 7 (`ELFABIVERSION_CUDA_V1`, e.g., `0x5a` for `sm_90`) and in the
    /// second byte for `EI_ABIVERSION` 8 (`ELFABIVERSION_CUDA_V2`, e.g., `0x6400` for `sm_100`). Feature-specific
    /// variants such as `sm_90a` set separate accelerator flag bits that are not part of the returned number. This
    /// follows LLVM's
    /// [CUDA ELF definitions](https://github.com/llvm/llvm-project/blob/main/llvm/include/llvm/BinaryFormat/ELF.h).
    pub fn cubin_architecture(&self) -> Option<u32> {
        self.payload.cubin_architecture
    }

    /// Returns the default launch resources, which can be changed with [`Self::with_launch_dimensions`].
    pub fn launch_dimensions(&self) -> CudaKernelLaunchDimensions {
        self.launch_dimensions
    }

    /// Returns the immutable flattened kernel ABI.
    pub fn abi(&self) -> &CudaKernelAbi {
        &self.payload.abi
    }

    /// Validates that this artifact can be loaded on a device with the provided compute capability.
    ///
    /// Ordinary cubins require the same major architecture and an equal or newer minor revision. Ordinary PTX
    /// targets require at least the recorded capability. Restricted targets with feature suffixes and unrecognized
    /// representations defer their additional requirements to CUDA. This preflight check does not inspect instructions
    /// or accelerator flags and does not replace the driver's authoritative image compatibility checks.
    pub(super) fn validate_device_compatibility(
        &self,
        device: i32,
        capability: CudaComputeCapability,
    ) -> Result<(), Error> {
        let compatible =
            match (self.payload.cubin_architecture, CudaTargetArchitecture::parse(self.target_architecture())) {
                (_, Some(CudaTargetArchitecture::Restricted(_))) => true,
                (Some(architecture), _) => {
                    architecture / 10 == capability.major() && architecture % 10 <= capability.minor()
                }
                (None, Some(target)) => capability.number() >= u64::from(target.number()),
                (None, None) => true,
            };
        if compatible {
            return Ok(());
        }
        let description = match self.payload.cubin_architecture {
            Some(architecture) => format!("CUDA cubin targets `sm_{architecture}`"),
            None => format!("CUDA PTX targets `{}`", self.target_architecture()),
        };
        Err(Error::invalid_argument(format!(
            "{description}, but CUDA device {device} has compute capability {capability}",
        )))
    }

    /// Returns the content address used to identify the loaded CUDA resource.
    pub(super) fn content_address(&self) -> CudaKernelContentAddress {
        self.payload
            .content_address
            .with_dynamic_shared_memory_bytes(self.launch_dimensions.dynamic_shared_memory_bytes())
    }
}

/// Compute capability reported by a CUDA device (e.g., `9.0` for Hopper or `10.0` for Blackwell).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct CudaComputeCapability {
    /// Major architecture revision.
    major: u32,

    /// Minor architecture revision.
    minor: u32,
}

impl CudaComputeCapability {
    /// Creates a capability from the architecture revisions reported by the CUDA driver.
    pub(super) const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }

    /// Returns the major architecture revision.
    pub(super) const fn major(self) -> u32 {
        self.major
    }

    /// Returns the minor architecture revision.
    pub(super) const fn minor(self) -> u32 {
        self.minor
    }

    /// Returns the real architecture target spelling used by CUDA compilers.
    #[cfg(feature = "cutile")]
    pub(super) fn architecture(self) -> String {
        format!("sm_{}", self.number())
    }

    /// Returns the SM number that names this capability in `sm_<N>` and `compute_<N>` targets (e.g., `90` for `9.0`).
    fn number(self) -> u64 {
        u64::from(self.major()) * 10 + u64::from(self.minor())
    }
}

impl Display for CudaComputeCapability {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}.{}", self.major, self.minor)
    }
}

/// Producer-recorded target architecture parsed from strings such as `sm_100`, `compute_90`, or `sm_90a`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CudaTargetArchitecture {
    /// A real architecture (`sm_<N>`) that a cubin was assembled for.
    Real(u32),

    /// A virtual architecture (`compute_<N>`) that PTX was generated for.
    Virtual(u32),

    /// An architecture-specific or family-specific target whose restrictions are checked by CUDA.
    Restricted(u32),
}

impl CudaTargetArchitecture {
    /// Parses `sm_<N>` and `compute_<N>` targets, tolerating a trailing feature suffix such as `a` or `f`.
    /// Returns `None` for other representations so that unknown target encodings remain accepted.
    fn parse(target: &str) -> Option<Self> {
        let (constructor, digits): (fn(u32) -> Self, &str) = if let Some(digits) = target.strip_prefix("sm_") {
            (Self::Real, digits)
        } else {
            let digits = target.strip_prefix("compute_")?;
            (Self::Virtual, digits)
        };
        let digit_count = digits.bytes().take_while(u8::is_ascii_digit).count();
        if digit_count == 0 || !digits[digit_count..].bytes().all(|byte| byte.is_ascii_lowercase()) {
            return None;
        }
        digits[..digit_count]
            .parse()
            .ok()
            .map(|number| if digit_count == digits.len() { constructor(number) } else { Self::Restricted(number) })
    }

    /// Returns the SM number of this target.
    fn number(self) -> u32 {
        match self {
            Self::Real(number) | Self::Virtual(number) | Self::Restricted(number) => number,
        }
    }
}

/// Shared producer image and metadata that identify and describe one compiled function.
#[derive(Debug)]
struct CudaKernelArtifactPayload {
    /// Loaded-resource identity computed once from the image, format, and symbol.
    content_address: CudaKernelContentAddress,

    /// Representation of the compiled image.
    format: CudaArtifactFormat,

    /// Exact producer-supplied image.
    bytes: Box<[u8]>,

    /// Exported kernel entry point.
    symbol: String,

    /// Producer-recorded target architecture.
    target_architecture: String,

    /// SM number decoded from a cubin header, absent for PTX.
    cubin_architecture: Option<u32>,

    /// Declared flattened parameter ABI.
    abi: CudaKernelAbi,
}

/// Content address of the fields that determine a loaded CUDA module/function resource.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct CudaKernelContentAddress {
    /// SHA-256 digest of the unambiguously delimited format, image bytes, and symbol.
    image_digest: [u8; 32],

    /// Dynamic shared memory configured for each thread block.
    dynamic_shared_memory_bytes: u32,
}

impl CudaKernelContentAddress {
    /// Hashes the unambiguously delimited fields that identify one loaded function and records its dynamic shared
    /// memory requirement.
    fn new(format: CudaArtifactFormat, bytes: &[u8], symbol: &str, dynamic_shared_memory_bytes: u32) -> Self {
        let mut digest = Sha256::new();
        digest.update(b"ryft.cuda.kernel.v1\0");
        digest.update([match format {
            CudaArtifactFormat::Cubin => 0,
            CudaArtifactFormat::Ptx => 1,
        }]);
        digest.update(u64::try_from(bytes.len()).unwrap().to_le_bytes());
        digest.update(bytes);
        digest.update(u64::try_from(symbol.len()).unwrap().to_le_bytes());
        digest.update(symbol.as_bytes());
        Self { image_digest: digest.finalize().into(), dynamic_shared_memory_bytes }
    }

    /// Returns a content address sharing the same image digest with an updated dynamic shared-memory size.
    fn with_dynamic_shared_memory_bytes(self, dynamic_shared_memory_bytes: u32) -> Self {
        Self { image_digest: self.image_digest, dynamic_shared_memory_bytes }
    }
}

/// Checks the ELF64 header, both header tables, and every file-backed segment and section. Returns the SM number
/// stored in the low byte of `e_flags` for CUDA ABI 7 or the second byte for ABI 8. Accelerator flags occupy other
/// bits. The architecture encoding follows LLVM's
/// [CUDA ELF definitions](https://github.com/llvm/llvm-project/blob/main/llvm/include/llvm/BinaryFormat/ELF.h).
fn cubin_elf_architecture(bytes: &[u8]) -> Result<u32, Error> {
    const ELF64_HEADER_SIZE: usize = 64;
    const ELF_MACHINE_CUDA: u16 = 190;
    const PROGRAM_HEADER_SIZE: usize = 56;
    const SECTION_HEADER_SIZE: usize = 64;

    if bytes.len() < ELF64_HEADER_SIZE || !bytes.starts_with(b"\x7fELF\x02\x01") {
        return Err(Error::invalid_argument("CUDA cubin bytes do not start with a little-endian ELF64 header"));
    }
    let u16_at = |offset| u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap());
    let u32_at = |record: &[u8], offset| u32::from_le_bytes(record[offset..offset + 4].try_into().unwrap());
    let u64_at = |record: &[u8], offset| u64::from_le_bytes(record[offset..offset + 8].try_into().unwrap());
    let machine = u16_at(18);
    if machine != ELF_MACHINE_CUDA {
        return Err(Error::invalid_argument(format!(
            "CUDA cubin ELF header has `e_machine` {machine}, expected {ELF_MACHINE_CUDA} (NVIDIA CUDA)",
        )));
    }
    if usize::from(u16_at(52)) != ELF64_HEADER_SIZE {
        return Err(Error::invalid_argument("invalid CUDA cubin ELF64 header size"));
    }
    let flags = u32_at(bytes, 48);
    let abi_version = bytes[8];
    let architecture = match abi_version {
        7 => flags & 0xff,
        8 => (flags >> 8) & 0xff,
        version => return Err(Error::invalid_argument(format!("unsupported CUDA cubin ELF ABI version `{version}`"))),
    };
    // NVIDIA's 12.9 assembler writes (0x33, 7) for sm_80 and (0x41, 8) for sm_100. Version 13.0 writes (0x41, 8)
    // for both. LLVM defines ELFOSABI_CUDA_V2 as decimal 41. Both V2 spellings use the same SM field.
    let os_abi = bytes[7];
    if !matches!((abi_version, os_abi), (7, 0x33) | (8, 41 | 0x41)) {
        return Err(Error::invalid_argument(format!(
            "unsupported CUDA cubin ELF OS ABI `{os_abi:#04x}` for ABI version `{abi_version}`",
        )));
    }
    let range = |offset: u64, length: u64, name: &str| {
        let outside_image = || Error::invalid_argument(format!("CUDA cubin ELF {name} exceeds the image"));
        let end = offset.checked_add(length).ok_or_else(outside_image)?;
        let offset = usize::try_from(offset).map_err(|_| outside_image())?;
        let end = usize::try_from(end).map_err(|_| outside_image())?;
        bytes.get(offset..end).ok_or_else(outside_image)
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
    let program_offset = u64_at(bytes, 32);
    let section_offset = u64_at(bytes, 40);
    let mut program_count = u64::from(u16_at(56));
    let mut section_count = u64::from(u16_at(60));
    // ELF extended numbering stores large section and program counts in section zero's sh_size and sh_info.
    if (section_count == 0 && section_offset != 0) || program_count == 0xffff {
        let section_zero = table(section_offset, 1, u16_at(58), SECTION_HEADER_SIZE, "section header table")?;
        if section_count == 0 {
            section_count = u64_at(section_zero, 32);
        }
        if program_count == 0xffff {
            program_count = u64::from(u32_at(section_zero, 44));
        }
    }
    let programs = table(program_offset, program_count, u16_at(54), PROGRAM_HEADER_SIZE, "program header table")?;
    for program in programs.as_chunks::<PROGRAM_HEADER_SIZE>().0 {
        let size = u64_at(program, 32);
        // A PT_NULL record is unused. Other segments with nonzero p_filesz refer to bytes in the image.
        if u32_at(program, 0) != 0 && size != 0 {
            range(u64_at(program, 8), size, "segment")?;
        }
    }
    let sections = table(section_offset, section_count, u16_at(58), SECTION_HEADER_SIZE, "section header table")?;
    for section in sections.as_chunks::<SECTION_HEADER_SIZE>().0 {
        // Neither SHT_NULL nor SHT_NOBITS names file data.
        if !matches!(u32_at(section, 4), 0 | 8) {
            range(u64_at(section, 24), u64_at(section, 32), "section")?;
        }
    }
    Ok(architecture)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use pretty_assertions::assert_eq;

    use crate::tests::{test_artifact, test_artifact_with_bytes, test_cubin};

    use super::*;

    /// Builds a valid empty-parameter artifact for image and target validation.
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
    fn test_cuda_artifact_format_equality_and_hash() {
        let format = CudaArtifactFormat::Cubin;
        let formats = HashMap::from([(format, "cubin")]);
        assert_eq!(format, CudaArtifactFormat::Cubin);
        assert_ne!(format, CudaArtifactFormat::Ptx);
        assert_eq!(formats.get(&CudaArtifactFormat::Cubin), Some(&"cubin"));
        assert_eq!(formats.get(&CudaArtifactFormat::Ptx), None);
    }

    #[test]
    fn test_cuda_scalar_type_equality_and_hash() {
        let scalar = CudaScalarType::F8E4M3FN;
        let scalars = HashMap::from([(scalar, 8)]);
        assert_eq!(scalar, CudaScalarType::F8E4M3FN);
        assert_ne!(scalar, CudaScalarType::F8E4M3FNUZ);
        assert_eq!(scalars.get(&CudaScalarType::F8E4M3FN), Some(&8));
        assert_eq!(scalars.get(&CudaScalarType::F8E4M3FNUZ), None);
    }

    #[test]
    fn test_cuda_kernel_parameter_type_equality_and_hash() {
        let parameter = CudaKernelParameterType::Scalar(CudaScalarType::U64);
        let parameters = HashMap::from([(parameter, 64)]);
        assert_eq!(parameter, CudaKernelParameterType::Scalar(CudaScalarType::U64));
        assert_ne!(parameter, CudaKernelParameterType::DevicePointer);
        assert_eq!(parameters.get(&CudaKernelParameterType::Scalar(CudaScalarType::U64)), Some(&64));
        assert_eq!(parameters.get(&CudaKernelParameterType::DevicePointer), None);
    }

    #[cfg(any(feature = "cutile", feature = "xla"))]
    #[test]
    fn test_cuda_kernel_parameter_binding_equality_and_hash() {
        let binding = CudaKernelParameterBinding::Array(0);
        let bindings = HashMap::from([(binding, "array")]);
        assert_eq!(binding, CudaKernelParameterBinding::Array(0));
        assert_ne!(binding, CudaKernelParameterBinding::Array(1));
        assert_ne!(binding, CudaKernelParameterBinding::I32(0));
        assert_eq!(bindings.get(&CudaKernelParameterBinding::Array(0)), Some(&"array"));
        assert_eq!(bindings.get(&CudaKernelParameterBinding::I32(0)), None);
    }

    #[cfg(any(feature = "cutile", feature = "xla"))]
    #[test]
    fn test_cuda_kernel_parameter_binding_parameter_type() {
        assert_eq!(CudaKernelParameterBinding::Array(1).parameter_type(), CudaKernelParameterType::DevicePointer);
        assert_eq!(
            CudaKernelParameterBinding::I32(-1).parameter_type(),
            CudaKernelParameterType::Scalar(CudaScalarType::I32),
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
                if message == "CUDA grid dimensions must be nonzero",
        ));
        assert!(matches!(
            CudaKernelLaunchDimensions::new([1, 1, 1], [1, 0, 1], 0),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA thread-block dimensions must be nonzero",
        ));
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
    fn test_cuda_kernel_launch_dimensions_equality_hash_debug() {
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
    fn test_cuda_kernel_abi_equality_hash_debug() {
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
    }

    #[test]
    fn test_cuda_kernel_artifact_new_concurrently_shareable() {
        let artifact = Arc::new(test_artifact(Vec::new()));
        let threads = (0..8)
            .map(|_| {
                let artifact = artifact.clone();
                std::thread::spawn(move || {
                    assert_eq!(artifact.symbol(), "test_kernel");
                    assert_eq!(artifact.target_architecture(), "sm_100");
                })
            })
            .collect::<Vec<_>>();
        for thread in threads {
            thread.join().unwrap();
        }
    }

    #[test]
    fn test_cuda_kernel_artifact_new_invalid_metadata() {
        let dimensions = CudaKernelLaunchDimensions::new([1, 1, 1], [1, 1, 1], 0).unwrap();
        for (format, bytes, symbol, target, expected) in [
            (CudaArtifactFormat::Cubin, Vec::new(), "kernel", "sm_100", "CUDA kernel artifact bytes must not be empty"),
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
        for ptx in [b"ret;".as_slice(), b"ret;\0".as_slice()] {
            let artifact = test_image(CudaArtifactFormat::Ptx, ptx.to_vec(), "compute_80").unwrap();
            assert_eq!(artifact.bytes(), ptx);
        }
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
        assert!(matches!(
            test_image(CudaArtifactFormat::Cubin, test_cubin(100, &[]), "sm_90"),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin ELF header targets `sm_100`, but the artifact records target \
                               architecture `sm_90`",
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
    fn test_cuda_kernel_artifact_format() {
        assert_eq!(test_artifact(Vec::new()).format(), CudaArtifactFormat::Cubin);
    }

    #[test]
    fn test_cuda_kernel_artifact_bytes() {
        assert_eq!(test_artifact(Vec::new()).bytes(), test_cubin(100, &[1, 2, 3]));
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
        // The pre-Blackwell ABI stores the SM number in the low byte of `e_flags` and the Blackwell ABI in the second
        // byte; accelerator flag bits and feature suffixes do not participate in the comparison.
        assert_eq!(
            test_image(CudaArtifactFormat::Cubin, test_cubin(90, &[]), "sm_90").unwrap().cubin_architecture(),
            Some(90),
        );
        let mut blackwell = test_cubin(0, &[]);
        blackwell[7] = 0x41;
        blackwell[8] = 8;
        blackwell[48..52].copy_from_slice(&(0x0000_6400u32 | 0x8).to_le_bytes());
        assert_eq!(
            test_image(CudaArtifactFormat::Cubin, blackwell, "sm_100a").unwrap().cubin_architecture(),
            Some(100),
        );
        let mut accelerated_hopper = test_cubin(90, &[]);
        accelerated_hopper[48..52].copy_from_slice(&(0x5au32 | 0x800).to_le_bytes());
        assert_eq!(
            test_image(CudaArtifactFormat::Cubin, accelerated_hopper, "sm_90a").unwrap().cubin_architecture(),
            Some(90),
        );
        assert_eq!(test_ptx_artifact("compute_90").cubin_architecture(), None);

        // Only `sm_<N>` targets are compared against the header; other representations remain open-ended.
        assert_eq!(
            test_image(CudaArtifactFormat::Cubin, test_cubin(90, &[]), "compute_90")
                .unwrap()
                .cubin_architecture(),
            Some(90),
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
    fn test_cuda_kernel_artifact_abi() {
        assert_eq!(
            test_artifact(vec![CudaKernelParameterType::DevicePointer]).abi(),
            &CudaKernelAbi::new("ryft.test", 1, vec![CudaKernelParameterType::DevicePointer]).unwrap(),
        );
    }

    #[test]
    fn test_cuda_kernel_artifact_validate_device_compatibility() {
        let cubin = test_artifact(Vec::new());
        assert_eq!(cubin.validate_device_compatibility(0, CudaComputeCapability::new(10, 0)), Ok(()));
        assert!(matches!(
            cubin.validate_device_compatibility(1, CudaComputeCapability::new(9, 0)),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin targets `sm_100`, but CUDA device 1 has compute capability 9.0",
        ));
        assert!(matches!(
            cubin.validate_device_compatibility(0, CudaComputeCapability::new(12, 0)),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin targets `sm_100`, but CUDA device 0 has compute capability 12.0",
        ));

        // Ordinary PTX can JIT forward; restricted target acceptance is decided by CUDA.
        let ptx = test_ptx_artifact("compute_90");
        assert_eq!(ptx.validate_device_compatibility(0, CudaComputeCapability::new(9, 0)), Ok(()));
        assert_eq!(ptx.validate_device_compatibility(0, CudaComputeCapability::new(12, 1)), Ok(()));
        assert!(matches!(
            ptx.validate_device_compatibility(2, CudaComputeCapability::new(8, 9)),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA PTX targets `compute_90`, but CUDA device 2 has compute capability 8.9",
        ));
        assert_eq!(
            test_ptx_artifact("sm_90").validate_device_compatibility(0, CudaComputeCapability::new(10, 0)),
            Ok(()),
        );
        assert_eq!(
            test_ptx_artifact("hopper").validate_device_compatibility(0, CudaComputeCapability::new(7, 0)),
            Ok(()),
        );
        let older_minor = test_image(CudaArtifactFormat::Cubin, test_cubin(80, &[]), "sm_80").unwrap();
        assert_eq!(older_minor.validate_device_compatibility(0, CudaComputeCapability::new(8, 6)), Ok(()));
        let newer_minor = test_image(CudaArtifactFormat::Cubin, test_cubin(86, &[]), "sm_86").unwrap();
        assert!(matches!(
            newer_minor.validate_device_compatibility(0, CudaComputeCapability::new(8, 0)),
            Err(Error::InvalidArgument { message, .. })
                if message == "CUDA cubin targets `sm_86`, but CUDA device 0 has compute capability 8.0",
        ));
        for target in ["sm_90a", "compute_120f"] {
            assert_eq!(
                test_ptx_artifact(target).validate_device_compatibility(0, CudaComputeCapability::new(8, 0)),
                Ok(()),
            );
        }
        let restricted = test_image(CudaArtifactFormat::Cubin, test_cubin(90, &[]), "sm_90a").unwrap();
        assert_eq!(restricted.validate_device_compatibility(0, CudaComputeCapability::new(10, 0)), Ok(()));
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
    fn test_cuda_compute_capability_new() {
        let capability = CudaComputeCapability::new(12, 1);
        assert_eq!(capability.major(), 12);
        assert_eq!(capability.minor(), 1);
        assert_eq!(capability.to_string(), "12.1");
        assert_eq!(format!("{capability:?}"), "CudaComputeCapability { major: 12, minor: 1 }");
    }

    #[cfg(feature = "cutile")]
    #[test]
    fn test_cuda_compute_capability_architecture() {
        assert_eq!(CudaComputeCapability::new(12, 1).architecture(), "sm_121");
    }

    #[test]
    fn test_cuda_compute_capability_number() {
        assert_eq!(CudaComputeCapability::new(12, 1).number(), 121);
    }

    #[test]
    fn test_cuda_target_architecture_parse() {
        assert_eq!(CudaTargetArchitecture::parse("sm_100"), Some(CudaTargetArchitecture::Real(100)));
        assert_eq!(CudaTargetArchitecture::parse("compute_90"), Some(CudaTargetArchitecture::Virtual(90)));
        assert_eq!(CudaTargetArchitecture::parse("sm_90a"), Some(CudaTargetArchitecture::Restricted(90)));
        assert_eq!(CudaTargetArchitecture::parse("compute_120f"), Some(CudaTargetArchitecture::Restricted(120)));
        for target in ["sm_", "sm_90A", "sm_9_0", "gfx942", "sm_99999999999999"] {
            assert_eq!(CudaTargetArchitecture::parse(target), None);
        }
    }

    #[test]
    fn test_cuda_target_architecture_number() {
        for target in [
            CudaTargetArchitecture::Real(90),
            CudaTargetArchitecture::Virtual(90),
            CudaTargetArchitecture::Restricted(90),
        ] {
            assert_eq!(target.number(), 90);
        }
    }

    #[test]
    fn test_cuda_kernel_content_address_new() {
        let address = CudaKernelContentAddress::new(CudaArtifactFormat::Cubin, b"abc", "kernel", 0);
        assert_eq!(address, CudaKernelContentAddress::new(CudaArtifactFormat::Cubin, b"abc", "kernel", 0));
        assert_ne!(address, CudaKernelContentAddress::new(CudaArtifactFormat::Ptx, b"abc", "kernel", 0));
        assert_ne!(address, CudaKernelContentAddress::new(CudaArtifactFormat::Cubin, b"abd", "kernel", 0));
        assert_ne!(address, CudaKernelContentAddress::new(CudaArtifactFormat::Cubin, b"abc", "other", 0));
        assert_ne!(address, CudaKernelContentAddress::new(CudaArtifactFormat::Cubin, b"abc", "kernel", 128));
        assert_ne!(
            CudaKernelContentAddress::new(CudaArtifactFormat::Cubin, b"ab", "c", 0),
            CudaKernelContentAddress::new(CudaArtifactFormat::Cubin, b"a", "bc", 0),
        );
        assert_eq!(HashMap::from([(address, 7)]).get(&address), Some(&7));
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
    }

    #[test]
    fn test_cubin_elf_architecture_rejects_unknown_abi() {
        let mut image = test_cubin(90, &[]);
        image[8] = 9;
        assert!(matches!(cubin_elf_architecture(&image), Err(Error::InvalidArgument { message, .. })
            if message == "unsupported CUDA cubin ELF ABI version `9`"));
    }

    #[test]
    fn test_cubin_elf_architecture_os_abi() {
        let mut image = test_cubin(90, &[]);
        image[7] = 0;
        assert!(matches!(cubin_elf_architecture(&image), Err(Error::InvalidArgument { message, .. })
            if message == "unsupported CUDA cubin ELF OS ABI `0x00` for ABI version `7`"));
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
        image[124..128].copy_from_slice(&1u32.to_le_bytes());
        image[144..152].copy_from_slice(&184u64.to_le_bytes());
        image[152..160].copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(cubin_elf_architecture(&image), Ok(90));
        assert!(matches!(cubin_elf_architecture(&image[..119]), Err(Error::InvalidArgument { message, .. })
            if message == "CUDA cubin ELF program header table exceeds the image"));
        assert!(matches!(cubin_elf_architecture(&image[..184]), Err(Error::InvalidArgument { message, .. })
            if message == "CUDA cubin ELF segment exceeds the image"));

        // A zero-sized segment consumes no file bytes. Its section must still fit in the file.
        image[96..104].fill(0);
        assert!(matches!(cubin_elf_architecture(&image[..183]), Err(Error::InvalidArgument { message, .. })
            if message == "CUDA cubin ELF section header table exceeds the image"));
        assert!(matches!(cubin_elf_architecture(&image[..184]), Err(Error::InvalidArgument { message, .. })
            if message == "CUDA cubin ELF section exceeds the image"));
        image[144..152].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(cubin_elf_architecture(&image), Err(Error::InvalidArgument { message, .. })
            if message == "CUDA cubin ELF section exceeds the image"));

        // SHT_NOBITS takes space only in memory.
        image[124..128].copy_from_slice(&8u32.to_le_bytes());
        assert_eq!(cubin_elf_architecture(&image[..184]), Ok(90));
        image[58..60].copy_from_slice(&8u16.to_le_bytes());
        assert!(matches!(cubin_elf_architecture(&image), Err(Error::InvalidArgument { message, .. })
            if message == "invalid CUDA cubin ELF section header table offset or entry size"));
    }

    #[test]
    fn test_cubin_elf_architecture_extended_numbering() {
        let mut image = test_cubin(90, &[0; 64]);
        image[40..48].copy_from_slice(&64u64.to_le_bytes());
        image[58..60].copy_from_slice(&64u16.to_le_bytes());
        // Section zero's sh_size carries the extended section count.
        image[96..104].copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(cubin_elf_architecture(&image), Ok(90));
        image[96..104].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(matches!(cubin_elf_architecture(&image), Err(Error::InvalidArgument { message, .. })
            if message == "CUDA cubin ELF section header table exceeds the image"));
    }
}
