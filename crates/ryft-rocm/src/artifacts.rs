//! AMD HSA code objects and the resources required to launch them.
//!
//! [`RocmKernelArtifact::new`] checks a compiler's image, kernel entry and pointer arguments against the ELF symbol
//! tables, loadable segments, kernel descriptor and AMDGPU metadata. The resulting artifact owns the image. Calls to
//! [`RocmKernelArtifact::with_launch_dimensions`] share the image and its digest while rechecking the grid and block
//! limits. The [launcher](crate::RocmKernelLauncher) can reuse a loaded function across these variants.

use std::ffi::CStr;
use std::fmt::{Debug, Formatter};
use std::sync::Arc;

use sha2::{Digest, Sha256};

use crate::Error;

/// Maximum number of pointer arguments accepted by the artifact and packed by the HIP driver.
pub(crate) const MAXIMUM_PARAMETER_COUNT: usize = 64;

/// Physical grid, threads per block and additional shared memory in the GPU's local data share (LDS).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RocmKernelLaunchDimensions {
    /// Number of thread blocks along each axis.
    grid: [u32; 3],

    /// Threads in each block dimension.
    block: [u32; 3],

    /// Dynamic shared memory added to the native kernel's static LDS allocation.
    dynamic_shared_memory_bytes: u32,
}

impl RocmKernelLaunchDimensions {
    /// Creates launch dimensions from block counts, threads per block and dynamic shared memory in bytes. The compiler
    /// supplies the dynamic allocation separately from the static LDS recorded in the kernel descriptor.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] for a zero grid or block dimension, more than 1024 threads per block,
    /// or a total thread count along an axis that exceeds HIP's 32-bit limit.
    pub fn new(grid: [u32; 3], block: [u32; 3], dynamic_shared_memory_bytes: u32) -> Result<Self, Error> {
        let threads = block.iter().try_fold(1u32, |total, value| total.checked_mul(*value));
        if grid.contains(&0)
            || block.contains(&0)
            || threads.is_none_or(|threads| threads > 1024)
            || grid.iter().zip(block).any(|(grid, block)| grid.checked_mul(block).is_none())
        {
            return Err(Error::invalid_argument("invalid rocm grid or thread-block dimensions"));
        }

        Ok(Self { grid, block, dynamic_shared_memory_bytes })
    }

    /// Returns the number of thread blocks along each axis.
    pub fn grid(self) -> [u32; 3] {
        self.grid
    }

    /// Returns the thread-block dimensions.
    pub fn block(self) -> [u32; 3] {
        self.block
    }

    /// Returns additional dynamic shared memory in bytes.
    pub fn dynamic_shared_memory_bytes(self) -> u32 {
        self.dynamic_shared_memory_bytes
    }
}

/// An immutable AMD HSA code object with one ordinary kernel in its [AMDGPU metadata].
///
/// The supported XLA ABI uses code object version 5, metadata version 1.2 and wavefronts of 64 threads. Each argument
/// is a 64-bit pointer to global memory. The metadata must specify unsigned `.sgpr_count` and `.vgpr_count` values and
/// set `.uses_dynamic_stack` to `false`. Initializers, finalizers, hidden arguments, managed globals and device enqueue
/// handles are unsupported.
///
/// [AMDGPU metadata]: https://llvm.org/docs/AMDGPUUsage.html#code-object-v5-metadata
#[derive(Clone)]
pub struct RocmKernelArtifact {
    /// Immutable native image shared by launch variants.
    image: Arc<[u8]>,

    /// Exported function selected for launch.
    entry_name: String,

    /// Exact base AMD architecture recorded in the ELF header.
    target: String,

    /// Number of ordinary native pointer arguments.
    parameter_count: usize,

    /// Geometry and additional dynamic LDS for each invocation.
    launch_dimensions: RocmKernelLaunchDimensions,

    /// Image and selected symbol identity, independent of per-invocation geometry.
    content_hash: [u8; 32],

    /// ELF architecture and feature requirements.
    flags: u32,

    /// Maximum number of blocks on each grid axis. An unconstrained axis allows any representable count.
    maximum_grid: [u32; 3],

    /// Native workgroup upper bound encoded in the metadata.
    maximum_threads: u32,

    /// Exact native workgroup dimensions when the compiler supplies them.
    required_block: Option<[u32; 3]>,
}

impl RocmKernelArtifact {
    /// Checks the exported kernel and its descriptor against the requested target, pointer count and launch dimensions.
    /// Pass the base architecture as `target` (i.e., `gfx908`, `gfx90a` or `gfx942`). The metadata target must use
    /// XLA's `amdgcn-unknown-amdhsa-amdgiz-` prefix and agree with the ELF header's architecture and explicit XNACK
    /// and SRAM ECC requirements. The launcher checks these against the device.
    ///
    /// Only launch trusted compiler output. Structural checks cannot establish what the code does with the pointers or
    /// which grid, block and dynamic shared memory settings are safe. Use the compiler's launch dimensions even when
    /// the image records only an upper bound on the number of threads per block.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if the image exceeds 64 MiB, the entry is not an ASCII identifier, the
    /// parameter count is outside `1..=64`, the image fails the ELF or ABI checks, or the grid or block dimensions
    /// violate the constraints in the image.
    pub fn new(
        image: Arc<[u8]>,
        entry_name: impl Into<String>,
        target: impl Into<String>,
        parameter_count: usize,
        launch_dimensions: RocmKernelLaunchDimensions,
    ) -> Result<Self, Error> {
        let entry_name = entry_name.into();
        let target = target.into();

        if image.len() > 64 * 1024 * 1024
            || !(1..=MAXIMUM_PARAMETER_COUNT).contains(&parameter_count)
            || !entry_name.as_bytes().first().is_some_and(|byte| byte.is_ascii_alphabetic() || *byte == b'_')
            || !entry_name.bytes().all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        {
            return Err(Error::invalid_argument("invalid rocm artifact size, entry name or argument count"));
        }

        let elf = Elf { bytes: &image };
        let flags = elf.validate_header(&target)?;
        let (function, descriptor, note) = elf.entry(&entry_name)?;
        elf.validate_segments(&function, &descriptor, note)?;

        let metadata = Metadata::decode(note)?;
        let kernel = metadata.validate_kernel(&target, flags, &entry_name, parameter_count)?;
        elf.validate_descriptor(&function, &descriptor, kernel)?;
        let maximum_grid = kernel.grid_limits()?;
        let (maximum_threads, required_block) = kernel.workgroup_limits()?;

        let mut hash = Sha256::new();
        hash.update(&image);
        hash.update(entry_name.as_bytes());

        let artifact = Self {
            image,
            entry_name,
            target,
            parameter_count,
            launch_dimensions,
            content_hash: hash.finalize().into(),
            flags,
            maximum_grid,
            maximum_threads,
            required_block,
        };

        artifact.validate_dimensions(launch_dimensions)?;
        Ok(artifact)
    }

    /// Shares the image and its cached digest with a new invocation of the same kernel.
    ///
    /// Use only dimensions supported by the compiled program and its buffers. A change to the grid can affect the
    /// addresses the kernel accesses, and the image may omit the exact block size and dynamic LDS it requires.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if the grid or block exceeds the kernel's limits or the block differs from an
    /// exact workgroup size recorded in its metadata.
    pub fn with_launch_dimensions(&self, dimensions: RocmKernelLaunchDimensions) -> Result<Self, Error> {
        self.validate_dimensions(dimensions)?;
        Ok(Self { launch_dimensions: dimensions, ..self.clone() })
    }

    /// Returns the immutable HSACO image.
    pub fn image(&self) -> &[u8] {
        &self.image
    }

    /// Returns the selected exported function name.
    pub fn entry_name(&self) -> &str {
        &self.entry_name
    }

    /// Returns the ELF's base AMD architecture.
    pub fn target(&self) -> &str {
        &self.target
    }

    /// Returns the number of compiler-established pointer arguments.
    pub fn parameter_count(&self) -> usize {
        self.parameter_count
    }

    /// Returns invocation geometry and dynamic shared memory.
    pub fn launch_dimensions(&self) -> RocmKernelLaunchDimensions {
        self.launch_dimensions
    }

    /// Returns the SHA-256 digest of the image followed by the entry name. The launcher uses this digest to share a
    /// loaded function across launch dimensions on the same device.
    pub fn content_hash(&self) -> [u8; 32] {
        self.content_hash
    }

    /// Shares the exact allocation passed to HIP so its code object reader can outlive the artifact.
    pub(super) fn shared_image(&self) -> Arc<[u8]> {
        Arc::clone(&self.image)
    }

    /// Validates the device architecture and the image's XNACK and SRAM ECC requirements before cache insertion.
    pub(crate) fn validate_device(&self, architecture: &str) -> Result<(), Error> {
        let mut features = architecture.split(':');
        if features.next() != Some(&self.target) {
            return Err(Error::invalid_argument("rocm device architecture does not match the artifact"));
        }

        for expected in Elf::required_features(self.flags) {
            if !features.clone().any(|feature| feature == expected) {
                return Err(Error::invalid_argument(format!("rocm device does not satisfy `{expected}`")));
            }
        }

        Ok(())
    }

    /// Checks both the number of workgroups and the threads within each workgroup.
    fn validate_dimensions(&self, dimensions: RocmKernelLaunchDimensions) -> Result<(), Error> {
        if dimensions.grid().into_iter().zip(self.maximum_grid).any(|(count, limit)| count > limit) {
            return Err(Error::invalid_argument("rocm grid exceeds native workgroup limits"));
        }

        if dimensions.block().into_iter().product::<u32>() > self.maximum_threads
            || self.required_block.is_some_and(|required| required != dimensions.block())
        {
            return Err(Error::invalid_argument("rocm launch does not satisfy native workgroup requirements"));
        }
        Ok(())
    }
}

impl Debug for RocmKernelArtifact {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RocmKernelArtifact")
            .field("image_bytes", &self.image.len())
            .field("entry_name", &self.entry_name)
            .field("target", &self.target)
            .field("parameter_count", &self.parameter_count)
            .field("launch_dimensions", &self.launch_dimensions)
            .field("content_hash", &self.content_hash)
            .finish_non_exhaustive()
    }
}

/// Virtual and file ranges of a selected ELF symbol.
#[derive(PartialEq, Eq)]
struct ElfSymbol {
    /// Address in the loaded object before relocation.
    address: u64,

    /// Exclusive end address of the definition.
    end: u64,

    /// Position in the image according to the defining section.
    offset: usize,
}

/// Checked integer and range access into one ELF image.
struct Elf<'o> {
    /// Complete immutable file contents.
    bytes: &'o [u8],
}

impl<'o> Elf<'o> {
    /// ELF symbol type for a data object, including a kernel descriptor.
    const STT_OBJECT: u8 = 1;

    /// Checks the AMD HSA ELF64 header and returns the architecture and feature flags.
    fn validate_header(&self, target: &str) -> Result<u32, Error> {
        const ELF_TYPE_SHARED_OBJECT: u64 = 3;
        const ELF_MACHINE_AMDGPU: u64 = 224;
        const ELF64_HEADER_SIZE: u64 = 64;

        if self.range(0, 9)? != b"\x7fELF\x02\x01\x01\x40\x03"
            || self.number(16, 2)? != ELF_TYPE_SHARED_OBJECT
            || self.number(18, 2)? != ELF_MACHINE_AMDGPU
            || self.number(20, 4)? != 1
            || self.number(52, 2)? != ELF64_HEADER_SIZE
        {
            return Err(Error::invalid_argument("expected an AMD HSA little-endian ELF64 code object v5"));
        }

        let flags = self.number(48, 4)? as u32;
        let architecture = match flags & 0xff {
            0x30 => "gfx908",
            0x3f => "gfx90a",
            0x4c => "gfx942",
            _ => return Err(Error::invalid_argument("unsupported rocm ELF architecture")),
        };

        if target != architecture || flags & !0xfff != 0 {
            return Err(Error::invalid_argument("rocm target does not match the ELF architecture or feature flags"));
        }
        Ok(flags)
    }

    /// Returns explicit requirements in [canonical target ID order]. The two-bit ELF fields encode unsupported, any,
    /// off or on in that order.
    ///
    /// [canonical target ID order]: https://llvm.org/docs/AMDGPUUsage.html#target-id
    fn required_features(flags: u32) -> impl Iterator<Item = &'static str> {
        [(10, "sramecc-", "sramecc+"), (8, "xnack-", "xnack+")].into_iter().filter_map(
            move |(shift, disabled, enabled)| match (flags >> shift) & 3 {
                2 => Some(disabled),
                3 => Some(enabled),
                _ => None,
            },
        )
    }

    /// Resolves the entry, its descriptor and the single AMDGPU metadata note from the section table.
    fn entry(&self, entry_name: &str) -> Result<(ElfSymbol, ElfSymbol, &'o [u8]), Error> {
        const SECTION_HEADER_SIZE: usize = 64;
        const SYMBOL_SIZE: usize = 24;
        const SHT_SYMTAB: u64 = 2;
        const SHT_STRTAB: u64 = 3;
        const SHT_NOTE: u64 = 7;
        const SHT_NOBITS: u64 = 8;
        const SHT_DYNSYM: u64 = 11;
        const MANAGED_MARKER: &[u8] = b".managed";

        let table = self.usize(40, 8)?;
        let count = self.usize(60, 2)?;
        if !(1..=4096).contains(&count) || self.usize(58, 2)? != SECTION_HEADER_SIZE {
            return Err(Error::invalid_argument("unsupported rocm ELF table dimensions"));
        }
        self.range(table, count * SECTION_HEADER_SIZE)?;

        let mut function = None;
        let mut descriptor = None;
        let mut metadata = None;

        for index in 0..count {
            let section = table + index * SECTION_HEADER_SIZE;
            let kind = self.number(section + 4, 4)?;
            if kind == SHT_NOBITS {
                continue;
            }

            let offset = self.usize(section + 24, 8)?;
            let length = self.usize(section + 32, 8)?;
            self.range(offset, length)?;

            if kind == SHT_NOTE {
                self.read_notes(offset, length, &mut metadata)?;
                continue;
            }

            if !matches!(kind, SHT_SYMTAB | SHT_DYNSYM) {
                continue;
            }

            let linked = self.usize(section + 40, 4)?;
            if linked >= count || self.usize(section + 56, 8)? != SYMBOL_SIZE || !length.is_multiple_of(SYMBOL_SIZE) {
                return Err(Error::invalid_argument("invalid rocm ELF symbol table"));
            }

            let strings = table + linked * SECTION_HEADER_SIZE;
            if self.number(strings + 4, 4)? != SHT_STRTAB {
                return Err(Error::invalid_argument("invalid rocm ELF string table"));
            }

            let names = self.range(self.usize(strings + 24, 8)?, self.usize(strings + 32, 8)?)?;
            if names.last() != Some(&0) {
                return Err(Error::invalid_argument("unterminated rocm ELF symbol name"));
            }

            for symbol in (offset..offset + length).step_by(SYMBOL_SIZE) {
                let name = names
                    .get(self.usize(symbol, 4)?..)
                    .filter(|name| !name.is_empty())
                    .ok_or_else(|| Error::invalid_argument("invalid rocm ELF symbol name"))?;

                let suffix = name.strip_prefix(entry_name.as_bytes()).unwrap_or_default();
                let is_function = suffix.starts_with(b"\0");
                if !is_function && !suffix.starts_with(b".kd\0") {
                    // HIP initializes managed globals on the default stream and can wait on other streams at unload.
                    if self.bytes[symbol + 4] & 0xf == Self::STT_OBJECT {
                        // The string table ends in a NUL, so every non-empty suffix contains a terminator.
                        let name = CStr::from_bytes_until_nul(name).unwrap().to_bytes();
                        if name.windows(MANAGED_MARKER.len()).any(|part| part == MANAGED_MARKER) {
                            return Err(Error::invalid_argument("rocm managed globals are unsupported"));
                        }
                    }
                    continue;
                }

                // The static and dynamic symbol tables can export the same kernel. Both must describe the same bytes.
                let owner = self.usize(symbol + 6, 2)?;
                if owner == 0 || owner >= count {
                    return Err(Error::invalid_argument("rocm entry symbols must be global definitions"));
                }

                let definition = self.validate_symbol(symbol, table + owner * SECTION_HEADER_SIZE, is_function)?;
                let selected = if is_function { &mut function } else { &mut descriptor };
                if selected.as_ref().is_some_and(|previous| previous != &definition) {
                    return Err(Error::invalid_argument("conflicting rocm entry symbols"));
                }
                *selected = Some(definition);
            }
        }

        let (Some(function), Some(descriptor)) = (function, descriptor) else {
            return Err(Error::invalid_argument("rocm entry function or kernel descriptor is missing"));
        };
        let metadata = metadata.ok_or_else(|| Error::invalid_argument("rocm AMDGPU metadata is missing"))?;
        Ok((function, descriptor, metadata))
    }

    /// Checks that the selected global definition belongs to an allocated section and satisfies AMDGPU alignment.
    fn validate_symbol(&self, symbol: usize, section: usize, is_function: bool) -> Result<ElfSymbol, Error> {
        const SHT_PROGBITS: u64 = 1;
        const SHF_ALLOC: u64 = 2;
        const SHF_EXECINSTR: u64 = 4;
        const STB_GLOBAL: u8 = 1;
        const STT_FUNC: u8 = 2;

        let information = self.bytes[symbol + 4];
        if information >> 4 != STB_GLOBAL {
            return Err(Error::invalid_argument("rocm entry symbols must be global definitions"));
        }

        let address = self.number(symbol + 8, 8)?;
        let size = self.number(symbol + 16, 8)?;
        let end = address.checked_add(size).ok_or_else(|| Error::invalid_argument("rocm ELF symbol range overflow"))?;
        let flags = self.number(section + 8, 8)?;
        let start = self.number(section + 16, 8)?;
        let limit = start
            .checked_add(self.number(section + 32, 8)?)
            .ok_or_else(|| Error::invalid_argument("rocm ELF symbol range overflow"))?;

        if self.number(section + 4, 4)? != SHT_PROGBITS
            || flags & SHF_ALLOC == 0
            || size == 0
            || address < start
            || end > limit
        {
            return Err(Error::invalid_argument("invalid rocm entry symbol section or range"));
        }

        let symbol_type = information & 0xf;
        if is_function {
            if symbol_type != STT_FUNC || flags & SHF_EXECINSTR == 0 || !address.is_multiple_of(256) {
                return Err(Error::invalid_argument("invalid rocm entry function symbol"));
            }
        } else if symbol_type != Self::STT_OBJECT || size != 64 || !address.is_multiple_of(64) {
            return Err(Error::invalid_argument("invalid rocm kernel descriptor symbol"));
        }

        let offset = self
            .number(section + 24, 8)?
            .checked_add(address - start)
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or_else(|| Error::invalid_argument("rocm ELF symbol range overflow"))?;

        Ok(ElfSymbol { address, end, offset })
    }

    /// Ensures HIP loads the same bytes that were checked through the section table. A segment's zero-filled tail
    /// cannot supply any part of the code or descriptor.
    fn validate_segments(
        &self,
        function: &ElfSymbol,
        descriptor: &ElfSymbol,
        section_note: &[u8],
    ) -> Result<(), Error> {
        const PROGRAM_HEADER_SIZE: usize = 56;
        const PT_LOAD: u64 = 1;
        const PT_NOTE: u64 = 4;
        const PF_X: u64 = 1;
        const PF_R: u64 = 4;

        let table = self.usize(32, 8)?;
        let count = self.usize(56, 2)?;
        if !(1..=128).contains(&count) || self.usize(54, 2)? != PROGRAM_HEADER_SIZE {
            return Err(Error::invalid_argument("unsupported rocm ELF table dimensions"));
        }
        self.range(table, count * PROGRAM_HEADER_SIZE)?;

        let mut executable = false;
        let mut readable = false;
        let mut metadata = None;

        for index in 0..count {
            let header = table + index * PROGRAM_HEADER_SIZE;
            let offset = self.usize(header + 8, 8)?;
            let file_size = self.usize(header + 32, 8)?;
            let memory_size = self.number(header + 40, 8)?;
            if memory_size < file_size as u64 {
                return Err(Error::invalid_argument("invalid rocm ELF segment size"));
            }
            self.range(offset, file_size)?;

            let kind = self.number(header, 4)?;
            if kind == PT_NOTE {
                self.read_notes(offset, file_size, &mut metadata)?;
                continue;
            }

            if kind != PT_LOAD || memory_size == 0 {
                continue;
            }

            let flags = self.number(header + 4, 4)?;
            let start = self.number(header + 16, 8)?;
            let end = start
                .checked_add(memory_size)
                .ok_or_else(|| Error::invalid_argument("rocm ELF segment range overflow"))?;

            for (symbol, permission, mapped) in [(function, PF_X, &mut executable), (descriptor, PF_R, &mut readable)] {
                if symbol.address >= end || symbol.end <= start {
                    continue;
                }

                // Every overlapping segment must map the entire symbol, including its last byte.
                if flags & permission == 0
                    || symbol.address < start
                    || symbol.end - start > file_size as u64
                    || (symbol.offset as u64).checked_sub(offset as u64) != Some(symbol.address - start)
                {
                    return Err(Error::invalid_argument("invalid rocm ELF load mapping for kernel symbol"));
                }
                *mapped = true;
            }
        }

        if !executable || !readable {
            return Err(Error::invalid_argument("missing rocm ELF load mapping for kernel symbol"));
        }

        // HIP's metadata reader prefers program notes and falls back to sections. Both tables usually point to the same
        // payload. When they do not, check agreement before decoding it once.
        if metadata.is_some_and(|note| !std::ptr::eq(note, section_note) && note != section_note) {
            return Err(Error::invalid_argument("conflicting rocm AMDGPU metadata notes"));
        }

        Ok(())
    }

    /// Reads aligned ELF notes, permitting one AMDGPU metadata payload per table.
    fn read_notes(&self, offset: usize, length: usize, metadata: &mut Option<&'o [u8]>) -> Result<(), Error> {
        const NT_AMDGPU_METADATA: u64 = 32;

        let mut position = offset;
        while position < offset + length {
            let name_size = self.usize(position, 4)?;
            let value_size = self.usize(position + 4, 4)?;
            let kind = self.number(position + 8, 4)?;

            // Check each range against the bounded file before rounding its size up to a multiple of four bytes.
            let name = self.range(position + 12, name_size)?;
            let value_offset = position + 12 + name_size.next_multiple_of(4);
            let value = self.range(value_offset, value_size)?;
            position = value_offset + value_size.next_multiple_of(4);
            if position > offset + length {
                return Err(Error::invalid_argument("rocm ELF note exceeds its section"));
            }

            if name == b"AMDGPU\0" && kind == NT_AMDGPU_METADATA {
                if metadata.is_some() || value_size > 64 * 1024 {
                    return Err(Error::invalid_argument("invalid rocm metadata count or size"));
                }

                *metadata = Some(value);
            }
        }

        Ok(())
    }

    /// HIP uses the native [kernel descriptor] for the entry address and resources. Verify that the metadata describes
    /// the same kernel, including wavefront size and dynamic stack use.
    ///
    /// [kernel descriptor]: https://llvm.org/docs/AMDGPUUsage.html#code-object-v3-kernel-descriptor
    fn validate_descriptor(
        &self,
        function: &ElfSymbol,
        descriptor: &ElfSymbol,
        kernel: &Metadata<'_>,
    ) -> Result<(), Error> {
        const ENABLE_WAVEFRONT_SIZE32: u64 = 1 << 10;
        const USES_DYNAMIC_STACK: u64 = 1 << 11;

        let offset = descriptor.offset;
        let entry_offset = self.number(offset + 16, 8)? as i64;
        if descriptor.address.checked_add_signed(entry_offset) != Some(function.address)
            || self.number(offset, 4)? != kernel.field(".group_segment_fixed_size")?.number()?
            || self.number(offset + 4, 4)? != kernel.field(".private_segment_fixed_size")?.number()?
            || self.number(offset + 8, 4)? != kernel.field(".kernarg_segment_size")?.number()?
            || self.number(offset + 56, 2)? & (ENABLE_WAVEFRONT_SIZE32 | USES_DYNAMIC_STACK) != 0
        {
            return Err(Error::invalid_argument("rocm kernel descriptor contradicts its metadata"));
        }

        Ok(())
    }

    /// Returns a bounded file range with overflow checked before indexing.
    fn range(&self, offset: usize, length: usize) -> Result<&'o [u8], Error> {
        self.bytes
            .get(offset..offset.checked_add(length).ok_or_else(|| Error::invalid_argument("rocm ELF range overflow"))?)
            .ok_or_else(|| Error::invalid_argument("truncated rocm ELF range"))
    }

    /// Decodes one little-endian integer field of at most eight bytes.
    fn number(&self, offset: usize, length: usize) -> Result<u64, Error> {
        let mut result = [0; 8];
        result[..length].copy_from_slice(self.range(offset, length)?);
        Ok(u64::from_le_bytes(result))
    }

    /// Converts an ELF file offset or length to the host's checked indexing type.
    fn usize(&self, offset: usize, length: usize) -> Result<usize, Error> {
        usize::try_from(self.number(offset, length)?)
            .map_err(|_| Error::invalid_argument("rocm ELF offset is not representable"))
    }
}

/// MessagePack values supported by the bounded AMDGPU metadata decoder.
#[derive(Debug, PartialEq)]
enum Metadata<'o> {
    Number(u64),
    Text(&'o str),
    Boolean(bool),
    Array(Vec<Self>),
    Map(Vec<(&'o str, Self)>),
}

impl<'o> Metadata<'o> {
    /// Decodes exactly one MessagePack value from the AMDGPU note.
    fn decode(bytes: &'o [u8]) -> Result<Self, Error> {
        let mut decoder = MetadataDecoder { bytes, position: 0, nodes: 0 };
        let metadata = decoder.value(0)?;
        if decoder.position != bytes.len() {
            return Err(Error::invalid_argument("trailing rocm metadata bytes"));
        }

        Ok(metadata)
    }

    /// Selects the sole kernel in the note and checks its execution and global pointer ABI.
    fn validate_kernel(
        &self,
        target: &str,
        flags: u32,
        entry_name: &str,
        parameter_count: usize,
    ) -> Result<&Self, Error> {
        if self.field("amdhsa.version")?.array()? != [Self::Number(1), Self::Number(2)] {
            return Err(Error::invalid_argument("unsupported rocm metadata version"));
        }

        let mut components = self.field("amdhsa.target")?.text()?.split(':');
        if components.next().unwrap().strip_prefix("amdgcn-unknown-amdhsa-amdgiz-") != Some(target)
            || !components.eq(Elf::required_features(flags))
        {
            return Err(Error::invalid_argument(
                "rocm metadata target does not match the ELF architecture or features",
            ));
        }

        let [kernel] = self.field("amdhsa.kernels")?.array()? else {
            return Err(Error::invalid_argument("expected one rocm metadata kernel"));
        };

        // HIP can dispatch initializers and finalizers during module load or unload without our pointer arguments.
        if !matches!(kernel.optional_field(".kind")?, None | Some(Self::Text("normal"))) {
            return Err(Error::invalid_argument("unsupported rocm kernel kind"));
        }

        // A device enqueue symbol asks HIP to initialize a runtime handle in device memory during loading.
        if kernel.optional_field(".device_enqueue_symbol")?.is_some() {
            return Err(Error::invalid_argument("rocm device enqueue is unsupported"));
        }

        // HIP reads both register counts from the metadata. The descriptor encodes allocation granules instead.
        kernel.field(".sgpr_count")?.number()?;
        kernel.field(".vgpr_count")?.number()?;

        if kernel.field(".name")?.text()? != entry_name
            || kernel.field(".symbol")?.text()?.strip_suffix(".kd") != Some(entry_name)
            || kernel.field(".kernarg_segment_size")?.number()? != parameter_count as u64 * 8
            || kernel.field(".kernarg_segment_align")?.number()? != 8
            || kernel.field(".wavefront_size")?.number()? != 64
            || kernel.field(".uses_dynamic_stack")? != &Metadata::Boolean(false)
        {
            return Err(Error::invalid_argument("unsupported rocm kernel argument or execution ABI"));
        }

        let arguments = kernel.field(".args")?.array()?;
        if arguments.len() != parameter_count {
            return Err(Error::invalid_argument("unsupported rocm hidden or extra arguments"));
        }

        for (index, argument) in arguments.iter().enumerate() {
            if argument.field(".offset")?.number()? != index as u64 * 8
                || argument.field(".size")?.number()? != 8
                || argument.field(".address_space")?.text()? != "global"
                || argument.field(".value_kind")?.text()? != "global_buffer"
            {
                return Err(Error::invalid_argument("unsupported rocm pointer argument layout"));
            }
        }

        Ok(kernel)
    }

    /// Reads independently optional bounds emitted for LLVM's [`amdgpu-max-num-workgroups`] attribute.
    ///
    /// [`amdgpu-max-num-workgroups`]: https://llvm.org/docs/AMDGPUUsage.html#llvm-ir-attributes
    fn grid_limits(&self) -> Result<[u32; 3], Error> {
        let mut limits = [None; 3];
        for (name, value) in self.fields()? {
            // LLVM emits `workgroups` but the AMDGPU metadata specification spells it `work_groups`.
            let axis = match *name {
                ".max_num_workgroups_x" | ".max_num_work_groups_x" => 0,
                ".max_num_workgroups_y" | ".max_num_work_groups_y" => 1,
                ".max_num_workgroups_z" | ".max_num_work_groups_z" => 2,
                _ => continue,
            };

            let limit = u32::try_from(value.number()?)
                .map_err(|_| Error::invalid_argument("invalid rocm native grid limit"))?;
            if limits[axis].replace(limit).is_some_and(|previous| previous != limit) {
                return Err(Error::invalid_argument("conflicting rocm native grid limits"));
            }
        }

        Ok(limits.map(|limit| limit.unwrap_or(u32::MAX)))
    }

    /// Reads the flat limit and the optional exact block dimensions. The all-zero default in the
    /// [AMDGPU metadata](https://llvm.org/docs/AMDGPUUsage.html#code-object-v3-metadata) imposes no exact shape.
    fn workgroup_limits(&self) -> Result<(u32, Option<[u32; 3]>), Error> {
        let maximum = u32::try_from(self.field(".max_flat_workgroup_size")?.number()?)
            .map_err(|_| Error::invalid_argument("invalid rocm native workgroup limit"))?;
        if !(1..=1024).contains(&maximum) {
            return Err(Error::invalid_argument("invalid rocm native workgroup limit"));
        }

        let Some(required) = self.optional_field(".reqd_workgroup_size")? else {
            return Ok((maximum, None));
        };
        let [x, y, z] = required.array()? else {
            return Err(Error::invalid_argument("invalid rocm required workgroup size"));
        };

        let dimensions = [x.number()?, y.number()?, z.number()?];
        if dimensions == [0; 3] {
            return Ok((maximum, None));
        }

        if dimensions.iter().any(|&value| value == 0 || value > u64::from(maximum)) {
            return Err(Error::invalid_argument("invalid rocm required workgroup size"));
        }

        Ok((maximum, Some(dimensions.map(|value| value as u32))))
    }

    /// Looks up a mandatory named metadata field.
    fn field(&self, name: &str) -> Result<&Self, Error> {
        self.optional_field(name)?
            .ok_or_else(|| Error::invalid_argument(format!("missing rocm metadata field `{name}`")))
    }

    /// Looks up an optional named metadata field.
    fn optional_field(&self, name: &str) -> Result<Option<&Self>, Error> {
        Ok(self.fields()?.iter().find(|(key, _)| *key == name).map(|(_, value)| value))
    }

    /// Extracts the fields of a metadata map.
    fn fields(&self) -> Result<&[(&'o str, Self)], Error> {
        match self {
            Self::Map(fields) => Ok(fields),
            _ => Err(Error::invalid_argument("expected a rocm metadata map")),
        }
    }

    /// Extracts an unsigned numeric metadata value.
    fn number(&self) -> Result<u64, Error> {
        match self {
            Self::Number(value) => Ok(*value),
            _ => Err(Error::invalid_argument("expected a rocm metadata integer")),
        }
    }

    /// Extracts a borrowed metadata string.
    fn text(&self) -> Result<&'o str, Error> {
        match self {
            Self::Text(value) => Ok(value),
            _ => Err(Error::invalid_argument("expected a rocm metadata string")),
        }
    }

    /// Extracts a metadata sequence.
    fn array(&self) -> Result<&[Self], Error> {
        match self {
            Self::Array(value) => Ok(value),
            _ => Err(Error::invalid_argument("expected a rocm metadata array")),
        }
    }
}

/// Decodes AMDGPU metadata with bounded allocations and nesting depth.
struct MetadataDecoder<'o> {
    /// Complete bounded note payload.
    bytes: &'o [u8],

    /// Next byte to consume.
    position: usize,

    /// Total values consumed across nested containers.
    nodes: usize,
}

impl<'o> MetadataDecoder<'o> {
    /// Reads an exact number of bytes without integer overflow or allocation.
    fn bytes(&mut self, length: usize) -> Result<&'o [u8], Error> {
        let end = self
            .position
            .checked_add(length)
            .ok_or_else(|| Error::invalid_argument("rocm metadata length overflow"))?;
        let bytes = self
            .bytes
            .get(self.position..end)
            .ok_or_else(|| Error::invalid_argument("truncated rocm metadata"))?;

        self.position = end;
        Ok(bytes)
    }

    /// Decodes one big-endian unsigned MessagePack integer.
    fn number(&mut self, length: usize) -> Result<u64, Error> {
        let mut value = [0; 8];
        value[8 - length..].copy_from_slice(self.bytes(length)?);
        Ok(u64::from_be_bytes(value))
    }

    /// Decodes one value under fixed nesting, node and container limits.
    fn value(&mut self, depth: usize) -> Result<Metadata<'o>, Error> {
        const TEXT: u8 = 0;
        const ARRAY: u8 = 1;
        const MAP: u8 = 2;

        self.nodes += 1;
        if depth > 16 || self.nodes > 4096 {
            return Err(Error::invalid_argument("rocm metadata exceeds structural limits"));
        }

        let tag = self.bytes(1)?[0];
        let (kind, length) = match tag {
            0..=0x7f => return Ok(Metadata::Number(u64::from(tag))),
            0xc2 | 0xc3 => return Ok(Metadata::Boolean(tag == 0xc3)),
            0xcc..=0xcf => return Ok(Metadata::Number(self.number(1 << (tag - 0xcc))?)),
            0xa0..=0xbf => (TEXT, usize::from(tag & 31)),
            0xd9..=0xdb => (TEXT, self.number(1 << (tag - 0xd9))? as usize),
            0x90..=0x9f => (ARRAY, usize::from(tag & 15)),
            0xdc | 0xdd => (ARRAY, self.number(if tag == 0xdc { 2 } else { 4 })? as usize),
            0x80..=0x8f => (MAP, usize::from(tag & 15)),
            0xde | 0xdf => (MAP, self.number(if tag == 0xde { 2 } else { 4 })? as usize),
            _ => return Err(Error::invalid_argument("unsupported rocm metadata encoding")),
        };

        if kind == TEXT {
            return Ok(Metadata::Text(
                std::str::from_utf8(self.bytes(length)?)
                    .map_err(|_| Error::invalid_argument("rocm metadata is not UTF-8"))?,
            ));
        }

        if length > 128 || length > self.bytes.len() - self.position {
            return Err(Error::invalid_argument("rocm metadata container exceeds limits"));
        }
        if kind == ARRAY {
            return (0..length).map(|_| self.value(depth + 1)).collect::<Result<Vec<_>, _>>().map(Metadata::Array);
        }

        let mut fields = Vec::with_capacity(length);
        for _ in 0..length {
            let key = self.value(depth + 1)?.text()?;
            if fields.iter().any(|(name, _)| *name == key) {
                return Err(Error::invalid_argument("duplicate rocm metadata key"));
            }
            fields.push((key, self.value(depth + 1)?));
        }

        Ok(Metadata::Map(fields))
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use pretty_assertions::assert_eq;

    use crate::tests::{VECTOR_IMAGE, dot_artifact, vector_artifact};

    use super::*;

    // The vector fixture's `ryft_kernel.kd` starts at file offset and address 0x540 according to `llvm-readelf`.
    const DESCRIPTOR: usize = 0x540;

    // The vector fixture's last program header describes the same AMDGPU note as its first non-null section.
    const NOTE_SEGMENT: usize = 64 + 7 * 56;

    // Replacing this optional `.uniform_work_group_size` field preserves the kernel map's field count.
    const WORKGROUP_FIELD: Range<usize> = 0x3cb..0x3e5;

    /// Allows tests to change one part of the vector artifact while preserving its launch dimensions.
    fn vector(image: Arc<[u8]>, entry: &str, target: &str, arguments: usize) -> Result<RocmKernelArtifact, Error> {
        RocmKernelArtifact::new(
            image,
            entry,
            target,
            arguments,
            RocmKernelLaunchDimensions::new([1; 3], [256, 1, 1], 0).unwrap(),
        )
    }

    /// Appends a copy of the vector note with one MessagePack field replaced. Redirects the section and disables the
    /// program note so that changing the payload length preserves all symbol offsets and exercises the fallback.
    fn vector_with_metadata(field: Range<usize>, replacement: &[u8]) -> Vec<u8> {
        const NOTE_SECTION: usize = 0xc58 + 64;

        let mut image = VECTOR_IMAGE.to_vec();
        image[NOTE_SEGMENT] = 0;

        let start = image.len();
        image.extend_from_slice(&VECTOR_IMAGE[0x200..field.start]);
        image.extend_from_slice(replacement);
        image.extend_from_slice(&VECTOR_IMAGE[field.end..0x470]);

        // The descriptor length excludes the header, padded name and final alignment bytes.
        let length = image.len() - start - 20;
        image[start + 4..start + 8].copy_from_slice(&(length as u32).to_le_bytes());
        image.resize(image.len().next_multiple_of(4), 0);
        let size = image.len() - start;
        image[NOTE_SECTION + 24..NOTE_SECTION + 32].copy_from_slice(&(start as u64).to_le_bytes());
        image[NOTE_SECTION + 32..NOTE_SECTION + 40].copy_from_slice(&(size as u64).to_le_bytes());
        image
    }

    #[test]
    fn test_rocm_kernel_launch_dimensions_new() {
        assert_eq!(
            RocmKernelLaunchDimensions::new([2, 3, 1], [256, 1, 1], 4096),
            Ok(RocmKernelLaunchDimensions { grid: [2, 3, 1], block: [256, 1, 1], dynamic_shared_memory_bytes: 4096 }),
        );

        for (grid, block) in [
            ([0, 1, 1], [1; 3]),
            ([1; 3], [0, 1, 1]),
            ([1; 3], [1025, 1, 1]),
            ([u32::MAX, 1, 1], [2, 1, 1]),
            ([1; 3], [u32::MAX; 3]),
        ] {
            assert_eq!(
                RocmKernelLaunchDimensions::new(grid, block, 0),
                Err(Error::invalid_argument("invalid rocm grid or thread-block dimensions")),
            );
        }
    }

    #[test]
    fn test_rocm_kernel_launch_dimensions_grid() {
        let dimensions = RocmKernelLaunchDimensions::new([2, 3, 1], [256, 1, 1], 4096).unwrap();
        assert_eq!(dimensions.grid(), [2, 3, 1]);
    }

    #[test]
    fn test_rocm_kernel_launch_dimensions_block() {
        let dimensions = RocmKernelLaunchDimensions::new([2, 3, 1], [256, 1, 1], 4096).unwrap();
        assert_eq!(dimensions.block(), [256, 1, 1]);
    }

    #[test]
    fn test_rocm_kernel_launch_dimensions_dynamic_shared_memory_bytes() {
        let dimensions = RocmKernelLaunchDimensions::new([2, 3, 1], [256, 1, 1], 4096).unwrap();
        assert_eq!(dimensions.dynamic_shared_memory_bytes(), 4096);
    }

    #[test]
    fn test_rocm_kernel_artifact_new() {
        let vector = vector_artifact();
        assert_eq!(vector.maximum_threads, 256);
        assert_eq!(vector.required_block, None);
    }

    #[test]
    fn test_rocm_kernel_artifact_new_invalid_header() {
        let mut image = VECTOR_IMAGE.to_vec();
        image[0] = 0;
        assert!(matches!(
            vector(image.into(), "ryft_kernel", "gfx942", 3),
            Err(Error::InvalidArgument { message }) if {
                message == "expected an AMD HSA little-endian ELF64 code object v5"
            },
        ));

        let mut image = VECTOR_IMAGE.to_vec();
        image[40..48].copy_from_slice(&(usize::MAX as u64).to_le_bytes());
        assert!(matches!(
            vector(image.into(), "ryft_kernel", "gfx942", 3),
            Err(Error::InvalidArgument { message }) if message == "rocm ELF range overflow",
        ));

        assert!(matches!(
            vector(Arc::from([]), "ryft_kernel", "gfx942", 3),
            Err(Error::InvalidArgument { message }) if message == "truncated rocm ELF range",
        ));
    }

    #[test]
    fn test_rocm_kernel_artifact_new_invalid_entry_and_arguments() {
        let image: Arc<[u8]> = Arc::from(VECTOR_IMAGE);

        assert!(matches!(
            vector(Arc::clone(&image), "missing", "gfx942", 3),
            Err(Error::InvalidArgument { message }) if message == "rocm entry function or kernel descriptor is missing",
        ));
        assert!(matches!(
            vector(Arc::clone(&image), "ryft_kernel", "gfx942", 2),
            Err(Error::InvalidArgument { message }) if message == "unsupported rocm kernel argument or execution ABI",
        ));
        assert!(matches!(
            vector(Arc::clone(&image), "ryft_kernel", "gfx908", 3),
            Err(Error::InvalidArgument { message }) if {
                message == "rocm target does not match the ELF architecture or feature flags"
            },
        ));

        for (name, count) in [("invalid\0name", 3), ("ryft_kernel", 0), ("ryft_kernel", 65)] {
            assert!(matches!(
                vector(Arc::clone(&image), name, "gfx942", count),
                Err(Error::InvalidArgument { message }) if {
                    message == "invalid rocm artifact size, entry name or argument count"
                },
            ));
        }

        // Change the first argument's offset, size, address space or value kind without changing arity.
        for (field, value) in [(0x25b, 1), (0x262, 4), (0x24d, b'l'), (0x270, b'l')] {
            let mut image = VECTOR_IMAGE.to_vec();
            image[field] = value;
            assert!(matches!(
                vector(image.into(), "ryft_kernel", "gfx942", 3),
                Err(Error::InvalidArgument { message }) if message == "unsupported rocm pointer argument layout",
            ));
        }

        // The static symbol's size must agree with the definition in the dynamic symbol table.
        let mut image = VECTOR_IMAGE.to_vec();
        image[0xb88] -= 4;
        assert!(matches!(
            vector(image.into(), "ryft_kernel", "gfx942", 3),
            Err(Error::InvalidArgument { message }) if message == "conflicting rocm entry symbols",
        ));
    }

    #[test]
    fn test_rocm_kernel_artifact_new_managed_global() {
        // Keep the dynamic descriptor intact and repurpose its static symbol as a managed data object.
        let mut image = VECTOR_IMAGE.to_vec();
        image[0xc3a..0xc48].copy_from_slice(b"weight.managed");

        assert!(matches!(
            vector(image.into(), "ryft_kernel", "gfx942", 3),
            Err(Error::InvalidArgument { message }) if message == "rocm managed globals are unsupported",
        ));
    }

    #[test]
    fn test_rocm_kernel_artifact_new_load_mappings() {
        // The first two PT_LOAD headers in the vector fixture map the descriptor and code, respectively.
        const DATA: usize = 64 + 56;
        const CODE: usize = DATA + 56;

        for header in [DATA, CODE] {
            let mut image = VECTOR_IMAGE.to_vec();
            image[header] = 0;
            assert!(matches!(
                vector(image.into(), "ryft_kernel", "gfx942", 3),
                Err(Error::InvalidArgument { message }) if message == "missing rocm ELF load mapping for kernel symbol",
            ));
        }

        // Remove execute permission, shift the mapped file offset or leave the final instruction in zero-filled memory.
        for (field, value) in [(4, 4u32), (8, 0x604), (32, 132)] {
            let mut image = VECTOR_IMAGE.to_vec();
            image[CODE + field..CODE + field + 4].copy_from_slice(&value.to_le_bytes());
            assert!(matches!(
                vector(image.into(), "ryft_kernel", "gfx942", 3),
                Err(Error::InvalidArgument { message }) if message == "invalid rocm ELF load mapping for kernel symbol",
            ));
        }

        // The section alone permits 512 threads. A program note still specifying 256 must invalidate the image.
        let mut image = vector_with_metadata(0x362..0x365, b"\xcd\x02\x00");
        image[NOTE_SEGMENT] = 4;
        assert!(matches!(
            vector(image.into(), "ryft_kernel", "gfx942", 3),
            Err(Error::InvalidArgument { message }) if message == "conflicting rocm AMDGPU metadata notes",
        ));
    }

    #[test]
    fn test_rocm_kernel_artifact_new_symbol_alignment() {
        // Keep both symbol tables and the descriptor's relative entry offset consistent as the entry moves by four.
        let mut image = VECTOR_IMAGE.to_vec();
        for field in [0x490, 0xb80] {
            image[field..field + 8].copy_from_slice(&0x1604u64.to_le_bytes());
        }
        image[DESCRIPTOR + 16..DESCRIPTOR + 24].copy_from_slice(&0x10c4u64.to_le_bytes());
        assert!(matches!(
            vector(image.into(), "ryft_kernel", "gfx942", 3),
            Err(Error::InvalidArgument { message }) if message == "invalid rocm entry function symbol",
        ));

        // Move the descriptor and its section back four bytes, leaving the entry address unchanged.
        let mut image = VECTOR_IMAGE.to_vec();
        for field in [0x4a8, 0xb98, 0xc58 + 6 * 64 + 16, 0xc58 + 6 * 64 + 24] {
            image[field..field + 8].copy_from_slice(&0x53cu64.to_le_bytes());
        }
        image[DESCRIPTOR + 16..DESCRIPTOR + 24].copy_from_slice(&0x10c4u64.to_le_bytes());
        image.copy_within(DESCRIPTOR..DESCRIPTOR + 64, DESCRIPTOR - 4);
        assert!(matches!(
            vector(image.into(), "ryft_kernel", "gfx942", 3),
            Err(Error::InvalidArgument { message }) if message == "invalid rocm kernel descriptor symbol",
        ));
    }

    #[test]
    fn test_rocm_kernel_artifact_new_descriptor_mismatch() {
        // Static LDS, private memory, argument bytes, relative entry address, wavefront size and dynamic stack.
        for (field, mask) in [(0, 1), (4, 1), (8, 1), (16, 1), (57, 4), (57, 8)] {
            let mut image = VECTOR_IMAGE.to_vec();
            image[DESCRIPTOR + field] ^= mask;
            assert!(matches!(
                vector(image.into(), "ryft_kernel", "gfx942", 3),
                Err(Error::InvalidArgument { message }) if message == "rocm kernel descriptor contradicts its metadata",
            ));
        }
    }

    #[test]
    fn test_rocm_kernel_artifact_new_kernel_kind() {
        // Omitting the kind, as both compiler fixtures do, also selects a normal kernel.
        let image = vector_with_metadata(WORKGROUP_FIELD, b"\xa5.kind\xa6normal");
        let artifact = vector(image.into(), "ryft_kernel", "gfx942", 3).unwrap();
        assert_eq!(artifact.entry_name(), "ryft_kernel");

        for field in [b"\xa5.kind\xa4init", b"\xa5.kind\xa4fini", b"\xa5.kind\xa4none"] {
            let image = vector_with_metadata(WORKGROUP_FIELD, field);
            assert!(matches!(
                vector(image.into(), "ryft_kernel", "gfx942", 3),
                Err(Error::InvalidArgument { message }) if message == "unsupported rocm kernel kind",
            ));
        }
    }

    #[test]
    fn test_rocm_kernel_artifact_new_device_enqueue() {
        let image = vector_with_metadata(WORKGROUP_FIELD, b"\xb6.device_enqueue_symbol\xa8__handle");
        assert!(matches!(
            vector(image.into(), "ryft_kernel", "gfx942", 3),
            Err(Error::InvalidArgument { message }) if message == "rocm device enqueue is unsupported",
        ));
    }

    #[test]
    fn test_rocm_kernel_artifact_new_register_counts() {
        // Rename `.sgpr_count` and replace the unsigned `.vgpr_count` value with MessagePack `false` independently.
        let mut image = VECTOR_IMAGE.to_vec();
        image[0x396] = b'x';
        assert!(matches!(
            vector(image.into(), "ryft_kernel", "gfx942", 3),
            Err(Error::InvalidArgument { message }) if message == "missing rocm metadata field `.sgpr_count`",
        ));

        let mut image = VECTOR_IMAGE.to_vec();
        image[0x406] = 0xc2;
        assert!(matches!(
            vector(image.into(), "ryft_kernel", "gfx942", 3),
            Err(Error::InvalidArgument { message }) if message == "expected a rocm metadata integer",
        ));
    }

    #[test]
    fn test_rocm_kernel_artifact_new_dynamic_stack() {
        let mut image = VECTOR_IMAGE.to_vec();
        let marker = b".uses_dynamic_stack\xc2";
        let position = image.windows(marker.len()).position(|window| window == marker).unwrap() + marker.len() - 1;
        image[position] = 0xc3;

        assert!(matches!(
            vector(image.into(), "ryft_kernel", "gfx942", 3),
            Err(Error::InvalidArgument { message }) if message == "unsupported rocm kernel argument or execution ABI",
        ));
    }

    #[test]
    fn test_rocm_kernel_artifact_new_grid_limits() {
        // Only the selected axis has a limit of three. The other two can still launch four workgroups.
        let fields: [(usize, &[u8]); 4] = [
            (0, b"\xb5.max_num_workgroups_x\x03"),
            (1, b"\xb5.max_num_workgroups_y\x03"),
            (2, b"\xb5.max_num_workgroups_z\x03"),
            (0, b"\xb6.max_num_work_groups_x\x03"),
        ];
        for (axis, field) in fields {
            let image: Arc<[u8]> = vector_with_metadata(WORKGROUP_FIELD, field).into();
            let mut grid = [4; 3];
            grid[axis] = 3;
            let dimensions = RocmKernelLaunchDimensions::new(grid, [256, 1, 1], 0).unwrap();
            let artifact = RocmKernelArtifact::new(Arc::clone(&image), "ryft_kernel", "gfx942", 3, dimensions).unwrap();

            let larger = RocmKernelLaunchDimensions::new([4; 3], [256, 1, 1], 0).unwrap();
            for result in [
                RocmKernelArtifact::new(image, "ryft_kernel", "gfx942", 3, larger),
                artifact.with_launch_dimensions(larger),
            ] {
                assert!(matches!(
                    result,
                    Err(Error::InvalidArgument { message }) if message == "rocm grid exceeds native workgroup limits",
                ));
            }
        }
    }

    #[test]
    fn test_rocm_kernel_artifact_new_required_workgroup_size() {
        // These are metadata checks only. The vector program itself was compiled for 256 threads.
        let dimensions = RocmKernelLaunchDimensions::new([1; 3], [64, 1, 1], 0).unwrap();

        let image = vector_with_metadata(WORKGROUP_FIELD, b"\xb4.reqd_workgroup_size\x93\0\0\0");
        let artifact = vector(image.into(), "ryft_kernel", "gfx942", 3).unwrap();
        assert_eq!(artifact.with_launch_dimensions(dimensions).unwrap().launch_dimensions(), dimensions);

        // A fixed workgroup constrains the individual extents even for a reshape with the same thread count.
        let image = vector_with_metadata(WORKGROUP_FIELD, b"\xb4.reqd_workgroup_size\x93\x40\x01\x01");
        let artifact = RocmKernelArtifact::new(image.into(), "ryft_kernel", "gfx942", 3, dimensions).unwrap();
        assert_eq!(artifact.required_block, Some([64, 1, 1]));

        let reshaped = RocmKernelLaunchDimensions::new([1; 3], [32, 2, 1], 0).unwrap();
        assert!(matches!(
            artifact.with_launch_dimensions(reshaped),
            Err(Error::InvalidArgument { message }) if {
                message == "rocm launch does not satisfy native workgroup requirements"
            },
        ));

        let image = vector_with_metadata(WORKGROUP_FIELD, b"\xb4.reqd_workgroup_size\x93\0\x01\x01");
        assert!(matches!(
            vector(image.into(), "ryft_kernel", "gfx942", 3),
            Err(Error::InvalidArgument { message }) if message == "invalid rocm required workgroup size",
        ));
    }

    #[test]
    fn test_rocm_kernel_artifact_with_launch_dimensions() {
        let artifact = vector_artifact();
        let changed = artifact
            .with_launch_dimensions(RocmKernelLaunchDimensions::new([4, 1, 1], [256, 1, 1], 0).unwrap())
            .unwrap();

        assert_eq!(changed.launch_dimensions().grid(), [4, 1, 1]);
        assert_eq!(changed.content_hash(), artifact.content_hash());
        assert!(Arc::ptr_eq(&changed.image, &artifact.image));

        assert!(matches!(
            artifact.with_launch_dimensions(
                RocmKernelLaunchDimensions::new([1; 3], [512, 1, 1], 0).unwrap(),
            ),
            Err(Error::InvalidArgument { message }) if {
                message == "rocm launch does not satisfy native workgroup requirements"
            },
        ));
    }

    #[test]
    fn test_rocm_kernel_artifact_image() {
        assert_eq!(vector_artifact().image(), VECTOR_IMAGE);
    }

    #[test]
    fn test_rocm_kernel_artifact_entry_name() {
        assert_eq!(vector_artifact().entry_name(), "ryft_kernel");
    }

    #[test]
    fn test_rocm_kernel_artifact_target() {
        assert_eq!(vector_artifact().target(), "gfx942");
    }

    #[test]
    fn test_rocm_kernel_artifact_parameter_count() {
        assert_eq!(vector_artifact().parameter_count(), 3);
    }

    #[test]
    fn test_rocm_kernel_artifact_launch_dimensions() {
        assert_eq!(
            vector_artifact().launch_dimensions(),
            RocmKernelLaunchDimensions::new([1; 3], [256, 1, 1], 0).unwrap(),
        );
    }

    #[test]
    fn test_rocm_kernel_artifact_content_hash() {
        let hash = vector_artifact().content_hash();
        assert_eq!(
            hash,
            [
                0x17, 0xde, 0x13, 0xd3, 0x34, 0x2e, 0x1d, 0xa6, 0x61, 0xe3, 0xe3, 0x8a, 0x57, 0x6a, 0x57, 0xe7, 0x43,
                0xff, 0x12, 0xce, 0xac, 0x89, 0x8a, 0xef, 0x3e, 0xcf, 0xf6, 0x64, 0xc2, 0x38, 0x8b, 0xb2,
            ],
        );
        assert_ne!(hash, dot_artifact().content_hash());
    }

    #[test]
    fn test_rocm_kernel_artifact_validate_device() {
        let artifact = vector_artifact();
        assert_eq!(artifact.validate_device("gfx942:sramecc+:xnack-"), Ok(()));
        assert_eq!(
            artifact.validate_device("gfx908"),
            Err(Error::invalid_argument("rocm device architecture does not match the artifact")),
        );

        // The target ID requires XNACK on and SRAM ECC off. The original header leaves both unconstrained.
        let mut image =
            vector_with_metadata(0x439..0x45e, b"\xd9\x33amdgcn-unknown-amdhsa-amdgiz-gfx942:sramecc-:xnack+");
        assert!(matches!(
            vector(Arc::from(image.as_slice()), "ryft_kernel", "gfx942", 3),
            Err(Error::InvalidArgument { message }) if {
                message == "rocm metadata target does not match the ELF architecture or features"
            },
        ));

        // Once the ELF flags agree, the device must supply both features with the specified sign.
        image[48..52].copy_from_slice(&0xb4cu32.to_le_bytes());
        let artifact = vector(image.into(), "ryft_kernel", "gfx942", 3).unwrap();

        assert_eq!(artifact.validate_device("gfx942:sramecc-:xnack+"), Ok(()));
        assert_eq!(
            artifact.validate_device("gfx942:sramecc+:xnack+"),
            Err(Error::invalid_argument("rocm device does not satisfy `sramecc-`")),
        );
        assert_eq!(
            artifact.validate_device("gfx942:sramecc-"),
            Err(Error::invalid_argument("rocm device does not satisfy `xnack+`")),
        );
    }

    #[test]
    fn test_rocm_kernel_artifact_debug() {
        let artifact = vector_artifact();
        assert_eq!(
            format!("{artifact:?}"),
            format!(
                "RocmKernelArtifact {{ image_bytes: 4120, entry_name: \"ryft_kernel\", target: \"gfx942\", \
                 parameter_count: 3, launch_dimensions: {:?}, content_hash: {:?}, .. }}",
                artifact.launch_dimensions(),
                artifact.content_hash(),
            ),
        );
    }

    #[test]
    fn test_metadata_grid_limits() {
        let conflict = Error::invalid_argument("conflicting rocm native grid limits");
        for (limit, expected) in [(3, Ok([3, u32::MAX, u32::MAX])), (4, Err(conflict))] {
            let kernel = Metadata::Map(vec![
                (".max_num_workgroups_x", Metadata::Number(3)),
                (".max_num_work_groups_x", Metadata::Number(limit)),
            ]);
            assert_eq!(kernel.grid_limits(), expected);
        }
    }

    #[test]
    fn test_metadata_decoder_value() {
        let mut decoder = MetadataDecoder { bytes: &[0x81, 0xa1, b'a', 0x92, 1, 0xc2], position: 0, nodes: 0 };
        assert_eq!(
            decoder.value(0),
            Ok(Metadata::Map(vec![("a", Metadata::Array(vec![Metadata::Number(1), Metadata::Boolean(false)]))])),
        );

        let mut decoder = MetadataDecoder { bytes: &[0x82, 0xa1, b'a', 1, 0xa1, b'a', 2], position: 0, nodes: 0 };
        assert_eq!(decoder.value(0), Err(Error::invalid_argument("duplicate rocm metadata key")));
    }

    #[test]
    fn test_metadata_decoder_value_limits() {
        // Provide enough elements to isolate the container limit from the bounds on the available input.
        let mut array = [0; 132];
        array[..3].copy_from_slice(&[0xdc, 0, 129]);
        let mut decoder = MetadataDecoder { bytes: &array, position: 0, nodes: 0 };
        assert_eq!(decoder.value(0), Err(Error::invalid_argument("rocm metadata container exceeds limits")));

        let mut decoder = MetadataDecoder { bytes: &[0x91; 18], position: 0, nodes: 0 };
        assert_eq!(decoder.value(0), Err(Error::invalid_argument("rocm metadata exceeds structural limits")));

        let mut decoder = MetadataDecoder { bytes: &[0], position: 0, nodes: 4096 };
        assert_eq!(decoder.value(0), Err(Error::invalid_argument("rocm metadata exceeds structural limits")));
    }
}
