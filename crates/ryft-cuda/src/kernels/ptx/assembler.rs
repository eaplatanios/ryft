//! Assembly of verified programs with `ptxas`.
//!
//! [`Assembler`] writes the PTX of a [`VerifiedProgram`] into a private temporary directory, runs one explicitly
//! selected `ptxas` under a deadline, and returns a cubin that [`CudaKernelLauncher`](crate::CudaKernelLauncher)
//! loads. The tool determines which instructions exist and how good the machine code is, so [`AssemblerIdentity`]
//! identifies the exact binary, and nothing here selects another one silently.
//!
//! [`AssembledKernel::digest`] covers everything that determines the machine code. [`Assembler::with_cache`] stores
//! cubins under this digest, so a change of the program or the tool never finds an older image.

use std::env::{split_paths, var_os};
use std::ffi::OsString;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};
use tempfile::{NamedTempFile, tempdir};

use crate::kernels::processes::{FileIdentity, ProcessError, ProcessLimits, read_output_file};
use crate::kernels::ptx::emission::{Ptx, PtxVersion};
use crate::kernels::ptx::errors::Error;
use crate::kernels::ptx::signatures::ParameterType;
use crate::kernels::ptx::types::ElementType;
use crate::kernels::ptx::verification::VerifiedProgram;
use crate::{
    CudaArtifactFormat, CudaKernelAbi, CudaKernelArtifact, CudaKernelLaunchDimensions, CudaKernelParameterType,
    CudaScalarType,
};

/// Name of the parameter convention in the ABI of assembled kernels.
const ABI_SCHEMA: &str = "ryft.ptx";

/// Version of the parameter convention.
const ABI_VERSION: u32 = 1;

/// Version of the emitted code. Increase it if the same program can run differently even though its PTX is the same.
const EMITTER_VERSION: u32 = 1;

/// First line of the record that accompanies a stored cubin.
const RECORD_HEADER: &str = "ryft.ptx.cubin 1";

/// Largest captured output of one `ptxas` stream in bytes.
const MAXIMUM_DIAGNOSTIC_BYTES: usize = 1 << 20;

/// Largest accepted cubin in bytes.
const MAXIMUM_CUBIN_BYTES: usize = 64 << 20;

/// Options that affect the machine code.
const OPTIONS: [&str; 1] = ["-O3"];

/// Flag of a call that nobody can cancel.
static NOT_CANCELED: AtomicBool = AtomicBool::new(false);

/// Name of the PTX file, which `ptxas` repeats in its messages.
const PTX_FILE: &str = "kernel.ptx";

/// Name of the output file.
const CUBIN_FILE: &str = "kernel.cubin";

/// Runs one `ptxas` binary at its highest optimization level.
///
/// The first use resolves the path, digests the binary and asks it for its version. Clones share the result.
/// Later uses check the metadata of the file and fail if it changed, so all kernels of an assembler come from the same
/// tool. Create a new assembler after an update of the toolkit.
///
/// ```no_run
/// # use ryft_cuda::kernels::ptx::{Assembler, Error, VerifiedProgram};
/// # fn assemble(program: &VerifiedProgram) -> Result<(), Error> {
/// let assembler = Assembler::new("/usr/local/cuda/bin/ptxas");
/// let kernel = assembler.assemble(program, [64, 1, 1])?;
/// println!("{} uses {} registers", assembler.identity()?.version(), kernel.usage().registers());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct Assembler {
    /// Path of the tool as the caller specified it.
    ptxas: PathBuf,

    /// Directory with the results of earlier calls, if any.
    cache: Option<PathBuf>,

    /// Longest duration of one call.
    timeout: Duration,

    /// Tool that the first use found.
    installation: Arc<OnceLock<Installation>>,
}

impl Assembler {
    /// Creates an assembler that runs `ptxas` with `-O3` and stops after five minutes.
    pub fn new(ptxas: impl Into<PathBuf>) -> Self {
        Self { ptxas: ptxas.into(), cache: None, timeout: Duration::from_secs(300), installation: Arc::default() }
    }

    /// Creates an assembler for the tool that the environment selects.
    ///
    /// `RYFT_PTXAS` names the binary. Without it, the function takes the first `bin/ptxas` below `CUDA_TOOLKIT_PATH`,
    /// `CUDA_HOME` or `CUDA_PATH`, then the first `ptxas` in `PATH`, and otherwise `/usr/local/cuda/bin/ptxas`.
    /// This function does not start the tool. [`Self::identity`] shows what it found.
    pub fn from_env() -> Self {
        Self::new(discover_ptxas(|name| var_os(name)))
    }

    /// Keeps results in `directory` and reuses them in later calls and processes.
    ///
    /// ```text
    ///   <directory>/<digest of the PTX>.ptx         module text, shared by all tools
    ///   <directory>/<digest of the kernel>.cubin    machine code
    ///   <directory>/<digest of the kernel>.txt      digests of both files and the output of the assembler
    /// ```
    ///
    /// A stored cubin is used only if its record names the current PTX and matches the content of the cubin.
    /// Anything else counts as missing and is replaced. A failure to write the files does not fail the call. The files
    /// are not signed, so only trusted users may write to the directory.
    pub fn with_cache(self, directory: impl Into<PathBuf>) -> Self {
        Self { cache: Some(directory.into()), ..self }
    }

    /// Limits the duration of each call.
    pub fn with_timeout(self, timeout: Duration) -> Self {
        Self { timeout, ..self }
    }

    /// Returns the path of the tool as the caller specified it.
    pub fn ptxas(&self) -> &Path {
        &self.ptxas
    }

    /// Returns the version and digest of the tool. The first call runs it.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unavailable`] if the binary cannot be opened or started and [`Error::Assembler`] if its output
    /// does not identify it or the file changed since the first use.
    pub fn identity(&self) -> Result<&AssemblerIdentity, Error> {
        Ok(&self.installation(self.limits()?)?.identity)
    }

    /// Assembles `program` for launches with the given number of blocks along each axis.
    ///
    /// The artifact fixes the block, the dynamic shared memory, the cluster and the pointer alignment according to the
    /// program. Use [`CudaKernelArtifact::with_launch_dimensions`] to launch the same image with another grid.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnsupportedVersion`] if the tool is too old for an instruction, [`Error::Assembler`] if the
    /// tool fails or ignores the register requests of the warpgroups, and [`Error::Cuda`] if the grid is invalid.
    /// Failures of the tool name the Rust source line that recorded the rejected PTX.
    pub fn assemble(&self, program: &VerifiedProgram, grid: [u32; 3]) -> Result<AssembledKernel, Error> {
        let limits = self.limits()?;
        let installation = self.installation(limits)?;
        let AssemblerIdentity { version, latest_ptx_version, .. } = &installation.identity;
        let context = format!("`ptxas` {version} supports PTX up to {latest_ptx_version}, which is too old");
        program.validate_version(*latest_ptx_version, &context)?;

        let ptx = program.emit(None)?;
        let digest = self.digest(program, &ptx, &installation.identity);
        let stored = self.cache.as_ref().and_then(|directory| Assembly::load(directory, &digest, &ptx));
        let assembly = match stored {
            Some(assembly) => assembly,
            None => {
                let assembly = self.run(installation, limits, program, &ptx)?;
                if let Some(directory) = &self.cache {
                    // Without a stored result, a later call assembles the program again.
                    let _ = assembly.store(directory, &digest, &ptx);
                }
                assembly
            }
        };

        let Assembly { cubin, usage, log } = assembly;
        let artifact = artifact(program, cubin, grid)?;
        Ok(AssembledKernel { artifact, usage, digest, ptx, log })
    }

    /// Runs the tool on a module.
    fn run(
        &self,
        installation: &Installation,
        limits: ProcessLimits<'_>,
        program: &VerifiedProgram,
        ptx: &Ptx,
    ) -> Result<Assembly, Error> {
        let directory = tempdir()?;
        fs::write(directory.path().join(PTX_FILE), ptx.text())?;

        let target = format!("-arch={}", program.target());
        let mut arguments = vec!["-v", target.as_str()];
        arguments.extend(OPTIONS);
        arguments.extend(["-o", CUBIN_FILE, PTX_FILE]);
        let (stdout, stderr) = limits
            .run(&installation.path, directory.path(), &arguments, MAXIMUM_DIAGNOSTIC_BYTES)
            .map_err(|error| locate(error.into(), ptx))?;

        // The tool can only have used the pinned binary if that binary is still in place.
        installation.validate()?;

        // The roles would run with other numbers of registers than their layout specifies.
        let log = stdout + &stderr;
        if log.contains("'setmaxnreg' ignored") {
            let reason = "ignored the register requests of the warpgroups".to_string();
            return Err(Error::Assembler { reason, stdout: log, stderr: String::new() });
        }

        let usage = AssembledUsage::parse(&log).ok_or_else(|| Error::Assembler {
            reason: "reported no resource usage".to_string(),
            stdout: log.clone(),
            stderr: String::new(),
        })?;

        let cubin = read_output_file(directory.path(), CUBIN_FILE, MAXIMUM_CUBIN_BYTES)?;
        Ok(Assembly { cubin, usage, log })
    }

    /// Returns the digest of everything that determines the machine code and its launch requirements except the grid.
    ///
    /// The PTX contains the specialized program, the target, the signature, the warps, the registers and the cluster.
    fn digest(&self, program: &VerifiedProgram, ptx: &Ptx, identity: &AssemblerIdentity) -> String {
        let numbers =
            [EMITTER_VERSION, ABI_VERSION, program.resources().shared_bytes()].map(|number| number.to_string());
        let fields = numbers.iter().map(String::as_str).chain([ABI_SCHEMA, ptx.text(), identity.sha256()]);

        // The length of each field keeps different sequences of fields apart.
        let mut digest = Sha256::new();
        for field in fields.chain(OPTIONS) {
            digest.update((field.len() as u64).to_le_bytes());
            digest.update(field);
        }
        hex::encode(digest.finalize())
    }

    /// Returns the limits of a call that starts now.
    fn limits(&self) -> Result<ProcessLimits<'_>, Error> {
        let deadline = Instant::now().checked_add(self.timeout).ok_or_else(|| Error::Assembler {
            reason: "timeout exceeds the range of the clock".to_string(),
            stdout: String::new(),
            stderr: String::new(),
        })?;

        Ok(ProcessLimits::new(&NOT_CANCELED, deadline))
    }

    /// Returns the tool of the first use after checking that its file did not change.
    fn installation(&self, limits: ProcessLimits<'_>) -> Result<&Installation, Error> {
        let installation = match self.installation.get() {
            Some(installation) => installation,
            None => {
                let installation = Installation::probe(&self.ptxas, limits)?;
                self.installation.get_or_init(|| installation)
            }
        };

        installation.validate()?;
        Ok(installation)
    }
}

/// Version and digest of a `ptxas` binary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssemblerIdentity {
    /// Tool version.
    version: String,

    /// SHA-256 digest of the binary in hexadecimal digits.
    sha256: String,

    /// Newest supported PTX version.
    latest_ptx_version: PtxVersion,
}

impl AssemblerIdentity {
    /// Returns the tool version (e.g., `13.4.92`).
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Returns the SHA-256 digest of the binary in hexadecimal digits.
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// Returns the newest PTX version that the tool accepts.
    pub fn latest_ptx_version(&self) -> PtxVersion {
        self.latest_ptx_version
    }
}

/// Cubin of a program with the information that its producer reported.
#[derive(Clone, Debug)]
pub struct AssembledKernel {
    /// Image with its launch requirements.
    artifact: CudaKernelArtifact,

    /// Resources of the machine code.
    usage: AssembledUsage,

    /// Digest of everything that determines the machine code.
    digest: String,

    /// Assembled PTX.
    ptx: Ptx,

    /// Complete output of the assembler.
    log: String,
}

impl AssembledKernel {
    /// Returns the image with its launch requirements.
    pub fn artifact(&self) -> &CudaKernelArtifact {
        &self.artifact
    }

    /// Returns the resources of the machine code.
    pub fn usage(&self) -> AssembledUsage {
        self.usage
    }

    /// Returns the SHA-256 digest of everything that determines the machine code, in hexadecimal digits. It covers the
    /// PTX, the shared memory, the binary and options of the assembler, and the versions of the emitter and of the
    /// parameter convention. The grid is not part of it.
    pub fn digest(&self) -> &str {
        &self.digest
    }

    /// Returns the assembled PTX with its source map.
    pub fn ptx(&self) -> &Ptx {
        &self.ptx
    }

    /// Returns the complete output of the assembler, which can contain advice about performance.
    pub fn log(&self) -> &str {
        &self.log
    }
}

/// Resources that `ptxas` reports for the machine code of a kernel.
///
/// The [`ResourceReport`](crate::kernels::ptx::ResourceReport) of a program contains what a launch must provide.
/// This type shows what the assembler made of it. The number of registers can be smaller than the launch provides, and
/// any spill means that some thread needed more registers than it had.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct AssembledUsage {
    /// Registers of each thread.
    registers: u32,

    /// Named barriers of each block.
    barriers: u32,

    /// Stack frame of each thread in bytes.
    stack_bytes: u32,

    /// Bytes that each thread writes to spill registers.
    spill_store_bytes: u32,

    /// Bytes that each thread reads to restore registers.
    spill_load_bytes: u32,
}

impl AssembledUsage {
    /// Returns the registers of each thread.
    pub fn registers(self) -> u32 {
        self.registers
    }

    /// Returns the named barriers of each block. The assembler reserves all 16 if a register selects a barrier.
    pub fn barriers(self) -> u32 {
        self.barriers
    }

    /// Returns the stack frame of each thread in bytes, which includes private allocations and spilled registers.
    pub fn stack_bytes(self) -> u32 {
        self.stack_bytes
    }

    /// Returns the size of all instructions that spill registers, in bytes.
    pub fn spill_store_bytes(self) -> u32 {
        self.spill_store_bytes
    }

    /// Returns the size of all instructions that restore registers, in bytes.
    pub fn spill_load_bytes(self) -> u32 {
        self.spill_load_bytes
    }

    /// Reads the statistics in the verbose output of the tool. The line that starts with `Used` is always present.
    /// Other lines and items are missing if their value is zero, and advice about performance can precede all of them.
    fn parse(log: &str) -> Option<Self> {
        let used = log.lines().find_map(|line| line.split_once(": Used ")).map(|(_, items)| items)?;
        let memory = log.lines().find(|line| line.contains(" bytes stack frame")).unwrap_or_default();
        let number = |items: &str, unit: &str| {
            let item = items.split(',').find_map(|item| item.trim().strip_suffix(unit))?;
            item.split_whitespace().last()?.parse::<u32>().ok()
        };

        Some(Self {
            registers: number(used, " registers")?,
            barriers: number(used, " barriers").unwrap_or(0),
            stack_bytes: number(memory, " bytes stack frame").unwrap_or(0),
            spill_store_bytes: number(memory, " bytes spill stores").unwrap_or(0),
            spill_load_bytes: number(memory, " bytes spill loads").unwrap_or(0),
        })
    }
}

/// Output of the tool for one module.
#[derive(Debug, PartialEq, Eq)]
struct Assembly {
    /// Machine code.
    cubin: Vec<u8>,

    /// Resources of the machine code.
    usage: AssembledUsage,

    /// Complete output of the assembler.
    log: String,
}

impl Assembly {
    /// Reads a stored result. Returns [`None`] if it is missing or does not match its record.
    fn load(directory: &Path, digest: &str, ptx: &Ptx) -> Option<Self> {
        let record = fs::read_to_string(directory.join(digest).with_extension("txt")).ok()?;
        let cubin = read_output_file(directory, &format!("{digest}.cubin"), MAXIMUM_CUBIN_BYTES).ok()?;
        let log = record.strip_prefix(&Self::record(&cubin, ptx))?.to_string();
        Some(Self { usage: AssembledUsage::parse(&log)?, cubin, log })
    }

    /// Writes the result and its PTX. Each file appears complete or not at all, and the record appears last.
    fn store(&self, directory: &Path, digest: &str, ptx: &Ptx) -> Result<(), Error> {
        let write = |name: String, bytes: &[u8]| -> Result<(), Error> {
            let mut file = NamedTempFile::new_in(directory)?;
            file.write_all(bytes)?;
            file.persist(directory.join(name)).map_err(|error| error.error)?;
            Ok(())
        };

        fs::create_dir_all(directory)?;
        write(format!("{}.ptx", sha256(ptx.text().as_bytes())), ptx.text().as_bytes())?;
        write(format!("{digest}.cubin"), &self.cubin)?;
        write(format!("{digest}.txt"), (Self::record(&self.cubin, ptx) + &self.log).as_bytes())
    }

    /// Returns the head of the record, which the output of the assembler follows.
    fn record(cubin: &[u8], ptx: &Ptx) -> String {
        format!("{}\nptx {}\ncubin {}\n", RECORD_HEADER, sha256(ptx.text().as_bytes()), sha256(cubin))
    }
}

/// Tool that the first use of an assembler found.
#[derive(Debug)]
struct Installation {
    /// Canonical path of the binary.
    path: PathBuf,

    /// Metadata of the digested file.
    file: FileIdentity,

    /// Version and digest.
    identity: AssemblerIdentity,
}

impl Installation {
    /// Digests the tool and asks it for its version and the PTX versions that it supports.
    fn probe(ptxas: &Path, limits: ProcessLimits<'_>) -> Result<Self, Error> {
        let unavailable = |source| Error::Unavailable { path: ptxas.to_owned(), source };
        let path = fs::canonicalize(ptxas).map_err(unavailable)?;
        let (sha256, file) = limits.digest_regular_file(&path)?;

        let directory = tempdir()?;
        let query = |argument| limits.run(&path, directory.path(), &[argument], MAXIMUM_DIAGNOSTIC_BYTES);
        let (stdout, stderr) = query("--version")?;
        let version = stdout.split_whitespace().find_map(|word| {
            let version = word.strip_prefix('V')?;
            let valid = version.split('.').count() == 3 && version.split('.').all(|part| part.parse::<u32>().is_ok());
            valid.then(|| version.to_string())
        });

        let version = version.ok_or_else(|| Error::Assembler {
            reason: "reported no recognizable version".to_string(),
            stdout,
            stderr,
        })?;

        let (stdout, stderr) = query("--list-version")?;
        let latest = stdout.split_whitespace().filter_map(|word| word.parse::<PtxVersion>().ok()).max();
        let latest_ptx_version = latest.ok_or_else(|| Error::Assembler {
            reason: "reported no supported PTX version".to_string(),
            stdout,
            stderr,
        })?;

        Ok(Self { path, file, identity: AssemblerIdentity { version, sha256, latest_ptx_version } })
    }

    /// Checks that the path still leads to the digested file.
    fn validate(&self) -> Result<(), Error> {
        let unavailable = |source| Error::Unavailable { path: self.path.clone(), source };
        let metadata = fs::metadata(&self.path).map_err(unavailable)?;
        if metadata.is_file() && FileIdentity::from_metadata(&metadata)? == self.file {
            return Ok(());
        }
        let reason = format!("changed at `{}` after its first use", self.path.display());
        Err(Error::Assembler { reason, stdout: String::new(), stderr: String::new() })
    }
}

/// Returns the `ptxas` that [`Assembler::from_env`] documents. `lookup` returns environment variables.
fn discover_ptxas(lookup: impl Fn(&str) -> Option<OsString>) -> PathBuf {
    let executable = if cfg!(windows) { "ptxas.exe" } else { "ptxas" };
    let variable = |name| lookup(name).filter(|value| !value.is_empty());
    if let Some(path) = variable("RYFT_PTXAS") {
        return path.into();
    }

    let toolkits = ["CUDA_TOOLKIT_PATH", "CUDA_HOME", "CUDA_PATH"]
        .into_iter()
        .filter_map(variable)
        .map(|root| Path::new(&root).join("bin"));
    let paths = variable("PATH").unwrap_or_default();
    toolkits
        .chain(split_paths(&paths).filter(|path| !path.as_os_str().is_empty()))
        .map(|directory| directory.join(executable))
        .find(|path| path.is_file())
        .unwrap_or_else(|| Path::new("/usr/local/cuda/bin").join(executable))
}

/// Adds the Rust source line to a failure of the tool that names a line of the PTX.
fn locate(error: Error, ptx: &Ptx) -> Error {
    let Error::Assembler { reason, stdout, stderr } = error else {
        return error;
    };

    // Messages have the form `ptxas kernel.ptx, line 12; error   : ...`. Warnings can precede the error.
    let line = stderr.lines().chain(stdout.lines()).find_map(|message| {
        let (_, rest) = message.split_once(&format!("{PTX_FILE}, line "))?;
        let (line, rest) = rest.split_once(';')?;
        ["error", "fatal"]
            .iter()
            .any(|level| rest.trim_start().starts_with(level))
            .then(|| line.parse::<usize>().ok())?
    });

    let reason = match line.and_then(|line| Some((line, ptx.origin(line)?))) {
        Some((line, origin)) => format!("{}; line {} comes from `{}`", reason, line, origin.location()),
        None => reason,
    };

    Error::Assembler { reason, stdout, stderr }
}

/// Returns a SHA-256 digest in hexadecimal digits.
fn sha256(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// Creates the artifact of a cubin with the launch requirements of its program.
fn artifact(program: &VerifiedProgram, cubin: Vec<u8>, grid: [u32; 3]) -> Result<CudaKernelArtifact, Error> {
    let signature = program.signature();
    let parameters = signature
        .parameters()
        .iter()
        .map(|parameter| match parameter.r#type() {
            ParameterType::Pointer { .. } => CudaKernelParameterType::DevicePointer,
            ParameterType::Scalar(r#type) => CudaKernelParameterType::Scalar(scalar_type(r#type)),
            ParameterType::TensorMap => CudaKernelParameterType::TensorMap,
        })
        .collect::<Vec<_>>();
    let alignment = signature.parameters().iter().filter_map(|parameter| match parameter.r#type() {
        ParameterType::Pointer { alignment } => Some(u64::from(alignment)),
        ParameterType::Scalar(_) | ParameterType::TensorMap => None,
    });

    let resources = program.resources();
    let block = [resources.threads(), 1, 1];
    let artifact = CudaKernelArtifact::new(
        CudaArtifactFormat::Cubin,
        cubin,
        signature.name(),
        program.target().name(),
        CudaKernelLaunchDimensions::new(grid, block, resources.shared_bytes())?,
        CudaKernelAbi::new(ABI_SCHEMA, ABI_VERSION, parameters)?,
    )?;

    let artifact = artifact.with_cluster([resources.blocks_per_cluster(), 1, 1])?;
    Ok(artifact.with_pointer_alignment(alignment.max().unwrap_or(1))?)
}

/// Returns the launch argument type of a scalar element type. Signatures reject packed pairs.
fn scalar_type(r#type: ElementType) -> CudaScalarType {
    match r#type {
        ElementType::U16 => CudaScalarType::U16,
        ElementType::U32 => CudaScalarType::U32,
        ElementType::U64 => CudaScalarType::U64,
        ElementType::I32 => CudaScalarType::I32,
        ElementType::I64 => CudaScalarType::I64,
        ElementType::F16 => CudaScalarType::F16,
        ElementType::BF16 => CudaScalarType::BF16,
        ElementType::F32 => CudaScalarType::F32,
        ElementType::F64 => CudaScalarType::F64,
        ElementType::F16Pair | ElementType::BF16Pair | ElementType::F32Pair => {
            unreachable!("signatures have no packed parameters")
        }
    }
}

impl From<ProcessError> for Error {
    fn from(error: ProcessError) -> Self {
        match error {
            ProcessError::NotRegularFile { path } => {
                Self::Unavailable { path, source: io::Error::other("not a regular file") }
            }
            ProcessError::Unavailable { path, source } => Self::Unavailable { path, source },
            ProcessError::Failed { reason, stdout, stderr } => Self::Assembler { reason, stdout, stderr },
            ProcessError::InvalidOutput { message } => Self::InvalidArtifact { message },
            #[cfg(not(any(unix, windows)))]
            ProcessError::Unsupported => {
                let message = "process isolation requires Unix or Windows";
                Self::Io(io::Error::new(io::ErrorKind::Unsupported, message))
            }
            ProcessError::Io(error) => Self::Io(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use pretty_assertions::assert_eq;

    use crate::kernels::processes::tests::{directory, script};
    use crate::kernels::ptx::builder::KernelBuilder;
    use crate::kernels::ptx::tests::trace;
    use crate::kernels::ptx::{KernelSignature, Program, Target, WarpLayout};

    use super::*;

    /// Output of a successful call in the format of `ptxas` 13.
    const LOG: &str = "ptxas info    : Function properties for test\n    \
                       16 bytes stack frame, 8 bytes spill stores, 12 bytes spill loads\n\
                       ptxas info    : Used 18 registers, used 2 barriers, 64 bytes smem\n";

    /// Creates a tool that supports PTX up to 8.7. It executes `assemble` instead of assembling anything and counts
    /// these calls in the file `calls` next to it.
    #[cfg(unix)]
    fn tool(directory: &Path, assemble: &str) -> Assembler {
        let path = directory.join("ptxas");
        let calls = directory.join("calls");
        script(
            &path,
            &format!(
                "case \"$*\" in\n\
                 --version) echo 'Cuda compilation tools, release 13.4, V13.4.92' ;;\n\
                 --list-version) echo '1.0, 8.6, 8.7' ;;\n\
                 *) echo \"$*\" >> '{}'\n{} ;;\nesac",
                calls.display(),
                assemble,
            ),
        );
        Assembler::new(path)
    }

    /// Returns the shell commands of a successful call, whose machine code is [`cubin`] with this content.
    #[cfg(unix)]
    fn success(directory: &Path, content: &str) -> String {
        fs::write(directory.join(content), cubin(content)).unwrap();
        format!("/bin/cp '{}' kernel.cubin\nprintf '{}' >&2", directory.join(content).display(), LOG)
    }

    /// Returns an image with the ELF header of a cubin for `sm_100` and no sections, followed by `content`.
    #[cfg(unix)]
    fn cubin(content: &str) -> Vec<u8> {
        let mut bytes = vec![0; 64];
        bytes[..9].copy_from_slice(b"\x7fELF\x02\x01\x01\x41\x08");
        for (offset, value) in [(16, 2u16), (18, 190), (20, 1), (48, 100 << 8), (52, 64)] {
            bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
        }
        bytes.extend(content.as_bytes());
        bytes
    }

    /// Returns a verified program with four warps and two pointer parameters.
    fn verified(body: impl for<'k> FnOnce(KernelBuilder<'k>)) -> VerifiedProgram {
        trace(|k, _, _| body(k)).unwrap().verify(Target::Sm100a).unwrap()
    }

    #[cfg(unix)]
    #[test]
    fn test_assembler_identity() {
        let (_guard, directory) = directory();
        let assembler = tool(&directory, "exit 1");
        let identity = assembler.identity().unwrap();
        assert_eq!(identity.version(), "13.4.92");
        assert_eq!(identity.latest_ptx_version(), PtxVersion::new(8, 7));
        assert_eq!(identity.sha256(), sha256(&fs::read(assembler.ptxas()).unwrap()));

        // A clone keeps the identity, so it notices the replacement of the tool.
        let clone = assembler.clone();
        fs::remove_file(assembler.ptxas()).unwrap();
        script(assembler.ptxas(), "echo V1.2.3");
        let path = fs::canonicalize(assembler.ptxas()).unwrap();
        assert_eq!(
            clone.identity().unwrap_err().to_string(),
            format!("`ptxas` changed at `{}` after its first use\nstdout:\n\nstderr:\n", path.display()),
        );

        assert!(matches!(
            Assembler::new(directory.join("missing")).identity(),
            Err(Error::Unavailable { path, .. }) if path == directory.join("missing"),
        ));
        assert!(matches!(
            Assembler::new(assembler.ptxas()).identity(),
            Err(Error::Assembler { reason, .. }) if reason == "reported no supported PTX version",
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_assembler_assemble() {
        let (_guard, directory) = directory();
        let mut signature = KernelSignature::new("test");
        signature.pointer::<f32>("array", 16);
        signature.pointer::<f32>("other", 64);
        signature.scalar::<u32>("count");
        signature.tensor_map("map");
        let layout = WarpLayout::uniform(2).with_blocks_per_cluster(2);
        let program = Program::trace(&signature, &layout, |k| {
            k.shared::<u32>(8, 16);
            Ok(())
        });
        let program = program.unwrap().verify(Target::Sm100a).unwrap();

        let assembler = tool(&directory, &success(&directory, "image"));
        let kernel = assembler.assemble(&program, [4, 1, 1]).unwrap();
        let calls = fs::read_to_string(directory.join("calls")).unwrap();
        assert_eq!(calls, "-v -arch=sm_100a -O3 -o kernel.cubin kernel.ptx\n");

        let expected = CudaKernelArtifact::new(
            CudaArtifactFormat::Cubin,
            cubin("image"),
            "test",
            "sm_100a",
            CudaKernelLaunchDimensions::new([4, 1, 1], [64, 1, 1], 32).unwrap(),
            CudaKernelAbi::new(
                "ryft.ptx",
                1,
                vec![
                    CudaKernelParameterType::DevicePointer,
                    CudaKernelParameterType::DevicePointer,
                    CudaKernelParameterType::Scalar(CudaScalarType::U32),
                    CudaKernelParameterType::TensorMap,
                ],
            )
            .unwrap(),
        );
        let expected = expected.unwrap().with_cluster([2, 1, 1]).unwrap().with_pointer_alignment(64).unwrap();
        assert_eq!(kernel.artifact(), &expected);
        assert_eq!(kernel.ptx().version(), PtxVersion::MINIMUM);
        assert_eq!(kernel.log(), LOG);
        assert_eq!(kernel.usage().registers(), 18);
    }

    #[cfg(unix)]
    #[test]
    fn test_assembler_assemble_failures() {
        let (_guard, directory) = directory();
        let program = verified(|k| k.warp_barrier());
        let grid = [1, 1, 1];

        // The message of the tool leads to the Rust call that recorded the line.
        let ptx = program.emit(None).unwrap();
        let line = ptx.text().lines().position(|line| line.contains("bar.warp.sync")).unwrap() + 1;
        let messages = format!(
            "echo 'ptxas kernel.ptx, line 1; warning : old' >&2\n\
             echo 'ptxas kernel.ptx, line {line}; error   : unknown' >&2\n\
             exit 3",
        );
        let assembler = tool(&directory, &messages);
        match assembler.assemble(&program, grid) {
            Err(Error::Assembler { reason, .. }) => {
                let location = ptx.origin(line).unwrap().location();
                assert!(location.file().ends_with("assembler.rs"));
                assert!(reason.ends_with(&format!("; line {line} comes from `{location}`")), "{reason}");
            }
            result => panic!("expected a failure of the tool, got {result:?}"),
        }

        assert!(matches!(
            tool(&directory, "printf image > kernel.cubin").assemble(&program, grid),
            Err(Error::Assembler { reason, .. }) if reason == "reported no resource usage",
        ));
        assert!(matches!(
            tool(&directory, "/bin/sleep 60").with_timeout(Duration::from_millis(500)).assemble(&program, grid),
            Err(Error::Assembler { reason, .. }) if reason.contains("timed out"),
        ));

        let advice = "echo \"ptxas info    : Potential Performance Loss: 'setmaxnreg' ignored to maintain minimum \
                      register requirements.\"";
        assert!(matches!(
            tool(&directory, advice).assemble(&program, grid),
            Err(Error::Assembler { reason, .. }) if reason == "ignored the register requests of the warpgroups",
        ));

        // The tool does not know the version that the program needs.
        let program = trace(|_, data, _| {
            data.load_vector::<8>();
        });
        let program = program.unwrap().verify(Target::Sm100a).unwrap();
        let message = tool(&directory, "").assemble(&program, grid).unwrap_err().to_string();
        assert!(
            message.starts_with(
                "`ptxas` 13.4.92 supports PTX up to 8.7, which is too old because `ld.global.v8.b32` at `",
            ) && message.ends_with("` needs PTX 8.8"),
            "{message}",
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_assembler_with_cache() {
        let (_guard, directory) = directory();
        let cache = directory.join("cache");
        let calls = || fs::read_to_string(directory.join("calls")).unwrap().lines().count();
        let program = verified(|k| k.warp_barrier());
        let assembler = tool(&directory, &success(&directory, "image")).with_cache(&cache);

        // Another grid uses the same machine code.
        let first = assembler.assemble(&program, [1, 1, 1]).unwrap();
        let second = assembler.assemble(&program, [2, 1, 1]).unwrap();
        assert_eq!(calls(), 1);
        assert_eq!(second.digest(), first.digest());
        assert_eq!(second.log(), first.log());
        assert_eq!(second.artifact().bytes(), cubin("image"));
        assert_eq!(second.usage(), first.usage());

        let ptx = cache.join(sha256(first.ptx().text().as_bytes())).with_extension("ptx");
        assert_eq!(fs::read_to_string(ptx).unwrap(), first.ptx().text());

        // A cubin that does not match its record is replaced.
        let path = cache.join(first.digest()).with_extension("cubin");
        fs::write(&path, cubin("other")).unwrap();
        assert_eq!(assembler.assemble(&program, [1, 1, 1]).unwrap().artifact().bytes(), cubin("image"));
        assert_eq!(calls(), 2);
        assert_eq!(fs::read(&path).unwrap(), cubin("image"));
        assembler.assemble(&program, [1, 1, 1]).unwrap();
        assert_eq!(calls(), 2);

        // A cache that cannot be written does not discard the result of the tool.
        let blocked = assembler.clone().with_cache(assembler.ptxas()).assemble(&program, [1, 1, 1]).unwrap();
        assert_eq!(blocked.digest(), first.digest());
        assert_eq!(calls(), 3);

        // Everything that can change the machine code or its launch leads to another digest.
        let larger = verified(|k| {
            k.shared::<u32>(1, 4);
            k.warp_barrier();
        });
        let largest = verified(|k| {
            k.shared::<u32>(2, 4);
            k.warp_barrier();
        });
        let variants = [
            assembler.assemble(&larger, [1, 1, 1]).unwrap(),
            assembler.assemble(&largest, [1, 1, 1]).unwrap(),
            tool(&directory, &success(&directory, "changed"))
                .with_cache(&cache)
                .assemble(&program, [1, 1, 1])
                .unwrap(),
        ];
        assert_eq!(calls(), 6);
        let digests = variants.iter().chain([&first]).map(|kernel| (kernel.digest(), ())).collect::<HashMap<_, _>>();
        assert_eq!(digests.len(), 4);
    }

    #[test]
    fn test_assembled_usage_parse() {
        assert_eq!(
            AssembledUsage::parse(LOG),
            Some(AssembledUsage {
                registers: 18,
                barriers: 2,
                stack_bytes: 16,
                spill_store_bytes: 8,
                spill_load_bytes: 12,
            }),
        );
        assert_eq!(
            AssembledUsage::parse("ptxas info    : Used 7 registers\n"),
            Some(AssembledUsage { registers: 7, ..Default::default() }),
        );

        // Advice can mention registers as well.
        let log = "ptxas info    : Potential Performance Loss: 300 registers exceed the limit\n";
        assert_eq!(AssembledUsage::parse(&format!("{log}{LOG}")), AssembledUsage::parse(LOG));
        assert_eq!(AssembledUsage::parse("registers"), None);
    }

    #[cfg(unix)]
    #[test]
    fn test_discover_ptxas() {
        let (_guard, directory) = directory();
        let create = |name: &str| {
            fs::create_dir_all(directory.join(name)).unwrap();
            let path = directory.join(name).join("ptxas");
            fs::write(&path, "").unwrap();
            path
        };
        let (toolkit, other) = (create("toolkit/bin"), create("other"));
        let discover = |variables: &[(&str, &Path)]| {
            let variables = variables.iter().map(|(name, value)| (*name, value.as_os_str().to_owned()));
            let variables = variables.collect::<HashMap<_, _>>();
            discover_ptxas(|name| variables.get(name).cloned())
        };

        let (root, search) = (directory.join("toolkit"), directory.join("other"));
        let missing = directory.join("missing");
        assert_eq!(discover(&[]), Path::new("/usr/local/cuda/bin/ptxas"));
        assert_eq!(discover(&[("PATH", &search)]), other);
        assert_eq!(discover(&[("PATH", &search), ("CUDA_HOME", &root)]), toolkit);
        assert_eq!(discover(&[("CUDA_TOOLKIT_PATH", &missing), ("CUDA_PATH", &root)]), toolkit);

        // An explicit path wins even if it does not exist, so that the error names it.
        assert_eq!(discover(&[("RYFT_PTXAS", &missing), ("CUDA_HOME", &root)]), missing);
    }
}
