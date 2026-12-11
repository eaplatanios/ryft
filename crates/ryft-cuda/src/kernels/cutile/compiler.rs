//! Bounded `tileiras` discovery, subprocess invocation, and adapter manifests.
//!
//! [`Compiler`] writes the Tile IR bytecode produced by the lowering into a private temporary directory, assembles it
//! with the selected `tileiras`, and authors the manifest of the resulting cubin, which records the toolchain, the
//! ABI, and the SHA-256 digest of the bytecode. [`CompiledKernel::from_manifest`] compares that digest against the
//! current lowering on every restoration. The relocatable compiler configuration key identifies the non-test Rust
//! sources of this adapter together with the SHA-256 digests of the installed `tileiras`, `ptxas`, and `libnvvm`
//! files, [`Target`], code generation [`Options`], and [`KernelSchedule`] bounds without launching compiler
//! subprocesses, while [`Compiler::from_configuration`] restores that key for ahead-of-time and tuning compatibility
//! checks without a compiler installation.
//!
//! `tileiras` loads `libnvvm` from the installation that contains it and runs the `ptxas` beside it. Every tool runs
//! with an isolated environment containing only `PATH` set to the tool's directory and `TMPDIR` set to a private
//! temporary directory, so caller environment variables (e.g., `CUDA_HOME`) cannot redirect companion selection during
//! execution.

use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, Read};
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use ryft_kernels::{
    KernelAdmissionError, KernelCompilationError, KernelCompiler, KernelSchedule, NoKernelExtension, VerifiedKernel,
};
use sha2::{Digest, Sha256};

use crate::kernels::cutile::{
    COMPILER_SCHEMA_VERSION, CompiledKernel, Configuration, Error, MAXIMUM_MANIFEST_BYTES,
    MINIMUM_CUDA_TOOLKIT_VERSION, Manifest, Options, Target, Toolchain, Versions, lowering,
};

// TODO(eaplatanios): Review this module.

/// Compiler installation, optional recorded configuration, and caller-owned cancellation signal. None of these own any
/// CUDA runtime resource.
#[derive(Clone, Debug)]
pub struct Compiler {
    /// Selected `tileiras` executable path, or empty when restored via [`Self::from_configuration`].
    tileiras: PathBuf,

    /// Recorded configuration for ahead-of-time compatibility checks without invoking `tileiras`.
    configuration: Option<Configuration>,

    /// Caller-owned cancellation state, observed before and during each child invocation.
    cancellation: Arc<AtomicBool>,

    /// Pinned canonical installation paths, file digests, and lazily probed tool versions.
    installation: Arc<OnceLock<PinnedInstallation>>,
}

impl Compiler {
    /// Selects an explicit `tileiras` executable path. Constructing a compiler starts no process and does not load
    /// CUDA, and relative paths are canonicalized when configuration lookup, admission, or compilation inspects the
    /// installation.
    pub fn new(tileiras: impl Into<PathBuf>) -> Self {
        Self {
            tileiras: tileiras.into(),
            configuration: None,
            cancellation: Arc::new(AtomicBool::new(false)),
            installation: Arc::new(OnceLock::new()),
        }
    }

    /// Discovers a `tileiras` executable from the current host environment without starting a process.
    ///
    /// Discovery checks, in order, `RYFT_CUTILE_TILEIRAS`, `CUTILE_TILEIRAS_PATH`, active Python environments in
    /// `VIRTUAL_ENV` and `CONDA_PREFIX` (i.e., `lib/python*/site-packages/nvidia/cu13/bin/tileiras` and
    /// `bin/tileiras`), `CUDA_TOOLKIT_PATH`, `CUDA_HOME`, `/usr/local/cuda/bin/tileiras`, and `PATH`. When no
    /// candidate exists on disk, the returned compiler retains `/usr/local/cuda/bin/tileiras` so subsequent admission
    /// or compilation reports [`KernelCompilationError::Unavailable`] after lowering.
    pub fn from_env() -> Self {
        Self::new(discover_tileiras(|name| std::env::var_os(name), Path::new("/usr/local/cuda/bin/tileiras")))
    }

    /// Restores a validated compiler configuration for ahead-of-time and tuning compatibility checks without invoking
    /// `tileiras` or a GPU runtime.
    ///
    /// A restored compiler can produce and verify [`KernelCompiler::configuration_key`] values matching its recorded
    /// target, code generation options, and schedule, while [`KernelCompiler::admit`] and [`KernelCompiler::compile`]
    /// fail with [`Error::Invalid`]. Configuration records describe compatibility rather than authenticating native
    /// code or its producer, and must match the current [`lowering_sha256`](crate::kernels::cutile::lowering_sha256).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Json`] when `bytes` is not a well-formed configuration record and [`Error::Invalid`] when
    /// `bytes` exceeds 1 MiB or records an incompatible schema, lowering digest, or option value.
    pub fn from_configuration(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() > MAXIMUM_MANIFEST_BYTES {
            return Err(Error::Invalid { message: "compiler configuration exceeds 1 MiB".into() });
        }
        let configuration: Configuration = serde_json::from_slice(bytes)?;
        configuration.validate()?;
        Ok(Self {
            tileiras: PathBuf::new(),
            configuration: Some(configuration),
            cancellation: Arc::new(AtomicBool::new(false)),
            installation: Arc::new(OnceLock::new()),
        })
    }

    /// Uses a caller-owned signal to cancel admission and compilation, including the native compiler process group.
    /// Cancellation affects control flow only and never changes semantic or cache identity.
    pub fn with_cancellation(mut self, cancellation: Arc<AtomicBool>) -> Self {
        self.cancellation = cancellation;
        self
    }

    /// Returns the configured `tileiras` executable path, or an empty path when restored via
    /// [`Self::from_configuration`].
    pub fn tileiras(&self) -> &Path {
        &self.tileiras
    }

    /// Encodes relocatable compiler identity, including [`lowering_sha256`](crate::kernels::cutile::lowering_sha256),
    /// installed [`Toolchain`] file digests computed without launching compiler processes, and code generation options
    /// while excluding host paths, ignored schedule hints, deadlines, and cancellation state.
    fn key(&self, target: Target, options: &Options, schedule: &KernelSchedule) -> Result<Vec<u8>, Error> {
        if let Some(recorded) = &self.configuration {
            if !recorded.matches(target, options, schedule) {
                return Err(Error::Invalid {
                    message: "requested options differ from recorded compiler configuration".into(),
                });
            }
            return Ok(serde_json::to_vec(recorded)?);
        }
        self.validate_path()?;
        let deadline = Instant::now()
            .checked_add(options.process_timeout())
            .ok_or_else(|| Error::Invalid { message: "process timeout overflows host clock".into() })?;
        let toolchain = self.toolchain(deadline)?;
        Ok(serde_json::to_vec(&Configuration::new(toolchain, target, options, schedule))?)
    }

    /// Rejects an empty `tileiras` executable path before lowering or installation inspection.
    fn validate_path(&self) -> Result<(), Error> {
        if self.tileiras.as_os_str().is_empty() {
            return Err(Error::Invalid { message: "`tileiras` executable path must not be empty".into() });
        }
        Ok(())
    }

    /// Digests `path` in bounded chunks without starting any process, honoring caller cancellation and `deadline`
    /// before every read.
    fn digest_regular_file(
        &self,
        path: &Path,
        missing_is_unavailable: bool,
        deadline: Instant,
    ) -> Result<Option<String>, Error> {
        let mut file = match File::open(path) {
            Ok(file) => file,
            Err(source) if source.kind() == io::ErrorKind::NotFound => {
                return if missing_is_unavailable {
                    Err(Error::Unavailable { path: path.to_path_buf(), source })
                } else {
                    Ok(None)
                };
            }
            Err(error) => return Err(error.into()),
        };
        if !file.metadata()?.is_file() {
            return if missing_is_unavailable {
                Err(Error::Invalid { message: format!("`{}` is not a regular file", path.display()) })
            } else {
                Ok(None)
            };
        }
        let mut digest = Sha256::new();
        let mut buffer = vec![0; 1 << 20];
        loop {
            if self.cancellation.load(Ordering::Acquire) {
                return Err(Error::Tool {
                    reason: "cancelled before launch".into(),
                    stdout: String::new(),
                    stderr: String::new(),
                });
            }
            if Instant::now() >= deadline {
                return Err(Error::Tool { reason: "timed out".into(), stdout: String::new(), stderr: String::new() });
            }
            match file.read(&mut buffer) {
                Ok(0) => break,
                Ok(count) => digest.update(&buffer[..count]),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error.into()),
            }
        }
        Ok(Some(hex::encode(digest.finalize())))
    }

    /// Resolves and digests the installed `tileiras`, `ptxas`, and `libnvvm` files without starting any subprocess.
    fn probe_installation(&self, deadline: Instant) -> Result<PinnedInstallation, Error> {
        if self.cancellation.load(Ordering::Acquire) {
            return Err(Error::Tool {
                reason: "cancelled before launch".into(),
                stdout: String::new(),
                stderr: String::new(),
            });
        }
        if Instant::now() >= deadline {
            return Err(Error::Tool { reason: "timed out".into(), stdout: String::new(), stderr: String::new() });
        }
        // `tileiras` locates its companions from its own canonicalized location, and so does this probe.
        let tileiras = fs::canonicalize(&self.tileiras)
            .map_err(|source| Error::Unavailable { path: self.tileiras.clone(), source })?;
        let ptxas = tileiras.with_file_name("ptxas");
        let installation = tileiras.parent().and_then(Path::parent).unwrap_or(Path::new("/"));
        // These are the locations that `tileiras` searches, in its order.
        let candidates = [installation.join("nvvm/lib64/libnvvm.so"), installation.join("lib/libnvvm.so.4")];
        let tileiras_sha256 = self.digest_regular_file(&tileiras, true, deadline)?.unwrap();
        let mut nvvm_match = None;
        for candidate in &candidates {
            if let Some(digest) = self.digest_regular_file(candidate, false, deadline)? {
                nvvm_match = Some(digest);
                break;
            }
        }
        let Some(nvvm_sha256) = nvvm_match else {
            return Err(Error::MissingDependency {
                message: format!(
                    "`tileiras` requires `libnvvm` at `{}` or `{}`",
                    candidates[0].display(),
                    candidates[1].display(),
                ),
            });
        };
        let ptxas_sha256 = self.digest_regular_file(&ptxas, true, deadline)?.unwrap();
        Ok(PinnedInstallation {
            tileiras,
            ptxas,
            toolchain: Toolchain { tileiras_sha256, ptxas_sha256, nvvm_sha256 },
            versions: OnceLock::new(),
        })
    }

    /// Returns the captured [`Toolchain`] digests for configuration-key construction without starting subprocesses.
    fn toolchain(&self, deadline: Instant) -> Result<Toolchain, Error> {
        if self.cancellation.load(Ordering::Acquire) {
            return Err(Error::Tool {
                reason: "cancelled before launch".into(),
                stdout: String::new(),
                stderr: String::new(),
            });
        }
        if Instant::now() >= deadline {
            return Err(Error::Tool { reason: "timed out".into(), stdout: String::new(), stderr: String::new() });
        }
        if let Some(pinned) = self.installation.get() {
            return Ok(pinned.toolchain.clone());
        }
        let probed = self.probe_installation(deadline)?;
        let observed = probed.toolchain.clone();
        let pinned = self.installation.get_or_init(|| probed);
        if pinned.toolchain != observed {
            return Err(Error::Incompatible {
                message: "cuTile compiler installation changed on disk after initial probe".into(),
            });
        }
        Ok(pinned.toolchain.clone())
    }

    /// Returns the installed toolchain versions and the [`PinnedInstallation`] of the first probe after checking
    /// compatibility with [`MINIMUM_CUDA_TOOLKIT_VERSION`].
    fn versions(&self, options: &Options, deadline: Instant) -> Result<(Versions, &PinnedInstallation), Error> {
        if self.cancellation.load(Ordering::Acquire) {
            return Err(Error::Tool {
                reason: "cancelled before launch".into(),
                stdout: String::new(),
                stderr: String::new(),
            });
        }
        if Instant::now() >= deadline {
            return Err(Error::Tool { reason: "timed out".into(), stdout: String::new(), stderr: String::new() });
        }
        let pinned = if let Some(pinned) = self.installation.get() {
            pinned
        } else {
            let probed = self.probe_installation(deadline)?;
            let observed = probed.toolchain.clone();
            let pinned = self.installation.get_or_init(|| probed);
            if pinned.toolchain != observed {
                return Err(Error::Incompatible {
                    message: "cuTile compiler installation changed on disk after initial probe".into(),
                });
            }
            pinned
        };
        if let Some(cached) = pinned.versions.get() {
            return Ok((cached.clone(), pinned));
        }
        let directory = tempfile::tempdir()?;
        let version = |tool: &Path| -> Result<String, Error> {
            let timeout = deadline.saturating_duration_since(Instant::now());
            let (stdout, stderr) = self.run(tool, directory.path(), &["--version"], timeout, options)?;
            let version = stdout.split_whitespace().find_map(|word| {
                let version = word.strip_prefix('V')?;
                let mut components = version.split('.');
                let (Some(major), Some(minor), Some(patch), None) =
                    (components.next(), components.next(), components.next(), components.next())
                else {
                    return None;
                };
                let valid = [major, minor, patch].into_iter().all(|part| {
                    !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()) && part.parse::<u32>().is_ok()
                });
                valid.then(|| version.to_owned())
            });
            version.ok_or_else(|| Error::Tool { reason: "reported no recognizable version".into(), stdout, stderr })
        };
        let versions = Versions {
            tileiras: version(&pinned.tileiras)?,
            ptxas: version(&pinned.ptxas)?,
            nvvm_sha256: pinned.toolchain.nvvm_sha256.clone(),
        };
        if !versions.is_compatible() {
            let (major, minor) = MINIMUM_CUDA_TOOLKIT_VERSION;
            return Err(Error::Incompatible {
                message: format!(
                    "requires CUDA toolkit `{major}.{minor}` or newer, found `tileiras` `{}` and `ptxas` `{}`",
                    versions.tileiras, versions.ptxas,
                ),
            });
        }
        Ok((pinned.versions.get_or_init(|| versions).clone(), pinned))
    }

    /// Runs `tool` as one isolated process group with bounded diagnostic capture and no pipe-draining deadlock.
    #[cfg(unix)]
    fn run(
        &self,
        tool: &Path,
        directory: &Path,
        arguments: &[&str],
        timeout: Duration,
        options: &Options,
    ) -> Result<(String, String), Error> {
        if self.cancellation.load(Ordering::Acquire) {
            return Err(Error::Tool {
                reason: "cancelled before launch".into(),
                stdout: String::new(),
                stderr: String::new(),
            });
        }
        if timeout.is_zero() {
            return Err(Error::Tool { reason: "timed out".into(), stdout: String::new(), stderr: String::new() });
        }
        let stdout_path = directory.join("stdout.log");
        let stderr_path = directory.join("stderr.log");
        let stdout_writer = File::create(&stdout_path)?;
        let stderr_writer = File::create(&stderr_path)?;
        let stdout_reader = File::open(&stdout_path)?;
        let stderr_reader = File::open(&stderr_path)?;
        let mut command = Command::new(tool);
        command
            .args(arguments)
            .current_dir(directory)
            .env_clear()
            .env("PATH", tool.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or(Path::new("/")))
            .env("TMPDIR", directory)
            .stdin(Stdio::null())
            .stdout(stdout_writer)
            .stderr(stderr_writer)
            .process_group(0);
        let child = command.spawn().map_err(|source| Error::Unavailable { path: tool.to_owned(), source })?;
        let outcome = supervise(
            child,
            || {
                if self.cancellation.load(Ordering::Acquire) {
                    return Ok(Some("cancelled"));
                }
                let size = stdout_reader.metadata()?.len().max(stderr_reader.metadata()?.len());
                Ok((size > options.maximum_diagnostic_bytes() as u64)
                    .then_some("exceeded the diagnostic capture limit"))
            },
            timeout,
            terminate_group,
        );
        let mut reasons = Vec::new();
        match outcome {
            Ok(status) if status.success() => {}
            Ok(status) => reasons.push(format!("exited with `{status}`")),
            Err(reason) => reasons.push(reason),
        }
        let read = |file: File, name: &str, reasons: &mut Vec<String>| {
            // Keep both read handles across the invocation, including when the tool removes a log's directory entry.
            let mut bytes = Vec::new();
            let limit = options.maximum_diagnostic_bytes();
            if let Err(error) = file.take(limit as u64 + 1).read_to_end(&mut bytes) {
                reasons.push(format!("failed to read {name}: {error}"));
            }
            if bytes.len() > limit {
                let message = "exceeded the diagnostic capture limit";
                if !reasons.iter().any(|reason| reason.starts_with(message)) {
                    reasons.push(message.into());
                }
                bytes.truncate(limit);
            }
            String::from_utf8_lossy(&bytes).into_owned()
        };
        let stdout = read(stdout_reader, "stdout", &mut reasons);
        let stderr = read(stderr_reader, "stderr", &mut reasons);
        if !reasons.is_empty() {
            return Err(Error::Tool { reason: reasons.join(", "), stdout, stderr });
        }
        Ok((stdout, stderr))
    }

    /// Reports that process group supervision is unavailable on non-Unix hosts.
    #[cfg(not(unix))]
    fn run(
        &self,
        tool: &Path,
        directory: &Path,
        arguments: &[&str],
        timeout: Duration,
        options: &Options,
    ) -> Result<(String, String), Error> {
        let _ = (tool, directory, arguments, timeout, options);
        Err(Error::Incompatible { message: "compiler process isolation requires a Unix host".into() })
    }
}

impl KernelCompiler for Compiler {
    type Target = Target;
    type Options = Options;
    type Output = CompiledKernel;
    type Error = Error;

    fn admit(
        &self,
        kernel: &VerifiedKernel<'_, NoKernelExtension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<(), KernelCompilationError<Error>> {
        if self.configuration.is_some() {
            return Err(classify(Error::Invalid {
                message: "recorded compiler configuration cannot admit or compile kernels".into(),
            }));
        }
        if self.cancellation.load(Ordering::Acquire) {
            return Err(classify(Error::Tool {
                reason: "cancelled before launch".into(),
                stdout: String::new(),
                stderr: String::new(),
            }));
        }
        self.validate_path().map_err(classify)?;
        let deadline = Instant::now()
            .checked_add(options.process_timeout())
            .ok_or_else(|| Error::Invalid { message: "process timeout overflows host clock".into() })
            .map_err(classify)?;
        lowering::lower(kernel, *target, options, schedule).map_err(classify)?;
        self.versions(options, deadline).map_err(classify)?;
        Ok(())
    }

    fn configuration_key(
        &self,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<Vec<u8>, KernelCompilationError<Error>> {
        self.key(*target, options, schedule).map_err(classify)
    }

    fn compile(
        &self,
        kernel: &VerifiedKernel<'_, NoKernelExtension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<CompiledKernel, KernelCompilationError<Error>> {
        if self.configuration.is_some() {
            return Err(classify(Error::Invalid {
                message: "recorded compiler configuration cannot admit or compile kernels".into(),
            }));
        }
        if self.cancellation.load(Ordering::Acquire) {
            return Err(classify(Error::Tool {
                reason: "cancelled before launch".into(),
                stdout: String::new(),
                stderr: String::new(),
            }));
        }
        self.validate_path().map_err(classify)?;
        let deadline = Instant::now()
            .checked_add(options.process_timeout())
            .ok_or_else(|| Error::Invalid { message: "process timeout overflows host clock".into() })
            .map_err(classify)?;
        let lowered = lowering::lower(kernel, *target, options, schedule).map_err(classify)?;
        let semantic_key = kernel.definition().semantic_key().map_err(Error::from).map_err(classify)?;
        let execute = || -> Result<CompiledKernel, Error> {
            let (versions, pinned) = self.versions(options, deadline)?;
            let configuration_key =
                serde_json::to_vec(&Configuration::new(pinned.toolchain.clone(), *target, options, schedule))?;
            let directory = tempfile::tempdir()?;
            fs::write(directory.path().join("kernel.tilebc"), lowered.bytecode())?;
            let architecture = target.architecture();
            let optimization = format!("-O{}", options.optimization_level());
            let mut arguments = vec!["--gpu-name", &architecture, &optimization];
            if options.line_info() {
                arguments.push("--lineinfo");
            }
            arguments.extend(["-o", "kernel.cubin", "kernel.tilebc"]);
            let timeout = options.compiler_timeout().min(deadline.saturating_duration_since(Instant::now()));
            let (stdout, stderr) = self.run(&pinned.tileiras, directory.path(), &arguments, timeout, options)?;
            let read_output = || -> Result<CompiledKernel, Error> {
                let cubin = read_output_file(directory.path(), "kernel.cubin", options.maximum_artifact_bytes())?;
                let manifest = Manifest {
                    schema: COMPILER_SCHEMA_VERSION,
                    versions,
                    semantic_digest: hex::encode(Sha256::digest(&semantic_key)),
                    configuration_key,
                    target: architecture,
                    symbol: "ryft_cutile_kernel".into(),
                    calling_convention: "cutile_python_v2".into(),
                    parameters: lowered.parameters().to_vec(),
                    grid: lowered.grid(),
                    block: [1, 1, 1],
                    shared_memory_bytes: 0,
                    size_bytes: cubin.len(),
                    sha256: hex::encode(Sha256::digest(&cubin)),
                    source_sha256: hex::encode(Sha256::digest(lowered.bytecode())),
                };
                CompiledKernel::validate(kernel, &serde_json::to_vec(&manifest)?, cubin, Some((lowered, semantic_key)))
            };
            read_output().map_err(|error| Error::Tool {
                reason: format!("returned invalid output: {error}"),
                stdout,
                stderr,
            })
        };
        execute().map_err(classify)
    }

    fn admit_and_compile(
        &self,
        kernel: &VerifiedKernel<'_, NoKernelExtension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<CompiledKernel, KernelCompilationError<Error>> {
        self.compile(kernel, target, options, schedule)
    }
}

/// Pinned canonical installation paths, initial file digests, and lazily probed tool versions.
#[derive(Debug)]
struct PinnedInstallation {
    /// Canonicalized `tileiras` executable path.
    tileiras: PathBuf,

    /// Companion `ptxas` executable path beside `tileiras`.
    ptxas: PathBuf,

    /// SHA-256 digests of the three files observed when this installation was first pinned.
    toolchain: Toolchain,

    /// Compatible `tileiras` and `ptxas` version strings observed on the first process probe.
    versions: OnceLock<Versions>,
}

/// Resolves a candidate `tileiras` executable from environment variables, active Python/Conda environments, standard
/// CUDA toolkit roots, and `PATH`, falling back to `default_cuda` when none exist on disk.
fn discover_tileiras(lookup: impl Fn(&str) -> Option<OsString>, default_cuda: &Path) -> PathBuf {
    for explicit in ["RYFT_CUTILE_TILEIRAS", "CUTILE_TILEIRAS_PATH"] {
        if let Some(value) = lookup(explicit)
            && !value.is_empty()
        {
            return PathBuf::from(value);
        }
    }
    for prefix_variable in ["VIRTUAL_ENV", "CONDA_PREFIX"] {
        if let Some(prefix) = lookup(prefix_variable)
            && !prefix.is_empty()
        {
            let prefix = Path::new(&prefix);
            if let Ok(entries) = fs::read_dir(prefix.join("lib")) {
                let mut python_directories = entries
                    .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                    .filter(|path| {
                        path.file_name().and_then(|name| name.to_str()).is_some_and(|name| name.starts_with("python"))
                    })
                    .collect::<Vec<_>>();
                python_directories.sort_by(|left, right| {
                    fn python_version_key(path: &Path) -> (Option<(u32, u32)>, &str, &Path) {
                        let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
                        let version = name.strip_prefix("python").and_then(|version| {
                            let (major, minor) = version.split_once('.')?;
                            let minor = minor.trim_end_matches(|character: char| character.is_ascii_alphabetic());
                            Some((major.parse::<u32>().ok()?, minor.parse::<u32>().ok()?))
                        });
                        (version, name, path)
                    }
                    python_version_key(right).cmp(&python_version_key(left))
                });
                for python_directory in python_directories {
                    let candidate = python_directory.join("site-packages/nvidia/cu13/bin/tileiras");
                    if candidate.is_file() {
                        return candidate;
                    }
                }
            }
            let direct = prefix.join("bin/tileiras");
            if direct.is_file() {
                return direct;
            }
        }
    }
    for root_variable in ["CUDA_TOOLKIT_PATH", "CUDA_HOME"] {
        if let Some(root) = lookup(root_variable)
            && !root.is_empty()
        {
            let candidate = Path::new(&root).join("bin/tileiras");
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    if default_cuda.is_file() {
        return default_cuda.to_path_buf();
    }
    if let Some(paths) = lookup("PATH") {
        for directory in std::env::split_paths(&paths) {
            if directory.as_os_str().is_empty() {
                continue;
            }
            let candidate = directory.join("tileiras");
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    default_cuda.to_path_buf()
}

/// Sends `SIGKILL` to the child's process group while the child still reserves its process group identifier.
#[cfg(unix)]
fn terminate_group(pid: u32) -> io::Result<()> {
    let Ok(pgid) = libc::pid_t::try_from(pid) else {
        return Err(io::Error::from_raw_os_error(libc::EINVAL));
    };
    if pgid <= 1 {
        return Err(io::Error::from_raw_os_error(libc::EINVAL));
    }
    // SAFETY: The owned child was spawned as its own process group leader via `process_group(0)` and `pgid > 1`.
    if unsafe { libc::kill(-pgid, libc::SIGKILL) } == 0 {
        return Ok(());
    }
    let error = io::Error::last_os_error();
    // Darwin excludes zombies when counting members eligible for a group signal and reports `EPERM` when no live
    // members remain. Preserve an actual permission error on a live process group.
    #[cfg(target_os = "macos")]
    if error.raw_os_error() == Some(libc::EPERM) {
        let mut members = [0 as libc::pid_t; 64];
        // SAFETY: `__error` returns this thread's `errno` slot, and `members` is a writable `pid_t` buffer of
        // `size_of_val(&members)` bytes. `libproc` maps a failed `proc_listpids` call to `0`, so clearing `errno`
        // distinguishes an empty process group from a failed `proc_listpgrppids` call.
        let (count, list_errno) = unsafe {
            *libc::__error() = 0;
            let count = libc::proc_listpgrppids(pgid, members.as_mut_ptr().cast(), size_of_val(&members) as i32);
            (count, *libc::__error())
        };
        if list_errno == 0 && (count == 0 || (count == 1 && members[0] == pgid && has_exited(pid)?)) {
            return Ok(());
        }
    }
    if error.raw_os_error() == Some(libc::ESRCH) { Ok(()) } else { Err(error) }
}

/// Observes termination without reaping the child so its identifier stays reserved until the group is signaled.
#[cfg(unix)]
fn has_exited(pid: u32) -> io::Result<bool> {
    #[allow(clippy::useless_conversion)]
    let id = libc::id_t::from(pid);
    // SAFETY: A zeroed `siginfo_t` is a valid output buffer and `waitid` sets `si_signo` when a child has exited.
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
    // SAFETY: `id` identifies our child and `WNOWAIT` leaves it available to the `Child` owner for reaping.
    let result = unsafe { libc::waitid(libc::P_PID, id, &mut info, libc::WEXITED | libc::WNOHANG | libc::WNOWAIT) };
    if result == 0 { Ok(info.si_signo != 0) } else { Err(io::Error::last_os_error()) }
}

/// Supervises one isolated process group. A child still running after the reaping grace window keeps a background
/// owner until its eventual exit.
#[cfg(unix)]
fn supervise(
    mut child: Child,
    mut stop: impl FnMut() -> io::Result<Option<&'static str>>,
    timeout: Duration,
    terminate: impl FnOnce(u32) -> io::Result<()>,
) -> Result<ExitStatus, String> {
    let start = Instant::now();
    let reason = loop {
        match has_exited(child.id()) {
            Ok(true) => break None,
            Ok(false) => {}
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            // Another process-wide reaper may have taken ownership, so never signal an unreserved numeric identifier.
            Err(error) if error.raw_os_error() == Some(libc::ECHILD) => {
                return Err(format!("lost child ownership: {error}"));
            }
            Err(error) => break Some(format!("failed while observing child: {error}")),
        }
        if start.elapsed() >= timeout {
            break Some("timed out".to_owned());
        }
        match stop() {
            Ok(Some(reason)) => break Some(reason.to_owned()),
            Err(error) => break Some(format!("failed while observing diagnostics: {error}")),
            Ok(None) => std::thread::sleep(Duration::from_millis(5)),
        }
    };
    let mut reasons: Vec<_> = reason.into_iter().collect();
    if let Err(error) = terminate(child.id()) {
        reasons.push(format!("failed to send `SIGKILL` to process group: {error}"));
    }
    let reap_deadline = Instant::now() + Duration::from_millis(100);
    loop {
        match child.try_wait() {
            Ok(Some(status)) if reasons.is_empty() => return Ok(status),
            Ok(Some(_)) => return Err(reasons.join(", ")),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => {
                reasons.push(format!("failed while reaping child: {error}"));
                return Err(reasons.join(", "));
            }
            Ok(None) if Instant::now() < reap_deadline => std::thread::sleep(Duration::from_millis(5)),
            Ok(None) => {
                std::thread::spawn(move || {
                    // The tool can outlive the grace window if the process group cannot be terminated.
                    while let Err(error) = child.wait() {
                        if error.kind() != io::ErrorKind::Interrupted {
                            break;
                        }
                    }
                });
                if reasons.is_empty() {
                    reasons.push("timed out".into());
                }
                return Err(reasons.join(", "));
            }
        }
    }
}

/// Reads a regular output file under its own hard ceiling while preserving the filename for tool diagnostics.
fn read_output_file(directory: &Path, name: &str, limit: usize) -> Result<Vec<u8>, Error> {
    let path = directory.join(name);
    let entry = fs::symlink_metadata(&path)
        .map_err(|error| Error::Artifact { message: format!("cannot open `{name}`: {error}") })?;
    if !entry.is_file() {
        return Err(Error::Artifact { message: format!("`{name}` is not a regular file") });
    }
    let file = File::open(path)?;
    let metadata = file.metadata()?;
    if metadata.len() > limit as u64 {
        return Err(Error::Artifact { message: format!("`{name}` exceeds its {limit} byte limit") });
    }
    let mut bytes = Vec::new();
    file.take(limit as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(Error::Artifact { message: format!("`{name}` exceeds its {limit} byte limit") });
    }
    Ok(bytes)
}

/// Retains the shared compiler error categories and all tool-specific diagnostics.
fn classify(error: Error) -> KernelCompilationError<Error> {
    let admission = match error {
        Error::Unsupported { operation, reason } => KernelAdmissionError::Unsupported { operation, reason },
        Error::Unavailable { path, source } => {
            KernelAdmissionError::Unavailable { message: format!("`{}`: {source}", path.display()) }
        }
        Error::MissingDependency { message } => KernelAdmissionError::Unavailable { message },
        Error::Incompatible { message } => KernelAdmissionError::Incompatible { message },
        error => return KernelCompilationError::Compiler(error),
    };
    admission.into_compilation_error("ryft_cuda::kernels::cutile", "cuTile lowering")
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    #[cfg(unix)]
    use std::ffi::CString;
    #[cfg(unix)]
    use std::num::NonZeroUsize;
    #[cfg(unix)]
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

    use pretty_assertions::assert_eq;

    #[cfg(unix)]
    use crate::CudaKernelParameterBinding;
    #[cfg(unix)]
    use crate::kernels::cutile::lowering_sha256;
    #[cfg(unix)]
    use crate::kernels::cutile::tests::{cubin, definition};

    use super::*;

    /// Default `tileiras` version used by synthetic test toolchains.
    #[cfg(unix)]
    const TEST_TILEIRAS_VERSION: &str = "13.3.36";

    /// Default `ptxas` version used by synthetic test toolchains.
    #[cfg(unix)]
    const TEST_PTXAS_VERSION: &str = "13.3.73";

    /// Writes an executable shell fixture at a path selected explicitly by the test, and returns once it can run.
    ///
    /// A process that another test thread forks while this one writes the fixture inherits the descriptor of the
    /// fixture until it executes its own program, and Linux refuses to execute a file that is open for writing. The
    /// fixture is therefore started with `--version` until that succeeds.
    #[cfg(unix)]
    fn script(path: &Path, body: &str) {
        fs::write(path, format!("#!/bin/sh\n{body}\n")).unwrap();
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).unwrap();
        loop {
            match Command::new(path).arg("--version").stdout(Stdio::null()).stderr(Stdio::null()).status() {
                Err(error) if error.kind() == io::ErrorKind::ExecutableFileBusy => std::thread::yield_now(),
                status => {
                    status.unwrap();
                    break;
                }
            }
        }
    }

    /// Creates an installation under `directory` with a `ptxas` reporting [`TEST_PTXAS_VERSION`], a `libnvvm` with
    /// the contents `nvvm`, and a `tileiras` that reports `version` and runs `body` for every other invocation.
    /// Returns the path of that `tileiras`.
    #[cfg(unix)]
    fn toolchain(directory: &Path, version: &str, body: &str) -> PathBuf {
        fs::create_dir_all(directory.join("bin")).unwrap();
        fs::create_dir_all(directory.join("lib")).unwrap();
        fs::write(directory.join("lib/libnvvm.so.4"), "nvvm").unwrap();
        script(
            &directory.join("bin/ptxas"),
            &format!("echo 'Cuda compilation tools, release 13.3, V{TEST_PTXAS_VERSION}'"),
        );
        let tileiras = directory.join("bin/tileiras");
        script(
            &tileiras,
            &format!(
                "if [ \"$1\" = --version ]; then echo 'Cuda compilation tools, release 13.3, V{version}'; exit; fi\n\
                 {body}",
            ),
        );
        tileiras
    }

    /// Returns the versions reported by [`toolchain`] with [`TEST_TILEIRAS_VERSION`].
    #[cfg(unix)]
    fn versions() -> Versions {
        Versions {
            tileiras: TEST_TILEIRAS_VERSION.into(),
            ptxas: TEST_PTXAS_VERSION.into(),
            nvvm_sha256: hex::encode(Sha256::digest("nvvm")),
        }
    }

    /// Creates a temporary directory and returns it with its canonicalized path, which is the one that tools observe.
    fn directory() -> (tempfile::TempDir, PathBuf) {
        let directory = tempfile::tempdir().unwrap();
        let path = fs::canonicalize(directory.path()).unwrap();
        (directory, path)
    }

    /// Runs `script` with the system shell in `directory` under the process deadline of `options`.
    #[cfg(unix)]
    fn run(compiler: &Compiler, directory: &Path, script: &str, options: &Options) -> Result<(String, String), Error> {
        compiler.run(Path::new("/bin/sh"), directory, &["-c", script], options.process_timeout(), options)
    }

    #[test]
    fn test_compiler_new() {
        let compiler = Compiler::new("/explicit/tileiras");
        assert_eq!(compiler.tileiras(), Path::new("/explicit/tileiras"));
        assert_eq!(compiler.configuration, None);
        assert!(!compiler.cancellation.load(Ordering::Acquire));
        assert!(compiler.installation.get().is_none());

        let owned = Compiler::new(PathBuf::from("relative/tileiras"));
        assert_eq!(owned.tileiras(), Path::new("relative/tileiras"));

        let empty = Compiler::new("");
        assert!(matches!(
            empty.validate_path(),
            Err(Error::Invalid { message }) if message == "`tileiras` executable path must not be empty",
        ));
    }

    #[test]
    fn test_compiler_from_env() {
        let from_host = Compiler::from_env();
        assert!(!from_host.tileiras().as_os_str().is_empty());

        let (_guard, root) = directory();
        let default_cuda = root.join("default-cuda/bin/tileiras");
        let virtual_environment = root.join("venv");
        let virtual_environment_python_3_9 =
            virtual_environment.join("lib/python3.9/site-packages/nvidia/cu13/bin/tileiras");
        let virtual_environment_python_3_11 =
            virtual_environment.join("lib/python3.11/site-packages/nvidia/cu13/bin/tileiras");
        let virtual_environment_python_3_12 =
            virtual_environment.join("lib/python3.12/site-packages/nvidia/cu13/bin/tileiras");
        let conda = root.join("conda");
        let conda_binary = conda.join("bin/tileiras");
        let toolkit = root.join("toolkit");
        let toolkit_binary = toolkit.join("bin/tileiras");
        let cuda_home = root.join("cuda-home");
        let cuda_home_binary = cuda_home.join("bin/tileiras");
        let path_directory = root.join("path-bin");
        let path_binary = path_directory.join("tileiras");

        for file in [
            &virtual_environment_python_3_9,
            &virtual_environment_python_3_11,
            &virtual_environment_python_3_12,
            &conda_binary,
            &toolkit_binary,
            &cuda_home_binary,
            &path_binary,
        ] {
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(file, b"").unwrap();
        }

        let lookup = |entries: &[(&str, OsString)], default: &Path| {
            let map = entries.iter().map(|(key, value)| (*key, value.clone())).collect::<HashMap<_, _>>();
            discover_tileiras(|name| map.get(name).cloned(), default)
        };

        // Explicit overrides take precedence even when their target does not yet exist on disk.
        assert_eq!(
            lookup(
                &[
                    ("RYFT_CUTILE_TILEIRAS", OsString::from("/override/ryft")),
                    ("CUTILE_TILEIRAS_PATH", OsString::from("/override/cutile")),
                    ("VIRTUAL_ENV", virtual_environment.clone().into_os_string()),
                ],
                &default_cuda,
            ),
            PathBuf::from("/override/ryft"),
        );
        assert_eq!(
            lookup(
                &[
                    ("CUTILE_TILEIRAS_PATH", OsString::from("/override/cutile")),
                    ("VIRTUAL_ENV", virtual_environment.clone().into_os_string()),
                ],
                &default_cuda,
            ),
            PathBuf::from("/override/cutile"),
        );

        // Active Python and Conda environments come next, preferring the newest numeric `python*` version.
        assert_eq!(
            lookup(
                &[
                    ("VIRTUAL_ENV", virtual_environment.clone().into_os_string()),
                    ("CONDA_PREFIX", conda.clone().into_os_string()),
                    ("CUDA_TOOLKIT_PATH", toolkit.clone().into_os_string()),
                ],
                &default_cuda,
            ),
            virtual_environment_python_3_12,
        );
        assert_eq!(
            lookup(
                &[
                    ("CONDA_PREFIX", conda.clone().into_os_string()),
                    ("CUDA_TOOLKIT_PATH", toolkit.clone().into_os_string()),
                ],
                &default_cuda,
            ),
            conda_binary,
        );

        // Toolkit root variables come before default CUDA and `PATH`, while stale roots without `tileiras` are skipped.
        assert_eq!(
            lookup(
                &[
                    ("CUDA_TOOLKIT_PATH", root.join("cuda-12").into_os_string()),
                    ("CUDA_HOME", cuda_home.clone().into_os_string()),
                ],
                &default_cuda,
            ),
            cuda_home_binary,
        );
        assert_eq!(lookup(&[("CUDA_TOOLKIT_PATH", toolkit.clone().into_os_string())], &default_cuda), toolkit_binary);

        // Default `/usr/local/cuda/bin/tileiras` precedes `PATH` when present, and `PATH` skips empty segments.
        let joined_path = std::env::join_paths([Path::new(""), path_directory.as_path()]).unwrap();
        assert_eq!(lookup(&[("PATH", joined_path.clone())], &default_cuda), path_binary);
        fs::create_dir_all(default_cuda.parent().unwrap()).unwrap();
        fs::write(&default_cuda, b"").unwrap();
        assert_eq!(lookup(&[("PATH", joined_path)], &default_cuda), default_cuda);

        // When nothing exists on disk, discovery falls back to `default_cuda` rather than a relative CWD path.
        let missing_default = root.join("missing-cuda/bin/tileiras");
        assert_eq!(lookup(&[], &missing_default), missing_default);
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_from_configuration() {
        let (_guard, directory) = directory();
        let tileiras = toolchain(&directory, TEST_TILEIRAS_VERSION, "exit 9");
        let target = Target::new(10, 0).unwrap();
        let options = Options::default()
            .with_optimization_level(2)
            .unwrap()
            .with_line_info(true)
            .with_worker_warps(Some(8))
            .unwrap()
            .with_occupancy(Some(4))
            .unwrap();
        let schedule = KernelSchedule::default().with_maximum_scratch_bytes(4096);
        let live = Compiler::new(tileiras);
        let bytes = live.configuration_key(&target, &options, &schedule).unwrap();

        let restored = Compiler::from_configuration(&bytes).unwrap();
        assert_eq!(restored.tileiras(), Path::new(""));
        assert_eq!(restored.configuration_key(&target, &options, &schedule).unwrap(), bytes);

        // Changing any identity-bearing parameter fails compatibility verification against the recorded configuration.
        assert!(matches!(
            restored.configuration_key(&Target::new(12, 1).unwrap(), &options, &schedule),
            Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                if message == "requested options differ from recorded compiler configuration",
        ));
        assert!(matches!(
            restored.configuration_key(&target, &Options::default(), &schedule),
            Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                if message == "requested options differ from recorded compiler configuration",
        ));
        assert!(matches!(
            restored.configuration_key(&target, &options, &KernelSchedule::default()),
            Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                if message == "requested options differ from recorded compiler configuration",
        ));

        // Recorded configurations cannot admit or compile new kernels.
        let definition = definition(false);
        let kernel = VerifiedKernel::new(&definition, 1).unwrap();
        assert!(matches!(
            restored.admit(&kernel, &target, &options, &schedule),
            Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                if message == "recorded compiler configuration cannot admit or compile kernels",
        ));
        assert!(matches!(
            restored.compile(&kernel, &target, &options, &schedule),
            Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                if message == "recorded compiler configuration cannot admit or compile kernels",
        ));

        // Oversized, malformed, and stale configurations are rejected.
        assert!(matches!(
            Compiler::from_configuration(&vec![b' '; MAXIMUM_MANIFEST_BYTES + 1]),
            Err(Error::Invalid { message }) if message == "compiler configuration exceeds 1 MiB",
        ));
        assert!(matches!(Compiler::from_configuration(b"not-json"), Err(Error::Json(_))));

        let mut wrong_digest = serde_json::from_slice::<serde_json::Value>(&bytes).unwrap();
        wrong_digest["lowering_sha256"] = serde_json::Value::from("0".repeat(64));
        assert!(matches!(
            Compiler::from_configuration(&serde_json::to_vec(&wrong_digest).unwrap()),
            Err(Error::Invalid { message })
                if message == "recorded compiler configuration belongs to a different cuTile lowering",
        ));

        assert_eq!(wrong_digest["schema"], serde_json::json!(COMPILER_SCHEMA_VERSION));
        let mut wrong_toolchain = serde_json::from_slice::<serde_json::Value>(&bytes).unwrap();
        wrong_toolchain["toolchain"]["tileiras_sha256"] = serde_json::json!("not-a-sha256");
        assert!(matches!(
            Compiler::from_configuration(&serde_json::to_vec(&wrong_toolchain).unwrap()),
            Err(Error::Invalid { message }) if message == "invalid recorded compiler toolchain",
        ));

        let mut wrong_options = serde_json::from_slice::<serde_json::Value>(&bytes).unwrap();
        wrong_options["optimization_level"] = serde_json::json!(9);
        assert!(matches!(
            Compiler::from_configuration(&serde_json::to_vec(&wrong_options).unwrap()),
            Err(Error::Invalid { message }) if message == "invalid recorded compiler options",
        ));
    }

    #[test]
    fn test_compiler_with_cancellation() {
        let cancellation = Arc::new(AtomicBool::new(true));
        let compiler = Compiler::new("/explicit/tileiras").with_cancellation(cancellation.clone());
        assert!(Arc::ptr_eq(&compiler.cancellation, &cancellation));
    }

    #[test]
    fn test_compiler_tileiras() {
        assert_eq!(Compiler::new("/explicit/tileiras").tileiras(), Path::new("/explicit/tileiras"));
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_versions() {
        let (_guard, directory) = directory();
        let tileiras = toolchain(&directory, TEST_TILEIRAS_VERSION, "exit 9");
        let options = Options::default();
        let deadline = || Instant::now() + options.process_timeout();
        let compiler = Compiler::new(tileiras.clone());
        let (probed_versions, pinned) = compiler.versions(&options, deadline()).unwrap();
        assert_eq!((probed_versions, pinned.tileiras.clone()), (versions(), tileiras.clone()));

        // Newer CUDA 13.x and 14.x toolkits are accepted without patch level pinning.
        let newer_directory = directory.join("newer");
        let newer_tileiras = toolchain(&newer_directory, "13.4.0", "exit 9");
        let newer_compiler = Compiler::new(&newer_tileiras);
        let (probed_newer, probed_pinned) = newer_compiler.versions(&options, deadline()).unwrap();
        assert_eq!(probed_newer.tileiras, "13.4.0");
        assert_eq!(probed_pinned.tileiras, newer_tileiras);

        // `tileiras` prefers the toolkit location of `libnvvm`, skips non-file entries, and caches the canonicalized
        // installation paths so repointing a symlink cannot mix old versions with a new executable path.
        fs::create_dir_all(directory.join("nvvm/lib64/libnvvm.so")).unwrap();
        assert_eq!(Compiler::new(&tileiras).versions(&options, deadline()).unwrap().0, versions());
        fs::remove_dir_all(directory.join("nvvm")).unwrap();

        fs::create_dir_all(directory.join("nvvm/lib64")).unwrap();
        fs::write(directory.join("nvvm/lib64/libnvvm.so"), "toolkit").unwrap();
        let link = directory.join("link");
        std::os::unix::fs::symlink(&tileiras, &link).unwrap();
        let toolkit = Versions { nvvm_sha256: hex::encode(Sha256::digest("toolkit")), ..versions() };
        let linked_compiler = Compiler::new(&link);
        let (probed_linked, linked_pinned) = linked_compiler.versions(&options, deadline()).unwrap();
        assert_eq!((probed_linked, linked_pinned.tileiras.clone()), (toolkit.clone(), tileiras.clone()));
        fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&newer_tileiras, &link).unwrap();
        let (rechecked_linked, rechecked_pinned) = linked_compiler.versions(&options, deadline()).unwrap();
        assert_eq!((rechecked_linked, rechecked_pinned.tileiras.clone()), (toolkit, tileiras.clone()));
        fs::remove_dir_all(directory.join("nvvm")).unwrap();

        // Both cold and warm probes honor caller cancellation and expired deadlines immediately, including while
        // hashing toolchain files.
        assert!(matches!(
            Compiler::new(&newer_tileiras).versions(&options, Instant::now()),
            Err(Error::Tool { reason, stdout, stderr })
                if (reason.as_str(), stdout.as_str(), stderr.as_str()) == ("timed out", "", ""),
        ));
        assert!(matches!(
            linked_compiler.versions(&options, Instant::now()),
            Err(Error::Tool { reason, stdout, stderr })
                if (reason.as_str(), stdout.as_str(), stderr.as_str()) == ("timed out", "", ""),
        ));
        let cancellation = Arc::new(AtomicBool::new(true));
        let cancelled = linked_compiler.with_cancellation(cancellation);
        assert!(matches!(
            cancelled.versions(&options, deadline()),
            Err(Error::Tool { reason, stdout, stderr })
                if (reason.as_str(), stdout.as_str(), stderr.as_str()) == ("cancelled before launch", "", ""),
        ));

        // A retained compiler keeps the identity of its first probe after its installation is replaced, while a fresh
        // compiler reports the outdated toolkit diagnostic.
        toolchain(&directory, "13.2.99", "exit 9");
        assert_eq!(compiler.versions(&options, deadline()).unwrap().0, versions());
        assert!(matches!(
            Compiler::new(&tileiras).versions(&options, deadline()),
            Err(Error::Incompatible { message })
                if message
                    == "requires CUDA toolkit `13.3` or newer, found `tileiras` `13.2.99` and `ptxas` `13.3.73`",
        ));

        toolchain(&directory, TEST_TILEIRAS_VERSION, "exit 9");
        script(&directory.join("bin/ptxas"), "echo 'Cuda compilation tools, release 13.2, V13.2.99'");
        assert!(matches!(
            Compiler::new(&tileiras).versions(&options, deadline()),
            Err(Error::Incompatible { message })
                if message
                    == "requires CUDA toolkit `13.3` or newer, found `tileiras` `13.3.36` and `ptxas` `13.2.99`",
        ));

        script(&tileiras, "echo 'tileiras'");
        assert!(matches!(
            Compiler::new(&tileiras).versions(&options, deadline()),
            Err(Error::Tool { reason, stdout, stderr })
                if (reason.as_str(), stdout.as_str(), stderr.as_str())
                    == ("reported no recognizable version", "tileiras\n", ""),
        ));

        toolchain(&directory, TEST_TILEIRAS_VERSION, "exit 9");
        fs::remove_file(directory.join("bin/ptxas")).unwrap();
        assert!(matches!(
            Compiler::new(&tileiras).versions(&options, deadline()),
            Err(Error::Unavailable { path, source })
                if path == directory.join("bin/ptxas") && source.kind() == io::ErrorKind::NotFound,
        ));

        fs::remove_file(directory.join("lib/libnvvm.so.4")).unwrap();
        let expected = format!(
            "`tileiras` requires `libnvvm` at `{}` or `{}`",
            directory.join("nvvm/lib64/libnvvm.so").display(),
            directory.join("lib/libnvvm.so.4").display(),
        );
        assert!(matches!(
            Compiler::new(&tileiras).versions(&options, deadline()),
            Err(Error::MissingDependency { message }) if message == expected,
        ));

        fs::remove_file(&tileiras).unwrap();
        assert!(matches!(
            Compiler::new(&tileiras).versions(&options, deadline()),
            Err(Error::Unavailable { path, source })
                if path == tileiras && source.kind() == io::ErrorKind::NotFound,
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_run() {
        let compiler = Compiler::new("/bin/sh");
        let (_guard, directory) = directory();
        let options = Options::default();
        assert_eq!(
            run(&compiler, &directory, "printf stdout; printf stderr >&2", &options).unwrap(),
            ("stdout".into(), "stderr".into()),
        );
        // The tool observes its own directory as the search path and nothing else of the caller's environment.
        assert_eq!(
            run(&compiler, &directory, r#"printf '%s %s %s' "$PATH" "$TMPDIR" "${HOME-unset}""#, &options).unwrap(),
            (format!("/bin {} unset", directory.display()), String::new()),
        );
        let error = run(&compiler, &directory, "printf partial; printf diagnostic >&2; exit 7", &options).unwrap_err();
        match error {
            Error::Tool { reason, stdout, stderr } => {
                assert_eq!(reason, "exited with `exit status: 7`");
                assert_eq!(stdout, "partial");
                assert_eq!(stderr, "diagnostic");
            }
            error => panic!("unexpected error: {error}"),
        }
        // A failed invocation retains no state capable of poisoning an independent successful invocation.
        assert_eq!(
            run(&compiler, &directory, "printf recovered", &options).unwrap(),
            ("recovered".into(), String::new()),
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_run_retains_unlinked_diagnostics() {
        let compiler = Compiler::new("/bin/sh");
        let (_guard, directory) = directory();
        let script = "rm stdout.log stderr.log; printf out; printf err >&2; exit 7";
        let error = run(&compiler, &directory, script, &Options::default()).unwrap_err();
        assert!(matches!(
            error,
            Error::Tool { reason, stdout, stderr }
                if (reason.as_str(), stdout.as_str(), stderr.as_str())
                    == ("exited with `exit status: 7`", "out", "err"),
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_run_diagnostic_limit() {
        let compiler = Compiler::new("/bin/sh");
        let (_guard, directory) = directory();
        let options = Options::default().with_maximum_diagnostic_bytes(3).unwrap();
        assert_eq!(run(&compiler, &directory, "printf abc", &options).unwrap(), ("abc".into(), "".into()));
        assert!(matches!(
            run(&compiler, &directory, "printf abcd; printf wxyz >&2", &options),
            Err(Error::Tool { reason, stdout, stderr })
                if reason == "exceeded the diagnostic capture limit" && stdout == "abc" && stderr == "wxy",
        ));

        // A running child that writes past the limit is terminated mid-execution without waiting for its sleep.
        let start = Instant::now();
        assert!(matches!(
            run(&compiler, &directory, "printf abcd; /bin/sleep 30", &options),
            Err(Error::Tool { reason, stdout, stderr })
                if reason == "exceeded the diagnostic capture limit" && stdout == "abc" && stderr.is_empty(),
        ));
        assert!(start.elapsed() < Duration::from_secs(10));
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_run_missing_tool() {
        let compiler = Compiler::new("/bin/sh");
        let (_guard, directory) = directory();
        let options = Options::default();
        let missing = directory.join("missing");
        assert!(matches!(
            compiler.run(&missing, &directory, &[], options.process_timeout(), &options),
            Err(Error::Unavailable { path, source }) if path == missing && source.kind() == io::ErrorKind::NotFound,
        ));
        // A bare tool name has an empty parent path, so `PATH` falls back to `/` instead of searching `directory`.
        script(&directory.join("bare-tool"), "exit 0");
        assert!(matches!(
            compiler.run(Path::new("bare-tool"), &directory, &[], options.process_timeout(), &options),
            Err(Error::Unavailable { path, source })
                if path == Path::new("bare-tool") && source.kind() == io::ErrorKind::NotFound,
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_run_timeout() {
        let compiler = Compiler::new("/bin/sh");
        let (_guard, directory) = directory();
        let options = Options::default().with_timeouts(Duration::from_millis(20), Duration::from_millis(100)).unwrap();

        // A zero remaining timeout fails immediately before spawning the child process.
        let marker = directory.join("spawned");
        let zero_error = compiler
            .run(Path::new("/bin/sh"), &directory, &["-c", ": > spawned"], Duration::ZERO, &options)
            .unwrap_err();
        assert!(matches!(
            zero_error,
            Error::Tool { reason, stdout, stderr }
                if (reason.as_str(), stdout.as_str(), stderr.as_str()) == ("timed out", "", ""),
        ));
        assert!(!marker.exists());

        let error = run(&compiler, &directory, "printf partial; printf failure >&2; sleep 30", &options).unwrap_err();
        match error {
            Error::Tool { reason, stdout, stderr } => {
                assert_eq!(reason, "timed out");
                assert_eq!(stdout, "partial");
                assert_eq!(stderr, "failure");
            }
            error => panic!("unexpected error: {error}"),
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_run_cancellation() {
        let (_guard, directory) = directory();
        let cancellation = Arc::new(AtomicBool::new(true));
        let compiler = Compiler::new("/bin/sh").with_cancellation(cancellation.clone());
        let error = run(&compiler, &directory, "exit 99", &Options::default()).unwrap_err();
        assert!(matches!(
            error,
            Error::Tool { reason, stdout, stderr }
                if (reason.as_str(), stdout.as_str(), stderr.as_str()) == ("cancelled before launch", "", ""),
        ));
        cancellation.store(false, Ordering::Release);
        let signal = cancellation.clone();
        let ready = directory.join("ready");
        let thread = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(2);
            while !ready.exists() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(ready.exists());
            signal.store(true, Ordering::Release);
        });
        let error = run(&compiler, &directory, "printf started; : > ready; sleep 30", &Options::default()).unwrap_err();
        thread.join().unwrap();
        assert!(matches!(
            error,
            Error::Tool { reason, stdout, stderr }
                if (reason.as_str(), stdout.as_str(), stderr.as_str()) == ("cancelled", "started", ""),
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_run_terminates_descendants() {
        let compiler = Compiler::new("/bin/sh");
        let (_guard, directory) = directory();
        let fifo = directory.join("descendant.fifo");
        let fifo_c_string = CString::new(fifo.to_str().unwrap()).unwrap();
        // SAFETY: `fifo_c_string` is a valid NUL-terminated path inside our private temporary directory.
        assert_eq!(unsafe { libc::mkfifo(fifo_c_string.as_ptr(), 0o600) }, 0);
        let mut reader = fs::OpenOptions::new().read(true).custom_flags(libc::O_NONBLOCK).open(&fifo).unwrap();

        let (stdout, stderr) = run(
            &compiler,
            &directory,
            "(exec 3>descendant.fifo; : > ready; /bin/sleep 30; : > survived) & \
             while [ ! -f ready ]; do /bin/sleep 0.005; done; printf done",
            &Options::default(),
        )
        .unwrap();
        assert_eq!((stdout.as_str(), stderr.as_str()), ("done", ""));

        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match reader.read(&mut [0u8; 1]) {
                Ok(0) => break,
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    assert!(Instant::now() < deadline, "background descendant still holds FIFO write descriptor");
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => panic!("unexpected FIFO read error: {error}"),
            }
        }
        assert!(!directory.join("survived").exists());
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_admit() {
        let (_guard, directory) = directory();
        let tileiras = toolchain(&directory, TEST_TILEIRAS_VERSION, "exit 9");
        let cancellation = Arc::new(AtomicBool::new(false));
        let compiler = Compiler::new(&tileiras).with_cancellation(cancellation.clone());
        let definition = definition(false);
        let kernel = VerifiedKernel::new(&definition, 1).unwrap();
        let target = Target::new(12, 1).unwrap();
        compiler.admit(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();

        // Cancellation is honored on subsequent `admit` calls even after `versions` has warmed its `OnceLock`.
        cancellation.store(true, Ordering::Release);
        assert!(matches!(
            compiler.admit(&kernel, &target, &Options::default(), &KernelSchedule::default()),
            Err(KernelCompilationError::Compiler(Error::Tool { reason, .. })) if reason == "cancelled before launch",
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_admission_errors() {
        let (_guard, directory) = directory();
        let definition = definition(false);
        let kernel = VerifiedKernel::new(&definition, 1).unwrap();
        let target = Target::new(12, 1).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        let missing = directory.join("missing/bin/tileiras");
        let outdated = toolchain(&directory, "13.2.99", "exit 9");
        for path in [PathBuf::new(), missing.clone(), outdated.clone()] {
            let compiler = Compiler::new(path.clone());
            for error in [
                compiler.admit(&kernel, &target, &options, &schedule).unwrap_err(),
                compiler.compile(&kernel, &target, &options, &schedule).unwrap_err(),
            ] {
                match error {
                    KernelCompilationError::Compiler(Error::Invalid { message }) if path.as_os_str().is_empty() => {
                        assert_eq!(message, "`tileiras` executable path must not be empty");
                    }
                    KernelCompilationError::Unavailable { message } if path == missing => {
                        assert!(message.starts_with(&format!("`{}`: ", missing.display())), "{message}");
                    }
                    KernelCompilationError::Incompatible { message } if path == outdated => {
                        assert_eq!(
                            message,
                            "requires CUDA toolkit `13.3` or newer, found `tileiras` `13.2.99` and `ptxas` `13.3.73`",
                        );
                    }
                    error => panic!("unexpected installation error: {error}"),
                }
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_configuration_key() {
        let (_guard, directory) = directory();
        let tileiras = toolchain(&directory, TEST_TILEIRAS_VERSION, "exit 9");
        let relocated_directory = directory.join("relocated");
        let relocated_tileiras = toolchain(&relocated_directory, TEST_TILEIRAS_VERSION, "exit 9");
        let upgraded_directory = directory.join("upgraded");
        let upgraded_tileiras = toolchain(&upgraded_directory, "13.4.0", "exit 9");

        let compiler = Compiler::new(&tileiras);
        let target = Target::new(12, 1).unwrap();
        let schedule = KernelSchedule::default();
        let key = compiler.configuration_key(&target, &Options::default(), &schedule).unwrap();
        let configuration = serde_json::from_slice::<serde_json::Value>(&key).unwrap();
        assert_eq!(configuration["lowering_sha256"], serde_json::Value::from(lowering_sha256()));
        assert_eq!(
            configuration["toolchain"]["tileiras_sha256"],
            serde_json::Value::from(hex::encode(Sha256::digest(fs::read(&tileiras).unwrap()))),
        );
        assert!(configuration.get("compiler").is_none());

        // Configuration-key queries never launch `tileiras` or `ptxas`, even on a cold compiler whose executables fail
        // if invoked.
        let uninvokable_directory = directory.join("uninvokable");
        fs::create_dir_all(uninvokable_directory.join("bin")).unwrap();
        fs::create_dir_all(uninvokable_directory.join("lib")).unwrap();
        fs::write(uninvokable_directory.join("bin/tileiras"), "uninvokable-tileiras").unwrap();
        fs::write(uninvokable_directory.join("bin/ptxas"), "uninvokable-ptxas").unwrap();
        fs::write(uninvokable_directory.join("lib/libnvvm.so.4"), "nvvm").unwrap();
        assert!(
            Compiler::new(uninvokable_directory.join("bin/tileiras"))
                .configuration_key(&target, &Options::default(), &schedule)
                .is_ok(),
        );

        // Host paths, deadlines, and execution limits are excluded so keys stay relocatable across machines, while
        // upgraded toolchains produce distinct keys.
        let short = Options::default()
            .with_maximum_instructions(32)
            .unwrap()
            .with_timeouts(Duration::from_millis(50), Duration::from_secs(5))
            .unwrap()
            .with_maximum_diagnostic_bytes(64)
            .unwrap()
            .with_maximum_artifact_bytes(128)
            .unwrap();
        assert_eq!(compiler.configuration_key(&target, &short, &schedule).unwrap(), key);
        assert_eq!(Compiler::new(&relocated_tileiras).configuration_key(&target, &short, &schedule).unwrap(), key);
        assert_ne!(Compiler::new(&upgraded_tileiras).configuration_key(&target, &short, &schedule).unwrap(), key);

        // Target, code generation options, and scratch bounds each participate in compiler identity.
        assert_ne!(compiler.configuration_key(&Target::new(10, 0).unwrap(), &short, &schedule).unwrap(), key);
        assert_ne!(
            compiler
                .configuration_key(&target, &short.clone().with_optimization_level(2).unwrap(), &schedule)
                .unwrap(),
            key,
        );
        assert_ne!(compiler.configuration_key(&target, &short.clone().with_line_info(true), &schedule).unwrap(), key);
        assert_ne!(
            compiler
                .configuration_key(&target, &short.clone().with_worker_warps(Some(8)).unwrap(), &schedule)
                .unwrap(),
            key,
        );
        assert_ne!(
            compiler
                .configuration_key(&target, &short.clone().with_occupancy(Some(2)).unwrap(), &schedule)
                .unwrap(),
            key,
        );

        // `pipeline_stages` and `buffering_depth` are ignored by cuTile lowering and compilation, so schedules that
        // differ only in those hints produce identical configuration keys for `KernelTuner` deduplication, while an
        // explicit scratch budget changes the key.
        assert_eq!(
            compiler
                .configuration_key(&target, &short, &schedule.with_pipeline_stages(NonZeroUsize::new(2).unwrap()))
                .unwrap(),
            key,
        );
        assert_eq!(
            compiler
                .configuration_key(&target, &short, &schedule.with_buffering_depth(NonZeroUsize::new(3).unwrap()))
                .unwrap(),
            key,
        );
        assert_eq!(
            compiler
                .configuration_key(
                    &target,
                    &short,
                    &schedule
                        .with_pipeline_stages(NonZeroUsize::new(2).unwrap())
                        .with_buffering_depth(NonZeroUsize::new(3).unwrap()),
                )
                .unwrap(),
            key,
        );
        assert_ne!(
            compiler.configuration_key(&target, &short, &schedule.with_maximum_scratch_bytes(1024)).unwrap(),
            key,
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_compile() {
        let (_guard, directory) = directory();
        let fixture = directory.to_str().unwrap().replace('\'', "'\"'\"'");
        // The fixture records the received flags and bytecode and answers with an independently generated cubin.
        let tileiras = toolchain(
            &directory,
            TEST_TILEIRAS_VERSION,
            &format!(
                r#"printf '%s' "$*" > '{fixture}/received.args'
/bin/cp kernel.tilebc '{fixture}/received.tilebc'
/bin/cp '{fixture}/fixture.cubin' kernel.cubin
printf 'compiled fixture'"#,
            ),
        );
        let compiler = Compiler::new(tileiras);
        let target = Target::new(12, 1).unwrap();
        let schedule = KernelSchedule::default();
        let definition = definition(false);
        let kernel = VerifiedKernel::new(&definition, 1).unwrap();
        let cubin = cubin();
        fs::write(directory.join("fixture.cubin"), &cubin).unwrap();
        let options = Options::default()
            .with_optimization_level(2)
            .unwrap()
            .with_line_info(true)
            .with_worker_warps(Some(4))
            .unwrap()
            .with_occupancy(Some(2))
            .unwrap()
            .with_maximum_diagnostic_bytes(64)
            .unwrap()
            .with_maximum_artifact_bytes(cubin.len())
            .unwrap();
        let output = kernel.compile(&compiler, &target, &options, &schedule).unwrap();
        assert_eq!(
            fs::read_to_string(directory.join("received.args")).unwrap(),
            "--gpu-name sm_121 -O2 --lineinfo -o kernel.cubin kernel.tilebc",
        );
        assert_eq!(output.artifact().bytes(), cubin);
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
        assert_eq!(output.semantic_key(), definition.semantic_key().unwrap());
        assert_eq!(output.configuration_key(), compiler.key(target, &options, &schedule).unwrap());
        let bytecode = fs::read(directory.join("received.tilebc")).unwrap();
        assert_eq!(bytecode, lowering::lower(&kernel, target, &options, &schedule).unwrap().bytecode());
        let manifest = serde_json::from_slice::<Manifest>(output.manifest()).unwrap();
        assert_eq!(manifest.versions, versions());
        assert_eq!(manifest.source_sha256, hex::encode(Sha256::digest(&bytecode)));
        assert_eq!((manifest.size_bytes, manifest.sha256), (cubin.len(), hex::encode(Sha256::digest(&cubin))));
        let restored = CompiledKernel::from_manifest(&kernel, output.manifest(), cubin).unwrap();
        assert_eq!(restored, output);
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_compile_missing_and_malformed_outputs() {
        let (_guard, directory) = directory();
        let target = Target::new(12, 1).unwrap();
        let schedule = KernelSchedule::default();
        let definition = definition(false);
        let kernel = VerifiedKernel::new(&definition, 1).unwrap();
        for (files, diagnostic, exact) in [
            ("", "returned invalid output: invalid cuTile artifact: cannot open `kernel.cubin`: ", false),
            (
                "/bin/mkdir kernel.cubin",
                "returned invalid output: invalid cuTile artifact: `kernel.cubin` is not a regular file",
                true,
            ),
            (
                "printf cubin > kernel.cubin",
                "returned invalid output: invalid cuTile artifact: \
                 CUDA cubin bytes do not start with a little-endian ELF64 header",
                true,
            ),
            ("exit 3", "exited with `exit status: 3`", true),
        ] {
            let body = format!("printf partial\nprintf diagnostics >&2\n{files}");
            let compiler = Compiler::new(toolchain(&directory, TEST_TILEIRAS_VERSION, &body));
            let error = compiler.compile(&kernel, &target, &Options::default(), &schedule).unwrap_err();
            assert!(matches!(
                error,
                KernelCompilationError::Compiler(Error::Tool { reason, stdout, stderr })
                    if (if exact { reason == diagnostic } else { reason.starts_with(diagnostic) })
                        && stdout == "partial"
                        && stderr == "diagnostics",
            ));
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_compile_timeout() {
        let (_guard, directory) = directory();
        let compiler = Compiler::new(toolchain(&directory, TEST_TILEIRAS_VERSION, "printf started\n/bin/sleep 30"));
        let target = Target::new(12, 1).unwrap();
        let definition = definition(false);
        let kernel = VerifiedKernel::new(&definition, 1).unwrap();
        // The version probes have the whole process deadline and the compilation has the shorter one.
        let options = Options::default().with_timeouts(Duration::from_millis(50), Duration::from_secs(20)).unwrap();
        let start = Instant::now();
        let error = compiler.compile(&kernel, &target, &options, &KernelSchedule::default()).unwrap_err();
        assert!(matches!(
            error,
            KernelCompilationError::Compiler(Error::Tool { reason, stdout, stderr })
                if (reason.as_str(), stdout.as_str(), stderr.as_str()) == ("timed out", "started", ""),
        ));
        assert!(start.elapsed() < Duration::from_secs(10));
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_compile_size_limits() {
        let (_guard, directory) = directory();
        let fixture = directory.to_str().unwrap().replace('\'', "'\"'\"'");
        let body = format!("/bin/cp '{fixture}/fixture.cubin' kernel.cubin");
        let compiler = Compiler::new(toolchain(&directory, TEST_TILEIRAS_VERSION, &body));
        let target = Target::new(12, 1).unwrap();
        let schedule = KernelSchedule::default();
        let definition = definition(false);
        let kernel = VerifiedKernel::new(&definition, 1).unwrap();
        let mut padded = cubin();
        padded.resize(256, 0);
        fs::write(directory.join("fixture.cubin"), &padded).unwrap();

        let exact = Options::default().with_maximum_artifact_bytes(256).unwrap();
        let output = compiler.compile(&kernel, &target, &exact, &schedule).unwrap();
        assert_eq!(output.artifact().bytes().len(), 256);
        let restored = CompiledKernel::from_manifest(&kernel, output.manifest(), padded).unwrap();
        assert_eq!(restored.artifact().bytes().len(), 256);

        let smaller = Options::default().with_maximum_artifact_bytes(255).unwrap();
        let error = compiler.compile(&kernel, &target, &smaller, &schedule).unwrap_err();
        let expected = "returned invalid output: invalid cuTile artifact: `kernel.cubin` exceeds its 255 byte limit";
        assert!(matches!(error, KernelCompilationError::Compiler(Error::Tool { reason, .. }) if reason == expected));
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_admit_and_compile() {
        let (_guard, directory) = directory();
        let fixture = directory.to_str().unwrap().replace('\'', "'\"'\"'");
        let body = format!("/bin/cp '{fixture}/fixture.cubin' kernel.cubin");
        let compiler = Compiler::new(toolchain(&directory, TEST_TILEIRAS_VERSION, &body));
        let target = Target::new(12, 1).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        let definition = definition(false);
        let kernel = VerifiedKernel::new(&definition, 1).unwrap();
        fs::write(directory.join("fixture.cubin"), cubin()).unwrap();

        let compiled = compiler.compile(&kernel, &target, &options, &schedule).unwrap();
        let admitted_and_compiled = compiler.admit_and_compile(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(admitted_and_compiled, compiled);

        let restored = Compiler::from_configuration(compiled.configuration_key()).unwrap();
        assert!(matches!(
            restored.admit_and_compile(&kernel, &target, &options, &schedule),
            Err(KernelCompilationError::Compiler(Error::Invalid { message }))
                if message == "recorded compiler configuration cannot admit or compile kernels",
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_terminate_group_rejects_invalid_pids() {
        for pid in [0, 1, u32::MAX] {
            assert_eq!(terminate_group(pid).unwrap_err().raw_os_error(), Some(libc::EINVAL));
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_supervise_reaps_after_failed_termination() {
        let child = Command::new("/bin/sleep").arg("0.6").process_group(0).spawn().unwrap();
        let pid = child.id();
        let start = Instant::now();
        let result = supervise(
            child,
            || Ok(None),
            Duration::from_millis(20),
            |child_pid| {
                assert_eq!(child_pid, pid);
                assert!(!has_exited(pid).unwrap());
                Err(io::Error::from_raw_os_error(libc::EPERM))
            },
        );
        assert_eq!(
            result.unwrap_err(),
            format!(
                "timed out, failed to send `SIGKILL` to process group: {}",
                io::Error::from_raw_os_error(libc::EPERM),
            ),
        );
        assert!(start.elapsed() < Duration::from_millis(500));
        while start.elapsed() < Duration::from_secs(3) {
            match has_exited(pid) {
                Err(error) if error.raw_os_error() == Some(libc::ECHILD) => return,
                Ok(_) => std::thread::sleep(Duration::from_millis(10)),
                result => panic!("unexpected child state: {result:?}"),
            }
        }
        panic!("background reaper still owns the completed child");
    }

    #[test]
    fn test_read_output_file() {
        let (_guard, directory) = directory();
        fs::write(directory.join("artifact.bin"), b"abcd").unwrap();
        assert_eq!(read_output_file(&directory, "artifact.bin", 4).unwrap(), b"abcd");
        assert!(matches!(
            read_output_file(&directory, "artifact.bin", 3),
            Err(Error::Artifact { message }) if message == "`artifact.bin` exceeds its 3 byte limit",
        ));
        fs::create_dir(directory.join("subdir")).unwrap();
        assert!(matches!(
            read_output_file(&directory, "subdir", 16),
            Err(Error::Artifact { message }) if message == "`subdir` is not a regular file",
        ));
        assert!(matches!(
            read_output_file(&directory, "missing.bin", 16),
            Err(Error::Artifact { message }) if message.starts_with("cannot open `missing.bin`: "),
        ));
    }

    #[test]
    fn test_classify() {
        let error = classify(Error::Unsupported { operation: "parameter", reason: "shape".into() });
        assert!(matches!(
            error,
            KernelCompilationError::Unsupported { owner, operation: "parameter", requested, capability }
                if owner == "ryft_cuda::kernels::cutile" && requested == "shape" && capability == "cuTile lowering",
        ));
        assert!(matches!(
            classify(Error::Unavailable {
                path: PathBuf::from("/missing/tileiras"),
                source: io::Error::new(io::ErrorKind::NotFound, "missing"),
            }),
            KernelCompilationError::Unavailable { message } if message == "`/missing/tileiras`: missing",
        ));
        assert!(matches!(
            classify(Error::MissingDependency { message: "absent".into() }),
            KernelCompilationError::Unavailable { message } if message == "absent",
        ));
        assert!(matches!(
            classify(Error::Incompatible { message: "version".into() }),
            KernelCompilationError::Incompatible { message } if message == "version",
        ));
        assert!(matches!(
            classify(Error::Invalid { message: "path".into() }),
            KernelCompilationError::Compiler(Error::Invalid { message }) if message == "path",
        ));
    }
}
