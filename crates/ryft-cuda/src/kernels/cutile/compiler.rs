//! Bounded `tileiras` invocation and adapter-authored manifests.
//!
//! The compiler writes the Tile IR bytecode of the lowering into a private directory, assembles it with the selected
//! `tileiras`, and authors the manifest of the resulting cubin, which records the toolchain, the ABI, and the digest
//! of the bytecode. [`CompiledKernel::from_manifest`] compares that digest against the current lowering on every
//! restoration. The compiler configuration key identifies the Rust sources of this adapter, so that runtime-only
//! records of a different lowering or admission policy never match it.
//!
//! `tileiras` loads `libnvvm` from the installation that contains it and runs the `ptxas` beside it. Every tool runs
//! with an environment that holds only a search path with the directory of the tool and a private temporary
//! directory, so no variable of the caller (e.g., `CUDA_HOME`) can select another companion.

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
    COMPILER_SCHEMA_VERSION, CompiledKernel, Configuration, Error, Manifest, Options, PTXAS_VERSION, TILEIRAS_VERSION,
    Target, Versions, lowering,
};

// TODO(eaplatanios): Review this module.

/// Compiler installation and optional cancellation signal. Neither owns any CUDA runtime resource.
#[derive(Clone, Debug)]
pub struct Compiler {
    /// Absolute path to the explicitly selected `tileiras` executable.
    tileiras: PathBuf,

    /// Caller-owned cancellation state, observed during each child invocation.
    cancellation: Arc<AtomicBool>,

    /// Installed toolchain, recorded by the first probe that found the pinned versions.
    versions: Arc<OnceLock<Versions>>,
}

impl Compiler {
    /// Selects an explicit `tileiras` executable. Constructing a compiler starts no process and does not load CUDA.
    pub fn new(tileiras: PathBuf) -> Self {
        Self { tileiras, cancellation: Arc::new(AtomicBool::new(false)), versions: Arc::new(OnceLock::new()) }
    }

    /// Uses a caller-owned signal to cancel compilation, including the native compiler process group.
    /// Cancellation affects control flow only and never changes semantic or cache identity.
    pub fn with_cancellation(mut self, cancellation: Arc<AtomicBool>) -> Self {
        self.cancellation = cancellation;
        self
    }

    /// Returns the configured `tileiras` executable path.
    pub fn tileiras(&self) -> &Path {
        &self.tileiras
    }

    /// Returns the installed toolchain and the resolved `tileiras` executable, and checks the pinned versions.
    ///
    /// `tileiras` and the `ptxas` beside it report their versions under the same bounded process policy as
    /// compilation, and no later than `deadline`. `libnvvm` reports no version, so its file is digested. A compiler
    /// probes its installation until one probe finds the pinned versions, and it reuses that result afterwards.
    fn versions(&self, options: &Options, deadline: Instant) -> Result<(Versions, PathBuf), Error> {
        // `tileiras` finds its companions from its own resolved location, and so does this probe.
        let tileiras = fs::canonicalize(&self.tileiras)
            .map_err(|source| Error::Unavailable { path: self.tileiras.clone(), source })?;
        if let Some(versions) = self.versions.get() {
            return Ok((versions.clone(), tileiras));
        }
        let directory = tempfile::tempdir()?;
        let version = |tool: &Path| -> Result<String, Error> {
            let timeout = deadline.saturating_duration_since(Instant::now());
            let (stdout, stderr) = self.run(tool, directory.path(), &["--version"], timeout, options)?;
            let version = stdout.split_whitespace().find_map(|word| {
                let version = word.strip_prefix('V')?;
                let mut components = version.split('.');
                let numeric = components.all(|component| component.parse::<u32>().is_ok());
                (numeric && version.split('.').count() == 3).then(|| version.to_owned())
            });
            version.ok_or_else(|| Error::Tool { reason: "reported no recognizable version".into(), stdout, stderr })
        };
        let installation = tileiras.parent().and_then(Path::parent).unwrap_or(Path::new("/"));
        // These are the locations that `tileiras` searches, in its order.
        let candidates = [installation.join("nvvm/lib64/libnvvm.so"), installation.join("lib/libnvvm.so.4")];
        let mut nvvm = None;
        for candidate in &candidates {
            match File::open(candidate) {
                Ok(file) => {
                    nvvm = Some(file);
                    break;
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        let Some(mut nvvm) = nvvm else {
            return Err(Error::MissingDependency {
                message: format!(
                    "`tileiras` requires `libnvvm` at `{}` or `{}`",
                    candidates[0].display(),
                    candidates[1].display(),
                ),
            });
        };
        let mut digest = Sha256::new();
        let mut buffer = vec![0; 1 << 20];
        loop {
            match nvvm.read(&mut buffer) {
                Ok(0) => break,
                Ok(count) => digest.update(&buffer[..count]),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error.into()),
            }
        }
        let versions = Versions {
            tileiras: version(&tileiras)?,
            ptxas: version(&tileiras.with_file_name("ptxas"))?,
            nvvm_sha256: hex::encode(digest.finalize()),
        };
        if !versions.is_pinned() {
            return Err(Error::Incompatible {
                message: format!("requires tileiras {TILEIRAS_VERSION} and ptxas {PTXAS_VERSION}, found {versions:?}"),
            });
        }
        Ok((self.versions.get_or_init(|| versions).clone(), tileiras))
    }

    /// Encodes semantic compiler identity, including the digest of the Rust lowering sources and excluding ignored
    /// schedule hints, deadlines, and cancellation policy.
    fn key(&self, target: &Target, schedule: &KernelSchedule) -> Result<Vec<u8>, Error> {
        self.validate_path()?;
        Ok(serde_json::to_vec(&Configuration::new(self.tileiras.clone(), target.clone(), schedule))?)
    }

    /// Rejects a path that could resolve through the caller's environment.
    fn validate_path(&self) -> Result<(), Error> {
        if !self.tileiras.is_absolute() {
            return Err(Error::Invalid { message: "`tileiras` executable must be an absolute path".into() });
        }
        Ok(())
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
            .env("PATH", tool.parent().unwrap_or(Path::new("/")))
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

    /// The pinned build-time tool currently supports Unix process-group cancellation.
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
        let _ = target;
        self.validate_path().map_err(classify)?;
        lowering::lower(kernel, options, schedule).map_err(classify)?;
        self.versions(options, Instant::now() + options.process_timeout()).map_err(classify)?;
        Ok(())
    }

    fn configuration_key(
        &self,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<Vec<u8>, KernelCompilationError<Error>> {
        let _ = options;
        self.key(target, schedule).map_err(classify)
    }

    fn compile(
        &self,
        kernel: &VerifiedKernel<'_, NoKernelExtension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<CompiledKernel, KernelCompilationError<Error>> {
        self.validate_path().map_err(classify)?;
        let deadline = Instant::now() + options.process_timeout();
        let lowered = lowering::lower(kernel, options, schedule).map_err(classify)?;
        let configuration_key = self.key(target, schedule).map_err(classify)?;
        let semantic_key = kernel.definition().semantic_key().map_err(Error::from).map_err(classify)?;
        let execute = || -> Result<CompiledKernel, Error> {
            let (versions, tileiras) = self.versions(options, deadline)?;
            let directory = tempfile::tempdir()?;
            fs::write(directory.path().join("kernel.tilebc"), lowered.bytecode())?;
            let architecture = target.architecture();
            let arguments = ["--gpu-name", &architecture, "-O3", "-o", "kernel.cubin", "kernel.tilebc"];
            let timeout = options.compiler_timeout().min(deadline.saturating_duration_since(Instant::now()));
            let (stdout, stderr) = self.run(&tileiras, directory.path(), &arguments, timeout, options)?;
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

/// Reads a regular output file under its own hard ceiling. Preserve the filename for tool diagnostics.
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

/// Sends the signal while the child still reserves its process-group identifier.
#[cfg(unix)]
fn terminate_group(pid: u32) -> io::Result<()> {
    // SAFETY: the owned child was created as a group leader by process_group(0).
    if unsafe { libc::kill(-(pid as libc::pid_t), libc::SIGKILL) } == 0 {
        return Ok(());
    }
    let error = io::Error::last_os_error();
    // Darwin excludes zombies when counting members eligible for a group signal and reports EPERM for an empty
    // count. Only the unreaped leader may remain in this case. Preserve an actual permission error on a live group.
    #[cfg(target_os = "macos")]
    if error.raw_os_error() == Some(libc::EPERM) && has_exited(pid)? {
        let mut members = [0 as libc::pid_t; 2];
        // SAFETY: the writable PID array holds two entries, enough to distinguish the leader from additional members.
        let count = unsafe {
            libc::proc_listpgrppids(pid as libc::pid_t, members.as_mut_ptr().cast(), size_of_val(&members) as i32)
        };
        if count == 1 && members[0] == pid as libc::pid_t {
            return Ok(());
        }
    }
    if error.raw_os_error() == Some(libc::ESRCH) { Ok(()) } else { Err(error) }
}

/// Observes termination without reaping the child. This reserves its identifier until the group has been signaled.
#[cfg(unix)]
fn has_exited(pid: u32) -> io::Result<bool> {
    // SAFETY: zeroed siginfo_t is a valid output buffer. waitid sets si_signo when a child has exited.
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
    // SAFETY: pid identifies our child. WNOWAIT leaves it available to the Child owner for reaping.
    let result = unsafe {
        libc::waitid(libc::P_PID, pid as libc::id_t, &mut info, libc::WEXITED | libc::WNOHANG | libc::WNOWAIT)
    };
    if result == 0 { Ok(info.si_signo != 0) } else { Err(io::Error::last_os_error()) }
}

/// Supervises one isolated group. A child still running at the deadline keeps an owner until its eventual exit.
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
            // Another process-wide reaper may have taken ownership. Never signal an unreserved numeric identifier.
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
        reasons.push(format!("failed to send SIGKILL to process group: {error}"));
    }
    loop {
        match child.try_wait() {
            Ok(Some(status)) if reasons.is_empty() => return Ok(status),
            Ok(Some(_)) => return Err(reasons.join(", ")),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => {
                reasons.push(format!("failed while reaping child: {error}"));
                return Err(reasons.join(", "));
            }
            Ok(None) if start.elapsed() < timeout => std::thread::sleep(Duration::from_millis(5)),
            Ok(None) => {
                std::thread::spawn(move || {
                    // The tool can outlive the deadline if the process group cannot be terminated.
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

#[cfg(all(test, unix))]
mod tests {
    use std::num::NonZeroUsize;
    use std::os::unix::fs::PermissionsExt;

    use pretty_assertions::assert_eq;

    use crate::kernels::cutile::tests::{cubin, definition};
    use crate::kernels::cutile::{MAXIMUM_ARTIFACT_BYTES, MAXIMUM_MANIFEST_BYTES, lowering_sha256};

    use super::*;

    /// Writes an executable shell fixture at a path selected explicitly by the test, and returns once it can run.
    ///
    /// A process that another test thread forks while this one writes the fixture inherits the descriptor of the
    /// fixture until it executes its own program, and Linux refuses to execute a file that is open for writing. The
    /// fixture is therefore started with `--version` until that succeeds.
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

    /// Creates an installation under `directory` with a `ptxas` that reports the pinned version, a `libnvvm` with
    /// the contents `nvvm`, and a `tileiras` that reports `version` and runs `body` for every other invocation.
    /// Returns the path of that `tileiras`.
    fn toolchain(directory: &Path, version: &str, body: &str) -> PathBuf {
        fs::create_dir_all(directory.join("bin")).unwrap();
        fs::create_dir_all(directory.join("lib")).unwrap();
        fs::write(directory.join("lib/libnvvm.so.4"), "nvvm").unwrap();
        script(&directory.join("bin/ptxas"), &format!("echo 'Cuda compilation tools, release 13.3, V{PTXAS_VERSION}'"));
        let tileiras = directory.join("bin/tileiras");
        script(
            &tileiras,
            &format!(
                "if [ \"$1\" = --version ]; then echo 'Cuda compilation tools, release 13.3, V{version}'; exit; fi\n\
                 {body}"
            ),
        );
        tileiras
    }

    /// Returns the versions that the installation of [`toolchain`] reports with the pinned `tileiras` version.
    fn versions() -> Versions {
        Versions {
            tileiras: TILEIRAS_VERSION.into(),
            ptxas: PTXAS_VERSION.into(),
            nvvm_sha256: hex::encode(Sha256::digest("nvvm")),
        }
    }

    /// Creates a temporary directory and returns it with its resolved path, which is the one that tools observe.
    fn directory() -> (tempfile::TempDir, PathBuf) {
        let directory = tempfile::tempdir().unwrap();
        let path = fs::canonicalize(directory.path()).unwrap();
        (directory, path)
    }

    /// Runs `script` with the system shell in `directory` under the process deadline of `options`.
    fn run(compiler: &Compiler, directory: &Path, script: &str, options: &Options) -> Result<(String, String), Error> {
        compiler.run(Path::new("/bin/sh"), directory, &["-c", script], options.process_timeout(), options)
    }

    #[test]
    fn test_compiler_new() {
        let compiler = Compiler::new("/explicit/tileiras".into());
        assert_eq!(compiler.tileiras, PathBuf::from("/explicit/tileiras"));
        assert!(!compiler.cancellation.load(Ordering::Acquire));
        assert_eq!(compiler.versions.get(), None);
    }

    #[test]
    fn test_compiler_with_cancellation() {
        let cancellation = Arc::new(AtomicBool::new(true));
        let compiler = Compiler::new("/explicit/tileiras".into()).with_cancellation(cancellation.clone());
        assert!(Arc::ptr_eq(&compiler.cancellation, &cancellation));
    }

    #[test]
    fn test_compiler_tileiras() {
        assert_eq!(Compiler::new("/explicit/tileiras".into()).tileiras(), Path::new("/explicit/tileiras"));
    }

    #[test]
    fn test_compiler_versions() {
        let (_guard, directory) = directory();
        let tileiras = toolchain(&directory, TILEIRAS_VERSION, "exit 9");
        let options = Options::default();
        let deadline = || Instant::now() + options.process_timeout();
        let compiler = Compiler::new(tileiras.clone());
        assert_eq!(compiler.versions(&options, deadline()).unwrap(), (versions(), tileiras.clone()));

        // `tileiras` prefers the toolkit location of `libnvvm`, and a selected link resolves to its installation.
        fs::create_dir_all(directory.join("nvvm/lib64")).unwrap();
        fs::write(directory.join("nvvm/lib64/libnvvm.so"), "toolkit").unwrap();
        let link = directory.join("link");
        std::os::unix::fs::symlink(&tileiras, &link).unwrap();
        let toolkit = Versions { nvvm_sha256: hex::encode(Sha256::digest("toolkit")), ..versions() };
        assert_eq!(Compiler::new(link).versions(&options, deadline()).unwrap(), (toolkit, tileiras.clone()));
        fs::remove_dir_all(directory.join("nvvm")).unwrap();

        // A compiler keeps the first installation that it found to be pinned.
        toolchain(&directory, "13.3.35", "exit 9");
        assert_eq!(compiler.versions(&options, deadline()).unwrap(), (versions(), tileiras.clone()));
        let found = Versions { tileiras: "13.3.35".into(), ..versions() };
        assert!(matches!(Compiler::new(tileiras.clone()).versions(&options, deadline()),
            Err(Error::Incompatible { message })
                if message == format!("requires tileiras 13.3.36 and ptxas 13.3.73, found {found:?}")));

        script(&tileiras, "echo 'tileiras'");
        assert!(matches!(Compiler::new(tileiras.clone()).versions(&options, deadline()),
            Err(Error::Tool { reason, stdout, stderr })
                if (reason.as_str(), stdout.as_str(), stderr.as_str())
                    == ("reported no recognizable version", "tileiras\n", "")));

        toolchain(&directory, TILEIRAS_VERSION, "exit 9");
        fs::remove_file(directory.join("bin/ptxas")).unwrap();
        assert!(matches!(Compiler::new(tileiras.clone()).versions(&options, deadline()),
            Err(Error::Unavailable { path, source })
                if path == directory.join("bin/ptxas") && source.kind() == io::ErrorKind::NotFound));

        fs::remove_file(directory.join("lib/libnvvm.so.4")).unwrap();
        let expected = format!(
            "`tileiras` requires `libnvvm` at `{}` or `{}`",
            directory.join("nvvm/lib64/libnvvm.so").display(),
            directory.join("lib/libnvvm.so.4").display(),
        );
        assert!(matches!(Compiler::new(tileiras.clone()).versions(&options, deadline()),
            Err(Error::MissingDependency { message }) if message == expected));

        fs::remove_file(&tileiras).unwrap();
        assert!(matches!(Compiler::new(tileiras.clone()).versions(&options, deadline()),
            Err(Error::Unavailable { path, source })
                if path == tileiras && source.kind() == io::ErrorKind::NotFound));
    }

    #[test]
    fn test_compiler_configuration_key() {
        let compiler = Compiler::new("/missing/tileiras".into());
        let target = Target::new(12, 1).unwrap();
        let schedule = KernelSchedule::default();
        let key = compiler.configuration_key(&target, &Options::default(), &schedule).unwrap();
        let configuration = serde_json::from_slice::<serde_json::Value>(&key).unwrap();
        assert_eq!(configuration["lowering_sha256"], serde_json::Value::from(lowering_sha256()));
        let short = Options::default().with_timeouts(Duration::from_millis(1), Duration::from_millis(2)).unwrap();
        assert_eq!(compiler.configuration_key(&target, &short, &schedule).unwrap(), key);
        assert_ne!(compiler.configuration_key(&Target::new(12, 0).unwrap(), &short, &schedule).unwrap(), key);
        assert_ne!(
            Compiler::new("/different/tileiras".into()).configuration_key(&target, &short, &schedule).unwrap(),
            key
        );
        // `pipeline_stages` and `buffering_depth` are ignored by cuTile lowering and compilation, so schedules that
        // differ only in those hints produce identical configuration keys for `KernelTuner` deduplication, while an
        // explicit scratch budget changes the key.
        assert_eq!(
            compiler
                .configuration_key(&target, &short, &schedule.with_pipeline_stages(NonZeroUsize::new(2).unwrap()),)
                .unwrap(),
            key,
        );
        assert_eq!(
            compiler
                .configuration_key(&target, &short, &schedule.with_buffering_depth(NonZeroUsize::new(3).unwrap()),)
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

    #[test]
    fn test_compiler_run() {
        let compiler = Compiler::new("/bin/sh".into());
        let (_guard, directory) = directory();
        let options = Options::default();
        assert_eq!(
            run(&compiler, &directory, "printf stdout; printf stderr >&2", &options).unwrap(),
            ("stdout".into(), "stderr".into())
        );
        // The tool observes its own directory as the search path and nothing else of the caller's environment.
        assert_eq!(
            run(&compiler, &directory, r#"printf '%s %s %s' "$PATH" "$TMPDIR" "${HOME-unset}""#, &options).unwrap(),
            (format!("/bin {} unset", directory.display()), String::new())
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
            ("recovered".into(), String::new())
        );
    }

    #[test]
    fn test_compiler_run_retains_unlinked_diagnostics() {
        let compiler = Compiler::new("/bin/sh".into());
        let (_guard, directory) = directory();
        let script = "rm stdout.log stderr.log; printf out; printf err >&2; exit 7";
        let error = run(&compiler, &directory, script, &Options::default()).unwrap_err();
        assert!(matches!(error, Error::Tool { reason, stdout, stderr }
            if (reason.as_str(), stdout.as_str(), stderr.as_str()) == ("exited with `exit status: 7`", "out", "err")));
    }

    #[test]
    fn test_compiler_run_diagnostic_limit() {
        let compiler = Compiler::new("/bin/sh".into());
        let (_guard, directory) = directory();
        let options = Options::default().with_maximum_diagnostic_bytes(3).unwrap();
        assert_eq!(run(&compiler, &directory, "printf abc", &options).unwrap(), ("abc".into(), "".into()));
        assert!(matches!(run(&compiler, &directory, "printf abcd; printf wxyz >&2", &options),
            Err(Error::Tool { reason, stdout, stderr }) if reason == "exceeded the diagnostic capture limit"
                && stdout == "abc" && stderr == "wxy"));
    }

    #[test]
    fn test_compiler_run_missing_tool() {
        let compiler = Compiler::new("/bin/sh".into());
        let (_guard, directory) = directory();
        let options = Options::default();
        let missing = directory.join("missing");
        assert!(matches!(compiler.run(&missing, &directory, &[], options.process_timeout(), &options),
            Err(Error::Unavailable { path, source }) if path == missing && source.kind() == io::ErrorKind::NotFound));
    }

    #[test]
    fn test_compiler_run_timeout() {
        let compiler = Compiler::new("/bin/sh".into());
        let (_guard, directory) = directory();
        let options = Options::default().with_timeouts(Duration::from_millis(20), Duration::from_millis(100)).unwrap();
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

    #[test]
    fn test_compiler_run_cancellation() {
        let (_guard, directory) = directory();
        let cancellation = Arc::new(AtomicBool::new(true));
        let compiler = Compiler::new("/bin/sh".into()).with_cancellation(cancellation.clone());
        let error = run(&compiler, &directory, "exit 99", &Options::default()).unwrap_err();
        assert!(matches!(error, Error::Tool { reason, stdout, stderr }
                if (reason.as_str(), stdout.as_str(), stderr.as_str()) == ("cancelled before launch", "", "")));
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
        assert!(matches!(error, Error::Tool { reason, stdout, stderr }
                if (reason.as_str(), stdout.as_str(), stderr.as_str()) == ("cancelled", "started", "")));
    }

    #[test]
    fn test_compiler_run_terminates_descendants() {
        let compiler = Compiler::new("/bin/sh".into());
        let (_guard, directory) = directory();
        let (stdout, stderr) =
            run(&compiler, &directory, "(sleep 0.2; : > survived) & printf done", &Options::default()).unwrap();
        assert_eq!((stdout.as_str(), stderr.as_str()), ("done", ""));
        std::thread::sleep(Duration::from_millis(300));
        assert!(!directory.join("survived").exists());
    }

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
                "timed out, failed to send SIGKILL to process group: {}",
                io::Error::from_raw_os_error(libc::EPERM)
            )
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
    fn test_classify() {
        let error = classify(Error::Unsupported { operation: "parameter", reason: "shape".into() });
        assert!(
            matches!(error, KernelCompilationError::Unsupported { owner, operation: "parameter", requested, capability }
            if owner == "ryft_cuda::kernels::cutile" && requested == "shape" && capability == "cuTile lowering")
        );
        assert!(matches!(classify(Error::MissingDependency { message: "absent".into() }),
            KernelCompilationError::Unavailable { message } if message == "absent"));
        assert!(matches!(classify(Error::Incompatible { message: "version".into() }),
            KernelCompilationError::Incompatible { message } if message == "version"));
        assert!(matches!(classify(Error::Invalid { message: "path".into() }),
            KernelCompilationError::Compiler(Error::Invalid { message }) if message == "path"));
    }

    #[test]
    fn test_compiler_admit() {
        let (_guard, directory) = directory();
        let compiler = Compiler::new(toolchain(&directory, TILEIRAS_VERSION, "exit 9"));
        let definition = definition(false);
        let kernel = VerifiedKernel::new(&definition, 1).unwrap();
        let target = Target::new(12, 1).unwrap();
        compiler.admit(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
    }

    #[test]
    fn test_compiler_admission_errors() {
        let (_guard, directory) = directory();
        let definition = definition(false);
        let kernel = VerifiedKernel::new(&definition, 1).unwrap();
        let target = Target::new(12, 1).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        let missing = directory.join("missing/bin/tileiras");
        let unpinned = toolchain(&directory, "13.3.35", "exit 9");
        let found = Versions { tileiras: "13.3.35".into(), ..versions() };
        for path in [PathBuf::from("relative/tileiras"), missing.clone(), unpinned.clone()] {
            let compiler = Compiler::new(path.clone());
            for error in [
                compiler.admit(&kernel, &target, &options, &schedule).unwrap_err(),
                compiler.compile(&kernel, &target, &options, &schedule).unwrap_err(),
            ] {
                match error {
                    KernelCompilationError::Compiler(Error::Invalid { message }) if path.is_relative() => {
                        assert_eq!(message, "`tileiras` executable must be an absolute path")
                    }
                    KernelCompilationError::Unavailable { message } if path == missing => {
                        assert!(message.starts_with(&format!("`{}`: ", missing.display())), "{message}")
                    }
                    KernelCompilationError::Incompatible { message } if path == unpinned => {
                        assert_eq!(message, format!("requires tileiras 13.3.36 and ptxas 13.3.73, found {found:?}"))
                    }
                    error => panic!("unexpected installation error: {error}"),
                }
            }
        }
    }

    #[test]
    fn test_compiler_compile() {
        let (_guard, directory) = directory();
        let fixture = directory.to_str().unwrap().replace('\'', "'\"'\"'");
        // The fixture keeps the bytecode that it received and answers with an independently generated cubin.
        let tileiras = toolchain(
            &directory,
            TILEIRAS_VERSION,
            &format!(
                r#"if [ "$*" != "--gpu-name sm_121 -O3 -o kernel.cubin kernel.tilebc" ]; then exit 42; fi
/bin/cp kernel.tilebc '{fixture}/received.tilebc'
/bin/cp '{fixture}/fixture.cubin' kernel.cubin
printf 'compiled fixture'"#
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
            .with_maximum_diagnostic_bytes(64)
            .unwrap()
            .with_maximum_artifact_bytes(cubin.len())
            .unwrap();
        let output = kernel.compile(&compiler, &target, &options, &schedule).unwrap();
        assert_eq!(output.artifact().bytes(), cubin);
        assert_eq!(
            output.arguments(),
            &[
                crate::CudaKernelParameterBinding::Array(0),
                crate::CudaKernelParameterBinding::I32(2),
                crate::CudaKernelParameterBinding::I32(3),
                crate::CudaKernelParameterBinding::I32(3),
                crate::CudaKernelParameterBinding::I32(1)
            ]
        );
        assert_eq!(output.semantic_key(), definition.semantic_key().unwrap());
        assert_eq!(output.configuration_key(), compiler.key(&target, &schedule).unwrap());
        let bytecode = fs::read(directory.join("received.tilebc")).unwrap();
        assert_eq!(bytecode, lowering::lower(&kernel, &options, &schedule).unwrap().bytecode());
        let manifest = serde_json::from_slice::<Manifest>(output.manifest()).unwrap();
        assert_eq!(manifest.versions, versions());
        assert_eq!(manifest.source_sha256, hex::encode(Sha256::digest(&bytecode)));
        assert_eq!((manifest.size_bytes, manifest.sha256), (cubin.len(), hex::encode(Sha256::digest(&cubin))));
        let restored = CompiledKernel::from_manifest(&kernel, output.manifest(), cubin.clone()).unwrap();
        assert_eq!(restored.artifact().bytes(), cubin);

        // The producer's tighter cubin limit is inclusive and independent of metadata and diagnostic retention.
        let options = options.with_maximum_artifact_bytes(cubin.len() - 1).unwrap();
        let error = compiler.compile(&kernel, &target, &options, &schedule).unwrap_err();
        let expected = format!(
            "returned invalid output: invalid cuTile artifact: `kernel.cubin` exceeds its {} byte limit",
            cubin.len() - 1
        );
        assert!(matches!(error, KernelCompilationError::Compiler(Error::Tool { reason, stdout, stderr })
            if reason == expected && stdout == "compiled fixture" && stderr.is_empty()));
    }

    #[test]
    fn test_compiler_compile_missing_and_malformed_outputs() {
        let (_guard, directory) = directory();
        let target = Target::new(12, 1).unwrap();
        let schedule = KernelSchedule::default();
        let definition = definition(false);
        let kernel = VerifiedKernel::new(&definition, 1).unwrap();
        for (files, diagnostic) in [
            ("", "returned invalid output: invalid cuTile artifact: cannot open `kernel.cubin`"),
            ("/bin/mkdir kernel.cubin", "returned invalid output: invalid cuTile artifact: `kernel.cubin` is not"),
            ("printf cubin > kernel.cubin", "returned invalid output: "),
            ("exit 3", "exited with `exit status: 3`"),
        ] {
            let body = format!("printf partial\nprintf diagnostics >&2\n{files}");
            let compiler = Compiler::new(toolchain(&directory, TILEIRAS_VERSION, &body));
            let error = compiler.compile(&kernel, &target, &Options::default(), &schedule).unwrap_err();
            assert!(matches!(error, KernelCompilationError::Compiler(Error::Tool { reason, stdout, stderr })
                if reason.starts_with(diagnostic) && stdout == "partial" && stderr == "diagnostics"));
        }
    }

    #[test]
    fn test_compiler_compile_timeout() {
        let (_guard, directory) = directory();
        let compiler = Compiler::new(toolchain(&directory, TILEIRAS_VERSION, "printf started\n/bin/sleep 30"));
        let target = Target::new(12, 1).unwrap();
        let definition = definition(false);
        let kernel = VerifiedKernel::new(&definition, 1).unwrap();
        // The version probes have the whole process deadline and the compilation has the shorter one.
        let options = Options::default().with_timeouts(Duration::from_millis(50), Duration::from_secs(20)).unwrap();
        let start = Instant::now();
        let error = compiler.compile(&kernel, &target, &options, &KernelSchedule::default()).unwrap_err();
        assert!(matches!(error, KernelCompilationError::Compiler(Error::Tool { reason, stdout, stderr })
            if (reason.as_str(), stdout.as_str(), stderr.as_str()) == ("timed out", "started", "")));
        assert!(start.elapsed() < Duration::from_secs(10));
    }

    #[test]
    fn test_compiler_compile_size_limits() {
        let (_guard, directory) = directory();
        let fixture = directory.to_str().unwrap().replace('\'', "'\"'\"'");
        let body = format!("/bin/cp '{fixture}/fixture.cubin' kernel.cubin");
        let compiler = Compiler::new(toolchain(&directory, TILEIRAS_VERSION, &body));
        let target = Target::new(12, 1).unwrap();
        let schedule = KernelSchedule::default();
        let options = Options::default();
        let definition = definition(false);
        let kernel = VerifiedKernel::new(&definition, 1).unwrap();
        let mut cubin = cubin();
        cubin.resize(MAXIMUM_ARTIFACT_BYTES, 0);
        fs::write(directory.join("fixture.cubin"), &cubin).unwrap();
        let output = compiler.compile(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(output.artifact().bytes().len(), MAXIMUM_ARTIFACT_BYTES);
        let mut encoded = output.manifest().to_vec();
        drop(output);
        let restored = CompiledKernel::from_manifest(&kernel, &encoded, cubin).unwrap();
        assert_eq!(restored.artifact().bytes().len(), MAXIMUM_ARTIFACT_BYTES);
        drop(restored);

        encoded.resize(MAXIMUM_MANIFEST_BYTES + 1, b' ');
        assert!(matches!(CompiledKernel::from_manifest(&kernel, &encoded, vec![]), Err(Error::Artifact { message })
            if message == "manifest or cubin exceeds the artifact size limit"));
        assert!(matches!(CompiledKernel::from_manifest(&kernel, b"{}", vec![0; MAXIMUM_ARTIFACT_BYTES + 1]),
            Err(Error::Artifact { message }) if message == "manifest or cubin exceeds the artifact size limit"));
    }
}
