//! Bounded `tileiras` discovery, subprocess invocation, and compiler manifests.
//!
//! [`Compiler`] writes Tile IR bytecode or specialized PTX into a private temporary directory and assembles it with
//! `tileiras` or its companion `ptxas`. The manifest of the resulting cubin records the toolchain, ABI and SHA-256
//! digest of the assembler input. [`CompiledKernel::from_manifest`] compares that digest against the current lowering
//! on every restoration. The relocatable compiler configuration key records the lowering digest together with the
//! SHA-256 digests of the installed `tileiras`, `ptxas`, and `libnvvm` files, [`Target`], code generation [`Options`],
//! and [`KernelSchedule`] bounds without launching compiler subprocesses. [`Compiler::from_configuration`] restores
//! that key for ahead-of-time and tuning compatibility checks without a compiler installation.
//!
//! `tileiras` loads NVVM from its own installation and runs the `ptxas` beside it. Each tool runs with `PATH` set to
//! its own directory and temporary files redirected to a private directory. On Windows the tool also inherits
//! `SystemRoot`. The caller's toolkit overrides (e.g., `CUDA_HOME`) cannot redirect companion selection during
//! execution.

use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::Builder;
use std::time::Instant;

use sha2::{Digest, Sha256};

use ryft_core::{ArrayIrOperation, ArrayOperation, ArrayType, Typed};
use ryft_kernels::{
    KernelCompilationError, KernelCompiler, KernelCompilerConfiguration, KernelCompilerReport, KernelOperation,
    KernelSchedule, KernelSetting, PeerKernel, VerifiedKernel,
};

use crate::kernels::cutile::intrinsics::CuTileExtension;
use crate::kernels::cutile::{
    Assembly, COMPILER_SCHEMA_VERSION, CompiledKernel, CompiledPeerKernel, Configuration, Error,
    MAXIMUM_MANIFEST_BYTES, Manifest, Options, Target, Toolchain, Versions, bytecode_version, lowering, semantic_key,
    staging_bytes,
};
use crate::kernels::processes::{FileIdentity, ProcessError, ProcessLimits, read_output_file};

#[cfg(windows)]
use crate::kernels::cutile::MINIMUM_CUDA_TOOLKIT_VERSION;

/// Compiles verified kernels with the selected CUDA toolkit or checks compatibility with a recorded configuration. The
/// compiler owns no CUDA runtime resources.
///
/// Reuse this compiler or its clones across bindings to share the installation digests and validated tool versions.
/// The first probe resolves the executable path and hashes `tileiras`, `ptxas` and `libnvvm` in parallel with two
/// helper threads. Later probes compare file metadata, including the selected library, and compilation checks it again
/// before returning the artifact. These checks detect ordinary installation updates but cannot make a concurrent update
/// atomic. Keep the installation stable for the lifetime of this compiler and its clones. Construct a new compiler
/// after an update.
///
/// The deadlines in [`Options::with_timeouts`] are cooperative. The compiler checks the time between steps and
/// supervises each child up to its deadline. A blocking system call, lowering, or process cleanup can delay the return
/// of an error. [`KernelCompiler::report`] describes the optimization hints sent to the assembler, which may choose a
/// different physical allocation as described by [`Options::with_worker_warps`].
///
/// The report lowers the kernel and adds a `partition[i]` setting for each array parameter the body accesses. Indices
/// follow [`Options::with_pointer_loads`]. A setting of [`KernelSetting::Applied`] means all accesses use partition
/// views, which `tileiras` can load and store in bulk. Otherwise, [`KernelSetting::Emulated`] identifies the first
/// access that computes a pointer per element and explains why. Use `report.require_applied("partition[0]")` to reject
/// this fallback. The report omits these settings for [`Options::with_ptx`] and when lowering fails. Check
/// [`KernelCompiler::admit`] for the underlying error.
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
    /// `RYFT_CUTILE_TILEIRAS` and then `CUTILE_TILEIRAS_PATH` override discovery even if the specified path is missing.
    /// Otherwise, discovery checks the NVIDIA wheels and executables in `VIRTUAL_ENV` and `CONDA_PREFIX`, the toolkit
    /// roots in `CUDA_TOOLKIT_PATH`, `CUDA_HOME` and `CUDA_PATH`, the default toolkit installation and finally `PATH`.
    /// If none contains the assembler, admission or compilation reports [`KernelCompilationError::Unavailable`] for the
    /// default installation after lowering.
    pub fn from_env() -> Self {
        #[cfg(not(windows))]
        let default = "/usr/local/cuda/bin/tileiras";

        #[cfg(windows)]
        let default = {
            let (major, minor) = MINIMUM_CUDA_TOOLKIT_VERSION;
            let root = std::env::var_os("ProgramFiles").unwrap_or_else(|| r"C:\Program Files".into());
            PathBuf::from(root).join(format!("NVIDIA GPU Computing Toolkit/CUDA/v{major}.{minor}/bin/tileiras.exe"))
        };

        Self::new(discover_tileiras(|name| std::env::var_os(name), default.as_ref()))
    }

    /// Restores a validated compiler configuration for ahead-of-time and tuning compatibility checks without invoking
    /// `tileiras` or a GPU runtime.
    ///
    /// A restored compiler can reproduce and verify its
    /// [configuration key](KernelCompilerConfiguration::configuration_key) for its recorded target, code generation
    /// options and schedule. Both [`KernelCompiler::admit`] and [`KernelCompiler::compile`] fail with
    /// [`KernelCompilationError::Compiler`] wrapping [`Error::Invalid`]. The recorded digest must match the current
    /// [lowering](crate::kernels::cutile::lowering_sha256). Configuration records cannot authenticate native code or
    /// its producer.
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

    /// Uses a caller-owned signal to cancel admission and compilation, including the compiler and its descendants.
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

    /// Compiles the same physical program for all ranks of a [`PeerKernel`] with default [`Options`]. Unicast pointers
    /// address peer inputs, peer outputs and any remote staging storage. Summed inputs and multicast outputs require
    /// multicast mappings and complete, aligned power-of-two tiles accessed through partition views. Each gathered
    /// input shard or multicast output shard must occupy a multiple of 16 bytes. The
    /// [launcher](crate::collectives::CudaPeerKernel) supplies the NVLink mappings and resets the publication flags
    /// before any rank starts. Each copy tile and the combined flags checked by a consumer must fit in 64 KiB.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Initialization`] if the body fails verification, [`Error::Unsupported`] for unsupported targets
    /// or operations, and [`Error::Incompatible`] for compiler versions older than CUDA 13.5. Propagates errors from
    /// lowering, assembling or validating the resulting cubin.
    pub fn compile_peer(
        &self,
        kernel: &PeerKernel,
        target: Target,
        schedule: &KernelSchedule,
    ) -> Result<CompiledPeerKernel, Error> {
        self.compile_peer_with_options(kernel, target, &Options::default(), schedule)
    }

    /// Compiles all ranks of a [peer kernel](PeerKernel) with explicit cuTile [options](Options). The target, options
    /// and schedule apply to all ranks. Manifest restoration repeats lowering with the same code generation settings,
    /// including the store policy for staged copies and outputs.
    ///
    /// The [persistent worker count](KernelSchedule::with_persistent_workers) caps the number of blocks in each
    /// launch of a non-empty explicit grid without staged exchanges. Each block visits its tiles in cyclic order.
    /// Use [per-shard launches](Options::with_per_shard_launches) for independently mapped gathers.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::compile_peer`]. The supplied options also govern the instruction budget,
    /// tool deadlines and artifact size limits.
    pub fn compile_peer_with_options(
        &self,
        kernel: &PeerKernel,
        target: Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<CompiledPeerKernel, Error> {
        let verified = kernel.definition().verify()?;
        let compiled = self.compile_with_peers(&verified, Some(kernel), target, options, schedule)?;
        Ok(CompiledPeerKernel { definition: kernel.clone(), compiled })
    }

    /// Assembles the verified program with the peer bindings from its definition, if any.
    fn compile_with_peers<E: CuTileExtension>(
        &self,
        kernel: &VerifiedKernel<'_, E>,
        peer: Option<&PeerKernel>,
        target: Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<CompiledKernel, Error> {
        let deadline = self.validate_invocation(options)?;
        let assembly = Assembly::new(kernel, peer, target, options, schedule)?;
        let peers = peer.map_or(&[][..], PeerKernel::peers);
        let semantic_key = semantic_key(kernel, peer)?;

        let (versions, pinned) = self.versions(options, deadline)?;
        if !peers.is_empty() {
            // The same compiler may have cached these versions when compiling a local kernel.
            versions.validate(bytecode_version(peers))?;
        }

        let configuration = Configuration::new(pinned.toolchain.clone(), target, options, schedule);
        configuration.validate()?;

        let configuration_key = serde_json::to_vec(&configuration)?;

        let directory = tempfile::tempdir()?;
        let (tool, source, line_info) = if assembly.ptx.is_some() {
            (&pinned.ptxas, "kernel.ptx", "--generate-line-info")
        } else {
            (&pinned.tileiras, "kernel.tilebc", "--lineinfo")
        };
        fs::write(directory.path().join(source), assembly.source())?;
        let optimization = format!("-O{}", options.optimization_level());
        let mut arguments = vec!["--gpu-name", &assembly.target, &optimization];
        if options.line_info() {
            arguments.push(line_info);
        }

        // Only `tileiras` accepts this flag.
        let remarks = options.remarks() && assembly.ptx.is_none();
        if remarks {
            arguments.push("--remarks=all");
        }

        arguments.extend(["-o", "kernel.cubin", source]);

        let compiler_deadline = deadline.min(Instant::now() + options.compiler_timeout());
        let (stdout, stderr) = self.run(tool, directory.path(), &arguments, compiler_deadline, options)?;

        let read_output = || -> Result<CompiledKernel, Error> {
            let cubin = read_output_file(directory.path(), "kernel.cubin", options.maximum_artifact_bytes())?;
            let manifest = Manifest {
                schema: COMPILER_SCHEMA_VERSION,
                versions,
                semantic_digest: hex::encode(Sha256::digest(&semantic_key)),
                configuration_key,
                source_sha256: hex::encode(Sha256::digest(assembly.source())),
                target: assembly.target,
                symbol: assembly.ptx.as_ref().map_or("ryft_cutile_kernel", |ptx| ptx.artifact().symbol()).into(),
                calling_convention: "cutile_python_v2".into(),
                staging_bytes: staging_bytes(peer),
                grid: assembly.grid,
                parameters: assembly.tile_ir.into_parameters(),
                block: assembly.block,
                shared_memory_bytes: assembly.shared_memory_bytes,
                size_bytes: cubin.len(),
                sha256: hex::encode(Sha256::digest(&cubin)),
            };

            CompiledKernel::from_compilation(
                kernel,
                peer,
                manifest,
                cubin,
                semantic_key,
                assembly.programs_per_shard,
                assembly.ptx.as_ref(),
            )
        };

        let mut output = match read_output() {
            Ok(output) => output,
            Err(error) => {
                return Err(Error::Tool { reason: format!("returned invalid output: {error}"), stdout, stderr });
            }
        };

        // Include cleanup of the temporary assembler inputs and output in the compilation deadline.
        drop(directory);

        // The tools can change between the probe and assembly. Never publish the new image under an old key.
        pinned.validate_files()?;

        if self.cancellation.load(Ordering::Acquire) {
            return Err(Error::Tool { reason: "canceled".into(), stdout, stderr });
        }

        if Instant::now() >= deadline {
            return Err(Error::Tool { reason: "timed out".into(), stdout, stderr });
        }

        output.remarks = remarks.then_some(stdout);
        Ok(output)
    }

    /// Validates the requested configuration even when a body-specific tuning key can omit some of its settings.
    fn configuration(
        &self,
        target: Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<Configuration, Error> {
        if let Some(recorded) = &self.configuration {
            if !recorded.matches(target, options, schedule) {
                return Err(Error::Invalid {
                    message: "requested options differ from recorded compiler configuration".into(),
                });
            }
            return Ok(recorded.clone());
        }

        let deadline = self.validate_invocation(options)?;
        let pinned = self.installation(deadline)?;
        Ok(Configuration::new(pinned.toolchain.clone(), target, options, schedule))
    }

    /// Rejects an empty `tileiras` executable path before lowering or installation inspection.
    fn validate_path(&self) -> Result<(), Error> {
        if self.tileiras.as_os_str().is_empty() {
            return Err(Error::Invalid { message: "`tileiras` executable path must not be empty".into() });
        }
        Ok(())
    }

    /// Checks that the compiler can start a new invocation and returns its deadline before lowering begins.
    fn validate_invocation(&self, options: &Options) -> Result<Instant, Error> {
        if self.configuration.is_some() {
            return Err(Error::Invalid {
                message: "recorded compiler configuration cannot admit or compile kernels".into(),
            });
        }
        self.validate_path()?;
        let deadline = Instant::now()
            .checked_add(options.process_timeout())
            .ok_or_else(|| Error::Invalid { message: "process timeout overflows host clock".into() })?;
        self.validate_progress(deadline)?;
        Ok(deadline)
    }

    /// Returns the limits of one invocation, which every step and every tool observes.
    fn limits(&self, deadline: Instant) -> ProcessLimits<'_> {
        ProcessLimits::new(&self.cancellation, deadline)
    }

    /// Checks cancellation and the remaining wall-clock budget before starting work or launching a tool.
    fn validate_progress(&self, deadline: Instant) -> Result<(), Error> {
        Ok(self.limits(deadline).validate()?)
    }

    /// Digests a regular file under the limits of this compiler.
    fn digest_regular_file(&self, path: &Path, deadline: Instant) -> Result<(String, FileIdentity), Error> {
        Ok(self.limits(deadline).digest_regular_file(path)?)
    }

    /// Resolves and digests the installed `tileiras`, `ptxas`, and `libnvvm` files without starting any subprocess.
    fn probe_installation(&self, deadline: Instant) -> Result<PinnedInstallation, Error> {
        // `tileiras` locates its companions from its own canonicalized location, and so does this probe.
        let tileiras = fs::canonicalize(&self.tileiras)
            .map_err(|source| Error::Unavailable { path: self.tileiras.clone(), source })?;
        let ptxas = tileiras.with_file_name(if cfg!(windows) { "ptxas.exe" } else { "ptxas" });
        let installation = tileiras.parent().and_then(Path::parent).unwrap_or(Path::new("/"));

        // The toolkit and the NVIDIA Python wheels install NVVM in different locations, in this search order.
        let libraries = if cfg!(windows) {
            [installation.join("nvvm/bin/x64/nvvm64_40_0.dll"), installation.join("bin/x86_64/nvvm64_40_0.dll")]
        } else {
            [installation.join("nvvm/lib64/libnvvm.so"), installation.join("lib/libnvvm.so.4")]
        };

        // Each file has an independent SHA-256 digest. Hash the companions alongside the assembler under the same
        // deadline, then collect the results in probe order so a missing library still takes precedence over `ptxas`.
        let ((tileiras_sha256, assembler), (nvvm_sha256, library), (ptxas_sha256, companion)) =
            std::thread::scope(|scope| {
                let library = Builder::new()
                    .spawn_scoped(scope, || self.digest_regular_file(nvvm_library(&libraries)?.0, deadline))?;
                let companion = Builder::new().spawn_scoped(scope, || self.digest_regular_file(&ptxas, deadline))?;
                let assembler = self.digest_regular_file(&tileiras, deadline)?;
                let library = library.join().expect("NVVM digest worker panicked")?;
                let companion = companion.join().expect("ptxas digest worker panicked")?;
                Ok::<_, Error>((assembler, library, companion))
            })?;

        Ok(PinnedInstallation {
            tileiras,
            ptxas,
            libraries,
            identities: [assembler, companion, library],
            toolchain: Toolchain { tileiras_sha256, ptxas_sha256, nvvm_sha256 },
            versions: OnceLock::new(),
        })
    }

    /// Shares the initial digests across clones, checking for subsequent changes without rereading the binaries.
    fn installation(&self, deadline: Instant) -> Result<&PinnedInstallation, Error> {
        self.validate_progress(deadline)?;
        let pinned = if let Some(pinned) = self.installation.get() {
            pinned
        } else {
            let probed = self.probe_installation(deadline)?;

            let observed = probed.toolchain.clone();
            let pinned = self.installation.get_or_init(|| probed);
            if pinned.toolchain != observed {
                return Err(PinnedInstallation::changed());
            }
            pinned
        };

        pinned.validate_files()?;
        self.validate_progress(deadline)?;
        Ok(pinned)
    }

    /// Returns the installed toolchain versions and the [`PinnedInstallation`] of the first probe after checking
    /// compatibility with [`MINIMUM_CUDA_TOOLKIT_VERSION`](crate::kernels::cutile::MINIMUM_CUDA_TOOLKIT_VERSION).
    fn versions(&self, options: &Options, deadline: Instant) -> Result<(Versions, &PinnedInstallation), Error> {
        let pinned = self.installation(deadline)?;
        if let Some(cached) = pinned.versions.get() {
            return Ok((cached.clone(), pinned));
        }

        let version = |tool: &Path| -> Result<String, Error> {
            // Give each query fresh diagnostic files. After truncation and reuse, removing a log can take longer
            // than running both tools.
            let directory = tempfile::tempdir()?;
            let (stdout, stderr) = self.run(tool, directory.path(), &["--version"], deadline, options)?;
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
        versions.validate(bytecode_version(&[]))?;

        pinned.validate_files()?;
        self.validate_progress(deadline)?;
        Ok((pinned.versions.get_or_init(|| versions).clone(), pinned))
    }

    /// Runs `tool` under the limits of this compiler and returns its output.
    fn run(
        &self,
        tool: &Path,
        directory: &Path,
        arguments: &[&str],
        deadline: Instant,
        options: &Options,
    ) -> Result<(String, String), Error> {
        Ok(self.limits(deadline).run(tool, directory, arguments, options.maximum_diagnostic_bytes())?)
    }
}

impl KernelCompilerConfiguration for Compiler {
    type Target = Target;
    type Options = Options;
    type Error = Error;

    fn configuration_key(
        &self,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<Vec<u8>, KernelCompilationError<Error>> {
        let configuration = self.configuration(*target, options, schedule)?;
        Ok(serde_json::to_vec(&configuration).map_err(Error::from)?)
    }

    fn code_generation_key(
        &self,
        target: &Target,
        options: &Options,
        report: &KernelCompilerReport,
    ) -> Result<Vec<u8>, KernelCompilationError<Error>> {
        let mut configuration = self.configuration(*target, options, &report.requested_schedule())?;
        configuration.persistent_workers = report.effective_schedule().persistent_workers();
        Ok(serde_json::to_vec(&configuration).map_err(Error::from)?)
    }
}

impl<E: CuTileExtension> KernelCompiler<E> for Compiler {
    type Output = CompiledKernel;

    fn report(
        &self,
        kernel: &VerifiedKernel<'_, E>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> KernelCompilerReport {
        let mut effective = KernelSchedule::new();
        let extents = kernel.definition().operation().grid().static_extents().unwrap();
        let explicit = !extents.is_empty() && !extents.contains(&0);
        if explicit && let Some(workers) = schedule.persistent_workers() {
            effective = effective.with_persistent_workers(workers);
        }

        let mut report = KernelCompilerReport::new(*schedule, effective)
            .with_setting("optimization_level", KernelSetting::Applied(options.optimization_level().to_string()))
            .with_setting("line_info", KernelSetting::Applied(options.line_info().to_string()));

        if !explicit && let Some(workers) = schedule.persistent_workers() {
            report = report.with_setting(
                "persistent_workers",
                KernelSetting::Rejected {
                    requested: workers.to_string(),
                    reason: "persistent workers require a non-empty unstaged grid".into(),
                },
            );
        }

        if options.per_shard {
            report = report.with_setting(
                "per_shard",
                KernelSetting::Rejected {
                    requested: "true".into(),
                    reason: "per-shard launches require a peer gather".into(),
                },
            );
        }

        if let Some(ptx) = &options.ptx {
            let setting = match semantic_key(kernel, None).and_then(|key| ptx.validate(&key, *target, options)) {
                Ok(()) => KernelSetting::Applied(ptx.digest()),
                Err(error) => KernelSetting::Rejected { requested: ptx.digest(), reason: error.to_string() },
            };
            report = report.with_setting("ptx", setting).with_ignored_loop_pipelines(kernel);
        } else {
            // Only the lowering knows which indices are proven and which accesses use partition views. Admission
            // returns the error of a kernel that cannot be lowered.
            let tile_ir = lowering::lower_with_peers(kernel, None, *target, options, schedule).ok();

            report = report.with_dense_body(kernel, |id, operation| match operation {
                KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(_))
                    if tile_ir.as_ref().is_some_and(|module| module.clamped().contains(&id)) =>
                {
                    Some(KernelSetting::Emulated {
                        requested: "checked index".into(),
                        effective: "index limited to its valid range".into(),
                    })
                }
                KernelOperation::Extension(operation) => {
                    Some(KernelSetting::Applied(operation.intrinsic().to_string()))
                }
                KernelOperation::AsyncCopy(_) => Some(KernelSetting::Emulated {
                    requested: "async copy".into(),
                    effective: "private snapshot published at wait".into(),
                }),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(dot))) => {
                    let body = kernel.definition().body();
                    let instruction = body.instruction(id).unwrap();
                    let region = body.region(id.region()).unwrap();
                    let [lhs, rhs, output] =
                        [instruction.inputs()[0], instruction.inputs()[1], instruction.outputs()[0]].map(|atom| {
                            let r#type = region.atoms()[atom.index()].r#type();
                            <&ArrayType>::try_from(r#type.as_ref()).unwrap().data_type()
                        });

                    Some(match lowering::dot_precision(dot, [lhs, rhs], output) {
                        Ok((_, operand, accumulator, _)) => KernelSetting::Applied(format!(
                            "Tile IR MMA, {operand:?} operands, {accumulator:?} accumulation",
                        )),
                        Err(error) => {
                            KernelSetting::Rejected { requested: "Tile IR MMA".into(), reason: error.to_string() }
                        }
                    })
                }
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ScaledDot(_))) => {
                    Some(KernelSetting::Rejected {
                        requested: "scaled dot".into(),
                        reason: "packed cuTile MMA does not preserve portable scaled-dot rounding".into(),
                    })
                }
                _ => None,
            });

            if let Some(tile_ir) = &tile_ir {
                for (index, access) in tile_ir.accesses().iter().enumerate() {
                    let Some(access) = access else { continue };
                    let setting = match access {
                        Ok(()) => KernelSetting::Applied("partition view".into()),
                        Err(access) => KernelSetting::Emulated {
                            requested: "partition view".into(),
                            effective: access.describe(kernel),
                        },
                    };
                    report = report.with_setting(format!("partition[{index}]"), setting);
                }
            }
        }

        if options.static_shapes {
            report = report.with_setting("static_shapes", KernelSetting::Applied("true".into()));
        }

        if let Some(size) = options.cluster_size {
            let setting = if size > 1 && target.compute_capability().0 < 9 {
                KernelSetting::Rejected {
                    requested: size.to_string(),
                    reason: "cooperative CTAs require compute capability 9.0 or newer".into(),
                }
            } else {
                KernelSetting::Applied(size.to_string())
            };
            report = report.with_setting("cluster_size", setting);
        }

        if !options.pointer_loads().is_empty() {
            let requested = format!("{:?}", options.pointer_loads());
            let setting = match options.validate_pointer_loads(kernel) {
                Ok(()) => KernelSetting::Applied(requested),
                Err(error) => KernelSetting::Rejected { requested, reason: error.to_string() },
            };
            report = report.with_setting("pointer_loads", setting);
        }

        if !options.tma_stores() {
            report = report.with_setting("tma_stores", KernelSetting::Applied("false".into()));
        }

        for (name, value) in [("worker_warps", options.worker_warps()), ("occupancy", options.occupancy())] {
            if let Some(value) = value {
                report = report.with_setting(name, KernelSetting::Applied(value.to_string()));
            }
        }

        if let Some(bytes) = schedule.maximum_scratch_bytes() {
            report = report.with_setting(
                "maximum_scratch_bytes",
                KernelSetting::Rejected {
                    requested: bytes.to_string(),
                    reason: "cuTile does not expose a validated compiler scratch-memory bound".into(),
                },
            );
        }

        report
    }

    fn admit(
        &self,
        kernel: &VerifiedKernel<'_, E>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<(), KernelCompilationError<Error>> {
        let deadline = self.validate_invocation(options)?;
        Assembly::new(kernel, None, *target, options, schedule)?;
        self.versions(options, deadline)?;
        Ok(())
    }

    #[inline]
    fn compile(
        &self,
        kernel: &VerifiedKernel<'_, E>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<CompiledKernel, KernelCompilationError<Error>> {
        self.compile_with_peers(kernel, None, *target, options, schedule)
            .map_err(KernelCompilationError::from)
    }
}

impl From<Error> for KernelCompilationError<Error> {
    fn from(error: Error) -> Self {
        let (cause, location) = match &error {
            Error::Instruction { location, source } => (source.as_ref(), Some(location.clone())),
            error => (error, None),
        };
        if let Error::Unsupported { operation, reason } = cause {
            return Self::Unsupported {
                owner: "ryft_cuda::kernels::cutile".to_owned(),
                operation,
                requested: reason.clone(),
                capability: "cuTile lowering".to_owned(),
                location: location.map(Box::new),
                source: Some(Box::new(error.into_cause())),
            };
        }

        match error {
            Error::Unavailable { path, source } => {
                Self::Unavailable { message: format!("`{}`: {source}", path.display()) }
            }
            Error::MissingDependency { message } => Self::Unavailable { message },
            Error::Incompatible { message } => Self::Incompatible { message },
            error => Self::Compiler(error),
        }
    }
}

impl From<ProcessError> for Error {
    fn from(error: ProcessError) -> Self {
        match error {
            ProcessError::NotRegularFile { path } => {
                Self::Invalid { message: format!("`{}` is not a regular file", path.display()) }
            }
            ProcessError::Unavailable { path, source } => Self::Unavailable { path, source },
            ProcessError::Failed { reason, stdout, stderr } => Self::Tool { reason, stdout, stderr },
            ProcessError::InvalidOutput { message } => Self::Artifact { message },
            #[cfg(not(any(unix, windows)))]
            ProcessError::Unsupported => {
                Self::Incompatible { message: "compiler process isolation requires Unix or Windows".into() }
            }
            ProcessError::Io(error) => Self::Io(error),
        }
    }
}

/// Pinned canonical installation paths, initial file digests, and lazily probed tool versions.
#[derive(Debug)]
struct PinnedInstallation {
    /// Canonicalized `tileiras` executable path.
    tileiras: PathBuf,

    /// Companion `ptxas` executable path beside `tileiras`.
    ptxas: PathBuf,

    /// Candidate `libnvvm` paths in the search order of `tileiras`.
    libraries: [PathBuf; 2],

    /// File identities in `tileiras`, `ptxas`, and `libnvvm` order.
    identities: [FileIdentity; 3],

    /// SHA-256 digests of the three files observed when this installation was first pinned.
    toolchain: Toolchain,

    /// Compatible `tileiras` and `ptxas` version strings observed on the first process probe.
    versions: OnceLock<Versions>,
}

impl PinnedInstallation {
    /// Reports replacement of any component after pinning, including a concurrent initial probe.
    fn changed() -> Error {
        Error::Incompatible { message: "cuTile compiler installation changed on disk after initial probe".into() }
    }

    /// Resolves the library again because a new higher-priority library can change the toolchain even if the previously
    /// selected file has not changed.
    fn validate_files(&self) -> Result<(), Error> {
        let tileiras = fs::metadata(&self.tileiras)
            .map_err(|source| Error::Unavailable { path: self.tileiras.clone(), source })?;
        let ptxas =
            fs::metadata(&self.ptxas).map_err(|source| Error::Unavailable { path: self.ptxas.clone(), source })?;

        let files = [tileiras, ptxas, nvvm_library(&self.libraries)?.1];
        for (metadata, expected) in files.into_iter().zip(self.identities) {
            if !metadata.is_file() || FileIdentity::from_metadata(&metadata)? != expected {
                return Err(Self::changed());
            }
        }
        Ok(())
    }
}

/// Returns the first regular `libnvvm` file and its metadata in the search order of the selected `tileiras`.
fn nvvm_library(candidates: &[PathBuf; 2]) -> Result<(&Path, fs::Metadata), Error> {
    for candidate in candidates {
        match fs::metadata(candidate) {
            Ok(metadata) if metadata.is_file() => return Ok((candidate, metadata)),
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    Err(Error::MissingDependency {
        message: format!(
            "`tileiras` requires `libnvvm` at `{}` or `{}`",
            candidates[0].display(),
            candidates[1].display(),
        ),
    })
}

/// Resolves a candidate `tileiras` executable from environment variables, active Python/Conda environments, standard
/// CUDA toolkit roots, and `PATH`, falling back to `default_cuda` when none exist on disk.
fn discover_tileiras(lookup: impl Fn(&str) -> Option<OsString>, default_cuda: &Path) -> PathBuf {
    let executable = if cfg!(windows) { "tileiras.exe" } else { "tileiras" };
    let variable = |name| lookup(name).filter(|value| !value.is_empty()).map(PathBuf::from);
    if let Some(path) = variable("RYFT_CUTILE_TILEIRAS").or_else(|| variable("CUTILE_TILEIRAS_PATH")) {
        return path;
    }

    for prefix in ["VIRTUAL_ENV", "CONDA_PREFIX"].into_iter().filter_map(variable) {
        #[cfg(not(windows))]
        if let Ok(entries) = fs::read_dir(prefix.join("lib")) {
            // Select the newest Python installation containing the wheel in one pass. Compare versions numerically
            // so that `python3.10` follows `python3.9` and accept free-threaded builds such as `python3.13t`.
            let wheel = entries
                .filter_map(|entry| {
                    let entry = entry.ok()?;
                    let name = entry.file_name();
                    let suffix = name.to_str()?.strip_prefix("python")?;
                    let version = suffix.split_once('.').and_then(|(major, minor)| {
                        let minor = minor.trim_end_matches(|c: char| c.is_ascii_alphabetic());
                        Some((major.parse::<u32>().ok()?, minor.parse::<u32>().ok()?))
                    });
                    let path = entry.path().join("site-packages/nvidia/cu13/bin").join(executable);
                    path.is_file().then_some((version, path))
                })
                .max();
            if let Some((_, path)) = wheel {
                return path;
            }
        }

        #[cfg(not(windows))]
        let directories = ["bin"];
        #[cfg(windows)]
        let directories = ["Lib/site-packages/nvidia/cu13/bin", "Library/bin", "Scripts"];
        for directory in directories {
            let path = prefix.join(directory).join(executable);
            if path.is_file() {
                return path;
            }
        }
    }

    for root in ["CUDA_TOOLKIT_PATH", "CUDA_HOME", "CUDA_PATH"].into_iter().filter_map(variable) {
        let candidate = root.join("bin").join(executable);
        if candidate.is_file() {
            return candidate;
        }
    }

    if !default_cuda.is_file()
        && let Some(paths) = lookup("PATH")
    {
        for directory in std::env::split_paths(&paths).filter(|path| !path.as_os_str().is_empty()) {
            let candidate = directory.join(executable);
            if candidate.is_file() {
                return candidate;
            }
        }
    }

    default_cuda.to_path_buf()
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    #[cfg(any(unix, windows))]
    use std::time::Duration;

    #[cfg(any(unix, windows))]
    use indoc::indoc;

    use ryft_core::{DataType, DotInputPrecision, DotOperation, Operation, ProgramError};
    use ryft_kernels::{KERNEL_CALL_OPERATION_NAME, KernelDefinition, KernelInstructionLocation, PeerBinding};
    use ryft_macros::kernel;

    use crate::kernels::cutile::tests::{
        definition, dot_definition, partial_matmul, peer_copy, private_copy, selected_rows,
    };
    use crate::kernels::processes::tests::directory;

    #[cfg(unix)]
    use crate::kernels::cutile::lowering_sha256;
    #[cfg(unix)]
    use crate::kernels::cutile::ptx::PtxKernel;
    #[cfg(unix)]
    use crate::kernels::cutile::tests::{cubin, test_toolchain};
    #[cfg(unix)]
    use crate::kernels::processes::tests::script;
    #[cfg(unix)]
    use crate::tests::test_cubin;
    #[cfg(unix)]
    use crate::{CudaArtifactFormat, CudaKernelArtifact, CudaKernelLaunchDimensions, CudaKernelParameterBinding};

    use super::*;

    /// Default `tileiras` version used by synthetic test toolchains.
    #[cfg(unix)]
    const TEST_TILEIRAS_VERSION: &str = "13.3.36";

    /// Default `ptxas` version used by synthetic test toolchains.
    #[cfg(unix)]
    const TEST_PTXAS_VERSION: &str = "13.3.73";

    /// Creates an installation under `directory` with a `ptxas` reporting [`TEST_PTXAS_VERSION`], a `libnvvm` with the
    /// contents `nvvm`, and a `tileiras` that reports `version` and runs `body` for every other invocation. Returns the
    /// path of that `tileiras`.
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
        let executable = if cfg!(windows) { "tileiras.exe" } else { "tileiras" };
        let default = root.join("default-cuda/bin").join(executable);
        let install = |directory: &Path| {
            fs::create_dir_all(directory).unwrap();
            let path = directory.join(executable);
            fs::write(&path, b"").unwrap();
            path
        };

        let venv = root.join("venv");
        let conda = root.join("conda");
        let toolkit = root.join("toolkit");
        let home = root.join("cuda-home");
        let path = root.join("path-bin");
        let override_path = root.join("missing").join(executable);
        let discover = |entries: &[(&str, &Path)]| {
            discover_tileiras(
                |name| entries.iter().find(|(key, _)| *key == name).map(|(_, path)| path.as_os_str().to_owned()),
                &default,
            )
        };

        // An explicit override wins even if its target does not exist yet.
        assert_eq!(
            discover(&[("RYFT_CUTILE_TILEIRAS", &override_path), ("CUTILE_TILEIRAS_PATH", &default)]),
            override_path,
        );
        assert_eq!(discover(&[("CUTILE_TILEIRAS_PATH", &override_path), ("VIRTUAL_ENV", &venv)]), override_path);

        // Prefer the newest Python version with an installed wheel, skipping a newer empty environment.
        #[cfg(not(windows))]
        let wheel = {
            install(&venv.join("lib/python3.9/site-packages/nvidia/cu13/bin"));
            fs::create_dir_all(venv.join("lib/python3.14")).unwrap();
            install(&venv.join("lib/python3.13t/site-packages/nvidia/cu13/bin"))
        };
        #[cfg(windows)]
        let wheel = install(&venv.join("Lib/site-packages/nvidia/cu13/bin"));
        let binary = install(&conda.join(if cfg!(windows) { "Library/bin" } else { "bin" }));
        let toolkit_binary = install(&toolkit.join("bin"));
        let home_binary = install(&home.join("bin"));
        assert_eq!(discover(&[("VIRTUAL_ENV", &venv), ("CONDA_PREFIX", &conda)]), wheel);
        assert_eq!(discover(&[("CONDA_PREFIX", &conda), ("CUDA_TOOLKIT_PATH", &toolkit)]), binary);

        // Skip stale roots, then search the default installation before non-empty PATH entries.
        assert_eq!(discover(&[("CUDA_TOOLKIT_PATH", &toolkit), ("CUDA_HOME", &home)]), toolkit_binary);
        assert_eq!(discover(&[("CUDA_TOOLKIT_PATH", &root), ("CUDA_HOME", &home)]), home_binary);
        assert_eq!(discover(&[("CUDA_PATH", &toolkit)]), toolkit_binary);
        assert_eq!(discover(&[]), default);

        let path_binary = install(&path);
        let joined = std::env::join_paths([Path::new(""), path.as_path()]).unwrap();
        let entries = [("PATH", Path::new(&joined))];
        assert_eq!(discover(&entries), path_binary);
        install(default.parent().unwrap());
        assert_eq!(discover(&entries), default);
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
        let kernel = definition.verify().unwrap();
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

        // The size limit includes JSON whitespace.
        let mut padded = bytes.clone();
        padded.resize(MAXIMUM_MANIFEST_BYTES, b' ');
        let restored = Compiler::from_configuration(&padded).unwrap();
        assert_eq!(restored.configuration_key(&target, &options, &schedule).unwrap(), bytes);
        padded.push(b' ');
        assert!(matches!(
            Compiler::from_configuration(&padded),
            Err(Error::Invalid { message }) if message == "compiler configuration exceeds 1 MiB",
        ));

        // Malformed and stale configurations are rejected.
        assert!(matches!(Compiler::from_configuration(b"not-json"), Err(Error::Json(_))));

        let mut zero_workers = serde_json::from_slice::<serde_json::Value>(&bytes).unwrap();
        zero_workers["persistent_workers"] = serde_json::json!(0);
        assert!(matches!(
            Compiler::from_configuration(&serde_json::to_vec(&zero_workers).unwrap()),
            Err(Error::Json(_))
        ));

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
    fn test_compiler_compile_peer() {
        let (_guard, root) = directory();
        let fixture = root.to_str().unwrap().replace('\'', "'\"'\"'");
        let tileiras = toolchain(
            &root,
            "13.5.0",
            &format!(
                "/bin/cp kernel.tilebc '{fixture}/received.tilebc'\n/bin/cp '{fixture}/fixture.cubin' kernel.cubin",
            ),
        );
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new();
        let peers = [PeerBinding::Input { parameter: 1, source: 0 }, PeerBinding::Output { parameter: 2 }];
        let peer = PeerKernel::new(dot_definition(DotOperation::matmul()), peers.to_vec()).unwrap();
        let verified = peer.definition().verify().unwrap();

        // Local admission populates the version cache. The same toolchain is still too old for peer access.
        let compiler = Compiler::new(&tileiras);
        compiler.admit(&verified, &target, &Options::default(), &schedule).unwrap();
        assert!(matches!(
            compiler.compile_peer(&peer, target, &schedule),
            Err(Error::Incompatible { message }) if message ==
                "requires CUDA toolkit `13.5` or newer, found `tileiras` `13.5.0` and `ptxas` `13.3.73`",
        ));
        assert!(!root.join("received.tilebc").exists());

        // Both matrix loads and the store use complete partition views.
        script(&root.join("bin/ptxas"), "echo 'Cuda compilation tools, release 13.5, V13.5.1'");
        let compiler = Compiler::new(tileiras);
        let cubin = test_cubin(100, &[]);
        fs::write(root.join("fixture.cubin"), &cubin).unwrap();
        let result = compiler.compile_peer(&peer, target, &schedule).unwrap();
        let bytecode = fs::read(root.join("received.tilebc")).unwrap();
        assert_eq!(&bytecode[8..12], &[13, 5, 0, 0]);
        assert_eq!(result.artifact().bytes(), cubin);
        assert_eq!(result.definition().peers(), &peers);
        let restored = CompiledPeerKernel::from_manifest(&peer, result.manifest(), cubin.clone()).unwrap();
        assert_eq!(restored.compiled(), result.compiled());

        // Restore an explicit policy for both the remote operand and the remote destination.
        let options = Options::default().with_pointer_loads([1]).with_tma_stores(false);
        let tuned = compiler.compile_peer_with_options(&peer, target, &options, &schedule).unwrap();
        assert_ne!(fs::read(root.join("received.tilebc")).unwrap(), bytecode);
        assert_eq!(
            compiler.report(&verified, &target, &options, &schedule).settings()["tma_stores"],
            KernelSetting::Applied("false".into()),
        );
        assert_eq!(
            compiler.report(&verified, &target, &options, &schedule).settings()["pointer_loads"],
            KernelSetting::Applied("[1]".into()),
        );
        let restored = CompiledPeerKernel::from_manifest(&peer, tuned.manifest(), cubin).unwrap();
        assert_eq!(restored.compiled(), tuned.compiled());
    }

    #[test]
    fn test_compiler_compile_peer_unsupported_target() {
        let peer = peer_copy(0);
        let target = Target::new(12, 1).unwrap();
        let error = Compiler::new("missing").compile_peer(&peer, target, &KernelSchedule::new()).unwrap_err();
        assert!(matches!(
            error,
            Error::Unsupported { operation: KERNEL_CALL_OPERATION_NAME, reason }
                if reason == "unicast/multicast pointer requires sm_100 or sm_103 or sm_107; \
                              selected Tile IR 13.5, target sm_121",
        ));
    }

    #[cfg(windows)]
    #[test]
    fn test_compiler_probe_installation() {
        let (_guard, root) = directory();
        let tileiras = root.join("bin/tileiras.exe");
        let wheel = root.join("bin/x86_64/nvvm64_40_0.dll");
        let toolkit = root.join("nvvm/bin/x64/nvvm64_40_0.dll");
        fs::create_dir_all(wheel.parent().unwrap()).unwrap();
        fs::write(&tileiras, "tileiras").unwrap();
        fs::write(root.join("bin/ptxas.exe"), "ptxas").unwrap();
        fs::write(&wheel, "wheel").unwrap();

        let compiler = Compiler::new(tileiras);
        let deadline = Instant::now() + Duration::from_secs(5);
        let pinned = compiler.probe_installation(deadline).unwrap();
        assert_eq!(pinned.toolchain.nvvm_sha256, hex::encode(Sha256::digest(b"wheel")));

        // Installing the toolkit DLL changes which library the same assembler will load.
        fs::create_dir_all(toolkit.parent().unwrap()).unwrap();
        fs::write(&toolkit, "toolkit").unwrap();
        assert!(matches!(
            pinned.validate_files(),
            Err(Error::Incompatible { message })
                if message == "cuTile compiler installation changed on disk after initial probe",
        ));
        let updated = compiler.probe_installation(deadline).unwrap();
        assert_eq!(updated.toolchain.nvvm_sha256, hex::encode(Sha256::digest(b"toolkit")));
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_versions() {
        let (_guard, directory) = directory();
        let tileiras = toolchain(&directory, TEST_TILEIRAS_VERSION, "exit 9");
        let options = Options::default();
        let timeout = options.process_timeout();
        let compiler = Compiler::new(tileiras.clone());
        let (probed_versions, pinned) = compiler.versions(&options, Instant::now() + timeout).unwrap();
        assert_eq!((probed_versions, pinned.tileiras.clone()), (versions(), tileiras.clone()));

        // A newer minor release of `tileiras` can be paired with the same `ptxas`.
        let newer_directory = directory.join("newer");
        let newer_tileiras = toolchain(&newer_directory, "13.4.0", "exit 9");
        let newer_compiler = Compiler::new(&newer_tileiras);
        let (probed_newer, probed_pinned) = newer_compiler.versions(&options, Instant::now() + timeout).unwrap();
        assert_eq!(probed_newer.tileiras, "13.4.0");
        assert_eq!(probed_pinned.tileiras, newer_tileiras);

        // `tileiras` prefers the toolkit location of `libnvvm`, skips non-file entries, and caches the canonicalized
        // installation paths so repointing a symlink cannot mix old versions with a new executable path.
        fs::create_dir_all(directory.join("nvvm/lib64/libnvvm.so")).unwrap();
        assert_eq!(Compiler::new(&tileiras).versions(&options, Instant::now() + timeout).unwrap().0, versions());
        fs::remove_dir_all(directory.join("nvvm")).unwrap();

        fs::create_dir_all(directory.join("nvvm/lib64")).unwrap();
        fs::write(directory.join("nvvm/lib64/libnvvm.so"), "toolkit").unwrap();
        assert!(matches!(
            compiler.versions(&options, Instant::now() + timeout),
            Err(Error::Incompatible { message })
                if message == "cuTile compiler installation changed on disk after initial probe",
        ));

        let link = directory.join("link");
        std::os::unix::fs::symlink(&tileiras, &link).unwrap();
        let toolkit = Versions { nvvm_sha256: hex::encode(Sha256::digest("toolkit")), ..versions() };
        let linked_compiler = Compiler::new(&link);
        let (probed_linked, linked_pinned) = linked_compiler.versions(&options, Instant::now() + timeout).unwrap();
        assert_eq!((probed_linked, linked_pinned.tileiras.clone()), (toolkit.clone(), tileiras.clone()));

        fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&newer_tileiras, &link).unwrap();
        let (rechecked_linked, rechecked_pinned) =
            linked_compiler.versions(&options, Instant::now() + timeout).unwrap();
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
        let canceled = linked_compiler.with_cancellation(cancellation);
        assert!(matches!(
            canceled.versions(&options, Instant::now() + timeout),
            Err(Error::Tool { reason, stdout, stderr })
                if (reason.as_str(), stdout.as_str(), stderr.as_str()) == ("canceled before launch", "", ""),
        ));

        // A fresh compiler reports the outdated toolkit diagnostic.
        toolchain(&directory, "13.2.99", "exit 9");
        assert!(matches!(
            Compiler::new(&tileiras).versions(&options, Instant::now() + timeout),
            Err(Error::Incompatible { message })
                if message
                    == "requires CUDA toolkit `13.3` or newer, found `tileiras` `13.2.99` and `ptxas` `13.3.73`",
        ));

        toolchain(&directory, TEST_TILEIRAS_VERSION, "exit 9");
        script(&directory.join("bin/ptxas"), "echo 'Cuda compilation tools, release 13.2, V13.2.99'");
        assert!(matches!(
            Compiler::new(&tileiras).versions(&options, Instant::now() + timeout),
            Err(Error::Incompatible { message })
                if message
                    == "requires CUDA toolkit `13.3` or newer, found `tileiras` `13.3.36` and `ptxas` `13.2.99`",
        ));

        script(&tileiras, "echo 'tileiras'");
        assert!(matches!(
            Compiler::new(&tileiras).versions(&options, Instant::now() + timeout),
            Err(Error::Tool { reason, stdout, stderr })
                if (reason.as_str(), stdout.as_str(), stderr.as_str())
                    == ("reported no recognizable version", "tileiras\n", ""),
        ));

        toolchain(&directory, TEST_TILEIRAS_VERSION, "exit 9");
        fs::remove_file(directory.join("bin/ptxas")).unwrap();
        assert!(matches!(
            Compiler::new(&tileiras).versions(&options, Instant::now() + timeout),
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
            Compiler::new(&tileiras).versions(&options, Instant::now() + timeout),
            Err(Error::MissingDependency { message }) if message == expected,
        ));

        fs::remove_file(&tileiras).unwrap();
        assert!(matches!(
            Compiler::new(&tileiras).versions(&options, Instant::now() + timeout),
            Err(Error::Unavailable { path, source })
                if path == tileiras && source.kind() == io::ErrorKind::NotFound,
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_versions_isolated_directories() {
        let (_guard, root) = directory();
        let tileiras = toolchain(&root, TEST_TILEIRAS_VERSION, "exit 9");
        let ptxas = root.join("bin/ptxas");
        for (path, version) in [(&tileiras, TEST_TILEIRAS_VERSION), (&ptxas, TEST_PTXAS_VERSION)] {
            script(path, &format!(r#"pwd > "$0.scratch" && echo V{version}"#));
        }

        let compiler = Compiler::new(&tileiras);
        let options = Options::default();
        let (observed, _) = compiler.versions(&options, Instant::now() + options.process_timeout()).unwrap();
        assert_eq!(observed, versions());

        let assembler = fs::read_to_string(tileiras.with_extension("scratch")).unwrap();
        let companion = fs::read_to_string(ptxas.with_extension("scratch")).unwrap();
        assert_ne!(assembler, companion);
        assert!(!Path::new(assembler.trim_end()).try_exists().unwrap());
        assert!(!Path::new(companion.trim_end()).try_exists().unwrap());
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
        assert_eq!(configuration["lowering_sha256"], lowering_sha256());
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
        fs::write(uninvokable_directory.join("bin/tileiras"), "tileiras").unwrap();
        fs::write(uninvokable_directory.join("bin/ptxas"), "ptxas").unwrap();
        fs::write(uninvokable_directory.join("lib/libnvvm.so.4"), "nvvm").unwrap();
        let expected = Configuration::new(test_toolchain(), target, &Options::default(), &schedule);
        assert_eq!(
            Compiler::new(uninvokable_directory.join("bin/tileiras"))
                .configuration_key(&target, &Options::default(), &schedule)
                .unwrap(),
            serde_json::to_vec(&expected).unwrap(),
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

        assert_ne!(
            compiler.configuration_key(&target, &short.clone().with_pointer_loads([1]), &schedule).unwrap(),
            key
        );
        assert_ne!(compiler.configuration_key(&target, &short.clone().with_tma_stores(false), &schedule).unwrap(), key);
        assert_ne!(
            compiler.configuration_key(&target, &short.clone().with_clamped_indices(true), &schedule).unwrap(),
            key,
        );

        // This target ignores both pipeline stages and buffering depth, so the tuner can deduplicate these schedules.
        // An explicit scratch budget still changes the key.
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
    fn test_compiler_configuration_key_changed_companions() {
        let (_guard, directory) = directory();
        let tileiras = toolchain(&directory, TEST_TILEIRAS_VERSION, "exit 9");
        let target = Target::new(12, 1).unwrap();
        let options = Options::new();
        let schedule = KernelSchedule::new();

        for path in ["bin/ptxas", "lib/libnvvm.so.4"] {
            let compiler = Compiler::new(&tileiras);
            let key = compiler.configuration_key(&target, &options, &schedule).unwrap();
            fs::write(directory.join(path), b"replacement").unwrap();
            assert!(matches!(
                compiler.configuration_key(&target, &options, &schedule),
                Err(KernelCompilationError::Incompatible { message })
                    if message == "cuTile compiler installation changed on disk after initial probe",
            ));
            assert_ne!(Compiler::new(&tileiras).configuration_key(&target, &options, &schedule).unwrap(), key);
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_code_generation_key() {
        let target = Target::new(10, 0).unwrap();
        let options = Options::new();
        let stages = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let key =
            |schedule| serde_json::to_vec(&Configuration::new(test_toolchain(), target, &options, &schedule)).unwrap();
        let ordinary = key(KernelSchedule::new());
        let requested = key(stages);
        assert_eq!(ordinary, requested);
        let restored = Compiler::from_configuration(&requested).unwrap();
        let copy = definition(false);
        let report = restored.report(&copy.verify().unwrap(), &target, &options, &stages);
        assert_eq!(restored.code_generation_key(&target, &options, &report).unwrap(), ordinary);
        let workers = key(stages.with_persistent_workers(NonZeroUsize::MIN));
        assert_ne!(workers, requested);
        let incompatible = Compiler::from_configuration(&workers).unwrap();
        assert!(incompatible.code_generation_key(&target, &options, &report).is_err());
    }

    #[test]
    fn test_compiler_report() {
        let compiler = Compiler::new("tileiras");
        let definition = definition(false);
        let kernel = definition.verify().unwrap();
        let target = Target::new(12, 1).unwrap();
        let options = Options::new()
            .with_optimization_level(2)
            .unwrap()
            .with_line_info(true)
            .with_worker_warps(Some(4))
            .unwrap()
            .with_occupancy(Some(2))
            .unwrap();
        let schedule = KernelSchedule::new()
            .with_pipeline_stages(NonZeroUsize::new(2).unwrap())
            .with_buffering_depth(NonZeroUsize::new(3).unwrap())
            .with_maximum_scratch_bytes(0);

        let report = compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(report.requested_schedule(), schedule);
        assert_eq!(report.effective_schedule(), KernelSchedule::new());

        // Hold the code generation key fixed to isolate the effect of the rejected scratch limit.
        assert_eq!(report.tuning_key(vec![1]), None);
        let hints = compiler.report(&kernel, &target, &options, &schedule.without_maximum_scratch_bytes());
        let default = compiler.report(&kernel, &target, &options, &KernelSchedule::new());
        assert_eq!(hints.tuning_key(vec![1]).unwrap(), default.tuning_key(vec![1]).unwrap());

        assert_eq!(report.settings()["optimization_level"], KernelSetting::Applied("2".into()));
        assert_eq!(report.settings()["line_info"], KernelSetting::Applied("true".into()));
        assert_eq!(report.settings()["worker_warps"], KernelSetting::Applied("4".into()));
        assert_eq!(report.settings()["occupancy"], KernelSetting::Applied("2".into()));
        assert_eq!(report.settings()["pipeline_stages"], KernelSetting::Ignored("2".into()));
        assert_eq!(report.settings()["buffering_depth"], KernelSetting::Ignored("3".into()));
        assert_eq!(
            report.settings()["maximum_scratch_bytes"],
            KernelSetting::Rejected {
                requested: "0".into(),
                reason: "cuTile does not expose a validated compiler scratch-memory bound".into(),
            },
        );

        assert!(matches!(
            report.require_applied("pipeline_stages"),
            Err(ProgramError::UnsupportedOperation { message })
                if message == "kernel requires `pipeline_stages` but the compiler ignored it",
        ));
        assert_eq!(report.require_applied("layout[0]"), Ok(()));

        let invalid = options.with_pointer_loads([0]);
        let report = compiler.report(&kernel, &target, &invalid, &KernelSchedule::new());
        assert_eq!(
            report.settings()["pointer_loads"],
            KernelSetting::Rejected {
                requested: "[0]".into(),
                reason: "invalid cuTile configuration: pointer loads require a read-only array at parameter 0".into(),
            },
        );
        assert_eq!(report.tuning_key(vec![1]), None);
    }

    #[test]
    fn test_compiler_report_dot_precision() {
        let compiler = Compiler::new("tileiras");
        let target = Target::new(12, 1).unwrap();
        let options = Options::new();
        let schedule = KernelSchedule::new();
        let definition = dot_definition(DotOperation::matmul());

        let report = compiler.report(&definition.verify().unwrap(), &target, &options, &schedule);
        assert_eq!(
            report.settings()["instruction[2]"],
            KernelSetting::Applied("Tile IR MMA, F32 operands, F32 accumulation".into()),
        );
        assert_eq!(
            report.settings()["precision[2]"],
            KernelSetting::Applied("(lhs=default, rhs=default), accumulator default".into()),
        );

        let definition = dot_definition(DotOperation::matmul().with_precision(DotInputPrecision::Highest));
        let report = compiler.report(&definition.verify().unwrap(), &target, &options, &schedule);
        let reason = "cuTile cannot lower `dot`: precision `(lhs=highest, rhs=highest)` has no qualified cuTile MMA \
                      conversion";
        assert_eq!(
            report.settings()["instruction[2]"],
            KernelSetting::Rejected { requested: "Tile IR MMA".into(), reason: reason.into() },
        );
        assert_eq!(
            report.settings()["precision[2]"],
            KernelSetting::Rejected {
                requested: "(lhs=highest, rhs=highest), accumulator default".into(),
                reason: reason.into(),
            },
        );
    }

    #[allow(clippy::too_many_arguments)]
    #[test]
    fn test_compiler_report_partition() {
        #[kernel(crate = "ryft_kernels", grid(row = 2))]
        fn sum(
            #[input(data_type = F32, rank = 2)] complete: &Array,
            #[input(data_type = F32, rank = 2)] partial: &Array,
            #[input(data_type = F32, rank = 2)] indexed: &Array,
            #[input(data_type = F32, rank = 1)] sliced: &Array,
            #[input(data_type = F32, rank = 1)] padded: &Array,
            #[input(data_type = F32, rank = 1, block = [2], index = [row], boundary = masked)] masked: &Array,
            #[input(data_type = U32, rank = 0)] unused: &Array,
            #[input(data_type = U32, rank = 0)] position: &Array,
            #[input(data_type = F32, rank = 1)] selected: &Array,
            #[output(data_type = F32, shape = [2, 2], block = [1, 2], index = [row, 0])] output: &mut Array,
        ) {
            let complete_tiles = complete.tiles([1, 2]).pad(0.0);
            let partial_tiles = partial.tiles([1, 2]).pad(0.0);
            let padded_tiles = padded.tiles([3]).pad(0.0);
            let selected_tiles = selected.tiles([2]).pad(0.0);

            let mut total = complete_tiles.load([row, 0]) + partial_tiles.load([row, 1]);
            total += complete.slice([0..1, 2..4]).load() + partial.slice([0..1, 1..3]).load();
            total += (indexed.index(0, 1).load() + sliced.slice([1..3]).load()).reshape([1, 2]);
            total += (masked.load_or(0.0) + selected_tiles.load([position.load()])).reshape([1, 2]);
            total += padded_tiles.load([0]).sum([0]).reshape([1, 1]);
            output.store(total);
        }

        let complete = ArrayType::new_static(DataType::F32, [2, 4]);
        let partial = ArrayType::new_static(DataType::F32, [2, 3]);
        let indexed = ArrayType::new_static(DataType::F32, [2, 2]);
        let vector = ArrayType::new_static(DataType::F32, [4]);
        let padded = ArrayType::new_static(DataType::F32, [6]);
        let position = ArrayType::scalar(DataType::U32);
        let definition =
            sum::definition(&complete, &partial, &indexed, &vector, &padded, &vector, &position, &position, &vector)
                .unwrap();
        let kernel = definition.verify().unwrap();

        let compiler = Compiler::new("tileiras");
        let target = Target::new(10, 0).unwrap();
        let options = Options::new().with_pointer_loads([7]);
        let report = compiler.report(&kernel, &target, &options, &KernelSchedule::new());

        for index in [0, 9] {
            let name = format!("partition[{index}]");
            assert_eq!(report.settings()[&name], KernelSetting::Applied("partition view".into()));
            assert_eq!(report.require_applied(&name), Ok(()));
        }

        // The unused parameter has no access to report.
        assert_eq!(report.settings().get("partition[6]"), None);

        // The first access to `partial` determines its diagnostic even though the later slice also requires element
        // pointers. Look up the corresponding source locations in the traced body.
        let body = definition.body().entry_region_ref();
        for (index, operation, reason) in [
            (1, "tile_load", "the tile index is not known to select a complete tile"),
            (2, "reference_read", "a reference index removes an axis"),
            (3, "reference_read", "the window does not start at a multiple of the tile extent"),
            (4, "tile_load", "the tile extents are not powers of two"),
            (5, "masked_load", "the operation needs a mask or an atomic or additive update"),
            (7, "reference_read", "pointer loads were requested"),
            (8, "tile_load", "the tile index is not known to select a complete tile"),
        ] {
            let name = format!("partition[{index}]");
            let (id, instruction) = body
                .instructions_in_closure()
                .find(|(_, instruction)| {
                    instruction.operation().name() == operation && instruction.inputs()[0] == body.input_ids()[index]
                })
                .unwrap();
            let location = KernelInstructionLocation::new(id, instruction.provenance().clone());
            let effective = format!("element pointers for `{operation}` at {location} because {reason}");
            assert_eq!(
                report.settings()[&name],
                KernelSetting::Emulated { requested: "partition view".into(), effective: effective.clone() },
            );
            assert_eq!(
                report.require_applied(&name),
                Err(ProgramError::UnsupportedOperation {
                    message: format!("kernel requires `{name}` but the compiler used {effective}"),
                }),
            );
        }

        // Without a valid lowering there is nothing to report.
        let invalid = options.with_pointer_loads([9]);
        let report = compiler.report(&kernel, &target, &invalid, &KernelSchedule::new());
        assert!(report.settings().keys().all(|name| !name.starts_with("partition[")));
    }

    #[test]
    fn test_compiler_report_private_copy() {
        let compiler = Compiler::new("tileiras");
        let definition = private_copy();
        let target = Target::new(12, 1).unwrap();
        let report = compiler.report(&definition.verify().unwrap(), &target, &Options::new(), &KernelSchedule::new());
        assert_eq!(
            report.settings()["instruction[1]"],
            KernelSetting::Emulated {
                requested: "async copy".into(),
                effective: "private snapshot published at wait".into(),
            },
        );
    }

    #[test]
    fn test_compiler_report_clamped_indices() {
        let compiler = Compiler::new("tileiras");
        let target = Target::new(12, 1).unwrap();
        let clamped = |definition: KernelDefinition, options: &Options| {
            let report = compiler.report(&definition.verify().unwrap(), &target, options, &KernelSchedule::new());
            let emulated = KernelSetting::Emulated {
                requested: "checked index".into(),
                effective: "index limited to its valid range".into(),
            };
            report.settings().values().filter(|setting| **setting == emulated).count()
        };

        // The loop of the matrix product proves its tile indices, so none of them is limited.
        let options = Options::new().with_clamped_indices(true);
        assert_eq!(clamped(selected_rows(), &options), 1);
        assert_eq!(clamped(partial_matmul(), &options), 0);
        assert_eq!(clamped(selected_rows(), &Options::new()), 0);
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_admit() {
        let (_guard, directory) = directory();
        let tileiras = toolchain(&directory, TEST_TILEIRAS_VERSION, "exit 9");
        let cancellation = Arc::new(AtomicBool::new(false));
        let compiler = Compiler::new(&tileiras).with_cancellation(cancellation.clone());
        let definition = definition(false);
        let kernel = definition.verify().unwrap();
        let target = Target::new(12, 1).unwrap();
        compiler.admit(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();

        // Cancellation is honored on subsequent `admit` calls even after `versions` has warmed its `OnceLock`.
        cancellation.store(true, Ordering::Release);
        assert!(matches!(
            compiler.admit(&kernel, &target, &Options::default(), &KernelSchedule::default()),
            Err(KernelCompilationError::Compiler(Error::Tool { reason, .. })) if reason == "canceled before launch",
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_admit_errors() {
        let (_guard, directory) = directory();
        let definition = definition(false);
        let kernel = definition.verify().unwrap();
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
    fn test_compiler_compile() {
        // Keep the toolchain and its output files available through both compilations.
        let (_guard, directory) = directory();

        // The fixture records the received flags and bytecode and answers with an independently generated cubin.
        let fixture = directory.to_str().unwrap().replace('\'', "'\"'\"'");
        let tileiras = toolchain(
            &directory,
            TEST_TILEIRAS_VERSION,
            &format!(
                indoc! {r#"
                    printf '%s' "$*" > '{fixture}/received.args'
                    /bin/cp kernel.tilebc '{fixture}/received.tilebc'
                    /bin/cp '{fixture}/fixture.cubin' kernel.cubin
                    printf 'compiled fixture'
                "#},
                fixture = fixture,
            ),
        );

        let compiler = Compiler::new(tileiras);
        let target = Target::new(12, 1).unwrap();
        let schedule = KernelSchedule::default();
        let definition = definition(false);
        let kernel = definition.verify().unwrap();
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
        assert_eq!(output.configuration_key(), compiler.configuration_key(&target, &options, &schedule).unwrap());

        let bytecode = fs::read(directory.join("received.tilebc")).unwrap();
        assert_eq!(bytecode, lowering::lower(&kernel, target, &options, &schedule).unwrap().bytecode());
        let manifest = serde_json::from_slice::<Manifest>(output.manifest()).unwrap();
        assert_eq!(manifest.versions, versions());
        assert_eq!(manifest.source_sha256, hex::encode(Sha256::digest(&bytecode)));
        assert_eq!((manifest.size_bytes, manifest.sha256), (cubin.len(), hex::encode(Sha256::digest(&cubin))));

        let restored = CompiledKernel::from_manifest(&kernel, output.manifest(), cubin.clone()).unwrap();
        assert_eq!(restored, output);

        // The assembler prints its remarks to stdout. They belong to neither the configuration key nor the manifest.
        assert_eq!(output.remarks(), None);
        let explained = kernel.compile(&compiler, &target, &options.with_remarks(true), &schedule).unwrap();
        assert_eq!(
            fs::read_to_string(directory.join("received.args")).unwrap(),
            "--gpu-name sm_121 -O2 --lineinfo --remarks=all -o kernel.cubin kernel.tilebc",
        );
        assert_eq!(explained.remarks(), Some("compiled fixture"));
        assert_eq!(explained.configuration_key(), output.configuration_key());
        assert_eq!(explained.manifest(), output.manifest());
        assert_eq!(CompiledKernel::from_manifest(&kernel, explained.manifest(), cubin).unwrap().remarks(), None);
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_compile_ptx() {
        // Keep the PTX assembler fixture and its output files available through the assertions.
        let (_guard, directory) = directory();
        let fixture = directory.to_str().unwrap().replace('\'', "'\"'\"'");
        let tileiras = toolchain(&directory, TEST_TILEIRAS_VERSION, "exit 1");
        script(
            &directory.join("bin/ptxas"),
            &format!(
                indoc! {r#"
                    if [ "$1" = --version ]; then echo 'Cuda compilation tools, release 13.3, V13.3.73'; exit; fi
                    printf '%s' "$*" > '{fixture}/received.args'
                    /bin/cp kernel.ptx '{fixture}/received.ptx'
                    /bin/cp '{fixture}/fixture.cubin' kernel.cubin
                "#},
                fixture = fixture,
            ),
        );
        let cubin = test_cubin(100, &[]);
        fs::write(directory.join("fixture.cubin"), &cubin).unwrap();

        let compiler = Compiler::new(tileiras);
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new();
        let original = definition(false);
        let kernel = original.verify().unwrap();
        let launch = CudaKernelLaunchDimensions::from_1d(1, 32).unwrap();
        let bind = |source: &str| {
            let artifact = CudaKernelArtifact::new(
                CudaArtifactFormat::Ptx,
                source.as_bytes(),
                "copy",
                "sm_100a",
                launch,
                PtxKernel::abi(&kernel, false, 0).unwrap(),
            )
            .unwrap();
            // SAFETY: The fixture assembler only copies the source. Neither image is ever executed.
            unsafe { PtxKernel::bind(&kernel, artifact) }.unwrap()
        };
        let native = bind(".version 8.8");
        let options = Options::new().with_line_info(true).with_remarks(true).with_ptx(native.clone());
        let report = compiler.report(&kernel, &target, &options, &schedule);
        report.require_applied("ptx").unwrap();
        let other = definition(true);
        assert!(compiler.admit(&other.verify().unwrap(), &target, &options, &schedule).is_err());
        assert!(compiler.admit(&kernel, &Target::new(10, 3).unwrap(), &options, &schedule).is_err());

        let output = kernel.compile(&compiler, &target, &options, &schedule).unwrap();

        // Only `tileiras` accepts the request for remarks.
        assert_eq!(output.remarks(), None);
        assert_eq!(
            fs::read_to_string(directory.join("received.args")).unwrap(),
            "--gpu-name sm_100a -O3 --generate-line-info -o kernel.cubin kernel.ptx",
        );

        let ptx = fs::read(directory.join("received.ptx")).unwrap();
        let manifest = serde_json::from_slice::<Manifest>(output.manifest()).unwrap();
        assert_eq!(manifest.source_sha256, hex::encode(Sha256::digest(ptx)));
        assert_eq!(output.artifact().target_architecture(), "sm_100a");
        assert_eq!(output.artifact().symbol(), "copy");
        assert_eq!(output.artifact().launch_dimensions(), launch);
        assert!(CompiledKernel::from_manifest(&kernel, output.manifest(), cubin.clone()).is_err());
        let changed = bind(".version 8.7");
        assert!(CompiledKernel::from_manifest_with_ptx(&kernel, output.manifest(), cubin.clone(), &changed).is_err());
        assert_eq!(CompiledKernel::from_manifest_with_ptx(&kernel, output.manifest(), cubin, &native).unwrap(), output);
    }

    #[cfg(any(unix, windows))]
    #[test]
    #[ignore = "requires a CUDA 13.3 or newer tileiras installation"]
    fn test_compiler_compile_installed_toolchain() {
        // The assembler computes the smaller `F32` product of `dot_definition` without the tensor cores.
        #[kernel(crate = "ryft_kernels")]
        fn matmul(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
        ) {
            output.store(left.load().dot::<f32>(right.load()));
        }

        let compiler = Compiler::from_env();
        let schedule = KernelSchedule::default();
        let r#type = ArrayType::new_static(DataType::BF16, [64, 64]);
        let definition = matmul::definition(&r#type, &r#type).unwrap();
        let kernel = definition.verify().unwrap();

        for (major, minor, product) in [(10, 0, "Tensor-core SM100"), (12, 1, "Tensor-core SM80")] {
            let target = Target::new(major, minor).unwrap();
            let output = kernel.compile(&compiler, &target, &Options::default(), &schedule).unwrap();
            let cubin = output.artifact().bytes().to_vec();
            assert_eq!(output.remarks(), None);
            assert_eq!(CompiledKernel::from_manifest(&kernel, output.manifest(), cubin).unwrap(), output);

            // Requesting remarks must not change the code, because the configuration key does not record the request.
            let explained =
                kernel.compile(&compiler, &target, &Options::default().with_remarks(true), &schedule).unwrap();
            assert_eq!(explained.artifact(), output.artifact());
            assert_eq!(explained.manifest(), output.manifest());

            // Both inputs and the output are complete, aligned tiles. The headline of a remark claims TMA even for
            // ordinary loads from global memory, so only the instructions show what the assembler used.
            let remarks = explained.remarks().unwrap();
            let mut instructions = remarks
                .lines()
                .filter_map(|line| line.split_once("Instruction = ").map(|(_, instruction)| instruction))
                .collect::<Vec<_>>();
            instructions.sort_unstable();
            assert_eq!(
                instructions,
                ["TMA Load instruction", "TMA Load instruction", "TMA Store instruction", product],
                "{remarks}",
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_compile_changed_installation() {
        let (_guard, directory) = directory();
        let fixture = directory.to_str().unwrap().replace('\'', "'\"'\"'");
        fs::write(directory.join("fixture.cubin"), cubin()).unwrap();
        let body = format!("/bin/cp '{fixture}/fixture.cubin' kernel.cubin");
        let tileiras = toolchain(&directory, TEST_TILEIRAS_VERSION, &body);
        let compiler = Compiler::new(&tileiras);
        let definition = definition(false);
        let kernel = definition.verify().unwrap();
        let target = Target::new(12, 1).unwrap();
        let schedule = KernelSchedule::new();
        let options = Options::new();
        compiler.admit(&kernel, &target, &options, &schedule).unwrap();

        // A warm compiler must not label a cubin from a replacement assembler with the original toolchain key.
        script(&tileiras, &format!("if [ \"$1\" = --version ]; then echo V13.2.99; exit; fi\n{body}"));
        assert!(matches!(
            compiler.compile(&kernel, &target, &options, &schedule),
            Err(KernelCompilationError::Incompatible { message })
                if message == "cuTile compiler installation changed on disk after initial probe",
        ));

        // Even a valid cubin must be discarded if a companion changed while assembly was running.
        let body = format!("{body}\nprintf updated > '{fixture}/lib/libnvvm.so.4'");
        let compiler = Compiler::new(toolchain(&directory, TEST_TILEIRAS_VERSION, &body));
        assert!(matches!(
            compiler.compile(&kernel, &target, &options, &schedule),
            Err(KernelCompilationError::Incompatible { message })
                if message == "cuTile compiler installation changed on disk after initial probe",
        ));
    }

    #[cfg(unix)]
    #[test]
    fn test_compiler_compile_missing_and_malformed_outputs() {
        let (_guard, directory) = directory();
        let target = Target::new(12, 1).unwrap();
        let schedule = KernelSchedule::default();
        let definition = definition(false);
        let kernel = definition.verify().unwrap();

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
        let compiler = Compiler::new(toolchain(&directory, TEST_TILEIRAS_VERSION, "exec /bin/sleep 30"));
        let target = Target::new(12, 1).unwrap();
        let definition = definition(false);
        let kernel = definition.verify().unwrap();

        // The version probes have the whole process deadline and the compilation has the shorter one.
        let options = Options::default().with_timeouts(Duration::from_millis(50), Duration::from_secs(20)).unwrap();
        let start = Instant::now();
        let error = compiler.compile(&kernel, &target, &options, &KernelSchedule::default()).unwrap_err();
        assert!(matches!(
            error,
            KernelCompilationError::Compiler(Error::Tool { reason, stdout, stderr })
                if (reason.as_str(), stdout.as_str(), stderr.as_str()) == ("timed out", "", ""),
        ));
        assert!((options.compiler_timeout()..Duration::from_secs(10)).contains(&start.elapsed()));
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
        let kernel = definition.verify().unwrap();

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

    #[test]
    fn test_kernel_compilation_error_from() {
        let error = KernelCompilationError::from(Error::Unsupported { operation: "parameter", reason: "shape".into() });
        assert!(matches!(
            error,
            KernelCompilationError::Unsupported { owner, operation: "parameter", requested, capability, .. }
                if owner == "ryft_cuda::kernels::cutile" && requested == "shape" && capability == "cuTile lowering",
        ));
        assert!(matches!(
            KernelCompilationError::from(Error::Unavailable {
                path: PathBuf::from("/missing/tileiras"),
                source: io::Error::new(io::ErrorKind::NotFound, "missing"),
            }),
            KernelCompilationError::Unavailable { message } if message == "`/missing/tileiras`: missing",
        ));
        assert!(matches!(
            KernelCompilationError::from(Error::MissingDependency { message: "absent".into() }),
            KernelCompilationError::Unavailable { message } if message == "absent",
        ));
        assert!(matches!(
            KernelCompilationError::from(Error::Incompatible { message: "version".into() }),
            KernelCompilationError::Incompatible { message } if message == "version",
        ));
        assert!(matches!(
            KernelCompilationError::from(Error::Invalid { message: "path".into() }),
            KernelCompilationError::Compiler(Error::Invalid { message }) if message == "path",
        ));
    }

    #[test]
    fn test_error_from_process_error() {
        let path = PathBuf::from("/missing/tileiras");
        assert!(matches!(
            Error::from(ProcessError::NotRegularFile { path: path.clone() }),
            Error::Invalid { message } if message == "`/missing/tileiras` is not a regular file",
        ));

        let source = io::Error::new(io::ErrorKind::NotFound, "missing");
        assert_eq!(
            Error::from(ProcessError::Unavailable { path, source }).to_string(),
            "cuTile tool `/missing/tileiras` is unavailable: missing",
        );

        let (stdout, stderr) = ("out".to_string(), "err".to_string());
        assert_eq!(
            Error::from(ProcessError::Failed { reason: "timed out".into(), stdout, stderr }).to_string(),
            "cuTile compiler timed out\nstdout:\nout\nstderr:\nerr",
        );

        let message = "`kernel.cubin` is not a regular file".to_string();
        assert_eq!(
            Error::from(ProcessError::InvalidOutput { message }).to_string(),
            "invalid cuTile artifact: `kernel.cubin` is not a regular file",
        );
        assert!(matches!(
            Error::from(ProcessError::Io(io::ErrorKind::Interrupted.into())),
            Error::Io(error) if error.kind() == io::ErrorKind::Interrupted,
        ));
    }
}
