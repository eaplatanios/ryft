//! Compilation, serialization, and loading of standalone XLA kernels.
//!
//! Ahead-of-time compilation lets one [`Session`] compile a standalone kernel and another compatible session run it
//! later without invoking the kernel compiler. [`Session::compile_kernel`] verifies a capture-free [`KernelDefinition`]
//! and stages it as a program, then lowers and compiles it using the session's compilation cache. The resulting
//! [`CompiledKernel`] contains the verified definition, StableHLO, a [`KernelCompilationReport`], compiler and device
//! compatibility metadata, and the serialized XLA executable. The compiled kernel's identity is independent of
//! filesystem paths and runtime pointers.
//!
//! Pass the compiled kernel to [`Session::load_kernel`] or save it with [`CompiledKernel::serialize`] and restore it
//! with [`CompiledKernel::deserialize`]. Deserialization allows offline inspection without a session. Loading checks
//! the [`KernelCompilerBinding`] and live [`KernelExecutionFacts`] before restoring the executable, then validates the
//! mesh and stateless signature. Use [`LoadedKernel::execute`] or [`LoadedKernel::execute_async`] to run the kernel.
//!
//! A locally compiled kernel can carry a private launcher. Serialized kernels lose that launcher, so the receiving
//! session must install the corresponding provider explicitly. Only load compiled kernels from trusted sources.
//! The SHA-256 checksum detects corruption, and a producer can recompute it for any executable. Errors across this
//! lifecycle are reported as [`CompiledKernelError`].
//!
//! # Example
//!
//! Compile a kernel for a mesh and load it from the saved bytes in a compatible session:
//!
//! ```no_run
//! # use ryft_core::DeviceMesh;
//! # use ryft_kernels::KernelDefinition;
//! # use ryft_xla::{
//! #     CompilationOptions, CompiledKernel, CompiledKernelError, KernelCompilerBinding, LoadedKernel, Session,
//! # };
//!
//! fn deploy(
//!     producer: &Session,
//!     runtime: &Session,
//!     definition: &KernelDefinition,
//!     binding: &KernelCompilerBinding,
//!     mesh: &DeviceMesh,
//!     maximum_programs: usize,
//! ) -> Result<LoadedKernel, CompiledKernelError> {
//!     let options = CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(binding.clone());
//!     let compiled = producer.compile_kernel(definition, options, maximum_programs)?;
//!     let bytes = compiled.serialize()?;
//!
//!     let restored = CompiledKernel::deserialize(&bytes, maximum_programs)?;
//!     runtime.load_kernel(&restored, binding, mesh)
//! }
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{Debug, Formatter};
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Error as JsonError;
use sha2::{Digest, Sha256};

use ryft_core::{
    AnalyzableCompilationDomain, ArrayType, CompilationCacheDomain, DeviceMesh, EffectsSummary, ExecutableFunction,
    Placeholder,
};
use ryft_kernels::{KernelCompilerReport, KernelDefinition, KernelExecutionKey, KernelInitializationError};
use ryft_pjrt::Execution;

use crate::kernels::execution::BoundKernel;
use crate::kernels::staging::{KernelCompilerBinding, KernelExecutionFacts, kernel_program};
use crate::kernels::{
    KernelCallError, loop_configuration, validate_kernel_effects, validate_kernel_input_placements,
    validate_kernel_input_sharding,
};
use crate::{
    Array, CompilationAnalysis, CompilationOptions, CompiledProgram, Error, KernelRuntime, RuntimeRequirement, Session,
    Type, encode_bounded_metadata, with_input_shardings,
};

/// Represents errors produced while compiling, serializing, deserializing, or loading a [`CompiledKernel`] or
/// invoking a [`LoadedKernel`]. Converting to [`Error`] unwraps [`Self::Xla`] and boxes the other variants in
/// [`Error::CompiledKernel`]. Serialization errors compare by identity and are shared by clones of the error.
#[derive(Clone, Debug, thiserror::Error)]
pub enum CompiledKernelError {
    #[error("invalid compiled kernel: {message}")]
    Invalid { message: String },

    #[error(transparent)]
    Serialization(Arc<JsonError>),

    #[error("invalid kernel definition: {0}")]
    Verification(#[source] Box<KernelInitializationError>),

    #[error(transparent)]
    KernelCall(#[from] KernelCallError),

    #[error(transparent)]
    Xla(#[from] Error),
}

impl From<JsonError> for CompiledKernelError {
    #[inline]
    fn from(error: JsonError) -> Self {
        Self::Serialization(Arc::new(error))
    }
}

impl From<KernelInitializationError> for CompiledKernelError {
    #[inline]
    fn from(error: KernelInitializationError) -> Self {
        Self::Verification(Box::new(error))
    }
}

impl From<CompiledKernelError> for Error {
    #[inline]
    fn from(error: CompiledKernelError) -> Self {
        match error {
            CompiledKernelError::Xla(error) => error,
            error => Self::CompiledKernel(Box::new(error)),
        }
    }
}

impl PartialEq for CompiledKernelError {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Invalid { message: left }, Self::Invalid { message: right }) => left == right,
            (Self::Serialization(left), Self::Serialization(right)) => Arc::ptr_eq(left, right),
            (Self::Verification(left), Self::Verification(right)) => left == right,
            (Self::KernelCall(left), Self::KernelCall(right)) => left == right,
            (Self::Xla(left), Self::Xla(right)) => left == right,
            _ => false,
        }
    }
}

impl Eq for CompiledKernelError {}

impl Hash for CompiledKernelError {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Invalid { message } => message.hash(state),
            Self::Serialization(error) => Arc::as_ptr(error).hash(state),
            Self::Verification(error) => error.hash(state),
            Self::KernelCall(error) => error.hash(state),
            Self::Xla(error) => error.hash(state),
        }
    }
}

/// Timings and compiler diagnostics correlated with one exact kernel definition. Lowering includes kernel compilation,
/// and XLA compilation includes the ordinary executable cache lookup. Both durations measure wall time on the host.
/// PJRT's [`CompilationAnalysis`] retains optional counters and raw properties. Unsupported backend measurements
/// (e.g., register usage, spills, or occupancy) remain absent and must not be inferred from other memory counters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelCompilationReport {
    /// SHA-256 of the canonical semantic identity.
    semantic_digest: String,

    /// SHA-256 of the selected compiler, target, options, custom call adapter, and loop pipeline hints.
    configuration_digest: String,

    /// Requested and effective settings recorded by the kernel compiler.
    compiler_report: KernelCompilerReport,

    /// Deduplicated instruction provenance descriptions, in source order.
    provenance: Vec<String>,

    /// Host time in source staging and lowering, including selection of the kernel custom call.
    lowering_duration: Duration,

    /// Host time in the XLA compilation or executable cache lookup.
    compilation_duration: Duration,

    /// Existing typed PJRT analysis, preserving unsupported properties as absent.
    analysis: CompilationAnalysis,
}

impl KernelCompilationReport {
    /// Returns the SHA-256 of the canonical semantic identity.
    #[inline]
    pub fn semantic_digest(&self) -> &str {
        &self.semantic_digest
    }

    /// Returns the SHA-256 of the selected compiler, target, options, custom call adapter, and loop pipeline hints.
    #[inline]
    pub fn configuration_digest(&self) -> &str {
        &self.configuration_digest
    }

    /// Returns the requested and effective compiler settings recorded at compilation. Loading the bundle does
    /// not query the compiler again.
    #[inline]
    pub fn compiler_report(&self) -> &KernelCompilerReport {
        &self.compiler_report
    }

    /// Returns the distinct provenance descriptions of instructions in the kernel body in order of first occurrence.
    /// The report omits unknown provenance and empty descriptions. See [`Provenance`](ryft_core::Provenance) for how
    /// scopes and fused origins are formatted. For example, if a kernel reads an input, adds a constant, and writes the
    /// result under the scopes `storage`, `add`, and `storage`, respectively, this function returns
    /// `["storage", "add"]`. The [`kernel`](ryft_macros::kernel) macro uses source locations
    /// (e.g., `"src/kernels.rs:42:13"`) as scopes.
    #[inline]
    pub fn provenance(&self) -> &[String] {
        &self.provenance
    }

    /// Returns the host time in source staging and lowering, including selection of the kernel custom call.
    #[inline]
    pub fn lowering_duration(&self) -> Duration {
        self.lowering_duration
    }

    /// Returns the host time in the XLA compilation or executable cache lookup.
    #[inline]
    pub fn compilation_duration(&self) -> Duration {
        self.compilation_duration
    }

    /// Returns the existing typed PJRT analysis, preserving unsupported properties as absent.
    #[inline]
    pub fn analysis(&self) -> &CompilationAnalysis {
        &self.analysis
    }
}

/// A standalone XLA executable packaged with its verified kernel definition, compilation report, and compatibility
/// metadata. [`Session::compile_kernel`] creates a compiled kernel and [`Session::load_kernel`] turns it into a
/// [`LoadedKernel`] that the session can execute. To stage a selected custom call inside another program, use
/// [`KernelCustomCall`](crate::KernelCustomCall).
///
/// The serialized kernel can contain up to 256 MiB, including the header, the manifest, the portable source, and
/// the executable. The manifest and source each have a separate limit of 64 MiB of encoded JSON. [`Self::deserialize`]
/// validates the checksum over all three section lengths and their contents. Only load code from trusted producers.
#[derive(Clone, Debug)]
pub struct CompiledKernel {
    /// A runtime for this locally compiled executable. Serialization deliberately drops this authority.
    runtime: Option<KernelRuntime>,

    /// Decoded canonical source, which callers cannot mutate behind its executable.
    definition: KernelDefinition,

    /// Effect summary derived from [`VerifiedKernel::effects`](ryft_kernels::VerifiedKernel::effects) during
    /// compilation or decoding.
    effects: EffectsSummary,

    /// Exact transport bytes, already validated, for source and diagnostic provenance.
    source: Vec<u8>,

    /// Existing XLA persistence envelope, including native backend resources.
    executable: Vec<u8>,

    /// Compatibility and inspection data protected by the outer checksum.
    manifest: Manifest,
}

impl CompiledKernel {
    /// Identifies the serialization format independently of the source and XLA executable schemas.
    const MAGIC: &[u8; 8] = b"RYFTKA01";

    /// Maximum size of a serialized kernel, including the header, manifest, source, and executable.
    const MAXIMUM_BYTES: usize = 256 * 1024 * 1024;

    /// Maximum encoded source and metadata section sizes, checked before their JSON decoders run.
    const MAXIMUM_JSON_BYTES: usize = 64 * 1024 * 1024;

    /// The checksum follows the magic and three little-endian `u64` section lengths.
    const CHECKSUM_OFFSET: usize = Self::MAGIC.len() + 3 * size_of::<u64>();

    /// The sections immediately follow the SHA-256 checksum.
    const HEADER_BYTES: usize = Self::CHECKSUM_OFFSET + 32;

    /// Returns the checked source for inspection or explicitly requested recompilation.
    #[inline]
    pub fn definition(&self) -> &KernelDefinition {
        &self.definition
    }

    /// Returns selected StableHLO, including backend artifact attributes and source provenance.
    #[inline]
    pub fn stable_hlo(&self) -> &str {
        &self.manifest.stable_hlo
    }

    /// Returns the typed compilation report retained for offline inspection.
    #[inline]
    pub fn report(&self) -> &KernelCompilationReport {
        &self.manifest.report
    }

    /// Serializes this compiled kernel into a versioned byte sequence with a checksum. [`Self::deserialize`] can
    /// restore the kernel from these bytes alone.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledKernelError::Invalid`] if any section is empty or the encoding exceeds a section or total
    /// size limit, or [`CompiledKernelError::Serialization`] if bounded manifest encoding fails.
    pub fn serialize(&self) -> Result<Vec<u8>, CompiledKernelError> {
        let (manifest, size) = Self::validate_serialized_size(&self.manifest, &self.source, &self.executable)?;
        let sections = [manifest.as_bytes(), self.source.as_slice(), self.executable.as_slice()];

        let mut bytes = Vec::with_capacity(size);
        bytes.extend_from_slice(Self::MAGIC);
        for section in &sections {
            bytes.extend_from_slice(&(section.len() as u64).to_le_bytes());
        }

        bytes.resize(Self::HEADER_BYTES, 0);

        for section in sections {
            bytes.extend_from_slice(section);
        }

        let checksum = Self::checksum(&bytes);
        bytes[Self::CHECKSUM_OFFSET..Self::HEADER_BYTES].copy_from_slice(&checksum);

        Ok(bytes)
    }

    /// Restores a compiled kernel from the bytes written by [`Self::serialize`]. Checks the size and checksum, verifies
    /// the kernel definition with the `maximum_programs` limit, and validates its effects, semantic identity, and the
    /// configuration identity in the report. The executable stays in serialized form until [`Session::load_kernel`]
    /// checks the live environment.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledKernelError::Invalid`] if the schema, size, checksum, section boundaries, semantic digest, or
    /// report configuration digest do not match, [`CompiledKernelError::Serialization`] if decoding the manifest or
    /// source JSON fails, [`CompiledKernelError::Verification`] if source verification fails, or
    /// [`CompiledKernelError::KernelCall`] if the kernel declares unsupported effects.
    pub fn deserialize(bytes: &[u8], maximum_programs: usize) -> Result<Self, CompiledKernelError> {
        if bytes.len() < Self::HEADER_BYTES || bytes.len() > Self::MAXIMUM_BYTES || &bytes[..8] != Self::MAGIC {
            return Err(CompiledKernelError::Invalid {
                message: "unsupported schema or invalid serialized size".to_owned(),
            });
        }

        if bytes[Self::CHECKSUM_OFFSET..Self::HEADER_BYTES] != Self::checksum(bytes) {
            return Err(CompiledKernelError::Invalid { message: "checksum mismatch".to_owned() });
        }

        let mut offset = Self::HEADER_BYTES;
        let mut sections = Vec::with_capacity(3);
        for start in [8, 16, 24] {
            let length =
                usize::try_from(u64::from_le_bytes(bytes[start..start + 8].try_into().unwrap())).map_err(|_| {
                    CompiledKernelError::Invalid { message: "section length is not addressable".to_owned() }
                })?;
            let end = offset.checked_add(length).filter(|end| *end <= bytes.len()).ok_or_else(|| {
                CompiledKernelError::Invalid { message: "section extends past the end of the input".to_owned() }
            })?;
            sections.push(&bytes[offset..end]);
            offset = end;
        }

        if offset != bytes.len() || sections.iter().any(|section| section.is_empty()) {
            return Err(CompiledKernelError::Invalid { message: "empty section or trailing bytes".to_owned() });
        }

        if sections[0].len() > Self::MAXIMUM_JSON_BYTES || sections[1].len() > Self::MAXIMUM_JSON_BYTES {
            return Err(CompiledKernelError::Invalid {
                message: "encoded JSON section exceeds the size limit".to_owned(),
            });
        }

        let manifest: Manifest = serde_json::from_slice(sections[0])?;
        let definition: KernelDefinition = serde_json::from_slice(sections[1])?;
        let verified = definition.verify_with_limit(maximum_programs)?;
        let effects = verified.effects();

        validate_kernel_effects(effects)?;

        let semantic_digest = Self::digest(&definition)?;

        if manifest.semantic_digest != semantic_digest || manifest.report.semantic_digest != semantic_digest {
            return Err(CompiledKernelError::Invalid { message: "source semantic identity mismatch".to_owned() });
        }

        if manifest.report.configuration_digest != Self::configuration_digest(&definition, &manifest.configuration) {
            return Err(CompiledKernelError::Invalid { message: "report configuration identity mismatch".to_owned() });
        }

        Ok(Self {
            runtime: None,
            definition,
            effects,
            source: sections[1].to_vec(),
            executable: sections[2].to_vec(),
            manifest,
        })
    }

    /// Computes the canonical source identity independently of its transport encoding and diagnostic provenance.
    fn digest(definition: &KernelDefinition) -> Result<String, CompiledKernelError> {
        let key = definition
            .semantic_key()
            .map_err(|error| CompiledKernelError::Invalid { message: error.to_string() })?;
        Ok(hex::encode(Sha256::digest(key)))
    }

    /// Includes source-level pipeline hints after the selected binding's length-prefixed configuration.
    fn configuration_digest(definition: &KernelDefinition, configuration: &[u8]) -> String {
        let hash = Sha256::new().chain_update(configuration).chain_update(loop_configuration(definition));
        hex::encode(hash.finalize())
    }

    /// Computes the checksum of the section lengths and contents. The header must be complete. The magic bytes are
    /// checked separately.
    fn checksum(bytes: &[u8]) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(&bytes[Self::MAGIC.len()..Self::CHECKSUM_OFFSET]);
        hash.update(&bytes[Self::HEADER_BYTES..]);
        hash.finalize().into()
    }

    /// Checks that all sections are non-empty and that each section and the full serialized kernel fit their size
    /// limits. Returns the JSON encoding of `manifest` and the total serialized size in bytes.
    fn validate_serialized_size(
        manifest: &Manifest,
        source: &[u8],
        executable: &[u8],
    ) -> Result<(String, usize), CompiledKernelError> {
        if source.is_empty() || executable.is_empty() {
            return Err(CompiledKernelError::Invalid { message: "empty section".to_owned() });
        }

        let oversized =
            || CompiledKernelError::Invalid { message: "encoded JSON section exceeds the size limit".to_owned() };
        if source.len() > Self::MAXIMUM_JSON_BYTES {
            return Err(oversized());
        }

        let manifest = encode_bounded_metadata(manifest, Self::MAXIMUM_JSON_BYTES)?.ok_or_else(oversized)?;
        if manifest.is_empty() {
            return Err(CompiledKernelError::Invalid { message: "empty section".to_owned() });
        }

        let size = [manifest.len(), source.len(), executable.len()]
            .into_iter()
            .try_fold(Self::HEADER_BYTES, |size, length| size.checked_add(length))
            .filter(|size| *size <= Self::MAXIMUM_BYTES)
            .ok_or_else(|| CompiledKernelError::Invalid {
                message: "serialized kernel exceeds the size limit".to_owned(),
            })?;

        Ok((manifest, size))
    }
}

impl Session {
    /// Compiles a capture-free portable kernel into a standalone XLA executable and packages it in a
    /// [`CompiledKernel`] with the verified source and compilation report. Pass the compiled kernel directly to
    /// [`Self::load_kernel`] or save it with [`CompiledKernel::serialize`] for later use in a compatible session.
    ///
    /// [`KernelDefinition::verify_with_limit`] requires a static grid and specialized scalar prefetch inputs.
    /// Verification, effect validation, source serialization, and input sharding validation precede compilation.
    /// `options` must select a kernel compiler or inherit one from this session and cannot enable profile-guided
    /// optimization. Kernels with only write-only parameters need no inputs. Unsupported source codecs or PJRT
    /// serialization return explicit errors without selecting a fallback. `maximum_programs` bounds source
    /// verification. The compiler's own deadlines still apply to native compilation.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledKernelError::Verification`] if source verification fails, [`CompiledKernelError::KernelCall`]
    /// if the kernel declares unsupported effects or invalid input shardings, [`CompiledKernelError::Serialization`]
    /// if encoding the source or manifest fails, [`CompiledKernelError::Invalid`] if required options, serialization
    /// support, or serialized size limits are not met, or [`CompiledKernelError::Xla`] if staging, lowering,
    /// compilation, analysis, or serialization fails.
    pub fn compile_kernel(
        &self,
        definition: &KernelDefinition,
        options: CompilationOptions,
        maximum_programs: usize,
    ) -> Result<CompiledKernel, CompiledKernelError> {
        let verified = definition.verify_with_limit(maximum_programs)?;
        let effects = verified.effects();

        validate_kernel_effects(effects)?;

        if options.profile_guided_optimization().is_some() {
            return Err(CompiledKernelError::Invalid {
                message: "standalone kernel compilation does not support profile-guided optimization".to_owned(),
            });
        }

        // The source codec bounds literal storage, but JSON can expand each literal byte into several characters.
        let source = encode_bounded_metadata(definition, CompiledKernel::MAXIMUM_JSON_BYTES)?
            .ok_or_else(|| CompiledKernelError::Invalid {
                message: "encoded source exceeds the size limit".to_owned(),
            })?
            .into_bytes();
        let binding = options
            .kernel_compiler_binding()
            .or_else(|| self.compilation_options().kernel_compiler_binding())
            .ok_or_else(|| CompiledKernelError::Invalid { message: "a compiler binding is required".to_owned() })?
            .for_kernel(definition);
        let configuration = binding.configuration().to_vec();
        let compiler_report = binding.report(definition)?;

        let facts = KernelExecutionFacts::from_target(self.target()?, options.mesh())?;
        let execution = facts.execution_key()?;

        let sharded_input_types =
            with_input_shardings(definition.operation().input_types(), options.input_shardings())?;
        let input_array_types = sharded_input_types
            .iter()
            .map(|r#type| <&ArrayType>::try_from(r#type).cloned())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| CompiledKernelError::Invalid { message: error.to_string() })?;

        validate_kernel_input_placements(&input_array_types, &options)?;

        let start = Instant::now();
        let program = kernel_program(definition, sharded_input_types.clone()).map_err(Error::from)?;

        // The mesh of `options` is the mesh that the kernel is compiled for, so a named mesh commits the outputs.
        let lowered = self
            .lower_program_invocation(&program, 0, &options, None, true)?
            .with_target_identity(self.target()?)?;
        let stable_hlo = lowered.stable_hlo();

        // The printed module is already a lower bound on the encoded JSON section. An embedded binary image
        // can fit its runtime contract and exceed this limit after MLIR escapes its bytes.
        if stable_hlo.len() > CompiledKernel::MAXIMUM_JSON_BYTES {
            return Err(CompiledKernelError::Invalid {
                message: "encoded JSON section exceeds the size limit".to_owned(),
            });
        }

        let stable_hlo = stable_hlo.to_owned();
        let lowering_duration = start.elapsed();

        let start = Instant::now();
        let compiled = self.compilation_cache().compile(self, &lowered)?;
        let compilation_duration = start.elapsed();

        let executable = self.serialize_program(compiled.as_ref())?.ok_or_else(|| CompiledKernelError::Invalid {
            message: "the plugin does not support executable serialization".to_owned(),
        })?;
        let executable_function = ExecutableFunction::<Session, Vec<Type>, Vec<Type>>::new(
            Arc::clone(&compiled),
            Vec::new(),
            sharded_input_types,
            vec![Placeholder; compiled.output_types().len()],
        );

        let analysis = self.analyze(&executable_function)?;

        let semantic_digest = CompiledKernel::digest(definition)?;
        let mut seen_provenance = BTreeSet::new();
        let mut provenance = Vec::new();
        for origin in definition
            .body()
            .regions()
            .iter()
            .flat_map(|region| region.instructions())
            .filter(|instruction| !instruction.provenance().is_unknown())
            .map(|instruction| instruction.provenance().to_string())
            .filter(|origin| !origin.is_empty())
        {
            if seen_provenance.insert(origin.clone()) {
                provenance.push(origin);
            }
        }

        let report = KernelCompilationReport {
            semantic_digest: semantic_digest.clone(),
            configuration_digest: CompiledKernel::configuration_digest(definition, &configuration),
            compiler_report,
            provenance,
            lowering_duration,
            compilation_duration,
            analysis,
        };

        let manifest = Manifest { semantic_digest, configuration, execution, stable_hlo, report };

        CompiledKernel::validate_serialized_size(&manifest, &source, &executable)?;

        let runtime = compiled.invocation().kernel_runtime().cloned();
        Ok(CompiledKernel { runtime, definition: definition.clone(), effects, source, executable, manifest })
    }

    /// Loads the executable stored in `kernel` into this session. The compiled kernel can come directly from
    /// [`Self::compile_kernel`] or from [`CompiledKernel::deserialize`]. A locally compiled kernel retains its runtime.
    /// For serialized native kernels, the session must explicitly install the platform provider after establishing
    /// trust in the producer. Neither a checksum nor a matching binding authorizes execution.
    ///
    /// This session checks the configuration that `binding` selects for the kernel and the live environment before
    /// restoring the executable. Assignments for other kernels can differ. Loading never invokes the compiler. XLA
    /// validates its build identity, flags, platform, and executable ABI. The restored executable must match the
    /// kernel's stateless signature and the devices of `mesh` in order. Each device must receive each input it reads in
    /// full, including over auto mesh axes.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledKernelError::Invalid`] if the binding configuration, live execution facts, deserialization
    /// support, mesh, or stateless executable boundary does not match `kernel`, [`CompiledKernelError::KernelCall`] if
    /// live execution facts cannot be gathered, [`CompiledKernelError::Serialization`] if identity encoding fails, or
    /// [`CompiledKernelError::Xla`] if session target inspection or executable decoding fails.
    pub fn load_kernel(
        &self,
        kernel: &CompiledKernel,
        binding: &KernelCompilerBinding,
        mesh: &DeviceMesh,
    ) -> Result<LoadedKernel, CompiledKernelError> {
        let binding = binding.for_kernel(&kernel.definition);
        if binding.configuration() != kernel.manifest.configuration {
            return Err(CompiledKernelError::Invalid { message: "compiler binding configuration mismatch".to_owned() });
        }

        let facts = KernelExecutionFacts::from_target(self.target()?, mesh)?;
        if facts.execution_key()? != kernel.manifest.execution {
            return Err(CompiledKernelError::Invalid { message: "live execution compatibility mismatch".to_owned() });
        }

        // Without a live lowering to bind the executable to, restore its stored invocation and devices and check
        // them against the requested mesh and the kernel definition below.
        if kernel.runtime.is_none()
            && let Some(runtime) = binding.runtime()
        {
            self.runtimes().ensure(&[RuntimeRequirement::builtin(runtime.provider().identifier())])?;
        }

        let program = self.load_compiled_program(&kernel.executable, kernel.runtime.clone())?.ok_or_else(|| {
            CompiledKernelError::Invalid {
                message: "the plugin does not support executable deserialization or rejected the stored executable"
                    .to_owned(),
            }
        })?;

        let boundary_mismatch = || CompiledKernelError::Invalid {
            message: "loaded executable has an incompatible mesh or invocation boundary".to_owned(),
        };

        let invocation = program.invocation();
        let boundary_mapping = invocation.boundary_mapping();
        if invocation.mesh() != mesh || boundary_mapping.has_ordered_io() || boundary_mapping.has_unordered_io() {
            return Err(boundary_mismatch());
        }

        // Start with the kernel's public signature and check both counts before pairing types by position. Use the
        // declared outputs because the executable may have chosen concrete layouts for automatic layout requests.
        let operation = kernel.definition.operation();
        let mut input_types = operation.parameter_input_types().cloned().collect::<Vec<_>>();
        let mut output_types = operation.parameter_output_types().cloned().collect::<Vec<_>>();
        if input_types.len() != program.input_types().len() || output_types.len() != invocation.output_types().len() {
            return Err(boundary_mismatch());
        }

        // A standalone kernel has no enclosing `shard_map` to bind manual axes. Accept input shardings on this mesh
        // only if each device receives the entire input.
        let bound_axes = BTreeMap::new();
        for (index, (expected, actual)) in input_types.iter_mut().zip(program.input_types()).enumerate() {
            if let Some(sharding) = actual.sharding() {
                if sharding.mesh() != mesh.logical_mesh() {
                    return Err(boundary_mismatch());
                }
                validate_kernel_input_sharding(index, sharding, &bound_axes).map_err(|_| boundary_mismatch())?;
                *expected = expected.clone().with_sharding(sharding.clone()).map_err(|_| boundary_mismatch())?;
            }
        }

        // Outputs can use any valid sharding on this mesh. Keep the kernel's other type information so that the
        // signature check still detects differences in the declared shapes, element types, and layouts.
        for (expected, actual) in output_types.iter_mut().zip(invocation.output_types()) {
            if let Some(sharding) = actual.sharding() {
                if sharding.mesh() != mesh.logical_mesh() {
                    return Err(boundary_mismatch());
                }
                *expected = expected.clone().with_sharding(sharding.clone()).map_err(|_| boundary_mismatch())?;
            }
        }

        if !program.matches_stateless_signature(&input_types, &output_types) {
            return Err(boundary_mismatch());
        }

        // The declared types omit splits along auto mesh axes. Check the placements the executable actually receives
        // as well. Unread inputs have no executable placement.
        for (index, sharding) in program.input_shardings().iter().enumerate() {
            if let Some(sharding) = sharding {
                validate_kernel_input_sharding(index, sharding, &bound_axes).map_err(|_| boundary_mismatch())?;
            }
        }

        let manifest = &kernel.manifest;
        let loops = loop_configuration(&kernel.definition);
        let identity = if loops.is_empty() {
            serde_json::to_vec(&(&manifest.semantic_digest, &manifest.configuration))?
        } else {
            serde_json::to_vec(&(&manifest.semantic_digest, &manifest.configuration, loops))?
        };

        Ok(LoadedKernel {
            session: self.clone(),
            program: Arc::new(program),
            identity,
            execution: kernel.manifest.execution.clone(),
            effects: kernel.effects,
        })
    }
}

/// A kernel executable that [`Session::load_kernel`] has loaded into a live [`Session`]. Each invocation uses the
/// session's completion fence for the entire execution.
#[derive(Clone)]
pub struct LoadedKernel {
    /// Session owning native runtime resources and the ordinary invocation and effect policy.
    session: Session,

    /// Existing PJRT executable and its validated invocation metadata.
    program: Arc<CompiledProgram>,

    /// Exact identity of the source and the compiler binding, used by distributed preflight.
    identity: Vec<u8>,

    /// Identity of the live plugin and local device topology checked by [`Session::load_kernel`].
    execution: KernelExecutionKey,

    /// Verified source effects, checked again before distributed execution.
    effects: EffectsSummary,
}

impl LoadedKernel {
    /// Returns the [`Session`] that owns this loaded kernel's runtime resources.
    #[inline]
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Returns the [`DeviceMesh`] that this loaded kernel executes on.
    #[inline]
    pub fn mesh(&self) -> &DeviceMesh {
        self.program.invocation().mesh()
    }

    /// Returns the effective public input array types accepted by this loaded kernel.
    #[inline]
    pub fn input_types(&self) -> &[ArrayType] {
        self.program.input_types()
    }

    /// Returns the compiled public output array types with resolved layouts for this loaded kernel. Executed output
    /// arrays can acquire concrete runtime sharding (e.g., replicated placement on a named mesh) that is not recorded
    /// in this signature.
    #[inline]
    pub fn output_types(&self) -> &[ArrayType] {
        self.program.output_types()
    }

    /// Binds resident inputs for repeated calls to [`BoundKernel::submit`]. The binding retains the input buffers
    /// and never donates them. Use [`Self::execute_async`] for calls with different inputs.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledKernelError::Xla`] for invalid inputs, unavailable runtime resources or failed placement.
    #[inline]
    pub fn bind(&self, inputs: Vec<Array>) -> Result<BoundKernel<'_>, CompiledKernelError> {
        Ok(BoundKernel::new(&self.session, &self.program, inputs)?)
    }

    /// Submits ordinary array inputs and blocks until the whole execution completes, returning its output arrays.
    /// Pending uploads, input retention, aliases, and device failures use XLA's canonical invocation path.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledKernelError::Xla`] if input validation, submission, or execution fails.
    #[inline]
    pub fn execute(&self, inputs: Vec<Array>) -> Result<Vec<Array>, CompiledKernelError> {
        self.execute_async(inputs)?.block_until_ready().map_err(|error| Error::from(error).into())
    }

    /// Submits ordinary array inputs and returns the [`Execution`] handle that carries the completion. Pending uploads,
    /// input retention, aliases, and device failures use XLA's canonical invocation path.
    ///
    /// # Errors
    ///
    /// Returns [`CompiledKernelError::Xla`] if input validation, submission or output reconstruction fails. If
    /// reconstruction fails after submission, this function waits for completion before returning the error and
    /// reports any completion failure first.
    #[inline]
    pub fn execute_async(&self, inputs: Vec<Array>) -> Result<Execution<Vec<Array>>, CompiledKernelError> {
        Ok(self.session.execute_async_using_arrays(&self.program, inputs)?)
    }

    /// Borrows the existing session, canonical boundary, and identities for execution coordinated by the host.
    #[inline]
    pub(super) fn distributed_parts(&self) -> (&Session, &[ArrayType], &DeviceMesh, &[u8], &KernelExecutionKey) {
        let invocation = self.program.invocation();
        (&self.session, invocation.logical_input_types(), invocation.mesh(), &self.identity, &self.execution)
    }

    /// Rejects external effects that cannot be rolled back by discarding functional outputs.
    #[inline]
    pub(super) fn validate_distributed_effects(&self) -> Result<(), CompiledKernelError> {
        validate_kernel_effects(self.effects)?;
        Ok(())
    }
}

impl Debug for LoadedKernel {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LoadedKernel")
            .field("mesh", self.mesh())
            .field("input_types", &self.input_types())
            .field("output_types", &self.output_types())
            .finish_non_exhaustive()
    }
}

/// Metadata stored alongside the source and executable of a serialized kernel. Separate sections keep their bytes
/// out of the manifest's JSON arrays.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    /// Canonical semantic digest, checked after decoding the source.
    semantic_digest: String,

    /// Exact compiler binding configuration, without querying its compiler installation.
    configuration: Vec<u8>,

    /// Execution key for the live platform, plugin and selected devices.
    execution: KernelExecutionKey,

    /// StableHLO emitted by the ordinary lowering, including selected artifacts and source locations.
    stable_hlo: String,

    /// Typed compilation report retained for offline inspection and validated against the source semantic digest.
    report: KernelCompilationReport,
}

#[cfg(test)]
pub(super) mod tests {
    use std::collections::HashMap;
    use std::sync::OnceLock;

    use pretty_assertions::assert_eq;
    use serde_json::Value as JsonValue;

    use ryft_core::{
        AddOperation, Array as CoreArray, ArrayIrValue, ArrayOperation, CUSTOM_CALL_OPERATION_NAME, CompilationTracer,
        Context, CustomCallOperation, DataType, Device, EffectClass, EffectClasses, Effects, Error as CoreError,
        LogicalMesh, MeshAxis, MeshAxisType, PrintOperation, ProgramBuilder, ProgramError, ProvenanceScope,
        ReferenceRead, ReferenceWrite, Sharding, ShardingDimension, StagedFunction, Typed,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelOperation as PortableKernelOperation, KernelParameter, KernelParameterAccess,
        KernelSchedule,
    };
    use ryft_pjrt::extensions::ffi::{
        FfiBufferType, FfiError, FfiExecutionStage, FfiHandler, FfiHandlerTraits, FfiOutput, FfiTypeId,
        XLA_FFI_CallFrame, XLA_FFI_Error, XLA_FFI_Handler,
    };
    use ryft_pjrt::{Client, Error as PjrtError};

    use crate::kernels::tests::{binding, cpu_binding, definition, loop_definition, mapping_assertion_definition};
    use crate::kernels::unbound_kernel_axis_message;
    use crate::sessions::tests::{replicated_vector_type, two_device_mesh};
    use crate::tests::{
        ADD_ONE_CUSTOM_CALL_TARGET, cpu_client, ensure_add_one_handler_registered, execution_client, hash_of,
        session_with_print_capture,
    };
    use crate::{Constant, FromPjrt, Operation, ProfileGuidedOptimizationOptions, SessionCompilationOptions, Value};

    use super::*;

    /// Target name for the nullary CPU FFI test handler that writes `[7.0, 8.0]` into its single output buffer.
    const FILL_CONSTANT_TARGET: &str = "ryft.test.fill_constant";

    /// Registers the [`FILL_CONSTANT_TARGET`] CPU FFI handler once per process.
    fn ensure_fill_constant_handler_registered(client: &Client<'_>) {
        static REGISTRATION: OnceLock<()> = OnceLock::new();

        /// Writes the two constants into the output buffer provided by the CPU runtime.
        unsafe extern "C" fn fill_constant_handler(call_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: XLA owns `call_frame` for this invocation and ensures the output buffer matches its declared
            // static `f32[2]` signature.
            unsafe {
                FfiHandler::dispatch(call_frame, FfiTypeId::default(), |frame| {
                    if frame.stage() != FfiExecutionStage::Execution {
                        return Ok(());
                    }
                    if frame.input_count() != 0 || frame.output_count() != 1 {
                        return Err(FfiError::invalid_argument("expected no inputs and one output"));
                    }
                    let FfiOutput::Buffer { buffer: output } = frame.output(0)?;
                    if output.element_type() != FfiBufferType::F32 || output.dimensions() != [2] {
                        return Err(FfiError::invalid_argument("expected an `f32[2]` output buffer"));
                    }
                    // SAFETY: The CPU runtime owns the aligned output buffer for the call, and its type and shape
                    // were checked above.
                    let values = std::slice::from_raw_parts_mut(output.data().cast::<f32>(), 2);
                    values.copy_from_slice(&[7.0, 8.0]);
                    Ok(())
                })
            }
        }

        REGISTRATION.get_or_init(|| {
            client
                .register_ffi_handler(
                    FILL_CONSTANT_TARGET,
                    client.platform_name().unwrap(),
                    FfiHandler::from(fill_constant_handler as XLA_FFI_Handler),
                    FfiHandlerTraits::NONE,
                )
                .unwrap();
        });
    }

    /// Builds the mesh without axes over the first addressable device of `client`.
    fn single_device_mesh(client: &Client<'_>) -> DeviceMesh {
        DeviceMesh::new(
            LogicalMesh::new(vec![]).unwrap(),
            vec![Device::from_pjrt(client.addressable_devices().unwrap().remove(0)).unwrap()],
        )
        .unwrap()
    }

    /// Creates a session configured for the first addressable device on the selected execution platform.
    fn execution_session() -> (Session, DeviceMesh) {
        let client = execution_client();
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        (session, mesh)
    }

    /// Adds one to each of two elements. The repeated, unsorted scopes distinguish first-use order from sorted order.
    pub(in crate::kernels) fn add_one_definition() -> KernelDefinition {
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let add_one_call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(add_one_call, |(references, _)| {
            let context = references[0].context();
            let input =
                context.invoke_with_provenance_scope(ProvenanceScope::new("storage"), || references[0].read())?;
            let sum = context.invoke_with_provenance_scope(ProvenanceScope::new("add"), || {
                let one = context.lift(ArrayIrValue::Array(CoreArray::vector(vec![1.0f32, 1.0])?))?;
                Ok::<_, ProgramError>(
                    context
                        .bind(
                            PortableKernelOperation::from(ArrayOperation::Add(AddOperation::<ArrayType>::new())),
                            vec![],
                            &[input, one],
                        )?
                        .remove(0),
                )
            })?;
            context.invoke_with_provenance_scope(ProvenanceScope::new("storage"), || references[1].write(&sum))
        })
        .unwrap()
    }

    /// A kernel whose only instruction is a custom call with the specified explicit effect.
    fn custom_call_definition(effect: EffectClass) -> KernelDefinition {
        let call = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite)
                    .unwrap(),
            ],
        )
        .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<CoreArray>, PortableKernelOperation>::new();
        builder.add_input(call.parameters()[0].body_type());
        builder
            .add_instruction(
                ArrayOperation::<CoreArray>::CustomCall(
                    CustomCallOperation::new("test.external", vec![]).with_effect_class(effect),
                ),
                vec![],
                vec![],
                None,
            )
            .unwrap();
        let body = builder.build(vec![], vec![Placeholder], vec![]).unwrap();
        KernelDefinition::new(call, body).unwrap()
    }

    /// Builds an empty [`CompilationAnalysis`] with all optional backend counters absent.
    fn empty_analysis() -> CompilationAnalysis {
        serde_json::from_value(serde_json::json!({
            "floating_point_operations": null,
            "transcendental_operations": null,
            "bytes_accessed": null,
            "memory": null,
            "generated_code_size_in_bytes": null,
            "replica_count": null,
            "partition_count": null,
            "executable_fingerprint": null,
            "compilation_duration": null,
            "properties": {},
        }))
        .unwrap()
    }

    /// Builds a valid [`KernelCompilationReport`] for `definition` and `configuration`.
    fn report_for(definition: &KernelDefinition, configuration: &[u8]) -> KernelCompilationReport {
        KernelCompilationReport {
            semantic_digest: CompiledKernel::digest(definition).unwrap(),
            configuration_digest: CompiledKernel::configuration_digest(definition, configuration),
            compiler_report: KernelCompilerReport::default(),
            provenance: Vec::new(),
            lowering_duration: Duration::from_millis(1),
            compilation_duration: Duration::from_millis(2),
            analysis: empty_analysis(),
        }
    }

    /// Builds a [`CompiledKernel`] with placeholder executable bytes for tests that only inspect or serialize it.
    fn compiled_kernel(definition: KernelDefinition) -> CompiledKernel {
        let verified = definition.verify().unwrap();
        let configuration = binding(1).configuration().to_vec();
        let report = report_for(&definition, &configuration);
        CompiledKernel {
            runtime: None,
            source: serde_json::to_vec(&definition).unwrap(),
            effects: verified.effects(),
            manifest: Manifest {
                semantic_digest: report.semantic_digest.clone(),
                configuration,
                execution: KernelExecutionKey::new(b"fixture execution facts".as_slice()).unwrap(),
                stable_hlo: "module {}".to_owned(),
                report,
            },
            definition,
            executable: b"transport-only executable bytes".to_vec(),
        }
    }

    /// Makes adversarial envelope metadata internally checksummed so structural validation is exercised.
    fn refresh_checksum(bytes: &mut [u8]) {
        let mut hash = Sha256::new();
        hash.update(&bytes[8..32]);
        hash.update(&bytes[64..]);
        bytes[32..64].copy_from_slice(&hash.finalize());
    }

    /// Replaces a manifest while preserving all unrelated sections and the envelope checksum.
    fn replace_manifest(bytes: &mut Vec<u8>, manifest: JsonValue) {
        let length = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let replacement = serde_json::to_vec(&manifest).unwrap();
        bytes.splice(64..64 + length, replacement.iter().copied());
        bytes[8..16].copy_from_slice(&(replacement.len() as u64).to_le_bytes());
        refresh_checksum(bytes);
    }

    /// Builds a [`CompiledKernel`] with a real executable to test the signature checks in [`Session::load_kernel`].
    /// The definition declares an `i32` scalar identity, so another data type or a capture creates a mismatch.
    pub(in crate::kernels) fn kernel_with_executable(
        session: &Session,
        mesh: &DeviceMesh,
        data_type: DataType,
        capture: bool,
        compiler: &KernelCompilerBinding,
    ) -> CompiledKernel {
        let r#type = ArrayType::scalar(data_type);
        let captures = if capture {
            vec![Value::Array(
                Array::from_host_buffer(session, r#type.clone(), mesh.clone(), None, 7i32.to_ne_bytes()).unwrap(),
            )]
        } else {
            vec![]
        };
        let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, captures: Vec<CompilationTracer<Session>>, inputs| {
                // Returning the capture retains a real capture slot without introducing unrelated operations.
                Ok(if captures.is_empty() { inputs } else { captures })
            },
            captures,
            vec![Type::Array(r#type)],
            CompilationOptions::new(mesh.clone()),
        )
        .unwrap();
        let compiled = staged.lower(session).unwrap().compile(session).unwrap();
        let mut kernel = compiled_kernel(definition());
        kernel.manifest.configuration = compiler.configuration().to_vec();
        kernel.manifest.report.configuration_digest = hex::encode(Sha256::digest(compiler.configuration()));
        kernel.executable = session.serialize_program(compiled.program()).unwrap().unwrap();
        kernel.manifest.execution =
            KernelExecutionFacts::from_target(session.target().unwrap(), mesh).unwrap().execution_key().unwrap();
        kernel
    }

    /// Loads the scalar identity through the same envelope as a deployed kernel.
    fn loaded_identity() -> LoadedKernel {
        let (session, mesh) = execution_session();
        let binding = binding(1);
        let original = kernel_with_executable(&session, &mesh, DataType::I32, false, &binding);
        let decoded = CompiledKernel::deserialize(&original.serialize().unwrap(), 1).unwrap();
        session.load_kernel(&decoded, &binding, &mesh).unwrap()
    }

    #[test]
    fn test_compiled_kernel_error() {
        let invalid = CompiledKernelError::Invalid { message: "checksum mismatch".into() };
        let other_invalid = CompiledKernelError::Invalid { message: "empty section".into() };
        let serialization = CompiledKernelError::from(serde_json::from_str::<JsonValue>("{").unwrap_err());
        let other_serialization = CompiledKernelError::from(serde_json::from_str::<JsonValue>("{").unwrap_err());
        let verification =
            CompiledKernelError::from(KernelInitializationError::QualificationLimit { programs: 2, maximum: 1 });
        let kernel_call =
            CompiledKernelError::from(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedIo });
        let xla = CompiledKernelError::from(Error::from(ProgramError::PoisonedValue));

        assert_eq!(invalid.to_string(), "invalid compiled kernel: checksum mismatch");
        assert_eq!(serialization.to_string(), serde_json::from_str::<JsonValue>("{").unwrap_err().to_string());
        assert_eq!(
            verification.to_string(),
            "invalid kernel definition: kernel qualification requires 2 programs, exceeding the limit 1",
        );
        assert_eq!(kernel_call.to_string(), "kernel custom call does not support external effect `ordered_io`");
        assert_eq!(xla.to_string(), ProgramError::PoisonedValue.to_string());
        assert_eq!(format!("{invalid:?}"), r#"Invalid { message: "checksum mismatch" }"#);

        // Equality and hashing agree across all variants, and serialization errors compare by `Arc` identity.
        let variants = [&invalid, &serialization, &verification, &kernel_call, &xla];
        for (index, error) in variants.iter().enumerate() {
            let cloned = (*error).clone();
            assert_eq!(*error, &cloned);
            assert_eq!(hash_of(*error), hash_of(&cloned));
            for (other_index, other) in variants.iter().enumerate() {
                if index != other_index {
                    assert_ne!(*error, *other);
                }
            }
        }
        assert_ne!(invalid, other_invalid);
        assert_ne!(serialization, other_serialization);

        let lookup = HashMap::from([
            (invalid.clone(), "invalid"),
            (serialization.clone(), "serialization"),
            (verification.clone(), "verification"),
            (kernel_call.clone(), "kernel_call"),
            (xla.clone(), "xla"),
        ]);
        assert_eq!(lookup.get(&invalid), Some(&"invalid"));
        assert_eq!(lookup.get(&serialization), Some(&"serialization"));
        assert_eq!(lookup.get(&other_serialization), None);
        assert_eq!(lookup.get(&verification), Some(&"verification"));
        assert_eq!(lookup.get(&kernel_call), Some(&"kernel_call"));
        assert_eq!(lookup.get(&xla), Some(&"xla"));
    }

    #[test]
    fn test_compiled_kernel_error_roundtrip() {
        let core = Error::from(CompiledKernelError::from(Error::from(ProgramError::PoisonedValue)));
        assert!(matches!(
            core,
            Error::Core(core_error) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::PoisonedValue),
            ),
        ));

        let pjrt =
            Error::from(CompiledKernelError::from(Error::from(PjrtError::invalid_argument("invalid kernel input"))));
        assert!(matches!(
            pjrt,
            Error::Pjrt(PjrtError::InvalidArgument { ref message, .. }) if message == "invalid kernel input",
        ));

        let compiled_kernel = Error::from(CompiledKernelError::Invalid { message: "incompatible device".into() });
        assert_eq!(compiled_kernel.to_string(), "invalid compiled kernel: incompatible device");
        let roundtrip = Error::from(CompiledKernelError::from(compiled_kernel.clone()));
        let roundtrip = Error::from(CompiledKernelError::from(roundtrip));
        assert_eq!(roundtrip, compiled_kernel);
        assert!(matches!(
            roundtrip,
            Error::CompiledKernel(error) if matches!(
                error.as_ref(),
                CompiledKernelError::Invalid { message } if message == "incompatible device",
            ),
        ));
    }

    #[test]
    fn test_kernel_compilation_report_semantic_digest() {
        let definition = definition();
        let expected = hex::encode(Sha256::digest(definition.semantic_key().unwrap()));
        assert_eq!(compiled_kernel(definition).report().semantic_digest(), expected);
    }

    #[test]
    fn test_kernel_compilation_report_configuration_digest() {
        let expected = hex::encode(Sha256::digest(binding(1).configuration()));
        assert_eq!(compiled_kernel(definition()).report().configuration_digest(), expected);
    }

    #[test]
    fn test_kernel_compilation_report_compiler_report() {
        let mut kernel = compiled_kernel(definition());
        let schedule = KernelSchedule::new().with_maximum_scratch_bytes(1024);
        let compiler_report = KernelCompilerReport::new(schedule, schedule);
        kernel.manifest.report.compiler_report = compiler_report.clone();
        let restored = CompiledKernel::deserialize(&kernel.serialize().unwrap(), 1).unwrap();
        assert_eq!(restored.report().compiler_report(), &compiler_report);
        let mut encoded = serde_json::to_value(restored.report()).unwrap();
        assert_eq!(
            encoded.as_object_mut().unwrap().remove("compiler_report"),
            Some(serde_json::to_value(&compiler_report).unwrap()),
        );
        assert!(serde_json::from_value::<KernelCompilationReport>(encoded).unwrap_err().is_data());
    }

    #[test]
    fn test_kernel_compilation_report_provenance() {
        let mut report = report_for(&definition(), binding(1).configuration());
        report.provenance = vec!["storage".to_owned(), "add".to_owned()];
        assert_eq!(report.provenance(), &["storage", "add"]);
    }

    #[test]
    fn test_kernel_compilation_report_lowering_duration() {
        assert_eq!(compiled_kernel(definition()).report().lowering_duration(), Duration::from_millis(1));
    }

    #[test]
    fn test_kernel_compilation_report_compilation_duration() {
        assert_eq!(compiled_kernel(definition()).report().compilation_duration(), Duration::from_millis(2));
    }

    #[test]
    fn test_kernel_compilation_report_analysis() {
        assert_eq!(compiled_kernel(definition()).report().analysis(), &empty_analysis());
    }

    #[test]
    fn test_compiled_kernel_definition() {
        let kernel = compiled_kernel(definition());
        assert_eq!(kernel.definition().to_source(), definition().to_source());
    }

    #[test]
    fn test_compiled_kernel_stable_hlo() {
        assert_eq!(compiled_kernel(definition()).stable_hlo(), "module {}");
    }

    #[test]
    fn test_compiled_kernel_report() {
        let kernel = compiled_kernel(definition());
        assert_eq!(kernel.report(), &report_for(&definition(), binding(1).configuration()));
    }

    #[test]
    fn test_compiled_kernel_serialize() {
        let kernel = compiled_kernel(definition());
        let bytes = kernel.serialize().unwrap();
        let manifest = serde_json::to_vec(&kernel.manifest).unwrap();
        let encoded: JsonValue = serde_json::from_slice(&manifest).unwrap();
        assert_eq!(encoded["execution"], serde_json::json!(b"fixture execution facts"));
        let section_lengths = bytes[8..32]
            .chunks(8)
            .map(|length| u64::from_le_bytes(length.try_into().unwrap()) as usize)
            .collect::<Vec<_>>();
        assert_eq!(&bytes[..8], b"RYFTKA01");
        let mut checksum = Sha256::new();
        checksum.update(&bytes[8..32]);
        checksum.update(&bytes[64..]);
        assert_eq!(&bytes[32..64], checksum.finalize().as_slice());
        assert_eq!(section_lengths, vec![manifest.len(), kernel.source.len(), kernel.executable.len()]);
        assert_eq!(bytes.len(), CompiledKernel::HEADER_BYTES + section_lengths.iter().sum::<usize>());
        assert_eq!(&bytes[CompiledKernel::HEADER_BYTES..][..manifest.len()], manifest.as_slice());
        let source_start = CompiledKernel::HEADER_BYTES + manifest.len();
        let executable_start = source_start + kernel.source.len();
        assert_eq!(&bytes[source_start..executable_start], kernel.source.as_slice());
        assert_eq!(&bytes[executable_start..], kernel.executable.as_slice());
    }

    #[test]
    fn test_compiled_kernel_serialize_empty_section() {
        let mut empty_source = compiled_kernel(definition());
        empty_source.source.clear();
        assert!(matches!(
            empty_source.serialize(),
            Err(CompiledKernelError::Invalid { message }) if message == "empty section",
        ));

        let mut empty_executable = compiled_kernel(definition());
        empty_executable.executable.clear();
        assert!(matches!(
            empty_executable.serialize(),
            Err(CompiledKernelError::Invalid { message }) if message == "empty section",
        ));
    }

    #[test]
    fn test_compiled_kernel_serialize_size_limit() {
        let mut oversized = compiled_kernel(definition());
        oversized.source.resize(CompiledKernel::MAXIMUM_JSON_BYTES + 1, 0);
        assert!(matches!(
            oversized.serialize(),
            Err(CompiledKernelError::Invalid { message }) if message == "encoded JSON section exceeds the size limit",
        ));
    }

    #[test]
    fn test_compiled_kernel_serialize_escaped_stable_hlo() {
        // The printed module fits the section, but each backslash takes two bytes in its JSON representation.
        let mut oversized = compiled_kernel(definition());
        oversized.manifest.stable_hlo = "\\".repeat(CompiledKernel::MAXIMUM_JSON_BYTES / 2);
        assert!(matches!(
            oversized.serialize(),
            Err(CompiledKernelError::Invalid { message }) if message == "encoded JSON section exceeds the size limit",
        ));
    }

    #[test]
    fn test_compiled_kernel_deserialize() {
        let mut original = compiled_kernel(definition());
        let bytes = original.serialize().unwrap();
        // SAFETY: The fixture only checks serialization. Its provider checks token support and launches no code.
        original.runtime = Some(unsafe { KernelRuntime::new::<(), ()>(crate::ordered_io_runtime_provider(["cpu"])) });
        assert_eq!(original.serialize().unwrap(), bytes);
        let decoded = CompiledKernel::deserialize(&bytes, 1).unwrap();
        assert!(decoded.runtime.is_none());
        assert_eq!(decoded.serialize().unwrap(), bytes);
        assert_eq!(decoded.definition().semantic_key().unwrap(), original.definition().semantic_key().unwrap());
        assert_eq!(decoded.source, original.source);
        assert_eq!(decoded.executable, original.executable);
        assert_eq!(decoded.stable_hlo(), "module {}");
        assert_eq!(decoded.report(), original.report());
    }

    #[test]
    fn test_compiled_kernel_deserialize_schema_and_checksum() {
        let bytes = compiled_kernel(definition()).serialize().unwrap();
        assert!(matches!(
            CompiledKernel::deserialize(&bytes[..63], 1),
            Err(CompiledKernelError::Invalid { message }) if message == "unsupported schema or invalid serialized size",
        ));
        let mut schema = bytes.clone();
        schema[7] = b'2';
        assert!(matches!(
            CompiledKernel::deserialize(&schema, 1),
            Err(CompiledKernelError::Invalid { message }) if message == "unsupported schema or invalid serialized size",
        ));
        let mut corrupted_length = bytes.clone();
        corrupted_length[8] ^= 1;
        assert!(matches!(
            CompiledKernel::deserialize(&corrupted_length, 1),
            Err(CompiledKernelError::Invalid { message }) if message == "checksum mismatch",
        ));
        let mut corrupted = bytes;
        *corrupted.last_mut().unwrap() ^= 1;
        assert!(matches!(
            CompiledKernel::deserialize(&corrupted, 1),
            Err(CompiledKernelError::Invalid { message }) if message == "checksum mismatch",
        ));
    }

    #[test]
    fn test_compiled_kernel_deserialize_section_boundaries() {
        let bytes = compiled_kernel(definition()).serialize().unwrap();
        let mut truncated = bytes.clone();
        truncated.pop().unwrap();
        refresh_checksum(&mut truncated);
        assert!(matches!(
            CompiledKernel::deserialize(&truncated, 1),
            Err(CompiledKernelError::Invalid { message }) if message == "section extends past the end of the input",
        ));
        let mut overflow = bytes.clone();
        overflow[8..16].copy_from_slice(&(usize::MAX as u64).to_le_bytes());
        refresh_checksum(&mut overflow);
        assert!(matches!(
            CompiledKernel::deserialize(&overflow, 1),
            Err(CompiledKernelError::Invalid { message }) if message == "section extends past the end of the input",
        ));
        let mut trailing = bytes.clone();
        trailing.push(0);
        refresh_checksum(&mut trailing);
        assert!(matches!(
            CompiledKernel::deserialize(&trailing, 1),
            Err(CompiledKernelError::Invalid { message }) if message == "empty section or trailing bytes",
        ));

        // Craft wire bytes with a zero-length executable section to exercise the decoder's empty-section check.
        let executable_length = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
        let mut empty_section = bytes[..bytes.len() - executable_length].to_vec();
        empty_section[24..32].copy_from_slice(&0u64.to_le_bytes());
        refresh_checksum(&mut empty_section);
        assert!(matches!(
            CompiledKernel::deserialize(&empty_section, 1),
            Err(CompiledKernelError::Invalid { message }) if message == "empty section or trailing bytes",
        ));

        // Craft wire bytes whose JSON source section exceeds `MAXIMUM_JSON_BYTES` with a valid checksum.
        let oversized_length = CompiledKernel::MAXIMUM_JSON_BYTES + 1;
        let mut oversized_json = Vec::with_capacity(CompiledKernel::HEADER_BYTES + 2 + oversized_length);
        oversized_json.extend_from_slice(CompiledKernel::MAGIC);
        oversized_json.extend_from_slice(&1u64.to_le_bytes());
        oversized_json.extend_from_slice(&(oversized_length as u64).to_le_bytes());
        oversized_json.extend_from_slice(&1u64.to_le_bytes());
        oversized_json.resize(CompiledKernel::HEADER_BYTES, 0);
        oversized_json.push(b'{');
        oversized_json.resize(CompiledKernel::HEADER_BYTES + 1 + oversized_length, b' ');
        oversized_json.push(1);
        refresh_checksum(&mut oversized_json);
        assert!(matches!(
            CompiledKernel::deserialize(&oversized_json, 1),
            Err(CompiledKernelError::Invalid { message }) if message == "encoded JSON section exceeds the size limit",
        ));
    }

    #[test]
    fn test_compiled_kernel_deserialize_invalid_metadata() {
        let mut malformed = compiled_kernel(definition());
        malformed.source = b"{".to_vec();
        assert!(matches!(
            CompiledKernel::deserialize(&malformed.serialize().unwrap(), 1),
            Err(CompiledKernelError::Serialization(error)) if error.is_eof(),
        ));

        let original = compiled_kernel(definition());
        let mut bytes = original.serialize().unwrap();
        let mut manifest = serde_json::to_value(&original.manifest).unwrap();
        manifest["unknown_schema_field"] = serde_json::json!(true);
        replace_manifest(&mut bytes, manifest);
        assert!(matches!(
            CompiledKernel::deserialize(&bytes, 1),
            Err(CompiledKernelError::Serialization(error)) if error.is_data(),
        ));

        let mut empty_key_bytes = original.serialize().unwrap();
        let mut empty_key_manifest = serde_json::to_value(&original.manifest).unwrap();
        empty_key_manifest["execution"] = serde_json::json!([]);
        replace_manifest(&mut empty_key_bytes, empty_key_manifest);
        assert!(matches!(
            CompiledKernel::deserialize(&empty_key_bytes, 1),
            Err(CompiledKernelError::Serialization(error)) if error.is_data(),
        ));

        let mut report_unknown_bytes = original.serialize().unwrap();
        let mut report_unknown_manifest = serde_json::to_value(&original.manifest).unwrap();
        report_unknown_manifest["report"]["unknown_report_field"] = serde_json::json!(true);
        replace_manifest(&mut report_unknown_bytes, report_unknown_manifest);
        assert!(matches!(
            CompiledKernel::deserialize(&report_unknown_bytes, 1),
            Err(CompiledKernelError::Serialization(error)) if error.is_data(),
        ));

        let mut mismatch = compiled_kernel(definition());
        mismatch.manifest.semantic_digest = "different semantic identity".to_owned();
        assert!(matches!(
            CompiledKernel::deserialize(&mismatch.serialize().unwrap(), 1),
            Err(CompiledKernelError::Invalid { message }) if message == "source semantic identity mismatch",
        ));

        // A mismatched report digest is rejected even when the outer manifest semantic digest matches the source.
        let mut report_mismatch = compiled_kernel(definition());
        report_mismatch.manifest.report.semantic_digest = "different report semantic identity".to_owned();
        assert!(matches!(
            CompiledKernel::deserialize(&report_mismatch.serialize().unwrap(), 1),
            Err(CompiledKernelError::Invalid { message }) if message == "source semantic identity mismatch",
        ));

        // Changing a loop hint invalidates the report configuration even though the semantic digests still match.
        let mut configuration_mismatch = compiled_kernel(loop_definition::<1>());
        configuration_mismatch.source = serde_json::to_vec(&loop_definition::<3>()).unwrap();
        assert!(matches!(
            CompiledKernel::deserialize(&configuration_mismatch.serialize().unwrap(), 1),
            Err(CompiledKernelError::Invalid { message }) if message == "report configuration identity mismatch",
        ));
    }

    #[test]
    fn test_compiled_kernel_deserialize_verifies_source() {
        let kernel = compiled_kernel(mapping_assertion_definition());
        let expected = KernelInitializationError::QualificationLimit { programs: 2, maximum: 1 };
        assert!(matches!(
            CompiledKernel::deserialize(&kernel.serialize().unwrap(), 1),
            Err(CompiledKernelError::Verification(error)) if *error == expected,
        ));
    }

    #[test]
    fn test_compiled_kernel_deserialize_mapping_assertions() {
        // A fallible mapping contributes an ordered assertion even when the body has none.
        let original = compiled_kernel(mapping_assertion_definition());
        let decoded = CompiledKernel::deserialize(&original.serialize().unwrap(), 2).unwrap();
        assert!(decoded.effects.classes().contains(EffectClass::OrderedAssertion));
        assert_eq!(decoded.effects, original.effects);
    }

    #[test]
    fn test_compiled_kernel_deserialize_rejects_external_effects() {
        // Printing has a portable source encoding, but standalone kernels cannot perform external I/O.
        let mut builder = ProgramBuilder::<ArrayIrValue<CoreArray>, PortableKernelOperation>::new();
        let value = builder.add_constant(ArrayIrValue::Array(CoreArray::scalar(1i32).unwrap()));
        builder
            .add_instruction(
                ArrayOperation::<CoreArray>::Print(PrintOperation::new("value")),
                vec![],
                vec![value],
                None,
            )
            .unwrap();
        let definition = KernelDefinition::new(
            KernelCallOperation::new(Grid::empty(), vec![]).unwrap(),
            builder.build(vec![], vec![], vec![]).unwrap(),
        )
        .unwrap();
        let bytes = compiled_kernel(definition).serialize().unwrap();
        assert_eq!(
            CompiledKernel::deserialize(&bytes, 1).unwrap_err(),
            CompiledKernelError::KernelCall(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedIo }),
        );
    }

    #[test]
    fn test_session_compile_kernel() {
        let client = cpu_client(1);
        ensure_add_one_handler_registered(client).unwrap();
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let add_one_definition = add_one_definition();
        let add_one_binding = cpu_binding(b"cpu-kernel-compiler", ADD_ONE_CUSTOM_CALL_TARGET, 16);

        let kernel = session
            .compile_kernel(
                &add_one_definition,
                CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(add_one_binding.clone()),
                16,
            )
            .unwrap();
        assert_eq!(kernel.definition().semantic_key().unwrap(), add_one_definition.semantic_key().unwrap());
        assert_eq!(kernel.source, serde_json::to_vec(&add_one_definition).unwrap());
        let report = kernel.report();
        assert_eq!(report.semantic_digest(), CompiledKernel::digest(&add_one_definition).unwrap());
        assert_eq!(report.configuration_digest(), hex::encode(Sha256::digest(add_one_binding.configuration())));
        assert_eq!(report.provenance(), &["storage", "add"]);
        assert_eq!(report.analysis().replica_count(), Some(1));
        // The backend can attach additional attributes and source locations to the selected custom call.
        assert!(kernel.stable_hlo().contains(&format!(r#"ryft.kernel.semantic = "{}""#, report.semantic_digest())));

        let bytes = kernel.serialize().unwrap();
        let decoded = CompiledKernel::deserialize(&bytes, 16).unwrap();
        assert_eq!(decoded.report(), report);
        assert_eq!(decoded.stable_hlo(), kernel.stable_hlo());
        let loaded = session.load_kernel(&decoded, &add_one_binding, &mesh).unwrap();
        let input_bytes = [1.5f32, 2.5].into_iter().flat_map(f32::to_ne_bytes).collect::<Vec<_>>();
        let input = Array::from_host_buffer(&session, vector, mesh, None, input_bytes).unwrap();
        let outputs = loaded.execute(vec![input.clone()]).unwrap();
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.5f32, 3.5]);
        let async_outputs = loaded.execute_async(vec![input]).unwrap().block_until_ready().unwrap();
        assert_eq!(async_outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.5f32, 3.5]);
    }

    #[test]
    fn test_session_compile_kernel_cached_provenance() {
        let client = cpu_client(1);
        ensure_add_one_handler_registered(client).unwrap();
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let binding = cpu_binding(b"cpu-kernel-compiler", ADD_ONE_CUSTOM_CALL_TARGET, 16);
        let options = CompilationOptions::new(mesh).with_kernel_compiler_binding(binding);
        let definition = add_one_definition();
        assert_eq!(session.cached_program_count(), 0);
        let cold = session.compile_kernel(&definition, options.clone(), 16).unwrap();
        assert_eq!(session.cached_program_count(), 1);
        let cached = session.compile_kernel(&definition, options, 16).unwrap();
        assert_eq!(session.cached_program_count(), 1);
        assert_eq!(cold.report().semantic_digest(), cached.report().semantic_digest());
        assert_eq!(cold.report().provenance(), &["storage", "add"]);
        assert_eq!(cached.report().provenance(), cold.report().provenance());
        for (index, instruction) in definition.body().instructions().iter().enumerate() {
            assert_eq!(cached.definition().body().instructions()[index].provenance(), instruction.provenance());
        }
    }

    #[test]
    fn test_session_compile_kernel_inherits_session_binding() {
        let client = cpu_client(1);
        ensure_add_one_handler_registered(client).unwrap();
        let mesh = single_device_mesh(client);
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let add_one_definition = add_one_definition();
        let add_one_binding = cpu_binding(b"cpu-kernel-compiler", ADD_ONE_CUSTOM_CALL_TARGET, 16);
        let bindings = binding(1).with_kernel(&add_one_definition, add_one_binding.clone()).unwrap();
        let session = Session::builder()
            .client(client)
            .compilation_options(SessionCompilationOptions::new().with_kernel_compiler_binding(bindings.clone()))
            .build()
            .unwrap()
            .with_device_mesh(mesh.clone());

        let kernel = session.compile_kernel(&add_one_definition, CompilationOptions::new(mesh.clone()), 16).unwrap();
        assert_eq!(
            kernel.report().configuration_digest(),
            hex::encode(Sha256::digest(add_one_binding.configuration())),
        );

        // Assigning another kernel does not change the executable's identity.
        let changed = bindings.with_kernel(&definition(), binding(2)).unwrap();
        let loaded = session.load_kernel(&kernel, &changed, &mesh).unwrap();
        let input_bytes = [5.0f32, 6.0].into_iter().flat_map(f32::to_ne_bytes).collect::<Vec<_>>();
        let input = Array::from_host_buffer(&session, vector, mesh, None, input_bytes).unwrap();
        let outputs = loaded.execute(vec![input]).unwrap();
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![6.0f32, 7.0]);
    }

    #[test]
    fn test_session_compile_kernel_without_inputs() {
        let client = cpu_client(1);
        ensure_fill_constant_handler_registered(client);
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let zero_input_call = KernelCallOperation::new(
            Grid::empty(),
            vec![KernelParameter::whole_array(vector.clone(), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let zero_input_definition: KernelDefinition = KernelDefinition::trace(zero_input_call, |(references, _)| {
            let context = references[0].context();
            let constant = context.lift(ArrayIrValue::Array(CoreArray::vector(vec![7.0f32, 8.0])?))?;
            references[0].write(&constant)
        })
        .unwrap();
        let zero_input_binding = cpu_binding(b"cpu-kernel-compiler", FILL_CONSTANT_TARGET, 16);
        let zero_input_kernel = session
            .compile_kernel(
                &zero_input_definition,
                CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(zero_input_binding.clone()),
                16,
            )
            .unwrap();
        let zero_input_decoded = CompiledKernel::deserialize(&zero_input_kernel.serialize().unwrap(), 16).unwrap();
        let zero_input_loaded = session.load_kernel(&zero_input_decoded, &zero_input_binding, &mesh).unwrap();
        assert!(zero_input_loaded.input_types().is_empty());
        assert_eq!(zero_input_loaded.output_types(), std::slice::from_ref(&vector));
        let zero_input_outputs = zero_input_loaded.execute(vec![]).unwrap();
        assert_eq!(zero_input_outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![7.0f32, 8.0]);

        // A named mesh commits the output even when the mesh has only one device.
        let named_single_logical =
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let named_single_mesh = DeviceMesh::new(named_single_logical.clone(), mesh.devices().to_vec()).unwrap();
        let named_single_kernel = session
            .compile_kernel(
                &zero_input_definition,
                CompilationOptions::new(named_single_mesh.clone())
                    .with_kernel_compiler_binding(zero_input_binding.clone()),
                16,
            )
            .unwrap();
        let named_single_decoded = CompiledKernel::deserialize(&named_single_kernel.serialize().unwrap(), 16).unwrap();
        let named_single_loaded =
            session.load_kernel(&named_single_decoded, &zero_input_binding, &named_single_mesh).unwrap();
        let named_single_outputs = named_single_loaded.execute(vec![]).unwrap();
        assert_eq!(named_single_outputs.len(), 1);
        assert!(named_single_outputs[0].is_committed());
        assert_eq!(named_single_outputs[0].mesh(), &named_single_mesh);
        assert_eq!(named_single_outputs[0].r#type().sharding(), Some(&Sharding::replicated(named_single_logical, 1)));
        assert_eq!(named_single_outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![7.0f32, 8.0]);
    }

    #[test]
    fn test_session_compile_kernel_input_shardings() {
        let client = cpu_client(2);
        ensure_add_one_handler_registered(client).unwrap();
        let devices = client
            .addressable_devices()
            .unwrap()
            .into_iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let mesh = DeviceMesh::new(LogicalMesh::new(vec![]).unwrap(), vec![devices[0]]).unwrap();
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh);

        let vector = ArrayType::new_static(DataType::F32, [2]);
        let add_one_definition = add_one_definition();
        let add_one_binding = cpu_binding(b"cpu-kernel-compiler", ADD_ONE_CUSTOM_CALL_TARGET, 16);
        let two_device_logical =
            LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let two_device_mesh = DeviceMesh::new(two_device_logical.clone(), vec![devices[0], devices[1]]).unwrap();
        let replicated = Sharding::replicated(two_device_logical.clone(), 1);
        let sharded = Sharding::new(two_device_logical, vec![ShardingDimension::sharded(["x"])]).unwrap();

        assert!(matches!(
            session.compile_kernel(
                &add_one_definition,
                CompilationOptions::new(two_device_mesh.clone())
                    .with_kernel_compiler_binding(add_one_binding.clone())
                    .with_input_shardings(vec![sharded]),
                16,
            ),
            Err(CompiledKernelError::KernelCall(KernelCallError::Invalid { message }))
                if message == unbound_kernel_axis_message(0, "x"),
        ));

        // Type construction removes splits along auto axes. Compilation must reject the original placement request.
        let automatic = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Auto).unwrap()]).unwrap();
        let automatic_mesh = DeviceMesh::new(automatic.clone(), two_device_mesh.devices().to_vec()).unwrap();
        let split = Sharding::new(automatic, vec![ShardingDimension::sharded(["x"])]).unwrap();
        let options = CompilationOptions::new(automatic_mesh).with_kernel_compiler_binding(add_one_binding.clone());
        let retained = options.clone().with_input_placements(vec![Some(split.clone())].into());
        for options in [options.with_input_shardings(vec![split]), retained] {
            assert_eq!(
                session.compile_kernel(&add_one_definition, options, 16).unwrap_err(),
                CompiledKernelError::KernelCall(KernelCallError::Invalid {
                    message: unbound_kernel_axis_message(0, "x")
                }),
            );
        }

        let replicated_kernel = session
            .compile_kernel(
                &add_one_definition,
                CompilationOptions::new(two_device_mesh.clone())
                    .with_kernel_compiler_binding(add_one_binding.clone())
                    .with_input_shardings(vec![replicated.clone()]),
                16,
            )
            .unwrap();
        let replicated_decoded = CompiledKernel::deserialize(&replicated_kernel.serialize().unwrap(), 16).unwrap();
        let replicated_loaded = session.load_kernel(&replicated_decoded, &add_one_binding, &two_device_mesh).unwrap();
        assert_eq!(replicated_loaded.input_types(), &[vector.clone().with_sharding(replicated.clone()).unwrap()]);
        let replicated_input = Array::from_host_buffer(
            &session,
            vector.with_sharding(replicated.clone()).unwrap(),
            two_device_mesh,
            Some(replicated),
            [3.0f32, 4.0].into_iter().flat_map(f32::to_ne_bytes).collect::<Vec<_>>(),
        )
        .unwrap();
        let replicated_outputs = replicated_loaded.execute(vec![replicated_input]).unwrap();
        assert_eq!(replicated_outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![4.0f32, 5.0]);
    }

    #[test]
    fn test_session_compile_kernel_missing_binding() {
        let (session, mesh) = execution_session();
        assert!(matches!(
            session.compile_kernel(&definition(), CompilationOptions::new(mesh), 1),
            Err(CompiledKernelError::Invalid { message }) if message == "a compiler binding is required",
        ));
    }

    #[test]
    fn test_session_compile_kernel_verification_error() {
        let definition = mapping_assertion_definition();
        let (session, mesh) = execution_session();
        let expected = KernelInitializationError::QualificationLimit { programs: 2, maximum: 1 };
        assert!(matches!(
            session.compile_kernel(&definition, CompilationOptions::new(mesh), 1),
            Err(CompiledKernelError::Verification(error)) if *error == expected,
        ));
    }

    #[test]
    fn test_session_compile_kernel_rejects_profile_guided_optimization() {
        let (session, mesh) = execution_session();
        let options = CompilationOptions::new(mesh)
            .with_kernel_compiler_binding(binding(1))
            .with_profile_guided_optimization(ProfileGuidedOptimizationOptions::default());
        assert!(matches!(
            session.compile_kernel(&definition(), options, 1),
            Err(CompiledKernelError::Invalid { message })
                if message == "standalone kernel compilation does not support profile-guided optimization",
        ));
    }

    #[test]
    fn test_session_compile_kernel_rejects_unsupported_effects() {
        let (session, mesh) = execution_session();
        for effect in
            [EffectClass::OrderedIo, EffectClass::DeviceOrderedIo, EffectClass::UnorderedIo, EffectClass::OrderedState]
        {
            let effectful_definition = custom_call_definition(effect);
            let options = CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(binding(1));
            assert!(matches!(
                session.compile_kernel(&effectful_definition, options, 1),
                Err(CompiledKernelError::KernelCall(KernelCallError::UnsupportedEffect { effect: actual }))
                    if actual == effect,
            ));
        }
    }

    #[test]
    fn test_session_compile_kernel_rejects_unsupported_source() {
        // Ordered assertions pass the effect check, but custom calls have no portable source record.
        let definition = custom_call_definition(EffectClass::OrderedAssertion);
        let (session, mesh) = execution_session();
        let options = CompilationOptions::new(mesh).with_kernel_compiler_binding(binding(1));
        let expected = format!("kernel source serialization does not support `{CUSTOM_CALL_OPERATION_NAME}`");
        assert!(matches!(
            session.compile_kernel(&definition, options, 1),
            Err(CompiledKernelError::Serialization(error)) if error.to_string() == expected,
        ));
    }

    #[test]
    fn test_session_load_kernel() {
        let (session, mesh) = execution_session();
        let original = kernel_with_executable(&session, &mesh, DataType::I32, false, &binding(1));
        let decoded = CompiledKernel::deserialize(&original.serialize().unwrap(), 1).unwrap();
        let loaded = session.load_kernel(&decoded, &binding(1), &mesh).unwrap();
        assert_eq!(loaded.mesh(), &mesh);
        assert_eq!(loaded.effects, decoded.effects);
        assert_eq!(loaded.execution, decoded.manifest.execution);
        assert_eq!(
            loaded.identity,
            serde_json::to_vec(&(decoded.report().semantic_digest(), binding(1).configuration())).unwrap(),
        );
    }

    #[test]
    fn test_session_load_kernel_configuration() {
        let (session, mesh) = execution_session();
        assert!(matches!(
            session.load_kernel(&compiled_kernel(definition()), &binding(2), &mesh),
            Err(CompiledKernelError::Invalid { message }) if message == "compiler binding configuration mismatch",
        ));
    }

    #[test]
    fn test_session_load_kernel_live_facts() {
        let (session, mesh) = execution_session();
        assert!(matches!(
            session.load_kernel(&compiled_kernel(definition()), &binding(1), &mesh),
            Err(CompiledKernelError::Invalid { message }) if message == "live execution compatibility mismatch",
        ));
    }

    #[test]
    fn test_session_load_kernel_mesh_mismatch() {
        let client = cpu_client(2);
        let devices = client
            .addressable_devices()
            .unwrap()
            .into_iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let first_mesh = DeviceMesh::new(LogicalMesh::new(vec![]).unwrap(), vec![devices[0]]).unwrap();
        let second_mesh = DeviceMesh::new(LogicalMesh::new(vec![]).unwrap(), vec![devices[1]]).unwrap();
        let session = Session::builder().client(client).build().unwrap();
        let compiled = kernel_with_executable(&session, &first_mesh, DataType::I32, false, &binding(1));
        assert!(matches!(
            session.load_kernel(&compiled, &binding(1), &second_mesh),
            Err(CompiledKernelError::Invalid { message })
                if message == "loaded executable has an incompatible mesh or invocation boundary",
        ));
    }

    #[test]
    fn test_session_load_kernel_rejects_input_split_over_auto_axis() {
        let client = cpu_client(2);
        let mesh = two_device_mesh(client, MeshAxisType::Auto);
        let session = Session::builder().client(client).build().unwrap();
        let vector = replicated_vector_type(&mesh, 2);
        let split = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let options = CompilationOptions::new(mesh.clone()).with_input_shardings(vec![split.clone()]);
        let mut builder = ProgramBuilder::<Constant, Operation>::new();
        let input = builder.add_input(Type::Array(vector.clone()));
        let identity = builder
            .build::<Vec<Constant>, Vec<Constant>>(vec![input], vec![Placeholder], vec![Placeholder])
            .unwrap();
        let lowered = session.lower_program(&identity, 0, &options).unwrap();
        let compiled = session.compile_program(&lowered).unwrap();

        // The identity has the kernel's declared signature, but each device receives only one of the two elements.
        let types = std::slice::from_ref(&vector);
        assert!(compiled.matches_stateless_signature(types, types));
        assert_eq!(compiled.input_shardings(), vec![Some(split)]);
        let mut kernel = compiled_kernel(add_one_definition());
        kernel.executable = session.serialize_program(&compiled).unwrap().unwrap();
        kernel.manifest.execution = KernelExecutionFacts::from_target(session.target().unwrap(), &mesh)
            .unwrap()
            .execution_key()
            .unwrap();
        assert_eq!(
            session.load_kernel(&kernel, &binding(1), &mesh).unwrap_err(),
            CompiledKernelError::Invalid {
                message: "loaded executable has an incompatible mesh or invocation boundary".to_owned()
            },
        );
    }

    #[test]
    fn test_session_load_kernel_stateless_boundary() {
        let client = cpu_client(1);
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let expected = "loaded executable has an incompatible mesh or invocation boundary";

        let wrong_input = kernel_with_executable(&session, &mesh, DataType::F32, false, &binding(1));
        assert!(matches!(
            session.load_kernel(&wrong_input, &binding(1), &mesh),
            Err(CompiledKernelError::Invalid { message }) if message == expected,
        ));

        let captured = kernel_with_executable(&session, &mesh, DataType::I32, true, &binding(1));
        assert!(matches!(
            session.load_kernel(&captured, &binding(1), &mesh),
            Err(CompiledKernelError::Invalid { message }) if message == expected,
        ));

        // Reject executables with ordered or unordered I/O even when their array signatures match the definition.
        let (print_session, _) = session_with_print_capture(client).unwrap();
        for (label, effect) in [
            ("ordered", EffectClass::OrderedIo),
            ("device_ordered", EffectClass::DeviceOrderedIo),
            ("unordered", EffectClass::UnorderedIo),
        ] {
            let mut builder = ProgramBuilder::<Constant, Operation>::new();
            let input_atom = builder.add_input(Type::Array(ArrayType::scalar(DataType::I32)));
            builder
                .add_instruction(
                    PrintOperation::<ArrayType>::new(label).with_effect_class(effect),
                    Vec::new(),
                    vec![input_atom],
                    None,
                )
                .unwrap();
            let io_program = builder
                .build::<Vec<Constant>, Vec<Constant>>(vec![input_atom], vec![Placeholder], vec![Placeholder])
                .unwrap();
            let io_lowered =
                print_session.lower_program(&io_program, 0, &CompilationOptions::new(mesh.clone())).unwrap();
            let io_compiled = print_session.compile_program(&io_lowered).unwrap();
            let boundary_mapping = io_compiled.invocation().boundary_mapping();
            assert_eq!(boundary_mapping.has_ordered_io(), effect != EffectClass::UnorderedIo);
            assert_eq!(boundary_mapping.has_device_ordered_io(), effect == EffectClass::DeviceOrderedIo);
            assert_eq!(boundary_mapping.has_unordered_io(), effect == EffectClass::UnorderedIo);
            let mut io_kernel = compiled_kernel(definition());
            io_kernel.executable = print_session.serialize_program(&io_compiled).unwrap().unwrap();
            io_kernel.manifest.execution = KernelExecutionFacts::from_target(print_session.target().unwrap(), &mesh)
                .unwrap()
                .execution_key()
                .unwrap();
            assert!(matches!(
                print_session.load_kernel(&io_kernel, &binding(1), &mesh),
                Err(CompiledKernelError::Invalid { message }) if message == expected,
            ));
        }
    }

    #[test]
    fn test_loaded_kernel_session() {
        let loaded = loaded_identity();
        assert_eq!(loaded.session().device_mesh().unwrap(), &single_device_mesh(execution_client()));
    }

    #[test]
    fn test_loaded_kernel_mesh() {
        assert_eq!(loaded_identity().mesh(), &single_device_mesh(execution_client()));
    }

    #[test]
    fn test_loaded_kernel_input_types() {
        assert_eq!(loaded_identity().input_types(), &[ArrayType::scalar(DataType::I32)]);
    }

    #[test]
    fn test_loaded_kernel_output_types() {
        assert_eq!(loaded_identity().output_types(), &[ArrayType::scalar(DataType::I32)]);
    }

    #[test]
    fn test_loaded_kernel_bind() {
        let loaded = loaded_identity();
        let input = Array::from_host_buffer(
            loaded.session(),
            ArrayType::scalar(DataType::I32),
            loaded.mesh().clone(),
            None,
            17i32.to_ne_bytes(),
        )
        .unwrap();
        let bound = loaded.bind(vec![input]).unwrap();
        let outputs = bound.submit().r#await().unwrap();
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<i32>().unwrap(), vec![17]);
    }

    #[test]
    fn test_loaded_kernel_execute() {
        let loaded = loaded_identity();
        let input = Array::from_host_buffer(
            loaded.session(),
            ArrayType::scalar(DataType::I32),
            loaded.mesh().clone(),
            None,
            23i32.to_ne_bytes(),
        )
        .unwrap();
        let outputs = loaded.execute(vec![input]).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].r#type().data_type(), DataType::I32);
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<i32>().unwrap(), vec![23]);
    }

    #[test]
    fn test_loaded_kernel_execute_async() {
        let loaded = loaded_identity();
        let input = Array::from_host_buffer(
            loaded.session(),
            ArrayType::scalar(DataType::I32),
            loaded.mesh().clone(),
            None,
            29i32.to_ne_bytes(),
        )
        .unwrap();
        let execution = loaded.execute_async(vec![input]).unwrap();
        execution.fence().block_until_ready().unwrap();
        assert_eq!(execution.output().len(), 1);
        assert_eq!(execution.output()[0].r#type().data_type(), DataType::I32);
        let bytes = execution.output()[0]
            .addressable_shards()
            .next()
            .unwrap()
            .buffer()
            .unwrap()
            .copy_to_host(None)
            .unwrap()
            .r#await()
            .unwrap();
        assert_eq!(i32::from_ne_bytes(bytes.as_slice().try_into().unwrap()), 29);
    }

    #[test]
    fn test_loaded_kernel_execute_async_invalid_input_count() {
        let loaded = loaded_identity();
        assert_eq!(
            loaded.execute_async(vec![]).map(|_| ()),
            Err(CompiledKernelError::Xla(Error::from(ProgramError::InvalidInputCount { expected: 1, actual: 0 }))),
        );
    }

    #[test]
    fn test_loaded_kernel_distributed_parts() {
        let loaded = loaded_identity();
        let (session, input_types, mesh, identity, execution) = loaded.distributed_parts();
        assert!(std::ptr::eq(session, loaded.session()));
        assert_eq!(input_types, loaded.input_types());
        assert_eq!(mesh, loaded.mesh());
        assert_eq!(identity, loaded.identity.as_slice());
        assert_eq!(execution, &loaded.execution);
    }

    #[test]
    fn test_loaded_kernel_validate_distributed_effects() {
        let mut loaded = loaded_identity();
        assert_eq!(loaded.validate_distributed_effects(), Ok(()));
        for effect in
            [EffectClass::OrderedIo, EffectClass::DeviceOrderedIo, EffectClass::UnorderedIo, EffectClass::OrderedState]
        {
            loaded.effects = Effects::new(EffectClasses::single(effect), vec![]).unwrap().summary();
            assert!(matches!(
                loaded.validate_distributed_effects(),
                Err(CompiledKernelError::KernelCall(KernelCallError::UnsupportedEffect { effect: actual }))
                    if actual == effect,
            ));
        }
        loaded.effects = Effects::new(EffectClasses::single(EffectClass::OrderedAssertion), vec![]).unwrap().summary();
        assert_eq!(loaded.validate_distributed_effects(), Ok(()));
    }

    #[test]
    fn test_loaded_kernel_debug() {
        let loaded = loaded_identity();
        let mesh = loaded.mesh();
        let scalar = ArrayType::scalar(DataType::I32);
        assert_eq!(
            format!("{loaded:?}"),
            format!("LoadedKernel {{ mesh: {mesh:?}, input_types: [{scalar:?}], output_types: [{scalar:?}], .. }}"),
        );
    }
}
