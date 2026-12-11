//! Ahead-of-time (AOT) kernel compilation, serialization, and loading for XLA.
//!
//! [`KernelAotBundle`] packages a verified portable [`KernelDefinition`], its selected StableHLO, a typed
//! [`KernelCompilationReport`], live device and compiler compatibility metadata, and the serialized XLA executable
//! into a single relocatable artifact with a versioned SHA-256 envelope checksum. No filesystem path or runtime
//! pointer participates in bundle identity.
//!
//! Call [`KernelAotBundle::compile`] to verify, stage, lower, compile through the session's compilation cache,
//! analyze, and package a capture-free portable kernel, including zero-input kernels with only write-only outputs.
//! Call [`KernelAotBundle::to_bytes`] and [`KernelAotBundle::from_bytes`] to encode and decode the bounded wire
//! format. Call [`KernelAotBundle::load`] to check the supplied [`KernelCompilerBinding`] configuration and live
//! [`KernelExecutionFacts`] before decoding the native executable, then verify the target mesh and stateless boundary
//! contract before returning a [`LoadedKernel`]. [`LoadedKernel::execute`] and [`LoadedKernel::execute_async`] then
//! invoke the loaded executable through the session without invoking the kernel compiler.
//!
//! Load bundles only from trusted sources, because envelope checksums detect corruption rather than authenticating a
//! producer. Errors across this lifecycle are reported as [`KernelAotError`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{Debug, Formatter};
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ryft_core::{
    AnalyzableCompilationDomain, ArrayType, CompilationCacheDomain, DeviceMesh, EffectsSummary, ExecutableFunction,
    Placeholder,
};
use ryft_kernels::{KernelDefinition, KernelInitializationError, VerifiedKernel};
use ryft_pjrt::Execution;
use serde::{Deserialize, Serialize};
use serde_json::Error as JsonError;
use sha2::{Digest, Sha256};

use crate::kernels::staging::{KernelCompilerBinding, KernelExecutionFacts, kernel_program};
use crate::kernels::{
    KernelCallError, validate_kernel_effects, validate_kernel_input_sharding, validate_kernel_sharding,
};
use crate::{
    Array, CompilationAnalysis, CompilationOptions, CompiledProgram, Error, Session, Type, encode_bounded_metadata,
    with_input_shardings,
};

// TODO(eaplatanios): Review this module.

/// Represents errors produced while creating, serializing, or loading a [`KernelAotBundle`] or invoking a
/// [`LoadedKernel`]. Converting to [`Error`] unwraps [`Self::Xla`] and boxes the other variants in
/// [`Error::KernelAot`]. Serialization errors compare by identity and are shared by clones of the error.
#[derive(Clone, Debug, thiserror::Error)]
pub enum KernelAotError {
    #[error("invalid kernel AOT bundle: {message}")]
    Invalid { message: String },

    #[error(transparent)]
    Serialization(Arc<JsonError>),

    #[error("invalid kernel AOT bundle: {0}")]
    Verification(#[source] Box<KernelInitializationError>),

    #[error(transparent)]
    KernelCall(#[from] KernelCallError),

    #[error(transparent)]
    Xla(#[from] Error),
}

impl From<JsonError> for KernelAotError {
    fn from(error: JsonError) -> Self {
        Self::Serialization(Arc::new(error))
    }
}

impl From<KernelInitializationError> for KernelAotError {
    fn from(error: KernelInitializationError) -> Self {
        Self::Verification(Box::new(error))
    }
}

impl From<KernelAotError> for Error {
    fn from(error: KernelAotError) -> Self {
        match error {
            KernelAotError::Xla(error) => error,
            error => Self::KernelAot(Box::new(error)),
        }
    }
}

impl PartialEq for KernelAotError {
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

impl Eq for KernelAotError {}

impl Hash for KernelAotError {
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

/// Timings and compiler diagnostics correlated with one exact kernel definition.
///
/// Lowering includes kernel compilation, and XLA compilation includes the ordinary executable cache lookup. These are
/// host wall times, not device launch durations. PJRT's [`CompilationAnalysis`] retains optional counters and raw
/// properties. Unsupported backend measurements (e.g., register usage, spills, or occupancy) remain absent and must
/// not be inferred from other memory counters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KernelCompilationReport {
    /// SHA-256 of the canonical semantic identity.
    semantic_digest: String,

    /// SHA-256 of the identity of the selected compiler, target, options, and custom call adapter.
    configuration_digest: String,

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

    /// Returns the SHA-256 of the identity of the selected compiler, target, options, and custom call adapter.
    #[inline]
    pub fn configuration_digest(&self) -> &str {
        &self.configuration_digest
    }

    /// Returns the deduplicated instruction provenance descriptions, in source order.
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

/// Relocatable, validated source and executable bundle. No path or runtime pointer is an artifact identifier.
#[derive(Clone, Debug)]
pub struct KernelAotBundle {
    /// Decoded canonical source, which callers cannot mutate behind its executable.
    definition: KernelDefinition,

    /// Verified effect summary derived from [`VerifiedKernel::effects`] during compilation or decoding.
    effects: EffectsSummary,

    /// Exact transport bytes, already validated, for source and diagnostic provenance.
    source: Vec<u8>,

    /// Existing XLA persistence envelope, including native backend resources.
    executable: Vec<u8>,

    /// Compatibility and inspection data protected by the outer checksum.
    manifest: Manifest,
}

impl KernelAotBundle {
    /// Bundle schema independent of the core source and XLA executable schemas, each validated by its owner.
    const MAGIC: &[u8; 8] = b"RYFTKA01";

    /// Maximum total size of an accepted or exported bundle, including source, metadata, and executable.
    const MAXIMUM_BYTES: usize = 256 * 1024 * 1024;

    /// Maximum encoded source and metadata section sizes, checked before their JSON decoders run.
    const MAXIMUM_JSON_BYTES: usize = 64 * 1024 * 1024;

    /// Magic, three section lengths, and SHA-256 over all section lengths and contents.
    const HEADER_BYTES: usize = 8 + 3 * 8 + 32;

    /// Compiles a capture-free portable kernel using ordinary XLA staging, caching, analysis, and persistence.
    ///
    /// Core verification, effect validation, source serialization, and sharding validation precede compiler
    /// invocation. `options` must select a kernel compiler (or inherit one from `session`) and cannot enable
    /// profile-guided optimization. Zero-input kernels (e.g., kernels with only write-only parameters) are supported.
    /// Unsupported source codecs or PJRT serialization return explicit errors, and no fallback is selected.
    /// `maximum_programs` bounds source verification rather than native compilation, so adapter compiler deadlines
    /// remain active.
    ///
    /// # Errors
    ///
    /// Returns [`KernelAotError::Verification`] if source verification fails, [`KernelAotError::KernelCall`] if the
    /// kernel declares unsupported effects or invalid input shardings, [`KernelAotError::Serialization`] if source or
    /// manifest encoding fails, [`KernelAotError::Invalid`] if required options, serialization support, or bundle size
    /// bounds are not met, or [`KernelAotError::Xla`] if staging, lowering, compilation, analysis, or serialization
    /// fails.
    pub fn compile(
        definition: &KernelDefinition,
        session: &Session,
        options: CompilationOptions,
        maximum_programs: usize,
    ) -> Result<Self, KernelAotError> {
        let verified = VerifiedKernel::new(definition, maximum_programs)?;
        let effects = verified.effects();
        validate_kernel_effects(&effects)?;
        if options.profile_guided_optimization().is_some() {
            return Err(Self::invalid("ahead-of-time compilation options cannot enable profile-guided optimization"));
        }
        let source = serde_json::to_vec(definition)?;
        if source.len() > Self::MAXIMUM_JSON_BYTES {
            return Err(Self::invalid("source exceeds the bundle size limit"));
        }
        let binding = options
            .kernel_compiler_binding()
            .or_else(|| session.compilation_options().kernel_compiler_binding())
            .ok_or_else(|| Self::invalid("a compiler binding is required"))?;
        let configuration = binding.configuration().to_vec();
        let facts = KernelExecutionFacts::from_target(session.target()?, options.mesh())?;
        let execution = facts.configuration_key()?;

        let sharded_input_types =
            with_input_shardings(definition.operation().input_types(), options.input_shardings())?;
        let input_array_types = sharded_input_types
            .iter()
            .map(|r#type| <&ArrayType>::try_from(r#type).cloned())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| Self::invalid(error.to_string()))?;
        let empty_bound_axes = BTreeMap::new();
        validate_kernel_sharding(&input_array_types, &empty_bound_axes)?;
        if let Some(shardings) = options.input_shardings() {
            for (index, sharding) in shardings.iter().enumerate() {
                validate_kernel_input_sharding(index, sharding, &empty_bound_axes)?;
            }
        }

        let start = Instant::now();
        let program = kernel_program(definition, sharded_input_types.clone()).map_err(Error::from)?;
        // The mesh of `options` is the mesh that the kernel is compiled for, so a named mesh commits the outputs.
        let lowered = session
            .lower_program_invocation(&program, 0, &options, None, true)?
            .with_target_identity(session.target()?)?;
        let stable_hlo = lowered.stable_hlo();
        // The printed module is already a lower bound on the encoded JSON section. An embedded binary image
        // can fit its runtime contract and exceed this limit after MLIR escapes its bytes.
        if stable_hlo.len() > Self::MAXIMUM_JSON_BYTES {
            return Err(Self::invalid("encoded JSON section exceeds the size limit"));
        }
        let stable_hlo = stable_hlo.to_owned();
        let lowering_duration = start.elapsed();

        let start = Instant::now();
        let compiled = session.compilation_cache().compile(session, &lowered)?;
        let compilation_duration = start.elapsed();

        let executable = session
            .serialize_program(compiled.as_ref())?
            .ok_or_else(|| Self::invalid("the plugin does not support executable serialization"))?;
        let executable_function = ExecutableFunction::<Session, Vec<Type>, Vec<Type>>::new(
            Arc::clone(&compiled),
            Vec::new(),
            sharded_input_types,
            vec![Placeholder; compiled.output_types().len()],
        );
        let analysis = session.analyze(&executable_function)?;

        let semantic_digest = Self::semantic_digest(definition)?;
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
            configuration_digest: hex::encode(Sha256::digest(&configuration)),
            provenance,
            lowering_duration,
            compilation_duration,
            analysis,
        };
        let manifest = Manifest { configuration, execution, semantic_digest, stable_hlo, report };
        Self::validate_bundle_sizes(&manifest, &source, &executable)?;
        Ok(Self { definition: definition.clone(), effects, source, executable, manifest })
    }

    /// Decodes a bundle of bounded size and revalidates its checksum, canonical source, verified effects, semantic
    /// identity, and report configuration identity. Native executable loading occurs only in [`Self::load`], after
    /// checking live compatibility.
    ///
    /// # Errors
    ///
    /// Returns [`KernelAotError::Invalid`] if the schema, size, checksum, section boundaries, semantic digest, or
    /// report configuration digest do not match, [`KernelAotError::Serialization`] if manifest or source JSON decoding
    /// fails, [`KernelAotError::Verification`] if source verification fails, or [`KernelAotError::KernelCall`] if the
    /// kernel declares unsupported effects.
    pub fn from_bytes(bytes: &[u8], maximum_programs: usize) -> Result<Self, KernelAotError> {
        if bytes.len() < Self::HEADER_BYTES || bytes.len() > Self::MAXIMUM_BYTES || &bytes[..8] != Self::MAGIC {
            return Err(Self::invalid("unsupported schema or bundle size"));
        }
        let expected: [u8; 32] = bytes[32..64].try_into().unwrap();
        let mut hash = Sha256::new();
        hash.update(&bytes[8..32]);
        hash.update(&bytes[64..]);
        if hash.finalize().as_slice() != expected {
            return Err(Self::invalid("bundle checksum mismatch"));
        }
        let mut offset = Self::HEADER_BYTES;
        let mut sections = Vec::with_capacity(3);
        for start in [8, 16, 24] {
            let length = usize::try_from(u64::from_le_bytes(bytes[start..start + 8].try_into().unwrap()))
                .map_err(|_| Self::invalid("section length is not addressable"))?;
            let end = offset
                .checked_add(length)
                .filter(|end| *end <= bytes.len())
                .ok_or_else(|| Self::invalid("section exceeds the bundle boundary"))?;
            sections.push(&bytes[offset..end]);
            offset = end;
        }
        if offset != bytes.len() || sections.iter().any(|section| section.is_empty()) {
            return Err(Self::invalid("empty section or trailing bundle bytes"));
        }
        if sections[0].len() > Self::MAXIMUM_JSON_BYTES || sections[1].len() > Self::MAXIMUM_JSON_BYTES {
            return Err(Self::invalid("encoded JSON section exceeds the size limit"));
        }
        let manifest: Manifest = serde_json::from_slice(sections[0])?;
        let definition: KernelDefinition = serde_json::from_slice(sections[1])?;
        let verified = VerifiedKernel::new(&definition, maximum_programs)?;
        let effects = verified.effects();
        validate_kernel_effects(&effects)?;
        let semantic_digest = Self::semantic_digest(&definition)?;
        if manifest.semantic_digest != semantic_digest || manifest.report.semantic_digest != semantic_digest {
            return Err(Self::invalid("source semantic identity mismatch"));
        }
        if manifest.report.configuration_digest != hex::encode(Sha256::digest(&manifest.configuration)) {
            return Err(Self::invalid("report configuration identity mismatch"));
        }
        Ok(Self { definition, effects, source: sections[1].to_vec(), executable: sections[2].to_vec(), manifest })
    }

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

    /// Encodes the complete bundle with a versioned checksum. No external artifact paths are required.
    ///
    /// # Errors
    ///
    /// Returns [`KernelAotError::Invalid`] if any section is empty or exceeds the bundle size limits, or
    /// [`KernelAotError::Serialization`] if bounded manifest encoding fails.
    pub fn to_bytes(&self) -> Result<Vec<u8>, KernelAotError> {
        let (manifest, size) = Self::validate_bundle_sizes(&self.manifest, &self.source, &self.executable)?;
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
        let mut hash = Sha256::new();
        hash.update(&bytes[8..32]);
        hash.update(&bytes[64..]);
        bytes[32..64].copy_from_slice(&hash.finalize());
        Ok(bytes)
    }

    /// Loads the serialized executable through the existing XLA persistence decoder after checking the compiler
    /// binding configuration and live execution facts, then validates the target mesh and stateless boundary contract
    /// before returning a [`LoadedKernel`].
    ///
    /// The binding is used only for identity, and its compiler is never called. The mesh must name the intended live
    /// devices in the same order. XLA additionally validates its build identity, flags, platform, and executable ABI.
    ///
    /// # Errors
    ///
    /// Returns [`KernelAotError::Invalid`] if the binding configuration, live execution facts, deserialization
    /// support, mesh, or stateless executable boundary does not match the bundle, [`KernelAotError::KernelCall`] if
    /// live execution facts cannot be gathered, [`KernelAotError::Serialization`] if identity encoding fails, or
    /// [`KernelAotError::Xla`] if session target inspection or executable decoding fails.
    pub fn load(
        &self,
        session: &Session,
        binding: &KernelCompilerBinding,
        mesh: &DeviceMesh,
    ) -> Result<LoadedKernel, KernelAotError> {
        if binding.configuration() != self.manifest.configuration {
            return Err(Self::invalid("compiler binding configuration mismatch"));
        }
        let facts = KernelExecutionFacts::from_target(session.target()?, mesh)?;
        if facts.configuration_key()? != self.manifest.execution {
            return Err(Self::invalid("live execution compatibility mismatch"));
        }
        // A bundle has no lowering to bind the executable to, so it loads the stored contract with its own devices,
        // which the mesh check below compares with `mesh`.
        let program = session.load_compiled_program(&self.executable)?.ok_or_else(|| {
            Self::invalid("the plugin does not support executable deserialization or rejected the stored executable")
        })?;
        let boundary_mismatch = || Self::invalid("loaded executable boundary differs from the kernel bundle");
        let boundary_mapping = program.invocation().boundary_mapping();
        if program.invocation().mesh() != mesh
            || boundary_mapping.has_ordered_io()
            || boundary_mapping.has_unordered_io()
        {
            return Err(boundary_mismatch());
        }
        let inputs = Self::expected_input_types(&self.definition, program.invocation().logical_input_types(), mesh)?;
        let outputs = Self::expected_output_types(&self.definition, program.invocation().output_types(), mesh)?;
        if !program.matches_stateless_signature(&inputs, &outputs) {
            return Err(boundary_mismatch());
        }
        Ok(LoadedKernel {
            session: session.clone(),
            program: Arc::new(program),
            identity: serde_json::to_vec(&(&self.manifest.semantic_digest, &self.manifest.configuration))?,
            execution: self.manifest.execution.clone(),
            effects: self.effects,
        })
    }

    /// Validates section non-emptiness and size bounds, returning the bounded JSON encoding of `manifest` and the
    /// total serialized bundle size in bytes.
    fn validate_bundle_sizes(
        manifest: &Manifest,
        source: &[u8],
        executable: &[u8],
    ) -> Result<(String, usize), KernelAotError> {
        if source.is_empty() || executable.is_empty() {
            return Err(Self::invalid("empty bundle section"));
        }
        let oversized = || Self::invalid("encoded JSON section exceeds the size limit");
        if source.len() > Self::MAXIMUM_JSON_BYTES {
            return Err(oversized());
        }
        let manifest = encode_bounded_metadata(manifest, Self::MAXIMUM_JSON_BYTES)?.ok_or_else(oversized)?;
        if manifest.is_empty() {
            return Err(Self::invalid("empty bundle section"));
        }
        let size = [manifest.len(), source.len(), executable.len()]
            .into_iter()
            .try_fold(Self::HEADER_BYTES, |size, length| size.checked_add(length))
            .filter(|size| *size <= Self::MAXIMUM_BYTES)
            .ok_or_else(|| Self::invalid("bundle exceeds the size limit"))?;
        Ok((manifest, size))
    }

    /// Derives the expected logical input types for `definition` on `mesh`, permitting replicated shardings on `mesh`
    /// that match `actual_inputs`.
    fn expected_input_types(
        definition: &KernelDefinition,
        actual_inputs: &[ArrayType],
        mesh: &DeviceMesh,
    ) -> Result<Vec<ArrayType>, KernelAotError> {
        let definition_inputs = definition
            .operation()
            .input_types()
            .into_iter()
            .map(|value| <&ArrayType>::try_from(&value).cloned())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| Self::invalid(error.to_string()))?;
        let boundary_mismatch = || Self::invalid("loaded executable boundary differs from the kernel bundle");
        if actual_inputs.len() != definition_inputs.len() {
            return Err(boundary_mismatch());
        }
        let empty_bound_axes = BTreeMap::new();
        definition_inputs
            .into_iter()
            .zip(actual_inputs)
            .enumerate()
            .map(|(index, (expected, actual))| match actual.sharding() {
                None => Ok(expected),
                Some(sharding)
                    if sharding.mesh() == mesh.logical_mesh()
                        && validate_kernel_input_sharding(index, sharding, &empty_bound_axes).is_ok() =>
                {
                    expected.with_sharding(sharding.clone()).map_err(|_| boundary_mismatch())
                }
                Some(_) => Err(boundary_mismatch()),
            })
            .collect()
    }

    /// Derives the expected public output types for `definition` on `mesh`, permitting valid shardings on `mesh` that
    /// match `actual_outputs`.
    fn expected_output_types(
        definition: &KernelDefinition,
        actual_outputs: &[ArrayType],
        mesh: &DeviceMesh,
    ) -> Result<Vec<ArrayType>, KernelAotError> {
        let definition_outputs = definition
            .operation()
            .output_types()
            .into_iter()
            .map(|value| <&ArrayType>::try_from(&value).cloned())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| Self::invalid(error.to_string()))?;
        let boundary_mismatch = || Self::invalid("loaded executable boundary differs from the kernel bundle");
        if actual_outputs.len() != definition_outputs.len() {
            return Err(boundary_mismatch());
        }
        definition_outputs
            .into_iter()
            .zip(actual_outputs)
            .map(|(expected, actual)| match actual.sharding() {
                None => Ok(expected),
                Some(sharding) if sharding.mesh() == mesh.logical_mesh() => {
                    expected.with_sharding(sharding.clone()).map_err(|_| boundary_mismatch())
                }
                Some(_) => Err(boundary_mismatch()),
            })
            .collect()
    }

    /// Computes the canonical source identity independently of its transport encoding and diagnostic provenance.
    fn semantic_digest(definition: &KernelDefinition) -> Result<String, KernelAotError> {
        Ok(hex::encode(Sha256::digest(definition.semantic_key().map_err(|error| Self::invalid(error.to_string()))?)))
    }

    /// Constructs an exact diagnostic owned by the bundle.
    fn invalid(message: impl Into<String>) -> KernelAotError {
        KernelAotError::Invalid { message: message.into() }
    }
}

/// A kernel loaded ahead of time, using the existing XLA session and the fence over the whole execution.
#[derive(Clone)]
pub struct LoadedKernel {
    /// Session owning native runtime resources and the ordinary invocation and effect policy.
    session: Session,

    /// Existing PJRT executable and its validated invocation metadata.
    program: Arc<CompiledProgram>,

    /// Exact identity of the source and the compiler binding, used by distributed preflight.
    identity: Vec<u8>,

    /// Live plugin and local topology identity checked by the AOT loader.
    execution: Vec<u8>,

    /// Verified source effects, retained for stricter functional distributed admission.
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

    /// Submits ordinary array inputs and blocks until the whole execution completes, returning its output arrays.
    /// Pending uploads, input retention, aliases, and device failures use XLA's canonical invocation path.
    ///
    /// # Errors
    ///
    /// Returns [`KernelAotError::Xla`] if input validation, submission, or execution fails.
    pub fn execute(&self, inputs: Vec<Array>) -> Result<Vec<Array>, KernelAotError> {
        self.execute_async(inputs)?.block_until_ready().map_err(|error| Error::from(error).into())
    }

    /// Submits ordinary array inputs and returns the [`Execution`] handle that carries the completion. Pending
    /// uploads, input retention, aliases, and device failures use XLA's canonical invocation path.
    ///
    /// # Errors
    ///
    /// Returns [`KernelAotError::Xla`] if input validation or submission fails.
    pub fn execute_async(&self, inputs: Vec<Array>) -> Result<Execution<Vec<Array>>, KernelAotError> {
        Ok(self.session.execute_async_using_arrays(&self.program, inputs)?)
    }

    /// Borrows the existing session, canonical boundary, and identities for execution coordinated by the host.
    pub(crate) fn distributed_parts(&self) -> (&Session, &[ArrayType], &DeviceMesh, &[u8], &[u8]) {
        let invocation = self.program.invocation();
        (&self.session, invocation.logical_input_types(), invocation.mesh(), &self.identity, &self.execution)
    }

    /// Rejects external effects that cannot be rolled back by discarding functional outputs.
    pub(crate) fn validate_distributed_effects(&self) -> Result<(), KernelAotError> {
        validate_kernel_effects(&self.effects)?;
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

/// Private, versioned bundle metadata. Binary source and executable sections avoid expanding bytes into JSON arrays.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    /// Exact compiler binding configuration, without querying its compiler installation.
    configuration: Vec<u8>,

    /// Exact live platform, plugin, and selected device facts.
    execution: Vec<u8>,

    /// Canonical semantic digest, checked after decoding the source.
    semantic_digest: String,

    /// StableHLO emitted by the ordinary lowering, including selected artifacts and source locations.
    stable_hlo: String,

    /// Typed compilation report retained for offline inspection and validated against the source semantic digest.
    report: KernelCompilationReport,
}

#[cfg(test)]
pub(super) mod tests {
    use std::collections::HashMap;
    use std::convert::Infallible;
    use std::sync::OnceLock;

    use pretty_assertions::assert_eq;
    use ryft_core::{
        AddOperation, Array as CoreArray, ArrayIrValue, ArrayOperation, CompilationTracer, Context,
        CustomCallOperation, DataType, Device, EffectClass, EffectClasses, Effects, Error as CoreError, LogicalMesh,
        MeshAxis, MeshAxisType, PrintOperation, ProgramBuilder, ProgramError, ProvenanceScope, ReferenceRead,
        ReferenceWrite, Sharding, ShardingDimension, StagedFunction, Typed,
    };
    use ryft_kernels::{
        Grid, KernelCallOperation, KernelCompilationError, KernelCompiler, KernelOperation as PortableKernelOperation,
        KernelParameterAccess, KernelSchedule, whole_array_parameter,
    };
    use ryft_pjrt::extensions::ffi::{
        FfiError, FfiExecutionStage, FfiHandler, FfiHandlerTraits, FfiOutput, FfiTypeId, XLA_FFI_CallFrame,
        XLA_FFI_Error, XLA_FFI_Handler,
    };
    use ryft_pjrt::{Client, Error as PjrtError};
    use serde_json::Value as JsonValue;

    use crate::kernels::staging::KernelTarget;
    use crate::kernels::tests::{binding, definition, mapping_assertion_definition};
    use crate::kernels::{KernelCustomCallAdapter, handle_ffi_call, unbound_kernel_axis_message};
    use crate::tests::{
        ADD_ONE_CUSTOM_CALL_TARGET, cpu_client, ensure_add_one_handler_registered, execution_client, hash_of,
        session_with_print_capture,
    };
    use crate::{Constant, FromPjrt, Operation, ProfileGuidedOptimizationOptions, SessionCompilationOptions, Value};

    use super::*;

    /// Target name for the nullary CPU FFI test handler that writes `[7.0, 8.0]` into its single output buffer.
    const FILL_CONSTANT_TARGET: &str = "ryft.test.aot_fill_constant";

    /// Registers the [`FILL_CONSTANT_TARGET`] CPU FFI handler once per process.
    fn ensure_fill_constant_handler_registered(client: &Client<'_>) {
        static REGISTRATION: OnceLock<()> = OnceLock::new();

        unsafe extern "C" fn fill_constant_handler(call_frame: *mut XLA_FFI_CallFrame) -> *mut XLA_FFI_Error {
            // SAFETY: XLA owns `call_frame` for this invocation and ensures the output buffer matches its declared
            // static `f32[2]` signature.
            unsafe {
                handle_ffi_call(call_frame, FfiTypeId::default(), |frame| {
                    if frame.stage() != FfiExecutionStage::Execution {
                        return Ok(());
                    }
                    if frame.input_count() != 0 {
                        return Err(FfiError::invalid_argument("expected no inputs"));
                    }
                    let FfiOutput::Buffer { buffer: output } = frame.output(0)?;
                    let length = output.dimensions().iter().product::<i64>() as usize;
                    if length != 2 {
                        return Err(FfiError::invalid_argument("expected a two-element output buffer"));
                    }
                    // SAFETY: The runtime owns the live output buffer for the call and `length == 2` matches
                    // `[f32; 2]`.
                    let values = std::slice::from_raw_parts_mut(output.data() as *mut f32, length);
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
            semantic_digest: KernelAotBundle::semantic_digest(definition).unwrap(),
            configuration_digest: hex::encode(Sha256::digest(configuration)),
            provenance: Vec::new(),
            lowering_duration: Duration::from_millis(1),
            compilation_duration: Duration::from_millis(2),
            analysis: empty_analysis(),
        }
    }

    /// Builds bytes intended only for transport. The opaque executable is never submitted to a native decoder.
    fn bundle() -> KernelAotBundle {
        let definition = definition();
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let configuration = binding(1).configuration().to_vec();
        let semantic_digest = KernelAotBundle::semantic_digest(&definition).unwrap();
        let report = report_for(&definition, &configuration);
        KernelAotBundle {
            source: serde_json::to_vec(&definition).unwrap(),
            effects: verified.effects(),
            manifest: Manifest {
                configuration,
                execution: b"fixture execution facts".to_vec(),
                semantic_digest,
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

    /// Compiles a real ordinary CPU executable to isolate the AOT loader's stateless boundary checks.
    /// This fixture does not claim execution of a mock adapter's custom call.
    pub(in crate::kernels) fn executable_bundle(
        session: &Session,
        mesh: &DeviceMesh,
        data_type: DataType,
        capture: bool,
        compiler: &KernelCompilerBinding,
    ) -> KernelAotBundle {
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
        let mut bundle = bundle();
        bundle.manifest.configuration = compiler.configuration().to_vec();
        bundle.manifest.report.configuration_digest = hex::encode(Sha256::digest(compiler.configuration()));
        bundle.executable = session.serialize_program(compiled.program()).unwrap().unwrap();
        bundle.manifest.execution = KernelExecutionFacts::from_target(session.target().unwrap(), mesh)
            .unwrap()
            .configuration_key()
            .unwrap();
        bundle
    }

    #[test]
    fn test_kernel_aot_error() {
        let invalid = KernelAotError::Invalid { message: "bad bundle".into() };
        let other_invalid = KernelAotError::Invalid { message: "other bundle".into() };
        let serialization = KernelAotError::from(serde_json::from_str::<JsonValue>("{").unwrap_err());
        let other_serialization = KernelAotError::from(serde_json::from_str::<JsonValue>("{").unwrap_err());
        let verification =
            KernelAotError::from(KernelInitializationError::QualificationLimit { programs: 2, maximum: 1 });
        let kernel_call = KernelAotError::from(KernelCallError::UnsupportedEffect { effect: EffectClass::OrderedIo });
        let xla = KernelAotError::from(Error::from(ProgramError::PoisonedValue));

        assert_eq!(invalid.to_string(), "invalid kernel AOT bundle: bad bundle");
        assert!(serialization.to_string().contains("EOF"));
        assert_eq!(
            verification.to_string(),
            "invalid kernel AOT bundle: kernel qualification requires 2 programs, exceeding the limit 1",
        );
        assert_eq!(kernel_call.to_string(), "kernel custom call does not support external effect `ordered_io`");
        assert_eq!(xla.to_string(), ProgramError::PoisonedValue.to_string());
        assert!(format!("{invalid:?}").contains("Invalid"));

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
    fn test_kernel_aot_error_roundtrip() {
        let core = Error::from(KernelAotError::from(Error::from(ProgramError::PoisonedValue)));
        assert!(matches!(
            core,
            Error::Core(core_error) if matches!(
                core_error.as_ref(),
                CoreError::Program(ProgramError::PoisonedValue),
            ),
        ));

        let pjrt =
            Error::from(KernelAotError::from(Error::from(PjrtError::invalid_argument("invalid AOT runtime input"))));
        assert!(matches!(
            pjrt,
            Error::Pjrt(PjrtError::InvalidArgument { ref message, .. }) if message == "invalid AOT runtime input",
        ));

        let aot = Error::from(KernelAotError::Invalid { message: "invalid AOT bundle".into() });
        assert_eq!(aot.to_string(), "invalid kernel AOT bundle: invalid AOT bundle");
        let roundtrip = Error::from(KernelAotError::from(aot.clone()));
        let roundtrip = Error::from(KernelAotError::from(roundtrip));
        assert_eq!(roundtrip, aot);
        assert!(matches!(
            roundtrip,
            Error::KernelAot(error) if matches!(
                error.as_ref(),
                KernelAotError::Invalid { message } if message == "invalid AOT bundle",
            ),
        ));
    }

    #[test]
    fn test_kernel_aot_bundle_compile() {
        /// Test kernel target that admits all CPU execution facts.
        struct CpuTarget;

        impl KernelTarget for CpuTarget {
            fn admit_execution(&self, facts: &KernelExecutionFacts) -> Result<(), KernelCallError> {
                let _ = facts;
                Ok(())
            }
        }

        /// Test kernel compiler that produces a unit compilation artifact for [`CpuTarget`].
        struct CpuCompiler;

        impl KernelCompiler for CpuCompiler {
            type Target = CpuTarget;
            type Options = ();
            type Output = ();
            type Error = Infallible;

            fn admit(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &CpuTarget,
                options: &(),
                schedule: &KernelSchedule,
            ) -> Result<(), KernelCompilationError<Infallible>> {
                let _ = (kernel, target, options, schedule);
                Ok(())
            }

            fn configuration_key(
                &self,
                target: &CpuTarget,
                options: &(),
                schedule: &KernelSchedule,
            ) -> Result<Vec<u8>, KernelCompilationError<Infallible>> {
                let _ = (target, options, schedule);
                Ok(b"cpu-aot-compiler".to_vec())
            }

            fn compile(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &CpuTarget,
                options: &(),
                schedule: &KernelSchedule,
            ) -> Result<(), KernelCompilationError<Infallible>> {
                let _ = (kernel, target, options, schedule);
                Ok(())
            }
        }

        /// Test custom-call adapter that binds a compiled kernel to a registered CPU FFI target name.
        struct TargetAdapter(&'static str);

        impl KernelCustomCallAdapter<()> for TargetAdapter {
            fn configuration_key(&self) -> Result<Vec<u8>, KernelCallError> {
                Ok(self.0.as_bytes().to_vec())
            }

            fn custom_call(
                &self,
                kernel: &VerifiedKernel<'_>,
                output: &(),
            ) -> Result<CustomCallOperation, KernelCallError> {
                let _ = output;
                let outputs = kernel
                    .definition()
                    .operation()
                    .output_types()
                    .into_iter()
                    .map(|r#type| <&ArrayType>::try_from(&r#type).cloned())
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(CustomCallOperation::new(self.0, outputs))
            }
        }

        let client = cpu_client(2);
        ensure_add_one_handler_registered(client).unwrap();
        ensure_fill_constant_handler_registered(client);
        let devices = client
            .addressable_devices()
            .unwrap()
            .into_iter()
            .map(|device| Device::from_pjrt(device).unwrap())
            .collect::<Vec<_>>();
        let mesh = DeviceMesh::new(LogicalMesh::new(vec![]).unwrap(), vec![devices[0]]).unwrap();
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());

        let vector = ArrayType::new_static(DataType::F32, [2]);
        let add_one_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                whole_array_parameter(vector.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                whole_array_parameter(vector.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ],
        )
        .unwrap();
        let add_one_definition: KernelDefinition = KernelDefinition::trace(add_one_call, |(references, _)| {
            let context = references[0].context();
            let input = context.invoke_with_provenance_scope(ProvenanceScope::new("first"), || references[0].read())?;
            let sum = context.invoke_with_provenance_scope(ProvenanceScope::new("second"), || {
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
            context.invoke_with_provenance_scope(ProvenanceScope::new("first"), || references[1].write(&sum))
        })
        .unwrap();
        let add_one_binding = KernelCompilerBinding::new(
            CpuCompiler,
            CpuTarget,
            (),
            KernelSchedule::default(),
            TargetAdapter(ADD_ONE_CUSTOM_CALL_TARGET),
            16,
        )
        .unwrap();

        // Compile, inspect the typed report (including deduplicated provenance in source order), roundtrip, and run.
        let bundle = KernelAotBundle::compile(
            &add_one_definition,
            &session,
            CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(add_one_binding.clone()),
            16,
        )
        .unwrap();
        assert_eq!(bundle.definition().semantic_key().unwrap(), add_one_definition.semantic_key().unwrap());
        assert!(bundle.stable_hlo().contains("ryft.kernel.semantic"));
        let report = bundle.report();
        assert_eq!(report.semantic_digest(), KernelAotBundle::semantic_digest(&add_one_definition).unwrap());
        assert_eq!(report.configuration_digest(), hex::encode(Sha256::digest(add_one_binding.configuration())));
        assert_eq!(report.provenance(), &["first".to_owned(), "second".to_owned()]);
        assert_eq!(report.analysis().replica_count(), Some(1));

        let bytes = bundle.to_bytes().unwrap();
        let decoded = KernelAotBundle::from_bytes(&bytes, 16).unwrap();
        assert_eq!(decoded.report(), report);
        assert_eq!(decoded.report().lowering_duration(), report.lowering_duration());
        assert_eq!(decoded.report().compilation_duration(), report.compilation_duration());
        let loaded = decoded.load(&session, &add_one_binding, &mesh).unwrap();
        let input_bytes = [1.5f32, 2.5].into_iter().flat_map(f32::to_ne_bytes).collect::<Vec<_>>();
        let input = Array::from_host_buffer(&session, vector.clone(), mesh.clone(), None, input_bytes).unwrap();
        let outputs = loaded.execute(vec![input.clone()]).unwrap();
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.5f32, 3.5]);
        let async_outputs = loaded.execute_async(vec![input]).unwrap().block_until_ready().unwrap();
        assert_eq!(async_outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![2.5f32, 3.5]);

        // When `options` omits a compiler binding, `compile` inherits the one configured on `session`.
        let inherited_session = Session::builder()
            .client(client)
            .compilation_options(SessionCompilationOptions::new().with_kernel_compiler_binding(add_one_binding.clone()))
            .build()
            .unwrap()
            .with_device_mesh(mesh.clone());
        let inherited_bundle = KernelAotBundle::compile(
            &add_one_definition,
            &inherited_session,
            CompilationOptions::new(mesh.clone()),
            16,
        )
        .unwrap();
        assert_eq!(
            inherited_bundle.report().configuration_digest(),
            hex::encode(Sha256::digest(add_one_binding.configuration())),
        );
        let inherited_loaded = KernelAotBundle::from_bytes(&inherited_bundle.to_bytes().unwrap(), 16)
            .unwrap()
            .load(&inherited_session, &add_one_binding, &mesh)
            .unwrap();
        let inherited_input = Array::from_host_buffer(
            &inherited_session,
            vector.clone(),
            mesh.clone(),
            None,
            [5.0f32, 6.0].into_iter().flat_map(f32::to_ne_bytes).collect::<Vec<_>>(),
        )
        .unwrap();
        let inherited_outputs = inherited_loaded.execute(vec![inherited_input]).unwrap();
        assert_eq!(inherited_outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![6.0f32, 7.0]);

        // Zero-input kernels with only write-only outputs compile, serialize, load, and execute cleanly.
        let zero_input_call = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![whole_array_parameter(vector.clone(), KernelParameterAccess::WriteOnly).unwrap()],
        )
        .unwrap();
        let zero_input_definition: KernelDefinition = KernelDefinition::trace(zero_input_call, |(references, _)| {
            let context = references[0].context();
            let constant = context.lift(ArrayIrValue::Array(CoreArray::vector(vec![7.0f32, 8.0])?))?;
            references[0].write(&constant)
        })
        .unwrap();
        let zero_input_binding = KernelCompilerBinding::new(
            CpuCompiler,
            CpuTarget,
            (),
            KernelSchedule::default(),
            TargetAdapter(FILL_CONSTANT_TARGET),
            16,
        )
        .unwrap();
        let zero_input_bundle = KernelAotBundle::compile(
            &zero_input_definition,
            &session,
            CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(zero_input_binding.clone()),
            16,
        )
        .unwrap();
        let zero_input_decoded = KernelAotBundle::from_bytes(&zero_input_bundle.to_bytes().unwrap(), 16).unwrap();
        let zero_input_loaded = zero_input_decoded.load(&session, &zero_input_binding, &mesh).unwrap();
        assert!(zero_input_loaded.input_types().is_empty());
        assert_eq!(zero_input_loaded.output_types(), std::slice::from_ref(&vector));
        let zero_input_outputs = zero_input_loaded.execute(vec![]).unwrap();
        assert_eq!(zero_input_outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![7.0f32, 8.0]);

        // A named 1-device mesh commits runtime output placement on `mesh`, matching `StagedFunction` function-mesh
        // semantics.
        let named_single_logical =
            LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let named_single_mesh = DeviceMesh::new(named_single_logical.clone(), vec![devices[0]]).unwrap();
        let named_single_bundle = KernelAotBundle::compile(
            &zero_input_definition,
            &session,
            CompilationOptions::new(named_single_mesh.clone()).with_kernel_compiler_binding(zero_input_binding.clone()),
            16,
        )
        .unwrap();
        let named_single_loaded = KernelAotBundle::from_bytes(&named_single_bundle.to_bytes().unwrap(), 16)
            .unwrap()
            .load(&session, &zero_input_binding, &named_single_mesh)
            .unwrap();
        let named_single_outputs = named_single_loaded.execute(vec![]).unwrap();
        assert_eq!(named_single_outputs.len(), 1);
        assert!(named_single_outputs[0].is_committed());
        assert_eq!(named_single_outputs[0].mesh(), &named_single_mesh);
        assert_eq!(named_single_outputs[0].r#type().sharding(), Some(&Sharding::replicated(named_single_logical, 1)));
        assert_eq!(named_single_outputs[0].copy_to_host().unwrap().elements::<f32>().unwrap(), vec![7.0f32, 8.0]);

        // Replicated input shardings on an explicit mesh compile and load cleanly, while sharded inputs are rejected.
        let two_device_logical =
            LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let two_device_mesh = DeviceMesh::new(two_device_logical.clone(), vec![devices[0], devices[1]]).unwrap();
        let replicated = Sharding::replicated(two_device_logical.clone(), 1);
        let sharded = Sharding::new(two_device_logical, vec![ShardingDimension::sharded(["x"])]).unwrap();

        assert!(matches!(
            KernelAotBundle::compile(
                &add_one_definition,
                &session,
                CompilationOptions::new(two_device_mesh.clone())
                    .with_kernel_compiler_binding(add_one_binding.clone())
                    .with_input_shardings(vec![sharded]),
                16,
            ),
            Err(KernelAotError::KernelCall(KernelCallError::Invalid { message }))
                if message == unbound_kernel_axis_message(0, "x"),
        ));

        let replicated_bundle = KernelAotBundle::compile(
            &add_one_definition,
            &session,
            CompilationOptions::new(two_device_mesh.clone())
                .with_kernel_compiler_binding(add_one_binding.clone())
                .with_input_shardings(vec![replicated.clone()]),
            16,
        )
        .unwrap();
        let replicated_loaded = KernelAotBundle::from_bytes(&replicated_bundle.to_bytes().unwrap(), 16)
            .unwrap()
            .load(&session, &add_one_binding, &two_device_mesh)
            .unwrap();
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
    fn test_kernel_aot_bundle_compile_missing_binding() {
        let client = execution_client();
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        assert!(matches!(
            KernelAotBundle::compile(&definition(), &session, CompilationOptions::new(mesh), 1),
            Err(KernelAotError::Invalid { message }) if message == "a compiler binding is required",
        ));
    }

    #[test]
    fn test_kernel_aot_bundle_compile_verification_error() {
        let definition = mapping_assertion_definition();
        let client = execution_client();
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let expected = KernelInitializationError::QualificationLimit { programs: 2, maximum: 1 };
        assert!(matches!(
            KernelAotBundle::compile(&definition, &session, CompilationOptions::new(mesh), 1),
            Err(KernelAotError::Verification(error)) if *error == expected,
        ));
    }

    #[test]
    fn test_kernel_aot_bundle_compile_rejects_profile_guided_optimization() {
        let client = execution_client();
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let options = CompilationOptions::new(mesh)
            .with_kernel_compiler_binding(binding(1))
            .with_profile_guided_optimization(ProfileGuidedOptimizationOptions::default());
        assert!(matches!(
            KernelAotBundle::compile(&definition(), &session, options, 1),
            Err(KernelAotError::Invalid { message })
                if message == "ahead-of-time compilation options cannot enable profile-guided optimization",
        ));
    }

    #[test]
    fn test_kernel_aot_bundle_compile_rejects_unsupported_effects() {
        let client = execution_client();
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        for effect in
            [EffectClass::OrderedIo, EffectClass::DeviceOrderedIo, EffectClass::UnorderedIo, EffectClass::OrderedState]
        {
            let logical = KernelCallOperation::new(
                Grid::new(vec![]).unwrap(),
                vec![
                    whole_array_parameter(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite).unwrap(),
                ],
            )
            .unwrap();
            let mut builder = ProgramBuilder::<ArrayIrValue<CoreArray>, PortableKernelOperation>::new();
            builder.add_input(logical.parameters()[0].body_type());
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
            let effectful_definition = KernelDefinition::new(logical, body).unwrap();
            let options = CompilationOptions::new(mesh.clone()).with_kernel_compiler_binding(binding(1));
            assert!(matches!(
                KernelAotBundle::compile(&effectful_definition, &session, options, 1),
                Err(KernelAotError::KernelCall(KernelCallError::UnsupportedEffect { effect: actual }))
                    if actual == effect,
            ));
        }
    }

    #[test]
    fn test_kernel_aot_bundle_from_bytes() {
        let original = bundle();
        let bytes = original.to_bytes().unwrap();
        let decoded = KernelAotBundle::from_bytes(&bytes, 1).unwrap();
        assert_eq!(decoded.to_bytes().unwrap(), bytes);
        assert_eq!(decoded.definition().semantic_key().unwrap(), original.definition().semantic_key().unwrap());
        assert_eq!(decoded.source, original.source);
        assert_eq!(decoded.executable, original.executable);
        assert_eq!(decoded.stable_hlo(), "module {}");
        assert_eq!(decoded.report(), original.report());
    }

    #[test]
    fn test_kernel_aot_bundle_from_bytes_schema_and_checksum() {
        let bytes = bundle().to_bytes().unwrap();
        assert!(matches!(
            KernelAotBundle::from_bytes(&bytes[..63], 1),
            Err(KernelAotError::Invalid { message }) if message == "unsupported schema or bundle size",
        ));
        let mut schema = bytes.clone();
        schema[7] = b'2';
        assert!(matches!(
            KernelAotBundle::from_bytes(&schema, 1),
            Err(KernelAotError::Invalid { message }) if message == "unsupported schema or bundle size",
        ));
        let mut corrupted = bytes;
        *corrupted.last_mut().unwrap() ^= 1;
        assert!(matches!(
            KernelAotBundle::from_bytes(&corrupted, 1),
            Err(KernelAotError::Invalid { message }) if message == "bundle checksum mismatch",
        ));
    }

    #[test]
    fn test_kernel_aot_bundle_from_bytes_section_boundaries() {
        let bytes = bundle().to_bytes().unwrap();
        let mut truncated = bytes.clone();
        truncated.pop().unwrap();
        refresh_checksum(&mut truncated);
        assert!(matches!(
            KernelAotBundle::from_bytes(&truncated, 1),
            Err(KernelAotError::Invalid { message }) if message == "section exceeds the bundle boundary",
        ));
        let mut overflow = bytes.clone();
        overflow[8..16].copy_from_slice(&(usize::MAX as u64).to_le_bytes());
        refresh_checksum(&mut overflow);
        assert!(matches!(
            KernelAotBundle::from_bytes(&overflow, 1),
            Err(KernelAotError::Invalid { message }) if message == "section exceeds the bundle boundary",
        ));
        let mut trailing = bytes.clone();
        trailing.push(0);
        refresh_checksum(&mut trailing);
        assert!(matches!(
            KernelAotBundle::from_bytes(&trailing, 1),
            Err(KernelAotError::Invalid { message }) if message == "empty section or trailing bundle bytes",
        ));

        // Craft wire bytes with a zero-length executable section to exercise the decoder's empty-section check.
        let executable_length = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
        let mut empty_section = bytes[..bytes.len() - executable_length].to_vec();
        empty_section[24..32].copy_from_slice(&0u64.to_le_bytes());
        refresh_checksum(&mut empty_section);
        assert!(matches!(
            KernelAotBundle::from_bytes(&empty_section, 1),
            Err(KernelAotError::Invalid { message }) if message == "empty section or trailing bundle bytes",
        ));

        // Craft wire bytes whose JSON source section exceeds `MAXIMUM_JSON_BYTES` with a valid checksum.
        let oversized_length = KernelAotBundle::MAXIMUM_JSON_BYTES + 1;
        let mut oversized_json = Vec::with_capacity(KernelAotBundle::HEADER_BYTES + 2 + oversized_length);
        oversized_json.extend_from_slice(KernelAotBundle::MAGIC);
        oversized_json.extend_from_slice(&1u64.to_le_bytes());
        oversized_json.extend_from_slice(&(oversized_length as u64).to_le_bytes());
        oversized_json.extend_from_slice(&1u64.to_le_bytes());
        oversized_json.resize(KernelAotBundle::HEADER_BYTES, 0);
        oversized_json.push(b'{');
        oversized_json.resize(KernelAotBundle::HEADER_BYTES + 1 + oversized_length, b' ');
        oversized_json.push(1);
        refresh_checksum(&mut oversized_json);
        assert!(matches!(
            KernelAotBundle::from_bytes(&oversized_json, 1),
            Err(KernelAotError::Invalid { message }) if message == "encoded JSON section exceeds the size limit",
        ));
    }

    #[test]
    fn test_kernel_aot_bundle_from_bytes_invalid_metadata() {
        let mut malformed = bundle();
        malformed.source = b"{".to_vec();
        assert!(matches!(
            KernelAotBundle::from_bytes(&malformed.to_bytes().unwrap(), 1),
            Err(KernelAotError::Serialization(error)) if error.is_eof(),
        ));

        let original = bundle();
        let mut bytes = original.to_bytes().unwrap();
        let mut manifest = serde_json::to_value(&original.manifest).unwrap();
        manifest["unknown_schema_field"] = serde_json::json!(true);
        replace_manifest(&mut bytes, manifest);
        assert!(matches!(
            KernelAotBundle::from_bytes(&bytes, 1),
            Err(KernelAotError::Serialization(error)) if error.is_data(),
        ));

        let mut report_unknown_bytes = original.to_bytes().unwrap();
        let mut report_unknown_manifest = serde_json::to_value(&original.manifest).unwrap();
        report_unknown_manifest["report"]["unknown_report_field"] = serde_json::json!(true);
        replace_manifest(&mut report_unknown_bytes, report_unknown_manifest);
        assert!(matches!(
            KernelAotBundle::from_bytes(&report_unknown_bytes, 1),
            Err(KernelAotError::Serialization(error)) if error.is_data(),
        ));

        let mut mismatch = bundle();
        mismatch.manifest.semantic_digest = "different semantic identity".to_owned();
        assert!(matches!(
            KernelAotBundle::from_bytes(&mismatch.to_bytes().unwrap(), 1),
            Err(KernelAotError::Invalid { message }) if message == "source semantic identity mismatch",
        ));

        // A mismatched report digest is rejected even when the outer manifest semantic digest matches the source.
        let mut report_mismatch = bundle();
        report_mismatch.manifest.report.semantic_digest = "different report semantic identity".to_owned();
        assert!(matches!(
            KernelAotBundle::from_bytes(&report_mismatch.to_bytes().unwrap(), 1),
            Err(KernelAotError::Invalid { message }) if message == "source semantic identity mismatch",
        ));

        // A mismatched report configuration digest is rejected even when the semantic digests match the source.
        let mut configuration_mismatch = bundle();
        configuration_mismatch.manifest.report.configuration_digest =
            "different report configuration identity".to_owned();
        assert!(matches!(
            KernelAotBundle::from_bytes(&configuration_mismatch.to_bytes().unwrap(), 1),
            Err(KernelAotError::Invalid { message }) if message == "report configuration identity mismatch",
        ));

        // Verification failures during decoding are preserved as `KernelAotError::Verification`.
        let assertion_definition = mapping_assertion_definition();
        let mut verification_bundle = bundle();
        verification_bundle.source = serde_json::to_vec(&assertion_definition).unwrap();
        let digest = KernelAotBundle::semantic_digest(&assertion_definition).unwrap();
        verification_bundle.manifest.semantic_digest = digest.clone();
        verification_bundle.manifest.report.semantic_digest = digest;
        verification_bundle.definition = assertion_definition;
        let expected = KernelInitializationError::QualificationLimit { programs: 2, maximum: 1 };
        assert!(matches!(
            KernelAotBundle::from_bytes(&verification_bundle.to_bytes().unwrap(), 1),
            Err(KernelAotError::Verification(error)) if *error == expected,
        ));
    }

    #[test]
    fn test_kernel_aot_bundle_to_bytes() {
        let bundle = bundle();
        let bytes = bundle.to_bytes().unwrap();
        let manifest = serde_json::to_vec(&bundle.manifest).unwrap();
        let section_lengths = bytes[8..32]
            .chunks(8)
            .map(|length| u64::from_le_bytes(length.try_into().unwrap()) as usize)
            .collect::<Vec<_>>();
        assert_eq!(&bytes[..8], KernelAotBundle::MAGIC);
        assert_eq!(section_lengths, vec![manifest.len(), bundle.source.len(), bundle.executable.len()]);
        assert_eq!(bytes.len(), KernelAotBundle::HEADER_BYTES + section_lengths.iter().sum::<usize>());
        assert_eq!(&bytes[KernelAotBundle::HEADER_BYTES..][..manifest.len()], manifest.as_slice());
        assert_eq!(&bytes[bytes.len() - bundle.executable.len()..], bundle.executable.as_slice());
    }

    #[test]
    fn test_kernel_aot_bundle_to_bytes_empty_section() {
        let mut empty_source = bundle();
        empty_source.source.clear();
        assert!(matches!(
            empty_source.to_bytes(),
            Err(KernelAotError::Invalid { message }) if message == "empty bundle section",
        ));

        let mut empty_executable = bundle();
        empty_executable.executable.clear();
        assert!(matches!(
            empty_executable.to_bytes(),
            Err(KernelAotError::Invalid { message }) if message == "empty bundle section",
        ));
    }

    #[test]
    fn test_kernel_aot_bundle_to_bytes_size_limit() {
        let mut oversized = bundle();
        oversized.source.resize(KernelAotBundle::MAXIMUM_JSON_BYTES + 1, 0);
        assert!(matches!(
            oversized.to_bytes(),
            Err(KernelAotError::Invalid { message }) if message == "encoded JSON section exceeds the size limit",
        ));
    }

    #[test]
    fn test_kernel_aot_bundle_to_bytes_escaped_stable_hlo() {
        // The printed module fits the section, but each backslash takes two bytes in its JSON representation.
        let mut oversized = bundle();
        oversized.manifest.stable_hlo = "\\".repeat(KernelAotBundle::MAXIMUM_JSON_BYTES / 2);
        assert!(matches!(
            oversized.to_bytes(),
            Err(KernelAotError::Invalid { message }) if message == "encoded JSON section exceeds the size limit",
        ));
    }

    #[test]
    fn test_kernel_aot_bundle_load() {
        let client = execution_client();
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let original = executable_bundle(&session, &mesh, DataType::I32, false, &binding(1));
        let decoded = KernelAotBundle::from_bytes(&original.to_bytes().unwrap(), 1).unwrap();
        let loaded = decoded.load(&session, &binding(1), &mesh).unwrap();
        assert_eq!(loaded.mesh(), &mesh);
        assert_eq!(loaded.input_types(), &[ArrayType::scalar(DataType::I32)]);
        assert_eq!(loaded.output_types(), &[ArrayType::scalar(DataType::I32)]);
        assert_eq!(loaded.session().device_mesh().unwrap(), &mesh);
        let debug = format!("{loaded:?}");
        assert!(debug.contains("LoadedKernel"));
        assert!(debug.contains("input_types"));
        assert!(debug.contains("output_types"));
    }

    #[test]
    fn test_kernel_aot_bundle_load_configuration() {
        let client = execution_client();
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        assert!(matches!(
            bundle().load(&session, &binding(2), &mesh),
            Err(KernelAotError::Invalid { message }) if message == "compiler binding configuration mismatch",
        ));
    }

    #[test]
    fn test_kernel_aot_bundle_load_live_facts() {
        let client = execution_client();
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        assert!(matches!(
            bundle().load(&session, &binding(1), &mesh),
            Err(KernelAotError::Invalid { message }) if message == "live execution compatibility mismatch",
        ));
    }

    #[test]
    fn test_kernel_aot_bundle_load_mesh_mismatch() {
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
        let compiled = executable_bundle(&session, &first_mesh, DataType::I32, false, &binding(1));
        assert!(matches!(
            compiled.load(&session, &binding(1), &second_mesh),
            Err(KernelAotError::Invalid { message })
                if message == "loaded executable boundary differs from the kernel bundle",
        ));
    }

    #[test]
    fn test_kernel_aot_bundle_load_stateless_boundary() {
        let client = cpu_client(1);
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let expected = "loaded executable boundary differs from the kernel bundle";

        let wrong_input = executable_bundle(&session, &mesh, DataType::F32, false, &binding(1));
        assert!(matches!(
            wrong_input.load(&session, &binding(1), &mesh),
            Err(KernelAotError::Invalid { message }) if message == expected,
        ));

        let captured = executable_bundle(&session, &mesh, DataType::I32, true, &binding(1));
        assert!(matches!(
            captured.load(&session, &binding(1), &mesh),
            Err(KernelAotError::Invalid { message }) if message == expected,
        ));

        // Executables carrying ordered or unordered I/O must be rejected even when their array signatures match the
        // bundle.
        let (print_session, _) = session_with_print_capture(client).unwrap();
        for (label, effect) in [("ordered", EffectClass::OrderedIo), ("unordered", EffectClass::UnorderedIo)] {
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
            assert_eq!(boundary_mapping.has_ordered_io(), effect == EffectClass::OrderedIo);
            assert_eq!(boundary_mapping.has_unordered_io(), effect == EffectClass::UnorderedIo);
            let mut io_bundle = bundle();
            io_bundle.manifest.configuration = binding(1).configuration().to_vec();
            io_bundle.manifest.report.configuration_digest = hex::encode(Sha256::digest(binding(1).configuration()));
            io_bundle.executable = print_session.serialize_program(&io_compiled).unwrap().unwrap();
            io_bundle.manifest.execution = KernelExecutionFacts::from_target(print_session.target().unwrap(), &mesh)
                .unwrap()
                .configuration_key()
                .unwrap();
            assert!(matches!(
                io_bundle.load(&print_session, &binding(1), &mesh),
                Err(KernelAotError::Invalid { message }) if message == expected,
            ));
        }
    }

    #[test]
    fn test_loaded_kernel_execute() {
        let client = execution_client();
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let original = executable_bundle(&session, &mesh, DataType::I32, false, &binding(1));
        let loaded = KernelAotBundle::from_bytes(&original.to_bytes().unwrap(), 1)
            .unwrap()
            .load(&session, &binding(1), &mesh)
            .unwrap();
        let input =
            Array::from_host_buffer(&session, ArrayType::scalar(DataType::I32), mesh, None, 23i32.to_ne_bytes())
                .unwrap();
        let outputs = loaded.execute(vec![input]).unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].r#type().data_type(), DataType::I32);
        assert_eq!(outputs[0].copy_to_host().unwrap().elements::<i32>().unwrap(), vec![23]);
    }

    #[test]
    fn test_loaded_kernel_execute_async() {
        let client = execution_client();
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let original = executable_bundle(&session, &mesh, DataType::I32, false, &binding(1));
        let loaded = KernelAotBundle::from_bytes(&original.to_bytes().unwrap(), 1)
            .unwrap()
            .load(&session, &binding(1), &mesh)
            .unwrap();
        let input =
            Array::from_host_buffer(&session, ArrayType::scalar(DataType::I32), mesh, None, 29i32.to_ne_bytes())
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
    fn test_loaded_kernel_validate_distributed_effects() {
        let client = execution_client();
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let bundle = executable_bundle(&session, &mesh, DataType::I32, false, &binding(1));
        let mut loaded = bundle.load(&session, &binding(1), &mesh).unwrap();
        assert!(loaded.validate_distributed_effects().is_ok());
        for effect in
            [EffectClass::OrderedIo, EffectClass::DeviceOrderedIo, EffectClass::UnorderedIo, EffectClass::OrderedState]
        {
            loaded.effects = Effects::new(EffectClasses::single(effect), vec![]).unwrap().summary();
            assert!(matches!(
                loaded.validate_distributed_effects(),
                Err(KernelAotError::KernelCall(KernelCallError::UnsupportedEffect { effect: actual }))
                    if actual == effect,
            ));
        }
        loaded.effects = Effects::new(EffectClasses::single(EffectClass::OrderedAssertion), vec![]).unwrap().summary();
        assert!(loaded.validate_distributed_effects().is_ok());

        // Decoding a bundle with a fallible mapping retains `OrderedAssertion` from `VerifiedKernel::effects()`.
        let assertion_definition = mapping_assertion_definition();
        let assertion_bundle = KernelAotBundle {
            source: serde_json::to_vec(&assertion_definition).unwrap(),
            effects: VerifiedKernel::new(&assertion_definition, 4).unwrap().effects(),
            manifest: Manifest {
                configuration: binding(1).configuration().to_vec(),
                execution: b"fixture execution facts".to_vec(),
                semantic_digest: KernelAotBundle::semantic_digest(&assertion_definition).unwrap(),
                stable_hlo: "module {}".to_owned(),
                report: report_for(&assertion_definition, binding(1).configuration()),
            },
            definition: assertion_definition,
            executable: b"transport-only executable bytes".to_vec(),
        };
        let decoded = KernelAotBundle::from_bytes(&assertion_bundle.to_bytes().unwrap(), 4).unwrap();
        assert!(decoded.effects.classes().contains(EffectClass::OrderedAssertion));
        assert_eq!(decoded.effects, assertion_bundle.effects);
    }
}
