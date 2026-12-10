use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ryft_core::{
    AnalyzableCompilationDomain, ArrayType, CompilationCacheDomain, CompilationTracer, DeviceMesh, EffectClass,
    EffectsSummary, StagedFunction,
};
use ryft_kernels::{KernelDefinition, KernelInitializationError, VerifiedKernel};
use ryft_pjrt::Execution;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::kernels::KernelCustomCallError;
use crate::kernels::staging::{KernelCompilerBinding, KernelExecutionFacts, stage_kernel};
use crate::{
    Array, CompilationAnalysis, CompilationOptions, CompiledProgram, Error, Session, Type, encode_bounded_metadata,
};

// TODO(eaplatanios): Review this module.

/// Represents errors produced while creating, serializing, or loading a [`KernelAotBundle`] or invoking
/// a [`LoadedKernel`]. Converting to [`Error`] unwraps [`Self::Xla`] and boxes the other variants in
/// [`Error::KernelAot`]. JSON errors compare by identity and are shared by clones of the error.
#[derive(Clone, Debug, thiserror::Error)]
pub enum KernelAotError {
    /// A bounded envelope or compatibility check failed before native loading.
    #[error("invalid kernel AOT bundle: {message}")]
    Invalid {
        /// Exact failed invariant.
        message: String,
    },

    /// Source serialization or metadata decoding failed.
    #[error(transparent)]
    Serialization(Arc<serde_json::Error>),

    #[error("invalid kernel AOT bundle: {0}")]
    Verification(#[source] Box<KernelInitializationError>),

    /// Custom call construction failed.
    #[error(transparent)]
    CustomCall(#[from] KernelCustomCallError),

    /// Existing XLA compilation, persistence, or runtime checks failed.
    #[error(transparent)]
    Xla(#[from] Error),
}

impl From<serde_json::Error> for KernelAotError {
    fn from(error: serde_json::Error) -> Self {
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
            (Self::CustomCall(left), Self::CustomCall(right)) => left == right,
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
            Self::CustomCall(error) => error.hash(state),
            Self::Xla(error) => error.hash(state),
        }
    }
}

/// Timings and compiler diagnostics correlated with one exact kernel definition.
///
/// Lowering includes kernel compilation, and XLA compilation includes the ordinary executable cache lookup. These are
/// host wall times, not device launch durations. PJRT's existing analysis retains optional counters and raw
/// properties. Unsupported register, spill, occupancy, and TMEM measurements must not be inferred from other memory
/// counters.
#[derive(Clone, Debug, Serialize)]
pub struct KernelCompilationReport {
    /// SHA-256 of the canonical semantic identity.
    semantic_digest: String,

    /// SHA-256 of the identity of the selected compiler, target, options, and custom call adapter.
    configuration_digest: String,

    /// Instruction provenance descriptions, in source order.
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

    /// Returns the instruction provenance descriptions, in source order.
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
    /// Source serialization and core verification precede compiler invocation. `options` must select a kernel
    /// compiler and the kernel must have at least one ordinary input. Unsupported source codecs or PJRT serialization
    /// are explicit errors, and no fallback is selected. `maximum_programs` bounds source verification, not native
    /// compilation, so adapter compiler deadlines remain active.
    pub fn compile(
        definition: &KernelDefinition,
        session: &Session,
        options: CompilationOptions,
        maximum_programs: usize,
    ) -> Result<Self, KernelAotError> {
        VerifiedKernel::new(definition, maximum_programs)?;
        if definition.operation().input_types().is_empty() {
            return Err(Self::invalid("aot compilation requires at least one ordinary kernel input"));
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
        let start = Instant::now();
        let staged = StagedFunction::<Session, Vec<Type>, Vec<Type>>::stage(
            |_, _, inputs: Vec<CompilationTracer<Session>>| Ok(stage_kernel(inputs[0].context(), definition, &inputs)?),
            vec![],
            definition.operation().input_types(),
            options,
        )?;
        let lowered = staged.lower(session)?;
        let stable_hlo = lowered.lowered_program().stable_hlo();
        // The printed module is already a lower bound on the encoded JSON section. An embedded binary image
        // can fit its runtime contract and exceed this limit after MLIR escapes its bytes.
        if stable_hlo.len() > Self::MAXIMUM_JSON_BYTES {
            return Err(Self::invalid("encoded JSON section exceeds the size limit"));
        }
        let stable_hlo = stable_hlo.to_owned();
        let lowering_duration = start.elapsed();
        let start = Instant::now();
        let compiled = lowered.compile(session)?;
        let compilation_duration = start.elapsed();
        let executable = session
            .serialize_program(compiled.program())?
            .ok_or_else(|| Self::invalid("the plugin does not support executable serialization"))?;
        let semantic_digest = Self::semantic_digest(definition)?;
        let report = KernelCompilationReport {
            semantic_digest: semantic_digest.clone(),
            configuration_digest: hex::encode(Sha256::digest(&configuration)),
            provenance: definition
                .body()
                .regions()
                .iter()
                .flat_map(|region| region.instructions())
                .filter(|instruction| !instruction.provenance().is_unknown())
                .map(|instruction| instruction.provenance().to_string())
                .filter(|origin| !origin.is_empty())
                .collect(),
            lowering_duration,
            compilation_duration,
            analysis: session.analyze(compiled.executable())?,
        };
        let bundle = Self {
            definition: definition.clone(),
            source,
            executable,
            manifest: Manifest {
                configuration,
                execution,
                semantic_digest,
                stable_hlo,
                report: serde_json::to_value(report)?,
            },
        };
        bundle.to_bytes()?;
        Ok(bundle)
    }

    /// Decodes a bundle of bounded size and revalidates its checksum, canonical source, and executable core proof.
    /// Native executable loading occurs only in [`Self::load`], after checking live compatibility.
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
        VerifiedKernel::new(&definition, maximum_programs)?;
        if manifest.semantic_digest != Self::semantic_digest(&definition)? {
            return Err(Self::invalid("source semantic identity mismatch"));
        }
        Ok(Self { definition, source: sections[1].to_vec(), executable: sections[2].to_vec(), manifest })
    }

    /// Returns the checked source for inspection or explicitly requested recompilation.
    pub fn definition(&self) -> &KernelDefinition {
        &self.definition
    }

    /// Returns selected StableHLO, including backend artifact attributes and source provenance.
    pub fn stable_hlo(&self) -> &str {
        &self.manifest.stable_hlo
    }

    /// Returns the original typed compilation report encoded as JSON for offline inspection.
    pub fn report(&self) -> &serde_json::Value {
        &self.manifest.report
    }

    /// Encodes the complete bundle with a versioned checksum. No external artifact paths are required.
    pub fn to_bytes(&self) -> Result<Vec<u8>, KernelAotError> {
        let oversized = || Self::invalid("encoded JSON section exceeds the size limit");
        if self.source.len() > Self::MAXIMUM_JSON_BYTES {
            return Err(oversized());
        }
        let manifest = encode_bounded_metadata(&self.manifest, Self::MAXIMUM_JSON_BYTES)?.ok_or_else(oversized)?;
        let sections = [manifest.as_bytes(), self.source.as_slice(), self.executable.as_slice()];
        let size = sections
            .iter()
            .try_fold(Self::HEADER_BYTES, |size, section| size.checked_add(section.len()))
            .filter(|size| *size <= Self::MAXIMUM_BYTES)
            .ok_or_else(|| Self::invalid("bundle exceeds the size limit"))?;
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

    /// Loads through the existing XLA persistence decoder after exact compiler and live device checks.
    ///
    /// The binding is used only for identity, and its compiler is never called. The mesh must name the intended live
    /// devices in the same order. XLA additionally validates its build identity, flags, platform, and executable ABI.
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
        let program = session
            .load_compiled_program(&self.executable)?
            .ok_or_else(|| Self::invalid("the plugin does not support executable deserialization"))?;
        let inputs = self
            .definition
            .operation()
            .input_types()
            .into_iter()
            .map(|value| <&ArrayType>::try_from(&value).cloned())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| Self::invalid(error.to_string()))?;
        let outputs = self
            .definition
            .operation()
            .output_types()
            .into_iter()
            .map(|value| <&ArrayType>::try_from(&value).cloned())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| Self::invalid(error.to_string()))?;
        if !program.matches_stateless_signature(&inputs, &outputs) || program.invocation().mesh() != mesh {
            return Err(Self::invalid("loaded executable boundary differs from the kernel bundle"));
        }
        Ok(LoadedKernel {
            session: session.clone(),
            program: Arc::new(program),
            identity: serde_json::to_vec(&(&self.manifest.semantic_digest, &self.manifest.configuration))?,
            execution: self.manifest.execution.clone(),
            effects: self.definition.body().effects(),
        })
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

    /// Canonical source effects, retained for stricter functional distributed admission.
    effects: EffectsSummary,
}

impl LoadedKernel {
    /// Borrows the existing session, canonical boundary, and identities for execution coordinated by the host.
    pub(crate) fn distributed_parts(&self) -> (&Session, &[ArrayType], &DeviceMesh, &[u8], &[u8]) {
        let invocation = self.program.invocation();
        (&self.session, invocation.logical_input_types(), invocation.mesh(), &self.identity, &self.execution)
    }

    /// Rejects external effects which cannot be rolled back by discarding functional outputs.
    pub(crate) fn validate_distributed_effects(&self) -> Result<(), KernelAotError> {
        if self.effects.has_explicit_ordered_state() {
            return Err(KernelCustomCallError::UnsupportedEffect { effect: EffectClass::OrderedState }.into());
        }
        for effect in self.effects.classes() {
            if !matches!(effect, EffectClass::OrderedAssertion | EffectClass::OrderedState) {
                return Err(KernelCustomCallError::UnsupportedEffect { effect }.into());
            }
        }
        Ok(())
    }

    /// Submits ordinary array inputs and returns the existing execution handle that carries the completion.
    /// Pending uploads, input retention, aliases, and device failures use XLA's canonical invocation path.
    pub fn call(&self, inputs: Vec<Array>) -> Result<Execution<Vec<Array>>, KernelAotError> {
        Ok(self.session.execute_async_using_arrays(&self.program, inputs)?)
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

    /// Existing report's JSON representation, retained for offline inspection without a second analysis schema.
    report: serde_json::Value,
}

#[cfg(test)]
pub(crate) mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{
        DataType, Device, EffectClass, EffectClasses, Effects, Error as CoreError, LogicalMesh, ProgramError, Typed,
    };
    use ryft_kernels::{Grid, KernelCallOperation};

    use crate::kernels::tests::{binding, definition, mapping_assertion_definition};
    use crate::tests::execution_client;
    use crate::{FromPjrt, Session};

    use super::*;

    /// Builds the mesh without axes over the first addressable device of `client`.
    fn single_device_mesh(client: &ryft_pjrt::Client<'_>) -> DeviceMesh {
        DeviceMesh::new(
            LogicalMesh::new(vec![]).unwrap(),
            vec![Device::from_pjrt(client.addressable_devices().unwrap().remove(0)).unwrap()],
        )
        .unwrap()
    }

    /// Builds bytes intended only for transport. The opaque executable is never submitted to a native decoder.
    fn bundle() -> KernelAotBundle {
        let definition = definition();
        KernelAotBundle {
            source: serde_json::to_vec(&definition).unwrap(),
            manifest: Manifest {
                configuration: binding(1).configuration().to_vec(),
                execution: b"fixture execution facts".to_vec(),
                semantic_digest: KernelAotBundle::semantic_digest(&definition).unwrap(),
                stable_hlo: "module {}".to_owned(),
                report: serde_json::json!({"unsupported_counter": null}),
            },
            definition,
            executable: b"transport-only executable bytes".to_vec(),
        }
    }

    /// Makes adversarial envelope metadata internally checksummed so structural validation is exercised.
    pub(crate) fn refresh_checksum(bytes: &mut [u8]) {
        let mut hash = Sha256::new();
        hash.update(&bytes[8..32]);
        hash.update(&bytes[64..]);
        bytes[32..64].copy_from_slice(&hash.finalize());
    }

    /// Replaces a manifest while preserving all unrelated sections and the envelope checksum.
    fn replace_manifest(bytes: &mut Vec<u8>, manifest: serde_json::Value) {
        let length = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let replacement = serde_json::to_vec(&manifest).unwrap();
        bytes.splice(64..64 + length, replacement.iter().copied());
        bytes[8..16].copy_from_slice(&(replacement.len() as u64).to_le_bytes());
        refresh_checksum(bytes);
    }

    /// Compiles a real ordinary CPU executable to isolate the AOT loader's stateless boundary checks.
    /// This fixture does not claim execution of a mock adapter's custom call.
    pub(crate) fn executable_bundle(
        session: &Session,
        mesh: &DeviceMesh,
        data_type: DataType,
        capture: bool,
        compiler: &KernelCompilerBinding,
    ) -> KernelAotBundle {
        let r#type = ArrayType::scalar(data_type);
        let captures = if capture {
            vec![crate::Value::Array(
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
        bundle.executable = session.serialize_program(compiled.program()).unwrap().unwrap();
        bundle.manifest.execution = KernelExecutionFacts::from_target(session.target().unwrap(), mesh)
            .unwrap()
            .configuration_key()
            .unwrap();
        bundle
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

        let pjrt = Error::from(KernelAotError::from(Error::from(ryft_pjrt::Error::invalid_argument(
            "invalid AOT runtime input",
        ))));
        assert!(matches!(pjrt, Error::Pjrt(ryft_pjrt::Error::InvalidArgument { ref message, .. })
            if message == "invalid AOT runtime input"));

        let aot = Error::from(KernelAotError::Invalid { message: "invalid AOT bundle".into() });
        assert_eq!(aot.to_string(), "invalid kernel AOT bundle: invalid AOT bundle");
        let roundtrip = Error::from(KernelAotError::from(aot.clone()));
        let roundtrip = Error::from(KernelAotError::from(roundtrip));
        assert_eq!(roundtrip, aot);
        assert!(matches!(
            roundtrip,
            Error::KernelAot(error) if matches!(error.as_ref(),
                KernelAotError::Invalid { message } if message == "invalid AOT bundle"),
        ));
    }

    #[test]
    fn test_kernel_aot_bundle_preserves_verification_errors() {
        let definition = mapping_assertion_definition();
        let client = execution_client();
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let expected = KernelInitializationError::QualificationLimit { programs: 2, maximum: 1 };
        assert!(matches!(
            KernelAotBundle::compile(&definition, &session, CompilationOptions::new(mesh), 1),
            Err(KernelAotError::Verification(error)) if *error == expected,
        ));

        let mut bundle = bundle();
        bundle.source = serde_json::to_vec(&definition).unwrap();
        bundle.manifest.semantic_digest = KernelAotBundle::semantic_digest(&definition).unwrap();
        bundle.definition = definition;
        assert!(matches!(
            KernelAotBundle::from_bytes(&bundle.to_bytes().unwrap(), 1),
            Err(KernelAotError::Verification(error)) if *error == expected,
        ));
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
    fn test_kernel_aot_bundle_compile_without_inputs() {
        let operation = KernelCallOperation::new(Grid::new(vec![]).unwrap(), vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
        let client = execution_client();
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        assert!(matches!(
            KernelAotBundle::compile(&definition, &session, CompilationOptions::new(mesh), 1),
            Err(KernelAotError::Invalid { message })
                if message == "aot compilation requires at least one ordinary kernel input",
        ));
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
        assert_eq!(decoded.report(), &serde_json::json!({"unsupported_counter": null}));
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
        let mut trailing = bytes;
        trailing.push(0);
        refresh_checksum(&mut trailing);
        assert!(matches!(
            KernelAotBundle::from_bytes(&trailing, 1),
            Err(KernelAotError::Invalid { message }) if message == "empty section or trailing bundle bytes",
        ));
        let mut empty = bundle();
        empty.executable.clear();
        assert!(matches!(
            KernelAotBundle::from_bytes(&empty.to_bytes().unwrap(), 1),
            Err(KernelAotError::Invalid { message }) if message == "empty section or trailing bundle bytes",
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
        let mut mismatch = bundle();
        mismatch.manifest.semantic_digest = "different semantic identity".to_owned();
        assert!(matches!(
            KernelAotBundle::from_bytes(&mismatch.to_bytes().unwrap(), 1),
            Err(KernelAotError::Invalid { message }) if message == "source semantic identity mismatch",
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
    fn test_kernel_aot_bundle_load_stateless_boundary() {
        let client = execution_client();
        let mesh = single_device_mesh(client);
        let session = Session::builder().client(client).build().unwrap().with_device_mesh(mesh.clone());
        let original = executable_bundle(&session, &mesh, DataType::I32, false, &binding(1));
        let decoded = KernelAotBundle::from_bytes(&original.to_bytes().unwrap(), 1).unwrap();
        let loaded = decoded.load(&session, &binding(1), &mesh).unwrap();
        let input = Array::from_host_buffer(
            &session,
            ArrayType::scalar(DataType::I32),
            mesh.clone(),
            None,
            23i32.to_ne_bytes(),
        )
        .unwrap();
        let execution = loaded.call(vec![input]).unwrap();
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
        assert_eq!(i32::from_ne_bytes(bytes.as_slice().try_into().unwrap()), 23);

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
                Err(KernelAotError::CustomCall(KernelCustomCallError::UnsupportedEffect { effect: actual }))
                    if actual == effect,
            ));
        }
        loaded.effects = Effects::new(EffectClasses::single(EffectClass::OrderedAssertion), vec![]).unwrap().summary();
        assert!(loaded.validate_distributed_effects().is_ok());
    }
}
