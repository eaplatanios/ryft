//! The contract between verified kernel definitions and the compiler adapters that compile them.
//!
//! A compiler adapter (e.g., for Mosaic, Triton, or cuTile) implements [`KernelCompiler`] and owns its target,
//! options, errors, and output representations. This module defines only that contract. It neither loads artifacts
//! nor manages executables or caches, which belong to execution integrations and their existing compilation domain
//! lifecycle.
//!
//! # Verification
//!
//! An adapter compiles only a [`VerifiedKernel`], which [`VerifiedKernel::new`] constructs after
//! [`validate_kernel_initialization`] accepts its [`KernelDefinition`]. That check covers definite initialization,
//! reference accesses, window bounds, complete output coverage, and the disjointness of the mutable windows of
//! unordered programs. A [`VerifiedKernel`] borrows its definition immutably, so the verified body and call metadata
//! cannot change while an adapter holds it, and a semantic rewrite requires a new definition and a new verification.
//! It proves only these core facts. It does not prove that any compiler, target, or hardware supports the kernel.
//!
//! # Adapter Contract
//!
//! [`KernelCompiler::admit`] checks semantic support, target compatibility, the compiler installation, and the
//! legality of the options, and it must run before any artifact lookup or compilation. Its rejections distinguish
//! unsupported contracts, missing installations, and incompatible versions through the variants of
//! [`KernelCompilationError`]. [`KernelCompiler::configuration_key`] returns deterministic bytes that cover every
//! choice that depends on the compiler, target, options, or schedule. Execution integrations combine this key with
//! the [`semantic_key`](KernelDefinition::semantic_key) of the definition before reusing compiled work.
//! [`KernelCompiler::compile`] compiles an admitted kernel into an output that the adapter owns,
//! [`KernelCompiler::admit_and_compile`] runs admission and compilation in a single pass so adapters can reuse lowered
//! plans without lowering twice, and [`VerifiedKernel::compile`] delegates to [`KernelCompiler::admit_and_compile`]
//! without fallback to another compiler.
//!
//! # Schedules
//!
//! A [`KernelSchedule`] carries optional hints (i.e., pipeline stages, buffering depth, and a scratch budget) that may
//! influence performance and resource use but never kernel results. An adapter may ignore a performance hint or reject
//! an unavailable resource budget. A schedule cannot change execution agent membership, synchronization, atomics, or
//! numerical precision, which remain semantic operations of the body, and schedules take no part in the semantic key.

use std::num::NonZeroUsize;

use ryft_core::{ArrayIrType, EffectClasses, Effects, EffectsSummary, Operation};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::calls::KernelDefinition;
use crate::initialization::{KernelInitializationError, validate_kernel_initialization};
use crate::operations::{KernelExtension, NoKernelExtension};

// TODO(eaplatanios): Review this module.

/// Compiler admission and invocation failures, distinct from invalid core semantics.
///
/// Rejections distinguish unsupported semantic contracts in [`Self::Unsupported`], missing compiler installations in
/// [`Self::Unavailable`], version or calling convention mismatches in [`Self::Incompatible`], and concrete tool,
/// lowering, or artifact failures in [`Self::Compiler`], which transparently preserves the adapter's own error and
/// source chain.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
pub enum KernelCompilationError<E: std::error::Error> {
    #[error("kernel compiler `{owner}` cannot implement `{operation}` contract `{requested}`: missing {capability}")]
    Unsupported {
        /// Adapter reporting the unsupported contract.
        owner: String,

        /// Canonical operation requiring the capability.
        operation: &'static str,

        /// Exact requested semantic behavior.
        requested: String,

        /// Capability absent from this compiler and target combination.
        capability: String,
    },

    #[error("kernel compiler is unavailable: {message}")]
    Unavailable { message: String },

    #[error("kernel compiler is incompatible: {message}")]
    Incompatible { message: String },

    #[error(transparent)]
    Compiler(E),
}

/// Admission failures shared by compiler adapters. Tool invocation failures retain their adapter-specific error.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum KernelAdmissionError {
    #[error("unsupported kernel operation `{operation}`: {reason}")]
    Unsupported { operation: &'static str, reason: String },

    #[error("kernel compiler is unavailable: {message}")]
    Unavailable { message: String },

    #[error("kernel compiler is incompatible: {message}")]
    Incompatible { message: String },
}

impl KernelAdmissionError {
    /// Attributes this admission failure to the adapter and capability that implement the compiler contract.
    pub fn into_compilation_error<E: std::error::Error>(
        self,
        owner: &str,
        capability: &str,
    ) -> KernelCompilationError<E> {
        match self {
            Self::Unsupported { operation, reason } => KernelCompilationError::Unsupported {
                owner: owner.into(),
                operation,
                requested: reason,
                capability: capability.into(),
            },
            Self::Unavailable { message } => KernelCompilationError::Unavailable { message },
            Self::Incompatible { message } => KernelCompilationError::Incompatible { message },
        }
    }
}

/// Hexadecimal SHA-256 digest of the normalized non-test sources of `ryft-kernels` that define and validate portable
/// kernel calls, grids, indexing, mappings, initialization, memory, serialization, transforms, and compilation.
pub const KERNEL_ADMISSION_SHA256: &str = env!("RYFT_KERNELS_ADMISSION_SHA256");

/// Fingerprints [`KERNEL_ADMISSION_SHA256`] together with the ordered source digests or components of a compiler
/// adapter.
///
/// Each component is preceded by its byte length. Editing any covered production source file invalidates the compiler
/// configuration even when the definition of a particular kernel is unchanged, without retaining raw source text in
/// binary `.rodata` or invalidating persisted records on unit-test edits. Dependencies outside `ryft-kernels` (e.g.,
/// type rules in `ryft-core`) and separately identified native tools have their own contracts.
pub fn kernel_lowering_sha256(components: &[&str]) -> String {
    let mut hash = Sha256::new();
    hash.update((KERNEL_ADMISSION_SHA256.len() as u64).to_le_bytes());
    hash.update(KERNEL_ADMISSION_SHA256.as_bytes());
    for component in components {
        hash.update((component.len() as u64).to_le_bytes());
        hash.update(component.as_bytes());
    }
    hex::encode(hash.finalize())
}

/// Optional compilation hints that preserve kernel results. Absence leaves the choice to the adapter.
///
/// These hints never define execution agent membership, synchronization, atomics, or numerical precision. Those
/// remain semantic operations and cannot be erased with a schedule. Adapters may ignore a performance hint or reject
/// an unavailable resource budget, but must not change kernel results. Layouts specific to a target belong to adapter
/// options. Portable [`Layout`](ryft_core::Layout) and [`Memory`](ryft_core::Memory) constraints use the existing
/// [`ArrayType`](ryft_core::ArrayType) metadata, including scratch types, so no parallel placement or layout
/// descriptor is introduced. Those type constraints retain their ordinary meaning when hints are erased.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct KernelSchedule {
    /// Requested number of overlapping pipeline stages.
    pipeline_stages: Option<NonZeroUsize>,

    /// Requested number of reusable buffers within a pipeline.
    buffering_depth: Option<NonZeroUsize>,

    /// Maximum scratch bytes available to the adapter, with zero explicitly forbidding scratch.
    maximum_scratch_bytes: Option<usize>,
}

impl KernelSchedule {
    /// Creates an empty schedule that leaves pipeline stages, buffering depth, and scratch budget to the adapter.
    #[inline]
    pub const fn new() -> Self {
        Self { pipeline_stages: None, buffering_depth: None, maximum_scratch_bytes: None }
    }

    /// Requests a nonzero pipeline stage count without changing the semantic definition.
    #[inline]
    pub const fn with_pipeline_stages(self, stages: NonZeroUsize) -> Self {
        Self { pipeline_stages: Some(stages), ..self }
    }

    /// Returns this schedule without an explicit pipeline stage count, leaving the choice to the adapter.
    #[inline]
    pub const fn without_pipeline_stages(self) -> Self {
        Self { pipeline_stages: None, ..self }
    }

    /// Requests a nonzero buffering depth without changing the semantic definition.
    #[inline]
    pub const fn with_buffering_depth(self, depth: NonZeroUsize) -> Self {
        Self { buffering_depth: Some(depth), ..self }
    }

    /// Returns this schedule without an explicit buffering depth, leaving the choice to the adapter.
    #[inline]
    pub const fn without_buffering_depth(self) -> Self {
        Self { buffering_depth: None, ..self }
    }

    /// Limits adapter scratch allocation. A budget of zero is valid and forbids scratch allocation.
    #[inline]
    pub const fn with_maximum_scratch_bytes(self, bytes: usize) -> Self {
        Self { maximum_scratch_bytes: Some(bytes), ..self }
    }

    /// Returns this schedule without an explicit scratch budget, leaving the choice to the adapter.
    #[inline]
    pub const fn without_maximum_scratch_bytes(self) -> Self {
        Self { maximum_scratch_bytes: None, ..self }
    }

    /// Returns the optional pipeline stage count.
    #[inline]
    pub const fn pipeline_stages(&self) -> Option<NonZeroUsize> {
        self.pipeline_stages
    }

    /// Returns the optional buffering depth.
    #[inline]
    pub const fn buffering_depth(&self) -> Option<NonZeroUsize> {
        self.buffering_depth
    }

    /// Returns the optional scratch budget in bytes.
    #[inline]
    pub const fn maximum_scratch_bytes(&self) -> Option<usize> {
        self.maximum_scratch_bytes
    }
}

/// Borrowed immutable definition that passed the executable core verifier.
///
/// The borrow prevents replacing its body or call metadata while an adapter holds this proof. Semantic rewrites
/// require a new definition and a new validation. This is a core proof only, so compiler admission must still check
/// the exact target and options before artifact lookup or compilation. No hardware capability is implied.
#[derive(Debug)]
pub struct VerifiedKernel<'o, Extension: Operation<Type = ArrayIrType> = NoKernelExtension> {
    /// Definition validated by the constructor and immutably borrowed for the lifetime of this proof.
    definition: &'o KernelDefinition<Extension>,
}

impl<'o, Extension: KernelExtension> VerifiedKernel<'o, Extension> {
    /// Verifies initialization, accesses, bounds, output coverage, and the disjointness of mutable windows before
    /// admission. Qualification requires scalar prefetch values to have been specialized. It skips grid enumeration
    /// when [`BlockMapping::tiling_axes`](crate::mappings::BlockMapping::tiling_axes) recognizes a parameter's mapping
    /// with distinct grid coordinates across block axes, and when the grid exceeds `maximum_programs` it also skips
    /// enumeration for non-write-only parameters with single-input affine starts (`Constant`, `Add`, and `Mul` without
    /// dead instructions) whose non-atomic mutations leave at most one varying grid axis unseparated and require any
    /// such unseparated axis to be sequential. Every other parameter is evaluated at every grid point (e.g., diagonal
    /// element starts `(i, i)` on a write-only output). The `maximum_programs` bound applies to this enumeration and to
    /// the first-or-later cases that the body is analyzed in when sequential grid axes carry a window, which are the
    /// combinations of a first and a later case of every such axis (refer to
    /// [launch qualification](crate::initialization)). Verification returns
    /// [`KernelInitializationError::QualificationLimit`] when enumeration would exceed the bound, and also when a
    /// launch has more than one such case and more cases than the bound, even when no parameter is enumerated. The
    /// bound is excluded from semantic and compiler identity.
    ///
    /// # Errors
    ///
    /// Returns the [`KernelInitializationError`] of [`validate_kernel_initialization`] when the definition fails
    /// verification.
    pub fn new(
        definition: &'o KernelDefinition<Extension>,
        maximum_programs: usize,
    ) -> Result<Self, KernelInitializationError> {
        validate_kernel_initialization(definition.body().entry_region_ref(), definition.operation(), maximum_programs)?;
        Ok(Self { definition })
    }
}

impl<'o, Extension: Operation<Type = ArrayIrType>> VerifiedKernel<'o, Extension> {
    /// Returns the exact immutable definition covered by this verification.
    #[inline]
    pub const fn definition(&self) -> &'o KernelDefinition<Extension> {
        self.definition
    }

    /// Returns the observable effects of the verified call boundary, excluding its body.
    ///
    /// Qualification checks the selected windows by a static tiling proof or by enumerating the concrete grid. It
    /// discharges the staging budget check. The call still declares any checks of the mapping program, grid, or
    /// windows that its types do not prove total. An adapter replacing the call must preserve these checks or reject
    /// them, independently of any assertion in the body.
    pub fn boundary_effects(&self) -> EffectClasses {
        self.definition.operation().effect_classes(true)
    }

    /// Returns the observable effects of one application of the verified definition, which is the summary for every
    /// consumer that replaces the call after verifying it (e.g., a backend that builds a custom call). They are the
    /// [`KernelDefinition::effects`] without the assertion that the call declares only because static qualification
    /// may run out of the staging budget (refer to [`KernelCallOperation`](crate::calls::KernelCallOperation)). This
    /// verification completed that qualification, so no failure remains behind that assertion. The assertions of the
    /// mappings, the scalar prefetch conversions, the launch-time grid and window checks, and the body are observable
    /// at every launch and remain.
    pub fn effects(&self) -> EffectsSummary {
        Effects::explicit(self.boundary_effects()).summary().union(self.definition.body().effects())
    }

    /// Admits and compiles this verified kernel for the requested target, options, and schedule by delegating to
    /// [`KernelCompiler::admit_and_compile`]. This function performs no fallback, caching, native loading, or
    /// execution, because the execution integration owns those policies and lifetimes.
    ///
    /// # Errors
    ///
    /// Returns the [`KernelCompilationError`] of [`KernelCompiler::admit_and_compile`] when admission or compilation
    /// fails.
    #[inline]
    pub fn compile<Compiler: KernelCompiler<Extension>>(
        &self,
        compiler: &Compiler,
        target: &Compiler::Target,
        options: &Compiler::Options,
        schedule: &KernelSchedule,
    ) -> Result<Compiler::Output, KernelCompilationError<Compiler::Error>> {
        compiler.admit_and_compile(self, target, options, schedule)
    }
}

impl<Extension: Operation<Type = ArrayIrType>> Copy for VerifiedKernel<'_, Extension> {}

impl<Extension: Operation<Type = ArrayIrType>> Clone for VerifiedKernel<'_, Extension> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

/// Capability implemented by a concrete kernel compiler adapter.
///
/// Implementations are trusted compiler code. Admission checks the entire verified operation family, including exact
/// extension semantics, and must run before artifact lookup. Compilation never chooses another compiler implicitly.
/// Associated outputs may be ready platform artifacts or versioned deferred compiler input, and neither requires an
/// envelope that XLA owns. Runtime buffers, pointers, streams, and outer execution fences are outside this capability.
pub trait KernelCompiler<Extension: Operation<Type = ArrayIrType> = NoKernelExtension> {
    /// Normalized target facts that the adapter owns, including required architecture and compiler compatibility.
    type Target;

    /// Typed adapter options, independent of the portable semantic definition.
    type Options;

    /// Ready artifact or deferred compiler payload that the adapter owns, with its physical argument mapping.
    type Output;

    /// Concrete error of a tool, a compiler, or artifact validation.
    type Error: std::error::Error;

    /// Checks semantic support, target compatibility, installation, and option legality.
    ///
    /// # Errors
    ///
    /// Returns [`KernelCompilationError::Unsupported`] for an unsupported semantic contract,
    /// [`KernelCompilationError::Unavailable`] when a required compiler installation is missing,
    /// [`KernelCompilationError::Incompatible`] when installed tool or target versions do not match the adapter
    /// contract, and [`KernelCompilationError::Compiler`] for any other target, option, or lowering failure.
    fn admit(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Self::Target,
        options: &Self::Options,
        schedule: &KernelSchedule,
    ) -> Result<(), KernelCompilationError<Self::Error>>;

    /// Returns deterministic bytes covering every choice that depends on the compiler, target, options, or schedule.
    /// Implementations must include the adapter and schema versions and the native compiler versions, even when
    /// defaults choose them implicitly. Execution integrations combine this key with the core semantic key and their
    /// own ABI and plugin facts.
    ///
    /// # Errors
    ///
    /// Returns a [`KernelCompilationError`] when the compiler, target, options, or schedule cannot produce a valid
    /// configuration identity (e.g., when a required tool version probe fails or an option is invalid).
    fn configuration_key(
        &self,
        target: &Self::Target,
        options: &Self::Options,
        schedule: &KernelSchedule,
    ) -> Result<Vec<u8>, KernelCompilationError<Self::Error>>;

    /// Compiles an admitted definition into an output that the adapter owns. Implementations must validate tool output
    /// and preserve the logical signature and the alias and effect contract in their physical mapping. Callers must
    /// invoke [`Self::admit`] first or call [`Self::admit_and_compile`], which [`VerifiedKernel::compile`] invokes for
    /// uncached compilation.
    ///
    /// # Errors
    ///
    /// Returns a [`KernelCompilationError`] when lowering, tool invocation, or artifact validation fails.
    fn compile(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Self::Target,
        options: &Self::Options,
        schedule: &KernelSchedule,
    ) -> Result<Self::Output, KernelCompilationError<Self::Error>>;

    /// Admits and compiles a verified definition in a single pass, allowing adapters whose admission builds an
    /// intermediate lowered plan to reuse that plan directly during compilation without lowering a second time.
    /// The default implementation calls [`Self::admit`] followed by [`Self::compile`].
    ///
    /// # Errors
    ///
    /// Returns the [`KernelCompilationError`] of admission when the adapter rejects the kernel, target, options, or
    /// schedule, and otherwise the error of compilation.
    fn admit_and_compile(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Self::Target,
        options: &Self::Options,
        schedule: &KernelSchedule,
    ) -> Result<Self::Output, KernelCompilationError<Self::Error>> {
        self.admit(kernel, target, options, schedule)?;
        self.compile(kernel, target, options, schedule)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::convert::Infallible;
    use std::error::Error as _;

    use pretty_assertions::assert_eq;
    use ryft_core::{
        Array, ArrayIrOperation, ArrayIrValue, ArrayType, DataType, EffectClass, EffectClasses, ProgramBuilder,
        ReferenceRead, ReferenceWrite,
    };

    use crate::authoring::{MappingExpression, ParameterWindow, mapped_call};
    use crate::calls::{KERNEL_CALL_OPERATION_NAME, KernelCallOperation, KernelParameter};
    use crate::grids::{Grid, GridAxis};
    use crate::interpretation::DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS;
    use crate::mappings::{BlockMapping, BoundaryPolicy};
    use crate::validation::KernelParameterAccess;

    use super::*;

    /// Records adapter transitions without importing any execution or native artifact crate.
    struct Compiler {
        /// Admission and compilation calls in their actual order.
        events: RefCell<Vec<&'static str>>,
    }

    impl KernelCompiler for Compiler {
        type Target = bool;
        type Options = u32;
        type Output = Vec<ArrayIrType>;
        type Error = Infallible;

        fn admit(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &bool,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<Infallible>> {
            let _ = (kernel, options, schedule);
            self.events.borrow_mut().push("admit");
            if !target {
                return Err(KernelCompilationError::Unsupported {
                    owner: "test_compiler".to_owned(),
                    operation: KERNEL_CALL_OPERATION_NAME,
                    requested: "scalar arrays".to_owned(),
                    capability: "array support".to_owned(),
                });
            }
            Ok(())
        }

        fn configuration_key(
            &self,
            target: &bool,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<Vec<u8>, KernelCompilationError<Infallible>> {
            let key = format!("test_compiler schema 1 target {target} options {options} schedule {schedule:?}");
            Ok(key.into_bytes())
        }

        fn compile(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &bool,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<Vec<ArrayIrType>, KernelCompilationError<Infallible>> {
            let _ = (target, options, schedule);
            self.events.borrow_mut().push("compile");
            Ok(kernel.definition().operation().output_types())
        }
    }

    /// Constructs a scalar copy through the same tracing API used by a portable authoring frontend.
    fn definition(initialize: bool) -> KernelDefinition {
        let mapping = BlockMapping::new(
            ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new()
                .build(vec![], vec![], vec![])
                .unwrap(),
            vec![],
            BoundaryPolicy::InBounds,
        )
        .unwrap();
        let operation = KernelCallOperation::new(
            Grid::new(vec![]).unwrap(),
            vec![
                KernelParameter::new(
                    ArrayType::scalar(DataType::I32),
                    KernelParameterAccess::ReadOnly,
                    mapping.clone(),
                )
                .unwrap(),
                KernelParameter::new(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly, mapping)
                    .unwrap(),
            ],
        )
        .unwrap();
        KernelDefinition::trace(operation, |(references, coordinates)| {
            let _ = coordinates;
            if initialize {
                references[1].write(&references[0].read()?)?;
            }
            Ok(())
        })
        .unwrap()
    }

    #[test]
    fn test_kernel_compilation_error() {
        let unsupported = KernelCompilationError::<Infallible>::Unsupported {
            owner: "TestCompiler".to_owned(),
            operation: KERNEL_CALL_OPERATION_NAME,
            requested: "scalar arrays".to_owned(),
            capability: "array support".to_owned(),
        };
        assert_eq!(
            unsupported.to_string(),
            format!(
                "kernel compiler `TestCompiler` cannot implement `{KERNEL_CALL_OPERATION_NAME}` \
                 contract `scalar arrays`: missing array support"
            ),
        );
        let unavailable = KernelCompilationError::<Infallible>::Unavailable { message: "tool missing".to_owned() };
        assert_eq!(unavailable.to_string(), "kernel compiler is unavailable: tool missing");
        let incompatible = KernelCompilationError::<Infallible>::Incompatible { message: "schema 2".to_owned() };
        assert_eq!(incompatible.to_string(), "kernel compiler is incompatible: schema 2");

        // Verify Clone, Debug, PartialEq, Eq, and Hash when the adapter error implements those traits.
        assert_eq!(unsupported.clone(), unsupported);
        assert_ne!(unsupported, unavailable);
        assert_ne!(unavailable, incompatible);
        assert_eq!(format!("{unavailable:?}"), "Unavailable { message: \"tool missing\" }");
        let errors = HashMap::from([(unsupported.clone(), 0), (unavailable.clone(), 1), (incompatible.clone(), 2)]);
        assert_eq!(errors.get(&unsupported), Some(&0));
        assert_eq!(errors.get(&unavailable), Some(&1));
        assert_eq!(errors.get(&incompatible), Some(&2));

        // Verify transparent Display and Error forwarding even when the adapter error is not Clone or PartialEq.
        let inner = std::io::Error::other("tool exited with status 1");
        let failed = KernelCompilationError::Compiler(inner);
        assert_eq!(failed.to_string(), "tool exited with status 1");
        assert!(failed.source().is_none());
    }

    #[test]
    fn test_kernel_admission_error_into_compilation_error() {
        let unsupported = KernelAdmissionError::Unsupported {
            operation: KERNEL_CALL_OPERATION_NAME,
            reason: "scalar arrays".to_owned(),
        };
        assert_eq!(
            unsupported.to_string(),
            format!("unsupported kernel operation `{KERNEL_CALL_OPERATION_NAME}`: scalar arrays")
        );
        assert_eq!(
            unsupported.into_compilation_error::<Infallible>("TestCompiler", "array support"),
            KernelCompilationError::Unsupported {
                owner: "TestCompiler".to_owned(),
                operation: KERNEL_CALL_OPERATION_NAME,
                requested: "scalar arrays".to_owned(),
                capability: "array support".to_owned(),
            },
        );
        let unavailable = KernelAdmissionError::Unavailable { message: "tool missing".to_owned() };
        assert_eq!(unavailable.to_string(), "kernel compiler is unavailable: tool missing");
        assert_eq!(
            unavailable.into_compilation_error::<Infallible>("TestCompiler", "array support"),
            KernelCompilationError::Unavailable { message: "tool missing".to_owned() },
        );
        let incompatible = KernelAdmissionError::Incompatible { message: "schema 2".to_owned() };
        assert_eq!(incompatible.to_string(), "kernel compiler is incompatible: schema 2");
        assert_eq!(
            incompatible.into_compilation_error::<Infallible>("TestCompiler", "array support"),
            KernelCompilationError::Incompatible { message: "schema 2".to_owned() },
        );
    }

    #[test]
    fn test_kernel_lowering_sha256() {
        assert_eq!(KERNEL_ADMISSION_SHA256.len(), 64);
        assert_eq!(hex::decode(KERNEL_ADMISSION_SHA256).unwrap().len(), 32);
        let fingerprint = kernel_lowering_sha256(&["load", "store"]);
        assert_eq!(fingerprint.len(), 64);
        assert_eq!(hex::decode(&fingerprint).unwrap().len(), 32);
        assert_eq!(fingerprint, kernel_lowering_sha256(&["load", "store"]));
        assert_ne!(fingerprint, kernel_lowering_sha256(&["store", "load"]));
        assert_ne!(fingerprint, kernel_lowering_sha256(&["loadstore"]));
        // A producer predating the shared window proof used only its own length-prefixed components.
        let mut historical = Sha256::new();
        for component in ["load", "store"] {
            historical.update((component.len() as u64).to_le_bytes());
            historical.update(component);
        }
        assert_ne!(fingerprint, hex::encode(historical.finalize()));
    }

    #[test]
    fn test_kernel_schedule() {
        let default = KernelSchedule::default();
        let scheduled = default.with_maximum_scratch_bytes(0);
        let copied = scheduled;
        assert_eq!(copied, scheduled);
        assert_ne!(default, scheduled);
        assert_eq!(
            format!("{scheduled:?}"),
            "KernelSchedule { pipeline_stages: None, buffering_depth: None, maximum_scratch_bytes: Some(0) }",
        );
        let keys = HashMap::from([(default, 0), (scheduled, 1)]);
        assert_eq!(keys.len(), 2);
        assert_eq!(keys.get(&default), Some(&0));
        assert_eq!(keys.get(&copied), Some(&1));
    }

    #[test]
    fn test_kernel_schedule_new() {
        const SCHEDULE: KernelSchedule = KernelSchedule::new();
        assert_eq!(SCHEDULE, KernelSchedule::default());
        assert_eq!(SCHEDULE.pipeline_stages(), None);
        assert_eq!(SCHEDULE.buffering_depth(), None);
        assert_eq!(SCHEDULE.maximum_scratch_bytes(), None);
    }

    #[test]
    fn test_kernel_schedule_with_pipeline_stages() {
        const STAGES: NonZeroUsize = NonZeroUsize::new(2).unwrap();
        const SCHEDULE: KernelSchedule = KernelSchedule::new().with_pipeline_stages(STAGES);
        assert_eq!(SCHEDULE.pipeline_stages(), Some(STAGES));
        assert_eq!(SCHEDULE.buffering_depth(), None);
        assert_eq!(SCHEDULE.maximum_scratch_bytes(), None);
    }

    #[test]
    fn test_kernel_schedule_without_pipeline_stages() {
        const STAGES: NonZeroUsize = NonZeroUsize::new(2).unwrap();
        const DEPTH: NonZeroUsize = NonZeroUsize::new(3).unwrap();
        const SCHEDULE: KernelSchedule = KernelSchedule::new()
            .with_pipeline_stages(STAGES)
            .with_buffering_depth(DEPTH)
            .with_maximum_scratch_bytes(128)
            .without_pipeline_stages();
        assert_eq!(SCHEDULE.pipeline_stages(), None);
        assert_eq!(SCHEDULE.buffering_depth(), Some(DEPTH));
        assert_eq!(SCHEDULE.maximum_scratch_bytes(), Some(128));
    }

    #[test]
    fn test_kernel_schedule_with_buffering_depth() {
        const DEPTH: NonZeroUsize = NonZeroUsize::new(3).unwrap();
        const SCHEDULE: KernelSchedule = KernelSchedule::new().with_buffering_depth(DEPTH);
        assert_eq!(SCHEDULE.buffering_depth(), Some(DEPTH));
        assert_eq!(SCHEDULE.pipeline_stages(), None);
        assert_eq!(SCHEDULE.maximum_scratch_bytes(), None);
    }

    #[test]
    fn test_kernel_schedule_without_buffering_depth() {
        const STAGES: NonZeroUsize = NonZeroUsize::new(2).unwrap();
        const DEPTH: NonZeroUsize = NonZeroUsize::new(3).unwrap();
        const SCHEDULE: KernelSchedule = KernelSchedule::new()
            .with_pipeline_stages(STAGES)
            .with_buffering_depth(DEPTH)
            .with_maximum_scratch_bytes(128)
            .without_buffering_depth();
        assert_eq!(SCHEDULE.pipeline_stages(), Some(STAGES));
        assert_eq!(SCHEDULE.buffering_depth(), None);
        assert_eq!(SCHEDULE.maximum_scratch_bytes(), Some(128));
    }

    #[test]
    fn test_kernel_schedule_with_maximum_scratch_bytes() {
        const ZERO_SCRATCH: KernelSchedule = KernelSchedule::new().with_maximum_scratch_bytes(0);
        assert_eq!(ZERO_SCRATCH.maximum_scratch_bytes(), Some(0));
        assert_eq!(ZERO_SCRATCH.with_maximum_scratch_bytes(64).maximum_scratch_bytes(), Some(64));
    }

    #[test]
    fn test_kernel_schedule_without_maximum_scratch_bytes() {
        const STAGES: NonZeroUsize = NonZeroUsize::new(2).unwrap();
        const DEPTH: NonZeroUsize = NonZeroUsize::new(3).unwrap();
        const SCHEDULE: KernelSchedule = KernelSchedule::new()
            .with_pipeline_stages(STAGES)
            .with_buffering_depth(DEPTH)
            .with_maximum_scratch_bytes(128)
            .without_maximum_scratch_bytes();
        assert_eq!(SCHEDULE.pipeline_stages(), Some(STAGES));
        assert_eq!(SCHEDULE.buffering_depth(), Some(DEPTH));
        assert_eq!(SCHEDULE.maximum_scratch_bytes(), None);
    }

    #[test]
    fn test_kernel_schedule_pipeline_stages() {
        const STAGES: Option<NonZeroUsize> = KernelSchedule::new().pipeline_stages();
        assert_eq!(STAGES, None);
    }

    #[test]
    fn test_kernel_schedule_buffering_depth() {
        const DEPTH: Option<NonZeroUsize> = KernelSchedule::new().buffering_depth();
        assert_eq!(DEPTH, None);
    }

    #[test]
    fn test_kernel_schedule_maximum_scratch_bytes() {
        const SCRATCH: Option<usize> = KernelSchedule::new().maximum_scratch_bytes();
        assert_eq!(SCRATCH, None);
    }

    #[test]
    fn test_verified_kernel_new() {
        let valid = definition(true);
        let verified = VerifiedKernel::new(&valid, 1).unwrap();
        let copied = verified;
        #[allow(clippy::clone_on_copy)]
        let cloned = verified.clone();
        assert!(std::ptr::eq(verified.definition(), &valid));
        assert!(std::ptr::eq(copied.definition(), &valid));
        assert!(std::ptr::eq(cloned.definition(), &valid));
        assert!(format!("{verified:?}").starts_with("VerifiedKernel { definition: "));

        let invalid = definition(false);
        assert_eq!(
            VerifiedKernel::new(&invalid, 1).map(|verified| std::ptr::eq(verified.definition(), &invalid)),
            Err(KernelInitializationError::IncompleteBody { parameter: 1 }),
        );
    }

    #[test]
    fn test_verified_kernel_definition() {
        let definition = definition(true);
        let borrowed = VerifiedKernel::new(&definition, 1).unwrap().definition();
        assert!(std::ptr::eq(borrowed, &definition));
    }

    #[test]
    fn test_verified_kernel_boundary_effects() {
        let trivial = definition(true);
        assert_eq!(VerifiedKernel::new(&trivial, 1).unwrap().boundary_effects(), EffectClasses::NONE);

        // Coordinate product `c * (1 - c)` on `{0, 1}` is always zero when enumerated, yet its non-affine mapping
        // expression still carries an unproven runtime bounds assertion on the call boundary.
        let coordinate = MappingExpression::GridCoordinate(0);
        let call = mapped_call(
            Grid::new(vec![GridAxis::sequential(2usize)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::I32, [2]),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::ElementStarts {
                    block_shape: vec![2],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![coordinate.clone() * (MappingExpression::Constant(1) - coordinate)],
                },
            )],
            vec![],
        )
        .unwrap();
        let bounded: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            references[0].write(&references[0].read()?)?;
            Ok(())
        })
        .unwrap();
        assert_eq!(
            VerifiedKernel::new(&bounded, 2).unwrap().boundary_effects(),
            EffectClasses::single(EffectClass::OrderedAssertion),
        );
    }

    #[test]
    fn test_verified_kernel_effects() {
        // The reference state of the body is the only effect of a call that staging qualifies.
        let state = EffectClasses::single(EffectClass::OrderedState);
        let scalar = definition(true);
        assert_eq!(scalar.effects().classes(), state);
        assert_eq!(VerifiedKernel::new(&scalar, 1).unwrap().effects(), scalar.effects());

        // An in-place copy whose windows visit the elements in reverse order has no affine proof, so qualification
        // enumerates its grid. Beyond the staging budget its call declares an assertion, which a verification with a
        // sufficient budget discharges.
        let reversed = |programs: usize| -> KernelDefinition {
            let call = mapped_call(
                Grid::new(vec![GridAxis::parallel(programs)]).unwrap(),
                vec![(
                    ArrayType::new_static(DataType::U8, vec![programs]),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![1],
                        boundary: BoundaryPolicy::InBounds,
                        starts: vec![MappingExpression::Constant(programs - 1) - MappingExpression::GridCoordinate(0)],
                    },
                )],
                vec![],
            )
            .unwrap();
            KernelDefinition::trace(call, |(references, _)| {
                references[0].write(&references[0].read()?)?;
                Ok(())
            })
            .unwrap()
        };
        let maximum = DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS;
        let within = reversed(maximum);
        assert_eq!(within.effects().classes(), state);
        assert_eq!(VerifiedKernel::new(&within, maximum).unwrap().effects(), within.effects());
        let beyond = reversed(maximum + 1);
        assert_eq!(beyond.effects().classes(), state.union(EffectClasses::single(EffectClass::OrderedAssertion)));
        assert_eq!(
            VerifiedKernel::new(&beyond, maximum).map(|verified| verified.effects()),
            Err(KernelInitializationError::QualificationLimit { programs: maximum + 1, maximum }),
        );
        let verified = VerifiedKernel::new(&beyond, maximum + 1).unwrap();
        assert_eq!(verified.effects().classes(), state);
        assert!(!verified.effects().has_explicit_ordered_state());
    }

    #[test]
    fn test_verified_kernel_compile() {
        let definition = definition(true);
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let compiler = Compiler { events: RefCell::new(vec![]) };
        assert_eq!(
            verified.compile(&compiler, &true, &1, &KernelSchedule::new()),
            Ok(vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))]),
        );
        assert_eq!(*compiler.events.borrow(), vec!["admit", "compile"]);

        compiler.events.borrow_mut().clear();
        assert_eq!(
            verified.compile(&compiler, &false, &1, &KernelSchedule::new()),
            Err(KernelCompilationError::Unsupported {
                owner: "test_compiler".to_owned(),
                operation: KERNEL_CALL_OPERATION_NAME,
                requested: "scalar arrays".to_owned(),
                capability: "array support".to_owned(),
            }),
        );
        assert_eq!(*compiler.events.borrow(), vec!["admit"]);
    }

    #[test]
    fn test_kernel_compiler_configuration_key() {
        let compiler = Compiler { events: RefCell::new(vec![]) };
        let baseline_schedule = KernelSchedule::new();
        let baseline = compiler.configuration_key(&true, &1, &baseline_schedule).unwrap();
        assert_eq!(compiler.configuration_key(&true, &1, &baseline_schedule).unwrap(), baseline);
        assert_ne!(compiler.configuration_key(&false, &1, &baseline_schedule).unwrap(), baseline);
        assert_ne!(compiler.configuration_key(&true, &2, &baseline_schedule).unwrap(), baseline);

        let staged = baseline_schedule.with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let buffered = baseline_schedule.with_buffering_depth(NonZeroUsize::new(3).unwrap());
        let scratch_limited = baseline_schedule.with_maximum_scratch_bytes(0);
        assert_ne!(compiler.configuration_key(&true, &1, &staged).unwrap(), baseline);
        assert_ne!(compiler.configuration_key(&true, &1, &buffered).unwrap(), baseline);
        assert_ne!(compiler.configuration_key(&true, &1, &scratch_limited).unwrap(), baseline);
        assert_eq!(compiler.configuration_key(&true, &1, &staged.without_pipeline_stages()).unwrap(), baseline);
        assert_eq!(*compiler.events.borrow(), Vec::<&'static str>::new());
    }

    #[test]
    fn test_kernel_compiler_admit_and_compile() {
        /// Adapter that lowers once in [`KernelCompiler::admit_and_compile`] instead of lowering separately in
        /// [`KernelCompiler::admit`] and [`KernelCompiler::compile`].
        struct SinglePassCompiler {
            /// Recorded entry points in invocation order.
            events: RefCell<Vec<&'static str>>,
        }

        impl KernelCompiler for SinglePassCompiler {
            type Target = bool;
            type Options = u32;
            type Output = (u32, Vec<ArrayIrType>);
            type Error = Infallible;

            fn admit(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &bool,
                options: &u32,
                schedule: &KernelSchedule,
            ) -> Result<(), KernelCompilationError<Infallible>> {
                let _ = (kernel, target, options, schedule);
                self.events.borrow_mut().push("admit");
                Ok(())
            }

            fn configuration_key(
                &self,
                target: &bool,
                options: &u32,
                schedule: &KernelSchedule,
            ) -> Result<Vec<u8>, KernelCompilationError<Infallible>> {
                let key = format!("single_pass schema 1 target {target} options {options} schedule {schedule:?}");
                Ok(key.into_bytes())
            }

            fn compile(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &bool,
                options: &u32,
                schedule: &KernelSchedule,
            ) -> Result<(u32, Vec<ArrayIrType>), KernelCompilationError<Infallible>> {
                let _ = (target, schedule);
                self.events.borrow_mut().push("compile");
                Ok((*options, kernel.definition().operation().output_types()))
            }

            fn admit_and_compile(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &bool,
                options: &u32,
                schedule: &KernelSchedule,
            ) -> Result<(u32, Vec<ArrayIrType>), KernelCompilationError<Infallible>> {
                let _ = schedule;
                self.events.borrow_mut().push("admit_and_compile");
                if !target {
                    return Err(KernelCompilationError::Unavailable { message: "target disabled".to_owned() });
                }
                Ok((*options, kernel.definition().operation().output_types()))
            }
        }

        let definition = definition(true);
        let verified = VerifiedKernel::new(&definition, 1).unwrap();

        // Default implementation calls `admit` followed by `compile`, stopping on admission failure.
        let default_compiler = Compiler { events: RefCell::new(vec![]) };
        assert_eq!(
            default_compiler.admit_and_compile(&verified, &true, &7, &KernelSchedule::new()),
            Ok(vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))]),
        );
        assert_eq!(*default_compiler.events.borrow(), vec!["admit", "compile"]);

        default_compiler.events.borrow_mut().clear();
        assert_eq!(
            default_compiler.admit_and_compile(&verified, &false, &7, &KernelSchedule::new()),
            Err(KernelCompilationError::Unsupported {
                owner: "test_compiler".to_owned(),
                operation: KERNEL_CALL_OPERATION_NAME,
                requested: "scalar arrays".to_owned(),
                capability: "array support".to_owned(),
            }),
        );
        assert_eq!(*default_compiler.events.borrow(), vec!["admit"]);

        // Single-pass override runs once without calling `admit` and `compile` separately, including through
        // `VerifiedKernel::compile`.
        let single_pass = SinglePassCompiler { events: RefCell::new(vec![]) };
        assert_eq!(
            single_pass.admit_and_compile(&verified, &true, &9, &KernelSchedule::new()),
            Ok((9, vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))])),
        );
        assert_eq!(
            verified.compile(&single_pass, &false, &9, &KernelSchedule::new()),
            Err(KernelCompilationError::Unavailable { message: "target disabled".to_owned() }),
        );
        assert_eq!(*single_pass.events.borrow(), vec!["admit_and_compile", "admit_and_compile"]);
    }
}
