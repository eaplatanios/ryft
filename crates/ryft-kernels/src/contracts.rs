//! Qualification, selection and lifetime of interchangeable implementations of a computation.
//!
//! A [`KernelContract`] identifies a versioned reference computation, its placed array types, environment, numerical
//! policy and permitted input updates. Each candidate keeps its own definition, semantic key and compiler
//! configuration. Check a single kernel with [`KernelContract::validate_kernel`] or the public boundary of a region
//! with [`KernelContract::validate_region`]. Compare results with [`KernelContract::validate_outputs`] on fresh copies
//! of the same inputs before measuring a candidate. Agreement on one case does not establish equivalence on other
//! inputs. Qualify batched or differentiated computations separately.
//!
//! [`KernelEffects`] classifies the observable effects at the kernel boundary. The contract permits confined reference
//! accesses and ordered assertions. A compiler must preserve those assertions or reject the kernel.
//!
//! A [`KernelCatalog`] holds warmed implementations for one weight generation. It matches the complete contract,
//! including the reference version and permitted updates. A [`KernelVariant`] records the conditions under which its
//! publisher qualified it and the measured cost. The publisher verifies numerical agreement, qualifies the actual
//! launch path and accounts for resources before publication.
//!
//! Selection takes a [`KernelRequest`] describing live conditions. Occupancy counts active logical work items within a
//! fixed physical capacity. Lengths, page numbers, request IDs and prefix contents stay in the input buffers. These
//! values can change without a new contract or compilation. If a graph requires stable addresses, its owner must bind
//! the buffers for the lifetime of the graph and check the actual addresses at launch. Type equality alone cannot
//! establish that a binding is safe.
//!
//! A [`KernelSelection`] borrows its catalog until submission. A [`KernelSubmission`] retains the selected program
//! independently through whole-invocation completion, even after replacement of the catalog. Include the weights,
//! native modules and any reusable storage in the program owner. Use [`KernelSubmission::discard`] to cancel
//! publication and observe any asynchronous error. Neither dropping a submission nor discarding its results rolls back
//! mutations. Use private replacements for state that must survive cancellation.

use std::borrow::Cow;
use std::collections::HashSet;
use std::ops::RangeInclusive;
use std::sync::Arc;
use std::time::Duration;
use std::vec::Drain;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

use ryft_core::{
    Array, ArrayAddressing, ArrayElement, ArrayIrType, ArrayType, DataType, DeviceMesh, EffectClass, EffectsSummary,
    Execution, InstructionId, Layout, ProgramError, TiledLayout, Tolerance, TypeError, Typed, bf16,
    decode_logical_bytes, f16,
};

use crate::compilation::{KernelInstructionLocation, VerifiedKernel};
use crate::operations::KernelExtension;

/// Errors constructing a kernel contract, qualifying an implementation or selecting a warmed program.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum KernelContractError {
    #[error("invalid kernel contract: {message}")]
    Invalid { message: &'static str },

    #[error(transparent)]
    Type(#[from] TypeError),

    #[error("kernel variant `{name}` is already published for this contract")]
    Duplicate { name: String },

    #[error("requested kernel generation {requested} but the published generation is {published}")]
    Generation { requested: u64, published: u64 },

    #[error("no warmed implementation for this kernel contract")]
    Missing,

    #[error("no warmed kernel variant satisfies the request")]
    Incompatible,

    #[error("expected {expected} kernel inputs but received {actual}")]
    InputCount { expected: usize, actual: usize },

    #[error("input {index} has type `{actual}` but the kernel contract requires `{expected}`")]
    InputType { index: usize, expected: ArrayType, actual: ArrayType },

    #[error(
        "kernel cannot be substituted: {message}{}",
        .location.as_ref().map(|location| format!(" at {location}")).unwrap_or_default()
    )]
    Unsupported { message: &'static str, location: Option<Box<KernelInstructionLocation>> },

    #[error("invalid kernel contract alias from output {output} to input {input}: {message}")]
    Alias { output: usize, input: usize, message: &'static str },

    #[error("kernel contract requires aliases {expected:?} but received {actual:?}")]
    Aliases { expected: Vec<(usize, usize)>, actual: Vec<(usize, usize)> },

    #[error("kernel contract output {index} requires exact comparison")]
    RequiresExact { index: usize },

    #[error("expected {expected} kernel contract outputs but received {actual}")]
    OutputCount { expected: usize, actual: usize },

    #[error("output {index} has type `{actual}` but the kernel contract requires `{expected}`")]
    OutputType { index: usize, expected: ArrayType, actual: ArrayType },

    #[error("invalid storage for output {index}: {source}")]
    Storage { index: usize, source: ProgramError },

    #[error("output {index} differs from the reference at logical element {element}")]
    Mismatch { index: usize, element: usize },
}

/// Effects visible at the boundary of a verified kernel or a region whose reference state is confined to its public
/// array updates. Classify its [`EffectsSummary`] after verification so that checks discharged by the verifier no
/// longer contribute assertions. The caller must establish reference confinement independently.
///
/// Deferred work takes precedence over runtime effects. Explicit state and other unsupported effects take precedence
/// over assertions. Each backend decides how to preserve an ordered assertion or reject the call.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum KernelEffects {
    /// The computation has no observable effects beyond its array outputs and confined reference accesses.
    Local,

    /// The computation also requires ordered runtime checks, even when all array outputs are unused.
    OrderedAssertion,

    /// A transformation obligation remains unresolved.
    DeferredWork,

    /// An effect escapes the kernel's array state and assertion contract.
    Unsupported(EffectClass),
}

impl From<EffectsSummary> for KernelEffects {
    fn from(effects: EffectsSummary) -> Self {
        if effects.has_deferred_work() {
            return Self::DeferredWork;
        }

        if effects.has_explicit_ordered_state() {
            return Self::Unsupported(EffectClass::OrderedState);
        }

        let mut result = Self::Local;
        for effect in effects.classes() {
            match effect {
                EffectClass::OrderedState => {}
                EffectClass::OrderedAssertion => result = Self::OrderedAssertion,
                _ => return Self::Unsupported(effect),
            }
        }

        result
    }
}

/// Identifies the runtime capabilities of the devices in a [`KernelEnvironment`]. The backend encodes the platform,
/// runtime version, plugin capabilities and device facts in mesh order. The [`DeviceMesh`] records device identifiers
/// and process ownership separately. Implementations can use different compilers and schedules with the same execution
/// key.
///
/// Equality and hashing use the encoded bytes. Cloning the key shares its immutable storage. Serialization writes the
/// original byte sequence. Deserialization rejects empty sequences just like [`Self::new`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelExecutionKey(Arc<[u8]>);

impl KernelExecutionKey {
    /// Creates a key from a backend's stable encoding of its execution capabilities. The backend is responsible for
    /// distinguishing incompatible environments and keeping the encoding consistent across processes.
    ///
    /// # Errors
    ///
    /// Returns [`KernelContractError::Invalid`] if `bytes` is empty.
    pub fn new(bytes: impl Into<Arc<[u8]>>) -> Result<Self, KernelContractError> {
        let bytes = bytes.into();
        if bytes.is_empty() {
            return Err(KernelContractError::Invalid { message: "empty execution key" });
        }
        Ok(Self(bytes))
    }

    /// Returns the backend's original encoding without copying it.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

impl Serialize for KernelExecutionKey {
    #[inline]
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_bytes().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for KernelExecutionKey {
    #[inline]
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::new(Vec::<u8>::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

/// Identifies the environment in which implementations of a [`KernelContract`] were qualified. All candidates competing
/// under one contract share this environment, including an ordinary fallback. Each candidate can use its own
/// compilation target, options and schedule.
///
/// A [`KernelCatalog`] matches both the ordered device mesh and the [`KernelExecutionKey`] when selecting a device
/// program. With XLA, use `Session::kernel_environment` to derive both from the same session and mesh.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum KernelEnvironment {
    /// The portable host interpreter in the current process.
    Interpreter,

    /// A fixed placement and runtime environment.
    Device {
        /// Physical device and process identifiers in logical mesh order.
        mesh: DeviceMesh,

        /// Runtime capabilities of the devices in `mesh`, in the same order.
        execution: KernelExecutionKey,
    },
}

/// Required agreement with the publisher's reference results. The publisher checks the values before publishing a
/// variant. Catalog selection compares policies by equality, without inferring that one tolerance implies another. Each
/// compiler records its own settings, including the rounding mode, in its configuration.
///
/// Serialization preserves output order and the exact bits of each floating-point tolerance so that measurement caches
/// can distinguish policies without rounding their bounds.
///
/// # Example
///
/// A kernel updates keys and values and returns attention. Only the attention may differ from the reference.
///
/// ```rust
/// # use ryft_core::Tolerance;
/// # use ryft_kernels::KernelNumerics;
/// # fn example() -> Result<(), ryft_core::ProgramError> {
/// let attention = Tolerance::new(0.0, 1.0 / 128.0, 0)?;
/// let policy = KernelNumerics::PerOutput([
///     KernelNumerics::Exact,
///     KernelNumerics::Exact,
///     KernelNumerics::Approximate(attention),
/// ].into());
/// # Ok(())
/// # }
/// # example().unwrap();
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum KernelNumerics {
    /// Require identical element bits, including signed zeros and NaN payloads.
    Exact,

    /// Allow the absolute, relative or ULP error bounds of [`Tolerance`]. For example, a pure relative tolerance
    /// requires numerical equality at a zero reference value.
    Approximate(Tolerance),

    /// Specify one policy for each output in [`KernelContract::output_types`] order. Entries cannot themselves be
    /// per-output policies.
    PerOutput(Arc<[KernelNumerics]>),

    /// Identify an application-defined comparison by a non-blank, stable identifier. Change the identifier whenever the
    /// comparison changes. Validate the results before publishing them. The built-in comparison in
    /// [`KernelContract::validate_outputs`] cannot apply custom policies.
    Custom(Arc<str>),
}

impl KernelNumerics {
    /// Validates a single output policy, including when it applies uniformly to every output.
    fn validate_result(&self) -> Result<(), KernelContractError> {
        match self {
            Self::Exact | Self::Approximate(_) => Ok(()),
            Self::PerOutput(_) => Err(KernelContractError::Invalid { message: "nested per-output numerical policy" }),
            Self::Custom(name) if name.trim().is_empty() => {
                Err(KernelContractError::Invalid { message: "empty custom numerical policy" })
            }
            Self::Custom(_) => Ok(()),
        }
    }
}

impl Serialize for KernelNumerics {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Exact => serializer.serialize_str("exact"),
            Self::Approximate(tolerance) => ("approximate", tolerance).serialize(serializer),
            Self::PerOutput(policies) => ("outputs", policies.as_ref()).serialize(serializer),
            Self::Custom(name) => ("custom", name.as_ref()).serialize(serializer),
        }
    }
}

/// Defines what interchangeable implementations of one computation must agree on in a given environment.
///
/// For example, a single fused attention kernel and a sequence of kernels that compute and merge partial results can
/// satisfy the same contract. They may use different tile sizes, schedules or instructions. The contract fixes the
/// environment, input and output types, placement and required numerical agreement. Each alias permits mutation of one
/// input and makes the resulting state visible at the paired output. Every other input is read-only.
///
/// Supply the reference computation and candidates separately to the tuner. It can compare their results, measure
/// eligible implementations and publish warmed programs in a [`KernelCatalog`]. Use a separate contract for each
/// environment. Changing the reference version or the aliases also requires independent qualification.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelContract {
    /// Identity of the computation, including the interpretation of any state slots.
    name: Arc<str>,

    /// Revision of the reference semantics.
    version: u64,

    /// Device and software environment in which the measurements are valid.
    environment: KernelEnvironment,

    /// Required agreement with the reference results.
    numerics: KernelNumerics,

    /// Physical capacity of the inputs, including any scalar prefetch values.
    inputs: Arc<[ArrayType]>,

    /// Result signature in the order expected by the caller.
    outputs: Arc<[ArrayType]>,

    /// Read-write bindings sorted by output position.
    aliases: Arc<[(usize, usize)]>,
}

impl KernelContract {
    /// Describes the public boundary of a computation. For a single verified kernel, see [`Self::from_kernel`]. The
    /// `contract` function of a generated kernel binder derives the placed types and aliases automatically.
    ///
    /// # Parameters
    ///
    ///   - `name`: Stable name shared by implementations of the same computation.
    ///   - `version`: Revision of the reference semantics. Change it when the computation or state semantics change.
    ///   - `environment`: Device and software environment for which the candidates are qualified.
    ///   - `numerics`: Required agreement with the reference, including any per-output policies.
    ///   - `inputs`: Placed array types in call order, including scalar prefetch values.
    ///   - `outputs`: Placed output types in return order, including updates to mutable inputs.
    ///   - `aliases`: Output and input positions that share state, as returned by
    ///     [`KernelCallOperation::aliases`](crate::KernelCallOperation::aliases). Order does not affect identity.
    ///
    /// # Errors
    ///
    /// Rejects a blank name or custom policy, malformed numerical policies, dynamic shapes, invalid layouts or
    /// placements and repeated, out-of-bounds or differently typed aliases. Updated state requires exact comparison.
    pub fn new(
        name: impl Into<String>,
        version: u64,
        environment: KernelEnvironment,
        numerics: KernelNumerics,
        inputs: Vec<ArrayType>,
        outputs: Vec<ArrayType>,
        mut aliases: Vec<(usize, usize)>,
    ) -> Result<Self, KernelContractError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(KernelContractError::Invalid { message: "empty computation name" });
        }

        if let KernelNumerics::PerOutput(policies) = &numerics {
            if policies.len() != outputs.len() {
                return Err(KernelContractError::Invalid { message: "expected one numerical policy per output" });
            }

            for policy in policies.iter() {
                policy.validate_result()?;
            }
        } else {
            numerics.validate_result()?;
        }

        for r#type in inputs.iter().chain(&outputs) {
            if r#type.static_dimensions().is_none() {
                return Err(KernelContractError::Invalid { message: "expected static array dimensions" });
            }

            if let Some(sharding) = r#type.sharding() {
                r#type.clone().with_sharding(sharding.clone()).map_err(TypeError::from)?;
                if let KernelEnvironment::Device { mesh, .. } = &environment
                    && sharding.mesh() != mesh.logical_mesh()
                {
                    return Err(KernelContractError::Invalid { message: "sharding differs from the device mesh" });
                }
            }

            // A compact layout also checks the storage size when no layout was requested. Keep that choice out of the
            // contract so an unspecified layout stays distinct from an explicit one.
            let layout = r#type
                .layout()
                .cloned()
                .unwrap_or_else(|| Layout::Tiled(TiledLayout::new((0..r#type.rank()).rev().collect(), vec![])));
            r#type.validate_shard_layout(&layout, r#type.sharding(), false)?;
        }

        aliases.sort_unstable();
        let mut aliased_inputs = HashSet::new();
        let mut previous = None;
        for &(output, input) in &aliases {
            if previous == Some(output) {
                return Err(KernelContractError::Alias { output, input, message: "repeated output" });
            }

            if !aliased_inputs.insert(input) {
                return Err(KernelContractError::Alias { output, input, message: "repeated input" });
            }

            let Some(source) = inputs.get(input) else {
                return Err(KernelContractError::Alias { output, input, message: "input out of range" });
            };
            let Some(result) = outputs.get(output) else {
                return Err(KernelContractError::Alias { output, input, message: "output out of range" });
            };

            if source != result {
                return Err(KernelContractError::Alias { output, input, message: "placed types differ" });
            }
            if !matches!(result_policy(&numerics, output), KernelNumerics::Exact) {
                return Err(KernelContractError::RequiresExact { index: output });
            }

            previous = Some(output);
        }

        Ok(Self {
            name: name.into(),
            version,
            environment,
            numerics,
            inputs: inputs.into(),
            outputs: outputs.into(),
            aliases: aliases.into(),
        })
    }

    /// Uses the kernel's semantic key as the name and derives the placed outputs and aliases from the verified
    /// definition. Supply the reference `version` independently of the weight generation. Scalar prefetch values follow
    /// the read-only and read-write parameters in `inputs`.
    ///
    /// # Errors
    ///
    /// Returns an error for an unavailable semantic key, incompatible inputs or any error of [`Self::new`].
    #[inline]
    pub fn from_kernel<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        version: u64,
        environment: KernelEnvironment,
        numerics: KernelNumerics,
        inputs: Vec<ArrayType>,
    ) -> Result<Self, KernelContractError> {
        let definition = kernel.definition();
        let outputs = kernel_outputs(kernel, &inputs)?;
        Self::new(
            definition.semantic_key()?,
            version,
            environment,
            numerics,
            inputs,
            outputs,
            definition.operation().aliases(),
        )
    }

    /// Returns the name shared by implementations of this computation.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the revision of the reference computation.
    #[inline]
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Returns the environment in which implementations of this contract were qualified.
    #[inline]
    pub fn environment(&self) -> &KernelEnvironment {
        &self.environment
    }

    /// Returns the numerical policy used for qualification.
    #[inline]
    pub fn numerics(&self) -> &KernelNumerics {
        &self.numerics
    }

    /// Returns the required placed input types.
    #[inline]
    pub fn input_types(&self) -> &[ArrayType] {
        &self.inputs
    }

    /// Returns the qualified output types.
    #[inline]
    pub fn output_types(&self) -> &[ArrayType] {
        &self.outputs
    }

    /// Returns the pairs of output and input positions in ascending output order.
    #[inline]
    pub fn aliases(&self) -> &[(usize, usize)] {
        &self.aliases
    }

    /// Checks actual inputs without reading array contents, staging a program or consulting a compiler.
    ///
    /// # Errors
    ///
    /// Returns an error for a different input count or the first differing type.
    pub fn validate_inputs<V: Typed<Type = ArrayType>>(&self, inputs: &[V]) -> Result<(), KernelContractError> {
        if inputs.len() != self.inputs.len() {
            return Err(KernelContractError::InputCount { expected: self.inputs.len(), actual: inputs.len() });
        }

        for (index, (input, expected)) in inputs.iter().zip(self.inputs.iter()).enumerate() {
            let actual = input.r#type();
            if actual.as_ref() != expected {
                return Err(KernelContractError::InputType {
                    index,
                    expected: expected.clone(),
                    actual: actual.into_owned(),
                });
            }
        }

        Ok(())
    }

    /// Checks one verified definition against the placed inputs of the reference. Specialize symbolic grid extents and
    /// scalar prefetches before verification. The compiler must still support the definition on the target, preserve
    /// ordered checks and enforce all schedule and resource limits.
    ///
    /// # Errors
    ///
    /// Rejects unresolved transformation obligations, opaque state or external effects beyond ordered assertions.
    /// Propagates errors inferring the candidate's placed output types and checking its public boundary with
    /// [`Self::validate_region`].
    pub fn validate_kernel<Extension: KernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
    ) -> Result<(), KernelContractError> {
        if let Some(message) = unsupported_effect(kernel.effects()) {
            let entry = kernel.definition().body().entry_region_ref();
            let location = entry.instructions().iter().enumerate().find_map(|(index, instruction)| {
                (unsupported_effect(entry.instruction_effects(index).ok()?) == Some(message)).then(|| {
                    Box::new(KernelInstructionLocation::new(
                        InstructionId::new(entry.id(), index),
                        instruction.provenance().clone(),
                    ))
                })
            });
            return Err(KernelContractError::Unsupported { message, location });
        }

        let outputs = kernel_outputs(kernel, &self.inputs)?;
        self.validate_region(&self.inputs, &outputs, &kernel.definition().operation().aliases())
    }

    /// Checks the external boundary of a candidate. A region can have private intermediates and a different number of
    /// launches. Its owner must ensure that all writes outside the region are represented in `aliases`.
    ///
    /// # Errors
    ///
    /// Rejects differences in array counts, types at each position, placement or alias pairs. Reordering the alias list
    /// is allowed. Swapping inputs of the same type passes these checks. Compare the results with
    /// [`Self::validate_outputs`] on inputs that distinguish their roles.
    pub fn validate_region(
        &self,
        inputs: &[ArrayType],
        outputs: &[ArrayType],
        aliases: &[(usize, usize)],
    ) -> Result<(), KernelContractError> {
        self.validate_inputs(inputs)?;
        self.validate_output_count(outputs.len())?;

        for (index, (expected, actual)) in self.output_types().iter().zip(outputs).enumerate() {
            if expected != actual {
                return Err(KernelContractError::OutputType {
                    index,
                    expected: expected.clone(),
                    actual: actual.clone(),
                });
            }
        }

        if self.aliases.len() != aliases.len() || !self.aliases.iter().all(|alias| aliases.contains(alias)) {
            return Err(KernelContractError::Aliases { expected: self.aliases.to_vec(), actual: aliases.to_vec() });
        }

        Ok(())
    }

    /// Checks whether the built-in comparison can qualify this contract. A publisher with a custom validator can still
    /// register its own qualified implementations in a [`KernelCatalog`].
    ///
    /// # Errors
    ///
    /// Rejects custom policies and approximate comparisons on types other than `f16`, `bf16`, `f32` and `f64`.
    pub fn validate_comparison(&self) -> Result<(), KernelContractError> {
        let policies = match &self.numerics {
            KernelNumerics::PerOutput(policies) => policies.as_ref(),
            policy => std::slice::from_ref(policy),
        };

        if policies.iter().any(|policy| matches!(policy, KernelNumerics::Custom(_))) {
            return Err(KernelContractError::Invalid { message: "custom policies require a separate validator" });
        }

        for (index, output) in self.outputs.iter().enumerate() {
            if matches!(result_policy(&self.numerics, index), KernelNumerics::Approximate(_))
                && !matches!(output.data_type(), DataType::F16 | DataType::BF16 | DataType::F32 | DataType::F64)
            {
                return Err(KernelContractError::RequiresExact { index });
            }
        }

        Ok(())
    }

    /// Compares complete reference and candidate results in public output order, including every updated input. Host
    /// readback can change the placement and layout. Compare logical elements in row-major order after validating the
    /// physical storage. [`Self::validate_region`] checks placement separately before execution.
    ///
    /// Exact comparison preserves every bit, including signed zeros and NaN payloads. Approximate comparison accepts
    /// finite values within the absolute, relative or ULP tolerance. Relative error uses the reference as denominator
    /// and the ULP distance between signed zeros is zero. Non-finite values still require identical bits.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::validate_comparison`]. Rejects an invalid output count, shape, element type or
    /// storage on either side, or the first differing element.
    pub fn validate_outputs(&self, expected: &[Array], actual: &[Array]) -> Result<(), KernelContractError> {
        self.validate_comparison()?;
        self.validate_output_count(expected.len())?;
        self.validate_output_count(actual.len())?;

        for (index, (reference, candidate)) in expected.iter().zip(actual).enumerate() {
            let output = &self.output_types()[index];
            for array in [reference, candidate] {
                let r#type = array.r#type();
                if r#type.shape() != output.shape() || r#type.data_type() != output.data_type() {
                    return Err(KernelContractError::OutputType {
                        index,
                        expected: output.clone(),
                        actual: r#type.into_owned(),
                    });
                }
            }

            let expected = logical_bytes(reference).map_err(|source| KernelContractError::Storage { index, source })?;
            let actual = logical_bytes(candidate).map_err(|source| KernelContractError::Storage { index, source })?;
            if expected == actual {
                continue;
            }

            let data_type = output.data_type();
            let width = data_type.bit_width().div_ceil(8);
            let policy = result_policy(&self.numerics, index);

            for (element, (left, right)) in expected.chunks_exact(width).zip(actual.chunks_exact(width)).enumerate() {
                if left == right {
                    continue;
                }
                if let KernelNumerics::Approximate(tolerance) = policy
                    && within_tolerance(data_type, left, right, *tolerance)
                {
                    continue;
                }
                return Err(KernelContractError::Mismatch { index, element });
            }
        }

        Ok(())
    }

    /// Checks the arity before comparing types or pairing up host arrays.
    fn validate_output_count(&self, actual: usize) -> Result<(), KernelContractError> {
        let expected = self.output_types().len();
        if actual != expected {
            return Err(KernelContractError::OutputCount { expected, actual });
        }

        Ok(())
    }
}

/// Validate each buffer and compare dense results in place, especially large read-write state.
fn logical_bytes(array: &Array) -> Result<Cow<'_, [u8]>, ProgramError> {
    let r#type = array.r#type();
    let bytes = array.storage_bytes();
    if r#type.has_contiguous_row_major_layout() {
        ArrayAddressing::new(r#type.into_owned())?.validate_storage_bytes(bytes)?;
        Ok(Cow::Borrowed(bytes))
    } else {
        decode_logical_bytes(&r#type, bytes).map(Cow::Owned)
    }
}

/// Maps the portable effect classification to the diagnostic shared by a kernel and its offending instruction.
fn unsupported_effect(effects: EffectsSummary) -> Option<&'static str> {
    match KernelEffects::from(effects) {
        KernelEffects::Local | KernelEffects::OrderedAssertion => None,
        KernelEffects::DeferredWork => Some("kernel has unresolved transformation obligations"),
        KernelEffects::Unsupported(_) => Some("kernel has effects outside its public array state"),
    }
}

/// Resolves the uniform or per-output policy of a validated contract.
fn result_policy(numerics: &KernelNumerics, index: usize) -> &KernelNumerics {
    match numerics {
        KernelNumerics::PerOutput(policies) => &policies[index],
        policy => policy,
    }
}

/// Compares two distinct encodings. Count representable steps in the original precision, collapsing signed zeros.
fn within_tolerance(data_type: DataType, expected: &[u8], actual: &[u8], tolerance: Tolerance) -> bool {
    let decode = |bytes: &[u8]| match data_type {
        DataType::F16 => f16::decode(bytes).to_f64(),
        DataType::BF16 => bf16::decode(bytes).to_f64(),
        DataType::F32 => f64::from(f32::decode(bytes)),
        DataType::F64 => f64::decode(bytes),
        _ => unreachable!("comparison validation checks approximate output types"),
    };
    let reference = decode(expected);
    let value = decode(actual);
    if !reference.is_finite() || !value.is_finite() {
        return false;
    }

    let error = (reference - value).abs();
    if error <= tolerance.absolute() {
        return true;
    }

    // For opposite signs, the subtraction can overflow even when the relative error is small.
    if reference != 0.0 {
        let relative = if error.is_finite() { error / reference.abs() } else { 1.0 + (value / reference).abs() };
        if relative <= tolerance.relative() {
            return true;
        }
    }

    let magnitude = |bytes: &[u8]| {
        let mut bits = [0; 8];
        bits[..bytes.len()].copy_from_slice(bytes);
        u64::from_le_bytes(bits) & ((1 << (data_type.bit_width() - 1)) - 1)
    };
    let left = magnitude(expected);
    let right = magnitude(actual);
    let distance =
        if reference.is_sign_negative() == value.is_sign_negative() { left.abs_diff(right) } else { left + right };
    distance <= tolerance.units_of_least_precision() as u64
}

/// Infers the public output types of a candidate at the contract's input placement.
fn kernel_outputs<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    inputs: &[ArrayType],
) -> Result<Vec<ArrayType>, TypeError> {
    let types = inputs.iter().cloned().map(ArrayIrType::Array).collect::<Vec<_>>();
    kernel
        .definition()
        .operation()
        .output_types_for(&types)?
        .iter()
        .map(<&ArrayType>::try_from)
        .map(|r#type| r#type.cloned())
        .collect()
}

/// Graph execution qualified for an implementation. A request must match the mode exactly.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum KernelReplay {
    /// Ordinary submissions without capture.
    #[default]
    Uncaptured,

    /// Only supported segments replay. Other launches stay outside capture.
    Segmented,

    /// A single graph covers the entire region described by the contract.
    Whole,
}

/// Conditions and measured costs of one warmed implementation. Record separate variants for occupancy ranges with
/// different performance. Costs describe the complete region on the same workload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelVariant {
    /// Implementation and configuration identifier within its contract.
    name: String,

    /// Inclusive range of qualified active work item counts.
    occupancy: RangeInclusive<usize>,

    /// One-time preparation, including compilation, module loading and graph setup.
    startup: Duration,

    /// Median latency through completion, excluding preparation.
    median: Duration,

    /// 95th percentile latency through completion.
    p95: Duration,

    /// Temporary storage required to execute the variant.
    scratch_bytes: u64,

    /// Whether active slots may change between submissions.
    changing_membership: bool,

    /// Whether this implementation is reserved for requests with no applicable primary variant.
    fallback: bool,

    /// Scope of the qualified capture.
    replay: KernelReplay,
}

impl KernelVariant {
    /// Creates an uncaptured primary variant for fixed membership with no scratch requirement.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty name or range, or a 95th percentile smaller than the median.
    pub fn new(
        name: impl Into<String>,
        occupancy: RangeInclusive<usize>,
        startup: Duration,
        median: Duration,
        p95: Duration,
    ) -> Result<Self, KernelContractError> {
        let name = name.into();
        if name.trim().is_empty() || occupancy.is_empty() || p95 < median {
            return Err(KernelContractError::Invalid { message: "invalid variant name, occupancy or latency" });
        }

        Ok(Self {
            name,
            occupancy,
            startup,
            median,
            p95,
            scratch_bytes: 0,
            changing_membership: false,
            fallback: false,
            replay: KernelReplay::Uncaptured,
        })
    }

    /// Sets the required temporary storage in bytes.
    #[inline]
    pub fn with_scratch_bytes(mut self, bytes: u64) -> Self {
        self.scratch_bytes = bytes;
        self
    }

    /// Records whether this variant supports a change of active slots.
    #[inline]
    pub fn with_changing_membership(mut self, supported: bool) -> Self {
        self.changing_membership = supported;
        self
    }

    /// Reserves the variant for requests with no compatible primary when `fallback` is true.
    #[inline]
    pub fn with_fallback(mut self, fallback: bool) -> Self {
        self.fallback = fallback;
        self
    }

    /// Records the actual qualified graph mode. This field does not enable capture in a backend.
    #[inline]
    pub fn with_replay(mut self, replay: KernelReplay) -> Self {
        self.replay = replay;
        self
    }

    /// Returns the implementation identifier.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the qualified range of active work items.
    #[inline]
    pub fn occupancy(&self) -> RangeInclusive<usize> {
        self.occupancy.clone()
    }

    /// Returns the measured one-time preparation cost.
    #[inline]
    pub fn startup(&self) -> Duration {
        self.startup
    }

    /// Returns the measured median latency.
    #[inline]
    pub fn median(&self) -> Duration {
        self.median
    }

    /// Returns the measured 95th percentile latency.
    #[inline]
    pub fn p95(&self) -> Duration {
        self.p95
    }

    /// Returns the required temporary storage in bytes.
    #[inline]
    pub fn scratch_bytes(&self) -> u64 {
        self.scratch_bytes
    }

    /// Returns whether the active slots can change between calls.
    #[inline]
    pub fn supports_changing_membership(&self) -> bool {
        self.changing_membership
    }

    /// Returns whether this is a fallback implementation.
    #[inline]
    pub fn is_fallback(&self) -> bool {
        self.fallback
    }

    /// Returns the qualified replay mode.
    #[inline]
    pub fn replay(&self) -> KernelReplay {
        self.replay
    }

    /// Returns whether the live request fits this implementation's qualified envelope.
    fn accepts(&self, request: KernelRequest) -> bool {
        self.occupancy.contains(&request.occupancy)
            && self.scratch_bytes <= request.scratch_limit
            && self.p95 <= request.latency_limit
            && (!request.changing_membership || self.changing_membership)
            && self.replay == request.replay
    }
}

/// Live admission conditions, separate from the [`KernelContract`] and the compiled artifact.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct KernelRequest {
    /// Required weight generation.
    generation: u64,

    /// Active logical work items.
    occupancy: usize,

    /// Available temporary storage.
    scratch_limit: u64,

    /// Maximum admitted 95th percentile latency.
    latency_limit: Duration,

    /// Whether a request changes the assignment of work to slots.
    changing_membership: bool,

    /// Required graph mode.
    replay: KernelReplay,
}

impl KernelRequest {
    /// Requests uncaptured execution with fixed membership and no storage or latency limit.
    #[inline]
    pub fn new(generation: u64, occupancy: usize) -> Self {
        Self {
            generation,
            occupancy,
            scratch_limit: u64::MAX,
            latency_limit: Duration::MAX,
            changing_membership: false,
            replay: KernelReplay::Uncaptured,
        }
    }

    /// Limits temporary storage to the available bytes.
    #[inline]
    pub fn with_scratch_limit(mut self, bytes: u64) -> Self {
        self.scratch_limit = bytes;
        self
    }

    /// Limits admission by the measured 95th percentile. This cannot guarantee a deadline.
    #[inline]
    pub fn with_latency_limit(mut self, limit: Duration) -> Self {
        self.latency_limit = limit;
        self
    }

    /// Requires support for changed slot assignments when `changed` is true.
    #[inline]
    pub fn with_changing_membership(mut self, changed: bool) -> Self {
        self.changing_membership = changed;
        self
    }

    /// Requires an exact graph mode match, including for fallback variants.
    #[inline]
    pub fn with_replay(mut self, replay: KernelReplay) -> Self {
        self.replay = replay;
        self
    }
}

/// Already warmed programs for a single weight generation. Use a common program type `P` for the competing
/// implementations. It can be an enum or include owners of immutable bound weights. Mutation requires exclusive access,
/// so selection and submission cannot span an invalidation.
#[derive(Debug)]
pub struct KernelCatalog<P> {
    /// Generation shared by every published program.
    generation: u64,

    /// Small finite set of qualified variants, in publication order.
    entries: Vec<Entry<P>>,
}

impl<P> KernelCatalog<P> {
    /// Creates an empty catalog for `generation`.
    #[inline]
    pub fn new(generation: u64) -> Self {
        Self { generation, entries: Vec::new() }
    }

    /// Returns the generation accepted for new requests.
    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Lists warmed alternatives for this exact contract in publication order.
    #[inline]
    pub fn variants(&self, contract: &KernelContract) -> impl Iterator<Item = &KernelVariant> {
        self.entries.iter().filter(move |entry| &entry.contract == contract).map(|entry| &entry.variant)
    }

    /// Publishes a qualified program. The publisher must check the program against the contract, including its results
    /// and numerical policy, and own the resources required by the program for this generation.
    ///
    /// # Errors
    ///
    /// Returns [`KernelContractError::Duplicate`] if the name is already in use for this contract.
    pub fn publish(
        &mut self,
        contract: &KernelContract,
        variant: KernelVariant,
        program: P,
    ) -> Result<(), KernelContractError> {
        if self.variants(contract).any(|published| published.name == variant.name) {
            return Err(KernelContractError::Duplicate { name: variant.name });
        }

        self.entries.push(Entry { contract: contract.clone(), variant, program: Arc::new(program) });
        Ok(())
    }

    /// Removes every implementation of the given contract from future selection and returns the number removed. Pending
    /// submissions keep their selected program alive.
    pub fn invalidate(&mut self, contract: &KernelContract) -> usize {
        let count = self.entries.len();
        self.entries.retain(|entry| &entry.contract != contract);
        count - self.entries.len()
    }

    /// Replaces the entire catalog with an independently prepared generation. Prior submissions retain their programs
    /// but no new request can select one from the old generation.
    ///
    /// # Errors
    ///
    /// Returns an error without changing the catalog if the new generation does not strictly increase.
    pub fn replace(&mut self, next: Self) -> Result<(), KernelContractError> {
        if next.generation <= self.generation {
            return Err(KernelContractError::Invalid { message: "replacement generation must increase" });
        }
        *self = next;
        Ok(())
    }

    /// Selects the compatible primary with the lowest median, breaking ties by tail latency and then publication order.
    /// Only if all primaries are ineligible does the same ranking apply to fallbacks. This path does not trace,
    /// compile, upload buffers or retry a failed submission.
    ///
    /// # Errors
    ///
    /// Distinguishes stale or future generations, unknown contracts and requests outside every warmed variant.
    pub fn select(
        &self,
        contract: &KernelContract,
        request: KernelRequest,
    ) -> Result<KernelSelection<'_, P>, KernelContractError> {
        if request.generation != self.generation {
            return Err(KernelContractError::Generation { requested: request.generation, published: self.generation });
        }

        let mut candidates = self.entries.iter().filter(|entry| &entry.contract == contract).peekable();
        if candidates.peek().is_none() {
            return Err(KernelContractError::Missing);
        }

        let entry = candidates
            .filter(|entry| entry.variant.accepts(request))
            .min_by_key(|entry| (entry.variant.fallback, entry.variant.median, entry.variant.p95))
            .ok_or(KernelContractError::Incompatible)?;

        Ok(KernelSelection { generation: self.generation, entry })
    }
}

/// A borrowed choice of program for one request. Submit before changing the catalog.
#[derive(Debug)]
pub struct KernelSelection<'o, P> {
    /// Generation checked at selection.
    generation: u64,

    /// Matching published entry.
    entry: &'o Entry<P>,
}

impl<P> KernelSelection<'_, P> {
    /// Returns the measurements and admission limits of the selected program.
    #[inline]
    pub fn variant(&self) -> &KernelVariant {
        &self.entry.variant
    }

    /// Borrows the warmed program, for example to place inputs in its session before submission.
    #[inline]
    pub fn program(&self) -> &P {
        &self.entry.program
    }

    /// Validates actual input types, then calls `submit` once. The backend must validate any remaining constraints,
    /// including device ownership, buffer lifetimes, aliasing and data-dependent indices. Its [`Execution`] must cover
    /// every use of the selected resources. Report errors before enqueue with [`Execution::ready`]. After enqueue a
    /// backend must establish completion even if reconstruction fails.
    ///
    /// # Errors
    ///
    /// Returns the error of [`KernelContract::validate_inputs`] before invoking `submit`.
    pub fn submit<V: Typed<Type = ArrayType>, T, E>(
        self,
        inputs: Vec<V>,
        submit: impl FnOnce(&P, Vec<V>) -> Execution<T, E>,
    ) -> Result<KernelSubmission<P, T, E>, KernelContractError> {
        self.entry.contract.validate_inputs(&inputs)?;
        let program = self.entry.program.clone();
        let execution = submit(&program, inputs);
        Ok(KernelSubmission {
            generation: self.generation,
            predecessors: Vec::new(),
            execution: Some(execution),
            program,
        })
    }
}

/// Submission that pins its warmed program through completion. Dropping it waits for completion and discards the
/// result, including any error. Await or discard explicitly to observe failures.
#[must_use = "await the submission or discard its result after completion"]
pub struct KernelSubmission<P, T, E> {
    /// Generation used to execute this submission.
    generation: u64,

    /// Earlier invocations whose pending output handles were passed to the next stage.
    predecessors: Vec<Execution<(), E>>,

    /// Last invocation. Absent after a wait or if a predecessor failed to produce output handles.
    execution: Option<Execution<T, E>>,

    /// Keeps the program and its bound resources alive until the invocation has drained.
    program: Arc<P>,
}

impl<P, T, E> KernelSubmission<P, T, E> {
    /// Returns the generation of this result even after a catalog replacement.
    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Checks the entire chain without blocking. Returns `Ok(false)` while any stage is pending, even after another
    /// stage fails. Await the submission to observe reconstruction errors.
    ///
    /// # Errors
    ///
    /// Returns the first asynchronous failure in submission order once all stages are terminal.
    pub fn is_ready(&self) -> Result<bool, E> {
        let mut result = Ok(true);
        let previous = self.predecessors.iter().map(Execution::is_ready);

        for status in previous.chain(self.execution.iter().map(Execution::is_ready)) {
            if matches!(status, Ok(false)) {
                return Ok(false);
            }
            result = result.and(status);
        }
        result
    }

    /// Enqueues work on the pending output handles immediately, without first waiting for the producer. For example,
    /// the next stage can enqueue a copy into an owned host buffer. The backend must order the copy after the producer
    /// and return an [`Execution`] covering every use of the destination. Never read pending storage on the host from
    /// `submit`. The [submission contract](KernelSelection::submit) applies to each stage.
    ///
    /// If a stage cannot produce handles, later callbacks are skipped. An asynchronous failure can arrive after all
    /// stages have been submitted. Waiting, discarding and dropping drain every submitted stage before releasing the
    /// program, even on failure.
    pub fn then<U>(mut self, submit: impl FnOnce(T) -> Execution<U, E>) -> KernelSubmission<P, U, E> {
        let mut output = None;
        if let Some(producer) = self.execution.take() {
            // Retain the original completion and its error mapping, including on a reconstruction failure. Install it
            // before invoking user code so unwinding also drains the producer.
            self.predecessors.push(producer.and_then(|value| {
                output = Some(value);
                Ok(())
            }));
        }

        let execution = output.map(submit);
        KernelSubmission {
            generation: self.generation,
            predecessors: std::mem::take(&mut self.predecessors),
            execution,
            program: Arc::clone(&self.program),
        }
    }

    /// Waits for completion before releasing the selected program.
    ///
    /// # Errors
    ///
    /// Returns the first failure in submission order. Within each stage completion failures take precedence over
    /// reconstruction failures, as for [`Execution::r#await`](<Execution::await>).
    #[inline]
    pub fn r#await(mut self) -> Result<T, E> {
        Ok(self.drain()?.expect("only a failed predecessor can prevent submission"))
    }

    /// Cancels publication, drains submitted work and discards any successful result.
    ///
    /// # Errors
    ///
    /// Reports the same failures as [`Self::r#await`](<Self::await>).
    #[inline]
    pub fn discard(self) -> Result<(), E> {
        self.r#await().map(drop)
    }

    /// Retain the first failure while waiting for all stages, including during implicit cancellation.
    fn drain(&mut self) -> Result<Option<T>, E> {
        // A completion's error mapper can panic. Keep the unvisited stages guarded until the last wait finishes.
        let mut pending =
            SubmissionDrain { predecessors: self.predecessors.drain(..), execution: self.execution.take() };
        let mut previous = Ok(());
        for execution in pending.predecessors.by_ref() {
            previous = previous.and(execution.r#await());
        }
        previous.and(pending.execution.take().map(Execution::r#await).transpose())
    }
}

impl<P, T, E> Drop for KernelSubmission<P, T, E> {
    #[inline]
    fn drop(&mut self) {
        // There is no caller to receive an asynchronous failure on implicit cancellation.
        let _ = self.drain();
    }
}

/// Waits for any remaining stages before [`KernelSubmission`] releases the program during unwinding.
struct SubmissionDrain<'o, T, E> {
    /// Earlier stages that have not been awaited yet, in submission order.
    predecessors: Drain<'o, Execution<(), E>>,

    /// Final stage, which produces the result. It is `None` once awaited or if it was never submitted.
    execution: Option<Execution<T, E>>,
}

impl<T, E> Drop for SubmissionDrain<'_, T, E> {
    fn drop(&mut self) {
        // A predecessor can still be using the program even if the next stage failed to submit. Keep waiting while
        // unwinding from a panicking error mapper, because the program must outlive its users. If a second mapper
        // panics during that wait, the process aborts.
        for execution in self.predecessors.by_ref() {
            let _ = execution.r#await();
        }
        if let Some(execution) = self.execution.take() {
            let _ = execution.r#await();
        }
    }
}

/// A published variant and the resources shared with its outstanding submissions.
#[derive(Debug)]
struct Entry<P> {
    /// Exact contract required by this variant.
    contract: KernelContract,

    /// Limits and measurements for selection.
    variant: KernelVariant,

    /// The warmed program, its bindings and their owners.
    program: Arc<P>,
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Weak};
    use std::time::Duration;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array, ArrayType, Context, DataType, Device, DeviceMesh, DimensionBounds, DimensionVariable, EffectClass,
        EffectClasses, Effects, EffectsSummary, Execution, InstructionId, Layout, LogicalMesh, MeshAxis, MeshAxisType,
        PrintOperation, ReferenceCompletion, ReferenceCompletionBackend, ReferenceRead, ReferenceWrite, Shape,
        Sharding, ShardingDimension, ShardingError, StridedLayout, TiledLayout, Tolerance, TypeError, Typed, bf16, f16,
    };
    use ryft_macros::kernel;

    use crate::calls::{KernelCallOperation, KernelDefinition, KernelParameter};
    use crate::grids::Grid;
    use crate::validation::KernelParameterAccess::{ReadOnly, WriteOnly};

    use super::KernelEnvironment::Interpreter;
    use super::KernelNumerics::{Approximate, Custom, Exact, PerOutput};
    use super::{
        KernelCatalog, KernelContract, KernelContractError, KernelEffects, KernelEnvironment, KernelExecutionKey,
        KernelInstructionLocation, KernelNumerics, KernelReplay, KernelRequest, KernelVariant, unsupported_effect,
    };

    /// Doubles a single vector in a verified kernel.
    #[kernel(crate = "crate")]
    fn double(
        #[input(data_type = I32, rank = 1)] input: &Array,
        #[output(data_type = I32, shape = [input.shape()[0]])] output: &mut Array,
    ) {
        output.store(input.load() + input.load());
    }

    /// One physical device with the given execution key.
    fn device_environment(id: usize, execution: &[u8]) -> KernelEnvironment {
        let logical = LogicalMesh::new(vec![MeshAxis::new("x", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let mesh = DeviceMesh::new(logical, vec![Device::new(id, 0)]).unwrap();
        KernelEnvironment::Device { mesh, execution: KernelExecutionKey::new(execution).unwrap() }
    }

    /// One fixed region signature shared by the ranking and lifetime tests.
    fn contract() -> KernelContract {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        KernelContract::new("step", 1, Interpreter, Exact, vec![vector.clone()], vec![vector], vec![]).unwrap()
    }

    /// Two interchangeable slots whose positions determine which inputs a candidate can update.
    fn slots(
        version: u64,
        numerics: KernelNumerics,
        aliases: Vec<(usize, usize)>,
    ) -> Result<KernelContract, KernelContractError> {
        let types = vec![ArrayType::scalar(DataType::F32); 2];
        KernelContract::new("swap", version, Interpreter, numerics, types.clone(), types, aliases)
    }

    /// One result with a specified numerical policy.
    fn result(r#type: ArrayType, numerics: KernelNumerics) -> KernelContract {
        KernelContract::new("result", 1, Interpreter, numerics, vec![], vec![r#type], vec![]).unwrap()
    }

    /// Records the costs of a warmed two-slot implementation.
    fn variant(name: &str, median: u64, p95: u64) -> KernelVariant {
        KernelVariant::new(
            name,
            1..=2,
            Duration::from_secs(1),
            Duration::from_micros(median),
            Duration::from_micros(p95),
        )
        .unwrap()
    }

    /// The last owner of the weights must survive the actual wait, including during implicit cancellation.
    struct Pending {
        weights: Weak<()>,
        waited: Arc<AtomicBool>,
    }

    impl ReferenceCompletionBackend for Pending {
        fn r#await(&self) -> Result<(), Arc<str>> {
            assert!(self.weights.upgrade().is_some());
            self.waited.store(true, Ordering::SeqCst);
            Ok(())
        }

        fn is_ready(&self) -> Result<bool, Arc<str>> {
            Ok(self.waited.load(Ordering::SeqCst))
        }
    }

    #[test]
    fn test_kernel_effects_from() {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let (definition, _) = double::specialize(&vector).unwrap();
        let local = definition.verify().unwrap().effects();
        assert_eq!(local.classes(), EffectClasses::single(EffectClass::OrderedState));
        assert_eq!(KernelEffects::from(EffectsSummary::PURE), KernelEffects::Local);
        assert_eq!(KernelEffects::from(local), KernelEffects::Local);

        let assertion = Effects::explicit(EffectClasses::single(EffectClass::OrderedAssertion)).summary();
        let explicit = Effects::explicit(EffectClasses::single(EffectClass::OrderedState)).summary();
        assert_eq!(KernelEffects::from(local.union(assertion)), KernelEffects::OrderedAssertion);

        for effect in [EffectClass::OrderedIo, EffectClass::DeviceOrderedIo, EffectClass::UnorderedIo] {
            let effects = assertion.union(Effects::explicit(EffectClasses::single(effect)).summary());
            assert_eq!(KernelEffects::from(effects), KernelEffects::Unsupported(effect));
            assert_eq!(
                KernelEffects::from(effects.union(explicit)),
                KernelEffects::Unsupported(EffectClass::OrderedState)
            );
        }

        assert_eq!(KernelEffects::from(explicit.union(EffectsSummary::DEFERRED_WORK)), KernelEffects::DeferredWork);
    }

    #[test]
    fn test_kernel_execution_key_new() {
        assert_eq!(
            KernelExecutionKey::new(Vec::new()),
            Err(KernelContractError::Invalid { message: "empty execution key" })
        );

        let key = KernelExecutionKey::new(vec![0, 1, 255]).unwrap();
        assert_eq!(key, KernelExecutionKey::new(&[0, 1, 255][..]).unwrap());
        assert_ne!(key, KernelExecutionKey::new(vec![255, 1, 0]).unwrap());
    }

    #[test]
    fn test_kernel_execution_key_as_bytes() {
        let bytes: Arc<[u8]> = Arc::new([0, 1, 255]);
        let key = KernelExecutionKey::new(bytes.clone()).unwrap();
        assert_eq!(key.as_bytes(), &[0, 1, 255]);
        assert!(std::ptr::eq(key.clone().as_bytes(), bytes.as_ref()));
    }

    #[test]
    fn test_kernel_execution_key_serialize() {
        let key = KernelExecutionKey::new(vec![0, 1, 255]).unwrap();
        assert_eq!(serde_json::to_string(&key).unwrap(), "[0,1,255]");
    }

    #[test]
    fn test_kernel_execution_key_deserialize() {
        let key = serde_json::from_str::<KernelExecutionKey>("[0,1,255]").unwrap();
        assert_eq!(key.as_bytes(), &[0, 1, 255]);
        assert_eq!(
            serde_json::from_str::<KernelExecutionKey>("[]").unwrap_err().to_string(),
            "invalid kernel contract: empty execution key",
        );
    }

    #[test]
    fn test_kernel_numerics_serialize() {
        let tolerance = Tolerance::new(-0.0, 0.125, 2).unwrap();
        let policy = PerOutput([Exact, Approximate(tolerance), Custom("application".into())].into());

        // The measurement key hashes the serialized bytes, including the sign bit of a zero tolerance.
        let expected = serde_json::json!(["outputs", [
            "exact",
            ["approximate", {
                "absolute": (-0.0f64).to_bits(),
                "relative": 0.125f64.to_bits(),
                "units_of_least_precision": 2,
            }],
            ["custom", "application"],
        ]]);

        assert_eq!(serde_json::to_vec(&policy).unwrap(), serde_json::to_vec(&expected).unwrap());
    }

    #[test]
    fn test_kernel_contract_new() {
        assert_eq!(
            KernelContract::new(" ", 1, Interpreter, Exact, vec![], vec![], vec![]),
            Err(KernelContractError::Invalid { message: "empty computation name" }),
        );

        let rows = DimensionVariable::new("rows", DimensionBounds::unbounded());
        let dynamic = ArrayType::new(DataType::I32, Shape::new(vec![rows.into()]));
        assert_eq!(
            KernelContract::new("step", 1, Interpreter, Exact, vec![], vec![dynamic], vec![]),
            Err(KernelContractError::Invalid { message: "expected static array dimensions" }),
        );
    }

    #[test]
    fn test_kernel_contract_new_environment() {
        let logical = LogicalMesh::new(vec![MeshAxis::new("y", 1, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::new(logical, vec![]).unwrap();
        let scalar = ArrayType::scalar(DataType::I32).with_sharding(sharding).unwrap();
        assert_eq!(
            KernelContract::new("step", 1, device_environment(0, &[1]), Exact, vec![], vec![scalar], vec![]),
            Err(KernelContractError::Invalid { message: "sharding differs from the device mesh" }),
        );
    }

    #[test]
    fn test_kernel_contract_new_numerics() {
        let outputs = vec![ArrayType::scalar(DataType::F32)];
        let invalid = KernelContractError::Invalid { message: "empty custom numerical policy" };
        for policy in [Custom(" ".into()), PerOutput(Arc::new([Custom("".into())]))] {
            assert_eq!(
                KernelContract::new("step", 1, Interpreter, policy, vec![], outputs.clone(), vec![]),
                Err(invalid.clone())
            );
        }

        assert_eq!(
            KernelContract::new("step", 1, Interpreter, PerOutput(Arc::new([])), vec![], outputs.clone(), vec![]),
            Err(KernelContractError::Invalid { message: "expected one numerical policy per output" }),
        );

        let nested = PerOutput(Arc::new([PerOutput(Arc::new([Exact]))]));
        assert_eq!(
            KernelContract::new("step", 1, Interpreter, nested, vec![], outputs, vec![]),
            Err(KernelContractError::Invalid { message: "nested per-output numerical policy" }),
        );
    }

    #[test]
    fn test_kernel_contract_new_identity() {
        let tolerance = Approximate(Tolerance::new(0.0, 1.0 / 128.0, 0).unwrap());
        let policy = PerOutput(Arc::new([Exact, tolerance.clone()]));
        let environment = device_environment(0, &[1]);
        let outputs = vec![ArrayType::scalar(DataType::BF16); 2];
        let make = |environment, policy| {
            KernelContract::new("step", 1, environment, policy, vec![], outputs.clone(), vec![]).unwrap()
        };
        let contract = make(environment.clone(), policy.clone());

        assert_eq!(contract.environment(), &environment);
        assert_eq!(contract.numerics(), &policy);

        let published = HashMap::from([(contract.clone(), 1)]);
        assert_eq!(published.get(&contract), Some(&1));
        assert_eq!(published.get(&make(device_environment(0, &[1]), policy.clone())), Some(&1));
        assert_eq!(published.get(&make(device_environment(1, &[1]), policy.clone())), None);
        assert_eq!(published.get(&make(device_environment(0, &[1, 2]), policy)), None);
        assert_eq!(published.get(&make(environment.clone(), PerOutput(Arc::new([tolerance, Exact])))), None);

        let tighter = Approximate(Tolerance::new(0.0, 1.0 / 256.0, 0).unwrap());
        assert_eq!(published.get(&make(environment.clone(), PerOutput(Arc::new([Exact, tighter])))), None);
        assert_ne!(make(environment.clone(), Exact), make(environment, Custom("exact".into())));
    }

    #[test]
    fn test_kernel_contract_new_validates_storage() {
        let vector = ArrayType::new_static(DataType::F32, [usize::MAX / 4 + 1]);
        let layout = Layout::Tiled(TiledLayout::new(vec![0], vec![]));
        let error = vector.clone().with_layout(layout).validate_layout().unwrap_err();
        assert_eq!(
            KernelContract::new("step", 1, Interpreter, Exact, vec![vector], vec![], vec![]),
            Err(KernelContractError::Type(error)),
        );
    }

    #[test]
    fn test_kernel_contract_new_shard_layout() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let environment = KernelEnvironment::Device {
            mesh: DeviceMesh::new(mesh.clone(), vec![Device::new(0, 0), Device::new(1, 0)]).unwrap(),
            execution: KernelExecutionKey::new(vec![1]).unwrap(),
        };
        let columns =
            Sharding::new(mesh, vec![ShardingDimension::Replicated, ShardingDimension::sharded(["x"])]).unwrap();
        let matrix = ArrayType::new_static(DataType::F32, [4, 4]).with_sharding(columns).unwrap();
        let local = matrix.clone().with_layout(Layout::Strided(StridedLayout::new(vec![8, 4])));
        let contract =
            KernelContract::new("step", 1, environment.clone(), Exact, vec![local.clone()], vec![], vec![]).unwrap();
        assert_eq!(contract.input_types(), std::slice::from_ref(&local));

        let unplaced = local.clone().with_sharding(None).unwrap();
        assert_eq!(
            contract.validate_inputs(std::slice::from_ref(&unplaced)),
            Err(KernelContractError::InputType { index: 0, expected: local, actual: unplaced.clone() }),
        );

        let error = unplaced.validate_layout().unwrap_err();
        assert_eq!(
            KernelContract::new("step", 1, environment.clone(), Exact, vec![], vec![unplaced], vec![]),
            Err(KernelContractError::Type(error)),
        );

        let stale = matrix.with_shape(Shape::new(vec![]));
        assert_eq!(
            KernelContract::new("step", 1, environment, Exact, vec![stale], vec![], vec![]),
            Err(KernelContractError::Type(
                ShardingError::ShardingRankMismatch { sharding_rank: 2, array_rank: 0 }.into()
            )),
        );
    }

    #[test]
    fn test_kernel_contract_new_identity_and_alias_order() {
        let contract = slots(1, Exact, vec![(1, 0), (0, 1)]).unwrap();
        assert_eq!(slots(1, Exact, vec![(0, 1), (1, 0)]), Ok(contract.clone()));
        assert_ne!(slots(1, Exact, vec![(0, 0), (1, 1)]).unwrap(), contract);
        assert_ne!(slots(2, Exact, vec![(0, 1), (1, 0)]).unwrap(), contract);
    }

    #[test]
    fn test_kernel_contract_new_aliases() {
        assert_eq!(
            slots(1, Exact, vec![(0, 0), (0, 1)]),
            Err(KernelContractError::Alias { output: 0, input: 1, message: "repeated output" }),
        );
        assert_eq!(
            slots(1, Exact, vec![(0, 0), (1, 0)]),
            Err(KernelContractError::Alias { output: 1, input: 0, message: "repeated input" }),
        );
        assert_eq!(
            slots(1, Exact, vec![(2, 0)]),
            Err(KernelContractError::Alias { output: 2, input: 0, message: "output out of range" }),
        );
        assert_eq!(
            slots(1, Exact, vec![(0, 2)]),
            Err(KernelContractError::Alias { output: 0, input: 2, message: "input out of range" }),
        );

        let scalar = ArrayType::scalar(DataType::F32);
        let placed = scalar.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![], vec![])));
        assert_eq!(
            KernelContract::new("state", 1, Interpreter, Exact, vec![scalar], vec![placed], vec![(0, 0)]),
            Err(KernelContractError::Alias { output: 0, input: 0, message: "placed types differ" }),
        );
    }

    #[test]
    fn test_kernel_contract_new_state_requires_exact_comparison() {
        let approximate = Approximate(Tolerance::new(0.0, 0.0, 1).unwrap());
        for policy in [approximate, Custom("external".into())] {
            assert_eq!(
                slots(1, PerOutput([Exact, policy].into()), vec![(1, 1)]),
                Err(KernelContractError::RequiresExact { index: 1 }),
            );
        }
    }

    #[test]
    fn test_kernel_contract_from_kernel() {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let (definition, binder) = double::specialize(&vector).unwrap();
        let verified = definition.verify().unwrap();
        let contract = KernelContract::from_kernel(&verified, 1, Interpreter, Exact, vec![vector.clone()]).unwrap();

        assert_eq!(contract.name(), definition.semantic_key().unwrap());
        assert_eq!(contract.environment(), &Interpreter);
        assert_eq!(contract.numerics(), &Exact);
        assert_eq!(
            KernelContract::from_kernel(&verified, 1, Interpreter, PerOutput(Arc::new([])), vec![vector.clone()]),
            Err(KernelContractError::Invalid { message: "expected one numerical policy per output" }),
        );
        assert_eq!(contract.output_types(), &[vector]);
        assert_eq!(
            KernelContract::from_kernel(&verified, 1, Interpreter, Exact, vec![]),
            Err(KernelContractError::Type(TypeError::invalid(
                "`kernel_call` input types do not match its logical signature"
            ))),
        );

        let mut catalog = KernelCatalog::new(4);
        catalog.publish(&contract, variant("host", 2, 3), definition).unwrap();
        for values in [[1i32, 3], [5, 4]] {
            let input = Array::vector(values.to_vec()).unwrap();
            let (input, finish) = binder.bind(&input).unwrap();
            let selection = catalog.select(&contract, KernelRequest::new(4, 2)).unwrap();
            let pending = selection
                .submit(vec![input], |program, inputs| Execution::ready(program.interpret(inputs, 1)))
                .unwrap();
            let result = finish(pending.r#await().unwrap());

            assert_eq!(result, Ok(Array::vector(values.map(|value| value * 2).to_vec()).unwrap()));
        }
    }

    #[test]
    fn test_kernel_contract_name() {
        assert_eq!(contract().name(), "step");
    }

    #[test]
    fn test_kernel_contract_version() {
        assert_eq!(slots(3, Exact, vec![]).unwrap().version(), 3);
    }

    #[test]
    fn test_kernel_contract_environment() {
        assert_eq!(contract().environment(), &Interpreter);
    }

    #[test]
    fn test_kernel_contract_numerics() {
        assert_eq!(contract().numerics(), &Exact);
    }

    #[test]
    fn test_kernel_contract_input_types() {
        assert_eq!(contract().input_types(), &[ArrayType::new_static(DataType::I32, [2])]);
    }

    #[test]
    fn test_kernel_contract_output_types() {
        assert_eq!(contract().output_types(), &[ArrayType::new_static(DataType::I32, [2])]);
    }

    #[test]
    fn test_kernel_contract_aliases() {
        let contract = slots(1, Exact, vec![(1, 0), (0, 1)]).unwrap();
        assert_eq!(contract.aliases(), &[(0, 1), (1, 0)]);
    }

    #[test]
    fn test_kernel_contract_validate_inputs() {
        let contract = contract();
        assert_eq!(contract.validate_inputs(&[Array::vector(vec![5i32, 0]).unwrap()]), Ok(()));
        assert_eq!(
            contract.validate_inputs::<Array>(&[]),
            Err(KernelContractError::InputCount { expected: 1, actual: 0 }),
        );

        let expected = contract.input_types()[0].clone();
        let actual = expected.clone().with_layout(Layout::Strided(StridedLayout::new(vec![4])));
        assert_eq!(
            contract.validate_inputs(std::slice::from_ref(&actual)),
            Err(KernelContractError::InputType { index: 0, expected, actual }),
        );
    }

    #[test]
    fn test_kernel_contract_validate_kernel() {
        let scalar = ArrayType::scalar(DataType::I32);
        let input = KernelParameter::whole_array(scalar.clone(), ReadOnly).unwrap();
        let output = KernelParameter::whole_array(scalar.clone(), WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(call.clone(), |(references, _)| references[1].write(&references[0].read()?))
                .unwrap();
        let contract =
            KernelContract::new("copy", 1, Interpreter, Exact, vec![scalar.clone()], vec![scalar.clone()], vec![])
                .unwrap();

        assert_eq!(contract.validate_kernel(&definition.verify().unwrap()), Ok(()));
        let update =
            KernelContract::new("copy", 1, Interpreter, Exact, vec![scalar.clone()], vec![scalar], vec![(0, 0)])
                .unwrap();
        assert_eq!(
            update.validate_kernel(&definition.verify().unwrap()),
            Err(KernelContractError::Aliases { expected: vec![(0, 0)], actual: vec![] }),
        );

        // An externally observable print cannot be repeated during qualification.
        let printing: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].read()?;
            value.context().bind(PrintOperation::new("value"), vec![], std::slice::from_ref(&value))?;
            references[1].write(&value)
        })
        .unwrap();

        let body = printing.body().entry_region_ref();
        assert_eq!(
            contract.validate_kernel(&printing.verify().unwrap()),
            Err(KernelContractError::Unsupported {
                message: "kernel has effects outside its public array state",
                location: Some(Box::new(KernelInstructionLocation::new(
                    InstructionId::new(body.id(), 1),
                    body.instructions()[1].provenance().clone(),
                ))),
            }),
        );
        assert_eq!(
            unsupported_effect(EffectsSummary::DEFERRED_WORK),
            Some("kernel has unresolved transformation obligations"),
        );
    }

    #[test]
    fn test_kernel_contract_validate_region() {
        let contract = slots(1, Exact, vec![(0, 1), (1, 0)]).unwrap();
        let types = contract.input_types();
        assert_eq!(contract.validate_region(types, types, &[(1, 0), (0, 1)]), Ok(()));
        assert_eq!(
            contract.validate_region(types, types, &[(0, 1), (0, 1)]),
            Err(KernelContractError::Aliases { expected: vec![(0, 1), (1, 0)], actual: vec![(0, 1), (0, 1)] }),
        );
        assert_eq!(
            contract.validate_region(&types[..1], types, &[]),
            Err(KernelContractError::InputCount { expected: 2, actual: 1 }),
        );
        assert_eq!(
            contract.validate_region(types, &types[..1], &[]),
            Err(KernelContractError::OutputCount { expected: 2, actual: 1 }),
        );

        let mut placed = types.to_vec();
        placed[1] = placed[1].clone().with_layout(Layout::Tiled(TiledLayout::new(vec![], vec![])));
        assert_eq!(
            contract.validate_region(types, &placed, contract.aliases()),
            Err(KernelContractError::OutputType { index: 1, expected: types[1].clone(), actual: placed[1].clone() }),
        );
    }

    #[test]
    fn test_kernel_contract_validate_comparison() {
        let approximate = Approximate(Tolerance::new(0.0, 0.0, 1).unwrap());
        let integer = result(ArrayType::scalar(DataType::I32), approximate.clone());
        assert_eq!(integer.validate_comparison(), Err(KernelContractError::RequiresExact { index: 0 }));
        assert_eq!(slots(1, approximate, vec![]).unwrap().validate_comparison(), Ok(()));
    }

    #[test]
    fn test_kernel_contract_validate_comparison_custom() {
        let policy = Custom("external".into());
        let inputs = [Array::scalar(1.0f32).unwrap(), Array::scalar(2.0f32).unwrap()];
        for numerics in [policy.clone(), PerOutput([Exact, policy].into())] {
            let contract = slots(1, numerics, vec![]).unwrap();
            let mut catalog = KernelCatalog::new(1);
            catalog.publish(&contract, variant("external", 1, 1), ()).unwrap();
            assert!(catalog.select(&contract, KernelRequest::new(1, 1)).is_ok());

            let error = KernelContractError::Invalid { message: "custom policies require a separate validator" };
            assert_eq!(contract.validate_comparison(), Err(error.clone()));
            assert_eq!(contract.validate_outputs(&inputs, &inputs), Err(error));
        }
    }

    #[test]
    fn test_kernel_contract_validate_outputs() {
        let policy = PerOutput([Exact, Approximate(Tolerance::new(0.0, 0.0, 1).unwrap())].into());
        let contract = slots(1, policy, vec![(0, 1)]).unwrap();
        let expected = [Array::scalar(-0.0f32).unwrap(), Array::scalar(1.0f32).unwrap()];
        let mut actual = [expected[0].clone(), Array::scalar(1.0f32.next_up()).unwrap()];
        assert_eq!(contract.validate_outputs(&expected, &actual), Ok(()));

        actual[0] = Array::scalar(0.0f32).unwrap();
        assert_eq!(
            contract.validate_outputs(&expected, &actual),
            Err(KernelContractError::Mismatch { index: 0, element: 0 })
        );
        assert_eq!(
            contract.validate_outputs(&expected, &[]),
            Err(KernelContractError::OutputCount { expected: 2, actual: 0 })
        );
        assert_eq!(
            contract.validate_outputs(&[], &actual),
            Err(KernelContractError::OutputCount { expected: 2, actual: 0 })
        );

        actual[0] = Array::vector(vec![0.0f32]).unwrap();
        let error = KernelContractError::OutputType {
            index: 0,
            expected: expected[0].r#type().into_owned(),
            actual: actual[0].r#type().into_owned(),
        };
        assert_eq!(contract.validate_outputs(&expected, &actual), Err(error.clone()));
        assert_eq!(contract.validate_outputs(&actual, &expected), Err(error));
    }

    #[test]
    fn test_kernel_contract_validate_outputs_layout() {
        let vector = ArrayType::new_static(DataType::I32, [2]);
        let padded = vector.clone().with_layout(Layout::Strided(StridedLayout::new(vec![8])));
        let contract = result(padded.clone(), Exact);
        let expected = [Array::vector(vec![8i32, 4]).unwrap()];
        let mut actual = [Array::from_elements(padded, &[8i32, 4]).unwrap()];
        assert_eq!(contract.validate_outputs(&expected, &actual), Ok(()));

        actual[0].storage_bytes_mut()[8] = 5;
        assert_eq!(
            contract.validate_outputs(&expected, &actual),
            Err(KernelContractError::Mismatch { index: 0, element: 1 })
        );

        actual[0].storage_bytes_mut()[4] = 5;
        assert_eq!(
            contract.validate_outputs(&expected, &actual),
            Err(KernelContractError::Storage {
                index: 0,
                source: TypeError::invalid("array layout holes and tile padding must contain zero bytes").into(),
            }),
        );
    }

    #[test]
    fn test_kernel_contract_validate_outputs_tolerance() {
        let tolerance = Tolerance::new(0.25, 0.125, 0).unwrap();
        let contract = result(ArrayType::new_static(DataType::F64, [4]), Approximate(tolerance));
        let expected = [Array::vector(vec![0.0f64, 16.0, -16.0, f64::MAX]).unwrap()];
        let inside = [Array::vector(vec![0.25f64, 18.0, -14.0, f64::MAX]).unwrap()];
        let outside = [Array::vector(vec![0.25f64, 18.1, -14.0, f64::MAX]).unwrap()];
        let overflow = [Array::vector(vec![0.25f64, 18.0, -14.0, -f64::MAX]).unwrap()];

        assert_eq!(contract.validate_outputs(&expected, &inside), Ok(()));
        assert_eq!(
            contract.validate_outputs(&expected, &outside),
            Err(KernelContractError::Mismatch { index: 0, element: 1 })
        );
        assert_eq!(
            contract.validate_outputs(&expected, &overflow),
            Err(KernelContractError::Mismatch { index: 0, element: 3 })
        );

        let relative = result(ArrayType::scalar(DataType::F32), Approximate(Tolerance::new(0.0, 0.125, 0).unwrap()));
        let zero = [Array::scalar(0.0f32).unwrap()];
        let tiny = [Array::scalar(f32::from_bits(1)).unwrap()];
        assert_eq!(relative.validate_outputs(&zero, &[Array::scalar(-0.0f32).unwrap()]), Ok(()));
        assert_eq!(
            relative.validate_outputs(&zero, &tiny),
            Err(KernelContractError::Mismatch { index: 0, element: 0 })
        );
    }

    #[test]
    fn test_kernel_contract_validate_outputs_low_precision() {
        let policy = Approximate(Tolerance::new(0.0, 0.0, 1).unwrap());
        let half = result(ArrayType::scalar(DataType::F16), policy.clone());
        let expected = [Array::scalar(f16::from_bits(0x8001)).unwrap()];

        assert_eq!(half.validate_outputs(&expected, &[Array::scalar(f16::from_bits(0)).unwrap()]), Ok(()));
        assert_eq!(
            half.validate_outputs(&expected, &[Array::scalar(f16::from_bits(1)).unwrap()]),
            Err(KernelContractError::Mismatch { index: 0, element: 0 }),
        );

        let brain = result(ArrayType::scalar(DataType::BF16), policy);
        let expected = [Array::scalar(bf16::from_bits(0x3f80)).unwrap()];
        assert_eq!(brain.validate_outputs(&expected, &[Array::scalar(bf16::from_bits(0x3f81)).unwrap()]), Ok(()));
        assert_eq!(
            brain.validate_outputs(&expected, &[Array::scalar(bf16::from_bits(0x3f82)).unwrap()]),
            Err(KernelContractError::Mismatch { index: 0, element: 0 }),
        );
    }

    #[test]
    fn test_kernel_contract_validate_outputs_non_finite() {
        let policy = Approximate(Tolerance::new(f64::MAX, f64::MAX, usize::MAX).unwrap());
        let contract = result(ArrayType::scalar(DataType::F32), policy);
        let nan = [Array::scalar(f32::from_bits(0x7fc00001)).unwrap()];
        let other = [Array::scalar(f32::from_bits(0x7fc00002)).unwrap()];
        let infinity = [Array::scalar(f32::INFINITY).unwrap()];
        let finite = [Array::scalar(f32::MAX).unwrap()];

        assert_eq!(contract.validate_outputs(&nan, &nan), Ok(()));
        assert_eq!(
            contract.validate_outputs(&nan, &other),
            Err(KernelContractError::Mismatch { index: 0, element: 0 })
        );
        assert_eq!(contract.validate_outputs(&infinity, &infinity), Ok(()));
        assert_eq!(
            contract.validate_outputs(&infinity, &finite),
            Err(KernelContractError::Mismatch { index: 0, element: 0 })
        );
    }

    #[test]
    fn test_kernel_variant_new() {
        let error = KernelContractError::Invalid { message: "invalid variant name, occupancy or latency" };
        for (name, range, p95) in [("", 0..=1, 1), ("x", std::ops::RangeInclusive::new(2, 1), 1), ("x", 1..=1, 0)] {
            assert_eq!(
                KernelVariant::new(name, range, Duration::ZERO, Duration::from_secs(1), Duration::from_secs(p95)),
                Err(error.clone()),
            );
        }
    }

    #[test]
    fn test_kernel_variant_with_scratch_bytes() {
        assert_eq!(variant("step", 2, 3).with_scratch_bytes(256).scratch_bytes(), 256);
    }

    #[test]
    fn test_kernel_variant_with_changing_membership() {
        assert!(variant("step", 2, 3).with_changing_membership(true).supports_changing_membership());
    }

    #[test]
    fn test_kernel_variant_with_fallback() {
        assert!(variant("host", 2, 3).with_fallback(true).is_fallback());
    }

    #[test]
    fn test_kernel_variant_with_replay() {
        assert_eq!(variant("step", 2, 3).with_replay(KernelReplay::Whole).replay(), KernelReplay::Whole);
    }

    #[test]
    fn test_kernel_variant_name() {
        assert_eq!(variant("step", 2, 3).name(), "step");
    }

    #[test]
    fn test_kernel_variant_occupancy() {
        assert_eq!(variant("step", 2, 3).occupancy(), 1..=2);
    }

    #[test]
    fn test_kernel_variant_startup() {
        assert_eq!(variant("step", 2, 3).startup(), Duration::from_secs(1));
    }

    #[test]
    fn test_kernel_variant_median() {
        assert_eq!(variant("step", 2, 3).median(), Duration::from_micros(2));
    }

    #[test]
    fn test_kernel_variant_p95() {
        assert_eq!(variant("step", 2, 3).p95(), Duration::from_micros(3));
    }

    #[test]
    fn test_kernel_variant_scratch_bytes() {
        assert_eq!(variant("step", 2, 3).scratch_bytes(), 0);
    }

    #[test]
    fn test_kernel_variant_supports_changing_membership() {
        assert!(!variant("step", 2, 3).supports_changing_membership());
    }

    #[test]
    fn test_kernel_variant_is_fallback() {
        assert!(!variant("step", 2, 3).is_fallback());
    }

    #[test]
    fn test_kernel_variant_replay() {
        assert_eq!(variant("step", 2, 3).replay(), KernelReplay::Uncaptured);
    }

    #[test]
    fn test_kernel_request_new() {
        let step = variant("step", 2, 3);
        assert!(!step.accepts(KernelRequest::new(1, 0)));
        assert!(step.accepts(KernelRequest::new(1, 1)));
        assert!(step.accepts(KernelRequest::new(1, 2)));
        assert!(!step.accepts(KernelRequest::new(1, 3)));
    }

    #[test]
    fn test_kernel_request_with_scratch_limit() {
        let step = variant("step", 2, 3).with_scratch_bytes(512);
        let request = KernelRequest::new(1, 1);
        assert!(!step.accepts(request.with_scratch_limit(511)));
        assert!(step.accepts(request.with_scratch_limit(512)));
    }

    #[test]
    fn test_kernel_request_with_latency_limit() {
        let step = variant("step", 2, 3);
        let request = KernelRequest::new(1, 1);
        assert!(!step.accepts(request.with_latency_limit(step.median())));
        assert!(step.accepts(request.with_latency_limit(step.p95())));
    }

    #[test]
    fn test_kernel_request_with_changing_membership() {
        let step = variant("step", 2, 3);
        let request = KernelRequest::new(1, 1).with_changing_membership(true);
        assert!(!step.accepts(request));
        assert!(step.with_changing_membership(true).accepts(request));
    }

    #[test]
    fn test_kernel_request_with_replay() {
        let step = variant("step", 2, 3).with_replay(KernelReplay::Segmented);
        let request = KernelRequest::new(1, 1);
        assert!(!step.accepts(request));
        assert!(!step.accepts(request.with_replay(KernelReplay::Whole)));
        assert!(step.accepts(request.with_replay(KernelReplay::Segmented)));
    }

    #[test]
    fn test_kernel_catalog_new() {
        let catalog = KernelCatalog::<()>::new(0);
        assert_eq!(catalog.select(&contract(), KernelRequest::new(0, 1)).unwrap_err(), KernelContractError::Missing);
    }

    #[test]
    fn test_kernel_catalog_generation() {
        assert_eq!(KernelCatalog::<()>::new(2).generation(), 2);
    }

    #[test]
    fn test_kernel_catalog_variants() {
        let mut catalog = KernelCatalog::new(1);
        let contract = contract();
        let other = KernelContract::new("step", 1, Interpreter, Exact, vec![], vec![], vec![]).unwrap();
        catalog.publish(&contract, variant("x", 2, 3), ()).unwrap();
        catalog.publish(&other, variant("x", 3, 4), ()).unwrap();
        catalog.publish(&contract, variant("y", 1, 4), ()).unwrap();

        assert_eq!(catalog.variants(&contract).map(KernelVariant::name).collect::<Vec<_>>(), vec!["x", "y"]);
        assert_eq!(catalog.variants(&other).count(), 1);
    }

    #[test]
    fn test_kernel_catalog_publish() {
        let mut catalog = KernelCatalog::new(1);
        let contract = contract();
        assert_eq!(catalog.publish(&contract, variant("step", 2, 3), 5), Ok(()));
        assert_eq!(
            catalog.publish(&contract, variant("step", 1, 2), 6),
            Err(KernelContractError::Duplicate { name: "step".into() }),
        );
        assert_eq!(*catalog.select(&contract, KernelRequest::new(1, 1)).unwrap().program(), 5);
    }

    #[test]
    fn test_kernel_catalog_invalidate() {
        let mut catalog = KernelCatalog::new(1);
        let contract = contract();
        let other = KernelContract::new("other", 1, Interpreter, Exact, vec![], vec![], vec![]).unwrap();
        catalog.publish(&contract, variant("x", 2, 3), ()).unwrap();
        catalog.publish(&contract, variant("y", 3, 4), ()).unwrap();
        catalog.publish(&other, variant("x", 3, 4), ()).unwrap();

        assert_eq!(catalog.invalidate(&contract), 2);
        assert_eq!(catalog.invalidate(&contract), 0);
        assert_eq!(catalog.variants(&other).count(), 1);
        assert_eq!(catalog.select(&contract, KernelRequest::new(1, 1)).unwrap_err(), KernelContractError::Missing);
    }

    #[test]
    fn test_kernel_catalog_replace() {
        let mut catalog = KernelCatalog::new(1);
        let contract = contract();
        let request = KernelRequest::new(1, 2);
        catalog.publish(&contract, variant("x", 2, 3), 7).unwrap();

        for version in [0, 1] {
            assert_eq!(
                catalog.replace(KernelCatalog::new(version)),
                Err(KernelContractError::Invalid { message: "replacement generation must increase" }),
            );
            assert_eq!(*catalog.select(&contract, request).unwrap().program(), 7);
        }

        let mut next = KernelCatalog::new(2);
        next.publish(&contract, variant("x", 3, 4), 8).unwrap();
        assert_eq!(catalog.replace(next), Ok(()));
        assert_eq!(
            catalog.select(&contract, request).unwrap_err(),
            KernelContractError::Generation { requested: 1, published: 2 },
        );
        assert_eq!(*catalog.select(&contract, KernelRequest::new(2, 2)).unwrap().program(), 8);
    }

    #[test]
    fn test_kernel_catalog_select() {
        let mut catalog = KernelCatalog::new(2);
        let contract = contract();
        let ordinary = variant("ordinary", 1, 2).with_changing_membership(true).with_fallback(true);
        catalog.publish(&contract, ordinary, 1).unwrap();
        catalog.publish(&contract, variant("slow", 4, 5), 2).unwrap();
        catalog.publish(&contract, variant("tail", 2, 7), 3).unwrap();
        catalog.publish(&contract, variant("first", 2, 6).with_scratch_bytes(16), 4).unwrap();
        catalog.publish(&contract, variant("second", 2, 6), 5).unwrap();
        let request = KernelRequest::new(2, 1);
        let select = |request| catalog.select(&contract, request).map(|selection| *selection.program());

        assert_eq!(select(request), Ok(4));
        assert_eq!(select(request.with_scratch_limit(15)), Ok(5));
        assert_eq!(select(request.with_latency_limit(Duration::from_micros(5))), Ok(2));
        assert_eq!(select(request.with_changing_membership(true)), Ok(1));
        assert_eq!(select(request.with_replay(KernelReplay::Whole)), Err(KernelContractError::Incompatible));
        assert_eq!(select(KernelRequest::new(2, 3)), Err(KernelContractError::Incompatible));
        assert_eq!(
            select(KernelRequest::new(3, 2)),
            Err(KernelContractError::Generation { requested: 3, published: 2 })
        );
    }

    #[test]
    fn test_kernel_catalog_select_identity() {
        let mut catalog = KernelCatalog::new(1);
        let contract = contract();
        catalog.publish(&contract, variant("x", 2, 3), ()).unwrap();
        let mut changed = contract.clone();
        changed.environment = device_environment(0, &[1]);
        let mut precision = contract.clone();
        precision.numerics = Approximate(Tolerance::new(0.0, 0.01, 0).unwrap());
        let mut signature = contract.clone();
        signature.outputs = Arc::new([]);

        for missing in [changed, precision, signature] {
            assert_eq!(catalog.select(&missing, KernelRequest::new(1, 2)).unwrap_err(), KernelContractError::Missing);
        }
    }

    #[test]
    fn test_kernel_catalog_select_environment() {
        let mut catalog = KernelCatalog::new(1);
        let contract = KernelContract { environment: device_environment(0, &[1]), ..contract() };
        let request = KernelRequest::new(1, 1);
        catalog.publish(&contract, variant("first", 2, 3), 1).unwrap();
        catalog.publish(&contract, variant("second", 1, 2), 2).unwrap();

        assert_eq!(*catalog.select(&contract, request).unwrap().program(), 2);
        for environment in [device_environment(1, &[1]), device_environment(0, &[2])] {
            let other = KernelContract { environment, ..contract.clone() };
            assert_eq!(catalog.select(&other, request).unwrap_err(), KernelContractError::Missing);
        }
    }

    #[test]
    fn test_kernel_catalog_select_version_and_aliases() {
        let original = slots(1, Exact, vec![(1, 0), (0, 1)]).unwrap();
        let reordered = slots(1, Exact, vec![(0, 1), (1, 0)]).unwrap();
        let revised = slots(2, Exact, original.aliases().to_vec()).unwrap();
        let different = slots(1, Exact, vec![(0, 0), (1, 1)]).unwrap();
        let request = KernelRequest::new(7, 1);
        let mut catalog = KernelCatalog::new(7);
        catalog.publish(&original, variant("step", 1, 1), 1).unwrap();

        assert_eq!(*catalog.select(&reordered, request).unwrap().program(), 1);
        for other in [&revised, &different] {
            assert_eq!(catalog.select(other, request).unwrap_err(), KernelContractError::Missing);
            assert_eq!(catalog.variants(other).count(), 0);
        }

        catalog.publish(&revised, variant("step", 1, 1), 2).unwrap();
        catalog.publish(&different, variant("step", 1, 1), 3).unwrap();
        assert_eq!(catalog.invalidate(&reordered), 1);
        assert_eq!(catalog.select(&original, request).unwrap_err(), KernelContractError::Missing);
        assert_eq!(*catalog.select(&revised, request).unwrap().program(), 2);
        assert_eq!(*catalog.select(&different, request).unwrap().program(), 3);
    }

    #[test]
    fn test_kernel_selection_variant() {
        let mut catalog = KernelCatalog::new(1);
        let contract = contract();
        let step = variant("step", 2, 3);
        catalog.publish(&contract, step.clone(), 7).unwrap();
        assert_eq!(catalog.select(&contract, KernelRequest::new(1, 2)).unwrap().variant(), &step);
    }

    #[test]
    fn test_kernel_selection_program() {
        let mut catalog = KernelCatalog::new(1);
        let contract = contract();
        catalog.publish(&contract, variant("step", 2, 3), 7).unwrap();
        assert_eq!(*catalog.select(&contract, KernelRequest::new(1, 2)).unwrap().program(), 7);
    }

    #[test]
    fn test_kernel_selection_submit() {
        let mut catalog = KernelCatalog::new(1);
        let contract = contract();
        catalog.publish(&contract, variant("step", 2, 3), 7).unwrap();
        let selection = catalog.select(&contract, KernelRequest::new(1, 1)).unwrap();
        let result = selection.submit::<Array, (), ()>(vec![], |_, _| panic!("submitted an invalid signature"));
        assert_eq!(result.err(), Some(KernelContractError::InputCount { expected: 1, actual: 0 }));

        let selection = catalog.select(&contract, KernelRequest::new(1, 1)).unwrap();
        let actual = ArrayType::new_static(DataType::F32, [2]);
        let result = selection.submit::<_, (), ()>(vec![actual.clone()], |_, _| panic!("submitted a different type"));
        assert_eq!(
            result.err(),
            Some(KernelContractError::InputType { index: 0, expected: contract.input_types()[0].clone(), actual })
        );
    }

    #[test]
    fn test_kernel_submission_generation() {
        let contract = contract();
        let mut catalog = KernelCatalog::new(1);
        catalog.publish(&contract, variant("step", 2, 3), 7).unwrap();
        let selection = catalog.select(&contract, KernelRequest::new(1, 1)).unwrap();
        let pending = selection
            .submit(contract.input_types().to_vec(), |&value, _| Execution::ready(Ok::<_, ()>(value)))
            .unwrap();
        catalog.replace(KernelCatalog::new(2)).unwrap();

        assert_eq!(pending.generation(), 1);
        assert_eq!(pending.r#await(), Ok(7));
    }

    #[test]
    fn test_kernel_submission_is_ready() {
        let contract = contract();
        let mut catalog = KernelCatalog::new(1);
        catalog.publish(&contract, variant("step", 2, 3), ()).unwrap();
        let selection = catalog.select(&contract, KernelRequest::new(1, 1)).unwrap();
        let pending =
            selection.submit(contract.input_types().to_vec(), |_, _| Execution::ready(Ok::<_, ()>(()))).unwrap();

        assert_eq!(pending.is_ready(), Ok(true));
        assert_eq!(pending.r#await(), Ok(()));
    }

    #[test]
    fn test_kernel_submission_then() {
        let contract = contract();
        for cancel in [false, true] {
            let mut catalog = KernelCatalog::new(1);
            let weights = Arc::new(());
            let previous = Arc::downgrade(&weights);
            catalog.publish(&contract, variant("step", 2, 3), weights).unwrap();
            let selection = catalog.select(&contract, KernelRequest::new(1, 1)).unwrap();
            let [producer, readback] = [(); 2].map(|()| {
                ReferenceCompletion::new(Pending {
                    weights: previous.clone(),
                    waited: Arc::new(AtomicBool::new(false)),
                })
            });

            let pending = selection
                .submit(contract.input_types().to_vec(), |_, _| {
                    Execution::pending(Ok(7), producer.clone(), |error| error)
                })
                .unwrap();
            catalog.replace(KernelCatalog::new(2)).unwrap();
            let mut queued = false;
            let pending = pending
                .then(|value| {
                    queued = true;
                    assert_eq!(producer.is_ready(), Ok(false));
                    Execution::pending(Ok([value]), readback.clone(), |error| error)
                })
                .then(|values| Execution::ready(Ok(values.to_vec())));

            assert!(queued);
            assert_eq!(pending.generation(), 1);
            assert_eq!(pending.is_ready(), Ok(false));
            if cancel {
                drop(pending);
            } else {
                // Even a completed readback cannot establish completion of the producer.
                readback.r#await().unwrap();
                assert_eq!(pending.is_ready(), Ok(false));
                assert_eq!(pending.r#await(), Ok(vec![7]));
            }
            assert_eq!(producer.is_ready(), Ok(true));
            assert_eq!(readback.is_ready(), Ok(true));
            assert!(previous.upgrade().is_none());
        }
    }

    #[test]
    fn test_kernel_submission_then_reconstruction_failure() {
        let contract = contract();
        let mut catalog = KernelCatalog::new(1);
        catalog.publish(&contract, variant("step", 2, 3), Arc::new(())).unwrap();
        let selection = catalog.select(&contract, KernelRequest::new(1, 1)).unwrap();
        let waited = Arc::new(AtomicBool::new(false));
        let pending = selection
            .submit(contract.input_types().to_vec(), |program, _| {
                let wait = Pending { weights: Arc::downgrade(program), waited: Arc::clone(&waited) };
                let completion = ReferenceCompletion::new(wait);
                Execution::<(), _>::pending(Err("reconstruction failed".into()), completion, |error| error)
            })
            .unwrap()
            .then::<()>(|_| panic!("submitted a readback without an output"))
            .then::<()>(|_| panic!("submitted work after a skipped readback"));

        assert!(!waited.load(Ordering::SeqCst));
        assert_eq!(pending.is_ready(), Ok(false));
        assert_eq!(pending.r#await(), Err("reconstruction failed".into()));
        assert!(waited.load(Ordering::SeqCst));
    }

    #[test]
    fn test_kernel_submission_await() {
        let contract = contract();
        for cancel in [false, true] {
            let mut catalog = KernelCatalog::new(1);
            let weights = Arc::new(());
            let previous = Arc::downgrade(&weights);
            catalog.publish(&contract, variant("step", 2, 3), weights).unwrap();
            let selection = catalog.select(&contract, KernelRequest::new(1, 1)).unwrap();
            let waited = Arc::new(AtomicBool::new(false));
            let pending = selection
                .submit(contract.input_types().to_vec(), |program, _| {
                    let wait = Pending { weights: Arc::downgrade(program), waited: Arc::clone(&waited) };
                    Execution::pending(Ok(7), ReferenceCompletion::new(wait), |error| error)
                })
                .unwrap();

            catalog.replace(KernelCatalog::new(2)).unwrap();
            assert_eq!(pending.is_ready(), Ok(false));
            assert!(previous.upgrade().is_some());
            if cancel {
                drop(pending);
            } else {
                assert_eq!(pending.r#await(), Ok(7));
            }

            assert!(waited.load(Ordering::SeqCst));
            assert!(previous.upgrade().is_none());
        }
    }

    #[test]
    fn test_kernel_submission_await_drains_after_panic() {
        let contract = contract();
        for cancel in [false, true] {
            let mut catalog = KernelCatalog::new(1);
            let weights = Arc::new(());
            let previous = Arc::downgrade(&weights);
            catalog.publish(&contract, variant("step", 2, 3), weights).unwrap();
            let selection = catalog.select(&contract, KernelRequest::new(1, 1)).unwrap();
            let [copy, readback] = [(); 2].map(|()| {
                ReferenceCompletion::new(Pending {
                    weights: previous.clone(),
                    waited: Arc::new(AtomicBool::new(false)),
                })
            });

            let pending = selection
                .submit(contract.input_types().to_vec(), |_, _| {
                    let failure = ReferenceCompletion::ready(Err("device failed".into()));
                    Execution::pending(Ok(7), failure, |_| panic!("error mapping failed"))
                })
                .unwrap()
                .then(|value| Execution::pending(Ok(value), copy.clone(), |error| error))
                .then(|value| Execution::pending(Ok(value), readback.clone(), |error| error));
            catalog.replace(KernelCatalog::new(2)).unwrap();

            let result = catch_unwind(AssertUnwindSafe(|| {
                if cancel {
                    // Implicit cancellation starts the same chain of waits as an explicit await.
                    drop(pending);
                } else {
                    pending.r#await().unwrap();
                }
            }));

            assert_eq!(result.unwrap_err().downcast_ref::<&str>(), Some(&"error mapping failed"));
            assert_eq!(copy.is_ready(), Ok(true));
            assert_eq!(readback.is_ready(), Ok(true));
            assert!(previous.upgrade().is_none());
        }
    }

    #[test]
    fn test_kernel_submission_discard() {
        let contract = contract();
        let mut catalog = KernelCatalog::new(1);
        catalog.publish(&contract, variant("step", 2, 3), 7).unwrap();
        catalog.publish(&contract, variant("backup", 1, 2).with_fallback(true), 8).unwrap();
        let selection = catalog.select(&contract, KernelRequest::new(1, 1)).unwrap();
        let pending = selection
            .submit(contract.input_types().to_vec(), |&value, _| {
                assert_eq!(value, 7);
                Execution::<(), _>::ready(Err("submission failed"))
            })
            .unwrap();

        assert_eq!(pending.discard(), Err("submission failed"));
    }

    #[test]
    fn test_kernel_submission_discard_completion_failure() {
        let contract = contract();
        let mut catalog = KernelCatalog::new(1);
        catalog.publish(&contract, variant("step", 2, 3), ()).unwrap();
        let selection = catalog.select(&contract, KernelRequest::new(1, 1)).unwrap();
        let pending = selection
            .submit(contract.input_types().to_vec(), |_, _| {
                let completion = ReferenceCompletion::ready(Err("device failed".into()));
                Execution::<(), _>::pending(Err("reconstruction failed".into()), completion, |error| error)
            })
            .unwrap();

        assert_eq!(catalog.invalidate(&contract), 1);
        assert_eq!(pending.is_ready(), Err("device failed".into()));
        assert_eq!(pending.discard(), Err("device failed".into()));
    }
}
