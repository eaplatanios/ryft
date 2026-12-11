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
//! legality of the options, and it must run before any artifact lookup or compilation. Shared admission checks can
//! report [`KernelAdmissionError`] and attribute it to an adapter through
//! [`KernelAdmissionError::into_compilation_error`], while adapter rejections distinguish unsupported contracts,
//! missing installations, incompatible versions, and tool failures through the variants of [`KernelCompilationError`].
//! [`KernelCompiler::configuration_key`] returns deterministic bytes that cover every choice that depends on the
//! compiler, target, options, or schedule, and adapters can include a compile-time source digest from
//! [`lowering_sources_sha256`] so lowering changes invalidate cached artifacts automatically. Execution integrations
//! combine this key with the [`semantic_key`](KernelDefinition::semantic_key) of the definition before reusing
//! compiled work. [`KernelCompiler::compile`] compiles an admitted kernel into an output that the adapter owns,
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
use serde::{Deserialize, Serialize};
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
#[derive(Clone, Debug, PartialEq, Eq, Hash, Error)]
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
    ///
    /// # Parameters
    ///
    ///   - `owner`: Name of the compiler adapter reporting the failure.
    ///   - `capability`: Missing compiler or target capability when this error is [`Self::Unsupported`].
    #[inline]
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

/// Optional compilation hints that preserve kernel results. Absence leaves the choice to the adapter.
///
/// These hints never define execution agent membership, synchronization, atomics, or numerical precision. Those
/// remain semantic operations and cannot be erased with a schedule. Adapters may ignore a performance hint or reject
/// an unavailable resource budget, but must not change kernel results. Layouts specific to a target belong to adapter
/// options. Portable [`Layout`](ryft_core::Layout) and [`Memory`](ryft_core::Memory) constraints use the existing
/// [`ArrayType`](ryft_core::ArrayType) metadata, including scratch types, so no parallel placement or layout
/// descriptor is introduced. Those type constraints retain their ordinary meaning when hints are erased.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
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
    /// admission. Qualification requires scalar prefetch values to have been specialized. At every budget, it skips
    /// grid enumeration when [`BlockMapping::tiling_axes`](crate::mappings::BlockMapping::tiling_axes) recognizes a
    /// parameter's mapping with distinct grid coordinates across block axes, and for read-only or read-write
    /// parameters with affine starts over a single input (i.e., built from `Constant`, `Add`, and `Mul` without dead
    /// instructions) whose non-atomic mutations leave at most one varying grid axis unseparated and require any such
    /// unseparated axis to be sequential. Every other parameter is evaluated at every grid point (e.g., diagonal
    /// element starts `(i, i)` on a write-only output). The `maximum_programs` bound applies to this enumeration and
    /// to the combinations of first and later cases that the body is analyzed in when sequential grid axes carry a
    /// window (refer to [launch qualification](crate::initialization)). Verification returns
    /// [`KernelInitializationError::QualificationLimit`] when enumeration would exceed the bound, and also when a
    /// launch has more than one such case and more cases than the bound, even when no parameter is enumerated. The
    /// bound is excluded from semantic and compiler identity.
    ///
    /// # Parameters
    ///
    ///   - `definition`: Immutable [`KernelDefinition`] whose body and launch metadata are verified.
    ///   - `maximum_programs`: Maximum number of grid points or carry axis case combinations that qualification may
    ///     enumerate before returning [`KernelInitializationError::QualificationLimit`].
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
    #[inline]
    pub fn boundary_effects(&self) -> EffectClasses {
        self.definition.operation().effect_classes(true)
    }

    /// Returns the observable effects of one application of the verified definition, which is the summary for every
    /// consumer that replaces the call after verifying it (e.g., a backend that builds a custom call). They are the
    /// [`KernelDefinition::effects`] without the assertion that the call declares only because static qualification
    /// may run out of the staging budget (refer to [`KernelCallOperation`](crate::calls::KernelCallOperation)). This
    /// verification completed that qualification, so no failure remains behind that assertion. The assertions of the
    /// mappings, the scalar prefetch conversions, the grid and window checks at launch, and the body are observable
    /// at every launch and remain.
    #[inline]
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

// Implement `Copy` and `Clone` manually because `VerifiedKernel` holds only an immutable reference and should remain
// copyable even when `Extension` does not implement `Copy` or `Clone`.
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

/// Computes the 64-byte lowercase hexadecimal SHA-256 digest of a compiler adapter's ordered Rust `sources` at compile
/// time.
///
/// Each entry is normalized to LF line endings, truncated immediately before its first `#[cfg(test)]` or
/// `#[cfg(all(test, ...))]` module attribute at column zero that decorates a `mod` item, and preceded by its
/// normalized 64-bit little-endian byte length. Evaluating this function in a `const` initializer over
/// `include_str!(...)` inputs tracks file dependencies in `rustc` without a build script, embeds only the 64-byte
/// digest in `.rodata`, and avoids invalidating persisted ahead-of-time bundles or tuning records on unit test or line
/// ending changes.
///
/// # Parameters
///
///   - `sources`: Ordered Rust source files whose production prefix contributes to the adapter's lowering identity.
pub const fn lowering_sources_sha256(sources: &[&str]) -> [u8; 64] {
    /// Streaming compile-time SHA-256 state.
    struct Sha256State {
        /// Running 256-bit digest words in big-endian word order.
        state: [u32; 8],

        /// Uncompressed trailing input bytes awaiting a full 64-byte block.
        buffer: [u8; 64],

        /// Number of valid leading bytes currently stored in `buffer`.
        buffer_length: usize,

        /// Total number of message bytes fed into the state so far.
        total_bytes: u64,
    }

    const ROUND_CONSTANTS: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
        0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
        0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
        0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    /// Compresses the 64-byte `block` slice starting at `offset` into `state`.
    ///
    /// Note that `rustc` counts every `const fn` call and loop back edge toward its `long_running_const_eval` step
    /// budget, so rotations, big-endian decoding, and modular 32-bit additions are expanded inline via `u64`
    /// arithmetic and 8-way unrolled loops rather than calling `u32::rotate_right`, `u32::from_be_bytes`, or
    /// `u32::wrapping_add`.
    const fn compress(mut state: [u32; 8], block: &[u8], offset: usize) -> [u32; 8] {
        // Rotates a 32-bit word right without incurring a `u32::rotate_right` CTFE call.
        macro_rules! rotate_right {
            ($value:expr, $shift:expr) => {
                ($value >> $shift) | ($value << (32 - $shift))
            };
        }
        // Decodes one big-endian 32-bit word from `block` at `offset` without calling `u32::from_be_bytes`.
        macro_rules! message_word {
            ($slot:expr) => {{
                let base = offset + ($slot) * 4;
                ((block[base] as u32) << 24)
                    | ((block[base + 1] as u32) << 16)
                    | ((block[base + 2] as u32) << 8)
                    | (block[base + 3] as u32)
            }};
        }
        // Expands one SHA-256 message schedule word in `words`.
        macro_rules! extend_schedule {
            ($words:ident, $index:expr) => {{
                let previous_15 = $words[$index - 15];
                let previous_2 = $words[$index - 2];
                let sigma_0 = rotate_right!(previous_15, 7) ^ rotate_right!(previous_15, 18) ^ (previous_15 >> 3);
                let sigma_1 = rotate_right!(previous_2, 17) ^ rotate_right!(previous_2, 19) ^ (previous_2 >> 10);
                $words[$index] =
                    ($words[$index - 16] as u64 + sigma_0 as u64 + $words[$index - 7] as u64 + sigma_1 as u64) as u32;
            }};
        }
        // Executes one SHA-256 compression round in place over rotated state registers.
        macro_rules! compress_round {
            (
                $a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $words:ident,
                $index:expr
            ) => {{
                let sum_1 = rotate_right!($e, 6) ^ rotate_right!($e, 11) ^ rotate_right!($e, 25);
                let choose = ($e & $f) ^ ((!$e) & $g);
                let first_sum =
                    $h as u64 + sum_1 as u64 + choose as u64 + ROUND_CONSTANTS[$index] as u64 + $words[$index] as u64;
                let sum_0 = rotate_right!($a, 2) ^ rotate_right!($a, 13) ^ rotate_right!($a, 22);
                let majority = ($a & $b) ^ ($a & $c) ^ ($b & $c);
                $d = ($d as u64 + first_sum) as u32;
                $h = (first_sum + sum_0 as u64 + majority as u64) as u32;
            }};
        }

        let mut words = [0u32; 64];
        words[0] = message_word!(0);
        words[1] = message_word!(1);
        words[2] = message_word!(2);
        words[3] = message_word!(3);
        words[4] = message_word!(4);
        words[5] = message_word!(5);
        words[6] = message_word!(6);
        words[7] = message_word!(7);
        words[8] = message_word!(8);
        words[9] = message_word!(9);
        words[10] = message_word!(10);
        words[11] = message_word!(11);
        words[12] = message_word!(12);
        words[13] = message_word!(13);
        words[14] = message_word!(14);
        words[15] = message_word!(15);

        let mut index = 16;
        while index < 64 {
            extend_schedule!(words, index);
            extend_schedule!(words, index + 1);
            extend_schedule!(words, index + 2);
            extend_schedule!(words, index + 3);
            extend_schedule!(words, index + 4);
            extend_schedule!(words, index + 5);
            extend_schedule!(words, index + 6);
            extend_schedule!(words, index + 7);
            index += 8;
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        index = 0;
        while index < 64 {
            compress_round!(a, b, c, d, e, f, g, h, words, index);
            compress_round!(h, a, b, c, d, e, f, g, words, index + 1);
            compress_round!(g, h, a, b, c, d, e, f, words, index + 2);
            compress_round!(f, g, h, a, b, c, d, e, words, index + 3);
            compress_round!(e, f, g, h, a, b, c, d, words, index + 4);
            compress_round!(d, e, f, g, h, a, b, c, words, index + 5);
            compress_round!(c, d, e, f, g, h, a, b, words, index + 6);
            compress_round!(b, c, d, e, f, g, h, a, words, index + 7);
            index += 8;
        }

        state[0] = (state[0] as u64 + a as u64) as u32;
        state[1] = (state[1] as u64 + b as u64) as u32;
        state[2] = (state[2] as u64 + c as u64) as u32;
        state[3] = (state[3] as u64 + d as u64) as u32;
        state[4] = (state[4] as u64 + e as u64) as u32;
        state[5] = (state[5] as u64 + f as u64) as u32;
        state[6] = (state[6] as u64 + g as u64) as u32;
        state[7] = (state[7] as u64 + h as u64) as u32;
        state
    }

    /// Returns whether `bytes` starting at `offset` begins with `pattern`.
    const fn starts_with(bytes: &[u8], offset: usize, pattern: &[u8]) -> bool {
        if bytes.len() < offset + pattern.len() {
            return false;
        }
        let mut index = 0;
        while index < pattern.len() {
            if bytes[offset + index] != pattern[index] {
                return false;
            }
            index += 1;
        }
        true
    }

    /// Returns whether `bytes[line_start..]` begins a `#[cfg(test)]` or `#[cfg(all(test, ...))]` line at column zero
    /// that, after any subsequent `#[...]` attribute lines or `//` comment lines at column zero, decorates a `mod`
    /// item.
    const fn starts_test_module(bytes: &[u8], line_start: usize) -> bool {
        let mut cursor = if starts_with(bytes, line_start, b"#[cfg(test)]\n") {
            line_start + b"#[cfg(test)]\n".len()
        } else if starts_with(bytes, line_start, b"#[cfg(test)]\r\n") {
            line_start + b"#[cfg(test)]\r\n".len()
        } else if starts_with(bytes, line_start, b"#[cfg(all(test,") {
            let mut line_end = line_start + b"#[cfg(all(test,".len();
            while line_end < bytes.len() && bytes[line_end] != b'\n' && bytes[line_end] != b'\r' {
                line_end += 1;
            }
            if line_end < line_start + b"#[cfg(all(test,))]".len() || !starts_with(bytes, line_end - 3, b"))]") {
                return false;
            }
            if line_end < bytes.len() && bytes[line_end] == b'\n' {
                line_end + 1
            } else if line_end + 1 < bytes.len() && bytes[line_end] == b'\r' && bytes[line_end + 1] == b'\n' {
                line_end + 2
            } else {
                return false;
            }
        } else {
            return false;
        };

        while cursor < bytes.len() {
            if starts_with(bytes, cursor, b"#[") {
                let mut line_end = cursor + 2;
                while line_end < bytes.len() && bytes[line_end] != b'\n' && bytes[line_end] != b'\r' {
                    line_end += 1;
                }
                if line_end < cursor + 3 || bytes[line_end - 1] != b']' {
                    return false;
                }
                if line_end < bytes.len() && bytes[line_end] == b'\n' {
                    cursor = line_end + 1;
                } else if line_end + 1 < bytes.len() && bytes[line_end] == b'\r' && bytes[line_end + 1] == b'\n' {
                    cursor = line_end + 2;
                } else {
                    return false;
                }
            } else if starts_with(bytes, cursor, b"//") {
                while cursor < bytes.len() && bytes[cursor] != b'\n' {
                    cursor += 1;
                }
                if cursor == bytes.len() {
                    return false;
                }
                cursor += 1;
            } else {
                break;
            }
        }

        starts_with(bytes, cursor, b"mod ")
            || starts_with(bytes, cursor, b"pub mod ")
            || starts_with(bytes, cursor, b"pub(crate) mod ")
            || starts_with(bytes, cursor, b"pub(super) mod ")
    }

    /// Appends `bytes[start..end]` to `hasher`, compressing full 64-byte blocks directly.
    const fn push_subslice(mut hasher: Sha256State, bytes: &[u8], start: usize, end: usize) -> Sha256State {
        if start >= end {
            return hasher;
        }
        let mut offset = start;
        if hasher.buffer_length > 0 {
            while offset < end && hasher.buffer_length < 64 {
                hasher.buffer[hasher.buffer_length] = bytes[offset];
                hasher.buffer_length += 1;
                offset += 1;
            }
            if hasher.buffer_length == 64 {
                hasher.state = compress(hasher.state, &hasher.buffer, 0);
                hasher.buffer_length = 0;
            }
        }
        while offset + 64 <= end {
            hasher.state = compress(hasher.state, bytes, offset);
            offset += 64;
        }
        while offset < end {
            hasher.buffer[hasher.buffer_length] = bytes[offset];
            hasher.buffer_length += 1;
            offset += 1;
        }
        hasher.total_bytes += (end - start) as u64;
        hasher
    }

    let mut hasher = Sha256State {
        state: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19],
        buffer: [0u8; 64],
        buffer_length: 0,
        total_bytes: 0,
    };

    let mut source_index = 0;
    while source_index < sources.len() {
        let bytes = sources[source_index].as_bytes();
        let mut end = bytes.len();
        let mut crlf_count = 0usize;
        if bytes.len() >= 12 && bytes[0] == b'#' && starts_test_module(bytes, 0) {
            end = 0;
        } else {
            let mut index = 0;
            while index + 8 <= bytes.len() {
                let word = ((bytes[index] as u64) << 56)
                    | ((bytes[index + 1] as u64) << 48)
                    | ((bytes[index + 2] as u64) << 40)
                    | ((bytes[index + 3] as u64) << 32)
                    | ((bytes[index + 4] as u64) << 24)
                    | ((bytes[index + 5] as u64) << 16)
                    | ((bytes[index + 6] as u64) << 8)
                    | (bytes[index + 7] as u64);
                let line_feed = word ^ 0x0a0a_0a0a_0a0a_0a0a;
                let carriage_return = word ^ 0x0d0d_0d0d_0d0d_0d0d;
                let has_newline = ((line_feed.wrapping_sub(0x0101_0101_0101_0101) & !line_feed)
                    | (carriage_return.wrapping_sub(0x0101_0101_0101_0101) & !carriage_return))
                    & 0x8080_8080_8080_8080
                    != 0;
                if !has_newline {
                    index += 8;
                    continue;
                }
                let stop = index + 8;
                while index < stop {
                    if bytes[index] == b'\r' && index + 1 < bytes.len() && bytes[index + 1] == b'\n' {
                        crlf_count += 1;
                    }
                    if bytes[index] == b'\n'
                        && index + 1 < bytes.len()
                        && bytes[index + 1] == b'#'
                        && starts_test_module(bytes, index + 1)
                    {
                        end = index + 1;
                        index = bytes.len();
                        break;
                    }
                    index += 1;
                }
            }
            while index < bytes.len() {
                if bytes[index] == b'\r' && index + 1 < bytes.len() && bytes[index + 1] == b'\n' {
                    crlf_count += 1;
                }
                if bytes[index] == b'\n'
                    && index + 1 < bytes.len()
                    && bytes[index + 1] == b'#'
                    && starts_test_module(bytes, index + 1)
                {
                    end = index + 1;
                    break;
                }
                index += 1;
            }
        }

        let normalized_length = (end - crlf_count) as u64;
        let length_bytes = normalized_length.to_le_bytes();
        hasher = push_subslice(hasher, &length_bytes, 0, 8);
        if crlf_count == 0 {
            hasher = push_subslice(hasher, bytes, 0, end);
        } else {
            let mut slice_start = 0;
            let mut position = 0;
            while position + 8 <= end {
                let word = ((bytes[position] as u64) << 56)
                    | ((bytes[position + 1] as u64) << 48)
                    | ((bytes[position + 2] as u64) << 40)
                    | ((bytes[position + 3] as u64) << 32)
                    | ((bytes[position + 4] as u64) << 24)
                    | ((bytes[position + 5] as u64) << 16)
                    | ((bytes[position + 6] as u64) << 8)
                    | (bytes[position + 7] as u64);
                let carriage_return = word ^ 0x0d0d_0d0d_0d0d_0d0d;
                let has_carriage_return = (carriage_return.wrapping_sub(0x0101_0101_0101_0101) & !carriage_return)
                    & 0x8080_8080_8080_8080
                    != 0;
                if !has_carriage_return {
                    position += 8;
                    continue;
                }
                let stop = position + 8;
                while position < stop {
                    if bytes[position] == b'\r' && position + 1 < end && bytes[position + 1] == b'\n' {
                        hasher = push_subslice(hasher, bytes, slice_start, position);
                        slice_start = position + 1;
                    }
                    position += 1;
                }
            }
            while position < end {
                if bytes[position] == b'\r' && position + 1 < end && bytes[position + 1] == b'\n' {
                    hasher = push_subslice(hasher, bytes, slice_start, position);
                    slice_start = position + 1;
                }
                position += 1;
            }
            hasher = push_subslice(hasher, bytes, slice_start, end);
        }
        source_index += 1;
    }

    let bit_length = hasher.total_bytes * 8;
    hasher.buffer[hasher.buffer_length] = 0x80;
    hasher.buffer_length += 1;
    if hasher.buffer_length > 56 {
        while hasher.buffer_length < 64 {
            hasher.buffer[hasher.buffer_length] = 0;
            hasher.buffer_length += 1;
        }
        hasher.state = compress(hasher.state, &hasher.buffer, 0);
        hasher.buffer_length = 0;
    }
    while hasher.buffer_length < 56 {
        hasher.buffer[hasher.buffer_length] = 0;
        hasher.buffer_length += 1;
    }
    let bit_bytes = bit_length.to_be_bytes();
    let mut index = 0;
    while index < 8 {
        hasher.buffer[56 + index] = bit_bytes[index];
        index += 1;
    }
    hasher.state = compress(hasher.state, &hasher.buffer, 0);

    const HEXADECIMAL_DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut output = [0u8; 64];
    let mut word_index = 0;
    while word_index < 8 {
        let word_bytes = hasher.state[word_index].to_be_bytes();
        let mut byte_index = 0;
        while byte_index < 4 {
            let byte = word_bytes[byte_index];
            let slot = (word_index * 4 + byte_index) * 2;
            output[slot] = HEXADECIMAL_DIGITS[(byte >> 4) as usize];
            output[slot + 1] = HEXADECIMAL_DIGITS[(byte & 0x0f) as usize];
            byte_index += 1;
        }
        word_index += 1;
    }
    output
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::convert::Infallible;
    use std::error::Error as _;

    use pretty_assertions::assert_eq;
    use ryft_core::{
        Array, ArrayIrOperation, ArrayIrValue, ArrayType, DataType, EffectClass, ProgramBuilder, ReferenceRead,
        ReferenceWrite,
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
                 contract `scalar arrays`: missing array support",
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
    fn test_kernel_admission_error() {
        let unsupported = KernelAdmissionError::Unsupported {
            operation: KERNEL_CALL_OPERATION_NAME,
            reason: "scalar arrays".to_owned(),
        };
        let unavailable = KernelAdmissionError::Unavailable { message: "tool missing".to_owned() };
        let incompatible = KernelAdmissionError::Incompatible { message: "schema 2".to_owned() };

        assert_eq!(
            unsupported.to_string(),
            format!("unsupported kernel operation `{KERNEL_CALL_OPERATION_NAME}`: scalar arrays"),
        );
        assert_eq!(unavailable.to_string(), "kernel compiler is unavailable: tool missing");
        assert_eq!(incompatible.to_string(), "kernel compiler is incompatible: schema 2");

        assert_eq!(unsupported.clone(), unsupported);
        assert_ne!(unsupported, unavailable);
        assert_ne!(unavailable, incompatible);
        assert_eq!(format!("{unavailable:?}"), "Unavailable { message: \"tool missing\" }");
        let errors = HashMap::from([(unsupported.clone(), 0), (unavailable.clone(), 1), (incompatible.clone(), 2)]);
        assert_eq!(errors.get(&unsupported), Some(&0));
        assert_eq!(errors.get(&unavailable), Some(&1));
        assert_eq!(errors.get(&incompatible), Some(&2));
    }

    #[test]
    fn test_kernel_admission_error_into_compilation_error() {
        let unsupported = KernelAdmissionError::Unsupported {
            operation: KERNEL_CALL_OPERATION_NAME,
            reason: "scalar arrays".to_owned(),
        };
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
        assert_eq!(
            unavailable.into_compilation_error::<Infallible>("TestCompiler", "array support"),
            KernelCompilationError::Unavailable { message: "tool missing".to_owned() },
        );
        let incompatible = KernelAdmissionError::Incompatible { message: "schema 2".to_owned() };
        assert_eq!(
            incompatible.into_compilation_error::<Infallible>("TestCompiler", "array support"),
            KernelCompilationError::Incompatible { message: "schema 2".to_owned() },
        );
    }

    #[test]
    fn test_kernel_schedule() {
        let default = KernelSchedule::default();
        let scheduled = default
            .with_pipeline_stages(NonZeroUsize::new(2).unwrap())
            .with_buffering_depth(NonZeroUsize::new(3).unwrap())
            .with_maximum_scratch_bytes(0);
        let copied = scheduled;
        assert_eq!(copied, scheduled);
        assert_ne!(default, scheduled);
        assert_eq!(
            format!("{scheduled:?}"),
            "KernelSchedule { pipeline_stages: Some(2), buffering_depth: Some(3), maximum_scratch_bytes: Some(0) }",
        );
        let keys = HashMap::from([(default, 0), (scheduled, 1)]);
        assert_eq!(keys.len(), 2);
        assert_eq!(keys.get(&default), Some(&0));
        assert_eq!(keys.get(&copied), Some(&1));

        // Verify JSON serialization roundtrips, unknown field rejection, and nonzero stage/depth validation.
        let default_json = serde_json::to_string(&default).unwrap();
        assert_eq!(default_json, r#"{"pipeline_stages":null,"buffering_depth":null,"maximum_scratch_bytes":null}"#);
        assert_eq!(serde_json::from_str::<KernelSchedule>(&default_json).unwrap(), default);

        let scheduled_json = serde_json::to_string(&scheduled).unwrap();
        assert_eq!(scheduled_json, r#"{"pipeline_stages":2,"buffering_depth":3,"maximum_scratch_bytes":0}"#);
        assert_eq!(serde_json::from_str::<KernelSchedule>(&scheduled_json).unwrap(), scheduled);

        assert!(
            serde_json::from_str::<KernelSchedule>(
                r#"{"pipeline_stages":null,"buffering_depth":null,"maximum_scratch_bytes":null,"extra":1}"#,
            )
            .is_err(),
        );
        assert!(
            serde_json::from_str::<KernelSchedule>(
                r#"{"pipeline_stages":0,"buffering_depth":null,"maximum_scratch_bytes":null}"#,
            )
            .is_err(),
        );
        assert!(
            serde_json::from_str::<KernelSchedule>(
                r#"{"pipeline_stages":null,"buffering_depth":0,"maximum_scratch_bytes":null}"#,
            )
            .is_err(),
        );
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
        const EMPTY: Option<NonZeroUsize> = KernelSchedule::new().pipeline_stages();
        const STAGES: NonZeroUsize = NonZeroUsize::new(4).unwrap();
        const CONFIGURED: Option<NonZeroUsize> = KernelSchedule::new().with_pipeline_stages(STAGES).pipeline_stages();
        assert_eq!(EMPTY, None);
        assert_eq!(CONFIGURED, Some(STAGES));
    }

    #[test]
    fn test_kernel_schedule_buffering_depth() {
        const EMPTY: Option<NonZeroUsize> = KernelSchedule::new().buffering_depth();
        const DEPTH: NonZeroUsize = NonZeroUsize::new(2).unwrap();
        const CONFIGURED: Option<NonZeroUsize> = KernelSchedule::new().with_buffering_depth(DEPTH).buffering_depth();
        assert_eq!(EMPTY, None);
        assert_eq!(CONFIGURED, Some(DEPTH));
    }

    #[test]
    fn test_kernel_schedule_maximum_scratch_bytes() {
        const EMPTY: Option<usize> = KernelSchedule::new().maximum_scratch_bytes();
        const CONFIGURED: Option<usize> = KernelSchedule::new().with_maximum_scratch_bytes(256).maximum_scratch_bytes();
        assert_eq!(EMPTY, None);
        assert_eq!(CONFIGURED, Some(256));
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
        assert_eq!(format!("{verified:?}"), format!("VerifiedKernel {{ definition: {valid:?} }}"));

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
    fn test_kernel_compiler_admit() {
        let definition = definition(true);
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let compiler = Compiler { events: RefCell::new(vec![]) };
        assert_eq!(compiler.admit(&verified, &true, &1, &KernelSchedule::new()), Ok(()));
        assert_eq!(
            compiler.admit(&verified, &false, &1, &KernelSchedule::new()),
            Err(KernelCompilationError::Unsupported {
                owner: "test_compiler".to_owned(),
                operation: KERNEL_CALL_OPERATION_NAME,
                requested: "scalar arrays".to_owned(),
                capability: "array support".to_owned(),
            }),
        );
        assert_eq!(*compiler.events.borrow(), vec!["admit", "admit"]);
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
    fn test_kernel_compiler_compile() {
        let definition = definition(true);
        let verified = VerifiedKernel::new(&definition, 1).unwrap();
        let compiler = Compiler { events: RefCell::new(vec![]) };
        compiler.admit(&verified, &true, &1, &KernelSchedule::new()).unwrap();
        assert_eq!(
            compiler.compile(&verified, &true, &1, &KernelSchedule::new()),
            Ok(vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))]),
        );
        assert_eq!(*compiler.events.borrow(), vec!["admit", "compile"]);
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

    #[test]
    fn test_lowering_sources_sha256() {
        const EMPTY_SOURCES: [u8; 64] = lowering_sources_sha256(&[]);
        assert_eq!(
            std::str::from_utf8(&EMPTY_SOURCES).unwrap(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        );

        const EMPTY_SINGLE_SOURCE: [u8; 64] = lowering_sources_sha256(&[""]);
        assert_eq!(
            std::str::from_utf8(&EMPTY_SINGLE_SOURCE).unwrap(),
            "af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc",
        );

        const DIGEST: [u8; 64] = lowering_sources_sha256(&["fn alpha() {}\n#[cfg(test)]\nmod tests {}\n", "beta"]);
        const CRLF_AND_DIFFERENT_TESTS: [u8; 64] = lowering_sources_sha256(&[
            "fn alpha() {}\r\n#[cfg(test)]\r\nmod tests { #[test] fn changed() {} }\r\n",
            "beta",
        ]);
        const UNIX_TEST_MARKER: [u8; 64] =
            lowering_sources_sha256(&["fn alpha() {}\n#[cfg(all(test, unix))]\nmod tests {}\n", "beta"]);
        const ATTRIBUTED_TEST_MODULE: [u8; 64] = lowering_sources_sha256(&[
            "fn alpha() {}\n#[cfg(test)]\n#[allow(dead_code)]\n// trailing module comment\npub(crate) mod tests {}\n",
            "beta",
        ]);
        assert_eq!(
            std::str::from_utf8(&DIGEST).unwrap(),
            "50328e04cf612570ede5b3b3038e442dbcf12ecf981295c636b7657e8bcba799",
        );
        assert_eq!(DIGEST, CRLF_AND_DIFFERENT_TESTS);
        assert_eq!(DIGEST, UNIX_TEST_MARKER);
        assert_eq!(DIGEST, ATTRIBUTED_TEST_MODULE);
        assert_ne!(DIGEST, lowering_sources_sha256(&["beta", "fn alpha() {}\n"]));
        assert_ne!(lowering_sources_sha256(&["ab", "cd"]), lowering_sources_sha256(&["a", "bcd"]));

        // Test modules at byte offset 0 truncate the entire file to an empty normalized slice.
        const OFFSET_ZERO_TESTS: [u8; 64] = lowering_sources_sha256(&["#[cfg(test)]\nmod tests {}\n"]);
        const OFFSET_ZERO_ALL_TESTS: [u8; 64] =
            lowering_sources_sha256(&["#[cfg(all(test, unix))]\npub mod tests {}\n"]);
        const OFFSET_ZERO_SUPER_TESTS: [u8; 64] =
            lowering_sources_sha256(&["#[cfg(test)]\r\npub(super) mod tests;\r\n"]);
        assert_eq!(OFFSET_ZERO_TESTS, EMPTY_SINGLE_SOURCE);
        assert_eq!(OFFSET_ZERO_ALL_TESTS, EMPTY_SINGLE_SOURCE);
        assert_eq!(OFFSET_ZERO_SUPER_TESTS, EMPTY_SINGLE_SOURCE);

        // Non-`mod` items gated by `#[cfg(test)]` at column zero must not truncate subsequent production code.
        let helper_first = lowering_sources_sha256(&["#[cfg(test)]\nfn helper() {}\npub fn first() {}\n"]);
        let helper_second = lowering_sources_sha256(&["#[cfg(test)]\nfn helper() {}\npub fn second() {}\n"]);
        assert_ne!(helper_first, EMPTY_SINGLE_SOURCE);
        assert_ne!(helper_first, helper_second);
        assert_eq!(
            helper_first,
            lowering_sources_sha256(&["#[cfg(test)]\nfn helper() {}\npub fn first() {}\n#[cfg(test)]\nmod tests {}\n"]),
        );

        // Exact SHA-256 vectors across both 55/56/57/64 total framed byte lengths and 55/56/57/64-byte source lengths.
        for (length, expected) in [
            (47, "ddc4cb8e0995775ffec5d70413cc7c93ef28dc8a3838a35e0865d7e672c33164"),
            (48, "4be86d9a7232f339aae69888684d179ecfeac254fdd648dc7b50bfc9cde49b60"),
            (49, "35c25dba6c4681dbf9d07c817bc1a08a6b99fdc16f0da891c1dfd225ca8c8711"),
            (55, "047bb419bcb6eaf5e486a770173b6c24dc20e528ae6226a390c474546e36a268"),
            (56, "78e11653a609385c6ece8af1dfc47d153465d38198041479cc0fd8400e554195"),
            (57, "c5645f957c505caee5efe43bc3097fdb90b0e2ed082fa6f93dec15c0c18fc624"),
            (64, "2cff2fae54d5818b273a284f6d3e553b27ef73bccdac4ca997fa57912f0dd7eb"),
        ] {
            let source = "a".repeat(length);
            let digest = lowering_sources_sha256(&[source.as_str()]);
            assert_eq!(std::str::from_utf8(&digest).unwrap(), expected);
        }

        // Multi-block input exceeding 128 bytes exercises multi-chunk compression and 56-byte padding boundary
        // handling, including contiguous slice hashing across CRLF boundaries and lone carriage returns.
        let long = "x".repeat(200);
        let first = lowering_sources_sha256(&[long.as_str()]);
        let second = lowering_sources_sha256(&[&format!("{long}\n#[cfg(test)]\nmod ignored {{}}\n")]);
        assert_ne!(first, second);
        let with_newline = lowering_sources_sha256(&[&format!("{long}\n")]);
        assert_eq!(with_newline, second);

        let crlf_multi_block =
            format!("\r\n{}\r\n\r\n{}\rz\r\n#[cfg(test)]\r\nmod ignored {{}}\r\n", "x".repeat(95), "y".repeat(95));
        let lf_multi_block = format!("\n{}\n\n{}\rz\n", "x".repeat(95), "y".repeat(95));
        assert_eq!(lowering_sources_sha256(&[&crlf_multi_block]), lowering_sources_sha256(&[&lf_multi_block]));
    }
}
