//! Verifies kernel definitions and defines how compiler adapters admit and compile them.
//!
//! A compiler adapter (e.g., for Mosaic, Triton, or cuTile) implements [`KernelCompiler`] and owns its target,
//! options, errors, and output representations. Execution integrations load the resulting artifacts and manage
//! executables and caches through their compilation domains.
//!
//! # Verification
//!
//! An adapter compiles only a [`VerifiedKernel`]. Its [constructor](VerifiedKernel::new) requires
//! [`RegionRefKernelValidationExtension::validate_kernel_initialization`] to accept the [`KernelDefinition`]. This
//! checks reference accesses, definite initialization, window bounds, full output coverage and races between grid
//! points. A [`VerifiedKernel`] borrows its definition immutably. Its body and call metadata cannot change while an
//! adapter holds it, and a semantic rewrite requires a new definition and verification. Support for a kernel on a
//! particular compiler, target or device remains a separate check.
//!
//! # Adapter Contract
//!
//! Before looking up a cached artifact, call [`KernelCompiler::admit`] to check semantic support, target
//! compatibility, the compiler installation, and the options and schedule. Adapters can attribute shared admission
//! failures to a particular compiler with [`KernelAdmissionError::into_compilation_error`]. [`KernelCompilationError`]
//! distinguishes unsupported contracts, missing installations, incompatible versions, and compiler failures.
//!
//! Execution integrations combine [`KernelDefinition::semantic_key`] with [`KernelCompiler::configuration_key`] and
//! their own execution requirements to identify reusable artifacts. An adapter can include [`lowering_sources_sha256`]
//! in its configuration key to invalidate cached artifacts when its lowering changes.
//!
//! On a cache miss, [`KernelCompiler::compile`] compiles the admitted definition. For uncached compilation,
//! [`VerifiedKernel::compile`] delegates to [`KernelCompiler::admit_and_compile`] so an adapter can reuse the plan it
//! built during admission. Neither path falls back to another compiler.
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
use crate::initialization::KernelInitializationError;
use crate::operations::{KernelExtension, NoKernelExtension};
use crate::validation::RegionRefKernelValidationExtension;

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
    /// Attributes an unsupported operation to the adapter and its missing capability. Installation and version
    /// failures retain their original messages.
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
    /// Verifies the body and static launch of `definition` before compiler admission. Specialize dynamic grid extents
    /// and scalar prefetch values first. Verification checks reference accesses, initialization, bounds, and full
    /// output coverage. Overlapping mutable windows require grid ordering or exclusively atomic accumulation.
    ///
    /// [Launch qualification](crate::initialization#launch-qualification) can prove separable tilings and certain
    /// affine mappings without enumerating the grid. Other mappings require one check per grid point. Sequential
    /// axes that carry a window may also require separate body checks for the first and later steps. These two
    /// checks each have their own limit of `maximum_programs`. A single body check is always permitted, even at zero.
    /// The limit affects verification only and contributes to neither the semantic key nor the compiler configuration.
    ///
    /// # Parameters
    ///
    ///   - `definition`: Immutable [`KernelDefinition`] whose body and launch metadata are verified.
    ///   - `maximum_programs`: Maximum number of grid points or carry axis case combinations that qualification may
    ///     enumerate before returning [`KernelInitializationError::QualificationLimit`].
    ///
    /// # Errors
    ///
    /// Propagates the [`KernelInitializationError`] returned by
    /// [`RegionRefKernelValidationExtension::validate_kernel_initialization`].
    pub fn new(
        definition: &'o KernelDefinition<Extension>,
        maximum_programs: usize,
    ) -> Result<Self, KernelInitializationError> {
        definition
            .body()
            .entry_region_ref()
            .validate_kernel_initialization(definition.operation(), maximum_programs)?;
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
    /// Successful qualification discharges the assertion for exceeding the staging budget. The call retains the
    /// effects of its mapping programs and any window checks that its types do not prove total. An adapter replacing
    /// the call must preserve those checks or reject the call, independently of any assertion in the body.
    #[inline]
    pub fn boundary_effects(&self) -> EffectClasses {
        self.definition.operation().effect_classes(true)
    }

    /// Returns the effects of one application of the verified definition, combining [`Self::boundary_effects`] with
    /// all effects of the body. A consumer replacing the verified call (e.g., a backend that builds a custom call)
    /// uses this summary in place of [`KernelDefinition::effects`]. Only the assertion for exceeding the staging
    /// budget can disappear. In particular, verification preserves assertions in the body and the distinction
    /// between local reference state and explicitly declared state.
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

// Copying the proof copies only a reference. Deriving `Copy` would unnecessarily require `Extension: Copy`.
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

/// Returns the SHA-256 digest of an adapter's ordered `sources` as 64 lowercase hexadecimal bytes. Use
/// `include_str!(...)` in a `const` initializer to let `rustc` track the files and embed only the digest. Changes
/// to unit tests or line endings then leave persisted artifacts and tuning records valid.
///
/// Put all production code before the first test module in each file. The digest stops at the first
/// `#[cfg(test)]` or `#[cfg(all(test, ...))]` line at column zero followed by a module declaration at column zero.
/// Blank lines, line comments and single-line attributes may intervene. Examples inside comments and string literals
/// do not end the production prefix. This convention lets adapters include source text without parsing Rust.
///
/// Each prefix contributes its byte length as a little-endian `u64` followed by its bytes, so moving text between
/// files changes the digest. Both the length and the bytes use LF in place of CRLF and preserve lone carriage returns.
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

    impl Sha256State {
        /// Appends the bytes to the current block, compressing complete blocks directly from the input.
        const fn push(&mut self, mut bytes: &[u8]) {
            self.total_bytes += bytes.len() as u64;
            if self.buffer_length != 0 {
                let available = 64 - self.buffer_length;
                let tail = self.buffer.split_at_mut(self.buffer_length).1;
                if bytes.len() < available {
                    tail.split_at_mut(bytes.len()).0.copy_from_slice(bytes);
                    self.buffer_length += bytes.len();
                    return;
                }
                let (head, rest) = bytes.split_at(available);
                tail.copy_from_slice(head);
                self.state = compress(self.state, &self.buffer, 0);
                bytes = rest;
            }

            let mut offset = 0;
            while offset + 64 <= bytes.len() {
                self.state = compress(self.state, bytes, offset);
                offset += 64;
            }
            let tail = bytes.split_at(offset).1;
            self.buffer.split_at_mut(tail.len()).0.copy_from_slice(tail);
            self.buffer_length = tail.len();
        }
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
    /// `rustc` counts function calls and loop iterations toward its `long_running_const_eval` budget. Inline
    /// rotations and word decoding, add in `u64` before truncating to `u32`, and unroll eight rounds at a time
    /// so large adapters can evaluate the digest at compile time.
    const fn compress(mut state: [u32; 8], block: &[u8], offset: usize) -> [u32; 8] {
        // Rotates a 32-bit word right by the given number of bits.
        macro_rules! rotate_right {
            ($value:expr, $shift:expr) => {
                ($value >> $shift) | ($value << (32 - $shift))
            };
        }
        // Decodes one big-endian 32-bit word from the current block.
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

    /// Returns whether `pattern` matches the bytes at `offset`.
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

    /// Recognizes the two forms of test gating used by the compiler adapters.
    const fn is_test_attribute(bytes: &[u8], start: usize) -> bool {
        if starts_with(bytes, start, b"#[cfg(test)]") {
            return true;
        }
        if !starts_with(bytes, start, b"#[cfg(all(test,") {
            return false;
        }
        let mut end = start + b"#[cfg(all(test,".len();
        while end < bytes.len() && bytes[end] != b'\n' && bytes[end] != b'\r' {
            end += 1;
        }
        starts_with(bytes, end - 3, b"))]")
    }

    /// Returns the end of the production prefix and its number of CRLF pairs. Count them while finding the
    /// boundary because the normalized byte length precedes the contents in the hash.
    const fn production_prefix(bytes: &[u8]) -> (usize, usize) {
        /// Lexical context at the current byte. Only code can introduce a test module.
        enum Context {
            /// Rust source outside comments and literals.
            Code,

            /// A comment extending to the next line feed.
            LineComment,

            /// A block comment and its nesting depth.
            BlockComment(usize),

            /// A quoted string with backslash escapes.
            String,

            /// A raw string and the number of hashes in its closing delimiter.
            RawString(usize),
        }

        let mut context = Context::Code;
        let mut before_test = None;
        let mut index = 0;
        let mut crlf_count = 0;
        let length = bytes.len();
        while index < length {
            let byte = bytes[index];
            if byte == b'\n' && index > 0 && bytes[index - 1] == b'\r' {
                crlf_count += 1;
            }

            // Save the prefix at the attribute, but commit to it only when a module follows. Scan intervening
            // attributes in the same lexical context so examples in doc strings cannot act as declarations.
            if index == 0 || bytes[index - 1] == b'\n' {
                if !matches!(context, Context::Code) {
                    before_test = None;
                } else if byte == b'#' && starts_with(bytes, index, b"#[") {
                    if before_test.is_none() && is_test_attribute(bytes, index) {
                        before_test = Some((index, crlf_count));
                    }
                } else if let Some(prefix) = before_test {
                    if starts_with(bytes, index, b"mod ")
                        || starts_with(bytes, index, b"pub mod ")
                        || starts_with(bytes, index, b"pub(crate) mod ")
                        || starts_with(bytes, index, b"pub(super) mod ")
                    {
                        return prefix;
                    }
                    if byte != b'\n' && !starts_with(bytes, index, b"\r\n") && !starts_with(bytes, index, b"//") {
                        before_test = None;
                    }
                }
            }

            match context {
                Context::Code => match byte {
                    // An item on the attribute's own line may be a helper followed by more production code.
                    b']' if before_test.is_some()
                        && !starts_with(bytes, index + 1, b"\n")
                        && !starts_with(bytes, index + 1, b"\r\n") =>
                    {
                        before_test = None;
                    }
                    b'/' if starts_with(bytes, index, b"//") => {
                        context = Context::LineComment;
                        index += 1;
                    }
                    b'/' if starts_with(bytes, index, b"/*") => {
                        context = Context::BlockComment(1);
                        index += 1;
                    }
                    // Character and byte literals can contain a double quote.
                    b'\'' if starts_with(bytes, index, b"'\"'") => index += 2,
                    b'\'' if starts_with(bytes, index, b"'\\\"'") => index += 3,
                    b'"' => {
                        // Ordinary, byte and C strings share the same delimiters, including the raw forms.
                        let mut start = index;
                        while start > 0 && bytes[start - 1] == b'#' {
                            start -= 1;
                        }
                        context = if start > 0 && bytes[start - 1] == b'r' {
                            Context::RawString(index - start)
                        } else {
                            Context::String
                        };
                    }
                    _ => {}
                },
                Context::LineComment => {
                    if byte == b'\n' {
                        context = Context::Code;
                    }
                }
                Context::BlockComment(depth) => {
                    if byte == b'/' && starts_with(bytes, index, b"/*") {
                        context = Context::BlockComment(depth + 1);
                        index += 1;
                    } else if byte == b'*' && starts_with(bytes, index, b"*/") {
                        context = if depth == 1 { Context::Code } else { Context::BlockComment(depth - 1) };
                        index += 1;
                    }
                }
                Context::String => {
                    if byte == b'\\' && index + 1 < length {
                        index += 1;
                    } else if byte == b'"' {
                        context = Context::Code;
                    }
                }
                Context::RawString(hashes) => {
                    if byte == b'"' {
                        let mut count = 0;
                        while count < hashes && index + count + 1 < bytes.len() && bytes[index + count + 1] == b'#' {
                            count += 1;
                        }
                        if count == hashes {
                            context = Context::Code;
                            index += count;
                        }
                    }
                }
            }
            index += 1;
        }
        (index, crlf_count)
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
        let (end, mut crlf_count) = production_prefix(bytes);
        let length = ((end - crlf_count) as u64).to_le_bytes();
        hasher.push(&length);

        // Skip runs without carriage returns eight bytes at a time to stay within the constant evaluation
        // budget for large adapters checked out with CRLF line endings.
        let mut remaining = bytes.split_at(end).0;
        let mut index = 0;
        while crlf_count != 0 {
            if index + 8 <= remaining.len()
                && remaining[index] != b'\r'
                && remaining[index + 1] != b'\r'
                && remaining[index + 2] != b'\r'
                && remaining[index + 3] != b'\r'
                && remaining[index + 4] != b'\r'
                && remaining[index + 5] != b'\r'
                && remaining[index + 6] != b'\r'
                && remaining[index + 7] != b'\r'
            {
                index += 8;
            } else if remaining[index] == b'\r' && remaining[index + 1] == b'\n' {
                let (prefix, suffix) = remaining.split_at(index);
                hasher.push(prefix);
                remaining = suffix.split_at(1).1;
                crlf_count -= 1;
                index = 0;
            } else {
                index += 1;
            }
        }
        hasher.push(remaining);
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
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;
    use std::convert::Infallible;
    use std::error::Error as _;
    use std::{io, ptr, str};

    use indoc::indoc;
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, ArrayType, DataType, EffectClass, ReferenceRead, ReferenceWrite};
    use serde_json::error::Category;

    use crate::authoring::{MappingExpression, ParameterWindow, mapped_call, whole_array_parameter};
    use crate::calls::{KERNEL_CALL_OPERATION_NAME, KernelCallOperation};
    use crate::grids::{Grid, GridAxis};
    use crate::interpretation::DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS;
    use crate::mappings::BoundaryPolicy;
    use crate::validation::KernelParameterAccess;

    use super::*;

    /// Distinct hints make it possible to detect a builder that changes another field.
    const SCHEDULE: KernelSchedule = KernelSchedule::new()
        .with_pipeline_stages(NonZeroUsize::new(2).unwrap())
        .with_buffering_depth(NonZeroUsize::new(3).unwrap())
        .with_maximum_scratch_bytes(0);

    /// Failure after the compiler has already admitted a kernel.
    #[derive(Debug, PartialEq, Eq, Error)]
    #[error("tool exited with status {0}")]
    struct ToolError(i32);

    /// Records the calls made by the default implementation of [`KernelCompiler::admit_and_compile`].
    #[derive(Default)]
    struct Compiler {
        /// Admission and compilation calls in invocation order.
        events: RefCell<Vec<&'static str>>,
    }

    impl KernelCompiler for Compiler {
        type Target = bool;
        type Options = u32;
        type Output = Vec<ArrayIrType>;
        type Error = ToolError;

        fn admit(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &bool,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<(), KernelCompilationError<ToolError>> {
            let _ = (kernel, options, schedule);
            self.events.borrow_mut().push("admit");
            if !target {
                return Err(KernelCompilationError::Unavailable { message: "target disabled".to_owned() });
            }
            Ok(())
        }

        fn configuration_key(
            &self,
            target: &bool,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<Vec<u8>, KernelCompilationError<ToolError>> {
            Ok(format!("test_compiler schema 1 target {target} options {options} schedule {schedule:?}").into_bytes())
        }

        fn compile(
            &self,
            kernel: &VerifiedKernel<'_>,
            target: &bool,
            options: &u32,
            schedule: &KernelSchedule,
        ) -> Result<Vec<ArrayIrType>, KernelCompilationError<ToolError>> {
            let _ = (target, schedule);
            self.events.borrow_mut().push("compile");
            if *options == 0 {
                return Err(KernelCompilationError::Compiler(ToolError(1)));
            }
            Ok(kernel.definition().operation().output_types())
        }
    }

    /// Traces a scalar copy whose only effects are the reference accesses in its body.
    fn copy_definition() -> KernelDefinition {
        let input = whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly).unwrap();
        let output = whole_array_parameter(ArrayType::scalar(DataType::I32), KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            references[1].write(&references[0].read()?)?;
            Ok(())
        })
        .unwrap()
    }

    /// The start `i * (1 - i)` is zero at both grid points. Enumeration verifies the windows, but the inferred
    /// bounds of the mapping alone still require a launch assertion.
    fn checked_definition() -> KernelDefinition {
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
        KernelDefinition::trace(call, |(references, _)| {
            references[0].write(&references[0].read()?)?;
            Ok(())
        })
        .unwrap()
    }

    /// Checks that a misleading marker leaves subsequent production code in the digest and that a real test
    /// module still ends the prefix.
    fn assert_production_prefix(source: &str) {
        let digest = lowering_sources_sha256(&[source]);
        assert_ne!(digest, lowering_sources_sha256(&[&format!("{source}fn lower() {{}}")]));
        assert_eq!(digest, lowering_sources_sha256(&[&format!("{source}#[cfg(test)]\nmod tests {{}}")]));
    }

    #[test]
    fn test_kernel_compilation_error_display() {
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
        assert_eq!(KernelCompilationError::Compiler(ToolError(1)).to_string(), "tool exited with status 1");
    }

    #[test]
    fn test_kernel_compilation_error_source() {
        /// A compiler failure that wraps the original tool diagnostic.
        #[derive(Debug, Error)]
        #[error("tool invocation failed")]
        struct InvocationError(#[source] io::Error);

        let error = KernelCompilationError::Compiler(InvocationError(io::Error::other("tool missing")));
        assert_eq!(error.to_string(), "tool invocation failed");
        let source = error.source().unwrap().downcast_ref::<io::Error>().unwrap();
        assert_eq!(source.to_string(), "tool missing");
        assert!(KernelCompilationError::Compiler(ToolError(1)).source().is_none());
    }

    #[test]
    fn test_kernel_compilation_error_debug_equality_and_hash() {
        let error = KernelCompilationError::<Infallible>::Unavailable { message: "tool missing".to_owned() };
        assert_eq!(format!("{error:?}"), "Unavailable { message: \"tool missing\" }");
        assert_eq!(error.clone(), error);
        assert_ne!(error, KernelCompilationError::Incompatible { message: "tool missing".to_owned() });

        let errors = HashMap::from([(error.clone(), 1)]);
        assert_eq!(errors.get(&error), Some(&1));
        assert_eq!(errors.get(&KernelCompilationError::Unavailable { message: "offline".to_owned() }), None);
    }

    #[test]
    fn test_kernel_admission_error_display() {
        let unsupported = KernelAdmissionError::Unsupported {
            operation: KERNEL_CALL_OPERATION_NAME,
            reason: "scalar arrays".to_owned(),
        };
        assert_eq!(
            unsupported.to_string(),
            format!("unsupported kernel operation `{KERNEL_CALL_OPERATION_NAME}`: scalar arrays"),
        );
        let unavailable = KernelAdmissionError::Unavailable { message: "tool missing".to_owned() };
        assert_eq!(unavailable.to_string(), "kernel compiler is unavailable: tool missing");
        let incompatible = KernelAdmissionError::Incompatible { message: "schema 2".to_owned() };
        assert_eq!(incompatible.to_string(), "kernel compiler is incompatible: schema 2");
    }

    #[test]
    fn test_kernel_admission_error_debug_equality_and_hash() {
        let error = KernelAdmissionError::Unavailable { message: "tool missing".to_owned() };
        assert_eq!(format!("{error:?}"), "Unavailable { message: \"tool missing\" }");
        assert_eq!(error.clone(), error);
        assert_ne!(error, KernelAdmissionError::Incompatible { message: "tool missing".to_owned() });

        let errors = HashMap::from([(error.clone(), 1)]);
        assert_eq!(errors.get(&error), Some(&1));
        assert_eq!(errors.get(&KernelAdmissionError::Unavailable { message: "offline".to_owned() }), None);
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
    fn test_kernel_schedule_debug_equality_and_hash() {
        assert_eq!(
            format!("{SCHEDULE:?}"),
            "KernelSchedule { pipeline_stages: Some(2), buffering_depth: Some(3), maximum_scratch_bytes: Some(0) }",
        );
        let copied = SCHEDULE;
        assert_eq!(copied, SCHEDULE);
        assert_ne!(copied, KernelSchedule::default());
        let schedules = HashMap::from([(SCHEDULE, 1)]);
        assert_eq!(schedules.get(&copied), Some(&1));
        assert_eq!(schedules.get(&SCHEDULE.without_maximum_scratch_bytes()), None);
    }

    #[test]
    fn test_kernel_schedule_serialization() {
        let empty = r#"{"pipeline_stages":null,"buffering_depth":null,"maximum_scratch_bytes":null}"#;
        assert_eq!(serde_json::to_string(&KernelSchedule::new()).unwrap(), empty);
        assert_eq!(serde_json::from_str::<KernelSchedule>(empty).unwrap(), KernelSchedule::new());
        assert_eq!(serde_json::from_str::<KernelSchedule>("{}").unwrap(), KernelSchedule::new());

        let configured = r#"{"pipeline_stages":2,"buffering_depth":3,"maximum_scratch_bytes":0}"#;
        assert_eq!(serde_json::to_string(&SCHEDULE).unwrap(), configured);
        assert_eq!(serde_json::from_str::<KernelSchedule>(configured).unwrap(), SCHEDULE);
    }

    #[test]
    fn test_kernel_schedule_deserialization_rejects_invalid_hints() {
        let unknown = serde_json::from_str::<KernelSchedule>(r#"{"extra":1}"#).unwrap_err();
        assert_eq!(unknown.classify(), Category::Data);
        let stages = serde_json::from_str::<KernelSchedule>(r#"{"pipeline_stages":0}"#).unwrap_err();
        assert_eq!(stages.classify(), Category::Data);
        let depth = serde_json::from_str::<KernelSchedule>(r#"{"buffering_depth":0}"#).unwrap_err();
        assert_eq!(depth.classify(), Category::Data);
        let scratch = serde_json::from_str::<KernelSchedule>(r#"{"maximum_scratch_bytes":-1}"#).unwrap_err();
        assert_eq!(scratch.classify(), Category::Data);
    }

    #[test]
    fn test_kernel_schedule_new() {
        assert_eq!(KernelSchedule::new(), KernelSchedule::default());
    }

    #[test]
    fn test_kernel_schedule_with_pipeline_stages() {
        let stages = NonZeroUsize::new(4).unwrap();
        assert_eq!(SCHEDULE.with_pipeline_stages(stages), KernelSchedule { pipeline_stages: Some(stages), ..SCHEDULE });
    }

    #[test]
    fn test_kernel_schedule_without_pipeline_stages() {
        const CLEARED: KernelSchedule = SCHEDULE.without_pipeline_stages();
        assert_eq!(CLEARED, KernelSchedule { pipeline_stages: None, ..SCHEDULE });
    }

    #[test]
    fn test_kernel_schedule_with_buffering_depth() {
        let depth = NonZeroUsize::new(4).unwrap();
        assert_eq!(SCHEDULE.with_buffering_depth(depth), KernelSchedule { buffering_depth: Some(depth), ..SCHEDULE });
    }

    #[test]
    fn test_kernel_schedule_without_buffering_depth() {
        const CLEARED: KernelSchedule = SCHEDULE.without_buffering_depth();
        assert_eq!(CLEARED, KernelSchedule { buffering_depth: None, ..SCHEDULE });
    }

    #[test]
    fn test_kernel_schedule_with_maximum_scratch_bytes() {
        assert_eq!(
            SCHEDULE.with_maximum_scratch_bytes(64),
            KernelSchedule { maximum_scratch_bytes: Some(64), ..SCHEDULE },
        );
    }

    #[test]
    fn test_kernel_schedule_without_maximum_scratch_bytes() {
        const CLEARED: KernelSchedule = SCHEDULE.without_maximum_scratch_bytes();
        assert_eq!(CLEARED, KernelSchedule { maximum_scratch_bytes: None, ..SCHEDULE });
    }

    #[test]
    fn test_kernel_schedule_pipeline_stages() {
        const STAGES: Option<NonZeroUsize> = SCHEDULE.pipeline_stages();
        assert_eq!(KernelSchedule::new().pipeline_stages(), None);
        assert_eq!(STAGES, NonZeroUsize::new(2));
    }

    #[test]
    fn test_kernel_schedule_buffering_depth() {
        const DEPTH: Option<NonZeroUsize> = SCHEDULE.buffering_depth();
        assert_eq!(KernelSchedule::new().buffering_depth(), None);
        assert_eq!(DEPTH, NonZeroUsize::new(3));
    }

    #[test]
    fn test_kernel_schedule_maximum_scratch_bytes() {
        const BUDGET: Option<usize> = SCHEDULE.maximum_scratch_bytes();
        assert_eq!(KernelSchedule::new().maximum_scratch_bytes(), None);
        assert_eq!(BUDGET, Some(0));
    }

    #[test]
    fn test_verified_kernel_new() {
        let definition = copy_definition();
        let verified = VerifiedKernel::new(&definition, 0).unwrap();
        assert_eq!(verified.effects(), definition.effects());

        // The same signature permits a body with a missing write until initialization is checked.
        let incomplete: KernelDefinition = KernelDefinition::trace(definition.operation().clone(), |_| Ok(())).unwrap();
        let error = VerifiedKernel::new(&incomplete, 0).unwrap_err();
        assert_eq!(error, KernelInitializationError::IncompleteBody { parameter: 1 });
        assert_eq!(error.to_string(), "kernel body does not definitely initialize write-only parameter 1");
    }

    #[test]
    fn test_verified_kernel_new_requires_specialization() {
        let call =
            KernelCallOperation::new_with_prefetch(Grid::empty(), vec![], vec![ArrayType::scalar(DataType::I32)])
                .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        assert_eq!(
            VerifiedKernel::new(&definition, 1).unwrap_err(),
            KernelInitializationError::UnsupportedLaunch { boundary: "unspecialized scalar prefetch" },
        );
        let specialized = definition.specialize_prefetch(&[Array::scalar(2i32).unwrap()]).unwrap();
        assert_eq!(VerifiedKernel::new(&specialized, 0).unwrap().effects(), EffectsSummary::PURE);
    }

    #[test]
    fn test_verified_kernel_definition() {
        let definition = copy_definition();
        let verified = VerifiedKernel::new(&definition, 0).unwrap();
        let copied = verified;
        assert!(ptr::eq(verified.definition(), &definition));
        assert!(ptr::eq(copied.definition(), &definition));
        assert_eq!(format!("{verified:?}"), format!("VerifiedKernel {{ definition: {definition:?} }}"));
    }

    #[test]
    fn test_verified_kernel_boundary_effects() {
        let copy = copy_definition();
        assert_eq!(VerifiedKernel::new(&copy, 0).unwrap().boundary_effects(), EffectClasses::NONE);
        let checked = checked_definition();
        assert_eq!(
            VerifiedKernel::new(&checked, 2).unwrap().boundary_effects(),
            EffectClasses::single(EffectClass::OrderedAssertion),
        );
    }

    #[test]
    fn test_verified_kernel_effects() {
        let definition = checked_definition();
        let verified = VerifiedKernel::new(&definition, 2).unwrap();
        let assertion = EffectClasses::single(EffectClass::OrderedAssertion);
        let state = EffectClasses::single(EffectClass::OrderedState);
        assert_eq!(verified.effects().classes(), assertion.union(state));
        assert_eq!(verified.effects(), definition.effects());
        assert!(!verified.effects().has_explicit_ordered_state());
    }

    #[test]
    fn test_verified_kernel_effects_discharges_qualification_limit() {
        // Reversing the windows requires enumeration, even for a read-only input. Staging retains an assertion
        // until verification with a larger budget can rule out a qualification failure.
        let maximum = DEFAULT_KERNEL_INTERPRETATION_MAXIMUM_PROGRAMS;
        let programs = maximum + 1;
        let call = mapped_call(
            Grid::new(vec![GridAxis::parallel(programs)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::U8, [programs]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::ElementStarts {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    starts: vec![MappingExpression::Constant(maximum) - MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            references[0].read()?;
            Ok(())
        })
        .unwrap();
        let assertion = EffectClasses::single(EffectClass::OrderedAssertion);
        let state = EffectClasses::single(EffectClass::OrderedState);
        assert_eq!(definition.effects().classes(), assertion.union(state));
        assert_eq!(
            VerifiedKernel::new(&definition, maximum).unwrap_err(),
            KernelInitializationError::QualificationLimit { programs, maximum },
        );
        let verified = VerifiedKernel::new(&definition, programs).unwrap();
        assert_eq!(verified.boundary_effects(), EffectClasses::NONE);
        assert_eq!(verified.effects().classes(), state);
        assert_eq!(verified.effects(), definition.body().effects());
    }

    #[test]
    fn test_verified_kernel_compile() {
        /// An adapter that builds and consumes its plan in one call.
        #[derive(Default)]
        struct SinglePassCompiler {
            /// Number of plans built, including rejected attempts.
            calls: Cell<usize>,
        }

        impl KernelCompiler for SinglePassCompiler {
            type Target = bool;
            type Options = u32;
            type Output = (u32, KernelSchedule, Vec<ArrayIrType>);
            type Error = Infallible;

            fn admit(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &bool,
                options: &u32,
                schedule: &KernelSchedule,
            ) -> Result<(), KernelCompilationError<Infallible>> {
                let _ = (kernel, target, options, schedule);
                unreachable!("the override handles admission")
            }

            fn configuration_key(
                &self,
                target: &bool,
                options: &u32,
                schedule: &KernelSchedule,
            ) -> Result<Vec<u8>, KernelCompilationError<Infallible>> {
                let _ = (target, options, schedule);
                unreachable!("uncached compilation needs no configuration key")
            }

            fn compile(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &bool,
                options: &u32,
                schedule: &KernelSchedule,
            ) -> Result<Self::Output, KernelCompilationError<Infallible>> {
                let _ = (kernel, target, options, schedule);
                unreachable!("the override handles compilation")
            }

            fn admit_and_compile(
                &self,
                kernel: &VerifiedKernel<'_>,
                target: &bool,
                options: &u32,
                schedule: &KernelSchedule,
            ) -> Result<Self::Output, KernelCompilationError<Infallible>> {
                self.calls.set(self.calls.get() + 1);
                if !target {
                    return Err(KernelCompilationError::Incompatible { message: "unsupported target".to_owned() });
                }
                Ok((*options, *schedule, kernel.definition().operation().output_types()))
            }
        }

        let definition = copy_definition();
        let verified = VerifiedKernel::new(&definition, 0).unwrap();
        let compiler = SinglePassCompiler::default();
        assert_eq!(
            verified.compile(&compiler, &true, &9, &SCHEDULE),
            Ok((9, SCHEDULE, vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))])),
        );
        assert_eq!(compiler.calls.get(), 1);
        assert_eq!(
            verified.compile(&compiler, &false, &9, &SCHEDULE),
            Err(KernelCompilationError::Incompatible { message: "unsupported target".to_owned() }),
        );
        assert_eq!(compiler.calls.get(), 2);
    }

    #[test]
    fn test_kernel_compiler_admit() {
        let definition = copy_definition();
        let verified = VerifiedKernel::new(&definition, 0).unwrap();
        let compiler = Compiler::default();
        assert_eq!(compiler.admit(&verified, &true, &1, &SCHEDULE), Ok(()));
        assert_eq!(
            compiler.admit(&verified, &false, &1, &SCHEDULE),
            Err(KernelCompilationError::Unavailable { message: "target disabled".to_owned() }),
        );
        assert_eq!(compiler.events.into_inner(), ["admit", "admit"]);
    }

    #[test]
    fn test_kernel_compiler_configuration_key() {
        let compiler = Compiler::default();
        let key = compiler.configuration_key(&true, &1, &SCHEDULE).unwrap();
        assert_eq!(compiler.configuration_key(&true, &1, &SCHEDULE).unwrap(), key);
        assert_ne!(compiler.configuration_key(&false, &1, &SCHEDULE).unwrap(), key);
        assert_ne!(compiler.configuration_key(&true, &2, &SCHEDULE).unwrap(), key);
        assert_ne!(compiler.configuration_key(&true, &1, &SCHEDULE.without_pipeline_stages()).unwrap(), key);
        assert_ne!(compiler.configuration_key(&true, &1, &SCHEDULE.without_buffering_depth()).unwrap(), key);
        assert_ne!(compiler.configuration_key(&true, &1, &SCHEDULE.without_maximum_scratch_bytes()).unwrap(), key);
        assert!(compiler.events.into_inner().is_empty());
    }

    #[test]
    fn test_kernel_compiler_compile() {
        let definition = copy_definition();
        let verified = VerifiedKernel::new(&definition, 0).unwrap();
        let compiler = Compiler::default();
        compiler.admit(&verified, &true, &1, &SCHEDULE).unwrap();
        assert_eq!(
            compiler.compile(&verified, &true, &1, &SCHEDULE),
            Ok(vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))]),
        );
        assert_eq!(compiler.events.into_inner(), ["admit", "compile"]);
    }

    #[test]
    fn test_kernel_compiler_admit_and_compile() {
        let definition = copy_definition();
        let verified = VerifiedKernel::new(&definition, 0).unwrap();
        let compiler = Compiler::default();
        assert_eq!(
            compiler.admit_and_compile(&verified, &true, &1, &SCHEDULE),
            Ok(vec![ArrayIrType::Array(ArrayType::scalar(DataType::I32))]),
        );
        assert_eq!(compiler.events.take(), ["admit", "compile"]);

        // Rejection prevents compilation. A failure after admission preserves the compiler's concrete error.
        assert_eq!(
            compiler.admit_and_compile(&verified, &false, &1, &SCHEDULE),
            Err(KernelCompilationError::Unavailable { message: "target disabled".to_owned() }),
        );
        assert_eq!(compiler.events.take(), ["admit"]);
        assert_eq!(
            compiler.admit_and_compile(&verified, &true, &0, &SCHEDULE),
            Err(KernelCompilationError::Compiler(ToolError(1))),
        );
        assert_eq!(compiler.events.into_inner(), ["admit", "compile"]);
    }

    #[test]
    fn test_lowering_sources_sha256() {
        const EMPTY: [u8; 64] = lowering_sources_sha256(&[]);
        const SINGLE: [u8; 64] = lowering_sources_sha256(&[""]);
        const PAIR: [u8; 64] = lowering_sources_sha256(&["fn alpha() {}\n", "beta"]);
        assert_eq!(&EMPTY, b"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(&SINGLE, b"af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc");
        assert_eq!(&PAIR, b"50328e04cf612570ede5b3b3038e442dbcf12ecf981295c636b7657e8bcba799");
    }

    #[test]
    fn test_lowering_sources_sha256_source_boundaries() {
        assert_ne!(lowering_sources_sha256(&["ab", "cd"]), lowering_sources_sha256(&["cd", "ab"]));
        assert_ne!(lowering_sources_sha256(&["ab", "cd"]), lowering_sources_sha256(&["a", "bcd"]));
        assert_eq!(
            &lowering_sources_sha256(&["// β\n"]),
            b"0569682352b4cc3424857bc241f4227a496904a6b09412e5290b2023cddd7610",
        );
    }

    #[test]
    fn test_lowering_sources_sha256_test_modules() {
        const EXPECTED: [u8; 64] = lowering_sources_sha256(&["fn alpha() {}\n", "beta"]);
        const ATTRIBUTED: &str = indoc! {"
            fn alpha() {}
            #[cfg(test)]
            #[allow(dead_code)]
            // Module comment.

            pub(crate) mod tests {}
        "};
        assert_eq!(lowering_sources_sha256(&[ATTRIBUTED, "beta"]), EXPECTED);
        assert_eq!(
            lowering_sources_sha256(&[
                "fn alpha() {}\r\n#[cfg(test)]\r\nmod tests { #[test] fn changed() {} }\r\n",
                "beta",
            ]),
            EXPECTED,
        );

        // A file containing only a test module still contributes an empty length prefix.
        let empty = lowering_sources_sha256(&[""]);
        assert_eq!(lowering_sources_sha256(&["#[cfg(test)]\nmod tests {}\n"]), empty);
        assert_eq!(lowering_sources_sha256(&["#[cfg(all(test, unix))]\npub mod tests {}\n"]), empty);
        assert_eq!(lowering_sources_sha256(&["#[cfg(test)]\r\npub(super) mod tests;\r\n"]), empty);
    }

    #[test]
    fn test_lowering_sources_sha256_test_attribute_on_other_items() {
        let source = indoc! {"
            #[cfg(test)]
            fn helper() {}
            mod adapter {
                #[cfg(test)]
                mod tests {}
            }
        "};
        assert_production_prefix(source);

        let inline = indoc! {"
            #[cfg(test)]
            #[allow(dead_code)] fn helper() {}
            mod adapter {}
        "};
        assert_production_prefix(inline);
        assert_production_prefix("#[cfg(test)]\rfn helper() {}\nmod adapter {}\n");
    }

    #[test]
    fn test_lowering_sources_sha256_module_marker_in_attribute() {
        let source = indoc! {r##"
            #[cfg(test)]
            #[doc = r#"An example [link]
            mod tests {}
            "#]
            fn helper() {}
        "##};
        assert_production_prefix(source);
    }

    #[test]
    fn test_lowering_sources_sha256_module_markers_in_literals() {
        let source = indoc! {r##"
            const QUOTE: char = '"';
            const BYTE: u8 = b'\"';
            const TEMPLATE: &str = r#"
            "quoted"
            #[cfg(test)]
            mod tests {}
            "#;
            const EXAMPLE: &str = "\"quoted\"
            #[cfg(all(test, unix))]
            mod tests {}
            ";
        "##};
        assert_production_prefix(source);
    }

    #[test]
    fn test_lowering_sources_sha256_module_markers_in_comments() {
        let source = indoc! {r#"
            // A quote " or /* in a line comment has no effect.
            /* Example with a nested /* comment */
            #[cfg(test)]
            mod tests {}
            */
        "#};
        assert_production_prefix(source);
    }

    #[test]
    fn test_lowering_sources_sha256_line_endings() {
        // Normalization crosses block boundaries and preserves the lone carriage return before `z`.
        let windows =
            format!("\r\n{}\r\n\r\n{}\rz\r\n#[cfg(test)]\r\nmod tests {{}}\r\n", "x".repeat(95), "y".repeat(95));
        let unix = format!("\n{}\n\n{}\rz\n", "x".repeat(95), "y".repeat(95));
        let expected = b"ea59ac35d6bd613b3f5ac53dcdf1ae25061bb16fc30adbdc07b5430a64127ad0";
        assert_eq!(&lowering_sources_sha256(&[&windows]), expected);
        assert_eq!(&lowering_sources_sha256(&[&unix]), expected);
    }

    #[test]
    fn test_lowering_sources_sha256_padding() {
        // The eight length bytes count toward the 56-byte padding threshold and the 64-byte block size.
        for (length, expected) in [
            (47, "ddc4cb8e0995775ffec5d70413cc7c93ef28dc8a3838a35e0865d7e672c33164"),
            (48, "4be86d9a7232f339aae69888684d179ecfeac254fdd648dc7b50bfc9cde49b60"),
            (49, "35c25dba6c4681dbf9d07c817bc1a08a6b99fdc16f0da891c1dfd225ca8c8711"),
            (55, "047bb419bcb6eaf5e486a770173b6c24dc20e528ae6226a390c474546e36a268"),
            (56, "78e11653a609385c6ece8af1dfc47d153465d38198041479cc0fd8400e554195"),
            (57, "c5645f957c505caee5efe43bc3097fdb90b0e2ed082fa6f93dec15c0c18fc624"),
            (64, "2cff2fae54d5818b273a284f6d3e553b27ef73bccdac4ca997fa57912f0dd7eb"),
            (200, "bf51549bbb8ae92524e5b8a28fd5da1b289868a2849c1c6c1ff0c87408cfdb1b"),
        ] {
            let digest = lowering_sources_sha256(&[&"a".repeat(length)]);
            assert_eq!(str::from_utf8(&digest).unwrap(), expected);
        }
    }
}
