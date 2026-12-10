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

/// Computes the 64-byte lowercase hexadecimal SHA-256 digest of a compiler adapter's ordered Rust `sources` at compile
/// time.
///
/// Each entry is normalized to LF line endings, truncated immediately before its first inline `#[cfg(test)]` or
/// `#[cfg(all(test, unix))]` module attribute, and preceded by its normalized 64-bit little-endian byte length.
/// Evaluating this function in a `const` initializer over `include_str!(...)` inputs tracks file dependencies in
/// `rustc` without a build script, embeds only the 64-byte digest in `.rodata`, and avoids invalidating persisted
/// ahead-of-time bundles or tuning records on unit-test or line-ending changes.
pub const fn lowering_sources_sha256(sources: &[&str]) -> [u8; 64] {
    /// Streaming compile-time SHA-256 state.
    struct Sha256State {
        state: [u32; 8],
        buffer: [u8; 64],
        buffer_len: usize,
        total_bytes: u64,
    }

    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
        0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
        0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
        0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    const fn compress(mut state: [u32; 8], block: &[u8], offset: usize) -> [u32; 8] {
        // Rotates a 32-bit word right without calling `u32::rotate_right` in CTFE.
        macro_rules! rotr {
            ($value:expr, $shift:expr) => {
                ($value >> $shift) | ($value << (32 - $shift))
            };
        }
        // Decodes one big-endian 32-bit word from `block` at `offset`.
        macro_rules! word {
            ($slot:expr) => {{
                let base = offset + ($slot) * 4;
                ((block[base] as u32) << 24)
                    | ((block[base + 1] as u32) << 16)
                    | ((block[base + 2] as u32) << 8)
                    | (block[base + 3] as u32)
            }};
        }
        // Expands one SHA-256 message-schedule word in `words`.
        macro_rules! extend {
            ($words:ident, $index:expr) => {{
                let w15 = $words[$index - 15];
                let w2 = $words[$index - 2];
                let s0 = rotr!(w15, 7) ^ rotr!(w15, 18) ^ (w15 >> 3);
                let s1 = rotr!(w2, 17) ^ rotr!(w2, 19) ^ (w2 >> 10);
                $words[$index] =
                    ($words[$index - 16] as u64 + s0 as u64 + $words[$index - 7] as u64 + s1 as u64) as u32;
            }};
        }
        // Executes one SHA-256 compression round in place over rotated state registers.
        macro_rules! round {
            ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $words:ident, $index:expr) => {{
                let s1 = rotr!($e, 6) ^ rotr!($e, 11) ^ rotr!($e, 25);
                let ch = ($e & $f) ^ ((!$e) & $g);
                let temp1 = $h as u64 + s1 as u64 + ch as u64 + K[$index] as u64 + $words[$index] as u64;
                let s0 = rotr!($a, 2) ^ rotr!($a, 13) ^ rotr!($a, 22);
                let maj = ($a & $b) ^ ($a & $c) ^ ($b & $c);
                $d = ($d as u64 + temp1) as u32;
                $h = (temp1 + s0 as u64 + maj as u64) as u32;
            }};
        }

        let mut words = [0u32; 64];
        words[0] = word!(0);
        words[1] = word!(1);
        words[2] = word!(2);
        words[3] = word!(3);
        words[4] = word!(4);
        words[5] = word!(5);
        words[6] = word!(6);
        words[7] = word!(7);
        words[8] = word!(8);
        words[9] = word!(9);
        words[10] = word!(10);
        words[11] = word!(11);
        words[12] = word!(12);
        words[13] = word!(13);
        words[14] = word!(14);
        words[15] = word!(15);

        let mut index = 16;
        while index < 64 {
            extend!(words, index);
            extend!(words, index + 1);
            extend!(words, index + 2);
            extend!(words, index + 3);
            extend!(words, index + 4);
            extend!(words, index + 5);
            extend!(words, index + 6);
            extend!(words, index + 7);
            index += 8;
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        index = 0;
        while index < 64 {
            round!(a, b, c, d, e, f, g, h, words, index);
            round!(h, a, b, c, d, e, f, g, words, index + 1);
            round!(g, h, a, b, c, d, e, f, words, index + 2);
            round!(f, g, h, a, b, c, d, e, words, index + 3);
            round!(e, f, g, h, a, b, c, d, words, index + 4);
            round!(d, e, f, g, h, a, b, c, words, index + 5);
            round!(c, d, e, f, g, h, a, b, words, index + 6);
            round!(b, c, d, e, f, g, h, a, words, index + 7);
            index += 8;
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
        state
    }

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

    const fn push_byte(mut hasher: Sha256State, byte: u8) -> Sha256State {
        hasher.buffer[hasher.buffer_len] = byte;
        hasher.buffer_len += 1;
        hasher.total_bytes += 1;
        if hasher.buffer_len == 64 {
            hasher.state = compress(hasher.state, &hasher.buffer, 0);
            hasher.buffer_len = 0;
        }
        hasher
    }

    const fn push_slice(mut hasher: Sha256State, bytes: &[u8], limit: usize) -> Sha256State {
        let mut offset = 0;
        if hasher.buffer_len > 0 {
            while offset < limit && hasher.buffer_len < 64 {
                hasher.buffer[hasher.buffer_len] = bytes[offset];
                hasher.buffer_len += 1;
                offset += 1;
            }
            if hasher.buffer_len == 64 {
                hasher.state = compress(hasher.state, &hasher.buffer, 0);
                hasher.buffer_len = 0;
            }
        }
        while offset + 64 <= limit {
            hasher.state = compress(hasher.state, bytes, offset);
            offset += 64;
        }
        while offset < limit {
            hasher.buffer[hasher.buffer_len] = bytes[offset];
            hasher.buffer_len += 1;
            offset += 1;
        }
        hasher.total_bytes += limit as u64;
        hasher
    }

    let mut hasher = Sha256State {
        state: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19],
        buffer: [0u8; 64],
        buffer_len: 0,
        total_bytes: 0,
    };

    let mut source_index = 0;
    while source_index < sources.len() {
        let bytes = sources[source_index].as_bytes();
        let mut end = bytes.len();
        let mut crlf_count = 0usize;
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
            let lf = word ^ 0x0a0a_0a0a_0a0a_0a0a;
            let cr = word ^ 0x0d0d_0d0d_0d0d_0d0d;
            let has_lf_or_cr = ((lf.wrapping_sub(0x0101_0101_0101_0101) & !lf)
                | (cr.wrapping_sub(0x0101_0101_0101_0101) & !cr))
                & 0x8080_8080_8080_8080
                != 0;
            if !has_lf_or_cr {
                index += 8;
                continue;
            }
            let stop = index + 8;
            while index < stop {
                if bytes[index] == b'\r' && index + 1 < bytes.len() && bytes[index + 1] == b'\n' {
                    crlf_count += 1;
                }
                if bytes[index] == b'\n'
                    && (starts_with(bytes, index + 1, b"#[cfg(test)]\n")
                        || starts_with(bytes, index + 1, b"#[cfg(test)]\r\n")
                        || starts_with(bytes, index + 1, b"#[cfg(all(test, unix))]\n")
                        || starts_with(bytes, index + 1, b"#[cfg(all(test, unix))]\r\n"))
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
                && (starts_with(bytes, index + 1, b"#[cfg(test)]\n")
                    || starts_with(bytes, index + 1, b"#[cfg(test)]\r\n")
                    || starts_with(bytes, index + 1, b"#[cfg(all(test, unix))]\n")
                    || starts_with(bytes, index + 1, b"#[cfg(all(test, unix))]\r\n"))
            {
                end = index + 1;
                break;
            }
            index += 1;
        }

        let normalized_len = (end - crlf_count) as u64;
        let length_bytes = normalized_len.to_le_bytes();
        hasher = push_slice(hasher, &length_bytes, 8);
        if crlf_count == 0 {
            hasher = push_slice(hasher, bytes, end);
        } else {
            let mut pos = 0;
            while pos < end {
                if bytes[pos] == b'\r' && pos + 1 < end && bytes[pos + 1] == b'\n' {
                    pos += 1;
                    continue;
                }
                hasher = push_byte(hasher, bytes[pos]);
                pos += 1;
            }
        }
        source_index += 1;
    }

    let bit_length = hasher.total_bytes * 8;
    hasher.buffer[hasher.buffer_len] = 0x80;
    hasher.buffer_len += 1;
    if hasher.buffer_len > 56 {
        while hasher.buffer_len < 64 {
            hasher.buffer[hasher.buffer_len] = 0;
            hasher.buffer_len += 1;
        }
        hasher.state = compress(hasher.state, &hasher.buffer, 0);
        hasher.buffer_len = 0;
    }
    while hasher.buffer_len < 56 {
        hasher.buffer[hasher.buffer_len] = 0;
        hasher.buffer_len += 1;
    }
    let bit_bytes = bit_length.to_be_bytes();
    let mut index = 0;
    while index < 8 {
        hasher.buffer[56 + index] = bit_bytes[index];
        index += 1;
    }
    hasher.state = compress(hasher.state, &hasher.buffer, 0);

    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = [0u8; 64];
    let mut word_index = 0;
    while word_index < 8 {
        let word_bytes = hasher.state[word_index].to_be_bytes();
        let mut byte_index = 0;
        while byte_index < 4 {
            let byte = word_bytes[byte_index];
            let slot = (word_index * 4 + byte_index) * 2;
            output[slot] = HEX[(byte >> 4) as usize];
            output[slot + 1] = HEX[(byte & 0x0f) as usize];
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

    #[test]
    fn test_lowering_sources_sha256() {
        const DIGEST: [u8; 64] = lowering_sources_sha256(&["fn alpha() {}\n#[cfg(test)]\nmod tests {}\n", "beta"]);
        const CRLF_AND_DIFF_TESTS: [u8; 64] = lowering_sources_sha256(&[
            "fn alpha() {}\r\n#[cfg(test)]\r\nmod tests { #[test] fn changed() {} }\r\n",
            "beta",
        ]);
        const UNIX_TEST_MARKER: [u8; 64] =
            lowering_sources_sha256(&["fn alpha() {}\n#[cfg(all(test, unix))]\nmod tests {}\n", "beta"]);
        assert_eq!(DIGEST, CRLF_AND_DIFF_TESTS);
        assert_eq!(DIGEST, UNIX_TEST_MARKER);
        assert!(std::str::from_utf8(&DIGEST).unwrap().bytes().all(|byte| byte.is_ascii_hexdigit()));
        assert_ne!(DIGEST, lowering_sources_sha256(&["beta", "fn alpha() {}\n"]));
        assert_ne!(lowering_sources_sha256(&["ab", "cd"]), lowering_sources_sha256(&["a", "bcd"]),);

        // Multi-block input (>128 bytes) exercises multi-chunk compression and 56-byte padding boundary handling.
        let long = "x".repeat(200);
        let first = lowering_sources_sha256(&[long.as_str()]);
        let second = lowering_sources_sha256(&[&format!("{long}\n#[cfg(test)]\nmod ignored {{}}\n")]);
        assert_ne!(first, second);
        let with_newline = lowering_sources_sha256(&[&format!("{long}\n")]);
        assert_eq!(with_newline, second);
    }
}
