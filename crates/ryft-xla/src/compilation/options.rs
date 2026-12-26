use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use prost::Message;
use sha2::{Digest, Sha256};

use ryft_core::{Device, DeviceMesh, DotInputPrecision, Parameterized, Sharding};
use ryft_pjrt::extensions::profiler::FeedbackDirectedProfile as PjrtFeedbackDirectedProfile;
use ryft_pjrt::protos::{
    AutoTuneReferenceKey, AutoTuneResultKey, CompilationOptions as PjrtCompilationOptions, ComputationDeviceAssignment,
    DebugOptions, DeviceAssignment, ExecutableCompilationOptions, OptionOverride, OptionValue, XSpace,
};
use ryft_pjrt::{Client, Error as PjrtError, Program};

use crate::{Error, KernelCompilerBinding, ProfileGuidedOptimizationOptions, RaggedDotLoweringStrategy};

/// Names of the XLA flags, without their leading `--`, that persistent compilation keys exclude both from the
/// environment option overrides of the compilation options and from `XLA_FLAGS`. They only write diagnostics, name
/// local paths, or set the device count of the host platform, which the device mesh of a program already covers,
/// so they do not change generated code.
pub(crate) const PERSISTENT_KEY_EXCLUDED_XLA_FLAGS: [&str; 24] = [
    "xla_dump_compress_protos",
    "xla_dump_module_metadata",
    "xla_dump_max_hlo_modules",
    "xla_dump_include_timestamp",
    "xla_dump_hlo_pass_re",
    "xla_dump_hlo_module_re",
    "xla_dump_hlo_snapshots",
    "xla_dump_fusion_visualization",
    "xla_dump_hlo_as_url",
    "xla_dump_hlo_as_proto",
    "xla_dump_hlo_as_text",
    "xla_dump_hlo_as_long_text",
    "xla_dump_hlo_as_html",
    "xla_dump_hlo_as_dot",
    "xla_dump_to",
    "xla_force_host_platform_device_count",
    "xla_dump_disable_metadata",
    "xla_dump_hlo_pipeline_re",
    "xla_tpu_sdc_checker_streamz_metric",
    "xla_tpu_sdc_checker_enable_sdc_event_callbacks",
    "xla_tpu_sdc_checker_enable_coresweep_ng_callbacks",
    "xla_tpu_sdc_checker_no_logging_if_callbacks_are_present",
    "xla_gpu_cuda_data_dir",
    "xla_gpu_experimental_autotune_cache_mode",
];

/// Opaque XLA feedback-directed optimization profile used for profile-guided latency estimation. XLA defines the binary
/// payload consumed by [`ExecutableCompilationOptions::fdo_profile`], and Ryft intentionally does not reinterpret it.
/// Profiles are specific to the compiler and the program. Supplying one changes exact, persistent, and distributed
/// compilation identity because its bytes are encoded in the canonical compilation options.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FeedbackDirectedProfile {
    /// Opaque compiler profile payload passed to XLA.
    bytes: Arc<[u8]>,

    /// XLA profile format version associated with the payload.
    version: i64,
}

impl FeedbackDirectedProfile {
    /// Creates a [`FeedbackDirectedProfile`] with XLA profile version `0`.
    #[inline]
    pub fn new(bytes: impl Into<Vec<u8>>) -> Self {
        Self { bytes: bytes.into().into(), version: 0 }
    }

    /// Loads a serialized [`FeedbackDirectedProfile`] from the provided [`Path`]. Saved `.pb` files hold raw XLA
    /// `ProfiledInstructionsProto` bytes without framing, so the loaded profile has [`Self::version`] `0` until
    /// [`Self::with_version`] is called.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, Error> {
        Ok(Self::new(std::fs::read(path)?))
    }

    /// Converts an XProf [`XSpace`] trace into a [`FeedbackDirectedProfile`] with [`Self::version`] `0`.
    ///
    /// # Errors
    ///
    /// Returns an error if OpenXLA cannot convert `x_space` or if `x_space` contains no measured instruction costs.
    pub fn from_x_space(x_space: &XSpace) -> Result<Self, Error> {
        let profile = PjrtFeedbackDirectedProfile::from_x_space(x_space)?;
        if profile.bytes().is_empty() {
            return Err(PjrtError::invalid_argument("profiler trace contains no instruction costs").into());
        }
        Ok(Self::new(profile.bytes().to_vec()))
    }

    /// Aggregates per-instruction costs across `profiles` at the `percentile`-th percentile (i.e., `0..=100`),
    /// returning a [`FeedbackDirectedProfile`] with [`Self::version`] `0`.
    ///
    /// # Errors
    ///
    /// Returns an error if `profiles` is empty, `percentile` exceeds `100`, or any profile payload cannot be parsed by
    /// OpenXLA.
    pub fn aggregate(profiles: &[Self], percentile: u8) -> Result<Self, Error> {
        let pjrt_profiles = profiles
            .iter()
            .map(|profile| PjrtFeedbackDirectedProfile::from_bytes(profile.bytes()))
            .collect::<Vec<_>>();
        let aggregated = PjrtFeedbackDirectedProfile::aggregated(pjrt_profiles.as_slice(), percentile)?;
        Ok(Self::new(aggregated.bytes().to_vec()))
    }

    /// Sets the XLA compilation profile version associated with this [`FeedbackDirectedProfile`].
    pub fn with_version(mut self, version: i64) -> Self {
        self.version = version;
        self
    }

    /// Returns the opaque profile bytes passed to XLA.
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the XLA compilation profile version.
    #[inline]
    pub fn version(&self) -> i64 {
        self.version
    }

    /// Returns a stable SHA-256 digest suitable for diagnostics and provenance.
    #[inline]
    pub fn digest(&self) -> [u8; 32] {
        Sha256::digest(self.bytes()).into()
    }

    /// Writes the raw opaque profile bytes to `path` without version framing (use [`Self::with_version`] after
    /// [`Self::from_file`] when restoring a non-zero version).
    pub fn write_to_file(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        std::fs::write(path, self.bytes())?;
        Ok(())
    }
}

/// Rule that groups the extents of one input axis into buckets. Every extent of a bucket shares one compiled
/// specialization, which is compiled for the largest extent of the bucket, so an input below that bound is padded to
/// it at each call. Refer to [`InputExtentBucketing`] for the axes that a rule applies to and for the extent that the
/// function sees.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ExtentBucketing {
    /// Rounds each extent up to the next power of two, which keeps padding below two times the extent while retaining
    /// only logarithmically many compiled specializations.
    PowerOfTwo,

    /// Rounds each extent up to the next multiple of the given number.
    MultipleOf(NonZeroUsize),

    /// Rounds each extent up to the smallest of the given boundaries that is at least as large (e.g., the boundaries
    /// `[128, 512]` hold the extents up to `128` in one bucket and those from `129` to `512` in another). The order of
    /// the boundaries does not matter, and an extent above all of them has no bucket.
    Boundaries(Arc<[usize]>),
}

impl ExtentBucketing {
    /// Returns the largest extent of the bucket that holds `extent`, or [`None`] when no bucket holds it, which is the
    /// case for an extent above every boundary and for one whose bucket overflows.
    pub fn bound(&self, extent: usize) -> Option<usize> {
        match self {
            Self::PowerOfTwo => extent.checked_next_power_of_two(),
            Self::MultipleOf(multiple) => extent.div_ceil(multiple.get()).checked_mul(multiple.get()),
            Self::Boundaries(boundaries) => boundaries.iter().copied().filter(|boundary| *boundary >= extent).min(),
        }
    }
}

/// Policy on the host for grouping concrete input extents into bounded specializations of retained Just-In-Time (JIT)
/// compilation dispatchers. It selects the input axes that are bucketed and the [`ExtentBucketing`] rule of each.
/// An axis that it does not select keeps its exact extent, so calls that differ in it compile separately and none
/// of them pads it.
///
/// An axis is named by the index of its flat public input and by its position in the shape of that input. For example,
/// the following buckets the batch axis that two inputs share by powers of two and the sequence axis of the first one
/// by explicit boundaries, and leaves every other axis exact:
///
/// ```rust
/// # use ryft_xla::{ExtentBucketing, InputExtentBucketing};
/// let bucketing = InputExtentBucketing::new()
///     .with_axes([(0, 0), (1, 0)], ExtentBucketing::PowerOfTwo)
///     .with_axes([(0, 1)], ExtentBucketing::Boundaries([128, 512, 2048].into()));
/// ```
///
/// A bucketed axis is dynamic by default, so the function sees the extent of each call and its results do not
/// depend on the padding. Dynamic shapes are limited to one device and cannot reach portable kernels. Use
/// [`Self::with_static_shapes`] to compile each bucket for static shapes instead.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct InputExtentBucketing {
    /// Rule of every static axis that [`Self::dimensions`] does not name, or [`None`] to leave those axes exact.
    default: Option<ExtentBucketing>,

    /// Bucketed dimensions, each as the axes that carry it and its rule.
    dimensions: Vec<(Vec<(usize, usize)>, ExtentBucketing)>,

    /// Whether the bucketed axes are static at the bounds of their buckets. Refer to [`Self::with_static_shapes`].
    static_shapes: bool,
}

impl InputExtentBucketing {
    /// Creates a policy that buckets no axis until [`Self::with_axes`] selects one.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a policy that buckets every static axis of every input with `bucketing`. Each axis is bucketed on its
    /// own, so a function that needs two of them to have the same extent (e.g., to add two inputs) must select them
    /// together using [`Self::with_axes`].
    #[inline]
    pub fn every_axis(bucketing: ExtentBucketing) -> Self {
        Self { default: Some(bucketing), ..Self::default() }
    }

    /// Buckets `axes` with `bucketing` as one dimension. Each axis is the pair of the index of its flat public input
    /// and its position in the shape of that input. The axes must have the same extent at each call, and their
    /// specializations share one dimension variable, so the function can rely on them being equal. An axis must be
    /// static at the call and can belong to only one dimension.
    pub fn with_axes<A: IntoIterator<Item = (usize, usize)>>(mut self, axes: A, bucketing: ExtentBucketing) -> Self {
        self.dimensions.push((axes.into_iter().collect(), bucketing));
        self
    }

    /// Compiles every bucket for static shapes with the extents at its bounds. Bucketing then supports meshes with
    /// several devices and functions that call portable kernels, neither of which supports dynamic shapes.
    ///
    /// The function sees the extent at the bound in place of the extent of the call, and the shapes of its outputs
    /// follow from it. An input below its bound is padded with zeros after its last element along each bucketed axis.
    /// If the padding can change a result (e.g., a mean), pass a mask or the original extent as another input.
    ///
    /// Padding applies to the global array. Along an axis that is split over devices, it therefore moves elements
    /// between them, and every bound must be a multiple of the number of parts. Use separate axes for the devices and
    /// for the elements that each of them holds to keep every element on its device.
    pub fn with_static_shapes(mut self) -> Self {
        self.static_shapes = true;
        self
    }

    /// Returns the rule of every static axis that no dimension names, or [`None`] when those axes stay exact.
    #[inline]
    pub fn default_bucketing(&self) -> Option<&ExtentBucketing> {
        self.default.as_ref()
    }

    /// Returns the bucketed dimensions, each as the axes that carry it and its rule.
    #[inline]
    pub fn dimensions(&self) -> &[(Vec<(usize, usize)>, ExtentBucketing)] {
        &self.dimensions
    }

    /// Returns whether every bucket is compiled for static shapes. Refer to [`Self::with_static_shapes`].
    #[inline]
    pub fn has_static_shapes(&self) -> bool {
        self.static_shapes
    }
}

/// Value together with its canonical encoding, by which it is compared and hashed. The Protobuf messages that
/// [`SessionCompilationOptions`] holds (i.e., PJRT [`PjrtCompilationOptions`] and [`OptionOverride`]s) contain maps
/// and floating-point values, and so they implement neither [`Eq`] nor [`Hash`], which [`SessionCompilationOptions`]
/// and [`CompilationOptions`] need for their dispatch and cache identity. The equality that Prost derives for them
/// also compares floating-point values numerically, which is not the identity of a compilation. Two values are
/// therefore equal here exactly when their canonical encodings are the same bytes. The encoding is computed when the
/// value is created or changed, and not when it is compared or hashed, because [`CompilationOptions`] are compared and
/// hashed on every dispatch of a retained function.
#[derive(Clone, Debug)]
struct Canonical<T> {
    /// Value that this canonical form identifies.
    value: T,

    /// Canonical encoding of [`Self::value`], which determines equality and hashing.
    canonical_bytes: Arc<[u8]>,
}

impl Canonical<PjrtCompilationOptions> {
    /// Creates the canonical form of `options`, whose encoding is that of
    /// [`PjrtCompilationOptionsExtension::encode_canonical`].
    #[inline]
    fn new(options: PjrtCompilationOptions) -> Self {
        let canonical_bytes = options.encode_canonical().into();
        Self { value: options, canonical_bytes }
    }
}

impl Canonical<BTreeMap<String, OptionOverride>> {
    /// Sets the compiler option override `name` to `option`, in place of any override that these overrides held for
    /// that name. The encoding lists the overrides in name order, each as its name and its Protobuf encoding, both
    /// delimited by their lengths.
    fn insert(&mut self, name: String, option: OptionOverride) {
        self.value.insert(name, option);
        self.recompute_canonical_bytes();
    }

    /// Layers all overrides of `other` onto `self`, replacing any override with the same name.
    fn extend(&mut self, other: &Self) {
        if other.value.is_empty() {
            return;
        }

        for (name, option) in &other.value {
            self.value.insert(name.clone(), option.clone());
        }

        self.recompute_canonical_bytes();
    }

    /// Recomputes [`Self::canonical_bytes`] from [`Self::value`].
    fn recompute_canonical_bytes(&mut self) {
        let mut canonical_bytes = Vec::new();
        for (name, option) in &self.value {
            let option = option.encode_to_vec();
            canonical_bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
            canonical_bytes.extend_from_slice(name.as_bytes());
            canonical_bytes.extend_from_slice(&(option.len() as u64).to_le_bytes());
            canonical_bytes.extend_from_slice(option.as_slice());
        }
        self.canonical_bytes = canonical_bytes.into();
    }
}

impl Default for Canonical<BTreeMap<String, OptionOverride>> {
    /// Returns the canonical form of no compiler option overrides, whose encoding is empty.
    #[inline]
    fn default() -> Self {
        Self { value: BTreeMap::new(), canonical_bytes: Arc::from(Vec::new()) }
    }
}

impl<T> PartialEq for Canonical<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.canonical_bytes == other.canonical_bytes
    }
}

impl<T> Eq for Canonical<T> {}

impl<T> Hash for Canonical<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.canonical_bytes.hash(state);
    }
}

/// Program-independent compiler and lowering options that apply across compilations of a [`Session`](crate::Session)
/// and that individual compilations can override through [`CompilationOptions`]. A session stores its defaults through
/// [`SessionBuilder::compilation_options`](crate::SessionBuilder::compilation_options) and exposes them through
/// [`Session::compilation_options`](crate::Session::compilation_options). Every compilation of the session (i.e.,
/// compiled functions, eager operations, and loaded exported functions) starts from these settings unless
/// [`CompilationOptions`] override them for one compilation. Settings that affect lowering or compilation
/// participate in its cache identity.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct SessionCompilationOptions {
    /// Optional PJRT [`PjrtCompilationOptions`] template that compilations start from.
    pjrt_compilation_options: Option<Canonical<PjrtCompilationOptions>>,

    /// Per-option overrides that compilations add to the environment option overrides of their PJRT compilation
    /// options, by option name. Refer to [`Self::with_pjrt_compilation_option_override`] for more information.
    pjrt_compilation_option_overrides: Canonical<BTreeMap<String, OptionOverride>>,

    /// Explicit compiler and custom call adapter used to select retained portable kernel calls.
    kernel_compiler_binding: Option<KernelCompilerBinding>,

    /// Default input precision for `F32` dots, or `None` to inherit the session setting.
    default_f32_dot_precision: Option<DotInputPrecision>,

    /// Backend representation used to lower ragged dots, or [`None`] to fall back to the session setting (which
    /// defaults to [`RaggedDotLoweringStrategy::Decomposition`]).
    ragged_dot_lowering_strategy: Option<RaggedDotLoweringStrategy>,
}

impl SessionCompilationOptions {
    /// Creates empty [`SessionCompilationOptions`] with no compiler or lowering overrides.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Supplies the PJRT [`PjrtCompilationOptions`] template that compilations start from. When set on a
    /// [`Session`](crate::Session), every compilation starts from this template unless its [`CompilationOptions`]
    /// supply their own. When set on [`CompilationOptions`], this replaces the session's PJRT template and PJRT
    /// compilation option overrides as a whole rather than merging with them. Lowering still overlays the settings
    /// that it derives for each program (i.e., the replica and partition counts, the partitioner selection, the
    /// assignment of the program to the devices of its mesh, and the profile of
    /// [`CompilationOptions::with_feedback_directed_profile`]). On a session, use this function for settings that hold
    /// across programs (e.g., input precisions and environment option overrides) rather than settings of one specific
    /// program signature (e.g., argument layouts). Two [`SessionCompilationOptions`] are equal only if their PJRT
    /// compilation options have the same canonical encoding.
    pub fn with_pjrt_compilation_options(mut self, compilation_options: PjrtCompilationOptions) -> Self {
        self.pjrt_compilation_options = Some(Canonical::new(compilation_options));
        self
    }

    /// Returns a copy of these options without [`Self::pjrt_compilation_options`], for derived functions (e.g.,
    /// gradients or JVPs) whose signatures differ from the primal function and therefore cannot inherit signature-bound
    /// PJRT fields such as argument layouts.
    #[inline]
    pub fn without_pjrt_compilation_options(&self) -> Self {
        Self {
            pjrt_compilation_options: None,
            pjrt_compilation_option_overrides: self.pjrt_compilation_option_overrides.clone(),
            kernel_compiler_binding: self.kernel_compiler_binding.clone(),
            default_f32_dot_precision: self.default_f32_dot_precision,
            ragged_dot_lowering_strategy: self.ragged_dot_lowering_strategy,
        }
    }

    /// Adds an override of the PJRT compiler option `name` (e.g., the XLA debug option `xla_cpu_enable_fast_math`)
    /// with `value` to the environment option overrides of the PJRT compilation options. Unlike
    /// [`Self::with_pjrt_compilation_options`], this keeps the rest of the options that a compilation starts from,
    /// and an override replaces an override of the same name that those options hold. A later call for the same
    /// name replaces the value of the earlier one. The overrides are part of every cache key of the compilation.
    pub fn with_pjrt_compilation_option_override(mut self, name: impl Into<String>, value: OptionValue) -> Self {
        self.pjrt_compilation_option_overrides.insert(name.into(), OptionOverride { value: Some(value) });
        self
    }

    /// Selects one immutable compiler and custom call adapter for portable kernel calls.
    pub fn with_kernel_compiler_binding(mut self, binding: KernelCompilerBinding) -> Self {
        self.kernel_compiler_binding = Some(binding);
        self
    }

    /// Requests `precision` for both inputs of [dots](ryft_core::DotOperation) when both have type `F32` and default
    /// precision. An explicit algorithm or a non-default precision on either input takes precedence. The setting also
    /// applies to [ragged dots](ryft_core::RaggedDotOperation) with two `F32` inputs, which carry no precision of their
    /// own. A session without this setting uses [`DotInputPrecision::Default`].
    ///
    /// Set this to [`DotInputPrecision::Highest`] when comparing an ordinary reference with a kernel that requires full
    /// `F32` products. A separately compiled kernel keeps its own `dot` precision. Matching input precision alone
    /// does not fix the order in which a backend sums products.
    pub fn with_default_f32_dot_precision(mut self, precision: DotInputPrecision) -> Self {
        self.default_f32_dot_precision = Some(precision);
        self
    }

    /// Selects the backend representation used to lower ragged dots. When unset, a per-compilation override inherits
    /// the session's setting, and a session without one defaults to [`RaggedDotLoweringStrategy::Decomposition`].
    pub fn with_ragged_dot_lowering_strategy(mut self, strategy: RaggedDotLoweringStrategy) -> Self {
        self.ragged_dot_lowering_strategy = Some(strategy);
        self
    }

    /// Returns the optional PJRT [`PjrtCompilationOptions`] template.
    #[inline]
    pub fn pjrt_compilation_options(&self) -> Option<&PjrtCompilationOptions> {
        self.pjrt_compilation_options.as_ref().map(|compilation_options| &compilation_options.value)
    }

    /// Returns the PJRT compilation option overrides of [`Self::with_pjrt_compilation_option_override`] in name order.
    #[inline]
    pub fn pjrt_compilation_option_overrides(&self) -> impl Iterator<Item = (&str, &OptionValue)> {
        self.pjrt_compilation_option_overrides
            .value
            .iter()
            .filter_map(|(name, option)| option.value.as_ref().map(|value| (name.as_str(), value)))
    }

    /// Returns the PJRT [`PjrtCompilationOptions`] represented by `self` with
    /// [`Self::pjrt_compilation_option_overrides`] applied, formed by taking [`Self::pjrt_compilation_options`]
    /// (or [`PjrtCompilationOptions::default`] if unset) and layering [`Self::pjrt_compilation_option_overrides`]
    /// into its environment option overrides.
    pub fn pjrt_compilation_options_with_overrides(&self) -> PjrtCompilationOptions {
        let mut options = self.pjrt_compilation_options().cloned().unwrap_or_default();
        options.environment_option_overrides.extend(
            self.pjrt_compilation_option_overrides()
                .map(|(name, value)| (name.to_string(), OptionOverride { value: Some(value.clone()) })),
        );
        options
    }

    /// Returns the explicit compiler and custom call adapter used to select retained portable kernel calls.
    #[inline]
    pub fn kernel_compiler_binding(&self) -> Option<&KernelCompilerBinding> {
        self.kernel_compiler_binding.as_ref()
    }

    /// Returns the requested default precision of `F32` dots, or [`None`] when unset.
    #[inline]
    pub fn default_f32_dot_precision(&self) -> Option<DotInputPrecision> {
        self.default_f32_dot_precision
    }

    /// Returns the explicit backend representation used to lower ragged dots, or [`None`] when unset.
    #[inline]
    pub fn ragged_dot_lowering_strategy(&self) -> Option<RaggedDotLoweringStrategy> {
        self.ragged_dot_lowering_strategy
    }

    /// Returns new [`SessionCompilationOptions`] formed by layering `overrides` over `self`. If `overrides` supplies
    /// [`Self::pjrt_compilation_options`], it replaces both `self`'s PJRT compilation options template and `self`'s
    /// PJRT compilation option overrides, and only `overrides`'s own overrides apply on top of it. Otherwise, `self`'s
    /// PJRT compilation options template is kept and `overrides`'s PJRT compilation option overrides are layered onto
    /// `self`'s, winning on name collisions. [`Self::kernel_compiler_binding`], [`Self::default_f32_dot_precision`] and
    /// [`Self::ragged_dot_lowering_strategy`] take the value from `overrides` when present and fall back to `self`
    /// otherwise.
    pub fn merge(&self, overrides: &Self) -> Self {
        let (pjrt_compilation_options, pjrt_compilation_option_overrides) = match &overrides.pjrt_compilation_options {
            Some(compilation_options) => {
                (Some(compilation_options.clone()), overrides.pjrt_compilation_option_overrides.clone())
            }
            None => {
                let mut compilation_option_overrides = self.pjrt_compilation_option_overrides.clone();
                compilation_option_overrides.extend(&overrides.pjrt_compilation_option_overrides);
                (self.pjrt_compilation_options.clone(), compilation_option_overrides)
            }
        };
        Self {
            pjrt_compilation_options,
            pjrt_compilation_option_overrides,
            kernel_compiler_binding: overrides
                .kernel_compiler_binding
                .clone()
                .or_else(|| self.kernel_compiler_binding.clone()),
            default_f32_dot_precision: overrides.default_f32_dot_precision.or(self.default_f32_dot_precision),
            ragged_dot_lowering_strategy: overrides.ragged_dot_lowering_strategy.or(self.ragged_dot_lowering_strategy),
        }
    }
}

/// Backend options of one compilation for the [`CompilationDomain`](ryft_core::CompilationDomain) implementation on
/// [`Session`](crate::Session). Carries the device mesh, optional sharding overrides for inputs and outputs, optional
/// donation flags for each input, policies of retained dispatch, and per-compilation [`SessionCompilationOptions`]
/// overrides. The embedded [`SessionCompilationOptions`] supplement or replace the session defaults exposed through
/// [`Session::compilation_options`](crate::Session::compilation_options). Settings that affect compilation participate
/// in its cache identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompilationOptions {
    /// Concrete device mesh the compiled program runs against.
    mesh: DeviceMesh,

    /// Optional override for the shardings of the inputs. An override may place an input over auto mesh axes, which
    /// the staged input type does not record. The type carries the override without its auto mesh axes, and the
    /// executable input is placed as the override requests.
    input_shardings: Option<Vec<Sharding>>,

    /// Optional override for the shardings of the outputs. Like [`Self::input_shardings`], an override may place an
    /// output over auto mesh axes, which only its runtime placement records.
    output_shardings: Option<Vec<Sharding>>,

    /// Whether the compiler chooses the layout of each flat public input, or empty for no requests.
    automatic_input_layouts: Vec<bool>,

    /// Whether the compiler chooses the layout of each flat public output, or empty for no requests.
    automatic_output_layouts: Vec<bool>,

    /// Runtime placements of the flat public inputs of one executable specialization, which retained dispatch derives
    /// from the concrete input arrays. They place the executable input of each input without an override over the auto
    /// mesh axes that input types never record, like JAX compiles for the shardings of committed input arrays. Entries
    /// of inputs that are not arrays are [`None`].
    input_placements: Option<Arc<[Option<Sharding>]>>,

    /// Runtime placements of the captured arrays of a staged program, which lowering derives from its capture table,
    /// with the same role as [`Self::input_placements`] for the leading capture inputs.
    capture_placements: Option<Arc<[Option<Sharding>]>>,

    /// Flat public inputs that the program never reads (refer to [`Self::with_unread_inputs`]), one flag for each
    /// public input, or [`None`] when it reads all of them.
    unread_inputs: Option<Arc<[bool]>>,

    /// Optional flat donation flags, one for each input. `None` donates nothing, and a present vector must match the
    /// program's flat public input arity exactly, which lowering validates.
    donation_flags: Option<Vec<bool>>,

    /// Whether the executable takes every public input, including those that the program never reads.
    /// Refer to [`Self::with_keep_unused`] for more information.
    keep_unused: bool,

    /// Optional opaque feedback-directed optimization profile forwarded to XLA.
    feedback_directed_profile: Option<FeedbackDirectedProfile>,

    /// Optional policy with which the executable specializations of a retained dispatcher optimize themselves with
    /// profiles of their own executions. Refer to [`Self::with_profile_guided_optimization`] for more information.
    profile_guided_optimization: Option<ProfileGuidedOptimizationOptions>,

    /// Optional policy on the host for bucketing the input extents of retained Just-In-Time (JIT)
    /// compilation signatures.
    input_extent_bucketing: Option<InputExtentBucketing>,

    /// Program-independent compiler and lowering overrides layered over the defaults of the session.
    session_options: SessionCompilationOptions,
}

impl CompilationOptions {
    /// Constructs options for `mesh` with no sharding overrides or donation and with no per-compilation overrides of
    /// the session's [`SessionCompilationOptions`]. Where a function compiled with these options runs, and whether it
    /// commits its results, is stated in
    /// ["Where Compiled Functions Run"](crate::compilation#where-compiled-functions-run).
    #[inline]
    pub fn new(mesh: DeviceMesh) -> Self {
        Self {
            mesh,
            input_shardings: None,
            output_shardings: None,
            automatic_input_layouts: Vec::new(),
            automatic_output_layouts: Vec::new(),
            input_placements: None,
            capture_placements: None,
            unread_inputs: None,
            donation_flags: None,
            keep_unused: false,
            feedback_directed_profile: None,
            profile_guided_optimization: None,
            input_extent_bucketing: None,
            session_options: SessionCompilationOptions::new(),
        }
    }

    /// Sets the sharding overrides of the inputs, which replace the shardings of the flat input types before tracing.
    /// Executions reshard concrete inputs to them, and calls of the staged function bring their inputs to them in the
    /// calling context. Their number must equal the flat input arity, and a mismatch surfaces as
    /// [`CompilationError::ShardingCountMismatch`](crate::CompilationError::ShardingCountMismatch).
    /// Refer to the [`compilation`](crate::compilation) module documentation for more information.
    pub fn with_input_shardings(mut self, input_shardings: Vec<Sharding>) -> Self {
        self.input_shardings = Some(input_shardings);
        self
    }

    /// Sets the sharding overrides of the outputs. The staging entry points of the
    /// [`functions`](crate::compilation::functions) module stage them on the outputs of the traced function, through
    /// a `reshard` over explicit mesh axes and a `constrain_sharding` over auto mesh axes, so that calls of the staged
    /// function return the output types that its executions return, and lowering places the executable outputs
    /// accordingly. Their number must equal the flat output arity, and a mismatch surfaces as
    /// [`CompilationError::ShardingCountMismatch`](crate::CompilationError::ShardingCountMismatch);
    pub fn with_output_shardings(mut self, output_shardings: Vec<Sharding>) -> Self {
        self.output_shardings = Some(output_shardings);
        self
    }

    /// Requests compiler-chosen layouts for the flat public inputs marked `true`. Supply one flag per public input
    /// or an empty vector to clear every request. The input type passed to lowering must have no explicit layout.
    /// A Just-In-Time (JIT) compilation dispatcher checks any declared staged types against the incoming arrays before
    /// leaving the executable layout open. Execution places each marked input in the layout the executable selected.
    /// Mutated references must retain the layout of their state. These requests apply at the entry to the executable
    /// that these options compile. Calling its staged function inside another program uses the enclosing executable's
    /// boundary.
    pub fn with_automatic_input_layouts(mut self, automatic_input_layouts: Vec<bool>) -> Self {
        self.automatic_input_layouts = automatic_input_layouts;
        self
    }

    /// Requests compiler-chosen layouts for the flat public outputs marked `true`. Supply one flag per public output
    /// or an empty vector to clear every request. A marked output must have no explicit layout on its array type.
    /// Each marked output with an executable buffer reports its selected layout on the returned array. A call in
    /// another program uses that program's output layout requests. Bounded-dynamic outputs support automatic layout
    /// only at rank one.
    pub fn with_automatic_output_layouts(mut self, automatic_output_layouts: Vec<bool>) -> Self {
        self.automatic_output_layouts = automatic_output_layouts;
        self
    }

    /// Records the runtime placements of the inputs over all mesh axes, including the auto mesh axes that their types
    /// do not record, for the retained dispatch and eager paths that compile for the arrays that they receive.
    #[inline]
    pub(crate) fn with_input_placements(mut self, input_placements: Arc<[Option<Sharding>]>) -> Self {
        self.input_placements = Some(input_placements);
        self
    }

    /// Records the runtime placements of the captured arrays over all mesh axes, including the auto mesh axes that
    /// their types do not record.
    #[inline]
    pub(crate) fn with_capture_placements(mut self, capture_placements: Arc<[Option<Sharding>]>) -> Self {
        self.capture_placements = Some(capture_placements);
        self
    }

    /// Records which flat public inputs the program never reads, one flag for each public input. Such an input with a
    /// static shape has no executable input, like a capture that no emitted region reads. The program of an eager call
    /// states its inputs that are captures which the callee never reads, so that the call requires of them what an
    /// execution of the callee requires, which is nothing.
    pub(crate) fn with_unread_inputs(mut self, unread_inputs: Arc<[bool]>) -> Self {
        self.unread_inputs = Some(unread_inputs);
        self
    }

    /// Sets the donation flags of the inputs from a [`Parameterized`] tree of `bool`s whose leaf structure matches the
    /// function's flat input layout. Each `true` leaf marks the corresponding input as donatable, which means that the
    /// executor may reuse its device buffer for an output, leaving the caller's runtime value in a donated state after
    /// the call returns. The tree is flattened into [`Self::donation_flags`], and the length of the resulting vector is
    /// validated against the function's flat public input arity at lowering time. A single input leaf takes a single
    /// `bool` (e.g., `with_donation_flags(true)` for a closure with one argument), while nested tuple or struct inputs
    /// take the matching nested tuple or struct of `bool`s.
    pub fn with_donation_flags<P: Parameterized<bool>>(mut self, donation_flags: P) -> Self {
        self.donation_flags = Some(donation_flags.into_parameters().collect());
        self
    }

    /// Sets whether the executable takes every public input, including those that the function never reads. By default,
    /// the executable of a compiled function does not take the public inputs that the function never reads. Such an
    /// input of a static shape is therefore neither transferred to the devices of the function nor validated beyond its
    /// type, it does not commit the outputs, and a donation of it is ignored. Inputs of a dynamic shape and external
    /// reference states are always kept. `with_keep_unused(true)` keeps every public input.
    pub fn with_keep_unused(mut self, keep_unused: bool) -> Self {
        self.keep_unused = keep_unused;
        self
    }

    /// Supplies an opaque feedback-directed optimization profile for manual profile-guided recompilation. The profile
    /// must have been produced for compatible StableHLO, topology, and compiler settings. XLA performs backend-specific
    /// validation according to its debug options, and Ryft includes the exact bytes in every cache key.
    pub fn with_feedback_directed_profile(mut self, profile: FeedbackDirectedProfile) -> Self {
        self.feedback_directed_profile = Some(profile);
        self
    }

    /// Sets the policy with which a function that is compiled with these options profiles its own synchronous
    /// executions, recompiles itself with the aggregated profile, and then executes the optimized executable.
    /// Functions of [`compile`](crate::compile) and [`compile_statefully`](crate::compile_statefully) follow it, and
    /// so does every executable specialization of [`jit`](crate::jit) and [`jit_statefully`](crate::jit_statefully),
    /// for which the policy replaces that of the session. Refer to
    /// [`SessionBuilder::profile_guided_optimization`](crate::SessionBuilder::profile_guided_optimization) for the
    /// lifecycle and for the executions that follow it. The policy is not part of the cache key of a compilation,
    /// so functions with and without one share their baseline executables.
    ///
    /// Synchronous calls (e.g., [`ExecutableFunction::execute`](crate::ExecutableFunction::execute)) run warmup and
    /// collect runtime profiles, while asynchronous submissions (e.g.,
    /// [`ExecutableFunction::execute_async`](crate::ExecutableFunction::execute_async)) participate in cross-process
    /// executable selection and submit the active baseline or optimized executable without blocking on device
    /// completion. [`CompiledFunction::profile_guided`](crate::CompiledFunction::profile_guided) and
    /// [`StatefulCompiledFunction::profile_guided`](crate::StatefulCompiledFunction::profile_guided) attach the same
    /// lifecycle to functions compiled without a policy. In a session without a policy, compiling fails when the client
    /// of the session cannot profile, which requires a CUDA or ROCm platform and the PJRT profiler extension.
    pub fn with_profile_guided_optimization(mut self, options: ProfileGuidedOptimizationOptions) -> Self {
        self.profile_guided_optimization = Some(options);
        self
    }

    /// Enables bucketing of the input extents of retained Just-In-Time (JIT) compilation dispatch on the host. The
    /// static runtime array axes that `bucketing` selects become bounded dynamic axes in the staged signature, with
    /// bounds chosen by their rules, and every other axis keeps its exact extent. The observed extent remains entirely
    /// on the host, participates in dispatch identity only through its bucket, and is transported through the existing
    /// ABI for bounded inputs. Extents that the program derives from data are deliberately unaffected because observing
    /// them here would require a device-to-host synchronization and a split compilation boundary. Bucketing currently
    /// accepts only array inputs. Dynamic axes also require a mesh with a single device, because they require disabling
    /// the Shardy partitioner, which Ryft does not do implicitly for a request over multiple devices. Use
    /// [`InputExtentBucketing::with_static_shapes`] to stage static axes at the bounds instead, which has
    /// no such restriction. An input below its bound must have all its shards on devices of this process.
    pub fn with_input_extent_bucketing(mut self, bucketing: InputExtentBucketing) -> Self {
        self.input_extent_bucketing = Some(bucketing);
        self
    }

    /// Replaces the [`SessionCompilationOptions`] overrides that this compilation layers over the defaults of its
    /// session.
    pub fn with_session_compilation_options(mut self, session_options: SessionCompilationOptions) -> Self {
        self.session_options = session_options;
        self
    }

    /// Supplies the PJRT [`PjrtCompilationOptions`] that this compilation starts from,
    /// in place of the PJRT template and PJRT compilation option overrides of its session (i.e.,
    /// [`Session::compilation_options`](crate::Session::compilation_options)). The supplied options replace the
    /// session's PJRT options as a whole and are not merged with them. Lowering still overlays the settings that it
    /// derives for the program (i.e., the replica and partition counts, the partitioner selection, the assignment of
    /// the program to the devices of [`Self::mesh`], and the profile of [`Self::with_feedback_directed_profile`]).
    /// Use this function for settings of one program signature (e.g., argument layouts and the result layout) and for
    /// compiler settings of one function (e.g., environment option overrides). The options are part of every cache key
    /// of the compilation, and two [`CompilationOptions`] are equal only if their compilation options have the same
    /// canonical encoding.
    pub fn with_pjrt_compilation_options(mut self, compilation_options: PjrtCompilationOptions) -> Self {
        self.session_options = self.session_options.with_pjrt_compilation_options(compilation_options);
        self
    }

    /// Adds an override of the PJRT compiler option `name` (e.g., the XLA debug option `xla_cpu_enable_fast_math`)
    /// with `value` to the environment option overrides of the PJRT compilation options of this compilation. Unlike
    /// [`Self::with_pjrt_compilation_options`], this keeps the rest of the options that the compilation starts from
    /// (i.e., those of [`Self::with_pjrt_compilation_options`] or else the defaults of the session), and an override
    /// replaces an override of the same name that those options hold. A later call for the same name replaces the value
    /// of the earlier one. The overrides are part of every cache key of the compilation.
    pub fn with_pjrt_compilation_option_override(mut self, name: impl Into<String>, value: OptionValue) -> Self {
        self.session_options = self.session_options.with_pjrt_compilation_option_override(name, value);
        self
    }

    /// Selects one immutable compiler and custom call adapter for portable kernel calls in this compilation, overriding
    /// any kernel compiler binding configured on the session.
    pub fn with_kernel_compiler_binding(mut self, binding: KernelCompilerBinding) -> Self {
        self.session_options = self.session_options.with_kernel_compiler_binding(binding);
        self
    }

    /// Overrides the [session default](SessionCompilationOptions::with_default_f32_dot_precision) for `F32` dots in
    /// this compilation. Use [`DotInputPrecision::Default`] to restore the backend default.
    pub fn with_default_f32_dot_precision(mut self, precision: DotInputPrecision) -> Self {
        self.session_options = self.session_options.with_default_f32_dot_precision(precision);
        self
    }

    /// Selects the backend representation used to lower ragged dots in this compilation, overriding any strategy
    /// configured on the session.
    pub fn with_ragged_dot_lowering_strategy(mut self, strategy: RaggedDotLoweringStrategy) -> Self {
        self.session_options = self.session_options.with_ragged_dot_lowering_strategy(strategy);
        self
    }

    /// Returns the concrete device mesh the compiled program runs against.
    #[inline]
    pub fn mesh(&self) -> &DeviceMesh {
        &self.mesh
    }

    /// Returns the optional override for the shardings of the inputs. An override may place an input over auto mesh
    /// axes, which the staged input type does not record. The type carries the override without its auto mesh axes,
    /// and the executable input is placed as the override requests.
    #[inline]
    pub fn input_shardings(&self) -> Option<&[Sharding]> {
        self.input_shardings.as_deref()
    }

    /// Returns the optional override for the shardings of the outputs. Like [`Self::input_shardings`], an override may
    /// place an output over auto mesh axes, which only its runtime placement records.
    #[inline]
    pub fn output_shardings(&self) -> Option<&[Sharding]> {
        self.output_shardings.as_deref()
    }

    /// Returns the automatic layout requests in flat public input order, or an empty slice for no requests.
    #[inline]
    pub fn automatic_input_layouts(&self) -> &[bool] {
        &self.automatic_input_layouts
    }

    /// Returns the automatic layout requests in flat public output order, or an empty slice for no requests.
    #[inline]
    pub fn automatic_output_layouts(&self) -> &[bool] {
        &self.automatic_output_layouts
    }

    /// Returns the runtime placements of the flat public inputs of one executable specialization, which retained
    /// dispatch derives from the concrete input arrays. They place the executable input of each input without an
    /// override over the auto mesh axes that input types never record. Entries of inputs that are not arrays are
    /// [`None`].
    #[inline]
    pub(crate) fn input_placements(&self) -> Option<&[Option<Sharding>]> {
        self.input_placements.as_deref()
    }

    /// Returns the runtime placements of the captured arrays of a staged program, which lowering derives from its
    /// capture table, with the same role as [`Self::input_placements`] for the leading capture inputs.
    #[inline]
    pub(crate) fn capture_placements(&self) -> Option<&[Option<Sharding>]> {
        self.capture_placements.as_deref()
    }

    /// Returns, for each flat public input, whether the program never reads it, so that it has no executable input.
    /// [`None`] states that the program reads every public input.
    #[inline]
    pub(crate) fn unread_inputs(&self) -> Option<&[bool]> {
        self.unread_inputs.as_deref()
    }

    /// Returns the optional flat donation flags, one for each input. [`None`] donates nothing, and a present vector
    /// must match the program's flat public input arity exactly, which lowering validates.
    #[inline]
    pub fn donation_flags(&self) -> Option<&[bool]> {
        self.donation_flags.as_deref()
    }

    /// Returns whether the executable takes every public input, including those that the function never reads.
    #[inline]
    pub fn keep_unused(&self) -> bool {
        self.keep_unused
    }

    /// Returns the optional opaque feedback-directed optimization profile forwarded to XLA.
    #[inline]
    pub fn feedback_directed_profile(&self) -> Option<&FeedbackDirectedProfile> {
        self.feedback_directed_profile.as_ref()
    }

    /// Returns the optional policy of [`Self::with_profile_guided_optimization`].
    #[inline]
    pub fn profile_guided_optimization(&self) -> Option<ProfileGuidedOptimizationOptions> {
        self.profile_guided_optimization
    }

    /// Returns the optional policy on the host for bucketing the input extents of retained JIT signatures.
    #[inline]
    pub fn input_extent_bucketing(&self) -> Option<&InputExtentBucketing> {
        self.input_extent_bucketing.as_ref()
    }

    /// Returns the per-compilation [`SessionCompilationOptions`] overrides layered over the defaults of the session.
    #[inline]
    pub fn session_compilation_options(&self) -> &SessionCompilationOptions {
        &self.session_options
    }

    /// Returns the optional PJRT compilation options that this compilation starts from in place of the defaults of its
    /// session.
    #[inline]
    pub fn pjrt_compilation_options(&self) -> Option<&PjrtCompilationOptions> {
        self.session_options.pjrt_compilation_options()
    }

    /// Returns the PJRT compilation option overrides of [`Self::with_pjrt_compilation_option_override`] in name order.
    #[inline]
    pub fn pjrt_compilation_option_overrides(&self) -> impl Iterator<Item = (&str, &OptionValue)> {
        self.session_options.pjrt_compilation_option_overrides()
    }

    /// Returns the explicit compiler and custom call adapter used to select retained portable kernel calls.
    #[inline]
    pub fn kernel_compiler_binding(&self) -> Option<&KernelCompilerBinding> {
        self.session_options.kernel_compiler_binding()
    }

    /// Returns the requested default precision of `F32` dots, or [`None`] to inherit the session setting.
    #[inline]
    pub fn default_f32_dot_precision(&self) -> Option<DotInputPrecision> {
        self.session_options.default_f32_dot_precision()
    }

    /// Returns the explicit backend representation used to lower ragged dots, or [`None`] to inherit the session's
    /// setting.
    #[inline]
    pub fn ragged_dot_lowering_strategy(&self) -> Option<RaggedDotLoweringStrategy> {
        self.session_options.ragged_dot_lowering_strategy()
    }
}

impl Hash for CompilationOptions {
    fn hash<H: Hasher>(&self, state: &mut H) {
        // `DeviceMesh` does not derive `Hash`, so hash its logical mesh and its device order manually instead.
        // Everything else here derives `Hash` already.
        self.mesh.logical_mesh().hash(state);
        self.mesh.devices().hash(state);
        self.input_shardings.hash(state);
        self.output_shardings.hash(state);
        self.automatic_input_layouts.hash(state);
        self.automatic_output_layouts.hash(state);
        self.input_placements.hash(state);
        self.capture_placements.hash(state);
        self.donation_flags.hash(state);
        self.keep_unused.hash(state);
        self.feedback_directed_profile.hash(state);
        self.profile_guided_optimization.hash(state);
        self.input_extent_bucketing.hash(state);
        self.session_options.hash(state);
    }
}

/// Extends PJRT [`Client`] with cached Shardy capability probing and debug option resolution.
pub(crate) trait ClientShardyExtension {
    /// Returns whether this client's compiler accepts a static Shardy module with the Shardy partitioner enabled.
    /// The first query compiles a one-device identity without executing it. Sessions sharing a client reuse its answer.
    fn supports_shardy(&'static self) -> Result<bool, PjrtError>;

    /// Supplies this client's default debug options to MLIR export for multi-partition CPU, CUDA, or ROCm programs
    /// that use Shardy and will import V3.
    fn resolve_shardy_debug_options(&'static self, options: &mut PjrtCompilationOptions);
}

impl ClientShardyExtension for Client<'static> {
    fn supports_shardy(&'static self) -> Result<bool, PjrtError> {
        let entry = ClientCompilationProbeCache::for_client(self);
        let mut cached = entry.shardy.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(supported) = *cached {
            return Ok(supported);
        }

        // Each rank can compile against one of its own devices without coordinating with the other ranks.
        // A client with no addressable device can still probe if it supports portable compilation.
        let devices = self.addressable_devices()?;
        let device = devices.first().map(|device| device.id()).transpose()?;
        let assignment = device.map(|id| DeviceAssignment {
            replica_count: 1,
            computation_count: 1,
            computation_devices: vec![ComputationDeviceAssignment { replica_device_ids: vec![id as i64] }],
        });

        let compile = |module: &str, shardy: bool| {
            let options = PjrtCompilationOptions {
                executable_build_options: Some(ExecutableCompilationOptions {
                    device_ordinal: -1,
                    replica_count: 1,
                    partition_count: 1,
                    device_assignment: assignment.clone(),
                    use_spmd_partitioning: shardy,
                    use_shardy_partitioner: shardy,
                    ..Default::default()
                }),
                compile_portable_executable: assignment.is_none(),
                ..Default::default()
            };
            self.compile(&Program::Mlir { bytecode: module.as_bytes().to_vec() }, &options).map(drop)
        };

        // Test the same identity with and, on a program rejection, without Shardy. Some plugins report an unknown
        // dialect only on stderr and return a generic parse error to PJRT. Compiling the control distinguishes that
        // rejection from a plugin that cannot compile even a plain module with the same device assignment.
        let result = compile(
            r#"module {
                  sdy.mesh @mesh = <["x"=1]>
                  func.func @main(%arg0: tensor<1xf32>) -> tensor<1xf32> {
                      %0 = sdy.sharding_constraint %arg0 <@mesh, [{"x"}]> : tensor<1xf32>
                      return %0 : tensor<1xf32>
                  }
              }"#,
            true,
        );

        let supported = match result {
            Ok(()) => true,
            Err(error) => {
                // PJRT has no dedicated status for an unsupported input dialect. Some compilers use a general error
                // code even for a parser diagnostic. Keep infrastructure failures visible and leave the cache empty
                // when they occur.
                let is_shardy_rejection = match &error {
                    PjrtError::InvalidArgument { .. } | PjrtError::Unimplemented { .. } => true,
                    PjrtError::Internal { message, .. }
                    | PjrtError::Unknown { message, .. }
                    | PjrtError::NotFound { message, .. }
                    | PjrtError::FailedPrecondition { message, .. } => {
                        let message = message.to_ascii_lowercase();
                        let mentions = |terms: &[&str]| terms.iter().any(|term| message.contains(term));
                        (mentions(&["shardy", "sdy", "spmd"])
                            && mentions(&[
                                "unsupported",
                                "not support",
                                "unregistered",
                                "not registered",
                                "unknown",
                                "not found",
                                "not implemented",
                                "unimplemented",
                                "disabled",
                                "unavailable",
                            ]))
                            || (mentions(&["failed to parse", "failed to deserialize"])
                                && mentions(&["stablehlo", "mlir", "module", "program"]))
                    }
                    _ => false,
                };

                if is_shardy_rejection {
                    compile(
                        r#"module {
                            func.func @main(%arg0: tensor<1xf32>) -> tensor<1xf32> {
                                return %arg0 : tensor<1xf32>
                            }
                        }"#,
                        false,
                    )?;
                    false
                } else {
                    return Err(error);
                }
            }
        };

        *cached = Some(supported);

        Ok(supported)
    }

    fn resolve_shardy_debug_options(&'static self, options: &mut PjrtCompilationOptions) {
        let Some(build_options) = options.executable_build_options.as_mut() else { return };
        if !build_options.use_shardy_partitioner
            || build_options.partition_count <= 1
            || build_options.debug_options.is_some()
        {
            return;
        }

        if !self.platform_name().is_ok_and(|platform| {
            platform.eq_ignore_ascii_case("cpu")
                || platform.eq_ignore_ascii_case("cuda")
                || platform.eq_ignore_ascii_case("rocm")
        }) {
            return;
        }

        let requested_v3 = match options.environment_option_overrides.get("xla_enable_hlo_sharding_v3") {
            None => None,
            Some(option) => match option.value.as_ref() {
                Some(OptionValue::BoolField(true)) => Some(true),
                Some(OptionValue::StringField(value)) if value == "True" => Some(true),
                _ => return,
            },
        };

        // TODO(eaplatanios): Remove this workaround when CPU, CUDA, and ROCm PJRT resolve defaults and apply option
        //  overrides before MLIR export. Reference: https://github.com/openxla/xla/issues/52711.
        let entry = ClientCompilationProbeCache::for_client(self);
        let defaults = entry.defaults.get_or_init(|| {
            /// Configuration field of XLA's `HloModuleProtoWithConfig`.
            #[derive(Message)]
            struct HloModuleProtoWithConfig {
                #[prost(message, optional, tag = "2")]
                config: Option<HloModuleConfigProto>,
            }

            /// Debug options field of XLA's `HloModuleConfigProto`.
            #[derive(Message)]
            struct HloModuleConfigProto {
                #[prost(message, optional, tag = "14")]
                debug_options: Option<DebugOptions>,
            }

            // A portable executable lets each rank query XLA's effective debug options, including resolved flags,
            // without assigning devices or organizing collectives. Returns `None` when the plugin cannot compile the
            // probe or does not expose an optimized HLO module with configuration.
            let program = Program::Mlir {
                bytecode: b"module @ryft_debug_options {
                               func.func @main(%arg0: tensor<f32>) -> tensor<f32> {
                                   return %arg0 : tensor<f32>
                               }
                           }"
                .to_vec(),
            };

            let options = PjrtCompilationOptions {
                executable_build_options: Some(ExecutableCompilationOptions {
                    device_ordinal: -1,
                    replica_count: 1,
                    partition_count: 1,
                    ..Default::default()
                }),
                compile_portable_executable: true,
                ..Default::default()
            };

            let loaded = self.compile(&program, &options).ok()?;

            let Program::HloWithConfig { proto } = loaded.executable().ok()?.optimized_program().ok()? else {
                return None;
            };

            HloModuleProtoWithConfig::decode(proto.as_slice()).ok()?.config?.debug_options
        });

        if let Some(defaults) = defaults
            && requested_v3.or(defaults.xla_enable_hlo_sharding_v3) == Some(true)
        {
            let mut debug_options = defaults.clone();
            debug_options.xla_enable_hlo_sharding_v3 = Some(true);
            build_options.debug_options = Some(debug_options);
        }
    }
}

/// Extends PJRT [`PjrtCompilationOptions`] with program execution overlay and deterministic canonical encoding
/// operations used by lowering, caching, and persistence.
pub(crate) trait PjrtCompilationOptionsExtension {
    /// Overlays the selected multi-device execution mode and optional feedback-directed profile on `self`. Static
    /// programs use Shardy Single Program Multiple Data (SPMD) partitioning, while bounded dynamic programs use one
    /// fully replicated executable replica per device because Shardy does not yet accept dynamic tensors. The
    /// executable is pinned to `devices`, which are the devices of the mesh that the program is compiled for, in mesh
    /// order. Without an explicit assignment, PJRT assigns the first devices of the client, irrespective of the devices
    /// that the mesh names. Portable executables are the exception, because they are compiled for no particular device
    /// and PJRT rejects an assignment for them.
    fn for_program(
        &self,
        devices: &[Device],
        use_shardy_partitioner: bool,
        feedback_directed_profile: Option<&FeedbackDirectedProfile>,
    ) -> PjrtCompilationOptions;

    /// Returns the deterministic canonical encoding of `self`, even though Prost represents Protobuf maps as randomly
    /// seeded `HashMap`s. Map entries are removed from a copy before normal Protobuf encoding and appended as records
    /// that are delimited by lengths, qualified by paths, and sorted by their encoded keys and values.
    fn encode_canonical(&self) -> Vec<u8>;

    /// Encodes `self` for persistent compilation keys, which processes and runs that compile the same program
    /// share. The options are encoded as [`Self::encode_canonical`] encodes them, after clearing the debug options and
    /// removing the environment option overrides that only write diagnostics, name local paths, or set the device count
    /// of the host platform, which the device mesh of the program already covers. None of them changes generated code,
    /// so an executable compiled under one setting of them serves every other one. When `positional_devices` is set,
    /// the device of each replica and computation in the device assignment is replaced by its position in the
    /// assignment (i.e., `replica * computation_count + computation`), which keeps the replica and computation counts
    /// but not which devices they name, as JAX strips the device assignment from its GPU keys. This is sound because
    /// [`Self::for_program`] assigns the devices of the mesh in mesh order, so the assignment is determined by the
    /// mesh, which persistent keys identify by position as well, and by the partitioning mode, which the options
    /// still record.
    fn encode_persistent(&self, positional_devices: bool) -> Vec<u8>;
}

impl PjrtCompilationOptionsExtension for PjrtCompilationOptions {
    fn for_program(
        &self,
        devices: &[Device],
        use_shardy_partitioner: bool,
        feedback_directed_profile: Option<&FeedbackDirectedProfile>,
    ) -> PjrtCompilationOptions {
        let mut options = self.clone();
        let executable_options =
            options.executable_build_options.get_or_insert_with(ExecutableCompilationOptions::default);
        if executable_options.device_ordinal == 0 {
            executable_options.device_ordinal = -1;
        }

        let device_count = devices.len();
        executable_options.replica_count = if use_shardy_partitioner { 1 } else { device_count as i64 };
        executable_options.partition_count = if use_shardy_partitioner { device_count as i64 } else { 1 };
        executable_options.use_spmd_partitioning = use_shardy_partitioner;
        executable_options.use_shardy_partitioner = use_shardy_partitioner;

        if !options.compile_portable_executable {
            // Each computation lists the device of every one of its replicas. Shardy runs one replica of one
            // computation per device, while the replica path runs one computation with one replica per device.
            let device_ids = devices.iter().map(|device| device.id() as i64);
            let computation_devices = if use_shardy_partitioner {
                device_ids.map(|id| ComputationDeviceAssignment { replica_device_ids: vec![id] }).collect()
            } else {
                vec![ComputationDeviceAssignment { replica_device_ids: device_ids.collect() }]
            };

            executable_options.device_assignment = Some(DeviceAssignment {
                replica_count: executable_options.replica_count as i32,
                computation_count: executable_options.partition_count as i32,
                computation_devices,
            });
        }

        if let Some(profile) = feedback_directed_profile {
            executable_options.fdo_profile = profile.bytes().to_vec();
            options.profile_version = profile.version();
        }

        options
    }

    fn encode_canonical(&self) -> Vec<u8> {
        /// Appends one sorted protobuf map record with an explicit path and length delimiters.
        fn append_record(output: &mut Vec<u8>, path: &[u8], mut entries: Vec<(Vec<u8>, Vec<u8>)>) {
            entries.sort_unstable();
            output.extend_from_slice(&(path.len() as u64).to_le_bytes());
            output.extend_from_slice(path);
            output.extend_from_slice(&(entries.len() as u64).to_le_bytes());
            for (key, value) in entries {
                output.extend_from_slice(&(key.len() as u64).to_le_bytes());
                output.extend_from_slice(key.as_slice());
                output.extend_from_slice(&(value.len() as u64).to_le_bytes());
                output.extend_from_slice(value.as_slice());
            }
        }

        /// Removes tuning knobs from a protobuf algorithm key and appends their sorted canonical record.
        fn drain_algorithm_map(
            output: &mut Vec<u8>,
            path: &[u8],
            algorithm: &mut ryft_pjrt::protos::AutoTuneAlgorithmKey,
        ) {
            append_record(
                output,
                path,
                std::mem::take(&mut algorithm.tuning_knobs)
                    .into_iter()
                    .map(|(key, value)| (key.to_le_bytes().to_vec(), value.to_le_bytes().to_vec()))
                    .collect(),
            );
        }

        let mut options = self.clone();
        let mut maps = Vec::new();

        append_record(
            &mut maps,
            b"compilation.environment_option_overrides",
            std::mem::take(&mut options.environment_option_overrides)
                .into_iter()
                .map(|(key, value)| (key.into_bytes(), value.encode_to_vec()))
                .collect(),
        );

        if let Some(debug_options) =
            options.executable_build_options.as_mut().and_then(|options| options.debug_options.as_mut())
        {
            append_record(
                &mut maps,
                b"executable.debug.analytical_latency_estimator",
                std::mem::take(&mut debug_options.xla_gpu_analytical_latency_estimator_options)
                    .into_iter()
                    .map(|(key, value)| (key.into_bytes(), value.into_bytes()))
                    .collect(),
            );

            append_record(
                &mut maps,
                b"executable.debug.experimental_cost_model_gemm_tiling",
                std::mem::take(&mut debug_options.xla_gpu_experimental_cost_model_gemm_tiling_options)
                    .into_iter()
                    .map(|(key, value)| (key.into_bytes(), value.into_bytes()))
                    .collect(),
            );

            append_record(
                &mut maps,
                b"executable.debug.backend_extra_options",
                std::mem::take(&mut debug_options.xla_backend_extra_options)
                    .into_iter()
                    .map(|(key, value)| (key.into_bytes(), value.into_bytes()))
                    .collect(),
            );
        }

        if let Some(target) = options.target_config.as_mut() {
            if let Some(device) = target.gpu_device_information.as_mut() {
                for (name, description) in [
                    (b"target.device.scalar_rates".as_slice(), device.scalar_unit_description.as_mut()),
                    (b"target.device.matrix_rates".as_slice(), device.matrix_unit_description.as_mut()),
                ] {
                    if let Some(description) = description {
                        append_record(
                            &mut maps,
                            name,
                            std::mem::take(&mut description.rate_information)
                                .into_iter()
                                .map(|(key, value)| (key.to_le_bytes().to_vec(), value.encode_to_vec()))
                                .collect(),
                        );
                    }
                }
            }

            if let Some(autotune_results) = target.autotune_results.as_mut() {
                for (index, entry) in autotune_results.results.iter_mut().enumerate() {
                    let Some(result) = entry.result.as_mut() else {
                        continue;
                    };

                    if let Some(AutoTuneResultKey::Algorithm(algorithm)) = result.key.as_mut() {
                        drain_algorithm_map(
                            &mut maps,
                            format!("target.autotune.{index}.algorithm").as_bytes(),
                            algorithm,
                        );
                    }

                    if let Some(AutoTuneReferenceKey::ReferenceAlgorithm(algorithm)) =
                        result.failure.as_mut().and_then(|failure| failure.key.as_mut())
                    {
                        drain_algorithm_map(
                            &mut maps,
                            format!("target.autotune.{index}.reference_algorithm").as_bytes(),
                            algorithm,
                        );
                    }
                }
            }
        }

        let proto = options.encode_to_vec();
        let mut bytes = b"RYFT_XLA_COMPILATION_OPTIONS_V1".to_vec();
        bytes.extend_from_slice(&(proto.len() as u64).to_le_bytes());
        bytes.extend_from_slice(proto.as_slice());
        bytes.extend_from_slice(maps.as_slice());
        bytes
    }

    fn encode_persistent(&self, positional_devices: bool) -> Vec<u8> {
        let mut options = self.clone();
        if positional_devices
            && let Some(assignment) =
                options.executable_build_options.as_mut().and_then(|options| options.device_assignment.as_mut())
        {
            let computation_count = i64::from(assignment.computation_count);
            for (computation, devices) in assignment.computation_devices.iter_mut().enumerate() {
                for (replica, device) in devices.replica_device_ids.iter_mut().enumerate() {
                    *device = replica as i64 * computation_count + computation as i64;
                }
            }
        }

        options
            .environment_option_overrides
            .retain(|name, _| !PERSISTENT_KEY_EXCLUDED_XLA_FLAGS.contains(&name.as_str()));

        if let Some(debug_options) =
            options.executable_build_options.as_mut().and_then(|options| options.debug_options.as_mut())
        {
            debug_options.xla_force_host_platform_device_count = None;
            debug_options.xla_dump_to = None;
            debug_options.xla_dump_hlo_module_re = None;
            debug_options.xla_dump_hlo_pass_re = None;
            debug_options.xla_dump_hlo_as_text = None;
            debug_options.xla_dump_hlo_as_proto = None;
            debug_options.xla_dump_hlo_as_dot = None;
            debug_options.xla_dump_hlo_as_url = None;
            debug_options.xla_dump_hlo_as_html = None;
            debug_options.xla_dump_hlo_as_long_text = None;
            debug_options.xla_dump_fusion_visualization = None;
            debug_options.xla_dump_hlo_snapshots = None;
            debug_options.xla_dump_max_hlo_modules = None;
            debug_options.xla_dump_module_metadata = None;
            debug_options.xla_dump_compress_protos = None;
            debug_options.xla_dump_disable_metadata = None;
            debug_options.xla_dump_hlo_pipeline_re = None;
            #[allow(deprecated)]
            {
                // The deprecated field remains a field of the proto, which a client can still set.
                debug_options.xla_gpu_experimental_autotune_cache_mode = None;
            }
            debug_options.xla_gpu_cuda_data_dir = None;
        }

        options.encode_canonical()
    }
}

/// Cache of compilation probe results keyed by PJRT [`Client`] and shared across sessions. PJRT does not expose direct
/// APIs to query some compiler capabilities and resolved defaults, so Ryft discovers them lazily by compiling minimal
/// synthetic MLIR modules (i.e., compilation probes) without executing them. Caching those outcomes per `'static`
/// [`Client`] avoids repeating the dummy compilations across sessions that share the same client.
struct ClientCompilationProbeCache {
    /// PJRT [`Client`] whose compiler is being probed.
    client: &'static Client<'static>,

    /// Cached result of [`ClientShardyExtension::supports_shardy`], recording whether the compiler accepts Shardy
    /// modules. A failed probe leaves this slot empty so that a later call can retry.
    shardy: Mutex<Option<bool>>,

    /// Cached result of the debug options probe in [`ClientShardyExtension::resolve_shardy_debug_options`], storing
    /// the client's effective [`DebugOptions`] or `None` when the plugin cannot compile the portable probe or does not
    /// expose an optimized HLO module with configuration.
    defaults: OnceLock<Option<DebugOptions>>,
}

impl ClientCompilationProbeCache {
    /// Returns the shared cache entry for `client`, creating one on first lookup.
    fn for_client(client: &'static Client<'static>) -> Arc<Self> {
        static CLIENTS: Mutex<Vec<Arc<ClientCompilationProbeCache>>> = Mutex::new(Vec::new());
        let mut clients = CLIENTS.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(entry) = clients.iter().find(|entry| std::ptr::eq(entry.client, client)) {
            return Arc::clone(entry);
        }
        let entry = Arc::new(Self { client, shardy: Mutex::new(None), defaults: OnceLock::new() });
        clients.push(Arc::clone(&entry));
        entry
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io::ErrorKind;

    use pretty_assertions::assert_eq;
    use ryft_core::{Device, ShardingDimension};
    use ryft_pjrt::protos::{OptionOverride, Precision};

    use crate::kernels::tests::binding;
    use crate::tests::{cpu_client, device_mesh_2x2, hash_of};

    use super::*;

    #[test]
    fn test_feedback_directed_profile_new() {
        let profile = FeedbackDirectedProfile::new(vec![1, 2, 3, 4]);
        assert_eq!(profile.bytes(), &[1, 2, 3, 4]);
        assert_eq!(profile.version(), 0);
        assert_eq!(
            profile.digest(),
            [
                159, 100, 167, 71, 225, 185, 127, 19, 31, 171, 182, 180, 71, 41, 108, 155, 111, 2, 1, 231, 159, 179,
                197, 53, 110, 108, 119, 232, 155, 106, 128, 106,
            ],
        );

        let versioned = profile.clone().with_version(7);
        assert_eq!(versioned.version(), 7);
        assert_eq!(versioned.bytes(), profile.bytes());
        assert_eq!(versioned.digest(), profile.digest());
        assert_ne!(versioned, profile);
        assert_ne!(hash_of(&versioned), hash_of(&profile));
    }

    #[test]
    fn test_feedback_directed_profile_from_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("profile.pb");
        let profile = FeedbackDirectedProfile::new(vec![1, 2, 3, 4]).with_version(7);
        profile.write_to_file(&path).unwrap();
        let unversioned = FeedbackDirectedProfile::from_file(&path).unwrap();
        assert_eq!(unversioned.version(), 0);
        let restored = unversioned.with_version(7);
        assert_eq!(restored, profile);
        assert_eq!(restored.digest(), profile.digest());
    }

    #[test]
    fn test_feedback_directed_profile_from_x_space_and_aggregate() {
        // An empty `XSpace` contains no measured instruction costs and is rejected explicitly.
        assert!(matches!(
            FeedbackDirectedProfile::from_x_space(&XSpace::default()),
            Err(Error::Pjrt(PjrtError::InvalidArgument { message, .. }))
                if message == "profiler trace contains no instruction costs",
        ));

        // Aggregating profiles validates bounds and merges instruction costs at the requested percentile with version
        // `0`.
        assert!(matches!(
            FeedbackDirectedProfile::aggregate(&[], 50),
            Err(Error::Pjrt(PjrtError::InvalidArgument { message, .. }))
                if message == "at least one feedback-directed optimization profile is required",
        ));
        assert!(matches!(
            FeedbackDirectedProfile::aggregate(&[FeedbackDirectedProfile::new(Vec::new())], 101),
            Err(Error::Pjrt(PjrtError::InvalidArgument { message, .. }))
                if message == "feedback-directed optimization percentile must be in 0..=100",
        ));

        fn encode_instruction_cost(name: &str, cost: f64) -> FeedbackDirectedProfile {
            let mut cost_entry = Vec::new();
            prost::encoding::string::encode(1, &name.to_string(), &mut cost_entry);
            prost::encoding::double::encode(2, &cost, &mut cost_entry);
            let mut proto = Vec::new();
            prost::encoding::bytes::encode(1, &cost_entry, &mut proto);
            FeedbackDirectedProfile::new(proto)
        }

        let slow = encode_instruction_cost("fusion.1", 8.0);
        let fast = encode_instruction_cost("fusion.1", 2.0);
        let aggregated = FeedbackDirectedProfile::aggregate(&[fast, slow.clone()], 100).unwrap();
        assert_eq!(aggregated.version(), 0);
        assert_eq!(aggregated, FeedbackDirectedProfile::aggregate(std::slice::from_ref(&slow), 100).unwrap(),);
    }

    #[test]
    fn test_feedback_directed_profile_from_file_missing() {
        let directory = tempfile::tempdir().unwrap();
        assert!(matches!(
            FeedbackDirectedProfile::from_file(directory.path().join("missing.pb")),
            Err(Error::Io(error)) if error.kind() == ErrorKind::NotFound,
        ));
    }

    #[test]
    fn test_extent_bucketing_bound() {
        assert_eq!(ExtentBucketing::PowerOfTwo.bound(0), Some(1));
        assert_eq!(ExtentBucketing::PowerOfTwo.bound(3), Some(4));
        assert_eq!(ExtentBucketing::PowerOfTwo.bound(4), Some(4));
        assert_eq!(ExtentBucketing::PowerOfTwo.bound(5), Some(8));
        assert_eq!(ExtentBucketing::PowerOfTwo.bound(usize::MAX), None);

        let multiple = ExtentBucketing::MultipleOf(NonZeroUsize::new(8).unwrap());
        assert_eq!(multiple.bound(0), Some(0));
        assert_eq!(multiple.bound(1), Some(8));
        assert_eq!(multiple.bound(8), Some(8));
        assert_eq!(multiple.bound(9), Some(16));
        assert_eq!(multiple.bound(usize::MAX), None);

        // An extent takes the smallest boundary that holds it, whatever the order of the boundaries, and an extent
        // above all of them has no bucket.
        let boundaries = ExtentBucketing::Boundaries([512, 128].into());
        assert_eq!(boundaries.bound(0), Some(128));
        assert_eq!(boundaries.bound(128), Some(128));
        assert_eq!(boundaries.bound(129), Some(512));
        assert_eq!(boundaries.bound(512), Some(512));
        assert_eq!(boundaries.bound(513), None);
        assert_eq!(ExtentBucketing::Boundaries([].into()).bound(0), None);
    }

    #[test]
    fn test_input_extent_bucketing_new() {
        let bucketing = InputExtentBucketing::new();
        assert_eq!(bucketing.default_bucketing(), None);
        assert_eq!(bucketing.dimensions(), &[]);
        assert!(!bucketing.has_static_shapes());
    }

    #[test]
    fn test_input_extent_bucketing_every_axis() {
        let bucketing = InputExtentBucketing::every_axis(ExtentBucketing::PowerOfTwo);
        assert_eq!(bucketing.default_bucketing(), Some(&ExtentBucketing::PowerOfTwo));
        assert_eq!(bucketing.dimensions(), &[]);
    }

    #[test]
    fn test_input_extent_bucketing_with_axes() {
        let boundaries = ExtentBucketing::Boundaries([128, 512].into());
        let bucketing = InputExtentBucketing::new()
            .with_axes([(0, 0), (1, 0)], ExtentBucketing::PowerOfTwo)
            .with_axes([(0, 1)], boundaries.clone());
        assert_eq!(bucketing.default_bucketing(), None);
        assert_eq!(
            bucketing.dimensions(),
            &[(vec![(0, 0), (1, 0)], ExtentBucketing::PowerOfTwo), (vec![(0, 1)], boundaries)],
        );
    }

    #[test]
    fn test_input_extent_bucketing_with_static_shapes() {
        let dynamic = InputExtentBucketing::new().with_axes([(0, 0)], ExtentBucketing::PowerOfTwo);
        let bucketing = dynamic.clone().with_static_shapes();
        assert!(bucketing.has_static_shapes());
        assert_eq!(bucketing.dimensions(), dynamic.dimensions());
        assert_ne!(bucketing, dynamic);
    }

    #[test]
    fn test_canonical_new() {
        let mut left = PjrtCompilationOptions::default();
        left.environment_option_overrides.insert("z".to_string(), OptionOverride::default());
        left.environment_option_overrides.insert("a".to_string(), OptionOverride::default());
        left.executable_build_options = Some(ExecutableCompilationOptions {
            debug_options: Some(DebugOptions {
                xla_backend_extra_options: [("z".to_string(), "2".to_string()), ("a".to_string(), "1".to_string())]
                    .into_iter()
                    .collect(),
                ..DebugOptions::default()
            }),
            ..ExecutableCompilationOptions::default()
        });
        let mut right = PjrtCompilationOptions::default();
        right.environment_option_overrides.insert("a".to_string(), OptionOverride::default());
        right.environment_option_overrides.insert("z".to_string(), OptionOverride::default());
        right.executable_build_options = Some(ExecutableCompilationOptions {
            debug_options: Some(DebugOptions {
                xla_backend_extra_options: [("a".to_string(), "1".to_string()), ("z".to_string(), "2".to_string())]
                    .into_iter()
                    .collect(),
                ..DebugOptions::default()
            }),
            ..ExecutableCompilationOptions::default()
        });

        // Options whose maps were filled in another order are equal, hash alike, and match in map lookups.
        let canonical_left = Canonical::new(left);
        let canonical_right = Canonical::new(right);
        assert_eq!(canonical_left, canonical_right);
        assert_eq!(hash_of(&canonical_left), hash_of(&canonical_right));
        assert_ne!(canonical_left, Canonical::new(PjrtCompilationOptions::default()));
        let entries = HashMap::from([(canonical_left, "matched")]);
        assert_eq!(entries.get(&canonical_right), Some(&"matched"));
    }

    #[test]
    fn test_canonical_option_overrides() {
        // Insertion order and replaced entries leave no trace in the canonical encoding.
        let mut first = Canonical::<BTreeMap<String, OptionOverride>>::default();
        first.insert("second".to_string(), OptionOverride { value: Some(OptionValue::IntField(2)) });
        first.insert("first".to_string(), OptionOverride { value: Some(OptionValue::BoolField(true)) });
        first.insert("second".to_string(), OptionOverride { value: Some(OptionValue::StringField("3".to_string())) });

        let mut second = Canonical::<BTreeMap<String, OptionOverride>>::default();
        second.insert("first".to_string(), OptionOverride { value: Some(OptionValue::BoolField(true)) });
        let mut extension = Canonical::<BTreeMap<String, OptionOverride>>::default();
        extension
            .insert("second".to_string(), OptionOverride { value: Some(OptionValue::StringField("3".to_string())) });
        second.extend(&extension);

        assert_eq!(first, second);
        assert_eq!(hash_of(&first), hash_of(&second));
        assert_ne!(first, Canonical::default());

        // Floating-point option values compare and hash by their bit representation.
        let mut first_nan = Canonical::<BTreeMap<String, OptionOverride>>::default();
        first_nan.insert("x".to_string(), OptionOverride { value: Some(OptionValue::DoubleField(f64::NAN)) });
        let mut second_nan = Canonical::<BTreeMap<String, OptionOverride>>::default();
        second_nan.insert("x".to_string(), OptionOverride { value: Some(OptionValue::DoubleField(f64::NAN)) });
        let mut positive_zero = Canonical::<BTreeMap<String, OptionOverride>>::default();
        positive_zero.insert("x".to_string(), OptionOverride { value: Some(OptionValue::DoubleField(0.0)) });
        let mut negative_zero = Canonical::<BTreeMap<String, OptionOverride>>::default();
        negative_zero.insert("x".to_string(), OptionOverride { value: Some(OptionValue::DoubleField(-0.0)) });

        assert_eq!(first_nan, second_nan);
        assert_eq!(hash_of(&first_nan), hash_of(&second_nan));
        assert_ne!(positive_zero, negative_zero);
    }

    #[test]
    fn test_session_compilation_options_new() {
        let options = SessionCompilationOptions::new();
        assert_eq!(options, SessionCompilationOptions::default());
        assert_eq!(options.pjrt_compilation_options(), None);
        assert_eq!(options.pjrt_compilation_option_overrides().count(), 0);
        assert_eq!(options.kernel_compiler_binding(), None);
        assert_eq!(options.ragged_dot_lowering_strategy(), None);
    }

    #[test]
    fn test_session_compilation_options_with_pjrt_compilation_options() {
        let pjrt_options =
            PjrtCompilationOptions { matrix_unit_operand_precision: Precision::Highest as i32, ..Default::default() };
        let options = SessionCompilationOptions::new();
        let configured = options.clone().with_pjrt_compilation_options(pjrt_options.clone());
        assert_eq!(configured.pjrt_compilation_options(), Some(&pjrt_options));
        assert_ne!(configured, options);
        assert_ne!(hash_of(&configured), hash_of(&options));

        // Explicit default PJRT options still differ from leaving the template unset.
        assert_ne!(options.clone().with_pjrt_compilation_options(PjrtCompilationOptions::default()), options);
    }

    #[test]
    fn test_session_compilation_options_without_pjrt_compilation_options() {
        let compiler_binding = binding(1);
        let options = SessionCompilationOptions::new()
            .with_pjrt_compilation_options(PjrtCompilationOptions {
                matrix_unit_operand_precision: Precision::Highest as i32,
                ..Default::default()
            })
            .with_pjrt_compilation_option_override("shared", OptionValue::IntField(2))
            .with_pjrt_compilation_option_override("from_session", OptionValue::BoolField(true))
            .with_kernel_compiler_binding(compiler_binding.clone())
            .with_ragged_dot_lowering_strategy(RaggedDotLoweringStrategy::Instruction);

        let stripped = options.without_pjrt_compilation_options();
        assert_eq!(stripped.pjrt_compilation_options(), None);
        assert_eq!(
            stripped.pjrt_compilation_option_overrides().collect::<Vec<_>>(),
            vec![("from_session", &OptionValue::BoolField(true)), ("shared", &OptionValue::IntField(2))],
        );
        assert_eq!(stripped.kernel_compiler_binding(), Some(&compiler_binding));
        assert_eq!(stripped.ragged_dot_lowering_strategy(), Some(RaggedDotLoweringStrategy::Instruction));
    }

    #[test]
    fn test_session_compilation_options_with_pjrt_compilation_option_override() {
        let options = SessionCompilationOptions::new()
            .with_pjrt_compilation_option_override("second", OptionValue::IntField(2))
            .with_pjrt_compilation_option_override("first", OptionValue::BoolField(true))
            .with_pjrt_compilation_option_override(String::from("second"), OptionValue::StringField("3".to_string()));
        assert_eq!(
            options.pjrt_compilation_option_overrides().collect::<Vec<_>>(),
            vec![("first", &OptionValue::BoolField(true)), ("second", &OptionValue::StringField("3".to_string()))],
        );
        assert_eq!(options.pjrt_compilation_options(), None);

        let ordered = SessionCompilationOptions::new()
            .with_pjrt_compilation_option_override("first", OptionValue::BoolField(true))
            .with_pjrt_compilation_option_override("second", OptionValue::StringField("3".to_string()));
        assert_eq!(options, ordered);
        assert_eq!(hash_of(&options), hash_of(&ordered));
        assert_ne!(options, SessionCompilationOptions::new());
    }

    #[test]
    fn test_session_compilation_options_with_kernel_compiler_binding() {
        let first = binding(1);
        let second = binding(2);
        let options = SessionCompilationOptions::new().with_kernel_compiler_binding(first.clone());
        let other = SessionCompilationOptions::new().with_kernel_compiler_binding(second);
        assert_eq!(options.kernel_compiler_binding(), Some(&first));
        assert_ne!(options, SessionCompilationOptions::new());
        assert_ne!(options, other);
        assert_ne!(hash_of(&options), hash_of(&other));
    }

    #[test]
    fn test_session_compilation_options_with_default_f32_dot_precision() {
        let defaults = SessionCompilationOptions::new();
        let options = defaults.clone().with_default_f32_dot_precision(DotInputPrecision::Highest);
        assert_eq!(defaults.default_f32_dot_precision(), None);
        assert_eq!(options.default_f32_dot_precision(), Some(DotInputPrecision::Highest));
        assert_ne!(hash_of(&defaults), hash_of(&options));
        assert_eq!(options.without_pjrt_compilation_options(), options);
    }

    #[test]
    fn test_session_compilation_options_with_ragged_dot_lowering_strategy() {
        let options =
            SessionCompilationOptions::new().with_ragged_dot_lowering_strategy(RaggedDotLoweringStrategy::Instruction);
        assert_eq!(options.ragged_dot_lowering_strategy(), Some(RaggedDotLoweringStrategy::Instruction));

        // An explicit default differs from leaving the strategy unset so a per-compilation override can revert a
        // session default back to `Decomposition`.
        let explicit_default = SessionCompilationOptions::new()
            .with_ragged_dot_lowering_strategy(RaggedDotLoweringStrategy::Decomposition);
        assert_ne!(explicit_default, SessionCompilationOptions::new());
        assert_ne!(hash_of(&explicit_default), hash_of(&SessionCompilationOptions::new()));
    }

    #[test]
    fn test_session_compilation_options_pjrt_compilation_options_with_overrides() {
        // Without a template, overrides layer onto default PJRT compilation options.
        let from_default = SessionCompilationOptions::new()
            .with_pjrt_compilation_option_override("only_override", OptionValue::BoolField(true))
            .pjrt_compilation_options_with_overrides();
        assert_eq!(from_default.matrix_unit_operand_precision, Precision::Default as i32);
        assert_eq!(
            from_default.environment_option_overrides.get("only_override"),
            Some(&OptionOverride { value: Some(OptionValue::BoolField(true)) }),
        );

        // With a template, overrides preserve template fields and template-only overrides while winning on collisions.
        let mut template =
            PjrtCompilationOptions { matrix_unit_operand_precision: Precision::Highest as i32, ..Default::default() };
        template
            .environment_option_overrides
            .insert("from_template".to_string(), OptionOverride { value: Some(OptionValue::BoolField(true)) });
        template
            .environment_option_overrides
            .insert("shared".to_string(), OptionOverride { value: Some(OptionValue::IntField(1)) });

        let effective = SessionCompilationOptions::new()
            .with_pjrt_compilation_options(template)
            .with_pjrt_compilation_option_override("shared", OptionValue::IntField(2))
            .with_pjrt_compilation_option_override("from_session", OptionValue::BoolField(true))
            .pjrt_compilation_options_with_overrides();
        assert_eq!(effective.matrix_unit_operand_precision, Precision::Highest as i32);
        assert_eq!(
            effective.environment_option_overrides.get("from_template"),
            Some(&OptionOverride { value: Some(OptionValue::BoolField(true)) }),
        );
        assert_eq!(
            effective.environment_option_overrides.get("shared"),
            Some(&OptionOverride { value: Some(OptionValue::IntField(2)) }),
        );
        assert_eq!(
            effective.environment_option_overrides.get("from_session"),
            Some(&OptionOverride { value: Some(OptionValue::BoolField(true)) }),
        );
    }

    #[test]
    fn test_session_compilation_options_merge() {
        let session_binding = binding(1);
        let override_binding = binding(2);
        let mut session_pjrt_options =
            PjrtCompilationOptions { matrix_unit_operand_precision: Precision::Highest as i32, ..Default::default() };
        session_pjrt_options
            .environment_option_overrides
            .insert("from_pjrt".to_string(), OptionOverride { value: Some(OptionValue::BoolField(true)) });
        session_pjrt_options
            .environment_option_overrides
            .insert("shared".to_string(), OptionOverride { value: Some(OptionValue::IntField(1)) });
        let session = SessionCompilationOptions::new()
            .with_pjrt_compilation_options(session_pjrt_options)
            .with_pjrt_compilation_option_override("shared", OptionValue::IntField(2))
            .with_pjrt_compilation_option_override("from_session", OptionValue::BoolField(true))
            .with_kernel_compiler_binding(session_binding.clone())
            .with_default_f32_dot_precision(DotInputPrecision::Highest)
            .with_ragged_dot_lowering_strategy(RaggedDotLoweringStrategy::Instruction);

        // Unset overrides inherit session settings, while explicit overrides win (including reverting to defaults).
        let empty_merged = SessionCompilationOptions::new().merge(&SessionCompilationOptions::new());
        assert_eq!(empty_merged.kernel_compiler_binding(), None);
        assert_eq!(empty_merged.ragged_dot_lowering_strategy(), None);

        let inherited = session.merge(&SessionCompilationOptions::new());
        assert_eq!(inherited.kernel_compiler_binding(), Some(&session_binding));
        assert_eq!(inherited.default_f32_dot_precision(), Some(DotInputPrecision::Highest));
        assert_eq!(inherited.ragged_dot_lowering_strategy(), Some(RaggedDotLoweringStrategy::Instruction));

        let overridden = session.merge(
            &SessionCompilationOptions::new()
                .with_kernel_compiler_binding(override_binding.clone())
                .with_default_f32_dot_precision(DotInputPrecision::Default)
                .with_ragged_dot_lowering_strategy(RaggedDotLoweringStrategy::Decomposition),
        );
        assert_eq!(overridden.kernel_compiler_binding(), Some(&override_binding));
        assert_eq!(overridden.default_f32_dot_precision(), Some(DotInputPrecision::Default));
        assert_eq!(overridden.ragged_dot_lowering_strategy(), Some(RaggedDotLoweringStrategy::Decomposition));

        // Option overrides without a PJRT template layer on top of session options.
        let layered = session
            .merge(
                &SessionCompilationOptions::new()
                    .with_pjrt_compilation_option_override("shared", OptionValue::IntField(3)),
            )
            .pjrt_compilation_options_with_overrides();
        assert_eq!(layered.matrix_unit_operand_precision, Precision::Highest as i32);
        assert_eq!(
            layered.environment_option_overrides.get("from_pjrt"),
            Some(&OptionOverride { value: Some(OptionValue::BoolField(true)) }),
        );
        assert_eq!(
            layered.environment_option_overrides.get("shared"),
            Some(&OptionOverride { value: Some(OptionValue::IntField(3)) }),
        );
        assert_eq!(
            layered.environment_option_overrides.get("from_session"),
            Some(&OptionOverride { value: Some(OptionValue::BoolField(true)) }),
        );

        // Providing `pjrt_compilation_options` replaces the session PJRT template and session overrides as a whole.
        let replaced = session
            .merge(
                &SessionCompilationOptions::new()
                    .with_pjrt_compilation_options(PjrtCompilationOptions {
                        compile_portable_executable: true,
                        ..Default::default()
                    })
                    .with_pjrt_compilation_option_override("override_only", OptionValue::BoolField(true)),
            )
            .pjrt_compilation_options_with_overrides();
        assert!(replaced.compile_portable_executable);
        assert_eq!(replaced.matrix_unit_operand_precision, Precision::Default as i32);
        assert_eq!(replaced.environment_option_overrides.get("from_session"), None);
        assert_eq!(
            replaced.environment_option_overrides.get("override_only"),
            Some(&OptionOverride { value: Some(OptionValue::BoolField(true)) }),
        );

        // Merging preserves canonical equality and hashing for option overrides.
        let first_merged = SessionCompilationOptions::new()
            .with_pjrt_compilation_option_override("first", OptionValue::BoolField(true))
            .merge(
                &SessionCompilationOptions::new()
                    .with_pjrt_compilation_option_override("second", OptionValue::IntField(2)),
            );
        let second_merged = SessionCompilationOptions::new()
            .with_pjrt_compilation_option_override("second", OptionValue::IntField(2))
            .with_pjrt_compilation_option_override("first", OptionValue::BoolField(true));
        assert_eq!(first_merged, second_merged);
        assert_eq!(hash_of(&first_merged), hash_of(&second_merged));
    }

    #[test]
    fn test_compilation_options_new() {
        let mesh = device_mesh_2x2();
        let options = CompilationOptions::new(mesh.clone());
        assert_eq!(options.mesh(), &mesh);
        assert_eq!(options.input_shardings(), None);
        assert_eq!(options.output_shardings(), None);
        assert!(options.automatic_input_layouts().is_empty());
        assert!(options.automatic_output_layouts().is_empty());
        assert_eq!(options.input_placements(), None);
        assert_eq!(options.capture_placements(), None);
        assert_eq!(options.unread_inputs(), None);
        assert_eq!(options.donation_flags(), None);
        assert!(!options.keep_unused());
        assert_eq!(options.feedback_directed_profile(), None);
        assert_eq!(options.profile_guided_optimization(), None);
        assert_eq!(options.input_extent_bucketing(), None);
        assert_eq!(options.session_compilation_options(), &SessionCompilationOptions::new());
        assert_eq!(options.pjrt_compilation_options(), None);
        assert_eq!(options.pjrt_compilation_option_overrides().count(), 0);
        assert_eq!(options.kernel_compiler_binding(), None);
        assert_eq!(options.ragged_dot_lowering_strategy(), None);
    }

    #[test]
    fn test_compilation_options_with_input_shardings() {
        let mesh = device_mesh_2x2();
        let sharding = Sharding::new(mesh.logical_mesh().clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let options = CompilationOptions::new(mesh).with_input_shardings(vec![sharding.clone()]);
        assert_eq!(options.input_shardings(), Some([sharding].as_slice()));
        assert_eq!(options.output_shardings(), None);
    }

    #[test]
    fn test_compilation_options_with_output_shardings() {
        let mesh = device_mesh_2x2();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let options = CompilationOptions::new(mesh).with_output_shardings(vec![sharding.clone()]);
        assert_eq!(options.output_shardings(), Some([sharding].as_slice()));
        assert_eq!(options.input_shardings(), None);
    }

    #[test]
    fn test_compilation_options_with_automatic_input_layouts() {
        let options = CompilationOptions::new(device_mesh_2x2()).with_automatic_input_layouts(vec![true, false]);
        assert_eq!(options.automatic_input_layouts(), &[true, false]);
        assert!(options.automatic_output_layouts().is_empty());
    }

    #[test]
    fn test_compilation_options_with_automatic_output_layouts() {
        let options = CompilationOptions::new(device_mesh_2x2()).with_automatic_output_layouts(vec![false, true]);
        assert_eq!(options.automatic_output_layouts(), &[false, true]);
        assert!(options.automatic_input_layouts().is_empty());
    }

    #[test]
    fn test_compilation_options_with_input_placements() {
        let mesh = device_mesh_2x2();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let placements: Arc<[Option<Sharding>]> = Arc::from([Some(sharding.clone()), None]);
        let options = CompilationOptions::new(mesh).with_input_placements(placements);
        assert_eq!(options.input_placements(), Some([Some(sharding), None].as_slice()));
        assert_eq!(options.capture_placements(), None);
    }

    #[test]
    fn test_compilation_options_with_capture_placements() {
        let mesh = device_mesh_2x2();
        let sharding = Sharding::replicated(mesh.logical_mesh().clone(), 1);
        let placements: Arc<[Option<Sharding>]> = Arc::from([None, Some(sharding.clone())]);
        let options = CompilationOptions::new(mesh).with_capture_placements(placements);
        assert_eq!(options.capture_placements(), Some([None, Some(sharding)].as_slice()));
        assert_eq!(options.input_placements(), None);
    }

    #[test]
    fn test_compilation_options_with_unread_inputs() {
        let unread: Arc<[bool]> = Arc::from([false, true]);
        let options = CompilationOptions::new(device_mesh_2x2()).with_unread_inputs(unread);
        assert_eq!(options.unread_inputs(), Some([false, true].as_slice()));
    }

    #[test]
    fn test_compilation_options_with_donation_flags() {
        let single = CompilationOptions::new(device_mesh_2x2()).with_donation_flags(true);
        assert_eq!(single.donation_flags(), Some([true].as_slice()));

        let nested = CompilationOptions::new(device_mesh_2x2()).with_donation_flags((true, (false, true)));
        assert_eq!(nested.donation_flags(), Some([true, false, true].as_slice()));
    }

    #[test]
    fn test_compilation_options_with_keep_unused() {
        let options = CompilationOptions::new(device_mesh_2x2()).with_keep_unused(true);
        assert!(options.keep_unused());
        assert!(!options.with_keep_unused(false).keep_unused());
    }

    #[test]
    fn test_compilation_options_with_feedback_directed_profile() {
        let profile = FeedbackDirectedProfile::new(vec![1, 2, 3]);
        let options = CompilationOptions::new(device_mesh_2x2()).with_feedback_directed_profile(profile.clone());
        assert_eq!(options.feedback_directed_profile(), Some(&profile));
    }

    #[test]
    fn test_compilation_options_with_profile_guided_optimization() {
        let policy = ProfileGuidedOptimizationOptions::new(2, 3).unwrap();
        let options = CompilationOptions::new(device_mesh_2x2());
        let guided = options.clone().with_profile_guided_optimization(policy);
        assert_eq!(guided.profile_guided_optimization(), Some(policy));
        assert_ne!(guided, options);
        assert_eq!(hash_of(&guided), hash_of(&options.with_profile_guided_optimization(policy)));
    }

    #[test]
    fn test_compilation_options_with_input_extent_bucketing() {
        let bucketing = InputExtentBucketing::every_axis(ExtentBucketing::PowerOfTwo);
        let options = CompilationOptions::new(device_mesh_2x2()).with_input_extent_bucketing(bucketing.clone());
        assert_eq!(options.input_extent_bucketing(), Some(&bucketing));
    }

    #[test]
    fn test_compilation_options_with_session_compilation_options() {
        let pjrt_options =
            PjrtCompilationOptions { matrix_unit_operand_precision: Precision::Highest as i32, ..Default::default() };
        let compiler_binding = binding(1);
        let session_options = SessionCompilationOptions::new()
            .with_pjrt_compilation_options(pjrt_options.clone())
            .with_pjrt_compilation_option_override("xla_cpu_enable_fast_math", OptionValue::BoolField(false))
            .with_kernel_compiler_binding(compiler_binding.clone())
            .with_ragged_dot_lowering_strategy(RaggedDotLoweringStrategy::Instruction);
        let options =
            CompilationOptions::new(device_mesh_2x2()).with_session_compilation_options(session_options.clone());
        assert_eq!(options.session_compilation_options(), &session_options);
        assert_eq!(options.pjrt_compilation_options(), Some(&pjrt_options));
        assert_eq!(
            options.pjrt_compilation_option_overrides().collect::<Vec<_>>(),
            vec![("xla_cpu_enable_fast_math", &OptionValue::BoolField(false))],
        );
        assert_eq!(options.kernel_compiler_binding(), Some(&compiler_binding));
        assert_eq!(options.ragged_dot_lowering_strategy(), Some(RaggedDotLoweringStrategy::Instruction));
    }

    #[test]
    fn test_compilation_options_with_pjrt_compilation_options() {
        let pjrt_options =
            PjrtCompilationOptions { matrix_unit_operand_precision: Precision::Highest as i32, ..Default::default() };
        let options = CompilationOptions::new(device_mesh_2x2());
        let configured = options.clone().with_pjrt_compilation_options(pjrt_options.clone());
        assert_eq!(configured.pjrt_compilation_options(), Some(&pjrt_options));
        assert_ne!(configured, options);
        assert_ne!(hash_of(&configured), hash_of(&options));

        // Explicit default options still differ from leaving the session template active.
        assert_ne!(options.clone().with_pjrt_compilation_options(PjrtCompilationOptions::default()), options);

        // PJRT compilation option overrides are kept separately from the template that they are added to.
        let overridden =
            configured.clone().with_pjrt_compilation_option_override("first", OptionValue::BoolField(true));
        assert_eq!(overridden.pjrt_compilation_options(), Some(&pjrt_options));
        assert_ne!(overridden, configured);
    }

    #[test]
    fn test_compilation_options_with_pjrt_compilation_option_override() {
        let options = CompilationOptions::new(device_mesh_2x2())
            .with_pjrt_compilation_option_override("second", OptionValue::IntField(2))
            .with_pjrt_compilation_option_override("first", OptionValue::BoolField(true))
            .with_pjrt_compilation_option_override(String::from("second"), OptionValue::StringField("3".to_string()));
        assert_eq!(
            options.pjrt_compilation_option_overrides().collect::<Vec<_>>(),
            vec![("first", &OptionValue::BoolField(true)), ("second", &OptionValue::StringField("3".to_string()))],
        );
        assert_eq!(options.pjrt_compilation_options(), None);

        let ordered = CompilationOptions::new(device_mesh_2x2())
            .with_pjrt_compilation_option_override("first", OptionValue::BoolField(true))
            .with_pjrt_compilation_option_override("second", OptionValue::StringField("3".to_string()));
        assert_eq!(options, ordered);
        assert_eq!(hash_of(&options), hash_of(&ordered));
    }

    #[test]
    fn test_compilation_options_with_kernel_compiler_binding() {
        let compiler_binding = binding(1);
        let options = CompilationOptions::new(device_mesh_2x2()).with_kernel_compiler_binding(compiler_binding.clone());
        assert_eq!(options.kernel_compiler_binding(), Some(&compiler_binding));
    }

    #[test]
    fn test_compilation_options_with_default_f32_dot_precision() {
        let options = CompilationOptions::new(device_mesh_2x2());
        let precise = options.clone().with_default_f32_dot_precision(DotInputPrecision::Highest);
        assert_eq!(options.default_f32_dot_precision(), None);
        assert_eq!(precise.default_f32_dot_precision(), Some(DotInputPrecision::Highest));
        assert_ne!(hash_of(&options), hash_of(&precise));
    }

    #[test]
    fn test_compilation_options_with_ragged_dot_lowering_strategy() {
        let options = CompilationOptions::new(device_mesh_2x2())
            .with_ragged_dot_lowering_strategy(RaggedDotLoweringStrategy::Instruction);
        assert_eq!(options.ragged_dot_lowering_strategy(), Some(RaggedDotLoweringStrategy::Instruction));
    }

    #[test]
    fn test_compilation_options_hash() {
        let options = CompilationOptions::new(device_mesh_2x2());
        let donated = options.clone().with_donation_flags(true);
        assert_eq!(hash_of(&options), hash_of(&options.clone()));
        assert_eq!(hash_of(&donated), hash_of(&options.clone().with_donation_flags(true)));
        assert_ne!(donated, options);
        assert_ne!(hash_of(&donated), hash_of(&options));

        let entries = HashMap::from([(donated.clone(), "donated")]);
        assert_eq!(entries.get(&options.clone().with_donation_flags(true)), Some(&"donated"));
        assert_eq!(entries.get(&options), None);

        // Input and output layout requests hash into distinct fields.
        let input_layouts = options.clone().with_automatic_input_layouts(vec![true, false]);
        let output_layouts = options.clone().with_automatic_output_layouts(vec![true, false]);
        assert_ne!(hash_of(&input_layouts), hash_of(&output_layouts));
        assert_ne!(hash_of(&input_layouts), hash_of(&options));
        assert_ne!(hash_of(&output_layouts), hash_of(&options));

        // Keeping unused inputs changes the executable, so it participates in equality and hashing.
        let kept = options.clone().with_keep_unused(true);
        assert_eq!(kept, options.clone().with_keep_unused(true));
        assert_eq!(hash_of(&kept), hash_of(&options.clone().with_keep_unused(true)));
        assert_ne!(kept, options);
        assert_ne!(hash_of(&kept), hash_of(&options));

        // Distinct override values produce distinct hashes.
        let fast_math_enabled =
            options.clone().with_pjrt_compilation_option_override("first", OptionValue::BoolField(true));
        let fast_math_disabled =
            options.clone().with_pjrt_compilation_option_override("first", OptionValue::BoolField(false));
        assert_ne!(fast_math_enabled, fast_math_disabled);
        assert_ne!(hash_of(&fast_math_enabled), hash_of(&fast_math_disabled));

        // `unread_inputs` is excluded from `Hash` because it is only used for one-shot eager call lowering.
        let unread = options.clone().with_unread_inputs(Arc::from([true]));
        assert_ne!(unread, options);
        assert_eq!(hash_of(&unread), hash_of(&options));
    }

    #[test]
    fn test_client_supports_shardy() {
        let first = cpu_client(1);
        let second = cpu_client(2);
        let first_entry = ClientCompilationProbeCache::for_client(first);
        assert!(Arc::ptr_eq(&first_entry, &ClientCompilationProbeCache::for_client(first)));
        assert!(!Arc::ptr_eq(&first_entry, &ClientCompilationProbeCache::for_client(second)));
        assert_eq!(first.supports_shardy(), Ok(true));
        assert_eq!(*first_entry.shardy.lock().unwrap(), Some(true));
    }

    #[test]
    fn test_client_resolve_shardy_debug_options() {
        let client = cpu_client(1);

        // Without executable build options, Shardy, multiple partitions, or unset debug options, nothing changes.
        let mut without_build_options = PjrtCompilationOptions::default();
        client.resolve_shardy_debug_options(&mut without_build_options);
        assert_eq!(without_build_options.executable_build_options, None);

        let mut single_partition = PjrtCompilationOptions {
            executable_build_options: Some(ExecutableCompilationOptions {
                use_shardy_partitioner: true,
                partition_count: 1,
                ..Default::default()
            }),
            ..Default::default()
        };
        client.resolve_shardy_debug_options(&mut single_partition);
        assert_eq!(single_partition.executable_build_options.unwrap().debug_options, None);

        let mut without_shardy = PjrtCompilationOptions {
            executable_build_options: Some(ExecutableCompilationOptions {
                use_shardy_partitioner: false,
                partition_count: 2,
                ..Default::default()
            }),
            ..Default::default()
        };
        client.resolve_shardy_debug_options(&mut without_shardy);
        assert_eq!(without_shardy.executable_build_options.unwrap().debug_options, None);

        let explicit_debug_options = DebugOptions { xla_cpu_enable_fast_math: Some(false), ..Default::default() };
        let mut with_explicit_debug_options = PjrtCompilationOptions {
            executable_build_options: Some(ExecutableCompilationOptions {
                use_shardy_partitioner: true,
                partition_count: 2,
                debug_options: Some(explicit_debug_options.clone()),
                ..Default::default()
            }),
            ..Default::default()
        };
        client.resolve_shardy_debug_options(&mut with_explicit_debug_options);
        assert_eq!(
            with_explicit_debug_options.executable_build_options.unwrap().debug_options,
            Some(explicit_debug_options),
        );

        // An override disabling HLO sharding V3 skips populating debug options.
        let mut disabled_v3 = PjrtCompilationOptions {
            environment_option_overrides: [(
                "xla_enable_hlo_sharding_v3".to_string(),
                OptionOverride { value: Some(OptionValue::BoolField(false)) },
            )]
            .into_iter()
            .collect(),
            executable_build_options: Some(ExecutableCompilationOptions {
                use_shardy_partitioner: true,
                partition_count: 2,
                ..Default::default()
            }),
            ..Default::default()
        };
        client.resolve_shardy_debug_options(&mut disabled_v3);
        assert_eq!(disabled_v3.executable_build_options.unwrap().debug_options, None);

        // Requesting HLO sharding V3 via boolean or `"True"` string populates the probed defaults with V3 enabled.
        for value in [OptionValue::BoolField(true), OptionValue::StringField("True".to_string())] {
            let mut options = PjrtCompilationOptions {
                environment_option_overrides: [(
                    "xla_enable_hlo_sharding_v3".to_string(),
                    OptionOverride { value: Some(value) },
                )]
                .into_iter()
                .collect(),
                executable_build_options: Some(ExecutableCompilationOptions {
                    use_shardy_partitioner: true,
                    partition_count: 2,
                    ..Default::default()
                }),
                ..Default::default()
            };
            client.resolve_shardy_debug_options(&mut options);
            let debug_options = options.executable_build_options.unwrap().debug_options.unwrap();
            assert_eq!(debug_options.xla_enable_hlo_sharding_v3, Some(true));
        }
        assert!(ClientCompilationProbeCache::for_client(client).defaults.get().is_some());
    }

    #[test]
    fn test_pjrt_compilation_options_for_program() {
        let devices = [Device::new(3, 0), Device::new(1, 0)];
        let base =
            PjrtCompilationOptions { matrix_unit_operand_precision: Precision::Highest as i32, ..Default::default() };

        // Static programs compile as one replica that Shardy partitions over the devices, in the provided order.
        let options = base.for_program(&devices, true, None);
        assert_eq!(options.matrix_unit_operand_precision, Precision::Highest as i32);
        assert_eq!(options.profile_version, 0);
        assert_eq!(
            options.executable_build_options,
            Some(ExecutableCompilationOptions {
                device_ordinal: -1,
                replica_count: 1,
                partition_count: 2,
                use_spmd_partitioning: true,
                use_shardy_partitioner: true,
                device_assignment: Some(DeviceAssignment {
                    replica_count: 1,
                    computation_count: 2,
                    computation_devices: vec![
                        ComputationDeviceAssignment { replica_device_ids: vec![3] },
                        ComputationDeviceAssignment { replica_device_ids: vec![1] },
                    ],
                }),
                ..Default::default()
            }),
        );

        // Bounded dynamic programs compile as one computation with one replica per device.
        let options = base.for_program(&devices, false, None);
        assert_eq!(
            options.executable_build_options,
            Some(ExecutableCompilationOptions {
                device_ordinal: -1,
                replica_count: 2,
                partition_count: 1,
                device_assignment: Some(DeviceAssignment {
                    replica_count: 2,
                    computation_count: 1,
                    computation_devices: vec![ComputationDeviceAssignment { replica_device_ids: vec![3, 1] }],
                }),
                ..Default::default()
            }),
        );

        // Portable executables are compiled for no particular device, so they are not pinned.
        let portable = PjrtCompilationOptions { compile_portable_executable: true, ..Default::default() };
        let options = portable.for_program(&devices[..1], true, None);
        assert_eq!(options.executable_build_options.unwrap().device_assignment, None);

        // Supplying a feedback-directed profile attaches its payload bytes and profile version.
        let profile = FeedbackDirectedProfile::new(vec![1, 2, 3, 4]).with_version(7);
        let profiled = base.for_program(&devices, true, Some(&profile));
        assert_eq!(profiled.executable_build_options.unwrap().fdo_profile, vec![1, 2, 3, 4]);
        assert_eq!(profiled.profile_version, 7);
    }

    #[test]
    fn test_pjrt_compilation_options_encode_canonical() {
        let mut first = PjrtCompilationOptions::default();
        first.environment_option_overrides.insert("second".to_string(), OptionOverride::default());
        first.environment_option_overrides.insert("first".to_string(), OptionOverride::default());
        first.executable_build_options = Some(ExecutableCompilationOptions {
            debug_options: Some(DebugOptions {
                xla_backend_extra_options: [("z".to_string(), "2".to_string()), ("a".to_string(), "1".to_string())]
                    .into_iter()
                    .collect(),
                ..DebugOptions::default()
            }),
            ..ExecutableCompilationOptions::default()
        });

        let mut second = PjrtCompilationOptions::default();
        second.environment_option_overrides.insert("first".to_string(), OptionOverride::default());
        second.environment_option_overrides.insert("second".to_string(), OptionOverride::default());
        second.executable_build_options = Some(ExecutableCompilationOptions {
            debug_options: Some(DebugOptions {
                xla_backend_extra_options: [("a".to_string(), "1".to_string()), ("z".to_string(), "2".to_string())]
                    .into_iter()
                    .collect(),
                ..DebugOptions::default()
            }),
            ..ExecutableCompilationOptions::default()
        });

        let mut third = second.clone();
        third.environment_option_overrides.insert("third".to_string(), OptionOverride::default());

        assert_eq!(first.encode_canonical(), second.encode_canonical());
        assert_ne!(first.encode_canonical(), third.encode_canonical());
        assert_ne!(first.encode_canonical(), PjrtCompilationOptions::default().encode_canonical());
    }

    #[test]
    fn test_pjrt_compilation_options_encode_persistent() {
        let baseline = PjrtCompilationOptions {
            executable_build_options: Some(ExecutableCompilationOptions {
                debug_options: Some(DebugOptions::default()),
                ..ExecutableCompilationOptions::default()
            }),
            ..PjrtCompilationOptions::default()
        };
        let dumping = PjrtCompilationOptions {
            environment_option_overrides: [
                (
                    "xla_dump_to".to_string(),
                    OptionOverride { value: Some(OptionValue::StringField("/tmp/second".to_string())) },
                ),
                (
                    "xla_dump_include_timestamp".to_string(),
                    OptionOverride { value: Some(OptionValue::BoolField(true)) },
                ),
            ]
            .into_iter()
            .collect(),
            executable_build_options: Some(ExecutableCompilationOptions {
                debug_options: Some(DebugOptions {
                    xla_dump_to: Some("/tmp/first".to_string()),
                    xla_dump_hlo_as_text: Some(true),
                    xla_force_host_platform_device_count: Some(8),
                    xla_gpu_cuda_data_dir: Some("/usr/local/cuda".to_string()),
                    ..DebugOptions::default()
                }),
                ..ExecutableCompilationOptions::default()
            }),
            ..PjrtCompilationOptions::default()
        };

        // Options that only write diagnostics, name local paths, or set the host device count change the exact
        // encoding but not the persistent one, which otherwise equals the exact encoding.
        assert_ne!(baseline.encode_canonical(), dumping.encode_canonical());
        assert_eq!(baseline.encode_persistent(false), dumping.encode_persistent(false));
        assert_eq!(baseline.encode_persistent(false), baseline.encode_canonical());

        // Options that change generated code change the persistent encoding, as debug options and as overrides.
        let command_buffers = PjrtCompilationOptions {
            executable_build_options: Some(ExecutableCompilationOptions {
                debug_options: Some(DebugOptions { xla_gpu_enable_command_buffer: vec![1], ..DebugOptions::default() }),
                ..ExecutableCompilationOptions::default()
            }),
            ..PjrtCompilationOptions::default()
        };
        let fast_math = PjrtCompilationOptions {
            environment_option_overrides: [(
                "xla_cpu_enable_fast_math".to_string(),
                OptionOverride { value: Some(OptionValue::BoolField(true)) },
            )]
            .into_iter()
            .collect(),
            executable_build_options: Some(ExecutableCompilationOptions {
                debug_options: Some(DebugOptions::default()),
                ..ExecutableCompilationOptions::default()
            }),
            ..PjrtCompilationOptions::default()
        };
        assert_ne!(baseline.encode_persistent(false), command_buffers.encode_persistent(false));
        assert_ne!(baseline.encode_persistent(false), fast_math.encode_persistent(false));
    }

    #[test]
    fn test_pjrt_compilation_options_encode_persistent_positional_devices() {
        let base = PjrtCompilationOptions::default();
        let first_devices = [Device::new(0, 0), Device::new(1, 0)];
        let second_devices = [Device::new(3, 0), Device::new(2, 0)];
        let three_devices = [Device::new(0, 0), Device::new(1, 0), Device::new(2, 0)];

        let shardy_first = base.for_program(&first_devices, true, None);
        let shardy_second = base.for_program(&second_devices, true, None);
        let shardy_three = base.for_program(&three_devices, true, None);
        let replicas_first = base.for_program(&first_devices, false, None);
        let replicas_second = base.for_program(&second_devices, false, None);

        // Positional encodings identify the devices of an assignment by position, so that assignments to other
        // devices share them while the identifiers that the exact encoding keeps tell them apart.
        assert_ne!(shardy_first.encode_canonical(), shardy_second.encode_canonical());
        assert_ne!(shardy_first.encode_persistent(false), shardy_second.encode_persistent(false));
        assert_eq!(shardy_first.encode_persistent(true), shardy_second.encode_persistent(true));
        assert_eq!(replicas_first.encode_persistent(true), replicas_second.encode_persistent(true));

        // The replica and computation structure and the device count remain part of the positional encoding.
        assert_ne!(shardy_first.encode_persistent(true), replicas_first.encode_persistent(true));
        assert_ne!(shardy_first.encode_persistent(true), shardy_three.encode_persistent(true));
    }
}
