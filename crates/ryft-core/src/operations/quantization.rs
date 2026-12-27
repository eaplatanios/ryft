//! Block-scaled (i.e., microscaling) quantization through [`BlockQuantize`], [`BlockDequantize`], [`ScaledDot`], and
//! [`BlockScaledDot`]. [`BlockQuantize`] represents a floating-point array as a [`BlockQuantizedValue`] with narrow
//! elements, block scales, and an optional global scale. [`BlockDequantize`] reconstructs its values at a chosen
//! precision, and [`ScaledDotOperation`] contracts such element and scale pairs as a generalized dot product of their
//! dequantized values. Together they cover the `NVFP4` format and the [Open Compute Project Microscaling Formats](
//! https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) (e.g., `MXFP8`) that low
//! precision matrix units consume natively.
//!
//! [`BlockQuantize`] and [`BlockDequantize`] compose existing operations and inherit their transform rules.
//! [`ScaledDotOperation`] supports eager arrays, staged programs, array IR projections, partial evaluation, and
//! batching, and it intentionally has no differentiation rule. The XLA backend lowers it to cuDNN's block-scaled matrix
//! product on CUDA where cuDNN supports the call and to the `xla.scaled_dot` composite otherwise. [`block_scaled_dot`]
//! creates the differentiable training entry point, the analogue of `jax.nn.scaled_dot_general`, which quantizes
//! unquantized inputs in its primal and implements both the JAX gradient policies and the `NVFP4` training recipe of
//! NVIDIA (i.e., current global scaling, stochastic gradient rounding, random Hadamard transforms of the weight
//! gradient inputs, and 16×16 weight scale tiles). It also covers recipes with one global scale per group of values
//! (e.g., per row), with other [`BlockScaleRule`]s, and with backward passes that keep only the quantized forward
//! inputs (refer to [`BlockScaledDotResidualPolicy`]). For row-sharded `NVFP4` weights,
//! [`parallel_block_scaled_dot`] quantizes each shard before gathering the encoded weights.
//!
//! # Example
//!
//! ```rust
//! # use ryft_core::{Array, BlockQuantize, DataType, DotDimensionNumbers, ProgramError, ScaledDot};
//! # fn main() -> Result<(), ProgramError> {
//! let input = Array::matrix(1, 8, vec![3.0f32, 1.5, 0.5, 6.0, 0.5, 1.0, 0.25, 1.5])?;
//! let quantized = input.block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN)?;
//! assert_eq!(quantized.scales.to_f64s(), vec![1.0, 0.25]);
//! let dimensions = DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new());
//! let product = quantized.scaled_dot(&quantized, Some(&dimensions), Some(DataType::F32))?;
//! assert_eq!(product.to_f64s(), vec![51.0625]);
//! # Ok(())
//! # }
//! ```

use std::fmt::Display;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use ryft_macros::{Parameterized, capability};

use crate::arrays::{
    ArrayBatch, ArrayBatchingPolicy, ArrayExtentBatchingPolicy, ArrayIrType, ArrayMemberType, ArrayType, DataType,
    Dimension, DimensionType, Shape, Sharding, ShardingDimension,
};
use crate::axes::{Axes, Axis};
use crate::batching::{
    BatchAxis, BatchableOperation, BatchingContext, BatchingDriver, BatchingError, InterpretableBatchableOperation,
};
use crate::contexts::{Context, Domain, StagingContext};
use crate::differentiation::{
    DifferentiableOperation, DifferentiableType, DifferentiationContext, DifferentiationDriver, DifferentiationDual,
    DifferentiationError, DifferentiationPolicy,
};
use crate::interpretation::{InterpretableOperation, InterpretationDriver, MemberInterpretableOperation};
use crate::macros::{check_count, impl_non_transposable_operation};
use crate::operations::Capability;
use crate::operations::arithmetic::{Abs, Add, Div, Mul, MulOperation, Rem, Sub};
use crate::operations::assertions::Assert;
use crate::operations::collectives::CollectiveAxes;
use crate::operations::collectives::parallel_all_gather::ParallelAllGather;
use crate::operations::collectives::parallel_reduce::ParallelReduce;
use crate::operations::collectives::parallel_sum_scatter::ParallelSumScatter;
use crate::operations::collectives::parallel_vary::{
    ManualVariationAlignment, ParallelVaryOperation, manual_variation_axes, vary_over_missing_manual_axes,
};
use crate::operations::comparisons::{Compare, ComparisonDirection};
use crate::operations::composites::builders::{Composite, CompositeCallContext, composite};
use crate::operations::composites::configurations::{CompositeVjp, DefaultJvp, SymbolicZeroVjp};
use crate::operations::composites::rules::definitions::CustomRuleDefinition;
use crate::operations::constants::constant::DimensionConstant;
use crate::operations::constants::fill::{DynamicFill, Fill};
use crate::operations::constants::iota::Iota;
use crate::operations::control_flow::select::Select;
use crate::operations::dimensions::dimension_maximum::DimensionMaximum;
use crate::operations::dimensions::dimension_size::DimensionSize;
use crate::operations::dot::{
    Dot, DotDimensionNumbers, DotPrecision, infer_dot_output_type, validate_common_mapped_dimension,
};
use crate::operations::extrema::Clamp;
use crate::operations::logical::And;
use crate::operations::manipulation::broadcasting::{Broadcast, DynamicBroadcast};
use crate::operations::manipulation::conversions::{ConvertElementType, ReducePrecision};
use crate::operations::manipulation::reshaping::{DynamicReshape, Reshape};
use crate::operations::manipulation::transposition::Transpose;
use crate::operations::random::{Random, RandomAlgorithm, RandomState};
use crate::operations::reductions::{Reduce, ReductionKind};
use crate::operations::rounding::{Floor, Round};
use crate::parameters::{Parameter, Parameterized};
use crate::partial::PartiallyEvaluatableOperation;
use crate::programs::{
    MaybeZero, Operation, OperationFormatter, ProgramError, RegionInterface, TypeError, Typed, Value,
    ValueDirectDispatch, ValueDomainDispatch, ValueProjection,
};
use crate::tracing::{DomainTracer, DomainTracingContext};

/// Block-quantized representation of a value, consisting of narrow elements, one scale per block, and an optional
/// global scale. [`BlockQuantize`] produces this representation and [`BlockDequantize`] reconstructs its values as
/// `elements * expand(scales) * global_scale`, where an absent global scale is `1`. Block axes and reconstruction
/// precision are explicit inputs of [`BlockDequantize::block_dequantize`]. The representation imposes no rank or
/// contraction layout, and consuming operations validate the element types, shapes, and scaling requirements.
///
/// A global scale is either one scale for the whole value (i.e., a rank-0 array) or a _grouped_ global scale, which
/// has the rank of the elements and, along every dimension, either the extent of the elements or the extent one. It
/// broadcasts to the elements, so that every group of values that share all of its indices has its own scale (e.g.,
/// one scale per row of a matrix with the shape `[rows, 1]`).
///
/// The parameter type can be an array value, a tracer, or a type descriptor, so this representation can be traced
/// and transformed as a [`Parameterized`] structure, including its global scale when present.
#[derive(Clone, Debug, PartialEq, Parameterized)]
pub struct BlockQuantizedValue<P: Parameter> {
    /// Quantized elements, with the shape of the unquantized value.
    pub elements: P,

    /// Scale array with one value per block and the same rank as [`Self::elements`].
    pub scales: P,

    /// Optional real floating-point scale that multiplies the values after block dequantization, for the whole value
    /// or for groups of its values (refer to [`BlockQuantizedValue`]).
    pub global_scale: Option<P>,
}

impl<P: Parameter> BlockQuantizedValue<P> {
    /// Creates a [`BlockQuantizedValue`] without a global scale. Consuming operations validate its inputs.
    #[inline]
    pub fn new(elements: P, scales: P) -> Self {
        Self { elements, scales, global_scale: None }
    }

    /// Returns this [`BlockQuantizedValue`] with the provided global scale.
    #[inline]
    pub fn with_global_scale(mut self, global_scale: P) -> Self {
        self.global_scale = Some(global_scale);
        self
    }
}

impl<P: Parameter + Typed<Type = ArrayType>> BlockQuantizedValue<P> {
    /// Returns the output type of [`ScaledDot::scaled_dot`] without staging the contraction. A [`BlockQuantizer`] can
    /// use this type to preserve the placement of the portable product when substituting a specialized one. Both global
    /// scales contribute to the placement, even when they have rank 0.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if the contraction or its global scaling has incompatible types or placements.
    pub fn scaled_dot_output_type(
        &self,
        rhs: &Self,
        dimensions: Option<&DotDimensionNumbers>,
        accumulation_type: Option<DataType>,
    ) -> Result<ArrayType, ProgramError> {
        let output = validate_scaled_dot_inputs(self, rhs, dimensions, accumulation_type)?;
        if self.global_scale.is_none() && rhs.global_scale.is_none() {
            return Ok(output);
        }

        if output.static_shape().is_none() {
            return Err(TypeError::invalid(format!(
                "`{SCALED_DOT_OPERATION_NAME}` homogeneous global scaling requires a static output shape; \
                 use array IR values for dynamic extents",
            ))
            .into());
        }

        let multiply = |lhs: &ArrayType, rhs: &ArrayType| {
            let inputs = align_scaled_dot_types(vec![lhs.clone(), rhs.clone()])?;
            Ok::<_, ProgramError>(MulOperation::<ArrayType>::new().infer_output_types(&inputs, &[])?.remove(0))
        };

        let data_type = output.data_type();
        let grouped = [self, rhs]
            .into_iter()
            .any(|side| side.global_scale.as_ref().is_some_and(|scale| scale.r#type().rank() != 0));
        if grouped {
            let types = |side: &Self| BlockQuantizedValue {
                elements: side.elements.r#type().into_owned(),
                scales: side.scales.r#type().into_owned(),
                global_scale: side.global_scale.as_ref().map(|scale| scale.r#type().into_owned()),
            };

            let dimensions = match dimensions {
                Some(dimensions) => dimensions.clone(),
                None => ScaledDotOperation::default_dimensions(self.elements.r#type().rank())?,
            };

            let result = apply_grouped_scales(&types(self), &types(rhs), &dimensions, output, multiply)?;
            return Ok(result.with_data_type(data_type));
        }

        let scale = match (&self.global_scale, &rhs.global_scale) {
            (Some(lhs), Some(rhs)) => multiply(&lhs.r#type(), &rhs.r#type())?,
            (Some(scale), None) | (None, Some(scale)) => scale.r#type().into_owned(),
            (None, None) => unreachable!(),
        };

        Ok(multiply(&output, &scale)?.with_data_type(data_type))
    }
}

impl<P: Parameter + Capability> Capability for BlockQuantizedValue<P> {
    type Universe = P::Universe;
}

/// How [`BlockScaleRule::Nvfp4`] groups blocks to compute the global scale `g` and encoder `e`.
/// Both factors use the largest magnitude `amax` in the group. They round independently at the input precision.
/// Computing `1 / g` in place of `e` can change the encoded elements.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Nvfp4GlobalScaling {
    /// Each slice fixes every index outside the block axes. For example, blocking the last axis of a matrix gives
    /// one slice per row. The input determines every scale, so callers cannot supply a global scale.
    ///
    /// The activation recipe uses `g = amax · (1 / 1536)` and `e = 1536 / amax`. The denominator `1536 = 6 · 256`
    /// keeps the largest scales of both targets (i.e., `256` and `384`) within the range of `f8e4m3fn`.
    PerSlice,

    /// Each group of slices shares one scale. Pass each group's largest magnitude in place of the global scale in
    /// [`BlockQuantize`] or [`BlockScaledDot::call`]. For weights of shape `[experts, rows, columns]`, maxima of shape
    /// `[experts, 1, 1]` give each expert its own scale. Maxima must be finite and non-negative, with extent one along
    /// every block axis. If omitted, a single maximum covers the entire input.
    ///
    /// The weight recipe uses `g = amax / 2688` and `e = 2688 / amax`, where `2688 = 6 · 448` is the product of the
    /// largest element and block scale magnitudes.
    PerGroup,
}

/// Chooses how [`BlockScaleRule::Nvfp4`] fits the largest magnitude of each block to the element range.
/// The target is approximate because the block scale itself rounds to `f8e4m3fn`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Nvfp4ScaleSelection {
    /// Target `6`, the largest finite element magnitude.
    Six,

    /// Try targets `6` and `4`. Choose `4` only if it gives a strictly smaller sum of absolute reconstruction errors
    /// over the block. A tie keeps `6`. Both candidates round to the nearest element, independent of rounding noise.
    ///
    /// The error of an input `x` with element `q`, block scale `s` and global scale `g` is `|(q · s) · g - x|`.
    /// Errors are summed in adjacent pairs as a balanced binary tree in row-major order, so the block size must
    /// be a power of two.
    FourOverSix,
}

/// Rule that derives the scale of a block from its largest magnitude in [`BlockQuantize`]. The scale data type selects
/// the recipe (refer to [`BlockQuantize`]), and this rule selects a variant of that recipe.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlockScaleRule {
    /// The rule of each recipe that [`BlockQuantize`] documents (i.e., `max_abs(block) / element_max` for `f8e4m3fn`
    /// scales, and the power of two `2^(floor(log2(max_abs(block))) - emax)` of the OCP MX specification for
    /// `f8e8m0fnu` scales, which clips the block values whose quotients exceed the largest finite element).
    #[default]
    Standard,

    /// The smallest power of two for which the largest magnitude of the block does not exceed the largest finite
    /// element (i.e., `max_abs(block) / element_max` rounded up to a power of two), so that no value of the block is
    /// clipped. It equals the [standard](Self::Standard) scale when the block maximum is at most `element_max` times
    /// that scale, and twice the standard scale otherwise. This is the rule of the `quantize` helper of JAX and of the
    /// `MXFP8` weights of models that are released in that format. It requires `f8e8m0fnu` scales.
    RoundUp,

    /// The `NVFP4` recipe with `f4e2m1fn` elements, `f8e4m3fn` block scales and a global scale derived from the
    /// largest magnitude of each slice or group. [`BlockQuantizedValue::global_scale`] stores this scale for
    /// reconstruction.
    ///
    /// Given the encoder `e` of each group and decoder `d = 1 / e`, the scale of a block for the target element `t`
    /// is `max_abs(block) · (e · (1 / t))` clamped to `448` and rounded to `f8e4m3fn`. Each input value is multiplied
    /// by `1 / (scale · d)`. Quotients saturate at the largest finite value of the input type. An all-zero group has
    /// a zero global scale and finite factors. A block whose scale rounds to zero reconstructs as zero even when
    /// non-zero values saturate to the largest finite element. The portable recipe requires `f64` division to
    /// round the scale factors accurately even on backends with approximate `f32` division.
    ///
    /// Inputs must be finite. A slice with an infinite or NaN value gets a non-finite global scale, NaN block scales
    /// and saturated elements. Backends that flush subnormal values to zero (e.g., XLA's CPU backend) can give
    /// different results for subnormal inputs and for groups whose global scales or decoders are subnormal.
    Nvfp4 {
        /// Which blocks share a global scale and how to compute it.
        global_scaling: Nvfp4GlobalScaling,

        /// Which target magnitudes to consider for each block.
        scale_selection: Nvfp4ScaleSelection,
    },
}

impl BlockScaleRule {
    /// Returns the `NVFP4` rule that compares targets four and six with the provided global scaling.
    pub const fn four_over_six(global_scaling: Nvfp4GlobalScaling) -> Self {
        Self::Nvfp4 { global_scaling, scale_selection: Nvfp4ScaleSelection::FourOverSix }
    }

    /// Returns how this rule derives its global scales from maxima, if applicable.
    fn nvfp4_global_scaling(self) -> Option<Nvfp4GlobalScaling> {
        match self {
            Self::Nvfp4 { global_scaling, .. } => Some(global_scaling),
            Self::Standard | Self::RoundUp => None,
        }
    }

    /// Validates that this rule applies to the recipe that `scale_type` selects for blocks of `block_size` elements
    /// of `element_type`.
    fn validate(
        self,
        name: &str,
        block_size: usize,
        element_type: DataType,
        scale_type: DataType,
    ) -> Result<(), TypeError> {
        match self {
            Self::Standard => Ok(()),
            Self::RoundUp if scale_type == DataType::F8E8M0FNU => Ok(()),
            Self::RoundUp => Err(TypeError::invalid(format!(
                "`{name}` round up scales require `f8e8m0fnu` scales but got `{scale_type}` scales",
            ))),
            Self::Nvfp4 { scale_selection, .. } => {
                if scale_type != DataType::F8E4M3FN || element_type != DataType::F4E2M1FN {
                    return Err(TypeError::invalid(format!(
                        "`{name}` `NVFP4` requires `f8e4m3fn` scales and `f4e2m1fn` elements but got \
                         `{scale_type}` scales and `{element_type}` elements",
                    )));
                }
                if scale_selection == Nvfp4ScaleSelection::FourOverSix && !block_size.is_power_of_two() {
                    return Err(TypeError::invalid(format!(
                        "`{name}` four-over-six scales require a block size that is a power of two but got \
                         {block_size}",
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Name used in diagnostics for [`BlockQuantize`].
const BLOCK_QUANTIZE_NAME: &str = "block_quantize";

/// Value-level block quantization capability. [`BlockQuantize::block_quantize`] splits an `f32` or `f64` array into an
/// array of narrow elements and an array of scales with one scale per block of consecutive values along the last
/// dimension, which are the inputs that [`ScaledDot`] consumes. This supports quantizing values on the fly (e.g., a KV
/// cache) without a dedicated primitive, because the recipe composes existing operations and inherits their transform
/// rules. Both sides of a [`ScaledDot`] contraction quantized this way must contract their last dimension, which
/// [`ScaledDot::scaled_matmul`] does, while the default dimension numbers of [`ScaledDot::scaled_dot`] contract the
/// penultimate dimension of the right-hand side input. [`BlockQuantize::block_quantize_with_options`] additionally
/// places blocks along other axes, scales the input by a global scale first, and rounds stochastically. Its blocks may
/// span several axes (e.g., the 16×16 weight tiles of the `NVFP4` training recipe of NVIDIA), with one scale per tile.
///
/// The scale data type selects one of two standard microscaling recipes:
///
///   - **`f8e4m3fn` Scales (i.e., the `NVFP4` recipe of NVIDIA):** Set the scale of each block to `max_abs(block) /
///     element_max`, where `element_max` is the largest finite magnitude of the element type (e.g., `6.0` for
///     `f4e2m1fn`), so that the largest element of each block quantizes to the top of the element grid. Scales are
///     clamped to `[2^-9, 448]`, which spans the positive finite `f8e4m3fn` values, including subnormal ones. JAX does
///     not clamp from below, so blocks whose scales round to zero there divide by zero, while here they use the
///     smallest scale. For `f32` inputs the portable recipe uses `f64` division and rounds back to `f32` after
///     each division. Combining the global and block scales or using approximate division can change the code of
///     an element near a rounding midpoint.
///   - **`f8e8m0fnu` Scales (i.e., the [Open Compute Project (OCP) Microscaling (MX)](
///     https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) recipe; e.g., `MXFP8` and
///     `MXFP4`):** Set the shared scale of each block to the power of two `2^(floor(log2(max_abs(block))) - emax)`,
///     where `emax` is the largest exponent of the element type (e.g., `2` for `f4e2m1fn`, `8` for `f8e4m3fn`, and `15`
///     for `f8e5m2`), so that the largest element of each block lands in the top binade of the element type. Scales are
///     clamped to `[2^-126, 2^127]`. The upper bound is the largest `f8e8m0fnu` value, and the lower bound is the
///     smallest normal `f32` value rather than the smallest `f8e8m0fnu` value `2^-127`, so that a backend that flushes
///     subnormal values to zero cannot produce a zero scale, which `f8e8m0fnu` cannot represent.
///
/// Both recipes divide each input value by the scale of its block after narrowing that scale to the scale type, which
/// is exactly the scale that [`ScaledDotOperation`] dequantizes with. They then clamp the quotients to the finite range
/// of the element type before converting them, so that dequantization reproduces the input up to the quantization error
/// of the element type and no recipe relies on the overflow behavior of a floating-point conversion. The OCP MX
/// specification prescribes that clamp for the quotients between the largest finite magnitude and `2^(emax + 1)`, and
/// in the `NVFP4` recipe it absorbs the rounding of the scales. Blocks whose values are all zero (or tiny) and blocks
/// whose values are huge use the smallest and largest scale, respectively, instead of a zero or non-finite scale.
/// Inputs must not contain NaN values, for which the results are unspecified and may differ across backends.
///
/// The power of two `2^floor(log2(max_abs(block)))` of the MX recipe keeps only the exponent bits of the block maximum,
/// so it is exact for every block maximum, including those just below a power of two. The `quantize` helper of JAX
/// instead rounds `max_abs(block) / element_max` up to a power of two, which [`BlockScaleRule::RoundUp`] selects.
/// [`BlockScaleRule::Nvfp4`] derives global scales from slice or group maxima, multiplies by reciprocal factors and
/// allows zero scales. [`Nvfp4ScaleSelection`] chooses the target magnitude independently of the global scaling.
///
/// Both recipes round their scales and elements to the grids of the narrow types arithmetically (i.e., with exact
/// power of two spacings derived from exponent bits) before converting them, so that every conversion is exact. This
/// keeps quantization intact under compilers that fold a conversion to a narrow type into a following conversion back,
/// as the XLA backend does on GPUs, where JAX places optimization barriers for the same reason. This rounding is
/// piecewise constant, so gradients through quantization are zero rather than straight-through estimates. Training
/// contractions should use [`block_scaled_dot`], whose rules define their own gradients.
///
/// Homogeneous arrays, including projected array views, require static shapes. Array IR values additionally support
/// runtime extents through dimension arithmetic and assertions. Use the parent array IR value for dynamic shapes.
/// Blanket implementations compose the required numerical and shape capabilities. Values covered by these blanket
/// implementations cannot supply another implementation of this capability.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values implement this capability for [`ArrayType`] and array IR values implement it for [`ArrayIrType`].
#[capability]
pub trait BlockQuantize<T = <Self as Capability>::Universe>: Capability + Parameter + Sized {
    /// Quantizes `self` into a [`BlockQuantizedValue`], with one scale per block of `block_size` consecutive values
    /// along the last dimension. `elements` has the shape of `self` and element type `element_type`, while `scales` has
    /// the shape of `self` with its last extent divided by `block_size` and element type `scale_type`. Refer to the
    /// documentation of [`BlockQuantize`] for the exact recipes and to [`Self::block_quantize_with_options`] for the
    /// requirements and errors.
    ///
    /// # Parameters
    ///
    ///   - `block_size`: Number of consecutive values along the last dimension that share one scale.
    ///   - `element_type`: Data type of the quantized elements.
    ///   - `scale_type`: Data type of the scales, which selects the quantization recipe.
    #[inline]
    fn block_quantize(
        &self,
        block_size: usize,
        element_type: DataType,
        scale_type: DataType,
    ) -> Result<BlockQuantizedValue<Self>, ProgramError> {
        self.block_quantize_with_options(block_size, element_type, scale_type, BlockScaleRule::Standard, -1, None, None)
    }

    /// Quantizes `self` into a [`BlockQuantizedValue`] like [`Self::block_quantize`], with blocks of `block_size`
    /// consecutive values along each of `block_axes`. A block therefore spans `block_size` values along every block
    /// axis (e.g., two block axes form `block_size × block_size` tiles). `elements` has the shape of `self`, while
    /// `scales` has the shape of `self` with the extent of every block axis divided by `block_size`.
    ///
    /// A `global_scale` divides `self` before the block scales are computed, as in the `NVFP4` recipe, which scales
    /// tensors both globally and per block, and as with the `global_scale` of the JAX `quantize` helper, so the
    /// dequantized value of an element is `element * scale * global_scale`. [`Nvfp4GlobalScaling::PerSlice`]
    /// computes one scale per slice, and [`Nvfp4GlobalScaling::PerGroup`] takes group maxima in place of global
    /// scales. The returned representation retains the global scale so that [`BlockDequantize`] reconstructs the
    /// original magnitude.
    ///
    /// Uniform `rounding_noise` samples in `[0, 1)` (e.g., drawn with [`RandomState::random_uniform`]) replace rounding
    /// to nearest (with ties to even) with stochastic rounding. Each scaled value `x` rounds to `floor(x / ulp + noise)
    /// · ulp`, where `ulp` is the spacing of the element type grid at `x`, so that it rounds up with probability equal
    /// to its distance from the grid value below it, in units of `ulp`, and quantization is unbiased within the finite
    /// range of the element type up to the rounding of the noise addition at the computation type. Results past the
    /// largest finite magnitude of the element type saturate to it.
    ///
    /// `self` must be an `f32` or `f64` array of rank at least one, `block_size` must be at least two, `block_axes`
    /// must name at least one distinct axis, and the extent of every block axis must be a positive multiple of
    /// `block_size`, because [`ScaledDot`] requires non-empty scales whose blocks have at least two values along each
    /// contracting dimension. A `global_scale` must have the data type of `self` and either rank 0 or the shape of a
    /// grouped global scale (refer to [`BlockQuantizedValue`]). For [`Nvfp4GlobalScaling::PerGroup`], each block
    /// axis of a grouped maximum must have extent one.
    ///
    /// Global scaling requires `f8e4m3fn` scales, because power of two scales already span the range of their element
    /// types (JAX likewise rejects global scales for MX formats). A `rounding_noise` array must have the data type and
    /// shape of `self`. Returns a [`ProgramError`] if these requirements are not met, if `element_type` is not one of
    /// `f4e2m1fn`, `f8e4m3fn`, and `f8e5m2`, if `scale_type` is not one of `f8e4m3fn` and `f8e8m0fnu`, if `scale_rule`
    /// does not apply to these types, block size, and global scale (refer to [`BlockScaleRule`]), or if a composed
    /// operation fails. Homogeneous arrays require static shapes. Array IR values assert unknown block extents at
    /// runtime before reshaping, and preserve dynamic non-block extents, including empty ones. Known violations are
    /// rejected before composing operations.
    ///
    /// # Parameters
    ///
    ///   - `block_size`: Number of consecutive values along each block axis that share one scale.
    ///   - `element_type`: Data type of the quantized elements.
    ///   - `scale_type`: Data type of the scales, which selects the quantization recipe.
    ///   - `scale_rule`: Rule that derives the scale of each block within that recipe.
    ///   - `block_axes`: Axes along which blocks extend. Negative axes count backward from the input rank.
    ///   - `global_scale`: Scale of each group, or its maximum magnitude for [`Nvfp4GlobalScaling::PerGroup`].
    ///   - `rounding_noise`: Optional uniform samples in `[0, 1)` that select stochastic rounding.
    fn block_quantize_with_options<A: Into<Axes>>(
        &self,
        block_size: usize,
        element_type: DataType,
        scale_type: DataType,
        scale_rule: BlockScaleRule,
        block_axes: A,
        global_scale: Option<&Self>,
        rounding_noise: Option<&Self>,
    ) -> Result<BlockQuantizedValue<Self>, ProgramError>;
}

impl<V> BlockQuantize<ArrayType> for V
where
    V: Value<Type = ArrayType>
        + Abs
        + Add
        + And
        + Broadcast
        + Clamp
        + Compare
        + ConvertElementType
        + Div
        + Floor
        + Mul
        + Reduce
        + Reshape
        + Round
        + Select
        + Sub,
    V::Domain: Fill<f64, V>,
{
    fn block_quantize_with_options<A: Into<Axes>>(
        &self,
        block_size: usize,
        element_type: DataType,
        scale_type: DataType,
        scale_rule: BlockScaleRule,
        block_axes: A,
        global_scale: Option<&Self>,
        rounding_noise: Option<&Self>,
    ) -> Result<BlockQuantizedValue<Self>, ProgramError> {
        // Every value with the capabilities used by the recipe, which include both the concrete reference `Array`
        // backend and the transform tracers, quantizes through this composition. All validation happens before the
        // first operation, so that rejected requests stage nothing.
        let input_type = self.r#type().into_owned();
        let global_scale_type = global_scale.map(|value| value.r#type().into_owned());
        let noise_type = rounding_noise.map(|value| value.r#type().into_owned());
        let (element_format, block_axes) = validate_block_quantize_inputs(
            &input_type,
            block_size,
            element_type,
            scale_type,
            scale_rule,
            block_axes.into(),
            global_scale_type.as_ref(),
            noise_type.as_ref(),
        )?;
        let Some(shape) = input_type.static_shape() else {
            return Err(TypeError::invalid(format!("`{BLOCK_QUANTIZE_NAME}` input must have a static shape")).into());
        };
        let dimensions = shape.dimensions().to_vec();
        let computation_type = input_type.data_type();

        // Splitting every block axis into a pair of `(block_count, block_size)` dimensions keeps the row-major element
        // order, so each block is the set of values that share all block counts. Reducing the block size dimensions
        // yields one maximum per block.
        let mut scale_dimensions = Vec::with_capacity(dimensions.len());
        let mut block_dimensions = Vec::with_capacity(dimensions.len() + block_axes.len());
        let mut scale_axes = Vec::with_capacity(dimensions.len());
        let mut reduction_axes = Vec::with_capacity(block_axes.len());
        for (axis, &size) in dimensions.iter().enumerate() {
            scale_axes.push(block_dimensions.len());
            if block_axes.contains(&axis) {
                scale_dimensions.push(size / block_size);
                block_dimensions.push(Dimension::Static(size / block_size));
                reduction_axes.push(block_dimensions.len());
                block_dimensions.push(Dimension::Static(block_size));
            } else {
                scale_dimensions.push(size);
                block_dimensions.push(Dimension::Static(size));
            }
        }

        let scale_value_type = ArrayType::new(
            computation_type,
            Shape::new(scale_dimensions.iter().map(|&size| Dimension::Static(size)).collect()),
        );
        let domain = self.domain();

        // A supplied group maximum is in the original units. Only the standard recipe first divides by a global
        // scale, keeping the scalar's placement when broadcasting it.
        let input = match global_scale {
            _ if scale_rule.nvfp4_global_scaling() == Some(Nvfp4GlobalScaling::PerGroup) => self.clone(),
            Some(global_scale) if global_scale.r#type().rank() == 0 => {
                let mut expanded_type = global_scale.r#type().into_owned();
                for (axis, &size) in dimensions.iter().enumerate() {
                    expanded_type = expanded_type.with_inserted_dimension(axis, Dimension::Static(size))?;
                }
                divide_by_global_scale(self, &global_scale.broadcast(expanded_type, &[])?, element_format)?
            }
            Some(global_scale) => {
                // A grouped global scale already has the rank of the input and only expands its dimensions of extent 1.
                divide_by_global_scale(self, &global_scale.broadcast_to(input_type.shape().clone())?, element_format)?
            }
            None => self.clone(),
        };

        // The maximum magnitude of each block determines its scale. Both recipes compute their scales and elements on
        // the grids of the narrow types, so that every conversion to a narrow type is exact. Compilers that fold a
        // conversion to a narrow type into a following conversion back (e.g., XLA's floating-point conversion
        // simplification on GPUs) therefore cannot change the result, because the rounding is explicit.
        let block_shape = Shape::new(block_dimensions);
        let fill = |r#type: &ArrayType, value: f64| domain.fill(r#type, value);
        let block_max = input.reshape(block_shape.clone())?.abs()?.reduce(&reduction_axes, ReductionKind::Max)?;

        // The elements are divided by the stored scales, which are exactly the values that `ScaledDotOperation`
        // dequantizes with, or multiplied by reciprocal factors under `BlockScaleRule::Nvfp4`. The scales derive from
        // the input, so the expanded scales keep its memory space, placement, and manual variation and only add
        // replicated block dimensions, because broadcasting cannot change variation.
        let expand = |scales: &V| -> Result<V, ProgramError> {
            let mut expanded_type = scales.r#type().into_owned();
            for &axis in &reduction_axes {
                expanded_type = expanded_type.with_inserted_dimension(axis, Dimension::Static(block_size))?;
            }
            scales.broadcast(expanded_type, scale_axes.as_slice())?.reshape(input_type.shape().clone())
        };

        let (scales, quotients, global_scale) = match scale_rule {
            BlockScaleRule::Nvfp4 { global_scaling, scale_selection } => {
                let group_max = if global_scaling == Nvfp4GlobalScaling::PerGroup {
                    group_maximum(&block_max, global_scale)?
                } else {
                    let mut group_dimensions = scale_value_type.shape().dimensions().to_vec();
                    block_axes.iter().for_each(|&axis| group_dimensions[axis] = Dimension::Static(1));
                    block_max.reduce(&block_axes, ReductionKind::Max)?.reshape(Shape::new(group_dimensions))?
                };

                let expand_group = |values: &V| values.broadcast_to(scale_value_type.shape().clone());

                // Sum adjacent pairs starting with the last block axis. Taking magnitudes before every reduction
                // gives absolute errors and keeps XLA from merging the reductions and changing the sum order.
                let block_sum = |differences: &V| {
                    let mut dimensions = block_shape.dimensions().to_vec();
                    let mut sums = differences.reshape(block_shape.clone())?;

                    for &axis in reduction_axes.iter().rev() {
                        let mut width = block_size;
                        while width > 2 {
                            width /= 2;
                            dimensions[axis] = Dimension::Static(width);
                            dimensions.insert(axis + 1, Dimension::Static(2));
                            sums = sums
                                .reshape(Shape::new(dimensions.clone()))?
                                .abs()?
                                .reduce(&[axis + 1], ReductionKind::Sum)?;
                            dimensions.remove(axis + 1);
                        }
                        sums = sums.abs()?.reduce(&[axis], ReductionKind::Sum)?;
                        dimensions.remove(axis);
                    }

                    Ok::<_, ProgramError>(sums)
                };

                let (scales, reciprocals, global_scale) = select_nvfp4_scales(
                    &input,
                    &block_max,
                    &group_max,
                    global_scaling,
                    scale_selection,
                    element_format,
                    &scale_value_type,
                    &fill,
                    &fill,
                    &expand,
                    &expand_group,
                    &block_sum,
                )?;

                (scales.convert_element_type(scale_type)?, input.mul(&expand(&reciprocals)?)?, Some(global_scale))
            }
            BlockScaleRule::Standard | BlockScaleRule::RoundUp => {
                let scales = quantize_block_scales(
                    &block_max,
                    element_format,
                    scale_type,
                    scale_rule,
                    &scale_value_type,
                    &fill,
                )?;
                (
                    scales.convert_element_type(scale_type)?,
                    divide_by_scale(&input, &expand(&scales)?, scale_type)?,
                    global_scale.cloned(),
                )
            }
        };

        // In the normalized `[batch, rows, columns]` layout of a block-scaled dot, pack pairs before the backward
        // contractions transpose them. Either the scales or the noise can shard the two columns of a pair across
        // devices, in which case the widening bitcast would be invalid.
        let format = BlockScaleFormat::new(block_size, element_type, scale_type).with_scale_rule(scale_rule);
        let replicated_columns = |r#type: &ArrayType| {
            r#type.sharding().is_none_or(|sharding| sharding.dimensions()[2] == ShardingDimension::Replicated)
        };
        let elements = if let [batch, rows, columns] = dimensions.as_slice()
            && format == BlockScaleFormat::nvfp4()
            && computation_type == DataType::F32
            && columns.is_multiple_of(2)
            && replicated_columns(&quotients.r#type())
            && noise_type.as_ref().is_none_or(replicated_columns)
        {
            pack_nvfp4_elements(&quotients, [*batch, *rows, *columns], rounding_noise, &fill)?
        } else {
            quantize_block_elements(&quotients, element_format, rounding_noise, &fill)?
                .convert_element_type(element_type)?
        };

        Ok(BlockQuantizedValue { elements, scales, global_scale })
    }
}

impl<V> BlockQuantize<ArrayIrType> for V
where
    V: Value<Type = ArrayIrType>
        + Assert
        + DimensionSize<Extent = V>
        + DynamicBroadcast
        + DynamicReshape
        + ValueProjection<ArrayType>
        + ValueProjection<DimensionType>,
    V::Domain: Context<Type = ArrayIrType> + DimensionConstant + DynamicFill<f64, V>,
    <V as ValueProjection<ArrayType>>::Projected: Value<Type = ArrayType>
        + Abs
        + Add
        + And
        + BlockQuantize
        + Clamp
        + Compare
        + ConvertElementType
        + Div
        + Floor
        + Mul
        + Reduce
        + Round
        + Select
        + Sub,
    <<V as ValueProjection<ArrayType>>::Projected as Value>::Domain:
        Fill<f64, <V as ValueProjection<ArrayType>>::Projected>,
    <V as ValueProjection<DimensionType>>::Projected: Value<Type = DimensionType> + Compare<V> + Div + Rem,
{
    fn block_quantize_with_options<A: Into<Axes>>(
        &self,
        block_size: usize,
        element_type: DataType,
        scale_type: DataType,
        scale_rule: BlockScaleRule,
        block_axes: A,
        global_scale: Option<&Self>,
        rounding_noise: Option<&Self>,
    ) -> Result<BlockQuantizedValue<Self>, ProgramError> {
        let input_type = self.r#type();
        let input_type = <&ArrayType>::try_from(input_type.as_ref())?;

        // Static shapes delegate to the homogeneous composition, which validates the request itself, so that static
        // array IR values stage exactly what homogeneous arrays stage. Runtime shape work is needed only when the
        // input has dynamic extents, including dynamic axes outside its blocks.
        if input_type.static_shape().is_some() {
            let project = |value: &Self| ValueProjection::<ArrayType>::into_projected(value.clone());
            let global_scale = global_scale.map(project).transpose()?;
            let rounding_noise = rounding_noise.map(project).transpose()?;
            let quantized = project(self)?.block_quantize_with_options(
                block_size,
                element_type,
                scale_type,
                scale_rule,
                block_axes,
                global_scale.as_ref(),
                rounding_noise.as_ref(),
            )?;
            return Ok(BlockQuantizedValue {
                elements: <V as ValueProjection<ArrayType>>::from_projected(quantized.elements),
                scales: <V as ValueProjection<ArrayType>>::from_projected(quantized.scales),
                global_scale: quantized.global_scale.map(<V as ValueProjection<ArrayType>>::from_projected),
            });
        }

        // Everything decidable from the types is validated before the first operation, so that rejected requests
        // stage nothing. Only the extents of dynamic block axes are left to the runtime assertions below.
        let array_type = |value: &Self| -> Result<ArrayType, ProgramError> {
            Ok(<&ArrayType>::try_from(value.r#type().as_ref())?.clone())
        };
        let global_scale_type = global_scale.map(array_type).transpose()?;
        let noise_type = rounding_noise.map(array_type).transpose()?;
        let (element_format, block_axes) = validate_block_quantize_inputs(
            input_type,
            block_size,
            element_type,
            scale_type,
            scale_rule,
            block_axes.into(),
            global_scale_type.as_ref(),
            noise_type.as_ref(),
        )?;

        // Every axis contributes its extent as a first-class dimension value (a constant for a static axis), which
        // the dynamic reshapes, broadcasts, and fills below take in place of the static extents of the homogeneous
        // composition. The block size stays static even when its block count is dynamic.
        let context = self.domain();
        let block_size_value = context.dimension_constant(block_size)?;
        let divisor = ValueProjection::<DimensionType>::into_projected(block_size_value.clone())?;
        let input_dimensions =
            (0..input_type.rank()).map(|axis| self.dimension_size(axis)).collect::<Result<Vec<_>, _>>()?;

        // As in the homogeneous composition, every block axis is split into a pair of `(block_count, block_size)`
        // dimensions. `scale_axes` maps every scale axis to its position in the blocked shape, and `reduction_axes`
        // collects the positions of the block size dimensions.
        let mut zero = None;
        let mut block_dimensions = Vec::with_capacity(input_type.rank() + block_axes.len());
        let mut scale_dimensions = Vec::with_capacity(input_type.rank());
        let mut scale_axes = Vec::with_capacity(input_type.rank());
        let mut reduction_axes = Vec::with_capacity(block_axes.len());
        for (axis, dimension) in input_dimensions.iter().enumerate() {
            scale_axes.push(block_dimensions.len());
            if block_axes.contains(&axis) {
                let count = match input_type.dimension(axis).value() {
                    // Static block extents were validated above, so their block counts are constants.
                    Some(extent) => context.dimension_constant(extent / block_size)?,

                    // Dynamic block extents must be positive multiples of the block size, like static ones, and are
                    // asserted before any operation that relies on that. The dynamic reshapes between the input and
                    // blocked shapes keep their own element-count checks, because shape types cannot prove that `n`
                    // equals `(n / b) * b` from these assertions (they only compare static factors and dynamic
                    // dimension identities). Those checks then always pass, while these assertions report
                    // violations per axis and also reject empty blocks, which reshaping alone would accept.
                    None => {
                        if zero.is_none() {
                            zero =
                                Some(ValueProjection::<DimensionType>::into_projected(context.dimension_constant(0)?)?);
                        }
                        let zero = zero.as_ref().unwrap();
                        let extent = ValueProjection::<DimensionType>::into_projected(dimension.clone())?;
                        extent.compare(zero, ComparisonDirection::GreaterThan)?.assert(
                            &format!("block extent of axis {axis} must be positive"),
                            &[("extent", dimension.clone())],
                        )?;
                        extent.rem(&divisor)?.compare(zero, ComparisonDirection::Equal)?.assert(
                            &format!("block extent of axis {axis} must be divisible by block size"),
                            &[("extent", dimension.clone())],
                        )?;
                        ValueProjection::<DimensionType>::from_projected(extent.div(&divisor)?)
                    }
                };
                scale_dimensions.push(count.clone());
                block_dimensions.push(count);
                reduction_axes.push(block_dimensions.len());
                block_dimensions.push(block_size_value.clone());
            } else {
                scale_dimensions.push(dimension.clone());
                block_dimensions.push(dimension.clone());
            }
        }

        // As in the homogeneous composition, only the standard recipe divides by a supplied global scale.
        let input = ValueProjection::<ArrayType>::into_projected(self.clone())?;
        let input = match global_scale {
            _ if scale_rule.nvfp4_global_scaling() == Some(Nvfp4GlobalScaling::PerGroup) => input,
            Some(global_scale) => {
                // A grouped global scale maps every one of its dimensions to the same dimension of the input.
                let output_axes = match global_scale_type.as_ref().map(ArrayType::rank) {
                    Some(0) | None => Vec::new(),
                    Some(rank) => (0..rank).collect(),
                };
                let expanded = global_scale.dynamic_broadcast(&input_dimensions, &output_axes)?;
                let scale = ValueProjection::<ArrayType>::into_projected(expanded)?;
                divide_by_global_scale(&input, &scale, element_format)?
            }
            None => input,
        };

        // The maximum magnitude of each block determines its scale, which the shared recipe computes at the input
        // precision. Fills with the scale shape take one dimension value per dynamic scale axis, in axis order.
        let input = <V as ValueProjection<ArrayType>>::from_projected(input);
        let blocked = ValueProjection::<ArrayType>::into_projected(input.dynamic_reshape(&block_dimensions)?)?;
        let block_max = blocked.abs()?.reduce(&reduction_axes, ReductionKind::Max)?;
        let scale_value_type = ArrayType::new(input_type.data_type(), block_max.r#type().shape().clone());
        let scale_dynamic_dimensions = scale_dimensions
            .iter()
            .zip(scale_value_type.shape().dimensions())
            .filter(|(_, dimension)| dimension.value().is_none())
            .map(|(value, _)| value.clone())
            .collect::<Vec<_>>();

        // The recipes fill only scalars, which need no dimension values and are staged as plain constants like in the
        // homogeneous composition, and arrays with the shape of the values that they combine with.
        let projected_context = block_max.domain();
        let fill_scales = |r#type: &ArrayType, value: f64| {
            if r#type.rank() == 0 {
                return projected_context.fill(r#type, value);
            }
            debug_assert_eq!(r#type.shape(), scale_value_type.shape());
            let scales = context.dynamic_fill(r#type, value, &scale_dynamic_dimensions)?;
            Ok(ValueProjection::<ArrayType>::into_projected(scales)?)
        };

        // The shared recipe saturates and rounds the quotients, filling arrays with the input shape.
        let input_dynamic_dimensions = input_dimensions
            .iter()
            .zip(input_type.shape().dimensions())
            .filter(|(_, dimension)| dimension.value().is_none())
            .map(|(value, _)| value.clone())
            .collect::<Vec<_>>();
        let fill_elements = |r#type: &ArrayType, value: f64| {
            if r#type.rank() == 0 {
                return projected_context.fill(r#type, value);
            }
            debug_assert_eq!(r#type.shape(), input_type.shape());
            let elements = context.dynamic_fill(r#type, value, &input_dynamic_dimensions)?;
            Ok(ValueProjection::<ArrayType>::into_projected(elements)?)
        };

        // The elements are divided by the stored scales, which are exactly the values that dequantization multiplies
        // them by, or multiplied by reciprocal factors under `BlockScaleRule::Nvfp4`. Each scale is repeated over its
        // block size dimensions and the blocked shape is merged back into the input shape, keeping the placement and
        // manual variation of the scales.
        let expand = |scales: &<V as ValueProjection<ArrayType>>::Projected| {
            let expanded = <V as ValueProjection<ArrayType>>::from_projected(scales.clone())
                .dynamic_broadcast(&block_dimensions, &scale_axes)?
                .dynamic_reshape(&input_dimensions)?;
            Ok::<_, ProgramError>(ValueProjection::<ArrayType>::into_projected(expanded)?)
        };
        let input = ValueProjection::<ArrayType>::into_projected(input)?;
        let (scales, quotients, global_scale) = match scale_rule {
            BlockScaleRule::Nvfp4 { global_scaling, scale_selection } => {
                let group_max = if global_scaling == Nvfp4GlobalScaling::PerGroup {
                    let maximum =
                        global_scale.cloned().map(ValueProjection::<ArrayType>::into_projected).transpose()?;
                    group_maximum(&block_max, maximum.as_ref())?
                } else {
                    let mut group_dimensions = scale_dimensions.clone();
                    for &axis in &block_axes {
                        group_dimensions[axis] = context.dimension_constant(1)?;
                    }
                    ValueProjection::<ArrayType>::into_projected(
                        <V as ValueProjection<ArrayType>>::from_projected(
                            block_max.reduce(&block_axes, ReductionKind::Max)?,
                        )
                        .dynamic_reshape(&group_dimensions)?,
                    )?
                };

                let group_type = group_max.r#type().into_owned();
                let group_dynamic_dimensions = scale_dimensions
                    .iter()
                    .zip(group_type.shape().dimensions())
                    .filter(|(_, dimension)| dimension.value().is_none())
                    .map(|(value, _)| value.clone())
                    .collect::<Vec<_>>();

                let fill_factors = |r#type: &ArrayType, value: f64| {
                    if r#type.rank() == 0 || r#type.shape() != group_type.shape() {
                        return fill_scales(r#type, value);
                    }
                    let factors = context.dynamic_fill(r#type, value, &group_dynamic_dimensions)?;
                    Ok(ValueProjection::<ArrayType>::into_projected(factors)?)
                };

                let group_axes = (0..group_type.rank()).collect::<Vec<_>>();

                let expand_group = |values: &<V as ValueProjection<ArrayType>>::Projected| {
                    let expanded = <V as ValueProjection<ArrayType>>::from_projected(values.clone())
                        .dynamic_broadcast(&scale_dimensions, &group_axes)?;
                    Ok::<_, ProgramError>(ValueProjection::<ArrayType>::into_projected(expanded)?)
                };

                // Keep the same pairwise order and rounding boundaries as for static shapes.
                let block_sum = |differences: &<V as ValueProjection<ArrayType>>::Projected| {
                    let mut dimensions = block_dimensions.clone();
                    let mut sums = ValueProjection::<ArrayType>::into_projected(
                        <V as ValueProjection<ArrayType>>::from_projected(differences.clone())
                            .dynamic_reshape(&dimensions)?,
                    )?;

                    for &axis in reduction_axes.iter().rev() {
                        let mut width = block_size;
                        while width > 2 {
                            width /= 2;
                            dimensions[axis] = context.dimension_constant(width)?;
                            dimensions.insert(axis + 1, context.dimension_constant(2)?);
                            let pairs =
                                <V as ValueProjection<ArrayType>>::from_projected(sums).dynamic_reshape(&dimensions)?;
                            sums = ValueProjection::<ArrayType>::into_projected(pairs)?
                                .abs()?
                                .reduce(&[axis + 1], ReductionKind::Sum)?;
                            dimensions.remove(axis + 1);
                        }
                        sums = sums.abs()?.reduce(&[axis], ReductionKind::Sum)?;
                        dimensions.remove(axis);
                    }

                    Ok::<_, ProgramError>(sums)
                };

                let (scales, reciprocals, global_scale) = select_nvfp4_scales(
                    &input,
                    &block_max,
                    &group_max,
                    global_scaling,
                    scale_selection,
                    element_format,
                    &scale_value_type,
                    &fill_factors,
                    &fill_elements,
                    &expand,
                    &expand_group,
                    &block_sum,
                )?;

                let global_scale = <V as ValueProjection<ArrayType>>::from_projected(global_scale);
                (scales.convert_element_type(scale_type)?, input.mul(&expand(&reciprocals)?)?, Some(global_scale))
            }
            BlockScaleRule::Standard | BlockScaleRule::RoundUp => {
                let scales = quantize_block_scales(
                    &block_max,
                    element_format,
                    scale_type,
                    scale_rule,
                    &scale_value_type,
                    &fill_scales,
                )?;
                (
                    scales.convert_element_type(scale_type)?,
                    divide_by_scale(&input, &expand(&scales)?, scale_type)?,
                    global_scale.cloned(),
                )
            }
        };

        let rounding_noise = rounding_noise
            .map(|value| ValueProjection::<ArrayType>::into_projected(value.clone()))
            .transpose()?;

        let elements = quantize_block_elements(&quotients, element_format, rounding_noise.as_ref(), &fill_elements)?;
        Ok(BlockQuantizedValue {
            elements: <V as ValueProjection<ArrayType>>::from_projected(elements.convert_element_type(element_type)?),
            scales: <V as ValueProjection<ArrayType>>::from_projected(scales),
            global_scale,
        })
    }
}

/// Validates the statically decidable requirements of block quantization before composing operations.
fn validate_block_quantize_inputs(
    input_type: &ArrayType,
    block_size: usize,
    element_type: DataType,
    scale_type: DataType,
    scale_rule: BlockScaleRule,
    block_axes: Axes,
    global_scale: Option<&ArrayType>,
    rounding_noise: Option<&ArrayType>,
) -> Result<(BlockElementFormat, Vec<usize>), ProgramError> {
    let element_format = BlockElementFormat::new(element_type)?;
    if !matches!(scale_type, DataType::F8E4M3FN | DataType::F8E8M0FNU) {
        return Err(TypeError::invalid(format!(
            "`{BLOCK_QUANTIZE_NAME}` does not support scale data type `{scale_type}`"
        ))
        .into());
    }
    scale_rule.validate(BLOCK_QUANTIZE_NAME, block_size, element_type, scale_type)?;

    let computation_type = input_type.data_type();
    if !matches!(computation_type, DataType::F32 | DataType::F64) {
        return Err(TypeError::invalid(format!(
            "`{BLOCK_QUANTIZE_NAME}` expects an `f32` or `f64` input but got `{computation_type}`",
        ))
        .into());
    }

    if input_type.rank() == 0 {
        return Err(TypeError::invalid(format!("`{BLOCK_QUANTIZE_NAME}` does not support rank-0 inputs")).into());
    }

    if block_size < 2 {
        return Err(TypeError::invalid(format!(
            "`{BLOCK_QUANTIZE_NAME}` block size must be at least 2 but got {block_size}",
        ))
        .into());
    }

    let block_axes = block_axes.normalize(input_type.rank())?;
    if block_axes.is_empty() {
        return Err(TypeError::invalid(format!("`{BLOCK_QUANTIZE_NAME}` requires at least one block axis")).into());
    }

    for &axis in &block_axes {
        if let Some(size) = input_type.dimension(axis).value()
            && (size == 0 || size % block_size != 0)
        {
            return Err(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` block dimension {axis} size {size} is not a positive multiple \
                 of block size {block_size}",
            ))
            .into());
        }
    }

    if let Some(global_scale_type) = global_scale {
        if scale_rule.nvfp4_global_scaling() == Some(Nvfp4GlobalScaling::PerSlice) {
            return Err(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` global scale does not apply to `Nvfp4GlobalScaling::PerSlice`, \
                 which computes its own global scales",
            ))
            .into());
        }

        if scale_type != DataType::F8E4M3FN {
            return Err(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` global scales require `f8e4m3fn` scales but got `{scale_type}` scales",
            ))
            .into());
        }

        if global_scale_type.data_type() != computation_type || !has_global_scale_shape(global_scale_type, input_type) {
            return Err(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` global scale must be a `{computation_type}` array of rank 0 or with the \
                 shape of the input `{input_type}` up to extents of one but got `{global_scale_type}`",
            ))
            .into());
        }

        if scale_rule.nvfp4_global_scaling() == Some(Nvfp4GlobalScaling::PerGroup)
            && global_scale_type.rank() != 0
            && block_axes.iter().any(|&axis| global_scale_type.dimension(axis).value() != Some(1))
        {
            return Err(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` `NVFP4` group maxima must have extent one along the block axes \
                 {block_axes:?} but got `{global_scale_type}`",
            ))
            .into());
        }
    }

    if let Some(noise_type) = rounding_noise
        && (noise_type.data_type() != computation_type || noise_type.shape() != input_type.shape())
    {
        return Err(TypeError::invalid(format!(
            "`{BLOCK_QUANTIZE_NAME}` rounding noise must have the data type and shape of the input `{input_type}` \
             but got `{noise_type}`",
        ))
        .into());
    }

    Ok((element_format, block_axes))
}

/// Returns whether a global scale of type `global_scale` has a shape that applies to a value of type `value`, which
/// is the case for a rank-0 scale and for a grouped scale (refer to [`BlockQuantizedValue`]). Data types are checked
/// by the callers, whose requirements differ.
fn has_global_scale_shape(global_scale: &ArrayType, value: &ArrayType) -> bool {
    global_scale.rank() == 0
        || global_scale.rank() == value.rank()
            && global_scale
                .shape()
                .dimensions()
                .iter()
                .zip(value.shape().dimensions())
                .all(|(scale_dimension, dimension)| scale_dimension.value() == Some(1) || scale_dimension == dimension)
}

/// Saturates the normalized input at the largest magnitude that any block scale can represent. Larger values already
/// saturate both the block scale and the element. Clamping at the input precision keeps XLA from combining the global
/// and block divisors and losing the first rounding at a midpoint.
fn divide_by_global_scale<V>(input: &V, scale: &V, element_format: BlockElementFormat) -> Result<V, ProgramError>
where
    V: Value<Type = ArrayType> + Clamp + ConvertElementType + Div,
    V::Domain: Fill<f64, V>,
{
    let maximum = element_format.max * 448.0;
    let scalar = |value| input.domain().fill(&ArrayType::scalar(input.r#type().data_type()), value);
    divide_by_scale(input, scale, DataType::F8E4M3FN)?.clamp(&scalar(-maximum)?, &scalar(maximum)?)
}

/// For linear scales, round the quotient once at the computation precision. Approximate GPU division can change the
/// nearest element even for exact inputs. MX scales are powers of two.
fn divide_by_scale<V>(input: &V, scale: &V, scale_type: DataType) -> Result<V, ProgramError>
where
    V: Value<Type = ArrayType> + Clamp + ConvertElementType + Div,
    V::Domain: Fill<f64, V>,
{
    if scale_type == DataType::F8E4M3FN && input.r#type().data_type() == DataType::F32 {
        // Keep the division wide through lowering. Both scales and elements saturate at smaller magnitudes.
        let scalar = |value| input.domain().fill(&ArrayType::scalar(DataType::F64), value);
        let maximum = f64::from(f32::MAX);
        input
            .convert_element_type(DataType::F64)?
            .div(&scale.convert_element_type(DataType::F64)?)?
            .clamp(&scalar(-maximum)?, &scalar(maximum)?)?
            .convert_element_type(DataType::F32)
    } else {
        input.div(scale)
    }
}

/// Computes the stored block scales at the input precision, sharing the numerical recipe across shape universes.
fn quantize_block_scales<V, F>(
    block_max: &V,
    element_format: BlockElementFormat,
    scale_type: DataType,
    scale_rule: BlockScaleRule,
    scale_value_type: &ArrayType,
    fill: &F,
) -> Result<V, ProgramError>
where
    V: Value<Type = ArrayType> + Add + And + Clamp + Compare + ConvertElementType + Div + Floor + Mul + Round + Select,
    V::Domain: Fill<f64, V>,
    F: Fn(&ArrayType, f64) -> Result<V, ProgramError>,
{
    let computation_type = block_max.r#type().data_type();
    let (smallest_scale, largest_scale) = match scale_type {
        DataType::F8E4M3FN => ((-9.0f64).exp2(), 448.0),
        DataType::F8E8M0FNU => ((-126.0f64).exp2(), 127.0f64.exp2()),
        _ => unreachable!("scale type was validated before composing operations"),
    };

    let stored_scales = if scale_type == DataType::F8E4M3FN {
        // `NVFP4` linear scaling maps the block maximum to the largest finite magnitude of the element type, and the
        // clamped scale rounds to the nearest `f8e4m3fn` value.
        let divisor = fill(scale_value_type, element_format.max)?;
        let scales = divide_by_scale(block_max, &divisor, scale_type)?.clamp(
            &fill(&ArrayType::scalar(computation_type), smallest_scale)?,
            &fill(&ArrayType::scalar(computation_type), largest_scale)?,
        )?;
        round_to_floating_point_grid(&scales, -6, 3, None, &|value| fill(scale_value_type, value))?
    } else {
        // OCP MX power of two scaling computes `2^(floor(log2(max_abs)) - emax)` exactly from the exponent bits of
        // the block maximum. The clamp maps blocks whose maxima are zero or subnormal to the smallest scale and
        // blocks whose maxima are not finite to the largest scale.
        let scales = binade_scale(block_max, &|value| fill(scale_value_type, value))?
            .mul(&fill(scale_value_type, (-f64::from(element_format.max_exponent)).exp2())?)?;
        let scales = match scale_rule {
            // The standard scale maps the block maximum into the top binade of the element type, whose upper part
            // exceeds the largest finite element. Doubling the scale of exactly those blocks is the smallest power of
            // two that covers them. Both the product and the comparison are exact, because the scale is a power of two.
            BlockScaleRule::RoundUp => block_max
                .compare(
                    &scales.mul(&fill(scale_value_type, element_format.max)?)?,
                    ComparisonDirection::LessThanOrEqual,
                )?
                .select(&scales, &scales.mul(&fill(scale_value_type, 2.0)?)?)?,
            BlockScaleRule::Standard | BlockScaleRule::Nvfp4 { .. } => scales,
        };
        scales.clamp(
            &fill(&ArrayType::scalar(computation_type), smallest_scale)?,
            &fill(&ArrayType::scalar(computation_type), largest_scale)?,
        )?
    };

    Ok(stored_scales)
}

/// Returns the supplied group maxima or the largest magnitude of the entire input.
fn group_maximum<V>(block_max: &V, maximum: Option<&V>) -> Result<V, ProgramError>
where
    V: Value<Type = ArrayType> + Abs + Clamp + Reduce,
    V::Domain: Fill<f64, V>,
{
    if let Some(maximum) = maximum {
        // A zero of either sign must yield a positive encoder when used as the denominator.
        return maximum.abs();
    }

    // The maximum of an empty group is negative infinity. Give it a zero scale like an all-zero group.
    let axes = (0..block_max.r#type().rank()).collect::<Vec<_>>();
    let scalar = ArrayType::scalar(block_max.r#type().data_type());
    let domain = block_max.domain();
    block_max
        .reduce(&axes, ReductionKind::Max)?
        .clamp(&domain.fill(&scalar, 0.0)?, &domain.fill(&scalar, f64::INFINITY)?)
}

/// Returns the `NVFP4` block scales, the reciprocal factors that multiply the values of each block and the global
/// scale of each group. Only [`Nvfp4ScaleSelection::FourOverSix`] reconstructs the candidates to compare errors.
///
/// # Parameters
///
///   - `input`: Input whose element type is the computation type.
///   - `block_max`: Largest magnitude of every block of `input`.
///   - `group_max`: Largest magnitude of every group of `input`, scalar or with extent one along the block axes.
///   - `global_scaling`: Rule for computing the global scale and encoder from each maximum.
///   - `scale_selection`: Choice of targets for the largest magnitude in each block.
///   - `element_format`: Grid parameters of the element type.
///   - `scale_value_type`: Type of the scales at the computation type.
///   - `fill_scales`: Function that fills scalars and values with the shape of the scales or of `group_max`.
///   - `fill_elements`: Function that fills scalars and values with the type of `input`.
///   - `expand`: Function that repeats every scale over its block, returning a value with the shape of `input`.
///   - `expand_group`: Function that repeats the value of every group over its scales.
///   - `block_sum`: Function that sums the absolute differences over each block in adjacent pairs.
#[allow(clippy::too_many_arguments)]
fn select_nvfp4_scales<V, F, G, E, X, S>(
    input: &V,
    block_max: &V,
    group_max: &V,
    global_scaling: Nvfp4GlobalScaling,
    scale_selection: Nvfp4ScaleSelection,
    element_format: BlockElementFormat,
    scale_value_type: &ArrayType,
    fill_scales: &F,
    fill_elements: &G,
    expand: &E,
    expand_group: &X,
    block_sum: &S,
) -> Result<(V, V, V), ProgramError>
where
    V: Value<Type = ArrayType>
        + Abs
        + Add
        + And
        + Clamp
        + Compare
        + ConvertElementType
        + Div
        + Floor
        + Mul
        + Round
        + Select
        + Sub,
    F: Fn(&ArrayType, f64) -> Result<V, ProgramError>,
    G: Fn(&ArrayType, f64) -> Result<V, ProgramError>,
    E: Fn(&V) -> Result<V, ProgramError>,
    X: Fn(&V) -> Result<V, ProgramError>,
    S: Fn(&V) -> Result<V, ProgramError>,
{
    // The global scale, the encoder, and the decoder of every group round separately, as in the reference kernels.
    let computation_type = block_max.r#type().data_type();
    let group_type = group_max.r#type().into_owned();
    let (global_scales, denominator) = match global_scaling {
        Nvfp4GlobalScaling::PerSlice => {
            let denominator = 6.0 * 256.0;
            (group_max.mul(&fill_scales(&group_type, 1.0 / denominator)?)?, denominator)
        }
        Nvfp4GlobalScaling::PerGroup => {
            let denominator = 6.0 * 448.0;
            let scales = if computation_type == DataType::F32 {
                // Multiply by the wide reciprocal before rounding to `f32`. A division can become a product
                // with an `f32` reciprocal when the compiler fuses this scale into a consumer.
                let maximum = group_max.convert_element_type(DataType::F64)?;
                maximum
                    .mul(&fill_scales(&maximum.r#type(), 1.0 / denominator)?)?
                    .convert_element_type(DataType::F32)?
            } else {
                // Keep the divisor dynamic for `f64`. A zero group has scale zero for any positive divisor.
                let zero = group_max.compare(&fill_scales(&group_type, 0.0)?, ComparisonDirection::Equal)?;
                let divisor = zero.select(&fill_scales(&group_type, 1.0)?, &fill_scales(&group_type, denominator)?)?;
                group_max.div(&divisor)?
            };
            (scales, denominator)
        }
    };

    // The magnitude keeps XLA from canceling the encoder's rounding when it simplifies consecutive conversions.
    let encoders = nvfp4_factor(denominator, group_max, fill_scales)?;
    let decoders = expand_group(&nvfp4_factor(1.0, &encoders.abs()?, fill_scales)?)?;

    let candidate = |target: f64| -> Result<(V, V), ProgramError> {
        let factors = expand_group(&encoders.mul(&fill_scales(&group_type, 1.0 / target)?)?)?;
        let scales = block_max.mul(&factors)?.clamp(
            &fill_scales(&ArrayType::scalar(computation_type), 0.0)?,
            &fill_scales(&ArrayType::scalar(computation_type), 448.0)?,
        )?;
        let scales = round_to_floating_point_grid(&scales, -6, 3, None, &|value| fill_scales(scale_value_type, value))?;
        let reciprocals = nvfp4_factor(1.0, &scales.mul(&decoders)?, fill_scales)?;
        Ok((scales, reciprocals))
    };

    match scale_selection {
        Nvfp4ScaleSelection::Six => {
            let (scales, reciprocals) = candidate(element_format.max)?;
            Ok((scales, reciprocals, global_scales))
        }
        Nvfp4ScaleSelection::FourOverSix => {
            let expanded_global_scales = expand(&expand_group(&global_scales)?)?;
            let magnitudes = input.abs()?;
            let evaluate = |target: f64| -> Result<(V, V, V), ProgramError> {
                let (scales, reciprocals) = candidate(target)?;

                // The reconstruction has the sign of the input, so comparing magnitudes gives the absolute error.
                // Taking the absolute value of the product prevents fusion with the subtraction, which would
                // change the rounding of near ties.
                let elements =
                    quantize_block_elements(&input.mul(&expand(&reciprocals)?)?, element_format, None, fill_elements)?;
                let reconstruction = elements.mul(&expand(&scales)?)?.mul(&expanded_global_scales)?;
                let errors = block_sum(&reconstruction.abs()?.sub(&magnitudes)?)?;
                Ok((scales, reciprocals, errors))
            };

            let (six_scales, six_reciprocals, six_errors) = evaluate(element_format.max)?;
            let (four_scales, four_reciprocals, four_errors) = evaluate(4.0)?;
            let four = four_errors.compare(&six_errors, ComparisonDirection::LessThan)?;
            Ok((
                four.select(&four_scales, &six_scales)?,
                four.select(&four_reciprocals, &six_reciprocals)?,
                global_scales,
            ))
        }
    }
}

/// Returns `numerator / value` at the computation type, saturated at its largest finite value.
///
/// # Parameters
///
///   - `numerator`: Positive numerator, which is exact at the computation type.
///   - `value`: Non-negative value whose element type is the computation type.
///   - `fill`: Function that fills scalars and values with the shape of `value`.
fn nvfp4_factor<V, F>(numerator: f64, value: &V, fill: &F) -> Result<V, ProgramError>
where
    V: Value<Type = ArrayType> + Clamp + ConvertElementType + Div,
    F: Fn(&ArrayType, f64) -> Result<V, ProgramError>,
{
    // An error of one unit in the last place can move an element off a midpoint. Clamp before narrowing so
    // the compiler cannot fold the division back into an approximate `f32` division.
    let computation_type = value.r#type().data_type();
    let maximum = if computation_type == DataType::F64 { f64::MAX } else { f64::from(f32::MAX) };
    let scalar_type = ArrayType::scalar(DataType::F64);
    let value = value.convert_element_type(DataType::F64)?;
    fill(&value.r#type(), numerator)?
        .div(&value)?
        .clamp(&fill(&scalar_type, 0.0)?, &fill(&scalar_type, maximum)?)?
        .convert_element_type(computation_type)
}

/// Encodes a batch of matrices directly as pairs of `f4e2m1fn` elements. This keeps the transpose of the packed bytes
/// separate from the floating-point arithmetic that produces them.
fn pack_nvfp4_elements<V, F>(
    quotients: &V,
    [batch, rows, columns]: [usize; 3],
    rounding_noise: Option<&V>,
    fill: &F,
) -> Result<V, ProgramError>
where
    V: Value<Type = ArrayType>
        + Abs
        + Add
        + And
        + Clamp
        + Compare
        + ConvertElementType
        + Div
        + Floor
        + Mul
        + Reshape
        + Round
        + Select,
    F: Fn(&ArrayType, f64) -> Result<V, ProgramError>,
{
    let shape = quotients.r#type().shape().clone();
    let element_type = ArrayType::new(DataType::F32, shape.clone());
    let constant = |value| fill(&element_type, value);
    let scalar = |value| fill(&ArrayType::scalar(DataType::F32), value);
    let values = quotients.clamp(&scalar(-6.0)?, &scalar(6.0)?)?;

    // The grid spacing is 1/2 below 2, 1 below 4, and 2 thereafter. Round the signed value in units of
    // this spacing, so negative values use the same noise as in `round_to_floating_point_grid`.
    let magnitudes = values.abs()?;
    let small = magnitudes.compare(&constant(2.0)?, ComparisonDirection::LessThan)?;
    let large = magnitudes.compare(&constant(4.0)?, ComparisonDirection::GreaterThanOrEqual)?;
    let reciprocal = small.select(&constant(2.0)?, &large.select(&constant(0.5)?, &constant(1.0)?)?)?;
    let units = values.mul(&reciprocal)?;
    let rounded = match rounding_noise {
        Some(noise) => units.add(noise)?.floor()?,
        None => units.round()?,
    };

    // Magnitudes 0, 1/2, 1, 3/2, 2, 3, 4, and 6 have consecutive codes. Read the sign bit after rounding
    // to preserve negative zero. Noise just below one can round 6 up one more step, so saturate its code.
    let offset = small.select(&constant(0.0)?, &large.select(&constant(4.0)?, &constant(2.0)?)?)?;
    let negative = rounded
        .bitcast_element_type(DataType::I32)?
        .compare(&constant(0.0)?.bitcast_element_type(DataType::I32)?, ComparisonDirection::LessThan)?;
    let sign = negative.select(&constant(8.0)?, &constant(0.0)?)?;
    let codes = rounded.abs()?.add(&offset)?.clamp(&scalar(0.0)?, &scalar(7.0)?)?.add(&sign)?;

    // A word holds the two codes in bits 0–3 and 8–11. Move the second code down four bits.
    let words = codes
        .convert_element_type(DataType::U8)?
        .reshape([batch, rows, columns / 2, 2])?
        .bitcast_element_type(DataType::U16)?;
    let word_type = ArrayType::new(DataType::U16, words.r#type().shape().clone());
    let low = words.and(&fill(&word_type, 15.0)?)?;
    let high = words.div(&fill(&word_type, 16.0)?)?;
    low.add(&high)?
        .convert_element_type(DataType::U8)?
        .bitcast_element_type(DataType::F4E2M1FN)?
        .reshape(shape)
}

/// Saturates and rounds scaled elements on the floating-point grid of their target format.
fn quantize_block_elements<V, F>(
    quotients: &V,
    element_format: BlockElementFormat,
    rounding_noise: Option<&V>,
    fill: &F,
) -> Result<V, ProgramError>
where
    V: Value<Type = ArrayType> + Add + And + Clamp + ConvertElementType + Div + Floor + Mul + Round,
    F: Fn(&ArrayType, f64) -> Result<V, ProgramError>,
{
    let computation_type = quotients.r#type().data_type();
    let element_value_type = ArrayType::new(computation_type, quotients.r#type().shape().clone());

    // The quotients are clamped to the finite range of the element type before rounding, which saturates infinite
    // values rather than dividing infinite spacings, and the largest magnitude is on the grid, so rounding to the
    // nearest value keeps the clamped quotients in range. Stochastic rounding can still step past the largest
    // magnitude when adding noise just below one rounds up to the next integer, so its result is clamped again.
    let quotients = quotients.clamp(
        &fill(&ArrayType::scalar(computation_type), -element_format.max)?,
        &fill(&ArrayType::scalar(computation_type), element_format.max)?,
    )?;

    let elements = round_to_floating_point_grid(
        &quotients,
        element_format.min_exponent,
        element_format.mantissa_bits,
        rounding_noise,
        &|value| fill(&element_value_type, value),
    )?;

    let elements = match rounding_noise {
        Some(_) => elements.clamp(
            &fill(&ArrayType::scalar(computation_type), -element_format.max)?,
            &fill(&ArrayType::scalar(computation_type), element_format.max)?,
        )?,
        None => elements,
    };

    Ok(elements)
}

/// Name used in diagnostics for [`BlockDequantize`].
const BLOCK_DEQUANTIZE_NAME: &str = "block_dequantize";

/// Block dequantization capability for [`BlockQuantizedValue`]. [`BlockDequantize::block_dequantize`] reconstructs
/// an array by repeating each block scale and multiplying the elements, expanded scales, and optional global scale
/// at a chosen floating-point precision. It accepts representations produced by [`BlockQuantize`] using the final
/// axis as the block axis, and it also supports blocks along several axes, as used by [`ScaledDot`]. An axis with
/// equal element and scale extents is left out of the block axes, allowing per-element scaling and scalar inputs with
/// an empty axis list.
///
/// Homogeneous array values require static shapes. Array IR values compose first-class dimension operations directly
/// and support dynamic extents with runtime assertions. Use the parent array IR value when a projected array view
/// has dynamic extents. The composition inherits the transform rules of its component operations and differentiates
/// elements, block scales, and global scales where their data types are differentiable.
///
/// Blanket implementations derive this capability from conversion, shape, and multiplication capabilities, together
/// with dimension and assertion capabilities for array IR values. Values covered by a blanket implementation cannot
/// supply another implementation of this capability.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that representations of
/// homogeneous arrays implement this capability for [`ArrayType`] and representations of array IR values implement
/// it for [`ArrayIrType`].
///
/// # Example
///
/// ```rust
/// # use ryft_core::{Array, BlockDequantize, BlockQuantize, DataType, ProgramError};
/// # fn main() -> Result<(), ProgramError> {
/// let input = Array::vector(vec![3.0f32, 1.5, 0.5, 6.0])?;
/// let quantized = input.block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN)?;
/// assert_eq!(quantized.block_dequantize([-1], DataType::F32)?, input);
/// # Ok(())
/// # }
/// ```
#[capability]
pub trait BlockDequantize<T = <Self as Capability>::Universe>: Capability + Sized {
    /// Reconstructed value returned by this capability.
    type Output;

    /// Repeats each block scale, converts elements and expanded scales to `data_type`, and multiplies them. If a global
    /// scale is present, it is converted to `data_type`, broadcast, and multiplied into that result. The output has
    /// the shape of the elements. Elements and block scales must have equal ranks and real numeric or Boolean element
    /// types. Non-block dimensions must match exactly. Along each block axis the scale extent must be positive and
    /// divide the element extent with a quotient of at least two, as in [`BlockQuantize`]. Known violations are
    /// rejected before composing operations, and array IR values assert unknown ratios at runtime. Empty non-block
    /// dimensions are supported. Homogeneous values, including projected array views, require static shapes. Use the
    /// parent array IR value for dynamic extents. A global scale must be a real floating-point array of rank 0 or with
    /// the shape of a grouped global scale of the elements (refer to [`BlockQuantizedValue`]). Returns a
    /// [`ProgramError`] for invalid inputs, axes, output precision, or unsupported shapes, or if a
    /// component operation fails.
    ///
    /// # Parameters
    ///
    ///   - `block_axes`: Axes along which scales are repeated. Negative axes count backward from the input rank.
    ///     Duplicate axes are rejected. An empty list requests elementwise scaling of equal-shaped inputs.
    ///   - `data_type`: Floating-point data type of the multiplication and output. Conversion occurs before
    ///     multiplication, so this choice controls both rounding and output precision. Scales outside the range of
    ///     `data_type` therefore become infinite or zero even when their products with the elements are representable
    ///     (e.g., `f16` turns `f8e8m0fnu` scales of at least `2^16` into infinity and scales below `2^-24` into zero),
    ///     which matches the CPU lowering of the JAX `scaled_matmul` primitive. Use a type with the exponent range of
    ///     the scales, such as `bf16` or `f32`, for such scales.
    fn block_dequantize<A: Into<Axes>>(&self, block_axes: A, data_type: DataType)
    -> Result<Self::Output, ProgramError>;
}

impl<V: Value<Type = ArrayType> + Broadcast + ConvertElementType + Mul + Reshape> BlockDequantize<ArrayType>
    for BlockQuantizedValue<V>
{
    type Output = V;

    fn block_dequantize<A: Into<Axes>>(
        &self,
        block_axes: A,
        data_type: DataType,
    ) -> Result<Self::Output, ProgramError> {
        // Homogeneous values compose the static shape operations directly. Keep the scale's placement and memory
        // through expansion, inserting only replicated block dimensions before reshaping to the element shape.
        let elements = &self.elements;
        let scales = &self.scales;
        let element_type = elements.r#type();
        let scale_type = scales.r#type();
        let global_scale_type = self.global_scale.as_ref().map(|value| value.r#type().into_owned());
        let block_axes = validate_block_dequantize_inputs(
            &element_type,
            &scale_type,
            global_scale_type.as_ref(),
            block_axes.into(),
            data_type,
        )?;
        let (Some(element_shape), Some(scale_shape)) = (element_type.static_shape(), scale_type.static_shape()) else {
            return Err(TypeError::invalid(format!(
                "`{BLOCK_DEQUANTIZE_NAME}` homogeneous inputs must have static shapes; use array IR values \
                 for dynamic extents",
            ))
            .into());
        };
        let mut expanded_type = scale_type.into_owned();
        let mut output_axes = Vec::with_capacity(element_type.rank());
        let mut inserted_dimensions = 0;
        for axis in 0..element_type.rank() {
            let output_axis = axis + inserted_dimensions;
            output_axes.push(output_axis);
            if block_axes.contains(&axis) {
                let block_size = element_shape.dimensions()[axis] / scale_shape.dimensions()[axis];
                expanded_type =
                    expanded_type.with_inserted_dimension(output_axis + 1, Dimension::Static(block_size))?;
                inserted_dimensions += 1;
            }
        }
        let elements = elements.convert_element_type(data_type)?;
        let expanded_scales = scales
            .broadcast(expanded_type, &output_axes)?
            .reshape(element_type.shape().clone())?
            .convert_element_type(data_type)?;
        let output = elements.mul(&expanded_scales)?;
        match &self.global_scale {
            Some(global_scale) if global_scale.r#type().rank() == 0 => {
                let global_scale = global_scale.convert_element_type(data_type)?;
                let mut expanded_type = global_scale.r#type().into_owned();
                for (axis, &extent) in element_shape.dimensions().iter().enumerate() {
                    expanded_type = expanded_type.with_inserted_dimension(axis, Dimension::Static(extent))?;
                }
                output.mul(&global_scale.broadcast(expanded_type, &[])?)
            }
            Some(global_scale) => {
                // A grouped global scale has the rank of the elements and only expands its dimensions of extent 1.
                output.mul(&global_scale.convert_element_type(data_type)?.broadcast_to(element_type.shape().clone())?)
            }
            None => Ok(output),
        }
    }
}

impl<V> BlockDequantize<ArrayIrType> for BlockQuantizedValue<V>
where
    V: Value<Type = ArrayIrType>
        + Assert
        + DimensionSize<Extent = V>
        + DynamicBroadcast
        + DynamicReshape
        + ValueProjection<ArrayType>
        + ValueProjection<DimensionType>,
    V::Domain: Context<Type = ArrayIrType> + DimensionConstant,
    <V as ValueProjection<ArrayType>>::Projected: Value<Type = ArrayType> + ConvertElementType + Mul,
    <V as ValueProjection<DimensionType>>::Projected:
        Value<Type = DimensionType> + Compare<V> + DimensionMaximum + Div + Rem,
{
    type Output = V;

    fn block_dequantize<A: Into<Axes>>(
        &self,
        block_axes: A,
        data_type: DataType,
    ) -> Result<Self::Output, ProgramError> {
        // Array IR values keep shape computations in the parent universe. This composition also serves eager
        // ArrayIrValue arrays, whose dimension values execute as checked host integers.
        let elements = &self.elements;
        let scales = &self.scales;
        let element_type = elements.r#type();
        let element_type = <&ArrayType>::try_from(element_type.as_ref())?;
        let scale_type = scales.r#type();
        let scale_type = <&ArrayType>::try_from(scale_type.as_ref())?;
        let global_scale_type = self
            .global_scale
            .as_ref()
            .map(|value| Ok::<_, TypeError>(<&ArrayType>::try_from(value.r#type().as_ref())?.clone()))
            .transpose()?;
        let block_axes = validate_block_dequantize_inputs(
            element_type,
            scale_type,
            global_scale_type.as_ref(),
            block_axes.into(),
            data_type,
        )?;
        let context = elements.domain();
        let element_dimensions =
            (0..element_type.rank()).map(|axis| elements.dimension_size(axis)).collect::<Result<Vec<_>, _>>()?;
        let elements =
            ValueProjection::<ArrayType>::into_projected(elements.clone())?.convert_element_type(data_type)?;
        let scale_dimensions =
            (0..scale_type.rank()).map(|axis| scales.dimension_size(axis)).collect::<Result<Vec<_>, _>>()?;
        let mut expanded_dimensions = Vec::with_capacity(scale_type.rank() + block_axes.len());
        let mut output_axes = Vec::with_capacity(scale_type.rank());
        for (axis, scale_dimension) in scale_dimensions.iter().enumerate() {
            output_axes.push(expanded_dimensions.len());
            expanded_dimensions.push(scale_dimension.clone());
            if block_axes.contains(&axis) {
                // Divide by `max(scale, 1)` so that empty scales report the positivity assertion instead of a failed
                // remainder or division. Each assertion precedes the shape operations that require the ratio.
                let element_extent =
                    ValueProjection::<DimensionType>::into_projected(element_dimensions[axis].clone())?;
                let scale_extent = ValueProjection::<DimensionType>::into_projected(scale_dimension.clone())?;
                let zero = ValueProjection::<DimensionType>::into_projected(context.dimension_constant(0)?)?;
                let one = ValueProjection::<DimensionType>::into_projected(context.dimension_constant(1)?)?;
                scale_extent.compare(&zero, ComparisonDirection::GreaterThan)?.assert(
                    "scale extent must be positive",
                    &[("scale", ValueProjection::<DimensionType>::from_projected(scale_extent.clone()))],
                )?;
                let divisor = scale_extent.dimension_maximum(&one)?;
                element_extent.rem(&divisor)?.compare(&zero, ComparisonDirection::Equal)?.assert(
                    "element extent must be divisible by scale extent",
                    &[
                        ("elements", ValueProjection::<DimensionType>::from_projected(element_extent.clone())),
                        ("scale", ValueProjection::<DimensionType>::from_projected(scale_extent)),
                    ],
                )?;
                let ratio = element_extent.div(&divisor)?;
                let two = ValueProjection::<DimensionType>::into_projected(context.dimension_constant(2)?)?;
                two.compare(&ratio, ComparisonDirection::LessThanOrEqual)?.assert(
                    "block ratio must be at least two",
                    &[("ratio", ValueProjection::<DimensionType>::from_projected(ratio.clone()))],
                )?;
                expanded_dimensions.push(ValueProjection::<DimensionType>::from_projected(ratio));
            }
        }
        let expanded_scales =
            scales.dynamic_broadcast(&expanded_dimensions, &output_axes)?.dynamic_reshape(&element_dimensions)?;
        let expanded_scales =
            ValueProjection::<ArrayType>::into_projected(expanded_scales)?.convert_element_type(data_type)?;
        let output = elements.mul(&expanded_scales)?;
        let output = match &self.global_scale {
            Some(global_scale) => {
                let global_scale = ValueProjection::<ArrayType>::into_projected(global_scale.clone())?
                    .convert_element_type(data_type)?;

                // A grouped global scale maps every one of its dimensions to the same dimension of the elements.
                let output_axes = match global_scale_type.as_ref().map(ArrayType::rank) {
                    Some(0) | None => Vec::new(),
                    Some(rank) => (0..rank).collect(),
                };

                let expanded = <V as ValueProjection<ArrayType>>::from_projected(global_scale)
                    .dynamic_broadcast(&element_dimensions, &output_axes)?;

                output.mul(&ValueProjection::<ArrayType>::into_projected(expanded)?)?
            }
            None => output,
        };
        Ok(ValueProjection::<ArrayType>::from_projected(output))
    }
}

/// Validates block dequantization's array types and returns normalized, distinct block axes before any operations
/// execute or stage. Dynamic block ratios are checked by the array IR composition at runtime.
fn validate_block_dequantize_inputs(
    elements: &ArrayType,
    scales: &ArrayType,
    global_scale: Option<&ArrayType>,
    block_axes: Axes,
    data_type: DataType,
) -> Result<Vec<usize>, ProgramError> {
    if !data_type.is_floating_point() {
        return Err(TypeError::invalid(format!(
            "`{BLOCK_DEQUANTIZE_NAME}` output data type must be floating-point but got `{data_type}`",
        ))
        .into());
    }

    for (name, input_type) in [("elements", elements), ("scales", scales)] {
        let data_type = input_type.data_type();
        if !data_type.is_real() && data_type != DataType::Boolean {
            return Err(TypeError::invalid(format!(
                "`{BLOCK_DEQUANTIZE_NAME}` {name} must have a real numeric or Boolean element type \
                 but got `{data_type}`",
            ))
            .into());
        }
    }

    if let Some(global_scale) = global_scale
        && (!has_global_scale_shape(global_scale, elements)
            || !global_scale.data_type().is_floating_point()
            || !global_scale.data_type().is_real())
    {
        return Err(TypeError::invalid(format!(
            "`{BLOCK_DEQUANTIZE_NAME}` global scale must be a real floating-point array of rank 0 or with the shape \
             of the elements `{elements}` up to extents of one but got `{global_scale}`",
        ))
        .into());
    }

    if elements.rank() != scales.rank() {
        return Err(TypeError::invalid(format!("`{BLOCK_DEQUANTIZE_NAME}` inputs must have the same rank")).into());
    }

    let block_axes = block_axes.normalize(elements.rank())?;
    for axis in 0..elements.rank() {
        let element_dimension = elements.dimension(axis);
        let scale_dimension = scales.dimension(axis);
        if !block_axes.contains(&axis) {
            if element_dimension != scale_dimension {
                return Err(TypeError::invalid(format!(
                    "`{BLOCK_DEQUANTIZE_NAME}` non-block dimension {axis} has element extent `{element_dimension}` \
                     but scale extent `{scale_dimension}`",
                ))
                .into());
            }
            continue;
        }

        match (element_dimension.value(), scale_dimension.value()) {
            (_, Some(0)) => {
                return Err(TypeError::invalid(format!(
                    "`{BLOCK_DEQUANTIZE_NAME}` block dimension {axis} has an empty scale but scale extents must \
                     be positive",
                ))
                .into());
            }
            (Some(element_extent), Some(scale_extent)) if element_extent % scale_extent != 0 => {
                return Err(TypeError::invalid(format!(
                    "`{BLOCK_DEQUANTIZE_NAME}` element extent {element_extent} of block dimension {axis} is not \
                     divisible by scale extent {scale_extent}",
                ))
                .into());
            }
            (Some(element_extent), Some(scale_extent)) if element_extent / scale_extent < 2 => {
                return Err(TypeError::invalid(format!(
                    "`{}` block dimension {} must have ratio at least 2 but got {}",
                    BLOCK_DEQUANTIZE_NAME,
                    axis,
                    element_extent / scale_extent,
                ))
                .into());
            }
            _ if element_dimension == scale_dimension => {
                return Err(TypeError::invalid(format!(
                    "`{BLOCK_DEQUANTIZE_NAME}` block dimension {axis} must have ratio at least 2 \
                     but both extents are `{element_dimension}`",
                ))
                .into());
            }
            _ => {}
        }
    }

    Ok(block_axes)
}

/// Canonical operation name for [`ScaledDotOperation`].
pub const SCALED_DOT_OPERATION_NAME: &str = "scaled_dot";

/// Primitive representing a generalized block-scaled dot product operation. Its first two inputs are the left and
/// right element arrays. The optional left and right scale arrays follow in that order, and [`Self::has_lhs_scale`]
/// and [`Self::has_rhs_scale`] record which of them are present. Element and scale arrays may have any real numeric
/// or Boolean element type. All inputs must have the same rank, reside in the same memory space and have matching
/// varying manual axes. Their shardings must use the same mesh. Unreduced inputs are rejected.
///
/// Each scale array has the same rank as its element array. Its non-contracting dimensions match the element array
/// exactly, and the extent of every contracting element dimension is an integer multiple of at least two of the
/// corresponding scale extent. That ratio is the block size, and it is inferred independently for every side and
/// contracting dimension. Type inference validates statically known ratios, and the array IR composition described
/// below asserts the ratios of dynamic extents at runtime.
///
/// Semantically, this operation expands each present scale to the shape of its element array by repeating every scale
/// value over its block, converts the elements and expanded scales to `bf16`, and multiplies them. It then contracts
/// the resulting arrays with a [`DotOperation`](crate::DotOperation) that uses [`Self::dimensions`] and accumulates
/// at [`Self::accumulation_type`], which is also the output element type. It is the accumulation type of
/// [`DotOperation::with_accumulation_type`](crate::DotOperation::with_accumulation_type) and corresponds to the
/// `preferred_element_type` of the JAX `scaled_matmul` primitive and of the `xla.scaled_dot` composite. An absent scale
/// leaves its element array unchanged apart from the `bf16` conversion. Direct eager values evaluate this composition
/// through [`BlockDequantize`] and [`Dot`], while domain-dispatched values bind the primitive through their own
/// contexts. The [`MemberInterpretableOperation`] implementation additionally supports runtime extents using the parent
/// array IR domain's dimension values. Operation enums reach this operation through their projected array members and
/// never dispatch to that rule, so its callers invoke it directly. The XLA backend traces it as the decomposition of
/// the `xla.scaled_dot` composite that it lowers this operation to whenever it does not use cuDNN's block-scaled matrix
/// product. Native block-scaled matrix products (e.g., that of cuDNN) may accumulate at a higher precision than
/// [`Self::accumulation_type`] and may ignore the signs of scales, so they match this composition up to accumulation
/// rounding and only for the non-negative finite scales that [`BlockQuantize`] produces.
///
/// Partial evaluation folds the operation when all inputs are known and stages it otherwise. Batching moves every
/// mapped axis to the front and materializes replicated inputs along a new leading axis, because each scale array
/// must keep the rank of its element array. The lifted operation pairs those leading axes as an additional batching
/// dimension, so repeated batching applies the same lift again without a rank ceiling.
///
/// This operation has no differentiation rule. Its scales are quantization metadata rather than differentiable
/// parameters, and treating them as constants would silently define a straight-through estimator that is not part of
/// the operation's semantics. The `scaled_matmul` primitive of JAX likewise has no differentiation rule. To train with
/// block-scaled formats, use [`block_scaled_dot`], which quantizes unquantized inputs and defines an explicit
/// gradient policy, like JAX's
/// [`jax.nn.scaled_dot_general`](https://docs.jax.dev/en/latest/_autosummary/jax.nn.scaled_dot_general.html).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScaledDotOperation {
    /// Contracting and batching dimension specification.
    dimensions: DotDimensionNumbers,

    /// Data type of the contraction accumulator and the output.
    accumulation_type: DataType,

    /// Whether the operation has a left scale input.
    has_lhs_scale: bool,

    /// Whether the operation has a right scale input.
    has_rhs_scale: bool,
}

impl ScaledDotOperation {
    /// Creates a new [`ScaledDotOperation`].
    ///
    /// # Parameters
    ///
    ///   - `dimensions`: Contracting and batching dimensions of the generalized dot product.
    ///   - `accumulation_type`: Data type of the contraction accumulator and the output. Type inference validates
    ///     that the `bf16` dequantized inputs can accumulate at this type.
    ///   - `has_lhs_scale`: Whether the inputs include a left scale array after the two element arrays.
    ///   - `has_rhs_scale`: Whether the inputs include a right scale array after the optional left scale array.
    #[inline]
    pub fn new(
        dimensions: DotDimensionNumbers,
        accumulation_type: DataType,
        has_lhs_scale: bool,
        has_rhs_scale: bool,
    ) -> Self {
        Self { dimensions, accumulation_type, has_lhs_scale, has_rhs_scale }
    }

    /// Returns the default dimension numbers that [`ScaledDot::scaled_dot`] uses for element arrays of rank `rank`.
    /// They contract the last left dimension with the penultimate right dimension and pair every preceding dimension
    /// as a batching dimension. For example, rank-2 inputs describe the matrix product `[M, K] × [K, N] → [M, N]`
    /// and rank-3 inputs describe the batched matrix product `[B, M, K] × [B, K, N] → [B, M, N]`. Returns a
    /// [`TypeError`] when `rank` is smaller than two.
    #[inline]
    pub fn default_dimensions(rank: usize) -> Result<DotDimensionNumbers, TypeError> {
        if rank < 2 {
            return Err(TypeError::invalid(format!(
                "default `{SCALED_DOT_OPERATION_NAME}` dimension numbers require inputs of rank at least 2 \
                 but got rank {rank}",
            )));
        }
        Ok(DotDimensionNumbers::new(vec![rank - 1], vec![rank - 2], (0..rank - 2).collect(), (0..rank - 2).collect()))
    }

    /// Returns the contracting and batching dimension specification of this [`ScaledDotOperation`].
    #[inline]
    pub fn dimensions(&self) -> &DotDimensionNumbers {
        &self.dimensions
    }

    /// Returns the data type of the contraction accumulator and the output of this [`ScaledDotOperation`].
    #[inline]
    pub fn accumulation_type(&self) -> DataType {
        self.accumulation_type
    }

    /// Returns whether this [`ScaledDotOperation`] has a left scale input.
    #[inline]
    pub fn has_lhs_scale(&self) -> bool {
        self.has_lhs_scale
    }

    /// Returns whether this [`ScaledDotOperation`] has a right scale input.
    #[inline]
    pub fn has_rhs_scale(&self) -> bool {
        self.has_rhs_scale
    }

    /// Returns the number of inputs of this [`ScaledDotOperation`].
    #[inline]
    fn input_count(&self) -> usize {
        2 + usize::from(self.has_lhs_scale) + usize::from(self.has_rhs_scale)
    }

    /// Splits `inputs` into the left and right element inputs followed by the optional left- and right-hand side
    /// scale inputs.
    fn split_inputs<'o, Input>(
        &self,
        inputs: &'o [Input],
    ) -> Result<(&'o Input, &'o Input, Option<&'o Input>, Option<&'o Input>), TypeError> {
        if inputs.len() != self.input_count() {
            return Err(TypeError::invalid(format!(
                "`{}` expects {} inputs but got {}",
                SCALED_DOT_OPERATION_NAME,
                self.input_count(),
                inputs.len(),
            )));
        }
        let lhs_scale = self.has_lhs_scale.then(|| &inputs[2]);
        let rhs_scale = self.has_rhs_scale.then(|| &inputs[inputs.len() - 1]);
        Ok((&inputs[0], &inputs[1], lhs_scale, rhs_scale))
    }
}

impl Display for ScaledDotOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for ScaledDotOperation {
    type Type = ArrayType;

    #[inline]
    fn name(&self) -> &'static str {
        SCALED_DOT_OPERATION_NAME
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayType],
        _region_interfaces: &[RegionInterface<ArrayType>],
    ) -> Result<Vec<ArrayType>, TypeError> {
        let (lhs, rhs, lhs_scale, rhs_scale) = self.split_inputs(input_types)?;
        ArrayType::validate_matching_manual_variation(SCALED_DOT_OPERATION_NAME, input_types.iter())?;

        let rank = lhs.rank();
        if std::iter::once(rhs).chain(lhs_scale).chain(rhs_scale).any(|input_type| input_type.rank() != rank) {
            return Err(TypeError::invalid(format!("`{SCALED_DOT_OPERATION_NAME}` inputs must have the same rank")));
        }

        for (index, input_type) in input_types.iter().enumerate() {
            let data_type = input_type.data_type();
            // Complex inputs are rejected because the `bf16` dequantization would silently drop their imaginary parts.
            if !data_type.is_real() && data_type != DataType::Boolean {
                return Err(TypeError::invalid(format!(
                    "`{SCALED_DOT_OPERATION_NAME}` input {index} must have a real numeric or Boolean element type \
                     but got `{data_type}`",
                )));
            }

            if !input_type.unreduced_axes().is_empty() {
                return Err(TypeError::invalid(format!(
                    "`{SCALED_DOT_OPERATION_NAME}` does not support unreduced inputs",
                )));
            }
        }

        // The scaled matrix units accumulate their `bf16` dequantized inputs at `bf16`, `f32`, or `f64` only,
        // which is narrower than what an ordinary dot accepts, so the accumulation type is validated here.
        if !matches!(self.accumulation_type, DataType::BF16 | DataType::F32 | DataType::F64) {
            return Err(TypeError::invalid(format!(
                "`{}` input data type `bf16` cannot accumulate at data type `{}`",
                SCALED_DOT_OPERATION_NAME, self.accumulation_type,
            )));
        }

        // Expanding each scale over its block keeps the placement of the block dimension. A scale can supply the only
        // mesh of its side, so infer the placement of the dequantized product before the contraction.
        let dequantized = |elements: &ArrayType, scales: Option<&ArrayType>| {
            let elements = elements.clone().with_data_type(DataType::BF16);
            let Some(scales) = scales else { return Ok::<_, TypeError>(elements) };
            if scales.sharding() == elements.sharding() && scales.memory() == elements.memory() {
                return Ok(elements);
            }

            let expanded =
                scales.clone().with_data_type(DataType::BF16).with_shape(elements.shape().clone()).with_layout(None);
            Ok(MulOperation::<ArrayType>::new().infer_output_types(&[elements, expanded], &[])?.remove(0))
        };

        let output_type = infer_dot_output_type(
            SCALED_DOT_OPERATION_NAME,
            &dequantized(lhs, lhs_scale)?,
            &dequantized(rhs, rhs_scale)?,
            &self.dimensions,
            DotPrecision::default(),
            Some(self.accumulation_type),
            None,
            false,
        )?;

        // Each present scale matches its element array along non-contracting dimensions. Along contracting dimensions,
        // static extents must have an integer ratio of at least two. Ratios that involve a dynamic extent are asserted
        // at runtime, except that two identical extents can never have such a ratio.
        for (side, input_type, scale_type, contracting_dimensions) in [
            ("left", lhs, lhs_scale, self.dimensions.lhs_contracting_dimensions()),
            ("right", rhs, rhs_scale, self.dimensions.rhs_contracting_dimensions()),
        ] {
            let Some(scale_type) = scale_type else { continue };
            for axis in 0..rank {
                let input_dimension = input_type.dimension(axis);
                let scale_dimension = scale_type.dimension(axis);
                if !contracting_dimensions.contains(&axis) {
                    if input_dimension != scale_dimension {
                        return Err(TypeError::invalid(format!(
                            "`{SCALED_DOT_OPERATION_NAME}` {side} dimension {axis} has size `{input_dimension}` \
                             but its scale has size `{scale_dimension}`",
                        )));
                    }
                    continue;
                }

                match (input_dimension.value(), scale_dimension.value()) {
                    (_, Some(0)) => {
                        return Err(TypeError::invalid(format!(
                            "`{SCALED_DOT_OPERATION_NAME}` {side} contracting dimension {axis} has an empty scale, \
                             but scale sizes must be positive",
                        )));
                    }
                    (Some(input_size), Some(scale_size)) if input_size % scale_size != 0 => {
                        return Err(TypeError::invalid(format!(
                            "`{SCALED_DOT_OPERATION_NAME}` {side} contracting dimension {axis} has size {input_size}, \
                             which is not divisible by its scale size {scale_size}",
                        )));
                    }
                    (Some(input_size), Some(scale_size)) if input_size / scale_size < 2 => {
                        return Err(TypeError::invalid(format!(
                            "`{SCALED_DOT_OPERATION_NAME}` {side} contracting dimension {axis} must be at least twice \
                             as large as its scale but has ratio {}",
                            input_size / scale_size,
                        )));
                    }
                    _ if input_dimension == scale_dimension => {
                        return Err(TypeError::invalid(format!(
                            "`{SCALED_DOT_OPERATION_NAME}` {side} contracting dimension {axis} must be at least twice \
                             as large as its scale but both have size `{input_dimension}`",
                        )));
                    }
                    _ => {}
                }
            }
        }

        Ok(vec![output_type])
    }

    #[inline]
    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, self.name())?.bracketed(|operation| {
            operation.field("dimensions", &self.dimensions)?;
            operation.field("accumulation_type", self.accumulation_type)?;
            operation.field("lhs_scale", self.has_lhs_scale)?;
            operation.field("rhs_scale", self.has_rhs_scale)
        })
    }
}

impl<C: Domain<Type = ArrayType>> InterpretableOperation<C> for ScaledDotOperation
where
    <C::Value as Value>::Dispatch: ScaledDotInterpretation<C>,
{
    #[inline]
    fn interpret<D: InterpretationDriver<C>>(
        &self,
        _context: &C,
        _driver: &D,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError> {
        <C::Value as Value>::Dispatch::interpret_scaled_dot(self, inputs)
    }
}

impl<C: Context<Type = ArrayType>> PartiallyEvaluatableOperation<C> for ScaledDotOperation where
    C::Operation: From<ScaledDotOperation>
{
}

impl<C: Context<Type = ArrayType>, P: ArrayExtentBatchingPolicy<C>> BatchableOperation<C, ArrayBatchingPolicy<P>>
    for ScaledDotOperation
where
    ScaledDotOperation: InterpretableOperation<C>,
{
    fn batch<D: BatchingDriver<C, ArrayBatchingPolicy<P>>>(
        &self,
        context: &BatchingContext<C, ArrayBatchingPolicy<P>>,
        _driver: &D,
        inputs: &[ArrayBatch<C::Value>],
    ) -> Result<Vec<ArrayBatch<C::Value>>, BatchingError> {
        if inputs.len() != self.input_count() {
            return Err(ProgramError::InvalidInputCount { expected: self.input_count(), actual: inputs.len() }.into());
        }

        self.dimensions.validate(
            SCALED_DOT_OPERATION_NAME,
            inputs[0].unbatched_type().rank(),
            inputs[1].unbatched_type().rank(),
        )?;

        if inputs.iter().all(|input| input.batch_axis().is_replicated()) {
            return self.interpret_with_batch_axes(context, inputs, &[BatchAxis::replicated()]);
        }

        validate_common_mapped_dimension(SCALED_DOT_OPERATION_NAME, inputs)?;

        // Every scale array must keep the rank of its element array, so every input moves its mapped axis to the front
        // or, when it is replicated, materializes one there through the active policy, which keeps a dynamic mapped
        // extent a first-class value. The lifted dimension numbers then pair those leading axes as a new batching
        // dimension and shift the existing dimension numbers past them.
        let aligned_inputs = inputs
            .iter()
            .map(|input| P::match_axis(context, input, Axis::from(0)))
            .collect::<Result<Vec<_>, _>>()?;
        let (dimensions, output_axis) = self.dimensions.batched(
            inputs[0].unbatched_type().rank(),
            inputs[1].unbatched_type().rank(),
            Some(0),
            Some(0),
        );
        let lifted_operation = Self::new(dimensions, self.accumulation_type, self.has_lhs_scale, self.has_rhs_scale);
        lifted_operation.interpret_with_batch_axes(
            context,
            aligned_inputs.as_slice(),
            &[BatchAxis::from_optional_position(output_axis)],
        )
    }
}

impl<C: Context<Type = ArrayType>> DifferentiableOperation<C> for ScaledDotOperation
where
    C::Operation: From<ScaledDotOperation>,
{
    #[inline]
    fn jvp<D: DifferentiationDriver<C>, P: DifferentiationPolicy<C>>(
        &self,
        _context: &DifferentiationContext<C, P>,
        _driver: &D,
        _inputs: &[DifferentiationDual<C::Value>],
    ) -> Result<Vec<DifferentiationDual<C::Value>>, DifferentiationError> {
        // Refer to the documentation of `ScaledDotOperation` for why this operation has no differentiation rule.
        // Pairing its outputs with zero tangents instead would silently treat the scales as constants.
        Err(ProgramError::UnsupportedOperation {
            message: format!("`{SCALED_DOT_OPERATION_NAME}` does not support differentiation"),
        }
        .into())
    }
}

impl_non_transposable_operation!(ScaledDotOperation);

impl<C: Domain<Type = ArrayIrType>> MemberInterpretableOperation<C> for ScaledDotOperation
where
    C::Value: ValueProjection<ArrayType>,
    <C::Value as ValueProjection<ArrayType>>::Projected: Value<Type = ArrayType> + ConvertElementType + Dot,
    BlockQuantizedValue<C::Value>: BlockDequantize<Output = C::Value>,
{
    fn interpret_in_parent<D: InterpretationDriver<C>>(
        &self,
        _context: &C,
        _driver: &D,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError> {
        // The array boundary stays homogeneous, but its composition needs the parent domain's dimension values for
        // runtime extent reads and ratio assertions. XLA decomposition traces call this rule directly.
        let (lhs, rhs, lhs_scale, rhs_scale) = self.split_inputs(inputs)?;
        let input_types = inputs
            .iter()
            .map(|value| Ok(<&ArrayType>::try_from(value.r#type().as_ref())?.clone()))
            .collect::<Result<Vec<_>, TypeError>>()?;
        self.infer_output_types(&input_types, &[])?;

        let lhs = match lhs_scale {
            Some(scale) => ValueProjection::<ArrayType>::into_projected(
                BlockQuantizedValue::new(lhs.clone(), scale.clone())
                    .block_dequantize(self.dimensions.lhs_contracting_dimensions(), DataType::BF16)?,
            )?,
            None => ValueProjection::<ArrayType>::into_projected(lhs.clone())?.convert_element_type(DataType::BF16)?,
        };

        let rhs = match rhs_scale {
            Some(scale) => ValueProjection::<ArrayType>::into_projected(
                BlockQuantizedValue::new(rhs.clone(), scale.clone())
                    .block_dequantize(self.dimensions.rhs_contracting_dimensions(), DataType::BF16)?,
            )?,
            None => ValueProjection::<ArrayType>::into_projected(rhs.clone())?.convert_element_type(DataType::BF16)?,
        };

        let output = if self.accumulation_type == DataType::BF16 {
            lhs.dot(&rhs, &self.dimensions)?
        } else {
            lhs.dot_with_accumulation_type(&rhs, &self.dimensions, self.accumulation_type)?
        };

        Ok(vec![ValueProjection::<ArrayType>::from_projected(output)])
    }
}

/// Name used in diagnostics for [`ScaledDot::scaled_matmul`].
const SCALED_MATMUL_NAME: &str = "scaled_matmul";

/// Generalized dot product capability for [`BlockQuantizedValue`]. Both representations supply their element and block
/// scale arrays to [`ScaledDotOperation`] through their context, retaining the primitive and its backend lowering.
/// Their optional global scales multiply the contraction result afterwards. This frontend inherits the primitive's
/// rejection of differentiation. Use [`BlockScaledDot`] to train from unquantized floating-point inputs with an
/// explicit policy.
///
/// Blanket implementations compose primitive contraction, broadcasting, multiplication, and conversion. Homogeneous
/// values, including projected array views, require a static output shape when global scales are present. Parent
/// array IR values additionally support dynamic output extents with rank-0 global scales through dimension reads
/// and dynamic broadcasting. Grouped global scales (refer to [`BlockQuantizedValue`]) are placed along the output
/// dimensions of their groups with static shape operations, so they require static shapes in both universes.
/// Values covered by a blanket implementation cannot supply another implementation of this capability.
///
/// The value parameter `V` identifies the array representation carried by [`BlockQuantizedValue`] and returned by
/// the contraction. The implementations for [`BlockQuantizedValue`] infer it from the elements and scales.
///
/// The universe parameter `T` selects [`ArrayType`] for homogeneous array representations and [`ArrayIrType`] for
/// array IR representations. Both parameters are explicit because `V` follows `T` and has no meaningful default for
/// a structured receiver. The `capability` attribute is omitted because it requires a default universe parameter.
pub trait ScaledDot<T, V: Parameter>: Capability + Sized {
    /// Contracts both representations' elements with their block scales, then multiplies the result by their global
    /// scales, treating an absent global scale as `1`. Elements and block scales follow [`ScaledDotOperation`]'s
    /// requirements. Each present global scale must be a real floating-point array of rank 0 or a grouped global
    /// scale of its elements (refer to [`BlockQuantizedValue`]) with the extent one along every contracting dimension
    /// of its side, because a scale that varied within a contraction could not multiply its result. Known rank,
    /// shape, and data type violations are rejected before staging any operations.
    ///
    /// If both global scales are present and have rank 0, their product is computed first using ordinary arithmetic
    /// type promotion. That product, or the single present global scale, is broadcast at its own precision and
    /// multiplied with the contraction result using arithmetic type promotion. A grouped global scale is instead
    /// broadcast along the output dimensions of its batching and free dimensions, and the result is multiplied by
    /// each global scale in turn. The final result is converted to `accumulation_type`. This preserves global-scale
    /// precision until after contraction rather than narrowing either input beforehand.
    ///
    /// # Parameters
    ///
    ///   - `rhs`: Right block-quantized representation.
    ///   - `dimensions`: Optional dimension numbers. They default to [`ScaledDotOperation::default_dimensions`]
    ///     for the rank of the element arrays.
    ///   - `accumulation_type`: Contraction accumulator and final output data type, defaulting to `f32`.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for invalid representations, dimensions, accumulation type, unsupported shapes,
    /// or a failed component operation.
    fn scaled_dot(
        &self,
        rhs: &BlockQuantizedValue<V>,
        dimensions: Option<&DotDimensionNumbers>,
        accumulation_type: Option<DataType>,
    ) -> Result<V, ProgramError>;

    /// Computes the rank-3 batched matrix product `[B, M, K] × [B, N, K] → [B, M, N]` with last-dimension
    /// contraction and leading batch dimensions. Both element and block-scale arrays must have rank 3. Global
    /// scales follow [`Self::scaled_dot`] (i.e., a grouped global scale has the shape `[B, M, 1]` or `[B, N, 1]`
    /// up to extents of one), as do precision and errors.
    ///
    /// # Parameters
    ///
    ///   - `rhs`: Right block-quantized representation.
    ///   - `accumulation_type`: Contraction accumulator and final output data type, defaulting to `f32`.
    fn scaled_matmul(
        &self,
        rhs: &BlockQuantizedValue<V>,
        accumulation_type: Option<DataType>,
    ) -> Result<V, ProgramError>;
}

impl<V> ScaledDot<ArrayType, V> for BlockQuantizedValue<V>
where
    V: Value<Type = ArrayType>
        + Broadcast
        + ConvertElementType
        + Mul
        + ManualVariationAlignment<ArrayType>
        + Reshape
        + Transpose,
    V::Domain: Context<Operation: From<ScaledDotOperation>>,
{
    fn scaled_dot(
        &self,
        rhs: &BlockQuantizedValue<V>,
        dimensions: Option<&DotDimensionNumbers>,
        accumulation_type: Option<DataType>,
    ) -> Result<V, ProgramError> {
        let output_type = validate_scaled_dot_inputs(self, rhs, dimensions, accumulation_type)?;
        if (self.global_scale.is_some() || rhs.global_scale.is_some()) && output_type.static_shape().is_none() {
            return Err(TypeError::invalid(format!(
                "`{SCALED_DOT_OPERATION_NAME}` homogeneous global scaling requires a static output shape; \
                 use array IR values for dynamic extents",
            ))
            .into());
        }
        let dimensions = match dimensions {
            Some(dimensions) => dimensions.clone(),
            None => ScaledDotOperation::default_dimensions(self.elements.r#type().rank())?,
        };

        // Rank-0 global scales multiply the whole result, so their product is formed first. A grouped global scale
        // multiplies the result along the output dimensions of its own groups, so each scale is expanded on its own.
        let grouped_global_scales = [self, rhs]
            .iter()
            .any(|side| side.global_scale.as_ref().is_some_and(|global_scale| global_scale.r#type().rank() != 0));
        let global_scale = match (&self.global_scale, &rhs.global_scale) {
            _ if grouped_global_scales => None,
            (Some(lhs), Some(rhs)) => Some(lhs.mul(rhs)?),
            (Some(scale), None) | (None, Some(scale)) => Some(scale.clone()),
            (None, None) => None,
        };

        let operation = ScaledDotOperation::new(dimensions.clone(), output_type.data_type(), true, true);
        let inputs = V::align_manual_variation(&[
            self.elements.clone(),
            rhs.elements.clone(),
            self.scales.clone(),
            rhs.scales.clone(),
        ])?;

        let mut outputs = self.elements.domain().bind(operation, Vec::new(), &inputs)?;
        check_count!("output", outputs, 1, ProgramError);
        let mut output = outputs.remove(0);

        if let Some(global_scale) = global_scale {
            let mut expanded_type = global_scale.r#type().into_owned();
            for (axis, &extent) in output_type.static_shape().unwrap().dimensions().iter().enumerate() {
                expanded_type = expanded_type.with_inserted_dimension(axis, Dimension::Static(extent))?;
            }
            output = output.mul(&global_scale.broadcast(expanded_type, &[])?)?;
        }

        if grouped_global_scales {
            output = apply_grouped_scales(self, rhs, &dimensions, output, Mul::mul)?;
        }

        output.convert_element_type(output_type.data_type())
    }

    #[inline]
    fn scaled_matmul(
        &self,
        rhs: &BlockQuantizedValue<V>,
        accumulation_type: Option<DataType>,
    ) -> Result<V, ProgramError> {
        validate_scaled_matmul_inputs(self, rhs)?;
        self.scaled_dot(rhs, Some(&DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![0])), accumulation_type)
    }
}

impl<V> ScaledDot<ArrayIrType, V> for BlockQuantizedValue<V>
where
    V: Value<Type = ArrayIrType> + DimensionSize<Extent = V> + DynamicBroadcast + Mul + ValueProjection<ArrayType>,
    V::Projected: Value<Type = ArrayType> + ConvertElementType,
    BlockQuantizedValue<V::Projected>: ScaledDot<ArrayType, V::Projected>,
{
    fn scaled_dot(
        &self,
        rhs: &BlockQuantizedValue<V>,
        dimensions: Option<&DotDimensionNumbers>,
        accumulation_type: Option<DataType>,
    ) -> Result<V, ProgramError> {
        let output_type = validate_scaled_dot_inputs(self, rhs, dimensions, accumulation_type)?;

        // Grouped global scales are placed along the output dimensions with static shape operations, so the whole
        // contraction is delegated to the homogeneous composition, which requires static shapes for them.
        let array_type = |value: &V| Ok::<_, TypeError>(<&ArrayType>::try_from(value.r#type().as_ref())?.clone());
        let mut grouped_global_scales = false;
        for global_scale in [&self.global_scale, &rhs.global_scale].into_iter().flatten() {
            grouped_global_scales |= array_type(global_scale)?.rank() != 0;
        }

        if grouped_global_scales {
            let project = |side: &BlockQuantizedValue<V>| {
                Ok::<_, ProgramError>(BlockQuantizedValue {
                    elements: ValueProjection::<ArrayType>::into_projected(side.elements.clone())?,
                    scales: ValueProjection::<ArrayType>::into_projected(side.scales.clone())?,
                    global_scale: side
                        .global_scale
                        .as_ref()
                        .map(|global_scale| ValueProjection::<ArrayType>::into_projected(global_scale.clone()))
                        .transpose()?,
                })
            };
            let output = project(self)?.scaled_dot(&project(rhs)?, dimensions, Some(output_type.data_type()))?;
            return Ok(ValueProjection::<ArrayType>::from_projected(output));
        }

        let global_scale = match (&self.global_scale, &rhs.global_scale) {
            (Some(lhs), Some(rhs)) => Some(lhs.mul(rhs)?),
            (Some(scale), None) | (None, Some(scale)) => Some(scale.clone()),
            (None, None) => None,
        };

        // Global-free member representations preserve dynamic primitive binding in the projected context. Apply
        // global scales only in the parent universe, where their runtime broadcast extents remain available.
        let lhs = BlockQuantizedValue::new(
            ValueProjection::<ArrayType>::into_projected(self.elements.clone())?,
            ValueProjection::<ArrayType>::into_projected(self.scales.clone())?,
        );
        let rhs = BlockQuantizedValue::new(
            ValueProjection::<ArrayType>::into_projected(rhs.elements.clone())?,
            ValueProjection::<ArrayType>::into_projected(rhs.scales.clone())?,
        );
        let output = lhs.scaled_dot(&rhs, dimensions, Some(output_type.data_type()))?;
        let output = <V as ValueProjection<ArrayType>>::from_projected(output);
        let output = match global_scale {
            Some(global_scale) => {
                let dimensions =
                    (0..output_type.rank()).map(|axis| output.dimension_size(axis)).collect::<Result<Vec<_>, _>>()?;
                output.mul(&global_scale.dynamic_broadcast(&dimensions, &[])?)?
            }
            None => output,
        };

        Ok(ValueProjection::<ArrayType>::from_projected(
            ValueProjection::<ArrayType>::into_projected(output)?.convert_element_type(output_type.data_type())?,
        ))
    }

    #[inline]
    fn scaled_matmul(
        &self,
        rhs: &BlockQuantizedValue<V>,
        accumulation_type: Option<DataType>,
    ) -> Result<V, ProgramError> {
        validate_scaled_matmul_inputs(self, rhs)?;
        self.scaled_dot(rhs, Some(&DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![0])), accumulation_type)
    }
}

/// Selects primitive binding or eager decomposition using the sealed [`Value::Dispatch`] markers. Domain-dispatched
/// values bind [`ScaledDotOperation`] through their own context, preserving its backend lowering and rejection of
/// differentiation when interpretation is used during replay or batching. Direct eager values execute the
/// [`BlockDequantize`] and [`Dot`] composition instead, because rebinding the primitive through their eager
/// context would recursively invoke the same interpretation rule.
///
/// [`ScaledDot`] cannot provide this routing. Its structured inputs require both block scales and it binds the
/// primitive, while primitive interpretation also accepts absent block scales and must bottom out in eager
/// computations. Keeping this dispatch private supports both execution paths without introducing another public
/// capability with separate element and scale inputs.
trait ScaledDotInterpretation<C: Domain<Type = ArrayType>> {
    /// Executes the primitive for direct values or binds it through a domain-dispatched value's own context.
    fn interpret_scaled_dot(operation: &ScaledDotOperation, inputs: &[C::Value])
    -> Result<Vec<C::Value>, ProgramError>;
}

impl<C: Domain<Type = ArrayType>> ScaledDotInterpretation<C> for ValueDomainDispatch
where
    C::Value: Value<Dispatch = ValueDomainDispatch> + ManualVariationAlignment<ArrayType>,
    <C::Value as Value>::Domain: Context<Operation: From<ScaledDotOperation>>,
{
    #[inline]
    fn interpret_scaled_dot(
        operation: &ScaledDotOperation,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError> {
        operation.split_inputs(inputs)?;
        let inputs = C::Value::align_manual_variation(inputs)?;
        inputs[0].domain().bind(operation.clone(), Vec::new(), &inputs)
    }
}

impl<C: Domain<Type = ArrayType>> ScaledDotInterpretation<C> for ValueDirectDispatch
where
    C::Value: Value<Dispatch = ValueDirectDispatch> + ConvertElementType + Dot,
    BlockQuantizedValue<C::Value>: BlockDequantize<Output = C::Value>,
{
    fn interpret_scaled_dot(
        operation: &ScaledDotOperation,
        inputs: &[C::Value],
    ) -> Result<Vec<C::Value>, ProgramError> {
        let (lhs, rhs, lhs_scale, rhs_scale) = operation.split_inputs(inputs)?;
        let input_types = inputs.iter().map(|input| input.r#type().into_owned()).collect::<Vec<_>>();
        operation.infer_output_types(&input_types, &[])?;
        let lhs = match lhs_scale {
            Some(scales) => BlockQuantizedValue::new(lhs.clone(), scales.clone())
                .block_dequantize(operation.dimensions.lhs_contracting_dimensions(), DataType::BF16)?,
            None => lhs.convert_element_type(DataType::BF16)?,
        };
        let rhs = match rhs_scale {
            Some(scales) => BlockQuantizedValue::new(rhs.clone(), scales.clone())
                .block_dequantize(operation.dimensions.rhs_contracting_dimensions(), DataType::BF16)?,
            None => rhs.convert_element_type(DataType::BF16)?,
        };
        let output = if operation.accumulation_type == DataType::BF16 {
            lhs.dot(&rhs, &operation.dimensions)?
        } else {
            lhs.dot_with_accumulation_type(&rhs, &operation.dimensions, operation.accumulation_type)?
        };
        Ok(vec![output])
    }
}

/// Models the variation transitions of the value capabilities on descriptors only. The capabilities still stage the
/// transitions themselves so their transposes sum the corresponding cotangents across devices.
fn align_scaled_dot_types(input_types: Vec<ArrayType>) -> Result<Vec<ArrayType>, ProgramError> {
    vary_over_missing_manual_axes(
        input_types.clone(),
        &input_types,
        &manual_variation_axes(&input_types),
        |input, axis, mesh| {
            let input = match input.sharding() {
                Some(sharding) if sharding.mesh() != mesh => {
                    return Err(TypeError::invalid(format!(
                        "`{SCALED_DOT_OPERATION_NAME}` input mesh does not match the mesh of manual axis `{axis}`",
                    ))
                    .into());
                }
                Some(_) => input,
                None => {
                    let rank = input.rank();
                    input.with_sharding(Sharding::replicated(mesh.clone(), rank)).map_err(TypeError::from)?
                }
            };
            Ok(ParallelVaryOperation::new(axis.to_string()).infer_output_types(&[input], &[])?.remove(0))
        },
    )
}

/// Multiplies a contraction by each grouped global scale along its own batching and free dimensions. Use the same
/// dimension mapping to infer the result placement of a specialized contraction and to stage the portable one.
fn apply_grouped_scales<V: Value<Type = ArrayType> + Broadcast + Reshape + Transpose>(
    lhs: &BlockQuantizedValue<V>,
    rhs: &BlockQuantizedValue<V>,
    dimensions: &DotDimensionNumbers,
    mut output: V,
    multiply: impl Fn(&V, &V) -> Result<V, ProgramError>,
) -> Result<V, ProgramError> {
    let output_type = output.r#type().into_owned();
    let output_shape = output_type.static_shape().unwrap();
    let batch_count = dimensions.lhs_batching_dimensions().len();
    let lhs_rank = lhs.elements.r#type().rank();
    let lhs_free_count = lhs_rank - batch_count - dimensions.lhs_contracting_dimensions().len();
    let sides = [
        (lhs, dimensions.lhs_batching_dimensions(), dimensions.lhs_contracting_dimensions(), batch_count),
        (
            rhs,
            dimensions.rhs_batching_dimensions(),
            dimensions.rhs_contracting_dimensions(),
            batch_count + lhs_free_count,
        ),
    ];

    for (side, batching_dimensions, contracting_dimensions, free_offset) in sides {
        let Some(global_scale) = &side.global_scale else { continue };
        let (global_scale, output_axes) = if global_scale.r#type().rank() == 0 {
            (global_scale.clone(), Vec::new())
        } else {
            // The output lists batch axes first, then the left input's free axes and the right input's.
            // Move the singleton contracting axes to the end so the reshape can drop them.
            let shape = side.elements.r#type().static_shape().unwrap();
            let extents = shape.dimensions();
            let free_dimensions = (0..extents.len())
                .filter(|axis| !batching_dimensions.contains(axis) && !contracting_dimensions.contains(axis))
                .collect::<Vec<_>>();
            let grouped_shape = extents
                .iter()
                .enumerate()
                .map(|(axis, &extent)| {
                    Dimension::Static(if contracting_dimensions.contains(&axis) { 1 } else { extent })
                })
                .collect::<Vec<_>>();
            let global_scale = global_scale.broadcast_to(Shape::new(grouped_shape))?;
            let permutation = batching_dimensions
                .iter()
                .chain(&free_dimensions)
                .chain(contracting_dimensions)
                .copied()
                .collect::<Vec<_>>();
            let global_scale = if permutation.iter().enumerate().all(|(index, &axis)| index == axis) {
                global_scale
            } else {
                global_scale.transpose(permutation)?
            };
            let kept_shape = batching_dimensions
                .iter()
                .chain(&free_dimensions)
                .map(|&axis| Dimension::Static(extents[axis]))
                .collect::<Vec<_>>();
            let output_axes = (0..batching_dimensions.len())
                .chain(free_offset..free_offset + free_dimensions.len())
                .collect::<Vec<_>>();
            (global_scale.reshape(Shape::new(kept_shape))?, output_axes)
        };

        let mut expanded_type = global_scale.r#type().into_owned();
        for (axis, &extent) in output_shape.dimensions().iter().enumerate() {
            if !output_axes.contains(&axis) {
                expanded_type = expanded_type.with_inserted_dimension(axis, Dimension::Static(extent))?;
            }
        }

        output = multiply(&output, &global_scale.broadcast(expanded_type, &output_axes)?)?;
    }

    Ok(output)
}

/// Validates both representations and infers the contraction output before any operations are staged.
fn validate_scaled_dot_inputs<P>(
    lhs: &BlockQuantizedValue<P>,
    rhs: &BlockQuantizedValue<P>,
    dimensions: Option<&DotDimensionNumbers>,
    accumulation_type: Option<DataType>,
) -> Result<ArrayType, ProgramError>
where
    P: Parameter + Typed<Type: ArrayMemberType>,
{
    let input_types = [&lhs.elements, &rhs.elements, &lhs.scales, &rhs.scales]
        .into_iter()
        .map(|value| Ok(value.r#type().as_array_type()?.clone()))
        .collect::<Result<Vec<_>, TypeError>>()?;

    let mut grouped_global_scales = false;
    let sides = [("left", &lhs.global_scale, &input_types[0]), ("right", &rhs.global_scale, &input_types[1])];
    for (name, global_scale, elements) in sides {
        if let Some(global_scale) = global_scale {
            let r#type = global_scale.r#type();
            let r#type = r#type.as_array_type()?;
            if !has_global_scale_shape(r#type, elements)
                || !r#type.data_type().is_floating_point()
                || !r#type.data_type().is_real()
            {
                return Err(TypeError::invalid(format!(
                    "`{SCALED_DOT_OPERATION_NAME}` {name} global scale must be a real floating-point array of rank 0 \
                     or with the shape of the elements `{elements}` up to extents of one but got `{type}`",
                ))
                .into());
            }
            grouped_global_scales |= r#type.rank() != 0;
        }
    }

    let input_types = align_scaled_dot_types(input_types)?;
    let dimensions = match dimensions {
        Some(dimensions) => dimensions.clone(),
        None => ScaledDotOperation::default_dimensions(input_types[0].rank())?,
    };

    let operation = ScaledDotOperation::new(dimensions.clone(), accumulation_type.unwrap_or(DataType::F32), true, true);
    let output_type = operation.infer_output_types(&input_types, &[])?.remove(0);

    // Type inference has validated the dimension numbers, so they index the global scales of the same rank. A scale
    // that varied along a contracting dimension would have to scale the terms of the contraction individually.
    if grouped_global_scales {
        let sides = [
            ("left", &lhs.global_scale, dimensions.lhs_contracting_dimensions()),
            ("right", &rhs.global_scale, dimensions.rhs_contracting_dimensions()),
        ];
        for (name, global_scale, contracting_dimensions) in sides {
            let Some(global_scale) = global_scale else { continue };
            let r#type = global_scale.r#type();
            let r#type = r#type.as_array_type()?;
            if r#type.rank() != 0
                && let Some(&axis) =
                    contracting_dimensions.iter().find(|&&axis| r#type.dimension(axis).value() != Some(1))
            {
                return Err(TypeError::invalid(format!(
                    "`{SCALED_DOT_OPERATION_NAME}` {name} global scale `{type}` must have extent one along \
                     contracting dimension {axis}",
                ))
                .into());
            }
        }

        if input_types[..2].iter().chain([&output_type]).any(|r#type| r#type.static_shape().is_none()) {
            return Err(TypeError::invalid(format!(
                "`{SCALED_DOT_OPERATION_NAME}` grouped global scales require static shapes",
            ))
            .into());
        }
    }

    Ok(output_type)
}

/// Validates the rank-3 element and block-scale arrays required by the matrix-product frontend.
fn validate_scaled_matmul_inputs<P>(
    lhs: &BlockQuantizedValue<P>,
    rhs: &BlockQuantizedValue<P>,
) -> Result<(), ProgramError>
where
    P: Parameter + Typed<Type: ArrayMemberType>,
{
    for value in [&lhs.elements, &rhs.elements, &lhs.scales, &rhs.scales] {
        if value.r#type().as_array_type()?.rank() != 3 {
            return Err(TypeError::invalid(format!("`{SCALED_MATMUL_NAME}` expects rank-3 inputs")).into());
        }
    }
    Ok(())
}

/// Name of the composite calls that [`BlockScaledDot`] stages.
const BLOCK_SCALED_DOT_NAME: &str = "block_scaled_dot";

/// Element and scale formats of one input of a block-scaled matrix product, which [`BlockScaledDotConfiguration`]
/// assigns to the left-hand side input, the right-hand side input, and/or the gradients. The scale data type selects
/// the [`BlockQuantize`] recipe and the [`BlockScaleRule`] selects a variant of it. Formats with
/// [`F8E4M3FN`](DataType::F8E4M3FN) scales (e.g., `NVFP4`) use a global scale in addition to their block scales.
/// [`BlockScaledDot::call`] accepts or computes this global scale. [`BlockScaleRule::Nvfp4`] derives it from the
/// maximum of each [slice](Nvfp4GlobalScaling::PerSlice) or [group](Nvfp4GlobalScaling::PerGroup).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BlockScaleFormat {
    /// Number of consecutive values along the contracting dimension that share one scale.
    block_size: usize,

    /// Data type of the quantized elements.
    element_type: DataType,

    /// Data type of the block scales.
    scale_type: DataType,

    /// Rule that derives the scale of each block.
    scale_rule: BlockScaleRule,
}

impl BlockScaleFormat {
    /// Creates a new [`BlockScaleFormat`] with the [standard](BlockScaleRule::Standard) scale rule.
    /// [`block_scaled_dot`] validates the format against the requirements of
    /// [`BlockQuantize::block_quantize_with_options`].
    #[inline]
    pub const fn new(block_size: usize, element_type: DataType, scale_type: DataType) -> Self {
        Self { block_size, element_type, scale_type, scale_rule: BlockScaleRule::Standard }
    }

    /// Returns the `NVFP4` format of NVIDIA, which has blocks of 16 [`F4E2M1FN`](DataType::F4E2M1FN) elements with
    /// [`F8E4M3FN`](DataType::F8E4M3FN) scales.
    #[inline]
    pub const fn nvfp4() -> Self {
        Self::new(16, DataType::F4E2M1FN, DataType::F8E4M3FN)
    }

    /// Returns the OCP `MXFP8` format, which has blocks of 32 [`F8E4M3FN`](DataType::F8E4M3FN) elements with
    /// [`F8E8M0FNU`](DataType::F8E8M0FNU) scales.
    #[inline]
    pub const fn mxfp8() -> Self {
        Self::new(32, DataType::F8E4M3FN, DataType::F8E8M0FNU)
    }

    /// Returns the OCP `MXFP4` format, which has blocks of 32 [`F4E2M1FN`](DataType::F4E2M1FN) elements wit
    /// [`F8E8M0FNU`](DataType::F8E8M0FNU) scales.
    #[inline]
    pub const fn mxfp4() -> Self {
        Self::new(32, DataType::F4E2M1FN, DataType::F8E8M0FNU)
    }

    /// Returns this format with the provided [`BlockScaleRule`] for the scale of each block, which must apply to the
    /// element and scale data types of this format.
    #[inline]
    pub const fn with_scale_rule(mut self, scale_rule: BlockScaleRule) -> Self {
        self.scale_rule = scale_rule;
        self
    }

    /// Returns the number of consecutive values along the contracting dimension that share one scale.
    #[inline]
    pub const fn block_size(&self) -> usize {
        self.block_size
    }

    /// Returns the data type of the quantized elements.
    #[inline]
    pub const fn element_type(&self) -> DataType {
        self.element_type
    }

    /// Returns the data type of the block scales.
    #[inline]
    pub const fn scale_type(&self) -> DataType {
        self.scale_type
    }

    /// Returns the [`BlockScaleRule`] that derives the scale of each block.
    #[inline]
    pub const fn scale_rule(&self) -> BlockScaleRule {
        self.scale_rule
    }

    /// Returns whether this format uses a global scale in addition to its block scales (i.e., whether it has
    /// [`F8E4M3FN`](DataType::F8E4M3FN) scales), which corresponds to the `NVFP4` format of NVIDIA.
    #[inline]
    pub fn has_global_scale(&self) -> bool {
        self.scale_type == DataType::F8E4M3FN
    }

    /// Computes the current global scale from a scalar `f32` or `f64` maximum magnitude. This maps the maximum to the
    /// largest element and block scale. Clamping to the smallest normal value keeps the scale positive when all values
    /// are zero. Formats with [`BlockScaleRule::Nvfp4`] compute their own scales.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if the format does not use a standard linear global scale, the maximum is not a
    /// scalar of the expected type, or computing the scale fails.
    pub fn current_scale<V: Value<Type = ArrayType> + Clamp + Div>(&self, maximum: &V) -> Result<V, ProgramError>
    where
        V::Domain: Fill<f64, V>,
    {
        let data_type = maximum.r#type().data_type();

        if !self.has_global_scale() || self.scale_rule != BlockScaleRule::Standard {
            return Err(TypeError::invalid("format does not use a current scalar global scale").into());
        }

        if !matches!(data_type, DataType::F32 | DataType::F64) || maximum.r#type().rank() != 0 {
            return Err(TypeError::invalid("current global scaling requires a scalar `f32` or `f64` maximum").into());
        }

        let scalar = |constant: f64| maximum.domain().fill(&ArrayType::scalar(data_type), constant);
        let scale = maximum.div(&scalar(self.largest_unclipped_value()?)?)?;
        let smallest = if data_type == DataType::F64 { f64::MIN_POSITIVE } else { 2f64.powi(-126) };
        scale.clamp(&scalar(smallest)?, &scalar(f64::INFINITY)?)
    }

    /// Returns the largest dequantized magnitude of a value that does not clip when scaled by a unit global scale
    /// (i.e., the product of the largest finite element and scale magnitudes).
    fn largest_unclipped_value(&self) -> Result<f64, TypeError> {
        let scale_max = if self.has_global_scale() { 448.0 } else { 127.0f64.exp2() };
        Ok(BlockElementFormat::new(self.element_type)?.max * scale_max)
    }

    /// Checks the element and scale layouts that tile expansion and packed gathers rely on when a [`BlockQuantizer`]
    /// replaces the portable implementation.
    fn validate_quantized_types(
        &self,
        input: &ArrayType,
        axes: &[usize],
        elements: &ArrayType,
        scales: &ArrayType,
    ) -> Result<(), TypeError> {
        if elements.data_type() != self.element_type
            || elements.shape() != input.shape()
            || scales.data_type() != self.scale_type
            || scales.rank() != input.rank()
            || (0..input.rank()).any(|axis| {
                let divisor = if axes.contains(&axis) { self.block_size } else { 1 };
                scales.dimension(axis).value() != input.dimension(axis).value().map(|size| size / divisor)
            })
        {
            return Err(TypeError::invalid(format!(
                "block quantizer returned incompatible elements `{elements}` and scales `{scales}` for input `{input}`",
            )));
        }

        Ok(())
    }
}

/// Source of the global scales of [`BlockScaleFormat`]s that use global scales.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlockScaledGlobalScaling {
    /// Global scales are optional inputs of [`BlockScaledDot::call`], and absent ones are `1` for the standard rule.
    /// [`Nvfp4GlobalScaling::PerGroup`] takes optional maxima and [`Nvfp4GlobalScaling::PerSlice`] computes its own
    /// scales. The standard rule matches the `global_scale` of the JAX `BlockScaleConfig`, whose default is `1`.
    /// Absent scales suit inputs whose block maxima lie roughly within `[element_max · 2^-9, element_max · 448]`
    /// (e.g., `[6 · 2^-9, 6 · 448]` for `NVFP4`), where `element_max` is the largest finite magnitude of the element
    /// type. In particular, quantized `NVFP4` backward contractions usually need a gradient global scale (or
    /// [current](Self::Current) scaling), because gradients are often much smaller and the smallest block scale
    /// flushes them to zero.
    #[default]
    Provided,

    /// Compute global scales from the current input. The standard rule uses `max_abs / (element_max · 448)`, so the
    /// largest magnitude maps to the largest finite element and scale magnitudes. This is the default `NVFP4` recipe
    /// of NVIDIA Transformer Engine. [Per-group scaling](Nvfp4GlobalScaling::PerGroup) uses the entire input as one
    /// group. [Per-slice scaling](Nvfp4GlobalScaling::PerSlice) still computes `max_abs · (1 / 1536)` for each slice.
    ///
    /// Inside manual regions [`block_scaled_dot`] computes each maximum on the local shard. Use provided scales when
    /// shards must agree, or [`parallel_block_scaled_dot`] to share the right input's maximum across the
    /// devices that own its rows.
    Current,
}

/// Selects which representation of the forward inputs a [`BlockScaledDot`] saves for its backward pass.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum BlockScaledDotResidualPolicy {
    /// Compute gradients from the original inputs. Quantized backward contractions quantize each input in its own
    /// format along the dimension that the contraction reduces, rounding to the nearest value. A right input with
    /// square scale tiles already has this representation, so the backward pass reuses its forward encoding. A
    /// [`BlockQuantizer`] can prepare the exact backward representations of both inputs during the forward pass
    /// and retain those in place of the originals.
    #[default]
    Inputs,

    /// Keep only the quantized forward inputs (i.e., their elements, block scales, and global scales). The backward
    /// pass reconstructs the values used by the forward contraction from this compact representation.
    ///
    /// Unquantized backward contractions round the reconstructed inputs and the output cotangent to `bf16`. Quantized
    /// backward contractions quantize the reconstructed inputs again in the gradient format along the dimension that
    /// each contraction reduces. They use stochastic rounding when stochastic gradient rounding is enabled and the
    /// current global scale of the reconstructed values (refer to [`BlockScaledGlobalScaling::Current`]) when the
    /// gradient format uses global scales.
    Quantized,
}

/// Value-independent semantics of a [`BlockScaledDot`]. Unless overridden, the gradient format follows the left-hand
/// side input format, and backward contractions are quantized when that format does not use global scales.
/// [`Self::nvfp4_training`] selects the `NVFP4` training recipe of NVIDIA.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BlockScaledDotConfiguration {
    /// Contracting and batching dimension specification.
    dimensions: DotDimensionNumbers,

    /// Data type of the output (refer to [`Self::with_accumulation_type`]).
    accumulation_type: DataType,

    /// [`BlockScaleFormat`] of the left-hand side input.
    lhs_format: BlockScaleFormat,

    /// [`BlockScaleFormat`] of the right-hand side input.
    rhs_format: BlockScaleFormat,

    /// Precision to which the product rounds the right-hand side input before reading it, or [`None`] to quantize the
    /// input as provided. Refer to [`Self::with_rhs_precision`] for more information.
    rhs_precision: Option<DataType>,

    /// Explicit format of the output cotangents in quantized backward contractions,
    /// or [`None`] to use the left-hand side input format.
    gradient_format: Option<BlockScaleFormat>,

    /// Source of the global scales of formats that use global scales.
    global_scaling: BlockScaledGlobalScaling,

    /// Whether the backward contractions are quantized. With [`None`], they are quantized when the resolved gradient
    /// format does not use global scales, and unquantized otherwise.
    quantized_backward: Option<bool>,

    /// Policy for saving the forward inputs for the backward pass.
    residual_policy: BlockScaledDotResidualPolicy,

    /// Whether quantized gradients round stochastically.
    stochastic_gradient_rounding: bool,

    /// Whether the weight gradient contraction applies a random Hadamard transform to its inputs.
    hadamard_transform: bool,

    /// Whether the right-hand side input uses square tiles of scales.
    tiled_rhs_scales: bool,
}

impl BlockScaledDotConfiguration {
    /// Creates a new [`BlockScaledDotConfiguration`] with both input formats set to `format`. The gradient format
    /// follows the left-hand side input format unless overridden with [`Self::with_gradient_format`]. The output is
    /// `f32`, global scales are [provided](BlockScaledGlobalScaling::Provided), and the backward contractions are
    /// quantized unless the resolved gradient format uses global scales (refer to [`Self::quantized_backward`]).
    ///
    /// # Parameters
    ///
    ///   - `dimensions`: Contracting and batching dimensions of the generalized dot product.
    ///   - `format`: Initial format of both inputs.
    #[inline]
    pub fn new(dimensions: DotDimensionNumbers, format: BlockScaleFormat) -> Self {
        Self {
            dimensions,
            accumulation_type: DataType::F32,
            lhs_format: format,
            rhs_format: format,
            rhs_precision: None,
            gradient_format: None,
            global_scaling: BlockScaledGlobalScaling::Provided,
            quantized_backward: None,
            residual_policy: BlockScaledDotResidualPolicy::Inputs,
            stochastic_gradient_rounding: false,
            hadamard_transform: false,
            tiled_rhs_scales: false,
        }
    }

    /// Creates the `NVFP4` training recipe of NVIDIA Transformer Engine, which uses `NVFP4` for all three contractions
    /// with [current](BlockScaledGlobalScaling::Current) global scaling, rounds gradients stochastically, applies the
    /// random Hadamard transform to the weight gradient inputs, and uses 16×16 scale tiles for the right-hand side
    /// input, which should be the weight (e.g., `y = x · Wᵀ` with `dimensions` contracting the last dimensions of `x`
    /// and `W`). The gradient format is selected explicitly and is retained when the input formats change.
    ///
    /// The recipe follows Transformer Engine in which tensors it quantizes and how, but not bit for bit. Global scales
    /// divide the input as in JAX, whereas Transformer Engine multiplies by reciprocals, so roundings can differ.
    /// Stochastic rounding draws a uniform sample at the computation type per value rather than eight random bits,
    /// which keeps rounding unbiased with a finer probability resolution. Hadamard transforms run at the computation
    /// type rather than at `bf16`. Which layers keep higher precision (e.g., the last blocks of a model) is the
    /// caller's choice, as in Transformer Engine.
    #[inline]
    pub fn nvfp4_training(dimensions: DotDimensionNumbers) -> Self {
        Self::new(dimensions, BlockScaleFormat::nvfp4())
            .with_gradient_format(BlockScaleFormat::nvfp4())
            .with_global_scaling(BlockScaledGlobalScaling::Current)
            .with_quantized_backward(true)
            .with_stochastic_gradient_rounding(true)
            .with_hadamard_transform(true)
            .with_tiled_rhs_scales(true)
    }

    /// Returns this configuration with the provided output data type, which must be one of `bf16`, `f16`, `f32`, and
    /// `f64`. Forward contractions accumulate at it when it is `bf16`, `f32`, or `f64` and the left format has no
    /// global scale. Otherwise, as for `NVFP4`, they accumulate at the computation type (i.e., `f64` when either input
    /// is `f64`, and `f32` otherwise) and convert to it. JAX accumulates at the output type and rejects `f64` outputs.
    #[inline]
    pub fn with_accumulation_type(mut self, accumulation_type: DataType) -> Self {
        self.accumulation_type = accumulation_type;
        self
    }

    /// Returns this configuration with the provided format of the left-hand side input. The gradient format follows it
    /// unless overridden with [`Self::with_gradient_format`].
    #[inline]
    pub fn with_lhs_format(mut self, format: BlockScaleFormat) -> Self {
        self.lhs_format = format;
        self
    }

    /// Returns this configuration with the provided format of the right-hand side input.
    #[inline]
    pub fn with_rhs_format(mut self, format: BlockScaleFormat) -> Self {
        self.rhs_format = format;
        self
    }

    /// Returns this configuration with the provided precision of the right-hand side input, which must be one of
    /// `bf16`, `f16`, `f32`, and `f64`. The product rounds the input to the values that this data type represents
    /// before anything else reads it. The rounded values therefore determine the maximum of the input, including a
    /// maximum shared across devices, its quantization in both orientations, and the values that unquantized backward
    /// contractions read. For example, `bf16` quantizes `f32` weights as if they were stored in `bf16`.
    ///
    /// The precision rounds the input without converting it. The rounding is that of [`ReducePrecision`], so values
    /// whose magnitude is below the smallest normal value of the precision become zero, and it is skipped for an input
    /// whose data type has no more exponent or mantissa bits than the precision. The input keeps its data type and its
    /// gradient keeps the cotangent type of the original input. The derivative is straight-through, so the gradient is
    /// not rounded. A provided global scale is unchanged. Refer to [`Self::rhs_precision`] for more information.
    #[inline]
    pub fn with_rhs_precision(mut self, rhs_precision: DataType) -> Self {
        self.rhs_precision = Some(rhs_precision);
        self
    }

    /// Returns this configuration with an explicit format of the output cotangents in quantized backward
    /// contractions. This override is retained when the input formats change.
    #[inline]
    pub fn with_gradient_format(mut self, format: BlockScaleFormat) -> Self {
        self.gradient_format = Some(format);
        self
    }

    /// Returns this configuration with the provided source of global scales.
    #[inline]
    pub fn with_global_scaling(mut self, global_scaling: BlockScaledGlobalScaling) -> Self {
        self.global_scaling = global_scaling;
        self
    }

    /// Returns this configuration with quantized (`true`) or unquantized (`false`) backward contractions. This
    /// overrides the default determined by the resolved gradient format. Refer to [`Self::quantized_backward`]
    /// for more information.
    #[inline]
    pub fn with_quantized_backward(mut self, quantized_backward: bool) -> Self {
        self.quantized_backward = Some(quantized_backward);
        self
    }

    /// Selects which representation of the forward inputs to save for the backward pass.
    #[inline]
    pub fn with_residual_policy(mut self, residual_policy: BlockScaledDotResidualPolicy) -> Self {
        self.residual_policy = residual_policy;
        self
    }

    /// Returns this configuration with stochastic (i.e., `true`) or nearest (i.e., `false`) rounding of the output
    /// cotangents in quantized backward contractions, and of the inputs that those contractions quantize again from
    /// [quantized residuals](BlockScaledDotResidualPolicy::Quantized). Stochastic rounding requires
    /// the `random_state` input of [`BlockScaledDot::call`].
    #[inline]
    pub fn with_stochastic_gradient_rounding(mut self, stochastic_gradient_rounding: bool) -> Self {
        self.stochastic_gradient_rounding = stochastic_gradient_rounding;
        self
    }

    /// Returns this configuration with or without the random Hadamard transform of the inputs of quantized weight
    /// gradient contractions. Refer to [`Self::hadamard_transform`] for more information.
    #[inline]
    pub fn with_hadamard_transform(mut self, hadamard_transform: bool) -> Self {
        self.hadamard_transform = hadamard_transform;
        self
    }

    /// Returns this configuration with square (i.e., `true`) or one-dimensional (i.e., `false`) scale blocks for the
    /// right-hand side input. Refer to [`Self::tiled_rhs_scales`] for more information.
    #[inline]
    pub fn with_tiled_rhs_scales(mut self, tiled_rhs_scales: bool) -> Self {
        self.tiled_rhs_scales = tiled_rhs_scales;
        self
    }

    /// Pairs this configuration with a [`BlockQuantizer`] for the domain's tracer type `V`. The forward and backward
    /// rules share the quantizer, which can specialize input preparation and contraction. This choice can change
    /// rounding and random draws. Keep the quantizer and its numerical recipe with the configuration and random
    /// state when resuming training from a checkpoint. Refer to [`BlockQuantizer`] for the fallback contract.
    #[inline]
    pub fn with_quantizer<V: Parameter>(self, quantizer: impl 'static + BlockQuantizer<V>) -> BlockScaledDotOptions<V> {
        BlockScaledDotOptions { configuration: self, quantizer: Some(Arc::new(quantizer)) }
    }

    /// Returns the contracting and batching dimension specification.
    #[inline]
    pub fn dimensions(&self) -> &DotDimensionNumbers {
        &self.dimensions
    }

    /// Returns the data type of the output.
    #[inline]
    pub fn accumulation_type(&self) -> DataType {
        self.accumulation_type
    }

    /// Returns the format of the left-hand side input.
    #[inline]
    pub fn lhs_format(&self) -> BlockScaleFormat {
        self.lhs_format
    }

    /// Returns the format of the right-hand side input.
    #[inline]
    pub fn rhs_format(&self) -> BlockScaleFormat {
        self.rhs_format
    }

    /// Returns the precision to which the product rounds the right-hand side input, if this configuration
    /// selects one. With [`None`], the product rounds the input to the precision that its [`BlockQuantizer`]
    /// [declares](BlockQuantizer::rhs_precision), and quantizes the input as provided when there is none. Calls return
    /// an error when the quantizer declares a different precision than this configuration selects, except for a
    /// right-hand side format with [`BlockScaleRule::Nvfp4`], which bypasses the declared precision.
    #[inline]
    pub fn rhs_precision(&self) -> Option<DataType> {
        self.rhs_precision
    }

    /// Returns the format of the output cotangents in quantized backward contractions. Uses the left-hand side input
    /// format unless overridden with [`Self::with_gradient_format`].
    #[inline]
    pub fn gradient_format(&self) -> BlockScaleFormat {
        self.gradient_format.unwrap_or(self.lhs_format)
    }

    /// Returns the source of global scales.
    #[inline]
    pub fn global_scaling(&self) -> BlockScaledGlobalScaling {
        self.global_scaling
    }

    /// Returns whether the backward contractions are quantized. Without an explicit override, gradient formats without
    /// global scales (e.g., `MXFP8` and `MXFP4`) select quantized backward contractions, and formats with global scales
    /// (e.g., `NVFP4`) select unquantized backward contractions.
    #[inline]
    pub fn quantized_backward(&self) -> bool {
        self.quantized_backward.unwrap_or(!self.gradient_format().has_global_scale())
    }

    /// Returns the policy for saving the forward inputs for the backward pass.
    #[inline]
    pub fn residual_policy(&self) -> BlockScaledDotResidualPolicy {
        self.residual_policy
    }

    /// Returns whether quantized gradients round stochastically.
    #[inline]
    pub fn stochastic_gradient_rounding(&self) -> bool {
        self.stochastic_gradient_rounding
    }

    /// Returns whether quantized weight gradient contractions apply the random Hadamard transform of NVIDIA Transformer
    /// Engine to both of their inputs. The transform multiplies every 16 consecutive values along the contracting
    /// dimension by `diag(s) · H / 4`, where `H` is the 16×16 Sylvester Hadamard matrix and `s` is the fixed sign
    /// vector of Transformer Engine. The transform is orthogonal, so the exact product is unchanged, while outliers
    /// spread over their blocks before quantization. It can grow the largest magnitude of a tensor up to four times,
    /// so formats with global scales require [current](BlockScaledGlobalScaling::Current) global scaling, which
    /// computes the global scales of the transformed tensors, rather than provided scales that would clip them.
    #[inline]
    pub fn hadamard_transform(&self) -> bool {
        self.hadamard_transform
    }

    /// Returns whether the right-hand side input uses square tiles of `block_size × block_size` values that share one
    /// scale, spanning its (merged) contracting and free dimensions. Its quantization along either of them then yields
    /// the same values, so the forward contraction and the input gradient contraction see the same quantized weight.
    #[inline]
    pub fn tiled_rhs_scales(&self) -> bool {
        self.tiled_rhs_scales
    }

    /// Applies the random Hadamard transform of NVIDIA Transformer Engine along the second dimension of the rank-3
    /// `value`, multiplying every 16 consecutive values by `diag(s) · H / 4`. The 16×16 Sylvester Hadamard matrix `H`
    /// is the Kronecker product of four 2×2 Hadamard matrices, so the transform applies one 2×2 butterfly along each of
    /// the four bits of the position within a chunk. Every butterfly adds or subtracts two values, so the transform
    /// rounds identically on every backend, unlike a matrix product that may use reduced precision (e.g., `TF32` on
    /// GPUs).
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if the input is not a static rank-3 `f32` or `f64` array with a positive multiple
    /// of 16 rows, or if staging the transform fails.
    pub fn apply_hadamard_transform<V>(value: &V) -> Result<V, ProgramError>
    where
        V: Value<Type = ArrayType> + Add + Broadcast + Div + Floor + Mul + Reduce + Rem + Reshape + Sub,
        V::Domain: Fill<f64, V> + Iota<V>,
    {
        let value_type = value.r#type();
        let shape = value_type.static_dimensions().unwrap_or_default();
        let &[batch, extent, other] = shape.as_slice() else {
            return Err(
                TypeError::invalid(format!("expected a static rank-3 Hadamard input, got `{value_type}`")).into()
            );
        };

        if !matches!(value_type.data_type(), DataType::F32 | DataType::F64) || extent == 0 || !extent.is_multiple_of(16)
        {
            return Err(TypeError::invalid(format!(
                "expected an `f32` or `f64` Hadamard input with a positive multiple of 16 rows, got `{value_type}`",
            ))
            .into());
        }

        let static_shape =
            |dimensions: &[usize]| Shape::new(dimensions.iter().map(|&size| Dimension::Static(size)).collect());

        let chunks = [batch, extent / 16, 16, other];
        let signs = Self::hadamard_signs(value)?;

        let mut signs_type = signs.r#type().into_owned();
        for (axis, size) in [(0, batch), (1, extent / 16), (3, other)] {
            signs_type = signs_type.with_inserted_dimension(axis, Dimension::Static(size))?;
        }

        let mut transformed = value
            .reshape(static_shape(&chunks))?
            .mul(&signs.broadcast(signs_type, &[2])?)?
            .reshape(static_shape(&[batch, extent / 16, 2, 2, 2, 2, other]))?;

        // The butterfly along bit axis `a` computes `y[.., k, ..] = Σ_j x[.., j, ..] · H2[j, k]` with
        // `H2[j, k] = 1 - 2 · j · k`, by broadcasting the input over a new output bit axis and reducing the input one.
        let domain = value.domain();
        let butterfly_type = ArrayType::new_static(value.r#type().data_type(), [2, 2]);
        let butterfly = domain.fill(&butterfly_type, 1.0)?.sub(
            &domain
                .fill(&butterfly_type, 2.0)?
                .mul(&domain.iota(&butterfly_type, 0)?.mul(&domain.iota(&butterfly_type, 1)?)?)?,
        )?;

        for axis in 2..6 {
            let mut expanded_type = transformed.r#type().into_owned();
            expanded_type = expanded_type.with_inserted_dimension(axis + 1, Dimension::Static(2))?;

            let input_axes = (0..7)
                .map(|input_axis| if input_axis <= axis { input_axis } else { input_axis + 1 })
                .collect::<Vec<_>>();

            let mut butterfly_expanded_type = butterfly.r#type().into_owned();
            for (inserted_axis, size) in expanded_type.static_shape().unwrap().dimensions().iter().enumerate() {
                if inserted_axis != axis && inserted_axis != axis + 1 {
                    butterfly_expanded_type =
                        butterfly_expanded_type.with_inserted_dimension(inserted_axis, Dimension::Static(*size))?;
                }
            }

            transformed = transformed
                .broadcast(expanded_type.clone(), &input_axes)?
                .mul(&butterfly.broadcast(butterfly_expanded_type, &[axis, axis + 1])?)?
                .reduce(&[axis], ReductionKind::Sum)?;
        }

        transformed
            .reshape(static_shape(&shape))?
            .div(&domain.fill(&ArrayType::new(value_type.data_type(), value_type.shape().clone()), 4.0)?)
    }

    /// Builds the sign vector `s` of the random Hadamard transform in the domain of `value`. The signs `1 - 2 · b_i`
    /// derive from the bits `b_i` of the constant whose set bits mark the negative signs, extracted from coordinate
    /// values with exact power of two arithmetic, because staged rules can only create constants by filling.
    fn hadamard_signs<V>(value: &V) -> Result<V, ProgramError>
    where
        V: Value<Type = ArrayType> + Add + Div + Floor + Mul + Rem + Sub,
        V::Domain: Fill<f64, V> + Iota<V>,
    {
        /// Fixed sign vector of the random Hadamard transform of the NVIDIA Transformer Engine.
        const HADAMARD_SIGNS: [f64; 16] =
            [1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0];

        let domain = value.domain();
        let vector_type = ArrayType::new_static(value.r#type().data_type(), [16]);

        let fill = |constant: f64| domain.fill(&vector_type, constant);

        let positions = domain.iota(&vector_type, 0)?;
        let mut powers = fill(1.0)?;
        for bit in 0..4 {
            let position_bit = positions.div(&fill(2f64.powi(bit))?)?.floor()?.rem(&fill(2.0)?)?;
            powers = powers.mul(&fill(1.0)?.add(&position_bit.mul(&fill(2f64.powi(1 << bit) - 1.0)?)?)?)?;
        }

        let negative_positions = HADAMARD_SIGNS
            .iter()
            .enumerate()
            .filter(|(_, sign)| **sign < 0.0)
            .map(|(position, _)| 2f64.powi(position as i32))
            .sum::<f64>();
        let negative = fill(negative_positions)?.div(&powers)?.floor()?.rem(&fill(2.0)?)?;

        fill(1.0)?.sub(&fill(2.0)?.mul(&negative)?)
    }

    /// Validates this configuration independently of the input types.
    fn validate(&self) -> Result<(), ProgramError> {
        for (name, format) in
            [("left", self.lhs_format), ("right", self.rhs_format), ("gradient", self.gradient_format())]
        {
            if BlockElementFormat::new(format.element_type).is_err() {
                return Err(TypeError::invalid(format!(
                    "`{}` {} format does not support element data type `{}`",
                    BLOCK_SCALED_DOT_NAME, name, format.element_type,
                ))
                .into());
            }

            if !matches!(format.scale_type, DataType::F8E4M3FN | DataType::F8E8M0FNU) {
                return Err(TypeError::invalid(format!(
                    "`{}` {} format does not support scale data type `{}`",
                    BLOCK_SCALED_DOT_NAME, name, format.scale_type,
                ))
                .into());
            }

            if format.block_size < 2 {
                return Err(TypeError::invalid(format!(
                    "`{}` {} format block size must be at least 2 but got {}",
                    BLOCK_SCALED_DOT_NAME, name, format.block_size,
                ))
                .into());
            }

            format.scale_rule.validate(
                BLOCK_SCALED_DOT_NAME,
                format.block_size,
                format.element_type,
                format.scale_type,
            )?;
        }

        if !matches!(self.accumulation_type, DataType::BF16 | DataType::F16 | DataType::F32 | DataType::F64) {
            return Err(TypeError::invalid(format!(
                "`{}` accumulation type must be one of `bf16`, `f16`, `f32`, and `f64` but got `{}`",
                BLOCK_SCALED_DOT_NAME, self.accumulation_type,
            ))
            .into());
        }

        if let Some(rhs_precision) = self.rhs_precision
            && !matches!(rhs_precision, DataType::BF16 | DataType::F16 | DataType::F32 | DataType::F64)
        {
            return Err(TypeError::invalid(format!(
                "`{}` right-hand side precision must be one of `bf16`, `f16`, `f32`, and `f64` but got `{}`",
                BLOCK_SCALED_DOT_NAME, rhs_precision,
            ))
            .into());
        }

        if !self.quantized_backward()
            && (self.stochastic_gradient_rounding || self.hadamard_transform || self.tiled_rhs_scales)
        {
            return Err(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` stochastic gradient rounding, Hadamard transforms, and tiled right scales \
                 require quantized backward contractions",
            ))
            .into());
        }

        if self.hadamard_transform
            && self.global_scaling == BlockScaledGlobalScaling::Provided
            && (self.lhs_format.has_global_scale() || self.gradient_format().has_global_scale())
        {
            return Err(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` Hadamard transforms of formats with global scales require current global \
                 scaling",
            ))
            .into());
        }

        Ok(())
    }
}

/// The global scale of one input to a [`BlockQuantizer`]. The caller retains the scale for dequantization. An encoder
/// that needs the maximum magnitude can read it directly for a current scale. Multiplying the rounded scale by the
/// largest representable magnitude can change that maximum, especially for an all-zero input.
#[derive(Debug, PartialEq)]
pub enum BlockGlobalScale<'o, V> {
    /// A scalar or grouped scale supplied by the caller.
    Provided(&'o V),

    /// A rank-0 scale computed by [`BlockScaleFormat::current_scale`] from the maximum magnitude over the input,
    /// including all shards when the right-hand side input is gathered.
    Current { scale: &'o V, maximum: &'o V },
}

impl<'o, V> BlockGlobalScale<'o, V> {
    /// Returns the scale that the contraction applies.
    pub fn scale(&self) -> &'o V {
        match self {
            Self::Provided(scale) | Self::Current { scale, .. } => scale,
        }
    }

    /// Returns the measured maximum magnitude, or [`None`] for a caller-supplied scale.
    pub fn maximum(&self) -> Option<&'o V> {
        match self {
            Self::Provided(_) => None,
            Self::Current { maximum, .. } => Some(maximum),
        }
    }
}

// Only the references are copied. Deriving these implementations would require the values themselves to be copyable.
impl<V> Copy for BlockGlobalScale<'_, V> {}

impl<V> Clone for BlockGlobalScale<'_, V> {
    fn clone(&self) -> Self {
        *self
    }
}

/// A numerical recipe for the normalized inputs and contractions of a [`BlockScaledDot`]. Use
/// [`BlockScaledDotConfiguration::with_quantizer`] to select one for the forward and backward rules. Inputs with
/// [`BlockScaleRule::Nvfp4`] compute their own global scales and bypass [`Self::rhs_precision`] and the quantization
/// functions. The contraction can still use [`Self::scaled_dot`].
///
/// The portable recipe rounds stochastically with successive [`RandomState::random_uniform`] draws. A specialized
/// recipe can instead share random bits between orientations or use a different generator. For example, the native CUDA
/// recipe shares bits and the Transformer Engine recipe uses Philox. The same state must replay the same draws within a
/// recipe. Return `Ok(None)` only where the documented fallback implements the selected recipe. Return an error if
/// falling back would change its arithmetic or random draws.
pub trait BlockQuantizer<V: Parameter>: Send + Sync {
    /// Returns whether the quantizer can widen a normalized `bf16` input to `f32` while packing it. This permits
    /// reading the original matrix directly without allocating a second matrix at computation precision.
    /// [`Self::quantize`] must accept the original type. If the quantizer declines that call, portable quantization
    /// still runs at computation precision.
    fn supports_bf16_input(&self, format: BlockScaleFormat) -> bool {
        let _ = format;
        false
    }

    /// Returns the precision at which the recipe reads the right-hand side input in `format`, or [`None`] when it reads
    /// the input as provided. The precision must be one of `bf16`, `f16`, `f32`, and `f64`. Declare one when the recipe
    /// narrows the input after the product has measured its maximum, so that the maximum describes the values that the
    /// recipe packs. The right-hand side is that of the whole block-scaled product before quantization, not the
    /// quantized `rhs` of [`Self::scaled_dot`].
    ///
    /// The product rounds the input to this precision when its configuration selects none, with the semantics of
    /// [`BlockScaledDotConfiguration::with_rhs_precision`]. It returns an error for a configuration that selects
    /// a different precision, and it does not call this function for a format with [`BlockScaleRule::Nvfp4`].
    fn rhs_precision(&self, format: BlockScaleFormat) -> Option<DataType> {
        let _ = format;
        None
    }

    /// Quantizes `input` in `[batch, rows, columns]` order with `format` along `block_axes`. The global scale has the
    /// same meaning as in [`BlockQuantize::block_quantize_with_options`]. For stochastic rounding, `state` marks the
    /// start of the draw. The caller advances it by the portable draw size for subsequent calls.
    ///
    /// Return the elements and block scales with their original placement, or `Ok(None)` for portable quantization.
    /// Randomness may affect the elements, but the block scales depend only on the input and its global scale.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if staging the specialized computation fails.
    fn quantize(
        &self,
        input: &V,
        format: BlockScaleFormat,
        block_axes: &[usize],
        global_scale: Option<BlockGlobalScale<'_, V>>,
        state: Option<&RandomState<V>>,
    ) -> Result<Option<(V, V)>, ProgramError> {
        let _ = (input, format, block_axes, global_scale, state);
        Ok(None)
    }

    /// Quantizes a normalized input and its [Hadamard transform](BlockScaledDotConfiguration::apply_hadamard_transform)
    /// together. Each uses its own current global scale and blocks on the last dimension. The second output is
    /// transposed to `[batch, columns, rows]` after transforming along the rows. With nearest rounding, the first
    /// output must agree with [`Self::quantize`] for the same input. For stochastic rounding the portable recipe uses
    /// `f32` arithmetic and two successive `f32` draws in the original layout, starting at `state`.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if staging fails. Return `Ok(None)` to quantize the inputs separately.
    fn quantize_with_hadamard(
        &self,
        input: &V,
        format: BlockScaleFormat,
        state: Option<&RandomState<V>>,
    ) -> Result<Option<[BlockQuantizedValue<V>; 2]>, ProgramError> {
        let _ = (input, format, state);
        Ok(None)
    }

    /// Quantizes square tiles with nearest rounding. Returns the elements, one scale per tile and the transposed
    /// elements. The transpose uses the same tiles and global scale.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if staging fails. Return `Ok(None)` to transpose after quantization.
    fn quantize_with_transpose(
        &self,
        input: &V,
        format: BlockScaleFormat,
        global_scale: BlockGlobalScale<'_, V>,
    ) -> Result<Option<(V, V, V)>, ProgramError> {
        let _ = (input, format, global_scale);
        Ok(None)
    }

    /// Contracts two quantized normalized inputs like [`ScaledDot::scaled_dot`], including their global scales.
    /// The product accumulates at `accumulation_type`. Return the result with the shape and placement inferred by
    /// [`BlockQuantizedValue::scaled_dot_output_type`] and the requested final `data_type`.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if staging fails. Return `Ok(None)` to use [`ScaledDot`] and convert its result.
    fn scaled_dot(
        &self,
        lhs: &BlockQuantizedValue<V>,
        rhs: &BlockQuantizedValue<V>,
        dimensions: &DotDimensionNumbers,
        accumulation_type: DataType,
        data_type: DataType,
    ) -> Result<Option<V>, ProgramError> {
        let _ = (lhs, rhs, dimensions, accumulation_type, data_type);
        Ok(None)
    }
}

/// A [`BlockScaledDotConfiguration`] paired with an optional [`BlockQuantizer`] for the tracer type `V`. Keeping the
/// quantizer here lets callers reuse, compare and hash the same configuration across domains. The quantizer depends
/// on `V` and need not implement equality or hashing. Pass the configuration directly to [`block_scaled_dot`] or
/// [`parallel_block_scaled_dot`] for portable execution, or use [`BlockScaledDotConfiguration::with_quantizer`]
/// to specialize it for one domain.
#[derive(Clone)]
pub struct BlockScaledDotOptions<V: Parameter> {
    /// Numerical policy shared by the forward and backward contractions.
    configuration: BlockScaledDotConfiguration,

    /// Optional specialization of input preparation and contraction.
    quantizer: Option<Arc<dyn BlockQuantizer<V>>>,
}

impl<V: Parameter> From<BlockScaledDotConfiguration> for BlockScaledDotOptions<V> {
    fn from(configuration: BlockScaledDotConfiguration) -> Self {
        Self { configuration, quantizer: None }
    }
}

/// The two inputs of a block-scaled dot product and its optional scales and random state.
type BlockScaledDotInputs<P> = (P, P, [Vec<P>; 4]);

/// Values that the reverse mode rule of a [`BlockScaledDot`] saves for its backward pass. The
/// [`BlockScaledDotResidualPolicy`] determines which input representations to keep. Both policies also save the
/// optional inputs and the original input types, so the backward pass can type its cotangents. This type is public
/// mainly because the bounds of [`BlockScaledDot::call`] name it.
#[derive(Clone, Debug, PartialEq, Parameterized)]
pub struct BlockScaledDotResiduals<P: Parameter> {
    /// Type of the left-hand side input.
    lhs_type: ArrayType,

    /// Type of the right-hand side input.
    rhs_type: ArrayType,

    /// Original inputs needed by the backward contractions, in operand order.
    inputs: Vec<P>,

    /// Quantized inputs in the normalized layout of the forward or backward contractions, with their contracting
    /// dimensions last. A tiled right input retains one scale per square tile.
    quantized_inputs: Vec<BlockQuantizedValue<P>>,

    /// Optional left, right, and gradient global scales and random state of the call, each as zero or one value.
    optional_inputs: [Vec<P>; 4],
}

impl<P: Parameter + Typed<Type = ArrayType>> BlockScaledDotResiduals<P> {
    /// Starts with structural zeros in the parameter structure of the inputs. Global scales and the random state
    /// retain these zeros because only the left-hand side and right-hand side inputs are differentiable.
    fn zero_cotangents(&self) -> Result<BlockScaledDotInputs<MaybeZero<P>>, DifferentiationError> {
        let mut optional = self.optional_inputs.each_ref().map(|input| Vec::with_capacity(input.len()));
        for (input, cotangent) in self.optional_inputs.iter().zip(&mut optional) {
            for value in input {
                cotangent.push(MaybeZero::Zero(value.r#type().cotangent()?));
            }
        }
        Ok((MaybeZero::Zero(self.lhs_type.cotangent()?), MaybeZero::Zero(self.rhs_type.cotangent()?), optional))
    }
}

/// Differentiable block-scaled generalized dot product, built by [`block_scaled_dot`] or [`parallel_block_scaled_dot`].
/// Its primal quantizes the inputs with [`BlockQuantize`] and contracts them with [`ScaledDot`]. Its reverse mode rule
/// implements a quantization-aware gradient policy for training with block-scaled formats such as `NVFP4` and `MXFP8`.
/// It is the Ryft analogue of JAX's
/// [`jax.nn.scaled_dot_general`](https://docs.jax.dev/en/latest/_autosummary/jax.nn.scaled_dot_general.html), and its
/// rules are retained, so users only need to create it once and can then call it multiple times.
#[allow(clippy::type_complexity)]
pub struct BlockScaledDot<D: Domain<Type = ArrayType>>
where
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>,
{
    /// [`BlockScaledDotConfiguration`] that the rules of [`Self::function`] implement.
    configuration: BlockScaledDotConfiguration,

    /// [`Composite`] that stages the block-scaled dot product call.
    function: Composite<
        D::Constant,
        D::Operation,
        BlockScaledDotInputs<DomainTracer<D>>,
        DomainTracer<D>,
        DefaultJvp,
        SymbolicZeroVjp<
            D::Constant,
            D::Operation,
            BlockScaledDotInputs<DomainTracer<D>>,
            DomainTracer<D>,
            BlockScaledDotResiduals<DomainTracer<D>>,
        >,
    >,
}

impl<D: Domain<Type = ArrayType>> BlockScaledDot<D>
where
    D::Constant: 'static,
    D::Operation: 'static,
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>,
{
    /// Returns the [`BlockScaledDotConfiguration`] shared by the forward and backward rules. Reusing this configuration
    /// in another product leaves the choice of [`BlockQuantizer`] to the caller.
    #[inline]
    pub fn configuration(&self) -> &BlockScaledDotConfiguration {
        &self.configuration
    }

    /// Validates the provided inputs, aligns their manual variation, and stages one block-scaled dot product call,
    /// whose output has the [accumulation type](BlockScaledDotConfiguration::accumulation_type) and the shape of the
    /// corresponding [`Dot`] output. For [`parallel_block_scaled_dot`], the shape uses the gathered right-hand side
    /// input.
    ///
    /// The left-hand side and right-hand side inputs must be real floating-point arrays with static shapes and the
    /// extents that the dimension numbers require. They are quantized at `f64` when either is `f64`, and at `f32`
    /// otherwise. The product of the contracting extents must be a positive multiple of the block sizes of both input
    /// formats, and tiled right scales additionally require that of the free extents of the right-hand side input.
    /// Quantized backward contractions block the products of the free extents of both inputs, so differentiation
    /// requires each of them to be a multiple of the gradient format's block size and, unless the residuals are
    /// [quantized](BlockScaledDotResidualPolicy::Quantized), of its input format's block size (and of `16` for
    /// Hadamard transforms of the left free extents).
    ///
    /// Global scales must be real floating-point arrays. Supply them only for formats with global scales under
    /// [`BlockScaledGlobalScaling::Provided`]. [`Nvfp4GlobalScaling::PerSlice`] computes its own global scales.
    /// For [`Nvfp4GlobalScaling::PerGroup`], pass the maximum magnitude of each group in place of its scale so
    /// the encoder and global scale round independently. The left and right global scales have rank 0 or are grouped
    /// global scales of their inputs (refer to [`BlockQuantizedValue`]) with the extent one along the contracting
    /// dimensions, which give every group of values its own scale (e.g., one scale per row of the left input).
    /// With tiled right scales, `NVFP4` group maxima may vary only along the batching dimensions. Differentiating a
    /// call with grouped global scales and quantized backward contractions requires quantized residuals. A gradient
    /// global scale must have rank 0 and additionally requires quantized backward contractions. A random generator
    /// state must be present exactly when stochastic gradient rounding is enabled and must have a generator state type.
    /// Refer to [`RandomAlgorithm::from_state_type`] for more information.
    ///
    /// This function is differentiable only with respect to `lhs` and `rhs`. The global scales and random state receive
    /// structural zero cotangents. Before calling the composite, all inputs align over the union of their varying
    /// manual axes, including those of the random state. This lets reverse mode sum the contributions of distinct
    /// stochastic draws to a shared input. A quantizer sees the aligned inputs. The samples themselves affect only
    /// the rounded elements and leave the measured maxima and block scales unchanged.
    ///
    /// # Parameters
    ///
    ///   - `lhs`: Left-hand side input of the generalized dot product.
    ///   - `rhs`: Right-hand side input of the generalized dot product.
    ///   - `lhs_global_scale`: Optional scalar or grouped global scale of the left-hand side input.
    ///   - `rhs_global_scale`: Optional scalar or grouped global scale of the right-hand side input.
    ///   - `gradient_global_scale`: Optional rank-0 global scale of the output cotangents in quantized backward
    ///     contractions.
    ///   - `random_state`: Optional [`RandomState`] for stochastic gradient rounding. The call consumes this state
    ///     without returning an advanced state. Use [`RandomState::split`] to reserve a fresh state for each call.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if the inputs do not meet these requirements or if a composed operation fails while
    /// tracing or evaluating a rule.
    pub fn call<V, C>(
        &self,
        lhs: V,
        rhs: V,
        lhs_global_scale: Option<V>,
        rhs_global_scale: Option<V>,
        gradient_global_scale: Option<V>,
        random_state: Option<RandomState<V>>,
    ) -> Result<V, ProgramError>
    where
        V: Value<Type = ArrayType, Domain = C> + ManualVariationAlignment<ArrayType>,
        C: CompositeCallContext<Type = ArrayType, Value = V, Constant = D::Constant, Operation = D::Operation>,
        CustomRuleDefinition<C::Constant, C::Operation>: CompositeVjp<
                SymbolicZeroVjp<
                    D::Constant,
                    D::Operation,
                    BlockScaledDotInputs<DomainTracer<D>>,
                    DomainTracer<D>,
                    BlockScaledDotResiduals<DomainTracer<D>>,
                >,
                DomainTracer<D>,
                BlockScaledDotInputs<DomainTracer<D>>,
                DomainTracer<D>,
            >,
    {
        // The global scales and the random state are validated before alignment, so that calls rejected here stage
        // nothing. The rules validate the shapes when the composite traces its primal, after alignment.
        let configuration = &self.configuration;
        let dimensions = &configuration.dimensions;
        let global_scales = [
            (
                "left",
                lhs_global_scale.as_ref(),
                configuration.lhs_format,
                Some((lhs.r#type(), dimensions.lhs_contracting_dimensions())),
            ),
            (
                "right",
                rhs_global_scale.as_ref(),
                configuration.rhs_format,
                Some((rhs.r#type(), dimensions.rhs_contracting_dimensions())),
            ),
            ("gradient", gradient_global_scale.as_ref(), configuration.gradient_format(), None),
        ];
        for (name, global_scale, format, input) in global_scales {
            let Some(global_scale) = global_scale else { continue };
            if format.scale_rule.nvfp4_global_scaling() == Some(Nvfp4GlobalScaling::PerSlice) {
                return Err(TypeError::invalid(format!(
                    "`{BLOCK_SCALED_DOT_NAME}` {name} global scale does not apply to `Nvfp4GlobalScaling::PerSlice`, \
                     which computes its own global scales",
                ))
                .into());
            }

            if configuration.global_scaling != BlockScaledGlobalScaling::Provided || !format.has_global_scale() {
                return Err(TypeError::invalid(format!(
                    "`{BLOCK_SCALED_DOT_NAME}` {name} global scale requires provided global scaling and a format \
                     with `f8e4m3fn` scales",
                ))
                .into());
            }

            let r#type = global_scale.r#type();
            if !r#type.data_type().is_floating_point() || !r#type.data_type().is_real() {
                return Err(TypeError::invalid(format!(
                    "`{BLOCK_SCALED_DOT_NAME}` {name} global scale must be a real floating-point array but got \
                     `{type}`",
                ))
                .into());
            }

            if r#type.rank() == 0 {
                continue;
            }

            // A grouped global scale has one scale per group of values of its input that share their indices along
            // some of its batching and free dimensions. The cotangent has no input whose groups it could follow.
            let Some((input_type, contracting_dimensions)) = input else {
                return Err(TypeError::invalid(format!(
                    "`{BLOCK_SCALED_DOT_NAME}` gradient global scale must be a rank-0 array but got `{type}`",
                ))
                .into());
            };

            // The dot rule validates the axis indices later. Check only the extents that exist in the scale.
            let extents = r#type.shape().dimensions();
            if !has_global_scale_shape(&r#type, &input_type)
                || contracting_dimensions
                    .iter()
                    .filter_map(|&axis| extents.get(axis))
                    .any(|extent| extent.value() != Some(1))
            {
                return Err(TypeError::invalid(format!(
                    "`{BLOCK_SCALED_DOT_NAME}` {name} global scale must have rank 0 or the shape of its input \
                     `{input_type}` up to extents of one, with extent one along its contracting dimensions, but got \
                     `{type}`",
                ))
                .into());
            }
        }

        // A weight tile spans both the free and the contracting dimensions, so all its rows share the same maximum.
        if configuration.tiled_rhs_scales
            && configuration.rhs_format.scale_rule.nvfp4_global_scaling() == Some(Nvfp4GlobalScaling::PerGroup)
            && let Some(maximum) = &rhs_global_scale
            && maximum.r#type().shape().dimensions().iter().enumerate().any(|(axis, extent)| {
                !dimensions.rhs_batching_dimensions().contains(&axis) && extent.value() != Some(1)
            })
        {
            return Err(TypeError::invalid(format!(
                "`{}` tiled `NVFP4` group maxima may vary only along the batching \
                 dimensions of the right-hand side input but got `{}`",
                BLOCK_SCALED_DOT_NAME,
                maximum.r#type(),
            ))
            .into());
        }

        let random_state = random_state.map(RandomState::into_value);
        let requires_random_state = configuration.stochastic_gradient_rounding;
        if random_state.is_some() != requires_random_state {
            return Err(TypeError::invalid(if requires_random_state {
                format!("`{BLOCK_SCALED_DOT_NAME}` stochastic gradient rounding requires a random generator state")
            } else {
                format!("`{BLOCK_SCALED_DOT_NAME}` random generator states require stochastic gradient rounding")
            })
            .into());
        }

        if let Some(random_state) = &random_state {
            RandomAlgorithm::from_state_type(&random_state.r#type())?;
        }

        if gradient_global_scale.is_some() && !configuration.quantized_backward() {
            return Err(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` gradient global scales require quantized backward contractions",
            ))
            .into());
        }

        // Each vector contains zero or one value, preserving the presence of each optional input in the composite's
        // parameter structure without a separate input type.
        let inputs = (
            lhs,
            rhs,
            [lhs_global_scale, rhs_global_scale, gradient_global_scale, random_state]
                .map(|input| input.into_iter().collect::<Vec<_>>()),
        );
        let structure = inputs.parameter_structure();
        let values = inputs.into_parameters().collect::<Vec<_>>();
        let aligned = ManualVariationAlignment::align_manual_variation(&values)?;
        self.function.call(BlockScaledDotInputs::<V>::from_parameters(structure, aligned)?)
    }
}

/// Creates a differentiable block-scaled generalized dot product operation, which is the Ryft analogue of JAX's
/// [`jax.nn.scaled_dot_general`](https://docs.jax.dev/en/latest/_autosummary/jax.nn.scaled_dot_general.html). Its
/// primal quantizes both inputs along their contracting dimensions with the formats in `options` and contracts the
/// resulting representations with [`ScaledDot`], including their global scales. With a
/// [right-hand side precision](BlockScaledDotConfiguration::with_rhs_precision), the primal and the backward
/// contractions read the right-hand side input rounded to that precision. Its reverse mode differentiation rule saves
/// the input representations selected by [`BlockScaledDotResidualPolicy`] and computes the input gradients with one of
/// two policies:
///
///   - **Unquantized Backward Contractions:** With original inputs, contract the output cotangent with the other
///     input at `f32` (or `f64`), so that quantization acts as a straight-through estimator. When both the gradient
///     and the input use global scales, gradients are zero for input magnitudes above the clipping threshold.
///     The standard rule uses `global_scale · element_max · 448`. [Per-group scaling](Nvfp4GlobalScaling::PerGroup)
///     uses the supplied maximum directly. Scales computed from current maxima need no clipping mask. With quantized
///     residuals, dequantize the other input and contract it with the output cotangent, rounding both to `bf16`.
///     These gradients are those of the saved values, with no clipping mask.
///   - **Quantized Backward Contractions:** Quantize the output cotangent with the gradient format and the other input
///     with its own format along the contracting dimension of each gradient contraction, and contract them with
///     [`ScaledDot`]. The configuration can add stochastic gradient rounding, Hadamard transforms of the weight
///     gradient inputs, and tiled right scales. With [original inputs](BlockScaledDotResidualPolicy::Inputs),
///     the input gradient reuses the forward encoding of a tiled right input. With
///     [quantized residuals](BlockScaledDotResidualPolicy::Quantized), both inputs
///     are dequantized and quantized again with the gradient format.
///
/// Both policies first normalize every input to the rank-3 layout `[batch, free, contracting]` by transposing and
/// merging its dimensions, so several contracting dimensions form one blocked dimension. That dimension follows the
/// listed order of the contracting dimensions. Clipping thresholds use each input's own format. Backward contractions
/// accumulate at the computation type (i.e., `f64` when either input is `f64` and `f32` otherwise). Microscaling (i.e.,
/// MX) forward contractions with an output type at which [`ScaledDotOperation`] cannot accumulate (e.g., `f16`)
/// accumulate at the computation type and convert afterwards. Forward mode differentiation is not supported.
///
/// # Example
///
/// ```rust
/// # use ryft_core::{
/// #     Array, ArrayOperation, BlockScaleFormat, BlockScaledDotConfiguration, DataType,
/// #     DotDimensionNumbers, EagerContext, Reduce, ReductionKind, Transpose, block_scaled_dot, differentiate_at,
/// # };
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // `NVFP4` with blocks of four values. Both contracting blocks below contain `6`, so their scales are `1` and these
/// // grid values quantize exactly.
/// let format = BlockScaleFormat::new(4, DataType::F4E2M1FN, DataType::F8E4M3FN);
/// let configuration = BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), format);
/// let function = block_scaled_dot::<EagerContext<Array, ArrayOperation<Array>>>(configuration)?;
/// let lhs = Array::matrix(1, 4, vec![6.0f32, 3.0, 1.5, 0.5])?;
/// let rhs = Array::matrix(4, 1, vec![1.0f32, 6.0, 2.0, 0.5])?;
/// let output = function.call(lhs.clone(), rhs.clone(), None, None, None, None)?;
/// assert_eq!(output.to_f64s(), vec![27.25]);
///
/// // `NVFP4` gradients use unquantized backward contractions by default.
/// let (lhs_gradient, rhs_gradient) = differentiate_at((lhs.clone(), rhs.clone())).gradient(|(lhs, rhs)| {
///     function.call(lhs, rhs, None, None, None, None)?.reduce(&[0, 1], ReductionKind::Sum)
/// })?;
/// assert_eq!(lhs_gradient, rhs.transpose(vec![1, 0])?);
/// assert_eq!(rhs_gradient, lhs.transpose(vec![1, 0])?);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns a [`ProgramError`] for formats that [`BlockQuantize`] does not support, an accumulation type or a right-hand
/// side precision other than `bf16`, `f16`, `f32`, and `f64`, quantized backward options without quantized backward
/// contractions, or Hadamard transforms of formats with global scales under
/// [provided](BlockScaledGlobalScaling::Provided) global scaling.
pub fn block_scaled_dot<D>(
    options: impl Into<BlockScaledDotOptions<DomainTracer<D>>>,
) -> Result<BlockScaledDot<D>, ProgramError>
where
    D: Domain<Type = ArrayType>,
    D::Constant: 'static,
    D::Operation: 'static + From<ScaledDotOperation>,
    DomainTracer<D>: Abs
        + Add
        + Broadcast
        + BlockQuantize
        + Clamp
        + Compare
        + ConvertElementType
        + Div
        + Dot
        + Floor
        + Mul
        + ManualVariationAlignment<ArrayType>
        + Random
        + Reduce
        + ReducePrecision
        + Rem
        + Reshape
        + Select
        + Sub
        + Transpose,
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>
        + Fill<f64, DomainTracer<D>>
        + Iota<DomainTracer<D>>,
{
    let options = options.into();
    let configuration = &options.configuration;
    configuration.validate()?;
    let primal_options = options.clone();
    let forward_options = options.clone();
    let backward_options = options.clone();

    let function = composite(
        move |(lhs, rhs, [lhs_global_scale, rhs_global_scale, _, _]): BlockScaledDotInputs<DomainTracer<D>>| {
            // The primal quantizes and contracts both inputs using their optional global scales. The gradient global
            // scale and random state affect only the backward rule.
            BlockScaledDotRules::new(&primal_options, &lhs.r#type(), &rhs.r#type())?.forward(
                &lhs,
                &rhs,
                lhs_global_scale.first(),
                rhs_global_scale.first(),
            )
        },
    )
    .with_symbolic_zero_vjp(
        move |(lhs, rhs, optional_inputs)| {
            // Keep only the selected representation of the inputs alongside the optional scales and random state.
            let lhs_type = lhs.r#type().into_owned();
            let rhs_type = rhs.r#type().into_owned();
            let rules = BlockScaledDotRules::new(&forward_options, &lhs_type, &rhs_type)?;
            let [lhs_global_scale, rhs_global_scale, _, _] = &optional_inputs;
            if let Some([lhs, transformed]) = rules.prepare_lhs(&lhs)? {
                let (rhs, transposed) = rules.prepare_rhs(&rhs)?;
                let output = rules.contract_inputs(&lhs, &rhs)?;
                let residuals = BlockScaledDotResiduals {
                    lhs_type,
                    rhs_type,
                    inputs: Vec::new(),
                    quantized_inputs: vec![transformed, transposed],
                    optional_inputs,
                };
                return Ok((output, residuals));
            }

            let (lhs_quantized, rhs_quantized) =
                rules.quantize_inputs(&lhs, &rhs, lhs_global_scale.first(), rhs_global_scale.first())?;
            let output = rules.contract_inputs(&lhs_quantized, &rhs_quantized)?;
            let (inputs, quantized_inputs) = match forward_options.configuration.residual_policy {
                BlockScaledDotResidualPolicy::Inputs if forward_options.configuration.tiled_rhs_scales => {
                    (vec![lhs], vec![rhs_quantized])
                }
                BlockScaledDotResidualPolicy::Inputs => (vec![lhs, rhs], Vec::new()),
                BlockScaledDotResidualPolicy::Quantized => (Vec::new(), vec![lhs_quantized, rhs_quantized]),
            };

            Ok((output, BlockScaledDotResiduals { lhs_type, rhs_type, inputs, quantized_inputs, optional_inputs }))
        },
        move |residuals, seed| {
            let mut cotangents = residuals.zero_cotangents()?;
            let BlockScaledDotResiduals { lhs_type, rhs_type, inputs, quantized_inputs, optional_inputs } = residuals;

            // A structural zero seed needs no backward contraction. For a value seed, apply the configured backward
            // policy and replace only the left-hand side and right-hand side input cotangents.
            if let MaybeZero::Value(seed) = seed {
                let [lhs_global_scale, rhs_global_scale, gradient_global_scale, random_state] = optional_inputs;

                // These contractions contract the dimensions along which a grouped global scale varies, where
                // it could not multiply their results. Like the backward extents, only differentiation requires
                // this, so that such scales remain available to calls that are never differentiated.
                if backward_options.configuration.quantized_backward()
                    && backward_options.configuration.residual_policy == BlockScaledDotResidualPolicy::Inputs
                    && [lhs_global_scale.first(), rhs_global_scale.first()]
                        .into_iter()
                        .flatten()
                        .any(|global_scale| global_scale.r#type().rank() != 0)
                {
                    return Err(TypeError::invalid(format!(
                        "`{BLOCK_SCALED_DOT_NAME}` grouped global scales with quantized backward contractions \
                         require quantized residuals",
                    ))
                    .into());
                }

                let backward_inputs = match (inputs.as_slice(), quantized_inputs.as_slice()) {
                    ([lhs, rhs], []) => BlockScaledDotBackwardInputs::Inputs {
                        lhs,
                        rhs,
                        lhs_global_scale: lhs_global_scale.first(),
                        rhs_global_scale: rhs_global_scale.first(),
                    },
                    ([lhs], [rhs]) => {
                        BlockScaledDotBackwardInputs::Tiled { lhs, rhs, lhs_global_scale: lhs_global_scale.first() }
                    }
                    ([], [lhs, rhs])
                        if backward_options.configuration.residual_policy == BlockScaledDotResidualPolicy::Inputs =>
                    {
                        BlockScaledDotBackwardInputs::Prepared { lhs, rhs }
                    }
                    ([], [lhs, rhs]) => BlockScaledDotBackwardInputs::Quantized { lhs, rhs },
                    _ => {
                        return Err(TypeError::invalid(format!(
                            "`{BLOCK_SCALED_DOT_NAME}` residuals must hold one representation of each input",
                        ))
                        .into());
                    }
                };

                let (lhs_cotangent, rhs_cotangent) = BlockScaledDotRules::new(&backward_options, &lhs_type, &rhs_type)?
                    .backward(
                        backward_inputs,
                        gradient_global_scale.first(),
                        random_state.into_iter().next().map(RandomState::new),
                        &seed,
                    )?;

                cotangents.0 = MaybeZero::Value(lhs_cotangent);
                cotangents.1 = MaybeZero::Value(rhs_cotangent);
            }
            Ok(cotangents)
        },
    )
    .with_name(BLOCK_SCALED_DOT_NAME);

    Ok(BlockScaledDot { configuration: options.configuration, function })
}

/// Creates a [block-scaled dot product](block_scaled_dot) that gathers a row-sharded right-hand side over `axes`. For
/// `[M, K]` and local `[N, K]` inputs, the output has shape `[M, P * N]` on every participant, where `P` is the product
/// of the axis sizes. Both inputs must be real floating-point matrices.
///
/// Each participant rounds its shard to the product's
/// [right-hand side precision](BlockScaledDotConfiguration::with_rhs_precision), if any, before computing the maximum
/// magnitude across all participants. It then quantizes complete 16×16 tiles and gathers only their packed elements and
/// scales. The input gradient reuses these tiles. The sum-scatter accumulates the weight gradient at the cotangent type
/// of the right-hand side input, without rounding it.
///
/// # Errors
///
/// Returns a [`ProgramError`] for an invalid [`block_scaled_dot`] configuration or when the configuration does not
/// contract the last dimensions with current scaling, tiled `NVFP4` weights and quantized backward contractions using
/// the original activation. Calls require bound axes and whole tiles on each participant.
pub fn parallel_block_scaled_dot<D>(
    options: impl Into<BlockScaledDotOptions<DomainTracer<D>>>,
    axes: impl Into<CollectiveAxes>,
) -> Result<BlockScaledDot<D>, ProgramError>
where
    D: Domain<Type = ArrayType>,
    D::Constant: 'static,
    D::Operation: 'static + From<ScaledDotOperation>,
    DomainTracer<D>: Abs
        + Add
        + Broadcast
        + BlockQuantize
        + Clamp
        + Compare
        + ConvertElementType
        + Div
        + Dot
        + Floor
        + Mul
        + ManualVariationAlignment<ArrayType>
        + ParallelAllGather
        + ParallelReduce
        + ParallelSumScatter
        + Random
        + Reduce
        + ReducePrecision
        + Rem
        + Reshape
        + Select
        + Sub
        + Transpose,
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>
        + Fill<f64, DomainTracer<D>>
        + Iota<DomainTracer<D>>,
{
    let options = options.into();
    let configuration = &options.configuration;
    configuration.validate()?;
    if configuration.dimensions != DotDimensionNumbers::new(vec![1], vec![1], vec![], vec![])
        || configuration.global_scaling != BlockScaledGlobalScaling::Current
        || configuration.rhs_format != BlockScaleFormat::nvfp4()
        || !configuration.tiled_rhs_scales
        || configuration.residual_policy != BlockScaledDotResidualPolicy::Inputs
    {
        return Err(TypeError::invalid(
            "a gathered right input requires a floating-point matrix with current scaling, tiled NVFP4 weights \
             and quantized gradients",
        )
        .into());
    }

    let forward_options = options.clone();
    let axes = axes.into();
    let gather_axes = axes.clone();
    let forward = move |(lhs, rhs, optional_inputs): BlockScaledDotInputs<DomainTracer<D>>, save: bool| {
        let lhs_type = lhs.r#type().into_owned();
        let rhs_type = rhs.r#type().into_owned();
        if lhs_type.rank() != 2
            || rhs_type.rank() != 2
            || !rhs_type.data_type().is_floating_point()
            || !rhs_type.data_type().is_real()
        {
            return Err(TypeError::invalid("a gathered right input requires two real floating-point matrices").into());
        }

        let rules = BlockScaledDotRules::new(&forward_options, &lhs_type, &rhs_type)?;
        let rhs = rules.gather_rhs(&rhs, &gather_axes)?;
        let gathered_type = rhs.elements.r#type().without_dimension(0)?.0.with_data_type(rhs_type.data_type());
        let rules = BlockScaledDotRules::new(&forward_options, &lhs_type, &gathered_type)?;

        // Gather each tile just once. The backward product can transpose the gathered bytes locally.
        if save && let Some([lhs, transformed]) = rules.prepare_lhs(&lhs)? {
            let output = rules.contract_inputs(&lhs, &rhs)?;
            let residuals = BlockScaledDotResiduals {
                lhs_type,
                rhs_type,
                inputs: Vec::new(),
                quantized_inputs: vec![transformed, BlockScaledDotRules::transpose_tiles(&rhs)?],
                optional_inputs,
            };
            return Ok((output, residuals));
        }

        let format = forward_options.configuration.lhs_format;
        let normalized = rules.normalize(&lhs, format, &rules.lhs_permutation, rules.lhs_canonical_shape)?;
        let lhs_quantized = rules.quantize(&normalized, format, [2], rules.global_scale(format, None)?, None)?;
        let output = rules.contract_inputs(&lhs_quantized, &rhs)?;

        Ok((
            output,
            BlockScaledDotResiduals {
                lhs_type,
                rhs_type,
                inputs: vec![lhs],
                quantized_inputs: vec![rhs],
                optional_inputs,
            },
        ))
    };

    let primal = forward.clone();
    let backward_options = options.clone();
    let function = composite(move |inputs| Ok(primal(inputs, false)?.0))
        .with_symbolic_zero_vjp(
            move |inputs| forward(inputs, true),
            move |residuals, seed| {
                let mut cotangents = residuals.zero_cotangents()?;
                let MaybeZero::Value(seed) = seed else {
                    return Ok(cotangents);
                };

                let BlockScaledDotResiduals { lhs_type, rhs_type, inputs, quantized_inputs, optional_inputs } =
                    residuals;
                let [_, _, _, state] = optional_inputs;
                let (backward_inputs, gathered_type) = match quantized_inputs.as_slice() {
                    [rhs] => (
                        BlockScaledDotBackwardInputs::Tiled { lhs: &inputs[0], rhs, lhs_global_scale: None },
                        rhs.elements.r#type().without_dimension(0)?.0.with_data_type(rhs_type.data_type()),
                    ),
                    [lhs, rhs] => {
                        let transposed = rhs.elements.r#type().without_dimension(0)?.0;
                        (
                            BlockScaledDotBackwardInputs::Prepared { lhs, rhs },
                            transposed.transpose([1, 0])?.with_data_type(rhs_type.data_type()),
                        )
                    }
                    _ => unreachable!("a gathered product saves one or both quantized inputs"),
                };

                let rules = BlockScaledDotRules::new(&backward_options, &lhs_type, &gathered_type)?;
                let (lhs, rhs) =
                    rules.backward(backward_inputs, None, state.into_iter().next().map(RandomState::new), &seed)?;
                let rhs = rhs.parallel_sum_scatter_tiled(&axes, 0)?;

                cotangents.0 = MaybeZero::Value(lhs);
                cotangents.1 = MaybeZero::Value(rhs);

                Ok(cotangents)
            },
        )
        .with_name(BLOCK_SCALED_DOT_NAME);

    Ok(BlockScaledDot { configuration: options.configuration, function })
}

/// Grid parameters of a block-scaled element data type.
#[derive(Copy, Clone, Debug, PartialEq)]
struct BlockElementFormat {
    /// Largest finite magnitude.
    max: f64,

    /// Exponent of the largest finite magnitude's binade (i.e., `floor(log2(max))`).
    max_exponent: i32,

    /// Exponent of the smallest normal magnitude, below which the grid spacing stays constant.
    min_exponent: i32,

    /// Number of explicitly stored mantissa bits.
    mantissa_bits: i32,
}

impl BlockElementFormat {
    /// Returns the grid parameters of `element_type`, or a [`TypeError`] for data types that block quantization does
    /// not support as elements.
    fn new(element_type: DataType) -> Result<Self, TypeError> {
        match element_type {
            DataType::F4E2M1FN => Ok(Self { max: 6.0, max_exponent: 2, min_exponent: 0, mantissa_bits: 1 }),
            DataType::F8E4M3FN => Ok(Self { max: 448.0, max_exponent: 8, min_exponent: -6, mantissa_bits: 3 }),
            DataType::F8E5M2 => Ok(Self { max: 57344.0, max_exponent: 15, min_exponent: -14, mantissa_bits: 2 }),
            element_type => {
                Err(TypeError::invalid(format!("unsupported block-scaled element data type `{element_type}`")))
            }
        }
    }
}

/// Source of the global scale of one quantized tensor in the rules of a [`BlockScaledDot`].
#[derive(Clone)]
enum GlobalScale<V> {
    /// No global scale, for formats without global scales.
    None,

    /// Provided global scale, or a group maximum for [`Nvfp4GlobalScaling::PerGroup`].
    Provided(V),

    /// Global scale computed from the current maximum magnitude of the tensor.
    Current,
}

/// Inputs of the backward rule of a [`BlockScaledDot`], as selected by its [`BlockScaledDotResidualPolicy`].
enum BlockScaledDotBackwardInputs<'o, V: Parameter> {
    /// Original inputs with their optional provided global scales.
    Inputs {
        /// Left-hand side input.
        lhs: &'o V,

        /// Right-hand side input.
        rhs: &'o V,

        /// Optional provided global scale of the left-hand side input.
        lhs_global_scale: Option<&'o V>,

        /// Optional provided global scale of the right-hand side input.
        rhs_global_scale: Option<&'o V>,
    },

    /// The right input was quantized into square tiles and needs only its scales expanded along a different axis.
    Tiled {
        /// Original left-hand side input.
        lhs: &'o V,

        /// Quantized right-hand side input with one scale per square tile.
        rhs: &'o BlockQuantizedValue<V>,

        /// Optional provided global scale of the left-hand side input.
        lhs_global_scale: Option<&'o V>,
    },

    /// Inputs prepared for the two backward contractions, both with the contracting dimension last.
    Prepared {
        /// Transposed, transformed left input.
        lhs: &'o BlockQuantizedValue<V>,

        /// Transposed right input with one scale per square tile.
        rhs: &'o BlockQuantizedValue<V>,
    },

    /// Quantized forward inputs in the normalized layout, with blocks along their contracting dimension.
    Quantized {
        /// Quantized left-hand side input.
        lhs: &'o BlockQuantizedValue<V>,

        /// Quantized right-hand side input.
        rhs: &'o BlockQuantizedValue<V>,
    },
}

/// Shapes and permutations that normalize the inputs of a [`BlockScaledDot`] to the rank-3 layout
/// `[batch, free, contracting]`, together with the rules that operate on that layout.
struct BlockScaledDotRules<'o, V: Parameter> {
    /// [`BlockScaledDotConfiguration`] of the rules.
    configuration: &'o BlockScaledDotConfiguration,

    /// Optional backend specialization for normalized inputs.
    quantizer: Option<&'o dyn BlockQuantizer<V>>,

    /// Floating-point data type used for quantization and intermediate arithmetic.
    computation_type: DataType,

    /// Data type of the cotangent of the left-hand side input.
    lhs_cotangent_type: DataType,

    /// Data type of the cotangent of the right-hand side input.
    rhs_cotangent_type: DataType,

    /// Permutation of the left-hand side input dimensions into batch, free, and contracting order.
    lhs_permutation: Vec<usize>,

    /// Permutation of the right-hand side input dimensions into batch, free, and contracting order.
    rhs_permutation: Vec<usize>,

    /// Static shape of the left-hand side input.
    lhs_shape: Vec<usize>,

    /// Static shape of the right-hand side input.
    rhs_shape: Vec<usize>,

    /// Rank-3 shape `[batch, lhs free, contracting]` of the normalized left-hand side input.
    lhs_canonical_shape: [usize; 3],

    /// Rank-3 shape `[batch, rhs free, contracting]` of the normalized right-hand side input.
    rhs_canonical_shape: [usize; 3],

    /// Static shape of the output, which lists the batch, left free, and right free dimensions.
    output_shape: Vec<usize>,
}

impl<'o, V: Value<Type = ArrayType>> BlockScaledDotRules<'o, V> {
    /// Creates a new [`BlockScaledDotRules`] instance by validating the types `lhs_type` and `rhs_type` of the inputs
    /// against `options` and computing their normalization.
    fn new(
        options: &'o BlockScaledDotOptions<V>,
        lhs_type: &ArrayType,
        rhs_type: &ArrayType,
    ) -> Result<Self, ProgramError> {
        let configuration = &options.configuration;

        // The quantization recipes require real floating-point inputs. Reject other element types before selecting
        // the computation type or inferring the contraction shape.
        for (name, r#type) in [("left", lhs_type), ("right", rhs_type)] {
            if !r#type.data_type().is_floating_point() || !r#type.data_type().is_real() {
                return Err(TypeError::invalid(format!(
                    "`{}` {} input must have a real floating-point element type but got `{}`",
                    BLOCK_SCALED_DOT_NAME,
                    name,
                    r#type.data_type(),
                ))
                .into());
            }
        }

        // Normalization and block validation use concrete extents to merge dimensions and size the blocks,
        // so both input shapes must be static.
        let (Some(lhs_shape), Some(rhs_shape)) = (lhs_type.static_shape(), rhs_type.static_shape()) else {
            return Err(TypeError::invalid(format!("`{BLOCK_SCALED_DOT_NAME}` inputs must have static shapes")).into());
        };
        let lhs_shape = lhs_shape.dimensions().to_vec();
        let rhs_shape = rhs_shape.dimensions().to_vec();

        // Use `f64` if either input is `f64`, and `f32` otherwise. This common type governs quantization and
        // intermediate arithmetic independently of the configured output type.
        let computation_type = if lhs_type.data_type() == DataType::F64 || rhs_type.data_type() == DataType::F64 {
            DataType::F64
        } else {
            DataType::F32
        };

        // Dot type inference validates the dimension lists and paired extents at the common computation type and
        // determines the output shape in batching, left-hand side free, and right-hand side free dimension order.
        // Both inputs have static shapes, so the inferred output shape is also static.
        let dimensions = &configuration.dimensions;
        let output_type = infer_dot_output_type(
            BLOCK_SCALED_DOT_NAME,
            &lhs_type.clone().with_data_type(computation_type),
            &rhs_type.clone().with_data_type(computation_type),
            dimensions,
            DotPrecision::default(),
            None,
            None,
            false,
        )?;
        let output_shape = output_type.static_shape().unwrap().dimensions().to_vec();

        // Free dimensions are neither batched nor contracted. Keep their original input order so that the merged
        // free dimension agrees with the corresponding dimensions of the dot output.
        let lhs_free_axes = (0..lhs_shape.len())
            .filter(|axis| {
                !dimensions.lhs_batching_dimensions().contains(axis)
                    && !dimensions.lhs_contracting_dimensions().contains(axis)
            })
            .collect::<Vec<_>>();
        let rhs_free_axes = (0..rhs_shape.len())
            .filter(|axis| {
                !dimensions.rhs_batching_dimensions().contains(axis)
                    && !dimensions.rhs_contracting_dimensions().contains(axis)
            })
            .collect::<Vec<_>>();

        // Build permutations that group each input's batching, free, and contracting dimensions before merging them.
        // Preserve the listed batching and contracting orders so that dimensions on both sides remain paired.
        let lhs_permutation = dimensions
            .lhs_batching_dimensions()
            .iter()
            .chain(&lhs_free_axes)
            .chain(dimensions.lhs_contracting_dimensions())
            .copied()
            .collect::<Vec<_>>();
        let rhs_permutation = dimensions
            .rhs_batching_dimensions()
            .iter()
            .chain(&rhs_free_axes)
            .chain(dimensions.rhs_contracting_dimensions())
            .copied()
            .collect::<Vec<_>>();

        // Multiply the extents in each group to obtain the rank-3 shapes. Dot validation has already checked that
        // paired batching and contracting extents match, so either input determines their shared products. Empty
        // groups have product 1 and become singleton dimensions in the normalized layout.
        let batch = dimensions.lhs_batching_dimensions().iter().map(|&axis| lhs_shape[axis]).product::<usize>();
        let contracting =
            dimensions.lhs_contracting_dimensions().iter().map(|&axis| lhs_shape[axis]).product::<usize>();
        let lhs_free = lhs_free_axes.iter().map(|&axis| lhs_shape[axis]).product::<usize>();
        let rhs_free = rhs_free_axes.iter().map(|&axis| rhs_shape[axis]).product::<usize>();

        // Retain the original shapes and output shape alongside the canonical shapes so that the forward and
        // backward rules can restore the public layouts after their contractions.
        let rules = Self {
            configuration,
            quantizer: options.quantizer.as_deref(),
            computation_type,
            lhs_cotangent_type: lhs_type.cotangent()?.data_type(),
            rhs_cotangent_type: rhs_type.cotangent()?.data_type(),
            lhs_permutation,
            rhs_permutation,
            lhs_shape,
            rhs_shape,
            lhs_canonical_shape: [batch, lhs_free, contracting],
            rhs_canonical_shape: [batch, rhs_free, contracting],
            output_shape,
        };

        // Check the extents blocked by the forward rule here. Backward contractions can block different dimensions,
        // which are validated only when the backward rule is used.
        rules.validate_extents(false)?;
        Ok(rules)
    }

    /// Validates that every extent that the forward differentiation rule (or, if `backward` is set, the backward rule)
    /// blocks is a positive multiple of the block sizes that apply to it. Like JAX, only differentiation requires the
    /// backward extents.
    fn validate_extents(&self, backward: bool) -> Result<(), ProgramError> {
        let configuration = self.configuration;
        let [_, m, k] = self.lhs_canonical_shape;
        let [_, n, _] = self.rhs_canonical_shape;
        let mut requirements = vec![
            ("contracting", k, configuration.lhs_format.block_size),
            ("contracting", k, configuration.rhs_format.block_size),
        ];

        if backward && configuration.quantized_backward() {
            // Quantized residuals are quantized again in the gradient format rather than in their own formats.
            let quantizes_inputs = configuration.residual_policy == BlockScaledDotResidualPolicy::Inputs;
            requirements.push(("right free", n, configuration.gradient_format().block_size));
            if quantizes_inputs {
                requirements.push(("right free", n, configuration.rhs_format.block_size));
            }

            requirements.push(("left free", m, configuration.gradient_format().block_size));
            if quantizes_inputs {
                requirements.push(("left free", m, configuration.lhs_format.block_size));
            }

            if configuration.hadamard_transform {
                requirements.push(("left free", m, 16));
            }
        }

        if configuration.tiled_rhs_scales {
            requirements.push(("right free", n, configuration.rhs_format.block_size));
        }

        for (name, extent, block_size) in requirements {
            if extent == 0 || extent % block_size != 0 {
                return Err(TypeError::invalid(format!(
                    "`{BLOCK_SCALED_DOT_NAME}` {name} extent {extent} is not a positive multiple \
                     of block size {block_size}",
                ))
                .into());
            }
        }

        Ok(())
    }

    /// Preserves a `bf16` matrix when its only consumer packs it directly. Global maxima, Hadamard transforms and
    /// unquantized gradient products still require the full computation precision.
    fn quantization_input_type(&self, value: &V, format: BlockScaleFormat) -> DataType {
        if self.computation_type == DataType::F32
            && value.r#type().data_type() == DataType::BF16
            && !format.has_global_scale()
            && self.configuration.quantized_backward()
            && !self.configuration.hadamard_transform
            && self.quantizer.is_some_and(|quantizer| quantizer.supports_bf16_input(format))
        {
            DataType::BF16
        } else {
            self.computation_type
        }
    }

    /// Returns `value` in the rank-3 `[batch, free, contracting]` layout through `permutation`.
    fn normalize(
        &self,
        value: &V,
        format: BlockScaleFormat,
        permutation: &[usize],
        shape: [usize; 3],
    ) -> Result<V, ProgramError>
    where
        V: ConvertElementType + Reshape + Transpose,
    {
        let data_type = self.quantization_input_type(value, format);
        Self::normalize_layout(&value.convert_element_type(data_type)?, permutation, shape)
    }

    /// Applies the weight precision of the configuration or, when it selects none, of the recipe to the normalized
    /// input. Taking the maximum afterwards makes the global scale describe the same values as the tile scales,
    /// including when the maximum is shared across devices.
    fn normalize_rhs(&self, rhs: &V) -> Result<V, ProgramError>
    where
        V: ConvertElementType + ReducePrecision + Reshape + Transpose,
    {
        let format = self.configuration.rhs_format;
        let input_type = rhs.r#type().data_type();
        let rhs = self.normalize(rhs, format, &self.rhs_permutation, self.rhs_canonical_shape)?;
        let configured = self.configuration.rhs_precision;
        let declared = self
            .quantizer
            .filter(|_| format.scale_rule.nvfp4_global_scaling().is_none())
            .and_then(|quantizer| quantizer.rhs_precision(format));

        if let (Some(configured), Some(declared)) = (configured, declared)
            && configured != declared
        {
            return Err(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` right-hand side precision `{configured}` differs from the precision \
                 `{declared}` of the block quantizer",
            ))
            .into());
        }

        let bits = |data_type: DataType| match data_type {
            DataType::BF16 => Some((8, 7)),
            DataType::F16 => Some((5, 10)),
            DataType::F32 => Some((8, 23)),
            DataType::F64 => Some((11, 52)),
            _ => None,
        };

        let Some(precision) = configured.or(declared) else { return Ok(rhs) };
        let Some((exponent_bits, mantissa_bits)) = bits(precision) else {
            return Err(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` block quantizer right-hand side precision must be one of `bf16`, `f16`, \
                 `f32`, and `f64` but got `{precision}`",
            ))
            .into());
        };

        // Weights whose data type has no more exponent or mantissa bits than the precision are already at that
        // precision, so leave them unchanged and stage nothing.
        if bits(input_type).is_some_and(|(exponent, mantissa)| exponent <= exponent_bits && mantissa <= mantissa_bits) {
            return Ok(rhs);
        }

        // Reduce the precision instead of converting through the narrower type, because a compiler can fold consecutive
        // conversions and drop the rounding.
        rhs.reduce_precision(exponent_bits, mantissa_bits)
    }

    /// Groups the dimensions without widening the input before a specialized quantizer reads it.
    fn normalize_layout(value: &V, permutation: &[usize], shape: [usize; 3]) -> Result<V, ProgramError>
    where
        V: Reshape + Transpose,
    {
        let value = if permutation.iter().enumerate().all(|(index, &axis)| index == axis) {
            value.clone()
        } else {
            value.transpose(permutation.to_vec())?
        };
        value.reshape(Shape::new(shape.iter().map(|&size| Dimension::Static(size)).collect()))
    }

    /// Restores a rank-3 gradient in normalized layout to the layout of an input with `shape`,
    /// and converts it to `data_type`.
    fn denormalize(
        &self,
        value: &V,
        permutation: &[usize],
        shape: &[usize],
        data_type: DataType,
    ) -> Result<V, ProgramError>
    where
        V: ConvertElementType + Reshape + Transpose,
    {
        let permuted_shape = permutation.iter().map(|&axis| Dimension::Static(shape[axis])).collect();
        let value = value.reshape(Shape::new(permuted_shape))?;
        let value = if permutation.iter().enumerate().all(|(index, &axis)| index == axis) {
            value
        } else {
            let mut inverse = vec![0; permutation.len()];
            for (index, &axis) in permutation.iter().enumerate() {
                inverse[axis] = index;
            }
            value.transpose(inverse)?
        };
        value.convert_element_type(data_type)
    }

    /// Computes the primal output.
    fn forward(
        &self,
        lhs: &V,
        rhs: &V,
        lhs_global_scale: Option<&V>,
        rhs_global_scale: Option<&V>,
    ) -> Result<V, ProgramError>
    where
        V: Abs
            + Broadcast
            + BlockQuantize
            + Clamp
            + ConvertElementType
            + Div
            + Mul
            + ManualVariationAlignment<ArrayType>
            + Reduce
            + ReducePrecision
            + Reshape
            + Transpose,
        V::Domain: Context<Operation: From<ScaledDotOperation>> + Fill<f64, V>,
    {
        let (lhs, rhs) = self.quantize_inputs(lhs, rhs, lhs_global_scale, rhs_global_scale)?;
        self.contract_inputs(&lhs, &rhs)
    }

    /// Quantizes both inputs along their contracting dimensions in the normalized layout, as the primal contraction
    /// consumes them.
    fn quantize_inputs(
        &self,
        lhs: &V,
        rhs: &V,
        lhs_global_scale: Option<&V>,
        rhs_global_scale: Option<&V>,
    ) -> Result<(BlockQuantizedValue<V>, BlockQuantizedValue<V>), ProgramError>
    where
        V: Abs
            + Broadcast
            + BlockQuantize
            + Clamp
            + ConvertElementType
            + Div
            + Mul
            + Reduce
            + ReducePrecision
            + Reshape
            + Transpose,
        V::Domain: Fill<f64, V>,
    {
        let configuration = self.configuration;
        let (lhs_global_scale, rhs_global_scale) = self.normalize_global_scales(lhs_global_scale, rhs_global_scale)?;
        let lhs = self.normalize(lhs, configuration.lhs_format, &self.lhs_permutation, self.lhs_canonical_shape)?;
        let rhs = self.normalize_rhs(rhs)?;
        let lhs_global_scale = self.global_scale(configuration.lhs_format, lhs_global_scale.as_ref())?;
        let rhs_global_scale = self.global_scale(configuration.rhs_format, rhs_global_scale.as_ref())?;
        let lhs = self.quantize(&lhs, configuration.lhs_format, [2], lhs_global_scale, None)?;
        let axes = if configuration.tiled_rhs_scales { vec![1, 2] } else { vec![2] };
        let rhs = self.quantize(&rhs, configuration.rhs_format, axes, rhs_global_scale, None)?;
        Ok((lhs, rhs))
    }

    /// Saves the transformed input instead of the original only when backward would compute that same representation.
    /// Quantized residuals have different semantics, since they start from the rounded input.
    fn prepare_lhs(&self, lhs: &V) -> Result<Option<[BlockQuantizedValue<V>; 2]>, ProgramError>
    where
        V: Reshape + Transpose,
    {
        let configuration = self.configuration;
        if self.quantizer.is_none()
            || !configuration.tiled_rhs_scales
            || !configuration.hadamard_transform
            || configuration.residual_policy != BlockScaledDotResidualPolicy::Inputs
            || configuration.global_scaling != BlockScaledGlobalScaling::Current
            || self.computation_type != DataType::F32
            || !configuration.rhs_format.has_global_scale()
            || configuration.rhs_format.scale_rule.nvfp4_global_scaling().is_some()
        {
            return Ok(None);
        }

        let input = Self::normalize_layout(lhs, &self.lhs_permutation, self.lhs_canonical_shape)?;
        self.quantize_with_hadamard(&input, configuration.lhs_format, None)
    }

    /// Checks both orientations before retaining either one as a residual.
    fn quantize_with_hadamard(
        &self,
        input: &V,
        format: BlockScaleFormat,
        state: Option<&RandomState<V>>,
    ) -> Result<Option<[BlockQuantizedValue<V>; 2]>, ProgramError> {
        let Some(quantizer) = self.quantizer else { return Ok(None) };
        if !format.has_global_scale() || format.scale_rule.nvfp4_global_scaling().is_some() {
            return Ok(None);
        }

        let Some(pair) = quantizer.quantize_with_hadamard(input, format, state)? else { return Ok(None) };
        let transposed = input.r#type().transpose([0, 2, 1])?;
        for (ty, value) in [(input.r#type().as_ref(), &pair[0]), (&transposed, &pair[1])] {
            format.validate_quantized_types(ty, &[2], &value.elements.r#type(), &value.scales.r#type())?;
            if !value
                .global_scale
                .as_ref()
                .is_some_and(|scale| scale.r#type().rank() == 0 && scale.r#type().data_type() == DataType::F32)
            {
                return Err(TypeError::invalid("paired quantization requires scalar `f32` global scales").into());
            }
        }

        Ok(Some(pair))
    }

    /// Quantizes the right input once. A specialized encoder can also produce its packed transpose before
    /// discarding the tile, sharing the same global and block scales between contractions.
    fn prepare_rhs(&self, rhs: &V) -> Result<(BlockQuantizedValue<V>, BlockQuantizedValue<V>), ProgramError>
    where
        V: Abs
            + Broadcast
            + BlockQuantize
            + Clamp
            + ConvertElementType
            + Div
            + Mul
            + Reduce
            + ReducePrecision
            + Reshape
            + Transpose,
        V::Domain: Fill<f64, V>,
    {
        let rhs = self.normalize_rhs(rhs)?;
        let format = self.configuration.rhs_format;
        let maximum = rhs.abs()?.reduce(&[0, 1, 2], ReductionKind::Max)?;
        let scale = format.current_scale(&maximum)?;
        let global_scale = BlockGlobalScale::Current { scale: &scale, maximum: &maximum };
        if let Some(quantizer) = self.quantizer
            && let Some((elements, scales, transposed)) =
                quantizer.quantize_with_transpose(&rhs, format, global_scale)?
        {
            format.validate_quantized_types(&rhs.r#type(), &[1, 2], &elements.r#type(), &scales.r#type())?;
            let transposed_type = rhs.r#type().transpose([0, 2, 1])?;
            let transposed_scales = scales.transpose([0, 2, 1])?;
            format.validate_quantized_types(
                &transposed_type,
                &[1, 2],
                &transposed.r#type(),
                &transposed_scales.r#type(),
            )?;
            return Ok((
                BlockQuantizedValue::new(elements, scales).with_global_scale(scale.clone()),
                BlockQuantizedValue::new(transposed, transposed_scales).with_global_scale(scale),
            ));
        }

        let rhs = self.quantize_with_scale(&rhs, format, &[1, 2], Some(global_scale), None)?;
        let transposed = Self::transpose_tiles(&rhs)?;

        Ok((rhs, transposed))
    }

    /// Transposes square tiles with their scales, preserving a scalar global scale.
    fn transpose_tiles(input: &BlockQuantizedValue<V>) -> Result<BlockQuantizedValue<V>, ProgramError>
    where
        V: Transpose,
    {
        Ok(BlockQuantizedValue {
            elements: input.elements.transpose([0, 2, 1])?,
            scales: input.scales.transpose([0, 2, 1])?,
            global_scale: input.global_scale.clone(),
        })
    }

    /// Contracts the quantized inputs that [`Self::quantize_inputs`] returns and restores the output layout.
    fn contract_inputs(&self, lhs: &BlockQuantizedValue<V>, rhs: &BlockQuantizedValue<V>) -> Result<V, ProgramError>
    where
        V: Broadcast + ConvertElementType + Mul + ManualVariationAlignment<ArrayType> + Reshape + Transpose,
        V::Domain: Context<Operation: From<ScaledDotOperation>>,
    {
        let dimensions = DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![0]);
        let tiled = self
            .configuration
            .tiled_rhs_scales
            .then(|| Self::expand_tiles(rhs, self.configuration.rhs_format.block_size, 2))
            .transpose()?;
        let rhs = tiled.as_ref().unwrap_or(rhs);
        let output = self.contract(lhs, rhs, &dimensions, self.configuration.accumulation_type)?;
        let output_shape = Shape::new(self.output_shape.iter().map(|&size| Dimension::Static(size)).collect());
        output.reshape(output_shape)
    }

    /// Computes the cotangents of the left-hand side and right-hand side inputs for the output cotangent `seed`.
    fn backward(
        &self,
        inputs: BlockScaledDotBackwardInputs<'_, V>,
        gradient_global_scale: Option<&V>,
        random_state: Option<RandomState<V>>,
        seed: &V,
    ) -> Result<(V, V), ProgramError>
    where
        V: Abs
            + Add
            + Broadcast
            + BlockQuantize
            + Clamp
            + Compare
            + ConvertElementType
            + Div
            + Dot
            + Floor
            + Mul
            + ManualVariationAlignment<ArrayType>
            + Random
            + Reduce
            + ReducePrecision
            + Rem
            + Reshape
            + Select
            + Sub
            + Transpose,
        V::Domain: Context<Operation: From<ScaledDotOperation>> + Fill<f64, V> + Iota<V>,
    {
        self.validate_extents(true)?;

        let configuration = self.configuration;
        let [batch, m, k] = self.lhs_canonical_shape;
        let [_, n, _] = self.rhs_canonical_shape;

        let normalize_seed = |data_type| {
            seed.convert_element_type(data_type)?.reshape(Shape::new(vec![
                Dimension::Static(batch),
                Dimension::Static(m),
                Dimension::Static(n),
            ]))
        };

        let lhs_dimensions = DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]);
        let rhs_dimensions = DotDimensionNumbers::new(vec![1], vec![1], vec![0], vec![0]);
        let (lhs_cotangent, rhs_cotangent) = if configuration.quantized_backward() {
            let gradient_format = configuration.gradient_format();
            let prepared = matches!(inputs, BlockScaledDotBackwardInputs::Prepared { .. });
            let pair = if prepared {
                let input = seed.reshape([batch, m, n])?;
                self.quantize_with_hadamard(&input, gradient_format, random_state.as_ref())?
            } else {
                None
            };
            let gradient_global_scale = self.global_scale(gradient_format, gradient_global_scale)?;

            // Carry the start of each draw with its portable samples. A fused quantizer consumes the state directly,
            // so the unused sample array disappears when the staged program is optimized.
            let mut state = if pair.is_some() { None } else { random_state };
            let mut draw = |shape: [usize; 3]| -> Result<_, ProgramError> {
                let Some(current) = state.take() else {
                    return Ok(None);
                };
                let (next, samples) =
                    current.clone().random_uniform(&ArrayType::new_static(self.computation_type, shape))?;
                state = Some(next);
                Ok(Some((current, samples)))
            };
            let noise = draw([batch, m, n])?;
            let weight_gradient_noise = draw([batch, m, n])?;

            // The left input is quantized along M for the weight gradient. Only this contraction uses the Hadamard
            // transform, and it must transform both operands before computing their current scales.
            let quantize_lhs = |value: V, format, global_scale, noise: Option<&(RandomState<V>, V)>| {
                let value = if configuration.hadamard_transform {
                    BlockScaledDotConfiguration::apply_hadamard_transform(&value)?
                } else {
                    value
                };
                self.quantize(&value, format, [1], global_scale, noise)
            };

            let original_lhs = |lhs: &V, global_scale: Option<&V>| {
                quantize_lhs(
                    self.normalize(lhs, configuration.lhs_format, &self.lhs_permutation, self.lhs_canonical_shape)?,
                    configuration.lhs_format,
                    self.global_scale(configuration.lhs_format, global_scale)?,
                    None,
                )
            };

            let (lhs_along_m, rhs_along_n) = match inputs {
                BlockScaledDotBackwardInputs::Inputs { lhs, rhs, lhs_global_scale, rhs_global_scale } => {
                    let rhs = self.normalize_rhs(rhs)?;
                    let global_scale = self.global_scale(configuration.rhs_format, rhs_global_scale)?;
                    let rhs = self.quantize(&rhs, configuration.rhs_format, [1], global_scale, None)?;
                    (original_lhs(lhs, lhs_global_scale)?, rhs)
                }
                BlockScaledDotBackwardInputs::Tiled { lhs, rhs, lhs_global_scale } => {
                    let rhs = Self::expand_tiles(rhs, configuration.rhs_format.block_size, 1)?;
                    (original_lhs(lhs, lhs_global_scale)?, rhs)
                }
                BlockScaledDotBackwardInputs::Prepared { lhs, rhs } => {
                    let rhs = Self::expand_tiles(rhs, configuration.rhs_format.block_size, 2)?;
                    (lhs.clone(), rhs)
                }
                BlockScaledDotBackwardInputs::Quantized { lhs, rhs } => {
                    let global_scale =
                        if gradient_format.has_global_scale() { GlobalScale::Current } else { GlobalScale::None };
                    let rhs_noise = draw([batch, n, k])?;
                    let lhs_noise = draw([batch, m, k])?;

                    // Quantized residuals use the gradient format and independent rounding noise. A provided scale
                    // describes the forward format and may vary along the new contracting dimension, so compute any
                    // global scale from the dequantized values.
                    let lhs = lhs.block_dequantize([2], self.computation_type)?;
                    let lhs = quantize_lhs(lhs, gradient_format, global_scale.clone(), lhs_noise.as_ref())?;
                    let axes = if configuration.tiled_rhs_scales { vec![1, 2] } else { vec![2] };
                    let rhs = rhs.block_dequantize(axes, self.computation_type)?;
                    let rhs = self.quantize(&rhs, gradient_format, [1], global_scale, rhs_noise.as_ref())?;
                    (lhs, rhs)
                }
            };

            // The first draw rounds the seed along N for the input gradient. The second rounds it along M after the
            // optional Hadamard transform for the weight gradient.
            let paired = pair.is_some();
            let [seed_along_n, seed_along_m] = if let Some(pair) = pair {
                pair
            } else {
                let seed = normalize_seed(self.quantization_input_type(seed, gradient_format))?;
                let along_n =
                    self.quantize(&seed, gradient_format, [2], gradient_global_scale.clone(), noise.as_ref())?;
                let seed = if configuration.hadamard_transform {
                    BlockScaledDotConfiguration::apply_hadamard_transform(&seed)?
                } else {
                    seed
                };
                let along_m =
                    self.quantize(&seed, gradient_format, [1], gradient_global_scale, weight_gradient_noise.as_ref())?;
                [along_n, along_m]
            };

            let (lhs_dimensions, rhs_dimensions) = if prepared {
                let dimensions = |axis| DotDimensionNumbers::new(vec![axis], vec![2], vec![0], vec![0]);
                (dimensions(2), dimensions(if paired { 2 } else { 1 }))
            } else {
                (lhs_dimensions, rhs_dimensions)
            };

            // A specialized contraction writes a cotangent at its final type. The others convert it when restoring
            // the layout of its input.
            let contract = |seed, input, dimensions, data_type| match self.specialized_dot(
                seed,
                input,
                dimensions,
                self.computation_type,
                data_type,
            )? {
                Some(cotangent) => Ok::<_, ProgramError>(cotangent),
                None => seed.scaled_dot(input, Some(dimensions), Some(self.computation_type)),
            };

            let lhs_cotangent = contract(&seed_along_n, &rhs_along_n, &lhs_dimensions, self.lhs_cotangent_type)?;
            let rhs_cotangent = contract(&seed_along_m, &lhs_along_m, &rhs_dimensions, self.rhs_cotangent_type)?;

            (lhs_cotangent, rhs_cotangent)
        } else {
            match inputs {
                BlockScaledDotBackwardInputs::Inputs { lhs, rhs, lhs_global_scale, rhs_global_scale } => {
                    let seed = normalize_seed(self.computation_type)?;
                    let (lhs_global_scale, rhs_global_scale) =
                        self.normalize_global_scales(lhs_global_scale, rhs_global_scale)?;
                    let lhs =
                        self.normalize(lhs, configuration.lhs_format, &self.lhs_permutation, self.lhs_canonical_shape)?;
                    let rhs = self.normalize_rhs(rhs)?;
                    let lhs_global_scale = self.global_scale(configuration.lhs_format, lhs_global_scale.as_ref())?;
                    let rhs_global_scale = self.global_scale(configuration.rhs_format, rhs_global_scale.as_ref())?;
                    let lhs_cotangent = seed.dot(&rhs, &lhs_dimensions)?;
                    let rhs_cotangent = seed.dot(&lhs, &rhs_dimensions)?;

                    // Straight-through estimation zeroes the gradients of values that the forward quantization clipped.
                    let mask = |cotangent: V, value: &V, format: BlockScaleFormat, global_scale: GlobalScale<V>| {
                        if !configuration.gradient_format().has_global_scale() || !format.has_global_scale() {
                            return Ok::<_, ProgramError>(cotangent);
                        }
                        let threshold = match global_scale {
                            GlobalScale::None => self.fill(value, 1.0)?,
                            GlobalScale::Provided(global_scale) => self.broadcast_global_scale(
                                &global_scale,
                                [batch, value.r#type().dimension(1).value().unwrap(), k],
                            )?,
                            GlobalScale::Current => return Ok(cotangent),
                        };

                        // A supplied group maximum is already the clipping threshold in the units of the input.
                        let threshold =
                            if format.scale_rule.nvfp4_global_scaling() == Some(Nvfp4GlobalScaling::PerGroup) {
                                threshold
                            } else {
                                threshold.mul(&self.fill(value, format.largest_unclipped_value()?)?)?
                            };
                        let kept = value.abs()?.compare(&threshold, ComparisonDirection::LessThanOrEqual)?;
                        kept.select(&cotangent, &self.fill(value, 0.0)?)
                    };
                    let lhs_cotangent = mask(lhs_cotangent, &lhs, configuration.lhs_format, lhs_global_scale)?;
                    let rhs_cotangent = mask(rhs_cotangent, &rhs, configuration.rhs_format, rhs_global_scale)?;
                    (lhs_cotangent, rhs_cotangent)
                }
                BlockScaledDotBackwardInputs::Tiled { .. } | BlockScaledDotBackwardInputs::Prepared { .. } => {
                    unreachable!("tiled scales require quantized backward contractions")
                }
                BlockScaledDotBackwardInputs::Quantized { lhs, rhs } => {
                    // Apply the saved scales at the computation type before rounding each operand to `bf16`.
                    let seed = normalize_seed(DataType::BF16)?;
                    let rhs = rhs.block_dequantize([2], self.computation_type)?.convert_element_type(DataType::BF16)?;
                    let lhs_cotangent =
                        seed.dot_with_accumulation_type(&rhs, &lhs_dimensions, self.computation_type)?;
                    let lhs = lhs.block_dequantize([2], self.computation_type)?.convert_element_type(DataType::BF16)?;
                    let rhs_cotangent =
                        seed.dot_with_accumulation_type(&lhs, &rhs_dimensions, self.computation_type)?;
                    (lhs_cotangent, rhs_cotangent)
                }
            }
        };

        Ok((
            self.denormalize(&lhs_cotangent, &self.lhs_permutation, &self.lhs_shape, self.lhs_cotangent_type)?,
            self.denormalize(&rhs_cotangent, &self.rhs_permutation, &self.rhs_shape, self.rhs_cotangent_type)?,
        ))
    }

    /// Returns the provided global scales of both inputs in the form that the normalized layout of their inputs takes.
    /// A rank-0 scale is returned unchanged. A grouped scale is transposed like its input and merged to the shape
    /// `[batch, free, 1]`. A scale shared across the free dimensions keeps the shape `[batch, 1, 1]`.
    fn normalize_global_scales(
        &self,
        lhs_global_scale: Option<&V>,
        rhs_global_scale: Option<&V>,
    ) -> Result<(Option<V>, Option<V>), ProgramError>
    where
        V: Broadcast + Reshape + Transpose,
    {
        let dimensions = &self.configuration.dimensions;
        let batch_rank = dimensions.lhs_batching_dimensions().len();
        let normalize = |global_scale: Option<&V>,
                         shape: &[usize],
                         permutation: &[usize],
                         contracting_dimensions: &[usize],
                         canonical_shape: [usize; 3]|
         -> Result<Option<V>, ProgramError> {
            let Some(global_scale) = global_scale else { return Ok(None) };
            let scale_type = global_scale.r#type();
            if scale_type.rank() == 0 {
                return Ok(Some(global_scale.clone()));
            }

            // Preserve one maximum per matrix instead of saving a copy for each row in the forward residuals.
            let free_axes = &permutation[batch_rank..permutation.len() - contracting_dimensions.len()];
            let shared = free_axes.iter().all(|&axis| scale_type.dimension(axis).value() == Some(1));
            let grouped_shape = shape
                .iter()
                .enumerate()
                .map(|(axis, &extent)| {
                    let repeat = contracting_dimensions.contains(&axis) || shared && free_axes.contains(&axis);
                    Dimension::Static(if repeat { 1 } else { extent })
                })
                .collect::<Vec<_>>();
            let global_scale = global_scale.broadcast_to(Shape::new(grouped_shape))?;
            let global_scale = if permutation.iter().enumerate().all(|(index, &axis)| index == axis) {
                global_scale
            } else {
                global_scale.transpose(permutation.to_vec())?
            };
            let [batch, free, _] = canonical_shape;
            let free = if shared { 1 } else { free };
            let normalized_shape = vec![Dimension::Static(batch), Dimension::Static(free), Dimension::Static(1)];
            Ok(Some(global_scale.reshape(Shape::new(normalized_shape))?))
        };

        Ok((
            normalize(
                lhs_global_scale,
                &self.lhs_shape,
                &self.lhs_permutation,
                dimensions.lhs_contracting_dimensions(),
                self.lhs_canonical_shape,
            )?,
            normalize(
                rhs_global_scale,
                &self.rhs_shape,
                &self.rhs_permutation,
                dimensions.rhs_contracting_dimensions(),
                self.rhs_canonical_shape,
            )?,
        ))
    }

    /// Returns the global scale source of a tensor in `format` with the optional provided `global_scale`.
    fn global_scale(&self, format: BlockScaleFormat, global_scale: Option<&V>) -> Result<GlobalScale<V>, ProgramError>
    where
        V: ConvertElementType,
    {
        if !format.has_global_scale() {
            return Ok(GlobalScale::None);
        }
        match (self.configuration.global_scaling, global_scale) {
            (BlockScaledGlobalScaling::Current, _) => Ok(GlobalScale::Current),
            (BlockScaledGlobalScaling::Provided, Some(global_scale)) => {
                Ok(GlobalScale::Provided(global_scale.convert_element_type(self.computation_type)?))
            }
            (BlockScaledGlobalScaling::Provided, None) if format.scale_rule.nvfp4_global_scaling().is_some() => {
                Ok(GlobalScale::Current)
            }
            (BlockScaledGlobalScaling::Provided, None) => Ok(GlobalScale::None),
        }
    }

    /// Quantizes the normalized `value`, keeping one scale for each block along `block_axes`.
    fn quantize(
        &self,
        value: &V,
        format: BlockScaleFormat,
        block_axes: impl AsRef<[usize]>,
        global_scale: GlobalScale<V>,
        rounding: Option<&(RandomState<V>, V)>,
    ) -> Result<BlockQuantizedValue<V>, ProgramError>
    where
        V: Abs + Broadcast + BlockQuantize + Clamp + ConvertElementType + Div + Mul + Reduce + Reshape,
        V::Domain: Fill<f64, V>,
    {
        // `BlockScaleRule::Nvfp4` computes its own global scales. Groups can use a supplied maximum.
        let (scale, maximum);
        let global_scale = match &global_scale {
            GlobalScale::None => None,
            GlobalScale::Provided(scale) => Some(BlockGlobalScale::Provided(scale)),
            GlobalScale::Current if format.scale_rule.nvfp4_global_scaling().is_some() => None,
            GlobalScale::Current => {
                maximum = value.abs()?.reduce(&[0, 1, 2], ReductionKind::Max)?;
                scale = format.current_scale(&maximum)?;
                Some(BlockGlobalScale::Current { scale: &scale, maximum: &maximum })
            }
        };

        self.quantize_with_scale(value, format, block_axes.as_ref(), global_scale, rounding)
    }

    /// Packs a normalized input using an already resolved scale. A specialized encoder can read the original maximum
    /// even when another device supplied it or the attempt to pack both orientations together declined.
    fn quantize_with_scale(
        &self,
        value: &V,
        format: BlockScaleFormat,
        axes: &[usize],
        global_scale: Option<BlockGlobalScale<'_, V>>,
        rounding: Option<&(RandomState<V>, V)>,
    ) -> Result<BlockQuantizedValue<V>, ProgramError>
    where
        V: BlockQuantize + ConvertElementType,
    {
        let scale = global_scale.as_ref().map(BlockGlobalScale::scale);
        if let Some(quantizer) = self.quantizer
            && format.scale_rule.nvfp4_global_scaling().is_none()
            && let Some((elements, scales)) =
                quantizer.quantize(value, format, axes, global_scale, rounding.map(|(state, _)| state))?
        {
            format.validate_quantized_types(&value.r#type(), axes, &elements.r#type(), &scales.r#type())?;
            return Ok(BlockQuantizedValue { elements, scales, global_scale: scale.cloned() });
        }

        value.convert_element_type(self.computation_type)?.block_quantize_with_options(
            format.block_size,
            format.element_type,
            format.scale_type,
            format.scale_rule,
            axes,
            scale,
            rounding.map(|(_, samples)| samples),
        )
    }

    /// Shares a maximum across row shards before quantization. Each tile scale occurs once in the gather, and
    /// [`Self::expand_tiles`] broadcasts it separately for the forward and input gradient contractions.
    fn gather_rhs(&self, rhs: &V, axes: &CollectiveAxes) -> Result<BlockQuantizedValue<V>, ProgramError>
    where
        V: Abs
            + Broadcast
            + BlockQuantize
            + Clamp
            + ConvertElementType
            + Div
            + Mul
            + ParallelAllGather
            + ParallelReduce
            + Reduce
            + ReducePrecision
            + Reshape
            + Transpose,
        V::Domain: Fill<f64, V>,
    {
        let [_, rows, columns] = self.rhs_canonical_shape;
        let format = self.configuration.rhs_format;
        let local = self.normalize_rhs(rhs)?;
        let mut maximum = local.abs()?.reduce(&[0, 1, 2], ReductionKind::Max)?;
        for name in axes.names() {
            maximum = maximum.parallel_reduce(ReductionKind::Max, name)?;
        }
        let scale = format.current_scale(&maximum)?;

        // The device that owns the largest magnitude sets the scale of every shard.
        let global_scale = BlockGlobalScale::Current { scale: &scale, maximum: &maximum };
        let mut tiled = self.quantize_with_scale(&local, format, &[1, 2], Some(global_scale), None)?;

        // Gather pairs of FP4 elements as bytes so the collective needs no sub-byte data type.
        let bytes = tiled
            .elements
            .reshape([rows, columns / 2, 2])?
            .bitcast_element_type(DataType::U8)?
            .parallel_all_gather_tiled(axes, 0)?;
        let total = bytes.r#type().dimension(0).value().unwrap();

        tiled.elements = bytes.bitcast_element_type(format.element_type)?.reshape([1, total, columns])?;
        tiled.scales = tiled
            .scales
            .reshape([rows / format.block_size, columns / format.block_size])?
            .bitcast_element_type(DataType::U8)?
            .parallel_all_gather_tiled(axes, 0)?
            .bitcast_element_type(format.scale_type)?
            .reshape([1, total / format.block_size, columns / format.block_size])?;

        Ok(tiled)
    }

    /// Expands square tile scales along the free dimension of a single contraction.
    fn expand_tiles(
        input: &BlockQuantizedValue<V>,
        block_size: usize,
        axis: usize,
    ) -> Result<BlockQuantizedValue<V>, ProgramError>
    where
        V: Broadcast + Reshape,
    {
        let BlockQuantizedValue { elements, scales, global_scale } = input;

        // Every tile scale repeats over the `block_size` rows of its tile along the dimension other than `axis`.
        let repeated_axis = 3 - axis;
        let mut expanded_type = scales.r#type().into_owned();
        expanded_type = expanded_type.with_inserted_dimension(repeated_axis + 1, Dimension::Static(block_size))?;
        let output_axes = if repeated_axis == 1 { [0, 1, 3] } else { [0, 1, 2] };
        let mut shape = scales.r#type().shape().dimensions().to_vec();
        shape[repeated_axis] = elements.r#type().dimension(repeated_axis);
        let scales = scales.broadcast(expanded_type, &output_axes)?.reshape(Shape::new(shape))?;

        Ok(BlockQuantizedValue { elements: elements.clone(), scales, global_scale: global_scale.clone() })
    }

    /// Contracts two quantized inputs with [`ScaledDot`], including their global scales. When the left format uses a
    /// global scale (i.e., the `nvfp4` mode of JAX), the product accumulates at the computation type and converts to
    /// `data_type` afterwards, as in JAX, which accumulates at `f32`. Other products accumulate at `data_type`
    /// directly, unless [`ScaledDotOperation`] cannot accumulate its `bf16` dequantized inputs at it (e.g., `f16`).
    /// Those products accumulate at the computation type as well.
    fn contract(
        &self,
        lhs: &BlockQuantizedValue<V>,
        rhs: &BlockQuantizedValue<V>,
        dimensions: &DotDimensionNumbers,
        data_type: DataType,
    ) -> Result<V, ProgramError>
    where
        V: Broadcast + ConvertElementType + Mul + ManualVariationAlignment<ArrayType> + Reshape + Transpose,
        V::Domain: Context<Operation: From<ScaledDotOperation>>,
    {
        let accumulation_type = if self.configuration.lhs_format.has_global_scale()
            || !matches!(data_type, DataType::BF16 | DataType::F32 | DataType::F64)
        {
            self.computation_type
        } else {
            data_type
        };

        if let Some(output) = self.specialized_dot(lhs, rhs, dimensions, accumulation_type, data_type)? {
            return Ok(output);
        }

        lhs.scaled_dot(rhs, Some(dimensions), Some(accumulation_type))?.convert_element_type(data_type)
    }

    /// Contracts two quantized inputs with [`BlockQuantizer::scaled_dot`], if the quantizer specializes this
    /// contraction, and validates the result against the portable contraction followed by the requested conversion.
    fn specialized_dot(
        &self,
        lhs: &BlockQuantizedValue<V>,
        rhs: &BlockQuantizedValue<V>,
        dimensions: &DotDimensionNumbers,
        accumulation_type: DataType,
        data_type: DataType,
    ) -> Result<Option<V>, ProgramError> {
        let Some(quantizer) = self.quantizer else { return Ok(None) };
        let Some(output) = quantizer.scaled_dot(lhs, rhs, dimensions, accumulation_type, data_type)? else {
            return Ok(None);
        };
        let expected = lhs
            .scaled_dot_output_type(rhs, Some(dimensions), Some(accumulation_type))?
            .with_data_type(data_type);
        let output_type = output.r#type();
        if output_type.as_ref() != &expected {
            return Err(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` specialized contraction must have type `{expected}` but got `{output_type}`",
            ))
            .into());
        }
        Ok(Some(output))
    }

    /// Returns a value of the computation type with the shape of `value` and every element set to `constant`.
    fn fill(&self, value: &V, constant: f64) -> Result<V, ProgramError>
    where
        V::Domain: Fill<f64, V>,
    {
        value
            .domain()
            .fill(&ArrayType::new(self.computation_type, value.r#type().shape().clone()), constant)
    }

    /// Broadcasts `global_scale`, which has rank 0 or the normalized form of a grouped global scale, to a rank-3
    /// array of `shape`, keeping its placement.
    fn broadcast_global_scale(&self, global_scale: &V, shape: [usize; 3]) -> Result<V, ProgramError>
    where
        V: Broadcast,
    {
        if global_scale.r#type().rank() != 0 {
            return global_scale.broadcast_to(Shape::new(shape.iter().map(|&size| Dimension::Static(size)).collect()));
        }
        let mut expanded_type = global_scale.r#type().into_owned();
        for (axis, size) in shape.into_iter().enumerate() {
            expanded_type = expanded_type.with_inserted_dimension(axis, Dimension::Static(size))?;
        }
        global_scale.broadcast(expanded_type, &[])
    }
}

/// Rounds the `f32` or `f64` `value` to the grid of a narrow floating-point type whose normal values have
/// `mantissa_bits` explicit mantissa bits and whose smallest normal value is `2^min_exponent`, below which the
/// grid spacing stays constant (i.e., subnormal values). Rounding is to the nearest grid value with ties to even, or
/// stochastic with `rounding_noise` (refer to [`BlockQuantize::block_quantize_with_options`]). `value` must be finite,
/// and the result is not clamped to the finite range of the narrow type.
///
/// The grid spacing at `x` derives from the power of two of [`binade_scale`], which is zero for zero and subnormal
/// values, where the clamp to the smallest normal value applies. Rounding to the nearest value is exact, because it
/// only multiplies or divides by powers of two and rounds to an integer. Stochastic rounding adds the noise first, and
/// that addition itself rounds, so values within one unit in the last place of the computation type below an integer
/// round up to it.
///
/// # Parameters
///
///   - `value`: Value to round, whose element type is the computation type.
///   - `min_exponent`: Exponent of the smallest normal value of the narrow type.
///   - `mantissa_bits`: Number of explicit mantissa bits of the narrow type.
///   - `rounding_noise`: Optional uniform samples in `[0, 1)` that select stochastic rounding.
///   - `fill`: Function that returns a value with the type of `value` and every element set to its argument.
fn round_to_floating_point_grid<V, F>(
    value: &V,
    min_exponent: i32,
    mantissa_bits: i32,
    rounding_noise: Option<&V>,
    fill: &F,
) -> Result<V, ProgramError>
where
    V: Value<Type = ArrayType> + Add + And + Clamp + ConvertElementType + Div + Floor + Mul + Round,
    F: Fn(f64) -> Result<V, ProgramError>,
{
    let spacing = binade_scale(value, fill)?
        .clamp(&fill(2f64.powi(min_exponent))?, &fill(f64::INFINITY)?)?
        .mul(&fill(2f64.powi(-mantissa_bits))?)?;
    let quotients = value.div(&spacing)?;
    let integers = match rounding_noise {
        Some(rounding_noise) => quotients.add(rounding_noise)?.floor()?,
        None => quotients.round()?,
    };
    integers.mul(&spacing)
}

/// Returns the power of two `2^floor(log2(|x|))` of every normal `f32` or `f64` value `x` in `value`, which keeps only
/// the exponent bits of `x` (i.e., the bits of positive infinity) and is therefore exact. The result is zero for zero
/// and subnormal values, whose exponent bits are zero, and positive infinity for infinite and NaN values.
///
/// # Parameters
///
///   - `value`: Value whose element type is the computation type.
///   - `fill`: Function that returns a value with the type of `value` and every element set to its argument.
fn binade_scale<V, F>(value: &V, fill: &F) -> Result<V, ProgramError>
where
    V: Value<Type = ArrayType> + And + ConvertElementType,
    F: Fn(f64) -> Result<V, ProgramError>,
{
    let computation_type = value.r#type().data_type();
    let bits_type = if computation_type == DataType::F64 { DataType::U64 } else { DataType::U32 };
    value
        .bitcast_element_type(bits_type)?
        .and(&fill(f64::INFINITY)?.bitcast_element_type(bits_type)?)?
        .bitcast_element_type(computation_type)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Mutex;

    use approx::assert_abs_diff_eq;
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrValue, ArrayOperation, DimensionBounds, DimensionValue, DimensionVariable,
        Layout, LogicalMesh, MeshAxis, MeshAxisType, Sharding, ShardingDimension, TiledLayout,
    };
    use crate::axes::{AxisError, NamedAxis};
    use crate::batching::batch;
    use crate::contexts::{EagerContext, ProjectedContext};
    use crate::differentiation::differentiate_at;
    use crate::macros::{
        check_gradient, check_operation_batching, check_operation_partial_evaluation, check_operation_type_inference,
    };
    use crate::operations::assertions::AssertionError;
    use crate::operations::sharding::shard_map::{ShardMapOptions, shard_map};
    use crate::parameters::Placeholder;
    use crate::partial::PartialValue;
    use crate::programs::{EmptyRegionDriver, ProjectedValue, TypedProgram};
    use crate::tracing::{Tracer, TracingContext};

    use super::*;

    type EagerArrayContext = EagerContext<Array, ArrayOperation<Array>>;
    type EagerArrayIrContext = EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>;

    /// Returns a `[rows, columns]` matrix whose values cycle through `values` in row-major order.
    fn cyclic_matrix(rows: usize, columns: usize, values: &[f32]) -> Array {
        Array::matrix(rows, columns, (0..rows * columns).map(|index| values[index % values.len()]).collect()).unwrap()
    }

    /// Binds the primitive directly so its optional block-scale inputs can be tested independently of the structured
    /// frontend, which always supplies both block scales.
    fn bind_scaled_dot<V: Value<Type = ArrayType>>(
        lhs: &V,
        rhs: &V,
        lhs_scale: Option<&V>,
        rhs_scale: Option<&V>,
        dimensions: Option<&DotDimensionNumbers>,
        accumulation_type: Option<DataType>,
    ) -> Result<V, ProgramError>
    where
        V::Domain: Context<Operation: From<ScaledDotOperation>>,
    {
        let dimensions = match dimensions {
            Some(dimensions) => dimensions.clone(),
            None => ScaledDotOperation::default_dimensions(lhs.r#type().rank())?,
        };
        let operation = ScaledDotOperation::new(
            dimensions,
            accumulation_type.unwrap_or(DataType::F32),
            lhs_scale.is_some(),
            rhs_scale.is_some(),
        );
        let mut inputs = vec![lhs.clone(), rhs.clone()];
        inputs.extend(lhs_scale.cloned());
        inputs.extend(rhs_scale.cloned());
        let mut outputs = lhs.domain().bind(operation, Vec::new(), &inputs)?;
        Ok(outputs.remove(0))
    }

    #[test]
    fn test_block_quantized_value_new() {
        let elements = Array::vector(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let scales = Array::vector(vec![2.0f32, 3.0]).unwrap();
        assert_eq!(
            BlockQuantizedValue::new(elements.clone(), scales.clone()),
            BlockQuantizedValue { elements, scales, global_scale: None },
        );
        assert_eq!(
            BlockQuantizedValue::new(Placeholder, Placeholder),
            BlockQuantizedValue { elements: Placeholder, scales: Placeholder, global_scale: None },
        );
    }

    #[test]
    fn test_block_quantized_value_with_global_scale() {
        // Setting a global scale replaces any previous one and keeps the elements and block scales.
        let elements = Array::vector(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let scales = Array::vector(vec![2.0f32, 3.0]).unwrap();
        let global_scale = Array::scalar(5.0f32).unwrap();
        let value = BlockQuantizedValue::new(elements.clone(), scales.clone());
        assert_eq!(
            value.clone().with_global_scale(global_scale.clone()),
            BlockQuantizedValue {
                elements: elements.clone(),
                scales: scales.clone(),
                global_scale: Some(global_scale),
            },
        );
        let replacement = Array::scalar(7.0f32).unwrap();
        assert_eq!(
            value.with_global_scale(Array::scalar(5.0f32).unwrap()).with_global_scale(replacement.clone()),
            BlockQuantizedValue { elements, scales, global_scale: Some(replacement) },
        );
    }

    #[test]
    fn test_block_quantized_value_scaled_dot_output_type() {
        let lhs = BlockQuantizedValue::new(
            ArrayType::new_static(DataType::F4E2M1FN, [4, 16]),
            ArrayType::new_static(DataType::F8E4M3FN, [4, 1]),
        );
        let rhs = BlockQuantizedValue::new(
            ArrayType::new_static(DataType::F4E2M1FN, [16, 8]),
            ArrayType::new_static(DataType::F8E4M3FN, [1, 8]),
        );
        let expected = ArrayType::new_static(DataType::F32, [4, 8]);
        assert_eq!(lhs.scaled_dot_output_type(&rhs, None, None), Ok(expected.clone()));

        // The global scale alone can make the result vary. Multiplication uses the wider scale precision, and the final
        // conversion back to the accumulation type preserves that variation.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let varying = Sharding::replicated(mesh.clone(), 0).with_varying_manual_axes(["x"]).unwrap();
        let lhs = lhs.with_global_scale(ArrayType::scalar(DataType::F64).with_sharding(varying).unwrap());
        let rhs = rhs.with_global_scale(ArrayType::scalar(DataType::F32));
        let placement = Sharding::replicated(mesh.clone(), 2).with_varying_manual_axes(["x"]).unwrap();
        let expected = expected.with_sharding(placement).unwrap();
        assert_eq!(lhs.scaled_dot_output_type(&rhs, None, None), Ok(expected.clone()));

        // Each group on the right scales a column of the output.
        let rhs = rhs.with_global_scale(
            ArrayType::new_static(DataType::F32, [1, 8]).with_sharding(Sharding::replicated(mesh, 2)).unwrap(),
        );
        let dimensions = DotDimensionNumbers::matmul();
        assert_eq!(
            lhs.scaled_dot_output_type(&rhs, Some(&dimensions), Some(DataType::BF16)),
            Ok(expected.with_data_type(DataType::BF16)),
        );
    }

    #[test]
    fn test_block_quantized_value_parameterized() {
        // The parameters are the elements, the block scales, and the global scale when present, in that order.
        let input = BlockQuantizedValue::new(
            Array::vector(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap(),
            Array::vector(vec![2.0f32, 3.0]).unwrap(),
        )
        .with_global_scale(Array::scalar(5.0f32).unwrap());
        let structure = BlockQuantizedValue::new(Placeholder, Placeholder).with_global_scale(Placeholder);
        assert_eq!(input.parameter_structure(), structure);
        assert_eq!(
            input.parameters().cloned().collect::<Vec<_>>(),
            vec![input.elements.clone(), input.scales.clone(), input.global_scale.clone().unwrap()],
        );
        assert_eq!(BlockQuantizedValue::from_parameters(structure, input.clone().into_parameters()), Ok(input.clone()));

        // The complete representation, including its optional scalar, is a structured tracing boundary.
        let input_types = input.clone().map_parameters(|value| value.r#type().into_owned()).unwrap();
        let (output_types, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |value: BlockQuantizedValue<Tracer<_>>| Ok(value),
            input_types.clone(),
        )
        .unwrap();
        assert_eq!(output_types, input_types);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[4], %1:f32[2], %2:f32[] .
                in (%0, %1, %2)
            "}
            .trim_end(),
        );
        assert_eq!(program.interpret(input.clone()), Ok(input));
    }

    #[test]
    fn test_block_quantize() {
        // The `NVFP4` recipe uses `f4e2m1fn` elements with `f8e4m3fn` scales `max_abs(block) / 6`. Every block below is
        // a scaled copy of `f4e2m1fn` grid points whose scale is exactly representable in `f8e4m3fn`, so quantization
        // is exact. The block whose values are all zero uses the smallest positive scale, `2^-9`.
        let input = Array::matrix(
            2,
            8,
            vec![
                3.0f32, 1.5, 0.5, 6.0, 0.5, 1.0, 0.25, 1.5, // Blocks with scales `1.0` and `0.25`.
                -12.0, 6.0, 3.0, -1.0, 0.0, 0.0, 0.0, 0.0, // Blocks with scale `2.0` and the smallest scale.
            ],
        )
        .unwrap();
        let BlockQuantizedValue { elements, scales, .. } =
            input.block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN).unwrap();
        assert_eq!(elements.r#type().into_owned(), ArrayType::new_static(DataType::F4E2M1FN, [2, 8]));
        assert_eq!(scales.r#type().into_owned(), ArrayType::new_static(DataType::F8E4M3FN, [2, 2]));
        assert_eq!(scales.to_f64s(), vec![1.0, 0.25, 2.0, 0.001953125]);
        assert_eq!(
            elements.to_f64s(),
            vec![3.0, 1.5, 0.5, 6.0, 2.0, 4.0, 1.0, 6.0, -6.0, 3.0, 1.5, -0.5, 0.0, 0.0, 0.0, 0.0],
        );

        // The quantized inputs contract through `scaled_dot` to the exact full precision dot product.
        let dimensions = DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new());
        assert_eq!(
            bind_scaled_dot(&elements, &elements, Some(&scales), Some(&scales), Some(&dimensions), Some(DataType::F32)),
            input.dot(&input, &dimensions),
        );
    }

    #[test]
    fn test_block_quantize_mxfp8() {
        // The OCP MX recipe uses `f8e4m3fn` elements with power of two `f8e8m0fnu` scales
        // `2^(floor(log2(max_abs(block))) - 8)`. Several block maxima below are exact powers of two, and every
        // quotient is exactly representable in `f8e4m3fn`, so quantization is exact. The block whose values are
        // all zero uses the smallest scale, `2^-126`.
        let input = Array::matrix(
            2,
            8,
            vec![
                4.0f32, 2.0, 1.0, 0.5, 1.75, 0.5, -1.0, 0.25, // Blocks with scales `2^-6` and `2^-8`.
                -8.0, 4.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, // Blocks with scale `2^-5` and the smallest scale.
            ],
        )
        .unwrap();
        let BlockQuantizedValue { elements, scales, .. } =
            input.block_quantize(4, DataType::F8E4M3FN, DataType::F8E8M0FNU).unwrap();
        assert_eq!(elements.r#type().into_owned(), ArrayType::new_static(DataType::F8E4M3FN, [2, 8]));
        assert_eq!(scales.r#type().into_owned(), ArrayType::new_static(DataType::F8E8M0FNU, [2, 2]));
        assert_eq!(scales.to_f64s(), vec![(-6.0f64).exp2(), (-8.0f64).exp2(), (-5.0f64).exp2(), (-126.0f64).exp2()]);
        assert_eq!(
            elements.to_f64s(),
            vec![256.0, 128.0, 64.0, 32.0, 448.0, 128.0, -256.0, 64.0, -256.0, 128.0, 64.0, 32.0, 0.0, 0.0, 0.0, 0.0],
        );

        // The quantized inputs contract through `scaled_dot` to the exact full precision dot product.
        let dimensions = DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new());
        assert_eq!(
            bind_scaled_dot(&elements, &elements, Some(&scales), Some(&scales), Some(&dimensions), Some(DataType::F32)),
            input.dot(&input, &dimensions),
        );

        // A block maximum just below a power of two stays in its own binade, so `3.9998` uses the scale
        // `2^(1 - 2) = 0.5` with `f4e2m1fn` elements, and its quotient `7.9996` saturates at `6`.
        let input = Array::vector(vec![3.9998f32, 0.75, 0.0, 0.0]).unwrap();
        let BlockQuantizedValue { elements, scales, .. } =
            input.block_quantize(4, DataType::F4E2M1FN, DataType::F8E8M0FNU).unwrap();
        assert_eq!(scales.to_f64s(), vec![0.5]);
        assert_eq!(elements.to_f64s(), vec![6.0, 1.5, 0.0, 0.0]);
    }

    #[test]
    fn test_block_quantize_saturation() {
        // An `NVFP4` block maximum above `6 · 448` would need a scale beyond the largest finite `f8e4m3fn` value, so
        // the scale saturates at `448` and the quotients saturate at the largest element magnitude instead of becoming
        // NaN.
        let input = Array::vector(vec![6000.0f32, 3000.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]).unwrap();
        let BlockQuantizedValue { elements, scales, .. } =
            input.block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN).unwrap();
        assert_eq!(scales.to_f64s(), vec![448.0, 0.171875]);
        assert_eq!(elements.to_f64s(), vec![6.0, 6.0, 0.0, 0.0, 6.0, 6.0, 6.0, 6.0]);

        // Likewise, an `f64` MX block maximum beyond the `f8e8m0fnu` range saturates at the largest scale, `2^127`.
        let input = Array::vector(vec![1e300f64, 0.0, 0.0, 0.0]).unwrap();
        let BlockQuantizedValue { elements, scales, .. } =
            input.block_quantize(4, DataType::F8E4M3FN, DataType::F8E8M0FNU).unwrap();
        assert_eq!(scales.to_f64s(), vec![127.0f64.exp2()]);
        assert_eq!(elements.to_f64s(), vec![448.0, 0.0, 0.0, 0.0]);

        // Infinite values saturate to the largest element magnitude under both recipes.
        let input = Array::vector(vec![f32::INFINITY, 1.0, f32::NEG_INFINITY, 0.0]).unwrap();
        let BlockQuantizedValue { elements, .. } =
            input.block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN).unwrap();
        assert_eq!(elements.to_f64s(), vec![6.0, 0.0, -6.0, 0.0]);
        let BlockQuantizedValue { elements, .. } =
            input.block_quantize(4, DataType::F8E4M3FN, DataType::F8E8M0FNU).unwrap();
        assert_eq!(elements.to_f64s(), vec![448.0, 0.0, -448.0, 0.0]);
    }

    #[test]
    fn test_block_quantize_round_trip_tolerance() {
        // Values off the storage grids round-trip within the quantization error of the element type. `f8e4m3fn` has
        // three mantissa bits, so each dequantized element is within about 6% of its input (apart from the OCP MX
        // saturation of a block maximum that lands past the finite range), and the contraction of eight such products
        // stays within a proportional tolerance of the full precision dot product.
        let values = [1.1f32, -2.3, 0.7, 3.9, 0.013, -0.27, 5.4, 8.9];
        let input = Array::matrix(1, 8, values.to_vec()).unwrap();
        let BlockQuantizedValue { elements, scales, .. } =
            input.block_quantize(4, DataType::F8E4M3FN, DataType::F8E8M0FNU).unwrap();
        assert_eq!(elements.r#type().into_owned(), ArrayType::new_static(DataType::F8E4M3FN, [1, 8]));
        assert_eq!(scales.r#type().into_owned(), ArrayType::new_static(DataType::F8E8M0FNU, [1, 2]));
        let dimensions = DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new());
        let product =
            bind_scaled_dot(&elements, &elements, Some(&scales), Some(&scales), Some(&dimensions), Some(DataType::F32))
                .unwrap()
                .to_f64s()[0];
        let expected = input.dot(&input, &dimensions).unwrap().to_f64s()[0];
        assert_abs_diff_eq!(product, expected, epsilon = 0.05 * expected);
    }

    #[test]
    fn test_block_quantize_ranks() {
        // Inputs of any positive rank quantize each block of their last dimension identically.
        let values = [1.1f32, -2.3, 0.7, 3.9, 0.013, -0.27, 5.4, 8.9];
        let BlockQuantizedValue { elements, scales, .. } = Array::vector(values.to_vec())
            .unwrap()
            .block_quantize(4, DataType::F8E4M3FN, DataType::F8E8M0FNU)
            .unwrap();
        assert_eq!(elements.r#type().into_owned(), ArrayType::new_static(DataType::F8E4M3FN, [8]));
        assert_eq!(scales.r#type().into_owned(), ArrayType::new_static(DataType::F8E8M0FNU, [2]));
        let rank_four =
            Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [1, 1, 1, 8]), &values).unwrap();
        let BlockQuantizedValue { elements: rank_four_elements, scales: rank_four_scales, .. } =
            rank_four.block_quantize(4, DataType::F8E4M3FN, DataType::F8E8M0FNU).unwrap();
        assert_eq!(rank_four_elements.r#type().into_owned(), ArrayType::new_static(DataType::F8E4M3FN, [1, 1, 1, 8]));
        assert_eq!(rank_four_scales.r#type().into_owned(), ArrayType::new_static(DataType::F8E8M0FNU, [1, 1, 1, 2]));
        assert_eq!(rank_four_elements.to_f64s(), elements.to_f64s());
        assert_eq!(rank_four_scales.to_f64s(), scales.to_f64s());
    }

    #[test]
    fn test_block_quantize_array_ir() {
        // Concrete array IR values quantize their array members exactly like the arrays themselves.
        let input = Array::matrix(1, 8, vec![3.0f32, 1.5, 0.5, 6.0, 0.5, 1.0, 0.25, 1.5]).unwrap();
        let BlockQuantizedValue { elements, scales, .. } =
            input.block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN).unwrap();
        assert_eq!(
            ArrayIrValue::Array(input).block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN),
            Ok(BlockQuantizedValue::new(ArrayIrValue::Array(elements), ArrayIrValue::Array(scales))),
        );
    }

    #[test]
    fn test_block_quantize_validation() {
        // Element and scale types must be supported block-scaled formats, and inputs must be `f32` or `f64` arrays of
        // positive rank.
        let input = Array::matrix(2, 8, vec![1.0f32; 16]).unwrap();
        assert_eq!(
            input.block_quantize(4, DataType::F16, DataType::F8E4M3FN),
            Err(ProgramError::from(TypeError::invalid("unsupported block-scaled element data type `f16`"))),
        );
        assert_eq!(
            input.block_quantize(4, DataType::F4E2M1FN, DataType::F16),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` does not support scale data type `f16`",
            )))),
        );
        assert_eq!(
            Array::vector(vec![1i32; 8]).unwrap().block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` expects an `f32` or `f64` input but got `i32`",
            )))),
        );
        assert_eq!(
            Array::scalar(1.0f32).unwrap().block_quantize(2, DataType::F4E2M1FN, DataType::F8E4M3FN),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` does not support rank-0 inputs",
            )))),
        );

        // `ScaledDotOperation` requires blocks of at least two values and non-empty scales.
        assert_eq!(
            input.block_quantize(1, DataType::F4E2M1FN, DataType::F8E4M3FN),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` block size must be at least 2 but got 1",
            )))),
        );
        assert_eq!(
            input.block_quantize(3, DataType::F4E2M1FN, DataType::F8E4M3FN),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` block dimension 1 size 8 is not a positive multiple of block size 3",
            )))),
        );
        assert_eq!(
            Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [2, 0]), &[])
                .unwrap()
                .block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` block dimension 1 size 0 is not a positive multiple of block size 4",
            )))),
        );

        // Staged homogeneous inputs must have a static shape, and rejected requests stage nothing.
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(0, Some(8)).unwrap()));
        let (_, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |input: Tracer<_>| {
                assert_eq!(
                    input.block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN),
                    Err(ProgramError::from(TypeError::invalid(format!(
                        "`{BLOCK_QUANTIZE_NAME}` input must have a static shape",
                    )))),
                );
                Ok(input)
            },
            ArrayType::new(DataType::F32, Shape::new(vec![extent])),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[n] .
                in (%0)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_block_quantize_staging() {
        // Quantizing a tracer stages the composition, and the staged outputs carry the element and scale types.
        let (output_types, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |input: Tracer<_>| {
                let BlockQuantizedValue { elements, scales, .. } =
                    input.block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN)?;
                Ok(vec![elements, scales])
            },
            ArrayType::new_static(DataType::F32, [2, 8]),
        )
        .unwrap();
        assert_eq!(
            output_types,
            vec![ArrayType::new_static(DataType::F4E2M1FN, [2, 8]), ArrayType::new_static(DataType::F8E4M3FN, [2, 2])],
        );
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[2, 8] .
                let %1:f32[2, 2, 4] = reshape [shape=[2, 2, 4]] %0
                    %2:f32[2, 2, 4] = abs %1
                    %3:f32[2, 2] = reduce [kind=max, axes=[2]] %2
                    %4:f32[] = constant [value=6.0]
                    %5:f32[2, 2] = broadcast [output_type=f32[2, 2], output_axes=[]] %4
                    %6:f64[2, 2] = convert_element_type [data_type=f64] %3
                    %7:f64[2, 2] = convert_element_type [data_type=f64] %5
                    %8:f64[2, 2] = div %6 %7
                    %9:f64[] = constant [value=-3.4028234663852886e38]
                    %10:f64[] = constant [value=3.4028234663852886e38]
                    %11:f64[2, 2] = clamp %9 %8 %10
                    %12:f32[2, 2] = convert_element_type [data_type=f32] %11
                    %13:f32[] = constant [value=0.001953125]
                    %14:f32[] = constant [value=448.0]
                    %15:f32[2, 2] = clamp %13 %12 %14
                    %16:u32[2, 2] = convert_element_type [data_type=u32, bitcast=true] %15
                    %17:f32[] = constant [value=inf]
                    %18:f32[2, 2] = broadcast [output_type=f32[2, 2], output_axes=[]] %17
                    %19:u32[2, 2] = convert_element_type [data_type=u32, bitcast=true] %18
                    %20:u32[2, 2] = and %16 %19
                    %21:f32[2, 2] = convert_element_type [data_type=f32, bitcast=true] %20
                    %22:f32[] = constant [value=0.015625]
                    %23:f32[2, 2] = broadcast [output_type=f32[2, 2], output_axes=[]] %22
                    %24:f32[] = constant [value=inf]
                    %25:f32[2, 2] = broadcast [output_type=f32[2, 2], output_axes=[]] %24
                    %26:f32[2, 2] = clamp %23 %21 %25
                    %27:f32[] = constant [value=0.125]
                    %28:f32[2, 2] = broadcast [output_type=f32[2, 2], output_axes=[]] %27
                    %29:f32[2, 2] = mul %26 %28
                    %30:f32[2, 2] = div %15 %29
                    %31:f32[2, 2] = round %30
                    %32:f32[2, 2] = mul %31 %29
                    %33:f8e4m3fn[2, 2] = convert_element_type [data_type=f8e4m3fn] %32
                    %34:f32[2, 2, 4] = broadcast [output_type=f32[2, 2, 4], output_axes=[0, 1]] %32
                    %35:f32[2, 8] = reshape [shape=[2, 8]] %34
                    %36:f64[2, 8] = convert_element_type [data_type=f64] %0
                    %37:f64[2, 8] = convert_element_type [data_type=f64] %35
                    %38:f64[2, 8] = div %36 %37
                    %39:f64[] = constant [value=-3.4028234663852886e38]
                    %40:f64[] = constant [value=3.4028234663852886e38]
                    %41:f64[2, 8] = clamp %39 %38 %40
                    %42:f32[2, 8] = convert_element_type [data_type=f32] %41
                    %43:f32[] = constant [value=-6.0]
                    %44:f32[] = constant [value=6.0]
                    %45:f32[2, 8] = clamp %43 %42 %44
                    %46:u32[2, 8] = convert_element_type [data_type=u32, bitcast=true] %45
                    %47:f32[] = constant [value=inf]
                    %48:f32[2, 8] = broadcast [output_type=f32[2, 8], output_axes=[]] %47
                    %49:u32[2, 8] = convert_element_type [data_type=u32, bitcast=true] %48
                    %50:u32[2, 8] = and %46 %49
                    %51:f32[2, 8] = convert_element_type [data_type=f32, bitcast=true] %50
                    %52:f32[] = constant [value=1.0]
                    %53:f32[2, 8] = broadcast [output_type=f32[2, 8], output_axes=[]] %52
                    %54:f32[] = constant [value=inf]
                    %55:f32[2, 8] = broadcast [output_type=f32[2, 8], output_axes=[]] %54
                    %56:f32[2, 8] = clamp %53 %51 %55
                    %57:f32[] = constant [value=0.5]
                    %58:f32[2, 8] = broadcast [output_type=f32[2, 8], output_axes=[]] %57
                    %59:f32[2, 8] = mul %56 %58
                    %60:f32[2, 8] = div %45 %59
                    %61:f32[2, 8] = round %60
                    %62:f32[2, 8] = mul %61 %59
                    %63:f4e2m1fn[2, 8] = convert_element_type [data_type=f4e2m1fn] %62
                in (%63, %33)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_block_quantize_dynamic_extents() {
        // A dynamic block extent is read at runtime and asserted to be a positive multiple of the block size before the
        // input is split into blocks. The recipe then stages the same arithmetic as for static shapes, with the block
        // count and the extent as dimension values.
        let extent = DimensionVariable::new("n", DimensionBounds::new(0, Some(9)).unwrap());
        let (_, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |inputs: Vec<Tracer<_>>| {
                let BlockQuantizedValue { elements, scales, .. } =
                    inputs[0].block_quantize(4, DataType::F8E4M3FN, DataType::F8E8M0FNU)?;
                Ok(vec![elements, scales])
            },
            vec![ArrayIrType::Array(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)])))],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {r#"
                lambda %0:f32[n] .
                let %1:dimension<4> = constant [value=4]
                    %2:dimension<n ∈ [0, 9)> = dimension_size [axis=0] %0
                    %3:dimension<0> = constant [value=0]
                    %4:bool[] = compare [direction=GreaterThan] %2 %3
                    () = assert [message="block extent of axis 0 must be positive", labels=["extent"]] %4 %2
                    %5:dimension<n % 4 ∈ [0, 4)> = dimension_rem %2 %1
                    %6:bool[] = compare [direction=Equal] %5 %3
                    () = assert [
                        message="block extent of axis 0 must be divisible by block size",
                        labels=["extent"],
                    ] %6 %2
                    %7:dimension<n / 4 ∈ [0, 3)> = dimension_div %2 %1
                    %8:f32[n / 4, 4] = reshape %0 %7 %1
                    %9:f32[n / 4, 4] = abs %8
                    %10:f32[n / 4] = reduce [kind=max, axes=[1]] %9
                    %11:u32[n / 4] = convert_element_type [data_type=u32, bitcast=true] %10
                    %12:f32[] = constant [value=inf]
                    %13:f32[n / 4] = broadcast [output_axes=[]] %12 %7
                    %14:u32[n / 4] = convert_element_type [data_type=u32, bitcast=true] %13
                    %15:u32[n / 4] = and %11 %14
                    %16:f32[n / 4] = convert_element_type [data_type=f32, bitcast=true] %15
                    %17:f32[] = constant [value=0.00390625]
                    %18:f32[n / 4] = broadcast [output_axes=[]] %17 %7
                    %19:f32[n / 4] = mul %16 %18
                    %20:f32[] = constant [value=1.1754944e-38]
                    %21:f32[] = constant [value=1.7014118e38]
                    %22:f32[n / 4] = clamp %20 %19 %21
                    %23:f8e8m0fnu[n / 4] = convert_element_type [data_type=f8e8m0fnu] %22
                    %24:f32[n / 4, 4] = broadcast [output_axes=[0]] %22 %7 %1
                    %25:f32[n] = reshape %24 %2
                    %26:f32[n] = div %0 %25
                    %27:f32[] = constant [value=-448.0]
                    %28:f32[] = constant [value=448.0]
                    %29:f32[n] = clamp %27 %26 %28
                    %30:u32[n] = convert_element_type [data_type=u32, bitcast=true] %29
                    %31:f32[] = constant [value=inf]
                    %32:f32[n] = broadcast [output_axes=[]] %31 %2
                    %33:u32[n] = convert_element_type [data_type=u32, bitcast=true] %32
                    %34:u32[n] = and %30 %33
                    %35:f32[n] = convert_element_type [data_type=f32, bitcast=true] %34
                    %36:f32[] = constant [value=0.015625]
                    %37:f32[n] = broadcast [output_axes=[]] %36 %2
                    %38:f32[] = constant [value=inf]
                    %39:f32[n] = broadcast [output_axes=[]] %38 %2
                    %40:f32[n] = clamp %37 %35 %39
                    %41:f32[] = constant [value=0.125]
                    %42:f32[n] = broadcast [output_axes=[]] %41 %2
                    %43:f32[n] = mul %40 %42
                    %44:f32[n] = div %29 %43
                    %45:f32[n] = round %44
                    %46:f32[n] = mul %45 %43
                    %47:f8e4m3fn[n] = convert_element_type [data_type=f8e4m3fn] %46
                in (%47, %23)
            "#}
            .trim_end(),
        );

        // Partial evaluation with an unknown input keeps every assertion, and the known recipe constants become inputs
        // of the residual program.
        let evaluation =
            program.partially_evaluate(&[PartialValue::Unknown(program.input_types()[0].clone())]).unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {"
                lambda \
                    %0:f32[n], \
                    %1:f32[], \
                    %2:f32[], \
                    %3:f32[], \
                    %4:f32[], \
                    %5:f32[], \
                    %6:f32[], \
                    %7:f32[], \
                    %8:f32[], \
                    %9:f32[], \
                    %10:f32[] .
                let %11:dimension<n ∈ [0, 9)> = dimension_size [axis=0] %0
                    %12:dimension<0> = const 0
                    %13:bool[] = compare [direction=GreaterThan] %11 %12
                    %14:dimension<4> = const 4
                    () = assert [message=\"block extent of axis 0 must be positive\", labels=[\"extent\"]] %13 %11
                    %15:dimension<n % 4 ∈ [0, 4)> = dimension_rem %11 %14
                    %16:bool[] = compare [direction=Equal] %15 %12
                    () = assert [
                        message=\"block extent of axis 0 must be divisible by block size\",
                        labels=[\"extent\"],
                    ] %16 %11
                    %17:dimension<n / 4 ∈ [0, 3)> = dimension_div %11 %14
                    %18:f32[n / 4, 4] = reshape %0 %17 %14
                    %19:f32[n / 4, 4] = abs %18
                    %20:f32[n / 4] = reduce [kind=max, axes=[1]] %19
                    %21:u32[n / 4] = convert_element_type [data_type=u32, bitcast=true] %20
                    %22:f32[n / 4] = broadcast [output_axes=[]] %1 %17
                    %23:u32[n / 4] = convert_element_type [data_type=u32, bitcast=true] %22
                    %24:u32[n / 4] = and %21 %23
                    %25:f32[n / 4] = convert_element_type [data_type=f32, bitcast=true] %24
                    %26:f32[n / 4] = broadcast [output_axes=[]] %2 %17
                    %27:f32[n / 4] = mul %25 %26
                    %28:f32[n / 4] = clamp %3 %27 %4
                    %29:f8e8m0fnu[n / 4] = convert_element_type [data_type=f8e8m0fnu] %28
                    %30:f32[n / 4, 4] = broadcast [output_axes=[0]] %28 %17 %14
                    %31:f32[n] = reshape %30 %11
                    %32:f32[n] = div %0 %31
                    %33:f32[n] = clamp %5 %32 %6
                    %34:u32[n] = convert_element_type [data_type=u32, bitcast=true] %33
                    %35:f32[n] = broadcast [output_axes=[]] %7 %11
                    %36:u32[n] = convert_element_type [data_type=u32, bitcast=true] %35
                    %37:u32[n] = and %34 %36
                    %38:f32[n] = convert_element_type [data_type=f32, bitcast=true] %37
                    %39:f32[n] = broadcast [output_axes=[]] %8 %11
                    %40:f32[n] = broadcast [output_axes=[]] %9 %11
                    %41:f32[n] = clamp %39 %38 %40
                    %42:f32[n] = broadcast [output_axes=[]] %10 %11
                    %43:f32[n] = mul %41 %42
                    %44:f32[n] = div %33 %43
                    %45:f32[n] = round %44
                    %46:f32[n] = mul %45 %43
                    %47:f8e4m3fn[n] = convert_element_type [data_type=f8e4m3fn] %46
                in (%47, %29)
            "}
            .trim_end(),
        );

        // Both programs quantize valid extents like the eager composition.
        let input = Array::vector(vec![3.0f32, 1.5, 0.5, 6.0]).unwrap();
        let BlockQuantizedValue { elements, scales, .. } =
            input.block_quantize(4, DataType::F8E4M3FN, DataType::F8E8M0FNU).unwrap();
        let expected = vec![ArrayIrValue::Array(elements), ArrayIrValue::Array(scales)];
        assert_eq!(program.interpret(vec![ArrayIrValue::Array(input.clone())]), Ok(expected.clone()));
        assert_eq!(evaluation.interpret(&EagerArrayIrContext::new(), &[ArrayIrValue::Array(input)]), Ok(expected));
        let input = Array::vector(vec![3.0f32, 1.5, 0.5, 6.0, 0.5, 1.0, 0.25, 1.5]).unwrap();
        let BlockQuantizedValue { elements, scales, .. } =
            input.block_quantize(4, DataType::F8E4M3FN, DataType::F8E8M0FNU).unwrap();
        assert_eq!(
            program.interpret(vec![ArrayIrValue::Array(input)]),
            Ok(vec![ArrayIrValue::Array(elements), ArrayIrValue::Array(scales)]),
        );

        // Empty extents and extents that are not multiples of the block size fail the assertions of their axis, both
        // before and after partial evaluation.
        let input = ArrayIrValue::Array(Array::vector(Vec::<f32>::new()).unwrap());
        let expected = ProgramError::from(AssertionError::Failed {
            message: "block extent of axis 0 must be positive".to_string(),
            observations: vec![("extent".to_string(), "0".to_string())],
        });
        assert_eq!(program.interpret(vec![input.clone()]), Err(expected.clone()));
        assert_eq!(evaluation.interpret(&EagerArrayIrContext::new(), &[input]), Err(expected));
        let input = ArrayIrValue::Array(Array::vector(vec![1.0f32; 6]).unwrap());
        let expected = ProgramError::from(AssertionError::Failed {
            message: "block extent of axis 0 must be divisible by block size".to_string(),
            observations: vec![("extent".to_string(), "6".to_string())],
        });
        assert_eq!(program.interpret(vec![input.clone()]), Err(expected.clone()));
        assert_eq!(evaluation.interpret(&EagerArrayIrContext::new(), &[input]), Err(expected));

        // Replaying the dynamic program through batching keeps one shared extent for every mapped row.
        let input = Array::matrix(2, 4, vec![3.0f32, 1.5, 0.5, 6.0, 0.5, 1.0, 0.25, 1.5]).unwrap();
        let BlockQuantizedValue { elements, scales, .. } =
            input.block_quantize(4, DataType::F8E4M3FN, DataType::F8E8M0FNU).unwrap();
        assert_eq!(
            batch(
                |input| program.interpret_in_context(&input.domain(), vec![input]),
                ArrayIrValue::Array(input),
                BatchAxis::new(0),
                vec![BatchAxis::new(0); 2],
                None,
            ),
            Ok(vec![ArrayIrValue::Array(elements), ArrayIrValue::Array(scales)]),
        );
    }

    #[test]
    fn test_block_quantize_dynamic_non_block_extents() {
        // Static block extents need no runtime assertions even when other extents are dynamic, so the reshapes are
        // proven statically and empty non-block extents quantize to empty outputs.
        let extent = DimensionVariable::new("batch", DimensionBounds::new(0, Some(3)).unwrap());
        let (_, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |input: Tracer<_>| {
                let BlockQuantizedValue { elements, scales, .. } =
                    input.block_quantize(2, DataType::F8E5M2, DataType::F8E8M0FNU)?;
                Ok(vec![elements, scales])
            },
            ArrayIrType::Array(ArrayType::new(
                DataType::F64,
                Shape::new(vec![Dimension::Dynamic(extent), Dimension::Static(4)]),
            )),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {r#"
                lambda %0:f64[batch, 4] .
                let %1:dimension<2> = constant [value=2]
                    %2:dimension<batch ∈ [0, 3)> = dimension_size [axis=0] %0
                    %3:dimension<4> = constant [value=4]
                    %4:dimension<2> = constant [value=2]
                    %5:f64[batch, 2, 2] = reshape [requires_runtime_assertion=false] %0 %2 %4 %1
                    %6:f64[batch, 2, 2] = abs %5
                    %7:f64[batch, 2] = reduce [kind=max, axes=[2]] %6
                    %8:u64[batch, 2] = convert_element_type [data_type=u64, bitcast=true] %7
                    %9:f64[] = constant [value=inf]
                    %10:dimension<2> = constant [value=2]
                    %11:f64[batch, 2] = broadcast [output_axes=[]] %9 %2 %10
                    %12:u64[batch, 2] = convert_element_type [data_type=u64, bitcast=true] %11
                    %13:u64[batch, 2] = and %8 %12
                    %14:f64[batch, 2] = convert_element_type [data_type=f64, bitcast=true] %13
                    %15:f64[] = constant [value=3.0517578125e-5]
                    %16:dimension<2> = constant [value=2]
                    %17:f64[batch, 2] = broadcast [output_axes=[]] %15 %2 %16
                    %18:f64[batch, 2] = mul %14 %17
                    %19:f64[] = constant [value=1.1754943508222875e-38]
                    %20:f64[] = constant [value=1.7014118346046923e38]
                    %21:f64[batch, 2] = clamp %19 %18 %20
                    %22:f8e8m0fnu[batch, 2] = convert_element_type [data_type=f8e8m0fnu] %21
                    %23:f64[batch, 2, 2] = broadcast [output_axes=[0, 1]] %21 %2 %4 %1
                    %24:f64[batch, 4] = reshape [requires_runtime_assertion=false] %23 %2 %3
                    %25:f64[batch, 4] = div %0 %24
                    %26:f64[] = constant [value=-57344.0]
                    %27:f64[] = constant [value=57344.0]
                    %28:f64[batch, 4] = clamp %26 %25 %27
                    %29:u64[batch, 4] = convert_element_type [data_type=u64, bitcast=true] %28
                    %30:f64[] = constant [value=inf]
                    %31:dimension<4> = constant [value=4]
                    %32:f64[batch, 4] = broadcast [output_axes=[]] %30 %2 %31
                    %33:u64[batch, 4] = convert_element_type [data_type=u64, bitcast=true] %32
                    %34:u64[batch, 4] = and %29 %33
                    %35:f64[batch, 4] = convert_element_type [data_type=f64, bitcast=true] %34
                    %36:f64[] = constant [value=6.103515625e-5]
                    %37:dimension<4> = constant [value=4]
                    %38:f64[batch, 4] = broadcast [output_axes=[]] %36 %2 %37
                    %39:f64[] = constant [value=inf]
                    %40:dimension<4> = constant [value=4]
                    %41:f64[batch, 4] = broadcast [output_axes=[]] %39 %2 %40
                    %42:f64[batch, 4] = clamp %38 %35 %41
                    %43:f64[] = constant [value=0.25]
                    %44:dimension<4> = constant [value=4]
                    %45:f64[batch, 4] = broadcast [output_axes=[]] %43 %2 %44
                    %46:f64[batch, 4] = mul %42 %45
                    %47:f64[batch, 4] = div %28 %46
                    %48:f64[batch, 4] = round %47
                    %49:f64[batch, 4] = mul %48 %46
                    %50:f8e5m2[batch, 4] = convert_element_type [data_type=f8e5m2] %49
                in (%50, %22)
            "#}
            .trim_end(),
        );
        let input = Array::matrix(2, 4, vec![3.0f64, 1.5, 0.5, 6.0, 0.5, 1.0, 0.25, 1.5]).unwrap();
        let BlockQuantizedValue { elements, scales, .. } =
            input.block_quantize(2, DataType::F8E5M2, DataType::F8E8M0FNU).unwrap();
        assert_eq!(
            program.interpret(ArrayIrValue::Array(input)),
            Ok(vec![ArrayIrValue::Array(elements), ArrayIrValue::Array(scales)]),
        );
        let input = Array::matrix(0, 4, Vec::<f64>::new()).unwrap();
        let BlockQuantizedValue { elements, scales, .. } =
            input.block_quantize(2, DataType::F8E5M2, DataType::F8E8M0FNU).unwrap();
        assert_eq!(
            program.interpret(ArrayIrValue::Array(input)),
            Ok(vec![ArrayIrValue::Array(elements), ArrayIrValue::Array(scales)]),
        );
    }

    #[test]
    fn test_block_quantize_batching() {
        // The composition inherits the batching rules of its operations, so each batch item is quantized like an
        // unbatched input, whether the batch axis leads or not.
        let input = Array::matrix(
            2,
            8,
            vec![3.0f32, 1.5, 0.5, 6.0, 0.5, 1.0, 0.25, 1.5, -12.0, 6.0, 3.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        )
        .unwrap();
        let expected = input.block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN).unwrap();
        let output_axes = BlockQuantizedValue::new(BatchAxis::new(0), BatchAxis::new(0));
        assert_eq!(
            batch(
                |input| input.block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN),
                input.clone(),
                BatchAxis::new(0),
                output_axes.clone(),
                2,
            ),
            Ok(expected.clone()),
        );
        assert_eq!(
            batch(
                |input| input.block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN),
                input.transpose(vec![1, 0]).unwrap(),
                BatchAxis::new(1),
                output_axes,
                2,
            ),
            Ok(expected),
        );
    }

    #[test]
    fn test_block_quantize_differentiation() {
        // Rounding to the element and scale grids is piecewise constant, so gradients through quantization are zero
        // rather than straight-through estimates. Training uses `block_scaled_dot`, whose rules define its gradients.
        let input = Array::vector(vec![3.0f32, 1.5, 0.5, 6.0, 0.5, 1.0, 0.25, 1.5]).unwrap();
        assert_eq!(
            differentiate_at(input.clone()).value_and_gradient(|input| {
                input
                    .block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN)?
                    .block_dequantize([-1], DataType::F32)?
                    .reduce(&[0], ReductionKind::Sum)
            }),
            Ok((Array::scalar(14.25f32).unwrap(), Array::vector(vec![0.0f32; 8]).unwrap())),
        );
    }

    #[test]
    fn test_block_quantize_sharding() {
        // Inside a manual region, the elements and scales of a varying input keep its variation for both recipes,
        // because the scales are broadcast back over their blocks with their own variation rather than to an invariant
        // type and the recipe constants are aligned with the varying values that they combine with.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let varying = |data_type: DataType, size: usize| {
            ArrayType::new_static(data_type, [size])
                .with_sharding(Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["x"]).unwrap())
                .unwrap()
        };
        let (output_types, program) = TracingContext::<Array, ArrayOperation<Array>>::trace_with_named_axes(
            |input: Tracer<_>| {
                let BlockQuantizedValue { elements, scales, .. } =
                    input.block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN)?;
                Ok(vec![elements, scales])
            },
            varying(DataType::F32, 8),
            vec![(
                "x".to_string(),
                NamedAxis::Mesh { mesh: mesh.clone(), axis: 0, size: 2, checks_manual_variation: true },
            )],
        )
        .unwrap();
        assert_eq!(output_types, vec![varying(DataType::F4E2M1FN, 8), varying(DataType::F8E4M3FN, 2)]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] .
                let %1:f32[2, 4][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = \
                        reshape [shape=[2, 4]] %0
                    %2:f32[2, 4][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = abs %1
                    %3:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        reduce [kind=max, axes=[1]] %2
                    %4:f32[] = constant [value=6.0]
                    %5:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %4
                    %6:f64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f64] %3
                    %7:f64[2] = convert_element_type [data_type=f64] %5
                    %8:f64[2][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=f64[2][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %7
                    %9:f64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %8
                    %10:f64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = div %6 %9
                    %11:f64[] = constant [value=-3.4028234663852886e38]
                    %12:f64[] = constant [value=3.4028234663852886e38]
                    %13:f64[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f64[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %11
                    %14:f64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %13
                    %15:f64[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f64[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %12
                    %16:f64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %15
                    %17:f64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = clamp %14 %10 %16
                    %18:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f32] %17
                    %19:f32[] = constant [value=0.001953125]
                    %20:f32[] = constant [value=448.0]
                    %21:f32[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f32[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %19
                    %22:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %21
                    %23:f32[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f32[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %20
                    %24:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %23
                    %25:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = clamp %22 %18 %24
                    %26:u32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=u32, bitcast=true] %25
                    %27:f32[] = constant [value=inf]
                    %28:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %27
                    %29:u32[2] = convert_element_type [data_type=u32, bitcast=true] %28
                    %30:u32[2][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=u32[2][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %29
                    %31:u32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %30
                    %32:u32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = and %26 %31
                    %33:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f32, bitcast=true] %32
                    %34:f32[] = constant [value=0.015625]
                    %35:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %34
                    %36:f32[] = constant [value=inf]
                    %37:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %36
                    %38:f32[2][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %35
                    %39:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %38
                    %40:f32[2][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %37
                    %41:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %40
                    %42:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = clamp %39 %33 %41
                    %43:f32[] = constant [value=0.125]
                    %44:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %43
                    %45:f32[2][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %44
                    %46:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %45
                    %47:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %42 %46
                    %48:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = div %25 %47
                    %49:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = round %48
                    %50:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %49 %47
                    %51:f8e4m3fn[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f8e4m3fn] %50
                    %52:f32[2, 4][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = broadcast [
                        output_type=f32[2, 4][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}],
                        output_axes=[0],
                    ] %50
                    %53:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = reshape [shape=[8]] %52
                    %54:f64[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f64] %0
                    %55:f64[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f64] %53
                    %56:f64[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = div %54 %55
                    %57:f64[] = constant [value=-3.4028234663852886e38]
                    %58:f64[] = constant [value=3.4028234663852886e38]
                    %59:f64[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f64[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %57
                    %60:f64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %59
                    %61:f64[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f64[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %58
                    %62:f64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %61
                    %63:f64[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = clamp %60 %56 %62
                    %64:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f32] %63
                    %65:f32[] = constant [value=-6.0]
                    %66:f32[] = constant [value=6.0]
                    %67:f32[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f32[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %65
                    %68:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %67
                    %69:f32[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f32[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %66
                    %70:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %69
                    %71:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = clamp %68 %64 %70
                    %72:u32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=u32, bitcast=true] %71
                    %73:f32[] = constant [value=inf]
                    %74:f32[8] = broadcast [output_type=f32[8], output_axes=[]] %73
                    %75:u32[8] = convert_element_type [data_type=u32, bitcast=true] %74
                    %76:u32[8][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=u32[8][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %75
                    %77:u32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %76
                    %78:u32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = and %72 %77
                    %79:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f32, bitcast=true] %78
                    %80:f32[] = constant [value=1.0]
                    %81:f32[8] = broadcast [output_type=f32[8], output_axes=[]] %80
                    %82:f32[] = constant [value=inf]
                    %83:f32[8] = broadcast [output_type=f32[8], output_axes=[]] %82
                    %84:f32[8][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=f32[8][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %81
                    %85:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %84
                    %86:f32[8][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=f32[8][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %83
                    %87:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %86
                    %88:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = clamp %85 %79 %87
                    %89:f32[] = constant [value=0.5]
                    %90:f32[8] = broadcast [output_type=f32[8], output_axes=[]] %89
                    %91:f32[8][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=f32[8][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %90
                    %92:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %91
                    %93:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %88 %92
                    %94:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = div %71 %93
                    %95:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = round %94
                    %96:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %95 %93
                    %97:f4e2m1fn[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f4e2m1fn] %96
                in (%97, %51)
            "}
            .trim_end(),
        );
        let (output_types, program) = TracingContext::<Array, ArrayOperation<Array>>::trace_with_named_axes(
            |input: Tracer<_>| {
                let BlockQuantizedValue { elements, scales, .. } =
                    input.block_quantize(4, DataType::F8E4M3FN, DataType::F8E8M0FNU)?;
                Ok(vec![elements, scales])
            },
            varying(DataType::F32, 8),
            vec![(
                "x".to_string(),
                NamedAxis::Mesh { mesh: mesh.clone(), axis: 0, size: 2, checks_manual_variation: true },
            )],
        )
        .unwrap();
        assert_eq!(output_types, vec![varying(DataType::F8E4M3FN, 8), varying(DataType::F8E8M0FNU, 2)]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] .
                let %1:f32[2, 4][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = \
                        reshape [shape=[2, 4]] %0
                    %2:f32[2, 4][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = abs %1
                    %3:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        reduce [kind=max, axes=[1]] %2
                    %4:u32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=u32, bitcast=true] %3
                    %5:f32[] = constant [value=inf]
                    %6:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %5
                    %7:u32[2] = convert_element_type [data_type=u32, bitcast=true] %6
                    %8:u32[2][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=u32[2][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %7
                    %9:u32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %8
                    %10:u32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = and %4 %9
                    %11:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f32, bitcast=true] %10
                    %12:f32[] = constant [value=0.00390625]
                    %13:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %12
                    %14:f32[2][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %13
                    %15:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %14
                    %16:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %11 %15
                    %17:f32[] = constant [value=1.1754944e-38]
                    %18:f32[] = constant [value=1.7014118e38]
                    %19:f32[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f32[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %17
                    %20:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %19
                    %21:f32[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f32[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %18
                    %22:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %21
                    %23:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = clamp %20 %16 %22
                    %24:f8e8m0fnu[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f8e8m0fnu] %23
                    %25:f32[2, 4][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = broadcast [
                        output_type=f32[2, 4][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}],
                        output_axes=[0],
                    ] %23
                    %26:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = reshape [shape=[8]] %25
                    %27:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = div %0 %26
                    %28:f32[] = constant [value=-448.0]
                    %29:f32[] = constant [value=448.0]
                    %30:f32[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f32[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %28
                    %31:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %30
                    %32:f32[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f32[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %29
                    %33:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %32
                    %34:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = clamp %31 %27 %33
                    %35:u32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=u32, bitcast=true] %34
                    %36:f32[] = constant [value=inf]
                    %37:f32[8] = broadcast [output_type=f32[8], output_axes=[]] %36
                    %38:u32[8] = convert_element_type [data_type=u32, bitcast=true] %37
                    %39:u32[8][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=u32[8][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %38
                    %40:u32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %39
                    %41:u32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = and %35 %40
                    %42:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f32, bitcast=true] %41
                    %43:f32[] = constant [value=0.015625]
                    %44:f32[8] = broadcast [output_type=f32[8], output_axes=[]] %43
                    %45:f32[] = constant [value=inf]
                    %46:f32[8] = broadcast [output_type=f32[8], output_axes=[]] %45
                    %47:f32[8][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=f32[8][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %44
                    %48:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %47
                    %49:f32[8][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=f32[8][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %46
                    %50:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %49
                    %51:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = clamp %48 %42 %50
                    %52:f32[] = constant [value=0.125]
                    %53:f32[8] = broadcast [output_type=f32[8], output_axes=[]] %52
                    %54:f32[8][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=f32[8][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %53
                    %55:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %54
                    %56:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %51 %55
                    %57:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = div %34 %56
                    %58:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = round %57
                    %59:f32[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %58 %56
                    %60:f8e4m3fn[8][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f8e4m3fn] %59
                in (%60, %24)
            "}
            .trim_end(),
        );

        // Explicit placement of the leading dimension is likewise kept rather than dropped by the scale broadcast.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharded = |data_type: DataType, columns: usize| {
            ArrayType::new_static(data_type, [2, columns])
                .with_sharding(
                    Sharding::new(
                        mesh.clone(),
                        vec![ShardingDimension::sharded(["y"]), ShardingDimension::replicated()],
                    )
                    .unwrap(),
                )
                .unwrap()
        };
        let (output_types, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |input: Tracer<_>| {
                let BlockQuantizedValue { elements, scales, .. } =
                    input.block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN)?;
                Ok(vec![elements, scales])
            },
            sharded(DataType::F32, 8),
        )
        .unwrap();
        assert_eq!(output_types, vec![sharded(DataType::F4E2M1FN, 8), sharded(DataType::F8E4M3FN, 2)]);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[2, 8][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] .
                let %1:f32[2, 2, 4][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}, {}]}] = reshape [shape=[2, 2, 4]] %0
                    %2:f32[2, 2, 4][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}, {}]}] = abs %1
                    %3:f32[2, 2][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = reduce [kind=max, axes=[2]] %2
                    %4:f32[] = constant [value=6.0]
                    %5:f32[2, 2] = broadcast [output_type=f32[2, 2], output_axes=[]] %4
                    %6:f64[2, 2][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = \
                        convert_element_type [data_type=f64] %3
                    %7:f64[2, 2] = convert_element_type [data_type=f64] %5
                    %8:f64[2, 2][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = div %6 %7
                    %9:f64[] = constant [value=-3.4028234663852886e38]
                    %10:f64[] = constant [value=3.4028234663852886e38]
                    %11:f64[2, 2][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = clamp %9 %8 %10
                    %12:f32[2, 2][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = \
                        convert_element_type [data_type=f32] %11
                    %13:f32[] = constant [value=0.001953125]
                    %14:f32[] = constant [value=448.0]
                    %15:f32[2, 2][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = clamp %13 %12 %14
                    %16:u32[2, 2][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = \
                        convert_element_type [data_type=u32, bitcast=true] %15
                    %17:f32[] = constant [value=inf]
                    %18:f32[2, 2] = broadcast [output_type=f32[2, 2], output_axes=[]] %17
                    %19:u32[2, 2] = convert_element_type [data_type=u32, bitcast=true] %18
                    %20:u32[2, 2][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = and %16 %19
                    %21:f32[2, 2][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = \
                        convert_element_type [data_type=f32, bitcast=true] %20
                    %22:f32[] = constant [value=0.015625]
                    %23:f32[2, 2] = broadcast [output_type=f32[2, 2], output_axes=[]] %22
                    %24:f32[] = constant [value=inf]
                    %25:f32[2, 2] = broadcast [output_type=f32[2, 2], output_axes=[]] %24
                    %26:f32[2, 2][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = clamp %23 %21 %25
                    %27:f32[] = constant [value=0.125]
                    %28:f32[2, 2] = broadcast [output_type=f32[2, 2], output_axes=[]] %27
                    %29:f32[2, 2][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = mul %26 %28
                    %30:f32[2, 2][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = div %15 %29
                    %31:f32[2, 2][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = round %30
                    %32:f32[2, 2][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = mul %31 %29
                    %33:f8e4m3fn[2, 2][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = \
                        convert_element_type [data_type=f8e4m3fn] %32
                    %34:f32[2, 2, 4][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}, {}]}] = broadcast [
                        output_type=f32[2, 2, 4][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}, {}]}],
                        output_axes=[0, 1],
                    ] %32
                    %35:f32[2, 8][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = reshape [shape=[2, 8]] %34
                    %36:f64[2, 8][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = \
                        convert_element_type [data_type=f64] %0
                    %37:f64[2, 8][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = \
                        convert_element_type [data_type=f64] %35
                    %38:f64[2, 8][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = div %36 %37
                    %39:f64[] = constant [value=-3.4028234663852886e38]
                    %40:f64[] = constant [value=3.4028234663852886e38]
                    %41:f64[2, 8][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = clamp %39 %38 %40
                    %42:f32[2, 8][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = \
                        convert_element_type [data_type=f32] %41
                    %43:f32[] = constant [value=-6.0]
                    %44:f32[] = constant [value=6.0]
                    %45:f32[2, 8][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = clamp %43 %42 %44
                    %46:u32[2, 8][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = \
                        convert_element_type [data_type=u32, bitcast=true] %45
                    %47:f32[] = constant [value=inf]
                    %48:f32[2, 8] = broadcast [output_type=f32[2, 8], output_axes=[]] %47
                    %49:u32[2, 8] = convert_element_type [data_type=u32, bitcast=true] %48
                    %50:u32[2, 8][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = and %46 %49
                    %51:f32[2, 8][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = \
                        convert_element_type [data_type=f32, bitcast=true] %50
                    %52:f32[] = constant [value=1.0]
                    %53:f32[2, 8] = broadcast [output_type=f32[2, 8], output_axes=[]] %52
                    %54:f32[] = constant [value=inf]
                    %55:f32[2, 8] = broadcast [output_type=f32[2, 8], output_axes=[]] %54
                    %56:f32[2, 8][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = clamp %53 %51 %55
                    %57:f32[] = constant [value=0.5]
                    %58:f32[2, 8] = broadcast [output_type=f32[2, 8], output_axes=[]] %57
                    %59:f32[2, 8][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = mul %56 %58
                    %60:f32[2, 8][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = div %45 %59
                    %61:f32[2, 8][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = round %60
                    %62:f32[2, 8][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = mul %61 %59
                    %63:f4e2m1fn[2, 8][sharding={mesh<['y'=2:explicit]>, [{'y'}, {}]}] = \
                        convert_element_type [data_type=f4e2m1fn] %62
                in (%63, %33)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_block_quantize_with_options() {
        // Blocks along the leading axis quantize like the transposed input with blocks along its last axis.
        let input = Array::matrix(
            4,
            4,
            vec![1.0f32, 2.0, 0.5, 0.25, 3.0, 6.0, 1.0, 1.5, 3.0, 0.5, 12.0, 2.0, 1.0, 1.0, 3.0, 6.0],
        )
        .unwrap();
        let BlockQuantizedValue { elements, scales, .. } = input
            .block_quantize_with_options(
                2,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                0,
                None,
                None,
            )
            .unwrap();
        let BlockQuantizedValue { elements: transposed_elements, scales: transposed_scales, .. } = input
            .transpose(vec![1, 0])
            .unwrap()
            .block_quantize(2, DataType::F4E2M1FN, DataType::F8E4M3FN)
            .unwrap();
        assert_eq!(scales.r#type().into_owned(), ArrayType::new_static(DataType::F8E4M3FN, [2, 4]));
        assert_eq!(elements, transposed_elements.transpose(vec![1, 0]).unwrap());
        assert_eq!(scales, transposed_scales.transpose(vec![1, 0]).unwrap());

        // Two block axes form tiles that share one scale. Every tile below is a scaled copy of `f4e2m1fn` grid points,
        // so quantization is exact and dequantization over both block axes reproduces the input.
        let BlockQuantizedValue { elements, scales, .. } = input
            .block_quantize_with_options(
                2,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                [0, 1],
                None,
                None,
            )
            .unwrap();
        assert_eq!(scales.r#type().into_owned(), ArrayType::new_static(DataType::F8E4M3FN, [2, 2]));
        assert_eq!(scales.to_f64s(), vec![1.0, 0.25, 0.5, 2.0]);
        assert_eq!(
            elements.to_f64s(),
            vec![1.0, 2.0, 2.0, 1.0, 3.0, 6.0, 4.0, 6.0, 6.0, 1.0, 6.0, 1.0, 2.0, 2.0, 1.5, 3.0],
        );
        assert_eq!(
            BlockQuantizedValue::new(elements.clone(), scales.clone()).block_dequantize([0, 1], DataType::F32),
            Ok(input),
        );
    }

    #[test]
    fn test_block_quantize_with_options_global_scale() {
        // A global scale divides the input before block scaling, so a scaled copy of the module example quantizes to
        // the same elements and scales, and the global scale restores the input after dequantization.
        let input = Array::vector(vec![12.0f32, 6.0, 2.0, 24.0, 2.0, 4.0, 1.0, 6.0]).unwrap();
        let global_scale = Array::scalar(4.0f32).unwrap();
        let quantized = input
            .block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                -1,
                Some(&global_scale),
                None,
            )
            .unwrap();
        assert_eq!(quantized.scales.to_f64s(), vec![1.0, 0.25]);
        assert_eq!(quantized.elements.to_f64s(), vec![3.0, 1.5, 0.5, 6.0, 2.0, 4.0, 1.0, 6.0]);
        assert_eq!(quantized.global_scale, Some(global_scale.clone()));
        assert_eq!(quantized.block_dequantize([0], DataType::F32), Ok(input));

        // Without the global scale, the block maximum `6000` exceeds `6 · 448` and saturates, while the global scale
        // brings it back into range.
        let input = Array::vector(vec![6000.0f32, 3000.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]).unwrap();
        let BlockQuantizedValue { elements, scales, .. } = input
            .block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                -1,
                Some(&global_scale),
                None,
            )
            .unwrap();
        assert_eq!(scales.to_f64s(), vec![256.0, 0.04296875]);
        assert_eq!(elements.to_f64s(), vec![6.0, 3.0, 0.0, 0.0, 6.0, 6.0, 6.0, 6.0]);
    }

    #[test]
    fn test_block_quantize_with_options_global_scale_array_ir() {
        // Concrete array IR values keep the supplied global scale in their representation, which dequantizes back to
        // the input.
        let input = ArrayIrValue::Array(Array::vector(vec![6.0f32, 3.0, 1.0, 12.0]).unwrap());
        let global_scale = ArrayIrValue::Array(Array::scalar(2.0f32).unwrap());
        let quantized = input
            .block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                -1,
                Some(&global_scale),
                None,
            )
            .unwrap();
        assert_eq!(quantized.global_scale, Some(global_scale.clone()));
        assert_eq!(quantized.block_dequantize([-1], DataType::F32), Ok(input));

        // The dynamic quantization branch must also retain the supplied scale. Selecting that field and removing
        // unused arithmetic exposes its exact connection to the input without depending on the numerical recipe.
        let extent = DimensionVariable::new("n", DimensionBounds::new(0, Some(9)).unwrap());
        let (output_type, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |(input, global_scale): (Tracer<_>, Tracer<_>)| {
                let quantized = input.block_quantize_with_options(
                    4,
                    DataType::F4E2M1FN,
                    DataType::F8E4M3FN,
                    BlockScaleRule::Standard,
                    1,
                    Some(&global_scale),
                    None,
                )?;
                Ok(quantized.global_scale.unwrap())
            },
            (
                ArrayIrType::Array(ArrayType::new(
                    DataType::F32,
                    Shape::new(vec![Dimension::Dynamic(extent), Dimension::Static(4)]),
                )),
                ArrayIrType::Array(ArrayType::scalar(DataType::F32)),
            ),
        )
        .unwrap();
        assert_eq!(output_type, ArrayIrType::Array(ArrayType::scalar(DataType::F32)));
        let program = program.into_simplified().unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[n, 4], %1:f32[] .
                in (%1)
            "}
            .trim_end(),
        );
        assert_eq!(
            program.interpret((
                ArrayIrValue::Array(Array::matrix(0, 4, Vec::<f32>::new()).unwrap()),
                global_scale.clone(),
            )),
            Ok(global_scale),
        );
    }

    #[test]
    fn test_block_quantize_with_options_grouped_global_scale() {
        // A grouped global scale divides every row by its own scale, so rows that are scaled copies of each other
        // quantize to the same elements and block scales, and dequantization restores each row with its scale.
        let input = Array::matrix(2, 4, vec![3.0f32, 1.5, 0.5, 6.0, 12.0, 6.0, 2.0, 24.0]).unwrap();
        let global_scale = Array::matrix(2, 1, vec![1.0f32, 4.0]).unwrap();
        let quantized = input
            .block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                -1,
                Some(&global_scale),
                None,
            )
            .unwrap();
        assert_eq!(quantized.scales.to_f64s(), vec![1.0, 1.0]);
        assert_eq!(quantized.elements.to_f64s(), vec![3.0, 1.5, 0.5, 6.0, 3.0, 1.5, 0.5, 6.0]);
        assert_eq!(quantized.global_scale, Some(global_scale.clone()));
        assert_eq!(quantized.block_dequantize([1], DataType::F32), Ok(input.clone()));

        // Concrete array IR values quantize like arrays.
        assert_eq!(
            ArrayIrValue::Array(input.clone()).block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                -1,
                Some(&ArrayIrValue::Array(global_scale.clone())),
                None,
            ),
            Ok(quantized.clone().map_parameters(ArrayIrValue::Array).unwrap()),
        );

        // With a dynamic number of rows, the scale of every row is broadcast along the columns at the runtime extents.
        let rows = DimensionVariable::new("rows", DimensionBounds::new(0, Some(9)).unwrap());
        let (_, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |(input, global_scale): (Tracer<_>, Tracer<_>)| {
                let BlockQuantizedValue { elements, scales, .. } = input.block_quantize_with_options(
                    4,
                    DataType::F4E2M1FN,
                    DataType::F8E4M3FN,
                    BlockScaleRule::Standard,
                    -1,
                    Some(&global_scale),
                    None,
                )?;
                Ok(vec![elements, scales])
            },
            (
                ArrayIrType::Array(ArrayType::new(
                    DataType::F32,
                    Shape::new(vec![Dimension::Dynamic(rows.clone()), Dimension::Static(4)]),
                )),
                ArrayIrType::Array(ArrayType::new(
                    DataType::F32,
                    Shape::new(vec![Dimension::Dynamic(rows), Dimension::Static(1)]),
                )),
            ),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[rows, 4], %1:f32[rows, 1] .
                let %2:dimension<4> = constant [value=4]
                    %3:dimension<rows ∈ [0, 9)> = dimension_size [axis=0] %0
                    %4:dimension<4> = constant [value=4]
                    %5:dimension<1> = constant [value=1]
                    %6:f32[rows, 4] = broadcast [output_axes=[0, 1]] %1 %3 %4
                    %7:f64[rows, 4] = convert_element_type [data_type=f64] %0
                    %8:f64[rows, 4] = convert_element_type [data_type=f64] %6
                    %9:f64[rows, 4] = div %7 %8
                    %10:f64[] = constant [value=-3.4028234663852886e38]
                    %11:f64[] = constant [value=3.4028234663852886e38]
                    %12:f64[rows, 4] = clamp %10 %9 %11
                    %13:f32[rows, 4] = convert_element_type [data_type=f32] %12
                    %14:f32[] = constant [value=-2688.0]
                    %15:f32[] = constant [value=2688.0]
                    %16:f32[rows, 4] = clamp %14 %13 %15
                    %17:f32[rows, 1, 4] = reshape [requires_runtime_assertion=false] %16 %3 %5 %2
                    %18:f32[rows, 1, 4] = abs %17
                    %19:f32[rows, 1] = reduce [kind=max, axes=[2]] %18
                    %20:f32[] = constant [value=6.0]
                    %21:dimension<1> = constant [value=1]
                    %22:f32[rows, 1] = broadcast [output_axes=[]] %20 %3 %21
                    %23:f64[rows, 1] = convert_element_type [data_type=f64] %19
                    %24:f64[rows, 1] = convert_element_type [data_type=f64] %22
                    %25:f64[rows, 1] = div %23 %24
                    %26:f64[] = constant [value=-3.4028234663852886e38]
                    %27:f64[] = constant [value=3.4028234663852886e38]
                    %28:f64[rows, 1] = clamp %26 %25 %27
                    %29:f32[rows, 1] = convert_element_type [data_type=f32] %28
                    %30:f32[] = constant [value=0.001953125]
                    %31:f32[] = constant [value=448.0]
                    %32:f32[rows, 1] = clamp %30 %29 %31
                    %33:u32[rows, 1] = convert_element_type [data_type=u32, bitcast=true] %32
                    %34:f32[] = constant [value=inf]
                    %35:dimension<1> = constant [value=1]
                    %36:f32[rows, 1] = broadcast [output_axes=[]] %34 %3 %35
                    %37:u32[rows, 1] = convert_element_type [data_type=u32, bitcast=true] %36
                    %38:u32[rows, 1] = and %33 %37
                    %39:f32[rows, 1] = convert_element_type [data_type=f32, bitcast=true] %38
                    %40:f32[] = constant [value=0.015625]
                    %41:dimension<1> = constant [value=1]
                    %42:f32[rows, 1] = broadcast [output_axes=[]] %40 %3 %41
                    %43:f32[] = constant [value=inf]
                    %44:dimension<1> = constant [value=1]
                    %45:f32[rows, 1] = broadcast [output_axes=[]] %43 %3 %44
                    %46:f32[rows, 1] = clamp %42 %39 %45
                    %47:f32[] = constant [value=0.125]
                    %48:dimension<1> = constant [value=1]
                    %49:f32[rows, 1] = broadcast [output_axes=[]] %47 %3 %48
                    %50:f32[rows, 1] = mul %46 %49
                    %51:f32[rows, 1] = div %32 %50
                    %52:f32[rows, 1] = round %51
                    %53:f32[rows, 1] = mul %52 %50
                    %54:f8e4m3fn[rows, 1] = convert_element_type [data_type=f8e4m3fn] %53
                    %55:f32[rows, 1, 4] = broadcast [output_axes=[0, 1]] %53 %3 %5 %2
                    %56:f32[rows, 4] = reshape [requires_runtime_assertion=false] %55 %3 %4
                    %57:f64[rows, 4] = convert_element_type [data_type=f64] %16
                    %58:f64[rows, 4] = convert_element_type [data_type=f64] %56
                    %59:f64[rows, 4] = div %57 %58
                    %60:f64[] = constant [value=-3.4028234663852886e38]
                    %61:f64[] = constant [value=3.4028234663852886e38]
                    %62:f64[rows, 4] = clamp %60 %59 %61
                    %63:f32[rows, 4] = convert_element_type [data_type=f32] %62
                    %64:f32[] = constant [value=-6.0]
                    %65:f32[] = constant [value=6.0]
                    %66:f32[rows, 4] = clamp %64 %63 %65
                    %67:u32[rows, 4] = convert_element_type [data_type=u32, bitcast=true] %66
                    %68:f32[] = constant [value=inf]
                    %69:dimension<4> = constant [value=4]
                    %70:f32[rows, 4] = broadcast [output_axes=[]] %68 %3 %69
                    %71:u32[rows, 4] = convert_element_type [data_type=u32, bitcast=true] %70
                    %72:u32[rows, 4] = and %67 %71
                    %73:f32[rows, 4] = convert_element_type [data_type=f32, bitcast=true] %72
                    %74:f32[] = constant [value=1.0]
                    %75:dimension<4> = constant [value=4]
                    %76:f32[rows, 4] = broadcast [output_axes=[]] %74 %3 %75
                    %77:f32[] = constant [value=inf]
                    %78:dimension<4> = constant [value=4]
                    %79:f32[rows, 4] = broadcast [output_axes=[]] %77 %3 %78
                    %80:f32[rows, 4] = clamp %76 %73 %79
                    %81:f32[] = constant [value=0.5]
                    %82:dimension<4> = constant [value=4]
                    %83:f32[rows, 4] = broadcast [output_axes=[]] %81 %3 %82
                    %84:f32[rows, 4] = mul %80 %83
                    %85:f32[rows, 4] = div %66 %84
                    %86:f32[rows, 4] = round %85
                    %87:f32[rows, 4] = mul %86 %84
                    %88:f4e2m1fn[rows, 4] = convert_element_type [data_type=f4e2m1fn] %87
                in (%88, %54)
            "}
            .trim_end(),
        );
        assert_eq!(
            program.interpret((ArrayIrValue::Array(input), ArrayIrValue::Array(global_scale))),
            Ok(vec![ArrayIrValue::Array(quantized.elements), ArrayIrValue::Array(quantized.scales)]),
        );
    }

    #[test]
    fn test_block_quantize_with_options_packed_nvfp4() {
        let quantize = |input: &Array, axis: usize, noise: Option<&Array>| {
            input
                .block_quantize_with_options(
                    16,
                    DataType::F4E2M1FN,
                    DataType::F8E4M3FN,
                    BlockScaleRule::Standard,
                    [axis],
                    None,
                    noise,
                )
                .unwrap()
                .elements
        };

        // A unit scale puts both signs of every midpoint on the E2M1 grid boundaries. The first element of
        // each pair occupies the low nibble, including the negative zero produced by nearest-even rounding.
        let input = Array::vector(vec![
            -0.25f32, 0.25, -0.75, 0.75, -1.25, 1.25, -1.75, 1.75, -2.5, 2.5, -3.5, 3.5, -5.0, 5.0, -6.0, 6.0,
        ])
        .unwrap()
        .reshape([1, 1, 16])
        .unwrap();
        let pack =
            |noise| quantize(&input, 2, noise).reshape([8, 2]).unwrap().bitcast_element_type(DataType::U8).unwrap();
        assert_eq!(pack(None), Array::vector(vec![0x08u8, 0x2a, 0x2a, 0x4c, 0x4c, 0x6e, 0x6e, 0x7f]).unwrap());

        // Zero noise rounds down, including for negative values. The final positive value must saturate.
        let mut noise = vec![0.0f32; 16];
        noise[15] = 1.0 - f32::EPSILON / 2.0;
        let noise = Array::vector(noise).unwrap().reshape([1, 1, 16]).unwrap();
        assert_eq!(pack(Some(&noise)), Array::vector(vec![0x09u8, 0x1a, 0x2b, 0x3c, 0x4d, 0x5e, 0x6f, 0x7f]).unwrap());

        // The noise alone can place neighboring columns on different devices. Each device can still quantize
        // its entire column without combining the two columns into bytes.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let columns = Sharding::new(
            mesh,
            vec![ShardingDimension::replicated(), ShardingDimension::replicated(), ShardingDimension::sharded(["x"])],
        )
        .unwrap();
        let input = Array::vector(vec![6.0f32; 32]).unwrap().reshape([1, 16, 2]).unwrap();
        let noise_type = input.r#type().into_owned().with_sharding(columns.clone()).unwrap();
        let noise = Array::from_elements(noise_type, &[0.0f32; 32]).unwrap();
        assert_eq!(quantize(&input, 1, Some(&noise)).r#type().sharding(), Some(&columns));
    }

    #[test]
    fn test_block_quantize_with_options_stochastic_rounding() {
        // The block scale is `1`, so the quotients equal the inputs. `6` is on the grid, `1.3` lies between `1.0` and
        // `1.5` (spacing `0.5`), and `0.2` lies below the smallest normal value `1.0`, where the spacing stays `0.5`.
        // Each value rounds up exactly when its noise reaches its distance from the grid value below it.
        let input = Array::vector(vec![6.0f32, 1.3, -1.3, 0.2]).unwrap();
        let noise = Array::vector(vec![0.0f32, 0.3, 0.3, 0.7]).unwrap();
        let BlockQuantizedValue { elements, scales, .. } = input
            .block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                -1,
                None,
                Some(&noise),
            )
            .unwrap();
        assert_eq!(scales.to_f64s(), vec![1.0]);
        assert_eq!(elements.to_f64s(), vec![6.0, 1.0, -1.5, 0.5]);

        // Adding noise just below one to the largest grid value rounds up to the next integer at `f32`, so the result
        // saturates at the largest element magnitude rather than overflowing to NaN (`f8e4m3fn`) or infinity
        // (`f8e5m2`). The scales are `1`, and the quotients `448 / 32 = 14` and `57344 / 8192 = 7` are integers.
        let noise = Array::vector(vec![1.0f32 - f32::EPSILON / 2.0, 0.0, 0.0, 0.0]).unwrap();
        let input = Array::vector(vec![448.0f32, 0.0, 0.0, 0.0]).unwrap();
        let BlockQuantizedValue { elements, scales, .. } = input
            .block_quantize_with_options(
                4,
                DataType::F8E4M3FN,
                DataType::F8E8M0FNU,
                BlockScaleRule::Standard,
                -1,
                None,
                Some(&noise),
            )
            .unwrap();
        assert_eq!(scales.to_f64s(), vec![1.0]);
        assert_eq!(elements.to_f64s(), vec![448.0, 0.0, 0.0, 0.0]);
        let input = Array::vector(vec![57344.0f32, 0.0, 0.0, 0.0]).unwrap();
        let BlockQuantizedValue { elements, scales, .. } = input
            .block_quantize_with_options(
                4,
                DataType::F8E5M2,
                DataType::F8E8M0FNU,
                BlockScaleRule::Standard,
                -1,
                None,
                Some(&noise),
            )
            .unwrap();
        assert_eq!(scales.to_f64s(), vec![1.0]);
        assert_eq!(elements.to_f64s(), vec![57344.0, 0.0, 0.0, 0.0]);

        // Stratified noise over ten rows makes the column sums of the rounded values exactly ten times the inputs,
        // which shows that rounding is unbiased at both `f64` and `f32`. Zero never rounds away from zero.
        let input = Array::from_elements::<f64>(
            ArrayType::new_static(DataType::F64, [10, 8]),
            &(0..10).flat_map(|_| [6.0, 1.3, -1.3, 0.2, 0.0, -6.0, 2.5, 0.75]).collect::<Vec<_>>(),
        )
        .unwrap();
        let noise = Array::from_elements::<f64>(
            ArrayType::new_static(DataType::F64, [10, 8]),
            &(0..10).flat_map(|row| [(row as f64 + 0.5) / 10.0; 8]).collect::<Vec<_>>(),
        )
        .unwrap();
        let BlockQuantizedValue { elements, scales, .. } = input
            .block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                -1,
                None,
                Some(&noise),
            )
            .unwrap();
        assert_eq!(scales.to_f64s(), vec![1.0; 20]);
        assert_eq!(
            elements
                .convert_element_type(DataType::F64)
                .unwrap()
                .reduce(&[0], ReductionKind::Sum)
                .unwrap()
                .to_f64s(),
            vec![60.0, 13.0, -13.0, 2.0, 0.0, -60.0, 25.0, 7.5],
        );
        let BlockQuantizedValue { elements, scales, .. } = input
            .convert_element_type(DataType::F32)
            .unwrap()
            .block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                -1,
                None,
                Some(&noise.convert_element_type(DataType::F32).unwrap()),
            )
            .unwrap();
        assert_eq!(scales.to_f64s(), vec![1.0; 20]);
        assert_eq!(
            elements
                .convert_element_type(DataType::F64)
                .unwrap()
                .reduce(&[0], ReductionKind::Sum)
                .unwrap()
                .to_f64s(),
            vec![60.0, 13.0, -13.0, 2.0, 0.0, -60.0, 25.0, 7.5],
        );
    }

    #[test]
    fn test_block_quantize_with_options_scale_rules() {
        // The standard power of two scale of the first block is `1`, which clips its maximum `480` to the largest
        // finite element `448`, while the round up scale `2` covers it, so only that rule reproduces the block. The
        // maximum of the second block does not exceed `448` times its standard scale, so both rules agree on it, and
        // a block of zeros keeps the smallest scale under both rules.
        let input =
            Array::vector(vec![480.0f32, 2.0, 104.0, -448.0, 448.0, 3.0, 1.5, 0.75, 0.0, 0.0, 0.0, 0.0]).unwrap();
        let BlockQuantizedValue { elements, scales, .. } = input
            .block_quantize_with_options(
                4,
                DataType::F8E4M3FN,
                DataType::F8E8M0FNU,
                BlockScaleRule::Standard,
                -1,
                None,
                None,
            )
            .unwrap();
        assert_eq!(scales.to_f64s(), vec![1.0, 1.0, (-126.0f64).exp2()]);
        assert_eq!(elements.to_f64s(), vec![448.0, 2.0, 104.0, -448.0, 448.0, 3.0, 1.5, 0.75, 0.0, 0.0, 0.0, 0.0],);
        let quantized = input
            .block_quantize_with_options(
                4,
                DataType::F8E4M3FN,
                DataType::F8E8M0FNU,
                BlockScaleRule::RoundUp,
                -1,
                None,
                None,
            )
            .unwrap();
        assert_eq!(quantized.scales.r#type().into_owned(), ArrayType::new_static(DataType::F8E8M0FNU, [3]));
        assert_eq!(quantized.scales.to_f64s(), vec![2.0, 1.0, (-126.0f64).exp2()]);
        assert_eq!(
            quantized.elements.to_f64s(),
            vec![240.0, 1.0, 52.0, -224.0, 448.0, 3.0, 1.5, 0.75, 0.0, 0.0, 0.0, 0.0],
        );
        assert_eq!(quantized.block_dequantize([-1], DataType::F32), Ok(input));

        // The standard `NVFP4` scale of the first block maps its maximum `4` to the element `6`, which leaves every
        // other value off the element grid, while the four-over-six rule maps it to the element `4` and reproduces the
        // block. The second block is exact only with its standard scale, and the third block is exact with both scales,
        // so both keep the standard scale, which the rule replaces only for a strictly smaller error. With the global
        // scale `6 · (1 / 1536)` of the vector, every block scale is `256`.
        let input = Array::vector(vec![4.0f32, 3.0, 2.0, 1.0, 6.0, 3.0, 1.5, 0.5, 6.0, 3.0, 0.0, 0.0]).unwrap();
        let BlockQuantizedValue { elements, scales, .. } =
            input.block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN).unwrap();
        assert_eq!(scales.to_f64s(), vec![0.6875, 1.0, 1.0]);
        assert_eq!(elements.to_f64s(), vec![6.0, 4.0, 3.0, 1.5, 6.0, 3.0, 1.5, 0.5, 6.0, 3.0, 0.0, 0.0]);
        let quantized = input
            .block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice),
                -1,
                None,
                None,
            )
            .unwrap();
        assert_eq!(quantized.scales.to_f64s(), vec![256.0, 256.0, 256.0]);
        assert_eq!(quantized.elements.to_f64s(), vec![4.0, 3.0, 2.0, 1.0, 6.0, 3.0, 1.5, 0.5, 6.0, 3.0, 0.0, 0.0]);
        assert_eq!(quantized.block_dequantize([-1], DataType::F32), Ok(input.clone()));

        // The rule chooses its scales with rounding to the nearest element, so rounding noise only changes the
        // elements of the chosen scales. Zero noise rounds every quotient down, which leaves exact blocks unchanged.
        let noise = Array::vector(vec![0.0f32; 12]).unwrap();
        assert_eq!(
            input.block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice),
                -1,
                None,
                Some(&noise),
            ),
            Ok(quantized),
        );
    }

    #[test]
    fn test_block_quantize_with_options_scale_rules_codec_parity() {
        // The four-over-six rule matches the `NVFP4` checkpoint codec of the reference kernels byte for byte, with the
        // global scale `amax · (1 / 1536)` of every row. The first block ties with adjacent pairs but favors four with
        // a left fold. The next row favors four with adjacent pairs but ties with a left fold. The first row also has
        // a subnormal scale. The third row changes if its values are multiplied by `encoder / scale` rather than
        // `1 / (scale · decoder)`, and the fourth row has a zero global scale. In the remaining rows, an encoder
        // derived from the rounded global scale (e.g., `1 / (1456 · (1 / 1536))` rather than `1536 / 1456`)
        // changes an element, or in the sixth row the scale of the second block.
        let mut values = [0f32; 224];
        values[..8].copy_from_slice(&[8.0, 5.0, 6.0, 7.0, 1.0, 2.0, 5.0, 3.0]);
        values[16] = -0.000_1;
        values[32..40].copy_from_slice(&[10.0, 2.0, 2.0, 5.0, 6.0, 1.0, 8.0, 1.0]);
        values[64..69].copy_from_slice(&[3.25, 0.40625, 1.125, 1.125, 1.125]);
        [(128, -1456.0), (133, 182.0), (140, 912.0)]
            .into_iter()
            .for_each(|(index, value)| values[index] = value);
        [(165, -14336.0), (179, -592.0), (181, -8512.0)]
            .into_iter()
            .for_each(|(index, value)| values[index] = value);
        [(215, -1792.0), (219, 10240.0), (220, -1280.0)]
            .into_iter()
            .for_each(|(index, value)| values[index] = value);
        let global_scales = values
            .as_chunks::<32>()
            .0
            .iter()
            .map(|row| row.iter().copied().map(f32::abs).fold(0.0, f32::max) * (1.0f32 / 1536.0))
            .collect::<Vec<_>>();
        let input = Array::from_elements(ArrayType::new_static(DataType::F32, [7, 32]), &values).unwrap();
        let quantized = input
            .block_quantize_with_options(
                16,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice),
                -1,
                None,
                None,
            )
            .unwrap();
        assert_eq!(
            quantized.global_scale,
            Some(Array::from_elements(ArrayType::new_static(DataType::F32, [7, 1]), &global_scales).unwrap()),
        );
        assert_eq!(quantized.scales.logical_bytes(), vec![120, 2, 124, 0, 120, 0, 0, 0, 120, 0, 120, 118, 0, 120],);
        let mut codes = vec![0u8; 224];
        codes[..8].copy_from_slice(&[7, 6, 6, 7, 2, 3, 6, 4]);
        codes[16] = 14;
        codes[32..40].copy_from_slice(&[6, 2, 2, 4, 4, 1, 5, 1]);
        codes[64..69].copy_from_slice(&[7, 1, 4, 4, 4]);
        [(128, 15), (133, 2), (140, 6)].into_iter().for_each(|(index, code)| codes[index] = code);
        [(165, 15), (179, 9), (181, 14)].into_iter().for_each(|(index, code)| codes[index] = code);
        [(215, 10), (219, 7), (220, 10)].into_iter().for_each(|(index, code)| codes[index] = code);
        assert_eq!(quantized.elements.logical_bytes(), codes);
    }

    #[test]
    fn test_block_quantize_with_options_nvfp4_six() {
        // Targeting six requires no pairwise error reduction, so a block of three elements is valid. The first
        // block gets scale 176 even though targeting four would reconstruct every value exactly.
        let input = Array::vector(vec![4f32, 3.0, -1.0, 6.0, -0.0, 0.0]).unwrap();
        let quantized = input
            .block_quantize_with_options(
                3,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Nvfp4 {
                    global_scaling: Nvfp4GlobalScaling::PerSlice,
                    scale_selection: Nvfp4ScaleSelection::Six,
                },
                -1,
                None,
                None,
            )
            .unwrap();

        assert_eq!(quantized.global_scale, Some(Array::vector(vec![1f32 / 256.0]).unwrap()));
        assert_eq!(quantized.scales.logical_bytes(), [0x73, 0x78]);
        assert_eq!(quantized.elements.logical_bytes(), [7, 6, 11, 7, 8, 0]);
    }

    #[test]
    fn test_block_quantize_with_options_nvfp4_per_group() {
        // The first expert's maximum lies outside this tile. Its first block chooses four and the tie in its second
        // block keeps six. For the second expert, using the reciprocal of the rounded global scale would encode `6.625`
        // as `1` instead of `0.5`. The last expert's negative zero maximum must produce a positive zero scale.
        let mut values = [0f32; 24];
        values[..8].copy_from_slice(&[4.0, 2.0, 1.0, -0.0, 6.0, 3.0, 0.0, 0.0]);
        values[8..10].copy_from_slice(&[53.0, 6.625]);
        values[12] = -53.0;
        let weights = Array::from_elements(ArrayType::new_static(DataType::F32, [3, 2, 4]), &values).unwrap();
        let group_type = ArrayType::new_static(DataType::F32, [3, 1, 1]);
        let maxima = Array::from_elements(group_type.clone(), &[2688f32, 53.0, -0.0]).unwrap();
        let global_scale = Some(Array::from_elements(group_type, &[1f32, 53.0 / 2688.0, 0.0]).unwrap());
        for (scale_selection, scale, [first, second, third]) in
            [(Nvfp4ScaleSelection::Six, 0x33, [7, 5, 3]), (Nvfp4ScaleSelection::FourOverSix, 0x38, [6, 4, 2])]
        {
            let quantized = weights
                .block_quantize_with_options(
                    4,
                    DataType::F4E2M1FN,
                    DataType::F8E4M3FN,
                    BlockScaleRule::Nvfp4 { global_scaling: Nvfp4GlobalScaling::PerGroup, scale_selection },
                    -1,
                    Some(&maxima),
                    None,
                )
                .unwrap();

            assert_eq!(quantized.global_scale, global_scale);
            assert_eq!(quantized.scales.logical_bytes(), [scale, 0x38, 0x7e, 0x7e, 0, 0]);
            assert_eq!(
                quantized.elements.logical_bytes(),
                [first, second, third, 8, 7, 5, 0, 0, 7, 1, 0, 0, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            );
        }
    }

    #[test]
    fn test_block_quantize_with_options_scale_rules_dynamic_extents() {
        // The four-over-six rule compares the reconstruction errors of both scales of every block at the runtime
        // extents, and the program agrees with the eager composition.
        let rows = DimensionVariable::new("rows", DimensionBounds::new(0, Some(9)).unwrap());
        let (_, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |input: Tracer<_>| {
                let BlockQuantizedValue { elements, scales, .. } = input.block_quantize_with_options(
                    4,
                    DataType::F4E2M1FN,
                    DataType::F8E4M3FN,
                    BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice),
                    -1,
                    None,
                    None,
                )?;
                Ok(vec![elements, scales])
            },
            ArrayIrType::Array(ArrayType::new(
                DataType::F32,
                Shape::new(vec![Dimension::Dynamic(rows), Dimension::Static(4)]),
            )),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[rows, 4] .
                let %1:dimension<4> = constant [value=4]
                    %2:dimension<rows ∈ [0, 9)> = dimension_size [axis=0] %0
                    %3:dimension<4> = constant [value=4]
                    %4:dimension<1> = constant [value=1]
                    %5:f32[rows, 1, 4] = reshape [requires_runtime_assertion=false] %0 %2 %4 %1
                    %6:f32[rows, 1, 4] = abs %5
                    %7:f32[rows, 1] = reduce [kind=max, axes=[2]] %6
                    %8:dimension<1> = constant [value=1]
                    %9:f32[rows] = reduce [kind=max, axes=[1]] %7
                    %10:f32[rows, 1] = reshape [requires_runtime_assertion=false] %9 %2 %8
                    %11:f32[] = constant [value=0.0006510417]
                    %12:dimension<1> = constant [value=1]
                    %13:f32[rows, 1] = broadcast [output_axes=[]] %11 %2 %12
                    %14:f32[rows, 1] = mul %10 %13
                    %15:f64[rows, 1] = convert_element_type [data_type=f64] %10
                    %16:f64[] = constant [value=1536.0]
                    %17:dimension<1> = constant [value=1]
                    %18:f64[rows, 1] = broadcast [output_axes=[]] %16 %2 %17
                    %19:f64[rows, 1] = div %18 %15
                    %20:f64[] = constant [value=0.0]
                    %21:f64[] = constant [value=3.4028234663852886e38]
                    %22:f64[rows, 1] = clamp %20 %19 %21
                    %23:f32[rows, 1] = convert_element_type [data_type=f32] %22
                    %24:f32[rows, 1] = abs %23
                    %25:f64[rows, 1] = convert_element_type [data_type=f64] %24
                    %26:f64[] = constant [value=1.0]
                    %27:dimension<1> = constant [value=1]
                    %28:f64[rows, 1] = broadcast [output_axes=[]] %26 %2 %27
                    %29:f64[rows, 1] = div %28 %25
                    %30:f64[] = constant [value=0.0]
                    %31:f64[] = constant [value=3.4028234663852886e38]
                    %32:f64[rows, 1] = clamp %30 %29 %31
                    %33:f32[rows, 1] = convert_element_type [data_type=f32] %32
                    %34:f32[rows, 1, 4] = broadcast [output_axes=[0, 1]] %14 %2 %4 %1
                    %35:f32[rows, 4] = reshape [requires_runtime_assertion=false] %34 %2 %3
                    %36:f32[rows, 4] = abs %0
                    %37:f32[] = constant [value=0.16666667]
                    %38:dimension<1> = constant [value=1]
                    %39:f32[rows, 1] = broadcast [output_axes=[]] %37 %2 %38
                    %40:f32[rows, 1] = mul %23 %39
                    %41:f32[rows, 1] = mul %7 %40
                    %42:f32[] = constant [value=0.0]
                    %43:f32[] = constant [value=448.0]
                    %44:f32[rows, 1] = clamp %42 %41 %43
                    %45:u32[rows, 1] = convert_element_type [data_type=u32, bitcast=true] %44
                    %46:f32[] = constant [value=inf]
                    %47:dimension<1> = constant [value=1]
                    %48:f32[rows, 1] = broadcast [output_axes=[]] %46 %2 %47
                    %49:u32[rows, 1] = convert_element_type [data_type=u32, bitcast=true] %48
                    %50:u32[rows, 1] = and %45 %49
                    %51:f32[rows, 1] = convert_element_type [data_type=f32, bitcast=true] %50
                    %52:f32[] = constant [value=0.015625]
                    %53:dimension<1> = constant [value=1]
                    %54:f32[rows, 1] = broadcast [output_axes=[]] %52 %2 %53
                    %55:f32[] = constant [value=inf]
                    %56:dimension<1> = constant [value=1]
                    %57:f32[rows, 1] = broadcast [output_axes=[]] %55 %2 %56
                    %58:f32[rows, 1] = clamp %54 %51 %57
                    %59:f32[] = constant [value=0.125]
                    %60:dimension<1> = constant [value=1]
                    %61:f32[rows, 1] = broadcast [output_axes=[]] %59 %2 %60
                    %62:f32[rows, 1] = mul %58 %61
                    %63:f32[rows, 1] = div %44 %62
                    %64:f32[rows, 1] = round %63
                    %65:f32[rows, 1] = mul %64 %62
                    %66:f32[rows, 1] = mul %65 %33
                    %67:f64[rows, 1] = convert_element_type [data_type=f64] %66
                    %68:f64[] = constant [value=1.0]
                    %69:dimension<1> = constant [value=1]
                    %70:f64[rows, 1] = broadcast [output_axes=[]] %68 %2 %69
                    %71:f64[rows, 1] = div %70 %67
                    %72:f64[] = constant [value=0.0]
                    %73:f64[] = constant [value=3.4028234663852886e38]
                    %74:f64[rows, 1] = clamp %72 %71 %73
                    %75:f32[rows, 1] = convert_element_type [data_type=f32] %74
                    %76:f32[rows, 1, 4] = broadcast [output_axes=[0, 1]] %75 %2 %4 %1
                    %77:f32[rows, 4] = reshape [requires_runtime_assertion=false] %76 %2 %3
                    %78:f32[rows, 4] = mul %0 %77
                    %79:f32[] = constant [value=-6.0]
                    %80:f32[] = constant [value=6.0]
                    %81:f32[rows, 4] = clamp %79 %78 %80
                    %82:u32[rows, 4] = convert_element_type [data_type=u32, bitcast=true] %81
                    %83:f32[] = constant [value=inf]
                    %84:dimension<4> = constant [value=4]
                    %85:f32[rows, 4] = broadcast [output_axes=[]] %83 %2 %84
                    %86:u32[rows, 4] = convert_element_type [data_type=u32, bitcast=true] %85
                    %87:u32[rows, 4] = and %82 %86
                    %88:f32[rows, 4] = convert_element_type [data_type=f32, bitcast=true] %87
                    %89:f32[] = constant [value=1.0]
                    %90:dimension<4> = constant [value=4]
                    %91:f32[rows, 4] = broadcast [output_axes=[]] %89 %2 %90
                    %92:f32[] = constant [value=inf]
                    %93:dimension<4> = constant [value=4]
                    %94:f32[rows, 4] = broadcast [output_axes=[]] %92 %2 %93
                    %95:f32[rows, 4] = clamp %91 %88 %94
                    %96:f32[] = constant [value=0.5]
                    %97:dimension<4> = constant [value=4]
                    %98:f32[rows, 4] = broadcast [output_axes=[]] %96 %2 %97
                    %99:f32[rows, 4] = mul %95 %98
                    %100:f32[rows, 4] = div %81 %99
                    %101:f32[rows, 4] = round %100
                    %102:f32[rows, 4] = mul %101 %99
                    %103:f32[rows, 1, 4] = broadcast [output_axes=[0, 1]] %65 %2 %4 %1
                    %104:f32[rows, 4] = reshape [requires_runtime_assertion=false] %103 %2 %3
                    %105:f32[rows, 4] = mul %102 %104
                    %106:f32[rows, 4] = mul %105 %35
                    %107:f32[rows, 4] = abs %106
                    %108:f32[rows, 4] = sub %107 %36
                    %109:f32[rows, 1, 4] = reshape [requires_runtime_assertion=false] %108 %2 %4 %1
                    %110:dimension<2> = constant [value=2]
                    %111:dimension<2> = constant [value=2]
                    %112:f32[rows, 1, 2, 2] = reshape [requires_runtime_assertion=false] %109 %2 %4 %110 %111
                    %113:f32[rows, 1, 2, 2] = abs %112
                    %114:f32[rows, 1, 2] = reduce [kind=sum, axes=[3]] %113
                    %115:f32[rows, 1, 2] = abs %114
                    %116:f32[rows, 1] = reduce [kind=sum, axes=[2]] %115
                    %117:f32[] = constant [value=0.25]
                    %118:dimension<1> = constant [value=1]
                    %119:f32[rows, 1] = broadcast [output_axes=[]] %117 %2 %118
                    %120:f32[rows, 1] = mul %23 %119
                    %121:f32[rows, 1] = mul %7 %120
                    %122:f32[] = constant [value=0.0]
                    %123:f32[] = constant [value=448.0]
                    %124:f32[rows, 1] = clamp %122 %121 %123
                    %125:u32[rows, 1] = convert_element_type [data_type=u32, bitcast=true] %124
                    %126:f32[] = constant [value=inf]
                    %127:dimension<1> = constant [value=1]
                    %128:f32[rows, 1] = broadcast [output_axes=[]] %126 %2 %127
                    %129:u32[rows, 1] = convert_element_type [data_type=u32, bitcast=true] %128
                    %130:u32[rows, 1] = and %125 %129
                    %131:f32[rows, 1] = convert_element_type [data_type=f32, bitcast=true] %130
                    %132:f32[] = constant [value=0.015625]
                    %133:dimension<1> = constant [value=1]
                    %134:f32[rows, 1] = broadcast [output_axes=[]] %132 %2 %133
                    %135:f32[] = constant [value=inf]
                    %136:dimension<1> = constant [value=1]
                    %137:f32[rows, 1] = broadcast [output_axes=[]] %135 %2 %136
                    %138:f32[rows, 1] = clamp %134 %131 %137
                    %139:f32[] = constant [value=0.125]
                    %140:dimension<1> = constant [value=1]
                    %141:f32[rows, 1] = broadcast [output_axes=[]] %139 %2 %140
                    %142:f32[rows, 1] = mul %138 %141
                    %143:f32[rows, 1] = div %124 %142
                    %144:f32[rows, 1] = round %143
                    %145:f32[rows, 1] = mul %144 %142
                    %146:f32[rows, 1] = mul %145 %33
                    %147:f64[rows, 1] = convert_element_type [data_type=f64] %146
                    %148:f64[] = constant [value=1.0]
                    %149:dimension<1> = constant [value=1]
                    %150:f64[rows, 1] = broadcast [output_axes=[]] %148 %2 %149
                    %151:f64[rows, 1] = div %150 %147
                    %152:f64[] = constant [value=0.0]
                    %153:f64[] = constant [value=3.4028234663852886e38]
                    %154:f64[rows, 1] = clamp %152 %151 %153
                    %155:f32[rows, 1] = convert_element_type [data_type=f32] %154
                    %156:f32[rows, 1, 4] = broadcast [output_axes=[0, 1]] %155 %2 %4 %1
                    %157:f32[rows, 4] = reshape [requires_runtime_assertion=false] %156 %2 %3
                    %158:f32[rows, 4] = mul %0 %157
                    %159:f32[] = constant [value=-6.0]
                    %160:f32[] = constant [value=6.0]
                    %161:f32[rows, 4] = clamp %159 %158 %160
                    %162:u32[rows, 4] = convert_element_type [data_type=u32, bitcast=true] %161
                    %163:f32[] = constant [value=inf]
                    %164:dimension<4> = constant [value=4]
                    %165:f32[rows, 4] = broadcast [output_axes=[]] %163 %2 %164
                    %166:u32[rows, 4] = convert_element_type [data_type=u32, bitcast=true] %165
                    %167:u32[rows, 4] = and %162 %166
                    %168:f32[rows, 4] = convert_element_type [data_type=f32, bitcast=true] %167
                    %169:f32[] = constant [value=1.0]
                    %170:dimension<4> = constant [value=4]
                    %171:f32[rows, 4] = broadcast [output_axes=[]] %169 %2 %170
                    %172:f32[] = constant [value=inf]
                    %173:dimension<4> = constant [value=4]
                    %174:f32[rows, 4] = broadcast [output_axes=[]] %172 %2 %173
                    %175:f32[rows, 4] = clamp %171 %168 %174
                    %176:f32[] = constant [value=0.5]
                    %177:dimension<4> = constant [value=4]
                    %178:f32[rows, 4] = broadcast [output_axes=[]] %176 %2 %177
                    %179:f32[rows, 4] = mul %175 %178
                    %180:f32[rows, 4] = div %161 %179
                    %181:f32[rows, 4] = round %180
                    %182:f32[rows, 4] = mul %181 %179
                    %183:f32[rows, 1, 4] = broadcast [output_axes=[0, 1]] %145 %2 %4 %1
                    %184:f32[rows, 4] = reshape [requires_runtime_assertion=false] %183 %2 %3
                    %185:f32[rows, 4] = mul %182 %184
                    %186:f32[rows, 4] = mul %185 %35
                    %187:f32[rows, 4] = abs %186
                    %188:f32[rows, 4] = sub %187 %36
                    %189:f32[rows, 1, 4] = reshape [requires_runtime_assertion=false] %188 %2 %4 %1
                    %190:dimension<2> = constant [value=2]
                    %191:dimension<2> = constant [value=2]
                    %192:f32[rows, 1, 2, 2] = reshape [requires_runtime_assertion=false] %189 %2 %4 %190 %191
                    %193:f32[rows, 1, 2, 2] = abs %192
                    %194:f32[rows, 1, 2] = reduce [kind=sum, axes=[3]] %193
                    %195:f32[rows, 1, 2] = abs %194
                    %196:f32[rows, 1] = reduce [kind=sum, axes=[2]] %195
                    %197:bool[rows, 1] = compare [direction=LessThan] %196 %116
                    %198:f32[rows, 1] = select %197 %145 %65
                    %199:f32[rows, 1] = select %197 %155 %75
                    %200:f8e4m3fn[rows, 1] = convert_element_type [data_type=f8e4m3fn] %198
                    %201:f32[rows, 1, 4] = broadcast [output_axes=[0, 1]] %199 %2 %4 %1
                    %202:f32[rows, 4] = reshape [requires_runtime_assertion=false] %201 %2 %3
                    %203:f32[rows, 4] = mul %0 %202
                    %204:f32[] = constant [value=-6.0]
                    %205:f32[] = constant [value=6.0]
                    %206:f32[rows, 4] = clamp %204 %203 %205
                    %207:u32[rows, 4] = convert_element_type [data_type=u32, bitcast=true] %206
                    %208:f32[] = constant [value=inf]
                    %209:dimension<4> = constant [value=4]
                    %210:f32[rows, 4] = broadcast [output_axes=[]] %208 %2 %209
                    %211:u32[rows, 4] = convert_element_type [data_type=u32, bitcast=true] %210
                    %212:u32[rows, 4] = and %207 %211
                    %213:f32[rows, 4] = convert_element_type [data_type=f32, bitcast=true] %212
                    %214:f32[] = constant [value=1.0]
                    %215:dimension<4> = constant [value=4]
                    %216:f32[rows, 4] = broadcast [output_axes=[]] %214 %2 %215
                    %217:f32[] = constant [value=inf]
                    %218:dimension<4> = constant [value=4]
                    %219:f32[rows, 4] = broadcast [output_axes=[]] %217 %2 %218
                    %220:f32[rows, 4] = clamp %216 %213 %219
                    %221:f32[] = constant [value=0.5]
                    %222:dimension<4> = constant [value=4]
                    %223:f32[rows, 4] = broadcast [output_axes=[]] %221 %2 %222
                    %224:f32[rows, 4] = mul %220 %223
                    %225:f32[rows, 4] = div %206 %224
                    %226:f32[rows, 4] = round %225
                    %227:f32[rows, 4] = mul %226 %224
                    %228:f4e2m1fn[rows, 4] = convert_element_type [data_type=f4e2m1fn] %227
                in (%228, %200)
            "}
            .trim_end(),
        );
        let input = Array::matrix(3, 4, vec![4.0f32, 3.0, 2.0, 1.0, 6.0, 3.0, 1.5, 0.5, 6.0, 3.0, 0.0, 0.0]).unwrap();
        let BlockQuantizedValue { elements, scales, .. } = input
            .block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice),
                -1,
                None,
                None,
            )
            .unwrap();
        assert_eq!(scales.to_f64s(), vec![384.0, 256.0, 256.0]);
        assert_eq!(elements.to_f64s(), vec![4.0, 3.0, 2.0, 1.0, 6.0, 3.0, 1.5, 0.5, 6.0, 3.0, 0.0, 0.0]);
        assert_eq!(
            program.interpret(ArrayIrValue::Array(input)),
            Ok(vec![ArrayIrValue::Array(elements), ArrayIrValue::Array(scales)]),
        );
    }

    #[test]
    fn test_block_quantize_with_options_validation() {
        // Block axes must be distinct, in bounds, and non-empty, and each block extent must be a positive multiple of
        // the block size.
        let input = Array::matrix(2, 8, vec![1.0f32; 16]).unwrap();
        assert_eq!(
            input.block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                Axes::default(),
                None,
                None
            ),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` requires at least one block axis",
            )))),
        );
        assert_eq!(
            input.block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                [0],
                None,
                None
            ),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` block dimension 0 size 2 is not a positive multiple of block size 4",
            )))),
        );
        assert_eq!(
            input.block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                [2],
                None,
                None
            ),
            Err(ProgramError::Axis(AxisError::OutOfBounds { axis: Axis::from(2), rank: 2 })),
        );
        assert_eq!(
            input.block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                [1, -1],
                None,
                None
            ),
            Err(ProgramError::Axis(AxisError::DuplicateAxis { axis: 1 })),
        );

        // Global scales must be `f32` arrays that are scalars or grouped scales of the input and require `f8e4m3fn`
        // block scales, and rounding noise must match the input type.
        assert_eq!(
            input.block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                [1],
                Some(&Array::vector(vec![1.0f32]).unwrap()),
                None,
            ),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` global scale must be a `f32` array of rank 0 or with the shape of the input \
                 `f32[2, 8]` up to extents of one but got `f32[1]`",
            )))),
        );
        assert_eq!(
            input.block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                [1],
                Some(&Array::scalar(1.0f64).unwrap()),
                None,
            ),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` global scale must be a `f32` array of rank 0 or with the shape of the input \
                 `f32[2, 8]` up to extents of one but got `f64[]`",
            )))),
        );
        assert_eq!(
            input.block_quantize_with_options(
                4,
                DataType::F8E4M3FN,
                DataType::F8E8M0FNU,
                BlockScaleRule::Standard,
                -1,
                Some(&Array::scalar(1.0f32).unwrap()),
                None,
            ),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` global scales require `f8e4m3fn` scales but got `f8e8m0fnu` scales",
            )))),
        );
        assert_eq!(
            input.block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                [1],
                None,
                Some(&Array::vector(vec![0.5f32; 16]).unwrap()),
            ),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` rounding noise must have the data type and shape of the input `f32[2, 8]` \
                 but got `f32[16]`",
            )))),
        );

        // Every scale rule other than the standard one applies to a single recipe.
        assert_eq!(
            input.block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::RoundUp,
                -1,
                None,
                None,
            ),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` round up scales require `f8e8m0fnu` scales but got `f8e4m3fn` scales",
            )))),
        );
        assert_eq!(
            input.block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E8M0FNU,
                BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice),
                -1,
                None,
                None,
            ),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` `NVFP4` requires `f8e4m3fn` scales and `f4e2m1fn` elements but \
                 got `f8e8m0fnu` scales and `f4e2m1fn` elements",
            )))),
        );
        assert_eq!(
            input.block_quantize_with_options(
                4,
                DataType::F8E4M3FN,
                DataType::F8E4M3FN,
                BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice),
                -1,
                None,
                None,
            ),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` `NVFP4` requires `f8e4m3fn` scales and `f4e2m1fn` elements but \
                 got `f8e4m3fn` scales and `f8e4m3fn` elements",
            )))),
        );

        // The four-over-six rule sums the errors of every block in adjacent pairs and computes its own global scales.
        assert_eq!(
            Array::matrix(2, 6, vec![1.0f32; 12]).unwrap().block_quantize_with_options(
                6,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice),
                -1,
                None,
                None,
            ),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` four-over-six scales require a block size that is a power of two but got 6",
            )))),
        );
        assert_eq!(
            input.block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice),
                -1,
                Some(&Array::scalar(1.0f32).unwrap()),
                None,
            ),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` global scale does not apply to `Nvfp4GlobalScaling::PerSlice`, which \
                 computes its own global scales",
            )))),
        );
        assert_eq!(
            input.block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerGroup),
                -1,
                Some(&input),
                None,
            ),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_QUANTIZE_NAME}` `NVFP4` group maxima must have extent one along the block axes [1] \
                 but got `f32[2, 8]`",
            )))),
        );
    }

    #[test]
    fn test_block_quantize_with_options_staging() {
        // Stochastic rounding computes the grid spacing from the exponent bits of the quotients.
        let (_, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |(input, global_scale, noise): (Tracer<_>, Tracer<_>, Tracer<_>)| {
                let BlockQuantizedValue { elements, scales, .. } = input.block_quantize_with_options(
                    2,
                    DataType::F4E2M1FN,
                    DataType::F8E4M3FN,
                    BlockScaleRule::Standard,
                    [0],
                    Some(&global_scale),
                    Some(&noise),
                )?;
                Ok(vec![elements, scales])
            },
            (
                ArrayType::new_static(DataType::F32, [2]),
                ArrayType::scalar(DataType::F32),
                ArrayType::new_static(DataType::F32, [2]),
            ),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[2], %1:f32[], %2:f32[2] .
                let %3:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %1
                    %4:f64[2] = convert_element_type [data_type=f64] %0
                    %5:f64[2] = convert_element_type [data_type=f64] %3
                    %6:f64[2] = div %4 %5
                    %7:f64[] = constant [value=-3.4028234663852886e38]
                    %8:f64[] = constant [value=3.4028234663852886e38]
                    %9:f64[2] = clamp %7 %6 %8
                    %10:f32[2] = convert_element_type [data_type=f32] %9
                    %11:f32[] = constant [value=-2688.0]
                    %12:f32[] = constant [value=2688.0]
                    %13:f32[2] = clamp %11 %10 %12
                    %14:f32[1, 2] = reshape [shape=[1, 2]] %13
                    %15:f32[1, 2] = abs %14
                    %16:f32[1] = reduce [kind=max, axes=[1]] %15
                    %17:f32[] = constant [value=6.0]
                    %18:f32[1] = broadcast [output_type=f32[1], output_axes=[]] %17
                    %19:f64[1] = convert_element_type [data_type=f64] %16
                    %20:f64[1] = convert_element_type [data_type=f64] %18
                    %21:f64[1] = div %19 %20
                    %22:f64[] = constant [value=-3.4028234663852886e38]
                    %23:f64[] = constant [value=3.4028234663852886e38]
                    %24:f64[1] = clamp %22 %21 %23
                    %25:f32[1] = convert_element_type [data_type=f32] %24
                    %26:f32[] = constant [value=0.001953125]
                    %27:f32[] = constant [value=448.0]
                    %28:f32[1] = clamp %26 %25 %27
                    %29:u32[1] = convert_element_type [data_type=u32, bitcast=true] %28
                    %30:f32[] = constant [value=inf]
                    %31:f32[1] = broadcast [output_type=f32[1], output_axes=[]] %30
                    %32:u32[1] = convert_element_type [data_type=u32, bitcast=true] %31
                    %33:u32[1] = and %29 %32
                    %34:f32[1] = convert_element_type [data_type=f32, bitcast=true] %33
                    %35:f32[] = constant [value=0.015625]
                    %36:f32[1] = broadcast [output_type=f32[1], output_axes=[]] %35
                    %37:f32[] = constant [value=inf]
                    %38:f32[1] = broadcast [output_type=f32[1], output_axes=[]] %37
                    %39:f32[1] = clamp %36 %34 %38
                    %40:f32[] = constant [value=0.125]
                    %41:f32[1] = broadcast [output_type=f32[1], output_axes=[]] %40
                    %42:f32[1] = mul %39 %41
                    %43:f32[1] = div %28 %42
                    %44:f32[1] = round %43
                    %45:f32[1] = mul %44 %42
                    %46:f8e4m3fn[1] = convert_element_type [data_type=f8e4m3fn] %45
                    %47:f32[1, 2] = broadcast [output_type=f32[1, 2], output_axes=[0]] %45
                    %48:f32[2] = reshape [shape=[2]] %47
                    %49:f64[2] = convert_element_type [data_type=f64] %13
                    %50:f64[2] = convert_element_type [data_type=f64] %48
                    %51:f64[2] = div %49 %50
                    %52:f64[] = constant [value=-3.4028234663852886e38]
                    %53:f64[] = constant [value=3.4028234663852886e38]
                    %54:f64[2] = clamp %52 %51 %53
                    %55:f32[2] = convert_element_type [data_type=f32] %54
                    %56:f32[] = constant [value=-6.0]
                    %57:f32[] = constant [value=6.0]
                    %58:f32[2] = clamp %56 %55 %57
                    %59:u32[2] = convert_element_type [data_type=u32, bitcast=true] %58
                    %60:f32[] = constant [value=inf]
                    %61:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %60
                    %62:u32[2] = convert_element_type [data_type=u32, bitcast=true] %61
                    %63:u32[2] = and %59 %62
                    %64:f32[2] = convert_element_type [data_type=f32, bitcast=true] %63
                    %65:f32[] = constant [value=1.0]
                    %66:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %65
                    %67:f32[] = constant [value=inf]
                    %68:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %67
                    %69:f32[2] = clamp %66 %64 %68
                    %70:f32[] = constant [value=0.5]
                    %71:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %70
                    %72:f32[2] = mul %69 %71
                    %73:f32[2] = div %58 %72
                    %74:f32[2] = add %73 %2
                    %75:f32[2] = floor %74
                    %76:f32[2] = mul %75 %72
                    %77:f32[] = constant [value=-6.0]
                    %78:f32[] = constant [value=6.0]
                    %79:f32[2] = clamp %77 %76 %78
                    %80:f4e2m1fn[2] = convert_element_type [data_type=f4e2m1fn] %79
                in (%80, %46)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_block_quantize_with_options_dynamic_extents() {
        // Tiles over two dynamic block axes assert each extent separately, and the global scale and rounding noise
        // combine with the input at its runtime extents. The program agrees with the eager composition.
        let rows = DimensionVariable::new("rows", DimensionBounds::new(0, Some(9)).unwrap());
        let columns = DimensionVariable::new("columns", DimensionBounds::new(0, Some(9)).unwrap());
        let input_type =
            ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(rows), Dimension::Dynamic(columns)]));
        let (_, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |(input, global_scale, noise): (Tracer<_>, Tracer<_>, Tracer<_>)| {
                let BlockQuantizedValue { elements, scales, .. } = input.block_quantize_with_options(
                    4,
                    DataType::F4E2M1FN,
                    DataType::F8E4M3FN,
                    BlockScaleRule::Standard,
                    [-1, 0],
                    Some(&global_scale),
                    Some(&noise),
                )?;
                Ok(vec![elements, scales])
            },
            (
                ArrayIrType::Array(input_type.clone()),
                ArrayIrType::Array(ArrayType::scalar(DataType::F32)),
                ArrayIrType::Array(input_type),
            ),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {r#"
                lambda %0:f32[rows, columns], %1:f32[], %2:f32[rows, columns] .
                let %3:dimension<4> = constant [value=4]
                    %4:dimension<rows ∈ [0, 9)> = dimension_size [axis=0] %0
                    %5:dimension<columns ∈ [0, 9)> = dimension_size [axis=1] %0
                    %6:dimension<0> = constant [value=0]
                    %7:bool[] = compare [direction=GreaterThan] %4 %6
                    () = assert [message="block extent of axis 0 must be positive", labels=["extent"]] %7 %4
                    %8:dimension<rows % 4 ∈ [0, 4)> = dimension_rem %4 %3
                    %9:bool[] = compare [direction=Equal] %8 %6
                    () = assert [
                        message="block extent of axis 0 must be divisible by block size",
                        labels=["extent"],
                    ] %9 %4
                    %10:dimension<rows / 4 ∈ [0, 3)> = dimension_div %4 %3
                    %11:bool[] = compare [direction=GreaterThan] %5 %6
                    () = assert [message="block extent of axis 1 must be positive", labels=["extent"]] %11 %5
                    %12:dimension<columns % 4 ∈ [0, 4)> = dimension_rem %5 %3
                    %13:bool[] = compare [direction=Equal] %12 %6
                    () = assert [
                        message="block extent of axis 1 must be divisible by block size",
                        labels=["extent"],
                    ] %13 %5
                    %14:dimension<columns / 4 ∈ [0, 3)> = dimension_div %5 %3
                    %15:f32[rows, columns] = broadcast [output_axes=[]] %1 %4 %5
                    %16:f64[rows, columns] = convert_element_type [data_type=f64] %0
                    %17:f64[rows, columns] = convert_element_type [data_type=f64] %15
                    %18:f64[rows, columns] = div %16 %17
                    %19:f64[] = constant [value=-3.4028234663852886e38]
                    %20:f64[] = constant [value=3.4028234663852886e38]
                    %21:f64[rows, columns] = clamp %19 %18 %20
                    %22:f32[rows, columns] = convert_element_type [data_type=f32] %21
                    %23:f32[] = constant [value=-2688.0]
                    %24:f32[] = constant [value=2688.0]
                    %25:f32[rows, columns] = clamp %23 %22 %24
                    %26:f32[rows / 4, 4, columns / 4, 4] = reshape %25 %10 %3 %14 %3
                    %27:f32[rows / 4, 4, columns / 4, 4] = abs %26
                    %28:f32[rows / 4, columns / 4] = reduce [kind=max, axes=[1, 3]] %27
                    %29:f32[] = constant [value=6.0]
                    %30:f32[rows / 4, columns / 4] = broadcast [output_axes=[]] %29 %10 %14
                    %31:f64[rows / 4, columns / 4] = convert_element_type [data_type=f64] %28
                    %32:f64[rows / 4, columns / 4] = convert_element_type [data_type=f64] %30
                    %33:f64[rows / 4, columns / 4] = div %31 %32
                    %34:f64[] = constant [value=-3.4028234663852886e38]
                    %35:f64[] = constant [value=3.4028234663852886e38]
                    %36:f64[rows / 4, columns / 4] = clamp %34 %33 %35
                    %37:f32[rows / 4, columns / 4] = convert_element_type [data_type=f32] %36
                    %38:f32[] = constant [value=0.001953125]
                    %39:f32[] = constant [value=448.0]
                    %40:f32[rows / 4, columns / 4] = clamp %38 %37 %39
                    %41:u32[rows / 4, columns / 4] = convert_element_type [data_type=u32, bitcast=true] %40
                    %42:f32[] = constant [value=inf]
                    %43:f32[rows / 4, columns / 4] = broadcast [output_axes=[]] %42 %10 %14
                    %44:u32[rows / 4, columns / 4] = convert_element_type [data_type=u32, bitcast=true] %43
                    %45:u32[rows / 4, columns / 4] = and %41 %44
                    %46:f32[rows / 4, columns / 4] = convert_element_type [data_type=f32, bitcast=true] %45
                    %47:f32[] = constant [value=0.015625]
                    %48:f32[rows / 4, columns / 4] = broadcast [output_axes=[]] %47 %10 %14
                    %49:f32[] = constant [value=inf]
                    %50:f32[rows / 4, columns / 4] = broadcast [output_axes=[]] %49 %10 %14
                    %51:f32[rows / 4, columns / 4] = clamp %48 %46 %50
                    %52:f32[] = constant [value=0.125]
                    %53:f32[rows / 4, columns / 4] = broadcast [output_axes=[]] %52 %10 %14
                    %54:f32[rows / 4, columns / 4] = mul %51 %53
                    %55:f32[rows / 4, columns / 4] = div %40 %54
                    %56:f32[rows / 4, columns / 4] = round %55
                    %57:f32[rows / 4, columns / 4] = mul %56 %54
                    %58:f8e4m3fn[rows / 4, columns / 4] = convert_element_type [data_type=f8e4m3fn] %57
                    %59:f32[rows / 4, 4, columns / 4, 4] = broadcast [output_axes=[0, 2]] %57 %10 %3 %14 %3
                    %60:f32[rows, columns] = reshape %59 %4 %5
                    %61:f64[rows, columns] = convert_element_type [data_type=f64] %25
                    %62:f64[rows, columns] = convert_element_type [data_type=f64] %60
                    %63:f64[rows, columns] = div %61 %62
                    %64:f64[] = constant [value=-3.4028234663852886e38]
                    %65:f64[] = constant [value=3.4028234663852886e38]
                    %66:f64[rows, columns] = clamp %64 %63 %65
                    %67:f32[rows, columns] = convert_element_type [data_type=f32] %66
                    %68:f32[] = constant [value=-6.0]
                    %69:f32[] = constant [value=6.0]
                    %70:f32[rows, columns] = clamp %68 %67 %69
                    %71:u32[rows, columns] = convert_element_type [data_type=u32, bitcast=true] %70
                    %72:f32[] = constant [value=inf]
                    %73:f32[rows, columns] = broadcast [output_axes=[]] %72 %4 %5
                    %74:u32[rows, columns] = convert_element_type [data_type=u32, bitcast=true] %73
                    %75:u32[rows, columns] = and %71 %74
                    %76:f32[rows, columns] = convert_element_type [data_type=f32, bitcast=true] %75
                    %77:f32[] = constant [value=1.0]
                    %78:f32[rows, columns] = broadcast [output_axes=[]] %77 %4 %5
                    %79:f32[] = constant [value=inf]
                    %80:f32[rows, columns] = broadcast [output_axes=[]] %79 %4 %5
                    %81:f32[rows, columns] = clamp %78 %76 %80
                    %82:f32[] = constant [value=0.5]
                    %83:f32[rows, columns] = broadcast [output_axes=[]] %82 %4 %5
                    %84:f32[rows, columns] = mul %81 %83
                    %85:f32[rows, columns] = div %70 %84
                    %86:f32[rows, columns] = add %85 %2
                    %87:f32[rows, columns] = floor %86
                    %88:f32[rows, columns] = mul %87 %84
                    %89:f32[] = constant [value=-6.0]
                    %90:f32[] = constant [value=6.0]
                    %91:f32[rows, columns] = clamp %89 %88 %90
                    %92:f4e2m1fn[rows, columns] = convert_element_type [data_type=f4e2m1fn] %91
                in (%92, %58)
            "#}
            .trim_end(),
        );
        let input = Array::matrix(4, 8, (0..32).map(|index| index as f32 / 3.0 - 5.0).collect()).unwrap();
        let global_scale = Array::scalar(2.0f32).unwrap();
        let noise = Array::matrix(4, 8, vec![0.75f32; 32]).unwrap();
        let BlockQuantizedValue { elements, scales, .. } = input
            .block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                [-1, 0],
                Some(&global_scale),
                Some(&noise),
            )
            .unwrap();
        assert_eq!(
            program.interpret((
                ArrayIrValue::Array(input),
                ArrayIrValue::Array(global_scale),
                ArrayIrValue::Array(noise),
            )),
            Ok(vec![ArrayIrValue::Array(elements), ArrayIrValue::Array(scales)]),
        );
    }

    #[test]
    fn test_block_quantize_with_options_dynamic_extents_validation() {
        // With dynamic extents, everything that the types determine (e.g., static block extents and the scale types
        // that global scales require) is still rejected before staging, and rejected requests stage nothing.
        let extent = DimensionVariable::new("n", DimensionBounds::new(0, Some(9)).unwrap());
        let (_, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |input: Tracer<_>| {
                assert_eq!(
                    input.block_quantize_with_options(
                        4,
                        DataType::F4E2M1FN,
                        DataType::F8E4M3FN,
                        BlockScaleRule::Standard,
                        -1,
                        None,
                        None
                    ),
                    Err(ProgramError::from(TypeError::invalid(format!(
                        "`{BLOCK_QUANTIZE_NAME}` block dimension 1 size 6 is not a positive multiple of block size 4",
                    )))),
                );
                assert_eq!(
                    input.block_quantize_with_options(
                        2,
                        DataType::F8E4M3FN,
                        DataType::F8E8M0FNU,
                        BlockScaleRule::Standard,
                        -1,
                        Some(&input),
                        None,
                    ),
                    Err(ProgramError::from(TypeError::invalid(format!(
                        "`{BLOCK_QUANTIZE_NAME}` global scales require `f8e4m3fn` scales but got `f8e8m0fnu` scales",
                    )))),
                );
                Ok(input)
            },
            ArrayIrType::Array(ArrayType::new(
                DataType::F32,
                Shape::new(vec![Dimension::Dynamic(extent), Dimension::Static(6)]),
            )),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[n, 6] .
                in (%0)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_block_quantize_with_options_dynamic_extents_manual_variation() {
        // Inside a manual region, the dynamic composition keeps the variation of a varying input in its elements and
        // scales like the static one, while its dimension values stay invariant. The invariant global scale is
        // broadcast to the runtime input extents and aligned with the input by the division.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let extent = DimensionVariable::new("n", DimensionBounds::new(0, Some(9)).unwrap());
        let input_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent.clone())]))
            .with_sharding(Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["x"]).unwrap())
            .unwrap();
        let global_scale_type =
            ArrayType::scalar(DataType::F32).with_sharding(Sharding::replicated(mesh.clone(), 0)).unwrap();
        let (output_types, program) =
            TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace_with_named_axes(
                |(input, global_scale): (Tracer<_>, Tracer<_>)| {
                    let BlockQuantizedValue { elements, scales, .. } = input.block_quantize_with_options(
                        4,
                        DataType::F4E2M1FN,
                        DataType::F8E4M3FN,
                        BlockScaleRule::Standard,
                        [-1],
                        Some(&global_scale),
                        None,
                    )?;
                    Ok(vec![elements, scales])
                },
                (ArrayIrType::Array(input_type.clone()), ArrayIrType::Array(global_scale_type)),
                vec![(
                    "x".to_string(),
                    NamedAxis::Mesh { mesh: mesh.clone(), axis: 0, size: 2, checks_manual_variation: true },
                )],
            )
            .unwrap();
        assert_eq!(
            output_types[0],
            ArrayIrType::Array(
                ArrayType::new(DataType::F4E2M1FN, Shape::new(vec![Dimension::Dynamic(extent)]))
                    .with_sharding(input_type.sharding().cloned())
                    .unwrap()
            ),
        );
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda \
                    %0:f32[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}], \
                    %1:f32[][sharding={mesh<['x'=2:manual]>, []}] .
                let %2:dimension<4> = constant [value=4]
                    %3:dimension<n ∈ [0, 9)> = dimension_size [axis=0] %0
                    %4:dimension<0> = constant [value=0]
                    %5:bool[] = compare [direction=GreaterThan] %3 %4
                    () = assert [message=\"block extent of axis 0 must be positive\", labels=[\"extent\"]] %5 %3
                    %6:dimension<n % 4 ∈ [0, 4)> = dimension_rem %3 %2
                    %7:bool[] = compare [direction=Equal] %6 %4
                    () = assert [
                        message=\"block extent of axis 0 must be divisible by block size\",
                        labels=[\"extent\"],
                    ] %7 %3
                    %8:dimension<n / 4 ∈ [0, 3)> = dimension_div %3 %2
                    %9:f32[n][sharding={mesh<['x'=2:manual]>, [{}]}] = broadcast [output_axes=[]] %1 %3
                    %10:f64[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f64] %0
                    %11:f64[n][sharding={mesh<['x'=2:manual]>, [{}]}] = convert_element_type [data_type=f64] %9
                    %12:f64[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %11
                    %13:f64[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = div %10 %12
                    %14:f64[] = constant [value=-3.4028234663852886e38]
                    %15:f64[] = constant [value=3.4028234663852886e38]
                    %16:f64[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f64[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %14
                    %17:f64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %16
                    %18:f64[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f64[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %15
                    %19:f64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %18
                    %20:f64[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = clamp %17 %13 %19
                    %21:f32[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f32] %20
                    %22:f32[] = constant [value=-2688.0]
                    %23:f32[] = constant [value=2688.0]
                    %24:f32[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f32[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %22
                    %25:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %24
                    %26:f32[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f32[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %23
                    %27:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %26
                    %28:f32[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = clamp %25 %21 %27
                    %29:f32[n / 4, 4][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = \
                        reshape %28 %8 %2
                    %30:f32[n / 4, 4][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = abs %29
                    %31:f32[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        reduce [kind=max, axes=[1]] %30
                    %32:f32[] = constant [value=6.0]
                    %33:f32[n / 4] = broadcast [output_axes=[]] %32 %8
                    %34:f64[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f64] %31
                    %35:f64[n / 4] = convert_element_type [data_type=f64] %33
                    %36:f64[n / 4][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=f64[n / 4][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %35
                    %37:f64[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %36
                    %38:f64[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = div %34 %37
                    %39:f64[] = constant [value=-3.4028234663852886e38]
                    %40:f64[] = constant [value=3.4028234663852886e38]
                    %41:f64[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f64[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %39
                    %42:f64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %41
                    %43:f64[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f64[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %40
                    %44:f64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %43
                    %45:f64[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = clamp %42 %38 %44
                    %46:f32[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f32] %45
                    %47:f32[] = constant [value=0.001953125]
                    %48:f32[] = constant [value=448.0]
                    %49:f32[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f32[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %47
                    %50:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %49
                    %51:f32[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f32[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %48
                    %52:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %51
                    %53:f32[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = clamp %50 %46 %52
                    %54:u32[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=u32, bitcast=true] %53
                    %55:f32[] = constant [value=inf]
                    %56:f32[n / 4] = broadcast [output_axes=[]] %55 %8
                    %57:u32[n / 4] = convert_element_type [data_type=u32, bitcast=true] %56
                    %58:u32[n / 4][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=u32[n / 4][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %57
                    %59:u32[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %58
                    %60:u32[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = and %54 %59
                    %61:f32[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f32, bitcast=true] %60
                    %62:f32[] = constant [value=0.015625]
                    %63:f32[n / 4] = broadcast [output_axes=[]] %62 %8
                    %64:f32[] = constant [value=inf]
                    %65:f32[n / 4] = broadcast [output_axes=[]] %64 %8
                    %66:f32[n / 4][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=f32[n / 4][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %63
                    %67:f32[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %66
                    %68:f32[n / 4][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=f32[n / 4][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %65
                    %69:f32[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %68
                    %70:f32[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = clamp %67 %61 %69
                    %71:f32[] = constant [value=0.125]
                    %72:f32[n / 4] = broadcast [output_axes=[]] %71 %8
                    %73:f32[n / 4][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=f32[n / 4][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %72
                    %74:f32[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %73
                    %75:f32[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %70 %74
                    %76:f32[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = div %53 %75
                    %77:f32[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = round %76
                    %78:f32[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %77 %75
                    %79:f8e4m3fn[n / 4][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f8e4m3fn] %78
                    %80:f32[n / 4, 4][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = \
                        broadcast [output_axes=[0]] %78 %8 %2
                    %81:f32[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = reshape %80 %3
                    %82:f64[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f64] %28
                    %83:f64[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f64] %81
                    %84:f64[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = div %82 %83
                    %85:f64[] = constant [value=-3.4028234663852886e38]
                    %86:f64[] = constant [value=3.4028234663852886e38]
                    %87:f64[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f64[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %85
                    %88:f64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %87
                    %89:f64[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f64[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %86
                    %90:f64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %89
                    %91:f64[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = clamp %88 %84 %90
                    %92:f32[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f32] %91
                    %93:f32[] = constant [value=-6.0]
                    %94:f32[] = constant [value=6.0]
                    %95:f32[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f32[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %93
                    %96:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %95
                    %97:f32[][sharding={mesh<['x'=2:manual]>, []}] = \
                        broadcast [output_type=f32[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %94
                    %98:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %97
                    %99:f32[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = clamp %96 %92 %98
                    %100:u32[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=u32, bitcast=true] %99
                    %101:f32[] = constant [value=inf]
                    %102:f32[n] = broadcast [output_axes=[]] %101 %3
                    %103:u32[n] = convert_element_type [data_type=u32, bitcast=true] %102
                    %104:u32[n][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=u32[n][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %103
                    %105:u32[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %104
                    %106:u32[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = and %100 %105
                    %107:f32[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f32, bitcast=true] %106
                    %108:f32[] = constant [value=1.0]
                    %109:f32[n] = broadcast [output_axes=[]] %108 %3
                    %110:f32[] = constant [value=inf]
                    %111:f32[n] = broadcast [output_axes=[]] %110 %3
                    %112:f32[n][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=f32[n][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %109
                    %113:f32[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %112
                    %114:f32[n][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=f32[n][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %111
                    %115:f32[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %114
                    %116:f32[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = clamp %113 %107 %115
                    %117:f32[] = constant [value=0.5]
                    %118:f32[n] = broadcast [output_axes=[]] %117 %3
                    %119:f32[n][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                        broadcast [output_type=f32[n][sharding={mesh<['x'=2:manual]>, [{}]}], output_axes=[0]] %118
                    %120:f32[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        parallel_vary [axis_name=\"x\"] %119
                    %121:f32[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %116 %120
                    %122:f32[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = div %99 %121
                    %123:f32[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = round %122
                    %124:f32[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %123 %121
                    %125:f4e2m1fn[n][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                        convert_element_type [data_type=f4e2m1fn] %124
                in (%125, %79)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_block_dequantize() {
        // Each scale multiplies its block of elements, and both are converted to the requested data type first.
        let elements = Array::vector(vec![1i32, 2, 3, 4]).unwrap();
        let scales = Array::vector(vec![2.0f32, 3.0]).unwrap();
        let expected = Array::vector(vec![2.0f64, 4.0, 9.0, 12.0]).unwrap();
        assert_eq!(
            BlockQuantizedValue::new(elements.clone(), scales.clone()).block_dequantize([-1], DataType::F64),
            Ok(expected.clone()),
        );
        assert_eq!(
            BlockQuantizedValue::new(ArrayIrValue::Array(elements), ArrayIrValue::Array(scales))
                .block_dequantize([-1], DataType::F64),
            Ok(ArrayIrValue::Array(expected)),
        );

        // Both inputs are converted before multiplication. The midpoint rounds to one in `bf16`.
        let elements = Array::scalar(1.00390625f64).unwrap();
        let scales = elements.clone();
        assert_eq!(
            BlockQuantizedValue::new(elements.clone(), scales.clone())
                .block_dequantize(Axes::default(), DataType::BF16),
            Ok(Array::scalar(1.0f32).unwrap().convert_element_type(DataType::BF16).unwrap()),
        );
        assert_eq!(
            BlockQuantizedValue::new(elements.clone(), scales.clone()).block_dequantize(Axes::default(), DataType::F32),
            Ok(Array::scalar(1.007_827_8_f32).unwrap()),
        );
        assert_eq!(
            BlockQuantizedValue::new(ArrayIrValue::Array(elements), ArrayIrValue::Array(scales))
                .block_dequantize(Axes::default(), DataType::F32),
            Ok(ArrayIrValue::Array(Array::scalar(1.007_827_8_f32).unwrap())),
        );

        // Boolean elements dequantize to zero or their block scale.
        let elements = Array::vector(vec![true, false, true, false]).unwrap();
        let scales = Array::vector(vec![2.0f32, 3.0]).unwrap();
        assert_eq!(
            BlockQuantizedValue::new(elements.clone(), scales.clone()).block_dequantize([0], DataType::F32),
            Ok(Array::vector(vec![2.0f32, 0.0, 3.0, 0.0]).unwrap()),
        );
    }

    #[test]
    fn test_block_dequantize_global_scale_precision() {
        // The multiplication order is observable for both 16-bit floating-point output types.
        for (data_type, scale, expected, midpoint) in
            [(DataType::BF16, 1.0078125, 3.0625, 1.00390625), (DataType::F16, 1.0009765625, 3.0078125, 1.00048828125)]
        {
            // The block product rounds before the global multiplication. Multiplying the scales first would yield
            // `3.046875` in `bf16` and `3.005859375` in `f16` instead.
            let quantized = BlockQuantizedValue::new(Array::scalar(3.0f64).unwrap(), Array::scalar(scale).unwrap())
                .with_global_scale(Array::scalar(scale).unwrap());
            let expected = Array::scalar(expected).unwrap().convert_element_type(data_type).unwrap();
            assert_eq!(quantized.block_dequantize(Axes::default(), data_type), Ok(expected.clone()));
            let quantized = quantized.map_parameters(ArrayIrValue::Array).unwrap();
            assert_eq!(quantized.block_dequantize(Axes::default(), data_type), Ok(ArrayIrValue::Array(expected)));

            // The global scale is converted before multiplication. Each midpoint rounds to `1`, giving `3` exactly.
            // Multiplying at `f64` before narrowing would instead yield the next representable output above `3`.
            let quantized = BlockQuantizedValue::new(Array::scalar(3.0f64).unwrap(), Array::scalar(1.0f64).unwrap())
                .with_global_scale(Array::scalar(midpoint).unwrap());
            let expected = Array::scalar(3.0f64).unwrap().convert_element_type(data_type).unwrap();
            assert_eq!(quantized.block_dequantize(Axes::default(), data_type), Ok(expected.clone()));
            let quantized = quantized.map_parameters(ArrayIrValue::Array).unwrap();
            assert_eq!(quantized.block_dequantize(Axes::default(), data_type), Ok(ArrayIrValue::Array(expected)));
        }
    }

    #[test]
    fn test_block_dequantize_grouped_global_scale() {
        // A grouped global scale multiplies every row by its own scale, for arrays and array IR values alike.
        let quantized = BlockQuantizedValue::new(
            Array::matrix(2, 4, vec![3.0f32, 1.5, 0.5, 6.0, 3.0, 1.5, 0.5, 6.0]).unwrap(),
            Array::matrix(2, 1, vec![1.0f32, 2.0]).unwrap(),
        )
        .with_global_scale(Array::matrix(2, 1, vec![1.0f32, 4.0]).unwrap());
        let expected = Array::matrix(2, 4, vec![3.0f32, 1.5, 0.5, 6.0, 24.0, 12.0, 4.0, 48.0]).unwrap();
        assert_eq!(quantized.block_dequantize([1], DataType::F32), Ok(expected.clone()));
        let quantized = quantized.map_parameters(ArrayIrValue::Array).unwrap();
        assert_eq!(quantized.block_dequantize([1], DataType::F32), Ok(ArrayIrValue::Array(expected)));

        // A scale with the shape of the elements scales every value on its own.
        let quantized = BlockQuantizedValue::new(
            Array::vector(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap(),
            Array::vector(vec![2.0f32, 3.0]).unwrap(),
        )
        .with_global_scale(Array::vector(vec![1.0f32, 2.0, 0.5, 4.0]).unwrap());
        assert_eq!(
            quantized.block_dequantize([0], DataType::F32),
            Ok(Array::vector(vec![2.0f32, 8.0, 4.5, 48.0]).unwrap()),
        );
    }

    #[test]
    fn test_block_dequantize_axes_and_empty_arrays() {
        // Axis order does not alter block layout, and negative axes select from the end of the array.
        let elements = Array::matrix(4, 4, (1..=16).map(|value| value as f32).collect()).unwrap();
        let scales = Array::matrix(2, 2, vec![2.0f32, 3.0, 4.0, 5.0]).unwrap();
        let expected = Array::matrix(
            4,
            4,
            vec![2.0f32, 4.0, 9.0, 12.0, 10.0, 12.0, 21.0, 24.0, 36.0, 40.0, 55.0, 60.0, 52.0, 56.0, 75.0, 80.0],
        )
        .unwrap();
        assert_eq!(
            BlockQuantizedValue::new(elements.clone(), scales.clone()).block_dequantize([-1, 0], DataType::F32),
            Ok(expected.clone()),
        );
        assert_eq!(
            BlockQuantizedValue::new(ArrayIrValue::Array(elements), ArrayIrValue::Array(scales))
                .block_dequantize([-1, 0], DataType::F32),
            Ok(ArrayIrValue::Array(expected)),
        );

        // Equal-sized dimensions are omitted from the block axes for per-element scaling.
        let elements = Array::vector(vec![2.0f32, 3.0]).unwrap();
        let scales = Array::vector(vec![4.0f32, 5.0]).unwrap();
        let expected = Array::vector(vec![8.0f32, 15.0]).unwrap();
        assert_eq!(
            BlockQuantizedValue::new(elements.clone(), scales.clone()).block_dequantize(Axes::default(), DataType::F32),
            Ok(expected.clone()),
        );
        assert_eq!(
            BlockQuantizedValue::new(ArrayIrValue::Array(elements), ArrayIrValue::Array(scales))
                .block_dequantize(Axes::default(), DataType::F32),
            Ok(ArrayIrValue::Array(expected)),
        );

        // Empty non-block dimensions remain empty without rejecting the positive block ratio.
        let elements = Array::matrix(0, 4, Vec::<f32>::new()).unwrap();
        let scales = Array::matrix(0, 2, Vec::<f32>::new()).unwrap();
        assert_eq!(
            BlockQuantizedValue::new(elements.clone(), scales.clone()).block_dequantize([1], DataType::F32),
            Ok(elements.clone()),
        );
        assert_eq!(
            BlockQuantizedValue::new(ArrayIrValue::Array(elements.clone()), ArrayIrValue::Array(scales))
                .block_dequantize([1], DataType::F32),
            Ok(ArrayIrValue::Array(elements)),
        );
    }

    #[test]
    fn test_block_dequantize_validation() {
        // Block axes must be distinct and in bounds, and the output must be floating-point.
        let elements = Array::vector(vec![1.0f32; 4]).unwrap();
        let scales = Array::vector(vec![2.0f32; 2]).unwrap();
        assert_eq!(
            BlockQuantizedValue::new(elements.clone(), scales.clone()).block_dequantize([0, -1], DataType::F32),
            Err(ProgramError::Axis(AxisError::DuplicateAxis { axis: 0 })),
        );
        assert_eq!(
            BlockQuantizedValue::new(elements.clone(), scales.clone()).block_dequantize([1], DataType::F32),
            Err(ProgramError::Axis(AxisError::OutOfBounds { axis: Axis::from(1), rank: 1 })),
        );
        assert_eq!(
            BlockQuantizedValue::new(elements.clone(), scales.clone()).block_dequantize([0], DataType::I32),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_DEQUANTIZE_NAME}` output data type must be floating-point but got `i32`",
            )))),
        );

        // Elements and scales must be real arrays of the same rank whose extents match outside the block axes.
        assert_eq!(
            BlockQuantizedValue::new(elements.convert_element_type(DataType::C64).unwrap(), scales.clone())
                .block_dequantize([0], DataType::F32),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_DEQUANTIZE_NAME}` elements must have a real numeric or Boolean element type but got `c64`",
            )))),
        );
        assert_eq!(
            BlockQuantizedValue::new(elements.clone(), scales.convert_element_type(DataType::C64).unwrap())
                .block_dequantize([0], DataType::F32),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_DEQUANTIZE_NAME}` scales must have a real numeric or Boolean element type but got `c64`",
            )))),
        );
        assert_eq!(
            BlockQuantizedValue::new(elements.clone(), Array::scalar(2.0f32).unwrap())
                .block_dequantize([0], DataType::F32),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_DEQUANTIZE_NAME}` inputs must have the same rank",
            )))),
        );
        assert_eq!(
            BlockQuantizedValue::new(elements.clone(), scales.clone()).block_dequantize(Axes::default(), DataType::F32),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_DEQUANTIZE_NAME}` non-block dimension 0 has element extent `4` but scale extent `2`",
            )))),
        );

        // Every block extent must contain a positive number of at least two elements per scale.
        assert_eq!(
            BlockQuantizedValue::new(elements.clone(), Array::vector(Vec::<f32>::new()).unwrap())
                .block_dequantize([0], DataType::F32),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_DEQUANTIZE_NAME}` block dimension 0 has an empty scale but scale extents must be positive",
            )))),
        );
        assert_eq!(
            BlockQuantizedValue::new(elements.clone(), Array::vector(vec![1.0f32; 3]).unwrap())
                .block_dequantize([0], DataType::F32),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_DEQUANTIZE_NAME}` element extent 4 of block dimension 0 is not divisible by scale extent 3",
            )))),
        );
        assert_eq!(
            BlockQuantizedValue::new(elements.clone(), elements.clone()).block_dequantize([0], DataType::F32),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_DEQUANTIZE_NAME}` block dimension 0 must have ratio at least 2 but got 1",
            )))),
        );

        // Array IR values validate their array members in the same way and reject members of other types.
        assert_eq!(
            BlockQuantizedValue::new(ArrayIrValue::Array(elements.clone()), ArrayIrValue::Array(elements.clone()))
                .block_dequantize([0], DataType::F32),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_DEQUANTIZE_NAME}` block dimension 0 must have ratio at least 2 but got 1",
            )))),
        );
        assert_eq!(
            BlockQuantizedValue::new(
                ArrayIrValue::Dimension(DimensionValue::constant(4).unwrap()),
                ArrayIrValue::Array(scales),
            )
            .block_dequantize([0], DataType::F32),
            Err(ProgramError::from(TypeError::invalid("expected array type but got dimension type"))),
        );

        // Staged homogeneous inputs must have static shapes, and rejected requests stage nothing.
        let extent = DimensionVariable::new("elements", DimensionBounds::new(4, Some(9)).unwrap());
        let (_, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |(elements, scales): (Tracer<_>, Tracer<_>)| {
                assert_eq!(
                    BlockQuantizedValue::new(elements.clone(), scales).block_dequantize([0], DataType::F32),
                    Err(ProgramError::from(TypeError::invalid(format!(
                        "`{BLOCK_DEQUANTIZE_NAME}` homogeneous inputs must have static shapes; use array IR values for \
                         dynamic extents",
                    )))),
                );
                Ok(elements)
            },
            (
                ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)])),
                ArrayType::new_static(DataType::F32, [2]),
            ),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[elements], %1:f32[2] .
                in (%0)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_block_dequantize_validation_global_scale() {
        // Global scales must be real floating-point arrays that are scalars or grouped scales of the elements, for
        // arrays and array IR values alike.
        let quantized = BlockQuantizedValue::new(
            Array::vector(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap(),
            Array::vector(vec![2.0f32, 3.0]).unwrap(),
        );
        let invalid = quantized.clone().with_global_scale(Array::vector(vec![5.0f32, 6.0]).unwrap());
        let expected = ProgramError::from(TypeError::invalid(format!(
            "`{BLOCK_DEQUANTIZE_NAME}` global scale must be a real floating-point array of rank 0 or with the shape \
             of the elements `f32[4]` up to extents of one but got `f32[2]`",
        )));
        assert_eq!(invalid.block_dequantize([0], DataType::F32), Err(expected.clone()));
        let invalid = invalid.map_parameters(ArrayIrValue::Array).unwrap();
        assert_eq!(invalid.block_dequantize([0], DataType::F32), Err(expected));
        let invalid = quantized.with_global_scale(Array::scalar(5i32).unwrap());
        let expected = ProgramError::from(TypeError::invalid(format!(
            "`{BLOCK_DEQUANTIZE_NAME}` global scale must be a real floating-point array of rank 0 or with the shape \
             of the elements `f32[4]` up to extents of one but got `i32[]`",
        )));
        assert_eq!(invalid.block_dequantize([0], DataType::F32), Err(expected.clone()));
        let invalid = invalid.map_parameters(ArrayIrValue::Array).unwrap();
        assert_eq!(invalid.block_dequantize([0], DataType::F32), Err(expected));

        // A dimension global scale is rejected before dimension reads or any numerical operations stage.
        let (output_type, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |quantized: BlockQuantizedValue<Tracer<_>>| {
                assert_eq!(
                    quantized.block_dequantize([0], DataType::F32),
                    Err(ProgramError::from(TypeError::invalid("expected array type but got dimension type"))),
                );
                Ok(quantized.elements)
            },
            BlockQuantizedValue::new(
                ArrayIrType::Array(ArrayType::new_static(DataType::F32, [4])),
                ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2])),
            )
            .with_global_scale(ArrayIrType::Dimension(DimensionValue::constant(2).unwrap().r#type().into_owned())),
        )
        .unwrap();
        assert_eq!(output_type, ArrayIrType::Array(ArrayType::new_static(DataType::F32, [4])));
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[4], %1:f32[2], %2:dimension<2> .
                in (%0)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_block_dequantize_staging() {
        // Static shapes stage one broadcast and reshape that expand the scales over their blocks.
        let (_, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |(elements, scales): (Tracer<_>, Tracer<_>)| {
                BlockQuantizedValue::new(elements, scales).block_dequantize([-1], DataType::F32)
            },
            (ArrayType::new_static(DataType::F4E2M1FN, [4]), ArrayType::new_static(DataType::F8E4M3FN, [2])),
        )
        .unwrap();
        let expected = indoc! {"
            lambda %0:f4e2m1fn[4], %1:f8e4m3fn[2] .
            let %2:f32[4] = convert_element_type [data_type=f32] %0
                %3:f8e4m3fn[2, 2] = broadcast [output_type=f8e4m3fn[2, 2], output_axes=[0]] %1
                %4:f8e4m3fn[4] = reshape [shape=[4]] %3
                %5:f32[4] = convert_element_type [data_type=f32] %4
                %6:f32[4] = mul %2 %5
            in (%6)
        "};
        assert_eq!(program.to_string(), expected.trim_end());
        assert_eq!(
            program.interpret((
                Array::vector(vec![1.0f32, 2.0, 3.0, 4.0])
                    .unwrap()
                    .convert_element_type(DataType::F4E2M1FN)
                    .unwrap(),
                Array::vector(vec![2.0f32, 3.0]).unwrap().convert_element_type(DataType::F8E4M3FN).unwrap(),
            )),
            Ok(Array::vector(vec![2.0f32, 4.0, 9.0, 12.0]).unwrap()),
        );

        // A projected static array view preserves the parent trace while using the homogeneous composition.
        let (_, projected_program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |(elements, scales): (Tracer<_>, Tracer<_>)| {
                let elements = ValueProjection::<ArrayType>::into_projected(elements)?;
                let scales = ValueProjection::<ArrayType>::into_projected(scales)?;
                Ok(BlockQuantizedValue::new(elements, scales).block_dequantize([-1], DataType::F32)?.into_value())
            },
            (
                ArrayIrType::Array(ArrayType::new_static(DataType::F4E2M1FN, [4])),
                ArrayIrType::Array(ArrayType::new_static(DataType::F8E4M3FN, [2])),
            ),
        )
        .unwrap();
        assert_eq!(projected_program.to_string(), expected.trim_end());
    }

    #[test]
    fn test_block_dequantize_dynamic_extents() {
        // A dynamic scale extent is read at runtime, and staged assertions require it to be positive and to divide the
        // element extent into blocks of at least two before the scales are expanded over their blocks.
        let extent = DimensionVariable::new("scale", DimensionBounds::new(0, Some(9)).unwrap());
        let (_, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |inputs: Vec<Tracer<_>>| {
                let output = BlockQuantizedValue::new(inputs[0].clone(), inputs[1].clone())
                    .block_dequantize([0], DataType::BF16)?;
                Ok(vec![output])
            },
            vec![
                ArrayIrType::Array(ArrayType::new_static(DataType::F32, [8])),
                ArrayIrType::Array(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]))),
            ],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {r#"
                lambda %0:f32[8], %1:f32[scale] .
                let %2:dimension<8> = constant [value=8]
                    %3:bf16[8] = convert_element_type [data_type=bf16] %0
                    %4:dimension<scale ∈ [0, 9)> = dimension_size [axis=0] %1
                    %5:dimension<0> = constant [value=0]
                    %6:dimension<1> = constant [value=1]
                    %7:bool[] = compare [direction=GreaterThan] %4 %5
                    () = assert [message="scale extent must be positive", labels=["scale"]] %7 %4
                    %8:dimension<max(scale, 1) ∈ [1, 9)> = dimension_max %4 %6
                    %9:dimension<8 % max(scale, 1) ∈ [0, 8)> = dimension_rem %2 %8
                    %10:bool[] = compare [direction=Equal] %9 %5
                    () = assert [
                        message="element extent must be divisible by scale extent",
                        labels=["elements", "scale"],
                    ] %10 %2 %4
                    %11:dimension<8 / max(scale, 1) ∈ [1, 9)> = dimension_div %2 %8
                    %12:dimension<2> = constant [value=2]
                    %13:bool[] = compare [direction=LessThanOrEqual] %12 %11
                    () = assert [message="block ratio must be at least two", labels=["ratio"]] %13 %11
                    %14:f32[scale, 8 / max(scale, 1)] = broadcast [output_axes=[0]] %1 %4 %11
                    %15:f32[8] = reshape %14 %2
                    %16:bf16[8] = convert_element_type [data_type=bf16] %15
                    %17:bf16[8] = mul %3 %16
                in (%17)
            "#}
            .trim_end(),
        );

        // Partial evaluation with unknown inputs keeps every assertion.
        let evaluation = program
            .partially_evaluate(
                &program.input_types().into_owned().into_iter().map(PartialValue::Unknown).collect::<Vec<_>>(),
            )
            .unwrap();
        assert_eq!(
            evaluation.program().to_string(),
            indoc! {r#"
                lambda %0:f32[8], %1:f32[scale] .
                let %2:bf16[8] = convert_element_type [data_type=bf16] %0
                    %3:dimension<scale ∈ [0, 9)> = dimension_size [axis=0] %1
                    %4:dimension<0> = const 0
                    %5:bool[] = compare [direction=GreaterThan] %3 %4
                    %6:dimension<1> = const 1
                    () = assert [message="scale extent must be positive", labels=["scale"]] %5 %3
                    %7:dimension<max(scale, 1) ∈ [1, 9)> = dimension_max %3 %6
                    %8:dimension<8> = const 8
                    %9:dimension<8 % max(scale, 1) ∈ [0, 8)> = dimension_rem %8 %7
                    %10:bool[] = compare [direction=Equal] %9 %4
                    () = assert [
                        message="element extent must be divisible by scale extent",
                        labels=["elements", "scale"],
                    ] %10 %8 %3
                    %11:dimension<8 / max(scale, 1) ∈ [1, 9)> = dimension_div %8 %7
                    %12:dimension<2> = const 2
                    %13:bool[] = compare [direction=LessThanOrEqual] %12 %11
                    () = assert [message="block ratio must be at least two", labels=["ratio"]] %13 %11
                    %14:f32[scale, 8 / max(scale, 1)] = broadcast [output_axes=[0]] %1 %3 %11
                    %15:f32[8] = reshape %14 %8
                    %16:bf16[8] = convert_element_type [data_type=bf16] %15
                    %17:bf16[8] = mul %2 %16
                in (%17)
            "#}
            .trim_end(),
        );

        // Both programs expand each scale over its observed block size.
        let elements = ArrayIrValue::Array(Array::vector(vec![1.0f32; 8]).unwrap());
        let scales = ArrayIrValue::Array(Array::vector(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap());
        let expected = ArrayIrValue::Array(
            Array::vector(vec![1.0f32, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0])
                .unwrap()
                .convert_element_type(DataType::BF16)
                .unwrap(),
        );
        assert_eq!(program.interpret(vec![elements.clone(), scales.clone()]), Ok(vec![expected.clone()]));
        assert_eq!(evaluation.interpret(&EagerArrayIrContext::new(), &[elements.clone(), scales]), Ok(vec![expected]));

        // Empty scales, scale extents that do not divide the element extent, and block ratios of one fail the
        // corresponding assertions, both before and after partial evaluation.
        let scales = ArrayIrValue::Array(Array::vector(Vec::<f32>::new()).unwrap());
        let expected = ProgramError::from(AssertionError::Failed {
            message: "scale extent must be positive".to_string(),
            observations: vec![("scale".to_string(), "0".to_string())],
        });
        assert_eq!(program.interpret(vec![elements.clone(), scales.clone()]), Err(expected.clone()));
        assert_eq!(evaluation.interpret(&EagerArrayIrContext::new(), &[elements.clone(), scales]), Err(expected));
        let scales = ArrayIrValue::Array(Array::vector(vec![1.0f32; 3]).unwrap());
        let expected = ProgramError::from(AssertionError::Failed {
            message: "element extent must be divisible by scale extent".to_string(),
            observations: vec![("elements".to_string(), "8".to_string()), ("scale".to_string(), "3".to_string())],
        });
        assert_eq!(program.interpret(vec![elements.clone(), scales.clone()]), Err(expected.clone()));
        assert_eq!(evaluation.interpret(&EagerArrayIrContext::new(), &[elements.clone(), scales]), Err(expected));
        let scales = ArrayIrValue::Array(Array::vector(vec![1.0f32; 8]).unwrap());
        let expected = ProgramError::from(AssertionError::Failed {
            message: "block ratio must be at least two".to_string(),
            observations: vec![("ratio".to_string(), "1".to_string())],
        });
        assert_eq!(program.interpret(vec![elements.clone(), scales.clone()]), Err(expected.clone()));
        assert_eq!(evaluation.interpret(&EagerArrayIrContext::new(), &[elements, scales]), Err(expected));
    }

    #[test]
    fn test_block_dequantize_dynamic_extents_global_scale() {
        // With per-element scales of a dynamic extent, the global scale is broadcast to the runtime extent of the
        // elements, including an empty one.
        let extent = DimensionVariable::new("n", DimensionBounds::new(0, Some(9)).unwrap());
        let array_type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(extent)]));
        let (output_type, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |quantized: BlockQuantizedValue<Tracer<_>>| quantized.block_dequantize(Axes::default(), DataType::F32),
            BlockQuantizedValue::new(ArrayIrType::Array(array_type.clone()), ArrayIrType::Array(array_type.clone()))
                .with_global_scale(ArrayIrType::Array(ArrayType::scalar(DataType::F32))),
        )
        .unwrap();
        assert_eq!(output_type, ArrayIrType::Array(array_type));
        assert_eq!(
            program.to_string(),
            indoc! {r#"
                lambda %0:f32[n], %1:f32[n], %2:f32[] .
                let %3:dimension<n ∈ [0, 9)> = dimension_size [axis=0] %0
                    %4:dimension<n ∈ [0, 9)> = dimension_size [axis=0] %1
                    %5:f32[n] = reshape [requires_runtime_assertion=false] %1 %3
                    %6:f32[n] = mul %0 %5
                    %7:f32[n] = broadcast [output_axes=[]] %2 %3
                    %8:f32[n] = mul %6 %7
                in (%8)
            "#}
            .trim_end(),
        );
        assert_eq!(
            program.interpret(
                BlockQuantizedValue::new(
                    ArrayIrValue::Array(Array::vector(vec![1.0f32, 2.0, 3.0]).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![2.0f32, 3.0, 4.0]).unwrap()),
                )
                .with_global_scale(ArrayIrValue::Array(Array::scalar(5.0f32).unwrap())),
            ),
            Ok(ArrayIrValue::Array(Array::vector(vec![10.0f32, 30.0, 60.0]).unwrap())),
        );
        assert_eq!(
            program.interpret(
                BlockQuantizedValue::new(
                    ArrayIrValue::Array(Array::vector(Vec::<f32>::new()).unwrap()),
                    ArrayIrValue::Array(Array::vector(Vec::<f32>::new()).unwrap()),
                )
                .with_global_scale(ArrayIrValue::Array(Array::scalar(5.0f32).unwrap())),
            ),
            Ok(ArrayIrValue::Array(Array::vector(Vec::<f32>::new()).unwrap())),
        );
    }

    #[test]
    fn test_block_dequantize_batching() {
        // Mapped elements and scales dequantize each batch item with its own scales, for arrays and array IR values.
        let elements = Array::matrix(2, 4, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        let scales = Array::matrix(2, 2, vec![2.0f32, 3.0, 4.0, 5.0]).unwrap();
        let expected = Array::matrix(2, 4, vec![2.0f32, 4.0, 9.0, 12.0, 20.0, 24.0, 35.0, 40.0]).unwrap();
        assert_eq!(
            batch(
                |(elements, scales)| BlockQuantizedValue::new(elements, scales).block_dequantize([-1], DataType::F32),
                (elements.clone(), scales.clone()),
                (BatchAxis::new(0), BatchAxis::new(0)),
                BatchAxis::new(0),
                2,
            ),
            Ok(expected.clone()),
        );
        assert_eq!(
            batch(
                |(elements, scales)| BlockQuantizedValue::new(elements, scales).block_dequantize([-1], DataType::F32),
                (ArrayIrValue::Array(elements), ArrayIrValue::Array(scales.clone())),
                (BatchAxis::new(0), BatchAxis::new(0)),
                BatchAxis::new(0),
                None,
            ),
            Ok(ArrayIrValue::Array(expected)),
        );

        // Replicated elements are shared by the mapped scales of every batch item.
        assert_eq!(
            batch(
                |(elements, scales)| BlockQuantizedValue::new(elements, scales).block_dequantize([-1], DataType::F32),
                (Array::vector(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap(), scales),
                (BatchAxis::replicated(), BatchAxis::new(0)),
                BatchAxis::new(0),
                2,
            ),
            Ok(Array::matrix(2, 4, vec![2.0f32, 4.0, 9.0, 12.0, 4.0, 8.0, 15.0, 20.0]).unwrap()),
        );
    }

    #[test]
    fn test_block_dequantize_differentiation() {
        // Dequantization is bilinear, so each element receives the gradient of its block scale and each scale the sum
        // of its block elements.
        let elements = Array::vector(vec![1.0f64, 2.0, 3.0, 4.0]).unwrap();
        let scales = Array::vector(vec![2.0f64, 3.0]).unwrap();
        assert_eq!(
            differentiate_at((elements.clone(), scales.clone())).value_and_gradient(|(elements, scales)| {
                BlockQuantizedValue::new(elements.clone(), scales.clone())
                    .block_dequantize([0], DataType::F64)?
                    .reduce(&[0], ReductionKind::Sum)
            }),
            Ok((
                Array::scalar(27.0f64).unwrap(),
                (Array::vector(vec![2.0f64, 2.0, 3.0, 3.0]).unwrap(), Array::vector(vec![3.0f64, 7.0]).unwrap()),
            )),
        );
        assert_eq!(
            differentiate_at((ArrayIrValue::Array(elements.clone()), ArrayIrValue::Array(scales.clone())))
                .value_and_gradient(|(elements, scales)| {
                    BlockQuantizedValue::new(elements.clone(), scales.clone())
                        .block_dequantize([0], DataType::F64)?
                        .reduce(&[0], ReductionKind::Sum)
                }),
            Ok((
                ArrayIrValue::Array(Array::scalar(27.0f64).unwrap()),
                (
                    ArrayIrValue::Array(Array::vector(vec![2.0f64, 2.0, 3.0, 3.0]).unwrap()),
                    ArrayIrValue::Array(Array::vector(vec![3.0f64, 7.0]).unwrap()),
                ),
            )),
        );
        check_gradient!(
            |elements, scales| BlockQuantizedValue::new(elements.clone(), scales.clone())
                .block_dequantize([0], DataType::F64)?
                .reduce(&[0], ReductionKind::Sum),
            at = elements.clone(),
            with = scales.clone(),
            step = 1e-5,
            tolerance = 1e-8,
        );
        check_gradient!(
            |scales, elements| BlockQuantizedValue::new(elements.clone(), scales.clone())
                .block_dequantize([0], DataType::F64)?
                .reduce(&[0], ReductionKind::Sum),
            at = scales,
            with = elements,
            step = 1e-5,
            tolerance = 1e-8,
        );
    }

    #[test]
    fn test_block_dequantize_differentiation_global_scale() {
        // The global scale scales both block gradients and receives the sum of the block products.
        let quantized = BlockQuantizedValue::new(
            Array::vector(vec![1.0f64, 2.0, 3.0, 4.0]).unwrap(),
            Array::vector(vec![2.0f64, 3.0]).unwrap(),
        )
        .with_global_scale(Array::scalar(5.0f64).unwrap());
        let expected_gradient = BlockQuantizedValue::new(
            Array::vector(vec![10.0f64, 10.0, 15.0, 15.0]).unwrap(),
            Array::vector(vec![15.0f64, 35.0]).unwrap(),
        )
        .with_global_scale(Array::scalar(27.0f64).unwrap());
        assert_eq!(
            differentiate_at(quantized.clone()).value_and_gradient(|quantized| {
                quantized.block_dequantize([0], DataType::F64)?.reduce(&[0], ReductionKind::Sum)
            }),
            Ok((Array::scalar(135.0f64).unwrap(), expected_gradient.clone())),
        );
        assert_eq!(
            differentiate_at(quantized.map_parameters(ArrayIrValue::Array).unwrap()).value_and_gradient(|quantized| {
                quantized.block_dequantize([0], DataType::F64)?.reduce(&[0], ReductionKind::Sum)
            }),
            Ok((
                ArrayIrValue::Array(Array::scalar(135.0f64).unwrap()),
                expected_gradient.map_parameters(ArrayIrValue::Array).unwrap(),
            )),
        );
    }

    #[test]
    fn test_block_dequantize_differentiation_manual_variation() {
        // Elements and block scales vary across devices, while the global scale is invariant. Its cotangent must sum
        // the contributions of both devices through the transpose of the variation inserted by multiplication.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharded = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let quantized = BlockQuantizedValue::new(
            ArrayIrValue::Array(Array::vector(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap()),
            ArrayIrValue::Array(Array::vector(vec![2.0f32, 3.0]).unwrap()),
        )
        .with_global_scale(ArrayIrValue::Array(Array::scalar(5.0f32).unwrap()));
        let (output, pullback) = differentiate_at(quantized)
            .vjp(|quantized| {
                let output = shard_map(
                    |quantized: BlockQuantizedValue<ProjectedValue<ArrayType, DomainTracer<EagerArrayIrContext>>>| {
                        quantized.block_dequantize([0], DataType::F32)
                    },
                    quantized.try_map_parameters(|value| {
                        ValueProjection::<ArrayType>::into_projected(value).map_err(ProgramError::from)
                    })?,
                    mesh.clone(),
                    BlockQuantizedValue::new(sharded.clone(), sharded.clone())
                        .with_global_scale(Sharding::replicated(mesh.clone(), 0)),
                    sharded.clone(),
                    ShardMapOptions::new(),
                )?;
                Ok::<_, ProgramError>(output.into_value())
            })
            .unwrap();
        let output_type = ArrayType::new_static(DataType::F32, [4]).with_sharding(sharded).unwrap();
        assert_eq!(
            output,
            ArrayIrValue::Array(Array::from_elements(output_type.clone(), &[10.0f32, 20.0, 45.0, 60.0]).unwrap()),
        );
        assert_eq!(
            pullback.apply_materialized(ArrayIrValue::Array(Array::from_elements(output_type, &[1.0f32; 4]).unwrap())),
            Ok(BlockQuantizedValue::new(
                ArrayIrValue::Array(Array::vector(vec![10.0f32, 10.0, 15.0, 15.0]).unwrap()),
                ArrayIrValue::Array(Array::vector(vec![15.0f32, 35.0]).unwrap()),
            )
            .with_global_scale(ArrayIrValue::Array(Array::scalar(27.0f32).unwrap()))),
        );
    }

    #[test]
    fn test_block_dequantize_sharding() {
        // Explicit placement of a non-block dimension is kept by the scale broadcast.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let element_type = ArrayType::new_static(DataType::F32, [2, 4])
            .with_sharding(
                Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])
                    .unwrap(),
            )
            .unwrap();
        let scale_type = ArrayType::new_static(DataType::F32, [2, 2])
            .with_sharding(
                Sharding::new(mesh, vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()]).unwrap(),
            )
            .unwrap();
        let elements = Array::from_elements::<f32>(element_type.clone(), &[1.0; 8]).unwrap();
        let scales = Array::from_elements::<f32>(scale_type, &[2.0, 3.0, 4.0, 5.0]).unwrap();
        let output = BlockQuantizedValue::new(elements.clone(), scales.clone())
            .block_dequantize([1], DataType::F32)
            .unwrap();
        assert_eq!(output.r#type().as_ref(), &element_type);
        assert_eq!(output.to_f64s(), vec![2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0]);
        assert_eq!(
            BlockQuantizedValue::new(ArrayIrValue::Array(elements), ArrayIrValue::Array(scales))
                .block_dequantize([1], DataType::F32),
            Ok(ArrayIrValue::Array(output)),
        );

        // Inside a manual region, the output keeps the variation of its varying elements and scales.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let element_type = ArrayType::new_static(DataType::F32, [4])
            .with_sharding(Sharding::replicated(mesh.clone(), 1).with_varying_manual_axes(["x"]).unwrap())
            .unwrap();
        let scale_type = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh, 1).with_varying_manual_axes(["x"]).unwrap())
            .unwrap();
        let elements = Array::from_elements::<f32>(element_type.clone(), &[1.0; 4]).unwrap();
        let scales = Array::from_elements::<f32>(scale_type, &[2.0, 3.0]).unwrap();
        let output = BlockQuantizedValue::new(elements.clone(), scales.clone())
            .block_dequantize([0], DataType::F32)
            .unwrap();
        assert_eq!(output.r#type().as_ref(), &element_type);
        assert_eq!(output.to_f64s(), vec![2.0, 2.0, 3.0, 3.0]);
        assert_eq!(
            BlockQuantizedValue::new(ArrayIrValue::Array(elements), ArrayIrValue::Array(scales))
                .block_dequantize([0], DataType::F32),
            Ok(ArrayIrValue::Array(output)),
        );
    }

    #[test]
    fn test_scaled_dot() {
        let dimensions = DotDimensionNumbers::matmul();
        let operation = ScaledDotOperation::new(dimensions.clone(), DataType::F32, true, false);

        // Operation identity, accessors, and formatting.
        assert_eq!(operation.name(), SCALED_DOT_OPERATION_NAME);
        assert_eq!(operation.dimensions(), &dimensions);
        assert_eq!(operation.accumulation_type(), DataType::F32);
        assert!(operation.has_lhs_scale());
        assert!(!operation.has_rhs_scale());
        assert_eq!(
            operation.to_string(),
            indoc! {"
                scaled_dot [
                    dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                    accumulation_type=f32,
                    lhs_scale=true,
                    rhs_scale=false,
                ]
            "}
            .trim_end(),
        );

        // Staging records the dimension numbers, the accumulation type, and the present scales as attributes.
        let (_, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |(lhs, rhs, lhs_scale, rhs_scale): (Tracer<_>, Tracer<_>, Tracer<_>, Tracer<_>)| {
                bind_scaled_dot(&lhs, &rhs, Some(&lhs_scale), Some(&rhs_scale), None, None)
            },
            (
                ArrayType::new_static(DataType::F8E4M3FN, [2, 4]),
                ArrayType::new_static(DataType::F8E5M2, [4, 3]),
                ArrayType::new_static(DataType::F8E8M0FNU, [2, 2]),
                ArrayType::new_static(DataType::F8E8M0FNU, [2, 3]),
            ),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f8e4m3fn[2, 4], %1:f8e5m2[4, 3], %2:f8e8m0fnu[2, 2], %3:f8e8m0fnu[2, 3] .
                let %4:f32[2, 3] = scaled_dot [
                    dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                    accumulation_type=f32,
                    lhs_scale=true,
                    rhs_scale=true,
                ] %0 %1 %2 %3
                in (%4)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_scaled_dot_operation_default_dimensions() {
        // The last left dimension contracts with the second-to-last right dimension, and all leading dimensions are
        // batching dimensions.
        assert_eq!(ScaledDotOperation::default_dimensions(2), Ok(DotDimensionNumbers::matmul()));
        assert_eq!(
            ScaledDotOperation::default_dimensions(4),
            Ok(DotDimensionNumbers::new(vec![3], vec![2], vec![0, 1], vec![0, 1])),
        );
        assert_eq!(
            ScaledDotOperation::default_dimensions(1),
            Err(TypeError::invalid(format!(
                "default `{SCALED_DOT_OPERATION_NAME}` dimension numbers require inputs of rank at least 2 but got \
                 rank 1",
            ))),
        );
    }

    #[test]
    fn test_scaled_dot_type_inference() {
        // Scales must have the rank of their element arrays and real element types, and their extents must divide the
        // element extents into blocks of at least two along the contracting dimensions and match them elsewhere.
        let dimensions = DotDimensionNumbers::new(vec![2, 3], vec![1, 2], vec![0], vec![0]);
        let lhs = ArrayType::new_static(DataType::F8E4M3FN, [2, 3, 4, 6]);
        let rhs = ArrayType::new_static(DataType::F8E5M2, [2, 4, 6, 5]);
        let lhs_scale = ArrayType::new_static(DataType::F8E8M0FNU, [2, 3, 2, 2]);
        let rhs_scale = ArrayType::new_static(DataType::F8E8M0FNU, [2, 2, 2, 5]);
        check_operation_type_inference!(
            operation = ScaledDotOperation::new(dimensions.clone(), DataType::BF16, true, true),
            cases = [
                {
                    input_types = [lhs.clone(), rhs.clone(), lhs_scale.clone(), rhs_scale.clone()],
                    output_types = [ArrayType::new_static(DataType::BF16, [2, 3, 5])],
                },
                {
                    input_types = [lhs.clone(), rhs.clone(), lhs_scale.clone()],
                    error = format!("`{SCALED_DOT_OPERATION_NAME}` expects 4 inputs but got 3"),
                },
                {
                    input_types = [
                        lhs.clone(),
                        rhs.clone(),
                        ArrayType::new_static(DataType::F8E8M0FNU, [2, 3, 2]),
                        rhs_scale.clone(),
                    ],
                    error = format!("`{SCALED_DOT_OPERATION_NAME}` inputs must have the same rank"),
                },
                {
                    input_types = [
                        lhs.clone(),
                        rhs.clone(),
                        lhs_scale.clone(),
                        ArrayType::new_static(DataType::Token, [2, 2, 2, 5]),
                    ],
                    error = format!(
                        "`{SCALED_DOT_OPERATION_NAME}` input 3 must have a real numeric or Boolean element type but \
                         got `token`",
                    ),
                },
                {
                    input_types = [
                        ArrayType::new_static(DataType::C64, [2, 3, 4, 6]),
                        rhs.clone(),
                        lhs_scale.clone(),
                        rhs_scale.clone(),
                    ],
                    error = format!(
                        "`{SCALED_DOT_OPERATION_NAME}` input 0 must have a real numeric or Boolean element type but \
                         got `c64`",
                    ),
                },
                {
                    input_types = [
                        ArrayType::new_static(DataType::Boolean, [2, 3, 4, 6]),
                        rhs.clone(),
                        lhs_scale.clone(),
                        rhs_scale.clone(),
                    ],
                    output_types = [ArrayType::new_static(DataType::BF16, [2, 3, 5])],
                },
                {
                    input_types = [
                        lhs.clone(),
                        ArrayType::new_static(DataType::F8E5M2, [2, 5, 6, 5]),
                        lhs_scale.clone(),
                        rhs_scale.clone(),
                    ],
                    error = format!(
                        "`{SCALED_DOT_OPERATION_NAME}` contracting dimension sizes do not match (left-hand side axis \
                         2, right-hand side axis 1)",
                    ),
                },
                {
                    input_types = [
                        lhs.clone(),
                        rhs.clone(),
                        ArrayType::new_static(DataType::F8E8M0FNU, [2, 1, 2, 2]),
                        rhs_scale.clone(),
                    ],
                    error = format!(
                        "`{SCALED_DOT_OPERATION_NAME}` left dimension 1 has size `3` but its scale has size `1`",
                    ),
                },
                {
                    input_types = [
                        lhs.clone(),
                        rhs.clone(),
                        ArrayType::new_static(DataType::F8E8M0FNU, [2, 3, 3, 2]),
                        rhs_scale.clone(),
                    ],
                    error = format!(
                        "`{SCALED_DOT_OPERATION_NAME}` left contracting dimension 2 has size 4, which is not \
                         divisible by its scale size 3",
                    ),
                },
                {
                    input_types = [
                        lhs.clone(),
                        rhs.clone(),
                        ArrayType::new_static(DataType::F8E8M0FNU, [2, 3, 0, 2]),
                        rhs_scale.clone(),
                    ],
                    error = format!(
                        "`{SCALED_DOT_OPERATION_NAME}` left contracting dimension 2 has an empty scale, but scale \
                         sizes must be positive",
                    ),
                },
                {
                    input_types = [
                        lhs.clone(),
                        rhs.clone(),
                        lhs_scale.clone(),
                        ArrayType::new_static(DataType::F8E8M0FNU, [2, 4, 2, 5]),
                    ],
                    error = format!(
                        "`{SCALED_DOT_OPERATION_NAME}` right contracting dimension 1 must be at least twice as large \
                         as its scale but has ratio 1",
                    ),
                },
            ],
        );

        // Without scales, the operation is a dot of the `bf16` element arrays at the accumulation type.
        check_operation_type_inference!(
            operation = ScaledDotOperation::new(dimensions.clone(), DataType::F64, false, false),
            cases = [{
                input_types = [lhs.clone(), rhs.clone()],
                output_types = [ArrayType::new_static(DataType::F64, [2, 3, 5])],
            }],
        );
        check_operation_type_inference!(
            operation = ScaledDotOperation::new(dimensions.clone(), DataType::F16, false, false),
            cases = [{
                input_types = [lhs.clone(), rhs.clone()],
                error = format!(
                    "`{SCALED_DOT_OPERATION_NAME}` input data type `bf16` cannot accumulate at data type `f16`",
                ),
            }],
        );
        check_operation_type_inference!(
            @reject @unreduced,
            operation = ScaledDotOperation::new(dimensions, DataType::BF16, true, true),
            input_types = [lhs, rhs, lhs_scale, rhs_scale],
        );

        // Ratios that involve a dynamic extent are asserted at runtime, but identical extents are rejected statically.
        let block = Dimension::Dynamic(DimensionVariable::new("block", DimensionBounds::new(1, Some(8)).unwrap()));
        let lhs = ArrayType::new(DataType::F32, Shape::new(vec![2.into(), block.clone()]));
        let rhs = ArrayType::new(DataType::F32, Shape::new(vec![block.clone(), 3.into()]));
        check_operation_type_inference!(
            operation = ScaledDotOperation::new(DotDimensionNumbers::matmul(), DataType::F32, true, false),
            cases = [
                {
                    input_types = [lhs.clone(), rhs.clone(), ArrayType::new_static(DataType::F32, [2, 1])],
                    output_types = [ArrayType::new_static(DataType::F32, [2, 3])],
                },
                {
                    input_types = [lhs.clone(), rhs, lhs],
                    error = format!(
                        "`{SCALED_DOT_OPERATION_NAME}` left contracting dimension 1 must be at least twice as large \
                         as its scale but both have size `block`",
                    ),
                },
            ],
        );
    }

    #[test]
    fn test_scaled_dot_type_inference_scale_placement() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let other = LogicalMesh::new(vec![MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let lhs = ArrayType::new_static(DataType::F32, [2, 4]);
        let rhs = ArrayType::new_static(DataType::F32, [4, 2]);
        let scale = ArrayType::new_static(DataType::F32, [2, 2]).with_sharding(Sharding::replicated(mesh, 2)).unwrap();

        // Even an invariant scale can place the whole product on a mesh. The other input must use the same one.
        check_operation_type_inference!(
            operation = ScaledDotOperation::new(DotDimensionNumbers::matmul(), DataType::F32, true, false),
            cases = [
                {
                    input_types = [lhs.clone(), rhs.clone(), scale.clone()],
                    output_types = [scale.clone()],
                },
                {
                    input_types = [lhs, rhs.with_sharding(Sharding::replicated(other, 2)).unwrap(), scale],
                    error = format!("`{SCALED_DOT_OPERATION_NAME}` input shardings must use the same mesh"),
                },
            ],
        );
    }

    #[test]
    fn test_scaled_dot_type_inference_manual_variation() {
        // Inside a manual region, all inputs must vary over the same manual axes, and the output varies over them too.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 2).with_varying_manual_axes(["x"]).unwrap();
        let lhs = ArrayType::new_static(DataType::F32, [2, 4]);
        let rhs = ArrayType::new_static(DataType::F32, [4, 2]);
        let scale = ArrayType::new_static(DataType::F32, [2, 2]).with_sharding(sharding.clone()).unwrap();
        check_operation_type_inference!(
            operation = ScaledDotOperation::new(DotDimensionNumbers::matmul(), DataType::F32, true, false),
            cases = [
                {
                    input_types = [lhs.clone(), rhs.clone(), scale.clone()],
                    error = format!(
                        "`{SCALED_DOT_OPERATION_NAME}` inputs must have matching varying manual axes; insert \
                         `parallel_vary` on the inputs that lack an axis, as `align_manual_variation` does",
                    ),
                },
                {
                    input_types = [
                        lhs.with_sharding(sharding.clone()).unwrap(),
                        rhs.with_sharding(sharding.clone()).unwrap(),
                        scale,
                    ],
                    output_types = [ArrayType::new_static(DataType::F32, [2, 2]).with_sharding(sharding).unwrap()],
                },
            ],
        );
    }

    #[test]
    fn test_scaled_dot_interpretation() {
        // Rank-2 inputs use the default dimension numbers, which contract the last left dimension with the first
        // right dimension. The two sides infer independent block sizes of two along different scale dimensions.
        let lhs = Array::matrix(2, 4, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        let rhs = Array::matrix(4, 3, (1..=12).map(|value| value as f32).collect()).unwrap();
        let lhs_scale = Array::matrix(2, 2, vec![1.0f32, 2.0, 0.5, 1.0]).unwrap();
        let rhs_scale = Array::matrix(2, 3, vec![1.0f32, 1.0, 1.0, 2.0, 2.0, 2.0]).unwrap();
        assert_eq!(
            bind_scaled_dot(&lhs, &rhs, Some(&lhs_scale), Some(&rhs_scale), None, Some(DataType::F32)),
            Ok(Array::matrix(2, 3, vec![253.0f32, 284.0, 315.0, 272.5, 308.0, 343.5]).unwrap()),
        );

        // Each scale is independently optional, and an absent scale is the multiplicative identity.
        assert_eq!(
            bind_scaled_dot(&lhs, &rhs, Some(&lhs_scale), None, None, Some(DataType::F32)),
            Ok(Array::matrix(2, 3, vec![131.0f32, 148.0, 165.0, 143.5, 164.0, 184.5]).unwrap()),
        );
        assert_eq!(
            bind_scaled_dot(&lhs, &rhs, None, None, None, Some(DataType::F32)),
            Ok(Array::matrix(2, 3, vec![70.0f32, 80.0, 90.0, 158.0, 184.0, 210.0]).unwrap()),
        );

        // The accumulation type is also the output type, so `bf16` accumulation returns `bf16` values.
        let product = bind_scaled_dot(&lhs, &rhs, None, None, None, Some(DataType::BF16)).unwrap();
        assert_eq!(product.r#type().into_owned(), ArrayType::new_static(DataType::BF16, [2, 3]));
        assert_eq!(product.to_f64s(), vec![70.0, 80.0, 90.0, 158.0, 184.0, 210.0]);

        // The type inference rule rejects invalid inputs before anything is evaluated.
        assert_eq!(
            bind_scaled_dot(&lhs, &rhs, Some(&rhs_scale), None, None, None),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{SCALED_DOT_OPERATION_NAME}` left contracting dimension 1 has size 4, which is not divisible by its \
                 scale size 3",
            )))),
        );

        // Both contracting dimensions of each side carry independent block sizes (two and three on the left), and every
        // scale value is repeated over its two-dimensional block.
        let lhs = Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [1, 2, 4, 6]), &[1.0; 48]).unwrap();
        let rhs = Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [1, 4, 6, 3]), &[1.0; 72]).unwrap();
        let lhs_scale = Array::from_elements::<f32>(
            ArrayType::new_static(DataType::F32, [1, 2, 2, 2]),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        )
        .unwrap();
        let rhs_scale =
            Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [1, 2, 2, 3]), &[1.0; 12]).unwrap();
        let dimensions = DotDimensionNumbers::new(vec![2, 3], vec![1, 2], vec![0], vec![0]);
        assert_eq!(
            bind_scaled_dot(&lhs, &rhs, Some(&lhs_scale), Some(&rhs_scale), Some(&dimensions), Some(DataType::F32)),
            Ok(Array::from_elements::<f32>(
                ArrayType::new_static(DataType::F32, [1, 2, 3]),
                &[60.0, 60.0, 60.0, 156.0, 156.0, 156.0],
            )
            .unwrap()),
        );
    }

    #[test]
    fn test_scaled_dot_interpretation_array_ir() {
        // Concrete array IR values contract their array members.
        let lhs = Array::matrix(2, 4, vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        let rhs = Array::matrix(4, 2, vec![1.0f32; 8]).unwrap();
        let lhs_scale = Array::matrix(2, 2, vec![1.0f32, 2.0, 0.5, 1.0]).unwrap();
        let expected = bind_scaled_dot(&lhs, &rhs, Some(&lhs_scale), None, None, Some(DataType::F32)).unwrap();
        let operation = ArrayIrOperation::Array(ArrayOperation::ScaledDot(ScaledDotOperation::new(
            DotDimensionNumbers::matmul(),
            DataType::F32,
            true,
            false,
        )));
        assert_eq!(
            EagerArrayIrContext::new().bind(
                operation,
                Vec::new(),
                &[ArrayIrValue::Array(lhs), ArrayIrValue::Array(rhs), ArrayIrValue::Array(lhs_scale)],
            ),
            Ok(vec![ArrayIrValue::Array(expected)]),
        );
    }

    #[test]
    fn test_scaled_dot_partial_evaluation() {
        check_operation_partial_evaluation!(
            operation = ScaledDotOperation::new(DotDimensionNumbers::inner_product(), DataType::F32, true, false),
            inputs = [
                Array::vector(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap(),
                Array::vector(vec![1.0f32; 4]).unwrap(),
                Array::vector(vec![2.0f32, 0.5]).unwrap(),
            ],
            expected = Array::scalar(9.5f32).unwrap(),
        );
    }

    #[test]
    fn test_scaled_dot_batching() {
        check_operation_batching!(
            @exact,
            operation = ScaledDotOperation::new(DotDimensionNumbers::inner_product(), DataType::F32, true, true),
            axis_size = 2,
            cases = [
                {
                    // Mapped scales keep one set of block scales per batch item, and replicated inputs are shared.
                    inputs = [
                        (
                            @mapped(axis = 0),
                            Array::matrix(2, 4, vec![1.0f32, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0]).unwrap(),
                        ),
                        (@replicated, Array::vector(vec![1.0f32; 4]).unwrap()),
                        (@mapped(axis = 1), Array::matrix(2, 2, vec![1.0f32, 2.0, 2.0, 1.0]).unwrap()),
                        (@replicated, Array::vector(vec![1.0f32, 1.0]).unwrap()),
                    ],
                    outputs = [(@mapped(axis = 0), Array::vector(vec![6.0f32, 13.0]).unwrap())],
                },
                {
                    inputs = [
                        (@replicated, Array::vector(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap()),
                        (@replicated, Array::vector(vec![1.0f32; 4]).unwrap()),
                        (@replicated, Array::vector(vec![2.0f32, 0.5]).unwrap()),
                        (@replicated, Array::vector(vec![1.0f32, 1.0]).unwrap()),
                    ],
                    outputs = [(@replicated, Array::scalar(9.5f32).unwrap())],
                },
            ],
        );

        // Existing batching dimensions shift past the new leading batching dimension.
        check_operation_batching!(
            @exact,
            operation = ScaledDotOperation::new(
                DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]),
                DataType::F32,
                true,
                false,
            ),
            axis_size = 2,
            cases = [{
                inputs = [
                    (
                        @mapped(axis = 0),
                        Array::from_elements::<f32>(
                            ArrayType::new_static(DataType::F32, [2, 1, 1, 4]),
                            &[1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0],
                        )
                        .unwrap(),
                    ),
                    (
                        @replicated,
                        Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [1, 4, 1]), &[1.0; 4])
                            .unwrap(),
                    ),
                    (
                        @mapped(axis = 0),
                        Array::from_elements::<f32>(
                            ArrayType::new_static(DataType::F32, [2, 1, 1, 2]),
                            &[1.0, 2.0, 2.0, 1.0],
                        )
                        .unwrap(),
                    ),
                ],
                outputs = [(
                    @mapped(axis = 0),
                    Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [2, 1, 1, 1]), &[6.0, 13.0])
                        .unwrap(),
                )],
            }],
        );
    }

    #[test]
    fn test_scaled_dot_batching_validation() {
        // Batching validates the original dimension numbers before shifting them past the new batching dimension.
        let input = ArrayBatch::new(Array::matrix(2, 1, vec![1.0f32, 2.0]).unwrap(), BatchAxis::new(0)).unwrap();
        let operation = ScaledDotOperation::new(
            DotDimensionNumbers::new(vec![usize::MAX], vec![0], Vec::new(), Vec::new()),
            DataType::F32,
            false,
            false,
        );
        assert_eq!(
            operation.batch(
                &BatchingContext::new(EagerContext::<Array>::new(), 2),
                &EmptyRegionDriver,
                &[input.clone(), input],
            ),
            Err(BatchingError::Type(TypeError::invalid(format!(
                "`{SCALED_DOT_OPERATION_NAME}` left-hand side dimension index out of bounds",
            )))),
        );

        // Mapped inputs must agree on the batch size.
        let lhs = ArrayBatch::new(Array::matrix(2, 4, vec![1.0f32; 8]).unwrap(), BatchAxis::new(0)).unwrap();
        let rhs = ArrayBatch::new(Array::matrix(3, 4, vec![1.0f32; 12]).unwrap(), BatchAxis::new(0)).unwrap();
        let operation = ScaledDotOperation::new(DotDimensionNumbers::inner_product(), DataType::F32, false, false);
        assert_eq!(
            operation.batch(&BatchingContext::new(EagerContext::<Array>::new(), 2), &EmptyRegionDriver, &[lhs, rhs]),
            Err(BatchingError::MismatchedBatchSizes { expected: 2, actual: 3 }),
        );
    }

    #[test]
    fn test_scaled_dot_differentiation() {
        // Scaled dot has no differentiation rule, so it rejects live tangents instead of treating its scales as
        // constants.
        let input = Array::vector(vec![1.0f32, 2.0]).unwrap();
        let dual = DifferentiationDual::new(input.clone(), input).unwrap();
        assert!(matches!(
            ScaledDotOperation::new(DotDimensionNumbers::inner_product(), DataType::F32, false, false).jvp(
                &DifferentiationContext::fused(EagerContext::<Array, ArrayOperation<Array>>::new()),
                &EmptyRegionDriver,
                &[dual.clone(), dual],
            ),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == format!("`{SCALED_DOT_OPERATION_NAME}` does not support differentiation"),
        ));
    }

    #[test]
    fn test_scaled_dot_member_interpretation() {
        // A right-only scale follows the two element arrays, and interpretation returns an array IR member.
        let operation = ScaledDotOperation::new(DotDimensionNumbers::inner_product(), DataType::F32, false, true);
        let context = EagerContext::<ArrayIrValue<Array>>::new();
        let inputs = [
            ArrayIrValue::Array(Array::vector(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap()),
            ArrayIrValue::Array(Array::vector(vec![1.0f32; 4]).unwrap()),
            ArrayIrValue::Array(Array::vector(vec![2.0f32, 3.0]).unwrap()),
        ];
        assert_eq!(
            operation.interpret_in_parent(&context, &EmptyRegionDriver, &inputs),
            Ok(vec![ArrayIrValue::Array(Array::scalar(27.0f32).unwrap())]),
        );

        // Validate the operation boundary before reading extents or evaluating array operations.
        assert_eq!(
            operation.interpret_in_parent(&context, &EmptyRegionDriver, &inputs[..2]),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{SCALED_DOT_OPERATION_NAME}` expects 3 inputs but got 2",
            )))),
        );
        assert_eq!(
            operation.interpret_in_parent(
                &context,
                &EmptyRegionDriver,
                &[inputs[0].clone(), inputs[1].clone(), inputs[1].clone()],
            ),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{SCALED_DOT_OPERATION_NAME}` right contracting dimension 0 must be at least twice as large as its \
                 scale but has ratio 1",
            )))),
        );
    }

    #[test]
    fn test_scaled_dot_member_interpretation_dynamic_extents() {
        // A dynamic scale extent is read at runtime, and the staged assertions validate the block size that it
        // implies before the scale is expanded and the dequantized values are contracted.
        let scale_extent = DimensionVariable::new("scale", DimensionBounds::new(0, Some(5)).unwrap());
        let operation = ScaledDotOperation::new(DotDimensionNumbers::inner_product(), DataType::F32, true, false);
        let (_, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |inputs: Vec<Tracer<_>>| operation.interpret_in_parent(&inputs[0].domain(), &EmptyRegionDriver, &inputs),
            vec![
                ArrayIrType::Array(ArrayType::new_static(DataType::F32, [8])),
                ArrayIrType::Array(ArrayType::new_static(DataType::F32, [8])),
                ArrayIrType::Array(ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(scale_extent)]))),
            ],
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {r#"
                lambda %0:f32[8], %1:f32[8], %2:f32[scale] .
                let %3:dimension<8> = constant [value=8]
                    %4:bf16[8] = convert_element_type [data_type=bf16] %0
                    %5:dimension<scale ∈ [0, 5)> = dimension_size [axis=0] %2
                    %6:dimension<0> = constant [value=0]
                    %7:dimension<1> = constant [value=1]
                    %8:bool[] = compare [direction=GreaterThan] %5 %6
                    () = assert [message="scale extent must be positive", labels=["scale"]] %8 %5
                    %9:dimension<max(scale, 1) ∈ [1, 5)> = dimension_max %5 %7
                    %10:dimension<8 % max(scale, 1) ∈ [0, 4)> = dimension_rem %3 %9
                    %11:bool[] = compare [direction=Equal] %10 %6
                    () = assert [
                        message="element extent must be divisible by scale extent",
                        labels=["elements", "scale"],
                    ] %11 %3 %5
                    %12:dimension<8 / max(scale, 1) ∈ [2, 9)> = dimension_div %3 %9
                    %13:dimension<2> = constant [value=2]
                    %14:bool[] = const true
                    %15:f32[scale, 8 / max(scale, 1)] = broadcast [output_axes=[0]] %2 %5 %12
                    %16:f32[8] = reshape %15 %3
                    %17:bf16[8] = convert_element_type [data_type=bf16] %16
                    %18:bf16[8] = mul %4 %17
                    %19:bf16[8] = convert_element_type [data_type=bf16] %1
                    %20:f32[] = dot [
                        dimensions=(lhs_contracting=[0], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        accumulation_type=f32,
                    ] %18 %19
                in (%20)
            "#}
            .trim_end(),
        );

        // Valid inputs dequantize with the observed block size and contract.
        let ones = ArrayIrValue::Array(Array::vector(vec![1.0f32; 8]).unwrap());
        assert_eq!(
            program.interpret(vec![
                ones.clone(),
                ones.clone(),
                ArrayIrValue::Array(Array::vector(vec![1.0f32, 2.0, 3.0, 4.0]).unwrap()),
            ]),
            Ok(vec![ArrayIrValue::Array(Array::scalar(20.0f32).unwrap())]),
        );

        // An empty scale reports the positivity assertion rather than a failed remainder or division, and a positive
        // scale extent that does not divide the element extent reports the divisibility assertion. Partially evaluating
        // the program with unknown inputs preserves both diagnostics.
        let evaluation = program
            .partially_evaluate(
                &program.input_types().into_owned().into_iter().map(PartialValue::Unknown).collect::<Vec<_>>(),
            )
            .unwrap();
        let scale = ArrayIrValue::Array(Array::vector(Vec::<f32>::new()).unwrap());
        let expected = ProgramError::from(AssertionError::Failed {
            message: "scale extent must be positive".to_string(),
            observations: vec![("scale".to_string(), "0".to_string())],
        });
        assert_eq!(program.interpret(vec![ones.clone(), ones.clone(), scale.clone()]), Err(expected.clone()));
        assert_eq!(
            evaluation.interpret(&EagerArrayIrContext::new(), &[ones.clone(), ones.clone(), scale]),
            Err(expected),
        );
        let scale = ArrayIrValue::Array(Array::vector(vec![1.0f32; 3]).unwrap());
        let expected = ProgramError::from(AssertionError::Failed {
            message: "element extent must be divisible by scale extent".to_string(),
            observations: vec![("elements".to_string(), "8".to_string()), ("scale".to_string(), "3".to_string())],
        });
        assert_eq!(program.interpret(vec![ones.clone(), ones.clone(), scale.clone()]), Err(expected.clone()));
        assert_eq!(evaluation.interpret(&EagerArrayIrContext::new(), &[ones.clone(), ones, scale]), Err(expected));
    }

    #[test]
    fn test_block_quantized_value_scaled_dot() {
        // Each global scale is optional and multiplies the contraction result, which defaults to `f32`.
        let lhs = BlockQuantizedValue::new(
            Array::matrix(1, 4, vec![1.0f32, 2.0, 3.0, 4.0]).unwrap(),
            Array::matrix(1, 2, vec![1.0f32, 2.0]).unwrap(),
        );
        let rhs = BlockQuantizedValue::new(
            Array::matrix(4, 1, vec![1.0f32; 4]).unwrap(),
            Array::matrix(2, 1, vec![3.0f32, 4.0]).unwrap(),
        );
        for (lhs_global_scale, rhs_global_scale, expected) in [
            (None, None, 65.0f32),
            (Some(2.0f64), None, 130.0),
            (None, Some(3.0f64), 195.0),
            (Some(2.0f64), Some(3.0f64), 390.0),
        ] {
            let lhs = BlockQuantizedValue {
                global_scale: lhs_global_scale.map(|scale| Array::scalar(scale).unwrap()),
                ..lhs.clone()
            };
            let rhs = BlockQuantizedValue {
                global_scale: rhs_global_scale.map(|scale| Array::scalar(scale).unwrap()),
                ..rhs.clone()
            };
            let expected = Array::matrix(1, 1, vec![expected]).unwrap();
            assert_eq!(lhs.scaled_dot(&rhs, None, None), Ok(expected.clone()));
            let lhs = lhs.map_parameters(ArrayIrValue::Array).unwrap();
            let rhs = rhs.map_parameters(ArrayIrValue::Array).unwrap();
            assert_eq!(lhs.scaled_dot(&rhs, None, None), Ok(ArrayIrValue::Array(expected)));
        }
    }

    #[test]
    fn test_block_quantized_value_scaled_dot_global_scale_precision() {
        // The primitive contraction is exactly `3`. A global scale at the midpoint above `1` in `bf16` must keep
        // its `f32` precision until the contraction result has been multiplied, instead of narrowing to `1` first.
        let lhs = BlockQuantizedValue::new(
            Array::matrix(1, 2, vec![3.0f32, 0.0]).unwrap(),
            Array::matrix(1, 1, vec![1.0f32]).unwrap(),
        );
        let rhs = BlockQuantizedValue::new(
            Array::matrix(2, 1, vec![1.0f32, 0.0]).unwrap(),
            Array::matrix(1, 1, vec![1.0f32]).unwrap(),
        );
        for (lhs_global_scale, rhs_global_scale, expected) in [
            (Some(1.003_906_3_f32), None, 3.015625f32),
            (None, Some(1.003_906_3_f32), 3.015625),
            (Some(1.003_906_3_f32), Some(1.003_906_3_f32), 3.03125),
        ] {
            let lhs = BlockQuantizedValue {
                global_scale: lhs_global_scale.map(|scale| Array::scalar(scale).unwrap()),
                ..lhs.clone()
            };
            let rhs = BlockQuantizedValue {
                global_scale: rhs_global_scale.map(|scale| Array::scalar(scale).unwrap()),
                ..rhs.clone()
            };
            let expected = Array::matrix(1, 1, vec![expected]).unwrap().convert_element_type(DataType::BF16).unwrap();
            assert_eq!(
                lhs.scaled_dot(&rhs, Some(&DotDimensionNumbers::matmul()), Some(DataType::BF16)),
                Ok(expected.clone()),
            );
            let lhs = lhs.map_parameters(ArrayIrValue::Array).unwrap();
            let rhs = rhs.map_parameters(ArrayIrValue::Array).unwrap();
            assert_eq!(
                lhs.scaled_dot(&rhs, Some(&DotDimensionNumbers::matmul()), Some(DataType::BF16)),
                Ok(ArrayIrValue::Array(expected)),
            );
        }
    }

    #[test]
    fn test_block_quantized_value_scaled_dot_grouped_global_scales() {
        // Grouped global scales multiply the output along the dimensions of their groups, which here are the batch and
        // the rows of the left side and the batch of the right side. The result equals the dot product of the
        // dequantized representations, for arrays and array IR values alike.
        let values = |shape: [usize; 3], cycle: &[f32]| {
            let count = shape.iter().product::<usize>();
            Array::from_elements::<f32>(
                ArrayType::new_static(DataType::F32, shape),
                &(0..count).map(|index| cycle[index % cycle.len()]).collect::<Vec<_>>(),
            )
            .unwrap()
        };
        let lhs =
            values([2, 2, 4], &[6.0, 1.0, 0.5, 2.0, 3.0]).block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN);
        let lhs = lhs.unwrap().with_global_scale(values([2, 2, 1], &[1.0, 2.0, 4.0, 0.5]));
        let rhs =
            values([2, 1, 4], &[1.0, 6.0, 2.0, 0.5, 3.0]).block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN);
        let rhs = rhs.unwrap().with_global_scale(values([2, 1, 1], &[8.0, 0.25]));
        let dimensions = DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![0]);
        let expected = lhs
            .block_dequantize([2], DataType::F32)
            .unwrap()
            .dot(&rhs.block_dequantize([2], DataType::F32).unwrap(), &dimensions)
            .unwrap();
        assert_eq!(expected.to_f64s(), vec![112.0, 660.0, 47.0, 4.1875]);
        assert_eq!(lhs.scaled_matmul(&rhs, None), Ok(expected.clone()));
        assert_eq!(
            lhs.clone()
                .map_parameters(ArrayIrValue::Array)
                .unwrap()
                .scaled_matmul(&rhs.clone().map_parameters(ArrayIrValue::Array).unwrap(), None),
            Ok(ArrayIrValue::Array(expected.clone())),
        );

        // The groups follow their dimensions when the batching dimension of the left side is not its leading one and
        // the contracting dimension of the right side is not its last one. The output lists the batch and then the
        // free dimensions of both sides, so it is unchanged. A rank-0 scale on one side still scales the whole output.
        let transpose = |quantized: &BlockQuantizedValue<Array>, permutation: [usize; 3]| {
            quantized.clone().try_map_parameters(|value| value.transpose(permutation.to_vec())).unwrap()
        };
        let transposed_lhs = transpose(&lhs, [1, 0, 2]);
        let transposed_rhs = transpose(&rhs, [0, 2, 1]);
        let dimensions = DotDimensionNumbers::new(vec![2], vec![1], vec![1], vec![0]);
        assert_eq!(transposed_lhs.scaled_dot(&transposed_rhs, Some(&dimensions), None), Ok(expected.clone()));
        let scaled_rhs = BlockQuantizedValue::new(transposed_rhs.elements.clone(), transposed_rhs.scales.clone())
            .with_global_scale(Array::scalar(2.0f32).unwrap());
        assert_eq!(
            transposed_lhs.scaled_dot(&scaled_rhs, Some(&dimensions), None).unwrap().to_f64s(),
            vec![28.0, 165.0, 376.0, 33.5],
        );
    }

    #[test]
    fn test_block_quantized_value_scaled_dot_validation() {
        let lhs = BlockQuantizedValue::new(
            Array::matrix(1, 4, vec![1.0f32; 4]).unwrap(),
            Array::matrix(1, 2, vec![1.0f32; 2]).unwrap(),
        );
        let rhs = BlockQuantizedValue::new(
            Array::matrix(4, 1, vec![1.0f32; 4]).unwrap(),
            Array::matrix(2, 1, vec![1.0f32; 2]).unwrap(),
        );
        // Global scales on either side must be real floating-point arrays that are scalars or grouped scales of
        // their elements, for arrays and array IR values alike.
        let invalid_lhs = lhs.clone().with_global_scale(Array::vector(vec![1.0f32]).unwrap());
        let expected = ProgramError::from(TypeError::invalid(format!(
            "`{SCALED_DOT_OPERATION_NAME}` left global scale must be a real floating-point array of rank 0 or with \
             the shape of the elements `f32[1, 4]` up to extents of one but got `f32[1]`",
        )));
        assert_eq!(invalid_lhs.scaled_dot(&rhs, None, None), Err(expected.clone()));
        let array_ir_rhs = rhs.clone().map_parameters(ArrayIrValue::Array).unwrap();
        let invalid_lhs = invalid_lhs.map_parameters(ArrayIrValue::Array).unwrap();
        assert_eq!(invalid_lhs.scaled_dot(&array_ir_rhs, None, None), Err(expected));
        let unscaled_rhs = rhs.clone();
        let invalid_rhs = rhs.with_global_scale(Array::scalar(1i32).unwrap());
        let expected = ProgramError::from(TypeError::invalid(format!(
            "`{SCALED_DOT_OPERATION_NAME}` right global scale must be a real floating-point array of rank 0 or with \
             the shape of the elements `f32[4, 1]` up to extents of one but got `i32[]`",
        )));
        assert_eq!(lhs.scaled_dot(&invalid_rhs, None, None), Err(expected.clone()));
        let array_ir_lhs = lhs.clone().map_parameters(ArrayIrValue::Array).unwrap();
        let invalid_rhs = invalid_rhs.map_parameters(ArrayIrValue::Array).unwrap();
        assert_eq!(array_ir_lhs.scaled_dot(&invalid_rhs, None, None), Err(expected));

        // A grouped global scale cannot vary along a contracting dimension of its side.
        let invalid_lhs = lhs.with_global_scale(Array::matrix(1, 4, vec![1.0f32; 4]).unwrap());
        let expected = ProgramError::from(TypeError::invalid(format!(
            "`{SCALED_DOT_OPERATION_NAME}` left global scale `f32[1, 4]` must have extent one along contracting \
             dimension 1",
        )));
        assert_eq!(invalid_lhs.scaled_dot(&unscaled_rhs, None, None), Err(expected.clone()));
        let invalid_lhs = invalid_lhs.map_parameters(ArrayIrValue::Array).unwrap();
        assert_eq!(invalid_lhs.scaled_dot(&array_ir_rhs, None, None), Err(expected));

        // Even with two global scales, invalid block shapes are rejected before their scalar product is staged.
        let (output_type, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |(lhs, rhs): (BlockQuantizedValue<Tracer<_>>, BlockQuantizedValue<Tracer<_>>)| {
                assert_eq!(
                    lhs.scaled_dot(&rhs, None, None),
                    Err(ProgramError::from(TypeError::invalid(format!(
                        "`{SCALED_DOT_OPERATION_NAME}` right contracting dimension 0 has size 4, which is not \
                         divisible by its scale size 3",
                    )))),
                );
                Ok(lhs.elements)
            },
            (
                BlockQuantizedValue::new(
                    ArrayType::new_static(DataType::F32, [1, 4]),
                    ArrayType::new_static(DataType::F32, [1, 2]),
                )
                .with_global_scale(ArrayType::scalar(DataType::F32)),
                BlockQuantizedValue::new(
                    ArrayType::new_static(DataType::F32, [4, 1]),
                    ArrayType::new_static(DataType::F32, [3, 1]),
                )
                .with_global_scale(ArrayType::scalar(DataType::F32)),
            ),
        )
        .unwrap();
        assert_eq!(output_type, ArrayType::new_static(DataType::F32, [1, 4]));
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[1, 4], %1:f32[1, 2], %2:f32[], %3:f32[4, 1], %4:f32[3, 1], %5:f32[] .
                in (%0)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_block_quantized_value_scaled_dot_dynamic_extents() {
        // A dynamic free extent of the left input becomes a dynamic output extent, to which the global scale product
        // is broadcast at runtime.
        let extent = Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::new(0, Some(3)).unwrap()));
        let input_types = (
            BlockQuantizedValue::new(
                ArrayIrType::Array(ArrayType::new(
                    DataType::F32,
                    Shape::new(vec![extent.clone(), Dimension::Static(4)]),
                )),
                ArrayIrType::Array(ArrayType::new(
                    DataType::F32,
                    Shape::new(vec![extent.clone(), Dimension::Static(2)]),
                )),
            )
            .with_global_scale(ArrayIrType::Array(ArrayType::scalar(DataType::F64))),
            BlockQuantizedValue::new(
                ArrayIrType::Array(ArrayType::new_static(DataType::F32, [4, 1])),
                ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2, 1])),
            )
            .with_global_scale(ArrayIrType::Array(ArrayType::scalar(DataType::F32))),
        );
        let (output_type, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |(lhs, rhs): (BlockQuantizedValue<Tracer<_>>, BlockQuantizedValue<Tracer<_>>)| {
                lhs.scaled_dot(&rhs, None, None)
            },
            input_types.clone(),
        )
        .unwrap();
        assert_eq!(
            output_type,
            ArrayIrType::Array(ArrayType::new(DataType::F32, Shape::new(vec![extent, Dimension::Static(1)]))),
        );

        // Global scales retain their promoted precision, and only the result's free extent is read at runtime.
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[n, 4], %1:f32[n, 2], %2:f64[], %3:f32[4, 1], %4:f32[2, 1], %5:f32[] .
                let %6:f64[] = mul %2 %5
                    %7:f32[n, 1] = scaled_dot [
                        dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                        accumulation_type=f32,
                        lhs_scale=true,
                        rhs_scale=true,
                    ] %0 %3 %1 %4
                    %8:dimension<n ∈ [0, 3)> = dimension_size [axis=0] %7
                    %9:dimension<1> = constant [value=1]
                    %10:f64[n, 1] = broadcast [output_axes=[]] %6 %8 %9
                    %11:f64[n, 1] = mul %7 %10
                    %12:f32[n, 1] = convert_element_type [data_type=f32] %11
                in (%12)
            "}
            .trim_end(),
        );
        let lhs = BlockQuantizedValue::new(
            ArrayIrValue::Array(Array::matrix(2, 4, vec![1.0f32, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0]).unwrap()),
            ArrayIrValue::Array(Array::matrix(2, 2, vec![2.0f32, 3.0, 2.0, 3.0]).unwrap()),
        )
        .with_global_scale(ArrayIrValue::Array(Array::scalar(2.0f64).unwrap()));
        let rhs = BlockQuantizedValue::new(
            ArrayIrValue::Array(Array::matrix(4, 1, vec![1.0f32; 4]).unwrap()),
            ArrayIrValue::Array(Array::matrix(2, 1, vec![4.0f32, 5.0]).unwrap()),
        )
        .with_global_scale(ArrayIrValue::Array(Array::scalar(3.0f32).unwrap()));

        // The dequantized first row is `[2, 4, 9, 12]`, whose dot product with `[4, 4, 5, 5]` is `129`. Both global
        // scales multiply it by six, and the second row doubles every element. Empty extents give empty outputs.
        assert_eq!(
            program.interpret((lhs, rhs.clone())),
            Ok(ArrayIrValue::Array(Array::matrix(2, 1, vec![774.0f32, 1548.0]).unwrap())),
        );
        let lhs = BlockQuantizedValue::new(
            ArrayIrValue::Array(Array::matrix(0, 4, Vec::<f32>::new()).unwrap()),
            ArrayIrValue::Array(Array::matrix(0, 2, Vec::<f32>::new()).unwrap()),
        )
        .with_global_scale(ArrayIrValue::Array(Array::scalar(2.0f64).unwrap()));
        assert_eq!(
            program.interpret((lhs, rhs)),
            Ok(ArrayIrValue::Array(Array::matrix(0, 1, Vec::<f32>::new()).unwrap())),
        );

        // A projected homogeneous call rejects the dynamic output before even multiplying its global scalars.
        let (_, rejected_program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |(lhs, rhs): (BlockQuantizedValue<Tracer<_>>, BlockQuantizedValue<Tracer<_>>)| {
                let lhs = lhs.try_map_parameters(|value| {
                    ValueProjection::<ArrayType>::into_projected(value).map_err(ProgramError::from)
                })?;
                let rhs = rhs.try_map_parameters(|value| {
                    ValueProjection::<ArrayType>::into_projected(value).map_err(ProgramError::from)
                })?;
                assert_eq!(
                    lhs.scaled_dot(&rhs, None, None),
                    Err(ProgramError::from(TypeError::invalid(format!(
                        "`{SCALED_DOT_OPERATION_NAME}` homogeneous global scaling requires a static output shape; \
                         use array IR values for dynamic extents",
                    )))),
                );
                Ok::<_, ProgramError>(lhs.elements.into_value())
            },
            input_types,
        )
        .unwrap();
        assert_eq!(
            rejected_program.to_string(),
            indoc! {"
                lambda %0:f32[n, 4], %1:f32[n, 2], %2:f64[], %3:f32[4, 1], %4:f32[2, 1], %5:f32[] .
                in (%0)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_block_quantized_value_scaled_dot_batching() {
        // Mapped left elements and global scale give each batch item its own contraction and global scaling, while the
        // left block scales and the right input are shared.
        let lhs = BlockQuantizedValue::new(
            Array::from_elements::<f32>(
                ArrayType::new_static(DataType::F32, [2, 1, 4]),
                &[1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0],
            )
            .unwrap(),
            Array::matrix(1, 2, vec![2.0f32, 3.0]).unwrap(),
        )
        .with_global_scale(Array::vector(vec![2.0f32, 4.0]).unwrap());
        let rhs = BlockQuantizedValue::new(
            Array::matrix(4, 1, vec![1.0f32; 4]).unwrap(),
            Array::matrix(2, 1, vec![4.0f32, 5.0]).unwrap(),
        )
        .with_global_scale(Array::scalar(3.0f32).unwrap());
        let axes = (
            BlockQuantizedValue::new(BatchAxis::new(0), BatchAxis::replicated()).with_global_scale(BatchAxis::new(0)),
            BlockQuantizedValue::new(BatchAxis::replicated(), BatchAxis::replicated())
                .with_global_scale(BatchAxis::replicated()),
        );
        let expected =
            Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [2, 1, 1]), &[774.0, 3096.0]).unwrap();
        assert_eq!(
            batch(
                |(lhs, rhs)| lhs.scaled_dot(&rhs, None, None),
                (lhs.clone(), rhs.clone()),
                axes.clone(),
                BatchAxis::new(0),
                2,
            ),
            Ok(expected.clone()),
        );
        assert_eq!(
            batch(
                |(lhs, rhs)| lhs.scaled_dot(&rhs, None, None),
                (lhs.map_parameters(ArrayIrValue::Array).unwrap(), rhs.map_parameters(ArrayIrValue::Array).unwrap()),
                axes,
                BatchAxis::new(0),
                None,
            ),
            Ok(ArrayIrValue::Array(expected)),
        );
    }

    #[test]
    fn test_block_quantized_value_scaled_dot_differentiation() {
        // The frontend inherits the rejection of differentiation by `ScaledDotOperation`.
        let lhs = BlockQuantizedValue::new(
            Array::matrix(1, 2, vec![3.0f32, 0.0]).unwrap(),
            Array::matrix(1, 1, vec![1.0f32]).unwrap(),
        );
        let rhs = BlockQuantizedValue::new(
            Array::matrix(2, 1, vec![1.0f32, 0.0]).unwrap(),
            Array::matrix(1, 1, vec![1.0f32]).unwrap(),
        );
        assert!(matches!(
            differentiate_at((lhs.clone(), rhs.clone())).vjp(|(lhs, rhs)| lhs.scaled_dot(&rhs, None, None)),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == format!("`{SCALED_DOT_OPERATION_NAME}` does not support differentiation"),
        ));
        assert!(matches!(
            differentiate_at((
                lhs.map_parameters(ArrayIrValue::Array).unwrap(),
                rhs.map_parameters(ArrayIrValue::Array).unwrap(),
            ))
            .vjp(|(lhs, rhs)| lhs.scaled_dot(&rhs, None, None)),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == format!("`{SCALED_DOT_OPERATION_NAME}` does not support differentiation"),
        ));
    }

    #[test]
    fn test_block_quantized_value_scaled_dot_manual_variation() {
        // Inside a manual region whose left rows vary over `x`, each device contracts its own rows with the invariant
        // right input and scales them by the invariant global scales.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharded_rows =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])
                .unwrap();
        let replicated_matrix = Sharding::replicated(mesh.clone(), 2);
        let replicated_scalar = Sharding::replicated(mesh.clone(), 0);
        let (output_type, program) = TracingContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::trace(
            |(lhs, rhs): (BlockQuantizedValue<Tracer<_>>, BlockQuantizedValue<Tracer<_>>)| {
                let lhs = lhs.try_map_parameters(|value| {
                    ValueProjection::<ArrayType>::into_projected(value).map_err(ProgramError::from)
                })?;
                let rhs = rhs.try_map_parameters(|value| {
                    ValueProjection::<ArrayType>::into_projected(value).map_err(ProgramError::from)
                })?;
                let output = shard_map(
                    |(lhs, rhs): (
                        BlockQuantizedValue<ProjectedValue<ArrayType, DomainTracer<EagerArrayIrContext>>>,
                        BlockQuantizedValue<ProjectedValue<ArrayType, DomainTracer<EagerArrayIrContext>>>,
                    )| lhs.scaled_dot(&rhs, None, None),
                    (lhs, rhs),
                    mesh.clone(),
                    (
                        BlockQuantizedValue::new(sharded_rows.clone(), replicated_matrix.clone())
                            .with_global_scale(replicated_scalar.clone()),
                        BlockQuantizedValue::new(replicated_matrix.clone(), replicated_matrix.clone())
                            .with_global_scale(replicated_scalar.clone()),
                    ),
                    sharded_rows.clone(),
                    ShardMapOptions::new(),
                )?;
                Ok::<_, ProgramError>(output.into_value())
            },
            (
                BlockQuantizedValue::new(
                    ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2, 4])),
                    ArrayIrType::Array(ArrayType::new_static(DataType::F32, [1, 2])),
                )
                .with_global_scale(ArrayIrType::Array(ArrayType::scalar(DataType::F32))),
                BlockQuantizedValue::new(
                    ArrayIrType::Array(ArrayType::new_static(DataType::F32, [4, 1])),
                    ArrayIrType::Array(ArrayType::new_static(DataType::F32, [2, 1])),
                )
                .with_global_scale(ArrayIrType::Array(ArrayType::scalar(DataType::F32))),
            ),
        )
        .unwrap();
        let expected_type = ArrayType::new_static(DataType::F32, [2, 1]).with_sharding(sharded_rows).unwrap();
        assert_eq!(output_type, ArrayIrType::Array(expected_type.clone()));

        // Only the left elements initially vary. The primitive aligns its other three inputs, and the final
        // multiplication separately varies the broadcast global scale instead of changing its descriptor alone.
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[2, 4], %1:f32[1, 2], %2:f32[], %3:f32[4, 1], %4:f32[2, 1], %5:f32[] .
                let %6:f32[2, 1][sharding={mesh<['x'=2:manual]>, [{'x'}, {}]}] = shard_map [
                    mesh=['x'=2:manual],
                    input_shardings=[\
                        {mesh<['x'=2:manual]>, [{'x'}, {}]}, \
                        {mesh<['x'=2:manual]>, [{}, {}]}, \
                        {mesh<['x'=2:manual]>, []}, \
                        {mesh<['x'=2:manual]>, [{}, {}]}, \
                        {mesh<['x'=2:manual]>, [{}, {}]}, \
                        {mesh<['x'=2:manual]>, []}],
                    output_shardings=[{mesh<['x'=2:manual]>, [{'x'}, {}]}],
                    manual_axes=['x'],
                    global_input_types=[\
                        f32[2, 4][sharding={mesh<['x'=2:manual]>, [{'x'}, {}]}], \
                        f32[1, 2][sharding={mesh<['x'=2:manual]>, [{}, {}]}], \
                        f32[][sharding={mesh<['x'=2:manual]>, []}], \
                        f32[4, 1][sharding={mesh<['x'=2:manual]>, [{}, {}]}], \
                        f32[2, 1][sharding={mesh<['x'=2:manual]>, [{}, {}]}], \
                        f32[][sharding={mesh<['x'=2:manual]>, []}]],
                    global_output_types=[f32[2, 1][sharding={mesh<['x'=2:manual]>, [{'x'}, {}]}]],
                ] %0 %1 %2 %3 %4 %5 [
                    body={
                        lambda \
                            %0:f32[1, 4][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}], \
                            %1:f32[1, 2][sharding={mesh<['x'=2:manual]>, [{}, {}]}], \
                            %2:f32[][sharding={mesh<['x'=2:manual]>, []}], \
                            %3:f32[4, 1][sharding={mesh<['x'=2:manual]>, [{}, {}]}], \
                            %4:f32[2, 1][sharding={mesh<['x'=2:manual]>, [{}, {}]}], \
                            %5:f32[][sharding={mesh<['x'=2:manual]>, []}] .
                        let %6:f32[][sharding={mesh<['x'=2:manual]>, []}] = mul %2 %5
                            %7:f32[4, 1][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = \
                                parallel_vary [axis_name=\"x\"] %3
                            %8:f32[1, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = \
                                parallel_vary [axis_name=\"x\"] %1
                            %9:f32[2, 1][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = \
                                parallel_vary [axis_name=\"x\"] %4
                            %10:f32[1, 1][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = \
                            scaled_dot [
                                dimensions=(lhs_contracting=[1], rhs_contracting=[0], lhs_batching=[], rhs_batching=[]),
                                accumulation_type=f32,
                                lhs_scale=true,
                                rhs_scale=true,
                            ] %0 %7 %8 %9
                            %11:f32[1, 1][sharding={mesh<['x'=2:manual]>, [{}, {}]}] = \
                                broadcast [\
                                    output_type=f32[1, 1][sharding={mesh<['x'=2:manual]>, [{}, {}]}], \
                                    output_axes=[]] %6
                            %12:f32[1, 1][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = \
                                parallel_vary [axis_name=\"x\"] %11
                            %13:f32[1, 1][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = mul %10 %12
                        in (%13)
                    },
                ]
                in (%6)
            "}
            .trim_end(),
        );
        let lhs = BlockQuantizedValue::new(
            ArrayIrValue::Array(Array::matrix(2, 4, vec![1.0f32, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0]).unwrap()),
            ArrayIrValue::Array(Array::matrix(1, 2, vec![2.0f32, 3.0]).unwrap()),
        )
        .with_global_scale(ArrayIrValue::Array(Array::scalar(2.0f32).unwrap()));
        let rhs = BlockQuantizedValue::new(
            ArrayIrValue::Array(Array::matrix(4, 1, vec![1.0f32; 4]).unwrap()),
            ArrayIrValue::Array(Array::matrix(2, 1, vec![4.0f32, 5.0]).unwrap()),
        )
        .with_global_scale(ArrayIrValue::Array(Array::scalar(3.0f32).unwrap()));
        assert_eq!(
            program.interpret((lhs, rhs)),
            Ok(ArrayIrValue::Array(Array::from_elements(expected_type, &[774.0f32, 1548.0]).unwrap())),
        );
    }

    #[test]
    fn test_block_quantized_value_scaled_matmul() {
        // Both inputs contract their last dimension and share their leading batch dimension, and the output defaults
        // to `f32`.
        let lhs = BlockQuantizedValue::new(
            Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [1, 1, 4]), &[1.0, 2.0, 3.0, 4.0])
                .unwrap(),
            Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [1, 1, 2]), &[1.0, 2.0]).unwrap(),
        );
        let rhs = BlockQuantizedValue::new(
            Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [1, 2, 4]), &[1.0; 8]).unwrap(),
            Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [1, 2, 2]), &[1.0, 1.0, 2.0, 2.0])
                .unwrap(),
        );
        assert_eq!(
            lhs.scaled_matmul(&rhs, None),
            Ok(Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [1, 1, 2]), &[17.0, 34.0]).unwrap()),
        );

        // Each side infers its own block size, so the right scale may use larger blocks than the left one.
        let coarse_rhs = BlockQuantizedValue::new(
            rhs.elements.clone(),
            Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [1, 2, 1]), &[3.0, 1.0]).unwrap(),
        );
        assert_eq!(
            lhs.scaled_matmul(&coarse_rhs, Some(DataType::F64)),
            Ok(Array::from_elements::<f64>(ArrayType::new_static(DataType::F64, [1, 1, 2]), &[51.0, 17.0]).unwrap()),
        );

        // Global scales multiply the product, for arrays and array IR values alike.
        let lhs = lhs.with_global_scale(Array::scalar(2.0f32).unwrap());
        let rhs = rhs.with_global_scale(Array::scalar(3.0f32).unwrap());
        let expected =
            Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [1, 1, 2]), &[102.0, 204.0]).unwrap();
        assert_eq!(lhs.scaled_matmul(&rhs, None), Ok(expected.clone()));
        let array_ir_lhs = lhs.clone().map_parameters(ArrayIrValue::Array).unwrap();
        let array_ir_rhs = rhs.clone().map_parameters(ArrayIrValue::Array).unwrap();
        assert_eq!(array_ir_lhs.scaled_matmul(&array_ir_rhs, None), Ok(ArrayIrValue::Array(expected)));

        // Element arrays of any other rank are rejected.
        let invalid = BlockQuantizedValue::new(
            Array::matrix(1, 4, vec![1.0f32; 4]).unwrap(),
            Array::matrix(1, 2, vec![1.0f32; 2]).unwrap(),
        );
        let expected = ProgramError::from(TypeError::invalid(format!("`{SCALED_MATMUL_NAME}` expects rank-3 inputs")));
        assert_eq!(invalid.scaled_matmul(&invalid, None), Err(expected.clone()));
        let invalid = invalid.map_parameters(ArrayIrValue::Array).unwrap();
        assert_eq!(invalid.scaled_matmul(&invalid, None), Err(expected.clone()));

        // The scale arrays must also have rank 3, even when both element arrays have the required layout.
        let invalid_rhs = BlockQuantizedValue { scales: Array::matrix(2, 2, vec![1.0f32; 4]).unwrap(), ..rhs };
        assert_eq!(lhs.scaled_matmul(&invalid_rhs, None), Err(expected.clone()));
        let invalid_rhs = invalid_rhs.map_parameters(ArrayIrValue::Array).unwrap();
        assert_eq!(array_ir_lhs.scaled_matmul(&invalid_rhs, None), Err(expected));
    }

    #[test]
    fn test_block_scale_format() {
        // Formats expose their parameters, and their largest unclipped value combines the largest element and scale.
        let format = BlockScaleFormat::new(4, DataType::F8E5M2, DataType::F8E8M0FNU);
        assert_eq!(format.block_size(), 4);
        assert_eq!(format.element_type(), DataType::F8E5M2);
        assert_eq!(format.scale_type(), DataType::F8E8M0FNU);
        assert!(!format.has_global_scale());
        assert_eq!(format.largest_unclipped_value(), Ok(57344.0 * 127.0f64.exp2()));

        // Only formats with `f8e4m3fn` scales use global scales, which bound their scales at `448` rather than `2^127`.
        let nvfp4 = BlockScaleFormat::nvfp4();
        assert_eq!(nvfp4, BlockScaleFormat::new(16, DataType::F4E2M1FN, DataType::F8E4M3FN));
        assert!(nvfp4.has_global_scale());
        assert_eq!(nvfp4.largest_unclipped_value(), Ok(2688.0));
        let mxfp8 = BlockScaleFormat::mxfp8();
        assert_eq!(mxfp8, BlockScaleFormat::new(32, DataType::F8E4M3FN, DataType::F8E8M0FNU));
        assert!(!mxfp8.has_global_scale());
        assert_eq!(mxfp8.largest_unclipped_value(), Ok(448.0 * 127.0f64.exp2()));
        let mxfp4 = BlockScaleFormat::mxfp4();
        assert_eq!(mxfp4, BlockScaleFormat::new(32, DataType::F4E2M1FN, DataType::F8E8M0FNU));
        assert!(!mxfp4.has_global_scale());
        assert_eq!(mxfp4.largest_unclipped_value(), Ok(6.0 * 127.0f64.exp2()));

        // Formats use the standard scale rule unless another one is selected, which changes nothing else.
        assert_eq!(nvfp4.scale_rule(), BlockScaleRule::Standard);
        let four_over_six = nvfp4.with_scale_rule(BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice));
        assert_eq!(four_over_six.scale_rule(), BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice));
        assert_eq!(four_over_six.with_scale_rule(BlockScaleRule::Standard), nvfp4);
        assert_ne!(four_over_six, nvfp4);

        // Only a linear scale maps the overall maximum to the full range of the format.
        let maximum = Array::scalar(1344.0f32).unwrap();
        assert_eq!(nvfp4.current_scale(&maximum).unwrap(), Array::scalar(0.5f32).unwrap());
        for format in [mxfp8, four_over_six] {
            assert_eq!(
                format.current_scale(&maximum),
                Err(ProgramError::from(TypeError::invalid("format does not use a current scalar global scale"))),
            );
        }
        assert_eq!(
            nvfp4.current_scale(&Array::vector(vec![1.0f32]).unwrap()),
            Err(ProgramError::from(TypeError::invalid(
                "current global scaling requires a scalar `f32` or `f64` maximum"
            ))),
        );

        // Construction does not validate formats, but element types without a grid have no largest value.
        assert_eq!(
            BlockScaleFormat::new(4, DataType::F16, DataType::F8E4M3FN).largest_unclipped_value(),
            Err(TypeError::invalid("unsupported block-scaled element data type `f16`")),
        );
    }

    #[test]
    fn test_block_scaled_dot_configuration() {
        // The initial input and gradient formats match, outputs are `f32`, global scales are provided, and none of
        // the options of the NVIDIA recipe are enabled.
        let dimensions = DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new());
        let (nvfp4, mxfp8, mxfp4) = (BlockScaleFormat::nvfp4(), BlockScaleFormat::mxfp8(), BlockScaleFormat::mxfp4());
        let configuration = BlockScaledDotConfiguration::new(dimensions.clone(), mxfp8);
        assert_eq!(configuration.dimensions(), &dimensions);
        assert_eq!(configuration.accumulation_type(), DataType::F32);
        assert_eq!(configuration.lhs_format(), mxfp8);
        assert_eq!(configuration.rhs_format(), mxfp8);
        assert_eq!(configuration.rhs_precision(), None);
        assert_eq!(configuration.gradient_format(), mxfp8);
        assert_eq!(configuration.global_scaling(), BlockScaledGlobalScaling::Provided);
        assert_eq!(BlockScaledGlobalScaling::default(), BlockScaledGlobalScaling::Provided);
        assert!(configuration.quantized_backward());
        assert!(!configuration.stochastic_gradient_rounding());
        assert!(!configuration.hadamard_transform());
        assert!(!configuration.tiled_rhs_scales());

        // Each builder sets the value that the corresponding accessor returns.
        let configuration = configuration
            .with_accumulation_type(DataType::BF16)
            .with_lhs_format(nvfp4)
            .with_rhs_format(mxfp4)
            .with_rhs_precision(DataType::BF16)
            .with_gradient_format(nvfp4)
            .with_global_scaling(BlockScaledGlobalScaling::Current)
            .with_quantized_backward(true)
            .with_stochastic_gradient_rounding(true)
            .with_hadamard_transform(true)
            .with_tiled_rhs_scales(true);
        assert_eq!(configuration.dimensions(), &dimensions);
        assert_eq!(configuration.accumulation_type(), DataType::BF16);
        assert_eq!(configuration.lhs_format(), nvfp4);
        assert_eq!(configuration.rhs_format(), mxfp4);
        assert_eq!(configuration.rhs_precision(), Some(DataType::BF16));
        assert_eq!(configuration.gradient_format(), nvfp4);
        assert_eq!(configuration.global_scaling(), BlockScaledGlobalScaling::Current);
        assert!(configuration.quantized_backward());
        assert!(configuration.stochastic_gradient_rounding());
        assert!(configuration.hadamard_transform());
        assert!(configuration.tiled_rhs_scales());

        // Unless overridden, the backward contractions are quantized exactly when the gradient format has no global
        // scale, regardless of the input formats.
        assert!(!BlockScaledDotConfiguration::new(dimensions.clone(), nvfp4).quantized_backward());
        assert!(BlockScaledDotConfiguration::new(dimensions.clone(), mxfp4).quantized_backward());
        assert!(
            !BlockScaledDotConfiguration::new(dimensions.clone(), mxfp8)
                .with_gradient_format(nvfp4)
                .quantized_backward(),
        );
        assert!(
            BlockScaledDotConfiguration::new(dimensions.clone(), nvfp4)
                .with_gradient_format(mxfp8)
                .quantized_backward(),
        );
        assert!(
            BlockScaledDotConfiguration::new(dimensions.clone(), nvfp4)
                .with_quantized_backward(true)
                .quantized_backward(),
        );
        assert!(
            !BlockScaledDotConfiguration::new(dimensions, mxfp8)
                .with_quantized_backward(false)
                .quantized_backward(),
        );
    }

    #[test]
    fn test_block_scaled_dot_configuration_gradient_format() {
        // Without an explicit gradient format, gradients use the left input format, together with its backward policy.
        let dimensions = DotDimensionNumbers::matmul();
        let (nvfp4, mxfp8, mxfp4) = (BlockScaleFormat::nvfp4(), BlockScaleFormat::mxfp8(), BlockScaleFormat::mxfp4());
        let configuration = BlockScaledDotConfiguration::new(dimensions.clone(), mxfp8).with_rhs_format(nvfp4);
        assert_eq!(configuration.gradient_format(), mxfp8);
        assert!(configuration.quantized_backward());
        let configuration = configuration.with_lhs_format(nvfp4);
        assert_eq!(configuration.gradient_format(), nvfp4);
        assert!(!configuration.quantized_backward());
        let configuration = configuration.with_lhs_format(mxfp4);
        assert_eq!(configuration.gradient_format(), mxfp4);
        assert!(configuration.quantized_backward());

        // An explicit gradient format is independent of input overrides and their builder order.
        let overridden = configuration.clone().with_gradient_format(nvfp4).with_lhs_format(mxfp8);
        assert_eq!(overridden.gradient_format(), nvfp4);
        assert!(!overridden.quantized_backward());
        assert_eq!(overridden, configuration.with_lhs_format(mxfp8).with_gradient_format(nvfp4));

        // The NVIDIA recipe sets its gradient format explicitly, so input format overrides keep `NVFP4` gradients.
        let recipe = BlockScaledDotConfiguration::nvfp4_training(dimensions)
            .with_lhs_format(mxfp8)
            .with_rhs_format(mxfp4);
        assert_eq!(recipe.gradient_format(), nvfp4);
        assert!(recipe.quantized_backward());
    }

    #[test]
    fn test_block_scaled_dot_configuration_nvfp4_training() {
        // The NVIDIA recipe quantizes all three contractions with `NVFP4` and current global scales, rounds gradients
        // stochastically, transforms the weight gradient inputs, and tiles the scales of the weight.
        let dimensions = DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new());
        let configuration = BlockScaledDotConfiguration::nvfp4_training(dimensions.clone());
        assert_eq!(
            configuration,
            BlockScaledDotConfiguration::new(dimensions, BlockScaleFormat::nvfp4())
                .with_gradient_format(BlockScaleFormat::nvfp4())
                .with_global_scaling(BlockScaledGlobalScaling::Current)
                .with_quantized_backward(true)
                .with_stochastic_gradient_rounding(true)
                .with_hadamard_transform(true)
                .with_tiled_rhs_scales(true),
        );
    }

    #[test]
    fn test_block_global_scale_scale() {
        let maximum = Array::scalar(0.0f32).unwrap();
        let scale = BlockScaleFormat::nvfp4().current_scale(&maximum).unwrap();
        assert_eq!(scale, Array::scalar(f32::MIN_POSITIVE).unwrap());
        assert_eq!(BlockGlobalScale::Provided(&scale).scale(), &scale);
        assert_eq!(BlockGlobalScale::Current { scale: &scale, maximum: &maximum }.scale(), &scale);
    }

    #[test]
    fn test_block_global_scale_maximum() {
        let maximum = Array::scalar(0.0f32).unwrap();
        let scale = BlockScaleFormat::nvfp4().current_scale(&maximum).unwrap();
        assert_eq!(BlockGlobalScale::Provided(&scale).maximum(), None);
        assert_eq!(BlockGlobalScale::Current { scale: &scale, maximum: &maximum }.maximum(), Some(&maximum));
    }

    #[test]
    fn test_block_scaled_dot() {
        // Every block of four contracting values contains `6`, so `NVFP4` scales are `1` and quantization is exact.
        let nvfp4 = BlockScaleFormat::new(4, DataType::F4E2M1FN, DataType::F8E4M3FN);
        let configuration = BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), nvfp4);
        let function = block_scaled_dot::<EagerArrayContext>(configuration.clone()).unwrap();
        assert_eq!(function.configuration(), &configuration);
        let lhs = Array::matrix(
            2,
            8,
            vec![6.0f32, 1.0, 0.5, 2.0, 3.0, 6.0, 1.5, 4.0, 1.0, 6.0, 2.0, 3.0, 6.0, 0.5, 1.0, 4.0],
        )
        .unwrap();
        let rhs = Array::matrix(
            8,
            3,
            vec![
                6.0f32, 1.0, 0.5, 1.0, 6.0, 1.0, 2.0, 1.0, 6.0, 3.0, 1.0, 2.0, 6.0, 2.0, 1.0, 1.0, 6.0, 1.0, 1.0, 3.0,
                1.0, 1.0, 4.0, 6.0,
            ],
        )
        .unwrap();
        let expected = lhs.dot(&rhs, &DotDimensionNumbers::matmul()).unwrap();
        assert_eq!(function.call(lhs.clone(), rhs.clone(), None, None, None, None), Ok(expected.clone()));

        // A provided global scale divides its input before quantization and multiplies the product afterwards, so a
        // doubled input with a global scale of `2` quantizes exactly and yields the doubled product.
        assert_eq!(
            function.call(
                lhs.mul(&Array::matrix(2, 8, vec![2.0f32; 16]).unwrap()).unwrap(),
                rhs.clone(),
                Some(Array::scalar(2.0f32).unwrap()),
                None,
                None,
                None,
            ),
            Ok(expected.mul(&Array::matrix(2, 3, vec![2.0f32; 6]).unwrap()).unwrap()),
        );

        // `MXFP8` contractions accumulate at the output type directly, unless `ScaledDotOperation` cannot accumulate at
        // it, as for `f16`, where they accumulate at the computation type and convert afterwards.
        let mxfp8 = BlockScaleFormat::new(4, DataType::F8E4M3FN, DataType::F8E8M0FNU);
        let function = block_scaled_dot::<EagerArrayContext>(
            BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), mxfp8)
                .with_accumulation_type(DataType::F64),
        )
        .unwrap();
        assert_eq!(
            function.call(lhs.clone(), rhs.clone(), None, None, None, None),
            Ok(expected.convert_element_type(DataType::F64).unwrap()),
        );
        let function = block_scaled_dot::<EagerArrayContext>(
            BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), mxfp8)
                .with_accumulation_type(DataType::F16),
        )
        .unwrap();
        assert_eq!(
            function.call(lhs.clone(), rhs.clone(), None, None, None, None),
            Ok(expected.convert_element_type(DataType::F16).unwrap()),
        );

        // `NVFP4` contractions accumulate at the computation type even without global scales and convert to the output
        // type afterwards, as in JAX (see `test_block_scaled_dot_staging`).
        let function = block_scaled_dot::<EagerArrayContext>(
            BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), nvfp4)
                .with_accumulation_type(DataType::BF16),
        )
        .unwrap();
        assert_eq!(
            function.call(lhs, rhs, None, None, None, None),
            Ok(expected.convert_element_type(DataType::BF16).unwrap()),
        );
    }

    #[test]
    fn test_block_scaled_dot_configuration_apply_hadamard_transform() {
        // Transforming the standard basis along the transformed dimension yields the transposed transform matrix, which
        // is `diag(s) · H / 4` for the Sylvester Hadamard matrix `H` and the sign vector of NVIDIA Transformer Engine.
        // The matrix is orthogonal.
        let basis = Array::from_elements::<f32>(
            ArrayType::new_static(DataType::F32, [1, 16, 16]),
            &(0..256).map(|index| if index % 17 == 0 { 1.0 } else { 0.0 }).collect::<Vec<_>>(),
        )
        .unwrap();
        let matrix = BlockScaledDotConfiguration::apply_hadamard_transform(&basis)
            .unwrap()
            .reshape(Shape::new(vec![Dimension::Static(16), Dimension::Static(16)]))
            .unwrap()
            .transpose(vec![1, 0])
            .unwrap();

        // Pin the recipe's sign vector independently of the implementation so that changing its signs fails this
        // comparison even if the transform remains orthogonal.
        let expected_signs: [f64; 16] =
            [1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0];
        let expected = (0..16)
            .flat_map(|row: u32| {
                (0..16u32).map(move |column| {
                    expected_signs[row as usize]
                        * if (row & column).count_ones().is_multiple_of(2) { 0.25 } else { -0.25 }
                })
            })
            .collect::<Vec<_>>();
        assert_eq!(matrix.to_f64s(), expected);
        let identity =
            matrix.dot(&matrix, &DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new())).unwrap();
        assert_eq!(
            identity.to_f64s(),
            (0..256).map(|index| if index % 17 == 0 { 1.0 } else { 0.0 }).collect::<Vec<_>>(),
        );

        // The transform therefore preserves products along the transformed dimension.
        let value = Array::from_elements::<f64>(
            ArrayType::new_static(DataType::F64, [1, 32, 2]),
            &(0..64).map(|index| (index as f64 * 0.53).sin()).collect::<Vec<_>>(),
        )
        .unwrap()
        .convert_element_type(DataType::F32)
        .unwrap();
        let transformed = BlockScaledDotConfiguration::apply_hadamard_transform(&value).unwrap();
        let dimensions = DotDimensionNumbers::new(vec![1], vec![1], vec![0], vec![0]);
        assert_abs_diff_eq!(
            transformed.dot(&transformed, &dimensions).unwrap(),
            value.dot(&value, &dimensions).unwrap(),
            epsilon = 1e-5,
        );
    }

    #[test]
    fn test_block_scaled_dot_mixed_formats_global_scale_precision() {
        // With an MX left format the contraction accumulates at `bf16`. The right global scale stays at `f32` until
        // it multiplies the exact contraction result `3`, and only then does the final conversion round the product.
        let mxfp8 = BlockScaleFormat::new(2, DataType::F8E4M3FN, DataType::F8E8M0FNU);
        let nvfp4 = BlockScaleFormat::new(2, DataType::F4E2M1FN, DataType::F8E4M3FN);
        let function = block_scaled_dot::<EagerArrayContext>(
            BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), mxfp8)
                .with_rhs_format(nvfp4)
                .with_accumulation_type(DataType::BF16),
        )
        .unwrap();
        assert_eq!(
            function.call(
                Array::matrix(1, 2, vec![0.5f32, 0.0]).unwrap(),
                Array::matrix(2, 1, vec![6.0234375f32, 0.0]).unwrap(),
                None,
                Some(Array::scalar(1.003_906_3_f32).unwrap()),
                None,
                None,
            ),
            Ok(Array::matrix(1, 1, vec![3.015625f32]).unwrap().convert_element_type(DataType::BF16).unwrap()),
        );
    }

    #[test]
    fn test_block_scaled_dot_dimension_numbers() {
        // Several contracting dimensions, listed in different orders on both sides, merge into one blocked dimension,
        // and batching dimensions need not lead. Every value is `±6`, so every block scale is `1` and quantization is
        // exact, and the gradients restore the input layouts and data types.
        let dimensions = DotDimensionNumbers::new(vec![3, 1], vec![0, 2], vec![0], vec![1]);
        let nvfp4 = BlockScaleFormat::new(4, DataType::F4E2M1FN, DataType::F8E4M3FN);
        let function = block_scaled_dot::<EagerArrayContext>(
            BlockScaledDotConfiguration::new(dimensions.clone(), nvfp4).with_accumulation_type(DataType::BF16),
        )
        .unwrap();
        let signs = |shape: &[usize], phase: f64| {
            let count = shape.iter().product::<usize>();
            Array::from_elements::<f64>(
                ArrayType::new_static(DataType::F64, shape.to_vec()),
                &(0..count)
                    .map(|index| if (index as f64 * 1.7 + phase).sin() < 0.0 { -6.0 } else { 6.0 })
                    .collect::<Vec<_>>(),
            )
            .unwrap()
            .convert_element_type(DataType::BF16)
            .unwrap()
        };
        let lhs = signs(&[3, 4, 2, 2], 0.3);
        let rhs = signs(&[2, 3, 4, 5], 0.9);
        let seed = signs(&[3, 2, 5], 1.4);
        let (output, pullback) = differentiate_at((lhs.clone(), rhs.clone()))
            .vjp(|(lhs, rhs)| function.call(lhs, rhs, None, None, None, None))
            .unwrap();
        let (expected_output, expected_pullback) =
            differentiate_at((lhs, rhs)).vjp(|(lhs, rhs)| lhs.dot(&rhs, &dimensions)).unwrap();
        assert_eq!(output, expected_output);
        let (lhs_cotangent, rhs_cotangent) = pullback.apply_materialized(seed.clone()).unwrap();
        assert_eq!(lhs_cotangent.r#type().data_type(), DataType::BF16);
        assert_eq!((lhs_cotangent, rhs_cotangent), expected_pullback.apply_materialized(seed).unwrap());
    }

    #[test]
    fn test_block_scaled_dot_validation() {
        // Configurations are validated when the function is created.
        let nvfp4 = BlockScaleFormat::new(4, DataType::F4E2M1FN, DataType::F8E4M3FN);
        let configuration = BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), nvfp4);
        assert!(matches!(
            block_scaled_dot::<EagerArrayContext>(configuration.clone().with_lhs_format(BlockScaleFormat::new(
                4,
                DataType::F16,
                DataType::F8E4M3FN,
            ))),
            Err(error) if error == ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` left format does not support element data type `f16`",
            ))),
        ));
        assert!(matches!(
            block_scaled_dot::<EagerArrayContext>(configuration.clone().with_rhs_format(BlockScaleFormat::new(
                4,
                DataType::F4E2M1FN,
                DataType::F32,
            ))),
            Err(error) if error == ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` right format does not support scale data type `f32`",
            ))),
        ));
        assert!(matches!(
            block_scaled_dot::<EagerArrayContext>(configuration.clone().with_gradient_format(BlockScaleFormat::new(
                1,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
            ))),
            Err(error) if error == ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` gradient format block size must be at least 2 but got 1",
            ))),
        ));
        assert!(matches!(
            block_scaled_dot::<EagerArrayContext>(configuration.clone().with_accumulation_type(DataType::I32)),
            Err(error) if error == ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` accumulation type must be one of `bf16`, `f16`, `f32`, and `f64` but \
                 got `i32`",
            ))),
        ));
        assert!(matches!(
            block_scaled_dot::<EagerArrayContext>(configuration.clone().with_rhs_precision(DataType::I32)),
            Err(error) if error == ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` right-hand side precision must be one of `bf16`, `f16`, `f32`, and `f64` \
                 but got `i32`",
            ))),
        ));
        assert!(matches!(
            block_scaled_dot::<EagerArrayContext>(configuration.clone().with_tiled_rhs_scales(true)),
            Err(error) if error == ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` stochastic gradient rounding, Hadamard transforms, and tiled right scales \
                 require quantized backward contractions",
            ))),
        ));
        assert!(matches!(
            block_scaled_dot::<EagerArrayContext>(
                configuration.clone().with_quantized_backward(true).with_hadamard_transform(true),
            ),
            Err(error) if error == ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` Hadamard transforms of formats with global scales require current global \
                 scaling",
            ))),
        ));

        assert!(matches!(
            block_scaled_dot::<EagerArrayContext>(
                configuration.clone().with_lhs_format(nvfp4.with_scale_rule(BlockScaleRule::RoundUp)),
            ),
            Err(error) if error == ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` round up scales require `f8e8m0fnu` scales but got `f8e4m3fn` scales",
            ))),
        ));

        let (lhs, rhs) = (cyclic_matrix(4, 8, &[1.0]), cyclic_matrix(8, 4, &[1.0]));
        let invalid_dimensions = block_scaled_dot::<EagerArrayContext>(BlockScaledDotConfiguration::new(
            DotDimensionNumbers::new(vec![1], vec![2], Vec::new(), Vec::new()),
            nvfp4,
        ))
        .unwrap();
        assert_eq!(
            invalid_dimensions.call(lhs.clone(), rhs.clone(), None, Some(cyclic_matrix(1, 1, &[1.0])), None, None),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` right-hand side dimension index out of bounds",
            )))),
        );

        let tiled = block_scaled_dot::<EagerArrayContext>(
            configuration
                .clone()
                .with_rhs_format(nvfp4.with_scale_rule(BlockScaleRule::Nvfp4 {
                    global_scaling: Nvfp4GlobalScaling::PerGroup,
                    scale_selection: Nvfp4ScaleSelection::Six,
                }))
                .with_quantized_backward(true)
                .with_tiled_rhs_scales(true),
        )
        .unwrap();
        assert_eq!(
            tiled.call(lhs.clone(), rhs.clone(), None, Some(cyclic_matrix(1, 4, &[1.0])), None, None),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` tiled `NVFP4` group maxima may vary only along the batching \
                 dimensions of the right-hand side input but got `f32[1, 4]`",
            )))),
        );

        // Grouped global scales follow the groups of an input, which the cotangent does not have. The quantized
        // backward contractions of the original inputs would contract the dimensions along which they vary, which
        // only differentiation rejects.
        let quantized =
            block_scaled_dot::<EagerArrayContext>(configuration.clone().with_quantized_backward(true)).unwrap();
        assert_eq!(
            quantized.call(lhs.clone(), rhs.clone(), None, None, Some(cyclic_matrix(4, 1, &[1.0])), None),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` gradient global scale must be a rank-0 array but got `f32[4, 1]`",
            )))),
        );
        let (_, pullback) = differentiate_at((lhs, rhs))
            .with_captures(cyclic_matrix(4, 1, &[1.0]))
            .vjp(|(lhs, rhs), lhs_global_scale| quantized.call(lhs, rhs, Some(lhs_global_scale), None, None, None))
            .unwrap();
        assert_eq!(
            pullback.apply_materialized(cyclic_matrix(4, 4, &[1.0])),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` grouped global scales with quantized backward contractions require \
                 quantized residuals",
            )))),
        );

        // Calls validate the contracting extent, global scales, random states, and input types.
        let function = block_scaled_dot::<EagerArrayContext>(configuration).unwrap();
        let lhs = cyclic_matrix(2, 8, &[1.0]);
        let rhs = cyclic_matrix(8, 3, &[1.0]);
        assert_eq!(
            function.call(cyclic_matrix(2, 6, &[1.0]), cyclic_matrix(6, 3, &[1.0]), None, None, None, None),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` contracting extent 6 is not a positive multiple of block size 4",
            )))),
        );
        assert_eq!(
            function.call(lhs.clone(), rhs.clone(), Some(Array::vector(vec![1.0f32]).unwrap()), None, None, None),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` left global scale must have rank 0 or the shape of its input `f32[2, 8]` \
                 up to extents of one, with extent one along its contracting dimensions, but got `f32[1]`",
            )))),
        );
        assert_eq!(
            function.call(lhs.clone(), rhs.clone(), None, Some(cyclic_matrix(8, 1, &[1.0])), None, None),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` right global scale must have rank 0 or the shape of its input `f32[8, 3]` \
                 up to extents of one, with extent one along its contracting dimensions, but got `f32[8, 1]`",
            )))),
        );
        assert_eq!(
            function.call(lhs.clone(), rhs.clone(), None, None, Some(Array::scalar(1i32).unwrap()), None),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` gradient global scale must be a real floating-point array but got `i32[]`",
            )))),
        );
        assert_eq!(
            function.call(
                lhs.clone(),
                rhs.clone(),
                None,
                None,
                None,
                Some(RandomState::from_seed(RandomAlgorithm::ThreeFry, 1).unwrap()),
            ),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` random generator states require stochastic gradient rounding",
            )))),
        );
        assert_eq!(
            function.call(Array::matrix(2, 8, vec![1i32; 16]).unwrap(), rhs.clone(), None, None, None, None),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` left input must have a real floating-point element type but got `i32`",
            )))),
        );
        let current = block_scaled_dot::<EagerArrayContext>(
            BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), nvfp4)
                .with_global_scaling(BlockScaledGlobalScaling::Current),
        )
        .unwrap();
        assert_eq!(
            current.call(lhs.clone(), rhs.clone(), None, Some(Array::scalar(1.0f32).unwrap()), None, None),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` right global scale requires provided global scaling and a format with \
                 `f8e4m3fn` scales",
            )))),
        );
        let four_over_six = block_scaled_dot::<EagerArrayContext>(BlockScaledDotConfiguration::new(
            DotDimensionNumbers::matmul(),
            nvfp4.with_scale_rule(BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice)),
        ))
        .unwrap();
        assert_eq!(
            four_over_six.call(lhs.clone(), rhs.clone(), Some(Array::scalar(1.0f32).unwrap()), None, None, None),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` left global scale does not apply to `Nvfp4GlobalScaling::PerSlice`, \
                 which computes its own global scales",
            )))),
        );

        // Gradient global scales require quantized backward contractions, and random states must have a generator
        // state type.
        assert_eq!(
            function.call(lhs.clone(), rhs.clone(), None, None, Some(Array::scalar(1.0f32).unwrap()), None),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` gradient global scales require quantized backward contractions",
            )))),
        );
        let rounding = block_scaled_dot::<EagerArrayContext>(
            BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), nvfp4)
                .with_quantized_backward(true)
                .with_stochastic_gradient_rounding(true),
        )
        .unwrap();
        let invalid_state = RandomState::new(Array::vector(vec![1u32, 0]).unwrap());
        assert_eq!(
            rounding.call(lhs.clone(), rhs.clone(), None, None, None, Some(invalid_state)),
            Err(ProgramError::from(TypeError::invalid(
                "random generator states must have type `u64[2]` (i.e., for `three_fry`) or `u64[3]` (i.e., for \
                 `philox`) but got `u32[2]`",
            ))),
        );

        // Extents that only backward contractions block are validated when differentiating.
        let mxfp8 = BlockScaleFormat::new(4, DataType::F8E4M3FN, DataType::F8E8M0FNU);
        let function = block_scaled_dot::<EagerArrayContext>(BlockScaledDotConfiguration::new(
            DotDimensionNumbers::matmul(),
            mxfp8,
        ))
        .unwrap();
        assert_eq!(
            function.call(lhs.clone(), rhs.clone(), None, None, None, None),
            Ok(Array::matrix(2, 3, vec![8.0f32; 6]).unwrap()),
        );
        let (_, pullback) = differentiate_at((lhs, rhs))
            .vjp(|(lhs, rhs)| function.call(lhs, rhs, None, None, None, None))
            .unwrap();
        assert_eq!(
            pullback.apply_materialized(cyclic_matrix(2, 3, &[1.0])),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` right free extent 3 is not a positive multiple of block size 4",
            )))),
        );
    }

    #[test]
    fn test_block_scaled_dot_validation_gradient_format() {
        // Validation uses the gradient format that the configuration resolves to, including an inherited one.
        let nvfp4 = BlockScaleFormat::new(4, DataType::F4E2M1FN, DataType::F8E4M3FN);
        let mxfp8 = BlockScaleFormat::new(2, DataType::F8E4M3FN, DataType::F8E8M0FNU);
        let configuration =
            BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), nvfp4).with_lhs_format(mxfp8);

        // Neither Hadamard input uses a global scale after the left format changes to `MXFP8`.
        assert_eq!(
            block_scaled_dot::<EagerArrayContext>(configuration.clone().with_hadamard_transform(true))
                .map(|function| function.configuration().gradient_format()),
            Ok(mxfp8),
        );
        let function = block_scaled_dot::<EagerArrayContext>(configuration).unwrap();
        assert_eq!(
            function.call(
                cyclic_matrix(2, 4, &[6.0]),
                cyclic_matrix(4, 4, &[1.0]),
                None,
                None,
                Some(Array::scalar(1.0f32).unwrap()),
                None,
            ),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` gradient global scale requires provided global scaling and a format with \
                 `f8e4m3fn` scales",
            )))),
        );

        // An inherited `NVFP4` gradient format accepts a provided gradient global scale.
        let function = block_scaled_dot::<EagerArrayContext>(
            BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), mxfp8)
                .with_lhs_format(nvfp4)
                .with_quantized_backward(true),
        )
        .unwrap();
        assert_eq!(
            function.call(
                cyclic_matrix(2, 4, &[6.0]),
                cyclic_matrix(4, 4, &[1.0]),
                None,
                None,
                Some(Array::scalar(1.0f32).unwrap()),
                None,
            ),
            Ok(cyclic_matrix(2, 4, &[24.0])),
        );

        // The inherited block size applies to the output cotangent's right free extent during differentiation.
        let function = block_scaled_dot::<EagerArrayContext>(
            BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), mxfp8)
                .with_lhs_format(BlockScaleFormat::new(4, DataType::F8E4M3FN, DataType::F8E8M0FNU)),
        )
        .unwrap();
        let (_, pullback) = differentiate_at((cyclic_matrix(4, 4, &[1.0]), cyclic_matrix(4, 2, &[1.0])))
            .vjp(|(lhs, rhs)| function.call(lhs, rhs, None, None, None, None))
            .unwrap();
        assert_eq!(
            pullback.apply_materialized(cyclic_matrix(4, 2, &[1.0])),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` right free extent 2 is not a positive multiple of block size 4",
            )))),
        );
    }

    #[test]
    fn test_block_scaled_dot_staging() {
        // The primal converts the inputs to `f32`, normalizes them to `[batch, free, contracting]` layouts, quantizes
        // both, and contracts them at `f32` before converting the result to the `bf16` accumulation type.
        let nvfp4 = BlockScaleFormat::new(4, DataType::F4E2M1FN, DataType::F8E4M3FN);
        let function = block_scaled_dot::<EagerArrayContext>(
            BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), nvfp4)
                .with_accumulation_type(DataType::BF16),
        )
        .unwrap();
        let (output_type, program) = DomainTracingContext::<EagerArrayContext>::trace(
            |(lhs, rhs)| function.call(lhs, rhs, None, None, None, None),
            (ArrayType::new_static(DataType::BF16, [2, 8]), ArrayType::new_static(DataType::BF16, [8, 4])),
        )
        .unwrap();
        assert_eq!(output_type, ArrayType::new_static(DataType::BF16, [2, 4]));
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:bf16[2, 8], %1:bf16[8, 4] .
                let %2:bf16[2, 4] = composite [name=\"block_scaled_dot\"] %0 %1 [
                    primal={
                        lambda %0:bf16[2, 8], %1:bf16[8, 4] .
                        let %2:f32[2, 8] = convert_element_type [data_type=f32] %0
                            %3:f32[1, 2, 8] = reshape [shape=[1, 2, 8]] %2
                            %4:f32[8, 4] = convert_element_type [data_type=f32] %1
                            %5:f32[4, 8] = transpose [permutation=[1, 0]] %4
                            %6:f32[1, 4, 8] = reshape [shape=[1, 4, 8]] %5
                            %7:f32[1, 2, 2, 4] = reshape [shape=[1, 2, 2, 4]] %3
                            %8:f32[1, 2, 2, 4] = abs %7
                            %9:f32[1, 2, 2] = reduce [kind=max, axes=[3]] %8
                            %10:f32[] = constant [value=6.0]
                            %11:f32[1, 2, 2] = broadcast [output_type=f32[1, 2, 2], output_axes=[]] %10
                            %12:f64[1, 2, 2] = convert_element_type [data_type=f64] %9
                            %13:f64[1, 2, 2] = convert_element_type [data_type=f64] %11
                            %14:f64[1, 2, 2] = div %12 %13
                            %15:f64[] = constant [value=-3.4028234663852886e38]
                            %16:f64[] = constant [value=3.4028234663852886e38]
                            %17:f64[1, 2, 2] = clamp %15 %14 %16
                            %18:f32[1, 2, 2] = convert_element_type [data_type=f32] %17
                            %19:f32[] = constant [value=0.001953125]
                            %20:f32[] = constant [value=448.0]
                            %21:f32[1, 2, 2] = clamp %19 %18 %20
                            %22:u32[1, 2, 2] = convert_element_type [data_type=u32, bitcast=true] %21
                            %23:f32[] = constant [value=inf]
                            %24:f32[1, 2, 2] = broadcast [output_type=f32[1, 2, 2], output_axes=[]] %23
                            %25:u32[1, 2, 2] = convert_element_type [data_type=u32, bitcast=true] %24
                            %26:u32[1, 2, 2] = and %22 %25
                            %27:f32[1, 2, 2] = convert_element_type [data_type=f32, bitcast=true] %26
                            %28:f32[] = constant [value=0.015625]
                            %29:f32[1, 2, 2] = broadcast [output_type=f32[1, 2, 2], output_axes=[]] %28
                            %30:f32[] = constant [value=inf]
                            %31:f32[1, 2, 2] = broadcast [output_type=f32[1, 2, 2], output_axes=[]] %30
                            %32:f32[1, 2, 2] = clamp %29 %27 %31
                            %33:f32[] = constant [value=0.125]
                            %34:f32[1, 2, 2] = broadcast [output_type=f32[1, 2, 2], output_axes=[]] %33
                            %35:f32[1, 2, 2] = mul %32 %34
                            %36:f32[1, 2, 2] = div %21 %35
                            %37:f32[1, 2, 2] = round %36
                            %38:f32[1, 2, 2] = mul %37 %35
                            %39:f8e4m3fn[1, 2, 2] = convert_element_type [data_type=f8e4m3fn] %38
                            %40:f32[1, 2, 2, 4] = broadcast [output_type=f32[1, 2, 2, 4], output_axes=[0, 1, 2]] %38
                            %41:f32[1, 2, 8] = reshape [shape=[1, 2, 8]] %40
                            %42:f64[1, 2, 8] = convert_element_type [data_type=f64] %3
                            %43:f64[1, 2, 8] = convert_element_type [data_type=f64] %41
                            %44:f64[1, 2, 8] = div %42 %43
                            %45:f64[] = constant [value=-3.4028234663852886e38]
                            %46:f64[] = constant [value=3.4028234663852886e38]
                            %47:f64[1, 2, 8] = clamp %45 %44 %46
                            %48:f32[1, 2, 8] = convert_element_type [data_type=f32] %47
                            %49:f32[] = constant [value=-6.0]
                            %50:f32[] = constant [value=6.0]
                            %51:f32[1, 2, 8] = clamp %49 %48 %50
                            %52:u32[1, 2, 8] = convert_element_type [data_type=u32, bitcast=true] %51
                            %53:f32[] = constant [value=inf]
                            %54:f32[1, 2, 8] = broadcast [output_type=f32[1, 2, 8], output_axes=[]] %53
                            %55:u32[1, 2, 8] = convert_element_type [data_type=u32, bitcast=true] %54
                            %56:u32[1, 2, 8] = and %52 %55
                            %57:f32[1, 2, 8] = convert_element_type [data_type=f32, bitcast=true] %56
                            %58:f32[] = constant [value=1.0]
                            %59:f32[1, 2, 8] = broadcast [output_type=f32[1, 2, 8], output_axes=[]] %58
                            %60:f32[] = constant [value=inf]
                            %61:f32[1, 2, 8] = broadcast [output_type=f32[1, 2, 8], output_axes=[]] %60
                            %62:f32[1, 2, 8] = clamp %59 %57 %61
                            %63:f32[] = constant [value=0.5]
                            %64:f32[1, 2, 8] = broadcast [output_type=f32[1, 2, 8], output_axes=[]] %63
                            %65:f32[1, 2, 8] = mul %62 %64
                            %66:f32[1, 2, 8] = div %51 %65
                            %67:f32[1, 2, 8] = round %66
                            %68:f32[1, 2, 8] = mul %67 %65
                            %69:f4e2m1fn[1, 2, 8] = convert_element_type [data_type=f4e2m1fn] %68
                            %70:f32[1, 4, 2, 4] = reshape [shape=[1, 4, 2, 4]] %6
                            %71:f32[1, 4, 2, 4] = abs %70
                            %72:f32[1, 4, 2] = reduce [kind=max, axes=[3]] %71
                            %73:f32[] = constant [value=6.0]
                            %74:f32[1, 4, 2] = broadcast [output_type=f32[1, 4, 2], output_axes=[]] %73
                            %75:f64[1, 4, 2] = convert_element_type [data_type=f64] %72
                            %76:f64[1, 4, 2] = convert_element_type [data_type=f64] %74
                            %77:f64[1, 4, 2] = div %75 %76
                            %78:f64[] = constant [value=-3.4028234663852886e38]
                            %79:f64[] = constant [value=3.4028234663852886e38]
                            %80:f64[1, 4, 2] = clamp %78 %77 %79
                            %81:f32[1, 4, 2] = convert_element_type [data_type=f32] %80
                            %82:f32[] = constant [value=0.001953125]
                            %83:f32[] = constant [value=448.0]
                            %84:f32[1, 4, 2] = clamp %82 %81 %83
                            %85:u32[1, 4, 2] = convert_element_type [data_type=u32, bitcast=true] %84
                            %86:f32[] = constant [value=inf]
                            %87:f32[1, 4, 2] = broadcast [output_type=f32[1, 4, 2], output_axes=[]] %86
                            %88:u32[1, 4, 2] = convert_element_type [data_type=u32, bitcast=true] %87
                            %89:u32[1, 4, 2] = and %85 %88
                            %90:f32[1, 4, 2] = convert_element_type [data_type=f32, bitcast=true] %89
                            %91:f32[] = constant [value=0.015625]
                            %92:f32[1, 4, 2] = broadcast [output_type=f32[1, 4, 2], output_axes=[]] %91
                            %93:f32[] = constant [value=inf]
                            %94:f32[1, 4, 2] = broadcast [output_type=f32[1, 4, 2], output_axes=[]] %93
                            %95:f32[1, 4, 2] = clamp %92 %90 %94
                            %96:f32[] = constant [value=0.125]
                            %97:f32[1, 4, 2] = broadcast [output_type=f32[1, 4, 2], output_axes=[]] %96
                            %98:f32[1, 4, 2] = mul %95 %97
                            %99:f32[1, 4, 2] = div %84 %98
                            %100:f32[1, 4, 2] = round %99
                            %101:f32[1, 4, 2] = mul %100 %98
                            %102:f8e4m3fn[1, 4, 2] = convert_element_type [data_type=f8e4m3fn] %101
                            %103:f32[1, 4, 2, 4] = broadcast [output_type=f32[1, 4, 2, 4], output_axes=[0, 1, 2]] %101
                            %104:f32[1, 4, 8] = reshape [shape=[1, 4, 8]] %103
                            %105:f64[1, 4, 8] = convert_element_type [data_type=f64] %6
                            %106:f64[1, 4, 8] = convert_element_type [data_type=f64] %104
                            %107:f64[1, 4, 8] = div %105 %106
                            %108:f64[] = constant [value=-3.4028234663852886e38]
                            %109:f64[] = constant [value=3.4028234663852886e38]
                            %110:f64[1, 4, 8] = clamp %108 %107 %109
                            %111:f32[1, 4, 8] = convert_element_type [data_type=f32] %110
                            %112:f32[] = constant [value=-6.0]
                            %113:f32[] = constant [value=6.0]
                            %114:f32[1, 4, 8] = clamp %112 %111 %113
                            %115:u32[1, 4, 8] = convert_element_type [data_type=u32, bitcast=true] %114
                            %116:f32[] = constant [value=inf]
                            %117:f32[1, 4, 8] = broadcast [output_type=f32[1, 4, 8], output_axes=[]] %116
                            %118:u32[1, 4, 8] = convert_element_type [data_type=u32, bitcast=true] %117
                            %119:u32[1, 4, 8] = and %115 %118
                            %120:f32[1, 4, 8] = convert_element_type [data_type=f32, bitcast=true] %119
                            %121:f32[] = constant [value=1.0]
                            %122:f32[1, 4, 8] = broadcast [output_type=f32[1, 4, 8], output_axes=[]] %121
                            %123:f32[] = constant [value=inf]
                            %124:f32[1, 4, 8] = broadcast [output_type=f32[1, 4, 8], output_axes=[]] %123
                            %125:f32[1, 4, 8] = clamp %122 %120 %124
                            %126:f32[] = constant [value=0.5]
                            %127:f32[1, 4, 8] = broadcast [output_type=f32[1, 4, 8], output_axes=[]] %126
                            %128:f32[1, 4, 8] = mul %125 %127
                            %129:f32[1, 4, 8] = div %114 %128
                            %130:f32[1, 4, 8] = round %129
                            %131:f32[1, 4, 8] = mul %130 %128
                            %132:f4e2m1fn[1, 4, 8] = convert_element_type [data_type=f4e2m1fn] %131
                            %133:f32[1, 2, 4] = scaled_dot [
                                dimensions=(\
                                    lhs_contracting=[2], \
                                    rhs_contracting=[2], \
                                    lhs_batching=[0], \
                                    rhs_batching=[0]),
                                accumulation_type=f32,
                                lhs_scale=true,
                                rhs_scale=true,
                            ] %69 %132 %39 %102
                            %134:bf16[1, 2, 4] = convert_element_type [data_type=bf16] %133
                            %135:bf16[2, 4] = reshape [shape=[2, 4]] %134
                        in (%135)
                    },
                ]
                in (%2)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_block_scaled_dot_grouped_global_scales() {
        // The second row of the left input and the second column of the right input exceed the largest value `6 · 448`
        // that `NVFP4` represents with a unit global scale, so they clip without global scales. A scale per row of the
        // left input and per column of the right input brings every group into range, and all of the values are then
        // exactly representable, so the output and the gradients equal those of the plain dot product.
        let nvfp4 = BlockScaleFormat::new(4, DataType::F4E2M1FN, DataType::F8E4M3FN);
        let configuration = BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), nvfp4);
        let function = block_scaled_dot::<EagerArrayContext>(configuration).unwrap();
        let lhs = Array::matrix(2, 4, vec![3.0f32, 1.5, 0.5, 6.0, 10752.0, 5376.0, 2688.0, 896.0]).unwrap();
        let rhs = Array::matrix(4, 2, vec![1.0f32, 21504.0, 6.0, 10752.0, 2.0, 5376.0, 0.5, 1792.0]).unwrap();
        let lhs_global_scale = Array::matrix(2, 1, vec![1.0f32, 4.0]).unwrap();
        let rhs_global_scale = Array::matrix(1, 2, vec![1.0f32, 8.0]).unwrap();
        let seed = Array::matrix(2, 2, vec![1.0f32, -2.0, 0.5, 3.0]).unwrap();
        let (output, pullback) = differentiate_at((lhs.clone(), rhs.clone()))
            .with_captures((lhs_global_scale, rhs_global_scale))
            .vjp(|(lhs, rhs), (lhs_global_scale, rhs_global_scale)| {
                function.call(lhs, rhs, Some(lhs_global_scale), Some(rhs_global_scale), None, None)
            })
            .unwrap();
        let (expected_output, expected_pullback) = differentiate_at((lhs.clone(), rhs.clone()))
            .vjp(|(lhs, rhs)| lhs.dot(&rhs, &DotDimensionNumbers::matmul()))
            .unwrap();
        assert_eq!(output, expected_output);
        assert_eq!(pullback.apply_materialized(seed.clone()), expected_pullback.apply_materialized(seed));
        assert_ne!(function.call(lhs, rhs, None, None, None, None), Ok(expected_output));
    }

    #[test]
    fn test_block_scaled_dot_differentiation_dequantized_backward() {
        // The free dimensions need no blocking. A global scale of `1.013` in the first row and column makes rounding
        // to `bf16` observable, and `1 / 896` clips the last row and column at `3` without masking their gradients.
        let nvfp4 = BlockScaleFormat::new(4, DataType::F4E2M1FN, DataType::F8E4M3FN);
        let configuration = BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), nvfp4)
            .with_residual_policy(BlockScaledDotResidualPolicy::Quantized);
        let function = block_scaled_dot::<EagerArrayContext>(configuration).unwrap();
        let lhs = Array::matrix(2, 4, vec![6.1f32, 1.1, 0.0, 3.0, 4.0, 0.0, 1.51, 0.25]).unwrap();
        let rhs = Array::matrix(4, 2, vec![0.0f32, 0.25, 6.1, 1.51, -1.1, 0.0, 3.0, 4.0]).unwrap();
        let lhs_global_scale = Array::matrix(2, 1, vec![1.013f32, 1.0 / 896.0]).unwrap();
        let rhs_global_scale = Array::matrix(1, 2, vec![1.013f32, 1.0 / 896.0]).unwrap();
        let seed = Array::matrix(2, 2, vec![1.001f32, -2.002, 0.51, 3.001]).unwrap();
        let (_, pullback) = differentiate_at((lhs, rhs))
            .with_captures((lhs_global_scale, rhs_global_scale))
            .vjp(|(lhs, rhs), (lhs_global_scale, rhs_global_scale)| {
                function.call(lhs, rhs, Some(lhs_global_scale), Some(rhs_global_scale), None, None)
            })
            .unwrap();

        // The first blocks have unit block scales. Reconstruct their values with the global scale before rounding
        // them and the seed to `bf16`. The plain `f32` dot product of these rounded operands accumulates at `f32`.
        let lhs = Array::matrix(2, 4, vec![6.0625f32, 1.015625, 0.0, 3.03125, 3.0, 0.0, 1.5, 0.25]).unwrap();
        let rhs = Array::matrix(4, 2, vec![0.0f32, 0.25, 6.0625, 1.5, -1.015625, 0.0, 3.03125, 3.0]).unwrap();
        let rounded_seed = Array::matrix(2, 2, vec![1.0f32, -2.0, 0.51171875, 3.0]).unwrap();
        let (_, expected) = differentiate_at((lhs, rhs))
            .vjp(|(lhs, rhs)| lhs.dot(&rhs, &DotDimensionNumbers::matmul()))
            .unwrap();
        assert_eq!(pullback.apply_materialized(seed).unwrap(), expected.apply_materialized(rounded_seed).unwrap());
    }

    #[test]
    fn test_block_scaled_dot_differentiation_four_over_six_per_group() {
        let format = BlockScaleFormat::new(4, DataType::F4E2M1FN, DataType::F8E4M3FN);
        let dimensions = DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new());
        let configuration = BlockScaledDotConfiguration::new(
            dimensions,
            format.with_scale_rule(BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice)),
        )
        .with_rhs_format(format.with_scale_rule(BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerGroup)))
        .with_residual_policy(BlockScaledDotResidualPolicy::Quantized)
        .with_quantized_backward(false);
        let function = block_scaled_dot::<EagerArrayContext>(configuration).unwrap();
        let lhs = Array::matrix(1, 4, vec![6.0f32, 4.4, 3.0, 1.5]).unwrap();
        let rhs = Array::matrix(2, 4, vec![4.0f32, 3.0, 2.0, 1.1, 2688.0, 0.0, 0.0, 0.0]).unwrap();
        let maximum = Array::matrix(1, 1, vec![2688f32]).unwrap();
        let (output, pullback) = differentiate_at((lhs.clone(), rhs.clone(), maximum))
            .vjp(|(lhs, rhs, maximum)| function.call(lhs, rhs, None, Some(maximum), None, None))
            .unwrap();

        // The activation reconstructs as `[6, 4.5, 3, 1.5]` and the first weight row as `[4, 3, 2, 1]`. Both gradients
        // must use these saved values. The second weight row sets the global scale of the whole matrix to one.
        assert_eq!(output, Array::matrix(1, 2, vec![45f32, 16128.0]).unwrap());
        assert_eq!(function.call(lhs, rhs, None, None, None, None), Ok(output));
        assert_eq!(
            pullback.apply_materialized(Array::matrix(1, 2, vec![1f32, -0.5]).unwrap()),
            Ok((
                Array::matrix(1, 4, vec![-1340f32, 3.0, 2.0, 1.0]).unwrap(),
                Array::matrix(2, 4, vec![6f32, 4.5, 3.0, 1.5, -3.0, -2.25, -1.5, -0.75]).unwrap(),
                Array::matrix(1, 1, vec![0f32]).unwrap(),
            )),
        );
    }

    #[test]
    fn test_block_scaled_dot_differentiation_quantized_residuals() {
        // With quantized residuals, both gradient contractions read the quantized forward inputs rather than the
        // original ones, and quantize them again in the gradient format along the dimension that they contract.
        let nvfp4 = BlockScaleFormat::new(4, DataType::F4E2M1FN, DataType::F8E4M3FN);
        let mxfp8 =
            BlockScaleFormat::new(4, DataType::F8E4M3FN, DataType::F8E8M0FNU).with_scale_rule(BlockScaleRule::RoundUp);
        let configuration = BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), nvfp4)
            .with_gradient_format(mxfp8)
            .with_tiled_rhs_scales(true)
            .with_residual_policy(BlockScaledDotResidualPolicy::Quantized);
        assert!(configuration.quantized_backward());
        assert_eq!(configuration.residual_policy(), BlockScaledDotResidualPolicy::Quantized);
        let values = |rows: usize, columns: usize, phase: f64| {
            Array::from_elements::<f64>(
                ArrayType::new_static(DataType::F64, [rows, columns]),
                &(0..rows * columns).map(|index| (index as f64 * 0.37 + phase).sin()).collect::<Vec<_>>(),
            )
            .unwrap()
            .convert_element_type(DataType::F32)
            .unwrap()
        };
        let (lhs, rhs, seed) = (values(4, 8, 0.1), values(8, 4, 0.7), values(4, 4, 1.3));

        // The reference is built from the public quantization capabilities. The forward contraction and the residuals
        // use the inputs quantized to `NVFP4`, with one scale per square tile of the right input.
        let requantize = |value: &Array, axis: isize, noise: Option<&Array>| {
            value
                .block_quantize_with_options(
                    4,
                    DataType::F8E4M3FN,
                    DataType::F8E8M0FNU,
                    BlockScaleRule::RoundUp,
                    axis,
                    None,
                    noise,
                )
                .unwrap()
                .block_dequantize([axis], DataType::F32)
                .unwrap()
        };
        let quantized_lhs = lhs
            .block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN)
            .unwrap()
            .block_dequantize([1], DataType::F32)
            .unwrap();
        let quantized_rhs = rhs
            .block_quantize_with_options(
                4,
                DataType::F4E2M1FN,
                DataType::F8E4M3FN,
                BlockScaleRule::Standard,
                [0, 1],
                None,
                None,
            )
            .unwrap()
            .block_dequantize([0, 1], DataType::F32)
            .unwrap()
            .transpose(vec![1, 0])
            .unwrap();
        let reference = |noise: [Option<&Array>; 4]| {
            // The input gradient contracts the seed `[M, N]` with the quantized right input `[N, K]` along `N`, and
            // the weight gradient contracts the seed with the quantized left input `[M, K]` along `M`.
            let lhs_cotangent = requantize(&seed, 1, noise[0])
                .dot(&requantize(&quantized_rhs, 0, noise[2]), &DotDimensionNumbers::matmul())
                .unwrap();
            let rhs_cotangent = requantize(&seed, 0, noise[1])
                .dot(
                    &requantize(&quantized_lhs, 0, noise[3]),
                    &DotDimensionNumbers::new(vec![0], vec![0], Vec::new(), Vec::new()),
                )
                .unwrap()
                .transpose(vec![1, 0])
                .unwrap();
            (lhs_cotangent, rhs_cotangent)
        };
        let function = block_scaled_dot::<EagerArrayContext>(configuration.clone()).unwrap();
        let (output, pullback) = differentiate_at((lhs.clone(), rhs.clone()))
            .vjp(|(lhs, rhs)| function.call(lhs, rhs, None, None, None, None))
            .unwrap();
        assert_eq!(
            output,
            quantized_lhs
                .dot(&quantized_rhs.transpose(vec![1, 0]).unwrap(), &DotDimensionNumbers::matmul())
                .unwrap()
        );
        let cotangents = pullback.apply_materialized(seed.clone()).unwrap();
        assert_eq!(cotangents, reference([None; 4]));

        // The gradients of the original inputs, quantized again in their own formats, differ from them.
        let inputs = block_scaled_dot::<EagerArrayContext>(
            configuration.clone().with_residual_policy(BlockScaledDotResidualPolicy::Inputs),
        );
        let (_, pullback) = differentiate_at((lhs.clone(), rhs.clone()))
            .vjp(|(lhs, rhs)| inputs.as_ref().unwrap().call(lhs, rhs, None, None, None, None))
            .unwrap();
        assert_ne!(pullback.apply_materialized(seed.clone()).unwrap(), cotangents);

        // Stochastic gradient rounding also rounds the quantized residuals stochastically. The seed draws its noise
        // for both contractions first, followed by the right and the left input, each in its normalized layout.
        let function =
            block_scaled_dot::<EagerArrayContext>(configuration.with_stochastic_gradient_rounding(true)).unwrap();
        let state = RandomState::from_seed(RandomAlgorithm::ThreeFry, 1).unwrap();
        let (_, pullback) = differentiate_at((lhs, rhs))
            .with_captures(state.clone())
            .vjp(|(lhs, rhs), state| function.call(lhs, rhs, None, None, None, Some(state)))
            .unwrap();

        let draw = |state: RandomState<Array>, shape: [usize; 3]| {
            let (state, noise) = state.random_uniform(&ArrayType::new_static(DataType::F32, shape)).unwrap();
            (state, noise.reshape(Shape::new(vec![Dimension::Static(shape[1]), Dimension::Static(shape[2])])).unwrap())
        };
        let (state, input_gradient_noise) = draw(state, [1, 4, 4]);
        let (state, weight_gradient_noise) = draw(state, [1, 4, 4]);
        let (state, rhs_noise) = draw(state, [1, 4, 8]);
        let (_, lhs_noise) = draw(state, [1, 4, 8]);
        let stochastic_cotangents = pullback.apply_materialized(seed.clone()).unwrap();
        assert_eq!(
            stochastic_cotangents,
            reference([Some(&input_gradient_noise), Some(&weight_gradient_noise), Some(&rhs_noise), Some(&lhs_noise)]),
        );
        assert_ne!(stochastic_cotangents, cotangents);

        // A gradient format with global scales quantizes the residuals again with their current global scales. The
        // left input below is only representable with its provided global scale, and every tensor is exactly
        // representable along both of its dimensions, so the gradients equal those of the plain dot product.
        let configuration = BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), nvfp4)
            .with_quantized_backward(true)
            .with_residual_policy(BlockScaledDotResidualPolicy::Quantized);
        let function = block_scaled_dot::<EagerArrayContext>(configuration).unwrap();
        let lhs = cyclic_matrix(4, 4, &[10752.0, 5376.0, 2688.0, 5376.0]);
        let rhs = Array::matrix(4, 4, [6.0f32, 3.0, 1.5, 6.0].iter().flat_map(|&value| [value; 4]).collect()).unwrap();
        let seed = cyclic_matrix(4, 4, &[6.0, 3.0, 1.5, 3.0]);
        let (output, pullback) = differentiate_at((lhs.clone(), rhs.clone()))
            .with_captures(Array::scalar(4.0f32).unwrap())
            .vjp(|(lhs, rhs), lhs_global_scale| function.call(lhs, rhs, Some(lhs_global_scale), None, None, None))
            .unwrap();
        let (expected_output, expected_pullback) = differentiate_at((lhs, rhs))
            .vjp(|(lhs, rhs)| lhs.dot(&rhs, &DotDimensionNumbers::matmul()))
            .unwrap();
        assert_eq!(output, expected_output);
        assert_eq!(pullback.apply_materialized(seed.clone()), expected_pullback.apply_materialized(seed));
    }

    #[test]
    fn test_block_scaled_dot_differentiation_four_over_six_per_slice_input_residuals() {
        // Under four-over-six scales, the backward contractions quantize the original inputs again along the dimension
        // that they contract, with new grouped global scales. Every row and every column of every array holds the
        // values `6`, `4.5`, `3`, and `1.5`, which the scale for the element `4` represents exactly with the global
        // scale `6 · (1 / 1536) = 2^-8`, while the standard scale for the element `6` cannot represent `4.5`. The
        // gradients therefore equal those of the plain dot product only if every quantization uses four-over-six
        // scales.
        let format = BlockScaleFormat::new(4, DataType::F4E2M1FN, DataType::F8E4M3FN)
            .with_scale_rule(BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice));
        let configuration = BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), format)
            .with_quantized_backward(true)
            .with_residual_policy(BlockScaledDotResidualPolicy::Inputs);
        let function = block_scaled_dot::<EagerArrayContext>(configuration).unwrap();
        let latin_square = |shift: usize| {
            let values = [6.0f32, 4.5, 3.0, 1.5];
            Array::matrix(4, 4, (0..16).map(|index| values[(index / 4 + index % 4 + shift) % 4]).collect()).unwrap()
        };
        let (lhs, rhs, seed) = (latin_square(0), latin_square(1), latin_square(2));
        assert_ne!(
            lhs.block_quantize(4, DataType::F4E2M1FN, DataType::F8E4M3FN)
                .unwrap()
                .block_dequantize([1], DataType::F32),
            Ok(lhs.clone()),
        );
        let (output, pullback) = differentiate_at((lhs.clone(), rhs.clone()))
            .vjp(|(lhs, rhs)| function.call(lhs, rhs, None, None, None, None))
            .unwrap();
        let (expected_output, expected_pullback) = differentiate_at((lhs, rhs))
            .vjp(|(lhs, rhs)| lhs.dot(&rhs, &DotDimensionNumbers::matmul()))
            .unwrap();
        assert_eq!(output, expected_output);
        assert_eq!(pullback.apply_materialized(seed.clone()), expected_pullback.apply_materialized(seed));
    }

    #[test]
    fn test_block_scaled_dot_batching() {
        // Batching a mapped left input against a replicated right input calls the function once per batch item.
        let nvfp4 = BlockScaleFormat::new(4, DataType::F4E2M1FN, DataType::F8E4M3FN);
        let configuration = BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), nvfp4)
            .with_residual_policy(BlockScaledDotResidualPolicy::Quantized);
        let function = block_scaled_dot::<EagerArrayContext>(configuration).unwrap();
        let lhs = cyclic_matrix(2, 8, &[6.0, 1.0, 0.5, 2.0, 3.0, 4.0, 1.5]);
        let rhs = cyclic_matrix(8, 3, &[1.0, 6.0, 2.0, 0.5, 3.0]);
        let expected = function.call(lhs.clone(), rhs.clone(), None, None, None, None).unwrap();
        let stacked = |value: &Array, factor: f32| {
            let r#type = value.r#type().into_owned().with_inserted_dimension(0, Dimension::Static(2)).unwrap();
            let factors = Array::vector(vec![1.0, factor]).unwrap().broadcast(r#type.clone(), &[0]).unwrap();
            value.broadcast(r#type, &[1, 2]).unwrap().mul(&factors).unwrap()
        };
        assert_eq!(
            batch(
                |(lhs, rhs)| function.call(lhs, rhs, None, None, None, None),
                (stacked(&lhs, 2.0), rhs.clone()),
                (BatchAxis::new(0), BatchAxis::replicated()),
                BatchAxis::new(0),
                2,
            ),
            Ok(stacked(&expected, 2.0)),
        );

        // Doubling the left input doubles the gradient of the right input. The gradient of the left input uses
        // only the replicated right input and seed and must be the same in both batch items.
        let seed = cyclic_matrix(2, 3, &[1.0, -2.0, 0.5]);
        let (_, pullback) = differentiate_at((lhs.clone(), rhs.clone()))
            .vjp(|(lhs, rhs)| function.call(lhs, rhs, None, None, None, None))
            .unwrap();
        let (lhs_cotangent, rhs_cotangent) = pullback.apply_materialized(seed.clone()).unwrap();
        let gradients = batch(
            |(lhs, rhs, seed)| {
                let (_, pullback) =
                    differentiate_at((lhs, rhs)).vjp(|(lhs, rhs)| function.call(lhs, rhs, None, None, None, None))?;
                pullback.apply_materialized(seed)
            },
            (stacked(&lhs, 2.0), rhs, seed),
            (BatchAxis::new(0), BatchAxis::replicated(), BatchAxis::replicated()),
            (BatchAxis::new(0), BatchAxis::new(0)),
            2,
        );
        assert_eq!(gradients.unwrap(), (stacked(&lhs_cotangent, 1.0), stacked(&rhs_cotangent, 2.0)));
    }

    #[test]
    fn test_block_scaled_dot_differentiation_full_precision() {
        // `NVFP4` gradients default to unquantized backward contractions, which equal the gradients of the plain dot
        // product, except that values that the forward quantization clipped receive zero gradients.
        let nvfp4 = BlockScaleFormat::new(4, DataType::F4E2M1FN, DataType::F8E4M3FN);
        let configuration = BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), nvfp4);
        assert!(!configuration.quantized_backward());
        let function = block_scaled_dot::<EagerArrayContext>(configuration).unwrap();
        let lhs = cyclic_matrix(2, 8, &[6.0, 1.0, 0.5, 2.0, 3.0, 4.0, 1.5]);
        let rhs = cyclic_matrix(8, 3, &[1.0, 6.0, 2.0, 0.5, 3.0]);
        let seed = cyclic_matrix(2, 3, &[1.0, -2.0, 0.5]);
        let (_, pullback) = differentiate_at((lhs.clone(), rhs.clone()))
            .vjp(|(lhs, rhs)| function.call(lhs, rhs, None, None, None, None))
            .unwrap();
        let (_, expected_pullback) = differentiate_at((lhs.clone(), rhs.clone()))
            .vjp(|(lhs, rhs)| lhs.dot(&rhs, &DotDimensionNumbers::matmul()))
            .unwrap();
        let expected = expected_pullback.apply_materialized(seed.clone()).unwrap();
        assert_eq!(pullback.apply_materialized(seed.clone()), Ok(expected.clone()));

        // Global scales of `1 / 896` clip values above `6 · 448 / 896 = 3` on both sides.
        let global_scale = Array::scalar(1.0f32 / 896.0).unwrap();
        let (_, pullback) = differentiate_at((lhs.clone(), rhs.clone()))
            .with_captures(global_scale)
            .vjp(|(lhs, rhs), global_scale| {
                function.call(lhs, rhs, Some(global_scale.clone()), Some(global_scale), None, None)
            })
            .unwrap();
        let (lhs_cotangent, rhs_cotangent) = pullback.apply_materialized(seed).unwrap();
        let masked = |value: &Array, cotangent: &Array, rows: usize, columns: usize| {
            let values = value
                .to_f64s()
                .into_iter()
                .zip(cotangent.to_f64s())
                .map(|(value, cotangent)| if f64::abs(value) <= 3.0 { cotangent as f32 } else { 0.0 })
                .collect::<Vec<_>>();
            Array::matrix(rows, columns, values).unwrap()
        };
        assert_eq!(lhs_cotangent, masked(&lhs, &expected.0, 2, 8));
        assert_eq!(rhs_cotangent, masked(&rhs, &expected.1, 8, 3));

        // The activation maximum `3072` sets the row's global scale to two, so it keeps its gradient even though it
        // exceeds `2688`. A supplied weight maximum of three clips the second weight and masks its gradient.
        let configuration = BlockScaledDotConfiguration::new(
            DotDimensionNumbers::matmul(),
            nvfp4.with_scale_rule(BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerSlice)),
        )
        .with_rhs_format(nvfp4.with_scale_rule(BlockScaleRule::Nvfp4 {
            global_scaling: Nvfp4GlobalScaling::PerGroup,
            scale_selection: Nvfp4ScaleSelection::Six,
        }));
        let function = block_scaled_dot::<EagerArrayContext>(configuration).unwrap();
        let lhs = Array::matrix(1, 4, vec![3072f32, 1.0, 0.0, 0.0]).unwrap();
        let rhs = Array::matrix(4, 1, vec![1f32, 4.0, 0.0, 0.0]).unwrap();
        let (_, pullback) = differentiate_at((lhs, rhs))
            .with_captures(Array::scalar(3f32).unwrap())
            .vjp(|(lhs, rhs), maximum| function.call(lhs, rhs, None, Some(maximum), None, None))
            .unwrap();
        assert_eq!(
            pullback.apply_materialized(Array::matrix(1, 1, vec![1f32]).unwrap()),
            Ok((
                Array::matrix(1, 4, vec![1f32, 4.0, 0.0, 0.0]).unwrap(),
                Array::matrix(4, 1, vec![3072f32, 0.0, 0.0, 0.0]).unwrap(),
            )),
        );
    }

    #[test]
    fn test_block_scaled_dot_differentiation_full_precision_gradient_format() {
        // Changing the left format to `NVFP4` also selects its unquantized backward policy and clipping mask.
        let mxfp8 = BlockScaleFormat::new(2, DataType::F8E4M3FN, DataType::F8E8M0FNU);
        let nvfp4 = BlockScaleFormat::new(4, DataType::F4E2M1FN, DataType::F8E4M3FN);
        let configuration =
            BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), mxfp8).with_lhs_format(nvfp4);
        assert!(!configuration.quantized_backward());
        let function = block_scaled_dot::<EagerArrayContext>(configuration).unwrap();
        let lhs = Array::matrix(1, 4, vec![3000.0f32, 0.0, 0.0, 0.0]).unwrap();
        let rhs = cyclic_matrix(4, 1, &[1.0]);
        let (output, pullback) = differentiate_at((lhs, rhs))
            .vjp(|(lhs, rhs)| function.call(lhs, rhs, None, None, None, None))
            .unwrap();
        assert_eq!(output, Array::matrix(1, 1, vec![2688.0f32]).unwrap());
        assert_eq!(
            pullback.apply_materialized(Array::matrix(1, 1, vec![1.0f32]).unwrap()),
            Ok((
                Array::matrix(1, 4, vec![0.0f32, 1.0, 1.0, 1.0]).unwrap(),
                Array::matrix(4, 1, vec![3000.0f32, 0.0, 0.0, 0.0]).unwrap(),
            )),
        );
    }

    #[test]
    fn test_block_scaled_dot_differentiation_quantized() {
        // MX gradients default to quantized backward contractions. Every value below is exactly representable after
        // power of two scaling, so the quantized gradients equal the gradients of the plain dot product.
        let mxfp8 = BlockScaleFormat::new(4, DataType::F8E4M3FN, DataType::F8E8M0FNU);
        let configuration = BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), mxfp8);
        assert!(configuration.quantized_backward());
        let function = block_scaled_dot::<EagerArrayContext>(configuration).unwrap();
        let lhs = cyclic_matrix(4, 8, &[6.0, 1.0, 0.5, 2.0, 3.0, 4.0, 1.5]);
        let rhs = cyclic_matrix(8, 4, &[1.0, 6.0, 2.0, 0.5, 3.0]);
        let seed = cyclic_matrix(4, 4, &[1.0, -2.0, 0.5, 3.0, -6.0]);
        let (output, pullback) = differentiate_at((lhs.clone(), rhs.clone()))
            .vjp(|(lhs, rhs)| function.call(lhs, rhs, None, None, None, None))
            .unwrap();
        let (expected_output, expected_pullback) = differentiate_at((lhs, rhs))
            .vjp(|(lhs, rhs)| lhs.dot(&rhs, &DotDimensionNumbers::matmul()))
            .unwrap();
        assert_eq!(output, expected_output);
        assert_eq!(pullback.apply_materialized(seed.clone()), expected_pullback.apply_materialized(seed));

        // Forward mode differentiation is not supported, as with the `custom_vjp` of JAX.
        let lhs = cyclic_matrix(4, 8, &[1.0]);
        let rhs = cyclic_matrix(8, 4, &[1.0]);
        assert!(matches!(
            differentiate_at((lhs.clone(), rhs.clone()))
                .jvp((lhs, rhs), |(lhs, rhs)| function.call(lhs, rhs, None, None, None, None)),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == format!(
                    "cannot apply forward mode differentiation to a `composite` call of `{BLOCK_SCALED_DOT_NAME}` \
                     that has only reverse mode rules; it supports only reverse mode differentiation (e.g., \
                     `vjp`, `value_and_gradient`, or `jacobian_reverse`)",
                ),
        ));
    }

    #[test]
    fn test_block_scaled_dot_differentiation_bf16_inputs() {
        type Input = DomainTracer<EagerArrayContext>;

        // Decline every request after checking the storage type. The portable encoder needs to widen the
        // activations and seed, while the weights must retain their extra precision in both orientations.
        struct Quantizer;

        impl BlockQuantizer<Input> for Quantizer {
            fn supports_bf16_input(&self, format: BlockScaleFormat) -> bool {
                !format.has_global_scale()
            }

            fn quantize(
                &self,
                input: &Input,
                format: BlockScaleFormat,
                block_axes: &[usize],
                global_scale: Option<BlockGlobalScale<'_, Input>>,
                state: Option<&RandomState<Input>>,
            ) -> Result<Option<(Input, Input)>, ProgramError> {
                let _ = (format, block_axes, global_scale, state);
                let ty = input.r#type();
                let expected = if ty.dimension(1).value() == Some(12) { DataType::F32 } else { DataType::BF16 };
                assert_eq!(ty.data_type(), expected);
                Ok(None)
            }
        }

        let format = BlockScaleFormat::new(4, DataType::F8E4M3FN, DataType::F8E8M0FNU);
        let configuration = BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), format)
            .with_accumulation_type(DataType::BF16);
        let evaluate = |function: BlockScaledDot<EagerArrayContext>| {
            let lhs = cyclic_matrix(4, 8, &[1.0, -0.5, 2.0]).convert_element_type(DataType::BF16).unwrap();
            let rhs = cyclic_matrix(8, 12, &[1.0626, 0.5, -1.5]);
            let seed = cyclic_matrix(4, 12, &[0.5, -1.0]).convert_element_type(DataType::BF16).unwrap();
            let (output, pullback) = differentiate_at((lhs, rhs))
                .vjp(|(lhs, rhs)| function.call(lhs, rhs, None, None, None, None))
                .unwrap();
            (output, pullback.apply_materialized(seed).unwrap())
        };
        let expected = evaluate(block_scaled_dot(configuration.clone()).unwrap());
        let actual = evaluate(block_scaled_dot(configuration.with_quantizer(Quantizer)).unwrap());
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_block_scaled_dot_differentiation_quantized_gradient_format() {
        // The inherited `MXFP8` gradient format uses blocks of two, including along the left free extent of two.
        let nvfp4 = BlockScaleFormat::new(4, DataType::F4E2M1FN, DataType::F8E4M3FN);
        let mxfp8 = BlockScaleFormat::new(2, DataType::F8E4M3FN, DataType::F8E8M0FNU);
        let configuration =
            BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), nvfp4).with_lhs_format(mxfp8);
        assert!(configuration.quantized_backward());
        let function = block_scaled_dot::<EagerArrayContext>(configuration).unwrap();
        let lhs = cyclic_matrix(2, 4, &[1.0]);
        let rhs = Array::matrix(
            4,
            4,
            vec![6.0f32, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 6.0],
        )
        .unwrap();
        let (output, pullback) = differentiate_at((lhs, rhs))
            .vjp(|(lhs, rhs)| function.call(lhs, rhs, None, None, None, None))
            .unwrap();
        assert_eq!(output, cyclic_matrix(2, 4, &[6.0]));
        assert_eq!(
            pullback.apply_materialized(cyclic_matrix(2, 4, &[1.0])),
            Ok((cyclic_matrix(2, 4, &[6.0]), cyclic_matrix(4, 4, &[2.0]))),
        );
    }

    #[test]
    fn test_block_scaled_dot_differentiation_quantized_optional_inputs() {
        // Distinct provided scales exercise all optional positions. Every normalized value and seed is exactly `6`,
        // so quantization is exact and the live cotangents equal the unquantized dot product's cotangents.
        let nvfp4 = BlockScaleFormat::new(4, DataType::F4E2M1FN, DataType::F8E4M3FN);
        let function = block_scaled_dot::<EagerArrayContext>(
            BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), nvfp4)
                .with_quantized_backward(true)
                .with_stochastic_gradient_rounding(true),
        )
        .unwrap();
        let state = RandomState::from_seed(RandomAlgorithm::ThreeFry, 1).unwrap();
        let (output, pullback) = differentiate_at((
            cyclic_matrix(4, 8, &[12.0]),
            cyclic_matrix(8, 4, &[18.0]),
            Array::scalar(2.0f32).unwrap(),
            Array::scalar(3.0f32).unwrap(),
            Array::scalar(4.0f32).unwrap(),
            state,
        ))
        .vjp(|(lhs, rhs, lhs_global_scale, rhs_global_scale, gradient_global_scale, random_state)| {
            function.call(
                lhs,
                rhs,
                Some(lhs_global_scale),
                Some(rhs_global_scale),
                Some(gradient_global_scale),
                Some(random_state),
            )
        })
        .unwrap();
        assert_eq!(output, cyclic_matrix(4, 4, &[1728.0]));
        assert_eq!(
            pullback.apply(cyclic_matrix(4, 4, &[24.0])),
            Ok((
                MaybeZero::Value(cyclic_matrix(4, 8, &[1728.0])),
                MaybeZero::Value(cyclic_matrix(8, 4, &[1152.0])),
                MaybeZero::Zero(ArrayType::scalar(DataType::F32)),
                MaybeZero::Zero(ArrayType::scalar(DataType::F32)),
                MaybeZero::Zero(ArrayType::scalar(DataType::F32)),
                RandomState::new(MaybeZero::Zero(ArrayType::new_static(DataType::Zero, [2]))),
            )),
        );
    }

    #[test]
    fn test_block_scaled_dot_differentiation_nvfp4_training() {
        // Specialize the stochastic draws only. Regenerating the noise from each supplied state must give
        // the same gradients as passing the portable noise arrays directly.
        type Input = DomainTracer<EagerArrayContext>;

        struct StochasticQuantizer(Arc<Mutex<BTreeSet<Vec<usize>>>>);

        impl BlockQuantizer<Input> for StochasticQuantizer {
            fn quantize(
                &self,
                input: &Input,
                format: BlockScaleFormat,
                block_axes: &[usize],
                global_scale: Option<BlockGlobalScale<'_, Input>>,
                state: Option<&RandomState<Input>>,
            ) -> Result<Option<(Input, Input)>, ProgramError> {
                let Some(state) = state else { return Ok(None) };
                self.0.lock().unwrap().insert(block_axes.to_vec());
                let (_, noise) = state.clone().random_uniform(&input.r#type())?;
                let quantized = input.block_quantize_with_options(
                    format.block_size,
                    format.element_type,
                    format.scale_type,
                    format.scale_rule,
                    block_axes,
                    global_scale.map(|scale| scale.scale()),
                    Some(&noise),
                )?;
                Ok(Some((quantized.elements, quantized.scales)))
            }
        }

        // The same random state reproduces the gradients of the recipe, while a different random state changes them.
        let dimensions = DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new());
        let configuration = BlockScaledDotConfiguration::nvfp4_training(dimensions);
        let function = block_scaled_dot::<EagerArrayContext>(configuration.clone()).unwrap();
        let axes = Arc::new(Mutex::new(BTreeSet::new()));
        let options = configuration.clone().with_quantizer(StochasticQuantizer(axes.clone()));
        let specialized = block_scaled_dot::<EagerArrayContext>(options).unwrap();
        let values = |rows: usize, columns: usize, phase: f64| {
            Array::from_elements::<f64>(
                ArrayType::new_static(DataType::F64, [rows, columns]),
                &(0..rows * columns).map(|index| (index as f64 * 0.37 + phase).sin()).collect::<Vec<_>>(),
            )
            .unwrap()
            .convert_element_type(DataType::F32)
            .unwrap()
        };
        let (lhs, rhs, seed) = (values(32, 32, 0.1), values(16, 32, 0.7), values(32, 16, 1.3));
        let gradients = |function: &BlockScaledDot<EagerArrayContext>, key: u64| {
            let state = RandomState::from_seed(RandomAlgorithm::ThreeFry, key).unwrap();
            let (_, pullback) = differentiate_at((lhs.clone(), rhs.clone()))
                .with_captures(state)
                .vjp(|(lhs, rhs), state| function.call(lhs, rhs, None, None, None, Some(state)))
                .unwrap();
            pullback.apply_materialized(seed.clone()).unwrap()
        };
        let (lhs_cotangent, rhs_cotangent) = gradients(&function, 1);
        assert_eq!(gradients(&specialized, 1), (lhs_cotangent.clone(), rhs_cotangent.clone()));
        assert_eq!(*axes.lock().unwrap(), BTreeSet::from([vec![1], vec![2]]));
        assert_ne!(gradients(&function, 2).0, lhs_cotangent);

        // Specialize the contractions only. A hook that stages the portable contraction itself must give the same
        // gradients. It receives the forward product, then the product of the seed with the right input for the
        // gradient of the left input, and the product of the seed with the left input for that of the right one.
        struct ContractionQuantizer {
            requests: Arc<Mutex<Vec<(DotDimensionNumbers, DataType, DataType)>>>,
            accept: bool,
        }

        impl BlockQuantizer<Input> for ContractionQuantizer {
            fn scaled_dot(
                &self,
                lhs: &BlockQuantizedValue<Input>,
                rhs: &BlockQuantizedValue<Input>,
                dimensions: &DotDimensionNumbers,
                accumulation_type: DataType,
                data_type: DataType,
            ) -> Result<Option<Input>, ProgramError> {
                self.requests.lock().unwrap().push((dimensions.clone(), accumulation_type, data_type));
                if !self.accept {
                    return Ok(None);
                }

                let output = lhs.scaled_dot(rhs, Some(dimensions), Some(accumulation_type))?;
                Ok(Some(output.convert_element_type(data_type)?))
            }
        }

        let requests = Arc::new(Mutex::new(Vec::new()));
        let quantizer = ContractionQuantizer { requests: requests.clone(), accept: true };
        let specialized =
            block_scaled_dot::<EagerArrayContext>(configuration.clone().with_quantizer(quantizer)).unwrap();
        assert_eq!(gradients(&specialized, 1), (lhs_cotangent.clone(), rhs_cotangent.clone()));
        let request = |lhs: usize, rhs: usize| {
            (DotDimensionNumbers::new(vec![lhs], vec![rhs], vec![0], vec![0]), DataType::F32, DataType::F32)
        };
        let accepted = requests.lock().unwrap().clone();
        assert_eq!(accepted, vec![request(2, 2), request(2, 2), request(2, 1), request(1, 1)]);

        // Each declined contraction goes directly to the portable product. In particular, the backward rule must not
        // offer the same contraction again at the computation precision.
        requests.lock().unwrap().clear();
        let quantizer = ContractionQuantizer { requests: requests.clone(), accept: false };
        let fallback = block_scaled_dot::<EagerArrayContext>(configuration.with_quantizer(quantizer)).unwrap();
        assert_eq!(gradients(&fallback, 1), (lhs_cotangent.clone(), rhs_cotangent.clone()));
        assert_eq!(*requests.lock().unwrap(), accepted);

        // The gradients equal a reference built from the public quantization capabilities. The input gradient
        // contracts the seed, quantized along `N` with the first noise draw, with the tiled weight, which forward
        // quantization also uses. The weight gradient contracts the Hadamard transforms of the seed and the left input,
        // quantized along `M` with the second noise draw. Every tensor uses its current global scale.
        let quantize = |value: &Array, axes: Vec<isize>, noise: Option<&Array>| {
            let global_scale = value
                .abs()
                .unwrap()
                .reduce(&(0..value.r#type().rank()).collect::<Vec<_>>(), ReductionKind::Max)
                .unwrap()
                .div(&Array::scalar(6.0f32 * 448.0).unwrap())
                .unwrap();
            let quantized = value
                .block_quantize_with_options(
                    16,
                    DataType::F4E2M1FN,
                    DataType::F8E4M3FN,
                    BlockScaleRule::Standard,
                    axes.clone(),
                    Some(&global_scale),
                    noise,
                )
                .unwrap();
            quantized.block_dequantize(axes, DataType::F32).unwrap()
        };
        let rank_three = |value: &Array| {
            let dimensions = value.r#type().static_shape().unwrap().dimensions().to_vec();
            value
                .reshape(Shape::new(vec![
                    Dimension::Static(1),
                    Dimension::Static(dimensions[0]),
                    Dimension::Static(dimensions[1]),
                ]))
                .unwrap()
        };
        let noise_type = ArrayType::new_static(DataType::F32, [1, 32, 16]);
        let state = RandomState::from_seed(RandomAlgorithm::ThreeFry, 1).unwrap();
        let (state, input_gradient_noise) = state.random_uniform(&noise_type).unwrap();
        let (_, weight_gradient_noise) = state.random_uniform(&noise_type).unwrap();
        let weight = quantize(&rank_three(&rhs), vec![1, 2], None);
        let expected_lhs = quantize(&rank_three(&seed), vec![2], Some(&input_gradient_noise))
            .dot(&weight, &DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]))
            .unwrap();
        let expected_rhs = quantize(
            &BlockScaledDotConfiguration::apply_hadamard_transform(&rank_three(&seed)).unwrap(),
            vec![1],
            Some(&weight_gradient_noise),
        )
        .dot(
            &quantize(
                &BlockScaledDotConfiguration::apply_hadamard_transform(&rank_three(&lhs)).unwrap(),
                vec![1],
                None,
            ),
            &DotDimensionNumbers::new(vec![1], vec![1], vec![0], vec![0]),
        )
        .unwrap();

        // The contractions accumulate in different orders, so the gradients agree within a tolerance relative to the
        // largest magnitude of each reference.
        let expected_lhs = expected_lhs.reshape(lhs.r#type().shape().clone()).unwrap();
        let expected_rhs = expected_rhs.reshape(rhs.r#type().shape().clone()).unwrap();
        let magnitude =
            |value: &Array| value.to_f64s().into_iter().fold(0.0f64, |maximum, value| maximum.max(value.abs()));
        assert_abs_diff_eq!(lhs_cotangent, expected_lhs, epsilon = 1e-5 * magnitude(&expected_lhs));
        assert_abs_diff_eq!(rhs_cotangent, expected_rhs, epsilon = 1e-5 * magnitude(&expected_rhs));
    }

    #[test]
    fn test_block_scaled_dot_manual_variation() {
        // The NVIDIA recipe combines values that its rules create (e.g., the Hadamard signs and butterflies, the bounds
        // of current global scales, and the stochastic rounding noise drawn from an invariant random state) with the
        // varying left input and output cotangent. Inside a manual region whose rows are sharded over `x`, every device
        // therefore computes the forward and backward rules of its own shard, so the outputs and the left gradient
        // concatenate the results of the two shards, and the gradient of the invariant right input sums them.
        let configuration = BlockScaledDotConfiguration::nvfp4_training(DotDimensionNumbers::new(
            vec![1],
            vec![1],
            Vec::new(),
            Vec::new(),
        ));
        let function =
            block_scaled_dot::<ProjectedContext<EagerArrayIrContext, ArrayType>>(configuration.clone()).unwrap();
        let reference = block_scaled_dot::<EagerArrayContext>(configuration).unwrap();
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharded_rows =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])
                .unwrap();
        let values = |count: usize, phase: f64| {
            (0..count).map(|index| (index as f64 * 0.37 + phase).sin() as f32).collect::<Vec<_>>()
        };
        let (lhs, rhs, seed) = (values(512, 0.1), values(256, 0.7), values(512, 1.3));
        let output_type = ArrayType::new_static(DataType::F32, [32, 16]).with_sharding(sharded_rows.clone()).unwrap();
        let evaluate = |lhs: &[f32], rows: Sharding, state: RandomState<Array>, keys: Sharding| {
            let (output, pullback) = differentiate_at((
                ArrayIrValue::Array(Array::matrix(lhs.len() / 16, 16, lhs.to_vec()).unwrap()),
                ArrayIrValue::Array(Array::matrix(16, 16, rhs.clone()).unwrap()),
            ))
            .with_captures(state.map_parameters(ArrayIrValue::Array).unwrap())
            .vjp(|(lhs, rhs), state| {
                let output = shard_map(
                    |(lhs, rhs, state): (
                        ProjectedValue<ArrayType, DomainTracer<EagerArrayIrContext>>,
                        ProjectedValue<ArrayType, DomainTracer<EagerArrayIrContext>>,
                        RandomState<ProjectedValue<ArrayType, DomainTracer<EagerArrayIrContext>>>,
                    )| function.call(lhs, rhs, None, None, None, Some(state)),
                    (
                        ValueProjection::<ArrayType>::into_projected(lhs)?,
                        ValueProjection::<ArrayType>::into_projected(rhs)?,
                        RandomState::new(ValueProjection::<ArrayType>::into_projected(state.into_value())?),
                    ),
                    mesh.clone(),
                    (rows, Sharding::replicated(mesh.clone(), 2), RandomState::new(keys)),
                    sharded_rows.clone(),
                    ShardMapOptions::new(),
                )?;
                Ok::<_, ProgramError>(output.into_value())
            })
            .unwrap();
            let (lhs_cotangent, rhs_cotangent) = pullback
                .apply_materialized(ArrayIrValue::Array(Array::from_elements(output_type.clone(), &seed).unwrap()))
                .unwrap();
            (output, lhs_cotangent, rhs_cotangent)
        };
        let shard = |lhs: &[f32], seed: &[f32], key| {
            let (output, pullback) = differentiate_at((
                Array::matrix(16, 16, lhs.to_vec()).unwrap(),
                Array::matrix(16, 16, rhs.clone()).unwrap(),
            ))
            .with_captures(RandomState::from_seed(RandomAlgorithm::ThreeFry, key).unwrap())
            .vjp(|(lhs, rhs), state| reference.call(lhs, rhs, None, None, None, Some(state)))
            .unwrap();
            let (lhs_cotangent, rhs_cotangent) =
                pullback.apply_materialized(Array::matrix(16, 16, seed.to_vec()).unwrap()).unwrap();
            (output, lhs_cotangent, rhs_cotangent)
        };

        // Each device runs the eager rules on its own shard with the same random state.
        let (output, lhs_cotangent, rhs_cotangent) = evaluate(
            &lhs,
            sharded_rows.clone(),
            RandomState::from_seed(RandomAlgorithm::ThreeFry, 1).unwrap(),
            Sharding::replicated(mesh.clone(), 1),
        );
        let (first_output, first_lhs_cotangent, first_rhs_cotangent) = shard(&lhs[..256], &seed[..256], 1);
        let (second_output, second_lhs_cotangent, second_rhs_cotangent) = shard(&lhs[256..], &seed[256..], 1);
        assert_eq!(
            output,
            ArrayIrValue::Array(
                Array::from_elements(
                    output_type.clone(),
                    &[first_output.elements::<f32>().unwrap(), second_output.elements::<f32>().unwrap()].concat(),
                )
                .unwrap(),
            ),
        );
        assert_eq!(
            lhs_cotangent,
            ArrayIrValue::Array(
                Array::matrix(
                    32,
                    16,
                    [first_lhs_cotangent.elements::<f32>().unwrap(), second_lhs_cotangent.elements::<f32>().unwrap()]
                        .concat(),
                )
                .unwrap(),
            ),
        );
        assert_eq!(rhs_cotangent, ArrayIrValue::Array(first_rhs_cotangent.add(&second_rhs_cotangent).unwrap()));

        // When only the random state varies, both devices compute the same forward product. The composite aligns both
        // matrices before the call, so reverse mode sums both gradients across the independent draws.
        let (output, lhs_cotangent, rhs_cotangent) = evaluate(
            &lhs[..256],
            Sharding::replicated(mesh.clone(), 2),
            RandomState::new(Array::vector(vec![1u64, 0, 2, 0]).unwrap()),
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap(),
        );
        let (second_output, second_lhs_cotangent, second_rhs_cotangent) = shard(&lhs[..256], &seed[256..], 2);
        assert_eq!(first_output, second_output);
        assert_eq!(
            output,
            ArrayIrValue::Array(
                Array::from_elements(output_type, &first_output.elements::<f32>().unwrap().repeat(2)).unwrap()
            ),
        );
        assert_eq!(lhs_cotangent, ArrayIrValue::Array(first_lhs_cotangent.add(&second_lhs_cotangent).unwrap()));
        assert_eq!(rhs_cotangent, ArrayIrValue::Array(first_rhs_cotangent.add(&second_rhs_cotangent).unwrap()));
    }

    #[test]
    fn test_parallel_block_scaled_dot() {
        type Context = ProjectedContext<EagerArrayIrContext, ArrayType>;
        type Matrix = ProjectedValue<ArrayType, DomainTracer<EagerArrayIrContext>>;
        type Input = DomainTracer<Context>;

        // Model a backend that reads `bf16` weights, supplies transformed activations and leaves the gathered weights
        // to the portable quantizer. Both saved orientations must preserve their manual variation.
        struct PairedQuantizer;

        impl BlockQuantizer<Input> for PairedQuantizer {
            fn rhs_precision(&self, format: BlockScaleFormat) -> Option<DataType> {
                assert_eq!(format, BlockScaleFormat::nvfp4());
                Some(DataType::BF16)
            }

            fn quantize_with_hadamard(
                &self,
                input: &Input,
                format: BlockScaleFormat,
                state: Option<&RandomState<Input>>,
            ) -> Result<Option<[BlockQuantizedValue<Input>; 2]>, ProgramError> {
                assert!(state.is_none());
                let pack = |value: &Input| {
                    let maximum = value.abs()?.reduce(&[0, 1, 2], ReductionKind::Max)?;
                    value.block_quantize_with_options(
                        format.block_size,
                        format.element_type,
                        format.scale_type,
                        format.scale_rule,
                        [2],
                        Some(&format.current_scale(&maximum)?),
                        None,
                    )
                };
                let transformed = BlockScaledDotConfiguration::apply_hadamard_transform(input)?;
                Ok(Some([pack(input)?, pack(&transformed.transpose([0, 2, 1])?)?]))
            }
        }

        let dimensions = DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new());
        let configuration =
            BlockScaledDotConfiguration::nvfp4_training(dimensions).with_stochastic_gradient_rounding(false);
        let rounding = configuration.clone().with_rhs_precision(DataType::BF16);
        let plain = block_scaled_dot::<Context>(rounding.clone()).unwrap();
        let packed = parallel_block_scaled_dot::<Context>(rounding, "x").unwrap();
        let options = configuration.clone().with_quantizer(PairedQuantizer);
        let paired = parallel_block_scaled_dot::<Context>(options, "x").unwrap();
        let full_precision = parallel_block_scaled_dot::<Context>(configuration.clone(), "x").unwrap();
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let rows =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])
                .unwrap();

        // Each device owns a complete tile. The first tile must use the maximum of the second one, including
        // when the input gradient reads the saved weights with the tile scales expanded in the other direction.
        let lhs = cyclic_matrix(32, 16, &[1.0, -0.5, 0.75]);
        let rhs = Array::matrix(
            32,
            16,
            (0..512).map(|index| (index as f32 * 0.17).sin() * if index < 256 { 0.001 } else { 8.0 }).collect(),
        )
        .unwrap();
        let seed_type = ArrayType::new_static(DataType::F32, [32, 32]).with_sharding(rows.clone()).unwrap();
        let seed =
            Array::from_elements(seed_type, &(0..1024).map(|i| (i as f32 * 0.43).cos()).collect::<Vec<_>>()).unwrap();
        let evaluate = |gathered: Option<&BlockScaledDot<Context>>, rhs: &Array| {
            let (output, pullback) =
                differentiate_at((ArrayIrValue::Array(lhs.clone()), ArrayIrValue::Array(rhs.clone())))
                    .vjp(|(lhs, rhs)| {
                        let output = shard_map(
                            |(lhs, rhs): (Matrix, Matrix)| {
                                if let Some(gathered) = gathered {
                                    gathered.call(lhs, rhs, None, None, None, None)
                                } else {
                                    // The reference reads the gathered weights with the same configuration.
                                    plain.call(lhs, rhs.parallel_all_gather_tiled("x", 0)?, None, None, None, None)
                                }
                            },
                            (
                                ValueProjection::<ArrayType>::into_projected(lhs)?,
                                ValueProjection::<ArrayType>::into_projected(rhs)?,
                            ),
                            mesh.clone(),
                            (rows.clone(), rows.clone()),
                            rows.clone(),
                            ShardMapOptions::new(),
                        )?;
                        Ok::<_, ProgramError>(output.into_value())
                    })
                    .unwrap();
            (output, pullback.apply_materialized(ArrayIrValue::Array(seed.clone())).unwrap())
        };
        // With the same configuration, the gathered product equals the plain product on the gathered weights for the
        // output and both cotangents.
        let expected = evaluate(None, &rhs);
        assert_eq!(evaluate(Some(&packed), &rhs), expected);

        // A recipe that declares its precision must agree with the configured precision and with explicitly rounded
        // weights. Keeping those weights in `f32` also checks that the weight cotangent keeps their type and is not
        // rounded, because `bf16` cannot represent it.
        let rounded = rhs.reduce_precision(8, 7).unwrap();
        assert_eq!(evaluate(Some(&paired), &rhs), expected);
        assert_eq!(evaluate(Some(&full_precision), &rounded), expected);
        assert_ne!(expected.1.1, expected.1.1.reduce_precision(8, 7).unwrap());

        // A one-dimensional weight block would need a different encoding along the opposite axis.
        assert!(matches!(
            parallel_block_scaled_dot::<Context>(configuration.with_tiled_rhs_scales(false), "x"),
            Err(error) if error == ProgramError::from(TypeError::invalid(
                "a gathered right input requires a floating-point matrix with current scaling, tiled NVFP4 weights \
                 and quantized gradients",
            )),
        ));
    }

    #[test]
    fn test_block_scaled_dot_rules_normalize_rhs() {
        struct RoundedWeights(DataType);

        impl BlockQuantizer<Array> for RoundedWeights {
            fn rhs_precision(&self, format: BlockScaleFormat) -> Option<DataType> {
                assert_eq!(format, BlockScaleFormat::nvfp4());
                Some(self.0)
            }

            fn quantize(
                &self,
                input: &Array,
                format: BlockScaleFormat,
                block_axes: &[usize],
                global_scale: Option<BlockGlobalScale<'_, Array>>,
                state: Option<&RandomState<Array>>,
            ) -> Result<Option<(Array, Array)>, ProgramError> {
                assert!(state.is_none());
                let Some(scale) = global_scale else {
                    assert_eq!(block_axes, &[2]);
                    return Ok(None);
                };
                if let Some(maximum) = scale.maximum() {
                    assert_eq!(maximum, &input.abs()?.reduce(&[0, 1, 2], ReductionKind::Max)?);
                    assert_eq!(scale.scale(), &format.current_scale(maximum)?);
                } else {
                    assert_eq!(block_axes, &[1, 2]);
                    assert_eq!(scale.scale(), &Array::scalar(0.25f32)?);
                }
                Ok(None)
            }

            fn quantize_with_transpose(
                &self,
                input: &Array,
                format: BlockScaleFormat,
                global_scale: BlockGlobalScale<'_, Array>,
            ) -> Result<Option<(Array, Array, Array)>, ProgramError> {
                let maximum = Array::scalar(1.0f32)?;
                assert_eq!(input.abs()?.reduce(&[0, 1, 2], ReductionKind::Max)?, maximum);
                assert_eq!(global_scale.maximum(), Some(&maximum));
                assert_eq!(global_scale.scale(), &format.current_scale(&maximum)?);
                Ok(None)
            }
        }

        // The largest weight rounds to one at `bf16`. With a configured precision, the portable recipe must measure
        // that value and pack both orientations exactly as it does for explicitly rounded weights.
        let dimensions = DotDimensionNumbers::new(vec![1], vec![1], Vec::new(), Vec::new());
        let configuration = BlockScaledDotConfiguration::nvfp4_training(dimensions.clone());
        let lhs = cyclic_matrix(16, 16, &[0.0]);
        let rhs = cyclic_matrix(32, 16, &[1.003, -0.125, 0.5]);
        let rounded = rhs.reduce_precision(8, 7).unwrap();
        let options = configuration.clone().into();
        let rules = BlockScaledDotRules::new(&options, &lhs.r#type(), &rhs.r#type()).unwrap();
        let (_, expected) = rules.quantize_inputs(&lhs, &rounded, None, None).unwrap();
        assert_eq!(expected.global_scale, Some(Array::scalar(1.0f32 / 2688.0).unwrap()));
        let options = configuration.clone().with_rhs_precision(DataType::BF16).into();
        let rules = BlockScaledDotRules::new(&options, &lhs.r#type(), &rhs.r#type()).unwrap();
        let (_, ordinary) = rules.quantize_inputs(&lhs, &rhs, None, None).unwrap();
        let (prepared, transposed) = rules.prepare_rhs(&rhs).unwrap();
        assert_eq!(ordinary, expected);
        assert_eq!(prepared, ordinary);
        assert_eq!(transposed, BlockScaledDotRules::transpose_tiles(&ordinary).unwrap());

        // Weights that are all zero keep the smallest positive scale.
        let (_, zero) = rules.quantize_inputs(&lhs, &cyclic_matrix(32, 16, &[0.0]), None, None).unwrap();
        assert_eq!(zero.global_scale, Some(Array::scalar(f32::MIN_POSITIVE).unwrap()));

        // A recipe that declares the same precision sees the rounded weights and their maximum on both the ordinary and
        // paired paths, including when the paired encoder declines.
        let options = configuration.clone().with_quantizer(RoundedWeights(DataType::BF16));
        let rules = BlockScaledDotRules::new(&options, &lhs.r#type(), &rhs.r#type()).unwrap();
        assert_eq!(rules.quantize_inputs(&lhs, &rhs, None, None).unwrap().1, ordinary);
        assert_eq!(rules.prepare_rhs(&rhs).unwrap(), (prepared, transposed));

        // At `f16` the largest weight rounds to `1 + 2^-10`, which `bf16` cannot represent, so the recipe must measure
        // and pack that value.
        let largest = 1.0f32 + 1.0 / 1024.0;
        let wide = cyclic_matrix(32, 16, &[1.001, -0.125, 0.5]);
        let kept = cyclic_matrix(32, 16, &[largest, -0.125, 0.5]);
        let options = configuration.clone().into();
        let rules = BlockScaledDotRules::new(&options, &lhs.r#type(), &rhs.r#type()).unwrap();
        let expected = rules.quantize_inputs(&lhs, &kept, None, None).unwrap();
        assert_eq!(expected.1.global_scale, Some(Array::scalar(largest / 2688.0).unwrap()));
        let options = configuration.clone().with_rhs_precision(DataType::F16).into();
        let rules = BlockScaledDotRules::new(&options, &lhs.r#type(), &rhs.r#type()).unwrap();
        assert_eq!(rules.quantize_inputs(&lhs, &wide, None, None), Ok(expected));

        // A format with `BlockScaleRule::Nvfp4` bypasses the recipe, including the precision that it declares, so only
        // the configured precision applies to it.
        let rule = BlockScaleRule::four_over_six(Nvfp4GlobalScaling::PerGroup);
        let grouped = configuration.clone().with_rhs_format(BlockScaleFormat::nvfp4().with_scale_rule(rule));
        let options = grouped.clone().into();
        let rules = BlockScaledDotRules::new(&options, &lhs.r#type(), &rhs.r#type()).unwrap();
        let expected = rules.quantize_inputs(&lhs, &rounded, None, None).unwrap();
        let options = grouped.with_rhs_precision(DataType::BF16).with_quantizer(RoundedWeights(DataType::F16));
        let rules = BlockScaledDotRules::new(&options, &lhs.r#type(), &rhs.r#type()).unwrap();
        assert_eq!(rules.quantize_inputs(&lhs, &rhs, None, None), Ok(expected));

        // Weights that are natively `bf16` are already at that precision, so the configured precision stages nothing
        // after their normalization.
        let (_, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
            |rhs: Tracer<_>| {
                let options = configuration.clone().with_rhs_precision(DataType::BF16).into();
                let rules = BlockScaledDotRules::new(&options, &lhs.r#type(), &rhs.r#type())?;

                rules.normalize_rhs(&rhs)
            },
            ArrayType::new_static(DataType::BF16, [32, 16]),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:bf16[32, 16] .
                let %1:f32[32, 16] = convert_element_type [data_type=f32] %0
                    %2:f32[1, 32, 16] = reshape [shape=[1, 32, 16]] %1
                in (%2)
            "}
            .trim_end(),
        );

        // A configuration cannot select another precision than the one that the recipe reads, and a recipe cannot
        // declare a precision outside the supported data types.
        let options = configuration
            .clone()
            .with_rhs_precision(DataType::F16)
            .with_quantizer(RoundedWeights(DataType::BF16));
        let rules = BlockScaledDotRules::new(&options, &lhs.r#type(), &rhs.r#type()).unwrap();
        assert_eq!(
            rules.quantize_inputs(&lhs, &rhs, None, None),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` right-hand side precision `f16` differs from the precision `bf16` of the \
                 block quantizer",
            )))),
        );
        let options = configuration.clone().with_quantizer(RoundedWeights(DataType::I32));
        let rules = BlockScaledDotRules::new(&options, &lhs.r#type(), &rhs.r#type()).unwrap();
        assert_eq!(
            rules.quantize_inputs(&lhs, &rhs, None, None),
            Err(ProgramError::from(TypeError::invalid(format!(
                "`{BLOCK_SCALED_DOT_NAME}` block quantizer right-hand side precision must be one of `bf16`, `f16`, \
                 `f32`, and `f64` but got `i32`",
            )))),
        );

        // A matching configuration is accepted. A caller-supplied scale is never replaced by a scale computed from the
        // rounded weights.
        let options = configuration
            .with_rhs_precision(DataType::BF16)
            .with_hadamard_transform(false)
            .with_global_scaling(BlockScaledGlobalScaling::Provided)
            .with_quantizer(RoundedWeights(DataType::BF16));
        let rules = BlockScaledDotRules::new(&options, &lhs.r#type(), &rhs.r#type()).unwrap();
        let scale = Array::scalar(0.25f32).unwrap();
        let (_, supplied) = rules.quantize_inputs(&lhs, &rhs, None, Some(&scale)).unwrap();
        assert_eq!(supplied.global_scale, Some(scale));

        // Unquantized backward contractions read the rounded weights for the input gradient. The weight gradient is
        // straight-through, so it keeps the type of the original weights and is not rounded.
        let configuration = BlockScaledDotConfiguration::new(dimensions, BlockScaleFormat::nvfp4());
        let lhs = cyclic_matrix(16, 16, &[1.003, 0.25, -0.5]);
        let seed = cyclic_matrix(16, 32, &[1.003, -0.5]);
        let backward = |options: BlockScaledDotOptions<Array>, rhs: &Array| {
            let rules = BlockScaledDotRules::new(&options, &lhs.r#type(), &rhs.r#type()).unwrap();
            let inputs =
                BlockScaledDotBackwardInputs::Inputs { lhs: &lhs, rhs, lhs_global_scale: None, rhs_global_scale: None };

            rules.backward(inputs, None, None, &seed).unwrap()
        };
        let (lhs_cotangent, rhs_cotangent) =
            backward(configuration.clone().with_rhs_precision(DataType::BF16).into(), &rhs);
        assert_ne!(lhs_cotangent, backward(configuration.clone().into(), &rhs).0);
        assert_eq!((lhs_cotangent, rhs_cotangent.clone()), backward(configuration.into(), &rounded));
        assert_eq!(rhs_cotangent.r#type().data_type(), DataType::F32);
        assert_ne!(rhs_cotangent, rhs_cotangent.reduce_precision(8, 7).unwrap());
    }

    #[test]
    fn test_block_scaled_dot_rules_quantize_tiled_rhs_scales() {
        // Tiled scales quantize the right input identically along either of its tile dimensions, so the forward and
        // input gradient contractions see the same quantized weight.
        let nvfp4 = BlockScaleFormat::new(4, DataType::F4E2M1FN, DataType::F8E4M3FN);
        let configuration = BlockScaledDotConfiguration::new(DotDimensionNumbers::matmul(), nvfp4)
            .with_quantized_backward(true)
            .with_tiled_rhs_scales(true);
        let (lhs, rhs) = (cyclic_matrix(4, 8, &[1.0]), cyclic_matrix(8, 4, &[1.0]));
        let options = configuration.into();
        let rules = BlockScaledDotRules::new(&options, &lhs.r#type(), &rhs.r#type()).unwrap();
        let weight = Array::from_elements::<f64>(
            ArrayType::new_static(DataType::F64, [1, 8, 8]),
            &(0..64).map(|index| (index as f64 * 0.91).cos() * (1.0 + (index / 16) as f64)).collect::<Vec<_>>(),
        )
        .unwrap()
        .convert_element_type(DataType::F32)
        .unwrap();
        let tiles = rules.quantize(&weight, nvfp4, [1, 2], GlobalScale::None, None).unwrap();
        assert_eq!(tiles.scales.r#type().into_owned(), ArrayType::new_static(DataType::F8E4M3FN, [1, 2, 2]));
        let dequantize = |axis: usize| {
            let quantized = BlockScaledDotRules::expand_tiles(&tiles, 4, axis).unwrap();
            quantized.block_dequantize([axis as isize], DataType::F32).unwrap()
        };
        assert_eq!(dequantize(1), dequantize(2));
        let quantized = rules.quantize(&weight, nvfp4, [2], GlobalScale::None, None).unwrap();
        assert_ne!(quantized.block_dequantize([2], DataType::F32).unwrap(), dequantize(2));
    }

    #[test]
    fn test_block_scaled_dot_rules_specialized_dot() {
        struct FixedOutput(ArrayType);

        impl BlockQuantizer<ArrayType> for FixedOutput {
            fn scaled_dot(
                &self,
                lhs: &BlockQuantizedValue<ArrayType>,
                rhs: &BlockQuantizedValue<ArrayType>,
                dimensions: &DotDimensionNumbers,
                accumulation_type: DataType,
                data_type: DataType,
            ) -> Result<Option<ArrayType>, ProgramError> {
                let _ = (lhs, rhs, dimensions, accumulation_type, data_type);
                Ok(Some(self.0.clone()))
            }
        }

        // A specialization may write a converted result, but it cannot drop the mesh or change the layout.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 3);
        let elements = ArrayType::new_static(DataType::F4E2M1FN, [1, 8, 16]).with_sharding(sharding.clone()).unwrap();
        let scales = ArrayType::new_static(DataType::F8E4M3FN, [1, 8, 1]).with_sharding(sharding.clone()).unwrap();
        let input = BlockQuantizedValue::new(elements, scales);
        let dimensions = DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![0]);
        let configuration = BlockScaledDotConfiguration::new(dimensions.clone(), BlockScaleFormat::nvfp4());
        let product = |output| {
            let options = configuration.clone().with_quantizer(FixedOutput(output));
            let rules = BlockScaledDotRules::new(&options, &input.elements, &input.elements).unwrap();
            rules.specialized_dot(&input, &input, &dimensions, DataType::F32, DataType::BF16)
        };

        let expected = ArrayType::new_static(DataType::BF16, [1, 8, 8]).with_sharding(sharding).unwrap();
        assert_eq!(product(expected.clone()), Ok(Some(expected.clone())));
        for output in [
            expected.clone().with_data_type(DataType::F32),
            expected.clone().with_sharding(None).unwrap(),
            expected.clone().with_layout(Layout::Tiled(TiledLayout::new(vec![1, 2, 0], Vec::new()))),
        ] {
            assert_eq!(
                product(output.clone()),
                Err(ProgramError::from(TypeError::invalid(format!(
                    "`{BLOCK_SCALED_DOT_NAME}` specialized contraction must have type `{expected}` but got `{output}`",
                )))),
            );
        }
    }
}
