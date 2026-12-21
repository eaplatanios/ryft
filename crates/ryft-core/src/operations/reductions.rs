//! Operations that reduce array elements along selected axes, either by combining them or by locating an extremal one.
//! Each reduction is defined by an [`Operation`] type together with a value capability trait, whose functions apply it
//! to eager [`Array`]s and traced values alike, so the same code executes immediately or records into a program
//! depending on the value it runs on. Combining reductions share the [`ReduceOperation`] type and the [`Reduce`]
//! capability, with a [`ReductionKind`] selecting the combiner, while index reductions have their own operation types,
//! because they produce integer indices along exactly one axis. The reductions fall into the following groups:
//!
//!   - **Numeric Reductions:** [`Sum`](ReductionKind::Sum) adds and [`Product`](ReductionKind::Product) multiplies
//!     the reduced elements. [`Mean`](ReductionKind::Mean) divides their sum by the number of reduced elements.
//!   - **Extrema:** [`Max`](ReductionKind::Max) and [`Min`](ReductionKind::Min) select the largest and smallest
//!     reduced elements, propagating NaNs, ordering negative zero below positive zero, and comparing complex
//!     elements by their real parts first and their imaginary parts second.
//!   - **Logarithmic Sums of Exponentials:** [`LogSumExp`](ReductionKind::LogSumExp) computes `log(sum(exp(x)))`
//!     without overflowing for large finite inputs.
//!   - **Boolean Reductions:** [`Any`](ReductionKind::Any) and [`All`](ReductionKind::All) compute the disjunction and
//!     conjunction of Boolean elements.
//!   - **Index Reductions:** [`ArgMax`] and [`ArgMin`] (i.e., [`ArgMaxOperation`] and [`ArgMinOperation`]) compute
//!     the index of the largest and smallest element along one non-empty axis as an integer of a configurable data
//!     type. An axis that contains a NaN of either sign reports the index of its first NaN, and ties (including ties
//!     between `-0.0` and `+0.0`) select the lowest index. These are the semantics of JAX's
//!     [`jax.lax.argmax`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.argmax.html) and
//!     [`jax.lax.argmin`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.argmin.html).
//!
//! The reduced axes are removed from the output shape, and the remaining axes keep their order, as for StableHLO's
//! [`reduce`](https://openxla.org/stablehlo/spec#reduce). Sums, products, extrema, and Boolean reductions start from
//! their combiner identity (e.g., `0` for sums and `1` for products), so an empty axis produces that identity. Narrow
//! floating-point sums, products, means, and logarithmic sums of exponentials compute in `f32` before converting the
//! output back to the input data type. Empty floating-point and complex means compute NaNs before output conversion.
//!
//! Floating-point and complex sums and means are linear: their transposes broadcast the cotangent over the reduced
//! axes, dividing it by the number of reduced elements for means. Extrema route the tangent through selected elements,
//! splitting it evenly between ties. Products use the product rule without dividing by input elements, including at
//! zeros. Products, extrema, and logarithmic sums are differentiable but non-linear. Products and logarithmic sums
//! currently require statically shaped inputs for differentiation. Boolean reductions are not differentiable, and
//! index reductions produce integers whose tangents are structural zeros.
//!
//! # Example
//!
//! ```rust
//! # use ryft_core::{Array, ArgMax, ProgramError, Reduce};
//! # fn main() -> Result<(), ProgramError> {
//! let input = Array::matrix(2, 3, vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0])?;
//! let output = input.sum(&[1])?;
//! assert_eq!(output.elements::<f32>()?, vec![6.0, 15.0]);
//! assert_eq!(input.argmax(1)?, Array::vector(vec![2i32, 2])?);
//! # Ok(())
//! # }
//! ```

use std::collections::BTreeSet;
use std::fmt::Display;
use std::sync::Arc;

use half::{bf16, f16};
use num_complex::Complex;
use serde::{Deserialize, Serialize};

use ryft_macros::capability;

use crate::arrays::{
    Array, ArrayAddressing, ArrayBatch, ArrayBatchingPolicy, ArrayElement, ArrayExtentBatchingPolicy, ArrayIrContext,
    ArrayIrType, ArrayType, DataType, Dimension, DimensionOperation, DimensionType, DimensionValue,
    FloatingPointArrayElement, LinearResiduals, MeshAxisType, NumericArrayElement, Shape, Sharding, ShardingDimension,
    UnreducedKind, f4e2m1fn, f6e2m3fn, f6e3m2fn, f8e3m4, f8e4m3, f8e4m3b11fnuz, f8e4m3fn, f8e4m3fnuz, f8e5m2,
    f8e5m2fnuz, f8e5m3fnu, f8e8m0fnu, i1, i2, i4, u1, u2, u4,
};
use crate::axes::Axis;
use crate::batching::{
    BatchAxis, BatchableOperation, BatchingContext, BatchingDriver, BatchingError, InterpretableBatchableOperation,
};
use crate::contexts::{Context, ContextProjection, Domain, ProjectedContext, StagingContext};
use crate::differentiation::{
    DifferentiableOperation, DifferentiableType, DifferentiationContext, DifferentiationDriver, DifferentiationDual,
    DifferentiationError, DifferentiationPolicy, ElementwiseDerivativeAlignment, MemberDifferentiableOperation,
};
use crate::interpretation::{InterpretableOperation, InterpretationDriver};
use crate::macros::{
    check_count, dispatch_on_array_element_type, impl_differentiable_operation, impl_non_differentiable_operation,
    impl_non_transposable_operation,
};
use crate::operations::Capability;
use crate::operations::arithmetic::{Add, Div, DivOperation, Mul, MulOperation, Sub};
use crate::operations::collectives::parallel_vary::ParallelVaryOperation;
use crate::operations::comparisons::{Compare, CompareOperation, ComparisonDirection};
use crate::operations::constants::constant::{ConstantOperation, DimensionConstant};
use crate::operations::constants::fill::Fill;
use crate::operations::constants::zero_like::ZeroLike;
use crate::operations::control_flow::select::Select;
use crate::operations::differentiation::linear_call::LinearCallOperation;
use crate::operations::dimensions::dimension_mul::DimensionMulOperation;
use crate::operations::dimensions::dimension_size::DimensionSizeOperation;
use crate::operations::dimensions::dimension_to_scalar::DimensionToScalarOperation;
use crate::operations::exponential::Exp;
use crate::operations::manipulation::broadcasting::{
    Broadcast, BroadcastOperation, DynamicBroadcast, DynamicBroadcastOperation,
};
use crate::operations::manipulation::concatenation::Concatenate;
use crate::operations::manipulation::conversions::{ConvertElementType, ConvertElementTypeOperation};
use crate::operations::manipulation::slicing::Slice;
use crate::operations::sharding::reshard::Reshard;
use crate::partial::PartiallyEvaluatableOperation;
use crate::programs::serialization::deserialize_bounded_records;
use crate::programs::{
    MaybeZero, Operation, OperationFormatter, OperationProjection, OperationProvider, ProgramError, RegionInterface,
    TypeError, Typed, Value, ValueDomainDispatch,
};
use crate::tracing::TracingContext;

/// Name of [`ReduceOperation`]. The reduction's [`ReductionKind`] is rendered as its `kind` attribute.
pub const REDUCE_OPERATION_NAME: &str = "reduce";

/// Kind of reduction performed by a [`ReduceOperation`]. Reductions collapse selected axes while preserving the order
/// of the remaining axes. Sums, extrema, and Boolean reductions combine elements directly while means and logarithmic
/// sums of exponentials additionally normalize or transform those elements. Backends may implement reductions of a
/// specific kind by decomposing them into several primitive operations.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReductionKind {
    /// Numeric sum reduction. The identity is `0` and the combiner is addition. Floating-point inputs narrower
    /// than `f32` accumulate in `f32`. Long eager floating-point and complex sums use pairwise addition to limit
    /// rounding error. The order of addition can differ across backends. Formats without a zero representation
    /// cannot supply the identity.
    Sum,

    /// Numeric product reduction. The identity is `1` and the combiner is multiplication. Floating-point inputs
    /// narrower than `f32` accumulate in `f32` before conversion back to the input data type. Integer products wrap
    /// in their input type. Note that, complex multiplication by `1 + 0i` is not exact for infinite components (its
    /// zero imaginary component meets them as `0 · ∞ = NaN`), so a complex factor that is exactly `1 + 0i` yields the
    /// other factor instead, which keeps the identity inert and complex infinities intact on every backend. Structural
    /// zeros are unsupported because their type cannot represent the empty product. Differentiation requires a static
    /// input shape and replicates reduced dimensions partitioned over explicit mesh axes before constructing the
    /// pairwise product rule.
    Product,

    /// Numeric mean reduction defined as a [`Sum`](Self::Sum) divided by the product of reduced extents. Narrow
    /// floating-point inputs accumulate and divide in `f32` before conversion back to the input data type. Empty
    /// floating-point and complex reductions compute NaNs, subject to the output format's conversion rules. Integer
    /// inputs retain their data type, wrap the sum and element count to that type, and use truncating division;
    /// empty integer reductions produce zero. An integer divisor that wraps to zero or an overflowing signed quotient
    /// returns an error during eager evaluation.
    Mean,

    /// Numerically stable logarithm of a sum of exponentials, `log(sum(exp(x)))`. The computation guards the maximum
    /// shift before exponentiating, avoiding overflow for large finite inputs:
    ///
    /// ```text
    /// m      = reduce_max(real(x))                // with a -∞ initial value
    /// safe_m = select(isfinite(m), m, 0)
    /// output = log(reduce_sum(exp(x - safe_m))) + safe_m
    /// ```
    ///
    /// The `safe_m` substitution is what the guard buys. Shifting by a raw maximum of `-∞` (the identity of a maximum,
    /// and therefore the output for an all-`-∞` slice or an empty reduction) would compute `-∞ - -∞ = NaN`.
    /// Substituting zero there leaves `log(0) + 0 = -∞`, which is the correct value of an empty or all-zero
    /// sum of exponentials. A maximum of `+∞` is guarded the same way, and a NaN input propagates as usual.
    ///
    /// Real floating-point formats that represent negative infinity and complex inputs are supported. Complex inputs
    /// are shifted by the maximum of their real components, which is the only component that affects the magnitude of
    /// an exponential, and their output is the principal logarithm of the shifted sum (so its imaginary component lies
    /// in `[-π, π]`) plus that shift. This reduction is the unweighted, unmasked subset of
    /// [`jax.nn.logsumexp`](https://docs.jax.dev/en/latest/_autosummary/jax.nn.logsumexp.html);
    /// weights, masks, and sign outputs are not supported.
    LogSumExp,

    /// Maximum reduction. Boolean inputs use disjunction, real numeric inputs propagate NaNs and order negative zero
    /// below positive zero, and complex inputs compare lexicographically by `(real, imaginary)`. The identity is the
    /// data type's smallest value under that ordering.
    Max,

    /// Minimum reduction. Boolean inputs use conjunction, real numeric inputs propagate NaNs and order negative zero
    /// below positive zero, and complex inputs compare lexicographically by `(real, imaginary)`. The identity is the
    /// data type's largest value under that ordering.
    Min,

    /// Boolean disjunction reduction. The identity is `false` and the combiner is the logical _or_ operation.
    /// Inputs must have [`DataType::Boolean`].
    Any,

    /// Boolean conjunction reduction. The identity is `true` and the combiner is the logical _and_ operation.
    /// Inputs must have [`DataType::Boolean`].
    All,
}

impl ReductionKind {
    /// Returns the name of this [`ReductionKind`], which program renderings and diagnostics use as the `kind` attribute
    /// of a [`ReduceOperation`] (e.g., `reduce [kind=sum, axes=[0]]`).
    #[inline]
    pub fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Product => "product",
            Self::Mean => "mean",
            Self::LogSumExp => "log_sum_exp",
            Self::Max => "max",
            Self::Min => "min",
            Self::Any => "any",
            Self::All => "all",
        }
    }

    /// Validates that a reduction of this kind supports elements of `data_type`, as documented on each kind, reporting
    /// a violation as an error that names `operation_name` (e.g., `reduce` or `parallel_reduce`). Reductions over
    /// different axes, such as an array axis or the participants of a named axis, share these requirements.
    pub(crate) fn validate_data_type(self, operation_name: &str, data_type: DataType) -> Result<(), TypeError> {
        if self == Self::LogSumExp {
            // Logarithmic sums are built from exponentials and logarithms, so they require the floating-point and
            // complex domain documented on `ReductionKind::LogSumExp`, restricted to formats that represent the
            // negative infinity that the maximum-shifted evaluation starts from.
            if !data_type.is_floating_point() && !data_type.is_complex() {
                return Err(TypeError::invalid(format!(
                    "`{operation_name}` with kind `{self}` requires floating-point or complex inputs but got \
                     `{data_type}`",
                )));
            }

            if !matches!(
                data_type,
                DataType::BF16
                    | DataType::F16
                    | DataType::F32
                    | DataType::F64
                    | DataType::F8E3M4
                    | DataType::F8E4M3
                    | DataType::F8E5M2
                    | DataType::C64
                    | DataType::C128,
            ) {
                return Err(TypeError::invalid(format!(
                    "`{operation_name}` with kind `{self}` requires a floating-point format that represents negative \
                     infinity but got `{data_type}`",
                )));
            }
            return Ok(());
        }

        let (requirement, supports_kind) = if matches!(self, Self::Any | Self::All) {
            ("Boolean", data_type.is_boolean())
        } else if matches!(self, Self::Max | Self::Min) {
            ("Boolean or numeric", data_type.is_boolean() || data_type.is_numeric() || data_type == DataType::Zero)
        } else if self == Self::Product {
            // A structural zero cannot represent the multiplicative identity of an empty product.
            ("numeric", data_type.is_numeric())
        } else {
            ("numeric", data_type.is_numeric() || data_type == DataType::Zero)
        };

        if !supports_kind {
            return Err(TypeError::invalid(format!(
                "`{operation_name}` with kind `{self}` requires {requirement} inputs but got `{data_type}`",
            )));
        }

        Ok(())
    }

    /// Returns the [`UnreducedKind`] whose pending cross-device reduction a reduction of this kind over `data_type`
    /// elements commutes with, or `None` when it commutes with none. A sum and a floating-point mean commute with a
    /// pending sum, and a maximum (respectively, minimum) commutes with a pending maximum (respectively, minimum), as
    /// in JAX's `reduce_sum`, `reduce_max`, and `reduce_min`. A product, a logarithmic sum of exponentials, a Boolean
    /// reduction, or a truncating integer mean of the per-device values differs from the same reduction of their
    /// combination.
    pub(crate) fn commuting_unreduced_kind(self, data_type: DataType) -> Option<UnreducedKind> {
        match self {
            Self::Sum => Some(UnreducedKind::Sum),
            Self::Mean if !data_type.is_integer() => Some(UnreducedKind::Sum),
            Self::Max => Some(UnreducedKind::Max),
            Self::Min => Some(UnreducedKind::Min),
            _ => None,
        }
    }

    /// Validates that a reduction of this kind can reduce `input_type` while it carries unreduced axes (i.e., while a
    /// cross-device reduction over those mesh axes is still pending), reporting a violation as an error that names
    /// `operation_name`. The reduction must commute with that pending reduction (refer to
    /// [`Self::commuting_unreduced_kind`]), and its output keeps the input's unreduced axes and kind.
    pub(crate) fn validate_unreduced_axes(self, operation_name: &str, input_type: &ArrayType) -> Result<(), TypeError> {
        if input_type.unreduced_axes().is_empty() {
            return Ok(());
        }
        let input_kind = input_type.unreduced_kind();
        match self.commuting_unreduced_kind(input_type.data_type()) {
            Some(kind) if kind == input_kind => Ok(()),
            Some(kind) => Err(TypeError::invalid(format!(
                "`{operation_name}` with kind `{self}` supports only unreduced inputs of kind `{kind}` but got kind \
                 `{input_kind}`",
            ))),
            None => Err(TypeError::invalid(format!(
                "`{operation_name}` with kind `{self}` cannot reduce inputs with unreduced axes",
            ))),
        }
    }
}

impl Display for ReductionKind {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}", self.name())
    }
}

impl From<UnreducedKind> for ReductionKind {
    /// Returns the reduction that combines the per-device values of a value that is unreduced with `kind`.
    #[inline]
    fn from(kind: UnreducedKind) -> Self {
        match kind {
            UnreducedKind::Sum => Self::Sum,
            UnreducedKind::Max => Self::Max,
            UnreducedKind::Min => Self::Min,
        }
    }
}

/// Represents an N-dimensional axis-collapsing reduction. [`ReduceOperation`] collapses the input array along `axes`
/// using the reduction described by [`kind`](Self::kind). The output rank is the input rank minus the number of reduced
/// axes; non-reduced axes keep their relative order.
///
/// Note that a deserialized [`ReduceOperation`] is untrusted until type inference accepts it, because inference is what
/// checks the axes and the requested output sharding against the input type and the reduction kind.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReduceOperation {
    /// Refer to the documentation of [`Self::axes`].
    #[serde(deserialize_with = "deserialize_bounded_records")]
    axes: Vec<usize>,

    /// Refer to the documentation of [`Self::kind`].
    kind: ReductionKind,

    /// Refer to the documentation of [`Self::with_output_sharding`].
    output_sharding: Option<Sharding>,
}

impl ReduceOperation {
    /// Creates a new [`ReduceOperation`] reducing along `axes` with the supplied `kind`. The input shape is not part
    /// of the operation payload. Instead, it is recoverable from the staged input types wherever a rule needs it.
    #[inline]
    pub fn new(axes: Vec<usize>, kind: ReductionKind) -> Self {
        Self { axes, kind, output_sharding: None }
    }

    /// Returns this [`ReduceOperation`] with the requested output sharding, or without a requested output
    /// sharding when `output_sharding` is [`None`]. Only [`ReductionKind::Sum`], [`ReductionKind::Max`], and
    /// [`ReductionKind::Min`] reductions support a requested output sharding, as JAX's `reduce_sum`,
    /// `reduce_max`, and `reduce_min` do.
    ///
    /// The rest of the request depends on the input type, so type inference validates it. Specifically, it must match
    /// the output rank and the input mesh and cannot reference automatic mesh axes. Requested unreduced axes defer
    /// cross-device reductions and must be explicit axes that shard a reduced dimension or are already unreduced on the
    /// input, and their [`UnreducedKind`] must be the one that this reduction defers (e.g., [`UnreducedKind::Max`] for
    /// [`ReductionKind::Max`]). Reduced axes cannot be requested, because inference preserves the input's reduced state
    /// and manual variation independently of placement, and an explicit manual-variation request must match the input.
    ///
    /// # Errors
    ///
    /// Returns a [`TypeError`] if `output_sharding` requests a sharding and this reduction's kind is not
    /// [`ReductionKind::Sum`], [`ReductionKind::Max`], or [`ReductionKind::Min`].
    pub fn with_output_sharding<S: Into<Option<Sharding>>>(mut self, output_sharding: S) -> Result<Self, TypeError> {
        let output_sharding = output_sharding.into();
        if output_sharding.is_some()
            && !matches!(self.kind, ReductionKind::Sum | ReductionKind::Max | ReductionKind::Min)
        {
            return Err(TypeError::invalid(format!(
                "`{}` with kind `{}` does not support a requested output sharding \
                 (only kinds `sum`, `max`, and `min` do)",
                REDUCE_OPERATION_NAME, self.kind,
            )));
        }
        self.output_sharding = output_sharding;
        Ok(self)
    }

    /// Returns the axes reduced by this [`ReduceOperation`].
    #[inline]
    pub fn axes(&self) -> &[usize] {
        self.axes.as_slice()
    }

    /// Returns the kind of reduction used by this [`ReduceOperation`].
    #[inline]
    pub fn kind(&self) -> ReductionKind {
        self.kind
    }

    /// Returns the requested output sharding, if any, for this [`ReduceOperation`].
    #[inline]
    pub fn output_sharding(&self) -> Option<&Sharding> {
        self.output_sharding.as_ref()
    }
}

impl Display for ReduceOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for ReduceOperation {
    type Type = ArrayType;

    #[inline]
    fn name(&self) -> &'static str {
        REDUCE_OPERATION_NAME
    }

    fn infer_output_types(
        &self,
        input_types: &[ArrayType],
        _region_interfaces: &[RegionInterface<ArrayType>],
    ) -> Result<Vec<ArrayType>, TypeError> {
        check_count!("input", input_types, 1, TypeError);
        let input = &input_types[0];
        let output = input.reduce(self.axes.as_slice(), self.kind)?;
        let Some(output_sharding) = &self.output_sharding else {
            return Ok(vec![output]);
        };

        // Deserialization constructs the operation directly, so type inference also validates the reduction kind.
        if !matches!(self.kind, ReductionKind::Sum | ReductionKind::Max | ReductionKind::Min) {
            return Err(TypeError::invalid(format!(
                "`{}` with kind `{}` does not support a requested output sharding \
                 (only kinds `sum`, `max`, and `min` do)",
                REDUCE_OPERATION_NAME, self.kind,
            )));
        }

        // The request must match the output rank and the input mesh. Reduced state and manual variation belong to
        // the input's semantics, so the request can neither ask for reduced axes nor change manual variation.
        if output_sharding.rank() != output.rank() {
            return Err(TypeError::invalid(format!(
                "`{}` output sharding rank ({}) does not match the output rank ({})",
                REDUCE_OPERATION_NAME,
                output_sharding.rank(),
                output.rank(),
            )));
        }

        if let Some(input_sharding) = input.sharding()
            && output_sharding.mesh() != input_sharding.mesh()
        {
            return Err(TypeError::invalid(format!(
                "`{REDUCE_OPERATION_NAME}` output sharding must use the same mesh as the input",
            )));
        }

        if !output_sharding.reduced_axes().is_empty() {
            return Err(TypeError::invalid(format!(
                "`{REDUCE_OPERATION_NAME}` output sharding cannot request reduced axes",
            )));
        }

        if !output_sharding.varying_manual_axes().is_empty()
            && input
                .sharding()
                .is_none_or(|sharding| output_sharding.varying_manual_axes() != sharding.varying_manual_axes())
        {
            return Err(TypeError::invalid(format!(
                "`{REDUCE_OPERATION_NAME}` output sharding cannot change manual variation",
            )));
        }

        // Automatic mesh axes are placed by the partitioner rather than by the program, so a placement request cannot
        // name them, whether as an unreduced axis or as an axis that shards an output dimension.
        let mut referenced_axes = output_sharding.unreduced_axes().iter().collect::<Vec<_>>();
        for dimension in output_sharding.dimensions() {
            if let ShardingDimension::Sharded(axis_names) = dimension {
                referenced_axes.extend(axis_names);
            }
        }

        if referenced_axes
            .iter()
            .any(|name| output_sharding.mesh().axis_type(name) == Some(MeshAxisType::Auto))
        {
            return Err(TypeError::invalid(format!(
                "`{REDUCE_OPERATION_NAME}` output sharding cannot reference automatic mesh axes",
            )));
        }

        // Requested unreduced axes defer cross-device sums, so each of them must name an axis whose sum is actually
        // pending (i.e., an explicit axis that shards one of the summed-over dimensions, or an axis over which the
        // input is already unreduced).
        if !output_sharding.unreduced_axes().is_empty() {
            let mut reducible_axes = BTreeSet::new();
            if let Some(input_sharding) = input.sharding() {
                for axis in self.axes.as_slice() {
                    if let ShardingDimension::Sharded(axis_names) = &input_sharding.dimensions()[*axis] {
                        reducible_axes.extend(
                            axis_names
                                .iter()
                                .filter(|name| input_sharding.mesh().axis_type(name) == Some(MeshAxisType::Explicit))
                                .map(String::as_str),
                        );
                    }
                }
                reducible_axes.extend(input_sharding.unreduced_axes().iter().map(String::as_str));
            }
            if !output_sharding.unreduced_axes().iter().all(|name| reducible_axes.contains(name.as_str())) {
                return Err(TypeError::invalid(format!(
                    "`{REDUCE_OPERATION_NAME}` output sharding unreduced axes must be among the explicit axes \
                     sharding the reduced dimensions or the input's unreduced axes",
                )));
            }
            let expected_kind = self.kind.commuting_unreduced_kind(input.data_type());
            if expected_kind != Some(output_sharding.unreduced_kind()) {
                return Err(TypeError::invalid(format!(
                    "`{}` with kind `{}` output sharding unreduced axes must have kind `{}` but got kind `{}`",
                    REDUCE_OPERATION_NAME,
                    self.kind,
                    expected_kind.map_or_else(|| "none".to_string(), |kind| kind.to_string()),
                    output_sharding.unreduced_kind(),
                )));
            }
        }

        // A placement request cannot discharge manual variation or manufacture reduction state.
        let output_sharding = output_sharding
            .clone()
            .with_reduced_axes(input.sharding().into_iter().flat_map(|sharding| sharding.reduced_axes()).cloned())
            .and_then(|sharding| {
                sharding.with_varying_manual_axes(
                    input.sharding().into_iter().flat_map(|sharding| sharding.varying_manual_axes()).cloned(),
                )
            })
            .map_err(|error| TypeError::invalid(error.to_string()))?;

        Ok(vec![output.with_sharding(output_sharding).map_err(|error| TypeError::invalid(error.to_string()))?])
    }

    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, self.name())?.bracketed(|operation| {
            operation.field("kind", self.kind)?;
            operation.field("axes", format_args!("{:?}", self.axes))?;
            if let Some(output_sharding) = &self.output_sharding {
                operation.field("output_sharding", output_sharding)?;
            }
            Ok(())
        })
    }
}

impl<D: Domain<Type = ArrayType>> InterpretableOperation<D> for ReduceOperation
where
    D::Value: Reduce,
{
    fn interpret<I: InterpretationDriver<D>>(
        &self,
        _context: &D,
        _driver: &I,
        inputs: &[D::Value],
    ) -> Result<Vec<D::Value>, ProgramError> {
        // The requested output sharding flows through `Reduce::reduce_sum` so that interpretation over staging values
        // (e.g., during program batching) preserves it. Only sums can carry a requested output sharding, and so every
        // other kind reduces through `Reduce::reduce`.
        check_count!("input", inputs, 1, ProgramError);
        Ok(vec![match self.kind {
            ReductionKind::Sum => inputs[0].reduce_sum(self.axes.as_slice(), self.output_sharding.clone())?,
            kind => inputs[0].reduce(self.axes.as_slice(), kind)?,
        }])
    }
}

impl<C: Context<Type = ArrayType, Operation: From<ReduceOperation>>> PartiallyEvaluatableOperation<C>
    for ReduceOperation
{
}

impl<C: Context<Type = ArrayType>, P: ArrayExtentBatchingPolicy<C>> BatchableOperation<C, ArrayBatchingPolicy<P>>
    for ReduceOperation
where
    ReduceOperation: InterpretableOperation<C>,
{
    fn batch<D: BatchingDriver<C, ArrayBatchingPolicy<P>>>(
        &self,
        context: &BatchingContext<C, ArrayBatchingPolicy<P>>,
        _driver: &D,
        inputs: &[ArrayBatch<C::Value>],
    ) -> Result<Vec<ArrayBatch<C::Value>>, BatchingError> {
        // The reduced axes are expressed in the per-item coordinate system, so the rule lifts them past the inserted
        // batch dimension and re-interprets the lifted reduction over the physical batched value, with a requested
        // output sharding gaining the mapped axis's sharding at the new output batch axis position.
        check_count!("input", inputs, 1, ProgramError);
        let Some(batch_axis) = inputs[0].batch_axis_position() else {
            return self.interpret_with_batch_axes(context, inputs, &[BatchAxis::replicated()]);
        };

        // The per-item axes cannot name the inserted batch dimension, so every axis at or after the batch axis shifts
        // past it, including an axis at the batch axis position itself. The output batch axis moves down by the number
        // of reduced axes before it, because the output drops those axes.
        let lifted_axes = self.axes.iter().map(|&axis| if axis < batch_axis { axis } else { axis + 1 }).collect();
        let output_axis = batch_axis - self.axes.iter().filter(|&&axis| axis < batch_axis).count();

        // A requested output sharding gains the mapped axis's sharding at the new output batch axis.
        let output_sharding = match &self.output_sharding {
            Some(output_sharding) => {
                Some(output_sharding.batched(output_axis, ArrayBatch::sharding_for_inputs(inputs)?)?)
            }
            None => None,
        };
        let operation = ReduceOperation::new(lifted_axes, self.kind).with_output_sharding(output_sharding)?;
        operation.interpret_with_batch_axes(context, inputs, &[BatchAxis::from_position(output_axis)])
    }
}

impl_differentiable_operation! {
    ReduceOperation,
    jvp<C>
    where
        C: Context<Type = ArrayType>,
        C::Value: ZeroLike
            + Add
            + Sub
            + Mul
            + Div
            + Exp
            + Reduce
            + Broadcast
            + Concatenate
            + Slice
            + Reshard
            + ConvertElementType
            + Compare<C::Value>
            + Select
            + ElementwiseDerivativeAlignment<ArrayType>,
        C::Operation: From<MulOperation<ArrayType>>
            + From<DivOperation<ArrayType>>
            + From<ReduceOperation>
            + From<BroadcastOperation>
            + From<CompareOperation<ArrayType>>,
    {
        |operation, context, _driver, inputs| {
            // The additive reductions (i.e., `Sum` and `Mean`) are linear in the input, so the tangent is the same
            // reduction applied to the input tangent. `Max` and `Min` route their tangent through a primal-domain
            // argmax mask: the tangent of `reduce_max(x)` along the reduced axes is `reduce_sum(mask * Δx)`, where
            // `mask` equals `1` exactly at the per-reduction extremal positions (ties split evenly, matching the JAX
            // convention). The mask is staged capture-free as ordinary primal operations (a `compare` of the input
            // primal against the broadcast-back reduced value, followed by an ordinary `mul` against the input tangent)
            // so no residual factor is captured. `Any` and `All` are Boolean reductions with no tangent and are
            // rejected with `ProgramError::UnsupportedOperation`. The shared all-zero fast path handles a zero input
            // tangent before this rule is consulted, so the input tangent reaching every supported case is live.
            check_count!("input", inputs, 1, ProgramError);
            match operation.kind() {
                ReductionKind::Sum | ReductionKind::Mean => {
                    // Only sums can carry a requested output sharding, and the tangent sum must request the same one
                    // as the primal sum so that differentiation does not change how the output is distributed.
                    let reduce = |value: &C::Value| match operation.kind() {
                        ReductionKind::Sum => value.reduce_sum(operation.axes(), operation.output_sharding().cloned()),
                        kind => value.reduce(operation.axes(), kind),
                    };
                    let primal = reduce(inputs[0].primal())?;
                    let tangent = match inputs[0].tangent() {
                        MaybeZero::Zero(_) => MaybeZero::Zero(primal.r#type().tangent()?),
                        MaybeZero::Value(tangent) => MaybeZero::Value(reduce(tangent)?),
                    };
                    Ok(vec![DifferentiationDual::new(primal, tangent)?])
                }
                ReductionKind::Product => {
                    let primal = inputs[0].primal().reduce(operation.axes(), ReductionKind::Product)?;
                    let tangent = match inputs[0].tangent() {
                        MaybeZero::Zero(_) => MaybeZero::Zero(primal.r#type().tangent()?),
                        MaybeZero::Value(input_tangent) => {
                            let input_type = inputs[0].primal().r#type();
                            if input_type.shape().dimensions().iter()
                                .any(|dimension| dimension.value().is_none())
                            {
                                return Err(ProgramError::UnsupportedOperation {
                                    message: format!(
                                        "differentiating `{REDUCE_OPERATION_NAME}` with kind `product` requires \
                                         a static input shape",
                                    ),
                                }.into());
                            }

                            // Multiply pairs of dual values in a balanced tree. The product rule uses no division or
                            // zero-dependent branches, so both first and higher derivatives remain valid at zeros.
                            // Keep narrow floating-point intermediates widened, just like the primal reduction.
                            let tangent_data_type = input_tangent.r#type().data_type();
                            let working_data_type = if tangent_data_type.is_floating_point()
                                && !matches!(tangent_data_type, DataType::F32 | DataType::F64)
                            {
                                DataType::F32
                            } else {
                                tangent_data_type
                            };
                            let mut factors = context.primal_to_tangent(inputs[0].primal().clone())?
                                .convert_element_type(working_data_type)?;
                            let mut tangents = input_tangent.convert_element_type(working_data_type)?;

                            // Pairwise slicing eventually produces extent-one axes. Explicitly partitioned reduced
                            // axes must first be replicated so every level has a legal shape; the reshard transpose
                            // restores the input cotangent's placement. Keep all non-reduced placements unchanged.
                            for value in [&mut factors, &mut tangents] {
                                let value_type = value.r#type().into_owned();
                                if let Some(sharding) = value_type.sharding() {
                                    let mut dimensions = sharding.dimensions().to_vec();
                                    for &axis in operation.axes() {
                                        if let ShardingDimension::Sharded(names) = &dimensions[axis] {
                                            let names = names.iter().filter(|name| {
                                                sharding.mesh().axis_type(name) != Some(MeshAxisType::Explicit)
                                            }).cloned().collect::<Vec<_>>();
                                            dimensions[axis] = if names.is_empty() {
                                                ShardingDimension::Replicated
                                            } else {
                                                ShardingDimension::Sharded(names)
                                            };
                                        }
                                    }
                                    if dimensions != sharding.dimensions() {
                                        let target = sharding.with_dimensions(dimensions)
                                            .map_err(|error| TypeError::invalid(error.to_string()))?;
                                        *value = value.reshard(&target)?;
                                    }
                                }
                            }

                            for &axis in operation.axes() {
                                let mut extent = input_type.shape().dimension(axis).value().unwrap();
                                while extent > 1 {
                                    let paired_extent = extent - extent % 2;
                                    let left = factors.slice_axis(axis, 0, paired_extent, 2)?;
                                    let right = factors.slice_axis(axis, 1, paired_extent, 2)?;
                                    let left_tangent = tangents.slice_axis(axis, 0, paired_extent, 2)?;
                                    let right_tangent = tangents.slice_axis(axis, 1, paired_extent, 2)?;
                                    let next_factors = left.mul(&right)?;
                                    let next_tangents = left_tangent.mul(&right)?.add(&left.mul(&right_tangent)?)?;

                                    // An odd final element is carried unchanged to the next level.
                                    if extent % 2 != 0 {
                                        let last_factor = factors.slice_axis(axis, extent - 1, extent, 1)?;
                                        let last_tangent = tangents.slice_axis(axis, extent - 1, extent, 1)?;
                                        factors = C::Value::concatenate([&next_factors, &last_factor], axis)?;
                                        tangents = C::Value::concatenate([&next_tangents, &last_tangent], axis)?;
                                    } else {
                                        factors = next_factors;
                                        tangents = next_tangents;
                                    }
                                    extent = extent.div_ceil(2);
                                }
                            }

                            // Each reduced axis is now a singleton or empty. Summation removes those axes and also
                            // gives the empty product its zero tangent without introducing an arbitrary primal factor.
                            MaybeZero::Value(tangents.reduce(operation.axes(), ReductionKind::Sum)?
                                .convert_element_type(tangent_data_type)?)
                        }
                    };
                    Ok(vec![DifferentiationDual::new(primal, tangent)?])
                }
                ReductionKind::LogSumExp => {
                    // Differentiate through the normalized exponential weights. All-negative-infinity slices retain
                    // their undefined (i.e., NaN) derivative instead of concealing it with a special-case weight.
                    let primal_input = inputs[0].primal();
                    let primal = primal_input.reduce(operation.axes(), ReductionKind::LogSumExp)?;
                    let tangent = match inputs[0].tangent() {
                        MaybeZero::Zero(_) => MaybeZero::Zero(primal.r#type().tangent()?),
                        MaybeZero::Value(input_tangent) => {
                            let primal_input = context.primal_to_tangent(primal_input.clone())?;
                            let tangent_data_type = input_tangent.r#type().data_type();
                            let working_data_type = if matches!(
                                tangent_data_type,
                                DataType::F32 | DataType::F64 | DataType::C64 | DataType::C128,
                            ) {
                                tangent_data_type
                            } else {
                                DataType::F32
                            };

                            // Keep normalization and the weighted sum widened, just like the primal reduction.
                            let primal_input = primal_input.convert_element_type(working_data_type)?;
                            let input_tangent = input_tangent.convert_element_type(working_data_type)?;
                            let input_type = primal_input.r#type().into_owned();

                            // The reduced output axes are the input axes that the reduction keeps, in order,
                            // and so broadcasting maps them back there.
                            let output_axes = (0..input_type.rank())
                                .filter(|axis| !operation.axes.contains(axis))
                                .collect::<Vec<_>>();

                            // Normalize before adding the maximum back as the rounded logarithmic output can lose the
                            // normalization term entirely when the inputs share a large finite offset.
                            let maximum = primal_input.reduce(operation.axes(), ReductionKind::Max)?;

                            // Only the real component controls exponential magnitudes. Subtracting an imaginary
                            // shift can lose phase differences when imaginary components have different scales.
                            let maximum = if working_data_type.is_complex() {
                                let real_data_type = if working_data_type == DataType::C64 {
                                    DataType::F32
                                } else {
                                    DataType::F64
                                };
                                maximum.convert_element_type(real_data_type)?.convert_element_type(working_data_type)?
                            } else {
                                maximum
                            };

                            // Non-finite maxima cannot be used as shifts. Preserve zero weights on finite inputs
                            // next to positive infinity, while the infinite inputs retain undefined derivatives.
                            let zero = maximum.zero_like()?;
                            let finite = maximum.sub(&maximum)?.equal(&zero)?;
                            let maximum = finite.select(&maximum, &zero)?;
                            let maximum = maximum.broadcast(input_type.clone(), output_axes.as_slice())?;
                            let exponentials = primal_input.sub(&maximum)?.exp()?;
                            let denominator = exponentials.reduce(operation.axes(), ReductionKind::Sum)?;
                            let denominator = denominator.broadcast(input_type, output_axes.as_slice())?;
                            let weights = exponentials.div(&denominator)?;
                            let weights = weights.align_tangent(input_tangent.r#type().as_ref(), &input_tangent)?;
                            let weighted = weights.mul(&input_tangent)?;
                            MaybeZero::Value(
                                weighted.reduce(operation.axes.as_slice(), ReductionKind::Sum)?
                                    .convert_element_type(tangent_data_type)?,
                            )
                        }
                    };
                    Ok(vec![DifferentiationDual::new(primal, tangent)?])
                }
                kind @ (ReductionKind::Max | ReductionKind::Min) => {
                    // Stage the argmax mask from the input primal capture-free: `compare` the input primal against the
                    // broadcast-back reduced value (an ordinary `compare`/`broadcast`), convert it to the tangent type,
                    // normalize it by the number of ties, and route the input tangent through that normalized mask.
                    let primal_input = inputs[0].primal();
                    let primal = primal_input.reduce(operation.axes(), kind)?;
                    let input_type = primal_input.r#type().into_owned();

                    // The reduced output axes are the input axes that the reduction keeps, in order,
                    // and so broadcasting maps them back there.
                    let output_axes =
                        (0..input_type.rank()).filter(|axis| !operation.axes().contains(axis)).collect::<Vec<_>>();

                    let broadcast_primal = primal.broadcast(input_type, output_axes.as_slice())?;
                    let mask = primal_input.compare(&broadcast_primal, ComparisonDirection::Equal)?;
                    let tangent = match inputs[0].tangent() {
                        MaybeZero::Zero(_) => MaybeZero::Zero(primal.r#type().tangent()?),
                        MaybeZero::Value(input_tangent) => {
                            let numeric_mask = context
                                .primal_to_tangent(mask.clone())?
                                .align_tangent(input_tangent.r#type().as_ref(), input_tangent)?;
                            let tie_count = numeric_mask.clone().reduce(operation.axes(), ReductionKind::Sum)?;
                            let masked_tangent = numeric_mask.mul(input_tangent)?;
                            MaybeZero::Value(
                                masked_tangent.reduce(operation.axes(), ReductionKind::Sum)?.div(&tie_count)?,
                            )
                        }
                    };
                    Ok(vec![DifferentiationDual::new(primal, tangent)?])
                }
                kind @ (ReductionKind::Any | ReductionKind::All) => Err(ProgramError::UnsupportedOperation {
                    message: format!("`{REDUCE_OPERATION_NAME}` with kind `{kind}` is not differentiable"),
                }
                .into()),
            }
        }
    },
    transpose<V, O>
    where
        V: Value<Type = ArrayType>,
        O: From<BroadcastOperation> + From<ConstantOperation<Array>> + From<MulOperation<ArrayType>>
            + OperationProvider<ArrayType, ParallelVaryOperation, Operation = O>
            + OperationProvider<ArrayType, BroadcastOperation, Operation = O>,
    {
        |operation, context, _driver, inputs, outputs, accumulators| {
            // `Sum` transposes by broadcasting the cotangent over the reduced axes. `Mean` also divides by the reduced
            // element count. Every other kind is non-linear and is instead differentiated through the linear operations
            // staged by its JVP, so it is rejected here regardless of its cotangent. A runtime-sized reduced axis needs
            // its extent as a first-class dimension residual, which only linearizing an array IR program retains (the
            // homogeneous array universe has no dimension values).
            check_count!("input", inputs, 1, ProgramError);
            check_count!("output", outputs, 1, ProgramError);
            check_count!("accumulator", accumulators, 1, DifferentiationError);
            if !matches!(operation.kind, ReductionKind::Sum | ReductionKind::Mean) {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!(
                        "`{}` with kind `{}` is not directly transposable",
                        operation.name(),
                        operation.kind(),
                    ),
                }
                .into());
            }

            let MaybeZero::Value(cotangent) = &outputs[0] else {
                return Ok(());
            };

            // Replicating the cotangent back over a reduced axis requires that axis's extent, which a directly
            // transposed program cannot observe as it holds no primal value that carries it.
            let input_type = inputs[0].r#type();
            let input_shape = input_type.shape();
            if let Some(axis) =
                operation.axes.iter().find(|axis| matches!(input_shape.dimension(**axis), Dimension::Dynamic(_)))
            {
                return Err(ProgramError::UnsupportedOperation {
                    message: format!(
                        "direct transposition of `{}` with kind `{}` over reduced axis {} of {} needs the runtime \
                         extent of that axis, which only linearizing an array IR program (`ArrayIrType`) retains as a \
                         dimension residual",
                        operation.name(),
                        operation.kind(),
                        axis,
                        input_shape,
                    ),
                }
                .into());
            }

            if !accumulators[0].is_needed() {
                return Ok(());
            }

            // The cotangent axes are the input axes that the reduction keeps, in order, and so broadcasting maps them
            // back there.
            let output_type = input_type.cotangent()?;
            let output_axes =
                (0..input_shape.rank()).filter(|axis| !operation.axes.contains(axis)).collect::<Vec<_>>();
            let broadcasted = cotangent.broadcast(output_type, output_axes.as_slice())?;
            let cotangent_input = if operation.kind == ReductionKind::Sum {
                broadcasted
            } else {
                // The check above rejected every runtime-sized reduced axis, so each reduced extent is statically
                // known here. A zero extent makes the element count zero without multiplying the other extents, which
                // could otherwise overflow.
                let reduced_extents = operation
                    .axes
                    .iter()
                    .map(|axis| input_shape.dimension(*axis).value().unwrap())
                    .collect::<Vec<_>>();
                let element_count = if reduced_extents.contains(&0) {
                    0
                } else {
                    reduced_extents.iter().try_fold(1usize, |count, extent| {
                        count.checked_mul(*extent).ok_or_else(|| {
                            TypeError::invalid(format!(
                                "mean transpose reduced element count overflows `usize` for input shape \
                                 `{input_shape}`",
                            ))
                        })
                    })?
                };
                let inverse_count = 1.0 / element_count as f64;

                // Stage a rank-zero literal holding `1 / N` and rely on implicit rank-zero broadcasting in the
                // subsequent multiplication to scale the broadcast-back cotangent to the input shape.
                let factor_type = ArrayType::new(cotangent.r#type().data_type(), Shape::scalar());
                let factor = context.fill(&factor_type, inverse_count)?;
                factor.mul(&broadcasted)?
            };
            accumulators[0].accumulate(context, MaybeZero::Value(cotangent_input))
        }
    },
}

impl<C> MemberDifferentiableOperation<C> for ReduceOperation
where
    C: ContextProjection<ArrayType, Type = ArrayIrType>,
    C::Operation: From<DynamicBroadcastOperation>
        + From<DimensionSizeOperation>
        + From<DimensionToScalarOperation>
        + From<LinearCallOperation<ArrayIrType>>
        + From<ConstantOperation<DimensionValue>>
        + OperationProjection<
            ArrayType,
            Projected: DifferentiableOperation<ProjectedContext<C, ArrayType>>
                           + From<MulOperation<ArrayType>>
                           + From<DivOperation<ArrayType>>
                           + From<ReduceOperation>
                           + From<BroadcastOperation>
                           + From<ConvertElementTypeOperation<ArrayType>>
                           + From<CompareOperation<ArrayType>>
                           + From<ParallelVaryOperation>,
        > + OperationProjection<DimensionType, Projected = DimensionOperation<DimensionValue>>,
    TracingContext<C::Constant, C::Operation>:
        StagingContext<Type = ArrayIrType, Constant = C::Constant, Operation = C::Operation>,
{
    fn jvp_in_parent<D: DifferentiationDriver<C>, P: DifferentiationPolicy<C>>(
        &self,
        context: &DifferentiationContext<C, P>,
        _driver: &D,
        inputs: &[DifferentiationDual<C::Value>],
    ) -> Result<Vec<DifferentiationDual<C::Value>>, DifferentiationError> {
        // Fully static reductions delegate to the homogeneous projected rule. Dynamically shaped numeric reductions
        // retain their exact input extents as ordinary residual values so their transpose can broadcast cotangents
        // back to the runtime input shape. Products delegate to their statically shaped pairwise rule. Logarithmic
        // sums also delegate, because their projected rule broadcasts to a static input type and supporting
        // runtime-shaped softmax weights would need its own retained-shape linearization. Boolean reductions
        // delegate so that they report the projected rule's error.
        check_count!("input", inputs, 1, ProgramError);
        let input_type = <&ArrayType>::try_from(inputs[0].primal().r#type().as_ref())?.clone();
        if input_type.shape().dimensions().iter().all(|dimension| matches!(dimension, Dimension::Static(_)))
            || matches!(
                self.kind(),
                ReductionKind::Product | ReductionKind::LogSumExp | ReductionKind::Any | ReductionKind::All
            )
        {
            let operation: <C::Operation as OperationProjection<ArrayType>>::Projected = self.clone().into();
            return context.jvp_projected_operation(&operation, inputs);
        }

        let output = context.primal().bind_array(self.clone(), std::slice::from_ref(inputs[0].primal()))?;
        let tangent_inputs = context.dual_primal_to_tangent(inputs)?;
        let input = &tangent_inputs[0];
        let input_tangent = match input.tangent() {
            MaybeZero::Zero(_) => {
                let tangent = MaybeZero::Zero(output.r#type().tangent()?);
                return Ok(vec![DifferentiationDual::new(output, tangent)?]);
            }
            MaybeZero::Value(input_tangent) => input_tangent.clone(),
        };

        let tangent_context = context.tangent();
        let mut residuals = LinearResiduals::new();
        let input_shape = residuals.retain_shape(tangent_context, input.primal())?;

        // The reduced output axes are the input axes that the reduction keeps, in order,
        // and so broadcasting the reduced output or its cotangent maps them back there.
        let output_axes = (0..input_type.rank()).filter(|axis| !self.axes.contains(axis)).collect::<Vec<_>>();

        let cotangent_type = input_type.cotangent()?;
        let axes = self.axes().to_vec();
        let tangent = if matches!(self.kind(), ReductionKind::Max | ReductionKind::Min) {
            // Stage the extremum mask and its tie count in the primal trace, just like the static rule does.
            // The forward map sums the masked tangent and divides it by the tie count, which splits the derivative
            // evenly between tied extrema, and the transpose applies the same division and masking in reverse order.
            // The reduced output is broadcast back with the input sharding so that the comparison sees two identically
            // distributed inputs.
            let input_extents = input_shape.dimensions(tangent_context, residuals.values())?;
            let broadcast_output = tangent_context
                .bind(
                    DynamicBroadcastOperation::new(output_axes.clone())
                        .with_output_sharding(input_type.sharding().cloned()),
                    Vec::new(),
                    &[vec![context.primal_to_tangent(output.clone())?], input_extents].concat(),
                )?
                .remove(0);
            let mask = tangent_context.bind_array(
                CompareOperation::new(ComparisonDirection::Equal),
                &[input.primal().clone(), broadcast_output],
            )?;
            let mask = tangent_context
                .bind_array(ConvertElementTypeOperation::new(input_type.tangent()?.data_type(), false), &[mask])?;
            let tie_count = tangent_context
                .bind_array(ReduceOperation::new(axes.clone(), ReductionKind::Sum), std::slice::from_ref(&mask))?;
            let mask_index = residuals.retain(mask);
            let tie_count_index = residuals.retain(tie_count);
            LinearCallOperation::stage(
                tangent_context,
                residuals.into_values(),
                vec![input_tangent],
                move |residuals, linear_inputs| {
                    let context = linear_inputs[0].domain();
                    let masked = context
                        .bind_array(MulOperation::new(), &[residuals[mask_index].clone(), linear_inputs[0].clone()])?;
                    let sum = context.bind_array(ReduceOperation::new(axes, ReductionKind::Sum), &[masked])?;
                    Ok(vec![context.bind_array(DivOperation::new(), &[sum, residuals[tie_count_index].clone()])?])
                },
                move |residuals, output_cotangents| {
                    let context = output_cotangents[0].domain();
                    let input_extents = input_shape.dimensions(&context, residuals)?;
                    let cotangent = context.bind_array(
                        DivOperation::new(),
                        &[output_cotangents[0].clone(), residuals[tie_count_index].clone()],
                    )?;
                    let cotangent = cotangent.dynamic_broadcast_with_output_sharding(
                        input_extents.as_slice(),
                        output_axes.as_slice(),
                        cotangent_type.sharding().cloned(),
                    )?;
                    Ok(vec![context.bind_array(MulOperation::new(), &[residuals[mask_index].clone(), cotangent])?])
                },
            )?
        } else {
            // Only sum and mean reach this branch and both are linear, so the forward map applies this reduction,
            // including any requested output sharding, to the tangent. The transpose broadcasts the cotangent back
            // to the retained input shape and mean then divides it by the reduced element count. That count is the
            // product of the retained reduced-axis extents, which stays exact in dimension arithmetic until it is
            // converted to the cotangent data type.
            let forward_operation = self.clone();
            let kind = self.kind();
            LinearCallOperation::stage(
                tangent_context,
                residuals.into_values(),
                vec![input_tangent],
                move |_, linear_inputs| {
                    Ok(vec![linear_inputs[0].domain().bind_array(forward_operation, linear_inputs)?])
                },
                move |residuals, output_cotangents| {
                    let context = output_cotangents[0].domain();
                    let input_extents = input_shape.dimensions(&context, residuals)?;
                    let cotangent = output_cotangents[0].dynamic_broadcast_with_output_sharding(
                        input_extents.as_slice(),
                        output_axes.as_slice(),
                        cotangent_type.sharding().cloned(),
                    )?;
                    if kind == ReductionKind::Sum {
                        return Ok(vec![cotangent]);
                    }

                    let mut element_count = context.dimension_constant(1)?;
                    for axis in axes {
                        let operation = DimensionOperation::Mul(DimensionMulOperation::new(
                            <&DimensionType>::try_from(element_count.r#type().as_ref())?,
                            <&DimensionType>::try_from(input_extents[axis].r#type().as_ref())?,
                        )?);
                        element_count = context
                            .bind(operation, Vec::new(), &[element_count, input_extents[axis].clone()])?
                            .remove(0);
                    }
                    let element_count =
                        context.bind(DimensionToScalarOperation, Vec::new(), &[element_count])?.remove(0);
                    let mut element_count = context.bind_array(
                        ConvertElementTypeOperation::new(cotangent_type.data_type(), false),
                        &[element_count],
                    )?;

                    // Inside a manual region, the division requires the element count to vary like the cotangent.
                    // The count is a non-differentiable value derived from the input shape, but it is only known at
                    // runtime, so no operation can create it with that variation directly. It is instead placed on
                    // the cotangent's mesh and marked varying with `parallel_vary` transitions, whose collective
                    // adjoints never run because the count carries no cotangent.
                    if let Some(sharding) = cotangent_type.sharding()
                        && !sharding.varying_manual_axes().is_empty()
                    {
                        let mesh_type = ArrayType::scalar(cotangent_type.data_type())
                            .with_sharding(Sharding::replicated(sharding.mesh().clone(), 0))
                            .map_err(|error| TypeError::invalid(error.to_string()))?;
                        element_count =
                            context.bind_array(BroadcastOperation::new(mesh_type, Vec::new()), &[element_count])?;
                        for axis_name in sharding.varying_manual_axes() {
                            element_count =
                                context.bind_array(ParallelVaryOperation::new(axis_name.clone()), &[element_count])?;
                        }
                    }

                    Ok(vec![context.bind_array(DivOperation::new(), &[cotangent, element_count])?])
                },
            )?
        }
        .remove(0);

        Ok(vec![DifferentiationDual::new(output, MaybeZero::Value(tangent))?])
    }
}

/// Value-level reduction capability that collapses selected axes of an array using a [`ReductionKind`].
///
/// [`Reduce`] fills the same role for [`ReduceOperation`] that [`Broadcast`] fills for [`BroadcastOperation`]. Concrete
/// [`Array`]s reduce immediately, while context-carrying values bind a [`ReduceOperation`] through their own context.
/// The output rank is the input rank minus the number of reduced axes and the remaining axes keep their relative order.
/// Reducing over no axes validates the reduction and returns the input unchanged, except that complex
/// [`ReductionKind::LogSumExp`] still evaluates its shifted exponential and principal logarithm. For finite inputs,
/// this wraps the imaginary component to the principal phase. Refer to [`ReductionKind`] for the identity,
/// accumulation precision, and supported data types of each kind.
///
/// Numeric reductions are differentiable, while [`ReductionKind::Any`] and [`ReductionKind::All`] have no derivative.
/// Differentiating a [`ReductionKind::Product`] or [`ReductionKind::LogSumExp`] reduction requires a statically shaped
/// input. The other numeric kinds retain the runtime extents of their inputs as residuals during linearization, and
/// so they also support dynamically shaped inputs.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values implement this capability for [`ArrayType`] and array IR values implement it for [`ArrayIrType`].
///
/// # Example
///
/// ```rust
/// # use ryft_core::{Array, ProgramError, Reduce};
/// # fn main() -> Result<(), ProgramError> {
/// // Shapes: input [2, 3] -> output [3] when reducing axis 0 and output [2] when reducing axis 1.
/// let input = Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
/// assert_eq!(input.sum(&[0])?.to_f64s(), vec![5.0, 7.0, 9.0]);
/// assert_eq!(input.max(&[1])?.to_f64s(), vec![3.0, 6.0]);
/// # Ok(())
/// # }
/// ```
#[capability(projection(ArrayIrType => ArrayType))]
pub trait Reduce<T = <Self as Capability>::Universe>: Capability + Sized {
    /// Reduces `self` along `axes` using the reduction selected by `kind`.
    ///
    /// # Parameters
    ///
    ///   - `axes`: Distinct axes of `self` to collapse, in any order. An empty list preserves the input shape and
    ///     elements, except that complex [`ReductionKind::LogSumExp`] still evaluates its shifted logarithmic sum.
    ///   - `kind`: [`ReductionKind`] that determines how the elements along `axes` are combined.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if an axis is out of bounds or repeated, if `kind` does not support the data
    /// type of `self`, if `kind` does not commute with the pending reduction along the unreduced mesh axes of `self`
    /// (refer to [`UnreducedKind`]; e.g., a [`ReductionKind::Product`], or a [`ReductionKind::Max`] of a partial sum),
    /// or if the context of `self` fails to bind the reduction.
    fn reduce(&self, axes: &[usize], kind: ReductionKind) -> Result<Self, ProgramError>;

    /// Reduces `self` along `axes` using the reduction selected by `kind`, optionally requesting `output_sharding` for
    /// the output. Only [`ReductionKind::Sum`], [`ReductionKind::Max`], and [`ReductionKind::Min`] reductions support
    /// a requested output sharding. For example, requesting an unreduced mesh axis that shards a reduced dimension
    /// defers the cross-device part of the reduction, whose output is then unreduced along that axis with the
    /// [`UnreducedKind`] of `kind`. Refer to [`ReduceOperation::with_output_sharding`] for the complete set of valid
    /// requests.
    ///
    /// Every value validates a requested sharding and derives the output type through the type inference of the
    /// corresponding [`ReduceOperation`]. Context-carrying values attach the request to the staged [`ReduceOperation`],
    /// leaving the placement to the backend that executes it. Concrete [`Array`]s live on a single device, where a
    /// sharding only describes distribution metadata, and so they compute the same elements with or without a request,
    /// while their output type still records the requested sharding.
    ///
    /// # Parameters
    ///
    ///   - `axes`: Distinct axes of `self` to collapse, with the same semantics as in [`Self::reduce`].
    ///   - `kind`: [`ReductionKind`] that determines how the elements along `axes` are combined.
    ///   - `output_sharding`: Requested [`Sharding`] of the output, which must match the output rank and the mesh
    ///     of `self`, or [`None`] to infer the output sharding from the input.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] under the same conditions as [`Self::reduce`] or if `output_sharding` is not a valid
    /// request for `kind` and the type of `self`.
    fn reduce_with_output_sharding(
        &self,
        axes: &[usize],
        kind: ReductionKind,
        output_sharding: Option<Sharding>,
    ) -> Result<Self, ProgramError>;

    /// Sums `self` along `axes`, inferring the output sharding from the input. Use [`Self::reduce_sum`] to request
    /// a particular output sharding. Refer to [`Self::reduce`] for the semantics of `axes` and possible errors.
    #[inline]
    fn sum(&self, axes: &[usize]) -> Result<Self, ProgramError> {
        self.reduce_sum(axes, None)
    }

    /// Sums `self` along `axes` using [`ReductionKind::Sum`], optionally requesting `output_sharding` for the output.
    /// Refer to [`Self::reduce_with_output_sharding`] for the semantics of its parameters and for the errors that this
    /// function may return.
    #[inline]
    fn reduce_sum(&self, axes: &[usize], output_sharding: Option<Sharding>) -> Result<Self, ProgramError> {
        self.reduce_with_output_sharding(axes, ReductionKind::Sum, output_sharding)
    }

    /// Alias for [`Self::reduce_product`].
    #[inline]
    fn product(&self, axes: &[usize]) -> Result<Self, ProgramError> {
        self.reduce_product(axes)
    }

    /// Multiplies `self` along `axes` using [`ReductionKind::Product`]. Refer to [`Self::reduce`] for the semantics
    /// of `axes` and for the errors that this function may return. An empty reduced extent produces `1`.
    #[inline]
    fn reduce_product(&self, axes: &[usize]) -> Result<Self, ProgramError> {
        self.reduce(axes, ReductionKind::Product)
    }

    /// Alias for [`Self::reduce_mean`].
    #[inline]
    fn mean(&self, axes: &[usize]) -> Result<Self, ProgramError> {
        self.reduce_mean(axes)
    }

    /// Averages `self` along `axes` using [`ReductionKind::Mean`]. Refer to [`Self::reduce`] for the semantics of
    /// `axes` and for the errors that this function may return.
    #[inline]
    fn reduce_mean(&self, axes: &[usize]) -> Result<Self, ProgramError> {
        self.reduce(axes, ReductionKind::Mean)
    }

    /// Alias for [`Self::reduce_log_sum_exp`].
    #[inline]
    fn log_sum_exp(&self, axes: &[usize]) -> Result<Self, ProgramError> {
        self.reduce_log_sum_exp(axes)
    }

    /// Computes the numerically stable `log(sum(exp(self)))` along `axes` using [`ReductionKind::LogSumExp`], whose
    /// documentation describes the guarded computation and its data-type limits. Refer to [`Self::reduce`] for the
    /// semantics of `axes` and for the errors that this function may return.
    #[inline]
    fn reduce_log_sum_exp(&self, axes: &[usize]) -> Result<Self, ProgramError> {
        self.reduce(axes, ReductionKind::LogSumExp)
    }

    /// Alias for [`Self::reduce_max`].
    #[inline]
    fn max(&self, axes: &[usize]) -> Result<Self, ProgramError> {
        self.reduce_max(axes)
    }

    /// Computes the maximum of `self` along `axes` using [`ReductionKind::Max`]. Refer to [`Self::reduce`] for the
    /// semantics of `axes` and for the errors that this function may return.
    #[inline]
    fn reduce_max(&self, axes: &[usize]) -> Result<Self, ProgramError> {
        self.reduce(axes, ReductionKind::Max)
    }

    /// Alias for [`Self::reduce_min`].
    #[inline]
    fn min(&self, axes: &[usize]) -> Result<Self, ProgramError> {
        self.reduce_min(axes)
    }

    /// Computes the minimum of `self` along `axes` using [`ReductionKind::Min`]. Refer to [`Self::reduce`] for the
    /// semantics of `axes` and for the errors that this function may return.
    #[inline]
    fn reduce_min(&self, axes: &[usize]) -> Result<Self, ProgramError> {
        self.reduce(axes, ReductionKind::Min)
    }

    /// Alias for [`Self::reduce_any`].
    #[inline]
    fn any(&self, axes: &[usize]) -> Result<Self, ProgramError> {
        self.reduce_any(axes)
    }

    /// Computes the disjunction of the Boolean elements of `self` along `axes` using [`ReductionKind::Any`]. Refer to
    /// [`Self::reduce`] for the semantics of `axes` and for the errors that this function may return.
    #[inline]
    fn reduce_any(&self, axes: &[usize]) -> Result<Self, ProgramError> {
        self.reduce(axes, ReductionKind::Any)
    }

    /// Alias for [`Self::reduce_all`].
    #[inline]
    fn all(&self, axes: &[usize]) -> Result<Self, ProgramError> {
        self.reduce_all(axes)
    }

    /// Computes the conjunction of the Boolean elements of `self` along `axes` using [`ReductionKind::All`]. Refer to
    /// [`Self::reduce`] for the semantics of `axes` and for the errors that this function may return.
    #[inline]
    fn reduce_all(&self, axes: &[usize]) -> Result<Self, ProgramError> {
        self.reduce(axes, ReductionKind::All)
    }
}

impl Reduce for Array {
    fn reduce(&self, axes: &[usize], kind: ReductionKind) -> Result<Self, ProgramError> {
        if axes.is_empty() && !(kind == ReductionKind::LogSumExp && self.r#type().data_type().is_complex()) {
            ReduceOperation::new(Vec::new(), kind).infer_output_types(&[self.r#type().into_owned()], &[])?;
            return Ok(self.clone());
        }

        let data_type = self.r#type().data_type();

        // Reuse the abstract rule for validation and for the complete output metadata. The concrete kernel below
        // then decodes directly from the input's physical layout into the output's addressed storage.
        let output_type = self.r#type().reduce(axes, kind)?;
        if data_type == DataType::Zero {
            return Self::new(output_type, Vec::new());
        }

        // Narrow floating-point reductions accumulate and normalize in `f32`. Rounding only the final output
        // avoids losing small contributions and overflowing the element count used by a mean.
        if data_type.is_floating_point()
            && !matches!(data_type, DataType::F32 | DataType::F64)
            && (data_type != DataType::F8E8M0FNU || kind == ReductionKind::Product)
            && matches!(
                kind,
                ReductionKind::Sum | ReductionKind::Product | ReductionKind::Mean | ReductionKind::LogSumExp
            )
        {
            return self.convert_element_type(DataType::F32)?.reduce(axes, kind)?.convert_element_type(data_type);
        }

        match kind {
            ReductionKind::Product => {
                dispatch_on_array_element_type!(@numeric data_type, |Element| {
                    self.reduce_elements(output_type, axes, Element::one()?, multiply_product_elements)
                })
            }
            ReductionKind::LogSumExp => {
                dispatch_on_array_element_type!(@float_or_complex data_type, |Element| {
                    // Compute `log(sum(exp(input)))` by subtracting the maximum of each reduced slice before
                    // exponentiating. Non-finite maxima are replaced by zero, so that NaNs and infinities propagate
                    // through the exponentials instead of producing `-∞ - -∞ = NaN` for all-`-∞` or empty slices.
                    // Narrow inputs were already widened above, but reassociation in other backends can still
                    // change the final rounding. The lexicographic maximum of complex elements has the largest real
                    // component, and converting it into `f64` keeps only that component, so the shift is real (i.e.,
                    // its imaginary component is zero) for complex elements and exact for real ones.
                    let zero = Element::zero()?;
                    let maximums = self
                        .reduce_elements(
                            output_type.clone(),
                            axes,
                            Element::max_identity(),
                            |left, right| Ok(ArrayElement::max(&left, &right)),
                        )?
                        .map_elements::<Element, Element>(output_type.clone(), |value| {
                            let maximum = value.convert_to::<f64>()?;
                            if maximum.is_finite() { Element::from_real(maximum) } else { Ok(zero) }
                        })?;

                    // Accumulate the shifted exponentials of every input element into the output element that its
                    // non-reduced coordinates address, starting each sum from zero. Primitive floating-point types
                    // have inherent `exp` and `log` functions that shadow the fallible element functions, and so we
                    // call the latter through `FloatingPointArrayElement` explicitly.
                    let input_shape = self.r#type().static_shape().unwrap();
                    let input_addressing = ArrayAddressing::new(self.r#type().into_owned())?;
                    let output_addressing = ArrayAddressing::new(output_type.clone())?;
                    let mut reduce_mask = vec![false; input_shape.rank()];
                    axes.iter().for_each(|axis| reduce_mask[*axis] = true);
                    let mut bytes = vec![0; output_addressing.storage_byte_len()];
                    for output in 0..output_addressing.element_count() {
                        zero.encode(&mut bytes[output_addressing.byte_range_for_flat_index(output)]);
                    }
                    let mut input_index = vec![0usize; input_shape.rank()];
                    let mut output_index = vec![0usize; output_type.rank()];
                    for _ in 0..input_addressing.element_count() {
                        let mut output_axis = 0usize;
                        for axis in 0..input_shape.rank() {
                            if !reduce_mask[axis] {
                                output_index[output_axis] = input_index[axis];
                                output_axis += 1;
                            }
                        }
                        let input_range = input_addressing.byte_range_unchecked(&input_index);
                        let input_value = Element::decode(&self.storage_bytes()[input_range]);
                        let output_range = output_addressing.byte_range_unchecked(&output_index);
                        let maximum = Element::decode(&maximums.storage_bytes()[output_range.clone()]);
                        let shifted = FloatingPointArrayElement::exp(input_value.sub(maximum)?)?;
                        let sum = Element::decode(&bytes[output_range.clone()]).add(shifted)?;
                        sum.encode(&mut bytes[output_range]);
                        input_addressing.advance_index(&mut input_index);
                    }

                    // Take the logarithm of each sum and add its maximum back.
                    for output in 0..output_addressing.element_count() {
                        let range = output_addressing.byte_range_for_flat_index(output);
                        let maximum = Element::decode(&maximums.storage_bytes()[range.clone()]);
                        let sum = Element::decode(&bytes[range.clone()]);
                        let value = FloatingPointArrayElement::log(sum)?.add(maximum)?;
                        value.encode(&mut bytes[range]);
                    }

                    Ok(Self::new_unchecked(output_type, Arc::new(bytes)))
                })
            }
            ReductionKind::Sum | ReductionKind::Mean => {
                // Every output has the same number of terms. An empty output needs no divisor, even when the product
                // of the reduced extents alone would overflow.
                let count = Self::element_count(&self.r#type())? / Self::element_count(&output_type)?.max(1);
                dispatch_on_array_element_type!(@numeric data_type, |Element| {
                    // Keep the simple left fold for short slices where the tree setup would dominate.
                    let sum = if Element::data_type().is_integer() || count <= 16 {
                        self.reduce_elements(output_type.clone(), axes, Element::zero()?, NumericArrayElement::add)?
                    } else {
                        self.pairwise_sum::<Element>(output_type.clone(), axes, count)?
                    };

                    // A mean is a sum divided by the reduced element count. Integer arithmetic wraps in the element
                    // type, and so an empty integer mean divides by one to retain its zero sum, while empty
                    // floating-point and complex means divide by zero and produce NaNs.
                    if kind == ReductionKind::Sum {
                        Ok(sum)
                    } else {
                        let count = if Element::data_type().is_integer() { count.max(1) } else { count };
                        sum.map_elements::<Element, Element>(output_type, |value| value.divide_by_count(count))
                    }
                })
            }
            ReductionKind::Max | ReductionKind::Min => {
                dispatch_on_array_element_type!(data_type, |Element| {
                    let identity =
                        if kind == ReductionKind::Max { Element::max_identity() } else { Element::min_identity() };
                    self.reduce_elements(output_type, axes, identity, |left, right| {
                        Ok(if kind == ReductionKind::Max {
                            ArrayElement::max(&left, &right)
                        } else {
                            ArrayElement::min(&left, &right)
                        })
                    })
                })
            }
            ReductionKind::Any => self.reduce_elements(output_type, axes, false, |left, right| Ok(left | right)),
            ReductionKind::All => self.reduce_elements(output_type, axes, true, |left, right| Ok(left & right)),
        }
    }

    fn reduce_with_output_sharding(
        &self,
        axes: &[usize],
        kind: ReductionKind,
        output_sharding: Option<Sharding>,
    ) -> Result<Self, ProgramError> {
        // A concrete array lives on a single device, so a requested sharding cannot change its elements and no data has
        // to move. Its type still records the requested sharding, and that output type comes from the type inference of
        // the same `ReduceOperation`, so that eager evaluation validates the request and produces exactly the output
        // type of a staged reduction. Sharding does not affect storage, and so the reduction's bytes can be reused.
        let Some(output_sharding) = output_sharding else {
            return self.reduce(axes, kind);
        };
        let mut output_types = ReduceOperation::new(axes.to_vec(), kind)
            .with_output_sharding(output_sharding)?
            .infer_output_types(&[self.r#type().into_owned()], &[])?;
        check_count!("output", output_types, 1, ProgramError);
        let output = self.reduce(axes, kind)?;
        Ok(Self::new_unchecked(output_types.remove(0), output.shared_storage_bytes().clone()))
    }
}

// Any context-carrying value reduces by binding a `ReduceOperation` through its context. The `ValueDomainDispatch`
// marker makes this disjoint from the eager value types, which implement the capability directly, so it covers the
// transform tracers without conflicting with the concrete implementations.
impl<
    V: Value<
            Type = ArrayType,
            Dispatch = ValueDomainDispatch,
            Domain: Context<Type = ArrayType, Operation: From<ReduceOperation>>,
        >,
> Reduce<ArrayType> for V
{
    fn reduce(&self, axes: &[usize], kind: ReductionKind) -> Result<Self, ProgramError> {
        if axes.is_empty() && !(kind == ReductionKind::LogSumExp && self.r#type().data_type().is_complex()) {
            ReduceOperation::new(Vec::new(), kind).infer_output_types(&[self.r#type().into_owned()], &[])?;
            return Ok(self.clone());
        }
        let mut outputs =
            self.domain()
                .bind(ReduceOperation::new(axes.to_vec(), kind), Vec::new(), std::slice::from_ref(self))?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }

    fn reduce_with_output_sharding(
        &self,
        axes: &[usize],
        kind: ReductionKind,
        output_sharding: Option<Sharding>,
    ) -> Result<Self, ProgramError> {
        // Without a requested sharding, this is an ordinary reduction. A requested sharding is staged even when no axes
        // are reduced, because it may still change how the output is distributed.
        if output_sharding.is_none() {
            return self.reduce(axes, kind);
        }
        let mut outputs = self.domain().bind(
            ReduceOperation::new(axes.to_vec(), kind).with_output_sharding(output_sharding)?,
            Vec::new(),
            std::slice::from_ref(self),
        )?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }
}

impl ArrayType {
    /// Returns the output [`ArrayType`] produced by reducing `self` along `axes` with `kind`, after validating that:
    ///
    ///   - `axes` are unique and within `0..self.rank()`, and
    ///   - `kind` matches the input data type (i.e., Boolean for `Any`/`All`, Boolean or numeric for `Max`/`Min`,
    ///     and numeric for `Sum`/`Product`/`Mean`; logarithmic sums require the floating-point and complex domain
    ///     documented on [`ReductionKind::LogSumExp`]).
    ///
    /// The reduced axes are removed from the output shape and non-reduced axes keep their order. The output
    /// [`Sharding`] drops the reduced axes' per-dimension [`ShardingDimension`] entries while retaining the remaining
    /// entries in order. Reduction-state and manual-axis sets pass through unchanged; products, extrema, logarithmic
    /// sums, and integer means of partial sums are rejected because they do not commute with the pending sum.
    /// The backend partitioner owns cross-shard reductions over sharded dimensions; use
    /// [`ReduceOperation::with_output_sharding`] to request an unreduced output that defers it. The
    /// [`Layout`](crate::Layout) is dropped when axes are removed as it is rank-specific, and the
    /// [`Memory`](crate::Memory) placement is preserved. Reducing no axes preserves the complete input type.
    fn reduce(&self, axes: &[usize], kind: ReductionKind) -> Result<Self, TypeError> {
        let rank = self.rank();
        let mut reduce_mask = vec![false; rank];
        for axis in axes {
            if *axis >= rank {
                return Err(TypeError::invalid(format!(
                    "`{REDUCE_OPERATION_NAME}` axis {axis} is out of bounds for rank {rank}",
                )));
            }
            if reduce_mask[*axis] {
                return Err(TypeError::invalid(format!("`{REDUCE_OPERATION_NAME}` contains duplicate axis {axis}")));
            }
            reduce_mask[*axis] = true;
        }

        // Validate axes before the element domain so malformed axes retain diagnostic precedence.
        kind.validate_data_type(REDUCE_OPERATION_NAME, self.data_type())?;
        if !axes.is_empty() {
            kind.validate_unreduced_axes(REDUCE_OPERATION_NAME, self)?;
        }

        // With no removed axes, the original layout and all other metadata remain valid.
        if axes.is_empty() {
            return Ok(self.clone());
        }

        let dimensions = self
            .shape()
            .dimensions()
            .iter()
            .enumerate()
            .filter_map(|(axis, size)| (!reduce_mask[axis]).then_some(size.clone()))
            .collect::<Vec<_>>();

        // The output drops the per-dimension sharding entries of the reduced axes and keeps the remaining entries
        // in order, while the reduction-state and manual-axis sets pass through unchanged.
        let sharding = self
            .sharding()
            .map(|sharding| {
                let dimensions = sharding
                    .dimensions()
                    .iter()
                    .enumerate()
                    .filter(|&(axis, _)| !reduce_mask[axis])
                    .map(|(_, dimension)| dimension.clone())
                    .collect::<Vec<_>>();
                Sharding::new(sharding.mesh().clone(), dimensions)
                    .and_then(|output| output.with_unreduced_axes(sharding.unreduced_axes().clone()))
                    .and_then(|output| output.with_unreduced_kind(sharding.unreduced_kind()))
                    .and_then(|output| output.with_reduced_axes(sharding.reduced_axes().clone()))
                    .and_then(|output| output.with_varying_manual_axes(sharding.varying_manual_axes().clone()))
                    .map_err(|error| {
                        TypeError::invalid(format!(
                            "`{REDUCE_OPERATION_NAME}` output sharding construction failed: {error}",
                        ))
                    })
            })
            .transpose()?;

        Self::new(self.data_type(), Shape::new(dimensions))
            .with_memory(self.memory())
            .with_sharding(sharding)
            .map_err(|error| TypeError::invalid(error.to_string()))
    }
}

impl Array {
    /// Reduces typed elements directly from addressed input storage into one addressed output buffer.
    /// `identity` initializes every output cell, including those whose reduced axes are empty.
    fn reduce_elements<T: ArrayElement, F: Fn(T, T) -> Result<T, ProgramError>>(
        &self,
        output_type: ArrayType,
        axes: &[usize],
        identity: T,
        reduce_fn: F,
    ) -> Result<Self, ProgramError> {
        debug_assert_eq!(self.r#type().data_type(), T::data_type());
        debug_assert_eq!(output_type.data_type(), T::data_type());
        let input_shape = self.r#type().static_shape().unwrap();
        let input_addressing = ArrayAddressing::new(self.r#type().into_owned())?;
        let output_addressing = ArrayAddressing::new(output_type.clone())?;
        let mut reduce_mask = vec![false; input_shape.rank()];
        axes.iter().for_each(|axis| reduce_mask[*axis] = true);
        let mut bytes = vec![0; output_addressing.storage_byte_len()];
        for output in 0..output_addressing.element_count() {
            identity.encode(&mut bytes[output_addressing.byte_range_for_flat_index(output)]);
        }
        let mut input_index = vec![0usize; input_shape.rank()];
        let mut output_index = vec![0usize; output_type.rank()];
        for _ in 0..input_addressing.element_count() {
            let mut output_axis = 0usize;
            for axis in 0..input_shape.rank() {
                if !reduce_mask[axis] {
                    output_index[output_axis] = input_index[axis];
                    output_axis += 1;
                }
            }
            let input_value = T::decode(&self.storage_bytes()[input_addressing.byte_range_unchecked(&input_index)]);
            let output_range = output_addressing.byte_range_unchecked(&output_index);
            let value = reduce_fn(T::decode(&bytes[output_range.clone()]), input_value)?;
            value.encode(&mut bytes[output_range]);
            input_addressing.advance_index(&mut input_index);
        }
        Ok(Self::new_unchecked(output_type, Arc::new(bytes)))
    }

    /// Sums the `count` terms of each output slice in a balanced tree, reusing one partial sum per tree level.
    /// Visiting one slice at a time keeps this storage independent of both the input and the output size.
    fn pairwise_sum<T: NumericArrayElement>(
        &self,
        output_type: ArrayType,
        axes: &[usize],
        count: usize,
    ) -> Result<Self, ProgramError> {
        let shape = self.r#type().static_shape().unwrap();
        let input = ArrayAddressing::new(self.r#type().into_owned())?;
        let output = ArrayAddressing::new(output_type.clone())?;
        let mut bytes = output.allocate_storage()?;

        // Visit the reduced axes in logical row-major order regardless of the order supplied by the caller.
        let mut axes = axes.to_vec();
        axes.sort_unstable();
        let retained = (0..shape.rank()).filter(|axis| !axes.contains(axis)).collect::<Vec<_>>();
        let contiguous = input.is_dense_row_major() && axes[0] == output_type.rank();
        let width = input.element_byte_width();
        let mut input_index = vec![0; shape.rank()];
        let mut output_index = vec![0; output_type.rank()];
        let zero = T::zero()?;
        let mut partials = [zero; usize::BITS as usize];
        for index in 0..output.element_count() {
            for (&axis, &coordinate) in retained.iter().zip(&output_index) {
                input_index[axis] = coordinate;
            }

            let mut read = |term: usize| {
                let range = if contiguous {
                    let start = (index * count + term) * width;
                    start..start + width
                } else {
                    let range = input.byte_range_unchecked(&input_index);
                    for &axis in axes.iter().rev() {
                        input_index[axis] += 1;
                        if input_index[axis] < shape[axis] {
                            break;
                        }
                        input_index[axis] = 0;
                    }
                    range
                };

                T::decode(&self.storage_bytes()[range])
            };

            for term in 0..count {
                // Each set bit in the number of terms already visited represents a complete subtree. Adding
                // one term merges equally sized subtrees, just as carrying through the trailing ones of a counter.
                let mut value = read(term);
                let level = term.trailing_ones() as usize;
                for &partial in &partials[..level] {
                    value = partial.add(value)?;
                }
                partials[level] = value;
            }

            // Combine any remaining subtrees from smallest to largest.
            let mut remaining = count;
            let mut sum = zero;
            while remaining != 0 {
                sum = partials[remaining.trailing_zeros() as usize].add(sum)?;
                remaining &= remaining - 1;
            }

            // Reassociation may overflow a subtree before cancellation. Retry that slice in input order.
            // A complete pass through the reduced axes above resets their coordinates to zero.
            if !sum.convert_to::<Complex<f64>>()?.is_finite() {
                sum = (0..count).try_fold(zero, |sum, term| sum.add(read(term)))?;
            }

            sum.encode(&mut bytes[output.byte_range_unchecked(&output_index)]);
            output.advance_index(&mut output_index);
        }

        Ok(Self::new_unchecked(output_type, Arc::new(bytes)))
    }
}

/// Multiplies two elements of a product reduction or product scan, returning the other factor when a complex factor
/// is exactly `1 + 0i`. Complex multiplication by that identity is not exact for infinite components (its zero
/// imaginary component meets them as `0 · ∞ = NaN`), and the XLA lowering of the same products applies the same rule,
/// so the two backends agree on every input, including inputs whose elements are themselves exactly `1 + 0i`. Real
/// multiplication by one is already exact.
pub(crate) fn multiply_product_elements<T: NumericArrayElement>(left: T, right: T) -> Result<T, ProgramError> {
    if T::data_type().is_complex() {
        let one = Complex::new(1.0, 0.0);
        if left.convert_to::<Complex<f64>>()? == one {
            return Ok(right);
        }
        if right.convert_to::<Complex<f64>>()? == one {
            return Ok(left);
        }
    }
    left.mul(right)
}

/// Element-level mean divisor, serving mean reductions, which have no capability analogue of their own
/// because a mean lowers to a sum followed by a division by the reduced element count.
trait ElementDivideByCount: NumericArrayElement {
    /// Divides this element by `count` after converting `count` to the element type.
    fn divide_by_count(self, count: usize) -> Result<Self, ProgramError>;
}

/// Implements modular arithmetic for a signed sub-byte integer's checked low-bit encoding.
macro_rules! impl_element_divide_by_count_for_signed_sub_byte_integer {
    ($type:ty) => {
        impl ElementDivideByCount for $type {
            fn divide_by_count(self, count: usize) -> Result<Self, ProgramError> {
                let bit_mask = Self::MIN.to_bits() | Self::MAX.to_bits();
                let divisor = Self::from_bits(count as u8 & bit_mask).unwrap().value();
                if divisor == 0 {
                    return Err(TypeError::invalid(format!(
                        "cannot divide an integer array element of data type `{}` by zero",
                        Self::data_type(),
                    ))
                    .into());
                }
                if self == Self::MIN && divisor == -1 {
                    return Err(TypeError::invalid(format!(
                        "cannot divide the minimum integer array element of data type `{}` by -1",
                        Self::data_type(),
                    ))
                    .into());
                }
                Ok(Self::new(self.value() / divisor).unwrap())
            }
        }
    };
}

impl_element_divide_by_count_for_signed_sub_byte_integer!(i1);
impl_element_divide_by_count_for_signed_sub_byte_integer!(i2);
impl_element_divide_by_count_for_signed_sub_byte_integer!(i4);

/// Implements typed arithmetic for signed primitive integers with deterministic two's-complement wrapping.
macro_rules! impl_element_divide_by_count_for_signed_integer {
    ($type:ty) => {
        impl ElementDivideByCount for $type {
            fn divide_by_count(self, count: usize) -> Result<Self, ProgramError> {
                let divisor = count as Self;
                if divisor == 0 {
                    return Err(TypeError::invalid(format!(
                        "cannot divide an integer array element of data type `{}` by zero",
                        Self::data_type(),
                    ))
                    .into());
                }
                if self == Self::MIN && divisor == -1 {
                    return Err(TypeError::invalid(format!(
                        "cannot divide the minimum integer array element of data type `{}` by -1",
                        Self::data_type(),
                    ))
                    .into());
                }
                Ok(self / divisor)
            }
        }
    };
}

impl_element_divide_by_count_for_signed_integer!(i8);
impl_element_divide_by_count_for_signed_integer!(i16);
impl_element_divide_by_count_for_signed_integer!(i32);
impl_element_divide_by_count_for_signed_integer!(i64);

/// Implements modular arithmetic for an unsigned sub-byte integer's checked low-bit encoding.
macro_rules! impl_element_divide_by_count_for_unsigned_sub_byte_integer {
    ($type:ty) => {
        impl ElementDivideByCount for $type {
            fn divide_by_count(self, count: usize) -> Result<Self, ProgramError> {
                let divisor = Self::from_bits(count as u8 & Self::MAX.to_bits()).unwrap().value();
                if divisor == 0 {
                    return Err(TypeError::invalid(format!(
                        "cannot divide an integer array element of data type `{}` by zero",
                        Self::data_type(),
                    ))
                    .into());
                }
                Ok(Self::new(self.value() / divisor).unwrap())
            }
        }
    };
}

impl_element_divide_by_count_for_unsigned_sub_byte_integer!(u1);
impl_element_divide_by_count_for_unsigned_sub_byte_integer!(u2);
impl_element_divide_by_count_for_unsigned_sub_byte_integer!(u4);

/// Implements typed arithmetic for unsigned primitive integers with deterministic modular wrapping.
macro_rules! impl_element_divide_by_count_for_unsigned_integer {
    ($type:ty) => {
        impl ElementDivideByCount for $type {
            fn divide_by_count(self, count: usize) -> Result<Self, ProgramError> {
                let divisor = count as Self;
                if divisor == 0 {
                    return Err(TypeError::invalid(format!(
                        "cannot divide an integer array element of data type `{}` by zero",
                        Self::data_type(),
                    ))
                    .into());
                }
                Ok(self / divisor)
            }
        }
    };
}

impl_element_divide_by_count_for_unsigned_integer!(u8);
impl_element_divide_by_count_for_unsigned_integer!(u16);
impl_element_divide_by_count_for_unsigned_integer!(u32);
impl_element_divide_by_count_for_unsigned_integer!(u64);

/// Implements arithmetic for a low-precision floating-point format through its exact `f64` conversion contract.
macro_rules! impl_element_divide_by_count_for_low_precision_float {
    ($type:ty) => {
        impl ElementDivideByCount for $type {
            #[inline]
            fn divide_by_count(self, count: usize) -> Result<Self, ProgramError> {
                let divisor = Self::from_f64(count as f64)?;
                Ok(Self::from_f64(self.to_f64() / divisor.to_f64())?)
            }
        }
    };
}

impl_element_divide_by_count_for_low_precision_float!(f4e2m1fn);
impl_element_divide_by_count_for_low_precision_float!(f6e2m3fn);
impl_element_divide_by_count_for_low_precision_float!(f6e3m2fn);
impl_element_divide_by_count_for_low_precision_float!(f8e3m4);
impl_element_divide_by_count_for_low_precision_float!(f8e4m3);
impl_element_divide_by_count_for_low_precision_float!(f8e4m3fn);
impl_element_divide_by_count_for_low_precision_float!(f8e4m3fnuz);
impl_element_divide_by_count_for_low_precision_float!(f8e4m3b11fnuz);
impl_element_divide_by_count_for_low_precision_float!(f8e5m2);
impl_element_divide_by_count_for_low_precision_float!(f8e5m2fnuz);
impl_element_divide_by_count_for_low_precision_float!(f8e5m3fnu);
impl_element_divide_by_count_for_low_precision_float!(f8e8m0fnu);

/// Implements ordinary arithmetic for a native or half-precision real floating-point type.
macro_rules! impl_element_divide_by_count_for_float {
    ($type:ty, $from_count:expr) => {
        impl ElementDivideByCount for $type {
            #[inline]
            fn divide_by_count(self, count: usize) -> Result<Self, ProgramError> {
                Ok(self / $from_count(count))
            }
        }
    };
}

impl_element_divide_by_count_for_float!(bf16, |count: usize| bf16::from_f64(count as f64));
impl_element_divide_by_count_for_float!(f16, |count: usize| f16::from_f64(count as f64));
impl_element_divide_by_count_for_float!(f32, |count: usize| count as f32);
impl_element_divide_by_count_for_float!(f64, |count: usize| count as f64);

/// Implements complex arithmetic. Division by a real count acts componentwise to avoid an unnecessary complex norm.
macro_rules! impl_element_divide_by_count_for_complex {
    ($component:ty) => {
        impl ElementDivideByCount for Complex<$component> {
            #[inline]
            fn divide_by_count(self, count: usize) -> Result<Self, ProgramError> {
                // Dividing by a real count is componentwise by definition, which also sidesteps the generic complex
                // division's norm computation, whose intermediate values can overflow for large counts.
                let divisor = count as $component;
                Ok(Complex::new(self.re / divisor, self.im / divisor))
            }
        }
    };
}

impl_element_divide_by_count_for_complex!(f32);
impl_element_divide_by_count_for_complex!(f64);

/// Canonical operation name for [`ArgMaxOperation`].
pub const ARG_MAX_OPERATION_NAME: &str = "argmax";

/// [`Operation`] that computes the index of the largest element of its input along one axis, dropping that axis from
/// the output shape and producing indices of a configurable integer data type. Refer to the documentation of
/// [`ArgMax`] for its semantics.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArgMaxOperation {
    /// Refer to the documentation of [`Self::axis`].
    axis: usize,

    /// Refer to the documentation of [`Self::index_data_type`].
    index_data_type: DataType,
}

impl ArgMaxOperation {
    /// Creates a new [`ArgMaxOperation`] that reduces `axis` and produces indices of `index_data_type`. Type inference
    /// requires `index_data_type` to be an integer data type that can represent every index along `axis`.
    #[inline]
    pub fn new(axis: usize, index_data_type: DataType) -> Self {
        Self { axis, index_data_type }
    }

    /// Creates the [`ArgMaxOperation`] that the [`ArgMax`] capability functions execute or stage for an input of type
    /// `input_type`, normalizing the possibly negative `axis` against the rank of that type.
    fn from_arguments(input_type: &ArrayType, axis: Axis, index_data_type: DataType) -> Result<Self, ProgramError> {
        let rank = input_type.rank();
        let axis = axis.normalize(rank).map_err(|_| {
            TypeError::invalid(format!("`{ARG_MAX_OPERATION_NAME}` axis {axis} is out of bounds for rank {rank}"))
        })?;
        Ok(Self::new(axis, index_data_type))
    }

    /// Returns the axis along which this [`ArgMaxOperation`] searches for the largest element.
    #[inline]
    pub fn axis(&self) -> usize {
        self.axis
    }

    /// Returns the integer [`DataType`] of the indices that this [`ArgMaxOperation`] produces.
    #[inline]
    pub fn index_data_type(&self) -> DataType {
        self.index_data_type
    }
}

impl Display for ArgMaxOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for ArgMaxOperation {
    type Type = ArrayType;

    #[inline]
    fn name(&self) -> &'static str {
        ARG_MAX_OPERATION_NAME
    }

    #[inline]
    fn infer_output_types(
        &self,
        input_types: &[ArrayType],
        _region_interfaces: &[RegionInterface<ArrayType>],
    ) -> Result<Vec<ArrayType>, TypeError> {
        check_count!("input", input_types, 1, TypeError);
        Ok(vec![input_types[0].index_reduction(ARG_MAX_OPERATION_NAME, self.axis, self.index_data_type)?])
    }

    #[inline]
    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, ARG_MAX_OPERATION_NAME)?.bracketed(|operation| {
            operation.field("axis", self.axis)?;
            operation.field("index_data_type", self.index_data_type)
        })
    }
}

impl<D: Domain<Type = ArrayType>> InterpretableOperation<D> for ArgMaxOperation
where
    D::Value: ArgMax,
{
    #[inline]
    fn interpret<I: InterpretationDriver<D>>(
        &self,
        _context: &D,
        _driver: &I,
        inputs: &[D::Value],
    ) -> Result<Vec<D::Value>, ProgramError> {
        check_count!("input", inputs, 1, ProgramError);
        Ok(vec![inputs[0].argmax_with_index_data_type(self.axis, self.index_data_type)?])
    }
}

impl<C: Context<Type = ArrayType, Operation: From<ArgMaxOperation>>> PartiallyEvaluatableOperation<C>
    for ArgMaxOperation
{
}

impl<C: Context<Type = ArrayType>, P: ArrayExtentBatchingPolicy<C>> BatchableOperation<C, ArrayBatchingPolicy<P>>
    for ArgMaxOperation
where
    C::Value: ArgMax,
{
    #[inline]
    fn batch<D: BatchingDriver<C, ArrayBatchingPolicy<P>>>(
        &self,
        context: &BatchingContext<C, ArrayBatchingPolicy<P>>,
        _driver: &D,
        inputs: &[ArrayBatch<C::Value>],
    ) -> Result<Vec<ArrayBatch<C::Value>>, BatchingError> {
        batch_index_reduction(context, inputs, self.axis, |axis| Self::new(axis, self.index_data_type))
    }
}

impl_non_differentiable_operation!(ArgMaxOperation);
impl_non_transposable_operation!(ArgMaxOperation);

/// Represents the ability to compute the index of the largest element of a value along one axis. Ties select the lowest
/// index (including ties between `-0.0` and `+0.0`), an axis that contains a NaN of either sign reports the index of
/// its first NaN, and the reduced axis is dropped from the result shape. Boolean, integer, and floating-point values
/// are supported, while complex values are rejected, because complex numbers have no order. The reduced axis must be
/// non-empty, and the integer index data type must be able to represent every index along it (i.e., its static extent
/// or the upper bound of its dynamic extent). An explicitly sharded reduced axis is supported, and its sharding entry
/// is dropped from the output, leaving the cross-shard combination to the backend partitioner, while inputs with
/// unreduced axes are rejected. These are the semantics of JAX's
/// [`jax.lax.argmax`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.argmax.html),
/// except that JAX silently wraps indices that its index data type cannot represent.
///
/// Concrete [`Array`]s compute the indices immediately, while context-carrying values bind an [`ArgMaxOperation`]
/// through their own context. The indices are integers, and so their derivative is a structural zero.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values implement this capability for [`ArrayType`] and array IR values implement it for [`ArrayIrType`].
///
/// # Example
///
/// The following example finds the largest element of each row, where the first row's tie selects the lower index and
/// the second row reports its NaN:
///
/// ```rust
/// # use ryft_core::{Array, ArgMax, DataType, ProgramError};
/// # fn main() -> Result<(), ProgramError> {
/// let matrix = Array::matrix(2, 3, vec![1.0, 5.0, 5.0, 4.0, f64::NAN, 2.0])?;
/// assert_eq!(matrix.argmax(1)?, Array::vector(vec![1i32, 1])?);
/// assert_eq!(matrix.argmax_with_index_data_type(-1, DataType::U8)?, Array::vector(vec![1u8, 1])?);
/// # Ok(())
/// # }
/// ```
#[capability(projection(ArrayIrType => ArrayType))]
pub trait ArgMax<T = <Self as Capability>::Universe>: Capability + Sized {
    /// Returns the `i32` indices of the largest elements of this value along `axis`, with that axis dropped from the
    /// result shape. Refer to [`Self::argmax_with_index_data_type`] for the semantics of `axis` and for the errors that
    /// this function may return.
    #[inline]
    fn argmax<A: Into<Axis>>(&self, axis: A) -> Result<Self, ProgramError> {
        self.argmax_with_index_data_type(axis, DataType::I32)
    }

    /// Returns the indices of the largest elements of this value along `axis` as `index_data_type` values, with that
    /// axis dropped from the result shape.
    ///
    /// # Parameters
    ///
    ///   - `axis`: [`Axis`] along which the elements are compared. Negative axes count from the end.
    ///   - `index_data_type`: Integer [`DataType`] of the returned indices, which must be able to represent every index
    ///     along `axis`.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if `axis` is out of bounds or may be empty, if the value has complex, token, or
    /// structural-zero elements or unreduced axes, if `index_data_type` is not an integer data type or cannot represent
    /// every index along `axis`, or if the context of the value fails to bind the operation.
    fn argmax_with_index_data_type<A: Into<Axis>>(
        &self,
        axis: A,
        index_data_type: DataType,
    ) -> Result<Self, ProgramError>;
}

impl ArgMax for Array {
    fn argmax_with_index_data_type<A: Into<Axis>>(
        &self,
        axis: A,
        index_data_type: DataType,
    ) -> Result<Self, ProgramError> {
        let operation = ArgMaxOperation::from_arguments(&self.r#type(), axis.into(), index_data_type)?;
        let mut output_types = operation.infer_output_types(&[self.r#type().into_owned()], &[])?;
        check_count!("output", output_types, 1, ProgramError);
        self.index_reduction_elements(output_types.remove(0), operation.axis(), true)
    }
}

// Any context-carrying value computes the index by binding an `ArgMaxOperation` through its context. The
// `ValueDomainDispatch` marker makes this disjoint from the eager value types, which implement the capability directly,
// so it covers the transform tracers without conflicting with the concrete implementations.
impl<
    V: Value<
            Type = ArrayType,
            Dispatch = ValueDomainDispatch,
            Domain: Context<Type = ArrayType, Operation: From<ArgMaxOperation>>,
        >,
> ArgMax<ArrayType> for V
{
    fn argmax_with_index_data_type<A: Into<Axis>>(
        &self,
        axis: A,
        index_data_type: DataType,
    ) -> Result<Self, ProgramError> {
        let operation = ArgMaxOperation::from_arguments(&self.r#type(), axis.into(), index_data_type)?;
        let mut outputs = self.domain().bind(operation, Vec::new(), std::slice::from_ref(self))?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }
}

/// Canonical operation name for [`ArgMinOperation`].
pub const ARG_MIN_OPERATION_NAME: &str = "argmin";

/// [`Operation`] that computes the index of the smallest element of its input along one axis, dropping that axis
/// from the output shape and producing indices of a configurable integer data type. Refer to the documentation of
/// [`ArgMin`] for its semantics.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArgMinOperation {
    /// Refer to the documentation of [`Self::axis`].
    axis: usize,

    /// Refer to the documentation of [`Self::index_data_type`].
    index_data_type: DataType,
}

impl ArgMinOperation {
    /// Creates a new [`ArgMinOperation`] that reduces `axis` and produces indices of `index_data_type`. Type inference
    /// requires `index_data_type` to be an integer data type that can represent every index along `axis`.
    #[inline]
    pub fn new(axis: usize, index_data_type: DataType) -> Self {
        Self { axis, index_data_type }
    }

    /// Creates the [`ArgMinOperation`] that the [`ArgMin`] capability functions execute or stage for an input of type
    /// `input_type`, normalizing the possibly negative `axis` against the rank of that type.
    fn from_arguments(input_type: &ArrayType, axis: Axis, index_data_type: DataType) -> Result<Self, ProgramError> {
        let rank = input_type.rank();
        let axis = axis.normalize(rank).map_err(|_| {
            TypeError::invalid(format!("`{ARG_MIN_OPERATION_NAME}` axis {axis} is out of bounds for rank {rank}"))
        })?;
        Ok(Self::new(axis, index_data_type))
    }

    /// Returns the axis along which this [`ArgMinOperation`] searches for the smallest element.
    #[inline]
    pub fn axis(&self) -> usize {
        self.axis
    }

    /// Returns the integer [`DataType`] of the indices that this [`ArgMinOperation`] produces.
    #[inline]
    pub fn index_data_type(&self) -> DataType {
        self.index_data_type
    }
}

impl Display for ArgMinOperation {
    #[inline]
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render(formatter, 0)
    }
}

impl Operation for ArgMinOperation {
    type Type = ArrayType;

    #[inline]
    fn name(&self) -> &'static str {
        ARG_MIN_OPERATION_NAME
    }

    #[inline]
    fn infer_output_types(
        &self,
        input_types: &[ArrayType],
        _region_interfaces: &[RegionInterface<ArrayType>],
    ) -> Result<Vec<ArrayType>, TypeError> {
        check_count!("input", input_types, 1, TypeError);
        Ok(vec![input_types[0].index_reduction(ARG_MIN_OPERATION_NAME, self.axis, self.index_data_type)?])
    }

    #[inline]
    fn render(&self, formatter: &mut std::fmt::Formatter<'_>, indentation: usize) -> std::fmt::Result {
        OperationFormatter::new(formatter, indentation, ARG_MIN_OPERATION_NAME)?.bracketed(|operation| {
            operation.field("axis", self.axis)?;
            operation.field("index_data_type", self.index_data_type)
        })
    }
}

impl<D: Domain<Type = ArrayType>> InterpretableOperation<D> for ArgMinOperation
where
    D::Value: ArgMin,
{
    #[inline]
    fn interpret<I: InterpretationDriver<D>>(
        &self,
        _context: &D,
        _driver: &I,
        inputs: &[D::Value],
    ) -> Result<Vec<D::Value>, ProgramError> {
        check_count!("input", inputs, 1, ProgramError);
        Ok(vec![inputs[0].argmin_with_index_data_type(self.axis, self.index_data_type)?])
    }
}

impl<C: Context<Type = ArrayType, Operation: From<ArgMinOperation>>> PartiallyEvaluatableOperation<C>
    for ArgMinOperation
{
}

impl<C: Context<Type = ArrayType>, P: ArrayExtentBatchingPolicy<C>> BatchableOperation<C, ArrayBatchingPolicy<P>>
    for ArgMinOperation
where
    C::Value: ArgMin,
{
    #[inline]
    fn batch<D: BatchingDriver<C, ArrayBatchingPolicy<P>>>(
        &self,
        context: &BatchingContext<C, ArrayBatchingPolicy<P>>,
        _driver: &D,
        inputs: &[ArrayBatch<C::Value>],
    ) -> Result<Vec<ArrayBatch<C::Value>>, BatchingError> {
        batch_index_reduction(context, inputs, self.axis, |axis| Self::new(axis, self.index_data_type))
    }
}

impl_non_differentiable_operation!(ArgMinOperation);
impl_non_transposable_operation!(ArgMinOperation);

/// Represents the ability to compute the index of the smallest element of a value along one axis. Ties select the
/// lowest index (including ties between `-0.0` and `+0.0`), an axis that contains a NaN of either sign reports the
/// index of its first NaN, and the reduced axis is dropped from the result shape. Boolean, integer, and floating-point
/// values are supported, while complex values are rejected, because complex numbers have no order. The reduced axis
/// must be non-empty, and the integer index data type must be able to represent every index along it (i.e., its static
/// extent or the upper bound of its dynamic extent). An explicitly sharded reduced axis is supported, and its sharding
/// entry is dropped from the output, leaving the cross-shard combination to the backend partitioner, while inputs with
/// unreduced axes are rejected. These are the semantics of JAX's
/// [`jax.lax.argmin`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.argmin.html),
/// except that JAX silently wraps indices that its index data type cannot represent.
///
/// Concrete [`Array`]s compute the indices immediately, while context-carrying values bind an [`ArgMinOperation`]
/// through their own context. The indices are integers, and so their derivative is a structural zero.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values implement this capability for [`ArrayType`] and array IR values implement it for [`ArrayIrType`].
///
/// # Example
///
/// The following example finds the smallest element of each row, where the first row's tie selects the lower index and
/// the second row reports its NaN:
///
/// ```rust
/// # use ryft_core::{Array, ArgMin, DataType, ProgramError};
/// # fn main() -> Result<(), ProgramError> {
/// let matrix = Array::matrix(2, 3, vec![1.0, 0.0, 0.0, 4.0, f64::NAN, 2.0])?;
/// assert_eq!(matrix.argmin(1)?, Array::vector(vec![1i32, 1])?);
/// assert_eq!(matrix.argmin_with_index_data_type(-1, DataType::I64)?, Array::vector(vec![1i64, 1])?);
/// # Ok(())
/// # }
/// ```
#[capability(projection(ArrayIrType => ArrayType))]
pub trait ArgMin<T = <Self as Capability>::Universe>: Capability + Sized {
    /// Returns the `i32` indices of the smallest elements of this value along `axis`, with that axis dropped from the
    /// result shape. Refer to [`Self::argmin_with_index_data_type`] for the semantics of `axis` and for the errors that
    /// this function may return.
    #[inline]
    fn argmin<A: Into<Axis>>(&self, axis: A) -> Result<Self, ProgramError> {
        self.argmin_with_index_data_type(axis, DataType::I32)
    }

    /// Returns the indices of the smallest elements of this value along `axis` as `index_data_type` values, with that
    /// axis dropped from the result shape.
    ///
    /// # Parameters
    ///
    ///   - `axis`: [`Axis`] along which the elements are compared. Negative axes count from the end.
    ///   - `index_data_type`: Integer [`DataType`] of the returned indices, which must be able to represent every index
    ///     along `axis`.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if `axis` is out of bounds or may be empty, if the value has complex, token, or
    /// structural-zero elements or unreduced axes, if `index_data_type` is not an integer data type or cannot represent
    /// every index along `axis`, or if the context of the value fails to bind the operation.
    fn argmin_with_index_data_type<A: Into<Axis>>(
        &self,
        axis: A,
        index_data_type: DataType,
    ) -> Result<Self, ProgramError>;
}

impl ArgMin for Array {
    fn argmin_with_index_data_type<A: Into<Axis>>(
        &self,
        axis: A,
        index_data_type: DataType,
    ) -> Result<Self, ProgramError> {
        let operation = ArgMinOperation::from_arguments(&self.r#type(), axis.into(), index_data_type)?;
        let mut output_types = operation.infer_output_types(&[self.r#type().into_owned()], &[])?;
        check_count!("output", output_types, 1, ProgramError);
        self.index_reduction_elements(output_types.remove(0), operation.axis(), false)
    }
}

// Any context-carrying value computes the index by binding an `ArgMinOperation` through its context. The
// `ValueDomainDispatch` marker makes this disjoint from the eager value types, which implement the capability directly,
// so it covers the transform tracers without conflicting with the concrete implementations.
impl<
    V: Value<
            Type = ArrayType,
            Dispatch = ValueDomainDispatch,
            Domain: Context<Type = ArrayType, Operation: From<ArgMinOperation>>,
        >,
> ArgMin<ArrayType> for V
{
    fn argmin_with_index_data_type<A: Into<Axis>>(
        &self,
        axis: A,
        index_data_type: DataType,
    ) -> Result<Self, ProgramError> {
        let operation = ArgMinOperation::from_arguments(&self.r#type(), axis.into(), index_data_type)?;
        let mut outputs = self.domain().bind(operation, Vec::new(), std::slice::from_ref(self))?;
        check_count!("output", outputs, 1, ProgramError);
        Ok(outputs.remove(0))
    }
}

impl ArrayType {
    /// Returns the output [`ArrayType`] of the index reduction named `operation_name` (i.e., `argmax` or `argmin`)
    /// of `self` along `axis` with `index_data_type` indices, after validating that:
    ///
    ///   - `axis` is within `0..self.rank()`,
    ///   - the element data type of `self` is Boolean, integer, or floating point, since complex numbers have no order,
    ///   - `index_data_type` is an integer data type,
    ///   - the reduced dimension is non-empty (i.e., its static extent or the lower bound of its dynamic extent is at
    ///     least one), since an empty axis has no extremal element,
    ///   - `index_data_type` can represent every index along `axis` (i.e., up to its static extent or the upper bound
    ///     of its dynamic extent minus one), and
    ///   - `self` has no unreduced mesh axes, since the extremum of partial contributions differs from the extremum
    ///     of their total.
    ///
    /// The output is the type of a maximum reduction of `self` along `axis` (refer to the documentation of
    /// [`ArrayType::reduce`]), with the element data type replaced by `index_data_type`.
    fn index_reduction(&self, operation_name: &str, axis: usize, index_data_type: DataType) -> Result<Self, TypeError> {
        let rank = self.rank();
        if axis >= rank {
            return Err(TypeError::invalid(format!("`{operation_name}` axis {axis} is out of bounds for rank {rank}")));
        }

        let data_type = self.data_type();
        if !data_type.is_boolean() && !data_type.is_integer() && !data_type.is_floating_point() {
            return Err(TypeError::invalid(format!("`{operation_name}` does not support data type `{data_type}`")));
        }

        if !index_data_type.is_integer() {
            return Err(TypeError::invalid(format!(
                "`{operation_name}` requires an integer index data type but got `{index_data_type}`",
            )));
        }

        let dimension = self.dimension(axis);
        let (lower, upper) = dimension.bounds().representable_extent_range().map_err(|error| {
            TypeError::invalid(format!("`{operation_name}` cannot represent the extent of axis {axis}: {error}"))
        })?;
        if lower == 0 {
            return Err(TypeError::invalid(format!(
                "`{operation_name}` requires a non-empty axis but axis {axis} has extent `{dimension}`",
            )));
        }

        // Signed indices reserve their top bit for the sign, so a `b`-bit index represents `0..2^(b - 1)`
        // when signed and `0..2^b` when unsigned.
        let index_bits = index_data_type.bit_width() - usize::from(index_data_type.is_signed());
        let maximum_index = (1u128 << index_bits) - 1;
        if (upper - 1) as u128 > maximum_index {
            return Err(TypeError::invalid(format!(
                "`{}` index data type `{}` cannot represent index {} of axis {}",
                operation_name,
                index_data_type,
                upper - 1,
                axis,
            )));
        }

        if self.sharding().is_some_and(|sharding| !sharding.unreduced_axes().is_empty()) {
            return Err(TypeError::invalid(format!("`{operation_name}` cannot reduce inputs with unreduced axes")));
        }

        Ok(self.reduce(&[axis], ReductionKind::Max)?.with_data_type(index_data_type))
    }
}

impl Array {
    /// Computes the index of the largest element along `axis` when `maximize` is `true`, or of the smallest one
    /// otherwise, for every output position, encoding the indices as `output_type` elements. Callers must have
    /// validated the input and derived `output_type` through the type inference of [`ArgMaxOperation`] or
    /// [`ArgMinOperation`], which guarantees a non-empty reduced axis, an ordered element data type, and
    /// indices that `output_type` can represent.
    fn index_reduction_elements(
        &self,
        output_type: ArrayType,
        axis: usize,
        maximize: bool,
    ) -> Result<Self, ProgramError> {
        let data_type = self.r#type().data_type();
        let input_shape = self.r#type().static_shape().unwrap();
        let input_addressing = ArrayAddressing::new(self.r#type().into_owned())?;
        let output_addressing = ArrayAddressing::new(output_type.clone())?;

        // Every element is compared through `(is NaN, order key)`, using the canonical order key from
        // `DataType::element_order_key` (which ties signed zeros and orders every NaN like the same positive NaN).
        // A NaN therefore beats every ordered element for both directions, which is why the minimizing key inverts the
        // NaN flag, and only a strictly better key replaces the best so far, which makes the lowest index win ties.
        let mut indices = Vec::with_capacity(output_addressing.element_count());
        let mut output_index = vec![0usize; output_type.rank()];
        let mut input_index = vec![0usize; input_shape.rank()];
        for _ in 0..output_addressing.element_count() {
            input_index[..axis].copy_from_slice(&output_index[..axis]);
            input_index[axis + 1..].copy_from_slice(&output_index[axis..]);
            let mut best = None::<(usize, (bool, u64))>;
            for position in 0..input_shape[axis] {
                input_index[axis] = position;
                let bytes = &self.storage_bytes()[input_addressing.byte_range_unchecked(&input_index)];
                let order_key = data_type.element_order_key(bytes, true).unwrap();
                let is_nan = data_type.is_floating_point() && data_type.element_as_f64(bytes).unwrap().is_nan();
                let key = if maximize { (is_nan, order_key) } else { (!is_nan, order_key) };
                if best.is_none_or(|(_, best_key)| if maximize { key > best_key } else { key < best_key }) {
                    best = Some((position, key));
                }
            }
            indices.push(best.unwrap().0);
            output_addressing.advance_index(&mut output_index);
        }

        let index_data_type = output_type.data_type();
        dispatch_on_array_element_type!(index_data_type, |Element| {
            Self::from_fn_elements(output_type, |index| Element::from_unsigned(indices[index] as u64))
        })
    }
}

/// Batches the index reduction that `operation_fn` creates for a given reduced axis (i.e., an [`ArgMaxOperation`] or an
/// [`ArgMinOperation`]) of the single input in `inputs` along the per-item axis `axis`. The reduced axis is expressed
/// in the per-item coordinate system, so it shifts past the inserted batch axis, and the output batch axis moves down
/// by one when the reduced axis precedes it, because the output drops that axis.
fn batch_index_reduction<
    C: Context<Type = ArrayType>,
    P: ArrayExtentBatchingPolicy<C>,
    O: InterpretableOperation<C> + Operation<Type = ArrayType>,
    F: Fn(usize) -> O,
>(
    context: &BatchingContext<C, ArrayBatchingPolicy<P>>,
    inputs: &[ArrayBatch<C::Value>],
    axis: usize,
    operation_fn: F,
) -> Result<Vec<ArrayBatch<C::Value>>, BatchingError> {
    check_count!("input", inputs, 1, ProgramError);
    let Some(batch_axis) = inputs[0].batch_axis_position() else {
        return operation_fn(axis).interpret_with_batch_axes(context, inputs, &[BatchAxis::replicated()]);
    };
    let lifted_axis = if axis < batch_axis { axis } else { axis + 1 };
    let output_axis = if axis < batch_axis { batch_axis - 1 } else { batch_axis };
    operation_fn(lifted_axis).interpret_with_batch_axes(context, inputs, &[BatchAxis::from_position(output_axis)])
}

/// Group of the reduction capabilities [`Reduce`], [`ArgMax`], and [`ArgMin`]. It is implemented automatically
/// for every type that implements all of its members.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor and is passed to every member,
/// so that homogeneous array values implement this bundle for [`ArrayType`] and array IR values implement it for
/// [`ArrayIrType`].
pub trait ReductionOperations<T = <Self as Capability>::Universe>:
    Capability + Reduce<T> + ArgMax<T> + ArgMin<T>
{
}

impl<T, V: Reduce<T> + ArgMax<T> + ArgMin<T>> ReductionOperations<T> for V {}

#[cfg(test)]
mod tests {
    use indoc::indoc;
    use num_complex::Complex as ComplexNumber;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrValue, ArrayOperation, ArrayType, DataType, Dimension, DimensionBounds,
        DimensionVariable, Layout, LogicalMesh, Memory, MeshAxis, MeshAxisType, Shape, Sharding, ShardingDimension,
        StridedLayout,
    };
    use crate::contexts::{EagerContext, StagingContext};
    use crate::differentiation::{DifferentiationError, TransposableOperation, TranspositionContext, differentiate_at};
    use crate::macros::{
        check_operation_batching, check_operation_differentiation, check_operation_partial_evaluation,
        check_operation_transposition, check_operation_type_inference,
    };
    use crate::parameters::Placeholder;
    use crate::partial::PartialValue;
    use crate::programs::serialization::{
        MAXIMUM_SERIALIZED_RECORDS, SerializableOperation, SerializationDecoder, SerializationEncoder,
        SerializationError,
    };
    use crate::programs::{EmptyRegionDriver, MaybeZero, ProgramBuilder, ProgramError, Typed};
    use crate::tracing::{DomainTracer, Trace, TracingContext};

    use super::*;

    #[test]
    fn test_reduction_kind_name() {
        for (kind, name) in [
            (ReductionKind::Sum, "sum"),
            (ReductionKind::Product, "product"),
            (ReductionKind::Mean, "mean"),
            (ReductionKind::LogSumExp, "log_sum_exp"),
            (ReductionKind::Max, "max"),
            (ReductionKind::Min, "min"),
            (ReductionKind::Any, "any"),
            (ReductionKind::All, "all"),
        ] {
            assert_eq!(kind.name(), name);
            assert_eq!(kind.to_string(), name);
        }
    }

    #[test]
    fn test_reduction_kind_serialization() {
        for (kind, tag) in [
            (ReductionKind::Sum, "Sum"),
            (ReductionKind::Product, "Product"),
            (ReductionKind::Mean, "Mean"),
            (ReductionKind::LogSumExp, "LogSumExp"),
            (ReductionKind::Max, "Max"),
            (ReductionKind::Min, "Min"),
            (ReductionKind::Any, "Any"),
            (ReductionKind::All, "All"),
        ] {
            let encoded = serde_json::to_value(kind).unwrap();
            assert_eq!(encoded, serde_json::json!(tag));
            assert_eq!(serde_json::from_value::<ReductionKind>(encoded).unwrap(), kind);
        }
        assert!(serde_json::from_str::<ReductionKind>(r#""Unknown""#).is_err());
    }

    #[test]
    fn test_reduce() {
        let operation = ReduceOperation::new(vec![0, 2], ReductionKind::Sum);
        assert_eq!(operation.axes(), &[0, 2]);
        assert_eq!(operation.kind(), ReductionKind::Sum);
        assert_eq!(operation.output_sharding(), None);
        assert_eq!(operation.to_string(), "reduce [kind=sum, axes=[0, 2]]");
    }

    #[test]
    fn test_reduce_operation_with_output_sharding() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::replicated(mesh, 1);

        // Sums and extrema accept a requested output sharding, and passing `None` clears it again.
        for kind in [ReductionKind::Sum, ReductionKind::Max, ReductionKind::Min] {
            let operation = ReduceOperation::new(vec![0], kind).with_output_sharding(sharding.clone()).unwrap();
            assert_eq!(operation.output_sharding(), Some(&sharding));
            assert_eq!(operation.with_output_sharding(None).unwrap().output_sharding(), None);
        }

        // Every other reduction kind rejects a requested output sharding when the operation is constructed, while
        // still accepting the absence of one.
        for kind in [
            ReductionKind::Product,
            ReductionKind::Mean,
            ReductionKind::LogSumExp,
            ReductionKind::Any,
            ReductionKind::All,
        ] {
            assert_eq!(
                ReduceOperation::new(vec![0], kind).with_output_sharding(sharding.clone()),
                Err(TypeError::invalid(format!(
                    "`reduce` with kind `{kind}` does not support a requested output sharding (only kinds `sum`, \
                     `max`, and `min` do)",
                ))),
            );
            assert_eq!(
                ReduceOperation::new(vec![0], kind).with_output_sharding(None),
                Ok(ReduceOperation::new(vec![0], kind)),
            );
        }
    }

    #[test]
    fn test_reduce_operation_serialization() {
        // Unsharded reductions charge only their reduced axes against the record budget.
        let unsharded = ReduceOperation::new(vec![0, 2], ReductionKind::Sum);
        let encoded_unsharded = serde_json::to_value(&unsharded).unwrap();
        assert_eq!(encoded_unsharded, serde_json::json!({ "axes": [0, 2], "kind": "Sum", "output_sharding": null }),);
        assert_eq!(serde_json::from_value::<ReduceOperation>(encoded_unsharded).unwrap(), unsharded);

        let mut encoder = SerializationEncoder::new();
        encoder.reserve_records(MAXIMUM_SERIALIZED_RECORDS - 2).unwrap();
        let operation = ArrayOperation::<Array>::Reduce(unsharded);
        let wire = operation.encode(&[], &mut encoder).unwrap();
        assert_eq!(
            encoder.reserve_records(1),
            Err(SerializationError::unsupported(format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"))),
        );
        let decoder = SerializationDecoder::new(Vec::new());
        decoder.reserve_records(MAXIMUM_SERIALIZED_RECORDS - 2).unwrap();
        assert_eq!(ArrayOperation::decode(wire, &[], &decoder), Ok(operation));
        assert_eq!(
            decoder.reserve_records(1),
            Err(SerializationError::invalid(format!("record count exceeds {MAXIMUM_SERIALIZED_RECORDS}"))),
        );

        // Sharded `Sum` reductions roundtrip with `output_sharding` and charge both axes and sharding records.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
        let sharded = ReduceOperation::new(vec![0], ReductionKind::Sum).with_output_sharding(sharding.clone()).unwrap();
        let encoded_sharded = serde_json::to_value(&sharded).unwrap();
        assert_eq!(
            encoded_sharded,
            serde_json::json!({
                "axes": [0],
                "kind": "Sum",
                "output_sharding": serde_json::to_value(&sharding).unwrap(),
            }),
        );
        assert_eq!(serde_json::from_value::<ReduceOperation>(encoded_sharded).unwrap(), sharded);

        // `sharding` has 1 mesh axis + 1 dimension + 1 sharded axis name = 3 records, plus 1 reduced axis = 4 records.
        let mut sharded_encoder = SerializationEncoder::new();
        sharded_encoder.reserve_records(MAXIMUM_SERIALIZED_RECORDS - 4).unwrap();
        let operation = ArrayOperation::<Array>::Reduce(sharded);
        let wire = operation.encode(&[], &mut sharded_encoder).unwrap();
        assert_eq!(
            sharded_encoder.reserve_records(1),
            Err(SerializationError::unsupported(format!("record count exceeding {MAXIMUM_SERIALIZED_RECORDS}"))),
        );
        let sharded_decoder = SerializationDecoder::new(Vec::new());
        sharded_decoder.reserve_records(MAXIMUM_SERIALIZED_RECORDS - 4).unwrap();
        assert_eq!(ArrayOperation::decode(wire, &[], &sharded_decoder), Ok(operation));
        assert_eq!(
            sharded_decoder.reserve_records(1),
            Err(SerializationError::invalid(format!("record count exceeds {MAXIMUM_SERIALIZED_RECORDS}"))),
        );

        // A deserialized `Mean` reduction with a requested output sharding, which `with_output_sharding` never
        // constructs, is rejected by type inference.
        let forged = serde_json::from_value::<ReduceOperation>(serde_json::json!({
            "axes": [0],
            "kind": "Mean",
            "output_sharding": serde_json::to_value(&sharding).unwrap(),
        }))
        .unwrap();
        check_operation_type_inference!(
            operation = forged,
            cases = [{
                input_types = [ArrayType::new_static(DataType::F32, [4, 2])],
                error = "`reduce` with kind `mean` does not support a requested output sharding (only kinds `sum`, \
                         `max`, and `min` do)",
            }],
        );

        // Unknown fields are rejected during deserialization.
        assert!(
            serde_json::from_value::<ReduceOperation>(serde_json::json!({
                "axes": [0],
                "kind": "Sum",
                "output_sharding": null,
                "extra": true,
            }))
            .is_err()
        );
    }

    #[test]
    fn test_reduce_unreduced_kinds() {
        // A reduction over a dimension sharded along `x` may leave its cross-device part pending, in which case its
        // output is unreduced along `x` with the kind that this reduction defers (JAX's `reduce_max` and `reduce_min`
        // with an unreduced `out_sharding`).
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharded = ArrayType::new_static(DataType::F32, [4, 2])
            .with_sharding(
                Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])
                    .unwrap(),
            )
            .unwrap();
        let unreduced = |rank: usize, kind: UnreducedKind| {
            Sharding::replicated(mesh.clone(), rank)
                .with_unreduced_axes(["x"])
                .unwrap()
                .with_unreduced_kind(kind)
                .unwrap()
        };
        let unreduced_type = |shape: &[usize], kind: UnreducedKind| {
            ArrayType::new_static(DataType::F32, shape.to_vec())
                .with_sharding(unreduced(shape.len(), kind))
                .unwrap()
        };
        for (reduction, kind) in [
            (ReductionKind::Sum, UnreducedKind::Sum),
            (ReductionKind::Max, UnreducedKind::Max),
            (ReductionKind::Min, UnreducedKind::Min),
        ] {
            check_operation_type_inference!(
                operation = ReduceOperation::new(vec![0], reduction).with_output_sharding(unreduced(1, kind)).unwrap(),
                cases = [{ input_types = [sharded.clone()], output_types = [unreduced_type(&[2], kind)] }],
            );
        }
        check_operation_type_inference!(
            operation = ReduceOperation::new(vec![0], ReductionKind::Max)
                .with_output_sharding(unreduced(1, UnreducedKind::Sum))
                .unwrap(),
            cases = [{
                input_types = [sharded.clone()],
                error = "`reduce` with kind `max` output sharding unreduced axes must have kind `max` but got kind \
                         `sum`",
            }],
        );

        // A reduction of an unreduced input must commute with the input's pending reduction, and its output keeps
        // the input's unreduced axes and kind.
        for (reduction, kind) in [
            (ReductionKind::Sum, UnreducedKind::Sum),
            (ReductionKind::Mean, UnreducedKind::Sum),
            (ReductionKind::Max, UnreducedKind::Max),
            (ReductionKind::Min, UnreducedKind::Min),
        ] {
            check_operation_type_inference!(
                operation = ReduceOperation::new(vec![0], reduction),
                cases = [{ input_types = [unreduced_type(&[2], kind)], output_types = [unreduced_type(&[], kind)] }],
            );
        }
        for (reduction, kind, expected) in [
            (ReductionKind::Sum, UnreducedKind::Max, "sum"),
            (ReductionKind::Mean, UnreducedKind::Min, "sum"),
            (ReductionKind::Max, UnreducedKind::Sum, "max"),
            (ReductionKind::Min, UnreducedKind::Max, "min"),
        ] {
            check_operation_type_inference!(
                operation = ReduceOperation::new(vec![0], reduction),
                cases = [{
                    input_types = [unreduced_type(&[2], kind)],
                    error = format!(
                        "`reduce` with kind `{reduction}` supports only unreduced inputs of kind `{expected}` but got \
                         kind `{kind}`",
                    ),
                }],
            );
        }
        for reduction in [ReductionKind::Product, ReductionKind::LogSumExp] {
            check_operation_type_inference!(
                operation = ReduceOperation::new(vec![0], reduction),
                cases = [{
                    input_types = [unreduced_type(&[2], UnreducedKind::Max)],
                    error = format!("`reduce` with kind `{reduction}` cannot reduce inputs with unreduced axes"),
                }],
            );
        }

        // Concrete arrays evaluate the same rules and record the requested sharding.
        let input = Array::from_logical_bytes(
            sharded.clone(),
            &Array::matrix(4, 2, vec![1.0f32, 7.0, 5.0, 2.0, 0.0, 3.0, 4.0, 6.0]).unwrap().logical_bytes(),
        )
        .unwrap();
        let output = input
            .reduce_with_output_sharding(&[0], ReductionKind::Max, Some(unreduced(1, UnreducedKind::Max)))
            .unwrap();
        assert_eq!(output.r#type().into_owned(), unreduced_type(&[2], UnreducedKind::Max));
        assert_eq!(output.to_f64s(), vec![5.0, 7.0]);
    }

    #[test]
    fn test_reduce_type_inference() {
        check_operation_type_inference!(
            operation = ReduceOperation::new(vec![1], ReductionKind::Sum),
            cases = [
                {
                    input_types = [ArrayType::new_static(DataType::F64, [3, 2])],
                    output_types = [ArrayType::new_static(DataType::F64, [3])],
                },
                {
                    input_types = [ArrayType::new_static(DataType::F64, [3])],
                    error = "`reduce` axis 1 is out of bounds for rank 1",
                },
            ],
        );
    }

    #[test]
    fn test_reduce_type_inference_output_sharding() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap(),
        ])
        .unwrap();
        let input = ArrayType::new_static(DataType::F64, [2, 3])
            .with_sharding(
                Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])
                    .unwrap(),
            )
            .unwrap();
        let unreduced = Sharding::replicated(mesh.clone(), 1).with_unreduced_axes(["x"]).unwrap();

        // The requested partial sum may defer only a sum that the input placement actually requires.
        check_operation_type_inference!(
            operation = ReduceOperation::new(vec![0], ReductionKind::Sum)
                .with_output_sharding(unreduced.clone())
                .unwrap(),
            cases = [{
                input_types = [input.clone()],
                output_types = [ArrayType::new_static(DataType::F64, [3]).with_sharding(unreduced.clone()).unwrap()],
            }],
        );
        check_operation_type_inference!(
            operation = ReduceOperation::new(vec![0], ReductionKind::Sum)
                .with_output_sharding(Sharding::replicated(mesh, 1).with_unreduced_axes(["y"]).unwrap())
                .unwrap(),
            cases = [{
                input_types = [input.clone()],
                error = "`reduce` output sharding unreduced axes must be among the explicit axes sharding the \
                         reduced dimensions or the input's unreduced axes",
            }],
        );
    }

    #[test]
    fn test_reduce_type_inference_output_sharding_state() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let input = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(
                Sharding::replicated(mesh.clone(), 1)
                    .with_reduced_axes(["x"])
                    .unwrap()
                    .with_varying_manual_axes(["m"])
                    .unwrap(),
            )
            .unwrap();

        // A placement request leaves the input's semantic state intact without staging a collective.
        check_operation_type_inference!(
            operation = ReduceOperation::new(vec![0], ReductionKind::Sum)
                .with_output_sharding(Sharding::replicated(mesh.clone(), 0))
                .unwrap(),
            cases = [{
                input_types = [input],
                output_types = [ArrayType::scalar(DataType::F32)
                    .with_sharding(Sharding::replicated(mesh.clone(), 0)
                        .with_reduced_axes(["x"]).unwrap()
                        .with_varying_manual_axes(["m"]).unwrap()).unwrap()],
            }],
        );
        let input = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh.clone(), 1))
            .unwrap();
        check_operation_type_inference!(
            operation = ReduceOperation::new(vec![0], ReductionKind::Sum)
                .with_output_sharding(Sharding::replicated(mesh.clone(), 0).with_reduced_axes(["x"]).unwrap())
                .unwrap(),
            cases = [{
                input_types = [input.clone()],
                error = "`reduce` output sharding cannot request reduced axes",
            }],
        );
        check_operation_type_inference!(
            operation = ReduceOperation::new(vec![0], ReductionKind::Sum)
                .with_output_sharding(Sharding::replicated(mesh, 0).with_varying_manual_axes(["m"]).unwrap())
                .unwrap(),
            cases = [{
                input_types = [input],
                error = "`reduce` output sharding cannot change manual variation",
            }],
        );
    }

    #[test]
    fn test_reduce_interpretation() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let output_sharding = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let input_type = ArrayType::new_static(DataType::F64, [2, 3])
            .with_layout(Layout::Strided(StridedLayout::new(vec![24, 8])))
            .with_memory(Memory::Host { pinned: true })
            .with_sharding(
                Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])
                    .unwrap(),
            )
            .unwrap();
        let input = Array::from_elements::<f64>(input_type, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let outputs = ReduceOperation::new(vec![1], ReductionKind::Sum)
            .interpret(&EagerContext::<Array>::new(), &EmptyRegionDriver, std::slice::from_ref(&input))
            .unwrap();
        let output = outputs.into_iter().next().unwrap();

        // The eager kernel and type inference must agree on the complete output type: reduction projects sharding,
        // preserves memory placement, and clears the rank-specific layout.
        assert_eq!(
            output.r#type().as_ref(),
            &ArrayType::new_static(DataType::F64, [2])
                .with_memory(Memory::Host { pinned: true })
                .with_sharding(output_sharding)
                .unwrap(),
        );
        assert_eq!(output.elements::<f64>(), Ok(vec![6.0, 15.0]));

        // A sum with a requested output sharding interprets through `Reduce::reduce_sum`, whose output type records
        // that request.
        let unreduced = Sharding::replicated(mesh, 1).with_unreduced_axes(["x"]).unwrap();
        let outputs = ReduceOperation::new(vec![0], ReductionKind::Sum)
            .with_output_sharding(unreduced.clone())
            .unwrap()
            .interpret(&EagerContext::<Array>::new(), &EmptyRegionDriver, std::slice::from_ref(&input))
            .unwrap();
        let output = outputs.into_iter().next().unwrap();
        assert_eq!(
            output.r#type().as_ref(),
            &ArrayType::new_static(DataType::F64, [3])
                .with_memory(Memory::Host { pinned: true })
                .with_sharding(unreduced)
                .unwrap(),
        );
        assert_eq!(output.elements::<f64>(), Ok(vec![5.0, 7.0, 9.0]));
    }

    #[test]
    fn test_reduce_partial_evaluation() {
        check_operation_partial_evaluation!(
            operation = ReduceOperation::new(vec![0], ReductionKind::Product),
            inputs = [Array::vector(vec![2f32, 3.0, 4.0]).unwrap()],
            expected = Array::scalar(24f32).unwrap(),
        );
        check_operation_partial_evaluation!(
            operation = ReduceOperation::new(vec![0], ReductionKind::LogSumExp),
            inputs = [Array::vector(vec![0.0, 0.0]).unwrap()],
            expected = Array::scalar(std::f64::consts::LN_2).unwrap(),
        );
    }

    #[test]
    fn test_reduce_batching() {
        check_operation_batching!(
            @exact,
            operation = ReduceOperation::new(vec![0], ReductionKind::Product),
            axis_size = 2,
            cases = [{
                inputs = [(@mapped(axis = 1), Array::matrix(3, 2, vec![2f32, 5.0, 3.0, 6.0, 4.0, 7.0]).unwrap())],
                outputs = [(@mapped(axis = 0), Array::vector(vec![24f32, 210.0]).unwrap())],
            }],
        );

        // Replicated inputs reduce once for every batch item, while mapped inputs reduce each batch item independently.
        // For the mapped case, the physical input is [3 batch items, 2 rows, 3 columns] mapped at axis 0, and so the
        // per-item axis 1 (i.e., the columns) is physical axis 2.
        check_operation_batching!(
            @exact,
            operation = ReduceOperation::new(vec![1], ReductionKind::Sum),
            axis_size = 2,
            cases = [{
                inputs = [(@replicated, Array::matrix(2, 3, vec![1.0; 6]).unwrap())],
                outputs = [(@replicated, Array::vector(vec![3.0, 3.0]).unwrap())],
            }],
        );

        check_operation_batching!(
            @exact,
            operation = ReduceOperation::new(vec![1], ReductionKind::Sum),
            axis_size = 3,
            cases = [{
                inputs = [(@mapped(axis = 0), Array::from_elements::<f64>(
                    ArrayType::new_static(DataType::F64, [3, 2, 3]),
                    &(0..18).map(|index| index as f64).collect::<Vec<_>>(),
                ).unwrap())],
                outputs = [(@mapped(axis = 0), Array::matrix(3, 2, vec![3.0, 12.0, 21.0, 30.0, 39.0, 48.0]).unwrap())],
            }],
        );
    }

    #[test]
    fn test_reduce_batching_axes_around_mapped_axis() {
        // Per-item axes on both sides of the mapped axis lift independently: axis 0 keeps its physical position while
        // axis 2 shifts past the mapped axis, and the output batch axis moves down past the reduced axis 0.
        check_operation_batching!(
            @exact,
            operation = ReduceOperation::new(vec![0, 2], ReductionKind::Sum),
            axis_size = 2,
            cases = [{
                inputs = [(@mapped(axis = 1), Array::from_elements::<f64>(
                    ArrayType::new_static(DataType::F64, [2, 2, 2, 2]),
                    &(0..16).map(|index| index as f64).collect::<Vec<_>>(),
                ).unwrap())],
                outputs = [(@mapped(axis = 0), Array::matrix(2, 2, vec![18.0, 26.0, 34.0, 42.0]).unwrap())],
            }],
        );

        // A per-item axis at the mapped axis position names the per-item axis rather than the mapped one, so it
        // shifts past the mapped axis instead of reducing it.
        check_operation_batching!(
            @exact,
            operation = ReduceOperation::new(vec![0, 1], ReductionKind::Sum),
            axis_size = 3,
            cases = [{
                inputs = [(@mapped(axis = 1), Array::from_elements::<f64>(
                    ArrayType::new_static(DataType::F64, [2, 3, 2]),
                    &(0..12).map(|index| index as f64).collect::<Vec<_>>(),
                ).unwrap())],
                outputs = [(@mapped(axis = 0), Array::vector(vec![14.0, 22.0, 30.0]).unwrap())],
            }],
        );
    }

    #[test]
    fn test_reduce_differentiation() {
        // The additive reductions apply themselves to the tangent, while extrema route it through the selected element.
        for (kind, primal_output, tangent_output) in [
            (ReductionKind::Sum, 6.0, 12.0),
            (ReductionKind::Mean, 2.0, 4.0),
            (ReductionKind::Max, 3.0, 4.0),
            (ReductionKind::Min, 1.0, 2.0),
        ] {
            check_operation_differentiation!(
                @approx(step = 1e-6, epsilon = 1e-6),
                operation = ReduceOperation::new(vec![0], kind),
                cases = [{
                    primals = [Array::vector(vec![1.0f64, 3.0, 2.0]).unwrap()],
                    tangents = [Array::vector(vec![2.0f64, 4.0, 6.0]).unwrap()],
                    primal_outputs = [Array::scalar(primal_output).unwrap()],
                    tangent_outputs = [Array::scalar(tangent_output).unwrap()],
                }],
            );
        }
    }

    #[test]
    fn test_reduce_differentiation_product() {
        check_operation_differentiation!(
            @approx(step = 1e-6, epsilon = 1e-6),
            operation = ReduceOperation::new(vec![0], ReductionKind::Product),
            cases = [{
                primals = [Array::vector(vec![1.0f64, 3.0, 2.0]).unwrap()],
                tangents = [Array::vector(vec![2.0f64, 4.0, 6.0]).unwrap()],
                primal_outputs = [Array::scalar(6.0f64).unwrap()],
                tangent_outputs = [Array::scalar(38.0f64).unwrap()],
            }, {
                primals = [Array::vector(vec![0.0f64, 3.0, 2.0]).unwrap()],
                tangents = [Array::vector(vec![2.0f64, 4.0, 6.0]).unwrap()],
                primal_outputs = [Array::scalar(0.0f64).unwrap()],
                tangent_outputs = [Array::scalar(12.0f64).unwrap()],
            }, {
                primals = [Array::vector(vec![0.0f64, 0.0, 2.0]).unwrap()],
                tangents = [Array::vector(vec![2.0f64, 4.0, 6.0]).unwrap()],
                primal_outputs = [Array::scalar(0.0f64).unwrap()],
                tangent_outputs = [Array::scalar(0.0f64).unwrap()],
            }],
        );

        // The empty product is constant, so its tangent is zero even for an explicitly materialized empty seed.
        let input = Array::vector(Vec::<f64>::new()).unwrap();
        let (output, tangent) = differentiate_at(input.clone()).jvp(input, |input| input.reduce_product(&[0])).unwrap();
        assert_eq!(output.elements::<f64>(), Ok(vec![1.0]));
        assert_eq!(tangent.elements::<f64>(), Ok(vec![0.0]));

        // Zero factors do not erase the mixed second derivative of the underlying polynomial.
        let input = Array::vector(vec![0.0f64, 0.0, 2.0]).unwrap();
        let hessian = differentiate_at(input).hessian(|input| input.reduce_product(&[0])).unwrap();
        assert_eq!(
            hessian.iter_blocks().next().unwrap().value().elements::<f64>(),
            Ok(vec![0.0, 2.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        );

        // Reducing several axes preserves the remaining axes and applies the product rule across every factor.
        let input = Array::from_elements(
            ArrayType::new_static(DataType::F64, [2, 2, 2]),
            &[1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        )
        .unwrap();
        let (_, gradient) = differentiate_at(input)
            .value_and_gradient(|input| input.reduce_product(&[0, 2])?.reduce_sum(&[0], None))
            .unwrap();
        assert_eq!(gradient.elements::<f64>(), Ok(vec![60.0, 30.0, 224.0, 168.0, 12.0, 10.0, 96.0, 84.0]));
    }

    #[test]
    fn test_reduce_differentiation_product_sharding() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::new(mesh, vec![ShardingDimension::sharded(["x"])]).unwrap();
        let input_type = ArrayType::new_static(DataType::F64, [4]).with_sharding(sharding).unwrap();
        let input = Array::from_elements(input_type.clone(), &[1.0f64, 2.0, 3.0, 4.0]).unwrap();
        let (output, gradient) =
            differentiate_at(input).value_and_gradient(|input| input.reduce_product(&[0])).unwrap();
        assert_eq!(output.elements::<f64>(), Ok(vec![24.0]));
        assert_eq!(gradient.r#type().as_ref(), &input_type);
        assert_eq!(gradient.elements::<f64>(), Ok(vec![24.0, 12.0, 8.0, 6.0]));
    }

    #[test]
    fn test_reduce_differentiation_product_dynamic_shape() {
        let extent = DimensionVariable::new("items", DimensionBounds::new(1, Some(9)).unwrap());
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(extent)]));
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(input_type.into());
        let output = builder
            .add_instruction(
                ArrayIrOperation::Array(ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Product))),
                Vec::new(),
                vec![input],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();

        // The product rule constructs a finite slicing tree, so a live derivative needs known input extents.
        assert!(matches!(program.linearize(),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "differentiating `reduce` with kind `product` requires a static input shape",
        ));
    }

    #[test]
    fn test_reduce_differentiation_ties() {
        for kind in [ReductionKind::Max, ReductionKind::Min] {
            let input = Array::vector(vec![1.0, 1.0]).unwrap();
            let (primal, tangent) = differentiate_at(input.clone())
                .jvp(Array::vector(vec![1.0, 3.0]).unwrap(), |input| input.reduce(&[0], kind))
                .unwrap();
            assert_eq!(primal.elements::<f64>(), Ok(vec![1.0]));
            assert_eq!(tangent.elements::<f64>(), Ok(vec![2.0]));

            let (primal, gradient) =
                differentiate_at(input).value_and_gradient(|input| input.reduce(&[0], kind)).unwrap();
            assert_eq!(primal.elements::<f64>(), Ok(vec![1.0]));
            assert_eq!(gradient.elements::<f64>(), Ok(vec![0.5, 0.5]));
        }
    }

    #[test]
    fn test_reduce_differentiation_boolean_reductions() {
        // Boolean reductions have no derivative, so their JVP rule rejects a live input tangent.
        for kind in [ReductionKind::Any, ReductionKind::All] {
            assert!(matches!(
                ReduceOperation::new(vec![0], kind).jvp(
                    &DifferentiationContext::fused(EagerContext::<Array, ArrayOperation<Array>>::new()),
                    &EmptyRegionDriver,
                    &[DifferentiationDual::new(
                        Array::vector(vec![true, false]).unwrap(),
                        Array::new(ArrayType::new_static(DataType::Zero, [2]), Vec::new()).unwrap(),
                    )
                    .unwrap()],
                ),
                Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                    if message == format!("`reduce` with kind `{kind}` is not differentiable"),
            ));
        }
    }

    #[test]
    fn test_reduce_differentiation_log_sum_exp() {
        // The tangent is the softmax-weighted sum of the input tangents over the reduced axes, which is also the
        // complex derivative for complex inputs.
        let primals = [1.0f64, 2.0, 3.0];
        let tangents = [0.5f64, -1.5, 2.0];
        let output = ((1.0f64 - 3.0).exp() + (2.0f64 - 3.0).exp() + 1.0).ln() + 3.0;
        let tangent = primals
            .iter()
            .zip(tangents.iter())
            .map(|(primal, tangent)| (primal - output).exp() * tangent)
            .sum::<f64>();
        let complex_primals = [ComplexNumber::new(0.5f64, 0.25), ComplexNumber::new(-0.3, 1.0)];
        let complex_tangents = [ComplexNumber::new(1.0f64, 0.0), ComplexNumber::new(0.0, 1.0)];
        let complex_output = complex_primals.iter().map(|primal| primal.exp()).sum::<ComplexNumber<f64>>().ln();
        let complex_tangent = complex_primals
            .iter()
            .zip(complex_tangents.iter())
            .map(|(primal, tangent)| (primal - complex_output).exp() * tangent)
            .sum::<ComplexNumber<f64>>();
        check_operation_differentiation!(
            @approx(step = 1e-6, epsilon = 1e-6),
            operation = ReduceOperation::new(vec![0], ReductionKind::LogSumExp),
            cases = [{
                primals = [Array::vector(primals.to_vec()).unwrap()],
                tangents = [Array::vector(tangents.to_vec()).unwrap()],
                primal_outputs = [Array::scalar(output).unwrap()],
                tangent_outputs = [Array::scalar(tangent).unwrap()],
                jvp = indoc! {"
                    lambda %0:f64[3], %1:f64[3] .
                    let %2:f64[] = reduce [kind=log_sum_exp, axes=[0]] %0
                        %3:f64[] = reduce [kind=max, axes=[0]] %0
                        %4:f64[] = zero [type=f64[]]
                        %5:f64[] = sub %3 %3
                        %6:bool[] = compare [direction=Equal] %5 %4
                        %7:f64[] = select %6 %3 %4
                        %8:f64[3] = broadcast [output_type=f64[3], output_axes=[]] %7
                        %9:f64[3] = sub %0 %8
                        %10:f64[3] = exp %9
                        %11:f64[] = reduce [kind=sum, axes=[0]] %10
                        %12:f64[3] = broadcast [output_type=f64[3], output_axes=[]] %11
                        %13:f64[3] = div %10 %12
                        %14:f64[3] = mul %13 %1
                        %15:f64[] = reduce [kind=sum, axes=[0]] %14
                    in (%2, %15)
                "},
            }, {
                primals = [Array::vector(complex_primals.to_vec()).unwrap()],
                tangents = [Array::vector(complex_tangents.to_vec()).unwrap()],
                primal_outputs = [Array::scalar(complex_output).unwrap()],
                tangent_outputs = [Array::scalar(complex_tangent).unwrap()],
            }],
        );
    }

    #[test]
    fn test_reduce_differentiation_log_sum_exp_large_offset() {
        // Rounding the primal erases log(2), but must not erase the normalization of the derivative weights.
        let (primal, tangent) = differentiate_at(Array::vector(vec![1e20f64, 1e20]).unwrap())
            .jvp(Array::vector(vec![1.0f64, 1.0]).unwrap(), |input| input.reduce_log_sum_exp(&[0]))
            .unwrap();
        assert_eq!(primal.elements::<f64>(), Ok(vec![1e20]));
        assert_eq!(tangent.elements::<f64>(), Ok(vec![1.0]));
    }

    #[test]
    fn test_reduce_differentiation_log_sum_exp_large_imaginary_component() {
        // A real-only shift preserves both phases, even when subtracting the larger imaginary component would erase
        // the smaller one. The derivative weights can be computed directly from the safely shifted exponentials.
        let first = ComplexNumber::new(1000f64, 1e16);
        let second = ComplexNumber::new(999f64, 1.0);
        let shift = ComplexNumber::new(1000f64, 0.0);
        let first_exponential = (first - shift).exp();
        let second_exponential = (second - shift).exp();
        let expected = first_exponential / (first_exponential + second_exponential);
        let (_, tangent) = differentiate_at(Array::vector(vec![first, second]).unwrap())
            .jvp(Array::vector(vec![ComplexNumber::new(1f64, 0.0), ComplexNumber::new(0f64, 0.0)]).unwrap(), |input| {
                input.reduce_log_sum_exp(&[0])
            })
            .unwrap();
        let actual = tangent.elements::<ComplexNumber<f64>>().unwrap()[0];
        assert!((actual - expected).norm() < 1e-12);
    }

    #[test]
    fn test_reduce_differentiation_log_sum_exp_narrow_floating_point() {
        // The normalization count exceeds the largest finite half value; the derivative must still sum to one.
        let (_, tangent) = differentiate_at(Array::vector(vec![f16::ZERO; 65_536]).unwrap())
            .jvp(Array::vector(vec![f16::ONE; 65_536]).unwrap(), |input| input.reduce_log_sum_exp(&[0]))
            .unwrap();
        assert_eq!(tangent.elements::<f16>(), Ok(vec![f16::ONE]));
    }

    #[test]
    fn test_reduce_differentiation_log_sum_exp_infinity() {
        // An infinite maximum cannot shift the exponentials, so the infinite input retains its undefined (i.e., NaN)
        // derivative while the finite input next to it keeps its zero weight.
        let (_, pullback) = differentiate_at(Array::vector(vec![f64::INFINITY, 0.0]).unwrap())
            .vjp(|input| input.reduce_log_sum_exp(&[0]))
            .unwrap();
        let elements = pullback.apply_materialized(Array::scalar(1.0f64).unwrap()).unwrap().elements::<f64>().unwrap();
        assert!(elements[0].is_nan());
        assert_eq!(elements[1], 0.0);
    }

    #[test]
    fn test_reduce_differentiation_dynamic_reduced_axis() {
        let batch = DimensionVariable::new("batch", DimensionBounds::new(1, Some(9)).unwrap());
        let input_type =
            ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(batch), Dimension::Static(2)]));

        // Each pullback is traced once and replayed at different concrete extents; extrema also retain their masks.
        for kind in [ReductionKind::Sum, ReductionKind::Mean, ReductionKind::Max, ReductionKind::Min] {
            for (axes, cotangent) in
                [(vec![0], Array::vector(vec![1.0, 2.0]).unwrap()), (vec![0, 1], Array::scalar(3.0).unwrap())]
            {
                let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
                let input = builder.add_input(input_type.clone().into());
                let output = builder
                    .add_instruction(
                        ArrayIrOperation::Array(ArrayOperation::Reduce(ReduceOperation::new(axes.clone(), kind))),
                        Vec::new(),
                        vec![input],
                        None,
                    )
                    .unwrap()[0];
                let program = builder
                    .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                        vec![output],
                        vec![Placeholder],
                        vec![Placeholder],
                    )
                    .unwrap();
                let linearization = program.linearize().unwrap();
                let pullback = linearization.pullback().unwrap().into_program();

                for rows in [4usize, 2] {
                    let values = (0..rows * 2).map(|index| index as f64).collect::<Vec<_>>();
                    let mut primal_outputs = linearization
                        .primal()
                        .interpret(vec![ArrayIrValue::Array(Array::matrix(rows, 2, values).unwrap())])
                        .unwrap();
                    let residuals = primal_outputs.split_off(1);
                    let mut pullback_inputs = vec![ArrayIrValue::Array(cotangent.clone())];
                    pullback_inputs.extend(residuals);

                    // The input increases in row-major order, so the extrema of each reduced slice are its first
                    // (minimum) and last (maximum) elements. Reducing one axis seeds each column with its own
                    // cotangent, while reducing both axes seeds every element with the single scalar cotangent.
                    let cotangent_values = cotangent.elements::<f64>().unwrap();
                    let expected = (0..rows * 2)
                        .map(|index| {
                            let (row, column) = (index / 2, index % 2);
                            let seed = cotangent_values[if axes.len() == 1 { column } else { 0 }];
                            match (kind, axes.len()) {
                                (ReductionKind::Sum, _) => seed,
                                (ReductionKind::Mean, 1) => seed / rows as f64,
                                (ReductionKind::Mean, _) => seed / (rows * 2) as f64,
                                (ReductionKind::Max, 1) if row == rows - 1 => seed,
                                (ReductionKind::Max, _) if index == rows * 2 - 1 => seed,
                                (ReductionKind::Min, 1) if row == 0 => seed,
                                (ReductionKind::Min, _) if index == 0 => seed,
                                _ => 0.0,
                            }
                        })
                        .collect::<Vec<_>>();
                    assert_eq!(
                        pullback.interpret(pullback_inputs),
                        Ok(vec![ArrayIrValue::Array(Array::matrix(rows, 2, expected).unwrap())]),
                    );
                }
            }
        }
    }

    #[test]
    fn test_reduce_differentiation_dynamic_linearization() {
        let extent = DimensionVariable::new("extent", DimensionBounds::new(0, Some(6)).unwrap());
        let input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(extent)]));
        for (kind, expected_primal, expected_tangent) in
            [(ReductionKind::Sum, 6.0, 15.0), (ReductionKind::Mean, 2.0, 5.0)]
        {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let input = builder.add_input(input_type.clone().into());
            let output = builder
                .add_instruction(
                    ArrayIrOperation::Array(ArrayOperation::Reduce(ReduceOperation::new(vec![0], kind))),
                    Vec::new(),
                    vec![input],
                    None,
                )
                .unwrap()[0];
            let program = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![output],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap();
            let linearization = program.linearize().unwrap();

            assert_eq!(linearization.residual_count(), 1);
            assert_eq!(
                program.to_string(),
                format!(
                    indoc! {"
                        lambda %0:f64[extent] .
                        let %1:f64[] = reduce [kind={kind}, axes=[0]] %0
                        in (%1)
                    "},
                    kind = kind.name(),
                )
                .trim_end(),
            );
            assert_eq!(
                linearization.primal().to_string(),
                format!(
                    indoc! {"
                        lambda %0:f64[extent] .
                        let %1:f64[] = reduce [kind={kind}, axes=[0]] %0
                            %2:dimension<extent ∈ [0, 6)> = dimension_size [axis=0] %0
                        in (%1, %2)
                    "},
                    kind = kind.name(),
                )
                .trim_end(),
            );
            assert_eq!(
                linearization.tangent().to_string(),
                (match kind {
                    ReductionKind::Sum => indoc! {"
                        lambda %0:f64[extent], %1:dimension<extent ∈ [0, 6)> .
                        let %2:f64[] = linear_call [residual_count=1] %1 %0 [
                            forward={
                                lambda %0:dimension<extent ∈ [0, 6)>, %1:f64[extent] .
                                let %2:f64[] = reduce [kind=sum, axes=[0]] %1
                                in (%2)
                            },
                            transpose={
                                lambda %0:dimension<extent ∈ [0, 6)>, %1:f64[] .
                                let %2:f64[extent] = broadcast [output_axes=[]] %1 %0
                                in (%2)
                            },
                        ]
                        in (%2)
                    "},
                    ReductionKind::Mean => indoc! {"
                        lambda %0:f64[extent], %1:dimension<extent ∈ [0, 6)> .
                        let %2:f64[] = linear_call [residual_count=1] %1 %0 [
                            forward={
                                lambda %0:dimension<extent ∈ [0, 6)>, %1:f64[extent] .
                                let %2:f64[] = reduce [kind=mean, axes=[0]] %1
                                in (%2)
                            },
                            transpose={
                                lambda %0:dimension<extent ∈ [0, 6)>, %1:f64[] .
                                let %2:f64[extent] = broadcast [output_axes=[]] %1 %0
                                    %3:i64[] = dimension_to_scalar %0
                                    %4:f64[] = convert_element_type [data_type=f64] %3
                                    %5:f64[extent] = div %2 %4
                                in (%5)
                            },
                        ]
                        in (%2)
                    "},
                    _ => unreachable!(),
                })
                .trim_end(),
            );
            let mut primal_outputs = linearization
                .primal()
                .interpret(vec![ArrayIrValue::Array(Array::vector(vec![1.0f64, 2.0, 3.0]).unwrap())])
                .unwrap();
            assert_eq!(primal_outputs[0], ArrayIrValue::Array(Array::scalar(expected_primal).unwrap()));
            let residuals = primal_outputs.split_off(1);
            let mut tangent_inputs = vec![ArrayIrValue::Array(Array::vector(vec![4.0f64, 5.0, 6.0]).unwrap())];
            tangent_inputs.extend(residuals);
            assert_eq!(
                linearization.tangent().interpret(tangent_inputs),
                Ok(vec![ArrayIrValue::Array(Array::scalar(expected_tangent).unwrap())]),
            );

            // The same symbolic sum also admits an empty runtime axis.
            if kind == ReductionKind::Sum {
                assert_eq!(
                    linearization.pullback().unwrap().program().to_string(),
                    indoc! {"
                        lambda %0:f64[], %1:dimension<extent ∈ [0, 6)> .
                        let %2:f64[extent] = linear_call [residual_count=1] %1 %0 [
                            forward={
                                lambda %0:dimension<extent ∈ [0, 6)>, %1:f64[] .
                                let %2:f64[extent] = broadcast [output_axes=[]] %1 %0
                                in (%2)
                            },
                            transpose={
                                lambda %0:dimension<extent ∈ [0, 6)>, %1:f64[extent] .
                                let %2:f64[] = reduce [kind=sum, axes=[0]] %1
                                in (%2)
                            },
                        ]
                        in (%2)
                    "}
                    .trim_end(),
                );
                let mut primal_outputs = linearization
                    .primal()
                    .interpret(vec![ArrayIrValue::Array(Array::vector(Vec::<f64>::new()).unwrap())])
                    .unwrap();
                assert_eq!(primal_outputs[0], ArrayIrValue::Array(Array::scalar(0.0f64).unwrap()));
                let residuals = primal_outputs.split_off(1);
                let mut tangent_inputs = vec![ArrayIrValue::Array(Array::vector(Vec::<f64>::new()).unwrap())];
                tangent_inputs.extend(residuals.clone());
                assert_eq!(
                    linearization.tangent().interpret(tangent_inputs),
                    Ok(vec![ArrayIrValue::Array(Array::scalar(0.0f64).unwrap())]),
                );
                let mut pullback_inputs = vec![ArrayIrValue::Array(Array::scalar(3.0f64).unwrap())];
                pullback_inputs.extend(residuals);
                assert_eq!(
                    linearization.pullback().unwrap().program().interpret(pullback_inputs),
                    Ok(vec![ArrayIrValue::Array(Array::vector(Vec::<f64>::new()).unwrap())]),
                );
            }
        }
    }

    #[test]
    fn test_reduce_differentiation_dynamic_ties() {
        for (kind, values, expected_primal, expected_tangent, expected_cotangent) in [
            (ReductionKind::Max, vec![1.0, 5.0, 5.0, 2.0], 5.0, 25.0, vec![0.0, 4.0, 4.0, 0.0]),
            (ReductionKind::Min, vec![1.0, 1.0, 5.0, 2.0], 1.0, 15.0, vec![4.0, 4.0, 0.0, 0.0]),
        ] {
            let extent = DimensionVariable::new("extent", DimensionBounds::new(1, Some(6)).unwrap());
            let input_type = ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(extent)]));
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
            let input = builder.add_input(input_type.into());
            let output = builder
                .add_instruction(
                    ArrayIrOperation::Array(ArrayOperation::Reduce(ReduceOperation::new(vec![0], kind))),
                    Vec::new(),
                    vec![input],
                    None,
                )
                .unwrap()[0];
            let program = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    vec![output],
                    vec![Placeholder],
                    vec![Placeholder],
                )
                .unwrap();
            let linearization = program.linearize().unwrap();

            assert_eq!(
                program.to_string(),
                format!(
                    indoc! {"
                        lambda %0:f64[extent] .
                        let %1:f64[] = reduce [kind={kind}, axes=[0]] %0
                        in (%1)
                    "},
                    kind = kind.name(),
                )
                .trim_end(),
            );
            assert_eq!(
                linearization.primal().to_string(),
                format!(
                    indoc! {"
                        lambda %0:f64[extent] .
                        let %1:f64[] = reduce [kind={kind}, axes=[0]] %0
                            %2:dimension<extent ∈ [1, 6)> = dimension_size [axis=0] %0
                            %3:f64[extent] = broadcast [output_axes=[]] %1 %2
                            %4:bool[extent] = compare [direction=Equal] %0 %3
                            %5:f64[extent] = convert_element_type [data_type=f64] %4
                            %6:f64[] = reduce [kind=sum, axes=[0]] %5
                        in (%1, %2, %5, %6)
                    "},
                    kind = kind.name(),
                )
                .trim_end(),
            );
            assert_eq!(
                linearization.tangent().to_string(),
                indoc! {"
                    lambda %0:f64[extent], %1:dimension<extent ∈ [1, 6)>, %2:f64[extent], %3:f64[] .
                    let %4:f64[] = linear_call [residual_count=3] %1 %2 %3 %0 [
                        forward={
                            lambda %0:dimension<extent ∈ [1, 6)>, %1:f64[extent], %2:f64[], %3:f64[extent] .
                            let %4:f64[extent] = mul %1 %3
                                %5:f64[] = reduce [kind=sum, axes=[0]] %4
                                %6:f64[] = div %5 %2
                            in (%6)
                        },
                        transpose={
                            lambda %0:dimension<extent ∈ [1, 6)>, %1:f64[extent], %2:f64[], %3:f64[] .
                            let %4:f64[] = div %3 %2
                                %5:f64[extent] = broadcast [output_axes=[]] %4 %0
                                %6:f64[extent] = mul %1 %5
                            in (%6)
                        },
                    ]
                    in (%4)
                "}
                .trim_end(),
            );
            assert_eq!(
                linearization.pullback().unwrap().program().to_string(),
                indoc! {"
                    lambda %0:f64[], %1:dimension<extent ∈ [1, 6)>, %2:f64[extent], %3:f64[] .
                    let %4:f64[extent] = linear_call [residual_count=3] %1 %2 %3 %0 [
                        forward={
                            lambda %0:dimension<extent ∈ [1, 6)>, %1:f64[extent], %2:f64[], %3:f64[] .
                            let %4:f64[] = div %3 %2
                                %5:f64[extent] = broadcast [output_axes=[]] %4 %0
                                %6:f64[extent] = mul %1 %5
                            in (%6)
                        },
                        transpose={
                            lambda %0:dimension<extent ∈ [1, 6)>, %1:f64[extent], %2:f64[], %3:f64[extent] .
                            let %4:f64[extent] = mul %1 %3
                                %5:f64[] = reduce [kind=sum, axes=[0]] %4
                                %6:f64[] = div %5 %2
                            in (%6)
                        },
                    ]
                    in (%4)
                "}
                .trim_end(),
            );

            // Extrema retain the runtime extent, the extremum mask, and the tie count by which the tangent is divided.
            assert_eq!(linearization.residual_count(), 3);
            let mut primal_outputs =
                linearization.primal().interpret(vec![ArrayIrValue::Array(Array::vector(values).unwrap())]).unwrap();
            assert_eq!(primal_outputs[0], ArrayIrValue::Array(Array::scalar(expected_primal).unwrap()));
            let residuals = primal_outputs.split_off(1);
            let mut tangent_inputs = vec![ArrayIrValue::Array(Array::vector(vec![10.0f64, 20.0, 30.0, 40.0]).unwrap())];
            tangent_inputs.extend(residuals.clone());
            assert_eq!(
                linearization.tangent().interpret(tangent_inputs),
                Ok(vec![ArrayIrValue::Array(Array::scalar(expected_tangent).unwrap())]),
            );
            let mut pullback_inputs = vec![ArrayIrValue::Array(Array::scalar(8.0f64).unwrap())];
            pullback_inputs.extend(residuals);
            assert_eq!(
                linearization.pullback().unwrap().program().interpret(pullback_inputs),
                Ok(vec![ArrayIrValue::Array(Array::vector(expected_cotangent).unwrap())]),
            );
        }
    }

    #[test]
    fn test_reduce_differentiation_dynamic_reduced_axis_sharding() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding =
            Sharding::new(mesh, vec![ShardingDimension::replicated(), ShardingDimension::sharded(["x"])]).unwrap();
        let batch = DimensionVariable::new("batch", DimensionBounds::new(1, Some(9)).unwrap());
        let input_type =
            ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(batch), Dimension::Static(4)]))
                .with_sharding(sharding)
                .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(input_type.into());
        let output = builder
            .add_instruction(
                ArrayIrOperation::Array(ArrayOperation::Reduce(ReduceOperation::new(vec![1], ReductionKind::Max))),
                Vec::new(),
                vec![input],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();

        // The extremum mask compares the input against the reduced output broadcast back to the runtime input shape.
        // That broadcast requests the input sharding, just like the static rule's broadcast to the input type, instead
        // of replicating the sharded reduced axis, so that the comparison inputs are identically distributed.
        let linearization = program.linearize().unwrap();
        assert_eq!(
            linearization.primal().to_string(),
            indoc! {"
                lambda %0:f64[batch, 4][sharding={mesh<['x'=2:explicit]>, [{}, {'x'}]}] .
                let %1:f64[batch][sharding={mesh<['x'=2:explicit]>, [{}]}] = reduce [kind=max, axes=[1]] %0
                    %2:dimension<batch ∈ [1, 9)> = dimension_size [axis=0] %0
                    %3:dimension<4> = constant [value=4]
                    %4:f64[batch, 4][sharding={mesh<['x'=2:explicit]>, [{}, {'x'}]}] = broadcast [\
                        output_axes=[0], \
                        output_sharding={mesh<['x'=2:explicit]>, [{}, {'x'}]}\
                    ] %1 %2 %3
                    %5:bool[batch, 4][sharding={mesh<['x'=2:explicit]>, [{}, {'x'}]}] = compare [direction=Equal] %0 %4
                    %6:f64[batch, 4][sharding={mesh<['x'=2:explicit]>, [{}, {'x'}]}] = convert_element_type [\
                        data_type=f64\
                    ] %5
                    %7:f64[batch][sharding={mesh<['x'=2:explicit]>, [{}]}] = reduce [kind=sum, axes=[1]] %6
                in (%1, %2, %6, %7)"
            },
        );
    }

    #[test]
    fn test_reduce_differentiation_dynamic_reduced_axis_manual_variation() {
        // Inside a manual region, the runtime element count that scales a mean cotangent takes the cotangent's manual
        // variation, so that the division inputs match.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let batch = DimensionVariable::new("batch", DimensionBounds::new(1, Some(9)).unwrap());
        let input_type =
            ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(batch), Dimension::Static(2)]))
                .with_sharding(Sharding::replicated(mesh, 2).with_varying_manual_axes(["x"]).unwrap())
                .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let input = builder.add_input(input_type.into());
        let output = builder
            .add_instruction(
                ArrayIrOperation::Array(ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Mean))),
                Vec::new(),
                vec![input],
                None,
            )
            .unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![output],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let linearization = program.linearize().unwrap();
        assert_eq!(
            linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f64[batch, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}], \
                    %1:dimension<batch ∈ [1, 9)> .
                let %2:f64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = linear_call \
                    [residual_count=1] %1 %0 [
                    forward={
                        lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[batch, 2][sharding={mesh<['x'=2:manual]>, [{}, \
                            {}], varying_manual={'x'}}] .
                        let %2:f64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = reduce \
                            [kind=mean, axes=[0]] %1
                        in (%2)
                    },
                    transpose={
                        lambda %0:dimension<batch ∈ [1, 9)>, %1:f64[2][sharding={mesh<['x'=2:manual]>, [{}], \
                            varying_manual={'x'}}] .
                        let %2:dimension<2> = constant [value=2]
                            %3:f64[batch, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = \
                                broadcast [
                                output_axes=[1],
                                output_sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}},
                            ] %1 %0 %2
                            %4:i64[] = dimension_to_scalar %0
                            %5:f64[] = convert_element_type [data_type=f64] %4
                            %6:f64[][sharding={mesh<['x'=2:manual]>, []}] = broadcast \
                                [output_type=f64[][sharding={mesh<['x'=2:manual]>, []}], output_axes=[]] %5
                            %7:f64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = parallel_vary \
                                [axis_name=\"x\"] %6
                            %8:f64[batch, 2][sharding={mesh<['x'=2:manual]>, [{}, {}], varying_manual={'x'}}] = div \
                                %3 %7
                        in (%8)
                    },
                ]
                in (%2)"
            },
        );
    }

    #[test]
    fn test_reduce_differentiation_output_sharding() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let input_type = ArrayType::new_static(DataType::F64, [2, 3])
            .with_sharding(
                Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])
                    .unwrap(),
            )
            .unwrap();
        let unreduced = Sharding::new(mesh, vec![ShardingDimension::replicated()])
            .unwrap()
            .with_unreduced_axes(["x"])
            .unwrap();

        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let input = context.input(input_type);
        let output = input.reduce_sum(&[0], Some(unreduced)).unwrap();
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<Array>, Vec<Array>>(vec![output.atom_id().unwrap()], vec![Placeholder], vec![Placeholder])
            .unwrap();

        // Linearization must preserve the requested sharding on both applications of the linear reduction: the
        // primal reduction and the same reduction applied to the tangent. Otherwise, differentiation silently turns
        // a requested per-shard partial sum into the default reduced output.
        let linearization = program.linearize().unwrap();
        assert_eq!(
            linearization.primal().to_string(),
            indoc! {"
                lambda %0:f64[2, 3][sharding={mesh<['x'=2:explicit]>, [{'x'}, {}]}] .
                let %1:f64[3][sharding={mesh<['x'=2:explicit]>, [{}], unreduced={'x'}}] = reduce [
                    kind=sum,
                    axes=[0],
                    output_sharding={mesh<['x'=2:explicit]>, [{}], unreduced={'x'}},
                ] %0
                in (%1)"
            },
        );
        assert_eq!(
            linearization.tangent().to_string(),
            indoc! {"
                lambda %0:f64[2, 3][sharding={mesh<['x'=2:explicit]>, [{'x'}, {}]}] .
                let %1:f64[3][sharding={mesh<['x'=2:explicit]>, [{}], unreduced={'x'}}] = reduce [
                    kind=sum,
                    axes=[0],
                    output_sharding={mesh<['x'=2:explicit]>, [{}], unreduced={'x'}},
                ] %0
                in (%1)"
            },
        );
    }

    #[test]
    fn test_reduce_transposition() {
        check_operation_transposition!(
            @exact,
            operation = ReduceOperation::new(vec![0], ReductionKind::Sum),
            cases = [{
                inputs = [(@linear(type = ArrayType::new_static(DataType::F64, [4])))],
                output_cotangents = [Array::scalar(2.0).unwrap()],
                input_cotangents = [Array::vector(vec![2.0; 4]).unwrap()],
            }],
        );
    }

    #[test]
    fn test_reduce_transposition_dynamic_reduced_axis() {
        let batch = DimensionVariable::new("batch", DimensionBounds::new(1, Some(9)).unwrap());
        let input_type =
            ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(batch), Dimension::Static(2)]));

        // Direct transposition observes no primal value, so the reduced axis's runtime extent is unavailable and the
        // replication cannot be staged. Both additive kinds report that instead of failing inside broadcast inference.
        for kind in [ReductionKind::Sum, ReductionKind::Mean] {
            let context = TracingContext::<Array, ArrayOperation<Array>>::new();
            let output_cotangent = {
                let atom = context
                    .builder()
                    .borrow_mut()
                    .add_input(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(2)])));
                context.tracer(atom, None)
            };
            let inputs = [PartialValue::Unknown(input_type.clone())];
            let mut transposition = TranspositionContext::new(context.clone());
            let accumulators = transposition.cotangent_accumulators(&inputs, &[]).unwrap();
            assert!(matches!(
                ReduceOperation::new(vec![0], kind).transpose(
                    &mut transposition,
                    &EmptyRegionDriver,
                    &inputs,
                    &[MaybeZero::Value(output_cotangent)],
                    &accumulators,
                ),
                Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                    if message == format!(
                        "direct transposition of `reduce` with kind `{kind}` over reduced axis 0 of [batch, 2] needs \
                         the runtime extent of that axis, which only linearizing an array IR program (`ArrayIrType`) \
                         retains as a dimension residual",
                    ),
            ));
        }
    }

    #[test]
    fn test_reduce_transposition_mean() {
        check_operation_transposition!(
            @exact,
            operation = ReduceOperation::new(vec![0], ReductionKind::Mean),
            cases = [{
                inputs = [(@linear(type = ArrayType::new_static(DataType::F64, [4])))],
                output_cotangents = [Array::scalar(1.0).unwrap()],
                input_cotangents = [Array::vector(vec![0.25; 4]).unwrap()],
            }],
        );
    }

    #[test]
    fn test_reduce_transposition_mean_reduced_element_count() {
        // The divisor of a mean is the product of the reduced extents, which must fit in a `usize`.
        let input_shape = Shape::new(vec![Dimension::Static(usize::MAX), Dimension::Static(2)]);
        let input_type = ArrayType::new(DataType::F64, input_shape.clone());
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let output_cotangent = {
            let atom = context.builder().borrow_mut().add_input(ArrayType::scalar(DataType::F64));
            context.tracer(atom, None)
        };

        let inputs = [PartialValue::Unknown(input_type.clone())];
        let mut transposition = TranspositionContext::new(context.clone());
        let accumulators = transposition.cotangent_accumulators(&inputs, &[]).unwrap();
        assert!(matches!(
            ReduceOperation::new(vec![0, 1], ReductionKind::Mean).transpose(
                &mut transposition,
                &EmptyRegionDriver,
                &inputs,
                &[MaybeZero::Value(output_cotangent)],
                &accumulators,
            ),
            Err(DifferentiationError::Program(ProgramError::Type(TypeError::Invalid { message })))
                if message == format!(
                    "mean transpose reduced element count overflows `usize` for input shape `{input_shape}`",
                ),
        ));
    }

    #[test]
    fn test_reduce_transposition_mean_empty_reduction() {
        // A zero reduced extent makes the element count zero without multiplying the other extents, whose product would
        // otherwise overflow, and the cotangent keeps the (empty) input type.
        let input_type = ArrayType::new(
            DataType::F64,
            Shape::new(vec![Dimension::Static(usize::MAX), Dimension::Static(2), Dimension::Static(0)]),
        );
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let output_cotangent = {
            let atom = context.builder().borrow_mut().add_input(ArrayType::scalar(DataType::F64));
            context.tracer(atom, None)
        };

        let contributions = {
            let mut context = TranspositionContext::new(context.clone());
            let inputs = &[PartialValue::Unknown(input_type.clone())];
            let accumulators = context.cotangent_accumulators(inputs, &[]).unwrap();
            ReduceOperation::new(vec![0, 1, 2], ReductionKind::Mean)
                .transpose(
                    &mut context,
                    &EmptyRegionDriver,
                    inputs,
                    &[MaybeZero::Value(output_cotangent)],
                    &accumulators,
                )
                .unwrap();
            context.take_cotangents(&accumulators).unwrap()
        };
        assert_eq!(contributions.len(), 1);
        assert_eq!(contributions[0].r#type().as_ref(), &input_type);
    }

    #[test]
    fn test_reduce_transposition_non_linear_kinds() {
        // Only the additive reductions are linear. Every other kind is differentiated through the linear operations
        // staged by its JVP instead, and so direct transposition rejects it.
        for kind in [
            ReductionKind::Product,
            ReductionKind::LogSumExp,
            ReductionKind::Max,
            ReductionKind::Min,
            ReductionKind::Any,
            ReductionKind::All,
        ] {
            let context = TracingContext::<Array, ArrayOperation<Array>>::new();
            let output_cotangent = {
                let atom = context.builder().borrow_mut().add_input(ArrayType::scalar(DataType::F64));
                context.tracer(atom, None)
            };
            let inputs = [PartialValue::Unknown(ArrayType::new_static(DataType::F64, [3]))];
            let mut transposition = TranspositionContext::new(context.clone());
            let accumulators = transposition.cotangent_accumulators(&inputs, &[]).unwrap();
            assert!(matches!(
                ReduceOperation::new(vec![0], kind).transpose(
                    &mut transposition,
                    &EmptyRegionDriver,
                    &inputs,
                    &[MaybeZero::Value(output_cotangent)],
                    &accumulators,
                ),
                Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                    if message == format!("`reduce` with kind `{kind}` is not directly transposable"),
            ));
        }
    }

    #[test]
    fn test_reduce_reduce_empty_axes() {
        // Both the concrete and the context-carrying implementations validate the element data type even when no
        // axes are reduced.
        for (input, kind, message) in [
            (
                Array::vector(vec![true]).unwrap(),
                ReductionKind::Sum,
                "`reduce` with kind `sum` requires numeric inputs but got `bool`",
            ),
            (
                Array::vector(vec![1i32]).unwrap(),
                ReductionKind::Any,
                "`reduce` with kind `any` requires Boolean inputs but got `i32`",
            ),
            (
                Array::vector(vec![1i32, 2]).unwrap(),
                ReductionKind::LogSumExp,
                "`reduce` with kind `log_sum_exp` requires floating-point or complex inputs but got `i32`",
            ),
            (
                Array::new(ArrayType::new_static(DataType::Zero, [2]), Vec::new()).unwrap(),
                ReductionKind::LogSumExp,
                "`reduce` with kind `log_sum_exp` requires floating-point or complex inputs but got `zero`",
            ),
        ] {
            assert_eq!(input.reduce(&[], kind), Err(ProgramError::Type(TypeError::invalid(message))));
            let context = TracingContext::<Array, ArrayOperation<Array>>::new();
            let input = context.input(input.r#type().into_owned());
            assert_eq!(input.reduce(&[], kind), Err(ProgramError::Type(TypeError::invalid(message))));
        }
    }

    #[test]
    fn test_reduce_sum() {
        let input = Array::vector(vec![1.0f32, 4.0]).unwrap();
        assert_eq!(input.sum(&[0]), Array::scalar(5.0f32));

        let (loss, gradient) = differentiate_at(input)
            .value_and_gradient(|input| {
                let residuals = 3.0f32 - input;
                (&residuals * &residuals).sum(&[0])
            })
            .unwrap();
        assert_eq!(loss, Array::scalar(5.0f32).unwrap());
        assert_eq!(gradient, Array::vector(vec![-4.0f32, 2.0]).unwrap());
    }

    #[test]
    fn test_reduce_reduce_sum() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let input_type = ArrayType::new_static(DataType::F64, [2, 3])
            .with_sharding(
                Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])
                    .unwrap(),
            )
            .unwrap();
        let unreduced = Sharding::new(mesh, vec![ShardingDimension::replicated()])
            .unwrap()
            .with_unreduced_axes(["x"])
            .unwrap();

        // Without a requested sharding, `reduce_sum` is an ordinary sum reduction.
        let input = Array::from_elements::<f64>(input_type.clone(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(input.reduce_sum(&[0], None), input.reduce(&[0], ReductionKind::Sum));

        // A requested sharding is carried through the staged `ReduceOperation` into the built program.
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let output = context.input(input_type).reduce_sum(&[0], Some(unreduced)).unwrap();
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<Array>, Vec<Array>>(vec![output.atom_id().unwrap()], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f64[2, 3][sharding={mesh<['x'=2:explicit]>, [{'x'}, {}]}] .
                let %1:f64[3][sharding={mesh<['x'=2:explicit]>, [{}], unreduced={'x'}}] = reduce [
                    kind=sum,
                    axes=[0],
                    output_sharding={mesh<['x'=2:explicit]>, [{}], unreduced={'x'}},
                ] %0
                in (%1)"
            },
        );
    }

    #[test]
    fn test_reduce_reduce_sum_concrete_arrays() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let input_type = ArrayType::new_static(DataType::F64, [2, 3])
            .with_sharding(
                Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])
                    .unwrap(),
            )
            .unwrap();
        let input = Array::from_elements::<f64>(input_type, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let unreduced = Sharding::new(mesh.clone(), vec![ShardingDimension::replicated()])
            .unwrap()
            .with_unreduced_axes(["x"])
            .unwrap();

        // A valid request computes the same elements as an unsharded sum, because a concrete array lives on a single
        // device, while its output type records the requested sharding exactly like the output type of a staged sum.
        // An invalid request is rejected just like it is for staged sums.
        let output = input.reduce_sum(&[0], Some(unreduced.clone())).unwrap();
        assert_eq!(
            output.r#type().as_ref(),
            &ArrayType::new_static(DataType::F64, [3]).with_sharding(unreduced).unwrap()
        );
        assert_eq!(output.elements::<f64>(), Ok(vec![5.0, 7.0, 9.0]));
        assert_eq!(
            input.reduce_sum(&[0], Some(Sharding::replicated(mesh, 2))),
            Err(ProgramError::Type(TypeError::invalid(
                "`reduce` output sharding rank (2) does not match the output rank (1)",
            ))),
        );
    }

    #[test]
    fn test_reduce_product() {
        let matrix = Array::matrix(2, 3, vec![1f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(matrix.product(&[1]), Ok(Array::vector(vec![6f32, 120.0]).unwrap()));
        assert_eq!(matrix.reduce_product(&[1, 0]), Ok(Array::scalar(720f32).unwrap()));
        assert_eq!(matrix.reduce_product(&[]), Ok(matrix.clone()));
    }

    #[test]
    fn test_reduce_mean() {
        let matrix = Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(matrix.mean(&[1]), Ok(Array::vector(vec![2.0, 5.0]).unwrap()));
    }

    #[test]
    fn test_reduce_log_sum_exp() {
        let vector = Array::vector(vec![0.0, 0.0]).unwrap();
        assert_eq!(vector.log_sum_exp(&[0]), Ok(Array::scalar(std::f64::consts::LN_2).unwrap()));

        // Complex logarithmic sums still need an operation with no reduced axes: the principal logarithm wraps phase.
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        let output = context.input(ArrayType::new_static(DataType::C128, [2])).reduce_log_sum_exp(&[]).unwrap();
        let program = context
            .builder()
            .borrow()
            .clone()
            .build::<Vec<Array>, Vec<Array>>(vec![output.atom_id().unwrap()], vec![Placeholder], vec![Placeholder])
            .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:c128[2] .
                let %1:c128[2] = reduce [kind=log_sum_exp, axes=[]] %0
                in (%1)"
            },
        );
    }

    #[test]
    fn test_reduce_max() {
        let matrix = Array::matrix(2, 3, vec![1.0, 5.0, 3.0, 4.0, 2.0, 6.0]).unwrap();
        assert_eq!(matrix.max(&[0]), Ok(Array::vector(vec![4.0, 5.0, 6.0]).unwrap()));
    }

    #[test]
    fn test_reduce_min() {
        let matrix = Array::matrix(2, 3, vec![1.0, 5.0, 3.0, 4.0, 2.0, 6.0]).unwrap();
        assert_eq!(matrix.min(&[0]), Ok(Array::vector(vec![1.0, 2.0, 3.0]).unwrap()));
    }

    #[test]
    fn test_reduce_any() {
        let matrix = Array::matrix(2, 3, vec![false, true, false, false, false, false]).unwrap();
        assert_eq!(matrix.any(&[1]), Ok(Array::vector(vec![true, false]).unwrap()));
    }

    #[test]
    fn test_reduce_all() {
        let matrix = Array::matrix(2, 3, vec![true, true, true, true, false, true]).unwrap();
        assert_eq!(matrix.all(&[1]), Ok(Array::vector(vec![true, false]).unwrap()));
    }

    #[test]
    fn test_array_reduce() {
        let matrix = Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(matrix.reduce(&[1], ReductionKind::Sum).unwrap(), Array::vector(vec![6.0, 15.0]).unwrap());
        assert_eq!(matrix.reduce(&[1], ReductionKind::Mean).unwrap(), Array::vector(vec![2.0, 5.0]).unwrap());
        assert_eq!(
            matrix.reduce(&[0, 1], ReductionKind::Sum).unwrap(),
            Array::from_elements::<f64>(ArrayType::new_static(DataType::F64, []), &[21.0]).unwrap(),
        );
        assert_eq!(matrix.reduce(&[], ReductionKind::Sum).unwrap(), matrix);

        // Max and min use the data type's reduction identities and ordinary ordering.
        let integers = Array::vector(vec![3i32, -1, 2]).unwrap();
        assert_eq!(integers.reduce(&[0], ReductionKind::Max).unwrap().elements::<i32>(), Ok(vec![3]));
        assert_eq!(integers.reduce(&[0], ReductionKind::Min).unwrap().elements::<i32>(), Ok(vec![-1]));

        // Boolean inputs support disjunctions and conjunctions, and their extrema compute the same values.
        let booleans = Array::vector(vec![true, false, true]).unwrap();
        assert_eq!(booleans.reduce(&[0], ReductionKind::Any).unwrap().elements::<bool>(), Ok(vec![true]));
        assert_eq!(booleans.reduce(&[0], ReductionKind::All).unwrap().elements::<bool>(), Ok(vec![false]));
        assert_eq!(booleans.reduce(&[0], ReductionKind::Max).unwrap().elements::<bool>(), Ok(vec![true]));
        assert_eq!(booleans.reduce(&[0], ReductionKind::Min).unwrap().elements::<bool>(), Ok(vec![false]));
    }

    #[test]
    fn test_array_reduce_pairwise_sum() {
        // Each small term is half an ulp at one. A left fold loses all of them in the first row.
        let mut elements = vec![f32::EPSILON / 2.0; 130];
        elements[0] = 1.0;
        elements[129] = 1.0;
        let matrix = Array::matrix(2, 65, elements).unwrap();
        let sum = 1.0 + 32.0 * f32::EPSILON;
        assert_eq!(matrix.reduce_sum(&[1], None), Ok(Array::vector(vec![sum; 2]).unwrap()));
        assert_eq!(matrix.reduce_mean(&[1]), Ok(Array::vector(vec![sum / 65.0; 2]).unwrap()));

        // Interleaved slices in reversed storage still follow the logical axes, including unsorted reductions.
        let input = Array::from_elements(
            ArrayType::new_static(DataType::F32, [2, 2, 9])
                .with_layout(Layout::Strided(StridedLayout::new(vec![-72, 36, 4]))),
            &(1..=36).map(|value| value as f32).collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(input.reduce_sum(&[2, 0], None), Ok(Array::vector(vec![252f32, 414.0]).unwrap()));

        // Pairing the two large positive terms first overflows before the negative term cancels one of them.
        let mut elements = vec![0f32; 32];
        elements[..4].copy_from_slice(&[-f32::MAX, 0.0, f32::MAX, f32::MAX]);
        let finite = Array::vector(elements.clone()).unwrap();
        assert_eq!(finite.reduce_sum(&[0], None), Ok(Array::scalar(f32::MAX).unwrap()));

        elements[0] = f32::NEG_INFINITY;
        let infinite = Array::vector(elements.clone()).unwrap();
        assert_eq!(infinite.reduce_sum(&[0], None), Ok(Array::scalar(f32::NEG_INFINITY).unwrap()));
        elements[2] = f32::INFINITY;
        let opposite = Array::vector(elements).unwrap();
        assert!(opposite.reduce_sum(&[0], None).unwrap().elements::<f32>().unwrap()[0].is_nan());
    }

    #[test]
    fn test_array_reduce_product() {
        // Empty products use one, and integer products wrap in their declared element type.
        assert_eq!(Array::vector(Vec::<f32>::new()).unwrap().reduce_product(&[0]), Ok(Array::scalar(1f32).unwrap()));
        assert_eq!(Array::vector(vec![100i8, 3]).unwrap().reduce_product(&[0]), Ok(Array::scalar(44i8).unwrap()),);
        assert_eq!(
            Array::vector(vec![Complex::new(1f32, 2.0), Complex::new(3.0, -4.0)]).unwrap().reduce_product(&[0]),
            Ok(Array::scalar(Complex::new(11f32, 2.0)).unwrap()),
        );

        // Singleton complex products preserve infinities and signed zeros exactly, without multiplying by an
        // artificial identity. Each row is a separate reduction slice.
        let singletons = Array::matrix(
            3,
            1,
            vec![
                ComplexNumber::new(f64::INFINITY, 0.0),
                ComplexNumber::new(0.0, f64::INFINITY),
                ComplexNumber::new(-0.0, -0.0),
            ],
        )
        .unwrap();
        assert_eq!(singletons.reduce_product(&[1]).unwrap().storage_bytes(), singletons.storage_bytes());
        assert_eq!(
            Array::vector(vec![ComplexNumber::new(f64::INFINITY, 1.0), ComplexNumber::new(1.0, 1.0)])
                .unwrap()
                .reduce_product(&[0]),
            Ok(Array::scalar(ComplexNumber::new(f64::INFINITY, f64::INFINITY)).unwrap()),
        );

        // Widening avoids intermediate half-precision overflow before the final representable product.
        let input = Array::vector(vec![f16::from_f32(256.0), f16::from_f32(256.0), f16::from_f32(0.5)]).unwrap();
        assert_eq!(input.reduce_product(&[0]), Ok(Array::scalar(f16::from_f32(32768.0)).unwrap()));
        assert_eq!(Array::vector(vec![0f32, 3.0, 4.0]).unwrap().reduce_product(&[0]), Ok(Array::scalar(0f32).unwrap()));
        assert!(
            Array::vector(vec![0f32, f32::INFINITY])
                .unwrap()
                .reduce_product(&[0])
                .unwrap()
                .elements::<f32>()
                .unwrap()[0]
                .is_nan()
        );
    }

    #[test]
    fn test_array_reduce_layouts() {
        // Numeric and Boolean reductions traverse arbitrary layouts and produce the abstract rule's dense output.
        let r#type =
            ArrayType::new_static(DataType::U16, [2, 3]).with_layout(Layout::Strided(StridedLayout::new(vec![-8, 2])));
        let matrix = Array::from_elements(r#type, &[1u16, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(matrix.reduce(&[1], ReductionKind::Sum).unwrap().elements::<u16>(), Ok(vec![6, 15]));
        let r#type =
            ArrayType::new_static(DataType::Boolean, [3]).with_layout(Layout::Strided(StridedLayout::new(vec![-1])));
        let booleans = Array::from_elements(r#type, &[true, false, true]).unwrap();
        assert_eq!(booleans.reduce(&[0], ReductionKind::Any).unwrap().elements::<bool>(), Ok(vec![true]));
    }

    #[test]
    fn test_array_reduce_log_sum_exp() {
        // The expected values below spell out the guarded construction that `ReductionKind::LogSumExp` documents (shift
        // by the safe maximum, sum the exponentials, take the logarithm, add the shift back) so that they pin that
        // construction rather than an equivalent-in-exact-arithmetic alternative.
        let values = Array::vector(vec![1.0, 2.0, 3.0]).unwrap();
        let expected = ((1.0f64 - 3.0).exp() + (2.0f64 - 3.0).exp() + 1.0).ln() + 3.0;
        assert_eq!(values.reduce(&[0], ReductionKind::LogSumExp), Ok(Array::scalar(expected).unwrap()));

        // Reducing along no axes preserves real inputs.
        assert_eq!(values.reduce(&[], ReductionKind::LogSumExp), Ok(values.clone()));

        // Equal inputs keep both shifted exponentials at one even when the naive composition would overflow.
        assert_eq!(
            Array::vector(vec![0.0, 0.0]).unwrap().reduce(&[0], ReductionKind::LogSumExp),
            Ok(Array::scalar(std::f64::consts::LN_2).unwrap()),
        );
        assert_eq!(
            Array::vector(vec![1000.0, 1000.0]).unwrap().reduce(&[0], ReductionKind::LogSumExp),
            Ok(Array::scalar(1000.0 + std::f64::consts::LN_2).unwrap()),
        );

        // The guard's reason to exist: an all-`-∞` slice and an empty reduction both pin to `-∞` (`log(0) + 0`)
        // instead of the `-∞ - -∞ = NaN` that shifting by the raw maximum would produce.
        assert_eq!(
            Array::vector(vec![f64::NEG_INFINITY, f64::NEG_INFINITY])
                .unwrap()
                .reduce(&[0], ReductionKind::LogSumExp),
            Ok(Array::scalar(f64::NEG_INFINITY).unwrap()),
        );
        assert_eq!(
            Array::new(ArrayType::new_static(DataType::F64, [0]), Vec::new())
                .unwrap()
                .reduce(&[0], ReductionKind::LogSumExp),
            Ok(Array::scalar(f64::NEG_INFINITY).unwrap()),
        );

        // A `+∞` element saturates the output, and NaN propagates.
        assert_eq!(
            Array::vector(vec![1.0, f64::INFINITY]).unwrap().reduce(&[0], ReductionKind::LogSumExp),
            Ok(Array::scalar(f64::INFINITY).unwrap()),
        );
        assert!(
            Array::vector(vec![1.0, f64::NAN])
                .unwrap()
                .reduce(&[0], ReductionKind::LogSumExp)
                .unwrap()
                .elements::<f64>()
                .unwrap()[0]
                .is_nan(),
        );

        // Reducing one axis of a matrix leaves the other, in order.
        let matrix = Array::matrix(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        assert_eq!(
            matrix.reduce(&[1], ReductionKind::LogSumExp),
            Ok(Array::vector(vec![expected, ((-2.0f64).exp() + (-1.0f64).exp() + 1.0).ln() + 6.0]).unwrap()),
        );

        // Without reduced axes, the real component is preserved but the imaginary component still wraps. Keeping an
        // explicit layout also exercises output addressing when inference preserves the complete input type.
        let input = Array::from_elements(
            ArrayType::new_static(DataType::C128, [2]).with_layout(Layout::Strided(StridedLayout::new(vec![-16]))),
            &[ComplexNumber::new(1f64, 4.0), ComplexNumber::new(1f64, -4.0)],
        )
        .unwrap();
        let expected = Array::from_elements(
            input.r#type().into_owned(),
            &[
                ComplexNumber::new(1f64, 4f64.sin().atan2(4f64.cos())),
                ComplexNumber::new(1f64, (-4f64).sin().atan2((-4f64).cos())),
            ],
        )
        .unwrap();
        assert_eq!(input.reduce_log_sum_exp(&[]), Ok(expected));

        // Complex inputs are shifted by the maximum of their real components, and the output is the principal logarithm
        // of the shifted sum plus that shift. Negative infinity with a zero imaginary component contributes a zero
        // exponential, like its real counterpart, and an empty reduction pins to it.
        let first = ComplexNumber::new(1.0f64, 0.5);
        let second = ComplexNumber::new(3.0f64, -2.0);
        let shift = ComplexNumber::new(3.0f64, 0.0);
        let sum = FloatingPointArrayElement::exp(first - shift).unwrap()
            + FloatingPointArrayElement::exp(second - shift).unwrap();
        let expected = FloatingPointArrayElement::log(sum).unwrap() + shift;
        for padding in [Vec::new(), vec![ComplexNumber::new(f64::NEG_INFINITY, 0.0)]] {
            assert_eq!(
                Array::vector([vec![first, second], padding].concat())
                    .unwrap()
                    .reduce(&[0], ReductionKind::LogSumExp),
                Ok(Array::scalar(expected).unwrap()),
            );
        }
        assert_eq!(
            Array::new(ArrayType::new_static(DataType::C128, [0]), Vec::new())
                .unwrap()
                .reduce(&[0], ReductionKind::LogSumExp),
            Ok(Array::scalar(ComplexNumber::new(f64::NEG_INFINITY, 0.0)).unwrap()),
        );
    }

    #[test]
    fn test_array_reduce_narrow_elements() {
        // Sub-byte accumulation wraps in the declared width, and floating-point outputs retain their declared format.
        let narrow = Array::matrix(
            2,
            2,
            vec![i4::new(7).unwrap(), i4::new(2).unwrap(), i4::new(-8).unwrap(), i4::new(-3).unwrap()],
        )
        .unwrap();
        assert_eq!(
            narrow.reduce(&[1], ReductionKind::Sum).unwrap().elements::<i4>(),
            Ok(vec![i4::new(-7).unwrap(), i4::new(5).unwrap()]),
        );
        let low_precision =
            Array::vector(vec![f8e4m3fn::from_f64(1.0).unwrap(), f8e4m3fn::from_f64(0.5).unwrap()]).unwrap();
        assert_eq!(
            low_precision.reduce(&[0], ReductionKind::Sum).unwrap().elements::<f8e4m3fn>(),
            Ok(vec![f8e4m3fn::from_f64(1.5).unwrap()]),
        );
    }

    #[test]
    fn test_array_reduce_half_precision_accumulation() {
        // Accumulate and divide before converting back to the output format, including counts too large for `f16`.
        let ones = Array::vector(vec![f16::ONE; 4096]).unwrap();
        assert_eq!(ones.reduce(&[0], ReductionKind::Sum).unwrap().elements::<f16>(), Ok(vec![f16::from_f32(4096.0)]));
        assert_eq!(ones.reduce(&[0], ReductionKind::Mean).unwrap().elements::<f16>(), Ok(vec![f16::ONE]));
        let ones = Array::vector(vec![f16::ONE; 70_000]).unwrap();
        assert_eq!(ones.reduce(&[0], ReductionKind::Mean).unwrap().elements::<f16>(), Ok(vec![f16::ONE]));

        // Logarithmic sums accumulate their exponentials in `f32` as well.
        let zeros = Array::vector(vec![f16::ZERO; 4096]).unwrap();
        assert_eq!(
            zeros.reduce(&[0], ReductionKind::LogSumExp).unwrap().elements::<f16>(),
            Ok(vec![f16::from_f32(8.3203125)]),
        );
    }

    #[test]
    fn test_array_reduce_complex() {
        // Complex sums and means preserve both components.
        let complex = Array::vector(vec![ComplexNumber::new(2.0f32, 4.0), ComplexNumber::new(4.0, 8.0)]).unwrap();
        assert_eq!(
            complex.reduce(&[0], ReductionKind::Sum).unwrap().elements::<ComplexNumber<f32>>(),
            Ok(vec![ComplexNumber::new(6.0, 12.0)]),
        );
        assert_eq!(
            complex.reduce(&[0], ReductionKind::Mean).unwrap().elements::<ComplexNumber<f32>>(),
            Ok(vec![ComplexNumber::new(3.0, 6.0)]),
        );
    }

    #[test]
    fn test_array_reduce_integer_mean() {
        // Integer means keep their data type: the sum wraps in that type and the division truncates toward zero.
        assert_eq!(
            Array::vector(vec![1i32, 2]).unwrap().reduce(&[0], ReductionKind::Mean),
            Ok(Array::scalar(1i32).unwrap())
        );
        assert_eq!(
            Array::vector(vec![-3i32, 0]).unwrap().reduce(&[0], ReductionKind::Mean),
            Ok(Array::scalar(-1i32).unwrap()),
        );
        assert_eq!(
            Array::vector(vec![100i8, 100]).unwrap().reduce(&[0], ReductionKind::Mean),
            Ok(Array::scalar(-28i8).unwrap()),
        );

        // The element count wraps in the data type as well, and a count that wraps to zero cannot divide.
        assert_eq!(
            Array::vector(vec![1u8; 256]).unwrap().reduce(&[0], ReductionKind::Mean),
            Err(TypeError::invalid("cannot divide an integer array element of data type `u8` by zero").into()),
        );
    }

    #[test]
    fn test_array_reduce_floating_point_extrema() {
        // Floating-point extrema propagate NaNs and order negative zero below positive zero.
        let nan = Array::vector(vec![1.0f32, f32::NAN]).unwrap();
        assert!(nan.reduce(&[0], ReductionKind::Max).unwrap().elements::<f32>().unwrap()[0].is_nan());
        let zeros = Array::vector(vec![-0.0f32, 0.0]).unwrap();
        assert_eq!(
            zeros.reduce(&[0], ReductionKind::Max).unwrap().elements::<f32>().unwrap()[0].to_bits(),
            0.0f32.to_bits(),
        );
        assert_eq!(
            zeros.reduce(&[0], ReductionKind::Min).unwrap().elements::<f32>().unwrap()[0].to_bits(),
            (-0.0f32).to_bits(),
        );
    }

    #[test]
    fn test_array_reduce_complex_extrema() {
        // Complex extrema compare `(real, imaginary)` lexicographically, with true lexicographic identities.
        let complex = Array::vector(vec![
            ComplexNumber::new(1.0f32, 5.0),
            ComplexNumber::new(2.0, -3.0),
            ComplexNumber::new(2.0, 4.0),
        ])
        .unwrap();
        assert_eq!(
            complex.reduce(&[0], ReductionKind::Max).unwrap().elements::<ComplexNumber<f32>>(),
            Ok(vec![ComplexNumber::new(2.0, 4.0)]),
        );
        assert_eq!(
            complex.reduce(&[0], ReductionKind::Min).unwrap().elements::<ComplexNumber<f32>>(),
            Ok(vec![ComplexNumber::new(1.0, 5.0)]),
        );
        let empty =
            Array::from_elements::<ComplexNumber<f32>>(ArrayType::new_static(DataType::C64, [2, 0]), &[]).unwrap();
        assert_eq!(
            empty.reduce(&[1], ReductionKind::Max).unwrap().elements::<ComplexNumber<f32>>(),
            Ok(vec![
                ComplexNumber::new(f32::NEG_INFINITY, f32::NEG_INFINITY),
                ComplexNumber::new(f32::NEG_INFINITY, f32::NEG_INFINITY),
            ]),
        );
        assert_eq!(
            empty.reduce(&[1], ReductionKind::Min).unwrap().elements::<ComplexNumber<f32>>(),
            Ok(vec![ComplexNumber::new(f32::INFINITY, f32::INFINITY); 2]),
        );
        let lower = Array::vector(vec![ComplexNumber::new(f32::NEG_INFINITY, -1.0)]).unwrap();
        assert_eq!(
            lower.reduce(&[0], ReductionKind::Max),
            Ok(Array::scalar(ComplexNumber::new(f32::NEG_INFINITY, -1.0)).unwrap()),
        );
        let upper = Array::vector(vec![ComplexNumber::new(f32::INFINITY, 1.0)]).unwrap();
        assert_eq!(
            upper.reduce(&[0], ReductionKind::Min),
            Ok(Array::scalar(ComplexNumber::new(f32::INFINITY, 1.0)).unwrap()),
        );
    }

    #[test]
    fn test_array_reduce_empty_extent() {
        // Reducing an empty extent produces the identity of the reduction: zero for sums, NaN for floating-point means
        // (i.e., zero divided by zero), and zero for integer means, which divide by one instead of by the empty count.
        let integers = Array::from_elements::<i32>(ArrayType::new_static(DataType::I32, [2, 0]), &[]).unwrap();
        assert_eq!(integers.reduce(&[1], ReductionKind::Sum).unwrap().elements::<i32>(), Ok(vec![0, 0]));
        assert_eq!(integers.reduce(&[1], ReductionKind::Mean).unwrap().elements::<i32>(), Ok(vec![0, 0]));
        let floats = Array::from_elements::<f32>(ArrayType::new_static(DataType::F32, [0]), &[]).unwrap();
        assert!(floats.reduce(&[0], ReductionKind::Mean).unwrap().elements::<f32>().unwrap()[0].is_nan());

        // Formats without infinities use their finite extreme values as the identities of extrema.
        let finite =
            Array::from_elements::<f8e8m0fnu>(ArrayType::new_static(DataType::F8E8M0FNU, [2, 0]), &[]).unwrap();
        assert_eq!(
            finite.reduce(&[1], ReductionKind::Max).unwrap().elements::<f8e8m0fnu>(),
            Ok(vec![f8e8m0fnu::MIN, f8e8m0fnu::MIN]),
        );
        assert_eq!(
            finite.reduce(&[1], ReductionKind::Min).unwrap().elements::<f8e8m0fnu>(),
            Ok(vec![f8e8m0fnu::MAX, f8e8m0fnu::MAX]),
        );
    }

    #[test]
    fn test_array_type_reduce() {
        let input = ArrayType::new_static(DataType::F64, [2, 3, 4]);
        assert_eq!(input.reduce(&[1], ReductionKind::Sum), Ok(ArrayType::new_static(DataType::F64, [2, 4])));
        assert_eq!(input.reduce(&[1], ReductionKind::Product), Ok(ArrayType::new_static(DataType::F64, [2, 4])));
        assert_eq!(input.reduce(&[0, 2], ReductionKind::Max), Ok(ArrayType::new_static(DataType::F64, [3])));

        // No axes are removed, so inference preserves layout as well as shape and the other metadata.
        let input = input.with_layout(Layout::Strided(StridedLayout::new(vec![96, 32, 8])));
        assert_eq!(input.reduce(&[], ReductionKind::Product), Ok(input.clone()));
        check_operation_type_inference!(
            operation = ReduceOperation::new(Vec::new(), ReductionKind::Product),
            cases = [{ input_types = [input.clone()], output_types = [input] }],
        );
    }

    #[test]
    fn test_array_type_reduce_drops_sharded_reduced_axis_entries() {
        // Reducing over a sharded dimension deletes its entry without error (the partitioner owns the collective);
        // the surviving dimension keeps its sharding and the reduced manual axis set passes through.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("r", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let input = ArrayType::new_static(DataType::F64, [2, 3])
            .with_sharding(
                Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::replicated()])
                    .unwrap()
                    .with_reduced_axes(["r"])
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(
            input.reduce(&[0], ReductionKind::Sum),
            Ok(ArrayType::new_static(DataType::F64, [3])
                .with_sharding(
                    Sharding::new(mesh, vec![ShardingDimension::replicated()])
                        .unwrap()
                        .with_reduced_axes(["r"])
                        .unwrap(),
                )
                .unwrap()),
        );
    }

    #[test]
    fn test_array_type_reduce_propagates_dynamic_dimensions() {
        // Dynamic dimensions flow through reduce inference: reduced axes are dropped whether they are static or
        // dynamic, and the remaining dynamic dimensions are preserved in order.
        let batch = DimensionVariable::new("batch", DimensionBounds::unbounded());
        let width = DimensionVariable::new("width", DimensionBounds::non_negative(Some(4)).unwrap());
        let input = ArrayType::new(
            DataType::F64,
            Shape::new(vec![
                Dimension::Dynamic(batch.clone()),
                Dimension::Static(3),
                Dimension::Dynamic(width.clone()),
            ]),
        );
        assert_eq!(
            input.reduce(&[1], ReductionKind::Sum),
            Ok(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Dynamic(batch), Dimension::Dynamic(width)]))),
        );
        assert_eq!(
            input.reduce(&[0, 2], ReductionKind::Sum),
            Ok(ArrayType::new(DataType::F64, Shape::new(vec![Dimension::Static(3)]))),
        );
    }

    #[test]
    fn test_array_type_reduce_rejects_out_of_bounds_and_duplicate_axes() {
        let input = ArrayType::new_static(DataType::F64, [2, 3]);
        assert_eq!(
            input.reduce(&[2], ReductionKind::Sum),
            Err(TypeError::invalid("`reduce` axis 2 is out of bounds for rank 2")),
        );
        assert_eq!(
            input.reduce(&[0, 0], ReductionKind::Sum),
            Err(TypeError::invalid("`reduce` contains duplicate axis 0")),
        );
    }

    #[test]
    fn test_array_type_reduce_enforces_reduction_data_types() {
        // Boolean reductions require Boolean inputs, arithmetic reductions require numeric inputs, and extrema accept
        // both, including complex inputs, which they order lexicographically by `(real, imaginary)`.
        let numeric = ArrayType::new_static(DataType::F64, [2, 3]);
        assert_eq!(
            numeric.reduce(&[1], ReductionKind::Any),
            Err(TypeError::invalid("`reduce` with kind `any` requires Boolean inputs but got `f64`")),
        );
        let boolean = ArrayType::new_static(DataType::Boolean, [2, 3]);
        assert_eq!(
            boolean.reduce(&[1], ReductionKind::Sum),
            Err(TypeError::invalid("`reduce` with kind `sum` requires numeric inputs but got `bool`")),
        );
        assert_eq!(
            boolean.reduce(&[1], ReductionKind::Product),
            Err(TypeError::invalid("`reduce` with kind `product` requires numeric inputs but got `bool`")),
        );
        assert_eq!(boolean.reduce(&[1], ReductionKind::Any), Ok(ArrayType::new_static(DataType::Boolean, [2])));
        assert_eq!(boolean.reduce(&[1], ReductionKind::Max), Ok(ArrayType::new_static(DataType::Boolean, [2])));
        let complex = ArrayType::new_static(DataType::C64, [2, 3]);
        assert_eq!(complex.reduce(&[1], ReductionKind::Max), Ok(ArrayType::new_static(DataType::C64, [2])));
        assert_eq!(complex.reduce(&[1], ReductionKind::Min), Ok(ArrayType::new_static(DataType::C64, [2])));
        assert_eq!(complex.reduce(&[1], ReductionKind::Sum), Ok(ArrayType::new_static(DataType::C64, [2])));
        assert_eq!(complex.reduce(&[1], ReductionKind::Product), Ok(ArrayType::new_static(DataType::C64, [2])));
        let unsigned = ArrayType::new_static(DataType::U8, [2, 3]);
        assert_eq!(unsigned.reduce(&[1], ReductionKind::Product), Ok(ArrayType::new_static(DataType::U8, [2])));
        let token = ArrayType::new_static(DataType::Token, [2, 3]);
        assert_eq!(
            token.reduce(&[1], ReductionKind::Sum),
            Err(TypeError::invalid("`reduce` with kind `sum` requires numeric inputs but got `token`")),
        );

        // The structural-zero element type represents an already-known zero tangent and remains closed under numeric
        // sums even though it has no numeric payload bytes. Products require a representable identity of one.
        let zero = ArrayType::new_static(DataType::Zero, [2, 3]);
        assert_eq!(zero.reduce(&[1], ReductionKind::Sum), Ok(ArrayType::new_static(DataType::Zero, [2])));
        assert_eq!(
            zero.reduce(&[1], ReductionKind::Product),
            Err(TypeError::invalid("`reduce` with kind `product` requires numeric inputs but got `zero`")),
        );

        // Only floating-point and complex types have the exponential and logarithm that logarithmic sums are built
        // from, and complex types represent the negative infinity that their shift starts from in the real component.
        for data_type in [DataType::I32, DataType::Boolean, DataType::Token, DataType::Zero] {
            assert_eq!(
                ArrayType::new_static(data_type, [2, 3]).reduce(&[1], ReductionKind::LogSumExp),
                Err(TypeError::invalid(format!(
                    "`reduce` with kind `log_sum_exp` requires floating-point or complex inputs but got `{data_type}`",
                ))),
            );
        }
        for data_type in [DataType::C64, DataType::C128] {
            assert_eq!(
                ArrayType::new_static(data_type, [2, 3]).reduce(&[1], ReductionKind::LogSumExp),
                Ok(ArrayType::new_static(data_type, [2])),
            );
        }

        // The maximum-shifted evaluation starts from negative infinity, so the format must represent it even though
        // every finite pairwise identity is representable.
        for data_type in [
            DataType::F8E8M0FNU,
            DataType::F6E2M3FN,
            DataType::F4E2M1FN,
            DataType::F8E4M3B11FNUZ,
            DataType::F6E3M2FN,
            DataType::F8E4M3FN,
            DataType::F8E4M3FNUZ,
            DataType::F8E5M2FNUZ,
            DataType::F8E5M3FNU,
        ] {
            assert_eq!(
                ArrayType::new_static(data_type, [2, 3]).reduce(&[1], ReductionKind::LogSumExp),
                Err(TypeError::invalid(format!(
                    "`reduce` with kind `log_sum_exp` requires a floating-point format that represents negative \
                     infinity but got `{data_type}`",
                ))),
            );
        }
    }

    #[test]
    fn test_array_type_reduce_unreduced_inputs() {
        // Sums and floating-point means commute with the pending cross-device sum of an unreduced input, and so they
        // keep its unreduced axes.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let input = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh.clone(), 1).with_unreduced_axes(["x"]).unwrap())
            .unwrap();
        let output = ArrayType::scalar(DataType::F32)
            .with_sharding(Sharding::replicated(mesh, 0).with_unreduced_axes(["x"]).unwrap())
            .unwrap();
        assert_eq!(input.reduce(&[0], ReductionKind::Sum), Ok(output.clone()));
        assert_eq!(input.reduce(&[0], ReductionKind::Mean), Ok(output));

        // Products and logarithmic sums do not commute with that sum, integer means truncate before it, and extrema
        // commute only with pending extrema of their own kind.
        for kind in [ReductionKind::Max, ReductionKind::Min] {
            assert_eq!(
                input.reduce(&[0], kind),
                Err(TypeError::invalid(format!(
                    "`reduce` with kind `{kind}` supports only unreduced inputs of kind `{kind}` but got kind `sum`"
                ))),
            );
        }
        for (input, kind) in [
            (input.clone(), ReductionKind::Product),
            (input.clone(), ReductionKind::LogSumExp),
            (input.clone().with_data_type(DataType::I32), ReductionKind::Mean),
        ] {
            assert_eq!(
                input.reduce(&[0], kind),
                Err(TypeError::invalid(format!(
                    "`reduce` with kind `{kind}` cannot reduce inputs with unreduced axes"
                ))),
            );
        }

        // Reducing no axes leaves the pending sum untouched, and so even extrema accept unreduced inputs.
        assert_eq!(input.reduce(&[], ReductionKind::Product), Ok(input.clone()));
        assert_eq!(input.reduce(&[], ReductionKind::Max), Ok(input.clone()));
    }

    #[test]
    fn test_argmax() {
        let operation = ArgMaxOperation::new(1, DataType::I32);
        assert_eq!(operation.name(), ARG_MAX_OPERATION_NAME);
        assert_eq!(operation.axis(), 1);
        assert_eq!(operation.index_data_type(), DataType::I32);
        assert_eq!(operation.to_string(), "argmax [axis=1, index_data_type=i32]");
        assert_eq!(ArgMaxOperation::new(0, DataType::U8).to_string(), "argmax [axis=0, index_data_type=u8]");
    }

    #[test]
    fn test_arg_max_operation_serialization() {
        for (operation, expected) in [
            (ArgMaxOperation::new(1, DataType::I32), serde_json::json!({ "axis": 1, "index_data_type": "I32" })),
            (ArgMaxOperation::new(0, DataType::U8), serde_json::json!({ "axis": 0, "index_data_type": "U8" })),
        ] {
            let encoded = serde_json::to_value(operation).unwrap();
            assert_eq!(encoded, expected);
            assert_eq!(serde_json::from_value::<ArgMaxOperation>(encoded).unwrap(), operation);
        }
        assert!(
            serde_json::from_value::<ArgMaxOperation>(serde_json::json!({
                "axis": 0,
                "index_data_type": "I32",
                "extra": true,
            }))
            .is_err()
        );
    }

    #[test]
    fn test_argmax_type_inference() {
        check_operation_type_inference!(
            operation = ArgMaxOperation::new(1, DataType::I32),
            cases = [
                {
                    input_types = [ArrayType::new_static(DataType::F32, [2, 3])],
                    output_types = [ArrayType::new_static(DataType::I32, [2])],
                },
                {
                    input_types = [ArrayType::new_static(DataType::Boolean, [2, 3])],
                    output_types = [ArrayType::new_static(DataType::I32, [2])],
                },
                {
                    input_types = [ArrayType::new_static(DataType::C64, [2, 3])],
                    error = "`argmax` does not support data type `c64`",
                },
                {
                    input_types = [ArrayType::new_static(DataType::Token, [2, 3])],
                    error = "`argmax` does not support data type `token`",
                },
                {
                    input_types = [ArrayType::new_static(DataType::F32, [2, 0])],
                    error = "`argmax` requires a non-empty axis but axis 1 has extent `0`",
                },
                {
                    input_types = [ArrayType::new_static(DataType::F32, [3])],
                    error = "`argmax` axis 1 is out of bounds for rank 1",
                },
            ],
        );

        // The index data type must be an integer data type that can represent every index along the reduced axis,
        // including the indices of the largest extent that a dynamic axis admits.
        check_operation_type_inference!(
            operation = ArgMaxOperation::new(0, DataType::U8),
            cases = [
                {
                    input_types = [ArrayType::new_static(DataType::F32, [256])],
                    output_types = [ArrayType::scalar(DataType::U8)],
                },
                {
                    input_types = [ArrayType::new_static(DataType::F32, [257])],
                    error = "`argmax` index data type `u8` cannot represent index 256 of axis 0",
                },
            ],
        );

        check_operation_type_inference!(
            operation = ArgMaxOperation::new(0, DataType::I8),
            cases = [{
                input_types = [ArrayType::new_static(DataType::F32, [129])],
                error = "`argmax` index data type `i8` cannot represent index 128 of axis 0",
            }],
        );

        check_operation_type_inference!(
            operation = ArgMaxOperation::new(0, DataType::F32),
            cases = [{
                input_types = [ArrayType::new_static(DataType::F32, [3])],
                error = "`argmax` requires an integer index data type but got `f32`",
            }],
        );

        let bounded_type = ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new(
                "length",
                DimensionBounds::new(1, Some(257)).unwrap(),
            ))]),
        );

        let unbounded_type = ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("length", DimensionBounds::at_least(1)))]),
        );

        let possibly_empty_type = ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new(
                "length",
                DimensionBounds::new(0, Some(4)).unwrap(),
            ))]),
        );

        check_operation_type_inference!(
            operation = ArgMaxOperation::new(0, DataType::U8),
            cases = [
                {
                    input_types = [bounded_type],
                    output_types = [ArrayType::scalar(DataType::U8)],
                },
                {
                    input_types = [unbounded_type.clone()],
                    error = "`argmax` index data type `u8` cannot represent index 9223372036854775806 of axis 0",
                },
                {
                    input_types = [possibly_empty_type],
                    error = "`argmax` requires a non-empty axis but axis 0 has extent `length`",
                },
            ],
        );

        check_operation_type_inference!(
            operation = ArgMaxOperation::new(0, DataType::I64),
            cases = [{
                input_types = [unbounded_type],
                output_types = [ArrayType::scalar(DataType::I64)],
            }],
        );
    }

    #[test]
    fn test_argmax_type_inference_sharding() {
        // An explicitly sharded reduced axis is dropped from the output sharding, leaving the cross-shard combination
        // to the backend partitioner, while the remaining entries, the reduced axes, and the varying manual axes carry
        // through. Inputs with unreduced axes are rejected.
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Explicit).unwrap(),
            MeshAxis::new("m", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let sharding =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::sharded(["y"])])
                .unwrap()
                .with_varying_manual_axes(["m"])
                .unwrap();
        let input_type = ArrayType::new_static(DataType::F32, [4, 6]).with_sharding(sharding).unwrap();
        let output_type = ArrayType::new_static(DataType::I32, [4])
            .with_sharding(
                Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])])
                    .unwrap()
                    .with_varying_manual_axes(["m"])
                    .unwrap(),
            )
            .unwrap();
        let unreduced_type = ArrayType::new_static(DataType::F32, [4, 6])
            .with_sharding(Sharding::replicated(mesh.clone(), 2).with_unreduced_axes(["y"]).unwrap())
            .unwrap();
        let reduced_type = ArrayType::new_static(DataType::F32, [4, 6])
            .with_sharding(Sharding::replicated(mesh.clone(), 2).with_reduced_axes(["y"]).unwrap())
            .unwrap();
        check_operation_type_inference!(
            operation = ArgMaxOperation::new(1, DataType::I32),
            cases = [
                {
                    input_types = [input_type],
                    output_types = [output_type],
                },
                {
                    input_types = [reduced_type],
                    output_types = [ArrayType::new_static(DataType::I32, [4])
                        .with_sharding(Sharding::replicated(mesh, 1).with_reduced_axes(["y"]).unwrap())
                        .unwrap()],
                },
                {
                    input_types = [unreduced_type],
                    error = "`argmax` cannot reduce inputs with unreduced axes",
                },
            ],
        );
    }

    #[test]
    fn test_argmax_interpretation() {
        // An axis that contains a NaN of either sign reports its first NaN, ties select the lowest index (including
        // ties between `-0.0` and `+0.0`), and the reduced axis is dropped from the result, which are the indices that
        // JAX's `jax.lax.argmax` returns.
        assert_eq!(Array::vector(vec![1.0, f64::NAN, 3.0]).unwrap().argmax(0), Ok(Array::scalar(1i32).unwrap()));
        assert_eq!(Array::vector(vec![1.0, -f64::NAN, f64::NAN]).unwrap().argmax(0), Ok(Array::scalar(1i32).unwrap()));
        assert_eq!(Array::vector(vec![-0.0, 0.0]).unwrap().argmax(0), Ok(Array::scalar(0i32).unwrap()));
        assert_eq!(
            Array::vector(vec![f64::NEG_INFINITY, f64::NEG_INFINITY]).unwrap().argmax(0),
            Ok(Array::scalar(0i32).unwrap()),
        );
        let matrix = Array::matrix(2, 3, vec![1.0, 5.0, 3.0, 4.0, 0.0, 2.0]).unwrap();
        assert_eq!(matrix.argmax(0), Ok(Array::vector(vec![1i32, 0, 0]).unwrap()));
        assert_eq!(matrix.argmax(1), Ok(Array::vector(vec![1i32, 0]).unwrap()));
        assert_eq!(matrix.argmax(-1), matrix.argmax(1));

        // Booleans and integers order by value, exactly even for 64-bit integers that `f64` cannot represent.
        assert_eq!(Array::vector(vec![false, true, true]).unwrap().argmax(0), Ok(Array::scalar(1i32).unwrap()));
        assert_eq!(Array::vector(vec![-3i8, 7, -128]).unwrap().argmax(0), Ok(Array::scalar(1i32).unwrap()));
        assert_eq!(
            Array::vector(vec![u64::MAX - 1, u64::MAX, u64::MAX - 2]).unwrap().argmax(0),
            Ok(Array::scalar(1i32).unwrap()),
        );

        // Sub-byte inputs decode through arbitrary physical layouts, and the index data type is configurable.
        let input = Array::from_elements(
            ArrayType::new_static(DataType::I4, [3]).with_layout(Layout::Strided(StridedLayout::new(vec![-1]))),
            &[i4::new(-2).unwrap(), i4::new(7).unwrap(), i4::new(7).unwrap()],
        )
        .unwrap();
        assert_eq!(input.argmax_with_index_data_type(0, DataType::U8), Ok(Array::scalar(1u8).unwrap()));
        assert_eq!(input.argmax_with_index_data_type(-1, DataType::I64), Ok(Array::scalar(1i64).unwrap()));

        // The capability normalizes negative axes and reports out-of-bounds axes in the caller's terms.
        assert!(matches!(
            matrix.argmax(-3),
            Err(ProgramError::Type(TypeError::Invalid { message, .. }))
                if message == "`argmax` axis -3 is out of bounds for rank 2",
        ));
        assert!(matches!(
            Array::vector(Vec::<f64>::new()).unwrap().argmax(0),
            Err(ProgramError::Type(TypeError::Invalid { message, .. }))
                if message == "`argmax` requires a non-empty axis but axis 0 has extent `0`",
        ));
    }

    #[test]
    fn test_argmax_interpretation_staging() {
        // Context-carrying values bind an `ArgMaxOperation` through their context, with the axis already normalized.
        let (_, program) = EagerContext::<Array, ArrayOperation<Array>>::trace(
            |input: DomainTracer<EagerContext<Array, ArrayOperation<Array>>>| {
                input.argmax_with_index_data_type(-1, DataType::U16)
            },
            ArrayType::new_static(DataType::F64, [2, 3]),
        )
        .unwrap();
        assert_eq!(
            program.to_flat_program().to_string(),
            indoc! {"
                lambda %0:f64[2, 3] .
                let %1:u16[2] = argmax [axis=1, index_data_type=u16] %0
                in (%1)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_argmax_partial_evaluation() {
        let input = Array::vector(vec![1.0, 3.0, 2.0]).unwrap();
        check_operation_partial_evaluation!(
            backend = (Array, ArrayOperation<Array>),
            operation = ArgMaxOperation::new(0, DataType::I32),
            cases = [
                {
                    inputs = [(@known, input.clone())],
                    outputs = [(@known, Array::scalar(1i32).unwrap())],
                    residual_instructions = 0,
                },
                {
                    inputs = [(@unknown(type = input.r#type().into_owned(), replay = input.clone()))],
                    outputs = [(@residual, Array::scalar(1i32).unwrap())],
                    residual_instructions = 1,
                },
            ],
        );
    }

    #[test]
    fn test_argmax_batching() {
        // The reduced axis lifts past the mapped axis, and the output batch axis moves down when the reduced axis
        // precedes it, while replicated inputs reduce once for every batch item.
        check_operation_batching!(
            @exact,
            operation = ArgMaxOperation::new(0, DataType::I32),
            axis_size = 2,
            cases = [
                {
                    inputs = [(@mapped(axis = 0), Array::matrix(2, 3, vec![1.0, 5.0, 3.0, 4.0, 0.0, 2.0]).unwrap())],
                    outputs = [(@mapped(axis = 0), Array::vector(vec![1i32, 0]).unwrap())],
                },
                {
                    inputs = [(@mapped(axis = 1), Array::matrix(3, 2, vec![1.0, 4.0, 5.0, 0.0, 3.0, 2.0]).unwrap())],
                    outputs = [(@mapped(axis = 0), Array::vector(vec![1i32, 0]).unwrap())],
                },
                {
                    inputs = [(@replicated, Array::vector(vec![1.0, 5.0, 3.0]).unwrap())],
                    outputs = [(@replicated, Array::scalar(1i32).unwrap())],
                },
            ],
        );
    }

    #[test]
    fn test_argmax_differentiation() {
        // The integer indices have a structural-zero tangent even when the input tangent is non-zero.
        let outputs = ArgMaxOperation::new(0, DataType::I32)
            .jvp(
                &DifferentiationContext::fused(EagerContext::<Array, ArrayOperation<Array>>::new()),
                &EmptyRegionDriver,
                &[DifferentiationDual::new(
                    Array::vector(vec![1.0, 3.0, 2.0]).unwrap(),
                    Array::vector(vec![1.0, 1.0, 1.0]).unwrap(),
                )
                .unwrap()],
            )
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].primal(), &Array::scalar(1i32).unwrap());
        assert!(
            matches!(outputs[0].tangent(), MaybeZero::Zero(r#type) if r#type == &ArrayType::scalar(DataType::Zero))
        );

        // A function that uses the index as a coefficient differentiates as if the index were a constant, in both
        // forward and reverse mode (e.g., `sum(x) · argmax(x)` has the gradient `argmax(x)` everywhere).
        assert_eq!(
            differentiate_at(Array::vector(vec![1.0, 3.0, 2.0]).unwrap()).jvp(
                Array::vector(vec![1.0, 1.0, 1.0]).unwrap(),
                |input| {
                    let index = input.argmax(0)?.convert_element_type(DataType::F64)?;
                    Ok(input.reduce_sum(&[0], None)? * index)
                },
            ),
            Ok((Array::scalar(6.0).unwrap(), Array::scalar(3.0).unwrap())),
        );
        assert_eq!(
            differentiate_at(Array::vector(vec![1.0, 3.0, 2.0]).unwrap()).gradient(|input| {
                let index = input.argmax(0)?.convert_element_type(DataType::F64)?;
                Ok(input.reduce_sum(&[0], None)? * index)
            }),
            Ok(Array::vector(vec![1.0, 1.0, 1.0]).unwrap()),
        );
    }

    #[test]
    fn test_argmax_transposition() {
        // Program transposition elides the zero-space cotangents of integer outputs, so check the primitive's rejection
        // directly.
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        assert!(matches!(
            ArgMaxOperation::new(0, DataType::I32).transpose(
                &mut TranspositionContext::new(context),
                &EmptyRegionDriver,
                &[PartialValue::Unknown(ArrayType::new_static(DataType::F64, [3]))],
                &[MaybeZero::Zero(ArrayType::scalar(DataType::Zero))],
                &[],
            ),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "operation `argmax` is not transposable",
        ));
    }

    #[test]
    fn test_argmin() {
        let operation = ArgMinOperation::new(1, DataType::I32);
        assert_eq!(operation.name(), ARG_MIN_OPERATION_NAME);
        assert_eq!(operation.axis(), 1);
        assert_eq!(operation.index_data_type(), DataType::I32);
        assert_eq!(operation.to_string(), "argmin [axis=1, index_data_type=i32]");
        assert_eq!(ArgMinOperation::new(0, DataType::I64).to_string(), "argmin [axis=0, index_data_type=i64]");
    }

    #[test]
    fn test_arg_min_operation_serialization() {
        for (operation, expected) in [
            (ArgMinOperation::new(1, DataType::I32), serde_json::json!({ "axis": 1, "index_data_type": "I32" })),
            (ArgMinOperation::new(0, DataType::I64), serde_json::json!({ "axis": 0, "index_data_type": "I64" })),
        ] {
            let encoded = serde_json::to_value(operation).unwrap();
            assert_eq!(encoded, expected);
            assert_eq!(serde_json::from_value::<ArgMinOperation>(encoded).unwrap(), operation);
        }
        assert!(
            serde_json::from_value::<ArgMinOperation>(serde_json::json!({
                "axis": 0,
                "index_data_type": "I32",
                "extra": true,
            }))
            .is_err()
        );
    }

    #[test]
    fn test_argmin_type_inference() {
        // `argmin` shares the type rule of `argmax`, whose tests cover its edge cases, and names itself in errors.
        check_operation_type_inference!(
            operation = ArgMinOperation::new(1, DataType::I32),
            cases = [
                {
                    input_types = [ArrayType::new_static(DataType::F32, [2, 3])],
                    output_types = [ArrayType::new_static(DataType::I32, [2])],
                },
                {
                    input_types = [ArrayType::new_static(DataType::C128, [2, 3])],
                    error = "`argmin` does not support data type `c128`",
                },
                {
                    input_types = [ArrayType::new_static(DataType::F32, [2, 0])],
                    error = "`argmin` requires a non-empty axis but axis 1 has extent `0`",
                },
            ],
        );
    }

    #[test]
    fn test_argmin_interpretation() {
        // An axis that contains a NaN of either sign reports its first NaN, ties select the lowest index (including
        // ties between `-0.0` and `+0.0`), and the reduced axis is dropped from the result, which are the indices that
        // JAX's `jax.lax.argmin` returns.
        assert_eq!(Array::vector(vec![1.0, f64::NAN, 3.0]).unwrap().argmin(0), Ok(Array::scalar(1i32).unwrap()));
        assert_eq!(Array::vector(vec![1.0, -f64::NAN, f64::NAN]).unwrap().argmin(0), Ok(Array::scalar(1i32).unwrap()));
        assert_eq!(Array::vector(vec![0.0, -0.0]).unwrap().argmin(0), Ok(Array::scalar(0i32).unwrap()));
        assert_eq!(
            Array::vector(vec![f64::INFINITY, f64::INFINITY]).unwrap().argmin(0),
            Ok(Array::scalar(0i32).unwrap()),
        );
        let matrix = Array::matrix(2, 3, vec![1.0, 5.0, 3.0, 4.0, 0.0, 2.0]).unwrap();
        assert_eq!(matrix.argmin(0), Ok(Array::vector(vec![0i32, 1, 1]).unwrap()));
        assert_eq!(matrix.argmin(1), Ok(Array::vector(vec![0i32, 1]).unwrap()));
        assert_eq!(matrix.argmin(-1), matrix.argmin(1));

        // Booleans and integers order by value, exactly even for 64-bit integers that `f64` cannot represent.
        assert_eq!(Array::vector(vec![true, false]).unwrap().argmin(0), Ok(Array::scalar(1i32).unwrap()));
        assert_eq!(Array::vector(vec![-3i8, 7, -128]).unwrap().argmin(0), Ok(Array::scalar(2i32).unwrap()));
        assert_eq!(
            Array::vector(vec![i64::MIN + 1, i64::MIN, i64::MIN + 2])
                .unwrap()
                .argmin_with_index_data_type(0, DataType::U8),
            Ok(Array::scalar(1u8).unwrap()),
        );
        assert!(matches!(
            matrix.argmin(2),
            Err(ProgramError::Type(TypeError::Invalid { message, .. }))
                if message == "`argmin` axis 2 is out of bounds for rank 2",
        ));
    }

    #[test]
    fn test_argmin_interpretation_staging() {
        // Context-carrying values bind an `ArgMinOperation` through their context, with the axis already normalized.
        let (_, program) = EagerContext::<Array, ArrayOperation<Array>>::trace(
            |input: DomainTracer<EagerContext<Array, ArrayOperation<Array>>>| {
                input.argmin_with_index_data_type(-2, DataType::I64)
            },
            ArrayType::new_static(DataType::F64, [2, 3]),
        )
        .unwrap();
        assert_eq!(
            program.to_flat_program().to_string(),
            indoc! {"
                lambda %0:f64[2, 3] .
                let %1:i64[3] = argmin [axis=0, index_data_type=i64] %0
                in (%1)
            "}
            .trim_end(),
        );
    }

    #[test]
    fn test_argmin_partial_evaluation() {
        let input = Array::vector(vec![2.0, 1.0, 3.0]).unwrap();
        check_operation_partial_evaluation!(
            backend = (Array, ArrayOperation<Array>),
            operation = ArgMinOperation::new(0, DataType::I32),
            cases = [
                {
                    inputs = [(@known, input.clone())],
                    outputs = [(@known, Array::scalar(1i32).unwrap())],
                    residual_instructions = 0,
                },
                {
                    inputs = [(@unknown(type = input.r#type().into_owned(), replay = input.clone()))],
                    outputs = [(@residual, Array::scalar(1i32).unwrap())],
                    residual_instructions = 1,
                },
            ],
        );
    }

    #[test]
    fn test_argmin_batching() {
        check_operation_batching!(
            @exact,
            operation = ArgMinOperation::new(0, DataType::I32),
            axis_size = 2,
            cases = [
                {
                    inputs = [(@mapped(axis = 0), Array::matrix(2, 3, vec![1.0, 5.0, 3.0, 4.0, 0.0, 2.0]).unwrap())],
                    outputs = [(@mapped(axis = 0), Array::vector(vec![0i32, 1]).unwrap())],
                },
                {
                    inputs = [(@mapped(axis = 1), Array::matrix(3, 2, vec![1.0, 4.0, 5.0, 0.0, 3.0, 2.0]).unwrap())],
                    outputs = [(@mapped(axis = 0), Array::vector(vec![0i32, 1]).unwrap())],
                },
            ],
        );
    }

    #[test]
    fn test_argmin_differentiation() {
        // The integer indices have a structural-zero tangent even when the input tangent is non-zero.
        let outputs = ArgMinOperation::new(0, DataType::I32)
            .jvp(
                &DifferentiationContext::fused(EagerContext::<Array, ArrayOperation<Array>>::new()),
                &EmptyRegionDriver,
                &[DifferentiationDual::new(
                    Array::vector(vec![2.0, 1.0, 3.0]).unwrap(),
                    Array::vector(vec![1.0, 1.0, 1.0]).unwrap(),
                )
                .unwrap()],
            )
            .unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].primal(), &Array::scalar(1i32).unwrap());
        assert!(
            matches!(outputs[0].tangent(), MaybeZero::Zero(r#type) if r#type == &ArrayType::scalar(DataType::Zero))
        );
    }

    #[test]
    fn test_argmin_transposition() {
        // Program transposition elides the zero-space cotangents of integer outputs, so check the primitive's rejection
        // directly.
        let context = TracingContext::<Array, ArrayOperation<Array>>::new();
        assert!(matches!(
            ArgMinOperation::new(0, DataType::I32).transpose(
                &mut TranspositionContext::new(context),
                &EmptyRegionDriver,
                &[PartialValue::Unknown(ArrayType::new_static(DataType::F64, [3]))],
                &[MaybeZero::Zero(ArrayType::scalar(DataType::Zero))],
                &[],
            ),
            Err(DifferentiationError::Program(ProgramError::UnsupportedOperation { message }))
                if message == "operation `argmin` is not transposable",
        ));
    }
}
