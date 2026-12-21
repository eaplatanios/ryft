//! Operations that normalize logits into categorical distributions and score them against targets. These are
//! compositions of other operations rather than primitives: the [`Softmax`] value capability trait applies them to
//! eager [`Array`](crate::Array)s and traced values alike, so the same code executes immediately or records into a
//! program depending on the value it runs on, and every program transform supports them through the rules of the
//! operations that they stage. The capabilities fall into the following groups:
//!
//!   - **Normalization:** [`softmax`](Softmax::softmax) and [`log_softmax`](Softmax::log_softmax) normalize the
//!     exponentials of the logits along one or more class axes into probabilities and log-probabilities. The
//!     [`softmax`](fn@softmax) function creates a [`SoftmaxComposite`] function that calls the same
//!     normalization as one named composite, which an eager backend executes as one compiled unit.
//!   - **Cross-Entropy Losses:** [`softmax_cross_entropy`](Softmax::softmax_cross_entropy) scores probability targets
//!     and [`softmax_cross_entropy_with_integer_labels`](Softmax::softmax_cross_entropy_with_integer_labels) scores
//!     one integer class label per row, both dropping the class axes.
//!   - **Masked Variants:** the `masked_*` functions (e.g., [`masked_softmax`](Softmax::masked_softmax))
//!     take a Boolean mask that selects the classes taking part, like the `where` argument of the corresponding
//!     [JAX](https://docs.jax.dev/en/latest/index.html) and [Optax](https://optax.readthedocs.io/en/latest/) functions.
//!     Unselected classes have zero probability, contribute nothing to a loss, and receive zero derivatives.
//!   - **Targets Supplied As Logits:** [`softmax_cross_entropy_with_target_logits`] creates a
//!     [`SoftmaxCrossEntropyWithTargetLogits`] function that scores predictions against a fixed target distribution
//!     supplied as logits rather than rounded probabilities.
//!
//! Inputs have real floating-point elements, with at least one class along every class axis. Their shapes may have
//! dynamic dimensions when there is a single class axis. A dynamic class axis must have a positive lower bound, so
//! that it is provably non-empty, and several class axes require a static shape. Narrow floating-point formats compute
//! in `f32` while `f64` keeps its precision, and outputs retain the input element type. Several class axes are
//! normalized jointly as one flattened class axis in increasing axis order, which also orders integer labels. Logits
//! of negative infinity represent excluded classes, and a row that contains NaN or positive infinity, or only excluded
//! classes, produces NaNs. Inputs may vary over manual mesh axes, and inputs whose sharding records unreduced or
//! reduced mesh axes are rejected, because a non-linear normalization preserves neither partial sums nor zero-filled
//! replicas. Batching follows the staged operations: every batch item is normalized independently and the mapped axis
//! keeps its position.
//!
//! # Differentiation
//!
//! [`log_softmax`](Softmax::log_softmax) separates one maximum logit from the sum of the other exponentials and uses
//! `ln_1p` for the small remaining mass. The selected slot is a constant zero after shifting, so its derivative is
//! accumulated from the other slots rather than subtracting a rounded probability from one, and small losses and
//! derivatives survive even when the largest probability rounds to one. This is the collapse-resistant construction
//! of ["A Fix for Softmax and Cross-Entropy"](https://jonbarron.info/softmaxfix/), which the probabilities and both
//! losses inherit. [`softmax`](Softmax::softmax) exponentiates these log-probabilities before it replaces invalid rows
//! by NaN, and [`masked_softmax`](Softmax::masked_softmax) then gives unselected classes a zero probability. The NaN
//! of an invalid row is a constant, so the forward-mode tangents of such a row are zero.
//! [`softmax_cross_entropy_with_target_logits`] additionally computes the prediction gradient from the logits'
//! difference before rounding either distribution to probabilities, through a retained custom derivative rule that
//! remains differentiable at higher orders, so nearly matching prediction and target distributions do not cancel. None
//! of these functions is linear, so reverse mode transposes the linearizations of the staged operations. Probability
//! targets are differentiable as well, whereas integer labels, masks, and target logits have structural-zero
//! derivatives.
//!
//! # Example
//!
//! ```rust
//! # use ryft_core::{Array, ProgramError, Softmax};
//! # fn main() -> Result<(), ProgramError> {
//! let logits = Array::vector(vec![1.0f64, 2.0, 3.0])?;
//! let probabilities = logits.softmax(0)?.to_f64s();
//! assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-15);
//! let mask = Array::vector(vec![true, false, true])?;
//! assert_eq!(logits.masked_softmax(&mask, 0)?.to_f64s()[1], 0.0);
//! let loss = logits.softmax_cross_entropy_with_integer_labels(&Array::scalar(2i32)?, 0)?;
//! assert_eq!(loss.to_f64s()[0], -logits.log_softmax(0)?.to_f64s()[2]);
//! # Ok(())
//! # }
//! ```

use ryft_macros::capability;

use crate::arrays::{ArrayIrType, ArrayType, DataType, Dimension};
use crate::axes::{Axes, AxisError};
use crate::contexts::{Domain, StagingContext};
use crate::differentiation::DifferentiableType;
use crate::operations::Capability;
use crate::operations::arithmetic::{Abs, Mul, Neg, Sub};
use crate::operations::collectives::parallel_vary::ManualVariationAlignment;
use crate::operations::comparisons::Compare;
use crate::operations::composites::builders::{Composite, CompositeCallContext, JvpComposite, composite};
use crate::operations::composites::configurations::JvpFromPrimal;
use crate::operations::composites::rules::definitions::{CompositeAttribute, CompositeKey};
use crate::operations::constants::fill_like::FillLike;
use crate::operations::constants::iota_like::IotaLike;
use crate::operations::constants::zero_like::ZeroLike;
use crate::operations::control_flow::select::Select;
use crate::operations::differentiation::stop_gradient::StopGradient;
use crate::operations::exponential::{Exp, ExpM1, Ln1p};
use crate::operations::logical::{And, Or};
use crate::operations::manipulation::broadcasting::BroadcastLike;
use crate::operations::manipulation::conversions::ConvertElementType;
use crate::operations::manipulation::reshaping::Reshape;
use crate::operations::manipulation::transposition::Transpose;
use crate::operations::reductions::{ArgMax, Reduce};
use crate::programs::{ProgramError, TypeError, Typed, Value};
use crate::tracing::{DomainTracer, DomainTracingContext};

/// Capability that provides support for stable softmax normalization and cross-entropy along one or more class axes.
/// `axes` accepts one axis or a list of axes, and negative axes count from the end. Several class axes are normalized
/// jointly, as if they were flattened into one class axis in increasing axis order, which is also the order in which
/// an integer label indexes the classes. Inputs have real floating-point elements, with at least one class along every
/// class axis. Their shapes may have dynamic dimensions when there is a single class axis, whose extents are read when
/// the program runs. A dynamic class axis must have a positive lower bound, so that it is provably non-empty, and
/// several class axes require a static shape. Half-precision and smaller formats use `f32` arithmetic internally;
/// `f64` keeps its precision. Normalization outputs retain the input element type. Logits of negative infinity
/// represent excluded classes. A row containing NaN or positive infinity, or consisting entirely of negative infinity,
/// produces NaNs. A finite singleton has probability one and log-probability zero, subject to the final
/// element-format conversion. Formats that cannot represent an output (e.g., zero or negative log-probabilities in
/// `f8e8m0fnu`) follow [`ConvertElementType`]'s conversion semantics and can produce NaNs.
///
/// The `masked_*` functions take a Boolean `mask` with the logits' shape that selects the classes taking part. A class
/// outside the mask has probability zero and log-probability negative infinity, contributes nothing to a loss, and
/// receives a zero derivative, whatever logit it holds; a row without any selected class has zero probabilities,
/// negative infinite log-probabilities, and a zero loss.
///
/// These functions preserve small losses and derivatives even when the largest probability rounds to one. Computing
/// `log(softmax(logits))` or subtracting a logit from a separately rounded log-sum-exp loses that information.
///
/// Inputs may vary over manual mesh axes, and the outputs vary the same way. Inputs whose sharding records unreduced
/// or reduced mesh axes are rejected, because a non-linear normalization preserves neither partial sums nor zero-filled
/// replicas.
///
/// The universe parameter `T` defaults to the [`Capability`] universe of the implementor, so that homogeneous array
/// values implement this capability for [`ArrayType`] and array IR values implement it for [`ArrayIrType`].
///
/// # Examples
///
/// ```rust
/// # use ryft_core::{Array, ProgramError, Softmax};
/// # fn main() -> Result<(), ProgramError> {
/// let logits = Array::vector(vec![9.0f32, -9.0, -9.0])?;
/// let loss = logits.softmax_cross_entropy_with_integer_labels(&Array::scalar(0i32)?, -1)?;
/// assert!(loss.elements::<f32>()?[0] > 0.0);
/// # Ok(())
/// # }
/// ```
#[capability(projection(ArrayIrType => ArrayType))]
pub trait Softmax<T = <Self as Capability>::Universe>: Capability + Sized {
    /// Returns class probabilities `qᵢ = exp(xᵢ) / ∑ⱼ exp(xⱼ)` for logits `x = self`. The indices range over the
    /// classes along `axes`; all other axes are processed independently. The output has the logits' shape and element
    /// type, and small derivatives survive even when a probability rounds to one. The probabilities are the
    /// exponentials of the log-probabilities of [`Self::log_softmax`]. A logit of negative infinity excludes its class,
    /// which gets probability zero. A row is invalid, and consists of NaNs, if it contains NaN or positive infinity or
    /// if all of its logits are negative infinity, and the forward-mode tangents of an invalid row are zero. Each
    /// operation of the computation is a separate dispatch on an eager backend, so hold a [`SoftmaxComposite`] created
    /// by [`softmax`](fn@softmax) to execute it as one compiled unit there.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for non-real-floating inputs, invalid, duplicate, or possibly empty class axes,
    /// dynamic shapes with several class axes, inputs with unreduced or reduced mesh axes, or an operation binding
    /// failure.
    fn softmax<A: Into<Axes>>(&self, axes: A) -> Result<Self, ProgramError>;

    /// Returns probabilities `qᵢ = exp(xᵢ) / ∑ⱼ∈M exp(xⱼ)` for logits `x = self` and selected classes `i ∈ M`.
    /// Here `M = {j | maskⱼ}` contains the classes selected by the Boolean `mask` along `axes`; other axes are
    /// processed independently. Unselected classes have probability zero; an empty `M` gives zero for the whole row.
    /// The mask must have the logits' shape, and the output keeps the logits' shape and element type.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] under the same conditions as [`Self::softmax`], or when `mask` is not a Boolean
    /// array with the logits' shape.
    fn masked_softmax<A: Into<Axes>>(&self, mask: &Self, axes: A) -> Result<Self, ProgramError>;

    /// Returns log-probabilities `ℓᵢ = xᵢ − ln(∑ⱼ exp(xⱼ))` for logits `x = self`. The indices range over the
    /// classes along `axes`; all other axes are processed independently. The output has the logits' shape and element
    /// type. Computing directly in log space retains small negative log-probabilities that would be lost by taking
    /// the logarithm of a rounded [`Self::softmax`] result.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] under the same conditions as [`Self::softmax`].
    fn log_softmax<A: Into<Axes>>(&self, axes: A) -> Result<Self, ProgramError>;

    /// Returns log-probabilities `ℓᵢ = xᵢ − ln(∑ⱼ∈M exp(xⱼ))` for logits `x = self` and selected classes `i ∈ M`.
    /// Here `M = {j | maskⱼ}` contains the classes selected by the Boolean `mask` along `axes`; other axes are
    /// processed independently. Unselected classes have log-probability `−∞`; an empty `M` gives `−∞` for the whole
    /// row. The mask must have the logits' shape, and the output keeps the logits' shape and element type.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] under the same conditions as [`Self::masked_softmax`].
    fn masked_log_softmax<A: Into<Axes>>(&self, mask: &Self, axes: A) -> Result<Self, ProgramError>;

    /// Returns cross-entropy `L = −∑ᵢ pᵢ ℓᵢ`, where `p = probability_targets` and `ℓ` contains the log-probabilities
    /// of `self` from [`Self::log_softmax`]. The sum ranges over the classes along `axes`, producing one loss for each
    /// combination of remaining indices. The output drops the class axes and keeps the logits' element type. Targets
    /// must have the logits' shape and real floating-point elements; callers supply `pᵢ ≥ 0` with `∑ᵢ pᵢ = 1`. Targets
    /// are converted to the logits' working type, and both inputs are differentiable. For an excluded class,
    /// `0 · (−∞) = 0`, with zero derivative for that zero target. Inputs with different manual variation are aligned
    /// before computing the loss. For targets supplied as logits, use [`softmax_cross_entropy_with_target_logits`] to
    /// retain accurate prediction gradients when the distributions nearly coincide.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] under the same conditions as [`Self::softmax`], or for incompatible target shapes
    /// or element types.
    fn softmax_cross_entropy<A: Into<Axes>>(&self, probability_targets: &Self, axes: A) -> Result<Self, ProgramError>;

    /// Returns masked cross-entropy `L = −∑ᵢ∈M pᵢ ℓᵢ`, where `p = probability_targets` and `ℓ` contains the
    /// log-probabilities of `self` from [`Self::masked_log_softmax`]. The set `M = {i | maskᵢ}` contains the classes
    /// selected by the Boolean `mask` along `axes`; all other axes identify independent losses. Unselected classes
    /// contribute nothing; targets are not renormalized after masking, and an empty `M` gives zero loss. Target
    /// requirements, output shape and element type, and differentiation follow [`Self::softmax_cross_entropy`].
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] under the same conditions as [`Self::softmax_cross_entropy`], or when `mask` is not
    /// a Boolean array with the logits' shape.
    fn masked_softmax_cross_entropy<A: Into<Axes>>(
        &self,
        probability_targets: &Self,
        mask: &Self,
        axes: A,
    ) -> Result<Self, ProgramError>;

    /// Returns the negative log-probability of each labeled class: `L = −ℓ[y]`, where `y` is a class index from
    /// `labels` and `ℓ` contains the log-probabilities of `self` from [`Self::log_softmax`] along `axes`. The output
    /// drops the class axes and keeps the logits' element type. Labels have integer elements and the output shape;
    /// each label indexes the classes flattened along `axes` in increasing axis order. Labels have structural-zero
    /// derivatives; values outside `[0, class_count)` produce NaN. Inputs with different manual variation are
    /// aligned before looking up the labels.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] under the same conditions as [`Self::softmax`], or for incompatible label shapes
    /// or element types.
    fn softmax_cross_entropy_with_integer_labels<A: Into<Axes>>(
        &self,
        labels: &Self,
        axes: A,
    ) -> Result<Self, ProgramError>;

    /// Returns the negative masked log-probability of each labeled class: `L = −ℓ[y]`, where `y` is a class index from
    /// `labels` and `ℓ` contains the log-probabilities of `self` from [`Self::masked_log_softmax`]. Normalization uses
    /// the classes selected by the Boolean `mask` along `axes`; other axes identify independent losses. A valid label
    /// naming an unselected class gives infinite loss; a row with no selected class gives zero loss regardless of its
    /// label. Labels have integer elements and index the classes flattened along `axes` in increasing axis order.
    /// Label shape, output shape and element type, and differentiation follow
    /// [`Self::softmax_cross_entropy_with_integer_labels`].
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] under the same conditions as [`Self::softmax_cross_entropy_with_integer_labels`],
    /// or when `mask` is not a Boolean array with the logits' shape.
    fn masked_softmax_cross_entropy_with_integer_labels<A: Into<Axes>>(
        &self,
        labels: &Self,
        mask: &Self,
        axes: A,
    ) -> Result<Self, ProgramError>;
}

impl<
    V: Value<Type = ArrayType>
        + ZeroLike
        + FillLike
        + IotaLike
        + Neg
        + Sub
        + Mul
        + Exp
        + Ln1p
        + Compare
        + And
        + Select
        + BroadcastLike
        + ConvertElementType
        + Reshape
        + Transpose
        + Reduce
        + ArgMax
        + ManualVariationAlignment,
> Softmax<ArrayType> for V
{
    fn softmax<A: Into<Axes>>(&self, axes: A) -> Result<Self, ProgramError> {
        let (axes, working_type) = validate_normalization("softmax", &self.r#type(), axes.into())?;

        // Keep the exponential widened too as narrowing log-probabilities first would lose their small corrections.
        // Invalid rows (i.e., those with NaN or positive infinity, or with only negative infinity) become NaN only
        // after the exponential, because a backend that compiles the whole computation may not apply `exp` to a
        // constant NaN reliably. The `exp` of XLA's CPU backend returned arbitrary values for one on aarch64 Linux.
        let normalization = FlattenedLogSoftmax::new(self.convert_element_type(working_type)?, &axes)?;
        let probabilities = normalization.log_probabilities.exp()?;
        let output = normalization.finite.select(&probabilities, &normalization.nan)?;
        normalization.flattened.restore(output)?.convert_element_type(self.r#type().data_type())
    }

    fn masked_softmax<A: Into<Axes>>(&self, mask: &Self, axes: A) -> Result<Self, ProgramError> {
        let (axes, working_type) = validate_normalization("masked_softmax", &self.r#type(), axes.into())?;
        validate_normalization_mask("masked_softmax", &self.r#type(), &mask.r#type())?;
        let aligned = V::align_manual_variation(&[self.convert_element_type(working_type)?, mask.clone()])?;
        let mut flattened = FlattenedClassInputs::new(aligned, &axes)?;
        let mask = flattened.inputs.pop().unwrap();
        let input = flattened.inputs.pop().unwrap();

        // Unselected classes are excluded exactly like `-∞` logits, as in `masked_log_softmax`. As in `softmax`, NaN
        // replaces the probabilities of invalid rows only after the exponential, and unselected classes then take a
        // zero probability directly rather than the exponential of a constant `-∞`, which also turns a row without a
        // selected class into zeros.
        let negative_infinity = input.fill_like(f64::NEG_INFINITY)?;
        let normalization = FlattenedLogSoftmax::new(mask.select(&input, &negative_infinity)?, &[flattened.axis])?;
        let probabilities = normalization.log_probabilities.exp()?;
        let probabilities = normalization.finite.select(&probabilities, &normalization.nan)?;
        let output = mask.select(&probabilities, &normalization.zero)?;
        flattened.restore(output)?.convert_element_type(self.r#type().data_type())
    }

    fn log_softmax<A: Into<Axes>>(&self, axes: A) -> Result<Self, ProgramError> {
        let (axes, working_type) = validate_normalization("log_softmax", &self.r#type(), axes.into())?;
        let normalization = FlattenedLogSoftmax::new(self.convert_element_type(working_type)?, &axes)?;
        let output = normalization.finite.select(&normalization.log_probabilities, &normalization.nan)?;
        normalization.flattened.restore(output)?.convert_element_type(self.r#type().data_type())
    }

    fn masked_log_softmax<A: Into<Axes>>(&self, mask: &Self, axes: A) -> Result<Self, ProgramError> {
        let (axes, working_type) = validate_normalization("masked_log_softmax", &self.r#type(), axes.into())?;
        validate_normalization_mask("masked_log_softmax", &self.r#type(), &mask.r#type())?;
        let aligned = V::align_manual_variation(&[self.convert_element_type(working_type)?, mask.clone()])?;
        let mut flattened = FlattenedClassInputs::new(aligned, &axes)?;
        let mask = flattened.inputs.pop().unwrap();
        let input = flattened.inputs.pop().unwrap();

        // Unselected classes are excluded exactly like `-∞` logits, which also discards any NaN they hold. A row
        // without a selected class normalizes to NaNs, which the final selection replaces by `-∞`. The literal is
        // a non-differentiable constant, so it carries the input's placement and variation directly.
        let negative_infinity = input.fill_like(f64::NEG_INFINITY)?;
        let log_probabilities = mask.select(&input, &negative_infinity)?.log_softmax(flattened.axis)?;
        let output = mask.select(&log_probabilities, &negative_infinity)?;
        flattened.restore(output)?.convert_element_type(self.r#type().data_type())
    }

    fn softmax_cross_entropy<A: Into<Axes>>(&self, probability_targets: &Self, axes: A) -> Result<Self, ProgramError> {
        let (axes, working_type) = validate_normalization("softmax_cross_entropy", &self.r#type(), axes.into())?;
        validate_normalization_targets("softmax_cross_entropy", &self.r#type(), &probability_targets.r#type())?;

        // Aligning once here stages a single variation transition instead of one per binary operation below.
        let aligned = V::align_manual_variation(&[
            self.convert_element_type(working_type)?,
            probability_targets.convert_element_type(working_type)?,
        ])?;
        let mut flattened = FlattenedClassInputs::new(aligned, &axes)?;
        let targets = flattened.inputs.pop().unwrap();
        let input = flattened.inputs.pop().unwrap();
        let log_probabilities = input.log_softmax(flattened.axis)?;
        cross_entropy_loss(&targets, &log_probabilities, None, flattened.axis)?
            .convert_element_type(self.r#type().data_type())
    }

    fn masked_softmax_cross_entropy<A: Into<Axes>>(
        &self,
        probability_targets: &Self,
        mask: &Self,
        axes: A,
    ) -> Result<Self, ProgramError> {
        let (axes, working_type) = validate_normalization("masked_softmax_cross_entropy", &self.r#type(), axes.into())?;
        validate_normalization_targets("masked_softmax_cross_entropy", &self.r#type(), &probability_targets.r#type())?;
        validate_normalization_mask("masked_softmax_cross_entropy", &self.r#type(), &mask.r#type())?;
        let aligned = V::align_manual_variation(&[
            self.convert_element_type(working_type)?,
            probability_targets.convert_element_type(working_type)?,
            mask.clone(),
        ])?;
        let mut flattened = FlattenedClassInputs::new(aligned, &axes)?;
        let mask = flattened.inputs.pop().unwrap();
        let targets = flattened.inputs.pop().unwrap();
        let input = flattened.inputs.pop().unwrap();
        let log_probabilities = input.masked_log_softmax(&mask, flattened.axis)?;
        cross_entropy_loss(&targets, &log_probabilities, Some(&mask), flattened.axis)?
            .convert_element_type(self.r#type().data_type())
    }

    fn softmax_cross_entropy_with_integer_labels<A: Into<Axes>>(
        &self,
        labels: &Self,
        axes: A,
    ) -> Result<Self, ProgramError> {
        let function = "softmax_cross_entropy_with_integer_labels";
        let (axes, working_type) = validate_normalization(function, &self.r#type(), axes.into())?;
        validate_normalization_labels(function, &self.r#type(), &labels.r#type(), &axes)?;

        // The class coordinates take the logits' type, including its varying manual axes, so the labels must vary over
        // the same axes before they are broadcast against them, just as a binary capability aligns its inputs before
        // binding. The transition that this stages on the logits, when they are the invariant input, transposes to
        // the cross-device sum that their replicated contributions require.
        let mut aligned = V::align_manual_variation(&[
            self.convert_element_type(working_type)?,
            labels.convert_element_type(DataType::I64)?,
        ])?;
        let labels = aligned.pop().unwrap();
        let mut flattened = FlattenedClassInputs::new(aligned, &axes)?;
        let log_probabilities = flattened.inputs.pop().unwrap().log_softmax(flattened.axis)?;
        cross_entropy_loss_with_integer_labels(&log_probabilities, &labels, None, flattened.axis)?
            .convert_element_type(self.r#type().data_type())
    }

    fn masked_softmax_cross_entropy_with_integer_labels<A: Into<Axes>>(
        &self,
        labels: &Self,
        mask: &Self,
        axes: A,
    ) -> Result<Self, ProgramError> {
        let function = "masked_softmax_cross_entropy_with_integer_labels";
        let (axes, working_type) = validate_normalization(function, &self.r#type(), axes.into())?;
        validate_normalization_labels(function, &self.r#type(), &labels.r#type(), &axes)?;
        validate_normalization_mask(function, &self.r#type(), &mask.r#type())?;
        let mut aligned = V::align_manual_variation(&[
            self.convert_element_type(working_type)?,
            mask.clone(),
            labels.convert_element_type(DataType::I64)?,
        ])?;
        let labels = aligned.pop().unwrap();
        let mut flattened = FlattenedClassInputs::new(aligned, &axes)?;
        let mask = flattened.inputs.pop().unwrap();
        let log_probabilities = flattened.inputs.pop().unwrap().masked_log_softmax(&mask, flattened.axis)?;
        cross_entropy_loss_with_integer_labels(&log_probabilities, &labels, Some(&mask), flattened.axis)?
            .convert_element_type(self.r#type().data_type())
    }
}

/// Name of the [`CompositeKey`]s of the named composites that [`softmax`] creates.
pub const SOFTMAX_COMPOSITE_NAME: &str = "ryft.softmax";

/// Version of the [`CompositeKey`]s of the named composites that [`softmax`] creates. It changes whenever the
/// computation that a released key describes changes.
pub const SOFTMAX_COMPOSITE_VERSION: u32 = 1;

/// Softmax function created by [`softmax`], which calls [`Softmax::softmax`] along fixed class axes as one named
/// composite. The body of the composite is the decomposition of [`Softmax::softmax`] itself, so calls have the same
/// numerical contract and derivatives, including the documented treatment of ties, saturated rows, invalid rows, and
/// narrow formats, and interpreting a call computes exactly what the capability computes. The two forms differ only in
/// how their operations reach a backend:
///
///   - A staged program holds one `composite` instruction for each call, and the calls with equal input types share
///     one body. A backend lowers the body, sharing one function between repeated calls.
///   - A backend that executes eagerly (e.g., the eager XLA backend) runs a whole call as one compiled unit, where the
///     capability dispatches each of the roughly twenty operations of its decomposition separately. The compiled unit
///     rounds like the capability under `jit`, because a backend compiler may fuse the operations and reorder the
///     additions of a sum (e.g., XLA on CPU changes about 1% of the `f32` probabilities of rows with 256 classes
///     by at most 16 units in the last place, with the same error against an `f64` reference).
///   - Differentiation and batching are derived from the body, so no rule is written by hand. Forward and reverse mode
///     differentiate the body in the caller, and batching batches the body structurally.
///
/// Prefer this function where dispatch overhead matters, which mainly means eager execution, and the capability
/// elsewhere. On the eager XLA backend on one CPU device, a call on `f32` logits of shape `[8, 16, 256, 256]` with
/// the classes along the last axis took 5.4 ms against 11.3 ms for the capability (measured on 2026-11-16). Inside a
/// program that is compiled as a whole (e.g., under `jit`), a call lowers to its body and gains little. The capability
/// needs no state and applies to every value that implements it (e.g., array IR values), whereas this function is
/// created for one domain and must be held, because its composite owns the definition and the traced bodies of its
/// calls. For the same reason, the capability cannot route its calls through a composite, since a blanket capability
/// implementation has nowhere to keep one. A new function traces its body again and shares no compiled unit with
/// another one, so create it once and reuse it.
pub struct SoftmaxComposite<D: Domain<Type = ArrayType>>
where
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>,
{
    /// Named composite whose body applies [`Softmax::softmax`] along the class axes of this function.
    composite: Composite<D::Constant, D::Operation, DomainTracer<D>, DomainTracer<D>, JvpFromPrimal>,
}

impl<D: Domain<Type = ArrayType, Constant: 'static, Operation: 'static>> SoftmaxComposite<D>
where
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>,
{
    /// Returns the class probabilities of `logits` along the class axes of this function, as [`Softmax::softmax`]
    /// defines them. The output has the shape and element type of `logits`.
    ///
    /// The domain of `logits` supplies the call context, so this function can be reused with eager and transformed
    /// values that share its constant and operation types.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] under the same conditions as [`Softmax::softmax`], which the output type rule of the
    /// composite checks before the call is staged, or when staging or executing the call fails.
    #[inline]
    pub fn call<
        C: CompositeCallContext<Type = ArrayType, Value = V, Constant = D::Constant, Operation = D::Operation>,
        V: Value<Type = ArrayType, Domain = C>,
    >(
        &self,
        logits: V,
    ) -> Result<V, ProgramError> {
        self.composite.call(logits)
    }
}

/// Creates a softmax function along `axes` for the values of the domain `D`, which calls [`Softmax::softmax`] as one
/// named composite. `axes` accepts one axis or a list of axes, and negative axes count from the end of each input.
/// Refer to [`SoftmaxComposite`] for what the returned function does and for when to prefer it over the [`Softmax`]
/// capability. The [`CompositeKey`] of the composite has the name [`SOFTMAX_COMPOSITE_NAME`] and the version
/// [`SOFTMAX_COMPOSITE_VERSION`], and its `axes` attribute lists the class axes as provided, which together
/// with the input types determines the computation.
///
/// # Example
///
/// ```rust
/// # use ryft_core::{Array, ArrayOperation, EagerContext, Reduce, Softmax, differentiate_at, softmax};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let function = softmax::<EagerContext<Array, ArrayOperation<Array>>>(-1);
/// let logits = Array::vector(vec![9.0f32, -9.0, -9.0])?;
/// assert_eq!(function.call(logits.clone())?, logits.softmax(-1)?);
///
/// // Derivatives are those of the capability, because they are derived from the same decomposition.
/// let gradient = differentiate_at(logits.clone()).gradient(|logits| function.call(logits)?.reduce_max(&[0]))?;
/// let expected = differentiate_at(logits).gradient(|logits| logits.softmax(-1)?.reduce_max(&[0]))?;
/// assert_eq!(gradient, expected);
/// # Ok(())
/// # }
/// ```
pub fn softmax<D: Domain<Type = ArrayType, Constant: 'static, Operation: 'static>>(
    axes: impl Into<Axes>,
) -> SoftmaxComposite<D>
where
    DomainTracer<D>: Softmax,
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>,
{
    let axes = axes.into();
    let key = CompositeKey::new(SOFTMAX_COMPOSITE_NAME, SOFTMAX_COMPOSITE_VERSION).with_attribute(
        "axes",
        CompositeAttribute::Sequence(axes.iter().map(|axis| CompositeAttribute::Integer(axis.value())).collect()),
    );
    let body_axes = axes.clone();
    let composite = composite(move |logits: DomainTracer<D>| logits.softmax(&body_axes))
        .with_named_composite(key, move |logits_type: ArrayType| {
            // The body widens and narrows the element type of its input without changing its shape or placement,
            // so validated logits keep their type.
            validate_normalization("softmax", &logits_type, axes.clone())?;
            Ok(logits_type)
        })
        .with_jvp_from_primal();
    SoftmaxComposite { composite }
}

/// Cross-entropy function created by [`softmax_cross_entropy_with_target_logits`]. Target logits parameterize a
/// fixed distribution and are not differentiated. Prediction derivatives use the logits' difference before rounding
/// probabilities, preserving small gradients when the two distributions nearly match. A retained custom Jacobian Vector
/// Product (JVP) function supplies both differentiation modes and remains differentiable at higher orders. Create the
/// function once and reuse it to share cached rule specializations across calls.
pub struct SoftmaxCrossEntropyWithTargetLogits<D: Domain<Type = ArrayType>>
where
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>,
{
    /// Retained composite whose leading target input is non-differentiated plumbing.
    composite: JvpComposite<D::Constant, D::Operation, (DomainTracer<D>, DomainTracer<D>), DomainTracer<D>>,
}

impl<D: Domain<Type = ArrayType, Constant: 'static, Operation: 'static>> SoftmaxCrossEntropyWithTargetLogits<D>
where
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>,
{
    /// Computes cross-entropy between the fixed distribution from `target_logits` and the predictions from `logits`,
    /// reducing the class axes. Both inputs must have the same real floating-point element type and shape, which
    /// must be static when there are several class axes. Target derivatives are explicitly stopped, so differentiation
    /// over both inputs returns a zero target gradient. Manual variation is aligned before the composite boundary, so
    /// its transpose sums replicated inputs' contributions once.
    ///
    /// The inputs' domain supplies the call context, so this function can be reused with eager and transformed values
    /// that share its constant and operation types.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for incompatible inputs, invalid, duplicate, or empty class axes, unsupported array
    /// metadata, or a failed operation while tracing or evaluating the primal or derivative rule.
    pub fn call<
        C: CompositeCallContext<Type = ArrayType, Value = V, Constant = D::Constant, Operation = D::Operation>,
        V: Value<Type = ArrayType, Domain = C> + ManualVariationAlignment + StopGradient,
    >(
        &self,
        logits: V,
        target_logits: V,
    ) -> Result<V, ProgramError> {
        // Placement is validated before the alignment below, which would otherwise report a `parallel_vary` error
        // for a reduced input instead of this function's own rejection. The primal validates the remaining contract.
        validate_normalization_placement("softmax_cross_entropy_with_target_logits", &logits.r#type())?;
        validate_normalization_placement("softmax_cross_entropy_with_target_logits", &target_logits.r#type())?;
        let target_logits = target_logits.stop_gradient()?;
        let mut inputs = V::align_manual_variation(&[target_logits, logits])?;
        let logits = inputs.pop().unwrap();
        let target_logits = inputs.pop().unwrap();
        self.composite.call((target_logits, logits))
    }
}

/// Creates cross-entropy function with a target distribution supplied as logits rather than rounded probabilities.
/// Each call returns `-sum(softmax(target_logits) * log_softmax(logits), axes)` and removes the class axes, which
/// are normalized jointly as in [`Softmax`]. The inputs must have equal shapes and real floating-point element types,
/// every class axis must be provably non-empty, and several class axes require static shapes. Negative axes count
/// from the end. Computation uses `f32` for narrower inputs and restores the original output element type. Negative
/// infinity can mask classes; NaN, positive infinity, and rows containing only masked logits produce NaNs as in
/// [`Softmax`].
///
/// Near matching distributions, the custom Jacobian-Vector Product (JVP) rule of the returned function computes the
/// probability difference with `exp_m1` and `ln_1p` before rounding either distribution to probabilities. Distant
/// distributions use a direct difference with a correction for its floating-point sum, so the gradient sums to zero
/// up to the rounding of the target probabilities' own sum. A class that both distributions mask contributes nothing
/// to the loss or its derivatives and does not affect the choice between the two formulas, so masked class sets keep
/// the cancellation-resistant gradient; a class that only one of them masks routes its row through the direct
/// difference. Target logits are fixed, including under higher-order differentiation. To differentiate probability
/// targets themselves, use [`Softmax::softmax_cross_entropy`] instead.
///
/// This implements the cancellation-resistant derivative in
/// ["A Fix for Softmax and Cross-Entropy"](https://jonbarron.info/softmaxfix/) as a differentiable Jacobian-Vector
/// Product (JVP), so prediction Hessians remain available. The returned function retains its rules and should be reused
/// across calls. Refer to [`SoftmaxCrossEntropyWithTargetLogits`] for more information. To embed its staged calls and
/// retained rules in a heterogeneous value universe, use
/// [`Program::into_unprojected`](crate::Program::into_unprojected).
///
/// # Example
///
/// ```rust
/// # use ryft_core::{Array, ArrayOperation, EagerContext, differentiate_at, softmax_cross_entropy_with_target_logits};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let loss = softmax_cross_entropy_with_target_logits::<EagerContext<Array, ArrayOperation<Array>>>(-1);
/// let target_logits = Array::vector(vec![2.0f32, 1.0, 0.0])?;
/// let gradient = differentiate_at(target_logits.clone()).with_captures(target_logits)
///     .gradient(|logits, target_logits| loss.call(logits, target_logits))?;
/// assert_eq!(gradient.elements::<f32>()?, vec![0.0f32, 0.0, 0.0]);
/// # Ok(())
/// # }
/// ```
pub fn softmax_cross_entropy_with_target_logits<D: Domain<Type = ArrayType, Constant: 'static, Operation: 'static>>(
    axes: impl Into<Axes>,
) -> SoftmaxCrossEntropyWithTargetLogits<D>
where
    DomainTracer<D>: Abs
        + And
        + BroadcastLike
        + Compare
        + ConvertElementType
        + Exp
        + ExpM1
        + FillLike
        + Ln1p
        + Mul
        + Neg
        + Or
        + Reduce
        + Reshape
        + Select
        + Softmax
        + Sub
        + Transpose,
    DomainTracingContext<D>: StagingContext<Type = ArrayType, Constant = D::Constant, Operation = D::Operation>,
{
    let axes = axes.into();
    let primal_axes = axes.clone();
    SoftmaxCrossEntropyWithTargetLogits {
        composite: composite(move |(target_logits, logits): (DomainTracer<D>, DomainTracer<D>)| {
            let inputs = CrossEntropyInputsWithTargetLogits::new(logits, target_logits, &primal_axes)?;
            let target_probabilities = inputs.target_logits.softmax(inputs.axis)?;
            let log_probabilities = inputs.logits.log_softmax(inputs.axis)?;

            // Avoid multiplying zero target probabilities by masked log-probabilities. This literal has the
            // logits' placement and variation because it is a non-differentiable constant.
            let zero = target_probabilities.fill_like(0.0)?;
            let log_probabilities = target_probabilities.equal(&zero)?.select(&zero, &log_probabilities)?;
            target_probabilities
                .mul(&log_probabilities)?
                .reduce_sum(&[inputs.axis], None)?
                .neg()?
                .convert_element_type(inputs.output_data_type)
        })
        .with_jvp(move |(target_logits, logits), (_, tangent)| {
            let inputs = CrossEntropyInputsWithTargetLogits::new(logits, target_logits, &axes)?;
            let CrossEntropyInputsWithTargetLogits { target_logits, logits, class_axes, axis, output_data_type } =
                inputs;
            let log_probabilities = logits.log_softmax(axis)?;

            // As in `softmax`, the NaN of invalid rows is selected again after the exponential.
            let probabilities = log_probabilities.exp()?;
            let nan = probabilities.fill_like(f64::NAN)?;
            let probabilities = log_probabilities.equal(&log_probabilities)?.select(&probabilities, &nan)?;
            let target_probabilities = target_logits.softmax(axis)?;

            // Avoid multiplying zero target probabilities by masked log-probabilities. This literal has the
            // logits' placement and variation because it is a non-differentiable constant.
            let zero = target_probabilities.fill_like(0.0)?;
            let log_probabilities = target_probabilities.equal(&zero)?.select(&zero, &log_probabilities)?;
            let loss = target_probabilities
                .mul(&log_probabilities)?
                .reduce_sum(&[axis], None)?
                .neg()?
                .convert_element_type(output_data_type)?;

            // Compute the stable probability difference, retaining differentiable dependence on the prediction logits.
            let broadcast_axes = (0..logits.r#type().rank()).filter(|&dimension| dimension != axis).collect::<Vec<_>>();

            // Literals inherit the inputs' placement and variation, and none can carry a tangent.
            let zero = logits.fill_like(0.0)?;
            let one = logits.fill_like(1.0)?;
            let infinity = logits.fill_like(f64::INFINITY)?;
            let negative_infinity = logits.fill_like(f64::NEG_INFINITY)?;

            // A class that both distributions mask has zero probability on both sides, so it contributes nothing to
            // the gradient. Its raw difference is `-∞ - -∞ = NaN`, which must neither take part in the arithmetic
            // nor decide which formula the row uses.
            let masked_target_logits = target_logits.equal(&negative_infinity)?;
            let masked_logits = logits.equal(&negative_infinity)?;
            let excluded = masked_target_logits.and(&masked_logits)?;

            // Broadcast outputs take the shape of the logits, whose class axis they replicate along, and the default
            // layout, like the class coordinates, because the layout of the logits need not apply to another element
            // type. A broadcast keeps the layout of its exemplar only for the same element type, so floating-point
            // values are broadcast like the Boolean mask of the logits and Boolean values like the logits.
            let broadcast = |value: DomainTracer<D>| {
                let exemplar = if value.r#type().data_type() == DataType::Boolean { &logits } else { &masked_logits };
                value.broadcast_like(exemplar, &broadcast_axes)
            };
            let difference = logits.sub(&target_logits)?;
            let finite_difference = difference.abs()?.less_than(&infinity)?;

            // Remove a common offset exactly before weighted centering. Rounded probabilities need not sum to
            // exactly one, so weighting a constant difference directly could otherwise leave a tiny non-zero
            // gradient for equal softmax computations. Only finite differences take part in the offset; a row
            // without any keeps a zero offset, which keeps the discarded branch finite.
            let offset = finite_difference.select(&difference, &negative_infinity)?.reduce_max(&[axis])?;
            let finite_offset = offset.abs()?.less_than(&offset.fill_like(f64::INFINITY)?)?;
            let offset = broadcast(finite_offset.select(&offset, &offset.fill_like(0.0)?)?)?;
            let difference = finite_difference.select(&difference.sub(&offset)?, &zero)?;
            let centered =
                difference.sub(&broadcast(target_probabilities.mul(&difference)?.reduce_sum(&[axis], None)?)?)?;

            // Only close rows need the cancellation-resistant formula. Sanitize its input before expm1, rather than
            // selecting an overflowing result afterward: reverse mode derivatives of an unused infinite branch can
            // otherwise be NaN. The all-finite test routes a class that only one distribution masks through the
            // direct probability difference, while a class that both mask is excluded from the test. Masking the
            // raw differences before reduce_max keeps the discarded branch's higher derivatives finite as well.
            let close = excluded.or(&finite_difference.and(&centered.abs()?.less_than(&one)?)?)?.reduce_all(&[axis])?;
            let close = broadcast(close)?;
            let centered = close.select(&centered, &zero)?;
            let correction =
                broadcast(target_probabilities.mul(&centered.exp_m1()?)?.reduce_sum(&[axis], None)?.ln_1p()?)?;
            let log_ratio = centered.sub(&correction)?;
            let near_difference = target_probabilities.mul(&log_ratio.exp_m1()?)?;
            let direct_difference = probabilities.sub(&target_probabilities)?;
            let near = close.and(&log_ratio.abs()?.less_than(&one)?)?;
            let difference = near.select(&near_difference, &direct_difference)?;
            let residual = broadcast(difference.reduce_sum(&[axis], None)?)?;
            let gradient = difference.sub(&probabilities.mul(&residual)?)?;
            let tangent = tangent.convert_element_type(logits.r#type().data_type())?;
            let mut flattened = FlattenedClassInputs::new(vec![tangent], &class_axes)?;
            let output_tangent = gradient
                .mul(&flattened.inputs.pop().unwrap())?
                .reduce_sum(&[axis], None)?
                .convert_element_type(loss.r#type().tangent()?.data_type())?;
            Ok((loss, output_tangent))
        })
        .with_non_differentiated_count(1)
        .with_name("softmax_cross_entropy_with_target_logits"),
    }
}

/// Array inputs with their class axes flattened for single-axis arithmetic, together with the information needed to
/// restore their original shape and axis order.
struct FlattenedClassInputs<V> {
    /// Flattened inputs, in their original input order.
    inputs: Vec<V>,

    /// Position of the (possibly merged) class axis in the flattened inputs.
    axis: usize,

    /// Inverse permutation and transposed shape that restore the original layout, present for several class axes.
    restoration: Option<(Vec<usize>, Vec<usize>)>,
}

impl<V: Value<Type = ArrayType> + Reshape + Transpose> FlattenedClassInputs<V> {
    /// Creates a new [`FlattenedClassInputs`] instance by flattening the class `axes` of `inputs`. Callers provide at
    /// least one input, a shared shape, and non-empty, distinct axes validated for that shape in increasing order.
    /// Several class axes are moved to the end and merged into one, which requires the shared shape to be static
    /// (refer to [`validate_normalization`]), while a single class axis leaves the inputs unchanged, whatever their
    /// shape.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if a transpose or reshape fails.
    fn new(inputs: Vec<V>, axes: &[usize]) -> Result<Self, ProgramError> {
        if let [axis] = axes {
            return Ok(Self { inputs, axis: *axis, restoration: None });
        }
        let input_type = inputs[0].r#type();
        let rank = input_type.rank();
        let shape = input_type.static_shape().unwrap();
        let permutation = (0..rank).filter(|axis| !axes.contains(axis)).chain(axes.iter().copied()).collect::<Vec<_>>();
        let mut inverse_permutation = vec![0; rank];
        for (position, &axis) in permutation.iter().enumerate() {
            inverse_permutation[axis] = position;
        }
        let transposed_shape = permutation.iter().map(|&axis| shape[axis]).collect::<Vec<_>>();
        let class_axis = rank - axes.len();
        let mut flattened_shape = transposed_shape[..class_axis].to_vec();
        flattened_shape.push(transposed_shape[class_axis..].iter().product());
        let inputs = inputs
            .into_iter()
            .map(|input| input.transpose(permutation.clone())?.reshape(flattened_shape.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { inputs, axis: class_axis, restoration: Some((inverse_permutation, transposed_shape)) })
    }

    /// Restores the original shape and axis order of `value`, an output with the flattened inputs' shape.
    fn restore(&self, value: V) -> Result<V, ProgramError> {
        match &self.restoration {
            None => Ok(value),
            Some((inverse_permutation, transposed_shape)) => {
                value.reshape(transposed_shape.clone())?.transpose(inverse_permutation.clone())
            }
        }
    }
}

/// Log-probabilities of [`Softmax::log_softmax`] along one flattened class axis before invalid rows (i.e., those
/// that contain NaN or positive infinity, or only negative infinity) are replaced by NaN, together with what the
/// normalizations need to finish them. [`Softmax::log_softmax`] replaces those rows right away, whereas
/// [`Softmax::softmax`] and [`Softmax::masked_softmax`] replace them only after the exponential.
struct FlattenedLogSoftmax<V> {
    /// Flattened class axes of the logits, which restore the original shape and axis order of an output. Its inputs
    /// have been taken.
    flattened: FlattenedClassInputs<V>,

    /// Log-probabilities with the flattened shape, which are meaningless in the rows where [`Self::finite`] is false.
    log_probabilities: V,

    /// Boolean array with the flattened shape that is false in every row whose logits contain NaN or positive
    /// infinity or consist entirely of negative infinity.
    finite: V,

    /// Zero with the flattened shape and the working element type.
    zero: V,

    /// NaN with the flattened shape and the working element type.
    nan: V,
}

impl<
    V: Value<Type = ArrayType>
        + ZeroLike
        + FillLike
        + IotaLike
        + Sub
        + Exp
        + Ln1p
        + Compare
        + Select
        + BroadcastLike
        + Reshape
        + Transpose
        + Reduce
        + ArgMax,
> FlattenedLogSoftmax<V>
{
    /// Creates a new [`FlattenedLogSoftmax`] instance by flattening the class `axes` of `input` and normalizing it
    /// along the flattened class axis. Callers provide logits in working precision and class axes validated by
    /// [`validate_normalization`].
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] if one of the staged operations fails.
    fn new(input: V, axes: &[usize]) -> Result<Self, ProgramError> {
        let mut flattened = FlattenedClassInputs::new(vec![input], axes)?;
        let input = flattened.inputs.pop().unwrap();
        let axis = flattened.axis;
        let pivot = input.argmax_with_index_data_type(axis, DataType::I64)?;
        let mask = one_hot_mask(&input, &pivot, axis)?;
        let zero = input.zero_like()?;
        let pivot_value = mask.select(&input, &zero)?.reduce_sum(&[axis], None)?;
        let output_axes = (0..input.r#type().rank()).filter(|&index| index != axis).collect::<Vec<_>>();
        let pivot_value = pivot_value.broadcast_like(&input, &output_axes)?;

        // The pivot must be a constant zero rather than `input[pivot] - input[pivot]`: the latter permits an automatic
        // differentiation implementation to subtract two rounded coefficients and erase its small gradient. Selecting
        // one index also preserves the full derivative at ties, unlike treating every maximum as a constant zero.
        let shifted = mask.select(&zero, &input.sub(&pivot_value)?)?;
        let tail = mask.select(&zero, &shifted.exp()?)?.reduce_sum(&[axis], None)?;
        let correction = tail.ln_1p()?.broadcast_like(&input, &output_axes)?;
        let log_probabilities = shifted.sub(&correction)?;

        // A singleton still follows the documented non-finite semantics. The finite test also propagates a NaN
        // chosen by argmax without relying on arithmetic in an otherwise excluded slot.
        let finite = pivot_value.sub(&pivot_value)?.equal(&zero)?;
        let nan = input.fill_like(f64::NAN)?;
        Ok(Self { flattened, log_probabilities, finite, zero, nan })
    }
}

/// Validated target and prediction logits for [`softmax_cross_entropy_with_target_logits`] and its Jacobian-Vector
/// Product (JVP). Both use `f64` for `f64` inputs and `f32` otherwise, with class axes combined into one. Original
/// axes and element type are retained for preparing tangents and restoring the loss's element type.
struct CrossEntropyInputsWithTargetLogits<V> {
    /// Target logits in working precision, with the class axes combined into the axis at [`Self::axis`].
    target_logits: V,

    /// Prediction logits in working precision, with the class axes combined into the axis at [`Self::axis`].
    logits: V,

    /// Zero-based class-axis indices in the original input shape, sorted in increasing order.
    class_axes: Vec<usize>,

    /// Index of the single class axis in the prepared logits, which combines the original [`Self::class_axes`].
    axis: usize,

    /// Original element [`DataType`] of both inputs, used to convert the loss back from working precision.
    output_data_type: DataType,
}

impl<V: Value<Type = ArrayType> + ConvertElementType + Reshape + Transpose> CrossEntropyInputsWithTargetLogits<V> {
    /// Creates a new [`CrossEntropyInputsWithTargetLogits`] instance by validating `logits` and `target_logits`,
    /// widening them to working precision, and flattening their class `axes`.
    ///
    /// # Errors
    ///
    /// Returns a [`ProgramError`] for incompatible logits, invalid class axes or placement, or a failed conversion,
    /// transpose, or reshape.
    fn new(logits: V, target_logits: V, axes: &Axes) -> Result<Self, ProgramError> {
        let logits_type = logits.r#type();
        let target_logits_type = target_logits.r#type();
        if logits_type.shape() != target_logits_type.shape()
            || logits_type.data_type() != target_logits_type.data_type()
        {
            return Err(TypeError::invalid(
                "`softmax_cross_entropy_with_target_logits` requires logits and target logits \
                 with the same shape and element type",
            )
            .into());
        }
        let (class_axes, working_data_type) =
            validate_normalization("softmax_cross_entropy_with_target_logits", &logits_type, axes.clone())?;
        validate_normalization_placement("softmax_cross_entropy_with_target_logits", &target_logits_type)?;
        let output_data_type = logits_type.data_type();
        let mut flattened = FlattenedClassInputs::new(
            vec![
                target_logits.convert_element_type(working_data_type)?,
                logits.convert_element_type(working_data_type)?,
            ],
            &class_axes,
        )?;
        let logits = flattened.inputs.pop().unwrap();
        let target_logits = flattened.inputs.pop().unwrap();
        Ok(Self { target_logits, logits, class_axes, axis: flattened.axis, output_data_type })
    }
}

/// Validates the logits contract shared by every normalization entry point and returns the normalized class axes in
/// increasing order with the arithmetic data type: `f64` keeps its precision and every other real floating-point
/// format computes in `f32`. Diagnostics name `function`, the public entry point being validated.
fn validate_normalization(
    function: &str,
    input_type: &ArrayType,
    axes: Axes,
) -> Result<(Vec<usize>, DataType), ProgramError> {
    let rank = input_type.rank();
    let mut axes = axes.normalize(rank).map_err(|error| match error {
        AxisError::OutOfBounds { axis, rank } => {
            TypeError::invalid(format!("`{function}` axis {axis} is out of bounds for rank {rank}"))
        }
        AxisError::DuplicateAxis { axis } => {
            TypeError::invalid(format!("`{function}` axes contain duplicate axis {axis}"))
        }
        AxisError::DuplicateAxisName { name } => {
            TypeError::invalid(format!("`{function}` axes contain duplicate axis name `{name}`"))
        }
        AxisError::EmptyAxisName => TypeError::invalid(format!("`{function}` axis name cannot be empty")),
        AxisError::UnboundAxisName { name } => {
            TypeError::invalid(format!("`{function}` axis name `{name}` is not bound by any enclosing transform"))
        }
    })?;

    if axes.is_empty() {
        return Err(TypeError::invalid(format!("`{function}` requires at least one class axis")).into());
    }

    axes.sort_unstable();

    if !input_type.data_type().is_floating_point() {
        return Err(TypeError::invalid(format!("`{function}` requires real floating-point logits")).into());
    }

    validate_normalization_placement(function, input_type)?;

    // Every class axis must be provably non-empty. A static extent proves that directly, and a dynamic extent proves
    // it through the lower bound of its dimension, because its runtime value is not available here.
    for &axis in &axes {
        match input_type.dimension(axis) {
            Dimension::Static(0) => {
                return Err(TypeError::invalid(format!("`{function}` requires a non-empty class axis")).into());
            }
            dimension @ Dimension::Dynamic(_) if dimension.bounds().contains(0) => {
                return Err(TypeError::invalid(format!(
                    "`{function}` requires a non-empty class axis but class axis {axis} has size `{dimension}`, \
                     whose lower bound is zero",
                ))
                .into());
            }
            _ => {}
        }
    }

    // Several class axes are merged by a reshape to a static shape (refer to `FlattenedClassInputs`).
    if axes.len() > 1 && input_type.static_shape().is_none() {
        return Err(
            TypeError::invalid(format!("`{function}` over several class axes requires a static input shape")).into()
        );
    }

    let r#type = if input_type.data_type() == DataType::F64 { DataType::F64 } else { DataType::F32 };
    Ok((axes, r#type))
}

/// Rejects inputs with partial sums or zero-filled replicas across mesh axes, which non-linear normalization cannot
/// preserve. Diagnostics name `function`, the public entry point being validated.
fn validate_normalization_placement(function: &str, input_type: &ArrayType) -> Result<(), ProgramError> {
    if !input_type.unreduced_axes().is_empty() || !input_type.reduced_axes().is_empty() {
        return Err(TypeError::invalid(format!("`{function}` does not support unreduced or reduced inputs")).into());
    }
    Ok(())
}

/// Validates that `mask_type` is a Boolean array with the logits' shape and a supported placement.
fn validate_normalization_mask(
    function: &str,
    input_type: &ArrayType,
    mask_type: &ArrayType,
) -> Result<(), ProgramError> {
    if mask_type.shape() != input_type.shape() || mask_type.data_type() != DataType::Boolean {
        return Err(
            TypeError::invalid(format!("`{function}` mask must be a Boolean array with the logits' shape")).into()
        );
    }
    validate_normalization_placement(function, mask_type)
}

/// Validates that `targets_type` is a real floating-point array with the logits' shape and a supported placement.
fn validate_normalization_targets(
    function: &str,
    input_type: &ArrayType,
    targets_type: &ArrayType,
) -> Result<(), ProgramError> {
    if targets_type.shape() != input_type.shape() || !targets_type.data_type().is_floating_point() {
        return Err(TypeError::invalid(format!(
            "`{function}` probability targets must have the logits' shape and real floating-point elements",
        ))
        .into());
    }
    validate_normalization_placement(function, targets_type)
}

/// Validates that `labels_type` is an integer array with the logits' shape without the class `axes`
/// and a supported placement.
fn validate_normalization_labels(
    function: &str,
    input_type: &ArrayType,
    labels_type: &ArrayType,
    axes: &[usize],
) -> Result<(), ProgramError> {
    let expected_shape = input_type
        .shape()
        .dimensions()
        .iter()
        .enumerate()
        .filter(|(index, _)| !axes.contains(index))
        .map(|(_, dimension)| dimension.clone())
        .collect::<Vec<_>>();
    if labels_type.shape().dimensions() != expected_shape || !labels_type.data_type().is_integer() {
        return Err(TypeError::invalid(format!(
            "`{function}` labels must have the logits' shape with the class axes removed and integer elements",
        ))
        .into());
    }
    validate_normalization_placement(function, labels_type)
}

/// Reduces `targets` and precomputed `log_probabilities` over the single class `axis` to compute
/// [`Softmax::softmax_cross_entropy`]. With `mask`, log-probabilities must already be normalized over that mask as in
/// [`Softmax::masked_log_softmax`]; the loss follows [`Softmax::masked_softmax_cross_entropy`]. The caller supplies
/// validated, aligned inputs with targets and log-probabilities in working precision.
fn cross_entropy_loss<
    V: Value<Type = ArrayType> + ZeroLike + FillLike + Neg + Mul + Compare + And + Select + Reduce,
>(
    targets: &V,
    log_probabilities: &V,
    mask: Option<&V>,
    axis: usize,
) -> Result<V, ProgramError> {
    let zero = targets.zero_like()?;
    let negative_infinity = log_probabilities.fill_like(f64::NEG_INFINITY)?;
    let excluded_zero = targets.equal(&zero)?.and(&log_probabilities.equal(&negative_infinity)?)?;
    let log_probabilities = excluded_zero.select(&zero, log_probabilities)?;

    // Mask the coefficient before multiplication so the target pullback cannot multiply a zero cotangent by an
    // excluded negative infinite log-probability. The final selection also excludes non-finite target payloads.
    let log_probabilities = match mask {
        Some(mask) => mask.select(&log_probabilities, &zero)?,
        None => log_probabilities,
    };

    let terms = targets.mul(&log_probabilities)?;
    let terms = match mask {
        Some(mask) => mask.select(&terms, &zero)?,
        None => terms,
    };
    terms.reduce_sum(&[axis], None)?.neg()
}

/// Selects each label's negative log-probability along `axis`, with the invalid-label
/// and empty-mask behavior of [`Softmax::softmax_cross_entropy_with_integer_labels`] and
/// [`Softmax::masked_softmax_cross_entropy_with_integer_labels`]. The caller supplies validated, aligned inputs,
/// `i64` labels, and log-probabilities computed in working precision over the same optional `mask`.
fn cross_entropy_loss_with_integer_labels<
    V: Value<Type = ArrayType>
        + ZeroLike
        + FillLike
        + IotaLike
        + Neg
        + Compare
        + Select
        + BroadcastLike
        + ConvertElementType
        + Reduce,
>(
    log_probabilities: &V,
    labels: &V,
    mask: Option<&V>,
    axis: usize,
) -> Result<V, ProgramError> {
    let label_mask = one_hot_mask(log_probabilities, labels, axis)?;
    let loss = label_mask
        .select(log_probabilities, &log_probabilities.zero_like()?)?
        .reduce_sum(&[axis], None)?
        .neg()?;
    let valid = label_mask
        .convert_element_type(DataType::I64)?
        .reduce_sum(&[axis], None)?
        .greater_than(&labels.zero_like()?)?;
    let nan = loss.fill_like(f64::NAN)?;
    let loss = valid.select(&loss, &nan)?;
    match mask {
        Some(mask) => mask.reduce_any(&[axis])?.select(&loss, &loss.zero_like()?),
        None => Ok(loss),
    }
}

/// Builds a Boolean mask with `input`'s shape, selecting the class named by `indices` in each row along `axis`.
/// The `indices` have `i64` elements and the input shape with `axis` removed; out-of-range indices select nothing.
/// The mask preserves the input's placement and manual variation. Indices must already vary over the input's manual
/// axes.
fn one_hot_mask<V: Value<Type = ArrayType> + IotaLike + Compare + BroadcastLike>(
    input: &V,
    indices: &V,
    axis: usize,
) -> Result<V, ProgramError> {
    // Coordinates are non-differentiable constants, so they can carry the input's variation directly. No skipped
    // `parallel_vary` transpose is needed for these constants. They take the input's runtime shape and the default
    // layout, because the input's layout need not apply to their element type.
    let coordinates = input.iota_like(axis, DataType::I64)?;
    let output_axes = (0..input.r#type().rank()).filter(|&index| index != axis).collect::<Vec<_>>();
    coordinates.equal(&indices.broadcast_like(&coordinates, &output_axes)?)
}

#[cfg(test)]
mod tests {
    use approx::assert_abs_diff_eq;
    use indoc::indoc;
    use pretty_assertions::assert_eq;

    use crate::arrays::{
        Array, ArrayIrOperation, ArrayIrValue, ArrayOperation, Dimension, DimensionBounds, DimensionVariable, Layout,
        LogicalMesh, MeshAxis, MeshAxisType, Shape, Sharding, ShardingDimension, StridedLayout, bf16, f8e4m3fn,
        f8e8m0fnu, f16,
    };
    use crate::axes::NamedAxis;
    use crate::batching::{BatchAxis, batch};
    use crate::contexts::{EagerContext, ProjectedContext};
    use crate::differentiation::differentiate_at;
    use crate::macros::check_gradient;
    use crate::operations::manipulation::reshaping::Reshape;
    use crate::operations::manipulation::slicing::Slice;
    use crate::operations::sharding::shard_map::{ShardMapOptions, shard_map};
    use crate::partial::{
        PartialEvaluationContext, PartialEvaluationOutput, PartialEvaluationValue, PartialTracer, PartialValue,
    };
    use crate::programs::{ProjectedValue, ValueProjection};
    use crate::tracing::{Trace, TracingContext};

    use super::*;

    /// Eager array domain used to trace, partially evaluate, and execute the staged programs.
    type ArrayContext = EagerContext<Array, ArrayOperation<Array>>;

    /// Eager array IR domain, whose `shard_map` invocations the reference emulation executes device by device.
    type ArrayIrContext = EagerContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>;

    /// Tracing context of [`ArrayIrContext`], whose array projections are the input leaves of `shard_map`.
    type ArrayIrTracingContext = TracingContext<ArrayIrValue<Array>, ArrayIrOperation<Array>>;

    /// Returns the array held by an array IR value.
    fn array(value: ArrayIrValue<Array>) -> Array {
        let ArrayIrValue::Array(array) = value else { panic!("expected an array") };
        array
    }

    /// Returns a mesh with one manual axis `x` of size two, with the varying and invariant versions of `type` on it.
    fn manual_types(r#type: ArrayType) -> (LogicalMesh, ArrayType, ArrayType) {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let rank = r#type.rank();
        let invariant = r#type.clone().with_sharding(Sharding::replicated(mesh.clone(), rank)).unwrap();
        let varying = r#type
            .with_sharding(Sharding::replicated(mesh.clone(), rank).with_varying_manual_axes(["x"]).unwrap())
            .unwrap();
        (mesh, varying, invariant)
    }

    /// Returns the type and the logical bytes of `array`, which identify it bit for bit, unlike its [`PartialEq`]
    /// implementation, under which NaNs compare unequal.
    fn bits(array: &Array) -> (ArrayType, Vec<u8>) {
        (array.r#type().into_owned(), array.logical_bytes())
    }

    #[test]
    fn test_softmax() {
        let input = Array::vector(vec![1.0f64, 2.0, 3.0]).unwrap();
        let actual = input.softmax(-1).unwrap().elements::<f64>().unwrap();
        let denominator = 1.0 + (-1.0f64).exp() + (-2.0f64).exp();
        assert_abs_diff_eq!(actual[0], (-2.0f64).exp() / denominator, epsilon = 1e-15);
        assert_abs_diff_eq!(actual[1], (-1.0f64).exp() / denominator, epsilon = 1e-15);
        assert_abs_diff_eq!(actual[2], 1.0 / denominator, epsilon = 1e-15);
        assert_eq!(
            Array::scalar(1.0f32).unwrap().reshape([1]).unwrap().softmax(0),
            Ok(Array::vector(vec![1.0f32]).unwrap()),
        );
        assert_eq!(
            Array::matrix(0, 2, Vec::<f32>::new()).unwrap().softmax(1),
            Ok(Array::matrix(0, 2, Vec::<f32>::new()).unwrap()),
        );

        // The array IR universe projects to the same contract, including the singleton and empty edge cases.
        let array_ir = ArrayIrValue::Array(input.clone());
        assert_eq!(array_ir.softmax(0), Ok(ArrayIrValue::Array(input.softmax(0).unwrap())));
        assert_eq!(
            ArrayIrValue::Array(Array::vector(vec![1.0f32]).unwrap()).softmax(0),
            Ok(ArrayIrValue::Array(Array::vector(vec![1.0f32]).unwrap())),
        );
        assert_eq!(
            ArrayIrValue::Array(Array::matrix(0, 2, Vec::<f32>::new()).unwrap()).softmax(1),
            Ok(ArrayIrValue::Array(Array::matrix(0, 2, Vec::<f32>::new()).unwrap())),
        );
        assert_eq!(
            ArrayIrValue::Array(Array::vector(Vec::<f32>::new()).unwrap()).softmax(0),
            Err(ProgramError::Type(TypeError::invalid("`softmax` requires a non-empty class axis"))),
        );
    }

    #[test]
    fn test_softmax_multiple_axes() {
        // Several class axes normalize jointly: every group of elements that share the remaining coordinates sums to
        // one, and normalizing over every axis sums the whole array to one.
        let values = (0..12).map(|index| (index as f64) * 0.3 - 1.0).collect::<Vec<_>>();
        let input = Array::from_elements(ArrayType::new_static(DataType::F64, [2, 3, 2]), &values).unwrap();
        let output = input.softmax([0, 2]).unwrap();
        assert_eq!(output.r#type().into_owned(), ArrayType::new_static(DataType::F64, [2, 3, 2]));
        let output = output.to_f64s();
        for row in 0..3 {
            let group = [(0, 0), (0, 1), (1, 0), (1, 1)]
                .map(|(outer_class, inner_class)| (outer_class * 3 + row) * 2 + inner_class);
            let denominator = group.iter().map(|&index| values[index].exp()).sum::<f64>();
            for index in group {
                assert_abs_diff_eq!(output[index], values[index].exp() / denominator, epsilon = 1e-15);
            }
        }
        assert_abs_diff_eq!(input.softmax([0, 1, 2]).unwrap().to_f64s().iter().sum::<f64>(), 1.0, epsilon = 1e-15);
        assert_eq!(input.softmax([-1, -3]), Ok(input.softmax([0, 2]).unwrap()));
        assert_eq!(input.softmax(vec![2usize]), Ok(input.softmax(2).unwrap()));
    }

    #[test]
    fn test_softmax_narrow_inputs() {
        let correction = (-8.0f32).exp().ln_1p();
        let output = Array::vector(vec![f16::from_f32(4.0), f16::from_f32(-4.0)]).unwrap().softmax(0).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayType::new_static(DataType::F16, [2]));
        assert_eq!(
            output.elements::<f16>(),
            Ok(vec![f16::from_f32((-correction).exp()), f16::from_f32((-8.0 - correction).exp())]),
        );
        let output = Array::vector(vec![f8e4m3fn::from_f64(0.0).unwrap(); 2]).unwrap().softmax(0).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayType::new_static(DataType::F8E4M3FN, [2]));
        assert_eq!(output.logical_bytes(), vec![0x30, 0x30]);

        // Exponent-only formats retain a representable singleton probability.
        let input = Array::vector(vec![f8e8m0fnu::from_f64(1.0).unwrap()]).unwrap();
        assert_eq!(input.softmax(0).unwrap().logical_bytes(), vec![0x7f]);
    }

    #[test]
    fn test_softmax_validation() {
        assert_eq!(
            Array::vector(vec![1i32]).unwrap().softmax(0),
            Err(ProgramError::Type(TypeError::invalid("`softmax` requires real floating-point logits"))),
        );
        assert_eq!(
            Array::vector(Vec::<f32>::new()).unwrap().softmax(0),
            Err(ProgramError::Type(TypeError::invalid("`softmax` requires a non-empty class axis"))),
        );
        assert_eq!(
            Array::vector(vec![1.0f32]).unwrap().softmax(1),
            Err(ProgramError::Type(TypeError::invalid("`softmax` axis 1 is out of bounds for rank 1"))),
        );
        let dynamic = ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::unbounded()))]),
        );
        assert_eq!(
            ArrayContext::trace(|input| input.softmax(0), dynamic).map(|(output_type, _)| output_type),
            Err(ProgramError::Type(TypeError::invalid(
                "`softmax` requires a non-empty class axis but class axis 0 has size `n`, whose lower bound is zero",
            ))),
        );

        // Several class axes are merged through a static reshape, so they reject dynamic shapes.
        let dynamic = ArrayType::new(
            DataType::F32,
            Shape::new(vec![
                Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::positive(None).unwrap())),
                2.into(),
            ]),
        );
        assert_eq!(
            ArrayContext::trace(|input| input.softmax([0, 1]), dynamic).map(|(output_type, _)| output_type),
            Err(ProgramError::Type(TypeError::invalid(
                "`softmax` over several class axes requires a static input shape",
            ))),
        );
        let (mesh, _, _) = manual_types(ArrayType::new_static(DataType::F32, [2]));
        let reduced = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh.clone(), 1).with_reduced_axes(["x"]).unwrap())
            .unwrap();
        assert_eq!(
            ArrayContext::trace(|input| input.softmax(0), reduced).map(|(output_type, _)| output_type),
            Err(ProgramError::Type(TypeError::invalid("`softmax` does not support unreduced or reduced inputs"))),
        );
        let unreduced = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh, 1).with_unreduced_axes(["x"]).unwrap())
            .unwrap();
        assert_eq!(
            ArrayContext::trace(|input| input.softmax(0), unreduced).map(|(output_type, _)| output_type),
            Err(ProgramError::Type(TypeError::invalid("`softmax` does not support unreduced or reduced inputs"))),
        );
        let input = Array::matrix(2, 2, vec![0.0f32; 4]).unwrap();
        assert_eq!(
            input.softmax([0, 0]),
            Err(ProgramError::Type(TypeError::invalid("`softmax` axes contain duplicate axis 0"))),
        );
        assert_eq!(
            input.softmax(Vec::<usize>::new()),
            Err(ProgramError::Type(TypeError::invalid("`softmax` requires at least one class axis"))),
        );
        assert_eq!(
            Array::matrix(2, 0, Vec::<f32>::new()).unwrap().softmax([0, 1]),
            Err(ProgramError::Type(TypeError::invalid("`softmax` requires a non-empty class axis"))),
        );
    }

    #[test]
    fn test_softmax_staging() {
        // Narrow formats widen to `f32` before the normalization and narrow its exponential only at the end.
        let (_, program) =
            ArrayContext::trace(|input| input.softmax(0), ArrayType::new_static(DataType::BF16, [2])).unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
            lambda %0:bf16[2] .
            let %1:f32[2] = convert_element_type [data_type=f32] %0
                %2:i64[] = argmax [axis=0, index_data_type=i64] %1
                %3:i64[2] = iota [type=i64[2], dimension=0]
                %4:i64[2] = broadcast [output_type=i64[2], output_axes=[]] %2
                %5:bool[2] = compare [direction=Equal] %3 %4
                %6:f32[2] = zero [type=f32[2]]
                %7:f32[2] = select %5 %1 %6
                %8:f32[] = reduce [kind=sum, axes=[0]] %7
                %9:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %8
                %10:f32[2] = sub %1 %9
                %11:f32[2] = select %5 %6 %10
                %12:f32[2] = exp %11
                %13:f32[2] = select %5 %6 %12
                %14:f32[] = reduce [kind=sum, axes=[0]] %13
                %15:f32[] = ln_1p %14
                %16:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %15
                %17:f32[2] = sub %11 %16
                %18:f32[2] = sub %9 %9
                %19:bool[2] = compare [direction=Equal] %18 %6
                %20:f32[] = constant [value=NaN]
                %21:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %20
                %22:f32[2] = exp %17
                %23:f32[2] = select %19 %22 %21
                %24:bf16[2] = convert_element_type [data_type=bf16] %23
            in (%24)
        "}
            .trim_end(),
        );
        let input = Array::vector(vec![bf16::from_f32(4.0), bf16::from_f32(-4.0)]).unwrap();
        assert_eq!(program.interpret(input.clone()), Ok(input.softmax(0).unwrap()));
    }

    #[test]
    fn test_softmax_staging_sharded_class_axis() {
        // A class axis sharded over an explicit mesh axis stays sharded in the output: the argmax and the sums drop
        // the sharded axis and leave the cross-shard combination to the backend partitioner, and the broadcasts and
        // coordinates restore the input's placement.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("d", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharded = ArrayType::new_static(DataType::F32, [4])
            .with_sharding(Sharding::new(mesh, vec![ShardingDimension::sharded(["d"])]).unwrap())
            .unwrap();
        let (output_type, program) = ArrayContext::trace(|input| input.softmax(0), sharded.clone()).unwrap();
        assert_eq!(output_type, sharded);
        assert_eq!(
            program.to_string(),
            indoc! {"
            lambda %0:f32[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}] .
            let %1:i64[][sharding={mesh<['d'=2:explicit]>, []}] = argmax [axis=0, index_data_type=i64] %0
                %2:i64[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}] = \
                    iota [type=i64[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}], dimension=0]
                %3:i64[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}] = \
                    broadcast [output_type=i64[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}], output_axes=[]] %1
                %4:bool[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}] = compare [direction=Equal] %2 %3
                %5:f32[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}] = \
                    zero [type=f32[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}]]
                %6:f32[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}] = select %4 %0 %5
                %7:f32[][sharding={mesh<['d'=2:explicit]>, []}] = reduce [kind=sum, axes=[0]] %6
                %8:f32[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}] = \
                    broadcast [output_type=f32[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}], output_axes=[]] %7
                %9:f32[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}] = sub %0 %8
                %10:f32[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}] = select %4 %5 %9
                %11:f32[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}] = exp %10
                %12:f32[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}] = select %4 %5 %11
                %13:f32[][sharding={mesh<['d'=2:explicit]>, []}] = reduce [kind=sum, axes=[0]] %12
                %14:f32[][sharding={mesh<['d'=2:explicit]>, []}] = ln_1p %13
                %15:f32[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}] = \
                    broadcast [output_type=f32[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}], output_axes=[]] %14
                %16:f32[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}] = sub %10 %15
                %17:f32[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}] = sub %8 %8
                %18:bool[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}] = compare [direction=Equal] %17 %5
                %19:f32[][sharding={mesh<['d'=2:explicit]>, []}] = constant [value=NaN]
                %20:f32[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}] = \
                    broadcast [output_type=f32[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}], output_axes=[]] %19
                %21:f32[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}] = exp %16
                %22:f32[4][sharding={mesh<['d'=2:explicit]>, [{'d'}]}] = select %18 %21 %20
            in (%22)
        "}
            .trim_end(),
        );
    }

    #[test]
    fn test_softmax_staging_multiple_axes() {
        // Several class axes move to the end and merge into one class axis for the single-axis arithmetic, and the
        // output restores the input layout.
        let (_, program) =
            ArrayContext::trace(|input| input.softmax([0, 2]), ArrayType::new_static(DataType::F32, [2, 3, 2]))
                .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
            lambda %0:f32[2, 3, 2] .
            let %1:f32[3, 2, 2] = transpose [permutation=[1, 0, 2]] %0
                %2:f32[3, 4] = reshape [shape=[3, 4]] %1
                %3:i64[3] = argmax [axis=1, index_data_type=i64] %2
                %4:i64[3, 4] = iota [type=i64[3, 4], dimension=1]
                %5:i64[3, 4] = broadcast [output_type=i64[3, 4], output_axes=[0]] %3
                %6:bool[3, 4] = compare [direction=Equal] %4 %5
                %7:f32[3, 4] = zero [type=f32[3, 4]]
                %8:f32[3, 4] = select %6 %2 %7
                %9:f32[3] = reduce [kind=sum, axes=[1]] %8
                %10:f32[3, 4] = broadcast [output_type=f32[3, 4], output_axes=[0]] %9
                %11:f32[3, 4] = sub %2 %10
                %12:f32[3, 4] = select %6 %7 %11
                %13:f32[3, 4] = exp %12
                %14:f32[3, 4] = select %6 %7 %13
                %15:f32[3] = reduce [kind=sum, axes=[1]] %14
                %16:f32[3] = ln_1p %15
                %17:f32[3, 4] = broadcast [output_type=f32[3, 4], output_axes=[0]] %16
                %18:f32[3, 4] = sub %12 %17
                %19:f32[3, 4] = sub %10 %10
                %20:bool[3, 4] = compare [direction=Equal] %19 %7
                %21:f32[] = constant [value=NaN]
                %22:f32[3, 4] = broadcast [output_type=f32[3, 4], output_axes=[]] %21
                %23:f32[3, 4] = exp %18
                %24:f32[3, 4] = select %20 %23 %22
                %25:f32[3, 2, 2] = reshape [shape=[3, 2, 2]] %24
                %26:f32[2, 3, 2] = transpose [permutation=[1, 0, 2]] %25
            in (%26)
        "}
            .trim_end(),
        );
        let values = (0..12).map(|index| (index as f32) * 0.3 - 1.0).collect::<Vec<_>>();
        let input = Array::from_elements(ArrayType::new_static(DataType::F32, [2, 3, 2]), &values).unwrap();
        assert_eq!(program.interpret(input.clone()), Ok(input.softmax([0, 2]).unwrap()));
    }

    #[test]
    fn test_softmax_staging_dynamic_shapes() {
        let batch = DimensionVariable::new("batch", DimensionBounds::non_negative(Some(8)).unwrap());
        let classes = DimensionVariable::new("classes", DimensionBounds::positive(Some(8)).unwrap());

        // A dynamic class axis is only known when the program runs, so the class coordinates, the literals, and the
        // broadcasts along the class axis all take their shape from the logits.
        let r#type = ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Dynamic(batch.clone()), Dimension::Dynamic(classes)]),
        );
        let (output_type, program) = ArrayContext::trace(|input| input.softmax(1), r#type.clone()).unwrap();
        assert_eq!(output_type, r#type);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[batch, classes] .
                let %1:i64[batch] = argmax [axis=1, index_data_type=i64] %0
                    %2:i64[batch, classes] = iota_like [dimension=1, data_type=i64] %0
                    %3:i64[batch, classes] = broadcast_like [output_axes=[0]] %1 %2
                    %4:bool[batch, classes] = compare [direction=Equal] %2 %3
                    %5:f32[batch, classes] = zero_like %0
                    %6:f32[batch, classes] = select %4 %0 %5
                    %7:f32[batch] = reduce [kind=sum, axes=[1]] %6
                    %8:f32[batch, classes] = broadcast_like [output_axes=[0]] %7 %0
                    %9:f32[batch, classes] = sub %0 %8
                    %10:f32[batch, classes] = select %4 %5 %9
                    %11:f32[batch, classes] = exp %10
                    %12:f32[batch, classes] = select %4 %5 %11
                    %13:f32[batch] = reduce [kind=sum, axes=[1]] %12
                    %14:f32[batch] = ln_1p %13
                    %15:f32[batch, classes] = broadcast_like [output_axes=[0]] %14 %0
                    %16:f32[batch, classes] = sub %10 %15
                    %17:f32[batch, classes] = sub %8 %8
                    %18:bool[batch, classes] = compare [direction=Equal] %17 %5
                    %19:f32[batch, classes] = fill_like [value=NaN] %0
                    %20:f32[batch, classes] = exp %16
                    %21:f32[batch, classes] = select %18 %20 %19
                in (%21)
            "}
            .trim_end(),
        );
        let input = Array::matrix(2, 3, vec![1.0f32, 2.0, 3.0, -1.0, 0.0, 4.0]).unwrap();
        assert_eq!(program.interpret(input.clone()), Ok(input.softmax(1).unwrap()));
        let input = Array::matrix(3, 1, vec![1.0f32, -2.0, 0.5]).unwrap();
        assert_eq!(program.interpret(input.clone()), Ok(input.softmax(1).unwrap()));
        let empty = Array::matrix(0, 3, Vec::<f32>::new()).unwrap();
        assert_eq!(program.interpret(empty.clone()), Ok(empty));

        // With a static class axis, the broadcasts along it need no runtime extent, because the dynamic batch extent
        // passes through from their inputs, while the class coordinates and the literal still read the logits.
        let r#type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(batch), 3.into()]));
        let (output_type, program) = ArrayContext::trace(|input| input.softmax(1), r#type.clone()).unwrap();
        assert_eq!(output_type, r#type);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[batch, 3] .
                let %1:i64[batch] = argmax [axis=1, index_data_type=i64] %0
                    %2:i64[batch, 3] = iota_like [dimension=1, data_type=i64] %0
                    %3:i64[batch, 3] = broadcast [output_type=i64[batch, 3], output_axes=[0]] %1
                    %4:bool[batch, 3] = compare [direction=Equal] %2 %3
                    %5:f32[batch, 3] = zero_like %0
                    %6:f32[batch, 3] = select %4 %0 %5
                    %7:f32[batch] = reduce [kind=sum, axes=[1]] %6
                    %8:f32[batch, 3] = broadcast [output_type=f32[batch, 3], output_axes=[0]] %7
                    %9:f32[batch, 3] = sub %0 %8
                    %10:f32[batch, 3] = select %4 %5 %9
                    %11:f32[batch, 3] = exp %10
                    %12:f32[batch, 3] = select %4 %5 %11
                    %13:f32[batch] = reduce [kind=sum, axes=[1]] %12
                    %14:f32[batch] = ln_1p %13
                    %15:f32[batch, 3] = broadcast [output_type=f32[batch, 3], output_axes=[0]] %14
                    %16:f32[batch, 3] = sub %10 %15
                    %17:f32[batch, 3] = sub %8 %8
                    %18:bool[batch, 3] = compare [direction=Equal] %17 %5
                    %19:f32[batch, 3] = fill_like [value=NaN] %0
                    %20:f32[batch, 3] = exp %16
                    %21:f32[batch, 3] = select %18 %20 %19
                in (%21)
            "}
            .trim_end(),
        );
        let input = Array::matrix(2, 3, vec![1.0f32, 2.0, 3.0, -1.0, 0.0, 4.0]).unwrap();
        assert_eq!(program.interpret(input.clone()), Ok(input.softmax(1).unwrap()));
    }

    #[test]
    fn test_softmax_dynamic_shapes() {
        // Every normalization and loss accepts dynamic shapes with one class axis, in both array universes, and its
        // staged program computes what the eager function computes at the runtime shape.
        let batch = DimensionVariable::new("batch", DimensionBounds::non_negative(Some(8)).unwrap());
        let classes = DimensionVariable::new("classes", DimensionBounds::positive(Some(8)).unwrap());
        let shape = Shape::new(vec![Dimension::Dynamic(batch.clone()), Dimension::Dynamic(classes)]);
        let logits_type = ArrayType::new(DataType::F32, shape.clone());
        let mask_type = ArrayType::new(DataType::Boolean, shape);
        let labels_type = ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Dynamic(batch)]));
        let logits = Array::matrix(2, 3, vec![1.0f32, 2.0, 3.0, -1.0, 0.0, 4.0]).unwrap();
        let targets = Array::matrix(2, 3, vec![0.5f32, 0.25, 0.25, 0.0, 1.0, 0.0]).unwrap();
        let mask = Array::matrix(2, 3, vec![true, false, true, true, true, false]).unwrap();
        let labels = Array::vector(vec![2i32, 0]).unwrap();

        let (_, program) = ArrayContext::trace(
            |(logits, mask): (_, _)| logits.masked_log_softmax(&mask, 1),
            (logits_type.clone(), mask_type.clone()),
        )
        .unwrap();
        let expected = logits.masked_log_softmax(&mask, 1).unwrap();
        assert_eq!(program.interpret((logits.clone(), mask.clone())), Ok(expected));
        let (_, program) = ArrayContext::trace(
            |(logits, targets): (_, _)| logits.softmax_cross_entropy(&targets, 1),
            (logits_type.clone(), logits_type.clone()),
        )
        .unwrap();
        assert_eq!(
            program.interpret((logits.clone(), targets.clone())),
            Ok(logits.softmax_cross_entropy(&targets, 1).unwrap()),
        );
        let (_, program) = ArrayContext::trace(
            |(logits, labels, mask): (_, _, _)| {
                logits.masked_softmax_cross_entropy_with_integer_labels(&labels, &mask, 1)
            },
            (logits_type.clone(), labels_type.clone(), mask_type),
        )
        .unwrap();
        assert_eq!(
            program.interpret((logits.clone(), labels.clone(), mask.clone())),
            Ok(logits.masked_softmax_cross_entropy_with_integer_labels(&labels, &mask, 1).unwrap()),
        );
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(1);
        let (_, program) = ArrayContext::trace(
            |(logits, target_logits): (_, _)| function.call(logits, target_logits),
            (logits_type.clone(), logits_type.clone()),
        )
        .unwrap();
        assert_eq!(
            program.interpret((logits.clone(), targets.clone())),
            Ok(function.call(logits.clone(), targets).unwrap()),
        );

        // Array IR values reach the same programs through their array members.
        let (_, program) = ArrayIrContext::trace(
            |(logits, labels): (_, _)| logits.softmax_cross_entropy_with_integer_labels(&labels, 1),
            (ArrayIrType::Array(logits_type), ArrayIrType::Array(labels_type)),
        )
        .unwrap();
        assert_eq!(
            program.interpret((ArrayIrValue::Array(logits.clone()), ArrayIrValue::Array(labels.clone()))),
            Ok(ArrayIrValue::Array(logits.softmax_cross_entropy_with_integer_labels(&labels, 1).unwrap())),
        );
    }

    #[test]
    fn test_softmax_dynamic_shapes_batching() {
        // A staged batch over dynamic shapes normalizes the classes of every batch item at the runtime shape, with
        // mapped and with replicated inputs.
        let rows = DimensionVariable::new("rows", DimensionBounds::non_negative(Some(8)).unwrap());
        let classes = DimensionVariable::new("classes", DimensionBounds::positive(Some(8)).unwrap());
        let logits_type = ArrayType::new(
            DataType::F64,
            Shape::new(vec![2.into(), Dimension::Dynamic(rows.clone()), Dimension::Dynamic(classes)]),
        );
        let labels_type = ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Dynamic(rows)]));
        let elements = vec![1.0f64, 2.0, 3.0, -1.0, 0.0, 4.0, 0.5, 0.5, 0.5, 7.0, -7.0, 0.0];
        let logits = Array::from_elements(ArrayType::new_static(DataType::F64, [2, 2, 3]), &elements).unwrap();
        let labels = Array::vector(vec![2i32, 0]).unwrap();

        let (_, program) = ArrayContext::trace(
            |logits| {
                batch(|logits: _| logits.log_softmax(1), logits, BatchAxis::new(0), BatchAxis::new(0), None)
                    .map_err(ProgramError::from)
            },
            logits_type.clone(),
        )
        .unwrap();
        assert_eq!(program.interpret(logits.clone()), Ok(logits.log_softmax(2).unwrap()));
        let (_, program) = ArrayContext::trace(
            |(logits, labels): (_, _)| {
                batch(
                    |(logits, labels): (_, _)| logits.softmax_cross_entropy_with_integer_labels(&labels, 1),
                    (logits, labels),
                    (BatchAxis::new(0), BatchAxis::replicated()),
                    BatchAxis::new(0),
                    None,
                )
                .map_err(ProgramError::from)
            },
            (logits_type, labels_type),
        )
        .unwrap();
        let expected = batch(
            |(logits, labels): (_, _)| logits.softmax_cross_entropy_with_integer_labels(&labels, 1),
            (logits.clone(), labels.clone()),
            (BatchAxis::new(0), BatchAxis::replicated()),
            BatchAxis::new(0),
            None,
        )
        .unwrap();
        assert_eq!(program.interpret((logits, labels)), Ok(expected));
    }

    #[test]
    fn test_softmax_dynamic_shapes_differentiation() {
        // Reverse mode needs the runtime extents of the reduced axes, which array IR programs retain as dimension
        // residuals. The staged gradient then matches the eager gradient at the runtime shape.
        let batch = DimensionVariable::new("batch", DimensionBounds::non_negative(Some(8)).unwrap());
        let classes = DimensionVariable::new("classes", DimensionBounds::positive(Some(8)).unwrap());
        let logits_type = ArrayType::new(
            DataType::F64,
            Shape::new(vec![Dimension::Dynamic(batch.clone()), Dimension::Dynamic(classes)]),
        );
        let labels_type = ArrayType::new(DataType::I32, Shape::new(vec![Dimension::Dynamic(batch)]));
        let (_, program) = ArrayIrContext::trace(
            |(logits, labels): (_, _)| {
                differentiate_at(logits)
                    .with_captures(labels)
                    .gradient(|logits, labels| {
                        logits.softmax_cross_entropy_with_integer_labels(&labels, 1)?.reduce_sum(&[0], None)
                    })
                    .map_err(ProgramError::from)
            },
            (ArrayIrType::Array(logits_type), ArrayIrType::Array(labels_type)),
        )
        .unwrap();
        let logits = Array::matrix(2, 3, vec![1.0f64, 2.0, 3.0, -1.0, 0.0, 4.0]).unwrap();
        let labels = Array::vector(vec![2i32, 0]).unwrap();
        let expected = differentiate_at(logits.clone())
            .with_captures(labels.clone())
            .gradient(|logits, labels| {
                logits.softmax_cross_entropy_with_integer_labels(&labels, 1)?.reduce_sum(&[0], None)
            })
            .unwrap();
        assert_eq!(
            program.interpret((ArrayIrValue::Array(logits), ArrayIrValue::Array(labels))),
            Ok(ArrayIrValue::Array(expected)),
        );
    }

    #[test]
    fn test_softmax_manual_variation() {
        let (_, varying, _) = manual_types(ArrayType::new_static(DataType::F32, [2]));
        let input = Array::from_elements(varying.clone(), &[0.0f32, 0.0]).unwrap();
        assert_eq!(input.softmax(0), Ok(Array::from_elements(varying, &[0.5f32, 0.5]).unwrap()));
    }

    #[test]
    fn test_softmax_partial_evaluation() {
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<_>| inputs[0].softmax(0).map(|output| vec![output]),
            vec![ArrayType::new_static(DataType::F64, [3])],
        )
        .unwrap();
        let input = Array::vector(vec![1.0f64, 2.0, 3.0]).unwrap();
        let known = program.partially_evaluate(&[PartialValue::Known(input.clone())]).unwrap();
        assert_eq!(
            known.program().to_string(),
            indoc! {"
                lambda  .
                in ()
            "}
            .trim_end(),
        );
        assert_eq!(known.outputs(), &[PartialEvaluationOutput::Known(input.softmax(0).unwrap())]);

        // With unknown logits, the class coordinates, the zero, and the NaN fill fold into known residual inputs.
        let unknown = program.partially_evaluate(&[PartialValue::Unknown(input.r#type().into_owned())]).unwrap();
        assert_eq!(unknown.outputs(), &[PartialEvaluationOutput::Unknown(0)]);
        assert_eq!(
            unknown.program().to_string(),
            indoc! {"
            lambda %0:f64[3], %1:i64[3], %2:f64[3], %3:f64[3] .
            let %4:i64[] = argmax [axis=0, index_data_type=i64] %0
                %5:i64[3] = broadcast [output_type=i64[3], output_axes=[]] %4
                %6:bool[3] = compare [direction=Equal] %1 %5
                %7:f64[3] = select %6 %0 %2
                %8:f64[] = reduce [kind=sum, axes=[0]] %7
                %9:f64[3] = broadcast [output_type=f64[3], output_axes=[]] %8
                %10:f64[3] = sub %0 %9
                %11:f64[3] = select %6 %2 %10
                %12:f64[3] = exp %11
                %13:f64[3] = select %6 %2 %12
                %14:f64[] = reduce [kind=sum, axes=[0]] %13
                %15:f64[] = ln_1p %14
                %16:f64[3] = broadcast [output_type=f64[3], output_axes=[]] %15
                %17:f64[3] = sub %11 %16
                %18:f64[3] = sub %9 %9
                %19:bool[3] = compare [direction=Equal] %18 %2
                %20:f64[3] = exp %17
                %21:f64[3] = select %19 %20 %3
            in (%21)
        "}
            .trim_end(),
        );
        assert_eq!(
            unknown.interpret(&EagerContext::new(), std::slice::from_ref(&input)),
            Ok(vec![input.softmax(0).unwrap()])
        );
    }

    #[test]
    fn test_softmax_batching() {
        let input = Array::matrix(2, 2, vec![0.0f64, 0.0, 0.0, -20.0]).unwrap();
        let output = batch(|input| input.softmax(0), input.clone(), BatchAxis::new(0), BatchAxis::new(0), 2).unwrap();
        assert_eq!(output, input.softmax(1).unwrap());
    }

    #[test]
    fn test_softmax_differentiation() {
        check_gradient!(
            |input, weights| input.softmax(0)?.mul(&weights)?.reduce_sum(&[0], None),
            at = Array::vector(vec![-0.2f64, 0.5, 1.2]).unwrap(),
            with = Array::vector(vec![0.3f64, -1.0, 2.0]).unwrap(),
            step = 1e-5,
            tolerance = 1e-8,
        );
    }

    #[test]
    fn test_softmax_differentiation_saturation() {
        let input = Array::vector(vec![9.0f32, -9.0, -9.0]).unwrap();
        let (output, gradient) = differentiate_at(input)
            .value_and_gradient(|input| input.softmax(0)?.slice_axis(0, 0, 1, 1)?.reshape([]))
            .unwrap();
        let gradient = gradient.elements::<f32>().unwrap();
        let expected = (-(2.0 * (-18.0f64).exp()).ln_1p()).exp() as f32;
        assert_eq!(output.elements::<f32>(), Ok(vec![expected]));
        let tail = (-18.0f64).exp();
        let denominator = 1.0 + 2.0 * tail;
        let expected_tail = (tail / denominator.powi(2)) as f32;
        assert_abs_diff_eq!(gradient[0], 2.0 * expected_tail, epsilon = 4e-15);
        assert_abs_diff_eq!(gradient[1], -expected_tail, epsilon = 2e-15);
        assert_abs_diff_eq!(gradient[2], -expected_tail, epsilon = 2e-15);
        assert_eq!(gradient[0], -(gradient[1] + gradient[2]));
    }

    #[test]
    fn test_softmax_differentiation_ties() {
        let input = Array::vector(vec![0.0f64, 0.0, 0.0]).unwrap();
        let (_, tangent) = differentiate_at(input)
            .jvp(Array::vector(vec![1.0f64, 0.0, 0.0]).unwrap(), |input| input.softmax(0))
            .unwrap();
        let tangent = tangent.elements::<f64>().unwrap();
        assert_abs_diff_eq!(tangent[0], 2.0 / 9.0, epsilon = 1e-15);
        assert_abs_diff_eq!(tangent[1], -1.0 / 9.0, epsilon = 1e-15);
        assert_abs_diff_eq!(tangent[2], -1.0 / 9.0, epsilon = 1e-15);
    }

    #[test]
    fn test_softmax_differentiation_invalid_rows() {
        // The NaN of a row that contains NaN or positive infinity, or only negative infinity, is a constant,
        // and so the forward-mode tangents of such a row are zero rather than NaN.
        for logits in [vec![f64::INFINITY, 0.0], vec![f64::NAN, 0.0], vec![f64::NEG_INFINITY, f64::NEG_INFINITY]] {
            let (output, tangent) = differentiate_at(Array::vector(logits).unwrap())
                .jvp(Array::vector(vec![1.0f64, 0.0]).unwrap(), |input| input.softmax(0))
                .unwrap();
            assert!(output.elements::<f64>().unwrap().iter().all(|probability| probability.is_nan()));
            assert_eq!(tangent, Array::vector(vec![0.0f64, 0.0]).unwrap());
        }

        // An excluded class does not make its row invalid.
        let (output, tangent) = differentiate_at(Array::vector(vec![f64::NEG_INFINITY, 0.0]).unwrap())
            .jvp(Array::vector(vec![1.0f64, 0.0]).unwrap(), |input| input.softmax(0))
            .unwrap();
        assert_eq!(output, Array::vector(vec![0.0f64, 1.0]).unwrap());
        assert_eq!(tangent, Array::vector(vec![0.0f64, 0.0]).unwrap());
    }

    #[test]
    fn test_masked_softmax() {
        // Unselected classes have probability zero and do not take part in the normalization of the others, whatever
        // their logits hold; a row without any selected class is all zeros.
        let logits = Array::vector(vec![1.0f64, f64::NAN, 3.0]).unwrap();
        let mask = Array::vector(vec![true, false, true]).unwrap();
        let output = logits.masked_softmax(&mask, 0).unwrap().to_f64s();
        let denominator = 1.0 + (-2.0f64).exp();
        assert_abs_diff_eq!(output[0], (-2.0f64).exp() / denominator, epsilon = 1e-15);
        assert_eq!(output[1], 0.0);
        assert_abs_diff_eq!(output[2], 1.0 / denominator, epsilon = 1e-15);
        let unmasked = Array::vector(vec![1.0f64, 3.0]).unwrap().softmax(0).unwrap().to_f64s();
        assert_eq!([output[0], output[2]], [unmasked[0], unmasked[1]]);
        assert_eq!(
            Array::vector(vec![1.0f32, 2.0])
                .unwrap()
                .masked_softmax(&Array::vector(vec![false, false]).unwrap(), 0),
            Ok(Array::vector(vec![0.0f32, 0.0]).unwrap()),
        );
        assert_eq!(
            Array::vector(vec![f32::NEG_INFINITY, 2.0])
                .unwrap()
                .masked_softmax(&Array::vector(vec![true, true]).unwrap(), 0),
            Ok(Array::vector(vec![0.0f32, 1.0]).unwrap()),
        );
        let array_ir = ArrayIrValue::Array(logits.clone());
        assert_eq!(
            array_ir.masked_softmax(&ArrayIrValue::Array(mask.clone()), 0),
            Ok(ArrayIrValue::Array(logits.masked_softmax(&mask, 0).unwrap())),
        );
        assert_eq!(
            ArrayIrValue::Array(Array::vector(vec![f32::NAN]).unwrap())
                .masked_softmax(&ArrayIrValue::Array(Array::vector(vec![false]).unwrap()), 0),
            Ok(ArrayIrValue::Array(Array::vector(vec![0.0f32]).unwrap())),
        );
    }

    #[test]
    fn test_masked_softmax_multiple_axes() {
        // Different remaining rows select three classes, two classes, and no classes. The unselected maximum in
        // the first row and the non-contiguous class axes expose a misplaced mask during flattening or restoration.
        let input_type = ArrayType::new_static(DataType::F64, [2, 3, 2]);
        let logits = Array::from_elements(
            input_type.clone(),
            &[0.0f64, 100.0, 2.0, 3.0, 10.0, -5.0, 1.0, 2.0, -7.0, 1.0, 4.0, 6.0],
        )
        .unwrap();
        let mask = Array::from_elements(
            input_type.clone().with_data_type(DataType::Boolean),
            &[true, false, false, true, false, false, true, true, true, false, false, false],
        )
        .unwrap();
        let output = logits.masked_softmax(&mask, [0, 2]).unwrap();
        assert_eq!(output.r#type().as_ref(), &input_type);
        let first_denominator = 1.0 + (-1.0f64).exp() + (-2.0f64).exp();
        let second_denominator = 1.0 + (-10.0f64).exp();
        let expected = Array::from_elements(
            input_type,
            &[
                (-2.0f64).exp() / first_denominator,
                0.0,
                0.0,
                1.0 / second_denominator,
                0.0,
                0.0,
                (-1.0f64).exp() / first_denominator,
                1.0 / first_denominator,
                (-10.0f64).exp() / second_denominator,
                0.0,
                0.0,
                0.0,
            ],
        )
        .unwrap();
        assert_abs_diff_eq!(output, expected, epsilon = 1e-15);
    }

    #[test]
    fn test_masked_softmax_narrow_inputs() {
        // Numerical conversion maps an excluded probability zero to the exponent-only format's NaN encoding.
        let input = Array::vector(vec![f8e8m0fnu::from_f64(1.0).unwrap()]).unwrap();
        let output = input.masked_softmax(&Array::vector(vec![false]).unwrap(), 0).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayType::new_static(DataType::F8E8M0FNU, [1]));
        assert_eq!(output.logical_bytes(), vec![0xff]);
    }

    #[test]
    fn test_masked_softmax_validation() {
        let logits = Array::vector(vec![0.0f32, 0.0]).unwrap();
        let expected = Err(ProgramError::Type(TypeError::invalid(
            "`masked_softmax` mask must be a Boolean array with the logits' shape",
        )));
        assert_eq!(logits.masked_softmax(&Array::vector(vec![true]).unwrap(), 0), expected);
        assert_eq!(logits.masked_softmax(&Array::vector(vec![1i32, 0]).unwrap(), 0), expected);
        assert_eq!(
            Array::vector(vec![1i32, 0]).unwrap().masked_softmax(&Array::vector(vec![true, true]).unwrap(), 0),
            Err(ProgramError::Type(TypeError::invalid("`masked_softmax` requires real floating-point logits"))),
        );
    }

    #[test]
    fn test_masked_softmax_staging() {
        // Unselected classes enter the normalization as `-∞` logits and leave it as zero probabilities. The NaN of
        // rows with non-finite logits and the zero of unselected classes are selected after the exponential, so that
        // no exponential applies to a constant.
        let (_, program) = ArrayContext::trace(
            |(logits, mask): (_, _)| logits.masked_softmax(&mask, 0),
            (ArrayType::new_static(DataType::F32, [2]), ArrayType::new_static(DataType::Boolean, [2])),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
            lambda %0:f32[2], %1:bool[2] .
            let %2:f32[] = constant [value=-inf]
                %3:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %2
                %4:f32[2] = select %1 %0 %3
                %5:i64[] = argmax [axis=0, index_data_type=i64] %4
                %6:i64[2] = iota [type=i64[2], dimension=0]
                %7:i64[2] = broadcast [output_type=i64[2], output_axes=[]] %5
                %8:bool[2] = compare [direction=Equal] %6 %7
                %9:f32[2] = zero [type=f32[2]]
                %10:f32[2] = select %8 %4 %9
                %11:f32[] = reduce [kind=sum, axes=[0]] %10
                %12:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %11
                %13:f32[2] = sub %4 %12
                %14:f32[2] = select %8 %9 %13
                %15:f32[2] = exp %14
                %16:f32[2] = select %8 %9 %15
                %17:f32[] = reduce [kind=sum, axes=[0]] %16
                %18:f32[] = ln_1p %17
                %19:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %18
                %20:f32[2] = sub %14 %19
                %21:f32[2] = sub %12 %12
                %22:bool[2] = compare [direction=Equal] %21 %9
                %23:f32[] = constant [value=NaN]
                %24:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %23
                %25:f32[2] = exp %20
                %26:f32[2] = select %22 %25 %24
                %27:f32[2] = select %1 %26 %9
            in (%27)
        "}
            .trim_end(),
        );
        let logits = Array::vector(vec![9.0f32, -9.0]).unwrap();
        let mask = Array::vector(vec![false, true]).unwrap();
        assert_eq!(program.interpret((logits.clone(), mask.clone())), Ok(Array::vector(vec![0.0f32, 1.0]).unwrap()));
        assert_eq!(logits.masked_softmax(&mask, 0), Ok(Array::vector(vec![0.0f32, 1.0]).unwrap()));
    }

    #[test]
    fn test_masked_softmax_manual_variation() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharded = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.clone(), 1);

        // Enter an actual manual region: concrete Array values cannot execute parallel_vary themselves. Return
        // the selected probability as a differentiated output and every probability as auxiliary output.
        let evaluate = |logits: Array, mask: Array, input_shardings: (Sharding, Sharding)| {
            let ((_, output), gradient) = differentiate_at(ArrayIrValue::Array(logits))
                .with_captures(ArrayIrValue::Array(mask))
                .with_auxiliary_output()
                .value_and_gradient(|logits, mask| {
                    let (output, selected) = shard_map(
                        |(logits, mask): (
                            ProjectedValue<ArrayType, DomainTracer<ArrayIrContext>>,
                            ProjectedValue<ArrayType, DomainTracer<ArrayIrContext>>,
                        )| {
                            let output = logits.masked_softmax(&mask, 0)?;
                            Ok((output.clone(), output.slice_axis(0, 0, 1, 1)?))
                        },
                        (
                            ValueProjection::<ArrayType>::into_projected(logits)?,
                            ValueProjection::<ArrayType>::into_projected(mask)?,
                        ),
                        mesh.clone(),
                        input_shardings,
                        (sharded.clone(), sharded.clone()),
                        ShardMapOptions::new(),
                    )?;
                    Ok::<_, ProgramError>((selected.reduce_sum(&[0], None)?.into_value(), output.into_value()))
                })
                .unwrap();
            (array(output), array(gradient))
        };
        let sharded_type = ArrayType::new_static(DataType::F64, [6]).with_sharding(sharded.clone()).unwrap();
        let replicated_type = ArrayType::new_static(DataType::F64, [3]).with_sharding(replicated.clone()).unwrap();
        let logits = Array::from_elements(sharded_type.clone(), &[0.0f64, 5.0, 0.0, 0.0, 5.0, 0.0]).unwrap();
        let mask =
            Array::from_elements(replicated_type.clone().with_data_type(DataType::Boolean), &[true, false, true])
                .unwrap();
        let expected = Array::from_elements(sharded_type.clone(), &[0.5f64, 0.0, 0.5, 0.5, 0.0, 0.5]).unwrap();
        let (output, gradient) = evaluate(logits, mask, (sharded.clone(), replicated.clone()));
        assert_eq!(output, expected);
        assert_eq!(gradient, Array::from_elements(sharded_type, &[0.25f64, 0.0, -0.25, 0.25, 0.0, -0.25]).unwrap());

        // A varying mask weakens replicated logits; transposition must sum both devices' contributions once.
        let logits = Array::from_elements(replicated_type.clone(), &[0.0f64, 5.0, 0.0]).unwrap();
        let mask = Array::from_elements(
            ArrayType::new_static(DataType::Boolean, [6]).with_sharding(sharded.clone()).unwrap(),
            &[true, false, true, true, false, true],
        )
        .unwrap();
        let (output, gradient) = evaluate(logits, mask, (replicated, sharded.clone()));
        assert_eq!(output, expected);
        assert_eq!(gradient, Array::from_elements(replicated_type, &[0.5f64, 0.0, -0.5]).unwrap());
    }

    #[test]
    fn test_masked_softmax_partial_evaluation_and_batching() {
        // Batch the known side of partial evaluation with a replicated mask. Each logical batch row normalizes its
        // own selected classes, and all operations fold into a known array instead of residual work.
        let partial = PartialEvaluationContext::new(ArrayContext::new());
        let logits = PartialTracer::new(
            partial.clone(),
            PartialEvaluationValue::known(Array::matrix(2, 3, vec![0.0f64, 9.0, 0.0, 2.0, 3.0, 4.0]).unwrap()),
        );
        let mask =
            PartialTracer::new(partial, PartialEvaluationValue::known(Array::vector(vec![true, false, true]).unwrap()));
        let output = batch(
            |(logits, mask): (_, _)| logits.masked_softmax(&mask, 0),
            (logits, mask),
            (BatchAxis::new(0), BatchAxis::replicated()),
            BatchAxis::new(0),
            2,
        )
        .unwrap();
        let output = output.value().unwrap();
        let output = output.as_known().unwrap();
        let denominator = 1.0 + (-2.0f64).exp();
        let expected =
            Array::matrix(2, 3, vec![0.5f64, 0.0, 0.5, (-2.0f64).exp() / denominator, 0.0, 1.0 / denominator]).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayType::new_static(DataType::F64, [2, 3]));
        assert_abs_diff_eq!(output, &expected, epsilon = 1e-15);
    }

    #[test]
    fn test_masked_softmax_differentiation() {
        check_gradient!(
            |logits, mask| logits.masked_softmax(&mask, 0)?.slice_axis(0, 0, 1, 1)?.reshape([]),
            at = Array::vector(vec![-0.2f64, 0.5, 1.2]).unwrap(),
            with = Array::vector(vec![true, false, true]).unwrap(),
            step = 1e-5,
            tolerance = 1e-8,
        );

        // Unselected classes receive zero derivatives, and the selected ones the derivatives of their own softmax.
        let logits = Array::vector(vec![1.0f64, 7.0, 3.0]).unwrap();
        let mask = Array::vector(vec![true, false, true]).unwrap();
        let (_, gradient) = differentiate_at(logits)
            .with_captures(mask)
            .value_and_gradient(|logits, mask| logits.masked_softmax(&mask, 0)?.slice_axis(0, 0, 1, 1)?.reshape([]))
            .unwrap();
        let probability = (-2.0f64).exp() / (1.0 + (-2.0f64).exp());
        let gradient = gradient.to_f64s();
        assert_abs_diff_eq!(gradient[0], probability * (1.0 - probability), epsilon = 1e-15);
        assert_eq!(gradient[1], 0.0);
        assert_abs_diff_eq!(gradient[2], -probability * (1.0 - probability), epsilon = 1e-15);
    }

    #[test]
    fn test_masked_softmax_differentiation_empty_mask() {
        let logits = Array::vector(vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY]).unwrap();
        let mask = Array::vector(vec![false, false, false]).unwrap();
        let (output, gradient) = differentiate_at(logits)
            .with_captures(mask)
            .value_and_gradient(|logits, mask| logits.masked_softmax(&mask, 0)?.reduce_sum(&[0], None))
            .unwrap();
        assert_eq!(output, Array::scalar(0.0f64).unwrap());
        assert_eq!(gradient, Array::vector(vec![0.0f64, 0.0, 0.0]).unwrap());
    }

    #[test]
    fn test_log_softmax() {
        let logits = Array::vector(vec![9.0f32, -9.0, -9.0]).unwrap();
        let output = logits.log_softmax(0).unwrap().elements::<f32>().unwrap();
        let expected = -(2.0 * (-18.0f64).exp()).ln_1p() as f32;
        assert_abs_diff_eq!(output[0], expected, epsilon = 4e-15);
        assert_eq!(&output[1..], &[-18.0, -18.0]);
        assert_eq!(Array::vector(vec![1.0f32]).unwrap().log_softmax(0), Ok(Array::vector(vec![0.0f32]).unwrap()));
        let array_ir = ArrayIrValue::Array(logits.clone());
        assert_eq!(array_ir.log_softmax(0), Ok(ArrayIrValue::Array(logits.log_softmax(0).unwrap())));
        assert_eq!(
            ArrayIrValue::Array(Array::vector(vec![f32::NEG_INFINITY, 0.0]).unwrap()).log_softmax(0),
            Ok(ArrayIrValue::Array(Array::vector(vec![f32::NEG_INFINITY, 0.0]).unwrap())),
        );
        let output = array(ArrayIrValue::Array(Array::vector(vec![f32::NAN, 0.0]).unwrap()).log_softmax(0).unwrap());
        let output = output.elements::<f32>().unwrap();
        assert_eq!(output.len(), 2);
        assert!(output[0].is_nan() && output[1].is_nan());
    }

    #[test]
    fn test_log_softmax_narrow_inputs() {
        // Expected values begin with exactly represented inputs and round the independent `F32` result only once.
        let correction = (-8.0f32).exp().ln_1p();
        let output = Array::vector(vec![bf16::from_f32(4.0), bf16::from_f32(-4.0)]).unwrap().log_softmax(0).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayType::new_static(DataType::BF16, [2]));
        assert_eq!(output.elements::<bf16>(), Ok(vec![bf16::from_f32(-correction), bf16::from_f32(-8.0 - correction)]),);
        let output = Array::vector(vec![f16::from_f32(4.0), f16::from_f32(-4.0)]).unwrap().log_softmax(0).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayType::new_static(DataType::F16, [2]));
        assert_eq!(output.elements::<f16>(), Ok(vec![f16::from_f32(-correction), f16::from_f32(-8.0 - correction)]));
        let output = Array::vector(vec![f8e4m3fn::from_f64(0.0).unwrap(); 2]).unwrap().log_softmax(0).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayType::new_static(DataType::F8E4M3FN, [2]));
        assert_eq!(output.logical_bytes(), vec![0xb3, 0xb3]);

        // A finite singleton's zero log-probability is unrepresentable in the exponent-only format.
        let output = Array::vector(vec![f8e8m0fnu::from_f64(1.0).unwrap()]).unwrap().log_softmax(0).unwrap();
        assert_eq!(output.r#type().as_ref(), &ArrayType::new_static(DataType::F8E8M0FNU, [1]));
        assert_eq!(output.logical_bytes(), vec![0xff]);
    }

    #[test]
    fn test_log_softmax_validation() {
        assert_eq!(
            Array::vector(vec![1.0f32]).unwrap().log_softmax(-2),
            Err(ProgramError::Type(TypeError::invalid("`log_softmax` axis -2 is out of bounds for rank 1"))),
        );
        assert_eq!(
            Array::vector(vec![true]).unwrap().log_softmax(0),
            Err(ProgramError::Type(TypeError::invalid("`log_softmax` requires real floating-point logits"))),
        );
        assert_eq!(
            Array::matrix(2, 0, Vec::<f64>::new()).unwrap().log_softmax(1),
            Err(ProgramError::Type(TypeError::invalid("`log_softmax` requires a non-empty class axis"))),
        );
    }

    #[test]
    fn test_log_softmax_non_finite() {
        let input = Array::vector(vec![f32::NEG_INFINITY, 0.0]).unwrap();
        assert_eq!(input.log_softmax(0), Ok(Array::vector(vec![f32::NEG_INFINITY, 0.0]).unwrap()));
        assert_eq!(input.softmax(0), Ok(Array::vector(vec![0.0f32, 1.0]).unwrap()));
        for input in [
            vec![f32::NAN, 0.0],
            vec![f32::INFINITY, 0.0],
            vec![f32::NEG_INFINITY, f32::NEG_INFINITY],
            vec![f32::INFINITY],
        ] {
            assert!(
                Array::vector(input)
                    .unwrap()
                    .log_softmax(0)
                    .unwrap()
                    .elements::<f32>()
                    .unwrap()
                    .iter()
                    .all(|value| value.is_nan()),
            );
        }
    }

    #[test]
    fn test_log_softmax_staging() {
        let (_, program) =
            ArrayContext::trace(|input| input.log_softmax(0), ArrayType::new_static(DataType::F32, [2])).unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
            lambda %0:f32[2] .
            let %1:i64[] = argmax [axis=0, index_data_type=i64] %0
                %2:i64[2] = iota [type=i64[2], dimension=0]
                %3:i64[2] = broadcast [output_type=i64[2], output_axes=[]] %1
                %4:bool[2] = compare [direction=Equal] %2 %3
                %5:f32[2] = zero [type=f32[2]]
                %6:f32[2] = select %4 %0 %5
                %7:f32[] = reduce [kind=sum, axes=[0]] %6
                %8:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %7
                %9:f32[2] = sub %0 %8
                %10:f32[2] = select %4 %5 %9
                %11:f32[2] = exp %10
                %12:f32[2] = select %4 %5 %11
                %13:f32[] = reduce [kind=sum, axes=[0]] %12
                %14:f32[] = ln_1p %13
                %15:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %14
                %16:f32[2] = sub %10 %15
                %17:f32[2] = sub %8 %8
                %18:bool[2] = compare [direction=Equal] %17 %5
                %19:f32[] = constant [value=NaN]
                %20:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %19
                %21:f32[2] = select %18 %16 %20
            in (%21)
        "}
            .trim_end(),
        );
        let input = Array::vector(vec![9.0f32, -9.0]).unwrap();
        assert_eq!(program.interpret(input.clone()), Ok(input.log_softmax(0).unwrap()));
    }

    #[test]
    fn test_log_softmax_partial_evaluation() {
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<_>| inputs[0].log_softmax(0).map(|output| vec![output]),
            vec![ArrayType::new_static(DataType::F32, [2])],
        )
        .unwrap();
        let input = Array::vector(vec![9.0f32, -9.0]).unwrap();
        let known = program.partially_evaluate(&[PartialValue::Known(input.clone())]).unwrap();
        assert_eq!(
            known.program().to_string(),
            indoc! {"
                lambda  .
                in ()
            "}
            .trim_end(),
        );
        assert_eq!(known.outputs(), &[PartialEvaluationOutput::Known(input.log_softmax(0).unwrap())]);

        // With unknown logits, only the constants fold: the class coordinates, the zero, and the NaN fill become known
        // residual inputs of the residual program.
        let unknown = program.partially_evaluate(&[PartialValue::Unknown(input.r#type().into_owned())]).unwrap();
        assert_eq!(
            unknown.program().to_string(),
            indoc! {"
            lambda %0:f32[2], %1:i64[2], %2:f32[2], %3:f32[2] .
            let %4:i64[] = argmax [axis=0, index_data_type=i64] %0
                %5:i64[2] = broadcast [output_type=i64[2], output_axes=[]] %4
                %6:bool[2] = compare [direction=Equal] %1 %5
                %7:f32[2] = select %6 %0 %2
                %8:f32[] = reduce [kind=sum, axes=[0]] %7
                %9:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %8
                %10:f32[2] = sub %0 %9
                %11:f32[2] = select %6 %2 %10
                %12:f32[2] = exp %11
                %13:f32[2] = select %6 %2 %12
                %14:f32[] = reduce [kind=sum, axes=[0]] %13
                %15:f32[] = ln_1p %14
                %16:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %15
                %17:f32[2] = sub %11 %16
                %18:f32[2] = sub %9 %9
                %19:bool[2] = compare [direction=Equal] %18 %2
                %20:f32[2] = select %19 %17 %3
            in (%20)
        "}
            .trim_end(),
        );
        assert_eq!(
            unknown.interpret(&EagerContext::new(), std::slice::from_ref(&input)),
            Ok(vec![input.log_softmax(0).unwrap()])
        );
    }

    #[test]
    fn test_log_softmax_batching() {
        let input = Array::matrix(2, 2, vec![0.0f64, 0.0, 0.0, -20.0]).unwrap();
        let output =
            batch(|input| input.log_softmax(0), input.clone(), BatchAxis::new(0), BatchAxis::new(0), 2).unwrap();
        assert_eq!(output, input.log_softmax(1).unwrap());
    }

    #[test]
    fn test_log_softmax_differentiation() {
        check_gradient!(
            |input, weights| input.log_softmax(0)?.mul(&weights)?.reduce_sum(&[0], None),
            at = Array::vector(vec![-0.2f64, 0.5, 1.2]).unwrap(),
            with = Array::vector(vec![0.3f64, -1.0, 2.0]).unwrap(),
            step = 1e-5,
            tolerance = 1e-8,
        );

        // The dominant class keeps its small `1 - p` derivative, accumulated from the other classes' probabilities.
        let input = Array::vector(vec![9.0f32, -9.0, -9.0]).unwrap();
        let (output, gradient) = differentiate_at(input)
            .value_and_gradient(|input| input.log_softmax(0)?.slice_axis(0, 0, 1, 1)?.reshape([]))
            .unwrap();
        let tail = (-18.0f64).exp();
        let expected = -(2.0 * tail).ln_1p() as f32;
        assert_abs_diff_eq!(output.elements::<f32>().unwrap()[0], expected, epsilon = 4e-15);
        let gradient = gradient.elements::<f32>().unwrap();
        let expected_tail = (tail / (1.0 + 2.0 * tail)) as f32;
        assert_abs_diff_eq!(gradient[0], 2.0 * expected_tail, epsilon = 4e-15);
        assert_abs_diff_eq!(gradient[1], -expected_tail, epsilon = 2e-15);
        assert_abs_diff_eq!(gradient[2], -expected_tail, epsilon = 2e-15);
        assert_eq!(gradient[0], -(gradient[1] + gradient[2]));
    }

    #[test]
    fn test_masked_log_softmax() {
        let logits = Array::vector(vec![1.0f64, f64::NAN, 3.0]).unwrap();
        let mask = Array::vector(vec![true, false, true]).unwrap();
        let output = logits.masked_log_softmax(&mask, 0).unwrap().to_f64s();
        let unmasked = Array::vector(vec![1.0f64, 3.0]).unwrap().log_softmax(0).unwrap().to_f64s();
        assert_eq!(output, vec![unmasked[0], f64::NEG_INFINITY, unmasked[1]]);
        assert_eq!(
            Array::vector(vec![1.0f32, 2.0])
                .unwrap()
                .masked_log_softmax(&Array::vector(vec![false, false]).unwrap(), 0),
            Ok(Array::vector(vec![f32::NEG_INFINITY, f32::NEG_INFINITY]).unwrap()),
        );
        let array_ir = ArrayIrValue::Array(logits.clone());
        assert_eq!(
            array_ir.masked_log_softmax(&ArrayIrValue::Array(mask.clone()), 0),
            Ok(ArrayIrValue::Array(logits.masked_log_softmax(&mask, 0).unwrap())),
        );
        assert_eq!(
            ArrayIrValue::Array(Array::vector(vec![f32::NAN]).unwrap())
                .masked_log_softmax(&ArrayIrValue::Array(Array::vector(vec![false]).unwrap()), 0),
            Ok(ArrayIrValue::Array(Array::vector(vec![f32::NEG_INFINITY]).unwrap())),
        );
    }

    #[test]
    fn test_masked_log_softmax_multiple_axes() {
        let input_type = ArrayType::new_static(DataType::F64, [2, 3, 2]);
        let logits = Array::from_elements(
            input_type.clone(),
            &[0.0f64, 100.0, 2.0, 3.0, 10.0, -5.0, 1.0, 2.0, -7.0, 1.0, 4.0, 6.0],
        )
        .unwrap();
        let mask = Array::from_elements(
            input_type.clone().with_data_type(DataType::Boolean),
            &[true, false, false, true, false, false, true, true, true, false, false, false],
        )
        .unwrap();
        let output = logits.masked_log_softmax(&mask, [0, 2]).unwrap();
        assert_eq!(output.r#type().as_ref(), &input_type);
        let output = output.elements::<f64>().unwrap();
        let first_correction = ((-1.0f64).exp() + (-2.0f64).exp()).ln_1p();
        let second_correction = (-10.0f64).exp().ln_1p();
        assert_abs_diff_eq!(output[0], -2.0 - first_correction, epsilon = 1e-15);
        assert_abs_diff_eq!(output[6], -1.0 - first_correction, epsilon = 1e-15);
        assert_abs_diff_eq!(output[7], -first_correction, epsilon = 1e-15);
        assert_abs_diff_eq!(output[3], -second_correction, epsilon = 1e-15);
        assert_abs_diff_eq!(output[8], -10.0 - second_correction, epsilon = 1e-15);
        assert_eq!(
            [output[1], output[2], output[4], output[5], output[9], output[10], output[11]],
            [f64::NEG_INFINITY; 7],
        );
    }

    #[test]
    fn test_masked_log_softmax_validation() {
        let logits = Array::vector(vec![0.0f32, 0.0]).unwrap();
        let expected = Err(ProgramError::Type(TypeError::invalid(
            "`masked_log_softmax` mask must be a Boolean array with the logits' shape",
        )));
        assert_eq!(logits.masked_log_softmax(&Array::vector(vec![true]).unwrap(), 0), expected);
        assert_eq!(logits.masked_log_softmax(&Array::vector(vec![1i32, 0]).unwrap(), 0), expected);
        assert_eq!(
            Array::vector(vec![1i32, 0])
                .unwrap()
                .masked_log_softmax(&Array::vector(vec![true, true]).unwrap(), 0),
            Err(ProgramError::Type(TypeError::invalid("`masked_log_softmax` requires real floating-point logits"))),
        );
        assert_eq!(
            logits.masked_log_softmax(&Array::vector(vec![true, true]).unwrap(), 1),
            Err(ProgramError::Type(TypeError::invalid("`masked_log_softmax` axis 1 is out of bounds for rank 1"))),
        );
        let (mesh, _, _) = manual_types(ArrayType::new_static(DataType::F32, [2]));
        let unreduced = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh, 1).with_unreduced_axes(["x"]).unwrap())
            .unwrap();
        assert_eq!(
            ArrayContext::trace(
                |(logits, mask): (_, _)| logits.masked_log_softmax(&mask, 0),
                (unreduced, ArrayType::new_static(DataType::Boolean, [2])),
            )
            .map(|(output_type, _)| output_type),
            Err(ProgramError::Type(TypeError::invalid(
                "`masked_log_softmax` does not support unreduced or reduced inputs"
            ))),
        );
    }

    #[test]
    fn test_masked_log_softmax_staging() {
        // Unselected classes enter the normalization as `-∞` logits and leave it as `-∞` log-probabilities.
        let (_, program) = ArrayContext::trace(
            |(logits, mask): (_, _)| logits.masked_log_softmax(&mask, 0),
            (ArrayType::new_static(DataType::F32, [2]), ArrayType::new_static(DataType::Boolean, [2])),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
            lambda %0:f32[2], %1:bool[2] .
            let %2:f32[] = constant [value=-inf]
                %3:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %2
                %4:f32[2] = select %1 %0 %3
                %5:i64[] = argmax [axis=0, index_data_type=i64] %4
                %6:i64[2] = iota [type=i64[2], dimension=0]
                %7:i64[2] = broadcast [output_type=i64[2], output_axes=[]] %5
                %8:bool[2] = compare [direction=Equal] %6 %7
                %9:f32[2] = zero [type=f32[2]]
                %10:f32[2] = select %8 %4 %9
                %11:f32[] = reduce [kind=sum, axes=[0]] %10
                %12:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %11
                %13:f32[2] = sub %4 %12
                %14:f32[2] = select %8 %9 %13
                %15:f32[2] = exp %14
                %16:f32[2] = select %8 %9 %15
                %17:f32[] = reduce [kind=sum, axes=[0]] %16
                %18:f32[] = ln_1p %17
                %19:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %18
                %20:f32[2] = sub %14 %19
                %21:f32[2] = sub %12 %12
                %22:bool[2] = compare [direction=Equal] %21 %9
                %23:f32[] = constant [value=NaN]
                %24:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %23
                %25:f32[2] = select %22 %20 %24
                %26:f32[2] = select %1 %25 %3
            in (%26)
        "}
            .trim_end(),
        );
        let logits = Array::vector(vec![9.0f32, -9.0]).unwrap();
        let mask = Array::vector(vec![false, true]).unwrap();
        assert_eq!(program.interpret((logits.clone(), mask.clone())), Ok(logits.masked_log_softmax(&mask, 0).unwrap()));
    }

    #[test]
    fn test_masked_log_softmax_manual_variation() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharded = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let evaluate = |logits: Array, mask: Array, input_shardings: (Sharding, Sharding)| {
            let ((_, output), gradient) = differentiate_at(ArrayIrValue::Array(logits))
                .with_captures(ArrayIrValue::Array(mask))
                .with_auxiliary_output()
                .value_and_gradient(|logits, mask| {
                    let (output, selected) = shard_map(
                        |(logits, mask): (
                            ProjectedValue<ArrayType, DomainTracer<ArrayIrContext>>,
                            ProjectedValue<ArrayType, DomainTracer<ArrayIrContext>>,
                        )| {
                            let output = logits.masked_log_softmax(&mask, 0)?;
                            Ok((output.clone(), output.slice_axis(0, 0, 1, 1)?))
                        },
                        (
                            ValueProjection::<ArrayType>::into_projected(logits)?,
                            ValueProjection::<ArrayType>::into_projected(mask)?,
                        ),
                        mesh.clone(),
                        input_shardings,
                        (sharded.clone(), sharded.clone()),
                        ShardMapOptions::new(),
                    )?;
                    Ok::<_, ProgramError>((selected.reduce_sum(&[0], None)?.into_value(), output.into_value()))
                })
                .unwrap();
            (array(output), array(gradient))
        };
        let sharded_type = ArrayType::new_static(DataType::F64, [6]).with_sharding(sharded.clone()).unwrap();
        let replicated_type = ArrayType::new_static(DataType::F64, [3]).with_sharding(replicated.clone()).unwrap();
        let logits = Array::from_elements(sharded_type.clone(), &[0.0f64, 5.0, 0.0, 0.0, 5.0, 0.0]).unwrap();
        let mask =
            Array::from_elements(replicated_type.clone().with_data_type(DataType::Boolean), &[true, false, true])
                .unwrap();
        let selected = -2.0f64.ln();
        let expected = Array::from_elements(
            sharded_type.clone(),
            &[selected, f64::NEG_INFINITY, selected, selected, f64::NEG_INFINITY, selected],
        )
        .unwrap();
        let (output, gradient) = evaluate(logits, mask, (sharded.clone(), replicated.clone()));
        assert_eq!(output, expected);
        assert_eq!(gradient, Array::from_elements(sharded_type, &[0.5f64, 0.0, -0.5, 0.5, 0.0, -0.5]).unwrap());

        // The replicated-logit pullback combines the two local log-probability derivatives by a cross-device sum.
        let logits = Array::from_elements(replicated_type.clone(), &[0.0f64, 5.0, 0.0]).unwrap();
        let mask = Array::from_elements(
            ArrayType::new_static(DataType::Boolean, [6]).with_sharding(sharded.clone()).unwrap(),
            &[true, false, true, true, false, true],
        )
        .unwrap();
        let (output, gradient) = evaluate(logits, mask, (replicated, sharded.clone()));
        assert_eq!(output, expected);
        assert_eq!(gradient, Array::from_elements(replicated_type, &[1.0f64, 0.0, -1.0]).unwrap());
    }

    #[test]
    fn test_masked_log_softmax_differentiation() {
        check_gradient!(
            |logits, mask| logits.masked_log_softmax(&mask, 0)?.slice_axis(0, 0, 1, 1)?.reshape([]),
            at = Array::vector(vec![-0.2f64, 0.5, 1.2]).unwrap(),
            with = Array::vector(vec![true, false, true]).unwrap(),
            step = 1e-5,
            tolerance = 1e-8,
        );
        let logits = Array::vector(vec![9.0f32, 20.0, -9.0]).unwrap();
        let mask = Array::vector(vec![true, false, true]).unwrap();
        let (output, gradient) = differentiate_at(logits)
            .with_captures(mask)
            .value_and_gradient(|logits, mask| logits.masked_log_softmax(&mask, 0)?.slice_axis(0, 0, 1, 1)?.reshape([]))
            .unwrap();

        // The dominant selected class keeps its small loss and derivative despite the larger unselected logit.
        let tail = (-18.0f64).exp();
        let expected = -tail.ln_1p() as f32;
        assert_abs_diff_eq!(output.elements::<f32>().unwrap()[0], expected, epsilon = 2e-15);
        let gradient = gradient.elements::<f32>().unwrap();
        let expected_tail = (tail / (1.0 + tail)) as f32;
        assert_abs_diff_eq!(gradient[0], expected_tail, epsilon = 2e-15);
        assert_eq!(gradient[1], 0.0);
        assert_abs_diff_eq!(gradient[2], -expected_tail, epsilon = 2e-15);
        assert_eq!(gradient[0], -gradient[2]);
    }

    #[test]
    fn test_masked_log_softmax_differentiation_empty_mask() {
        let logits = Array::vector(vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY]).unwrap();
        let mask = Array::vector(vec![false, false, false]).unwrap();
        let (output, gradient) = differentiate_at(logits)
            .with_captures(mask)
            .value_and_gradient(|logits, mask| logits.masked_log_softmax(&mask, 0)?.reduce_sum(&[0], None))
            .unwrap();
        assert_eq!(output, Array::scalar(f64::NEG_INFINITY).unwrap());
        assert_eq!(gradient, Array::vector(vec![0.0f64, 0.0, 0.0]).unwrap());
    }

    #[test]
    fn test_softmax_cross_entropy() {
        let logits = Array::vector(vec![9.0f32, -9.0, -9.0]).unwrap();
        let targets = Array::vector(vec![1.0f32, 0.0, 0.0]).unwrap();
        let loss = logits.softmax_cross_entropy(&targets, 0).unwrap();
        let expected_loss = (2.0 * (-18.0f64).exp()).ln_1p() as f32;
        assert_abs_diff_eq!(loss.elements::<f32>().unwrap()[0], expected_loss, epsilon = 1e-14);
        assert_eq!(
            loss,
            logits.log_softmax(0).unwrap().slice_axis(0, 0, 1, 1).unwrap().reshape([]).unwrap().neg().unwrap(),
        );

        // An excluded class with a zero target contributes `0 * log(0) = 0`.
        let logits = Array::vector(vec![f64::NEG_INFINITY, 0.0]).unwrap();
        let targets = Array::vector(vec![0.0f64, 1.0]).unwrap();
        assert_eq!(logits.softmax_cross_entropy(&targets, 0), Ok(Array::scalar(0.0f64).unwrap()));

        // Targets convert to the logits' working type and the result keeps the logits' element type.
        let logits = Array::vector(vec![bf16::from_f32(1.0), bf16::from_f32(0.0)]).unwrap();
        let targets = Array::vector(vec![0.5f64, 0.5]).unwrap();
        assert_eq!(logits.softmax_cross_entropy(&targets, 0), Ok(Array::scalar(bf16::from_bits(0x3f50)).unwrap()));
        let array_ir = ArrayIrValue::Array(logits.clone());
        assert_eq!(
            array_ir.softmax_cross_entropy(&ArrayIrValue::Array(targets.clone()), 0),
            Ok(ArrayIrValue::Array(logits.softmax_cross_entropy(&targets, 0).unwrap())),
        );
        assert_eq!(
            ArrayIrValue::Array(Array::vector(vec![f64::NEG_INFINITY, 0.0]).unwrap())
                .softmax_cross_entropy(&ArrayIrValue::Array(Array::vector(vec![0.0f64, 1.0]).unwrap()), 0),
            Ok(ArrayIrValue::Array(Array::scalar(0.0f64).unwrap())),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_multiple_axes() {
        // Several class axes are the flattened class axis in increasing axis order.
        let logits = Array::from_elements(
            ArrayType::new_static(DataType::F64, [2, 2, 2]),
            &[1.0f64, -2.0, 0.5, 3.0, 0.0, 1.0, 2.0, -1.0],
        )
        .unwrap();
        let targets = Array::from_elements(
            ArrayType::new_static(DataType::F64, [2, 2, 2]),
            &[0.1f64, 0.2, 0.3, 0.4, 0.25, 0.25, 0.25, 0.25],
        )
        .unwrap();
        assert_eq!(
            logits.softmax_cross_entropy(&targets, [1, 2]),
            Ok(logits.reshape([2, 4]).unwrap().softmax_cross_entropy(&targets.reshape([2, 4]).unwrap(), 1).unwrap()),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_validation() {
        let logits = Array::vector(vec![0.0f32, 0.0]).unwrap();
        let expected = Err(ProgramError::Type(TypeError::invalid(
            "`softmax_cross_entropy` probability targets must have the logits' shape and real floating-point elements",
        )));
        assert_eq!(logits.softmax_cross_entropy(&Array::vector(vec![1i32, 0]).unwrap(), 0), expected);
        assert_eq!(logits.softmax_cross_entropy(&Array::vector(vec![1.0f32]).unwrap(), 0), expected);
        assert_eq!(
            Array::vector(vec![1i32, 0]).unwrap().softmax_cross_entropy(&logits, 0),
            Err(ProgramError::Type(TypeError::invalid("`softmax_cross_entropy` requires real floating-point logits"))),
        );
        let (mesh, _, _) = manual_types(ArrayType::new_static(DataType::F32, [2]));
        let reduced = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh, 1).with_reduced_axes(["x"]).unwrap())
            .unwrap();
        assert_eq!(
            ArrayContext::trace(
                |(logits, targets): (_, _)| logits.softmax_cross_entropy(&targets, 0),
                (ArrayType::new_static(DataType::F32, [2]), reduced),
            )
            .map(|(output_type, _)| output_type),
            Err(ProgramError::Type(TypeError::invalid(
                "`softmax_cross_entropy` does not support unreduced or reduced inputs",
            ))),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_staging() {
        let (_, program) = ArrayContext::trace(
            |(logits, targets): (_, _)| logits.softmax_cross_entropy(&targets, 0),
            (ArrayType::new_static(DataType::F32, [2]), ArrayType::new_static(DataType::F32, [2])),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
            lambda %0:f32[2], %1:f32[2] .
            let %2:i64[] = argmax [axis=0, index_data_type=i64] %0
                %3:i64[2] = iota [type=i64[2], dimension=0]
                %4:i64[2] = broadcast [output_type=i64[2], output_axes=[]] %2
                %5:bool[2] = compare [direction=Equal] %3 %4
                %6:f32[2] = zero [type=f32[2]]
                %7:f32[2] = select %5 %0 %6
                %8:f32[] = reduce [kind=sum, axes=[0]] %7
                %9:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %8
                %10:f32[2] = sub %0 %9
                %11:f32[2] = select %5 %6 %10
                %12:f32[2] = exp %11
                %13:f32[2] = select %5 %6 %12
                %14:f32[] = reduce [kind=sum, axes=[0]] %13
                %15:f32[] = ln_1p %14
                %16:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %15
                %17:f32[2] = sub %11 %16
                %18:f32[2] = sub %9 %9
                %19:bool[2] = compare [direction=Equal] %18 %6
                %20:f32[] = constant [value=NaN]
                %21:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %20
                %22:f32[2] = select %19 %17 %21
                %23:f32[2] = zero [type=f32[2]]
                %24:f32[] = constant [value=-inf]
                %25:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %24
                %26:bool[2] = compare [direction=Equal] %1 %23
                %27:bool[2] = compare [direction=Equal] %22 %25
                %28:bool[2] = and %26 %27
                %29:f32[2] = select %28 %23 %22
                %30:f32[2] = mul %1 %29
                %31:f32[] = reduce [kind=sum, axes=[0]] %30
                %32:f32[] = neg %31
            in (%32)
        "}
            .trim_end(),
        );
        let logits = Array::vector(vec![9.0f32, -9.0]).unwrap();
        let targets = Array::vector(vec![0.0f32, 1.0]).unwrap();
        assert_eq!(
            program.interpret((logits.clone(), targets.clone())),
            Ok(logits.softmax_cross_entropy(&targets, 0).unwrap()),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_manual_variation() {
        // Varying logits with invariant targets are aligned once, before they are combined, so the staged program
        // carries a single variation transition and a loss that varies like the logits.
        let (mesh, varying, invariant) = manual_types(ArrayType::new_static(DataType::F32, [2]));
        let (output_type, program) = TracingContext::<Array, ArrayOperation<Array>>::trace_with_named_axes(
            |(logits, targets)| logits.softmax_cross_entropy(&targets, 0),
            (varying.clone(), invariant.clone()),
            vec![("x".to_string(), NamedAxis::Mesh { axis: 0, size: 2, mesh, checks_manual_variation: true })],
        )
        .unwrap();
        let (_, expected_type, _) = manual_types(ArrayType::scalar(DataType::F32));
        assert_eq!(output_type, expected_type);
        assert_eq!(
            program.to_string(),
            indoc! {"
            lambda %0:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}], %1:f32[2][sharding={mesh<['x'=2:manual]>, [{}]}] .
            let %2:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    parallel_vary [axis_name=\"x\"] %1
                %3:i64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                    argmax [axis=0, index_data_type=i64] %0
                %4:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = iota [
                    type=i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    dimension=0,
                ]
                %5:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %3
                %6:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    compare [direction=Equal] %4 %5
                %7:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    zero [type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}]]
                %8:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %6 %0 %7
                %9:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %8
                %10:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %9
                %11:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %0 %10
                %12:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %6 %7 %11
                %13:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = exp %12
                %14:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %6 %7 %13
                %15:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %14
                %16:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = ln_1p %15
                %17:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %16
                %18:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %12 %17
                %19:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %10 %10
                %20:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    compare [direction=Equal] %19 %7
                %21:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=NaN]
                %22:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %21
                %23:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %20 %18 %22
                %24:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    zero [type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}]]
                %25:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=-inf]
                %26:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %25
                %27:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    compare [direction=Equal] %2 %24
                %28:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    compare [direction=Equal] %23 %26
                %29:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = and %27 %28
                %30:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %29 %24 %23
                %31:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %2 %30
                %32:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %31
                %33:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = neg %32
            in (%33)
        "}
            .trim_end(),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_partial_evaluation() {
        // Known logits fold the whole normalization into residual inputs (the excluded-class mask and the
        // log-probabilities), which also receive the zero that the targets are compared with, because its type
        // determines it. The loss over the unknown targets remains.
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<_>| inputs[0].softmax_cross_entropy(&inputs[1], 0).map(|output| vec![output]),
            vec![ArrayType::new_static(DataType::F32, [2]), ArrayType::new_static(DataType::F32, [2])],
        )
        .unwrap();
        let logits = Array::vector(vec![0.0f32, 0.0]).unwrap();
        let targets = Array::vector(vec![0.25f32, 0.75]).unwrap();
        let known = program
            .partially_evaluate(&[
                PartialValue::Known(logits.clone()),
                PartialValue::Unknown(targets.r#type().into_owned()),
            ])
            .unwrap();
        assert_eq!(
            known.program().to_string(),
            indoc! {"
            lambda %0:f32[2], %1:f32[2], %2:bool[2], %3:f32[2] .
            let %4:bool[2] = compare [direction=Equal] %0 %1
                %5:bool[2] = and %4 %2
                %6:f32[2] = select %5 %1 %3
                %7:f32[2] = mul %0 %6
                %8:f32[] = reduce [kind=sum, axes=[0]] %7
                %9:f32[] = neg %8
            in (%9)
        "}
            .trim_end(),
        );
        assert_eq!(
            known.interpret(&EagerContext::new(), std::slice::from_ref(&targets)),
            Ok(vec![logits.softmax_cross_entropy(&targets, 0).unwrap()]),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_batching() {
        let logits = Array::matrix(2, 3, vec![9.0f64, -9.0, -9.0, 0.0, 1.0, 2.0]).unwrap();
        let targets = Array::vector(vec![1.0f64, 0.0, 0.0]).unwrap();
        let expected = logits
            .softmax_cross_entropy(&Array::matrix(2, 3, vec![1.0f64, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap(), 1)
            .unwrap();
        assert_eq!(
            batch(
                |(logits, targets)| logits.softmax_cross_entropy(&targets, 0),
                (logits, targets),
                (BatchAxis::new(0), BatchAxis::replicated()),
                BatchAxis::new(0),
                None,
            ),
            Ok(expected),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_differentiation() {
        check_gradient!(
            |logits, targets| logits.softmax_cross_entropy(&targets, 0),
            at = Array::vector(vec![-0.2f64, 0.5, 1.2]).unwrap(),
            with = Array::vector(vec![0.2f64, 0.3, 0.5]).unwrap(),
            step = 1e-5,
            tolerance = 1e-8,
        );

        // A saturated target class keeps its small loss and gradient, with the gradient summing to zero exactly.
        let logits = Array::vector(vec![9.0f32, -9.0, -9.0]).unwrap();
        let targets = Array::vector(vec![1.0f32, 0.0, 0.0]).unwrap();
        let (loss, gradient) = differentiate_at(logits)
            .with_captures(targets)
            .value_and_gradient(|logits, targets| logits.softmax_cross_entropy(&targets, 0))
            .unwrap();
        let expected_tail = (-18.0f64).exp();
        assert_abs_diff_eq!(loss.elements::<f32>().unwrap()[0], (2.0 * expected_tail).ln_1p() as f32, epsilon = 1e-14);
        let gradient = gradient.elements::<f32>().unwrap();
        let expected_gradient = (expected_tail / (1.0 + 2.0 * expected_tail)) as f32;
        assert_abs_diff_eq!(gradient[0], -2.0 * expected_gradient, epsilon = 1e-14);
        assert_abs_diff_eq!(gradient[1], expected_gradient, epsilon = 1e-14);
        assert_abs_diff_eq!(gradient[2], expected_gradient, epsilon = 1e-14);
        assert_eq!(gradient[0], -(gradient[1] + gradient[2]));
    }

    #[test]
    fn test_softmax_cross_entropy_differentiation_probability_targets() {
        let logits = Array::vector(vec![0.0f64, 0.0]).unwrap();
        let targets = Array::vector(vec![0.0f64, 1.0]).unwrap();
        let (_, gradient) = differentiate_at(targets)
            .with_captures(logits)
            .value_and_gradient(|targets, logits| logits.softmax_cross_entropy(&targets, 0))
            .unwrap();
        assert_eq!(gradient.elements::<f64>(), Ok(vec![std::f64::consts::LN_2; 2]));

        // The derivative with respect to a zero target of an excluded class is defined as zero.
        let logits = Array::vector(vec![f64::NEG_INFINITY, 0.0]).unwrap();
        let targets = Array::vector(vec![0.0f64, 1.0]).unwrap();
        let (_, gradient) = differentiate_at(targets)
            .with_captures(logits)
            .value_and_gradient(|targets, logits| logits.softmax_cross_entropy(&targets, 0))
            .unwrap();
        assert_eq!(gradient, Array::vector(vec![0.0f64, 0.0]).unwrap());
    }

    #[test]
    fn test_masked_softmax_cross_entropy() {
        // Selected logits normalize alone, while the targets retain their original probability mass.
        let logits = Array::vector(vec![1.0f64, 7.0, 3.0]).unwrap();
        let targets = Array::vector(vec![0.2f64, 0.5, 0.3]).unwrap();
        let mask = Array::vector(vec![true, false, true]).unwrap();
        let correction = (-2.0f64).exp().ln_1p();
        let expected = 0.2 * (2.0 + correction) + 0.3 * correction;
        let loss = logits.masked_softmax_cross_entropy(&targets, &mask, 0).unwrap();
        assert_eq!(loss.r#type().as_ref(), &ArrayType::scalar(DataType::F64));
        assert_abs_diff_eq!(loss.to_f64s()[0], expected, epsilon = 1e-15);
        assert_eq!(
            logits.masked_softmax_cross_entropy(&targets, &Array::vector(vec![false; 3]).unwrap(), 0),
            Ok(Array::scalar(0.0f64).unwrap()),
        );
        let array_ir = ArrayIrValue::Array(logits.clone());
        assert_eq!(
            array_ir.masked_softmax_cross_entropy(
                &ArrayIrValue::Array(targets.clone()),
                &ArrayIrValue::Array(mask.clone()),
                0,
            ),
            Ok(ArrayIrValue::Array(loss.clone())),
        );

        // Payloads outside the mask remain excluded even when they are non-finite.
        let targets = Array::vector(vec![0.2f64, f64::NAN, 0.3]).unwrap();
        assert_eq!(logits.masked_softmax_cross_entropy(&targets, &mask, 0), Ok(loss));
    }

    #[test]
    fn test_masked_softmax_cross_entropy_multiple_axes() {
        // The non-contiguous class axes must flatten the same way for logits, targets, and the asymmetric mask.
        let r#type = ArrayType::new_static(DataType::F64, [2, 2, 2]);
        let logits =
            Array::from_elements(r#type.clone(), &[1.0f64, 100.0, 2.0, -200.0, 3.0, 4.0, 1000.0, 0.0]).unwrap();
        let targets = Array::from_elements(r#type, &[0.2f64, 0.5, 0.1, 0.2, 0.3, 0.0, 0.4, 0.3]).unwrap();
        let mask = Array::from_elements(
            ArrayType::new_static(DataType::Boolean, [2, 2, 2]),
            &[true, false, false, true, true, false, false, true],
        )
        .unwrap();
        let loss = logits.masked_softmax_cross_entropy(&targets, &mask, [0, 2]).unwrap();
        assert_eq!(loss.r#type().as_ref(), &ArrayType::new_static(DataType::F64, [2]));
        let correction = (-2.0f64).exp().ln_1p();
        assert_abs_diff_eq!(loss.to_f64s()[0], 0.2 * (2.0 + correction) + 0.3 * correction, epsilon = 1e-15);
        assert_abs_diff_eq!(loss.to_f64s()[1], 40.0 + 0.5 * (-200.0f64).exp().ln_1p(), epsilon = 1e-13);
    }

    #[test]
    fn test_masked_softmax_cross_entropy_validation() {
        let logits = Array::vector(vec![0.0f32, 0.0]).unwrap();
        let targets = Array::vector(vec![0.5f32, 0.5]).unwrap();
        assert_eq!(
            logits.masked_softmax_cross_entropy(&targets, &Array::vector(vec![true]).unwrap(), 0),
            Err(ProgramError::Type(TypeError::invalid(
                "`masked_softmax_cross_entropy` mask must be a Boolean array with the logits' shape",
            ))),
        );
        assert_eq!(
            logits.masked_softmax_cross_entropy(
                &Array::vector(vec![1i32, 0]).unwrap(),
                &Array::vector(vec![true, true]).unwrap(),
                0,
            ),
            Err(ProgramError::Type(TypeError::invalid(
                "`masked_softmax_cross_entropy` probability targets must have the logits' shape and real floating-point \
                 elements",
            ))),
        );
    }

    #[test]
    fn test_masked_softmax_cross_entropy_manual_variation() {
        // The masks vary while logits and targets are replicated. Aligning the logits inside the manual region
        // must make their pullback sum the two devices' distinct masked-loss contributions.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let replicated = Sharding::replicated(mesh.clone(), 2);
        let sharded_mask =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated])
                .unwrap();
        let sharded_loss = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let input_type = ArrayType::new_static(DataType::F64, [1, 3]).with_sharding(replicated.clone()).unwrap();
        let logits = ArrayIrValue::Array(Array::from_elements(input_type.clone(), &[0.0f64; 3]).unwrap());
        let targets = ArrayIrValue::Array(Array::from_elements(input_type.clone(), &[0.2f64, 0.5, 0.3]).unwrap());
        let mask = ArrayIrValue::Array(
            Array::from_elements(
                ArrayType::new_static(DataType::Boolean, [2, 3]).with_sharding(sharded_mask.clone()).unwrap(),
                &[true, false, true, false, true, true],
            )
            .unwrap(),
        );
        let ((_, loss), gradient) = differentiate_at(logits)
            .with_captures((targets, mask))
            .with_auxiliary_output()
            .value_and_gradient(|logits, (targets, mask)| {
                let loss = shard_map(
                    |(logits, targets, mask): (
                        ProjectedValue<ArrayType, DomainTracer<ArrayIrTracingContext>>,
                        ProjectedValue<ArrayType, DomainTracer<ArrayIrTracingContext>>,
                        ProjectedValue<ArrayType, DomainTracer<ArrayIrTracingContext>>,
                    )| logits.masked_softmax_cross_entropy(&targets, &mask, 1),
                    (
                        ValueProjection::<ArrayType>::into_projected(logits)?,
                        ValueProjection::<ArrayType>::into_projected(targets)?,
                        ValueProjection::<ArrayType>::into_projected(mask)?,
                    ),
                    mesh,
                    (replicated.clone(), replicated, sharded_mask),
                    sharded_loss.clone(),
                    ShardMapOptions::new(),
                )?;
                Ok::<_, ProgramError>((loss.reduce_sum(&[0], None)?.into_value(), loss.into_value()))
            })
            .unwrap();
        let loss = array(loss);
        assert_eq!(
            loss.r#type().as_ref(),
            &ArrayType::new_static(DataType::F64, [2]).with_sharding(sharded_loss).unwrap(),
        );
        assert_abs_diff_eq!(loss.to_f64s()[0], 0.5 * std::f64::consts::LN_2, epsilon = 1e-15);
        assert_abs_diff_eq!(loss.to_f64s()[1], 0.8 * std::f64::consts::LN_2, epsilon = 1e-15);
        let gradient = array(gradient);
        assert_eq!(gradient.r#type().as_ref(), &input_type);
        let gradient = gradient.to_f64s();
        assert_abs_diff_eq!(gradient[0], 0.05, epsilon = 1e-15);
        assert_abs_diff_eq!(gradient[1], -0.1, epsilon = 1e-15);
        assert_abs_diff_eq!(gradient[2], 0.05, epsilon = 1e-15);
    }

    #[test]
    fn test_masked_softmax_cross_entropy_partial_evaluation() {
        // Known logits and mask leave only the loss over the unknown targets, including safe target coefficients.
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<_>| {
                inputs[0].masked_softmax_cross_entropy(&inputs[1], &inputs[2], 0).map(|output| vec![output])
            },
            vec![
                ArrayType::new_static(DataType::F64, [3]),
                ArrayType::new_static(DataType::F64, [3]),
                ArrayType::new_static(DataType::Boolean, [3]),
            ],
        )
        .unwrap();
        let logits = Array::vector(vec![1.0f64, 7.0, 3.0]).unwrap();
        let targets = Array::vector(vec![0.2f64, 0.5, 0.3]).unwrap();
        let mask = Array::vector(vec![true, false, true]).unwrap();
        let known = program
            .partially_evaluate(&[
                PartialValue::Known(logits),
                PartialValue::Unknown(targets.r#type().into_owned()),
                PartialValue::Known(mask),
            ])
            .unwrap();
        assert_eq!(
            known.program().to_string(),
            indoc! {"
                lambda %0:f64[3], %1:f64[3], %2:bool[3], %3:f64[3], %4:bool[3] .
                let %5:bool[3] = compare [direction=Equal] %0 %1
                    %6:bool[3] = and %5 %2
                    %7:f64[3] = select %6 %1 %3
                    %8:f64[3] = select %4 %7 %1
                    %9:f64[3] = mul %0 %8
                    %10:f64[3] = select %4 %9 %1
                    %11:f64[] = reduce [kind=sum, axes=[0]] %10
                    %12:f64[] = neg %11
                in (%12)
            "}
            .trim_end(),
        );
        let output = known.interpret(&EagerContext::new(), &[targets]).unwrap();
        assert_eq!(output[0].r#type().as_ref(), &ArrayType::scalar(DataType::F64));
        let correction = (-2.0f64).exp().ln_1p();
        assert_abs_diff_eq!(output[0].to_f64s()[0], 0.2 * (2.0 + correction) + 0.3 * correction, epsilon = 1e-15);
    }

    #[test]
    fn test_masked_softmax_cross_entropy_batching() {
        let logits = Array::matrix(2, 3, vec![1.0f64, 7.0, 3.0, 3.0, 7.0, 1.0]).unwrap();
        let targets = Array::vector(vec![0.2f64, 0.5, 0.3]).unwrap();
        let mask = Array::vector(vec![true, false, true]).unwrap();
        let loss = batch(
            |(logits, targets, mask)| logits.masked_softmax_cross_entropy(&targets, &mask, 0),
            (logits, targets, mask),
            (BatchAxis::new(0), BatchAxis::replicated(), BatchAxis::replicated()),
            BatchAxis::new(0),
            None,
        )
        .unwrap();
        assert_eq!(loss.r#type().as_ref(), &ArrayType::new_static(DataType::F64, [2]));
        let correction = (-2.0f64).exp().ln_1p();
        assert_abs_diff_eq!(loss.to_f64s()[0], 0.2 * (2.0 + correction) + 0.3 * correction, epsilon = 1e-15);
        assert_abs_diff_eq!(loss.to_f64s()[1], 0.2 * correction + 0.3 * (2.0 + correction), epsilon = 1e-15);
    }

    #[test]
    fn test_masked_softmax_cross_entropy_differentiation() {
        // The gradient is the selected target mass times the selected probabilities minus the selected targets.
        let logits = Array::vector(vec![1.0f64, 7.0, 3.0]).unwrap();
        let targets = Array::vector(vec![0.2f64, 0.5, 0.3]).unwrap();
        let mask = Array::vector(vec![true, false, true]).unwrap();
        let (_, gradient) = differentiate_at(logits)
            .with_captures((targets, mask))
            .value_and_gradient(|logits, (targets, mask)| logits.masked_softmax_cross_entropy(&targets, &mask, 0))
            .unwrap();
        let probability = (-2.0f64).exp() / (1.0 + (-2.0f64).exp());
        let gradient = gradient.to_f64s();
        assert_abs_diff_eq!(gradient[0], 0.5 * probability - 0.2, epsilon = 1e-15);
        assert_eq!(gradient[1], 0.0);
        assert_abs_diff_eq!(gradient[2], 0.5 * (1.0 - probability) - 0.3, epsilon = 1e-15);
    }

    #[test]
    fn test_masked_softmax_cross_entropy_differentiation_probability_targets() {
        let logits = Array::vector(vec![1.0f64, 7.0, 3.0]).unwrap();
        let targets = Array::vector(vec![0.2f64, 0.5, 0.3]).unwrap();
        let mask = Array::vector(vec![true, false, true]).unwrap();
        let gradient = differentiate_at(targets)
            .with_captures((logits, mask))
            .gradient(|targets, (logits, mask)| logits.masked_softmax_cross_entropy(&targets, &mask, 0))
            .unwrap();
        let correction = (-2.0f64).exp().ln_1p();
        assert_eq!(gradient.r#type().as_ref(), &ArrayType::new_static(DataType::F64, [3]));
        let gradient = gradient.elements::<f64>().unwrap();
        assert_abs_diff_eq!(gradient[0], 2.0 + correction, epsilon = 1e-15);
        assert_eq!(gradient[1], 0.0);
        assert_abs_diff_eq!(gradient[2], correction, epsilon = 1e-15);
    }

    #[test]
    fn test_masked_softmax_cross_entropy_differentiation_empty_mask() {
        let logits = Array::vector(vec![1.0f64, 7.0, 3.0]).unwrap();
        let targets = Array::vector(vec![0.2f64, 0.5, 0.3]).unwrap();
        let mask = Array::vector(vec![false; 3]).unwrap();
        assert_eq!(
            differentiate_at((logits, targets))
                .with_captures(mask)
                .value_and_gradient(|(logits, targets), mask| logits.masked_softmax_cross_entropy(&targets, &mask, 0)),
            Ok((
                Array::scalar(0.0f64).unwrap(),
                (Array::vector(vec![0.0f64; 3]).unwrap(), Array::vector(vec![0.0f64; 3]).unwrap()),
            )),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_with_integer_labels() {
        let logits = Array::matrix(2, 3, vec![9.0f32, -9.0, -9.0, -9.0, 9.0, -9.0]).unwrap();
        let labels = Array::vector(vec![0i32, 1]).unwrap();
        let loss = logits.softmax_cross_entropy_with_integer_labels(&labels, -1).unwrap();
        assert_eq!(loss.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [2]));
        let loss = loss.elements::<f32>().unwrap();
        let expected = (2.0 * (-18.0f64).exp()).ln_1p() as f32;
        assert_abs_diff_eq!(loss[0], expected, epsilon = 1e-14);
        assert_abs_diff_eq!(loss[1], expected, epsilon = 1e-14);
        let singleton = Array::vector(vec![2.0f32]).unwrap();
        assert_eq!(
            singleton.softmax_cross_entropy_with_integer_labels(&Array::scalar(0i32).unwrap(), 0),
            Ok(Array::scalar(0.0f32).unwrap()),
        );
        for label in [-1i64, 1] {
            assert!(
                singleton
                    .softmax_cross_entropy_with_integer_labels(&Array::scalar(label).unwrap(), 0)
                    .unwrap()
                    .elements::<f32>()
                    .unwrap()[0]
                    .is_nan(),
            );
        }
        let array_ir = ArrayIrValue::Array(logits.clone());
        assert_eq!(
            array_ir.softmax_cross_entropy_with_integer_labels(&ArrayIrValue::Array(labels.clone()), -1),
            Ok(ArrayIrValue::Array(logits.softmax_cross_entropy_with_integer_labels(&labels, -1).unwrap())),
        );
        assert_eq!(
            ArrayIrValue::Array(singleton.clone())
                .softmax_cross_entropy_with_integer_labels(&ArrayIrValue::Array(Array::scalar(0i32).unwrap()), 0),
            Ok(ArrayIrValue::Array(Array::scalar(0.0f32).unwrap())),
        );
        let output = array(
            ArrayIrValue::Array(singleton)
                .softmax_cross_entropy_with_integer_labels(&ArrayIrValue::Array(Array::scalar(1i32).unwrap()), 0)
                .unwrap(),
        );
        assert!(output.to_f64s()[0].is_nan());
    }

    #[test]
    fn test_softmax_cross_entropy_with_integer_labels_multiple_axes() {
        // A label indexes the classes flattened in increasing axis order.
        let logits = Array::from_elements(
            ArrayType::new_static(DataType::F64, [2, 2, 2]),
            &[1.0f64, -2.0, 0.5, 3.0, 0.0, 1.0, 2.0, -1.0],
        )
        .unwrap();
        let labels = Array::vector(vec![3i32, 2]).unwrap();
        assert_eq!(
            logits.softmax_cross_entropy_with_integer_labels(&labels, [1, 2]),
            Ok(logits.reshape([2, 4]).unwrap().softmax_cross_entropy_with_integer_labels(&labels, 1).unwrap()),
        );
        let labels = Array::vector(vec![1i32, 3]).unwrap();
        assert_eq!(
            logits.softmax_cross_entropy_with_integer_labels(&labels, [0, 2]),
            Ok(logits
                .transpose([1, 0, 2])
                .unwrap()
                .reshape([2, 4])
                .unwrap()
                .softmax_cross_entropy_with_integer_labels(&labels, 1)
                .unwrap()),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_with_integer_labels_validation() {
        let logits = Array::vector(vec![0.0f32, 0.0]).unwrap();
        let expected = Err(ProgramError::Type(TypeError::invalid(
            "`softmax_cross_entropy_with_integer_labels` labels must have the logits' shape with the class axes \
             removed and integer elements",
        )));
        assert_eq!(logits.softmax_cross_entropy_with_integer_labels(&Array::vector(vec![0i32]).unwrap(), 0), expected);
        assert_eq!(logits.softmax_cross_entropy_with_integer_labels(&Array::scalar(0.0f32).unwrap(), 0), expected);
        assert_eq!(
            logits.softmax_cross_entropy_with_integer_labels(&Array::scalar(0i32).unwrap(), 2),
            Err(ProgramError::Type(TypeError::invalid(
                "`softmax_cross_entropy_with_integer_labels` axis 2 is out of bounds for rank 1",
            ))),
        );
        let (mesh, _, _) = manual_types(ArrayType::new_static(DataType::F32, [2]));
        let reduced = ArrayType::scalar(DataType::I32)
            .with_sharding(Sharding::replicated(mesh, 0).with_reduced_axes(["x"]).unwrap())
            .unwrap();
        assert_eq!(
            ArrayContext::trace(
                |(logits, labels): (_, _)| logits.softmax_cross_entropy_with_integer_labels(&labels, 0),
                (ArrayType::new_static(DataType::F32, [2]), reduced),
            )
            .map(|(output_type, _)| output_type),
            Err(ProgramError::Type(TypeError::invalid(
                "`softmax_cross_entropy_with_integer_labels` does not support unreduced or reduced inputs",
            ))),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_with_integer_labels_staging() {
        let (_, program) = ArrayContext::trace(
            |(logits, labels)| logits.softmax_cross_entropy_with_integer_labels(&labels, -1),
            (ArrayType::new_static(DataType::F32, [2, 3]), ArrayType::new_static(DataType::I32, [2])),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
            lambda %0:f32[2, 3], %1:i32[2] .
            let %2:i64[2] = convert_element_type [data_type=i64] %1
                %3:i64[2] = argmax [axis=1, index_data_type=i64] %0
                %4:i64[2, 3] = iota [type=i64[2, 3], dimension=1]
                %5:i64[2, 3] = broadcast [output_type=i64[2, 3], output_axes=[0]] %3
                %6:bool[2, 3] = compare [direction=Equal] %4 %5
                %7:f32[2, 3] = zero [type=f32[2, 3]]
                %8:f32[2, 3] = select %6 %0 %7
                %9:f32[2] = reduce [kind=sum, axes=[1]] %8
                %10:f32[2, 3] = broadcast [output_type=f32[2, 3], output_axes=[0]] %9
                %11:f32[2, 3] = sub %0 %10
                %12:f32[2, 3] = select %6 %7 %11
                %13:f32[2, 3] = exp %12
                %14:f32[2, 3] = select %6 %7 %13
                %15:f32[2] = reduce [kind=sum, axes=[1]] %14
                %16:f32[2] = ln_1p %15
                %17:f32[2, 3] = broadcast [output_type=f32[2, 3], output_axes=[0]] %16
                %18:f32[2, 3] = sub %12 %17
                %19:f32[2, 3] = sub %10 %10
                %20:bool[2, 3] = compare [direction=Equal] %19 %7
                %21:f32[] = constant [value=NaN]
                %22:f32[2, 3] = broadcast [output_type=f32[2, 3], output_axes=[]] %21
                %23:f32[2, 3] = select %20 %18 %22
                %24:i64[2, 3] = iota [type=i64[2, 3], dimension=1]
                %25:i64[2, 3] = broadcast [output_type=i64[2, 3], output_axes=[0]] %2
                %26:bool[2, 3] = compare [direction=Equal] %24 %25
                %27:f32[2, 3] = zero [type=f32[2, 3]]
                %28:f32[2, 3] = select %26 %23 %27
                %29:f32[2] = reduce [kind=sum, axes=[1]] %28
                %30:f32[2] = neg %29
                %31:i64[2, 3] = convert_element_type [data_type=i64] %26
                %32:i64[2] = reduce [kind=sum, axes=[1]] %31
                %33:i64[2] = zero [type=i64[2]]
                %34:bool[2] = compare [direction=GreaterThan] %32 %33
                %35:f32[] = constant [value=NaN]
                %36:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %35
                %37:f32[2] = select %34 %30 %36
            in (%37)
        "}
            .trim_end(),
        );
        let logits = Array::matrix(2, 3, vec![9.0f32, -9.0, -9.0, -9.0, 9.0, -9.0]).unwrap();
        let labels = Array::vector(vec![0i32, 2]).unwrap();
        assert_eq!(
            program.interpret((logits.clone(), labels.clone())),
            Ok(logits.softmax_cross_entropy_with_integer_labels(&labels, -1).unwrap()),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_with_integer_labels_manual_variation() {
        // Labels and logits may vary over different manual axes: the invariant one is aligned before the class
        // coordinates, which carry the logits' variation, are compared with the labels.
        let (mesh, varying, invariant) = manual_types(ArrayType::new_static(DataType::F32, [2]));
        let (_, varying_labels, invariant_labels) = manual_types(ArrayType::scalar(DataType::I32));
        let named_axes = vec![(
            "x".to_string(),
            NamedAxis::Mesh { axis: 0, size: 2, mesh: mesh.clone(), checks_manual_variation: true },
        )];
        let (output_type, program) = TracingContext::<Array, ArrayOperation<Array>>::trace_with_named_axes(
            |(logits, labels)| logits.softmax_cross_entropy_with_integer_labels(&labels, 0),
            (varying, invariant_labels),
            named_axes.clone(),
        )
        .unwrap();
        let (_, varying_loss, _) = manual_types(ArrayType::scalar(DataType::F32));
        assert_eq!(output_type, varying_loss);
        assert_eq!(
            program.to_string(),
            indoc! {"
            lambda %0:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}], %1:i32[][sharding={mesh<['x'=2:manual]>, []}] .
            let %2:i64[][sharding={mesh<['x'=2:manual]>, []}] = convert_element_type [data_type=i64] %1
                %3:i64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = parallel_vary [axis_name=\"x\"] %2
                %4:i64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                    argmax [axis=0, index_data_type=i64] %0
                %5:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = iota [
                    type=i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    dimension=0,
                ]
                %6:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %4
                %7:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    compare [direction=Equal] %5 %6
                %8:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    zero [type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}]]
                %9:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %7 %0 %8
                %10:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %9
                %11:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %10
                %12:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %0 %11
                %13:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %7 %8 %12
                %14:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = exp %13
                %15:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %7 %8 %14
                %16:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %15
                %17:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = ln_1p %16
                %18:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %17
                %19:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %13 %18
                %20:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %11 %11
                %21:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    compare [direction=Equal] %20 %8
                %22:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=NaN]
                %23:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %22
                %24:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %21 %19 %23
                %25:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = iota [
                    type=i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    dimension=0,
                ]
                %26:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %3
                %27:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    compare [direction=Equal] %25 %26
                %28:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    zero [type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}]]
                %29:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %27 %24 %28
                %30:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %29
                %31:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = neg %30
                %32:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    convert_element_type [data_type=i64] %27
                %33:i64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %32
                %34:i64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                    zero [type=i64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}]]
                %35:bool[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                    compare [direction=GreaterThan] %33 %34
                %36:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=NaN]
                %37:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = select %35 %31 %36
            in (%37)
        "}
            .trim_end(),
        );

        // Varying labels with invariant logits vary the logits first, so the loss varies too.
        let (output_type, program) = TracingContext::<Array, ArrayOperation<Array>>::trace_with_named_axes(
            |(logits, labels)| logits.softmax_cross_entropy_with_integer_labels(&labels, 0),
            (invariant, varying_labels),
            named_axes,
        )
        .unwrap();
        assert_eq!(output_type, varying_loss);
        assert_eq!(
            program.to_string(),
            indoc! {"
            lambda %0:f32[2][sharding={mesh<['x'=2:manual]>, [{}]}], %1:i32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] .
            let %2:i64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                convert_element_type [data_type=i64] %1
                %3:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    parallel_vary [axis_name=\"x\"] %0
                %4:i64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                    argmax [axis=0, index_data_type=i64] %3
                %5:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = iota [
                    type=i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    dimension=0,
                ]
                %6:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %4
                %7:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    compare [direction=Equal] %5 %6
                %8:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    zero [type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}]]
                %9:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %7 %3 %8
                %10:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %9
                %11:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %10
                %12:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %3 %11
                %13:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %7 %8 %12
                %14:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = exp %13
                %15:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %7 %8 %14
                %16:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %15
                %17:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = ln_1p %16
                %18:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %17
                %19:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %13 %18
                %20:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %11 %11
                %21:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    compare [direction=Equal] %20 %8
                %22:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=NaN]
                %23:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %22
                %24:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %21 %19 %23
                %25:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = iota [
                    type=i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    dimension=0,
                ]
                %26:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %2
                %27:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    compare [direction=Equal] %25 %26
                %28:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    zero [type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}]]
                %29:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %27 %24 %28
                %30:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %29
                %31:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = neg %30
                %32:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    convert_element_type [data_type=i64] %27
                %33:i64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %32
                %34:i64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                    zero [type=i64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}]]
                %35:bool[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                    compare [direction=GreaterThan] %33 %34
                %36:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=NaN]
                %37:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = select %35 %31 %36
            in (%37)
        "}
            .trim_end(),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_with_integer_labels_shard_map() {
        // The reference emulation of `shard_map` executes the manual-region program: each device holds two rows of the
        // logits and the same two replicated labels, which the loss aligns to the varying logits, and the per-device
        // losses and their gradient equal the unsharded ones.
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharded_rows =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated])
                .unwrap();
        let sharded = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.clone(), 1);
        let logits = Array::from_elements(
            ArrayType::new_static(DataType::F32, [4, 3]).with_sharding(sharded_rows.clone()).unwrap(),
            &[9.0f32, -9.0, -9.0, 0.0, 1.0, 2.0, -9.0, 9.0, -9.0, 2.0, 1.0, 0.0],
        )
        .unwrap();
        let labels = Array::from_elements(
            ArrayType::new_static(DataType::I32, [2]).with_sharding(replicated.clone()).unwrap(),
            &[0i32, 2],
        )
        .unwrap();
        let tiled_labels = Array::vector(vec![0i32, 2, 0, 2]).unwrap();
        let ((_, loss), gradient) = differentiate_at(ArrayIrValue::Array(logits.clone()))
            .with_captures(ArrayIrValue::Array(labels))
            .with_auxiliary_output()
            .value_and_gradient(|logits, labels| {
                let loss = shard_map(
                    |(logits, labels): (
                        ProjectedValue<ArrayType, DomainTracer<ArrayIrTracingContext>>,
                        ProjectedValue<ArrayType, DomainTracer<ArrayIrTracingContext>>,
                    )| logits.softmax_cross_entropy_with_integer_labels(&labels, 1),
                    (
                        ValueProjection::<ArrayType>::into_projected(logits)?,
                        ValueProjection::<ArrayType>::into_projected(labels)?,
                    ),
                    mesh,
                    (sharded_rows, replicated),
                    sharded.clone(),
                    ShardMapOptions::new(),
                )?;
                Ok::<_, ProgramError>((loss.reduce_sum(&[0], None)?.into_value(), loss.into_value()))
            })
            .unwrap();
        let loss = array(loss);
        let expected_loss = logits.softmax_cross_entropy_with_integer_labels(&tiled_labels, 1).unwrap();
        assert_eq!(
            loss,
            Array::from_elements(
                ArrayType::new_static(DataType::F32, [4]).with_sharding(sharded).unwrap(),
                &expected_loss.elements::<f32>().unwrap(),
            )
            .unwrap(),
        );
        let gradient = array(gradient);
        assert_eq!(gradient.r#type(), logits.r#type());
        let expected_gradient = differentiate_at(logits)
            .with_captures(tiled_labels)
            .gradient(|logits, labels| {
                logits.softmax_cross_entropy_with_integer_labels(&labels, 1)?.reduce_sum(&[0], None)
            })
            .unwrap();
        assert_eq!(gradient, expected_gradient);
    }

    #[test]
    fn test_softmax_cross_entropy_with_integer_labels_partial_evaluation() {
        // Known labels fold the class mask, the validity test, and the constants into residual inputs; the
        // normalization of the unknown logits remains.
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<_>| {
                inputs[0].softmax_cross_entropy_with_integer_labels(&inputs[1], 0).map(|output| vec![output])
            },
            vec![ArrayType::new_static(DataType::F32, [2]), ArrayType::scalar(DataType::I32)],
        )
        .unwrap();
        let logits = Array::vector(vec![9.0f32, -9.0]).unwrap();
        let labels = Array::scalar(1i32).unwrap();
        let known = program
            .partially_evaluate(&[
                PartialValue::Unknown(logits.r#type().into_owned()),
                PartialValue::Known(labels.clone()),
            ])
            .unwrap();
        assert_eq!(
            known.program().to_string(),
            indoc! {"
            lambda %0:f32[2], %1:i64[2], %2:f32[2], %3:f32[2], %4:bool[2], %5:f32[2], %6:bool[], %7:f32[] .
            let %8:i64[] = argmax [axis=0, index_data_type=i64] %0
                %9:i64[2] = broadcast [output_type=i64[2], output_axes=[]] %8
                %10:bool[2] = compare [direction=Equal] %1 %9
                %11:f32[2] = select %10 %0 %2
                %12:f32[] = reduce [kind=sum, axes=[0]] %11
                %13:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %12
                %14:f32[2] = sub %0 %13
                %15:f32[2] = select %10 %2 %14
                %16:f32[2] = exp %15
                %17:f32[2] = select %10 %2 %16
                %18:f32[] = reduce [kind=sum, axes=[0]] %17
                %19:f32[] = ln_1p %18
                %20:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %19
                %21:f32[2] = sub %15 %20
                %22:f32[2] = sub %13 %13
                %23:bool[2] = compare [direction=Equal] %22 %2
                %24:f32[2] = select %23 %21 %3
                %25:f32[2] = select %4 %24 %5
                %26:f32[] = reduce [kind=sum, axes=[0]] %25
                %27:f32[] = neg %26
                %28:f32[] = select %6 %27 %7
            in (%28)
        "}
            .trim_end(),
        );
        assert_eq!(
            known.interpret(&EagerContext::new(), std::slice::from_ref(&logits)),
            Ok(vec![logits.softmax_cross_entropy_with_integer_labels(&labels, 0).unwrap()]),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_with_integer_labels_batching() {
        let logits = Array::matrix(2, 3, vec![9.0f64, -9.0, -9.0, 0.0, 1.0, 2.0]).unwrap();
        let labels = Array::vector(vec![0i32, 2]).unwrap();
        assert_eq!(
            batch(
                |(logits, labels)| logits.softmax_cross_entropy_with_integer_labels(&labels, 0),
                (logits.clone(), labels.clone()),
                (BatchAxis::new(0), BatchAxis::new(0)),
                BatchAxis::new(0),
                None,
            ),
            Ok(logits.softmax_cross_entropy_with_integer_labels(&labels, 1).unwrap()),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_with_integer_labels_differentiation() {
        check_gradient!(
            |logits, labels| logits.softmax_cross_entropy_with_integer_labels(&labels, 0),
            at = Array::vector(vec![-0.2f64, 0.5, 1.2]).unwrap(),
            with = Array::scalar(1i32).unwrap(),
            step = 1e-5,
            tolerance = 1e-8,
        );
        let logits = Array::matrix(2, 3, vec![9.0f32, -9.0, -9.0, -9.0, 9.0, -9.0]).unwrap();
        let labels = Array::vector(vec![0i32, 1]).unwrap();
        let (_, gradient) = differentiate_at(logits)
            .with_captures(labels)
            .value_and_gradient(|logits, labels| {
                logits.softmax_cross_entropy_with_integer_labels(&labels, -1)?.reduce_sum(&[0], None)
            })
            .unwrap();
        let gradient = gradient.elements::<f32>().unwrap();
        let tail = (-18.0f64).exp();
        let probability = (tail / (1.0 + 2.0 * tail)) as f32;
        assert_abs_diff_eq!(gradient[0], -2.0 * probability, epsilon = 1e-14);
        assert_abs_diff_eq!(gradient[1], probability, epsilon = 1e-14);
        assert_abs_diff_eq!(gradient[2], probability, epsilon = 1e-14);
        assert_abs_diff_eq!(gradient[3], probability, epsilon = 1e-14);
        assert_abs_diff_eq!(gradient[4], -2.0 * probability, epsilon = 1e-14);
        assert_abs_diff_eq!(gradient[5], probability, epsilon = 1e-14);
        assert_eq!(gradient[0], -(gradient[1] + gradient[2]));
        assert_eq!(gradient[4], -(gradient[3] + gradient[5]));
    }

    #[test]
    fn test_masked_softmax_cross_entropy_with_integer_labels() {
        // The loss is the negative masked log-probability of the labeled class: a label naming an unselected class
        // yields an infinite loss, a row without any selected class has zero loss, and a label outside the class
        // range remains NaN.
        let logits = Array::matrix(2, 3, vec![1.0f64, 7.0, 3.0, 1.0, 7.0, 3.0]).unwrap();
        let mask = Array::matrix(2, 3, vec![true, false, true, true, false, true]).unwrap();
        let labels = Array::vector(vec![0i32, 1]).unwrap();
        let loss = logits.masked_softmax_cross_entropy_with_integer_labels(&labels, &mask, 1).unwrap().to_f64s();
        let expected = Array::vector(vec![1.0f64, 3.0])
            .unwrap()
            .softmax_cross_entropy_with_integer_labels(&Array::scalar(0i32).unwrap(), 0)
            .unwrap()
            .to_f64s();
        assert_eq!(loss, vec![expected[0], f64::INFINITY]);
        let unselected = Array::matrix(2, 3, vec![false; 6]).unwrap();
        assert_eq!(
            logits.masked_softmax_cross_entropy_with_integer_labels(
                &Array::vector(vec![0i32, 5]).unwrap(),
                &unselected,
                1,
            ),
            Ok(Array::vector(vec![0.0f64, 0.0]).unwrap()),
        );
        assert!(
            logits
                .masked_softmax_cross_entropy_with_integer_labels(&Array::vector(vec![3i32, -1]).unwrap(), &mask, 1)
                .unwrap()
                .to_f64s()
                .iter()
                .all(|value| value.is_nan()),
        );
        let array_ir = ArrayIrValue::Array(logits.clone());
        assert_eq!(
            array_ir.masked_softmax_cross_entropy_with_integer_labels(
                &ArrayIrValue::Array(labels.clone()),
                &ArrayIrValue::Array(mask.clone()),
                1,
            ),
            Ok(ArrayIrValue::Array(
                logits.masked_softmax_cross_entropy_with_integer_labels(&labels, &mask, 1).unwrap()
            )),
        );
    }

    #[test]
    fn test_masked_softmax_cross_entropy_with_integer_labels_multiple_axes() {
        let logits = Array::from_elements(
            ArrayType::new_static(DataType::F64, [2, 2, 2]),
            &[1.0f64, 100.0, 2.0, -200.0, 3.0, 4.0, 1000.0, 0.0],
        )
        .unwrap();
        let mask = Array::from_elements(
            ArrayType::new_static(DataType::Boolean, [2, 2, 2]),
            &[true, false, false, true, true, false, false, true],
        )
        .unwrap();
        let labels = Array::vector(vec![0i32, 3]).unwrap();
        let loss = logits.masked_softmax_cross_entropy_with_integer_labels(&labels, &mask, [0, 2]).unwrap();
        assert_eq!(loss.r#type().as_ref(), &ArrayType::new_static(DataType::F64, [2]));
        let loss = loss.elements::<f64>().unwrap();
        assert_abs_diff_eq!(loss[0], 2.0 + (-2.0f64).exp().ln_1p(), epsilon = 1e-15);
        assert_abs_diff_eq!(loss[1], (-200.0f64).exp().ln_1p(), epsilon = 1e-100);
    }

    #[test]
    fn test_masked_softmax_cross_entropy_with_integer_labels_validation() {
        let logits = Array::vector(vec![0.0f32, 0.0]).unwrap();
        let labels = Array::scalar(0i32).unwrap();
        assert_eq!(
            logits.masked_softmax_cross_entropy_with_integer_labels(&labels, &Array::vector(vec![true]).unwrap(), 0),
            Err(ProgramError::Type(TypeError::invalid(
                "`masked_softmax_cross_entropy_with_integer_labels` mask must be a Boolean array \
                 with the logits' shape",
            ))),
        );
        assert_eq!(
            logits.masked_softmax_cross_entropy_with_integer_labels(
                &Array::scalar(0.0f32).unwrap(),
                &Array::vector(vec![true, true]).unwrap(),
                0,
            ),
            Err(ProgramError::Type(TypeError::invalid(
                "`masked_softmax_cross_entropy_with_integer_labels` labels must have the logits' shape with the class \
                 axes removed and integer elements",
            ))),
        );
    }

    #[test]
    fn test_masked_softmax_cross_entropy_with_integer_labels_batching() {
        let logits = Array::matrix(2, 3, vec![1.0f64, 7.0, 3.0, 3.0, 7.0, 1.0]).unwrap();
        let labels = Array::scalar(0i32).unwrap();
        let mask = Array::matrix(2, 3, vec![true, false, true, false, true, true]).unwrap();
        let loss = batch(
            |(logits, labels, mask)| logits.masked_softmax_cross_entropy_with_integer_labels(&labels, &mask, 0),
            (logits, labels, mask),
            (BatchAxis::new(0), BatchAxis::replicated(), BatchAxis::new(0)),
            BatchAxis::new(0),
            None,
        )
        .unwrap();
        assert_eq!(loss.r#type().as_ref(), &ArrayType::new_static(DataType::F64, [2]));
        let loss = loss.elements::<f64>().unwrap();
        assert_abs_diff_eq!(loss[0], 2.0 + (-2.0f64).exp().ln_1p(), epsilon = 1e-15);
        assert_eq!(loss[1], f64::INFINITY);
    }

    #[test]
    fn test_masked_softmax_cross_entropy_with_integer_labels_differentiation() {
        let logits = Array::vector(vec![1.0f64, 7.0, 3.0]).unwrap();
        let mask = Array::vector(vec![true, false, true]).unwrap();
        let (_, gradient) = differentiate_at(logits)
            .with_captures((Array::scalar(0i32).unwrap(), mask))
            .value_and_gradient(|logits, (labels, mask)| {
                logits.masked_softmax_cross_entropy_with_integer_labels(&labels, &mask, 0)
            })
            .unwrap();
        let probability = (-2.0f64).exp() / (1.0 + (-2.0f64).exp());
        let gradient = gradient.to_f64s();
        assert_abs_diff_eq!(gradient[0], probability - 1.0, epsilon = 1e-15);
        assert_eq!(gradient[1], 0.0);
        assert_abs_diff_eq!(gradient[2], 1.0 - probability, epsilon = 1e-15);
    }

    #[test]
    fn test_masked_softmax_cross_entropy_with_integer_labels_differentiation_empty_mask() {
        let logits = Array::vector(vec![1.0f64, 7.0, 3.0]).unwrap();
        let labels = Array::scalar(9i32).unwrap();
        let mask = Array::vector(vec![false; 3]).unwrap();
        assert_eq!(
            differentiate_at(logits).with_captures((labels, mask)).value_and_gradient(|logits, (labels, mask)| {
                logits.masked_softmax_cross_entropy_with_integer_labels(&labels, &mask, 0)
            },),
            Ok((Array::scalar(0.0f64).unwrap(), Array::vector(vec![0.0f64; 3]).unwrap())),
        );
    }

    #[test]
    fn test_softmax_composite_call() {
        // Calls compute what the capability computes bit for bit, including rows with NaN, with positive infinity,
        // with only excluded classes, with ties, with one excluded class, and with a saturated maximum.
        let function = softmax::<ArrayContext>(-1);
        let (nan, infinity) = (f32::NAN, f32::INFINITY);
        let logits = Array::matrix(
            6,
            3,
            vec![
                nan, 0.0, 1.0, infinity, 0.0, 1.0, -infinity, -infinity, -infinity, 0.0, 0.0, 0.0, -infinity, 0.0, 1.0,
                9.0, -9.0, -9.0,
            ],
        )
        .unwrap();
        let output = function.call(logits.clone()).unwrap();
        assert_eq!(bits(&output), bits(&logits.softmax(-1).unwrap()));
        let output = output.elements::<f32>().unwrap();
        assert!(output[..9].iter().all(|probability| probability.is_nan()));
        assert_eq!(output[12], 0.0);
        assert_eq!(output[15], (-(2.0 * (-18.0f64).exp()).ln_1p()).exp() as f32);

        // The same function serves inputs of other types, including narrow, singleton, empty, and varying inputs.
        let narrow = Array::vector(vec![f16::from_f32(4.0), f16::from_f32(-4.0)]).unwrap();
        assert_eq!(function.call(narrow.clone()), narrow.softmax(-1));
        assert_eq!(function.call(Array::vector(vec![1.0f32]).unwrap()), Ok(Array::vector(vec![1.0f32]).unwrap()));
        let empty = Array::matrix(0, 2, Vec::<f32>::new()).unwrap();
        assert_eq!(function.call(empty.clone()), Ok(empty));
        let (_, varying, _) = manual_types(ArrayType::new_static(DataType::F32, [2]));
        let input = Array::from_elements(varying.clone(), &[0.0f32, 0.0]).unwrap();
        assert_eq!(function.call(input), Ok(Array::from_elements(varying, &[0.5f32, 0.5]).unwrap()));

        // Several class axes normalize jointly, as in the capability.
        let values = (0..12).map(|index| (index as f64) * 0.3 - 1.0).collect::<Vec<_>>();
        let input = Array::from_elements(ArrayType::new_static(DataType::F64, [2, 3, 2]), &values).unwrap();
        assert_eq!(softmax::<ArrayContext>([0, 2]).call(input.clone()), input.softmax([0, 2]));
    }

    #[test]
    fn test_softmax_composite_call_validation() {
        // The output type rule of the composite rejects the inputs that the capability rejects, with its diagnostics.
        let function = softmax::<ArrayContext>(0);
        assert_eq!(
            function.call(Array::vector(vec![1i32]).unwrap()),
            Err(ProgramError::Type(TypeError::invalid("`softmax` requires real floating-point logits"))),
        );
        assert_eq!(
            function.call(Array::vector(Vec::<f32>::new()).unwrap()),
            Err(ProgramError::Type(TypeError::invalid("`softmax` requires a non-empty class axis"))),
        );
        assert_eq!(
            softmax::<ArrayContext>(1).call(Array::vector(vec![1.0f32]).unwrap()),
            Err(ProgramError::Type(TypeError::invalid("`softmax` axis 1 is out of bounds for rank 1"))),
        );
        assert_eq!(
            softmax::<ArrayContext>([0, 0]).call(Array::matrix(2, 2, vec![0.0f32; 4]).unwrap()),
            Err(ProgramError::Type(TypeError::invalid("`softmax` axes contain duplicate axis 0"))),
        );
        let (mesh, _, _) = manual_types(ArrayType::new_static(DataType::F32, [2]));
        let reduced = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh, 1).with_reduced_axes(["x"]).unwrap())
            .unwrap();
        assert_eq!(
            ArrayContext::trace(|input| function.call(input), reduced).map(|(output_type, _)| output_type),
            Err(ProgramError::Type(TypeError::invalid("`softmax` does not support unreduced or reduced inputs"))),
        );
    }

    #[test]
    fn test_softmax_composite_call_staging() {
        // Each call stages one named composite whose body is the decomposition of the capability, and calls with
        // equal input types share one body.
        let function = softmax::<ArrayContext>(0);
        let (_, program) = ArrayContext::trace(
            |input: DomainTracer<ArrayContext>| function.call(function.call(input)?),
            ArrayType::new_static(DataType::F32, [2]),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[2] .
                let %1:f32[2] = composite [key=\"ryft.softmax.v1 {axes = [0]}\"] %0 [
                    primal=^0={
                        lambda %0:f32[2] .
                        let %1:i64[] = argmax [axis=0, index_data_type=i64] %0
                            %2:i64[2] = iota [type=i64[2], dimension=0]
                            %3:i64[2] = broadcast [output_type=i64[2], output_axes=[]] %1
                            %4:bool[2] = compare [direction=Equal] %2 %3
                            %5:f32[2] = zero [type=f32[2]]
                            %6:f32[2] = select %4 %0 %5
                            %7:f32[] = reduce [kind=sum, axes=[0]] %6
                            %8:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %7
                            %9:f32[2] = sub %0 %8
                            %10:f32[2] = select %4 %5 %9
                            %11:f32[2] = exp %10
                            %12:f32[2] = select %4 %5 %11
                            %13:f32[] = reduce [kind=sum, axes=[0]] %12
                            %14:f32[] = ln_1p %13
                            %15:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %14
                            %16:f32[2] = sub %10 %15
                            %17:f32[2] = sub %8 %8
                            %18:bool[2] = compare [direction=Equal] %17 %5
                            %19:f32[] = constant [value=NaN]
                            %20:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %19
                            %21:f32[2] = exp %16
                            %22:f32[2] = select %18 %21 %20
                        in (%22)
                    },
                ]
                    %2:f32[2] = composite [key=\"ryft.softmax.v1 {axes = [0]}\"] %1 [
                        primal=^0,
                    ]
                in (%2)
            "}
            .trim_end(),
        );
        let input = Array::vector(vec![1.0f32, -2.0]).unwrap();
        assert_eq!(program.interpret(input.clone()), input.softmax(0).unwrap().softmax(0));

        // Dynamic extents pass through the body, whose output type is that of its input.
        let batch = DimensionVariable::new("batch", DimensionBounds::non_negative(Some(8)).unwrap());
        let r#type = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(batch), 3.into()]));
        let function = softmax::<ArrayContext>(1);
        let (output_type, program) = ArrayContext::trace(|input| function.call(input), r#type.clone()).unwrap();
        assert_eq!(output_type, r#type);
        assert_eq!(
            program.to_string(),
            indoc! {"
                lambda %0:f32[batch, 3] .
                let %1:f32[batch, 3] = composite [key=\"ryft.softmax.v1 {axes = [1]}\"] %0 [
                    primal={
                        lambda %0:f32[batch, 3] .
                        let %1:i64[batch] = argmax [axis=1, index_data_type=i64] %0
                            %2:i64[batch, 3] = iota_like [dimension=1, data_type=i64] %0
                            %3:i64[batch, 3] = broadcast [output_type=i64[batch, 3], output_axes=[0]] %1
                            %4:bool[batch, 3] = compare [direction=Equal] %2 %3
                            %5:f32[batch, 3] = zero_like %0
                            %6:f32[batch, 3] = select %4 %0 %5
                            %7:f32[batch] = reduce [kind=sum, axes=[1]] %6
                            %8:f32[batch, 3] = broadcast [output_type=f32[batch, 3], output_axes=[0]] %7
                            %9:f32[batch, 3] = sub %0 %8
                            %10:f32[batch, 3] = select %4 %5 %9
                            %11:f32[batch, 3] = exp %10
                            %12:f32[batch, 3] = select %4 %5 %11
                            %13:f32[batch] = reduce [kind=sum, axes=[1]] %12
                            %14:f32[batch] = ln_1p %13
                            %15:f32[batch, 3] = broadcast [output_type=f32[batch, 3], output_axes=[0]] %14
                            %16:f32[batch, 3] = sub %10 %15
                            %17:f32[batch, 3] = sub %8 %8
                            %18:bool[batch, 3] = compare [direction=Equal] %17 %5
                            %19:f32[batch, 3] = fill_like [value=NaN] %0
                            %20:f32[batch, 3] = exp %16
                            %21:f32[batch, 3] = select %18 %20 %19
                        in (%21)
                    },
                ]
                in (%1)
            "}
            .trim_end(),
        );
        let input = Array::matrix(2, 3, vec![1.0f32, 2.0, 3.0, -1.0, 0.0, 4.0]).unwrap();
        assert_eq!(program.interpret(input.clone()), input.softmax(1));
    }

    #[test]
    fn test_softmax_composite_call_batching() {
        // Batching batches the body structurally, so every batch item is normalized like the capability does it.
        let function = softmax::<ArrayContext>(0);
        let input = Array::matrix(2, 3, vec![0.0f64, 0.0, 0.0, 9.0, -9.0, f64::NEG_INFINITY]).unwrap();
        let output =
            batch(|input| function.call(input), input.clone(), BatchAxis::new(0), BatchAxis::new(0), 2).unwrap();
        assert_eq!(output, input.softmax(1).unwrap());
    }

    #[test]
    fn test_softmax_composite_call_differentiation() {
        check_gradient!(
            |input, weights| softmax::<ArrayContext>(0).call(input)?.mul(&weights)?.reduce_sum(&[0], None),
            at = Array::vector(vec![-0.2f64, 0.5, 1.2]).unwrap(),
            with = Array::vector(vec![0.3f64, -1.0, 2.0]).unwrap(),
            step = 1e-5,
            tolerance = 1e-8,
        );

        // Forward mode keeps the full derivative of the selected maximum at ties, exactly like the capability.
        let function = softmax::<ArrayContext>(0);
        let input = Array::vector(vec![0.0f64, 0.0, 0.0]).unwrap();
        let tangent = Array::vector(vec![1.0f64, 0.0, 0.0]).unwrap();
        assert_eq!(
            differentiate_at(input.clone()).jvp(tangent.clone(), |input| function.call(input)).unwrap(),
            differentiate_at(input).jvp(tangent, |input| input.softmax(0)).unwrap(),
        );

        // Reverse mode keeps the small gradient of a saturated maximum, exactly like the capability, and so do the
        // derivatives of a row that contains NaN.
        let cotangent = Array::vector(vec![1.0f32, 0.0, 0.0]).unwrap();
        for input in [vec![9.0f32, -9.0, -9.0], vec![f32::NAN, 0.0, 1.0]] {
            let input = Array::vector(input).unwrap();
            let (output, pullback) = differentiate_at(input.clone()).vjp(|input| function.call(input)).unwrap();
            let (expected_output, expected_pullback) = differentiate_at(input).vjp(|input| input.softmax(0)).unwrap();
            assert_eq!(bits(&output), bits(&expected_output));
            assert_eq!(
                bits(&pullback.apply_materialized(cotangent.clone()).unwrap()),
                bits(&expected_pullback.apply_materialized(cotangent.clone()).unwrap()),
            );
        }
        let (_, pullback) = differentiate_at(Array::vector(vec![9.0f32, -9.0, -9.0]).unwrap())
            .vjp(|input| function.call(input))
            .unwrap();
        let gradient = pullback.apply_materialized(cotangent).unwrap().elements::<f32>().unwrap();
        assert!(gradient[0] > 0.0);
        assert_eq!(gradient[0], -(gradient[1] + gradient[2]));
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_call() {
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let teacher = Array::vector(vec![2.0f64, 1.0, 0.0]).unwrap();
        let output = function.call(teacher.clone(), teacher).unwrap();
        let denominator = 1.0 + (-1.0f64).exp() + (-2.0f64).exp();
        let expected = denominator.ln() + ((-1.0f64).exp() + 2.0 * (-2.0f64).exp()) / denominator;
        assert_eq!(output.r#type().as_ref(), &ArrayType::scalar(DataType::F64));
        assert_abs_diff_eq!(output.elements::<f64>().unwrap()[0], expected, epsilon = 1e-15);

        let student = Array::matrix(2, 2, vec![0.0f64, 0.0, 0.0, 0.0]).unwrap();
        let teacher = Array::matrix(2, 2, vec![0.0f64, 0.0, 0.0, 0.0]).unwrap();
        assert_eq!(
            softmax_cross_entropy_with_target_logits::<ArrayContext>(0).call(student, teacher),
            Ok(Array::vector(vec![2.0f64.ln(), 2.0f64.ln()]).unwrap()),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_call_validation() {
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        assert_eq!(
            function.call(Array::vector(vec![0.0f32]).unwrap(), Array::vector(vec![0.0f64]).unwrap()),
            Err(ProgramError::Type(TypeError::invalid(
                "`softmax_cross_entropy_with_target_logits` requires logits and target logits \
                 with the same shape and element type",
            ))),
        );
        assert_eq!(
            function.call(Array::vector(vec![0.0f32, 0.0]).unwrap(), Array::vector(vec![0.0f32]).unwrap()),
            Err(ProgramError::Type(TypeError::invalid(
                "`softmax_cross_entropy_with_target_logits` requires logits and target logits \
                 with the same shape and element type",
            ))),
        );
        assert_eq!(
            function.call(Array::vector(vec![0i32]).unwrap(), Array::vector(vec![0i32]).unwrap()),
            Err(ProgramError::Type(TypeError::invalid(
                "`softmax_cross_entropy_with_target_logits` requires real floating-point logits",
            ))),
        );
        assert_eq!(
            function.call(Array::vector(Vec::<f32>::new()).unwrap(), Array::vector(Vec::<f32>::new()).unwrap()),
            Err(ProgramError::Type(TypeError::invalid(
                "`softmax_cross_entropy_with_target_logits` requires a non-empty class axis",
            ))),
        );
        assert_eq!(
            softmax_cross_entropy_with_target_logits::<ArrayContext>(1)
                .call(Array::vector(vec![0.0f32]).unwrap(), Array::vector(vec![0.0f32]).unwrap()),
            Err(ProgramError::Type(TypeError::invalid(
                "`softmax_cross_entropy_with_target_logits` axis 1 is out of bounds for rank 1",
            ))),
        );
        assert_eq!(
            softmax_cross_entropy_with_target_logits::<ArrayContext>(Vec::<usize>::new())
                .call(Array::vector(vec![0.0f32]).unwrap(), Array::vector(vec![0.0f32]).unwrap()),
            Err(ProgramError::Type(TypeError::invalid(
                "`softmax_cross_entropy_with_target_logits` requires at least one class axis",
            ))),
        );
        assert_eq!(
            softmax_cross_entropy_with_target_logits::<ArrayContext>([0, 0])
                .call(Array::vector(vec![0.0f32]).unwrap(), Array::vector(vec![0.0f32]).unwrap()),
            Err(ProgramError::Type(TypeError::invalid(
                "`softmax_cross_entropy_with_target_logits` axes contain duplicate axis 0",
            ))),
        );
        let dynamic = ArrayType::new(
            DataType::F32,
            Shape::new(vec![Dimension::Dynamic(DimensionVariable::new("n", DimensionBounds::unbounded()))]),
        );
        assert_eq!(
            ArrayContext::trace(|(logits, targets)| function.call(logits, targets), (dynamic.clone(), dynamic))
                .map(|(output_type, _)| output_type),
            Err(ProgramError::Type(TypeError::invalid(
                "`softmax_cross_entropy_with_target_logits` requires a non-empty class axis but class axis 0 has size \
                 `n`, whose lower bound is zero",
            ))),
        );

        // Placement is rejected before the inputs are aligned, so a reduced teacher beside a varying student reports
        // this function's rejection rather than a failed variation transition.
        let (mesh, varying, _) = manual_types(ArrayType::new_static(DataType::F32, [2]));
        let reduced = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh.clone(), 1).with_reduced_axes(["x"]).unwrap())
            .unwrap();
        assert_eq!(
            ArrayContext::trace(
                |(logits, targets)| function.call(logits, targets),
                (reduced.clone(), ArrayType::new_static(DataType::F32, [2])),
            )
            .map(|(output_type, _)| output_type),
            Err(ProgramError::Type(TypeError::invalid(
                "`softmax_cross_entropy_with_target_logits` does not support unreduced or reduced inputs",
            ))),
        );
        let unreduced = ArrayType::new_static(DataType::F32, [2])
            .with_sharding(Sharding::replicated(mesh.clone(), 1).with_unreduced_axes(["x"]).unwrap())
            .unwrap();
        assert_eq!(
            ArrayContext::trace(
                |(logits, targets)| function.call(logits, targets),
                (unreduced, ArrayType::new_static(DataType::F32, [2])),
            )
            .map(|(output_type, _)| output_type),
            Err(ProgramError::Type(TypeError::invalid(
                "`softmax_cross_entropy_with_target_logits` does not support unreduced or reduced inputs",
            ))),
        );
        assert_eq!(
            TracingContext::<Array, ArrayOperation<Array>>::trace_with_named_axes(
                |(student, teacher): (_, _)| function.call(student, teacher),
                (varying, reduced),
                vec![("x".to_string(), NamedAxis::Mesh { axis: 0, size: 2, mesh, checks_manual_variation: true })],
            )
            .map(|(output_type, _)| output_type),
            Err(ProgramError::Type(TypeError::invalid(
                "`softmax_cross_entropy_with_target_logits` does not support unreduced or reduced inputs",
            ))),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_call_empty_rows() {
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(1);
        let logits = Array::matrix(0, 2, Vec::<f32>::new()).unwrap();
        assert_eq!(function.call(logits.clone(), logits.clone()), Ok(Array::vector(Vec::<f32>::new()).unwrap()));
        assert_eq!(
            differentiate_at(logits.clone())
                .with_captures(logits.clone())
                .value_and_gradient(|logits, targets| function.call(logits, targets)?.reduce_sum(&[0], None)),
            Ok((Array::scalar(0.0f32).unwrap(), logits)),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_call_non_finite() {
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let finite = Array::vector(vec![0.0f32, 1.0]).unwrap();

        // Invalid rows produce NaN whether they parameterize the predictions or the targets.
        for values in [vec![f32::NAN, 0.0], vec![f32::INFINITY, 0.0], vec![f32::NEG_INFINITY; 2]] {
            let invalid = Array::vector(values).unwrap();
            let loss = function.call(invalid.clone(), finite.clone()).unwrap();
            assert_eq!(loss.r#type().as_ref(), &ArrayType::scalar(DataType::F32));
            assert!(loss.elements::<f32>().unwrap()[0].is_nan());
            let loss = function.call(finite.clone(), invalid).unwrap();
            assert_eq!(loss.r#type().as_ref(), &ArrayType::scalar(DataType::F32));
            assert!(loss.elements::<f32>().unwrap()[0].is_nan());
        }
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits() {
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let teacher = Array::vector(vec![2.0f32, 1.0, 0.0]).unwrap();
        let (loss, gradient) = differentiate_at(teacher.clone())
            .with_captures(teacher)
            .value_and_gradient(|student, teacher| function.call(student, teacher))
            .unwrap();
        let denominator = 1.0 + (-1.0f64).exp() + (-2.0f64).exp();
        let expected = denominator.ln() + ((-1.0f64).exp() + 2.0 * (-2.0f64).exp()) / denominator;
        assert_eq!(loss.r#type().as_ref(), &ArrayType::scalar(DataType::F32));
        assert_abs_diff_eq!(f64::from(loss.elements::<f32>().unwrap()[0]), expected, epsilon = 1e-7);
        assert_eq!(gradient, Array::vector(vec![0.0f32, 0.0, 0.0]).unwrap());
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_multiple_axes() {
        // The non-contiguous class axes require a permutation, and each remaining row has a different, non-zero
        // gradient.
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>([0, 2]);
        let logits_values = [1.0f64, -1.0, 0.5, 1.5, -0.5, 2.0, 0.0, 1.0, 2.5, -1.0, 1.0, 0.0];
        let target_values = [0.0f64, 0.5, 1.0, -0.5, 0.0, 0.0, 1.0, -1.0, 0.5, 1.0, -0.5, 1.5];
        let input_type = ArrayType::new_static(DataType::F64, [2, 3, 2]);
        let logits = Array::from_elements(input_type.clone(), &logits_values).unwrap();
        let targets = Array::from_elements(input_type.clone(), &target_values).unwrap();
        let losses = function.call(logits.clone(), targets.clone()).unwrap();
        let gradient = differentiate_at(logits)
            .with_captures(targets)
            .gradient(|logits, targets| function.call(logits, targets)?.reduce_sum(&[0], None))
            .unwrap();
        assert_eq!(losses.r#type().as_ref(), &ArrayType::new_static(DataType::F64, [3]));
        assert_eq!(gradient.r#type().as_ref(), &input_type);
        let losses = losses.elements::<f64>().unwrap();
        let gradient = gradient.elements::<f64>().unwrap();

        // Each oracle normalizes the four classes of one original middle-axis coordinate independently.
        for (row, &loss) in losses.iter().enumerate() {
            let indices = [2 * row, 2 * row + 1, 6 + 2 * row, 7 + 2 * row];
            let denominator = indices.iter().map(|&index| logits_values[index].exp()).sum::<f64>();
            let target_denominator = indices.iter().map(|&index| target_values[index].exp()).sum::<f64>();
            let expected_loss = indices
                .iter()
                .map(|&index| {
                    target_values[index].exp() / target_denominator * (denominator.ln() - logits_values[index])
                })
                .sum::<f64>();
            assert_abs_diff_eq!(loss, expected_loss, epsilon = 1e-14);
            for index in indices {
                let expected =
                    logits_values[index].exp() / denominator - target_values[index].exp() / target_denominator;
                assert!(expected.abs() > 1e-3);
                assert_abs_diff_eq!(gradient[index], expected, epsilon = 1e-14);
            }
        }
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_staging() {
        // The call stops the teacher's gradient and stages one retained composite whose primal composes the teacher's
        // softmax with the student's log-softmax.
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let (_, program) = ArrayContext::trace(
            |(student, teacher)| function.call(student, teacher),
            (ArrayType::new_static(DataType::F32, [2]), ArrayType::new_static(DataType::F32, [2])),
        )
        .unwrap();
        assert_eq!(
            program.to_string(),
            indoc! {"
            lambda %0:f32[2], %1:f32[2] .
            let %2:f32[2] = stop_gradient %1
                %3:f32[] = composite [name=\"softmax_cross_entropy_with_target_logits\", non_differentiated_count=1] %2 %0 [
                    primal={
                        lambda %0:f32[2], %1:f32[2] .
                        let %2:i64[] = argmax [axis=0, index_data_type=i64] %0
                            %3:i64[2] = iota [type=i64[2], dimension=0]
                            %4:i64[2] = broadcast [output_type=i64[2], output_axes=[]] %2
                            %5:bool[2] = compare [direction=Equal] %3 %4
                            %6:f32[2] = zero [type=f32[2]]
                            %7:f32[2] = select %5 %0 %6
                            %8:f32[] = reduce [kind=sum, axes=[0]] %7
                            %9:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %8
                            %10:f32[2] = sub %0 %9
                            %11:f32[2] = select %5 %6 %10
                            %12:f32[2] = exp %11
                            %13:f32[2] = select %5 %6 %12
                            %14:f32[] = reduce [kind=sum, axes=[0]] %13
                            %15:f32[] = ln_1p %14
                            %16:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %15
                            %17:f32[2] = sub %11 %16
                            %18:f32[2] = sub %9 %9
                            %19:bool[2] = compare [direction=Equal] %18 %6
                            %20:f32[] = constant [value=NaN]
                            %21:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %20
                            %22:f32[2] = exp %17
                            %23:f32[2] = select %19 %22 %21
                            %24:i64[] = argmax [axis=0, index_data_type=i64] %1
                            %25:i64[2] = iota [type=i64[2], dimension=0]
                            %26:i64[2] = broadcast [output_type=i64[2], output_axes=[]] %24
                            %27:bool[2] = compare [direction=Equal] %25 %26
                            %28:f32[2] = zero [type=f32[2]]
                            %29:f32[2] = select %27 %1 %28
                            %30:f32[] = reduce [kind=sum, axes=[0]] %29
                            %31:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %30
                            %32:f32[2] = sub %1 %31
                            %33:f32[2] = select %27 %28 %32
                            %34:f32[2] = exp %33
                            %35:f32[2] = select %27 %28 %34
                            %36:f32[] = reduce [kind=sum, axes=[0]] %35
                            %37:f32[] = ln_1p %36
                            %38:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %37
                            %39:f32[2] = sub %33 %38
                            %40:f32[2] = sub %31 %31
                            %41:bool[2] = compare [direction=Equal] %40 %28
                            %42:f32[] = constant [value=NaN]
                            %43:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %42
                            %44:f32[2] = select %41 %39 %43
                            %45:f32[] = constant [value=0.0]
                            %46:f32[2] = broadcast [output_type=f32[2], output_axes=[]] %45
                            %47:bool[2] = compare [direction=Equal] %23 %46
                            %48:f32[2] = select %47 %46 %44
                            %49:f32[2] = mul %23 %48
                            %50:f32[] = reduce [kind=sum, axes=[0]] %49
                            %51:f32[] = neg %50
                        in (%51)
                    },
                ]
            in (%3)
        "}
            .trim_end(),
        );
        let student = Array::vector(vec![1.0f32, 0.0]).unwrap();
        let teacher = Array::vector(vec![0.0f32, 0.0]).unwrap();
        assert_eq!(program.interpret((student.clone(), teacher.clone())), Ok(function.call(student, teacher).unwrap()));
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_manual_variation() {
        // Student and teacher may vary over different manual axes. The invariant teacher is aligned before the call
        // boundary, after its gradient is stopped, so the primal and its rules see inputs of one variation and the
        // constants they create carry it.
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let (mesh, varying, invariant) = manual_types(ArrayType::new_static(DataType::F32, [2]));
        let named_axes =
            vec![("x".to_string(), NamedAxis::Mesh { axis: 0, size: 2, mesh, checks_manual_variation: true })];
        let (output_type, program) = TracingContext::<Array, ArrayOperation<Array>>::trace_with_named_axes(
            |(student, teacher): (_, _)| function.call(student, teacher),
            (varying.clone(), invariant.clone()),
            named_axes.clone(),
        )
        .unwrap();
        let (_, varying_loss, _) = manual_types(ArrayType::scalar(DataType::F32));
        assert_eq!(output_type, varying_loss);
        assert_eq!(
            program.to_string(),
            indoc! {"
            lambda %0:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}], %1:f32[2][sharding={mesh<['x'=2:manual]>, [{}]}] .
            let %2:f32[2][sharding={mesh<['x'=2:manual]>, [{}]}] = stop_gradient %1
                %3:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = parallel_vary [axis_name=\"x\"] %2
                %4:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = composite [name=\"softmax_cross_entropy_with_target_logits\", non_differentiated_count=1] %3 %0 [
                    primal={
                        lambda %0:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}], %1:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] .
                        let %2:i64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = argmax [axis=0, index_data_type=i64] %0
                            %3:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = iota [
                                type=i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                                dimension=0,
                            ]
                            %4:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                                output_type=i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                                output_axes=[],
                            ] %2
                            %5:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = compare [direction=Equal] %3 %4
                            %6:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                                zero [type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}]]
                            %7:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %5 %0 %6
                            %8:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %7
                            %9:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                                output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                                output_axes=[],
                            ] %8
                            %10:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %0 %9
                            %11:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %5 %6 %10
                            %12:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = exp %11
                            %13:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %5 %6 %12
                            %14:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %13
                            %15:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = ln_1p %14
                            %16:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                                output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                                output_axes=[],
                            ] %15
                            %17:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %11 %16
                            %18:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %9 %9
                            %19:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = compare [direction=Equal] %18 %6
                            %20:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=NaN]
                            %21:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                                output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                                output_axes=[],
                            ] %20
                            %22:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = exp %17
                            %23:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %19 %22 %21
                            %24:i64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = argmax [axis=0, index_data_type=i64] %1
                            %25:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = iota [
                                type=i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                                dimension=0,
                            ]
                            %26:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                                output_type=i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                                output_axes=[],
                            ] %24
                            %27:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = compare [direction=Equal] %25 %26
                            %28:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                                zero [type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}]]
                            %29:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %27 %1 %28
                            %30:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %29
                            %31:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                                output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                                output_axes=[],
                            ] %30
                            %32:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %1 %31
                            %33:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %27 %28 %32
                            %34:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = exp %33
                            %35:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %27 %28 %34
                            %36:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %35
                            %37:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = ln_1p %36
                            %38:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                                output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                                output_axes=[],
                            ] %37
                            %39:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %33 %38
                            %40:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %31 %31
                            %41:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = compare [direction=Equal] %40 %28
                            %42:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=NaN]
                            %43:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                                output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                                output_axes=[],
                            ] %42
                            %44:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %41 %39 %43
                            %45:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=0.0]
                            %46:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                                output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                                output_axes=[],
                            ] %45
                            %47:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = compare [direction=Equal] %23 %46
                            %48:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %47 %46 %44
                            %49:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %23 %48
                            %50:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %49
                            %51:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = neg %50
                        in (%51)
                    },
                ]
            in (%4)
        "}
            .trim_end(),
        );

        // An invariant student is varied before the call, and the gradient of the varying loss with respect to it
        // transposes that transition into a cross-device sum of the per-device cotangents. The staged gradient inlines
        // the retained rule, so every constant it creates is visible with the inputs' variation.
        let (gradient_type, program) = TracingContext::<Array, ArrayOperation<Array>>::trace_with_named_axes(
            |(student, teacher): (_, _)| {
                differentiate_at(student)
                    .with_captures(teacher)
                    .gradient(|student, teacher| function.call(student, teacher))
                    .map_err(ProgramError::from)
            },
            (invariant.clone(), varying),
            named_axes,
        )
        .unwrap();
        assert_eq!(gradient_type, invariant);
        assert_eq!(
            program.to_string(),
            indoc! {"
            lambda %0:f32[2][sharding={mesh<['x'=2:manual]>, [{}]}], %1:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] .
            let %2:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = stop_gradient %1
                %3:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = parallel_vary [axis_name=\"x\"] %0
                %4:i64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = argmax [axis=0, index_data_type=i64] %3
                %5:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = iota [
                    type=i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    dimension=0,
                ]
                %6:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %4
                %7:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = compare [direction=Equal] %5 %6
                %8:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    zero [type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}]]
                %9:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %7 %3 %8
                %10:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %9
                %11:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %10
                %12:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %3 %11
                %13:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %7 %8 %12
                %14:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = exp %13
                %15:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %7 %8 %14
                %16:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %15
                %17:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = ln_1p %16
                %18:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %17
                %19:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %13 %18
                %20:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %11 %11
                %21:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = compare [direction=Equal] %20 %8
                %22:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=NaN]
                %23:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %22
                %24:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %21 %19 %23
                %25:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = exp %24
                %26:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=NaN]
                %27:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %26
                %28:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = compare [direction=Equal] %24 %24
                %29:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %28 %25 %27
                %30:i64[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = argmax [axis=0, index_data_type=i64] %2
                %31:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = iota [
                    type=i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    dimension=0,
                ]
                %32:i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=i64[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %30
                %33:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = compare [direction=Equal] %31 %32
                %34:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    zero [type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}]]
                %35:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %33 %2 %34
                %36:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %35
                %37:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %36
                %38:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %2 %37
                %39:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %33 %34 %38
                %40:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = exp %39
                %41:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %33 %34 %40
                %42:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %41
                %43:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = ln_1p %42
                %44:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %43
                %45:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %39 %44
                %46:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %37 %37
                %47:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = compare [direction=Equal] %46 %34
                %48:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=NaN]
                %49:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %48
                %50:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = exp %45
                %51:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %47 %50 %49
                %52:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=0.0]
                %53:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %52
                %54:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = compare [direction=Equal] %51 %53
                %55:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %54 %53 %24
                %56:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %51 %55
                %57:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %56
                %58:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = neg %57
                %59:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=0.0]
                %60:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %59
                %61:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=1.0]
                %62:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %61
                %63:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=inf]
                %64:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %63
                %65:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=-inf]
                %66:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %65
                %67:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = compare [direction=Equal] %2 %66
                %68:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = \
                    compare [direction=Equal] %3 %66
                %69:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = and %67 %68
                %70:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %3 %2
                %71:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = abs %70
                %72:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = compare [direction=LessThan] %71 %64
                %73:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %72 %70 %66
                %74:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=max, axes=[0]] %73
                %75:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = abs %74
                %76:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=inf]
                %77:bool[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = compare [direction=LessThan] %75 %76
                %78:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = constant [value=0.0]
                %79:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = select %77 %74 %78
                %80:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %79
                %81:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %70 %80
                %82:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %72 %81 %60
                %83:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %51 %82
                %84:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %83
                %85:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %84
                %86:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %82 %85
                %87:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = abs %86
                %88:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = compare [direction=LessThan] %87 %62
                %89:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = and %72 %88
                %90:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = or %69 %89
                %91:bool[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=all, axes=[0]] %90
                %92:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %91
                %93:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %92 %86 %60
                %94:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = exp_m1 %93
                %95:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %51 %94
                %96:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %95
                %97:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = ln_1p %96
                %98:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %97
                %99:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %93 %98
                %100:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = exp_m1 %99
                %101:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %51 %100
                %102:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %29 %51
                %103:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = abs %99
                %104:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = compare [direction=LessThan] %103 %62
                %105:bool[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = and %92 %104
                %106:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = select %105 %101 %102
                %107:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = reduce [kind=sum, axes=[0]] %106
                %108:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %107
                %109:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %29 %108
                %110:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = sub %106 %109
                %111:f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}] = \
                    one [type=f32[][sharding={mesh<['x'=2:manual]>, [], varying_manual={'x'}}]]
                %112:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = broadcast [
                    output_type=f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}],
                    output_axes=[],
                ] %111
                %113:f32[2][sharding={mesh<['x'=2:manual]>, [{}], varying_manual={'x'}}] = mul %110 %112
                %114:f32[2][sharding={mesh<['x'=2:manual]>, [{}]}] = \
                    parallel_reduce [kind=sum, axis_name=\"x\", mesh=['x'=2:manual]] %113
            in (%114)
        "}
            .trim_end(),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_shard_map() {
        // Each device holds two prediction rows and the same two target rows. Eager reference emulation executes
        // both the primal and its derivative; auxiliary output preserves every row loss for comparison.
        let function = softmax_cross_entropy_with_target_logits::<ProjectedContext<ArrayIrContext, ArrayType>>(-1);
        let plain = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let sharded_rows =
            Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"]), ShardingDimension::Replicated])
                .unwrap();
        let sharded = Sharding::new(mesh.clone(), vec![ShardingDimension::sharded(["x"])]).unwrap();
        let replicated = Sharding::replicated(mesh.clone(), 2);
        let student =
            Array::matrix(4, 3, vec![2.0f32 - 1e-7, 1.0 + 1e-7, 0.0, 0.0, 1.0, 2.0, 2.0, 1.0, 0.0, -9.0, 9.0, -9.0])
                .unwrap();
        let teacher = Array::matrix(2, 3, vec![2.0f32, 1.0, 0.0, 2.0, 1.0, 0.0]).unwrap();
        let tiled_teacher =
            Array::matrix(4, 3, vec![2.0f32, 1.0, 0.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0]).unwrap();
        let ((_, loss), gradient) = differentiate_at(ArrayIrValue::Array(student.clone()))
            .with_captures(ArrayIrValue::Array(teacher))
            .with_auxiliary_output()
            .value_and_gradient(|student, teacher| {
                let loss = shard_map(
                    |(student, teacher): (
                        ProjectedValue<ArrayType, DomainTracer<ArrayIrContext>>,
                        ProjectedValue<ArrayType, DomainTracer<ArrayIrContext>>,
                    )| { function.call(student, teacher) },
                    (
                        ValueProjection::<ArrayType>::into_projected(student)?,
                        ValueProjection::<ArrayType>::into_projected(teacher)?,
                    ),
                    mesh.clone(),
                    (sharded_rows.clone(), replicated.clone()),
                    sharded.clone(),
                    ShardMapOptions::new(),
                )?;
                Ok::<_, ProgramError>((loss.reduce_sum(&[0], None)?.into_value(), loss.into_value()))
            })
            .unwrap();
        let gradient = array(gradient);
        let loss = array(loss);
        let expected_losses = plain.call(student.clone(), tiled_teacher.clone()).unwrap();
        let expected_gradient = differentiate_at(student)
            .with_captures(tiled_teacher)
            .gradient(|student, teacher| plain.call(student, teacher)?.reduce_sum(&[0], None))
            .unwrap();
        assert_eq!(loss.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [4]).with_sharding(sharded).unwrap());
        assert_eq!(loss.elements::<f32>(), Ok(expected_losses.elements::<f32>().unwrap()));
        assert_eq!(gradient.r#type().as_ref(), &ArrayType::new_static(DataType::F32, [4, 3]));
        assert_eq!(gradient, expected_gradient);
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_partial_evaluation() {
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let (_, program) = ArrayContext::trace(
            |inputs: Vec<_>| function.call(inputs[0].clone(), inputs[1].clone()).map(|output| vec![output]),
            vec![ArrayType::new_static(DataType::F64, [2]), ArrayType::new_static(DataType::F64, [2])],
        )
        .unwrap();
        let student = Array::vector(vec![1.0f64, 0.0]).unwrap();
        let teacher = Array::vector(vec![0.0f64, 0.0]).unwrap();
        let known = program
            .partially_evaluate(&[PartialValue::Known(student.clone()), PartialValue::Known(teacher.clone())])
            .unwrap();
        assert_eq!(
            known.program().to_string(),
            indoc! {"
                lambda  .
                in ()
            "}
            .trim_end(),
        );
        assert_eq!(
            known.outputs(),
            &[PartialEvaluationOutput::Known(function.call(student.clone(), teacher.clone()).unwrap())],
        );

        // A known teacher alone cannot fold the call, whose primal needs both inputs, so the call stays residual.
        let unknown = program
            .partially_evaluate(&[
                PartialValue::Unknown(student.r#type().into_owned()),
                PartialValue::Known(teacher.clone()),
            ])
            .unwrap();
        assert_eq!(unknown.outputs(), &[PartialEvaluationOutput::Unknown(0)]);
        assert_eq!(
            unknown.program().to_string(),
            indoc! {"
            lambda %0:f64[2], %1:f64[2] .
            let %2:f64[] = composite [name=\"softmax_cross_entropy_with_target_logits\", non_differentiated_count=1] %1 %0 [
                primal={
                    lambda %0:f64[2], %1:f64[2] .
                    let %2:i64[] = argmax [axis=0, index_data_type=i64] %0
                        %3:i64[2] = iota [type=i64[2], dimension=0]
                        %4:i64[2] = broadcast [output_type=i64[2], output_axes=[]] %2
                        %5:bool[2] = compare [direction=Equal] %3 %4
                        %6:f64[2] = zero [type=f64[2]]
                        %7:f64[2] = select %5 %0 %6
                        %8:f64[] = reduce [kind=sum, axes=[0]] %7
                        %9:f64[2] = broadcast [output_type=f64[2], output_axes=[]] %8
                        %10:f64[2] = sub %0 %9
                        %11:f64[2] = select %5 %6 %10
                        %12:f64[2] = exp %11
                        %13:f64[2] = select %5 %6 %12
                        %14:f64[] = reduce [kind=sum, axes=[0]] %13
                        %15:f64[] = ln_1p %14
                        %16:f64[2] = broadcast [output_type=f64[2], output_axes=[]] %15
                        %17:f64[2] = sub %11 %16
                        %18:f64[2] = sub %9 %9
                        %19:bool[2] = compare [direction=Equal] %18 %6
                        %20:f64[] = constant [value=NaN]
                        %21:f64[2] = broadcast [output_type=f64[2], output_axes=[]] %20
                        %22:f64[2] = exp %17
                        %23:f64[2] = select %19 %22 %21
                        %24:i64[] = argmax [axis=0, index_data_type=i64] %1
                        %25:i64[2] = iota [type=i64[2], dimension=0]
                        %26:i64[2] = broadcast [output_type=i64[2], output_axes=[]] %24
                        %27:bool[2] = compare [direction=Equal] %25 %26
                        %28:f64[2] = zero [type=f64[2]]
                        %29:f64[2] = select %27 %1 %28
                        %30:f64[] = reduce [kind=sum, axes=[0]] %29
                        %31:f64[2] = broadcast [output_type=f64[2], output_axes=[]] %30
                        %32:f64[2] = sub %1 %31
                        %33:f64[2] = select %27 %28 %32
                        %34:f64[2] = exp %33
                        %35:f64[2] = select %27 %28 %34
                        %36:f64[] = reduce [kind=sum, axes=[0]] %35
                        %37:f64[] = ln_1p %36
                        %38:f64[2] = broadcast [output_type=f64[2], output_axes=[]] %37
                        %39:f64[2] = sub %33 %38
                        %40:f64[2] = sub %31 %31
                        %41:bool[2] = compare [direction=Equal] %40 %28
                        %42:f64[] = constant [value=NaN]
                        %43:f64[2] = broadcast [output_type=f64[2], output_axes=[]] %42
                        %44:f64[2] = select %41 %39 %43
                        %45:f64[] = constant [value=0.0]
                        %46:f64[2] = broadcast [output_type=f64[2], output_axes=[]] %45
                        %47:bool[2] = compare [direction=Equal] %23 %46
                        %48:f64[2] = select %47 %46 %44
                        %49:f64[2] = mul %23 %48
                        %50:f64[] = reduce [kind=sum, axes=[0]] %49
                        %51:f64[] = neg %50
                    in (%51)
                },
            ]
            in (%2)
        "}
            .trim_end(),
        );
        assert_eq!(
            unknown.interpret(&EagerContext::new(), std::slice::from_ref(&student)),
            Ok(vec![function.call(student, teacher).unwrap()]),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_batching() {
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let student = Array::matrix(2, 2, vec![0.0f64, 0.0, 1000.0, -1000.0]).unwrap();
        let teacher = Array::vector(vec![0.0f64, 0.0]).unwrap();
        assert_eq!(
            batch(
                |(student, teacher)| function.call(student, teacher),
                (student, teacher),
                (BatchAxis::new(0), BatchAxis::replicated()),
                BatchAxis::new(0),
                None,
            ),
            Ok(Array::vector(vec![2.0f64.ln(), 1000.0]).unwrap()),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_batching_differentiation() {
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let logits_values = [2.0f32 - 1e-7, 1.0 + 1e-7, 0.0, 2.0 + 2e-7, 1.0 - 1e-7, 0.0];
        let logits = Array::matrix(2, 3, logits_values.to_vec()).unwrap();
        let targets = Array::vector(vec![2.0f32, 1.0, 0.0]).unwrap();

        // Differentiate an already batched call with one replicated target distribution.
        let after_batch = differentiate_at(logits.clone())
            .with_captures(targets.clone())
            .gradient(|logits, targets| {
                batch(
                    |(logits, targets)| function.call(logits, targets),
                    (logits, targets),
                    (BatchAxis::new(0), BatchAxis::replicated()),
                    BatchAxis::new(0),
                    None,
                )?
                .reduce_sum(&[0], None)
            })
            .unwrap();

        // Batch the custom prediction gradient in the opposite transform order.
        let before_batch = batch(
            |(logits, targets)| {
                differentiate_at(logits)
                    .with_captures(targets)
                    .gradient(|logits, targets| function.call(logits, targets))
                    .map_err(ProgramError::from)
            },
            (logits, targets),
            (BatchAxis::new(0), BatchAxis::replicated()),
            BatchAxis::new(0),
            None,
        )
        .unwrap();
        let expected_type = ArrayType::new_static(DataType::F32, [2, 3]);
        assert_eq!(after_batch.r#type().as_ref(), &expected_type);
        assert_eq!(before_batch.r#type().as_ref(), &expected_type);
        let after_batch = after_batch.elements::<f32>().unwrap();
        let before_batch = before_batch.elements::<f32>().unwrap();
        let target_weights = [1.0, (-1.0f64).exp(), (-2.0f64).exp()];
        let target_denominator = target_weights.iter().sum::<f64>();
        for row in 0..2 {
            let values = &logits_values[3 * row..3 * row + 3];
            let denominator = values.iter().map(|&value| (f64::from(value) - 2.0).exp()).sum::<f64>();
            for class in 0..3 {
                let index = 3 * row + class;
                let expected =
                    (f64::from(values[class]) - 2.0).exp() / denominator - target_weights[class] / target_denominator;
                assert!(expected.abs() > 1e-10);
                assert_abs_diff_eq!(f64::from(after_batch[index]), expected, epsilon = 1e-13);
                assert_abs_diff_eq!(f64::from(before_batch[index]), expected, epsilon = 1e-13);
            }
        }
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_differentiation() {
        let function = &softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        check_gradient!(
            |student, teacher| function.call(student, teacher),
            at = Array::vector(vec![-0.2f64, 0.5, 1.2]).unwrap(),
            with = Array::vector(vec![0.0f64, 0.1, 0.3]).unwrap(),
            step = 1e-5,
            tolerance = 1e-8,
        );
        check_gradient!(
            |student, teacher| function.call(student, teacher),
            at = Array::vector(vec![-1.0f64, 2.0, 0.0]).unwrap(),
            with = Array::vector(vec![2.0f64, -2.0, 1.0]).unwrap(),
            step = 1e-5,
            tolerance = 1e-8,
        );
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_differentiation_teacher_gradient() {
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let (student_gradient, teacher_gradient) =
            differentiate_at((Array::vector(vec![1.0f64, -1.0]).unwrap(), Array::vector(vec![0.0f64, 0.0]).unwrap()))
                .gradient(|(student, teacher)| function.call(student, teacher))
                .unwrap();
        let expected = 1.0 / (1.0 + (-2.0f64).exp()) - 0.5;
        assert_abs_diff_eq!(student_gradient.elements::<f64>().unwrap()[0], expected, epsilon = 1e-15);
        assert_abs_diff_eq!(student_gradient.elements::<f64>().unwrap()[1], -expected, epsilon = 1e-15);
        assert_eq!(teacher_gradient, Array::vector(vec![0.0f64, 0.0]).unwrap());
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_differentiation_near_teacher() {
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let teacher = Array::vector(vec![2.0f32, 1.0, 0.0]).unwrap();
        let student_values = [2.0f32 - 1e-7, 1.0f32 + 1e-7, 0.0];
        let gradient = differentiate_at(Array::vector(student_values.to_vec()).unwrap())
            .with_captures(teacher)
            .gradient(|student, teacher| function.call(student, teacher))
            .unwrap()
            .to_f64s();

        // Compute the oracle in `f64` from the represented `f32` inputs. This preserves the input rounding while
        // leaving enough precision to resolve the probability differences that ordinary `f32` subtraction loses.
        let student_denominator = student_values.iter().map(|&value| (f64::from(value) - 2.0).exp()).sum::<f64>();
        let teacher_denominator = 1.0 + (-1.0f64).exp() + (-2.0f64).exp();
        for (axis, (actual, &student)) in gradient.iter().zip(&student_values).enumerate() {
            let expected =
                (f64::from(student) - 2.0).exp() / student_denominator - (-(axis as f64)).exp() / teacher_denominator;
            assert_abs_diff_eq!(*actual, expected, epsilon = 1e-13);
        }
        assert!(gradient[0] < 0.0);
        assert!(gradient[1] > 0.0);
        assert!(gradient[2] > 0.0);
        assert!(gradient.iter().sum::<f64>().abs() < 1e-14);
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_differentiation_shared_masks() {
        // A class that both distributions mask is excluded, so the remaining classes keep the cancellation-resistant
        // gradient instead of the rounded direct difference, whose `f32` resolution near `0.7` is about `6e-8`.
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let teacher = Array::vector(vec![2.0f32, 1.0, f32::NEG_INFINITY]).unwrap();
        let student_values = [2.0f32 - 1e-7, 1.0f32 + 1e-7, f32::NEG_INFINITY];
        let (loss, gradient) = differentiate_at(Array::vector(student_values.to_vec()).unwrap())
            .with_captures(teacher)
            .value_and_gradient(|student, teacher| function.call(student, teacher))
            .unwrap();
        let target_denominator = 1.0 + (-1.0f64).exp();
        let log_denominator = student_values[..2].iter().map(|&value| f64::from(value).exp()).sum::<f64>().ln();
        let expected_loss = (log_denominator - f64::from(student_values[0])) / target_denominator
            + (-1.0f64).exp() / target_denominator * (log_denominator - f64::from(student_values[1]));
        assert_abs_diff_eq!(f64::from(loss.elements::<f32>().unwrap()[0]), expected_loss, epsilon = 1e-7);
        let gradient = gradient.to_f64s();
        let student_denominator = student_values[..2].iter().map(|&value| (f64::from(value) - 2.0).exp()).sum::<f64>();
        let teacher_denominator = 1.0 + (-1.0f64).exp();
        for (axis, (actual, &student)) in gradient[..2].iter().zip(&student_values[..2]).enumerate() {
            let expected =
                (f64::from(student) - 2.0).exp() / student_denominator - (-(axis as f64)).exp() / teacher_denominator;
            assert_abs_diff_eq!(*actual, expected, epsilon = 1e-13);
        }
        assert_eq!(gradient[2], 0.0);
        assert!(gradient[0] < 0.0 && gradient[1] > 0.0);
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_differentiation_common_offset() {
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let gradient = differentiate_at(Array::vector(vec![1.0f32, 0.5, -0.5]).unwrap())
            .with_captures(Array::vector(vec![0.0f32, -0.5, -1.5]).unwrap())
            .gradient(|student, teacher| function.call(student, teacher))
            .unwrap();
        assert_eq!(gradient, Array::vector(vec![0.0f32, 0.0, 0.0]).unwrap());

        // A shared mask does not take part in the offset, so a negative common offset also cancels exactly.
        let gradient = differentiate_at(Array::vector(vec![-1.0f32, -1.5, f32::NEG_INFINITY]).unwrap())
            .with_captures(Array::vector(vec![0.0f32, -0.5, f32::NEG_INFINITY]).unwrap())
            .gradient(|student, teacher| function.call(student, teacher))
            .unwrap();
        assert_eq!(gradient, Array::vector(vec![0.0f32, 0.0, 0.0]).unwrap());
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_differentiation_distant_teacher() {
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let student = Array::vector(vec![-1000.0f32, 1000.0]).unwrap();
        let teacher = Array::vector(vec![1000.0f32, -1000.0]).unwrap();
        assert_eq!(
            differentiate_at(student)
                .with_captures(teacher)
                .value_and_gradient(|student, teacher| function.call(student, teacher)),
            Ok((Array::scalar(2000.0f32).unwrap(), Array::vector(vec![-1.0f32, 1.0]).unwrap())),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_differentiation_masks_and_singleton() {
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let teacher = Array::vector(vec![0.0f32, f32::NEG_INFINITY]).unwrap();
        assert_eq!(
            differentiate_at(teacher.clone())
                .with_captures(teacher)
                .value_and_gradient(|student, teacher| function.call(student, teacher)),
            Ok((Array::scalar(0.0f32).unwrap(), Array::vector(vec![0.0f32, 0.0]).unwrap())),
        );

        // A class that only the teacher masks routes the row through the direct difference and keeps the loss finite,
        // while a class that only the student masks makes the loss infinite.
        let (loss, gradient) = differentiate_at(Array::vector(vec![0.0f32, 0.0]).unwrap())
            .with_captures(Array::vector(vec![0.0f32, f32::NEG_INFINITY]).unwrap())
            .value_and_gradient(|student, teacher| function.call(student, teacher))
            .unwrap();
        assert_eq!(loss, Array::scalar(std::f32::consts::LN_2).unwrap());
        assert_eq!(gradient, Array::vector(vec![-0.5f32, 0.5]).unwrap());
        let (loss, gradient) = differentiate_at(Array::vector(vec![0.0f32, f32::NEG_INFINITY]).unwrap())
            .with_captures(Array::vector(vec![0.0f32, 0.0]).unwrap())
            .value_and_gradient(|student, teacher| function.call(student, teacher))
            .unwrap();
        assert_eq!(loss, Array::scalar(f32::INFINITY).unwrap());
        assert_eq!(gradient, Array::vector(vec![0.5f32, -0.5]).unwrap());
        assert_eq!(
            differentiate_at(Array::vector(vec![1000.0f32]).unwrap())
                .with_captures(Array::vector(vec![-1000.0f32]).unwrap())
                .value_and_gradient(|student, teacher| function.call(student, teacher)),
            Ok((Array::scalar(0.0f32).unwrap(), Array::vector(vec![0.0f32]).unwrap())),
        );
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_differentiation_narrow_inputs() {
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let logits = Array::vector(vec![bf16::from_f32(1.0), bf16::from_f32(0.0)]).unwrap();
        let targets = Array::vector(vec![bf16::from_f32(0.0); 2]).unwrap();
        let (loss, gradient) = differentiate_at(logits)
            .with_captures(targets)
            .value_and_gradient(|logits, targets| function.call(logits, targets))
            .unwrap();

        // These represented `BF16` inputs are exact. Compute the reference in `F32` and round only the final values.
        let expected_loss = bf16::from_f32(1.0f32.exp().ln_1p() - 0.5);
        let probability = 1.0f32 / (1.0 + (-1.0f32).exp());
        let expected_gradient = [bf16::from_f32(probability - 0.5), bf16::from_f32(0.5 - probability)];
        assert_eq!(loss.r#type().as_ref(), &ArrayType::scalar(DataType::BF16));
        assert_eq!(gradient.r#type().as_ref(), &ArrayType::new_static(DataType::BF16, [2]));
        assert_eq!(loss.elements::<bf16>(), Ok(vec![expected_loss]));
        assert_eq!(gradient.elements::<bf16>(), Ok(expected_gradient.to_vec()));
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_differentiation_jvp() {
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let (_, tangent) = differentiate_at(Array::vector(vec![1.0f64, 0.0]).unwrap())
            .with_captures(Array::vector(vec![0.0f64, 0.0]).unwrap())
            .jvp(Array::vector(vec![3.0f64, -2.0]).unwrap(), |student, teacher| function.call(student, teacher))
            .unwrap();
        let expected = 5.0 * (1.0 / (1.0 + (-1.0f64).exp()) - 0.5);
        assert_abs_diff_eq!(tangent.elements::<f64>().unwrap()[0], expected, epsilon = 1e-15);
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_differentiation_layout() {
        // Whether each broadcast along the class axis keeps the explicit layout of the logits. The normalizations of
        // the target logits and of the logits each broadcast their class indices, pivot, and correction, where the
        // floating-point ones keep the layout. The derivative rule then broadcasts its offset, centering sum,
        // closeness test, correction, and residual with the default layout. The tangent of the logits has no
        // explicit layout, because a tangent need not be stored like its primal.
        let layout = Layout::Strided(StridedLayout::new(vec![12, 4]));
        let tangent_type = ArrayType::new_static(DataType::F32, [2, 3]);
        let r#type = tangent_type.clone().with_layout(layout);
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let (_, program) = ArrayContext::trace(
            |(logits, target_logits, tangent): (_, _, _)| {
                differentiate_at(logits)
                    .with_captures(target_logits)
                    .jvp(tangent, |logits, target_logits| function.call(logits, target_logits))
                    .map(|(_, tangent)| tangent)
                    .map_err(ProgramError::from)
            },
            (r#type.clone(), r#type, tangent_type),
        )
        .unwrap();
        let layouts = program
            .regions()
            .iter()
            .flat_map(|region| {
                region.instructions().iter().filter_map(|instruction| match instruction.operation() {
                    ArrayOperation::Broadcast(operation) if operation.output_axes() == [0] => {
                        let output_type = region.atoms()[instruction.outputs()[0].index()].r#type();
                        Some((output_type.data_type(), output_type.layout().is_some()))
                    }
                    _ => None,
                })
            })
            .collect::<Vec<_>>();
        let normalization = [(DataType::I64, false), (DataType::F32, true), (DataType::F32, true)];
        let rule = [
            (DataType::F32, false),
            (DataType::F32, false),
            (DataType::Boolean, false),
            (DataType::F32, false),
            (DataType::F32, false),
        ];
        assert_eq!(layouts, [normalization.as_slice(), normalization.as_slice(), rule.as_slice()].concat());
    }

    #[test]
    fn test_softmax_cross_entropy_with_target_logits_differentiation_hessian() {
        let function = softmax_cross_entropy_with_target_logits::<ArrayContext>(-1);
        let hessian = differentiate_at(Array::vector(vec![0.0f64, 0.0]).unwrap())
            .with_captures(Array::vector(vec![0.0f64, 0.0]).unwrap())
            .hessian(|student, teacher| function.call(student, teacher))
            .unwrap();
        assert_eq!(hessian.values()[0], Array::matrix(2, 2, vec![0.25f64, -0.25, -0.25, 0.25]).unwrap());

        // Even when both inputs are active, mixed and target-target derivatives stay exactly zero.
        let hessian =
            differentiate_at((Array::vector(vec![0.0f64, 0.0]).unwrap(), Array::vector(vec![0.0f64, 0.0]).unwrap()))
                .hessian(|(logits, targets)| function.call(logits, targets))
                .unwrap();
        assert_eq!(
            hessian.values(),
            &[
                Array::matrix(2, 2, vec![0.25f64, -0.25, -0.25, 0.25]).unwrap(),
                Array::matrix(2, 2, vec![0.0f64; 4]).unwrap(),
                Array::matrix(2, 2, vec![0.0f64; 4]).unwrap(),
                Array::matrix(2, 2, vec![0.0f64; 4]).unwrap(),
            ],
        );

        // Unselected centered differences may be NaN at shared masks or enormous at distant logits. The guarded
        // exponential branch must not contaminate either Hessian with non-finite coefficients.
        let masked = Array::vector(vec![0.0f64, f64::NEG_INFINITY]).unwrap();
        let hessian = differentiate_at(masked.clone())
            .with_captures(masked)
            .hessian(|student, teacher| function.call(student, teacher))
            .unwrap();
        assert_eq!(hessian.values()[0], Array::matrix(2, 2, vec![0.0f64; 4]).unwrap());

        // A shared mask beside two live classes leaves the live classes' curvature intact.
        let masked = Array::vector(vec![0.0f64, 0.0, f64::NEG_INFINITY]).unwrap();
        let hessian = differentiate_at(masked.clone())
            .with_captures(masked)
            .hessian(|student, teacher| function.call(student, teacher))
            .unwrap();
        assert_eq!(
            hessian.values()[0],
            Array::matrix(3, 3, vec![0.25f64, -0.25, 0.0, -0.25, 0.25, 0.0, 0.0, 0.0, 0.0]).unwrap(),
        );

        let hessian = differentiate_at(Array::vector(vec![-1000.0f64, 1000.0]).unwrap())
            .with_captures(Array::vector(vec![1000.0f64, -1000.0]).unwrap())
            .hessian(|student, teacher| function.call(student, teacher))
            .unwrap();
        assert_eq!(hessian.values()[0], Array::matrix(2, 2, vec![0.0f64; 4]).unwrap());
    }
}
