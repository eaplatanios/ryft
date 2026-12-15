//! Stateless transformations that rescale updates by norms or center gradients.
//!
//! [`ScaleByTrustRatio`] scales every leaf by the ratio of the norms of its parameter and its update.
//! [`ScaleByParameterBlockNorm`] and [`ScaleByParameterBlockRms`] scale each leaf by the norm or root mean square of
//! its parameter. [`NormalizeByUpdateNorm`] divides all updates by their global norm, and [`Centralize`] subtracts
//! the mean over all axes but the first from every leaf of rank-2 or higher.

use ryft_core::{Add, DataType, Div, Mul, Parameterized, ReductionKind};

use crate::{
    Optimizer, OptimizerError, OptimizerValue, UpdateArguments, all_axes, convert_to, statistic_data_type,
    validate_non_negative, validate_parameters, validate_positive,
};

// TODO(eaplatanios): Review this module.

/// Layer-wise adaptation from [You et al. (2020)](https://arxiv.org/abs/1904.00962), used in [`Lamb`](crate::Lamb).
/// This transformation scales each update leaf by the ratio of its parameter norm to its update norm.
///
/// For an update `u` and its parameter `θ`, the transformation clamps both norms `‖u‖` and `‖θ‖` from below at a
/// minimum norm. If either clamped norm is zero, it returns `u` unchanged. Otherwise, it returns
/// `u · c · ‖θ‖ / (‖u‖ + ε)` with trust coefficient `c`. The defaults are a minimum norm of `0`, `c = 1`, and `ε = 0`.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByTrustRatio {
    /// Smallest norm, at which the norms of the parameters and updates are clamped from below.
    minimum_norm: f64,

    /// Trust coefficient `c` that multiplies the ratio of the norms.
    trust_coefficient: f64,

    /// Term `ε` that is added to the norms of the updates.
    epsilon: f64,
}

impl ScaleByTrustRatio {
    /// Creates a new [`ScaleByTrustRatio`] with the default hyperparameters.
    #[inline]
    pub fn new() -> Self {
        Self { minimum_norm: 0.0, trust_coefficient: 1.0, epsilon: 0.0 }
    }

    /// Returns this transformation with `minimum_norm` as the norm at which it clamps the norms from below.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `minimum_norm` is negative or not finite.
    pub fn with_minimum_norm(mut self, minimum_norm: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("minimum_norm", minimum_norm)?;
        self.minimum_norm = minimum_norm;
        Ok(self)
    }

    /// Returns this transformation with `trust_coefficient` as the coefficient that multiplies the ratio of the norms.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `trust_coefficient` is negative or not finite.
    pub fn with_trust_coefficient(mut self, trust_coefficient: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("trust_coefficient", trust_coefficient)?;
        self.trust_coefficient = trust_coefficient;
        Ok(self)
    }

    /// Returns this transformation with `epsilon` as the term that is added to the norms of the updates.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("epsilon", epsilon)?;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Returns the norm at which this transformation clamps the norms from below.
    #[inline]
    pub fn minimum_norm(&self) -> f64 {
        self.minimum_norm
    }

    /// Returns the trust coefficient `c` of this transformation.
    #[inline]
    pub fn trust_coefficient(&self) -> f64 {
        self.trust_coefficient
    }

    /// Returns the term `ε` that this transformation adds to the norms of the updates.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Returns `update` scaled by the trust ratio for `parameter`, computed in the statistic data type of `update`.
    pub(crate) fn scale_leaf<P: OptimizerValue>(&self, update: &P, parameter: &P) -> Result<P, OptimizerError> {
        let parameter = convert_to(parameter, update.r#type().data_type())?;
        let parameter_norm = clamped_norm(&parameter, ReductionKind::Sum, self.minimum_norm)?;
        let update_norm = clamped_norm(update, ReductionKind::Sum, self.minimum_norm)?;

        // Normalize before multiplying because the ratio itself can overflow. When either norm vanishes, use
        // one for both factors so the update passes through and the division stays finite in reverse mode.
        let zero = parameter_norm.fill_like(0f64)?;
        let one = parameter_norm.fill_like(1f64)?;
        let zero_norm = parameter_norm.equal(&zero)?.or(&update_norm.equal(&zero)?)?;
        let numerator = Mul::mul(&parameter_norm, &parameter_norm.fill_like(self.trust_coefficient)?)?;
        let denominator = Add::add(&update_norm, &update_norm.fill_like(self.epsilon)?)?;
        let direction = update.div(&zero_norm.select(&one, &denominator)?)?;
        Ok(Mul::mul(&direction, &zero_norm.select(&one, &numerator)?)?)
    }
}

impl Default for ScaleByTrustRatio {
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByTrustRatio {
    type State<S: Parameterized<P>> = ();

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = arguments;
        map_with_parameters(gradients, parameters, |update, parameter| self.scale_leaf(update, parameter))
            .map(|updates| (updates, state))
    }
}

/// Transformation that scales each update leaf by the norm of its parameter, clamped from below at a minimum scale. The
/// default minimum scale is `1e-3`.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByParameterBlockNorm {
    /// Smallest scale, at which the norms of the parameters are clamped from below.
    minimum_scale: f64,
}

impl ScaleByParameterBlockNorm {
    /// Creates a new [`ScaleByParameterBlockNorm`] with the default minimum scale.
    #[inline]
    pub fn new() -> Self {
        Self { minimum_scale: 1e-3 }
    }

    /// Returns this transformation with `minimum_scale` as the scale at which it clamps the norms from below.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `minimum_scale` is negative or not finite.
    pub fn with_minimum_scale(mut self, minimum_scale: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("minimum_scale", minimum_scale)?;
        self.minimum_scale = minimum_scale;
        Ok(self)
    }

    /// Returns the scale at which this transformation clamps the norms of the parameters from below.
    #[inline]
    pub fn minimum_scale(&self) -> f64 {
        self.minimum_scale
    }
}

impl Default for ScaleByParameterBlockNorm {
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByParameterBlockNorm {
    type State<S: Parameterized<P>> = ();

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = arguments;
        map_with_parameters(gradients, parameters, |update, parameter| {
            let parameter = convert_to(parameter, update.r#type().data_type())?;
            Ok(update.mul(&clamped_norm(&parameter, ReductionKind::Sum, self.minimum_scale)?)?)
        })
        .map(|updates| (updates, state))
    }
}

/// Transformation that scales each update leaf by the root mean square of its parameter, clamped from below at
/// `1e-3` by default. This gives [`Adafactor`](crate::Adafactor) its relative step size.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByParameterBlockRms {
    /// Smallest scale, at which the root mean squares of the parameters are clamped from below.
    minimum_scale: f64,
}

impl ScaleByParameterBlockRms {
    /// Creates a new [`ScaleByParameterBlockRms`] with the default minimum scale.
    #[inline]
    pub fn new() -> Self {
        Self { minimum_scale: 1e-3 }
    }

    /// Returns this transformation with `minimum_scale` as the lower bound on the root mean squares.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `minimum_scale` is negative or not finite.
    pub fn with_minimum_scale(mut self, minimum_scale: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("minimum_scale", minimum_scale)?;
        self.minimum_scale = minimum_scale;
        Ok(self)
    }

    /// Returns the scale at which this transformation clamps the root mean squares of the parameters from below.
    #[inline]
    pub fn minimum_scale(&self) -> f64 {
        self.minimum_scale
    }
}

impl Default for ScaleByParameterBlockRms {
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByParameterBlockRms {
    type State<S: Parameterized<P>> = ();

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = arguments;
        map_with_parameters(gradients, parameters, |update, parameter| {
            let parameter = convert_to(parameter, update.r#type().data_type())?;
            Ok(update.mul(&clamped_norm(&parameter, ReductionKind::Mean, self.minimum_scale)?)?)
        })
        .map(|updates| (updates, state))
    }
}

/// Transformation that divides all updates by their global norm. For updates `g` with global norm `‖g‖`, a scale factor
/// `s`, and a stabilizing term `ε`, it returns `g / ((‖g‖ + ε) / s)`. The sum of squares accumulates in `f32`, or in
/// `f64` when any leaf is `f64`. The defaults are `s = 1` and `ε = 1e-6`. A zero update stays zero even when `ε = 0`.
#[derive(Clone, Debug, PartialEq)]
pub struct NormalizeByUpdateNorm {
    /// Factor `s` by which the normalized updates are scaled.
    scale_factor: f64,

    /// Term `ε` that is added to the global norm.
    epsilon: f64,
}

impl NormalizeByUpdateNorm {
    /// Creates a new [`NormalizeByUpdateNorm`] with the default hyperparameters.
    #[inline]
    pub fn new() -> Self {
        Self { scale_factor: 1.0, epsilon: 1e-6 }
    }

    /// Returns this transformation with `scale_factor` as the factor by which it scales the normalized updates.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `scale_factor` is not positive and finite.
    pub fn with_scale_factor(mut self, scale_factor: f64) -> Result<Self, OptimizerError> {
        validate_positive("scale_factor", scale_factor)?;
        self.scale_factor = scale_factor;
        Ok(self)
    }

    /// Returns this transformation with `epsilon` as the term that is added to the global norm.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("epsilon", epsilon)?;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Returns the factor `s` by which this transformation scales the normalized updates.
    #[inline]
    pub fn scale_factor(&self) -> f64 {
        self.scale_factor
    }

    /// Returns the term `ε` that this transformation adds to the global norm.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }
}

impl Default for NormalizeByUpdateNorm {
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for NormalizeByUpdateNorm {
    type State<S: Parameterized<P>> = ();

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = arguments;
        validate_parameters(&gradients, parameters)?;

        let structure = gradients.parameter_structure();
        let gradients = gradients.into_parameters().collect::<Vec<_>>();
        let Some((scale, norm)) = scaled_global_norm(&gradients)? else {
            return Ok((S::from_parameters(structure, gradients)?, state));
        };

        // Keep the numerator and denominator in the same units. Multiplying by the reciprocal prevents XLA
        // from combining two successive divisions into one division by the potentially overflowing norm.
        let denominator = Add::add(&norm, &Div::div(&norm.fill_like(self.epsilon)?, &scale)?)?;
        let zero = denominator.equal(&denominator.fill_like(0f64)?)?;
        let one = denominator.fill_like(1f64)?;
        let inverse = Div::div(&one, &zero.select(&one, &denominator)?)?;
        let factor = norm.fill_like(self.scale_factor)?;

        let updates = gradients
            .into_iter()
            .map(|gradient| {
                let data_type = gradient.r#type().data_type();
                let gradient = Div::div(&convert_to(&gradient, norm.r#type().data_type())?, &scale)?;
                let normalized = Mul::mul(&gradient, &inverse)?;
                let update = if self.scale_factor == 1.0 { normalized } else { Mul::mul(&normalized, &factor)? };
                Ok(convert_to(&update, data_type)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

/// Gradient centralization of [Yong et al. (2020)](https://arxiv.org/abs/2004.01461). For each leaf of rank-2 or
/// higher, it subtracts the mean over all axes except the first. Scalars and vectors pass through unchanged.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Centralize;

impl Centralize {
    /// Creates a new [`Centralize`].
    #[inline]
    pub fn new() -> Self {
        Self
    }
}

impl<P: OptimizerValue> Optimizer<P> for Centralize {
    type State<S: Parameterized<P>> = ();

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = arguments;
        map_with_parameters(gradients, parameters, |update, _| {
            let rank = update.r#type().rank();
            if rank < 2 {
                return Ok(update.clone());
            }
            let mean =
                update.reduce(&(1..rank).collect::<Vec<_>>(), ReductionKind::Mean)?.broadcast_like(update, &[0])?;
            Ok(update.sub(&mean)?)
        })
        .map(|updates| (updates, state))
    }
}

/// Returns the updates that `function` computes for every leaf of `gradients` and its parameter in `parameters`, after
/// validating that they have the same structure. Each gradient is converted to its statistic data type before
/// `function` is called and the result is converted back. Only transformations that use parameters convert them.
pub(super) fn map_with_parameters<P: OptimizerValue, S: Parameterized<P>>(
    gradients: S,
    parameters: &S,
    function: impl Fn(&P, &P) -> Result<P, OptimizerError>,
) -> Result<S, OptimizerError> {
    validate_parameters(&gradients, parameters)?;
    let structure = gradients.parameter_structure();
    let updates = gradients
        .into_parameters()
        .zip(parameters.parameters())
        .map(|(gradient, parameter)| {
            let data_type = gradient.r#type().data_type();
            let statistic_type = statistic_data_type(data_type);
            let update = function(&convert_to(&gradient, statistic_type)?, parameter)?;
            Ok(convert_to(&update, data_type)?)
        })
        .collect::<Result<Vec<_>, OptimizerError>>()?;
    Ok(S::from_parameters(structure, updates)?)
}

/// Returns the rank-0 squared global norm of `leaves`, or [`None`] when there are no leaves. The sum of squares
/// accumulates in `f32`, or in `f64` when any leaf is `f64`.
pub(crate) fn global_squared_norm<P: OptimizerValue>(leaves: &[P]) -> Result<Option<P>, OptimizerError> {
    sum_of_squares(leaves, None)
}

/// Returns the common scale and the global norm of `leaves` divided by that scale. Keeping them separate lets a caller
/// normalize finite updates even when their norm would overflow. A structure without leaves has no norm.
pub(super) fn scaled_global_norm<P: OptimizerValue>(leaves: &[P]) -> Result<Option<(P, P)>, OptimizerError> {
    let mut maximum: Option<P> = None;
    for leaf in leaves {
        let leaf = convert_to(leaf, statistic_data_type(leaf.r#type().data_type()))?;
        let magnitude = norm_scale(&leaf, &all_axes(&leaf))?;
        maximum = Some(match maximum {
            None => magnitude,
            Some(maximum) => maximum.max(&magnitude)?,
        });
    }
    let Some(maximum) = maximum else { return Ok(None) };

    let scale = nonzero_scale(&maximum)?;
    let squared_norm = sum_of_squares(leaves, Some(&scale))?.unwrap();
    Ok(Some((scale, safe_sqrt(&squared_norm)?)))
}

/// Sums the squares of all elements of `leaves`, dividing each leaf by `scale` before squaring when provided.
fn sum_of_squares<P: OptimizerValue>(leaves: &[P], scale: Option<&P>) -> Result<Option<P>, OptimizerError> {
    let statistic_type = if let Some(scale) = scale {
        scale.r#type().data_type()
    } else if leaves.iter().any(|leaf| leaf.r#type().data_type() == DataType::F64) {
        DataType::F64
    } else {
        DataType::F32
    };

    let mut squared_norm: Option<P> = None;
    for leaf in leaves {
        let mut leaf = convert_to(leaf, statistic_type)?;
        if let Some(scale) = scale {
            leaf = Div::div(&leaf, scale)?;
        }
        let leaf_squared_norm = Mul::mul(&leaf, &leaf)?.reduce(&all_axes(&leaf), ReductionKind::Sum)?;
        squared_norm = Some(match squared_norm {
            None => leaf_squared_norm,
            Some(squared_norm) => Add::add(&squared_norm, &leaf_squared_norm)?,
        });
    }
    Ok(squared_norm)
}

/// Returns the norm or root mean square of `value` clamped from below at `minimum`.
fn clamped_norm<P: OptimizerValue>(value: &P, kind: ReductionKind, minimum: f64) -> Result<P, OptimizerError> {
    let norm = reduced_norm(value, &all_axes(value), kind)?;
    if minimum == 0.0 {
        return Ok(norm);
    }
    let minimum = norm.fill_like(minimum)?;
    Ok(norm.less_than_or_equal(&minimum)?.select(&minimum, &norm)?)
}

/// Returns the norm or root mean square along `axes`, using the sum or mean of the scaled squares, respectively.
pub(super) fn reduced_norm<P: OptimizerValue>(
    value: &P,
    axes: &[usize],
    kind: ReductionKind,
) -> Result<P, OptimizerError> {
    let scale = nonzero_scale(&norm_scale(value, axes)?)?;
    let rank = value.r#type().rank();
    let scaled = if axes.len() == rank {
        value.div(&scale)?
    } else {
        let kept_axes = (0..rank).filter(|axis| !axes.contains(axis)).collect::<Vec<_>>();
        value.div(&scale.broadcast_like(value, &kept_axes)?)?
    };
    let squared = Mul::mul(&scaled, &scaled)?.reduce(axes, kind)?;
    Ok(Mul::mul(&scale, &safe_sqrt(&squared)?)?)
}

/// Returns a scale for a sum of squares. A sum of magnitudes is cheaper to reduce than a floating-point maximum
/// on XLA CPU. For `n` elements, `‖x‖₁ / √n ≤ ‖x‖₂ ≤ ‖x‖₁`. Halving the lower bound leaves room to round to a
/// power of two without exceeding the norm. This avoids rounding each element during rescaling.
fn norm_scale<P: OptimizerValue>(value: &P, axes: &[usize]) -> Result<P, OptimizerError> {
    let magnitude = value.stop_gradient()?.abs()?;
    let r#type = value.r#type();
    let count = axes
        .iter()
        .map(|&axis| r#type.shape().dimensions().get(axis)?.value().map(|size| size as f64))
        .product::<Option<f64>>();
    let Some(count) = count else { return Ok(magnitude.reduce_max(axes)?) };
    let sum = magnitude.reduce(axes, ReductionKind::Sum)?;

    // Keep the scale normal even when a sum of finite magnitudes overflows or the slice is nearly zero.
    let (minimum, maximum, exponent_bits) = if r#type.data_type() == DataType::F64 {
        (f64::MIN_POSITIVE, f64::MAX, 11)
    } else {
        (f64::from(f32::MIN_POSITIVE), f64::from(f32::MAX), 8)
    };
    let divisor = 2.0 * count.max(1.0).sqrt();
    let bounded = sum.clamp(&sum.fill_like(minimum * divisor)?, &sum.fill_like(maximum)?)?;
    let scale = Mul::mul(&bounded, &sum.fill_like(divisor.recip())?)?.reduce_precision(exponent_bits, 0)?;

    // A zero leaf must not set the scale of other leaves in a global norm.
    Ok(sum.equal(&sum.fill_like(0f64)?)?.select(&sum, &scale)?)
}

/// Replaces a zero or non-finite scale with one before division.
fn nonzero_scale<P: OptimizerValue>(scale: &P) -> Result<P, OptimizerError> {
    let positive = scale.greater_than(&scale.fill_like(0f64)?)?;
    let finite = scale.less_than(&scale.fill_like(f64::INFINITY)?)?;
    Ok(positive.and(&finite)?.select(scale, &scale.fill_like(1f64)?)?)
}

/// Returns the square root of `value` with a zero derivative at zero. Masking the input before taking the square root
/// keeps reverse mode from dividing by zero even when the incoming cotangent is zero.
pub(crate) fn safe_sqrt<P: OptimizerValue>(value: &P) -> Result<P, OptimizerError> {
    let zero = value.fill_like(0f64)?;
    let at_zero = value.equal(&zero)?;
    let root = at_zero.select(&value.fill_like(1f64)?, value)?.sqrt()?;
    Ok(at_zero.select(&zero, &root)?)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{Array, differentiate_at};

    use crate::tests::{assert_parity, parity_updates, vector_updates};

    use super::*;

    #[test]
    fn test_scale_by_trust_ratio_new() {
        let trust_ratio = ScaleByTrustRatio::new();
        assert_eq!(
            (trust_ratio.minimum_norm(), trust_ratio.trust_coefficient(), trust_ratio.epsilon()),
            (0.0, 1.0, 0.0),
        );
        assert_eq!(ScaleByTrustRatio::default(), trust_ratio);

        let trust_ratio = trust_ratio
            .with_minimum_norm(1.0)
            .unwrap()
            .with_trust_coefficient(0.5)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap();
        assert_eq!(
            (trust_ratio.minimum_norm(), trust_ratio.trust_coefficient(), trust_ratio.epsilon()),
            (1.0, 0.5, 1e-3),
        );

        assert!(matches!(
            ScaleByTrustRatio::new().with_trust_coefficient(-1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`trust_coefficient` must be finite and non-negative but got `-1`",
        ));
    }

    #[test]
    fn test_scale_by_trust_ratio_update() {
        // The parameter has norm `5` and the update has norm `2`, so the trust ratio is `2.5`.
        let trust_ratio = ScaleByTrustRatio::new();
        assert_eq!(vector_updates(&trust_ratio, &[3.0, 4.0], &[&[0.0, 2.0]]), vec![vec![0.0, 5.0]]);

        // The ratio is about `1e40`, but the scaled update still fits in `f32`.
        assert_eq!(vector_updates(&trust_ratio, &[1e20], &[&[-1e-20]]), vec![vec![-1e20]]);

        // A zero parameter norm keeps the update. With a minimum norm of `1`, the ratio becomes `0.5`.
        assert_eq!(vector_updates(&trust_ratio, &[0.0, 0.0], &[&[0.0, 2.0]]), vec![vec![0.0, 2.0]]);
        let trust_ratio = trust_ratio.with_minimum_norm(1.0).unwrap();
        assert_eq!(vector_updates(&trust_ratio, &[0.0, 0.0], &[&[0.0, 2.0]]), vec![vec![0.0, 1.0]]);
    }

    #[test]
    fn test_scale_by_trust_ratio_update_reference_values() {
        // Optax 9ecde04b: `optax.scale_by_trust_ratio()`.
        const TRUST_RATIO: [[f32; 9]; 4] = [
            [0.6123724, -1.2247448, 1.8371173, 1.1952286, -0.29880714, 0.5976143, -0.8964215, 1.4940357, -1.792843],
            [-0.83487195, 4.17436, 1.6697439, 1.4591105, 2.1886659, -2.918221, 0.72955525, -1.4591105, 2.5534432],
            [4.689134, -1.5630447, -3.1260893, -1.189078, 0.39635932, 3.5672338, 1.9817966, 3.1708746, -0.79271865],
            [2.5673616, 1.9255213, -4.4928827, 0.8867108, -2.6601326, 0.4433554, -3.9901986, 1.7734216, 2.6601326],
        ];
        // Optax 9ecde04b: `optax.scale_by_trust_ratio(min_norm=1.5, trust_coefficient=0.5, eps=1e-3)`.
        const TRUST_RATIO_CONFIGURED: [[f32; 9]; 4] = [
            [
                0.07632538,
                -0.15265076,
                0.22897613,
                0.37980527,
                -0.09495132,
                0.18990263,
                -0.28485397,
                0.47475657,
                -0.56970793,
            ],
            [
                -0.04288311,
                0.21441554,
                0.08576622,
                0.22694702,
                0.34042054,
                -0.45389405,
                0.11347351,
                -0.22694702,
                0.39715728,
            ],
            [
                0.25522915,
                -0.08507638,
                -0.17015275,
                -0.16382533,
                0.054608442,
                0.49147594,
                0.2730422,
                0.43686754,
                -0.109216884,
            ],
            [
                0.16680108,
                0.12510082,
                -0.2919019,
                0.1102077,
                -0.33062312,
                0.05510385,
                -0.49593464,
                0.2204154,
                0.33062312,
            ],
        ];
        assert_parity(&parity_updates(&ScaleByTrustRatio::new()), &TRUST_RATIO);
        let trust_ratio = ScaleByTrustRatio::new()
            .with_minimum_norm(1.5)
            .unwrap()
            .with_trust_coefficient(0.5)
            .unwrap()
            .with_epsilon(1e-3)
            .unwrap();
        assert_parity(&parity_updates(&trust_ratio), &TRUST_RATIO_CONFIGURED);
    }

    #[test]
    fn test_scale_by_parameter_block_norm_new() {
        assert_eq!(ScaleByParameterBlockNorm::new().minimum_scale(), 1e-3);
        assert_eq!(ScaleByParameterBlockNorm::default(), ScaleByParameterBlockNorm::new());
        assert_eq!(ScaleByParameterBlockNorm::new().with_minimum_scale(0.5).unwrap().minimum_scale(), 0.5);
        assert!(matches!(
            ScaleByParameterBlockNorm::new().with_minimum_scale(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`minimum_scale` must be finite and non-negative but got `NaN`",
        ));
    }

    #[test]
    fn test_scale_by_parameter_block_norm_update() {
        // The parameter `[3, 4]` has the norm `5`, and a zero parameter is clamped at the minimum scale `1e-3`.
        let scale = ScaleByParameterBlockNorm::new();
        assert_eq!(vector_updates(&scale, &[3.0, 4.0], &[&[1.0, 2.0]]), vec![vec![5.0, 10.0]]);
        assert_eq!(vector_updates(&scale, &[0.0, 0.0], &[&[1.0, 2.0]]), vec![vec![1e-3f32, 2.0 * 1e-3f32]]);
    }

    #[test]
    fn test_scale_by_parameter_block_norm_update_reference_values() {
        // Optax 9ecde04b: `optax.scale_by_param_block_norm(min_scale=1e-3)`.
        const EXPECTED: [[f32; 9]; 4] = [
            [0.2291288, -0.4582576, 0.6873864, 1.1401755, -0.28504387, 0.57008773, -0.8551316, 1.4252193, -1.7102633],
            [-0.15716384, 0.78581923, 0.3143277, 0.9695355, 1.4543034, -1.939071, 0.48476776, -0.9695355, 1.6966872],
            [
                0.93865037,
                -0.31288347,
                -0.62576693,
                -0.69318795,
                0.23106265,
                2.0795639,
                1.1553133,
                1.8485012,
                -0.4621253,
            ],
            [0.5965884, 0.4474413, -1.0440296, 0.48576012, -1.4572804, 0.24288006, -2.1859205, 0.97152025, 1.4572804],
        ];
        assert_parity(&parity_updates(&ScaleByParameterBlockNorm::new().with_minimum_scale(1e-3).unwrap()), &EXPECTED);
    }

    #[test]
    fn test_scale_by_parameter_block_rms_new() {
        assert_eq!(ScaleByParameterBlockRms::new().minimum_scale(), 1e-3);
        assert_eq!(ScaleByParameterBlockRms::default(), ScaleByParameterBlockRms::new());
        assert_eq!(ScaleByParameterBlockRms::new().with_minimum_scale(0.5).unwrap().minimum_scale(), 0.5);
    }

    #[test]
    fn test_scale_by_parameter_block_rms_update() {
        // The parameter `[3, 4]` has the root mean square `√((9 + 16) / 2) = √12.5`.
        let scale = ScaleByParameterBlockRms::new();
        assert_eq!(
            vector_updates(&scale, &[3.0, 4.0], &[&[1.0, 2.0]]),
            vec![vec![12.5f32.sqrt(), 2.0 * 12.5f32.sqrt()]],
        );
        assert_eq!(vector_updates(&scale, &[0.0, 0.0], &[&[1.0, 2.0]]), vec![vec![1e-3f32, 2.0 * 1e-3f32]]);
    }

    #[test]
    fn test_scale_by_parameter_block_rms_update_reference_values() {
        // Optax 9ecde04b: `optax.scale_by_param_block_rms(min_scale=1e-3)`.
        const EXPECTED: [[f32; 9]; 4] = [
            [
                0.13228756,
                -0.26457512,
                0.39686272,
                0.4654747,
                -0.116368674,
                0.23273735,
                -0.34910604,
                0.5818434,
                -0.6982121,
            ],
            [
                -0.08033207,
                0.40166035,
                0.16066414,
                0.29000708,
                0.4350106,
                -0.58001417,
                0.14500354,
                -0.29000708,
                0.50751233,
            ],
            [
                0.47718617,
                -0.15906206,
                -0.31812412,
                -0.20771646,
                0.06923882,
                0.62314934,
                0.3461941,
                0.55391055,
                -0.13847764,
            ],
            [
                0.30807996,
                0.23105998,
                -0.5391399,
                0.14033374,
                -0.42100123,
                0.07016687,
                -0.6315018,
                0.28066748,
                0.42100123,
            ],
        ];
        assert_parity(&parity_updates(&ScaleByParameterBlockRms::new().with_minimum_scale(1e-3).unwrap()), &EXPECTED);
    }

    #[test]
    fn test_normalize_by_update_norm_new() {
        let normalize = NormalizeByUpdateNorm::new();
        assert_eq!((normalize.scale_factor(), normalize.epsilon()), (1.0, 1e-6));
        assert_eq!(NormalizeByUpdateNorm::default(), normalize);

        let normalize = normalize.with_scale_factor(2.0).unwrap().with_epsilon(0.0).unwrap();
        assert_eq!((normalize.scale_factor(), normalize.epsilon()), (2.0, 0.0));

        assert!(matches!(
            NormalizeByUpdateNorm::new().with_scale_factor(0.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`scale_factor` must be positive and finite but got `0`",
        ));
    }

    #[test]
    fn test_normalize_by_update_norm_update() {
        // The global norm of `([3], 4)` is `5`, so with `s = 2` and `ε = 0` the updates are divided by `2.5`.
        let normalize = NormalizeByUpdateNorm::new().with_scale_factor(2.0).unwrap().with_epsilon(0.0).unwrap();
        let gradients = (Array::vector(vec![3.0f32]).unwrap(), Array::scalar(4.0f64).unwrap());
        assert_eq!(
            normalize.update(gradients.clone(), (), &gradients, &UpdateArguments::new()),
            Ok(((Array::vector(vec![(3.0f64 / 2.5) as f32]).unwrap(), Array::scalar(4.0f64 / 2.5).unwrap()), ())),
        );
    }

    #[test]
    fn test_normalize_by_update_norm_update_zero_norm() {
        // The derivative of `g / (|g| + ε)` at zero is `1 / ε` for positive `ε`.
        let zero = Array::scalar(0f32).unwrap();
        let normalize = NormalizeByUpdateNorm::new();
        let (update, derivative) = differentiate_at(zero.clone())
            .value_and_gradient(|gradient| {
                Ok(normalize.update(gradient.clone(), (), &gradient, &UpdateArguments::new()).unwrap().0)
            })
            .unwrap();
        assert_eq!(update, zero);
        assert_eq!(derivative, Array::scalar(1e6f32).unwrap());

        let normalize = normalize.with_epsilon(0.0).unwrap();
        assert_eq!(normalize.update(zero.clone(), (), &zero, &UpdateArguments::new()).unwrap().0, zero);
    }

    #[test]
    fn test_normalize_by_update_norm_update_extreme_magnitudes() {
        // Squaring this gradient directly underflows to zero.
        let normalize = NormalizeByUpdateNorm::new().with_epsilon(0.0).unwrap();
        assert_eq!(vector_updates(&normalize, &[0.0], &[&[-1e-30]]), vec![vec![-1.0]]);

        // Both the sum of magnitudes and the norm overflow, but the direction is exactly representable.
        assert_eq!(vector_updates(&normalize, &[0.0; 4], &[&[f32::MAX; 4]]), vec![vec![0.5; 4]]);
    }

    #[test]
    fn test_normalize_by_update_norm_update_reference_values() {
        // Optax 9ecde04b: `optax.normalize_by_update_norm(scale_factor=0.5, eps=1e-6)`.
        const EXPECTED: [[f32; 9]; 4] = [
            [
                0.048794955,
                -0.09758991,
                0.14638487,
                0.19517982,
                -0.048794955,
                0.09758991,
                -0.14638487,
                0.24397478,
                -0.29276973,
            ],
            [
                -0.03409967,
                0.17049834,
                0.06819934,
                0.13639867,
                0.20459802,
                -0.27279735,
                0.06819934,
                -0.13639867,
                0.23869768,
            ],
            [
                0.19364893,
                -0.06454964,
                -0.12909928,
                -0.09682447,
                0.03227482,
                0.29047337,
                0.1613741,
                0.25819856,
                -0.06454964,
            ],
            [
                0.12699996,
                0.09524998,
                -0.22224994,
                0.06349998,
                -0.19049996,
                0.03174999,
                -0.2857499,
                0.12699996,
                0.19049996,
            ],
        ];
        let normalize = NormalizeByUpdateNorm::new().with_scale_factor(0.5).unwrap().with_epsilon(1e-6).unwrap();
        assert_parity(&parity_updates(&normalize), &EXPECTED);
    }

    #[test]
    fn test_centralize_update() {
        // The rows of the matrix have the means `1.5` and `4`, and the vector is returned unchanged.
        let gradients =
            (Array::matrix(2, 2, vec![1.0f32, 2.0, 3.0, 5.0]).unwrap(), Array::vector(vec![1.0f32, 3.0]).unwrap());
        assert_eq!(
            Centralize::new().update(gradients.clone(), (), &gradients, &UpdateArguments::new()),
            Ok(((Array::matrix(2, 2, vec![-0.5f32, 0.5, -1.0, 1.0]).unwrap(), gradients.1.clone()), ())),
        );
    }

    #[test]
    fn test_centralize_update_reference_values() {
        // Optax 9ecde04b: `optax.centralize()`.
        const EXPECTED: [[f32; 9]; 4] = [
            [0.1, -0.2, 0.3, 0.23333333, -0.26666668, 0.03333333, -0.16666666, 0.6333333, -0.46666667],
            [-0.05, 0.25, 0.1, 0.16666667, 0.26666668, -0.43333334, 0.016666666, -0.28333333, 0.26666665],
            [0.3, -0.1, -0.2, -0.26666665, -0.06666666, 0.3333333, 0.06666668, 0.21666668, -0.28333333],
            [0.2, 0.15, -0.35, 0.15, -0.25, 0.10000001, -0.46666667, 0.18333332, 0.28333333],
        ];
        assert_parity(&parity_updates(&Centralize::new()), &EXPECTED);
    }
}
