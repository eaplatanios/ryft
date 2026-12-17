//! Rescale updates or center their elements without keeping running statistics. In a [`Chain`](crate::Chain), apply
//! normalization before the learning rate so the rate still controls the step size.
//!
//! Use [`NormalizeByUpdateNorm`] for one scale across the whole update, or [`ScaleByTrustRatio`] to match each leaf to
//! the size of its parameter. [`ScaleByParameterBlockNorm`] and [`ScaleByParameterBlockRms`] also use the parameter
//! size but retain differences in the magnitudes of incoming updates. To remove the mean within each row of a gradient
//! matrix, use [`Centralize`].

use ryft_core::{Add, DataType, Div, Mul, Parameterized, ReductionKind};

use crate::{
    Optimizer, OptimizerError, OptimizerValue, UpdateArguments, all_axes, convert_to, statistic_data_type,
    validate_non_negative, validate_parameters, validate_positive,
};

// TODO(eaplatanios): Review this module.

/// Scales each update leaf relative to its parameter, as in the layer-wise adaptation of [You et al.
/// (2020)](https://arxiv.org/abs/1904.00962) used by [`Lamb`](crate::Lamb). With the defaults, an update of norm `2`
/// for a parameter of norm `5` grows by a factor of `2.5`.
///
/// For an update `u` and parameter `θ`, first clamp both L2 norms `‖u‖` and `‖θ‖` from below at the minimum norm. If
/// either clamped norm is zero, `u` passes through unchanged. Otherwise the result is `u · c · ‖θ‖ / (‖u‖ + ε)`, where
/// `c` is the trust coefficient and `ε` stabilizes the denominator. The minimum norm and `ε` default to `0`, and `c`
/// defaults to `1`.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByTrustRatio {
    /// Lower bound on both norms in the trust ratio.
    minimum_norm: f64,

    /// Coefficient `c` that multiplies the ratio of the two norms.
    trust_coefficient: f64,

    /// Term `ε` added to the update norm in the denominator.
    epsilon: f64,
}

impl ScaleByTrustRatio {
    /// Creates a [`ScaleByTrustRatio`] that matches each nonzero update norm to its parameter norm. An update to a zero
    /// parameter passes through unchanged.
    #[inline]
    pub fn new() -> Self {
        Self { minimum_norm: 0.0, trust_coefficient: 1.0, epsilon: 0.0 }
    }

    /// Treats both parameter and update norms below `minimum_norm` as `minimum_norm`. A positive minimum lets the ratio
    /// scale updates even when a parameter is zero.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `minimum_norm` is negative or non-finite.
    pub fn with_minimum_norm(mut self, minimum_norm: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("minimum_norm", minimum_norm)?;
        self.minimum_norm = minimum_norm;
        Ok(self)
    }

    /// Multiplies the ratio of parameter norm to update norm by `trust_coefficient`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `trust_coefficient` is negative or non-finite.
    pub fn with_trust_coefficient(mut self, trust_coefficient: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("trust_coefficient", trust_coefficient)?;
        self.trust_coefficient = trust_coefficient;
        Ok(self)
    }

    /// Adds `epsilon` to the clamped update norm in the denominator. A positive value reduces the amplification of
    /// small updates.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or non-finite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("epsilon", epsilon)?;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Returns the lower bound on the parameter and update norms.
    #[inline]
    pub fn minimum_norm(&self) -> f64 {
        self.minimum_norm
    }

    /// Returns the multiplier applied to the ratio of the two norms.
    #[inline]
    pub fn trust_coefficient(&self) -> f64 {
        self.trust_coefficient
    }

    /// Returns the term added to the update norm in the denominator.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Applies the trust ratio for `parameter` in the data type used to accumulate statistics for `update`.
    pub(crate) fn scale_leaf<P: OptimizerValue>(&self, update: &P, parameter: &P) -> Result<P, OptimizerError> {
        let parameter = convert_to(parameter, update.r#type().data_type())?;
        let parameter_norm = clamped_norm(&parameter, ReductionKind::Sum, self.minimum_norm)?;
        let update_norm = clamped_norm(update, ReductionKind::Sum, self.minimum_norm)?;

        // Normalize before multiplying because the ratio itself can overflow. When either norm vanishes, use one for
        // both factors so the update passes through and the division stays finite in reverse mode.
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

/// Multiplies each update leaf by `max(‖θ‖, minimum_scale)`, where `‖θ‖` is the L2 norm of the corresponding parameter.
/// The default minimum of `1e-3` lets a zero parameter receive a nonzero update.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByParameterBlockNorm {
    /// Lower bound on the multiplier for each leaf.
    minimum_scale: f64,
}

impl ScaleByParameterBlockNorm {
    /// Creates a [`ScaleByParameterBlockNorm`] with a minimum multiplier of `1e-3`.
    #[inline]
    pub fn new() -> Self {
        Self { minimum_scale: 1e-3 }
    }

    /// Uses `minimum_scale` as the multiplier when the parameter norm falls below it.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `minimum_scale` is negative or non-finite.
    pub fn with_minimum_scale(mut self, minimum_scale: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("minimum_scale", minimum_scale)?;
        self.minimum_scale = minimum_scale;
        Ok(self)
    }

    /// Returns the minimum multiplier for each update leaf.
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

/// Multiplies each update leaf by `max(rms(θ), minimum_scale)`, where `rms(θ)` is the root mean square of the
/// corresponding parameter. The minimum defaults to `1e-3`. [`Adafactor`](crate::Adafactor) uses this multiplier to
/// make its step size relative to the typical magnitude of a parameter element.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByParameterBlockRms {
    /// Lower bound on the multiplier for each leaf.
    minimum_scale: f64,
}

impl ScaleByParameterBlockRms {
    /// Creates a [`ScaleByParameterBlockRms`] with a minimum multiplier of `1e-3`.
    #[inline]
    pub fn new() -> Self {
        Self { minimum_scale: 1e-3 }
    }

    /// Uses `minimum_scale` as the multiplier when the root mean square of a parameter falls below it.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `minimum_scale` is negative or non-finite.
    pub fn with_minimum_scale(mut self, minimum_scale: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("minimum_scale", minimum_scale)?;
        self.minimum_scale = minimum_scale;
        Ok(self)
    }

    /// Returns the minimum multiplier for each update leaf.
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

/// Divides all leaves by a common denominator based on the global L2 norm `‖g‖` of the update `g`. The result is `g /
/// ((‖g‖ + ε) / s)`, with scale factor `s = 1` and stabilizing term `ε = 1e-6` by default.
///
/// With `ε = 0`, every nonzero update has norm `s`, even if the input norm was smaller. To shrink only large updates,
/// use [`ClipByGlobalNorm`](crate::ClipByGlobalNorm). Zero updates stay zero even when `ε = 0`, and structures without
/// leaves pass through unchanged.
///
/// The sum of squares accumulates in `f64` if any update leaf uses `f64` and in `f32` otherwise. Each output leaf keeps
/// its original data type.
#[derive(Clone, Debug, PartialEq)]
pub struct NormalizeByUpdateNorm {
    /// Multiplier `s` applied after normalization.
    scale_factor: f64,

    /// Term `ε` added to the global norm before division.
    epsilon: f64,
}

impl NormalizeByUpdateNorm {
    /// Creates a [`NormalizeByUpdateNorm`] that divides each leaf by the global norm plus `1e-6`.
    #[inline]
    pub fn new() -> Self {
        Self { scale_factor: 1.0, epsilon: 1e-6 }
    }

    /// Multiplies the normalized update by `scale_factor`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `scale_factor` is nonpositive or non-finite.
    pub fn with_scale_factor(mut self, scale_factor: f64) -> Result<Self, OptimizerError> {
        validate_positive("scale_factor", scale_factor)?;
        self.scale_factor = scale_factor;
        Ok(self)
    }

    /// Adds `epsilon` to the global norm before division. A positive value limits how much normalization can amplify a
    /// small update.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or non-finite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("epsilon", epsilon)?;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Returns the multiplier applied after normalization.
    #[inline]
    pub fn scale_factor(&self) -> f64 {
        self.scale_factor
    }

    /// Returns the term added to the global norm before division.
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

        // Keep the numerator and denominator in the same units. Multiplying by the reciprocal prevents XLA from
        // combining two successive divisions into one division by the potentially overflowing norm.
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

/// Subtracts the mean over all axes except the first from each update leaf of rank-2 or higher. For a matrix, this
/// centers each row around zero. Scalars and vectors pass through unchanged.
///
/// Place this transformation first to centralize the gradients as in [Yong et al.
/// (2020)](https://arxiv.org/abs/2004.01461).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Centralize;

impl Centralize {
    /// Creates a [`Centralize`] transformation with no state or tunable parameters.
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

/// Checks that corresponding leaves are real floating-point arrays with matching paths and shapes, then calls
/// `function` on each pair. The update uses `f64` for `f64` inputs and `f32` otherwise. The helper converts each result
/// back to the original update type. Only transformations that use the parameter need to convert it.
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

/// Returns the squared global L2 norm as a rank-0 array, or [`None`] for an empty slice. The sum of squares accumulates
/// in `f64` if any leaf uses `f64` and in `f32` otherwise.
pub(crate) fn global_squared_norm<P: OptimizerValue>(leaves: &[P]) -> Result<Option<P>, OptimizerError> {
    sum_of_squares(leaves, None)
}

/// Returns a common scale and the L2 norm of the leaves after division by that scale, or [`None`] for an empty slice.
/// Keeping the factors separate lets callers normalize finite updates even when their norm would overflow.
pub(super) fn scaled_global_norm<P: OptimizerValue>(leaves: &[P]) -> Result<Option<(P, P)>, OptimizerError> {
    let mut maximum: Option<P> = None;
    for leaf in leaves {
        let magnitude = leaf.stop_gradient()?.abs()?.reduce_max(&all_axes(leaf))?;
        let magnitude = convert_to(&magnitude, statistic_data_type(leaf.r#type().data_type()))?;
        maximum = Some(match maximum {
            None => magnitude,
            Some(maximum) => maximum.max(&magnitude)?,
        });
    }
    let Some(maximum) = maximum else { return Ok(None) };

    let scale = norm_scale(&maximum)?;
    let squared_norm = sum_of_squares(leaves, Some(&scale))?.unwrap();
    Ok(Some((scale, safe_sqrt(&squared_norm)?)))
}

/// Sums the squares of all elements across leaves, or returns [`None`] for an empty slice. If `scale` is present,
/// divide each element by it before squaring.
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

/// Returns the L2 norm or root mean square of the entire leaf, with `minimum` as a lower bound.
fn clamped_norm<P: OptimizerValue>(value: &P, kind: ReductionKind, minimum: f64) -> Result<P, OptimizerError> {
    let norm = reduced_norm(value, &all_axes(value), kind)?;
    if minimum == 0.0 {
        return Ok(norm);
    }
    let minimum = norm.fill_like(minimum)?;
    Ok(norm.less_than_or_equal(&minimum)?.select(&minimum, &norm)?)
}

/// Reduces `axes` to an L2 norm for [`ReductionKind::Sum`] or a root mean square for [`ReductionKind::Mean`]. Dividing
/// each group by its largest finite, nonzero magnitude before squaring keeps the largest square representable.
pub(super) fn reduced_norm<P: OptimizerValue>(
    value: &P,
    axes: &[usize],
    kind: ReductionKind,
) -> Result<P, OptimizerError> {
    let maximum = value.stop_gradient()?.abs()?.reduce_max(axes)?;
    let scale = norm_scale(&maximum)?;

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

/// Returns `maximum` if it is positive and finite, or one otherwise. For finite, nonzero inputs, dividing by the
/// largest magnitude keeps all squares at most one and at least one square exactly one. The scale cancels out of the
/// result, so the callers stop gradients before computing the maximum.
fn norm_scale<P: OptimizerValue>(maximum: &P) -> Result<P, OptimizerError> {
    let positive = maximum.greater_than(&maximum.fill_like(0f64)?)?;
    let finite = maximum.less_than(&maximum.fill_like(f64::INFINITY)?)?;
    Ok(positive.and(&finite)?.select(maximum, &maximum.fill_like(1f64)?)?)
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

    use crate::macros::check_optimizer_builders;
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
    }

    check_optimizer_builders! {
        let trust_ratio = ScaleByTrustRatio::new();
        test_scale_by_trust_ratio_with_minimum_norm =>
            assert_eq!(trust_ratio.with_minimum_norm(1.0).unwrap().minimum_norm(), 1.0);
        test_scale_by_trust_ratio_with_trust_coefficient =>
            assert_eq!(trust_ratio.with_trust_coefficient(0.5).unwrap().trust_coefficient(), 0.5);
        test_scale_by_trust_ratio_with_trust_coefficient_invalid => assert!(matches!(
            trust_ratio.with_trust_coefficient(-1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`trust_coefficient` must be finite and non-negative but got `-1`",
        ));
        test_scale_by_trust_ratio_with_epsilon => assert_eq!(trust_ratio.with_epsilon(1e-3).unwrap().epsilon(), 1e-3);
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
    }

    #[test]
    fn test_scale_by_parameter_block_norm_with_minimum_scale() {
        assert_eq!(ScaleByParameterBlockNorm::new().with_minimum_scale(0.5).unwrap().minimum_scale(), 0.5);
        assert!(matches!(
            ScaleByParameterBlockNorm::new().with_minimum_scale(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`minimum_scale` must be finite and non-negative but got `NaN`",
        ));
    }

    #[test]
    fn test_scale_by_parameter_block_norm_update() {
        // The parameter `[3, 4]` has norm `5`. A zero parameter uses the minimum scale of `1e-3`.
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
    }

    #[test]
    fn test_scale_by_parameter_block_rms_with_minimum_scale() {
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
    }

    check_optimizer_builders! {
        let normalize = NormalizeByUpdateNorm::new();
        test_normalize_by_update_norm_with_scale_factor =>
            assert_eq!(normalize.with_scale_factor(2.0).unwrap().scale_factor(), 2.0);
        test_normalize_by_update_norm_with_scale_factor_invalid => assert!(matches!(
            normalize.with_scale_factor(0.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`scale_factor` must be positive and finite but got `0`",
        ));
        test_normalize_by_update_norm_with_epsilon => assert_eq!(normalize.with_epsilon(0.0).unwrap().epsilon(), 0.0);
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

        let empty = vec![Vec::<Array>::new()];
        assert_eq!(normalize.update(empty.clone(), (), &empty, &UpdateArguments::new()), Ok((empty, ())));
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
        assert_eq!(normalize.update(zero.clone(), (), &zero, &UpdateArguments::new()), Ok((zero, ())));
    }

    #[test]
    fn test_normalize_by_update_norm_update_extreme_magnitudes() {
        // Squaring this gradient directly underflows to zero.
        let normalize = NormalizeByUpdateNorm::new().with_epsilon(0.0).unwrap();
        assert_eq!(vector_updates(&normalize, &[0.0], &[&[-1e-30]]), vec![vec![-1.0]]);

        // The norm overflows, but the direction is exactly representable.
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
    fn test_centralize_new() {
        assert_eq!(Centralize::new(), Centralize);
    }

    #[test]
    fn test_centralize_update() {
        // Subtract the row means `1.5` and `4` independently and leave the vector unchanged.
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
