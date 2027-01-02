//! Rescale updates or center their elements without keeping running statistics. In a [`Chain`](crate::Chain),
//! apply normalization before the learning rate so the rate still controls the step size.
//!
//! Use [`global_norm`] to measure update size. [`NormalizeByUpdateNorm`] applies a common scale to all updates,
//! while [`ScaleByTrustRatio`] scales each update relative to its parameter norm. [`ScaleByParameterBlockNorm`] and
//! [`ScaleByParameterBlockRms`] also use parameter size but retain differences in update magnitudes. To remove the mean
//! within each row of a gradient matrix, use [`Centralize`].

use indexmap::IndexMap;

use ryft_core::{
    Add, And, ArrayType, Compare, DataType, Div, FillLike, Mul, ParameterError, Parameterized, ReductionKind, Select,
    Sqrt,
};

use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, UpdateContext, ValidationSource,
    map_validated_updates, statistic_type, statistic_type_for, validate_non_negative, validate_parameters,
    validate_real,
};

/// Scales each update relative to its parameter, as in the layer-wise adaptation of
/// [You et al. (2020)](https://arxiv.org/abs/1904.00962) used by [`Lamb`](crate::Lamb). With the defaults,
/// an update of norm `2` for a parameter of norm `5` grows by a factor of `2.5`.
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
    /// Creates a [`ScaleByTrustRatio`] that matches each non-zero update norm to its parameter norm. An update to a
    /// zero parameter passes through unchanged.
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
    #[inline]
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
    #[inline]
    pub fn with_trust_coefficient(mut self, trust_coefficient: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("trust_coefficient", trust_coefficient)?;
        self.trust_coefficient = trust_coefficient;
        Ok(self)
    }

    /// Adds `epsilon` to the clamped update norm in the denominator. A positive value reduces the amplification
    /// of small updates.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or non-finite.
    #[inline]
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
    pub(crate) fn scale_update<P: OptimizerValue>(&self, update: &P, parameter: &P) -> Result<P, OptimizerError> {
        let parameter = parameter.convert_to(update.r#type().data_type())?;
        let axes = update.all_axes();
        let (parameter_scale, parameter_norm) = scaled_norm(&parameter, &axes, ReductionKind::Sum, self.minimum_norm)?;
        let (update_scale, update_norm) = scaled_norm(update, &axes, ReductionKind::Sum, self.minimum_norm)?;

        // Keep both scales separate. Even when both norms overflow, their ratio can be close to one.
        let zero = parameter_norm.fill_like(0f64)?;
        let one = parameter_norm.fill_like(1f64)?;
        let zero_norm = parameter_norm.equal(&zero)?.or(&update_norm.equal(&zero)?)?;
        let (update_scale, denominator) = add_epsilon(update_scale, update_norm, self.epsilon)?;
        let (parameter_scale, coefficient) = split_coefficient(parameter_scale, self.trust_coefficient)?;
        let (divisor, multiplier) = split_scale(&update_scale, &parameter_scale)?;
        let ratio = Div::div(&parameter_norm, &zero_norm.select(&one, &denominator)?)?;
        let ratio = Mul::mul(&ratio, &coefficient)?;
        let multiplier = Mul::mul(&multiplier, &ratio)?;

        // Use one for both factors to pass a zero-norm pair through without an inactive division by zero.
        let direction = update.div(&zero_norm.select(&one, &divisor)?)?;
        Ok(Mul::mul(&direction, &zero_norm.select(&one, &multiplier)?)?)
    }

    /// Scales each validated update by its trust ratio.
    #[inline]
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        gradients: S,
    ) -> Result<S, OptimizerError> {
        map_validated_updates(parameters, gradients, |update, parameter| self.scale_update(update, parameter))
    }
}

impl Default for ScaleByTrustRatio {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByTrustRatio {
    type State<S: Parameterized<P>> = ();

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
    }

    #[inline]
    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;
        validate_parameters(&gradients, parameters)?;
        Ok((self.apply_to_validated(parameters, gradients)?, state))
    }
}

/// Multiplies each update by `max(‖θ‖, minimum_scale)`, where `‖θ‖` is the L2 norm of the corresponding parameter.
/// The default minimum of `1e-3` lets a zero parameter receive a non-zero update.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByParameterBlockNorm {
    /// Lower bound on the multiplier for each update.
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
    #[inline]
    pub fn with_minimum_scale(mut self, minimum_scale: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("minimum_scale", minimum_scale)?;
        self.minimum_scale = minimum_scale;
        Ok(self)
    }

    /// Returns the minimum multiplier for each update.
    #[inline]
    pub fn minimum_scale(&self) -> f64 {
        self.minimum_scale
    }
}

impl Default for ScaleByParameterBlockNorm {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByParameterBlockNorm {
    type State<S: Parameterized<P>> = ();

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;
        validate_parameters(&gradients, parameters)?;
        map_validated_updates(parameters, gradients, |update, parameter| {
            let parameter = parameter.convert_to(update.r#type().data_type())?;
            let (scale, norm) = scaled_norm(&parameter, &update.all_axes(), ReductionKind::Sum, self.minimum_scale)?;

            // Combine a scale below one with the normalized norm before either can round a small update to zero.
            // With a scale above one the combined norm may overflow, so multiply the update by the scale first.
            let one = scale.fill_like(1f64)?;
            let norm = Mul::mul(&scale.minimum(&one)?, &norm)?;
            Ok(Mul::mul(&Mul::mul(update, &scale.maximum(&one)?)?, &norm)?)
        })
        .map(|updates| (updates, state))
    }
}

/// Multiplies each update by `max(rms(θ), minimum_scale)`, where `rms(θ)` is the root-mean-square of the corresponding
/// parameter. The minimum defaults to `1e-3`. [`Adafactor`](crate::Adafactor) uses this multiplier to make its step
/// size relative to the typical magnitude of a parameter element.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByParameterBlockRms {
    /// Lower bound on the multiplier for each update.
    minimum_scale: f64,
}

impl ScaleByParameterBlockRms {
    /// Creates a [`ScaleByParameterBlockRms`] with a minimum multiplier of `1e-3`.
    #[inline]
    pub fn new() -> Self {
        Self { minimum_scale: 1e-3 }
    }

    /// Uses `minimum_scale` as the multiplier when the root-mean-square of a parameter falls below it.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `minimum_scale` is negative or non-finite.
    #[inline]
    pub fn with_minimum_scale(mut self, minimum_scale: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("minimum_scale", minimum_scale)?;
        self.minimum_scale = minimum_scale;
        Ok(self)
    }

    /// Returns the minimum multiplier for each update.
    #[inline]
    pub fn minimum_scale(&self) -> f64 {
        self.minimum_scale
    }

    /// Scales validated updates by the root-mean-square of each corresponding parameter.
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        gradients: S,
    ) -> Result<S, OptimizerError> {
        map_validated_updates(parameters, gradients, |update, parameter| {
            let parameter = parameter.convert_to(update.r#type().data_type())?;
            let (scale, norm) = scaled_norm(&parameter, &update.all_axes(), ReductionKind::Mean, self.minimum_scale)?;

            // The RMS does not exceed the scale, so the two factors can be combined before scaling the update.
            Ok(update.mul(&Mul::mul(&scale, &norm)?)?)
        })
    }
}

impl Default for ScaleByParameterBlockRms {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByParameterBlockRms {
    type State<S: Parameterized<P>> = ();

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
    }

    #[inline]
    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;
        validate_parameters(&gradients, parameters)?;
        Ok((self.apply_to_validated(parameters, gradients)?, state))
    }
}

/// Normalizes the update `g` using its global L2 norm `‖g‖`. The result is `s · g / (‖g‖ + ε)`, with scale factor
/// `s = 1` and stabilizing term `ε = 1e-6` by default.
///
/// With `ε = 0`, every non-zero update has norm `|s|`, even if the input norm was smaller. To shrink only large
/// updates, use [`ClipByGlobalNorm`](crate::ClipByGlobalNorm). Zero updates stay zero even when `ε = 0`, and empty
/// structures pass through unchanged.
///
/// The sum of squares accumulates in `f64` if any update uses `f64` and in `f32` otherwise. Each update keeps its
/// original data type.
#[derive(Clone, Debug, PartialEq)]
pub struct NormalizeByUpdateNorm {
    /// Multiplier `s` applied after normalization.
    scale_factor: f64,

    /// Term `ε` added to the global norm before division.
    epsilon: f64,
}

impl NormalizeByUpdateNorm {
    /// Creates a [`NormalizeByUpdateNorm`] that divides each update by the global norm plus `1e-6`.
    #[inline]
    pub fn new() -> Self {
        Self { scale_factor: 1.0, epsilon: 1e-6 }
    }

    /// Multiplies the normalized update by `scale_factor`. A negative factor reverses the direction for descent.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `scale_factor` is zero or non-finite.
    #[inline]
    pub fn with_scale_factor(mut self, scale_factor: f64) -> Result<Self, OptimizerError> {
        if scale_factor == 0.0 || !scale_factor.is_finite() {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!("`scale_factor` must be finite and non-zero but got `{scale_factor}`"),
            });
        }
        self.scale_factor = scale_factor;
        Ok(self)
    }

    /// Adds `epsilon` to the global norm before division. A positive value limits how much normalization can amplify a
    /// small update.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or non-finite.
    #[inline]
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
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for NormalizeByUpdateNorm {
    type State<S: Parameterized<P>> = ();

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;

        validate_parameters(&gradients, parameters)?;

        let Some((scale, norm)) = scaled_global_norm(&gradients, &[])? else {
            return Ok((gradients, state));
        };

        let statistic_type = norm.r#type().data_type();
        let epsilon = if statistic_type == DataType::F32 { f64::from(self.epsilon as f32) } else { self.epsilon };
        let minimum = if statistic_type == DataType::F32 { f64::from(f32::MIN_POSITIVE) } else { f64::MIN_POSITIVE };
        let at_zero = (epsilon < minimum).then(|| norm.equal(&norm.fill_like(0f64)?)).transpose()?;
        let (scale, mut denominator) = add_epsilon(scale, norm, epsilon)?;
        if let Some(at_zero) = &at_zero {
            denominator = at_zero.select(&denominator.fill_like(1f64)?, &denominator)?;
        }

        let (mut divisor, multiplier, mut extra) = normalization_factors(&scale, &denominator, self.scale_factor)?;
        if let Some(at_zero) = at_zero
            && epsilon > 0.0
        {
            // At zero, split a subnormal ε into a normal divisor and a multiplier. Two successive divisions can
            // become a single division by ε in the pullback, which fails on backends that flush subnormals to zero.
            divisor = at_zero.select(&divisor.fill_like(minimum)?, &divisor)?;
            let correction = at_zero.select(&multiplier.fill_like(minimum / epsilon)?, &multiplier.fill_like(1f64)?)?;
            extra = Some(match extra {
                Some(extra) => Mul::mul(&extra, &correction)?,
                None => correction,
            });
        }

        let updates = scale_normalized_updates(gradients, &divisor, &multiplier, extra.as_ref())?;
        Ok((updates, state))
    }
}

/// For each update of rank 2 or higher, subtracts the mean over all axes except the first. For a matrix, this centers
/// each row around zero. Scalars and vectors pass through unchanged. Place this transformation first to centralize the
/// gradients as in [Yong et al. (2020)](https://arxiv.org/abs/2004.01461).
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

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;
        validate_parameters(&gradients, parameters)?;
        map_validated_updates(parameters, gradients, |update, _| {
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

/// Computes the global L2 norm over all elements of the arrays in `values`. The result is a rank-0 `f64` array if any
/// input array uses `f64`, or a rank-0 `f32` array otherwise. An empty structure gives [`None`]. Empty arrays
/// contribute zero. At zero, differentiation uses a zero derivative.
///
/// Scaling before squaring avoids intermediate overflow, but the norm itself may still overflow. To clip large
/// gradients, use [`ClipByGlobalNorm`](crate::ClipByGlobalNorm), which keeps the scale separate.
///
/// # Errors
///
/// Returns [`OptimizerError::InvalidConfiguration`] for unsupported element types. Array operations can also fail.
pub fn global_norm<P: OptimizerValue, S: Parameterized<P>>(values: &S) -> Result<Option<P>, OptimizerError> {
    for (path, value) in values.named_parameters() {
        validate_real(format_args!("the input at `{path}`"), value, ValidationSource::Input)?;
    }
    let Some((scale, norm)) = scaled_global_norm(values, &[])? else { return Ok(None) };
    Ok(Some(Mul::mul(&scale, &norm)?))
}

/// Returns the squared global L2 norm as a rank-0 array, or [`None`] for an empty structure. The sum of squares
/// accumulates in `f64` if any array uses `f64` and in `f32` otherwise.
pub(crate) fn global_squared_norm<P: OptimizerValue, S: Parameterized<P>>(
    arrays: &S,
) -> Result<Option<P>, OptimizerError> {
    let count = arrays.parameter_count();
    if count == 0 {
        return Ok(None);
    }
    Ok(Some(sum_of_squares(&mut arrays.parameters(), count, statistic_type_for(arrays), None)?))
}

/// Returns a common scale and the L2 norm of the arrays after division by that scale, or [`None`] for an empty
/// structure. The factors are shared over `mesh_axes`. Keeping them separate lets callers normalize finite updates
/// even when their norm would overflow.
pub(super) fn scaled_global_norm<P: OptimizerValue, S: Parameterized<P>>(
    arrays: &S,
    mesh_axes: &[String],
) -> Result<Option<(P, P)>, OptimizerError> {
    let Some((scale, squared_norm)) = scaled_global_squared_norm(arrays, mesh_axes)? else { return Ok(None) };
    Ok(Some((scale, safe_sqrt(&squared_norm)?)))
}

/// Returns the scale and squared norm of the scaled arrays. Keeping the squared norm avoids a square root followed by
/// squaring for rules that use the squared norm directly.
pub(super) fn scaled_global_squared_norm<P: OptimizerValue, S: Parameterized<P>>(
    arrays: &S,
    mesh_axes: &[String],
) -> Result<Option<(P, P)>, OptimizerError> {
    let mut count = 0;
    let mut maximum: Option<P> = None;
    for array in arrays.parameters() {
        count += 1;
        let magnitude = array.stop_gradient()?.abs()?.reduce_max(&array.all_axes())?;
        let magnitude = magnitude.convert_to(statistic_type(array.r#type().data_type()))?;
        maximum = Some(match maximum {
            None => magnitude,
            Some(maximum) => maximum.maximum(&magnitude)?,
        });
    }

    let Some(mut maximum) = maximum else { return Ok(None) };
    for axis in mesh_axes {
        // Maxima can include replicas. Make the implicit parallel_vary of parallel_reduce explicit for an
        // invariant maximum so we can detect unchecked axes, where even partitioned inputs look replicated.
        if !varies_along(&maximum.r#type(), axis) {
            maximum = maximum.parallel_vary(axis)?;
            if !varies_along(&maximum.r#type(), axis) {
                return Err(OptimizerError::InvalidConfiguration {
                    message: format!("global norm requires manual variation checking on mesh axis `{axis}`"),
                });
            }
        }
        maximum = maximum.parallel_reduce(ReductionKind::Max, axis)?;
    }

    let scale = norm_scale(&maximum)?;
    let statistic_type = scale.r#type().data_type();
    if mesh_axes.is_empty() {
        let squared_norm = sum_of_squares(&mut arrays.parameters(), count, statistic_type, Some(&scale))?;
        return Ok(Some((scale, squared_norm)));
    }

    // Group before adding. Adding a replica to a varying scalar would make the sum vary, so a subsequent
    // collective would count that replica once per device. Arrays with the same partitions share collectives.
    let mut groups = IndexMap::<Vec<&str>, Vec<&P>>::new();
    for array in arrays.parameters() {
        let array_type = array.r#type();
        let axes = mesh_axes.iter().map(String::as_str).filter(|axis| varies_along(&array_type, axis)).collect();
        groups.entry(axes).or_default().push(array);
    }

    let mut total = None;
    for (axes, group) in groups {
        let count = group.len();
        let mut sum = sum_of_squares(&mut group.into_iter(), count, statistic_type, Some(&scale))?;
        for axis in axes {
            sum = sum.parallel_reduce(ReductionKind::Sum, axis)?;
        }
        total = Some(match total {
            None => sum,
            Some(previous) => Add::add(&previous, &sum)?,
        });
    }
    Ok(total.map(|sum| (scale, sum)))
}

/// Returns whether the local array can differ across devices along this manual mesh axis.
fn varies_along(array_type: &ArrayType, axis: &str) -> bool {
    array_type.sharding().is_some_and(|sharding| sharding.varying_manual_axes().contains(axis))
}

/// Sums the squares of the next `count` arrays, dividing each element by `scale` before squaring if present.
/// Pairwise addition keeps a large initial sum from absorbing many small contributions individually.
fn sum_of_squares<'t, P: 't + OptimizerValue>(
    arrays: &mut impl Iterator<Item = &'t P>,
    count: usize,
    statistic_type: DataType,
    scale: Option<&P>,
) -> Result<P, OptimizerError> {
    if count == 1 {
        let array = arrays.next().ok_or(ParameterError::MissingParameters { expected_count: 1, paths: None })?;
        let mut array = array.convert_to(statistic_type)?;
        if let Some(scale) = scale {
            array = Div::div(&array, scale)?;
        }
        return Ok(Mul::mul(&array, &array)?.reduce(&array.all_axes(), ReductionKind::Sum)?);
    }
    let left = sum_of_squares(arrays, count / 2, statistic_type, scale)?;
    let right = sum_of_squares(arrays, count - count / 2, statistic_type, scale)?;
    Ok(Add::add(&left, &right)?)
}

/// Returns `(scale, norm)` whose product is the L2 norm or root-mean-square over `axes`, floored at `minimum`.
/// Dividing each group by its largest magnitude before squaring keeps the largest square representable. Applying the
/// floor in these same units avoids reconstructing an overflowing norm just to compare it to the floor.
pub(super) fn scaled_norm<P: OptimizerValue>(
    value: &P,
    axes: &[usize],
    kind: ReductionKind,
    minimum: f64,
) -> Result<(P, P), OptimizerError> {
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
    let norm = safe_sqrt(&squared)?;

    // A floor that rounds to zero cannot be used as the divisor.
    if minimum == 0.0 || (scale.r#type().data_type() == DataType::F32 && minimum as f32 == 0.0) {
        return Ok((scale, norm));
    }

    let minimum = scale.fill_like(minimum)?;
    let floored = norm.less_than_or_equal(&Div::div(&minimum, &scale)?)?;

    Ok((floored.select(&minimum, &scale)?, floored.select(&norm.fill_like(1f64)?, &norm)?))
}

/// Adds `epsilon` to a norm represented as `scale · norm`. Use the larger scale so a tiny update cannot make
/// `epsilon / scale` overflow.
fn add_epsilon<P: OptimizerValue>(scale: P, norm: P, epsilon: f64) -> Result<(P, P), OptimizerError> {
    if epsilon == 0.0 {
        return Ok((scale, norm));
    }
    let epsilon = scale.fill_like(epsilon)?;
    let adjusted = scale.maximum(&epsilon)?;
    let norm = Mul::mul(&norm, &Div::div(&scale, &adjusted)?)?;
    let denominator = Add::add(&norm, &Div::div(&epsilon, &adjusted)?)?;
    Ok((adjusted, denominator))
}

/// Factors `scale · coefficient` for a parameter norm. When the factors lie on opposite sides of one, multiply them
/// before applying the normalized magnitude. Otherwise, a tiny coefficient can underflow or a large one can overflow
/// before the scale brings the product back into range. Keep two large factors separate and send the larger one to
/// [`split_scale`].
pub(super) fn split_coefficient<P: OptimizerValue>(scale: P, coefficient: f64) -> Result<(P, P), OptimizerError> {
    let factor = scale.fill_like(coefficient)?;
    if coefficient == 0.0 || coefficient == 1.0 {
        return Ok((scale, factor));
    }

    let one = scale.fill_like(1f64)?;
    if coefficient < 1.0 {
        let combine = scale.greater_than(&one)?;
        let scale = Mul::mul(&scale, &combine.select(&factor, &one)?)?;
        return Ok((scale, combine.select(&one, &factor)?));
    }

    let larger = scale.maximum(&factor)?;
    let smaller = scale.minimum(&factor)?;

    Ok((Mul::mul(&larger, &smaller.minimum(&one)?)?, smaller.maximum(&one)?))
}

/// Returns a divisor and multiplier for `(update / scale) · gain`. Cancel any common factor above one before dividing
/// so a small component survives when both factors are large. The common factor cancels algebraically, so it has no
/// derivative contribution.
pub(super) fn split_scale<P: OptimizerValue>(scale: &P, gain: &P) -> Result<(P, P), OptimizerError> {
    let common = scale.minimum(&gain.abs()?)?.maximum(&scale.fill_like(1f64)?)?.stop_gradient()?;
    Ok((scale.div(&common)?, gain.div(&common)?))
}

/// Factors `factor / (scale · norm)` into a divisor and one or two multipliers. Keep the scale separate to avoid
/// an overflowing norm and cancel large common factors before dividing small components.
pub(super) fn normalization_factors<P: OptimizerValue>(
    scale: &P,
    norm: &P,
    factor: f64,
) -> Result<(P, P, Option<P>), OptimizerError> {
    if factor.abs() > 1.0 {
        let (divisor, multiplier) = split_scale(scale, &Div::div(&norm.fill_like(factor)?, norm)?)?;
        Ok((divisor, multiplier, None))
    } else {
        let extra = (factor != 1.0).then(|| norm.fill_like(factor)).transpose()?;
        Ok((scale.clone(), Div::div(&norm.fill_like(1f64)?, norm)?, extra))
    }
}

/// Applies the factors from [`normalization_factors`] before rounding each update to its original data type.
pub(super) fn scale_normalized_updates<P: OptimizerValue, S: Parameterized<P>>(
    mut updates: S,
    divisor: &P,
    multiplier: &P,
    extra: Option<&P>,
) -> Result<S, OptimizerError> {
    let statistic_type = divisor.r#type().data_type();
    for update in updates.parameters_mut() {
        let data_type = update.r#type().data_type();
        let scaled = Div::div(&update.convert_to(statistic_type)?, divisor)?;
        let scaled = Mul::mul(&scaled, multiplier)?;
        let scaled = if let Some(extra) = extra { Mul::mul(&scaled, extra)? } else { scaled };
        *update = scaled.convert_to(data_type)?;
    }
    Ok(updates)
}

/// Returns `maximum` if it is positive and finite, or one otherwise. For finite, non-zero inputs, dividing by the
/// largest magnitude keeps all squares at most one and at least one square exactly one. The scale cancels out of the
/// result, so the callers stop gradients before computing the maximum.
fn norm_scale<P: FillLike + Compare + And + Select>(maximum: &P) -> Result<P, OptimizerError> {
    let positive = maximum.greater_than(&maximum.fill_like(0f64)?)?;
    let finite = maximum.less_than(&maximum.fill_like(f64::INFINITY)?)?;
    Ok(positive.and(&finite)?.select(maximum, &maximum.fill_like(1f64)?)?)
}

/// Returns the square root of `value` with a zero derivative at zero. Masking the input before taking the square root
/// keeps reverse mode from dividing by zero even when the incoming cotangent is zero.
pub(crate) fn safe_sqrt<P: FillLike + Sqrt + Compare + Select>(value: &P) -> Result<P, OptimizerError> {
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
    }

    #[test]
    fn test_scale_by_trust_ratio_with_minimum_norm() {
        assert_eq!(ScaleByTrustRatio::new().with_minimum_norm(1.0).unwrap().minimum_norm(), 1.0);
    }

    #[test]
    fn test_scale_by_trust_ratio_with_trust_coefficient() {
        assert_eq!(ScaleByTrustRatio::new().with_trust_coefficient(0.5).unwrap().trust_coefficient(), 0.5);
    }

    #[test]
    fn test_scale_by_trust_ratio_with_trust_coefficient_invalid() {
        assert!(matches!(
            ScaleByTrustRatio::new().with_trust_coefficient(-1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`trust_coefficient` must be finite and non-negative but got `-1`",
        ));
    }

    #[test]
    fn test_scale_by_trust_ratio_with_epsilon() {
        assert_eq!(ScaleByTrustRatio::new().with_epsilon(1e-3).unwrap().epsilon(), 1e-3);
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
    fn test_scale_by_trust_ratio_update_extreme_magnitudes() {
        let trust_ratio = ScaleByTrustRatio::new();
        let largest = [f32::MAX; 4];
        assert_eq!(vector_updates(&trust_ratio, &[1.0; 4], &[&largest]), vec![[1.0; 4]]);
        assert_eq!(vector_updates(&trust_ratio, &largest, &[&largest]), vec![largest]);

        // Multiplying the scaled norm of two by the coefficient before including the parameter scale would overflow.
        let amplified = trust_ratio.clone().with_trust_coefficient(f64::from(f32::MAX)).unwrap();
        let expected = (2.0 * f64::from(1e-30f32) * f64::from(f32::MAX)) as f32;
        assert_eq!(vector_updates(&amplified, &[1e-30; 4], &[&[1e9, 0.0, 0.0, 0.0]]), vec![[expected, 0.0, 0.0, 0.0]]);

        // Multiplying the half-sized direction by the smallest positive `f32` first would round it to zero.
        let attenuated = trust_ratio.clone().with_trust_coefficient(2f64.powi(-149)).unwrap();
        let scale = 2f32.powi(100);
        assert_eq!(vector_updates(&attenuated, &[scale, 0.0, 0.0, 0.0], &[&[scale; 4]]), vec![[2f32.powi(-50); 4]]);

        // The scalar direction is locally constant. Squaring the unscaled norm in reverse mode would underflow.
        let (update, derivative) = differentiate_at(Array::scalar(1e-30f32).unwrap())
            .value_and_gradient(|gradient| {
                let parameter = gradient.fill_like(1f32)?;
                Ok(trust_ratio.update(&parameter, gradient, ()).unwrap().0)
            })
            .unwrap();
        assert_eq!(update, Array::scalar(1f32).unwrap());
        assert_eq!(derivative, Array::scalar(0f32).unwrap());
    }

    #[test]
    fn test_scale_by_trust_ratio_update_reference_values() {
        const TRUST_RATIO: [[f32; 9]; 4] = [
            [0.6123724, -1.2247448, 1.8371173, 1.1952286, -0.29880714, 0.5976143, -0.8964215, 1.4940357, -1.792843],
            [-0.83487195, 4.17436, 1.6697439, 1.4591105, 2.1886659, -2.918221, 0.72955525, -1.4591105, 2.5534432],
            [4.689134, -1.5630447, -3.1260893, -1.189078, 0.39635932, 3.5672338, 1.9817966, 3.1708746, -0.79271865],
            [2.5673616, 1.9255213, -4.4928827, 0.8867108, -2.6601326, 0.4433554, -3.9901986, 1.7734216, 2.6601326],
        ];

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
    fn test_scale_by_parameter_block_norm_update_extreme_magnitudes() {
        // The norm overflows, but the update times the norm fits.
        let scale = ScaleByParameterBlockNorm::new();
        assert_eq!(vector_updates(&scale, &[f32::MAX; 4], &[&[0.5; 4]]), vec![[f32::MAX; 4]]);

        // Multiplying by the scale `0.5` first would round the smallest subnormal to zero.
        let subnormal = f32::from_bits(1);
        assert_eq!(vector_updates(&scale, &[0.5; 4], &[&[subnormal; 4]]), vec![[subnormal; 4]]);
    }

    #[test]
    fn test_scale_by_parameter_block_norm_update_reference_values() {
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

        assert_parity(&parity_updates(&ScaleByParameterBlockNorm::new()), &EXPECTED);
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

        assert_parity(&parity_updates(&ScaleByParameterBlockRms::new()), &EXPECTED);
    }

    #[test]
    fn test_normalize_by_update_norm_new() {
        let normalize = NormalizeByUpdateNorm::new();
        assert_eq!((normalize.scale_factor(), normalize.epsilon()), (1.0, 1e-6));
        assert_eq!(NormalizeByUpdateNorm::default(), normalize);
    }

    #[test]
    fn test_normalize_by_update_norm_with_scale_factor() {
        assert_eq!(NormalizeByUpdateNorm::new().with_scale_factor(2.0).unwrap().scale_factor(), 2.0);
    }

    #[test]
    fn test_normalize_by_update_norm_with_scale_factor_invalid() {
        assert!(matches!(
            NormalizeByUpdateNorm::new().with_scale_factor(0.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`scale_factor` must be finite and non-zero but got `0`",
        ));
    }

    #[test]
    fn test_normalize_by_update_norm_with_epsilon() {
        assert_eq!(NormalizeByUpdateNorm::new().with_epsilon(0.0).unwrap().epsilon(), 0.0);
    }

    #[test]
    fn test_normalize_by_update_norm_update() {
        // The global norm of `([3], 4)` is `5`, so with `s = 2` and `ε = 0` the updates are divided by `2.5`.
        let normalize = NormalizeByUpdateNorm::new().with_scale_factor(2.0).unwrap().with_epsilon(0.0).unwrap();
        let gradients = (Array::vector(vec![3.0f32]).unwrap(), Array::scalar(4.0f64).unwrap());
        assert_eq!(
            normalize.update(&gradients, gradients.clone(), ()),
            Ok(((Array::vector(vec![(3.0f64 / 2.5) as f32]).unwrap(), Array::scalar(4.0f64 / 2.5).unwrap()), ())),
        );

        let empty = vec![Vec::<Array>::new()];
        assert_eq!(normalize.update(&empty, empty.clone(), ()), Ok((empty, ())));

        // A negative scale supplies the descent sign without a separate scaling transformation.
        let descent = normalize.with_scale_factor(-2.0).unwrap();
        assert_eq!(vector_updates(&descent, &[0.0], &[&[4.0]]), vec![vec![-2.0]]);
    }

    #[test]
    fn test_normalize_by_update_norm_update_zero_norm() {
        // The derivative of `g / (|g| + ε)` at zero is `1 / ε` for positive `ε`.
        let zero = Array::scalar(0f32).unwrap();
        // The reciprocal of the subnormal 2⁻¹²⁷ still fits in `f32`.
        for (epsilon, expected) in [(1e-6, 1e6f32), (2f64.powi(-127), 2f32.powi(127))] {
            let normalize = NormalizeByUpdateNorm::new().with_epsilon(epsilon).unwrap();
            let (update, derivative) = differentiate_at(zero.clone())
                .value_and_gradient(|gradient| Ok(normalize.update(&gradient, gradient.clone(), ()).unwrap().0))
                .unwrap();
            assert_eq!(update, zero);
            assert_eq!(derivative, Array::scalar(expected).unwrap());
        }

        let normalize = NormalizeByUpdateNorm::new().with_epsilon(0.0).unwrap();
        assert_eq!(normalize.update(&zero, zero.clone(), ()), Ok((zero, ())));
    }

    #[test]
    fn test_normalize_by_update_norm_update_zero_norm_tiny_epsilon() {
        let zero = Array::scalar(0f32).unwrap();
        let normalize = NormalizeByUpdateNorm::new().with_epsilon(1e-39).unwrap();
        assert_eq!(normalize.update(&zero, zero.clone(), ()), Ok((zero.clone(), ())));

        assert_eq!(vector_updates(&normalize, &[0.0], &[&[-2.0]]), vec![vec![-1.0]]);

        // The offset rounds to zero in single precision.
        let normalize = normalize.with_epsilon(1e-100).unwrap();
        assert_eq!(normalize.update(&zero, zero.clone(), ()), Ok((zero, ())));

        let zero = Array::scalar(0f64).unwrap();
        let normalize = normalize.with_epsilon(1e-310).unwrap();
        assert_eq!(normalize.update(&zero, zero.clone(), ()), Ok((zero, ())));
    }

    #[test]
    fn test_normalize_by_update_norm_update_extreme_magnitudes() {
        // Squaring this gradient directly underflows to zero.
        let normalize = NormalizeByUpdateNorm::new().with_epsilon(0.0).unwrap();
        assert_eq!(vector_updates(&normalize, &[0.0], &[&[-1e-30]]), vec![vec![-1.0]]);

        // The norm overflows, but the direction is exactly representable.
        assert_eq!(vector_updates(&normalize, &[0.0; 4], &[&[f32::MAX; 4]]), vec![vec![0.5; 4]]);

        // The output norm is half the input norm. Dividing by the norm first would erase the last component.
        let normalize = normalize.with_scale_factor(2f64.powi(61)).unwrap();
        let mut gradient = [2f32.powi(60); 17];
        gradient[16] = 2f32.powi(-91);
        assert_eq!(vector_updates(&normalize, &[0.0; 17], &[&gradient]), vec![gradient.map(|value| value * 0.5)]);

        // A tiny input can also need amplification. The common scale must never shrink the divisor below this input.
        assert_eq!(vector_updates(&normalize, &[0.0], &[&[1e-30]]), vec![vec![2f32.powi(61)]]);
    }

    #[test]
    fn test_normalize_by_update_norm_update_reference_values() {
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

        let normalize = NormalizeByUpdateNorm::new().with_scale_factor(0.5).unwrap();
        assert_parity(&parity_updates(&normalize), &EXPECTED);
    }

    #[test]
    fn test_centralize_update() {
        // Subtract the row means `1.5` and `4` independently and leave the vector unchanged.
        let gradients =
            (Array::matrix(2, 2, vec![1.0f32, 2.0, 3.0, 5.0]).unwrap(), Array::vector(vec![1.0f32, 3.0]).unwrap());
        assert_eq!(
            Centralize::new().update(&gradients, gradients.clone(), ()),
            Ok(((Array::matrix(2, 2, vec![-0.5f32, 0.5, -1.0, 1.0]).unwrap(), gradients.1.clone()), ())),
        );
    }

    #[test]
    fn test_centralize_update_reference_values() {
        const EXPECTED: [[f32; 9]; 4] = [
            [0.1, -0.2, 0.3, 0.23333333, -0.26666668, 0.03333333, -0.16666666, 0.6333333, -0.46666667],
            [-0.05, 0.25, 0.1, 0.16666667, 0.26666668, -0.43333334, 0.016666666, -0.28333333, 0.26666665],
            [0.3, -0.1, -0.2, -0.26666665, -0.06666666, 0.3333333, 0.06666668, 0.21666668, -0.28333333],
            [0.2, 0.15, -0.35, 0.15, -0.25, 0.10000001, -0.46666667, 0.18333332, 0.28333333],
        ];

        assert_parity(&parity_updates(&Centralize::new()), &EXPECTED);
    }

    #[test]
    fn test_global_norm() {
        let values = (Array::scalar(3f32).unwrap(), Array::vector(vec![0f64, 4.0]).unwrap());
        assert_eq!(global_norm(&values), Ok(Some(Array::scalar(5f64).unwrap())));
        assert_eq!(global_norm(&Vec::<Array>::new()), Ok(None));
        assert_eq!(global_norm(&Array::vector(Vec::<f32>::new()).unwrap()), Ok(Some(Array::scalar(0f32).unwrap())));

        let value = Array::scalar(1i32).unwrap();
        assert!(matches!(
            global_norm(&value),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected the input at `$` to be a signed floating-point array but got `i32[]`",
        ));
    }

    #[test]
    fn test_global_norm_small_contributions() {
        // Each small value contributes half an ulp at one to the sum of squares.
        let mut values = vec![Array::scalar(1f32 / 4096.0).unwrap(); 257];
        values[0] = Array::scalar(1f32).unwrap();
        let norm = global_norm(&values).unwrap().unwrap().elements::<f32>().unwrap()[0];
        let expected = (1.0 + 256.0 / 4096f64.powi(2)).sqrt();
        assert!((f64::from(norm) - expected).abs() < 1e-6);
    }

    #[test]
    fn test_global_norm_zero_derivative() {
        let zero = Array::scalar(0f32).unwrap();
        let (norm, derivative) = differentiate_at(zero.clone())
            .value_and_gradient(|value| Ok(global_norm(&value).unwrap().unwrap()))
            .unwrap();
        assert_eq!((norm, derivative), (zero.clone(), zero));
    }
}
