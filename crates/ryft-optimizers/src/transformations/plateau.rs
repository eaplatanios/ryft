//! Reduce the size of updates when a scalar objective stops improving.
//!
//! Place [`ReduceOnPlateau`] after an optimizer with [`Chain`](crate::Chain). Supply one objective value per call
//! through [`UpdateArguments::with_value`]. The transformation can average several values before checking for
//! improvement while still returning an update on every call.

use ryft_core::{Mul, Not, Parameter, Parameterized, Sub};

use crate::{
    Optimizer, OptimizerError, OptimizerValue, UpdateArguments, ValidationSource, convert_to, increment_count,
    initial_count, running_mean, statistic_data_type, statistic_type_for, validate_count, validate_parameters,
    validate_scalar,
};

// TODO(eaplatanios): Review this module.

/// State of [`ReduceOnPlateau`] between calls. It records the current scale, the best qualifying mean, and progress
/// through the current group of values, plateau, and cooldown.
///
/// All fields are rank-0 arrays. Counters use `i32`. The scale and objective statistics use `f64` when any parameter
/// uses `f64` and `f32` otherwise. Restored states retain the precision of their stored statistics.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ryft_macros::Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct ReduceOnPlateauState<P: Parameter> {
    /// Multiplier applied to all incoming updates, initially `1`.
    scale: P,

    /// Last mean that met the improvement threshold, initially positive infinity.
    best_value: P,

    /// Number of consecutive groups without improvement since the last reset.
    plateau_count: P,

    /// Number of complete groups still to exclude from the plateau count.
    cooldown_count: P,

    /// Number of values already included in the current group.
    count: P,

    /// Running mean for the current group, or zero between groups.
    average_value: P,
}

impl<P: Parameter> ReduceOnPlateauState<P> {
    /// Returns the current multiplier for all updates. It starts at `1` and decreases on a plateau.
    #[inline]
    pub fn scale(&self) -> &P {
        &self.scale
    }

    /// Returns the last mean that cleared the improvement threshold, or positive infinity until the first finite mean.
    #[inline]
    pub fn best_value(&self) -> &P {
        &self.best_value
    }

    /// Returns the number of consecutive groups without improvement. This resets on improvement or reduction and stays
    /// at zero during cooldown.
    #[inline]
    pub fn plateau_count(&self) -> &P {
        &self.plateau_count
    }

    /// Returns the number of groups remaining in the cooldown. A value of zero allows the next group to count toward a
    /// plateau.
    #[inline]
    pub fn cooldown_count(&self) -> &P {
        &self.cooldown_count
    }

    /// Returns the number of values in the unfinished group. Completing a group resets this count to zero.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the running mean of the unfinished group, or zero if [`Self::count`] is zero.
    #[inline]
    pub fn average_value(&self) -> &P {
        &self.average_value
    }
}

/// Scales incoming updates by a common factor that decreases when a scalar objective stops improving. Use
/// [`Chain`](crate::Chain) to put this transformation after an optimizer. On each call, supply the rank-0
/// floating-point value to minimize in [`UpdateArguments`].
///
/// The transformation averages consecutive, nonoverlapping groups of `A` values. Only a complete group can change the
/// scale. A reduction applies immediately to the update that completes the group. For example, with `A = 2` and
/// patience `K = 1`, the values `[4, 2, 3, 5]` give means `3` and `4`. The fourth update is the first to use the
/// reduced scale.
///
/// # Detecting a Plateau
///
/// Let `v̄ₖ` be the mean of group `k`, `bₖ` the best qualifying mean, and `pₖ` the count of consecutive groups without
/// improvement. The first finite mean replaces the initial `b₀ = +∞`. Thereafter a finite mean must satisfy the strict
/// inequality below. The relative tolerance `δ` uses the magnitude of the previous best, so an unchanged negative value
/// counts toward a plateau. A non-finite mean counts as a failure to improve, even before the first finite mean.
///
/// ```text
/// v̄ₖ = mean of the A objective values in group k
/// improvement requires v̄ₖ < bₖ₋₁ − δ · |bₖ₋₁| − ε     once bₖ₋₁ is finite
/// bₖ = v̄ₖ                    on improvement
/// bₖ = bₖ₋₁                  otherwise
/// p  = 0                     on improvement or during cooldown
/// p  = pₖ₋₁ + 1              otherwise
/// σₖ = max(ρ · σₖ₋₁, σₘᵢₙ)   if p ≥ K
/// σₖ = σₖ₋₁                  otherwise
/// pₖ = 0                     if p ≥ K
/// pₖ = p                     otherwise
/// ```
///
/// The scale starts at `σ₀ = 1`. Reaching patience `K` multiplies it by `ρ`, subject to the floor `σₘᵢₙ`, and starts a
/// cooldown of `C` groups. During cooldown, improvements still update the best mean. Counting resumes with the first
/// group after cooldown.
///
/// Each call returns `σₖ · gₜ`, where `gₜ` is the incoming update and `k` counts groups completed through this call.
/// Each leaf keeps its incoming data type. Array operations compute and select the outcomes so the decisions can run
/// inside a compiled training step.
///
/// The defaults are `ρ = 0.1`, `K = 10`, relative tolerance `δ = 1e-4`, absolute tolerance `ε = 0`, `C = 0`, `A = 1`,
/// and `σₘᵢₙ = 0`.
#[derive(Clone, Debug, PartialEq)]
pub struct ReduceOnPlateau {
    /// Multiplier for the current scale when patience runs out.
    factor: f64,

    /// Consecutive groups without improvement required to trigger a reduction.
    patience: usize,

    /// Relative tolerance applied to the magnitude of the best mean.
    relative_tolerance: f64,

    /// Absolute tolerance added to the relative margin.
    absolute_tolerance: f64,

    /// Groups excluded from the plateau count after a reduction.
    cooldown: usize,

    /// Number of consecutive objective values per group.
    accumulation_size: usize,

    /// Lower bound on the multiplier applied to updates.
    minimum_scale: f64,
}

impl ReduceOnPlateau {
    /// Creates a transformation that checks each value and multiplies the scale by `0.1` after ten consecutive values
    /// without improvement. The default relative tolerance is `1e-4`. The absolute tolerance, cooldown, and minimum
    /// scale start at zero.
    #[inline]
    pub fn new() -> Self {
        Self {
            factor: 0.1,
            patience: 10,
            relative_tolerance: 1e-4,
            absolute_tolerance: 0.0,
            cooldown: 0,
            accumulation_size: 1,
            minimum_scale: 0.0,
        }
    }

    /// Multiplies the current scale by `factor` at each reduction, subject to [`Self::minimum_scale`]. For example,
    /// `0.5` halves the scale until it reaches the minimum.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `factor` is not in `(0, 1)`.
    pub fn with_factor(mut self, factor: f64) -> Result<Self, OptimizerError> {
        if !(factor > 0.0 && factor < 1.0) {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!("`factor` must be in `(0, 1)` but got `{factor}`"),
            });
        }
        self.factor = factor;
        Ok(self)
    }

    /// Triggers a reduction after `patience` consecutive groups without improvement. A group counts only when all its
    /// values have arrived and the cooldown has ended.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `patience` is zero or greater than `i32::MAX`.
    pub fn with_patience(mut self, patience: usize) -> Result<Self, OptimizerError> {
        validate_count_limit("patience", patience)?;
        if patience == 0 {
            return Err(OptimizerError::InvalidConfiguration {
                message: "`patience` must be positive but got `0`".to_string(),
            });
        }
        self.patience = patience;
        Ok(self)
    }

    /// Sets the threshold for replacing the best mean `b`. The new mean must fall strictly below
    /// `b − relative_tolerance · |b| − absolute_tolerance`. At least one tolerance must be positive.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when either tolerance is negative or not finite, when both are
    /// zero, or when `relative_tolerance` is greater than `1`.
    pub fn with_tolerances(mut self, relative_tolerance: f64, absolute_tolerance: f64) -> Result<Self, OptimizerError> {
        if !relative_tolerance.is_finite()
            || !absolute_tolerance.is_finite()
            || relative_tolerance < 0.0
            || absolute_tolerance < 0.0
        {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!(
                    "`relative_tolerance` and `absolute_tolerance` must be finite and non-negative but got \
                     `{relative_tolerance}` and `{absolute_tolerance}`",
                ),
            });
        }
        if relative_tolerance == 0.0 && absolute_tolerance == 0.0 {
            return Err(OptimizerError::InvalidConfiguration {
                message: "at least one of `relative_tolerance` and `absolute_tolerance` must be positive".to_string(),
            });
        }
        if relative_tolerance > 1.0 {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!("`relative_tolerance` must be at most `1` but got `{relative_tolerance}`"),
            });
        }
        self.relative_tolerance = relative_tolerance;
        self.absolute_tolerance = absolute_tolerance;
        Ok(self)
    }

    /// Excludes the next `cooldown` groups from the plateau count after each reduction. Improvements during these
    /// groups still replace the best mean. A cooldown of zero resumes counting immediately.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `cooldown` is greater than `i32::MAX`.
    pub fn with_cooldown(mut self, cooldown: usize) -> Result<Self, OptimizerError> {
        validate_count_limit("cooldown", cooldown)?;
        self.cooldown = cooldown;
        Ok(self)
    }

    /// Averages `accumulation_size` consecutive objective values per comparison. A larger group changes how often
    /// patience and cooldown advance. The transformation still scales and returns each incoming update.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `accumulation_size` is zero or greater than `i32::MAX`.
    pub fn with_accumulation_size(mut self, accumulation_size: usize) -> Result<Self, OptimizerError> {
        validate_count_limit("accumulation_size", accumulation_size)?;
        if accumulation_size == 0 {
            return Err(OptimizerError::InvalidConfiguration {
                message: "`accumulation_size` must be positive but got `0`".to_string(),
            });
        }
        self.accumulation_size = accumulation_size;
        Ok(self)
    }

    /// Sets the smallest multiplier that can apply to incoming updates. A minimum of `1` keeps the updates at their
    /// original scale.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `minimum_scale` is outside `[0, 1]` or not finite.
    pub fn with_minimum_scale(mut self, minimum_scale: f64) -> Result<Self, OptimizerError> {
        if !(0.0..=1.0).contains(&minimum_scale) {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!("`minimum_scale` must be in `[0, 1]` but got `{minimum_scale}`"),
            });
        }
        self.minimum_scale = minimum_scale;
        Ok(self)
    }

    /// Returns the multiplier applied to the current scale on each reduction.
    #[inline]
    pub fn factor(&self) -> f64 {
        self.factor
    }

    /// Returns the number of consecutive groups without improvement that trigger a reduction.
    #[inline]
    pub fn patience(&self) -> usize {
        self.patience
    }

    /// Returns the fraction of the magnitude of the best mean used in the improvement threshold.
    #[inline]
    pub fn relative_tolerance(&self) -> f64 {
        self.relative_tolerance
    }

    /// Returns the absolute margin added to the relative margin in the improvement threshold.
    #[inline]
    pub fn absolute_tolerance(&self) -> f64 {
        self.absolute_tolerance
    }

    /// Returns the number of groups excluded from the plateau count after a reduction.
    #[inline]
    pub fn cooldown(&self) -> usize {
        self.cooldown
    }

    /// Returns the number of objective values averaged for each comparison.
    #[inline]
    pub fn accumulation_size(&self) -> usize {
        self.accumulation_size
    }

    /// Returns the lower bound on the multiplier applied to incoming updates.
    #[inline]
    pub fn minimum_scale(&self) -> f64 {
        self.minimum_scale
    }
}

impl Default for ReduceOnPlateau {
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ReduceOnPlateau {
    type State<S: Parameterized<P>> = ReduceOnPlateauState<P>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let count = initial_count("ReduceOnPlateau", parameters)?;
        let data_type = statistic_type_for(parameters);
        let scalar = convert_to(&count, data_type)?;
        Ok(ReduceOnPlateauState {
            scale: scalar.fill_like(1f64)?,
            best_value: scalar.fill_like(f64::INFINITY)?,
            plateau_count: count.clone(),
            cooldown_count: count.clone(),
            count,
            average_value: scalar.fill_like(0f64)?,
        })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let value = arguments.validate_value("ReduceOnPlateau")?;
        validate_parameters(&gradients, parameters)?;
        validate_scalar("scale", &state.scale, ValidationSource::State)?;
        validate_scalar("best_value", &state.best_value, ValidationSource::State)?;
        validate_scalar("average_value", &state.average_value, ValidationSource::State)?;
        validate_count("plateau_count", &state.plateau_count)?;
        validate_count("cooldown_count", &state.cooldown_count)?;

        let data_type = state.average_value.r#type().data_type();
        let group_count = increment_count(&state.count)?;
        let value = convert_to(value, data_type)?;
        let average_value = if self.accumulation_size == 1 {
            value
        } else {
            running_mean(&state.average_value, &value, &convert_to(&group_count, data_type)?)?
        };

        // A checkpoint can contain a partial group from a larger accumulation window.
        let complete = group_count.greater_than_or_equal(&group_count.fill_like(self.accumulation_size as i32)?)?;

        // The first finite mean always sets the baseline. Substitute zero in the unused threshold calculation to avoid
        // evaluating `0 · ∞` when the relative tolerance is zero.
        let infinity = state.best_value.fill_like(f64::INFINITY)?;
        let initial = state.best_value.equal(&infinity)?;
        let baseline = initial.select(&state.best_value.fill_like(0f64)?, &state.best_value)?;
        let margin = Mul::mul(&baseline.fill_like(self.relative_tolerance)?, &baseline.abs()?)?;
        let threshold = Sub::sub(&Sub::sub(&baseline, &margin)?, &baseline.fill_like(self.absolute_tolerance)?)?;
        let finite = average_value.abs()?.less_than(&infinity)?;
        let improved = finite.and(&initial.or(&average_value.less_than(&threshold)?)?)?;
        let best_value = improved.select(&average_value, &state.best_value)?;

        let zero = group_count.fill_like(0i32)?;
        let plateau_count = improved.select(&zero, &increment_count(&state.plateau_count)?)?;
        let in_cooldown = state.cooldown_count.greater_than(&zero)?;
        let reduce = plateau_count.greater_than_or_equal(&zero.fill_like(self.patience as i32)?)?;
        let reduced_scale = reduce
            .select(&Mul::mul(&state.scale.fill_like(self.factor)?, &state.scale)?, &state.scale)?
            .maximum(&state.scale.fill_like(self.minimum_scale)?)?;
        let scale = in_cooldown.select(&state.scale, &reduced_scale)?;
        let plateau_count = in_cooldown.or(&reduce)?.select(&zero, &plateau_count)?;
        let cooldown_count = in_cooldown.select(
            &Sub::sub(&state.cooldown_count, &zero.fill_like(1i32)?)?,
            &reduce.select(&zero.fill_like(self.cooldown as i32)?, &zero)?,
        )?;

        let accumulating = Not::not(&complete)?;
        let state = ReduceOnPlateauState {
            scale: accumulating.select(&state.scale, &scale)?,
            best_value: accumulating.select(&state.best_value, &best_value)?,
            plateau_count: accumulating.select(&state.plateau_count, &plateau_count)?,
            cooldown_count: accumulating.select(&state.cooldown_count, &cooldown_count)?,
            count: accumulating.select(&group_count, &zero)?,
            average_value: accumulating.select(&average_value, &average_value.fill_like(0f64)?)?,
        };

        let structure = gradients.parameter_structure();
        let updates = gradients
            .into_parameters()
            .map(|gradient| {
                let gradient_type = gradient.r#type().data_type();
                let statistic_type = statistic_data_type(gradient_type);
                let update =
                    Mul::mul(&convert_to(&state.scale, statistic_type)?, &convert_to(&gradient, statistic_type)?)?;
                Ok(convert_to(&update, gradient_type)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

/// Checks that `value` fits in the `i32` counter for the configuration option `name`.
fn validate_count_limit(name: &str, value: usize) -> Result<(), OptimizerError> {
    if i32::try_from(value).is_err() {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("`{name}` must be at most `{}` but got `{value}`", i32::MAX),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::Array;

    use crate::apply_updates;
    use crate::tests::{
        PARITY_GRADIENTS, PARITY_PARAMETERS, assert_parity, parity_elements, parity_parameters, state_paths,
    };

    use super::*;

    /// Feeds in `values` with a constant gradient of `2` and returns the scaled updates and final state.
    fn scaled_updates(optimizer: &ReduceOnPlateau, values: &[f32]) -> (Vec<f32>, ReduceOnPlateauState<Array>) {
        let parameters = vec![Array::scalar(0.0f32).unwrap()];
        let mut state = optimizer.initialize(&parameters).unwrap();
        let mut updates = Vec::new();
        for value in values {
            let value = Array::scalar(*value).unwrap();
            let arguments = UpdateArguments::new().with_value(&value);
            let (step_updates, next_state) =
                optimizer.update(vec![Array::scalar(2.0f32).unwrap()], state, &parameters, &arguments).unwrap();
            updates.push(step_updates[0].elements::<f32>().unwrap()[0]);
            state = next_state;
        }
        (updates, state)
    }

    /// Uses the gradients from [`parity_updates`](crate::tests::parity_updates) with the supplied objective values.
    /// Each step records the updates and a row of `f32` values for the scale, best mean, plateau count, cooldown count,
    /// and running mean.
    fn reduce_on_plateau_parity_updates(
        optimizer: &ReduceOnPlateau,
        values: [f32; 4],
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let mut parameters = parity_parameters(&PARITY_PARAMETERS);
        let mut state = optimizer.initialize(&parameters).unwrap();
        let (mut updates, mut states) = (Vec::new(), Vec::new());
        for (gradients, value) in PARITY_GRADIENTS.iter().zip(values) {
            let value = Array::scalar(value).unwrap();
            let arguments = UpdateArguments::new().with_value(&value);
            let (step_updates, next_state) =
                optimizer.update(parity_parameters(gradients), state, &parameters, &arguments).unwrap();
            updates.push(parity_elements(&step_updates));
            states.push(vec![
                next_state.scale().elements::<f32>().unwrap()[0],
                next_state.best_value().elements::<f32>().unwrap()[0],
                next_state.plateau_count().elements::<i32>().unwrap()[0] as f32,
                next_state.cooldown_count().elements::<i32>().unwrap()[0] as f32,
                next_state.average_value().elements::<f32>().unwrap()[0],
            ]);
            parameters = apply_updates(parameters, step_updates).unwrap();
            state = next_state;
        }
        (updates, states)
    }

    #[test]
    fn test_reduce_on_plateau_new() {
        let optimizer = ReduceOnPlateau::new();
        assert_eq!(optimizer.factor(), 0.1);
        assert_eq!(optimizer.patience(), 10);
        assert_eq!((optimizer.relative_tolerance(), optimizer.absolute_tolerance()), (1e-4, 0.0));
        assert_eq!(optimizer.cooldown(), 0);
        assert_eq!(optimizer.accumulation_size(), 1);
        assert_eq!(optimizer.minimum_scale(), 0.0);
        assert_eq!(ReduceOnPlateau::default(), optimizer);
    }

    #[test]
    fn test_reduce_on_plateau_with_factor() {
        let optimizer = ReduceOnPlateau::new().with_factor(0.5).unwrap();
        assert_eq!(optimizer.factor(), 0.5);

        assert!(matches!(
            optimizer.with_factor(1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`factor` must be in `(0, 1)` but got `1`",
        ));
    }

    #[test]
    fn test_reduce_on_plateau_with_patience() {
        let optimizer = ReduceOnPlateau::new().with_patience(2).unwrap();
        assert_eq!(optimizer.patience(), 2);
        assert!(matches!(
            ReduceOnPlateau::new().with_patience(i32::MAX as usize + 1),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`patience` must be at most `2147483647` but got `2147483648`",
        ));

        assert!(matches!(
            optimizer.with_patience(0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`patience` must be positive but got `0`",
        ));
    }

    #[test]
    fn test_reduce_on_plateau_with_tolerances() {
        let optimizer = ReduceOnPlateau::new().with_tolerances(0.0, 0.1).unwrap();
        assert_eq!((optimizer.relative_tolerance(), optimizer.absolute_tolerance()), (0.0, 0.1));

        assert!(matches!(
            ReduceOnPlateau::new().with_tolerances(0.0, 0.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "at least one of `relative_tolerance` and `absolute_tolerance` must be positive",
        ));
        assert!(matches!(
            ReduceOnPlateau::new().with_tolerances(2.0, 0.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`relative_tolerance` must be at most `1` but got `2`",
        ));
        assert!(matches!(
            optimizer.with_tolerances(0.0, f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`relative_tolerance` and `absolute_tolerance` must be finite and non-negative but got \
                               `0` and `NaN`",
        ));
    }

    #[test]
    fn test_reduce_on_plateau_with_cooldown() {
        let optimizer = ReduceOnPlateau::new().with_cooldown(1).unwrap();
        assert_eq!(optimizer.cooldown(), 1);

        assert!(matches!(
            optimizer.with_cooldown(i32::MAX as usize + 1),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`cooldown` must be at most `2147483647` but got `2147483648`",
        ));
    }

    #[test]
    fn test_reduce_on_plateau_with_accumulation_size() {
        let optimizer = ReduceOnPlateau::new().with_accumulation_size(3).unwrap();
        assert_eq!(optimizer.accumulation_size(), 3);
        assert!(matches!(
            ReduceOnPlateau::new().with_accumulation_size(i32::MAX as usize + 1),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`accumulation_size` must be at most `2147483647` but got `2147483648`",
        ));

        assert!(matches!(
            optimizer.with_accumulation_size(0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`accumulation_size` must be positive but got `0`",
        ));
    }

    #[test]
    fn test_reduce_on_plateau_with_minimum_scale() {
        let optimizer = ReduceOnPlateau::new().with_minimum_scale(0.2).unwrap();
        assert_eq!(optimizer.minimum_scale(), 0.2);

        assert!(matches!(
            optimizer.with_minimum_scale(2.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`minimum_scale` must be in `[0, 1]` but got `2`",
        ));
    }

    #[test]
    fn test_reduce_on_plateau_initialize() {
        assert_eq!(
            state_paths(&ReduceOnPlateau::new()),
            vec!["$.scale", "$.best_value", "$.plateau_count", "$.cooldown_count", "$.count", "$.average_value"],
        );

        let parameters = (Array::scalar(1f32).unwrap(), Array::scalar(2f64).unwrap());
        let state = ReduceOnPlateau::new().initialize(&parameters).unwrap();
        assert_eq!(state.scale(), &Array::scalar(1f64).unwrap());
        assert_eq!(state.best_value(), &Array::scalar(f64::INFINITY).unwrap());
    }

    #[test]
    fn test_reduce_on_plateau_update() {
        // The first `1` sets the baseline. The next two values miss the strict threshold `0.9999`, so patience runs out
        // and the scale halves on update three. Cooldown excludes update four. Updates five and six count again, so the
        // scale halves on update six. The constant gradient of `2` makes each update twice the scale.
        let optimizer =
            ReduceOnPlateau::new().with_factor(0.5).unwrap().with_patience(2).unwrap().with_cooldown(1).unwrap();
        let (updates, state) = scaled_updates(&optimizer, &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(updates, vec![2.0, 2.0, 1.0, 1.0, 1.0, 0.5]);
        assert_eq!(state.best_value(), &Array::scalar(1.0f32).unwrap());
        assert_eq!(state.cooldown_count(), &Array::scalar(1i32).unwrap());

        // An improvement resets the plateau count. The floor of `0.75` keeps later updates at `2 · 0.75 = 1.5`.
        let optimizer = ReduceOnPlateau::new()
            .with_factor(0.5)
            .unwrap()
            .with_patience(1)
            .unwrap()
            .with_minimum_scale(0.75)
            .unwrap();
        let (updates, state) = scaled_updates(&optimizer, &[1.0, 0.5, 0.5, 0.5]);
        assert_eq!(updates, vec![2.0, 2.0, 1.5, 1.5]);
        assert_eq!(state.best_value(), &Array::scalar(0.5f32).unwrap());
    }

    #[test]
    fn test_reduce_on_plateau_update_negative_objective() {
        let optimizer = ReduceOnPlateau::new().with_factor(0.5).unwrap().with_patience(1).unwrap();
        let (updates, state) = scaled_updates(&optimizer, &[-1.0, -1.0, -2.0]);
        assert_eq!(updates, vec![2.0, 1.0, 1.0]);
        assert_eq!(state.best_value(), &Array::scalar(-2f32).unwrap());

        // Negative infinity counts toward a plateau. The first finite value sets the baseline at `−1`. A relative
        // tolerance of one requires a mean strictly below `−2`, so only `−2.5` improves on that baseline.
        let optimizer = optimizer.with_tolerances(1.0, 0.0).unwrap();
        let (updates, state) = scaled_updates(&optimizer, &[f32::NEG_INFINITY, -1.0, -2.0, -2.5]);
        assert_eq!(updates, vec![1.0, 1.0, 0.5, 0.5]);
        assert_eq!(state.best_value(), &Array::scalar(-2.5f32).unwrap());
    }

    #[test]
    fn test_reduce_on_plateau_update_accumulation() {
        // The first pair sets the baseline at `(4 + 2) / 2 = 3`. The second mean `(3 + 5) / 2 = 4` fails to improve, so
        // a patience of one halves the scale on the fourth update.
        let optimizer = ReduceOnPlateau::new()
            .with_factor(0.5)
            .unwrap()
            .with_patience(1)
            .unwrap()
            .with_accumulation_size(2)
            .unwrap();
        let (updates, state) = scaled_updates(&optimizer, &[4.0, 2.0, 3.0, 5.0]);
        assert_eq!(updates, vec![2.0, 2.0, 2.0, 1.0]);
        assert_eq!(state.best_value(), &Array::scalar(3.0f32).unwrap());
        assert_eq!(state.count(), &Array::scalar(0i32).unwrap());

        let (_, state) = scaled_updates(&optimizer, &[4.0]);
        assert_eq!(state.count(), &Array::scalar(1i32).unwrap());
        assert_eq!(state.average_value(), &Array::scalar(4.0f32).unwrap());

        // Both means fit even though the first sum and the second difference do not.
        let (updates, state) = scaled_updates(&optimizer, &[2e38, 2e38, 2e38, -2e38]);
        assert_eq!(updates, vec![2.0, 2.0, 2.0, 2.0]);
        assert_eq!(state.best_value(), &Array::scalar(0f32).unwrap());
    }

    #[test]
    fn test_reduce_on_plateau_update_completes_restored_group() {
        // Restore a partial group of three observations into an optimizer that only needs two.
        let original = ReduceOnPlateau::new().with_accumulation_size(4).unwrap();
        let (_, state) = scaled_updates(&original, &[1.0, 2.0, 3.0]);
        let optimizer = original.with_accumulation_size(2).unwrap();
        let parameters = vec![Array::scalar(0.0f32).unwrap()];
        let value = Array::scalar(4.0f32).unwrap();
        let arguments = UpdateArguments::new().with_value(&value);

        let (_, state) = optimizer.update(parameters.clone(), state, &parameters, &arguments).unwrap();
        assert_eq!(state.count(), &Array::scalar(0i32).unwrap());
        assert_eq!(state.best_value(), &Array::scalar(2.5f32).unwrap());
        assert_eq!(state.average_value(), &Array::scalar(0.0f32).unwrap());
    }

    #[test]
    fn test_reduce_on_plateau_update_mismatched_state() {
        let optimizer = ReduceOnPlateau::new();
        let parameter = Array::scalar(0.0f32).unwrap();
        let mut state = optimizer.initialize(&parameter).unwrap();
        state.plateau_count = Array::vector(vec![1i32]).unwrap();
        let arguments = UpdateArguments::new().with_value(&parameter);

        assert!(matches!(
            optimizer.update(parameter.clone(), state.clone(), &parameter, &arguments),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `plateau_count` to be a rank-0 `i32` array but got `i32[1]`",
        ));

        state.plateau_count = Array::scalar(0i32).unwrap();
        state.best_value = Array::scalar(1i32).unwrap();
        assert!(matches!(
            optimizer.update(parameter.clone(), state, &parameter, &arguments),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `best_value` to be a rank-0 signed floating-point array but got `i32[]`",
        ));
    }

    #[test]
    fn test_reduce_on_plateau_update_missing_value() {
        let optimizer = ReduceOnPlateau::new();
        let parameters = vec![Array::scalar(0.0f32).unwrap()];
        let state = optimizer.initialize(&parameters).unwrap();
        assert!(matches!(
            optimizer.update(parameters.clone(), state, &parameters, &UpdateArguments::new()),
            Err(OptimizerError::MissingArgument { message })
                if message == "`ReduceOnPlateau` requires the `value` update argument, which was not provided",
        ));
    }

    #[test]
    fn test_reduce_on_plateau_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.contrib.reduce_on_plateau(factor=0.5, patience=1, rtol=1e-4, atol=0.0)` with values
        // `[1.0, 1.0, 0.5, 0.6]`. Each state row gives the scale, best mean, plateau count, cooldown count, and running
        // mean after that step.
        const EXPECTED: [[f32; 9]; 4] = [
            [0.1, -0.2, 0.3, 0.4, -0.1, 0.2, -0.3, 0.5, -0.6],
            [-0.025, 0.125, 0.05, 0.1, 0.15, -0.2, 0.05, -0.1, 0.175],
            [0.15, -0.05, -0.1, -0.075, 0.025, 0.225, 0.125, 0.2, -0.05],
            [0.05, 0.0375, -0.0875, 0.025, -0.075, 0.0125, -0.1125, 0.05, 0.075],
        ];
        const EXPECTED_STATES: [[f32; 5]; 4] = [
            [1.0, 1.0, 0.0, 0.0, 0.0],
            [0.5, 1.0, 0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0, 0.0, 0.0],
            [0.25, 0.5, 0.0, 0.0, 0.0],
        ];

        let optimizer = ReduceOnPlateau::new().with_factor(0.5).unwrap().with_patience(1).unwrap();
        let (updates, states) = reduce_on_plateau_parity_updates(&optimizer, [1.0, 1.0, 0.5, 0.6]);
        assert_parity(&updates, &EXPECTED);
        assert_parity(&states, &EXPECTED_STATES);

        // Optax 9ecde04b: `optax.contrib.reduce_on_plateau(factor=0.5, patience=1, rtol=0.0, atol=0.1, cooldown=1,
        // accumulation_size=2, min_scale=0.6)` with values `[1.0, 1.0, 1.0, 0.98]`. The final mean of `0.99` misses the
        // threshold of `0.9`, so the fourth update uses the minimum scale of `0.6`.
        const VARIANT: [[f32; 9]; 4] = [
            [0.1, -0.2, 0.3, 0.4, -0.1, 0.2, -0.3, 0.5, -0.6],
            [-0.05, 0.25, 0.1, 0.2, 0.3, -0.4, 0.1, -0.2, 0.35],
            [0.3, -0.1, -0.2, -0.15, 0.05, 0.45, 0.25, 0.4, -0.1],
            [0.120000005, 0.09, -0.21000001, 0.060000002, -0.18, 0.030000001, -0.27, 0.120000005, 0.18],
        ];
        const VARIANT_STATES: [[f32; 5]; 4] = [
            [1.0, f32::INFINITY, 0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0, 1.0],
            [0.6, 1.0, 0.0, 1.0, 0.0],
        ];

        let optimizer = ReduceOnPlateau::new()
            .with_factor(0.5)
            .unwrap()
            .with_patience(1)
            .unwrap()
            .with_tolerances(0.0, 0.1)
            .unwrap()
            .with_cooldown(1)
            .unwrap()
            .with_accumulation_size(2)
            .unwrap()
            .with_minimum_scale(0.6)
            .unwrap();
        let (updates, states) = reduce_on_plateau_parity_updates(&optimizer, [1.0, 1.0, 1.0, 0.98]);
        assert_parity(&updates, &VARIANT);
        assert_parity(&states, &VARIANT_STATES);
    }
}
