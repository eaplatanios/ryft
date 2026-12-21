//! Use the sign of a gradient or its moving average to choose an update direction.
//!
//! [`ScaleBySign`] takes the sign of each input element. [`SignSgd`](crate::SignSgd) applies it directly to gradients
//! for sign SGD or to their moving averages for Signum. [`ScaleByLion`] combines the gradient with the previous
//! momentum before choosing the direction. [`ScaleByRprop`] uses changes in sign to adjust the step size of each
//! element and can cancel a pending step when the direction reverses.

use std::marker::PhantomData;

use ryft_core::{ArrayType, ComparisonDirection, DataType, Mul, Parameter, ParameterPath, Parameterized, Sign, Typed};
use ryft_macros::Parameterized;

use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, UpdateContext, filled_statistics,
    initial_count, statistic_type, update_moment, validate_decay_rate, validate_finite, validate_floating_point,
    validate_non_negative, validate_parameters, validate_positive, validate_statistics,
};

/// Replaces each input element with its sign, as in sign SGD by
/// [Bernstein et al. (2018)](https://arxiv.org/abs/1802.04434). It accepts real floating-point arrays and maps their
/// elements to `−1`, `0`, or `1`. NaNs remain NaNs. The transformation keeps no state between updates.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScaleBySign;

impl ScaleBySign {
    /// Creates a stateless [`ScaleBySign`] transformation.
    #[inline]
    pub fn new() -> Self {
        Self
    }

    /// Takes the elementwise sign of each validated gradient.
    pub(crate) fn apply_to_validated<P: Parameter + Sign, S: Parameterized<P>>(
        &self,
        mut gradients: S,
    ) -> Result<S, OptimizerError> {
        for gradient in gradients.parameters_mut() {
            *gradient = gradient.sign()?;
        }
        Ok(gradients)
    }
}

impl<P: Typed<Type = ArrayType> + Parameter + Sign> Optimizer<P> for ScaleBySign {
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
        Ok((self.apply_to_validated(gradients)?, state))
    }
}

/// Chooses how [`ScaleByLion`] maps the combination `x` of gradient and momentum to an update.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum LionMode {
    /// Returns `sign(x)`, the original Lion rule.
    Hard,

    /// Returns `tanh(κ · x)`, a smooth approximation to the sign for positive sharpness `κ`.
    Smooth {
        /// Sharpness `κ`. Larger positive values produce a steeper transition around zero. Zero gives a zero update and
        /// negative values reverse the direction.
        beta: f64,
    },

    /// Returns `x` when `|x| < 1` and `sign(x)` otherwise, preserving small values.
    Refined,
}

/// Step count and momentum for [`ScaleByLion`]. The momentum has the same structure `S` and shapes as the parameters.
/// It starts at zero and uses the decay rate `β₂` regardless of the mode used for the update.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ScaleByLionState<P: Parameter, S: Parameterized<P>> {
    /// Number of completed updates, stored as a rank-0 `i32` array.
    count: P,

    /// Exponential moving averages of the gradients, one per element.
    first_moments: S,
}

impl<P: Parameter, S: Parameterized<P>> ScaleByLionState<P, S> {
    /// Returns the number of completed updates as a rank-0 `i32` array. The count saturates at `i32::MAX`.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the moving averages of the gradients that Lion will use as momentum on the next step.
    #[inline]
    pub fn first_moments(&self) -> &S {
        &self.first_moments
    }
}

/// Combines the current gradient with the previous momentum to choose the update direction in Lion by
/// [Chen et al. (2023)](https://arxiv.org/abs/2302.06675).
///
/// For each gradient element `g` and previous momentum `m`, Lion computes `x = (1 − β₁) · g + β₁ · m`. The default
/// [`LionMode::Hard`] returns `sign(x)`. The other modes change how much of the magnitude of `x` the update retains.
///
/// Lion also computes the next momentum `m = (1 − β₂) · g + β₂ · m` from the same two inputs. Changing `β₁` affects the
/// current update while `β₂` controls how long a gradient influences later steps. Each update has the data type of its
/// gradient.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByLion {
    /// Weight `β₁` of the previous momentum in the current update.
    beta_1: f64,

    /// Weight `β₂` of the previous momentum in the next momentum.
    beta_2: f64,

    /// Function that maps the combination of gradient and momentum to an update.
    mode: LionMode,

    /// Momentum storage type, or [`None`] to use the default for each parameter.
    first_moment_data_type: Option<DataType>,
}

impl ScaleByLion {
    /// Creates a [`ScaleByLion`] with `β₁ = 0.9`, `β₂ = 0.99` and [`LionMode::Hard`].
    #[inline]
    pub fn new() -> Self {
        Self { beta_1: 0.9, beta_2: 0.99, mode: LionMode::Hard, first_moment_data_type: None }
    }

    /// Sets the weight of the previous momentum in the current update. With `beta_1` set to zero, only the current
    /// gradient determines the direction.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta_1` is not in `[0, 1)`.
    #[inline]
    pub fn with_beta_1(mut self, beta_1: f64) -> Result<Self, OptimizerError> {
        validate_decay_rate("beta_1", beta_1)?;
        self.beta_1 = beta_1;
        Ok(self)
    }

    /// Sets the momentum decay rate. A larger `beta_2` gives past gradients more weight on subsequent steps.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta_2` is not in `[0, 1)`.
    #[inline]
    pub fn with_beta_2(mut self, beta_2: f64) -> Result<Self, OptimizerError> {
        validate_decay_rate("beta_2", beta_2)?;
        self.beta_2 = beta_2;
        Ok(self)
    }

    /// Selects how to turn the combination of gradient and momentum into an update. The [`LionMode`] has no effect on
    /// the momentum stored for the next step.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when the sharpness of [`LionMode::Smooth`] is not finite.
    #[inline]
    pub fn with_mode(mut self, mode: LionMode) -> Result<Self, OptimizerError> {
        if let LionMode::Smooth { beta } = mode {
            validate_finite("beta", beta)?;
        }
        self.mode = mode;
        Ok(self)
    }

    /// Stores the momentum in `data_type` between updates. A narrower type saves memory but rounds the value used on
    /// the next step. As with
    /// [`ScaleByAdam::with_first_moment_data_type`](crate::ScaleByAdam::with_first_moment_data_type),
    /// computation still uses `f64` for `f64` gradients and `f32` otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `data_type` is not a floating-point data type.
    #[inline]
    pub fn with_first_moment_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        validate_floating_point("first_moment_data_type", data_type)?;
        self.first_moment_data_type = Some(data_type);
        Ok(self)
    }

    /// Returns the weight `β₁` of the previous momentum in the current update.
    #[inline]
    pub fn beta_1(&self) -> f64 {
        self.beta_1
    }

    /// Returns the momentum decay rate `β₂`.
    #[inline]
    pub fn beta_2(&self) -> f64 {
        self.beta_2
    }

    /// Returns the [`LionMode`] that maps the combination of gradient and momentum to an update.
    #[inline]
    pub fn mode(&self) -> LionMode {
        self.mode
    }

    /// Returns the momentum storage type, or [`None`] to use `f64` for `f64` parameters and `f32` otherwise.
    #[inline]
    pub fn first_moment_data_type(&self) -> Option<DataType> {
        self.first_moment_data_type
    }

    /// Checks the first moments against the validated paths before computing the Lion direction.
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        mut gradients: S,
        mut state: ScaleByLionState<P, S>,
        paths: &[ParameterPath],
    ) -> Result<(S, ScaleByLionState<P, S>), OptimizerError> {
        validate_statistics("first_moments", paths, &state.first_moments, parameters)?;

        for (output, stored_first_moment) in gradients.parameters_mut().zip(state.first_moments.parameters_mut()) {
            let data_type = output.r#type().data_type();
            let statistic_type = statistic_type(data_type);
            let first_moment_type = stored_first_moment.r#type().data_type();
            let gradient = output.convert_to(statistic_type)?;
            let first_moment = stored_first_moment.convert_to(statistic_type)?;

            // Both combinations must read the previous momentum. Reusing the interpolation for the next momentum would
            // let `β₁` affect later steps.
            let interpolation = update_moment(&gradient, &first_moment, self.beta_1)?;
            let update = match self.mode {
                LionMode::Hard => interpolation.sign()?,
                LionMode::Smooth { beta: sharpness } => {
                    Mul::mul(&interpolation.fill_like(sharpness)?, &interpolation)?.tanh()?
                }
                LionMode::Refined => {
                    let small =
                        interpolation.abs()?.compare(&interpolation.fill_like(1f64)?, ComparisonDirection::LessThan)?;
                    small.select(&interpolation, &interpolation.sign()?)?
                }
            };
            let first_moment = update_moment(&gradient, &first_moment, self.beta_2)?;
            *output = update.convert_to(data_type)?;
            *stored_first_moment = first_moment.convert_to(first_moment_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = ScaleByLionState {
            count: state.count.increment_count()?,
            first_moments: S::from_parameters(structure, state.first_moments.into_parameters())?,
        };

        Ok((gradients, state))
    }
}

impl Default for ScaleByLion {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByLion {
    type State<S: Parameterized<P>> = ScaleByLionState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(ScaleByLionState {
            count: initial_count(self, parameters)?,
            first_moments: filled_statistics(parameters, 0.0, self.first_moment_data_type)?,
        })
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
        let paths = validate_parameters(&gradients, parameters)?;
        self.apply_to_validated(parameters, gradients, state, &paths)
    }
}

/// Step sizes and pending signed steps for [`ScaleByRprop`]. Both have the same structure `S` and shapes as the
/// parameters. The state stores `f64` values for `f64` parameters and `f32` values otherwise.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ScaleByRpropState<P: Parameter, S: Parameterized<P>> {
    /// Current step size for each parameter element.
    step_sizes: S,

    /// Signed steps awaiting the next gradient, initially zero.
    previous_updates: S,

    /// Associates the state with its parameter type without storing it.
    parameter: PhantomData<fn() -> P>,
}

impl<P: Parameter, S: Parameterized<P>> ScaleByRpropState<P, S> {
    /// Returns the current step sizes after clipping to the configured bounds.
    #[inline]
    pub fn step_sizes(&self) -> &S {
        &self.step_sizes
    }

    /// Returns the signed steps waiting for the next gradient. A reversal can still cancel them, so these values can
    /// differ from the updates returned by the most recent call.
    #[inline]
    pub fn previous_updates(&self) -> &S {
        &self.previous_updates
    }
}

/// Adapts the step size of each parameter element based on changes in gradient sign, following resilient
/// backpropagation (Rprop) by [Riedmiller and Braun (1993)](https://ieeexplore.ieee.org/document/298623).
///
/// Each element starts with a step size `s` equal to the learning rate clipped to the configured bounds. The signed
/// step `u` remains pending until the next gradient `g` arrives. Multiply `s` by `η₊` for matching signs or `η₋` for
/// opposite signs, clipping the result to the same bounds. If either `g` or `u` is zero, the step size stays the same.
///
/// A reversal cancels the pending step and the transformation returns and stores zero. Otherwise, it
/// returns `u` and stores `s · sign(g)` for the next call. The first update is zero because no step is pending. A zero
/// gradient releases the pending step and leaves zero for the next call. [`Rprop`](crate::Rprop) negates the returned
/// updates for descent.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByRprop {
    /// Initial step size before clipping to the configured bounds.
    learning_rate: f64,

    /// Factor `η₋` applied when the gradient opposes the pending step.
    eta_minus: f64,

    /// Factor `η₊` applied when the gradient and pending step have the same non-zero sign.
    eta_plus: f64,

    /// Lower bound on each step size.
    minimum_step_size: f64,

    /// Upper bound on each step size.
    maximum_step_size: f64,
}

impl ScaleByRprop {
    /// Creates a [`ScaleByRprop`] with `η₋ = 0.5`, `η₊ = 1.2` and step size bounds `[1e-6, 50]`. Initialization clips
    /// `learning_rate` to the configured bounds to set the first step size.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `learning_rate` is negative or not finite.
    #[inline]
    pub fn new(learning_rate: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("learning_rate", learning_rate)?;
        Ok(Self { learning_rate, eta_minus: 0.5, eta_plus: 1.2, minimum_step_size: 1e-6, maximum_step_size: 50.0 })
    }

    /// Sets the factor applied when the gradient opposes the pending step. Choose `eta_minus` below one to shrink the
    /// step size on a reversal.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `eta_minus` is non-positive or not finite.
    #[inline]
    pub fn with_eta_minus(mut self, eta_minus: f64) -> Result<Self, OptimizerError> {
        validate_positive("eta_minus", eta_minus)?;
        self.eta_minus = eta_minus;
        Ok(self)
    }

    /// Sets the factor applied when the gradient and pending step have the same non-zero sign. Choose `eta_plus` above
    /// one to increase the step size in this case.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `eta_plus` is non-positive or not finite.
    #[inline]
    pub fn with_eta_plus(mut self, eta_plus: f64) -> Result<Self, OptimizerError> {
        validate_positive("eta_plus", eta_plus)?;
        self.eta_plus = eta_plus;
        Ok(self)
    }

    /// Clips every step size to `[minimum_step_size, maximum_step_size]`, including the initial learning rate. Equal
    /// bounds keep the step size fixed.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if either bound is negative or not finite, or if
    /// `minimum_step_size` exceeds `maximum_step_size`.
    pub fn with_step_size_bounds(
        mut self,
        minimum_step_size: f64,
        maximum_step_size: f64,
    ) -> Result<Self, OptimizerError> {
        validate_non_negative("minimum_step_size", minimum_step_size)?;
        validate_non_negative("maximum_step_size", maximum_step_size)?;
        if minimum_step_size > maximum_step_size {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!(
                    "`minimum_step_size` must not be greater than `maximum_step_size` but got `{minimum_step_size}` \
                     and `{maximum_step_size}`",
                ),
            });
        }
        self.minimum_step_size = minimum_step_size;
        self.maximum_step_size = maximum_step_size;
        Ok(self)
    }

    /// Returns the initial learning rate before clipping to the step size bounds.
    #[inline]
    pub fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    /// Returns the factor `η₋` applied when the gradient opposes the pending step.
    #[inline]
    pub fn eta_minus(&self) -> f64 {
        self.eta_minus
    }

    /// Returns the factor `η₊` applied when the gradient and pending step have the same non-zero sign.
    #[inline]
    pub fn eta_plus(&self) -> f64 {
        self.eta_plus
    }

    /// Returns the lower bound on each step size.
    #[inline]
    pub fn minimum_step_size(&self) -> f64 {
        self.minimum_step_size
    }

    /// Returns the upper bound on each step size.
    #[inline]
    pub fn maximum_step_size(&self) -> f64 {
        self.maximum_step_size
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByRprop {
    type State<S: Parameterized<P>> = ScaleByRpropState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let step_size = self.learning_rate.clamp(self.minimum_step_size, self.maximum_step_size);
        Ok(ScaleByRpropState {
            step_sizes: filled_statistics(parameters, step_size, None)?,
            previous_updates: filled_statistics(parameters, 0.0, None)?,
            parameter: PhantomData,
        })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        mut gradients: S,
        mut state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;

        let paths = validate_parameters(&gradients, parameters)?;
        validate_statistics("step_sizes", &paths, &state.step_sizes, parameters)?;
        validate_statistics("previous_updates", &paths, &state.previous_updates, parameters)?;

        let statistics = state.step_sizes.parameters_mut().zip(state.previous_updates.parameters_mut());

        for (output, (stored_step_size, stored_previous_update)) in gradients.parameters_mut().zip(statistics) {
            let data_type = output.r#type().data_type();
            let statistic_type = statistic_type(data_type);
            let gradient = output.convert_to(statistic_type)?;
            let step_size_type = stored_step_size.r#type().data_type();
            let previous_update_type = stored_previous_update.r#type().data_type();
            let step_size = stored_step_size.convert_to(statistic_type)?;
            let previous_sign = stored_previous_update.sign()?.convert_to(statistic_type)?;
            let previous_update = stored_previous_update.convert_to(statistic_type)?;

            // The signs remain comparable even when multiplying the original magnitudes would underflow.
            let sign = gradient.sign()?;
            let agreement = Mul::mul(&sign, &previous_sign)?;
            let zero = gradient.fill_like(0f64)?;
            let factor = agreement
                .compare(&zero, ComparisonDirection::GreaterThan)?
                .select(&gradient.fill_like(self.eta_plus)?, &gradient.fill_like(self.eta_minus)?)?;
            let scaled = Mul::mul(&step_size, &factor)?
                .maximum(&gradient.fill_like(self.minimum_step_size)?)?
                .minimum(&gradient.fill_like(self.maximum_step_size)?)?;
            let step_size = agreement.compare(&zero, ComparisonDirection::Equal)?.select(&step_size, &scaled)?;

            // A reversal cancels both the pending step and the one we would otherwise save. The next gradient then
            // starts with no pending step.
            let changed_sign = agreement.compare(&zero, ComparisonDirection::LessThan)?;
            let step = changed_sign.select(&zero, &Mul::mul(&step_size, &sign)?)?;
            let update = changed_sign.select(&zero, &previous_update)?;
            *output = update.convert_to(data_type)?;
            *stored_step_size = step_size.convert_to(step_size_type)?;
            *stored_previous_update = step.convert_to(previous_update_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = ScaleByRpropState {
            step_sizes: S::from_parameters(structure.clone(), state.step_sizes.into_parameters())?,
            previous_updates: S::from_parameters(structure, state.previous_updates.into_parameters())?,
            parameter: PhantomData,
        };

        Ok((gradients, state))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::Array;

    use crate::tests::{assert_parity, parity_updates, state_paths, vector_updates, vector_updates_with_state};

    use super::*;

    #[test]
    fn test_scale_by_sign_update() {
        assert_eq!(
            vector_updates(&ScaleBySign::new(), &[0.0, 0.0, 0.0], &[&[2.5, -0.5, 0.0], &[-3.0, 1.0, 4.0]]),
            vec![vec![1.0, -1.0, 0.0], vec![-1.0, 1.0, 1.0]],
        );
    }

    #[test]
    fn test_scale_by_lion_new() {
        let lion = ScaleByLion::new();
        assert_eq!((lion.beta_1(), lion.beta_2(), lion.mode()), (0.9, 0.99, LionMode::Hard));
        assert_eq!(lion.first_moment_data_type(), None);
        assert_eq!(ScaleByLion::default(), lion);
    }

    #[test]
    fn test_scale_by_lion_with_beta_1() {
        assert_eq!(ScaleByLion::new().with_beta_1(0.5).unwrap().beta_1(), 0.5);
    }

    #[test]
    fn test_scale_by_lion_with_beta_2() {
        assert_eq!(ScaleByLion::new().with_beta_2(0.6).unwrap().beta_2(), 0.6);
    }

    #[test]
    fn test_scale_by_lion_with_beta_2_invalid() {
        assert!(matches!(
            ScaleByLion::new().with_beta_2(-1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`beta_2` must be in `[0, 1)` but got `-1`",
        ));
    }

    #[test]
    fn test_scale_by_lion_with_mode() {
        let lion = ScaleByLion::new().with_mode(LionMode::Smooth { beta: 2.0 }).unwrap();
        assert_eq!(lion.mode(), LionMode::Smooth { beta: 2.0 });
    }

    #[test]
    fn test_scale_by_lion_with_mode_invalid() {
        assert!(matches!(
            ScaleByLion::new().with_mode(LionMode::Smooth { beta: f64::NAN }),
            Err(OptimizerError::InvalidConfiguration { message }) if message == "`beta` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_scale_by_lion_with_first_moment_data_type() {
        let lion = ScaleByLion::new().with_first_moment_data_type(DataType::BF16).unwrap();
        assert_eq!(lion.first_moment_data_type(), Some(DataType::BF16));
    }

    #[test]
    fn test_scale_by_lion_initialize() {
        assert_eq!(
            state_paths(&ScaleByLion::new()),
            vec!["$.count", "$.first_moments[\"bias\"]", "$.first_moments[\"weights\"]"],
        );
    }

    #[test]
    fn test_scale_by_lion_update() {
        // With `β₁ = β₂ = 0.5`, the interpolation and momentum agree. The first gradient `[2, -0.5]` gives
        // `[1, -0.25]`. The next gradient `[-0.5, 0.25]` gives `[0.25, 0]`, canceling the second component exactly.
        let lion = ScaleByLion::new().with_beta_1(0.5).unwrap().with_beta_2(0.5).unwrap();
        let gradients: [&[f32]; 2] = [&[2.0, -0.5], &[-0.5, 0.25]];
        let (updates, state) = vector_updates_with_state(&lion, &[0.0, 0.0], &gradients);
        assert_eq!(updates, vec![vec![1.0, -1.0], vec![1.0, 0.0]]);
        assert_eq!(state.count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.first_moments()[0], Array::vector(vec![0.25f32, 0.0]).unwrap());

        // Refined mode preserves magnitudes below `1`. Smooth mode with sharpness `2` applies `tanh(2 · x)`.
        let refined = lion.clone().with_mode(LionMode::Refined).unwrap();
        assert_eq!(vector_updates(&refined, &[0.0, 0.0], &gradients), vec![vec![1.0, -0.25], vec![0.25, 0.0]]);
        let smooth = lion.with_mode(LionMode::Smooth { beta: 2.0 }).unwrap();
        assert_eq!(vector_updates(&smooth, &[0.0, 0.0], &gradients[..1]), vec![vec![2.0f32.tanh(), (-0.5f32).tanh()]]);
    }

    #[test]
    fn test_scale_by_lion_update_with_opposing_gradient() {
        // The first gradient leaves a momentum of one. Its weight of `0.9` outweighs the opposing gradient with weight
        // `0.1`, so only the plain sign rule reverses direction.
        let gradients: [&[f32]; 2] = [&[100.0], &[-1.0]];
        assert_eq!(vector_updates(&ScaleBySign, &[0.0], &gradients), vec![vec![1.0], vec![-1.0]]);
        assert_eq!(vector_updates(&ScaleByLion::new(), &[0.0], &gradients), vec![vec![1.0], vec![1.0]]);
    }

    #[test]
    fn test_scale_by_lion_update_reference_trajectory() {
        const LION_SMOOTH: [[f32; 9]; 4] = [
            [
                0.019997332,
                -0.03997868,
                0.059928104,
                0.07982977,
                -0.019997332,
                0.03997868,
                -0.059928104,
                0.09966799,
                -0.11942729,
            ],
            [
                -0.008199817,
                0.046366725,
                0.02539454,
                0.047164977,
                0.05813437,
                -0.0762517,
                0.014598964,
                -0.030990072,
                0.059130933,
            ],
            [
                0.060806885,
                -0.01906169,
                -0.03284218,
                -0.019269612,
                0.013617158,
                0.0861499,
                0.046420608,
                0.08510364,
                -0.024387164,
            ],
            [
                0.046240177,
                0.029118404,
                -0.06642749,
                0.027913468,
                -0.05546121,
                0.014499343,
                -0.0887762,
                0.052408833,
                0.053799924,
            ],
        ];

        const LION_REFINED: [[f32; 9]; 4] = [
            [0.05, -0.1, 0.15, 0.2, -0.05, 0.1, -0.15, 0.25, -0.3],
            [-0.02, 0.115, 0.065, 0.120000005, 0.14500001, -0.19, 0.035, -0.075, 0.145],
            [0.15200001, -0.0465, -0.0815, -0.047000002, 0.0355, 0.21399999, 0.1165, 0.2125, -0.0595],
            [0.1168, 0.07315, -0.16835, 0.0677, -0.13805, 0.0376, -0.22015, 0.13125, 0.13645001],
        ];

        let lion = ScaleByLion::new();
        assert_parity(&parity_updates(&lion.with_mode(LionMode::Smooth { beta: 2.0 }).unwrap()), &LION_SMOOTH);
        let lion = ScaleByLion::new().with_beta_1(0.5).unwrap().with_beta_2(0.9).unwrap();
        assert_parity(&parity_updates(&lion.with_mode(LionMode::Refined).unwrap()), &LION_REFINED);
    }

    #[test]
    fn test_scale_by_rprop_new() {
        let rprop = ScaleByRprop::new(0.1).unwrap();
        assert_eq!(
            (rprop.learning_rate(), rprop.eta_minus(), rprop.eta_plus(), rprop.minimum_step_size()),
            (0.1, 0.5, 1.2, 1e-6),
        );
        assert_eq!(rprop.maximum_step_size(), 50.0);
    }

    #[test]
    fn test_scale_by_rprop_new_invalid_learning_rate() {
        assert!(matches!(
            ScaleByRprop::new(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`learning_rate` must be finite and non-negative but got `NaN`",
        ));
    }

    #[test]
    fn test_scale_by_rprop_with_eta_minus() {
        assert_eq!(ScaleByRprop::new(0.1).unwrap().with_eta_minus(0.25).unwrap().eta_minus(), 0.25);
    }

    #[test]
    fn test_scale_by_rprop_with_eta_plus() {
        assert_eq!(ScaleByRprop::new(0.1).unwrap().with_eta_plus(2.0).unwrap().eta_plus(), 2.0);
    }

    #[test]
    fn test_scale_by_rprop_with_eta_plus_invalid() {
        assert!(matches!(
            ScaleByRprop::new(0.1).unwrap().with_eta_plus(0.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`eta_plus` must be positive and finite but got `0`",
        ));
    }

    #[test]
    fn test_scale_by_rprop_with_step_size_bounds() {
        let rprop = ScaleByRprop::new(0.1).unwrap().with_step_size_bounds(0.05, 0.3).unwrap();
        assert_eq!((rprop.minimum_step_size(), rprop.maximum_step_size()), (0.05, 0.3));
        assert!(matches!(
            ScaleByRprop::new(0.1).unwrap().with_step_size_bounds(1.0, 0.5),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`minimum_step_size` must not be greater than `maximum_step_size` but got `1` and `0.5`",
        ));
        assert!(matches!(
            ScaleByRprop::new(0.1).unwrap().with_step_size_bounds(0.0, f64::INFINITY),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`maximum_step_size` must be finite and non-negative but got `inf`",
        ));
    }

    #[test]
    fn test_scale_by_rprop_initialize() {
        assert_eq!(
            state_paths(&ScaleByRprop::new(0.1).unwrap()),
            vec![
                "$.step_sizes[\"bias\"]",
                "$.step_sizes[\"weights\"]",
                "$.previous_updates[\"bias\"]",
                "$.previous_updates[\"weights\"]",
            ],
        );
    }

    #[test]
    fn test_scale_by_rprop_initialize_clips_learning_rate() {
        let parameter = Array::scalar(0.0f32).unwrap();
        let low = ScaleByRprop::new(0.0).unwrap().with_step_size_bounds(0.25, 0.5).unwrap();
        let high = ScaleByRprop::new(1.0).unwrap().with_step_size_bounds(0.25, 0.5).unwrap();
        assert_eq!(low.initialize(&parameter).unwrap().step_sizes(), &Array::scalar(0.25f32).unwrap());
        assert_eq!(high.initialize(&parameter).unwrap().step_sizes(), &Array::scalar(0.5f32).unwrap());
    }

    #[test]
    fn test_scale_by_rprop_update() {
        // Two positive gradients raise the step size to the upper bound, visible on the third update. The reversal
        // cancels both signed steps, giving two zero updates before the lower bound takes effect in the output.
        let rprop = ScaleByRprop::new(0.5)
            .unwrap()
            .with_eta_minus(0.125)
            .unwrap()
            .with_eta_plus(2.0)
            .unwrap()
            .with_step_size_bounds(0.25, 0.75)
            .unwrap();
        let gradients: [&[f32]; 6] = [&[1.0], &[1.0], &[1.0], &[-1.0], &[-1.0], &[-1.0]];
        let (updates, state) = vector_updates_with_state(&rprop, &[0.0], &gradients);
        assert_eq!(updates, vec![vec![0.0], vec![0.5], vec![0.75], vec![0.0], vec![0.0], vec![-0.25]]);

        // The last call returns the pending `-0.25` and stores the larger step `-0.5` for the next call.
        assert_eq!(state.step_sizes()[0], Array::vector(vec![0.5f32]).unwrap());
        assert_eq!(state.previous_updates()[0], Array::vector(vec![-0.5f32]).unwrap());
    }

    #[test]
    fn test_scale_by_rprop_update_compares_signs_of_tiny_values() {
        let size = 2.0f32.powi(-66);
        let tiny = 2.0f32.powi(-99);
        let optimizer = ScaleByRprop::new(size as f64).unwrap().with_step_size_bounds(0.0, 1.0).unwrap();
        let gradients: [&[f32]; 3] = [&[1.0, 1.0, 1.0], &[-tiny, tiny, 0.0], &[0.0, 0.0, 0.0]];
        let (updates, state) = vector_updates_with_state(&optimizer, &[0.0; 3], &gradients);

        // The second step cancels only the reversal. The third releases the enlarged pending step without changing
        // its size because all gradients are zero.
        assert_eq!(updates, vec![vec![0.0; 3], vec![0.0, size, size], vec![0.0, 1.2 * size, 0.0]]);
        assert_eq!(state.step_sizes()[0], Array::vector(vec![0.5 * size, 1.2 * size, size]).unwrap());
        assert_eq!(state.previous_updates()[0], Array::vector(vec![0.0f32; 3]).unwrap());
    }

    #[test]
    fn test_scale_by_rprop_update_reference_trajectory() {
        const RPROP: [[f32; 9]; 4] = [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.05, 0.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.05, 0.0],
        ];

        assert_parity(&parity_updates(&ScaleByRprop::new(0.1).unwrap()), &RPROP);
    }
}
