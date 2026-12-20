//! Use [`ScaleByOptimisticGradient`] to extrapolate from the two most recent gradients in a min-max problem. Place it
//! before the learning rate in a [`Chain`](crate::Chain) so a change in the rate cannot by itself create a difference
//! between consecutive inputs.

use ryft_core::{Add, Mul, Parameter, ParameterPath, Parameterized, Sub};
use ryft_macros::Parameterized;

use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, UpdateContext, ValidationSource,
    filled_statistics, statistic_type, validate_finite, validate_parameters, validate_predicate, validate_statistics,
};

/// Keeps the latest input to [`ScaleByOptimisticGradient`] and records whether a previous gradient is available.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ScaleByOptimisticGradientState<P: Parameter, S: Parameterized<P>> {
    /// Rank-0 Boolean flag that is `true` until the first update completes.
    initial_step: P,

    /// Most recent inputs, with the same nesting and shapes as the parameters.
    previous_gradients: S,
}

impl<P: Parameter, S: Parameterized<P>> ScaleByOptimisticGradientState<P, S> {
    /// Returns a rank-0 Boolean that is `true` only while the first update is pending.
    #[inline]
    pub fn initial_step(&self) -> &P {
        &self.initial_step
    }

    /// Returns the inputs to the most recent step, before extrapolation. These arrays start at zero and have the same
    /// paths and shapes as the parameters.
    #[inline]
    pub fn previous_gradients(&self) -> &S {
        &self.previous_gradients
    }
}

/// Extrapolates from the change in the gradient, following [Mokhtari et al. (2019)](https://arxiv.org/abs/1901.08511).
/// The current gradient contributes `α · g` and its change since the previous step contributes `β · (g − g₋₁)`.
/// Together these give `(α + β) · g − β · g₋₁`.
///
/// The first step returns `α · g`. Both coefficients default to `1`. Each step saves the incoming gradient for the next
/// comparison and returns an update with the gradient data type.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByOptimisticGradient {
    /// Weight `α` on the current gradient.
    alpha: f64,

    /// Weight `β` on the difference between consecutive gradients.
    beta: f64,
}

impl ScaleByOptimisticGradient {
    /// Creates a [`ScaleByOptimisticGradient`] with both coefficients set to `1`. The first gradient passes through
    /// unchanged.
    #[inline]
    pub fn new() -> Self {
        Self { alpha: 1.0, beta: 1.0 }
    }

    /// Weights the current gradient by `alpha` before adding the extrapolation term.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `alpha` is not finite.
    #[inline]
    pub fn with_alpha(mut self, alpha: f64) -> Result<Self, OptimizerError> {
        validate_finite("alpha", alpha)?;
        self.alpha = alpha;
        Ok(self)
    }

    /// Weights the difference between consecutive gradients by `beta`. Set it to zero to disable extrapolation.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta` is not finite.
    #[inline]
    pub fn with_beta(mut self, beta: f64) -> Result<Self, OptimizerError> {
        validate_finite("beta", beta)?;
        self.beta = beta;
        Ok(self)
    }

    /// Returns the weight on the current gradient before extrapolation.
    #[inline]
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Returns the weight on the difference between consecutive gradients.
    #[inline]
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Checks the stored gradients against the validated paths before extrapolating.
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        mut gradients: S,
        mut state: ScaleByOptimisticGradientState<P, S>,
        paths: &[ParameterPath],
    ) -> Result<(S, ScaleByOptimisticGradientState<P, S>), OptimizerError> {
        validate_predicate("initial_step", &state.initial_step, ValidationSource::State)?;
        validate_statistics("previous_gradients", paths, &state.previous_gradients, parameters)?;

        for (output, stored_previous_gradient) in
            gradients.parameters_mut().zip(state.previous_gradients.parameters_mut())
        {
            let data_type = output.r#type().data_type();
            let statistic_type = statistic_type(data_type);
            let previous_gradient_type = stored_previous_gradient.r#type().data_type();
            let gradient = output.convert_to(statistic_type)?;

            let current = Mul::mul(&gradient.fill_like(self.alpha)?, &gradient)?;
            let update = if self.beta == 0.0 {
                current
            } else {
                let previous_gradient = stored_previous_gradient.convert_to(statistic_type)?;
                let beta = gradient.fill_like(self.beta)?;
                let difference = Sub::sub(&gradient, &previous_gradient)?;
                let extrapolated = Add::add(&current, &Mul::mul(&beta, &difference)?)?;
                let extrapolated =
                    if self.beta.abs() < 1.0 || self.alpha.is_sign_negative() != self.beta.is_sign_negative() {
                        // Combining the weights can keep the result finite if the unscaled difference overflows.
                        // Prefer the difference form when it is finite to preserve a small current contribution.
                        let finite = extrapolated.abs()?.less_than(&extrapolated.fill_like(f64::INFINITY)?)?;
                        let combined = Mul::mul(&gradient.fill_like(self.alpha + self.beta)?, &gradient)?;
                        let previous = Mul::mul(&beta, &previous_gradient)?;
                        finite.select(&extrapolated, &Sub::sub(&combined, &previous)?)?
                    } else {
                        extrapolated
                    };
                state.initial_step.select(&current, &extrapolated)?
            };
            *output = update.convert_to(data_type)?;
            *stored_previous_gradient = gradient.convert_to(previous_gradient_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = ScaleByOptimisticGradientState {
            // A Boolean flag compared with itself for inequality gives `false` in the same parameter domain.
            initial_step: state.initial_step.not_equal(&state.initial_step)?,
            previous_gradients: S::from_parameters(structure, state.previous_gradients.into_parameters())?,
        };

        Ok((gradients, state))
    }
}

impl Default for ScaleByOptimisticGradient {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByOptimisticGradient {
    type State<S: Parameterized<P>> = ScaleByOptimisticGradientState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let parameter = parameters.parameters().next().ok_or_else(|| OptimizerError::StructureMismatch {
            message: "`ScaleByOptimisticGradient` requires at least one parameter to create its first step flag".into(),
        })?;

        let zero = parameter.zero_count_like()?;

        // Comparing zero with itself creates a rank-0 Boolean in the parameter domain.
        Ok(ScaleByOptimisticGradientState {
            initial_step: zero.equal(&zero)?,
            previous_gradients: filled_statistics(parameters, 0.0, None)?,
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

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::Array;

    use crate::tests::{assert_parity, parity_updates, state_paths, vector_updates_with_state};

    use super::*;

    #[test]
    fn test_scale_by_optimistic_gradient_new() {
        let optimistic = ScaleByOptimisticGradient::new();
        assert_eq!((optimistic.alpha(), optimistic.beta()), (1.0, 1.0));
        assert_eq!(ScaleByOptimisticGradient::default(), optimistic);
    }

    #[test]
    fn test_scale_by_optimistic_gradient_with_alpha() {
        assert_eq!(ScaleByOptimisticGradient::new().with_alpha(0.5).unwrap().alpha(), 0.5);
    }

    #[test]
    fn test_scale_by_optimistic_gradient_with_alpha_invalid() {
        assert!(matches!(
            ScaleByOptimisticGradient::new().with_alpha(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message }) if message == "`alpha` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_scale_by_optimistic_gradient_with_beta() {
        assert_eq!(ScaleByOptimisticGradient::new().with_beta(2.0).unwrap().beta(), 2.0);
    }

    #[test]
    fn test_scale_by_optimistic_gradient_with_beta_invalid() {
        assert!(matches!(
            ScaleByOptimisticGradient::new().with_beta(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message }) if message == "`beta` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_scale_by_optimistic_gradient_initialize() {
        assert_eq!(
            state_paths(&ScaleByOptimisticGradient::new()),
            vec!["$.initial_step", "$.previous_gradients[\"bias\"]", "$.previous_gradients[\"weights\"]"],
        );
        let parameters = vec![Array::scalar(1.0f32).unwrap()];
        let state = ScaleByOptimisticGradient::new().initialize(&parameters).unwrap();
        assert_eq!(state.initial_step(), &Array::scalar(true).unwrap());
    }

    #[test]
    fn test_scale_by_optimistic_gradient_initialize_without_parameters() {
        assert!(matches!(
            ScaleByOptimisticGradient::new().initialize(&Vec::<Array>::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "`ScaleByOptimisticGradient` requires at least one parameter to create its first \
                               step flag",
        ));
    }

    #[test]
    fn test_scale_by_optimistic_gradient_update() {
        // With `α = 0.5` and `β = 2`, the first gradient `2` gives `0.5 · 2 = 1`. The next gradient `1` gives
        // `0.5 · 1 + 2 · (1 − 2) = −1.5` because the saved input is `2`.
        let optimistic = ScaleByOptimisticGradient::new().with_alpha(0.5).unwrap().with_beta(2.0).unwrap();
        let (updates, state) = vector_updates_with_state(&optimistic, &[0.0], &[&[2.0], &[1.0]]);
        assert_eq!(updates, vec![vec![1.0], vec![-1.5]]);
        assert_eq!(state.initial_step(), &Array::scalar(false).unwrap());
        assert_eq!(state.previous_gradients()[0], Array::vector(vec![1.0f32]).unwrap());
    }

    #[test]
    fn test_scale_by_optimistic_gradient_update_without_extrapolation() {
        // With `β = 0` and `α = 0.5`, each step returns half of its current gradient.
        let optimistic = ScaleByOptimisticGradient::new().with_alpha(0.5).unwrap().with_beta(0.0).unwrap();
        let (updates, state) = vector_updates_with_state(&optimistic, &[0.0], &[&[2.0], &[1.0]]);
        assert_eq!(updates, vec![vec![1.0], vec![0.5]]);
        assert_eq!(state.initial_step(), &Array::scalar(false).unwrap());
        assert_eq!(state.previous_gradients()[0], Array::vector(vec![1.0f32]).unwrap());
    }

    #[test]
    fn test_scale_by_optimistic_gradient_update_preserves_small_alpha() {
        let optimistic = ScaleByOptimisticGradient::new().with_alpha(1e-8).unwrap();
        let (updates, _) = vector_updates_with_state(&optimistic, &[0.0], &[&[1.0], &[1.0]]);
        assert_eq!(updates, vec![vec![1e-8], vec![1e-8]]);
    }

    #[test]
    fn test_scale_by_optimistic_gradient_update_scales_an_overflowing_difference() {
        let optimistic = ScaleByOptimisticGradient::new().with_alpha(0.5).unwrap().with_beta(0.25).unwrap();
        let gradient = 2.0f32.powi(127);
        let (updates, _) = vector_updates_with_state(&optimistic, &[0.0], &[&[gradient], &[-gradient]]);
        assert_eq!(updates, vec![vec![gradient / 2.0], vec![-gradient]]);
    }

    #[test]
    fn test_scale_by_optimistic_gradient_update_combines_opposing_weights() {
        let optimistic = ScaleByOptimisticGradient::new().with_alpha(-1.0).unwrap();
        let (updates, _) = vector_updates_with_state(&optimistic, &[0.0], &[&[f32::MAX], &[-f32::MAX]]);
        assert_eq!(updates, vec![vec![-f32::MAX], vec![-f32::MAX]]);
    }

    #[test]
    fn test_scale_by_optimistic_gradient_update_rejects_an_invalid_initial_step() {
        let optimistic = ScaleByOptimisticGradient::new().with_beta(0.0).unwrap();
        let parameters = Array::scalar(1.0f32).unwrap();
        let mut state = optimistic.initialize(&parameters).unwrap();
        state.initial_step = Array::vector(vec![true]).unwrap();
        assert!(matches!(
            optimistic.update(&parameters, parameters.clone(), state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `initial_step` to be a rank-0 Boolean array but got `bool[1]`",
        ));
    }

    #[test]
    fn test_scale_by_optimistic_gradient_update_reference_trajectory() {
        const OPTIMISTIC_CONFIGURED: [[f32; 9]; 4] = [
            [0.04999999, -0.09999998, 0.15, 0.19999996, -0.04999999, 0.09999998, -0.15, 0.24999997, -0.3],
            [-0.14500001, 0.485, -0.110000014, -0.060000032, 0.47000003, -0.68, 0.37, -0.65999997, 0.935],
            [0.43, -0.32999998, -0.34, -0.35500002, -0.17500001, 0.905, 0.24499997, 0.68, -0.41],
            [0.01999998, 0.275, -0.29499996, 0.25, -0.43, -0.295, -0.78499997, -0.060000032, 0.47000003],
        ];

        let optimistic = ScaleByOptimisticGradient::new().with_alpha(0.5).unwrap().with_beta(0.8).unwrap();
        assert_parity(&parity_updates(&optimistic), &OPTIMISTIC_CONFIGURED);
    }
}
