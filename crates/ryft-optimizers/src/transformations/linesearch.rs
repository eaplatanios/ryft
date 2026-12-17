//! Line searches, which scale the updates by a step size that decreases the objective sufficiently.
//!
//! [`ScaleByBacktrackingLinesearch`] tries decreasing step sizes until the objective decreases sufficiently (i.e., the
//! Armijo criterion). [`ScaleByZoomLinesearch`] brackets and then narrows an interval of step sizes to find one that
//! also satisfies the curvature condition. Together these are the strong Wolfe conditions. Both searches compare
//! objective values and slopes in `f64` when any parameter is `f64` and in `f32` otherwise.
//!
//! The objective in [`UpdateArguments`] accepts parameters with leaves of type `P`. It cannot accept the tracers that
//! `ryft-core` uses for the body of a staged loop, so both searches unroll their loops to the maximum number of
//! iterations. Every iteration evaluates the objective, even after the search has finished. Array selections preserve
//! the result of the completed search through the remaining iterations.

use ryft_core::{Add, ComparisonDirection, DataType, Div, Mul, Neg, Not, Parameter, Parameterized, Sub};

use crate::macros::parameterized_state;
use crate::{
    Optimizer, OptimizerError, OptimizerValue, UpdateArguments, apply_update, convert_to, filled_statistics,
    initial_count, inner_product, statistic_data_type, validate_non_negative, validate_parameters, validate_positive,
    validate_scalar, validate_structure,
};

// TODO(eaplatanios): Review this module.

/// Information about the last search of [`ScaleByBacktrackingLinesearch`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, ryft_macros::Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct BacktrackingLinesearchInfo<P: Parameter> {
    /// Rank-0 `i32` array that holds the number of step sizes that the last search tried.
    linesearch_step_count: P,

    /// Rank-0 array that holds the error of the sufficient decrease criterion at the step size that the last search
    /// tried. The search succeeds when this error is at most the absolute tolerance.
    decrease_error: P,
}

impl<P: Parameter> BacktrackingLinesearchInfo<P> {
    /// Returns the rank-0 `i32` array that holds the number of step sizes that the last search tried.
    #[inline]
    pub fn linesearch_step_count(&self) -> &P {
        &self.linesearch_step_count
    }

    /// Returns the rank-0 array that holds the error of the sufficient decrease criterion at the end of the last
    /// search.
    #[inline]
    pub fn decrease_error(&self) -> &P {
        &self.decrease_error
    }
}

/// State of [`ScaleByBacktrackingLinesearch`]. Except for the step count, its rank-0 arrays use `f64` if any parameter
/// uses `f64` and `f32` otherwise.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ryft_macros::Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct ScaleByBacktrackingLinesearchState<P: Parameter> {
    /// Rank-0 array that holds the learning rate that the last search found, which is `1` initially.
    learning_rate: P,

    /// Rank-0 array that holds the value of the objective at the step size that the last search ended with, which is
    /// infinite initially.
    value: P,

    /// Information about the last search.
    info: BacktrackingLinesearchInfo<P>,
}

impl<P: Parameter> ScaleByBacktrackingLinesearchState<P> {
    /// Returns the rank-0 array that holds the learning rate that the last search found.
    #[inline]
    pub fn learning_rate(&self) -> &P {
        &self.learning_rate
    }

    /// Returns the rank-0 array that holds the value of the objective at the step size that the last search ended with.
    #[inline]
    pub fn value(&self) -> &P {
        &self.value
    }

    /// Returns the information about the last search.
    #[inline]
    pub fn info(&self) -> &BacktrackingLinesearchInfo<P> {
        &self.info
    }
}

/// Transformation that scales the updates `u` by a learning rate `η` chosen by backtracking. At the parameters `w`, the
/// search tests the Armijo criterion `f(w + η · u) ≤ (1 + δ) · f(w) + η · c · ⟨u, ∇f(w)⟩ + ε`, where `c` is the slope
/// relative tolerance, `δ` is the relative tolerance, and `ε` is the absolute tolerance. The updates should give a
/// descent direction (i.e., `⟨u, ∇f(w)⟩ < 0`), such as the negated gradients.
///
/// The search multiplies the previous learning rate by the increase factor and clips it at the maximum learning rate.
/// It then multiplies the learning rate by the decrease factor until the criterion holds or it has tried `1 +
/// maximum_backtracking_steps` learning rates. If the last trial has a non-finite value or decrease error, the search
/// returns a zero step, retains the current objective value, and starts the next search from the initial guess.
///
/// The update requires the `value`, `gradients`, and `objective` arguments of [`UpdateArguments`]. It uses the value
/// and gradients at the current parameters and evaluates only the objective at each trial point, so the state stores no
/// gradient for reuse in the next update. The search is unrolled (refer to the [module documentation](self)), so every
/// update evaluates the objective `1 + maximum_backtracking_steps` times.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByBacktrackingLinesearch {
    /// Maximum number of times that the learning rate is decreased.
    maximum_backtracking_steps: usize,

    /// Relative tolerance `c` with respect to the slope `⟨u, ∇f(w)⟩`.
    slope_relative_tolerance: f64,

    /// Factor by which the learning rate is decreased.
    decrease_factor: f64,

    /// Factor by which the learning rate of the previous search is increased to start the next one.
    increase_factor: f64,

    /// Maximum learning rate from which a search starts.
    maximum_learning_rate: f64,

    /// Absolute tolerance `ε` of the criterion.
    absolute_tolerance: f64,

    /// Relative tolerance `δ` of the criterion.
    relative_tolerance: f64,
}

impl ScaleByBacktrackingLinesearch {
    /// Creates a new [`ScaleByBacktrackingLinesearch`] that decreases the learning rate at most
    /// `maximum_backtracking_steps` times, with the slope relative tolerance `c = 1e-4`, the decrease factor `0.8`, the
    /// increase factor `1.5`, the maximum learning rate `1`, and no absolute or relative tolerance.
    #[inline]
    pub fn new(maximum_backtracking_steps: usize) -> Self {
        Self {
            maximum_backtracking_steps,
            slope_relative_tolerance: 1e-4,
            decrease_factor: 0.8,
            increase_factor: 1.5,
            maximum_learning_rate: 1.0,
            absolute_tolerance: 0.0,
            relative_tolerance: 0.0,
        }
    }

    /// Returns this transformation with `slope_relative_tolerance` as the relative tolerance `c` with respect to the
    /// slope.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `slope_relative_tolerance` is negative or not finite.
    pub fn with_slope_relative_tolerance(mut self, slope_relative_tolerance: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("slope_relative_tolerance", slope_relative_tolerance)?;
        self.slope_relative_tolerance = slope_relative_tolerance;
        Ok(self)
    }

    /// Returns this transformation with `decrease_factor` as the factor by which it decreases the learning rate.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `decrease_factor` is not positive and finite.
    pub fn with_decrease_factor(mut self, decrease_factor: f64) -> Result<Self, OptimizerError> {
        validate_positive("decrease_factor", decrease_factor)?;
        self.decrease_factor = decrease_factor;
        Ok(self)
    }

    /// Returns this transformation with `increase_factor` as the factor by which it increases the learning rate of the
    /// previous search to start the next one. `1` starts every search from the previous learning rate, and infinity
    /// starts every search from the maximum learning rate.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `increase_factor` is not positive or is NaN.
    pub fn with_increase_factor(mut self, increase_factor: f64) -> Result<Self, OptimizerError> {
        if increase_factor.is_nan() || increase_factor <= 0.0 {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!("`increase_factor` must be positive but got `{increase_factor}`"),
            });
        }
        self.increase_factor = increase_factor;
        Ok(self)
    }

    /// Returns this transformation with `maximum_learning_rate` as the maximum learning rate from which it starts a
    /// search.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `maximum_learning_rate` is not positive and finite.
    pub fn with_maximum_learning_rate(mut self, maximum_learning_rate: f64) -> Result<Self, OptimizerError> {
        validate_positive("maximum_learning_rate", maximum_learning_rate)?;
        self.maximum_learning_rate = maximum_learning_rate;
        Ok(self)
    }

    /// Returns this transformation with `absolute_tolerance` as the absolute tolerance `ε` of its criterion.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `absolute_tolerance` is negative or not finite.
    pub fn with_absolute_tolerance(mut self, absolute_tolerance: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("absolute_tolerance", absolute_tolerance)?;
        self.absolute_tolerance = absolute_tolerance;
        Ok(self)
    }

    /// Returns this transformation with `relative_tolerance` as the relative tolerance `δ` of its criterion.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `relative_tolerance` is negative or not finite.
    pub fn with_relative_tolerance(mut self, relative_tolerance: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("relative_tolerance", relative_tolerance)?;
        self.relative_tolerance = relative_tolerance;
        Ok(self)
    }

    /// Returns the maximum number of times that this transformation decreases the learning rate in one search.
    #[inline]
    pub fn maximum_backtracking_steps(&self) -> usize {
        self.maximum_backtracking_steps
    }

    /// Returns the relative tolerance `c` of this transformation with respect to the slope.
    #[inline]
    pub fn slope_relative_tolerance(&self) -> f64 {
        self.slope_relative_tolerance
    }

    /// Returns the factor by which this transformation decreases the learning rate.
    #[inline]
    pub fn decrease_factor(&self) -> f64 {
        self.decrease_factor
    }

    /// Returns the factor by which this transformation increases the learning rate of the previous search.
    #[inline]
    pub fn increase_factor(&self) -> f64 {
        self.increase_factor
    }

    /// Returns the maximum learning rate from which this transformation starts a search.
    #[inline]
    pub fn maximum_learning_rate(&self) -> f64 {
        self.maximum_learning_rate
    }

    /// Returns the absolute tolerance `ε` of the criterion of this transformation.
    #[inline]
    pub fn absolute_tolerance(&self) -> f64 {
        self.absolute_tolerance
    }

    /// Returns the relative tolerance `δ` of the criterion of this transformation.
    #[inline]
    pub fn relative_tolerance(&self) -> f64 {
        self.relative_tolerance
    }

    /// Returns the error `max(f(w + η · u) - (1 + δ) · f(w) - η · c · s, 0)` of the sufficient decrease criterion for
    /// the learning rate `η`, the slope `s`, the value `f(w)`, and the new value `f(w + η · u)`. Non-finite differences
    /// give an infinite error.
    fn decrease_error<P: OptimizerValue>(
        &self,
        learning_rate: &P,
        slope: &P,
        value: &P,
        new_value: &P,
    ) -> Result<P, OptimizerError> {
        let relative_value = Mul::mul(&value.fill_like(1.0 + self.relative_tolerance)?, value)?;
        let slope_term =
            Mul::mul(&Mul::mul(learning_rate, &learning_rate.fill_like(self.slope_relative_tolerance)?)?, slope)?;
        let error = Sub::sub(&Sub::sub(new_value, &relative_value)?, &slope_term)?;
        search_error(&error)
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByBacktrackingLinesearch {
    type State<S: Parameterized<P>> = ScaleByBacktrackingLinesearchState<P>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let (count, scalar) = initial_scalars("ScaleByBacktrackingLinesearch", parameters)?;
        Ok(ScaleByBacktrackingLinesearchState {
            learning_rate: scalar.fill_like(1f64)?,
            value: scalar.fill_like(f64::INFINITY)?,
            info: BacktrackingLinesearchInfo {
                linesearch_step_count: count,
                decrease_error: scalar.fill_like(f64::INFINITY)?,
            },
        })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let name = "ScaleByBacktrackingLinesearch";
        let value = arguments.validate_value(name)?;
        let objective_gradients = arguments.validate_gradients(name)?;
        let objective = arguments.validate_objective(name)?;
        let paths = validate_parameters(&gradients, parameters)?;
        validate_structure("gradients", &paths, objective_gradients)?;

        let data_type = state.learning_rate.r#type().data_type();
        let structure = gradients.parameter_structure();
        let updates = gradients.into_parameters().collect::<Vec<_>>();
        let objective_gradients = objective_gradients.parameters().cloned().collect::<Vec<_>>();
        let slope = convert_to(&inner_product("slope", &updates, &objective_gradients)?, data_type)?;
        let value = convert_to(value, data_type)?;

        // A domain error returns a zero step. Reusing that zero would prevent any subsequent search from moving.
        let maximum = state.learning_rate.fill_like(self.maximum_learning_rate)?;
        let previous = positive_guess(&state.learning_rate)?;
        let mut learning_rate = Mul::mul(&previous.fill_like(self.increase_factor)?, &previous)?.min(&maximum)?;
        let mut new_value = value.clone();
        let mut decrease_error = value.fill_like(f64::INFINITY)?;
        let mut steps = state.info.linesearch_step_count.fill_like(0i32)?;
        let absolute_tolerance = decrease_error.fill_like(self.absolute_tolerance)?;

        for iteration in 0..=self.maximum_backtracking_steps {
            let active = decrease_error.compare(&absolute_tolerance, ComparisonDirection::GreaterThan)?;
            if iteration > 0 {
                let smaller = Mul::mul(&learning_rate.fill_like(self.decrease_factor)?, &learning_rate)?;
                learning_rate = active.select(&smaller, &learning_rate)?;
            }

            let candidate = trial_parameters(parameters, &updates, &learning_rate)?;
            let candidate_value = objective(&candidate)?;
            validate_scalar("objective", &candidate_value)?;
            let candidate_value = convert_to(&candidate_value, data_type)?;
            let candidate_error = self.decrease_error(&learning_rate, &slope, &value, &candidate_value)?;

            new_value = active.select(&candidate_value, &new_value)?;
            decrease_error = active.select(&candidate_error, &decrease_error)?;
            steps = active.select(&Add::add(&steps, &steps.fill_like(1i32)?)?, &steps)?;
        }

        let infinite = decrease_error.compare(&decrease_error.fill_like(f64::INFINITY)?, ComparisonDirection::Equal)?;
        let learning_rate = infinite.select(&learning_rate.fill_like(0f64)?, &learning_rate)?;
        let new_value = infinite.select(&value, &new_value)?;
        let updates = scale_updates(updates, &learning_rate)?;
        let state = ScaleByBacktrackingLinesearchState {
            learning_rate,
            value: new_value,
            info: BacktrackingLinesearchInfo { linesearch_step_count: steps, decrease_error },
        };
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

/// Strategy for choosing the first step size that [`ScaleByZoomLinesearch`] tries.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum InitialGuessStrategy {
    /// Starts every search from the step size `1`, which suits quasi-Newton directions (e.g., those of L-BFGS).
    One,

    /// Starts from the previous step size, or `1` after a zero step.
    Keep,
}

/// Information about the last search of [`ScaleByZoomLinesearch`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, ryft_macros::Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct ZoomLinesearchInfo<P: Parameter> {
    /// Rank-0 `i32` array that holds the number of step sizes that the last search tried.
    linesearch_step_count: P,

    /// Rank-0 array that holds the error of the sufficient decrease criterion at the step size that the last search
    /// ended with.
    decrease_error: P,

    /// Rank-0 array that holds the error of the curvature criterion at the step size that the last search ended with.
    curvature_error: P,
}

impl<P: Parameter> ZoomLinesearchInfo<P> {
    /// Returns the rank-0 `i32` array that holds the number of step sizes that the last search tried.
    #[inline]
    pub fn linesearch_step_count(&self) -> &P {
        &self.linesearch_step_count
    }

    /// Returns the rank-0 array that holds the error of the sufficient decrease criterion at the end of the last
    /// search.
    #[inline]
    pub fn decrease_error(&self) -> &P {
        &self.decrease_error
    }

    /// Returns the rank-0 array that holds the error of the curvature criterion at the end of the last search.
    #[inline]
    pub fn curvature_error(&self) -> &P {
        &self.curvature_error
    }
}

parameterized_state! {
    /// State of [`ScaleByZoomLinesearch`]. Except for the step count, its rank-0 statistics use `f64` if any parameter
    /// uses `f64` and `f32` otherwise. Its gradients have the structure `S` of the parameters.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ScaleByZoomLinesearchState<P, S> with family ScaleByZoomLinesearchStateFamily {
        /// Rank-0 array that holds the learning rate that the last search found, which is `1` initially.
        learning_rate: P,

        /// Rank-0 array that holds the value of the objective at the learning rate that the last search found, which is
        /// infinite initially.
        value: P,

        /// Gradients of the objective at the learning rate that the last search found, which are zero initially.
        gradients: S,

        /// Information about the last search.
        info: ZoomLinesearchInfo<P>,
    }
}

impl<P: Parameter, S> ScaleByZoomLinesearchState<P, S> {
    /// Returns the rank-0 array that holds the learning rate that the last search found.
    #[inline]
    pub fn learning_rate(&self) -> &P {
        &self.learning_rate
    }

    /// Returns the rank-0 array that holds the value of the objective at the learning rate that the last search found.
    #[inline]
    pub fn value(&self) -> &P {
        &self.value
    }

    /// Returns the gradients of the objective at the step size that the last search found. For a deterministic
    /// objective, callers can reuse these gradients and [`Self::value`] when the next parameters match the evaluated
    /// trial point.
    #[inline]
    pub fn gradients(&self) -> &S {
        &self.gradients
    }

    /// Returns the information about the last search.
    #[inline]
    pub fn info(&self) -> &ZoomLinesearchInfo<P> {
        &self.info
    }
}

/// Transformation that scales the updates `u` by a learning rate `η` chosen with the zoom line search in Algorithms 3.5
/// and 3.6 of [Nocedal and Wright (2006)](https://doi.org/10.1007/978-0-387-40065-5). The search increases the step
/// size until it brackets an interval containing an acceptable step size. It then narrows that interval with
/// safeguarded cubic or quadratic interpolation or with bisection.
///
/// At parameters `w`, let `s(η) = ⟨∇f(w + η · u), u⟩` be the slope along the updates. The strong Wolfe conditions
/// require sufficient decrease `f(w + η · u) ≤ f(w) + c₁ · η · s(0)` and bounded curvature `|s(η)| ≤ c₂ · |s(0)|`, up
/// to the configured tolerance. The search also accepts the approximate decrease condition of [Hager and Zhang
/// (2006)](https://doi.org/10.1145/1132973.1132979) to allow for rounding near the minimum, with a relative tolerance
/// of `1e-6` by default. If the search fails, it falls back to the best step size that decreased the objective
/// sufficiently. If no such step exists, it uses the last trial unless its value or slope is non-finite, in which case
/// it keeps the current parameters. The defaults are `c₁ = 1e-4`, `c₂ = 0.9`, the increase factor `2`, no maximum
/// learning rate, the tolerance `0`, the interval precision `1e-5`, and [`InitialGuessStrategy::Keep`].
///
/// The update requires `value`, `gradients`, and `value_and_gradient_function` in [`UpdateArguments`]. The state
/// records the value and gradients at the chosen step size (refer to [`ScaleByZoomLinesearchState::gradients`]). The
/// search is unrolled (refer to the [module documentation](self)), so every update evaluates the objective and its
/// gradients `maximum_linesearch_steps` times. Each iteration evaluates one step size, computes both the bracketing and
/// zooming updates from that evaluation, and selects the one for the current phase.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByZoomLinesearch {
    /// Maximum number of step sizes that a search tries.
    maximum_linesearch_steps: usize,

    /// Maximum learning rate, or [`None`] if the step size is not bounded.
    maximum_learning_rate: Option<f64>,

    /// Tolerance of the errors of the conditions.
    tolerance: f64,

    /// Factor by which the step size is increased while the interval is searched for.
    increase_factor: f64,

    /// Relative tolerance `c₁` with respect to the slope in the sufficient decrease condition.
    slope_relative_tolerance: f64,

    /// Relative tolerance `c₂` with respect to the slope in the curvature condition.
    curvature_relative_tolerance: f64,

    /// Relative tolerance of the approximate sufficient decrease condition, or [`None`] if it is not used.
    approximate_decrease_relative_tolerance: Option<f64>,

    /// Length of the interval below which the search is considered to have failed.
    stepsize_precision: f64,

    /// Strategy for the first step size of every search.
    initial_guess_strategy: InitialGuessStrategy,
}

impl ScaleByZoomLinesearch {
    /// Creates a new [`ScaleByZoomLinesearch`] that tries at most `maximum_linesearch_steps` step sizes per search,
    /// with default values for all other hyperparameters.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `maximum_linesearch_steps` is zero.
    pub fn new(maximum_linesearch_steps: usize) -> Result<Self, OptimizerError> {
        if maximum_linesearch_steps == 0 {
            return Err(OptimizerError::InvalidConfiguration {
                message: "`maximum_linesearch_steps` must be positive but got `0`".to_string(),
            });
        }
        Ok(Self {
            maximum_linesearch_steps,
            maximum_learning_rate: None,
            tolerance: 0.0,
            increase_factor: 2.0,
            slope_relative_tolerance: 1e-4,
            curvature_relative_tolerance: 0.9,
            approximate_decrease_relative_tolerance: Some(1e-6),
            stepsize_precision: 1e-5,
            initial_guess_strategy: InitialGuessStrategy::Keep,
        })
    }

    /// Returns this transformation with `maximum_learning_rate` as its maximum learning rate, or without one when it is
    /// [`None`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `maximum_learning_rate` is not positive and finite.
    pub fn with_maximum_learning_rate(mut self, maximum_learning_rate: Option<f64>) -> Result<Self, OptimizerError> {
        if let Some(maximum_learning_rate) = maximum_learning_rate {
            validate_positive("maximum_learning_rate", maximum_learning_rate)?;
        }
        self.maximum_learning_rate = maximum_learning_rate;
        Ok(self)
    }

    /// Returns this transformation with `tolerance` as the tolerance of the errors of its conditions.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `tolerance` is negative or not finite.
    pub fn with_tolerance(mut self, tolerance: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("tolerance", tolerance)?;
        self.tolerance = tolerance;
        Ok(self)
    }

    /// Returns this transformation with `increase_factor` as the factor by which it increases the step size while it
    /// searches for an interval.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `increase_factor` is not positive and finite.
    pub fn with_increase_factor(mut self, increase_factor: f64) -> Result<Self, OptimizerError> {
        validate_positive("increase_factor", increase_factor)?;
        self.increase_factor = increase_factor;
        Ok(self)
    }

    /// Returns this transformation with `slope_relative_tolerance` as the relative tolerance `c₁` of its sufficient
    /// decrease condition.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `slope_relative_tolerance` is negative or not finite.
    pub fn with_slope_relative_tolerance(mut self, slope_relative_tolerance: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("slope_relative_tolerance", slope_relative_tolerance)?;
        self.slope_relative_tolerance = slope_relative_tolerance;
        Ok(self)
    }

    /// Returns this transformation with `curvature_relative_tolerance` as the relative tolerance `c₂` of its curvature
    /// condition.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `curvature_relative_tolerance` is negative or not finite.
    pub fn with_curvature_relative_tolerance(
        mut self,
        curvature_relative_tolerance: f64,
    ) -> Result<Self, OptimizerError> {
        validate_non_negative("curvature_relative_tolerance", curvature_relative_tolerance)?;
        self.curvature_relative_tolerance = curvature_relative_tolerance;
        Ok(self)
    }

    /// Returns this transformation with `approximate_decrease_relative_tolerance` as the relative tolerance of its
    /// approximate sufficient decrease condition, or without that condition when it is [`None`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when the tolerance is negative or not finite.
    pub fn with_approximate_decrease_relative_tolerance(
        mut self,
        approximate_decrease_relative_tolerance: Option<f64>,
    ) -> Result<Self, OptimizerError> {
        if let Some(tolerance) = approximate_decrease_relative_tolerance {
            validate_non_negative("approximate_decrease_relative_tolerance", tolerance)?;
        }
        self.approximate_decrease_relative_tolerance = approximate_decrease_relative_tolerance;
        Ok(self)
    }

    /// Returns this transformation with `stepsize_precision` as the length of the interval below which a search is
    /// considered to have failed.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `stepsize_precision` is negative or not finite.
    pub fn with_stepsize_precision(mut self, stepsize_precision: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("stepsize_precision", stepsize_precision)?;
        self.stepsize_precision = stepsize_precision;
        Ok(self)
    }

    /// Returns this transformation with `initial_guess_strategy` as the strategy for the first step size of every
    /// search.
    #[inline]
    pub fn with_initial_guess_strategy(mut self, initial_guess_strategy: InitialGuessStrategy) -> Self {
        self.initial_guess_strategy = initial_guess_strategy;
        self
    }

    /// Returns the maximum number of step sizes that a search of this transformation tries.
    #[inline]
    pub fn maximum_linesearch_steps(&self) -> usize {
        self.maximum_linesearch_steps
    }

    /// Returns the maximum learning rate of this transformation, if any.
    #[inline]
    pub fn maximum_learning_rate(&self) -> Option<f64> {
        self.maximum_learning_rate
    }

    /// Returns the tolerance of the errors of the conditions of this transformation.
    #[inline]
    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// Returns the factor by which this transformation increases the step size while it searches for an interval.
    #[inline]
    pub fn increase_factor(&self) -> f64 {
        self.increase_factor
    }

    /// Returns the relative tolerance `c₁` of the sufficient decrease condition of this transformation.
    #[inline]
    pub fn slope_relative_tolerance(&self) -> f64 {
        self.slope_relative_tolerance
    }

    /// Returns the relative tolerance `c₂` of the curvature condition of this transformation.
    #[inline]
    pub fn curvature_relative_tolerance(&self) -> f64 {
        self.curvature_relative_tolerance
    }

    /// Returns the relative tolerance of the approximate sufficient decrease condition of this transformation, if any.
    #[inline]
    pub fn approximate_decrease_relative_tolerance(&self) -> Option<f64> {
        self.approximate_decrease_relative_tolerance
    }

    /// Returns the length of the interval below which a search of this transformation is considered to have failed.
    #[inline]
    pub fn stepsize_precision(&self) -> f64 {
        self.stepsize_precision
    }

    /// Returns the strategy for the first step size of every search of this transformation.
    #[inline]
    pub fn initial_guess_strategy(&self) -> InitialGuessStrategy {
        self.initial_guess_strategy
    }

    /// Returns the error of the sufficient decrease condition at `stepsize` using the objective `value` and `slope`
    /// there and the corresponding `initial_value` and `initial_slope` at step size `0`.
    fn decrease_error<P: OptimizerValue>(
        &self,
        stepsize: &P,
        value: &P,
        slope: &P,
        initial_value: &P,
        initial_slope: &P,
    ) -> Result<P, OptimizerError> {
        let slope_term =
            Mul::mul(&Mul::mul(&stepsize.fill_like(self.slope_relative_tolerance)?, stepsize)?, initial_slope)?;
        let mut error = Sub::sub(&Sub::sub(value, initial_value)?, &slope_term)?;

        // The approximate test can replace the usual decrease test only if both the slope and the value satisfy their
        // bounds.
        if let Some(tolerance) = self.approximate_decrease_relative_tolerance {
            let approximate_error = Sub::sub(
                slope,
                &Mul::mul(&slope.fill_like(2.0 * self.slope_relative_tolerance - 1.0)?, initial_slope)?,
            )?;
            let value_difference = Sub::sub(
                &Sub::sub(value, initial_value)?,
                &Mul::mul(&value.fill_like(tolerance)?, &initial_value.abs()?)?,
            )?;
            error = approximate_error.max(&value_difference)?.min(&error)?;
        }
        search_error(&error)
    }

    /// Returns the error of the curvature condition for the trial `slope` and the `initial_slope` at step size `0`.
    fn curvature_error<P: OptimizerValue>(&self, slope: &P, initial_slope: &P) -> Result<P, OptimizerError> {
        let error = Sub::sub(
            &slope.abs()?,
            &Mul::mul(&slope.fill_like(self.curvature_relative_tolerance)?, &initial_slope.abs()?)?,
        )?;
        search_error(&error)
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByZoomLinesearch {
    type State<S: Parameterized<P>> = ScaleByZoomLinesearchState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let (count, scalar) = initial_scalars("ScaleByZoomLinesearch", parameters)?;
        Ok(ScaleByZoomLinesearchState {
            learning_rate: scalar.fill_like(1f64)?,
            value: scalar.fill_like(f64::INFINITY)?,
            gradients: filled_statistics(parameters, 0.0, None)?,
            info: ZoomLinesearchInfo {
                linesearch_step_count: count,
                decrease_error: scalar.fill_like(f64::INFINITY)?,
                curvature_error: scalar.fill_like(f64::INFINITY)?,
            },
        })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let name = "ScaleByZoomLinesearch";
        let value = arguments.validate_value(name)?;
        let objective_gradients = arguments.validate_gradients(name)?;
        let value_and_gradient_function = arguments.validate_value_and_gradient_function(name)?;
        let paths = validate_parameters(&gradients, parameters)?;
        validate_structure("gradients", &paths, objective_gradients)?;
        validate_structure("gradients", &paths, &state.gradients)?;

        let data_type = state.learning_rate.r#type().data_type();
        let structure = gradients.parameter_structure();
        let updates = gradients.into_parameters().collect::<Vec<_>>();
        let mut initial_gradients = objective_gradients.parameters().cloned().collect::<Vec<_>>();
        let initial_slope = convert_to(&inner_product("slope", &updates, &initial_gradients)?, data_type)?;
        for (gradient, stored) in initial_gradients.iter_mut().zip(state.gradients.parameters()) {
            *gradient = convert_to(gradient, stored.r#type().data_type())?;
        }

        let initial_value = convert_to(value, data_type)?;
        let zero = initial_value.fill_like(0f64)?;
        let infinity = zero.fill_like(f64::INFINITY)?;
        let tolerance = zero.fill_like(self.tolerance)?;
        let stepsize_guess = match self.initial_guess_strategy {
            InitialGuessStrategy::One => zero.fill_like(1f64)?,
            InitialGuessStrategy::Keep => positive_guess(&state.learning_rate)?,
        };

        // Only the interval and the previous trial determine the next step. Keep the best result separately so that
        // each iteration needs just one selection over the full gradient structure.
        let mut previous_stepsize = zero.clone();
        let mut previous_value = initial_value.clone();
        let mut previous_slope = initial_slope.clone();
        let mut interval = ZoomInterval::new(&zero, &initial_value, &initial_slope);
        let steps = state.info.linesearch_step_count.fill_like(0i32)?;
        let mut active = steps.compare(&steps, ComparisonDirection::Equal)?;
        let mut bracketed = Not::not(&active)?;

        let mut result = ScaleByZoomLinesearchState {
            learning_rate: zero.clone(),
            value: initial_value.clone(),
            gradients: initial_gradients,
            info: ZoomLinesearchInfo {
                linesearch_step_count: steps,
                decrease_error: zero.clone(),
                curvature_error: self.curvature_error(&initial_slope, &initial_slope)?,
            },
        };

        for iteration in 0..self.maximum_linesearch_steps {
            // Increase the trial step until the interval brackets an acceptable step.
            let mut search_stepsize = if iteration == 0 {
                stepsize_guess.clone()
            } else {
                Mul::mul(&zero.fill_like(self.increase_factor)?, &previous_stepsize)?
            };
            let maximum_reached = if let Some(maximum) = self.maximum_learning_rate {
                let maximum = zero.fill_like(maximum)?;
                let reached = search_stepsize.compare(&maximum, ComparisonDirection::GreaterThanOrEqual)?;
                search_stepsize = search_stepsize.min(&maximum)?;
                Some(reached)
            } else {
                None
            };

            // Once bracketed, interpolate within the interval. Inactive iterations reevaluate the chosen point.
            let trial = if iteration == 0 {
                search_stepsize
            } else {
                bracketed.select(&interval.middle()?, &search_stepsize)?
            };
            let stepsize = active.select(&trial, &result.learning_rate)?;
            let candidate = trial_parameters(parameters, &updates, &stepsize)?;
            let (new_value, new_gradients) = value_and_gradient_function(&candidate)?;
            validate_scalar("objective", &new_value)?;
            validate_structure("gradients", &paths, &new_gradients)?;

            let new_value = convert_to(&new_value, data_type)?;
            let new_gradients = new_gradients.into_parameters().collect::<Vec<_>>();
            let new_slope = convert_to(&inner_product("slope", &updates, &new_gradients)?, data_type)?;
            let decrease_error =
                self.decrease_error(&stepsize, &new_value, &new_slope, &initial_value, &initial_slope)?;
            let curvature_error = self.curvature_error(&new_slope, &initial_slope)?;
            let finite = decrease_error.max(&curvature_error)?.compare(&infinity, ComparisonDirection::LessThan)?;
            let sufficient = finite.and(&decrease_error.compare(&tolerance, ComparisonDirection::LessThanOrEqual)?)?;
            let satisfied =
                sufficient.and(&curvature_error.compare(&tolerance, ComparisonDirection::LessThanOrEqual)?)?;

            // Both phases keep the lowest objective that satisfies sufficient decrease. A successful trial takes
            // precedence. If no trial was safe, keep the last finite trial or the initial point on a domain error.
            let no_safe_step = result.learning_rate.compare(&zero, ComparisonDirection::Equal)?;
            let better = new_value.compare(&result.value, ComparisonDirection::LessThan)?;
            let improve = sufficient.and(&no_safe_step.or(&better)?)?;
            let last = iteration + 1 == self.maximum_linesearch_steps;
            let mut take = satisfied.or(&improve)?;
            if last {
                take = take.or(&no_safe_step.and(&finite)?)?;
            }

            let take = active.and(&take)?;
            result.learning_rate = take.select(&stepsize, &result.learning_rate)?;
            result.value = take.select(&new_value, &result.value)?;
            result.info.decrease_error = take.select(&decrease_error, &result.info.decrease_error)?;
            result.info.curvature_error = take.select(&curvature_error, &result.info.curvature_error)?;
            let steps = &result.info.linesearch_step_count;
            result.info.linesearch_step_count = active.select(&Add::add(steps, &steps.fill_like(1i32)?)?, steps)?;
            for (gradient, best) in new_gradients.iter().zip(&mut result.gradients) {
                let gradient = convert_to(gradient, best.r#type().data_type())?;
                *best = take.select(&gradient, best)?;
            }
            if last {
                break;
            }

            // A failed decrease or a change of slope brackets an interval between the previous and current trials.
            let rejected = Not::not(&sufficient)?;
            let high_is_trial = if iteration == 0 {
                rejected.clone()
            } else {
                rejected.or(&new_value.compare(&previous_value, ComparisonDirection::GreaterThanOrEqual)?)?
            };
            let low_is_trial =
                new_slope.compare(&zero, ComparisonDirection::GreaterThanOrEqual)?.and(&Not::not(&high_is_trial)?)?;
            let found = high_is_trial.or(&low_is_trial)?;

            let low = low_is_trial.select(&stepsize, &previous_stepsize)?;
            let value_low = low_is_trial.select(&new_value, &previous_value)?;
            let bracket = ZoomInterval {
                cubic_reference: low.clone(),
                value_cubic_reference: value_low.clone(),
                low,
                value_low,
                slope_low: low_is_trial.select(&new_slope, &previous_slope)?,
                high: low_is_trial.select(&previous_stepsize, &stepsize)?,
                value_high: low_is_trial.select(&previous_value, &new_value)?,
            };

            // Stop zooming once a safe step is available and further refinement cannot improve the precision.
            let width = Sub::sub(&interval.high, &interval.low)?;
            let narrow = width
                .abs()?
                .compare(&zero.fill_like(self.stepsize_precision)?, ComparisonDirection::LessThanOrEqual)?;
            let has_safe_step = result.learning_rate.compare(&zero, ComparisonDirection::GreaterThan)?;
            let mut done = satisfied.or(&bracketed.and(&narrow)?.and(&has_safe_step)?)?;
            if let Some(reached) = maximum_reached {
                done = done.or(&reached.and(&Not::not(&bracketed.or(&found)?)?)?)?;
            }
            active = active.and(&Not::not(&done)?)?;

            // During zoom, move the high end to an unsuccessful trial. Otherwise move the low end to the trial and
            // retain the opposite end on the side indicated by the slope.
            let replace_high =
                rejected.or(&new_value.compare(&interval.value_low, ComparisonDirection::GreaterThanOrEqual)?)?;
            let exchange = Mul::mul(&new_slope, &width)?.compare(&zero, ComparisonDirection::GreaterThanOrEqual)?;
            let high_moved = replace_high.or(&exchange)?;

            let zoom = ZoomInterval {
                low: replace_high.select(&interval.low, &stepsize)?,
                value_low: replace_high.select(&interval.value_low, &new_value)?,
                slope_low: replace_high.select(&interval.slope_low, &new_slope)?,
                high: replace_high.select(&stepsize, &exchange.select(&interval.low, &interval.high)?)?,
                value_high: replace_high
                    .select(&new_value, &exchange.select(&interval.value_low, &interval.value_high)?)?,
                cubic_reference: high_moved.select(&interval.high, &interval.low)?,
                value_cubic_reference: high_moved.select(&interval.value_high, &interval.value_low)?,
            };

            interval = ZoomInterval::select(&bracketed, zoom, bracket)?;
            bracketed = bracketed.or(&found)?;
            previous_stepsize = stepsize;
            previous_value = new_value;
            previous_slope = new_slope;
        }

        let scaled = scale_updates(updates, &result.learning_rate)?;
        let state = ScaleByZoomLinesearchState {
            learning_rate: result.learning_rate,
            value: result.value,
            gradients: S::from_parameters(structure.clone(), result.gradients)?,
            info: result.info,
        };
        Ok((S::from_parameters(structure, scaled)?, state))
    }
}

/// Scalar data for interpolating the next step of [`ScaleByZoomLinesearch`]. The low end is the current reference point
/// for sufficient decrease and need not be the numerically smaller step.
struct ZoomInterval<P> {
    /// Step size at the low end of the interval.
    low: P,

    /// Value of the objective at the low end of the interval.
    value_low: P,

    /// Slope of the objective at the low end of the interval.
    slope_low: P,

    /// Step size at the high end of the interval.
    high: P,

    /// Value of the objective at the high end of the interval.
    value_high: P,

    /// Third step size of the cubic interpolation.
    cubic_reference: P,

    /// Value of the objective at the third step size of the cubic interpolation.
    value_cubic_reference: P,
}

impl<P: OptimizerValue> ZoomInterval<P> {
    /// Creates the initial interval with both ends at step size zero.
    fn new(zero: &P, value: &P, slope: &P) -> Self {
        Self {
            low: zero.clone(),
            value_low: value.clone(),
            slope_low: slope.clone(),
            high: zero.clone(),
            value_high: value.clone(),
            cubic_reference: zero.clone(),
            value_cubic_reference: value.clone(),
        }
    }

    /// Returns an interior point using cubic interpolation, quadratic interpolation, or bisection in that order.
    fn middle(&self) -> Result<P, OptimizerError> {
        let delta = Sub::sub(&self.high, &self.low)?.abs()?;
        let left = self.high.min(&self.low)?;
        let right = self.high.max(&self.low)?;
        let cubic = cubic_minimum(
            &self.low,
            &self.value_low,
            &self.slope_low,
            &self.high,
            &self.value_high,
            &self.cubic_reference,
            &self.value_cubic_reference,
        )?;
        let quadratic = quadratic_minimum(&self.low, &self.value_low, &self.slope_low, &self.high, &self.value_high)?;
        let bisection = Div::div(&Add::add(&self.low, &self.high)?, &delta.fill_like(2f64)?)?;

        // Require a margin at either end of the interval to ensure that each iteration makes progress.
        let use_cubic = within(&cubic, &left, &right, &Mul::mul(&delta.fill_like(0.2)?, &delta)?)?;
        let use_quadratic = within(&quadratic, &left, &right, &Mul::mul(&delta.fill_like(0.1)?, &delta)?)?;
        Ok(use_cubic.select(&cubic, &use_quadratic.select(&quadratic, &bisection)?)?)
    }

    /// Selects the next interval according to whether the search is already zooming.
    fn select(bracketed: &P, zoom: Self, bracket: Self) -> Result<Self, OptimizerError> {
        Ok(Self {
            low: bracketed.select(&zoom.low, &bracket.low)?,
            value_low: bracketed.select(&zoom.value_low, &bracket.value_low)?,
            slope_low: bracketed.select(&zoom.slope_low, &bracket.slope_low)?,
            high: bracketed.select(&zoom.high, &bracket.high)?,
            value_high: bracketed.select(&zoom.value_high, &bracket.value_high)?,
            cubic_reference: bracketed.select(&zoom.cubic_reference, &bracket.cubic_reference)?,
            value_cubic_reference: bracketed.select(&zoom.value_cubic_reference, &bracket.value_cubic_reference)?,
        })
    }
}

/// Returns the initial step count and a scalar zero in the widest statistic data type of `parameters`.
fn initial_scalars<P: OptimizerValue, S: Parameterized<P>>(
    name: &str,
    parameters: &S,
) -> Result<(P, P), OptimizerError> {
    let count = initial_count(name, parameters)?;
    let has_f64 = parameters.parameters().any(|parameter| parameter.r#type().data_type() == DataType::F64);
    let scalar = convert_to(&count, if has_f64 { DataType::F64 } else { DataType::F32 })?;
    Ok((count, scalar))
}

/// Returns the previous step or the initial guess of one after a search that could not move.
fn positive_guess<P: OptimizerValue>(previous: &P) -> Result<P, OptimizerError> {
    let positive = previous.compare(&previous.fill_like(0f64)?, ComparisonDirection::GreaterThan)?;
    Ok(positive.select(previous, &previous.fill_like(1f64)?)?)
}

/// Scales an update in its statistic data type and rounds it to the data type returned to the caller.
fn scale_update<P: OptimizerValue>(update: &P, stepsize: &P) -> Result<P, OptimizerError> {
    let data_type = update.r#type().data_type();
    let precision = statistic_data_type(data_type);
    let scaled = Mul::mul(&convert_to(stepsize, precision)?, &convert_to(update, precision)?)?;
    Ok(convert_to(&scaled, data_type)?)
}

/// Scales the updates by the chosen step size. A failed search returns explicit zeros because multiplying a non-finite
/// direction by zero would still give NaN.
fn scale_updates<P: OptimizerValue>(mut updates: Vec<P>, stepsize: &P) -> Result<Vec<P>, OptimizerError> {
    let zero = stepsize.compare(&stepsize.fill_like(0f64)?, ComparisonDirection::Equal)?;
    for update in &mut updates {
        *update = zero.select(&update.fill_like(0f64)?, &scale_update(update, stepsize)?)?;
    }
    Ok(updates)
}

/// Applies exactly the rounded updates that the caller would receive if this trial were selected.
fn trial_parameters<P: OptimizerValue, S: Parameterized<P>>(
    parameters: &S,
    updates: &[P],
    stepsize: &P,
) -> Result<S, OptimizerError> {
    let candidate = parameters
        .parameters()
        .zip(updates)
        .map(|(parameter, update)| apply_update(parameter, &scale_update(update, stepsize)?))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(S::from_parameters(parameters.parameter_structure(), candidate)?)
}

/// Returns the positive part of a criterion residual, treating either infinity and NaN as failed trials.
fn search_error<P: OptimizerValue>(residual: &P) -> Result<P, OptimizerError> {
    let infinity = residual.fill_like(f64::INFINITY)?;
    let finite = residual.abs()?.compare(&infinity, ComparisonDirection::LessThan)?;
    Ok(finite.select(&residual.max(&residual.fill_like(0f64)?)?, &infinity)?)
}

/// Returns whether `point` lies strictly inside `[left + margin, right - margin]`.
fn within<P: OptimizerValue>(point: &P, left: &P, right: &P, margin: &P) -> Result<P, OptimizerError> {
    let above = point.compare(&Add::add(left, margin)?, ComparisonDirection::GreaterThan)?;
    Ok(above.and(&point.compare(&Sub::sub(right, margin)?, ComparisonDirection::LessThan)?)?)
}

/// Returns the local minimizer of the cubic that interpolates the value `fa` and slope `fpa` at `a` and the values `fb`
/// at `b` and `fc` at `c`. The result can be NaN or infinite when there is no such minimizer.
fn cubic_minimum<P: OptimizerValue>(a: &P, fa: &P, fpa: &P, b: &P, fb: &P, c: &P, fc: &P) -> Result<P, OptimizerError> {
    let db = Sub::sub(b, a)?;
    let dc = Sub::sub(c, a)?;
    let db2 = Mul::mul(&db, &db)?;
    let dc2 = Mul::mul(&dc, &dc)?;
    let dbdc = Mul::mul(&db, &dc)?;
    let denominator = Mul::mul(&Mul::mul(&dbdc, &dbdc)?, &Sub::sub(&db, &dc)?)?;

    // Subtract the tangent at `a` so only the quadratic and cubic terms remain at `b` and `c`.
    let residual_b = Sub::sub(&Sub::sub(fb, fa)?, &Mul::mul(fpa, &db)?)?;
    let residual_c = Sub::sub(&Sub::sub(fc, fa)?, &Mul::mul(fpa, &dc)?)?;
    let cubic = Div::div(&Sub::sub(&Mul::mul(&dc2, &residual_b)?, &Mul::mul(&db2, &residual_c)?)?, &denominator)?;
    let quadratic = Div::div(
        &Sub::sub(&Mul::mul(&Mul::mul(&db2, &db)?, &residual_c)?, &Mul::mul(&Mul::mul(&dc2, &dc)?, &residual_b)?)?,
        &denominator,
    )?;

    let radical =
        Sub::sub(&Mul::mul(&quadratic, &quadratic)?, &Mul::mul(&Mul::mul(&a.fill_like(3f64)?, &cubic)?, fpa)?)?;
    let numerator = Add::add(&Neg::neg(&quadratic)?, &radical.sqrt()?)?;
    Ok(Add::add(a, &Div::div(&numerator, &Mul::mul(&a.fill_like(3f64)?, &cubic)?)?)?)
}

/// Returns the minimizer of the quadratic with value `fa` and slope `fpa` at `a` and value `fb` at `b`.
fn quadratic_minimum<P: OptimizerValue>(a: &P, fa: &P, fpa: &P, b: &P, fb: &P) -> Result<P, OptimizerError> {
    let db = Sub::sub(b, a)?;
    let curvature = Div::div(&Sub::sub(&Sub::sub(fb, fa)?, &Mul::mul(fpa, &db)?)?, &Mul::mul(&db, &db)?)?;
    Ok(Sub::sub(a, &Div::div(fpa, &Mul::mul(&a.fill_like(2f64)?, &curvature)?)?)?)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, FillLike, Neg, Reduce, ReductionKind};

    use crate::tests::{assert_parity, parity_quadratic_updates, state_paths};
    use crate::{Chain, Scale, apply_updates};

    use super::*;

    /// Returns the value of the quadratic objective `Σᵢ xᵢ²` at the single vector leaf of `parameters`.
    // Objectives take the parameter structure itself (i.e., `&Vec<Array>`), so the reference cannot be a slice.
    #[allow(clippy::ptr_arg)]
    fn quadratic(parameters: &Vec<Array>) -> Result<Array, OptimizerError> {
        Ok(Mul::mul(&parameters[0], &parameters[0])?.reduce(&[0], ReductionKind::Sum)?)
    }

    /// Returns the gradient `2 · x` of [`quadratic`] at `parameters`.
    fn quadratic_gradients(parameters: &[Array]) -> Vec<Array> {
        vec![Mul::mul(&parameters[0].fill_like(2f64).unwrap(), &parameters[0]).unwrap()]
    }

    /// Returns the value and the gradients of [`quadratic`] at `parameters`.
    fn quadratic_with_gradients(parameters: &Vec<Array>) -> Result<(Array, Vec<Array>), OptimizerError> {
        Ok((quadratic(parameters)?, quadratic_gradients(parameters)))
    }

    #[test]
    fn test_scale_by_backtracking_linesearch_new() {
        let linesearch = ScaleByBacktrackingLinesearch::new(15);
        assert_eq!(linesearch.maximum_backtracking_steps(), 15);
        assert_eq!(linesearch.slope_relative_tolerance(), 1e-4);
        assert_eq!(linesearch.decrease_factor(), 0.8);
        assert_eq!(linesearch.increase_factor(), 1.5);
        assert_eq!(linesearch.maximum_learning_rate(), 1.0);
        assert_eq!(linesearch.absolute_tolerance(), 0.0);
        assert_eq!(linesearch.relative_tolerance(), 0.0);
    }

    #[test]
    fn test_scale_by_backtracking_linesearch_with_slope_relative_tolerance() {
        let linesearch = ScaleByBacktrackingLinesearch::new(15).with_slope_relative_tolerance(0.1).unwrap();
        assert_eq!(linesearch.slope_relative_tolerance(), 0.1);
    }

    #[test]
    fn test_scale_by_backtracking_linesearch_with_decrease_factor() {
        let linesearch = ScaleByBacktrackingLinesearch::new(15).with_decrease_factor(0.5).unwrap();
        assert_eq!(linesearch.decrease_factor(), 0.5);

        assert!(matches!(
            linesearch.with_decrease_factor(0.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`decrease_factor` must be positive and finite but got `0`",
        ));
    }

    #[test]
    fn test_scale_by_backtracking_linesearch_with_increase_factor() {
        let linesearch = ScaleByBacktrackingLinesearch::new(15).with_increase_factor(f64::INFINITY).unwrap();
        assert_eq!(linesearch.increase_factor(), f64::INFINITY);

        assert!(matches!(
            linesearch.with_increase_factor(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`increase_factor` must be positive but got `NaN`",
        ));
    }

    #[test]
    fn test_scale_by_backtracking_linesearch_with_maximum_learning_rate() {
        let linesearch = ScaleByBacktrackingLinesearch::new(15).with_maximum_learning_rate(2.0).unwrap();
        assert_eq!(linesearch.maximum_learning_rate(), 2.0);
    }

    #[test]
    fn test_scale_by_backtracking_linesearch_with_absolute_tolerance() {
        let linesearch = ScaleByBacktrackingLinesearch::new(15).with_absolute_tolerance(1e-3).unwrap();
        assert_eq!(linesearch.absolute_tolerance(), 1e-3);

        assert!(matches!(
            linesearch.with_absolute_tolerance(-1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`absolute_tolerance` must be finite and non-negative but got `-1`",
        ));
    }

    #[test]
    fn test_scale_by_backtracking_linesearch_with_relative_tolerance() {
        let linesearch = ScaleByBacktrackingLinesearch::new(15).with_relative_tolerance(1e-2).unwrap();
        assert_eq!(linesearch.relative_tolerance(), 1e-2);
    }

    #[test]
    fn test_scale_by_backtracking_linesearch_initialize() {
        assert_eq!(
            state_paths(&ScaleByBacktrackingLinesearch::new(15)),
            vec!["$.learning_rate", "$.value", "$.info.linesearch_step_count", "$.info.decrease_error"],
        );

        // A later `f64` leaf also determines the precision of the search.
        let parameters = (Array::scalar(0f32).unwrap(), Array::scalar(1f64).unwrap());
        let state = ScaleByBacktrackingLinesearch::new(15).initialize(&parameters).unwrap();
        assert_eq!(state.learning_rate(), &Array::scalar(1.0f64).unwrap());
        assert_eq!(state.value(), &Array::scalar(f64::INFINITY).unwrap());
    }

    #[test]
    fn test_scale_by_backtracking_linesearch_update() {
        // On `f(x) = x₁² + x₂²` at `x = (1, 2)` with the direction `u = -∇f(x) = (-2, -4)`, the slope is `-20`. The
        // first learning rate is `min(1.5 · 1, 1) = 1`, at which `f(x + u) = 5` is not less than `5 - 1 · 1e-4 · 20`,
        // so the search tries `0.8`, at which `f = 0.6² + 1.2² = 1.8` is accepted.
        let linesearch = ScaleByBacktrackingLinesearch::new(15);
        let parameters = vec![Array::vector(vec![1.0f32, 2.0]).unwrap()];
        let value = quadratic(&parameters).unwrap();
        let objective_gradients = quadratic_gradients(&parameters);
        let arguments = UpdateArguments::new()
            .with_value(&value)
            .with_gradients(&objective_gradients)
            .with_objective(&quadratic);
        let direction = vec![Neg::neg(&objective_gradients[0]).unwrap()];
        let state = linesearch.initialize(&parameters).unwrap();

        let (updates, state) = linesearch.update(direction, state, &parameters, &arguments).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![-2.0f32 * 0.8, -4.0f32 * 0.8]).unwrap()]);
        assert_eq!(state.learning_rate(), &Array::scalar(0.8f32).unwrap());
        assert_eq!(state.info().linesearch_step_count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.info().decrease_error(), &Array::scalar(0.0f32).unwrap());
        assert!((state.value().elements::<f32>().unwrap()[0] - 1.8).abs() < 1e-5);

        // The next search starts from `min(1.5 · 0.8, 1) = 1` at `x = (-0.6, -1.2)`, where `x - ∇f(x) = (0.6, 1.2)` has
        // the same value, so it backtracks once more to `0.8`.
        let parameters = apply_updates(parameters, updates).unwrap();
        let value = quadratic(&parameters).unwrap();
        let objective_gradients = quadratic_gradients(&parameters);
        let arguments = UpdateArguments::new()
            .with_value(&value)
            .with_gradients(&objective_gradients)
            .with_objective(&quadratic);
        let direction = vec![Neg::neg(&objective_gradients[0]).unwrap()];
        let (_, state) = linesearch.update(direction, state, &parameters, &arguments).unwrap();
        assert_eq!(state.learning_rate(), &Array::scalar(0.8f32).unwrap());
        assert_eq!(state.info().linesearch_step_count(), &Array::scalar(2i32).unwrap());
    }

    #[test]
    fn test_scale_by_backtracking_linesearch_update_failure() {
        // An ascent direction never decreases the objective, so the search tries all `1 + 2` learning rates `1`, `0.8`,
        // and `0.64` and keeps the last one with a positive decrease error.
        let linesearch = ScaleByBacktrackingLinesearch::new(2);
        let parameters = vec![Array::vector(vec![1.0f32, 2.0]).unwrap()];
        let value = quadratic(&parameters).unwrap();
        let objective_gradients = quadratic_gradients(&parameters);
        let arguments = UpdateArguments::new()
            .with_value(&value)
            .with_gradients(&objective_gradients)
            .with_objective(&quadratic);
        let state = linesearch.initialize(&parameters).unwrap();

        let (_, state) = linesearch.update(objective_gradients.clone(), state, &parameters, &arguments).unwrap();
        assert_eq!(state.learning_rate(), &Array::scalar(0.8f32 * 0.8f32).unwrap());
        assert_eq!(state.info().linesearch_step_count(), &Array::scalar(3i32).unwrap());
        assert!(state.info().decrease_error().elements::<f32>().unwrap()[0] > 0.0);
    }

    #[test]
    fn test_scale_by_backtracking_linesearch_update_non_finite_trial() {
        let search = ScaleByBacktrackingLinesearch::new(2);
        let parameter = Array::scalar(1f64).unwrap();
        let direction = Array::scalar(-1f64).unwrap();
        let gradient = Array::scalar(2f64).unwrap();
        let mut state = search.initialize(&parameter).unwrap();

        // Neither sign of infinity nor NaN represents a decrease. Keep the value at the retained point.
        for invalid in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
            let (update, next_state) = search
                .update(
                    direction.clone(),
                    state,
                    &parameter,
                    &UpdateArguments::new()
                        .with_value(&parameter)
                        .with_gradients(&gradient)
                        .with_objective(&|_| Ok(Array::scalar(invalid)?)),
                )
                .unwrap();
            assert_eq!(update, Array::scalar(0f64).unwrap());
            assert_eq!(next_state.learning_rate(), &Array::scalar(0f64).unwrap());
            assert_eq!(next_state.value(), &parameter);
            assert_eq!(next_state.info().decrease_error(), &Array::scalar(f64::INFINITY).unwrap());
            state = next_state;
        }

        // A zero step must also discard a non-finite direction.
        let arguments = UpdateArguments::new()
            .with_value(&parameter)
            .with_gradients(&gradient)
            .with_objective(&|x| Ok(Mul::mul(x, x)?));
        let invalid = Array::scalar(f64::NEG_INFINITY).unwrap();
        let (update, state) = search.update(invalid, state, &parameter, &arguments).unwrap();
        assert_eq!(update, Array::scalar(0f64).unwrap());
        assert_eq!(state.value(), &parameter);

        // The next search starts from a positive step and reaches the minimizer of x².
        let (update, state) = search.update(direction.clone(), state, &parameter, &arguments).unwrap();
        assert_eq!(update, direction);
        assert_eq!(state.value(), &Array::scalar(0f64).unwrap());
    }

    #[test]
    fn test_scale_by_backtracking_linesearch_update_mixed_precision() {
        let search = ScaleByBacktrackingLinesearch::new(0).with_maximum_learning_rate(0.1).unwrap();
        let parameter = Array::scalar(0.3f64).unwrap();
        let gradient = Array::scalar(0.6f64).unwrap();
        let value = Array::scalar(0.09f64).unwrap();
        let arguments = UpdateArguments::new()
            .with_value(&value)
            .with_gradients(&gradient)
            .with_objective(&|x| Ok(Mul::mul(x, x)?));
        let state = search.initialize(&parameter).unwrap();

        let (update, state) = search.update(Array::scalar(-3f32).unwrap(), state, &parameter, &arguments).unwrap();
        let applied = apply_updates(parameter, update).unwrap();
        assert_eq!(state.value(), &Mul::mul(&applied, &applied).unwrap());
    }

    #[test]
    fn test_scale_by_backtracking_linesearch_update_arguments() {
        let linesearch = ScaleByBacktrackingLinesearch::new(2);
        let parameters = vec![Array::vector(vec![1.0f32, 2.0]).unwrap()];
        let value = quadratic(&parameters).unwrap();
        let objective_gradients = quadratic_gradients(&parameters);
        let state = linesearch.initialize(&parameters).unwrap();

        let arguments = UpdateArguments::new().with_gradients(&objective_gradients).with_objective(&quadratic);
        assert!(matches!(
            linesearch.update(parameters.clone(), state.clone(), &parameters, &arguments),
            Err(OptimizerError::MissingArgument { message })
                if message == "`ScaleByBacktrackingLinesearch` requires the `value` update argument, which was not \
                               provided",
        ));

        let arguments = UpdateArguments::new().with_value(&value).with_objective(&quadratic);
        assert!(matches!(
            linesearch.update(parameters.clone(), state.clone(), &parameters, &arguments),
            Err(OptimizerError::MissingArgument { message })
                if message == "`ScaleByBacktrackingLinesearch` requires the `gradients` update argument, which was not \
                               provided",
        ));

        let arguments = UpdateArguments::new().with_value(&value).with_gradients(&objective_gradients);
        assert!(matches!(
            linesearch.update(parameters.clone(), state.clone(), &parameters, &arguments),
            Err(OptimizerError::MissingArgument { message })
                if message == "`ScaleByBacktrackingLinesearch` requires the `objective` update argument, which was not \
                               provided",
        ));

        let arguments = arguments.with_objective(&|point| Ok(point[0].clone()));
        assert!(matches!(
            linesearch.update(parameters.clone(), state, &parameters, &arguments),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected `objective` to be a rank-0 floating-point array but got `f32[2]`",
        ));
    }

    #[test]
    fn test_scale_by_backtracking_linesearch_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.chain(optax.scale(-1.0),
        // optax.scale_by_backtracking_linesearch(max_backtracking_steps=15))`, on the parity quadratic.
        const EXPECTED: [[f32; 9]; 4] = [
            [0.4, 3.2, -2.4, -0.0, 1.2, 0.90000004, 4.8, -1.0, 0.6],
            [0.08000002, -1.9200001, 3.3600004, -0.0, 0.23999996, -0.18000011, -2.8800004, 1.0, -0.8400001],
            [0.0127999885, 0.9216001, -3.763201, -0.0, 0.038400006, 0.028800031, 1.3824003, -0.8000001, 0.94080025],
            [0.004423682, -0.2477262, 3.3236601, -0.0, 0.013271047, 0.0011059389, -0.3715893, 0.46080017, -0.83091503],
        ];

        let optimizer = Chain::new(Scale::new(-1.0).unwrap(), ScaleByBacktrackingLinesearch::new(15));
        assert_parity(&parity_quadratic_updates(&optimizer, 4), &EXPECTED);
    }

    #[test]
    fn test_scale_by_zoom_linesearch_new() {
        let linesearch = ScaleByZoomLinesearch::new(20).unwrap();
        assert_eq!(linesearch.maximum_linesearch_steps(), 20);
        assert_eq!(linesearch.maximum_learning_rate(), None);
        assert_eq!(linesearch.tolerance(), 0.0);
        assert_eq!(linesearch.increase_factor(), 2.0);
        assert_eq!(linesearch.slope_relative_tolerance(), 1e-4);
        assert_eq!(linesearch.curvature_relative_tolerance(), 0.9);
        assert_eq!(linesearch.approximate_decrease_relative_tolerance(), Some(1e-6));
        assert_eq!(linesearch.stepsize_precision(), 1e-5);
        assert_eq!(linesearch.initial_guess_strategy(), InitialGuessStrategy::Keep);

        assert!(matches!(
            ScaleByZoomLinesearch::new(0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`maximum_linesearch_steps` must be positive but got `0`",
        ));
    }

    #[test]
    fn test_scale_by_zoom_linesearch_with_maximum_learning_rate() {
        let linesearch = ScaleByZoomLinesearch::new(20).unwrap().with_maximum_learning_rate(Some(2.0)).unwrap();
        assert_eq!(linesearch.maximum_learning_rate(), Some(2.0));

        assert!(matches!(
            linesearch.with_maximum_learning_rate(Some(0.0)),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`maximum_learning_rate` must be positive and finite but got `0`",
        ));
    }

    #[test]
    fn test_scale_by_zoom_linesearch_with_tolerance() {
        let linesearch = ScaleByZoomLinesearch::new(20).unwrap().with_tolerance(1e-3).unwrap();
        assert_eq!(linesearch.tolerance(), 1e-3);
    }

    #[test]
    fn test_scale_by_zoom_linesearch_with_increase_factor() {
        let linesearch = ScaleByZoomLinesearch::new(20).unwrap().with_increase_factor(3.0).unwrap();
        assert_eq!(linesearch.increase_factor(), 3.0);
    }

    #[test]
    fn test_scale_by_zoom_linesearch_with_slope_relative_tolerance() {
        let linesearch = ScaleByZoomLinesearch::new(20).unwrap().with_slope_relative_tolerance(1e-3).unwrap();
        assert_eq!(linesearch.slope_relative_tolerance(), 1e-3);
    }

    #[test]
    fn test_scale_by_zoom_linesearch_with_curvature_relative_tolerance() {
        let linesearch = ScaleByZoomLinesearch::new(20).unwrap().with_curvature_relative_tolerance(0.5).unwrap();
        assert_eq!(linesearch.curvature_relative_tolerance(), 0.5);

        assert!(matches!(
            linesearch.with_curvature_relative_tolerance(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`curvature_relative_tolerance` must be finite and non-negative but got `NaN`",
        ));
    }

    #[test]
    fn test_scale_by_zoom_linesearch_with_approximate_decrease_relative_tolerance() {
        let linesearch =
            ScaleByZoomLinesearch::new(20).unwrap().with_approximate_decrease_relative_tolerance(None).unwrap();
        assert_eq!(linesearch.approximate_decrease_relative_tolerance(), None);

        assert!(matches!(
            linesearch.with_approximate_decrease_relative_tolerance(Some(-1.0)),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`approximate_decrease_relative_tolerance` must be finite and non-negative but got `-1`",
        ));
    }

    #[test]
    fn test_scale_by_zoom_linesearch_with_stepsize_precision() {
        let linesearch = ScaleByZoomLinesearch::new(20).unwrap().with_stepsize_precision(1e-4).unwrap();
        assert_eq!(linesearch.stepsize_precision(), 1e-4);
    }

    #[test]
    fn test_scale_by_zoom_linesearch_with_initial_guess_strategy() {
        let linesearch = ScaleByZoomLinesearch::new(20).unwrap().with_initial_guess_strategy(InitialGuessStrategy::One);
        assert_eq!(linesearch.initial_guess_strategy(), InitialGuessStrategy::One);
    }

    #[test]
    fn test_scale_by_zoom_linesearch_initialize() {
        assert_eq!(
            state_paths(&ScaleByZoomLinesearch::new(20).unwrap()),
            vec![
                "$.learning_rate",
                "$.value",
                "$.gradients[\"bias\"]",
                "$.gradients[\"weights\"]",
                "$.info.linesearch_step_count",
                "$.info.decrease_error",
                "$.info.curvature_error",
            ],
        );

        let parameters = (Array::scalar(0f32).unwrap(), Array::scalar(1f64).unwrap());
        let state = ScaleByZoomLinesearch::new(20).unwrap().initialize(&parameters).unwrap();
        assert_eq!(state.learning_rate(), &Array::scalar(1f64).unwrap());
        assert_eq!(state.value(), &Array::scalar(f64::INFINITY).unwrap());
    }

    #[test]
    fn test_scale_by_zoom_linesearch_update() {
        // On `f(x) = x₁² + x₂²` at `x = (1, 2)` with `u = -∇f(x) = (-2, -4)`, the slope is `-20`. The first step size
        // `1` reaches `(-1, -2)`, where `f = 5` does not decrease enough, so it closes the interval `[0, 1]`. The cubic
        // interpolation is degenerate (its third point is `0` again), and the quadratic one through `f(0) = 5`, `f'(0)
        // = -20`, and `f(1) = 5` has its minimum at `0.5`, which reaches the minimizer `(0, 0)`, where both conditions
        // hold.
        let linesearch = ScaleByZoomLinesearch::new(20).unwrap();
        let parameters = vec![Array::vector(vec![1.0f32, 2.0]).unwrap()];
        let value = quadratic(&parameters).unwrap();
        let objective_gradients = quadratic_gradients(&parameters);
        let arguments = UpdateArguments::new()
            .with_value(&value)
            .with_gradients(&objective_gradients)
            .with_value_and_gradient_function(&quadratic_with_gradients);
        let direction = vec![Neg::neg(&objective_gradients[0]).unwrap()];
        let state = linesearch.initialize(&parameters).unwrap();

        let (updates, state) = linesearch.update(direction.clone(), state, &parameters, &arguments).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![-1.0f32, -2.0]).unwrap()]);
        assert_eq!(state.learning_rate(), &Array::scalar(0.5f32).unwrap());
        assert_eq!(state.value(), &Array::scalar(0.0f32).unwrap());
        assert_eq!(state.gradients(), &vec![Array::vector(vec![0.0f32, 0.0]).unwrap()]);
        assert_eq!(state.info().linesearch_step_count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.info().decrease_error(), &Array::scalar(0.0f32).unwrap());
        assert_eq!(state.info().curvature_error(), &Array::scalar(0.0f32).unwrap());

        // With the initial guess `Keep`, the next search starts from `0.5`, which is accepted at once from the same
        // parameters, while `One` starts from `1` again.
        let (_, kept) = linesearch.update(direction.clone(), state.clone(), &parameters, &arguments).unwrap();
        assert_eq!(kept.info().linesearch_step_count(), &Array::scalar(1i32).unwrap());
        let linesearch = linesearch.with_initial_guess_strategy(InitialGuessStrategy::One);
        let (_, restarted) = linesearch.update(direction, state, &parameters, &arguments).unwrap();
        assert_eq!(restarted.info().linesearch_step_count(), &Array::scalar(2i32).unwrap());
    }

    #[test]
    fn test_scale_by_zoom_linesearch_update_failure() {
        // With the ascent direction `u = ∇f(x) = (2, 4)`, the step size `1` (where `f = 45`) closes the interval `[0,
        // 1]`, whose quadratic interpolation has its minimum at `-0.5`, outside of the interval, so the search bisects
        // it to `0.5` (where `f = 20`) and then to `0.25` (where `f = 11.25`). It fails after its three step sizes
        // without a safe step size and so makes the unsafe step `0.25`.
        let linesearch = ScaleByZoomLinesearch::new(3).unwrap();
        let parameters = vec![Array::vector(vec![1.0f32, 2.0]).unwrap()];
        let value = quadratic(&parameters).unwrap();
        let objective_gradients = quadratic_gradients(&parameters);
        let arguments = UpdateArguments::new()
            .with_value(&value)
            .with_gradients(&objective_gradients)
            .with_value_and_gradient_function(&quadratic_with_gradients);
        let state = linesearch.initialize(&parameters).unwrap();

        let (updates, state) = linesearch.update(objective_gradients.clone(), state, &parameters, &arguments).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![0.5f32, 1.0]).unwrap()]);
        assert_eq!(state.learning_rate(), &Array::scalar(0.25f32).unwrap());
        assert_eq!(state.value(), &Array::scalar(11.25f32).unwrap());
        assert_eq!(state.info().linesearch_step_count(), &Array::scalar(3i32).unwrap());

        // An objective that is NaN everywhere is outside of its domain, so the search falls back to the step size `0`.
        let objective = |parameters: &Vec<Array>| -> Result<(Array, Vec<Array>), OptimizerError> {
            Ok((quadratic(parameters)?.fill_like(f64::NAN)?, quadratic_gradients(parameters)))
        };
        let arguments = UpdateArguments::new()
            .with_value(&value)
            .with_gradients(&objective_gradients)
            .with_value_and_gradient_function(&objective);
        let state = linesearch.initialize(&parameters).unwrap();
        let direction = vec![Neg::neg(&objective_gradients[0]).unwrap()];
        let (updates, state) = linesearch.update(direction.clone(), state, &parameters, &arguments).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![0f32, 0.0]).unwrap()]);
        assert_eq!(state.learning_rate(), &Array::scalar(0.0f32).unwrap());
        assert_eq!(state.value(), &Array::scalar(5.0f32).unwrap());
        assert_eq!(state.gradients(), &objective_gradients);

        // A zero step does not trap the next search at zero when reusing the previous step size.
        let arguments = arguments.with_value_and_gradient_function(&quadratic_with_gradients);
        let (_, state) = linesearch.update(direction, state, &parameters, &arguments).unwrap();
        assert_eq!(state.learning_rate(), &Array::scalar(0.5f32).unwrap());
    }

    #[test]
    fn test_scale_by_zoom_linesearch_update_best_safe_step() {
        let objective = |point: &Array| -> Result<_, OptimizerError> {
            let residual = Sub::sub(point, &Array::scalar(1.1f64)?)?;
            Ok((Mul::mul(&residual, &residual)?, Add::add(&residual, &residual)?))
        };
        let parameter = Array::scalar(0f64).unwrap();
        let direction = Array::scalar(1f64).unwrap();
        let (value, gradient) = objective(&parameter).unwrap();
        let arguments = UpdateArguments::new()
            .with_value(&value)
            .with_gradients(&gradient)
            .with_value_and_gradient_function(&objective);
        let (expected_value, expected_gradient) = objective(&direction).unwrap();

        // Both searches exhaust their two trials. Step two has sufficient decrease but is worse than step one. Step
        // three fails sufficient decrease. All diagnostics must describe step one in both cases.
        for factor in [2.0, 3.0] {
            let search = ScaleByZoomLinesearch::new(2)
                .unwrap()
                .with_curvature_relative_tolerance(0.05)
                .unwrap()
                .with_increase_factor(factor)
                .unwrap();
            let state = search.initialize(&parameter).unwrap();
            let (update, state) = search.update(direction.clone(), state, &parameter, &arguments).unwrap();
            assert_eq!(update, direction);
            assert_eq!(state.learning_rate(), &direction);
            assert_eq!(state.value(), &expected_value);
            assert_eq!(state.gradients(), &expected_gradient);
            assert_eq!(state.info().linesearch_step_count(), &Array::scalar(2i32).unwrap());
            assert_eq!(state.info().decrease_error(), &Array::scalar(0f64).unwrap());
            assert!((state.info().curvature_error().elements::<f64>().unwrap()[0] - 0.09).abs() < 1e-12);
        }
    }

    #[test]
    fn test_scale_by_zoom_linesearch_update_mixed_precision() {
        let objective = |x: &Array| -> Result<_, OptimizerError> { Ok((Mul::mul(x, x)?, Add::add(x, x)?)) };
        let search = ScaleByZoomLinesearch::new(2).unwrap().with_maximum_learning_rate(Some(0.1)).unwrap();
        let parameter = Array::scalar(0.3f64).unwrap();
        let (value, gradient) = objective(&parameter).unwrap();
        let arguments = UpdateArguments::new()
            .with_value(&value)
            .with_gradients(&gradient)
            .with_value_and_gradient_function(&objective);
        let state = search.initialize(&parameter).unwrap();

        // The step is rounded to `f32` before it is added to the `f64` parameter.
        let (update, state) = search.update(Array::scalar(-3f32).unwrap(), state, &parameter, &arguments).unwrap();
        let (applied_value, applied_gradient) = objective(&apply_updates(parameter, update).unwrap()).unwrap();
        assert_eq!(state.value(), &applied_value);
        assert_eq!(state.gradients(), &applied_gradient);
    }

    #[test]
    fn test_scale_by_zoom_linesearch_update_arguments() {
        let linesearch = ScaleByZoomLinesearch::new(5).unwrap();
        let parameters = vec![Array::vector(vec![1.0f32, 2.0]).unwrap()];
        let value = quadratic(&parameters).unwrap();
        let objective_gradients = quadratic_gradients(&parameters);
        let arguments = UpdateArguments::new()
            .with_value(&value)
            .with_gradients(&objective_gradients)
            .with_objective(&quadratic);
        let state = linesearch.initialize(&parameters).unwrap();
        assert!(matches!(
            linesearch.update(parameters.clone(), state.clone(), &parameters, &arguments),
            Err(OptimizerError::MissingArgument { message })
                if message == "`ScaleByZoomLinesearch` requires the `value_and_gradient_function` update argument, \
                               which was not provided",
        ));

        let arguments = arguments.with_value_and_gradient_function(&|point| Ok((point[0].clone(), point.clone())));
        assert!(matches!(
            linesearch.update(parameters.clone(), state, &parameters, &arguments),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected `objective` to be a rank-0 floating-point array but got `f32[2]`",
        ));
    }

    #[test]
    fn test_scale_by_zoom_linesearch_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.chain(optax.scale(-1.0), optax.scale_by_zoom_linesearch(max_linesearch_steps=15))`, on
        // the parity quadratic.
        const EXPECTED: [[f32; 9]; 4] = [
            [0.23721394, 1.8977115, -1.4232836, -0.0, 0.7116418, 0.53373134, 2.8465672, -0.59303486, 0.3558209],
            [0.12467302, 0.097057015, 0.6024526, -0.0, 0.37401912, 0.15390582, 0.14558564, 0.11034583, -0.15061314],
            [
                0.06552467,
                0.0049639386,
                -0.25500822,
                -0.0,
                0.196574,
                0.044380013,
                0.0074458513,
                -0.020532025,
                0.063752055,
            ],
            [
                0.034437925,
                0.00025388083,
                0.10794081,
                -0.0,
                0.10331383,
                0.012797342,
                0.00038079298,
                0.003820372,
                -0.026985116,
            ],
        ];

        let optimizer = Chain::new(Scale::new(-1.0).unwrap(), ScaleByZoomLinesearch::new(15).unwrap());
        assert_parity(&parity_quadratic_updates(&optimizer, 4), &EXPECTED);
    }
}
