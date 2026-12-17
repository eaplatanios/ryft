//! Choose a step size along a proposed descent direction.
//!
//! In a [`Chain`](crate::Chain), each search takes the incoming updates as the direction `u`. For example, negating the
//! gradients gives the steepest descent direction. Supply the objective value and its original gradients at the current
//! parameters `w` in [`UpdateArguments`]. The search evaluates trial points `w + η · u` and returns the scaled updates
//! `η · u` for [`apply_updates`](crate::apply_updates).
//!
//! [`ScaleByBacktrackingLinesearch`] checks for sufficient decrease using just the objective value at each trial.
//! [`ScaleByZoomLinesearch`] also evaluates gradients to check the slope along `u`. Both searches can return a step
//! that misses a condition when they run out of trials. Inspect [`BacktrackingLinesearchInfo`] or
//! [`ZoomLinesearchInfo`] to see which conditions the step met.
//!
//! Both searches compare values and slopes in `f64` if any parameter uses `f64` and in `f32` otherwise. A trial rounds
//! each scaled update to the incoming data type before adding it to the parameter, just as the caller will.
//!
//! # Objective Evaluations
//!
//! The objective accepts leaves of type `P`. It cannot accept the different tracer type that `ryft-core` uses inside a
//! staged loop. Both searches therefore unroll their loops to the configured limit. After the search finishes,
//! remaining iterations evaluate the selected point again and array selections preserve the result. The reported step
//! count excludes these extra calls. Callback errors still propagate, so use a deterministic objective that can
//! evaluate the same point repeatedly.

use ryft_core::{Add, ComparisonDirection, DataType, Div, Mul, Neg, Not, Parameter, Parameterized, Sub};

use crate::macros::parameterized_state;
use crate::{
    Optimizer, OptimizerError, OptimizerValue, UpdateArguments, apply_update, convert_to, filled_statistics,
    initial_count, inner_product, statistic_data_type, validate_non_negative, validate_parameters, validate_positive,
    validate_scalar, validate_structure,
};

// TODO(eaplatanios): Review this module.

/// Diagnostics for the last [`ScaleByBacktrackingLinesearch`]. Compare [`Self::decrease_error`] with the configured
/// absolute tolerance to check whether the step met the decrease condition.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ryft_macros::Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct BacktrackingLinesearchInfo<P: Parameter> {
    /// Number of active trials as a rank-0 `i32` array.
    linesearch_step_count: P,

    /// Rank-0 decrease error for the last active trial, initially positive infinity.
    decrease_error: P,
}

impl<P: Parameter> BacktrackingLinesearchInfo<P> {
    /// Returns the number of trials up to acceptance or exhaustion, including the first guess. This rank-0 `i32` count
    /// excludes repeated evaluations after acceptance.
    #[inline]
    pub fn linesearch_step_count(&self) -> &P {
        &self.linesearch_step_count
    }

    /// Returns the amount by which the last trial exceeded the Armijo bound before absolute tolerance, clamped to zero.
    /// A non-finite residual gives positive infinity even when the returned step is zero.
    #[inline]
    pub fn decrease_error(&self) -> &P {
        &self.decrease_error
    }
}

/// Result of [`ScaleByBacktrackingLinesearch`] and starting point for its next guess. All statistics are rank-0 arrays.
/// The trial count uses `i32`. The other statistics use `f64` if any parameter uses `f64` and `f32` otherwise.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ryft_macros::Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct ScaleByBacktrackingLinesearchState<P: Parameter> {
    /// Step size returned by the last search, initially `1`.
    learning_rate: P,

    /// Objective value at the returned step, initially positive infinity.
    value: P,

    /// Trial count and decrease error for the last search.
    info: BacktrackingLinesearchInfo<P>,
}

impl<P: Parameter> ScaleByBacktrackingLinesearchState<P> {
    /// Returns the step size that multiplied the incoming updates. A zero step leaves the parameters unchanged.
    #[inline]
    pub fn learning_rate(&self) -> &P {
        &self.learning_rate
    }

    /// Returns the objective value at the selected point, or the current value when the search discards a non-finite
    /// trial.
    #[inline]
    pub fn value(&self) -> &P {
        &self.value
    }

    /// Returns the trial count and decrease error for the last search.
    #[inline]
    pub fn info(&self) -> &BacktrackingLinesearchInfo<P> {
        &self.info
    }
}

/// Scales a proposed direction `u` by a step size `η` found by backtracking. Supply a descent direction, such as the
/// negated gradient, so the initial slope `s = ⟨u, ∇f(w)⟩` at the current parameters `w` is negative. The search
/// accepts the first trial that satisfies the Armijo condition with the configured tolerances.
///
/// ```text
/// f(w + η · u) ≤ (1 + δ) · f(w) + η · c · s + ε
/// ```
///
/// Here `c` sets how much of the predicted decrease the search requires, `δ` scales the current value, and `ε` is the
/// absolute tolerance. The first guess is the previous step multiplied by the increase factor and capped at the maximum
/// learning rate. The previous step starts at `1` and resets to `1` for this calculation after a zero step. Each
/// rejection multiplies `η` by the decrease factor.
///
/// If no trial passes and the last decrease error is finite, the search returns the last step. If the final value or
/// residual is non-finite, the search returns zero updates and keeps the current objective value. Compare
/// [`BacktrackingLinesearchInfo::decrease_error`] with [`Self::absolute_tolerance`] to distinguish acceptance from a
/// fallback.
///
/// Use [`UpdateArguments`] to supply `value` and `gradients` at `w` and an `objective` callback returning a rank-0
/// floating-point value. The search evaluates only values at trial points, so it has no trial gradients to reuse. Each
/// update makes `1 + maximum_backtracking_steps` calls to the objective, even on early acceptance. See the [module
/// documentation](self) for why the search is unrolled.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByBacktrackingLinesearch {
    /// Number of retries allowed after the first trial.
    maximum_backtracking_steps: usize,

    /// Fraction `c` of the predicted decrease required by the Armijo condition.
    slope_relative_tolerance: f64,

    /// Step multiplier after a rejected trial.
    decrease_factor: f64,

    /// Multiplier applied to the previous step before capping the next initial guess.
    increase_factor: f64,

    /// Upper bound on the first trial of each search.
    maximum_learning_rate: f64,

    /// Absolute allowance `ε` in the Armijo bound.
    absolute_tolerance: f64,

    /// Coefficient `δ` of the additional term `δ · f(w)` in the Armijo bound.
    relative_tolerance: f64,
}

impl ScaleByBacktrackingLinesearch {
    /// Allows `maximum_backtracking_steps` retries after the first trial. Zero tests only the initial guess. By
    /// default, the search multiplies the previous step by `1.5`, caps the guess at `1`, and multiplies by `0.8` after
    /// a rejection. The slope coefficient is `1e-4` and the absolute and relative tolerances are both zero.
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

    /// Sets the fraction `c` of the predicted decrease required for acceptance. A larger fraction requires a larger
    /// decrease along a descent direction.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `slope_relative_tolerance` is negative or not finite.
    pub fn with_slope_relative_tolerance(mut self, slope_relative_tolerance: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("slope_relative_tolerance", slope_relative_tolerance)?;
        self.slope_relative_tolerance = slope_relative_tolerance;
        Ok(self)
    }

    /// Sets the multiplier applied to a rejected step. Choose a value between zero and one to shorten each successive
    /// trial. The default is `0.8`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `decrease_factor` is not positive and finite.
    pub fn with_decrease_factor(mut self, decrease_factor: f64) -> Result<Self, OptimizerError> {
        validate_positive("decrease_factor", decrease_factor)?;
        self.decrease_factor = decrease_factor;
        Ok(self)
    }

    /// Sets the multiplier applied to the previous positive step to form the first guess. Use `1` to reuse the previous
    /// step or positive infinity to start at [`Self::maximum_learning_rate`] every time.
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

    /// Caps the first step size of each search. The default cap is `1`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `maximum_learning_rate` is not positive and finite.
    pub fn with_maximum_learning_rate(mut self, maximum_learning_rate: f64) -> Result<Self, OptimizerError> {
        validate_positive("maximum_learning_rate", maximum_learning_rate)?;
        self.maximum_learning_rate = maximum_learning_rate;
        Ok(self)
    }

    /// Allows the trial objective to exceed the Armijo bound by up to `absolute_tolerance`. The default is zero.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `absolute_tolerance` is negative or not finite.
    pub fn with_absolute_tolerance(mut self, absolute_tolerance: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("absolute_tolerance", absolute_tolerance)?;
        self.absolute_tolerance = absolute_tolerance;
        Ok(self)
    }

    /// Adds `relative_tolerance · f(w)` to the Armijo bound. This relaxes the test for a positive objective and
    /// tightens it for a negative one. The default is zero.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `relative_tolerance` is negative or not finite.
    pub fn with_relative_tolerance(mut self, relative_tolerance: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("relative_tolerance", relative_tolerance)?;
        self.relative_tolerance = relative_tolerance;
        Ok(self)
    }

    /// Returns the maximum number of retries after the first trial.
    #[inline]
    pub fn maximum_backtracking_steps(&self) -> usize {
        self.maximum_backtracking_steps
    }

    /// Returns the fraction of the predicted decrease required by the Armijo condition.
    #[inline]
    pub fn slope_relative_tolerance(&self) -> f64 {
        self.slope_relative_tolerance
    }

    /// Returns the step multiplier used after a rejection.
    #[inline]
    pub fn decrease_factor(&self) -> f64 {
        self.decrease_factor
    }

    /// Returns the multiplier applied to the previous positive step to form the initial guess.
    #[inline]
    pub fn increase_factor(&self) -> f64 {
        self.increase_factor
    }

    /// Returns the upper bound on the first step size of each search.
    #[inline]
    pub fn maximum_learning_rate(&self) -> f64 {
        self.maximum_learning_rate
    }

    /// Returns the absolute allowance in the Armijo bound.
    #[inline]
    pub fn absolute_tolerance(&self) -> f64 {
        self.absolute_tolerance
    }

    /// Returns the coefficient of the current objective value added to the Armijo bound.
    #[inline]
    pub fn relative_tolerance(&self) -> f64 {
        self.relative_tolerance
    }

    /// Returns `max(f(w + η · u) − (1 + δ) · f(w) − η · c · s, 0)` for step size `η` and initial slope `s`. The search
    /// compares this error against the absolute tolerance. A non-finite residual gives positive infinity.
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

        // Restart from a positive guess after a zero step. Multiplying zero by a finite factor would keep the search at
        // the current parameters forever.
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

/// Chooses the first step size of [`ScaleByZoomLinesearch`] before the configured maximum applies.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum InitialGuessStrategy {
    /// Tries `1` on each update. [`Lbfgs`](crate::Lbfgs) uses this strategy to try the full quasi-Newton step first.
    One,

    /// Reuses the previous positive step size. The first search and searches after a zero step start at `1`.
    Keep,
}

/// Diagnostics for [`ScaleByZoomLinesearch`]. The errors describe the selected point, which can precede the last trial.
/// Both errors must be within [`ScaleByZoomLinesearch::tolerance`] for the conditions to hold.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ryft_macros::Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct ZoomLinesearchInfo<P: Parameter> {
    /// Number of active trials as a rank-0 `i32` array.
    linesearch_step_count: P,

    /// Rank-0 decrease error at the selected point, initially positive infinity.
    decrease_error: P,

    /// Rank-0 curvature error at the selected point, initially positive infinity.
    curvature_error: P,
}

impl<P: Parameter> ZoomLinesearchInfo<P> {
    /// Returns the number of active trials across both phases as a rank-0 `i32` array. This excludes repeated
    /// evaluations after the search finishes.
    #[inline]
    pub fn linesearch_step_count(&self) -> &P {
        &self.linesearch_step_count
    }

    /// Returns the non-negative decrease error at the selected point. With approximate decrease enabled, this is the
    /// smaller of the usual and approximate errors. A fallback to the original point records zero.
    #[inline]
    pub fn decrease_error(&self) -> &P {
        &self.decrease_error
    }

    /// Returns the amount by which the absolute slope exceeds the curvature bound at the selected point, clamped to
    /// zero. A non-finite residual gives positive infinity.
    #[inline]
    pub fn curvature_error(&self) -> &P {
        &self.curvature_error
    }
}

parameterized_state! {
    /// Result of [`ScaleByZoomLinesearch`]. The step size, objective value, and errors are rank-0 arrays that use `f64`
    /// if any parameter uses `f64` and `f32` otherwise. The rank-0 trial count uses `i32`.
    ///
    /// The stored gradients have the same structure `S` as the parameters. Each gradient uses `f64` for an `f64`
    /// parameter and `f32` otherwise.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ScaleByZoomLinesearchState<P, S> with family ScaleByZoomLinesearchStateFamily {
        /// Step size applied to the incoming direction, initially `1`.
        learning_rate: P,

        /// Objective value at the selected point, initially positive infinity.
        value: P,

        /// Gradients at the selected point, initially zero.
        gradients: S,

        /// Trial count and errors for the last search.
        info: ZoomLinesearchInfo<P>,
    }
}

impl<P: Parameter, S> ScaleByZoomLinesearchState<P, S> {
    /// Returns the step size that multiplied the incoming direction. A zero step leaves the parameters unchanged.
    #[inline]
    pub fn learning_rate(&self) -> &P {
        &self.learning_rate
    }

    /// Returns the objective value at the selected point, or the current value when the search returns a zero step.
    #[inline]
    pub fn value(&self) -> &P {
        &self.value
    }

    /// Returns the gradients at the selected point. For a deterministic objective, you can reuse these gradients and
    /// [`Self::value`] if the next parameters match that point. A later transformation that changes the update can
    /// invalidate this assumption.
    #[inline]
    pub fn gradients(&self) -> &S {
        &self.gradients
    }

    /// Returns the number of trials and the decrease and curvature errors at the selected point.
    #[inline]
    pub fn info(&self) -> &ZoomLinesearchInfo<P> {
        &self.info
    }
}

/// Scales a proposed descent direction `u` by a step size `η` selected with the zoom search in Algorithms 3.5 and 3.6
/// of [Nocedal and Wright (2006)](https://doi.org/10.1007/978-0-387-40065-5). Use this search when you can evaluate
/// both the objective and its gradients at trial points.
///
/// Supply the current `value` and `gradients` at parameters `w` and a `value_and_gradient_function` in
/// [`UpdateArguments`]. The function must return a rank-0 floating-point objective and gradients with the structure of
/// the parameters. Each update evaluates the function `maximum_linesearch_steps` times, even after acceptance. See the
/// [module documentation](self) for why the search is unrolled.
///
/// # Acceptance Conditions
///
/// Let `φ(η) = f(w + η · u)` and `s(η) = ⟨∇f(w + η · u), u⟩`. The search tests the strong Wolfe conditions for
/// sufficient decrease and curvature, with an absolute tolerance `ε` on each residual.
///
/// ```text
/// φ(η) ≤ φ(0) + c₁ · η · s(0) + ε
/// |s(η)| ≤ c₂ · |s(0)| + ε
/// ```
///
/// Near a minimum, rounding can hide small differences in objective values. The approximate decrease test of [Hager and
/// Zhang (2006)](https://doi.org/10.1145/1132973.1132979) lets the following two bounds replace the first inequality.
/// The curvature condition still applies. To require the usual decrease test, pass [`None`] to
/// [`Self::with_approximate_decrease_relative_tolerance`].
///
/// ```text
/// φ(η) ≤ φ(0) + δ · |φ(0)| + ε
/// s(η) ≤ (2 · c₁ − 1) · s(0) + ε
/// ```
///
/// The defaults are `c₁ = 1e-4`, `c₂ = 0.9`, `ε = 0`, and `δ = 1e-6`.
///
/// # Step Selection
///
/// By default [`InitialGuessStrategy::Keep`] reuses the previous positive step, starting at `1`. The search doubles the
/// step until a trial passes or a pair of trials brackets a candidate. There is no default maximum step size. Inside a
/// bracket the search tries cubic interpolation, then quadratic interpolation, then bisection if neither estimate lies
/// far enough from the endpoints.
///
/// The search selects the first trial that satisfies both conditions. If no trial does, the search prefers the lowest
/// objective among finite trials that met the decrease condition. The search stops expanding at the maximum step unless
/// it finds a bracket. Once a step meets the decrease condition, the search can stop refining a bracket of width at
/// most [`Self::stepsize_precision`] (default `1e-5`).
///
/// If no trial met the decrease condition before the budget ran out, the search uses the final trial if both residuals
/// are finite. A non-finite final residual in this case gives zero updates and preserves the current value and
/// gradients. [`ZoomLinesearchInfo`] reports errors at the selected point. [`ScaleByZoomLinesearchState::gradients`]
/// explains when you can reuse the stored gradients.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByZoomLinesearch {
    /// Maximum number of trials across bracketing and zooming.
    maximum_linesearch_steps: usize,

    /// Upper bound on trial step sizes, or [`None`] for no bound.
    maximum_learning_rate: Option<f64>,

    /// Absolute allowance `ε` for both decrease and curvature errors.
    tolerance: f64,

    /// Multiplier for successive step sizes before the search brackets an interval.
    increase_factor: f64,

    /// Fraction `c₁` of the predicted decrease required by the usual decrease test.
    slope_relative_tolerance: f64,

    /// Fraction `c₂` of the initial slope magnitude allowed by the curvature test.
    curvature_relative_tolerance: f64,

    /// Relative allowance `δ` for approximate decrease, or [`None`] to require the usual decrease test.
    approximate_decrease_relative_tolerance: Option<f64>,

    /// Bracket width at which refinement can stop if a step has met the decrease condition.
    stepsize_precision: f64,

    /// How each search chooses its first trial before applying any upper bound.
    initial_guess_strategy: InitialGuessStrategy,
}

impl ScaleByZoomLinesearch {
    /// Sets a budget of `maximum_linesearch_steps` evaluations across both phases. The search starts with
    /// [`InitialGuessStrategy::Keep`] and doubles the step while looking for a bracket. See [`ScaleByZoomLinesearch`]
    /// for the default tolerances.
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

    /// Caps trial step sizes, including the first guess. Pass [`None`] to remove the cap.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if the supplied bound is nonpositive or non-finite.
    pub fn with_maximum_learning_rate(mut self, maximum_learning_rate: Option<f64>) -> Result<Self, OptimizerError> {
        if let Some(maximum_learning_rate) = maximum_learning_rate {
            validate_positive("maximum_learning_rate", maximum_learning_rate)?;
        }
        self.maximum_learning_rate = maximum_learning_rate;
        Ok(self)
    }

    /// Sets the absolute allowance `ε` for both the decrease and curvature conditions. Zero, the default, requires both
    /// errors to vanish.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `tolerance` is negative or not finite.
    pub fn with_tolerance(mut self, tolerance: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("tolerance", tolerance)?;
        self.tolerance = tolerance;
        Ok(self)
    }

    /// Multiplies the previous trial step by `increase_factor` when expanding the search. Choose a value greater than
    /// `1` to try larger steps. The default is `2`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `increase_factor` is not positive and finite.
    pub fn with_increase_factor(mut self, increase_factor: f64) -> Result<Self, OptimizerError> {
        validate_positive("increase_factor", increase_factor)?;
        self.increase_factor = increase_factor;
        Ok(self)
    }

    /// Sets the fraction `c₁` of the predicted decrease required by the usual decrease test. This also determines the
    /// slope bound for approximate decrease. The default is `1e-4`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `slope_relative_tolerance` is negative or not finite.
    pub fn with_slope_relative_tolerance(mut self, slope_relative_tolerance: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("slope_relative_tolerance", slope_relative_tolerance)?;
        self.slope_relative_tolerance = slope_relative_tolerance;
        Ok(self)
    }

    /// Sets the fraction `c₂` of the initial slope magnitude allowed at the trial point, before adding the absolute
    /// tolerance. Smaller values require a flatter slope. The default is `0.9`.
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

    /// Enables approximate decrease with relative allowance `δ` on the magnitude of the initial objective. The default
    /// is `Some(1e-6)`. Pass [`None`] to require the usual decrease condition. The curvature test applies either way.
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

    /// Sets the bracket width at which the search can stop refining a step that meets the decrease condition. Without
    /// such a step, reaching this width alone does not end the search. The default is `1e-5`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `stepsize_precision` is negative or not finite.
    pub fn with_stepsize_precision(mut self, stepsize_precision: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("stepsize_precision", stepsize_precision)?;
        self.stepsize_precision = stepsize_precision;
        Ok(self)
    }

    /// Chooses the first trial before the maximum step size applies. The default [`InitialGuessStrategy::Keep`] reuses
    /// the previous positive step.
    #[inline]
    pub fn with_initial_guess_strategy(mut self, initial_guess_strategy: InitialGuessStrategy) -> Self {
        self.initial_guess_strategy = initial_guess_strategy;
        self
    }

    /// Returns the number of objective and gradient evaluations per update across both phases.
    #[inline]
    pub fn maximum_linesearch_steps(&self) -> usize {
        self.maximum_linesearch_steps
    }

    /// Returns the upper bound on trial step sizes, or [`None`] for an unbounded search.
    #[inline]
    pub fn maximum_learning_rate(&self) -> Option<f64> {
        self.maximum_learning_rate
    }

    /// Returns the absolute tolerance for both decrease and curvature errors.
    #[inline]
    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// Returns the step multiplier used while looking for a bracket.
    #[inline]
    pub fn increase_factor(&self) -> f64 {
        self.increase_factor
    }

    /// Returns the fraction `c₁` of the predicted decrease required by the usual decrease test.
    #[inline]
    pub fn slope_relative_tolerance(&self) -> f64 {
        self.slope_relative_tolerance
    }

    /// Returns the fraction `c₂` of the initial slope magnitude allowed by the curvature test.
    #[inline]
    pub fn curvature_relative_tolerance(&self) -> f64 {
        self.curvature_relative_tolerance
    }

    /// Returns the relative allowance for approximate decrease, or [`None`] if the search requires the usual decrease
    /// test.
    #[inline]
    pub fn approximate_decrease_relative_tolerance(&self) -> Option<f64> {
        self.approximate_decrease_relative_tolerance
    }

    /// Returns the bracket width at which refinement can stop once a step meets the decrease condition.
    #[inline]
    pub fn stepsize_precision(&self) -> f64 {
        self.stepsize_precision
    }

    /// Returns the strategy for choosing the first step size of each search.
    #[inline]
    pub fn initial_guess_strategy(&self) -> InitialGuessStrategy {
        self.initial_guess_strategy
    }

    /// Returns the non-negative decrease error for the trial `value` and `slope` at `stepsize`, relative to
    /// `initial_value` and `initial_slope` at zero.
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

        // Both approximate bounds must hold, so use their larger residual. Either decrease test suffices, so compare
        // the smaller of the two test errors with the tolerance.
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

    /// Returns the excess of `|slope|` over `c₂ · |initial_slope|`, clamped to zero for finite slopes.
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

        // Only scalar information from the bracket and previous trial determines the next step size. Tracking the best
        // result separately lets both phases share one selection over the full gradient structure per iteration.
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
            // Cap the initial guess and each expansion. Reaching the cap can still produce a bracket to refine.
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

            // Once bracketed, interpolate inside the interval. Inactive iterations reevaluate the selected point so the
            // unrolled loop preserves a fixed callback count.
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

            // Among trials with sufficient decrease, keep the lowest value unless the current trial meets both
            // conditions. If none had sufficient decrease, take the final trial only if both errors are finite.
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

            // During expansion, bracket the step when a trial misses sufficient decrease, stops improving on the
            // previous trial, or has a non-negative slope.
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

            // A narrow bracket alone cannot end the search. Wait until a step meets the decrease condition. At the
            // maximum step, continue if a bracket permits refinement.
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

            // In the zoom phase, a rejection replaces the high endpoint. An improvement replaces the low endpoint. Use
            // the slope to choose the opposite endpoint and save the displaced point for cubic interpolation.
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

/// Scalar data for interpolating the next step of [`ScaleByZoomLinesearch`]. The low endpoint provides the reference
/// value and slope. Its step size can exceed that of the high endpoint.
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

    /// Third step size for cubic interpolation, initially equal to the low endpoint.
    cubic_reference: P,

    /// Objective value at the third point used for cubic interpolation.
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

    /// Estimates an interior minimum. Prefer a cubic estimate, then a quadratic estimate, and bisect when neither
    /// clears the endpoint margins.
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

        // A cubic estimate must clear 20% of the interval at each end and a quadratic estimate must clear 10%. These
        // margins keep successive trials from crowding an endpoint.
        let use_cubic = within(&cubic, &left, &right, &Mul::mul(&delta.fill_like(0.2)?, &delta)?)?;
        let use_quadratic = within(&quadratic, &left, &right, &Mul::mul(&delta.fill_like(0.1)?, &delta)?)?;
        Ok(use_cubic.select(&cubic, &use_quadratic.select(&quadratic, &bisection)?)?)
    }

    /// Keeps the refined interval if zooming has already begun and the new bracket otherwise.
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

/// Creates a rank-0 `i32` trial count and a scalar zero in the widest statistic data type of `parameters`.
fn initial_scalars<P: OptimizerValue, S: Parameterized<P>>(
    name: &str,
    parameters: &S,
) -> Result<(P, P), OptimizerError> {
    let count = initial_count(name, parameters)?;
    let has_f64 = parameters.parameters().any(|parameter| parameter.r#type().data_type() == DataType::F64);
    let scalar = convert_to(&count, if has_f64 { DataType::F64 } else { DataType::F32 })?;
    Ok((count, scalar))
}

/// Reuses a positive step size and substitutes `1` when the previous search could not move.
fn positive_guess<P: OptimizerValue>(previous: &P) -> Result<P, OptimizerError> {
    let positive = previous.compare(&previous.fill_like(0f64)?, ComparisonDirection::GreaterThan)?;
    Ok(positive.select(previous, &previous.fill_like(1f64)?)?)
}

/// Multiplies one update by `stepsize` in its statistic data type, then rounds back to the incoming data type.
fn scale_update<P: OptimizerValue>(update: &P, stepsize: &P) -> Result<P, OptimizerError> {
    let data_type = update.r#type().data_type();
    let precision = statistic_data_type(data_type);
    let scaled = Mul::mul(&convert_to(stepsize, precision)?, &convert_to(update, precision)?)?;
    Ok(convert_to(&scaled, data_type)?)
}

/// Scales all incoming updates by the selected step size. For a zero step, select explicit zeros because multiplying a
/// non-finite direction by zero would still produce NaN.
fn scale_updates<P: OptimizerValue>(mut updates: Vec<P>, stepsize: &P) -> Result<Vec<P>, OptimizerError> {
    let zero = stepsize.compare(&stepsize.fill_like(0f64)?, ComparisonDirection::Equal)?;
    for update in &mut updates {
        *update = zero.select(&update.fill_like(0f64)?, &scale_update(update, stepsize)?)?;
    }
    Ok(updates)
}

/// Builds a trial point using the same rounding as [`apply_updates`](crate::apply_updates) on the returned updates.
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

/// Returns `max(residual, 0)` for a finite residual. NaN and either sign of infinity give positive infinity so they
/// cannot pass a finite tolerance.
fn search_error<P: OptimizerValue>(residual: &P) -> Result<P, OptimizerError> {
    let infinity = residual.fill_like(f64::INFINITY)?;
    let finite = residual.abs()?.compare(&infinity, ComparisonDirection::LessThan)?;
    Ok(finite.select(&residual.max(&residual.fill_like(0f64)?)?, &infinity)?)
}

/// Returns whether `left + margin < point < right − margin`.
fn within<P: OptimizerValue>(point: &P, left: &P, right: &P, margin: &P) -> Result<P, OptimizerError> {
    let above = point.compare(&Add::add(left, margin)?, ComparisonDirection::GreaterThan)?;
    Ok(above.and(&point.compare(&Sub::sub(right, margin)?, ComparisonDirection::LessThan)?)?)
}

/// Returns the local minimizer of the cubic with value `fa` and slope `fpa` at `a` and values `fb` at `b` and `fc` at
/// `c`. A degenerate fit can give NaN or infinity, which fails the interior point test.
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

/// Returns the stationary point of the quadratic with value `fa` and slope `fpa` at `a` and value `fb` at `b`. A
/// vanishing curvature can give a non-finite estimate, so the caller checks the result before using it.
fn quadratic_minimum<P: OptimizerValue>(a: &P, fa: &P, fpa: &P, b: &P, fb: &P) -> Result<P, OptimizerError> {
    let db = Sub::sub(b, a)?;
    let curvature = Div::div(&Sub::sub(&Sub::sub(fb, fa)?, &Mul::mul(fpa, &db)?)?, &Mul::mul(&db, &db)?)?;
    Ok(Sub::sub(a, &Div::div(fpa, &Mul::mul(&a.fill_like(2f64)?, &curvature)?)?)?)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, FillLike, Neg, Reduce, ReductionKind};

    use crate::macros::check_optimizer_builders;
    use crate::tests::{assert_parity, parity_quadratic_updates, state_paths};
    use crate::{Chain, Scale, apply_updates};

    use super::*;

    /// Returns the value of the quadratic objective `Σᵢ xᵢ²` at the single vector leaf of `parameters`.
    // The objective must accept the same type as the parameters, so it borrows a `Vec<Array>` here.
    #[allow(clippy::ptr_arg)]
    fn quadratic(parameters: &Vec<Array>) -> Result<Array, OptimizerError> {
        Ok(Mul::mul(&parameters[0], &parameters[0])?.reduce(&[0], ReductionKind::Sum)?)
    }

    /// Returns the gradient `2 · x` of [`quadratic`] at `parameters`.
    fn quadratic_gradients(parameters: &[Array]) -> Vec<Array> {
        vec![Mul::mul(&parameters[0].fill_like(2f64).unwrap(), &parameters[0]).unwrap()]
    }

    /// Returns the value and gradient of [`quadratic`] at `parameters`.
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

    check_optimizer_builders! {
        let linesearch = ScaleByBacktrackingLinesearch::new(15);
        test_scale_by_backtracking_linesearch_with_slope_relative_tolerance =>
            assert_eq!(linesearch.with_slope_relative_tolerance(0.1).unwrap().slope_relative_tolerance(), 0.1);
        test_scale_by_backtracking_linesearch_with_decrease_factor =>
            assert_eq!(linesearch.with_decrease_factor(0.5).unwrap().decrease_factor(), 0.5);
        test_scale_by_backtracking_linesearch_with_decrease_factor_invalid => assert!(matches!(
            linesearch.with_decrease_factor(0.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`decrease_factor` must be positive and finite but got `0`",
        ));
        test_scale_by_backtracking_linesearch_with_increase_factor =>
            assert_eq!(linesearch.with_increase_factor(f64::INFINITY).unwrap().increase_factor(), f64::INFINITY);
        test_scale_by_backtracking_linesearch_with_increase_factor_invalid => assert!(matches!(
            linesearch.with_increase_factor(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`increase_factor` must be positive but got `NaN`",
        ));
        test_scale_by_backtracking_linesearch_with_maximum_learning_rate =>
            assert_eq!(linesearch.with_maximum_learning_rate(2.0).unwrap().maximum_learning_rate(), 2.0);
        test_scale_by_backtracking_linesearch_with_absolute_tolerance =>
            assert_eq!(linesearch.with_absolute_tolerance(1e-3).unwrap().absolute_tolerance(), 1e-3);
        test_scale_by_backtracking_linesearch_with_absolute_tolerance_invalid => assert!(matches!(
            linesearch.with_absolute_tolerance(-1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`absolute_tolerance` must be finite and non-negative but got `-1`",
        ));
        test_scale_by_backtracking_linesearch_with_relative_tolerance =>
            assert_eq!(linesearch.with_relative_tolerance(1e-2).unwrap().relative_tolerance(), 1e-2);
    }

    #[test]
    fn test_scale_by_backtracking_linesearch_initialize() {
        assert_eq!(
            state_paths(&ScaleByBacktrackingLinesearch::new(15)),
            vec!["$.learning_rate", "$.value", "$.info.linesearch_step_count", "$.info.decrease_error"],
        );

        // A later `f64` parameter sets the search precision even when the first leaf uses `f32`.
        let parameters = (Array::scalar(0f32).unwrap(), Array::scalar(1f64).unwrap());
        let state = ScaleByBacktrackingLinesearch::new(15).initialize(&parameters).unwrap();
        assert_eq!(state.learning_rate(), &Array::scalar(1.0f64).unwrap());
        assert_eq!(state.value(), &Array::scalar(f64::INFINITY).unwrap());
    }

    #[test]
    fn test_scale_by_backtracking_linesearch_update() {
        // For `f(x) = x₁² + x₂²` at `x = (1, 2)`, the direction `u = −∇f(x) = (−2, −4)` gives a slope of `−20`. The
        // first guess `min(1.5 · 1, 1) = 1` leaves the value at `5`, above the bound `5 − 1 · 1e-4 · 20`. The next
        // trial `0.8` passes with `f = 0.6² + 1.2² = 1.8`.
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

        // The next guess is `min(1.5 · 0.8, 1) = 1`. From `x = (−0.6, −1.2)` this reaches `(0.6, 1.2)` with the same
        // value, so the search backtracks once more to `0.8`.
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
        // On this quadratic the ascent direction fails the test at all three step sizes, `1`, `0.8`, and `0.64`. The
        // search returns the last one with a positive decrease error.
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

        // NaN and either sign of infinity fail the decrease test. The reported value must match the retained point.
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

        // The next search restarts with a positive step and reaches the minimizer of `x²`.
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
        // optax.scale_by_backtracking_linesearch(max_backtracking_steps=15))` on the parity quadratic.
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

    check_optimizer_builders! {
        let linesearch = ScaleByZoomLinesearch::new(20).unwrap();
        test_scale_by_zoom_linesearch_with_maximum_learning_rate =>
            assert_eq!(linesearch.with_maximum_learning_rate(Some(2.0)).unwrap().maximum_learning_rate(), Some(2.0));
        test_scale_by_zoom_linesearch_with_maximum_learning_rate_invalid => assert!(matches!(
            linesearch.with_maximum_learning_rate(Some(0.0)),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`maximum_learning_rate` must be positive and finite but got `0`",
        ));
        test_scale_by_zoom_linesearch_with_tolerance =>
            assert_eq!(linesearch.with_tolerance(1e-3).unwrap().tolerance(), 1e-3);
        test_scale_by_zoom_linesearch_with_increase_factor =>
            assert_eq!(linesearch.with_increase_factor(3.0).unwrap().increase_factor(), 3.0);
        test_scale_by_zoom_linesearch_with_slope_relative_tolerance =>
            assert_eq!(linesearch.with_slope_relative_tolerance(1e-3).unwrap().slope_relative_tolerance(), 1e-3);
        test_scale_by_zoom_linesearch_with_curvature_relative_tolerance =>
            assert_eq!(linesearch.with_curvature_relative_tolerance(0.5).unwrap().curvature_relative_tolerance(), 0.5);
        test_scale_by_zoom_linesearch_with_curvature_relative_tolerance_invalid => assert!(matches!(
            linesearch.with_curvature_relative_tolerance(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`curvature_relative_tolerance` must be finite and non-negative but got `NaN`",
        ));
        test_scale_by_zoom_linesearch_with_approximate_decrease_relative_tolerance => assert_eq!(
            linesearch
                .with_approximate_decrease_relative_tolerance(None)
                .unwrap()
                .approximate_decrease_relative_tolerance(),
            None,
        );
        test_scale_by_zoom_linesearch_with_approximate_decrease_relative_tolerance_invalid => assert!(matches!(
            linesearch.with_approximate_decrease_relative_tolerance(Some(-1.0)),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`approximate_decrease_relative_tolerance` must be finite and non-negative but got `-1`",
        ));
        test_scale_by_zoom_linesearch_with_stepsize_precision =>
            assert_eq!(linesearch.with_stepsize_precision(1e-4).unwrap().stepsize_precision(), 1e-4);
        test_scale_by_zoom_linesearch_with_initial_guess_strategy => assert_eq!(
            linesearch.with_initial_guess_strategy(InitialGuessStrategy::One).initial_guess_strategy(),
            InitialGuessStrategy::One,
        );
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
        // For `f(x) = x₁² + x₂²` at `x = (1, 2)`, the direction `u = −∇f(x) = (−2, −4)` gives a slope of `−20`. A step
        // of `1` reaches `(−1, −2)` with unchanged value `5`, giving the bracket `[0, 1]`. The cubic repeats the point
        // `0`, so the quadratic determines the next trial. With values `5` at both ends and initial slope `−20`, its
        // minimum is at `0.5`. This step reaches `(0, 0)` and satisfies both conditions.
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

        // Repeat from the same parameters to isolate the initial guess. `Keep` succeeds at `0.5` immediately, while
        // `One` needs another interpolation.
        let (_, kept) = linesearch.update(direction.clone(), state.clone(), &parameters, &arguments).unwrap();
        assert_eq!(kept.info().linesearch_step_count(), &Array::scalar(1i32).unwrap());
        let linesearch = linesearch.with_initial_guess_strategy(InitialGuessStrategy::One);
        let (_, restarted) = linesearch.update(direction, state, &parameters, &arguments).unwrap();
        assert_eq!(restarted.info().linesearch_step_count(), &Array::scalar(2i32).unwrap());
    }

    #[test]
    fn test_scale_by_zoom_linesearch_update_failure() {
        // Along the ascent direction `u = ∇f(x) = (2, 4)`, a step of `1` gives `f = 45` and brackets `[0, 1]`. The
        // quadratic has its minimum at `−0.5` outside that interval. Bisection tries `0.5` with `f = 20` and `0.25`
        // with `f = 11.25`. All three trials miss sufficient decrease, so the search returns the last finite trial at
        // `0.25`.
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

        // Every trial returns NaN. A zero step must retain the original value and gradients.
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

        // After a zero step, `Keep` restarts from `1` so that the next search can move.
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

        // Each search has two trials. A second step size of `2` passes the decrease test with a worse value than the
        // first. A step size of `3` fails the test. In both cases the value, gradient, and errors must describe the
        // first step, and the count must include both trials.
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

        // The trial point must include the rounding of the `f32` update before addition to the `f64` parameter.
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
        // Optax 9ecde04b: `optax.chain(optax.scale(-1.0), optax.scale_by_zoom_linesearch(max_linesearch_steps=15))` on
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
