//! Choose a step size along a proposed descent direction.
//!
//! In a [`Chain`](crate::Chain), each search takes the incoming updates as the direction `u`. For example, negating the
//! gradients gives the steepest descent direction. Pass the objective value and gradients at the current parameters `w`
//! to [`UpdateArguments::from_value_and_gradients`]. For a standalone search with a direction of your choice, use
//! [`UpdateArguments::from_direction`]. The search evaluates trial points `w + η · u` and returns `η · u` for
//! [`apply_update`](crate::Optimizable::apply_update).
//!
//! [`ScaleByBacktrackingLineSearch`] checks for sufficient decrease using just the objective value at each trial.
//! [`ScaleByZoomLineSearch`] also evaluates gradients to check the slope along `u`. Both searches can return a step
//! that misses a condition when they run out of trials. Read `state.diagnostics().trial_count()` to see how many trials
//! ran. Inspect the errors in [`BacktrackingLineSearchDiagnostics`] or [`ZoomLineSearchDiagnostics`] to see which
//! conditions the step met.
//!
//! Both searches compare values and slopes in `f64` if any parameter uses `f64` and in `f32` otherwise. A trial rounds
//! each scaled update to the incoming data type before adding it to the parameter, just as the caller will. An update
//! rejects finite settings that would become zero or infinity in `f32`. Zoom can still use an extreme curvature
//! coefficient by computing its bound in `f64`.
//!
//! # Objective Evaluations
//!
//! Supply the same function to [`UpdateArguments::with_value_function`] or
//! [`UpdateArguments::with_value_and_gradient_function`] in eager and compiled steps. A search evaluates trials until
//! it finishes or reaches the configured limit. Ryft compiles a single bounded loop. The bound lets reverse mode save
//! intermediate values for the executed trials and can affect the memory needed for gradients.
//!
//! A closure can capture Rust values such as a regularization coefficient. When Ryft traces the [loop](While), the
//! trial parameters belong to a nested trace. Pass arrays from the enclosing step, such as a batch of observations,
//! through [`UpdateArguments::with_value_function_inputs`] or
//! [`UpdateArguments::with_value_and_gradient_function_inputs`]. The search carries these inputs unchanged across
//! trials so gradients can flow back to the enclosing step.

use indexmap::IndexMap;

use ryft_core::{
    Add, And, Compare, ComparisonDirection, Concretizable, Context, DataType, Div, FillLike, Mul, NestedTracer,
    NestedTracingContext, Not, Parameter, ParameterPath, Parameterized, ParameterizedFamily, ProgramError, Select, Sub,
    Value, ValueDirectDispatch, ValueDispatch, ValueDomainDispatch, While, WhileOptions, r#while,
};
use ryft_macros::Parameterized;

use crate::{
    Objective, Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, UpdateArguments, UpdateContext,
    ValidationSource, ValueAndGradientFunction, ValueFunction, apply_parameter_update, filled_statistics,
    initial_count, inner_product, maximum_finite, statistic_type, statistic_type_for, validate_count,
    validate_non_negative, validate_parameters, validate_positive, validate_positive_count_limit,
    validate_positive_f32, validate_scalar, validate_statistics, validate_structure,
};

/// Scalar result of a line search objective for outer array type `P`, parameterized structure `S` and extra inputs `I`.
/// For a single array without extra inputs, use `ObjectiveScalar<P>`. See [`ObjectiveDispatch`].
pub type ObjectiveScalar<P, S = P, I = ()> = <<P as Value>::Dispatch as ObjectiveDispatch<P, S, I>>::Scalar;

impl<'o, P: Value, S> UpdateArguments<'o, P, S> {
    /// Supplies the scalar objective at each trial point for [`ScaleByBacktrackingLineSearch`]. Return a rank-0
    /// floating-point array. Use [`Self::with_value_function_inputs`] to supply extra arrays.
    #[inline]
    pub fn with_value_function(self, objective: &'o Objective<'o, Point<P, S>, ObjectiveScalar<P, S>>) -> Self
    where
        P::Dispatch: ObjectiveDispatch<P, S, (), Inputs = ()>,
    {
        P::Dispatch::value_function(self, &(), move |x, ()| objective(x))
    }

    /// Supplies the objective and its gradients for [`ScaleByZoomLineSearch`]. Return a scalar value and a gradient for
    /// each parameter, as in [`differentiate_at`](ryft_core::differentiate_at) followed by `value_and_gradient`. Use
    /// [`Self::with_value_and_gradient_function_inputs`] to supply extra arrays.
    #[inline]
    pub fn with_value_and_gradient_function(
        self,
        objective: &'o Objective<'o, Point<P, S>, (ObjectiveScalar<P, S>, Point<P, S>)>,
    ) -> Self
    where
        P::Dispatch: ObjectiveDispatch<P, S, (), Inputs = ()>,
    {
        P::Dispatch::value_and_gradient_function(self, &(), move |x, ()| objective(x))
    }

    /// Supplies an objective with extra array inputs such as the current batch.
    #[inline]
    pub fn with_value_function_inputs<I>(
        self,
        inputs: &'o I,
        objective: &'o ObjectiveWithInputs<'o, P, S, I, ObjectiveScalar<P, S, I>>,
    ) -> Self
    where
        P::Dispatch: ObjectiveDispatch<P, S, I>,
    {
        P::Dispatch::value_function(self, inputs, objective)
    }

    /// Supplies the objective and its gradients with extra array inputs. The second argument of `objective` receives
    /// `inputs` at each trial, in the same context as the trial parameters.
    ///
    /// # Examples
    ///
    /// Minimize `(x − target)²` with [`Lbfgs`](crate::Lbfgs). The target stays fixed during the search. Passing it as
    /// an input lets an enclosing computation differentiate the update with respect to the target.
    ///
    /// ```
    /// # use ryft_core::{Add, Array, Mul, Sub};
    /// # use ryft_optimizers::{Lbfgs, Optimizer, OptimizerError, UpdateArguments};
    /// # fn main() -> Result<(), OptimizerError> {
    /// fn objective<P: Add + Sub + Mul>(x: &P, target: &P) -> Result<(P, P), OptimizerError> {
    ///     let difference = Sub::sub(x, target)?;
    ///     Ok((Mul::mul(&difference, &difference)?, Add::add(&difference, &difference)?))
    /// }
    ///
    /// let optimizer = Lbfgs::new();
    /// let x = Array::scalar(3f32)?;
    /// let target = Array::scalar(2f32)?;
    /// let (value, gradient) = objective(&x, &target)?;
    /// let arguments = UpdateArguments::from_value_and_gradients(&value, &gradient)?
    ///     .with_value_and_gradient_function_inputs(&target, &objective);
    /// let (update, state) = optimizer.update(&x, arguments, optimizer.initialize(&x)?)?;
    /// assert_eq!(update, Array::scalar(-1f32)?);
    /// let search = state.line_search().unwrap();
    /// assert_eq!(search.diagnostics().trial_count(), &Array::scalar(1i32)?);
    /// # Ok(())
    /// # }
    /// ```
    #[inline]
    pub fn with_value_and_gradient_function_inputs<I>(
        self,
        inputs: &'o I,
        objective: &'o ObjectiveWithInputs<'o, P, S, I, (ObjectiveScalar<P, S, I>, Point<P, S, I>)>,
    ) -> Self
    where
        P::Dispatch: ObjectiveDispatch<P, S, I>,
    {
        P::Dispatch::value_and_gradient_function(self, inputs, objective)
    }
}

/// Selects the trial values used by an objective function. Host arrays call the Rust function directly. Values whose
/// operations bind through a domain use the domain's bounded loop, including under differentiation and compilation.
///
/// For a single array, the trial point and the scalar result have the same type. Use [`ObjectiveScalar`] to name it in
/// generic code. Both searches require [`Concretizable`] for `bool` so host arrays can stop after a successful trial.
///
/// ```rust
/// # use ryft_core::{Array, Concretizable, Mul, Neg};
/// # use ryft_optimizers::{
/// #     InitialGuessStrategy, ObjectiveDispatch, ObjectiveScalar, Optimizer, OptimizerError, OptimizerValue,
/// #     ScaleByBacktrackingLineSearch, UpdateArguments,
/// # };
/// fn step<P: OptimizerValue + Concretizable<bool>>(x: &P, value: &P, gradient: &P) -> Result<P, OptimizerError>
/// where
///     P::Dispatch: ObjectiveDispatch<P, P, (), Inputs = (), Point = ObjectiveScalar<P>, Scalar: Mul>,
/// {
///     let search = ScaleByBacktrackingLineSearch::new(11)?
///         .with_initial_guess_strategy(InitialGuessStrategy::Fixed(0.5))?;
///     let arguments = UpdateArguments::from_direction(Neg::neg(gradient)?, value, gradient)?
///         .with_value_function(&|x| Ok(Mul::mul(x, x)?));
///     Ok(search.update(x, arguments, search.initialize(x)?)?.0)
/// }
/// # let x = Array::scalar(1f32).unwrap();
/// # let gradient = Array::scalar(2f32).unwrap();
/// # assert_eq!(step(&x, &x, &gradient).unwrap(), Array::scalar(-1f32).unwrap());
/// ```
pub trait ObjectiveDispatch<P: Parameter, S, I>: ValueDispatch {
    /// Type used to evaluate the objective.
    type Scalar;

    /// Trial parameters with the same structure as the current parameters.
    type Point;

    /// Additional inputs in the same context as the trial parameters.
    type Inputs;

    /// Supplies a value-only objective for backtracking.
    fn value_function<'o>(
        arguments: UpdateArguments<'o, P, S>,
        inputs: &'o I,
        run: impl Fn(&Self::Point, &Self::Inputs) -> Result<Self::Scalar, OptimizerError> + Copy + 'o,
    ) -> UpdateArguments<'o, P, S>;

    /// Supplies an objective with gradients for zoom.
    fn value_and_gradient_function<'o>(
        arguments: UpdateArguments<'o, P, S>,
        inputs: &'o I,
        run: impl Fn(&Self::Point, &Self::Inputs) -> Result<(Self::Scalar, Self::Point), OptimizerError> + Copy + 'o,
    ) -> UpdateArguments<'o, P, S>;
}

impl<P: Value<Dispatch = ValueDirectDispatch>, S, I> ObjectiveDispatch<P, S, I> for ValueDirectDispatch {
    type Scalar = P;
    type Point = S;
    type Inputs = I;

    #[inline]
    fn value_function<'o>(
        mut arguments: UpdateArguments<'o, P, S>,
        inputs: &'o I,
        run: impl Fn(&S, &I) -> Result<P, OptimizerError> + Copy + 'o,
    ) -> UpdateArguments<'o, P, S> {
        arguments.context.value_function =
            Some(ValueFunction { objective: Box::new(move |point| run(point, inputs)), backtracking: None });
        arguments
    }

    #[inline]
    fn value_and_gradient_function<'o>(
        mut arguments: UpdateArguments<'o, P, S>,
        inputs: &'o I,
        run: impl Fn(&S, &I) -> Result<(P, S), OptimizerError> + Copy + 'o,
    ) -> UpdateArguments<'o, P, S> {
        arguments.context.value_and_gradient_function =
            Some(ValueAndGradientFunction { objective: Box::new(move |point| run(point, inputs)), zoom: None });
        arguments
    }
}

impl<P, S, I> ObjectiveDispatch<P, S, I> for ValueDomainDispatch
where
    P: Value<Domain: While, Dispatch = ValueDomainDispatch>,
    S: Parameterized<P, Family: ParameterizedFamily<NestedTracer<P::Domain>>>,
    I: Parameterized<P, ParameterStructure: PartialEq, Family: ParameterizedFamily<NestedTracer<P::Domain>>> + Clone,
    NestedTracer<P::Domain>: OptimizerValue,
{
    type Scalar = NestedTracer<P::Domain>;
    type Point = S::To<Self::Scalar>;
    type Inputs = <I::Family as ParameterizedFamily<Self::Scalar>>::To;

    fn value_function<'o>(
        mut arguments: UpdateArguments<'o, P, S>,
        inputs: &'o I,
        run: impl Fn(&Self::Point, &Self::Inputs) -> Result<Self::Scalar, OptimizerError> + Copy + 'o,
    ) -> UpdateArguments<'o, P, S> {
        arguments.context.value_function = Some(ValueFunction {
            objective: Box::new(move |point| evaluate(point, inputs, run)),
            backtracking: Some(Box::new(move |search, parameters, mut trial| {
                trial.line.include_fixed(parameters)?;
                let structure = parameters.parameter_structure();
                let (trial, _) = r#while(
                    |(trial, _)| Ok(trial.active),
                    |(trial, inputs)| {
                        let trial = search.advance(trial, &structure, &|point| run(point, &inputs))?;
                        Ok((trial, inputs))
                    },
                    (trial, inputs.clone()),
                    WhileOptions::new().with_iteration_bound(search.maximum_trial_count)?,
                )?;
                Ok(trial)
            })),
        });
        arguments
    }

    fn value_and_gradient_function<'o>(
        mut arguments: UpdateArguments<'o, P, S>,
        inputs: &'o I,
        run: impl Fn(&Self::Point, &Self::Inputs) -> Result<(Self::Scalar, Self::Point), OptimizerError> + Copy + 'o,
    ) -> UpdateArguments<'o, P, S> {
        arguments.context.value_and_gradient_function = Some(ValueAndGradientFunction {
            objective: Box::new(move |point| evaluate(point, inputs, run)),
            zoom: Some(Box::new(move |search, parameters, mut trial| {
                trial.line.include_fixed(parameters)?;
                let structure = parameters.parameter_structure();
                let (trial, _) = r#while(
                    |(trial, _)| Ok(trial.active),
                    |(trial, inputs)| {
                        let trial = search.advance(trial, &structure, &|point| run(point, &inputs))?;
                        Ok((trial, inputs))
                    },
                    (trial, inputs.clone()),
                    WhileOptions::new().with_iteration_bound(search.maximum_trial_count)?,
                )?;
                Ok(trial)
            })),
        });
        arguments
    }
}

/// Chooses the first step size of [`ScaleByBacktrackingLineSearch`] and [`ScaleByZoomLineSearch`]. Both searches apply
/// their optional maximum step size after computing the guess. The step size or scale factor must be positive and
/// finite.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum InitialGuessStrategy {
    /// Tries the same step size on each update. [`Lbfgs`](crate::Lbfgs) uses `Fixed(1.0)` to try the full quasi-Newton
    /// step first.
    Fixed(f64),

    /// Multiplies the previous positive step size by this factor. The first search and searches after a zero step use
    /// `1` as the previous step size. For example, `ScalePrevious(1.5)` proposes `0.75` after a step of `0.5`.
    ScalePrevious(f64),
}

impl InitialGuessStrategy {
    /// Returns the name and value for validation at configuration time and in the search precision.
    fn named_value(self) -> (&'static str, f64) {
        match self {
            Self::Fixed(step_size) => ("InitialGuessStrategy::Fixed", step_size),
            Self::ScalePrevious(factor) => ("InitialGuessStrategy::ScalePrevious", factor),
        }
    }

    /// Computes the first step size before the search applies its cap.
    fn step_size<P: FillLike + Compare + Select + Mul>(self, previous: &P) -> Result<P, OptimizerError> {
        match self {
            Self::Fixed(step_size) => Ok(previous.fill_like(step_size)?),
            Self::ScalePrevious(factor) => {
                // Scaling a zero step would keep the search at the current parameters forever.
                let positive = previous.compare(&previous.fill_like(0f64)?, ComparisonDirection::GreaterThan)?;
                let previous = positive.select(previous, &previous.fill_like(1f64)?)?;
                if factor == 1.0 {
                    return Ok(previous);
                }
                Ok(Mul::mul(&previous.fill_like(factor)?, &previous)?)
            }
        }
    }
}

/// Diagnostics for the last [`ScaleByBacktrackingLineSearch`]. Compare [`Self::decrease_error`] with the configured
/// absolute tolerance to check whether the step met the decrease condition.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct BacktrackingLineSearchDiagnostics<P: Parameter> {
    /// Number of active trials as a rank-0 `i32` array.
    trial_count: P,

    /// Rank-0 decrease error for the last active trial, initially positive infinity.
    decrease_error: P,
}

impl<P: Parameter> BacktrackingLineSearchDiagnostics<P> {
    /// Returns the number of trials as a rank-0 `i32` array. The count includes the initial guess and every retry.
    #[inline]
    pub fn trial_count(&self) -> &P {
        &self.trial_count
    }

    /// Returns the amount by which the last trial exceeded the Armijo bound before absolute tolerance, clamped to zero.
    /// A non-finite residual gives positive infinity even when the returned step is zero.
    #[inline]
    pub fn decrease_error(&self) -> &P {
        &self.decrease_error
    }
}

/// Result of [`ScaleByBacktrackingLineSearch`] and starting point for its next guess. All statistics are rank-0 arrays.
/// The trial count uses `i32`. The other statistics use `f64` if any parameter uses `f64` and `f32` otherwise.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ScaleByBacktrackingLineSearchState<P: Parameter> {
    /// Step size returned by the last search, initially `1`.
    step_size: P,

    /// Objective value at the returned step, initially positive infinity.
    value: P,

    /// Trial count and decrease error for the last search.
    diagnostics: BacktrackingLineSearchDiagnostics<P>,
}

impl<P: Parameter> ScaleByBacktrackingLineSearchState<P> {
    /// Returns the step size that multiplied the incoming updates. A zero step leaves the parameters unchanged.
    #[inline]
    pub fn step_size(&self) -> &P {
        &self.step_size
    }

    /// Returns the objective value at the selected point, or the current value when the search discards a non-finite
    /// trial.
    #[inline]
    pub fn value(&self) -> &P {
        &self.value
    }

    /// Returns the trial count and decrease error for the last search.
    #[inline]
    pub fn diagnostics(&self) -> &BacktrackingLineSearchDiagnostics<P> {
        &self.diagnostics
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
/// absolute tolerance. The search applies the optional cap to the step size proposed by [`InitialGuessStrategy`]. Each
/// rejection multiplies `η` by the decrease factor.
///
/// If no trial passes and the last decrease error is finite, the search returns the last step. If the final value or
/// residual is non-finite, the search returns zero updates and keeps the current objective value. Compare
/// [`BacktrackingLineSearchDiagnostics::decrease_error`] with [`Self::absolute_tolerance`] to distinguish acceptance
/// from a fallback.
///
/// Supply the current value and gradients with [`UpdateArguments::from_value_and_gradients`] or
/// [`UpdateArguments::from_direction`]. Use [`UpdateArguments::with_value_function`] to evaluate the rank-0
/// floating-point objective at each trial point.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByBacktrackingLineSearch {
    /// Maximum number of trials per update, including the initial guess.
    maximum_trial_count: usize,

    /// Fraction `c` of the predicted decrease required by the Armijo condition.
    slope_relative_tolerance: f64,

    /// Step multiplier after a rejected trial.
    decrease_factor: f64,

    /// Upper bound on the first trial of each search, or [`None`] for no bound.
    maximum_step_size: Option<f64>,

    /// Absolute allowance `ε` in the Armijo bound.
    absolute_tolerance: f64,

    /// Coefficient `δ` of the additional term `δ · f(w)` in the Armijo bound.
    relative_tolerance: f64,

    /// How each search chooses its first trial before applying any upper bound.
    initial_guess_strategy: InitialGuessStrategy,
}

impl ScaleByBacktrackingLineSearch {
    /// Tries at most `maximum_trial_count` step sizes per update, including the initial guess. Set the limit to `1` to
    /// test only that guess.
    ///
    /// By default, the search multiplies the previous step by `1.5`, caps the guess at `1` and multiplies by `0.8`
    /// after a rejection. The slope coefficient is `1e-4` and the absolute and relative tolerances are both zero.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `maximum_trial_count` is zero or exceeds `i32::MAX`.
    #[inline]
    pub fn new(maximum_trial_count: usize) -> Result<Self, OptimizerError> {
        validate_positive_count_limit("maximum_trial_count", maximum_trial_count)?;
        Ok(Self {
            maximum_trial_count,
            slope_relative_tolerance: 1e-4,
            decrease_factor: 0.8,
            maximum_step_size: Some(1.0),
            absolute_tolerance: 0.0,
            relative_tolerance: 0.0,
            initial_guess_strategy: InitialGuessStrategy::ScalePrevious(1.5),
        })
    }

    /// Sets the fraction `c` of the predicted decrease required for acceptance. A larger fraction requires a larger
    /// decrease along a descent direction.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `slope_relative_tolerance` is negative or not finite.
    #[inline]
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
    #[inline]
    pub fn with_decrease_factor(mut self, decrease_factor: f64) -> Result<Self, OptimizerError> {
        validate_positive("decrease_factor", decrease_factor)?;
        self.decrease_factor = decrease_factor;
        Ok(self)
    }

    /// Caps the first step size of each search. The default cap is `1`. Pass [`None`] to remove the cap.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if the supplied bound is non-positive or non-finite.
    #[inline]
    pub fn with_maximum_step_size(mut self, maximum_step_size: Option<f64>) -> Result<Self, OptimizerError> {
        if let Some(maximum_step_size) = maximum_step_size {
            validate_positive("maximum_step_size", maximum_step_size)?;
        }
        self.maximum_step_size = maximum_step_size;
        Ok(self)
    }

    /// Allows the trial objective to exceed the Armijo bound by up to `absolute_tolerance`. The default is zero.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `absolute_tolerance` is negative or not finite.
    #[inline]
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
    #[inline]
    pub fn with_relative_tolerance(mut self, relative_tolerance: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("relative_tolerance", relative_tolerance)?;
        self.relative_tolerance = relative_tolerance;
        Ok(self)
    }

    /// Chooses the first step size before applying [`Self::maximum_step_size`]. The default
    /// [`ScalePrevious(1.5)`](InitialGuessStrategy::ScalePrevious) multiplies the previous positive step by `1.5`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if the step size or scale factor is non-positive or non-finite.
    #[inline]
    pub fn with_initial_guess_strategy(
        mut self,
        initial_guess_strategy: InitialGuessStrategy,
    ) -> Result<Self, OptimizerError> {
        let (name, value) = initial_guess_strategy.named_value();
        validate_positive(name, value)?;
        self.initial_guess_strategy = initial_guess_strategy;
        Ok(self)
    }

    /// Returns the maximum number of trials per update, including the initial guess.
    #[inline]
    pub fn maximum_trial_count(&self) -> usize {
        self.maximum_trial_count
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

    /// Returns the upper bound on the first step size of each search, or [`None`] for an unbounded search.
    #[inline]
    pub fn maximum_step_size(&self) -> Option<f64> {
        self.maximum_step_size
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

    /// Returns the strategy for choosing the first step size of each search.
    #[inline]
    pub fn initial_guess_strategy(&self) -> InitialGuessStrategy {
        self.initial_guess_strategy
    }

    /// Evaluates one Armijo trial. Only retries apply the decrease factor.
    fn advance<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        mut trial: BacktrackingTrial<P>,
        structure: &S::ParameterStructure,
        objective: &Objective<'_, S, P>,
    ) -> Result<BacktrackingTrial<P>, OptimizerError> {
        let state = &mut trial.result;
        let trial_count = &state.diagnostics.trial_count;
        let previous = &state.step_size;
        let retry = trial_count.greater_than(&trial_count.fill_like(0i32)?)?;
        let smaller = Mul::mul(&previous.fill_like(self.decrease_factor)?, previous)?;
        let step_size = retry.select(&smaller, previous)?;
        let value = objective(&trial.line.candidate::<S>(structure, &step_size)?)?;
        validate_scalar("objective", &value, ValidationSource::Input)?;
        let value = value.convert_to(step_size.r#type().data_type())?;
        let slope =
            Mul::mul(&Mul::mul(&step_size, &step_size.fill_like(self.slope_relative_tolerance)?)?, &trial.slope)?;
        let error = search_error(&Sub::sub(&Sub::sub(&value, &trial.relative_value)?, &slope)?)?;
        state.step_size = step_size;
        state.value = value;
        trial.active = error.greater_than(&error.fill_like(self.absolute_tolerance)?)?;
        state.diagnostics.decrease_error = error;
        state.diagnostics.trial_count = Add::add(trial_count, &trial_count.fill_like(1i32)?)?;
        Ok(trial)
    }
}

impl<P: OptimizerValue + Concretizable<bool>> Optimizer<P> for ScaleByBacktrackingLineSearch {
    type State<S: Parameterized<P>> = ScaleByBacktrackingLineSearchState<P>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let (trial_count, scalar) = initial_scalars(self, parameters)?;
        Ok(ScaleByBacktrackingLineSearchState {
            step_size: scalar.fill_like(1f64)?,
            value: scalar.fill_like(f64::INFINITY)?,
            diagnostics: BacktrackingLineSearchDiagnostics {
                trial_count,
                decrease_error: scalar.fill_like(f64::INFINITY)?,
            },
        })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        updates: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let value = context.require_value(self)?;
        let objective_gradients = context.require_gradients(self)?;
        let paths = validate_parameters(&updates, parameters)?;
        validate_structure("gradients", &paths, objective_gradients)?;

        validate_scalar("step_size", &state.step_size, ValidationSource::State)?;
        validate_count("trial_count", &state.diagnostics.trial_count)?;
        let data_type = state.step_size.r#type().data_type();
        validate_search_constants(
            data_type,
            &[
                ("maximum_step_size", self.maximum_step_size.unwrap_or(1.0)),
                self.initial_guess_strategy.named_value(),
                ("decrease_factor", self.decrease_factor),
                ("absolute_tolerance", self.absolute_tolerance),
                ("relative_tolerance", self.relative_tolerance),
                ("slope_relative_tolerance", self.slope_relative_tolerance),
            ],
        )?;

        let structure = updates.parameter_structure();
        let updates = updates.into_parameters().collect::<Vec<_>>();
        let slope = inner_product("slope", &updates, objective_gradients, data_type)?.convert_to(data_type)?;
        let value = value.convert_to(data_type)?;

        let mut step_size = self.initial_guess_strategy.step_size(&state.step_size)?;
        if let Some(maximum) = self.maximum_step_size {
            step_size = step_size.minimum(&step_size.fill_like(maximum)?)?;
        }

        let infinity = value.fill_like(f64::INFINITY)?;
        let trial_count = state.diagnostics.trial_count.fill_like(0i32)?;
        let mut trial = BacktrackingTrial {
            active: trial_count.equal(&trial_count)?,
            line: SearchLine { paths, parameters: parameters.parameters().cloned().collect(), updates, selected: None },
            slope,
            relative_value: Mul::mul(&value.fill_like(1.0 + self.relative_tolerance)?, &value)?,
            result: ScaleByBacktrackingLineSearchState {
                step_size,
                value: value.clone(),
                diagnostics: BacktrackingLineSearchDiagnostics { trial_count, decrease_error: infinity.clone() },
            },
        };

        if let Some(ValueFunction { backtracking: Some(run), .. }) = &context.value_function {
            trial = run(self, parameters, trial)?;
        } else {
            let objective = context.require_value_function(self)?;
            let parameter_structure = parameters.parameter_structure();
            for _ in 0..self.maximum_trial_count {
                trial = self.advance(trial, &parameter_structure, objective)?;
                if !trial.active.concretize()? {
                    break;
                }
            }
        }

        let mut state = trial.result;
        let infinite = state.diagnostics.decrease_error.equal(&infinity)?;
        state.step_size = infinite.select(&state.step_size.fill_like(0f64)?, &state.step_size)?;
        state.value = infinite.select(&value, &state.value)?;
        let updates = scale_updates(trial.line.updates, &state.step_size)?;
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

/// Diagnostics for [`ScaleByZoomLineSearch`]. The errors describe the selected point, which can precede the last trial.
/// Both errors must be within [`ScaleByZoomLineSearch::tolerance`] for the conditions to hold.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ZoomLineSearchDiagnostics<P: Parameter> {
    /// Number of active trials as a rank-0 `i32` array.
    trial_count: P,

    /// Rank-0 decrease error at the selected point, initially positive infinity.
    decrease_error: P,

    /// Rank-0 curvature error at the selected point, initially positive infinity.
    curvature_error: P,
}

impl<P: Parameter> ZoomLineSearchDiagnostics<P> {
    /// Returns the number of trials across both phases as a rank-0 `i32` array.
    #[inline]
    pub fn trial_count(&self) -> &P {
        &self.trial_count
    }

    /// Returns the non-negative decrease error at the selected point. With approximate decrease enabled, this is the
    /// smaller of the usual and approximate errors. A fallback to the original point records zero.
    #[inline]
    pub fn decrease_error(&self) -> &P {
        &self.decrease_error
    }

    /// Returns the amount by which the absolute slope exceeds the curvature bound at the selected point, clamped to
    /// zero. A non-finite slope gives positive infinity even if the bound is disabled.
    #[inline]
    pub fn curvature_error(&self) -> &P {
        &self.curvature_error
    }
}

/// Result of [`ScaleByZoomLineSearch`]. The step size, objective value, and errors are rank-0 arrays that use `f64`
/// if any parameter uses `f64` and `f32` otherwise. The rank-0 trial count uses `i32`.
///
/// The stored gradients have the same structure `S` as the parameters. Each gradient uses `f64` for an `f64`
/// parameter and `f32` otherwise.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ScaleByZoomLineSearchState<P: Parameter, S: Parameterized<P>> {
    /// Step size applied to the incoming direction, initially `1`.
    step_size: P,

    /// Objective value at the selected point, initially positive infinity.
    value: P,

    /// Gradients at the selected point, initially zero.
    gradients: S,

    /// Trial count and errors for the last search.
    diagnostics: ZoomLineSearchDiagnostics<P>,
}

impl<P: Parameter, S: Parameterized<P>> ScaleByZoomLineSearchState<P, S> {
    /// Returns the step size that multiplied the incoming direction. A zero step leaves the parameters unchanged.
    #[inline]
    pub fn step_size(&self) -> &P {
        &self.step_size
    }

    /// Returns the objective value at the selected point, or the current value when the search returns a zero step.
    #[inline]
    pub fn value(&self) -> &P {
        &self.value
    }

    /// Returns the gradients at the selected point. For a deterministic objective, you can reuse these gradients and
    /// [`Self::value`] if the next parameters match that point and the cache precision suffices. A later transformation
    /// that changes the update can invalidate this assumption.
    #[inline]
    pub fn gradients(&self) -> &S {
        &self.gradients
    }

    /// Returns the number of trials and the decrease and curvature errors at the selected point.
    #[inline]
    pub fn diagnostics(&self) -> &ZoomLineSearchDiagnostics<P> {
        &self.diagnostics
    }
}

/// Scales a proposed descent direction `u` by a step size `η` selected with the zoom search in Algorithms 3.5 and 3.6
/// of [Nocedal and Wright (2006)](https://doi.org/10.1007/978-0-387-40065-5). Use this search when you can evaluate
/// both the objective and its gradients at trial points.
///
/// Supply the current value and gradients with [`UpdateArguments::from_value_and_gradients`] or
/// [`UpdateArguments::from_direction`]. The function passed to [`UpdateArguments::with_value_and_gradient_function`]
/// must return a rank-0 floating-point objective value and gradients with the structure of the parameters at each
/// trial point.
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
/// Near a minimum, rounding can hide small differences in objective values. The approximate decrease test of
/// [Hager and Zhang (2006)](https://doi.org/10.1145/1132973.1132979) lets the following two bounds replace the first
/// inequality. The curvature condition still applies. To require the usual decrease test, pass [`None`] to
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
/// By default, [`ScalePrevious(1.0)`](InitialGuessStrategy::ScalePrevious) reuses the previous positive step, starting
/// at `1`. The search doubles the step until a trial passes or a pair of trials brackets a candidate. There is no
/// default maximum step size. Inside a bracket the search tries cubic interpolation, then quadratic interpolation, then
/// bisection if neither estimate lies far enough from the endpoints.
///
/// The search selects the first trial that satisfies both conditions. If no trial does, the search prefers the lowest
/// objective among finite trials that met the decrease condition. The search stops expanding at the maximum step unless
/// it finds a bracket. Once a step meets the decrease condition, the search can stop refining a bracket of width at
/// most [`Self::step_size_precision`] (default `1e-5`).
///
/// Ryft applies the absolute tolerance when deciding whether to bracket or refine, including when the decrease error
/// is positive. A trial within tolerance can therefore keep expanding if its slope is still too negative.
/// The fallback keeps the best sufficient decrease across both phases, even when a later trial also passes that test.
///
/// If no trial met the decrease condition before the budget ran out, the search uses the final trial if both residuals
/// are finite. A non-finite final residual in this case gives zero updates and preserves the current value and
/// gradients. [`ZoomLineSearchDiagnostics`] reports errors at the selected point.
/// [`ScaleByZoomLineSearchState::gradients`] explains when you can reuse the stored gradients.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByZoomLineSearch {
    /// Maximum number of trials across bracketing and zooming.
    maximum_trial_count: usize,

    /// Upper bound on trial step sizes, or [`None`] for no bound.
    maximum_step_size: Option<f64>,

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
    step_size_precision: f64,

    /// How each search chooses its first trial before applying any upper bound.
    initial_guess_strategy: InitialGuessStrategy,
}

impl ScaleByZoomLineSearch {
    /// Tries at most `maximum_trial_count` step sizes per update, including the initial guess. Bracketing and zooming
    /// share this limit. The search reuses the previous positive step and doubles the step while looking for a bracket.
    /// See [`ScaleByZoomLineSearch`] for the default tolerances.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `maximum_trial_count` is zero or exceeds `i32::MAX`.
    #[inline]
    pub fn new(maximum_trial_count: usize) -> Result<Self, OptimizerError> {
        validate_positive_count_limit("maximum_trial_count", maximum_trial_count)?;
        Ok(Self {
            maximum_trial_count,
            maximum_step_size: None,
            tolerance: 0.0,
            increase_factor: 2.0,
            slope_relative_tolerance: 1e-4,
            curvature_relative_tolerance: 0.9,
            approximate_decrease_relative_tolerance: Some(1e-6),
            step_size_precision: 1e-5,
            initial_guess_strategy: InitialGuessStrategy::ScalePrevious(1.0),
        })
    }

    /// Caps trial step sizes, including the first guess. Pass [`None`] to remove the cap.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if the supplied bound is non-positive or non-finite.
    #[inline]
    pub fn with_maximum_step_size(mut self, maximum_step_size: Option<f64>) -> Result<Self, OptimizerError> {
        if let Some(maximum_step_size) = maximum_step_size {
            validate_positive("maximum_step_size", maximum_step_size)?;
        }
        self.maximum_step_size = maximum_step_size;
        Ok(self)
    }

    /// Sets the absolute allowance `ε` for both the decrease and curvature conditions. Zero, the default, requires both
    /// errors to vanish.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `tolerance` is negative or not finite.
    #[inline]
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
    #[inline]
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
    #[inline]
    pub fn with_slope_relative_tolerance(mut self, slope_relative_tolerance: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("slope_relative_tolerance", slope_relative_tolerance)?;
        self.slope_relative_tolerance = slope_relative_tolerance;
        Ok(self)
    }

    /// Sets the fraction `c₂` of the initial slope magnitude allowed at the trial point, before adding the absolute
    /// tolerance. Smaller values require a flatter slope. The default is `0.9`. Positive infinity disables the
    /// curvature bound but still requires finite slopes.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `curvature_relative_tolerance` is negative or NaN.
    #[inline]
    pub fn with_curvature_relative_tolerance(
        mut self,
        curvature_relative_tolerance: f64,
    ) -> Result<Self, OptimizerError> {
        if curvature_relative_tolerance.is_nan() || curvature_relative_tolerance < 0.0 {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!(
                    "`curvature_relative_tolerance` must be non-negative but got `{curvature_relative_tolerance}`",
                ),
            });
        }
        self.curvature_relative_tolerance = curvature_relative_tolerance;
        Ok(self)
    }

    /// Enables approximate decrease with relative allowance `δ` on the magnitude of the initial objective. The default
    /// is `Some(1e-6)`. Pass [`None`] to require the usual decrease condition. The curvature test applies either way.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when the tolerance is negative or not finite.
    #[inline]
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

    /// Sets the bracket width at which the search can stop refining a step that meets the decrease condition.
    /// Without such a step, reaching this width alone does not end the search. The default is `1e-5`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `step_size_precision` is negative or not finite.
    #[inline]
    pub fn with_step_size_precision(mut self, step_size_precision: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("step_size_precision", step_size_precision)?;
        self.step_size_precision = step_size_precision;
        Ok(self)
    }

    /// Chooses the first step size before applying [`Self::maximum_step_size`]. The default
    /// [`ScalePrevious(1.0)`](InitialGuessStrategy::ScalePrevious) reuses the previous positive step.
    /// [`Self::increase_factor`] controls subsequent expansions.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if the step size or scale factor is non-positive or non-finite.
    #[inline]
    pub fn with_initial_guess_strategy(
        mut self,
        initial_guess_strategy: InitialGuessStrategy,
    ) -> Result<Self, OptimizerError> {
        let (name, value) = initial_guess_strategy.named_value();
        validate_positive(name, value)?;
        self.initial_guess_strategy = initial_guess_strategy;
        Ok(self)
    }

    /// Returns the maximum number of trials across both phases, including the initial guess.
    #[inline]
    pub fn maximum_trial_count(&self) -> usize {
        self.maximum_trial_count
    }

    /// Returns the upper bound on trial step sizes, or [`None`] for an unbounded search.
    #[inline]
    pub fn maximum_step_size(&self) -> Option<f64> {
        self.maximum_step_size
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
    pub fn step_size_precision(&self) -> f64 {
        self.step_size_precision
    }

    /// Returns the strategy for choosing the first step size of each search.
    #[inline]
    pub fn initial_guess_strategy(&self) -> InitialGuessStrategy {
        self.initial_guess_strategy
    }

    /// Returns the non-negative decrease error for the trial `value` and `slope` at `step_size`, relative to
    /// `initial_value` and `initial_slope` at zero.
    fn decrease_error<P: OptimizerValue>(
        &self,
        step_size: &P,
        value: &P,
        slope: &P,
        initial_value: &P,
        initial_slope: &P,
    ) -> Result<P, OptimizerError> {
        let slope_term =
            Mul::mul(&Mul::mul(&step_size.fill_like(self.slope_relative_tolerance)?, step_size)?, initial_slope)?;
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
            error = approximate_error.maximum(&value_difference)?.minimum(&error)?;
        }

        search_error(&error)
    }

    /// Returns the largest permitted absolute slope before the absolute tolerance applies. Capping the bound at
    /// the largest finite value admits every finite slope when the bound overflows or the caller disables it.
    fn curvature_bound<P: OptimizerValue>(&self, initial_slope: &P) -> Result<P, OptimizerError> {
        let data_type = initial_slope.r#type().data_type();
        let maximum = initial_slope.fill_like(maximum_finite(data_type))?;
        let tolerance = self.curvature_relative_tolerance;
        if tolerance == f64::INFINITY {
            return Ok(maximum);
        }

        // A finite coefficient can overflow or vanish when narrowed before multiplication.
        let slope = if tolerance > f32::MAX as f64 || (tolerance > 0.0 && tolerance < f32::MIN_POSITIVE as f64) {
            initial_slope.convert_to(DataType::F64)?
        } else {
            initial_slope.clone()
        };
        let bound = Mul::mul(&slope.fill_like(tolerance)?, &slope.abs()?)?;
        Ok(bound.convert_to(data_type)?.minimum(&maximum)?)
    }

    /// Advances either expansion or refinement and keeps the best sufficient-decrease fallback.
    fn advance<P: OptimizerValue + Concretizable<bool>, S: Parameterized<P>>(
        &self,
        trial: ZoomTrial<P>,
        structure: &S::ParameterStructure,
        value_and_gradient_function: &Objective<'_, S, (P, S)>,
    ) -> Result<ZoomTrial<P>, OptimizerError> {
        let ZoomTrial {
            line,
            active: _,
            bracketed,
            interval,
            previous_step_size,
            previous_value,
            previous_slope,
            initial_value,
            initial_slope,
            curvature_bound,
            step_size_guess,
            mut result,
        } = trial;
        let data_type = initial_value.r#type().data_type();
        let zero = initial_value.fill_like(0f64)?;
        let infinity = zero.fill_like(f64::INFINITY)?;
        let tolerance = zero.fill_like(self.tolerance)?;
        let increase_factor = zero.fill_like(self.increase_factor)?;
        let step_size_precision = zero.fill_like(self.step_size_precision)?;
        let maximum = self.maximum_step_size.map(|maximum| zero.fill_like(maximum)).transpose()?;
        let trial_count = &result.diagnostics.trial_count;
        let one_trial = trial_count.fill_like(1i32)?;
        let first = trial_count.equal(&trial_count.fill_like(0i32)?)?;
        let last = trial_count.equal(&trial_count.fill_like((self.maximum_trial_count - 1) as i32)?)?;

        // Cap the initial guess and each expansion. Reaching the cap can still produce a bracket to refine.
        let mut search_step_size = first.select(&step_size_guess, &Mul::mul(&increase_factor, &previous_step_size)?)?;
        let maximum_reached = if let Some(maximum) = &maximum {
            let reached = search_step_size.compare(maximum, ComparisonDirection::GreaterThanOrEqual)?;
            search_step_size = search_step_size.minimum(maximum)?;
            Some(reached)
        } else {
            None
        };

        // Skip interpolation only when the bracket is known to be absent. A symbolic predicate needs both choices.
        let step_size = match bracketed.concretize() {
            Ok(false) => search_step_size,
            Ok(true) | Err(ProgramError::Concretization { .. }) => {
                bracketed.select(&interval.middle()?, &search_step_size)?
            }
            Err(error) => return Err(error.into()),
        };

        let candidate = line.candidate::<S>(structure, &step_size)?;
        let (new_value, new_gradients) = value_and_gradient_function(&candidate)?;
        validate_scalar("objective", &new_value, ValidationSource::Input)?;
        validate_structure("gradients", &line.paths, &new_gradients)?;

        let new_value = new_value.convert_to(data_type)?;
        let new_gradients = if let Some(selected) = &line.selected {
            let gradients = new_gradients.parameters().collect::<Vec<_>>();
            selected.iter().map(|&index| gradients[index].clone()).collect::<Vec<_>>()
        } else {
            new_gradients.into_parameters().collect()
        };
        let new_slope = inner_product("slope", &line.updates, &new_gradients, data_type)?.convert_to(data_type)?;
        let decrease_error = self.decrease_error(&step_size, &new_value, &new_slope, &initial_value, &initial_slope)?;
        let curvature_error = search_error(&Sub::sub(&new_slope.abs()?, &curvature_bound)?)?;
        let finite = decrease_error.maximum(&curvature_error)?.compare(&infinity, ComparisonDirection::LessThan)?;
        let sufficient = finite.and(&decrease_error.compare(&tolerance, ComparisonDirection::LessThanOrEqual)?)?;
        let satisfied = sufficient.and(&curvature_error.compare(&tolerance, ComparisonDirection::LessThanOrEqual)?)?;

        // Among trials with sufficient decrease, keep the lowest value unless the current trial meets both
        // conditions. If none had sufficient decrease, take the final trial only if both errors are finite.
        let no_safe_step = result.step_size.compare(&zero, ComparisonDirection::Equal)?;
        let better = new_value.compare(&result.value, ComparisonDirection::LessThan)?;
        let improve = sufficient.and(&no_safe_step.or(&better)?)?;
        let take = satisfied.or(&improve)?.or(&last.and(&no_safe_step)?.and(&finite)?)?;
        result.step_size = take.select(&step_size, &result.step_size)?;
        result.value = take.select(&new_value, &result.value)?;
        result.diagnostics.decrease_error = take.select(&decrease_error, &result.diagnostics.decrease_error)?;
        result.diagnostics.curvature_error = take.select(&curvature_error, &result.diagnostics.curvature_error)?;
        result.diagnostics.trial_count = Add::add(trial_count, &one_trial)?;
        for (gradient, best) in new_gradients.iter().zip(&mut result.gradients) {
            let gradient = gradient.convert_to(best.r#type().data_type())?;
            *best = take.select(&gradient, best)?;
        }

        // During expansion, a failed decrease, a stalled value or a non-negative slope gives a bracket.
        let rejected = Not::not(&sufficient)?;
        let stalled = new_value.compare(&previous_value, ComparisonDirection::GreaterThanOrEqual)?;
        let high_is_trial = rejected.or(&Not::not(&first)?.and(&stalled)?)?;
        let low_is_trial =
            new_slope.compare(&zero, ComparisonDirection::GreaterThanOrEqual)?.and(&Not::not(&high_is_trial)?)?;
        let found = high_is_trial.or(&low_is_trial)?;

        let low = low_is_trial.select(&step_size, &previous_step_size)?;
        let value_low = low_is_trial.select(&new_value, &previous_value)?;
        let bracket = ZoomInterval {
            cubic_reference: low.clone(),
            value_cubic_reference: value_low.clone(),
            low,
            value_low,
            slope_low: low_is_trial.select(&new_slope, &previous_slope)?,
            high: low_is_trial.select(&previous_step_size, &step_size)?,
            value_high: low_is_trial.select(&previous_value, &new_value)?,
        };

        // A narrow bracket alone cannot end the search. Wait until a step meets the decrease condition. At the
        // maximum step, continue if a bracket permits refinement.
        let width = Sub::sub(&interval.high, &interval.low)?;
        let narrow = width.abs()?.compare(&step_size_precision, ComparisonDirection::LessThanOrEqual)?;
        let has_safe_step = result.step_size.compare(&zero, ComparisonDirection::GreaterThan)?;
        let mut done = satisfied.or(&bracketed.and(&narrow)?.and(&has_safe_step)?)?;
        if let Some(reached) = maximum_reached {
            done = done.or(&reached.and(&Not::not(&bracketed.or(&found)?)?)?)?;
        }
        let active = Not::not(&done)?;

        // In the zoom phase, a rejection replaces the high endpoint. An improvement replaces the low endpoint. Use
        // the slope to choose the opposite endpoint and save the displaced point for cubic interpolation.
        let replace_high =
            rejected.or(&new_value.compare(&interval.value_low, ComparisonDirection::GreaterThanOrEqual)?)?;
        let exchange = Mul::mul(&new_slope, &width)?.compare(&zero, ComparisonDirection::GreaterThanOrEqual)?;
        let high_moved = replace_high.or(&exchange)?;

        let zoom = ZoomInterval {
            low: replace_high.select(&interval.low, &step_size)?,
            value_low: replace_high.select(&interval.value_low, &new_value)?,
            slope_low: replace_high.select(&interval.slope_low, &new_slope)?,
            high: replace_high.select(&step_size, &exchange.select(&interval.low, &interval.high)?)?,
            value_high: replace_high
                .select(&new_value, &exchange.select(&interval.value_low, &interval.value_high)?)?,
            cubic_reference: high_moved.select(&interval.high, &interval.low)?,
            value_cubic_reference: high_moved.select(&interval.value_high, &interval.value_low)?,
        };

        Ok(ZoomTrial {
            line,
            active,
            bracketed: bracketed.or(&found)?,
            interval: ZoomInterval::select(&bracketed, zoom, bracket)?,
            previous_step_size: step_size,
            previous_value: new_value,
            previous_slope: new_slope,
            initial_value,
            initial_slope,
            curvature_bound,
            step_size_guess,
            result,
        })
    }
}

impl<P: OptimizerValue + Concretizable<bool>> Optimizer<P> for ScaleByZoomLineSearch {
    type State<S: Parameterized<P>> = ScaleByZoomLineSearchState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let (trial_count, scalar) = initial_scalars(self, parameters)?;
        Ok(ScaleByZoomLineSearchState {
            step_size: scalar.fill_like(1f64)?,
            value: scalar.fill_like(f64::INFINITY)?,
            gradients: filled_statistics(parameters, 0.0, None)?,
            diagnostics: ZoomLineSearchDiagnostics {
                trial_count,
                decrease_error: scalar.fill_like(f64::INFINITY)?,
                curvature_error: scalar.fill_like(f64::INFINITY)?,
            },
        })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        updates: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let value = context.require_value(self)?;
        let objective_gradients = context.require_gradients(self)?;
        let paths = validate_parameters(&updates, parameters)?;

        validate_structure("gradients", &paths, objective_gradients)?;
        validate_statistics("gradients", &paths, &state.gradients, parameters)?;

        validate_scalar("step_size", &state.step_size, ValidationSource::State)?;
        validate_count("trial_count", &state.diagnostics.trial_count)?;

        let data_type = state.step_size.r#type().data_type();
        validate_search_constants(
            data_type,
            &[
                ("maximum_step_size", self.maximum_step_size.unwrap_or(1.0)),
                self.initial_guess_strategy.named_value(),
                ("increase_factor", self.increase_factor),
                ("tolerance", self.tolerance),
                ("step_size_precision", self.step_size_precision),
                ("slope_relative_tolerance", self.slope_relative_tolerance),
                (
                    "approximate_decrease_relative_tolerance",
                    self.approximate_decrease_relative_tolerance.unwrap_or(0.0),
                ),
            ],
        )?;

        let structure = updates.parameter_structure();
        let updates = updates.into_parameters().collect::<Vec<_>>();
        let mut initial_gradients = objective_gradients.parameters().cloned().collect::<Vec<_>>();
        let initial_slope = inner_product("slope", &updates, &initial_gradients, data_type)?.convert_to(data_type)?;
        for (gradient, stored) in initial_gradients.iter_mut().zip(state.gradients.parameters()) {
            *gradient = gradient.convert_to(stored.r#type().data_type())?;
        }

        let curvature_bound = self.curvature_bound(&initial_slope)?;
        let initial_value = value.convert_to(data_type)?;
        let zero = initial_value.fill_like(0f64)?;
        let step_size_guess = self.initial_guess_strategy.step_size(&state.step_size)?;

        let trial_count = state.diagnostics.trial_count.fill_like(0i32)?;
        let active = trial_count.equal(&trial_count)?;
        let mut trial = ZoomTrial {
            line: SearchLine { paths, parameters: parameters.parameters().cloned().collect(), updates, selected: None },
            bracketed: Not::not(&active)?,
            active,
            interval: ZoomInterval::new(&zero, &initial_value, &initial_slope),
            previous_step_size: zero.clone(),
            previous_value: initial_value.clone(),
            previous_slope: initial_slope.clone(),
            step_size_guess,
            result: ScaleByZoomLineSearchState {
                step_size: zero.clone(),
                value: initial_value.clone(),
                gradients: initial_gradients,
                diagnostics: ZoomLineSearchDiagnostics {
                    trial_count,
                    decrease_error: zero,
                    curvature_error: search_error(&Sub::sub(&initial_slope.abs()?, &curvature_bound)?)?,
                },
            },
            initial_slope,
            initial_value,
            curvature_bound,
        };

        if let Some(ValueAndGradientFunction { zoom: Some(run), .. }) = &context.value_and_gradient_function {
            trial = run(self, parameters, trial)?;
        } else {
            let objective = context.require_value_and_gradient_function(self)?;
            let parameter_structure = parameters.parameter_structure();
            for _ in 0..self.maximum_trial_count {
                trial = self.advance(trial, &parameter_structure, objective)?;
                if !trial.active.concretize()? {
                    break;
                }
            }
        }

        let result = trial.result;
        let updates = trial.line.updates;
        let scaled = scale_updates(updates, &result.step_size)?;
        let state = ScaleByZoomLineSearchState {
            step_size: result.step_size,
            value: result.value,
            gradients: S::from_parameters(structure.clone(), result.gradients)?,
            diagnostics: result.diagnostics,
        };

        Ok((S::from_parameters(structure, scaled)?, state))
    }
}

/// Trial parameters in the context that evaluates the objective.
type Point<P, S, I = ()> = <<P as Value>::Dispatch as ObjectiveDispatch<P, S, I>>::Point;

/// Extra inputs in the same context as the trial parameters.
type Inputs<P, S, I> = <<P as Value>::Dispatch as ObjectiveDispatch<P, S, I>>::Inputs;

/// An objective that depends on additional arrays from the enclosing step.
type ObjectiveWithInputs<'o, P, S, I, Output> =
    dyn Fn(&Point<P, S, I>, &Inputs<P, S, I>) -> Result<Output, OptimizerError> + 'o;

/// The nested trace uses a different array type from the enclosing step. Bind the callback where its parameter family
/// is known, leaving the optimizer independent of the enclosing transform stack.
pub(crate) type BacktrackingLoop<'o, P, S> = Box<
    dyn Fn(&ScaleByBacktrackingLineSearch, &S, BacktrackingTrial<P>) -> Result<BacktrackingTrial<P>, OptimizerError>
        + 'o,
>;

/// Traces the zoom search with its joint objective and gradient callback.
pub(crate) type ZoomLoop<'o, P, S> =
    Box<dyn Fn(&ScaleByZoomLineSearch, &S, ZoomTrial<P>) -> Result<ZoomTrial<P>, OptimizerError> + 'o>;

/// Parameters and direction remain fixed throughout a line search.
#[derive(Clone, PartialEq, Parameterized)]
pub(crate) struct SearchLine<P: Parameter> {
    /// Paths in traversal order, including those of any fixed parameters carried through the loop.
    paths: Vec<ParameterPath>,

    /// Starting values in the same order as `paths`.
    parameters: Vec<P>,

    /// Direction for the varying parameters only, in the order of `selected` when present.
    updates: Vec<P>,

    /// Indices of the varying parameters in `parameters` when the search runs inside a mask or partition.
    selected: Option<Vec<usize>>,
}

impl<P: Clone + Parameter> SearchLine<P> {
    /// The objective takes all parameters. Carry the fixed parameters through the loop alongside the selected ones so
    /// the nested trace never has to capture a tracer from the enclosing step.
    fn include_fixed<S: Parameterized<P>>(&mut self, parameters: &S) -> Result<(), OptimizerError> {
        if parameters.parameter_count() == self.paths.len()
            && parameters.parameter_paths().eq(self.paths.iter().cloned())
        {
            return Ok(());
        }

        let parameters_by_path = parameters.named_parameters().collect::<IndexMap<_, _>>();
        let selected = self
            .paths
            .iter()
            .map(|path| {
                parameters_by_path.get_index_of(path).ok_or_else(|| OptimizerError::StructureMismatch {
                    message: format!("expected a parameter at the selected path `{path}`"),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.selected = Some(selected);
        self.paths = parameters_by_path.keys().cloned().collect();
        self.parameters = parameters_by_path.into_values().cloned().collect();

        Ok(())
    }
}

impl<P: OptimizerValue> SearchLine<P> {
    /// Builds the trial point with the same rounding as [`apply_update`](crate::Optimizable::apply_update).
    fn candidate<S: Parameterized<P>>(
        &self,
        structure: &S::ParameterStructure,
        step_size: &P,
    ) -> Result<S, OptimizerError> {
        let trial = |index: usize, update: &P| {
            apply_parameter_update(&self.paths[index], &self.parameters[index], &scale_update(update, step_size)?)
        };

        let values = if let Some(selected) = &self.selected {
            let mut values = self.parameters.clone();
            for (&index, update) in selected.iter().zip(&self.updates) {
                values[index] = trial(index, update)?;
            }
            values
        } else {
            self.updates
                .iter()
                .enumerate()
                .map(|(index, update)| trial(index, update))
                .collect::<Result<Vec<_>, _>>()?
        };

        Ok(S::from_parameters(structure.clone(), values)?)
    }
}

/// Loop state shared by eager and staged backtracking.
#[derive(Clone, PartialEq, Parameterized)]
pub(crate) struct BacktrackingTrial<P: Parameter> {
    /// Trial points lie on this line.
    line: SearchLine<P>,

    /// Whether another trial is needed if the budget allows it.
    active: P,

    /// Directional derivative at the starting point.
    slope: P,

    /// Initial objective value multiplied by one plus the relative tolerance.
    relative_value: P,

    /// Last trial, even if it failed the sufficient decrease condition.
    result: ScaleByBacktrackingLineSearchState<P>,
}

/// The bracket and previous trial determine the next step. The result tracks the best point independently.
#[derive(Clone, PartialEq, Parameterized)]
pub(crate) struct ZoomTrial<P: Parameter> {
    /// Trial points lie on this line.
    line: SearchLine<P>,

    /// Whether another trial is needed if the budget allows it.
    active: P,

    /// Whether to refine the bracket instead of extending the search.
    bracketed: P,

    /// Interpolation data used once the search has a bracket.
    interval: ZoomInterval<P>,

    /// Step size at the last trial, initially zero.
    previous_step_size: P,

    /// Objective value at the previous step size.
    previous_value: P,

    /// Directional derivative at the previous step size.
    previous_slope: P,

    /// Objective value at the starting point.
    initial_value: P,

    /// Directional derivative at the starting point.
    initial_slope: P,

    /// Largest absolute slope that satisfies the curvature condition.
    curvature_bound: P,

    /// Step size for the first trial.
    step_size_guess: P,

    /// Best point retained so far, which can differ from the last trial.
    result: ScaleByZoomLineSearchState<P, Vec<P>>,
}

/// Scalar data for interpolating the next step of [`ScaleByZoomLineSearch`]. The low endpoint provides the reference
/// value and slope. Its step size can exceed that of the high endpoint.
#[derive(Clone, PartialEq, Parameterized)]
pub(crate) struct ZoomInterval<P: Parameter> {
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

impl<P: Clone + Parameter> ZoomInterval<P> {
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
}

impl<P: OptimizerValue> ZoomInterval<P> {
    /// Estimates an interior minimum from the bracket. A new bracket uses its low endpoint as the cubic reference, so
    /// the cubic fit degenerates and the first refinement uses a quadratic fit or bisection.
    fn middle(&self) -> Result<P, OptimizerError> {
        let delta = Sub::sub(&self.high, &self.low)?.abs()?;
        let left = self.high.minimum(&self.low)?;
        let right = self.high.maximum(&self.low)?;

        // A quadratic estimate must clear 10% of the interval at each end. Bisect if the estimate hugs an endpoint.
        let quadratic = quadratic_minimum(&self.low, &self.value_low, &self.slope_low, &self.high, &self.value_high)?;
        let bisection = Add::add(&left, &Mul::mul(&delta, &delta.fill_like(0.5)?)?)?;
        let use_quadratic = within(&quadratic, &left, &right, &Mul::mul(&delta.fill_like(0.1)?, &delta)?)?;
        let fallback = use_quadratic.select(&quadratic, &bisection)?;

        // Prefer the cubic estimate when it clears 20% of the interval at both ends.
        let cubic = cubic_minimum(
            &self.low,
            &self.value_low,
            &self.slope_low,
            &self.high,
            &self.value_high,
            &self.cubic_reference,
            &self.value_cubic_reference,
        )?;
        let use_cubic = within(&cubic, &left, &right, &Mul::mul(&delta.fill_like(0.2)?, &delta)?)?;
        Ok(use_cubic.select(&cubic, &fallback)?)
    }
}

impl<P: Parameter + Select> ZoomInterval<P> {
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

/// A custom optimizer can call the objective outside a search. Replay that single evaluation in the caller's context
/// so that the same function works both inside and outside a loop.
fn evaluate<P, S, I, Output>(
    point: &S,
    inputs: &I,
    objective: impl Fn(
        &S::To<NestedTracer<P::Domain>>,
        &<I::Family as ParameterizedFamily<NestedTracer<P::Domain>>>::To,
    ) -> Result<Output, OptimizerError>,
) -> Result<<Output::Family as ParameterizedFamily<P>>::To, OptimizerError>
where
    P: Value<Domain: Context>,
    S: Parameterized<P, Family: ParameterizedFamily<NestedTracer<P::Domain>>>,
    I: Parameterized<P, Family: ParameterizedFamily<NestedTracer<P::Domain>>>,
    Output: Parameterized<NestedTracer<P::Domain>, Family: ParameterizedFamily<P>>,
{
    let values = point.parameters().chain(inputs.parameters()).cloned().collect::<Vec<_>>();
    let domain = values
        .first()
        .ok_or_else(|| OptimizerError::StructureMismatch {
            message: "an objective needs at least one array to determine its domain".into(),
        })?
        .domain();
    let types = values.iter().map(|value| value.r#type().into_owned()).collect();
    let (structure, program) = NestedTracingContext::trace(
        domain.clone(),
        |mut values| {
            let extra = values.split_off(point.parameter_count());
            let point = S::To::<NestedTracer<P::Domain>>::from_parameters(point.parameter_structure(), values)?;
            let inputs = <I::Family as ParameterizedFamily<NestedTracer<P::Domain>>>::To::from_parameters(
                inputs.parameter_structure(),
                extra,
            )?;
            objective(&point, &inputs).map_err(ProgramError::from)
        },
        types,
    )?;
    let result = program.interpret_in_context(&domain, values)?;
    Ok(<Output::Family as ParameterizedFamily<P>>::To::from_parameters(structure, result)?)
}

/// Creates a rank-0 `i32` trial count and a scalar zero in the widest statistic data type of `parameters`.
fn initial_scalars<O, P: OptimizerValue, S: Parameterized<P>>(
    optimizer: &O,
    parameters: &S,
) -> Result<(P, P), OptimizerError> {
    let count = initial_count(optimizer, parameters)?;
    let scalar = count.convert_to(statistic_type_for(parameters))?;
    Ok((count, scalar))
}

/// Checks that positive settings stay positive and finite in a single-precision search. Tolerances can be zero.
fn validate_search_constants(data_type: DataType, constants: &[(&str, f64)]) -> Result<(), OptimizerError> {
    if data_type == DataType::F32 {
        for &(name, value) in constants {
            if value != 0.0 {
                validate_positive_f32(name, value)?;
            }
        }
    }
    Ok(())
}

/// Multiplies one update by `step_size` in the wider of the two statistic data types and then rounds back to the
/// incoming update data type.
fn scale_update<P: OptimizerValue>(update: &P, step_size: &P) -> Result<P, OptimizerError> {
    let data_type = update.r#type().data_type();
    let scaled = Mul::mul(step_size, &update.convert_to(statistic_type(data_type))?)?;
    Ok(scaled.convert_to(data_type)?)
}

/// Scales all incoming updates by the selected step size. For a zero step, select explicit zeros because multiplying a
/// non-finite direction by zero would still produce NaN.
fn scale_updates<P: OptimizerValue>(mut updates: Vec<P>, step_size: &P) -> Result<Vec<P>, OptimizerError> {
    let zero = step_size.compare(&step_size.fill_like(0f64)?, ComparisonDirection::Equal)?;
    for update in &mut updates {
        *update = zero.select(&update.fill_like(0f64)?, &scale_update(update, step_size)?)?;
    }
    Ok(updates)
}

/// Returns `max(residual, 0)` for a finite residual. NaN and either sign of infinity give positive infinity so they
/// cannot pass a finite tolerance.
fn search_error<P: OptimizerValue>(residual: &P) -> Result<P, OptimizerError> {
    let infinity = residual.fill_like(f64::INFINITY)?;
    let finite = residual.abs()?.compare(&infinity, ComparisonDirection::LessThan)?;
    Ok(finite.select(&residual.maximum(&residual.fill_like(0f64)?)?, &infinity)?)
}

/// Returns whether `left + margin < point < right − margin`.
fn within<P: Add + Sub + Compare + And>(point: &P, left: &P, right: &P, margin: &P) -> Result<P, OptimizerError> {
    let above = point.compare(&Add::add(left, margin)?, ComparisonDirection::GreaterThan)?;
    Ok(above.and(&point.compare(&Sub::sub(right, margin)?, ComparisonDirection::LessThan)?)?)
}

/// Returns the local minimizer of the cubic through the three points with the specified slope at `a`. When the fit
/// degenerates, return the endpoint `a` so [`within`] rejects the estimate.
fn cubic_minimum<P: OptimizerValue>(
    a: &P,
    value_at_a: &P,
    slope_at_a: &P,
    b: &P,
    value_at_b: &P,
    c: &P,
    value_at_c: &P,
) -> Result<P, OptimizerError> {
    let offset_b = Sub::sub(b, a)?;
    let offset_c = Sub::sub(c, a)?;
    let square_b = Mul::mul(&offset_b, &offset_b)?;
    let square_c = Mul::mul(&offset_c, &offset_c)?;
    let denominator = Mul::mul(&Mul::mul(&square_b, &square_c)?, &Sub::sub(&offset_b, &offset_c)?)?;

    // Guard each division and root so a discarded fit cannot propagate NaN through a zero cotangent in reverse mode.
    let zero = a.fill_like(0f64)?;
    let one = a.fill_like(1f64)?;
    let infinity = a.fill_like(f64::INFINITY)?;
    let magnitude = denominator.abs()?;
    let valid = magnitude.greater_than(&zero)?.and(&magnitude.less_than(&infinity)?)?;
    let denominator = valid.select(&denominator, &one)?;

    // Subtract the tangent at `a` so only the quadratic and cubic terms remain at `b` and `c`.
    let residual_b = Sub::sub(&Sub::sub(value_at_b, value_at_a)?, &Mul::mul(slope_at_a, &offset_b)?)?;
    let residual_c = Sub::sub(&Sub::sub(value_at_c, value_at_a)?, &Mul::mul(slope_at_a, &offset_c)?)?;
    let cubic =
        Div::div(&Sub::sub(&Mul::mul(&square_c, &residual_b)?, &Mul::mul(&square_b, &residual_c)?)?, &denominator)?;
    let quadratic = Div::div(
        &Sub::sub(
            &Mul::mul(&Mul::mul(&square_b, &offset_b)?, &residual_c)?,
            &Mul::mul(&Mul::mul(&square_c, &offset_c)?, &residual_b)?,
        )?,
        &denominator,
    )?;

    let divisor = Mul::mul(&a.fill_like(3f64)?, &cubic)?;
    let radical = Sub::sub(&Mul::mul(&quadratic, &quadratic)?, &Mul::mul(&divisor, slope_at_a)?)?;
    let magnitude = divisor.abs()?;
    let valid = valid
        .and(&magnitude.greater_than(&zero)?)?
        .and(&magnitude.less_than(&infinity)?)?
        .and(&radical.greater_than(&zero)?)?
        .and(&radical.less_than(&infinity)?)?;
    let numerator = Sub::sub(&valid.select(&radical, &one)?.sqrt()?, &quadratic)?;
    Ok(Add::add(a, &Div::div(&valid.select(&numerator, &zero)?, &valid.select(&divisor, &one)?)?)?)
}

/// Returns the stationary point of the quadratic through the two points with the specified slope at `a`. A flat
/// quadratic gives the endpoint `a`, which fails the interior point test.
fn quadratic_minimum<P: OptimizerValue>(
    a: &P,
    value_at_a: &P,
    slope_at_a: &P,
    b: &P,
    value_at_b: &P,
) -> Result<P, OptimizerError> {
    let offset = Sub::sub(b, a)?;
    let residual = Sub::sub(&Sub::sub(value_at_b, value_at_a)?, &Mul::mul(slope_at_a, &offset)?)?;
    let denominator = Mul::mul(&a.fill_like(2f64)?, &residual)?;
    let zero = a.fill_like(0f64)?;
    let magnitude = denominator.abs()?;
    let valid = magnitude.greater_than(&zero)?.and(&magnitude.less_than(&a.fill_like(f64::INFINITY)?)?)?;
    let numerator = Mul::mul(&Mul::mul(slope_at_a, &offset)?, &offset)?;
    let shift = Div::div(&valid.select(&numerator, &zero)?, &valid.select(&denominator, &a.fill_like(1f64)?)?)?;
    Ok(Sub::sub(a, &shift)?)
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use pretty_assertions::assert_eq;

    use ryft_core::{Array, ArrayOperation, Neg, Reduce, ReductionKind, differentiate_at, trace};

    use crate::tests::{assert_parity, parity_quadratic_updates, state_paths};
    use crate::transformations::scaling::Scale;
    use crate::{Chain, Optimizable};

    use super::*;

    /// Returns the value of the quadratic objective `Σᵢ xᵢ²` at the single vector in `parameters`.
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
    fn test_scale_by_backtracking_line_search_new() {
        let line_search = ScaleByBacktrackingLineSearch::new(i32::MAX as usize).unwrap();
        assert_eq!(line_search.maximum_trial_count(), i32::MAX as usize);
        assert_eq!(line_search.slope_relative_tolerance(), 1e-4);
        assert_eq!(line_search.decrease_factor(), 0.8);
        assert_eq!(line_search.maximum_step_size(), Some(1.0));
        assert_eq!(line_search.absolute_tolerance(), 0.0);
        assert_eq!(line_search.relative_tolerance(), 0.0);
        assert_eq!(line_search.initial_guess_strategy(), InitialGuessStrategy::ScalePrevious(1.5));

        assert!(matches!(
            ScaleByBacktrackingLineSearch::new(0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`maximum_trial_count` must be positive but got `0`",
        ));
        assert!(matches!(
            ScaleByBacktrackingLineSearch::new(i32::MAX as usize + 1),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`maximum_trial_count` must be at most `2147483647` but got `2147483648`",
        ));
    }

    #[test]
    fn test_scale_by_backtracking_line_search_with_slope_relative_tolerance() {
        let line_search = ScaleByBacktrackingLineSearch::new(16).unwrap().with_slope_relative_tolerance(0.1).unwrap();
        assert_eq!(line_search.slope_relative_tolerance(), 0.1);
    }

    #[test]
    fn test_scale_by_backtracking_line_search_with_decrease_factor() {
        let line_search = ScaleByBacktrackingLineSearch::new(16).unwrap().with_decrease_factor(0.5).unwrap();
        assert_eq!(line_search.decrease_factor(), 0.5);
    }

    #[test]
    fn test_scale_by_backtracking_line_search_with_decrease_factor_invalid() {
        assert!(matches!(
            ScaleByBacktrackingLineSearch::new(16).unwrap().with_decrease_factor(0.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`decrease_factor` must be positive and finite but got `0`",
        ));
    }

    #[test]
    fn test_scale_by_backtracking_line_search_with_maximum_step_size() {
        let line_search = ScaleByBacktrackingLineSearch::new(16).unwrap().with_maximum_step_size(Some(2.0)).unwrap();
        assert_eq!(line_search.maximum_step_size(), Some(2.0));
        assert_eq!(line_search.with_maximum_step_size(None).unwrap().maximum_step_size(), None);
    }

    #[test]
    fn test_scale_by_backtracking_line_search_with_maximum_step_size_invalid() {
        assert!(matches!(
            ScaleByBacktrackingLineSearch::new(16).unwrap().with_maximum_step_size(Some(0.0)),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`maximum_step_size` must be positive and finite but got `0`",
        ));
    }

    #[test]
    fn test_scale_by_backtracking_line_search_with_absolute_tolerance() {
        let line_search = ScaleByBacktrackingLineSearch::new(16).unwrap().with_absolute_tolerance(1e-3).unwrap();
        assert_eq!(line_search.absolute_tolerance(), 1e-3);
    }

    #[test]
    fn test_scale_by_backtracking_line_search_with_absolute_tolerance_invalid() {
        assert!(matches!(
            ScaleByBacktrackingLineSearch::new(16).unwrap().with_absolute_tolerance(-1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`absolute_tolerance` must be finite and non-negative but got `-1`",
        ));
    }

    #[test]
    fn test_scale_by_backtracking_line_search_with_relative_tolerance() {
        let line_search = ScaleByBacktrackingLineSearch::new(16).unwrap().with_relative_tolerance(1e-2).unwrap();
        assert_eq!(line_search.relative_tolerance(), 1e-2);
    }

    #[test]
    fn test_scale_by_backtracking_line_search_with_initial_guess_strategy() {
        let strategy = InitialGuessStrategy::Fixed(0.75);
        let search = ScaleByBacktrackingLineSearch::new(16).unwrap().with_initial_guess_strategy(strategy).unwrap();
        assert_eq!(search.initial_guess_strategy(), strategy);
    }

    #[test]
    fn test_scale_by_backtracking_line_search_with_initial_guess_strategy_invalid() {
        let search = ScaleByBacktrackingLineSearch::new(16).unwrap();
        assert!(matches!(
            search.with_initial_guess_strategy(InitialGuessStrategy::Fixed(f64::INFINITY)),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`InitialGuessStrategy::Fixed` must be positive and finite but got `inf`",
        ));
    }

    #[test]
    fn test_scale_by_backtracking_line_search_initialize() {
        assert_eq!(
            state_paths(&ScaleByBacktrackingLineSearch::new(16).unwrap()),
            vec!["$.step_size", "$.value", "$.diagnostics.trial_count", "$.diagnostics.decrease_error"],
        );

        // A later `f64` parameter sets the search precision even when the first parameter uses `f32`.
        let parameters = (Array::scalar(0f32).unwrap(), Array::scalar(1f64).unwrap());
        let state = ScaleByBacktrackingLineSearch::new(16).unwrap().initialize(&parameters).unwrap();
        assert_eq!(state.step_size(), &Array::scalar(1.0f64).unwrap());
        assert_eq!(state.value(), &Array::scalar(f64::INFINITY).unwrap());
    }

    #[test]
    fn test_scale_by_backtracking_line_search_update() {
        // For `f(x) = x₁² + x₂²` at `x = (1, 2)`, the direction `u = −∇f(x) = (−2, −4)` gives a slope of `−20`. The
        // first guess `min(1.5 · 1, 1) = 1` leaves the value at `5`, above the bound `5 − 1 · 1e-4 · 20`. The next
        // trial `0.8` passes with `f = 0.6² + 1.2² = 1.8`.
        let line_search = ScaleByBacktrackingLineSearch::new(16).unwrap();
        let parameters = vec![Array::vector(vec![1.0f32, 2.0]).unwrap()];
        let value = quadratic(&parameters).unwrap();
        let objective_gradients = quadratic_gradients(&parameters);
        let direction = vec![Neg::neg(&objective_gradients[0]).unwrap()];
        let arguments = UpdateArguments::from_direction(direction, &value, &objective_gradients)
            .unwrap()
            .with_value_function(&quadratic);
        let state = line_search.initialize(&parameters).unwrap();

        let (updates, state) = line_search.update(&parameters, arguments, state).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![-2.0f32 * 0.8, -4.0f32 * 0.8]).unwrap()]);
        assert_eq!(state.step_size(), &Array::scalar(0.8f32).unwrap());
        assert_eq!(state.diagnostics().trial_count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.diagnostics().decrease_error(), &Array::scalar(0.0f32).unwrap());
        assert!((state.value().elements::<f32>().unwrap()[0] - 1.8).abs() < 1e-5);

        // The next guess is `min(1.5 · 0.8, 1) = 1`. From `x = (−0.6, −1.2)` this reaches `(0.6, 1.2)` with the same
        // value, so the search backtracks once more to `0.8`.
        let parameters = parameters.apply_update(updates).unwrap();
        let value = quadratic(&parameters).unwrap();
        let objective_gradients = quadratic_gradients(&parameters);
        let direction = vec![Neg::neg(&objective_gradients[0]).unwrap()];
        let arguments = UpdateArguments::from_direction(direction, &value, &objective_gradients)
            .unwrap()
            .with_value_function(&quadratic);
        let (_, state) = line_search.update(&parameters, arguments, state).unwrap();
        assert_eq!(state.step_size(), &Array::scalar(0.8f32).unwrap());
        assert_eq!(state.diagnostics().trial_count(), &Array::scalar(2i32).unwrap());
    }

    #[test]
    fn test_scale_by_backtracking_line_search_update_initial_guess_derivative() {
        // For `f(x) = x`, the first trial along `−1` always passes. Differentiate its step size with respect to the
        // previous step size.
        let initial_guess = |search: ScaleByBacktrackingLineSearch| {
            differentiate_at(Array::scalar(1.5f32).unwrap())
                .value_and_gradient(|previous| {
                    let x = previous.fill_like(1f32)?;
                    let mut state = search.initialize(&x)?;
                    state.step_size = previous;
                    let arguments =
                        UpdateArguments::from_direction(Neg::neg(&x)?, &x, &x)?.with_value_function(&|x| Ok(x.clone()));
                    Ok(search.update(&x, arguments, state)?.1.step_size)
                })
                .unwrap()
        };

        let search = ScaleByBacktrackingLineSearch::new(1).unwrap().with_maximum_step_size(None).unwrap();
        let fixed = search.clone().with_initial_guess_strategy(InitialGuessStrategy::Fixed(2.0)).unwrap();
        let capped = fixed.clone().with_maximum_step_size(Some(0.75)).unwrap();
        assert_eq!(initial_guess(fixed), (Array::scalar(2f32).unwrap(), Array::scalar(0f32).unwrap()));
        assert_eq!(initial_guess(capped), (Array::scalar(0.75f32).unwrap(), Array::scalar(0f32).unwrap()));
        assert_eq!(initial_guess(search), (Array::scalar(2.25f32).unwrap(), Array::scalar(1.5f32).unwrap()));
    }

    #[test]
    fn test_scale_by_backtracking_line_search_update_early_exit() {
        // For `x²` at `x = 1`, a step of `1` leaves the value unchanged and a step of `0.5` reaches zero.
        let search = ScaleByBacktrackingLineSearch::new(11).unwrap().with_decrease_factor(0.5).unwrap();
        let x = Array::scalar(1f32).unwrap();
        let gradient = Array::scalar(2f32).unwrap();
        let calls = Cell::new(0);
        let objective = |x: &Array| {
            calls.set(calls.get() + 1);
            Ok(Mul::mul(x, x)?)
        };
        let arguments = UpdateArguments::from_direction(Neg::neg(&gradient).unwrap(), &x, &gradient)
            .unwrap()
            .with_value_function(&objective);
        let (update, _) = search.update(&x, arguments, search.initialize(&x).unwrap()).unwrap();
        assert_eq!(update, Array::scalar(-1f32).unwrap());
        assert_eq!(calls.get(), 2);
    }

    #[test]
    fn test_scale_by_backtracking_line_search_update_staged() {
        let search = ScaleByBacktrackingLineSearch::new(3).unwrap().with_decrease_factor(0.5).unwrap();

        // The scale in `f(x) = scale · x²` is an input to the enclosing program.
        let inputs = (Array::scalar(1f32).unwrap(), Array::scalar(2f32).unwrap());
        let (_, program) = trace(
            |(x, scale)| {
                let gradient = Mul::mul(&Add::add(&x, &x)?, &scale)?;
                let value = Mul::mul(&Mul::mul(&x, &x)?, &scale)?;
                let arguments = UpdateArguments::from_direction(Neg::neg(&gradient)?, &value, &gradient)?
                    .with_value_function_inputs(&scale, &|x, scale| Ok(Mul::mul(&Mul::mul(x, x)?, scale)?));
                Ok(search.update(&x, arguments, search.initialize(&x)?)?)
            },
            inputs.clone(),
        )
        .unwrap();
        assert!(
            program
                .instructions()
                .iter()
                .any(|instruction| matches!(instruction.operation(), ArrayOperation::While(_)))
        );
        let (update, state) = program.interpret(inputs).unwrap();
        assert_eq!(update, Array::scalar(-1f32).unwrap());
        assert_eq!(state.diagnostics().trial_count(), &Array::scalar(3i32).unwrap());

        // At scale 8 even the second retry misses sufficient decrease. The budget includes the initial trial.
        let (update, state) = program.interpret((Array::scalar(1f32).unwrap(), Array::scalar(8f32).unwrap())).unwrap();
        assert_eq!(update, Array::scalar(-4f32).unwrap());
        assert_eq!(state.diagnostics().trial_count(), &Array::scalar(3i32).unwrap());
    }

    #[test]
    fn test_scale_by_backtracking_line_search_update_tolerances() {
        // At `x = 1` the first trial reaches `−1`. The required decrease is one. Both allowances of `0.5` are needed.
        let search = ScaleByBacktrackingLineSearch::new(2)
            .unwrap()
            .with_slope_relative_tolerance(0.25)
            .unwrap()
            .with_absolute_tolerance(0.5)
            .unwrap()
            .with_relative_tolerance(0.5)
            .unwrap();
        let x = Array::scalar(1f32).unwrap();
        let gradient = Array::scalar(2f32).unwrap();
        let arguments = UpdateArguments::from_direction(Neg::neg(&gradient).unwrap(), &x, &gradient)
            .unwrap()
            .with_value_function(&|x| Ok(Mul::mul(x, x)?));
        let state = search.initialize(&x).unwrap();
        let (_, state) = search.update(&x, arguments, state).unwrap();
        assert_eq!(state.diagnostics().trial_count(), &Array::scalar(1i32).unwrap());
        assert_eq!(state.diagnostics().decrease_error(), &Array::scalar(0.5f32).unwrap());
    }

    #[test]
    fn test_scale_by_backtracking_line_search_update_failure() {
        // On this quadratic the ascent direction fails the test at all three step sizes, `1`, `0.8`, and `0.64`. The
        // search returns the last one with a positive decrease error.
        let line_search = ScaleByBacktrackingLineSearch::new(3).unwrap();
        let parameters = vec![Array::vector(vec![1.0f32, 2.0]).unwrap()];
        let value = quadratic(&parameters).unwrap();
        let objective_gradients = quadratic_gradients(&parameters);
        let arguments = UpdateArguments::from_value_and_gradients(&value, &objective_gradients)
            .unwrap()
            .with_value_function(&quadratic);
        let state = line_search.initialize(&parameters).unwrap();

        let (_, state) = line_search.update(&parameters, arguments, state).unwrap();
        assert_eq!(state.step_size(), &Array::scalar(0.8f32 * 0.8f32).unwrap());
        assert_eq!(state.diagnostics().trial_count(), &Array::scalar(3i32).unwrap());
        assert!(state.diagnostics().decrease_error().elements::<f32>().unwrap()[0] > 0.0);
    }

    #[test]
    fn test_scale_by_backtracking_line_search_update_non_finite_trial() {
        let search = ScaleByBacktrackingLineSearch::new(3).unwrap();
        let parameter = Array::scalar(1f64).unwrap();
        let direction = Array::scalar(-1f64).unwrap();
        let gradient = Array::scalar(2f64).unwrap();
        let mut state = search.initialize(&parameter).unwrap();

        // NaN and either sign of infinity fail the decrease test. The reported value must match the retained point.
        for invalid in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
            let (update, next_state) = search
                .update(
                    &parameter,
                    UpdateArguments::from_direction(direction.clone(), &parameter, &gradient)
                        .unwrap()
                        .with_value_function(&|_| Ok(Array::scalar(invalid)?)),
                    state,
                )
                .unwrap();
            assert_eq!(update, Array::scalar(0f64).unwrap());
            assert_eq!(next_state.step_size(), &Array::scalar(0f64).unwrap());
            assert_eq!(next_state.value(), &parameter);
            assert_eq!(next_state.diagnostics().decrease_error(), &Array::scalar(f64::INFINITY).unwrap());
            state = next_state;
        }

        // A zero step must also discard a non-finite direction.
        let invalid = Array::scalar(f64::NEG_INFINITY).unwrap();
        let arguments = UpdateArguments::from_direction(invalid, &parameter, &gradient)
            .unwrap()
            .with_value_function(&|x| Ok(Mul::mul(x, x)?));
        let (update, state) = search.update(&parameter, arguments, state).unwrap();
        assert_eq!(update, Array::scalar(0f64).unwrap());
        assert_eq!(state.value(), &parameter);

        // The next search restarts with a positive step and reaches the minimizer of `x²`.
        let arguments = UpdateArguments::from_direction(direction.clone(), &parameter, &gradient)
            .unwrap()
            .with_value_function(&|x| Ok(Mul::mul(x, x)?));
        let (update, state) = search.update(&parameter, arguments, state).unwrap();
        assert_eq!(update, direction);
        assert_eq!(state.value(), &Array::scalar(0f64).unwrap());
    }

    #[test]
    fn test_scale_by_backtracking_line_search_update_mixed_precision() {
        let search = ScaleByBacktrackingLineSearch::new(1).unwrap().with_maximum_step_size(Some(0.1)).unwrap();
        let parameter = Array::scalar(0.3f64).unwrap();
        let gradient = Array::scalar(0.6f64).unwrap();
        let value = Array::scalar(0.09f64).unwrap();
        let arguments = UpdateArguments::from_direction(Array::scalar(-3f32).unwrap(), &value, &gradient)
            .unwrap()
            .with_value_function(&|x| Ok(Mul::mul(x, x)?));
        let state = search.initialize(&parameter).unwrap();

        let (update, state) = search.update(&parameter, arguments, state).unwrap();
        let applied = parameter.apply_update(update).unwrap();
        assert_eq!(state.value(), &Mul::mul(&applied, &applied).unwrap());
    }

    #[test]
    fn test_scale_by_backtracking_line_search_update_arguments() {
        let line_search = ScaleByBacktrackingLineSearch::new(3).unwrap();
        let parameters = vec![Array::vector(vec![1.0f32, 2.0]).unwrap()];
        let value = quadratic(&parameters).unwrap();
        let objective_gradients = quadratic_gradients(&parameters);
        let state = line_search.initialize(&parameters).unwrap();

        // A restored step size must be a scalar even when the only parameter is a vector.
        let mut malformed = state.clone();
        malformed.step_size = Array::vector(vec![1f32]).unwrap();
        let complete = UpdateArguments::from_direction(parameters.clone(), &value, &objective_gradients)
            .unwrap()
            .with_value_function(&quadratic);
        assert!(matches!(
            line_search.update(&parameters, complete, malformed),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `step_size` to be a rank-0 signed floating-point array but got `f32[1]`",
        ));

        let arguments = UpdateArguments::new(parameters.clone()).with_value_function(&quadratic);
        assert!(matches!(
            line_search.update(&parameters, arguments, state.clone()),
            Err(OptimizerError::MissingArgument { message })
                if message == "`ScaleByBacktrackingLineSearch` requires the `value` update argument, which was not \
                               provided",
        ));

        let arguments =
            UpdateArguments::new(parameters.clone()).with_value(&value).unwrap().with_value_function(&quadratic);
        assert!(matches!(
            line_search.update(&parameters, arguments, state.clone()),
            Err(OptimizerError::MissingArgument { message })
                if message == "`ScaleByBacktrackingLineSearch` requires the original gradients in `UpdateArguments`",
        ));

        // Backtracking must not evaluate gradients just to obtain a trial value.
        let arguments = UpdateArguments::from_direction(parameters.clone(), &value, &objective_gradients)
            .unwrap()
            .with_value_and_gradient_function(&quadratic_with_gradients);
        assert!(matches!(
            line_search.update(&parameters, arguments, state.clone()),
            Err(OptimizerError::MissingArgument { message })
                if message == "`ScaleByBacktrackingLineSearch` requires the `value_function` update argument, \
                               which was not provided",
        ));

        // The scale factor must fit in the search precision even when the first trial has a cap.
        let large =
            line_search.clone().with_initial_guess_strategy(InitialGuessStrategy::ScalePrevious(1e300)).unwrap();
        let complete = UpdateArguments::from_direction(parameters.clone(), &value, &objective_gradients)
            .unwrap()
            .with_value_function(&quadratic);
        assert!(matches!(
            large.update(&parameters, complete, state.clone()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`InitialGuessStrategy::ScalePrevious` `1e300` rounds to `inf` in `f32`",
        ));

        // An overflowing tolerance must not make the initial infinity sentinel appear acceptable.
        let large = line_search.clone().with_absolute_tolerance(1e300).unwrap();
        let complete = UpdateArguments::from_direction(parameters.clone(), &value, &objective_gradients)
            .unwrap()
            .with_value_function(&quadratic);
        assert!(matches!(
            large.update(&parameters, complete, state.clone()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`absolute_tolerance` `1e300` rounds to `inf` in `f32`",
        ));

        let arguments = UpdateArguments::from_direction(parameters.clone(), &value, &objective_gradients)
            .unwrap()
            .with_value_function(&|point| Ok(point[0].clone()));
        assert!(matches!(
            line_search.update(&parameters, arguments, state),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected `objective` to be a rank-0 signed floating-point array but got `f32[2]`",
        ));
    }

    #[test]
    fn test_scale_by_backtracking_line_search_update_reference_trajectory() {
        const EXPECTED: [[f32; 9]; 4] = [
            [0.4, 3.2, -2.4, -0.0, 1.2, 0.90000004, 4.8, -1.0, 0.6],
            [0.08000002, -1.9200001, 3.3600004, -0.0, 0.23999996, -0.18000011, -2.8800004, 1.0, -0.8400001],
            [0.0127999885, 0.9216001, -3.763201, -0.0, 0.038400006, 0.028800031, 1.3824003, -0.8000001, 0.94080025],
            [0.004423682, -0.2477262, 3.3236601, -0.0, 0.013271047, 0.0011059389, -0.3715893, 0.46080017, -0.83091503],
        ];

        let optimizer = Chain::new(Scale::new(-1.0).unwrap(), ScaleByBacktrackingLineSearch::new(16).unwrap());
        assert_parity(&parity_quadratic_updates(&optimizer, 4), &EXPECTED);
    }

    #[test]
    fn test_scale_by_zoom_line_search_new() {
        let line_search = ScaleByZoomLineSearch::new(i32::MAX as usize).unwrap();
        assert_eq!(line_search.maximum_trial_count(), i32::MAX as usize);
        assert_eq!(line_search.maximum_step_size(), None);
        assert_eq!(line_search.tolerance(), 0.0);
        assert_eq!(line_search.increase_factor(), 2.0);
        assert_eq!(line_search.slope_relative_tolerance(), 1e-4);
        assert_eq!(line_search.curvature_relative_tolerance(), 0.9);
        assert_eq!(line_search.approximate_decrease_relative_tolerance(), Some(1e-6));
        assert_eq!(line_search.step_size_precision(), 1e-5);
        assert_eq!(line_search.initial_guess_strategy(), InitialGuessStrategy::ScalePrevious(1.0));

        assert!(matches!(
            ScaleByZoomLineSearch::new(0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`maximum_trial_count` must be positive but got `0`",
        ));
        assert!(matches!(
            ScaleByZoomLineSearch::new(i32::MAX as usize + 1),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`maximum_trial_count` must be at most `2147483647` but got `2147483648`",
        ));
    }

    #[test]
    fn test_scale_by_zoom_line_search_with_maximum_step_size() {
        let line_search = ScaleByZoomLineSearch::new(20).unwrap().with_maximum_step_size(Some(2.0)).unwrap();
        assert_eq!(line_search.maximum_step_size(), Some(2.0));
    }

    #[test]
    fn test_scale_by_zoom_line_search_with_maximum_step_size_invalid() {
        assert!(matches!(
            ScaleByZoomLineSearch::new(20).unwrap().with_maximum_step_size(Some(0.0)),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`maximum_step_size` must be positive and finite but got `0`",
        ));
    }

    #[test]
    fn test_scale_by_zoom_line_search_with_tolerance() {
        assert_eq!(ScaleByZoomLineSearch::new(20).unwrap().with_tolerance(1e-3).unwrap().tolerance(), 1e-3);
    }

    #[test]
    fn test_scale_by_zoom_line_search_with_increase_factor() {
        assert_eq!(ScaleByZoomLineSearch::new(20).unwrap().with_increase_factor(3.0).unwrap().increase_factor(), 3.0);
    }

    #[test]
    fn test_scale_by_zoom_line_search_with_slope_relative_tolerance() {
        let line_search = ScaleByZoomLineSearch::new(20).unwrap().with_slope_relative_tolerance(1e-3).unwrap();
        assert_eq!(line_search.slope_relative_tolerance(), 1e-3);
    }

    #[test]
    fn test_scale_by_zoom_line_search_with_curvature_relative_tolerance() {
        let line_search = ScaleByZoomLineSearch::new(20).unwrap().with_curvature_relative_tolerance(0.5).unwrap();
        assert_eq!(line_search.curvature_relative_tolerance(), 0.5);
    }

    #[test]
    fn test_scale_by_zoom_line_search_with_curvature_relative_tolerance_invalid() {
        assert!(matches!(
            ScaleByZoomLineSearch::new(20).unwrap().with_curvature_relative_tolerance(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`curvature_relative_tolerance` must be non-negative but got `NaN`",
        ));
    }

    #[test]
    fn test_scale_by_zoom_line_search_with_approximate_decrease_relative_tolerance() {
        let line_search =
            ScaleByZoomLineSearch::new(20).unwrap().with_approximate_decrease_relative_tolerance(None).unwrap();
        assert_eq!(line_search.approximate_decrease_relative_tolerance(), None);
    }

    #[test]
    fn test_scale_by_zoom_line_search_with_approximate_decrease_relative_tolerance_invalid() {
        assert!(matches!(
            ScaleByZoomLineSearch::new(20).unwrap().with_approximate_decrease_relative_tolerance(Some(-1.0)),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`approximate_decrease_relative_tolerance` must be finite and non-negative but got `-1`",
        ));
    }

    #[test]
    fn test_scale_by_zoom_line_search_with_step_size_precision() {
        let line_search = ScaleByZoomLineSearch::new(20).unwrap().with_step_size_precision(1e-4).unwrap();
        assert_eq!(line_search.step_size_precision(), 1e-4);

        assert!(matches!(
            line_search.with_step_size_precision(-1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`step_size_precision` must be finite and non-negative but got `-1`",
        ));
    }

    #[test]
    fn test_scale_by_zoom_line_search_with_initial_guess_strategy() {
        let strategy = InitialGuessStrategy::ScalePrevious(0.5);
        let search = ScaleByZoomLineSearch::new(20).unwrap().with_initial_guess_strategy(strategy).unwrap();
        assert_eq!(search.initial_guess_strategy(), strategy);
    }

    #[test]
    fn test_scale_by_zoom_line_search_with_initial_guess_strategy_invalid() {
        let search = ScaleByZoomLineSearch::new(20).unwrap();
        assert!(matches!(
            search.with_initial_guess_strategy(InitialGuessStrategy::ScalePrevious(0.0)),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`InitialGuessStrategy::ScalePrevious` must be positive and finite but got `0`",
        ));
    }

    #[test]
    fn test_scale_by_zoom_line_search_initialize() {
        assert_eq!(
            state_paths(&ScaleByZoomLineSearch::new(20).unwrap()),
            vec![
                "$.step_size",
                "$.value",
                "$.gradients[\"bias\"]",
                "$.gradients[\"weights\"]",
                "$.diagnostics.trial_count",
                "$.diagnostics.decrease_error",
                "$.diagnostics.curvature_error",
            ],
        );

        let parameters = (Array::scalar(0f32).unwrap(), Array::scalar(1f64).unwrap());
        let state = ScaleByZoomLineSearch::new(20).unwrap().initialize(&parameters).unwrap();
        assert_eq!(state.step_size(), &Array::scalar(1f64).unwrap());
        assert_eq!(state.value(), &Array::scalar(f64::INFINITY).unwrap());
    }

    #[test]
    fn test_scale_by_zoom_line_search_update() {
        // For `f(x) = x₁² + x₂²` at `x = (1, 2)`, the direction `u = −∇f(x) = (−2, −4)` gives a slope of `−20`. A step
        // of `1` reaches `(−1, −2)` with unchanged value `5`, giving the bracket `[0, 1]`. The cubic repeats the point
        // `0`, so the quadratic determines the next trial. With values `5` at both ends and initial slope `−20`, its
        // minimum is at `0.5`. This step reaches `(0, 0)` and satisfies both conditions.
        let line_search = ScaleByZoomLineSearch::new(20).unwrap();
        let parameters = vec![Array::vector(vec![1.0f32, 2.0]).unwrap()];
        let value = quadratic(&parameters).unwrap();
        let objective_gradients = quadratic_gradients(&parameters);
        let direction = vec![Neg::neg(&objective_gradients[0]).unwrap()];
        let arguments = UpdateArguments::from_direction(direction.clone(), &value, &objective_gradients)
            .unwrap()
            .with_value_and_gradient_function(&quadratic_with_gradients);
        let state = line_search.initialize(&parameters).unwrap();

        let (updates, state) = line_search.update(&parameters, arguments, state).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![-1.0f32, -2.0]).unwrap()]);
        assert_eq!(state.step_size(), &Array::scalar(0.5f32).unwrap());
        assert_eq!(state.value(), &Array::scalar(0.0f32).unwrap());
        assert_eq!(state.gradients(), &vec![Array::vector(vec![0.0f32, 0.0]).unwrap()]);
        assert_eq!(state.diagnostics().trial_count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.diagnostics().decrease_error(), &Array::scalar(0.0f32).unwrap());
        assert_eq!(state.diagnostics().curvature_error(), &Array::scalar(0.0f32).unwrap());

        // Repeat from the same parameters to isolate the initial guess. Reusing `0.5` succeeds immediately, while
        // starting at `1` needs another interpolation.
        let arguments = UpdateArguments::from_direction(direction.clone(), &value, &objective_gradients)
            .unwrap()
            .with_value_and_gradient_function(&quadratic_with_gradients);
        let (_, kept) = line_search.update(&parameters, arguments, state.clone()).unwrap();
        assert_eq!(kept.diagnostics().trial_count(), &Array::scalar(1i32).unwrap());
        let line_search = line_search.with_initial_guess_strategy(InitialGuessStrategy::Fixed(1.0)).unwrap();
        let arguments = UpdateArguments::from_direction(direction, &value, &objective_gradients)
            .unwrap()
            .with_value_and_gradient_function(&quadratic_with_gradients);
        let (_, restarted) = line_search.update(&parameters, arguments, state).unwrap();
        assert_eq!(restarted.diagnostics().trial_count(), &Array::scalar(2i32).unwrap());
    }

    #[test]
    fn test_scale_by_zoom_line_search_update_derivative() {
        // For the direction `−2x`, quadratic interpolation chooses `0.5`, so the update `−x` has derivative `−1`.
        let search = ScaleByZoomLineSearch::new(4).unwrap();
        let (update, derivative) = differentiate_at(Array::scalar(1f64).unwrap())
            .value_and_gradient(|x| {
                let gradient = Add::add(&x, &x)?;
                let value = Mul::mul(&x, &x)?;
                let arguments = UpdateArguments::from_direction(Neg::neg(&gradient)?, &value, &gradient)?
                    .with_value_and_gradient_function(&|x| Ok((Mul::mul(x, x)?, Add::add(x, x)?)));
                Ok(search.update(&x, arguments, search.initialize(&x)?)?.0)
            })
            .unwrap();
        assert_eq!(update, Array::scalar(-1f64).unwrap());
        assert_eq!(derivative, Array::scalar(-1f64).unwrap());
    }

    #[test]
    fn test_scale_by_zoom_line_search_update_staged_derivative() {
        // With a fixed direction of `−2`, the update depends on the inputs only through the interpolated
        // step size `(x − target) / 2`. Dropping its derivative would give zero for both inputs.
        fn objective<P: Add + Sub + Mul>(x: &P, target: &P) -> Result<(P, P), OptimizerError> {
            let difference = Sub::sub(x, target)?;
            Ok((Mul::mul(&difference, &difference)?, Add::add(&difference, &difference)?))
        }

        let search = ScaleByZoomLineSearch::new(3).unwrap();
        let inputs = (Array::scalar(3f64).unwrap(), Array::scalar(2f64).unwrap());
        let (_, program) = trace(
            |inputs| {
                Ok(differentiate_at(inputs).value_and_gradient(|(x, target)| {
                    let (value, gradient) = objective(&x, &target)?;
                    let arguments = UpdateArguments::from_direction(x.fill_like(-2f64)?, &value, &gradient)?
                        .with_value_and_gradient_function_inputs(&target, &objective);
                    Ok(search.update(&x, arguments, search.initialize(&x)?)?.0)
                })?)
            },
            inputs.clone(),
        )
        .unwrap();
        assert!(
            program
                .instructions()
                .iter()
                .any(|instruction| matches!(instruction.operation(), ArrayOperation::While(_)))
        );
        let (update, (dx, dtarget)) = program.interpret(inputs).unwrap();
        assert_eq!(update, Array::scalar(-1f64).unwrap());
        assert_eq!(dx, Array::scalar(-1f64).unwrap());
        assert_eq!(dtarget, Array::scalar(1f64).unwrap());

        // Reversing the inputs makes the direction uphill. Three trials at `1`, `0.5` and `0.25` exhaust the
        // budget, leaving a constant update from the last bisection.
        let (update, derivatives) =
            program.interpret((Array::scalar(2f64).unwrap(), Array::scalar(3f64).unwrap())).unwrap();
        assert_eq!(update, Array::scalar(-0.5f64).unwrap());
        assert_eq!(derivatives, (Array::scalar(0f64).unwrap(), Array::scalar(0f64).unwrap()));
    }

    #[test]
    fn test_scale_by_zoom_line_search_update_termination() {
        // On `f(x) = x⁴`, the capped step still has a negative slope. The cap ends expansion immediately.
        let search = ScaleByZoomLineSearch::new(4).unwrap().with_curvature_relative_tolerance(0.0).unwrap();
        let x = Array::scalar(1f64).unwrap();
        let gradient = Array::scalar(4f64).unwrap();
        let objective = |x: &Array| -> Result<_, OptimizerError> {
            let square = Mul::mul(x, x)?;
            Ok((Mul::mul(&square, &square)?, Mul::mul(&Mul::mul(&square, x)?, &x.fill_like(4f64)?)?))
        };
        let state = search.initialize(&x).unwrap();
        let capped = search.clone().with_maximum_step_size(Some(0.25)).unwrap();
        let arguments = UpdateArguments::from_direction(Array::scalar(-1f64).unwrap(), &x, &gradient)
            .unwrap()
            .with_value_and_gradient_function(&objective);
        let (_, result) = capped.update(&x, arguments, state.clone()).unwrap();
        assert_eq!(result.diagnostics().trial_count(), &Array::scalar(1i32).unwrap());
        assert_eq!(result.step_size(), &Array::scalar(0.25f64).unwrap());
        assert!(result.diagnostics().curvature_error().elements::<f64>().unwrap()[0] > 0.0);

        // Overshooting to `−0.5` brackets the solution. Refining the unit interval once is enough to stop on width,
        // even though the interpolated point still has non-zero slope.
        let narrow = search.with_step_size_precision(1.0).unwrap();
        let arguments = UpdateArguments::from_direction(Array::scalar(-1.5f64).unwrap(), &x, &gradient)
            .unwrap()
            .with_value_and_gradient_function(&objective);
        let (_, result) = narrow.update(&x, arguments, state).unwrap();
        assert_eq!(result.diagnostics().trial_count(), &Array::scalar(2i32).unwrap());
        assert_eq!(result.diagnostics().decrease_error(), &Array::scalar(0f64).unwrap());
        assert!(result.diagnostics().curvature_error().elements::<f64>().unwrap()[0] > 0.0);
    }

    #[test]
    fn test_scale_by_zoom_line_search_update_cubic_refinement() {
        // For `−x³ + 7.5x² − 12x`, the capped trial at `3.5` brackets the minimum. The quadratic trial at `1.5`
        // improves the value but has positive slope, so the bracket reverses to `[1.5, 0]`. The cubic fit then reaches
        // the minimum at `1`, which lies outside the interval that would remain without the exchange.
        let search = ScaleByZoomLineSearch::new(3)
            .unwrap()
            .with_maximum_step_size(Some(1.0))
            .unwrap()
            .with_curvature_relative_tolerance(0.0)
            .unwrap();
        let objective = |x: &Array| -> Result<_, OptimizerError> {
            let quadratic = Mul::mul(x, &Sub::sub(&x.fill_like(7.5f64)?, x)?)?;
            let value = Mul::mul(x, &Sub::sub(&quadratic, &x.fill_like(12f64)?)?)?;
            let factors = Mul::mul(&Sub::sub(x, &x.fill_like(1f64)?)?, &Sub::sub(x, &x.fill_like(4f64)?)?)?;
            let gradient = Mul::mul(&x.fill_like(-3f64)?, &factors)?;
            Ok((value, gradient))
        };
        let x = Array::scalar(0f64).unwrap();
        let (value, gradient) = objective(&x).unwrap();
        let arguments = UpdateArguments::from_direction(Array::scalar(3.5f64).unwrap(), &value, &gradient)
            .unwrap()
            .with_value_and_gradient_function(&objective);
        let state = search.initialize(&x).unwrap();

        let (update, state) = search.update(&x, arguments, state).unwrap();
        assert!((update.elements::<f64>().unwrap()[0] - 1.0).abs() < 1e-12);
        assert_eq!(state.diagnostics().trial_count(), &Array::scalar(3i32).unwrap());
    }

    #[test]
    fn test_scale_by_zoom_line_search_update_approximate_decrease() {
        // At `x = 1` for `x⁴`, the trial at `−0.5` fails Armijo with a residual of `0.5625`. Its slope along the search
        // direction is `0.75`, within the approximate bound of `3`.
        let search = ScaleByZoomLineSearch::new(2).unwrap().with_slope_relative_tolerance(0.25).unwrap();
        let objective = |x: &Array| -> Result<_, OptimizerError> {
            let square = Mul::mul(x, x)?;
            let slope = Mul::mul(&x.fill_like(4f64)?, &Mul::mul(&square, x)?)?;
            Ok((Mul::mul(&square, &square)?, slope))
        };
        let x = Array::scalar(1f64).unwrap();
        let (value, gradient) = objective(&x).unwrap();
        let direction = Array::scalar(-1.5f64).unwrap();
        let arguments = UpdateArguments::from_direction(direction.clone(), &value, &gradient)
            .unwrap()
            .with_value_and_gradient_function(&objective);
        let state = search.initialize(&x).unwrap();

        let (update, result) = search.update(&x, arguments, state.clone()).unwrap();
        assert_eq!(update, direction);
        assert_eq!(result.diagnostics().trial_count(), &Array::scalar(1i32).unwrap());

        let strict = search.with_approximate_decrease_relative_tolerance(None).unwrap();
        let arguments = UpdateArguments::from_direction(direction, &value, &gradient)
            .unwrap()
            .with_value_and_gradient_function(&objective);
        let (_, result) = strict.update(&x, arguments, state).unwrap();
        assert_eq!(result.diagnostics().trial_count(), &Array::scalar(2i32).unwrap());
    }

    #[test]
    fn test_scale_by_zoom_line_search_update_tolerated_decrease() {
        // For `f(x) = −x`, the first step of `0.5` has a decrease error of `0.125`. It passes with tolerance, so the
        // search expands by a factor of `4` to a step of `2` with an error of `0.5`.
        let search = ScaleByZoomLineSearch::new(2)
            .unwrap()
            .with_initial_guess_strategy(InitialGuessStrategy::ScalePrevious(0.5))
            .unwrap()
            .with_increase_factor(4.0)
            .unwrap()
            .with_slope_relative_tolerance(1.25)
            .unwrap()
            .with_approximate_decrease_relative_tolerance(None)
            .unwrap()
            .with_curvature_relative_tolerance(0.0)
            .unwrap()
            .with_tolerance(0.5)
            .unwrap();
        let x = Array::scalar(0f32).unwrap();
        let gradient = Array::scalar(-1f32).unwrap();
        let arguments = UpdateArguments::from_direction(Array::scalar(1f32).unwrap(), &x, &gradient)
            .unwrap()
            .with_value_and_gradient_function(&|x| Ok((Neg::neg(x)?, x.fill_like(-1f32)?)));
        let state = search.initialize(&x).unwrap();
        let (update, result) = search.update(&x, arguments, state).unwrap();
        assert_eq!(update, Array::scalar(2f32).unwrap());
        assert_eq!(result.diagnostics().decrease_error(), &Array::scalar(0.5f32).unwrap());
    }

    #[test]
    fn test_scale_by_zoom_line_search_update_curvature() {
        let search = ScaleByZoomLineSearch::new(2).unwrap().with_curvature_relative_tolerance(1e300).unwrap();
        let x = Array::scalar(1f32).unwrap();
        let value = Array::scalar(0.5f32).unwrap();
        let direction = Array::scalar(-1f32).unwrap();
        let arguments = UpdateArguments::from_direction(direction.clone(), &value, &x)
            .unwrap()
            .with_value_and_gradient_function(&|x| Ok((Mul::mul(&Mul::mul(x, x)?, &x.fill_like(0.5f32)?)?, x.clone())));
        let state = search.initialize(&x).unwrap();
        let (update, result) = search.update(&x, arguments, state.clone()).unwrap();
        assert_eq!(update, direction);
        assert_eq!(result.diagnostics().trial_count(), &Array::scalar(1i32).unwrap());

        // Even an explicitly disabled curvature bound must reject non-finite slopes.
        let search = search.with_curvature_relative_tolerance(f64::INFINITY).unwrap();
        let arguments = UpdateArguments::from_direction(direction, &value, &x)
            .unwrap()
            .with_value_and_gradient_function(&|x| Ok((x.clone(), x.fill_like(f32::NAN)?)));
        let (update, _) = search.update(&x, arguments, state).unwrap();
        assert_eq!(update, Array::scalar(0f32).unwrap());
    }

    #[test]
    fn test_scale_by_zoom_line_search_update_failure() {
        // Along the ascent direction `u = ∇f(x) = (2, 4)`, a step of `1` gives `f = 45` and brackets `[0, 1]`. The
        // quadratic has its minimum at `−0.5` outside that interval. Bisection tries `0.5` with `f = 20` and `0.25`
        // with `f = 11.25`. All three trials miss sufficient decrease, so the search returns the last finite trial at
        // `0.25`.
        let line_search = ScaleByZoomLineSearch::new(3).unwrap();
        let parameters = vec![Array::vector(vec![1.0f32, 2.0]).unwrap()];
        let value = quadratic(&parameters).unwrap();
        let objective_gradients = quadratic_gradients(&parameters);
        let arguments = UpdateArguments::from_value_and_gradients(&value, &objective_gradients)
            .unwrap()
            .with_value_and_gradient_function(&quadratic_with_gradients);
        let state = line_search.initialize(&parameters).unwrap();

        let (updates, state) = line_search.update(&parameters, arguments, state).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![0.5f32, 1.0]).unwrap()]);
        assert_eq!(state.step_size(), &Array::scalar(0.25f32).unwrap());
        assert_eq!(state.value(), &Array::scalar(11.25f32).unwrap());
        assert_eq!(state.diagnostics().trial_count(), &Array::scalar(3i32).unwrap());

        // Every trial returns NaN. A zero step must retain the original value and gradients.
        let direction = vec![Neg::neg(&objective_gradients[0]).unwrap()];
        let arguments = UpdateArguments::from_direction(direction.clone(), &value, &objective_gradients)
            .unwrap()
            .with_value_and_gradient_function(&|parameters| {
                Ok((quadratic(parameters)?.fill_like(f64::NAN)?, quadratic_gradients(parameters)))
            });
        let state = line_search.initialize(&parameters).unwrap();
        let (updates, state) = line_search.update(&parameters, arguments, state).unwrap();
        assert_eq!(updates, vec![Array::vector(vec![0f32, 0.0]).unwrap()]);
        assert_eq!(state.step_size(), &Array::scalar(0.0f32).unwrap());
        assert_eq!(state.value(), &Array::scalar(5.0f32).unwrap());
        assert_eq!(state.gradients(), &objective_gradients);

        // After a zero step, the search scales `1` by `0.5` and reaches the minimum on the first trial.
        let line_search = line_search.with_initial_guess_strategy(InitialGuessStrategy::ScalePrevious(0.5)).unwrap();
        let arguments = UpdateArguments::from_direction(direction, &value, &objective_gradients)
            .unwrap()
            .with_value_and_gradient_function(&quadratic_with_gradients);
        let (_, state) = line_search.update(&parameters, arguments, state).unwrap();
        assert_eq!(state.step_size(), &Array::scalar(0.5f32).unwrap());
        assert_eq!(state.diagnostics().trial_count(), &Array::scalar(1i32).unwrap());
    }

    #[test]
    fn test_scale_by_zoom_line_search_update_best_safe_step() {
        let objective = |point: &Array| -> Result<_, OptimizerError> {
            let residual = Sub::sub(point, &Array::scalar(1.1f64)?)?;
            Ok((Mul::mul(&residual, &residual)?, Add::add(&residual, &residual)?))
        };
        let parameter = Array::scalar(0f64).unwrap();
        let direction = Array::scalar(1f64).unwrap();
        let (value, gradient) = objective(&parameter).unwrap();
        let (expected_value, expected_gradient) = objective(&direction).unwrap();

        // Each search has two trials. A second step size of `2` passes the decrease test with a worse value than the
        // first. A step size of `3` fails the test. In both cases the value, gradient, and errors must describe the
        // first step, and the count must include both trials.
        for factor in [2.0, 3.0] {
            let search = ScaleByZoomLineSearch::new(2)
                .unwrap()
                .with_curvature_relative_tolerance(0.05)
                .unwrap()
                .with_increase_factor(factor)
                .unwrap();
            let state = search.initialize(&parameter).unwrap();
            let arguments = UpdateArguments::from_direction(direction.clone(), &value, &gradient)
                .unwrap()
                .with_value_and_gradient_function(&objective);
            let (update, state) = search.update(&parameter, arguments, state).unwrap();
            assert_eq!(update, direction);
            assert_eq!(state.step_size(), &direction);
            assert_eq!(state.value(), &expected_value);
            assert_eq!(state.gradients(), &expected_gradient);
            assert_eq!(state.diagnostics().trial_count(), &Array::scalar(2i32).unwrap());
            assert_eq!(state.diagnostics().decrease_error(), &Array::scalar(0f64).unwrap());
            assert!((state.diagnostics().curvature_error().elements::<f64>().unwrap()[0] - 0.09).abs() < 1e-12);
        }
    }

    #[test]
    fn test_scale_by_zoom_line_search_update_mixed_precision() {
        let objective = |x: &Array| -> Result<_, OptimizerError> { Ok((Mul::mul(x, x)?, Add::add(x, x)?)) };
        let search = ScaleByZoomLineSearch::new(2).unwrap().with_maximum_step_size(Some(0.1)).unwrap();
        let parameter = Array::scalar(0.3f64).unwrap();
        let (value, gradient) = objective(&parameter).unwrap();
        let arguments = UpdateArguments::from_direction(Array::scalar(-3f32).unwrap(), &value, &gradient)
            .unwrap()
            .with_value_and_gradient_function(&objective);
        let state = search.initialize(&parameter).unwrap();

        // The trial point must include the rounding of the `f32` update before addition to the `f64` parameter.
        let (update, state) = search.update(&parameter, arguments, state).unwrap();
        let (applied_value, applied_gradient) = objective(&parameter.apply_update(update).unwrap()).unwrap();
        assert_eq!(state.value(), &applied_value);
        assert_eq!(state.gradients(), &applied_gradient);
    }

    #[test]
    fn test_scale_by_zoom_line_search_update_small_step() {
        // The step rounds to zero in `f32`, but the scaled update reaches the minimum of `x²`.
        let step_size = 2f64.powi(-160);
        let search = ScaleByZoomLineSearch::new(1)
            .unwrap()
            .with_initial_guess_strategy(InitialGuessStrategy::Fixed(step_size))
            .unwrap();
        let objective = |x: &Array| -> Result<_, OptimizerError> { Ok((Mul::mul(x, x)?, Add::add(x, x)?)) };
        let parameter = Array::scalar(2f64.powi(-60)).unwrap();
        let (value, gradient) = objective(&parameter).unwrap();
        let direction = Array::scalar(-2f32.powi(100)).unwrap();
        let arguments = UpdateArguments::from_direction(direction, &value, &gradient)
            .unwrap()
            .with_value_and_gradient_function(&objective);
        let state = search.initialize(&parameter).unwrap();

        let (update, state) = search.update(&parameter, arguments, state).unwrap();
        assert_eq!(update, Array::scalar(-2f32.powi(-60)).unwrap());
        assert_eq!(state.step_size(), &Array::scalar(step_size).unwrap());
        assert_eq!(state.value(), &Array::scalar(0f64).unwrap());
        assert_eq!(state.gradients(), &Array::scalar(0f64).unwrap());
    }

    #[test]
    fn test_scale_by_zoom_line_search_update_wide_slope() {
        // The initial slope of `x² / 2` along the negative gradient overflows if multiplied before widening.
        let parameter = Array::scalar(1e20f64).unwrap();
        let gradient = Array::scalar(1e20f32).unwrap();
        let value = Array::scalar(5e39f64).unwrap();
        let direction = Neg::neg(&gradient).unwrap();
        let arguments = UpdateArguments::from_direction(direction.clone(), &value, &gradient)
            .unwrap()
            .with_value_and_gradient_function(&|x| Ok((Mul::mul(&Mul::mul(x, x)?, &x.fill_like(0.5f64)?)?, x.clone())));
        let search = ScaleByZoomLineSearch::new(2).unwrap().with_approximate_decrease_relative_tolerance(None).unwrap();
        let state = search.initialize(&parameter).unwrap();
        let (update, result) = search.update(&parameter, arguments, state).unwrap();
        assert_eq!(update, direction);
        assert_eq!(result.diagnostics().trial_count(), &Array::scalar(1i32).unwrap());
    }

    #[test]
    fn test_scale_by_zoom_line_search_update_arguments() {
        let line_search = ScaleByZoomLineSearch::new(5).unwrap();
        let parameters = vec![Array::vector(vec![1.0f32, 2.0]).unwrap()];
        let value = quadratic(&parameters).unwrap();
        let objective_gradients = quadratic_gradients(&parameters);
        let arguments = UpdateArguments::from_direction(parameters.clone(), &value, &objective_gradients)
            .unwrap()
            .with_value_function(&quadratic);
        let state = line_search.initialize(&parameters).unwrap();
        assert!(matches!(
            line_search.update(&parameters, arguments, state.clone()),
            Err(OptimizerError::MissingArgument { message })
                if message == "`ScaleByZoomLineSearch` requires the `value_and_gradient_function` update argument, \
                               which was not provided",
        ));

        // A restored step size must be a scalar even when the only parameter is a vector.
        let mut malformed = state.clone();
        malformed.step_size = Array::vector(vec![1f32]).unwrap();
        let complete = UpdateArguments::from_direction(parameters.clone(), &value, &objective_gradients)
            .unwrap()
            .with_value_and_gradient_function(&quadratic_with_gradients);
        assert!(matches!(
            line_search.update(&parameters, complete, malformed),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `step_size` to be a rank-0 signed floating-point array but got `f32[1]`",
        ));

        // A fixed step size that rounds to zero would leave the search unable to expand.
        let small = line_search.clone().with_initial_guess_strategy(InitialGuessStrategy::Fixed(1e-300)).unwrap();
        let complete = UpdateArguments::from_direction(parameters.clone(), &value, &objective_gradients)
            .unwrap()
            .with_value_and_gradient_function(&quadratic_with_gradients);
        assert!(matches!(
            small.update(&parameters, complete, state.clone()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`InitialGuessStrategy::Fixed` `1e-300` rounds to `0` in `f32`",
        ));

        let arguments = UpdateArguments::from_direction(parameters.clone(), &value, &objective_gradients)
            .unwrap()
            .with_value_and_gradient_function(&|point| Ok((quadratic(point)?, Vec::new())));
        assert!(matches!(
            line_search.update(&parameters, arguments, state.clone()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the parameter count of `gradients` to be 1 but got 0",
        ));

        let arguments = UpdateArguments::from_direction(parameters.clone(), &value, &objective_gradients)
            .unwrap()
            .with_value_and_gradient_function(&|point| Ok((point[0].clone(), point.clone())));
        assert!(matches!(
            line_search.update(&parameters, arguments, state),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected `objective` to be a rank-0 signed floating-point array but got `f32[2]`",
        ));
    }

    #[test]
    fn test_scale_by_zoom_line_search_update_reference_trajectory() {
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

        let optimizer = Chain::new(Scale::new(-1.0).unwrap(), ScaleByZoomLineSearch::new(15).unwrap());
        assert_parity(&parity_quadratic_updates(&optimizer, 4), &EXPECTED);
    }
}
