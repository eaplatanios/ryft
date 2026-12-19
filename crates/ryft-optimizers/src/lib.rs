#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-optimizers.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-optimizers.svg"
)]

//! Turn gradients into updates for a model and carry the optimizer's state from one training step to the next.
//!
//! An [`Optimizer`] defines the update rule. You keep the parameters and the state, so you can reuse one optimizer for
//! independent runs. Call [`Optimizer::initialize`] once per run. On each step, pass the gradients, state and current
//! parameters to [`Optimizer::update`]. It returns signed changes to add with [`Optimizable::apply_updates`] and the
//! state to pass to the next step.
//!
//! # Example
//!
//! Start with `[0, 1]` and minimize the sum of `(x − 3)²` over the elements `x` of the vector. Both elements should
//! approach `3`. Use [`Adam`] with a constant learning rate of `0.1`.
//!
//! ```rust
//! use ryft_core::{Array, Reduce, differentiate_at};
//! use ryft_optimizers::{Adam, Optimizable, Optimizer, UpdateArguments};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let optimizer = Adam::new(0.1);
//! let mut parameters = Array::vector(vec![0.0f32, 1.0])?;
//! let mut state = optimizer.initialize(&parameters)?;
//!
//! for _ in 0..200 {
//!     let (_, gradients) = differentiate_at(parameters.clone()).value_and_gradient(|parameters| {
//!         let residuals = parameters - 3.0f32;
//!         (&residuals * &residuals).sum(&[0])
//!     })?;
//!
//!     let (updates, next_state) = optimizer.update(gradients, state, &parameters, &UpdateArguments::new())?;
//!     parameters = parameters.apply_updates(updates)?;
//!     state = next_state;
//! }
//!
//! assert!(parameters.elements::<f32>()?.iter().all(|parameter| (parameter - 3.0).abs() < 0.1));
//! # Ok(())
//! # }
//! ```
//!
//! The first gradient is `[-6, -4]`. Why do both elements increase by about `0.1`? On the first step, Adam divides
//! each gradient by approximately its own magnitude. Multiplying by the negative learning rate then gives two positive
//! updates of about the same size. On later steps, Adam draws on the running estimates of the gradients and their
//! squares in `next_state`. Initializing the state inside the loop would discard that history.
//!
//! # State
//!
//! The vector above is a single leaf. A model can also be a [`Parameterized`] structure with many leaves. In either
//! case the updates follow the same paths as the parameters. The state is a separate structure that can hold several
//! statistics for each parameter as well as counters shared by the whole model.
//!
//! For example, if your parameters include a field at `$.weights`, [`AdamState`] stores its first moment at
//! `$.adam.first_moments.weights`. [`Parameterized::named_parameters`] gives you these paths for checkpointing. To
//! resume a run, restore the parameters and optimizer state together, with the same shapes, storage types, masks, group
//! ordering and optimizer settings. Mismatched paths and statistic shapes can cause
//! [`OptimizerError::StructureMismatch`]. A different schedule or partition can
//! change the meaning of a checkpoint even if its leaves still fit.
//!
//! [`SelectedLeaves`] preserves the original paths in masked statistics. For mixed models, check the storage types of
//! shared statistics. For example, [`Prodigy`] uses `f64` for both shared scalars if any parameter uses `f64`.
//!
//! The same rule works with host [arrays](ryft_core::Array) and with tracers for differentiation or staging. A compiled
//! training step can take the state as an input and return its successor as an output. Optimizers that create a step
//! count use the first parameter leaf to determine its domain and placement. They need at least one leaf, even when
//! [`Masked`] or [`Partition`] selects only part of the model.
//!
//! # Building Optimizers
//!
//! To change the update rule, start with a [named optimizer](optimizers) such as [`Sgd`] or [`Lbfgs`], or combine
//! [`transformations`] with [`Chain`]. For example, [`ClipByGlobalNorm`] can bound the gradients before [`ScaleByAdam`]
//! updates its moments. Finish with [`ScaleBySchedule::learning_rate`] to turn the result into a descent step. You can
//! pass a constant `f64` or a [`Schedule`] from [`schedules`]. [`JoinedSchedule`] switches between schedules at step
//! boundaries.
//!
//! Use [`combinators`] to choose which leaves a rule sees and [`wrappers`] to control when it runs. For example,
//! [`MultiSteps`] can accumulate several batches of gradients before advancing the inner optimizer. [`ApplyIfFinite`]
//! can skip steps with non-finite gradients. [`InjectLearningRate`] makes the learning rate part of the state.
//!
//! The example passes empty [`UpdateArguments`] because Adam needs only the gradients, parameters and state. A line
//! search also needs information about the objective. For example, [`ScaleByZoomLineSearch`] uses the current value and
//! gradients and a function that evaluates both at trial parameters. The search stops early in both eager and compiled
//! steps.
//!
//! # Numerics
//!
//! Use signed floating-point arrays with matching shapes for each parameter and its gradient. By default, moments
//! and norms use `f32` for `f32` and narrower types such as `bf16`, and `f64` for `f64` inputs. [`ClipByGlobalNorm`]
//! accumulates the global norm in `f64` if any gradient leaf has that type. Built-in [schedules] return `f32` values
//! even for `f64` parameters. For a fixed coefficient that needs double precision, use [`Scale`] on `f64` gradients.
//!
//! Most transformations return updates in the gradient data type. [`KeepParametersNonnegative`] and [`Lookahead`] can
//! return wider updates to preserve a constraint or synchronize parameters. [`Optimizable::apply_updates`] adds each
//! update in the common data type and rounds the sum to the parameter data type. A [`Chain`] passes each result to the
//! next stage. Use at least `f32` gradients when an intermediate direction may overflow or underflow before a later
//! scale brings it back into range. Named rules such as [`RmsProp`] keep these intermediates wider.
//!
//! For rules that square a gradient directly, its square must fit in the statistic type. For example, a gradient above
//! about `1.84e19` in magnitude overflows when squared in `f32`. Place [`ClipByGlobalNorm`] before the adaptive rule
//! to limit the inputs to its moments. An explicit narrower storage type must also accommodate the accumulated values.
//! Choose a positive stabilizer that stays nonzero in the statistic type. For example, [`ScaleByRms`] with zero `ε`
//! can divide by zero when a gradient and its second moment are both zero.
//!
//! Initialization chooses the storage type of each statistic from the parameters and any explicit storage settings.
//! Updates preserve those types so that the next call to a compiled step can accept the state. Step counts are rank-0
//! `i32` arrays that saturate at `i32::MAX`.

// Derive macros use `ryft::...` paths by default. Resolve them through `ryft-core` inside this crate.
extern crate ryft_core as ryft;

pub mod combinators;
pub mod optimizers;
pub mod schedules;
pub mod transformations;
pub mod wrappers;

mod macros;

pub use combinators::{
    Chain, Freeze, Masked, MaskedState, Partition, PartitionState, SelectedLeaves, SelectiveTransform,
};
pub use optimizers::{
    AdaBelief, AdaBeliefState, Adadelta, AdadeltaState, Adafactor, AdafactorState, Adagrad, AdagradState, Adam,
    AdamState, AdamW, AdamWState, Adamax, AdamaxState, Adan, AdanState, Amsgrad, AmsgradState, Dimuon, DimuonState,
    Fromage, Lamb, LambState, Lars, LarsState, Lbfgs, LbfgsState, Lion, LionState, Muon, MuonState, NoisySgd,
    NoisySgdState, NovoGrad, NovoGradState, OptimisticAdam, OptimisticAdamState, OptimisticGradientDescent,
    OptimisticGradientDescentState, PolyakSgd, PolyakSgdState, Prodigy, ProdigyState, Radam, RadamState, RmsProp,
    RmsPropState, Rprop, RpropState, Sgd, SgdState, SignSgd, SignSgdState, Sm3, Sm3State, Yogi, YogiState,
};
pub use schedules::{
    CosineDecaySchedule, CosineOneCycleSchedule, ExponentialDecaySchedule, Interpolation, JoinedSchedule,
    LinearOneCycleSchedule, LinearSchedule, PiecewiseConstantSchedule, PiecewiseInterpolateSchedule,
    PolynomialSchedule, Schedule, SgdrSchedule, WarmupCosineDecaySchedule, WarmupExponentialDecaySchedule,
};
pub use transformations::{
    AdaptiveGradientClip, AddDecayedWeights, AddNoise, AddNoiseState, BacktrackingLineSearchInfo, Centralize, Clip,
    ClipByBlockRms, ClipByGlobalNorm, Ema, EmaState, InitialGuessStrategy, KeepParametersNonnegative, LionMode,
    MuonDimensionNumbers, MuonPreconditioning, NewtonSchulzCoefficients, NormalizeByUpdateNorm, ObjectiveDispatch,
    ObjectiveScalar, PolyakVariant, ReduceOnPlateau, ReduceOnPlateauState, Scale, ScaleByAdadelta,
    ScaleByAdadeltaState, ScaleByAdam, ScaleByAdamState, ScaleByAdamax, ScaleByAdan, ScaleByAdanState, ScaleByAmsgrad,
    ScaleByAmsgradState, ScaleByBacktrackingLineSearch, ScaleByBacktrackingLineSearchState, ScaleByBelief,
    ScaleByDimuon, ScaleByDimuonState, ScaleByFactoredRms, ScaleByFactoredRmsState, ScaleByLbfgs, ScaleByLbfgsState,
    ScaleByLion, ScaleByLionState, ScaleByMuon, ScaleByMuonState, ScaleByNovoGrad, ScaleByNovoGradState,
    ScaleByOptimisticGradient, ScaleByOptimisticGradientState, ScaleByParameterBlockNorm, ScaleByParameterBlockRms,
    ScaleByPolyak, ScaleByRadam, ScaleByRms, ScaleByRmsState, ScaleByRprop, ScaleByRpropState, ScaleByRss,
    ScaleByRssState, ScaleBySchedule, ScaleByScheduleState, ScaleBySign, ScaleBySm3, ScaleBySm3State, ScaleByStddev,
    ScaleByStddevState, ScaleByTrustRatio, ScaleByYogi, ScaleByZoomLineSearch, ScaleByZoomLineSearchState,
    ScheduledWeightDecay, SetToZero, Trace, TraceState, ZeroNans, ZeroNansState, ZoomLineSearchInfo, global_norm,
};
pub use wrappers::{
    ApplyEvery, ApplyEveryState, ApplyIfFinite, ApplyIfFiniteState, Conditional, ConditionalState, InjectLearningRate,
    InjectLearningRateState, Lookahead, LookaheadParameters, LookaheadState, MultiSteps, MultiStepsState, ScheduleFree,
    ScheduleFreeAdamW, ScheduleFreeSgd, ScheduleFreeState, StepCondition, UpdateSkipCriterion,
};

use std::fmt::Display;

use thiserror::Error;

use ryft_core::{
    Add, ArrayOperations, ArrayType, ComparisonDirection, DataType, Div, Fill, Mul, Neg, Parameter, ParameterError,
    ParameterPath, Parameterized, ProgramError, ReductionKind, Rem, Sub, Typed,
};

/// Errors from configuring an optimizer, initializing its state or computing an update. Array operations and parameter
/// traversal preserve the underlying [`ProgramError`] or [`ParameterError`].
#[derive(Error, Clone, Debug, PartialEq, Eq, Hash)]
pub enum OptimizerError {
    #[error(transparent)]
    Program(ProgramError),

    #[error(transparent)]
    Parameter(#[from] ParameterError),

    #[error("{message}")]
    StructureMismatch { message: String },

    #[error("{message}")]
    InvalidConfiguration { message: String },

    #[error("{message}")]
    MissingArgument { message: String },
}

impl From<ProgramError> for OptimizerError {
    #[inline]
    fn from(error: ProgramError) -> Self {
        // A nested function returns `ProgramError`. Preserve the optimizer diagnostic across that boundary.
        if let Some(optimizer) = error.downcast_custom::<OptimizerError>() {
            optimizer.clone()
        } else {
            Self::Program(error)
        }
    }
}

impl From<OptimizerError> for ProgramError {
    #[inline]
    fn from(error: OptimizerError) -> Self {
        match error {
            OptimizerError::Program(error) => error,
            error => Self::custom(error),
        }
    }
}

/// An array value that built-in optimizers use for parameters, gradients and state. Use [`Optimizable`] to apply
/// updates to an entire parameter structure.
///
/// In addition to [`ArrayOperations`] on [`ArrayType`], the value's [domain](ryft_core::Value::Domain) must support
/// [`Fill`] for `i32`. This lets the optimizer create a rank-0 step count even if every parameter is a floating-point
/// matrix.
///
/// The blanket implementation covers host [arrays](ryft_core::Array) and tracers for staging and differentiation.
/// Use this bound in generic code that needs the same operations. Line searches also require
/// [`Concretizable<bool>`](ryft_core::Concretizable). See [`ObjectiveDispatch`] for an example.
pub trait OptimizerValue: ArrayOperations<Type = ArrayType, Domain: Fill<i32, Self>> {}

impl<P: ArrayOperations<Type = ArrayType>> OptimizerValue for P where P::Domain: Fill<i32, P> {}

// TODO(eaplatanios): Review from here onwards.

/// A rule that maps gradients to updates and carries state between steps.
///
/// Call [`Self::initialize`] once for each set of parameters. Pass the resulting state to [`Self::update`], then use
/// the state it returns for the next step. Keeping the state separate from the rule lets you reuse an optimizer across
/// independent runs. To take a step, add the final updates with [`Optimizable::apply_updates`]. For example, gradient
/// descent returns the gradient multiplied by the negative learning rate.
///
/// # State and Parameters
///
/// [`Self::State`] depends on the type `S` of the parameters. Both are [`Parameterized`] structures with leaves of type
/// `P`. The gradients must match the parameters in leaf order, paths and shapes. Statistics stored in an `S` follow the
/// same paths within their field of the state, but their shapes can differ. For example, [`ScaleByFactoredRms`] can
/// keep separate statistics for the rows and columns of a matrix.
///
/// A custom rule can use a tuple such as `(P, S)` for a step count and one statistic per parameter. For named
/// checkpoint paths, implement [`Parameterized`] for a state struct with the corresponding fields.
///
/// You can differentiate through an update, pass the state into and out of a compiled function or checkpoint its leaves
/// by path with [`Parameterized::named_parameters`]. The built-in rules use array operations such as selection for
/// decisions that depend on array values. This lets a compiled step make those decisions without reading the values
/// back to the host. A selection still evaluates both candidates. If you differentiate through a custom rule used in a
/// conditional wrapper, guard singular operations even on steps whose results will be discarded.
///
/// # Writing a Stateless Rule
///
/// This rule uses `tanh(g)` to approximate the sign of each gradient element smoothly. It rebuilds the parameter
/// structure so [`Scale`] can check it against the model and apply the signed step size. Both rules use `()` as their
/// state.
///
/// ```rust
/// use ryft_core::{Array, Parameterized};
/// use ryft_optimizers::{Optimizer, OptimizerError, OptimizerValue, Scale, UpdateArguments};
///
/// struct SmoothDescent(Scale);
///
/// impl<P: OptimizerValue> Optimizer<P> for SmoothDescent {
///     type State<S: Parameterized<P>> = ();
///
///     fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<(), OptimizerError> {
///         self.0.initialize(parameters)
///     }
///
///     fn update<S: Parameterized<P>>(
///         &self,
///         gradients: S,
///         state: (),
///         parameters: &S,
///         arguments: &UpdateArguments<'_, P, S>,
///     ) -> Result<(S, ()), OptimizerError> {
///         let structure = gradients.parameter_structure();
///         let updates = gradients.into_parameters().map(|gradient| gradient.tanh()).collect::<Result<Vec<_>, _>>()?;
///         self.0.update(S::from_parameters(structure, updates)?, state, parameters, arguments)
///     }
/// }
///
/// # fn main() -> Result<(), OptimizerError> {
/// let rule = SmoothDescent(Scale::new(-0.1)?);
/// let parameters = Array::scalar(0f32)?;
/// let state = rule.initialize(&parameters)?;
/// let (update, _) = rule.update(Array::scalar(1f32)?, state, &parameters, &UpdateArguments::new())?;
/// assert!((update.elements::<f32>()?[0] + 0.1 * 1f32.tanh()).abs() < 1e-7);
/// # Ok(())
/// # }
/// ```
pub trait Optimizer<P: Parameter> {
    /// The [`Parameterized`] state to carry between updates for parameters of type `S`. Stateless transformations use
    /// `()`, which has no leaves. Stateful transformations can store a step count, statistics for each leaf or both.
    type State<S: Parameterized<P>>: Parameterized<P>;

    /// Creates the initial state for `parameters`. Most statistics start at a constant. Some rules also need the
    /// initial parameter values. [`Prodigy`] measures how far the parameters move from their starting point, and
    /// [`ScheduleFree`] starts both iterates there.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::StructureMismatch`] if the optimizer needs a leaf to create its step count and
    /// `parameters` is empty. Initialization can also fail if the optimizer does not support the shape or data type of
    /// a parameter, or if an array operation fails.
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError>;

    /// Returns `(updates, next_state)`. The updates have the same structure as `parameters`. Pass them to the next
    /// transformation in a [`Chain`] or add them to the parameters with [`Optimizable::apply_updates`].
    ///
    /// # Parameters
    ///
    ///   - `gradients`: Gradients at the current parameters or the updates from the preceding transformation.
    ///   - `state`: State from [`Self::initialize`] or the previous step with the same optimizer and parameter paths.
    ///   - `parameters`: Current parameter values. Rules such as weight decay read them directly.
    ///   - `arguments`: Extra inputs required by the rule, such as the objective value. Pass [`UpdateArguments::new`]
    ///     if the rule needs none.
    ///
    /// # Errors
    ///
    /// Array transformations report mismatched paths, shapes and malformed state counters, flags or scalar statistics
    /// with [`OptimizerError::StructureMismatch`]. Generic combinators can pass unselected leaves through without
    /// inspecting their shapes. Rules return [`OptimizerError::MissingArgument`] for a missing input and
    /// [`OptimizerError::InvalidConfiguration`] for unsupported inputs. Array operations and caller-supplied functions
    /// can also fail.
    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError>;
}

/// Extra inputs that [`Optimizer::update`] borrows for one step. Start with [`Self::new`] and supply the inputs your
/// optimizer needs.
///
/// For example, a line search in a [`Chain`] receives a search direction from the preceding transformation. To measure
/// the slope along that direction, it also needs the original gradients. Pass them with [`Self::with_gradients`] and
/// the current objective value with [`Self::with_value`]. For trial points, [`ScaleByBacktrackingLineSearch`] needs
/// [`Self::with_objective`], while [`ScaleByZoomLineSearch`] needs [`Self::with_value_and_gradient_function`] to check
/// curvature. The caller supplies the derivatives because an optimizer cannot differentiate an arbitrary function over
/// `P`. Both searches stop evaluating trial points when they finish. Pass dynamic inputs such as a training batch with
/// [`Self::with_objective_and_inputs`] or [`Self::with_value_and_gradient_inputs`] so they remain available inside a
/// compiled loop.
///
/// A host [`Array`](ryft_core::Array) calls the function directly. For values that bind operations through a domain,
/// Ryft traces the function with the loop body's array type. Let the closure infer its argument types or use a function
/// generic over [`OptimizerValue`]. Use Ryft operations for effects that must run per trial.
///
/// The arguments borrow the supplied arrays until the arguments are dropped. If you replace `value` or `gradients`
/// after a step, construct the arguments inside the call to [`Optimizer::update`] as in the [`Lbfgs`] example.
///
/// A chain passes the same arguments to each transformation. [`Masked`] restricts gradients to the selected leaves and
/// holds the other parameters fixed during trial evaluations.
///
/// If you implement a transformation, request required inputs with [`Self::validate_value`],
/// [`Self::validate_gradients`], [`Self::validate_objective`] or [`Self::validate_value_and_gradient_function`]. These
/// functions report [`OptimizerError::MissingArgument`] if the caller omitted an input.
pub struct UpdateArguments<'o, P: Parameter, S> {
    /// Rank-0 objective value at the current parameters.
    value: Option<&'o P>,

    /// Original gradients, even if an earlier transformation has changed the direction of the step.
    gradients: Option<&'o S>,

    /// Evaluates the objective at trial parameters and returns a rank-0 array.
    objective: Option<Box<Objective<'o, S, P>>>,

    /// Returns the rank-0 objective value and a gradient for each trial parameter.
    value_and_gradient_function: Option<Box<Objective<'o, S, (P, S)>>>,

    /// A bounded backtracking loop traced with its objective in the loop body.
    backtracking: Option<transformations::line_search::BacktrackingLoop<'o, P, S>>,

    /// A bounded zoom loop traced with its objective and gradient in the loop body.
    zoom: Option<transformations::line_search::ZoomLoop<'o, P, S>>,
}

impl<'o, P: Parameter, S> UpdateArguments<'o, P, S> {
    /// Creates an empty set of arguments. Use this for rules such as [`AdamW`] that need no extra inputs.
    #[inline]
    pub fn new() -> Self {
        Self {
            value: None,
            gradients: None,
            objective: None,
            value_and_gradient_function: None,
            backtracking: None,
            zoom: None,
        }
    }

    /// Supplies the rank-0 floating-point objective value at the current parameters.
    #[inline]
    pub fn with_value(mut self, value: &'o P) -> Self {
        self.value = Some(value);
        self
    }

    /// Supplies the gradients at the current parameters before any transformation in a [`Chain`] modifies them.
    #[inline]
    pub fn with_gradients(mut self, gradients: &'o S) -> Self {
        self.gradients = Some(gradients);
        self
    }

    /// Returns the current objective value, or `None` if the caller omitted it.
    #[inline]
    pub fn value(&self) -> Option<&'o P> {
        self.value
    }

    /// Returns the original gradients, or `None` if the caller omitted them.
    #[inline]
    pub fn gradients(&self) -> Option<&'o S> {
        self.gradients
    }

    /// Returns the objective for a single evaluation, or `None` if the caller omitted it.
    #[inline]
    pub fn objective(&self) -> Option<&Objective<'o, S, P>> {
        self.objective.as_deref()
    }

    /// Returns the joint value and gradient function, or `None` if the caller omitted it.
    #[inline]
    pub fn value_and_gradient_function(&self) -> Option<&Objective<'o, S, (P, S)>> {
        self.value_and_gradient_function.as_deref()
    }

    /// Checks that the current objective value is a floating-point scalar and returns a reference to it.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::MissingArgument`] naming `optimizer` when the value was not provided, or
    /// [`OptimizerError::InvalidConfiguration`] when it is not a rank-0 floating-point array.
    pub fn validate_value(&self, optimizer: &str) -> Result<&'o P, OptimizerError>
    where
        P: Typed<Type = ArrayType>,
    {
        let value = self.value.ok_or_else(|| OptimizerError::MissingArgument {
            message: format!("`{optimizer}` requires the `value` update argument, which was not provided"),
        })?;
        validate_scalar("value", value, ValidationSource::Input)?;
        Ok(value)
    }

    /// Returns the original gradients. The optimizer must check their structure against the parameters.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::MissingArgument`] naming `optimizer` when the gradients were not provided.
    pub fn validate_gradients(&self, optimizer: &str) -> Result<&'o S, OptimizerError> {
        self.gradients.ok_or_else(|| OptimizerError::MissingArgument {
            message: format!("`{optimizer}` requires the `gradients` update argument, which was not provided"),
        })
    }

    /// Requires a function that evaluates the objective at trial parameters. Returns the function without calling it.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::MissingArgument`] naming `optimizer` when the function was not provided.
    pub fn validate_objective(&self, optimizer: &str) -> Result<&Objective<'o, S, P>, OptimizerError> {
        self.objective.as_deref().ok_or_else(|| OptimizerError::MissingArgument {
            message: format!("`{optimizer}` requires the `objective` update argument, which was not provided"),
        })
    }

    /// Requires a function that computes both the value and the gradients at trial parameters. Returns the function
    /// without calling it.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::MissingArgument`] naming `optimizer` when the function was not provided.
    pub fn validate_value_and_gradient_function(
        &self,
        optimizer: &str,
    ) -> Result<&Objective<'o, S, (P, S)>, OptimizerError> {
        self.value_and_gradient_function.as_deref().ok_or_else(|| OptimizerError::MissingArgument {
            message: format!(
                "`{optimizer}` requires the `value_and_gradient_function` update argument, which was not provided"
            ),
        })
    }
}

impl<P: Parameter, S> Default for UpdateArguments<'_, P, S> {
    fn default() -> Self {
        Self::new()
    }
}

/// A [`Parameterized`] structure whose leaves support optimizer updates.
///
/// Ryft implements this trait for every [`Parameterized`] structure with [`OptimizerValue`] leaves.
/// Each method consumes the current parameters and returns their replacement. Use [`Self::apply_updates`] for
/// signed changes from [`Optimizer::update`]. To track a second set of parameters, blend in new values with
/// [`Self::incremental_update`] or copy them at fixed intervals with [`Self::periodic_update`].
pub trait Optimizable<P: OptimizerValue>: Parameterized<P> {
    /// Adds the signed `updates` to these parameters. Each update must match its parameter in path and shape.
    /// For example, if [`Sgd`] returns `−0.2` for a parameter whose value is 1, the new value is 0.8.
    ///
    /// Each addition uses the [common data type](DataType::promoted) of the two leaves. For example, Ryft adds an `f32`
    /// update to a `bf16` parameter in `f32` and rounds only the sum back to `bf16`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::StructureMismatch`] for different structures or leaf shapes,
    /// [`OptimizerError::InvalidConfiguration`] for incompatible data types, and other [`OptimizerError`]s when
    /// addition or conversion fails.
    fn apply_updates(self, updates: Self) -> Result<Self, OptimizerError> {
        validate_leaf_count("updates", self.parameter_count(), updates.parameter_count())?;

        let structure = self.parameter_structure();
        let parameters = self
            .into_named_parameters()
            .zip(updates.into_named_parameters())
            .enumerate()
            .map(|(index, ((path, parameter), (actual, update)))| {
                validate_path("updates", index, &path, &actual)?;
                apply_update(&path, &parameter, &update)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        Ok(Self::from_parameters(structure, parameters)?)
    }

    /// Blends `new_parameters` into these parameters with weight `α = step_size`. Each result is
    /// `α · new + (1 − α) · old`. For example, `target.incremental_update(&source, 0.25)` gives the source a quarter
    /// of the weight. Any finite weight is valid, so values outside `[0, 1]` extrapolate.
    ///
    /// Use this for Polyak averaging at evaluation time or to update a target network in temporal difference learning.
    /// Each pair of leaves uses the [statistic data type](crate#numerics) of their promoted type for the calculation.
    /// The result keeps the data type of the old parameter.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::StructureMismatch`] for different structures or leaf shapes,
    /// [`OptimizerError::InvalidConfiguration`] for incompatible data types or a non-finite `step_size`, and other
    /// [`OptimizerError`]s when the array operations fail.
    fn incremental_update(self, new_parameters: &Self, step_size: f64) -> Result<Self, OptimizerError> {
        validate_finite("step_size", step_size)?;
        validate_leaf_count("old_parameters", new_parameters.parameter_count(), self.parameter_count())?;

        let structure = self.parameter_structure();
        let averages = new_parameters
            .named_parameters()
            .zip(self.into_named_parameters())
            .enumerate()
            .map(|(index, ((path, new), (actual, old)))| {
                validate_path("old_parameters", index, &path, &actual)?;
                let promoted = promote_pair(&path, ("old parameter", &old), ("new parameter", new))?;
                let data_type = old.r#type().data_type();
                let statistic_type = statistic_data_type(promoted);
                let new = new.convert_to(statistic_type)?;
                let old = old.convert_to(statistic_type)?;

                let average = Add::add(
                    &Mul::mul(&new.fill_like(step_size)?, &new)?,
                    &Mul::mul(&old.fill_like(1.0 - step_size)?, &old)?,
                )?;
                Ok(average.convert_to(data_type)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        Ok(Self::from_parameters(structure, averages)?)
    }

    /// Returns the values of `new_parameters` when `steps` is a multiple of `update_period` and the values of `self`
    /// otherwise. For example, `target.periodic_update(source, &steps, 2)` refreshes a target network at steps
    /// 0, 2, 4 and so on. The result always uses the parameter structure of `new_parameters`.
    ///
    /// Pass `steps` as a rank-0 integer array. The comparison and selection use array operations so a compiled training
    /// step can choose the parameters without reading the counter back to the host.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::StructureMismatch`] for different structures or leaf shapes,
    /// [`OptimizerError::InvalidConfiguration`] when `steps` is not a rank-0 integer array or `update_period` falls
    /// outside `[1, i32::MAX]`, and other [`OptimizerError`]s when the array operations fail.
    fn periodic_update(self, new_parameters: Self, steps: &P, update_period: usize) -> Result<Self, OptimizerError> {
        if update_period == 0 || i32::try_from(update_period).is_err() {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!("`update_period` must be in `[1, {}]` but got `{update_period}`", i32::MAX),
            });
        }

        validate_leaf_count("old_parameters", new_parameters.parameter_count(), self.parameter_count())?;

        let step_type = steps.r#type();
        if step_type.rank() != 0 || !step_type.data_type().is_integer() {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!("expected `steps` to be a rank-0 integer array but got `{step_type}`"),
            });
        }

        // A period of 257 would wrap to 1 in `u8`. Widen small counters but preserve counts beyond the `i32` range.
        let steps =
            if step_type.data_type().bit_width() < 32 { steps.convert_to(DataType::I32)? } else { steps.clone() };
        let remainder = Rem::rem(&steps, &steps.fill_like(update_period as i32)?)?;
        let update = remainder.compare(&remainder.fill_like(0i32)?, ComparisonDirection::Equal)?;

        let structure = new_parameters.parameter_structure();
        let parameters = new_parameters
            .into_named_parameters()
            .zip(self.into_named_parameters())
            .enumerate()
            .map(|(index, ((path, new), (actual, old)))| {
                validate_path("old_parameters", index, &path, &actual)?;
                validate_shape(format_args!("the new parameter at `{path}`"), &old, &new)?;
                Ok(update.select(&new, &old)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        Ok(Self::from_parameters(structure, parameters)?)
    }
}

impl<P: OptimizerValue, S: Parameterized<P>> Optimizable<P> for S {}

/// An objective returning either the value alone or the value and gradients together.
type Objective<'o, S, Output> = dyn Fn(&S) -> Result<Output, OptimizerError> + 'o;

/// Distinguishes caller or callback inputs from values stored in optimizer state.
#[derive(Copy, Clone)]
enum ValidationSource {
    /// A caller or objective supplied an invalid value.
    Input,

    /// An optimizer state does not match the parameters or the configured transformation.
    State,
}

impl ValidationSource {
    /// Reports a validation error according to where the invalid value came from.
    fn error(self, message: String) -> OptimizerError {
        match self {
            Self::Input => OptimizerError::InvalidConfiguration { message },
            Self::State => OptimizerError::StructureMismatch { message },
        }
    }
}

/// Operations on individual [`OptimizerValue`] leaves shared by optimizers and transformations.
trait OptimizerValueExtension: OptimizerValue {
    /// Converts this value to `data_type`. If the types already match, cloning avoids staging a redundant conversion.
    fn convert_to(&self, data_type: DataType) -> Result<Self, ProgramError> {
        if self.r#type().data_type() == data_type { Ok(self.clone()) } else { self.convert_element_type(data_type) }
    }

    /// Lists all axes in increasing order for reductions to a rank-0 array.
    fn all_axes(&self) -> Vec<usize> {
        (0..self.r#type().rank()).collect()
    }

    /// Tests each element in statistic precision so formats without an infinity can use the same strict comparison.
    fn finite_elements(&self) -> Result<Self, OptimizerError> {
        let value = self.convert_to(statistic_data_type(self.r#type().data_type()))?;
        Ok(value.abs()?.compare(&value.fill_like(f64::INFINITY)?, ComparisonDirection::LessThan)?)
    }

    /// Creates a rank-0 `i32` zero in the same domain, memory space and mesh as this value. Comparing this zero
    /// with itself also gives optimizers a way to create scalar Boolean flags without an extra trait bound.
    fn zero_count_like(&self) -> Result<Self, OptimizerError> {
        let r#type = self.r#type().scalar_like().map_err(ProgramError::from)?.with_data_type(DataType::I32);
        Ok(self.domain().fill(&r#type, 0i32)?)
    }

    /// Increments this rank-0 `i32` step count, saturating at `i32::MAX`. The selection uses array operations so
    /// that the increment can run inside compiled training steps.
    fn increment_count(&self) -> Result<Self, OptimizerError> {
        validate_count("count", self)?;

        // Signed integer additions wrap, so the wrapped sum at the maximum is computed but never selected.
        let maximum = self.fill_like(i32::MAX)?;
        let incremented = Add::add(self, &self.fill_like(1i32)?)?;
        Ok(self.compare(&maximum, ComparisonDirection::LessThan)?.select(&incremented, &maximum)?)
    }
}

impl<P: OptimizerValue> OptimizerValueExtension for P {}

/// Validates and adds one update, rounding the result as in [`Optimizable::apply_updates`].
fn apply_update<P: OptimizerValue>(path: &ParameterPath, parameter: &P, update: &P) -> Result<P, OptimizerError> {
    let data_type = promote_pair(path, ("parameter", parameter), ("update", update))?;
    add_update(parameter, update, data_type)
}

/// Rounds once to the parameter's storage type after adding in the common `data_type`.
fn add_update<P: OptimizerValue>(parameter: &P, update: &P, data_type: DataType) -> Result<P, OptimizerError> {
    let sum = Add::add(&parameter.convert_to(data_type)?, &update.convert_to(data_type)?)?;
    Ok(sum.convert_to(parameter.r#type().data_type())?)
}

/// Returns the default precision for statistics. A leaf of type `f64` uses `f64`. All other leaves use `f32`.
fn statistic_data_type(data_type: DataType) -> DataType {
    if data_type == DataType::F64 { DataType::F64 } else { DataType::F32 }
}

/// Chooses a common precision for statistics that combine contributions from several leaves.
fn statistic_type_for<P: OptimizerValue, S: Parameterized<P>>(parameters: &S) -> DataType {
    if parameters.parameters().any(|parameter| parameter.r#type().data_type() == DataType::F64) {
        DataType::F64
    } else {
        DataType::F32
    }
}

/// Keeps intermediate directions in statistic precision through the final scale or sign of a named optimizer.
/// An empty list lets the common single- and double-precision cases skip allocation and the return traversal.
fn promote_gradients<P: OptimizerValue, S: Parameterized<P>>(
    mut gradients: S,
) -> Result<(S, Vec<DataType>), OptimizerError> {
    if gradients
        .parameters()
        .all(|gradient| matches!(gradient.r#type().data_type(), DataType::F32 | DataType::F64))
    {
        return Ok((gradients, Vec::new()));
    }

    let mut original_types = Vec::with_capacity(gradients.parameter_count());
    for (path, gradient) in gradients.named_parameters_mut() {
        validate_real(format_args!("the gradient at `{path}`"), gradient, ValidationSource::Input)?;
        let data_type = gradient.r#type().data_type();
        let promoted = statistic_data_type(data_type);
        if data_type != promoted {
            *gradient = gradient.convert_element_type(promoted)?;
        }
        original_types.push(data_type);
    }
    Ok((gradients, original_types))
}

/// Rounds the final updates back to the gradient types recorded by [`promote_gradients`].
fn restore_precision<P: OptimizerValue, S: Parameterized<P>>(
    mut updates: S,
    data_types: &[DataType],
) -> Result<S, OptimizerError> {
    if !data_types.is_empty() {
        validate_leaf_count("updates", data_types.len(), updates.parameter_count())?;
        for (update, &data_type) in updates.parameters_mut().zip(data_types) {
            if update.r#type().data_type() != data_type {
                *update = update.convert_element_type(data_type)?;
            }
        }
    }
    Ok(updates)
}

/// Creates a rank-0 `i32` counter at zero using the domain, memory space and mesh of the first leaf. If `parameters`
/// has no leaves, the error names `optimizer`.
fn initial_count<P: OptimizerValue, S: Parameterized<P>>(optimizer: &str, parameters: &S) -> Result<P, OptimizerError> {
    let exemplar = parameters.parameters().next().ok_or_else(|| OptimizerError::StructureMismatch {
        message: format!("`{optimizer}` requires at least one parameter to create its step count"),
    })?;
    exemplar.zero_count_like()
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

/// Rejects restored counters that could broadcast into a statistic or change the step arithmetic.
fn validate_count<P: Typed<Type = ArrayType>>(name: &str, count: &P) -> Result<(), OptimizerError> {
    let r#type = count.r#type();
    if r#type.rank() != 0 || r#type.data_type() != DataType::I32 {
        return Err(OptimizerError::StructureMismatch {
            message: format!("expected `{name}` to be a rank-0 `i32` array but got `{type}`"),
        });
    }
    Ok(())
}

/// Rejects a non-scalar or non-Boolean predicate before it can broadcast into an array.
fn validate_flag<P: Typed<Type = ArrayType>>(
    name: &str,
    value: &P,
    source: ValidationSource,
) -> Result<(), OptimizerError> {
    let r#type = value.r#type();
    if r#type.rank() != 0 || r#type.data_type() != DataType::Boolean {
        return Err(source.error(format!("expected `{name}` to be a rank-0 Boolean array but got `{type}`")));
    }
    Ok(())
}

/// Requires a rank-0 floating-point value so a vector cannot silently broadcast across a parameter or statistic.
fn validate_scalar<P: Typed<Type = ArrayType>>(
    name: &str,
    value: &P,
    source: ValidationSource,
) -> Result<(), OptimizerError> {
    let r#type = value.r#type();
    if r#type.rank() != 0 || !supports_updates(r#type.data_type()) {
        return Err(
            source.error(format!("expected `{name}` to be a rank-0 signed floating-point array but got `{type}`"))
        );
    }
    Ok(())
}

/// Unsigned formats cannot represent a negative update. The exponent-only format also lacks zero.
fn supports_updates(data_type: DataType) -> bool {
    data_type.is_floating_point() && !matches!(data_type, DataType::F8E5M3FNU | DataType::F8E8M0FNU)
}

/// Requires real floating-point leaves so conversion to the statistic type cannot discard an imaginary component.
fn validate_real<P: Typed<Type = ArrayType>>(
    name: impl Display,
    value: &P,
    source: ValidationSource,
) -> Result<(), OptimizerError> {
    let r#type = value.r#type();
    if !supports_updates(r#type.data_type()) {
        return Err(source.error(format!("expected {name} to be a signed floating-point array but got `{type}`")));
    }
    Ok(())
}

/// Rejects shape mismatches before an elementwise operation can broadcast either leaf.
fn validate_shape<P: OptimizerValue>(name: impl Display, expected: &P, actual: &P) -> Result<(), OptimizerError> {
    let expected = expected.r#type();
    let actual = actual.r#type();
    if expected.shape() != actual.shape() {
        return Err(OptimizerError::StructureMismatch {
            message: format!("expected {name} to have shape `{}` but got `{}`", expected.shape(), actual.shape()),
        });
    }
    Ok(())
}

/// Checks a pair of leaves before combining them, naming both the input and the path in errors.
fn validate_pair<P: OptimizerValue>(
    path: &ParameterPath,
    expected: (&str, &P),
    actual: (&str, &P),
) -> Result<(), OptimizerError> {
    validate_shape(format_args!("the {} at `{path}`", actual.0), expected.1, actual.1)?;
    for (name, value) in [expected, actual] {
        validate_real(format_args!("the {name} at `{path}`"), value, ValidationSource::Input)?;
    }
    Ok(())
}

/// Checks two named leaves and finds a common type for arithmetic at their path.
fn promote_pair<P: OptimizerValue>(
    path: &ParameterPath,
    expected: (&str, &P),
    actual: (&str, &P),
) -> Result<DataType, OptimizerError> {
    validate_pair(path, expected, actual)?;
    DataType::promoted(&[expected.1.r#type().data_type(), actual.1.r#type().data_type()])
        .map_err(|error| OptimizerError::InvalidConfiguration { message: format!("{error} at `{path}`") })
}

/// Checks input paths, shapes and data types together. Stateful transformations reuse the paths to validate statistics,
/// whose shapes and data types may differ from those of the parameters.
fn validate_parameters<P: OptimizerValue, S: Parameterized<P>>(
    gradients: &S,
    parameters: &S,
) -> Result<Vec<ParameterPath>, OptimizerError> {
    let count = gradients.parameter_count();
    validate_leaf_count("parameters", count, parameters.parameter_count())?;

    let mut paths = Vec::with_capacity(count);
    for ((path, gradient), (actual, parameter)) in gradients.named_parameters().zip(parameters.named_parameters()) {
        validate_path("parameters", paths.len(), &path, &actual)?;
        validate_pair(&path, ("parameter", parameter), ("gradient", gradient))?;
        paths.push(path);
    }
    Ok(paths)
}

/// Validates a full-size statistic against the paths and shapes of the current parameters. Reduced statistics
/// and history buffers have their own shape contracts.
fn validate_statistics<P: OptimizerValue, S: Parameterized<P>>(
    name: &str,
    paths: &[ParameterPath],
    statistics: &S,
    parameters: &S,
) -> Result<(), OptimizerError> {
    validate_leaf_count(name, paths.len(), statistics.parameter_count())?;
    for (index, ((path, statistic), parameter)) in
        statistics.named_parameters().zip(parameters.parameters()).enumerate()
    {
        validate_path(name, index, &paths[index], &path)?;
        validate_shape(format_args!("`{name}` at `{path}`"), parameter, statistic)?;
        validate_statistic(name, &path, statistic)?;
    }
    Ok(())
}

/// Requires a signed floating-point statistic at `path`, regardless of its shape.
fn validate_statistic<P: OptimizerValue>(name: &str, path: &ParameterPath, value: &P) -> Result<(), OptimizerError> {
    validate_real(format_args!("`{name}` at `{path}`"), value, ValidationSource::State)
}

/// Checks that `value` visits exactly the paths in `expected_paths`, in order. Errors identify the input by `name`.
fn validate_structure<P: Parameter, S: Parameterized<P>>(
    name: &str,
    expected_paths: &[ParameterPath],
    value: &S,
) -> Result<(), OptimizerError> {
    validate_leaf_count(name, expected_paths.len(), value.parameter_count())?;
    for (index, (expected, actual)) in expected_paths.iter().zip(value.parameter_paths()).enumerate() {
        validate_path(name, index, expected, &actual)?;
    }
    Ok(())
}

/// Reports the position and both paths if a leaf of `name` occurs out of order or under a different path.
fn validate_path(
    name: &str,
    index: usize,
    expected: &ParameterPath,
    actual: &ParameterPath,
) -> Result<(), OptimizerError> {
    if expected != actual {
        return Err(OptimizerError::StructureMismatch {
            message: format!("expected leaf {index} of `{name}` to have the path `{expected}` but got `{actual}`"),
        });
    }
    Ok(())
}

/// Checks the leaf count before pairing leaves, since zipping iterators would silently drop any extra leaves.
fn validate_leaf_count(name: &str, expected: usize, actual: usize) -> Result<(), OptimizerError> {
    if expected != actual {
        return Err(OptimizerError::StructureMismatch {
            message: format!("expected the leaf count of `{name}` to be {expected} but got {actual}"),
        });
    }
    Ok(())
}

/// Returns the largest finite value in the single or double precision used for statistics.
fn maximum_finite(data_type: DataType) -> f64 {
    if data_type == DataType::F64 { f64::MAX } else { f32::MAX as f64 }
}

/// Checks a value stored in the public `f32` result while preserving the argument name and original value.
fn validate_finite_f32(name: &str, value: f64) -> Result<(), OptimizerError> {
    validate_finite(name, value)?;
    if !(value as f32).is_finite() {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("`{name}` must be finite in `f32` but got `{value}`"),
        });
    }
    Ok(())
}

/// Validates that hyperparameter `name` has a finite `value`.
fn validate_finite(name: &str, value: f64) -> Result<(), OptimizerError> {
    if !value.is_finite() {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("`{name}` must be finite but got `{value}`"),
        });
    }
    Ok(())
}

/// Validates that the hyperparameter `name` has a finite and non-negative `value`.
fn validate_non_negative(name: &str, value: f64) -> Result<(), OptimizerError> {
    if !value.is_finite() || value < 0.0 {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("`{name}` must be finite and non-negative but got `{value}`"),
        });
    }
    Ok(())
}

/// Validates that the hyperparameter `name` has a positive and finite `value`.
fn validate_positive(name: &str, value: f64) -> Result<(), OptimizerError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("`{name}` must be positive and finite but got `{value}`"),
        });
    }
    Ok(())
}

/// Checks that the decay rate `value` lies in `[0, 1)`. Errors identify the setting by `name`.
fn validate_decay_rate(name: &str, value: f64) -> Result<(), OptimizerError> {
    if !(0.0..1.0).contains(&value) {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("`{name}` must be in `[0, 1)` but got `{value}`"),
        });
    }
    Ok(())
}

/// Checks that the storage type chosen for the statistic named by `name` is a floating-point type.
fn validate_floating_point(name: &str, data_type: DataType) -> Result<(), OptimizerError> {
    if !supports_updates(data_type) {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("`{name}` must be a signed floating-point data type but got `{data_type}`"),
        });
    }
    Ok(())
}

/// Initializes each statistic to `value` with the path and shape of its parameter. An explicit `data_type` applies to
/// every leaf. With `None`, [`statistic_data_type`] chooses the storage type separately for each parameter.
fn filled_statistics<P: OptimizerValue, S: Parameterized<P>>(
    parameters: &S,
    value: f64,
    data_type: Option<DataType>,
) -> Result<S, OptimizerError> {
    let statistics = parameters
        .named_parameters()
        .map(|(path, parameter)| {
            validate_real(format_args!("the parameter at `{path}`"), parameter, ValidationSource::Input)?;
            let data_type = data_type.unwrap_or_else(|| statistic_data_type(parameter.r#type().data_type()));
            Ok(parameter.convert_to(data_type)?.fill_like(value)?)
        })
        .collect::<Result<Vec<_>, OptimizerError>>()?;
    Ok(S::from_parameters(parameters.parameter_structure(), statistics)?)
}

/// Updates a running mean with the sample that brings the total to `count`, a positive scalar of the same data type.
fn running_mean<P: OptimizerValue>(previous: &P, value: &P, count: &P) -> Result<P, OptimizerError> {
    // Subtract first to preserve small changes near the current mean. When finite inputs of opposite signs overflow
    // the difference, divide first. The count is then at least two because the initial mean is zero.
    let difference = Sub::sub(value, previous)?;
    let increment = difference
        .finite_elements()?
        .select(&Div::div(&difference, count)?, &Sub::sub(&Div::div(value, count)?, &Div::div(previous, count)?)?)?;
    Ok(Add::add(previous, &increment)?)
}

/// Returns the exponential moving average `(1 − decay) · value + decay · moment`. For a first moment, `value` is a
/// gradient. For a second moment, it is the squared gradient. Both inputs must have the same data type.
fn update_moment<P: OptimizerValue>(value: &P, moment: &P, decay: f64) -> Result<P, OptimizerError> {
    Ok(Add::add(&Mul::mul(&value.fill_like(1.0 - decay)?, value)?, &Mul::mul(&value.fill_like(decay)?, moment)?)?)
}

/// Returns the bias correction factor `1 − decayᵗ` for an exponential moving average. The rank-0 floating-point array
/// `step` holds the number of updates `t`. With zero decay, the factor is always one.
fn bias_correction<P: OptimizerValue>(step: &P, decay: f64) -> Result<P, OptimizerError> {
    // With zero decay, only the current sample contributes. Handle it separately to avoid `0 · ln(0)` when
    // `ScaleByStddev` asks for the previous step's correction on the first update.
    if decay == 0.0 {
        return Ok(step.fill_like(1f64)?);
    }

    // Take the logarithm before narrowing so that a decay close to one cannot round to one in `f32`. Using `exp_m1`
    // preserves small corrections that would otherwise be lost when subtracting from one.
    Ok(Neg::neg(&Mul::mul(step, &step.fill_like(decay.ln())?)?.exp_m1()?)?)
}

/// Returns `moment` divided by the rank-0 factor from [`bias_correction`], converting `correction` to the data type of
/// `moment` before division.
fn bias_corrected<P: OptimizerValue>(moment: &P, correction: &P) -> Result<P, OptimizerError> {
    Ok(Div::div(moment, &correction.convert_to(moment.r#type().data_type())?)?)
}

/// Returns the rank-0 inner product `Σᵢ ⟨leftᵢ, rightᵢ⟩` of corresponding real leaves of `left` and `right`. The leaves
/// must have matching shapes in the same order. Multiply and accumulate in `f64` if any leaf or `minimum_type`
/// requires it, and in `f32` otherwise. The error for an empty input identifies the product by `name`.
fn inner_product<P: OptimizerValue>(
    name: &str,
    left: &[P],
    right: &[P],
    minimum_type: DataType,
) -> Result<P, OptimizerError> {
    validate_leaf_count(name, left.len(), right.len())?;
    let statistic_type = if minimum_type == DataType::F64
        || left.iter().chain(right).any(|leaf| leaf.r#type().data_type() == DataType::F64)
    {
        DataType::F64
    } else {
        DataType::F32
    };

    let mut product: Option<P> = None;
    for (index, (left, right)) in left.iter().zip(right).enumerate() {
        validate_shape(format_args!("leaf {index} of the right input to `{name}`"), left, right)?;
        validate_real(format_args!("leaf {index} of the left input to `{name}`"), left, ValidationSource::Input)?;
        validate_real(format_args!("leaf {index} of the right input to `{name}`"), right, ValidationSource::Input)?;

        let left = left.convert_to(statistic_type)?;
        let leaf_product =
            Mul::mul(&left, &right.convert_to(statistic_type)?)?.reduce(&left.all_axes(), ReductionKind::Sum)?;
        product = Some(match product {
            None => leaf_product,
            Some(product) => Add::add(&product, &leaf_product)?,
        });
    }
    product.ok_or_else(|| OptimizerError::StructureMismatch { message: format!("`{name}` requires at least one leaf") })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fmt::{Debug, Formatter};

    use pretty_assertions::assert_eq;
    use ryft_core::{Array, Complex, FillLike, Reduce, bf16, differentiate_at, f8e3m4, f8e8m0fnu, f16, trace};

    use super::*;

    /// Malformed schedule for checking that a non-scalar multiplier cannot broadcast into the updates.
    #[derive(Copy, Clone, Debug)]
    pub(super) struct VectorSchedule;

    impl Schedule for VectorSchedule {
        fn value<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError> {
            Ok(count.convert_to(DataType::F32)?.reshape([1])?)
        }
    }

    /// Map key whose [`Debug`] representation gives distinct keys the same parameter path.
    #[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub(super) enum RedactedKey {
        /// The first key in [`BTreeMap`] order, displayed as `[private]`.
        First,

        /// A distinct key that produces the same parameter path as [`Self::First`].
        Second,
    }

    impl Debug for RedactedKey {
        fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
            write!(formatter, "[private]")
        }
    }

    /// Applies each gradient to the same vector of parameters and carries the optimizer state between steps.
    pub(super) fn vector_updates<O: Optimizer<Array>>(
        optimizer: &O,
        parameters: &[f32],
        gradients: &[&[f32]],
    ) -> Vec<Vec<f32>> {
        vector_updates_with_state(optimizer, parameters, gradients).0
    }

    /// Returns the updates and the state after the last step so tests can check the statistics behind each update.
    pub(super) fn vector_updates_with_state<O: Optimizer<Array>>(
        optimizer: &O,
        parameters: &[f32],
        gradients: &[&[f32]],
    ) -> (Vec<Vec<f32>>, O::State<Vec<Array>>) {
        let parameters = vec![Array::vector(parameters.to_vec()).unwrap()];
        let mut state = optimizer.initialize(&parameters).unwrap();
        let mut updates = Vec::new();

        for gradient in gradients {
            let gradients = vec![Array::vector(gradient.to_vec()).unwrap()];
            let (step_updates, next_state) =
                optimizer.update(gradients, state, &parameters, &UpdateArguments::new()).unwrap();
            updates.push(step_updates[0].elements::<f32>().unwrap());
            state = next_state;
        }
        (updates, state)
    }

    /// Returns the types of the state leaves before and after one update. The parameters are a single `f64` vector
    /// `[1, 2]` and the gradients are `[0.5, -0.25]` in `f32`. A compiled step must be able to accept the state it just
    /// returned.
    pub(super) fn state_data_types<O: Optimizer<Array>>(optimizer: &O) -> (Vec<DataType>, Vec<DataType>) {
        let parameters = vec![Array::vector(vec![1.0f64, 2.0]).unwrap()];
        let gradients = vec![Array::vector(vec![0.5f32, -0.25]).unwrap()];
        let state = optimizer.initialize(&parameters).unwrap();
        let initial = state.parameters().map(|leaf| leaf.r#type().data_type()).collect();
        let (_, state) = optimizer.update(gradients, state, &parameters, &UpdateArguments::new()).unwrap();
        (initial, state.parameters().map(|leaf| leaf.r#type().data_type()).collect())
    }

    /// Returns the initial state paths for a model with a scalar `bias` and a vector `weights` of length 2. Each
    /// statistic should retain the path of its parameter within the state.
    pub(super) fn state_paths<O: Optimizer<Array>>(optimizer: &O) -> Vec<String> {
        let parameters = BTreeMap::from([
            ("bias", Array::scalar(1.0f32).unwrap()),
            ("weights", Array::vector(vec![2.0f32, 3.0]).unwrap()),
        ]);
        optimizer
            .initialize(&parameters)
            .unwrap()
            .named_parameters()
            .map(|(path, _)| path.to_string())
            .collect()
    }

    /// Stateless transformation for testing how combinators and wrappers forward [`UpdateArguments`]. Each rank-0
    /// update adds the corresponding original gradient, the supplied objective value, and the objective evaluated at
    /// the parameters.
    pub(super) struct ArgumentProbe;

    impl<P: OptimizerValue> Optimizer<P> for ArgumentProbe {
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
            let value = arguments.validate_value("ArgumentProbe")?;
            let argument_gradients = arguments.validate_gradients("ArgumentProbe")?;
            let objective = arguments.validate_objective("ArgumentProbe")?(parameters)?;
            let offset = Add::add(value, &objective)?;
            let structure = gradients.parameter_structure();

            let updates = argument_gradients
                .parameters()
                .map(|gradient| Ok(Add::add(gradient, &offset)?))
                .collect::<Result<Vec<_>, OptimizerError>>()?;
            Ok((S::from_parameters(structure, updates)?, state))
        }
    }

    /// Initial values for [`parity_parameters`], with the three elements of `bias` followed by the six elements of the
    /// 2 × 3 matrix `weights` in row-major order.
    pub(super) const PARITY_PARAMETERS: [f32; 9] = [0.5, -1.0, 2.0, 1.0, -0.5, 0.25, -2.0, 1.5, 0.75];

    /// Gradients for four successive steps in the leaf order of [`PARITY_PARAMETERS`]. Most elements change sign
    /// between steps.
    pub(super) const PARITY_GRADIENTS: [[f32; 9]; 4] = [
        [0.1, -0.2, 0.3, 0.4, -0.1, 0.2, -0.3, 0.5, -0.6],
        [-0.05, 0.25, 0.1, 0.2, 0.3, -0.4, 0.1, -0.2, 0.35],
        [0.3, -0.1, -0.2, -0.15, 0.05, 0.45, 0.25, 0.4, -0.1],
        [0.2, 0.15, -0.35, 0.1, -0.3, 0.05, -0.45, 0.2, 0.3],
    ];

    /// Curvatures `c` of the objective `f(x) = Σᵢ ½ · cᵢ · (xᵢ − 1)²` used by [`parity_quadratic`], in the leaf order
    /// of [`PARITY_PARAMETERS`].
    pub(super) const PARITY_CURVATURES: [f32; 9] = [1.0, 2.0, 3.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0];

    /// Parameters for the reference tests. The map visits the vector `bias` before the matrix `weights`, matching the
    /// order of the reference values.
    pub(super) type ParityParameters = BTreeMap<&'static str, Array>;

    /// Builds the two leaves from nine elements in the order of [`PARITY_PARAMETERS`].
    pub(super) fn parity_parameters(elements: &[f32]) -> ParityParameters {
        assert_eq!(elements.len(), 9);
        BTreeMap::from([
            ("bias", Array::vector(elements[..3].to_vec()).unwrap()),
            ("weights", Array::matrix(2, 3, elements[3..].to_vec()).unwrap()),
        ])
    }

    /// Flattens `parameters` into `f32` elements in the order of [`PARITY_PARAMETERS`].
    pub(super) fn parity_elements(parameters: &ParityParameters) -> Vec<f32> {
        parameters.values().flat_map(|leaf| leaf.elements::<f32>().unwrap()).collect()
    }

    /// Returns the updates for [`PARITY_GRADIENTS`] starting from [`PARITY_PARAMETERS`]. Each step applies its updates
    /// with [`Optimizable::apply_updates`] so weight decay and other rules see the updated parameter values.
    pub(super) fn parity_updates<O: Optimizer<Array>>(optimizer: &O) -> Vec<Vec<f32>> {
        repeated_parity_updates(optimizer, PARITY_GRADIENTS.len())
    }

    /// Repeats the reference gradients for `steps` steps to exercise transitions such as RAdam's rectification.
    pub(super) fn repeated_parity_updates<O: Optimizer<Array>>(optimizer: &O, steps: usize) -> Vec<Vec<f32>> {
        let mut parameters = parity_parameters(&PARITY_PARAMETERS);
        let mut state = optimizer.initialize(&parameters).unwrap();
        let mut updates = Vec::new();
        for gradients in PARITY_GRADIENTS.iter().cycle().take(steps) {
            let (step_updates, next_state) =
                optimizer.update(parity_parameters(gradients), state, &parameters, &UpdateArguments::new()).unwrap();
            updates.push(parity_elements(&step_updates));
            parameters = parameters.apply_updates(step_updates).unwrap();
            state = next_state;
        }
        updates
    }

    /// Returns the value and gradients of the quadratic objective `f(x) = Σᵢ ½ · cᵢ · (xᵢ − 1)²` at `parameters`, with
    /// curvatures `c` from [`PARITY_CURVATURES`].
    pub(super) fn parity_quadratic(parameters: &ParityParameters) -> Result<(Array, ParityParameters), OptimizerError> {
        let curvatures = parity_parameters(&PARITY_CURVATURES);
        let mut value = Array::scalar(0.0f32)?;
        let mut gradients = Vec::new();
        for (leaf, curvature) in parameters.values().zip(curvatures.values()) {
            let residuals = Sub::sub(leaf, &leaf.fill_like(1.0f32)?)?;
            let leaf_gradients = Mul::mul(curvature, &residuals)?;
            let leaf_value = Mul::mul(&leaf_gradients, &residuals)?.reduce(&leaf.all_axes(), ReductionKind::Sum)?;
            value = Add::add(&value, &Mul::mul(&leaf_value, &Array::scalar(0.5f32)?)?)?;
            gradients.push(leaf_gradients);
        }
        Ok((value, ParityParameters::from_parameters(parameters.parameter_structure(), gradients)?))
    }

    /// Runs `optimizer` for `steps` steps on [`parity_quadratic`] starting from [`PARITY_PARAMETERS`]. Each step
    /// supplies the current value and gradients and both trial functions in [`UpdateArguments`]. We record the signed
    /// updates before [`Optimizable::apply_updates`] moves the parameters to the next point.
    pub(super) fn parity_quadratic_updates<O: Optimizer<Array>>(optimizer: &O, steps: usize) -> Vec<Vec<f32>> {
        let mut parameters = parity_parameters(&PARITY_PARAMETERS);
        let mut state = optimizer.initialize(&parameters).unwrap();
        let mut updates = Vec::new();

        for _ in 0..steps {
            let (value, gradients) = parity_quadratic(&parameters).unwrap();
            let arguments = UpdateArguments::new()
                .with_value(&value)
                .with_gradients(&gradients)
                .with_objective(&|parameters| Ok(parity_quadratic(parameters)?.0))
                .with_value_and_gradient_function(&parity_quadratic);

            let (step_updates, next_state) =
                optimizer.update(gradients.clone(), state, &parameters, &arguments).unwrap();
            updates.push(parity_elements(&step_updates));
            parameters = parameters.apply_updates(step_updates).unwrap();
            state = next_state;
        }
        updates
    }

    /// Relative tolerance for rounding differences that accumulate when two implementations group `f32` operations
    /// differently.
    pub(super) const PARITY_RELATIVE_TOLERANCE: f32 = 1e-5;

    /// Absolute tolerance for reference values near zero.
    pub(super) const PARITY_ABSOLUTE_TOLERANCE: f32 = 1e-6;

    /// Compares the rows of `actual` and `expected` with [`assert_parity_with_tolerance`] using
    /// [`PARITY_RELATIVE_TOLERANCE`].
    #[track_caller]
    pub(super) fn assert_parity<A: AsRef<[f32]>, E: AsRef<[f32]>>(actual: &[A], expected: &[E]) {
        assert_parity_with_tolerance(actual, expected, PARITY_RELATIVE_TOLERANCE);
    }

    /// Checks that `actual` and `expected` have the same shape and corresponding elements differ by at most
    /// `relative_tolerance · |expected| + PARITY_ABSOLUTE_TOLERANCE`. Infinities must match in sign, and NaNs match
    /// only other NaNs.
    #[track_caller]
    pub(super) fn assert_parity_with_tolerance<A: AsRef<[f32]>, E: AsRef<[f32]>>(
        actual: &[A],
        expected: &[E],
        relative_tolerance: f32,
    ) {
        assert_eq!(actual.len(), expected.len(), "expected {} rows but got {}", expected.len(), actual.len());
        for (row, (actual_row, expected_row)) in actual.iter().zip(expected).enumerate() {
            let (actual_row, expected_row) = (actual_row.as_ref(), expected_row.as_ref());
            assert_eq!(actual_row.len(), expected_row.len(), "row {row} has a different length");
            for (column, (&actual, &expected)) in actual_row.iter().zip(expected_row).enumerate() {
                let matches = if expected.is_finite() {
                    (actual - expected).abs() <= relative_tolerance * expected.abs() + PARITY_ABSOLUTE_TOLERANCE
                } else {
                    (expected.is_nan() && actual.is_nan()) || actual == expected
                };
                assert!(
                    matches,
                    "element {column} of row {row} differs from the reference\n  actual:   {actual_row:?}\n  expected: \
                     {expected_row:?}",
                );
            }
        }
    }

    #[test]
    fn test_optimizer_error_from() {
        // Tracing an objective must preserve the original error in both directions.
        let optimizer = OptimizerError::StructureMismatch { message: "missing gradient".into() };
        assert_eq!(OptimizerError::from(ProgramError::from(optimizer.clone())), optimizer);

        let program = ProgramError::InvalidArgument { message: "invalid shape".into() };
        assert_eq!(ProgramError::from(OptimizerError::from(program.clone())), program);
    }

    #[test]
    fn test_update_arguments_new() {
        let arguments = UpdateArguments::<Array, Vec<Array>>::new();
        assert!(arguments.value().is_none());
        assert!(arguments.gradients().is_none());
        assert!(arguments.objective().is_none());
        assert!(arguments.value_and_gradient_function().is_none());
        assert!(UpdateArguments::<Array, Vec<Array>>::default().value().is_none());
    }

    #[test]
    fn test_update_arguments_with_value() {
        let value = Array::scalar(2.5f32).unwrap();
        let arguments = UpdateArguments::<Array, Vec<Array>>::new().with_value(&value);
        assert_eq!(arguments.value(), Some(&value));
    }

    #[test]
    fn test_update_arguments_with_gradients() {
        let gradients = vec![Array::scalar(1.5f32).unwrap()];
        let arguments = UpdateArguments::<Array, Vec<Array>>::new().with_gradients(&gradients);
        assert_eq!(arguments.gradients(), Some(&gradients));
        assert_eq!(arguments.validate_gradients("Probe"), Ok(&gradients));
    }

    #[test]
    fn test_update_arguments_with_objective() {
        let arguments =
            UpdateArguments::<Array, Vec<Array>>::new().with_objective(&|parameters| Ok(parameters[0].clone()));
        let parameters = vec![Array::scalar(3.0f32).unwrap()];
        assert_eq!(arguments.objective().unwrap()(&parameters), Ok(Array::scalar(3.0f32).unwrap()));
        assert_eq!(arguments.validate_objective("Probe").unwrap()(&parameters), Ok(Array::scalar(3.0f32).unwrap()));
    }

    #[test]
    fn test_update_arguments_with_value_and_gradient_function() {
        let arguments = UpdateArguments::<Array, Vec<Array>>::new()
            .with_value_and_gradient_function(&|parameters| Ok((parameters[0].clone(), parameters.clone())));
        let parameters = vec![Array::scalar(3.0f32).unwrap()];
        let expected = (parameters[0].clone(), parameters.clone());
        assert_eq!(arguments.value_and_gradient_function().unwrap()(&parameters), Ok(expected.clone()));
        assert_eq!(arguments.validate_value_and_gradient_function("Probe").unwrap()(&parameters), Ok(expected));
    }

    #[test]
    fn test_update_arguments_with_objective_and_inputs() {
        // A custom optimizer evaluates the objective outside a line search. The extra input must still receive
        // its derivative through the nested trace.
        let inputs = (Array::scalar(3f32).unwrap(), Array::scalar(2f32).unwrap());
        let (_, program) = trace(
            |inputs| {
                Ok(differentiate_at(inputs).value_and_gradient(|(point, scale)| {
                    let zero = point.fill_like(0f32)?;
                    let arguments = UpdateArguments::new()
                        .with_value(&zero)
                        .with_gradients(&zero)
                        .with_objective_and_inputs(&scale, &|x, scale| Ok(Mul::mul(x, scale)?));
                    Ok(ArgumentProbe.update(zero.clone(), (), &point, &arguments).map_err(ProgramError::from)?.0)
                })?)
            },
            inputs.clone(),
        )
        .unwrap();
        let (value, derivatives) = program.interpret(inputs.clone()).unwrap();
        assert_eq!(value, Array::scalar(6f32).unwrap());
        assert_eq!(derivatives, (inputs.1, inputs.0));
    }

    #[test]
    fn test_update_arguments_with_value_and_gradient_inputs() {
        let point = Array::scalar(3f32).unwrap();
        let target = Array::scalar(2f32).unwrap();
        let arguments = UpdateArguments::new()
            .with_value(&point)
            .with_gradients(&point)
            .with_value_and_gradient_inputs(&target, &|x, target| {
                let difference = Sub::sub(x, target)?;
                Ok((Mul::mul(&difference, &difference)?, Add::add(&difference, &difference)?))
            });
        let objective = arguments.validate_value_and_gradient_function("Probe").unwrap();
        assert_eq!(objective(&point), Ok((Array::scalar(1f32).unwrap(), target.clone())));
    }

    #[test]
    fn test_update_arguments_validate_value() {
        let arguments = UpdateArguments::<Array, Vec<Array>>::new();
        assert!(matches!(
            arguments.validate_value("Probe"),
            Err(OptimizerError::MissingArgument { message })
                if message == "`Probe` requires the `value` update argument, which was not provided",
        ));

        let value = Array::scalar(2.5f32).unwrap();
        let arguments = arguments.with_value(&value);
        assert_eq!(arguments.validate_value("Probe"), Ok(&value));

        let vector = Array::vector(vec![1f32, 2.0]).unwrap();
        assert!(matches!(
            arguments.with_value(&vector).validate_value("Probe"),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected `value` to be a rank-0 signed floating-point array but got `f32[2]`",
        ));
    }

    #[test]
    fn test_update_arguments_validate_gradients() {
        let arguments = UpdateArguments::<Array, Vec<Array>>::new();
        assert!(matches!(
            arguments.validate_gradients("Probe"),
            Err(OptimizerError::MissingArgument { message })
                if message == "`Probe` requires the `gradients` update argument, which was not provided",
        ));
    }

    #[test]
    fn test_update_arguments_validate_objective() {
        let arguments = UpdateArguments::<Array, Vec<Array>>::new();
        assert!(matches!(
            arguments.validate_objective("Probe"),
            Err(OptimizerError::MissingArgument { message })
                if message == "`Probe` requires the `objective` update argument, which was not provided",
        ));
    }

    #[test]
    fn test_update_arguments_validate_value_and_gradient_function() {
        let arguments = UpdateArguments::<Array, Vec<Array>>::new();
        assert!(matches!(
            arguments.validate_value_and_gradient_function("Probe"),
            Err(OptimizerError::MissingArgument { message })
                if message == "`Probe` requires the `value_and_gradient_function` update argument, \
                               which was not provided",
        ));
    }

    #[test]
    fn test_optimizable_apply_updates() {
        // The sums are returned in the data types of the parameters.
        let parameters = (Array::vector(vec![1.0f32, 2.0]).unwrap(), Array::scalar(bf16::from_f32(1.5)).unwrap());
        let updates = (Array::vector(vec![0.5f32, -0.25]).unwrap(), Array::scalar(0.25f32).unwrap());
        assert_eq!(
            parameters.apply_updates(updates),
            Ok((Array::vector(vec![1.5f32, 1.75]).unwrap(), Array::scalar(bf16::from_f32(1.75)).unwrap())),
        );

        // A `bf16` parameter and an `f32` update are added in `f32` and rounded once. Rounding the update `2⁻⁸ + 2⁻²⁰`
        // to `bf16` first gives `2⁻⁸`, whose sum with `1` is a tie that rounds to `1`, while the `f32` sum rounds up.
        let parameters = vec![Array::scalar(bf16::from_f32(1.0)).unwrap()];
        let updates = vec![Array::scalar(2.0f32.powi(-8) + 2.0f32.powi(-20)).unwrap()];
        assert_eq!(parameters.apply_updates(updates), Ok(vec![Array::scalar(bf16::from_f32(1.0078125)).unwrap()]));

        // Neither low-precision type can represent the other operand exactly, but their sum fits in both.
        let parameter = Array::scalar(f16::from_f32(-65504.0)).unwrap();
        let update = Array::scalar(bf16::from_f32(65536.0)).unwrap();
        assert_eq!(parameter.apply_updates(update), Ok(Array::scalar(f16::from_f32(32.0)).unwrap()));
    }

    #[test]
    fn test_optimizable_apply_updates_invalid_leaves() {
        assert!(matches!(
            Array::scalar(1f32).unwrap().apply_updates(Array::scalar(1i32).unwrap()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected the update at `$` to be a signed floating-point array but got `i32[]`",
        ));

        let unsigned = Array::scalar(f8e8m0fnu::from_bits(127)).unwrap();
        assert!(matches!(
            unsigned.clone().apply_updates(unsigned),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected the parameter at `$` to be a signed floating-point array but got `f8e8m0fnu[]`",
        ));

        let parameter = vec![Array::scalar(f8e3m4::from_bits(0)).unwrap()];
        assert!(matches!(
            parameter.apply_updates(vec![Array::scalar(1f32).unwrap()]),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "cannot promote types `f8e3m4` and `f32` to a common type at `$[0]`",
        ));

        // Matching paths alone must not permit broadcasting.
        assert!(matches!(
            Array::scalar(1f32).unwrap().apply_updates(Array::vector(vec![1f32, 2.0]).unwrap()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the update at `$` to have shape `[]` but got `[2]`",
        ));

        // Structures with different numbers of leaves or different leaf paths are rejected.
        assert!(matches!(
            vec![Array::scalar(1.0f32).unwrap()].apply_updates(Vec::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the leaf count of `updates` to be 1 but got 0",
        ));

        assert!(matches!(
            BTreeMap::from([("a", Array::scalar(1.0f32).unwrap())])
                .apply_updates(BTreeMap::from([("b", Array::scalar(1.0f32).unwrap())])),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected leaf 0 of `updates` to have the path `$[\"a\"]` but got `$[\"b\"]`",
        ));
    }

    #[test]
    fn test_optimizable_incremental_update() {
        // With `α = 0.25`, the average moves from 0 to `0.25 · 4 + 0.75 · 0 = 1`, then to `0.25 · 4 + 0.75 · 1 = 1.75`.
        // The `bf16` leaf keeps its data type throughout.
        let new = (Array::vector(vec![4.0f32, 8.0]).unwrap(), Array::scalar(bf16::from_f32(4.0)).unwrap());
        let old = (Array::vector(vec![0.0f32, 0.0]).unwrap(), Array::scalar(bf16::from_f32(0.0)).unwrap());
        let average = old.incremental_update(&new, 0.25).unwrap();
        assert_eq!(average, (Array::vector(vec![1.0f32, 2.0]).unwrap(), Array::scalar(bf16::from_f32(1.0)).unwrap()));
        let average = average.incremental_update(&new, 0.25).unwrap();
        assert_eq!(average, (Array::vector(vec![1.75f32, 3.5]).unwrap(), Array::scalar(bf16::from_f32(1.75)).unwrap()));

        assert!(matches!(
            Vec::new().incremental_update(&vec![Array::scalar(1.0f32).unwrap()], 0.5),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the leaf count of `old_parameters` to be 1 but got 0",
        ));
        assert!(matches!(
            vec![Array::scalar(0f32).unwrap()].incremental_update(&vec![Array::vector(vec![1f32]).unwrap()], 0.5),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the new parameter at `$[0]` to have shape `[]` but got `[1]`",
        ));
        assert!(matches!(
            Vec::new().incremental_update(&Vec::<Array>::new(), f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`step_size` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_optimizable_periodic_update() {
        // Step 0 counts as a multiple of 2, so the first call already replaces the parameters.
        let new = vec![Array::scalar(1.0f32).unwrap()];
        let old = vec![Array::scalar(0.0f32).unwrap()];
        assert_eq!(old.clone().periodic_update(new.clone(), &Array::scalar(0i32).unwrap(), 2), Ok(new.clone()));
        assert_eq!(old.clone().periodic_update(new.clone(), &Array::scalar(1i32).unwrap(), 2), Ok(old.clone()));
        assert_eq!(old.clone().periodic_update(new.clone(), &Array::scalar(2i32).unwrap(), 2), Ok(new.clone()));

        // The period must not wrap to 1 in the data type of the counter.
        let steps = Array::scalar(1u8).unwrap();
        assert_eq!(old.clone().periodic_update(new.clone(), &steps, 257), Ok(old.clone()));

        // A count one past the `u32` range is not divisible by three.
        let steps = Array::scalar(1i64 << 32).unwrap();
        assert_eq!(old.clone().periodic_update(new.clone(), &steps, 3), Ok(old.clone()));

        let steps = Array::vector(vec![0i32, 1]).unwrap();
        assert!(matches!(
            old.clone().periodic_update(new.clone(), &steps, 3),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected `steps` to be a rank-0 integer array but got `i32[2]`",
        ));
        assert!(matches!(
            old.clone().periodic_update(vec![Array::vector(vec![1f32]).unwrap()], &Array::scalar(0i32).unwrap(), 2),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the new parameter at `$[0]` to have shape `[]` but got `[1]`",
        ));
        assert!(matches!(
            old.periodic_update(new, &Array::scalar(0i32).unwrap(), 0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`update_period` must be in `[1, 2147483647]` but got `0`",
        ));
    }

    #[test]
    fn test_optimizer_value_extension_increment_count() {
        assert_eq!(Array::scalar(0i32).unwrap().increment_count(), Ok(Array::scalar(1i32).unwrap()));
        assert_eq!(Array::scalar(i32::MAX - 1).unwrap().increment_count(), Ok(Array::scalar(i32::MAX).unwrap()));

        assert!(matches!(
            Array::vector(vec![0i32]).unwrap().increment_count(),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `count` to be a rank-0 `i32` array but got `i32[1]`",
        ));

        // Counts saturate at `i32::MAX` instead of wrapping to `i32::MIN`.
        assert_eq!(Array::scalar(i32::MAX).unwrap().increment_count(), Ok(Array::scalar(i32::MAX).unwrap()));
    }

    #[test]
    fn test_promote_gradients_invalid_type() {
        let gradients = (Array::scalar(1f32).unwrap(), Array::scalar(Complex::new(1f32, 2.0)).unwrap());
        assert!(matches!(
            promote_gradients(gradients),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected the gradient at `$.1` to be a signed floating-point array but got `c64[]`",
        ));
    }

    #[test]
    fn test_initial_count() {
        let parameters = (Array::vector(vec![1.0f64, 2.0]).unwrap(), Array::scalar(3.0f32).unwrap());
        assert_eq!(initial_count("Probe", &parameters), Ok(Array::scalar(0i32).unwrap()));
        assert!(matches!(
            initial_count("Probe", &Vec::<Array>::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "`Probe` requires at least one parameter to create its step count",
        ));
    }

    #[test]
    fn test_validate_parameters() {
        let parameters = (Array::scalar(1f32).unwrap(), Array::scalar(2f32).unwrap());
        let gradients = (Array::scalar(1f32).unwrap(), Array::vector(vec![1f32]).unwrap());
        assert!(matches!(
            validate_parameters(&gradients, &parameters),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the gradient at `$.1` to have shape `[]` but got `[1]`",
        ));

        let complex = Array::scalar(Complex::new(2.0f32, 3.0)).unwrap();
        assert!(matches!(
            validate_parameters(&complex, &parameters.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected the gradient at `$` to be a signed floating-point array but got `c64[]`",
        ));
    }

    #[test]
    fn test_validate_statistics() {
        let parameters = Array::scalar(1f32).unwrap();
        let paths = parameters.parameter_paths().collect::<Vec<_>>();
        let moments = Array::scalar(1i32).unwrap();
        assert!(matches!(
            validate_statistics("moments", &paths, &moments, &parameters),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `moments` at `$` to be a signed floating-point array but got `i32[]`",
        ));
    }

    #[test]
    fn test_validate_structure() {
        let expected = vec![Array::scalar(1.0f32).unwrap(), Array::scalar(2.0f32).unwrap()];
        let paths = expected.parameter_paths().collect::<Vec<_>>();
        assert_eq!(validate_structure("gradients", &paths, &expected), Ok(()));
        assert!(matches!(
            validate_structure("gradients", &paths, &vec![Array::scalar(1.0f32).unwrap()]),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the leaf count of `gradients` to be 2 but got 1",
        ));
    }

    #[test]
    fn test_bias_correction() {
        let first = Array::scalar(1f32).unwrap();
        assert_eq!(bias_correction(&first, 0.0), Ok(first.clone()));

        // The decay itself rounds to one in `f32`, but the first correction remains representable.
        let decay = 0.99999999;
        let correction = bias_correction(&first, decay).unwrap();
        assert_eq!(correction, Array::scalar((1.0 - decay) as f32).unwrap());
        let moment = Array::scalar(1.0 - decay).unwrap();
        let estimate = bias_corrected(&moment, &correction).unwrap();
        assert!((estimate.elements::<f64>().unwrap()[0] - 1.0).abs() < f32::EPSILON as f64);
    }

    #[test]
    fn test_inner_product() {
        // The final `f64` leaf determines the precision of the whole reduction. Adding the first two products in `f32`
        // would lose 1 before cancellation.
        let large = Array::scalar(16_777_216f32).unwrap();
        let one = Array::scalar(1f32).unwrap();
        let left = [large, one.clone(), Array::scalar(-16_777_216f64).unwrap()];
        let right = [one.clone(), one.clone(), one];
        assert_eq!(inner_product("gradients", &left, &right, DataType::F32), Ok(Array::scalar(1f64).unwrap()));

        assert!(matches!(
            inner_product::<Array>("gradients", &[], &[], DataType::F32),
            Err(OptimizerError::StructureMismatch { message }) if message == "`gradients` requires at least one leaf",
        ));
    }
}
