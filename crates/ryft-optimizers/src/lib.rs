#![doc(
    html_logo_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-optimizers.svg",
    html_favicon_url = "https://raw.githubusercontent.com/eaplatanios/ryft/main/assets/logos/ryft-optimizers.svg"
)]

//! Composable gradient-based optimizers for [`Parameterized`] structures.
//!
//! [`Optimizer::initialize`] creates the state for a set of parameters. [`Optimizer::update`] takes gradients, the
//! current state, and the parameters and returns updates and the next state. The caller adds the updates to the
//! parameters with [`apply_updates`] and passes the new state to the next step.
//!
//! Both the updates and the state are parameter structures with array leaves. The same optimizer can work with host
//! [`Array`](ryft_core::Array)s, differentiation and staging tracers, or values inside a compiled training step. The
//! state crosses the compiled function boundary like any other input or output.
//!
//! # State
//!
//! Each optimizer defines a state type for the structure of its parameters. Per-leaf statistics such as the moments of
//! [`ScaleByAdam`] mirror that structure. For example, the first moment of `$.weights` has the path
//! `$.first_moments.weights`. These names keep checkpoints readable even when fields change order. A mismatch between
//! the leaf paths of gradients and stored statistics gives [`OptimizerError::StructureMismatch`].
//!
//! Optimizers that create a step count use the first parameter leaf to determine its domain and placement. Initializing
//! such an optimizer without any leaves returns [`OptimizerError::StructureMismatch`]. The same requirement applies to
//! each subset selected by [`Masked`] or [`Partition`].
//!
//! # Building Optimizers
//!
//! Start with a named optimizer such as [`Sgd`], [`AdamW`], or [`Lbfgs`] in [`optimizers`]. To define a new update
//! rule, combine the building blocks in [`transformations`] with [`Chain`]. For example, clip the gradients with
//! [`ClipByGlobalNorm`], rescale them with [`ScaleByAdam`], and apply a learning rate with
//! [`ScaleBySchedule::learning_rate`]. The [`schedules`] module provides functions of the step count that implement
//! [`Schedule`]. Use [`JoinedSchedule`] to switch schedules at a given step.
//!
//! The [`combinators`] module also lets you choose which parameters an optimizer updates by path. The [`wrappers`]
//! module changes when or how an optimizer runs. For example, [`MultiSteps`] accumulates gradients across several
//! calls, [`ApplyIfFinite`] can skip updates with non-finite gradients, and [`InjectLearningRate`] stores the learning
//! rate in the state.
//!
//! Some transformations need additional inputs. For example, [`ScaleByZoomLinesearch`] needs the objective value and
//! gradients at the current parameters and a function to evaluate both at trial parameters. [`UpdateArguments`] carries
//! these inputs through the chain. Combinators that select a subset of the leaves adapt the arguments to that subset.
//!
//! # Numerics
//!
//! Use real floating-point parameters and gradients with matching leaf shapes. Per-leaf moments and norms use `f32`
//! arithmetic for gradients of type `f32` or narrower (e.g., `bf16`) and `f64` for `f64` gradients.
//! [`ClipByGlobalNorm`] accumulates its global norm in `f64` if any gradient leaf is `f64`. Most transformations return
//! updates in the data types of the gradients. [`KeepParametersNonnegative`] and [`Lookahead`] can return wider updates
//! so that applying them preserves the constraint or synchronizes the parameters.
//!
//! Initialization determines the storage type of each statistic from the parameters and any explicit storage settings.
//! Each update preserves those types so that a compiled step can take the previous state as input. Step counts are
//! rank-0 `i32` arrays that saturate at `i32::MAX`.
//!
//! # Example
//!
//! The following example minimizes the sum of `(x - 3)²` over the elements `x` of a vector with [`AdamW`], without
//! weight decay.
//!
//! ```rust
//! use ryft_core::{Array, FillLike, Mul, Reduce, ReductionKind, Sub, differentiate_at};
//! use ryft_optimizers::{AdamW, Optimizer, UpdateArguments, apply_updates};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let optimizer = AdamW::new(0.1).with_weight_decay(0.0)?;
//! let mut parameters = Array::vector(vec![0.0f32, 1.0])?;
//! let mut state = optimizer.initialize(&parameters)?;
//!
//! for _ in 0..200 {
//!     let (_, gradients) = differentiate_at(parameters.clone()).value_and_gradient(|parameters| {
//!         let residuals = Sub::sub(&parameters, &parameters.fill_like(3.0f32)?)?;
//!         Mul::mul(&residuals, &residuals)?.reduce(&[0], ReductionKind::Sum)
//!     })?;
//!
//!     let (updates, next_state) = optimizer.update(gradients, state, &parameters, &UpdateArguments::new())?;
//!     parameters = apply_updates(parameters, updates)?;
//!     state = next_state;
//! }
//!
//! assert!(parameters.elements::<f32>()?.iter().all(|parameter| (parameter - 3.0).abs() < 0.1));
//! # Ok(())
//! # }
//! ```

pub mod combinators;
mod macros;
pub mod optimizers;
pub mod schedules;
pub mod transformations;
pub mod wrappers;

pub use combinators::{
    Chain, Freeze, LeafPath, Masked, MaskedState, Partition, PartitionState, SelectedLeaves, SelectiveTransform,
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
    AdaptiveGradientClip, AddDecayedWeights, AddNoise, AddNoiseState, BacktrackingLinesearchInfo, Centralize, Clip,
    ClipByBlockRms, ClipByGlobalNorm, Ema, EmaState, InitialGuessStrategy, KeepParametersNonnegative, LionMode,
    MuonDimensionNumbers, MuonPreconditioning, NewtonSchulzCoefficients, NormalizeByUpdateNorm, PolyakVariant,
    ReduceOnPlateau, ReduceOnPlateauState, Scale, ScaleByAdadelta, ScaleByAdadeltaState, ScaleByAdam, ScaleByAdamState,
    ScaleByAdamax, ScaleByAdan, ScaleByAdanState, ScaleByAmsgrad, ScaleByAmsgradState, ScaleByBacktrackingLinesearch,
    ScaleByBacktrackingLinesearchState, ScaleByBelief, ScaleByBeliefState, ScaleByDimuon, ScaleByDimuonState,
    ScaleByFactoredRms, ScaleByFactoredRmsState, ScaleByLbfgs, ScaleByLbfgsState, ScaleByLion, ScaleByLionState,
    ScaleByMuon, ScaleByMuonState, ScaleByNovoGrad, ScaleByNovoGradState, ScaleByOptimisticGradient,
    ScaleByOptimisticGradientState, ScaleByParameterBlockNorm, ScaleByParameterBlockRms, ScaleByPolyak, ScaleByRadam,
    ScaleByRms, ScaleByRmsState, ScaleByRprop, ScaleByRpropState, ScaleByRss, ScaleByRssState, ScaleBySchedule,
    ScaleByScheduleState, ScaleBySign, ScaleBySm3, ScaleBySm3State, ScaleByStddev, ScaleByStddevState,
    ScaleByTrustRatio, ScaleByYogi, ScaleByZoomLinesearch, ScaleByZoomLinesearchState, SetToZero, Trace, TraceState,
    ZeroNans, ZeroNansState, ZoomLinesearchInfo,
};
pub use wrappers::{
    ApplyEvery, ApplyEveryState, ApplyIfFinite, ApplyIfFiniteState, ConditionallyMask, ConditionallyMaskState,
    ConditionallyTransform, ConditionallyTransformState, InjectLearningRate, InjectLearningRateState, Lookahead,
    LookaheadParameters, LookaheadState, MultiSteps, MultiStepsState, ScheduleFree, ScheduleFreeAdamW, ScheduleFreeSgd,
    ScheduleFreeState, StepCondition, UpdateSkipCriterion,
};

use ryft_core::{
    Add, ArrayOperations, ArrayType, ComparisonDirection, DataType, Div, Fill, Mul, Neg, Parameter, ParameterError,
    ParameterPath, Parameterized, ProgramError, ReductionKind, Rem, Typed,
};
use thiserror::Error;

// TODO(eaplatanios): Review this module.

/// Represents errors raised while configuring optimizers or computing their updates. Errors of the array operations
/// that compute the updates and of the parameter structures that carry them are wrapped transparently.
#[derive(Error, Clone, Debug, PartialEq)]
pub enum OptimizerError {
    #[error(transparent)]
    Program(#[from] ProgramError),

    #[error(transparent)]
    Parameter(#[from] ParameterError),

    #[error("{message}")]
    StructureMismatch { message: String },

    #[error("{message}")]
    InvalidConfiguration { message: String },

    #[error("{message}")]
    MissingArgument { message: String },
}

/// Array operations used by the built-in optimizers. In addition to [`ArrayOperations`] over [`ArrayType`], the
/// [`Domain`](ryft_core::Value::Domain) must be able to [`Fill`] a rank-0 `i32` array. This lets an optimizer create a
/// step count even when none of the parameters has that shape or data type.
///
/// The blanket implementation covers all values with those capabilities, including host [`Array`](ryft_core::Array)s
/// and tracers for staging and differentiation. Generic callers can use this bound directly.
pub trait OptimizerValue: ArrayOperations<Type = ArrayType, Domain: Fill<i32, Self>> {}

impl<P: ArrayOperations<Type = ArrayType>> OptimizerValue for P where P::Domain: Fill<i32, P> {}

/// A pure gradient transformation. [`Self::initialize`] creates the initial state for a parameter structure.
/// [`Self::update`] maps gradients, the current state, the parameters, and optional [`UpdateArguments`] to updates and
/// the next state. The optimizer stores the update rule, so callers can reuse it with independent states for different
/// parameter structures.
///
/// The caller adds the updates to the parameters with [`apply_updates`]. For example, gradient descent returns the
/// gradient multiplied by the negative learning rate.
///
/// # State Threading
///
/// The caller passes the state returned by each update to the next one. This [`Parameterized`] structure has the same
/// leaf type as the parameters. It can cross a compiled function boundary, participate in differentiation, and be
/// checkpointed by path through [`Parameterized::named_parameters`]. Optimizers express decisions that depend on array
/// values with operations such as selection so that a compiled step need not read values back to the host.
///
/// # State Structure
///
/// [`Self::State`] is generic over the parameter structure `S`. Per-leaf statistics stored as values of type `S`
/// inherit the paths of the parameters. Gradients, parameters, and corresponding per-leaf statistics must have the same
/// leaf paths in the same order. Each gradient must also have the shape of its parameter. Statistics may have different
/// shapes, as in [`ScaleByFactoredRms`].
pub trait Optimizer<P: Parameter> {
    /// State threaded between updates for the parameter structure `S`. It is a [`Parameterized`] structure so that it
    /// can cross compiled function boundaries and be checkpointed by path. Stateless optimizers use the unit type `()`,
    /// which has no leaves, and stateful ones store their per-leaf statistics as values of type `S`.
    type State<S: Parameterized<P>>: Parameterized<P>;

    /// Creates the initial state for `parameters`. Most statistics start at a constant with the shape of each
    /// parameter. Some optimizers retain the parameter values themselves. For example, [`Prodigy`] measures changes
    /// from the initial parameters, and [`ScheduleFree`] initializes its iterates with them.
    ///
    /// # Errors
    ///
    /// Returns an [`OptimizerError`] when the state cannot be created for `parameters` (e.g., when a stateful optimizer
    /// needs at least one leaf to create its step count from), or when the array operations that create it fail.
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError>;

    /// Transforms `gradients` into updates with the same structure and returns them together with the next state.
    ///
    /// # Parameters
    ///
    ///   - `gradients`: Gradients (or the updates of a previous transformation in a chain) whose structure matches that
    ///     of `parameters`.
    ///   - `state`: State returned by [`Self::initialize`] or by the previous update for the same structure.
    ///   - `parameters`: Current parameters, which some transformations read (e.g., weight decay).
    ///   - `arguments`: Optional arguments that some transformations need (e.g., the value of the objective), which
    ///     [`UpdateArguments::new`] leaves empty.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::StructureMismatch`] when leaf paths or corresponding gradient and parameter shapes
    /// differ, [`OptimizerError::MissingArgument`] when a required argument is missing, and
    /// [`OptimizerError::InvalidConfiguration`] for unsupported inputs. Array operations can also fail.
    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError>;
}

/// Optional inputs to [`Optimizer::update`]. All inputs are borrowed. A transformation can request the current
/// objective value, the original gradients, or a function that evaluates the objective at trial parameters. Since the
/// optimizer cannot differentiate a function for an arbitrary leaf type, callers can also supply a function that
/// returns both the value and the gradients at a trial point.
///
/// Transformations check for required inputs with [`Self::validate_value`], [`Self::validate_gradients`],
/// [`Self::validate_objective`], and [`Self::validate_value_and_gradient_function`]. These functions return
/// [`OptimizerError::MissingArgument`] for absent inputs. [`Chain`] forwards the arguments to both optimizers, while
/// [`Masked`] adapts them to the selected leaves.
pub struct UpdateArguments<'o, P, S> {
    /// Value of the objective at the current parameters, which is a rank-0 array.
    value: Option<&'o P>,

    /// Gradients of the objective at the current parameters, which may differ from the gradients that a transformation
    /// receives (e.g., in a chain, where a transformation receives the updates of the previous one).
    gradients: Option<&'o S>,

    /// Function that evaluates the objective at other parameters (e.g., for line searches) and returns a rank-0 array.
    objective: Option<&'o dyn Fn(&S) -> Result<P, OptimizerError>>,

    /// Function that evaluates the objective and its gradients at other parameters (e.g., for line searches that check
    /// the curvature condition) and returns a rank-0 array and gradients with the structure of the parameters.
    value_and_gradient_function: Option<&'o dyn Fn(&S) -> Result<(P, S), OptimizerError>>,
}

impl<'o, P, S> UpdateArguments<'o, P, S> {
    /// Creates new [`UpdateArguments`] without any arguments, which is what optimizers that need no arguments are
    /// updated with.
    #[inline]
    pub fn new() -> Self {
        Self { value: None, gradients: None, objective: None, value_and_gradient_function: None }
    }

    /// Returns these arguments with `value` as the value of the objective at the current parameters.
    #[inline]
    pub fn with_value(mut self, value: &'o P) -> Self {
        self.value = Some(value);
        self
    }

    /// Returns these arguments with `gradients` as the gradients of the objective at the current parameters.
    #[inline]
    pub fn with_gradients(mut self, gradients: &'o S) -> Self {
        self.gradients = Some(gradients);
        self
    }

    /// Returns these arguments with `objective` as the function that evaluates the objective at other parameters.
    #[inline]
    pub fn with_objective(mut self, objective: &'o dyn Fn(&S) -> Result<P, OptimizerError>) -> Self {
        self.objective = Some(objective);
        self
    }

    /// Returns these arguments with `value_and_gradient_function` to evaluate the objective and its gradients at trial
    /// parameters. The function returns a scalar value and a gradient for each parameter, as in
    /// `differentiate_at(...).value_and_gradient(...)`.
    #[inline]
    pub fn with_value_and_gradient_function(
        mut self,
        value_and_gradient_function: &'o dyn Fn(&S) -> Result<(P, S), OptimizerError>,
    ) -> Self {
        self.value_and_gradient_function = Some(value_and_gradient_function);
        self
    }

    /// Returns the value of the objective at the current parameters, if it was provided.
    #[inline]
    pub fn value(&self) -> Option<&'o P> {
        self.value
    }

    /// Returns the gradients of the objective at the current parameters, if they were provided.
    #[inline]
    pub fn gradients(&self) -> Option<&'o S> {
        self.gradients
    }

    /// Returns the function that evaluates the objective at other parameters, if it was provided.
    #[inline]
    pub fn objective(&self) -> Option<&'o dyn Fn(&S) -> Result<P, OptimizerError>> {
        self.objective
    }

    /// Returns the function that evaluates the objective and its gradients at other parameters, if it was provided.
    #[inline]
    pub fn value_and_gradient_function(&self) -> Option<&'o dyn Fn(&S) -> Result<(P, S), OptimizerError>> {
        self.value_and_gradient_function
    }

    /// Returns the value of the objective at the current parameters, which `optimizer` requires.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::MissingArgument`] naming `optimizer` when the value was not provided, or
    /// [`OptimizerError::InvalidConfiguration`] when it is not a rank-0 floating-point array.
    pub fn validate_value(&self, optimizer: &str) -> Result<&'o P, OptimizerError>
    where
        P: Typed<Type = ArrayType>,
    {
        let value = self.value.ok_or_else(|| missing_argument(optimizer, "value"))?;
        validate_scalar("value", value)?;
        Ok(value)
    }

    /// Returns the gradients of the objective at the current parameters, which `optimizer` requires.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::MissingArgument`] naming `optimizer` when the gradients were not provided.
    pub fn validate_gradients(&self, optimizer: &str) -> Result<&'o S, OptimizerError> {
        self.gradients.ok_or_else(|| missing_argument(optimizer, "gradients"))
    }

    /// Returns the function that evaluates the objective at other parameters, which `optimizer` requires.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::MissingArgument`] naming `optimizer` when the function was not provided.
    pub fn validate_objective(
        &self,
        optimizer: &str,
    ) -> Result<&'o dyn Fn(&S) -> Result<P, OptimizerError>, OptimizerError> {
        self.objective.ok_or_else(|| missing_argument(optimizer, "objective"))
    }

    /// Returns the function that evaluates the objective and its gradients at other parameters, which `optimizer`
    /// requires.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::MissingArgument`] naming `optimizer` when the function was not provided.
    #[allow(clippy::type_complexity)]
    pub fn validate_value_and_gradient_function(
        &self,
        optimizer: &str,
    ) -> Result<&'o dyn Fn(&S) -> Result<(P, S), OptimizerError>, OptimizerError> {
        self.value_and_gradient_function
            .ok_or_else(|| missing_argument(optimizer, "value_and_gradient_function"))
    }
}

impl<P, S> Default for UpdateArguments<'_, P, S> {
    fn default() -> Self {
        Self::new()
    }
}

/// Adds `updates` to `parameters` leaf by leaf in their [common data type](DataType::promoted) and rounds each sum to
/// the original parameter data type. For example, an `f32` update to a `bf16` parameter is added in `f32` before
/// rounding the sum to `bf16`.
///
/// # Errors
///
/// Returns [`OptimizerError::StructureMismatch`] for different structures or leaf shapes,
/// [`OptimizerError::InvalidConfiguration`] for incompatible data types, and other [`OptimizerError`]s when an addition
/// or a conversion fails.
pub fn apply_updates<P: OptimizerValue, S: Parameterized<P>>(parameters: S, updates: S) -> Result<S, OptimizerError> {
    validate_structure("updates", &parameters.parameter_paths().collect::<Vec<_>>(), &updates)?;
    let structure = parameters.parameter_structure();
    let parameters = parameters
        .into_parameters()
        .zip(updates.into_parameters())
        .map(|(parameter, update)| apply_update(&parameter, &update))
        .collect::<Result<Vec<_>, OptimizerError>>()?;
    Ok(S::from_parameters(structure, parameters)?)
}

/// Returns the moving average `α · new + (1 − α) · old` of `new_parameters` and `old_parameters` with step size `α`
/// given by `step_size`. Each leaf uses the wider [statistic data type](crate#numerics) of the two parameters for the
/// computation and the data type of the old parameter for the result. This supports Polyak averaging for evaluation or
/// for a target network in temporal difference learning.
///
/// # Errors
///
/// Returns [`OptimizerError::StructureMismatch`] for different structures or leaf shapes,
/// [`OptimizerError::InvalidConfiguration`] for incompatible data types or a non-finite `step_size`, and other
/// [`OptimizerError`]s when the array operations fail.
pub fn incremental_update<P: OptimizerValue, S: Parameterized<P>>(
    new_parameters: &S,
    old_parameters: S,
    step_size: f64,
) -> Result<S, OptimizerError> {
    validate_finite("step_size", step_size)?;
    validate_structure("old_parameters", &new_parameters.parameter_paths().collect::<Vec<_>>(), &old_parameters)?;

    let structure = old_parameters.parameter_structure();
    let averages = new_parameters
        .parameters()
        .zip(old_parameters.into_parameters())
        .map(|(new, old)| {
            let data_type = old.r#type().data_type();
            let statistic_type = statistic_data_type(update_data_type(&old, new)?);
            let new = convert_to(new, statistic_type)?;
            let old = convert_to(&old, statistic_type)?;

            let average = Add::add(
                &Mul::mul(&new.fill_like(step_size)?, &new)?,
                &Mul::mul(&old.fill_like(1.0 - step_size)?, &old)?,
            )?;
            Ok(convert_to(&average, data_type)?)
        })
        .collect::<Result<Vec<_>, OptimizerError>>()?;
    Ok(S::from_parameters(structure, averages)?)
}

/// Returns `new_parameters` when the rank-0 integer step count `steps` is a multiple of `update_period` and
/// `old_parameters` otherwise. This can refresh a target network every `update_period` steps. The comparison uses array
/// operations so it can run inside a compiled training step.
///
/// # Errors
///
/// Returns [`OptimizerError::StructureMismatch`] for different structures or leaf shapes,
/// [`OptimizerError::InvalidConfiguration`] when `steps` is not a rank-0 integer array or `update_period` is outside
/// `[1, i32::MAX]`, and other [`OptimizerError`]s when the array operations fail.
pub fn periodic_update<P: OptimizerValue, S: Parameterized<P>>(
    new_parameters: S,
    old_parameters: S,
    steps: &P,
    update_period: usize,
) -> Result<S, OptimizerError> {
    if update_period == 0 || i32::try_from(update_period).is_err() {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("`update_period` must be in `[1, {}]` but got `{update_period}`", i32::MAX),
        });
    }

    validate_structure("old_parameters", &new_parameters.parameter_paths().collect::<Vec<_>>(), &old_parameters)?;
    let step_type = steps.r#type();
    if step_type.rank() != 0 || !step_type.data_type().is_integer() {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("expected `steps` to be a rank-0 integer array but got `{step_type}`"),
        });
    }

    // Widen small counts to represent the period without narrowing large counters.
    let steps = match step_type.data_type() {
        DataType::U32 | DataType::I64 | DataType::U64 => steps.clone(),
        _ => convert_to(steps, DataType::I32)?,
    };
    let remainder = Rem::rem(&steps, &steps.fill_like(update_period as i32)?)?;
    let update = remainder.compare(&remainder.fill_like(0i32)?, ComparisonDirection::Equal)?;

    let structure = new_parameters.parameter_structure();
    let parameters = new_parameters
        .into_parameters()
        .zip(old_parameters.into_parameters())
        .map(|(new, old)| {
            validate_shape(&old, &new)?;
            Ok(update.select(&new, &old)?)
        })
        .collect::<Result<Vec<_>, OptimizerError>>()?;
    Ok(S::from_parameters(structure, parameters)?)
}

/// Applies a single update using the same arithmetic for a line search trial and the step that the caller takes.
pub(crate) fn apply_update<P: OptimizerValue>(parameter: &P, update: &P) -> Result<P, OptimizerError> {
    let data_type = update_data_type(parameter, update)?;
    let sum = Add::add(&convert_to(parameter, data_type)?, &convert_to(update, data_type)?)?;
    Ok(convert_to(&sum, parameter.r#type().data_type())?)
}

/// Returns the common data type of a parameter and its update, rejecting implicit broadcasting and non-real inputs.
pub(crate) fn update_data_type<P: OptimizerValue>(parameter: &P, update: &P) -> Result<DataType, OptimizerError> {
    validate_shape(parameter, update)?;
    validate_real(parameter)?;
    validate_real(update)?;
    DataType::promoted(&[parameter.r#type().data_type(), update.r#type().data_type()])
        .map_err(|error| OptimizerError::InvalidConfiguration { message: error.to_string() })
}

/// Returns the data type in which optimizers compute and store statistics of leaves of `data_type`, which is `f64` for
/// `f64` leaves and `f32` for all other leaves.
pub(crate) fn statistic_data_type(data_type: DataType) -> DataType {
    if data_type == DataType::F64 { DataType::F64 } else { DataType::F32 }
}

/// Returns `value` converted to `data_type`, or a clone of `value` when it already has that data type, so that no
/// redundant conversion is staged.
pub(crate) fn convert_to<P: OptimizerValue>(value: &P, data_type: DataType) -> Result<P, ProgramError> {
    if value.r#type().data_type() == data_type { Ok(value.clone()) } else { value.convert_element_type(data_type) }
}

/// Returns the axes of `value` in increasing order, which reductions use to reduce `value` to a rank-0 array.
pub(crate) fn all_axes<P: OptimizerValue>(value: &P) -> Vec<usize> {
    (0..value.r#type().rank()).collect()
}

/// Returns a rank-0 `i32` zero step count in the domain of the first leaf of `parameters`, with the memory space and
/// mesh of that leaf. `optimizer` names the optimizer in the error that is returned when `parameters` has no leaves.
pub(crate) fn initial_count<P: OptimizerValue, S: Parameterized<P>>(
    optimizer: &str,
    parameters: &S,
) -> Result<P, OptimizerError> {
    let exemplar = parameters.parameters().next().ok_or_else(|| OptimizerError::StructureMismatch {
        message: format!("`{optimizer}` requires at least one parameter to create its step count"),
    })?;
    zero_count_like(exemplar)
}

/// Increments the rank-0 `i32` step count `count`, saturating at `i32::MAX`. The selection uses array operations so
/// that the increment can run inside compiled training steps.
pub(crate) fn increment_count<P: OptimizerValue>(count: &P) -> Result<P, OptimizerError> {
    // Signed integer additions wrap, so the wrapped sum at the maximum is computed but never selected.
    let maximum = count.fill_like(i32::MAX)?;
    let incremented = Add::add(count, &count.fill_like(1i32)?)?;
    Ok(count.compare(&maximum, ComparisonDirection::LessThan)?.select(&incremented, &maximum)?)
}

/// Checks a scalar input before arithmetic could broadcast it across a parameter or a statistic.
pub(crate) fn validate_scalar<P: Typed<Type = ArrayType>>(name: &str, value: &P) -> Result<(), OptimizerError> {
    let r#type = value.r#type();
    if r#type.rank() != 0 || !r#type.data_type().is_floating_point() {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("expected `{name}` to be a rank-0 floating-point array but got `{type}`"),
        });
    }
    Ok(())
}

/// Checks that a leaf can be converted to a real statistic without discarding an imaginary component.
fn validate_real<P: OptimizerValue>(value: &P) -> Result<(), OptimizerError> {
    let r#type = value.r#type();
    if !r#type.data_type().is_floating_point() {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("expected a real floating-point array but got `{type}`"),
        });
    }
    Ok(())
}

/// Checks corresponding leaf shapes before an element-wise operation could broadcast them.
fn validate_shape<P: OptimizerValue>(parameter: &P, update: &P) -> Result<(), OptimizerError> {
    let parameter = parameter.r#type();
    let update = update.r#type();
    if parameter.shape() != update.shape() {
        return Err(OptimizerError::StructureMismatch {
            message: format!("expected an update of shape `{}` but got `{}`", parameter.shape(), update.shape()),
        });
    }
    Ok(())
}

/// Checks input paths, shapes and data types together. Stateful transformations reuse the paths to validate statistics,
/// whose shapes and data types may differ from those of the parameters.
pub(crate) fn validate_parameters<P: OptimizerValue, S: Parameterized<P>>(
    gradients: &S,
    parameters: &S,
) -> Result<Vec<ParameterPath>, OptimizerError> {
    let count = gradients.parameter_count();
    validate_leaf_count("parameters", count, parameters.parameter_count())?;

    let mut paths = Vec::with_capacity(count);
    for ((path, gradient), (actual, parameter)) in gradients.named_parameters().zip(parameters.named_parameters()) {
        validate_path("parameters", paths.len(), &path, &actual)?;
        validate_shape(parameter, gradient)?;
        validate_real(gradient)?;
        validate_real(parameter)?;
        paths.push(path);
    }
    Ok(paths)
}

/// Validates that `value`, which the error names `name`, has the leaf paths `expected_paths` in that order, which is
/// how optimizers check that gradients, parameters, and per-leaf statistics have the same structure.
pub(crate) fn validate_structure<P: Parameter, S: Parameterized<P>>(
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

/// Checks the path of a single leaf in the traversal order of `name`.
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

/// Validates that the structure that `name` describes has the `expected` number of leaves, given that it has `actual`
/// leaves.
pub(crate) fn validate_leaf_count(name: &str, expected: usize, actual: usize) -> Result<(), OptimizerError> {
    if expected != actual {
        return Err(OptimizerError::StructureMismatch {
            message: format!("expected the leaf count of `{name}` to be {expected} but got {actual}"),
        });
    }
    Ok(())
}

/// Validates that hyperparameter `name` has a finite `value`.
pub(crate) fn validate_finite(name: &str, value: f64) -> Result<(), OptimizerError> {
    if !value.is_finite() {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("`{name}` must be finite but got `{value}`"),
        });
    }
    Ok(())
}

/// Validates that the hyperparameter `name` has a finite and non-negative `value`.
pub(crate) fn validate_non_negative(name: &str, value: f64) -> Result<(), OptimizerError> {
    if !value.is_finite() || value < 0.0 {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("`{name}` must be finite and non-negative but got `{value}`"),
        });
    }
    Ok(())
}

/// Validates that the hyperparameter `name` has a positive and finite `value`.
pub(crate) fn validate_positive(name: &str, value: f64) -> Result<(), OptimizerError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("`{name}` must be positive and finite but got `{value}`"),
        });
    }
    Ok(())
}

/// Validates that the decay rate hyperparameter `name` has a `value` in `[0, 1)`.
pub(crate) fn validate_decay_rate(name: &str, value: f64) -> Result<(), OptimizerError> {
    if !(0.0..1.0).contains(&value) {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("`{name}` must be in `[0, 1)` but got `{value}`"),
        });
    }
    Ok(())
}

/// Validates that the data type hyperparameter `name`, in which a statistic is stored, is a floating-point `data_type`.
pub(crate) fn validate_floating_point(name: &str, data_type: DataType) -> Result<(), OptimizerError> {
    if !data_type.is_floating_point() {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("`{name}` must be a floating-point data type but got `{data_type}`"),
        });
    }
    Ok(())
}

/// Returns a structure with the structure of `parameters` whose leaves have the shapes of the parameters and hold
/// `value`, in the data type `data_type` or, when it is [`None`], in the statistic data type of each parameter (refer
/// to [`statistic_data_type`]). Optimizers create their per-leaf statistics with it.
pub(crate) fn filled_statistics<P: OptimizerValue, S: Parameterized<P>>(
    parameters: &S,
    value: f64,
    data_type: Option<DataType>,
) -> Result<S, OptimizerError> {
    let statistics = parameters
        .parameters()
        .map(|parameter| {
            validate_real(parameter)?;
            let data_type = data_type.unwrap_or_else(|| statistic_data_type(parameter.r#type().data_type()));
            Ok(convert_to(parameter, data_type)?.fill_like(value)?)
        })
        .collect::<Result<Vec<_>, OptimizerError>>()?;
    Ok(S::from_parameters(parameters.parameter_structure(), statistics)?)
}

/// Returns the exponential moving average `(1 − decay) · value + decay · moment`. For a first moment, `value` is a
/// gradient. For a second moment, it is the squared gradient. Both inputs must have the same data type.
pub(crate) fn update_moment<P: OptimizerValue>(value: &P, moment: &P, decay: f64) -> Result<P, OptimizerError> {
    Ok(Add::add(&Mul::mul(&value.fill_like(1.0 - decay)?, value)?, &Mul::mul(&value.fill_like(decay)?, moment)?)?)
}

/// Returns the bias correction factor `1 − decayᵗ` for an exponential moving average after `t` updates. The step count
/// `step` is a rank-0 `f32` array.
pub(crate) fn bias_correction<P: OptimizerValue>(step: &P, decay: f64) -> Result<P, OptimizerError> {
    // Take the logarithm before narrowing so that a decay close to one cannot round to one in `f32`. The step is
    // positive, so zero decay always gives a correction of one.
    if decay == 0.0 {
        return Ok(step.fill_like(1f64)?);
    }
    Ok(Neg::neg(&Mul::mul(step, &step.fill_like(decay.ln())?)?.exp_m1()?)?)
}

/// Returns `moment` divided by the rank-0 factor from [`bias_correction`], converting `correction` to the data type of
/// `moment` before division.
pub(crate) fn bias_corrected<P: OptimizerValue>(moment: &P, correction: &P) -> Result<P, OptimizerError> {
    Ok(Div::div(moment, &convert_to(correction, moment.r#type().data_type())?)?)
}

/// Returns the rank-0 inner product `Σᵢ ⟨leftᵢ, rightᵢ⟩` of corresponding real leaves of `left` and `right`. The leaves
/// must have matching shapes in the same order. Accumulation uses `f64` if any leaf is `f64` and `f32` otherwise. The
/// error for an empty input identifies the product by `name`.
pub(crate) fn inner_product<P: OptimizerValue>(name: &str, left: &[P], right: &[P]) -> Result<P, OptimizerError> {
    validate_leaf_count(name, left.len(), right.len())?;
    let statistic_type = if left.iter().chain(right).any(|leaf| leaf.r#type().data_type() == DataType::F64) {
        DataType::F64
    } else {
        DataType::F32
    };

    let mut product: Option<P> = None;
    for (left, right) in left.iter().zip(right) {
        validate_shape(left, right)?;
        validate_real(left)?;
        validate_real(right)?;

        let left = convert_to(left, statistic_type)?;
        let leaf_product =
            Mul::mul(&left, &convert_to(right, statistic_type)?)?.reduce(&all_axes(&left), ReductionKind::Sum)?;
        product = Some(match product {
            None => leaf_product,
            Some(product) => Add::add(&product, &leaf_product)?,
        });
    }
    product.ok_or_else(|| OptimizerError::StructureMismatch { message: format!("`{name}` requires at least one leaf") })
}

/// Returns a rank-0 `i32` zero in the domain of `exemplar`, with its memory space and mesh, which optimizers compare
/// with itself to create rank-0 boolean flags without another bound on the leaf values.
pub(crate) fn zero_count_like<P: OptimizerValue>(exemplar: &P) -> Result<P, OptimizerError> {
    let r#type = exemplar.r#type().scalar_like().map_err(ProgramError::from)?.with_data_type(DataType::I32);
    Ok(exemplar.domain().fill(&r#type, 0i32)?)
}

/// Returns the [`OptimizerError::MissingArgument`] error for the update argument `argument` that `optimizer` requires.
fn missing_argument(optimizer: &str, argument: &str) -> OptimizerError {
    OptimizerError::MissingArgument {
        message: format!("`{optimizer}` requires the `{argument}` update argument, which was not provided"),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fmt::{Debug, Formatter};

    use pretty_assertions::assert_eq;
    use ryft_core::{Array, FillLike, Reduce, Sub, bf16, f16};

    use super::*;

    /// Map key whose [`Debug`] representation gives distinct keys the same parameter path.
    #[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub(super) enum RedactedKey {
        First,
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

    /// Returns the data types of the leaves of the state that `optimizer` creates for the single `f64` vector leaf `[1,
    /// 2]`, and those of the state after one update with the `f32` gradients `[0.5, -0.25]`. Tests use it to check that
    /// states keep their data types across updates, which compiled training steps require.
    pub(super) fn state_data_types<O: Optimizer<Array>>(optimizer: &O) -> (Vec<DataType>, Vec<DataType>) {
        let parameters = vec![Array::vector(vec![1.0f64, 2.0]).unwrap()];
        let gradients = vec![Array::vector(vec![0.5f32, -0.25]).unwrap()];
        let state = optimizer.initialize(&parameters).unwrap();
        let initial = state.parameters().map(|leaf| leaf.r#type().data_type()).collect();
        let (_, state) = optimizer.update(gradients, state, &parameters, &UpdateArguments::new()).unwrap();
        (initial, state.parameters().map(|leaf| leaf.r#type().data_type()).collect())
    }

    /// Returns the leaf paths of the state that `optimizer` creates for parameters with the leaves `bias` (a scalar)
    /// and `weights` (a vector of two elements), so that tests can check that statistics are named by the paths of the
    /// parameters.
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

    /// Parameter structure shared by the reference tests. The map visits the vector `bias` before the matrix `weights`,
    /// matching the order of the reference values.
    pub(super) type ParityParameters = BTreeMap<&'static str, Array>;

    /// Returns the parity parameter structure whose nine leaf elements are `elements`, in the order of
    /// [`PARITY_PARAMETERS`].
    pub(super) fn parity_parameters(elements: &[f32]) -> ParityParameters {
        assert_eq!(elements.len(), 9);
        BTreeMap::from([
            ("bias", Array::vector(elements[..3].to_vec()).unwrap()),
            ("weights", Array::matrix(2, 3, elements[3..].to_vec()).unwrap()),
        ])
    }

    /// Returns the `f32` elements of the leaves of `parameters` (a parity parameter structure), in the order of
    /// [`PARITY_PARAMETERS`].
    pub(super) fn parity_elements(parameters: &ParityParameters) -> Vec<f32> {
        parameters.values().flat_map(|leaf| leaf.elements::<f32>().unwrap()).collect()
    }

    /// Returns the updates for [`PARITY_GRADIENTS`] starting from [`PARITY_PARAMETERS`]. Each step applies its updates
    /// with [`apply_updates`] so that weight decay and other rules that depend on parameter values see the changes.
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
            parameters = apply_updates(parameters, step_updates).unwrap();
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
            let leaf_value = Mul::mul(&leaf_gradients, &residuals)?.reduce(&all_axes(leaf), ReductionKind::Sum)?;
            value = Add::add(&value, &Mul::mul(&leaf_value, &Array::scalar(0.5f32)?)?)?;
            gradients.push(leaf_gradients);
        }
        Ok((value, ParityParameters::from_parameters(parameters.parameter_structure(), gradients)?))
    }

    /// Returns the updates of `steps` steps of `optimizer` on the quadratic objective of [`parity_quadratic`] from the
    /// [`PARITY_PARAMETERS`], where every step passes the gradients at the current parameters, together with the value,
    /// the gradients, the objective, and the objective with gradients as [`UpdateArguments`], and applies the updates
    /// with [`apply_updates`].
    pub(super) fn parity_quadratic_updates<O: Optimizer<Array>>(optimizer: &O, steps: usize) -> Vec<Vec<f32>> {
        let objective =
            |parameters: &ParityParameters| -> Result<Array, OptimizerError> { Ok(parity_quadratic(parameters)?.0) };
        let mut parameters = parity_parameters(&PARITY_PARAMETERS);
        let mut state = optimizer.initialize(&parameters).unwrap();
        let mut updates = Vec::new();

        for _ in 0..steps {
            let (value, gradients) = parity_quadratic(&parameters).unwrap();
            let arguments = UpdateArguments::new()
                .with_value(&value)
                .with_gradients(&gradients)
                .with_objective(&objective)
                .with_value_and_gradient_function(&parity_quadratic);

            let (step_updates, next_state) =
                optimizer.update(gradients.clone(), state, &parameters, &arguments).unwrap();
            updates.push(parity_elements(&step_updates));
            parameters = apply_updates(parameters, step_updates).unwrap();
            state = next_state;
        }
        updates
    }

    /// Relative tolerance for differences in the association of `f32` operations between the reference computation and
    /// the eager implementation over several steps.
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
                if message == "expected `value` to be a rank-0 floating-point array but got `f32[2]`",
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
    fn test_apply_updates() {
        // The sums are returned in the data types of the parameters.
        let parameters = (Array::vector(vec![1.0f32, 2.0]).unwrap(), Array::scalar(bf16::from_f32(1.5)).unwrap());
        let updates = (Array::vector(vec![0.5f32, -0.25]).unwrap(), Array::scalar(0.25f32).unwrap());
        assert_eq!(
            apply_updates(parameters, updates),
            Ok((Array::vector(vec![1.5f32, 1.75]).unwrap(), Array::scalar(bf16::from_f32(1.75)).unwrap())),
        );

        // A `bf16` parameter and an `f32` update are added in `f32` and rounded once. Rounding the update `2⁻⁸ + 2⁻²⁰`
        // to `bf16` first gives `2⁻⁸`, whose sum with `1` is a tie that rounds to `1`, while the `f32` sum rounds up.
        let parameters = vec![Array::scalar(bf16::from_f32(1.0)).unwrap()];
        let updates = vec![Array::scalar(2.0f32.powi(-8) + 2.0f32.powi(-20)).unwrap()];
        assert_eq!(apply_updates(parameters, updates), Ok(vec![Array::scalar(bf16::from_f32(1.0078125)).unwrap()]));

        // Neither low-precision type can represent the other operand exactly, but their sum fits in both.
        let parameter = Array::scalar(f16::from_f32(-65504.0)).unwrap();
        let update = Array::scalar(bf16::from_f32(65536.0)).unwrap();
        assert_eq!(apply_updates(parameter, update), Ok(Array::scalar(f16::from_f32(32.0)).unwrap()));
    }

    #[test]
    fn test_apply_updates_invalid_leaves() {
        assert!(matches!(
            apply_updates(Array::scalar(1f32).unwrap(), Array::scalar(1i32).unwrap()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected a real floating-point array but got `i32[]`",
        ));

        // Matching paths alone must not permit broadcasting.
        assert!(matches!(
            apply_updates(Array::scalar(1f32).unwrap(), Array::vector(vec![1f32, 2.0]).unwrap()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected an update of shape `[]` but got `[2]`",
        ));

        // Structures with different numbers of leaves or different leaf paths are rejected.
        assert!(matches!(
            apply_updates(vec![Array::scalar(1.0f32).unwrap()], Vec::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the leaf count of `updates` to be 1 but got 0",
        ));

        assert!(matches!(
            apply_updates(
                BTreeMap::from([("a", Array::scalar(1.0f32).unwrap())]),
                BTreeMap::from([("b", Array::scalar(1.0f32).unwrap())]),
            ),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected leaf 0 of `updates` to have the path `$[\"a\"]` but got `$[\"b\"]`",
        ));
    }

    #[test]
    fn test_apply_updates_reference_values() {
        // Optax 9ecde04b: `optax.apply_updates(PARITY_PARAMETERS, PARITY_GRADIENTS[0])`.
        const EXPECTED: [f32; 9] = [0.6, -1.2, 2.3, 1.4, -0.6, 0.45, -2.3, 2.0, 0.14999998];

        let parameters = parity_parameters(&PARITY_PARAMETERS);
        let updated = apply_updates(parameters, parity_parameters(&PARITY_GRADIENTS[0])).unwrap();
        assert_parity(&[parity_elements(&updated)], &[EXPECTED]);
    }

    #[test]
    fn test_incremental_update() {
        // With `α = 0.25`, the averages are `0.25 · 4 + 0.75 · 0 = 1` and then `0.25 · 4 + 0.75 · 1 = 1.75`, and the
        // average of a `bf16` leaf stays `bf16`.
        let new = (Array::vector(vec![4.0f32, 8.0]).unwrap(), Array::scalar(bf16::from_f32(4.0)).unwrap());
        let old = (Array::vector(vec![0.0f32, 0.0]).unwrap(), Array::scalar(bf16::from_f32(0.0)).unwrap());
        let average = incremental_update(&new, old, 0.25).unwrap();
        assert_eq!(average, (Array::vector(vec![1.0f32, 2.0]).unwrap(), Array::scalar(bf16::from_f32(1.0)).unwrap()));
        let average = incremental_update(&new, average, 0.25).unwrap();
        assert_eq!(average, (Array::vector(vec![1.75f32, 3.5]).unwrap(), Array::scalar(bf16::from_f32(1.75)).unwrap()));

        assert!(matches!(
            incremental_update(&vec![Array::scalar(1.0f32).unwrap()], Vec::new(), 0.5),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the leaf count of `old_parameters` to be 1 but got 0",
        ));
        assert!(matches!(
            incremental_update(&Vec::<Array>::new(), Vec::new(), f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`step_size` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_incremental_update_reference_values() {
        // Optax 9ecde04b: `optax.incremental_update(GRADIENTS[0], old, 0.25)` twice, starting from `PARAMETERS`.
        const EXPECTED: [[f32; 9]; 2] = [
            [0.4, -0.8, 1.575, 0.85, -0.4, 0.2375, -1.575, 1.25, 0.4125],
            [0.32500002, -0.65000004, 1.2562501, 0.7375001, -0.32500002, 0.22812499, -1.2562501, 1.0625, 0.15937498],
        ];

        let new = parity_parameters(&PARITY_GRADIENTS[0]);
        let first = incremental_update(&new, parity_parameters(&PARITY_PARAMETERS), 0.25).unwrap();
        let second = incremental_update(&new, first.clone(), 0.25).unwrap();
        assert_parity(&[parity_elements(&first), parity_elements(&second)], &EXPECTED);
    }

    #[test]
    fn test_periodic_update() {
        // The new parameters replace the old ones at the steps `0` and `2` of the period `2` only.
        let new = vec![Array::scalar(1.0f32).unwrap()];
        let old = vec![Array::scalar(0.0f32).unwrap()];
        assert_eq!(periodic_update(new.clone(), old.clone(), &Array::scalar(0i32).unwrap(), 2), Ok(new.clone()));
        assert_eq!(periodic_update(new.clone(), old.clone(), &Array::scalar(1i32).unwrap(), 2), Ok(old.clone()));
        assert_eq!(periodic_update(new.clone(), old.clone(), &Array::scalar(2i32).unwrap(), 2), Ok(new.clone()));

        // The period must not wrap to 1 in the data type of the counter.
        let steps = Array::scalar(1u8).unwrap();
        assert_eq!(periodic_update(new.clone(), old.clone(), &steps, 257), Ok(old.clone()));

        // A count one past the `u32` range is not divisible by three.
        let steps = Array::scalar(1i64 << 32).unwrap();
        assert_eq!(periodic_update(new.clone(), old.clone(), &steps, 3), Ok(old.clone()));

        let steps = Array::vector(vec![0i32, 1]).unwrap();
        assert!(matches!(
            periodic_update(new.clone(), old.clone(), &steps, 3),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected `steps` to be a rank-0 integer array but got `i32[2]`",
        ));
        assert!(matches!(
            periodic_update(new, old, &Array::scalar(0i32).unwrap(), 0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`update_period` must be in `[1, 2147483647]` but got `0`",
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
    fn test_increment_count() {
        assert_eq!(increment_count(&Array::scalar(0i32).unwrap()), Ok(Array::scalar(1i32).unwrap()));
        assert_eq!(increment_count(&Array::scalar(i32::MAX - 1).unwrap()), Ok(Array::scalar(i32::MAX).unwrap()));

        // Counts saturate at `i32::MAX` instead of wrapping to `i32::MIN`.
        assert_eq!(increment_count(&Array::scalar(i32::MAX).unwrap()), Ok(Array::scalar(i32::MAX).unwrap()));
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
        // The last leaf requires the entire reduction to use `f64`. Adding the first two products in `f32` loses 1.
        let large = Array::scalar(16_777_216f32).unwrap();
        let one = Array::scalar(1f32).unwrap();
        let left = [large, one.clone(), Array::scalar(-16_777_216f64).unwrap()];
        let right = [one.clone(), one.clone(), one];
        assert_eq!(inner_product("gradients", &left, &right), Ok(Array::scalar(1f64).unwrap()));
    }
}
