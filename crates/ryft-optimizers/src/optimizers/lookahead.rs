//! Update the fast parameters at each step and periodically synchronize them with the slow parameters for evaluation.
//!
//! [`Lookahead`] uses the ordinary [`Optimizer`] interface. [`Optimizer::initialize`] sets the slow parameters to the
//! initial fast parameters. Compute gradients at the fast parameters and apply each returned update to them. For
//! evaluation, read [`LookaheadState::slow_parameters`] from the latest state.
//!
//! With a gradient of one and a learning rate of one, two steps of gradient descent take the fast parameter from
//! `2` to `0`. Synchronizing halfway between `2` and `0` brings both parameters to `1`.
//!
//! ```rust
//! # use ryft_core::Array;
//! # use ryft_optimizers::{Lookahead, Optimizable, Optimizer, Sgd};
//! # fn main() -> Result<(), ryft_optimizers::OptimizerError> {
//! let optimizer = Lookahead::new(Sgd::new(1.0), 2, 0.5)?;
//! let mut parameters = Array::scalar(2f32)?;
//! let mut state = optimizer.initialize(&parameters)?;
//! for _ in 0..2 {
//!     let (update, next_state) = optimizer.update(&parameters, Array::scalar(1f32)?, state)?;
//!     parameters = parameters.apply_update(update)?;
//!     state = next_state;
//! }
//! assert_eq!(parameters, Array::scalar(1f32)?);
//! assert_eq!(state.slow_parameters(), &parameters);
//! # Ok(())
//! # }
//! ```

use ryft_core::{Add, ArrayType, ComparisonDirection, DataType, Mul, Parameter, Parameterized, Sub, Typed};
use ryft_macros::Parameterized;

use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, UpdateContext, apply_parameter_update,
    initial_count, promote_pair, select_structure, validate_finite, validate_parameters, validate_positive_count_limit,
    validate_statistics, validate_structure,
};

/// State of [`Lookahead`] for fast parameters of structure `S`. The fast optimizer state `I` has paths rooted at
/// `$.fast_state`. Under `$.slow_parameters`, the slow parameters have the same paths as the fast parameters.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct LookaheadState<P: Parameter, S: Parameterized<P>, I: Parameterized<P>> {
    /// State of the fast optimizer.
    fast_state: I,

    /// Parameters used for evaluation and as the starting point for each synchronization.
    slow_parameters: S,

    /// Number of fast steps since the last synchronization as a rank-0 `i32` array.
    steps_since_synchronization: P,
}

impl<P: Parameter, S: Parameterized<P>, I: Parameterized<P>> LookaheadState<P, S, I> {
    /// Replaces the slow parameters without changing the fast optimizer state or the synchronization count.
    /// Use this after initialization to start with different slow values or storage types.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::StructureMismatch`] if the paths or shapes differ from the previous slow parameters
    /// or a replacement does not have a signed floating-point type.
    pub fn with_slow_parameters(mut self, slow_parameters: S) -> Result<Self, OptimizerError>
    where
        P: Typed<Type = ArrayType>,
    {
        let paths = self.slow_parameters.parameter_paths().collect::<Vec<_>>();
        validate_statistics("slow_parameters", &paths, &slow_parameters, &self.slow_parameters)?;
        self.slow_parameters = slow_parameters;
        Ok(self)
    }

    /// Returns the state of the fast optimizer.
    #[inline]
    pub fn fast_state(&self) -> &I {
        &self.fast_state
    }

    /// Returns the slow parameters for evaluation. They stay fixed between synchronizations.
    #[inline]
    pub fn slow_parameters(&self) -> &S {
        &self.slow_parameters
    }

    /// Returns the number of fast steps since the last synchronization as a rank-0 `i32` array. Each synchronization
    /// resets this count to zero.
    #[inline]
    pub fn steps_since_synchronization(&self) -> &P {
        &self.steps_since_synchronization
    }
}

/// Synchronizes the fast parameters with the slow parameters in [`LookaheadState`] every `k` steps as described by
/// [Zhang et al. (2019)](https://arxiv.org/abs/1907.08610).
///
/// At step `t ≥ 1`, the fast optimizer computes an update `vₜ` from the gradient at the fast parameters `φₜ₋₁`. On
/// every `k`th step, the slow parameters `ψₜ₋₁` move toward the proposed fast parameters `φ̃ₜ` by a fraction `α`. The
/// fast parameters then take the new slow values. [`Self::new`] sets the period `k` and slow step size `α`. The
/// equations apply elementwise.
///
/// ```text
/// φ̃ₜ = φₜ₋₁ + vₜ
/// ψₜ = ψₜ₋₁ + α · (φ̃ₜ − ψₜ₋₁)   if t mod k = 0
/// ψₜ = ψₜ₋₁                     otherwise
/// φₜ = ψₜ                       if t mod k = 0
/// φₜ = φ̃ₜ                       otherwise
/// ```
///
/// Apply the returned fast update with [`Optimizable::apply_update`](crate::Optimizable::apply_update). The slow
/// parameters are updated directly in the state. Arithmetic uses `f64` if either parameter or the fast update uses
/// `f64` and `f32` otherwise.
///
/// Synchronization is subject to rounding. For example, moving from `1e8f32` to `1` takes an additive update that
/// rounds to `−1e8`, so the fast parameter reaches zero. The slow parameter stores the target directly. At weight
/// zero the slow values stay fixed. At weight one the fast optimizer's update is applied directly and the slow
/// parameters follow the result rounded to fast storage.
///
/// In a [`Chain`](crate::Chain), place Lookahead last so that later transformations do not change the fast update
/// after synchronization. Use [`MultiSteps`](crate::MultiSteps) around Lookahead to accumulate gradients first.
///
/// By default, the fast optimizer keeps its state across synchronizations. Enable [`Self::with_reset_state`] to restart
/// it at the synchronized parameters, which matters for optimizers that store the initial parameters in their state.
///
/// # References
///
///   - Zhang et al. (2019). [Lookahead Optimizer: k steps forward, 1 step back](https://arxiv.org/abs/1907.08610).
#[derive(Clone, Debug, PartialEq)]
pub struct Lookahead<O> {
    /// Optimizer that proposes each fast update.
    fast_optimizer: O,

    /// Synchronization period `k` in fast steps, bounded by `i32::MAX`.
    synchronization_period: usize,

    /// Weight `α` of the fast proposal at synchronization.
    slow_step_size: f64,

    /// Whether the state of the fast optimizer is reinitialized at every synchronization.
    reset_state: bool,
}

impl<O> Lookahead<O> {
    /// Synchronizes the parameters every `synchronization_period` steps of `fast_optimizer`. The fast optimizer keeps
    /// its state across synchronizations by default.
    ///
    /// A `slow_step_size` of zero returns both sets to the previous slow values. A value of one accepts the fast
    /// proposal. Intermediate values interpolate, and finite values outside `[0, 1]` extrapolate.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `synchronization_period` is zero or greater than
    /// `i32::MAX`, or when `slow_step_size` is not finite.
    #[inline]
    pub fn new(fast_optimizer: O, synchronization_period: usize, slow_step_size: f64) -> Result<Self, OptimizerError> {
        validate_positive_count_limit("synchronization_period", synchronization_period)?;
        validate_finite("slow_step_size", slow_step_size)?;
        Ok(Self { fast_optimizer, synchronization_period, slow_step_size, reset_state: false })
    }

    /// Restarts the fast optimizer at the synchronized parameters when `reset_state` is `true`. Lookahead then
    /// computes a fresh initial state on every step and selects it only at synchronization. With `false`, the fast
    /// optimizer keeps its state across periods.
    #[inline]
    pub fn with_reset_state(mut self, reset_state: bool) -> Self {
        self.reset_state = reset_state;
        self
    }

    /// Returns the optimizer that proposes each fast update.
    #[inline]
    pub fn fast_optimizer(&self) -> &O {
        &self.fast_optimizer
    }

    /// Returns the number of fast steps between two synchronizations.
    #[inline]
    pub fn synchronization_period(&self) -> usize {
        self.synchronization_period
    }

    /// Returns the weight of the fast proposal at synchronization.
    #[inline]
    pub fn slow_step_size(&self) -> f64 {
        self.slow_step_size
    }

    /// Returns whether the state of the fast optimizer is reinitialized at every synchronization.
    #[inline]
    pub fn reset_state(&self) -> bool {
        self.reset_state
    }
}

impl<P: OptimizerValue, O: Optimizer<P>> Optimizer<P> for Lookahead<O> {
    type State<S: Parameterized<P>> = LookaheadState<P, S, O::State<S>>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(LookaheadState {
            fast_state: self.fast_optimizer.initialize(parameters)?,
            slow_parameters: S::from_parameters(parameters.parameter_structure(), parameters.parameters().cloned())?,
            steps_since_synchronization: initial_count(self, parameters)?,
        })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        updates: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let LookaheadState { fast_state, mut slow_parameters, steps_since_synchronization } = state;

        let paths = validate_parameters(&updates, parameters)?;
        validate_statistics("slow_parameters", &paths, &slow_parameters, parameters)?;

        let (mut updates, fast_state) = self.fast_optimizer.transform(context, parameters, updates, fast_state)?;

        validate_structure("fast_updates", &paths, &updates)?;

        let count = steps_since_synchronization.increment_count()?;
        let synchronize = count
            .compare(&count.fill_like(self.synchronization_period as i32)?, ComparisonDirection::GreaterThanOrEqual)?;
        let steps_since_synchronization = synchronize.select(&count.fill_like(0i32)?, &count)?;

        let mut reset_parameters = self.reset_state.then(|| Vec::with_capacity(paths.len()));
        let pairs = updates.parameters_mut().zip(parameters.parameters()).zip(slow_parameters.parameters_mut());
        for (path, ((fast_update, fast), slow)) in paths.iter().zip(pairs) {
            let fast_type = promote_pair(path, ("fast parameter", fast), ("fast update", fast_update))?;
            let slow_type = slow.r#type().data_type();
            let precision =
                if fast_type == DataType::F64 || slow_type == DataType::F64 { DataType::F64 } else { DataType::F32 };
            let update = fast_update.convert_to(precision)?;

            // At unit weight, keep the fast update intact and let the slow parameters follow the rounded result.
            *fast_update = if self.slow_step_size == 1.0 {
                let target = apply_parameter_update(path, fast, &update)?.convert_to(slow_type)?;
                *slow = synchronize.select(&target, slow)?;
                update
            } else {
                let current_fast = fast.convert_to(precision)?;
                let current_slow = slow.convert_to(precision)?;
                let target = if self.slow_step_size == 0.0 {
                    // Ignore even a non-finite proposal and preserve the slow value at its original precision.
                    current_slow
                } else {
                    // For interpolation, start at the nearer endpoint so the weight is at most one half. Scaling before
                    // subtraction keeps the difference finite even at opposite extremes and exactly zero for equal
                    // endpoints.
                    let proposed = Add::add(&current_fast, &update)?;
                    let (start, end, weight) = if self.slow_step_size <= 0.5 {
                        (&current_slow, &proposed, self.slow_step_size)
                    } else {
                        (&proposed, &current_slow, 1.0 - self.slow_step_size)
                    };
                    let weight = start.fill_like(weight)?;
                    let delta = Sub::sub(&Mul::mul(end, &weight)?, &Mul::mul(start, &weight)?)?;

                    // Round the common target through both storage types before computing the fast update.
                    let target =
                        Add::add(start, &delta)?.convert_to(fast.r#type().data_type())?.convert_to(slow_type)?;
                    *slow = synchronize.select(&target, slow)?;
                    target.convert_to(precision)?
                };
                synchronize.select(&Sub::sub(&target, &current_fast)?, &update)?
            };

            if let Some(reset_parameters) = &mut reset_parameters {
                reset_parameters.push(apply_parameter_update(path, fast, fast_update)?);
            }
        }

        let fast_state = if let Some(reset_parameters) = reset_parameters {
            let current_state = fast_state.named_parameters().map(|(path, value)| (path, value.clone())).collect();
            let parameters = S::from_parameters(parameters.parameter_structure(), reset_parameters)?;

            // Some optimizers retain their initial parameters. Reset them at the point the caller will reach.
            let initial_state = self.fast_optimizer.initialize(&parameters)?;
            select_structure("fast_state", &synchronize, initial_state, current_state)?
        } else {
            fast_state
        };

        Ok((updates, LookaheadState { fast_state, slow_parameters, steps_since_synchronization }))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{Array, BatchAxis, Reshape, batch, bf16, differentiate_at, trace};

    use crate::optimizers::adam::Adam;
    use crate::optimizers::schedule_free::ScheduleFree;
    use crate::tests::{
        ArgumentProbe, PARITY_GRADIENTS, PARITY_PARAMETERS, argument_probe_update, assert_parity, parity_elements,
        parity_parameters,
    };
    use crate::{Momentum, MultiSteps, Optimizable, Scale, ScaleBySchedule};

    use super::*;

    #[test]
    fn test_lookahead_state_with_slow_parameters() {
        let optimizer = Lookahead::new(ScaleBySchedule::new(1f64), 2, 0.5).unwrap();
        let parameters = vec![Array::scalar(1f32).unwrap()];
        let state = optimizer.initialize(&parameters).unwrap();
        let (_, state) = optimizer.update(&parameters, parameters.clone(), state).unwrap();
        let slow = vec![Array::scalar(2f64).unwrap()];
        let state = state.with_slow_parameters(slow.clone()).unwrap();
        assert_eq!(state.fast_state().count(), &Array::scalar(1i32).unwrap());
        assert_eq!(state.slow_parameters(), &slow);
        assert_eq!(state.steps_since_synchronization(), &Array::scalar(1i32).unwrap());

        assert!(matches!(
            state.clone().with_slow_parameters(Vec::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the parameter count of `slow_parameters` to be 1 but got 0",
        ));
        assert!(matches!(
            state.clone().with_slow_parameters(vec![Array::vector(vec![2f32]).unwrap()]),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `slow_parameters` at `$[0]` to have shape `[]` but got `[1]`",
        ));
        assert!(matches!(
            state.with_slow_parameters(vec![Array::scalar(1i32).unwrap()]),
            Err(OptimizerError::StructureMismatch { message })
                if message
                    == "expected `slow_parameters` at `$[0]` to be a signed floating-point array but got \
                        `i32[]`",
        ));
    }

    #[test]
    fn test_lookahead_new() {
        let optimizer = Lookahead::new(Scale::new(-1.0).unwrap(), 2, 0.5).unwrap();
        assert_eq!(optimizer.fast_optimizer(), &Scale::new(-1.0).unwrap());
        assert_eq!(optimizer.synchronization_period(), 2);
        assert_eq!(optimizer.slow_step_size(), 0.5);
        assert!(!optimizer.reset_state());
        assert!(matches!(
            Lookahead::new(Scale::new(-1.0).unwrap(), 0, 0.5),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`synchronization_period` must be positive but got `0`",
        ));
        assert!(matches!(
            Lookahead::new(Scale::new(-1.0).unwrap(), 1, f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`slow_step_size` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_lookahead_with_reset_state() {
        // After two fast steps, synchronization resets the fast optimizer's own step count to `0`.
        let optimizer = Lookahead::new(ScaleBySchedule::new(1.0f64), 2, 0.5).unwrap().with_reset_state(true);
        assert!(optimizer.reset_state());
        let parameters = vec![Array::scalar(1.0f32).unwrap()];
        let gradients = vec![Array::scalar(1.0f32).unwrap()];
        let state = optimizer.initialize(&parameters).unwrap();
        let (update, state) = optimizer.update(&parameters, gradients.clone(), state).unwrap();
        let parameters = parameters.apply_update(update).unwrap();
        assert_eq!(state.fast_state().count(), &Array::scalar(1i32).unwrap());
        let (_, state) = optimizer.update(&parameters, gradients, state).unwrap();
        assert_eq!(state.fast_state().count(), &Array::scalar(0i32).unwrap());
    }

    #[test]
    fn test_lookahead_with_reset_state_at_synchronized_parameters() {
        let optimizer = Lookahead::new(ScheduleFree::sgd(1.0), 1, 0.5).unwrap().with_reset_state(true);
        let parameters = Array::scalar(1.0f32).unwrap();
        let state = optimizer.initialize(&parameters).unwrap();
        let gradient = Array::scalar(1.0f32).unwrap();

        let (updates, state) = optimizer.update(&parameters, gradient.clone(), state).unwrap();
        let parameters = parameters.apply_update(updates).unwrap();
        assert_eq!(state.fast_state().z(), &Array::scalar(0.5f32).unwrap());
        assert_eq!(state, optimizer.initialize(&parameters).unwrap());

        let (updates, _) = optimizer.update(&parameters, gradient, state).unwrap();
        let parameters = parameters.apply_update(updates).unwrap();
        assert_eq!(parameters, Array::scalar(0f32).unwrap());
    }

    #[test]
    fn test_lookahead_initialize() {
        let optimizer = Lookahead::new(Momentum::new(0.9).unwrap(), 2, 0.5).unwrap();
        let parameters = vec![Array::scalar(1f32).unwrap()];
        let state = optimizer.initialize(&parameters).unwrap();
        assert_eq!(state.slow_parameters(), &parameters);
        assert_eq!(
            state.named_parameters().map(|(path, _)| path.to_string()).collect::<Vec<_>>(),
            vec!["$.fast_state.accumulator[0]", "$.slow_parameters[0]", "$.steps_since_synchronization"],
        );

        assert!(matches!(
            optimizer.initialize(&Vec::<Array>::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "`Lookahead` requires at least one parameter to create its step count",
        ));
    }

    #[test]
    fn test_lookahead_update() {
        // Two fast steps of `−1` propose `−1`. Synchronization halfway from the initial `1` gives `0`.
        let optimizer = Lookahead::new(Scale::new(-1.0).unwrap(), 2, 0.5).unwrap();
        let parameters = Array::scalar(1f32).unwrap();
        let gradient = Array::scalar(1f32).unwrap();
        let state = optimizer.initialize(&parameters).unwrap();

        let (update, state) = optimizer.update(&parameters, gradient.clone(), state).unwrap();
        assert_eq!(update, Array::scalar(-1f32).unwrap());
        assert_eq!(state.slow_parameters(), &parameters);
        assert_eq!(state.steps_since_synchronization(), &Array::scalar(1i32).unwrap());
        let parameters = parameters.apply_update(update).unwrap();

        let (update, state) = optimizer.update(&parameters, gradient, state).unwrap();
        assert_eq!(update, Array::scalar(0f32).unwrap());
        assert_eq!(state.steps_since_synchronization(), &Array::scalar(0i32).unwrap());
        assert_eq!(&parameters.apply_update(update).unwrap(), state.slow_parameters());
    }

    #[test]
    fn test_lookahead_update_mismatched_parameters() {
        let optimizer = Lookahead::new(Scale::new(1.0).unwrap(), 1, 0.5).unwrap();
        let parameters = vec![Array::scalar(1f32).unwrap()];
        let mut state = optimizer.initialize(&parameters).unwrap();
        assert!(matches!(
            optimizer.update(&parameters, Vec::new(), state.clone()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the parameter count of `parameters` to be 0 but got 1",
        ));

        // A restored state can bypass the builder.
        state.slow_parameters.clear();
        assert!(matches!(
            optimizer.update(&parameters, parameters.clone(), state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the parameter count of `slow_parameters` to be 1 but got 0",
        ));
    }

    #[test]
    fn test_lookahead_update_mismatched_fast_update_shape() {
        struct ReshapeUpdate;

        impl<P: Parameter + Reshape> Optimizer<P> for ReshapeUpdate {
            type State<S: Parameterized<P>> = ();

            fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<(), OptimizerError> {
                let _ = parameters;
                Ok(())
            }

            fn transform<S: Parameterized<P>>(
                &self,
                context: &UpdateContext<'_, P, S>,
                parameters: &S,
                mut gradients: S,
                state: (),
            ) -> Result<(S, ()), OptimizerError> {
                let _ = (context, parameters, state);
                for gradient in gradients.parameters_mut() {
                    *gradient = gradient.reshape([1])?;
                }
                Ok((gradients, ()))
            }
        }

        let optimizer = Lookahead::new(ReshapeUpdate, 1, 0.5).unwrap();
        let parameter = Array::scalar(1f32).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();
        assert!(matches!(
            optimizer.update(&parameter, parameter.clone(), state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the fast update at `$` to have shape `[]` but got `[1]`",
        ));
    }

    #[test]
    fn test_lookahead_update_mixed_precision() {
        let optimizer = Lookahead::new(Scale::new(1.0).unwrap(), 1, 0.5).unwrap();
        let parameters = (Array::scalar(bf16::from_f32(1.0)).unwrap(), Array::scalar(16_777_216f64).unwrap());
        let gradients = (Array::scalar(0.00782f32).unwrap(), Array::scalar(1f32).unwrap());
        let state = optimizer.initialize(&parameters).unwrap();

        let (update, state) = optimizer.update(&parameters, gradients, state).unwrap();
        let parameters = parameters.apply_update(update).unwrap();
        assert_eq!(&parameters, state.slow_parameters());
        assert_eq!(
            parameters,
            (Array::scalar(bf16::from_f32(1.0078125)).unwrap(), Array::scalar(16_777_216.5f64).unwrap()),
        );
    }

    #[test]
    fn test_lookahead_update_interpolation() {
        let optimizer = Lookahead::new(Scale::new(1.0).unwrap(), 1, 0.5).unwrap();
        let parameter = Array::scalar(2e38f32).unwrap();
        let state = optimizer
            .initialize(&parameter)
            .unwrap()
            .with_slow_parameters(Array::scalar(-2e38f32).unwrap())
            .unwrap();
        let zero = Array::scalar(0f32).unwrap();
        let (update, state) = optimizer.update(&parameter, zero.clone(), state).unwrap();
        assert_eq!(parameter.apply_update(update), Ok(zero.clone()));
        assert_eq!(state.slow_parameters(), &zero);

        // Weighting the two endpoints separately would move this stationary parameter by one ulp.
        let parameter = Array::scalar(1.5f32).unwrap();
        let optimizer = Lookahead::new(Scale::new(1.0).unwrap(), 1, 0.1).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();
        let (update, state) = optimizer.update(&parameter, zero.clone(), state).unwrap();
        assert_eq!(update, zero);
        assert_eq!(state.slow_parameters(), &parameter);
    }

    #[test]
    fn test_lookahead_update_slow_step_size() {
        // A zero weight must ignore an infinite proposal. The other cases start at `8` with a fast proposal of `4`.
        let parameter = Array::scalar(2f32).unwrap();
        let slow = Array::scalar(8f32).unwrap();
        for (weight, gradient, target) in [(0.0, f32::INFINITY, 8f32), (0.75, 2.0, 5.0), (1.0, 2.0, 4.0)] {
            let optimizer = Lookahead::new(Scale::new(1.0).unwrap(), 1, weight).unwrap();
            let state = optimizer.initialize(&parameter).unwrap().with_slow_parameters(slow.clone()).unwrap();
            let (update, state) = optimizer.update(&parameter, Array::scalar(gradient).unwrap(), state).unwrap();
            assert_eq!(parameter.clone().apply_update(update), Ok(Array::scalar(target).unwrap()));
            assert_eq!(state.slow_parameters(), &Array::scalar(target).unwrap());
        }
    }

    #[test]
    fn test_lookahead_update_mixed_precision_endpoints() {
        // The slow value has no exact representation in the fast storage type.
        let wide = Array::scalar(1.001f32).unwrap();
        let narrow = Array::scalar(bf16::from_f32(1.0)).unwrap();
        let optimizer = Lookahead::new(Scale::new(1.0).unwrap(), 1, 0.0).unwrap();
        let state = optimizer.initialize(&narrow).unwrap().with_slow_parameters(wide.clone()).unwrap();
        let (update, state) = optimizer.update(&narrow, wide.clone(), state).unwrap();
        assert_eq!(narrow.clone().apply_update(update), Ok(narrow.clone()));
        assert_eq!(state.slow_parameters(), &wide);

        // Reversing the roles, a unit weight must retain the entire fast proposal.
        let optimizer = Lookahead::new(Scale::new(1.0).unwrap(), 1, 1.0).unwrap();
        let state = optimizer.initialize(&wide).unwrap().with_slow_parameters(narrow.clone()).unwrap();
        let (update, state) = optimizer.update(&wide, Array::scalar(0f32).unwrap(), state).unwrap();
        assert_eq!(wide.clone().apply_update(update), Ok(wide));
        assert_eq!(state.slow_parameters(), &narrow);

        // Adding `0.003` to `1` rounds back to `1` in fast storage. The slow value must store that result directly
        // because adding the rounded difference to `1e8` would give zero.
        let slow = Array::scalar(1e8f32).unwrap();
        let state = optimizer.initialize(&narrow).unwrap().with_slow_parameters(slow).unwrap();
        let (update, state) = optimizer.update(&narrow, Array::scalar(0.003f32).unwrap(), state).unwrap();
        assert_eq!(narrow.clone().apply_update(update), Ok(narrow));
        assert_eq!(state.slow_parameters(), &Array::scalar(1f32).unwrap());
    }

    #[test]
    fn test_lookahead_update_non_finite_before_synchronization() {
        let optimizer = Lookahead::new(Scale::new(1.0).unwrap(), 2, 0.5).unwrap();
        let parameter = Array::scalar(1f32).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();
        let (update, state) = optimizer.update(&parameter, Array::scalar(f32::INFINITY).unwrap(), state).unwrap();
        assert_eq!(update, Array::scalar(f32::INFINITY).unwrap());
        assert_eq!(state.slow_parameters(), &parameter);
    }

    #[test]
    fn test_lookahead_update_arguments() {
        let optimizer = Lookahead::new(ArgumentProbe, 2, 0.5).unwrap();
        assert_eq!(argument_probe_update(&optimizer), Array::scalar(11.5f32).unwrap());
    }

    #[test]
    fn test_lookahead_update_staged_accumulation() {
        // Each pair of gradients advances the fast optimizer once. Only the fourth batch synchronizes.
        let optimizer = MultiSteps::new(Lookahead::new(Scale::new(-1.0).unwrap(), 2, 0.5).unwrap(), 2).unwrap();
        let mut parameter = Array::scalar(4f32).unwrap();
        let gradient = Array::scalar(1f32).unwrap();
        let mut state = optimizer.initialize(&parameter).unwrap();
        let (_, program) = trace(
            |(parameter, gradient, state)| Ok(optimizer.update(&parameter, gradient, state)?),
            (parameter.clone(), gradient.clone(), state.clone()),
        )
        .unwrap();

        for (fast, slow) in [(4f32, 4f32), (3.0, 4.0), (3.0, 4.0), (3.0, 3.0)] {
            let (update, next_state) = program.interpret((parameter.clone(), gradient.clone(), state)).unwrap();
            parameter = parameter.apply_update(update).unwrap();
            state = next_state;
            assert_eq!(parameter, Array::scalar(fast).unwrap());
            assert_eq!(state.inner_state().slow_parameters(), &Array::scalar(slow).unwrap());
        }
    }

    #[test]
    fn test_lookahead_update_derivative() {
        // The fast proposals are `2x` and `4x`. The slow value halfway between `x` and `4x` is `2.5x`.
        let optimizer = Lookahead::new(Scale::new(1.0).unwrap(), 2, 0.5).unwrap();
        let result = differentiate_at(Array::scalar(2f32).unwrap()).value_and_gradient(|x| {
            let state = optimizer.initialize(&x)?;
            let (update, state) = optimizer.update(&x, x.clone(), state)?;
            let x = x.apply_update(update)?;
            let (_, state) = optimizer.update(&x, x.clone(), state)?;
            Ok(state.slow_parameters().clone())
        });
        assert_eq!(result, Ok((Array::scalar(5f32).unwrap(), Array::scalar(2.5f32).unwrap())));
    }

    #[test]
    fn test_lookahead_update_batched() {
        // Only the second example has already taken one fast step and is ready to synchronize.
        let optimizer = Lookahead::new(Scale::new(-1.0).unwrap(), 2, 0.5).unwrap();
        let parameters = Array::vector(vec![4f32, 4.0]).unwrap();
        let gradients = Array::vector(vec![2f32, 2.0]).unwrap();
        let state = LookaheadState {
            fast_state: (),
            slow_parameters: Array::vector(vec![6f32, 6.0]).unwrap(),
            steps_since_synchronization: Array::vector(vec![0i32, 1]).unwrap(),
        };
        let (updates, state) = batch(
            |(parameters, gradients, state)| Ok(optimizer.update(&parameters, gradients, state)?),
            (parameters, gradients, state),
            BatchAxis::new(0),
            BatchAxis::new(0),
            None,
        )
        .unwrap();
        assert_eq!(updates, Array::vector(vec![-2f32, 0.0]).unwrap());
        assert_eq!(state.slow_parameters(), &Array::vector(vec![6f32, 4.0]).unwrap());
        assert_eq!(state.steps_since_synchronization(), &Array::vector(vec![1i32, 0]).unwrap());
    }

    #[test]
    fn test_lookahead_update_reference_trajectory() {
        // The reference rows give the fast updates followed by the changes in the slow parameters.
        const KEPT: [[f32; 18]; 4] = [
            [
                -0.09999933,
                0.09999933,
                -0.09999933,
                -0.09999934,
                0.09999933,
                -0.09999933,
                0.09999933,
                -0.09999933,
                0.09999933,
                -0.0,
                0.0,
                -0.0,
                -0.0,
                0.0,
                -0.0,
                0.0,
                -0.0,
                0.0,
            ],
            [
                0.036682956,
                -0.058136173,
                0.0064469054,
                0.0033911392,
                -0.07470892,
                0.068304665,
                -0.029988911,
                0.032719526,
                -0.03981878,
                -0.06331639,
                0.041863114,
                -0.09355241,
                -0.09660816,
                0.02529043,
                -0.03169468,
                0.070010364,
                -0.067279756,
                0.060180545,
            ],
            [
                -0.06704981,
                0.007051367,
                -0.022722436,
                -0.047980227,
                -0.047713544,
                -0.025381634,
                -0.015380538,
                -0.05955345,
                0.024689391,
                -0.0,
                0.0,
                -0.0,
                -0.0,
                -0.0,
                -0.0,
                -0.0,
                -0.0,
                0.0,
            ],
            [
                -0.0051626116,
                -0.012763163,
                0.02443019,
                -0.0012661777,
                0.02948238,
                4.2844564e-5,
                0.025142405,
                -0.0019056723,
                -0.0144829145,
                -0.07221237,
                -0.0057117343,
                0.0017076731,
                -0.04924643,
                -0.018231153,
                -0.025338791,
                0.00976187,
                -0.061459184,
                0.010206491,
            ],
        ];

        // Resetting the state restarts Adam after every synchronization.
        const RESET: [[f32; 18]; 4] = [
            [
                -0.09999933,
                0.09999933,
                -0.09999933,
                -0.09999934,
                0.09999933,
                -0.09999933,
                0.09999933,
                -0.09999933,
                0.09999933,
                -0.0,
                0.0,
                -0.0,
                -0.0,
                0.0,
                -0.0,
                0.0,
                -0.0,
                0.0,
            ],
            [
                0.036682956,
                -0.058136173,
                0.0064469054,
                0.0033911392,
                -0.07470892,
                0.068304665,
                -0.029988911,
                0.032719526,
                -0.03981878,
                -0.06331639,
                0.041863114,
                -0.09355241,
                -0.09660816,
                0.02529043,
                -0.03169468,
                0.070010364,
                -0.067279756,
                0.060180545,
            ],
            [
                -0.09999933,
                0.09999933,
                0.09999933,
                0.09999933,
                -0.099999316,
                -0.09999933,
                -0.09999933,
                -0.09999934,
                0.09999933,
                -0.0,
                0.0,
                0.0,
                0.0,
                -0.0,
                -0.0,
                -0.0,
                -0.0,
                0.0,
            ],
            [
                0.0014825389,
                -0.062384665,
                -0.0010757595,
                -0.042773683,
                0.08119528,
                0.012591407,
                0.06626377,
                0.0033911392,
                -0.074708894,
                -0.09851678,
                0.037614733,
                0.098923564,
                0.057225585,
                -0.018804044,
                -0.08740792,
                -0.033735633,
                -0.09660816,
                0.0252904,
            ],
        ];

        for (reset_state, expected) in [(false, KEPT), (true, RESET)] {
            let optimizer = Lookahead::new(Adam::new(0.1), 2, 0.5).unwrap().with_reset_state(reset_state);
            let mut parameters = parity_parameters(&PARITY_PARAMETERS);
            let mut state = optimizer.initialize(&parameters).unwrap();
            let mut updates = Vec::new();
            for gradients in &PARITY_GRADIENTS {
                let previous = parity_elements(state.slow_parameters());
                let (step_updates, next_state) =
                    optimizer.update(&parameters, parity_parameters(gradients), state).unwrap();
                let mut row = parity_elements(&step_updates);
                let slow = parity_elements(next_state.slow_parameters());
                row.extend(slow.into_iter().zip(previous).map(|(next, old)| next - old));
                updates.push(row);
                parameters = parameters.apply_update(step_updates).unwrap();
                state = next_state;
            }
            assert_parity(&updates, &expected);
        }
    }
}
