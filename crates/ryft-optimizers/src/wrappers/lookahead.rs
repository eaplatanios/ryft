//! Train with fast parameters and periodically synchronize them with slow parameters for evaluation.
//!
//! [`Lookahead`] implements the optimizer of [Zhang et al. (2019)](https://arxiv.org/abs/1907.08610). Start both sets
//! at the same values with [`LookaheadParameters::synchronized`] and pass the pair to [`Lookahead::initialize`].
//! Compute gradients only at [`LookaheadParameters::fast`]. Each call to [`Lookahead::update`] returns updates for both
//! sets, so call [`apply_updates`](crate::Optimizable::apply_updates) on the pair.
//!
//! Between synchronizations, the slow parameters stay fixed while the fast optimizer takes steps. At synchronization
//! the slow parameters move toward the proposed fast parameters and both sets start the next period from the same
//! point. Use [`LookaheadParameters::slow`] for evaluation and inference.

use std::marker::PhantomData;

use ryft_core::{Add, ComparisonDirection, DataType, Mul, Parameter, Parameterized, Sub};

use crate::wrappers::select_structure;
use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, UpdateArguments, apply_update, initial_count,
    promote_pair, validate_finite, validate_structure,
};

// TODO(eaplatanios): Review this module.

/// Fast and slow parameters with the same structure `S` and paths rooted at `$.fast` and `$.slow`. Compute
/// gradients at the fast parameters and use the slow parameters for evaluation. [`Lookahead::update`] returns a
/// pair of updates so [`apply_updates`](crate::Optimizable::apply_updates) can update both sets together.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ryft_macros::Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct LookaheadParameters<P: Parameter, S: Parameterized<P>> {
    /// Fast parameters, at which gradients are computed.
    fast: S,

    /// Slow parameters, which are used for evaluation and inference.
    slow: S,

    /// Associates the state with its leaf type without storing it.
    leaf: PhantomData<fn() -> P>,
}

impl<P: Parameter, S: Parameterized<P>> LookaheadParameters<P, S> {
    /// Pairs the supplied `fast` and `slow` parameters. Use [`Self::synchronized`] to start both sets from the same
    /// values.
    #[inline]
    pub fn new(fast: S, slow: S) -> Self {
        Self { fast, slow, leaf: PhantomData }
    }

    /// Clones `parameters` so that the fast and slow parameters start from the same values.
    #[inline]
    pub fn synchronized(parameters: S) -> Self
    where
        S: Clone,
    {
        Self::new(parameters.clone(), parameters)
    }

    /// Returns the fast parameters, at which gradients are computed.
    #[inline]
    pub fn fast(&self) -> &S {
        &self.fast
    }

    /// Returns the slow parameters, which are used for evaluation and inference.
    #[inline]
    pub fn slow(&self) -> &S {
        &self.slow
    }

    /// Consumes the pair and returns the fast and slow parameters, in that order.
    #[inline]
    pub fn into_parts(self) -> (S, S) {
        (self.fast, self.slow)
    }
}

/// Tracks the fast optimizer state `I` and the number of steps since [`Lookahead`] last synchronized the
/// parameters. Paths in `I` start with `$.fast_state`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ryft_macros::Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct LookaheadState<P: Parameter, I: Parameterized<P>> {
    /// State of the fast optimizer.
    fast_state: I,

    /// Number of fast steps since the last synchronization as a rank-0 `i32` array.
    steps_since_synchronization: P,
}

impl<P: Parameter, I: Parameterized<P>> LookaheadState<P, I> {
    /// Returns the state of the fast optimizer.
    #[inline]
    pub fn fast_state(&self) -> &I {
        &self.fast_state
    }

    /// Returns the number of fast steps since the last synchronization as a rank-0 `i32` array. Each synchronization
    /// resets this count to zero.
    #[inline]
    pub fn steps_since_synchronization(&self) -> &P {
        &self.steps_since_synchronization
    }
}

/// Synchronizes the fast and slow parameters in [`LookaheadParameters`] every `k` steps following [Zhang et al.
/// (2019)](https://arxiv.org/abs/1907.08610).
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
/// Apply `(φₜ − φₜ₋₁, ψₜ − ψₜ₋₁)` with [`apply_updates`](crate::Optimizable::apply_updates). Each pair of updates
/// uses `f64` if either parameter or the fast update uses `f64` and `f32` otherwise. This keeps both
/// differences from the common synchronization point in the same precision until you apply them.
///
/// Synchronization is subject to rounding. For example, moving from `1e8f32` to `1` takes an additive update that
/// rounds to `−1e8`, so the result is zero. Use wider storage if the two scales are far apart. Different storage
/// types can also round the target differently. At weight zero the slow values stay fixed, and at weight one the
/// fast optimizer's update is applied directly. The slow target then uses the result rounded to fast storage.
///
/// By default the fast optimizer keeps its state across synchronizations. Enable [`Self::with_reset_state`] to restart
/// it at the synchronized parameters, which matters for optimizers that store the initial parameters in their state.
///
/// [`Optimizer`] requires the gradients, parameters and updates to share one structure. Lookahead takes gradients for
/// the fast parameters alone and returns updates for both sets, so it provides its own [`Self::initialize`] and
/// [`Self::update`]. It can wrap a [`Chain`](crate::Chain) but cannot be a link in one.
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
    pub fn new(fast_optimizer: O, synchronization_period: usize, slow_step_size: f64) -> Result<Self, OptimizerError> {
        if synchronization_period == 0 || i32::try_from(synchronization_period).is_err() {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!(
                    "`synchronization_period` must be in `[1, {}]` but got `{synchronization_period}`",
                    i32::MAX,
                ),
            });
        }
        validate_finite("slow_step_size", slow_step_size)?;
        Ok(Self { fast_optimizer, synchronization_period, slow_step_size, reset_state: false })
    }

    /// Restarts the fast optimizer at the synchronized parameters when `reset_state` is `true`. The wrapper then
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

    /// Initializes the fast optimizer at the fast parameters and sets the count of steps since synchronization to zero.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::StructureMismatch`] if the fast parameters have no leaves. Errors from initializing
    /// the fast optimizer or creating the counter also propagate.
    pub fn initialize<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &LookaheadParameters<P, S>,
    ) -> Result<LookaheadState<P, O::State<S>>, OptimizerError>
    where
        O: Optimizer<P>,
    {
        Ok(LookaheadState {
            fast_state: self.fast_optimizer.initialize(&parameters.fast)?,
            steps_since_synchronization: initial_count("Lookahead", &parameters.fast)?,
        })
    }

    /// Computes updates for both sets of parameters from the gradients at the fast parameters and returns the next
    /// state. Slow updates are zero between synchronizations. Call [`apply_updates`](crate::Optimizable::apply_updates)
    /// on the pair before taking the next step.
    ///
    /// # Parameters
    ///
    ///   - `gradients`: Gradients at the fast parameters, with their structure.
    ///   - `state`: State returned by [`Self::initialize`] or by the previous update.
    ///   - `parameters`: Current pair of fast and slow parameters.
    ///   - `arguments`: Additional inputs for the fast optimizer, evaluated at the fast parameters.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::StructureMismatch`] for mismatched paths or shapes. Returns
    /// [`OptimizerError::InvalidConfiguration`] if any update or parameter has an unsupported data type. Errors from
    /// the fast optimizer, including reinitialization when enabled, and from array operations also propagate.
    #[allow(clippy::type_complexity)]
    pub fn update<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        gradients: S,
        state: LookaheadState<P, O::State<S>>,
        parameters: &LookaheadParameters<P, S>,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(LookaheadParameters<P, S>, LookaheadState<P, O::State<S>>), OptimizerError>
    where
        O: Optimizer<P>,
    {
        let paths = gradients.parameter_paths().collect::<Vec<_>>();
        validate_structure("fast", &paths, &parameters.fast)?;
        validate_structure("slow", &paths, &parameters.slow)?;

        let LookaheadState { fast_state, steps_since_synchronization } = state;
        let (updates, fast_state) = self.fast_optimizer.update(gradients, fast_state, &parameters.fast, arguments)?;
        validate_structure("fast_updates", &paths, &updates)?;

        let count = steps_since_synchronization.increment_count()?;
        let synchronize = count
            .compare(&count.fill_like(self.synchronization_period as i32)?, ComparisonDirection::GreaterThanOrEqual)?;
        let steps_since_synchronization = synchronize.select(&count.fill_like(0i32)?, &count)?;

        let structure = updates.parameter_structure();
        let mut fast_updates = Vec::with_capacity(paths.len());
        let mut slow_updates = Vec::with_capacity(paths.len());
        let mut reset_parameters = self.reset_state.then(|| Vec::with_capacity(paths.len()));
        let pairs = updates.into_parameters().zip(parameters.fast.parameters()).zip(parameters.slow.parameters());
        for (path, ((update, fast), slow)) in paths.iter().zip(pairs) {
            let fast_type = promote_pair(path, ("fast parameter", fast), ("fast update", &update))?;
            let slow_type = promote_pair(path, ("slow parameter", slow), ("fast update", &update))?;
            let precision =
                if fast_type == DataType::F64 || slow_type == DataType::F64 { DataType::F64 } else { DataType::F32 };
            let current_fast = fast.convert_to(precision)?;
            let current_slow = slow.convert_to(precision)?;
            let update = update.convert_to(precision)?;

            // Do not round a fixed endpoint through the other parameter's storage type or multiply an unused
            // proposal by zero. With unit weight the fast optimizer already supplies the desired update.
            let zero = current_slow.fill_like(0f64)?;
            let (fast_at_synchronization, slow_at_synchronization) = if self.slow_step_size == 0.0 {
                (Sub::sub(&current_slow, &current_fast)?, zero.clone())
            } else if self.slow_step_size == 1.0 {
                let target = apply_update(path, fast, &update)?.convert_to(precision)?;
                (update.clone(), Sub::sub(&target, &current_slow)?)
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

                // Round both differences from a common target so rounding ties agree in equal storage types.
                let target = Add::add(start, &delta)?.convert_to(fast.r#type().data_type())?;
                let target = target.convert_to(slow.r#type().data_type())?.convert_to(precision)?;
                (Sub::sub(&target, &current_fast)?, Sub::sub(&target, &current_slow)?)
            };
            let fast_update = synchronize.select(&fast_at_synchronization, &update)?;
            let slow_update = synchronize.select(&slow_at_synchronization, &zero)?;

            if let Some(reset_parameters) = &mut reset_parameters {
                reset_parameters.push(apply_update(path, fast, &fast_update)?);
            }
            fast_updates.push(fast_update);
            slow_updates.push(slow_update);
        }

        let fast_state = if let Some(reset_parameters) = reset_parameters {
            let current_state = fast_state.named_parameters().map(|(path, value)| (path, value.clone())).collect();
            let parameters = S::from_parameters(parameters.fast.parameter_structure(), reset_parameters)?;

            // Some optimizers retain their initial parameters. Reset them at the point the caller will reach.
            let initial_state = self.fast_optimizer.initialize(&parameters)?;
            select_structure("fast_state", &synchronize, initial_state, current_state)?
        } else {
            fast_state
        };

        let updates = LookaheadParameters::new(
            S::from_parameters(structure.clone(), fast_updates)?,
            S::from_parameters(structure, slow_updates)?,
        );
        Ok((updates, LookaheadState { fast_state, steps_since_synchronization }))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, bf16};

    use crate::tests::{
        ArgumentProbe, PARITY_GRADIENTS, PARITY_PARAMETERS, assert_parity, parity_elements, parity_parameters,
    };
    use crate::wrappers::schedule_free::ScheduleFree;
    use crate::{Adam, Optimizable, Scale, ScaleBySchedule, Trace};

    use super::*;

    #[test]
    fn test_lookahead_parameters_new() {
        let parameters = LookaheadParameters::<Array, _>::new(
            vec![Array::scalar(1.0f32).unwrap()],
            vec![Array::scalar(2.0f32).unwrap()],
        );
        assert_eq!(parameters.fast(), &vec![Array::scalar(1.0f32).unwrap()]);
        assert_eq!(parameters.slow(), &vec![Array::scalar(2.0f32).unwrap()]);
        assert_eq!(
            parameters.named_parameters().map(|(path, _)| path.to_string()).collect::<Vec<_>>(),
            vec!["$.fast[0]", "$.slow[0]"],
        );
        assert_eq!(
            parameters.into_parts(),
            (vec![Array::scalar(1.0f32).unwrap()], vec![Array::scalar(2.0f32).unwrap()]),
        );
    }

    #[test]
    fn test_lookahead_parameters_synchronized() {
        let parameters = LookaheadParameters::<Array, _>::synchronized(vec![Array::scalar(1.0f32).unwrap()]);
        assert_eq!(parameters.fast(), parameters.slow());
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
                if message == "`synchronization_period` must be in `[1, 2147483647]` but got `0`",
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
        let parameters = LookaheadParameters::synchronized(vec![Array::scalar(1.0f32).unwrap()]);
        let gradients = vec![Array::scalar(1.0f32).unwrap()];
        let arguments = UpdateArguments::new();
        let state = optimizer.initialize(&parameters).unwrap();
        let (_, state) = optimizer.update(gradients.clone(), state, &parameters, &arguments).unwrap();
        assert_eq!(state.fast_state().count(), &Array::scalar(1i32).unwrap());
        let (_, state) = optimizer.update(gradients, state, &parameters, &arguments).unwrap();
        assert_eq!(state.fast_state().count(), &Array::scalar(0i32).unwrap());
    }

    #[test]
    fn test_lookahead_with_reset_state_at_synchronized_parameters() {
        let optimizer = Lookahead::new(ScheduleFree::sgd(1.0), 1, 0.5).unwrap().with_reset_state(true);
        let parameters = LookaheadParameters::synchronized(Array::scalar(1.0f32).unwrap());
        let state = optimizer.initialize(&parameters).unwrap();
        let gradient = Array::scalar(1.0f32).unwrap();
        let arguments = UpdateArguments::new();

        let (updates, state) = optimizer.update(gradient.clone(), state, &parameters, &arguments).unwrap();
        let parameters = parameters.apply_updates(updates).unwrap();
        assert_eq!(state.fast_state().z(), &Array::scalar(0.5f32).unwrap());
        assert_eq!(state, optimizer.initialize(&parameters).unwrap());

        let (updates, _) = optimizer.update(gradient, state, &parameters, &arguments).unwrap();
        let parameters = parameters.apply_updates(updates).unwrap();
        assert_eq!(parameters.fast(), &Array::scalar(0f32).unwrap());
    }

    #[test]
    fn test_lookahead_initialize() {
        let optimizer = Lookahead::new(Trace::new(0.9).unwrap(), 2, 0.5).unwrap();
        let parameters = LookaheadParameters::synchronized(vec![Array::scalar(1.0f32).unwrap()]);
        let state = optimizer.initialize(&parameters).unwrap();
        assert_eq!(
            state.named_parameters().map(|(path, _)| path.to_string()).collect::<Vec<_>>(),
            vec!["$.fast_state.trace[0]", "$.steps_since_synchronization"],
        );
    }

    #[test]
    fn test_lookahead_update() {
        // From `φ = ψ = 1`, the first fast update of `-1` gives `φ = 0` and leaves `ψ = 1`. The next fast proposal is
        // `-1`. Halfway from `1` to `-1` is `0`, so synchronizing moves the slow parameters by `-1` and the fast
        // parameters by `0`.
        let optimizer = Lookahead::new(Scale::new(-1.0).unwrap(), 2, 0.5).unwrap();
        let parameters = LookaheadParameters::synchronized(vec![Array::scalar(1.0f32).unwrap()]);
        let gradients = vec![Array::scalar(1.0f32).unwrap()];
        let arguments = UpdateArguments::new();
        let state = optimizer.initialize(&parameters).unwrap();

        let (updates, state) = optimizer.update(gradients.clone(), state, &parameters, &arguments).unwrap();
        assert_eq!(
            updates,
            LookaheadParameters::new(vec![Array::scalar(-1.0f32).unwrap()], vec![Array::scalar(0.0f32).unwrap()]),
        );
        assert_eq!(state.steps_since_synchronization(), &Array::scalar(1i32).unwrap());
        let parameters = parameters.apply_updates(updates).unwrap();

        let (updates, state) = optimizer.update(gradients, state, &parameters, &arguments).unwrap();
        assert_eq!(
            updates,
            LookaheadParameters::new(vec![Array::scalar(0.0f32).unwrap()], vec![Array::scalar(-1.0f32).unwrap()]),
        );
        assert_eq!(state.steps_since_synchronization(), &Array::scalar(0i32).unwrap());
        let parameters = parameters.apply_updates(updates).unwrap();
        assert_eq!(parameters, LookaheadParameters::synchronized(vec![Array::scalar(0.0f32).unwrap()]));
    }

    #[test]
    fn test_lookahead_update_mismatched_parameters() {
        let optimizer = Lookahead::new(Scale::new(1.0).unwrap(), 1, 0.5).unwrap();
        let parameters = LookaheadParameters::new(vec![Array::scalar(1f32).unwrap()], vec![]);
        let state = optimizer.initialize(&parameters).unwrap();
        let arguments = UpdateArguments::new();

        assert!(matches!(
            optimizer.update(Vec::new(), state.clone(), &parameters, &arguments),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the leaf count of `fast` to be 0 but got 1",
        ));
        assert!(matches!(
            optimizer.update(parameters.fast().clone(), state, &parameters, &arguments),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the leaf count of `slow` to be 1 but got 0",
        ));
    }

    #[test]
    fn test_lookahead_update_mismatched_fast_update_shape() {
        struct ReshapeUpdate;

        impl<P: OptimizerValue> Optimizer<P> for ReshapeUpdate {
            type State<S: Parameterized<P>> = ();

            fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<(), OptimizerError> {
                let _ = parameters;
                Ok(())
            }

            fn update<S: Parameterized<P>>(
                &self,
                mut gradients: S,
                state: (),
                parameters: &S,
                arguments: &UpdateArguments<'_, P, S>,
            ) -> Result<(S, ()), OptimizerError> {
                let _ = (state, parameters, arguments);
                for gradient in gradients.parameters_mut() {
                    *gradient = gradient.reshape([1])?;
                }
                Ok((gradients, ()))
            }
        }

        let optimizer = Lookahead::new(ReshapeUpdate, 1, 0.5).unwrap();
        let parameter = Array::scalar(1f32).unwrap();
        let parameters = LookaheadParameters::synchronized(parameter.clone());
        let state = optimizer.initialize(&parameters).unwrap();
        assert!(matches!(
            optimizer.update(parameter, state, &parameters, &UpdateArguments::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the fast update at `$` to have shape `[]` but got `[1]`",
        ));
    }

    #[test]
    fn test_lookahead_update_mixed_precision() {
        let optimizer = Lookahead::new(Scale::new(1.0).unwrap(), 1, 0.5).unwrap();
        let parameters = LookaheadParameters::synchronized((
            Array::scalar(bf16::from_f32(1.0)).unwrap(),
            Array::scalar(16_777_216f64).unwrap(),
        ));
        let gradients = (Array::scalar(0.00782f32).unwrap(), Array::scalar(1f32).unwrap());
        let state = optimizer.initialize(&parameters).unwrap();

        let (updates, _) = optimizer.update(gradients, state, &parameters, &UpdateArguments::new()).unwrap();
        let parameters = parameters.apply_updates(updates).unwrap();
        assert_eq!(parameters.fast(), parameters.slow());
        assert_eq!(
            parameters.fast(),
            &(Array::scalar(bf16::from_f32(1.0078125)).unwrap(), Array::scalar(16_777_216.5f64).unwrap()),
        );
    }

    #[test]
    fn test_lookahead_update_interpolation() {
        let optimizer = Lookahead::new(Scale::new(1.0).unwrap(), 1, 0.5).unwrap();
        let parameters = LookaheadParameters::new(Array::scalar(2e38f32).unwrap(), Array::scalar(-2e38f32).unwrap());
        let state = optimizer.initialize(&parameters).unwrap();
        let zero = Array::scalar(0f32).unwrap();
        let (updates, _) = optimizer.update(zero.clone(), state, &parameters, &UpdateArguments::new()).unwrap();
        assert_eq!(parameters.apply_updates(updates).unwrap(), LookaheadParameters::synchronized(zero.clone()));

        // Weighting the two endpoints separately would move this stationary parameter by one ulp.
        let parameters = LookaheadParameters::synchronized(Array::scalar(1.5f32).unwrap());
        let optimizer = Lookahead::new(Scale::new(1.0).unwrap(), 1, 0.1).unwrap();
        let state = optimizer.initialize(&parameters).unwrap();
        let (updates, _) = optimizer.update(zero.clone(), state, &parameters, &UpdateArguments::new()).unwrap();
        assert_eq!(updates, LookaheadParameters::synchronized(zero));
    }

    #[test]
    fn test_lookahead_update_slow_step_size() {
        // A zero weight must ignore an infinite proposal. The other cases start at `8` with a fast proposal of `4`.
        let parameters = LookaheadParameters::new(Array::scalar(2f32).unwrap(), Array::scalar(8f32).unwrap());
        for (weight, gradient, target) in [(0.0, f32::INFINITY, 8f32), (0.75, 2.0, 5.0), (1.0, 2.0, 4.0)] {
            let optimizer = Lookahead::new(Scale::new(1.0).unwrap(), 1, weight).unwrap();
            let state = optimizer.initialize(&parameters).unwrap();
            let gradient = Array::scalar(gradient).unwrap();
            let (updates, _) = optimizer.update(gradient, state, &parameters, &UpdateArguments::new()).unwrap();
            assert_eq!(
                parameters.clone().apply_updates(updates),
                Ok(LookaheadParameters::synchronized(Array::scalar(target).unwrap())),
            );
        }
    }

    #[test]
    fn test_lookahead_update_mixed_precision_endpoints() {
        // The slow value has no exact representation in the fast storage type.
        let wide = Array::scalar(1.001f32).unwrap();
        let narrow = Array::scalar(bf16::from_f32(1.0)).unwrap();
        let parameters = LookaheadParameters::new(narrow.clone(), wide.clone());
        let optimizer = Lookahead::new(Scale::new(1.0).unwrap(), 1, 0.0).unwrap();
        let state = optimizer.initialize(&parameters).unwrap();
        let (updates, _) = optimizer.update(wide.clone(), state, &parameters, &UpdateArguments::new()).unwrap();
        assert_eq!(parameters.clone().apply_updates(updates), Ok(parameters));

        // Reversing the roles, a unit weight must retain the entire fast proposal.
        let parameters = LookaheadParameters::new(wide, narrow.clone());
        let optimizer = Lookahead::new(Scale::new(1.0).unwrap(), 1, 1.0).unwrap();
        let state = optimizer.initialize(&parameters).unwrap();
        let gradient = Array::scalar(0f32).unwrap();
        let (updates, _) = optimizer.update(gradient, state, &parameters, &UpdateArguments::new()).unwrap();
        assert_eq!(parameters.clone().apply_updates(updates), Ok(parameters));

        // Adding `0.003` to `1` rounds back to `1` in the fast storage type. The slow value should follow it.
        let parameters = LookaheadParameters::new(narrow, Array::scalar(1f32).unwrap());
        let state = optimizer.initialize(&parameters).unwrap();
        let gradient = Array::scalar(0.003f32).unwrap();
        let (updates, _) = optimizer.update(gradient, state, &parameters, &UpdateArguments::new()).unwrap();
        assert_eq!(parameters.clone().apply_updates(updates), Ok(parameters));
    }

    #[test]
    fn test_lookahead_update_non_finite_before_synchronization() {
        let optimizer = Lookahead::new(Scale::new(1.0).unwrap(), 2, 0.5).unwrap();
        let parameters = LookaheadParameters::synchronized(Array::scalar(1f32).unwrap());
        let state = optimizer.initialize(&parameters).unwrap();

        let (updates, _) = optimizer
            .update(Array::scalar(f32::INFINITY).unwrap(), state, &parameters, &UpdateArguments::new())
            .unwrap();
        assert_eq!(updates.fast(), &Array::scalar(f32::INFINITY).unwrap());
        assert_eq!(updates.slow(), &Array::scalar(0f32).unwrap());
    }

    #[test]
    fn test_lookahead_update_arguments() {
        // The probe combines the supplied arguments with the fast parameter to give `10 + 0.5 + 1 = 11.5`.
        let optimizer = Lookahead::new(ArgumentProbe, 2, 0.5).unwrap();
        let parameters =
            LookaheadParameters::new(vec![Array::scalar(1.0f32).unwrap()], vec![Array::scalar(5.0f32).unwrap()]);
        let value = Array::scalar(0.5f32).unwrap();
        let argument_gradients = vec![Array::scalar(10.0f32).unwrap()];
        let arguments = UpdateArguments::new()
            .with_value(&value)
            .with_gradients(&argument_gradients)
            .with_objective(&|parameters| Ok(parameters[0].clone()));
        let state = optimizer.initialize(&parameters).unwrap();
        let gradients = vec![Array::scalar(1.0f32).unwrap()];
        let (updates, _) = optimizer.update(gradients, state, &parameters, &arguments).unwrap();
        assert_eq!(updates.fast(), &vec![Array::scalar(11.5f32).unwrap()]);
    }

    #[test]
    fn test_lookahead_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.lookahead(optax.adam(0.1), sync_period=2, slow_step_size=0.5, reset_state=False)`,
        // from `optax.LookaheadParams.init_synced(PARITY_PARAMETERS)`. Every row holds the updates of the fast
        // parameters followed by those of the slow parameters.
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

        // Optax 9ecde04b: the same call with `reset_state=True`, which restarts Adam after every synchronization.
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
            let mut parameters = LookaheadParameters::synchronized(parity_parameters(&PARITY_PARAMETERS));
            let mut state = optimizer.initialize(&parameters).unwrap();
            let mut updates = Vec::new();
            for gradients in &PARITY_GRADIENTS {
                let (step_updates, next_state) = optimizer
                    .update(parity_parameters(gradients), state, &parameters, &UpdateArguments::new())
                    .unwrap();
                let mut row = parity_elements(step_updates.fast());
                row.extend(parity_elements(step_updates.slow()));
                updates.push(row);
                parameters = parameters.apply_updates(step_updates).unwrap();
                state = next_state;
            }
            assert_parity(&updates, &expected);
        }
    }
}
