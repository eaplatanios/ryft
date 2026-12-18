//! Change the learning rate between updates without rebuilding the optimizer or losing its state.
//!
//! Use [`InjectLearningRateState::with_learning_rate`] to set the rate for the next step. If you supply a [`Schedule`]
//! instead, the schedule sets the rate on every step and the state records the value used. The other hyperparameters of
//! the transformation stay fixed at the host values you supplied at construction.

use ryft_core::{Mul, Neg, Parameter, Parameterized};

use crate::macros::parameterized_state;
use crate::{
    Optimizer, OptimizerError, OptimizerValue, Schedule, UpdateArguments, ValidationSource, convert_to,
    increment_count, initial_count, statistic_data_type, validate_finite_f32, validate_scalar,
};

// TODO(eaplatanios): Review this module.

parameterized_state! {
    /// The step count and learning rate of [`InjectLearningRate`] alongside the inner optimizer state `S`. Paths in `S`
    /// start with `$.inner_state`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct InjectLearningRateState<P, S> with family InjectLearningRateStateFamily {
        /// Number of completed updates as a rank-0 `i32` array.
        count: P,

        /// Rank-0 learning rate, initially the value at step zero. Each scheduled update replaces it with the rate used
        /// for that step.
        learning_rate: P,

        /// State of the wrapped optimizer.
        inner_state: S,
    }
}

impl<P: Parameter, S> InjectLearningRateState<P, S> {
    /// Returns the state with a new `learning_rate`, preserving the step count and inner state. [`InjectLearningRate`]
    /// uses this rate from the next update onward unless a schedule overrides it.
    ///
    /// Supply a rank-0 floating-point array such as `Array::scalar(0.01f32)`. The optimizer checks the rank and data
    /// type when it uses the rate. Match the current rate's data type and placement to reuse a compiled step.
    /// Changing either can require a new compilation.
    #[inline]
    pub fn with_learning_rate(mut self, learning_rate: P) -> Self {
        self.learning_rate = learning_rate;
        self
    }

    /// Returns the number of completed updates as a rank-0 `i32` array.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the stored rank-0 learning rate. For a schedule, this is the rate used on the last update or the initial
    /// rate before the first update.
    #[inline]
    pub fn learning_rate(&self) -> &P {
        &self.learning_rate
    }

    /// Returns the state of the wrapped optimizer.
    #[inline]
    pub fn inner_state(&self) -> &S {
        &self.inner_state
    }
}

/// Multiplies each inner update by the negative learning rate and preserves its data type. Supply an unscaled
/// transformation such as [`ScaleByAdam`](crate::ScaleByAdam). Optimizers such as [`Adam`](crate::Adam) and
/// [`AdamW`](crate::AdamW) already apply a negative learning rate, so wrapping them reverses the update direction
/// and multiplies their learning rate by the injected rate.
///
/// [`Optimizer::initialize`] stores the rate at count zero. Built-in schedules and fixed rates produce a rank-0 `f32`
/// array. With [`Self::new`], each update reads the rate from the state, so you can change it with
/// [`InjectLearningRateState::with_learning_rate`]. With [`Self::scheduled`], each update evaluates a [`Schedule`] at
/// the number of completed steps and replaces the stored rate.
///
/// # Examples
///
/// Compose the unscaled Adam transformation with AdamW's default weight decay of `1e-4`, then lower the learning
/// rate to `5e-4` through the state.
///
/// ```rust
/// use ryft_core::Array;
/// use ryft_optimizers::{
///     AdamW, AddDecayedWeights, Chain, InjectLearningRate, Optimizer, OptimizerError, ScaleByAdam, UpdateArguments,
/// };
///
/// # fn main() -> Result<(), OptimizerError> {
/// let direction = Chain::new(ScaleByAdam::new(), AddDecayedWeights::new(1e-4)?);
/// let optimizer = InjectLearningRate::new(direction, 1e-3)?;
/// let parameter = Array::scalar(1f32)?;
/// let state = optimizer.initialize(&parameter)?.with_learning_rate(Array::scalar(5e-4f32)?);
/// let gradient = Array::scalar(1f32)?;
/// let arguments = UpdateArguments::new();
/// let (update, _) = optimizer.update(gradient.clone(), state, &parameter, &arguments)?;
///
/// let adamw = AdamW::new(5e-4);
/// let (expected, _) = adamw.update(gradient, adamw.initialize(&parameter)?, &parameter, &arguments)?;
/// assert_eq!(update, expected);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct InjectLearningRate<O, Sc: Schedule = f64> {
    /// Optimizer whose updates are scaled by the negated learning rate.
    inner: O,

    /// Initial rate for manual adjustments or the schedule that supplies the rate at each step.
    learning_rate: Sc,

    /// Whether to recompute the rate from the schedule on each step.
    scheduled: bool,
}

impl<O> InjectLearningRate<O> {
    /// Creates an optimizer that multiplies each update from `inner` by the negative of the stored rate. The rate
    /// starts at `learning_rate` and stays there until you change it with
    /// [`InjectLearningRateState::with_learning_rate`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if `learning_rate` fails to stay finite in `f32`.
    pub fn new(inner: O, learning_rate: f64) -> Result<Self, OptimizerError> {
        validate_finite_f32("learning_rate", learning_rate)?;
        Ok(Self { inner, learning_rate, scheduled: false })
    }
}

impl<O, Sc: Schedule> InjectLearningRate<O, Sc> {
    /// Creates an optimizer that evaluates the `learning_rate` schedule at the number of completed updates, starting at
    /// zero. Each step multiplies the updates from `inner` by the negative of that rate and stores the rate in the
    /// state, overriding any manual change.
    #[inline]
    pub fn scheduled(inner: O, learning_rate: Sc) -> Self {
        Self { inner, learning_rate, scheduled: true }
    }

    /// Returns the optimizer that produces the unscaled updates.
    #[inline]
    pub fn inner(&self) -> &O {
        &self.inner
    }

    /// Returns the initial learning rate or the configured schedule. For the rate stored in the state, use
    /// [`InjectLearningRateState::learning_rate`].
    #[inline]
    pub fn learning_rate(&self) -> &Sc {
        &self.learning_rate
    }

    /// Returns whether a schedule supplies the rate at every step.
    #[inline]
    pub fn is_scheduled(&self) -> bool {
        self.scheduled
    }
}

impl<P: OptimizerValue, O: Optimizer<P>, Sc: Schedule> Optimizer<P> for InjectLearningRate<O, Sc> {
    type State<S: Parameterized<P>> = InjectLearningRateState<P, O::State<S>>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let count = initial_count("InjectLearningRate", parameters)?;
        let learning_rate = self.learning_rate.value(&count)?;
        validate_scalar("learning_rate", &learning_rate, ValidationSource::Input)?;
        Ok(InjectLearningRateState { learning_rate, count, inner_state: self.inner.initialize(parameters)? })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let InjectLearningRateState { count, learning_rate, inner_state } = state;
        let next_count = increment_count(&count)?;
        let learning_rate = if self.scheduled { self.learning_rate.value(&count)? } else { learning_rate };
        validate_scalar("learning_rate", &learning_rate, ValidationSource::Input)?;

        let (updates, inner_state) = self.inner.update(gradients, inner_state, parameters, arguments)?;
        let factor = Neg::neg(&learning_rate)?;
        let structure = updates.parameter_structure();
        let updates = updates
            .into_parameters()
            .map(|update| {
                let data_type = update.r#type().data_type();
                let statistic_type = statistic_data_type(data_type);
                let update = Mul::mul(&convert_to(&factor, statistic_type)?, &convert_to(&update, statistic_type)?)?;
                Ok(convert_to(&update, data_type)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;

        let state = InjectLearningRateState { count: next_count, learning_rate, inner_state };
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::Array;

    use crate::tests::{
        ArgumentProbe, PARITY_GRADIENTS, PARITY_PARAMETERS, VectorSchedule, assert_parity, parity_elements,
        parity_parameters, parity_updates, state_paths, vector_updates,
    };
    use crate::wrappers::tests::argument_probe_update;
    use crate::{LinearSchedule, Scale, ScaleByAdam, Trace};

    use super::*;

    #[test]
    fn test_inject_learning_rate_state_with_learning_rate() {
        // Changing the learning rate must keep the trace from the first step.
        let optimizer = InjectLearningRate::new(Trace::new(0.5).unwrap(), 0.5).unwrap();
        let parameter = Array::scalar(0f32).unwrap();
        let arguments = UpdateArguments::new();
        let state = optimizer.initialize(&parameter).unwrap();
        assert_eq!(state.learning_rate(), &Array::scalar(0.5f32).unwrap());
        let (update, state) = optimizer.update(Array::scalar(2f32).unwrap(), state, &parameter, &arguments).unwrap();
        assert_eq!(update, Array::scalar(-1f32).unwrap());

        let state = state.with_learning_rate(Array::scalar(0.25f32).unwrap());
        let (update, state) = optimizer.update(Array::scalar(1f32).unwrap(), state, &parameter, &arguments).unwrap();
        assert_eq!(update, Array::scalar(-0.5f32).unwrap());
        assert_eq!(state.inner_state().trace(), &Array::scalar(2f32).unwrap());
        assert_eq!(state.learning_rate(), &Array::scalar(0.25f32).unwrap());
        assert_eq!(state.count(), &Array::scalar(2i32).unwrap());
    }

    #[test]
    fn test_inject_learning_rate_new() {
        let optimizer = InjectLearningRate::new(Scale::new(2.0).unwrap(), 0.1).unwrap();
        assert_eq!(optimizer.inner(), &Scale::new(2.0).unwrap());
        assert_eq!(optimizer.learning_rate(), &0.1);
        assert!(!optimizer.is_scheduled());
        assert!(matches!(
            InjectLearningRate::new(Scale::new(2.0).unwrap(), f64::INFINITY),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`learning_rate` must be finite but got `inf`",
        ));
        assert!(matches!(
            InjectLearningRate::new(Scale::new(2.0).unwrap(), 1e40),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == format!("`learning_rate` must be finite in `f32` but got `{}`", 1e40),
        ));
    }

    #[test]
    fn test_inject_learning_rate_scheduled() {
        // The rate falls from `1` to `0.5` over two steps. A gradient of `2` should give updates of `-2`, `-1.5` and
        // `-1` even if we change the rate in the state.
        let schedule = LinearSchedule::new(1.0, 0.5, 2).unwrap();
        let optimizer = InjectLearningRate::scheduled(Scale::new(1.0).unwrap(), schedule.clone());
        assert_eq!(optimizer.learning_rate(), &schedule);
        assert!(optimizer.is_scheduled());
        assert_eq!(
            vector_updates(&optimizer, &[0.0], &[&[2.0], &[2.0], &[2.0]]),
            vec![vec![-2.0], vec![-1.5], vec![-1.0]],
        );

        let parameter = Array::scalar(2f32).unwrap();
        let state = optimizer.initialize(&parameter).unwrap().with_learning_rate(Array::scalar(10f32).unwrap());
        let (update, state) = optimizer.update(parameter.clone(), state, &parameter, &UpdateArguments::new()).unwrap();
        assert_eq!(update, Array::scalar(-2f32).unwrap());
        assert_eq!(state.learning_rate(), &Array::scalar(1.0f32).unwrap());
    }

    #[test]
    fn test_inject_learning_rate_initialize() {
        let optimizer = InjectLearningRate::new(Trace::new(0.9).unwrap(), 0.1).unwrap();
        assert_eq!(
            state_paths(&optimizer),
            vec!["$.count", "$.learning_rate", "$.inner_state.trace[\"bias\"]", "$.inner_state.trace[\"weights\"]"],
        );
    }

    #[test]
    fn test_inject_learning_rate_initialize_invalid_schedule() {
        let optimizer = InjectLearningRate::scheduled(Trace::new(0.9).unwrap(), VectorSchedule);
        assert!(matches!(
            optimizer.initialize(&Array::scalar(1f32).unwrap()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected `learning_rate` to be a rank-0 signed floating-point array but got `f32[1]`",
        ));
    }

    #[test]
    fn test_inject_learning_rate_update() {
        // With `μ = 0.5`, gradients `2` and `1` both give a trace of `2`, so `η = 0.1` gives two updates of `-0.2`.
        let optimizer = InjectLearningRate::new(Trace::new(0.5).unwrap(), 0.1).unwrap();
        assert_eq!(vector_updates(&optimizer, &[0.0], &[&[2.0], &[1.0]]), vec![vec![-0.2], vec![-0.2]]);
    }

    #[test]
    fn test_inject_learning_rate_update_invalid_learning_rate() {
        let optimizer = InjectLearningRate::new(Scale::new(1.0).unwrap(), 0.5).unwrap();
        let parameters = Array::scalar(1f32).unwrap();
        let state = optimizer.initialize(&parameters).unwrap();
        let arguments = UpdateArguments::new();

        // A vector rate would broadcast a scalar update to a vector.
        let vector = state.clone().with_learning_rate(Array::vector(vec![0.5f32, 1.0]).unwrap());
        assert!(matches!(
            optimizer.update(parameters.clone(), vector, &parameters, &arguments),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected `learning_rate` to be a rank-0 signed floating-point array but got `f32[2]`",
        ));

        let integer = state.with_learning_rate(Array::scalar(1i32).unwrap());
        assert!(matches!(
            optimizer.update(parameters.clone(), integer, &parameters, &arguments),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected `learning_rate` to be a rank-0 signed floating-point array but got `i32[]`",
        ));
    }

    #[test]
    fn test_inject_learning_rate_update_arguments() {
        let optimizer = InjectLearningRate::new(ArgumentProbe, 1.0).unwrap();
        assert_eq!(argument_probe_update(&optimizer), Array::scalar(-11.5f32).unwrap());
    }

    #[test]
    fn test_inject_learning_rate_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.inject_hyperparams(optax.adam)(learning_rate=0.1)`.
        const INJECTED: [[f32; 9]; 4] = [
            [-0.099999994, 0.099999994, -0.1, -0.1, 0.099999994, -0.099999994, 0.1, -0.1, 0.1],
            [
                -0.026633611,
                -0.016273169,
                -0.08710609,
                -0.09321765,
                -0.049418814,
                0.036610227,
                0.040021718,
                -0.034560464,
                0.020361902,
            ],
            [
                -0.06705026,
                0.007051412,
                -0.022722585,
                -0.04798055,
                -0.047713857,
                -0.02538181,
                -0.015380639,
                -0.05955385,
                0.024689557,
            ],
            [
                -0.077375494,
                -0.018475022,
                0.026138041,
                -0.050512947,
                0.011251303,
                -0.02529612,
                0.03490451,
                -0.06336529,
                -0.004276451,
            ],
        ];

        let optimizer = InjectLearningRate::new(ScaleByAdam::new(), 0.1).unwrap();
        assert_parity(&parity_updates(&optimizer), &INJECTED);

        // Optax 9ecde04b: `optax.inject_hyperparams(optax.sgd)(learning_rate=optax.linear_schedule(0.1, 0.01, 3))`,
        // whose state records the learning rates `0.1`, `0.07`, `0.04`, and `0.01` after the four steps.
        const SCHEDULED: [[f32; 9]; 4] = [
            [
                -0.010000001,
                0.020000001,
                -0.030000001,
                -0.040000003,
                0.010000001,
                -0.020000001,
                0.030000001,
                -0.05,
                0.060000002,
            ],
            [0.0035, -0.0175, -0.007, -0.014, -0.021000002, 0.028, -0.007, 0.014, -0.0245],
            [-0.012, 0.004, 0.008, 0.006, -0.002, -0.018, -0.01, -0.016, 0.004],
            [-0.002, -0.0015, 0.0034999999, -0.001, 0.003, -0.0005, 0.0045, -0.002, -0.003],
        ];
        const LEARNING_RATES: [f32; 4] = [0.1, 0.07, 0.04, 0.01];

        let optimizer =
            InjectLearningRate::scheduled(Scale::new(1.0).unwrap(), LinearSchedule::new(0.1, 0.01, 3).unwrap());
        let parameters = parity_parameters(&PARITY_PARAMETERS);
        let mut state = optimizer.initialize(&parameters).unwrap();
        let mut updates = Vec::new();
        let mut learning_rates = Vec::new();
        for gradients in &PARITY_GRADIENTS {
            let (step_updates, next_state) =
                optimizer.update(parity_parameters(gradients), state, &parameters, &UpdateArguments::new()).unwrap();
            updates.push(parity_elements(&step_updates));
            learning_rates.push(next_state.learning_rate().elements::<f32>().unwrap()[0]);
            state = next_state;
        }
        assert_parity(&updates, &SCHEDULED);
        assert_parity(&[learning_rates], &[LEARNING_RATES]);
    }
}
