//! Accumulate updates across steps. [`ApplyEvery`] emits their sum at the end of each window.

use ryft_core::{Add, ComparisonDirection, Parameter, Parameterized};
use ryft_macros::Parameterized;

use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, UpdateContext, filled_statistics,
    initial_count, promote_pair, statistic_type, validate_parameters, validate_positive_count_limit,
    validate_statistics,
};

/// Tracks the update count and running sum for [`ApplyEvery`]. When the count returns to zero, the sum still contains
/// the update just emitted. The next call starts a fresh sum with the same structure `S` as the parameters.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ApplyEveryState<P: Parameter, S: Parameterized<P>> {
    /// Number of updates since the last emission as a rank-0 `i32` array.
    count: P,

    /// Sum of the updates in the current window, including the latest update.
    accumulated_updates: S,
}

impl<P: Parameter, S: Parameterized<P>> ApplyEveryState<P, S> {
    /// Returns the number of updates since the last emission as a rank-0 `i32` array.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the sum so far. When the count resets to zero, the sum stays available until the next update.
    #[inline]
    pub fn accumulated_updates(&self) -> &S {
        &self.accumulated_updates
    }
}

/// Returns the sum of each group of `k` updates and zeros on intervening steps. Earlier transformations in a
/// [`Chain`](crate::Chain) advance on every step. Use [`MultiSteps`](crate::MultiSteps) to advance the inner state
/// only once per group.
///
/// The running sum uses each parameter's [statistic data type](crate#numerics) for storage. The output has the data
/// type of the incoming update.
#[derive(Clone, Debug, PartialEq)]
pub struct ApplyEvery {
    /// Number of updates to sum before returning the result.
    every_k: usize,
}

impl ApplyEvery {
    /// Groups updates into windows of `every_k` steps and returns their sum on the last step of each window.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `every_k` is zero or greater than `i32::MAX`.
    #[inline]
    pub fn new(every_k: usize) -> Result<Self, OptimizerError> {
        validate_positive_count_limit("every_k", every_k)?;
        Ok(Self { every_k })
    }

    /// Returns the number of updates in each window.
    #[inline]
    pub fn every_k(&self) -> usize {
        self.every_k
    }
}

impl<P: OptimizerValue> Optimizer<P> for ApplyEvery {
    type State<S: Parameterized<P>> = ApplyEveryState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(ApplyEveryState {
            count: initial_count(self, parameters)?,
            accumulated_updates: filled_statistics(parameters, 0.0, None)?,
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
        validate_statistics("accumulated_updates", &paths, &state.accumulated_updates, parameters)?;

        let count = state.count.increment_count()?;
        let zero_count = state.count.fill_like(0i32)?;
        let reset = state.count.compare(&zero_count, ComparisonDirection::Equal)?;
        let emit = count.compare(&count.fill_like(self.every_k as i32)?, ComparisonDirection::GreaterThanOrEqual)?;

        let pairs = gradients.parameters_mut().zip(state.accumulated_updates.parameters_mut());
        for (path, (output, stored_accumulator)) in paths.iter().zip(pairs) {
            let data_type = output.r#type().data_type();
            let accumulator_type = stored_accumulator.r#type().data_type();
            let statistic_type =
                statistic_type(promote_pair(path, ("accumulated update", stored_accumulator), ("gradient", output))?);
            let gradient = output.convert_to(statistic_type)?;
            let zero = gradient.fill_like(0f64)?;
            let previous = reset.select(&zero, &stored_accumulator.convert_to(statistic_type)?)?;
            let sum = Add::add(&previous, &gradient)?;
            *output = emit.select(&sum, &zero)?.convert_to(data_type)?;
            *stored_accumulator = sum.convert_to(accumulator_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = ApplyEveryState {
            count: emit.select(&zero_count, &count)?,
            accumulated_updates: S::from_parameters(structure, state.accumulated_updates.into_parameters())?,
        };

        Ok((gradients, state))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::Array;

    use crate::tests::{assert_parity, parity_updates, state_paths, vector_updates};
    use crate::{Chain, Sgd};

    use super::*;

    #[test]
    fn test_apply_every_new() {
        assert_eq!(ApplyEvery::new(3).unwrap().every_k(), 3);
        assert!(matches!(
            ApplyEvery::new(0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`every_k` must be positive but got `0`",
        ));
    }

    #[test]
    fn test_apply_every_initialize() {
        assert_eq!(
            state_paths(&ApplyEvery::new(2).unwrap()),
            vec!["$.count", "$.accumulated_updates[\"bias\"]", "$.accumulated_updates[\"weights\"]"],
        );
    }

    #[test]
    fn test_apply_every_update() {
        let optimizer = ApplyEvery::new(2).unwrap();
        let parameter = Array::scalar(0f64).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();
        assert_eq!(state.accumulated_updates(), &parameter);

        // The sum stays in the statistic precision of the parameter. The emitted update uses gradient precision.
        let (update, state) = optimizer.update(&parameter, Array::scalar(1f32).unwrap(), state).unwrap();
        assert_eq!(update, Array::scalar(0f32).unwrap());
        assert_eq!(state.count(), &Array::scalar(1i32).unwrap());
        assert_eq!(state.accumulated_updates(), &Array::scalar(1f64).unwrap());

        // Emission resets the count. The sum stays available until the next window starts.
        let (update, state) = optimizer.update(&parameter, Array::scalar(2f32).unwrap(), state).unwrap();
        assert_eq!(update, Array::scalar(3f32).unwrap());
        assert_eq!(state.count(), &Array::scalar(0i32).unwrap());
        assert_eq!(state.accumulated_updates(), &Array::scalar(3f64).unwrap());

        let (update, state) = optimizer.update(&parameter, Array::scalar(4f32).unwrap(), state).unwrap();
        assert_eq!(update, Array::scalar(0f32).unwrap());
        assert_eq!(state.accumulated_updates(), &Array::scalar(4f64).unwrap());
    }

    #[test]
    fn test_apply_every_update_non_finite_window() {
        let optimizer = ApplyEvery::new(2).unwrap();
        let updates = vector_updates(&optimizer, &[0.0], &[&[f32::NAN], &[1.0], &[2.0], &[3.0]]);
        assert_eq!(updates[0], [0.0]);
        assert!(updates[1][0].is_nan());
        assert_eq!(updates[2..], [vec![0.0], vec![5.0]]);
    }

    #[test]
    fn test_apply_every_update_reference_trajectory() {
        const EXPECTED: [[f32; 9]; 4] = [
            [-0.0, 0.0, -0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0],
            [-0.0, -0.0, -0.0, -0.0, -0.0, 0.0, 0.0, -0.0, 0.0],
            [-0.035, 0.0050000018, -0.020000001, -0.045, -0.025, -0.024999997, -0.005000001, -0.07, 0.035000004],
            [-0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, -0.0],
        ];

        assert_parity(&parity_updates(&Chain::new(Sgd::new(0.1), ApplyEvery::new(3).unwrap())), &EXPECTED);
    }
}
