//! Transformations that constrain the updates, by replacing NaNs or by keeping the parameters non-negative.
//!
//! [`ZeroNans`] replaces NaN elements of the updates with zeros and records which leaves had any, and
//! [`KeepParametersNonnegative`] changes the updates that would make parameters negative so that they make them zero.

use std::marker::PhantomData;

use ryft_core::{Add, ComparisonDirection, Neg, Parameter, Parameterized, ReductionKind};

use crate::macros::parameterized_state;
use crate::{
    Optimizer, OptimizerError, OptimizerValue, UpdateArguments, all_axes, convert_to, update_data_type,
    validate_parameters, validate_structure, zero_count_like,
};

// TODO(eaplatanios): Review this module.

parameterized_state! {
    /// State of [`ZeroNans`], which holds a rank-0 boolean per leaf, with the structure `S` of the parameters, that
    /// records whether the updates of that leaf had NaN elements at the last update.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ZeroNansState<P, S> with family ZeroNansStateFamily and marker leaf {
        /// Rank-0 booleans that record whether the last updates of each leaf had NaN elements, with the structure of
        /// the parameters.
        found_nan: S,
    }
}

impl<P: Parameter, S> ZeroNansState<P, S> {
    /// Returns the rank-0 booleans that record whether the last updates of each leaf had NaN elements.
    #[inline]
    pub fn found_nan(&self) -> &S {
        &self.found_nan
    }
}

/// Transformation that replaces each NaN in the updates with zero. Its [`ZeroNansState`] records whether the last
/// update of each leaf contained any NaNs. All flags start at `false`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ZeroNans;

impl ZeroNans {
    /// Creates a new [`ZeroNans`].
    #[inline]
    pub fn new() -> Self {
        Self
    }
}

impl<P: OptimizerValue> Optimizer<P> for ZeroNans {
    type State<S: Parameterized<P>> = ZeroNansState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        // Comparing a zero with itself for inequality creates a rank-0 boolean `false` without another bound.
        let found_nan = parameters
            .parameters()
            .map(|parameter| {
                let zero = zero_count_like(parameter)?;
                Ok(zero.compare(&zero, ComparisonDirection::NotEqual)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        Ok(ZeroNansState {
            found_nan: S::from_parameters(parameters.parameter_structure(), found_nan)?,
            leaf: PhantomData,
        })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = arguments;
        let paths = validate_parameters(&gradients, parameters)?;
        validate_structure("found_nan", &paths, &state.found_nan)?;

        let structure = gradients.parameter_structure();
        let mut updates = Vec::with_capacity(paths.len());
        let mut found_nan = Vec::with_capacity(paths.len());
        for gradient in gradients.into_parameters() {
            // NaN is the only value that is not equal to itself.
            let is_nan = gradient.compare(&gradient, ComparisonDirection::NotEqual)?;
            found_nan.push(if gradient.r#type().rank() == 0 {
                is_nan.clone()
            } else {
                is_nan.reduce(&all_axes(&is_nan), ReductionKind::Any)?
            });
            updates.push(is_nan.select(&gradient.fill_like(0f64)?, &gradient)?);
        }

        let state = ZeroNansState { found_nan: S::from_parameters(structure.clone(), found_nan)?, leaf: PhantomData };
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

/// Stateless transformation that clips each update to keep the corresponding parameter non-negative. For a parameter
/// `θ` and an update `u`, it returns `−θ` when `θ + u < 0` and `u` otherwise. This also corrects an initially negative
/// parameter if the original update would leave it negative.
///
/// This transformation returns each update in the common data type that [`apply_updates`](crate::apply_updates) uses
/// for the addition. In particular, if the update has lower precision than the parameter, this keeps the correction
/// `−θ` exact so the addition produces zero.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KeepParametersNonnegative;

impl KeepParametersNonnegative {
    /// Creates a new [`KeepParametersNonnegative`].
    #[inline]
    pub fn new() -> Self {
        Self
    }
}

impl<P: OptimizerValue> Optimizer<P> for KeepParametersNonnegative {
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
        let _ = arguments;
        validate_structure("parameters", &gradients.parameter_paths().collect::<Vec<_>>(), parameters)?;

        let structure = gradients.parameter_structure();
        let updates = gradients
            .into_parameters()
            .zip(parameters.parameters())
            .map(|(update, parameter)| {
                let data_type = update_data_type(parameter, &update)?;
                let parameter = convert_to(parameter, data_type)?;
                let update = convert_to(&update, data_type)?;
                let negative = Add::add(&parameter, &update)?.less_than(&parameter.fill_like(0f64)?)?;
                Ok(negative.select(&Neg::neg(&parameter)?, &update)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, bf16};

    use crate::apply_updates;
    use crate::tests::{
        PARITY_GRADIENTS, PARITY_PARAMETERS, assert_parity, parity_elements, parity_parameters, state_paths,
        vector_updates,
    };

    use super::*;

    #[test]
    fn test_zero_nans_new() {
        assert_eq!(ZeroNans::new(), ZeroNans);
    }

    #[test]
    fn test_zero_nans_initialize() {
        assert_eq!(state_paths(&ZeroNans::new()), vec!["$.found_nan[\"bias\"]", "$.found_nan[\"weights\"]"]);
        let parameters = vec![Array::vector(vec![1.0f32, 2.0]).unwrap()];
        assert_eq!(ZeroNans::new().initialize(&parameters).unwrap().found_nan(), &vec![Array::scalar(false).unwrap()]);
    }

    #[test]
    fn test_zero_nans_update() {
        // Infinities must survive even when the same leaf contains a NaN.
        let gradients = (Array::vector(vec![1.0, f32::NAN, f32::INFINITY]).unwrap(), Array::scalar(2.0f32).unwrap());
        let zero_nans = ZeroNans::new();
        let state = zero_nans.initialize(&gradients).unwrap();

        let (updates, state) = zero_nans.update(gradients.clone(), state, &gradients, &UpdateArguments::new()).unwrap();
        assert_eq!(updates, (Array::vector(vec![1.0, 0.0, f32::INFINITY]).unwrap(), Array::scalar(2.0f32).unwrap()));
        assert_eq!(state.found_nan(), &(Array::scalar(true).unwrap(), Array::scalar(false).unwrap()));
    }

    #[test]
    fn test_zero_nans_update_reference_values() {
        // Optax 9ecde04b: `optax.zero_nans()` with a NaN at element 1 in step two and element 5 in step three.
        const EXPECTED: [[f32; 9]; 4] = [
            [0.1, -0.2, 0.3, 0.4, -0.1, 0.2, -0.3, 0.5, -0.6],
            [-0.05, 0.0, 0.1, 0.2, 0.3, -0.4, 0.1, -0.2, 0.35],
            [0.3, -0.1, -0.2, -0.15, 0.05, 0.0, 0.25, 0.4, -0.1],
            [0.2, 0.15, -0.35, 0.1, -0.3, 0.05, -0.45, 0.2, 0.3],
        ];

        let mut gradients = PARITY_GRADIENTS;
        gradients[1][1] = f32::NAN;
        gradients[2][5] = f32::NAN;
        let parameters = parity_parameters(&PARITY_PARAMETERS);
        let mut state = ZeroNans::new().initialize(&parameters).unwrap();
        let (mut updates, mut found_nan) = (Vec::new(), Vec::new());

        for gradients in &gradients {
            let (step_updates, next_state) = ZeroNans::new()
                .update(parity_parameters(gradients), state, &parameters, &UpdateArguments::new())
                .unwrap();
            updates.push(parity_elements(&step_updates));
            found_nan.push(
                next_state.found_nan().values().map(|flag| flag.elements::<bool>().unwrap()[0]).collect::<Vec<_>>(),
            );
            state = next_state;
        }

        assert_eq!(updates, EXPECTED);
        assert_eq!(found_nan, [[false, false], [true, false], [false, true], [false, false]]);
    }

    #[test]
    fn test_keep_parameters_nonnegative_new() {
        assert_eq!(KeepParametersNonnegative::new(), KeepParametersNonnegative);
    }

    #[test]
    fn test_keep_parameters_nonnegative_update() {
        // The parameter `1` with the update `-3` would become `-2`, so the update becomes `-1`.
        assert_eq!(
            vector_updates(&KeepParametersNonnegative::new(), &[1.0, 2.0], &[&[-3.0, -1.0]]),
            vec![vec![-1.0, -1.0]],
        );
    }

    #[test]
    fn test_keep_parameters_nonnegative_update_mixed_precision() {
        // Rounding the correction to `bf16` would subtract `1.0078125` and leave the first parameter negative.
        let parameters = Array::vector(vec![1.005f32, -1.005, 2.0]).unwrap();
        let updates = Array::vector(vec![bf16::from_f32(-2.0), bf16::from_f32(0.0), bf16::from_f32(-1.0)]).unwrap();
        let (updates, ()) =
            KeepParametersNonnegative::new().update(updates, (), &parameters, &UpdateArguments::new()).unwrap();
        assert_eq!(apply_updates(parameters, updates), Ok(Array::vector(vec![0.0f32, 0.0, 1.0]).unwrap()));
    }

    #[test]
    fn test_keep_parameters_nonnegative_update_reference_values() {
        // Optax 9ecde04b: `optax.keep_params_nonnegative()` with absolute initial parameters and ten times the usual
        // gradients, so several updates would make parameters negative.
        const EXPECTED: [[f32; 9]; 4] = [
            [1.0, -1.0, 3.0, 4.0, -0.5, 2.0, -2.0, 5.0, -0.75],
            [-0.5, 2.5, 1.0, 2.0, 3.0, -2.25, 1.0, -2.0, 3.5],
            [3.0, -1.0, -2.0, -1.5, 0.5, 4.5, 2.5, 4.0, -1.0],
            [2.0, 1.5, -3.5, 1.0, -3.0, 0.5, -3.5, 2.0, 3.0],
        ];

        let mut parameters = parity_parameters(&PARITY_PARAMETERS.map(f32::abs));
        let mut updates = Vec::new();
        for gradients in &PARITY_GRADIENTS {
            let gradients = parity_parameters(&gradients.map(|gradient| 10.0 * gradient));
            let (step_updates, ()) = KeepParametersNonnegative::new()
                .update(gradients, (), &parameters, &UpdateArguments::new())
                .unwrap();
            updates.push(parity_elements(&step_updates));
            parameters = apply_updates(parameters, step_updates).unwrap();
        }
        assert_parity(&updates, &EXPECTED);
    }
}
