//! Control which updates reach the parameters. In a [`Chain`](crate::Chain), put [`ZeroNaNs`] before momentum so NaNs
//! in the incoming gradient cannot enter the accumulator. Put [`KeepParametersNonNegative`] last so the constraint
//! accounts for the entire step, including the learning rate.

use std::marker::PhantomData;

use ryft_core::{Add, Neg, Parameter, Parameterized, ReductionKind};
use ryft_macros::Parameterized;

use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, UpdateContext, ValidationSource, promote_pair,
    validate_parameter_count, validate_parameters, validate_path, validate_predicate, validate_structure,
};

/// Records which updates [`ZeroNaNs`] changed on the most recent step. Each parameter has one rank-0 Boolean flag,
/// regardless of its shape.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ZeroNaNsState<P: Parameter, S: Parameterized<P>> {
    /// Flags with the same nesting as the parameters, initially all `false`.
    found_nan: S,

    /// Associates the state with its parameter type without storing it.
    parameter: PhantomData<fn() -> P>,
}

impl<P: Parameter, S: Parameterized<P>> ZeroNaNsState<P, S> {
    /// Returns one rank-0 Boolean per parameter. A flag is `true` if the corresponding incoming update contained at
    /// least one NaN on the last step. Each step replaces all flags, so a clean update clears a previous `true`.
    #[inline]
    pub fn found_nan(&self) -> &S {
        &self.found_nan
    }
}

/// Replaces each NaN in an update with zero and leaves all other elements, including infinities, unchanged. Inspect
/// [`ZeroNaNsState::found_nan`] to find the affected updates. Earlier stages of a chain keep any state they already
/// computed from the original input.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ZeroNaNs;

impl ZeroNaNs {
    /// Creates a [`ZeroNaNs`] transformation that checks every update.
    #[inline]
    pub fn new() -> Self {
        Self
    }
}

impl<P: OptimizerValue> Optimizer<P> for ZeroNaNs {
    type State<S: Parameterized<P>> = ZeroNaNsState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        // Comparing zero with itself creates a rank-0 Boolean `false` in the domain of the parameter without an extra
        // trait bound.
        let found_nan = parameters
            .parameters()
            .map(|parameter| {
                let zero = parameter.zero_count_like()?;
                Ok(zero.not_equal(&zero)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        Ok(ZeroNaNsState {
            found_nan: S::from_parameters(parameters.parameter_structure(), found_nan)?,
            parameter: PhantomData,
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
        validate_structure("found_nan", &paths, &state.found_nan)?;
        for flag in state.found_nan.parameters() {
            validate_predicate("found_nan", flag, ValidationSource::State)?;
        }

        for (gradient, found_nan) in gradients.parameters_mut().zip(state.found_nan.parameters_mut()) {
            let is_nan = gradient.nan_elements()?;
            *found_nan = if gradient.r#type().rank() == 0 {
                is_nan.clone()
            } else {
                is_nan.reduce(&is_nan.all_axes(), ReductionKind::Any)?
            };
            *gradient = is_nan.select(&gradient.fill_like(0f64)?, gradient)?;
        }

        state.found_nan = S::from_parameters(gradients.parameter_structure(), state.found_nan.into_parameters())?;
        Ok((gradients, state))
    }
}

/// Adjusts each update element so adding it to the corresponding parameter gives a non-negative result. For a parameter
/// `θ` and an update `u`, the result is `−θ` if `θ + u < 0` and `u` otherwise. This also corrects an initially negative
/// parameter if the proposed update would leave it negative.
///
/// Each output has the same data type as the sum in [`apply_update`](crate::Optimizable::apply_update). When the update
/// has lower precision than the parameter, preserving the precision of `−θ` makes the sum exactly zero.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KeepParametersNonNegative;

impl KeepParametersNonNegative {
    /// Creates a stateless [`KeepParametersNonNegative`] transformation.
    #[inline]
    pub fn new() -> Self {
        Self
    }
}

impl<P: OptimizerValue> Optimizer<P> for KeepParametersNonNegative {
    type State<S: Parameterized<P>> = ();

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        mut gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;

        validate_parameter_count("parameters", gradients.parameter_count(), parameters.parameter_count())?;

        let pairs = gradients.named_parameters_mut().zip(parameters.named_parameters());
        for (index, ((path, update), (actual, parameter))) in pairs.enumerate() {
            validate_path("parameters", index, &path, &actual)?;
            let data_type = promote_pair(&path, ("parameter", parameter), ("update", update))?;
            let parameter = parameter.convert_to(data_type)?;
            let promoted = update.convert_to(data_type)?;
            let negative = Add::add(&parameter, &promoted)?.less_than(&parameter.fill_like(0f64)?)?;
            *update = negative.select(&Neg::neg(&parameter)?, &promoted)?;
        }

        Ok((gradients, state))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use pretty_assertions::assert_eq;

    use ryft_core::{Array, bf16};

    use crate::Optimizable;
    use crate::tests::{
        PARITY_GRADIENTS, PARITY_PARAMETERS, assert_parity, parity_elements, parity_parameters, state_paths,
        vector_updates,
    };

    use super::*;

    #[test]
    fn test_zero_nans_initialize() {
        assert_eq!(state_paths(&ZeroNaNs::new()), vec!["$.found_nan[\"bias\"]", "$.found_nan[\"weights\"]"]);
        let parameters = vec![Array::vector(vec![1.0f32, 2.0]).unwrap()];
        assert_eq!(ZeroNaNs::new().initialize(&parameters).unwrap().found_nan(), &vec![Array::scalar(false).unwrap()]);
    }

    #[test]
    fn test_zero_nans_update() {
        // Infinities must survive even when the same update contains a NaN.
        let gradients = (Array::vector(vec![1.0, f32::NAN, f32::INFINITY]).unwrap(), Array::scalar(2.0f32).unwrap());
        let zero_nans = ZeroNaNs::new();
        let state = zero_nans.initialize(&gradients).unwrap();

        let (updates, state) = zero_nans.update(&gradients, gradients.clone(), state).unwrap();
        assert_eq!(updates, (Array::vector(vec![1.0, 0.0, f32::INFINITY]).unwrap(), Array::scalar(2.0f32).unwrap()));
        assert_eq!(state.found_nan(), &(Array::scalar(true).unwrap(), Array::scalar(false).unwrap()));
    }

    #[test]
    fn test_zero_nans_update_reference_values() {
        // The second step has a NaN at index 1 and the third has a NaN at index 5.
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
        let mut state = ZeroNaNs::new().initialize(&parameters).unwrap();
        let (mut updates, mut found_nan) = (Vec::new(), Vec::new());

        for gradients in &gradients {
            let (step_updates, next_state) =
                ZeroNaNs::new().update(&parameters, parity_parameters(gradients), state).unwrap();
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
    fn test_keep_parameters_non_negative_update() {
        // Adding `−3` to `1` would give `−2`. The corrected update `−1` brings the parameter to zero.
        assert_eq!(
            vector_updates(&KeepParametersNonNegative::new(), &[1.0, 2.0], &[&[-3.0, -1.0]]),
            vec![vec![-1.0, -1.0]],
        );
    }

    #[test]
    fn test_keep_parameters_non_negative_update_structure_mismatch() {
        let optimizer = KeepParametersNonNegative::new();
        let parameters = BTreeMap::from([("weights", Array::scalar(1f32).unwrap())]);
        let updates = BTreeMap::from([("bias", Array::scalar(-2f32).unwrap())]);
        assert!(matches!(
            optimizer.update(&parameters, updates, ()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected path `$[\"bias\"]` at index 0 of `parameters` but got `$[\"weights\"]`",
        ));

        let updates = BTreeMap::from([("weights", Array::vector(vec![-2f32]).unwrap())]);
        assert!(matches!(
            optimizer.update(&parameters, updates, ()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the update at `$[\"weights\"]` to have shape `[]` but got `[1]`",
        ));
    }

    #[test]
    fn test_keep_parameters_non_negative_update_mixed_precision() {
        // Rounding the correction to `bf16` would subtract `1.0078125` and leave the first parameter negative.
        let parameters = Array::vector(vec![1.005f32, -1.005, 2.0]).unwrap();
        let updates = Array::vector(vec![bf16::from_f32(-2.0), bf16::from_f32(0.0), bf16::from_f32(-1.0)]).unwrap();
        let (updates, ()) = KeepParametersNonNegative::new().update(&parameters, updates, ()).unwrap();
        assert_eq!(parameters.apply_update(updates), Ok(Array::vector(vec![0.0f32, 0.0, 1.0]).unwrap()));
    }

    #[test]
    fn test_keep_parameters_non_negative_update_reference_values() {
        // Start with absolute parameter values and multiply the gradients by ten so several updates would make
        // parameters negative.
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
            let (step_updates, ()) = KeepParametersNonNegative::new().update(&parameters, gradients, ()).unwrap();
            updates.push(parity_elements(&step_updates));
            parameters = parameters.apply_update(step_updates).unwrap();
        }
        assert_parity(&updates, &EXPECTED);
    }
}
