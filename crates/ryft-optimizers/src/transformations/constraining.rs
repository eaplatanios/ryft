//! Control which updates reach the parameters. In a [`Chain`](crate::Chain), put [`ZeroNans`] before momentum so NaNs
//! in the incoming gradient cannot enter the running trace. Put [`KeepParametersNonnegative`] last so the constraint
//! accounts for the entire step, including the learning rate.

use std::marker::PhantomData;

use ryft_core::{Add, Neg, Parameter, Parameterized, ReductionKind};

use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, UpdateArguments, ValidationSource,
    promote_pair, validate_flag, validate_leaf_count, validate_parameters, validate_path, validate_structure,
};

// TODO(eaplatanios): Review this module.

/// Records which leaves [`ZeroNans`] changed on the most recent step. Each parameter leaf has one rank-0 Boolean
/// flag, regardless of its shape.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ryft_macros::Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct ZeroNansState<P: Parameter, S: Parameterized<P>> {
    /// Flags with the same nesting as the parameters, initially all `false`.
    found_nan: S,

    /// Associates the state with its leaf type without storing it.
    leaf: PhantomData<fn() -> P>,
}

impl<P: Parameter, S: Parameterized<P>> ZeroNansState<P, S> {
    /// Returns one rank-0 Boolean per leaf. A flag is `true` if the last incoming update for that leaf contained at
    /// least one NaN. Each step replaces all flags, so a clean update clears a previous `true`.
    #[inline]
    pub fn found_nan(&self) -> &S {
        &self.found_nan
    }
}

/// Replaces each NaN in an update with zero and leaves all other elements, including infinities, unchanged. Inspect
/// [`ZeroNansState::found_nan`] to find the affected leaves. Earlier stages of a chain keep any state they already
/// computed from the original input.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ZeroNans;

impl ZeroNans {
    /// Creates a [`ZeroNans`] transformation that checks every update leaf.
    #[inline]
    pub fn new() -> Self {
        Self
    }
}

impl<P: OptimizerValue> Optimizer<P> for ZeroNans {
    type State<S: Parameterized<P>> = ZeroNansState<P, S>;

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
        for flag in state.found_nan.parameters() {
            validate_flag("found_nan", flag, ValidationSource::State)?;
        }

        let structure = gradients.parameter_structure();
        let mut updates = Vec::with_capacity(paths.len());
        let mut found_nan = Vec::with_capacity(paths.len());
        for gradient in gradients.into_parameters() {
            // NaN is the only value that is not equal to itself.
            let is_nan = gradient.not_equal(&gradient)?;
            found_nan.push(if gradient.r#type().rank() == 0 {
                is_nan.clone()
            } else {
                is_nan.reduce(&is_nan.all_axes(), ReductionKind::Any)?
            });
            updates.push(is_nan.select(&gradient.fill_like(0f64)?, &gradient)?);
        }

        let state = ZeroNansState { found_nan: S::from_parameters(structure.clone(), found_nan)?, leaf: PhantomData };
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

/// Adjusts each update element so adding it to the corresponding parameter gives a non-negative result. For a parameter
/// `θ` and an update `u`, the result is `−θ` if `θ + u < 0` and `u` otherwise. This also corrects an initially negative
/// parameter if the proposed update would leave it negative.
///
/// Each output has the same data type as the sum in [`apply_updates`](crate::Optimizable::apply_updates). When the
/// update has lower precision than the parameter, preserving the precision of `−θ` makes the sum exactly zero.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KeepParametersNonnegative;

impl KeepParametersNonnegative {
    /// Creates a stateless [`KeepParametersNonnegative`] transformation.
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
        validate_leaf_count("parameters", gradients.parameter_count(), parameters.parameter_count())?;

        let structure = gradients.parameter_structure();
        let updates = gradients
            .into_named_parameters()
            .zip(parameters.named_parameters())
            .enumerate()
            .map(|(index, ((path, update), (actual, parameter)))| {
                validate_path("parameters", index, &path, &actual)?;
                let data_type = promote_pair(&path, ("parameter", parameter), ("update", &update))?;
                let parameter = parameter.convert_to(data_type)?;
                let update = update.convert_to(data_type)?;
                let negative = Add::add(&parameter, &update)?.less_than(&parameter.fill_like(0f64)?)?;
                Ok(negative.select(&Neg::neg(&parameter)?, &update)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        Ok((S::from_parameters(structure, updates)?, state))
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
    fn test_keep_parameters_nonnegative_update() {
        // Adding `−3` to `1` would give `−2`. The corrected update `−1` brings the parameter to zero.
        assert_eq!(
            vector_updates(&KeepParametersNonnegative::new(), &[1.0, 2.0], &[&[-3.0, -1.0]]),
            vec![vec![-1.0, -1.0]],
        );
    }

    #[test]
    fn test_keep_parameters_nonnegative_update_invalid_leaves() {
        let optimizer = KeepParametersNonnegative::new();
        let parameters = BTreeMap::from([("weights", Array::scalar(1f32).unwrap())]);
        let updates = BTreeMap::from([("bias", Array::scalar(-2f32).unwrap())]);
        assert!(matches!(
            optimizer.update(updates, (), &parameters, &UpdateArguments::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected leaf 0 of `parameters` to have the path `$[\"bias\"]` but got `$[\"weights\"]`",
        ));

        let updates = BTreeMap::from([("weights", Array::vector(vec![-2f32]).unwrap())]);
        assert!(matches!(
            optimizer.update(updates, (), &parameters, &UpdateArguments::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the update at `$[\"weights\"]` to have shape `[]` but got `[1]`",
        ));
    }

    #[test]
    fn test_keep_parameters_nonnegative_update_mixed_precision() {
        // Rounding the correction to `bf16` would subtract `1.0078125` and leave the first parameter negative.
        let parameters = Array::vector(vec![1.005f32, -1.005, 2.0]).unwrap();
        let updates = Array::vector(vec![bf16::from_f32(-2.0), bf16::from_f32(0.0), bf16::from_f32(-1.0)]).unwrap();
        let (updates, ()) =
            KeepParametersNonnegative::new().update(updates, (), &parameters, &UpdateArguments::new()).unwrap();
        assert_eq!(parameters.apply_updates(updates), Ok(Array::vector(vec![0.0f32, 0.0, 1.0]).unwrap()));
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
            parameters = parameters.apply_updates(step_updates).unwrap();
        }
        assert_parity(&updates, &EXPECTED);
    }
}
