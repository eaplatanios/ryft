//! Use [`AddDecayedWeights`] to apply weight decay to all parameters or to selected leaves. Its position in a
//! [`Chain`](crate::Chain) determines whether the decay term contributes to the optimizer’s running statistics.

use std::fmt::Debug;
use std::sync::Arc;

use ryft_core::{Add, Mul, ParameterPath, Parameterized};

use crate::{
    Optimizer, OptimizerError, OptimizerValue, UpdateArguments, convert_to, statistic_data_type, validate_finite,
    validate_parameters,
};

// TODO(eaplatanios): Review this module.

/// Adds `rate · θ` to the incoming update `u` for each selected parameter `θ`. By default all leaves decay. Use
/// [`Self::with_mask`] to exclude leaves such as biases or normalization scales. A zero rate leaves every update
/// unchanged, even when a parameter is infinite or NaN.
///
/// For decoupled weight decay, place this transformation after adaptive rescaling and before multiplying by the
/// negative learning rate `−η`. The new parameter is `(1 − η · rate) · θ − η · u`, and the decay term stays out of the
/// moment estimates. [`AdamW`](crate::AdamW) uses this ordering from [Loshchilov and Hutter
/// (2019)](https://arxiv.org/abs/1711.05101).
#[derive(Clone)]
pub struct AddDecayedWeights {
    /// Coefficient of the parameter in the decay term.
    rate: f64,

    /// Selects leaves by path. [`None`] selects every leaf.
    mask: Option<Arc<dyn Fn(&ParameterPath) -> bool + Send + Sync>>,
}

impl AddDecayedWeights {
    /// Applies `update + rate · parameter` to every leaf. A negative `rate` reverses the decay.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `rate` is not finite.
    pub fn new(rate: f64) -> Result<Self, OptimizerError> {
        Self { rate: 0.0, mask: None }.with_rate(rate)
    }

    /// Changes the decay rate without replacing the mask already set on [`AdamW`](crate::AdamW).
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `rate` is not finite.
    pub(crate) fn with_rate(mut self, rate: f64) -> Result<Self, OptimizerError> {
        validate_finite("rate", rate)?;
        self.rate = rate;
        Ok(self)
    }

    /// Applies decay only to leaves for which `mask` returns `true`. Each [`ParameterPath`] comes from
    /// [`Parameterized::named_parameters`]. Unselected leaves keep their incoming updates.
    #[inline]
    pub fn with_mask<Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync>(mut self, mask: Mask) -> Self {
        self.mask = Some(Arc::new(mask));
        self
    }

    /// Returns the coefficient that multiplies each selected parameter.
    #[inline]
    pub fn rate(&self) -> f64 {
        self.rate
    }

    /// Returns whether an optimizer that groups parameters needs to translate paths for a mask.
    pub(crate) fn has_mask(&self) -> bool {
        self.mask.is_some()
    }

    /// Returns whether the mask selects `path`, regardless of the decay rate. Without a mask, every path is selected.
    #[inline]
    pub fn decays(&self, path: &ParameterPath) -> bool {
        self.mask.as_ref().is_none_or(|mask| mask(path))
    }
}

impl Debug for AddDecayedWeights {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The predicate cannot be formatted, but its presence distinguishes a masked transformation.
        formatter
            .debug_struct("AddDecayedWeights")
            .field("rate", &self.rate)
            .field("masked", &self.mask.is_some())
            .finish()
    }
}

impl<P: OptimizerValue> Optimizer<P> for AddDecayedWeights {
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
        let paths = validate_parameters(&gradients, parameters)?;

        // Multiplying a non-finite parameter by zero would turn its update into a NaN.
        if self.rate == 0.0 {
            return Ok((gradients, state));
        }

        let structure = gradients.parameter_structure();
        let updates = gradients
            .into_parameters()
            .zip(parameters.parameters())
            .zip(paths)
            .map(|((update, parameter), path)| {
                if !self.decays(&path) {
                    return Ok(update);
                }

                let data_type = update.r#type().data_type();
                let statistic_type = statistic_data_type(data_type);
                let parameter = convert_to(parameter, statistic_type)?;
                let decay = Mul::mul(&parameter.fill_like(self.rate)?, &parameter)?;
                Ok(convert_to(&Add::add(&convert_to(&update, statistic_type)?, &decay)?, data_type)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, bf16};

    use crate::tests::{assert_parity, parity_updates};

    use super::*;

    #[test]
    fn test_add_decayed_weights_new() {
        assert_eq!(AddDecayedWeights::new(0.5).unwrap().rate(), 0.5);

        assert!(matches!(
            AddDecayedWeights::new(f64::INFINITY),
            Err(OptimizerError::InvalidConfiguration { message }) if message == "`rate` must be finite but got `inf`",
        ));
    }

    #[test]
    fn test_add_decayed_weights_with_mask() {
        let unmasked = AddDecayedWeights::new(0.5).unwrap();
        let masked = unmasked.clone().with_mask(|path| path.to_string() != "$.1");
        let first = ParameterPath::root().tuple_index(0);
        let second = ParameterPath::root().tuple_index(1);
        assert!(unmasked.decays(&first));
        assert!(unmasked.decays(&second));
        assert!(masked.decays(&first));
        assert!(!masked.decays(&second));
        assert_eq!(format!("{unmasked:?}"), "AddDecayedWeights { rate: 0.5, masked: false }");
        assert_eq!(format!("{masked:?}"), "AddDecayedWeights { rate: 0.5, masked: true }");
    }

    #[test]
    fn test_add_decayed_weights_update() {
        let parameters = (Array::vector(vec![1.0f32, 2.0]).unwrap(), Array::scalar(bf16::from_f32(4.0)).unwrap());
        let updates = (Array::vector(vec![0.5f32, 0.5]).unwrap(), Array::scalar(bf16::from_f32(0.25)).unwrap());
        let decay = AddDecayedWeights::new(0.5).unwrap();
        let expected = (Array::vector(vec![1.0f32, 1.5]).unwrap(), Array::scalar(bf16::from_f32(2.25)).unwrap());
        let arguments = UpdateArguments::new();
        assert_eq!(decay.update(updates.clone(), (), &parameters, &arguments), Ok((expected, ())));

        // Zero decay must also preserve finite updates to non-finite parameters.
        let infinite = (Array::vector(vec![f32::INFINITY, 2.0]).unwrap(), Array::scalar(bf16::from_f32(4.0)).unwrap());
        let zero = AddDecayedWeights::new(0.0).unwrap();
        assert_eq!(zero.update(updates.clone(), (), &infinite, &arguments), Ok((updates.clone(), ())));

        // A new rate must still respect the original mask.
        let decay = zero.with_mask(|path| path.to_string() != "$.1").with_rate(0.5).unwrap();
        let expected = (Array::vector(vec![1.0f32, 1.5]).unwrap(), Array::scalar(bf16::from_f32(0.25)).unwrap());
        assert_eq!(decay.update(updates, (), &parameters, &arguments), Ok((expected, ())));
    }

    #[test]
    fn test_add_decayed_weights_update_reference_values() {
        // Optax 9ecde04b: `optax.add_decayed_weights(0.1)`.
        const EXPECTED: [[f32; 9]; 4] = [
            [0.15, -0.3, 0.5, 0.5, -0.15, 0.22500001, -0.5, 0.65, -0.52500004],
            [0.014999997, 0.120000005, 0.35, 0.35000002, 0.23500001, -0.3525, -0.15, 0.0150000155, 0.3725],
            [0.36650002, -0.218, 0.08499999, 0.034999996, 0.008500002, 0.46225, -0.0150000155, 0.6165, -0.040250003],
            [0.30315, 0.010200009, -0.056499988, 0.2885, -0.34065002, 0.10847501, -0.71650004, 0.47815007, 0.35572502],
        ];

        assert_parity(&parity_updates(&AddDecayedWeights::new(0.1).unwrap()), &EXPECTED);
    }
}
