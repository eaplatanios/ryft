//! Use [`AddNoise`] to perturb updates with Gaussian noise. In a [`Chain`](crate::Chain), add noise before the learning
//! rate to scale the perturbation along with the gradient. Add it last to control the variance of the perturbation
//! applied directly to the parameters.

use ryft_core::{Add, Concatenate, DataType, Mul, Parameter, Parameterized, Random};

use crate::{
    Optimizer, OptimizerError, OptimizerValue, UpdateArguments, convert_to, increment_count, initial_count,
    statistic_data_type, validate_finite, validate_non_negative, validate_parameters,
};

// TODO(eaplatanios): Review this module.

/// Tracks the variance schedule and the random sequence for [`AddNoise`]. Resume with both fields to draw the next
/// samples at the correct scale.
#[derive(Clone, Debug, PartialEq, Eq, Hash, ryft_macros::Parameterized)]
#[ryft(crate = "ryft_core")]
pub struct AddNoiseState<P: Parameter> {
    /// Number of completed updates as a rank-0 `i32` array.
    count: P,

    /// ThreeFry state `[key, counter]` for the next update, stored as a `u64[2]` array.
    random_state: P,
}

impl<P: Parameter> AddNoiseState<P> {
    /// Returns the number of completed updates as a rank-0 `i32` array. The count starts at zero and saturates at
    /// `i32::MAX`.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the `u64[2]` ThreeFry state from which the next update derives its sampling keys.
    #[inline]
    pub fn random_state(&self) -> &P {
        &self.random_state
    }
}

/// Adds Gaussian noise to each update, following [Neelakantan et al. (2015)](https://arxiv.org/abs/1511.06807). At step
/// `t`, starting at `1`, each update leaf `g` becomes `g + σ · n`. The standard deviation is `σ = √(η / tᵞ)`, and `n`
/// contains standard normal samples with the shape of `g`.
///
/// The ThreeFry generator starts at `[seed, 0]`. Each update splits the state in two, saving the first part for the
/// next step and splitting the second into one sampling key per leaf. The same seed and leaf order reproduce the
/// sequence. JAX derives keys differently, so matching seeds can give different samples across the two libraries.
///
/// Sampling requires the [`Random`] capability. The standard deviation uses `f64`. Samples use `f64` for `f64` leaves
/// and `f32` otherwise. Nonzero noise requires statically known leaf shapes, including when updates are sharded.
/// Each output keeps its input data type. With `η = 0`, updates pass through unchanged without sampling, but the count
/// and generator still advance.
///
/// [`Optimizer::initialize`] returns [`OptimizerError::StructureMismatch`] if there is no parameter leaf from which to
/// create the counter and generator state.
#[derive(Clone, Debug, PartialEq)]
pub struct AddNoise {
    /// Noise variance `η` on the first step.
    eta: f64,

    /// Exponent `γ` that controls how the variance changes with the step count.
    gamma: f64,

    /// Initial key for the ThreeFry generator.
    seed: u64,
}

impl AddNoise {
    /// Starts the generator at `[seed, 0]` with initial variance `eta`. A positive `gamma` reduces the variance over
    /// time, zero keeps it constant, and a negative value increases it.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `eta` is negative or either input `eta` or `gamma` is
    /// non-finite.
    pub fn new(eta: f64, gamma: f64, seed: u64) -> Result<Self, OptimizerError> {
        validate_non_negative("eta", eta)?;
        validate_finite("gamma", gamma)?;
        Ok(Self { eta, gamma, seed })
    }

    /// Returns the variance on the first step.
    #[inline]
    pub fn eta(&self) -> f64 {
        self.eta
    }

    /// Returns the exponent that controls how the variance changes with the step count.
    #[inline]
    pub fn gamma(&self) -> f64 {
        self.gamma
    }

    /// Returns the initial seed, which stays fixed as the generator state advances.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }
}

impl<P: OptimizerValue + Random> Optimizer<P> for AddNoise {
    type State<S: Parameterized<P>> = AddNoiseState<P>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        // Build `[seed, 0]` from the zero count so the generator shares the parameter domain without an extra trait
        // bound.
        let count = initial_count("AddNoise", parameters)?;
        let zero = convert_to(&count, DataType::U64)?.reshape([1])?;
        let random_state = Concatenate::concatenate([&zero.fill_like(self.seed)?, &zero], 0)?;
        Ok(AddNoiseState { count, random_state })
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

        // Advance both the count and generator even when `eta` is zero. Skip the power and sampling in that case
        // because a large negative exponent can make the denominator underflow, turning zero variance into `0 / 0`.
        let count = increment_count(&state.count)?;
        let (_, mut keys) = state.random_state.split_rng_key(2)?;
        let sampling_state = keys.remove(1);
        let random_state = keys.remove(0);
        if self.eta == 0.0 {
            return Ok((gradients, AddNoiseState { count, random_state }));
        }

        // Form the standard deviation directly. Split the power around the initial scale so a large factor
        // can be offset by a small variance before the result is rounded to the sampling type.
        let step = convert_to(&count, DataType::F64)?;
        let factor = step.pow(&step.fill_like(-self.gamma / 4.0)?)?;
        let scaled = Mul::mul(&step.fill_like(self.eta.sqrt())?, &factor)?;
        let standard_deviation = Mul::mul(&scaled, &factor)?;
        let (_, leaf_states) = sampling_state.split_rng_key(paths.len())?;

        let structure = gradients.parameter_structure();
        let updates = gradients
            .into_parameters()
            .zip(leaf_states)
            .map(|(gradient, leaf_state)| {
                let data_type = gradient.r#type().data_type();
                let statistic_type = statistic_data_type(data_type);
                let gradient = convert_to(&gradient, statistic_type)?;
                let noise_type = gradient.r#type().into_owned().with_layout(None);
                let (_, noise) = leaf_state.random_normal(&noise_type)?;
                let scaled = Mul::mul(&convert_to(&standard_deviation, statistic_type)?, &noise)?;
                Ok(convert_to(&Add::add(&gradient, &scaled)?, data_type)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;

        let state = AddNoiseState { count, random_state };
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, ArrayType, RandomAlgorithm};

    use super::*;

    #[test]
    fn test_add_noise_new() {
        let noise = AddNoise::new(0.01, 0.55, 7).unwrap();
        assert_eq!((noise.eta(), noise.gamma(), noise.seed()), (0.01, 0.55, 7));

        assert!(matches!(
            AddNoise::new(-1.0, 0.55, 7),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`eta` must be finite and non-negative but got `-1`",
        ));
        assert!(matches!(
            AddNoise::new(0.01, f64::NAN, 7),
            Err(OptimizerError::InvalidConfiguration { message }) if message == "`gamma` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_add_noise_initialize() {
        let parameters = vec![Array::vector(vec![1.0f32, 2.0]).unwrap()];
        let state = AddNoise::new(0.01, 0.55, 7).unwrap().initialize(&parameters).unwrap();
        assert_eq!(state.count(), &Array::scalar(0i32).unwrap());
        assert_eq!(
            state.random_state(),
            &Array::from_elements(RandomAlgorithm::ThreeFry.state_type(), &[7u64, 0]).unwrap(),
        );
        assert_eq!(
            state.named_parameters().map(|(path, _)| path.to_string()).collect::<Vec<_>>(),
            vec!["$.count", "$.random_state"],
        );
    }

    #[test]
    fn test_add_noise_update() {
        let noise = AddNoise::new(16.0, 2.0, 7).unwrap();
        let gradients = (Array::vector(vec![1.0f32, -1.0]).unwrap(), Array::scalar(0f64).unwrap());
        let state = noise.initialize(&gradients).unwrap();

        // Reserve the first key for the next step and split the second across leaves.
        let (_, keys) = state.random_state().split_rng_key(2).unwrap();
        let (_, state) = noise.update(gradients.clone(), state, &gradients, &UpdateArguments::new()).unwrap();
        assert_eq!(state.random_state(), &keys[0]);
        assert_eq!(state.count(), &Array::scalar(1i32).unwrap());

        // Step `2` uses the advanced key and a standard deviation of `√(16 / 2²) = 2`.
        let (updates, _) = noise.update(gradients.clone(), state, &gradients, &UpdateArguments::new()).unwrap();
        let (_, keys) = keys[0].split_rng_key(2).unwrap();
        let (_, leaf_keys) = keys[1].split_rng_key(2).unwrap();
        let (_, samples) = leaf_keys[0].random_normal(&ArrayType::new_static(DataType::F32, [2])).unwrap();
        let samples = samples.elements::<f32>().unwrap();
        assert_eq!(updates.0, Array::vector(vec![1.0 + 2.0 * samples[0], -1.0 + 2.0 * samples[1]]).unwrap());

        // The second leaf has its own key and draws `f64` samples directly.
        let (_, sample) = leaf_keys[1].random_normal(&ArrayType::scalar(DataType::F64)).unwrap();
        let expected = 2.0 * sample.elements::<f64>().unwrap()[0];
        let actual = updates.1.elements::<f64>().unwrap()[0];
        assert!((actual - expected).abs() <= 2.0 * f64::EPSILON * expected.abs());
    }

    #[test]
    fn test_add_noise_update_zero_variance() {
        // At step `2`, `2⁻²⁰⁰` rounds to zero in `f32`. Zero variance must still leave the update unchanged.
        let noise = AddNoise::new(0.0, -200.0, 7).unwrap();
        let gradient = Array::scalar(1.0f32).unwrap();
        let state = noise.initialize(&gradient).unwrap();
        let (_, first_keys) = state.random_state().split_rng_key(2).unwrap();
        let (_, second_keys) = first_keys[0].split_rng_key(2).unwrap();

        let (first, state) = noise.update(gradient.clone(), state, &gradient, &UpdateArguments::new()).unwrap();
        let (second, state) = noise.update(gradient.clone(), state, &gradient, &UpdateArguments::new()).unwrap();
        assert_eq!(first, gradient);
        assert_eq!(second, gradient);
        assert_eq!(state.count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.random_state(), &second_keys[0]);
    }

    #[test]
    fn test_add_noise_update_large_standard_deviation() {
        let gradient = Array::scalar(0f32).unwrap();
        let arguments = UpdateArguments::new();
        for (eta, gamma) in [(1.0, -200.0), (1e-38, -300.0)] {
            let noise = AddNoise::new(eta, gamma, 7).unwrap();
            let state = noise.initialize(&gradient).unwrap();
            let (_, state) = noise.update(gradient.clone(), state, &gradient, &arguments).unwrap();

            // Reuse the same generator state to recover the unit-scale sample.
            let unit = AddNoise::new(1.0, 0.0, 7).unwrap();
            let (sample, _) = unit.update(gradient.clone(), state.clone(), &gradient, &arguments).unwrap();
            let (update, _) = noise.update(gradient.clone(), state, &gradient, &arguments).unwrap();
            let scale = (eta.sqrt() * 2f64.powf(-gamma / 2.0)) as f32;
            assert_eq!(update, Array::scalar(scale * sample.elements::<f32>().unwrap()[0]).unwrap());
        }
    }
}
