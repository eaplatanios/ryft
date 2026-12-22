//! Use [`AddNoise`] to perturb updates with Gaussian noise. In a [`Chain`](crate::Chain), add noise before the learning
//! rate to scale the perturbation along with the gradient. Add it last to control the variance of the perturbation
//! applied directly to the parameters.

use ryft_core::{Add, Concatenate, DataType, Mul, Parameter, Parameterized, Random, RandomState};
use ryft_macros::Parameterized;

use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, UpdateContext, initial_count, statistic_type,
    validate_finite, validate_non_negative, validate_parameters,
};

/// Tracks the variance schedule and the random sequence for [`AddNoise`]. Resume with both fields to draw the next
/// samples at the correct scale.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct AddNoiseState<P: Parameter> {
    /// Number of completed updates as a rank-0 `i32` array.
    count: P,

    /// ThreeFry state `[key, counter]` for the next update. Storing the `u64[2]` array directly keeps the checkpoint
    /// path `$.random_state` unchanged.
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

/// Adds Gaussian noise to each update, following [Neelakantan et al. (2015)](https://arxiv.org/abs/1511.06807).
/// At step `t`, starting at `1`, each update `g` becomes `g + σ · n`. The standard deviation is `σ = √(η / tᵞ)`,
/// and `n` contains standard normal samples with the shape of `g`.
///
/// The ThreeFry generator starts at `[seed, 0]`. Each step splits the state in two, saving the first part for the next
/// step and splitting the second into one sampling key per parameter. The same seed and parameter order reproduce the
/// sequence. JAX derives keys differently, so matching seeds can give different samples across the two libraries.
///
/// Sampling requires the [`Random`] capability. The standard deviation uses `f64`. Samples use `f64` for `f64` updates
/// and `f32` otherwise. Non-zero noise requires statically known update shapes, including when updates are sharded.
/// Each output keeps its input data type. With `η = 0`, updates pass through unchanged without sampling, but the count
/// and generator still advance.
///
/// [`Optimizer::initialize`] returns [`OptimizerError::StructureMismatch`] if there is no parameter from which to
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
    #[inline]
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
        let count = initial_count(self, parameters)?;
        let zero = count.convert_to(DataType::U64)?.reshape([1])?;
        let random_state = Concatenate::concatenate([&zero.fill_like(self.seed)?, &zero], 0)?;
        Ok(AddNoiseState { count, random_state })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        mut gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;
        let paths = validate_parameters(&gradients, parameters)?;

        // Advance both the count and generator even when `eta` is zero. Skip the power and sampling in that case
        // because a large negative exponent can make the denominator underflow, turning zero variance into `0 / 0`.
        let count = state.count.increment_count()?;
        let (_, [next_state, sampling_state]) = RandomState::new(state.random_state).split()?;
        let random_state = next_state.into_value();
        if self.eta == 0.0 {
            return Ok((gradients, AddNoiseState { count, random_state }));
        }

        // Form the standard deviation directly. Split the power around the initial scale so a large factor
        // can be offset by a small variance before the result is rounded to the sampling type.
        let step = count.convert_to(DataType::F64)?;
        let factor = step.pow(&step.fill_like(-self.gamma / 4.0)?)?;
        let scaled = Mul::mul(&step.fill_like(self.eta.sqrt())?, &factor)?;
        let standard_deviation = Mul::mul(&scaled, &factor)?;
        let (_, sampling_keys) = sampling_state.split_rng_key(paths.len())?;

        for (update, sampling_key) in gradients.parameters_mut().zip(sampling_keys) {
            let data_type = update.r#type().data_type();
            let statistic_type = statistic_type(data_type);
            let gradient = update.convert_to(statistic_type)?;
            let noise_type = gradient.r#type().into_owned().with_layout(None);
            let (_, noise) = sampling_key.random_normal(&noise_type)?;
            let scaled = Mul::mul(&standard_deviation.convert_to(statistic_type)?, &noise)?;
            *update = Add::add(&gradient, &scaled)?.convert_to(data_type)?;
        }

        Ok((gradients, AddNoiseState { count, random_state }))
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

        // Reserve the first key for the next step and split the second across parameters.
        let generator = RandomState::from_seed(RandomAlgorithm::ThreeFry, 7).unwrap();
        let (_, [next_state, _]) = generator.split().unwrap();
        let (_, state) = noise.update(&gradients, gradients.clone(), state).unwrap();
        assert_eq!(state.random_state(), next_state.value());
        assert_eq!(state.count(), &Array::scalar(1i32).unwrap());

        // Step `2` uses the advanced key and a standard deviation of `√(16 / 2²) = 2`.
        let (updates, _) = noise.update(&gradients, gradients.clone(), state).unwrap();
        let (_, [_, sampling_state]) = next_state.split().unwrap();
        let (_, [first, second]) = sampling_state.split().unwrap();
        let (_, samples) = first.random_normal(&ArrayType::new_static(DataType::F32, [2])).unwrap();
        let samples = samples.elements::<f32>().unwrap();
        assert_eq!(updates.0, Array::vector(vec![1.0 + 2.0 * samples[0], -1.0 + 2.0 * samples[1]]).unwrap());

        // The second parameter has its own key and draws `f64` samples directly.
        let (_, sample) = second.random_normal(&ArrayType::scalar(DataType::F64)).unwrap();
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
        let generator = RandomState::from_seed(RandomAlgorithm::ThreeFry, 7).unwrap();
        let (_, [first_state, _]) = generator.split().unwrap();
        let (_, [second_state, _]) = first_state.split().unwrap();

        let (first, state) = noise.update(&gradient, gradient.clone(), state).unwrap();
        let (second, state) = noise.update(&gradient, gradient.clone(), state).unwrap();
        assert_eq!(first, gradient);
        assert_eq!(second, gradient);
        assert_eq!(state.count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.random_state(), second_state.value());
    }

    #[test]
    fn test_add_noise_update_large_standard_deviation() {
        let gradient = Array::scalar(0f32).unwrap();
        for (eta, gamma) in [(1.0, -200.0), (1e-38, -300.0)] {
            let noise = AddNoise::new(eta, gamma, 7).unwrap();
            let state = noise.initialize(&gradient).unwrap();
            let (_, state) = noise.update(&gradient, gradient.clone(), state).unwrap();

            // Reuse the same generator state to recover the unit-scale sample.
            let unit = AddNoise::new(1.0, 0.0, 7).unwrap();
            let (sample, _) = unit.update(&gradient, gradient.clone(), state.clone()).unwrap();
            let (update, _) = noise.update(&gradient, gradient.clone(), state).unwrap();
            let scale = (eta.sqrt() * 2f64.powf(-gamma / 2.0)) as f32;
            assert_eq!(update, Array::scalar(scale * sample.elements::<f32>().unwrap()[0]).unwrap());
        }
    }
}
