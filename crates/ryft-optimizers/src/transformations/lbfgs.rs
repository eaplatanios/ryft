//! Precondition gradients with limited-memory BFGS.
//!
//! [`ScaleByLbfgs`] estimates how the inverse Hessian acts on an incoming gradient from recent changes in parameters
//! and gradients. It leaves the sign and the step size to subsequent transformations. For a complete minimizer with a
//! learning rate schedule and a line search, use [`Lbfgs`](crate::Lbfgs).

use std::iter::once;

use ryft_core::{
    Add, ComparisonDirection, Concatenate, DataType, Dimension, Div, Mul, Neg, Parameter, Parameterized, Shape, Sub,
};

use crate::macros::parameterized_state;
use crate::{
    Optimizer, OptimizerError, OptimizerValue, UpdateArguments, convert_to, filled_statistics, increment_count,
    initial_count, inner_product, statistic_data_type, validate_parameters, validate_structure,
};

// TODO(eaplatanios): Review this module.

parameterized_state! {
    /// History used by [`ScaleByLbfgs`] to precondition the next update.
    ///
    /// The previous parameters, incoming updates, and their differences have the same structure `S`. For a parameter of
    /// shape `[d₁, …, dₙ]`, each difference history has shape `[m, d₁, …, dₙ]`, where `m` is the memory size. Entries
    /// run from oldest to newest. Unused entries start at zero.
    ///
    /// Each parameter determines the precision of its history, including the incoming updates. An `F64` parameter uses
    /// `F64`, and all other parameters use `F32`. The shared weights use `F64` if any parameter uses `F64` and `F32`
    /// otherwise.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ScaleByLbfgsState<P, S> with family ScaleByLbfgsStateFamily {
        /// Number of completed updates, stored as a rank-0 `I32` array.
        count: P,

        /// Parameters supplied to the last update, or zeros before the first update.
        parameters: S,

        /// Incoming updates before preconditioning, or zeros before the first update.
        updates: S,

        /// Differences between successive parameters, stacked along a leading history dimension.
        parameter_difference_memory: S,

        /// Differences between successive incoming updates, stacked along a leading history dimension.
        update_difference_memory: S,

        /// One weight `ρ = 1 / ⟨δu, δw⟩` per pair of differences. Unused pairs and pairs with zero inner product have
        /// weight zero.
        weight_memory: P,
    }
}

impl<P: Parameter, S> ScaleByLbfgsState<P, S> {
    /// Returns the number of completed updates as a rank-0 `I32` array. The count saturates at `i32::MAX`.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the parameters supplied to the last update, or zeros before the first update.
    #[inline]
    pub fn parameters(&self) -> &S {
        &self.parameters
    }

    /// Returns the last incoming updates before preconditioning, or zeros before the first update.
    #[inline]
    pub fn updates(&self) -> &S {
        &self.updates
    }

    /// Returns the parameter differences from oldest to newest along the leading dimension of each leaf.
    #[inline]
    pub fn parameter_difference_memory(&self) -> &S {
        &self.parameter_difference_memory
    }

    /// Returns the differences of incoming updates from oldest to newest along the leading dimension of each leaf.
    #[inline]
    pub fn update_difference_memory(&self) -> &S {
        &self.update_difference_memory
    }

    /// Returns the weights in history order. Each weight applies to all leaves of the corresponding pair of
    /// differences.
    #[inline]
    pub fn weight_memory(&self) -> &P {
        &self.weight_memory
    }
}

/// Multiplies an incoming update `uₖ` by a limited-memory BFGS approximation `Pₖ` of the inverse Hessian. For
/// minimization, supply gradients, then negate and scale the result `Pₖ uₖ` and usually run a line search.
/// [`Lbfgs`](crate::Lbfgs) combines these steps.
///
/// At step `k`, the parameters `wₖ` and incoming updates `uₖ` give a new pair of differences `δwₖ = wₖ − wₖ₋₁` and `δuₖ
/// = uₖ − uₖ₋₁`. The pair replaces the oldest one in [`ScaleByLbfgsState`]. Its weight is `ρₖ = 1 / ⟨δuₖ, δwₖ⟩`, with
/// zero weight for a zero inner product. Negative inner products retain their sign. The first step has no previous
/// inputs, so both differences are zero.
///
/// The two-loop recursion in Algorithm 7.4 of [Nocedal and Wright (2006)](https://doi.org/10.1007/978-0-387-40065-5)
/// uses the last `m` pairs, with `m = 10` by default. Between the two passes, it applies the scaled identity `γₖ I`. On
/// the first step, `γ₀ = 1 / max(1, ‖u₀‖)` limits the output norm to one. Later, `γₖ = ⟨δuₖ, δwₖ⟩ / ‖δuₖ‖²`, with `γₖ =
/// 1` when `δuₖ` is zero. Disabling scaling sets `γₖ = 1` on every step.
///
/// Inner products and norms span all leaves. The recursion uses at least `F32` precision and returns each leaf in its
/// incoming data type. This transformation needs no extra [`UpdateArguments`].
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByLbfgs {
    /// Number of pairs of differences to retain.
    memory_size: usize,

    /// Whether each recursion starts from the scaled identity `γₖ I`.
    scale_initial_preconditioner: bool,
}

impl ScaleByLbfgs {
    /// Creates a preconditioner that retains ten pairs of differences and scales the initial identity matrix.
    #[inline]
    pub fn new() -> Self {
        Self { memory_size: 10, scale_initial_preconditioner: true }
    }

    /// Sets the number of pairs of differences to retain. Increasing `memory_size` adds one history entry per parameter
    /// and per incoming update for each additional pair.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `memory_size` is zero.
    pub fn with_memory_size(mut self, memory_size: usize) -> Result<Self, OptimizerError> {
        if memory_size == 0 {
            return Err(OptimizerError::InvalidConfiguration {
                message: "`memory_size` must be positive but got `0`".to_string(),
            });
        }
        self.memory_size = memory_size;
        Ok(self)
    }

    /// Chooses the matrix between the two passes of the recursion. The default (`true`) scales the identity using the
    /// first update norm and then the most recent pair of differences. Pass `false` to use the identity on every step.
    #[inline]
    pub fn with_scale_initial_preconditioner(mut self, scale_initial_preconditioner: bool) -> Self {
        self.scale_initial_preconditioner = scale_initial_preconditioner;
        self
    }

    /// Returns the number of pairs of differences retained in the history.
    #[inline]
    pub fn memory_size(&self) -> usize {
        self.memory_size
    }

    /// Returns whether the recursion scales its initial identity matrix.
    #[inline]
    pub fn scale_initial_preconditioner(&self) -> bool {
        self.scale_initial_preconditioner
    }

    /// Drops the oldest entry along the leading dimension of `memory` and appends `entry` in the storage data type. The
    /// leading extent stays equal to the configured memory size.
    fn push<P: OptimizerValue>(&self, memory: &P, entry: &P) -> Result<P, OptimizerError> {
        let entry = stacked(&convert_to(entry, memory.r#type().data_type())?)?;
        if self.memory_size == 1 {
            return Ok(entry);
        }
        let kept = memory.slice_axis(0, 1, self.memory_size, 1)?;
        Ok(Concatenate::concatenate([&kept, &entry], 0)?)
    }
}

impl Default for ScaleByLbfgs {
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByLbfgs {
    type State<S: Parameterized<P>> = ScaleByLbfgsState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let count = initial_count("ScaleByLbfgs", parameters)?;
        let structure = parameters.parameter_structure();
        let zeros = filled_statistics(parameters, 0.0, None)?.into_parameters().collect::<Vec<_>>();
        let memory = zeros
            .iter()
            .map(|zero| Ok(Concatenate::concatenate(std::iter::repeat_n(&stacked(zero)?, self.memory_size), 0)?))
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        let weight = convert_to(&count, weight_data_type(&zeros))?.fill_like(0f64)?.reshape([1])?;

        Ok(ScaleByLbfgsState {
            count,
            parameters: S::from_parameters(structure.clone(), zeros.clone())?,
            updates: S::from_parameters(structure.clone(), zeros)?,
            parameter_difference_memory: S::from_parameters(structure.clone(), memory.clone())?,
            update_difference_memory: S::from_parameters(structure, memory)?,
            weight_memory: Concatenate::concatenate(std::iter::repeat_n(&weight, self.memory_size), 0)?,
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
        validate_structure("parameters", &paths, &state.parameters)?;
        validate_structure("updates", &paths, &state.updates)?;
        validate_structure("parameter_difference_memory", &paths, &state.parameter_difference_memory)?;
        validate_structure("update_difference_memory", &paths, &state.update_difference_memory)?;

        // Narrowing a parameter to the gradient data type before taking differences can make consecutive iterates
        // indistinguishable. Use parameter history precision for positions and the wider precision for the products.
        let current_parameters = parameters
            .parameters()
            .zip(state.parameters.parameters())
            .map(|(parameter, previous)| convert_to(parameter, previous.r#type().data_type()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut updates = Vec::with_capacity(paths.len());
        let mut data_types = Vec::with_capacity(paths.len());
        for (gradient, parameter) in gradients.parameters().zip(&current_parameters) {
            let data_type = gradient.r#type().data_type();
            data_types.push(data_type);
            let precision = if parameter.r#type().data_type() == DataType::F64 {
                DataType::F64
            } else {
                statistic_data_type(data_type)
            };
            updates.push(convert_to(gradient, precision)?);
        }

        // The initial zeros are placeholders. Only take differences once the history contains actual inputs.
        let weight_type = weight_data_type(&updates);
        let started = state.count.compare(&state.count.fill_like(0i32)?, ComparisonDirection::GreaterThan)?;
        let mut parameter_differences = Vec::with_capacity(paths.len());
        let mut update_differences = Vec::with_capacity(paths.len());
        for (((parameter, update), previous_parameter), previous_update) in current_parameters
            .iter()
            .zip(&updates)
            .zip(state.parameters.parameters())
            .zip(state.updates.parameters())
        {
            let parameter_difference = Sub::sub(parameter, previous_parameter)?;
            let update_difference = Sub::sub(update, &convert_to(previous_update, update.r#type().data_type())?)?;
            parameter_differences.push(started.select(&parameter_difference, &parameter_difference.fill_like(0f64)?)?);
            update_differences.push(started.select(&update_difference, &update_difference.fill_like(0f64)?)?);
        }

        let curvature =
            convert_to(&inner_product("curvature", &update_differences, &parameter_differences)?, weight_type)?;
        let zero = curvature.fill_like(0f64)?;
        let one = curvature.fill_like(1f64)?;
        let orthogonal = curvature.compare(&zero, ComparisonDirection::Equal)?;
        let weight = orthogonal.select(&zero, &Div::div(&one, &orthogonal.select(&one, &curvature)?)?)?;

        let parameter_difference_memory = state
            .parameter_difference_memory
            .parameters()
            .zip(&parameter_differences)
            .map(|(memory, difference)| self.push(memory, difference))
            .collect::<Result<Vec<_>, _>>()?;
        let update_difference_memory = state
            .update_difference_memory
            .parameters()
            .zip(&update_differences)
            .map(|(memory, difference)| self.push(memory, difference))
            .collect::<Result<Vec<_>, _>>()?;
        let weight_memory = self.push(&state.weight_memory, &weight)?;

        // Guard the divisions before selection so their derivatives stay finite at a zero norm.
        let identity_scale = if self.scale_initial_preconditioner {
            let squared_norm =
                convert_to(&inner_product("norm", &update_differences, &update_differences)?, weight_type)?;
            let unchanged = squared_norm.compare(&zero, ComparisonDirection::Equal)?;
            let scale = unchanged.select(&one, &Div::div(&curvature, &unchanged.select(&one, &squared_norm)?)?)?;
            let update_squared_norm = convert_to(&inner_product("norm", &updates, &updates)?, weight_type)?;
            let capped_inverse_norm = Div::div(&one, &update_squared_norm.max(&one)?.sqrt()?)?;
            started.select(&scale, &capped_inverse_norm)?
        } else {
            one
        };

        // Visit the newest pair first. Reversing the saved coefficients in the second pass pairs each one with its
        // original differences, now in chronological order.
        let weights = convert_to(&weight_memory, weight_type)?;
        let mut preconditioned = updates.clone();
        let mut alphas = Vec::with_capacity(self.memory_size);
        for index in (0..self.memory_size).rev() {
            let parameter_difference = differences(&parameter_difference_memory, index)?;
            let update_difference = differences(&update_difference_memory, index)?;
            let weight = entry(&weights, index)?;
            let alpha = Mul::mul(
                &weight,
                &convert_to(&inner_product("alpha", &parameter_difference, &preconditioned)?, weight_type)?,
            )?;
            preconditioned = add_scaled(&preconditioned, &Neg::neg(&alpha)?, &update_difference)?;
            alphas.push(alpha);
        }

        preconditioned = preconditioned
            .iter()
            .map(|leaf| Ok(Mul::mul(&convert_to(&identity_scale, leaf.r#type().data_type())?, leaf)?))
            .collect::<Result<Vec<_>, OptimizerError>>()?;

        for (index, alpha) in alphas.into_iter().rev().enumerate() {
            let parameter_difference = differences(&parameter_difference_memory, index)?;
            let update_difference = differences(&update_difference_memory, index)?;
            let weight = entry(&weights, index)?;
            let beta = Mul::mul(
                &weight,
                &convert_to(&inner_product("beta", &update_difference, &preconditioned)?, weight_type)?,
            )?;
            preconditioned = add_scaled(&preconditioned, &Sub::sub(&alpha, &beta)?, &parameter_difference)?;
        }

        let structure = gradients.parameter_structure();
        let preconditioned = preconditioned
            .into_iter()
            .zip(data_types)
            .map(|(leaf, data_type)| convert_to(&leaf, data_type))
            .collect::<Result<Vec<_>, _>>()?;

        // A wider gradient can participate in the products without changing the storage type of the state.
        let updates = updates
            .into_iter()
            .zip(state.updates.parameters())
            .map(|(update, previous)| convert_to(&update, previous.r#type().data_type()))
            .collect::<Result<Vec<_>, _>>()?;
        let state = ScaleByLbfgsState {
            count: increment_count(&state.count)?,
            parameters: S::from_parameters(structure.clone(), current_parameters)?,
            updates: S::from_parameters(structure.clone(), updates)?,
            parameter_difference_memory: S::from_parameters(structure.clone(), parameter_difference_memory)?,
            update_difference_memory: S::from_parameters(structure.clone(), update_difference_memory)?,
            weight_memory,
        };
        Ok((S::from_parameters(structure, preconditioned)?, state))
    }
}

/// Returns `value` reshaped to have a leading dimension with extent `1`.
fn stacked<P: OptimizerValue>(value: &P) -> Result<P, OptimizerError> {
    let r#type = value.r#type();
    let dimensions = once(Dimension::Static(1)).chain(r#type.shape().dimensions().iter().cloned()).collect();
    Ok(value.reshape(Shape::new(dimensions))?)
}

/// Returns the entry at `index` along the leading dimension of `memory`, without that dimension.
fn entry<P: OptimizerValue>(memory: &P, index: usize) -> Result<P, OptimizerError> {
    let r#type = memory.r#type();
    let shape = Shape::new(r#type.shape().dimensions()[1..].to_vec());
    Ok(memory.slice_axis(0, index, index + 1, 1)?.reshape(shape)?)
}

/// Returns the differences for all leaves at history position `index`.
fn differences<P: OptimizerValue>(memory: &[P], index: usize) -> Result<Vec<P>, OptimizerError> {
    memory.iter().map(|memory| entry(memory, index)).collect()
}

/// Returns `leaves + scale · directions`, converting the rank-0 `scale` and each direction to the corresponding leaf's
/// data type.
fn add_scaled<P: OptimizerValue>(leaves: &[P], scale: &P, directions: &[P]) -> Result<Vec<P>, OptimizerError> {
    leaves
        .iter()
        .zip(directions)
        .map(|(leaf, direction)| {
            let data_type = leaf.r#type().data_type();
            let direction = convert_to(direction, data_type)?;
            Ok(Add::add(leaf, &Mul::mul(&convert_to(scale, data_type)?, &direction)?)?)
        })
        .collect()
}

/// Chooses `F64` if any leaf uses `F64` and `F32` otherwise. One scalar weight multiplies the whole structure.
fn weight_data_type<P: OptimizerValue>(leaves: &[P]) -> DataType {
    if leaves.iter().any(|leaf| leaf.r#type().data_type() == DataType::F64) { DataType::F64 } else { DataType::F32 }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::Array;

    use crate::tests::{assert_parity, parity_quadratic_updates, state_paths};
    use crate::{Chain, Scale};

    use super::*;

    /// Starts at `initial` and records the `f32` parameters after each step `w ← w − P u`. Here `u` is the gradient of
    /// `Σᵢ ½ aᵢ wᵢ²` and `curvatures` supplies the coefficients `aᵢ`.
    fn quadratic_iterates(lbfgs: &ScaleByLbfgs, initial: &[f32], curvatures: &[f32], steps: usize) -> Vec<Vec<f32>> {
        let curvatures = Array::vector(curvatures.to_vec()).unwrap();
        let mut parameters = vec![Array::vector(initial.to_vec()).unwrap()];
        let mut state = lbfgs.initialize(&parameters).unwrap();
        let mut iterates = Vec::new();
        for _ in 0..steps {
            let gradients = vec![Mul::mul(&curvatures, &parameters[0]).unwrap()];
            let (updates, next_state) = lbfgs.update(gradients, state, &parameters, &UpdateArguments::new()).unwrap();
            parameters = vec![Sub::sub(&parameters[0], &updates[0]).unwrap()];
            iterates.push(parameters[0].elements::<f32>().unwrap());
            state = next_state;
        }
        iterates
    }

    #[test]
    fn test_scale_by_lbfgs_new() {
        let lbfgs = ScaleByLbfgs::new();
        assert_eq!(lbfgs.memory_size(), 10);
        assert!(lbfgs.scale_initial_preconditioner());
        assert_eq!(ScaleByLbfgs::default(), lbfgs);
    }

    #[test]
    fn test_scale_by_lbfgs_with_memory_size() {
        assert_eq!(ScaleByLbfgs::new().with_memory_size(3).unwrap().memory_size(), 3);
        assert!(matches!(
            ScaleByLbfgs::new().with_memory_size(0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`memory_size` must be positive but got `0`",
        ));
    }

    #[test]
    fn test_scale_by_lbfgs_with_scale_initial_preconditioner() {
        // With scaling disabled and an empty history, the first update is the gradient itself. This gives `w = 0.1 − 4
        // · 0.1 = −0.3`.
        let lbfgs = ScaleByLbfgs::new().with_scale_initial_preconditioner(false);
        assert!(!lbfgs.scale_initial_preconditioner());
        assert_eq!(quadratic_iterates(&lbfgs, &[0.1], &[4.0], 1), vec![vec![0.1f32 - 4.0 * 0.1]]);
    }

    #[test]
    fn test_scale_by_lbfgs_initialize() {
        assert_eq!(
            state_paths(&ScaleByLbfgs::new()),
            vec![
                "$.count",
                "$.parameters[\"bias\"]",
                "$.parameters[\"weights\"]",
                "$.updates[\"bias\"]",
                "$.updates[\"weights\"]",
                "$.parameter_difference_memory[\"bias\"]",
                "$.parameter_difference_memory[\"weights\"]",
                "$.update_difference_memory[\"bias\"]",
                "$.update_difference_memory[\"weights\"]",
                "$.weight_memory",
            ],
        );
        let state = ScaleByLbfgs::new()
            .with_memory_size(3)
            .unwrap()
            .initialize(&vec![Array::vector(vec![1.0f32, 2.0]).unwrap()])
            .unwrap();
        assert_eq!(state.parameter_difference_memory()[0], Array::matrix(3, 2, vec![0.0f32; 6]).unwrap());
        assert_eq!(state.weight_memory(), &Array::vector(vec![0.0f32; 3]).unwrap());
    }

    #[test]
    fn test_scale_by_lbfgs_update() {
        // For `f(w) = ½ · 4 · w²` at `w = 0.1`, the first update is `min(1, 1 / 0.4) · 0.4 = 0.4`, so `w = −0.3`. The
        // pair `δw = −0.4` and `δu = −1.6` gives `ρ = 1 / 0.64` and `γ = 0.64 / 2.56 = 1 / 4`. The second update is the
        // Newton step `u / 4 = w`, which takes `w` to zero in exact arithmetic.
        let lbfgs = ScaleByLbfgs::new();
        let iterates = quadratic_iterates(&lbfgs, &[0.1], &[4.0], 2);
        assert!((iterates[0][0] + 0.3).abs() < 1e-6);
        assert!(iterates[1][0].abs() < 1e-6);

        // For `f(w) = ½ · (w₁² + 2 · w₂²)` at `w = (1, 1)`, subtracting `u / ‖u‖ = (1, 2) / √5` gives `w ≈ (0.55279,
        // 0.10557)`. The only pair so far has `δw ≈ (−0.44721, −0.89443)` and `δu ≈ (−0.44721, −1.78885)`, so `ρ = 1 /
        // 1.8` and `γ = 1.8 / 3.4`. The first pass gives `α = ρ · ⟨δw, u⟩ ≈ −0.24226` and `v = γ · (u − α · δu) ≈
        // (0.23529, −0.11765)`. The second gives `β = ρ · ⟨δu, v⟩ ≈ 0.05846` and `v + (α − β) · δw ≈ (0.36978,
        // 0.15132)`. Both memory sizes therefore give `w ≈ (0.18301, −0.04575)`.
        for memory_size in [1, 5] {
            let lbfgs = ScaleByLbfgs::new().with_memory_size(memory_size).unwrap();
            let iterates = quadratic_iterates(&lbfgs, &[1.0, 1.0], &[1.0, 2.0], 2);
            assert!((iterates[0][0] - 0.55279).abs() < 1e-5 && (iterates[0][1] - 0.10557).abs() < 1e-5);
            assert!((iterates[1][0] - 0.18301).abs() < 1e-5 && (iterates[1][1] + 0.04575).abs() < 1e-5);
        }
    }

    #[test]
    fn test_scale_by_lbfgs_update_mixed_precision_history() {
        // The gradients of `(x − 16,777,215)²` fit in `F32`. The two positions round to the same `F32` value, so
        // narrowing them would erase the parameter difference.
        let optimizer = ScaleByLbfgs::new().with_memory_size(2).unwrap();
        let first = Array::scalar(16_777_217f64).unwrap();
        let second = Array::scalar(16_777_216f64).unwrap();
        let arguments = UpdateArguments::new();
        let state = optimizer.initialize(&first).unwrap();

        let (update, state) = optimizer.update(Array::scalar(4f32).unwrap(), state, &first, &arguments).unwrap();
        assert_eq!(update, Array::scalar(1f32).unwrap());
        assert_eq!(state.parameters(), &first);

        let (update, state) = optimizer.update(Array::scalar(2f32).unwrap(), state, &second, &arguments).unwrap();
        assert_eq!(update, Array::scalar(1f32).unwrap());
        assert_eq!(state.count(), &Array::scalar(2i32).unwrap());
        assert_eq!(state.updates(), &Array::scalar(2f64).unwrap());
        assert_eq!(state.parameter_difference_memory(), &Array::vector(vec![0f64, -1.0]).unwrap());
        assert_eq!(state.update_difference_memory(), &Array::vector(vec![0f64, -2.0]).unwrap());
        assert_eq!(state.weight_memory(), &Array::vector(vec![0f64, 0.5]).unwrap());
    }

    #[test]
    fn test_scale_by_lbfgs_update_reference_trajectory() {
        // Optax 9ecde04b produced these updates with `optax.chain(optax.scale_by_lbfgs(memory_size=3),
        // optax.scale(-0.1))` on the parity quadratic.
        const SCALE_BY_LBFGS: [[f32; 9]; 5] = [
            [
                0.0061134645,
                0.048907716,
                -0.036680788,
                -0.0,
                0.018340394,
                0.0137552945,
                0.073361576,
                -0.015283661,
                0.009170197,
            ],
            [0.036013864, 0.20157018, -0.08627221, -0.0, 0.1080417, 0.068861336, 0.30235562, -0.049468886, 0.021568146],
            [0.03913537, 0.1758203, -0.092676185, -0.0, 0.11740615, 0.065763354, 0.26373047, -0.043458644, 0.023169016],
            [0.03860979, 0.15870826, -0.07738377, -0.0, 0.11582937, 0.060231682, 0.23806217, -0.039662324, 0.019345937],
            [0.036424335, 0.141905, -0.07143996, -0.0, 0.10927295, 0.054276194, 0.21285756, -0.035207745, 0.017859958],
        ];

        // Optax 9ecde04b produced these updates with `optax.chain(optax.scale_by_lbfgs(memory_size=3,
        // scale_init_precond=False), optax.scale(-0.1))` on the parity quadratic.
        const SCALE_BY_LBFGS_IDENTITY: [[f32; 9]; 5] = [
            [0.05, 0.4, -0.3, -0.0, 0.15, 0.112500004, 0.6, -0.125, 0.075],
            [
                0.047017634,
                0.18636994,
                0.002550888,
                -0.0,
                0.14105293,
                0.0791031,
                0.27955496,
                -0.028588852,
                -0.00063772337,
            ],
            [0.046976067, 0.13838315, -0.17232063, -0.0, 0.1409282, 0.060748786, 0.20757468, -0.04467864, 0.04308016],
            [
                0.039196193,
                0.15743689,
                0.0014202237,
                -0.0,
                0.117588595,
                0.053009685,
                0.23615544,
                -0.039248496,
                -0.0003550544,
            ],
            [
                0.030433595,
                0.113068365,
                -0.09420384,
                -0.0,
                0.09130078,
                0.046439055,
                0.16960232,
                -0.018099068,
                0.02355096,
            ],
        ];

        let lbfgs = ScaleByLbfgs::new().with_memory_size(3).unwrap();
        let optimizer = Chain::new(lbfgs.clone(), Scale::new(-0.1).unwrap());
        assert_parity(&parity_quadratic_updates(&optimizer, 5), &SCALE_BY_LBFGS);
        let optimizer = Chain::new(lbfgs.with_scale_initial_preconditioner(false), Scale::new(-0.1).unwrap());
        assert_parity(&parity_quadratic_updates(&optimizer, 5), &SCALE_BY_LBFGS_IDENTITY);
    }
}
