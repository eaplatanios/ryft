//! Precondition gradients with limited-memory BFGS.
//!
//! [`ScaleByLbfgs`] estimates how the inverse Hessian acts on an incoming gradient from recent changes in parameters
//! and gradients. It leaves the sign and the step size to subsequent transformations. For a complete minimizer with a
//! learning rate schedule and a line search, use [`Lbfgs`](crate::Lbfgs).

use std::fmt::Display;

use ryft_core::{Add, Concatenate, DataType, Dimension, Div, Mul, Neg, Parameter, Parameterized, Sub};

use crate::macros::parameterized_state;
use crate::transformations::normalization::scaled_global_norm;
use crate::{
    Optimizer, OptimizerError, OptimizerValue, UpdateArguments, convert_to, filled_statistics, increment_count,
    initial_count, inner_product, maximum_finite, statistic_data_type, statistic_type_for, validate_count,
    validate_parameters, validate_statistics, validate_structure,
};

// TODO(eaplatanios): Review this module.

parameterized_state! {
    /// History used by [`ScaleByLbfgs`] to precondition the next update.
    ///
    /// The previous parameters, incoming updates, and their differences have the same structure `S`. For a parameter of
    /// shape `[d₁, …, dₙ]`, each difference history has shape `[m, d₁, …, dₙ]`, where `m` is the memory size. Entries
    /// run from oldest to newest. Unused entries contain zeros.
    ///
    /// Each parameter determines the precision of its history, including the incoming updates. An `f64` parameter uses
    /// `f64`, and all other parameters use `f32`. The shared weights use `f64` if any parameter uses `f64` and `f32`
    /// otherwise.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ScaleByLbfgsState<P, S> with family ScaleByLbfgsStateFamily {
        /// Number of completed updates, stored as a rank-0 `i32` array.
        count: P,

        /// Parameters supplied to the last update, or zeros before the first update.
        parameters: S,

        /// Incoming updates before preconditioning, or zeros before the first update.
        updates: S,

        /// Differences between successive parameters, stacked along a leading history dimension.
        parameter_difference_memory: S,

        /// Differences between successive incoming updates, stacked along a leading history dimension.
        update_difference_memory: S,

        /// One weight `ρ = 1 / ⟨δu, δw⟩` per retained pair of differences. Unused entries have weight zero.
        weight_memory: P,
    }
}

impl<P: Parameter, S> ScaleByLbfgsState<P, S> {
    /// Returns the number of completed updates as a rank-0 `i32` array. The count saturates at `i32::MAX`.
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
/// At step `k`, the parameters `wₖ` and incoming updates `uₖ` give a new pair of differences `δwₖ = wₖ − wₖ₋₁` and
/// `δuₖ = uₖ − uₖ₋₁`. A usable pair replaces the oldest one in [`ScaleByLbfgsState`] and receives weight
/// `ρₖ = 1 / ⟨δuₖ, δwₖ⟩`. Unusable pairs, including those with nonpositive curvature, leave the history intact.
/// The first step stores no pair because it has no previous inputs. Both samples round to history precision before
/// subtraction, even when the incoming gradient has higher precision.
///
/// The two-loop recursion in Algorithm 7.4 of [Nocedal and Wright (2006)](https://doi.org/10.1007/978-0-387-40065-5)
/// uses the last `m` pairs, with `m = 10` by default. Between the two passes, it applies the scaled identity `γₖ I`. On
/// the first step, `γ₀ = 1 / max(1, ‖u₀‖)` limits the norm to one. Unlike Optax, Ryft differentiates through this
/// normalization. Later, `γₖ = ⟨δu, δw⟩ / ‖δu‖²` uses the newest retained pair and defaults to `1` if the history is
/// empty. Disabling scaling sets `γₖ = 1` throughout.
///
/// Inner products and norms span all leaves. The recursion uses `f64` if any parameter or incoming update uses `f64`
/// and `f32` otherwise. Each result keeps its incoming data type. This rule needs no extra [`UpdateArguments`].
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
    /// first update norm and then the newest retained pair. Pass `false` to use the identity on every step.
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

    /// Validates the history, then replaces its oldest entry with `entry` when the pair is usable.
    /// The leading extent stays equal to the memory size.
    fn push<P: OptimizerValue>(
        &self,
        name: impl Display,
        memory: &P,
        entry: &P,
        usable: &P,
    ) -> Result<P, OptimizerError> {
        let memory_type = memory.r#type();
        let dimensions = memory_type.shape().dimensions();
        if dimensions.first() != Some(&Dimension::Static(self.memory_size))
            || &dimensions[1..] != entry.r#type().shape().dimensions()
        {
            return Err(OptimizerError::StructureMismatch {
                message: format!(
                    "expected {name} to have history depth `{}` and entry shape `{}` but got shape `{}`",
                    self.memory_size,
                    entry.r#type().shape(),
                    memory_type.shape(),
                ),
            });
        }

        // Narrowing an accepted pair here could replace a finite difference by infinity.
        let expected = entry.r#type().data_type();
        let actual = memory_type.data_type();
        if actual != expected {
            return Err(OptimizerError::StructureMismatch {
                message: format!("expected {name} to use `{expected}` but got `{actual}`"),
            });
        }

        let entry = entry.expand_dimensions(0)?;
        let pushed = if self.memory_size == 1 {
            entry
        } else {
            let kept = memory.slice_axis(0, 1, self.memory_size, 1)?;
            Concatenate::concatenate([&kept, &entry], 0)?
        };
        Ok(usable.select(&pushed, memory)?)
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
        let memory =
            zeros.iter().map(|zero| zero.broadcast_leading([self.memory_size])).collect::<Result<Vec<_>, _>>()?;
        let weight_memory = convert_to(&count, statistic_type_for(&zeros))?.broadcast_leading([self.memory_size])?;

        Ok(ScaleByLbfgsState {
            count,
            parameters: S::from_parameters(structure.clone(), zeros.clone())?,
            updates: S::from_parameters(structure.clone(), zeros)?,
            parameter_difference_memory: S::from_parameters(structure.clone(), memory.clone())?,
            update_difference_memory: S::from_parameters(structure, memory)?,
            weight_memory,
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
        validate_count("count", &state.count)?;
        validate_statistics("parameters", &paths, &state.parameters, parameters)?;
        validate_statistics("updates", &paths, &state.updates, parameters)?;
        validate_structure("parameter_difference_memory", &paths, &state.parameter_difference_memory)?;
        validate_structure("update_difference_memory", &paths, &state.update_difference_memory)?;
        let storage_type = state.weight_memory.r#type().data_type();
        if !matches!(storage_type, DataType::F32 | DataType::F64) {
            return Err(OptimizerError::StructureMismatch {
                message: format!("expected `weight_memory` to use `f32` or `f64` but got `{storage_type}`"),
            });
        }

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

        // Use the same rounding for both samples of each difference. Keep the full current gradient for the recursion.
        let stored_updates = updates
            .iter()
            .zip(state.updates.parameters())
            .map(|(update, previous)| convert_to(update, previous.r#type().data_type()))
            .collect::<Result<Vec<_>, _>>()?;
        let parameter_differences = current_parameters
            .iter()
            .zip(state.parameters.parameters())
            .map(|(current, previous)| Sub::sub(current, previous))
            .collect::<Result<Vec<_>, _>>()?;
        let update_differences = stored_updates
            .iter()
            .zip(state.updates.parameters())
            .map(|(current, previous)| Sub::sub(current, previous))
            .collect::<Result<Vec<_>, _>>()?;

        // A zero weight alone cannot discard an infinite difference. Keep the old history when the weight or scale
        // would be unusable. The first update has no previous sample.
        let weight_type = statistic_type_for(&updates);
        let curvature = inner_product("curvature", &update_differences, &parameter_differences, weight_type)?;
        let zero = curvature.fill_like(0f64)?;
        let one = curvature.fill_like(1f64)?;
        let infinity = curvature.fill_like(f64::INFINITY)?;
        let started = state.count.greater_than(&state.count.fill_like(0i32)?)?;
        let maximum = maximum_finite(weight_type).min(maximum_finite(storage_type));
        let usable = started
            .and(&curvature.greater_than(&zero.fill_like(1.0 / maximum)?)?)?
            .and(&curvature.less_than(&infinity)?)?;
        let weight = Div::div(&one, &usable.select(&curvature, &one)?)?;
        let weight = convert_to(&weight, storage_type)?;
        let mut usable = usable.and(&weight.greater_than(&weight.fill_like(0f64)?)?)?;

        if self.scale_initial_preconditioner {
            let squared_norm = inner_product("norm", &update_differences, &update_differences, weight_type)?;
            (_, usable) = preconditioner_scale(&curvature, &squared_norm, &usable, &zero, &one, &infinity)?;
        }

        let parameter_difference_memory = state
            .parameter_difference_memory
            .into_parameters()
            .zip(&parameter_differences)
            .zip(&paths)
            .map(|((memory, difference), path)| {
                self.push(format_args!("`parameter_difference_memory` at `{path}`"), &memory, difference, &usable)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let update_difference_memory = state
            .update_difference_memory
            .into_parameters()
            .zip(&update_differences)
            .zip(&paths)
            .map(|((memory, difference), path)| {
                self.push(format_args!("`update_difference_memory` at `{path}`"), &memory, difference, &usable)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let weight_memory = self.push("`weight_memory`", &state.weight_memory, &weight, &usable)?;

        let weights = convert_to(&weight_memory, weight_type)?;
        let initial_scale = if self.scale_initial_preconditioner {
            // Apply the cap before dividing so a large gradient cannot overflow its squared norm and a tiny
            // gradient cannot overflow its reciprocal.
            let (magnitude, norm) = scaled_global_norm(&updates)?.unwrap();
            let capped = Mul::mul(&norm, &magnitude.minimum(&one)?)?.maximum(&one)?;
            Div::div(&Div::div(&one, &capped)?, &magnitude.maximum(&one)?)?
        } else {
            one.clone()
        };
        let mut preconditioned = updates;
        let mut history = Vec::with_capacity(self.memory_size);

        // Visit the newest pair first. Save its slices with the coefficient for the second pass so each entry only
        // needs to be extracted once.
        for index in (0..self.memory_size).rev() {
            let parameter_difference = differences(&parameter_difference_memory, index)?;
            let update_difference = differences(&update_difference_memory, index)?;
            let weight = weights.index_axis(0, index, false)?;
            let alpha =
                Mul::mul(&weight, &inner_product("alpha", &parameter_difference, &preconditioned, weight_type)?)?;
            preconditioned = add_scaled(&preconditioned, &Neg::neg(&alpha)?, &update_difference)?;
            history.push((alpha, weight, parameter_difference, update_difference));
        }

        let identity_scale = if self.scale_initial_preconditioner {
            let (_, weight, parameter_differences, update_differences) = history.first().unwrap();
            let curvature = inner_product("curvature", update_differences, parameter_differences, weight_type)?;
            let squared_norm = inner_product("norm", update_differences, update_differences, weight_type)?;
            let has_pair = weight.greater_than(&zero)?;
            let (scale, valid) = preconditioner_scale(&curvature, &squared_norm, &has_pair, &zero, &one, &infinity)?;
            started.select(&valid.select(&scale, &one)?, &initial_scale)?
        } else {
            one
        };

        // Keep the shared scale at full precision. It can be too small for a leaf even when the product fits.
        preconditioned = preconditioned
            .iter()
            .map(|update| Mul::mul(&identity_scale, update))
            .collect::<Result<Vec<_>, _>>()?;

        for (alpha, weight, parameter_difference, update_difference) in history.into_iter().rev() {
            let beta = Mul::mul(&weight, &inner_product("beta", &update_difference, &preconditioned, weight_type)?)?;
            preconditioned = add_scaled(&preconditioned, &Sub::sub(&alpha, &beta)?, &parameter_difference)?;
        }

        let structure = gradients.parameter_structure();
        let preconditioned = preconditioned
            .into_iter()
            .zip(data_types)
            .map(|(update, data_type)| convert_to(&update, data_type))
            .collect::<Result<Vec<_>, _>>()?;

        let state = ScaleByLbfgsState {
            count: increment_count(&state.count)?,
            parameters: S::from_parameters(structure.clone(), current_parameters)?,
            updates: S::from_parameters(structure.clone(), stored_updates)?,
            parameter_difference_memory: S::from_parameters(structure.clone(), parameter_difference_memory)?,
            update_difference_memory: S::from_parameters(structure.clone(), update_difference_memory)?,
            weight_memory,
        };
        Ok((S::from_parameters(structure, preconditioned)?, state))
    }
}

/// Returns the differences for all leaves at history position `index`.
fn differences<P: OptimizerValue>(memory: &[P], index: usize) -> Result<Vec<P>, OptimizerError> {
    Ok(memory.iter().map(|memory| memory.index_axis(0, index, false)).collect::<Result<_, _>>()?)
}

/// Returns `⟨δu, δw⟩ / ‖δu‖²` and whether the pair has a finite positive squared norm and scale.
/// Uses ones in the division for inactive pairs.
fn preconditioner_scale<P: OptimizerValue>(
    curvature: &P,
    squared_norm: &P,
    usable: &P,
    zero: &P,
    one: &P,
    infinity: &P,
) -> Result<(P, P), OptimizerError> {
    let usable = usable.and(&squared_norm.greater_than(zero)?)?.and(&squared_norm.less_than(infinity)?)?;
    let scale = Div::div(&usable.select(curvature, one)?, &usable.select(squared_norm, one)?)?;
    let usable = usable.and(&scale.greater_than(zero)?)?.and(&scale.less_than(infinity)?)?;
    Ok((scale, usable))
}

/// Returns `updates + scale · directions` in the shared precision of the rank-0 `scale`.
fn add_scaled<P: OptimizerValue>(updates: &[P], scale: &P, directions: &[P]) -> Result<Vec<P>, OptimizerError> {
    updates
        .iter()
        .zip(directions)
        .map(|(update, direction)| Ok(Add::add(update, &Mul::mul(scale, direction)?)?))
        .collect()
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, ProgramError, f16, trace};

    use crate::Chain;
    use crate::tests::{assert_parity, parity_quadratic_updates, state_paths};
    use crate::transformations::scaling::Scale;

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
        // With scaling disabled and an empty history, the first update is the gradient itself. This gives
        // `w = 0.1 − 4 · 0.1 = −0.3`.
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

        // For `f(w) = ½ · (w₁² + 2 · w₂²)` at `w = (1, 1)`, subtracting `u / ‖u‖ = (1, 2) / √5` gives
        // `w ≈ (0.55279, 0.10557)`. The only pair so far has `δw ≈ (−0.44721, −0.89443)` and
        // `δu ≈ (−0.44721, −1.78885)`, so `ρ = 1 / 1.8` and `γ = 1.8 / 3.4`. The first pass gives
        // `α = ρ · ⟨δw, u⟩ ≈ −0.24226` and `v = γ · (u − α · δu) ≈ (0.23529, −0.11765)`. The second gives
        // `β = ρ · ⟨δu, v⟩ ≈ 0.05846` and `v + (α − β) · δw ≈ (0.36978, 0.15132)`. Both memory sizes therefore give
        // `w ≈ (0.18301, −0.04575)`.
        for memory_size in [1, 5] {
            let lbfgs = ScaleByLbfgs::new().with_memory_size(memory_size).unwrap();
            let iterates = quadratic_iterates(&lbfgs, &[1.0, 1.0], &[1.0, 2.0], 2);
            assert!((iterates[0][0] - 0.55279).abs() < 1e-5 && (iterates[0][1] - 0.10557).abs() < 1e-5);
            assert!((iterates[1][0] - 0.18301).abs() < 1e-5 && (iterates[1][1] + 0.04575).abs() < 1e-5);
        }
    }

    #[test]
    fn test_scale_by_lbfgs_update_mixed_precision_history() {
        // The gradients of `(x − 16,777,215)²` fit in `f32`. The two positions round to the same `f32` value, so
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
    fn test_scale_by_lbfgs_update_staged_wide_gradient() {
        // Staging fixes the history at `f32` while the incoming gradient is `f64`. Both samples must round to the same
        // value for this linear objective.
        let optimizer = ScaleByLbfgs::new().with_memory_size(1).unwrap();
        let gradient = Array::scalar(1.00000001f64).unwrap();
        let position = Array::scalar(0f32).unwrap();
        let state = optimizer.initialize(&position).unwrap();
        let (_, program) = trace(
            |(gradient, state, position)| {
                optimizer
                    .update(gradient, state, &position, &UpdateArguments::new())
                    .map_err(|error| ProgramError::InvalidArgument { message: error.to_string() })
            },
            (gradient.clone(), state.clone(), position.clone()),
        )
        .unwrap();

        let (update, state) = program.interpret((gradient.clone(), state, position)).unwrap();
        assert_eq!(update, Array::scalar(1f64).unwrap());
        let (update, state) = program.interpret((gradient.clone(), state, Array::scalar(1f32).unwrap())).unwrap();
        assert_eq!(update, gradient);
        assert_eq!(state.updates(), &Array::scalar(1f32).unwrap());
        assert_eq!(state.weight_memory(), &Array::vector(vec![0f32]).unwrap());
    }

    #[test]
    fn test_scale_by_lbfgs_update_negative_curvature() {
        let optimizer = ScaleByLbfgs::new().with_memory_size(1).unwrap();
        let arguments = UpdateArguments::new();
        let origin = Array::scalar(0f32).unwrap();
        let position = Array::scalar(1f32).unwrap();
        let initial_gradient = Array::scalar(1f32).unwrap();
        let gradient = Array::scalar(0.5f32).unwrap();

        // The gradient falls from `1` to `0.5` as the position increases, so keeping the pair would reverse the update.
        let state = optimizer.initialize(&origin).unwrap();
        let (_, state) = optimizer.update(initial_gradient, state, &origin, &arguments).unwrap();
        let (update, state) = optimizer.update(gradient.clone(), state, &position, &arguments).unwrap();
        assert_eq!(update, gradient);
        assert_eq!(state.weight_memory(), &Array::vector(vec![0f32]).unwrap());
    }

    #[test]
    fn test_scale_by_lbfgs_update_retains_history() {
        // The accepted pair gives curvature two along the first axis and an identity scale of one half. The next
        // pair has negative curvature. Its rejection must retain both the pair and the scale on the second axis.
        let optimizer = ScaleByLbfgs::new().with_memory_size(1).unwrap();
        let arguments = UpdateArguments::new();
        let origin = Array::vector(vec![0f32, 0.0]).unwrap();
        let state = optimizer.initialize(&origin).unwrap();
        let (_, state) = optimizer.update(Array::vector(vec![1f32, 1.0]).unwrap(), state, &origin, &arguments).unwrap();
        let (_, state) = optimizer
            .update(
                Array::vector(vec![3f32, 1.0]).unwrap(),
                state,
                &Array::vector(vec![1f32, 0.0]).unwrap(),
                &arguments,
            )
            .unwrap();
        let (update, next) = optimizer
            .update(
                Array::vector(vec![2.5f32, 1.0]).unwrap(),
                state.clone(),
                &Array::vector(vec![2f32, 0.0]).unwrap(),
                &arguments,
            )
            .unwrap();

        assert_eq!(update, Array::vector(vec![1.25f32, 0.5]).unwrap());
        assert_eq!(next.weight_memory(), state.weight_memory());
        assert_eq!(next.parameter_difference_memory(), state.parameter_difference_memory());
        assert_eq!(next.update_difference_memory(), state.update_difference_memory());
    }

    #[test]
    fn test_scale_by_lbfgs_update_extreme_norms() {
        let optimizer = ScaleByLbfgs::new().with_memory_size(1).unwrap();
        let arguments = UpdateArguments::new();
        let zero = Array::scalar(0f32).unwrap();

        // The initial norm fits in `f32` even though its square does not.
        let large = Array::scalar(1e20f32).unwrap();
        let (update, _) = optimizer.update(large, optimizer.initialize(&zero).unwrap(), &zero, &arguments).unwrap();
        assert_eq!(update, Array::scalar(1f32).unwrap());

        // The reciprocal norm rounds to zero in `f32`, but both products are representable.
        let mixed = (Array::scalar(2f64.powi(200)).unwrap(), Array::scalar(2f32.powi(100)).unwrap());
        let state = optimizer.initialize(&mixed).unwrap();
        let (update, _) = optimizer.update(mixed.clone(), state, &mixed, &UpdateArguments::new()).unwrap();
        assert_eq!(update, (Array::scalar(1f64).unwrap(), Array::scalar(2f32.powi(-100)).unwrap()));

        // The last step of the quadratic reaches its minimum with a curvature too small to invert.
        let small = Array::scalar(1e-20f32).unwrap();
        let state = optimizer.initialize(&small).unwrap();
        let (_, state) = optimizer.update(small.clone(), state, &small, &arguments).unwrap();
        let (update, state) = optimizer.update(zero.clone(), state, &zero, &arguments).unwrap();
        assert_eq!(update, zero);
        assert_eq!(state.weight_memory(), &Array::vector(vec![0f32]).unwrap());

        // The new gradient is finite even though subtracting the previous gradient overflows.
        let maximum = Array::scalar(f32::MAX).unwrap();
        let state = optimizer.initialize(&zero).unwrap();
        let (_, state) = optimizer.update(Neg::neg(&maximum).unwrap(), state, &zero, &arguments).unwrap();
        let (update, state) =
            optimizer.update(maximum.clone(), state, &Array::scalar(1f32).unwrap(), &arguments).unwrap();
        assert_eq!(update, maximum);
        assert_eq!(state.update_difference_memory(), &Array::vector(vec![0f32]).unwrap());
    }

    #[test]
    fn test_scale_by_lbfgs_update_mismatched_history() {
        let parameter = Array::vector(vec![1f32, 2.0]).unwrap();
        let optimizer = ScaleByLbfgs::new().with_memory_size(2).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();
        let optimizer = optimizer.with_memory_size(1).unwrap();
        assert!(matches!(
            optimizer.update(parameter.clone(), state, &parameter, &UpdateArguments::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `parameter_difference_memory` at `$` to have history depth `1` and entry shape \
                               `[2]` but got shape `[2, 2]`",
        ));
    }

    #[test]
    fn test_scale_by_lbfgs_update_restored_history_types() {
        let parameter = Array::scalar(1f32).unwrap();
        let optimizer = ScaleByLbfgs::new().with_memory_size(1).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();
        let arguments = UpdateArguments::new();
        let integer = Array::vector(vec![0i32]).unwrap();

        let mut restored = state.clone();
        restored.weight_memory = integer.clone();
        assert!(matches!(
            optimizer.update(parameter.clone(), restored, &parameter, &arguments),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `weight_memory` to use `f32` or `f64` but got `i32`",
        ));

        let mut restored = state.clone();
        restored.weight_memory = Array::vector(vec![f16::ZERO]).unwrap();
        assert!(matches!(
            optimizer.update(parameter.clone(), restored, &parameter, &arguments),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `weight_memory` to use `f32` or `f64` but got `f16`",
        ));

        let mut restored = state.clone();
        restored.parameter_difference_memory = Array::vector(vec![f16::ZERO]).unwrap();
        assert!(matches!(
            optimizer.update(parameter.clone(), restored, &parameter, &arguments),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `parameter_difference_memory` at `$` to use `f32` but got `f16`",
        ));

        let mut restored = state;
        restored.update_difference_memory = integer;
        assert!(matches!(
            optimizer.update(parameter.clone(), restored, &parameter, &arguments),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `update_difference_memory` at `$` to use `f32` but got `i32`",
        ));
    }

    #[test]
    fn test_scale_by_lbfgs_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.chain(optax.scale_by_lbfgs(memory_size=3), optax.scale(-0.1))` on the parity
        // quadratic.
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

        // Optax 9ecde04b:
        // `optax.chain(optax.scale_by_lbfgs(memory_size=3, scale_init_precond=False), optax.scale(-0.1))` on the parity
        // quadratic.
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
