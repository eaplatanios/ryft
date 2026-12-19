//! Minimize a scalar objective with limited-memory BFGS.
//!
//! [`Lbfgs`] uses recent changes in the parameters and gradients to estimate a direction, then chooses how far to move
//! along it. The default line search needs the current objective value, its gradients, and a function that evaluates
//! both at trial points. Use [`Lbfgs::without_line_search`] to control the step with a learning rate schedule alone.

use ryft_core::{Parameter, Parameterized};

use crate::macros::parameterized_state;
use crate::{
    InitialGuessStrategy, Optimizer, OptimizerError, OptimizerValue, ScaleByLbfgs, ScaleByLbfgsState, ScaleBySchedule,
    ScaleByScheduleState, ScaleByZoomLineSearch, Schedule, UpdateArguments, promote_gradients, restore_precision,
};

// TODO(eaplatanios): Review this module.

parameterized_state! {
    /// History, schedule count, and optional line search state for [`Lbfgs`]. The preconditioner tracks parameters and
    /// gradients with structure `S`. A configured line search contributes one state of type `I`.
    ///
    /// Initialize a new state if you enable or disable the line search. [`Optimizer::update`] returns
    /// [`OptimizerError::StructureMismatch`] if the presence of line search state disagrees with the configuration.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct LbfgsState<P, S, I> with family LbfgsStateFamily {
        /// Parameter and gradient history used by [`ScaleByLbfgs`].
        lbfgs: ScaleByLbfgsState<P, S>,

        /// Step count used by [`ScaleBySchedule`], even for a constant learning rate.
        learning_rate: ScaleByScheduleState<P>,

        /// One entry for the configured line search, or an empty vector when the optimizer skips the search.
        line_search: Vec<I>,
    }
}

impl<P: Parameter, S, I> LbfgsState<P, S, I> {
    /// Returns the parameter and gradient history used to precondition the next gradient.
    #[inline]
    pub fn lbfgs(&self) -> &ScaleByLbfgsState<P, S> {
        &self.lbfgs
    }

    /// Returns the schedule state. Its count is the index of the next learning rate.
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }

    /// Returns the state of the configured line search, or [`None`] when the schedule alone controls the step.
    #[inline]
    pub fn line_search(&self) -> Option<&I> {
        self.line_search.first()
    }
}

/// Minimizes a scalar objective with the L-BFGS algorithm of [Liu and Nocedal
/// (1989)](https://doi.org/10.1007/BF01589116). Each step uses a short history of parameter and gradient differences to
/// approximate the action of the inverse Hessian without storing a dense matrix.
///
/// Pass the current gradients to [`Optimizer::update`]. For the default [`ScaleByZoomLineSearch`], supply the same
/// gradients and the current objective value in [`UpdateArguments`], along with a function that evaluates both at trial
/// parameters. The search needs the original gradients to measure the slope along the preconditioned direction. Add the
/// returned updates to the parameters with [`apply_updates`](crate::Optimizable::apply_updates).
///
/// # Update Rule
///
/// Let `t ≥ 1` count updates, `θₜ₋₁` be the current parameters, and `gₜ` be the gradient there. [`ScaleByLbfgs`]
/// computes the preconditioned gradient `p` using the two-loop recursion of Nocedal and Wright (2006, Algorithm 7.4).
/// The loops visit up to `M` stored pairs, first from newest to oldest and then in reverse. Inner products and norms
/// include all parameter leaves.
///
/// ```text
/// sₜ = θₜ₋₁ − θₜ₋₂
/// yₜ = gₜ − gₜ₋₁
/// ρₜ = 1 / ⟨yₜ, sₜ⟩
/// γₜ = ⟨yₜ, sₜ⟩ / ‖yₜ‖²
/// q  ← gₜ
/// aᵢ ← ρᵢ · ⟨sᵢ, q⟩ and then q ← q − aᵢ · yᵢ          for i from t down to t − M + 1
/// p  ← γₜ · q
/// bᵢ ← ρᵢ · ⟨yᵢ, p⟩ and then p ← p + (aᵢ − bᵢ) · sᵢ   for i from t − M + 1 up to t
/// uₜ = −αₜ · ηₜ · p
/// ```
///
/// On the first step, both differences are zero and `γ₁ = 1 / max(1, ‖g₁‖)`. Later, [`ScaleByLbfgs`] skips unusable
/// pairs, including those with nonpositive curvature. It uses the newest retained pair for `γₜ`, or `1` if none remain.
/// Use [`Self::with_memory_size`] to change `M` or [`Self::with_scale_initial_preconditioner`] to use `γₜ = 1`
/// throughout.
///
/// [`ScaleBySchedule::learning_rate`] negates and scales `p`. The [`Schedule`] gives `ηₜ` at index `t − 1`. The default
/// rate is constant at `1`. The line search chooses `αₜ` along `−ηₜ · p`, giving `θₜ = θₜ₋₁ + uₜ`. The schedule and
/// history advance once per update, even if the search returns a zero step. The scaled direction rounds to the gradient
/// data type before the search so its trial points agree with the update the caller applies.
///
/// # Choosing a Step Size
///
/// The default zoom search starts each update at `αₜ = 1` ([`InitialGuessStrategy::One`]) and allows up to 20 trials.
/// Supply the objective with [`UpdateArguments::with_value_and_gradient_function`]. The search stops early in both
/// eager and compiled steps. [`Self::with_learning_rate`] scales the direction before the search. For a value-only
/// search, use [`Self::with_line_search`] with [`ScaleByBacktrackingLineSearch`](crate::ScaleByBacktrackingLineSearch).
/// [`Self::without_line_search`] fixes `αₜ = 1` and removes the need for objective evaluations in the optimizer.
///
/// # Reusing a Search Result
///
/// For a deterministic objective, reuse the default search's cached value and gradients at the next step if you applied
/// the update unchanged. Clone these arrays before passing the state back to the optimizer. This example minimizes `x²
/// / 2` in two steps. Construct [`UpdateArguments`] inside the update call so its borrows end before the loop replaces
/// `value` and `gradient`.
///
/// ```rust
/// use ryft_core::{Array, FillLike, Mul};
/// use ryft_optimizers::{Lbfgs, Optimizable, Optimizer, OptimizerError, OptimizerValue, UpdateArguments};
///
/// # fn main() -> Result<(), OptimizerError> {
/// fn objective<P: OptimizerValue>(x: &P) -> Result<(P, P), OptimizerError> {
///     Ok((Mul::mul(&Mul::mul(x, x)?, &x.fill_like(0.5f32)?)?, x.clone()))
/// }
///
/// let optimizer = Lbfgs::new();
/// let mut x = Array::scalar(2f32)?;
/// let mut state = optimizer.initialize(&x)?;
/// let (mut value, mut gradient) = objective(&x)?;
///
/// for _ in 0..2 {
///     let (update, next_state) = optimizer.update(
///         gradient.clone(),
///         state,
///         &x,
///         &UpdateArguments::new()
///             .with_value(&value)
///             .with_gradients(&gradient)
///             .with_value_and_gradient_function(&objective),
///     )?;
///     x = x.apply_updates(update)?;
///     state = next_state;
///
///     let search = state.line_search().unwrap();
///     value = search.value().clone();
///     gradient = search.gradients().clone();
/// }
///
/// assert_eq!(x, Array::scalar(0f32)?);
/// # Ok(())
/// # }
/// ```
///
/// # References
///
///   - Liu and Nocedal (1989). [On the limited memory BFGS method for large scale
///     optimization](https://doi.org/10.1007/BF01589116).
///   - Nocedal and Wright (2006). [Numerical Optimization](https://doi.org/10.1007/978-0-387-40065-5), second edition.
#[derive(Clone, Debug, PartialEq)]
pub struct Lbfgs<LearningRate: Schedule = f64, L = ScaleByZoomLineSearch> {
    /// Preconditions the current gradient using recent parameter and gradient differences.
    lbfgs: ScaleByLbfgs,

    /// Multiplies the preconditioned gradient by the negative scheduled learning rate.
    learning_rate: ScaleBySchedule<LearningRate>,

    /// Optional search along the scaled direction.
    line_search: Option<L>,
}

impl Lbfgs {
    /// Creates an optimizer with a memory of ten pairs, a scaled initial preconditioner, and a constant learning rate
    /// of `1`. The zoom search starts at `1` and allows up to 20 trials per update.
    pub fn new() -> Self {
        Self {
            lbfgs: ScaleByLbfgs::new(),
            learning_rate: ScaleBySchedule::learning_rate(1.0),
            line_search: Some(
                ScaleByZoomLineSearch::new(20).unwrap().with_initial_guess_strategy(InitialGuessStrategy::One),
            ),
        }
    }
}

impl Default for Lbfgs {
    fn default() -> Self {
        Self::new()
    }
}

impl<LearningRate: Schedule, L> Lbfgs<LearningRate, L> {
    /// Sets the [`Schedule`] that scales the direction before the line search. Pass an `f64` for a constant rate. The
    /// default is `1`.
    #[inline]
    pub fn with_learning_rate<T: Schedule>(self, learning_rate: T) -> Lbfgs<T, L> {
        Lbfgs {
            lbfgs: self.lbfgs,
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
            line_search: self.line_search,
        }
    }

    /// Keeps the most recent `memory_size` pairs of parameter and gradient differences. The default is `10`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `memory_size` is zero.
    pub fn with_memory_size(mut self, memory_size: usize) -> Result<Self, OptimizerError> {
        self.lbfgs = self.lbfgs.with_memory_size(memory_size)?;
        Ok(self)
    }

    /// Chooses the starting matrix for each two-loop recursion. The default (`true`) scales the identity using the
    /// gradient norm on the first step and curvature information thereafter. Pass `false` to use the identity
    /// throughout.
    #[inline]
    pub fn with_scale_initial_preconditioner(mut self, scale_initial_preconditioner: bool) -> Self {
        self.lbfgs = self.lbfgs.with_scale_initial_preconditioner(scale_initial_preconditioner);
        self
    }

    /// Replaces the search along the scaled direction. The new search determines which [`UpdateArguments`] the
    /// optimizer needs. Use [`Self::without_line_search`] to disable the search without specifying a new type.
    /// Passing [`None`] here requires a type for `T`.
    #[inline]
    pub fn with_line_search<T>(self, line_search: Option<T>) -> Lbfgs<LearningRate, T> {
        Lbfgs { lbfgs: self.lbfgs, learning_rate: self.learning_rate, line_search }
    }

    /// Disables the line search. The optimizer returns the preconditioned gradient multiplied by the negative scheduled
    /// learning rate and accepts empty [`UpdateArguments`].
    #[inline]
    pub fn without_line_search(mut self) -> Self {
        self.line_search = None;
        self
    }

    /// Returns the [`ScaleByLbfgs`] configuration used to precondition gradients.
    #[inline]
    pub fn lbfgs(&self) -> &ScaleByLbfgs {
        &self.lbfgs
    }

    /// Returns the [`Schedule`] that scales the direction before any line search.
    #[inline]
    pub fn learning_rate(&self) -> &LearningRate {
        self.learning_rate.schedule()
    }

    /// Returns the configured line search, or [`None`] when the schedule alone controls the step.
    #[inline]
    pub fn line_search(&self) -> Option<&L> {
        self.line_search.as_ref()
    }
}

impl<P: OptimizerValue, LearningRate: Schedule, L: Optimizer<P>> Optimizer<P> for Lbfgs<LearningRate, L> {
    type State<S: Parameterized<P>> = LbfgsState<P, S, L::State<S>>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(LbfgsState {
            lbfgs: self.lbfgs.initialize(parameters)?,
            learning_rate: self.learning_rate.initialize(parameters)?,
            line_search: self
                .line_search
                .iter()
                .map(|line_search| line_search.initialize(parameters))
                .collect::<Result<_, _>>()?,
        })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let LbfgsState { lbfgs, learning_rate, mut line_search } = state;
        if line_search.len() != usize::from(self.line_search.is_some()) {
            return Err(OptimizerError::StructureMismatch {
                message: "the line search state of `Lbfgs` does not match its configuration".to_string(),
            });
        }

        let (gradients, data_types) = promote_gradients(gradients)?;
        let (updates, lbfgs) = self.lbfgs.update(gradients, lbfgs, parameters, arguments)?;
        let (updates, learning_rate) = self.learning_rate.update(updates, learning_rate, parameters, arguments)?;
        let mut updates = restore_precision(updates, &data_types)?;
        if let Some(search) = &self.line_search {
            let (searched, state) = search.update(updates, line_search.pop().unwrap(), parameters, arguments)?;
            updates = searched;
            line_search.push(state);
        }
        Ok((updates, LbfgsState { lbfgs, learning_rate, line_search }))
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use pretty_assertions::assert_eq;
    use ryft_core::{Array, Mul, Reduce, ReductionKind, f16};

    use crate::tests::{assert_parity, parity_quadratic_updates, state_paths};
    use crate::{Optimizable, ScaleByBacktrackingLineSearch};

    use super::*;

    /// Runs `steps` updates from `(1, 1)` on `f(x) = ½ · (x₁² + 2 · x₂²)`, whose minimizer is `(0, 0)`. Returns the
    /// final parameters and the objective value before each update.
    fn minimize<O: Optimizer<Array>>(optimizer: &O, steps: usize) -> (Vec<f32>, Vec<f32>) {
        let curvatures = Array::vector(vec![1.0f32, 2.0]).unwrap();
        let objective = |parameters: &Vec<Array>| -> Result<(Array, Vec<Array>), OptimizerError> {
            let gradients = Mul::mul(&curvatures, &parameters[0])?;
            let value = Mul::mul(&gradients, &parameters[0])?.reduce(&[0], ReductionKind::Sum)?;
            Ok((Mul::mul(&value, &Array::scalar(0.5f32)?)?, vec![gradients]))
        };

        let mut parameters = vec![Array::vector(vec![1.0f32, 1.0]).unwrap()];
        let mut state = optimizer.initialize(&parameters).unwrap();
        let mut values = Vec::new();

        for _ in 0..steps {
            let (value, gradients) = objective(&parameters).unwrap();
            values.push(value.elements::<f32>().unwrap()[0]);
            let (updates, next_state) = optimizer
                .update(
                    gradients.clone(),
                    state,
                    &parameters,
                    &UpdateArguments::new()
                        .with_value(&value)
                        .with_gradients(&gradients)
                        .with_objective(&|parameters| Ok(objective(parameters)?.0))
                        .with_value_and_gradient_function(&objective),
                )
                .unwrap();
            parameters = parameters.apply_updates(updates).unwrap();
            state = next_state;
        }
        (parameters[0].elements::<f32>().unwrap(), values)
    }

    #[test]
    fn test_lbfgs_state_line_search() {
        let parameters = vec![Array::scalar(1.0f32).unwrap()];
        let state = Lbfgs::new().initialize(&parameters).unwrap();
        assert!(state.line_search().is_some());
        assert_eq!(state.lbfgs().count(), state.learning_rate().count());

        let state = Lbfgs::new().without_line_search().initialize(&parameters).unwrap();
        assert!(state.line_search().is_none());
    }

    #[test]
    fn test_lbfgs_new() {
        let optimizer = Lbfgs::new();
        assert_eq!(optimizer.lbfgs(), &ScaleByLbfgs::new());
        assert_eq!(optimizer.learning_rate(), &1.0);
        assert_eq!(
            optimizer.line_search(),
            Some(&ScaleByZoomLineSearch::new(20).unwrap().with_initial_guess_strategy(InitialGuessStrategy::One)),
        );
        assert_eq!(Lbfgs::default(), optimizer);
    }

    #[test]
    fn test_lbfgs_with_learning_rate() {
        assert_eq!(Lbfgs::new().with_learning_rate(0.5).learning_rate(), &0.5);
    }

    #[test]
    fn test_lbfgs_with_memory_size() {
        assert_eq!(Lbfgs::new().with_memory_size(3).unwrap().lbfgs().memory_size(), 3);
        assert!(matches!(
            Lbfgs::new().with_memory_size(0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`memory_size` must be positive but got `0`",
        ));
    }

    #[test]
    fn test_lbfgs_with_scale_initial_preconditioner() {
        assert!(!Lbfgs::new().with_scale_initial_preconditioner(false).lbfgs().scale_initial_preconditioner());
    }

    #[test]
    fn test_lbfgs_with_line_search() {
        let search = ScaleByBacktrackingLineSearch::new(10);
        let optimizer = Lbfgs::new().with_learning_rate(0.5).with_line_search(Some(search.clone()));
        assert_eq!(optimizer.learning_rate(), &0.5);
        assert_eq!(optimizer.line_search(), Some(&search));
    }

    #[test]
    fn test_lbfgs_without_line_search() {
        assert_eq!(Lbfgs::new().without_line_search().line_search(), None);
    }

    #[test]
    fn test_lbfgs_initialize() {
        let paths = state_paths(&Lbfgs::new().with_memory_size(2).unwrap());
        assert_eq!(paths[0], "$.lbfgs.count");
        assert_eq!(paths[10], "$.learning_rate.count");
        assert_eq!(paths[11], "$.line_search[0].learning_rate");
        assert_eq!(paths.len(), 18);
    }

    #[test]
    fn test_lbfgs_update() {
        // Without a search the schedule alone scales the initial direction `−(1, 2) / √5`.
        let (parameters, _) = minimize(&Lbfgs::new().with_learning_rate(0.5).without_line_search(), 1);
        assert!((parameters[0] - (1.0 - 0.5 / 5f32.sqrt())).abs() < 1e-6);
        assert!((parameters[1] - (1.0 - 1.0 / 5f32.sqrt())).abs() < 1e-6);

        // Zoom should approach `(0, 0)` without increasing this quadratic at any step.
        let (parameters, values) = minimize(&Lbfgs::new(), 8);
        assert!(values.windows(2).all(|pair| pair[1] <= pair[0]), "{values:?}");
        assert!(parameters.iter().all(|parameter| parameter.abs() < 1e-4), "{parameters:?}");

        // Backtracking should also approach the minimizer using only objective values at trial points.
        let optimizer = Lbfgs::new().with_line_search(Some(ScaleByBacktrackingLineSearch::new(20)));
        let (parameters, values) = minimize(&optimizer, 20);
        assert!(values.windows(2).all(|pair| pair[1] <= pair[0]), "{values:?}");
        assert!(parameters.iter().all(|parameter| parameter.abs() < 1e-3), "{parameters:?}");
    }

    #[test]
    fn test_lbfgs_update_low_precision() {
        // Normalization alone would round the small component to zero in `f16`. The learning rate rescales it before
        // the final conversion.
        let optimizer = Lbfgs::new().with_learning_rate(512f64).without_line_search();
        let small = 2f32.powi(-20);
        let gradient = Array::vector(vec![f16::from_f32(512.0), f16::from_f32(small)]).unwrap();
        let parameter = Array::vector(vec![0f32; 2]).unwrap();
        let state = optimizer.initialize(&parameter).unwrap();

        let (update, _) = optimizer.update(gradient, state, &parameter, &UpdateArguments::new()).unwrap();
        assert_eq!(update, Array::vector(vec![f16::from_f32(-512.0), f16::from_f32(-small)]).unwrap());
    }

    #[test]
    fn test_lbfgs_update_cached_result() {
        let optimizer = Lbfgs::new();
        let calls = Cell::new(0);
        let objective = |x: &Array| {
            calls.set(calls.get() + 1);
            Ok((Mul::mul(&Mul::mul(x, x)?, &Array::scalar(0.5f32)?)?, x.clone()))
        };
        let x = Array::scalar(1f32).unwrap();
        let value = Array::scalar(0.5f32).unwrap();
        let arguments = UpdateArguments::new()
            .with_value(&value)
            .with_gradients(&x)
            .with_value_and_gradient_function(&objective);
        let state = optimizer.initialize(&x).unwrap();
        let (update, state) = optimizer.update(x.clone(), state, &x, &arguments).unwrap();

        // The first trial reaches the minimum. No later trial may invoke the objective.
        let search = state.line_search().unwrap();
        assert_eq!(calls.get(), 1);
        assert_eq!(search.info().line_search_step_count(), &Array::scalar(1i32).unwrap());
        assert_eq!(search.value(), &Array::scalar(0f32).unwrap());
        assert_eq!(search.gradients(), &x.clone().apply_updates(update).unwrap());
    }

    #[test]
    fn test_lbfgs_update_mismatched_line_search_state() {
        let parameters = Array::scalar(1f32).unwrap();
        let with_search = Lbfgs::new();
        let without_search = Lbfgs::new().without_line_search();
        let arguments = UpdateArguments::new();

        let state = without_search.initialize(&parameters).unwrap();
        assert!(matches!(
            with_search.update(parameters.clone(), state, &parameters, &arguments),
            Err(OptimizerError::StructureMismatch { message })
                if message == "the line search state of `Lbfgs` does not match its configuration",
        ));

        let state = with_search.initialize(&parameters).unwrap();
        assert!(matches!(
            without_search.update(parameters.clone(), state, &parameters, &arguments),
            Err(OptimizerError::StructureMismatch { message })
                if message == "the line search state of `Lbfgs` does not match its configuration",
        ));
    }

    #[test]
    fn test_lbfgs_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.lbfgs()` on the parity quadratic.
        const LBFGS: [[f32; 9]; 4] = [
            [0.061134644, 0.48907715, -0.36680788, -0.0, 0.18340394, 0.13755295, 0.73361576, -0.1528366, 0.09170197],
            [0.3051175, 1.5755347, -0.5325965, -0.0, 0.9153525, 0.56481665, 2.3633013, -0.35713497, 0.13314913],
            [
                0.06929869,
                -0.053464264,
                -0.15313381,
                -0.0,
                0.20789605,
                0.040015135,
                -0.080195576,
                0.010259286,
                0.038283452,
            ],
            [
                0.051127367,
                -0.012152201,
                0.03547733,
                -0.0,
                0.15338208,
                0.017887862,
                -0.018228143,
                -0.0026873348,
                -0.008869349,
            ],
        ];

        assert_parity(&parity_quadratic_updates(&Lbfgs::new(), 4), &LBFGS);
    }
}
