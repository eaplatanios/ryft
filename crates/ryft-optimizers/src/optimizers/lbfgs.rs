//! Minimize a scalar objective with limited-memory BFGS.
//!
//! [`Lbfgs`] uses recent changes in the parameters and gradients to estimate a direction, then chooses how far to move
//! along it. The default line search needs the current objective value, its gradients, and a function that evaluates
//! both at trial parameters. Use [`Lbfgs::without_linesearch`] to control the step with a learning rate schedule alone.

use ryft_core::{Parameter, Parameterized};

use crate::macros::parameterized_state;
use crate::{
    InitialGuessStrategy, Optimizer, OptimizerError, OptimizerValue, ScaleByLbfgs, ScaleByLbfgsState, ScaleBySchedule,
    ScaleByScheduleState, ScaleByZoomLinesearch, Schedule, UpdateArguments,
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
        linesearch: Vec<I>,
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
    pub fn linesearch(&self) -> Option<&I> {
        self.linesearch.first()
    }
}

/// Minimizes a scalar objective with the L-BFGS algorithm of [Liu and Nocedal
/// (1989)](https://doi.org/10.1007/BF01589116). Each step uses a short history of parameter and gradient differences to
/// approximate the action of the inverse Hessian without storing a dense matrix.
///
/// Pass the current gradients to [`Optimizer::update`]. For the default [`ScaleByZoomLinesearch`], supply the same
/// gradients and the current objective value in [`UpdateArguments`], along with a function that evaluates both at trial
/// parameters. The search needs the original gradients to measure the slope along the preconditioned direction. Add the
/// returned updates to the parameters with [`apply_updates`](crate::apply_updates).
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
/// On the first step, both differences are zero and `γ₁ = 1 / max(1, ‖g₁‖)`. Later, `γₜ = 1` if `‖yₜ‖ = 0`. A pair with
/// `⟨yₜ, sₜ⟩ = 0` has weight zero. Use [`Self::with_memory_size`] to change `M` from `10` or
/// [`Self::with_scale_initial_preconditioner`] to use `γₜ = 1` throughout.
///
/// [`ScaleBySchedule::learning_rate`] negates and scales `p`. The [`Schedule`] gives `ηₜ` at index `t − 1`. The default
/// rate is constant at `1`. The line search chooses `αₜ` along `−ηₜ · p`, giving `θₜ = θₜ₋₁ + uₜ`. The schedule and
/// history advance once per update, even if the search returns a zero step.
///
/// # Choosing a Step Size
///
/// The default zoom search starts each update at `αₜ = 1` ([`InitialGuessStrategy::One`]). It evaluates the objective
/// and gradients `20` times, repeating the selected point if the search finishes early. [`Self::with_learning_rate`]
/// changes the scale of the direction before the search. To evaluate only objective values at trial points, use
/// [`Self::with_linesearch`] with [`ScaleByBacktrackingLinesearch`](crate::ScaleByBacktrackingLinesearch).
/// [`Self::without_linesearch`] fixes `αₜ = 1` and removes the need for objective evaluations in the optimizer.
///
/// # References
///
///   - Liu and Nocedal (1989). [On the limited memory BFGS method for large scale
///     optimization](https://doi.org/10.1007/BF01589116).
///   - Nocedal and Wright (2006). [Numerical Optimization](https://doi.org/10.1007/978-0-387-40065-5), second edition.
#[derive(Clone, Debug, PartialEq)]
pub struct Lbfgs<Sc: Schedule = f64, L = ScaleByZoomLinesearch> {
    /// Preconditions the current gradient using recent parameter and gradient differences.
    lbfgs: ScaleByLbfgs,

    /// Multiplies the preconditioned gradient by the negative scheduled learning rate.
    learning_rate: ScaleBySchedule<Sc>,

    /// Optional search along the scaled direction.
    linesearch: Option<L>,
}

impl Lbfgs {
    /// Creates an optimizer with a memory of ten pairs, a scaled initial preconditioner, and a constant learning rate
    /// of `1`. The zoom search starts at `1` and evaluates the objective and gradients `20` times per update.
    pub fn new() -> Self {
        Self {
            lbfgs: ScaleByLbfgs::new(),
            learning_rate: ScaleBySchedule::learning_rate(1.0),
            linesearch: Some(
                ScaleByZoomLinesearch::new(20).unwrap().with_initial_guess_strategy(InitialGuessStrategy::One),
            ),
        }
    }
}

impl Default for Lbfgs {
    fn default() -> Self {
        Self::new()
    }
}

impl<Sc: Schedule, L> Lbfgs<Sc, L> {
    /// Sets the [`Schedule`] that scales the direction before the line search. Pass an `f64` for a constant rate. The
    /// default is `1`.
    #[inline]
    pub fn with_learning_rate<T: Schedule>(self, learning_rate: T) -> Lbfgs<T, L> {
        Lbfgs {
            lbfgs: self.lbfgs,
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
            linesearch: self.linesearch,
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
    /// optimizer needs. Pass [`None`] to disable the search or use [`Self::without_linesearch`] to keep the same
    /// optimizer type.
    #[inline]
    pub fn with_linesearch<T>(self, linesearch: Option<T>) -> Lbfgs<Sc, T> {
        Lbfgs { lbfgs: self.lbfgs, learning_rate: self.learning_rate, linesearch }
    }

    /// Disables the line search. The optimizer returns the preconditioned gradient multiplied by the negative scheduled
    /// learning rate and accepts empty [`UpdateArguments`].
    #[inline]
    pub fn without_linesearch(mut self) -> Self {
        self.linesearch = None;
        self
    }

    /// Returns the [`ScaleByLbfgs`] configuration used to precondition gradients.
    #[inline]
    pub fn lbfgs(&self) -> &ScaleByLbfgs {
        &self.lbfgs
    }

    /// Returns the [`Schedule`] that scales the direction before any line search.
    #[inline]
    pub fn learning_rate(&self) -> &Sc {
        self.learning_rate.schedule()
    }

    /// Returns the configured line search, or [`None`] when the schedule alone controls the step.
    #[inline]
    pub fn linesearch(&self) -> Option<&L> {
        self.linesearch.as_ref()
    }
}

impl<P: OptimizerValue, Sc: Schedule, L: Optimizer<P>> Optimizer<P> for Lbfgs<Sc, L> {
    type State<S: Parameterized<P>> = LbfgsState<P, S, L::State<S>>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(LbfgsState {
            lbfgs: self.lbfgs.initialize(parameters)?,
            learning_rate: self.learning_rate.initialize(parameters)?,
            linesearch: self
                .linesearch
                .iter()
                .map(|linesearch| linesearch.initialize(parameters))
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
        let LbfgsState { lbfgs, learning_rate, mut linesearch } = state;
        if linesearch.len() != usize::from(self.linesearch.is_some()) {
            return Err(OptimizerError::StructureMismatch {
                message: "the line search state of `Lbfgs` does not match its configuration".to_string(),
            });
        }

        let (updates, lbfgs) = self.lbfgs.update(gradients, lbfgs, parameters, arguments)?;
        let (mut updates, learning_rate) = self.learning_rate.update(updates, learning_rate, parameters, arguments)?;
        if let Some(search) = &self.linesearch {
            let (searched, state) = search.update(updates, linesearch.pop().unwrap(), parameters, arguments)?;
            updates = searched;
            linesearch.push(state);
        }
        Ok((updates, LbfgsState { lbfgs, learning_rate, linesearch }))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, Mul, Reduce, ReductionKind};

    use crate::tests::{assert_parity, parity_quadratic_updates, state_paths};
    use crate::{ScaleByBacktrackingLinesearch, apply_updates};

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
            parameters = apply_updates(parameters, updates).unwrap();
            state = next_state;
        }
        (parameters[0].elements::<f32>().unwrap(), values)
    }

    #[test]
    fn test_lbfgs_state_linesearch() {
        let parameters = vec![Array::scalar(1.0f32).unwrap()];
        let state = Lbfgs::new().initialize(&parameters).unwrap();
        assert!(state.linesearch().is_some());
        assert_eq!(state.lbfgs().count(), state.learning_rate().count());

        let state = Lbfgs::new().without_linesearch().initialize(&parameters).unwrap();
        assert!(state.linesearch().is_none());
    }

    #[test]
    fn test_lbfgs_new() {
        let optimizer = Lbfgs::new();
        assert_eq!(optimizer.lbfgs(), &ScaleByLbfgs::new());
        assert_eq!(optimizer.learning_rate(), &1.0);
        assert_eq!(
            optimizer.linesearch(),
            Some(&ScaleByZoomLinesearch::new(20).unwrap().with_initial_guess_strategy(InitialGuessStrategy::One)),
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
    fn test_lbfgs_with_linesearch() {
        let search = ScaleByBacktrackingLinesearch::new(10);
        let optimizer = Lbfgs::new().with_learning_rate(0.5).with_linesearch(Some(search.clone()));
        assert_eq!(optimizer.learning_rate(), &0.5);
        assert_eq!(optimizer.linesearch(), Some(&search));
    }

    #[test]
    fn test_lbfgs_without_linesearch() {
        assert_eq!(Lbfgs::new().without_linesearch().linesearch(), None);
    }

    #[test]
    fn test_lbfgs_initialize() {
        let paths = state_paths(&Lbfgs::new().with_memory_size(2).unwrap());
        assert_eq!(paths[0], "$.lbfgs.count");
        assert_eq!(paths[10], "$.learning_rate.count");
        assert_eq!(paths[11], "$.linesearch[0].learning_rate");
        assert_eq!(paths.len(), 18);
    }

    #[test]
    fn test_lbfgs_update() {
        // The first gradient is `(1, 2)`. With no search, the scaled identity gives the update `−(1, 2) / √5`.
        let (parameters, _) = minimize(&Lbfgs::new().without_linesearch(), 1);
        assert!((parameters[0] - (1.0 - 1.0 / 5f32.sqrt())).abs() < 1e-6);
        assert!((parameters[1] - (1.0 - 2.0 / 5f32.sqrt())).abs() < 1e-6);

        // Zoom should approach `(0, 0)` without increasing this quadratic at any step.
        let (parameters, values) = minimize(&Lbfgs::new(), 8);
        assert!(values.windows(2).all(|pair| pair[1] <= pair[0]), "{values:?}");
        assert!(parameters.iter().all(|parameter| parameter.abs() < 1e-4), "{parameters:?}");

        // Backtracking should also approach the minimizer using only objective values at trial points.
        let optimizer = Lbfgs::new().with_linesearch(Some(ScaleByBacktrackingLinesearch::new(20)));
        let (parameters, values) = minimize(&optimizer, 20);
        assert!(values.windows(2).all(|pair| pair[1] <= pair[0]), "{values:?}");
        assert!(parameters.iter().all(|parameter| parameter.abs() < 1e-3), "{parameters:?}");
    }

    #[test]
    fn test_lbfgs_update_mismatched_linesearch_state() {
        let parameters = Array::scalar(1f32).unwrap();
        let with_search = Lbfgs::new();
        let without_search = Lbfgs::new().without_linesearch();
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

        // Optax 9ecde04b: `optax.lbfgs(learning_rate=0.1, linesearch=None)` on the parity quadratic.
        const LBFGS_WITHOUT_LINESEARCH: [[f32; 9]; 5] = [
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
            [0.036013864, 0.20157018, -0.0862722, -0.0, 0.1080417, 0.068861336, 0.30235562, -0.049468886, 0.021568146],
            [0.03913537, 0.1758203, -0.092676185, -0.0, 0.11740615, 0.065763354, 0.26373047, -0.043458644, 0.023169016],
            [0.03860979, 0.15870826, -0.07738377, -0.0, 0.11582937, 0.060231682, 0.23806217, -0.039662324, 0.019345937],
            [0.036414057, 0.14189716, -0.07148985, -0.0, 0.109242104, 0.05426351, 0.2128458, -0.035216924, 0.017872429],
        ];

        assert_parity(&parity_quadratic_updates(&Lbfgs::new(), 4), &LBFGS);
        let optimizer = Lbfgs::new().with_learning_rate(0.1).without_linesearch();
        assert_parity(&parity_quadratic_updates(&optimizer, 5), &LBFGS_WITHOUT_LINESEARCH);
    }
}
