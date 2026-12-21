//! Update matrix parameters by orthogonalizing their momentum. Choose the optimizer according to which parameters you
//! want it to handle.
//!
//! Give [`Muon`] a layer with a weight matrix and a bias vector. By default, [`ScaleByMuon`] uses Newton–Schulz
//! iterations on the matrix momentum, while [`AdamW`] updates the bias. The optimizer puts both updates back into the
//! original structure. You can change the selection to treat a parameter of rank 3 or higher as a batch of matrices.
//!
//! Use [`Dimuon`] for low-rank adaptation (LoRA) factors. It optionally clips the gradients together, uses
//! [`ScaleByDimuon`] to condition each matrix by its row and column energies before and after orthogonalization,
//! then applies the learning rate. Route vectors and scalars to another optimizer. Dimuon here is an unofficial
//! reconstruction of the unpublished Thinking Machines algorithm.

use std::collections::HashMap;
use std::marker::PhantomData;

use ryft_core::{ArrayType, DataType, Parameter, ParameterError, ParameterPath, Parameterized, Typed};
use ryft_macros::Parameterized;

use crate::optimizers::adam::{AdamW, AdamWState};
use crate::{
    AddDecayedWeights, ClipByGlobalNorm, MuonDimensionNumbers, Optimizer, OptimizerError, OptimizerValue,
    ScaleByDimuon, ScaleByDimuonState, ScaleByMuon, ScaleByMuonState, ScaleBySchedule, ScaleByScheduleState, Schedule,
    SelectedParameters, UpdateContext, promote_gradients, restore_precision, validate_non_negative,
    validate_parameters,
};

/// State for the groups of parameters that [`Muon`] updates. Each non-empty group has one entry in its state vectors.
/// An empty group has none. For example, the default rule stores no [`AdamW`] state when every parameter is a matrix.
///
/// Both groups keep their statistics in [`SelectedParameters`] maps keyed by the original paths in `S`. For example,
/// the momentum of `$.weights` has the path `$.muon[0].first_moments.weights`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct MuonState<P: Parameter, S: Parameterized<P>> {
    /// Momentum, step count and coefficients for the matrices handled by [`ScaleByMuon`].
    muon: Vec<ScaleByMuonState<P, SelectedParameters<P>>>,

    /// Step count and optional adjustable rate for the matrix group.
    learning_rate: Vec<ScaleByScheduleState<P>>,

    /// Moments and schedule state for the parameters handled by [`AdamW`].
    adam: Vec<AdamWState<P, SelectedParameters<P>>>,

    /// Associates the state with the parameterized structure `S` without storing it.
    structure: PhantomData<fn() -> S>,
}

impl<P: Parameter, S: Parameterized<P>> MuonState<P, S> {
    /// Sets the rate for every active group with an [`AdjustableSchedule`](crate::AdjustableSchedule). Groups with
    /// fixed rates or schedules based on the step count keep their own rates.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if no active group has an adjustable rate or if
    /// `learning_rate` is not a rank-0 signed floating-point array.
    pub fn with_learning_rate(mut self, learning_rate: P) -> Result<Self, OptimizerError>
    where
        P: Clone + Typed<Type = ArrayType>,
    {
        let adjust_adam = self.adam().is_some_and(|adam| adam.learning_rate().value().is_some());
        if let Some(scaling) = self.learning_rate.first_mut().filter(|scaling| scaling.value().is_some()) {
            scaling.set_value(learning_rate.clone())?;
        } else if !adjust_adam {
            return Err(OptimizerError::InvalidConfiguration {
                message: "no active group of `Muon` has an adjustable learning rate".to_string(),
            });
        }
        if adjust_adam { self.with_adam_learning_rate(learning_rate) } else { Ok(self) }
    }

    /// Replaces the adjustable rate for the AdamW fallback while keeping the matrix rate unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if the fallback is inactive, its rate is fixed or scheduled,
    /// or `learning_rate` is not a rank-0 signed floating-point array.
    pub fn with_adam_learning_rate(mut self, learning_rate: P) -> Result<Self, OptimizerError>
    where
        P: Typed<Type = ArrayType>,
    {
        let Some(adam) = self.adam.pop() else {
            return Err(OptimizerError::InvalidConfiguration {
                message: "cannot set the AdamW learning rate of `Muon` without fallback parameters".to_string(),
            });
        };
        self.adam.push(adam.with_learning_rate(learning_rate)?);
        Ok(self)
    }

    /// Returns the [`ScaleByMuon`] state, or [`None`] if the matrix group is empty.
    #[inline]
    pub fn muon(&self) -> Option<&ScaleByMuonState<P, SelectedParameters<P>>> {
        self.muon.first()
    }

    /// Returns the [`ScaleBySchedule`] state for the matrices, or [`None`] if only [`AdamW`] runs.
    #[inline]
    pub fn learning_rate(&self) -> Option<&ScaleByScheduleState<P>> {
        self.learning_rate.first()
    }

    /// Returns the [`AdamW`] state, or [`None`] if all parameters use Muon.
    #[inline]
    pub fn adam(&self) -> Option<&AdamWState<P, SelectedParameters<P>>> {
        self.adam.first()
    }
}

/// Updates matrices with the orthogonalized momentum of
/// [Jordan et al. (2024)](https://kellerjordan.github.io/posts/muon/) and all remaining parameters with [`AdamW`].
///
/// # Choosing Matrix Parameters
///
/// By default, [`ScaleByMuon`] handles every rank-2 parameter. To select matrices by path or parameter type, supply a
/// [dimension numbers function](ScaleByMuon::with_dimension_numbers) through [`Self::with_muon`]. Return
/// [`MuonDimensionNumbers`] to select a parameter and define its rows, columns and batch axes. Returning [`None`] sends
/// even a rank-2 parameter to AdamW. Each selected parameter needs a static shape and at least two dimensions.
///
/// Keep the selection stable across steps. [`MuonState`] holds separate statistics for each group. Both weight decay
/// masks see the original parameter paths, which must be unique even across groups. Distinct map keys with the same
/// [`Debug`](std::fmt::Debug) output can cause [`ParameterError::DuplicateParameterPaths`]. Muon handles this split
/// itself because its default choice depends on rank and [`Partition`](crate::Partition) selects by path.
///
/// # Matrix Update
///
/// At step `t ≥ 1`, let `gₜ` be the gradient at `θₜ₋₁`. The default matrix transformation starts with
/// zero momentum `μ₀`, updates its moving average `μₜ` and forms the Nesterov estimate `μ̂ₜ`. It uses
/// [`MuonPreconditioning::Schatten`](crate::MuonPreconditioning::Schatten) with zero Gram iterations,
/// dividing each matrix by its Frobenius norm plus `ε` before the Newton–Schulz iterations.
///
/// ```text
/// μₜ = β · μₜ₋₁ + (1 − β) · gₜ
/// μ̂ₜ = β · μₜ / (1 − βᵗ⁺¹) + (1 − β) · gₜ / (1 − βᵗ)
/// X₀ = μ̂ₜ / (‖μ̂ₜ‖ + ε)
/// Aₖ = Xₖ₋₁ · Xₖ₋₁ᵀ
/// Xₖ = a · Xₖ₋₁ + (b · Aₖ + c · Aₖ²) · Xₖ₋₁   for k = 1, …, n
/// ```
///
/// Muon scales the result by `s`, adds decoupled weight decay at rate `λ` with [`AddDecayedWeights`] and applies the
/// negative learning rate with [`ScaleBySchedule::learning_rate`]. The resulting update is
///
/// ```text
/// uₜ = −ηₜ · (s · Xₙ + λ · θₜ₋₁)
/// ```
///
/// Add `uₜ` to the parameters to obtain `θₜ = θₜ₋₁ + uₜ`. The learning rate `ηₜ` comes from the [`Schedule`] at the
/// number of completed updates, `t − 1`.
///
/// The products in `Aₖ` and `Xₖ` are matrix products. The remaining operations are elementwise. The iterations use
/// coefficients `(a, b, c)` to move singular values toward one, so `Xₙ` approximates the orthogonal factor of `μ̂ₜ`. A
/// tall matrix is transposed before the iterations and transposed back afterward. Shape scaling always uses the
/// original row count (fan in) and column count (fan out).
///
/// The default width transfer scaling is `s = √max(1, fan out / fan in)`. To target a consistent root-mean-square `ϱ`
/// as in Liu et al. (2025), use [`Self::with_consistent_root_mean_square`]. This sets `s = ϱ · √max(fan in, fan out)`.
/// [`Self::with_weight_decay`] sets `λ` and [`Self::with_weight_decay_mask`] selects which matrices decay.
///
/// # Defaults and Shared Settings
///
/// The matrix group uses the defaults of [`ScaleByMuon`], including `β = 0.95`, `n = 5` and `ε = 1e-8`. AdamW uses
/// Nesterov momentum with `β₁ = 0.9`, `β₂ = 0.999`, the same `ε` and `ε̄ = 0`. Both groups start with the supplied
/// learning rate and no weight decay.
///
/// [`Self::with_epsilon`], [`Self::with_nesterov`] and [`Self::with_first_moment_data_type`] change both groups.
/// To give AdamW its own schedule without changing any other settings, use [`Self::with_adam_learning_rate`].
/// [`Self::with_adam`] replaces the whole fallback, including its weight decay and Nesterov settings.
///
/// # References
///
///   - Jordan et al. (2024).
///     [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/).
///   - Bernstein and Newhouse (2024). [Old Optimizer, New Norm: An Anthology](https://arxiv.org/abs/2409.20325).
///   - Liu et al. (2025). [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982).
#[derive(Clone, Debug)]
pub struct Muon<LearningRate: Schedule = f64, AdamSchedule: Schedule = LearningRate> {
    /// Selects matrix parameters and orthogonalizes their momentum.
    muon: ScaleByMuon,

    /// Target root-mean-square for matrix updates, or [`None`] for width transfer scaling.
    consistent_root_mean_square: Option<f64>,

    /// Decoupled weight decay applied after scaling each matrix direction.
    weight_decay: AddDecayedWeights,

    /// Learning rate schedule for the matrix group.
    learning_rate: ScaleBySchedule<LearningRate>,

    /// Updates all parameters outside the matrix group.
    adam: AdamW<AdamSchedule>,
}

impl<LearningRate: Clone + Schedule> Muon<LearningRate> {
    /// Creates a [`Muon`] optimizer with `learning_rate` for both groups. Pass an `f64` for a constant rate.
    /// Both groups use Nesterov momentum and start without weight decay.
    #[inline]
    pub fn new(learning_rate: LearningRate) -> Self {
        let adam = AdamW::new(learning_rate.clone()).with_weight_decay(0.0).unwrap().with_nesterov(true);
        Self {
            muon: ScaleByMuon::new(),
            consistent_root_mean_square: None,
            weight_decay: AddDecayedWeights::default(),
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
            adam,
        }
    }
}

impl<LearningRate: Schedule, AdamSchedule: Schedule> Muon<LearningRate, AdamSchedule> {
    /// Replaces the matrix transformation with `muon`, including its coefficients, matrix selector, `ε`, Nesterov
    /// setting and moment storage type. To retain existing settings, start from `optimizer.muon().clone()` and apply
    /// the desired changes. AdamW retains its own settings. The matrix schedule and weight decay stay in place.
    #[inline]
    pub fn with_muon(mut self, muon: ScaleByMuon) -> Self {
        self.muon = muon;
        self
    }

    /// Replaces the fallback optimizer for parameters outside the matrix group. Its weight decay mask sees the original
    /// paths. A fresh [`AdamW::new`] enables decay and disables Nesterov momentum, unlike [`Muon::new`].
    #[inline]
    pub fn with_adam<NewRate: Schedule>(self, adam: AdamW<NewRate>) -> Muon<LearningRate, NewRate> {
        let Self { muon, consistent_root_mean_square, weight_decay, learning_rate, .. } = self;
        Muon { muon, consistent_root_mean_square, weight_decay, learning_rate, adam }
    }

    /// Changes only the learning rate for the fallback. For example, `Muon::new(0.02).with_adam_learning_rate(0.001)`
    /// keeps Nesterov momentum enabled and weight decay disabled for both groups. The two schedules can have
    /// different types.
    #[inline]
    pub fn with_adam_learning_rate<NewRate: Schedule>(self, learning_rate: NewRate) -> Muon<LearningRate, NewRate> {
        let Self { muon, consistent_root_mean_square, weight_decay, learning_rate: schedule, adam } = self;
        let adam = adam.with_learning_rate(learning_rate);
        Muon { muon, consistent_root_mean_square, weight_decay, learning_rate: schedule, adam }
    }

    /// Sets `ε` in both groups. Muon adds it to each preconditioning divisor and AdamW adds it outside the square root.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
    #[inline]
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        self.muon = self.muon.with_epsilon(epsilon)?;
        self.adam = self.adam.with_epsilon(epsilon)?;
        Ok(self)
    }

    /// Enables Nesterov momentum for both groups when `nesterov` is `true` and disables it for both otherwise.
    #[inline]
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.muon = self.muon.with_nesterov(nesterov);
        self.adam = self.adam.with_nesterov(nesterov);
        self
    }

    /// Stores first moments in `data_type` for both groups. The second moments of AdamW keep their own data type.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `data_type` is not a floating-point data type.
    #[inline]
    pub fn with_first_moment_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        self.muon = self.muon.with_first_moment_data_type(data_type)?;
        self.adam = self.adam.with_first_moment_data_type(data_type)?;
        Ok(self)
    }

    /// Sets the matrix scaling factor to `ϱ · √max(rows, columns)` for `Some(ϱ)`, where `ϱ` is the target
    /// root-mean-square. Pass [`None`] for the default width transfer factor `√max(1, columns / rows)`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when the root-mean-square is negative or not finite.
    #[inline]
    pub fn with_consistent_root_mean_square(
        mut self,
        consistent_root_mean_square: Option<f64>,
    ) -> Result<Self, OptimizerError> {
        if let Some(root_mean_square) = consistent_root_mean_square {
            validate_non_negative("consistent_root_mean_square", root_mean_square)?;
        }
        self.consistent_root_mean_square = consistent_root_mean_square;
        Ok(self)
    }

    /// Sets the decoupled weight decay rate for the matrix group. The mask and the decay settings of AdamW stay
    /// in place.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `weight_decay` is not finite.
    #[inline]
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        self.weight_decay = self.weight_decay.with_rate(weight_decay)?;
        Ok(self)
    }

    /// Applies weight decay to a matrix parameter only when `mask` accepts its original [`ParameterPath`].
    /// See [`AddDecayedWeights::with_mask`] for how the predicate works.
    #[inline]
    pub fn with_weight_decay_mask<Mask>(mut self, mask: Mask) -> Self
    where
        Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync,
    {
        self.weight_decay = self.weight_decay.with_mask(mask);
        self
    }

    /// Returns the [`ScaleByMuon`] transformation that selects and updates matrix parameters.
    #[inline]
    pub fn muon(&self) -> &ScaleByMuon {
        &self.muon
    }

    /// Returns the [`AdamW`] optimizer that updates the other parameters.
    #[inline]
    pub fn adam(&self) -> &AdamW<AdamSchedule> {
        &self.adam
    }

    /// Returns the target root-mean-square, or [`None`] for width transfer scaling.
    #[inline]
    pub fn consistent_root_mean_square(&self) -> Option<f64> {
        self.consistent_root_mean_square
    }

    /// Returns the [`AddDecayedWeights`] transformation for the matrix group.
    #[inline]
    pub fn weight_decay(&self) -> &AddDecayedWeights {
        &self.weight_decay
    }

    /// Returns the learning rate [`Schedule`] for the matrix group.
    #[inline]
    pub fn learning_rate(&self) -> &LearningRate {
        self.learning_rate.schedule()
    }

    /// Splits `parameters` into matrix and AdamW groups. Keep the dimension numbers for each selected matrix so the
    /// selector runs only once per parameter.
    fn partition<P: Clone + Typed<Type = ArrayType> + Parameter, S: Parameterized<P>>(
        &self,
        parameters: &S,
        dimension_numbers: &mut HashMap<ParameterPath, MuonDimensionNumbers>,
    ) -> Result<(SelectedParameters<P>, SelectedParameters<P>), OptimizerError> {
        let mut matrices = SelectedParameters::new();
        let mut others = SelectedParameters::new();
        for (path, parameter) in parameters.named_parameters() {
            // Merging the two groups by path would lose a parameter if the same path appeared in both.
            if matrices.contains_key(&path) || others.contains_key(&path) {
                return Err(ParameterError::DuplicateParameterPaths { paths: vec![path.to_string()] }.into());
            }

            if let Some(numbers) = self.muon.matrix_dimension_numbers(&path, &parameter.r#type()) {
                dimension_numbers.insert(path.clone(), numbers);
                matrices.insert(path, parameter.clone());
            } else {
                others.insert(path, parameter.clone());
            }
        }
        Ok((matrices, others))
    }
}

impl<P: OptimizerValue, LearningRate: Schedule, AdamSchedule: Schedule> Optimizer<P>
    for Muon<LearningRate, AdamSchedule>
{
    type State<S: Parameterized<P>> = MuonState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let mut dimension_numbers = HashMap::new();
        let (matrices, others) = self.partition(parameters, &mut dimension_numbers)?;

        let mut state =
            MuonState { muon: Vec::new(), learning_rate: Vec::new(), adam: Vec::new(), structure: PhantomData };

        if !matrices.is_empty() {
            state.muon.push(self.muon.initialize_matrices(&matrices, |path, _| dimension_numbers.remove(path))?);
            state.learning_rate.push(self.learning_rate.initialize(&matrices)?);
        }

        if !others.is_empty() {
            state.adam.push(self.adam.initialize(&others)?);
        }

        Ok(state)
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;

        let (gradients, data_types) = promote_gradients(gradients)?;
        let paths = validate_parameters(&gradients, parameters)?;

        // Use the same selection for each gradient and its parameter. Keep the original paths in order so we can
        // rebuild the structure after updating both groups.
        let mut dimension_numbers = HashMap::new();
        let (matrix_parameters, other_parameters) = self.partition(parameters, &mut dimension_numbers)?;
        let structure = gradients.parameter_structure();
        let mut matrix_updates = SelectedParameters::new();
        let mut other_updates = SelectedParameters::new();
        for (path, gradient) in paths.iter().zip(gradients.into_parameters()) {
            if matrix_parameters.contains_key(path) {
                matrix_updates.insert(path.clone(), gradient);
            } else {
                other_updates.insert(path.clone(), gradient);
            }
        }

        let MuonState { muon, learning_rate, adam, .. } = state;
        let matrix_count = usize::from(!matrix_parameters.is_empty());

        if muon.len() != matrix_count || learning_rate.len() != matrix_count {
            return Err(OptimizerError::StructureMismatch {
                message: "the matrix state of `Muon` does not match its selected parameters".to_string(),
            });
        }

        if adam.len() != usize::from(!other_parameters.is_empty()) {
            return Err(OptimizerError::StructureMismatch {
                message: "the AdamW state of `Muon` does not match its selected parameters".to_string(),
            });
        }

        let mut next_state =
            MuonState { muon: Vec::new(), learning_rate: Vec::new(), adam: Vec::new(), structure: PhantomData };

        if let (Some(muon), Some(learning_rate)) = (muon.into_iter().next(), learning_rate.into_iter().next()) {
            let matrix_paths = validate_parameters(&matrix_updates, &matrix_parameters)?;
            let (updates, muon) = self.muon.update_matrices(
                &matrix_parameters,
                matrix_updates,
                muon,
                &matrix_paths,
                |path, _| dimension_numbers.remove(path),
                |rows, columns| match self.consistent_root_mean_square {
                    Some(root_mean_square) => (rows.max(columns) as f64).sqrt() * root_mean_square,
                    None => (columns as f64 / rows as f64).max(1.0).sqrt(),
                },
            )?;

            let updates = self.weight_decay.apply_to_validated(&matrix_parameters, updates, &matrix_paths)?;
            let (updates, learning_rate) = self.learning_rate.apply_to_validated(updates, learning_rate)?;
            matrix_updates = updates;
            next_state.muon.push(muon);
            next_state.learning_rate.push(learning_rate);
        }

        if let Some(adam) = adam.into_iter().next() {
            let (updates, adam) = self.adam.update(&other_parameters, other_updates, adam)?;
            other_updates = updates;
            next_state.adam.push(adam);
        }

        let updates = paths
            .into_iter()
            .map(|path| {
                matrix_updates.swap_remove(&path).or_else(|| other_updates.swap_remove(&path)).ok_or_else(|| {
                    OptimizerError::StructureMismatch {
                        message: format!("expected an update for the parameter at `{path}`"),
                    }
                })
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;

        Ok((restore_precision(S::from_parameters(structure, updates)?, &data_types)?, next_state))
    }
}

/// Carries the [`ScaleByDimuon`] momentum for each parameter in `S` and the learning rate step count between [`Dimuon`]
/// updates. Global gradient clipping needs no state.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct DimuonState<P: Parameter, S: Parameterized<P>> {
    /// Momentum for each matrix handled by [`ScaleByDimuon`].
    dimuon: ScaleByDimuonState<P, S>,

    /// Step count and optional adjustable rate for [`ScaleBySchedule`].
    learning_rate: ScaleByScheduleState<P>,
}

impl<P: Parameter, S: Parameterized<P>> DimuonState<P, S> {
    /// Sets the learning rate for subsequent updates without resetting the optimizer state.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] unless the rate is adjustable and `learning_rate` is a rank-0
    /// signed floating-point array. See [`AdjustableSchedule`](crate::AdjustableSchedule).
    #[inline]
    pub fn with_learning_rate(self, learning_rate: P) -> Result<Self, OptimizerError>
    where
        P: Typed<Type = ArrayType>,
    {
        Ok(Self { learning_rate: self.learning_rate.with_value(learning_rate)?, ..self })
    }

    /// Returns the [`ScaleByDimuon`] state containing the momentum for each parameter.
    #[inline]
    pub fn dimuon(&self) -> &ScaleByDimuonState<P, S> {
        &self.dimuon
    }

    /// Returns the step count and, for an adjustable rate, the current [value](ScaleByScheduleState::value).
    #[inline]
    pub fn learning_rate(&self) -> &ScaleByScheduleState<P> {
        &self.learning_rate
    }
}

/// Updates low-rank adaptation (LoRA) factors using the row and column energies of their previous momentum to condition
/// the next update.
///
/// Thinking Machines offers Dimuon through the Tinker API. Its official formulation is unpublished. Ryft implements the
/// unofficial [anpaure/dimuon](https://github.com/anpaure/dimuon) reconstruction, which may differ from the optimizer
/// that Tinker serves.
///
/// # Choosing Parameters and Clipping Gradients
///
/// Each parameter must have a static shape of rank at least 2. The last two dimensions give the rows and columns of
/// each matrix. All leading dimensions form a batch. Use [`Partition`](crate::Partition) to send other parameters,
/// including scalars and vectors, to another optimizer.
///
/// With [`Self::with_gradient_clipping_norm`], [`ClipByGlobalNorm`] computes one scale `cₜ` across all the gradients
/// that reach Dimuon. For example, if you select only LoRA factors, their gradients alone contribute to the norm.
/// Clipping changes what enters the momentum, so it can affect later steps even if normalization cancels the scale on
/// the first step. [`ScaleByDimuon`] then computes a direction for each matrix independently and
/// [`ScaleBySchedule::learning_rate`] applies the negative learning rate.
///
/// # Update for One Matrix
///
/// At step `t ≥ 1`, let `gₜ` be the gradient at `θₜ₋₁` and `κ` the maximum global gradient norm. Without clipping,
/// `cₜ = 1`. For a matrix `W` of shape `m × n`, the update is
///
/// ```text
/// cₜ  = min(1, κ / ‖gₜ‖)
/// eʳᵢ = Σⱼ (Mₜ₋₁)ᵢⱼ²
/// eᶜⱼ = Σᵢ (Mₜ₋₁)ᵢⱼ²
/// L   = diag((eʳ / max eʳ + δ)^(−1/4))
/// R   = diag((eᶜ / max eᶜ + δ)^(−1/4))
/// Mₜ  = β₁ · Mₜ₋₁ + (1 − β₁) · cₜ · gₜ
/// Pₜ  = polar(L · Mₜ · R)
/// Dₜ  = L · Pₜ · R
/// uₜ  = −ηₜ · √r · (r / 32)^p · Dₜ / ‖Dₜ‖
/// ```
///
/// Add `uₜ` to obtain `θₜ = θₜ₋₁ + uₜ`. The learning rate `ηₜ` comes from the [`Schedule`] at `t − 1` completed
/// updates. Typical Dimuon rates are 10 to 100 times the AdamW rate.
///
/// Row energies `eʳ` and column energies `eᶜ` come from the previous momentum `Mₜ₋₁`. Since `M₀ = 0`, the diagonal
/// conditioners `L` and `R` are the identity on the first step. They also reduce to the identity whenever the
/// corresponding maximum energy is zero. Dimuon applies them to the new momentum `Mₜ`, approximates the polar factor
/// with five Polar Express iterations that move singular values toward one, then applies the same conditioners again.
/// Products involving `L`, `R`, `Mₜ` and `Pₜ` are matrix products. Other operations are elementwise.
///
/// `‖Dₜ‖` is the Frobenius norm. A zero conditioned matrix `L · Mₜ · R` gives a zero update. For a non-zero direction,
/// `r = min(m, n)` is the smaller matrix dimension and `p` controls how the update norm scales relative to the
/// reference rank 32. There is no second moment, bias correction or weight decay.
///
/// # Defaults and Precision
///
/// The defaults match the Tinker settings. [`Self::with_beta_1`] controls momentum decay `β₁ = 0.9`,
/// [`Self::with_damping`] sets relative energy damping `δ = 1e-4` and [`Self::with_rank_scaling_exponent`] sets
/// `p = 0.175`. Clipping starts disabled, equivalent to `grad_clip_norm = 0` in Tinker.
///
/// The reconstruction stores momentum in `bf16` and runs polar iterations in `f16`. Ryft computes statistics in `f32`,
/// or `f64` for `f64` gradients. See [`ScaleByDimuon`] for the precision of the stored state.
///
/// # References
///
///   - Thinking Machines.
///     [Tinker Documentation: Optimizers](https://tinker-docs.thinkingmachines.ai/tinker/optimizers/), which lists the
///     hyperparameters of Dimuon but not its formulation.
///   - anpaure. [Dimuon Reverse Engineered](https://github.com/anpaure/dimuon), the reconstruction implemented here.
///   - catid. [Reproduction of the Dimuon Optimizer](https://github.com/catid/dimuon).
///   - Jordan et al. (2024).
///     [Muon: An Optimizer for Hidden Layers in Neural Networks](https://kellerjordan.github.io/posts/muon/).
///   - Amsel, Persson, Musco, and Gower (2025).
///     [The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm](https://arxiv.org/abs/2505.16932).
#[derive(Clone, Debug)]
pub struct Dimuon<LearningRate: Schedule = f64> {
    /// Optional global clipping applied before updating momentum.
    clipping: Option<ClipByGlobalNorm>,

    /// Conditions and orthogonalizes the momentum of each matrix.
    dimuon: ScaleByDimuon,

    /// Multiplies the normalized directions by the negative learning rate.
    learning_rate: ScaleBySchedule<LearningRate>,
}

impl<LearningRate: Schedule> Dimuon<LearningRate> {
    /// Creates a [`Dimuon`] optimizer with `learning_rate` and the defaults of [`ScaleByDimuon`].
    /// Pass an `f64` for a constant rate. Gradient clipping starts disabled.
    #[inline]
    pub fn new(learning_rate: LearningRate) -> Self {
        Self {
            clipping: None,
            dimuon: ScaleByDimuon::new(),
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
        }
    }

    /// Sets the momentum decay `β₁`. A larger `beta_1` gives more weight to earlier gradients.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta_1` is not in `[0, 1)`.
    #[inline]
    pub fn with_beta_1(mut self, beta_1: f64) -> Result<Self, OptimizerError> {
        self.dimuon = self.dimuon.with_beta_1(beta_1)?;
        Ok(self)
    }

    /// Sets the relative damping `δ` added to the normalized row and column energies. Zero damping can produce NaNs
    /// when some rows or columns have zero energy and others do not.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `damping` is negative or not finite.
    #[inline]
    pub fn with_damping(mut self, damping: f64) -> Result<Self, OptimizerError> {
        self.dimuon = self.dimuon.with_damping(damping)?;
        Ok(self)
    }

    /// Sets `p` in the factor `(r / 32)^p` for the smaller matrix dimension `r`. Passing [`None`] removes that factor
    /// but keeps the `√r` scaling. See [`ScaleByDimuon::with_rank_scaling_exponent`].
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `exponent` is not finite.
    #[inline]
    pub fn with_rank_scaling_exponent(mut self, exponent: Option<f64>) -> Result<Self, OptimizerError> {
        self.dimuon = self.dimuon.with_rank_scaling_exponent(exponent)?;
        Ok(self)
    }

    /// Limits the global gradient norm to `maximum_norm` before updating momentum. Pass [`None`] to disable clipping,
    /// as a non-positive `grad_clip_norm` does in the Tinker API. In Ryft, `Some(0.0)` is invalid.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if a supplied norm is non-positive or non-finite.
    #[inline]
    pub fn with_gradient_clipping_norm(mut self, maximum_norm: Option<f64>) -> Result<Self, OptimizerError> {
        self.clipping = maximum_norm.map(ClipByGlobalNorm::new).transpose()?;
        Ok(self)
    }

    /// Returns the [`ClipByGlobalNorm`] transformation, or [`None`] when clipping is disabled.
    #[inline]
    pub fn clipping(&self) -> Option<&ClipByGlobalNorm> {
        self.clipping.as_ref()
    }

    /// Returns the [`ScaleByDimuon`] transformation that computes each matrix direction.
    #[inline]
    pub fn dimuon(&self) -> &ScaleByDimuon {
        &self.dimuon
    }

    /// Returns the [`Schedule`] that supplies the learning rate.
    #[inline]
    pub fn learning_rate(&self) -> &LearningRate {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, LearningRate: Schedule> Optimizer<P> for Dimuon<LearningRate> {
    type State<S: Parameterized<P>> = DimuonState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(DimuonState {
            dimuon: self.dimuon.initialize(parameters)?,
            learning_rate: self.learning_rate.initialize(parameters)?,
        })
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;

        let DimuonState { dimuon, learning_rate } = state;
        let (gradients, data_types) = promote_gradients(gradients)?;
        let paths = validate_parameters(&gradients, parameters)?;

        // Clip the gradients before they enter the momentum estimate.
        let gradients = match &self.clipping {
            Some(clipping) => clipping.apply_to_validated(gradients)?,
            None => gradients,
        };

        let (updates, dimuon) = self.dimuon.apply_to_validated(parameters, gradients, dimuon, &paths)?;
        let (updates, learning_rate) = self.learning_rate.apply_to_validated(updates, learning_rate)?;

        Ok((restore_precision(updates, &data_types)?, DimuonState { dimuon, learning_rate }))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use pretty_assertions::assert_eq;

    use ryft_core::{Array, bf16};

    use crate::optimizers::tests::assert_learning_rate_replacement;
    use crate::tests::{RedactedKey, assert_parity, assert_parity_with_tolerance, parity_updates};
    use crate::transformations::muon::tests::{
        REFERENCE_TOLERANCE, assert_close, assert_reference_update, iterate, matrix_norms, reference_array,
        reference_updates, standard,
    };
    use crate::{AdjustableSchedule, Masked, NewtonSchulzCoefficients, OptimizerValueExtension, PolynomialSchedule};

    use super::*;

    #[test]
    fn test_muon_state_with_learning_rate() {
        let matrix = Array::matrix(2, 2, vec![1f32, 2.0, 3.0, 4.0]).unwrap();
        let bias = Array::scalar(1f32).unwrap();
        let rate = Array::scalar(0.125f32).unwrap();
        let optimizer = Muon::new(AdjustableSchedule::new(0.5).unwrap());

        // With only a bias, the entire update goes through AdamW.
        let state = optimizer.initialize(&bias).unwrap().with_learning_rate(rate.clone()).unwrap();
        assert_eq!(state.adam().unwrap().learning_rate().value(), Some(&rate));

        // An explicitly scheduled fallback keeps its own rate.
        let optimizer = optimizer.with_adam_learning_rate(0.01);
        let parameters = (matrix, bias.clone());
        let state = optimizer.initialize(&parameters).unwrap().with_learning_rate(rate.clone()).unwrap();
        assert_eq!(state.learning_rate().unwrap().value(), Some(&rate));
        assert_eq!(state.adam().unwrap().learning_rate().value(), None);
        assert!(matches!(
            optimizer.initialize(&bias).unwrap().with_learning_rate(rate),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "no active group of `Muon` has an adjustable learning rate",
        ));
    }

    #[test]
    fn test_muon_state_with_adam_learning_rate() {
        let matrix = Array::matrix(2, 2, vec![1f32, 2.0, 3.0, 4.0]).unwrap();
        let parameters = (matrix.clone(), Array::scalar(1f32).unwrap());
        let optimizer = Muon::new(AdjustableSchedule::new(0.5).unwrap());
        let state = optimizer
            .initialize(&parameters)
            .unwrap()
            .with_learning_rate(Array::scalar(0.25f32).unwrap())
            .unwrap();
        assert_eq!(state.adam().unwrap().learning_rate().value(), Some(&Array::scalar(0.25f32).unwrap()));
        let state = state.with_adam_learning_rate(Array::scalar(0.125f32).unwrap()).unwrap();
        let (updates, _) = optimizer.update(&parameters, parameters.clone(), state).unwrap();

        let reference = Muon::new(0.25).with_adam_learning_rate(0.125);
        let expected = reference.initialize(&parameters).unwrap();
        let (expected, _) = reference.update(&parameters, parameters.clone(), expected).unwrap();
        assert_eq!(updates, expected);
        assert!(matches!(
            optimizer.initialize(&matrix).unwrap().with_adam_learning_rate(Array::scalar(0.5f32).unwrap()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "cannot set the AdamW learning rate of `Muon` without fallback parameters",
        ));
    }

    #[test]
    fn test_muon_new() {
        let optimizer = Muon::new(0.02);
        assert_eq!(optimizer.learning_rate(), &0.02);
        assert_eq!(optimizer.adam().learning_rate(), &0.02);
        assert!(optimizer.adam().adam().nesterov());
        assert_eq!(optimizer.adam().weight_decay().rate(), 0.0);
        assert_eq!(optimizer.consistent_root_mean_square(), None);
        assert_eq!(optimizer.weight_decay().rate(), 0.0);
    }

    #[test]
    fn test_muon_with_muon() {
        let optimizer = Muon::new(0.02).with_muon(ScaleByMuon::new().with_beta(0.9).unwrap());
        assert_eq!(optimizer.muon().beta(), 0.9);
        assert_eq!(optimizer.adam().learning_rate(), &0.02);
    }

    #[test]
    fn test_muon_with_adam() {
        let optimizer = Muon::new(0.02).with_adam(AdamW::new(0.01));
        assert_eq!(optimizer.learning_rate(), &0.02);
        assert_eq!(optimizer.adam().learning_rate(), &0.01);
    }

    #[test]
    fn test_muon_with_adam_learning_rate() {
        let schedule = PolynomialSchedule::linear(0.001, 0.0, 100).unwrap();
        let optimizer = Muon::new(0.02).with_adam_learning_rate(schedule.clone());
        assert_eq!(optimizer.learning_rate(), &0.02);
        assert_eq!(optimizer.adam().learning_rate(), &schedule);
        assert!(optimizer.adam().adam().nesterov());
        assert_eq!(optimizer.adam().weight_decay().rate(), 0.0);
    }

    #[test]
    fn test_muon_with_epsilon() {
        let optimizer = Muon::new(0.02).with_epsilon(1e-6).unwrap();
        assert_eq!((optimizer.muon().epsilon(), optimizer.adam().adam().epsilon()), (1e-6, 1e-6));
    }

    #[test]
    fn test_muon_with_nesterov() {
        let optimizer = Muon::new(0.02).with_nesterov(false);
        assert!(!optimizer.muon().nesterov() && !optimizer.adam().adam().nesterov());
    }

    #[test]
    fn test_muon_with_first_moment_data_type() {
        let optimizer = Muon::new(0.02).with_first_moment_data_type(DataType::F32).unwrap();
        assert_eq!(optimizer.muon().first_moment_data_type(), Some(DataType::F32));
        assert_eq!(optimizer.adam().adam().first_moment_data_type(), Some(DataType::F32));
    }

    #[test]
    fn test_muon_with_consistent_root_mean_square() {
        let optimizer = Muon::new(0.02).with_consistent_root_mean_square(Some(0.2)).unwrap();
        assert_eq!(optimizer.consistent_root_mean_square(), Some(0.2));
        assert!(matches!(
            optimizer.with_consistent_root_mean_square(Some(-1.0)),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`consistent_root_mean_square` must be finite and non-negative but got `-1`",
        ));
    }

    #[test]
    fn test_muon_with_weight_decay() {
        let optimizer = Muon::new(0.02).with_weight_decay(0.1).unwrap();
        assert_eq!(optimizer.weight_decay().rate(), 0.1);
        assert_eq!(optimizer.adam().weight_decay().rate(), 0.0);
    }

    #[test]
    fn test_muon_with_weight_decay_mask() {
        let optimizer = Muon::new(0.02)
            .with_weight_decay_mask(|path| *path == ParameterPath::root().field("weights"))
            .with_weight_decay(0.1)
            .unwrap();
        assert_eq!(optimizer.weight_decay().rate(), 0.1);
        assert!(optimizer.weight_decay().decays(&ParameterPath::root().field("weights")));
        assert!(!optimizer.weight_decay().decays(&ParameterPath::root().field("bias")));
    }

    #[test]
    fn test_muon_initialize() {
        // Only the matrix has a Muon moment. AdamW keeps both moments for the scalar bias.
        let parameters = BTreeMap::from([
            ("bias", Array::scalar(1.0f32).unwrap()),
            ("weights", Array::matrix(2, 2, vec![1.0f32; 4]).unwrap()),
        ]);
        let state = Muon::new(0.02).initialize(&parameters).unwrap();
        assert_eq!(
            state.named_parameters().map(|(path, _)| path.to_string()).collect::<Vec<_>>(),
            vec![
                "$.muon[0].count",
                "$.muon[0].first_moments[\"weights\"]",
                "$.muon[0].newton_schulz_coefficients",
                "$.learning_rate[0].count",
                "$.adam[0].adam.count",
                "$.adam[0].adam.first_moments[\"bias\"]",
                "$.adam[0].adam.second_moments[\"bias\"]",
                "$.adam[0].learning_rate.count",
            ],
        );

        // With only scalars, the state needs the AdamW schedule alone.
        let state = Muon::new(0.02).initialize(&vec![Array::scalar(1.0f32).unwrap()]).unwrap();
        assert!(state.muon().is_none() && state.learning_rate().is_none() && state.adam().is_some());
    }

    #[test]
    fn test_muon_initialize_duplicate_paths() {
        let parameters = BTreeMap::from([
            (RedactedKey::First, Array::scalar(1f32).unwrap()),
            (RedactedKey::Second, Array::matrix(1, 1, vec![1f32]).unwrap()),
        ]);
        assert!(matches!(
            Muon::new(1.0).initialize(&parameters),
            Err(OptimizerError::Parameter(ParameterError::DuplicateParameterPaths { paths }))
                if paths == ["$[[private]]"],
        ));
    }

    #[test]
    fn test_muon_update() {
        // The square gradient `diag(3, 4)` has shape scale `1`. Its orthogonalization `O` from
        // `test_scale_by_muon_update` gives `−η · (O + λ · θ)` with `λ = 0.1` and `θ = I`. The scalar gradient `2` goes
        // through AdamW with Nesterov momentum, so its first update is `−η · (0.9 · 0.1 / (1 − 0.9²) + 1)`.
        let optimizer = Muon::new(0.5).with_weight_decay(0.1).unwrap();
        let parameters = BTreeMap::from([
            ("bias", Array::scalar(0.0f32).unwrap()),
            ("weights", Array::matrix(2, 2, vec![1.0f32, 0.0, 0.0, 1.0]).unwrap()),
        ]);
        let gradients = BTreeMap::from([
            ("bias", Array::scalar(2.0f32).unwrap()),
            ("weights", Array::matrix(2, 2, vec![3.0f32, 0.0, 0.0, 4.0]).unwrap()),
        ]);

        let state = optimizer.initialize(&parameters).unwrap();
        let (updates, state) = optimizer.update(&parameters, gradients, state).unwrap();
        let (first, second) = (iterate(0.6, &standard()), iterate(0.8, &standard()));

        assert_close(&updates["weights"], &[-0.5 * (first + 0.1), 0.0, 0.0, -0.5 * (second + 0.1)]);
        assert_close(&updates["bias"], &[-0.5 * (0.9 * 0.1 / (1.0 - 0.81) + 1.0)]);
        assert_eq!(state.muon().unwrap().count(), &Array::scalar(1i32).unwrap());

        // For a matrix of shape `[2, 3]`, width transfer scales by `√(3 / 2)`. A target root mean square of `0.2`
        // changes the factor to `0.2 · √3`.
        let parameters = vec![Array::matrix(2, 3, vec![0.0f32; 6]).unwrap()];
        let gradients = vec![Array::matrix(2, 3, vec![1.0f32, 2.0, 2.0, 2.0, 4.0, 4.0]).unwrap()];
        let scale = iterate(1.0, &standard()) / 45f64.sqrt();
        for (optimizer, shape_scale) in [
            (Muon::new(1.0), 1.5f64.sqrt()),
            (Muon::new(1.0).with_consistent_root_mean_square(Some(0.2)).unwrap(), 0.2 * 3f64.sqrt()),
        ] {
            let state = optimizer.initialize(&parameters).unwrap();
            let (updates, _) = optimizer.update(&parameters, gradients.clone(), state).unwrap();
            assert_close(&updates[0], &[1.0, 2.0, 2.0, 2.0, 4.0, 4.0].map(|element| -element * scale * shape_scale));
        }
    }

    #[test]
    fn test_muon_update_root_matrix() {
        let optimizer = Muon::new(0.5);
        let gradient = Array::matrix(2, 2, vec![3f32, 0.0, 0.0, 4.0]).unwrap();
        let state = optimizer.initialize(&gradient).unwrap();
        let (update, state) = optimizer.update(&gradient, gradient.clone(), state).unwrap();
        let coefficients = standard();
        assert_close(&update, &[-0.5 * iterate(0.6, &coefficients), 0.0, 0.0, -0.5 * iterate(0.8, &coefficients)]);
        assert_eq!(state.muon().unwrap().count(), &Array::scalar(1i32).unwrap());
        assert!(state.adam().is_none());
    }

    #[test]
    fn test_muon_update_low_precision() {
        let optimizer = Muon::new(0.02);
        let parameters = vec![Array::matrix(2, 2, vec![1f32, 0.0, 0.0, 1.0]).unwrap(), Array::scalar(0f32).unwrap()];
        let gradients = vec![Array::matrix(2, 2, vec![3f32, 0.0, 0.0, 4.0]).unwrap(), Array::scalar(2f32).unwrap()];
        let low_precision = vec![
            Array::matrix(2, 2, vec![3f32, 0.0, 0.0, 4.0].into_iter().map(bf16::from_f32).collect()).unwrap(),
            Array::scalar(bf16::from_f32(2.0)).unwrap(),
        ];
        let state = optimizer.initialize(&parameters).unwrap();
        let (expected, expected_state) = optimizer.update(&parameters, gradients, state.clone()).unwrap();
        let (updates, state) = optimizer.update(&parameters, low_precision, state).unwrap();
        assert_eq!(state, expected_state);
        assert_eq!(
            updates,
            expected.iter().map(|update| update.convert_to(DataType::BF16).unwrap()).collect::<Vec<_>>(),
        );
    }

    #[test]
    fn test_muon_update_with_dimension_numbers() {
        // The nested selector sees the original path and parameter type, even when both gradients use `f32`. Treat the
        // selected parameter as two vectors along axis 0, batched along axis 1.
        let muon = ScaleByMuon::new()
            .with_dimension_numbers(|path, parameter_type| {
                if parameter_type.data_type() == DataType::F64 {
                    assert_eq!(path, &ParameterPath::root().tuple_index(0));
                    Some(MuonDimensionNumbers::new(vec![0], vec![2]))
                } else {
                    assert_eq!(path, &ParameterPath::root().tuple_index(1));
                    None
                }
            })
            .with_newton_schulz_coefficients(NewtonSchulzCoefficients::standard(), 0)
            .unwrap();
        let optimizer = Muon::new(1.0).with_muon(muon).with_nesterov(false).with_adam_learning_rate(0.5);
        let optimizer = Masked::new(optimizer, |_| true);
        let r#type = ArrayType::new_static(DataType::F32, [2, 2, 1]);
        let parameters = (
            Array::from_elements(r#type.clone().with_data_type(DataType::F64), &[0f64; 4]).unwrap(),
            Array::matrix(1, 1, vec![0f32]).unwrap(),
        );
        let gradients =
            (Array::from_elements(r#type, &[3f32, 0.0, 4.0, 2.0]).unwrap(), Array::matrix(1, 1, vec![1f32]).unwrap());
        let state = optimizer.initialize(&parameters).unwrap();
        let (updates, _) = optimizer.update(&parameters, gradients, state).unwrap();
        assert_close(&updates.0, &[-0.6, 0.0, -0.8, -1.0]);
        assert_close(&updates.1, &[-0.5]);
    }

    #[test]
    fn test_muon_update_mismatched_state() {
        let optimizer = Muon::new(0.1);
        let scalar = Array::scalar(1f32).unwrap();
        let matrix = Array::matrix(1, 1, vec![1f32]).unwrap();

        // Changing a parameter's rank can change its optimizer even when its path stays the same.
        let state = optimizer.initialize(&scalar).unwrap();
        assert!(matches!(
            optimizer.update(&matrix, matrix.clone(), state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "the matrix state of `Muon` does not match its selected parameters",
        ));

        // Restoring two schedules for a single group must not silently discard one.
        let mut state = optimizer.initialize(&matrix).unwrap();
        state.learning_rate.push(state.learning_rate[0].clone());
        assert!(matches!(
            optimizer.update(&matrix, matrix.clone(), state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "the matrix state of `Muon` does not match its selected parameters",
        ));

        // Adding a scalar parameter requires a corresponding AdamW state.
        let state = optimizer.initialize(&vec![matrix.clone()]).unwrap();
        let parameters = vec![matrix, scalar];
        assert!(matches!(
            optimizer.update(&parameters, parameters.clone(), state),
            Err(OptimizerError::StructureMismatch { message })
                if message == "the AdamW state of `Muon` does not match its selected parameters",
        ));
    }

    #[test]
    fn test_muon_update_weight_decay_masks() {
        // Both predicates use paths from the original vector. Zero gradients isolate the decay on each branch.
        let adam = AdamW::new(1.0)
            .with_weight_decay(0.5)
            .unwrap()
            .with_weight_decay_mask(|path| *path == ParameterPath::root().index(0));
        let optimizer = Muon::new(1.0)
            .with_adam(adam)
            .with_weight_decay(0.25)
            .unwrap()
            .with_weight_decay_mask(|path| *path == ParameterPath::root().index(1));
        let parameters = vec![
            Array::scalar(2f32).unwrap(),
            Array::matrix(1, 1, vec![2f32]).unwrap(),
            Array::scalar(2f32).unwrap(),
            Array::matrix(1, 1, vec![2f32]).unwrap(),
        ];
        let gradients = vec![
            Array::scalar(0f32).unwrap(),
            Array::matrix(1, 1, vec![0f32]).unwrap(),
            Array::scalar(0f32).unwrap(),
            Array::matrix(1, 1, vec![0f32]).unwrap(),
        ];
        let state = optimizer.initialize(&parameters).unwrap();

        let (updates, _) = optimizer.update(&parameters, gradients, state).unwrap();
        assert_eq!(updates[0].elements::<f32>().unwrap(), vec![-1.0]);
        assert_eq!(updates[1].elements::<f32>().unwrap(), vec![-0.5]);
        assert_eq!(updates[2].elements::<f32>().unwrap(), vec![0.0]);
        assert_eq!(updates[3].elements::<f32>().unwrap(), vec![0.0]);
    }

    #[test]
    fn test_muon_update_reference_trajectory() {
        // The `weights` matrix goes through Newton–Schulz iterations and the `bias` vector through Adam with Nesterov
        // momentum.
        const DEFAULT: [[f32; 9]; 4] = [
            [
                -0.14736742,
                0.14736742,
                -0.14736743,
                -0.10965617,
                -0.02512444,
                0.00080090266,
                -0.0020538964,
                -0.066628136,
                0.070064195,
            ],
            [
                0.016486194,
                -0.06838632,
                -0.07850528,
                -0.064711206,
                -0.047827758,
                0.036884736,
                -0.05456478,
                -0.03575707,
                -0.106119834,
            ],
            [
                -0.10741883,
                0.024058696,
                0.01805392,
                -0.017869802,
                -0.029156351,
                -0.07682688,
                -0.042762954,
                -0.12385644,
                0.044690415,
            ],
            [
                -0.089282595,
                -0.03771009,
                0.05947834,
                -0.059738565,
                0.015993169,
                -0.1062261,
                0.041737765,
                -0.065377705,
                -0.06271963,
            ],
        ];

        assert_parity(&parity_updates(&Muon::new(0.1)), &DEFAULT);

        const VARIANT: [[f32; 9]; 4] = [
            [
                -0.09999933,
                0.09999933,
                -0.09999933,
                -0.032015443,
                -0.0066062654,
                -2.3468236e-5,
                0.0014190618,
                -0.020345282,
                0.019067135,
            ],
            [
                -0.026633432,
                -0.016273059,
                -0.087105505,
                -0.032110404,
                -0.010542034,
                0.011060636,
                0.013126949,
                -0.018151617,
                0.012574104,
            ],
            [
                -0.06704981,
                0.007051367,
                -0.022722436,
                -0.020376509,
                -0.0115199825,
                -0.012306388,
                -0.0017682149,
                -0.0339641,
                0.014305088,
            ],
            [
                -0.07737498,
                -0.018474897,
                0.026137862,
                -0.029242624,
                -0.010512939,
                -0.021737698,
                0.0049295286,
                -0.026881883,
                -0.0065846415,
            ],
        ];

        let optimizer = Muon::new(0.1)
            .with_weight_decay(0.01)
            .unwrap()
            .with_nesterov(false)
            .with_consistent_root_mean_square(Some(0.2))
            .unwrap();
        assert_parity(&parity_updates(&optimizer), &VARIANT);
    }

    #[test]
    fn test_dimuon_state_with_learning_rate() {
        assert_learning_rate_replacement(Dimuon::new, DimuonState::with_learning_rate);
    }

    #[test]
    fn test_dimuon_new() {
        let optimizer = Dimuon::new(0.02);
        assert_eq!(optimizer.learning_rate(), &0.02);
        assert_eq!(optimizer.dimuon(), &ScaleByDimuon::new());
        assert_eq!(optimizer.clipping(), None);
    }

    #[test]
    fn test_dimuon_with_beta_1() {
        let optimizer = Dimuon::new(0.02).with_beta_1(0.8).unwrap();
        assert_eq!(optimizer.dimuon().beta_1(), 0.8);
    }

    #[test]
    fn test_dimuon_with_damping() {
        let optimizer = Dimuon::new(0.02).with_damping(0.01).unwrap();
        assert_eq!(optimizer.dimuon().damping(), 0.01);
    }

    #[test]
    fn test_dimuon_with_rank_scaling_exponent() {
        let optimizer = Dimuon::new(0.02).with_rank_scaling_exponent(None).unwrap();
        assert_eq!(optimizer.dimuon().rank_scaling_exponent(), None);
    }

    #[test]
    fn test_dimuon_with_gradient_clipping_norm() {
        let optimizer = Dimuon::new(0.02).with_gradient_clipping_norm(Some(1.5)).unwrap();
        assert_eq!(optimizer.clipping(), Some(&ClipByGlobalNorm::new(1.5).unwrap()));
        assert_eq!(optimizer.with_gradient_clipping_norm(None).unwrap().clipping(), None);
        assert!(matches!(
            Dimuon::new(0.02).with_gradient_clipping_norm(Some(0.0)),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`maximum_norm` must be positive and finite but got `0`",
        ));
    }

    #[test]
    fn test_dimuon_initialize() {
        let parameters = BTreeMap::from([
            ("experts", reference_array(2, DataType::F32, &[1.0; 12])),
            ("weights", Array::matrix(3, 4, vec![1.0f32; 12]).unwrap()),
        ]);
        let state = Dimuon::new(0.02).with_gradient_clipping_norm(Some(1.0)).unwrap().initialize(&parameters).unwrap();
        assert_eq!(
            state.named_parameters().map(|(path, _)| path.to_string()).collect::<Vec<_>>(),
            vec!["$.dimuon.first_moments[\"experts\"]", "$.dimuon.first_moments[\"weights\"]", "$.learning_rate.count"],
        );
        assert_eq!(state.dimuon().first_moments()["weights"], Array::matrix(3, 4, vec![0.0f32; 12]).unwrap());
        assert_eq!(state.learning_rate().count(), &Array::scalar(0i32).unwrap());
    }

    #[test]
    fn test_dimuon_update() {
        // The NumPy reference uses a learning rate of `0.02` and `β₁ = 0.8`. It clips the global norm of the three
        // gradients to `1`. The third step combines both earlier clipped gradients through momentum with a gradient
        // below the bound.
        const EXPECTED_EXPERTS: [f32; 12] = [
            -0.009355753,
            -0.002466634,
            0.008587569,
            0.003753067,
            0.0066594514,
            0.008794816,
            9.68494e-05,
            -0.0073440773,
            -0.008628694,
            -0.01080218,
            -0.0066879895,
            0.003650729,
        ];
        let optimizer = Dimuon::new(0.02).with_beta_1(0.8).unwrap().with_gradient_clipping_norm(Some(1.0)).unwrap();
        let updates = reference_updates(&optimizer, DataType::F32);
        let precise = reference_updates(&optimizer, DataType::F64);
        // The tighter `f64` tolerance allows only the rounding of the reference values to `f32`.
        assert_reference_update(&precise[2][2], &EXPECTED_EXPERTS, 1e-6, "f64 experts at step 3");
        assert_reference_update(&updates[2][2], &EXPECTED_EXPERTS, REFERENCE_TOLERANCE, "f32 experts at step 3");

        // Every matrix of every update has the Frobenius norm `η · √r · (r / 32)^0.175`.
        let expected = [3.0f64, 3.0, 2.0, 2.0].map(|rank| 0.02 * rank.sqrt() * (rank / 32.0).powf(0.175));
        for step in &updates {
            let norms = [matrix_norms(&step[0], 1), matrix_norms(&step[1], 1), matrix_norms(&step[2], 2)].concat();
            assert!(norms.iter().zip(expected).all(|(norm, expected)| (norm - expected).abs() < 1e-7), "{norms:?}");
        }
    }

    #[test]
    fn test_dimuon_update_clipping() {
        // Clipping at `1` scales `diag(3, 4)` by `1 / 5` and leaves `diag(0.3, 0.4)` of norm `0.5` unchanged. Check the
        // first moments `0.1 · g` as well as the updates. Normalization removes the overall scale on step one, so all
        // three updates agree even though the moments differ.
        let parameters = vec![Array::matrix(2, 2, vec![0.0f32; 4]).unwrap()];
        let clipped = Dimuon::new(0.1).with_gradient_clipping_norm(Some(1.0)).unwrap();
        let unclipped = Dimuon::new(0.1);
        let large = vec![Array::matrix(2, 2, vec![3.0f32, 0.0, 0.0, 4.0]).unwrap()];
        let small = vec![Array::matrix(2, 2, vec![0.3f32, 0.0, 0.0, 0.4]).unwrap()];
        let cases = [
            (&clipped, large.clone(), [0.06f32, 0.0, 0.0, 0.08]),
            (&unclipped, large, [0.3f32, 0.0, 0.0, 0.4]),
            (&clipped, small, [0.03f32, 0.0, 0.0, 0.04]),
        ];
        let [clipped_update, unclipped_update, small_update] = cases.map(|(optimizer, gradients, expected_moments)| {
            let state = optimizer.initialize(&parameters).unwrap();
            let (updates, state) = optimizer.update(&parameters, gradients, state).unwrap();
            let moments = state.dimuon().first_moments()[0].elements::<f32>().unwrap();
            assert_parity_with_tolerance(&[moments], &[expected_moments], 1e-6);
            updates[0].elements::<f32>().unwrap()
        });
        let expected = [unclipped_update];
        assert_parity_with_tolerance(&[clipped_update], &expected, 1e-6);
        assert_parity_with_tolerance(&[small_update], &expected, 1e-6);
    }
}
