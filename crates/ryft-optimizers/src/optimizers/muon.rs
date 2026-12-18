//! Update matrix parameters by orthogonalizing their momentum. Choose the optimizer according to which parameters you
//! want it to handle.
//!
//! Give [`Muon`] a layer with a weight matrix and a bias vector. By default, [`ScaleByMuon`] uses Newton–Schulz
//! iterations on the matrix momentum, while [`AdamW`] updates the bias. The optimizer puts both updates back into the
//! original structure. You can change the selection to treat a parameter of rank 3 or higher as a batch of matrices.
//!
//! Use [`Dimuon`] for low-rank adaptation (LoRA) factors. It optionally clips the gradients together, uses
//! [`ScaleByDimuon`] to condition each matrix by its row and column energies before and after orthogonalization, then
//! applies the learning rate. Route vectors and scalars to another optimizer. Dimuon here is an unofficial
//! reconstruction of the unpublished Thinking Machines algorithm.

use std::collections::HashMap;
use std::marker::PhantomData;

use ryft_core::{DataType, Parameter, ParameterError, ParameterPath, Parameterized};

use crate::macros::parameterized_state;
use crate::optimizers::adam::{AdamW, AdamWState};
use crate::{
    AddDecayedWeights, ClipByGlobalNorm, LeafPath, MuonDimensionNumbers, Optimizer, OptimizerError, OptimizerValue,
    ScaleByDimuon, ScaleByDimuonState, ScaleByMuon, ScaleByMuonState, ScaleBySchedule, ScaleByScheduleState, Schedule,
    SelectedLeaves, UpdateArguments, promote_gradients, restore_precision, validate_non_negative, validate_parameters,
};

// TODO(eaplatanios): Review this module.

parameterized_state! {
    /// State for the groups of parameters that [`Muon`] updates. Each non-empty group has one entry in its state
    /// vectors. An empty group has none, so a model with only matrices stores no [`AdamW`] state.
    ///
    /// Both groups keep their statistics in [`SelectedLeaves`] keyed by the original paths in `S`. For example, the
    /// momentum of `$.weights` has the path `$.muon[0].first_moments.weights`.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct MuonState<P, S> with family MuonStateFamily and marker leaf {
        /// Momentum, step count and coefficients for the matrices handled by [`ScaleByMuon`].
        muon: Vec<ScaleByMuonState<P, SelectedLeaves<P>>>,

        /// Step count for the matrix learning rate applied by [`ScaleBySchedule`].
        learning_rate: Vec<ScaleByScheduleState<P>>,

        /// Moments and schedule state for the leaves handled by [`AdamW`].
        adam: Vec<AdamWState<P, SelectedLeaves<P>>>,
    }
}

impl<P: Parameter, S> MuonState<P, S> {
    /// Returns the [`ScaleByMuon`] state, or [`None`] if there are no matrix leaves.
    #[inline]
    pub fn muon(&self) -> Option<&ScaleByMuonState<P, SelectedLeaves<P>>> {
        self.muon.first()
    }

    /// Returns the [`ScaleBySchedule`] state for the matrices, or [`None`] if only [`AdamW`] runs.
    #[inline]
    pub fn learning_rate(&self) -> Option<&ScaleByScheduleState<P>> {
        self.learning_rate.first()
    }

    /// Returns the [`AdamW`] state, or [`None`] if all leaves use Muon.
    #[inline]
    pub fn adam(&self) -> Option<&AdamWState<P, SelectedLeaves<P>>> {
        self.adam.first()
    }
}

/// Updates matrices with the orthogonalized momentum of [Jordan et al.
/// (2024)](https://kellerjordan.github.io/posts/muon/) and all remaining parameters with [`AdamW`].
///
/// # Choosing the Matrix Leaves
///
/// By default, [`ScaleByMuon`] handles every rank-2 leaf. To select matrices by path, supply a [dimension numbers
/// function](ScaleByMuon::with_dimension_numbers) through [`Self::with_muon`]. Returning [`MuonDimensionNumbers`]
/// selects a leaf and defines its rows, columns and batch axes. Returning [`None`] sends even a rank-2 leaf to AdamW. A
/// selected leaf needs a static shape and at least two dimensions.
///
/// Keep the selection stable across steps. [`MuonState`] holds separate statistics for each group. Both weight decay
/// masks see the original parameter paths, which must be unique even across groups. Distinct map keys with the same
/// [`Debug`](std::fmt::Debug) output can cause [`ParameterError::DuplicateParameterPaths`]. Muon handles this split
/// itself because its default choice depends on rank and [`Partition`](crate::Partition) selects by path. Both groups
/// receive empty [`UpdateArguments`] because neither needs additional inputs.
///
/// # Matrix Update
///
/// At step `t ≥ 1`, let `gₜ` be the gradient at `θₜ₋₁`. The default matrix transformation starts with zero momentum
/// `μ₀`, updates its moving average `μₜ` and forms the Nesterov estimate `μ̂ₜ`. It normalizes each matrix by its
/// Frobenius norm plus `ε` before the Newton–Schulz iterations.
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
/// The products in `Aₖ` and `Xₖ` are matrix products. The remaining operations are element-wise. The iterations use
/// coefficients `(a, b, c)` to move singular values toward one, so `Xₙ` approximates the orthogonal factor of `μ̂ₜ`. A
/// tall matrix is transposed before the iterations and transposed back afterward. Shape scaling always uses the
/// original row count (fan in) and column count (fan out).
///
/// The default width transfer scaling is `s = √max(1, fan out / fan in)`. To target a consistent root mean square `ϱ`
/// as in Liu et al. (2025), use [`Self::with_consistent_root_mean_square`]. This sets `s = ϱ · √max(fan in, fan out)`.
/// [`Self::with_weight_decay`] sets `λ` and [`Self::with_weight_decay_mask`] selects which matrices decay.
///
/// # Defaults and Shared Settings
///
/// The matrix group uses the defaults of [`ScaleByMuon`], including `β = 0.95`, `n = 5` and `ε = 1e-8`. AdamW uses
/// Nesterov momentum with `β₁ = 0.9`, `β₂ = 0.999`, the same `ε` and `ε̄ = 0`. Both groups start with the supplied
/// learning rate and no weight decay.
///
/// [`Self::with_epsilon`], [`Self::with_nesterov`] and [`Self::with_first_moment_data_type`] change both groups. To
/// give AdamW its own schedule without changing any other settings, use [`Self::with_adam_learning_rate`].
/// [`Self::with_adam`] replaces the whole fallback, including its weight decay and Nesterov settings.
///
/// # References
///
///   - Jordan et al. (2024). [Muon: An optimizer for hidden layers in neural
///     networks](https://kellerjordan.github.io/posts/muon/).
///   - Bernstein and Newhouse (2024). [Old Optimizer, New Norm: An Anthology](https://arxiv.org/abs/2409.20325).
///   - Liu et al. (2025). [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982).
#[derive(Clone, Debug)]
pub struct Muon<Sc: Schedule = f64, AdamSchedule: Schedule = Sc> {
    /// Orthogonalizes momentum and determines which leaves count as matrices.
    muon: ScaleByMuon,

    /// Target root mean square for matrix updates, or [`None`] for width transfer scaling.
    consistent_root_mean_square: Option<f64>,

    /// Decoupled weight decay applied after scaling each matrix direction.
    weight_decay: AddDecayedWeights,

    /// Learning rate schedule for the matrix group.
    learning_rate: ScaleBySchedule<Sc>,

    /// Updates all leaves outside the matrix group.
    adam: AdamW<AdamSchedule>,
}

impl<Sc: Clone + Schedule> Muon<Sc> {
    /// Creates a [`Muon`] optimizer with `learning_rate` for both groups. Pass an `f64` for a constant rate. Both
    /// groups use Nesterov momentum and start without weight decay.
    pub fn new(learning_rate: Sc) -> Self {
        let adam = AdamW::new(learning_rate.clone())
            .with_epsilon(1e-8)
            .unwrap()
            .with_weight_decay(0.0)
            .unwrap()
            .with_nesterov(true);
        Self {
            muon: ScaleByMuon::new(),
            consistent_root_mean_square: None,
            weight_decay: AddDecayedWeights::new(0.0).unwrap(),
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
            adam,
        }
    }
}

impl<Sc: Schedule, AdamSchedule: Schedule> Muon<Sc, AdamSchedule> {
    /// Replaces the matrix transformation with `muon`, including its momentum settings, coefficients and rule for
    /// selecting matrix leaves. The separate matrix schedule and weight decay stay in place.
    #[inline]
    pub fn with_muon(mut self, muon: ScaleByMuon) -> Self {
        self.muon = muon;
        self
    }

    /// Replaces the whole fallback for leaves outside the matrix group. Its weight decay mask sees the original
    /// paths. A fresh [`AdamW::new`] enables decay and disables Nesterov momentum, unlike [`Muon::new`].
    #[inline]
    pub fn with_adam<Learning: Schedule>(self, adam: AdamW<Learning>) -> Muon<Sc, Learning> {
        Muon {
            muon: self.muon,
            consistent_root_mean_square: self.consistent_root_mean_square,
            weight_decay: self.weight_decay,
            learning_rate: self.learning_rate,
            adam,
        }
    }

    /// Changes only the learning rate for the fallback. For example, `Muon::new(0.02).with_adam_learning_rate(0.001)`
    /// keeps Nesterov momentum enabled and weight decay disabled for both groups. The two schedules can have
    /// different types.
    #[inline]
    pub fn with_adam_learning_rate<Learning: Schedule>(self, learning_rate: Learning) -> Muon<Sc, Learning> {
        Muon {
            muon: self.muon,
            consistent_root_mean_square: self.consistent_root_mean_square,
            weight_decay: self.weight_decay,
            learning_rate: self.learning_rate,
            adam: self.adam.with_learning_rate(learning_rate),
        }
    }

    /// Sets `ε` in both groups. Muon uses it during preconditioning and AdamW adds it outside the square root.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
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
    pub fn with_first_moment_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        self.muon = self.muon.with_first_moment_data_type(data_type)?;
        self.adam = self.adam.with_first_moment_data_type(data_type)?;
        Ok(self)
    }

    /// Sets the matrix scaling factor to `ϱ · √max(rows, columns)` for `Some(ϱ)`, where `ϱ` is the target root mean
    /// square. Pass [`None`] for the default width transfer factor `√max(1, columns / rows)`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when the root mean square is negative or not finite.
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

    /// Sets the decoupled weight decay rate for matrix leaves. The current mask and the decay settings of AdamW stay in
    /// place.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `weight_decay` is not finite.
    pub fn with_weight_decay(mut self, weight_decay: f64) -> Result<Self, OptimizerError> {
        self.weight_decay = self.weight_decay.with_rate(weight_decay)?;
        Ok(self)
    }

    /// Applies weight decay to a matrix leaf only when `mask` accepts its original [`ParameterPath`]. See
    /// [`AddDecayedWeights::with_mask`] for how the predicate works.
    pub fn with_weight_decay_mask<Mask>(mut self, mask: Mask) -> Self
    where
        Mask: 'static + Fn(&ParameterPath) -> bool + Send + Sync,
    {
        self.weight_decay = self.weight_decay.with_mask(mask);
        self
    }

    /// Returns the [`ScaleByMuon`] transformation that selects and updates the matrix leaves.
    #[inline]
    pub fn muon(&self) -> &ScaleByMuon {
        &self.muon
    }

    /// Returns the [`AdamW`] optimizer that updates the other leaves.
    #[inline]
    pub fn adam(&self) -> &AdamW<AdamSchedule> {
        &self.adam
    }

    /// Returns the target root mean square, or [`None`] for width transfer scaling.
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
    pub fn learning_rate(&self) -> &Sc {
        self.learning_rate.schedule()
    }

    /// Splits `parameters` into matrix and AdamW groups. Keep the dimension numbers for each selected matrix so the
    /// selector runs only once per leaf.
    fn partition<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        dimension_numbers: &mut HashMap<ParameterPath, MuonDimensionNumbers>,
    ) -> Result<(SelectedLeaves<P>, SelectedLeaves<P>), OptimizerError> {
        let mut matrices = SelectedLeaves::new();
        let mut others = SelectedLeaves::new();
        for (path, leaf) in parameters.named_parameters() {
            // The two groups are merged by path, so even a collision across groups would lose a leaf.
            let path = LeafPath::new(path);
            if matrices.contains_key(&path) || others.contains_key(&path) {
                return Err(ParameterError::DuplicateParameterPaths { paths: vec![path.to_string()] }.into());
            }

            if let Some(numbers) = self.muon.matrix_dimension_numbers(path.path(), leaf.r#type().rank()) {
                dimension_numbers.insert(path.path().clone(), numbers);
                matrices.insert(path, leaf.clone());
            } else {
                others.insert(path, leaf.clone());
            }
        }
        Ok((matrices, others))
    }
}

impl<P: OptimizerValue, Sc: Schedule, AdamSchedule: Schedule> Optimizer<P> for Muon<Sc, AdamSchedule> {
    type State<S: Parameterized<P>> = MuonState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let mut dimension_numbers = HashMap::new();
        let (matrices, others) = self.partition(parameters, &mut dimension_numbers)?;
        let mut state = MuonState { muon: Vec::new(), learning_rate: Vec::new(), adam: Vec::new(), leaf: PhantomData };
        if !matrices.is_empty() {
            state.muon.push(self.muon.initialize_matrices(&matrices, |path, _| dimension_numbers.remove(path))?);
            state.learning_rate.push(self.learning_rate.initialize(&matrices)?);
        }
        if !others.is_empty() {
            state.adam.push(self.adam.initialize(&others)?);
        }
        Ok(state)
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = arguments;
        let (gradients, data_types) = promote_gradients(gradients)?;
        let paths = validate_parameters(&gradients, parameters)?;

        // Use the same selection for each gradient and its parameter. Keep the original paths in order so we can
        // rebuild the structure after updating both groups.
        let mut dimension_numbers = HashMap::new();
        let (matrix_parameters, other_parameters) = self.partition(parameters, &mut dimension_numbers)?;
        let structure = gradients.parameter_structure();
        let mut matrix_updates = SelectedLeaves::new();
        let mut other_updates = SelectedLeaves::new();
        for (path, gradient) in paths.iter().zip(gradients.into_parameters()) {
            let path = LeafPath::new(path.clone());
            if matrix_parameters.contains_key(&path) {
                matrix_updates.insert(path, gradient);
            } else {
                other_updates.insert(path, gradient);
            }
        }

        let MuonState { muon, learning_rate, adam, .. } = state;
        let mut next_state =
            MuonState { muon: Vec::new(), learning_rate: Vec::new(), adam: Vec::new(), leaf: PhantomData };
        let empty = UpdateArguments::new();

        if let (Some(muon), Some(learning_rate)) = (muon.into_iter().next(), learning_rate.into_iter().next()) {
            let (mut updates, muon) = self.muon.update_matrices(
                matrix_updates,
                muon,
                &matrix_parameters,
                |path, _| dimension_numbers.remove(path),
                |rows, columns| match self.consistent_root_mean_square {
                    Some(root_mean_square) => (rows.max(columns) as f64).sqrt() * root_mean_square,
                    None => (columns as f64 / rows as f64).max(1.0).sqrt(),
                },
            )?;

            if self.weight_decay.rate() != 0.0 {
                (updates, ()) = self.weight_decay.update(updates, (), &matrix_parameters, &empty)?;
            }

            let (updates, learning_rate) =
                self.learning_rate.update(updates, learning_rate, &matrix_parameters, &empty)?;
            matrix_updates = updates;
            next_state.muon.push(muon);
            next_state.learning_rate.push(learning_rate);
        } else if !matrix_updates.is_empty() {
            return Err(OptimizerError::StructureMismatch {
                message: "expected the state of `Muon` to have a state for its matrix leaves".to_string(),
            });
        }

        if let Some(adam) = adam.into_iter().next() {
            let (updates, adam) = self.adam.update(other_updates, adam, &other_parameters, &empty)?;
            other_updates = updates;
            next_state.adam.push(adam);
        } else if !other_updates.is_empty() {
            return Err(OptimizerError::StructureMismatch {
                message: "expected the state of `Muon` to have a state for its leaves that are not matrices"
                    .to_string(),
            });
        }

        let updates = paths
            .into_iter()
            .map(|path| {
                let path = LeafPath::new(path);
                matrix_updates.remove(&path).or_else(|| other_updates.remove(&path)).ok_or_else(|| {
                    OptimizerError::StructureMismatch {
                        message: format!("expected an update for the leaf at `{path}`"),
                    }
                })
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        Ok((restore_precision(S::from_parameters(structure, updates)?, &data_types)?, next_state))
    }
}

parameterized_state! {
    /// Carries the [`ScaleByDimuon`] momentum for the leaves of `S` and the learning rate step count between [`Dimuon`]
    /// updates. Global gradient clipping needs no state.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct DimuonState<P, S> with family DimuonStateFamily {
        /// Momentum for each matrix handled by [`ScaleByDimuon`].
        dimuon: ScaleByDimuonState<P, S>,

        /// Step count used by [`ScaleBySchedule`] to evaluate the learning rate.
        learning_rate: ScaleByScheduleState<P>,
    }
}

impl<P: Parameter, S> DimuonState<P, S> {
    /// Returns the [`ScaleByDimuon`] state containing the momentum for each leaf.
    #[inline]
    pub fn dimuon(&self) -> &ScaleByDimuonState<P, S> {
        &self.dimuon
    }

    /// Returns the [`ScaleBySchedule`] state that counts completed updates.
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
/// Each leaf must have a static shape of rank at least 2. The last two dimensions give the rows and columns of each
/// matrix. All leading dimensions form a batch. Use [`Partition`](crate::Partition) to send other leaves, including
/// scalars and vectors, to another optimizer.
///
/// With [`Self::with_gradient_clipping_norm`], [`ClipByGlobalNorm`] computes one scale `cₜ` across all the gradients
/// that reach Dimuon. For example, if you select only LoRA factors, their gradients alone contribute to the norm.
/// Clipping changes what enters the momentum, so it can affect later steps even if normalization cancels the scale on
/// the first step. [`ScaleByDimuon`] then computes a direction for each matrix independently and
/// [`ScaleBySchedule::learning_rate`] applies the negative learning rate.
///
/// # Update for One Matrix
///
/// At step `t ≥ 1`, let `gₜ` be the gradient at `θₜ₋₁` and `κ` the maximum global gradient norm. Without clipping, `cₜ
/// = 1`. For a matrix `W` of shape `m × n`, the update is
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
/// Products involving `L`, `R`, `Mₜ` and `Pₜ` are matrix products. Other operations are element-wise.
///
/// `‖Dₜ‖` is the Frobenius norm. A zero conditioned matrix `L · Mₜ · R` gives a zero update. For a nonzero direction,
/// `r = min(m, n)` is the smaller matrix dimension and `p` controls how the update norm scales relative to the
/// reference rank 32. There is no second moment, bias correction or weight decay.
///
/// # Defaults and Precision
///
/// The defaults match the Tinker settings. [`Self::with_beta1`] controls momentum decay `β₁ = 0.9`,
/// [`Self::with_damping`] sets relative energy damping `δ = 1e-4` and [`Self::with_rank_scaling_exponent`] sets `p =
/// 0.175`. Clipping starts disabled, equivalent to `grad_clip_norm = 0` in Tinker.
///
/// The reconstruction stores momentum in `bf16` and runs polar iterations in `f16`. Ryft computes statistics in `f32`,
/// or `f64` for `f64` gradients. See [`ScaleByDimuon`] for the precision of the stored state.
///
/// # References
///
///   - Thinking Machines. [Tinker documentation:
///     optimizers](https://tinker-docs.thinkingmachines.ai/tinker/optimizers/), which lists the hyperparameters of
///     Dimuon but not its formulation.
///   - anpaure. [Dimuon reverse engineered](https://github.com/anpaure/dimuon), the reconstruction implemented here.
///   - catid. [Reproduction of the Dimuon optimizer](https://github.com/catid/dimuon).
///   - Jordan et al. (2024). [Muon: An optimizer for hidden layers in neural
///     networks](https://kellerjordan.github.io/posts/muon/).
///   - Amsel, Persson, Musco, and Gower (2025). [The Polar Express: Optimal Matrix Sign Methods and Their Application
///     to the Muon Algorithm](https://arxiv.org/abs/2505.16932).
#[derive(Clone, Debug)]
pub struct Dimuon<Sc: Schedule = f64> {
    /// Optional global clipping applied before updating momentum.
    clipping: Option<ClipByGlobalNorm>,

    /// Conditions and orthogonalizes the momentum of each matrix.
    dimuon: ScaleByDimuon,

    /// Multiplies the normalized directions by the negative learning rate.
    learning_rate: ScaleBySchedule<Sc>,
}

impl<Sc: Schedule> Dimuon<Sc> {
    /// Creates a [`Dimuon`] optimizer with `learning_rate` and the defaults of [`ScaleByDimuon`]. Pass an `f64` for a
    /// constant rate. Gradient clipping starts disabled.
    pub fn new(learning_rate: Sc) -> Self {
        Self {
            clipping: None,
            dimuon: ScaleByDimuon::new(),
            learning_rate: ScaleBySchedule::learning_rate(learning_rate),
        }
    }

    /// Sets the momentum decay `β₁`. A larger `beta1` gives more weight to earlier gradients.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta1` is not in `[0, 1)`.
    pub fn with_beta1(mut self, beta1: f64) -> Result<Self, OptimizerError> {
        self.dimuon = self.dimuon.with_beta1(beta1)?;
        Ok(self)
    }

    /// Sets the relative damping `δ` added to the normalized row and column energies. Zero damping can produce NaNs
    /// when some rows or columns have zero energy and others do not.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `damping` is negative or not finite.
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
    pub fn with_rank_scaling_exponent(mut self, exponent: Option<f64>) -> Result<Self, OptimizerError> {
        self.dimuon = self.dimuon.with_rank_scaling_exponent(exponent)?;
        Ok(self)
    }

    /// Limits the global gradient norm to `maximum_norm` before updating momentum. Pass [`None`] to disable clipping,
    /// as a nonpositive `grad_clip_norm` does in the Tinker API. In Ryft, `Some(0.0)` is invalid.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if a supplied norm is nonpositive or nonfinite.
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
    pub fn learning_rate(&self) -> &Sc {
        self.learning_rate.schedule()
    }
}

impl<P: OptimizerValue, Sc: Schedule> Optimizer<P> for Dimuon<Sc> {
    type State<S: Parameterized<P>> = DimuonState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        Ok(DimuonState {
            dimuon: self.dimuon.initialize(parameters)?,
            learning_rate: self.learning_rate.initialize(parameters)?,
        })
    }

    fn update<S: Parameterized<P>>(
        &self,
        gradients: S,
        state: Self::State<S>,
        parameters: &S,
        arguments: &UpdateArguments<'_, P, S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        // Clip before accumulating momentum. Clipping the final direction instead would change the stored first
        // moments.
        let DimuonState { dimuon, learning_rate } = state;
        let (gradients, data_types) = promote_gradients(gradients)?;
        let gradients = match &self.clipping {
            Some(clipping) => clipping.update(gradients, (), parameters, arguments)?.0,
            None => gradients,
        };

        let (updates, dimuon) = self.dimuon.update(gradients, dimuon, parameters, arguments)?;
        let (updates, learning_rate) = self.learning_rate.update(updates, learning_rate, parameters, arguments)?;
        Ok((restore_precision(updates, &data_types)?, DimuonState { dimuon, learning_rate }))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use pretty_assertions::assert_eq;
    use ryft_core::{Array, ArrayType};

    use crate::tests::{RedactedKey, assert_parity, assert_parity_with_tolerance, parity_updates};
    use crate::transformations::muon::tests::{
        REFERENCE_TOLERANCE, assert_close, assert_reference, iterate, matrix_norms, reference_leaf, reference_updates,
        standard,
    };
    use crate::{LinearSchedule, Masked, NewtonSchulzCoefficients};

    use super::*;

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
        let schedule = LinearSchedule::new(0.001, 0.0, 100).unwrap();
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
    fn test_muon_debug() {
        let optimizer = Muon::new(0.02);
        assert_eq!(
            format!("{optimizer:?}"),
            format!(
                "Muon {{ muon: {:?}, consistent_root_mean_square: None, weight_decay: {:?}, learning_rate: {:?}, \
                 adam: {:?} }}",
                optimizer.muon(),
                optimizer.weight_decay(),
                ScaleBySchedule::learning_rate(0.02),
                optimizer.adam(),
            ),
        );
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
        let (updates, state) = optimizer.update(gradients, state, &parameters, &UpdateArguments::new()).unwrap();
        let (first, second) = (iterate(0.6, &standard()), iterate(0.8, &standard()));

        assert_close(&updates["weights"], &[-0.5 * (first + 0.1), 0.0, 0.0, -0.5 * (second + 0.1)]);
        assert_close(&updates["bias"], &[-0.5 * (0.9 * 0.1 / (1.0 - 0.81) + 1.0)]);
        assert_eq!(state.muon().unwrap().count(), &Array::scalar(1i32).unwrap());

        // For a `[2, 3]` leaf, width transfer scales by `√(3 / 2)`. A target root mean square of `0.2` changes the
        // factor to `0.2 · √3`.
        let parameters = vec![Array::matrix(2, 3, vec![0.0f32; 6]).unwrap()];
        let gradients = vec![Array::matrix(2, 3, vec![1.0f32, 2.0, 2.0, 2.0, 4.0, 4.0]).unwrap()];
        let scale = iterate(1.0, &standard()) / 45f64.sqrt();
        for (optimizer, shape_scale) in [
            (Muon::new(1.0), 1.5f64.sqrt()),
            (Muon::new(1.0).with_consistent_root_mean_square(Some(0.2)).unwrap(), 0.2 * 3f64.sqrt()),
        ] {
            let state = optimizer.initialize(&parameters).unwrap();
            let (updates, _) =
                optimizer.update(gradients.clone(), state, &parameters, &UpdateArguments::new()).unwrap();
            assert_close(&updates[0], &[1.0, 2.0, 2.0, 2.0, 4.0, 4.0].map(|element| -element * scale * shape_scale));
        }
    }

    #[test]
    fn test_muon_update_with_dimension_numbers() {
        // A nested selector receives the original path. The first leaf contains two column vectors along axis 0,
        // batched along axis 1. Send the second leaf to AdamW despite its rank.
        let muon = ScaleByMuon::new()
            .with_dimension_numbers(|path| {
                (*path == ParameterPath::root().tuple_index(0)).then(|| MuonDimensionNumbers::new(vec![0], vec![2]))
            })
            .with_newton_schulz_coefficients(NewtonSchulzCoefficients::standard(), 0)
            .unwrap();
        let optimizer = Muon::new(1.0).with_muon(muon).with_nesterov(false).with_adam_learning_rate(0.5);
        let optimizer = Masked::new(optimizer, |_| true);
        let r#type = ArrayType::new_static(DataType::F32, [2, 2, 1]);
        let parameters =
            (Array::from_elements(r#type.clone(), &[0f32; 4]).unwrap(), Array::matrix(1, 1, vec![0f32]).unwrap());
        let gradients =
            (Array::from_elements(r#type, &[3f32, 0.0, 4.0, 2.0]).unwrap(), Array::matrix(1, 1, vec![1f32]).unwrap());
        let state = optimizer.initialize(&parameters).unwrap();
        let (updates, _) = optimizer.update(gradients, state, &parameters, &UpdateArguments::new()).unwrap();
        assert_close(&updates.0, &[-0.6, 0.0, -0.8, -1.0]);
        assert_close(&updates.1, &[-0.5]);
    }

    #[test]
    fn test_muon_update_mismatched_state() {
        let optimizer = Muon::new(0.1);
        let scalar = Array::scalar(1f32).unwrap();
        let matrix = Array::matrix(1, 1, vec![1f32]).unwrap();

        // Changing a leaf's rank can change its optimizer even when its path stays the same.
        let state = optimizer.initialize(&scalar).unwrap();
        assert!(matches!(
            optimizer.update(matrix.clone(), state, &matrix, &UpdateArguments::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the state of `Muon` to have a state for its matrix leaves",
        ));

        let state = optimizer.initialize(&vec![matrix.clone()]).unwrap();
        let parameters = vec![matrix, scalar];
        assert!(matches!(
            optimizer.update(parameters.clone(), state, &parameters, &UpdateArguments::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected the state of `Muon` to have a state for its leaves that are not matrices",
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

        let (updates, _) = optimizer.update(gradients, state, &parameters, &UpdateArguments::new()).unwrap();
        assert_eq!(updates[0].elements::<f32>().unwrap(), vec![-1.0]);
        assert_eq!(updates[1].elements::<f32>().unwrap(), vec![-0.5]);
        assert_eq!(updates[2].elements::<f32>().unwrap(), vec![0.0]);
        assert_eq!(updates[3].elements::<f32>().unwrap(), vec![0.0]);
    }

    #[test]
    fn test_muon_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.contrib.muon(0.1)`. The `weights` matrix goes through Newton–Schulz iterations and the
        // `bias` vector through Adam with Nesterov momentum.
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

        // Optax 9ecde04b: `optax.contrib.muon(0.1, weight_decay=0.01, nesterov=False, consistent_rms=0.2)`.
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
    fn test_dimuon_new() {
        let optimizer = Dimuon::new(0.02);
        assert_eq!(optimizer.learning_rate(), &0.02);
        assert_eq!(optimizer.dimuon(), &ScaleByDimuon::new());
        assert_eq!(optimizer.clipping(), None);
    }

    #[test]
    fn test_dimuon_with_beta1() {
        let optimizer = Dimuon::new(0.02).with_beta1(0.8).unwrap();
        assert_eq!(optimizer.dimuon().beta1(), 0.8);
        assert!(matches!(
            Dimuon::new(0.02).with_beta1(1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`beta1` must be in `[0, 1)` but got `1`",
        ));
    }

    #[test]
    fn test_dimuon_with_damping() {
        let optimizer = Dimuon::new(0.02).with_damping(0.01).unwrap();
        assert_eq!(optimizer.dimuon().damping(), 0.01);
        assert!(matches!(
            Dimuon::new(0.02).with_damping(-1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`damping` must be finite and non-negative but got `-1`",
        ));
    }

    #[test]
    fn test_dimuon_with_rank_scaling_exponent() {
        let optimizer = Dimuon::new(0.02).with_rank_scaling_exponent(None).unwrap();
        assert_eq!(optimizer.dimuon().rank_scaling_exponent(), None);
        assert!(matches!(
            Dimuon::new(0.02).with_rank_scaling_exponent(Some(f64::INFINITY)),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`rank_scaling_exponent` must be finite but got `inf`",
        ));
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
            ("experts", reference_leaf(2, DataType::F32, &[1.0; 12])),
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
        // Evaluate the Dimuon equations in NumPy `float64` with learning rate `0.02`, `β₁ = 0.8` and a clipping norm of
        // `1` across all three leaves in `reference_gradients`, then round the updates to `float32`. Only step three
        // avoids clipping because its gradients are scaled by `0.05`.
        const DIMUON_UPDATES: [[[f32; 12]; 3]; 4] = [
            [
                [
                    -0.007202116,
                    -0.009939762,
                    -0.008002595,
                    -0.0023016538,
                    -0.0017211273,
                    0.0025674384,
                    0.0056484737,
                    0.0060729985,
                    0.010445504,
                    0.0051015867,
                    -0.0026416997,
                    -0.009142525,
                ],
                [
                    -0.0035615643,
                    -0.007038035,
                    -0.0072041024,
                    -0.0071287295,
                    0.0015775374,
                    0.009541931,
                    0.010759487,
                    0.005445054,
                    -0.0024302104,
                    -0.0037350662,
                    -0.007075327,
                    -0.007088192,
                ],
                [
                    -0.009915453,
                    -0.0071868775,
                    -0.0010782002,
                    -0.004373406,
                    0.0041672876,
                    0.010748042,
                    0.009244421,
                    0.00019390273,
                    -0.00894781,
                    -0.0048007644,
                    -0.007875603,
                    -0.0072464217,
                ],
            ],
            [
                [
                    -0.014171678,
                    -0.007636231,
                    -0.0008531793,
                    0.0028013096,
                    0.0047657033,
                    0.006925948,
                    0.003975218,
                    0.002157644,
                    0.0060019037,
                    -0.0053411694,
                    -0.006896192,
                    -0.007285435,
                ],
                [
                    -0.0072427117,
                    -0.0043595047,
                    -0.00039300477,
                    -0.0014239909,
                    0.007025616,
                    0.012266508,
                    0.009650528,
                    -0.00042238281,
                    -0.009234176,
                    -0.0073115607,
                    -0.0042989473,
                    -0.00023731038,
                ],
                [
                    -0.011066818,
                    -0.0014219234,
                    0.006285476,
                    0.0024941529,
                    0.007032431,
                    0.009135858,
                    0.0016851785,
                    -0.004966017,
                    -0.01367908,
                    -0.007580766,
                    -0.0054235756,
                    0.0012813105,
                ],
            ],
            [
                [
                    -0.012683462,
                    -0.005549727,
                    -0.0010890504,
                    0.0064897607,
                    0.005403313,
                    0.004853652,
                    0.00424872,
                    0.0028238178,
                    0.0023776968,
                    -0.0037158553,
                    -0.007027086,
                    -0.011893493,
                ],
                [
                    -0.007133562,
                    -0.004955624,
                    -0.00020512867,
                    0.0016728848,
                    0.0062190965,
                    0.00915547,
                    0.008251468,
                    -0.0017659523,
                    -0.0132668605,
                    -0.007206949,
                    -0.0049097566,
                    -3.330259e-5,
                ],
                [
                    -0.009355753,
                    -0.002466634,
                    0.008587569,
                    0.003753067,
                    0.0066594514,
                    0.008794816,
                    9.68494e-5,
                    -0.0073440773,
                    -0.008628694,
                    -0.01080218,
                    -0.0066879895,
                    0.003650729,
                ],
            ],
            [
                [
                    0.0050487965,
                    0.0066081746,
                    0.007467413,
                    0.008107507,
                    0.0027589086,
                    -0.0009155697,
                    -0.0037084734,
                    -0.009435855,
                    -0.010117673,
                    -0.004714758,
                    -0.00029106188,
                    0.009873042,
                ],
                [
                    9.267074e-5,
                    0.004579306,
                    0.008071777,
                    0.007916593,
                    0.00072020513,
                    -0.008781981,
                    -0.012276553,
                    -0.0074521555,
                    0.0022848062,
                    0.00026372724,
                    0.004671154,
                    0.008015214,
                ],
                [
                    0.008034059,
                    0.008298023,
                    0.00500732,
                    0.0051387316,
                    -0.0010384883,
                    -0.010825052,
                    -0.009325593,
                    -0.0031249863,
                    0.0047248327,
                    0.004456313,
                    0.010487317,
                    0.0073650875,
                ],
            ],
        ];

        let optimizer = Dimuon::new(0.02).with_beta1(0.8).unwrap().with_gradient_clipping_norm(Some(1.0)).unwrap();
        let updates = reference_updates(&optimizer, DataType::F32);
        let precise = reference_updates(&optimizer, DataType::F64);
        assert_reference(&precise, &DIMUON_UPDATES, 1e-6);
        assert_reference(&updates, &DIMUON_UPDATES, REFERENCE_TOLERANCE);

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
            let (updates, state) = optimizer.update(gradients, state, &parameters, &UpdateArguments::new()).unwrap();
            let moments = state.dimuon().first_moments()[0].elements::<f32>().unwrap();
            assert_parity_with_tolerance(&[moments], &[expected_moments], 1e-6);
            updates[0].elements::<f32>().unwrap()
        });
        let expected = [unclipped_update];
        assert_parity_with_tolerance(&[clipped_update], &expected, 1e-6);
        assert_parity_with_tolerance(&[small_update], &expected, 1e-6);
    }
}
