//! Turn matrix gradients into update directions by orthogonalizing their momentum. These transformations return
//! directions before the optimizer applies the negative learning rate.
//!
//! [`ScaleByMuon`] uses Newton–Schulz iterations on the corrected momentum. Use [`Muon`](crate::Muon) to select matrix
//! parameters, scale their updates by shape, apply weight decay and send other parameters to [`AdamW`](crate::AdamW).
//!
//! [`ScaleByDimuon`] uses the previous momentum of each low-rank adaptation (LoRA) factor to scale the rows and columns
//! of the new momentum. It applies the same scales again after orthogonalization. [`Dimuon`](crate::Dimuon) adds a
//! learning rate and optional global gradient clipping. The algorithm is an unofficial reconstruction of the
//! unpublished Thinking Machines optimizer.
//!
//! Both rules arrange each parameter's momentum as `[batch, rows, columns]` and orthogonalize each matrix
//! independently. By default, they use batched products, transposes, Frobenius norms and polynomial iterations to move
//! the singular values toward one. Muon's optional adaptive scaling uses one inner product across all matrices of each
//! parameter. The update has the gradient's original shape.

use std::fmt::{Debug, Formatter, Result as FormattingResult};
use std::marker::PhantomData;
use std::slice::from_ref;
use std::sync::Arc;

use ryft_core::{
    Add, ArrayType, Axes, ComparisonDirection, Concatenate, DataType, Div, Dot, DotDimensionNumbers, MatrixNormKind,
    Mul, Parameter, ParameterPath, Parameterized, ProgramError, ReductionKind, Shape, Sharding, ShardingDimension,
    TypeError, Typed,
};
use ryft_macros::Parameterized;

use crate::transformations::normalization::safe_sqrt;
use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, UpdateContext, bias_corrected, bias_correction,
    filled_statistics, initial_count, statistic_type, update_moment, validate_decay_rate, validate_finite,
    validate_floating_point, validate_non_negative, validate_parameters, validate_static_dimensions,
    validate_statistics,
};

/// Tells [`ScaleByMuon`] which axes form the rows and columns of each matrix. Multiply the extents of the reduction
/// axes to get the row count (fan in) and those of the output axes to get the column count (fan out). All remaining
/// axes form a batch of matrices that Muon orthogonalizes independently.
///
/// For a parameter of shape `[4, 2, 3]`, reduction axis `-2` and output axis `-1` give four matrices of shape `[2, 3]`.
/// Grouping axes `0` and `1` as reduction axes instead gives one matrix of shape `[8, 3]`.
///
/// The default axes for a rank-2 parameter are `0` for rows and `1` for columns. Negative axes count from the end.
/// Each axis must lie in `[-rank, rank)` and occur at most once across both lists after normalization.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MuonDimensionNumbers {
    /// Axes whose extents multiply to the number of rows.
    reduction_axes: Vec<isize>,

    /// Axes whose extents multiply to the number of columns.
    output_axes: Vec<isize>,
}

impl MuonDimensionNumbers {
    /// Groups `reduction_axes` into rows and `output_axes` into columns. [`ScaleByMuon`] checks both lists against the
    /// shape of each parameter during initialization and updates.
    #[inline]
    pub fn new(reduction_axes: Vec<isize>, output_axes: Vec<isize>) -> Self {
        Self { reduction_axes, output_axes }
    }

    /// Returns the axes whose extents multiply to the number of rows.
    #[inline]
    pub fn reduction_axes(&self) -> &[isize] {
        &self.reduction_axes
    }

    /// Returns the axes whose extents multiply to the number of columns.
    #[inline]
    pub fn output_axes(&self) -> &[isize] {
        &self.output_axes
    }

    /// Resolves negative axes against `shape` and rejects ranks below 2, repeated axes and out-of-range axes.
    /// Returns the batch axes in increasing order, then the normalized reduction and output axes.
    #[allow(clippy::type_complexity)]
    fn resolve(&self, shape: &[usize]) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>), OptimizerError> {
        let rank = shape.len();
        if rank < 2 {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!("`ScaleByMuon` requires parameters of rank at least 2 but got rank {rank}"),
            });
        }

        let reduction_axes =
            Axes::from(&self.reduction_axes)
                .normalize(rank)
                .map_err(|error| OptimizerError::InvalidConfiguration {
                    message: format!("invalid reduction axes for `ScaleByMuon` because {error}"),
                })?;
        let output_axes =
            Axes::from(&self.output_axes)
                .normalize(rank)
                .map_err(|error| OptimizerError::InvalidConfiguration {
                    message: format!("invalid output axes for `ScaleByMuon` because {error}"),
                })?;
        if reduction_axes.iter().any(|axis| output_axes.contains(axis)) {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!(
                    "the reduction axes {reduction_axes:?} and the output axes {output_axes:?} of `ScaleByMuon` must \
                     be disjoint",
                ),
            });
        }

        let batch_axes = (0..rank)
            .filter(|axis| !reduction_axes.contains(axis) && !output_axes.contains(axis))
            .collect::<Vec<_>>();
        Ok((batch_axes, reduction_axes, output_axes))
    }
}

impl Default for MuonDimensionNumbers {
    #[inline]
    fn default() -> Self {
        Self::new(vec![0], vec![1])
    }
}

/// Chooses the triples `(a, b, c)` for the Newton–Schulz iterations in [`ScaleByMuon`]. Each iteration replaces `X`
/// with `a · X + (b · A + c · A²) · X` for `A = X Xᵀ`.
#[derive(Clone, Debug, PartialEq)]
pub enum NewtonSchulzCoefficients {
    /// Reuses one triple for every iteration. The configured step count sets the number of iterations.
    Constant([f64; 3]),

    /// Uses each triple once in order. The list must contain at least one triple and fit within the configured step
    /// count. A shorter list stops the iterations early.
    PerStep(Vec<[f64; 3]>),
}

impl NewtonSchulzCoefficients {
    /// Returns the default coefficients `(3.4445, -4.7750, 2.0315)` of [`ScaleByMuon`].
    #[inline]
    pub fn standard() -> Self {
        Self::Constant([3.4445, -4.7750, 2.0315])
    }

    /// Returns the five coefficient triples of [Dion](https://arxiv.org/abs/2504.05295).
    #[inline]
    pub fn dion() -> Self {
        Self::PerStep(vec![
            [4.0848, -6.8946, 2.9270],
            [3.9505, -6.3029, 2.6377],
            [3.7418, -5.5913, 2.3037],
            [2.8769, -3.1427, 1.2046],
            [2.8366, -3.0525, 1.2012],
        ])
    }
}

/// Chooses how [`ScaleByMuon`] normalizes each matrix `X` before the Newton–Schulz steps. Normalization also runs when
/// the step count is zero. For a tall matrix, `X` denotes its transpose so that the Gram matrix `X Xᵀ` uses the smaller
/// dimension.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MuonPreconditioning {
    /// Divides `X` by its Schatten `p`-norm plus `ε`. The norm is the `p`-norm of the singular values. Zero Gram
    /// iterations (the default) give `p = 2`, the Frobenius norm. Each iteration doubles `p`, so the norm approaches
    /// the spectral norm from above.
    Schatten {
        /// Number of [Gram iterations](https://proceedings.mlr.press/v202/delattre23a.html). Each requires one matrix
        /// product. The first Newton–Schulz step reuses `X Xᵀ` and `(X Xᵀ)²` when available.
        gram_iterations: usize,
    },

    /// Applies the almost orthogonal layer scaling of [Prach and Lampert (2022)](https://arxiv.org/abs/2208.03160).
    /// Divides each row of `X` by `√s + ε`, where `s` sums the absolute entries in the corresponding row of `X Xᵀ`.
    Aol,

    /// Divides `X` by its largest singular value plus `ε`. Every update then computes the singular values of each
    /// matrix, which takes much more work than the few matrix products with which [`Self::Schatten`] approximates the
    /// same norm. Matrices that are sharded over several devices are gathered on each of them first.
    Spectral,
}

/// Carries momentum and a step count between [`ScaleByMuon`] updates. The momentum follows the parameterized
/// structure `S`. Initialization stores the Newton–Schulz coefficients in `f32` with shape `[3]` for a shared
/// triple or `[n, 3]` for `n` iterations with separate triples. When restoring a checkpoint, the saved values take
/// precedence over the configured coefficients. Their data type and shape must match the current configuration.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ScaleByMuonState<P: Parameter, S: Parameterized<P>> {
    /// Rank-0 `i32` count of completed updates used for bias correction.
    count: P,

    /// Exponential moving average of each parameter's gradients before bias correction.
    first_moments: S,

    /// Coefficient triples shared by all matrices.
    newton_schulz_coefficients: P,
}

impl<P: Parameter, S: Parameterized<P>> ScaleByMuonState<P, S> {
    /// Returns the rank-0 `i32` count of completed updates. The count saturates at `i32::MAX`.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the uncorrected momentum for each parameter.
    #[inline]
    pub fn first_moments(&self) -> &S {
        &self.first_moments
    }

    /// Returns the Newton–Schulz coefficients stored in the state at initialization.
    #[inline]
    pub fn newton_schulz_coefficients(&self) -> &P {
        &self.newton_schulz_coefficients
    }
}

/// Approximates the orthogonal factor of each matrix of momentum with the Newton–Schulz iterations of
/// [Jordan et al. (2024)](https://kellerjordan.github.io/posts/muon/). Use [`Muon`](crate::Muon) for the full
/// optimizer, including shape scaling, weight decay and the learning rate.
///
/// # Choosing Matrix Axes
///
/// Every parameter needs a static shape and [`MuonDimensionNumbers`]. By default, only rank-2 parameters receive
/// [`MuonDimensionNumbers::default`]. To process a batch of matrices, supply a function of the [`ParameterPath`] and
/// [`ArrayType`] with [`Self::with_dimension_numbers`]. At initialization this transformation rejects parameters
/// without dimension numbers. Muon routes them to [`AdamW`](crate::AdamW).
///
/// # From Momentum to a Direction
///
/// The momentum starts at `μ₀ = 0`. At step `t ≥ 1`, `gₜ` is the gradient, `β` controls how much of the previous
/// momentum carries forward and `μ̂ₜ` is the Nesterov estimate. With the default Frobenius preconditioning, the update
/// is `Xₙ` from the following recurrence.
///
/// ```text
/// μₜ = β · μₜ₋₁ + (1 − β) · gₜ
/// μ̂ₜ = β · μₜ / (1 − βᵗ⁺¹) + (1 − β) · gₜ / (1 − βᵗ)
/// X₀ = μ̂ₜ / (‖μ̂ₜ‖ + ε)
/// Aₖ = Xₖ₋₁ · Xₖ₋₁ᵀ
/// Xₖ = a · Xₖ₋₁ + (b · Aₖ + c · Aₖ²) · Xₖ₋₁   for k = 1, …, n
/// ```
///
/// Each matrix is transposed first if it has more rows than columns, keeping the Gram matrix `Aₖ` small. Muon restores
/// the original orientation after the iterations. `‖·‖` denotes the Frobenius norm and `ε` stabilizes the division. The
/// products in `Aₖ` and `Xₖ` are matrix products. All other operations are elementwise. Each iteration uses a triple
/// `(a, b, c)` to move the singular values toward one.
///
/// The defaults are `β = 0.95`, `ε = 1e-8`, Nesterov momentum, [`MuonPreconditioning::Schatten`] with zero Gram
/// iterations, five Newton–Schulz steps with [`NewtonSchulzCoefficients::standard`] and no adaptive scaling.
/// [`Self::with_newton_schulz_coefficients`] changes the triples and step count. [`Self::with_preconditioning`]
/// selects a different normalization with [`MuonPreconditioning`].
///
/// Pass `false` to [`Self::with_nesterov`] to use the bias corrected estimate `μ̂ₜ = μₜ / (1 − βᵗ)`. Enabling
/// [`Self::with_adaptive`] returns `⟨μ̂ₜ, Xₙ⟩ · Xₙ`. The inner product sums elementwise products across all matrices
/// of one parameter, so they share the same final scale.
///
/// The returned direction has the gradient's shape and data type. The next [`ScaleByMuonState`] keeps the uncorrected
/// momentum `μₜ`, so changing how the estimate is orthogonalized does not change the stored moment.
///
/// # References
///
///   - Jordan et al. (2024).
///     [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/).
///   - Bernstein and Newhouse (2024). [Old Optimizer, New Norm: An Anthology](https://arxiv.org/abs/2409.20325).
#[derive(Clone)]
pub struct ScaleByMuon {
    /// Coefficients copied into the optimizer state at initialization.
    newton_schulz_coefficients: NewtonSchulzCoefficients,

    /// Number of polynomial iterations applied to each matrix in one update.
    newton_schulz_steps: usize,

    /// Fraction `β` of the previous momentum retained at each step.
    beta: f64,

    /// Stabilizer added to each divisor during preconditioning.
    epsilon: f64,

    /// Momentum storage type, or [`None`] to infer it from each parameter.
    first_moment_data_type: Option<DataType>,

    /// Whether the direction uses the Nesterov estimate of momentum.
    nesterov: bool,

    /// Whether to multiply each direction by its inner product with the corrected momentum.
    adaptive: bool,

    /// How to normalize each matrix for the iterations.
    preconditioning: MuonPreconditioning,

    /// Maps each parameter path and type to matrix axes. By default, only rank-2 parameters receive axes.
    dimension_numbers: Option<Arc<dyn Fn(&ParameterPath, &ArrayType) -> Option<MuonDimensionNumbers> + Send + Sync>>,
}

impl ScaleByMuon {
    /// Creates the default [`ScaleByMuon`] transformation for rank-2 parameters with five Newton–Schulz iterations.
    #[inline]
    pub fn new() -> Self {
        Self {
            newton_schulz_coefficients: NewtonSchulzCoefficients::standard(),
            newton_schulz_steps: 5,
            beta: 0.95,
            epsilon: 1e-8,
            first_moment_data_type: None,
            nesterov: true,
            adaptive: false,
            preconditioning: MuonPreconditioning::Schatten { gram_iterations: 0 },
            dimension_numbers: None,
        }
    }

    /// Uses `coefficients` for the Newton–Schulz iterations. A constant triple runs for exactly `steps` iterations.
    /// With [`NewtonSchulzCoefficients::PerStep`], each triple runs once and `steps` only limits the list length.
    ///
    /// With a constant triple and zero steps, Muon still applies the selected [preconditioner](MuonPreconditioning).
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] if any coefficient is non-finite after conversion to `f32`,
    /// the list of per-step coefficients is empty or the list has more triples than steps.
    pub fn with_newton_schulz_coefficients(
        mut self,
        coefficients: NewtonSchulzCoefficients,
        steps: usize,
    ) -> Result<Self, OptimizerError> {
        let triples = match &coefficients {
            NewtonSchulzCoefficients::Constant(triple) => from_ref(triple),
            NewtonSchulzCoefficients::PerStep(triples) => triples.as_slice(),
        };
        if triples.iter().flatten().any(|coefficient| !(*coefficient as f32).is_finite()) {
            return Err(OptimizerError::InvalidConfiguration {
                message: "the Newton–Schulz coefficients must be finite in `f32`".to_string(),
            });
        }

        if let NewtonSchulzCoefficients::PerStep(triples) = &coefficients
            && (triples.is_empty() || triples.len() > steps)
        {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!(
                    "expected between 1 and {} triples of Newton–Schulz coefficients but got {}",
                    steps,
                    triples.len(),
                ),
            });
        }

        self.newton_schulz_steps = match &coefficients {
            NewtonSchulzCoefficients::Constant(_) => steps,
            NewtonSchulzCoefficients::PerStep(triples) => triples.len(),
        };
        self.newton_schulz_coefficients = coefficients;

        Ok(self)
    }

    /// Sets the fraction `β` of the previous momentum to retain. With `beta = 0`, the estimate is the current gradient.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta` is not in `[0, 1)`.
    #[inline]
    pub fn with_beta(mut self, beta: f64) -> Result<Self, OptimizerError> {
        validate_decay_rate("beta", beta)?;
        self.beta = beta;
        Ok(self)
    }

    /// Sets the stabilizer `ε` added to the Schatten or spectral norm or to the square root of each absolute Gram row
    /// sum for [`MuonPreconditioning::Aol`]. Zero matrices and rows stay zero even when `ε = 0`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
    #[inline]
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("epsilon", epsilon)?;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Stores momentum in `data_type` between steps. The update still computes the moment in `f32`, or `f64` for `f64`
    /// gradients, before converting it back to the storage type.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `data_type` is not a floating-point data type.
    #[inline]
    pub fn with_first_moment_data_type(mut self, data_type: DataType) -> Result<Self, OptimizerError> {
        validate_floating_point("first_moment_data_type", data_type)?;
        self.first_moment_data_type = Some(data_type);
        Ok(self)
    }

    /// Uses the Nesterov estimate when `nesterov` is `true`. Pass `false` for the bias corrected moving average alone.
    #[inline]
    pub fn with_nesterov(mut self, nesterov: bool) -> Self {
        self.nesterov = nesterov;
        self
    }

    /// When `adaptive` is `true`, multiplies the orthogonalized direction by its inner product with the corrected
    /// momentum. The inner product spans all matrices of one parameter.
    #[inline]
    pub fn with_adaptive(mut self, adaptive: bool) -> Self {
        self.adaptive = adaptive;
        self
    }

    /// Selects the [normalization](MuonPreconditioning) applied to each matrix before the Newton–Schulz steps.
    #[inline]
    pub fn with_preconditioning(mut self, preconditioning: MuonPreconditioning) -> Self {
        self.preconditioning = preconditioning;
        self
    }

    /// Uses each parameter's [`ParameterPath`] and [`ArrayType`] to choose its [`MuonDimensionNumbers`]. The function
    /// replaces the rank-2 default. To retain it, return default axes for rank-2 types. Returning [`None`] rejects the
    /// parameter in standalone use and routes it to [`AdamW`](crate::AdamW) in [`Muon`](crate::Muon).
    #[inline]
    pub fn with_dimension_numbers<DimensionNumbers>(mut self, dimension_numbers: DimensionNumbers) -> Self
    where
        DimensionNumbers: 'static + Fn(&ParameterPath, &ArrayType) -> Option<MuonDimensionNumbers> + Send + Sync,
    {
        self.dimension_numbers = Some(Arc::new(dimension_numbers));
        self
    }

    /// Returns the Newton–Schulz coefficients used to initialize the state.
    #[inline]
    pub fn newton_schulz_coefficients(&self) -> &NewtonSchulzCoefficients {
        &self.newton_schulz_coefficients
    }

    /// Returns the iteration count. With per-step coefficients this is the length of the list, even if `steps` was
    /// larger.
    #[inline]
    pub fn newton_schulz_steps(&self) -> usize {
        self.newton_schulz_steps
    }

    /// Returns the fraction `β` of momentum retained from the previous step.
    #[inline]
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Returns the stabilizer `ε` used during preconditioning.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Returns the momentum storage type, or [`None`] to use `f64` for `f64` parameters and `f32` otherwise.
    #[inline]
    pub fn first_moment_data_type(&self) -> Option<DataType> {
        self.first_moment_data_type
    }

    /// Returns whether the update uses the Nesterov estimate.
    #[inline]
    pub fn nesterov(&self) -> bool {
        self.nesterov
    }

    /// Returns whether all matrices of a parameter share an adaptive scale.
    #[inline]
    pub fn adaptive(&self) -> bool {
        self.adaptive
    }

    /// Returns the rule used to normalize each matrix before polynomial iteration.
    #[inline]
    pub fn preconditioning(&self) -> MuonPreconditioning {
        self.preconditioning
    }

    /// Returns the matrix axes selected for `path` and `parameter_type`. Without a selector, only rank-2 parameters
    /// receive default axes. [`Muon`](crate::Muon) routes the parameter to [`AdamW`](crate::AdamW) when the selector
    /// returns [`None`].
    pub(crate) fn matrix_dimension_numbers(
        &self,
        path: &ParameterPath,
        parameter_type: &ArrayType,
    ) -> Option<MuonDimensionNumbers> {
        match &self.dimension_numbers {
            Some(function) => function(path, parameter_type),
            None if parameter_type.rank() == 2 => Some(MuonDimensionNumbers::default()),
            None => None,
        }
    }

    /// Checks the chosen axes before allocating the moments. [`Muon`](crate::Muon) passes its partition's choices so
    /// that each selector runs once per parameter.
    pub(crate) fn initialize_matrices<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        mut dimension_numbers: impl FnMut(&ParameterPath, &ArrayType) -> Option<MuonDimensionNumbers>,
    ) -> Result<ScaleByMuonState<P, S>, OptimizerError> {
        for (path, parameter) in parameters.named_parameters() {
            let parameter_type = parameter.r#type();
            let rank = parameter_type.rank();
            let numbers =
                dimension_numbers(&path, &parameter_type).ok_or_else(|| OptimizerError::InvalidConfiguration {
                    message: format!(
                        "`ScaleByMuon` requires dimension numbers for the rank-{rank} parameter at `{path}`",
                    ),
                })?;
            let shape = validate_static_dimensions(self, &path, parameter)?;
            numbers.resolve(&shape).map_err(|error| OptimizerError::InvalidConfiguration {
                message: format!("invalid matrix axes at `{path}` because {error}"),
            })?;
        }

        let count = initial_count(self, parameters)?;
        Ok(ScaleByMuonState {
            newton_schulz_coefficients: self.coefficients(&count)?,
            count,
            first_moments: filled_statistics(parameters, 0.0, self.first_moment_data_type)?,
        })
    }

    /// Updates the momentum and orthogonalizes the resulting estimate for each validated path.
    /// [`Muon`](crate::Muon) passes the dimension numbers it already chose when splitting the parameters. Its
    /// `shape_scale` uses row and column counts before any transposition. The standalone transformation supplies a
    /// scale of one.
    pub(crate) fn update_matrices<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        mut gradients: S,
        mut state: ScaleByMuonState<P, S>,
        paths: &[ParameterPath],
        mut dimension_numbers: impl FnMut(&ParameterPath, &ArrayType) -> Option<MuonDimensionNumbers>,
        shape_scale: impl Fn(usize, usize) -> f64,
    ) -> Result<(S, ScaleByMuonState<P, S>), OptimizerError> {
        validate_statistics("first_moments", paths, &state.first_moments, parameters)?;

        let coefficients = state.newton_schulz_coefficients.r#type();
        let expected = match &self.newton_schulz_coefficients {
            NewtonSchulzCoefficients::Constant(_) => Shape::from([3]),
            NewtonSchulzCoefficients::PerStep(triples) => Shape::from([triples.len(), 3]),
        };
        if coefficients.shape() != &expected || coefficients.data_type() != DataType::F32 {
            return Err(OptimizerError::StructureMismatch {
                message: format!(
                    "expected Newton–Schulz coefficients of type `f32{expected}` but got `{coefficients}`"
                ),
            });
        }

        let count = state.count.increment_count()?;
        let step = count.convert_to(DataType::F32)?;
        let correction = bias_correction(&step, self.beta)?;
        let nesterov = if self.nesterov {
            // Dividing the gradient by the bias correction before multiplying by `1 − β` can overflow even on the
            // first step, where the two scalars cancel.
            let next_correction = bias_correction(&count.increment_count()?.convert_to(DataType::F32)?, self.beta)?;
            let weight = Div::div(&correction.fill_like(1.0 - self.beta)?, &correction)?;
            Some((next_correction, weight))
        } else {
            None
        };

        for (((output, stored_moment), path), parameter) in gradients
            .parameters_mut()
            .zip(state.first_moments.parameters_mut())
            .zip(paths)
            .zip(parameters.parameters())
        {
            let data_type = output.r#type().data_type();
            let statistic_type = statistic_type(data_type);
            let moment_type = stored_moment.r#type().data_type();
            let gradient = output.convert_to(statistic_type)?;
            let moment = update_moment(&gradient, &stored_moment.convert_to(statistic_type)?, self.beta)?;

            let corrected = if let Some((next_correction, weight)) = &nesterov {
                Add::add(
                    &Mul::mul(&gradient.fill_like(self.beta)?, &bias_corrected(&moment, next_correction)?)?,
                    &Mul::mul(&weight.convert_to(statistic_type)?, &gradient)?,
                )?
            } else {
                bias_corrected(&moment, &correction)?
            };

            let parameter_type = parameter.r#type();
            let rank = parameter_type.rank();
            let numbers =
                dimension_numbers(path, &parameter_type).ok_or_else(|| OptimizerError::InvalidConfiguration {
                    message: format!(
                        "`ScaleByMuon` requires dimension numbers for the rank-{rank} parameter at `{path}`",
                    ),
                })?;
            let (mut update, rows, columns) =
                self.orthogonalize(path, &corrected, &numbers, &state.newton_schulz_coefficients)?;
            if self.adaptive {
                let scale = Mul::mul(&corrected, &update)?.reduce(&update.all_axes(), ReductionKind::Sum)?;
                update = Mul::mul(&scale.broadcast_like(&update, &[])?, &update)?;
            }

            let scale = shape_scale(rows, columns);
            if scale != 1.0 {
                update = Mul::mul(&update.fill_like(scale)?, &update)?;
            }
            *output = update.convert_to(data_type)?;
            *stored_moment = moment.convert_to(moment_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = ScaleByMuonState {
            count,
            first_moments: S::from_parameters(structure, state.first_moments.into_parameters())?,
            newton_schulz_coefficients: state.newton_schulz_coefficients,
        };

        Ok((gradients, state))
    }

    /// Groups the axes of `value` according to `dimension_numbers` and orthogonalizes each matrix independently with
    /// the triples from [`ScaleByMuonState::newton_schulz_coefficients`]. Returns the result in the original axis order
    /// plus the row and column counts needed for shape scaling.
    fn orthogonalize<P: OptimizerValue>(
        &self,
        path: &ParameterPath,
        value: &P,
        dimension_numbers: &MuonDimensionNumbers,
        coefficients: &P,
    ) -> Result<(P, usize, usize), OptimizerError> {
        let shape = validate_static_dimensions(self, path, value)?;
        let (batch_axes, reduction_axes, output_axes) = dimension_numbers.resolve(&shape).map_err(|error| {
            OptimizerError::InvalidConfiguration { message: format!("invalid matrix axes at `{path}` because {error}") }
        })?;
        let rows = reduction_axes.iter().map(|axis| shape[*axis]).product::<usize>();
        let columns = output_axes.iter().map(|axis| shape[*axis]).product::<usize>();

        // Put the shorter dimension first so the square Gram matrix uses less memory. Restore the orientation and the
        // original axis order after the iterations.
        let batch = batch_axes.iter().map(|axis| shape[*axis]).product::<usize>();
        let permutation = batch_axes.iter().chain(&reduction_axes).chain(&output_axes).copied().collect::<Vec<_>>();
        let unflattened_shape = permutation.iter().map(|axis| shape[*axis]).collect::<Vec<_>>();
        let mut matrices = value.transpose(permutation.clone())?.reshape([batch, rows, columns])?;
        let transposed = rows > columns;
        if transposed {
            matrices = matrices.transpose([0, 2, 1])?;
        }

        let (mut matrices, mut first_gram, mut first_square) = self.precondition(&matrices, rows, columns)?;
        let coefficients = coefficients.convert_to(matrices.r#type().data_type())?;
        let constant = coefficients.r#type().rank() == 1;
        let triple = |iteration: usize| -> Result<[P; 3], OptimizerError> {
            let coefficient = |index: usize| -> Result<P, OptimizerError> {
                let element = if constant {
                    coefficients.slice(&[index], &[index + 1], &[1])?
                } else {
                    coefficients.slice(&[iteration, index], &[iteration + 1, index + 1], &[1, 1])?
                };
                Ok(element.reshape(Shape::scalar())?)
            };
            Ok([coefficient(0)?, coefficient(1)?, coefficient(2)?])
        };
        let shared = (constant && self.newton_schulz_steps > 0).then(|| triple(0)).transpose()?;

        for iteration in 0..self.newton_schulz_steps {
            let gram = match first_gram.take() {
                Some(gram) => gram,
                None => gram_matrices(&matrices)?,
            };
            let [a, b, c] = match &shared {
                Some(triple) => triple,
                None => &triple(iteration)?,
            };
            matrices = polynomial_iteration(&matrices, &gram, first_square.take(), [a, b, c])?;
        }

        if transposed {
            matrices = matrices.transpose([0, 2, 1])?;
        }

        let mut inverse_permutation = vec![0; permutation.len()];
        for (position, axis) in permutation.iter().enumerate() {
            inverse_permutation[*axis] = position;
        }

        Ok((matrices.reshape(unflattened_shape)?.transpose(inverse_permutation)?, rows, columns))
    }

    /// Normalizes each matrix before the Newton–Schulz steps. Returns the normalized matrices and any Gram matrix and
    /// square that the first polynomial iteration can reuse.
    fn precondition<P: OptimizerValue>(
        &self,
        matrices: &P,
        rows: usize,
        columns: usize,
    ) -> Result<(P, Option<P>, Option<P>), OptimizerError> {
        let minimum = smallest_normal(matrices.r#type().data_type());
        let mut first_gram = None;
        let mut first_square = None;
        let normalized = match self.preconditioning {
            MuonPreconditioning::Schatten { gram_iterations } => {
                // Scale before squaring to avoid overflow.
                let (scaled, scales) = rescale_matrices(matrices, self.epsilon)?;
                let gram = (gram_iterations > 0).then(|| gram_matrices(&scaled)).transpose()?;
                let (norms, square) = match &gram {
                    Some(gram) => schatten_norms(gram, gram_iterations)?,
                    None => (frobenius_norms(&scaled)?, None),
                };
                let reciprocals = self.normalization_reciprocals(norms, &scales, minimum)?;

                if self.newton_schulz_steps > 0
                    && let Some(gram) = gram
                {
                    // For a divisor `d`, the polynomial needs `G / d²` and its square. The second Gram iteration
                    // already computed `(G / s)²`.
                    let factor = Mul::mul(&reciprocals, &reciprocals)?;
                    first_gram = Some(Mul::mul(&gram, &factor.broadcast_like(&gram, &[0])?)?);
                    if let Some((square, divisor)) = square {
                        let ratio = Mul::mul(&divisor, &factor)?;
                        let factor = Mul::mul(&ratio, &ratio)?;
                        first_square = Some(Mul::mul(&square, &factor.broadcast_like(&square, &[0])?)?);
                    }
                }

                Mul::mul(&scaled, &reciprocals.broadcast_like(&scaled, &[0])?)?
            }
            MuonPreconditioning::Aol => {
                // Scaling the whole matrix can erase small rows when squaring. Scale each row independently and keep
                // its scale out of the derivative, as in `rescale_matrices`.
                let peaks = matrices.stop_gradient()?.abs()?.reduce_max(&[2])?;
                let bound = (2.0 * rows as f64 * columns as f64).max(1.0);
                let minimum_scale = minimum * bound;
                let scales = peaks.maximum(&peaks.fill_like(self.epsilon.max(minimum_scale))?)?;
                let scaled = Div::div(matrices, &scales.broadcast_like(matrices, &[0, 1])?)?;
                let gram = gram_matrices(&scaled)?;

                // For `X = D Y` and `G = Y Yᵀ`, the squared row divisors of `Y` are `Σⱼ |Gᵢⱼ| Dⱼ / Dᵢ`. Divide all
                // weights by twice the matrix size to keep the sum finite. The common factor cancels in the ratio.
                let weights = Div::div(&scales, &scales.fill_like(bound)?)?;
                let sums = matrix_products(&gram.abs()?, &weights)?;
                let norms = Div::div(&safe_sqrt(&sums)?, &weights.sqrt()?)?;
                let reciprocals = self.normalization_reciprocals(norms, &scales, minimum_scale)?;

                if self.newton_schulz_steps > 0 {
                    let scaled_gram = Mul::mul(&gram, &reciprocals.broadcast_like(&gram, &[0, 1])?)?;
                    first_gram = Some(Mul::mul(&scaled_gram, &reciprocals.broadcast_like(&gram, &[0, 2])?)?);
                }

                Mul::mul(&scaled, &reciprocals.broadcast_like(&scaled, &[0, 1])?)?
            }
            MuonPreconditioning::Spectral => {
                // The solver does not need scaled matrices, but their stabilized reciprocals remain finite even when
                // the matrices are tiny.
                let (scaled, scales) = rescale_matrices(matrices, self.epsilon)?;
                let norms = replicate_matrices(&scaled)?.matrix_norm(MatrixNormKind::Spectral)?;
                let reciprocals = self.normalization_reciprocals(norms, &scales, minimum)?;
                Mul::mul(&scaled, &reciprocals.broadcast_like(&scaled, &[0])?)?
            }
        };

        Ok((normalized, first_gram, first_square))
    }

    /// Returns `1 / (norm + ε / scale)` for each matrix or row. Each scale is the maximum of the largest absolute
    /// entry, `ε` and `minimum_scale`. Taking reciprocals before broadcasting lets reverse mode divide once per matrix
    /// or row instead of once per element.
    fn normalization_reciprocals<P: OptimizerValue>(
        &self,
        norms: P,
        scales: &P,
        minimum_scale: f64,
    ) -> Result<P, OptimizerError> {
        let data_type = scales.r#type().data_type();
        let minimum = smallest_normal(data_type);
        let mut denominators = norms;
        if self.epsilon > 0.0 {
            let epsilon = if self.epsilon < minimum {
                // Some backends flush subnormal stabilizers to zero. Divide a normal value by the scale first.
                let epsilon = if data_type == DataType::F32 { f64::from(self.epsilon as f32) } else { self.epsilon };
                let ratio = Div::div(&scales.fill_like(minimum)?, scales)?;
                Mul::mul(&ratio, &scales.fill_like(epsilon / minimum)?)?
            } else {
                Div::div(&scales.fill_like(self.epsilon)?, scales)?
            };
            denominators = Add::add(&denominators, &epsilon)?;
        }

        // When `ε ≥ minimum_scale`, either `ε / scale` is one or the norm is at least one because a scaled entry has
        // magnitude one. Only smaller stabilizers need a floor to keep products of two reciprocals finite.
        if self.epsilon < minimum_scale {
            denominators = denominators.maximum(&denominators.fill_like(minimum.sqrt())?)?;
        }

        Ok(Div::div(&denominators.fill_like(1.0)?, &denominators)?)
    }

    /// Builds the [`ScaleByMuonState::newton_schulz_coefficients`] array in `f32` in the same domain as `count`.
    fn coefficients<P: OptimizerValue>(&self, count: &P) -> Result<P, OptimizerError> {
        let scalar = count.convert_to(DataType::F32)?;
        let triples = match &self.newton_schulz_coefficients {
            NewtonSchulzCoefficients::Constant(triple) => from_ref(triple),
            NewtonSchulzCoefficients::PerStep(triples) => triples.as_slice(),
        };
        let elements = triples
            .iter()
            .flatten()
            .map(|coefficient| Ok(scalar.fill_like(*coefficient)?.reshape([1])?))
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        let vector = Concatenate::concatenate(&elements, 0)?;
        Ok(match &self.newton_schulz_coefficients {
            NewtonSchulzCoefficients::Constant(_) => vector,
            NewtonSchulzCoefficients::PerStep(triples) => vector.reshape([triples.len(), 3])?,
        })
    }
}

impl Default for ScaleByMuon {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Debug for ScaleByMuon {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FormattingResult {
        // A closure has no printable representation. Report whether a selector overrides the rank-2 default.
        formatter
            .debug_struct("ScaleByMuon")
            .field("newton_schulz_coefficients", &self.newton_schulz_coefficients)
            .field("newton_schulz_steps", &self.newton_schulz_steps)
            .field("beta", &self.beta)
            .field("epsilon", &self.epsilon)
            .field("first_moment_data_type", &self.first_moment_data_type)
            .field("nesterov", &self.nesterov)
            .field("adaptive", &self.adaptive)
            .field("preconditioning", &self.preconditioning)
            .field("dimension_numbers", &self.dimension_numbers.is_some())
            .finish()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByMuon {
    type State<S: Parameterized<P>> = ScaleByMuonState<P, S>;

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        self.initialize_matrices(parameters, |path, parameter_type| self.matrix_dimension_numbers(path, parameter_type))
    }

    #[inline]
    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;
        let paths = validate_parameters(&gradients, parameters)?;
        self.update_matrices(
            parameters,
            gradients,
            state,
            &paths,
            |path, parameter_type| self.matrix_dimension_numbers(path, parameter_type),
            |_, _| 1.0,
        )
    }
}

/// Carries the unconditioned momentum of [`ScaleByDimuon`] in the same structure `S` as the parameters. The
/// direction depends on the previous momentum and the current gradient, so this transformation needs no step count.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Parameterized)]
pub struct ScaleByDimuonState<P: Parameter, S: Parameterized<P>> {
    /// Exponential moving averages of the gradients, initialized to zero.
    first_moments: S,

    /// Associates the state with its parameter type without storing it.
    parameter: PhantomData<fn() -> P>,
}

impl<P: Parameter, S: Parameterized<P>> ScaleByDimuonState<P, S> {
    /// Returns the momentum used to compute row and column energies on the next update.
    #[inline]
    pub fn first_moments(&self) -> &S {
        &self.first_moments
    }
}

/// Computes a direction for each low-rank adaptation (LoRA) factor by conditioning and orthogonalizing its momentum.
/// [`Dimuon`](crate::Dimuon) optionally clips gradients before this transformation and applies the negative learning
/// rate afterward.
///
/// The official Thinking Machines formulation is unpublished. Ryft implements the unofficial
/// [anpaure/dimuon](https://github.com/anpaure/dimuon) reconstruction, which may differ from the optimizer served by
/// Tinker.
///
/// # Shapes and State
///
/// A parameter of shape `[k₁, …, kₗ, m, n]` contains `k₁ · … · kₗ` matrices of shape `m × n`. For example, the
/// shape `[experts, m, n]` gives one matrix per expert. Each matrix has its own conditioners, polar iterations and
/// normalization. Shapes must be static. Initialization and updates reject scalars and vectors. Route them elsewhere
/// with [`Partition`](crate::Partition) or exclude them with [`Masked`](crate::Masked).
///
/// [`ScaleByDimuonState`] stores the momentum for each parameter in `f64` for `f64` parameters and `f32` otherwise.
/// Each step computes in `f64` for `f64` gradients and `f32` otherwise. The returned direction has the gradient's data
/// type and the next momentum keeps its storage type. The reconstruction uses `bf16` momentum and `f16` polar
/// iterations.
///
/// # Computing the Direction
///
/// For a matrix `W` with gradient `gₜ`, use the previous momentum `Mₜ₋₁` to compute the row energies `eʳ` and column
/// energies `eᶜ`. Their diagonal conditioners `L` and `R` act on the new momentum `Mₜ` and again on its approximate
/// polar factor `Pₜ`. The transformation returns `uₜ` before applying a learning rate or sign.
///
/// ```text
/// eʳᵢ = Σⱼ (Mₜ₋₁)ᵢⱼ²
/// eᶜⱼ = Σᵢ (Mₜ₋₁)ᵢⱼ²
/// L   = diag((eʳ / max eʳ + δ)^(−1/4))
/// R   = diag((eᶜ / max eᶜ + δ)^(−1/4))
/// Mₜ  = β₁ · Mₜ₋₁ + (1 − β₁) · gₜ
/// Pₜ  = polar(L · Mₜ · R)
/// Dₜ  = L · Pₜ · R
/// uₜ  = √r · (r / 32)^p · Dₜ / ‖Dₜ‖
/// ```
///
/// The momentum starts at `M₀ = 0`. Both conditioners are the identity on the first step. Whenever all energies on one
/// side vanish, that side uses the identity again. Relative damping `δ` keeps a single row or column with zero energy
/// finite when others have positive energy. Setting `δ = 0` in that case makes its conditioner infinite and can produce
/// NaNs, as in the reconstruction.
///
/// Here `‖·‖` is the Frobenius norm and `r = min(m, n)` is the smaller matrix dimension. A zero conditioned matrix
/// `L · Mₜ · R` produces a zero update. Every non-zero direction is normalized to have norm `√r · (r / 32)^p`. The
/// factor `(r / 32)^p` scales the norm relative to the reference rank 32. Pass [`None`] to
/// [`Self::with_rank_scaling_exponent`] to keep only `√r`.
///
/// The defaults are momentum decay `β₁ = 0.9`, damping `δ = 1e-4` and exponent `p = 0.175`. Use [`Self::with_beta_1`]
/// and [`Self::with_damping`] to adjust the first two. There is no second moment, bias correction or weight decay.
///
/// # Approximating the Polar Factor
///
/// For `X = L · Mₜ · R`, `polar` runs five Polar Express iterations to move the singular values toward one. Tall
/// matrices are transposed first to keep the Gram matrix small and transposed back at the end. Each iteration uses one
/// coefficient triple `(a, b, c)` from the reconstruction, rescaled to `(a / 1.01, b / 1.01³, c / 1.01⁵)`. The initial
/// matrix is `X₀ = X / (1.01 · ‖X‖)`. For each rescaled triple, compute `Gₖ = Xₖ₋₁ · Xₖ₋₁ᵀ` and
/// `Xₖ = a · Xₖ₋₁ + (b · Gₖ + c · Gₖ²) · Xₖ₋₁`. Products between matrices are matrix products. Other operations are
/// elementwise.
///
/// # References
///
///   - Thinking Machines.
///     [Tinker Documentation: Optimizers](https://tinker-docs.thinkingmachines.ai/tinker/optimizers/), which lists the
///     hyperparameters of Dimuon but not its formulation.
///   - anpaure. [Dimuon Reverse Engineered](https://github.com/anpaure/dimuon), the reconstruction implemented here.
///   - catid. [Reproduction of the Dimuon optimizer](https://github.com/catid/dimuon).
///   - Jordan et al. (2024).
///     [Muon: An Optimizer for Hidden Layers in Neural Networks](https://kellerjordan.github.io/posts/muon/).
///   - Amsel, Persson, Musco, and Gower (2025).
///     [The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm](https://arxiv.org/abs/2505.16932).
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByDimuon {
    /// Fraction `β₁` of the previous momentum retained at each step.
    beta_1: f64,

    /// Damping `δ` added after normalizing the row and column energies.
    damping: f64,

    /// Exponent `p` relative to rank 32, or [`None`] to omit the factor `(r / 32)^p`.
    rank_scaling_exponent: Option<f64>,
}

impl ScaleByDimuon {
    /// Creates a [`ScaleByDimuon`] transformation with momentum decay `0.9`, relative damping `1e-4` and rank scaling
    /// exponent `0.175`.
    #[inline]
    pub fn new() -> Self {
        Self { beta_1: 0.9, damping: 1e-4, rank_scaling_exponent: Some(0.175) }
    }

    /// Sets the momentum decay `β₁`. With `beta_1 = 0`, the current gradient replaces the momentum, but the previous
    /// momentum still determines the conditioners.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta_1` is not in `[0, 1)`.
    #[inline]
    pub fn with_beta_1(mut self, beta_1: f64) -> Result<Self, OptimizerError> {
        validate_decay_rate("beta_1", beta_1)?;
        self.beta_1 = beta_1;
        Ok(self)
    }

    /// Adds `damping` to each relative row and column energy before taking the inverse fourth root. Zero damping can
    /// produce NaNs when only some rows or columns have zero energy.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `damping` is negative or not finite.
    #[inline]
    pub fn with_damping(mut self, damping: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("damping", damping)?;
        self.damping = damping;
        Ok(self)
    }

    /// Sets `p` in the factor `(r / 32)^p`, where `r` is the smaller matrix dimension. Pass [`None`] to leave each
    /// non-zero direction with Frobenius norm `√r`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `exponent` is not finite.
    #[inline]
    pub fn with_rank_scaling_exponent(mut self, exponent: Option<f64>) -> Result<Self, OptimizerError> {
        if let Some(exponent) = exponent {
            validate_finite("rank_scaling_exponent", exponent)?;
        }
        self.rank_scaling_exponent = exponent;
        Ok(self)
    }

    /// Returns the fraction `β₁` of the previous momentum retained at each step.
    #[inline]
    pub fn beta_1(&self) -> f64 {
        self.beta_1
    }

    /// Returns the relative damping `δ` of row and column energies.
    #[inline]
    pub fn damping(&self) -> f64 {
        self.damping
    }

    /// Returns the exponent `p` of `(r / 32)^p`, or [`None`] if the direction uses only the `√r` factor.
    #[inline]
    pub fn rank_scaling_exponent(&self) -> Option<f64> {
        self.rank_scaling_exponent
    }

    /// Checks the first moments against the validated paths and conditions each matrix update.
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        mut gradients: S,
        mut state: ScaleByDimuonState<P, S>,
        paths: &[ParameterPath],
    ) -> Result<(S, ScaleByDimuonState<P, S>), OptimizerError> {
        validate_statistics("first_moments", paths, &state.first_moments, parameters)?;

        for ((output, stored_moment), path) in
            gradients.parameters_mut().zip(state.first_moments.parameters_mut()).zip(paths)
        {
            let data_type = output.r#type().data_type();
            let statistic_type = statistic_type(data_type);
            let moment_type = stored_moment.r#type().data_type();

            // A gradient can have a different data type from its parameter. Compute in the gradient's statistic data
            // type, then restore both the gradient's update type and the state's momentum type.
            let (update, moment) = self.update_parameter(
                path,
                &output.convert_to(statistic_type)?,
                &stored_moment.convert_to(statistic_type)?,
            )?;
            *output = update.convert_to(data_type)?;
            *stored_moment = moment.convert_to(moment_type)?;
        }

        let structure = gradients.parameter_structure();
        let state = ScaleByDimuonState {
            first_moments: S::from_parameters(structure, state.first_moments.into_parameters())?,
            parameter: PhantomData,
        };

        Ok((gradients, state))
    }

    /// Returns the normalized direction and the unconditioned next momentum for the parameter at `path`. Both
    /// `gradient` and the previous `momentum` must use the gradient's statistic data type.
    fn update_parameter<P: OptimizerValue>(
        &self,
        path: &ParameterPath,
        gradient: &P,
        momentum: &P,
    ) -> Result<(P, P), OptimizerError> {
        let shape = validate_static_dimensions(self, path, gradient)?;
        let (batch, rows, columns) = matrix_extents(path, &shape)?;
        let next_momentum = update_moment(gradient, momentum, self.beta_1)?;

        // Rescale each matrix before squaring to avoid underflow and overflow. Positive rescaling preserves the
        // relative energies of the previous momentum and the polar factor of the new one. Keep the original scale in
        // the state.
        let (previous, _) = rescale_matrices(&momentum.reshape([batch, rows, columns])?, 0.0)?;
        let (matrices, _) = rescale_matrices(&next_momentum.reshape([batch, rows, columns])?, 0.0)?;
        let squared = Mul::mul(&previous, &previous)?;
        let left = self.conditioner(&squared.reduce(&[2], ReductionKind::Sum)?)?.broadcast_like(&matrices, &[0, 1])?;
        let right = self.conditioner(&squared.reduce(&[1], ReductionKind::Sum)?)?.broadcast_like(&matrices, &[0, 2])?;
        let conditioned = Mul::mul(&Mul::mul(&left, &matrices)?, &right)?;
        let direction = Mul::mul(&Mul::mul(&left, &polar(&conditioned, rows > columns)?)?, &right)?;

        let norms = frobenius_norms(&direction)?;
        let norms = norms.maximum(&norms.fill_like(smallest_normal(norms.r#type().data_type()))?)?;
        let rank = rows.min(columns) as f64;
        let scale = rank.sqrt() * self.rank_scaling_exponent.map_or(1.0, |exponent| (rank / 32.0).powf(exponent));
        let update =
            Mul::mul(&direction.fill_like(scale)?, &Div::div(&direction, &norms.broadcast_like(&direction, &[0])?)?)?;

        Ok((update.reshape(shape)?, next_momentum))
    }

    /// Returns one diagonal per matrix for row or column energies of shape `[batch, extent]`. Each entry equals
    /// `(e / max e + δ)^(−1/4)`. If all energies of a matrix vanish, return ones for that matrix.
    fn conditioner<P: OptimizerValue>(&self, energies: &P) -> Result<P, OptimizerError> {
        let peaks = energies.reduce(&[1], ReductionKind::Max)?;
        let denominators = peaks.maximum(&peaks.fill_like(smallest_normal(peaks.r#type().data_type()))?)?;
        let damped = Add::add(
            &Div::div(energies, &denominators.broadcast_like(energies, &[0])?)?,
            &energies.fill_like(self.damping)?,
        )?;
        let conditioners = damped.sqrt()?.rsqrt()?;
        let live = peaks.compare(&peaks.fill_like(0f64)?, ComparisonDirection::GreaterThan)?;
        Ok(live.broadcast_like(energies, &[0])?.select(&conditioners, &energies.fill_like(1f64)?)?)
    }
}

impl Default for ScaleByDimuon {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByDimuon {
    type State<S: Parameterized<P>> = ScaleByDimuonState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        for (path, parameter) in parameters.named_parameters() {
            matrix_extents(&path, &validate_static_dimensions(self, &path, parameter)?)?;
        }
        Ok(ScaleByDimuonState { first_moments: filled_statistics(parameters, 0.0, None)?, parameter: PhantomData })
    }

    #[inline]
    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;
        let paths = validate_parameters(&gradients, parameters)?;
        self.apply_to_validated(parameters, gradients, state, &paths)
    }
}

/// Divides each matrix by its largest absolute entry, with a lower bound of `minimum` and at least the smallest
/// positive normal value. Returns the scaled matrices and divisors so the stabilizers can use the same units. The
/// divisors do not contribute to gradients.
fn rescale_matrices<P: OptimizerValue>(matrices: &P, minimum: f64) -> Result<(P, P), OptimizerError> {
    let peaks = matrices.stop_gradient()?.abs()?.reduce_max(&[1, 2])?;
    let minimum = minimum.max(smallest_normal(peaks.r#type().data_type()));
    let scales = peaks.maximum(&peaks.fill_like(minimum)?)?;
    Ok((Div::div(matrices, &scales.broadcast_like(matrices, &[0])?)?, scales))
}

/// Returns `f64::MIN_POSITIVE` for `f64` and `f32::MIN_POSITIVE` otherwise. This positive lower bound for norms and
/// energies protects zero matrices from division by zero.
fn smallest_normal(data_type: DataType) -> f64 {
    if data_type == DataType::F64 { f64::MIN_POSITIVE } else { f32::MIN_POSITIVE as f64 }
}

/// Returns a rank-1 array with one Frobenius norm per matrix in `[batch, rows, columns]`. Each norm is the square root
/// of the sum of squares over the last two dimensions.
fn frobenius_norms<P: OptimizerValue>(matrices: &P) -> Result<P, OptimizerError> {
    safe_sqrt(&Mul::mul(matrices, matrices)?.reduce(&[1, 2], ReductionKind::Sum)?)
}

/// Computes `X · Xᵀ` for each matrix `X` in `[batch, rows, columns]`, producing `[batch, rows, rows]`.
fn gram_matrices<P: Typed<Type = ArrayType> + Dot>(matrices: &P) -> Result<P, OptimizerError> {
    let dimensions = DotDimensionNumbers::new(vec![2], vec![2], vec![0], vec![0]);
    if let Some(sharding) = matrices.r#type().sharding()
        && sharding.dimensions()[1..]
            .iter()
            .any(|dimension| matches!(dimension, ShardingDimension::Sharded(_)))
    {
        // A sharded row axis would appear twice in the Gram matrix and a sharded contracting axis requires an
        // explicit choice of reduction. Replicate the small Gram matrix and retain the batch placement.
        let output = replicated_matrix_sharding(sharding)?;
        return Ok(matrices.dot_with_output_sharding(matrices, &dimensions, &output)?);
    }
    Ok(matrices.dot(matrices, &dimensions)?)
}

/// Replicates the rows and columns of each matrix in `[batch, rows, columns]` across devices, as decompositions need,
/// and retains the batch placement.
fn replicate_matrices<P: OptimizerValue>(matrices: &P) -> Result<P, OptimizerError> {
    match matrices.r#type().sharding() {
        Some(sharding)
            if sharding.dimensions()[1..].iter().any(|dimension| *dimension != ShardingDimension::Replicated) =>
        {
            Ok(matrices.reshard(&replicated_matrix_sharding(sharding)?)?)
        }
        _ => Ok(matrices.clone()),
    }
}

/// Returns `sharding` with every dimension after the batch dimension replicated.
fn replicated_matrix_sharding(sharding: &Sharding) -> Result<Sharding, OptimizerError> {
    let mut placement = sharding.dimensions().to_vec();
    placement[1..].fill(ShardingDimension::Replicated);
    Ok(sharding.with_dimensions(placement).map_err(TypeError::from).map_err(ProgramError::from)?)
}

/// Computes the Schatten norms starting from the first Gram matrix. When the second iteration computes `(G / s)²`,
/// returns that square and its scale `s` for reuse in the Newton–Schulz polynomial.
fn schatten_norms<P: OptimizerValue>(gram: &P, gram_iterations: usize) -> Result<(P, Option<(P, P)>), OptimizerError> {
    // The first Gram iteration produced `G = X Xᵀ`. Rescale before each further squaring to avoid overflow.
    let mut power = gram.clone();
    let mut scales = Vec::new();
    let mut first_square = None;
    for iteration in 1..gram_iterations {
        let (normalized, scale) = rescale_matrices(&power, 0.0)?;
        power = matrix_products(&normalized, &normalized)?;
        if iteration == 1 {
            first_square = Some((power.clone(), scale.clone()));
        }
        scales.push(scale);
    }

    // Each square doubles the norm order. Undo the scales in reverse, then take one final root for `G = X Xᵀ`.
    let mut norm = frobenius_norms(&power)?;
    for scale in scales.iter().rev() {
        norm = Mul::mul(scale, &safe_sqrt(&norm)?)?;
    }
    Ok((safe_sqrt(&norm)?, first_square))
}

/// Computes `a · X + (b · G + c · G · G) · X` for each matrix `X` in the batch. Supply `gram` from [`gram_matrices`],
/// rescaled together with `X` if needed, its square if already available and three rank-0 coefficients `[a, b, c]` of
/// the same data type. Products between matrices are batched matrix products. Other operations are elementwise.
///
/// On a singular direction with value `σ`, this polynomial gives `a · σ + b · σ³ + c · σ⁵`. Both the Newton–Schulz
/// iterations of [`ScaleByMuon`] and the Polar Express iterations of [`ScaleByDimuon`] use this recurrence to
/// approximate the orthogonal factor.
fn polynomial_iteration<P: OptimizerValue>(
    matrices: &P,
    gram: &P,
    gram_square: Option<P>,
    coefficients: [&P; 3],
) -> Result<P, OptimizerError> {
    let [a, b, c] = coefficients;
    let linear = Mul::mul(&b.broadcast_like(gram, &[])?, gram)?;
    let c = c.broadcast_like(gram, &[])?;
    let gram_square = match gram_square {
        Some(square) => square,
        None => matrix_products(gram, gram)?,
    };
    let polynomial = Add::add(&linear, &Mul::mul(&c, &gram_square)?)?;
    Ok(Add::add(&Mul::mul(&a.broadcast_like(matrices, &[])?, matrices)?, &matrix_products(&polynomial, matrices)?)?)
}

/// Multiplies each matrix in `left` by the corresponding vector or matrix in `right`. The left operand has shape
/// `[batch, rows, inner]` and the right has shape `[batch, inner]` or `[batch, inner, columns]`. The result has shape
/// `[batch, rows]` or `[batch, rows, columns]`, respectively.
fn matrix_products<P: Dot>(left: &P, right: &P) -> Result<P, OptimizerError> {
    Ok(left.dot(right, &DotDimensionNumbers::new(vec![2], vec![1], vec![0], vec![0]))?)
}

/// Returns the batch size, row count and column count for the parameter at `path`. The last two dimensions of `shape`
/// define each matrix. Multiplying the leading extents gives the batch size, which is one for a matrix.
fn matrix_extents(path: &ParameterPath, shape: &[usize]) -> Result<(usize, usize, usize), OptimizerError> {
    let rank = shape.len();
    if rank < 2 {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!(
                "`ScaleByDimuon` requires parameters of rank at least 2 but got rank {rank} at `{path}`. Route this \
                 parameter to another optimizer with `Partition` or `Masked`",
            ),
        });
    }
    Ok((shape[..rank - 2].iter().product(), shape[rank - 2], shape[rank - 1]))
}

/// Raw coefficient triples `(a, b, c)` from the reconstruction. [`polar`] rescales each triple to
/// `(a / 1.01, b / 1.01³, c / 1.01⁵)` to keep all five Polar Express iterations stable for singular values up to
/// `1.01`.
const POLAR_EXPRESS_COEFFICIENTS: [[f64; 3]; 5] = [
    [8.28721201814563, -23.595886519098837, 17.300387312530933],
    [4.107059111542203, -2.9478499167379106, 0.5448431082926601],
    [3.9486908534822946, -2.908902115962949, 0.5518191394370137],
    [3.3184196573706015, -2.488488024314874, 0.51004894012372],
    [2.300652019954817, -1.6689039845747493, 0.4188073119525673],
];

/// Approximates the polar factor of each matrix in `[batch, rows, columns]` with five Polar Express iterations. Set
/// `transposed` for tall matrices to run the iterations on their transposes and restore the original orientation
/// afterward. Zero matrices give zero factors.
fn polar<P: OptimizerValue>(matrices: &P, transposed: bool) -> Result<P, OptimizerError> {
    let mut matrices = if transposed { matrices.transpose([0, 2, 1])? } else { matrices.clone() };
    let data_type = matrices.r#type().data_type();
    let norms = frobenius_norms(&matrices)?;
    let denominators =
        Mul::mul(&norms.fill_like(1.01)?, &norms)?.maximum(&norms.fill_like(smallest_normal(data_type))?)?;
    matrices = Div::div(&matrices, &denominators.broadcast_like(&matrices, &[0])?)?;
    let scalar = matrices.zero_count_like()?.convert_to(data_type)?;
    for [a, b, c] in POLAR_EXPRESS_COEFFICIENTS {
        let coefficients = [
            scalar.fill_like(a / 1.01)?,
            scalar.fill_like(b / 1.01f64.powi(3))?,
            scalar.fill_like(c / 1.01f64.powi(5))?,
        ];
        let gram = gram_matrices(&matrices)?;
        matrices =
            polynomial_iteration(&matrices, &gram, None, [&coefficients[0], &coefficients[1], &coefficients[2]])?;
    }

    if transposed {
        matrices = matrices.transpose([0, 2, 1])?;
    }

    Ok(matrices)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::BTreeMap;
    use std::fmt::Display;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array, ArrayOperation, BatchAxis, Operation, Reduce, SINGULAR_VALUE_DECOMPOSITION_OPERATION_NAME, Shape,
        TracingContext, batch, differentiate_at,
    };

    use crate::tests::assert_parity_with_tolerance;
    use crate::transformations::tests::{dynamic_matrix, sharded_matrix};

    use super::*;

    /// Evaluates `σ = a · σ + b · σ³ + c · σ⁵` in `f64`, starting at `value` and using each coefficient triple once.
    /// The tests can predict the result for a diagonal matrix without reusing the matrix implementation.
    pub(crate) fn iterate(value: f64, coefficients: &[[f64; 3]]) -> f64 {
        coefficients
            .iter()
            .fold(value, |value, [a, b, c]| a * value + b * value.powi(3) + c * value.powi(5))
    }

    /// Returns the standard coefficients repeated for five steps.
    pub(crate) fn standard() -> Vec<[f64; 3]> {
        vec![[3.4445, -4.7750, 2.0315]; 5]
    }

    /// Asserts that the `f32` elements of `actual` are within `1e-4` of `expected`.
    pub(crate) fn assert_close(actual: &Array, expected: &[f64]) {
        let actual = actual.elements::<f32>().unwrap();
        assert_eq!(actual.len(), expected.len());
        assert!(
            actual.iter().zip(expected).all(|(actual, expected)| (*actual as f64 - expected).abs() < 1e-4),
            "{actual:?} != {expected:?}",
        );
    }

    /// Relative tolerance for `f32` updates against the `float64` NumPy reference. [`assert_reference`] scales it by
    /// the Frobenius norm of each expected update. The five polar iterations amplify small singular values by about
    /// `8`, `4`, `4`, `3` and `2` in turn, so `f32` rounding errors near `6e-8` can grow to about `1e-4` of the norm.
    pub(crate) const REFERENCE_TOLERANCE: f64 = 2e-4;

    /// Builds a reference array from `elements` in `data_type`. The `index` selects a `3 × 4` matrix (`0`), a `4 × 3`
    /// matrix (`1`) or two `2 × 3` matrices with shape `[2, 2, 3]` (`2`).
    pub(crate) fn reference_array(index: usize, data_type: DataType, elements: &[f32]) -> Array {
        let shape = match index {
            0 => Shape::from([3, 4]),
            1 => Shape::from([4, 3]),
            _ => Shape::from([2, 2, 3]),
        };
        let r#type = ArrayType::new(data_type, shape);
        if data_type == DataType::F64 {
            Array::from_elements(r#type, &elements.iter().map(|element| *element as f64).collect::<Vec<_>>()).unwrap()
        } else {
            Array::from_elements(r#type, elements).unwrap()
        }
    }

    /// Returns the gradients for the Dimuon reference trajectories. At zero-based step `t`, element `i` of gradient `k`
    /// equals `f32(sₜ · sin(0.7 · i + 1.3 · t + 0.5 · k + 0.1))` with `s = [1.0, 0.8, 0.05, 1.5]`. Round before
    /// conversion to `data_type` so both precisions see the same inputs.
    fn reference_gradients(step: usize, data_type: DataType) -> Vec<Array> {
        let scale = [1.0, 0.8, 0.05, 1.5][step];
        (0..3)
            .map(|parameter_index| {
                let elements = (0..12)
                    .map(|index| {
                        let angle = 0.7 * index as f64 + 1.3 * step as f64 + 0.5 * parameter_index as f64 + 0.1;
                        (scale * angle.sin()) as f32
                    })
                    .collect::<Vec<_>>();
                reference_array(parameter_index, data_type, &elements)
            })
            .collect()
    }

    /// Runs `optimizer` for four reference steps in `data_type`. The state advances while the parameters stay zero.
    /// Returns each step's updates in parameter order, rounded to `f32`.
    pub(crate) fn reference_updates<O: Optimizer<Array>>(optimizer: &O, data_type: DataType) -> Vec<Vec<Vec<f32>>> {
        let parameters = (0..3).map(|index| reference_array(index, data_type, &[0.0; 12])).collect::<Vec<_>>();
        let mut state = optimizer.initialize(&parameters).unwrap();
        let mut updates = Vec::new();
        for step in 0..4 {
            let gradients = reference_gradients(step, data_type);
            let (step_updates, next_state) = optimizer.update(&parameters, gradients, state).unwrap();
            updates.push(
                step_updates
                    .iter()
                    .map(|update| match data_type {
                        DataType::F64 => {
                            update.elements::<f64>().unwrap().iter().map(|element| *element as f32).collect()
                        }
                        _ => update.elements::<f32>().unwrap(),
                    })
                    .collect(),
            );
            state = next_state;
        }
        updates
    }

    /// Checks each update element against the reference within `tolerance` times the Frobenius norm of the
    /// corresponding expected update. The polar iterations amplify rounding errors most strongly for small singular
    /// values, so even a near-zero element can have error proportional to the norm of the whole update.
    #[track_caller]
    fn assert_reference(actual: &[Vec<Vec<f32>>], expected: &[[[f32; 12]; 3]; 4], tolerance: f64) {
        assert_eq!(actual.len(), expected.len());
        for (step, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(actual.len(), expected.len(), "wrong update count at step {step}");
            for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                assert_reference_update(actual, expected, tolerance, format_args!("update {index} at step {step}"));
            }
        }
    }

    /// Checks every element within `tolerance` times the expected update's Frobenius norm.
    #[track_caller]
    pub(crate) fn assert_reference_update(actual: &[f32], expected: &[f32], tolerance: f64, context: impl Display) {
        assert_eq!(actual.len(), expected.len(), "wrong element count in {context}");
        let bound = tolerance * matrix_norms(expected, 1)[0];
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(&value, &reference)| (value as f64 - reference as f64).abs() <= bound),
            "{context} has actual {actual:?}, differing from expected {expected:?} by more than {bound}",
        );
    }

    /// Splits `elements` into `matrices` consecutive matrices of equal size and computes their Frobenius norms in `f64`
    /// from the `f32` entries.
    pub(crate) fn matrix_norms(elements: &[f32], matrices: usize) -> Vec<f64> {
        elements
            .chunks(elements.len() / matrices)
            .map(|matrix| matrix.iter().map(|element| (*element as f64).powi(2)).sum::<f64>().sqrt())
            .collect()
    }

    /// Applies `σ = a · σ + b · σ³ + c · σ⁵` to `value` in `f64` using the five rescaled Polar Express triples. This
    /// gives an independent prediction for each singular direction.
    fn polar_express(value: f64) -> f64 {
        POLAR_EXPRESS_COEFFICIENTS.iter().fold(value, |value, [a, b, c]| {
            a / 1.01 * value + b / 1.01f64.powi(3) * value.powi(3) + c / 1.01f64.powi(5) * value.powi(5)
        })
    }

    #[test]
    fn test_muon_dimension_numbers_new() {
        let numbers = MuonDimensionNumbers::new(vec![-2], vec![-1]);
        assert_eq!((numbers.reduction_axes(), numbers.output_axes()), (&[-2isize][..], &[-1isize][..]));
        assert_eq!(MuonDimensionNumbers::default(), MuonDimensionNumbers::new(vec![0], vec![1]));
    }

    #[test]
    fn test_muon_dimension_numbers_resolve() {
        let numbers = MuonDimensionNumbers::new(vec![-2], vec![-1]);
        assert_eq!(numbers.resolve(&[4, 2, 3]), Ok((vec![0], vec![1], vec![2])));

        assert!(matches!(
            MuonDimensionNumbers::new(vec![0], vec![-2]).resolve(&[2, 3]),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "the reduction axes [0] and the output axes [0] of `ScaleByMuon` must be disjoint",
        ));
        assert!(matches!(
            MuonDimensionNumbers::default().resolve(&[2]),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`ScaleByMuon` requires parameters of rank at least 2 but got rank 1",
        ));
    }

    #[test]
    fn test_muon_dimension_numbers_resolve_invalid_axes() {
        assert!(matches!(
            MuonDimensionNumbers::new(vec![2], vec![1]).resolve(&[2, 3]),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "invalid reduction axes for `ScaleByMuon` because axis 2 is out of bounds for rank 2",
        ));
        assert!(matches!(
            MuonDimensionNumbers::new(vec![0], vec![-4]).resolve(&[2, 3]),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "invalid output axes for `ScaleByMuon` because axis -4 is out of bounds for rank 2",
        ));
        assert!(matches!(
            MuonDimensionNumbers::new(vec![0, -2], vec![1]).resolve(&[2, 3]),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "invalid reduction axes for `ScaleByMuon` because axes contain duplicate axis 0",
        ));
    }

    #[test]
    fn test_scale_by_muon_new() {
        let muon = ScaleByMuon::new();
        assert_eq!(muon.newton_schulz_coefficients(), &NewtonSchulzCoefficients::standard());
        assert_eq!(muon.newton_schulz_steps(), 5);
        assert_eq!((muon.beta(), muon.epsilon()), (0.95, 1e-8));
        assert_eq!(muon.first_moment_data_type(), None);
        assert!(muon.nesterov());
        assert!(!muon.adaptive());
        assert_eq!(muon.preconditioning(), MuonPreconditioning::Schatten { gram_iterations: 0 });
    }

    #[test]
    fn test_scale_by_muon_with_newton_schulz_coefficients() {
        let muon = ScaleByMuon::new().with_newton_schulz_coefficients(NewtonSchulzCoefficients::dion(), 10).unwrap();
        assert_eq!(muon.newton_schulz_coefficients(), &NewtonSchulzCoefficients::dion());
        assert_eq!(muon.newton_schulz_steps(), 5);

        assert!(matches!(
            ScaleByMuon::new().with_newton_schulz_coefficients(NewtonSchulzCoefficients::dion(), 4),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected between 1 and 4 triples of Newton–Schulz coefficients but got 5",
        ));
        assert!(matches!(
            ScaleByMuon::new()
                .with_newton_schulz_coefficients(NewtonSchulzCoefficients::Constant([f64::MAX, 0.0, 0.0]), 5),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "the Newton–Schulz coefficients must be finite in `f32`",
        ));

        assert!(matches!(
            ScaleByMuon::new().with_newton_schulz_coefficients(NewtonSchulzCoefficients::PerStep(Vec::new()), 5),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected between 1 and 5 triples of Newton–Schulz coefficients but got 0",
        ));
        assert!(matches!(
            ScaleByMuon::new()
                .with_newton_schulz_coefficients(NewtonSchulzCoefficients::PerStep(vec![[f64::NAN; 3]]), 5),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "the Newton–Schulz coefficients must be finite in `f32`",
        ));

        // The five Dion triples run once each, even with a larger step limit.
        let parameters = vec![Array::matrix(2, 2, vec![0.0f32; 4]).unwrap()];
        let state = muon.initialize(&parameters).unwrap();
        assert_eq!(state.newton_schulz_coefficients().r#type().shape(), &Shape::from([5, 3]));
        let gradients = vec![Array::matrix(2, 2, vec![3.0f32, 0.0, 0.0, 4.0]).unwrap()];
        let (updates, _) = muon.update(&parameters, gradients, state).unwrap();
        let dion = [
            [4.0848, -6.8946, 2.9270],
            [3.9505, -6.3029, 2.6377],
            [3.7418, -5.5913, 2.3037],
            [2.8769, -3.1427, 1.2046],
            [2.8366, -3.0525, 1.2012],
        ];
        assert_close(&updates[0], &[iterate(0.6, &dion), 0.0, 0.0, iterate(0.8, &dion)]);
    }

    #[test]
    fn test_scale_by_muon_with_beta() {
        assert_eq!(ScaleByMuon::new().with_beta(0.9).unwrap().beta(), 0.9);
        assert!(matches!(
            ScaleByMuon::new().with_beta(1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`beta` must be in `[0, 1)` but got `1`",
        ));
    }

    #[test]
    fn test_scale_by_muon_with_epsilon() {
        assert_eq!(ScaleByMuon::new().with_epsilon(1e-6).unwrap().epsilon(), 1e-6);
        assert!(matches!(
            ScaleByMuon::new().with_epsilon(-1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`epsilon` must be finite and non-negative but got `-1`",
        ));
    }

    #[test]
    fn test_scale_by_muon_with_first_moment_data_type() {
        let muon = ScaleByMuon::new().with_first_moment_data_type(DataType::BF16).unwrap();
        assert_eq!(muon.first_moment_data_type(), Some(DataType::BF16));
        let state = muon.initialize(&Array::matrix(1, 2, vec![1.0f32, 2.0]).unwrap()).unwrap();
        assert_eq!(state.first_moments().r#type().data_type(), DataType::BF16);
        assert!(matches!(
            ScaleByMuon::new().with_first_moment_data_type(DataType::I32),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`first_moment_data_type` must be a signed floating-point data type but got `i32`",
        ));
    }

    #[test]
    fn test_scale_by_muon_with_nesterov() {
        assert!(!ScaleByMuon::new().with_nesterov(false).nesterov());
    }

    #[test]
    fn test_scale_by_muon_with_adaptive() {
        assert!(ScaleByMuon::new().with_adaptive(true).adaptive());
    }

    #[test]
    fn test_scale_by_muon_with_preconditioning() {
        let muon = ScaleByMuon::new().with_preconditioning(MuonPreconditioning::Aol);
        assert_eq!(muon.preconditioning(), MuonPreconditioning::Aol);
    }

    #[test]
    fn test_scale_by_muon_with_dimension_numbers() {
        // Axis 0 indexes two matrices. Their different norms should produce independent normalizations.
        let muon = ScaleByMuon::new().with_dimension_numbers(|_, _| Some(MuonDimensionNumbers::new(vec![1], vec![2])));
        let parameters =
            vec![Array::from_elements(ArrayType::new(DataType::F32, Shape::from([2, 2, 2])), &[0.0f32; 8]).unwrap()];
        let gradients = vec![
            Array::from_elements(
                ArrayType::new(DataType::F32, Shape::from([2, 2, 2])),
                &[3.0f32, 0.0, 0.0, 4.0, 1.0, 0.0, 0.0, 0.0],
            )
            .unwrap(),
        ];
        let state = muon.initialize(&parameters).unwrap();
        let (updates, _) = muon.update(&parameters, gradients, state).unwrap();
        let standard = standard();
        assert_close(
            &updates[0],
            &[iterate(0.6, &standard), 0.0, 0.0, iterate(0.8, &standard), iterate(1.0, &standard), 0.0, 0.0, 0.0],
        );
    }

    #[test]
    fn test_scale_by_muon_debug() {
        let muon = ScaleByMuon::default().with_dimension_numbers(|_, _| None);
        assert_eq!(
            format!("{muon:?}"),
            "ScaleByMuon { newton_schulz_coefficients: Constant([3.4445, -4.775, 2.0315]), newton_schulz_steps: 5, \
             beta: 0.95, epsilon: 1e-8, first_moment_data_type: None, nesterov: true, adaptive: false, \
             preconditioning: Schatten { gram_iterations: 0 }, dimension_numbers: true }",
        );
    }

    #[test]
    fn test_scale_by_muon_initialize() {
        let parameters = BTreeMap::from([("weights", Array::matrix(2, 2, vec![0.0f32; 4]).unwrap())]);
        let state = ScaleByMuon::new().initialize(&parameters).unwrap();
        assert_eq!(
            state.named_parameters().map(|(path, _)| path.to_string()).collect::<Vec<_>>(),
            vec!["$.count", "$.first_moments[\"weights\"]", "$.newton_schulz_coefficients"],
        );
        assert_eq!(state.newton_schulz_coefficients(), &Array::vector(vec![3.4445f32, -4.7750, 2.0315]).unwrap());

        // A rank-1 parameter has no default dimension numbers.
        let parameters = vec![Array::vector(vec![0.0f32; 2]).unwrap()];
        assert!(matches!(
            ScaleByMuon::new().initialize(&parameters),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`ScaleByMuon` requires dimension numbers for the rank-1 parameter at `$[0]`",
        ));
        let muon = ScaleByMuon::new().with_dimension_numbers(|_, _| Some(MuonDimensionNumbers::default()));
        assert!(matches!(
            muon.initialize(&parameters),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "invalid matrix axes at `$[0]` because `ScaleByMuon` requires parameters of rank at \
                               least 2 but got rank 1",
        ));
        assert!(matches!(
            ScaleByMuon::new().initialize(&vec![dynamic_matrix()]),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`ScaleByMuon` requires static shapes but got `f32[n, 2]` at `$[0]`",
        ));
    }

    #[test]
    fn test_scale_by_muon_update() {
        // The first corrected estimate is a positive multiple of `diag(3, 4)`. Frobenius normalization removes that
        // scale and divides the singular values by `5`, giving `0.6` and `0.8` before the five standard iterations.
        let muon = ScaleByMuon::new();
        let parameters = vec![Array::matrix(2, 2, vec![0.0f32; 4]).unwrap()];
        let state = muon.initialize(&parameters).unwrap();
        let gradients = vec![Array::matrix(2, 2, vec![3.0f32, 0.0, 0.0, 4.0]).unwrap()];
        let (updates, state) = muon.update(&parameters, gradients, state).unwrap();
        assert_close(&updates[0], &[iterate(0.6, &standard()), 0.0, 0.0, iterate(0.8, &standard())]);
        assert_close(&state.first_moments()[0], &[0.15, 0.0, 0.0, 0.2]);

        // On step two, `g = diag(0, 1)` gives `μ = diag(0.95 · 0.15, 0.95 · 0.2 + 0.05)`. The Nesterov estimate uses
        // both bias corrections in `0.95 · μ / (1 − 0.95³) + 0.05 · g / (1 − 0.95²)`.
        let gradients = vec![Array::matrix(2, 2, vec![0.0f32, 0.0, 0.0, 1.0]).unwrap()];
        let (updates, state) = muon.update(&parameters, gradients, state).unwrap();
        let first = 0.95 * (0.95 * 0.15) / (1.0 - 0.95f64.powi(3));
        let second = 0.95 * (0.95 * 0.2 + 0.05) / (1.0 - 0.95f64.powi(3)) + 0.05 / (1.0 - 0.95f64.powi(2));
        let norm = (first * first + second * second).sqrt();
        assert_close(&updates[0], &[iterate(first / norm, &standard()), 0.0, 0.0, iterate(second / norm, &standard())]);
        assert_eq!(state.count(), &Array::scalar(2i32).unwrap());
    }

    #[test]
    fn test_scale_by_muon_update_missing_dimension_numbers() {
        let parameter = Array::matrix(2, 2, vec![1f32; 4]).unwrap();
        let state = ScaleByMuon::new().initialize(&parameter).unwrap();
        let muon = ScaleByMuon::new().with_dimension_numbers(|_, _| None);
        assert!(matches!(
            muon.update(&parameter, parameter.clone(), state),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`ScaleByMuon` requires dimension numbers for the rank-2 parameter at `$`",
        ));
    }

    #[test]
    fn test_scale_by_muon_update_dynamic_shape() {
        let parameter = dynamic_matrix();
        let muon = ScaleByMuon::new();

        // Construct matching restored state for a shape that initialization would reject.
        let count = initial_count(&muon, &parameter).unwrap();
        let state = ScaleByMuonState {
            newton_schulz_coefficients: muon.coefficients(&count).unwrap(),
            count,
            first_moments: filled_statistics(&parameter, 0.0, None).unwrap(),
        };
        assert!(matches!(
            muon.update(&parameter, parameter.clone(), state),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`ScaleByMuon` requires static shapes but got `f32[n, 2]` at `$`",
        ));
    }

    #[test]
    fn test_scale_by_muon_update_restored_coefficients() {
        let muon = ScaleByMuon::new().with_newton_schulz_coefficients(NewtonSchulzCoefficients::standard(), 1).unwrap();
        let gradient = Array::matrix(2, 2, vec![3f32, 0.0, 0.0, 4.0]).unwrap();
        let mut state = muon.initialize(&gradient).unwrap();

        // A restored coefficient matrix does not match the configured constant triple.
        state.newton_schulz_coefficients = Array::matrix(1, 3, vec![1f32, 0.0, 0.0]).unwrap();
        assert!(matches!(
            muon.update(&gradient, gradient.clone(), state.clone()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected Newton–Schulz coefficients of type `f32[3]` but got `f32[1, 3]`",
        ));

        // A restored identity triple leaves the normalized gradient unchanged, unlike the configured polynomial.
        state.newton_schulz_coefficients = Array::vector(vec![1f32, 0.0, 0.0]).unwrap();
        let (update, _) = muon.update(&gradient, gradient.clone(), state).unwrap();
        assert_close(&update, &[0.6, 0.0, 0.0, 0.8]);
    }

    #[test]
    fn test_scale_by_muon_update_shapes() {
        // The wide matrix `M = [[1, 2, 2], [2, 4, 4]] = √45 · u vᵀ` has unit vectors `u = (1, 2) / √5` and
        // `v = (1, 2, 2) / 3`. Normalization maps its only non-zero singular value `√45` to `1`. If `p` denotes the
        // iterated polynomial, the expected update is `p(1) · u vᵀ = p(1) · M / √45`.
        let muon = ScaleByMuon::new();
        let parameters = vec![Array::matrix(2, 3, vec![0.0f32; 6]).unwrap()];
        let gradients = vec![Array::matrix(2, 3, vec![1.0f32, 2.0, 2.0, 2.0, 4.0, 4.0]).unwrap()];
        let state = muon.initialize(&parameters).unwrap();
        let (updates, _) = muon.update(&parameters, gradients.clone(), state).unwrap();
        let scale = iterate(1.0, &standard()) / 45f64.sqrt();
        let expected = [1.0, 2.0, 2.0, 2.0, 4.0, 4.0].map(|element| element * scale);
        assert_close(&updates[0], &expected);

        // Transposing this matrix exercises the tall case and should transpose the update.
        let parameters = vec![Array::matrix(3, 2, vec![0.0f32; 6]).unwrap()];
        let gradients = vec![Array::matrix(3, 2, vec![1.0f32, 2.0, 2.0, 4.0, 2.0, 4.0]).unwrap()];
        let state = muon.initialize(&parameters).unwrap();
        let (updates, _) = muon.update(&parameters, gradients, state).unwrap();
        assert_close(&updates[0], &[1.0, 2.0, 2.0, 4.0, 2.0, 4.0].map(|element| element * scale));
    }

    #[test]
    fn test_scale_by_muon_update_sharded() {
        // Row and column sharding require different decisions when forming the Gram matrix.
        for axis in [0, 1] {
            let gradient = sharded_matrix(axis);
            for preconditioning in [
                MuonPreconditioning::Schatten { gram_iterations: 0 },
                MuonPreconditioning::Schatten { gram_iterations: 2 },
                MuonPreconditioning::Aol,
                MuonPreconditioning::Spectral,
            ] {
                let muon = ScaleByMuon::new().with_preconditioning(preconditioning);
                let state = muon.initialize(&gradient).unwrap();
                let (update, _) = muon.update(&gradient, gradient.clone(), state).unwrap();
                assert_eq!(update.r#type(), gradient.r#type());
            }
        }
    }

    #[test]
    fn test_scale_by_muon_update_data_types() {
        // The selector sees the `f64` parameter type. Updates follow the `f32` gradient type, and the next step
        // still accepts the configured `bf16` momentum type.
        let muon = ScaleByMuon::new().with_first_moment_data_type(DataType::BF16).unwrap().with_dimension_numbers(
            |_, parameter_type| (parameter_type.data_type() == DataType::F64).then(MuonDimensionNumbers::default),
        );
        let parameters = Array::matrix(2, 2, vec![1.0f64, 2.0, 3.0, 4.0]).unwrap();
        let gradients = Array::matrix(2, 2, vec![0.5f32, -0.25, 0.75, 1.0]).unwrap();
        let state = muon.initialize(&parameters).unwrap();
        let moment_type = state.first_moments().r#type().into_owned();
        assert_eq!(moment_type.data_type(), DataType::BF16);

        let (update, state) = muon.update(&parameters, gradients.clone(), state).unwrap();
        assert_eq!(update.r#type(), gradients.r#type());
        assert_eq!(state.first_moments().r#type().as_ref(), &moment_type);

        let (update, state) = muon.update(&parameters, gradients.clone(), state).unwrap();
        assert_eq!(update.r#type(), gradients.r#type());
        assert_eq!(state.first_moments().r#type().as_ref(), &moment_type);
    }

    #[test]
    fn test_scale_by_muon_update_preconditioning() {
        let muon = ScaleByMuon::new().with_beta(0.0).unwrap().with_epsilon(1.0).unwrap();
        let parameter = Array::matrix(2, 2, vec![0.0f32; 4]).unwrap();
        let gradient = Array::matrix(2, 2, vec![3.0f32, 0.0, 0.0, 4.0]).unwrap();

        // Compute the Schatten norm directly from the singular values. Each Gram iteration doubles the order.
        for (gram_iterations, order) in [(0, 2), (1, 4), (2, 8), (3, 16), (7, 256)] {
            let muon = muon.clone().with_preconditioning(MuonPreconditioning::Schatten { gram_iterations });
            let state = muon.initialize(&parameter).unwrap();
            let (update, _) = muon.update(&parameter, gradient.clone(), state).unwrap();
            let norm = (3f64.powi(order) + 4f64.powi(order)).powf(1.0 / f64::from(order));
            let divisor = norm + muon.epsilon();
            assert_close(
                &update,
                &[iterate(3.0 / divisor, &standard()), 0.0, 0.0, iterate(4.0 / divisor, &standard())],
            );
        }

        // The absolute row sums of the Gram matrix are 9 and 16. AOL adds ε after taking each square root. The largest
        // singular value is 4.
        for (preconditioning, first) in [(MuonPreconditioning::Aol, 0.75), (MuonPreconditioning::Spectral, 0.6)] {
            let muon = muon.clone().with_preconditioning(preconditioning);
            let state = muon.initialize(&parameter).unwrap();
            let (update, _) = muon.update(&parameter, gradient.clone(), state).unwrap();
            assert_close(&update, &[iterate(first, &standard()), 0.0, 0.0, iterate(0.8, &standard())]);
        }
    }

    #[test]
    fn test_scale_by_muon_update_preconditioning_solver() {
        // Only the spectral norm needs a decomposition. The default must remain free of solvers.
        let uses_solver = |preconditioning| {
            let muon = ScaleByMuon::new().with_preconditioning(preconditioning);
            let (_, program) = TracingContext::<Array, ArrayOperation<Array>>::trace(
                |gradient| {
                    let state = muon.initialize(&gradient)?;
                    Ok(muon.update(&gradient, gradient.clone(), state)?.0)
                },
                ArrayType::new_static(DataType::F32, [4, 3]),
            )
            .unwrap();
            program
                .instructions()
                .iter()
                .any(|instruction| instruction.operation().name() == SINGULAR_VALUE_DECOMPOSITION_OPERATION_NAME)
        };
        assert!(uses_solver(MuonPreconditioning::Spectral));
        assert!(!uses_solver(ScaleByMuon::new().preconditioning()));
        assert!(!uses_solver(MuonPreconditioning::Schatten { gram_iterations: 3 }));
        assert!(!uses_solver(MuonPreconditioning::Aol));
    }

    #[test]
    fn test_scale_by_muon_update_preconditioning_derivative() {
        let muon = ScaleByMuon::new()
            .with_beta(0.0)
            .unwrap()
            .with_epsilon(0.25)
            .unwrap()
            .with_newton_schulz_coefficients(NewtonSchulzCoefficients::Constant([1.0, 0.0, 1.0]), 1)
            .unwrap();
        let r#type = ArrayType::new_static(DataType::F32, [2, 2, 2]);
        let gradients = Array::from_elements(r#type, &[0.125f32, 0.125, 0.125, 0.125, 0.0, 0.0, 0.0, 0.0]).unwrap();

        for preconditioning in [
            MuonPreconditioning::Schatten { gram_iterations: 0 },
            MuonPreconditioning::Schatten { gram_iterations: 3 },
            MuonPreconditioning::Aol,
            MuonPreconditioning::Spectral,
        ] {
            let muon = muon.clone().with_preconditioning(preconditioning);
            let (value, derivative) = differentiate_at(gradients.clone())
                .value_and_gradient(|gradients| {
                    let updates = batch(
                        |gradient| Ok(muon.update(&gradient, gradient.clone(), muon.initialize(&gradient)?)?.0),
                        gradients,
                        BatchAxis::new(0),
                        BatchAxis::new(0),
                        None,
                    )?;
                    updates.sum(&[0, 1, 2])
                })
                .unwrap();

            // The first matrix has one non-zero singular value `σ = ε = 1/4`. Each rule gives `x = σ / (σ + ε) = 1/2`.
            // By symmetry each derivative is `(1 + 5x⁴) · ε / (σ + ε)² = 21/16`. At zero only `1 / ε` remains.
            assert_close(&value, &[1.0625]);
            assert_close(&derivative, &[1.3125, 1.3125, 1.3125, 1.3125, 4.0, 4.0, 4.0, 4.0]);
        }
    }

    #[test]
    fn test_scale_by_muon_update_without_iterations() {
        let muon = ScaleByMuon::new()
            .with_beta(0.5)
            .unwrap()
            .with_epsilon(0.5)
            .unwrap()
            .with_nesterov(false)
            .with_newton_schulz_coefficients(NewtonSchulzCoefficients::standard(), 0)
            .unwrap();
        let parameter = Array::matrix(2, 2, vec![0.0f32; 4]).unwrap();
        let gradient = Array::matrix(2, 2, vec![1.0f32, 2.0, -1.0, 0.0]).unwrap();

        // The Gram matrix has rows [5, −1] and [−1, 1]. Its square has squared Frobenius norm 752. The AOL row scales
        // are 2 and 1, so weighting the wrong axis would change the result. The largest eigenvalue is `3 + √5`.
        let spectral_norm = (3.0 + 5f64.sqrt()).sqrt();
        for (preconditioning, first, second) in [
            (MuonPreconditioning::Schatten { gram_iterations: 0 }, 6f64.sqrt(), 6f64.sqrt()),
            (MuonPreconditioning::Schatten { gram_iterations: 2 }, 752f64.powf(0.125), 752f64.powf(0.125)),
            (MuonPreconditioning::Aol, 6f64.sqrt(), 2f64.sqrt()),
            (MuonPreconditioning::Spectral, spectral_norm, spectral_norm),
        ] {
            let muon = muon.clone().with_preconditioning(preconditioning);
            let state = muon.initialize(&parameter).unwrap();
            let (update, _) = muon.update(&parameter, gradient.clone(), state).unwrap();
            assert_close(&update, &[1.0 / (first + 0.5), 2.0 / (first + 0.5), -1.0 / (second + 0.5), 0.0]);
        }

        // Each matrix of a batch has its own spectral norm, which is the same for its transpose. The singular values of
        // the two `3 × 2` matrices are 4 and 3, and `√45` and `√5`.
        let elements = [3f32, 0.0, 0.0, 0.0, 0.0, 4.0, 3.0, -4.0, 0.0, 5.0, 0.0, 0.0];
        let gradients = Array::from_elements(ArrayType::new_static(DataType::F32, [2, 3, 2]), &elements).unwrap();
        let expected = elements
            .iter()
            .enumerate()
            .map(|(index, element)| f64::from(*element) / (if index < 6 { 4.0 } else { 45f64.sqrt() } + 0.5))
            .collect::<Vec<_>>();
        for (reduction_axis, output_axis) in [(1, 2), (2, 1)] {
            let muon =
                muon.clone()
                    .with_preconditioning(MuonPreconditioning::Spectral)
                    .with_dimension_numbers(move |_, _| {
                        Some(MuonDimensionNumbers::new(vec![reduction_axis], vec![output_axis]))
                    });
            let state = muon.initialize(&gradients).unwrap();
            let (updates, _) = muon.update(&gradients, gradients.clone(), state).unwrap();
            assert_close(&updates, &expected);
        }
    }

    #[test]
    fn test_scale_by_muon_update_extreme_magnitudes() {
        // The first matrix would overflow if squared directly. The second has one non-zero singular value, so all
        // norms agree. Its non-zero row also has the same AOL divisor.
        let muon = ScaleByMuon::new()
            .with_beta(0.0)
            .unwrap()
            .with_epsilon(4.0)
            .unwrap()
            .with_dimension_numbers(|_, _| Some(MuonDimensionNumbers::new(vec![1], vec![2])))
            .with_newton_schulz_coefficients(NewtonSchulzCoefficients::Constant([1.0, 0.0, 0.0]), 1)
            .unwrap();
        let r#type = ArrayType::new_static(DataType::F32, [2, 2, 2]);
        let parameters = Array::from_elements(r#type.clone(), &[0.0f32; 8]).unwrap();
        let gradients = Array::from_elements(r#type.clone(), &[1e20f32, 1e20, 1e20, 1e20, 1.0, 0.0, 0.0, 0.0]).unwrap();
        let small = Array::from_elements(r#type, &[2f32.powi(-123), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap();

        for preconditioning in [
            MuonPreconditioning::Schatten { gram_iterations: 0 },
            MuonPreconditioning::Schatten { gram_iterations: 1 },
            MuonPreconditioning::Schatten { gram_iterations: 7 },
            MuonPreconditioning::Aol,
            MuonPreconditioning::Spectral,
        ] {
            let muon = muon.clone().with_preconditioning(preconditioning);
            let state = muon.initialize(&parameters).unwrap();
            let (updates, _) = muon.update(&parameters, gradients.clone(), state).unwrap();
            assert_close(&updates, &[0.5, 0.5, 0.5, 0.5, 0.2, 0.0, 0.0, 0.0]);

            // The subnormal stabilizer `2⁻¹²⁷` is one sixteenth of the only non-zero entry. A smaller stabilizer can
            // round to zero in `f32`. The second matrix must stay zero in every case.
            for (epsilon, expected) in [(0.0, 1.0), (f64::MIN_POSITIVE, 1.0), (2f64.powi(-127), 16.0 / 17.0)] {
                let muon = muon.clone().with_epsilon(epsilon).unwrap();
                let state = muon.initialize(&parameters).unwrap();
                let (updates, _) = muon.update(&parameters, small.clone(), state).unwrap();
                assert_eq!(updates.elements::<f32>().unwrap(), vec![expected, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            }
        }

        // A shared scale would round the second row's squared norm to zero. AOL must preserve both rows through the
        // cubic polynomial and its derivative.
        let muon = ScaleByMuon::new()
            .with_beta(0.0)
            .unwrap()
            .with_preconditioning(MuonPreconditioning::Aol)
            .with_newton_schulz_coefficients(NewtonSchulzCoefficients::Constant([0.0, 1.0, 0.0]), 1)
            .unwrap();
        let gradient = Array::matrix(2, 2, vec![1e20f32, 0.0, 0.0, 1e-4]).unwrap();
        let (value, derivative) = differentiate_at(gradient)
            .value_and_gradient(|gradient| {
                let state = muon.initialize(&gradient)?;
                muon.update(&gradient, gradient.clone(), state)?.0.sum(&[0, 1])
            })
            .unwrap();
        assert_close(&value, &[1.0 + (1e-4f64 / (1e-4 + muon.epsilon())).powi(3)]);
        assert!(derivative.elements::<f32>().unwrap().iter().all(|value| value.is_finite()));

        // On the first step, dividing by the bias correction before applying the Nesterov weight would overflow.
        let muon = ScaleByMuon::new();
        let gradient = Array::matrix(1, 1, vec![2e37f32]).unwrap();
        let state = muon.initialize(&gradient).unwrap();
        let (update, _) = muon.update(&gradient, gradient.clone(), state).unwrap();
        assert_close(&update, &[iterate(1.0, &standard())]);
    }

    #[test]
    fn test_scale_by_muon_update_adaptive() {
        // Without Nesterov momentum the first estimate is `diag(3, 4)`. Its inner product with the iterated direction
        // gives the adaptive scale `3 · p(0.6) + 4 · p(0.8)`.
        let muon = ScaleByMuon::new().with_nesterov(false).with_adaptive(true);
        let parameters = vec![Array::matrix(2, 2, vec![0.0f32; 4]).unwrap()];
        let gradients = vec![Array::matrix(2, 2, vec![3.0f32, 0.0, 0.0, 4.0]).unwrap()];
        let state = muon.initialize(&parameters).unwrap();
        let (updates, _) = muon.update(&parameters, gradients, state).unwrap();
        let (first, second) = (iterate(0.6, &standard()), iterate(0.8, &standard()));
        let scale = 3.0 * first + 4.0 * second;
        let actual = updates[0].elements::<f32>().unwrap();
        assert!((actual[0] as f64 - scale * first).abs() < 1e-3 && (actual[3] as f64 - scale * second).abs() < 1e-3);
    }

    #[test]
    fn test_scale_by_dimuon_new() {
        let dimuon = ScaleByDimuon::new();
        assert_eq!((dimuon.beta_1(), dimuon.damping(), dimuon.rank_scaling_exponent()), (0.9, 1e-4, Some(0.175)));
        assert_eq!(ScaleByDimuon::default(), dimuon);
        assert_eq!(
            format!("{dimuon:?}"),
            "ScaleByDimuon { beta_1: 0.9, damping: 0.0001, rank_scaling_exponent: Some(0.175) }",
        );
    }

    #[test]
    fn test_scale_by_dimuon_with_beta_1() {
        assert_eq!(ScaleByDimuon::new().with_beta_1(0.0).unwrap().beta_1(), 0.0);
        assert!(matches!(
            ScaleByDimuon::new().with_beta_1(1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`beta_1` must be in `[0, 1)` but got `1`",
        ));
        assert!(matches!(
            ScaleByDimuon::new().with_beta_1(-0.1),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`beta_1` must be in `[0, 1)` but got `-0.1`",
        ));
    }

    #[test]
    fn test_scale_by_dimuon_with_damping() {
        assert_eq!(ScaleByDimuon::new().with_damping(0.0).unwrap().damping(), 0.0);
        assert!(matches!(
            ScaleByDimuon::new().with_damping(-1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`damping` must be finite and non-negative but got `-1`",
        ));
        assert!(matches!(
            ScaleByDimuon::new().with_damping(f64::INFINITY),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`damping` must be finite and non-negative but got `inf`",
        ));
    }

    #[test]
    fn test_scale_by_dimuon_with_rank_scaling_exponent() {
        let dimuon = ScaleByDimuon::new().with_rank_scaling_exponent(Some(0.5)).unwrap();
        assert_eq!(dimuon.rank_scaling_exponent(), Some(0.5));
        assert_eq!(dimuon.with_rank_scaling_exponent(None).unwrap().rank_scaling_exponent(), None);
        assert!(matches!(
            ScaleByDimuon::new().with_rank_scaling_exponent(Some(f64::NAN)),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`rank_scaling_exponent` must be finite but got `NaN`",
        ));
    }

    #[test]
    fn test_scale_by_dimuon_initialize() {
        // The momentum mirrors the paths of the parameters and starts at zero.
        let parameters = BTreeMap::from([
            ("experts", reference_array(2, DataType::F32, &[1.0; 12])),
            ("weights", Array::matrix(3, 4, vec![1.0f32; 12]).unwrap()),
        ]);
        let state = ScaleByDimuon::new().initialize(&parameters).unwrap();
        assert_eq!(
            state.named_parameters().map(|(path, _)| path.to_string()).collect::<Vec<_>>(),
            vec!["$.first_moments[\"experts\"]", "$.first_moments[\"weights\"]"],
        );
        assert_eq!(state.first_moments()["weights"], Array::matrix(3, 4, vec![0.0f32; 12]).unwrap());
        assert_eq!(state.first_moments()["experts"], reference_array(2, DataType::F32, &[0.0; 12]));

        // Initialization rejects scalars and vectors before allocating momentum for them.
        assert!(matches!(
            ScaleByDimuon::new().initialize(&BTreeMap::from([("bias", Array::scalar(1.0f32).unwrap())])),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`ScaleByDimuon` requires parameters of rank at least 2 but got rank 0 at `$[\"bias\"]`. \
                               Route this parameter to another optimizer with `Partition` or `Masked`",
        ));
        assert!(matches!(
            ScaleByDimuon::new().initialize(&vec![Array::vector(vec![1.0f32, 2.0]).unwrap()]),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`ScaleByDimuon` requires parameters of rank at least 2 but got rank 1 at `$[0]`. Route \
                               this parameter to another optimizer with `Partition` or `Masked`",
        ));
    }

    #[test]
    fn test_scale_by_dimuon_initialize_dynamic_shape() {
        assert!(matches!(
            ScaleByDimuon::new().initialize(&dynamic_matrix()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`ScaleByDimuon` requires static shapes but got `f32[n, 2]` at `$`",
        ));
    }

    #[test]
    fn test_scale_by_dimuon_update() {
        // To reproduce these values, evaluate the equations in `ScaleByDimuon` with the default settings in NumPy
        // `float64` on `reference_gradients`. Use the five triples in `POLAR_EXPRESS_COEFFICIENTS` for the polar factor
        // and round each output to `float32`.
        const DEFAULT_UPDATES: [[[f32; 12]; 3]; 4] = [
            [
                [
                    0.3601058,
                    0.4969881,
                    0.40012977,
                    0.115082696,
                    0.08605637,
                    -0.12837192,
                    -0.28242368,
                    -0.30364993,
                    -0.5222752,
                    -0.25507936,
                    0.13208498,
                    0.4571262,
                ],
                [
                    0.1780782,
                    0.35190174,
                    0.3602051,
                    0.35643646,
                    -0.07887687,
                    -0.47709656,
                    -0.53797436,
                    -0.2722527,
                    0.12151052,
                    0.1867533,
                    0.35376635,
                    0.3544096,
                ],
                [
                    0.49577266,
                    0.3593439,
                    0.05391001,
                    0.21867031,
                    -0.20836438,
                    -0.5374021,
                    -0.46222106,
                    -0.009695136,
                    0.44739053,
                    0.24003823,
                    0.39378014,
                    0.36232108,
                ],
            ],
            [
                [
                    0.6972223,
                    0.3973571,
                    0.060313042,
                    -0.12240859,
                    -0.14994577,
                    -0.29915258,
                    -0.19382837,
                    -0.12566799,
                    -0.46158904,
                    0.15742214,
                    0.31594548,
                    0.38010743,
                ],
                [
                    0.34225214,
                    0.25331345,
                    0.09264798,
                    0.12898482,
                    -0.32934898,
                    -0.6303134,
                    -0.50480354,
                    -0.03781032,
                    0.38921565,
                    0.34630382,
                    0.25081342,
                    0.085152425,
                ],
                [
                    0.55453026,
                    0.17276849,
                    -0.15534231,
                    -0.17507353,
                    -0.3832783,
                    -0.4677834,
                    -0.15965669,
                    0.18719836,
                    0.6811586,
                    0.3710085,
                    0.30794096,
                    0.029543974,
                ],
            ],
            [
                [
                    0.6850794,
                    0.33122927,
                    0.14664307,
                    -0.10922651,
                    -0.20331125,
                    -0.23969898,
                    -0.2382631,
                    -0.2196893,
                    -0.30860755,
                    0.12378321,
                    0.30992502,
                    0.5359113,
                ],
                [
                    0.32700658,
                    0.30072704,
                    0.15565583,
                    0.010014168,
                    -0.29016852,
                    -0.528683,
                    -0.51207453,
                    -0.06090742,
                    0.48684937,
                    0.33152378,
                    0.29966152,
                    0.14852756,
                ],
                [
                    0.52415425,
                    0.2123619,
                    -0.2563742,
                    -0.07608924,
                    -0.30334502,
                    -0.5239155,
                    -0.19248648,
                    0.23525941,
                    0.5462663,
                    0.4535482,
                    0.40001354,
                    -0.036559038,
                ],
            ],
            [
                [
                    -0.68236023,
                    -0.20853218,
                    0.03448069,
                    0.37451148,
                    0.30120564,
                    0.22316593,
                    0.17005618,
                    0.08241796,
                    0.11450772,
                    -0.21751828,
                    -0.36258298,
                    -0.539851,
                ],
                [
                    -0.35710856,
                    -0.19625464,
                    0.07000421,
                    0.09784787,
                    0.3033997,
                    0.4274334,
                    0.4074526,
                    -0.12649524,
                    -0.706705,
                    -0.36022353,
                    -0.19355567,
                    0.07859465,
                ],
                [
                    -0.4406513,
                    -0.043000266,
                    0.51206654,
                    0.19442196,
                    0.31889498,
                    0.400162,
                    -0.05364325,
                    -0.41467673,
                    -0.46095222,
                    -0.48981404,
                    -0.27191633,
                    0.23809804,
                ],
            ],
        ];

        let updates = reference_updates(&ScaleByDimuon::new(), DataType::F32);
        let precise = reference_updates(&ScaleByDimuon::new(), DataType::F64);
        assert_reference(&precise, &DEFAULT_UPDATES, 1e-6);
        assert_reference(&updates, &DEFAULT_UPDATES, REFERENCE_TOLERANCE);

        // Each matrix has update norm `√r · (r / 32)^0.175`. Both the wide and tall matrices use `r = 3`. Each of the
        // two `2 × 3` matrices in the batch uses `r = 2` independently.
        let expected = [3.0f64, 3.0, 2.0, 2.0].map(|rank| rank.sqrt() * (rank / 32.0).powf(0.175));
        for step in &updates {
            let norms = [matrix_norms(&step[0], 1), matrix_norms(&step[1], 1), matrix_norms(&step[2], 2)].concat();
            assert!(norms.iter().zip(expected).all(|(norm, expected)| (norm - expected).abs() < 1e-5), "{norms:?}");
        }
    }

    #[test]
    fn test_scale_by_dimuon_update_sharded() {
        let dimuon = ScaleByDimuon::new();
        for axis in [0, 1] {
            let gradient = sharded_matrix(axis);
            let state = dimuon.initialize(&gradient).unwrap();
            let (update, _) = dimuon.update(&gradient, gradient.clone(), state).unwrap();
            assert_eq!(update.r#type(), gradient.r#type());
        }
    }

    #[test]
    fn test_scale_by_dimuon_update_first_step() {
        // The first conditioners are the identity because the previous momentum is zero. For `diag(3, 4)`, the new
        // momentum `0.1 · diag(3, 4)` gives normalized singular values `0.6 / 1.01` and `0.8 / 1.01`. After five
        // iterations the direction is rescaled to norm `√2 · (2 / 32)^0.175`.
        let parameters = vec![Array::matrix(2, 2, vec![0.0f32; 4]).unwrap()];
        let gradients = vec![Array::matrix(2, 2, vec![3.0f32, 0.0, 0.0, 4.0]).unwrap()];
        let (first, second) = (polar_express(0.6 / 1.01), polar_express(0.8 / 1.01));
        let scale = 2f64.sqrt() * (2.0f64 / 32.0).powf(0.175) / (first * first + second * second).sqrt();
        let expected = vec![vec![(first * scale) as f32, 0.0, 0.0, (second * scale) as f32]];
        for dimuon in [ScaleByDimuon::new(), ScaleByDimuon::new().with_damping(0.5).unwrap()] {
            let state = dimuon.initialize(&parameters).unwrap();
            let (updates, state) = dimuon.update(&parameters, gradients.clone(), state).unwrap();
            assert_parity_with_tolerance(&[updates[0].elements::<f32>().unwrap()], &expected, 1e-5);
            assert_eq!(state.first_moments()[0], Array::matrix(2, 2, vec![0.3f32, 0.0, 0.0, 0.4]).unwrap());
        }
    }

    #[test]
    fn test_scale_by_dimuon_update_damping() {
        let damping = 0.25f64;
        let dimuon = ScaleByDimuon::new()
            .with_beta_1(0.0)
            .unwrap()
            .with_damping(damping)
            .unwrap()
            .with_rank_scaling_exponent(None)
            .unwrap();
        let first = Array::matrix(2, 2, vec![1f32, 0.0, 0.0, 0.0]).unwrap();
        let second = Array::matrix(2, 2, vec![1f32, 0.0, 0.0, 1.0]).unwrap();
        let state = dimuon.initialize(&first).unwrap();
        let (_, state) = dimuon.update(&first, first.clone(), state).unwrap();
        let (update, _) = dimuon.update(&first, second, state).unwrap();

        // The previous momentum has row and column energies `[1, 0]`. Each conditioner appears on both sides, so
        // each diagonal entry is scaled by `(energy + damping)^(−1/2)` before and after the polar factor.
        let first = (1.0 + damping).sqrt().recip();
        let second = damping.sqrt().recip();
        let norm = first.hypot(second);
        let first = first * polar_express(first / (1.01 * norm));
        let second = second * polar_express(second / (1.01 * norm));
        let scale = 2f64.sqrt() / first.hypot(second);
        assert_close(&update, &[scale * first, 0.0, 0.0, scale * second]);
    }

    #[test]
    fn test_scale_by_dimuon_update_without_rank_scaling() {
        // Disabling the rank exponent leaves each matrix with Frobenius norm `√r`.
        let dimuon = ScaleByDimuon::new().with_rank_scaling_exponent(None).unwrap();
        let updates = reference_updates(&dimuon, DataType::F32);
        for step in &updates {
            let norms = [matrix_norms(&step[0], 1), matrix_norms(&step[1], 1), matrix_norms(&step[2], 2)].concat();
            let expected = [3f64.sqrt(), 3f64.sqrt(), 2f64.sqrt(), 2f64.sqrt()];
            assert!(norms.iter().zip(expected).all(|(norm, expected)| (norm - expected).abs() < 1e-5), "{norms:?}");
        }
    }

    #[test]
    fn test_scale_by_dimuon_update_zero() {
        // A matrix with zero gradient and zero momentum should give a finite zero update. Its neighbor in the same
        // batch should get the same update as it would on its own.
        let dimuon = ScaleByDimuon::new();
        let parameters =
            vec![reference_array(2, DataType::F32, &[0.0; 12]), Array::matrix(3, 4, vec![0.0f32; 12]).unwrap()];
        let gradients = vec![
            reference_array(2, DataType::F32, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0, 0.0]),
            Array::matrix(3, 4, vec![0.0f32; 12]).unwrap(),
        ];
        let state = dimuon.initialize(&parameters).unwrap();
        let (updates, state) = dimuon.update(&parameters, gradients, state).unwrap();
        let (first, second) = (polar_express(0.6 / 1.01), polar_express(0.8 / 1.01));
        let scale = 2f64.sqrt() * (2.0f64 / 32.0).powf(0.175) / (first * first + second * second).sqrt();
        let (first, second) = ((first * scale) as f32, (second * scale) as f32);
        assert_parity_with_tolerance(
            &[updates[0].elements::<f32>().unwrap()],
            &[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, first, 0.0, 0.0, 0.0, second, 0.0]],
            1e-5,
        );
        assert_eq!(updates[1], Array::matrix(3, 4, vec![0.0f32; 12]).unwrap());

        // All gradients now vanish. The matrices without momentum stay at zero. The second matrix in the batch retains
        // momentum, so its update still has norm `√2 · (2 / 32)^0.175`.
        let gradients =
            vec![reference_array(2, DataType::F32, &[0.0; 12]), Array::matrix(3, 4, vec![0.0f32; 12]).unwrap()];
        let (updates, _) = dimuon.update(&parameters, gradients, state).unwrap();
        let norms = matrix_norms(&updates[0].elements::<f32>().unwrap(), 2);
        assert_eq!(norms[0], 0.0);
        assert!((norms[1] - 2f64.sqrt() * (2.0f64 / 32.0).powf(0.175)).abs() < 1e-5, "{norms:?}");
        assert_eq!(updates[1], Array::matrix(3, 4, vec![0.0f32; 12]).unwrap());
    }

    #[test]
    fn test_scale_by_dimuon_update_extreme_magnitudes() {
        // Each matrix has one positive entry. Its update has the prescribed norm independent of its scale, even when
        // squaring the momentum directly would underflow or overflow.
        let dimuon = ScaleByDimuon::new();
        let r#type = ArrayType::new_static(DataType::F32, [2, 1, 1]);
        let parameters = Array::from_elements(r#type.clone(), &[0.0f32; 2]).unwrap();
        let gradients = Array::from_elements(r#type, &[1e-23f32, 1e21]).unwrap();
        let state = dimuon.initialize(&parameters).unwrap();
        let (updates, state) = dimuon.update(&parameters, gradients, state).unwrap();
        let norm = (1f64 / 32.0).powf(0.175);
        assert_close(&updates, &[norm, norm]);

        // Repeat the step to exercise the energy calculations on the extreme values now stored in the momentum.
        let (updates, _) = dimuon.update(&parameters, parameters.clone(), state).unwrap();
        assert_close(&updates, &[norm, norm]);
    }

    #[test]
    fn test_scale_by_dimuon_update_ranks() {
        // A caller can supply state directly. The update must also reject rank-0 and rank-1 parameters.
        let dimuon = ScaleByDimuon::new();
        for (parameter, rank) in [(Array::scalar(1.0f32).unwrap(), 0), (Array::vector(vec![1.0f32, 2.0]).unwrap(), 1)] {
            let parameters = vec![parameter.clone()];
            let state = ScaleByDimuonState { first_moments: parameters.clone(), parameter: PhantomData };
            assert!(matches!(
                dimuon.update(&parameters, parameters.clone(), state),
                Err(OptimizerError::InvalidConfiguration { message }) if message == format!(
                    "`ScaleByDimuon` requires parameters of rank at least 2 but got rank {rank} at `$[0]`. Route \
                     this parameter to another optimizer with `Partition` or `Masked`",
                ),
            ));
        }
    }

    #[test]
    fn test_scale_by_dimuon_update_data_types() {
        // With `f64` parameters and `f32` gradients, updates should be `f32`. Momentum must stay `f64` so a compiled
        // step can take its own output state as the input to the next step.
        let dimuon = ScaleByDimuon::new();
        let parameters = vec![Array::matrix(2, 2, vec![1.0f64, 2.0, 3.0, 4.0]).unwrap()];
        let gradients = vec![Array::matrix(2, 2, vec![0.5f32, -0.25, 0.75, 1.0]).unwrap()];
        let state = dimuon.initialize(&parameters).unwrap();
        assert_eq!(state.first_moments()[0].r#type().data_type(), DataType::F64);
        let (updates, state) = dimuon.update(&parameters, gradients.clone(), state).unwrap();
        assert_eq!(updates[0].r#type().data_type(), DataType::F32);
        assert_eq!(state.first_moments()[0].r#type().data_type(), DataType::F64);
        let (_, state) = dimuon.update(&parameters, gradients, state).unwrap();
        assert_eq!(state.first_moments()[0].r#type().data_type(), DataType::F64);
    }
}
