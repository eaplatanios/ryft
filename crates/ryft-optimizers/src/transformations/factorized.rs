//! Adafactor and SM3 reduce the memory needed to rescale gradients by sharing statistics across elements.
//!
//! For an `m × n` matrix, both rules can estimate second moments from `m + n` values instead of `m · n`.
//! [`ScaleByFactoredRms`] combines row and column averages for large matrices and keeps a full estimate for smaller
//! leaves. [`ScaleBySm3`] uses the smaller of the row and column maxima for each element and stores a separate momentum
//! value for every element.
//!
//! For higher ranks, Adafactor factors along the two largest dimensions, while SM3 uses every axis. Both store
//! statistics in `f64` for `f64` parameters and in `f32` otherwise. Each update has the data type of its gradient.

use std::marker::PhantomData;

use ryft_core::{
    Add, Concatenate, Div, Fill, Mul, Operation, Parameter, ParameterPath, Parameterized, ProgramError,
    ReduceOperation, ReductionKind, Shape, Sharding, Sub,
};

use crate::macros::parameterized_state;
use crate::transformations::normalization::safe_sqrt;
use crate::transformations::rms::safe_divide_by_root;
use crate::transformations::static_dimensions;
use crate::{
    Optimizer, OptimizerError, OptimizerValue, UpdateArguments, ValidationSource, convert_to, filled_statistics,
    increment_count, initial_count, statistic_data_type, statistic_type_for, update_moment, validate_decay_rate,
    validate_non_negative, validate_parameters, validate_real, validate_statistic, validate_statistics,
    validate_structure, zero_count_like,
};

// TODO(eaplatanios): Review this module.

parameterized_state! {
    /// Step count and second moments for [`ScaleByFactoredRms`]. Each of the three sets of statistics has the same
    /// structure `S` as the parameters. A factored leaf uses the row and column statistics, while every other leaf uses
    /// the full second moments. Unused entries contain a vector with a single zero so the paths stay the same in all
    /// three structures.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ScaleByFactoredRmsState<P, S> with family ScaleByFactoredRmsStateFamily {
        /// Number of completed updates, stored as a rank-0 `i32` array.
        count: P,

        /// Row statistics for factored leaves, with the largest dimension removed.
        row_second_moments: S,

        /// Column statistics for factored leaves, with the second largest dimension removed.
        column_second_moments: S,

        /// Full second moments for leaves that do not use factoring.
        second_moments: S,
    }
}

impl<P: Parameter, S> ScaleByFactoredRmsState<P, S> {
    /// Returns the number of completed updates as a rank-0 `i32` array. The count saturates at `i32::MAX`.
    #[inline]
    pub fn count(&self) -> &P {
        &self.count
    }

    /// Returns the moving averages of squared gradients plus `ε`, reduced along the axis of greatest extent. Each
    /// unfactored leaf contributes a vector with a single zero.
    #[inline]
    pub fn row_second_moments(&self) -> &S {
        &self.row_second_moments
    }

    /// Returns the moving averages of squared gradients plus `ε`, reduced along the axis of second greatest extent.
    /// Each unfactored leaf contributes a vector with a single zero.
    #[inline]
    pub fn column_second_moments(&self) -> &S {
        &self.column_second_moments
    }

    /// Returns the full moving averages of squared gradients plus `ε` for unfactored leaves. Each factored leaf
    /// contributes a vector with a single zero.
    #[inline]
    pub fn second_moments(&self) -> &S {
        &self.second_moments
    }
}

/// Divides each gradient by an estimate of its root mean square, using row and column statistics for large leaves as in
/// Adafactor by [Shazeer and Stern (2018)](https://arxiv.org/abs/1804.04235).
///
/// With factoring enabled, leaves of rank 2 or higher must have static shapes. A leaf qualifies if at least two
/// dimensions meet the minimum extent. Let `a₀` and `a₁` be the axes with the largest and second largest extents.
/// Higher axis indices win ties. For a `256 × 512` matrix, `a₀ = 1` and `a₁ = 0`, so the state stores 256 row averages
/// and 512 column averages.
///
/// For a gradient `g`, the row and column statistics follow `r = β · r + (1 − β) · mean(g² + ε, a₀)` and
/// `c = β · c + (1 − β) · mean(g² + ε, a₁)`. The update is `g · (r / mean(r))^(−1/2) · c^(−1/2)`. The mean of `r` runs
/// along the remaining axis of the pair. Both factors broadcast back across the axes removed by averaging, leaving any
/// other dimensions independent.
///
/// All other leaves use `v = β · v + (1 − β) · (g² + ε)` and return `g · v^(−1/2)`. The decay is the same in both
/// cases. After `t` completed updates, `β = 1 − (max(t − o, 0) + 1)^(−d)`, where `o` delays the schedule and `d` is a
/// fixed exponent. The first update uses only the current gradient. If a second moment is zero, the corresponding
/// update is zero.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleByFactoredRms {
    /// Whether to factor the second moments of eligible leaves.
    factored: bool,

    /// Fixed exponent `d` in the decay schedule.
    decay_rate: f64,

    /// Number of updates `o` by which to delay the decay schedule.
    step_offset: usize,

    /// Minimum extent that both dimensions must reach to use factoring.
    minimum_dimension_size_to_factor: usize,

    /// Offset `ε` added to each squared gradient before averaging.
    epsilon: f64,
}

impl ScaleByFactoredRms {
    /// Creates a [`ScaleByFactoredRms`] with factoring enabled, a minimum extent of `128`, exponent `d = 0.8`, no delay
    /// and `ε = 1e-30`.
    #[inline]
    pub fn new() -> Self {
        Self { factored: true, decay_rate: 0.8, step_offset: 0, minimum_dimension_size_to_factor: 128, epsilon: 1e-30 }
    }

    /// Enables factoring for eligible leaves when `factored` is `true`. Disabling it keeps one second moment per
    /// element, regardless of shape.
    #[inline]
    pub fn with_factored(mut self, factored: bool) -> Self {
        self.factored = factored;
        self
    }

    /// Sets the fixed exponent `d` of the decay schedule. A larger `decay_rate` gives past gradients more weight. A
    /// value of zero keeps the decay at zero on every step.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `decay_rate` is negative or not finite.
    pub fn with_decay_rate(mut self, decay_rate: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("decay_rate", decay_rate)?;
        self.decay_rate = decay_rate;
        Ok(self)
    }

    /// Delays the decay schedule by `step_offset` updates. The decay stays at zero during the delay and on the first
    /// step after it, so only the current gradient contributes to those estimates.
    #[inline]
    pub fn with_step_offset(mut self, step_offset: usize) -> Self {
        self.step_offset = step_offset;
        self
    }

    /// Requires at least two dimensions with extent `minimum_dimension_size_to_factor` or greater to factor a leaf.
    /// Lowering the threshold lets smaller arrays use row and column statistics.
    #[inline]
    pub fn with_minimum_dimension_size_to_factor(mut self, minimum_dimension_size_to_factor: usize) -> Self {
        self.minimum_dimension_size_to_factor = minimum_dimension_size_to_factor;
        self
    }

    /// Adds `epsilon` to each squared gradient before computing the full or factored averages. A positive value keeps
    /// the denominator nonzero for all-zero gradients.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("epsilon", epsilon)?;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Returns whether to factor the second moments of eligible leaves.
    #[inline]
    pub fn factored(&self) -> bool {
        self.factored
    }

    /// Returns the fixed exponent `d` in the decay schedule.
    #[inline]
    pub fn decay_rate(&self) -> f64 {
        self.decay_rate
    }

    /// Returns the number of updates `o` by which the decay schedule is delayed.
    #[inline]
    pub fn step_offset(&self) -> usize {
        self.step_offset
    }

    /// Returns the minimum extent each of the two largest dimensions must reach for factoring.
    #[inline]
    pub fn minimum_dimension_size_to_factor(&self) -> usize {
        self.minimum_dimension_size_to_factor
    }

    /// Returns the offset `ε` added to each squared gradient before averaging.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Returns the axes of second largest and largest extent, in that order. A stable sort places the higher axis index
    /// last in a tie. Returns [`None`] if factoring is disabled, the rank is below 2 or the second largest extent is
    /// below the minimum. Selecting axes for a leaf of rank 2 or higher requires a static shape.
    fn factored_axes<P: OptimizerValue>(
        &self,
        path: &ParameterPath,
        value: &P,
    ) -> Result<Option<(usize, usize)>, OptimizerError> {
        if !self.factored || value.r#type().rank() < 2 {
            return Ok(None);
        }

        let dimensions = static_dimensions("ScaleByFactoredRms", path, &value.r#type())?;
        let mut sorted_axes = (0..dimensions.len()).collect::<Vec<_>>();
        sorted_axes.sort_by_key(|&axis| dimensions[axis]);
        let (second_largest, largest) = (sorted_axes[sorted_axes.len() - 2], sorted_axes[sorted_axes.len() - 1]);
        if dimensions[second_largest] < self.minimum_dimension_size_to_factor {
            return Ok(None);
        }
        Ok(Some((second_largest, largest)))
    }
}

impl Default for ScaleByFactoredRms {
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleByFactoredRms {
    type State<S: Parameterized<P>> = ScaleByFactoredRmsState<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let mut rows = Vec::new();
        let mut columns = Vec::new();
        let mut full = Vec::new();

        for (path, parameter) in parameters.named_parameters() {
            validate_real(format_args!("the parameter at `{path}`"), parameter, ValidationSource::Input)?;
            let statistic_type = statistic_data_type(parameter.r#type().data_type());
            let unused = convert_to(&zero_count_like(parameter)?, statistic_type)?.reshape([1])?;
            match self.factored_axes(&path, parameter)? {
                Some((second_largest, largest)) => {
                    rows.push(zero_reduction(parameter, vec![largest], None)?);
                    columns.push(zero_reduction(parameter, vec![second_largest], None)?);
                    full.push(unused);
                }
                None => {
                    rows.push(unused.clone());
                    columns.push(unused);
                    full.push(convert_to(parameter, statistic_type)?.fill_like(0f64)?);
                }
            }
        }

        let structure = parameters.parameter_structure();
        Ok(ScaleByFactoredRmsState {
            count: initial_count("ScaleByFactoredRms", parameters)?,
            row_second_moments: S::from_parameters(structure.clone(), rows)?,
            column_second_moments: S::from_parameters(structure.clone(), columns)?,
            second_moments: S::from_parameters(structure, full)?,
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
        validate_structure("row_second_moments", &paths, &state.row_second_moments)?;
        validate_structure("column_second_moments", &paths, &state.column_second_moments)?;
        validate_structure("second_moments", &paths, &state.second_moments)?;

        // Subtract the offset before converting to `f32`. A large offset could otherwise round away the first few steps
        // of the delayed schedule.
        let count = increment_count(&state.count)?;
        let step_type = statistic_type_for(&gradients);
        let step = if self.step_offset == 0 {
            convert_to(&count, step_type)?
        } else {
            let offset = i32::try_from(self.step_offset).unwrap_or(i32::MAX);
            let elapsed =
                Sub::sub(&state.count, &state.count.fill_like(offset)?)?.maximum(&state.count.fill_like(0i32)?)?;
            convert_to(&increment_count(&elapsed)?, step_type)?
        };

        // Keep the new weight directly. Recovering it by subtracting the rounded decay from one can drop a whole
        // observation, even when the new weight is representable.
        let weight = step.pow(&step.fill_like(-self.decay_rate)?)?;

        let structure = gradients.parameter_structure();
        let mut updates = Vec::with_capacity(paths.len());
        let mut rows = Vec::with_capacity(paths.len());
        let mut columns = Vec::with_capacity(paths.len());
        let mut full = Vec::with_capacity(paths.len());
        let statistics = state
            .row_second_moments
            .into_parameters()
            .zip(state.column_second_moments.into_parameters())
            .zip(state.second_moments.into_parameters());

        let unused = Shape::from([1]);
        for ((gradient, ((row, column), second_moment)), path) in gradients.into_parameters().zip(statistics).zip(paths)
        {
            let data_type = gradient.r#type().data_type();
            let statistic_type = statistic_data_type(data_type);
            validate_statistic("row_second_moments", &path, &row)?;
            validate_statistic("column_second_moments", &path, &column)?;
            validate_statistic("second_moments", &path, &second_moment)?;
            let row_type = row.r#type().data_type();
            let column_type = column.r#type().data_type();
            let second_moment_type = second_moment.r#type().data_type();

            // Factored and full histories share paths. Check the reduced axes and inactive slots too, so a change
            // in factoring cannot silently broadcast a placeholder over an active statistic.
            let axes = self.factored_axes(&path, &gradient)?;
            let gradient_type = gradient.r#type();
            let shape = gradient_type.shape();
            let matches_reduction = |statistic: &P, axis: usize| {
                let dimensions = shape.dimensions();
                let reduced = dimensions[..axis].iter().chain(&dimensions[axis + 1..]);
                statistic.r#type().shape().dimensions().iter().eq(reduced)
            };
            let compatible = match axes {
                Some((second_largest, largest)) => {
                    matches_reduction(&row, largest)
                        && matches_reduction(&column, second_largest)
                        && second_moment.r#type().shape() == &unused
                }
                None => {
                    row.r#type().shape() == &unused
                        && column.r#type().shape() == &unused
                        && second_moment.r#type().shape() == shape
                }
            };
            if !compatible {
                return Err(OptimizerError::StructureMismatch {
                    message: format!(
                        "the second moments of `ScaleByFactoredRms` do not match the factoring at `{path}`"
                    ),
                });
            }

            let gradient = convert_to(&gradient, statistic_type)?;
            let weight = convert_to(&weight, statistic_type)?;
            let decay = Sub::sub(&weight.fill_like(1f64)?, &weight)?;

            // Weight before squaring so a representable contribution survives even if the square alone overflows.
            let contribution = Add::add(
                &Mul::mul(&Mul::mul(&weight, &gradient)?, &gradient)?,
                &Mul::mul(&weight, &weight.fill_like(self.epsilon)?)?,
            )?;

            match axes {
                Some((second_largest, largest)) => {
                    let rank = gradient.r#type().rank();
                    let row = Add::add(
                        &Mul::mul(&decay, &convert_to(&row, statistic_type)?)?,
                        &mean_second_moment(&contribution, largest)?,
                    )?;
                    let column = Add::add(
                        &Mul::mul(&decay, &convert_to(&column, statistic_type)?)?,
                        &mean_second_moment(&contribution, second_largest)?,
                    )?;

                    // Averaging over the largest dimension removed that axis. Adjust the index of the other axis if it
                    // followed the one we removed.
                    let reduced_axis = if second_largest > largest { second_largest - 1 } else { second_largest };
                    let row_mean = mean_second_moment(&row, reduced_axis)?;

                    // A row with only the stabilizer can underflow when divided by a large mean. Normalize the
                    // gradient by the row first, then restore the square root of the mean before applying the column.
                    let row_axes = (0..rank).filter(|&axis| axis != largest).collect::<Vec<_>>();
                    let column_axes = (0..rank).filter(|&axis| axis != second_largest).collect::<Vec<_>>();
                    let mean_axes = row_axes.iter().copied().filter(|&axis| axis != second_largest).collect::<Vec<_>>();
                    let normalized = safe_divide_by_root(&gradient, &row, Some(&row_axes))?;
                    let update = Mul::mul(&normalized, &safe_sqrt(&row_mean)?.broadcast_like(&gradient, &mean_axes)?)?;
                    let update = safe_divide_by_root(&update, &column, Some(&column_axes))?;

                    updates.push(convert_to(&update, data_type)?);
                    rows.push(convert_to(&row, row_type)?);
                    columns.push(convert_to(&column, column_type)?);
                    full.push(second_moment);
                }
                None => {
                    let second_moment =
                        Add::add(&Mul::mul(&decay, &convert_to(&second_moment, statistic_type)?)?, &contribution)?;
                    let update = safe_divide_by_root(&gradient, &second_moment, None)?;

                    updates.push(convert_to(&update, data_type)?);
                    rows.push(row);
                    columns.push(column);
                    full.push(convert_to(&second_moment, second_moment_type)?);
                }
            }
        }

        let state = ScaleByFactoredRmsState {
            count,
            row_second_moments: S::from_parameters(structure.clone(), rows)?,
            column_second_moments: S::from_parameters(structure.clone(), columns)?,
            second_moments: S::from_parameters(structure.clone(), full)?,
        };
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

parameterized_state! {
    /// Accumulators and momentum for [`ScaleBySm3`], both with the same structure `S` as the parameters. Each leaf
    /// stores its accumulators in a vector whose length is the sum of its extents. The momentum keeps the full shape of
    /// the leaf.
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ScaleBySm3State<P, S> with family ScaleBySm3StateFamily and marker leaf {
        /// One vector per leaf, containing the accumulators in axis order.
        accumulators: S,

        /// Moving averages of the rescaled gradients, one value per element.
        momenta: S,
    }
}

impl<P: Parameter, S> ScaleBySm3State<P, S> {
    /// Returns the accumulators of each leaf concatenated in axis order. For an `m × n` matrix, the first `m` values
    /// are row maxima and the next `n` are column maxima.
    #[inline]
    pub fn accumulators(&self) -> &S {
        &self.accumulators
    }

    /// Returns the moving averages of the rescaled gradients, with the same shapes as the parameters.
    #[inline]
    pub fn momenta(&self) -> &S {
        &self.momenta
    }
}

/// Rescales each gradient using one accumulator per index of each axis, as in SM3 by [Anil et al.
/// (2019)](https://arxiv.org/abs/1901.11150). Leaves must have static shapes and rank 1 or higher.
///
/// Each accumulator holds the maximum second moment estimate in a slice. For a matrix element, both its row and column
/// maxima bound the previous estimate from above. SM3 takes the smaller of the two. For higher ranks, the minimum runs
/// over all the slices containing the element.
///
/// For a gradient element `g` and its accumulators `aᵢ`, the new estimate is `v = c · g² + β₂ · minᵢ aᵢ`. By default
/// `β₂ = 1` and `c = 1`, so the squared gradient adds to the previous bound. For `β₂ < 1`, `c = 1 − β₂` gives an
/// exponential moving average. Each axis keeps the maximum of `v` over the other axes for the next step. A vector keeps
/// `v` itself. SM3 replicates the packed accumulators of sharded matrices and higher-rank leaves because the
/// reductions for different axes can produce incompatible shardings.
///
/// SM3 computes `u = g / √(v + ε)` when `v + ε > 0` and uses zero otherwise. It returns the momentum
/// `m = (1 − β₁) · u + β₁ · m`, so previous updates can still contribute when `u` is zero.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleBySm3 {
    /// Decay rate `β₁` for the rescaled gradients.
    beta1: f64,

    /// Decay rate `β₂` for the accumulators, with `1` selecting accumulation without decay.
    beta2: f64,

    /// Offset `ε` added to the estimate inside the square root.
    epsilon: f64,
}

impl ScaleBySm3 {
    /// Creates a [`ScaleBySm3`] with `β₁ = 0.9`, `β₂ = 1` and `ε = 1e-8`.
    #[inline]
    pub fn new() -> Self {
        Self { beta1: 0.9, beta2: 1.0, epsilon: 1e-8 }
    }

    /// Sets the momentum decay rate. Set `beta1` to zero to return the rescaled gradient directly.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta1` is not in `[0, 1)`.
    pub fn with_beta1(mut self, beta1: f64) -> Result<Self, OptimizerError> {
        validate_decay_rate("beta1", beta1)?;
        self.beta1 = beta1;
        Ok(self)
    }

    /// Sets the accumulator decay rate. At `beta2 = 1`, each squared gradient adds to the previous bound. Below one,
    /// the squared gradient receives weight `1 − β₂` and the previous bound receives weight `β₂`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `beta2` is not in `[0, 1]`.
    pub fn with_beta2(mut self, beta2: f64) -> Result<Self, OptimizerError> {
        if !(0.0..=1.0).contains(&beta2) {
            return Err(OptimizerError::InvalidConfiguration {
                message: format!("`beta2` must be in `[0, 1]` but got `{beta2}`"),
            });
        }
        self.beta2 = beta2;
        Ok(self)
    }

    /// Adds `epsilon` inside the square root when rescaling the gradient. This leaves the stored accumulators
    /// unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or not finite.
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("epsilon", epsilon)?;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Returns the momentum decay rate `β₁`.
    #[inline]
    pub fn beta1(&self) -> f64 {
        self.beta1
    }

    /// Returns the accumulator decay rate `β₂`. A value of one selects accumulation without decay.
    #[inline]
    pub fn beta2(&self) -> f64 {
        self.beta2
    }

    /// Returns the offset `ε` added inside the square root when rescaling the gradient.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }
}

impl Default for ScaleBySm3 {
    fn default() -> Self {
        Self::new()
    }
}

impl<P: OptimizerValue> Optimizer<P> for ScaleBySm3 {
    type State<S: Parameterized<P>> = ScaleBySm3State<P, S>;

    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let accumulators = parameters
            .named_parameters()
            .map(|(path, parameter)| {
                let dimensions = sm3_dimensions(&path, parameter)?;
                let rank = dimensions.len();
                let zeros = (0..rank)
                    .map(|axis| {
                        let other_axes = (0..rank).filter(|&other| other != axis).collect::<Vec<_>>();
                        zero_reduction(parameter, other_axes, accumulator_sharding(parameter))
                    })
                    .collect::<Result<Vec<_>, OptimizerError>>()?;
                Ok(Concatenate::concatenate(&zeros, 0)?)
            })
            .collect::<Result<Vec<_>, OptimizerError>>()?;
        Ok(ScaleBySm3State {
            accumulators: S::from_parameters(parameters.parameter_structure(), accumulators)?,
            momenta: filled_statistics(parameters, 0.0, None)?,
            leaf: PhantomData,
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
        validate_structure("accumulators", &paths, &state.accumulators)?;
        validate_statistics("momenta", &paths, &state.momenta, parameters)?;

        let gradient_coefficient = if self.beta2 == 1.0 { 1.0 } else { 1.0 - self.beta2 };

        let structure = gradients.parameter_structure();
        let mut updates = Vec::with_capacity(paths.len());
        let mut accumulators = Vec::with_capacity(paths.len());
        let mut momenta = Vec::with_capacity(paths.len());
        let statistics = state.accumulators.into_parameters().zip(state.momenta.into_parameters());

        for ((gradient, (accumulator, momentum)), path) in gradients.into_parameters().zip(statistics).zip(paths) {
            let data_type = gradient.r#type().data_type();
            let statistic_type = statistic_data_type(data_type);
            validate_statistic("accumulators", &path, &accumulator)?;
            let accumulator_type = accumulator.r#type().data_type();
            let momentum_type = momentum.r#type().data_type();

            let gradient = convert_to(&gradient, statistic_type)?;
            let accumulator = convert_to(&accumulator, statistic_type)?;

            // The state stores one vector per leaf in axis order. Broadcasting each segment along its own axis gives
            // every element the upper bound from each slice that contains it.
            let dimensions = sm3_dimensions(&path, &gradient)?;
            let rank = dimensions.len();
            if accumulator.r#type().shape() != &Shape::from([dimensions.iter().sum::<usize>()]) {
                return Err(OptimizerError::StructureMismatch {
                    message: format!("the SM3 accumulator length does not match the sum of the extents at `{path}`"),
                });
            }

            let mut offset = 0;
            let mut minimum: Option<P> = None;
            for (axis, &dimension) in dimensions.iter().enumerate() {
                let axis_accumulator =
                    accumulator.slice(&[offset], &[offset + dimension], &[1])?.broadcast_like(&gradient, &[axis])?;
                offset += dimension;
                minimum = Some(match minimum {
                    None => axis_accumulator,
                    Some(minimum) => minimum.minimum(&axis_accumulator)?,
                });
            }
            let minimum = minimum.unwrap();

            let weighted = if gradient_coefficient == 1.0 {
                gradient.clone()
            } else {
                Mul::mul(&gradient.fill_like(gradient_coefficient)?, &gradient)?
            };
            let history =
                if self.beta2 == 1.0 { minimum } else { Mul::mul(&gradient.fill_like(self.beta2)?, &minimum)? };
            let estimate = Add::add(&Mul::mul(&weighted, &gradient)?, &history)?;
            let regularized = if self.epsilon == 0.0 {
                estimate.clone()
            } else {
                Add::add(&estimate, &gradient.fill_like(self.epsilon)?)?
            };
            let update = safe_divide_by_root(&gradient, &regularized, None)?;
            let momentum = update_moment(&update, &convert_to(&momentum, statistic_type)?, self.beta1)?;

            let accumulator = if rank < 2 {
                estimate
            } else {
                let maxima = (0..rank)
                    .map(|axis| {
                        let other_axes = (0..rank).filter(|&other| other != axis).collect::<Vec<_>>();
                        Ok(estimate.reduce_with_output_sharding(
                            &other_axes,
                            ReductionKind::Max,
                            accumulator_sharding(&estimate),
                        )?)
                    })
                    .collect::<Result<Vec<_>, OptimizerError>>()?;
                Concatenate::concatenate(&maxima, 0)?
            };

            updates.push(convert_to(&momentum, data_type)?);
            accumulators.push(convert_to(&accumulator, accumulator_type)?);
            momenta.push(convert_to(&momentum, momentum_type)?);
        }

        let state = ScaleBySm3State {
            accumulators: S::from_parameters(structure.clone(), accumulators)?,
            momenta: S::from_parameters(structure.clone(), momenta)?,
            leaf: PhantomData,
        };
        Ok((S::from_parameters(structure, updates)?, state))
    }
}

/// Averages non-negative second moments without overflowing the sum. Dividing by the maximum along `axis` bounds
/// each summand by one. The floor leaves small moments alone and avoids division by zero for all-zero rows.
fn mean_second_moment<P: OptimizerValue>(value: &P, axis: usize) -> Result<P, OptimizerError> {
    let maximum = value.stop_gradient()?.reduce_max(&[axis])?;
    let scale = maximum.maximum(&maximum.fill_like(1f64)?)?;
    let kept_axes = (0..value.r#type().rank()).filter(|&other| other != axis).collect::<Vec<_>>();
    let scaled = Div::div(value, &scale.broadcast_like(value, &kept_axes)?)?;
    Ok(Mul::mul(&scaled.reduce(&[axis], ReductionKind::Mean)?, &scale)?)
}

/// Replicates the packed SM3 accumulators for a multidimensional leaf. Its axis reductions can have incompatible
/// shardings, but all segments must have the same placement to concatenate them.
fn accumulator_sharding<P: OptimizerValue>(value: &P) -> Option<Sharding> {
    let r#type = value.r#type();
    r#type
        .sharding()
        .filter(|_| r#type.rank() > 1)
        .map(|sharding| Sharding::replicated(sharding.mesh().clone(), 1))
}

/// Creates a zero statistic with the type of a sum over `axes` of `parameter`, optionally requesting an output
/// sharding. Inferring the output type avoids reading the whole parameter once per axis during initialization.
fn zero_reduction<P: OptimizerValue>(
    parameter: &P,
    axes: Vec<usize>,
    sharding: Option<Sharding>,
) -> Result<P, OptimizerError> {
    let input = parameter.r#type().into_owned();
    let data_type = statistic_data_type(input.data_type());
    let outputs = ReduceOperation::new(axes, ReductionKind::Sum)
        .with_output_sharding(sharding)
        .map_err(ProgramError::from)?
        .infer_output_types(&[input.with_data_type(data_type)], &[])
        .map_err(ProgramError::from)?;
    Ok(parameter.domain().fill(&outputs[0], 0i32)?)
}

/// Returns the static non-scalar extents required for SM3 accumulator axes.
fn sm3_dimensions<P: OptimizerValue>(path: &ParameterPath, value: &P) -> Result<Vec<usize>, OptimizerError> {
    let dimensions = static_dimensions("ScaleBySm3", path, &value.r#type())?;
    if dimensions.is_empty() {
        return Err(OptimizerError::InvalidConfiguration {
            message: format!("`ScaleBySm3` requires leaves of rank 1 or higher but got rank 0 at `{path}`"),
        });
    }
    Ok(dimensions)
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;
    use ryft_core::{Array, ArrayType, DataType, Reduce, Reshape, Typed, bf16, differentiate_at};

    use crate::macros::check_optimizer_builders;
    use crate::tests::{assert_parity, parity_updates, state_paths, vector_updates};
    use crate::transformations::tests::{dynamic_matrix, sharded_matrix};

    use super::*;

    #[test]
    fn test_scale_by_factored_rms_new() {
        let factored = ScaleByFactoredRms::new();
        assert!(factored.factored());
        assert_eq!(
            (
                factored.decay_rate(),
                factored.step_offset(),
                factored.minimum_dimension_size_to_factor(),
                factored.epsilon(),
            ),
            (0.8, 0, 128, 1e-30),
        );
        assert_eq!(ScaleByFactoredRms::default(), factored);
    }

    check_optimizer_builders! {
        let factored = ScaleByFactoredRms::new();
        test_scale_by_factored_rms_with_factored => assert!(!factored.with_factored(false).factored());
        test_scale_by_factored_rms_with_decay_rate =>
            assert_eq!(factored.with_decay_rate(0.5).unwrap().decay_rate(), 0.5);
        test_scale_by_factored_rms_with_decay_rate_invalid => assert!(matches!(
            factored.with_decay_rate(-0.5),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`decay_rate` must be finite and non-negative but got `-0.5`",
        ));
        test_scale_by_factored_rms_with_step_offset => assert_eq!(factored.with_step_offset(2).step_offset(), 2);
        test_scale_by_factored_rms_with_minimum_dimension_size_to_factor =>
            assert_eq!(factored.with_minimum_dimension_size_to_factor(4).minimum_dimension_size_to_factor(), 4);
        test_scale_by_factored_rms_with_epsilon => assert_eq!(factored.with_epsilon(0.0).unwrap().epsilon(), 0.0);
    }

    #[test]
    fn test_scale_by_factored_rms_initialize() {
        assert_eq!(
            state_paths(&ScaleByFactoredRms::new()),
            vec![
                "$.count",
                "$.row_second_moments[\"bias\"]",
                "$.row_second_moments[\"weights\"]",
                "$.column_second_moments[\"bias\"]",
                "$.column_second_moments[\"weights\"]",
                "$.second_moments[\"bias\"]",
                "$.second_moments[\"weights\"]",
            ],
        );

        // The shorter dimension of this `2 × 3` matrix just meets the minimum. Its factors need two row entries and
        // three column entries, while the unused full statistic holds one zero.
        let parameters = vec![Array::matrix(2, 3, vec![bf16::from_f32(1.0); 6]).unwrap()];
        let state = ScaleByFactoredRms::new().with_minimum_dimension_size_to_factor(2).initialize(&parameters).unwrap();
        assert_eq!(state.row_second_moments(), &vec![Array::vector(vec![0.0f32, 0.0]).unwrap()]);
        assert_eq!(state.column_second_moments(), &vec![Array::vector(vec![0.0f32, 0.0, 0.0]).unwrap()]);
        assert_eq!(state.second_moments(), &vec![Array::vector(vec![0.0f32]).unwrap()]);
    }

    #[test]
    fn test_scale_by_factored_rms_initialize_invalid_parameter_type() {
        let parameters = vec![Array::vector(vec![1i32, 2]).unwrap()];
        assert!(matches!(
            ScaleByFactoredRms::new().initialize(&parameters),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "expected the parameter at `$[0]` to be a signed floating-point array but got `i32[2]`",
        ));
    }

    #[test]
    fn test_scale_by_factored_rms_initialize_dynamic_shape() {
        assert!(matches!(
            ScaleByFactoredRms::new().initialize(&dynamic_matrix()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`ScaleByFactoredRms` requires static shapes but got `f32[n, 2]` at `$`",
        ));
    }

    #[test]
    fn test_scale_by_factored_rms_update() {
        // A vector needs full second moments. The first decay is `1 − 1^(−0.8) = 0`, so `v = 2² = 4` and the update is
        // `2 · 4^(−1/2)`. At the second step, `β = 1 − 2^(−0.8)` gives `v = β · 4 + (1 − β) · 1`.
        let factored = ScaleByFactoredRms::new();
        let decay = 1.0f32 - 2.0f32.powf(-0.8);
        let second_moment = decay * 4.0 + (1.0 - decay) * 1.0;
        assert_eq!(
            vector_updates(&factored, &[0.0], &[&[2.0], &[1.0]]),
            vec![vec![1.0], vec![second_moment.sqrt().recip()]],
        );

        // On the first step, squaring `[[1, 1, 1], [2, 2, 2]]` gives row means `[1, 4]` and column means
        // `[2.5, 2.5, 2.5]`. The row means average to `2.5`, which cancels the column factor.
        let factored = factored.with_minimum_dimension_size_to_factor(2);
        let gradients = vec![Array::matrix(2, 3, vec![1.0f32, 1.0, 1.0, 2.0, 2.0, 2.0]).unwrap()];
        let state = factored.initialize(&gradients).unwrap();
        let (updates, state) = factored.update(gradients.clone(), state, &gradients, &UpdateArguments::new()).unwrap();
        assert_parity(&[updates[0].elements::<f32>().unwrap()], &[[1.0; 6]]);
        assert_eq!(state.row_second_moments(), &vec![Array::vector(vec![1.0f32, 4.0]).unwrap()]);
        assert_eq!(state.count(), &Array::scalar(1i32).unwrap());
    }

    #[test]
    fn test_scale_by_factored_rms_update_dynamic_shape() {
        // Without factoring, the statistic can inherit the dynamic extent directly from the parameter.
        let parameter = dynamic_matrix();
        let factored = ScaleByFactoredRms::new().with_factored(false);
        let state = factored.initialize(&parameter).unwrap();
        assert_eq!(state.second_moments().r#type(), parameter.r#type());

        let (update, state) = factored.update(parameter.clone(), state, &parameter, &UpdateArguments::new()).unwrap();
        assert_eq!(update.r#type(), parameter.r#type());
        assert_eq!(state.second_moments().r#type(), parameter.r#type());
    }

    #[test]
    fn test_scale_by_factored_rms_update_tall_batches() {
        // Removing the largest axis (1) shifts the other factored axis from 2 to 1. Each matrix has constant rows,
        // so its row energy cancels in the normalized gradient. Different magnitudes distinguish the batch means.
        let optimizer = ScaleByFactoredRms::new().with_minimum_dimension_size_to_factor(2);
        let gradient = Array::from_elements(
            ArrayType::new_static(DataType::F32, [2, 3, 2]),
            &[1f32, 1.0, 2.0, 2.0, 3.0, 3.0, -4.0, -4.0, -5.0, -5.0, -6.0, -6.0],
        )
        .unwrap();
        let state = optimizer.initialize(&gradient).unwrap();
        let (update, state) = optimizer.update(gradient.clone(), state, &gradient, &UpdateArguments::new()).unwrap();
        assert_parity(
            &[update.elements::<f32>().unwrap()],
            &[[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]],
        );
        assert_eq!(
            state.column_second_moments(),
            &Array::matrix(2, 3, vec![1f32, 4.0, 9.0, 16.0, 25.0, 36.0]).unwrap(),
        );
    }

    #[test]
    fn test_scale_by_factored_rms_update_sharded() {
        let factored = ScaleByFactoredRms::new().with_minimum_dimension_size_to_factor(2);

        // On square leaves, the last axis wins the tie. Sharding stays with the factor that retains that axis.
        for axis in [0, 1] {
            let gradient = sharded_matrix(axis);
            let state = factored.initialize(&gradient).unwrap();
            let row_type = state.row_second_moments().r#type().into_owned();
            let column_type = state.column_second_moments().r#type().into_owned();
            assert_eq!(row_type.sharding().unwrap().is_replicated(), axis == 1);
            assert_eq!(column_type.sharding().unwrap().is_replicated(), axis == 0);

            let (update, state) = factored.update(gradient.clone(), state, &gradient, &UpdateArguments::new()).unwrap();
            assert_eq!(update.r#type(), gradient.r#type());
            assert_eq!(state.row_second_moments().r#type().as_ref(), &row_type);
            assert_eq!(state.column_second_moments().r#type().as_ref(), &column_type);
        }
    }

    #[test]
    fn test_scale_by_factored_rms_update_mismatched_state() {
        let matrix = Array::matrix(2, 2, vec![1f32; 4]).unwrap();
        let state = ScaleByFactoredRms::new().initialize(&matrix).unwrap();
        let factored = ScaleByFactoredRms::new().with_minimum_dimension_size_to_factor(2);
        assert!(matches!(
            factored.update(matrix.clone(), state, &matrix, &UpdateArguments::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "the second moments of `ScaleByFactoredRms` do not match the factoring at `$`",
        ));
    }

    #[test]
    fn test_scale_by_factored_rms_update_invalid_statistic_type() {
        let factored = ScaleByFactoredRms::new().with_minimum_dimension_size_to_factor(2);
        let parameters = vec![Array::matrix(2, 2, vec![1f32; 4]).unwrap()];
        let mut state = factored.initialize(&parameters).unwrap();
        state.row_second_moments[0] = Array::vector(vec![0i32; 2]).unwrap();
        assert!(matches!(
            factored.update(parameters.clone(), state, &parameters, &UpdateArguments::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `row_second_moments` at `$[0]` to be a signed floating-point array but \
                               got `i32[2]`",
        ));
    }

    #[test]
    fn test_scale_by_factored_rms_update_extreme_magnitudes() {
        // Dividing the first row's energy by the mean would round its ratio to zero before taking the root.
        let factored = ScaleByFactoredRms::new().with_minimum_dimension_size_to_factor(2);
        let gradient = Array::matrix(2, 2, vec![0f32, 0.0, 1e8, 1e8]).unwrap();
        let state = factored.initialize(&gradient).unwrap();
        let (update, _) = factored.update(gradient.clone(), state, &gradient, &UpdateArguments::new()).unwrap();
        assert_parity(&[update.elements::<f32>().unwrap()], &[[0.0, 0.0, 1.0, 1.0]]);

        // The weight `2⁻²⁵` is lost in a subtraction from one in `f32`.
        let unregularized = factored.clone().with_epsilon(0.0).unwrap();
        let optimizer = unregularized.clone().with_decay_rate(25.0).unwrap();
        let updates = vector_updates(&optimizer, &[0.0], &[&[0.0], &[1.0]]);
        assert_parity(&updates, &[[0.0], [2f32.powf(12.5)]]);

        // The weight `2⁻¹⁶⁰` does not fit in `f32` at all.
        let optimizer = unregularized.clone().with_decay_rate(160.0).unwrap();
        let zero = Array::scalar(0f64).unwrap();
        let state = optimizer.initialize(&zero).unwrap();
        let (_, state) = optimizer.update(zero.clone(), state, &zero, &UpdateArguments::new()).unwrap();
        let (update, _) =
            optimizer.update(Array::scalar(1f64).unwrap(), state, &zero, &UpdateArguments::new()).unwrap();
        assert_eq!(update, Array::scalar(2f64.powi(80)).unwrap());

        // The square 1e40 overflows in f32, but the contribution 1e40 / 32 fits.
        let optimizer = unregularized.with_decay_rate(5.0).unwrap();
        let updates = vector_updates(&optimizer, &[0.0], &[&[0.0], &[1e20]]);
        assert_parity(&updates, &[[0.0], [32f32.sqrt()]]);

        // Each square and row mean is about `1.69e38`, but the unscaled sum of three squares overflows.
        let gradient = Array::matrix(2, 3, vec![1.3e19f32; 6]).unwrap();
        let state = factored.initialize(&gradient).unwrap();
        let (update, state) = factored.update(gradient.clone(), state, &gradient, &UpdateArguments::new()).unwrap();
        assert_parity(&[update.elements::<f32>().unwrap()], &[[1f32; 6]]);
        assert_parity(&[state.row_second_moments().elements::<f32>().unwrap()], &[[1.69e38f32; 2]]);
    }

    #[test]
    fn test_scale_by_factored_rms_update_derivative_at_zero() {
        // At zero all three means equal ε. The update has slope 1 / √ε even when the derivative of 1 / √ε
        // with respect to a statistic would overflow.
        let factored = ScaleByFactoredRms::new().with_minimum_dimension_size_to_factor(2).with_epsilon(1e-40).unwrap();
        let derivative = differentiate_at(Array::matrix(2, 2, vec![0f32; 4]).unwrap())
            .gradient(|gradient| {
                let state = factored.initialize(&gradient).unwrap();
                let (update, _) = factored.update(gradient.clone(), state, &gradient, &UpdateArguments::new()).unwrap();
                update.reduce(&[0, 1], ReductionKind::Sum)
            })
            .unwrap();
        for value in derivative.elements::<f32>().unwrap() {
            assert!((value * 1e-40f32.sqrt() - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn test_scale_by_factored_rms_update_with_step_offset() {
        // A delay of two steps keeps the decay at zero through step three. Step four is the first to use the previous
        // estimate, with weight `0.5`.
        let factored = ScaleByFactoredRms::new().with_decay_rate(1.0).unwrap().with_step_offset(2);
        assert_eq!(
            vector_updates(&factored, &[0.0], &[&[3.0], &[1.0], &[2.0], &[1.0]]),
            vec![vec![1.0], vec![1.0], vec![1.0], vec![2.5f32.sqrt().recip()]],
        );
    }

    #[test]
    fn test_scale_by_factored_rms_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.scale_by_factored_rms(factored=True, decay_rate=0.8, step_offset=0,
        // min_dim_size_to_factor=2, epsilon=1e-3)`.
        const SCALE_BY_FACTORED_RMS: [[f32; 9]; 4] = [
            [0.95346254, -0.98772955, 0.9944903, 1.6524092, -0.405142, 0.65414625, -0.68216753, 1.1150374, -1.0802103],
            [-0.6111948, 1.0765979, 0.47113204, 0.8615747, 1.1057113, -1.1032714, 0.34659514, -0.5930755, 0.7766938],
            [1.469096, -0.52632004, -0.9603686, -0.67311543, 0.18144874, 1.2907703, 0.9683356, 1.2529438, -0.2475849],
            [0.9821226, 0.83927125, -1.324744, 0.42305085, -1.2132334, 0.17314175, -1.4769696, 0.6275085, 0.8059714],
        ];

        let optimizer = ScaleByFactoredRms::new().with_minimum_dimension_size_to_factor(2).with_epsilon(1e-3).unwrap();
        assert_parity(&parity_updates(&optimizer), &SCALE_BY_FACTORED_RMS);

        // Optax 9ecde04b: `optax.scale_by_factored_rms(factored=True, decay_rate=0.8, step_offset=0,
        // min_dim_size_to_factor=128, epsilon=1e-3)`.
        const SCALE_BY_FACTORED_RMS_UNFACTORED: [[f32; 9]; 4] = [
            [0.95346254, -0.98772955, 0.9944903, 0.99688953, -0.95346254, 0.98772955, -0.9944903, 0.998006, -0.9986141],
            [-0.6111948, 1.0765979, 0.47113204, 0.6591008, 1.257136, -1.2064737, 0.47113204, -0.5538771, 0.73853457],
            [1.469096, -0.52632004, -0.9603686, -0.59478176, 0.26820537, 1.1666507, 1.0888884, 1.057407, -0.27126348],
            [0.9821226, 0.83927125, -1.324744, 0.4649932, -1.2993433, 0.15744208, -1.4058808, 0.6046225, 0.8621257],
        ];

        let optimizer = ScaleByFactoredRms::new().with_epsilon(1e-3).unwrap();
        assert_parity(&parity_updates(&optimizer), &SCALE_BY_FACTORED_RMS_UNFACTORED);
    }

    #[test]
    fn test_scale_by_sm3_new() {
        let sm3 = ScaleBySm3::new();
        assert_eq!((sm3.beta1(), sm3.beta2(), sm3.epsilon()), (0.9, 1.0, 1e-8));
        assert_eq!(ScaleBySm3::default(), sm3);
    }

    check_optimizer_builders! {
        let sm3 = ScaleBySm3::new();
        test_scale_by_sm3_with_beta1 => assert_eq!(sm3.with_beta1(0.5).unwrap().beta1(), 0.5);
        test_scale_by_sm3_with_beta2 => assert_eq!(sm3.with_beta2(0.5).unwrap().beta2(), 0.5);
        test_scale_by_sm3_with_beta2_invalid => assert!(matches!(
            sm3.with_beta2(1.5),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`beta2` must be in `[0, 1]` but got `1.5`",
        ));
        test_scale_by_sm3_with_epsilon => assert_eq!(sm3.with_epsilon(0.0).unwrap().epsilon(), 0.0);
    }

    #[test]
    fn test_scale_by_sm3_initialize() {
        let parameters = vec![Array::matrix(2, 3, vec![1.0f64; 6]).unwrap()];
        let state = ScaleBySm3::new().initialize(&parameters).unwrap();
        assert_eq!(state.accumulators(), &vec![Array::vector(vec![0.0f64; 5]).unwrap()]);
        assert_eq!(
            state.named_parameters().map(|(path, _)| path.to_string()).collect::<Vec<_>>(),
            vec!["$.accumulators[0]", "$.momenta[0]"],
        );
        assert!(matches!(
            Optimizer::<Array>::initialize(&ScaleBySm3::new(), &vec![Array::scalar(1.0f32).unwrap()]),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`ScaleBySm3` requires leaves of rank 1 or higher but got rank 0 at `$[0]`",
        ));
    }

    #[test]
    fn test_scale_by_sm3_initialize_dynamic_shape() {
        assert!(matches!(
            ScaleBySm3::new().initialize(&dynamic_matrix()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`ScaleBySm3` requires static shapes but got `f32[n, 2]` at `$`",
        ));
    }

    #[test]
    fn test_scale_by_sm3_update() {
        // With `β₁ = 0.5`, `β₂ = 1` and `ε = 0`, the gradient `[2, 0]` gives `v = [4, 0]` and `u = [1, 0]`. The zero
        // estimate contributes zero even without an offset, so momentum starts at `[0.5, 0]`. The next gradient
        // `[1, 3]` gives `v = [5, 9]` and `u = [1 / √5, 3 / √9]`.
        let sm3 = ScaleBySm3::new().with_beta1(0.5).unwrap().with_epsilon(0.0).unwrap();
        let second = [5.0f32.sqrt().recip() * 1.0, 9.0f32.sqrt().recip() * 3.0];
        assert_eq!(
            vector_updates(&sm3, &[0.0, 0.0], &[&[2.0, 0.0], &[1.0, 3.0]]),
            vec![vec![0.5, 0.0], vec![0.5 * second[0] + 0.5 * 0.5, 0.5 * second[1] + 0.5 * 0.0]],
        );

        // For this matrix, the accumulator vector holds the row maxima `[4, 16]` of `v = g²` followed by the column
        // maxima `[9, 16]`.
        let gradients = vec![Array::matrix(2, 2, vec![1.0f32, 2.0, 3.0, 4.0]).unwrap()];
        let state = sm3.initialize(&gradients).unwrap();
        let (updates, state) = sm3.update(gradients.clone(), state, &gradients, &UpdateArguments::new()).unwrap();
        assert_eq!(state.accumulators(), &vec![Array::vector(vec![4.0f32, 16.0, 9.0, 16.0]).unwrap()]);
        assert_eq!(state.momenta(), &updates);
    }

    #[test]
    fn test_scale_by_sm3_update_rank_three() {
        let sm3 = ScaleBySm3::new();
        let gradient =
            Array::from_elements(ArrayType::new_static(DataType::F32, [2, 1, 2]), &[1f32, 2.0, 3.0, 4.0]).unwrap();
        let state = sm3.initialize(&gradient).unwrap();
        let (_, state) = sm3.update(gradient.clone(), state, &gradient, &UpdateArguments::new()).unwrap();
        assert_eq!(state.accumulators(), &Array::vector(vec![4f32, 16.0, 16.0, 9.0, 16.0]).unwrap());
    }

    #[test]
    fn test_scale_by_sm3_update_sharded() {
        let sm3 = ScaleBySm3::new();
        let gradient = sharded_matrix(0);
        let state = sm3.initialize(&gradient).unwrap();
        let accumulator_type = state.accumulators().r#type().into_owned();
        assert!(accumulator_type.sharding().unwrap().is_replicated());

        let (update, state) = sm3.update(gradient.clone(), state, &gradient, &UpdateArguments::new()).unwrap();
        assert_eq!(update.r#type(), gradient.r#type());
        assert_eq!(state.accumulators().r#type().as_ref(), &accumulator_type);
    }

    #[test]
    fn test_scale_by_sm3_update_zero_derivative() {
        // At zero a positive offset gives slope 1 / √ε. With no offset the singular case uses the zero convention.
        for (epsilon, expected) in [(0.25, 2f32), (0.0, 0f32)] {
            let sm3 = ScaleBySm3::new().with_beta1(0.0).unwrap().with_epsilon(epsilon).unwrap();
            let derivative = differentiate_at(Array::scalar(0f32).unwrap())
                .gradient(|gradient| {
                    let gradient = gradient.reshape([1])?;
                    let state = sm3.initialize(&gradient).unwrap();
                    let (update, _) = sm3.update(gradient.clone(), state, &gradient, &UpdateArguments::new()).unwrap();
                    update.reshape(Shape::scalar())
                })
                .unwrap();
            assert_eq!(derivative, Array::scalar(expected).unwrap());
        }
    }

    #[test]
    fn test_scale_by_sm3_update_mismatched_state() {
        let sm3 = ScaleBySm3::new();
        let vector = Array::vector(vec![1f32, 2.0]).unwrap();
        let mut state = sm3.initialize(&vector).unwrap();
        state.accumulators = Array::vector(vec![0f32; 3]).unwrap();
        assert!(matches!(
            sm3.update(vector.clone(), state, &vector, &UpdateArguments::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "the SM3 accumulator length does not match the sum of the extents at `$`",
        ));
    }

    #[test]
    fn test_scale_by_sm3_update_rank_zero() {
        let sm3 = ScaleBySm3::new();
        // Restored state can contain a scalar with matching paths and shapes. It still has no accumulator axes.
        let scalar = Array::scalar(1.0f32).unwrap();
        let state = ScaleBySm3State {
            accumulators: Array::vector(Vec::<f32>::new()).unwrap(),
            momenta: scalar.clone(),
            leaf: PhantomData,
        };
        assert!(matches!(
            sm3.update(scalar.clone(), state, &scalar, &UpdateArguments::new()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`ScaleBySm3` requires leaves of rank 1 or higher but got rank 0 at `$`",
        ));
    }

    #[test]
    fn test_scale_by_sm3_update_invalid_statistic_type() {
        let sm3 = ScaleBySm3::new();
        let parameters = vec![Array::vector(vec![1f32, 2.0]).unwrap()];
        let mut state = sm3.initialize(&parameters).unwrap();
        state.accumulators[0] = Array::vector(vec![0i32; 2]).unwrap();
        assert!(matches!(
            sm3.update(parameters.clone(), state, &parameters, &UpdateArguments::new()),
            Err(OptimizerError::StructureMismatch { message })
                if message == "expected `accumulators` at `$[0]` to be a signed floating-point array but got `i32[2]`",
        ));
    }

    #[test]
    fn test_scale_by_sm3_update_reference_trajectory() {
        // Optax 9ecde04b: `optax.scale_by_sm3(b1=0.8, b2=0.95, eps=1e-3)`.
        const SCALE_BY_SM3: [[f32; 9]; 4] = [
            [
                0.5163978,
                -0.73029673,
                0.8090398,
                0.84327406,
                -0.5163978,
                0.73029673,
                -0.8090398,
                0.86066294,
                -0.87057155,
            ],
            [
                0.16311821,
                0.059919238,
                0.9104125,
                1.0631336,
                0.11110428,
                -0.036683083,
                -0.43757483,
                0.36056235,
                -0.24671248,
            ],
            [0.900612, -0.20456749, 0.26756197, 0.5676013, 0.17248935, 0.5294011, 0.084394336, 0.82560164, -0.327659],
            [1.1729221, 0.19150463, -0.39214313, 0.6286038, -0.23684613, 0.48699185, -0.5290771, 0.9235357, 0.10345769],
        ];

        let optimizer =
            ScaleBySm3::new().with_beta1(0.8).unwrap().with_beta2(0.95).unwrap().with_epsilon(1e-3).unwrap();
        assert_parity(&parity_updates(&optimizer), &SCALE_BY_SM3);
    }
}
