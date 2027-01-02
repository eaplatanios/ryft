//! Limit the size of an update without keeping any state. In a [`Chain`](crate::Chain), clip before momentum to keep a
//! large gradient out of the accumulator, or clip last to bound the step applied to the parameters.
//!
//! Use [`ClipByGlobalNorm`] to preserve the direction of the whole update. [`ClipByBlockRms`] rescales the update for
//! each parameter independently, while [`Clip`] can change individual elements. [`AdaptiveGradientClip`] uses the
//! parameters to set a separate limit for each unit, such as an output channel.

use ryft_core::{ArrayType, CollectiveAxes, Div, Mul, Parameterized, ReductionKind, Typed};

use crate::transformations::normalization::{
    normalization_factors, scale_normalized_updates, scaled_global_norm, scaled_norm, split_coefficient, split_scale,
};
use crate::{
    Optimizer, OptimizerError, OptimizerValue, OptimizerValueExtension, UpdateContext, map_validated_updates,
    validate_non_negative, validate_parameters, validate_positive,
};

/// Bounds the global L2 norm by `c`. A large update to one parameter can therefore shrink the updates to all others.
///
/// The global norm `‖g‖` is the square root of the sum of squared elements across all arrays in the update `g`. The
/// update passes through unchanged if `‖g‖ < c`. Otherwise, the result is `(g / ‖g‖) · c`. An empty structure passes
/// through unchanged.
///
/// The sum accumulates in `f64` if any update uses `f64` and in `f32` otherwise. Each update keeps its data type.
///
/// Inside a [shard map](ryft_core::shard_map()), the arrays are local shards. Use [`Self::with_mesh_axes`] to clip
/// across devices that hold different parts of the same update. By default, each device clips its own arrays.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipByGlobalNorm {
    /// Positive, finite bound on the global norm.
    maximum_norm: f64,

    /// Manual mesh axes across which the updates share a clipping factor.
    mesh_axes: CollectiveAxes,
}

impl ClipByGlobalNorm {
    /// Limits the global L2 norm of the updates to `maximum_norm`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `maximum_norm` is non-positive or non-finite.
    #[inline]
    pub fn new(maximum_norm: f64) -> Result<Self, OptimizerError> {
        validate_positive("maximum_norm", maximum_norm)?;
        Ok(Self { maximum_norm, mesh_axes: CollectiveAxes::default() })
    }

    /// Shares the clipping factor across the selected manual mesh axes. For example, use
    /// `ClipByGlobalNorm::new(6.5)?.with_mesh_axes(["model"])?` when the model is split across `model`.
    /// Passing an empty list restores local clipping.
    ///
    /// Each gradient contributes once along axes where it is replicated. Along each selected axis where its type
    /// [varies](ryft_core::Sharding::varying_manual_axes), the devices must hold disjoint slices of that gradient.
    /// Combine partial gradients from different data batches before clipping. An update with gradients requires
    /// each selected axis to be bound by a shard map with manual variation checking enabled.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] for an empty or repeated axis name.
    pub fn with_mesh_axes(mut self, mesh_axes: impl Into<CollectiveAxes>) -> Result<Self, OptimizerError> {
        let axes = mesh_axes.into();
        for (index, name) in axes.names().iter().enumerate() {
            if name.is_empty() {
                return Err(OptimizerError::InvalidConfiguration {
                    message: "clipping mesh axis names must not be empty".to_string(),
                });
            }

            if axes.names()[..index].contains(name) {
                return Err(OptimizerError::InvalidConfiguration {
                    message: format!("clipping mesh axis `{name}` appears more than once"),
                });
            }
        }

        self.mesh_axes = axes;

        Ok(self)
    }

    /// Returns the upper bound on the global L2 norm.
    #[inline]
    pub fn maximum_norm(&self) -> f64 {
        self.maximum_norm
    }

    /// Returns the manual mesh axes that share a clipping factor, in reduction order.
    #[inline]
    pub fn mesh_axes(&self) -> &[String] {
        self.mesh_axes.names()
    }

    /// Clips the validated gradients together before computing momentum.
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        gradients: S,
    ) -> Result<S, OptimizerError> {
        let Some((scale, norm)) = scaled_global_norm(&gradients, self.mesh_axes())? else {
            return Ok(gradients);
        };

        // A positive maximum norm can round to zero in statistic precision. Keep a zero update unchanged.
        let zero = norm.equal(&norm.fill_like(0f64)?)?;
        let bound = norm.fill_like(self.maximum_norm)?;
        let unclipped = zero.or(&norm.less_than(&Div::div(&bound, &scale)?)?)?;
        let one = norm.fill_like(1f64)?;
        let norm = unclipped.select(&one, &norm)?;
        let (divisor, multiplier, extra) = normalization_factors(&scale, &norm, self.maximum_norm)?;
        let divisor = unclipped.select(&one, &divisor)?;
        let multiplier = unclipped.select(&one, &multiplier)?;
        let extra = extra.map(|extra| unclipped.select(&one, &extra)).transpose()?;
        let updates = scale_normalized_updates(gradients, &divisor, &multiplier, extra.as_ref())?;

        Ok(updates)
    }
}

impl<P: OptimizerValue> Optimizer<P> for ClipByGlobalNorm {
    type State<S: Parameterized<P>> = ();

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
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
        validate_parameters(&gradients, parameters)?;
        Ok((self.apply_to_validated(gradients)?, state))
    }
}

/// Clamps every update element to `[-δ, δ]`. A large element has no effect on its neighbors, so clipping can change the
/// direction of the update.
#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    /// Maximum absolute value `δ` of each element.
    maximum_delta: f64,
}

impl Clip {
    /// Clamps each update element to `[-maximum_delta, maximum_delta]`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `maximum_delta` is negative or non-finite.
    #[inline]
    pub fn new(maximum_delta: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("maximum_delta", maximum_delta)?;
        Ok(Self { maximum_delta })
    }

    /// Returns the maximum absolute value of an update element.
    #[inline]
    pub fn maximum_delta(&self) -> f64 {
        self.maximum_delta
    }
}

impl<P: OptimizerValue> Optimizer<P> for Clip {
    type State<S: Parameterized<P>> = ();

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;
        validate_parameters(&gradients, parameters)?;
        map_validated_updates(parameters, gradients, |update, _| {
            Ok(update
                .maximum(&update.fill_like(-self.maximum_delta)?)?
                .minimum(&update.fill_like(self.maximum_delta)?)?)
        })
        .map(|updates| (updates, state))
    }
}

/// Limits the root-mean-square of each update `u` to `τ`. The result is `u / max(1, rms(u) / τ)`. Only updates above
/// the threshold shrink, and each keeps its direction.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipByBlockRms {
    /// Upper bound `τ` on the root-mean-square of each update.
    threshold: f64,
}

impl ClipByBlockRms {
    /// Limits the root-mean-square of each update to `threshold`.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `threshold` is non-positive or non-finite.
    #[inline]
    pub fn new(threshold: f64) -> Result<Self, OptimizerError> {
        validate_positive("threshold", threshold)?;
        Ok(Self { threshold })
    }

    /// Returns the upper bound on the root-mean-square of each update.
    #[inline]
    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    /// Clips each validated update independently in its statistic precision.
    pub(crate) fn apply_to_validated<P: OptimizerValue, S: Parameterized<P>>(
        &self,
        parameters: &S,
        gradients: S,
    ) -> Result<S, OptimizerError> {
        map_validated_updates(parameters, gradients, |update, _| {
            let (scale, norm) = scaled_norm(update, &update.all_axes(), ReductionKind::Mean, 0.0)?;
            let norm = Mul::mul(&scale, &norm)?;
            let threshold = norm.fill_like(self.threshold)?;
            let unclipped = norm.less_than_or_equal(&threshold)?;
            let one = norm.fill_like(1f64)?;
            let denominator = unclipped.select(&one, &norm)?;
            let (divisor, multiplier) =
                if self.threshold > 1.0 { split_scale(&denominator, &threshold)? } else { (denominator, threshold) };
            Ok(Mul::mul(&update.div(&divisor)?, &unclipped.select(&one, &multiplier)?)?)
        })
    }
}

impl<P: OptimizerValue> Optimizer<P> for ClipByBlockRms {
    type State<S: Parameterized<P>> = ();

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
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
        validate_parameters(&gradients, parameters)?;
        Ok((self.apply_to_validated(parameters, gradients)?, state))
    }
}

/// Clips each unit of an update relative to the size of the corresponding parameter unit, following [Brock et al.
/// (2021)](https://arxiv.org/abs/2102.06171). For example, each column of a dense weight matrix can have its own limit.
///
/// For an update unit `g` and its parameter unit `θ`, the maximum L2 norm is `m = λ · max(‖θ‖, ε)`. The floor `ε`
/// defaults to `1e-3`, so even a zero parameter can receive an update. If `‖g‖ < m`, the unit passes through unchanged.
/// Otherwise, the result is `g · (m / max(‖g‖, 1e-6))`.
///
/// The reduction axes determine which elements form a unit. An update with at most one dimension of extent other than
/// `1` forms a single unit. For other rank-2 and rank-3 updates, the norm reduces axis `0`. For rank-4 and rank-5
/// convolution kernels, it reduces all axes except the last, giving one norm per output channel.
///
/// Axis inference treats a dynamic extent as non-unit even when its runtime value is one. Use [`Self::with_axes`]
/// to keep the same units across static and dynamic shapes. Without explicit axes, [`Optimizer::update`] returns
/// [`OptimizerError::InvalidConfiguration`] for ranks above 5 with more than one non-unit extent.
#[derive(Clone, Debug, PartialEq)]
pub struct AdaptiveGradientClip {
    /// Clipping ratio `λ` applied to the parameter norm after flooring it at `ε`.
    clipping: f64,

    /// Lower bound `ε` on each parameter norm when computing the clipping limit.
    epsilon: f64,

    /// Reduction axes shared by all parameters, or [`None`] to infer them from each shape.
    axes: Option<Vec<usize>>,
}

impl AdaptiveGradientClip {
    /// Sets the clipping ratio to `clipping` and the parameter norm floor to `1e-3`. Each shape determines its own
    /// reduction axes.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `clipping` is negative or non-finite.
    #[inline]
    pub fn new(clipping: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("clipping", clipping)?;
        Ok(Self { clipping, epsilon: 1e-3, axes: None })
    }

    /// Treats parameter norms below `epsilon` as `epsilon` when setting the clipping limit.
    ///
    /// # Errors
    ///
    /// Returns [`OptimizerError::InvalidConfiguration`] when `epsilon` is negative or non-finite.
    #[inline]
    pub fn with_epsilon(mut self, epsilon: f64) -> Result<Self, OptimizerError> {
        validate_non_negative("epsilon", epsilon)?;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Uses the same reduction axes for every parameter. For matrices, `vec![0]` clips each column independently and
    /// `vec![1]` clips each row independently. The axes must be valid for every parameter when the update runs.
    #[inline]
    pub fn with_axes(mut self, axes: Vec<usize>) -> Self {
        self.axes = Some(axes);
        self
    }

    /// Returns the ratio that multiplies the floored parameter norm to set the clipping limit.
    #[inline]
    pub fn clipping(&self) -> f64 {
        self.clipping
    }

    /// Returns the lower bound on the parameter norm used to set the clipping limit.
    #[inline]
    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    /// Returns the explicit reduction axes, or [`None`] to infer the axes from each shape.
    #[inline]
    pub fn axes(&self) -> Option<&[usize]> {
        self.axes.as_deref()
    }

    /// Returns the axes within each unit, using only statically known extents to recognize a vector.
    fn reduction_axes<P: Typed<Type = ArrayType>>(&self, value: &P) -> Result<Vec<usize>, OptimizerError> {
        if let Some(axes) = &self.axes {
            return Ok(axes.clone());
        }

        let r#type = value.r#type();
        let rank = r#type.rank();
        let non_unit_axes = (0..rank).filter(|&axis| r#type.dimension(axis).value() != Some(1)).count();
        match rank {
            _ if non_unit_axes <= 1 => Ok((0..rank).collect()),
            2 | 3 => Ok(vec![0]),
            4 | 5 => Ok((0..rank - 1).collect()),
            _ => Err(OptimizerError::InvalidConfiguration {
                message: format!(
                    "`AdaptiveGradientClip` requires explicit axes for a rank-{rank} update with more than one \
                     non-unit dimension",
                ),
            }),
        }
    }
}

impl<P: OptimizerValue> Optimizer<P> for AdaptiveGradientClip {
    type State<S: Parameterized<P>> = ();

    #[inline]
    fn initialize<S: Parameterized<P>>(&self, parameters: &S) -> Result<Self::State<S>, OptimizerError> {
        let _ = parameters;
        Ok(())
    }

    fn transform<S: Parameterized<P>>(
        &self,
        context: &UpdateContext<'_, P, S>,
        parameters: &S,
        gradients: S,
        state: Self::State<S>,
    ) -> Result<(S, Self::State<S>), OptimizerError> {
        let _ = context;
        validate_parameters(&gradients, parameters)?;
        map_validated_updates(parameters, gradients, |update, parameter| {
            let axes = self.reduction_axes(update)?;
            let parameter = parameter.convert_to(update.r#type().data_type())?;
            let (parameter_scale, parameter_norm) = scaled_norm(&parameter, &axes, ReductionKind::Sum, self.epsilon)?;
            let (update_scale, update_norm) = scaled_norm(update, &axes, ReductionKind::Sum, 0.0)?;
            let (parameter_scale, coefficient) = split_coefficient(parameter_scale, self.clipping)?;
            let limit = Mul::mul(&parameter_norm, &coefficient)?;

            // Compare norms in common units, without constructing either potentially overflowing norm. The denominator
            // floor applies only to the clipped update, so it must not change this comparison.
            let common = parameter_scale.maximum(&update_scale)?;
            let magnitude = Mul::mul(&update_norm, &Div::div(&update_scale, &common)?)?;
            let bound = Mul::mul(&limit, &Div::div(&parameter_scale, &common)?)?;
            let unclipped = magnitude.less_than(&bound)?;

            // Compute both factors per unit. Broadcast them only for the final division and multiplication.
            let floor = update_scale.fill_like(1e-6f64)?;
            let floored = update_norm.less_than(&Div::div(&floor, &update_scale)?)?;
            let one = update_norm.fill_like(1f64)?;
            let denominator = floored.select(&one, &update_norm)?;
            let (divisor, multiplier) = split_scale(&floored.select(&floor, &update_scale)?, &parameter_scale)?;
            let multiplier = Mul::mul(&multiplier, &Div::div(&limit, &denominator)?)?;
            let kept_axes = (0..update.r#type().rank()).filter(|axis| !axes.contains(axis)).collect::<Vec<_>>();
            let divisor = unclipped.select(&one, &divisor)?.broadcast_like(update, &kept_axes)?;
            let multiplier = unclipped.select(&one, &multiplier)?.broadcast_like(update, &kept_axes)?;
            Ok(Mul::mul(&update.div(&divisor)?, &multiplier)?)
        })
        .map(|updates| (updates, state))
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Array, ArrayIrOperation, ArrayIrValue, DataType, EagerContext, LogicalMesh, MeshAxis, MeshAxisType,
        ProgramError, ShardMap, ShardMapError, ShardMapOptions, Sharding, ShardingDimension, bf16, differentiate_at,
    };

    use crate::tests::{assert_parity, parity_updates, vector_updates};

    use super::*;

    /// Clips vector gradients on the reference backend, returning the assembled values with the input shardings.
    fn clip_on_mesh(
        clip: &ClipByGlobalNorm,
        mesh: &LogicalMesh,
        inputs: &[(&[f32], &[&str])],
        options: ShardMapOptions,
    ) -> Result<Vec<Vec<f32>>, ShardMapError> {
        let context = EagerContext::<ArrayIrValue<Array>, ArrayIrOperation<Array>>::new();
        let mut gradients = Vec::new();
        let mut shardings = Vec::new();
        for &(values, axes) in inputs {
            gradients.push(Array::vector(values.to_vec()).unwrap());
            let dimension = if axes.is_empty() {
                ShardingDimension::replicated()
            } else {
                ShardingDimension::sharded(axes.iter().copied())
            };
            shardings.push(Sharding::new(mesh.clone(), vec![dimension]).unwrap());
        }

        let updates = context.shard_map(
            |_, local| Ok(clip.update(&local, local.clone(), ())?.0),
            gradients,
            mesh.clone(),
            shardings.clone(),
            shardings,
            options,
        )?;
        Ok(updates.iter().map(|update| update.elements::<f32>().unwrap()).collect())
    }

    #[test]
    fn test_clip_by_global_norm_new() {
        assert_eq!(ClipByGlobalNorm::new(2.5).unwrap().maximum_norm(), 2.5);
        assert!(matches!(
            ClipByGlobalNorm::new(0.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`maximum_norm` must be positive and finite but got `0`",
        ));
        assert!(matches!(
            ClipByGlobalNorm::new(f64::INFINITY),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`maximum_norm` must be positive and finite but got `inf`",
        ));
    }

    #[test]
    fn test_clip_by_global_norm_with_mesh_axes() {
        let clip = ClipByGlobalNorm::new(1.0).unwrap();
        assert!(clip.mesh_axes().is_empty());
        let distributed = clip.clone().with_mesh_axes(["y", "x"]).unwrap();
        assert_eq!(distributed.mesh_axes(), ["y", "x"]);
        assert_eq!(distributed.with_mesh_axes([]).unwrap(), clip);
        assert!(matches!(
            clip.clone().with_mesh_axes([""]),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "clipping mesh axis names must not be empty",
        ));
        assert!(matches!(
            clip.with_mesh_axes(["x", "x"]),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "clipping mesh axis `x` appears more than once",
        ));
    }

    #[test]
    fn test_clip_by_global_norm_update() {
        // The global norm of these gradients is `5`.
        let gradients = (Array::vector(vec![3.0f32, 0.0]).unwrap(), Array::scalar(bf16::from_f32(4.0)).unwrap());

        // Gradients below the maximum norm are returned unchanged.
        let clip = ClipByGlobalNorm::new(10.0).unwrap();
        assert_eq!(clip.update(&gradients, gradients.clone(), ()), Ok((gradients.clone(), ())));

        // Gradients above the maximum norm are rescaled to it.
        let clip = ClipByGlobalNorm::new(2.5).unwrap();
        let expected = (Array::vector(vec![1.5f32, 0.0]).unwrap(), Array::scalar(bf16::from_f32(2.0)).unwrap());
        assert_eq!(clip.update(&gradients, gradients.clone(), ()), Ok((expected, ())));

        let clip = ClipByGlobalNorm::new(0.5).unwrap();
        assert_eq!(vector_updates(&clip, &[0.0], &[&[0.3]]), vec![vec![0.3]]);

        // A structure without leaves has no global norm and keeps its nesting.
        let empty = vec![Vec::<Array>::new()];
        assert_eq!(clip.update(&empty, empty.clone(), ()), Ok((empty, ())));
    }

    #[test]
    fn test_clip_by_global_norm_update_on_mesh() {
        let clip = ClipByGlobalNorm::new(6.5).unwrap().with_mesh_axes(["x"]).unwrap();
        let first = &[3.0, 0.0, 0.0, 4.0][..];
        let second = &[0.0, 12.0][..];
        let expected = vec![vec![1.5, 0.0, 0.0, 2.0], vec![0.0, 6.0]];
        for size in [1, 2] {
            let mesh = LogicalMesh::new(vec![MeshAxis::new("x", size, MeshAxisType::Manual).unwrap()]).unwrap();
            // The same logical gradients have norm 13 under every combination of partitioning and replication.
            let split = &["x"][..];
            for (left, right) in [(split, split), (split, &[]), (&[], split), (&[], &[])] {
                let inputs = [(first, left), (second, right)];
                assert_eq!(clip_on_mesh(&clip, &mesh, &inputs, ShardMapOptions::new()).unwrap(), expected);
            }
        }
    }

    #[test]
    fn test_clip_by_global_norm_update_multiple_mesh_axes() {
        let mesh = LogicalMesh::new(vec![
            MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap(),
            MeshAxis::new("y", 2, MeshAxisType::Manual).unwrap(),
        ])
        .unwrap();
        let clip = ClipByGlobalNorm::new(2.5).unwrap().with_mesh_axes(["x", "y"]).unwrap();
        let updates = clip_on_mesh(
            &clip,
            &mesh,
            &[(&[1.0], &[]), (&[0.0, 2.0], &["x"]), (&[2.0, 0.0], &["y"]), (&[0.0, 0.0, 0.0, 4.0], &["x", "y"])],
            ShardMapOptions::new(),
        )
        .unwrap();
        assert_eq!(updates, vec![vec![0.5], vec![0.0, 1.0], vec![1.0, 0.0], vec![0.0, 0.0, 0.0, 2.0]]);

        // With only x selected, the two y positions have independent norms of 5 and 10.
        let clip = ClipByGlobalNorm::new(5.0).unwrap().with_mesh_axes(["x"]).unwrap();
        let updates = clip_on_mesh(&clip, &mesh, &[(&[3.0, 6.0, 4.0, 8.0], &["x", "y"])], ShardMapOptions::new());
        assert_eq!(updates.unwrap(), vec![vec![3.0, 3.0, 4.0, 4.0]]);
    }

    #[test]
    fn test_clip_by_global_norm_update_mesh_extremes() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let clip = ClipByGlobalNorm::new(1.0).unwrap().with_mesh_axes("x").unwrap();
        let zeros = clip_on_mesh(&clip, &mesh, &[(&[0.0, 0.0], &["x"]), (&[0.0], &[])], ShardMapOptions::new());
        assert_eq!(zeros.unwrap(), vec![vec![0.0, 0.0], vec![0.0]]);

        // The first shard is zero and the norm of the second overflows f32.
        let values = [0.0, 0.0, 0.0, 0.0, f32::MAX, f32::MAX, f32::MAX, f32::MAX];
        let updates = clip_on_mesh(&clip, &mesh, &[(&values, &["x"])], ShardMapOptions::new());
        assert_eq!(updates.unwrap(), vec![vec![0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5]]);
    }

    #[test]
    fn test_clip_by_global_norm_update_local_and_unchecked_axes() {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Manual).unwrap()]).unwrap();
        let clip = ClipByGlobalNorm::new(4.0).unwrap();
        let inputs = [(&[3.0, 8.0][..], &["x"][..])];
        assert_eq!(clip_on_mesh(&clip, &mesh, &inputs, ShardMapOptions::new()).unwrap(), vec![vec![3.0, 4.0]]);

        let clip = clip.with_mesh_axes(["x"]).unwrap();
        let options = ShardMapOptions::new().with_check_manual_variation(false);
        let error = clip_on_mesh(&clip, &mesh, &inputs, options).unwrap_err();
        assert!(matches!(
            OptimizerError::from(ProgramError::from(error)),
            OptimizerError::InvalidConfiguration { message }
                if message == "global norm requires manual variation checking on mesh axis `x`",
        ));
    }

    #[test]
    fn test_clip_by_global_norm_update_zero_norm() {
        let zero = Array::scalar(0f32).unwrap();
        let clip = ClipByGlobalNorm::new(1.0).unwrap();
        let (update, derivative) = differentiate_at(zero.clone())
            .value_and_gradient(|gradient| Ok(clip.update(&gradient, gradient.clone(), ()).unwrap().0))
            .unwrap();
        assert_eq!(update, zero);
        assert_eq!(derivative, Array::scalar(1f32).unwrap());
    }

    #[test]
    fn test_clip_by_global_norm_update_large_gradients() {
        // The norm of these four gradients is twice the largest finite `f32`, but the normalized direction is exact.
        let clip = ClipByGlobalNorm::new(1.0).unwrap();
        let gradients = vec![Array::scalar(f32::MAX).unwrap(); 4];
        assert_eq!(clip.update(&gradients, gradients.clone(), ()), Ok((vec![Array::scalar(0.5f32).unwrap(); 4], ())));

        // Normalizing first would lose the small component before the clipping bound could restore its magnitude.
        let clip = ClipByGlobalNorm::new(2f64.powi(61)).unwrap();
        let mut gradient = [2f32.powi(60); 17];
        gradient[16] = 2f32.powi(-91);
        assert_eq!(vector_updates(&clip, &[0.0; 17], &[&gradient]), vec![gradient.map(|value| value * 0.5)]);
    }

    #[test]
    fn test_clip_by_global_norm_update_small_components() {
        // Each small square is half an ulp at one. Verify the bound in double precision for both input orders.
        let clip = ClipByGlobalNorm::new(1.0).unwrap();
        let mut gradient = [1.0 / 4096.0; 257];
        gradient[0] = 1.0;

        for _ in 0..2 {
            let updates = vector_updates(&clip, &[0.0; 257], &[&gradient]);
            let norm = updates[0].iter().map(|&value| f64::from(value).powi(2)).sum::<f64>().sqrt();
            assert!((norm - 1.0).abs() < 1e-6, "clipped norm was {norm}");
            gradient.reverse();
        }
    }

    #[test]
    fn test_clip_by_global_norm_update_f64() {
        // A single `f64` gradient makes the global norm accumulate in `f64`, and every update keeps its data type.
        let gradients = (Array::scalar(3.0f32).unwrap(), Array::scalar(4.0f64).unwrap());
        let clip = ClipByGlobalNorm::new(1.0).unwrap();
        let expected = (Array::scalar(0.6f32).unwrap(), Array::scalar(0.8f64).unwrap());
        assert_eq!(clip.update(&gradients, gradients.clone(), ()), Ok((expected, ())));
    }

    #[test]
    fn test_clip_by_global_norm_update_reference_values() {
        // The global norm exceeds the threshold of `0.5` at every step.
        const EXPECTED: [[f32; 9]; 4] = [
            [0.048795, -0.09759, 0.146385, 0.19518, -0.048795, 0.09759, -0.146385, 0.243975, -0.29277],
            [
                -0.034099717,
                0.17049858,
                0.06819943,
                0.13639887,
                0.20459831,
                -0.27279773,
                0.06819943,
                -0.13639887,
                0.238698,
            ],
            [
                0.19364919,
                -0.06454973,
                -0.12909946,
                -0.096824594,
                0.032274865,
                0.29047376,
                0.16137432,
                0.25819892,
                -0.06454973,
            ],
            [
                0.12700012,
                0.0952501,
                -0.22225022,
                0.06350006,
                -0.1905002,
                0.03175003,
                -0.28575027,
                0.12700012,
                0.1905002,
            ],
        ];

        assert_parity(&parity_updates(&ClipByGlobalNorm::new(0.5).unwrap()), &EXPECTED);
    }

    #[test]
    fn test_clip_new() {
        assert_eq!(Clip::new(0.5).unwrap().maximum_delta(), 0.5);
        assert!(matches!(
            Clip::new(-0.5),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`maximum_delta` must be finite and non-negative but got `-0.5`",
        ));
    }

    #[test]
    fn test_clip_update() {
        assert_eq!(
            vector_updates(&Clip::new(0.5).unwrap(), &[0.0, 0.0, 0.0], &[&[2.0, -1.0, 0.25]]),
            vec![vec![0.5, -0.5, 0.25]],
        );
    }

    #[test]
    fn test_clip_update_reference_values() {
        const EXPECTED: [[f32; 9]; 4] = [
            [0.1, -0.2, 0.25, 0.25, -0.1, 0.2, -0.25, 0.25, -0.25],
            [-0.05, 0.25, 0.1, 0.2, 0.25, -0.25, 0.1, -0.2, 0.25],
            [0.25, -0.1, -0.2, -0.15, 0.05, 0.25, 0.25, 0.25, -0.1],
            [0.2, 0.15, -0.25, 0.1, -0.25, 0.05, -0.25, 0.2, 0.25],
        ];

        assert_parity(&parity_updates(&Clip::new(0.25).unwrap()), &EXPECTED);
    }

    #[test]
    fn test_clip_by_block_rms_new() {
        assert_eq!(ClipByBlockRms::new(0.5).unwrap().threshold(), 0.5);
        assert!(matches!(
            ClipByBlockRms::new(0.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`threshold` must be positive and finite but got `0`",
        ));
    }

    #[test]
    fn test_clip_by_block_rms_update() {
        // The root mean square of `[3, 4]` is `√12.5`. A threshold of `1` divides the vector by `√12.5`, while `10`
        // leaves it unchanged.
        let gradients: [&[f32]; 1] = [&[3.0, 4.0]];
        assert_eq!(
            vector_updates(&ClipByBlockRms::new(1.0).unwrap(), &[0.0, 0.0], &gradients),
            vec![vec![3.0 / 12.5f32.sqrt(), 4.0 / 12.5f32.sqrt()]],
        );
        assert_eq!(vector_updates(&ClipByBlockRms::new(10.0).unwrap(), &[0.0, 0.0], &gradients), vec![vec![3.0, 4.0]]);

        // The RMS is `2⁹⁹`. A threshold half that size must halve even the smallest component.
        let clip = ClipByBlockRms::new(2f64.powi(98)).unwrap();
        let gradient = [2f32.powi(100), 2f32.powi(-100), 0.0, 0.0];
        assert_eq!(vector_updates(&clip, &[0.0; 4], &[&gradient]), vec![gradient.map(|value| value * 0.5)]);
    }

    #[test]
    fn test_clip_by_block_rms_update_reference_values() {
        const EXPECTED: [[f32; 9]; 4] = [
            [0.092582, -0.185164, 0.27774602, 0.20542105, -0.05135526, 0.10271052, -0.15406579, 0.2567763, -0.30813158],
            [-0.05, 0.25, 0.1, 0.14407206, 0.2161081, -0.2881441, 0.07203603, -0.14407206, 0.2521261],
            [
                0.27774605,
                -0.09258202,
                -0.18516403,
                -0.108347274,
                0.036115754,
                0.3250418,
                0.18057878,
                0.28892604,
                -0.07223151,
            ],
            [
                0.16107745,
                0.1208081,
                -0.28188553,
                0.07427814,
                -0.22283442,
                0.03713907,
                -0.3342516,
                0.14855628,
                0.22283442,
            ],
        ];

        assert_parity(&parity_updates(&ClipByBlockRms::new(0.2).unwrap()), &EXPECTED);
    }

    #[test]
    fn test_adaptive_gradient_clip_new() {
        let clip = AdaptiveGradientClip::new(0.5).unwrap();
        assert_eq!((clip.clipping(), clip.epsilon(), clip.axes()), (0.5, 1e-3, None));

        assert!(matches!(
            AdaptiveGradientClip::new(f64::NAN),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`clipping` must be finite and non-negative but got `NaN`",
        ));
    }

    #[test]
    fn test_adaptive_gradient_clip_with_epsilon() {
        // A zero parameter norm still allows an update of norm `clipping · epsilon`.
        let clip = AdaptiveGradientClip::new(0.5).unwrap().with_epsilon(0.25).unwrap();
        assert_eq!(vector_updates(&clip, &[0.0], &[&[-1.0]]), vec![vec![-0.125]]);
        assert!(matches!(
            clip.with_epsilon(-1.0),
            Err(OptimizerError::InvalidConfiguration { message })
                if message == "`epsilon` must be finite and non-negative but got `-1`",
        ));
    }

    #[test]
    fn test_adaptive_gradient_clip_with_axes() {
        // Reducing axis `1` gives one norm per row. Only the first row has a non-zero parameter norm.
        let clip = AdaptiveGradientClip::new(0.5).unwrap().with_epsilon(0.0).unwrap().with_axes(vec![1]);
        assert_eq!((clip.epsilon(), clip.axes()), (0.0, Some(&[1usize][..])));

        let parameters = Array::matrix(2, 2, vec![3f32, 4.0, 0.0, 0.0]).unwrap();
        let gradients = Array::matrix(2, 2, vec![6f32, 8.0, 1.0, 1.0]).unwrap();
        assert_eq!(
            clip.update(&parameters, gradients, ()),
            Ok((Array::matrix(2, 2, vec![1.5f32, 2.0, 0.0, 0.0]).unwrap(), ())),
        );
    }

    #[test]
    fn test_adaptive_gradient_clip_update() {
        // The vector `[3, 4]` has norm `5`, so the maximum update norm is `2.5`. The first update passes through and
        // the second is scaled by `2.5 / 10`.
        let clip = AdaptiveGradientClip::new(0.5).unwrap();
        assert_eq!(
            vector_updates(&clip, &[3.0, 4.0], &[&[0.0, 2.0], &[6.0, 8.0]]),
            vec![vec![0.0, 2.0], vec![6.0 * (2.5 / 10.0), 8.0 * (2.5 / 10.0)]],
        );
    }

    #[test]
    fn test_adaptive_gradient_clip_update_extreme_magnitudes() {
        let clip = AdaptiveGradientClip::new(1.0).unwrap().with_epsilon(0.0).unwrap();
        let largest = [f32::MAX; 4];
        assert_eq!(vector_updates(&clip, &[1.0; 4], &[&largest]), vec![[1.0; 4]]);
        assert_eq!(vector_updates(&clip, &largest, &[&largest]), vec![largest]);

        // Computing the ratio before applying it would round it to zero.
        assert_eq!(vector_updates(&clip, &[1e-30], &[&[1e20]]), vec![vec![1e-30]]);

        // The tiny parameter scale brings the clipping bound below the first gradient and above the second.
        let clip = AdaptiveGradientClip::new(f64::from(f32::MAX)).unwrap().with_epsilon(0.0).unwrap();
        let bound = (2.0 * f64::from(1e-30f32) * f64::from(f32::MAX)) as f32;
        assert_eq!(
            vector_updates(&clip, &[1e-30; 4], &[&[1e9, 0.0, 0.0, 0.0], &[1e8, 0.0, 0.0, 0.0]]),
            vec![[bound, 0.0, 0.0, 0.0], [1e8, 0.0, 0.0, 0.0]],
        );
    }

    #[test]
    fn test_adaptive_gradient_clip_update_default_axes() {
        // Ranks 2 and 3 reduce the first axis. Convolution kernels reduce every axis except the output channel. In each
        // layout the second unit has parameter norm `1` despite its first element being zero, so its update clips to
        // norm `0.5`.
        let clip = AdaptiveGradientClip::new(0.5).unwrap();
        for shape in [vec![2, 2], vec![2, 2, 1], vec![1, 1, 2, 2], vec![1, 1, 1, 2, 2]] {
            let r#type = ArrayType::new_static(DataType::F32, shape);
            let parameters = Array::from_elements(r#type.clone(), &[3.0f32, 0.0, 4.0, 1.0]).unwrap();
            let gradients = Array::from_elements(r#type.clone(), &[0.6f32, 2.0, 0.8, 0.0]).unwrap();
            let expected = Array::from_elements(r#type, &[0.6f32, 0.5, 0.8, 0.0]).unwrap();
            assert_eq!(clip.update(&parameters, gradients, ()), Ok((expected, ())));
        }

        // A rank-6 update with two non-unit extents needs explicit axes.
        let parameters =
            vec![Array::from_elements(ArrayType::new_static(DataType::F32, [2, 1, 1, 1, 1, 2]), &[1.0f32; 4]).unwrap()];
        assert!(matches!(
            clip.update(&parameters, parameters.clone(), ()),
            Err(OptimizerError::InvalidConfiguration { message })
                if message
                    == "`AdaptiveGradientClip` requires explicit axes for a rank-6 update with more than one \
                        non-unit dimension",
        ));
    }

    #[test]
    fn test_adaptive_gradient_clip_update_reference_values() {
        const EXPECTED: [[f32; 9]; 4] = [
            [0.061237242, -0.122474484, 0.18371172, 0.17888544, -0.031008685, 0.025, -0.1341641, 0.15504342, -0.075],
            [-0.045983817, 0.22991908, 0.091967635, 0.2, 0.14462219, -0.05485298, 0.1, -0.09641479, 0.047996357],
            [
                0.20029928,
                -0.066766426,
                -0.13353285,
                -0.1264357,
                0.01991759,
                0.0737773,
                0.21072614,
                0.15934072,
                -0.016394956,
            ],
            [
                0.11409912,
                0.085574344,
                -0.19967346,
                0.047988024,
                -0.14615972,
                0.01258138,
                -0.2159461,
                0.09743981,
                0.075488284,
            ],
        ];

        assert_parity(&parity_updates(&AdaptiveGradientClip::new(0.1).unwrap()), &EXPECTED);
    }
}
