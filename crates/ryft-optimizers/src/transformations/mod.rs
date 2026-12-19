//! Build an optimizer by deciding what each transformation should see. A transformation implements
//! [`Optimizer`](crate::Optimizer), so you can run it alone or as part of a [`Chain`](crate::Chain). In a chain, the
//! first transformation receives gradients. Each subsequent transformation receives the updates from the one before it.
//! They all see the same parameters.
//!
//! # Where to Clip
//!
//! Suppose one batch produces a much larger gradient than usual. To limit how much that batch can affect future steps,
//! clip the gradient before [`ScaleByAdam`] updates its running moments. To bound the size of the step you take, put
//! [`ClipByGlobalNorm`] last.
//!
//! Here the gradient `[−3, 4]` has norm 5. The first transformation clips it to `[−0.6, 0.8]`. On the first step, Adam
//! divides each component by approximately its magnitude. [`Scale`] applies the negative learning rate, so the two
//! updates have opposite signs and nearly equal magnitudes.
//!
//! ```rust
//! use ryft_core::Array;
//! use ryft_optimizers::{Chain, ClipByGlobalNorm, Optimizer, Scale, ScaleByAdam, UpdateArguments};
//!
//! # fn main() -> Result<(), ryft_optimizers::OptimizerError> {
//! let optimizer = Chain::new(ClipByGlobalNorm::new(1.0)?, ScaleByAdam::new()).then(Scale::new(-1e-3)?);
//! let parameters = Array::vector(vec![0.0f32, 0.0])?;
//! let gradients = Array::vector(vec![-3.0f32, 4.0])?;
//! let state = optimizer.initialize(&parameters)?;
//! let (updates, state) = optimizer.update(gradients, state, &parameters, &UpdateArguments::new())?;
//!
//! let changes = updates.elements::<f32>()?;
//! assert!((changes[0] - 0.001).abs() < 1e-6);
//! assert!((changes[1] + 0.001).abs() < 1e-6);
//! let (((), adam), ()) = state;
//! assert_eq!(adam.count(), &Array::scalar(1i32)?);
//! # Ok(())
//! # }
//! ```
//!
//! The state follows the order of the transformations. Clipping and constant scaling each use `()`. Adam keeps a count
//! and two sets of moments. Pass the whole state back on the next step. See [Numerics](crate#numerics) for the data
//! types of the statistics.
//!
//! # Choosing a Direction
//!
//! The [`momentum`] rules combine the current gradient with earlier ones. [`Trace`] keeps a decaying sum and [`Ema`]
//! keeps a moving average. [`ScaleByOptimisticGradient`] in [`optimistic`] extrapolates from the previous gradient. To
//! use signs, see [`ScaleBySign`], [`ScaleByLion`] and [`ScaleByRprop`] in [`sign`].
//!
//! The [`adam`] family adjusts each component using running statistics. Compare [`ScaleByAmsgrad`], [`ScaleByAdamax`],
//! [`ScaleByRadam`], [`ScaleByYogi`], [`ScaleByBelief`] and [`ScaleByAdan`] to see how they estimate the scale. The
//! [`rms`] family includes [`ScaleByRms`], [`ScaleByStddev`], [`ScaleByRss`], [`ScaleByAdadelta`] and
//! [`ScaleByNovoGrad`]. If the statistics would take too much memory, [`ScaleByFactoredRms`] and [`ScaleBySm3`] in
//! [`factorized`] can store statistics by axis.
//!
//! For matrices, [`ScaleByMuon`] in [`muon`] orthogonalizes momentum with Newton–Schulz iterations. [`ScaleByDimuon`]
//! also conditions the rows and columns of low-rank adaptation (LoRA) factors. It is an unofficial reconstruction of
//! the unpublished Thinking Machines rule.
//!
//! # Choosing a Step Size
//!
//! For a rate that changes over time, replace the constant scale in the example with
//! [`ScaleBySchedule::learning_rate`]. It negates the value of a [`Schedule`](crate::Schedule) at the current count.
//! [`ScaleBySchedule`] itself can also apply the value directly. See [`scaling`] for both options.
//!
//! To adapt to the objective, pass its current value in [`UpdateArguments`](crate::UpdateArguments).
//! [`ReduceOnPlateau`] in [`plateau`] reduces the scale when improvement stalls. [`ScaleByPolyak`] in [`polyak`] uses
//! the gap to a target value. To try several step sizes along one direction, pair a rule such as [`ScaleByLbfgs`] in
//! [`lbfgs`] with [`ScaleByBacktrackingLineSearch`] or [`ScaleByZoomLineSearch`] in [`line_search`]. A line search also
//! needs the original gradients and a function to evaluate trial parameters.
//!
//! # Controlling Which Values Change
//!
//! The [`clipping`] rules can bound individual elements ([`Clip`]), whole leaves ([`ClipByBlockRms`]) or units such as
//! output channels ([`AdaptiveGradientClip`]). The [`normalization`] rules can relate an update to the size of a
//! parameter with [`ScaleByTrustRatio`], [`ScaleByParameterBlockNorm`] or [`ScaleByParameterBlockRms`]. Use
//! [`NormalizeByUpdateNorm`] to scale by the update's own norm or [`Centralize`] to subtract a mean.
//!
//! For decoupled weight decay as in [`AdamW`](crate::AdamW), insert [`AddDecayedWeights`] from [`adding`] between Adam
//! and the negative learning rate. This keeps weight decay out of the moment estimates. [`AddNoise`] in [`noise`] adds
//! Gaussian noise whose scale changes with the step count.
//!
//! Apply [`ZeroNans`] before a stateful rule to keep NaNs out of its statistics. Put [`KeepParametersNonnegative`] last
//! to enforce the constraint on the resulting parameters. Both are in [`constraining`]. To zero only selected updates
//! with [`SetToZero`], see [`combinators`](crate::combinators).

use ryft_core::{ArrayType, ParameterPath};

use crate::OptimizerError;

pub mod adam;
pub mod adding;
pub mod clipping;
pub mod constraining;
pub mod factorized;
pub mod lbfgs;
pub mod line_search;
pub mod momentum;
pub mod muon;
pub mod noise;
pub mod normalization;
pub mod optimistic;
pub mod plateau;
pub mod polyak;
pub mod rms;
pub mod scaling;
pub mod sign;

pub use adam::{
    ScaleByAdam, ScaleByAdamState, ScaleByAdamax, ScaleByAdan, ScaleByAdanState, ScaleByAmsgrad, ScaleByAmsgradState,
    ScaleByBelief, ScaleByRadam, ScaleByYogi,
};
pub use adding::{AddDecayedWeights, ScheduledWeightDecay};
pub use clipping::{AdaptiveGradientClip, Clip, ClipByBlockRms, ClipByGlobalNorm};
pub use constraining::{KeepParametersNonnegative, ZeroNans, ZeroNansState};
pub use factorized::{ScaleByFactoredRms, ScaleByFactoredRmsState, ScaleBySm3, ScaleBySm3State};
pub use lbfgs::{ScaleByLbfgs, ScaleByLbfgsState};
pub use line_search::{
    BacktrackingLineSearchInfo, InitialGuessStrategy, ObjectiveDispatch, ObjectiveScalar,
    ScaleByBacktrackingLineSearch, ScaleByBacktrackingLineSearchState, ScaleByZoomLineSearch,
    ScaleByZoomLineSearchState, ZoomLineSearchInfo,
};
pub use momentum::{Ema, EmaState, Trace, TraceState};
pub use muon::{
    MuonDimensionNumbers, MuonPreconditioning, NewtonSchulzCoefficients, ScaleByDimuon, ScaleByDimuonState,
    ScaleByMuon, ScaleByMuonState,
};
pub use noise::{AddNoise, AddNoiseState};
pub use normalization::{
    Centralize, NormalizeByUpdateNorm, ScaleByParameterBlockNorm, ScaleByParameterBlockRms, ScaleByTrustRatio,
    global_norm,
};
pub use optimistic::{ScaleByOptimisticGradient, ScaleByOptimisticGradientState};
pub use plateau::{ReduceOnPlateau, ReduceOnPlateauState};
pub use polyak::{PolyakVariant, ScaleByPolyak};
pub use rms::{
    ScaleByAdadelta, ScaleByAdadeltaState, ScaleByNovoGrad, ScaleByNovoGradState, ScaleByRms, ScaleByRmsState,
    ScaleByRss, ScaleByRssState, ScaleByStddev, ScaleByStddevState,
};
pub use scaling::{Scale, ScaleBySchedule, ScaleByScheduleState, SetToZero};
pub use sign::{LionMode, ScaleByLion, ScaleByLionState, ScaleByRprop, ScaleByRpropState, ScaleBySign};

// TODO(eaplatanios): Review this module.

/// Returns the concrete extents of the parameter at `path` for rules that require static shapes.
fn static_dimensions(
    optimizer: &str,
    path: &ParameterPath,
    array_type: &ArrayType,
) -> Result<Vec<usize>, OptimizerError> {
    array_type.static_dimensions().ok_or_else(|| OptimizerError::InvalidConfiguration {
        message: format!("`{optimizer}` requires static shapes but got `{array_type}` at `{path}`"),
    })
}

#[cfg(test)]
mod tests {
    use ryft_core::{
        Array, ArrayOperation, ArrayType, DataType, DimensionBounds, DimensionVariable, LogicalMesh, MeshAxis,
        MeshAxisType, Shape, Sharding, StagingContext, Tracer, TracingContext,
    };

    /// Returns a matrix with a symbolic row count so that initialization cannot assume a fixed number of rows.
    pub(super) fn dynamic_matrix() -> Tracer<TracingContext<Array, ArrayOperation<Array>>> {
        let rows = DimensionVariable::new("n", DimensionBounds::unbounded());
        let shape = Shape::new(vec![rows.into(), 2usize.into()]);
        TracingContext::new().input(ArrayType::new(DataType::F32, shape))
    }

    /// Returns a traced matrix with one dimension explicitly sharded across two devices.
    pub(super) fn sharded_matrix(axis: usize) -> Tracer<TracingContext<Array, ArrayOperation<Array>>> {
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let sharding = Sharding::along(mesh, "x", Some(axis), 2).unwrap();
        TracingContext::new().input(ArrayType::new_static(DataType::F32, [4, 4]).with_sharding(sharding).unwrap())
    }
}
