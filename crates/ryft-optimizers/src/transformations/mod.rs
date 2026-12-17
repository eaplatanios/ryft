//! Gradient transformations that can be combined into optimizers.
//!
//! Each transformation implements [`Optimizer`](crate::Optimizer) and has its own state. In a [`Chain`](crate::Chain),
//! the first transformation receives gradients and each subsequent transformation receives the updates of its
//! predecessor. Each submodule covers one family of transformations.
//!
//!   - **Adam family:** [`ScaleByAdam`] in [`adam`] rescales gradients by bias corrected estimates of their first and
//!     second moments, and [`ScaleByAmsgrad`], [`ScaleByAdamax`], [`ScaleByRadam`], [`ScaleByYogi`], [`ScaleByBelief`],
//!     and [`ScaleByAdan`] are its variants.
//!   - **Root mean squares:** [`ScaleByRms`], [`ScaleByStddev`], [`ScaleByRss`], [`ScaleByAdadelta`], and
//!     [`ScaleByNovoGrad`] in [`rms`] divide gradients by running averages or sums of their squares.
//!   - **Factored statistics:** [`ScaleByFactoredRms`] and [`ScaleBySm3`] in [`factorized`] keep second moment
//!     statistics per axis rather than per element.
//!   - **Momentum:** [`Trace`] and [`Ema`] in [`momentum`] accumulate decaying sums or averages of the updates.
//!   - **Signs:** [`ScaleBySign`], [`ScaleByLion`], and [`ScaleByRprop`] in [`sign`] keep only the signs of the
//!     gradients or of their moments.
//!   - **Norms:** [`ScaleByTrustRatio`], [`ScaleByParameterBlockNorm`], [`ScaleByParameterBlockRms`],
//!     [`NormalizeByUpdateNorm`], and [`Centralize`] in [`normalization`] rescale or center the updates by norms.
//!   - **Clipping:** [`ClipByGlobalNorm`], [`Clip`], [`ClipByBlockRms`], and [`AdaptiveGradientClip`] in [`clipping`]
//!     bound the magnitude of the updates.
//!   - **Constraints:** [`ZeroNans`] and [`KeepParametersNonnegative`] in [`constraining`] replace NaNs and keep
//!     parameters non-negative.
//!   - **Matrix orthogonalization:** [`ScaleByMuon`] in [`muon`] orthogonalizes the momentum of parameter matrices with
//!     Newton–Schulz iterations, and [`ScaleByDimuon`] orthogonalizes the row and column conditioned momentum of LoRA
//!     factors, which is an unofficial reconstruction of the optimizer of Thinking Machines, whose formulation is
//!     unpublished.
//!   - **Plateaus:** [`ReduceOnPlateau`] in [`plateau`] scales the updates down when the value of the objective, which
//!     it reads from the [`UpdateArguments`](crate::UpdateArguments), stops improving.
//!   - **Step sizes:** [`ScaleByOptimisticGradient`] in [`optimistic`] extrapolates from the previous gradient, and
//!     [`ScaleByPolyak`] in [`polyak`] scales the updates by the Polyak step size, which needs the value of the
//!     objective.
//!   - **Scaling:** [`Scale`] in [`scaling`] multiplies updates by a constant. [`ScaleBySchedule`] uses the value of a
//!     [`Schedule`](crate::Schedule) at the current step, and [`ScaleBySchedule::learning_rate`] negates that value.
//!     [`SetToZero`] replaces updates with zeros.
//!   - **Line searches:** [`ScaleByBacktrackingLinesearch`] and [`ScaleByZoomLinesearch`] in [`linesearch`] evaluate
//!     the objective at trial parameters to choose a step size. [`ScaleByLbfgs`] in [`lbfgs`] uses a history of
//!     parameter and gradient differences to precondition the search direction.
//!   - **Additions:** [`AddDecayedWeights`] in [`adding`] adds a multiple of the parameters to the updates, which is
//!     the decoupled weight decay of AdamW, and [`AddNoise`] in [`noise`] adds annealed Gaussian noise.
//!
//! For example, the following chain clips the gradients, rescales them with Adam, and applies a negative learning rate.
//! See [`combinators`](crate::combinators) for ways to apply transformations to selected parameters.
//!
//! ```rust
//! use ryft_optimizers::{Chain, ClipByGlobalNorm, Scale, ScaleByAdam};
//!
//! # fn main() -> Result<(), ryft_optimizers::OptimizerError> {
//! let optimizer = Chain::new(ClipByGlobalNorm::new(1.0)?, ScaleByAdam::new()).then(Scale::new(-1e-3)?);
//! # Ok(())
//! # }
//! ```
//!
//! Stateless transformations use `()` as their state. Stateful transformations can store a step count, per-leaf
//! statistics, or both. See the [crate documentation](crate#numerics) for their data types.

pub mod adam;
pub mod adding;
pub mod clipping;
pub mod constraining;
pub mod factorized;
pub mod lbfgs;
pub mod linesearch;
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
    ScaleByBelief, ScaleByBeliefState, ScaleByRadam, ScaleByYogi,
};
pub use adding::AddDecayedWeights;
pub use clipping::{AdaptiveGradientClip, Clip, ClipByBlockRms, ClipByGlobalNorm};
pub use constraining::{KeepParametersNonnegative, ZeroNans, ZeroNansState};
pub use factorized::{ScaleByFactoredRms, ScaleByFactoredRmsState, ScaleBySm3, ScaleBySm3State};
pub use lbfgs::{ScaleByLbfgs, ScaleByLbfgsState};
pub use linesearch::{
    BacktrackingLinesearchInfo, InitialGuessStrategy, ScaleByBacktrackingLinesearch,
    ScaleByBacktrackingLinesearchState, ScaleByZoomLinesearch, ScaleByZoomLinesearchState, ZoomLinesearchInfo,
};
pub use momentum::{Ema, EmaState, Trace, TraceState};
pub use muon::{
    MuonDimensionNumbers, MuonPreconditioning, NewtonSchulzCoefficients, ScaleByDimuon, ScaleByDimuonState,
    ScaleByMuon, ScaleByMuonState,
};
pub use noise::{AddNoise, AddNoiseState};
pub use normalization::{
    Centralize, NormalizeByUpdateNorm, ScaleByParameterBlockNorm, ScaleByParameterBlockRms, ScaleByTrustRatio,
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

#[cfg(test)]
mod tests {
    use ryft_core::{
        Array, ArrayOperation, ArrayType, DataType, DimensionBounds, DimensionVariable, Shape, StagingContext, Tracer,
        TracingContext,
    };

    /// Returns a matrix with a symbolic row count so that initialization cannot assume a fixed number of rows.
    pub(super) fn dynamic_matrix() -> Tracer<TracingContext<Array, ArrayOperation<Array>>> {
        let rows = DimensionVariable::new("n", DimensionBounds::unbounded());
        let shape = Shape::new(vec![rows.into(), 2usize.into()]);
        TracingContext::new().input(ArrayType::new(DataType::F32, shape))
    }
}
