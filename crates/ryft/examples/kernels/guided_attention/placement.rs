//! The role names belong to this example. A warpgroup contains four warps. Binding a label to an operation tells Mosaic
//! which participants issue copies, compute rows and finish stores.

use ryft::mosaic::kernels::gpu::Error;
use ryft::mosaic::kernels::gpu::scheduling::{
    SharedOffset, SingleBlockProducts, SplitProductPlacement, TensorColumn, TensorView, WarpAssignments, WarpLayout,
    WarpRole,
};

// Each 128-row group owns a score tile and a running numerator. Scores occupy tensor columns 0..256, the numerators
// 256..512. Shared offsets below are measured in bytes.
pub(super) const SCORES: usize = 0;
pub(super) const NUMERATOR: usize = 256;

/// Places the input ring, query panels, outputs and handoff barriers at disjoint shared byte offsets.
pub(super) fn forward_storage(pipeline: &mut SingleBlockProducts<'_>) -> Result<(), Error> {
    let handoffs = SharedOffset::new(0);
    let output = SharedOffset::new(3072);
    let queries = SharedOffset::new(68608);
    let inputs = SharedOffset::new(134144);
    pipeline.copy_ring_at(inputs)?;
    pipeline.shared_at(queries, output, handoffs)
}

/// Shares tensor columns between the score projection and the subsequent query reduction.
pub(super) fn backward_storage() -> Result<SplitProductPlacement, Error> {
    // After both row groups finish reading scores, the packed weights need only the lower 64 columns of that
    // projection. Reuse the other 64 for the query reduction.
    SplitProductPlacement::sharing_reduction(0, |pins| {
        pins.tensor(TensorView::Projection(0), TensorColumn::new(0)?)?;
        pins.tensor(TensorView::Projection(1), TensorColumn::new(256)?)?;
        pins.tensor(TensorView::Sum(0), TensorColumn::new(384)?)?;
        pins.tensor(TensorView::Sum(1), TensorColumn::new(128)?)?;
        pins.tensor(TensorView::Reduction, TensorColumn::new(64)?)
    })
}

/// Work assigned to one contiguous range of warps in the forward pass.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum ForwardRole {
    /// Normalizes the scores of the selected row group.
    Softmax(usize),

    /// Rescales the running numerator as the maximum changes.
    Rescale,

    /// Issues both products.
    Multiply,

    /// Transfers normalized rows to global memory.
    WriteOutput,

    /// Stages inputs and requests the next program.
    StageKeysAndValues,

    /// Observes the grid response without issuing a transfer.
    ObserveClaim,
}

impl ForwardRole {
    /// Maps the example role to the corresponding Mosaic participants.
    pub(super) fn task(self) -> WarpRole {
        match self {
            Self::Softmax(_) => WarpRole::Rows,
            Self::Rescale => WarpRole::Correction,
            Self::Multiply => WarpRole::Matrix,
            Self::WriteOutput => WarpRole::Store,
            Self::StageKeysAndValues => WarpRole::Copy,
            Self::ObserveClaim => WarpRole::Reserve,
        }
    }
}

/// Work assigned to one contiguous range of warps in each backward block.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum BackwardRole {
    /// Adds query gradients to global memory.
    AccumulateQueries,

    /// Forms the selected fragment of the score gradient.
    ScoreGradient(usize),

    /// Issues the five matrix products.
    Multiply,

    /// Loads the queries and output cotangents.
    StageQueriesAndSeeds,

    /// Forwards exchange completions to the leader block.
    NotifyLeader,

    /// Completes the last warpgroup without issuing work.
    Reserve,
}

impl BackwardRole {
    /// Maps the example role to the corresponding Mosaic participants.
    pub(super) fn task(self) -> WarpRole {
        match self {
            Self::AccumulateQueries => WarpRole::Reduction,
            Self::ScoreGradient(_) => WarpRole::Rows,
            Self::Multiply => WarpRole::Matrix,
            Self::StageQueriesAndSeeds => WarpRole::Copy,
            Self::NotifyLeader => WarpRole::Relay,
            Self::Reserve => WarpRole::Reserve,
        }
    }
}

/// Assigns two row groups, a correction group and the four remaining warps of a forward block.
pub(super) fn forward_roles(roles: &mut WarpAssignments<ForwardRole>) -> Result<(), Error> {
    roles.assign_warpgroups(ForwardRole::Softmax(0), 0..1)?;
    roles.assign_warpgroups(ForwardRole::Softmax(1), 1..2)?;
    roles.assign_warpgroups(ForwardRole::Rescale, 2..3)?;
    roles.assign(ForwardRole::Multiply, 12..13)?;
    roles.assign(ForwardRole::WriteOutput, 13..14)?;
    roles.assign(ForwardRole::StageKeysAndValues, 14..15)?;
    // Warp 14 requests another CTA after staging the inputs. Warp 15 observes the response with the other warps and
    // issues no copies or products of its own.
    roles.assign(ForwardRole::ObserveClaim, 15..16)
}

/// Assigns the reduction, row groups and issuers of each backward block.
pub(super) fn backward_roles(roles: &mut WarpAssignments<BackwardRole>) -> Result<(), Error> {
    roles.assign_warpgroups(BackwardRole::AccumulateQueries, 0..1)?;
    roles.assign_warpgroups(BackwardRole::ScoreGradient(0), 1..2)?;
    roles.assign_warpgroups(BackwardRole::ScoreGradient(1), 2..3)?;
    roles.assign(BackwardRole::Multiply, 12..13)?;
    roles.assign(BackwardRole::StageQueriesAndSeeds, 13..14)?;
    roles.assign(BackwardRole::NotifyLeader, 14..15)?;
    roles.assign(BackwardRole::Reserve, 15..16)
}

/// Each limit is a request in registers per thread. Fixed makes no change. The three remaining variants all require an
/// initial native allocation of exactly 128.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum Registers {
    /// Keeps the launch allocation for every warp.
    Fixed,

    /// Uses one request per warpgroup.
    Uniform,

    /// Requests 104 registers for each warp in the final backward group through the experimental API.
    Warp104,

    /// Requests only 24 registers for the final warp. This violates the PTX uniformity requirement.
    Warp24,
}

/// Builds the forward layout and requests register redistribution when enabled.
///
/// # Safety
///
/// For a redistributed layout, check that the assembled kernel starts at 128 registers per thread before launching.
/// This example only compiles the guided program.
pub(super) unsafe fn forward_layout(registers: Registers) -> Result<WarpLayout<ForwardRole>, Error> {
    WarpLayout::new(|roles| {
        forward_roles(roles)?;
        if registers != Registers::Fixed {
            // SAFETY: The caller checks the initial allocation before any launch.
            unsafe { roles.registers([192, 192, 72, 56])? };
        }
        Ok(())
    })
}

/// Builds the backward layout with the selected register policy.
///
/// # Safety
///
/// A launch with register changes requires an initial allocation of 128 registers per thread in the assembled kernel.
/// Merely checking the block size cannot prove this. The Warp24 variant is outside PTX's defined semantics. Never
/// launch it in this example. The other per-warp experiment asks for the same limit throughout the last group, but the
/// native instructions and uniform participation must still be inspected.
pub(super) unsafe fn backward_layout(registers: Registers) -> Result<WarpLayout<BackwardRole>, Error> {
    WarpLayout::new(|roles| {
        backward_roles(roles)?;
        match registers {
            Registers::Fixed => {}
            Registers::Uniform => {
                // SAFETY: The caller checks allocation before any launch. All four warps in each group participate in
                // the same register change.
                unsafe { roles.registers([136, 136, 136, 104])? };
            }
            Registers::Warp104 | Registers::Warp24 => {
                let mut limits = [136; 16];
                limits[12..15].fill(104);
                limits[15] = if registers == Registers::Warp24 { 24 } else { 104 };
                // SAFETY: These two requests are for compilation only. Giving warp 15 a different limit violates PTX's
                // warpgroup requirement, even if the code assembles.
                unsafe { roles.experimental_warp_registers(128, limits)? };
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_forward_layout() -> Result<(), Error> {
        // SAFETY: Only inspect the layout. No kernel is launched.
        let fixed = unsafe { forward_layout(Registers::Fixed)? };
        assert_eq!(fixed.initial_registers(), None);
        assert_eq!(fixed.register_limits(), None);
        assert_eq!(fixed.threads_per_block(), 512);
        assert_eq!(fixed.warps(ForwardRole::Softmax(0)), Some(0..4));
        assert_eq!(fixed.warps(ForwardRole::Softmax(1)), Some(4..8));
        assert_eq!(fixed.warps(ForwardRole::Rescale), Some(8..12));
        assert_eq!(fixed.warps(ForwardRole::Multiply), Some(12..13));
        assert_eq!(fixed.warps(ForwardRole::WriteOutput), Some(13..14));
        assert_eq!(fixed.warps(ForwardRole::StageKeysAndValues), Some(14..15));
        assert_eq!(fixed.warps(ForwardRole::ObserveClaim), Some(15..16));
        for registers in [Registers::Uniform, Registers::Warp104, Registers::Warp24] {
            // SAFETY: Only inspect the requested limits.
            let layout = unsafe { forward_layout(registers)? };
            assert_eq!(layout.initial_registers(), Some(128));
            assert_eq!(layout.register_limits(), Some([192, 192, 72, 56].as_slice()));
            assert!(!layout.has_per_warp_limits());
        }
        Ok(())
    }

    #[test]
    fn test_backward_layout() -> Result<(), Error> {
        // SAFETY: Only inspect the layouts. No kernel is launched.
        let (fixed, uniform) = unsafe { (backward_layout(Registers::Fixed)?, backward_layout(Registers::Uniform)?) };
        assert_eq!(fixed.initial_registers(), None);
        assert_eq!(fixed.register_limits(), None);
        assert_eq!(fixed.threads_per_block(), 512);
        assert_eq!(fixed.warps(BackwardRole::AccumulateQueries), Some(0..4));
        assert_eq!(fixed.warps(BackwardRole::ScoreGradient(0)), Some(4..8));
        assert_eq!(fixed.warps(BackwardRole::ScoreGradient(1)), Some(8..12));
        assert_eq!(fixed.warps(BackwardRole::Multiply), Some(12..13));
        assert_eq!(fixed.warps(BackwardRole::StageQueriesAndSeeds), Some(13..14));
        assert_eq!(fixed.warps(BackwardRole::NotifyLeader), Some(14..15));
        assert_eq!(fixed.warps(BackwardRole::Reserve), Some(15..16));
        assert_eq!(uniform.initial_registers(), Some(128));
        assert_eq!(uniform.register_limits(), Some([136, 136, 136, 104].as_slice()));
        assert!(!uniform.has_per_warp_limits());
        for (registers, last) in [(Registers::Warp104, 104), (Registers::Warp24, 24)] {
            // SAFETY: The nonuniform request is for inspection only. Never launch this variant.
            let layout = unsafe { backward_layout(registers)? };
            assert_eq!(layout.initial_registers(), Some(128));
            assert!(layout.has_per_warp_limits());
            let limits = layout.register_limits().unwrap();
            assert_eq!(&limits[..12], &[136; 12]);
            assert_eq!(&limits[12..15], &[104; 3]);
            assert_eq!(limits[15], last);
        }
        Ok(())
    }
}
