//! Each call binds work from the verified kernel it receives. The explicit and differentiated programs both call these
//! functions with their own definitions. Precision stays with the caller.

use std::error::Error;
use std::num::NonZeroUsize;

use ryft::kernels::{KernelCompiler, KernelSchedule, VerifiedKernel};
use ryft::mosaic::kernels::gpu::scheduling::{
    Completion, CopyWait, LoopWork, MatrixOrder, RowPublication, Schedule, SplitProductStep, TensorColumn, WarpLayout,
    WarpPhase, WarpRole,
};
use ryft::mosaic::kernels::gpu::{Compiler, Exponential, Launch, Options, Target};

use super::bindings::{BackwardOps, ForwardOps};
use super::placement::{BackwardRole, ForwardRole, NUMERATOR, SCORES, backward_storage, forward_storage};

/// Binds the forward products to the requested layout. Omitting the layout keeps automatic scheduling.
pub(super) fn forward_schedule(
    kernel: &VerifiedKernel<'_>,
    options: Options,
    placement: Option<WarpLayout<ForwardRole>>,
) -> Result<(Options, KernelSchedule), Box<dyn Error>> {
    let Some(placement) = placement else { return Ok((options, KernelSchedule::new())) };
    let work = LoopWork::new(kernel)?;
    let step = work.entry().only_loop()?;
    let operations = ForwardOps::find(kernel.definition(), &step)?;

    // Update the running numerator before issuing the next scores. Start that update after the first 96 probability
    // columns are ready. The other 32 columns can still be packing.
    let schedule = Schedule::single_block(&work, |pipeline| {
        pipeline.update_at(operations.numerator(), TensorColumn::new(NUMERATOR)?)?;
        pipeline.project_at(operations.scores(), TensorColumn::new(SCORES)?)?;

        // Start the key transfer first, then stage both invariant query panels before issuing the first value transfer.
        // Each projection waits only for its panel.
        pipeline.stage_invariant(operations.scores())?;
        pipeline.publish_prefix(NonZeroUsize::new(96).unwrap())?;

        // Release each warp's factors as soon as its own 32 rows are ready.
        pipeline.pair_row_warps()?;

        // Finite scores keep the first scale finite. Each new tile starts with an empty numerator.
        pipeline.initialize_with_update(operations.numerator())?;

        if matches!(options.exponential(), Exponential::Mixed(_)) {
            // Put the rescaled denominator in the first pair before adding the current tile.
            pipeline.seed_row_sum()?;
        }

        forward_storage(pipeline)
    })?
    .with_dynamic_grid_after_inputs()?
    .with_independent_progress()?
    .with_continuous_inputs()?
    // The correction warps can reuse the first panel while the store issuer reads the second.
    .with_output_panel_releases()?;

    // The first block and every successful work claim use the same X-fast ordinal. The logical program decodes that
    // ordinal in sections of nearby heads.
    let options = if options.native_grid().is_some() {
        options
    } else {
        let [sections, tiles, groups] = kernel.definition().operation().grid().axes() else {
            return Err("expected section, tile and group axes".into());
        };
        let sections = sections.extent().value().ok_or("expected a static number of sections")?;
        let tiles = tiles.extent().value().ok_or("expected a static number of query tiles")?;
        let groups = groups.extent().value().ok_or("expected a static number of groups")?;
        let heads = sections.checked_mul(groups).ok_or("too many query groups")?;
        options.with_native_grid([tiles, heads, 1])
    };

    let layout = placement.bind(ForwardRole::task)?;
    let options = options.with_loop_schedule(schedule).with_warp_layout(layout);

    Ok((options, KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap())))
}

/// Binds either pullback to the same schedule. Omitting the layout keeps automatic scheduling.
pub(super) fn backward_schedule(
    kernel: &VerifiedKernel<'_>,
    options: Options,
    placement: Option<WarpLayout<BackwardRole>>,
) -> Result<(Options, KernelSchedule), Box<dyn Error>> {
    let Some(placement) = placement else { return Ok((options, KernelSchedule::new())) };
    let work = LoopWork::new(kernel)?;
    let step = work.entry().only_loop()?;
    let operations = BackwardOps::find(kernel.definition(), &step)?;

    // Prime scores and dP. The next visit's scores follow dV, and its dP follows dK. The reduction waits for the
    // assembled score derivative before reading it for dQ.
    let order = MatrixOrder::new(&step, |issuer| {
        issuer.wait(Completion::Staged(0))?;
        issuer.wait(Completion::Transformed)?;
        issuer.product(operations.value_gradient(), 0)?;
        issuer.wait_previous(Completion::Released)?;
        issuer.advance(operations.scores())?;
        issuer.wait(Completion::Staged(1))?;
        issuer.wait(Completion::Partial(1))?;
        issuer.product(operations.key_gradient(), 0)?;
        issuer.advance(operations.probability_gradient())?;
        issuer.wait(Completion::Ready)?;
        issuer.product(operations.query_gradient(), 0)?;
        issuer.commit(Completion::Reduced)
    })?;

    let plan = Schedule::split_products(&step, RowPublication::Early, backward_storage()?)?;

    // Stage K with the first Q, V with the first pair of dO views, and the transposed K separately. Both dO views share
    // a completion on every visit. Staged(0) for dV follows the dP acquisition.
    let plan = plan
        .initialize_with_updates([operations.key_gradient(), operations.value_gradient()])?
        // Stage dV when its final update completes, then dK. The reduction can still be writing dQ.
        .with_overlapped_stores()?
        .with_first_copy(operations.scores())?
        .with_first_copy(operations.probability_gradient())?
        .with_joint_copy(operations.probability_gradient(), operations.value_gradient())?
        .with_first_copy(operations.query_gradient())?;

    // Each cluster spans two adjacent blocks along X. The logical axis order below determines which key tile and head a
    // cluster processes.
    let options = if options.native_grid().is_some() {
        options
    } else {
        let [groups, subgroups, tiles] = kernel.definition().operation().grid().axes() else {
            return Err("expected group, subgroup and key tile axes".into());
        };
        let groups = groups.extent().value().ok_or("expected a static number of groups")?;
        let subgroups = subgroups.extent().value().ok_or("expected a static number of subgroups")?;
        let tiles = tiles.extent().value().ok_or("expected a static number of key tiles")?;
        let blocks = tiles.checked_mul(2).ok_or("too many key tiles")?;
        let heads = groups.checked_mul(subgroups).ok_or("too many subgroups")?;
        options.with_native_grid([blocks, heads, 1])
    };

    // Each group takes half of each 64-column stage. Signal the local packed update independently of the peer exchange
    // that supplies the query reduction. The shift is needed for P. Only dS needs the correction, so its copy can
    // finish later.
    let plan = plan
        .with_row_fragments([operations.scores(), operations.probability_gradient()], 32)?
        .with_row_copies([operations.shift(), operations.correction()])?
        .with_row_releases()?
        .with_projection_read_release(operations.scores())?
        .with_projection_mask(operations.scores())?;
    let tiles = kernel.definition().operation().grid().axes().last().ok_or("missing key tiles")?;

    // Group long visits together on short grids. The innermost eight programs have distinct KV heads. At 32K keep
    // adjacent key tiles together for input reuse.
    let options = if options.grid_order().is_none() && matches!(tiles.extent().value(), Some(8 | 32)) {
        options.with_grid_order([0, 2, 1])
    } else {
        options
    };

    // The issuer advances dP before P is published. Its lower half can share the publication join.
    let plan = if matches!(tiles.extent().value(), Some(32 | 128)) { plan.with_shared_fragment_join()? } else { plan };
    let layout = placement.bind(BackwardRole::task)?;

    // Each list orders just one participant. The waits and arrivals carry dependencies across lists. The two
    // first-visit copies and the joint copy above share the indicated transactions. A previous-generation wait is
    // inactive on the first visit.
    let plan = plan.with_matrix_order(order)?.with_warp_program(
        &step,
        [operations.scores(), operations.probability_gradient()],
        [operations.key_gradient(), operations.value_gradient()],
        |program| {
            program.set(
                WarpPhase::Iteration(WarpRole::Copy),
                &[
                    SplitProductStep::Copy {
                        complete: Completion::Load(0, 0),
                        wait: CopyWait::Previous(Completion::Projected(0)),
                    },
                    SplitProductStep::Copy {
                        complete: Completion::Load(0, 1),
                        wait: CopyWait::Previous(Completion::Projected(1)),
                    },
                    SplitProductStep::Copy {
                        complete: Completion::Staged(0),
                        wait: CopyWait::Previous(Completion::Updated(0)),
                    },
                    SplitProductStep::Copy {
                        complete: Completion::Staged(1),
                        wait: CopyWait::Previous(Completion::Updated(1)),
                    },
                ],
            )?;

            program.set(
                WarpPhase::Iteration(WarpRole::Rows),
                &[
                    SplitProductStep::StageRows,
                    SplitProductStep::Acquire(Completion::Projected(0)),
                    SplitProductStep::PublishRows,
                    SplitProductStep::Arrive(Completion::Transformed),
                    SplitProductStep::Acquire(Completion::Projected(1)),
                    SplitProductStep::PublishRows,
                    SplitProductStep::Arrive(Completion::Partial(1)),
                    SplitProductStep::Exchange,
                    SplitProductStep::Arrive(Completion::Ready),
                ],
            )?;

            // The tensor columns can be reused as soon as both halves are in registers.
            program.set(
                WarpPhase::Iteration(WarpRole::Reduction),
                &[
                    SplitProductStep::Acquire(Completion::Reduced),
                    SplitProductStep::Read(0),
                    SplitProductStep::Release,
                    SplitProductStep::Reduce(0),
                    SplitProductStep::Reduce(32),
                ],
            )?;

            program.set(
                WarpPhase::Drain(WarpRole::Copy),
                &[SplitProductStep::Drain(Completion::Updated(0)), SplitProductStep::Drain(Completion::Updated(1))],
            )?;

            program.set(WarpPhase::Finish, &[SplitProductStep::StoreSum(1), SplitProductStep::StoreSum(0)])
        },
    )?;

    let options = options.with_loop_schedule(plan).with_warp_layout(layout);
    Ok((options, KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap())))
}

/// Traverse consecutive tiles of each subgroup along X. One block converts the full 128-row stripe tile to `BF16` and
/// stores the neighboring heads together in token-major order.
pub(super) fn unpack_schedule(
    kernel: &VerifiedKernel<'_>,
    target: &Target,
) -> Result<(Options, KernelSchedule), Box<dyn Error>> {
    let [subgroups, tiles] = kernel.definition().operation().grid().axes() else {
        return Err("expected subgroup and tile axes".into());
    };
    let subgroups = subgroups.extent().value().ok_or("expected a static number of subgroups")?;
    let tiles = tiles.extent().value().ok_or("expected a static number of query tiles")?;
    let options = Options::default()
        .with_launch(Launch::new(128)?)
        .with_native_grid([tiles, subgroups, 1])
        .with_tma(true)
        .with_packed_store(128);
    let schedule = KernelSchedule::new();
    Compiler.report(kernel, target, &options, &schedule).require_applied("packed_store")?;
    Ok((options, schedule))
}

#[cfg(test)]
mod tests {
    use ryft::kernels::KernelSetting;
    use ryft::mosaic::kernels::gpu::{LoopSchedule, Mma};

    use crate::placement::{Registers, backward_layout, forward_layout};
    use crate::program::{Backward, definitions, unpack_definition};
    use crate::tests::{alternative_layouts, target};

    use super::*;

    #[test]
    fn test_forward_schedule() -> Result<(), Box<dyn Error>> {
        let (forward, _) = definitions(2048, Backward::Explicit)?;
        let forward = forward.verify_with_limit(0)?;
        let (settings, schedule) = forward_schedule(&forward, Options::default(), None)?;
        assert!(matches!(settings.loop_schedule(), LoopSchedule::Auto));
        assert!(settings.warp_layout().is_none());
        assert_eq!(schedule.pipeline_stages(), KernelSchedule::new().pipeline_stages());
        Ok(())
    }

    #[test]
    fn test_backward_schedule() -> Result<(), Box<dyn Error>> {
        for implementation in [Backward::Explicit, Backward::Derived] {
            let (_, backward) = definitions(2048, implementation)?;
            let backward = backward.verify_with_limit(0)?;
            let (settings, schedule) = backward_schedule(&backward, Options::default(), None)?;
            assert!(matches!(settings.loop_schedule(), LoopSchedule::Auto));
            assert!(settings.warp_layout().is_none());
            assert_eq!(schedule.pipeline_stages(), KernelSchedule::new().pipeline_stages());
        }
        Ok(())
    }

    #[test]
    fn test_backward_schedule_rejects_stale_bindings() -> Result<(), Box<dyn Error>> {
        let (_, explicit) = definitions(2048, Backward::Explicit)?;
        let (_, derived) = definitions(2048, Backward::Derived)?;
        let explicit = explicit.verify_with_limit(0)?;
        let derived = derived.verify_with_limit(0)?;
        let options = Options::default().with_mma(Mma::Tmem);
        // SAFETY: The fixed layout never changes the register allocation.
        let layout = unsafe { backward_layout(Registers::Fixed)? };
        let (settings, schedule) = backward_schedule(&explicit, options, Some(layout))?;
        assert!(derived.compile(&Compiler, &target()?, &settings, &schedule).is_err());
        let pinned = settings.with_launch(Launch::new(448)?);
        assert!(explicit.compile(&Compiler, &target()?, &pinned, &schedule).is_err());
        Ok(())
    }

    #[test]
    fn test_shared_schedules() -> Result<(), Box<dyn Error>> {
        let target = target()?;
        for tokens in [2048, 8192, 32768] {
            let mut explicit = Vec::new();
            for implementation in [Backward::Explicit, Backward::Derived] {
                let (forward, backward) = definitions(tokens, implementation)?;
                let forward = forward.verify_with_limit(0)?;
                let backward = backward.verify_with_limit(0)?;
                for registers in [Registers::Fixed, Registers::Uniform, Registers::Warp104, Registers::Warp24] {
                    // SAFETY: These variants are compiled only. No generated code is executed.
                    let (left, right) = unsafe { (forward_layout(registers)?, backward_layout(registers)?) };
                    let options = Options::default().with_mma(Mma::Tmem).with_exponential(Exponential::Approximate);
                    let (settings, schedule) =
                        forward_schedule(&forward, options.clone().with_reassociated_rows(true), Some(left))?;
                    assert_eq!(settings.native_grid(), Some([tokens / 64, 8, 1]));
                    let report = Compiler.report(&forward, &target, &settings, &schedule);
                    report.require_applied("product_pipeline")?;
                    report.require_applied("dynamic_grid")?;
                    report.require_applied("continuous_inputs")?;
                    report.require_applied("output_panel_releases")?;
                    let KernelSetting::Applied(owners) = &report.settings()["product_participants"] else {
                        return Err("missing forward participants".into());
                    };
                    assert!(owners.contains("factor barriers 3..11 with 64 threads each"), "{owners}");
                    assert!(!settings.fused_log_add());
                    assert!(!report.settings().contains_key("experimental_warp_register_limits"));
                    assert_eq!(
                        report.settings().contains_key("unverified_register_limits"),
                        registers != Registers::Fixed
                    );
                    let KernelSetting::Applied(layout) = &report.settings()["product_placement"] else {
                        return Err("missing forward placement".into());
                    };
                    assert!(layout.contains("sum at 256..512, intermediate slots at [0, 128]"), "{layout}");
                    assert!(layout.contains("copy ring at byte 134144, completion bytes [2048..2208]"), "{layout}");
                    let forward = forward.compile(&Compiler, &target, &settings, &schedule)?;
                    assert_eq!(forward.launch(), Launch::new(512)?);
                    assert_eq!(settings.exponential(), Exponential::Approximate);
                    assert!(settings.reassociated_rows());
                    let (settings, schedule) = backward_schedule(&backward, options, Some(right))?;
                    let groups = if tokens == 32768 { 32 } else { 16 };
                    assert_eq!(settings.native_grid(), Some([tokens / 128, groups, 1]));
                    assert_eq!(settings.grid_order(), (tokens != 32768).then_some([0, 2, 1].as_slice()));
                    let report = Compiler.report(&backward, &target, &settings, &schedule);
                    assert_eq!(report.settings()["split_product_protocol"], KernelSetting::Applied("verified".into()));
                    let KernelSetting::Applied(layout) = &report.settings()["product_placement"] else {
                        return Err("missing backward placement".into());
                    };
                    assert!(
                        layout.contains("sums at [384, 128], projections at [0, 256], reduction at 64"),
                        "{layout}"
                    );
                    let KernelSetting::Applied(order) = &report.settings()["product_order"] else {
                        return Err("missing backward order".into());
                    };
                    for request in [
                        "overlapped stores [1, 0] after final updates",
                        "independent row releases",
                        "projection mask before row loads",
                        "projection 0 includes its invariant on the first visit",
                        "projection 1 includes its invariant on the first visit",
                        "projection 1 includes update slot 0",
                        "first reduction input on Staged(0)",
                    ] {
                        assert!(order.contains(request), "{order}");
                    }
                    assert_eq!(order.contains("shared fragment join"), tokens != 2048);
                    let experimental = matches!(registers, Registers::Warp104 | Registers::Warp24);
                    assert_eq!(report.settings().contains_key("experimental_warp_register_limits"), experimental);
                    assert_eq!(
                        report.settings().contains_key("unverified_register_limits"),
                        registers == Registers::Uniform
                    );
                    let backward = backward.compile(&Compiler, &target, &settings, &schedule)?;
                    assert_eq!(backward.launch().threads_per_block(), 512);
                    assert_eq!(backward.launch().blocks_per_cluster(), 2);
                    assert_eq!(settings.exponential(), Exponential::Approximate);
                    assert!(!settings.reassociated_rows());
                    // Work handles are specific to a definition. Compare the effective programs after lowering, including
                    // the role branches and synchronization emitted by the schedule.
                    match implementation {
                        Backward::Explicit => explicit.push((registers, forward, backward)),
                        Backward::Derived => {
                            let (_, reference, gradient) =
                                explicit.iter().find(|(mode, ..)| *mode == registers).unwrap();
                            for (expected, actual) in [(reference, &forward), (gradient, &backward)] {
                                assert_eq!(actual.launch(), expected.launch());
                                assert_eq!(actual.shared_memory_bytes(), expected.shared_memory_bytes());
                                assert!(
                                    actual.module() == expected.module(),
                                    "different lowering for {tokens}, {registers:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_alternative_assignments() -> Result<(), Box<dyn Error>> {
        let (forward_layout, backward_layout) = alternative_layouts()?;
        for implementation in [Backward::Explicit, Backward::Derived] {
            let (forward, backward) = definitions(2048, implementation)?;
            let forward = forward.verify_with_limit(0)?;
            let backward = backward.verify_with_limit(0)?;
            let options = Options::default().with_mma(Mma::Tmem);
            let (settings, schedule) = forward_schedule(&forward, options.clone(), Some(forward_layout.clone()))?;
            assert_eq!(settings.exponential(), Exponential::Default);
            assert!(!settings.reassociated_rows());
            let forward = forward.compile(&Compiler, &target()?, &settings, &schedule)?;
            assert_eq!(forward.launch(), Launch::new(512)?);
            let (settings, schedule) = backward_schedule(&backward, options, Some(backward_layout.clone()))?;
            assert_eq!(settings.exponential(), Exponential::Default);
            assert!(!settings.reassociated_rows());
            let backward = backward.compile(&Compiler, &target()?, &settings, &schedule)?;
            assert_eq!(backward.launch().blocks_per_cluster(), 2);
        }
        Ok(())
    }

    #[test]
    fn test_unpack_schedule() -> Result<(), Box<dyn Error>> {
        let target = target()?;
        for (tokens, pack) in [(2048, 2), (8192, 2), (32768, 1)] {
            let unpack = unpack_definition(tokens)?;
            let unpack = unpack.verify_with_limit(32768)?;
            let (options, schedule) = unpack_schedule(&unpack, &target)?;
            assert_eq!(options.native_grid(), Some([tokens / (128 / pack), 32 / pack, 1]));
            let compiled = unpack.compile(&Compiler, &target, &options, &schedule)?;
            assert_eq!(compiled.launch(), Launch::new(128)?);
        }
        Ok(())
    }
}
