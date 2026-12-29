//! Compiler report of the loop schedule that planning resolved for a kernel.
//!
//! [`Plan::report_schedule`] describes the implementation that emission will use, including the location of every copy
//! ring and the choices of an explicit schedule. A tuner compares these settings to recognize two requests that
//! generate the same code.

use ryft_core::ValueId;
use ryft_kernels::{
    KernelCompilerReport, KernelExtension, KernelInstructionLocation, KernelOperation, KernelSetting, VerifiedKernel,
};

use crate::kernels::gpu::lowering::memory::BulkStore;
use crate::kernels::gpu::lowering::{EntrySchedule, L2Prefetch, Plan};
use crate::kernels::gpu::scheduling::explicit::OrdinaryChoices;

impl Plan {
    /// Records the selected implementation separately from any failed constraints so that a tuner can ignore the
    /// reasons for skipping earlier candidates.
    pub(crate) fn report_schedule<Extension: KernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        mut report: KernelCompilerReport,
    ) -> KernelCompilerReport {
        if let Some(reason) = &self.rejected_schedule {
            report = report.with_setting("schedule_fallback", KernelSetting::Ignored(reason.clone()));
        }

        let (family, order, descriptors) = match &self.entry {
            EntrySchedule::Ordinary => {
                if let Some((count, width)) = self.channel_groups {
                    report = report.with_setting(
                        "channel_groups",
                        KernelSetting::Applied(format!("{count} groups of {width} columns")),
                    );
                }

                if let Some((id, reason)) = self.product_fallback {
                    let instruction = kernel.definition().body().instruction(id).unwrap();
                    let location = KernelInstructionLocation::new(id, instruction.provenance().clone());
                    report = report
                        .with_setting("product_pipeline", KernelSetting::Ignored(format!("{reason} at {location}")));
                }

                for (&id, ring) in &self.product_rings {
                    let setting = match ring {
                        Ok(ring) => KernelSetting::Applied(format!("{} stages", ring.stages())),
                        Err(reason) => {
                            let instruction = kernel.definition().body().instruction(id).unwrap();
                            let location = KernelInstructionLocation::new(id, instruction.provenance().clone());
                            KernelSetting::Ignored(format!("{reason} at {location}"))
                        }
                    };
                    report =
                        report.with_setting(format!("product_loop[{},{}]", id.region().index(), id.index()), setting);
                }

                for (&id, issues) in &self.wgmma_pairs {
                    report = report.with_setting(
                        format!("wgmma_pair[{},{}]", id.region().index(), id.index()),
                        KernelSetting::Applied(format!("{issues} issues with a shared final wait")),
                    );
                }

                for &id in self.matrix.stores.keys() {
                    let store = if self.deferred_store == Some(id) {
                        "cp.async.bulk.tensor in a second warpgroup during the next program"
                    } else {
                        "cp.async.bulk.tensor"
                    };
                    report = report.with_setting(
                        format!("product_store[{},{}]", id.region().index(), id.index()),
                        KernelSetting::Applied(store.into()),
                    );
                }

                // The scratch budget can change a bulk store into per-thread stores from registers.
                for (id, store) in &self.bulk_stores {
                    let (name, operation) = match store {
                        BulkStore::Copy(_) => {
                            // Only a complete tile with its own shared slot can select this transfer by budget.
                            let source = kernel.definition().body().instruction(*id).unwrap().inputs()[1];
                            let value = ValueId::new(id.region(), source);
                            if self.channel_groups.is_some()
                                || self.storage.binary_search_by_key(&value, |(id, _)| *id).is_err()
                            {
                                continue;
                            }
                            ("bulk_store", "cp.async.bulk")
                        }
                        BulkStore::Add(_) => ("bulk_reduction", "cp.async.bulk.tensor"),
                    };
                    report = report.with_setting(
                        format!("{name}[{},{}]", id.region().index(), id.index()),
                        KernelSetting::Applied(operation.into()),
                    );
                }

                report = report_choices(kernel, &self.choices, report);

                for L2Prefetch { instruction, parameter, offset, bytes } in &self.l2_prefetches {
                    report = report.with_setting(
                        format!("l2_prefetch[{},{}]", instruction.region().index(), instruction.index()),
                        KernelSetting::Applied(format!("parameter {parameter}, {bytes} bytes at byte {offset}")),
                    );
                }

                if let Some(slot) = self.grid_claim {
                    let offset = self.shared_memory.offsets[slot];
                    report = report.with_setting(
                        "dynamic_grid",
                        KernelSetting::Applied(format!(
                            "response at byte {}, completion barrier at byte {}",
                            offset,
                            offset + 16,
                        )),
                    );
                }

                if let (Some(stream), Some(slot)) = (&self.stream, self.stream_storage) {
                    report = stream.report(self.shared_memory.offsets[slot], report);
                }

                if self.pipeline_stages() > 0 || !self.transfers.loads().is_empty() {
                    // An image or gather transfer can fall back even if another copy still uses TMA.
                    // Two identical ring layouts can leave different gaps for the other live buffers. Include their
                    // resolved locations too, in storage order, so tuning trials distinguish the generated addresses.
                    let memory = &self.shared_memory;
                    report = report.with_setting(
                        "shared_placement",
                        KernelSetting::Applied(format!(
                            "{} bytes per block, {}-byte alignment, byte offsets {:?}",
                            memory.bytes, memory.alignment, memory.offsets,
                        )),
                    );
                }

                for pipeline in self.pipelines.values() {
                    for load in pipeline.loads() {
                        let id = load.instruction();
                        let index = self.storage.binary_search_by_key(&load.output(), |(value, _)| *value).unwrap();
                        let offset = self.shared_memory.offsets[index];

                        // Loads at the same depth and offset can use different transfers. Keep the instruction
                        // with its ring so the key records which loads use transaction barriers.
                        let copy = self.pipeline_copy(id);

                        report = report.with_setting(
                            format!("copy_ring[{},{}]", id.region().index(), id.index()),
                            KernelSetting::Applied(format!(
                                "{} stages at byte {} via {}{}",
                                pipeline.stages(),
                                offset,
                                copy,
                                if load.shared() { " for both blocks" } else { "" },
                            )),
                        );
                    }
                }

                return report.with_setting("loop_schedule", KernelSetting::Applied("ordinary".into()));
            }
            EntrySchedule::Pipeline(products) => {
                let offset = self.shared_memory.offsets[self.pipeline_barriers.unwrap()];
                report = report.with_setting("product_placement", KernelSetting::Applied(products.placement(offset)));
                ("single_block", products.description(), products.matrices().len())
            }
            EntrySchedule::Dual(products) => {
                let offset = self.shared_memory.offsets[self.pipeline_barriers.unwrap()];
                report = report.with_setting("product_placement", KernelSetting::Applied(products.placement(offset)));
                let family = if products.is_split_products() {
                    let status = if products.verifies_protocol() { "verified" } else { "unverified" };
                    report = report.with_setting("split_product_protocol", KernelSetting::Applied(status.into()));
                    "split_products"
                } else {
                    "whole_products"
                };
                (family, products.description(), products.matrices().count() + 1)
            }
        };

        let descriptors = descriptors + self.tma_copies.len();
        let resources = format!("{} shared bytes per block, {} tensor maps", self.shared_memory.bytes, descriptors);

        report
            .with_setting("loop_schedule", KernelSetting::Applied(family.into()))
            .with_setting("product_pipeline", KernelSetting::Applied("tcgen05".into()))
            .with_setting("product_order", KernelSetting::Applied(order))
            .with_setting("product_resources", KernelSetting::Applied(resources))
    }
}

/// Records the commit boundaries, warp roles and launch settings of an explicit schedule for the ordinary walk.
fn report_choices<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    choices: &OrdinaryChoices,
    mut report: KernelCompilerReport,
) -> KernelCompilerReport {
    if choices.copy_warp() {
        report = report.with_setting("copy_warp", KernelSetting::Applied("last warp".into()));
    }

    for order in choices.wgmma().values() {
        let id = order.instruction();
        report = report.with_setting(
            format!("wgmma_order[{},{}]", id.region().index(), id.index()),
            KernelSetting::Applied(order.to_string()),
        );
    }

    for (&position, role) in choices.rows() {
        let id = role.instruction();
        let instruction = kernel.definition().body().instruction(position).unwrap();
        let transfer = match instruction.operation() {
            KernelOperation::AsyncCopy(_) => Some("copy"),
            KernelOperation::Wait(_) => Some("wait"),
            _ => None,
        };

        if let Some(operation) = transfer {
            report = report.with_setting(
                format!("{operation}_warps[{},{}]", id.region().index(), id.index()),
                KernelSetting::Applied(format!("{:?}", role.warps())),
            );
            continue;
        }

        let destination = if !role.publishes() {
            "registers"
        } else if instruction.outputs().is_empty() {
            "reference"
        } else {
            "shared memory"
        };

        report = report.with_setting(
            format!("row_warps[{},{}]", id.region().index(), id.index()),
            KernelSetting::Applied(format!("{:?}, strip width {}, {destination}", role.warps(), role.columns())),
        );
    }

    if let Some(store) = choices.launch_store() {
        report = report.with_setting("launch_dependents", KernelSetting::Applied(format!("before {store}")));
    }

    if choices.barrier_tests() {
        report = report.with_setting("test_barriers", KernelSetting::Applied("tensor memory".into()));
    }

    if let Some([first, second]) = choices.register_limits() {
        let initial = first.midpoint(second);
        report = report.with_setting(
            "unverified_register_limits",
            KernelSetting::Applied(format!("{initial} per thread, then [{first}, {second}]")),
        );
    }

    report
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayType, DataType};
    use ryft_kernels::{KernelParameterAccess, KernelSchedule};

    use crate::kernels::gpu::scheduling::{LoopSchedule, LoopWork, ProductSchedule, Schedule};
    use crate::kernels::gpu::tests::{copy_definition, projection_definition};
    use crate::kernels::gpu::{GpuExtension, Launch, Mma, Options, Target};

    use super::*;

    /// Plans `kernel` and returns the settings that the plan records in a report without other settings.
    fn settings<Extension: GpuExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: KernelSchedule,
    ) -> BTreeMap<String, KernelSetting> {
        let plan = Plan::new(kernel, target, options, &schedule).unwrap();
        plan.report_schedule(kernel, KernelCompilerReport::new(schedule, schedule)).settings().clone()
    }

    /// Provides the shared memory budget for both the product pipeline and its ordinary fallback.
    fn pipeline_target() -> Target {
        Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap()
    }

    #[test]
    fn test_plan_report_schedule() {
        let definition = copy_definition(ArrayType::scalar(DataType::I32));
        let kernel = definition.verify().unwrap();
        let target = Target::new(12, 1).unwrap();
        assert_eq!(
            settings(&kernel, &target, &Options::default(), KernelSchedule::new()),
            BTreeMap::from([("loop_schedule".to_string(), KernelSetting::Applied("ordinary".into()))]),
        );
    }

    #[test]
    fn test_plan_report_schedule_product_pipeline() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let automatic = settings(&kernel, &pipeline_target(), &options, schedule);
        assert_eq!(
            automatic,
            BTreeMap::from(
                [
                    ("loop_schedule", "single_block"),
                    ("pipeline_stages", "2"),
                    (
                        "product_order",
                        "4 computation warps, 1 matrix warp, 1 copy warp, 1 × 32 channels, project then update",
                    ),
                    ("product_pipeline", "tcgen05"),
                    (
                        "product_placement",
                        "128 tensor columns, sum at 0..32, intermediate slots at [32, 64], invariant input at 96..112, \
                         copy ring at byte 32, completion bytes [8224..8296]",
                    ),
                    ("product_resources", "8296 shared bytes per block, 0 tensor maps"),
                ]
                .map(|(name, value)| (name.to_string(), KernelSetting::Applied(value.into()))),
            ),
        );

        // Requiring the schedule that the automatic choice selects changes nothing in the report.
        let required = options.clone().with_loop_schedule(LoopSchedule::Products(ProductSchedule::SingleBlock));
        assert_eq!(settings(&kernel, &pipeline_target(), &required, schedule), automatic);

        let ordinary = options.with_loop_schedule(LoopSchedule::Ordinary);
        assert_eq!(
            settings(&kernel, &pipeline_target(), &ordinary, schedule),
            BTreeMap::from(
                [
                    ("copy_ring[1,2]", "2 stages at byte 16464 via cp.async.bulk"),
                    ("copy_ring[1,8]", "2 stages at byte 20560 via cp.async.bulk"),
                    ("loop_schedule", "ordinary"),
                    ("pipeline_stages", "2"),
                    (
                        "shared_placement",
                        "49744 bytes per block, 16-byte alignment, byte offsets [16464, 20560, 24656, 41552, 41040, \
                         41552, 0, 16, 16400, 16416, 16432, 16448]",
                    ),
                ]
                .map(|(name, value)| (name.to_string(), KernelSetting::Applied(value.into()))),
            ),
        );
    }

    #[test]
    fn test_plan_report_schedule_product_fallback() {
        let definition = projection_definition::<1, 32, 1>(32, 32)
            .with_parameter_access(0, KernelParameterAccess::ReadWrite)
            .unwrap();
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let mut settings = settings(&kernel, &pipeline_target(), &options, schedule);

        // The automatic miss names the instruction that caused it and leaves the ordinary schedule applied.
        let Some(KernelSetting::Ignored(reason)) = settings.remove("product_pipeline") else {
            panic!("expected an ignored product pipeline")
        };
        assert!(reason.starts_with("a read-write parameter can change a staged input at ^1[12] "));
        assert_eq!(
            settings,
            BTreeMap::from(
                [
                    ("copy_ring[1,2]", "2 stages at byte 24656 via cp.async.bulk"),
                    ("copy_ring[1,8]", "2 stages at byte 28752 via cp.async.bulk"),
                    ("loop_schedule", "ordinary"),
                    ("pipeline_stages", "2"),
                    (
                        "shared_placement",
                        "57936 bytes per block, 16-byte alignment, byte offsets [24656, 28752, 32848, 49744, 49232, \
                         49744, 0, 8192, 8208, 24592, 24608, 24624, 24640]",
                    ),
                ]
                .map(|(name, value)| (name.to_string(), KernelSetting::Applied(value.into()))),
            ),
        );
    }

    #[test]
    fn test_plan_report_schedule_choices() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let target = pipeline_target();

        // SAFETY: The test never launches the kernel.
        let schedule = unsafe { Schedule::ordinary(&work).with_register_limits([32, 64]) }.unwrap();
        let options = Options::default().with_launch(Launch::new(256).unwrap()).with_loop_schedule(schedule);
        assert_eq!(
            settings(&kernel, &target, &options, KernelSchedule::new()),
            BTreeMap::from(
                [("loop_schedule", "ordinary"), ("unverified_register_limits", "48 per thread, then [32, 64]")]
                    .map(|(name, value)| (name.to_string(), KernelSetting::Applied(value.into()))),
            ),
        );
    }
}
