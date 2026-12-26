//! Compiler report of the loop schedule that planning resolved for a kernel.
//!
//! [`Plan::report_schedule`] describes the implementation that emission will use, including the location of every copy
//! ring and the choices of an explicit schedule. A tuner compares these settings to recognize two requests that
//! generate the same code.

use ryft_kernels::{
    KernelCompilerReport, KernelExtension, KernelInstructionLocation, KernelOperation, KernelSetting, VerifiedKernel,
};

use crate::kernels::gpu::lowering::memory::BulkStore;
use crate::kernels::gpu::lowering::{EntrySchedule, L2Prefetch, Plan};
use crate::kernels::gpu::scheduling::explicit::OrdinaryChoices;

impl Plan {
    /// Records the resolved schedule. An automatic miss leaves the ordinary implementation active and exposes the
    /// failed constraint separately so that a tuner can ignore the diagnostic.
    pub(crate) fn report_schedule<Extension: KernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        mut report: KernelCompilerReport,
    ) -> KernelCompilerReport {
        let (family, order, descriptors) = match &self.entry {
            EntrySchedule::Ordinary => {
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

                for id in self.matrix.stores.keys() {
                    report = report.with_setting(
                        format!("product_store[{},{}]", id.region().index(), id.index()),
                        KernelSetting::Applied("cp.async.bulk.tensor".into()),
                    );
                }

                for (id, store) in &self.bulk_stores {
                    match store {
                        // The kernel and the target already determine these copies.
                        BulkStore::Copy(_) => {}
                        BulkStore::Add(_) => {
                            report = report.with_setting(
                                format!("bulk_reduction[{},{}]", id.region().index(), id.index()),
                                KernelSetting::Applied("cp.async.bulk.tensor".into()),
                            );
                        }
                    }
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
                            "response at byte {offset}, completion barrier at byte {}",
                            offset + 16,
                        )),
                    );
                }

                if self.pipeline_stages() > 0 {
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
                        report = report.with_setting(
                            format!("copy_ring[{},{}]", id.region().index(), id.index()),
                            KernelSetting::Applied(format!("{} stages at byte {}", pipeline.stages(), offset)),
                        );
                    }
                }

                return report.with_setting("loop_schedule", KernelSetting::Applied("ordinary".into()));
            }
            EntrySchedule::Pipeline(products) => {
                let offset = self.shared_memory.offsets[self.pipeline_barriers.unwrap()];
                report = report.with_setting("product_placement", KernelSetting::Applied(products.placement(offset)));
                ("product_pipeline", products.description(), products.matrices().len())
            }
            EntrySchedule::Dual(products) => {
                let offset = self.shared_memory.offsets[self.pipeline_barriers.unwrap()];
                report = report.with_setting("product_placement", KernelSetting::Applied(products.placement(offset)));
                let family = if products.is_collective() {
                    let status = if products.verifies_protocol() { "verified" } else { "unverified" };
                    report = report.with_setting("collective_protocol", KernelSetting::Applied(status.into()));
                    "collective"
                } else {
                    "independent"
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
    if choices.copy_warp {
        report = report.with_setting("copy_warp", KernelSetting::Applied("last warp".into()));
    }

    for order in choices.wgmma.values() {
        let id = order.instruction();
        report = report.with_setting(
            format!("wgmma_order[{},{}]", id.region().index(), id.index()),
            KernelSetting::Applied(order.to_string()),
        );
    }

    for (&position, role) in &choices.rows {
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

    if let Some(store) = choices.launch_store {
        report = report.with_setting("launch_dependents", KernelSetting::Applied(format!("before {store}")));
    }

    if choices.barrier_tests {
        report = report.with_setting("test_barriers", KernelSetting::Applied("tensor memory".into()));
    }

    if let Some([first, second]) = choices.register_limits {
        let initial = first.midpoint(second);
        report = report.with_setting(
            "unverified_register_limits",
            KernelSetting::Applied(format!("{initial} per thread, then [{first}, {second}]")),
        );
    }

    report
}
