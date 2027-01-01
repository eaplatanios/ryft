//! Compiler report of the loop schedule that planning resolved for a kernel.
//!
//! [`Plan::report_schedule`] describes the implementation that emission will use, including the location of every copy
//! ring and the choices of an explicit schedule. A tuner compares these settings to recognize two requests that
//! generate the same code.

use ryft_core::{ArrayAddressing, ArrayIrOperation, ArrayOperation, ValueId};
use ryft_kernels::{
    KernelCompilerReport, KernelExtension, KernelInstructionLocation, KernelOperation, KernelSetting, VerifiedKernel,
};

use crate::kernels::gpu::lowering::memory::BulkStore;
use crate::kernels::gpu::lowering::{EntrySchedule, L2Prefetch, Plan, SharedMemory};
use crate::kernels::gpu::scheduling::explicit::OrdinaryChoices;
use crate::kernels::gpu::{GpuExtension, GpuOperation, Mma, Options};

impl SharedMemory {
    /// Reports the peak of the allocation, including alignment gaps. Adding view sizes would count both sides of a
    /// reused slot and the buffers of mutually exclusive regions. A placement scope can be a region of the kernel or a
    /// separate phase of a partitioned update.
    pub(super) fn report(&self, mut report: KernelCompilerReport) -> KernelCompilerReport {
        for (index, (array, alignment)) in self.buffers.iter().enumerate() {
            let offset = self.offsets[index];
            let bytes = ArrayAddressing::new(array.clone()).unwrap().storage_byte_len();
            let scope = match self.regions[index] {
                Some(scope) => format!("scope {scope}"),
                None => "fixed".to_owned(),
            };

            let mut placement = format!("{bytes} bytes at byte {offset}, {alignment}-byte alignment, {scope}");
            if let Some(Some(owner)) = self.slots.get(index) {
                placement.push_str(&format!(", reuses buffer {owner}"));
            }

            report = report.with_setting(format!("shared_buffer[{index}]"), KernelSetting::Applied(placement));
        }

        report.with_setting("shared_bytes", KernelSetting::Applied(self.bytes.to_string()))
    }
}

impl Plan {
    /// Reports the storage chosen for this launch. The schedule records individual transfer and barrier offsets.
    pub(crate) fn report_storage<Extension: GpuExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        options: &Options,
        mut report: KernelCompilerReport,
    ) -> KernelCompilerReport {
        if self.unjoined_arrays.is_some() {
            report = report.with_setting(
                "array_publication",
                KernelSetting::Applied("independent writes share a block barrier".into()),
            );
        }

        if self.grid_claim.is_some()
            && self.entry.pipeline().is_some()
            && options.loop_schedule().independent_progress()
        {
            report = report.with_setting(
                "independent_progress",
                KernelSetting::Applied("warp roles advance independently across grid claims".into()),
            );

            if let Some(panels) = self.entry.pipeline().and_then(|pipeline| pipeline.output_panel_releases()) {
                report = report.with_setting(
                    "output_panel_releases",
                    KernelSetting::Applied(format!(
                        "{panels} shared panels released after reads, global drain at grid exit",
                    )),
                );
            }

            if options.loop_schedule().continuous_inputs() {
                report = report.with_setting(
                    "continuous_inputs",
                    KernelSetting::Applied("input slots drain after the last grid claim".into()),
                );
            }
        }

        if let Some(layout) = &self.warp_layout {
            let roles = layout.assignments().map(|(role, range)| format!("{role:?} {range:?}")).collect::<Vec<_>>();
            report = report.with_setting("warp_layout", KernelSetting::Applied(roles.join(", ")));
            if let Some(initial) = layout.initial_registers() {
                let limits = layout.register_limits().unwrap();
                let count = layout.threads_per_block() * initial as usize;
                let key = if layout.has_per_warp_limits() {
                    "experimental_warp_register_limits"
                } else {
                    "unverified_register_limits"
                };

                report = report.with_setting(
                    key,
                    KernelSetting::Applied(format!("{initial} per thread, {count} per block, then {limits:?}")),
                );
            }
        }

        // Explicit products need not use the same matrix family as portable dots in this kernel.
        for (id, instruction) in kernel.definition().body().entry_region_ref().instructions_in_closure() {
            let family = match instruction.operation() {
                KernelOperation::Portable(ArrayIrOperation::Array(
                    ArrayOperation::Dot(_) | ArrayOperation::ScaledDot(_),
                )) => options.mma(),
                KernelOperation::Extension(extension) => match extension.operation() {
                    GpuOperation::WarpMma => Some(Mma::Warp),
                    GpuOperation::Wgmma { .. } => Some(Mma::Wgmma),
                    GpuOperation::BlockScaledMatmul => Some(Mma::Tmem),
                    GpuOperation::Tmem(access) if access.operation().accumulation().is_some() => Some(Mma::Tmem),
                    _ => continue,
                },
                _ => continue,
            };

            let accumulator = match family {
                Some(Mma::Warp) => "mma.sync in registers",
                Some(Mma::Wgmma) => "WGMMA in registers",
                Some(Mma::Tmem) => "tcgen05 in tensor memory",
                None => "scalar in registers",
            };

            report = report.with_setting(
                format!("accumulator[{},{}]", id.region().index(), id.index()),
                KernelSetting::Applied(accumulator.to_owned()),
            );
        }

        self.shared_memory.report(report)
    }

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

        if let Some(slot) = self.grid_claim {
            let offset = self.shared_memory.offsets[slot];
            let timing = if self.entry.pipeline().is_some() { "copy issuer after inputs, " } else { "" };
            report = report.with_setting(
                "dynamic_grid",
                KernelSetting::Applied(format!(
                    "{}response at byte {}, completion barrier at byte {}",
                    timing,
                    offset,
                    offset + 16,
                )),
            );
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
            EntrySchedule::Packed(_) => {
                return report.with_setting("loop_schedule", KernelSetting::Applied("packed transfer".into()));
            }
            EntrySchedule::Pipeline(products) => {
                report = report.with_setting("product_participants", KernelSetting::Applied(products.participants()));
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

                let descriptors = products.matrices().count() + usize::from(products.reduction().is_some());
                (family, products.description(), descriptors)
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
    use std::iter::successors;
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::{ArrayType, DataType};
    use ryft_kernels::{KernelCompiler, KernelCompilerConfiguration, KernelParameterAccess, KernelSchedule};
    use ryft_macros::kernel;
    use ryft_mlir::{Block, Context, Operation, Region, Value};

    use crate::kernels::gpu::lowering::tests::{assert_serializes, evaluate};
    use crate::kernels::gpu::scheduling::{
        LoopSchedule, LoopWork, ProductSchedule, Schedule, SharedOffset, TensorColumn, WarpLayout, WarpRole,
    };
    use crate::kernels::gpu::tests::{copy_definition, named_operations, operations, projection_definition};
    use crate::kernels::gpu::{Compiler, GpuExtension, Launch, Mma, Options, Target};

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
    fn test_plan_report_independent_progress() {
        /// Provides a normalized loop for checking the reported schedule.
        #[kernel(crate = "ryft_kernels", grid(tile = 2))]
        fn normalized(
            #[input(data_type = BF16, rank = 2, block = [256, 128], index = [tile, 0])] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = BF16, rank = 2)] values: &Array,
            #[output(data_type = BF16, shape = [512, 128], block = [256, 128], index = [tile, 0])] output: &mut Array,
        ) {
            let matrix = left.load();
            let right_tiles = right.tiles([128, 128]).pad(0.0);
            let value_tiles = values.tiles([128, 128]).pad(0.0);
            let mut total = zeros::<f32>([256, 128]);
            let mut scale = zeros::<f32>([256, 1]);
            for index in 0..4 {
                let operand = right_tiles.load([index as u32, 0u32]);
                let value = value_tiles.load([index as u32, 0u32]);
                let projected = matrix.dot::<f32>(operand.transpose([1, 0]));
                let peak = projected.reduce_max_keep_dims([1]);
                total = total * peak + (projected as bf16).dot::<f32>(value);
                scale += peak;
            }
            output.store((total / scale) as bf16);
        }

        let matrix = ArrayType::new_static(DataType::BF16, [512, 128]);
        let definition = normalized::definition(&matrix, &matrix, &matrix).unwrap();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let body = work.entry().only_loop().unwrap().body();
        let schedule_for = |initialize: bool, pair: bool| {
            Schedule::single_block(&work, |pipeline| {
                let projection = body.product(0)?;
                pipeline.update_at(&body.product(1)?, TensorColumn::new(256)?)?;
                pipeline.project_at(&projection, TensorColumn::new(0)?)?;
                pipeline.stage_invariant(&projection)?;
                pipeline.publish_prefix(NonZeroUsize::new(96).unwrap())?;
                if pair {
                    pipeline.pair_row_warps()?;
                }
                if initialize {
                    pipeline.initialize_with_update(&body.product(1)?)?;
                }
                pipeline.copy_ring_at(SharedOffset::new(134144))?;
                pipeline.shared_at(SharedOffset::new(68608), SharedOffset::new(3072), SharedOffset::new(0))
            })
            .unwrap()
            .with_dynamic_grid_after_inputs()
            .unwrap()
        };
        let order = schedule_for(false, false);
        let layout = |redistribute| {
            WarpLayout::new(|roles| {
                roles.assign(WarpRole::Rows, 0..8)?;
                roles.assign(WarpRole::Correction, 8..12)?;
                roles.assign(WarpRole::Matrix, 12..13)?;
                roles.assign(WarpRole::Store, 13..14)?;
                roles.assign(WarpRole::Copy, 14..15)?;
                roles.assign(WarpRole::Reserve, 15..16)?;
                if redistribute {
                    // SAFETY: This test inspects the module without launching it.
                    unsafe { roles.registers([192, 192, 72, 56])? };
                }
                Ok(())
            })
            .unwrap()
        };
        let options = Options::default().with_mma(Mma::Tmem).with_warp_layout(layout(false));
        let together = options.clone().with_loop_schedule(order.clone());
        let initialized =
            options.clone().with_loop_schedule(schedule_for(true, false).with_independent_progress().unwrap());
        let paired = options.clone().with_loop_schedule(schedule_for(true, true).with_independent_progress().unwrap());
        let order = order.with_independent_progress().unwrap();
        let continuous = options.clone().with_loop_schedule(order.clone().with_continuous_inputs().unwrap());
        let panels = options.clone().with_loop_schedule(order.clone().with_output_panel_releases().unwrap());
        let combined = options
            .clone()
            .with_loop_schedule(order.clone().with_continuous_inputs().unwrap().with_output_panel_releases().unwrap());
        let independent = options.with_loop_schedule(order);
        let target = pipeline_target();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let joined = Compiler.report(&kernel, &target, &together, &schedule);
        let report = Compiler.report(&kernel, &target, &independent, &schedule);
        joined.require_applied("dynamic_grid").unwrap();
        report.require_applied("dynamic_grid").unwrap();
        assert!(!joined.settings().contains_key("independent_progress"));
        assert_eq!(
            report.settings()["independent_progress"],
            KernelSetting::Applied("warp roles advance independently across grid claims".into()),
        );
        assert_ne!(
            Compiler.configuration_key(&target, &together, &schedule).unwrap(),
            Compiler.configuration_key(&target, &independent, &schedule).unwrap(),
        );
        assert_ne!(
            Compiler.code_generation_key(&target, &together, &joined).unwrap(),
            Compiler.code_generation_key(&target, &independent, &report).unwrap(),
        );

        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &independent, &schedule).unwrap();
        // The ordinary independent schedule retains one full wait inside the grid.
        let [full] = named_operations(&module, "nvvm.cp.async.bulk.wait_group");
        assert!(!full.has_attribute("read"));
        assert!(
            successors(Some(full), |op| op.parent_operation().unwrap()).any(|op| op.name().as_str() == Ok("scf.while"))
        );
        assert!(!report.settings().contains_key("output_panel_releases"));

        for (baseline, trial) in [(&independent, &panels), (&continuous, &combined)] {
            let previous = Compiler.report(&kernel, &target, baseline, &schedule);
            let selected = Compiler.report(&kernel, &target, trial, &schedule);
            selected.require_applied("output_panel_releases").unwrap();
            assert_ne!(
                Compiler.configuration_key(&target, baseline, &schedule).unwrap(),
                Compiler.configuration_key(&target, trial, &schedule).unwrap()
            );
            assert_ne!(
                Compiler.code_generation_key(&target, baseline, &previous).unwrap(),
                Compiler.code_generation_key(&target, trial, &selected).unwrap()
            );
            let emitted = Compiler.module(&context, &kernel, &target, trial, &schedule).unwrap();
            let [grid] = named_operations(&emitted, "scf.while");
            let [first_commit, last_commit] = named_operations(&emitted, "nvvm.cp.async.bulk.commit.group");
            let [first_read, last_read, drain] = named_operations(&emitted, "nvvm.cp.async.bulk.wait_group");
            let issuer = first_commit.parent_block().unwrap();
            assert_eq!(last_commit.parent_block().unwrap(), issuer);
            for (op, remaining) in [(first_read, 1), (last_read, 0)] {
                assert_eq!(op.parent_block().unwrap(), issuer);
                assert!(op.has_attribute("read"));
                assert_eq!(op.integer_attribute("group").unwrap().signless_value(), remaining);
                assert!(successors(Some(op), |op| op.parent_operation().unwrap()).any(|op| op == grid));
            }
            assert!(!drain.has_attribute("read"));
            assert_eq!(drain.integer_attribute("group").unwrap().signless_value(), 0);
            let branch = drain.parent_operation().unwrap().unwrap();
            let outer = grid.parent_block().unwrap().unwrap();
            assert_eq!(branch.parent_block().unwrap(), Some(outer));
            // A wait outside the loop but before its first iteration would not drain the writes.
            let mut after = outer.operations_after(&grid).unwrap().map(Result::unwrap);
            assert_eq!(after.find(|op| *op == branch || op.name().as_str() == Ok("gpu.barrier")), Some(branch));
            assert!(after.any(|op| op.name().as_str() == Ok("gpu.barrier")));
            assert_serializes(&emitted);
        }
        let carried = Compiler.report(&kernel, &target, &continuous, &schedule);
        carried.require_applied("continuous_inputs").unwrap();
        assert!(!report.settings().contains_key("continuous_inputs"));
        assert_ne!(
            Compiler.code_generation_key(&target, &independent, &report).unwrap(),
            Compiler.code_generation_key(&target, &continuous, &carried).unwrap(),
        );
        assert_ne!(
            Compiler.configuration_key(&target, &independent, &schedule).unwrap(),
            Compiler.configuration_key(&target, &continuous, &schedule).unwrap(),
        );
        let carried = Compiler.module(&context, &kernel, &target, &continuous, &schedule).unwrap();
        assert_serializes(&carried);

        // With one uniform limit for four different control roles, the group makes one adjustment before the branch.
        // Each role advances its own grid loop.
        let assigned = independent.clone().with_warp_layout(layout(true));
        let specialized = Compiler.module(&context, &kernel, &target, &assigned, &schedule).unwrap();
        let changes: [_; 3] = named_operations(&specialized, "nvvm.setmaxregister");
        assert_eq!(changes.map(|op| op.integer_attribute("regCount").unwrap().signless_value()), [192, 72, 56]);
        let loops: [_; 6] = named_operations(&specialized, "scf.while");
        let control = changes[2].parent_block().unwrap().unwrap();
        for visit in &loops[2..] {
            assert!(visit.parent_block().unwrap() != Some(control));
            assert!(
                successors(Some(*visit), |op| op.parent_operation().unwrap())
                    .any(|op| op.parent_block().unwrap() == Some(control))
            );
        }
        assert_serializes(&specialized);

        let [request] = named_operations(&module, "nvvm.clusterlaunchcontrol.try.cancel");
        let grid = request.parent_operation().unwrap().unwrap().parent_operation().unwrap().unwrap();
        assert_eq!(grid.name().as_str(), Ok("scf.while"));
        let [_] = named_operations(&module, "nvvm.tcgen05.alloc");
        let [_] = named_operations(&module, "nvvm.tcgen05.dealloc");
        for op in operations(&module) {
            if matches!(
                op.name().as_str(),
                Ok("gpu.barrier"
                    | "nvvm.tcgen05.alloc"
                    | "nvvm.tcgen05.dealloc"
                    | "nvvm.mbarrier.init"
                    | "nvvm.mbarrier.inval")
            ) {
                let mut parent = op.parent_operation().unwrap();
                while let Some(ancestor) = parent {
                    assert_ne!(ancestor, grid, "unexpected {} in the grid loop", op.name());
                    parent = ancestor.parent_operation().unwrap();
                }
            }
        }
        let first = Compiler.report(&kernel, &target, &initialized, &schedule);
        assert_ne!(
            Compiler.code_generation_key(&target, &independent, &report).unwrap(),
            Compiler.code_generation_key(&target, &initialized, &first).unwrap(),
        );
        let replaced = Compiler.module(&context, &kernel, &target, &initialized, &schedule).unwrap();
        let paired_report = Compiler.report(&kernel, &target, &paired, &schedule);
        assert_ne!(
            Compiler.code_generation_key(&target, &initialized, &first).unwrap(),
            Compiler.code_generation_key(&target, &paired, &paired_report).unwrap(),
        );
        let pairs = Compiler.module(&context, &kernel, &target, &paired, &schedule).unwrap();
        let [launch] = named_operations(&pairs, "gpu.launch");
        let block = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
        let thread = block.argument(3).unwrap().as_ref();
        let [publish] = named_operations(&pairs, "llvm.nvvm.barrier.cta.arrive.count");
        let consumers = named_operations::<2>(&pairs, "llvm.nvvm.barrier.cta.sync.count");
        // Check every physical lane on both sides. The correction group visits each row group in turn, using a
        // different identifier for each producer warp.
        for (group, consumer) in consumers.iter().enumerate() {
            for lane in 0..128 {
                let row = 128 * group + lane;
                for (op, tid) in [(publish, row), (*consumer, 256 + lane)] {
                    let id = evaluate(op.operand_value(0).unwrap(), vec![(thread, tid)]);
                    assert_eq!(id, 3 + row / 32);
                    assert_eq!(evaluate(op.operand_value(1).unwrap(), vec![]), 64);
                }
            }
        }
        assert_serializes(&pairs);

        // Two 128-wide updates. A prefix uses six instructions, and its tail uses two more. Even the first tail must
        // accumulate. Only the local loop visit resets at a claim.
        for (module, overwrite) in [(&module, false), (&replaced, true)] {
            let updates = named_operations::<16>(module, "llvm.nvvm.tcgen05.mma.tensor");
            for (i, op) in updates.iter().enumerate() {
                let iteration = op.parent_block().unwrap().unwrap().argument(0).unwrap().as_ref();
                for visit in 0..4 {
                    let enabled = evaluate(op.operand_value(4).unwrap(), vec![(iteration, visit)]);
                    assert_eq!(enabled != 0, !overwrite || i % 8 != 0 || visit != 0);
                }
            }
            assert_serializes(module);
        }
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
                    (
                        "product_participants",
                        "rows and accumulator readout by threads 0..128, products by thread 128, \
                         bulk tile copies by thread 160, \
                         arrivals for initial, inputs, projections, rows, releases and scales in slot order \
                         [[4, 1, 1, 1, 1, 4, 4, 1, 1]]",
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
