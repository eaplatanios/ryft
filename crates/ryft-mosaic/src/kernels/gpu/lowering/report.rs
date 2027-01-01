//! Compiler report of the loop schedule that planning resolved for a kernel.
//!
//! [`Plan::report_schedule`] describes the implementation that emission will use, including the location of every copy
//! ring and the choices of an explicit schedule. A tuner compares these settings to recognize two requests that
//! generate the same code.
//!
//! [`Plan::report_storage`] adds the facts that explain these choices, namely the matrix family and the accumulator of
//! each product, the threads that have each role, and the bytes of every shared buffer and of every lifetime. They
//! follow from the choices above, so they are not part of the key of the generated code.
//!
//! [`report_blockers`] describes a rejected kernel. Planning stops at the first error, but a caller that only learns
//! about this one has to try again to find the next. The report therefore looks for a relaxed request that the compiler
//! admits and restores one constraint at a time to find those that reject the kernel on their own.

use std::collections::BTreeMap;
use std::ops::Range;

use ryft_core::{ArrayAddressing, ArrayIrOperation, ArrayOperation, ValueId};
use ryft_kernels::{
    KernelCompilerReport, KernelExtension, KernelInstructionLocation, KernelOperation, KernelSchedule, KernelSetting,
    VerifiedKernel,
};

use crate::kernels::gpu::lowering::memory::BulkStore;
use crate::kernels::gpu::lowering::{EntrySchedule, L2Prefetch, Plan, SharedMemory};
use crate::kernels::gpu::scheduling::explicit::{OrdinaryChoices, describe_launch};
use crate::kernels::gpu::{Compiler, Error, GpuExtension, GpuOperation, Mma, Options, Target};

impl SharedMemory {
    /// Reports the peak of the allocation, including alignment gaps. Adding view sizes would count both sides of a
    /// reused slot and the buffers of mutually exclusive regions. A placement scope can be a region of the kernel or a
    /// separate phase of a partitioned update.
    ///
    /// Each lifetime also has a total. Its bytes count overlapping buffers once, and its range ends at the last byte
    /// that is in use during that lifetime. The largest of these ends is the peak.
    pub(super) fn report(&self, mut report: KernelCompilerReport) -> KernelCompilerReport {
        let mut scopes = BTreeMap::<Option<usize>, Vec<Range<usize>>>::new();
        for (index, (array, alignment)) in self.buffers.iter().enumerate() {
            let offset = self.offsets[index];
            let bytes = ArrayAddressing::new(array.clone()).unwrap().storage_byte_len();
            scopes.entry(self.regions[index]).or_default().push(offset..offset + bytes);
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

        for (scope, mut ranges) in scopes {
            ranges.sort_unstable_by_key(|range| range.start);
            let start = ranges[0].start;
            let mut end = start;
            let mut bytes = 0;
            for range in ranges {
                bytes += range.end.saturating_sub(range.start.max(end));
                end = end.max(range.end);
            }

            let scope = scope.map_or_else(|| "fixed".to_owned(), |scope| scope.to_string());
            report = report.with_setting(
                format!("shared_scope[{scope}]"),
                KernelSetting::Applied(format!("{bytes} bytes in {start}..{end}")),
            );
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

        for (id, instruction) in kernel.definition().body().entry_region_ref().instructions_in_closure() {
            let Some(family) = self.matrix_family(instruction.operation(), options) else { continue };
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

        report = report.with_setting("thread_roles", KernelSetting::Applied(self.thread_roles(kernel, options)));
        self.shared_memory.report(report)
    }

    /// Describes the threads of a block that have each role. The settings of an explicit schedule list the warps of
    /// individual instructions separately.
    fn thread_roles<Extension: GpuExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        options: &Options,
    ) -> String {
        match &self.entry {
            EntrySchedule::Pipeline(products) => return products.participants(),
            EntrySchedule::Registers(products) => return products.participants(),
            EntrySchedule::Dual(products) => return products.participants(),
            EntrySchedule::Fragments(pipeline) => return pipeline.participants(),
            EntrySchedule::Ordinary | EntrySchedule::Packed(_) => {}
        }

        let product_roles = self.product_roles();
        if let Some(stream) = &self.stream {
            return stream.participants(&product_roles);
        }

        let computation = product_roles.computation();
        let copies = product_roles.copies().start / 32;
        let issuer = product_roles.issuers().start;
        let mut roles = match &self.warp_layout {
            Some(layout) => {
                layout.assignments().map(|(role, range)| format!("{role:?} by warps {range:?}")).collect::<Vec<_>>()
            }
            None => vec![format!("program by threads {computation:?}")],
        };

        let pair = if self.launch.blocks_per_program() > 1 { " in the first block" } else { "" };
        let mut groups = 0;
        let mut rings = false;
        let mut products = false;
        for (id, instruction) in kernel.definition().body().entry_region_ref().instructions_in_closure() {
            groups += usize::from(matches!(instruction.operation(), KernelOperation::AsyncCopy(_)));
            if self.matrix_family(instruction.operation(), options).flatten() == Some(Mma::Tmem) {
                let ring = self.has_product_ring(id.region()) || self.leads_product_ring(id);
                rings |= ring;
                products |= !ring;
            }
        }

        if products {
            roles.push(format!("products by thread {issuer}{pair}"));
        }

        if rings {
            roles.push(format!("products in a ring by one thread of warp {}{pair}", issuer / 32));
            roles.push(format!("copies of their tiles by one thread of warp {copies}"));
        }

        if self.has_copy_warp(groups) {
            roles.push(format!("other copies by warp {copies}"));
        } else if self.pipeline_barriers.is_some() && !self.pipelines.is_empty() {
            roles.push(format!("bulk tile copies by one thread of warp {}", product_roles.copy_issuer() / 32));
        }

        if !self.matrix.prefetches.is_empty() && !self.specialized() {
            roles.push(format!("matrix prefetches by threads {:?}", product_roles.copy_threads(self.producers)));
        }

        if self.deferred_store.is_some() {
            // The warpgroup after the computation only stores the result of the preceding program.
            let threads = computation.end..product_roles.threads();
            roles.push(format!("stores of the preceding program by threads {threads:?}"));
        }

        roles.join(", ")
    }

    /// Returns the instruction family that computes a matrix product, where the inner value is [`None`] for a scalar
    /// product. Returns [`None`] for all other operations. An explicit product need not use the same family as the
    /// portable products in its kernel.
    fn matrix_family<Extension: GpuExtension>(
        &self,
        operation: &KernelOperation<Extension>,
        options: &Options,
    ) -> Option<Option<Mma>> {
        match operation {
            KernelOperation::Portable(ArrayIrOperation::Array(
                ArrayOperation::Dot(_) | ArrayOperation::ScaledDot(_),
            )) => Some(options.mma()),
            KernelOperation::Extension(extension) => match extension.operation() {
                GpuOperation::WarpMma => Some(Some(Mma::Warp)),
                GpuOperation::Wgmma { .. } => Some(Some(Mma::Wgmma)),
                GpuOperation::BlockScaledMatmul => Some(Some(Mma::Tmem)),
                GpuOperation::Tmem(access) if access.operation().accumulation().is_some() => Some(Some(Mma::Tmem)),
                _ => None,
            },
            _ => None,
        }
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

        let mut instruction = "tcgen05";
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
            EntrySchedule::Registers(products) => {
                instruction = "wgmma";
                report = report.with_setting("product_participants", KernelSetting::Applied(products.participants()));
                let offset = self.shared_memory.offsets[self.pipeline_barriers.unwrap()];
                let placement = format!("sums in registers, {} copy slots at byte {offset}", products.stages());
                report = report.with_setting("product_placement", KernelSetting::Applied(placement));
                let registers = products.register_usage();
                report = report.with_setting("product_registers", KernelSetting::Applied(registers));
                ("register_products", products.description(), products.matrices().len())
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
            EntrySchedule::Fragments(products) => {
                instruction = "mma.sync";
                ("fragments", products.description(), products.matrices().count())
            }
        };

        let descriptors = descriptors + self.tma_copies.len();
        let resources = format!("{} shared bytes per block, {} tensor maps", self.shared_memory.bytes, descriptors);

        report
            .with_setting("loop_schedule", KernelSetting::Applied(family.into()))
            .with_setting("product_pipeline", KernelSetting::Applied(instruction.into()))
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

/// Reports the constraints that reject a kernel as `blocker[...]` settings. `failure` is the error of the original
/// request.
///
/// The function looks for a relaxed request that admits the kernel. It starts by lifting every limit of the target, the
/// options and the schedule. If that is not enough, it also tries other compute capabilities, because one of them can
/// have the missing instructions. It then restores one constraint at a time and keeps each one that still admits the
/// kernel. Every other one is a blocker, since restoring it alone makes an admitted request fail. Its reason is the
/// error of that request, so it does not depend on the order in which the compiler checks the constraints.
///
/// If no relaxed request admits the kernel, nothing separates the constraints from the problems of the kernel, and
/// `blocker[kernel]` has the original error.
///
/// Lifting the shared memory limit still leaves the capacity of the hardware. A kernel that needs more than that counts
/// as admitted here, so that the limit is reported as a blocker together with any others.
///
/// The plans only serve the report. Admission and emission always use the original request.
pub(crate) fn report_blockers<Extension: GpuExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    options: &Options,
    schedule: &KernelSchedule,
    failure: &Error,
    mut report: KernelCompilerReport,
) -> KernelCompilerReport {
    /// Target, options and schedule of one attempt to plan the kernel.
    type Request = (Target, Options, KernelSchedule);

    // The capacity of the original target stays in place for another compute capability. Both can then be blockers.
    let capacity = target.shared_memory_capacity();
    let unlimited = i32::MAX as usize;
    let attempt = |(target, options, schedule): &Request| match Compiler::plan(kernel, target, options, schedule) {
        Ok(_) => Ok(()),
        Err(error) => match error.into_cause() {
            Error::SharedMemory { maximum, .. }
                if target.maximum_shared_memory_bytes == unlimited && maximum == target.shared_memory_capacity() =>
            {
                Ok(())
            }
            error => Err(error),
        },
    };

    // A launch pin can also be what admits a kernel, so try each compute capability with and without it. A native grid
    // only matches the launch that it was written for.
    let original = (Target { maximum_shared_memory_bytes: capacity, ..target.clone() }, options.clone(), *schedule);
    let capability = target.compute_capability();
    let launches = if options.launch().is_some() { vec![None, options.launch()] } else { vec![None] };
    let relaxed = [capability, (10, 0), (10, 7), (9, 0), (12, 0)]
        .into_iter()
        .flat_map(|capability| launches.iter().map(move |&launch| (capability, launch)))
        .map(|(compute_capability, launch)| {
            let maximum_shared_memory_bytes = unlimited;
            let schedule = schedule
                .without_maximum_scratch_bytes()
                .without_buffering_depth()
                .without_producer_warps()
                .without_pipeline_stages()
                .without_persistent_workers();
            (
                Target { compute_capability, ptx_version: None, maximum_shared_memory_bytes, ..target.clone() },
                Options { launch, native_grid: None, ..options.clone() },
                schedule,
            )
        })
        .find(|request| attempt(request).is_ok());

    let Some(mut request) = relaxed else {
        let cause = match failure {
            Error::Instruction { source, .. } => source.as_ref(),
            error => error,
        };
        let requested = match cause {
            Error::Unsupported { operation, .. } => (*operation).to_owned(),
            _ => options.loop_schedule().description(),
        };
        let setting = KernelSetting::Rejected { requested, reason: failure.to_string() };
        return report.with_setting("blocker[kernel]", setting);
    };

    // Each entry has the requested value of a constraint, if there is one, and restores it in a relaxed request.
    type Restore = fn(&mut Request, &Request);
    let constraints: [(&str, Option<String>, Restore); 10] = [
        ("compute_capability", Some(format!("{}.{}", capability.0, capability.1)), |request, original| {
            request.0.compute_capability = original.0.compute_capability;
        }),
        ("shared_memory", Some(format!("{capacity} bytes")), |request, original| {
            request.0.maximum_shared_memory_bytes = original.0.maximum_shared_memory_bytes;
        }),
        (
            "maximum_scratch_bytes",
            schedule.maximum_scratch_bytes().map(|maximum| format!("{maximum} bytes")),
            |request, original| {
                request.2 = request.2.with_maximum_scratch_bytes(original.2.maximum_scratch_bytes().unwrap());
            },
        ),
        (
            "ptx_version",
            target.ptx_version().map(|(major, minor)| format!("PTX {major}.{minor}")),
            |request, original| request.0.ptx_version = original.0.ptx_version,
        ),
        ("launch", options.launch().map(describe_launch), |request, original| {
            request.1.launch = original.1.launch;
        }),
        ("native_grid", options.native_grid().map(|grid| format!("{grid:?}")), |request, original| {
            // Without the original launch, the grid has nothing to match.
            if request.1.launch == original.1.launch {
                request.1.native_grid = original.1.native_grid;
            }
        }),
        ("buffering_depth", schedule.buffering_depth().map(|depth| depth.to_string()), |request, original| {
            request.2 = request.2.with_buffering_depth(original.2.buffering_depth().unwrap());
        }),
        ("producer_warps", schedule.producer_warps().map(|warps| warps.to_string()), |request, original| {
            request.2 = request.2.with_producer_warps(original.2.producer_warps().unwrap());
        }),
        ("pipeline_stages", schedule.pipeline_stages().map(|stages| stages.to_string()), |request, original| {
            request.2 = request.2.with_pipeline_stages(original.2.pipeline_stages().unwrap());
        }),
        (
            "persistent_workers",
            schedule.persistent_workers().map(|workers| workers.to_string()),
            |request, original| {
                request.2 = request.2.with_persistent_workers(original.2.persistent_workers().unwrap());
            },
        ),
    ];

    for (name, requested, restore) in constraints {
        let Some(requested) = requested else { continue };
        let mut restored = request.clone();
        restore(&mut restored, &original);
        if restored == request {
            continue;
        }

        match attempt(&restored) {
            Ok(()) => request = restored,
            Err(error) => {
                let setting = KernelSetting::Rejected { requested, reason: error.to_string() };
                report = report.with_setting(format!("blocker[{name}]"), setting);
            }
        }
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
    use ryft_kernels::{
        Grid, GridAxis, KernelCallOperation, KernelCompiler, KernelCompilerConfiguration, KernelDefinition,
        KernelParameterAccess, KernelSchedule,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{Block, Context, Operation, Region, Value};

    use crate::kernels::gpu::lowering::tests::{assert_serializes, evaluate};
    use crate::kernels::gpu::scheduling::{
        LoopSchedule, LoopWork, ProductSchedule, Schedule, SharedOffset, TensorColumn, WarpLayout, WarpRole,
    };
    use crate::kernels::gpu::tests::{
        copy_definition, named_operations, operations, projection_definition, tmem_definition,
    };
    use crate::kernels::gpu::{Compiler, GpuExtension, GpuOperation, Launch, Mma, Options, Target};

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

    /// Returns the names of the constraints that reject a kernel and the requested value of each one.
    fn blockers(report: &KernelCompilerReport) -> Vec<(&str, &str)> {
        report
            .settings()
            .iter()
            .filter_map(|(name, setting)| {
                let name = name.strip_prefix("blocker[")?.strip_suffix(']')?;
                let KernelSetting::Rejected { requested, .. } = setting else { panic!("expected a blocker") };
                Some((name, requested.as_str()))
            })
            .collect()
    }

    #[test]
    fn test_report_blockers() {
        let definition = tmem_definition();
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::new();
        let target = Target::new(10, 0).unwrap();
        assert_eq!(blockers(&Compiler.report(&kernel, &target, &options, &schedule)), []);

        // The smaller allocation rejects the kernel on any target, and the GB10 has no tensor memory.
        let small = Target::new(12, 1).unwrap().with_maximum_shared_memory_bytes(1024).unwrap();
        let report = Compiler.report(&kernel, &small, &options, &schedule);
        assert_eq!(blockers(&report), [("compute_capability", "12.1"), ("shared_memory", "1024 bytes")]);
        let KernelSetting::Rejected { reason, .. } = &report.settings()["blocker[shared_memory]"] else {
            unreachable!()
        };
        assert!(reason.ends_with("exceeding the limit 1024"));
        assert_eq!(report.tuning_key(Vec::new()), None);

        // Both the schedule and the device can have a limit that is too small.
        let small = target.clone().with_maximum_shared_memory_bytes(1024).unwrap();
        let report = Compiler.report(&kernel, &small, &options, &schedule.with_maximum_scratch_bytes(512));
        assert_eq!(blockers(&report), [("maximum_scratch_bytes", "512 bytes"), ("shared_memory", "1024 bytes")]);

        // The toolchain, the architecture and the launch each reject the product.
        let old = Target::new(9, 0).unwrap().with_ptx_version(8, 5);
        let wide = options.with_launch(Launch::new(64).unwrap());
        let report = Compiler.report(&kernel, &old, &wide, &schedule);
        assert_eq!(
            blockers(&report),
            [("compute_capability", "9.0"), ("launch", "one block of 64 threads"), ("ptx_version", "PTX 8.5")],
        );
    }

    #[test]
    fn test_report_blockers_launch() {
        // The block size is the only problem. Another compute capability only fails a different check.
        let definition = tmem_definition();
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_launch(Launch::new(64).unwrap());
        let schedule = KernelSchedule::new();
        for (major, minor) in [(10, 0), (10, 3), (11, 0)] {
            let report = Compiler.report(&kernel, &Target::new(major, minor).unwrap(), &options, &schedule);
            assert_eq!(blockers(&report), [("launch", "one block of 64 threads")]);
        }

        // An ordinary product cannot use the two blocks of the pin. The kernel compiles without it.
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let kernel = definition.verify().unwrap();
        let launch = Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        Compiler.admit(&kernel, &pipeline_target(), &options, &schedule).unwrap();
        let report = Compiler.report(&kernel, &pipeline_target(), &options.with_launch(launch), &schedule);
        assert_eq!(blockers(&report), [("launch", "two blocks of 128 threads")]);
    }

    #[test]
    fn test_report_blockers_schedules() {
        // The compute capability and the PTX version are checked separately, so a target can fail both checks.
        let grid = Grid::new(vec![GridAxis::parallel(7)]).unwrap();
        let definition =
            KernelDefinition::<GpuOperation>::trace(KernelCallOperation::new(grid, vec![]).unwrap(), |_| Ok(()))
                .unwrap();
        let kernel = definition.verify().unwrap();
        let choice = Schedule::ordinary(&LoopWork::new(&kernel).unwrap()).with_dynamic_grid().unwrap();
        let options = Options::default().with_loop_schedule(LoopSchedule::Explicit(choice));
        let schedule = KernelSchedule::new();
        let target = Target::new(9, 0).unwrap().with_ptx_version(8, 0);
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        assert_eq!(blockers(&report), [("compute_capability", "9.0"), ("ptx_version", "PTX 8.0")]);
        assert!(matches!(
            &report.settings()["blocker[ptx_version]"],
            KernelSetting::Rejected { reason, .. } if reason.ends_with("a dynamic grid requires PTX 8.6 or later"),
        ));

        let definition = copy_definition(ArrayType::new_static(DataType::F32, [256, 1]));
        let kernel = definition.verify().unwrap();
        let choice = Schedule::ordinary(&LoopWork::new(&kernel).unwrap());
        // SAFETY: The report only plans the kernel and never runs it.
        let choice = unsafe { choice.with_register_limits([24, 232]) }.unwrap();
        let options = Options::default()
            .with_launch(Launch::new(256).unwrap())
            .with_loop_schedule(LoopSchedule::Explicit(choice));
        for (major, minor, capability) in [(10, 3, "10.3"), (12, 1, "12.1")] {
            let target = Target::new(major, minor).unwrap().with_ptx_version(7, 8);
            let report = Compiler.report(&kernel, &target, &options, &schedule);
            assert_eq!(blockers(&report), [("compute_capability", capability), ("ptx_version", "PTX 7.8")]);
        }
    }

    #[test]
    fn test_report_blockers_kernel() {
        // No target or launch supports complex arrays, so the search cannot continue.
        let array = ArrayType::new_static(DataType::C64, [2]);
        let definition = copy_definition(array);
        let kernel = definition.verify().unwrap();
        let target = Target::new(12, 1).unwrap();
        let report = Compiler.report(&kernel, &target, &Options::default(), &KernelSchedule::new());
        assert_eq!(blockers(&report), [("kernel", "array")]);

        /// Multiplies two matrices.
        #[kernel(crate = "ryft_kernels")]
        fn product(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[output(data_type = F32, shape = [left.shape()[0], right.shape()[1]])] output: &mut Array,
        ) {
            output.store(left.load().dot::<f32>(right.load()));
        }

        // `wgmma` needs a multiple of 64 rows on every target, so replacing the missing instruction by another error is
        // not progress.
        let matrix = ArrayType::new_static(DataType::BF16, [32, 32]);
        let definition = product::definition(&matrix, &matrix).unwrap();
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_mma(Mma::Wgmma);
        let report = Compiler.report(&kernel, &Target::new(9, 0).unwrap(), &options, &KernelSchedule::new());
        let [(name, _)] = blockers(&report)[..] else { panic!("expected a single blocker") };
        assert_eq!(name, "kernel");
        assert!(matches!(
            &report.settings()["blocker[kernel]"],
            KernelSetting::Rejected { reason, .. } if reason.contains("requires positive `M` divisible by 64"),
        ));
    }

    #[test]
    fn test_plan_report_thread_roles() {
        let roles = |kernel: &KernelDefinition<GpuOperation>, options: &Options| {
            let kernel = kernel.verify().unwrap();
            let report = Compiler.report(&kernel, &pipeline_target(), options, &KernelSchedule::new());
            let KernelSetting::Applied(roles) = &report.settings()["thread_roles"] else { panic!("expected roles") };
            roles.clone()
        };

        let definition = tmem_definition();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        assert_eq!(roles(&definition, &options), "program by threads 0..128, products by thread 0");
        let options = Options::default().with_launch(Launch::new(192).unwrap());
        assert_eq!(roles(&definition, &options), "program by threads 0..128, products by thread 128");

        let definition = projection_definition::<1, 32, 1>(32, 32);
        let kernel = definition.verify().unwrap();
        let options = options.with_mma(Mma::Tmem);
        let report = Compiler.report(&kernel, &pipeline_target(), &options, &KernelSchedule::new());
        assert_eq!(report.settings()["thread_roles"], report.settings()["product_participants"]);

        let scalar = copy_definition(ArrayType::scalar(DataType::I32));
        let kernel = scalar.verify().unwrap();
        let report = Compiler.report(&kernel, &pipeline_target(), &Options::default(), &KernelSchedule::new());
        assert_eq!(report.settings()["thread_roles"], KernelSetting::Applied("program by threads 0..32".into()));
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
