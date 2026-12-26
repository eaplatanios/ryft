//! Plans storage, scheduling and native resources for Mosaic GPU kernels and rejects kernels that cannot be compiled.
//!
//! Planning is the first phase of the compiler. It checks the operations, launch dimensions, native buffer layout and
//! source compilation limits of a [`VerifiedKernel`] against a [`Target`], [`Options`] and [`KernelSchedule`]. The
//! result is one immutable plan that contains no MLIR. Admission checks and the compiler report stop at this plan.
//! Compilation passes it to emission, which follows its decisions about storage, loops and native instructions.
//!
//! # Order of Planning
//!
//! Each step uses the decisions of the preceding steps. Dotted edges show what happens when a layout does not fit.
//!
//! ```text
//!     ┌─────────────────────────────────────────────────────────────┐
//! ┌┄▶ │ 1. Admission        copies, block mappings and instructions │
//! ┆   │ 2. Launch           parallel programs and native buffers    │
//! ┆   │ 3. Dual Products    optional match for a two-block cluster  │
//! ┆   │ 4. Bodies           loops, tensor memory and storage        │
//! ┆   │ 5. Transfers        TMA copies and shared transports        │
//! ┆   │ 6. Product Schedule optional, replaces the ordinary storage │ ──▶ plan, if it applies
//! ┆   │ 7. Shared Memory    an aligned offset for each buffer       │ ◀┄┄┐ retry with
//! ┆   │                                                             │ ┄┄┄┘ smaller buffers
//! ┆   │ 8. Barriers         one per stage of a bulk copy pipeline   │
//! ┆   │ 9. Residency        sums and inputs kept in tensor memory   │ ──▶ plan
//! ┆   └─────────────────────────────────────────────────────────────┘
//! └┄┄┄ steps 7 and 8 start over without the tiles that need a bulk transfer
//! ```
//!
//! A product schedule supplies its own storage, so planning finishes once it applies. Otherwise the shared memory
//! layout is retried with progressively smaller buffers. Loops with tiles that can only run ahead in a bulk transfer
//! add one more fallback. If their copy rings or transaction barriers do not fit, planning starts over and keeps those
//! loads in their own iterations. This second attempt can also change a loop's table lookup and carry storage.
//!
//! # Storage
//!
//! Each materialized array has one [`ValueId`] that owns its storage. A region borrows its inputs, except when a loop
//! needs to preserve a forwarded value across simultaneous updates. An array without its own shared allocation can live
//! in one of the following places.
//!
//!   | Location            | Values                                                                    |
//!   | ------------------- | ------------------------------------------------------------------------- |
//!   | Register            | Uniform scalars that every thread of the block computes identically       |
//!   | Deferred Expression | Results that their consumer can compute one element at a time             |
//!   | Loop Carry          | Sums that exclusively update an accumulator                               |
//!   | Global Memory       | Complete parameter windows that a matrix product reads or writes directly |
//!   | Tensor Memory       | Accumulators, packed left-hand side inputs and block scales               |
//!
//! Matrix products can read complete parameter windows directly or prefetch them into shared slots. A completed
//! operation can also lend its barrier and packed inputs to a later product. The shared memory layout gives each buffer
//! an aligned offset. Buffers with disjoint lifetimes can occupy the same bytes.
//!
//! # Errors
//!
//! [`Error::Unsupported`] means that this compiler cannot implement an operation as requested, although another
//! compiler may handle the kernel. [`Error::Invalid`] reports a configuration or a size that exceeds the native index,
//! launch or source compilation limits. [`Error::SharedMemory`] means that no fallback fits the budget.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use ryft_core::{
    AddOperation, Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayMemberType, ArrayOperation,
    ArrayReferenceTransform, ArrayType, AtomId, Concretizable, DataType, DimensionOperation, DotOperation, EffectClass,
    Instruction, InstructionId, Memory, Operation, ReferenceAccessOperation, ReferenceTransform, RegionId, RegionRef,
    Typed, ValueId,
};
use ryft_kernels::{
    BoundaryPolicy, GridExecution, KernelExtension, KernelOperation, KernelParameter, KernelParameterAccess,
    KernelSchedule, KernelSwapLowering, TileLoadWindowError, VerifiedKernel,
};

use crate::kernels::gpu::lowering::dimensions::validate_dimension;
use crate::kernels::gpu::lowering::dual::{COLLECTIVE_THREADS, DualProducts};
use crate::kernels::gpu::lowering::memory::{
    BulkStore, plan_bulk_reduction, plan_bulk_stores, plan_tma_copies, validate_async_copies, validate_copy,
    validate_copy_source, validate_source_window,
};
use crate::kernels::gpu::lowering::{
    LoopLoad, MatrixPlan, Plan, SharedMemory, arrays, copy_depth, mma, pipeline, quantization, shape, tiles, tmem,
};
use crate::kernels::gpu::operations::GpuOperation;
use crate::kernels::gpu::quantization::QuantizationOperation;
use crate::kernels::gpu::tmem::TmemOperation;
use crate::kernels::gpu::{Error, LoopResources, MAXIMUM_COPY_GROUPS, Mma, Options, SPECIALIZED_THREADS, Target};

impl Plan {
    /// Plans storage and scheduling before module construction or a cache lookup. Checks source support, compilation
    /// work, native integer limits, buffer layout and resource budgets.
    ///
    /// [`Self::build`] describes the individual steps. This function allows it to prefetch tiles that need a bulk
    /// transfer.
    ///
    /// # Errors
    ///
    /// Errors at a specific instruction are wrapped in [`Error::Instruction`] with its location. The underlying causes
    /// include the following.
    ///
    ///   - [`Error::Unsupported`] if an operation, element type, layout or requested schedule has no implementation for
    ///     this target. The public compiler interface preserves this distinction so that the caller can try another
    ///     compiler.
    ///   - [`Error::Invalid`] if a size exceeds the native index, launch or source compilation limits, or if the
    ///     options and target contradict each other.
    ///   - [`Error::SharedMemory`] if the smallest layout still exceeds the budget.
    ///   - [`Error::CopyDepth`] or [`Error::ProducerWarps`] if the schedule requests an unavailable number of copy
    ///     groups or producer warps.
    pub(crate) fn new<Extension: KernelExtension + Into<GpuOperation>>(
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<Self, Error> {
        Self::build(kernel, target, options, schedule, true)
    }

    /// Runs every planning step in the order of the module documentation.
    ///
    ///   1. Admission checks each region with [`validate_async_copies`], each block mapping with [`validate_dimension`]
    ///      and each instruction with [`validate_instruction`].
    ///   2. The launch size, buffer types and buffer index of each parameter follow from the kernel's call.
    ///   3. [`DualProducts::new`] can match a loop for a cluster of two blocks. The body is then planned for one block
    ///      of 128 threads, because the dual schedule owns the physical distribution across the blocks.
    ///   4. [`Self::plan_body`] plans the loops, copy pipelines, tensor memory, storage and transports.
    ///   5. [`plan_tma_copies`] assigns descriptors to explicit copies and [`Self::share_transports`] merges equal
    ///      transports.
    ///   6. [`DualProducts::assign`] or [`Self::plan_product_pipeline`] can replace the ordinary storage. Tile loads
    ///      that must run ahead and products that need such a schedule are rejected if neither supplies it.
    ///   7. [`SharedMemory::with_reuse`] places the buffers, with the fallbacks listed below.
    ///   8. Bulk copy pipelines reserve one transaction barrier per stage. Without room for them, a pipeline uses
    ///      ordinary copy groups or triggers the second attempt described under `narrow`.
    ///   9. [`Placement::plan_residency`](crate::kernels::gpu::lowering::placement::Placement::plan_residency) keeps
    ///      sums and inputs in tensor memory across iterations. It runs last because it needs the final channel split.
    ///
    /// # Shared Memory Fallbacks
    ///
    /// Whenever the layout exceeds the budget, the first fallback in this table that still applies changes the plan and
    /// the layout is computed again. The error is returned once none applies.
    ///
    ///   | Fallback                        | What the Kernel Gives Up                                              |
    ///   | ------------------------------- | --------------------------------------------------------------------- |
    ///   | Drop the bulk reduction         | Asynchronous reduction of a tile and the alignment of its source      |
    ///   | [`Self::release_packed_inputs`] | Extra packed copies of invariant inputs, which each issue packs again |
    ///   | [`Self::split_product`]         | Wide products, which become several narrower ones                     |
    ///   | [`Self::partition_sum`]         | One block per program. Blocks repeat read-only work for their columns |
    ///   | Replan without narrow rows      | Lookahead for tiles that can only use a bulk transfer                 |
    ///
    /// The first two release optional storage, so they must not cost an extra split. A sum is partitioned only after
    /// its products cannot become any narrower.
    ///
    /// # Parameters
    ///
    ///   - `narrow`: Whether loops can prefetch tiles whose rows are too narrow for ordinary copy groups. Such a tile
    ///     can only run ahead as part of a bulk transfer. If the rings or barriers do not fit, this function calls
    ///     itself with `false`. Removing a load can also change the loop's table lookup and carry storage.
    fn build<Extension: KernelExtension + Into<GpuOperation>>(
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
        narrow: bool,
    ) -> Result<Self, Error> {
        let body = kernel.definition().body();
        let logical = kernel.definition().operation();

        // Each body owns its tokens. A loop must drain its groups before the next iteration reuses its storage.
        for (index, region) in body.regions().iter().enumerate() {
            let instructions = region.instructions();
            validate_async_copies(instructions.iter().map(Instruction::operation), options.tma()).map_err(
                |(position, error)| {
                    let id = InstructionId::new(RegionId::new(index), position);
                    error.at_instruction(id, instructions[position].provenance())
                },
            )?;
        }

        // Block mappings use the same dimension arithmetic as the kernel body.
        for parameter in logical.parameters() {
            for instruction in parameter.mapping().program().instructions() {
                let ArrayIrOperation::Dimension(operation) = instruction.operation() else {
                    unreachable!("BlockMapping construction admits only dimension operations");
                };
                validate_dimension(operation)?;
            }
        }

        // These checks belong to the call itself. Assertions in the body are rejected with their instruction.
        if kernel.call_effect_classes().contains(EffectClass::OrderedAssertion) {
            return Err(Error::Unsupported {
                operation: "kernel_call",
                reason: "runtime checks in grid or block mappings require native failure propagation".to_owned(),
            });
        }

        for (id, instruction) in body.entry_region_ref().instructions_in_closure() {
            validate_instruction(kernel, target, options, id, instruction)
                .map_err(|error| error.at_instruction(id, instruction.provenance()))?;
        }

        if options.mma() == Some(Mma::Wgmma) {
            target.validate_wgmma(schedule, None)?;
        }

        // Only kernels with specialized scalar prefetches and static grid extents can pass verification.
        let parallel_count = logical.grid().parallel_count().unwrap();
        if parallel_count > i32::MAX as usize / target.blocks_per_cluster() as usize {
            return Err(Error::Invalid {
                message: "flattened grid exceeds the native launch dimension range".to_owned(),
            });
        }

        let mut buffer_types = logical.parameter_input_types().cloned().collect::<Vec<_>>();

        let input_count = buffer_types.len();
        buffer_types.extend(logical.parameter_output_types().cloned());

        if buffer_types.len() > i32::MAX as usize {
            return Err(Error::Invalid { message: "native buffer count exceeds the signed index range".to_owned() });
        }

        for r#type in &buffer_types {
            validate_array(r#type)?;
        }

        let buffer_indices = logical
            .parameter_slots()
            .map(|(input, output)| match output {
                Some(index) => input_count + index,
                None => input.unwrap(),
            })
            .collect();

        let mut plan = Self {
            storage: Vec::new(),
            counted_loops: HashMap::new(),
            pipelines: HashMap::new(),
            paired: None,
            dual: None,
            product_fallback: None,
            pipeline_barriers: None,
            pipeline_loads: HashMap::new(),
            default_stages: schedule.pipeline_stages().map_or(1, |stages| stages.get()),
            accumulators: HashMap::new(),
            buffer_types,
            buffer_indices,
            shared_memory: SharedMemory::default(),
            grid_extents: logical.grid().static_extents().unwrap(),
            parallel_count,
            channel_groups: None,
            tma_copies: Vec::new(),
            bulk_stores: plan_bulk_stores(kernel, target),
            instruction_scratch: Vec::new(),
            uses_tmem: false,
            matrix: MatrixPlan::default(),
            producers: target.threads_per_block(),
        };

        // Validate the logical 128-row products with the ordinary placement rules. The cooperative schedule owns the
        // physical distribution of their inputs and accumulators across the two blocks.
        if target.blocks_per_cluster() == 2
            && matches!(target.threads_per_block(), 128 | COLLECTIVE_THREADS)
            && options.mma() == Some(Mma::Tmem)
        {
            plan.dual = DualProducts::new(kernel, &plan, options, target.threads_per_block()).map(Box::new);
        }

        let local;
        let product_target = if plan.dual.is_some() {
            local = target.clone().with_blocks_per_cluster(1)?.with_threads_per_block(128)?;
            &local
        } else {
            target
        };
        let reusable = plan.plan_body(kernel, product_target, options, schedule, narrow)?;

        if options.tma() {
            plan.tma_copies = plan_tma_copies(kernel, plan.buffer_types.len())?;
            plan.storage
                .extend(plan.tma_copies.iter().map(|copy| (copy.token(), ArrayType::scalar(DataType::U64))));
        }

        // Reused barriers and packed inputs have a single physical owner. Later lookups search the storage by value, so
        // it must stay sorted.
        plan.storage.sort_by_key(|(value, _)| *value);
        plan.storage
            .retain(|(id, _)| !plan.matrix.direct.contains_key(id) && !plan.matrix.slots.contains_key(id));
        plan.share_transports();
        plan.instruction_scratch.retain(|(id, _)| !plan.matrix.transports.contains_key(id));

        let maximum = schedule.maximum_scratch_bytes().unwrap_or(usize::MAX).min(target.maximum_shared_memory_bytes());
        let paired = if let Some(products) = plan.dual.take() {
            products.assign(kernel, &mut plan, maximum)?;
            plan.dual = Some(products);
            true
        } else {
            plan.specialized(target)
                && target.blocks_per_cluster() == 1
                && options.mma() == Some(Mma::Tmem)
                && !plan.pipeline_loads.is_empty()
                && plan.plan_product_pipeline(kernel, plan.default_stages, maximum)?
        };

        // The paired schedule can prefetch padded tiles that cannot use ordinary copy groups. Diagnose unmet
        // requests only after both plans have had a chance to establish the physical source of each load.
        if let Some((id, reason)) = plan
            .pipeline_loads
            .iter()
            .filter_map(|(&id, &load)| match load {
                LoopLoad::Required(reason) => Some((id, reason)),
                _ => None,
            })
            .min()
        {
            let instruction = body.instruction(id)?;
            let mut message =
                "the loop requests multiple pipeline stages but this tile load cannot run ahead".to_owned();
            if let Some(reason) = reason {
                message.push_str(&format!(" ({reason})"));
            }
            return Err(Error::Unsupported { operation: instruction.operation().name(), reason: message }
                .at_instruction(id, instruction.provenance()));
        }

        if let Some((id, reason)) = plan.unsupported_product() {
            let instruction = body.instruction(id)?;
            let mut reason = reason.to_owned();
            if let Some((_, fallback)) = plan.product_fallback {
                reason.push_str(&format!(" ({fallback})"));
            }
            return Err(Error::Unsupported { operation: instruction.operation().name(), reason }
                .at_instruction(id, instruction.provenance()));
        }

        if paired {
            if !options.tma() && copy_depth(schedule) > MAXIMUM_COPY_GROUPS {
                return Err(Error::CopyDepth);
            }
            return Ok(plan);
        }

        // Keep the local storage of each reusable loop together even if splitting changes the tile sizes.
        let mut regions = Vec::new();
        if reusable.len() > 1 || !plan.pipelines.is_empty() {
            regions.extend(body.regions().iter().map(|region| RegionStorage {
                buffers: 0..0,
                children: region.instructions().iter().flat_map(Instruction::regions).copied().collect(),
            }));

            let mut start = 0;
            for group in plan.storage.chunk_by(|left, right| left.0.region() == right.0.region()) {
                let region = group[0].0.region();
                if reusable.contains(&region) {
                    regions[region.index()].buffers = start..start + group.len();
                }
                start += group.len();
            }
        }

        // Try the fallbacks in the order of the function's documentation. Each guard changes the plan when it succeeds,
        // so the next iteration computes the layout of smaller buffers.
        let mut reduction = plan_bulk_reduction(kernel, target, &plan);
        loop {
            let scratch =
                plan.instruction_scratch.iter().flat_map(|(_, types)| types).map(|r#type| (r#type.clone(), 256));
            let buffers = plan.storage.iter().map(|(id, array)| {
                let tma = plan.tma_copies.iter().any(|copy| copy.destination() == *id)
                    || reduction.is_some_and(|(_, source, _)| source == *id);
                (array.clone(), if tma { 128 } else { 16 })
            });
            match SharedMemory::with_reuse(buffers.chain(scratch).collect(), maximum, &regions) {
                // An optional transfer must not force an extra split or displace a packed input.
                Err(Error::SharedMemory { .. }) if reduction.take().is_some() => {}
                Err(Error::SharedMemory { .. }) if plan.release_packed_inputs() => {}
                Err(Error::SharedMemory { .. }) if plan.split_product() => {}
                Err(Error::SharedMemory { .. }) if plan.partition_sum(kernel).is_some() => {}
                Err(Error::SharedMemory { .. }) if plan.pipelines.values().any(pipeline::Pipeline::requires_bulk) => {
                    return Self::build(kernel, target, options, schedule, false);
                }
                layout => {
                    plan.shared_memory = layout?;
                    break;
                }
            }
        }

        if (!options.tma() || !plan.matrix.prefetches.is_empty()) && copy_depth(schedule) > MAXIMUM_COPY_GROUPS {
            return Err(Error::CopyDepth);
        }

        // Without a dedicated copy warp, the schedule can choose how many warps issue the copies of a matrix prefetch.
        if !plan.matrix.prefetches.is_empty()
            && !plan.specialized(target)
            && let Some(warps) = schedule.producer_warps()
        {
            plan.producers = match warps.get() {
                count @ 1..=3 => 32 * count as u32,
                requested => return Err(Error::ProducerWarps { requested }),
            };
        }

        // Splitting channels can leave gaps between rows. Reserve barriers only for the final contiguous transfers, and
        // fall back to ordinary copy groups if the barriers would exceed the budget. Sibling loops share barrier slots
        // in the same way as their buffers.
        let stages = RegionStorage::place(&regions, 0, |region, offset| {
            if let Some(pipeline) = plan.pipelines.get_mut(&region)
                && pipeline.bulk_bytes(target.threads_per_block()).is_some()
            {
                pipeline.set_barrier_offset(offset);
                return Ok(offset + pipeline.stages());
            }
            Ok(offset)
        })?;
        if stages != 0 {
            let mut buffers = plan.shared_memory.buffers.clone();
            buffers.push((ArrayType::new_static(DataType::U64, [stages]), 16));
            match SharedMemory::with_reuse(buffers, maximum, &regions) {
                Ok(layout) => {
                    plan.pipeline_barriers = Some(plan.shared_memory.buffers.len());
                    plan.shared_memory = layout;
                }
                Err(Error::SharedMemory { .. }) => {}
                Err(error) => return Err(error),
            }
        }

        // A tile with narrow rows cannot fall back to ordinary copy groups.
        if plan.pipelines.values().any(|pipeline| {
            pipeline.requires_bulk()
                && (plan.pipeline_barriers.is_none() || pipeline.bulk_bytes(target.threads_per_block()).is_none())
        }) {
            return Self::build(kernel, target, options, schedule, false);
        }

        plan.matrix.placement.plan_residency(kernel, plan.channel_groups)?;

        if let Some((id, _, reduction)) = reduction {
            plan.bulk_stores.insert(id, BulkStore::Add(reduction));
        }

        Ok(plan)
    }

    /// Returns the number of stages in the deepest copy pipeline used by this kernel, or zero if no loop has one. Dual
    /// products always use two stages.
    pub(crate) fn pipeline_stages(&self) -> usize {
        if self.dual.is_some() {
            return 2;
        }
        if let Some(pipeline) = &self.paired {
            return pipeline.stages();
        }
        self.pipelines.values().map(|pipeline| pipeline.stages()).max().unwrap_or(0)
    }

    /// Returns the stages, shared bytes and tensor memory columns used by each region, indexed by [`RegionId`].
    ///
    /// The compiler report shows these resources for each loop. The shared bytes exclude alignment padding and count
    /// each buffer used by a body once, even when several products share the same transport. Dual products and product
    /// pipelines report only the bodies of their own loops and leave the other regions at zero.
    pub(crate) fn loop_resources<Extension: KernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
    ) -> Vec<LoopResources> {
        let body = kernel.definition().body();
        let mut resources = vec![LoopResources::default(); body.regions().len()];
        if let Some(products) = &self.dual {
            let (region, usage) = products.resources();
            resources[region.index()] = usage;
            return resources;
        }
        if let Some(products) = &self.paired {
            for (region, usage) in products.resources() {
                resources[region.index()] = usage;
            }
            return resources;
        }

        let bytes = |array: &ArrayType| ArrayAddressing::new(array.clone()).unwrap().storage_byte_len();
        for (id, array) in &self.storage {
            if let Some(usage) = resources.get_mut(id.region().index()) {
                usage.shared_bytes += bytes(array);
            }
        }

        // Only the physical owner retains a scratch allocation. Charge the same bytes to each other body
        // that uses it, without increasing the launch budget.
        let mut users = HashMap::new();
        for (&id, &owner) in &self.matrix.transports {
            if id.region() != owner.region() {
                users.entry(owner).or_insert_with(HashSet::new).insert(id.region());
            }
        }
        for (id, arrays) in &self.instruction_scratch {
            let size = arrays.iter().map(bytes).sum::<usize>();
            resources[id.region().index()].shared_bytes += size;
            if let Some(regions) = users.get(id) {
                for region in regions {
                    resources[region.index()].shared_bytes += size;
                }
            }
        }

        for (&region, pipeline) in &self.pipelines {
            let usage = &mut resources[region.index()];
            usage.stages = pipeline.stages();
            if self.pipeline_barriers.is_some() && pipeline.bulk_bytes(target.threads_per_block()).is_some() {
                usage.shared_bytes += usage.stages * 8;
            }
        }

        for (index, usage) in resources.iter_mut().enumerate() {
            let explicit = self.matrix.live_columns.get(&RegionId::new(index)).copied().unwrap_or(0);
            usage.columns = explicit + self.matrix.placement.reserved_columns();
        }

        resources
    }

    /// Returns whether the launch overlaps two dependent products with independent row operations.
    pub(crate) fn pairs_products(&self) -> bool {
        self.paired.is_some() || self.dual.is_some()
    }

    /// Returns whether the schedule dedicates one warp to asynchronous transfers.
    pub(crate) fn has_copy_warp(&self, target: &Target, groups: usize) -> bool {
        self.dual.as_ref().is_some_and(|products| products.has_copy_warp())
            || self.specialized(target) && (groups > 0 || self.pipeline_stages() > 0)
    }

    /// Returns whether a single block uses separate computation, matrix and copy warps.
    pub(super) fn specialized(&self, target: &Target) -> bool {
        self.uses_tmem && target.threads_per_block() == SPECIALIZED_THREADS
    }

    /// Returns whether a tile load runs ahead of its iteration, or [`None`] if its loop did not request lookahead.
    pub(crate) fn pipelines_load(&self, id: InstructionId) -> Option<bool> {
        self.pipeline_loads
            .get(&id)
            .map(|load| matches!(load, LoopLoad::Index | LoopLoad::Prefetched | LoopLoad::Matrix))
    }

    /// Returns the failed copy requirement for a load kept in its own iteration.
    pub(crate) fn pipeline_fallback(&self, id: InstructionId) -> Option<&'static str> {
        match self.pipeline_loads.get(&id) {
            Some(LoopLoad::Fallback(reason)) => Some(reason),
            _ => None,
        }
    }

    /// Returns the native instruction family for a prefetched tile, as shown in the compiler report. The load must have
    /// an entry in the plan, which holds whenever [`Self::pipelines_load`] returns `Some(true)`.
    pub(crate) fn pipeline_copy(&self, id: InstructionId, target: &Target) -> &'static str {
        if self.pipeline_loads[&id] == LoopLoad::Index {
            "index table"
        } else if self.pipeline_loads[&id] == LoopLoad::Matrix {
            "cp.async.bulk.tensor"
        } else if self.paired.is_some()
            || self.pipeline_barriers.is_some()
                && self.pipelines[&id.region()].bulk_bytes(target.threads_per_block()).is_some()
        {
            "cp.async.bulk"
        } else {
            "cp.async"
        }
    }

    /// Returns the snapshots that use copy groups even when TMA handles explicit copies.
    pub(crate) fn prefetches(&self) -> &HashSet<ValueId> {
        &self.matrix.prefetches
    }

    /// Returns whether this instruction drains pending copy groups. The compiler report uses the answer to bound the
    /// number of outstanding groups.
    ///
    /// Native instructions and nested regions start with no pending groups. In a cluster, a cluster barrier protecting
    /// a shared read or write drains earlier groups before the blocks rendezvous. A store forwarded from a tensor
    /// memory load and an operation overlapping a matrix product can skip their barriers only immediately after a
    /// native instruction, when the groups are already empty.
    pub(crate) fn drains_copy_groups<Extension: KernelExtension>(
        &self,
        target: &Target,
        id: InstructionId,
        instruction: &Instruction<KernelOperation<Extension>>,
    ) -> bool {
        if !instruction.regions().is_empty()
            || matches!(instruction.operation(), KernelOperation::Extension(_))
            || self.matrix.placement.contains(id)
        {
            return true;
        }

        if target.blocks_per_cluster() == 1 || matches!(instruction.operation(), KernelOperation::AsyncCopy(_)) {
            return false;
        }

        // Cluster schedules never defer a reduction. Even a register result synchronizes its input reads.
        if matches!(
            instruction.operation(),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reduce(_)))
        ) {
            return true;
        }

        requires_barrier(instruction, |atom| {
            let value = ValueId::new(id.region(), atom);
            !self.accumulators.contains_key(&value) && self.storage.binary_search_by_key(&value, |(id, _)| *id).is_err()
        })
    }

    /// Returns the position of the induction variable in the loop state and its range if lowering may omit the loop
    /// predicate. The range does not account for a runtime limit, which only a loop with a copy pipeline can have here.
    pub(super) fn counted_loop(&self, instruction: InstructionId) -> Option<(usize, Range<usize>)> {
        self.counted_loops.get(&instruction).cloned()
    }

    /// Returns the incoming carry whose storage this sum can update directly.
    pub(super) fn accumulator(&self, sum: ValueId) -> Option<AtomId> {
        self.accumulators.get(&sum).copied()
    }

    /// Returns the checked number of parallel programs before cluster expansion.
    pub(super) fn parallel_count(&self) -> usize {
        self.parallel_count
    }

    /// Returns whether `region` is the loop body matched by a collective schedule. Only that body executes with the
    /// collective product and row instructions.
    pub(super) fn is_collective_body(&self, region: RegionId) -> bool {
        self.dual.as_ref().is_some_and(|products| products.is_collective() && products.body() == region)
    }

    /// Plans every region and returns the loops whose local allocations may share storage once the last reader and any
    /// outstanding copies have finished.
    ///
    /// The first pass over the instructions registers the tensor memory products and collects the loops, because later
    /// decisions about a region depend on its callers. The second pass bounds each loop and plans its copy pipeline. It
    /// also decides whether every tile load in the loop must run ahead. Tensor memory is then allocated across all
    /// regions.
    ///
    /// The final pass visits each region and decides which arrays need storage. An array gets no allocation of its own
    /// if it is skipped by [`omitted_storage`], has a non-zero entry in [`deferred_depths`], is a uniform scalar
    /// according to [`uniform_scalars`] or updates a carry found by [`plan_accumulators`]. The same pass charges
    /// instructions and literal elements against [`Options::maximum_instructions`] and validates the native
    /// requirements of each instruction.
    ///
    /// A loop is reusable if its body has a single caller and either runs a copy pipeline or contains only
    /// [`read_only`] operations.
    fn plan_body<Extension: KernelExtension + Into<GpuOperation>>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
        narrow: bool,
    ) -> Result<HashSet<RegionId>, Error> {
        let body = kernel.definition().body();
        let mut body_loops = vec![None; body.regions().len()];
        let mut uses = vec![0usize; body.regions().len()];
        let mut loops = Vec::new();
        for (id, instruction) in body.entry_region_ref().instructions_in_closure() {
            if options.mma() == Some(Mma::Tmem)
                && let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(operation))) =
                    instruction.operation()
            {
                let region = body.region_ref(id.region())?;
                let inputs = [0, 1].map(|index| array_type(region, instruction.inputs()[index]));
                let collective = self.is_collective_body(id.region());
                self.matrix
                    .placement
                    .add(id, target, operation, &inputs, collective)
                    .map_err(|error| error.at_instruction(id, instruction.provenance()))?;
                self.uses_tmem = true;
            }

            if let KernelOperation::Extension(extension) = instruction.operation()
                && extension.clone().into() == GpuOperation::BlockScaledMatmul
            {
                let region = body.region_ref(id.region())?;
                let inputs = [0, 1, 2, 3].map(|index| array_type(region, instruction.inputs()[index]));
                self.matrix
                    .placement
                    .add_scaled(id, target, options, &inputs)
                    .map_err(|error| error.at_instruction(id, instruction.provenance()))?;
                self.uses_tmem = true;
            }

            if let Some(operation) = tmem_operation(instruction) {
                if !self.uses_tmem {
                    tmem::admit(target).map_err(|error| error.at_instruction(id, instruction.provenance()))?;
                    self.uses_tmem = true;
                }

                if target.blocks_per_cluster() == 2
                    && matches!(operation, TmemOperation::MmaBlockScaled { .. } | TmemOperation::MmaNvfp4 { .. })
                {
                    self.matrix.partitioned.insert(ValueId::new(id.region(), instruction.inputs()[2]));
                }
            }

            for nested in instruction.regions() {
                uses[nested.index()] += 1;
            }

            if let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() {
                body_loops[instruction.regions()[1].index()] = Some(loops.len());
                loops.push((id, instruction, operation.pipeline_stages(), kernel.loop_bounds(id)));
            }
        }

        // A loop chooses its depth independently of its parent. Where callers share a region, even one explicit
        // request makes lookahead mandatory. A later caller using the kernel default cannot relax that requirement.
        let mut counted = vec![None; body.regions().len()];
        let mut requests = vec![None; body.regions().len()];
        let mut parent = None;
        let mut captures = Vec::new();
        let mut reusable = HashSet::new();
        for &(id, instruction, hint, ref bounds) in &loops {
            let stages = hint.map_or(self.default_stages, |stages| stages.get());
            if stages > 1 {
                for nested in instruction.regions() {
                    *requests[nested.index()].get_or_insert(false) |= hint.is_some();
                }
            }

            let region = instruction.regions()[1];
            let exclusive = uses[region.index()] == 1;
            if exclusive && bounds.as_ref().is_some_and(|(_, range, _)| range.len() > 1) {
                self.matrix.placement.plan_packed_inputs(body.region_ref(region)?);
            }

            if stages > 1
                && exclusive
                && target.blocks_per_cluster() == 1
                && let Some(bounds) = bounds
            {
                // Sibling loops share the same capture bounds. The enclosing counter is available even
                // when its loop does not prefetch any tiles.
                if parent != Some(id.region()) {
                    let induction = body_loops[id.region().index()]
                        .filter(|_| uses[id.region().index()] == 1)
                        .and_then(|owner| loops[owner].3.as_ref())
                        .map(|(position, range, _)| (*position, range.clone()));
                    captures = pipeline::capture_starts(body.region_ref(id.region())?, induction);
                    parent = Some(id.region());
                }

                if let Some(pipeline) = pipeline::plan_loop(
                    kernel,
                    id,
                    bounds.clone(),
                    stages,
                    &captures,
                    narrow.then_some(target.threads_per_block()),
                    &mut self.pipeline_loads,
                ) {
                    self.pipelines.insert(region, pipeline);
                }
            }

            let pipelined = self.pipelines.contains_key(&region);
            if exclusive
                && (pipelined
                    || body.region(region)?.instructions().iter().all(|instruction| read_only(instruction.operation())))
            {
                reusable.insert(region);
            }

            // Only a pipeline carries the runtime limit. Ordinary counted loops require an exact I64 range.
            let Some((position, range, limit)) = bounds else { continue };
            if !pipelined {
                let counter = array_type(body.region_ref(id.region())?, instruction.inputs()[*position]);
                if limit.is_some() || counter.data_type() != DataType::I64 {
                    continue;
                }
            }

            self.counted_loops.insert(id, (*position, range.clone()));
            for nested in instruction.regions() {
                counted[nested.index()] = Some(*position);
            }
        }

        // Report ordinary loads in predicates and nested branches too. The arena stores regions before their callers,
        // so walking backwards propagates loop membership to every child.
        for index in (0..requests.len()).rev() {
            let Some(required) = requests[index] else { continue };
            let region = body.region_ref(RegionId::new(index))?;
            for (position, instruction) in region.instructions().iter().enumerate() {
                if !matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_))) {
                    for nested in instruction.regions() {
                        *requests[nested.index()].get_or_insert(false) |= required;
                    }
                }

                if matches!(instruction.operation(), KernelOperation::TileLoad(_)) {
                    let id = InstructionId::new(region.id(), position);
                    if required {
                        self.pipeline_loads.insert(id, LoopLoad::Required(self.pipeline_fallback(id)));
                    } else {
                        self.pipeline_loads.entry(id).or_insert(LoopLoad::Ordinary);
                    }
                }
            }
        }

        let mut unreleased = None;
        if self.uses_tmem {
            unreleased = plan_tensor_allocations(kernel, target, &uses, &self.counted_loops, &mut self.matrix)?;
            if let [(id, instruction, _, _)] = loops.as_slice()
                && target.blocks_per_cluster() == 1
                && uses[instruction.regions()[1].index()] == 1
            {
                self.matrix.placement.plan_scaled_sum(kernel, *id);
            }
            self.matrix.placement.reserve(&mut self.storage).map_err(|error| {
                let (id, instruction) = body
                    .entry_region_ref()
                    .instructions_in_closure()
                    .filter(|(id, _)| self.matrix.placement.contains(*id))
                    .min_by_key(|(_, instruction)| !matches!(instruction.operation(), KernelOperation::Extension(_)))
                    .unwrap();
                error.at_instruction(id, instruction.provenance())
            })?;
            plan_matrix_parameters(kernel, target, &mut self.matrix);
        }

        let mut work = 0;
        for (region_index, region) in body.regions().iter().enumerate() {
            work = checked_work(work, region.instructions().len(), options.maximum_instructions())?;
            let region = body.region_ref(RegionId::new(region_index))?;

            // The same region can receive different inputs at different call sites.
            let exclusive = counted[region_index].filter(|_| uses[region_index] == 1);
            let loop_body = body_loops[region_index].is_some();
            let induction = exclusive.filter(|_| loop_body);
            let predicate = exclusive.is_some() && !loop_body;
            let updates = loop_body && uses[region_index] == 1;
            let mut depths = deferred_depths(region, options);
            let scalars = uniform_scalars(
                region,
                induction,
                self.pipelines.get(&region.id()),
                &self.counted_loops,
                target.threads_per_block(),
            );
            let mut skip_storage = omitted_storage(kernel, region, loop_body, &scalars);
            let plan_tiles = self.uses_tmem && target.blocks_per_cluster() == 1;
            if updates || plan_tiles {
                let mut counts = atom_use_counts(region);
                if updates {
                    plan_accumulators(region, induction, &counts, &mut self.accumulators);
                    self.matrix.placement.plan_sums(region, &counts, &mut self.accumulators, &mut skip_storage);
                }
                if plan_tiles {
                    tiles::plan_tiles(region, &counts, &mut self.matrix, &mut depths);
                    defer_reductions(region, &counts, &self.accumulators, &mut depths);
                }
                if updates {
                    self.matrix.reuse_results(region, &mut counts, &depths, &self.accumulators);
                }
            }

            if let Some(sum) = self.matrix.placement.scaled_sum() {
                sum.plan_storage(region, &mut skip_storage, &mut depths);
            }

            if self.uses_tmem {
                plan_tensor_memory(
                    region,
                    target,
                    &self.matrix,
                    &scalars,
                    &depths,
                    &mut self.storage,
                    &mut self.instruction_scratch,
                )?;
            }

            if let Some(pipeline) = self.pipelines.get(&region.id()) {
                if let Some(table) = pipeline.table_instruction() {
                    self.pipeline_loads.insert(table, LoopLoad::Index);
                }
                for load in pipeline.loads() {
                    let bytes = ArrayAddressing::new(load.tile().clone())?.storage_byte_len();
                    let size = bytes.checked_mul(pipeline.stages()).ok_or_else(|| Error::Invalid {
                        message: "loop copy storage exceeds the native address range".to_owned(),
                    })?;
                    self.storage.push((load.output(), ArrayType::new_static(DataType::U8, [size])));
                    self.pipeline_loads.insert(load.instruction(), LoopLoad::Prefetched);
                    skip_storage[load.output().atom().index()] = true;
                }
            }

            for (atom_index, atom) in region.atoms().iter().enumerate() {
                let atom_type = atom.r#type();
                if let ArrayIrType::Array(r#type) = atom_type.as_ref() {
                    let count = validate_array(r#type)?;
                    if atom.as_constant().is_some() {
                        work = checked_work(work, count, options.maximum_instructions())?;
                    }

                    let id = ValueId::new(region.id(), AtomId::new(atom_index));
                    if !predicate
                        && !skip_storage[atom_index]
                        && depths[atom_index] == 0
                        && !scalars[atom_index]
                        && !self.accumulators.contains_key(&id)
                    {
                        self.storage.push((id, r#type.clone()));
                    }
                } else if matches!(atom.as_constant(), Some(ArrayIrValue::Dimension(_))) {
                    work = checked_work(work, 1, options.maximum_instructions())?;
                }
            }

            for (index, instruction) in region.instructions().iter().enumerate() {
                let id = InstructionId::new(region.id(), index);
                self.plan_instruction(region, id, target, options, schedule, &mut work)
                    .map_err(|error| error.at_instruction(id, instruction.provenance()))?;
            }
        }

        // Report invalid uses at the instruction before diagnosing missing releases at kernel exit.
        if let Some(id) = unreleased {
            let instruction = body.instruction(id)?;
            return Err(Error::Unsupported {
                operation: instruction.operation().name(),
                reason: "every tensor memory allocation must be explicitly released before kernel exit".to_owned(),
            }
            .at_instruction(id, instruction.provenance()));
        }

        Ok(reusable)
    }

    /// Validates the native requirements of one instruction and records the resources that it needs.
    ///
    /// Literal elements are added to `work`. Matrix products, except for warp products, add their packed inputs to the
    /// instruction scratch. A scratch operation adds its referent to the storage. Other array operations must have a
    /// scalar implementation, which [`arrays::validate`] checks. Explicit tensor memory operations need no work here
    /// because [`plan_tensor_memory`] handles them.
    fn plan_instruction<Extension: KernelExtension + Into<GpuOperation>>(
        &mut self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        id: InstructionId,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
        work: &mut usize,
    ) -> Result<(), Error> {
        let instruction = &region.instructions()[id.index()];
        let literal_elements = match instruction.operation() {
            KernelOperation::Portable(
                ArrayIrOperation::Dimension(DimensionOperation::Constant(_))
                | ArrayIrOperation::Array(ArrayOperation::FillLike(_)),
            ) => 1,
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(operation))) => {
                ArrayAddressing::new(operation.value().r#type().into_owned())?.element_count()
            }
            _ => 0,
        };

        if literal_elements != 0 {
            *work = checked_work(*work, literal_elements, options.maximum_instructions())?;
        }

        match instruction.operation() {
            KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
                let [output] = instruction.outputs() else {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "array operation requires exactly one output".to_owned(),
                    });
                };
                let inputs = instruction.inputs().iter().map(|&input| array_type(region, input)).collect::<Vec<_>>();
                let output = array_type(region, *output);
                if matches!(operation, ArrayOperation::ConvertElementType(_))
                    && output.data_type() == DataType::F8E4M3FN
                    && (!tmem::supports_tmem(target) || !bounded_e4m3(region, instruction.inputs()[0]))
                {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "conversion to `F8E4M3FN` requires a tensor memory target and an `F32` input \
                                 clamped to [-448, 448]"
                            .to_owned(),
                    });
                }

                let transport = match (options.mma(), operation) {
                    (Some(Mma::Warp), ArrayOperation::Dot(operation)) => {
                        mma::validate_warp(target, operation, &inputs, &output)?;
                        self.matrix.warp = true;
                        return Ok(());
                    }
                    (Some(Mma::Warp), ArrayOperation::ScaledDot(_)) => {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "`mma.sync` does not support `scaled_dot`".to_owned(),
                        });
                    }
                    (Some(Mma::Tmem), ArrayOperation::Dot(_)) => {
                        let direct = self.matrix.tiles.contains_key(&id);
                        let buffers = self.matrix.placement.transports(id, direct);
                        self.instruction_scratch.push((id, buffers));
                        return Ok(());
                    }
                    (Some(Mma::Tmem), ArrayOperation::ScaledDot(_)) => {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "`tcgen05` cannot preserve `scaled_dot` rounding. Use `tmem_scaled_matmul` for \
                                     native rounding"
                                .to_owned(),
                        });
                    }
                    (Some(Mma::Wgmma), ArrayOperation::Dot(operation)) => {
                        mma::requirements(operation, &inputs, &output)?
                    }
                    (Some(Mma::Wgmma), ArrayOperation::ScaledDot(operation)) => {
                        mma::scaled_requirements(operation, &inputs, &output)?
                    }
                    _ => return arrays::validate(operation, &inputs, &output),
                };
                self.instruction_scratch.push((id, transport.into()));
            }
            KernelOperation::Scratch(scratch) => {
                if scratch.alignment() > 16 {
                    return Err(Error::Unsupported {
                        operation: scratch.name(),
                        reason: "scratch alignment above 16 bytes is not supported".to_owned(),
                    });
                }
                validate_array(scratch.referent())?;
                self.storage.push((ValueId::new(id.region(), instruction.outputs()[0]), scratch.referent().clone()));
            }
            KernelOperation::Extension(extension) => match extension.clone().into() {
                GpuOperation::Tmem(_) => {}
                GpuOperation::Quantization(operation) => {
                    if matches!(
                        operation,
                        QuantizationOperation::Nvfp4Quantize { .. }
                            | QuantizationOperation::Nvfp4QuantizeWithMaximum(_)
                            | QuantizationOperation::Mxfp8Quantize
                    ) && !target.threads_per_block().is_multiple_of(32)
                    {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "block quantization requires whole warps".to_owned(),
                        });
                    }
                }
                GpuOperation::BlockScaledMatmul => {
                    self.instruction_scratch.push((id, self.matrix.placement.transports(id, false)));
                }
                GpuOperation::Wgmma => {
                    target.validate_wgmma(schedule, Some(GpuOperation::Wgmma.name()))?;
                    let operation = DotOperation::matmul().with_accumulation_type(DataType::F32);
                    let inputs = [0, 1].map(|index| array_type(region, instruction.inputs()[index]));
                    let output = array_type(region, instruction.outputs()[0]);
                    let transport = mma::requirements(&operation, &inputs, &output)?;
                    self.instruction_scratch.push((id, transport.into()));
                }
                native @ (GpuOperation::Nvfp4 { .. } | GpuOperation::Nvfp4Sparse { .. }) => {
                    let left = array_type(region, instruction.inputs()[0]);
                    let output = array_type(region, instruction.outputs()[0]);
                    validate_nvfp4(target, native, &left, &output)?;
                }
            },
            _ => {}
        }

        Ok(())
    }
}

/// Shared buffers of one region that remain live while it executes its nested regions.
///
/// Planning creates one instance per region in arena order to overlap the storage of sibling loops. Only a reusable
/// loop owns buffers here. Every other region has an empty range, and its buffers stay at fixed offsets.
struct RegionStorage {
    /// Indices of the local buffers that can be reused once the loop drains its copies.
    buffers: Range<usize>,

    /// Regions called by the instructions in this region.
    children: Vec<RegionId>,
}

impl RegionStorage {
    /// Assigns an offset to each region and returns the largest end, starting from `base`.
    ///
    /// `allocate` receives a region and its offset and returns the end of its own allocation. The unit is up to the
    /// caller, which uses bytes for buffers and slots for transaction barriers. Regions precede their callers. Walking
    /// backwards places each child after all live parents and lets sequential calls reuse the entire preceding subtree,
    /// including any nested loops.
    fn place(
        regions: &[Self],
        base: usize,
        mut allocate: impl FnMut(RegionId, usize) -> Result<usize, Error>,
    ) -> Result<usize, Error> {
        let mut offsets = vec![base; regions.len()];
        let mut maximum = base;
        for (index, region) in regions.iter().enumerate().rev() {
            let end = allocate(RegionId::new(index), offsets[index])?;
            maximum = maximum.max(end);
            for child in &region.children {
                offsets[child.index()] = offsets[child.index()].max(end);
            }
        }
        Ok(maximum)
    }
}

impl SharedMemory {
    /// Gives every buffer its own bytes. This is [`Self::with_reuse`] without any reusable loops, so stricter
    /// alignments come first and the offsets stay in buffer order.
    pub(super) fn new(buffers: Vec<(ArrayType, usize)>, maximum: usize) -> Result<Self, Error> {
        Self::with_reuse(buffers, maximum, &[])
    }

    /// Places the buffers in one allocation, overlapping the storage of loops that never run at the same time.
    ///
    /// Each entry of `buffers` holds an array type and its alignment in bytes. Each entry of `regions` names the
    /// buffers of a drained loop. The remaining buffers are fixed. They come first, with stricter alignments before
    /// weaker ones, and nested loops follow their parents. In this example the entry region runs loop `A`, which
    /// contains loop `B`, and then loop `C`.
    ///
    /// ```text
    /// entry region
    /// ├─ loop A            byte offset ────────▶
    /// │  └─ loop B         ┌─────────────────┬───────────┬─────────┐
    /// └─ loop C            │ fixed buffers   │ A         │ B       │  while B runs
    ///                      ├─────────────────┼───────────┴───┬─────┘
    ///                      │ fixed buffers   │ C             │        while C runs
    ///                      └─────────────────┴───────────────┘
    /// ```
    ///
    /// Loop `C` starts at the same offset as loop `A` and reuses the bytes of the whole subtree. Overlapping buffers
    /// keep separate typed views at the same base, so even loops with different tile shapes and element types can share
    /// the largest allocation.
    ///
    /// If this layout exceeds `maximum` bytes, the fixed buffers are also tried in declaration order. The offsets are
    /// always returned in buffer order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SharedMemory`] with the smaller requirement if neither order fits and [`Error::Invalid`] if an
    /// alignment is not 16, 128, 256 or 1024 bytes.
    fn with_reuse(buffers: Vec<(ArrayType, usize)>, maximum: usize, regions: &[RegionStorage]) -> Result<Self, Error> {
        const ALIGNMENTS: [usize; 4] = [pipeline::MATRIX_ALIGNMENT, 256, 128, 16];

        let mut alignment = 16;
        for &(_, requested) in &buffers {
            if !ALIGNMENTS.contains(&requested) {
                return Err(Error::Invalid {
                    message: "shared memory alignment must be 16, 128, 256, or 1024 bytes".to_owned(),
                });
            }
            alignment = alignment.max(requested);
        }

        let mut offsets = vec![0; buffers.len()];
        let mut place = |end: usize, index: usize| {
            let (r#type, requested) = &buffers[index];
            let bytes = ArrayAddressing::new(r#type.clone())?.storage_byte_len();
            let offset = end
                .checked_next_multiple_of(*requested)
                .ok_or(Error::SharedMemory { required: usize::MAX, maximum })?;
            offsets[index] = offset;
            offset.checked_add(bytes).ok_or(Error::SharedMemory { required: usize::MAX, maximum })
        };

        let mut shared = vec![false; regions.iter().map(|region| region.buffers.end).max().unwrap_or(0)];
        for region in regions {
            shared[region.buffers.clone()].fill(true);
        }

        let mut layout = |ordered: bool| -> Result<usize, Error> {
            let mut end = 0;
            for &priority in if ordered { ALIGNMENTS.as_slice() } else { &[0] } {
                for (index, &(_, requested)) in buffers.iter().enumerate() {
                    if (!ordered || requested == priority) && !shared.get(index).copied().unwrap_or(false) {
                        end = place(end, index)?;
                    }
                }
            }

            RegionStorage::place(regions, end, |region, base| {
                regions[region.index()].buffers.clone().try_fold(base, &mut place)
            })
        };

        let mut required = layout(true)?;

        // A barrier between two TMA destinations can occupy an alignment gap in declaration order.
        if required > maximum && alignment > 16 {
            required = required.min(layout(false)?);
        }
        if required > maximum {
            return Err(Error::SharedMemory { required, maximum });
        }

        Ok(Self { buffers, offsets, alignment, bytes: required })
    }
}

/// Returns whether the array operation at `index` can overlap an outstanding tensor memory issue, so that emission can
/// omit its block barrier.
///
/// The operation must be the only instruction between a commit and the wait for the same token. It reads immutable
/// inputs and writes its own result. No consumer can observe the result before the wait's block barrier publishes it.
pub(super) fn overlaps_tensor_memory<Extension: KernelExtension + Into<GpuOperation>>(
    instructions: &[Instruction<KernelOperation<Extension>>],
    index: usize,
) -> bool {
    let (Some(commit), Some(wait)) = (instructions[..index].last(), instructions.get(index + 1)) else {
        return false;
    };
    matches!(instructions[index].operation(), KernelOperation::Portable(ArrayIrOperation::Array(_)))
        && tmem_operation(commit) == Some(TmemOperation::Commit)
        && tmem_operation(wait) == Some(TmemOperation::Wait)
        && commit.inputs() == wait.inputs()
}

/// Returns the flat element count after checking the native layout and index limits without constructing MLIR.
///
/// Returns [`Error::Unsupported`] for well-formed arrays with a dynamic shape, host memory, a sharding, an unsupported
/// element type, or a layout other than untiled dense row-major. The caller can then try another compiler. An array
/// beyond the native index limits is [`Error::Invalid`].
pub(super) fn validate_array(r#type: &ArrayType) -> Result<usize, Error> {
    let Some(shape) = r#type.static_shape() else {
        return Err(Error::Unsupported { operation: "array", reason: "requires static array shapes".to_owned() });
    };

    if r#type.memory() != Memory::Device {
        return Err(Error::Unsupported { operation: "array", reason: "requires device-resident arrays".to_owned() });
    }

    if r#type.sharding().is_some() {
        return Err(Error::Unsupported {
            operation: "array",
            reason: "requires unsharded kernel-local array types".to_owned(),
        });
    }

    if !matches!(
        r#type.data_type(),
        DataType::Boolean
            | DataType::U8
            | DataType::F8E4M3FN
            | DataType::F8E5M2
            | DataType::F8E8M0FNU
            | DataType::I32
            | DataType::U32
            | DataType::I64
            | DataType::U64
            | DataType::F16
            | DataType::BF16
            | DataType::F32
            | DataType::F64,
    ) {
        return Err(Error::Unsupported {
            operation: "array",
            reason: format!("unsupported array element type `{}`", r#type.data_type()),
        });
    }

    if shape.dimensions().iter().any(|extent| *extent > i32::MAX as usize) {
        return Err(Error::Invalid { message: "array extent exceeds the native signed index range".to_owned() });
    }

    if !r#type.has_contiguous_row_major_layout() {
        return Err(Error::Unsupported {
            operation: "array",
            reason: "requires untiled dense row-major arrays".to_owned(),
        });
    }

    let addressing = ArrayAddressing::new(r#type.clone())?;
    if addressing.storage_byte_len() > i64::MAX as usize {
        return Err(Error::Invalid { message: "array storage exceeds native index limits".to_owned() });
    }

    Ok(addressing.element_count())
}

/// Returns whether `input` is an `F32` value clamped to a constant interval within [-448, 448].
///
/// The native conversion saturates on overflow, whereas an ordinary cast to `F8E4M3FN` produces NaN. The producer must
/// be a minimum with a constant upper bound applied to a maximum with a constant lower bound, so that both conversions
/// round the same values. Each constant must be the right-hand side input.
fn bounded_e4m3<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    input: AtomId,
) -> bool {
    let bound = |value| {
        let producer = region.instructions().iter().find(|op| op.outputs() == [value])?;
        let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = producer.operation() else {
            return None;
        };
        let &[source, limit] = producer.inputs() else { return None };
        let ArrayIrValue::Array(limit) = region.atoms()[limit.index()].as_constant()? else { return None };
        let limit: f32 = limit.concretize().ok()?;
        Some((operation, source, limit))
    };
    let Some((ArrayOperation::Min(_), source, upper)) = bound(input) else { return false };
    let Some((ArrayOperation::Max(_), _, lower)) = bound(source) else { return false };
    -448.0 <= lower && lower <= upper && upper <= 448.0
}

/// Checks the support and access requirements of a single verified instruction, independently of storage and
/// scheduling.
///
/// The checks fall into the following families, in the order of the body.
///
///   - Unsigned division requires a positive constant divisor, and dynamic indices require a non-empty axis.
///   - Guards, casts and assertions are always rejected.
///   - Dimension operations must have static or representable bounds.
///   - Reference additions must match the element type of their destination. Atomic additions also restrict the
///     destination, its accesses and its element type.
///   - Conditions can return only arrays. Loops need a scalar predicate and must forward references and dimensions
///     unchanged.
///   - Tile loads and stores must prove their windows without a runtime check.
///   - Asynchronous copies are checked by [`validate_copy`].
///
/// Array operations, scratch allocations and native products are checked by [`Plan::plan_instruction`], and explicit
/// tensor memory operations by [`plan_tensor_memory`]. An operation outside of these families returns
/// [`Error::Unsupported`], as do most failures. A tile window with invalid types returns [`Error::Type`].
fn validate_instruction<Extension: KernelExtension + Into<GpuOperation>>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    options: &Options,
    instruction_id: InstructionId,
    instruction: &Instruction<KernelOperation<Extension>>,
) -> Result<(), Error> {
    let definition = kernel.definition();
    let atoms = definition.body().region(instruction_id.region())?.atoms();
    let operation = instruction.operation();

    // Integer division by zero is undefined in the native instruction. Only lower unsigned quotients
    // when the divisor is a positive scalar constant.
    if matches!(operation, KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Div(_))))
        && atoms[instruction.outputs()[0].index()].r#type().as_array_type()?.data_type() == DataType::U32
    {
        let divisor = ValueId::new(instruction_id.region(), instruction.inputs()[1]);
        let value = pipeline::array_literal(definition, divisor).and_then(pipeline::integer_literal);
        if value.is_none_or(|value| value == 0) {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: "unsigned division requires a positive scalar constant divisor".to_owned(),
            });
        }
    }

    // A dynamic index clamps to an element of the logical view, even in a padded window. An empty axis has
    // no such element. Window masks resolve the same view without declaring a memory access.
    let transforms = match operation {
        KernelOperation::WindowMask(mask) => mask.transforms(),
        _ => operation.reference_access_descriptor(0).map(|access| access.transforms()).unwrap_or_default(),
    };
    if transforms.iter().any(|transform| transform.binding_count() != 0) {
        let input = atoms[instruction.inputs()[0].index()].r#type();
        let ArrayIrType::Reference(reference) = input.as_ref() else { unreachable!() };
        let mut shape = shape(reference.referent())?;
        for transform in transforms {
            match transform {
                ArrayReferenceTransform::Slice { axes } => shape = axes.iter().map(|axis| axis.size()).collect(),
                ArrayReferenceTransform::Index { axis, .. } => {
                    if shape.remove(*axis) == 0 {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "cannot dynamically index an empty reference axis".to_owned(),
                        });
                    }
                }
            }
        }
    }

    match operation {
        // Guards, casts and assertions have no native lowering.
        KernelOperation::Portable(ArrayIrOperation::Guard(_))
        | KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Guard(_))) => {
            return Err(Error::Unsupported {
                operation: "guard",
                reason: "runtime type checks require native failure propagation".to_owned(),
            });
        }
        KernelOperation::Portable(ArrayIrOperation::Cast(_))
        | KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Cast(_))) => {
            // This rejects every cast, including the unchecked identity and layout casts that transforms stage through
            // `CastOperation::bind_unchecked` (e.g., when a tangent is rebound at its primal's type), so transformed
            // kernel bodies that acquire one are unsupported until the native lowering handles casts.
            return Err(Error::Unsupported {
                operation: "cast",
                reason: "casts are not supported by the baseline scalar lowering".to_owned(),
            });
        }
        KernelOperation::Portable(ArrayIrOperation::Assert(_))
        | KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Assert(_))) => {
            return Err(Error::Unsupported {
                operation: "assert",
                reason: "runtime assertions require native failure propagation".to_owned(),
            });
        }

        // `Plan::plan_instruction` checks array operations against the selected native instructions.
        KernelOperation::Portable(ArrayIrOperation::Array(_)) => {}

        // Dimension arithmetic and conversions.
        KernelOperation::Portable(ArrayIrOperation::Dimension(operation)) => {
            validate_dimension(operation)?;
        }
        KernelOperation::Portable(ArrayIrOperation::DimensionSize(size)) => {
            // A verified input may specialize an axis that was dynamic when the operation was created.
            let input = atoms[instruction.inputs()[0].index()].r#type();
            let ArrayIrType::Array(input) = input.as_ref() else { unreachable!() };
            if input.shape().dimensions()[size.axis()].value().is_none() {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "dimension sizes must be specialized before GPU compilation".to_owned(),
                });
            }
        }
        KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(operation)) => {
            let input = atoms[instruction.inputs()[0].index()].r#type();
            let ArrayIrType::Array(input) = input.as_ref() else { unreachable!() };
            if operation.input_extent_range(input.data_type()).is_none() {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "no input scalar satisfies the declared dimension bounds".to_owned(),
                });
            }
        }

        // Comparisons and ordinary reference accesses have no further requirements.
        KernelOperation::Portable(
            ArrayIrOperation::Compare(_)
            | ArrayIrOperation::DimensionToScalar(_)
            | ArrayIrOperation::ReferenceRead(_)
            | ArrayIrOperation::ReferenceFreeze(_)
            | ArrayIrOperation::ReferenceWrite(_)
            | ArrayIrOperation::ReferenceSwap(_),
        ) => {}
        KernelOperation::Portable(ArrayIrOperation::ReferenceAddUpdate(_)) => {
            // The update is added in its own element type, which must be the referent element type because
            // reference views keep that type. Its shape may broadcast to the view, and admission otherwise follows
            // the baseline addition.
            let reference = atoms[instruction.inputs()[0].index()].r#type();
            let update = atoms[instruction.inputs()[1].index()].r#type();
            let (ArrayIrType::Reference(reference), ArrayIrType::Array(update)) = (reference.as_ref(), update.as_ref())
            else {
                unreachable!()
            };

            if update.data_type() != reference.referent().data_type() {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "updates require the element type of their reference".to_owned(),
                });
            }

            let addition = ArrayOperation::Add(AddOperation::new());

            arrays::validate(&addition, &[update.clone(), update.clone()], update).map_err(|error| match error {
                Error::Unsupported { reason, .. } => Error::Unsupported { operation: operation.name(), reason },
                error => error,
            })?;
        }
        KernelOperation::Portable(ArrayIrOperation::ReferenceAtomicAddUpdate(atomic)) => {
            let entry = definition.body().entry_region_ref();

            if instruction_id.region() != entry.id() || !atomic.transforms().is_empty() {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "atomic addition requires an untransformed kernel parameter in the entry region".to_owned(),
                });
            }

            let destination = ValueId::new(entry.id(), instruction.inputs()[0]);
            let parameter = atomic_parameter(kernel, destination, operation.name())?;

            // The dense ABI checked by `Plan::new` supplies an aligned base pointer. A whole scalar starts
            // at element zero, so no slice, padding or offset can change that alignment.
            let update = entry.atoms()[instruction.inputs()[1].index()].r#type();
            let ArrayIrType::Array(update) = update.as_ref() else { unreachable!() };
            if parameter.r#type().rank() != 0
                || parameter.r#type().data_type() != DataType::F32
                || parameter.mapping().boundary_policy() != BoundaryPolicy::InBounds
                || update.rank() != 0
                || update.data_type() != DataType::F32
            {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "atomic addition requires an in-bounds `f32` scalar and an `f32` scalar update".to_owned(),
                });
            }
        }

        // Structured control flow. Emission copies branch results into shared destinations, which only arrays have.
        KernelOperation::Portable(ArrayIrOperation::Condition(_)) => {
            if instruction
                .outputs()
                .iter()
                .any(|id| !matches!(atoms[id.index()].r#type().as_ref(), ArrayIrType::Array(_)))
            {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "conditional branches must return only arrays".to_owned(),
                });
            }
        }
        KernelOperation::Portable(ArrayIrOperation::While(_)) => {
            let program = definition.body();
            let condition = program.region(instruction.regions()[0])?;
            let outputs = condition.output_types();
            if !matches!(outputs.as_slice(), [ArrayIrType::Array(r#type)] if r#type.rank() == 0) {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "loop conditions must return a scalar predicate".to_owned(),
                });
            }

            // Arrays move through shared slots. Other carries keep their entering reference or index.
            let body = program.region(instruction.regions()[1])?;
            for (input, output) in body.input_ids().iter().zip(body.output_ids()) {
                if input != output && !matches!(body.atoms()[input.index()].r#type().as_ref(), ArrayIrType::Array(_)) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "loop bodies must forward reference and dimension carries unchanged".to_owned(),
                    });
                }
            }
        }

        // Tile windows must be proven, because the kernel cannot report a failed runtime check.
        operation @ (KernelOperation::TileLoad(_) | KernelOperation::TileStore(_)) => {
            let input_types = instruction
                .inputs()
                .iter()
                .map(|input| atoms[input.index()].r#type().into_owned())
                .collect::<Vec<_>>();
            let proof = match operation {
                KernelOperation::TileLoad(load) => load.validate_total_windows(&input_types),
                KernelOperation::TileStore(store) => {
                    if store.is_atomic() {
                        let destination = ValueId::new(instruction_id.region(), instruction.inputs()[0]);
                        let parameter = atomic_parameter(kernel, destination, operation.name())?;
                        if !matches!(parameter.r#type().data_type(), DataType::F32 | DataType::U32) {
                            return Err(Error::Unsupported {
                                operation: operation.name(),
                                reason: "atomic tile addition requires an `f32` or `u32` destination".to_owned(),
                            });
                        }
                    }
                    store.validate_total_windows(&input_types)
                }
                _ => unreachable!(),
            };
            proof.map_err(|error| match error {
                TileLoadWindowError::Type(error) => Error::Type(error),
                TileLoadWindowError::Unproven { reason } => {
                    Error::Unsupported { operation: operation.name(), reason: reason.to_owned() }
                }
            })?;
        }

        // Other planning steps check scratch allocations, the order of waits and native extensions.
        KernelOperation::Scratch(_)
        | KernelOperation::Wait(_)
        | KernelOperation::MaskedLoad(_)
        | KernelOperation::MaskedStore(_)
        | KernelOperation::MaskedSwap(_)
        | KernelOperation::WindowMask(_)
        | KernelOperation::Extension(_) => {}
        KernelOperation::AsyncCopy(operation) => {
            return validate_copy(kernel, instruction_id, operation, target, options);
        }
        _ => {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: "operation has no baseline GPU lowering".to_owned(),
            });
        }
    }

    Ok(())
}

/// Returns the global parameter behind the destination of an atomic addition, following bounded loop captures.
///
/// Every view retains the alignment of an element because the dense ABI supplies an aligned base and all offsets and
/// strides count whole elements. Returns [`Error::Unsupported`], attributed to `operation`, unless the destination is a
/// read-write parameter that the kernel accesses only through atomic additions.
fn atomic_parameter<'a, Extension: KernelExtension>(
    kernel: &'a VerifiedKernel<'_, Extension>,
    destination: ValueId,
    operation: &'static str,
) -> Result<&'a KernelParameter, Error> {
    let definition = kernel.definition();
    let Some(index) = pipeline::source_parameter(definition, destination) else {
        return Err(Error::Unsupported {
            operation,
            reason: "atomic addition requires a global kernel parameter".to_owned(),
        });
    };

    let parameter = &definition.operation().parameters()[index];
    if parameter.access() != KernelParameterAccess::ReadWrite
        || !definition.references().parameter(index).unwrap().is_atomic_only()
    {
        return Err(Error::Unsupported {
            operation,
            reason: "atomic addition requires a read-write parameter with only atomic accesses".to_owned(),
        });
    }

    Ok(parameter)
}

/// Returns whether an operation has no effect other than reading references, so that it can be repeated independently
/// for each group of output channels. A loop body with only these operations can also share its local storage with
/// other loops.
pub(super) fn read_only<Extension: KernelExtension>(operation: &KernelOperation<Extension>) -> bool {
    matches!(
        operation,
        KernelOperation::TileLoad(_)
            | KernelOperation::Portable(
                ArrayIrOperation::Array(_)
                    | ArrayIrOperation::Dimension(_)
                    | ArrayIrOperation::DimensionFromScalar(_)
                    | ArrayIrOperation::DimensionToScalar(_)
                    | ArrayIrOperation::Compare(_)
                    | ArrayIrOperation::ReferenceRead(_)
            )
    )
}

/// Returns the number of local uses of each atom, including values forwarded directly to the caller. An instruction
/// that takes the same atom twice counts as two uses.
pub(super) fn atom_use_counts<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
) -> Vec<usize> {
    let mut counts = vec![0; region.atoms().len()];
    for input in region.instructions().iter().flat_map(Instruction::inputs).chain(region.output_ids()) {
        counts[input.index()] += 1;
    }
    counts
}

/// Marks the arrays of a region that need no allocation because they borrow existing storage or are computed at a
/// store.
///
/// The returned vector has one entry per atom. An array is omitted in the following cases.
///
///   - A region input borrows the caller's storage. In a loop body, an input returned at another position is the
///     exception. It needs a snapshot because another carry may overwrite it during the simultaneous updates.
///   - A loop result borrows its input if the body returns that carry unchanged and the loop is not itself inside a
///     loop body. It also takes over an input that is a private array with no other use. Only results of array
///     operations, reference reads and earlier loops can be private.
///   - Up to two adjacent operations before a write in the entry region become views of the store if each satisfies
///     [`store_view`] and has a single use. This applies only if the entry region contains a loop.
///   - The old value of a swap is omitted if verification proved that it is unused.
fn omitted_storage<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    loop_body: bool,
    scalars: &[bool],
) -> Vec<bool> {
    // Region inputs borrow the caller's storage. A loop body needs a snapshot only when it forwards an old input
    // into another position. Multiple consumers of that input share the same snapshot.
    let mut skip_storage = vec![false; region.atoms().len()];

    for input in region.input_ids() {
        skip_storage[input.index()] = true;
    }

    if loop_body {
        for (input, output) in region.input_ids().iter().zip(region.output_ids()) {
            if input != output {
                skip_storage[output.index()] = false;
            }
        }
    }

    // An unchanged carry borrows its input, including the runtime limit. An updated carry can take over a private
    // snapshot when the loop is its only user. Pass that ownership through successive loops, but never turn a borrowed
    // input into a writable slot.
    if region
        .instructions()
        .iter()
        .any(|instruction| matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_))))
    {
        let uses = atom_use_counts(region);
        let mut owned = vec![false; region.atoms().len()];
        for (index, instruction) in region.instructions().iter().enumerate() {
            match instruction.operation() {
                KernelOperation::Portable(ArrayIrOperation::Array(_) | ArrayIrOperation::ReferenceRead(_)) => {
                    for output in instruction.outputs() {
                        owned[output.index()] = !scalars[output.index()] && uses[output.index()] == 1;
                    }
                }
                KernelOperation::Portable(ArrayIrOperation::While(_)) => {
                    let body = region.with_id(instruction.regions()[1]).unwrap();
                    for (position, (&input, &output)) in
                        instruction.inputs().iter().zip(instruction.outputs()).enumerate()
                    {
                        let unchanged = body.input_ids()[position] == body.output_ids()[position];

                        // An enclosing loop can return this value in a different position. Its simultaneous updates
                        // must still see the old input even if another carry has already overwritten it.
                        skip_storage[output.index()] = (unchanged && !loop_body) || owned[input.index()];
                        owned[output.index()] = uses[output.index()] == 1
                            && !scalars[output.index()]
                            && (!unchanged || owned[input.index()]);
                    }
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_))
                    if region.id() == kernel.definition().body().entry() =>
                {
                    // Compute the final normalization and conversion as scalar views in the store. Adjacency keeps
                    // every input live and single use ensures each element is evaluated at most once.
                    let mut value = instruction.inputs()[1];
                    for source in region.instructions()[..index].iter().rev().take(2) {
                        if source.outputs() != [value] || uses[value.index()] != 1 || !store_view(region, source) {
                            break;
                        }

                        skip_storage[value.index()] = true;
                        value = source.inputs()[0];
                    }
                }
                _ => {}
            }
        }
    }

    // A swap whose old value is unused is a store, including the first write to an uninitialized output.
    for (index, instruction) in region.instructions().iter().enumerate() {
        if matches!(
            instruction.operation(),
            KernelOperation::Portable(ArrayIrOperation::ReferenceSwap(_)) | KernelOperation::MaskedSwap(_),
        ) && kernel.definition().references().swap_lowering(InstructionId::new(region.id(), index))
            == Some(KernelSwapLowering::Store)
        {
            skip_storage[instruction.outputs()[0].index()] = true;
        }
    }

    skip_storage
}

/// Returns whether a store can evaluate this conversion or division as a view of its first input.
///
/// Such an operation can retain its input's physical shape at the store, including when each block owns a different
/// group of columns. The input and output shapes must match, because broadcasting the numerator would repeat its
/// computation.
pub(super) fn store_view<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    instruction: &Instruction<KernelOperation<Extension>>,
) -> bool {
    matches!(
        instruction.operation(),
        KernelOperation::Portable(ArrayIrOperation::Array(
            ArrayOperation::Div(_) | ArrayOperation::ConvertElementType(_),
        )),
    ) && array_type(region, instruction.inputs()[0]).shape() == array_type(region, instruction.outputs()[0]).shape()
}

/// Returns the type of a verified array input or output. Panics if the atom is not an array.
fn array_type<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    atom: AtomId,
) -> ArrayType {
    let ArrayIrType::Array(r#type) = region.atoms()[atom.index()].r#type().into_owned() else { unreachable!() };
    r#type
}

/// Checks the native warp size and tile constraints of a dense or sparse `NVFP4` instruction. Returns
/// [`Error::Unsupported`] if the target or the matrix shapes do not satisfy them.
fn validate_nvfp4(target: &Target, native: GpuOperation, left: &ArrayType, output: &ArrayType) -> Result<(), Error> {
    if !matches!(target.compute_capability(), (12, 0) | (12, 1)) || target.threads_per_block() != 32 {
        return Err(Error::Unsupported {
            operation: native.name(),
            reason: "native block scaled warp MMA requires compute capability 12.0 or 12.1 and exactly 32 threads \
                     per block"
                .to_owned(),
        });
    }

    // Each native tile consumes 32 packed bytes from the left-hand side input, representing 64 dense or 128 sparse
    // values.
    let left = left.static_shape().unwrap();
    let output = output.static_shape().unwrap();
    if output.dimensions()[0] == 0
        || !output.dimensions()[0].is_multiple_of(16)
        || output.dimensions()[1] == 0
        || !output.dimensions()[1].is_multiple_of(8)
        || !left.dimensions()[1].is_multiple_of(32)
    {
        return Err(Error::Unsupported {
            operation: native.name(),
            reason: if matches!(native, GpuOperation::Nvfp4Sparse { .. }) {
                "native sparse NVFP4 requires positive `M`, `N`, and `K` divisible by 16, 8, and 128 respectively"
            } else {
                "native NVFP4 requires positive `M`, `N`, and `K` divisible by 16, 8, and 64 respectively"
            }
            .to_owned(),
        });
    }

    Ok(())
}

/// Returns whether the instruction needs a block barrier. Materialized outputs are published after the write, and
/// scalar conversions finish reading shared storage before its reuse. Copy groups and native extensions manage their
/// own synchronization, but the answer for them is still `true`. `deferred` returns whether an atom has no physical
/// storage to protect.
fn requires_barrier<Extension: KernelExtension>(
    instruction: &Instruction<KernelOperation<Extension>>,
    deferred: impl FnOnce(AtomId) -> bool,
) -> bool {
    match instruction.operation() {
        KernelOperation::Scratch(_)
        | KernelOperation::Portable(
            ArrayIrOperation::Dimension(_)
            | ArrayIrOperation::DimensionSize(_)
            | ArrayIrOperation::DimensionToScalar(_),
        ) => false,
        KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(_)) => !deferred(instruction.inputs()[0]),
        KernelOperation::Portable(ArrayIrOperation::Array(_) | ArrayIrOperation::ReferenceRead(_))
        | KernelOperation::TileLoad(_) => !instruction.outputs().first().is_some_and(|output| deferred(*output)),
        _ => true,
    }
}

/// Returns the native tensor memory operation, if any, at an instruction.
pub(super) fn tmem_operation<Extension: KernelExtension + Into<GpuOperation>>(
    instruction: &Instruction<KernelOperation<Extension>>,
) -> Option<TmemOperation> {
    if let KernelOperation::Extension(extension) = instruction.operation()
        && let GpuOperation::Tmem(operation) = extension.clone().into()
    {
        Some(operation)
    } else {
        None
    }
}

/// Assigns columns to the explicit tensor memory allocations and returns the first allocation still live at exit.
///
/// The walk enters each loop body at its point of use, so its local allocations count against the columns still live in
/// the enclosing region. The portable verifier checks initialization, reference identity and use after release. The
/// caller reports a missing release only after validating the remaining instructions.
///
/// The following fields of [`MatrixPlan`] are updated.
///
///   - `columns` holds the physical width of each allocation and of every loop input or output that refers to it.
///     Emission allocates this many columns.
///   - `live_columns` holds the peak explicit width in each region for the compiler report.
///   - `partitioned` holds the left-hand side scales whose rows are split between two blocks, including their loop
///     aliases. Scale copies use it to pack only the rows of their own block.
///   - `placement` observes the peak and the widest allocation, which bound the columns left for compiler-managed
///     products.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] if the live allocations exceed 512 columns, if their widths increase or differ across
/// iterations, if the rows do not match the cluster or if a loop condition reads an allocation. Operations outside of
/// the entry region and loop bodies with a single caller return the same error.
fn plan_tensor_allocations<Extension: KernelExtension + Into<GpuOperation>>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    uses: &[usize],
    counted_loops: &HashMap<InstructionId, (usize, Range<usize>)>,
    matrix: &mut MatrixPlan,
) -> Result<Option<InstructionId>, Error> {
    let entry = kernel.definition().body().entry_region_ref();
    let grid = kernel.definition().operation().grid();
    let repeated = grid
        .axes()
        .iter()
        .zip(grid.static_extents().unwrap())
        .any(|(axis, extent)| axis.execution() == GridExecution::Sequential && extent > 1);

    // At most 16 allocations of at least 32 columns fit. Keep them in execution order across region boundaries. Each
    // pending entry holds a region, the next instruction to visit and the outermost region that repeats this code.
    let mut live = Vec::new();
    let mut aliases = HashMap::new();
    let mut previous_columns = None;
    let mut regions = HashSet::new();
    let mut pending = vec![(entry, 0, repeated.then_some(entry.id()))];
    while let Some((region, start, sequence)) = pending.pop() {
        regions.insert(region.id());
        for (index, instruction) in region.instructions().iter().enumerate().skip(start) {
            let id = InstructionId::new(region.id(), index);
            let unsupported = |reason: &str| {
                Error::Unsupported { operation: instruction.operation().name(), reason: reason.to_owned() }
                    .at_instruction(id, instruction.provenance())
            };
            let owner = |input, aliases: &HashMap<ValueId, ValueId>| {
                let value = ValueId::new(region.id(), input);
                aliases.get(&value).copied().unwrap_or(value)
            };

            if let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() {
                let condition = region.with_id(instruction.regions()[0])?;
                let body = region.with_id(instruction.regions()[1])?;
                if !live.is_empty() {
                    let columns = live.iter().map(|(value, _)| matrix.columns[value]).sum();
                    matrix.live_columns.insert(body.id(), columns);
                }
                let mut carried = HashSet::new();
                for (position, &input) in instruction.inputs().iter().enumerate() {
                    let allocation = owner(input, &aliases);
                    if !live.iter().any(|&(value, _)| value == allocation) {
                        continue;
                    }
                    if uses[body.id().index()] != 1 {
                        return Err(unsupported("tensor memory carries require a loop body with a single caller"));
                    }

                    carried.insert(condition.input_ids()[position]);
                    aliases.insert(ValueId::new(body.id(), body.input_ids()[position]), allocation);
                    aliases.insert(ValueId::new(region.id(), instruction.outputs()[position]), allocation);
                }

                // The condition shares the same input list but must not access the allocation.
                if !carried.is_empty()
                    && condition
                        .instructions()
                        .iter()
                        .flat_map(Instruction::inputs)
                        .any(|input| carried.contains(input))
                {
                    return Err(unsupported("loop conditions cannot access tensor memory"));
                }

                // Visit the body next and then resume this region after the loop.
                if uses[body.id().index()] == 1 {
                    let iterations =
                        counted_loops.get(&id).map_or(operation.iteration_bound().unwrap(), |(_, range)| range.len());
                    pending.push((region, index + 1, sequence));
                    pending.push((body, 0, sequence.or((iterations > 1).then_some(body.id()))));
                    break;
                }
                continue;
            }

            let Some(operation) = tmem_operation(instruction) else { continue };
            let columns = match operation {
                TmemOperation::Allocate { rows, columns } | TmemOperation::AllocateInput { rows, columns, .. } => {
                    if u32::from(rows) != 128 * target.blocks_per_cluster() {
                        return Err(unsupported("tensor memory rows must equal 128 times the blocks per cluster"));
                    }
                    if matches!(operation, TmemOperation::AllocateInput { .. }) {
                        usize::from(columns / 2).max(32)
                    } else {
                        usize::from(columns)
                    }
                }
                TmemOperation::AllocateScales { rows, blocks, .. } => {
                    tmem::scale_columns(usize::from(rows), usize::from(blocks))
                        .map_err(|error| error.at_instruction(id, instruction.provenance()))?
                }
                TmemOperation::Release => {
                    let allocation = owner(instruction.inputs()[0], &aliases);
                    live.retain(|&(value, _)| value != allocation);
                    continue;
                }
                _ => continue,
            };

            // Widths cannot increase even across releases. Each allocation in the outermost repeated sequence must
            // therefore have the same width to satisfy this constraint across its back edge.
            let result = ValueId::new(region.id(), instruction.outputs()[0]);
            if let Some((previous, previous_sequence)) = previous_columns
                && (columns > previous || sequence.is_some() && sequence == previous_sequence && columns != previous)
            {
                return Err(unsupported(
                    "tensor memory allocation widths must not increase across instructions or iterations",
                ));
            }
            previous_columns = Some((columns, sequence));
            matrix.columns.insert(result, columns);
            live.push((result, id));
            let allocated = live.iter().map(|(value, _)| matrix.columns[value]).sum::<usize>();
            let peak = matrix.live_columns.entry(region.id()).or_default();
            *peak = (*peak).max(allocated);
            matrix.placement.observe(allocated, columns);
            if allocated > 512 {
                return Err(unsupported("live tensor memory allocations exceed 512 columns per CTA"));
            }
        }
    }

    for (id, instruction) in entry.instructions_in_closure() {
        if !regions.contains(&id.region()) && (tmem_operation(instruction).is_some() || matrix.placement.contains(id)) {
            return Err(Error::Unsupported {
                operation: instruction.operation().name(),
                reason: "tensor memory operations require the entry region or a loop body with a single caller"
                    .to_owned(),
            }
            .at_instruction(id, instruction.provenance()));
        }
    }

    // All aliases of a left-hand side scale use the same physical partition, even when copied before the loop.
    for (alias, owner) in &aliases {
        if matrix.partitioned.contains(alias) {
            matrix.partitioned.insert(*owner);
        }
    }

    for (alias, owner) in aliases {
        if matrix.partitioned.contains(&owner) {
            matrix.partitioned.insert(alias);
        }
        matrix.columns.insert(alias, matrix.columns[&owner]);
    }

    Ok(live.first().map(|&(_, id)| id))
}

/// Plans the address slots, shared transports and completion barriers of the explicit tensor memory instructions in one
/// region and checks their order.
///
/// Each allocation gets a 32-bit slot for its address in `storage`. Each product or scale copy gets a 64-bit slot for
/// its completion barrier and an entry in `scratch` for the inputs that it must pack. A right-hand side input with a
/// native cell layout needs no packing. Each loop iteration must drain its own operations.
///
/// An instruction that needs a block barrier is rejected between a product or scale copy and its wait, unless
/// [`overlaps_tensor_memory`] shows that the wait can publish its result. Allocations and tokens can be used only by
/// tensor memory operations, apart from loops that carry an allocation. All violations return [`Error::Unsupported`].
fn plan_tensor_memory<Extension: KernelExtension + Into<GpuOperation>>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    target: &Target,
    matrix: &MatrixPlan,
    scalars: &[bool],
    depths: &[u8],
    storage: &mut Vec<(ValueId, ArrayType)>,
    scratch: &mut Vec<(InstructionId, Vec<ArrayType>)>,
) -> Result<(), Error> {
    // Token of the product or scale copy that has been issued but not yet waited on.
    let mut pending = None;
    let mut validate = |index: usize| {
        let instruction = &region.instructions()[index];
        let id = InstructionId::new(region.id(), index);
        let operation = tmem_operation(instruction);

        // Any intervening barrier would synchronize the block before the pending wait. One adjacent array operation may
        // defer publication until the wait itself.
        if pending.is_some()
            && !matches!(operation, Some(TmemOperation::Commit | TmemOperation::Wait))
            && (matrix.placement.contains(id)
                || !overlaps_tensor_memory(region.instructions(), index)
                    && requires_barrier(instruction, |atom| {
                        let value = ValueId::new(region.id(), atom);
                        if scalars[atom.index()] {
                            return !matches!(
                                instruction.operation(),
                                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reduce(_)))
                            );
                        }

                        depths[atom.index()] != 0
                            || matrix.prefetches.contains(&value)
                            || matrix.direct.contains_key(&value)
                    }))
        {
            return Err(Error::Unsupported {
                operation: instruction.operation().name(),
                reason: "wait for the pending tensor memory operation before synchronizing the block".to_owned(),
            });
        }

        let Some(operation) = operation else {
            if !matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
                && instruction.inputs().iter().any(|input| {
                    let owner = ValueId::new(region.id(), *input);
                    matrix.columns.contains_key(&owner) || pending == Some(owner)
                })
            {
                return Err(Error::Unsupported {
                    operation: instruction.operation().name(),
                    reason: "only tensor memory operations may use their allocations and completion tokens".to_owned(),
                });
            }
            return Ok(());
        };

        match operation {
            TmemOperation::Allocate { .. }
            | TmemOperation::AllocateInput { .. }
            | TmemOperation::AllocateScales { .. } => {
                if let TmemOperation::AllocateScales { rows, blocks, data_type: DataType::F8E4M3FN } = operation {
                    scratch.push((
                        id,
                        vec![ArrayType::new_static(DataType::U8, [usize::from(rows), usize::from(blocks)])],
                    ));
                }
                storage.push((ValueId::new(region.id(), instruction.outputs()[0]), ArrayType::scalar(DataType::U32)));
            }
            TmemOperation::CopyScales => {
                let destination = ValueId::new(region.id(), instruction.inputs()[1]);
                if !matrix.columns.contains_key(&destination) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "scale destination must be a live direct tensor memory allocation".to_owned(),
                    });
                }

                let input_type = array_type(region, instruction.inputs()[0]);
                let transport = tmem::scale_requirements(&input_type, matrix.partitioned.contains(&destination))?;
                scratch.push((id, vec![transport]));
                let result = ValueId::new(region.id(), instruction.outputs()[0]);
                storage.push((result, ArrayType::scalar(DataType::U64)));
                pending = Some(result);
            }
            TmemOperation::Mma { .. }
            | TmemOperation::MmaFromTmem { .. }
            | TmemOperation::MmaBlockScaled { .. }
            | TmemOperation::MmaNvfp4 { .. } => {
                let scaled = matches!(operation, TmemOperation::MmaBlockScaled { .. } | TmemOperation::MmaNvfp4 { .. });
                let destination = ValueId::new(region.id(), instruction.inputs()[if scaled { 4 } else { 2 }]);
                if !matrix.columns.contains_key(&destination) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "matrix destination must be a live direct tensor memory allocation".to_owned(),
                    });
                }

                if scaled {
                    let [left_scale, right_scale] =
                        [2, 3].map(|index| ValueId::new(region.id(), instruction.inputs()[index]));
                    if !matrix.columns.contains_key(&left_scale) || !matrix.columns.contains_key(&right_scale) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "matrix scales must be live direct tensor memory allocations".to_owned(),
                        });
                    }
                    if matrix.partitioned.contains(&right_scale) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "left and right scales in a two-block product require separate tensor memory \
                                     allocations"
                                .to_owned(),
                        });
                    }
                }

                let result = ValueId::new(region.id(), instruction.outputs()[0]);
                if matches!(operation, TmemOperation::MmaFromTmem { .. }) {
                    let left = ValueId::new(region.id(), instruction.inputs()[0]);
                    if !matrix.columns.contains_key(&left) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "matrix left input must be a live tensor memory allocation".to_owned(),
                        });
                    }

                    if !matrix.tiles.contains_key(&id) {
                        let right = array_type(region, instruction.inputs()[1]);
                        let count = right.element_count()?.unwrap() / target.blocks_per_cluster() as usize;
                        scratch.push((id, vec![ArrayType::new_static(right.data_type(), [count])]));
                    }
                } else {
                    let inputs = [0, 1].map(|index| array_type(region, instruction.inputs()[index]));
                    let [left, right] = tmem::requirements(inputs)?;
                    let transports = if matrix.tiles.contains_key(&id) { vec![left] } else { vec![left, right] };
                    scratch.push((id, transports));
                }
                storage.push((result, ArrayType::scalar(DataType::U64)));
                pending = Some(result);
            }
            TmemOperation::Commit => {}
            TmemOperation::Wait => {
                pending = None;
            }
            TmemOperation::Load | TmemOperation::Store | TmemOperation::Release => {
                let allocation = ValueId::new(region.id(), *instruction.inputs().last().unwrap());
                if !matrix.columns.contains_key(&allocation) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "tensor memory access requires a live direct allocation".to_owned(),
                    });
                }
            }
        }

        Ok(())
    };

    for (index, instruction) in region.instructions().iter().enumerate() {
        let id = InstructionId::new(region.id(), index);
        validate(index).map_err(|error| error.at_instruction(id, instruction.provenance()))?;
    }

    Ok(())
}

/// Finds matrix inputs and results in the entry region that can use a complete global window without a shared copy.
///
/// Three kinds of values are recorded in [`MatrixPlan::direct`] with their parameter. Emission then skips their
/// ordinary read or write and gives the parameter's window to the native instruction.
///
///   - An immutable input read by one matrix operation, or carried unchanged through loops that use it only in
///     products. Input packing reads the parameter itself.
///   - The final tensor memory load or product result, if a complete write is its only use. A private release of the
///     same accumulator can come between the two.
///   - Multiplications between that result and the write by immutable factors with one value per row. Their parameters
///     are added to [`MatrixPlan::store_factors`] in evaluation order and applied before each row is written.
///
/// Copies, views and all other consumers keep separate snapshots. With one block per cluster,
/// [`plan_matrix_prefetches`] runs first because a prefetched input needs a shared slot.
fn plan_matrix_parameters<Extension: KernelExtension + Into<GpuOperation>>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    plan: &mut MatrixPlan,
) {
    let entry = kernel.definition().body().entry_region_ref();
    let call = kernel.definition().operation();
    let mut matrix_inputs = HashSet::new();
    let mut loop_inputs = vec![0usize; entry.atoms().len()];
    let uses = atom_use_counts(entry);

    for (index, instruction) in entry.instructions().iter().enumerate() {
        if plan.placement.contains(InstructionId::new(entry.id(), index)) {
            matrix_inputs.extend(instruction.inputs().iter().copied());
        }

        // An invariant input can borrow the original window across several loops when every use is a matrix product.
        // Preserve the snapshot if any loop updates it, returns it to another user or reads it elsewhere.
        if matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_))) {
            let condition = entry.with_id(instruction.regions()[0]).unwrap();
            let body = entry.with_id(instruction.regions()[1]).unwrap();
            for (position, &input) in body.input_ids().iter().enumerate() {
                if body.output_ids()[position] != input
                    || body.output_ids().iter().filter(|&&id| id == input).count() != 1
                    || uses[instruction.outputs()[position].index()] != 0
                    || condition
                        .instructions()
                        .iter()
                        .any(|instruction| instruction.inputs().contains(&condition.input_ids()[position]))
                {
                    continue;
                }

                let mut consumers = body
                    .instructions()
                    .iter()
                    .enumerate()
                    .filter(|(_, instruction)| instruction.inputs().contains(&input))
                    .peekable();
                if consumers.peek().is_some()
                    && consumers.all(|(index, _)| plan.placement.contains(InstructionId::new(body.id(), index)))
                {
                    loop_inputs[instruction.inputs()[position].index()] += 1;
                }
            }
        }

        match tmem_operation(instruction) {
            Some(TmemOperation::Mma { .. } | TmemOperation::MmaBlockScaled { .. } | TmemOperation::MmaNvfp4 { .. }) => {
                matrix_inputs.extend(instruction.inputs()[..2].iter().copied());
            }
            Some(TmemOperation::MmaFromTmem { .. }) => {
                matrix_inputs.insert(instruction.inputs()[1]);
            }
            Some(TmemOperation::Store) => {
                matrix_inputs.insert(instruction.inputs()[0]);
            }
            _ => {}
        }
    }

    if target.blocks_per_cluster() == 1 {
        plan_matrix_prefetches(kernel, &uses, plan);
    }

    let complete = |input, access| {
        let Some(index) = entry.input_ids().iter().position(|id| *id == input) else { return false };
        let parameter = &call.parameters()[index];

        // All admitted vectors divide a tile row. A physical row containing a whole number of tiles keeps every vector
        // aligned, including at non-zero column offsets.
        let shape = parameter.r#type().static_shape().unwrap();
        let tile = parameter.mapping().block_shape();
        parameter.access() == access
            && shape.dimensions()[1].is_multiple_of(tile[1])
            && validate_source_window(parameter, &[], call.grid()).is_ok()
    };

    for instruction in entry.instructions() {
        let KernelOperation::Portable(ArrayIrOperation::ReferenceRead(read)) = instruction.operation() else {
            continue;
        };
        let output = instruction.outputs()[0];
        let id = ValueId::new(entry.id(), output);
        let carried = uses[output.index()] > 0 && loop_inputs[output.index()] == uses[output.index()];
        if (carried || uses[output.index()] == 1 && matrix_inputs.contains(&output))
            && !plan.prefetches.contains(&id)
            && read.transforms().is_empty()
            && complete(instruction.inputs()[0], KernelParameterAccess::ReadOnly)
        {
            plan.direct.insert(id, instruction.inputs()[0]);
        }
    }

    for (index, load) in entry.instructions().iter().enumerate() {
        if tmem_operation(load) != Some(TmemOperation::Load)
            && !plan.placement.contains(InstructionId::new(entry.id(), index))
        {
            continue;
        }

        let mut remaining = &entry.instructions()[index + 1..];

        if let [release, rest @ ..] = remaining
            && tmem_operation(release) == Some(TmemOperation::Release)
            && load.inputs() == release.inputs()
        {
            remaining = rest;
        }

        // Each factor is constant across columns. Read it once per computation thread, which owns one row, and preserve
        // the rounding of each multiply.
        let mut value = load.outputs()[0];
        let mut factors = Vec::new();
        while let [read, multiply, rest @ ..] = remaining
            && let KernelOperation::Portable(ArrayIrOperation::ReferenceRead(access)) = read.operation()
            && access.transforms().is_empty()
            && let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Mul(_))) = multiply.operation()
            && multiply.inputs() == [value, read.outputs()[0]]
            && uses[value.index()] == 1
            && uses[read.outputs()[0].index()] == 1
            && let Some(shape) = array_type(entry, read.outputs()[0]).static_shape()
            && matches!(shape.dimensions(), [_, 1])
            && complete(read.inputs()[0], KernelParameterAccess::ReadOnly)
        {
            value = multiply.outputs()[0];
            factors.push((read.inputs()[0], read.outputs()[0], value));
            remaining = rest;
        }

        if let Some(store) = remaining.first()
            && let KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(write)) = store.operation()
            && value == store.inputs()[1]
            && uses[value.index()] == 1
            && write.transforms().is_empty()
            && complete(store.inputs()[0], KernelParameterAccess::WriteOnly)
        {
            let result = ValueId::new(entry.id(), load.outputs()[0]);
            plan.direct.insert(result, store.inputs()[0]);
            for (parameter, factor, scaled) in factors {
                plan.direct.insert(ValueId::new(entry.id(), factor), parameter);
                plan.direct.insert(ValueId::new(entry.id(), scaled), store.inputs()[0]);
                plan.store_factors.entry(result).or_default().push(parameter);
            }
        }
    }
}

/// Finds pairs of direct reads that can share the publication barrier of the preceding product.
///
/// Both reads must target complete, aligned windows of immutable `F16` or `BF16` parameters. No other instruction can
/// observe an unfinished snapshot because the wait immediately follows both reads and precedes the first use of either
/// result. The reads run as copy groups while the tensor cores compute the first product.
///
/// ```text
/// instructions   issue A ─▶ commit A ─▶ read L ─▶ read R ─▶ wait A ─▶ issue B
/// tensor cores   ├────────────────── product A ──────────────────┤    ├─ product B
/// copy groups                           ├─────── L and R ────────┤
/// ```
///
/// [`MatrixPlan::prefetches`] records both reads, which emission issues as asynchronous copies. If the inputs of both
/// products have the same types, the second product also reuses the packing buffers of the first through
/// [`MatrixPlan::transports`] and its completion barrier through [`MatrixPlan::slots`]. In a longer chain, `slots` lets
/// the inputs of a product replace the snapshots from two products earlier.
fn plan_matrix_prefetches<Extension: KernelExtension + Into<GpuOperation>>(
    kernel: &VerifiedKernel<'_, Extension>,
    uses: &[usize],
    plan: &mut MatrixPlan,
) {
    let entry = kernel.definition().body().entry_region_ref();
    let call = kernel.definition().operation();
    let mut preceding = None;
    for (index, window) in entry.instructions().windows(6).enumerate() {
        let [issue, commit, left, right, wait, accumulate] = window else { unreachable!() };
        if !matches!(tmem_operation(issue), Some(TmemOperation::Mma { .. }))
            || tmem_operation(commit) != Some(TmemOperation::Commit)
            || tmem_operation(wait) != Some(TmemOperation::Wait)
            || tmem_operation(accumulate) != Some(TmemOperation::Mma { accumulate: true })
            || issue.outputs() != commit.inputs()
            || commit.inputs() != wait.inputs()
            || issue.inputs()[2] != accumulate.inputs()[2]
        {
            continue;
        }

        let eligible = [left, right].into_iter().zip(accumulate.inputs()).all(|(read, input)| {
            let KernelOperation::Portable(ArrayIrOperation::ReferenceRead(operation)) = read.operation() else {
                return false;
            };
            let Some(index) = entry.input_ids().iter().position(|id| id == &read.inputs()[0]) else {
                return false;
            };
            let source = &call.parameters()[index];
            read.outputs() == [*input]
                && operation.transforms().is_empty()
                && source.access() == KernelParameterAccess::ReadOnly
                && matches!(source.r#type().data_type(), DataType::F16 | DataType::BF16)
                && validate_copy_source(source, &[], call.grid()).is_ok()
        });
        if !eligible {
            continue;
        }

        let inputs = [0, 1].map(|index| ValueId::new(entry.id(), accumulate.inputs()[index]));
        plan.prefetches.extend(inputs);
        if !issue.inputs()[..2]
            .iter()
            .zip(&inputs)
            .all(|(old, new)| entry.atoms()[old.index()].r#type() == entry.atoms()[new.atom().index()].r#type())
        {
            continue;
        }

        // The wait completes the previous asynchronous reads and invalidates the barrier before the next pack. Each
        // subsequent issue can reinitialize the same barrier at phase zero.
        let current = InstructionId::new(entry.id(), index);
        let next = InstructionId::new(entry.id(), index + window.len() - 1);
        let transport = plan.transports.get(&current).copied().unwrap_or(current);
        plan.transports.insert(next, transport);
        let token = ValueId::new(entry.id(), issue.outputs()[0]);
        let barrier = plan.slots.get(&token).copied().unwrap_or(token);
        plan.slots.insert(ValueId::new(entry.id(), accumulate.outputs()[0]), barrier);

        // During a prefetch the current product still owns its inputs. Only reuse snapshots from two products back in
        // the same chain if their sole consumer has completed its wait.
        if let Some((expected, previous)) = preceding
            && expected == current
        {
            for (input, old) in inputs.into_iter().zip(previous) {
                if plan.prefetches.contains(&old) && uses[old.atom().index()] == 1 {
                    let slot = plan.slots.get(&old).copied().unwrap_or(old);
                    plan.slots.insert(input, slot);
                }
            }
        }

        let previous_inputs = [0, 1].map(|index| ValueId::new(entry.id(), issue.inputs()[index]));

        preceding = Some((next, previous_inputs));
    }
}

/// Identifies the scalars that every thread of a block computes identically, so that they can stay in SSA registers.
///
/// The returned vector has one entry per atom. Uniform values start from rank-0 constants, dimensions converted to
/// scalars, the `induction` input and the final counter of a counted loop. A pipeline also reads its invariant scalars
/// and table entry in every thread. Reductions that [`arrays::warp_extremum_width`] accepts are computed by each warp.
/// Pointwise operations and reshapes of uniform scalars stay uniform.
///
/// Region inputs are always `false` in the result because an input can still require a physical snapshot when forwarded
/// into a different carry.
fn uniform_scalars<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    induction: Option<usize>,
    pipeline: Option<&pipeline::Pipeline>,
    counted_loops: &HashMap<InstructionId, (usize, Range<usize>)>,
    threads: u32,
) -> Vec<bool> {
    let mut scalars = region
        .atoms()
        .iter()
        .map(|atom| matches!(atom.as_constant(), Some(ArrayIrValue::Array(value)) if value.r#type().rank() == 0))
        .collect::<Vec<_>>();
    if let Some(position) = induction {
        scalars[region.input_ids()[position].index()] = true;
    }

    if let Some(pipeline) = pipeline {
        for (&input, &output) in region.input_ids().iter().zip(region.output_ids()) {
            if input == output
                && matches!(
                    region.atoms()[input.index()].r#type().as_ref(),
                    ArrayIrType::Array(array) if array.rank() == 0,
                )
            {
                scalars[input.index()] = true;
            }
        }
        if let Some(entry) = pipeline.table_entry() {
            scalars[entry.index()] = true;
        }
    }

    for (index, instruction) in region.instructions().iter().enumerate() {
        let uniform = match instruction.operation() {
            KernelOperation::Portable(ArrayIrOperation::DimensionToScalar(_)) => true,
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(constant))) => {
                constant.value().r#type().rank() == 0
            }
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reduce(reduction))) => {
                let input = array_type(region, instruction.inputs()[0]);
                arrays::warp_extremum_width(threads, &input, reduction).is_some()
            }
            KernelOperation::Portable(ArrayIrOperation::Array(operation))
                if arrays::is_pointwise(operation) || matches!(operation, ArrayOperation::Reshape(_)) =>
            {
                instruction.inputs().iter().all(|input| scalars[input.index()])
                    && array_type(region, instruction.outputs()[0]).rank() == 0
            }
            KernelOperation::Portable(ArrayIrOperation::While(_)) => {
                if let Some(&(position, _)) = counted_loops.get(&InstructionId::new(region.id(), index)) {
                    scalars[instruction.outputs()[position].index()] = true;
                }
                continue;
            }
            _ => false,
        };

        if uniform {
            scalars[instruction.outputs()[0].index()] = true;
        }
    }

    // An input can still require a physical snapshot when forwarded into a different carry.
    for input in region.input_ids() {
        scalars[input.index()] = false;
    }

    scalars
}

/// Records elementwise sums in a loop body that can overwrite their incoming carry instead of using a new array.
///
/// Each thread can write back the element it just read when that read is the only use of the incoming carry and the sum
/// returns to the same position without another use. Forwarding also counts as a use. Both terms must have the type of
/// the sum, so neither of them is broadcast.
fn plan_accumulators<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    induction: Option<usize>,
    uses: &[usize],
    accumulators: &mut HashMap<ValueId, AtomId>,
) {
    let mut sums = vec![None; region.atoms().len()];
    for instruction in region.instructions() {
        if matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_))))
        {
            sums[instruction.outputs()[0].index()] = Some(instruction.inputs());
        }
    }

    for (position, (&input, &output)) in region.input_ids().iter().zip(region.output_ids()).enumerate() {
        if Some(position) != induction
            && let Some(sum_inputs) = sums[output.index()]
            && uses[input.index()] == 1
            && uses[output.index()] == 1
            && sum_inputs.contains(&input)
            && sum_inputs
                .iter()
                .all(|id| region.atoms()[id.index()].r#type() == region.atoms()[output.index()].r#type())
        {
            accumulators.insert(ValueId::new(region.id(), output), input);
        }
    }
}

/// Fuses a reduction and its reshape into the addition or maximum that immediately follows them.
///
/// A reduction that keeps its dimensions ends in a reshape. Both become deferred expressions when each has one consumer
/// and the consumer has the shape of the reshaped row, so each reduced element is computed once.
///
/// ```text
/// input (0) ──▶ reduce (1) ──▶ reshape (2) ──▶ add or max (0)
/// ```
///
/// The numbers are the resulting entries of `depths`. The input and the final output must be materialized, and the
/// output cannot be an accumulator. The consumer must finish reading the row before a later operation can reuse the
/// input tile.
fn defer_reductions<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    uses: &[usize],
    accumulators: &HashMap<ValueId, AtomId>,
    depths: &mut [u8],
) {
    for window in region.instructions().windows(3) {
        let [reduction, reshape, consumer] = window else { unreachable!() };
        if !matches!(
            reduction.operation(),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reduce(_))),
        ) || !matches!(
            reshape.operation(),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reshape(_))),
        ) || !matches!(
            consumer.operation(),
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_) | ArrayOperation::Max(_))),
        ) {
            continue;
        }

        let reduced = reduction.outputs()[0];
        let row = reshape.outputs()[0];
        let output = consumer.outputs()[0];
        if reshape.inputs() == [reduced]
            && consumer.inputs().contains(&row)
            && uses[reduced.index()] == 1
            && uses[row.index()] == 1
            && depths[reduction.inputs()[0].index()] == 0
            && depths[row.index()] == 1
            && depths[output.index()] == 0
            && !accumulators.contains_key(&ValueId::new(region.id(), output))
            && array_type(region, row).shape() == array_type(region, output).shape()
        {
            depths[reduced.index()] = 1;
            depths[row.index()] = 2;
        }
    }
}

/// Computes the number of deferred operations along each value's longest input path. Zero requires storage.
///
/// A deferred value is an expression that its consumer evaluates one element at a time. The following operations can be
/// deferred.
///
///   | Operation                                | Condition                                               |
///   | ---------------------------------------- | ------------------------------------------------------- |
///   | Tile load                                | Region with read-only accesses and no `tcgen05` product |
///   | Reshape, transpose, broadcast and select | Region with read-only accesses                          |
///   | Pointwise operation                      | Region with read-only accesses and a `tcgen05` product  |
///   | Scalar or warp matrix product            | Next instruction adds it to an array of the same type   |
///
/// Read-only accesses ensure that the inputs do not change before the consumer evaluates the expression. A scalar or
/// warp matrix product can also feed its adjacent addition in a region with writes. It uses immutable arrays and
/// crosses no other operation.
///
/// Single use prevents expressions from growing through repeated uses. A native product, a region output or a consumer
/// that broadcasts in a region with a `tcgen05` product always needs a stored array. A broadcast of an already
/// materialized array can serve several pointwise consumers without repeating the computation that produced its input.
/// A value whose expression would exceed eight operations is stored instead.
///
/// Nothing is deferred in a region with a product when WGMMA is selected, or in a region with neither a product nor a
/// tile load.
fn deferred_depths<Extension: KernelExtension + Into<GpuOperation>>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    options: &Options,
) -> Vec<u8> {
    let mut depth = vec![0; region.atoms().len()];
    let has_dot = region.instructions().iter().any(|instruction| match instruction.operation() {
        KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
            matches!(operation, ArrayOperation::Dot(_) | ArrayOperation::ScaledDot(_))
        }
        KernelOperation::Extension(extension) => extension.clone().into() == GpuOperation::BlockScaledMatmul,
        _ => false,
    });
    if has_dot && options.mma() == Some(Mma::Wgmma) {
        return depth;
    }

    let tmem = has_dot && options.mma() == Some(Mma::Tmem);
    let mut defer_views = tmem
        || region
            .instructions()
            .iter()
            .any(|instruction| matches!(instruction.operation(), KernelOperation::TileLoad(_)));
    if !defer_views && !has_dot {
        return depth;
    }

    // Count the uses that read each element at most once. The maximum value marks a use that needs a stored array.
    let mut uses = vec![0u8; depth.len()];
    for instruction in region.instructions() {
        let output = match instruction.operation() {
            // Native products read physical inputs. They leave unrelated views valid.
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_))) if tmem => None,
            KernelOperation::Extension(extension) => {
                let operation = extension.clone().into();
                defer_views &= matches!(operation, GpuOperation::BlockScaledMatmul | GpuOperation::Quantization(_));

                // The single-pass encoder can consume a pointwise expression without repeating its work.
                if let GpuOperation::Quantization(QuantizationOperation::Nvfp4Quantize { global_scaling, .. }) =
                    operation
                    && quantization::single_pass_nvfp4(&array_type(region, instruction.inputs()[0]), global_scaling)
                {
                    instruction.inputs().first()
                } else {
                    None
                }
            }
            KernelOperation::Portable(ArrayIrOperation::Array(_)) => instruction.outputs().first(),
            KernelOperation::TileLoad(_)
            | KernelOperation::Portable(
                ArrayIrOperation::Dimension(_)
                | ArrayIrOperation::DimensionFromScalar(_)
                | ArrayIrOperation::DimensionToScalar(_)
                | ArrayIrOperation::Compare(_)
                | ArrayIrOperation::ReferenceRead(_),
            ) => None,
            _ => {
                defer_views = false;
                None
            }
        };

        for input in instruction.inputs() {
            // A broadcast could repeat an expensive pointwise expression for every row or column of its consumer.
            let once = output.is_some_and(|&output| {
                !tmem || array_type(region, *input).shape() == array_type(region, output).shape()
            });
            uses[input.index()] = if once { uses[input.index()].saturating_add(1) } else { u8::MAX };
        }
    }

    for output in region.output_ids() {
        uses[output.index()] = u8::MAX;
    }

    for (index, instruction) in region.instructions().iter().enumerate() {
        let [output] = instruction.outputs() else { continue };
        let count = uses[output.index()];
        let broadcast = tmem
            && count > 1
            && count < u8::MAX
            && matches!(
                instruction.operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Broadcast(_)))
            )
            && depth[instruction.inputs()[0].index()] == 0;
        if count != 1 && !broadcast {
            continue;
        }

        match instruction.operation() {
            KernelOperation::TileLoad(_) if defer_views && !tmem => {}
            KernelOperation::Portable(ArrayIrOperation::Array(
                ArrayOperation::Reshape(_)
                | ArrayOperation::Transpose(_)
                | ArrayOperation::Broadcast(_)
                | ArrayOperation::BroadcastLike(_)
                | ArrayOperation::Select(_),
            )) if defer_views => {}
            KernelOperation::Portable(ArrayIrOperation::Array(operation))
                if defer_views && tmem && arrays::is_pointwise(operation) => {}
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_))) if !tmem => {
                // The addition must consume each result element exactly once. Broadcasting to a larger shape
                // could repeat the contraction many times.
                let Some(next) = region.instructions().get(index + 1) else { continue };
                if !matches!(
                    next.operation(),
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_)))
                ) || !next.inputs().contains(output)
                    || !next
                        .inputs()
                        .iter()
                        .all(|input| region.atoms()[input.index()].r#type() == region.atoms()[output.index()].r#type())
                {
                    continue;
                }
            }
            _ => continue,
        }

        let inputs = instruction.inputs().iter().map(|input| depth[input.index()]).max().unwrap_or(0);
        if inputs < 8 {
            depth[output.index()] = inputs + 1;
        }
    }

    depth
}

/// Adds a source work charge and returns the new total, or [`Error::Invalid`] if it exceeds the instruction and literal
/// limit.
fn checked_work(work: usize, additional: usize, maximum: usize) -> Result<usize, Error> {
    work.checked_add(additional).filter(|count| *count <= maximum).ok_or_else(|| Error::Invalid {
        message: "kernel instruction and literal count exceeds the source compilation limit".to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, ArraySliceAxis, AssertOperation, CastOperation, Compare, CompareOperation, ComparisonDirection,
        ConditionOperation, ConstantOperation, Context, Dimension, DimensionBounds, DimensionFromScalarOperation,
        DimensionToScalarOperation, DimensionType, DimensionValue, DimensionVariable, EffectClasses, ExpOperation,
        FillLikeOperation, GuardOperation, Layout, LogicalMesh, MAX_DIMENSION_EXTENT, MeshAxis, MeshAxisType,
        NestedTracingContext, Nvfp4GlobalScaling, Nvfp4ScaleSelection, Placeholder, ProgramBuilder, ProgramError,
        ProvenanceScope, ReduceOperation, ReductionKind, ReferenceAtomicAddUpdate, ReferenceRead, ReferenceWrite,
        ReferenceWriteOperation, Reshape, ReshapeOperation, SelectOperation, Shape, Sharding, TiledLayout,
    };
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        BlockMappingError, Grid, GridAxis, KernelCallOperation, KernelContextExtension, KernelDefinition,
        KernelParameter, MappingExpression, ParameterWindow, TILE_LOAD_OPERATION_NAME, TILE_STORE_OPERATION_NAME,
        TileLoadOperation, TileStoreOperation,
    };
    use ryft_macros::kernel;

    use crate::kernels::gpu::DEFAULT_SHARED_MEMORY_BYTES;
    use crate::kernels::gpu::lowering::tests::{
        dimension_loop, rejection, render_module, scalar_extent_definition, tile_load_definition, tma_definition,
    };
    use crate::kernels::gpu::operations::GpuOperation::Tmem;
    use crate::kernels::gpu::quantization::nvfp4_quantize;
    use crate::kernels::gpu::tests::{copy_definition, product_loops};

    use super::*;

    /// Rejection for an in-bounds tile load whose window cannot be proven valid.
    const IN_BOUNDS_REASON: &str =
        "in-bounds tile loads require start bounds that prove the window lies inside the source view";

    /// Builds explicit allocations so compiler ownership and live column limits are tested independently of MMA.
    fn tmem_definition(grid: Grid, columns: &[u16]) -> KernelDefinition<GpuOperation> {
        let operation = KernelCallOperation::from_windows(
            grid,
            vec![(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray)],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let mut allocations = Vec::new();
            for &columns in columns {
                allocations.push(
                    context
                        .bind(Extension(Tmem(TmemOperation::Allocate { rows: 128, columns })), vec![], &[])?
                        .remove(0),
                );
            }

            for allocation in allocations {
                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &[allocation])?;
            }
            Ok(())
        })
        .unwrap()
    }

    /// Copies the scales and optionally decodes a dimension while the copy is pending. Omitting the release leaves
    /// allocations live in both the entry region and a loop body.
    fn scale_definition(
        data_type: DataType,
        release: bool,
        pending_input: Option<Array>,
    ) -> KernelDefinition<GpuOperation> {
        let scales = ArrayType::new_static(data_type, [128, 1]);
        let parameter = KernelParameter::whole_array(scales, KernelParameterAccess::ReadOnly).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            let context = references[0].context();
            let source = references[0].read()?;
            let scalar =
                pending_input.map(|input| context.lift(ArrayIrValue::Array(input))?.reshape([])).transpose()?;
            let allocate = TmemOperation::AllocateScales { rows: 128, blocks: 1, data_type };
            let destination = context
                .invoke_with_provenance_scope(ProvenanceScope::new("scales"), || {
                    context.bind(Extension(Tmem(allocate)), vec![], &[])
                })?
                .remove(0);

            let token =
                context.bind(Extension(Tmem(TmemOperation::CopyScales)), vec![], &[source, destination.clone()])?;
            context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;

            if let Some(scalar) = scalar {
                let bounds = DimensionBounds::non_negative(Some(2)).unwrap();
                let operation = DimensionFromScalarOperation::new(DimensionType::new("extent", bounds));
                context.bind(ArrayIrOperation::DimensionFromScalar(operation), vec![], &[scalar])?;
            }

            context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
            if release {
                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &[destination])?;
            } else {
                // The body has a lower region ID even though its allocation comes second.
                context.for_loop(0..1, None, vec![references[0].clone()], |index, state| {
                    let body = index.context();
                    let local = body.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0);
                    let copy =
                        body.bind(Extension(Tmem(TmemOperation::CopyScales)), vec![], &[state[0].read()?, local])?;
                    body.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &copy)?;
                    body.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &copy)?;
                    Ok(state)
                })?;
            }
            Ok(())
        })
        .unwrap()
    }

    /// Applies a cast or guard to two copies of one input.
    fn type_check_definition(operation: ArrayIrOperation<Array>) -> KernelDefinition {
        let parameter =
            KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].read()?;
            let outputs = references[0].context().bind(operation, vec![], &[value.clone(), value])?;
            references[0].write(&outputs[0])
        })
        .unwrap()
    }

    /// Builds an atomic update with optional read access to its destination.
    fn atomic_definition(update: Array, mixed: bool) -> KernelDefinition {
        let parameter =
            KernelParameter::whole_array(update.r#type().into_owned(), KernelParameterAccess::ReadWrite).unwrap();
        let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        KernelDefinition::trace(operation, |(references, _)| {
            let input = if mixed {
                references[0].read()?
            } else {
                references[0].context().lift(ArrayIrValue::Array(update))?
            };
            references[0].atomic_add_update(&input)
        })
        .unwrap()
    }

    /// Builds two definitions that contain the in-bounds tile load of [`tile_load_definition`] at the start 3, which
    /// the host never executes. The first runs it over an empty grid, which leaves its read-write output unchanged, and
    /// the second runs it in the untaken branch of a condition whose other branch returns the padding value.
    fn unreachable_tile_load_definitions() -> [KernelDefinition; 2] {
        let source = ArrayType::new_static(DataType::F32, [4]);
        let empty_grid = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(0usize)]).unwrap(),
            vec![
                (source.clone(), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (
                    ArrayType::new_static(DataType::F32, [2]),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::Masked,
                        indices: vec![MappingExpression::GridCoordinate(0)],
                    },
                ),
            ],
            vec![],
        )
        .unwrap();
        let untaken_branch = KernelCallOperation::new(
            Grid::empty(),
            vec![
                KernelParameter::whole_array(source.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(
                    ArrayType::new_static(DataType::F32, [2]),
                    KernelParameterAccess::WriteOnly,
                )
                .unwrap(),
            ],
        )
        .unwrap();
        let load = |builder: &mut ProgramBuilder<ArrayIrValue<Array>, KernelOperation>, source| {
            let start = builder.add_constant(ArrayIrValue::Dimension(DimensionValue::constant(3).unwrap()));
            let other = builder.add_constant(ArrayIrValue::Array(Array::scalar(-1f32).unwrap()));
            let operation = TileLoadOperation::new(vec![2], BoundaryPolicy::InBounds).unwrap();
            builder.add_instruction(operation, vec![], vec![source, start, other], None).unwrap()[0]
        };

        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = empty_grid
            .body_input_types()
            .into_iter()
            .map(|r#type| builder.add_input(r#type))
            .collect::<Vec<_>>();
        let tile = load(&mut builder, inputs[0]);
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], tile], None)
            .unwrap();
        let empty_grid =
            KernelDefinition::new(empty_grid, builder.build(vec![], vec![Placeholder; 3], vec![]).unwrap()).unwrap();

        let mut taken = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let reference = taken.add_input(untaken_branch.parameters()[0].body_type());
        let tile = load(&mut taken, reference);
        let taken = taken
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![tile],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut padding = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        padding.add_input(untaken_branch.parameters()[0].body_type());
        let fill = padding.add_constant(ArrayIrValue::Array(Array::vector(vec![-1f32, -1.0]).unwrap()));
        let padding = padding
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![fill],
                vec![Placeholder],
                vec![Placeholder],
            )
            .unwrap();
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let inputs = untaken_branch
            .body_input_types()
            .into_iter()
            .map(|r#type| builder.add_input(r#type))
            .collect::<Vec<_>>();
        let predicate = builder.add_constant(ArrayIrValue::Array(Array::scalar(false).unwrap()));
        let taken = builder.import_region(taken.entry_region_ref());
        let padding = builder.import_region(padding.entry_region_ref());
        let tile = builder
            .add_instruction(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![taken, padding],
                vec![predicate, inputs[0]],
                None,
            )
            .unwrap()[0];
        builder
            .add_instruction(ReferenceWriteOperation::new(), vec![], vec![inputs[1], tile], None)
            .unwrap();
        let untaken_branch =
            KernelDefinition::new(untaken_branch, builder.build(vec![], vec![Placeholder; 2], vec![]).unwrap())
                .unwrap();
        [empty_grid, untaken_branch]
    }

    #[test]
    fn test_plan_new() {
        let scalar = ArrayType::scalar(DataType::I32);
        let definition = copy_definition(scalar.clone());
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::default();
        let options = Options::default();
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();

        let entry = definition.body().entry_region_ref();
        let snapshot = ValueId::new(entry.id(), entry.instructions()[0].outputs()[0]);
        assert_eq!(plan.buffer_types, [scalar.clone(), scalar.clone()]);
        assert_eq!(plan.buffer_indices, [1]);
        assert!(plan.grid_extents.is_empty());
        assert_eq!(plan.storage, [(snapshot, scalar)]);
        assert_eq!(plan.shared_memory.bytes, 4);

        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule.with_maximum_scratch_bytes(3)),
            Err(Error::SharedMemory { required: 4, maximum: 3 }),
        ));
        assert!(matches!(
            Plan::new(&kernel, &target, &options.with_maximum_instructions(1), &schedule),
            Err(Error::Invalid { message })
                if message == "kernel instruction and literal count exceeds the source compilation limit",
        ));
    }

    #[test]
    fn test_plan_new_rejects_mapping_dimension_assertions() {
        // Bounds alone cannot prove that `i - i` never underflows. Its runtime assertion prevents admission.
        let coordinate = Box::new(MappingExpression::GridCoordinate(0));
        let operation = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::F32, [2]),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![1],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::Sub(coordinate.clone(), coordinate)],
                },
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(operation, |_| Ok(())).unwrap();
        assert_eq!(
            rejection(&definition),
            ("dimension_sub", "checked dimension arithmetic requires ordered failure handling".to_owned()),
        );
    }

    #[test]
    fn test_plan_new_rejects_boundary_assertions() {
        // Coordinate product `c * (1 - c)` on `{0, 1}` is total over its dimension bounds and always evaluates to zero
        // when enumerated, yet its non-affine window start carries a boundary assertion that must be rejected both on
        // its own and when combined with a body assertion.
        for body_assertion in [false, true] {
            let coordinate = MappingExpression::GridCoordinate(0);
            let call = KernelCallOperation::from_windows(
                Grid::new(vec![GridAxis::sequential(2usize)]).unwrap(),
                vec![(
                    ArrayType::new_static(DataType::I32, [2]),
                    KernelParameterAccess::ReadWrite,
                    ParameterWindow::ElementStarts {
                        block_shape: vec![2],
                        boundary: BoundaryPolicy::InBounds,
                        starts: vec![coordinate.clone() * (MappingExpression::Constant(1) - coordinate)],
                    },
                )],
                vec![],
            )
            .unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                if body_assertion {
                    let scalar = context.lift(ArrayIrValue::Array(Array::scalar(1i32)?))?;
                    context.bind(
                        ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(
                            DimensionVariable::new("extent", DimensionBounds::new(0, Some(4))?).into(),
                        )),
                        vec![],
                        &[scalar],
                    )?;
                }
                references[0].write(&references[0].read()?)
            })
            .unwrap();
            let verified = definition.verify().unwrap();
            assert_eq!(verified.call_effect_classes(), EffectClasses::single(EffectClass::OrderedAssertion));
            assert_eq!(definition.body().effects().classes().contains(EffectClass::OrderedAssertion), body_assertion);
            assert!(matches!(
                Plan::new(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default()),
                Err(Error::Unsupported { operation: "kernel_call", reason })
                    if reason == "runtime checks in grid or block mappings require native failure propagation",
            ));
        }
    }

    #[test]
    fn test_plan_new_copy_depth() {
        let definition = tma_definition(1);
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new().with_buffering_depth(NonZeroUsize::new(8).unwrap());
        Plan::new(&kernel, &target, &options, &schedule).unwrap();

        // TMA uses transaction barriers instead of copy groups.
        let deeper = schedule.with_buffering_depth(NonZeroUsize::new(9).unwrap());
        assert!(matches!(Plan::new(&kernel, &target, &options, &deeper), Err(Error::CopyDepth)));
        Plan::new(&kernel, &target, &options.with_tma(true), &deeper).unwrap();
    }

    #[test]
    fn test_plan_new_tma_resources() {
        let definition = tma_definition(1);
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_tma(true);
        let plan = Plan::new(&kernel, &Target::new(12, 1).unwrap(), &options, &KernelSchedule::default()).unwrap();
        assert_eq!(plan.tma_copies.len(), 1);
        assert_eq!(plan.shared_memory.bytes, 264);
        assert_eq!(
            plan.storage,
            [
                (plan.tma_copies[0].destination(), ArrayType::new_static(DataType::F32, [64])),
                (plan.tma_copies[0].token(), ArrayType::scalar(DataType::U64)),
            ],
        );
        assert_eq!(plan.shared_memory.buffers.iter().map(|&(_, alignment)| alignment).collect::<Vec<_>>(), [128, 16]);

        assert!(matches!(
            Plan::new(
                &kernel,
                &Target::new(12, 1).unwrap(),
                &options,
                &KernelSchedule::default().with_maximum_scratch_bytes(263),
            ),
            Err(Error::SharedMemory { required: 264, maximum: 263 }),
        ));
    }

    #[test]
    fn test_plan_new_tmem_resources() {
        let definition = tmem_definition(Grid::empty(), &[256, 256]);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
        assert!(plan.uses_tmem);
        assert_eq!(plan.shared_memory.bytes, 20);
        assert_eq!(
            plan.storage.iter().map(|(_, value)| value.clone()).collect::<Vec<_>>(),
            vec![ArrayType::scalar(DataType::U32), ArrayType::scalar(DataType::U32)],
        );

        let definition = tmem_definition(Grid::empty(), &[512, 32]);
        let kernel = definition.verify().unwrap();
        let result = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default());
        let Err(Error::Instruction { location, source }) = result else {
            panic!("expected a diagnostic on the second tensor memory allocation");
        };
        assert_eq!(location.instruction(), InstructionId::new(definition.body().entry_region_ref().id(), 1));
        assert!(matches!(
            *source,
            Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason }
                if reason == "live tensor memory allocations exceed 512 columns per CTA",
        ));
    }

    #[test]
    fn test_plan_new_tmem_allocation_order() {
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let repeated = Grid::new(vec![GridAxis::sequential(2usize)]).unwrap();
        let plan = |grid, columns| {
            let definition = tmem_definition(grid, columns);
            let kernel = definition.verify().unwrap();
            Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).map_err(Error::into_cause)
        };
        let reason = "tensor memory allocation widths must not increase across instructions or iterations";

        plan(Grid::empty(), &[64, 32]).unwrap();
        assert!(matches!(
            plan(Grid::empty(), &[32, 64]),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason: actual }) if actual == reason,
        ));

        // Even a decreasing pair is invalid across a backedge, where the first allocation follows the second.
        plan(repeated.clone(), &[32, 32]).unwrap();
        assert!(matches!(
            plan(repeated, &[64, 32]),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason: actual }) if actual == reason,
        ));
    }

    #[test]
    fn test_plan_new_tmem_loop_allocations() {
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let plan = |outer, iterations| {
            let parameter =
                KernelParameter::whole_array(ArrayType::scalar(DataType::F32), KernelParameterAccess::ReadOnly)
                    .unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
            let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                let context = references[0].context();
                let allocate = TmemOperation::Allocate { rows: 128, columns: outer };
                let allocation = context.bind(Extension(Tmem(allocate)), vec![], &[])?;
                context.while_loop(
                    4,
                    None,
                    vec![context.scalar::<i64>(0)?],
                    |condition, state| state[0].less_than(&condition.scalar::<i64>(iterations)?),
                    |body, state| {
                        for columns in [64, 32] {
                            let allocate = TmemOperation::Allocate { rows: 128, columns };
                            let local = body.bind(Extension(Tmem(allocate)), vec![], &[])?;
                            body.bind(Extension(Tmem(TmemOperation::Release)), vec![], &local)?;
                        }
                        Ok(vec![state[0].add(&body.scalar::<i64>(1)?)?])
                    },
                )?;
                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &allocation)?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).map_err(Error::into_cause)
        };

        // The predicate proves one iteration despite the bound of four. A second would increase the width again.
        plan(128, 1).unwrap();
        assert!(matches!(
            plan(128, 2),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason })
                if reason == "tensor memory allocation widths must not increase across instructions or iterations",
        ));

        // Live outer allocations count against the budget even when the body does not reference them.
        assert!(matches!(
            plan(512, 1),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason })
                if reason == "live tensor memory allocations exceed 512 columns per CTA",
        ));
    }

    #[test]
    fn test_plan_new_tmem_target() {
        let definition = tmem_definition(Grid::empty(), &[32]);
        let kernel = definition.verify().unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();

        let target = Target::new(12, 1).unwrap().with_threads_per_block(128).unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                if reason == "`tcgen05` requires compute capability 10.0, 10.1, or 11.0 in the pinned compiler",
        ));

        let target = Target::new(10, 0).unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                if reason == "`tcgen05` requires 128 threads per block or 192 threads in a single-block cluster",
        ));
    }

    #[test]
    fn test_plan_new_tmem_cluster_membership() {
        let definition = tmem_definition(Grid::empty(), &[32]);
        let kernel = definition.verify().unwrap();
        let target =
            Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap().with_blocks_per_cluster(2).unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason })
                if reason == "tensor memory rows must equal 128 times the blocks per cluster",
        ));
    }

    #[test]
    fn test_plan_new_tmem_reference_access() {
        let array = ArrayType::new_static(DataType::F32, [128, 32]);
        let parameter = KernelParameter::whole_array(array, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();

        // Matching shape and element type do not authorize tensor memory access to a parameter.
        let definition = KernelDefinition::<GpuOperation>::trace(call.clone(), |(references, _)| {
            let result = references[0].context().bind(Extension(Tmem(TmemOperation::Load)), vec![], &references)?;
            references[0].write(&result[0])
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.load", reason })
                if reason == "tensor memory access requires a live direct allocation",
        ));

        // The predicate receives the same loop state as the body but cannot access its tensor memory.
        let definition = KernelDefinition::<GpuOperation>::trace(call.clone(), |(references, _)| {
            let context = references[0].context();
            let allocate = TmemOperation::Allocate { rows: 128, columns: 32 };
            let allocation = context.bind(Extension(Tmem(allocate)), vec![], &[])?;
            context.bind(
                Extension(Tmem(TmemOperation::Store)),
                vec![],
                &[references[0].read()?, allocation[0].clone()],
            )?;
            let result = context.while_loop(
                2,
                None,
                allocation,
                |condition, state| {
                    state[0].read()?;
                    condition.lift(ArrayIrValue::Array(Array::scalar(false)?))
                },
                |_, state| Ok(state),
            )?;
            context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &result)?;
            Ok(())
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "while", reason })
                if reason == "loop conditions cannot access tensor memory",
        ));

        // An ordinary write cannot target a tensor memory accumulator, even through a loop carry.
        let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
            let context = references[0].context();
            let allocate = TmemOperation::Allocate { rows: 128, columns: 32 };
            let destination = context.bind(Extension(Tmem(allocate)), vec![], &[])?;
            let inputs = vec![destination[0].clone(), references[0].clone()];
            let state = context.for_loop(0..2, None, inputs, |_, state| {
                state[0].write(&state[1].read()?)?;
                Ok(state)
            })?;
            context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &state[..1])?;
            Ok(())
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "reference_write", reason })
                if reason == "only tensor memory operations may use their allocations and completion tokens",
        ));
    }

    #[test]
    fn test_plan_new_tmem_scaled_placement() {
        /// A verified product with an invalid physical placement or lifetime.
        enum Placement {
            GlobalDestination,
            GlobalScales,
            CopyToGlobal,
            AliasedScales,
            Unreleased,
        }

        let plan = |placement| {
            let data_type = DataType::F8E8M0FNU;
            let parameters = [
                (ArrayType::new_static(DataType::F8E4M3FN, [256, 32]), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(DataType::F8E4M3FN, [32, 256]), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(data_type, [256, 1]), KernelParameterAccess::ReadWrite),
                (ArrayType::new_static(DataType::F32, [256, 256]), KernelParameterAccess::ReadWrite),
            ];
            let call = KernelCallOperation::new(
                Grid::empty(),
                parameters
                    .into_iter()
                    .map(|(r#type, access)| KernelParameter::whole_array(r#type, access).unwrap())
                    .collect(),
            )
            .unwrap();
            let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                let context = references[0].context();
                let allocate = TmemOperation::Allocate { rows: 256, columns: 256 };
                let destination = if matches!(placement, Placement::GlobalDestination) {
                    references[3].clone()
                } else {
                    context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0)
                };

                // The right scale may alias the left in the logical program. In a two-block product only the left
                // scales are partitioned, so physical placement requires separate allocations.
                let copy_scales = |to_global| -> Result<_, ProgramError> {
                    let allocate = TmemOperation::AllocateScales { rows: 256, blocks: 1, data_type };
                    let scales = if to_global {
                        references[2].clone()
                    } else {
                        context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0)
                    };
                    let inputs = [references[2].read()?, scales.clone()];
                    let token = context.bind(Extension(Tmem(TmemOperation::CopyScales)), vec![], &inputs)?;
                    context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
                    context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
                    Ok(scales)
                };
                let left = copy_scales(false)?;
                let right = match placement {
                    Placement::GlobalDestination | Placement::Unreleased => copy_scales(false)?,
                    Placement::GlobalScales => references[2].clone(),
                    Placement::CopyToGlobal => copy_scales(true)?,
                    Placement::AliasedScales => left.clone(),
                };

                let inputs = [references[0].read()?, references[1].read()?, left, right, destination];
                let operation = TmemOperation::MmaBlockScaled { accumulate: false };
                let token = context.bind(Extension(Tmem(operation)), vec![], &inputs)?;
                context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
                context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target =
                Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap().with_blocks_per_cluster(2).unwrap();
            Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).map_err(Error::into_cause)
        };

        assert!(matches!(
            plan(Placement::GlobalDestination),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma_block_scaled", reason })
                if reason == "matrix destination must be a live direct tensor memory allocation",
        ));
        assert!(matches!(
            plan(Placement::GlobalScales),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma_block_scaled", reason })
                if reason == "matrix scales must be live direct tensor memory allocations",
        ));
        assert!(matches!(
            plan(Placement::CopyToGlobal),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.copy_scales", reason })
                if reason == "scale destination must be a live direct tensor memory allocation",
        ));
        assert!(matches!(
            plan(Placement::AliasedScales),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma_block_scaled", reason })
                if reason == "left and right scales in a two-block product require separate tensor memory allocations",
        ));

        // Three allocations remain live. Always report the accumulator, which precedes both scale allocations.
        assert!(matches!(
            plan(Placement::Unreleased),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason })
                if reason == "every tensor memory allocation must be explicitly released before kernel exit",
        ));
    }

    #[test]
    fn test_plan_new_tmem_scale_copy() {
        let definition = scale_definition(DataType::F8E8M0FNU, true, None);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
        assert!(plan.uses_tmem);
        assert_eq!(plan.shared_memory.bytes, 664);
        assert_eq!(
            plan.instruction_scratch.iter().map(|(_, types)| types.clone()).collect::<Vec<_>>(),
            vec![vec![ArrayType::new_static(DataType::U8, [512])]],
        );
    }

    #[test]
    fn test_plan_new_tmem_signed_scale_storage() {
        let definition = scale_definition(DataType::F8E4M3FN, true, None);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();

        let signs = ArrayType::new_static(DataType::U8, [128, 1]);
        let transport = ArrayType::new_static(DataType::U8, [512]);
        assert_eq!(plan.shared_memory.bytes, 920);
        assert_eq!(
            plan.shared_memory.buffers.iter().map(|&(_, alignment)| alignment).collect::<Vec<_>>(),
            [16, 16, 16, 256, 256],
        );
        assert_eq!(
            plan.instruction_scratch.iter().map(|(_, types)| types.clone()).collect::<Vec<_>>(),
            vec![vec![signs], vec![transport]],
        );

        assert!(matches!(
            Plan::new(
                &kernel,
                &target,
                &Options::default(),
                &KernelSchedule::default().with_maximum_scratch_bytes(919),
            ),
            Err(Error::SharedMemory { required: 920, maximum: 919 }),
        ));
    }

    #[test]
    fn test_plan_new_tmem_pending_scalar_read() {
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();

        // A scalar literal stays in a register. Reading a reshaped vector would require a block barrier between the
        // commit and wait.
        let uniform = scale_definition(DataType::F8E8M0FNU, true, Some(Array::scalar(1i32).unwrap()));
        Plan::new(&uniform.verify().unwrap(), &target, &options, &schedule).unwrap();

        let shared = scale_definition(DataType::F8E8M0FNU, true, Some(Array::vector(vec![1i32]).unwrap()));
        let result = Plan::new(&shared.verify().unwrap(), &target, &options, &schedule);
        let Err(Error::Instruction { location, source }) = result else {
            panic!("expected a rejection at the shared scalar conversion");
        };
        assert_eq!(location.instruction(), InstructionId::new(shared.body().entry_region_ref().id(), 5));
        assert!(matches!(
            *source,
            Error::Unsupported { operation: "dimension_from_scalar", reason }
                if reason == "wait for the pending tensor memory operation before synchronizing the block",
        ));
    }

    #[test]
    fn test_plan_new_tmem_requires_release() {
        let definition = scale_definition(DataType::F8E8M0FNU, false, None);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let result = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default());
        let Err(Error::Instruction { location, source }) = result else {
            panic!("expected an error at the unreleased scale allocation");
        };
        let entry = definition.body().entry_region_ref();
        assert_eq!(location.instruction(), InstructionId::new(entry.id(), 1));
        assert_eq!(location.provenance(), entry.instructions()[1].provenance());
        assert_eq!(location.provenance().as_scope().unwrap().0.name(), "scales");
        assert!(matches!(
            *source,
            Error::Unsupported { operation: "mosaic_gpu.tmem.allocate_scales", reason }
                if reason == "every tensor memory allocation must be explicitly released before kernel exit",
        ));
    }

    #[test]
    fn test_plan_new_sequential_and_empty_grids() {
        let grid = Grid::new(vec![
            GridAxis::new(Dimension::Static(2), GridExecution::Sequential),
            GridAxis::new(Dimension::Static(0), GridExecution::Parallel),
        ])
        .unwrap();
        let definition: KernelDefinition =
            KernelDefinition::trace(KernelCallOperation::new(grid, vec![]).unwrap(), |_| Ok(())).unwrap();
        let kernel = definition.verify().unwrap();
        let plan =
            Plan::new(&kernel, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default()).unwrap();
        assert_eq!(plan.grid_extents, [2, 0]);
        assert_eq!(plan.parallel_count(), 0);
        assert_eq!(plan.shared_memory.bytes, 0);
    }

    #[test]
    fn test_plan_new_cluster_grid_limit() {
        let count = (i32::MAX as usize).div_ceil(2);
        let grid = Grid::new(vec![GridAxis::parallel(count)]).unwrap();
        let call = KernelCallOperation::new(grid, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        assert_eq!(Plan::new(&kernel, &target, &options, &schedule).unwrap().parallel_count(), count);

        let clustered = target.with_blocks_per_cluster(2).unwrap();
        assert!(matches!(
            Plan::new(&kernel, &clustered, &options, &schedule),
            Err(Error::Invalid { message }) if message == "flattened grid exceeds the native launch dimension range",
        ));
    }

    #[test]
    fn test_plan_new_counts_each_literal_element() {
        let parameter =
            KernelParameter::whole_array(ArrayType::new_static(DataType::I32, [4]), KernelParameterAccess::ReadWrite)
                .unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::default();
        let reason = "kernel instruction and literal count exceeds the source compilation limit";
        let constant = Array::vector(vec![1i32, 2, 3, 4]).unwrap();

        // A captured literal with four elements plus a single write uses five units.
        let captured: KernelDefinition = KernelDefinition::trace(call.clone(), |(references, _)| {
            let value = references[0].context().lift(ArrayIrValue::Array(constant.clone()))?;
            references[0].write(&value)
        })
        .unwrap();
        let kernel = captured.verify().unwrap();
        Plan::new(&kernel, &target, &Options::default().with_maximum_instructions(5), &schedule).unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &Options::default().with_maximum_instructions(4), &schedule),
            Err(Error::Invalid { message }) if message == reason,
        ));

        // Three operations embed six literal elements. The final store costs one more unit.
        let explicit: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let dimension = DimensionOperation::Constant(ConstantOperation::new(DimensionValue::constant(0)?));
            let start = context.bind(ArrayIrOperation::Dimension(dimension), vec![], &[])?.remove(0);
            let constant = ArrayOperation::Constant(ConstantOperation::new(constant));
            let input = context.bind(ArrayIrOperation::Array(constant), vec![], &[])?.remove(0);
            let fill = ArrayOperation::FillLike(FillLikeOperation::new(Array::scalar(7i32)?)?);
            let value = context.bind(ArrayIrOperation::Array(fill), vec![], &[input])?.remove(0);
            let store = TileStoreOperation::new(vec![4], BoundaryPolicy::InBounds).unwrap();
            context.bind(store, vec![], &[references[0].clone(), start, value])?;
            Ok(())
        })
        .unwrap();
        let kernel = explicit.verify().unwrap();
        Plan::new(&kernel, &target, &Options::default().with_maximum_instructions(10), &schedule).unwrap();
        let options = Options::default().with_maximum_instructions(9);
        let Err(Error::Instruction { location, source }) = Plan::new(&kernel, &target, &options, &schedule) else {
            panic!("expected the fill literal to exceed the source compilation limit");
        };
        assert_eq!(location.instruction(), InstructionId::new(explicit.body().entry_region_ref().id(), 2));
        assert!(matches!(*source, Error::Invalid { message } if message == reason));
    }

    #[test]
    fn test_plan_loop_resources_shared_transport() {
        let definition = product_loops::<128>();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::new()).unwrap();
        let resources = plan.loop_resources(&kernel, &target);

        assert_eq!(plan.matrix.transports.len(), 1);
        let (&user, &owner) = plan.matrix.transports.iter().next().unwrap();
        assert_ne!(owner.region(), user.region());
        assert_eq!(resources[owner.region().index()].shared_bytes, 4096);
        assert_eq!(resources[user.region().index()].shared_bytes, 4096);
    }

    #[test]
    fn test_plan_drains_copy_groups() {
        let grid = Grid::new(vec![GridAxis::sequential(2)]).unwrap();
        let call = KernelCallOperation::from_windows(
            grid,
            vec![(
                ArrayType::scalar(DataType::I32),
                KernelParameterAccess::ReadOnly,
                ParameterWindow::BlockIndices {
                    block_shape: vec![],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![],
                },
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, coordinates)| {
            let context = references[0].context();
            let bounds = DimensionBounds::non_negative(Some(2)).unwrap();
            let scalar = references[0].read()?;
            context.bind(
                ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(DimensionType::new(
                    "shared", bounds,
                ))),
                vec![],
                &[scalar],
            )?;

            let uniform =
                context.bind(ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation), vec![], &coordinates)?;
            context.bind(
                ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(DimensionType::new(
                    "uniform", bounds,
                ))),
                vec![],
                &uniform,
            )?;
            Ok(())
        })
        .unwrap();

        let target = Target::new(9, 0).unwrap().with_blocks_per_cluster(2).unwrap();
        let verified = definition.verify().unwrap();
        let plan = Plan::new(&verified, &target, &Options::default(), &KernelSchedule::default()).unwrap();
        let drains = definition
            .body()
            .entry_region_ref()
            .instructions_in_closure()
            .map(|(id, instruction)| plan.drains_copy_groups(&target, id, instruction))
            .collect::<Vec<_>>();

        // The reference read publishes its result and the checked conversion consumes that shared slot. The coordinate
        // and its scalar representation stay in registers.
        assert_eq!(drains, [true, true, false, false]);
        assert_eq!(plan.shared_memory.bytes, 4);
    }

    #[test]
    fn test_shared_memory_new() {
        // Place the first barrier in the gap before the second tile when grouping the tiles would exceed the budget.
        let tile = (ArrayType::new_static(DataType::F32, [4]), 128);
        let barrier = (ArrayType::scalar(DataType::U64), 16);
        let buffers = vec![tile.clone(), barrier.clone(), tile, barrier];
        let layout = SharedMemory::new(buffers, 152).unwrap();
        assert_eq!(layout.bytes, 152);
        assert_eq!(layout.offsets, [0, 16, 128, 144]);
        assert!(matches!(
            SharedMemory::new(layout.buffers, 151),
            Err(Error::SharedMemory { required: 152, maximum: 151 }),
        ));
    }

    #[test]
    fn test_shared_memory_new_rejects_invalid_alignment() {
        let buffers = vec![(ArrayType::scalar(DataType::F32), 32)];
        assert!(matches!(
            SharedMemory::new(buffers, DEFAULT_SHARED_MEMORY_BYTES),
            Err(Error::Invalid { message }) if message == "shared memory alignment must be 16, 128, 256, or 1024 bytes",
        ));
    }

    #[test]
    fn test_shared_memory_with_reuse() {
        // A small parent holds a tile across a nested loop. A later top-level loop can reuse both allocations.
        let ring = (ArrayType::new_static(DataType::F32, [8192]), 16);
        let tile = (ArrayType::new_static(DataType::F32, [4]), 16);
        let regions = [
            RegionStorage { buffers: 0..1, children: vec![] },
            RegionStorage { buffers: 1..2, children: vec![RegionId::new(0)] },
            RegionStorage { buffers: 2..3, children: vec![] },
            RegionStorage { buffers: 0..0, children: vec![RegionId::new(1), RegionId::new(2)] },
        ];
        let layout = SharedMemory::with_reuse(vec![ring.clone(), tile, ring], 48 * 1024, &regions).unwrap();
        assert_eq!(layout.bytes, 32_784);
        assert_eq!(layout.offsets, [16, 0, 0]);
    }

    #[test]
    fn test_validate_array() {
        let matrix = ArrayType::new_static(DataType::F32, [2, 3]);
        assert_eq!(validate_array(&matrix).unwrap(), 6);

        let variable = DimensionVariable::new("n", DimensionBounds::non_negative(None).unwrap());
        let dynamic = ArrayType::new(DataType::F32, Shape::new(vec![Dimension::Dynamic(variable)]));
        assert!(matches!(
            validate_array(&dynamic),
            Err(Error::Unsupported { operation: "array", reason }) if reason == "requires static array shapes",
        ));

        let host = matrix.clone().with_memory(Memory::Host { pinned: false });
        assert!(matches!(
            validate_array(&host),
            Err(Error::Unsupported { operation: "array", reason }) if reason == "requires device-resident arrays",
        ));
        let mesh = LogicalMesh::new(vec![MeshAxis::new("x", 2, MeshAxisType::Explicit).unwrap()]).unwrap();
        let replicated = matrix.clone().with_sharding(Sharding::replicated(mesh, 2)).unwrap();
        assert!(matches!(
            validate_array(&replicated),
            Err(Error::Unsupported { operation: "array", reason })
                if reason == "requires unsharded kernel-local array types",
        ));
        let column_major = matrix.with_layout(Layout::Tiled(TiledLayout::new(vec![0, 1], vec![])));
        assert!(matches!(
            validate_array(&column_major),
            Err(Error::Unsupported { operation: "array", reason })
                if reason == "requires untiled dense row-major arrays",
        ));
        assert!(matches!(
            validate_array(&ArrayType::scalar(DataType::I16)),
            Err(Error::Unsupported { operation: "array", reason }) if reason == "unsupported array element type `i16`",
        ));

        assert!(matches!(
            validate_array(&ArrayType::new_static(DataType::F32, [i32::MAX as usize + 1, 0])),
            Err(Error::Invalid { message }) if message == "array extent exceeds the native signed index range",
        ));
        assert!(matches!(
            validate_array(&ArrayType::new_static(DataType::F32, [i32::MAX as usize, i32::MAX as usize])),
            Err(Error::Invalid { message }) if message == "array storage exceeds native index limits",
        ));
        assert_eq!(validate_array(&ArrayType::new_static(DataType::F32, [i32::MAX as usize, 2])).unwrap(), 4294967294);
    }

    #[test]
    fn test_bounded_e4m3() {
        /// Sets the upper clamp bound to 448 or 480 to control whether conversion to `F8E4M3FN` can overflow.
        #[kernel(crate = "ryft_kernels")]
        fn convert<const OVERFLOW: usize>(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[output(data_type = F8E4M3FN, shape = [4])] output: &mut Array,
        ) {
            let values = input.load().maximum(-448.0);
            #[specialize]
            let result = if OVERFLOW == 0 { values.minimum(448.0) } else { values.minimum(480.0) };
            output.store(result as f8e4m3fn);
        }

        let input = ArrayType::new_static(DataType::F32, [4]);
        let bounded = convert::definition::<0>(&input).unwrap();
        let overflowing = convert::definition::<1>(&input).unwrap();
        let target = Target::new(10, 0).unwrap();
        let plan = |definition: &KernelDefinition| {
            let kernel = definition.verify().unwrap();
            Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::new()).map_err(Error::into_cause)
        };
        plan(&bounded).unwrap();
        let expected =
            "conversion to `F8E4M3FN` requires a tensor memory target and an `F32` input clamped to [-448, 448]";
        assert_eq!(rejection(&bounded), ("convert_element_type", expected.to_owned()));
        assert!(matches!(
            plan(&overflowing),
            Err(Error::Unsupported { operation: "convert_element_type", reason }) if reason == expected,
        ));
    }

    #[test]
    fn test_validate_instruction_rejects_dynamic_index_on_empty_axis() {
        /// Attempts to read element zero of an empty input through a dynamic index.
        #[kernel(crate = "ryft_kernels")]
        fn read(
            #[input(data_type = I32, rank = 1)] input: &Array,
            #[output(data_type = I32, shape = [])] output: &mut Array,
        ) {
            output.store(input.dynamic_index(0, 0i32).load());
        }

        /// Queries the mask without reading storage after slicing the second axis down to zero elements.
        #[kernel(crate = "ryft_kernels")]
        fn mask(
            #[input(data_type = I32, rank = 2)] input: &Array,
            #[output(data_type = Boolean, shape = [])] output: &mut Array,
        ) {
            output.store(input.slice([.., 1..1]).index(0, 0).dynamic_index(0, 0i32).window_mask());
        }

        let empty = read::definition(&ArrayType::new_static(DataType::I32, [0])).unwrap();
        let sliced = mask::definition(&ArrayType::new_static(DataType::I32, [2, 3])).unwrap();
        let reason = "cannot dynamically index an empty reference axis";
        assert_eq!(rejection(&empty), ("reference_read", reason.to_owned()));
        assert_eq!(rejection(&sliced), ("window_mask", reason.to_owned()));
    }

    #[test]
    fn test_validate_instruction_rejects_guards() {
        let r#type = ArrayType::scalar(DataType::F32);
        let array = ArrayIrType::Array(r#type.clone());
        for guard in [
            ArrayIrOperation::Guard(GuardOperation::new("kernel", vec![array; 2])),
            ArrayIrOperation::Array(ArrayOperation::Guard(GuardOperation::new("kernel", vec![r#type; 2]))),
        ] {
            let definition = type_check_definition(guard);
            assert_eq!(
                rejection(&definition),
                ("guard", "runtime type checks require native failure propagation".to_owned()),
            );
        }
    }

    #[test]
    fn test_validate_instruction_rejects_casts() {
        let r#type = ArrayType::scalar(DataType::F32);
        let array = ArrayIrType::Array(r#type.clone());
        for cast in [
            ArrayIrOperation::Cast(CastOperation::checked(array.clone(), vec![array; 2]).unwrap()),
            ArrayIrOperation::Array(ArrayOperation::Cast(
                CastOperation::unchecked(r#type.clone(), vec![r#type; 2]).unwrap(),
            )),
        ] {
            let definition = type_check_definition(cast);
            assert_eq!(
                rejection(&definition),
                ("cast", "casts are not supported by the baseline scalar lowering".to_owned()),
            );
        }
    }

    #[test]
    fn test_validate_instruction_rejects_assertions() {
        for assertion in [
            ArrayIrOperation::Assert(AssertOperation::new("check")),
            ArrayIrOperation::Array(ArrayOperation::Assert(AssertOperation::new("check"))),
        ] {
            let operation = KernelCallOperation::new(
                Grid::empty(),
                vec![
                    KernelParameter::whole_array(ArrayType::scalar(DataType::Boolean), KernelParameterAccess::ReadOnly)
                        .unwrap(),
                ],
            )
            .unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
                let predicate = references[0].read()?;
                predicate.context().bind(assertion, vec![], std::slice::from_ref(&predicate))?;
                Ok(())
            })
            .unwrap();
            assert_eq!(
                rejection(&definition),
                ("assert", "runtime assertions require native failure propagation".to_owned()),
            );
        }
    }

    #[test]
    fn test_validate_instruction_rejects_reference_add_update_types() {
        // Implicit promotion cannot change the reference element type. A matching type must still support addition.
        for (data_type, reason) in [
            (DataType::F32, "updates require the element type of their reference"),
            (DataType::U8, "packed data and scales support only bit-preserving array operations"),
        ] {
            let parameter =
                KernelParameter::whole_array(ArrayType::new_static(data_type, [2]), KernelParameterAccess::ReadWrite)
                    .unwrap();
            let operation = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(operation, |(references, _)| {
                let context = references[0].context();
                let update = context.lift(ArrayIrValue::Array(Array::vector(vec![1u8, 2])?))?;
                context.accumulate(&references[0], &update, BoundaryPolicy::InBounds)
            })
            .unwrap();
            assert_eq!(rejection(&definition), ("reference_add_update", reason.to_owned()));
        }
    }

    #[test]
    fn test_validate_instruction_reference_atomic_add_update() {
        for update in [Array::scalar(1f64).unwrap(), Array::scalar(1i32).unwrap(), Array::vector(vec![1f32]).unwrap()] {
            assert_eq!(
                rejection(&atomic_definition(update, false)),
                (
                    "reference_atomic_add_update",
                    "atomic addition requires an in-bounds `f32` scalar and an `f32` scalar update".to_owned(),
                ),
            );
        }
    }

    #[test]
    fn test_validate_instruction_reference_atomic_add_update_rejects_masked_boundary() {
        let call = KernelCallOperation::from_windows(
            Grid::empty(),
            vec![(
                ArrayType::scalar(DataType::F32),
                KernelParameterAccess::ReadWrite,
                ParameterWindow::BlockIndices {
                    block_shape: vec![],
                    boundary: BoundaryPolicy::Masked,
                    indices: vec![],
                },
            )],
            vec![],
        )
        .unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let update = references[0].context().lift(ArrayIrValue::Array(Array::scalar(1f32)?))?;
            references[0].atomic_add_update(&update)
        })
        .unwrap();
        assert_eq!(
            rejection(&definition),
            (
                "reference_atomic_add_update",
                "atomic addition requires an in-bounds `f32` scalar and an `f32` scalar update".to_owned(),
            ),
        );
    }

    #[test]
    fn test_validate_instruction_reference_atomic_add_update_rejects_mixed_accesses() {
        // One grid point makes the mixed accesses legal to the verifier. The compiler still rejects them.
        assert_eq!(
            rejection(&atomic_definition(Array::scalar(1f32).unwrap(), true)),
            (
                "reference_atomic_add_update",
                "atomic addition requires a read-write parameter with only atomic accesses".to_owned(),
            ),
        );
    }

    #[test]
    fn test_validate_instruction_reference_atomic_add_update_rejects_transformed_destinations() {
        /// Uses an indexed element of a global parameter as the destination of an atomic addition.
        #[kernel(crate = "ryft_kernels")]
        fn indexed(#[inout(data_type = F32, rank = 1)] total: &mut Array) {
            total.index(0, 0).atomic_accumulate(1.0f32);
        }

        /// Issues the atomic addition inside a conditional region.
        #[kernel(crate = "ryft_kernels")]
        fn nested(
            #[input(data_type = Boolean, rank = 0)] active: &Array,
            #[inout(data_type = F32, rank = 0)] total: &mut Array,
        ) {
            if active.load() {
                total.atomic_accumulate(1.0f32);
            }
        }

        let invalid_destination = (
            "reference_atomic_add_update",
            "atomic addition requires an untransformed kernel parameter in the entry region".to_owned(),
        );
        assert_eq!(
            rejection(&indexed::definition(&ArrayType::new_static(DataType::F32, [1])).unwrap()),
            invalid_destination,
        );
        let definition =
            nested::definition(&ArrayType::scalar(DataType::Boolean), &ArrayType::scalar(DataType::F32)).unwrap();

        // Report the atomic update in the true branch, including its nested region.
        let verified = definition.verify().unwrap();
        let entry = definition.body().entry_region_ref();
        let (id, _) = entry
            .instructions_in_closure()
            .find(|(_, instruction)| {
                matches!(
                    instruction.operation(),
                    KernelOperation::Portable(ArrayIrOperation::ReferenceAtomicAddUpdate(_)),
                )
            })
            .unwrap();
        assert_ne!(id.region(), entry.id());
        let result = Plan::new(&verified, &Target::new(9, 0).unwrap(), &Options::default(), &KernelSchedule::default());
        let Err(Error::Instruction { location, source }) = result else { panic!("expected a located error") };
        assert_eq!(location.instruction(), id);
        let Error::Unsupported { operation, reason } = *source else { panic!("expected unsupported atomic update") };
        assert_eq!((operation, reason), invalid_destination);
    }

    #[test]
    fn test_validate_instruction_reference_atomic_add_update_rejects_scratch_destinations() {
        /// Uses a scratch allocation as the destination of an atomic addition.
        #[kernel(crate = "ryft_kernels")]
        fn local(#[output(data_type = F32, shape = [])] output: &mut Array) {
            let total = scratch::<f32>([]);
            total.store(0.0f32);
            total.atomic_accumulate(1.0f32);
            output.store(total.load());
        }

        assert_eq!(
            rejection(&local::definition().unwrap()),
            ("reference_atomic_add_update", "atomic addition requires a global kernel parameter".to_owned()),
        );
    }

    #[test]
    fn test_validate_instruction_rejects_infeasible_dimension_from_scalar() {
        let impossible = scalar_extent_definition(DimensionBounds::new(256, Some(300)).unwrap());
        assert_eq!(
            rejection(&impossible),
            ("dimension_from_scalar", "no input scalar satisfies the declared dimension bounds".to_owned()),
        );
    }

    #[test]
    fn test_validate_instruction_rejects_dimension_condition_output() {
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let call = KernelCallOperation::new(grid, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(_, coordinates)| {
            let context = coordinates[0].context();
            let predicate = context.compare_dimension(&coordinates[0], ComparisonDirection::Equal, 0)?;

            // Bind the operation directly because the authoring helper removes forwarded branch results.
            let (_, branch) = NestedTracingContext::trace(
                context.clone(),
                Ok::<Vec<_>, ProgramError>,
                vec![coordinates[0].r#type().into_owned()],
            )?;
            let step = context.bind(
                ArrayIrOperation::Condition(ConditionOperation::new()),
                vec![branch.clone(), branch],
                &[predicate, coordinates[0].clone()],
            )?;
            let scalar =
                context.bind(ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation), vec![], &step)?;
            context.bind(
                ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(DimensionType::new(
                    "extent",
                    DimensionBounds::new(0, Some(2)).unwrap(),
                ))),
                vec![],
                &scalar,
            )?;
            Ok(())
        })
        .unwrap();
        assert_eq!(rejection(&definition), ("condition", "conditional branches must return only arrays".to_owned()));
    }

    #[test]
    fn test_validate_instruction_rejects_replaced_while_dimension_carries() {
        let definition = dimension_loop(true);
        assert_eq!(
            rejection(&definition),
            ("while", "loop bodies must forward reference and dimension carries unchanged".to_owned()),
        );
    }

    #[test]
    fn test_validate_instruction_tile_load() {
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();

        // Admission rejects a window that could require reporting an out-of-bounds load at run time.
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 3, vec![]);
        assert_eq!(
            definition.interpret(vec![source], 1),
            Err(ProgramError::custom(BlockMappingError::OutOfBounds { axis: 0, start: 3, limit: 5, extent: 4 })),
        );
        assert_eq!(rejection(&definition), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
    }

    #[test]
    fn test_validate_instruction_tile_load_view_bounds() {
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();

        // An in-bounds load whose start bounds prove a wholly valid window lowers like the masked load of that window.
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 2, vec![]);
        assert_eq!(definition.interpret(vec![source.clone()], 1), Ok(vec![Array::vector(vec![7f32, 9.0]).unwrap()]));
        assert_eq!(render_module(&definition), render_module(&tile_load_definition(BoundaryPolicy::Masked, 2, vec![])));

        // The window at element 2 extends beyond the selected view `[5, 7, 9]` even though it lies inside the source.
        let slice = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(1, 3, 1)] }];
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 1, slice.clone());
        assert_eq!(definition.interpret(vec![source.clone()], 1), Ok(vec![Array::vector(vec![7f32, 9.0]).unwrap()]));
        assert_eq!(
            render_module(&definition),
            render_module(&tile_load_definition(BoundaryPolicy::Masked, 1, slice.clone())),
        );
        let definition = tile_load_definition(BoundaryPolicy::InBounds, 2, slice);
        assert_eq!(
            definition.interpret(vec![source], 1),
            Err(ProgramError::custom(BlockMappingError::OutOfBounds { axis: 0, start: 2, limit: 4, extent: 3 })),
        );
        assert_eq!(rejection(&definition), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
    }

    #[test]
    fn test_validate_instruction_tile_load_window_limit_overflow() {
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();

        // Both boundary policies reject a window limit beyond the canonical dimension width. Clipping the window to
        // an empty range would incorrectly suppress the error.
        let definition = tile_load_definition(BoundaryPolicy::Masked, MAX_DIMENSION_EXTENT - 1, vec![]);
        assert_eq!(
            definition.interpret(vec![source], 1),
            Err(ProgramError::custom(BlockMappingError::WindowLimitOverflow {
                axis: 0,
                start: MAX_DIMENSION_EXTENT - 1,
                block_extent: 2,
            })),
        );
        assert_eq!(
            rejection(&definition),
            (
                TILE_LOAD_OPERATION_NAME,
                "tile load start bounds must prove that the window limit fits the canonical dimension width".to_owned(),
            ),
        );
    }

    #[test]
    fn test_validate_instruction_tile_load_unreachable() {
        // Admission cannot tell whether an in-bounds load runs, so it rejects the load even where the host never
        // executes it.
        let source = Array::vector(vec![3f32, 5.0, 7.0, 9.0]).unwrap();
        let [empty_grid, untaken_branch] = unreachable_tile_load_definitions();
        let output = Array::vector(vec![1f32, 2.0]).unwrap();
        assert_eq!(empty_grid.interpret(vec![source.clone(), output.clone()], 1), Ok(vec![output]));
        assert_eq!(rejection(&empty_grid), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
        assert_eq!(untaken_branch.interpret(vec![source], 1), Ok(vec![Array::vector(vec![-1f32, -1.0]).unwrap()]));
        assert_eq!(rejection(&untaken_branch), (TILE_LOAD_OPERATION_NAME, IN_BOUNDS_REASON.to_owned()));
    }

    #[test]
    fn test_validate_instruction_tile_store_unproven() {
        for (boundary, start, reason) in [
            (
                BoundaryPolicy::InBounds,
                3,
                "in-bounds tile stores require start bounds that prove the window lies inside the destination view",
            ),
            (
                BoundaryPolicy::Masked,
                MAX_DIMENSION_EXTENT,
                "tile store start bounds must prove that the window limit fits the canonical dimension width",
            ),
        ] {
            let destination = KernelParameter::whole_array(
                ArrayType::new_static(DataType::I32, [4]),
                KernelParameterAccess::ReadWrite,
            )
            .unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![destination]).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let start = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(start).unwrap()))?;
                let tile = context.lift(ArrayIrValue::Array(Array::vector(vec![1i32, 2]).unwrap()))?;
                let store = TileStoreOperation::new(vec![2], boundary).unwrap();
                context.bind(store, vec![], &[references[0].clone(), start, tile])?;
                Ok(())
            })
            .unwrap();
            assert_eq!(rejection(&definition), (TILE_STORE_OPERATION_NAME, reason.to_owned()));
        }
    }

    #[test]
    fn test_validate_instruction_tile_store_atomic() {
        /// Atomic tile additions require a native element type, even for a single-element tile.
        #[kernel(crate = "ryft_kernels")]
        fn add(
            #[input(data_type = I32, rank = 1)] input: &Array,
            #[inout(data_type = I32, rank = 1)] total: &mut Array,
        ) {
            let destination = total.tiles([1]);
            destination.atomic_accumulate([0u32], input.load());
        }

        let vector = ArrayType::new_static(DataType::I32, [1]);
        let definition = add::definition(&vector, &vector).unwrap();
        assert_eq!(
            rejection(&definition),
            (TILE_STORE_OPERATION_NAME, "atomic tile addition requires an `f32` or `u32` destination".to_owned()),
        );
    }

    #[test]
    fn test_validate_instruction_rejects_masked_atomic_add_update() {
        /// Masks the atomic addition directly with a scalar predicate.
        #[kernel(crate = "ryft_kernels")]
        fn masked(
            #[input(data_type = Boolean, rank = 0)] active: &Array,
            #[inout(data_type = F32, rank = 0)] total: &mut Array,
        ) {
            total.atomic_accumulate_where(1.0f32, active.load());
        }

        let definition =
            masked::definition(&ArrayType::scalar(DataType::Boolean), &ArrayType::scalar(DataType::F32)).unwrap();
        assert_eq!(
            rejection(&definition),
            ("masked_atomic_add_update", "operation has no baseline GPU lowering".to_owned()),
        );
    }

    #[test]
    fn test_omitted_storage() {
        /// Both stores read the normalized value. Only the first store needs the conversion.
        #[kernel(crate = "ryft_kernels")]
        fn normalize(
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = F16, shape = [4])] rounded: &mut Array,
            #[output(data_type = F32, shape = [4])] exact: &mut Array,
        ) {
            let end = limit.load();
            let mut total = zeros::<f32>([4]);
            let mut index = 0u32;
            #[bound(2)]
            while index < end {
                total += 1.0;
                index += 1u32;
            }

            let normalized = total / 2.0;
            rounded.store(normalized as f16);
            exact.store(normalized);
        }

        let definition = normalize::definition(&ArrayType::scalar(DataType::U32)).unwrap();
        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region_ref();
        let scalars = uniform_scalars(entry, None, None, &HashMap::new(), 32);
        let omitted = omitted_storage(&kernel, entry, false, &scalars);
        let [.., rounded, exact] = entry.instructions() else { unreachable!() };
        assert!(omitted[rounded.inputs()[1].index()]);
        assert!(!omitted[exact.inputs()[1].index()]);
    }

    #[test]
    fn test_validate_nvfp4() {
        let target = Target::new(12, 1).unwrap();
        for (operation, expected) in [
            (
                GpuOperation::Nvfp4 { tensor_scale: false },
                "native NVFP4 requires positive `M`, `N`, and `K` divisible by 16, 8, and 64 respectively",
            ),
            (
                GpuOperation::Nvfp4Sparse { tensor_scale: false },
                "native sparse NVFP4 requires positive `M`, `N`, and `K` divisible by 16, 8, and 128 respectively",
            ),
        ] {
            let left = ArrayType::new_static(DataType::U8, [16, 32]);
            let output = ArrayType::new_static(DataType::F32, [16, 8]);
            validate_nvfp4(&target, operation, &left, &output).unwrap();

            // One packed row must contain a multiple of 32 bytes for both dense and sparse products.
            for [rows, columns, bytes] in [[0, 8, 32], [15, 8, 32], [16, 0, 32], [16, 7, 32], [16, 8, 16]] {
                let left = ArrayType::new_static(DataType::U8, [rows, bytes]);
                let output = ArrayType::new_static(DataType::F32, [rows, columns]);
                assert!(matches!(
                    validate_nvfp4(&target, operation, &left, &output),
                    Err(Error::Unsupported { operation: name, reason })
                        if name == operation.name() && reason == expected,
                ));
            }
        }
    }

    #[test]
    fn test_uniform_scalars() {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let index = builder.add_input(ArrayType::scalar(DataType::I64).into());
        let carry = builder.add_input(ArrayType::scalar(DataType::I64).into());
        let one = builder.add_constant(ArrayIrValue::Array(Array::scalar(1i64).unwrap()));
        let add = ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new()));
        let next = builder.add_instruction(add.clone(), vec![], vec![index, one], None).unwrap()[0];
        let sum = builder.add_instruction(add, vec![], vec![carry, index], None).unwrap()[0];
        let compare =
            ArrayIrOperation::Array(ArrayOperation::Compare(CompareOperation::new(ComparisonDirection::LessThan)));
        let select = ArrayIrOperation::Array(ArrayOperation::Select(SelectOperation::new()));
        let inside = builder.add_instruction(compare.clone(), vec![], vec![index, one], None).unwrap()[0];
        let row = builder.add_instruction(select.clone(), vec![], vec![inside, index, next], None).unwrap()[0];
        let varying = builder.add_instruction(compare, vec![], vec![sum, one], None).unwrap()[0];
        let other = builder.add_instruction(select, vec![], vec![varying, index, next], None).unwrap()[0];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                vec![row, other],
                vec![Placeholder; 2],
                vec![Placeholder; 2],
            )
            .unwrap();

        // Both selections have uniform alternatives. Only the first predicate depends solely on the counter.
        let scalars = uniform_scalars(program.entry_region_ref(), Some(0), None, &HashMap::new(), 32);
        assert_eq!(scalars, [false, false, true, true, false, true, true, false, false]);
    }

    #[test]
    fn test_plan_accumulators() {
        /// How a loop body uses the incoming accumulator and returns its updated value.
        enum Update {
            /// The addition consumes the accumulator once and returns the sum in the same position.
            Exclusive,

            /// Both inputs to the addition are the incoming accumulator.
            RepeatedInput,

            /// Two output positions receive the same sum.
            RepeatedOutput,

            /// The body returns the original accumulator alongside the sum.
            Forwarded,

            /// The sum and the other input trade output positions.
            Swapped,
        }

        let planned = |update| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let index = builder.add_input(ArrayType::scalar(DataType::I64).into());
            let left = builder.add_input(ArrayType::new_static(DataType::F32, [4]).into());
            let right = builder.add_input(ArrayType::new_static(DataType::F32, [4]).into());
            let other = if matches!(update, Update::RepeatedInput) { left } else { right };
            let add = ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new()));
            let sum = builder.add_instruction(add, vec![], vec![left, other], None).unwrap()[0];
            let outputs = match update {
                Update::Exclusive | Update::RepeatedInput => vec![index, sum, right],
                Update::RepeatedOutput => vec![index, sum, sum],
                Update::Forwarded => vec![index, sum, left],
                Update::Swapped => vec![index, right, sum],
            };
            let program = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                    outputs,
                    vec![Placeholder; 3],
                    vec![Placeholder; 3],
                )
                .unwrap();
            let mut accumulators = HashMap::new();
            let region = program.entry_region_ref();
            plan_accumulators(region, Some(0), &atom_use_counts(region), &mut accumulators);
            accumulators.into_values().collect::<Vec<_>>()
        };

        assert_eq!(planned(Update::Exclusive), [AtomId::new(1)]);
        assert!(planned(Update::RepeatedInput).is_empty());
        assert!(planned(Update::RepeatedOutput).is_empty());
        assert!(planned(Update::Forwarded).is_empty());
        assert!(planned(Update::Swapped).is_empty());
    }

    #[test]
    fn test_defer_reductions() {
        let depths = |columns, return_rows| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let left = builder.add_input(ArrayType::new_static(DataType::F32, [2, 4]).into());
            let right = builder.add_input(ArrayType::new_static(DataType::F32, [4, 8]).into());
            let previous = builder.add_input(ArrayType::new_static(DataType::F32, [2, columns]).into());
            let dot = ArrayIrOperation::Array(ArrayOperation::Dot(DotOperation::matmul()));
            let product = builder.add_instruction(dot, vec![], vec![left, right], None).unwrap()[0];
            let reduce =
                ArrayIrOperation::Array(ArrayOperation::Reduce(ReduceOperation::new(vec![1], ReductionKind::Sum)));
            let sums = builder.add_instruction(reduce, vec![], vec![product], None).unwrap()[0];
            let reshape = ArrayIrOperation::Array(ArrayOperation::Reshape(ReshapeOperation::new([2], [2, 1])));
            let rows = builder.add_instruction(reshape, vec![], vec![sums], None).unwrap()[0];
            let add = ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new()));
            let total = builder.add_instruction(add, vec![], vec![previous, rows], None).unwrap()[0];
            let outputs = if return_rows { vec![total, rows] } else { vec![total] };
            let structure = vec![Placeholder; outputs.len()];
            let program = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(outputs, vec![Placeholder; 3], structure)
                .unwrap();

            let region = program.entry_region_ref();
            let uses = atom_use_counts(region);
            let mut depths = deferred_depths(region, &Options::default().with_mma(Mma::Tmem));
            defer_reductions(region, &uses, &HashMap::new(), &mut depths);
            depths
        };

        // Keep a separate result if the addition broadcasts each row or another consumer needs the row sums.
        assert_eq!(depths(1, false), [0, 0, 0, 0, 1, 2, 0]);
        assert_eq!(depths(3, false), [0; 7]);
        assert_eq!(depths(1, true), [0; 7]);
    }

    #[test]
    fn test_deferred_depths_nvfp4() {
        /// Quantizes two reshaped `BF16` tiles to `NVFP4` and adds their packed bytes.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn pack(
            #[input(data_type = BF16, rank = 2)] input: &Array,
            #[output(data_type = U8, shape = [2, input.shape()[1] / 2])] output: &mut Array,
        ) {
            let tiles = input.tiles([2, input.shape()[1]]).pad(0.0);
            let mut bytes = zeros::<u8>([2, input.shape()[1] / 2]);
            for index in 0..2 {
                let values = tiles.load([index, 0]).reshape([2, input.shape()[1]]);
                let (packed, _, _) = nvfp4_quantize(values, Nvfp4GlobalScaling::PerSlice, Nvfp4ScaleSelection::Six);
                bytes += packed;
            }
            output.store(bytes);
        }

        // Only the 64-element row retains its values while computing the maximum.
        for (width, deferred) in [(64, true), (128, false)] {
            let definition = pack::definition(&ArrayType::new_static(DataType::BF16, [4, width])).unwrap();
            let entry = definition.body().entry_region_ref();
            let body = entry.instructions().iter().find(|op| !op.regions().is_empty()).unwrap().regions()[1];
            let body = entry.with_id(body).unwrap();
            let depths = deferred_depths(body, &Options::default());
            let encode = body.instructions().iter().find(|op| matches!(op.operation(), Extension(_))).unwrap();
            assert_eq!(depths[encode.inputs()[0].index()] > 0, deferred);
        }
    }

    #[test]
    fn test_deferred_depths() {
        /// How the addition and the region outputs use the dot product.
        enum Consumer {
            /// The product is the left-hand side input to the next addition.
            Left,

            /// The product is the right-hand side input to the next addition.
            Right,

            /// The addition uses the product for both inputs.
            Repeated,

            /// The region returns the product alongside the sum.
            Escaping,

            /// The addition broadcasts the single column of the product across three columns.
            Broadcast,

            /// An exponential on the other input separates the dot product from the addition.
            NonAdjacent,
        }

        let depth = |consumer: Consumer| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let left = builder.add_input(ArrayType::new_static(DataType::F32, [2, 4]).into());
            let right = builder.add_input(ArrayType::new_static(DataType::F32, [4, 1]).into());
            let columns = if matches!(consumer, Consumer::Broadcast) { 3 } else { 1 };
            let mut total = builder.add_input(ArrayType::new_static(DataType::F32, [2, columns]).into());
            let dot = ArrayIrOperation::Array(ArrayOperation::Dot(DotOperation::matmul()));
            let product = builder.add_instruction(dot, vec![], vec![left, right], None).unwrap()[0];
            if matches!(consumer, Consumer::NonAdjacent) {
                let exp = ArrayIrOperation::Array(ArrayOperation::Exp(ExpOperation::new()));
                total = builder.add_instruction(exp, vec![], vec![total], None).unwrap()[0];
            }
            let inputs = match consumer {
                Consumer::Left => vec![product, total],
                Consumer::Repeated => vec![product, product],
                _ => vec![total, product],
            };
            let add = ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new()));
            let sum = builder.add_instruction(add, vec![], inputs, None).unwrap()[0];
            let mut outputs = vec![sum];
            if matches!(consumer, Consumer::Escaping) {
                outputs.push(product);
            }
            let structure = vec![Placeholder; outputs.len()];
            let program = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(outputs, vec![Placeholder; 3], structure)
                .unwrap();
            let region = program.entry_region_ref();
            let options = Options::default().with_mma(Mma::Wgmma);
            assert_eq!(deferred_depths(region, &options), vec![0; region.atoms().len()]);
            deferred_depths(region, &Options::default())
        };
        assert_eq!(depth(Consumer::Left), [0, 0, 0, 1, 0]);
        assert_eq!(depth(Consumer::Right), [0, 0, 0, 1, 0]);
        assert_eq!(depth(Consumer::Repeated), [0; 5]);
        assert_eq!(depth(Consumer::Escaping), [0; 5]);
        assert_eq!(depth(Consumer::Broadcast), [0; 5]);
        assert_eq!(depth(Consumer::NonAdjacent), [0; 6]);
    }
}
