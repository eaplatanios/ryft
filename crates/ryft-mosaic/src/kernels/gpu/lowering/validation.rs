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

use std::collections::{BTreeMap, HashMap, HashSet};
use std::num::NonZeroUsize;
use std::ops::Range;

use ryft_core::{
    AddOperation, Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayMemberType, ArrayOperation,
    ArrayReferenceTransform, ArrayType, AtomId, Concretizable, DataType, DimensionOperation, EffectClass, Instruction,
    InstructionId, Memory, Operation, ReferenceAccessOperation, ReferenceMemberType, ReferenceTransform, RegionId,
    RegionRef, Typed, ValueId,
};
use ryft_kernels::{
    BoundaryPolicy, GridExecution, KernelExtension, KernelOperation, KernelParameter, KernelParameterAccess,
    KernelSchedule, KernelSwapLowering, TileLoadWindowError, VerifiedKernel,
};

use crate::kernels::gpu::lowering::dimensions::validate_dimension;
use crate::kernels::gpu::lowering::dual::DualProducts;
use crate::kernels::gpu::lowering::memory::{
    BulkStore, contiguous_tile_bytes, descriptor_capacity, plan_bulk_reduction, plan_bulk_stores, plan_tma_copies,
    validate_async_copies, validate_copy, validate_copy_source,
};
use crate::kernels::gpu::lowering::{
    AtomicUpdate, EntrySchedule, L2Prefetch, LoopLoad, MatrixPlan, Plan, SharedMemory, arrays, copy_depth,
    element_count, mma, pipeline, quantization, shape, tiles, tmem,
};
use crate::kernels::gpu::operations::{GpuOperation, wgmma_output_type};
use crate::kernels::gpu::quantization::QuantizationOperation;
use crate::kernels::gpu::scheduling::LoopSchedule;
use crate::kernels::gpu::scheduling::collectives::COLLECTIVE_THREADS;
use crate::kernels::gpu::scheduling::explicit::{OrdinaryChoices, RowRole};
use crate::kernels::gpu::tmem::TmemOperation;
use crate::kernels::gpu::{
    Error, LoopResources, MAXIMUM_COPY_GROUPS, Mma, Options, SPECIALIZED_THREADS, Target, WGMMA_MAXIMUM_STAGES,
};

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
        let plan = Self::build(kernel, target, options, schedule, true)?;

        #[cfg(feature = "xla")]
        if let Some(peers) = &options.peers {
            peers.validate(kernel, target, options, schedule, &plan)?;
        }

        Ok(plan)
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
    ///   7. [`SharedMemory::with_pins`] places the buffers, with the fallbacks listed below.
    ///   8. Bulk copy pipelines reserve one transaction barrier per stage. Without room for them, the kernel first
    ///      gives up the stores of [`Self::plan_product_stores`]. If the barriers still do not fit, a pipeline uses
    ///      ordinary copy groups or triggers the second attempt described under `narrow`.
    ///   9. [`Placement::plan_residency`](crate::kernels::gpu::lowering::placement::Placement::plan_residency) keeps
    ///      sums and inputs in tensor memory across iterations. It runs last because it needs the final channel split.
    ///
    /// # Shared Memory Fallbacks
    ///
    /// Whenever the layout exceeds the budget, the first fallback in this table that still applies changes the plan and
    /// the layout is computed again. The error is returned once none applies.
    ///
    ///   | Fallback                         | What the Kernel Gives Up                                              |
    ///   | -------------------------------- | --------------------------------------------------------------------- |
    ///   | [`Self::release_product_stores`] | Asynchronous stores of explicit products and their shared slots       |
    ///   | Drop the bulk reduction          | Asynchronous reduction of a tile and the alignment of its source      |
    ///   | [`Self::release_packed_inputs`]  | Extra packed copies of invariant inputs, which each issue packs again |
    ///   | [`Self::split_product`]          | Wide products, which become several narrower ones                     |
    ///   | [`Self::partition_sum`]          | One block per program. Blocks repeat read-only work for their columns |
    ///   | Replan without narrow rows       | Lookahead for tiles that can only use a bulk transfer                 |
    ///
    /// The first three release optional storage, so they must not cost an extra split. A sum is partitioned only after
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
        let requested = options.loop_schedule();
        let requested = if let LoopSchedule::Explicit(explicit) = requested {
            explicit.validate(kernel, target)?;
            explicit.family()
        } else {
            requested
        };

        let (blocks, threads) = (target.blocks_per_cluster(), target.threads_per_block());

        let launch = match requested {
            LoopSchedule::Auto | LoopSchedule::Ordinary => None,
            LoopSchedule::ProductPipeline => Some((1, SPECIALIZED_THREADS)),
            LoopSchedule::Independent => Some((2, 128)),
            LoopSchedule::Collective => Some((2, COLLECTIVE_THREADS)),
            LoopSchedule::Explicit(_) => unreachable!(),
        };

        if let Some((required_blocks, required_threads)) = launch
            && ((blocks, threads) != (required_blocks, required_threads) || options.mma() != Some(Mma::Tmem))
        {
            return Err(Error::Invalid {
                message: format!(
                    "`{:?}` requires `Mma::Tmem`, {} {} per cluster and {} threads per block",
                    requested,
                    required_blocks,
                    if required_blocks == 1 { "block" } else { "blocks" },
                    required_threads,
                ),
            });
        }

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

        let mut atomics = HashMap::new();
        let mut paired_atomics = HashSet::new();
        for (id, instruction) in body.entry_region_ref().instructions_in_closure() {
            validate_instruction(kernel, target, options, id, instruction, &mut atomics, &mut paired_atomics)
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
            loop_limits: HashMap::new(),
            scalar_loads: HashSet::new(),
            paired_atomics,
            pipelines: HashMap::new(),
            product_rings: BTreeMap::new(),
            entry: EntrySchedule::Ordinary,
            choices: options.loop_schedule().ordinary_choices().cloned().unwrap_or_default(),
            l2_prefetches: Vec::new(),
            grid_claim: None,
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
        if !matches!(requested, LoopSchedule::Ordinary)
            && blocks == 2
            && matches!(threads, 128 | COLLECTIVE_THREADS)
            && options.mma() == Some(Mma::Tmem)
        {
            let products = DualProducts::new(kernel, &plan, options, threads).unwrap_or_else(|failure| {
                plan.product_fallback = Some(failure);
                None
            });
            if let Some(products) = products {
                plan.entry = EntrySchedule::Dual(Box::new(products));
            } else if launch.is_some() {
                return Err(plan.schedule_error(kernel, requested));
            }
        }

        if let Some(requested) = options.loop_schedule().ordinary_choices() {
            // Drop an order that repeats the groups of its pipeline, so that both requests share one compiled kernel.
            // A deeper pipeline than the hardware allows is legal only because an explicit order replaces it.
            for (id, order) in requested.wgmma() {
                let mut stages = plan.default_stages;
                for &step in order.path().iter().rev() {
                    if let KernelOperation::Portable(ArrayIrOperation::While(step)) =
                        body.instruction(step)?.operation()
                    {
                        stages = step.pipeline_stages().map_or(stages, |hint| hint.get().min(WGMMA_MAXIMUM_STAGES));
                        break;
                    }
                }

                if stages <= WGMMA_MAXIMUM_STAGES && order.matches_stages(stages) {
                    plan.choices.remove_wgmma(id);
                }
            }
        }

        // Writes must use the assigned warps even when a single issuer could transfer the entire tile.
        plan.bulk_stores.retain(|id, _| !plan.choices.rows().contains_key(id));

        if !plan.choices.prefetches().is_empty() {
            let starts = pipeline::capture_starts(body.entry_region_ref(), None);
            for &id in plan.choices.prefetches() {
                plan.l2_prefetches.push(L2Prefetch::new(kernel, target, id, &starts)?);
            }
        }

        let local;
        let product_target = if plan.entry.dual().is_some() {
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

        // Reused barriers and packed inputs have a single physical owner. Later lookups search the storage by value,
        // so it must stay sorted.
        plan.storage.sort_by_key(|(value, _)| *value);
        plan.storage
            .retain(|(id, _)| !plan.matrix.direct.contains_key(id) && !plan.matrix.slots.contains_key(id));
        plan.share_transports();
        plan.instruction_scratch.retain(|(id, _)| !plan.matrix.transports.contains_key(id));
        plan.reserve_product_rings();

        // A managed tensor sum can be partitioned by channel after placement. Its writer has to apply the block's
        // channel offset and suppress duplicate stores of the unpartitioned results.
        let specialized = plan.specialized(target) || plan.matrix.placement.reserved_columns() != 0;

        // A fused product can absorb an addition or a conversion. Each strip must instead reach the assigned warps and
        // publish only its final result, with every thread free to join the publication barrier.
        for (&id, role) in plan.choices.rows() {
            let instruction = body.instruction(id)?;
            if matches!(instruction.operation(), KernelOperation::AsyncCopy(_) | KernelOperation::Wait(_)) {
                continue;
            }

            if matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_))) {
                let input = ValueId::new(id.region(), instruction.inputs()[1]);
                if specialized || plan.matrix.direct.contains_key(&input) {
                    return Err(Error::Unsupported {
                        operation: instruction.operation().name(),
                        reason: "assigned warps cannot take over a fused or specialized store".into(),
                    }
                    .at_instruction(id, instruction.provenance()));
                }
                continue;
            }

            let value = ValueId::new(id.region(), instruction.outputs()[0]);
            let stored = |value| plan.storage.binary_search_by_key(&value, |(id, _)| *id).is_ok();
            let fused = if plan.matrix.warp
                && id.index() > 0
                && matches!(
                    instruction.operation(),
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_)))
                ) {
                let product = body.instruction(InstructionId::new(id.region(), id.index() - 1))?;
                matches!(
                    product.operation(),
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_)))
                ) && instruction.inputs().contains(&product.outputs()[0])
                    && !stored(ValueId::new(id.region(), product.outputs()[0]))
            } else {
                false
            };

            // An in-place sum owns the incoming carry. The same thread reads and replaces each element. An explicit
            // tensor memory load also publishes an ordinary shared array after its wait.
            let shared = stored(value) || plan.accumulator(value).is_some();
            if specialized || fused || plan.matrix.prefetches.contains(&value) || shared != role.publishes() {
                return Err(Error::Unsupported {
                    operation: instruction.operation().name(),
                    reason: "a row role requires an independent shared output without fused products".into(),
                }
                .at_instruction(id, instruction.provenance()));
            }
        }

        let maximum = schedule.maximum_scratch_bytes().unwrap_or(usize::MAX).min(target.maximum_shared_memory_bytes());
        if let EntrySchedule::Dual(products) = plan.entry {
            // Assignment replaces the ordinary buffers. Reattach the schedule once it owns the new allocation.
            plan.entry = EntrySchedule::Ordinary;
            products.assign(kernel, &mut plan, maximum)?;
            plan.entry = EntrySchedule::Dual(products);
        } else if !matches!(requested, LoopSchedule::Ordinary)
            && plan.specialized(target)
            && blocks == 1
            && options.mma() == Some(Mma::Tmem)
            && (!plan.pipeline_loads.is_empty() || matches!(requested, LoopSchedule::ProductPipeline))
        {
            plan.plan_product_pipeline(kernel, plan.default_stages, maximum, options)?;
        }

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

        if launch.is_some() && !plan.pairs_products() {
            return Err(plan.schedule_error(kernel, requested));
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

        if plan.pairs_products() {
            if !options.tma() && copy_depth(schedule) > MAXIMUM_COPY_GROUPS {
                return Err(Error::CopyDepth);
            }
            return Ok(plan);
        }

        // Explicit copies must survive every fallback, including replanning without narrow bulk transfers.
        let mut pins = Vec::new();
        for (id, value, offset) in plan.choices.loads() {
            if !matches!(plan.pipeline_loads.get(&id), Some(LoopLoad::Prefetched)) {
                let instruction = body.instruction(id)?;
                let reason = plan.pipeline_fallback(id).unwrap_or(
                    "the requested load needs a stable source, a known future address and a complete aligned tile",
                );
                return Err(Error::Unsupported { operation: instruction.operation().name(), reason: reason.into() }
                    .at_instruction(id, instruction.provenance()));
            }

            if let Some(offset) = offset {
                let index = plan.storage.binary_search_by_key(&value, |(id, _)| *id).unwrap();
                pins.push((index, offset.bytes()));
            }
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
        plan.plan_product_stores(kernel, target, options);
        loop {
            let scratch = plan.instruction_scratch.iter().flat_map(|(id, types)| {
                // Start each buffer of a TMA transfer on a full swizzle period. This alignment also covers the 512-byte
                // period of the 64-byte swizzle on the right of a sparse product. The barriers of a product ring follow
                // its two destinations and need no such alignment.
                let staged = plan.matrix.transfers.contains_key(id) || plan.matrix.stores.contains_key(id);
                let sparse = tmem_operation(body.instruction(*id).unwrap()).is_some_and(TmemOperation::sparse);
                types.iter().enumerate().map(move |(index, r#type)| {
                    let swizzled = staged && index < 2 || sparse && index == 1;
                    let alignment = if swizzled { pipeline::MATRIX_ALIGNMENT } else { 256 };
                    (r#type.clone(), alignment)
                })
            });
            let buffers = plan.storage.iter().map(|(id, array)| {
                let tma = plan.tma_copies.iter().any(|copy| copy.destination() == *id)
                    || reduction.is_some_and(|(_, source, _)| source == *id);
                (array.clone(), if tma { 128 } else { 16 })
            });

            // The 16-byte response and its 8-byte completion barrier stay live across the entire program.
            let dynamic = plan.choices.dynamic_grid();
            let scratch = scratch.chain(dynamic.then(|| (ArrayType::new_static(DataType::U64, [3]), 16)));
            match SharedMemory::with_pins(buffers.chain(scratch).collect(), maximum, &regions, &pins) {
                // An optional transfer must not force an extra split or displace a packed input. The stores go first,
                // because their slots take far more memory than the alignment of the reduction.
                Err(Error::SharedMemory { .. }) if plan.release_product_stores() => continue,
                Err(Error::SharedMemory { .. }) if reduction.take().is_some() => continue,
                Err(Error::SharedMemory { .. }) if plan.release_packed_inputs() => continue,
                Err(Error::SharedMemory { .. }) if plan.split_product() => continue,
                Err(Error::SharedMemory { .. }) if plan.partition_sum(kernel).is_some() => continue,
                Err(Error::SharedMemory { .. }) if plan.pipelines.values().any(pipeline::Pipeline::requires_bulk) => {
                    return Self::build(kernel, target, options, schedule, false);
                }
                layout => {
                    plan.shared_memory = layout?;
                    if dynamic {
                        plan.grid_claim = Some(plan.shared_memory.buffers.len() - 1);
                    }
                }
            }

            // Splitting channels can leave gaps between rows. Reserve barriers only for the final contiguous transfers,
            // and fall back to ordinary copy groups if the barriers would exceed the budget. Sibling loops share
            // barrier slots in the same way as their buffers.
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
                match SharedMemory::with_pins(buffers, maximum, &regions, &pins) {
                    Ok(layout) => {
                        plan.pipeline_barriers = Some(plan.shared_memory.buffers.len());
                        plan.shared_memory = layout;
                    }
                    Err(Error::SharedMemory { .. }) if plan.release_product_stores() => continue,
                    Err(Error::SharedMemory { .. }) => {}
                    Err(error) => return Err(error),
                }
            }

            break;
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

    /// Selects the tensor memory loads that stream their result to global memory with TMA and reserves their slots.
    ///
    /// The load must read an `F32` matrix with 128 rows per block and have a [direct](MatrixPlan::direct) result with
    /// 16-bit elements that replaces every row of its window. The threads must not access the window themselves before
    /// the load. The block must have exactly the 128 threads that load the rows, because they all join the barriers
    /// between the slabs. The first load owns the slots that all of them share. There are two slots, or one if no tile
    /// has a second slab.
    fn plan_product_stores<Extension: KernelExtension + Into<GpuOperation>>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
    ) {
        if !options.tma() || target.threads_per_block() != 128 {
            return;
        }

        // Leave one descriptor for a bulk reduction.
        let entry = kernel.definition().body().entry_region_ref();
        let capacity = descriptor_capacity(self.buffer_types.len())
            .saturating_sub(self.tma_copies.len() + 2 * self.matrix.transfers.len() + 1);
        let axes = kernel.definition().operation().grid().axes();
        let repeated = axes
            .iter()
            .zip(&self.grid_extents)
            .any(|(axis, &extent)| axis.execution() == GridExecution::Sequential && extent > 1);
        let mut slabs = 0;
        for (index, load) in entry.instructions().iter().enumerate() {
            if tmem_operation(load) != Some(TmemOperation::Load) || self.matrix.stores.len() >= capacity {
                continue;
            }

            let result = ValueId::new(entry.id(), load.outputs()[0]);
            let matrix = array_type(entry, load.outputs()[0]);
            let rows = 128 * target.blocks_per_cluster() as usize;
            if matrix.data_type() == DataType::F32
                && matrix.dimension(0).value() == Some(rows)
                && !self.matrix.store_masks.contains_key(&result)
                && let Some(&destination) = self.matrix.direct.get(&result)
                && let Some(slab) = pipeline::MatrixCopy::slab(kernel, ValueId::new(entry.id(), destination))
            {
                // The transfers write through the asynchronous proxy, and the fence before them only covers shared
                // memory. An earlier access by the threads is therefore not ordered before the transfers, so a stale
                // value could replace the product. Earlier streamed stores use the same proxy, and later accesses
                // follow the wait and the barrier that end this store. The steps of a sequential axis can repeat the
                // window, so there the store must be its only access.
                let end = if repeated { entry.instructions().len() } else { index };
                let accesses = entry.instructions()[..end].iter().filter(|user| user.inputs().contains(&destination));
                let streamed = self.matrix.stores.values().filter(|store| store.input() == slab.input());
                if accesses.count() != streamed.count() + usize::from(repeated) {
                    continue;
                }

                let tile = matrix.static_shape().unwrap();
                slabs = slabs.max(tile.dimensions()[1] / slab.shape()[1]);
                self.matrix.stores.insert(InstructionId::new(entry.id(), index), slab);
            }
        }

        if let Some((&owner, slab)) = self.matrix.stores.first_key_value() {
            let slots = ArrayType::new_static(DataType::U8, [slabs.min(2) * slab.bytes()]);
            self.instruction_scratch.push((owner, vec![slots]));
        }
    }

    /// Removes every planned product store together with the slots, so that each thread stores its own rows again.
    /// Returns whether there was one.
    fn release_product_stores(&mut self) -> bool {
        let stores = std::mem::take(&mut self.matrix.stores);
        self.instruction_scratch.retain(|(id, _)| !stores.contains_key(id));
        !stores.is_empty()
    }

    /// Associates a required schedule's first unsatisfied constraint with the instruction that needs it.
    fn schedule_error<Extension: KernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        requested: &LoopSchedule,
    ) -> Error {
        let body = kernel.definition().body();
        let failure = self.product_fallback.or_else(|| {
            body.entry_region_ref().instructions_in_closure().find_map(|(id, instruction)| {
                matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
                    .then_some((id, "requires a bounded product loop with at least two stages and eligible tile loads"))
            })
        });
        let Some((id, reason)) = failure else {
            return Error::Unsupported {
                operation: "kernel_call",
                reason: format!("`{requested:?}` requires an entry loop"),
            };
        };
        let instruction = body.instruction(id).unwrap();
        Error::Unsupported {
            operation: instruction.operation().name(),
            reason: format!("cannot apply `{requested:?}` ({reason})"),
        }
        .at_instruction(id, instruction.provenance())
    }

    /// Returns the validated choices of an explicit ordinary schedule. Every other request leaves them at their
    /// defaults.
    pub(crate) fn choices(&self) -> &OrdinaryChoices {
        &self.choices
    }

    /// Returns the number of stages in the deepest copy pipeline or product ring used by this kernel, or zero if no
    /// loop has one. Dual products always use two stages.
    pub(crate) fn pipeline_stages(&self) -> usize {
        if self.entry.dual().is_some() {
            return 2;
        }

        if let Some(pipeline) = self.entry.pipeline() {
            return pipeline.stages();
        }

        let rings = self.product_rings.values().flatten().map(|ring| ring.stages());
        self.pipelines.values().map(|pipeline| pipeline.stages()).chain(rings).max().unwrap_or(0)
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
        if let Some(products) = self.entry.dual() {
            let (region, usage) = products.resources();
            resources[region.index()] = usage;
            return resources;
        }

        if let Some(products) = self.entry.pipeline() {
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

        for ring in self.product_rings.values().flatten() {
            resources[ring.body().index()].stages = ring.stages();
        }

        for (index, usage) in resources.iter_mut().enumerate() {
            let explicit = self.matrix.live_columns.get(&RegionId::new(index)).copied().unwrap_or(0);
            usage.columns = explicit + self.matrix.placement.reserved_columns();
        }

        resources
    }

    /// Returns whether the launch overlaps two dependent products with independent row operations.
    pub(crate) fn pairs_products(&self) -> bool {
        !matches!(self.entry, EntrySchedule::Ordinary)
    }

    /// Returns whether the schedule dedicates one warp to asynchronous transfers.
    pub(crate) fn has_copy_warp(&self, target: &Target, groups: usize) -> bool {
        self.choices.copy_warp()
            || self.entry.dual().is_some_and(|products| products.has_copy_warp())
            || self.specialized(target) && (groups > 0 || self.pipeline_stages() > 0)
    }

    /// Returns whether a single block uses separate computation, matrix and copy warps.
    pub(super) fn specialized(&self, target: &Target) -> bool {
        self.uses_tmem && target.threads_per_block() == SPECIALIZED_THREADS
    }

    /// Returns whether every thread holds the unchanged scalar inputs of the loop body `region` in registers. The
    /// threads that emit copies for later iterations need them there, and a loop with a runtime limit loads them before
    /// it starts.
    pub(super) fn loads_invariants(&self, region: RegionId) -> bool {
        self.pipelines.contains_key(&region) || self.has_product_ring(region) || self.loop_limits.contains_key(&region)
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
        } else if self.entry.pipeline().is_some()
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
    /// predicate. The range does not account for a runtime limit.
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

    /// Returns the worker count when the bound shortens the launch. Grid cancellation requires all clusters to be
    /// scheduled and dependent launches signal once per grid before the final store.
    pub(crate) fn persistent_workers(&self, schedule: &KernelSchedule) -> Option<NonZeroUsize> {
        if self.choices.launch_store().is_some() || self.choices.dynamic_grid() {
            return None;
        }
        schedule.persistent_workers().filter(|workers| workers.get() < self.parallel_count)
    }

    /// Returns whether one block can run several programs. They share its tensor memory allocations, because native
    /// widths cannot increase within a block even after a release.
    pub(super) fn repeats_programs(&self, schedule: &KernelSchedule) -> bool {
        self.choices.dynamic_grid() && self.parallel_count > 1 || self.persistent_workers(schedule).is_some()
    }

    /// Returns whether `region` is the loop body matched by a collective schedule. Only that body executes with the
    /// collective product and row instructions.
    pub(super) fn is_collective_body(&self, region: RegionId) -> bool {
        self.entry.dual().is_some_and(|products| products.is_collective() && products.body() == region)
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

                if target.blocks_per_cluster() == 2 && operation.block_scaled() {
                    self.matrix.partitioned.insert(ValueId::new(id.region(), instruction.inputs()[2]));
                    let destination = *instruction.inputs().last().unwrap();
                    if half_rows(body.region_ref(id.region())?, destination, target) {
                        self.matrix.column_halves.insert(ValueId::new(id.region(), instruction.inputs()[3]));
                    }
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

        // Reserve the maps of explicit copies and one possible bulk reduction before assigning a pair to a product.
        let matrix_pairs = if options.tma() && self.uses_tmem {
            let copies = body
                .entry_region_ref()
                .instructions()
                .iter()
                .filter(|instruction| matches!(instruction.operation(), KernelOperation::AsyncCopy(_)))
                .count();
            descriptor_capacity(self.buffer_types.len()).saturating_sub(copies + 1) / 2
        } else {
            0
        };

        // A loop chooses its depth independently of its parent. Where callers share a region, even one explicit
        // request makes lookahead mandatory. A later caller using the kernel default cannot relax that requirement.
        let mut counted = vec![None; body.regions().len()];
        let mut requests = vec![None; body.regions().len()];
        let mut parent = None;
        let mut captures = Vec::new();
        let mut reusable = HashSet::new();
        for &(id, instruction, hint, ref bounds) in &loops {
            let stages =
                hint.or(options.loop_schedule().copy_stages(id)).map_or(self.default_stages, |stages| stages.get());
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

            let ring =
                stages > 1 && self.plan_product_ring(kernel, target, options, id, stages, exclusive, matrix_pairs);
            if stages > 1
                && !ring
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

            // A pipeline carries its own runtime limit. Any other loop without a limit requires an exact `I64` range,
            // and a body with several callers cannot rely on the registers of one of them.
            let Some((position, range, limit)) = bounds else { continue };
            if !pipelined {
                let counter = array_type(body.region_ref(id.region())?, instruction.inputs()[*position]);
                if let Some(limit) = limit {
                    if !exclusive {
                        continue;
                    }
                    self.loop_limits.insert(region, *limit);
                } else if counter.data_type() != DataType::I64 {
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
                    if self.pipeline_loads.get(&id) == Some(&LoopLoad::Matrix) {
                        // A product ring already runs this load ahead.
                        continue;
                    }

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
            let repeated = self.repeats_programs(schedule);
            unreleased =
                plan_tensor_allocations(kernel, target, repeated, &uses, &self.counted_loops, &mut self.matrix)?;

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
            plan_masked_stores(kernel, &mut self.matrix);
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
            self.plan_scalar_loads(kernel, region);
            let scalars = uniform_scalars(
                region,
                induction,
                self.loads_invariants(region.id()),
                &self.scalar_loads,
                &self.counted_loops,
                target.threads_per_block(),
                self.choices.rows(),
            );

            let mut skip_storage = omitted_storage(kernel, region, loop_body, &scalars);
            if matrix_pairs > 0 && !self.pipelines.contains_key(&region.id()) {
                let counter = body_loops[region_index]
                    .filter(|_| uses[region_index] == 1)
                    .and_then(|owner| loops[owner].3.as_ref())
                    .map(|(position, range, _)| (*position, range.clone()));
                self.plan_matrix_transfers(kernel, target, region, counter, matrix_pairs, &mut skip_storage);
            }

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

            // Only the final operation publishes a tile. Defer a register result until the next operation after proving
            // that every element is used exactly once there and nowhere else.
            if !self.choices.rows().is_empty() {
                let mut counts = None;
                for (index, instruction) in region.instructions().iter().enumerate() {
                    let id = InstructionId::new(region.id(), index);
                    let Some(role) = self.choices.rows().get(&id) else {
                        continue;
                    };

                    if !matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::Array(_))) {
                        continue;
                    }

                    let &[output] = instruction.outputs() else { continue };
                    let dimensions = shape(&array_type(region, output))?;

                    let invalid = |reason: &str| {
                        Error::Unsupported { operation: instruction.operation().name(), reason: reason.into() }
                            .at_instruction(id, instruction.provenance())
                    };

                    if !dimensions.last().copied().unwrap_or(1).is_multiple_of(role.columns()) {
                        return Err(invalid("the strip width must divide the innermost dimension"));
                    }

                    if !role.publishes() {
                        let Some(next) = region.instructions().get(index + 1) else {
                            return Err(invalid("a register strip must end with a publication"));
                        };

                        for step in [instruction, next] {
                            if !matches!(
                                step.operation(),
                                KernelOperation::Portable(ArrayIrOperation::Array(operation))
                                    if arrays::is_pointwise(operation)
                            ) {
                                return Err(invalid("a register strip requires consecutive pointwise operations"));
                            }
                        }

                        let uses = counts.get_or_insert_with(|| atom_use_counts(region));
                        if dimensions.is_empty()
                            || uses[output.index()] != 1
                            || !next.inputs().contains(&output)
                            || dimensions != shape(&array_type(region, next.outputs()[0]))?
                            || self.accumulators.contains_key(&ValueId::new(region.id(), output))
                        {
                            return Err(invalid(
                                "a register result must feed only the next operation at the same shape",
                            ));
                        }
                    }

                    depths[output.index()] = u8::from(!role.publishes());
                    skip_storage[output.index()] = false;
                }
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

    /// Finds the tile loads of a region whose result every thread can load into a register.
    ///
    /// The load must select a single element of a read-only parameter and all its consumers must reshape the result to
    /// a scalar. Its view cannot have dynamic indices and its padding must be a literal, because those scalars can be
    /// in shared slots (e.g., of loop carries) that must not change before all threads have read them, and no barrier
    /// follows a load into a register. Tiles that a copy pipeline prefetches stay in their shared slots. The index that
    /// a pipeline reads in its own iteration always qualifies.
    fn plan_scalar_loads<Extension: KernelExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    ) {
        let pipeline = self.pipelines.get(&region.id());
        if let Some(entry) = pipeline.and_then(pipeline::Pipeline::table_entry) {
            self.scalar_loads.insert(ValueId::new(region.id(), entry));
        }

        let prefetched = pipeline.map_or(&[][..], pipeline::Pipeline::loads);
        let definition = kernel.definition();
        for instruction in region.instructions() {
            let KernelOperation::TileLoad(load) = instruction.operation() else { continue };
            let output = instruction.outputs()[0];
            let padding = load.block_shape().len() + 1;
            let scalar = |consumer: &Instruction<KernelOperation<Extension>>| {
                matches!(
                    consumer.operation(),
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reshape(_))),
                ) && array_type(region, consumer.outputs()[0]).rank() == 0
            };
            if load.block_shape().iter().all(|&extent| extent == 1)
                && instruction.inputs().len() == padding + 1
                && pipeline::array_literal(definition, ValueId::new(region.id(), instruction.inputs()[padding]))
                    .is_some()
                && !prefetched.iter().any(|load| load.output().atom() == output)
                && !region.output_ids().contains(&output)
                && region.instructions().iter().filter(|consumer| consumer.inputs().contains(&output)).all(scalar)
                && pipeline::source_parameter(definition, ValueId::new(region.id(), instruction.inputs()[0]))
                    .and_then(|parameter| definition.references().parameter(parameter))
                    .is_some_and(|parameter| parameter.access() == KernelParameterAccess::ReadOnly)
            {
                self.scalar_loads.insert(ValueId::new(region.id(), output));
            }
        }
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

        let wgmma = |operation: GpuOperation, start: usize| -> Result<_, Error> {
            // A product with explicit wait bounds never uses the enclosing pipeline depth.
            let ordered = self.choices.wgmma().contains_key(&id);
            let schedule = if ordered { &schedule.without_pipeline_stages() } else { schedule };
            target.validate_wgmma(schedule, Some(operation.name()))?;

            // A foreign extension was verified against its own signature before conversion to a GPU operation.
            let invalid = || Error::Unsupported {
                operation: operation.name(),
                reason: "a warpgroup product requires two matrix inputs and one array result".into(),
            };

            let (Some([left, right]), [output]) = (instruction.inputs().get(start..), instruction.outputs()) else {
                return Err(invalid());
            };

            let [ArrayIrType::Array(left), ArrayIrType::Array(right), ArrayIrType::Array(output)] =
                [*left, *right, *output].map(|atom| region.atoms()[atom.index()].r#type().into_owned())
            else {
                return Err(invalid());
            };

            let accumulator = instruction.inputs()[..start].first().map(|&input| array_type(region, input).data_type());
            if wgmma_output_type(&left, &right, accumulator)? != output {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: "`wgmma` output type differs from canonical `dot` inference".to_owned(),
                });
            }

            let transport = mma::wgmma_buffers(operation.name(), &[left, right])?;
            Ok((id, transport.into()))
        };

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
            KernelOperation::Extension(extension) => match GpuOperation::for_lowering(extension)? {
                GpuOperation::Native(block) => {
                    if !options.loop_schedule().ordinary_choices().is_some_and(|choices| choices.native_code()) {
                        return Err(Error::Unsupported {
                            operation: "mosaic_gpu.native",
                            reason: "unchecked native code requires `Schedule::with_unverified_native_code` \
                                     for this kernel"
                                .into(),
                        });
                    }
                    *work = checked_work(*work, block.calls().len(), options.maximum_instructions())?;
                }

                // The plan of the protocol belongs to this exact kernel, so it has the steps for each point.
                #[cfg(feature = "xla")]
                GpuOperation::Exchange { .. } if options.peers.is_some() => {}
                GpuOperation::Exchange { .. } => {
                    return Err(Error::Unsupported {
                        operation: "mosaic_gpu.exchange",
                        reason: "an exchange point requires a verified peer protocol".into(),
                    });
                }
                GpuOperation::Swizzle { .. } => {}
                GpuOperation::Atomic(_) | GpuOperation::Tmem(_) => {}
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
                GpuOperation::WarpMma => {
                    if !target.threads_per_block().is_multiple_of(32) {
                        return Err(Error::Unsupported {
                            operation: GpuOperation::WarpMma.name(),
                            reason: "`mma.sync` requires whole warps".to_owned(),
                        });
                    }
                }
                operation @ GpuOperation::Wgmma { accumulate } => {
                    self.instruction_scratch.push(wgmma(operation, usize::from(accumulate))?);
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
pub(super) struct RegionStorage {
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

    /// Marks the regions that can be live at the same time as `owner`. Fixed buffers have no owner and are live
    /// throughout the kernel.
    fn mark_live(regions: &[Self], owner: Option<usize>, live: &mut [bool]) {
        live.fill(owner.is_none());
        let Some(owner) = owner else { return };
        live[owner] = true;

        // Regions precede their callers. Walk up from the owner to its callers and down from the owner to its children
        // separately. Descending from the callers would also mark the owner's siblings.
        for index in owner + 1..regions.len() {
            live[index] = regions[index].children.iter().any(|child| live[child.index()]);
        }

        for index in (0..=owner).rev() {
            if live[index] {
                for child in &regions[index].children {
                    live[child.index()] = true;
                }
            }
        }
    }
}

impl L2Prefetch {
    /// Proves the same transfer is valid for every grid point. The mapping must place a complete, aligned window in
    /// global memory. Within that window the load must select a contiguous run at a constant offset. The hardware
    /// accepts a 32-bit byte count and requires 16-byte alignment of both the source and the count.
    fn new<Extension: KernelExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        id: InstructionId,
        starts: &[Option<pipeline::Start>],
    ) -> Result<Self, Error> {
        let definition = kernel.definition();
        let instruction = definition.body().instruction(id)?;
        let KernelOperation::TileLoad(load) = instruction.operation() else { unreachable!() };
        let invalid = |reason: &str| {
            Error::Unsupported { operation: instruction.operation().name(), reason: reason.to_owned() }
                .at_instruction(id, instruction.provenance())
        };
        if target.ptx_version().is_some_and(|version| version < (8, 0)) {
            return Err(invalid("an L2 prefetch requires PTX 8.0 or later"));
        }

        let source = ValueId::new(id.region(), instruction.inputs()[0]);
        let parameter = pipeline::source_parameter(definition, source)
            .ok_or_else(|| invalid("an L2 prefetch requires a global kernel parameter"))?;
        let input = &definition.operation().parameters()[parameter];
        let mapping = input.mapping();
        let shape = input.r#type().static_shape().unwrap();
        if input.access() != KernelParameterAccess::ReadOnly
            || !load.transforms().is_empty()
            || !mapping.has_complete_tiles(definition.operation().grid(), shape.dimensions())
            || contiguous_tile_bytes(input).is_none()
        {
            return Err(invalid("an L2 prefetch requires a complete, contiguous read-only parameter window"));
        }

        // After its first varying axis the tile must span every row. The bounds below also prove that the row-major
        // offset and byte count fit the validated parameter allocation.
        let tile = load.block_shape();
        let window = mapping.block_shape();
        if tile.contains(&0)
            || tile.iter().position(|&size| size > 1).is_none_or(|first| tile[first + 1..] != window[first + 1..])
        {
            return Err(invalid("an L2 prefetch requires a non-empty contiguous tile"));
        }
        let mut offset = 0;
        for (axis, (&size, &extent)) in tile.iter().zip(window).enumerate() {
            let start = starts[instruction.inputs()[axis + 1].index()]
                .and_then(|start| start.constant_value())
                .ok_or_else(|| invalid("an L2 prefetch requires constant tile coordinates"))?;
            if start.checked_add(size).is_none_or(|end| end > extent) {
                return Err(invalid("an L2 prefetch cannot read a padded element"));
            }
            offset = offset * extent + start;
        }

        let width = input.r#type().data_type().bit_width() / 8;
        let offset = offset * width;
        let bytes = u32::try_from(element_count(tile) * width)
            .map_err(|_| invalid("the L2 prefetch byte count exceeds 32 bits"))?;
        if !offset.is_multiple_of(16) || !bytes.is_multiple_of(16) {
            return Err(invalid("the L2 prefetch offset and size must be multiples of 16 bytes"));
        }

        Ok(Self { instruction: id, parameter, offset, bytes })
    }
}

impl SharedMemory {
    /// Gives every buffer its own bytes. This is [`Self::with_pins`] without any reusable loops or requested offsets,
    /// so stricter alignments come first and the offsets stay in buffer order.
    pub(super) fn new(buffers: Vec<(ArrayType, usize)>, maximum: usize) -> Result<Self, Error> {
        Self::with_pins(buffers, maximum, &[], &[])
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
    /// Each entry of `pins` holds a buffer index and its exact byte offset. The function reserves these ranges before
    /// it places the other buffers in the order above. A pin excludes only buffers that can be live at the same time.
    /// A nested loop can use the gap before its parent's ring, and a later loop can reuse that ring once the parent
    /// drains its copies.
    ///
    /// If this layout exceeds `maximum` bytes, the fixed buffers are also tried in declaration order. The offsets are
    /// always returned in buffer order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SharedMemory`] with the smaller requirement if neither order fits and [`Error::Invalid`] if an
    /// alignment is not 16, 128, 256 or 1024 bytes. An unknown or repeated buffer in `pins`, a misaligned offset and
    /// overlapping live ranges are also [`Error::Invalid`].
    pub(super) fn with_pins(
        buffers: Vec<(ArrayType, usize)>,
        maximum: usize,
        regions: &[RegionStorage],
        pins: &[(usize, usize)],
    ) -> Result<Self, Error> {
        let mut owners = vec![None; buffers.len()];
        for (index, region) in regions.iter().enumerate() {
            owners[region.buffers.clone()].fill(Some(index));
        }

        let mut pinned = vec![false; buffers.len()];
        let mut offsets = vec![0; buffers.len()];
        let mut reservations = Vec::<(usize, Range<usize>)>::with_capacity(pins.len());
        let mut live = vec![false; regions.len()];
        let mut required = 0;
        for &(index, offset) in pins {
            let Some((r#type, requested)) = buffers.get(index) else {
                return Err(Error::Invalid { message: format!("unknown shared memory buffer `{index}`") });
            };

            if pinned[index] {
                return Err(Error::Invalid {
                    message: format!("shared memory buffer `{index}` has more than one pinned offset"),
                });
            }

            if !offset.is_multiple_of(*requested) {
                return Err(Error::Invalid {
                    message: format!(
                        "shared memory buffer `{index}` at byte offset {offset} requires {requested}-byte alignment",
                    ),
                });
            }

            let bytes = ArrayAddressing::new(r#type.clone())?.storage_byte_len();
            let end = offset.checked_add(bytes).ok_or(Error::SharedMemory { required: usize::MAX, maximum })?;

            pinned[index] = true;
            offsets[index] = offset;
            required = required.max(end);

            if bytes == 0 {
                continue;
            }

            RegionStorage::mark_live(regions, owners[index], &mut live);
            for (other, range) in &reservations {
                if owners[*other].is_none_or(|owner| live[owner]) && offset < range.end && range.start < end {
                    return Err(Error::Invalid {
                        message: format!(
                            "shared memory buffer `{index}` at bytes `{offset}..{end}` overlaps live buffer `{other}` \
                             at bytes `{range:?}`",
                        ),
                    });
                }
            }

            reservations.push((index, offset..end));
        }

        if required > maximum {
            return Err(Error::SharedMemory { required, maximum });
        }

        // Keep the cursor for automatic buffers independent of the pinned ranges. In offset order each live range
        // either leaves room before it or advances the cursor to the next aligned address.
        reservations.sort_unstable_by_key(|(_, range)| range.start);
        let mut previous = None;
        live.fill(true);
        let (alignment, bytes) = Self::place(&buffers, maximum, regions, |base, index| {
            if pinned[index] {
                return Ok(base);
            }

            if previous != owners[index] {
                previous = owners[index];
                RegionStorage::mark_live(regions, previous, &mut live);
            }

            let (r#type, requested) = &buffers[index];
            let bytes = ArrayAddressing::new(r#type.clone())?.storage_byte_len();
            let mut offset = base
                .checked_next_multiple_of(*requested)
                .ok_or(Error::SharedMemory { required: usize::MAX, maximum })?;
            for (other, range) in &reservations {
                if range.start.saturating_sub(offset) >= bytes {
                    break;
                }
                if offset < range.end && owners[*other].is_none_or(|owner| live[owner]) {
                    offset = range
                        .end
                        .checked_next_multiple_of(*requested)
                        .ok_or(Error::SharedMemory { required: usize::MAX, maximum })?;
                }
            }

            offsets[index] = offset;
            offset.checked_add(bytes).ok_or(Error::SharedMemory { required: usize::MAX, maximum })
        })?;

        Ok(Self { buffers, offsets, alignment, bytes: required.max(bytes) })
    }

    /// Returns the base alignment and size in bytes. `allocate` receives the first available offset and the buffer
    /// index and returns the first available offset for the next buffer.
    fn place(
        buffers: &[(ArrayType, usize)],
        maximum: usize,
        regions: &[RegionStorage],
        mut allocate: impl FnMut(usize, usize) -> Result<usize, Error>,
    ) -> Result<(usize, usize), Error> {
        const ALIGNMENTS: [usize; 4] = [pipeline::MATRIX_ALIGNMENT, 256, 128, 16];

        let mut alignment = 16;
        for &(_, requested) in buffers {
            if !ALIGNMENTS.contains(&requested) {
                return Err(Error::Invalid {
                    message: "shared memory alignment must be 16, 128, 256, or 1024 bytes".to_owned(),
                });
            }
            alignment = alignment.max(requested);
        }

        let mut shared = vec![false; regions.iter().map(|region| region.buffers.end).max().unwrap_or(0)];
        for region in regions {
            shared[region.buffers.clone()].fill(true);
        }

        let mut layout = |ordered: bool| -> Result<usize, Error> {
            let mut end = 0;
            for &priority in if ordered { ALIGNMENTS.as_slice() } else { &[0] } {
                for (index, &(_, requested)) in buffers.iter().enumerate() {
                    if (!ordered || requested == priority) && !shared.get(index).copied().unwrap_or(false) {
                        end = allocate(end, index)?;
                    }
                }
            }

            RegionStorage::place(regions, end, |region, base| {
                regions[region.index()].buffers.clone().try_fold(base, &mut allocate)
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

        Ok((alignment, required))
    }
}

/// Returns whether the wait for an outstanding tensor memory operation can publish the result of the array operation at
/// `index`, so that emission can omit the block barrier of the array operation.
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
            | DataType::I8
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
///   - Dynamic indices require a non-empty axis.
///   - Guards, casts and assertions are always rejected.
///   - Dimension operations must have static or representable bounds.
///   - Reference additions must match the element type of their destination. Atomic updates also restrict the
///     destination, its accesses and its element type. `atomics` tracks the combiner for each parameter and
///     `paired_atomics` records the instructions that can update a pair at a time.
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
    atomics: &mut HashMap<usize, AtomicUpdate>,
    paired_atomics: &mut HashSet<InstructionId>,
) -> Result<(), Error> {
    let definition = kernel.definition();
    let atoms = definition.body().region(instruction_id.region())?.atoms();
    let operation = instruction.operation();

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
        KernelOperation::Portable(ArrayIrOperation::Array(_)) => {
            // `Plan::plan_instruction` checks array operations against the selected native instructions.
        }
        KernelOperation::Portable(ArrayIrOperation::Dimension(operation)) => {
            // Dimension arithmetic and conversions.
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
        KernelOperation::Portable(
            ArrayIrOperation::Compare(_)
            | ArrayIrOperation::DimensionToScalar(_)
            | ArrayIrOperation::ReferenceRead(_)
            | ArrayIrOperation::ReferenceFreeze(_)
            | ArrayIrOperation::ReferenceWrite(_)
            | ArrayIrOperation::ReferenceSwap(_),
        ) => {
            // Comparisons and ordinary reference accesses have no further requirements.
        }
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
            let parameter = atomic_parameter(kernel, destination, operation.name(), atomics, AtomicUpdate::Add)?;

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
        KernelOperation::Portable(ArrayIrOperation::Condition(_)) => {
            // Structured control flow. Emission copies branch results into shared destinations, which only arrays have.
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
        operation @ (KernelOperation::TileLoad(_) | KernelOperation::TileStore(_)) => {
            // Tile windows must be proven, because the kernel cannot report a failed runtime check.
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
                        let parameter =
                            atomic_parameter(kernel, destination, operation.name(), atomics, AtomicUpdate::Add)?;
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
        KernelOperation::Extension(extension) => {
            if let GpuOperation::Atomic(combiner) = GpuOperation::for_lowering(extension)? {
                let destination = ValueId::new(instruction_id.region(), instruction.inputs()[0]);
                let source = pipeline::reference_source(definition, destination).unwrap_or(destination);
                let update = atoms[instruction.inputs()[1].index()].r#type().as_array_type()?.data_type();
                let half = matches!(update, DataType::F16 | DataType::BF16);

                // Every program owns its scratch. Qualification has checked initialization and pending copies.
                // The block barrier after each update makes the result available to subsequent reads.
                let scratch = matches!(
                    definition.body().producer(source)?,
                    Some(id) if matches!(definition.body().instruction(id)?.operation(), KernelOperation::Scratch(_)),
                );
                if !scratch {
                    let kind = AtomicUpdate::Elementwise(combiner);
                    let parameter = atomic_parameter(kernel, source, operation.name(), atomics, kind)?;
                    let mapping = parameter.mapping();
                    if mapping.boundary_policy() != BoundaryPolicy::InBounds {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "atomic updates require an in-bounds parameter window".to_owned(),
                        });
                    }

                    // The dense ABI supplies a four-byte aligned base. Complete tiles start at multiples of their
                    // widths. Even row strides preserve that alignment in every row of every program.
                    if half
                        && let Some(shape) = parameter.r#type().static_shape()
                        && shape.dimensions().last().is_some_and(|width| width.is_multiple_of(2))
                        && mapping.block_shape().last().is_some_and(|width| width.is_multiple_of(2))
                        && mapping.has_complete_tiles(definition.operation().grid(), shape.dimensions())
                    {
                        paired_atomics.insert(instruction_id);
                    }
                }

                if half && let Some(version) = target.ptx_version() {
                    let (major, minor) = if paired_atomics.contains(&instruction_id) { (8, 1) } else { (7, 8) };
                    if version < (major, minor) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: format!("half-precision atomic updates require PTX {major}.{minor} or newer"),
                        });
                    }
                }
            }
        }
        KernelOperation::Scratch(_)
        | KernelOperation::Wait(_)
        | KernelOperation::MaskedLoad(_)
        | KernelOperation::MaskedStore(_)
        | KernelOperation::MaskedSwap(_)
        | KernelOperation::WindowMask(_) => {}
        KernelOperation::AsyncCopy(operation) => {
            // Other planning steps check scratch allocations and the order of waits.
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

/// Returns the global parameter behind the destination of an atomic update, following bounded loop captures.
///
/// Every view retains the alignment of an element because the dense ABI supplies an aligned base and all offsets and
/// strides count whole elements. Returns [`Error::Unsupported`], attributed to `operation`, unless the destination is
/// a read-write parameter that the kernel accesses only through one kind of atomic update.
fn atomic_parameter<'a, Extension: KernelExtension>(
    kernel: &'a VerifiedKernel<'_, Extension>,
    destination: ValueId,
    operation: &'static str,
    atomics: &mut HashMap<usize, AtomicUpdate>,
    update: AtomicUpdate,
) -> Result<&'a KernelParameter, Error> {
    let definition = kernel.definition();
    let Some(index) = pipeline::source_parameter(definition, destination) else {
        return Err(Error::Unsupported {
            operation,
            reason: "atomic update requires a global kernel parameter".to_owned(),
        });
    };

    let parameter = &definition.operation().parameters()[index];
    if parameter.access() != KernelParameterAccess::ReadWrite
        || !definition.references().parameter(index).unwrap().is_atomic_only()
    {
        return Err(Error::Unsupported {
            operation,
            reason: "atomic update requires a read-write parameter with only atomic accesses".to_owned(),
        });
    }

    // Different combiners need not commute. A schedule can change which parallel program reaches the element first.
    if atomics.insert(index, update).is_some_and(|previous| previous != update) {
        return Err(Error::Unsupported {
            operation,
            reason: format!("atomic updates of parameter {index} must use the same combiner"),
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

/// Returns whether each block of the cluster owns only 64 rows of the tensor memory accumulator `atom`.
fn half_rows<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    atom: AtomId,
    target: &Target,
) -> bool {
    let r#type = region.atoms()[atom.index()].r#type();
    let rows = r#type.referent().and_then(|array| array.dimension(0).value());
    rows == Some(64 * target.blocks_per_cluster() as usize)
}

/// Returns the type of a verified array input or output. Panics if the atom is not an array.
pub(super) fn array_type<Extension: KernelExtension>(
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
/// One block repeats the entry region for each sequential grid step and, if `repeats_programs` is set, for each of its
/// programs. Every repetition returns from the last allocation to the first.
///
/// The following fields of [`MatrixPlan`] are updated.
///
///   - `columns` holds the physical width of each allocation and of every loop input or output that refers to it.
///     Emission allocates this many columns.
///   - `launch_allocations` holds the allocations that all programs of a block can use, if `repeats_programs` is set.
///     They must be in the entry region, fit into tensor memory together and leave no products for the compiler to
///     place.
///   - `live_columns` holds the peak explicit width in each region for the compiler report.
///   - `partitioned` and `column_halves` already hold the scale inputs of the products that need these layouts. The
///     function adds the allocations behind them and all their loop aliases, so that every copy uses the same layout.
///   - `packed` holds the allocations for left-hand side inputs, including their loop aliases.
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
    repeats_programs: bool,
    uses: &[usize],
    counted_loops: &HashMap<InstructionId, (usize, Range<usize>)>,
    matrix: &mut MatrixPlan,
) -> Result<Option<InstructionId>, Error> {
    let entry = kernel.definition().body().entry_region_ref();
    let grid = kernel.definition().operation().grid();
    let repeated = repeats_programs
        || grid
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
                TmemOperation::Allocate { rows, columns, data_type }
                | TmemOperation::AllocateInput { rows, columns, data_type } => {
                    let input = matches!(operation, TmemOperation::AllocateInput { .. });
                    let blocks = target.blocks_per_cluster();
                    let halved = !input && u32::from(rows) == 64 * blocks;

                    if u32::from(rows) != 128 * blocks && !halved {
                        return Err(unsupported(if input {
                            "tensor memory rows must equal 128 times the blocks per cluster"
                        } else {
                            "tensor memory accumulator rows must equal 64 or 128 times the blocks per cluster"
                        }));
                    }

                    if !input && blocks > 1 && !columns.is_multiple_of(32) {
                        return Err(unsupported(
                            "tensor memory accumulators of two blocks require a multiple of 32 columns",
                        ));
                    }

                    // Two groups of 64 threads hold different halves of the output columns at the same address.
                    let columns = usize::from(columns);
                    tmem::allocation_width(if input {
                        columns * data_type.bit_width() / 32
                    } else if halved {
                        columns / 2
                    } else {
                        columns
                    })
                }
                TmemOperation::AllocateScales { rows, blocks, .. } => {
                    tmem::scale_columns(usize::from(rows), usize::from(blocks))
                        .map_err(|error| error.at_instruction(id, instruction.provenance()))?
                }
                TmemOperation::AllocateSparseMetadata { rows, contraction } => {
                    if u32::from(rows) != 128 * target.blocks_per_cluster() {
                        return Err(unsupported("sparse metadata requires 128 rows per block"));
                    }

                    // Every 32 logical positions consume one column per block.
                    tmem::allocation_width(usize::from(contraction / 32))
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

            if matches!(operation, TmemOperation::AllocateInput { .. }) {
                matrix.packed.insert(result);
            }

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

    // One program after another can write to the same columns. Allocating them once saves the barriers of an allocation
    // and a release for each program. The plan has the columns of every allocation but not yet those of their aliases.
    if repeats_programs && !matrix.placement.has_products() {
        let allocations = entry
            .instructions_in_closure()
            .filter_map(|(id, instruction)| {
                let operation = tmem_operation(instruction)?;
                let value = ValueId::new(id.region(), *instruction.outputs().first()?);
                let shareable = id.region() == entry.id()
                    && matches!(operation, TmemOperation::Allocate { .. } | TmemOperation::AllocateInput { .. });
                matrix.columns.contains_key(&value).then_some((shareable, (id, value)))
            })
            .collect::<Vec<_>>();
        let columns = allocations.iter().map(|(_, (_, value))| matrix.columns[value]).sum::<usize>();
        if live.is_empty() && columns <= 512 && allocations.iter().all(|&(shareable, _)| shareable) {
            matrix.launch_allocations = allocations.into_iter().map(|(_, allocation)| allocation).collect();

            // The allocations stay live in every loop, including the loops that run after their release instructions.
            let count = kernel.definition().body().regions().len();
            matrix.live_columns.extend((0..count).map(|region| (RegionId::new(region), columns)));
        }
    }

    // All aliases of a scale allocation use the same physical layout, even when copied before the loop.
    for scales in [&mut matrix.partitioned, &mut matrix.column_halves] {
        for (alias, owner) in &aliases {
            if scales.contains(alias) {
                scales.insert(*owner);
            }
        }

        for (alias, owner) in &aliases {
            if scales.contains(owner) {
                scales.insert(*alias);
            }
        }
    }

    for (alias, owner) in aliases {
        if matrix.packed.contains(&owner) {
            matrix.packed.insert(alias);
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
/// Between the commit and the wait of a product or copy, only array operations, complete writes, tile stores and loads
/// of allocations that it does not write can use a block barrier. All other instructions that need one are rejected
/// there, and none can use one between the issue and the commit. Allocations and tokens can be used only by tensor
/// memory operations, apart from loops that carry an allocation. All violations return [`Error::Unsupported`].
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

    // Whether the pending operation has been committed.
    let mut committed = false;

    let mut validate = |index: usize| {
        let instruction = &region.instructions()[index];
        let id = InstructionId::new(region.id(), index);
        let operation = tmem_operation(instruction);

        // A block barrier does not complete a committed operation, so loads, array operations, complete writes and tile
        // stores can publish their results before the wait. Kernel verification already rejects a load of the
        // allocation that the operation writes.
        let overlaps = match operation {
            Some(TmemOperation::Commit | TmemOperation::Wait) => true,
            Some(TmemOperation::Load | TmemOperation::LoadReduce { .. }) => committed,
            _ => {
                committed
                    && matches!(
                        instruction.operation(),
                        KernelOperation::Portable(ArrayIrOperation::Array(_) | ArrayIrOperation::ReferenceWrite(_))
                            | KernelOperation::TileStore(_)
                    )
            }
        };

        if pending.is_some()
            && (matrix.placement.contains(id)
                || !overlaps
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

        // An `F8E4M3FN` reference can hold scales or a left-hand side input, which have different native layouts.
        if let TmemOperation::Copy | TmemOperation::CopyScales | TmemOperation::Store = operation
            && array_type(region, instruction.inputs()[0]).data_type() == DataType::F8E4M3FN
        {
            let destination = ValueId::new(region.id(), instruction.inputs()[1]);
            let scales = operation == TmemOperation::CopyScales;
            if matrix.columns.contains_key(&destination) && matrix.packed.contains(&destination) == scales {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: if scales {
                        "a left input allocation requires a store or copy instead of a scale copy".to_owned()
                    } else {
                        "tensor memory scales require a scale copy".to_owned()
                    },
                });
            }
        }

        match operation {
            TmemOperation::Allocate { .. }
            | TmemOperation::AllocateInput { .. }
            | TmemOperation::AllocateScales { .. }
            | TmemOperation::AllocateSparseMetadata { .. } => {
                if let TmemOperation::AllocateScales { rows, blocks, data_type: DataType::F8E4M3FN } = operation {
                    scratch.push((
                        id,
                        vec![ArrayType::new_static(DataType::U8, [usize::from(rows), usize::from(blocks)])],
                    ));
                }
                storage.push((ValueId::new(region.id(), instruction.outputs()[0]), ArrayType::scalar(DataType::U32)));
            }
            TmemOperation::Copy | TmemOperation::CopyScales | TmemOperation::CopySparseMetadata => {
                let destination = ValueId::new(region.id(), instruction.inputs()[1]);
                if !matrix.columns.contains_key(&destination) {
                    let kind = match operation {
                        TmemOperation::Copy => "matrix",
                        TmemOperation::CopySparseMetadata => "metadata",
                        _ => "scale",
                    };
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: format!("{kind} destination must be a live direct tensor memory allocation"),
                    });
                }

                let input_type = array_type(region, instruction.inputs()[0]);
                if operation == TmemOperation::Copy
                    && input_type.data_type() == DataType::F16
                    && !matrix.packed.contains(&destination)
                {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "an `F16` accumulator requires a store because a copy packs two elements per column"
                            .to_owned(),
                    });
                }

                if operation == TmemOperation::Copy && half_rows(region, destination.atom(), target) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "an accumulator with 64 rows per block requires a store because a copy writes 128 rows"
                            .to_owned(),
                    });
                }

                let transport = match operation {
                    TmemOperation::Copy | TmemOperation::CopySparseMetadata => {
                        let count = input_type.element_count()?.unwrap() / target.blocks_per_cluster() as usize;
                        ArrayType::new_static(input_type.data_type(), [count])
                    }
                    _ => tmem::scale_requirements(&input_type, matrix.scale_copy(destination))?,
                };
                scratch.push((id, vec![transport]));

                let result = ValueId::new(region.id(), instruction.outputs()[0]);
                storage.push((result, ArrayType::scalar(DataType::U64)));

                pending = Some(result);
            }
            TmemOperation::Mma { .. }
            | TmemOperation::MmaSparse { .. }
            | TmemOperation::MmaSparseBlockScaled { .. }
            | TmemOperation::MmaBlockScaled { .. }
            | TmemOperation::MmaNvfp4 { .. } => {
                let destination = ValueId::new(region.id(), *instruction.inputs().last().unwrap());
                if !matrix.columns.contains_key(&destination) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "matrix destination must be a live direct tensor memory allocation".to_owned(),
                    });
                }

                if matrix.packed.contains(&destination) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "matrix destination must be an accumulator instead of a left input allocation"
                            .to_owned(),
                    });
                }

                // Each block supplies half of the columns of every instruction.
                let r#type = region.atoms()[destination.atom().index()].r#type();
                let columns = r#type.referent().and_then(|array| array.dimension(1).value()).unwrap();
                if target.blocks_per_cluster() > 1 && columns > 256 {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "products of two blocks support at most 256 output columns".to_owned(),
                    });
                }

                if operation.sparse() {
                    let inputs = instruction.inputs();
                    let metadata = ValueId::new(region.id(), inputs[inputs.len() - 2]);
                    if !matrix.columns.contains_key(&metadata) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "sparse metadata must be a live direct tensor memory allocation".to_owned(),
                        });
                    }
                }

                if operation.block_scaled() {
                    let [left_scale, right_scale] =
                        [2, 3].map(|index| ValueId::new(region.id(), instruction.inputs()[index]));
                    if !matrix.columns.contains_key(&left_scale) || !matrix.columns.contains_key(&right_scale) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "matrix scales must be live direct tensor memory allocations".to_owned(),
                        });
                    }

                    if matrix.packed.contains(&left_scale) || matrix.packed.contains(&right_scale) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "matrix scales must be scale allocations instead of left input allocations"
                                .to_owned(),
                        });
                    }

                    if matrix.column_halves.contains(&right_scale) != half_rows(region, destination.atom(), target) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "products with 64 and 128 rows per block require separate right scale allocations"
                                .to_owned(),
                        });
                    }

                    if matrix.column_halves.contains(&right_scale) {
                        let [scales, sum] =
                            [right_scale, destination].map(|value| region.atoms()[value.atom().index()].r#type());
                        if scales.referent().unwrap().dimension(0) != sum.referent().unwrap().dimension(1) {
                            return Err(Error::Unsupported {
                                operation: operation.name(),
                                reason: "products with 64 rows per block require right scales with one row per output \
                                         column"
                                    .to_owned(),
                            });
                        }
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
                if operation.left_in_tmem() {
                    let left = ValueId::new(region.id(), instruction.inputs()[0]);
                    if !matrix.columns.contains_key(&left) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "matrix left input must be a live tensor memory allocation".to_owned(),
                        });
                    }

                    if !matrix.packed.contains(&left) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "matrix left input must be a left input allocation instead of an accumulator or \
                                     scales"
                                .to_owned(),
                        });
                    }

                    if !matrix.tiles.contains_key(&id) {
                        let right = array_type(region, instruction.inputs()[1]);
                        let count = right.element_count()?.unwrap() / target.blocks_per_cluster() as usize;
                        scratch.push((id, vec![ArrayType::new_static(right.data_type(), [count])]));
                    }
                } else {
                    let inputs = [0, 1].map(|index| array_type(region, instruction.inputs()[index]));
                    let [left, right] = tmem::requirements(inputs, target.blocks_per_cluster() as usize)?;
                    let transports = if matrix.tiles.contains_key(&id) { vec![left] } else { vec![left, right] };
                    scratch.push((id, transports));
                }
                storage.push((result, ArrayType::scalar(DataType::U64)));
                pending = Some(result);
            }
            TmemOperation::Commit => {
                committed = true;
            }
            TmemOperation::Wait => {
                pending = None;
                committed = false;
            }
            TmemOperation::Load | TmemOperation::LoadReduce { .. } | TmemOperation::Store | TmemOperation::Release => {
                let allocation = ValueId::new(region.id(), *instruction.inputs().last().unwrap());
                if !matrix.columns.contains_key(&allocation) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "tensor memory access requires a live direct allocation".to_owned(),
                    });
                }

                if matches!(operation, TmemOperation::LoadReduce { .. }) && half_rows(region, allocation.atom(), target)
                {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "a reducing load requires 128 rows per block because each thread reduces a whole row"
                            .to_owned(),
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
/// [`MatrixPlan::direct`] associates the following values with their parameters. Emission then skips the ordinary read
/// or write and gives the parameter's window to the native instruction.
///
///   - An immutable input read by one matrix operation, or carried unchanged through loops that use it only in
///     products. Input packing reads the parameter itself.
///   - A tensor memory load or product result whose sole consumer is a complete write, possibly through the operations
///     below. A private release of the same allocation may follow the load.
///   - Multiplications between that result and the write by immutable factors with one value per row. Their parameters
///     are added to [`MatrixPlan::store_factors`] in evaluation order and applied before each row is written.
///   - A final conversion to `F16` or `BF16`. The thread that owns each row rounds its values after any factors.
///
/// Copies, views and all other consumers keep separate snapshots. With one block per cluster,
/// [`plan_matrix_prefetches`] runs first because a prefetched input needs a shared slot.
fn plan_matrix_parameters<Extension: KernelExtension + Into<GpuOperation>>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    plan: &mut MatrixPlan,
) {
    let entry = kernel.definition().body().entry_region_ref();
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
            Some(
                operation @ (TmemOperation::Mma { .. }
                | TmemOperation::MmaSparse { .. }
                | TmemOperation::MmaSparseBlockScaled { .. }
                | TmemOperation::MmaBlockScaled { .. }
                | TmemOperation::MmaNvfp4 { .. }),
            ) => {
                let first = usize::from(operation.left_in_tmem());
                matrix_inputs.extend(instruction.inputs()[first..2].iter().copied());
            }
            Some(TmemOperation::Store | TmemOperation::Copy) => {
                matrix_inputs.insert(instruction.inputs()[0]);
            }
            _ => {}
        }
    }

    if target.blocks_per_cluster() == 1 {
        plan_matrix_prefetches(kernel, &uses, plan);
    }

    let complete = |input, access| {
        let index = entry.input_ids().iter().position(|id| *id == input);
        index.is_some_and(|index| is_complete_window(kernel, index, access))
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
        if !matches!(tmem_operation(load), Some(TmemOperation::Load | TmemOperation::LoadReduce { .. }))
            && !plan.placement.contains(InstructionId::new(entry.id(), index))
        {
            continue;
        }

        // Both blocks of a cluster can hold all scales, so the load gives each block a shared copy to write from.
        let data_type = array_type(entry, load.outputs()[0]).data_type();
        if plan.holds_scales(ValueId::new(entry.id(), load.inputs()[0]), data_type) {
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
        // the rounding of each multiply. The native write scales and converts only `F32` sums.
        let mut value = load.outputs()[0];
        let float = data_type == DataType::F32;
        let mut factors = Vec::new();
        while float
            && let [read, multiply, rest @ ..] = remaining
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

        // A complete write can take each block's own rows directly, without gathering the full accumulator or
        // allocating a second tile for the conversion. Both results must be private to this chain.
        let output = if float
            && let [convert, rest @ ..] = remaining
            && let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ConvertElementType(conversion))) =
                convert.operation()
            && !conversion.bitcast()
            && matches!(conversion.data_type(), DataType::F16 | DataType::BF16)
            && convert.inputs() == [value]
            && uses[value.index()] == 1
        {
            remaining = rest;
            convert.outputs()[0]
        } else {
            value
        };

        if let Some(store) = remaining.first()
            && let KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(write)) = store.operation()
            && output == store.inputs()[1]
            && uses[output.index()] == 1
            && write.transforms().is_empty()
            && complete(store.inputs()[0], KernelParameterAccess::WriteOnly)
        {
            let result = ValueId::new(entry.id(), load.outputs()[0]);
            plan.direct.insert(result, store.inputs()[0]);
            if output != value {
                plan.direct.insert(ValueId::new(entry.id(), output), store.inputs()[0]);
            }
            for (parameter, factor, scaled) in factors {
                plan.direct.insert(ValueId::new(entry.id(), factor), parameter);
                plan.direct.insert(ValueId::new(entry.id(), scaled), store.inputs()[0]);
                plan.store_factors.entry(result).or_default().push(parameter);
            }
        }
    }
}

/// Finds masked stores that can write the rows of an accumulator without a shared copy, e.g., in a loop that replaces
/// the end of a tile.
///
/// The store must follow a tensor memory load and its conversion to `F16` or `BF16`. Both results must have no other
/// use and the store must select a complete parameter window. The mask must broadcast a `[rows, 1]` array along the
/// columns, because one thread then loads the row and decides whether to write it. [`MatrixPlan::direct`] maps the
/// loaded array, the converted array and the broadcast mask to the reference, and [`MatrixPlan::store_masks`] holds
/// the input of the broadcast.
fn plan_masked_stores<Extension: KernelExtension + Into<GpuOperation>>(
    kernel: &VerifiedKernel<'_, Extension>,
    plan: &mut MatrixPlan,
) {
    let definition = kernel.definition();
    for index in 0..definition.body().regions().len() {
        let region = definition.body().region_ref(RegionId::new(index)).unwrap();
        let uses = atom_use_counts(region);
        for (index, window) in region.instructions().windows(3).enumerate() {
            let [load, convert, store] = window else { unreachable!() };
            let (&[destination, value, mask], &[loaded], &[converted]) =
                (&store.inputs()[..3.min(store.inputs().len())], load.outputs(), convert.outputs())
            else {
                continue;
            };
            let broadcast = region.instructions()[..index].iter().find(|instruction| instruction.outputs() == [mask]);
            if tmem_operation(load) == Some(TmemOperation::Load)
                && array_type(region, loaded).data_type() == DataType::F32
                && let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ConvertElementType(
                    conversion,
                ))) = convert.operation()
                && !conversion.bitcast()
                && matches!(conversion.data_type(), DataType::F16 | DataType::BF16)
                && let KernelOperation::MaskedStore(access) = store.operation()
                && access.transforms().is_empty()
                && convert.inputs() == [loaded]
                && value == converted
                && [loaded, converted, mask].iter().all(|atom| uses[atom.index()] == 1)
                && let Some(broadcast) = broadcast
                && let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Broadcast(operation))) =
                    broadcast.operation()
                && operation.output_axes() == [0, 1]
                && let [Some(rows), Some(tile)] =
                    [broadcast.inputs()[0], loaded].map(|atom| array_type(region, atom).static_shape())
                && rows.dimensions() == [tile.dimensions()[0], 1]
                && let Some(position) = pipeline::source_parameter(definition, ValueId::new(region.id(), destination))
                && is_complete_window(kernel, position, KernelParameterAccess::WriteOnly)
            {
                for atom in [loaded, converted, mask] {
                    plan.direct.insert(ValueId::new(region.id(), atom), destination);
                }
                plan.store_masks.insert(ValueId::new(region.id(), loaded), broadcast.inputs()[0]);
            }
        }
    }
}

/// Returns whether native vectors can access the whole window of the parameter at `position` with the given `access`.
fn is_complete_window<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    position: usize,
    access: KernelParameterAccess,
) -> bool {
    let call = kernel.definition().operation();
    let parameter = &call.parameters()[position];

    // The rows of all admitted tiles are multiples of 16 bytes, the alignment of native vectors, except for 8-bit
    // right-hand side inputs, which are packed one element at a time. A physical row containing a whole number of tiles
    // keeps every vector aligned, including at non-zero column offsets.
    let shape = parameter.r#type().static_shape().unwrap();
    let tile = parameter.mapping().block_shape();
    parameter.access() == access
        && shape.dimensions()[1].is_multiple_of(tile[1])
        && parameter.mapping().has_complete_tiles(call.grid(), shape.dimensions())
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
/// [`MatrixPlan::transports`] and its completion barrier through [`MatrixPlan::slots`]. In a longer chain,
/// `slots` lets the inputs of a product replace the snapshots from two products earlier.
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
        if !matches!(tmem_operation(issue), Some(TmemOperation::Mma { left_in_tmem: false, .. }))
            || tmem_operation(commit) != Some(TmemOperation::Commit)
            || tmem_operation(wait) != Some(TmemOperation::Wait)
            || tmem_operation(accumulate) != Some(TmemOperation::Mma { accumulate: true, left_in_tmem: false })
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
/// scalars, the `induction` input and the final counter of a counted loop. If `invariants` is set, they also include
/// the scalar inputs that a loop body returns unchanged, which [`Plan::loads_invariants`] decides. Every thread also
/// reads the tile loads in `loads` itself (refer to [`Plan::scalar_loads`]). Reductions that
/// [`arrays::warp_extremum_width`] accepts are computed by each warp. Pointwise operations and reshapes of uniform
/// scalars stay uniform. An explicit warp assignment overrides these rules because the other warps must read the result
/// from shared memory.
///
/// Region inputs are always `false` in the result because an input can still require a physical snapshot when forwarded
/// into a different carry.
pub(super) fn uniform_scalars<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    induction: Option<usize>,
    invariants: bool,
    loads: &HashSet<ValueId>,
    counted_loops: &HashMap<InstructionId, (usize, Range<usize>)>,
    threads: u32,
    rows: &BTreeMap<InstructionId, RowRole>,
) -> Vec<bool> {
    let mut scalars = region
        .atoms()
        .iter()
        .map(|atom| matches!(atom.as_constant(), Some(ArrayIrValue::Array(value)) if value.r#type().rank() == 0))
        .collect::<Vec<_>>();
    if let Some(position) = induction {
        scalars[region.input_ids()[position].index()] = true;
    }

    if invariants {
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
    }

    for (index, instruction) in region.instructions().iter().enumerate() {
        if rows.contains_key(&InstructionId::new(region.id(), index)) {
            continue;
        }

        let uniform = match instruction.operation() {
            KernelOperation::Portable(ArrayIrOperation::DimensionToScalar(_)) => true,
            KernelOperation::TileLoad(_) => loads.contains(&ValueId::new(region.id(), instruction.outputs()[0])),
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
///   | Tile Load                                | Region with read-only accesses and no `tcgen05` product |
///   | Rearrangement or Selection               | Region with read-only accesses                          |
///   | Pointwise Operation                      | Region with read-only accesses and a `tcgen05` product  |
///   | Scalar or Warp Matrix Product            | Next instruction adds it to an array of the same type   |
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
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_))) if tmem => {
                // Native products read physical inputs. They leave unrelated views valid.
                None
            }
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
                | ArrayOperation::Concatenate(_)
                | ArrayOperation::Slice(_)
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
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, ArraySliceAxis, AssertOperation, Broadcast, CastOperation, Compare, CompareOperation, ComparisonDirection,
        Condition, ConditionOperation, ConstantOperation, Context, ConvertElementType, Dimension, DimensionBounds,
        DimensionFromScalarOperation, DimensionToScalarOperation, DimensionType, DimensionValue, DimensionVariable,
        DotOperation, EffectClasses, ExpOperation, FillLikeOperation, GuardOperation, Layout, LogicalMesh,
        MAX_DIMENSION_EXTENT, MeshAxis, MeshAxisType, NestedTracingContext, Nvfp4GlobalScaling, Nvfp4ScaleSelection,
        Placeholder, ProgramBuilder, ProgramError, ProvenanceScope, ReduceOperation, ReductionKind,
        ReferenceAtomicAddUpdate, ReferenceRead, ReferenceView, ReferenceWrite, ReferenceWriteOperation, Reshape,
        ReshapeOperation, SelectOperation, Shape, Sharding, TiledLayout,
    };
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        BlockMappingError, Grid, GridAxis, KernelCallOperation, KernelContextExtension, KernelDefinition,
        KernelParameter, MappingExpression, ParameterWindow, TILE_LOAD_OPERATION_NAME, TILE_STORE_OPERATION_NAME,
        TileLoadOperation, TileStoreOperation,
    };
    use ryft_macros::kernel;

    use crate::kernels::gpu::DEFAULT_SHARED_MEMORY_BYTES;
    use crate::kernels::gpu::authoring::tmem_matmul;
    use crate::kernels::gpu::lowering::tests::{
        dimension_loop, rejection, render_module, scalar_extent_definition, tile_load_definition, tma_definition,
    };
    use crate::kernels::gpu::operations::AtomicOperation;
    use crate::kernels::gpu::operations::GpuOperation::Tmem;
    use crate::kernels::gpu::quantization::nvfp4_quantize;
    use crate::kernels::gpu::scheduling::{LoopWork, Schedule};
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
                        .bind(
                            Extension(Tmem(TmemOperation::Allocate { rows: 128, columns, data_type: DataType::F32 })),
                            vec![],
                            &[],
                        )?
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

        // Both 96 and 128 columns need 128 physical ones.
        plan(Grid::empty(), &[64, 32]).unwrap();
        plan(Grid::empty(), &[96, 128]).unwrap();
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
    fn test_plan_new_tmem_allocation_order_repeated_programs() {
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let plan = |programs: usize, workers, dynamic: bool, columns| {
            let definition = tmem_definition(Grid::new(vec![GridAxis::parallel(programs)]).unwrap(), columns);
            let kernel = definition.verify().unwrap();
            let schedule = KernelSchedule::new().with_persistent_workers(NonZeroUsize::new(workers).unwrap());
            let options = if dynamic {
                let choice = Schedule::ordinary(&LoopWork::new(&kernel).unwrap()).with_dynamic_grid().unwrap();
                Options::default().with_loop_schedule(LoopSchedule::Explicit(choice))
            } else {
                Options::default()
            };
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause)
        };

        // A block that runs a single program never returns to the first allocation.
        plan(2, 2, false, &[64, 32]).unwrap();
        plan(1, 1, true, &[64, 32]).unwrap();

        // A persistent worker and a cluster that claims canceled work both start the next program with 64 columns.
        for (workers, dynamic) in [(1, false), (2, true)] {
            plan(2, workers, dynamic, &[32, 32]).unwrap();
            assert!(matches!(
                plan(2, workers, dynamic, &[64, 32]),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason })
                    if reason == "tensor memory allocation widths must not increase across instructions or iterations",
            ));
        }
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
                let allocate = TmemOperation::Allocate { rows: 128, columns: outer, data_type: DataType::F32 };
                let allocation = context.bind(Extension(Tmem(allocate)), vec![], &[])?;
                context.while_loop(
                    4,
                    None,
                    vec![context.scalar::<i64>(0)?],
                    |condition, state| state[0].less_than(&condition.scalar::<i64>(iterations)?),
                    |body, state| {
                        for columns in [64, 32] {
                            let allocate = TmemOperation::Allocate { rows: 128, columns, data_type: DataType::F32 };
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
        let call = tmem_definition(Grid::empty(), &[32]).operation().clone();
        let accumulator = |rows| TmemOperation::Allocate { rows, columns: 32, data_type: DataType::F32 };
        for (blocks, allocate, expected) in [
            (1, accumulator(64), None),
            (2, accumulator(128), None),
            (
                1,
                accumulator(256),
                Some("tensor memory accumulator rows must equal 64 or 128 times the blocks per cluster"),
            ),
            (
                2,
                accumulator(64),
                Some("tensor memory accumulator rows must equal 64 or 128 times the blocks per cluster"),
            ),
            (
                2,
                TmemOperation::Allocate { rows: 256, columns: 48, data_type: DataType::F32 },
                Some("tensor memory accumulators of two blocks require a multiple of 32 columns"),
            ),
            (
                2,
                TmemOperation::AllocateInput { rows: 128, columns: 32, data_type: DataType::F32 },
                Some("tensor memory rows must equal 128 times the blocks per cluster"),
            ),
            (
                2,
                TmemOperation::AllocateSparseMetadata { rows: 128, contraction: 128 },
                Some("sparse metadata requires 128 rows per block"),
            ),
        ] {
            let definition = KernelDefinition::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                let allocation = context.bind(Extension(Tmem(allocate)), vec![], &[])?;
                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &allocation)?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0)
                .unwrap()
                .with_threads_per_block(128)
                .unwrap()
                .with_blocks_per_cluster(blocks)
                .unwrap();
            let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default());
            match (plan.map_err(Error::into_cause), expected) {
                (Ok(_), None) => {}
                (Err(Error::Unsupported { operation, reason }), Some(expected)) => {
                    assert_eq!((operation, reason.as_str()), (allocate.name(), expected));
                }
                (Ok(_), Some(expected)) => panic!("expected `{expected}`"),
                (Err(error), _) => panic!("unexpected {error}"),
            }
        }
    }

    #[test]
    fn test_plan_new_tmem_cluster_columns() {
        let target =
            Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap().with_blocks_per_cluster(2).unwrap();
        for (data_type, columns, supported) in
            [(DataType::BF16, 96, true), (DataType::BF16, 512, false), (DataType::I8, 96, true)]
        {
            let parameters = [[256, 32], [32, columns]].map(|shape| {
                let matrix = ArrayType::new_static(data_type, shape);
                KernelParameter::whole_array(matrix, KernelParameterAccess::ReadOnly).unwrap()
            });
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation, values: &[_]| context.bind(Extension(Tmem(operation)), vec![], values);
                let sum = if data_type == DataType::I8 { DataType::I32 } else { DataType::F32 };
                let allocate = TmemOperation::Allocate { rows: 256, columns: columns as u16, data_type: sum };
                let accumulator = bind(allocate, &[])?.remove(0);
                let product = TmemOperation::Mma { accumulate: false, left_in_tmem: false };
                let token = bind(product, &[references[0].read()?, references[1].read()?, accumulator.clone()])?;
                bind(TmemOperation::Commit, &token)?;
                bind(TmemOperation::Wait, &token)?;
                bind(TmemOperation::Release, &[accumulator])?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default());
            if supported {
                plan.unwrap();
            } else {
                assert!(matches!(
                    plan.map_err(Error::into_cause),
                    Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma", reason })
                        if reason == "products of two blocks support at most 256 output columns",
                ));
            }
        }
    }

    #[test]
    fn test_plan_new_tmem_half_rows() {
        // A single block owns all 64 rows of an accumulator.
        let allocate = TmemOperation::Allocate { rows: 64, columns: 32, data_type: DataType::F32 };
        for (operation, expected) in [
            (
                TmemOperation::Copy,
                "an accumulator with 64 rows per block requires a store because a copy writes 128 rows",
            ),
            (
                TmemOperation::LoadReduce { kind: ReductionKind::Max, absolute: false },
                "a reducing load requires 128 rows per block because each thread reduces a whole row",
            ),
        ] {
            let matrix = ArrayType::new_static(DataType::F32, [64, 32]);
            let parameter = KernelParameter::whole_array(matrix, KernelParameterAccess::ReadOnly).unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
            let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation, values: &[_]| context.bind(Extension(Tmem(operation)), vec![], values);
                let matrix = references[0].read()?;
                let allocation = bind(allocate, &[])?.remove(0);
                if operation == TmemOperation::Copy {
                    let token = bind(operation, &[matrix, allocation.clone()])?;
                    bind(TmemOperation::Commit, &token)?;
                    bind(TmemOperation::Wait, &token)?;
                } else {
                    bind(TmemOperation::Store, &[matrix, allocation.clone()])?;
                    bind(operation, std::slice::from_ref(&allocation))?;
                }
                bind(TmemOperation::Release, &[allocation])?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
            let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default());
            assert!(matches!(
                plan.map_err(Error::into_cause),
                Err(Error::Unsupported { operation: name, reason }) if name == operation.name() && reason == expected,
            ));
        }
    }

    #[test]
    fn test_plan_new_tmem_half_rows_right_scales() {
        // The first two inputs hold elements and scales for 256 rows. The last two hold them for 128 rows or columns.
        let parameters = [
            (DataType::U8, [256, 32]),
            (DataType::F8E4M3FN, [256, 4]),
            (DataType::U8, [128, 32]),
            (DataType::F8E4M3FN, [128, 4]),
        ]
        .map(|(data_type, shape)| {
            let array = ArrayType::new_static(data_type, shape);
            KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap()
        });
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let target = target.with_blocks_per_cluster(2).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        for (right_scales, expected) in [
            ([2, 3], None),
            ([2, 2], Some("products with 64 and 128 rows per block require separate right scale allocations")),
            ([2, 4], Some("products with 64 rows per block require right scales with one row per output column")),
        ] {
            let definition = KernelDefinition::<GpuOperation>::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                let bind = |operation, values: &[_]| context.bind(Extension(Tmem(operation)), vec![], values);
                let finish = |token: Vec<_>| {
                    bind(TmemOperation::Commit, &token)?;
                    bind(TmemOperation::Wait, &token)
                };
                let inputs = references.iter().map(ReferenceRead::read).collect::<Result<Vec<_>, _>>()?;

                let accumulators = [256, 128].map(|rows| {
                    let allocate = TmemOperation::Allocate { rows, columns: 128, data_type: DataType::F32 };
                    bind(allocate, &[]).unwrap().remove(0)
                });
                let scales = [(256, 1), (128, 3), (128, 3), (128, 3), (256, 1)].map(|(rows, input): (_, usize)| {
                    let allocate = TmemOperation::AllocateScales { rows, blocks: 4, data_type: DataType::F8E4M3FN };
                    let scales = bind(allocate, &[]).unwrap().remove(0);
                    finish(bind(TmemOperation::CopyScales, &[inputs[input].clone(), scales.clone()]).unwrap()).unwrap();
                    scales
                });

                for (index, accumulator) in accumulators.iter().enumerate() {
                    let right = inputs[2].clone();
                    let product = [
                        inputs[2 * index].clone(),
                        right,
                        scales[index].clone(),
                        scales[right_scales[index]].clone(),
                        accumulator.clone(),
                    ];
                    finish(bind(TmemOperation::MmaNvfp4 { accumulate: false, left_in_tmem: false }, &product)?)?;
                }
                for allocation in scales.iter().chain(&accumulators) {
                    bind(TmemOperation::Release, std::slice::from_ref(allocation))?;
                }
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let result = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default());
            let reason = result.err().map(|error| match error.into_cause() {
                Error::Unsupported { reason, .. } => reason,
                error => panic!("unexpected error {error}"),
            });
            assert_eq!(reason.as_deref(), expected);
        }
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
            let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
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
            let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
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
    fn test_plan_new_tmem_packed_input() {
        // An `F16` accumulator has one element per column and a left-hand side input has two, but both have the same
        // reference type. Validation must distinguish the allocations, including through a loop.
        let matrix = ArrayType::new_static(DataType::F16, [128, 32]);
        let square = ArrayType::new_static(DataType::F16, [32, 32]);
        let parameters =
            [matrix, square].map(|array| KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let input = TmemOperation::AllocateInput { rows: 128, columns: 32, data_type: DataType::F16 };
        let accumulator = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F16 };
        let product = TmemOperation::Mma { accumulate: false, left_in_tmem: false };
        let product_left_in_tmem = TmemOperation::Mma { accumulate: false, left_in_tmem: true };
        let destination = "matrix destination must be an accumulator instead of a left input allocation";
        for (operation, allocations, expected) in [
            (TmemOperation::Load, [accumulator, accumulator], None),
            (TmemOperation::Load, [accumulator, input], None),
            (TmemOperation::Copy, [accumulator, input], None),
            (
                TmemOperation::Copy,
                [input, accumulator],
                Some("an `F16` accumulator requires a store because a copy packs two elements per column"),
            ),
            (product, [input, accumulator], None),
            (product, [accumulator, input], Some(destination)),
            (product_left_in_tmem, [input, accumulator], None),
            (product_left_in_tmem, [input, input], Some(destination)),
            (
                product_left_in_tmem,
                [accumulator, accumulator],
                Some("matrix left input must be a left input allocation instead of an accumulator or scales"),
            ),
        ] {
            let definition = KernelDefinition::<GpuOperation>::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                let bind = |operation, values: &[_]| context.bind(Extension(Tmem(operation)), vec![], values);
                let matrix = references[0].read()?;
                let square = references[1].read()?;
                let mut state = Vec::new();
                for allocate in allocations {
                    let allocation = bind(allocate, &[])?.remove(0);
                    bind(TmemOperation::Store, &[matrix.clone(), allocation.clone()])?;
                    state.push(allocation);
                }

                let state = context.for_loop(0..2, None, state, |_, state| Ok(state))?;
                let inputs = match operation {
                    TmemOperation::Load => vec![state[1].clone()],
                    TmemOperation::Copy => vec![matrix, state[1].clone()],
                    _ => {
                        let left = if operation.left_in_tmem() { state[0].clone() } else { matrix };
                        vec![left, square, state[1].clone()]
                    }
                };
                let outputs = bind(operation, &inputs)?;
                if operation != TmemOperation::Load {
                    bind(TmemOperation::Commit, &outputs)?;
                    bind(TmemOperation::Wait, &outputs)?;
                }
                for allocation in state {
                    bind(TmemOperation::Release, &[allocation])?;
                }
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let result = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default());
            let reason = result.err().map(|error| match error.into_cause() {
                Error::Unsupported { operation: name, reason } if name == operation.name() => reason,
                error => panic!("unexpected error {error}"),
            });
            assert_eq!(reason.as_deref(), expected);
        }
    }

    #[test]
    fn test_plan_new_tmem_packed_input_scales() {
        // An `F8E4M3FN` reference type can describe both scales and a left-hand side input. Validation must check how
        // the allocation was created.
        let parameters = [(DataType::F8E4M3FN, [128, 64]), (DataType::F8E5M2, [64, 128]), (DataType::U8, [128, 512])]
            .map(|(data_type, shape)| {
                KernelParameter::whole_array(ArrayType::new_static(data_type, shape), KernelParameterAccess::ReadOnly)
                    .unwrap()
            });
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let target = Target::new(10, 0)
            .unwrap()
            .with_threads_per_block(128)
            .unwrap()
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let input = TmemOperation::AllocateInput { rows: 128, columns: 64, data_type: DataType::F8E4M3FN };
        let scales = TmemOperation::AllocateScales { rows: 128, blocks: 64, data_type: DataType::F8E4M3FN };
        let dense = TmemOperation::Mma { accumulate: false, left_in_tmem: true };
        let scaled = TmemOperation::MmaNvfp4 { accumulate: false, left_in_tmem: false };
        for (allocate, write, product, expected) in [
            (input, TmemOperation::Store, dense, None),
            (input, TmemOperation::Copy, dense, None),
            (scales, TmemOperation::CopyScales, scaled, None),
            (
                input,
                TmemOperation::CopyScales,
                dense,
                Some("a left input allocation requires a store or copy instead of a scale copy"),
            ),
            (scales, TmemOperation::Store, scaled, Some("tensor memory scales require a scale copy")),
            (scales, TmemOperation::Copy, scaled, Some("tensor memory scales require a scale copy")),
            (
                input,
                TmemOperation::Store,
                scaled,
                Some("matrix scales must be scale allocations instead of left input allocations"),
            ),
            (
                scales,
                TmemOperation::CopyScales,
                dense,
                Some("matrix left input must be a left input allocation instead of an accumulator or scales"),
            ),
        ] {
            let definition = KernelDefinition::<GpuOperation>::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                let bind = |operation, values: &[_]| context.bind(Extension(Tmem(operation)), vec![], values);
                let finish = |tokens: Vec<_>| -> Result<_, ProgramError> {
                    for token in tokens {
                        bind(TmemOperation::Commit, std::slice::from_ref(&token))?;
                        bind(TmemOperation::Wait, &[token])?;
                    }
                    Ok(())
                };

                let accumulator = TmemOperation::Allocate { rows: 128, columns: 128, data_type: DataType::F32 };
                let destination = bind(accumulator, &[])?.remove(0);
                let allocation = bind(allocate, &[])?.remove(0);
                finish(bind(write, &[references[0].read()?, allocation.clone()])?)?;
                let inputs = if product == scaled {
                    let packed = references[2].read()?;
                    vec![packed.clone(), packed, allocation.clone(), allocation.clone(), destination.clone()]
                } else {
                    vec![allocation.clone(), references[1].read()?, destination.clone()]
                };
                finish(bind(product, &inputs)?)?;
                bind(TmemOperation::Release, &[allocation])?;
                bind(TmemOperation::Release, &[destination])?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let result = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default());
            let reason = result.err().map(|error| match error.into_cause() {
                Error::Unsupported { reason, .. } => reason,
                error => panic!("unexpected error {error}"),
            });
            assert_eq!(reason.as_deref(), expected);
        }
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
                let allocate = TmemOperation::Allocate { rows: 256, columns: 256, data_type: DataType::F32 };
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
                let operation = TmemOperation::MmaBlockScaled { accumulate: false, left_in_tmem: false };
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
    fn test_plan_new_tmem_pending_barriers() {
        let parameters = [
            (DataType::F16, [128, 16], KernelParameterAccess::ReadOnly),
            (DataType::F16, [16, 32], KernelParameterAccess::ReadOnly),
            (DataType::F32, [128, 32], KernelParameterAccess::ReadOnly),
            (DataType::F32, [128, 32], KernelParameterAccess::ReadWrite),
        ]
        .map(|(data_type, shape, access)| {
            KernelParameter::whole_array(ArrayType::new_static(data_type, shape), access).unwrap()
        });
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::default();
        let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
        let product = TmemOperation::Mma { accumulate: false, left_in_tmem: false };

        // Stage one instruction that needs a block barrier before or after the commit of a product. The Boolean value
        // tells whether the instruction can run after the commit.
        for (name, accepted) in [
            ("mosaic_gpu.tmem.load", true),
            ("mosaic_gpu.tmem.load_reduce", true),
            ("exp", true),
            ("reference_write", true),
            (TILE_STORE_OPERATION_NAME, true),
            ("while", false),
            ("condition", false),
            ("mosaic_gpu.tmem.mma", false),
            ("mosaic_gpu.tmem.allocate", false),
            ("mosaic_gpu.tmem.release", false),
            ("mosaic_gpu.tmem.store", false),
            ("reference_read", false),
        ] {
            for committed in [false, true] {
                let definition = KernelDefinition::<GpuOperation>::trace(call.clone(), |(references, _)| {
                    let context = references[0].context();
                    let bind = |operation, values: &[_]| context.bind(Extension(Tmem(operation)), vec![], values);
                    let output = &references[3];
                    let left = references[0].read()?;
                    let right = references[1].read()?;
                    let data = references[2].read()?;
                    let zero = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0).unwrap()))?;
                    let predicate = context.lift(ArrayIrValue::Array(Array::scalar(true)?))?;
                    let accumulator = bind(allocate, &[])?.remove(0);
                    let other = bind(allocate, &[])?.remove(0);
                    bind(TmemOperation::Store, &[data.clone(), other.clone()])?;

                    let token = bind(product, &[left.clone(), right.clone(), accumulator.clone()])?;
                    if committed {
                        bind(TmemOperation::Commit, &token)?;
                    }
                    let results = match name {
                        "mosaic_gpu.tmem.load" => bind(TmemOperation::Load, std::slice::from_ref(&other))?,
                        "mosaic_gpu.tmem.load_reduce" => {
                            let load = TmemOperation::LoadReduce { kind: ReductionKind::Max, absolute: false };
                            bind(load, std::slice::from_ref(&other))?
                        }
                        "exp" => context.bind(ArrayOperation::Exp(ExpOperation::new()), vec![], &[data])?,
                        "reference_write" => {
                            output.write(&data)?;
                            vec![]
                        }
                        TILE_STORE_OPERATION_NAME => {
                            let store = TileStoreOperation::new(vec![128, 32], BoundaryPolicy::InBounds)?;
                            context.bind(store, vec![], &[output.clone(), zero.clone(), zero, data])?
                        }
                        "while" => context.for_loop(0..2, None, vec![output.clone(), data], |_, state| {
                            state[0].write(&state[1])?;
                            Ok(state)
                        })?,
                        "condition" => vec![predicate.condition(
                            |inputs: Vec<_>| Ok(inputs[0].clone()),
                            |inputs: Vec<_>| Ok(inputs[1].clone()),
                            vec![data.clone(), data],
                        )?],
                        "mosaic_gpu.tmem.mma" => bind(product, &[left, right, other.clone()])?,
                        "mosaic_gpu.tmem.allocate" => bind(allocate, &[])?,
                        "mosaic_gpu.tmem.release" => bind(TmemOperation::Release, std::slice::from_ref(&other))?,
                        "mosaic_gpu.tmem.store" => bind(TmemOperation::Store, &[data, other.clone()])?,
                        "reference_read" => vec![output.read()?],
                        _ => unreachable!(),
                    };
                    if !committed {
                        bind(TmemOperation::Commit, &token)?;
                    }
                    bind(TmemOperation::Wait, &token)?;

                    // Use the results after the wait, since tracing removes unused instructions without effects.
                    match name {
                        "mosaic_gpu.tmem.mma" => {
                            bind(TmemOperation::Commit, &results)?;
                            bind(TmemOperation::Wait, &results)?;
                        }
                        "mosaic_gpu.tmem.allocate" => {
                            bind(TmemOperation::Release, &results)?;
                        }
                        "while" => (),
                        _ => results.first().map_or(Ok(()), |result| output.write(result))?,
                    }
                    if name != "mosaic_gpu.tmem.release" {
                        bind(TmemOperation::Release, &[other])?;
                    }
                    bind(TmemOperation::Release, &[accumulator])?;
                    Ok(())
                })
                .unwrap();

                let entry = definition.body().entry_region_ref();
                let names = entry.instructions().iter().map(|instruction| instruction.operation().name());
                let names = names.collect::<Vec<_>>();
                let issue = names.iter().position(|&name| name == product.name()).unwrap();
                let index = issue + 1 + usize::from(committed);
                assert_eq!(names[index], name);

                let kernel = definition.verify().unwrap();
                let rejection = Plan::new(&kernel, &target, &options, &schedule).err().map(|error| match error {
                    Error::Instruction { location, source } => match *source {
                        Error::Unsupported { operation, reason } => (location.instruction(), operation, reason),
                        error => panic!("unexpected error {error}"),
                    },
                    error => panic!("unexpected error {error}"),
                });
                let reason = "wait for the pending tensor memory operation before synchronizing the block";
                let expected =
                    (!accepted || !committed).then(|| (InstructionId::new(entry.id(), index), name, reason.to_owned()));
                assert_eq!(rejection, expected);
            }
        }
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
    fn test_plan_build_releases_product_stores() {
        /// Stores a product, sums narrow tiles in a loop that copies them ahead and adds a tile atomically.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn combined(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = BF16, rank = 2)] narrow: &Array,
            #[input(data_type = U32, rank = 2)] update: &Array,
            #[output(data_type = BF16, shape = [128, 64])] product: &mut Array,
            #[output(data_type = F32, shape = [2048, 1])] sum: &mut Array,
            #[inout(data_type = U32, rank = 2)] total: &mut Array,
        ) {
            product.store(tmem_matmul(left.load(), right.load()) as bf16);
            let tiles = narrow.tiles([2048, 1]).pad(0.0);
            let mut partial = zeros::<f32>([2048, 1]);
            let mut index = 0u32;
            #[bound(3)]
            #[pipeline(stages = 2)]
            while index < 3u32 {
                partial += tiles.load([index, 0u32]) as f32;
                index += 1u32;
            }
            sum.store(partial);
            let totals = total.tiles([16, 128]);
            totals.atomic_accumulate([0u32, 0u32], update.load());
        }

        let update = ArrayType::new_static(DataType::U32, [16, 128]);
        let definition = combined::definition(
            &ArrayType::new_static(DataType::BF16, [128, 64]),
            &ArrayType::new_static(DataType::BF16, [64, 64]),
            &ArrayType::new_static(DataType::BF16, [3 * 2048, 1]),
            &update,
            &update,
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let target = target.with_maximum_shared_memory_bytes(96 * 1024).unwrap();
        let options = Options::default().with_tma(true);
        let plan = |bytes| {
            let schedule = KernelSchedule::new().with_maximum_scratch_bytes(bytes);
            Plan::new(&kernel, &target, &options, &schedule).unwrap()
        };
        let transfers =
            |plan: &Plan| (plan.matrix.stores.len(), plan.pipeline_barriers.is_some(), plan.bulk_stores.len());

        // The first budget has no room for the two barriers of the loop, and the second one has no room for the other
        // buffers either. The loop needs its barriers and the reduction only needs an aligned source, so both must
        // outlast the store.
        let complete = plan(96 * 1024);
        assert_eq!(transfers(&complete), (1, true, 1));
        for missing in [1, 2 * size_of::<u64>() + 1] {
            assert_eq!(transfers(&plan(complete.shared_memory.bytes - missing)), (0, true, 1));
        }
    }

    #[test]
    fn test_plan_plan_product_stores() {
        // Stores the same accumulator several times. A mask can select the rows of each store.
        let definition = |axes: &[GridAxis], data_type, columns: usize, masks: &[bool]| {
            let window = ParameterWindow::BlockIndices {
                block_shape: vec![128, columns],
                boundary: BoundaryPolicy::InBounds,
                indices: vec![MappingExpression::Constant(0), MappingExpression::GridCoordinate(0)],
            };
            let input = ArrayType::new_static(DataType::F32, [128, columns]);
            let output = ArrayType::new_static(data_type, [128, 2 * columns]);
            let parameters = vec![
                (input, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (output, KernelParameterAccess::WriteOnly, window),
            ];
            let grid = Grid::new(axes.to_vec()).unwrap();
            let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();
            KernelDefinition::trace(call, |(references, _)| {
                let [input, output] = references.as_slice() else { unreachable!() };
                let context = input.context();
                let bind = |operation, inputs: &[_]| context.bind(Extension(Tmem(operation)), vec![], inputs);
                let allocation =
                    TmemOperation::Allocate { rows: 128, columns: columns as u16, data_type: DataType::F32 };
                let sum = bind(allocation, &[])?;
                bind(TmemOperation::Store, &[input.read()?, sum[0].clone()])?;
                let mask = context.full([128, 1], true)?.broadcast_to([128, columns])?;
                for &masked in masks {
                    let result = bind(TmemOperation::Load, &sum)?[0].convert_element_type(data_type)?;
                    if masked {
                        context.masked_store(output, &result, &mask)?;
                    } else {
                        output.write(&result)?;
                    }
                }
                bind(TmemOperation::Release, &sum)?;
                Ok(())
            })
            .unwrap()
        };
        let plan = |definition: &KernelDefinition<GpuOperation>, threads, options: &Options, bytes| {
            let target = Target::new(10, 0).unwrap().with_threads_per_block(threads).unwrap();
            let schedule = KernelSchedule::new().with_maximum_scratch_bytes(bytes);
            let plan = Plan::new(&definition.verify().unwrap(), &target, options, &schedule).unwrap();
            let slots = plan.instruction_scratch.into_iter().map(|(_, types)| types).collect::<Vec<_>>();
            (plan.matrix.stores.len(), slots, plan.shared_memory.alignment)
        };

        // All stores share up to two slots of 128 rows with 128 bytes each. A masked store keeps the unselected rows,
        // so it cannot transfer whole slabs.
        let tma = Options::default().with_tma(true);
        let slots = |count: usize| vec![vec![ArrayType::new_static(DataType::U8, [count * 128 * 128])]];
        let parallel = [GridAxis::parallel(2)];
        let double = definition(&parallel, DataType::BF16, 128, &[false, false]);
        let masked = definition(&parallel, DataType::F16, 64, &[false, true]);
        assert_eq!(plan(&double, 128, &tma, 48 * 1024), (2, slots(2), pipeline::MATRIX_ALIGNMENT));
        assert_eq!(plan(&masked, 128, &tma, 48 * 1024), (1, slots(1), pipeline::MATRIX_ALIGNMENT));

        // The steps of a sequential axis repeat the same window, whose only access can still be a streamed store. An
        // axis with one step repeats nothing.
        let steps = [GridAxis::parallel(2), GridAxis::sequential(2)];
        let step = [GridAxis::parallel(2), GridAxis::sequential(1)];
        let single = definition(&steps, DataType::F16, 64, &[false]);
        let unrepeated = definition(&step, DataType::BF16, 128, &[false, false]);
        assert_eq!(plan(&single, 128, &tma, 48 * 1024), (1, slots(1), pipeline::MATRIX_ALIGNMENT));
        assert_eq!(plan(&unrepeated, 128, &tma, 48 * 1024), (2, slots(2), pipeline::MATRIX_ALIGNMENT));

        // The other stores write each row from the thread that loads it. This includes stores whose slots do not fit
        // and stores that follow a masked one, possibly in an earlier step.
        for (definition, threads, options, bytes) in [
            (&double, 128, &Options::default(), 48 * 1024),
            (&double, 192, &tma, 48 * 1024),
            (&double, 128, &tma, 32 * 1024),
            (&definition(&parallel, DataType::BF16, 32, &[false]), 128, &tma, 48 * 1024),
            (&definition(&parallel, DataType::F32, 128, &[false]), 128, &tma, 48 * 1024),
            (&definition(&parallel, DataType::F16, 64, &[true, false]), 128, &tma, 48 * 1024),
            (&definition(&steps, DataType::F16, 64, &[false, true]), 128, &tma, 48 * 1024),
        ] {
            assert_eq!(plan(definition, threads, options, bytes), (0, vec![], 16));
        }
    }

    #[test]
    fn test_plan_plan_scalar_loads() {
        // Reads single elements at a literal and a runtime position, from a runtime row and with a runtime padding.
        let parameters = [vec![2, 2], vec![], vec![4]]
            .into_iter()
            .zip([KernelParameterAccess::ReadOnly, KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly])
            .map(|(shape, access)| {
                KernelParameter::whole_array(ArrayType::new_static(DataType::U32, shape), access).unwrap()
            })
            .collect();
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let [table, scalar, output] = references.as_slice() else { unreachable!() };
            let context = table.context();
            let position = scalar.read()?;
            let row = ReferenceView::new(table.clone())?.dynamic_index(0, &position)?;
            let zero = context.scalar::<u32>(0)?;
            let start = context.lift(ArrayIrValue::Dimension(DimensionValue::constant(0)?))?;
            let masked = TileLoadOperation::new(vec![1, 1], BoundaryPolicy::Masked)?;
            let loads = [
                context.tile_load(table, [1, 1], &[zero.clone(), zero.clone()], Some(0u32))?,
                context.tile_load(table, [1, 1], &[position.clone(), zero.clone()], Some(0u32))?,
                context.tile_load(&row, [1], std::slice::from_ref(&zero), Some(0u32))?,
                context.bind(masked, vec![], &[table.clone(), start.clone(), start, position])?.remove(0),
            ];
            let mut sum = context.scalar::<u32>(0)?;
            for load in loads {
                sum = sum.add(&load.reshape([])?)?;
            }
            output.write(&sum.broadcast_to([4])?)
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
        let loads = |definition: &KernelDefinition, plan: &Plan| {
            let body = definition.body();
            (0..body.regions().len())
                .flat_map(|index| {
                    let region = body.region_ref(RegionId::new(index)).unwrap();
                    region
                        .instructions()
                        .iter()
                        .filter(|instruction| matches!(instruction.operation(), KernelOperation::TileLoad(_)))
                        .map(|load| plan.scalar_loads.contains(&ValueId::new(region.id(), load.outputs()[0])))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };

        // The runtime row and padding are in shared slots, so all threads must read them before the slots can change.
        // Only a load into shared memory ends with the necessary barrier.
        assert_eq!(loads(&definition, &plan), [true, true, false, false]);

        /// Accumulates one element of the input in each iteration.
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[output(data_type = F32, shape = [])] output: &mut Array,
        ) {
            let tiles = input.tiles([1]).pad(0.0);
            let mut total = 0f32;
            for index in 0..4 {
                total += tiles.load([index]).reshape([]);
            }
            output.store(total);
        }

        // A copy pipeline with two stages already holds the next element in shared memory.
        let definition = sum::definition(&ArrayType::new_static(DataType::F32, [4])).unwrap();
        let kernel = definition.verify().unwrap();
        for stages in [1, 2] {
            let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
            let plan = Plan::new(&kernel, &target, &Options::default(), &schedule).unwrap();
            assert_eq!(plan.pipelines.len(), stages - 1);
            assert_eq!(loads(&definition, &plan), [stages == 1]);
        }
    }

    #[test]
    fn test_plan_loop_resources_launch_allocations() {
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![1],
            boundary: BoundaryPolicy::InBounds,
            indices: vec![MappingExpression::GridCoordinate(0)],
        };
        let output = (ArrayType::new_static(DataType::I64, [2]), KernelParameterAccess::WriteOnly, window);
        let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
        let call = KernelCallOperation::from_windows(grid, vec![output], vec![]).unwrap();
        let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
            let context = references[0].context();
            let mut sum = context.scalar::<i64>(0)?;
            for _ in 0..2 {
                let allocate = TmemOperation::Allocate { rows: 128, columns: 64, data_type: DataType::F32 };
                let allocation = context.bind(Extension(Tmem(allocate)), vec![], &[])?;
                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &allocation)?;
                let state = context.while_loop(
                    2,
                    None,
                    vec![context.scalar::<i64>(0)?, sum],
                    |condition, state| state[0].less_than(&condition.scalar::<i64>(2)?),
                    |body, state| Ok(vec![state[0].add(&body.scalar::<i64>(1)?)?, state[1].add(&state[0])?]),
                )?;
                sum = state[1].clone();
            }
            references[0].write(&sum.reshape([1])?)
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_threads_per_block(128).unwrap();
        let body = definition.body();
        let loops = body
            .entry_region_ref()
            .instructions()
            .iter()
            .filter(|instruction| {
                matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
            })
            .map(|instruction| instruction.regions()[1].index())
            .collect::<Vec<_>>();

        // Separate allocations are released before each loop. One worker holds both of them in all of its programs.
        for (workers, columns) in [(2, 0), (1, 128)] {
            let schedule = KernelSchedule::new().with_persistent_workers(NonZeroUsize::new(workers).unwrap());
            let plan = Plan::new(&kernel, &target, &Options::default(), &schedule).unwrap();
            let resources = plan.loop_resources(&kernel, &target);
            assert_eq!(loops.iter().map(|&region| resources[region].columns).collect::<Vec<_>>(), [columns; 2]);
        }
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
    fn test_l2_prefetch_new() {
        // Each load is legal with masking. Moving a read to the start of the grid point requires a stronger proof.
        let matrix = ArrayType::new_static(DataType::F32, [4, 8]);
        let parameters = vec![
            KernelParameter::whole_array(matrix.clone(), KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(matrix, KernelParameterAccess::ReadWrite).unwrap(),
            KernelParameter::whole_array(ArrayType::scalar(DataType::U32), KernelParameterAccess::ReadOnly).unwrap(),
        ];
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let zero = context.scalar::<u32>(0)?;
            let origin = [zero.clone(), zero.clone()];
            context.tile_load(&references[0], [1, 2], &origin, Some(0f32))?;
            context.tile_load(&references[0], [2, 4], &origin, Some(0f32))?;
            context.tile_load(&references[0], [1, 8], &[context.scalar::<u32>(4)?, zero.clone()], Some(0f32))?;
            context.tile_load(&references[0], [1, 8], &[references[2].read()?, zero], Some(0f32))?;
            context.tile_load(&references[1], [1, 8], &origin, Some(0f32))?;
            Ok(())
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new();
        Plan::new(&kernel, &target, &Options::default(), &schedule).unwrap();
        for (index, expected) in [
            "the L2 prefetch offset and size must be multiples of 16 bytes",
            "an L2 prefetch requires a non-empty contiguous tile",
            "an L2 prefetch cannot read a padded element",
            "an L2 prefetch requires constant tile coordinates",
            "an L2 prefetch requires a complete, contiguous read-only parameter window",
        ]
        .into_iter()
        .enumerate()
        {
            let load = work.entry().load(index).unwrap();
            let plan = Schedule::ordinary(&work).with_prefetch(&load).unwrap();
            let options = Options::default().with_loop_schedule(LoopSchedule::Explicit(plan));
            let Err(Error::Instruction { location, source }) = Plan::new(&kernel, &target, &options, &schedule) else {
                panic!("expected the L2 prefetch of load {index} to fail");
            };
            assert_eq!(location.instruction(), load.instruction());
            let Error::Unsupported { operation, reason } = *source else { panic!() };
            assert_eq!(operation, TILE_LOAD_OPERATION_NAME);
            assert_eq!(reason, expected);
        }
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
    fn test_shared_memory_with_pins_reuses_loops() {
        // A small parent holds a tile across a nested loop. A later top-level loop can reuse both allocations.
        let ring = (ArrayType::new_static(DataType::F32, [8192]), 16);
        let tile = (ArrayType::new_static(DataType::F32, [4]), 16);
        let regions = [
            RegionStorage { buffers: 0..1, children: vec![] },
            RegionStorage { buffers: 1..2, children: vec![RegionId::new(0)] },
            RegionStorage { buffers: 2..3, children: vec![] },
            RegionStorage { buffers: 0..0, children: vec![RegionId::new(1), RegionId::new(2)] },
        ];
        let layout = SharedMemory::with_pins(vec![ring.clone(), tile, ring], 48 * 1024, &regions, &[]).unwrap();
        assert_eq!(layout.bytes, 32_784);
        assert_eq!(layout.offsets, [16, 0, 0]);
    }

    #[test]
    fn test_shared_memory_with_pins() {
        // The two inner loops share a ring. Their parent must avoid it, but the following top-level loop can use both
        // the parent's tile and the first half of the ring.
        let ring = (ArrayType::new_static(DataType::F32, [8]), 16);
        let tile = (ArrayType::new_static(DataType::F32, [4]), 16);
        let buffers = vec![ring.clone(), ring.clone(), tile, ring];
        let regions = [
            RegionStorage { buffers: 0..1, children: vec![] },
            RegionStorage { buffers: 1..2, children: vec![] },
            RegionStorage { buffers: 0..0, children: vec![RegionId::new(0)] },
            RegionStorage { buffers: 2..3, children: vec![RegionId::new(2), RegionId::new(1)] },
            RegionStorage { buffers: 3..4, children: vec![] },
            RegionStorage { buffers: 0..0, children: vec![RegionId::new(3), RegionId::new(4)] },
        ];
        let pins = [(1, 16), (0, 16)];
        let layout = SharedMemory::with_pins(buffers, 48, &regions, &pins).unwrap();
        assert_eq!(layout.offsets, [16, 16, 0, 0]);
        assert_eq!(layout.bytes, 48);

        // Appending a fixed barrier displaces the parent's tile but leaves both pins in place.
        let mut buffers = layout.buffers;
        buffers.push((ArrayType::scalar(DataType::U64), 16));
        let layout = SharedMemory::with_pins(buffers, 64, &regions, &pins).unwrap();
        assert_eq!(layout.offsets, [16, 16, 48, 16, 0]);
        assert_eq!(layout.bytes, 64);
        assert!(matches!(
            SharedMemory::with_pins(layout.buffers, 63, &regions, &pins),
            Err(Error::SharedMemory { required: 64, maximum: 63 }),
        ));
    }

    #[test]
    fn test_shared_memory_with_pins_reuses_gap() {
        let ring = (ArrayType::new_static(DataType::F32, [12]), 16);
        let tile = (ArrayType::new_static(DataType::F32, [4]), 16);
        let buffers = vec![ring.clone(), ring, tile];
        let regions = [RegionStorage { buffers: 0..3, children: vec![] }];

        // The second ring cannot fit before the first. Pinning both leaves the gap for the smaller tile.
        let first = SharedMemory::with_pins(buffers.clone(), 128, &regions, &[(0, 16)]).unwrap();
        let both = SharedMemory::with_pins(buffers, 128, &regions, &[(0, 16), (1, 64)]).unwrap();
        assert_eq!(first.offsets, [16, 64, 112]);
        assert_eq!(both.offsets, [16, 64, 0]);
        assert_eq!(first.bytes, 128);
        assert_eq!(both.bytes, 112);
    }

    #[test]
    fn test_shared_memory_with_pins_aligns_fixed_buffers() {
        // Neither gap before a pinned ring is large enough for the fixed tile at the required alignment. The
        // reservations arrive in reverse order, so the allocator must still check the second ring after the first.
        let ring = (ArrayType::new_static(DataType::F32, [4]), 16);
        let tile = (ArrayType::new_static(DataType::F32, [8]), 128);
        let buffers = vec![ring.clone(), ring, tile];
        let regions = [RegionStorage { buffers: 0..2, children: vec![] }];
        let layout = SharedMemory::with_pins(buffers, 288, &regions, &[(1, 144), (0, 16)]).unwrap();
        assert_eq!(layout.offsets, [16, 144, 256]);
        assert_eq!(layout.alignment, 128);
        assert_eq!(layout.bytes, 288);
    }

    #[test]
    fn test_shared_memory_with_pins_rejects_live_overlap() {
        // An intervening region without its own buffers does not end the lifetime of the outer ring.
        let buffers = vec![(ArrayType::new_static(DataType::F32, [8]), 16); 2];
        let regions = [
            RegionStorage { buffers: 0..1, children: vec![] },
            RegionStorage { buffers: 0..0, children: vec![RegionId::new(0)] },
            RegionStorage { buffers: 1..2, children: vec![RegionId::new(1)] },
        ];
        assert!(matches!(
            SharedMemory::with_pins(buffers.clone(), 64, &regions, &[(0, 16), (1, 0)]),
            Err(Error::Invalid { message })
                if message == "shared memory buffer `1` at bytes `0..32` overlaps live buffer `0` at bytes `16..48`",
        ));

        let layout = SharedMemory::with_pins(buffers, 64, &regions, &[(1, 0)]).unwrap();
        assert_eq!(layout.offsets, [32, 0]);
        assert_eq!(layout.bytes, 64);
    }

    #[test]
    fn test_shared_memory_with_pins_rejects_invalid_offsets() {
        let buffers = vec![(ArrayType::new_static(DataType::F32, [32]), 128)];
        assert!(matches!(
            SharedMemory::with_pins(buffers.clone(), 256, &[], &[(1, 0)]),
            Err(Error::Invalid { message }) if message == "unknown shared memory buffer `1`",
        ));
        assert!(matches!(
            SharedMemory::with_pins(buffers.clone(), 256, &[], &[(0, 0), (0, 128)]),
            Err(Error::Invalid { message }) if message == "shared memory buffer `0` has more than one pinned offset",
        ));
        assert!(matches!(
            SharedMemory::with_pins(buffers.clone(), 256, &[], &[(0, 16)]),
            Err(Error::Invalid { message })
                if message == "shared memory buffer `0` at byte offset 16 requires 128-byte alignment",
        ));
        assert!(matches!(
            SharedMemory::with_pins(buffers.clone(), 255, &[], &[(0, 128)]),
            Err(Error::SharedMemory { required: 256, maximum: 255 }),
        ));
        assert!(matches!(
            SharedMemory::with_pins(buffers, 256, &[], &[(0, usize::MAX - 127)]),
            Err(Error::SharedMemory { required: usize::MAX, maximum: 256 }),
        ));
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
                "atomic update requires a read-write parameter with only atomic accesses".to_owned(),
            ),
        );
    }

    #[test]
    fn test_validate_instruction_atomic_rejects_mixed_updates() {
        // Two programs can reach the same destination in opposite orders. Min and OR need not commute, nor can a
        // portable atomic addition be combined with OR even though the reference effects are identical.
        for first in [Some(AtomicOperation::Min), None] {
            let parameter =
                (ArrayType::scalar(DataType::U32), KernelParameterAccess::ReadWrite, ParameterWindow::WholeArray);
            let grid = Grid::new(vec![GridAxis::parallel(2)]).unwrap();
            let call = KernelCallOperation::from_windows(grid, vec![parameter], vec![]).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let destination = &references[0];
                let context = destination.context();
                let value = context.lift(ArrayIrValue::Array(Array::scalar(1u32)?))?;
                match first {
                    Some(operation) => operation.update(destination, &value)?,
                    None => context.tile_atomic_accumulate(destination, [], &[], &value)?,
                }
                let bits = context.lift(ArrayIrValue::Array(Array::scalar(2u32)?))?;
                AtomicOperation::Or.update(destination, &bits)
            })
            .unwrap();

            let kernel = definition.verify().unwrap();
            let target = Target::new(9, 0).unwrap();
            let result = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default());
            let Err(Error::Instruction { location, source }) = result else { panic!("expected a located error") };
            assert_eq!(location.instruction(), InstructionId::new(definition.body().entry(), 1));
            let Error::Unsupported { operation, reason } = *source else {
                panic!("expected unsupported atomic update")
            };
            assert_eq!(operation, "mosaic_gpu.atomic_or");
            assert_eq!(reason, "atomic updates of parameter 0 must use the same combiner");
        }
    }

    #[test]
    fn test_validate_instruction_atomic_rejects_masked_window() {
        let mapping =
            ParameterWindow::BlockIndices { block_shape: vec![], boundary: BoundaryPolicy::Masked, indices: vec![] };
        let parameters = vec![(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadWrite, mapping)];
        let call = KernelCallOperation::from_windows(Grid::empty(), parameters, vec![]).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let value = references[0].context().lift(ArrayIrValue::Array(Array::scalar(1i32)?))?;
            AtomicOperation::Max.update(&references[0], &value)
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let result = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default());
        let Err(Error::Unsupported { operation, reason }) = result.map_err(Error::into_cause) else {
            panic!("expected unsupported atomic update")
        };
        assert_eq!(operation, "mosaic_gpu.atomic_max");
        assert_eq!(reason, "atomic updates require an in-bounds parameter window");
    }

    #[test]
    fn test_validate_instruction_atomic_ptx_version() {
        let target = Target::new(9, 0).unwrap();
        for (width, block, target, expected) in [
            (4, 2, target.clone().with_ptx_version(8, 0), "8.1"),
            (4, 1, target.clone().with_ptx_version(7, 7), "7.8"),
            (3, 2, target.with_ptx_version(7, 7), "7.8"),
        ] {
            let mapping = ParameterWindow::BlockIndices {
                block_shape: vec![2, block],
                boundary: BoundaryPolicy::InBounds,
                indices: vec![MappingExpression::Constant(0), MappingExpression::Constant(0)],
            };
            let parameters = vec![
                (
                    ArrayType::new_static(DataType::BF16, [2, block]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::WholeArray,
                ),
                (ArrayType::new_static(DataType::BF16, [2, width]), KernelParameterAccess::ReadWrite, mapping),
            ];
            let call = KernelCallOperation::from_windows(Grid::empty(), parameters, vec![]).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                AtomicOperation::Max.update(&references[1], &references[0].read()?)
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let result = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::new());
            let Err(Error::Unsupported { operation, reason }) = result.map_err(Error::into_cause) else {
                panic!("expected unsupported atomic update")
            };
            assert_eq!(operation, "mosaic_gpu.atomic_max");
            assert_eq!(reason, format!("half-precision atomic updates require PTX {expected} or newer"));
        }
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
            ("reference_atomic_add_update", "atomic update requires a global kernel parameter".to_owned()),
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
        let scalars = uniform_scalars(entry, None, false, &HashSet::new(), &HashMap::new(), 32, &BTreeMap::new());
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
        let scalars = uniform_scalars(
            program.entry_region_ref(),
            Some(0),
            false,
            &HashSet::new(),
            &HashMap::new(),
            32,
            &BTreeMap::new(),
        );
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
