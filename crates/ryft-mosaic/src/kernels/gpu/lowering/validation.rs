//! Plans storage, scheduling and native resources for Mosaic GPU kernels and rejects kernels that cannot be compiled.
//!
//! Planning is the first phase of the compiler. It checks the operations, launch dimensions, native buffer layout and
//! source compilation limits of a [`VerifiedKernel`] against a [`Target`], [`Options`] and [`KernelSchedule`]. The
//! result is one immutable plan that contains no MLIR. Admission checks and the compiler report stop at this plan.
//! Compilation passes it to emission, which follows its decisions about storage, loops and native instructions.
//!
//! # Order of Planning
//!
//! `Plan::new` validates the source once. It then tries the [requested implementations](LoopSchedule) in order.
//! Each attempt owns its storage and synchronization decisions. Dotted edges show retries within one attempt.
//!
//! ```text
//!     ┌──────────────────────────────────────────────────────────────┐
//! ┌┄▶ │ 1. Admission        launch and explicit schedule constraints │
//! ┆   │ 2. Launch           parallel programs and native buffers     │
//! ┆   │ 3. Dual Products    optional match for a two-block cluster   │
//! ┆   │ 4. Bodies           loops, tensor memory and storage         │
//! ┆   │ 5. Transfers        TMA copies and shared transports         │
//! ┆   │ 6. Product Schedule optional, replaces the ordinary storage  │ ──▶ plan, if it applies
//! ┆   │ 7. Shared Memory    an aligned offset for each buffer        │ ◀┄┄┐ retry with
//! ┆   │                                                              │ ┄┄┄┘ smaller buffers
//! ┆   │ 8. Barriers         one per stage of a bulk copy pipeline    │
//! ┆   │ 9. Residency        sums and inputs kept in tensor memory    │ ──▶ plan
//! ┆   └──────────────────────────────────────────────────────────────┘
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

use std::cell::OnceCell;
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
    KernelProducers, KernelSchedule, KernelSwapLowering, TileLoadWindowError, VerifiedKernel,
};

use crate::kernels::gpu::lowering::dimensions::validate_dimension;
use crate::kernels::gpu::lowering::dual::{DualProducts, WHOLE_PRODUCT_THREADS};
use crate::kernels::gpu::lowering::memory::{
    BulkStore, contiguous_tile_bytes, descriptor_capacity, plan_bulk_reduction, plan_bulk_stores, plan_tma_copies,
    validate_async_copies, validate_copy, validate_copy_source,
};
use crate::kernels::gpu::lowering::streams::{ACCUMULATORS, ProductStream};
use crate::kernels::gpu::lowering::{
    AtomicUpdate, EntrySchedule, L2Prefetch, LoopLoad, MatrixPlan, Plan, SharedMemory, StoreWindow, arrays,
    element_count, is_whole_reference_transforms, mma, pipeline, quantization, shape, tiles, tmem,
};
use crate::kernels::gpu::operations::{GpuOperation, wgmma_output_type};
use crate::kernels::gpu::quantization::QuantizationOperation;
use crate::kernels::gpu::scheduling::collectives::COLLECTIVE_THREADS;
use crate::kernels::gpu::scheduling::explicit::{OrdinaryChoices, RowRole};
use crate::kernels::gpu::scheduling::{LoopSchedule, LoopWork, ProductSchedule, Schedule};
use crate::kernels::gpu::tmem::{Accumulation, TmemAccess, TmemOperation, sparse_shape};
use crate::kernels::gpu::{
    DEFERRED_STORE_THREADS, Error, Launch, LoopResources, MAXIMUM_COPY_GROUPS, Mma, Options, SPECIALIZED_THREADS,
    Target, WGMMA_MAXIMUM_STAGES,
};

/// One physical implementation under consideration. Each attempt gets a fresh plan. Only the index of the
/// first entry loop can be shared by the two implementations that split work across blocks.
struct Candidate<'a> {
    /// Dimensions checked against the caller's pin before any storage is assigned.
    launch: Launch,

    /// Required decomposition for this attempt, absent for ordinary lowering.
    product: Option<ProductSchedule>,

    /// Producers in the original loop body, indexed only if the two-block recognizer reaches that loop.
    producers: &'a OnceCell<KernelProducers>,

    /// Atomic instructions whose adjacent elements can be paired, independent of the proposed placement.
    paired_atomics: &'a HashSet<InstructionId>,

    /// First unmet requirement of the product matcher, for the report if ordinary lowering succeeds.
    failure: Option<(InstructionId, &'static str)>,
}

// TODO(eaplatanios): Should this be moved next to the `Error` declaration? Are there more instances of code that needs to be moved?
impl Error {
    /// Only an implementation constraint or a resource miss permits another attempt. A failed synchronization
    /// proof, malformed program or invalid request must reach the caller.
    fn can_try_another_launch(&self) -> bool {
        match self {
            Self::Instruction { source, .. } => source.can_try_another_launch(),
            Self::Unsupported { .. } | Self::SharedMemory { .. } => true,
            Self::Invalid { .. }
            | Self::CopyDepth
            | Self::ProducerWarps { .. }
            | Self::Kernel(_)
            | Self::Initialization(_)
            | Self::Type(_)
            | Self::Program(_)
            | Self::Mlir(_)
            | Self::Synchronization(_) => false,
        }
    }
}

// TODO(eaplatanios): Should this be moved next to the `ProductSchedule` declaration? Are there more instances of code that needs to be moved?
impl ProductSchedule {
    /// Derives the launch from the participating warps of the current implementation.
    fn launch(self) -> Result<Launch, Error> {
        match self {
            Self::SingleBlock => Launch::new(SPECIALIZED_THREADS),
            Self::WholeProducts => Launch::new(WHOLE_PRODUCT_THREADS)?.with_blocks_per_cluster(2),
            Self::SplitProducts => Launch::new(COLLECTIVE_THREADS)?.with_blocks_per_cluster(2),
        }
    }
}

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
        let body = kernel.definition().body();
        let logical = kernel.definition().operation();
        let (request, pin) = match options.loop_schedule() {
            LoopSchedule::Explicit(schedule) => (schedule.family(), options.launch().or(schedule.required_launch())),
            request => (request, options.launch()),
        };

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

        let (ordinary, products, alternative) = ordinary_launch(kernel, options)?;
        let mut ordinary = pin.unwrap_or(ordinary);

        // A second warpgroup can store the previous program's output. First plan the ordinary computation
        // with its own warpgroup. An exact launch request still has to match the final physical block.
        let defer = ordinary.threads_per_block() == DEFERRED_STORE_THREADS
            && body
                .entry_region_ref()
                .instructions()
                .iter()
                .any(|instruction| matches!(tmem_operation(instruction), Some(TmemOperation::Allocate { .. })));
        if defer {
            ordinary.threads_per_block = 128;
        }

        let mut atomics = HashMap::new();
        let mut paired_atomics = HashSet::new();
        for (id, instruction) in body.entry_region_ref().instructions_in_closure() {
            validate_instruction(kernel, target, options, id, instruction, &mut atomics, &mut paired_atomics)
                .map_err(|error| error.at_instruction(id, instruction.provenance()))?;
        }

        let producers = OnceCell::new();
        let attempt = |launch, product, failure| {
            let mut candidate =
                Candidate { launch, product, producers: &producers, paired_atomics: &paired_atomics, failure };

            // Selecting only a dynamic grid leaves the pipeline automatic. A kernel hint, including a
            // single stage, takes precedence.
            let dynamic = options
                .loop_schedule()
                .ordinary_choices()
                .is_some_and(|choices| choices.dynamic_grid() && choices.only_grid());
            let infer_rings = product.is_none()
                && (matches!(request, LoopSchedule::Auto) || dynamic)
                && Self::can_use_matrix_maps(options)
                && schedule.pipeline_stages().is_none();
            let ring_limit = if infer_rings { 6 } else { 1 };
            let narrow = target.supports_bulk_copies();
            let result = Self::build(kernel, target, &mut candidate, options, schedule, narrow, ring_limit).and_then(
                |mut plan| {
                    plan.launch_blocks(schedule)?;
                    if product.is_none() && (defer || pin.is_none()) {
                        if let Some(store) = plan.deferred_store.or_else(|| plan.deferred_store(kernel)) {
                            plan.launch.threads_per_block = DEFERRED_STORE_THREADS;
                            plan.deferred_store = Some(store);
                            for columns in plan.matrix.live_columns.values_mut() {
                                *columns *= 2;
                            }
                        } else if defer {
                            return Err(Error::Unsupported {
                                operation: "mosaic_gpu.tmem",
                                reason:
                                    "a second warpgroup requires a product ring and a streamed store on a repeated grid"
                                        .to_owned(),
                            });
                        }
                    }

                    #[cfg(feature = "xla")]
                    if let Some(peers) = &options.peers {
                        peers.validate(kernel, options, schedule, &plan)?;
                    }

                    Ok(plan)
                },
            );

            (result, candidate.failure)
        };

        // The split implementation can share both projections, but needs zero initial sums. Distributing whole
        // products also admits nonzero sums. A one-block pipeline needs neither cross-block communication nor
        // the five-product loop. Keep the scalar path free of speculative plans.
        let mut fallback = None;
        let mut rejected: Option<(ProductSchedule, Error)> = None;
        let parallel = logical.grid().parallel_count().unwrap();
        let limit = Self::worker_limit(options.loop_schedule().ordinary_choices(), schedule);
        let fits_cluster = limit.map_or(parallel, |workers| parallel.min(workers.get())) <= i32::MAX as usize / 2;
        match request {
            LoopSchedule::Products(product) => {
                let launch = product.launch()?;
                if pin.is_some_and(|pin| pin != launch) || options.mma() != Some(Mma::Tmem) {
                    let blocks = launch.blocks_per_cluster();
                    return Err(Error::Invalid {
                        message: format!(
                            "`{:?}` requires `Mma::Tmem`, {} {} per cluster and {} threads per block",
                            request,
                            blocks,
                            if blocks == 1 { "block" } else { "blocks" },
                            launch.threads_per_block(),
                        ),
                    });
                }
                return attempt(launch, Some(*product), None).0;
            }
            LoopSchedule::Auto if products != 0 && !options.has_peers() => {
                for product in
                    [ProductSchedule::SplitProducts, ProductSchedule::WholeProducts, ProductSchedule::SingleBlock]
                {
                    if product != ProductSchedule::SingleBlock && products < 5 {
                        continue;
                    }

                    let launch = product.launch()?;
                    if pin.is_some_and(|pin| pin != launch) || launch.blocks_per_cluster() == 2 && !fits_cluster {
                        continue;
                    }

                    let (result, failure) = attempt(launch, Some(product), None);
                    match result {
                        Ok(mut plan) => {
                            plan.rejected_schedule = rejected.map(|(choice, error)| format!("{choice:?}: {error}"));
                            return Ok(plan);
                        }
                        Err(error) if error.can_try_another_launch() => {
                            if rejected.is_none() {
                                fallback = failure;
                                rejected = Some((product, error));
                            }
                        }
                        Err(error) => return Err(error),
                    }
                }
            }
            LoopSchedule::Auto | LoopSchedule::Ordinary => {}
            LoopSchedule::Explicit(_) => unreachable!(),
        }

        let result = attempt(ordinary, None, fallback).0;

        // More warps can preclude a one-warp instruction or a required copy pipeline. Splitting an accumulator
        // across two blocks can reduce its column requirements. Preserve the first diagnostic if both layouts fail.
        if let Err(error) = &result
            && error.can_try_another_launch()
            && pin.is_none()
            && !options.has_peers()
            && let Some(launch) = alternative
            && (launch.blocks_per_cluster() == 1 || fits_cluster)
        {
            match attempt(launch, None, fallback).0 {
                Ok(mut plan) => {
                    let reason = if launch.blocks_per_cluster() == 2 {
                        format!("one block: {error}")
                    } else {
                        format!("{} threads: {error}", ordinary.threads_per_block())
                    };
                    plan.rejected_schedule = Some(reason);
                    return Ok(plan);
                }
                Err(second) if !second.can_try_another_launch() => return Err(second),
                Err(_) => {}
            }
        }

        let mut plan = match result {
            // A pin can admit a product schedule and rule out the ordinary launch. Diagnose the budget that
            // excluded the matching schedule instead of asking for a different number of threads.
            Err(error) if error.can_try_another_launch() && !matches!(error, Error::SharedMemory { .. }) => {
                return Err(match rejected {
                    Some((_, capacity @ Error::SharedMemory { .. })) => capacity,
                    _ => error,
                });
            }
            result => result?,
        };

        if fallback.is_none() {
            plan.rejected_schedule = rejected.map(|(choice, error)| format!("{choice:?}: {error}"));
        }

        match plan.automatic_stream(kernel, target, options, schedule)? {
            Some(Ok(stream)) => return Ok(stream),
            Some(Err(reason)) => {
                plan.rejected_schedule.get_or_insert(format!("product stream: {reason}"));
            }
            None => {}
        }

        Ok(plan)
    }

    /// Plans a [`ProductStream`] on a dynamic grid that can replace the deferred store of this plan. Returns `None`
    /// if this plan has no deferred store or if the request or the target rules out a stream from the start. Returns
    /// the reason if the compiler tried a stream and must keep this plan instead.
    ///
    /// The gain of a stream over a deferred store has only been measured with products of ragged groups on compute
    /// capability 10.0. Dense products showed no measurable difference. A stream must therefore keep the number of
    /// stages and the asynchronous stores of this plan.
    fn automatic_stream<Extension: KernelExtension + Into<GpuOperation>>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<Option<Result<Self, String>>, Error> {
        let request = options.loop_schedule();
        let dynamic = matches!(request, LoopSchedule::Auto)
            || request.ordinary_choices().is_some_and(|choices| choices.dynamic_grid() && choices.only_grid());
        if !dynamic
            || target.compute_capability() != (10, 0)
            || self.launch.blocks_per_cluster() != 2
            || self.deferred_store.is_none()
            || !self.benefits_from_claims(target, options, schedule)
        {
            return Ok(None);
        }

        let launch = Launch::new(SPECIALIZED_THREADS)?.with_blocks_per_cluster(2)?;
        let dynamic = Schedule::ordinary(&LoopWork::new(kernel)?).with_dynamic_grid()?;
        let options = options.clone().with_launch(launch).with_loop_schedule(dynamic);
        match Self::new(kernel, target, &options, schedule) {
            Ok(plan) if plan.matrix.stores.is_empty() => Ok(Some(Err("no asynchronous stores".to_owned()))),
            Ok(plan) if plan.pipeline_stages() < self.pipeline_stages() => {
                Ok(Some(Err(format!("only {} stages fit in shared memory", plan.pipeline_stages()))))
            }
            Ok(plan) => Ok(Some(Ok(plan))),
            Err(error) if error.can_try_another_launch() => Ok(Some(Err(error.to_string()))),
            Err(error) => Err(error),
        }
    }

    /// Returns whether the compiler may select a dynamic grid to overlap the stores of one program with the next one.
    ///
    /// In dense products, claiming work cost more than it saved at 64 programs. The smallest measured grid to benefit
    /// from overlapping stores across programs had 256, with either one or two blocks.
    fn benefits_from_claims(&self, target: &Target, options: &Options, schedule: &KernelSchedule) -> bool {
        self.parallel_count >= 256
            && options.launch().is_none()
            && schedule.persistent_workers().is_none()
            && !self.matrix.stores.is_empty()
            && self.product_rings.values().any(Result::is_ok)
            && OrdinaryChoices::validate_dynamic_grid(target, self.launch).is_ok()
    }

    /// Runs every planning step in the order of the module documentation.
    ///
    ///   1. After the common instruction checks in [`Self::new`], validate the requested placement and dimensions.
    ///   2. The launch size, buffer types and buffer index of each parameter follow from the kernel's call.
    ///   3. [`DualProducts::new`] checks how the chosen two-block schedule distributes the products of its loop.
    ///   4. [`Self::plan_body`] plans the loops, copy pipelines, tensor memory, storage and transports.
    ///   5. [`plan_tma_copies`] assigns descriptors to explicit copies and [`Self::share_transports`] merges equal
    ///      transports.
    ///   6. [`DualProducts::assign`] or [`Self::plan_product_pipeline`] can replace the ordinary storage. Tile loads
    ///      that must run ahead and products that need such a schedule are rejected if neither supplies it.
    ///   7. [`Self::plan_transfers`] tries to gather rows directly into their destination or load an image window.
    ///      Otherwise [`SharedMemory::with_pins`] places the ordinary buffers with the fallbacks listed below.
    ///   8. Bulk copy pipelines reserve one transaction barrier per stage. Without room for them, the kernel first
    ///      gives up the stores of [`Self::plan_product_stores`]. If the barriers still do not fit, a pipeline uses
    ///      ordinary copy groups or triggers the second attempt described under `narrow`.
    ///   9. [`Placement::plan_residency`](crate::kernels::gpu::lowering::placement::Placement::plan_residency) keeps
    ///      sums and inputs in tensor memory across iterations. It needs the final channel split.
    ///  10. [Launch allocations](Self::plan_launch_allocations) can serve several programs. An automatic dynamic
    ///      grid also needs a deferred store and room for its cancellation response in the final layout.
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
    ///   | Shorten inferred product rings   | One stage of lookahead in loops without a stage hint                  |
    ///   | [`Self::release_packed_inputs`]  | Extra packed copies of invariant inputs, which each issue packs again |
    ///   | [`Self::split_product`]          | Wide products, which become several narrower ones                     |
    ///   | [`Self::partition_sum`]          | One block per program. Blocks repeat read-only work for their columns |
    ///   | Replan without narrow rows       | Lookahead for tiles that can only use a bulk transfer                 |
    ///
    /// The first four release optional storage, so they must not cost an extra split. A sum is partitioned only after
    /// its products cannot become any narrower.
    ///
    /// # Parameters
    ///
    ///   - `narrow`: Whether loops can prefetch tiles that require bulk transfers, either because their rows are
    ///     too narrow for ordinary copy groups or because two blocks share a program. If the rings or barriers do
    ///     not fit, this function calls itself with `false`. Removing a load can change the loop's table lookup
    ///     and carry storage.
    ///   - `ring_limit`: Maximum number of inferred stages for explicit tensor memory products. Replanning with a
    ///     smaller limit recomputes the owners of any shared transfers and releases the barriers of abandoned rings.
    fn build<Extension: KernelExtension + Into<GpuOperation>>(
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        candidate: &mut Candidate<'_>,
        options: &Options,
        schedule: &KernelSchedule,
        narrow: bool,
        ring_limit: usize,
    ) -> Result<Self, Error> {
        let body = kernel.definition().body();
        let logical = kernel.definition().operation();
        let launch = candidate.launch;
        let threads = launch.threads_per_block();
        if let LoopSchedule::Explicit(explicit) = options.loop_schedule() {
            explicit.validate(kernel, target, launch)?;
        }

        if options.mma() == Some(Mma::Wgmma) {
            target.validate_wgmma(launch, schedule, None)?;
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
            launch,
            storage: Vec::new(),
            counted_loops: HashMap::new(),
            loop_limits: HashMap::new(),
            scalar_loads: HashSet::new(),
            paired_atomics: candidate.paired_atomics.clone(),
            pipelines: HashMap::new(),
            product_rings: BTreeMap::new(),
            wgmma_pairs: BTreeMap::new(),
            entry: EntrySchedule::Ordinary,
            choices: options.loop_schedule().ordinary_choices().cloned().unwrap_or_default(),
            l2_prefetches: Vec::new(),
            grid_claim: None,
            stream: None,
            stream_storage: None,
            deferred_store: None,
            pair_barriers: None,
            product_fallback: candidate.failure,
            rejected_schedule: None,
            pipeline_barriers: None,
            transfers: Default::default(),
            pipeline_loads: HashMap::new(),
            default_stages: schedule
                .pipeline_stages()
                .map_or(if candidate.product.is_some() { 2 } else { 1 }, NonZeroUsize::get),
            accumulators: HashMap::new(),
            buffer_types,
            buffer_indices,
            shared_memory: SharedMemory::default(),
            grid_extents: logical.grid().static_extents().unwrap(),
            parallel_count: logical.grid().parallel_count().unwrap(),
            channel_groups: None,
            tma_copies: Vec::new(),
            pointwise_stores: None,
            partitioned_store: None,
            bulk_stores: if options.has_peers() { HashMap::new() } else { plan_bulk_stores(kernel, target, launch) },
            instruction_scratch: Vec::new(),
            uses_tmem: false,
            matrix: MatrixPlan::default(),
            producers: threads,
        };

        if launch.programs_per_cluster() > 1 {
            target.require_ptx("kernel_call", "synchronizing independent block pairs", (8, 0))?;

            // Idle pairs in the last cluster would skip the signal before the selected store.
            if plan.choices.launch_store().is_some() {
                return Err(Error::Invalid {
                    message: "dependent launches require one program per cluster".to_owned(),
                });
            }
        }

        if let Some(product @ (ProductSchedule::WholeProducts | ProductSchedule::SplitProducts)) = candidate.product {
            match DualProducts::new(kernel, &plan, options, product, candidate.producers) {
                Ok(Some(products)) => plan.entry = EntrySchedule::Dual(Box::new(products)),
                missed => {
                    plan.product_fallback = missed.err();
                    candidate.failure = plan.product_fallback;
                    return Err(plan.schedule_error(kernel, &LoopSchedule::Products(product)));
                }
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

        // A bulk store needs the whole tile in shared memory. Keep ordinary stores when the tile cannot fit
        // or the write must use assigned warps.
        let maximum = schedule.maximum_scratch_bytes().unwrap_or(usize::MAX).min(target.maximum_shared_memory_bytes());
        plan.bulk_stores.retain(|id, store| {
            matches!(store, BulkStore::Copy(bytes) if *bytes <= maximum) && !plan.choices.rows().contains_key(id)
        });

        if !plan.choices.prefetches().is_empty() {
            let starts = pipeline::capture_starts(body.entry_region_ref(), None);
            for &id in plan.choices.prefetches() {
                plan.l2_prefetches.push(L2Prefetch::new(kernel, target, id, &starts)?);
            }
        }

        let (reusable, inferred) = plan.plan_body(kernel, target, options, schedule, narrow, ring_limit)?;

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
        if plan.uses_tmem && ProductStream::applies(launch) {
            plan.plan_launch_allocations(kernel);
            plan.stream = Some(ProductStream::new(kernel, &plan)?);

            // The global matrices are stored by rows, so copies that alternate between the column groups read them in
            // longer runs. The products of a stream wait for these copies more than for anything else.
            for copies in plan.matrix.transfers.values_mut() {
                *copies = copies.map(pipeline::MatrixCopy::interleave);
            }
        }
        plan.reserve_product_rings();

        // A managed tensor sum can be partitioned by channel after placement. Its writer has to apply the block's
        // channel offset and suppress duplicate stores of the unpartitioned results.
        let specialized = plan.specialized() || plan.matrix.placement.reserved_columns() != 0;

        // A fused product can absorb an addition or a conversion. Each strip must instead reach the assigned warps and
        // publish only its final result, with every thread free to join the publication barrier.
        for (&id, role) in plan.choices.rows() {
            let instruction = body.instruction(id)?;
            if matches!(instruction.operation(), KernelOperation::AsyncCopy(_) | KernelOperation::Wait(_)) {
                continue;
            }

            // Writes and atomic updates consume an array after the destination and any tile indices.
            if instruction.outputs().is_empty() {
                let position = match instruction.operation() {
                    KernelOperation::TileStore(store) => store.block_shape().len() + 1,
                    _ => 1,
                };
                let input = ValueId::new(id.region(), instruction.inputs()[position]);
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

        if let EntrySchedule::Dual(products) = plan.entry {
            // Assignment replaces the ordinary buffers. Reattach the schedule once it owns the new allocation.
            plan.entry = EntrySchedule::Ordinary;
            products.assign(kernel, &mut plan, maximum)?;
            plan.entry = EntrySchedule::Dual(products);
        } else if candidate.product == Some(ProductSchedule::SingleBlock) && plan.specialized() {
            plan.plan_product_pipeline(kernel, maximum, options)?;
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

        if let Some(product) = candidate.product
            && !plan.pairs_products()
        {
            candidate.failure = plan.product_fallback;
            return Err(plan.schedule_error(kernel, &LoopSchedule::Products(product)));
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
            if !options.tma() && plan.copy_depth(schedule).get() > MAXIMUM_COPY_GROUPS {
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

        // A smaller ring can change the owner of both transfers, so start again with fresh storage. Keep a
        // diagnostic for a ring that matched the loop but could not fit even two stages.
        let shorten = |plan: &Self, candidate: &mut Candidate<'_>| -> Result<Self, Error> {
            let mut next = Self::build(kernel, target, candidate, options, schedule, narrow, inferred - 1)?;
            for (&id, ring) in &plan.product_rings {
                if ring.is_ok() {
                    next.product_rings.entry(id).or_insert(Err("the shared memory budget cannot hold two stages"));
                }
            }
            Ok(next)
        };

        // Try the fallbacks in the order of the function's documentation. Each guard changes the plan when it succeeds,
        // so the next iteration computes the layout of smaller buffers.
        let mut reduction = if options.has_peers() {
            None
        } else {
            plan_bulk_reduction(kernel, target, &plan).filter(|(id, ..)| !plan.choices.rows().contains_key(id))
        };
        plan.plan_product_stores(kernel, options);
        let grid_claim = || (ArrayType::new_static(DataType::U64, [3]), 16);

        // Without two stages there is no stream. Report the missing memory instead of the missing ring.
        let minimum = if plan.stream.is_some() { 2 } else { 1 };
        loop {
            let scratch = plan.instruction_scratch.iter().flat_map(|(id, types)| {
                // Start each buffer of a TMA transfer on a full swizzle period. This alignment also covers the 512-byte
                // period of the 64-byte swizzle on the right of a sparse product. The barriers of a product ring follow
                // its two destinations and need no such alignment.
                let staged = plan.matrix.transfers.contains_key(id) || plan.matrix.stores.contains_key(id);
                let sparse =
                    tmem_instruction(body.instruction(*id).unwrap()).is_some_and(|(operation, _)| operation.sparse());
                types.iter().enumerate().map(move |(index, r#type)| {
                    // A sparse product whose left input is in tensor memory stages only its right input.
                    let swizzled = staged && index < 2 || sparse && index + 1 == types.len();
                    let alignment = if swizzled { pipeline::MATRIX_ALIGNMENT } else { 256 };
                    (r#type.clone(), alignment)
                })
            });
            let buffers = plan.storage.iter().map(|(id, array)| {
                let tma = plan.tma_copies.iter().any(|copy| copy.destination() == *id)
                    || reduction.is_some_and(|(_, source, _)| source == *id);
                (array.clone(), if tma { 128 } else { 16 })
            });

            // Each block of an independent pair owns two alternating barriers and a generation counter. These
            // and the cancellation response with its completion barrier stay live across the entire launch. A stream
            // keeps its responses together with its other barriers.
            let paired = launch.programs_per_cluster() > 1;
            let dynamic = plan.choices.dynamic_grid() && plan.stream.is_none();
            let scratch = scratch
                .chain(paired.then(|| (ArrayType::new_static(DataType::U64, [4]), 16)))
                .chain(plan.stream.as_ref().map(|stream| (stream.storage(), 16)))
                .chain(dynamic.then(grid_claim));
            let buffers = buffers.chain(scratch).collect::<Vec<_>>();

            // A gather eliminates its individual rows. If neither layout fits, report the smaller requirement.
            let mut required = None;
            if Self::can_use_matrix_maps(options) {
                match plan.plan_transfers(kernel, target, &buffers, reduction.is_some(), maximum) {
                    Ok(true) => break,
                    Ok(false) => {}
                    Err(Error::SharedMemory { required: bytes, .. }) => required = Some(bytes),
                    Err(error) => return Err(error),
                }
            }

            match SharedMemory::with_pins(buffers, maximum, &regions, &pins) {
                // An optional transfer must not force an extra split or displace a packed input. The stores go first,
                // because their slots take far more memory than the alignment of the reduction.
                Err(Error::SharedMemory { .. }) if inferred > 3 && !plan.matrix.stores.is_empty() => {
                    return shorten(&plan, candidate);
                }
                Err(Error::SharedMemory { .. }) if plan.release_product_stores() => continue,
                Err(Error::SharedMemory { .. }) if reduction.take().is_some() => continue,
                Err(Error::SharedMemory { .. }) if inferred > minimum => return shorten(&plan, candidate),
                Err(Error::SharedMemory { .. }) if plan.release_packed_inputs() => continue,
                Err(Error::SharedMemory { .. }) if plan.split_product() => continue,
                Err(Error::SharedMemory { .. }) if plan.partition_sum(kernel).is_some() => continue,
                Err(Error::SharedMemory { .. }) if plan.pipelines.values().any(pipeline::Pipeline::requires_bulk) => {
                    return Self::build(kernel, target, candidate, options, schedule, false, ring_limit);
                }
                Err(Error::SharedMemory { required: bytes, .. }) => {
                    return Err(Error::SharedMemory {
                        required: required.map_or(bytes, |native| bytes.min(native)),
                        maximum,
                    });
                }
                layout => {
                    plan.shared_memory = layout?;
                    let count = plan.shared_memory.buffers.len();
                    if paired {
                        plan.pair_barriers = Some(count - usize::from(dynamic) - 1);
                    }
                    if plan.stream.is_some() {
                        plan.stream_storage = Some(count - 1);
                    }
                    if dynamic {
                        plan.grid_claim = Some(count - 1);
                    }
                }
            }

            // Splitting channels can leave gaps between rows. Reserve barriers only for the final contiguous transfers,
            // and fall back to ordinary copy groups if the barriers would exceed the budget. Sibling loops share
            // barrier slots in the same way as their buffers.
            let stages = RegionStorage::place(&regions, 0, |region, offset| {
                if target.supports_bulk_copies()
                    && let Some(pipeline) = plan.pipelines.get_mut(&region)
                    && pipeline.bulk_bytes(threads).is_some()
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
                    Err(Error::SharedMemory { .. }) if inferred > 3 && !plan.matrix.stores.is_empty() => {
                        return shorten(&plan, candidate);
                    }
                    Err(Error::SharedMemory { .. }) if plan.release_product_stores() => continue,
                    Err(Error::SharedMemory { .. })
                        if inferred > 1 && plan.pipelines.values().any(pipeline::Pipeline::requires_bulk) =>
                    {
                        return shorten(&plan, candidate);
                    }
                    Err(Error::SharedMemory { .. }) => {}
                    Err(error) => return Err(error),
                }
            }

            break;
        }

        if (!options.tma() || !plan.matrix.prefetches.is_empty())
            && plan.copy_depth(schedule).get() > MAXIMUM_COPY_GROUPS
        {
            return Err(Error::CopyDepth);
        }

        // Without a dedicated copy warp, the schedule can choose how many warps issue the copies of a matrix prefetch.
        if !plan.matrix.prefetches.is_empty()
            && !plan.specialized()
            && let Some(warps) = schedule.producer_warps()
        {
            plan.producers = match warps.get() {
                count @ 1..=3 => 32 * count as u32,
                requested => return Err(Error::ProducerWarps { requested }),
            };
        }

        // Neither narrow tiles nor clustered pipelines can fall back to ordinary copy groups.
        if plan.pipelines.values().any(|pipeline| {
            pipeline.requires_bulk() && (plan.pipeline_barriers.is_none() || pipeline.bulk_bytes(threads).is_none())
        }) {
            return Self::build(kernel, target, candidate, options, schedule, false, ring_limit);
        }

        plan.matrix.placement.plan_residency(kernel, plan.channel_groups)?;

        if let Some((id, _, reduction)) = reduction {
            plan.bulk_stores.insert(id, BulkStore::Add(reduction));
        }

        let automatic = matches!(options.loop_schedule(), LoopSchedule::Auto)
            && plan.benefits_from_claims(target, options, schedule);
        if (automatic || plan.repeats_programs(schedule) || plan.stream.is_some())
            && let Some(columns) = plan.plan_launch_allocations(kernel)
        {
            // A single accumulator has the same width on every visit. Only claim work if the store can run
            // ahead and the response fits without shortening a ring or giving up any transfers.
            if automatic && let Some(store) = plan.deferred_store(kernel) {
                let mut buffers = plan.shared_memory.buffers.clone();
                buffers.push(grid_claim());
                match SharedMemory::with_pins(buffers, maximum, &regions, &pins) {
                    Ok(layout) => {
                        plan.grid_claim = Some(plan.shared_memory.buffers.len());
                        plan.shared_memory = layout;
                        plan.deferred_store = Some(store);
                    }
                    Err(Error::SharedMemory { .. }) => {}
                    Err(error) => return Err(error),
                }
            }

            if plan.repeats_programs(schedule) || plan.stream.is_some() {
                // The allocations stay live in every loop, including those after their release instructions.
                let count = body.regions().len();
                let columns = if plan.stream.is_some() { ACCUMULATORS * columns } else { columns };
                plan.matrix.live_columns.extend((0..count).map(|region| (RegionId::new(region), columns)));
            } else {
                plan.matrix.launch_allocations.clear();
            }
        }

        // A bulk row exchange needs one receive barrier per block. Clusters with several pairs already have
        // space for it. For a single pair, add it last so that it cannot displace another transfer or a stage.
        if launch.blocks_per_cluster() == 2
            && plan.uses_tmem
            && !plan.pairs_products()
            && body.entry_region_ref().instructions_in_closure().any(|(id, instruction)| {
                let loads_rows = matches!(
                    tmem_instruction(instruction),
                    Some((TmemOperation::Load | TmemOperation::LoadReduce { .. }, _)),
                );
                if !loads_rows && !plan.matrix.placement.contains(id) {
                    return false;
                }

                instruction.outputs().iter().any(|&output| {
                    let value = ValueId::new(id.region(), output);
                    let Ok(slot) = plan.storage.binary_search_by_key(&value, |(id, _)| *id) else { return false };

                    // A replicated scale tile already contains every row in both blocks.
                    let source = ValueId::new(id.region(), instruction.inputs()[0]);
                    !loads_rows
                        || !plan.matrix.holds_scales(source, plan.storage[slot].1.data_type())
                        || plan.matrix.scale_copy(source).partitions_rows()
                })
            })
        {
            let mut buffers = plan.shared_memory.buffers.clone();
            buffers.push((ArrayType::scalar(DataType::U64), 16));
            match SharedMemory::with_pins(buffers, maximum, &regions, &pins) {
                Ok(layout) => {
                    plan.pair_barriers = Some(plan.shared_memory.buffers.len());
                    plan.shared_memory = layout;
                }
                Err(Error::SharedMemory { .. }) => {}
                Err(error) => return Err(error),
            }
        }

        Ok(plan)
    }

    /// Matrix transfers are optional even when explicit copies require TMA. Peer bodies must use the addresses
    /// resolved on the device, so keep their ordinary loads and stores.
    fn can_use_matrix_maps(options: &Options) -> bool {
        options.tma() && !options.has_peers()
    }

    /// Selects the tensor memory loads that stream their result to global memory with TMA and reserves their slots.
    ///
    /// The load must read an `F32` matrix with 128 rows per block and have a [direct](MatrixPlan::direct) result with
    /// 16-bit elements that replaces every row of its window. The threads must not access the window themselves before
    /// the load. The program must have exactly the 128 threads that load the rows, because they all join the barriers
    /// between the slabs. These are all threads of a block or the store warps of a [stream](Plan::stream). The first
    /// load owns the slots that all of them share. There are two slots, or one if no tile has a second slab.
    fn plan_product_stores<Extension: KernelExtension + Into<GpuOperation>>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        options: &Options,
    ) {
        if !Self::can_use_matrix_maps(options) || self.launch.threads_per_block() != 128 && self.stream.is_none() {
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
            let rows = 128 * self.launch.blocks_per_program() as usize;
            if matrix.data_type() == DataType::F32
                && matrix.dimension(0).value() == Some(rows)
                && !self.matrix.store_windows.contains_key(&result)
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

    /// Shares entry allocations across programs of a block, saving the barriers of an allocation and release
    /// per program. Returns their total width if all can stay live together.
    fn plan_launch_allocations<Extension: KernelExtension + Into<GpuOperation>>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
    ) -> Option<usize> {
        if self.matrix.columns.is_empty() || self.matrix.placement.has_products() {
            return None;
        }

        let entry = kernel.definition().body().entry_region_ref();
        let mut allocations = Vec::new();
        let mut columns = 0;
        for (id, instruction) in entry.instructions_in_closure() {
            match tmem_operation(instruction) {
                Some(TmemOperation::Allocate { .. } | TmemOperation::AllocateInput { .. }) => {
                    let value = ValueId::new(id.region(), instruction.outputs()[0]);
                    columns += self.matrix.columns.get(&value)?;
                    if id.region() != entry.id() || columns > 512 {
                        return None;
                    }
                    allocations.push((id, value));
                }
                Some(TmemOperation::AllocateScales { .. } | TmemOperation::AllocateSparseMetadata { .. }) => {
                    return None;
                }
                _ => (),
            }
        }

        self.matrix.launch_allocations = allocations;
        Some(columns)
    }

    /// Returns the output that a second warpgroup can store while the first computes the next program.
    ///
    /// Each program starts a new sum in one of two equal ranges of tensor columns. The launch owns both
    /// ranges, and the store slabs and product ring already have separate slots in [`Self::instruction_scratch`].
    /// A verified grid with only parallel axes has disjoint mutable windows. The sole output is write-only,
    /// so a later program cannot observe a delayed write or alias its destination through an input.
    ///
    /// A ragged tile can cross a group boundary. Its second loop replaces rows of this same tile and must
    /// finish the full store first. A runtime trip count lets emission skip the drain on interior tiles.
    fn deferred_store<Extension: KernelExtension + Into<GpuOperation>>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
    ) -> Option<InstructionId> {
        let definition = kernel.definition();
        let call = definition.operation();
        let entry = definition.body().entry_region_ref();
        let [(allocation, owner)] = self.matrix.launch_allocations.as_slice() else { return None };
        let (&load, slab) = self.matrix.stores.first_key_value()?;
        if self.launch.threads_per_block() != 128
            || self.launch.programs_per_cluster() != 1
            || call.grid().axes().iter().any(|axis| axis.execution() != GridExecution::Parallel)
            || self.matrix.stores.len() != 1
            || self.matrix.columns[owner] > 256
            || !self.matrix.store_operations.is_empty()
            || !self.pipelines.is_empty()
            || !self.choices.only_grid()
        {
            return None;
        }

        for (index, parameter) in call.parameters().iter().enumerate() {
            let access = if index == slab.parameter() {
                KernelParameterAccess::WriteOnly
            } else {
                KernelParameterAccess::ReadOnly
            };
            if parameter.access() != access {
                return None;
            }
        }

        // Verification has already proved disjoint windows for all parallel programs that perform
        // non-atomic writes, including traversals whose coordinates required enumeration.
        // A write-only window can be read after its first write. Check all reads, including those in the
        // bodies and conditions of loops, before moving that write past the rest of this program.
        for (id, instruction) in entry.instructions_in_closure() {
            if matches!(
                instruction.operation(),
                KernelOperation::TileLoad(_) | KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_))
            ) {
                let input = ValueId::new(id.region(), instruction.inputs()[0]);
                let source = pipeline::source_parameter(definition, input)?;
                if call.parameters().get(source)?.access() != KernelParameterAccess::ReadOnly {
                    return None;
                }
            }
        }

        // Product rings account for the complete contents of their bodies and any peeled first issue. The
        // only other permitted effects are the full write, the optional masked replacement and the release.
        let mut pending = Some(entry);
        while let Some(region) = pending.take() {
            let outer = region.id() == entry.id();
            let mut product = false;
            let mut loaded = false;
            let mut stored = false;
            for (index, instruction) in region.instructions().iter().enumerate() {
                let id = InstructionId::new(region.id(), index);
                if id == *allocation || self.leads_product_ring(id) {
                    continue;
                }

                if let Some(Ok(ring)) = self.product_rings.get(&id) {
                    if product || !ring.initializes() {
                        return None;
                    }
                    product = true;
                    continue;
                }

                match instruction.operation() {
                    KernelOperation::Portable(ArrayIrOperation::While(_)) if outer && stored && pending.is_none() => {
                        let body = instruction.regions()[1];
                        self.loop_limits.get(&body)?;
                        pending = Some(region.with_id(body).ok()?);
                    }
                    KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_))
                        if outer && loaded && !stored && instruction.inputs()[0] == slab.input().atom() =>
                    {
                        stored = true;
                    }
                    KernelOperation::MaskedStore(_) if !outer && loaded && !stored => {
                        let output = ValueId::new(region.id(), instruction.inputs()[0]);
                        if pipeline::source_parameter(definition, output)? != slab.parameter() {
                            return None;
                        }
                        stored = true;
                    }
                    KernelOperation::Extension(_) => match tmem_operation(instruction)? {
                        TmemOperation::Load if product && !loaded => {
                            if outer {
                                if id != load {
                                    return None;
                                }
                            } else {
                                let result = ValueId::new(region.id(), instruction.outputs()[0]);
                                let StoreWindow::Masked(_) = self.matrix.store_windows.get(&result)? else {
                                    return None;
                                };
                            }
                            loaded = true;
                        }
                        TmemOperation::Release if outer && loaded => (),
                        _ => return None,
                    },
                    KernelOperation::Portable(ArrayIrOperation::Array(
                        ArrayOperation::Dot(_) | ArrayOperation::Reduce(_),
                    )) => return None,
                    operation if read_only(operation) => (),
                    _ => return None,
                }
            }

            if !stored {
                return None;
            }
        }

        Some(load)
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
            if self.pipeline_barriers.is_some() && pipeline.bulk_bytes(self.launch.threads_per_block()).is_some() {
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

    /// Limits the number of explicit copy groups each thread can leave pending. A pair splitting a pointwise
    /// store can issue both inputs before its first wait, which publishes all outstanding groups to both blocks.
    pub(crate) fn copy_depth(&self, schedule: &KernelSchedule) -> NonZeroUsize {
        schedule.buffering_depth().unwrap_or_else(|| {
            if self.partitioned_store.is_some() { NonZeroUsize::new(2).unwrap() } else { NonZeroUsize::MIN }
        })
    }

    /// Returns whether the schedule dedicates one warp to asynchronous transfers.
    pub(crate) fn has_copy_warp(&self, groups: usize) -> bool {
        self.choices.copy_warp()
            || self.entry.dual().is_some_and(|products| products.has_copy_warp())
            || self.specialized() && (groups > 0 || self.pipeline_stages() > 0)
    }

    /// Returns whether a single block uses separate computation, matrix and copy warps.
    pub(super) fn specialized(&self) -> bool {
        self.uses_tmem && self.launch.threads_per_block() == SPECIALIZED_THREADS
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
    pub(crate) fn pipeline_copy(&self, id: InstructionId) -> &'static str {
        if self.pipeline_loads[&id] == LoopLoad::Index {
            "index table"
        } else if self.pipeline_loads[&id] == LoopLoad::Matrix {
            "cp.async.bulk.tensor"
        } else if self.entry.pipeline().is_some()
            || self.pipeline_barriers.is_some()
                && self.pipelines[&id.region()].bulk_bytes(self.launch.threads_per_block()).is_some()
        {
            "cp.async.bulk"
        } else {
            "cp.async"
        }
    }

    /// Returns whether one bulk transfer supplies the read result to both blocks of the pair.
    pub(crate) fn multicasts_scales(&self, result: ValueId) -> bool {
        self.matrix.multicast_scales.contains_key(&result)
    }

    /// Returns the snapshots that use copy groups even when TMA handles explicit copies.
    pub(crate) fn prefetches(&self) -> &HashSet<ValueId> {
        &self.matrix.prefetches
    }

    /// Returns whether this instruction drains pending copy groups. The compiler report uses the answer to bound the
    /// number of outstanding groups.
    ///
    /// Native instructions and nested regions start with no pending groups. In a two-block program, a barrier
    /// protecting a shared read or write drains earlier groups before the blocks rendezvous. A store forwarded from
    /// a tensor memory load and an operation overlapping a matrix product can skip their barriers only immediately
    /// after a native instruction, when the groups are already empty.
    pub(crate) fn drains_copy_groups<Extension: KernelExtension>(
        &self,
        id: InstructionId,
        instruction: &Instruction<KernelOperation<Extension>>,
    ) -> bool {
        if !instruction.regions().is_empty()
            || matches!(instruction.operation(), KernelOperation::Extension(_))
            || self.matrix.placement.contains(id)
        {
            return true;
        }

        if self.launch.blocks_per_program() == 1 || matches!(instruction.operation(), KernelOperation::AsyncCopy(_)) {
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

    /// Returns the physical grid size, rounding up to a whole cluster even for an empty grid. Persistent workers
    /// count logical programs, so an independent pair can be idle in the final cluster. Both the flattened program
    /// index and the physical block index must fit in a signed 32-bit coordinate.
    pub(super) fn launch_blocks(&self, schedule: &KernelSchedule) -> Result<usize, Error> {
        let workers = self.persistent_workers(schedule).map_or(self.parallel_count, NonZeroUsize::get);
        let clusters = workers.max(1).div_ceil(self.launch.programs_per_cluster() as usize);
        let blocks = self.launch.blocks_per_cluster() as usize;
        if self.parallel_count > i32::MAX as usize || clusters > i32::MAX as usize / blocks {
            return Err(Error::Invalid {
                message: "flattened grid exceeds the native launch dimension range".to_owned(),
            });
        }

        Ok(clusters * blocks)
    }

    /// Returns the upper bound used by candidate selection and the final launch. Grid cancellation requires all
    /// clusters to be scheduled and dependent launches signal once per grid before the final store.
    fn worker_limit(choices: Option<&OrdinaryChoices>, schedule: &KernelSchedule) -> Option<NonZeroUsize> {
        if choices.is_some_and(|choices| choices.launch_store().is_some() || choices.dynamic_grid()) {
            return None;
        }
        schedule.persistent_workers()
    }

    /// Returns the worker count when the bound shortens the launch.
    pub(crate) fn persistent_workers(&self, schedule: &KernelSchedule) -> Option<NonZeroUsize> {
        Self::worker_limit(Some(&self.choices), schedule).filter(|workers| workers.get() < self.parallel_count)
    }

    /// Returns whether one block can run several programs. They share its tensor memory allocations, because native
    /// widths cannot increase within a block even after a release.
    pub(super) fn repeats_programs(&self, schedule: &KernelSchedule) -> bool {
        (self.grid_claim.is_some() || self.choices.dynamic_grid())
            && self.parallel_count > self.launch.programs_per_cluster() as usize
            || self.persistent_workers(schedule).is_some()
    }

    /// Returns whether `region` is the loop body matched by a collective schedule. Only that body executes with the
    /// collective product and row instructions.
    pub(super) fn is_collective_body(&self, region: RegionId) -> bool {
        self.entry.dual().is_some_and(|products| products.is_collective() && products.body() == region)
    }

    /// Plans every region and returns the loops whose local allocations may share storage once the last reader and any
    /// outstanding copies have finished. The second result is the deepest inferred product ring, or zero if none.
    ///
    /// The first pass over the instructions registers the tensor memory products and collects the loops, because later
    /// decisions about a region depend on its callers. The second pass bounds each loop and plans its copy pipeline. It
    /// also decides whether every tile load in the loop must run ahead. Tensor memory is then allocated across all
    /// regions.
    ///
    /// The final pass visits each region and decides which arrays need storage. An array gets no allocation of its own
    /// if it is skipped by [`omitted_storage`], deferred by [`deferred_depths`] or [`Self::defer_window_copies`],
    /// is a uniform scalar according to [`uniform_scalars`] or updates a carry found by [`plan_accumulators`]. The
    /// same pass charges instructions and literal elements against [`Options::maximum_instructions`] and validates
    /// the native requirements of each instruction.
    ///
    /// A loop can lend its storage to a sibling if it has a single caller and either drains a copy pipeline or
    /// contains only [`read_only`] operations and synchronous writes.
    fn plan_body<Extension: KernelExtension + Into<GpuOperation>>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
        narrow: bool,
        ring_limit: usize,
    ) -> Result<(HashSet<RegionId>, usize), Error> {
        let launch = self.launch;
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
                self.product_rows(target, id)
                    .and_then(|rows| self.matrix.placement.add(id, operation, &inputs, rows, collective))
                    .map_err(|error| error.at_instruction(id, instruction.provenance()))?;
                self.uses_tmem = true;
            }

            if let KernelOperation::Extension(extension) = instruction.operation()
                && extension.clone().into() == GpuOperation::BlockScaledMatmul
            {
                let region = body.region_ref(id.region())?;
                let inputs = [0, 1, 2, 3].map(|index| array_type(region, instruction.inputs()[index]));
                self.product_rows(target, id)
                    .and_then(|rows| self.matrix.placement.add_scaled(id, options, &inputs, rows))
                    .map_err(|error| error.at_instruction(id, instruction.provenance()))?;
                self.uses_tmem = true;
            }

            if let Some((operation, access)) = tmem_instruction(instruction) {
                tmem::admit(target, launch).map_err(|error| error.at_instruction(id, instruction.provenance()))?;
                if operation.accumulation().is_some() {
                    let region = body.region_ref(id.region())?;
                    validate_tmem_product(target, region, instruction.inputs(), operation, access)
                        .map_err(|error| error.at_instruction(id, instruction.provenance()))?;
                }
                self.uses_tmem = true;

                if launch.blocks_per_program() == 2 && operation.block_scaled() {
                    self.matrix.partitioned.insert(ValueId::new(id.region(), instruction.inputs()[2]));
                    let destination = instruction.inputs()[operation.destination_index()];
                    if half_rows(body.region_ref(id.region())?, destination, launch) {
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
        let matrix_pairs = if Self::can_use_matrix_maps(options) && self.uses_tmem {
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

        // Each hinted product ring may need a distinct pair of descriptors. An inferred ring cannot take the
        // last pair from a later loop whose loads must run ahead.
        let mut reserved = loops.iter().filter(|(_, _, hint, _)| hint.is_some_and(|depth| depth.get() > 1)).count();

        // A loop chooses its depth independently of its parent. Where callers share a region, even one explicit
        // request makes lookahead mandatory. A later caller using the kernel default cannot relax that requirement.
        let mut counted = vec![None; body.regions().len()];
        let mut requests = vec![None; body.regions().len()];
        let mut parent = None;
        let mut captures = Vec::new();
        let mut reusable = HashSet::new();
        let mut inferred = 0;
        for &(id, instruction, hint, ref bounds) in &loops {
            let stages =
                hint.or(options.loop_schedule().copy_stages(id)).map_or(self.default_stages, |stages| stages.get());
            if stages > 1 {
                reserved -= usize::from(hint.is_some());
                for nested in instruction.regions() {
                    *requests[nested.index()].get_or_insert(false) |= hint.is_some();
                }
            }

            let region = instruction.regions()[1];
            let exclusive = uses[region.index()] == 1;
            if exclusive && bounds.as_ref().is_some_and(|(_, range, _)| range.len() > 1) {
                self.matrix.placement.plan_packed_inputs(body.region_ref(region)?);
            }

            // Inference only applies to the two matrix copies of a proven product ring. A miss must not request
            // ordinary lookahead or report an ignored hint that the caller never supplied.
            let infer = ring_limit > 1 && hint.is_none() && exclusive && matrix_pairs > 0;
            let depth = if infer { ring_limit } else { stages };
            let budget = infer.then(|| {
                schedule.maximum_scratch_bytes().unwrap_or(usize::MAX).min(target.maximum_shared_memory_bytes())
            });
            let capacity = if infer { matrix_pairs.saturating_sub(reserved) } else { matrix_pairs };

            // A product ring credits the input barrier of cluster rank zero. Ordinary matrix copies instead
            // complete in each block and publish the tiles to its partner.
            let ring = depth > 1
                && launch.programs_per_cluster() == 1
                && self.plan_product_ring(kernel, options, id, depth, exclusive, capacity, budget);
            if infer {
                if ring {
                    inferred = inferred.max(self.product_rings[&id].unwrap().stages());
                } else {
                    self.product_rings.remove(&id);
                }
            }

            // A pair can leave future bulk transactions in flight at a rendezvous. It must drain ordinary
            // copy groups before publishing shared writes, so those groups cannot run ahead.
            let mut bounds = bounds.clone();
            if stages > 1 && !ring && exclusive && (launch.blocks_per_program() == 1 || narrow) {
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
                    narrow.then_some(launch),
                    &mut self.pipeline_loads,
                ) {
                    if let Some(required) = options.loop_schedule().copy_stages(id)
                        && pipeline.stages() < required.get()
                    {
                        return Err(Error::Invalid {
                            message: format!("the requested ring of {required} stages exceeds the proven trip count"),
                        }
                        .at_instruction(id, instruction.provenance()));
                    }

                    bounds = Some((pipeline.counter(), pipeline.range(), pipeline.limit()));
                    self.pipelines.insert(region, pipeline);
                }
            }

            // An ordinary store publishes its writes and joins all readers of its source before returning. The
            // destination belongs to the caller, so only the temporary used to compute the value is reusable.
            let pipelined = self.pipelines.contains_key(&region);
            let synchronous = |instruction: &Instruction<KernelOperation<Extension>>| match instruction.operation() {
                KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)) => true,
                KernelOperation::TileStore(store) => !store.is_atomic(),
                operation => read_only(operation),
            };

            if exclusive && (pipelined || body.region(region)?.instructions().iter().all(synchronous)) {
                reusable.insert(region);
            }

            // A pipeline carries its own runtime limit. Any other loop without a limit requires an exact `I64` range,
            // and a body with several callers cannot rely on the registers of one of them.
            let Some((position, range, limit)) = &bounds else { continue };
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
            unreleased = plan_tensor_allocations(
                kernel,
                target,
                launch,
                repeated,
                &uses,
                &self.counted_loops,
                &mut self.matrix,
            )?;

            if let [(id, instruction, _, _)] = loops.as_slice()
                && launch.blocks_per_program() == 1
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

            plan_matrix_parameters(
                kernel,
                launch,
                &mut self.matrix,
                self.choices.rows().is_empty(),
                Self::can_use_matrix_maps(options),
            );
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
                launch.threads_per_block(),
                self.choices.rows(),
            );

            if self.uses_tmem {
                self.plan_masked_stores(kernel, region, &scalars, &mut depths);
            }

            let mut skip_storage = omitted_storage(kernel, region, loop_body, &scalars);
            if region.id() == body.entry() && self.choices.rows().is_empty() {
                self.defer_window_copies(kernel, options, &mut skip_storage, &mut depths);
            }
            if matrix_pairs > 0 && !self.pipelines.contains_key(&region.id()) {
                let counter = body_loops[region_index]
                    .filter(|_| uses[region_index] == 1)
                    .and_then(|owner| loops[owner].3.as_ref())
                    .map(|(position, range, _)| (*position, range.clone()));
                self.plan_matrix_transfers(kernel, launch, region, counter, matrix_pairs, &mut skip_storage);
            }

            let plan_tiles = self.uses_tmem && launch.blocks_per_program() == 1;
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
                let uniform = OnceCell::new();
                plan_tensor_memory(
                    region,
                    launch,
                    &self.matrix,
                    &scalars,
                    &depths,
                    |value| {
                        launch.blocks_per_program() == 1 && scalars[value.index()]
                            || uniform.get_or_init(|| uniform_tmem_inputs(kernel, region, induction))[value.index()]
                    },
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

            let first_buffer = self.storage.len();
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

            let buffers = first_buffer..self.storage.len();
            let first_scratch = self.instruction_scratch.len();
            for (index, instruction) in region.instructions().iter().enumerate() {
                let id = InstructionId::new(region.id(), index);
                self.plan_instruction(region, id, target, options, schedule, &mut work)
                    .map_err(|error| error.at_instruction(id, instruction.provenance()))?;
            }

            // Only the entry and a loop body with a single caller have one known enclosing group limit.
            if self.instruction_scratch.len() - first_scratch >= 2
                && (region.id() == body.entry() || updates)
                && body_loops[region_index]
                    .and_then(|owner| loops[owner].2)
                    .map_or(self.default_stages, NonZeroUsize::get)
                    > 1
            {
                self.plan_wgmma_pairs(region, options, buffers, first_scratch);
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

        Ok((reusable, inferred))
    }

    /// Reads windows directly in the threads that write the corresponding outputs, including at the boundary of
    /// a padded tile. A pointwise kernel can also evaluate the expressions between those reads and writes in
    /// registers. Otherwise only adjacent copies qualify, e.g., when publishing a sequence of slices to a peer.
    fn defer_window_copies<Extension: KernelExtension + Into<GpuOperation>>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        options: &Options,
        skip: &mut [bool],
        depths: &mut [u8],
    ) {
        let definition = kernel.definition();
        let entry = definition.body().entry_region_ref();
        let parameter = |reference| {
            let position = entry.input_ids().iter().position(|&input| input == reference)?;
            definition.operation().parameters().get(position)
        };

        // Markers around a computation leave its storage unchanged. A marker inside it must still prevent a
        // deferred read or expression from moving past the timestamp.
        let instructions = entry.instructions();
        let computation = |instruction: &Instruction<KernelOperation<Extension>>| {
            !matches!(instruction.operation(), KernelOperation::Extension(operation)
                if matches!(GpuOperation::for_lowering(operation), Ok(GpuOperation::Trace { .. })))
        };
        let Some(first) = instructions.iter().position(computation) else { return };
        let last = instructions.iter().rposition(computation).unwrap();
        let mut instructions = &instructions[first..=last];

        // Both blocks can read their own completed copies in the expression that writes the output. Keep
        // the original storage if any read precedes the last wait, e.g., a snapshot before a second copy.
        let paired = self.launch.blocks_per_program() == 2;
        if paired {
            let Some(wait) = instructions.iter().rposition(|row| matches!(row.operation(), KernelOperation::Wait(_)))
            else {
                return;
            };
            if !instructions[..wait].iter().all(|row| {
                matches!(
                    row.operation(),
                    KernelOperation::Scratch(_) | KernelOperation::AsyncCopy(_) | KernelOperation::Wait(_)
                )
            }) {
                return;
            }
            instructions = &instructions[wait + 1..];
        }

        // A terminal write can update a window in place. Each thread reads its own elements before replacing them.
        // An earlier write could overwrite values that a deferred read still needs.
        let is_write = |instruction: &Instruction<KernelOperation<Extension>>| {
            matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)))
        };
        let updated = match instructions {
            [prefix @ .., value, write]
                if is_write(write)
                    && matches!(value.operation(), KernelOperation::Portable(ArrayIrOperation::Array(_)))
                    && value.outputs() == &write.inputs()[1..]
                    && !prefix.iter().any(is_write) =>
            {
                Some(write.inputs()[0])
            }
            _ => None,
        };

        // An in-place update by the leader could race a read by its partner. Only a single write to a
        // distinct output may consume the copied tiles. The prefix can introduce only scratch references.
        if paired
            && updated.and_then(parameter).is_none_or(|output| output.access() != KernelParameterAccess::WriteOnly)
        {
            return;
        }

        let whole = |reference, access, transforms: &[ArrayReferenceTransform]| {
            let Some(parameter) = parameter(reference) else {
                return paired && access == KernelParameterAccess::ReadOnly && transforms.is_empty();
            };
            (parameter.access() == access
                || (updated == Some(reference) && parameter.access() == KernelParameterAccess::ReadWrite))
                && is_whole_reference_transforms(transforms, parameter.mapping().block_shape())
        };

        // A thread may read an element several times, as in `x * x + x`, but must never repeat a computed expression.
        if !options.has_peers()
            && instructions.iter().all(|instruction| {
                let inputs = instruction.inputs();
                match instruction.operation() {
                    KernelOperation::Portable(ArrayIrOperation::ReferenceRead(read)) => {
                        whole(inputs[0], KernelParameterAccess::ReadOnly, read.transforms())
                    }
                    KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(write)) => {
                        whole(inputs[0], KernelParameterAccess::WriteOnly, write.transforms())
                    }
                    KernelOperation::Portable(ArrayIrOperation::Array(operation))
                        if arrays::is_pointwise(operation) =>
                    {
                        let output = array_type(entry, instruction.outputs()[0]);
                        inputs.iter().all(|&input| {
                            let input = array_type(entry, input);
                            input.shape() == output.shape() || input.rank() == 0
                        })
                    }
                    KernelOperation::Portable(ArrayIrOperation::Array(
                        ArrayOperation::Reshape(_) | ArrayOperation::Iota(_) | ArrayOperation::Zero(_),
                    )) => true,
                    _ => false,
                }
            })
        {
            let counts = atom_use_counts(entry);
            for instruction in instructions {
                let [output] = instruction.outputs() else { continue };
                if matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_))) {
                    skip[output.index()] = true;
                } else if counts[output.index()] == 1 {
                    // A scalar may be broadcast to every thread. Defer its address, but evaluate arithmetic once.
                    if array_type(entry, *output).rank() != 0
                        || matches!(
                            instruction.operation(),
                            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reshape(_)))
                        )
                    {
                        depths[output.index()] = deferred_depth(instruction.inputs(), depths);
                    }
                }
            }

            // A bulk store needs its source in shared memory. Its producers still run in registers.
            for id in self.bulk_stores.keys() {
                let source = entry.instructions()[id.index()].inputs()[1].index();
                skip[source] = false;
                depths[source] = 0;
            }

            // Evaluate two terminal expressions together, e.g., a primal and its tangent. Both destinations must
            // be independent complete windows so that every thread can compute both results before either write.
            let destination = |instruction: &Instruction<KernelOperation<Extension>>| {
                let KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(write)) = instruction.operation() else {
                    return None;
                };
                let &[reference, value] = instruction.inputs() else { return None };
                let output = parameter(reference)?;
                let shape = output.r#type().static_shape()?;
                (write.transforms().is_empty()
                    && output.access() == KernelParameterAccess::WriteOnly
                    && counts[reference.index()] == 1
                    && depths[value.index()] > 0
                    && output.mapping().has_complete_tiles(definition.operation().grid(), shape.dimensions()))
                .then_some(output.mapping().block_shape())
            };

            // Share a complete store across both blocks when each half fills whole rounds of the block.
            if paired
                && let Some(write) = instructions.last()
                && let Some(shape) = destination(write)
                && element_count(shape).is_multiple_of(2 * self.launch.threads_per_block() as usize)
            {
                self.partitioned_store = Some(InstructionId::new(entry.id(), last));
            } else if let [.., left, right] = instructions
                && let Some(shape) = destination(left)
                && destination(right) == Some(shape)
                && self.choices.launch_store().is_none()
            {
                self.pointwise_stores = Some(InstructionId::new(entry.id(), last - 1));
            }
            return;
        }

        if paired {
            return;
        }

        let mut uses = None;
        for (index, pair) in entry.instructions().windows(2).enumerate() {
            let [read, write] = pair else { unreachable!() };
            let KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_)) = read.operation() else {
                continue;
            };
            let KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)) = write.operation() else {
                continue;
            };

            let value = read.outputs()[0];
            // Keep the batched matrix loads for dynamically indexed inputs.
            if read.inputs().len() == 1
                && write.inputs()[1] == value
                && parameter(read.inputs()[0]).is_some_and(|input| input.access() == KernelParameterAccess::ReadOnly)
                && parameter(write.inputs()[0])
                    .is_some_and(|output| output.access() == KernelParameterAccess::WriteOnly)
                && !self.bulk_stores.contains_key(&InstructionId::new(entry.id(), index + 1))
                && uses.get_or_insert_with(|| atom_use_counts(entry))[value.index()] == 1
            {
                skip[value.index()] = true;
            }
        }
    }

    /// Checks the physical participants and returns the logical row count of a managed tensor memory product.
    ///
    /// [`DualProducts`] accounts for every product in its loop body. Each has 128 rows, whether a block computes the
    /// whole product or the blocks split those rows. Outside that body, each block contributes 128 rows.
    fn product_rows(&self, target: &Target, id: InstructionId) -> Result<usize, Error> {
        if self.entry.dual().is_some_and(|products| products.body() == id.region()) {
            tmem::admit_target(target)?;
            Ok(128)
        } else {
            tmem::admit(target, self.launch)?;
            Ok(128 * self.launch.blocks_per_program() as usize)
        }
    }

    /// Finds masked stores that can write the rows of an accumulator without a shared copy, e.g., in a loop that
    /// replaces the end of a tile.
    ///
    /// The store must follow a tensor memory load and its conversion to `F16` or `BF16`. Neither result can have other
    /// uses and the store must select a complete parameter window. The mask broadcasts a `[rows, 1]` array along the
    /// columns, because one thread then loads the row and decides whether to write it. [`MatrixPlan::direct`] maps the
    /// loaded array, the converted array and the broadcast mask to the reference, and [`MatrixPlan::store_windows`] holds
    /// the input of the broadcast.
    fn plan_masked_stores<Extension: KernelExtension + Into<GpuOperation>>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        scalars: &[bool],
        depths: &mut [u8],
    ) {
        let instructions = region.instructions();
        if !instructions
            .iter()
            .any(|instruction| matches!(instruction.operation(), KernelOperation::MaskedStore(_)))
        {
            return;
        }

        let uses = atom_use_counts(region);
        let producers = region.region().instruction_by_output();
        for (index, window) in instructions.windows(3).enumerate() {
            let [load, convert, store] = window else { unreachable!() };
            let (&[destination, value, mask], &[loaded], &[converted]) =
                (&store.inputs()[..3.min(store.inputs().len())], load.outputs(), convert.outputs())
            else {
                continue;
            };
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
                && let Some(source) = producers[mask.index()].filter(|&source| source < index)
                && let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Broadcast(operation))) =
                    instructions[source].operation()
                && operation.output_axes() == [0, 1]
                && let &[row_mask] = instructions[source].inputs()
                && let [Some(rows), Some(tile)] = [row_mask, loaded].map(|atom| array_type(region, atom).static_shape())
                && rows.dimensions() == [tile.dimensions()[0], 1]
                && let Some(position) =
                    pipeline::source_parameter(kernel.definition(), ValueId::new(region.id(), destination))
                && is_complete_window(kernel, position, KernelParameterAccess::WriteOnly)
            {
                for atom in [loaded, converted, mask] {
                    self.matrix.direct.insert(ValueId::new(region.id(), atom), destination);
                }
                self.matrix.store_windows.insert(ValueId::new(region.id(), loaded), StoreWindow::Masked(row_mask));

                // Compare the thread's row number with a scalar in a register. Neither input then borrows shared
                // storage that could have been overwritten between the comparison and the tensor memory load.
                if self.choices.rows().is_empty()
                    && uses[row_mask.index()] == 1
                    && let Some(compare) = producers[row_mask.index()]
                    && let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Compare(_))) =
                        instructions[compare].operation()
                    && let &[left, right] = instructions[compare].inputs()
                {
                    let (row, bound) = if scalars[left.index()] { (right, left) } else { (left, right) };
                    if scalars[bound.index()]
                        && uses[row.index()] == 1
                        && let Some(index) = producers[row.index()]
                        && let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Iota(iota))) =
                            instructions[index].operation()
                        && iota.dimension() == 0
                    {
                        depths[row.index()] = 1;
                        depths[row_mask.index()] = 2;
                    }
                }
            }
        }
    }

    /// Finds single elements of read-only parameters that every thread can read into a register.
    /// An index can be a scalar, a one-element window reshaped to a scalar or the initial counter of a copy pipeline.
    ///
    /// A tile load must select a single element of a read-only parameter and all its consumers must reshape the result to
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
        let scalar = |consumer: &Instruction<KernelOperation<Extension>>| {
            matches!(
                consumer.operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reshape(_))),
            ) && array_type(region, consumer.outputs()[0]).rank() == 0
        };
        for instruction in region.instructions() {
            if let KernelOperation::Portable(ArrayIrOperation::ReferenceRead(read)) = instruction.operation() {
                let output = instruction.outputs()[0];
                if region.id() == definition.body().entry()
                    && read.transforms().is_empty()
                    && array_type(region, output).element_count().ok().flatten() == Some(1)
                    && pipeline::source_parameter(definition, ValueId::new(region.id(), instruction.inputs()[0]))
                        .and_then(|parameter| definition.references().parameter(parameter))
                        .is_some_and(|parameter| parameter.access() == KernelParameterAccess::ReadOnly)
                    && !region.output_ids().contains(&output)
                    && region.instructions().iter().filter(|row| row.inputs().contains(&output)).all(|row| {
                        match row.operation() {
                            // The induction variable stays in a register. Another carry of the same scalar
                            // may need a snapshot in shared memory.
                            KernelOperation::Portable(ArrayIrOperation::While(_)) => {
                                self.pipelines.get(&row.regions()[1]).is_some_and(|pipeline| {
                                    let counter = pipeline.counter();
                                    pipeline.runtime_start()
                                        && row.inputs()[counter] == output
                                        && row.inputs().iter().filter(|&&input| input == output).count() == 1
                                })
                            }
                            KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(dimension)) => {
                                !dimension.requires_runtime_assertion()
                            }
                            _ => scalar(row),
                        }
                    })
                {
                    self.scalar_loads.insert(ValueId::new(region.id(), output));
                }
                continue;
            }

            let KernelOperation::TileLoad(load) = instruction.operation() else { continue };
            let output = instruction.outputs()[0];
            let padding = load.block_shape().len() + 1;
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
        let launch = self.launch;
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
            target.validate_wgmma(launch, schedule, Some(operation.name()))?;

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
                {
                    if !tmem::supports_tmem(target) || !bounded_e4m3(region, instruction.inputs()[0]) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "conversion to `F8E4M3FN` requires a tensor memory target and an `F32` input \
                                     clamped to [-448, 448]"
                                .to_owned(),
                        });
                    }

                    target.require_ptx(operation.name(), "`cvt.rn.satfinite.e4m3x2.f32`", (7, 8))?;
                }

                let transport = match (options.mma(), operation) {
                    (Some(Mma::Warp), ArrayOperation::Dot(operation)) => {
                        mma::validate_warp(launch, operation, &inputs, &output)?;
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
                GpuOperation::Exchange(_) if options.peers.is_some() => {}
                GpuOperation::Exchange(_) => {
                    return Err(Error::Unsupported {
                        operation: "mosaic_gpu.exchange",
                        reason: "an exchange point requires a verified peer protocol".into(),
                    });
                }
                GpuOperation::Trace { .. } => {
                    // Every marker must execute exactly once in program order with the entire block present.
                    if launch.blocks_per_cluster() != 1
                        || options.has_peers()
                        || !self.choices.only_grid()
                        || self.specialized()
                        || !self.pipelines.is_empty()
                        || self.product_rings.values().any(Result::is_ok)
                    {
                        return Err(Error::Unsupported {
                            operation: "mosaic_gpu.trace",
                            reason: "trace events require an ordinary single-block schedule without peer transfers or \
                                     pipelined loops"
                                .into(),
                        });
                    }
                }
                GpuOperation::Swizzle { .. } => {}
                GpuOperation::Atomic(_) | GpuOperation::Tmem(_) | GpuOperation::TmemAccess(_) => {}
                GpuOperation::Quantization(operation) => {
                    if matches!(
                        operation,
                        QuantizationOperation::Nvfp4Quantize { .. }
                            | QuantizationOperation::Nvfp4QuantizeWithMaximum(_)
                            | QuantizationOperation::Mxfp8Quantize
                    ) && !launch.threads_per_block().is_multiple_of(32)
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
                    if !launch.threads_per_block().is_multiple_of(32) {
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
                    validate_nvfp4(target, launch, native, &left, &output)?;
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
        if !target.supports_bulk_copies() {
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

            if !reservations.is_empty() && previous != owners[index] {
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
            | DataType::F8E5M3FNU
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
/// The native conversion saturates on overflow, whereas an ordinary cast to `F8E4M3FN` produces NaN. A `clamp` lowers
/// to the same maximum followed by a minimum as the explicit pair, including for NaN inputs.
fn bounded_e4m3<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    input: AtomId,
) -> bool {
    let producer = |value| {
        let instruction = region.instructions().iter().find(|op| op.outputs() == [value])?;
        let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = instruction.operation() else {
            return None;
        };
        Some((operation, instruction.inputs()))
    };
    let bounds = match producer(input) {
        Some((ArrayOperation::Clamp(_), &[lower, _, upper])) => [lower, upper],
        Some((ArrayOperation::Min(_), &[source, upper])) => {
            let Some((ArrayOperation::Max(_), &[_, lower])) = producer(source) else { return false };
            [lower, upper]
        }
        _ => return false,
    };

    let [Some(lower), Some(upper)] = bounds.map(|bound| -> Option<f32> {
        let ArrayIrValue::Array(value) = region.atoms()[bound.index()].as_constant()? else { return None };
        value.concretize().ok()
    }) else {
        return false;
    };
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
        KernelOperation::Portable(ArrayIrOperation::Concatenate(concat))
            if !operation.effects().classes().contains(EffectClass::OrderedAssertion) =>
        {
            // The verified extent equals the sum of the input extents. Only the arrays reach the lowering.
            let region = definition.body().region_ref(instruction_id.region())?;
            let (_, inputs) = instruction.inputs().split_last().unwrap();
            let inputs = inputs.iter().map(|&input| array_type(region, input)).collect::<Vec<_>>();
            let output = array_type(region, instruction.outputs()[0]);
            arrays::validate(&ArrayOperation::Concatenate(concat.clone().into()), &inputs, &output)?;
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
            let native = GpuOperation::for_lowering(extension)?;

            // The pinned LLVM intrinsics spell the scale group size as `.block16` or `.block32` for both explicit
            // tensor memory products and products whose storage the compiler assigns.
            if native == GpuOperation::BlockScaledMatmul
                || matches!(native, GpuOperation::Tmem(product) if product.block_scaled())
                || matches!(native, GpuOperation::TmemAccess(access) if access.operation().block_scaled())
            {
                target.require_ptx(native.name(), "`tcgen05.mma` with an explicit scale block size", (8, 8))?;
            }

            if let GpuOperation::Trace { .. } = native {
                target.require_ptx(native.name(), "`%globaltimer`", (3, 1))?;

                // Qualification excludes overlapping non-atomic writes by parallel programs. An in-bounds mapping
                // gives each program its complete log, including when a counted loop captures the reference.
                let input = ValueId::new(instruction_id.region(), instruction.inputs()[0]);
                let parameter = pipeline::source_parameter(definition, input)
                    .and_then(|index| definition.operation().parameters().get(index));
                if !parameter.is_some_and(|parameter| {
                    parameter.access() == KernelParameterAccess::ReadWrite
                        && parameter.mapping().boundary_policy() == BoundaryPolicy::InBounds
                }) {
                    return Err(Error::Unsupported {
                        operation: native.name(),
                        reason: "trace events require an in-bounds window of a read-write kernel parameter".into(),
                    });
                }
            }

            if let GpuOperation::Atomic(combiner) = native {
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
                    // widths. Even row strides preserve that alignment in every row of every program. A warp
                    // role assigns individual elements, so its neighbors need not belong to the same thread.
                    let choices = options.loop_schedule().ordinary_choices();
                    if half
                        && !choices.is_some_and(|choices| choices.rows().contains_key(&instruction_id))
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
///     loop body. An unused result can also borrow an unchanged scalar in a register inside a loop body.
///     A loop can take over an input that is a private array with no other use. Only results of array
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
                        let unused_scalar = scalars[input.index()] && uses[output.index()] == 0;
                        skip_storage[output.index()] =
                            (unchanged && (!loop_body || unused_scalar)) || owned[input.index()];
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

/// Returns whether each block of the program owns only 64 rows of the tensor memory accumulator `atom`.
fn half_rows<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    atom: AtomId,
    launch: Launch,
) -> bool {
    let r#type = region.atoms()[atom.index()].r#type();
    let rows = r#type.referent().and_then(|array| array.dimension(0).value());
    rows == Some(64 * launch.blocks_per_program() as usize)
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
fn validate_nvfp4(
    target: &Target,
    launch: Launch,
    native: GpuOperation,
    left: &ArrayType,
    output: &ArrayType,
) -> Result<(), Error> {
    if !matches!(target.compute_capability(), (12, 0) | (12, 1)) || launch.threads_per_block() != 32 {
        return Err(Error::Unsupported {
            operation: native.name(),
            reason: "native block scaled warp MMA requires compute capability 12.0 or 12.1 and exactly 32 threads \
                     per block"
                .to_owned(),
        });
    }

    // The block-scaled instruction debuted with SM 120. The SM 121 target name followed in PTX 8.8.
    let minimum = if target.compute_capability() == (12, 1) { (8, 8) } else { (8, 7) };
    target.require_ptx(native.name(), "native block scaled warp MMA on this target", minimum)?;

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

/// Returns a tensor memory instruction and its optional column selections.
pub(super) fn tmem_instruction<Extension: KernelExtension + Into<GpuOperation>>(
    instruction: &Instruction<KernelOperation<Extension>>,
) -> Option<(TmemOperation, Option<TmemAccess>)> {
    let KernelOperation::Extension(extension) = instruction.operation() else { return None };
    match extension.clone().into() {
        GpuOperation::Tmem(operation) => Some((operation, None)),
        GpuOperation::TmemAccess(access) => Some((access.operation(), Some(access))),
        _ => None,
    }
}

/// Returns the tensor memory operation only if it acts on whole allocations. Product pipelines derive the address
/// and width from the allocation and cannot substitute it for a slice.
pub(super) fn tmem_operation<Extension: KernelExtension + Into<GpuOperation>>(
    instruction: &Instruction<KernelOperation<Extension>>,
) -> Option<TmemOperation> {
    let (operation, None) = tmem_instruction(instruction)? else { return None };
    Some(operation)
}

/// Checks the target against the product's input and scale formats. The right matrix is always an array, even
/// when the left operand occupies selected columns in tensor memory. Packed matrices store two elements per byte.
/// A sparse product uses twice as many logical elements for each scale.
fn validate_tmem_product<Extension: KernelExtension>(
    target: &Target,
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    inputs: &[AtomId],
    operation: TmemOperation,
    access: Option<TmemAccess>,
) -> Result<(), Error> {
    let right = array_type(region, inputs[1]);
    tmem::admit_product(target, right.data_type())?;
    if operation.block_scaled() && right.data_type() == DataType::U8 {
        let scales = region.atoms()[inputs[2].index()].r#type();
        let scales = scales.referent().unwrap();
        let blocks = access
            .and_then(|access| access.slice(2))
            .map_or_else(|| scales.dimension(1).value().unwrap(), |slice| usize::from(slice.columns()));
        let bytes = right.dimension(1).value().unwrap();
        if operation.sparse() {
            // A selector addresses a single element on compute capability 10.7 and a packed pair otherwise.
            let index = operation.destination_index() - 1;
            let metadata = region.atoms()[inputs[index].index()].r#type();
            let metadata = metadata.referent().unwrap();
            let positions = access
                .and_then(|access| access.slice(index))
                .map_or_else(|| sparse_shape(metadata).unwrap()[1], |slice| usize::from(slice.columns()));
            let individual = target.compute_capability() == (10, 7);
            let required = if individual { 2 * bytes } else { bytes };
            if positions != required {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: if individual {
                        "sparse FP4 products on compute capability 10.7 require 2:4 selectors".to_owned()
                    } else {
                        "sparse FP4 products outside compute capability 10.7 require 4:8 selectors".to_owned()
                    },
                });
            }
        }

        let long = bytes / blocks == if operation.sparse() { 32 } else { 16 };
        if target.compute_capability() != (10, 7)
            && (scales.data_type() == DataType::F8E5M3FNU || scales.data_type() == DataType::F8E4M3FN && long)
        {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: "packed matrix products with `F8E5M3FNU` scales or `F8E4M3FN` scales per 32 elements \
                         (64 for sparse products) require compute capability 10.7"
                    .to_owned(),
            });
        }
    }

    Ok(())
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
///   - `live_columns` holds the peak explicit width in each region for the compiler report.
///   - `partitioned` and `column_halves` already hold the scale inputs of the products that need these layouts. The
///     function adds the allocations behind them and all their loop aliases, so that every copy uses the same layout.
///   - `row_scales` holds the left scales that each lane can read from its own row, including their loop aliases.
///   - `packed` holds the allocations for left-hand side inputs, including their loop aliases.
///   - `placement` observes the peak and the widest allocation, which bound the columns left for compiler-managed
///     products.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] if the live allocations exceed 512 columns without a single exclusive allocation,
/// if their widths increase or differ across iterations, if the rows do not match the program or if a loop condition
/// reads an allocation. Operations outside of the entry region and loop bodies with a single caller return the same
/// error.
fn plan_tensor_allocations<Extension: KernelExtension + Into<GpuOperation>>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    launch: Launch,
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

    // Resolve loop aliases before sizing scales. A product in a loop body can select a different physical
    // layout for an allocation in the entry region. Record only the boundaries that affect live columns.
    #[derive(Copy, Clone)]
    enum Event {
        /// An allocation by instruction `id`. `sequence` is the innermost enclosing loop body that runs more than
        /// once, if any.
        Allocate { id: InstructionId, value: ValueId, sequence: Option<RegionId> },

        /// The release of an allocation, named by the value that owns it.
        Release(ValueId),

        /// Entry into a loop body while allocations are live.
        Enter(RegionId),
    }

    let unsupported = |id, reason: &str| {
        let instruction = kernel.definition().body().instruction(id).unwrap();
        Error::Unsupported { operation: instruction.operation().name(), reason: reason.to_owned() }
            .at_instruction(id, instruction.provenance())
    };

    // Each pending entry holds a region, the next instruction to visit and the outermost region that repeats it.
    let mut events = Vec::new();
    let mut live = Vec::new();
    let mut aliases = HashMap::new();
    let mut regions = HashSet::new();
    let mut pending = vec![(entry, 0, repeated.then_some(entry.id()))];
    while let Some((region, start, sequence)) = pending.pop() {
        regions.insert(region.id());
        for (index, instruction) in region.instructions().iter().enumerate().skip(start) {
            let id = InstructionId::new(region.id(), index);
            let owner = |input, aliases: &HashMap<ValueId, ValueId>| {
                let value = ValueId::new(region.id(), input);
                aliases.get(&value).copied().unwrap_or(value)
            };

            if let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() {
                let condition = region.with_id(instruction.regions()[0])?;
                let body = region.with_id(instruction.regions()[1])?;
                if !live.is_empty() {
                    events.push(Event::Enter(body.id()));
                }

                let mut carried = HashSet::new();
                for (position, &input) in instruction.inputs().iter().enumerate() {
                    let allocation = owner(input, &aliases);
                    if !live.iter().any(|&(value, _)| value == allocation) {
                        continue;
                    }
                    if uses[body.id().index()] != 1 {
                        return Err(unsupported(id, "tensor memory carries require a loop body with a single caller"));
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
                    return Err(unsupported(id, "loop conditions cannot access tensor memory"));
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
            match operation {
                TmemOperation::Allocate { .. }
                | TmemOperation::AllocateInput { .. }
                | TmemOperation::AllocateScales { .. }
                | TmemOperation::AllocateSparseMetadata { .. } => {
                    let value = ValueId::new(region.id(), instruction.outputs()[0]);
                    if matches!(operation, TmemOperation::AllocateInput { .. }) {
                        matrix.packed.insert(value);
                    }

                    events.push(Event::Allocate { id, value, sequence });
                    live.push((value, id));
                }
                TmemOperation::Release => {
                    let allocation = owner(instruction.inputs()[0], &aliases);
                    if let Some(index) = live.iter().position(|&(value, _)| value == allocation) {
                        live.remove(index);
                        events.push(Event::Release(allocation));
                    }
                }
                _ => (),
            }
        }
    }

    for (id, instruction) in entry.instructions_in_closure() {
        if !regions.contains(&id.region()) && (tmem_instruction(instruction).is_some() || matrix.placement.contains(id))
        {
            return Err(unsupported(
                id,
                "tensor memory operations require the entry region or a loop body with a single caller",
            ));
        }
    }

    if target.compute_capability() == (10, 7) && target.ptx_version().is_some_and(|version| version >= (9, 4)) {
        matrix.row_scales = row_scales(kernel, launch, &aliases);
    }

    // All aliases of a scale allocation use the same physical layout, even when copied before the loop.
    for scales in [&mut matrix.partitioned, &mut matrix.column_halves, &mut matrix.row_scales] {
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

    // All allocations in one repeated sequence must have the same width, including across its back edge.
    let mut widths = HashMap::<RegionId, usize>::new();
    for &event in &events {
        let Event::Allocate { id, value, sequence } = event else { continue };
        let instruction = kernel.definition().body().instruction(id)?;
        let columns = match tmem_operation(instruction).unwrap() {
            TmemOperation::Allocate { rows, columns, data_type }
            | TmemOperation::AllocateInput { rows, columns, data_type } => {
                let input = matrix.packed.contains(&value);
                let blocks = launch.blocks_per_program();
                let halved = !input && u32::from(rows) == 64 * blocks;

                if u32::from(rows) != 128 * blocks && !halved {
                    return Err(unsupported(
                        id,
                        if input {
                            "tensor memory rows must equal 128 times the blocks per program"
                        } else {
                            "tensor memory accumulator rows must equal 64 or 128 times the blocks per program"
                        },
                    ));
                }

                if !input && blocks > 1 && !columns.is_multiple_of(32) {
                    return Err(unsupported(
                        id,
                        "tensor memory accumulators of two blocks require a multiple of 32 columns",
                    ));
                }

                // Only an exclusive allocation can address the final 64 columns. Managed products reserve
                // their columns for the entire launch, even outside the region that issues the product.
                if !input && columns > 512 {
                    if target.compute_capability() != (10, 7) || halved {
                        return Err(unsupported(
                            id,
                            "exclusive tensor memory requires compute capability 10.7 and 128 rows per block",
                        ));
                    }
                    if matrix.placement.has_products() {
                        return Err(unsupported(id, "exclusive tensor memory cannot coexist with managed products"));
                    }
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
            TmemOperation::AllocateScales { rows, blocks, .. } => matrix
                .scale_copy(value)
                .columns(usize::from(rows), usize::from(blocks))
                .map_err(|error| error.at_instruction(id, instruction.provenance()))?,
            TmemOperation::AllocateSparseMetadata { rows, contraction } => {
                if u32::from(rows) != 128 * launch.blocks_per_program() {
                    return Err(unsupported(id, "sparse metadata requires 128 rows per block"));
                }

                // Every 32 logical positions consume one column per block.
                tmem::allocation_width(usize::from(contraction / 32))
            }
            _ => unreachable!(),
        };

        matrix.columns.insert(value, columns);
        if !matrix.row_scales.is_empty()
            && let Some(sequence) = sequence
        {
            let width = widths.entry(sequence).or_default();
            *width = (*width).max(columns);
        }
    }

    // Native widths cannot increase even across releases. Pad a compact row layout only when a later allocation
    // or another member of its repeated sequence needs more columns. Padding does not change the scale stride.
    if !matrix.row_scales.is_empty() {
        let mut next = 0;
        for &event in events.iter().rev() {
            let Event::Allocate { value, sequence, .. } = event else { continue };
            let columns = matrix.columns.get_mut(&value).unwrap();
            if matrix.row_scales.contains(&value) {
                let repeated = sequence.map_or(0, |sequence| widths[&sequence]);
                *columns = (*columns).max(next).max(repeated).min(512);
            }
            next = *columns;
        }
    }

    let mut previous_columns = None;
    let mut allocated = 0;
    for event in events {
        let (id, value, sequence) = match event {
            Event::Enter(region) => {
                matrix.live_columns.insert(region, allocated);
                continue;
            }
            Event::Release(value) => {
                allocated -= matrix.columns[&value];
                continue;
            }
            Event::Allocate { id, value, sequence } => (id, value, sequence),
        };

        let columns = matrix.columns[&value];
        if let Some((previous, previous_sequence)) = previous_columns
            && (columns > previous || sequence.is_some() && sequence == previous_sequence && columns != previous)
        {
            return Err(unsupported(
                id,
                "tensor memory allocation widths must not increase across instructions or iterations",
            ));
        }

        previous_columns = Some((columns, sequence));
        allocated += columns;
        if allocated > 512 && !(allocated == columns && matches!(columns, 544 | 576)) {
            return Err(unsupported(id, "live tensor memory allocations exceed 512 columns per CTA"));
        }

        let peak = matrix.live_columns.entry(id.region()).or_default();
        *peak = (*peak).max(allocated);
        matrix.placement.observe(allocated, columns);
    }

    for (alias, owner) in aliases {
        if matrix.packed.contains(&owner) {
            matrix.packed.insert(alias);
        }

        matrix.columns.insert(alias, matrix.columns[&owner]);
    }

    Ok(live.first().map(|&(_, id)| id))
}

/// Finds left scales that can occupy one row per lane. Each block must supply 128 rows of complete 16-byte
/// groups. A right operand or a column selection anywhere in the lifetime requires the ordinary layout, even
/// if the allocation reaches that use through a loop.
fn row_scales<Extension: KernelExtension + Into<GpuOperation>>(
    kernel: &VerifiedKernel<'_, Extension>,
    launch: Launch,
    aliases: &HashMap<ValueId, ValueId>,
) -> HashSet<ValueId> {
    let mut selected = HashSet::new();
    let mut excluded = HashSet::new();
    let body = kernel.definition().body();
    for (id, instruction) in body.entry_region_ref().instructions_in_closure() {
        let Some((operation, access)) = tmem_instruction(instruction) else { continue };
        let owner = |index: usize| {
            let value = ValueId::new(id.region(), instruction.inputs()[index]);
            aliases.get(&value).copied().unwrap_or(value)
        };

        if operation.block_scaled() {
            let left = owner(2);
            excluded.insert(owner(3));
            if access.is_some_and(|access| access.slice(2).is_some()) {
                excluded.insert(left);
                continue;
            }

            let region = body.region(id.region()).unwrap();
            let scales = region.atoms()[instruction.inputs()[2].index()].r#type();
            let scales = scales.referent().unwrap();
            if scales.dimension(0).value() == Some(128 * launch.blocks_per_program() as usize)
                && scales.dimension(1).value().is_some_and(|blocks| blocks.is_multiple_of(16))
            {
                selected.insert(left);
            }
        } else if access.is_some() && operation == TmemOperation::CopyScales {
            excluded.insert(owner(1));
        } else if access.is_some() && operation == TmemOperation::Load {
            excluded.insert(owner(0));
        }
    }

    selected.retain(|value| !excluded.contains(value));
    selected
}

/// Proves that both blocks of a product use the same scalar inputs. Register placement alone proves uniformity
/// within a block. A reduction of a local tile, for example, can give every thread of each block its own result.
///
/// Both blocks execute one grid point and share the counter of a counted loop. Scalar arithmetic preserves equality
/// across blocks when all operands come from these sources, literals or immutable scalar parameters.
fn uniform_tmem_inputs<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    induction: Option<usize>,
) -> Vec<bool> {
    let mut uniform = region.atoms().iter().map(|atom| atom.as_constant().is_some()).collect::<Vec<_>>();
    if let Some(position) = induction {
        uniform[region.input_ids()[position].index()] = true;
    }
    if region.id() == kernel.definition().body().entry() {
        for &input in region.input_ids() {
            uniform[input.index()] =
                matches!(region.atoms()[input.index()].r#type().as_ref(), ArrayIrType::Dimension(_));
        }
    }

    for instruction in region.instructions() {
        let &[output] = instruction.outputs() else { continue };
        uniform[output.index()] = match instruction.operation() {
            KernelOperation::Portable(ArrayIrOperation::ReferenceRead(operation)) => {
                let source = ValueId::new(region.id(), instruction.inputs()[0]);
                operation.transforms().is_empty()
                    && instruction.inputs().len() == 1
                    && pipeline::source_parameter(kernel.definition(), source)
                        .and_then(|position| kernel.definition().operation().parameters().get(position))
                        .is_some_and(|parameter| {
                            parameter.access() == KernelParameterAccess::ReadOnly && parameter.r#type().rank() == 0
                        })
            }
            KernelOperation::Portable(ArrayIrOperation::Array(
                ArrayOperation::Constant(_) | ArrayOperation::Zero(_) | ArrayOperation::One(_),
            )) => true,
            KernelOperation::Portable(ArrayIrOperation::Array(operation)) if arrays::is_pointwise(operation) => {
                instruction.inputs().iter().all(|input| uniform[input.index()])
            }
            KernelOperation::Portable(
                ArrayIrOperation::Dimension(_) | ArrayIrOperation::DimensionToScalar(_) | ArrayIrOperation::Compare(_),
            ) => instruction.inputs().iter().all(|input| uniform[input.index()]),
            _ => false,
        };
    }

    uniform
}

/// Checks that a sliced reference names complete native units and that every participant computes the same
/// in-bounds address. Type inference has already checked the selected shape and the last possible selection.
fn validate_tmem_access<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    inputs: &[AtomId],
    access: TmemAccess,
    launch: Launch,
    matrix: &MatrixPlan,
    uniform: &impl Fn(AtomId) -> bool,
    producers: &OnceCell<Vec<Option<usize>>>,
) -> Result<(), Error> {
    let operation = access.operation();
    for (index, &input) in inputs[..operation.base_input_count()].iter().enumerate() {
        let Some(slice) = access.reference_slice(index) else { continue };
        let value = ValueId::new(region.id(), input);
        let r#type = region.atoms()[input.index()].r#type();
        let array = r#type.referent().unwrap();
        let scales = matrix.holds_scales(value, array.data_type());

        // A scale tile holds four scales per row. A product consumes 32 bytes of a packed input per row,
        // but a load or store can transfer 16. An accumulator uses a full word per column, even for F16.
        let alignment = if access.metadata_input() == Some(index) {
            // Two metadata columns encode the selectors for 64 contraction positions.
            64
        } else if scales {
            4
        } else if matrix.packed.contains(&value) {
            let bits = if operation.left_in_tmem() { 256 } else { 128 };
            bits / array.data_type().bit_width()
        } else if half_rows(region, input, launch) {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: "tensor memory accumulator slices require 128 rows per block".to_owned(),
            });
        } else if launch.blocks_per_program() == 2 {
            32
        } else {
            8
        };

        // A scale copy pads its final tile. Only a fixed selection ending at the allocation boundary can safely
        // include that padding without overwriting another selection.
        let tail =
            scales && slice.index().is_none() && array.dimension(1).value() == Some(slice.start() + slice.size());
        if !slice.start().is_multiple_of(alignment)
            || !tail && !slice.size().is_multiple_of(alignment)
            || slice.index().is_some_and(|(_, stride, _)| !stride.is_multiple_of(alignment))
        {
            return Err(Error::Unsupported {
                operation: operation.name(),
                reason: format!(
                    "tensor memory slice at input {index} requires alignment to {alignment} logical columns"
                ),
            });
        }

        if let Some((position, _, count)) = slice.index() {
            let producers = producers.get_or_init(|| region.region().instruction_by_output());
            let selector = inputs[position];
            if !uniform(selector) || !bounded_tmem_index(region, producers, selector, count) {
                return Err(Error::Unsupported {
                    operation: operation.name(),
                    reason: format!(
                        "tensor memory slice at input {index} requires a uniform index proven in 0..{count}"
                    ),
                });
            }
        }
    }

    Ok(())
}

/// Returns the value of a literal `U32` tensor memory selector. Planning indexes the producers of a region once.
/// Emission can omit the index and search for the producer only when a selector is not a constant atom.
pub(super) fn tmem_index<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    index: AtomId,
    producers: Option<&[Option<usize>]>,
) -> Option<usize> {
    if let Some(ArrayIrValue::Array(value)) = region.atoms()[index.index()].as_constant() {
        return value.concretize().ok();
    }

    let instructions = region.instructions();
    let producer = match producers {
        Some(producers) => &instructions[producers[index.index()]?],
        None => instructions.iter().find(|instruction| instruction.outputs() == [index])?,
    };
    let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = producer.operation() else { return None };
    match operation {
        ArrayOperation::Constant(constant) => constant.value().concretize().ok(),
        ArrayOperation::Zero(_) => Some(0),
        ArrayOperation::One(_) => Some(1),
        _ => None,
    }
}

/// Proves that a scalar `U32` index selects one of `count` slices. Remainders and masks bound even an otherwise
/// unknown index. Reject a zero divisor because it does not bound the result.
fn bounded_tmem_index<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    producers: &[Option<usize>],
    index: AtomId,
    count: usize,
) -> bool {
    if let Some(value) = tmem_index(region, index, Some(producers)) {
        return value < count;
    }

    let Some(position) = producers[index.index()] else { return false };
    let instruction = &region.instructions()[position];

    match (instruction.operation(), instruction.inputs()) {
        (KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Rem(_))), &[_, divisor]) => {
            tmem_index(region, divisor, Some(producers)).is_some_and(|value| (1..=count).contains(&value))
        }
        (KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::And(_))), inputs) => inputs
            .iter()
            .any(|&input| tmem_index(region, input, Some(producers)).is_some_and(|mask| mask < count)),
        _ => false,
    }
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
    launch: Launch,
    matrix: &MatrixPlan,
    scalars: &[bool],
    depths: &[u8],
    uniform: impl Fn(AtomId) -> bool,
    storage: &mut Vec<(ValueId, ArrayType)>,
    scratch: &mut Vec<(InstructionId, Vec<ArrayType>)>,
) -> Result<(), Error> {
    // Token of the product or scale copy that has been issued but not yet waited on.
    let mut pending = None;

    // Whether the pending operation has been committed.
    let mut committed = false;

    let producers = OnceCell::new();
    let mut validate = |index: usize| {
        let instruction = &region.instructions()[index];
        let id = InstructionId::new(region.id(), index);
        let tensor = tmem_instruction(instruction);

        // A block barrier does not complete a committed operation, so loads, array operations, complete writes and tile
        // stores can publish their results before the wait. Kernel verification already rejects a load that
        // overlaps the pending write.
        let overlaps = match tensor.map(|(operation, _)| operation) {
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

        let Some((operation, access)) = tensor else {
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

        if let Some(access) = access {
            validate_tmem_access(region, instruction.inputs(), access, launch, matrix, &uniform, &producers)?;
        }

        // A run-time predicate follows the destination. The indices of any dynamic slices come after it.
        let inputs = &instruction.inputs()[..operation.base_input_count()];

        // An `F8E4M3FN` reference can hold scales or a left-hand side input, which have different native layouts.
        if let TmemOperation::Copy | TmemOperation::CopyScales | TmemOperation::Store = operation
            && array_type(region, inputs[0]).data_type() == DataType::F8E4M3FN
        {
            let destination = ValueId::new(region.id(), inputs[1]);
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
                let destination = ValueId::new(region.id(), inputs[1]);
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

                let input_type = array_type(region, inputs[0]);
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

                if operation == TmemOperation::Copy && half_rows(region, destination.atom(), launch) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "an accumulator with 64 rows per block requires a store because a copy writes 128 rows"
                            .to_owned(),
                    });
                }

                let transport = match operation {
                    TmemOperation::Copy | TmemOperation::CopySparseMetadata => {
                        let count = input_type.element_count()?.unwrap() / launch.blocks_per_program() as usize;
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
                let position = operation.destination_index();

                // A shared scalar is published to its whole block. Only a product spanning two blocks needs
                // a separate proof that the leader and its peer see the same condition.
                if operation.accumulation() == Some(Accumulation::Runtime)
                    && launch.blocks_per_program() > 1
                    && !uniform(inputs[position + 1])
                {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "the accumulation predicate must be uniform across both blocks".to_owned(),
                    });
                }

                let destination = ValueId::new(region.id(), inputs[position]);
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
                let columns = access.and_then(|access| access.slice(position)).map_or_else(
                    || r#type.referent().and_then(|array| array.dimension(1).value()).unwrap(),
                    |slice| usize::from(slice.columns()),
                );
                if launch.blocks_per_program() > 1 && columns > 256 {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "products of two blocks support at most 256 output columns".to_owned(),
                    });
                }

                if operation.sparse() {
                    let metadata = ValueId::new(region.id(), inputs[position - 1]);
                    if !matrix.columns.contains_key(&metadata) {
                        return Err(Error::Unsupported {
                            operation: operation.name(),
                            reason: "sparse metadata must be a live direct tensor memory allocation".to_owned(),
                        });
                    }
                }

                if operation.block_scaled() {
                    let [left_scale, right_scale] = [2, 3].map(|index| ValueId::new(region.id(), inputs[index]));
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

                    if matrix.column_halves.contains(&right_scale) != half_rows(region, destination.atom(), launch) {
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
                    let left = ValueId::new(region.id(), inputs[0]);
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
                        let right = array_type(region, inputs[1]);
                        let count = right.element_count()?.unwrap() / launch.blocks_per_program() as usize;
                        scratch.push((id, vec![ArrayType::new_static(right.data_type(), [count])]));
                    }
                } else {
                    let inputs = [0, 1].map(|index| array_type(region, inputs[index]));
                    let [left, right] = tmem::requirements(inputs, launch.blocks_per_program() as usize)?;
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
                let allocation = ValueId::new(region.id(), *inputs.last().unwrap());
                if !matrix.columns.contains_key(&allocation) {
                    return Err(Error::Unsupported {
                        operation: operation.name(),
                        reason: "tensor memory access requires a live direct allocation".to_owned(),
                    });
                }

                if matches!(operation, TmemOperation::LoadReduce { .. }) && half_rows(region, allocation.atom(), launch)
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
///   - Additions and multiplications of that result by itself or a read-only column. [`MatrixPlan::store_operations`]
///     records the operations in evaluation order so each thread needs only its own row.
///   - A final conversion to `F16` or `BF16`. The thread that owns each row rounds its values after the arithmetic.
///     An adjacent second write can also widen the rounded values to `F32`.
///
/// Without an explicit warp assignment, a narrowed tensor memory load can also write a complete aligned slice of its
/// window. Other private loads can share a temporary once the store has finished reading the previous result.
/// With one block per cluster, [`plan_matrix_prefetches`] runs first because a prefetched input needs a shared slot.
fn plan_matrix_parameters<Extension: KernelExtension + Into<GpuOperation>>(
    kernel: &VerifiedKernel<'_, Extension>,
    launch: Launch,
    plan: &mut MatrixPlan,
    automatic_rows: bool,
    tma: bool,
) {
    let entry = kernel.definition().body().entry_region_ref();
    let mut matrix_inputs = HashSet::new();
    let mut scales = HashMap::new();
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

        // A sliced product or store still consumes the complete immutable matrix inputs. Its slices affect
        // only tensor memory addresses, so packing can read the same global windows as for whole allocations.
        match tmem_instruction(instruction) {
            Some((
                operation @ (TmemOperation::Mma { .. }
                | TmemOperation::MmaSparse { .. }
                | TmemOperation::MmaSparseBlockScaled { .. }
                | TmemOperation::MmaBlockScaled { .. }
                | TmemOperation::MmaNvfp4 { .. }),
                _,
            )) => {
                let first = usize::from(operation.left_in_tmem());
                matrix_inputs.extend(instruction.inputs()[first..2].iter().copied());
            }
            Some((TmemOperation::Store, _) | (TmemOperation::Copy, None)) => {
                matrix_inputs.insert(instruction.inputs()[0]);
            }
            Some((TmemOperation::CopyScales, None)) if tma && automatic_rows && launch.blocks_per_program() == 2 => {
                let destination = ValueId::new(entry.id(), instruction.inputs()[1]);
                if !plan.scale_copy(destination).partitions_rows() {
                    scales.insert(instruction.inputs()[0], ValueId::new(entry.id(), instruction.outputs()[0]));
                }
            }
            _ => {}
        }
    }

    if launch.blocks_per_program() == 1 {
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

        // The pair needs identical scales. A contiguous bulk copy can move even an eight-byte row without a
        // tensor map. Wait before packing so the scale copy can reuse its own barrier for tensor memory.
        if let Some(&token) = scales.get(&output)
            && uses[output.index()] == 1
            && read.transforms().is_empty()
            && let Some(index) = entry.input_ids().iter().position(|id| *id == instruction.inputs()[0])
            && is_complete_window(kernel, index, KernelParameterAccess::ReadOnly)
            && contiguous_tile_bytes(&kernel.definition().operation().parameters()[index])
                .is_some_and(|bytes| (1..1 << 20).contains(&bytes))
        {
            plan.multicast_scales.insert(id, token);
            continue;
        }

        let carried = uses[output.index()] > 0 && loop_inputs[output.index()] == uses[output.index()];
        if (carried || uses[output.index()] == 1 && matrix_inputs.contains(&output))
            && !plan.prefetches.contains(&id)
            && read.transforms().is_empty()
            && complete(instruction.inputs()[0], KernelParameterAccess::ReadOnly)
        {
            plan.direct.insert(id, instruction.inputs()[0]);
        }
    }

    let mut temporaries = HashMap::new();
    for (index, load) in entry.instructions().iter().enumerate() {
        // A sliced load has the same output layout as a whole tile of its result shape. The selector
        // affects only the source address. A release always names the original allocation.
        if !matches!(tmem_instruction(load), Some((TmemOperation::Load | TmemOperation::LoadReduce { .. }, _)))
            && !plan.placement.contains(InstructionId::new(entry.id(), index))
        {
            continue;
        }

        // Both blocks of a pair can hold all scales, so the load gives each block a shared copy to write from.
        let data_type = array_type(entry, load.outputs()[0]).data_type();
        if plan.holds_scales(ValueId::new(entry.id(), load.inputs()[0]), data_type) {
            continue;
        }

        let mut remaining = &entry.instructions()[index + 1..];

        let released = if let [release, rest @ ..] = remaining
            && tmem_operation(release) == Some(TmemOperation::Release)
            && release.inputs() == [load.inputs()[0]]
        {
            remaining = rest;
            true
        } else {
            false
        };

        // A vector can supply both operands of an operation. Otherwise the right operand must be a read-only
        // column that the thread can read once for its row. In either case no other user can need the input.
        let mut value = load.outputs()[0];
        let float = data_type == DataType::F32;
        let mut operations = Vec::new();
        while float && let [first, tail @ ..] = remaining {
            let (column, operation, rest) =
                if automatic_rows && first.inputs() == [value, value] && uses[value.index()] == 2 {
                    (None, first, tail)
                } else if let KernelOperation::Portable(ArrayIrOperation::ReferenceRead(access)) = first.operation()
                    && access.transforms().is_empty()
                    && let [operation, rest @ ..] = tail
                    && operation.inputs() == [value, first.outputs()[0]]
                    && uses[value.index()] == 1
                    && uses[first.outputs()[0].index()] == 1
                    && let Some(shape) = array_type(entry, first.outputs()[0]).static_shape()
                    && matches!(shape.dimensions(), [_, 1])
                    && complete(first.inputs()[0], KernelParameterAccess::ReadOnly)
                {
                    (Some((first.inputs()[0], first.outputs()[0])), operation, rest)
                } else {
                    break;
                };

            let kind = match operation.operation() {
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Add(_))) if automatic_rows => {
                    tmem::RowArithmetic::Add
                }
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Mul(_))) => {
                    tmem::RowArithmetic::Multiply
                }
                _ => break,
            };
            value = operation.outputs()[0];
            operations.push((kind, column, value));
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
        {
            let result = ValueId::new(entry.id(), load.outputs()[0]);
            let destination = store.inputs()[0];

            let full_window = complete(destination, KernelParameterAccess::WriteOnly);
            let whole = full_window && write.transforms().is_empty();

            // A second, adjacent write can use the same rounded vector. Every other use needs the
            // original snapshot, including reads through a transformed or partially covered window.
            if uses[output.index()] != 1 {
                if automatic_rows
                    && output != value
                    && uses[output.index()] == 2
                    && tmem_operation(load) == Some(TmemOperation::Load)
                    && whole
                    && let [_, widen, second, ..] = remaining
                    && let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ConvertElementType(cast))) =
                        widen.operation()
                    && !cast.bitcast()
                    && cast.data_type() == DataType::F32
                    && widen.inputs() == [output]
                    && uses[widen.outputs()[0].index()] == 1
                    && let KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(other)) = second.operation()
                    && other.transforms().is_empty()
                    && second.inputs()[1] == widen.outputs()[0]
                    && complete(second.inputs()[0], KernelParameterAccess::WriteOnly)
                {
                    plan.store_windows.insert(result, StoreWindow::Widened(second.inputs()[0]));
                    plan.direct.insert(ValueId::new(entry.id(), widen.outputs()[0]), second.inputs()[0]);
                } else {
                    continue;
                }
            }

            if !whole {
                if !automatic_rows
                    || released
                    || !operations.is_empty()
                    || tmem_operation(load) != Some(TmemOperation::Load)
                {
                    continue;
                }

                // Every window starts on a tile boundary. Eight half-precision elements preserve 16-byte alignment
                // both at the slice origin and when advancing a row with the original parameter stride.
                let window = entry.atoms()[destination.index()].r#type();
                if full_window
                    && output != value
                    && let [slice @ ArrayReferenceTransform::Slice { axes }] = write.transforms()
                    && let [row, column] = axes.as_slice()
                    && row.stride() == 1
                    && column.stride() == 1
                    && column.start().is_multiple_of(8)
                    && window.referent().unwrap().dimension(1).value().unwrap().is_multiple_of(8)
                {
                    plan.store_windows.insert(result, StoreWindow::Slice(slice.clone()));
                } else {
                    // Each store ends with a barrier. No other instruction can read the result, even through a
                    // deferred conversion, so a later load of the same type can reuse its shared slot.
                    let owner = *temporaries.entry(array_type(entry, value)).or_insert(result);
                    if owner != result {
                        plan.slots.insert(result, owner);
                    }
                    continue;
                }
            }

            plan.direct.insert(result, destination);
            if output != value {
                plan.direct.insert(ValueId::new(entry.id(), output), destination);
            }
            for (kind, column, output) in operations {
                let column = column.map(|(parameter, input)| {
                    plan.direct.insert(ValueId::new(entry.id(), input), parameter);
                    parameter
                });
                plan.direct.insert(ValueId::new(entry.id(), output), destination);
                plan.store_operations.entry(result).or_default().push(tmem::RowOperation { kind, column });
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

    // A physical row containing a whole number of tiles preserves the alignment of each tile row even at non-zero
    // column offsets. Native vectors use 16-byte alignment, or eight bytes when a packed `F32` load narrows an odd
    // number of 16-byte groups to `F16` or `BF16`. Packing reads 8-bit right-hand side inputs one element at a time.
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
        if !matches!(
            tmem_operation(issue),
            Some(TmemOperation::Mma { accumulate: Accumulation::Constant(_), left_in_tmem: false })
        ) || tmem_operation(commit) != Some(TmemOperation::Commit)
            || tmem_operation(wait) != Some(TmemOperation::Wait)
            || tmem_operation(accumulate) != Some(TmemOperation::Mma { accumulate: true.into(), left_in_tmem: false })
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
/// performs the reads in `loads` directly (refer to [`Plan::scalar_loads`]). Reductions that
/// [`arrays::warp_extremum_width`] accepts are computed by each warp. Pointwise operations, reshapes and broadcasts
/// with uniform inputs and scalar results stay uniform. An explicit warp assignment overrides these rules because
/// the other warps must read the result from shared memory.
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
            KernelOperation::TileLoad(_) | KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_)) => {
                loads.contains(&ValueId::new(region.id(), instruction.outputs()[0]))
            }
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(constant))) => {
                constant.value().r#type().rank() == 0
            }
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reduce(reduction))) => {
                let input = array_type(region, instruction.inputs()[0]);
                arrays::warp_extremum_width(threads, &input, reduction).is_some()
            }
            KernelOperation::Portable(ArrayIrOperation::Array(operation))
                if arrays::is_pointwise(operation)
                    || matches!(operation, ArrayOperation::Reshape(_) | ArrayOperation::Broadcast(_)) =>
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
///   | Pointwise Operation                      | A `tcgen05` product or a final tile store                |
///   | Scalar or Warp Matrix Product            | Next instruction adds it to an array of the same type   |
///
/// A single final write can evaluate a pointwise expression directly over materialized tile loads, even when
/// the source and destination alias. All loads have already completed. The final write never defers a read.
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

    let store = !has_dot
        && region.instructions().last().is_some_and(|instruction| {
            matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(write))
                if write.transforms().is_empty())
        });

    // Count the uses that read each element at most once. The maximum value marks a use that needs a stored array.
    let mut uses = vec![0u8; depth.len()];
    for (index, instruction) in region.instructions().iter().enumerate() {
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
            KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_))
                if store && index + 1 == region.instructions().len() =>
            {
                let value = instruction.inputs()[1].index();
                uses[value] = uses[value].saturating_add(1);
                continue;
            }
            KernelOperation::Portable(ArrayIrOperation::Concatenate(_)) if store => None,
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
                !(tmem || store) || array_type(region, *input).shape() == array_type(region, output).shape()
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
            KernelOperation::TileLoad(_) if defer_views && !tmem && !store => {}
            KernelOperation::Portable(ArrayIrOperation::Array(
                ArrayOperation::Reshape(_)
                | ArrayOperation::Transpose(_)
                | ArrayOperation::Broadcast(_)
                | ArrayOperation::BroadcastLike(_)
                | ArrayOperation::Slice(_)
                | ArrayOperation::Select(_),
            )) if defer_views => {}
            // The concatenation can own the shared destination of an indexed row gather.
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Concatenate(_)))
                if defer_views && !store => {}
            KernelOperation::Portable(ArrayIrOperation::Array(operation))
                if defer_views && (tmem || store) && arrays::is_pointwise(operation) => {}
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

        depth[output.index()] = deferred_depth(instruction.inputs(), &depth);
    }

    depth
}

/// Extends the longest input path by one operation, materializing the result beyond eight operations.
fn deferred_depth(inputs: &[AtomId], depths: &[u8]) -> u8 {
    let depth = inputs.iter().map(|input| depths[input.index()]).max().unwrap_or(0);
    if depth < 8 { depth + 1 } else { 0 }
}

/// Adds a source work charge and returns the new total, or [`Error::Invalid`] if it exceeds the instruction and literal
/// limit.
fn checked_work(work: usize, additional: usize, maximum: usize) -> Result<usize, Error> {
    work.checked_add(additional).filter(|count| *count <= maximum).ok_or_else(|| Error::Invalid {
        message: "kernel instruction and literal count exceeds the source compilation limit".to_owned(),
    })
}

/// Infers the ordinary launch and counts managed products outside the entry region. The count lets the planner skip
/// product schedules that need more products than the kernel contains. Each schedule checks the loop itself.
///
/// Portable warp products can use one warp per output fragment. Pointwise kernels can spread a window over
/// up to four warps. WGMMA and tensor memory use four. Only 256-row matrices require a second block. Scale
/// allocations alone cannot establish this requirement because right scales have one row per output column.
/// When the first launch can fail a placement or capacity check, the last result suggests an alternative.
/// The ordinary planner checks the compatibility of every allocation and instruction for both launches.
pub(crate) fn ordinary_launch<Extension: KernelExtension + Into<GpuOperation>>(
    kernel: &VerifiedKernel<'_, Extension>,
    options: &Options,
) -> Result<(Launch, usize, Option<Launch>), Error> {
    let body = kernel.definition().body();
    let entry = body.entry_region_ref();
    let managed = options.mma() == Some(Mma::Tmem);
    let mut threads = if options.mma() == Some(Mma::Wgmma) { 128 } else { 32 };
    let mut blocks = 1;
    let mut products = 0;
    let mut can_split = false;
    let mut fragments = 0;
    let mut loads_rows_or_pixels = false;

    for (id, instruction) in entry.instructions_in_closure() {
        let product = match instruction.operation() {
            KernelOperation::TileLoad(load) => {
                loads_rows_or_pixels |= matches!(load.block_shape(), [1, _] | [_, _, _, ..]);
                continue;
            }
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_))) if managed => true,
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_)))
                if options.mma() == Some(Mma::Warp) =>
            {
                let region = body.region_ref(id.region())?;
                if let Some(shape) = array_type(region, instruction.outputs()[0]).static_shape()
                    && let [rows, columns] = shape.dimensions()
                {
                    fragments = fragments.max(rows.div_ceil(16).saturating_mul(columns / 8));
                }
                continue;
            }
            KernelOperation::Extension(extension) => {
                let operation = GpuOperation::for_lowering(extension)
                    .map_err(|error| error.at_instruction(id, instruction.provenance()))?;
                match operation {
                    GpuOperation::Tmem(TmemOperation::Allocate { rows: 128, columns, .. }) => {
                        can_split |= columns.is_multiple_of(32);
                        false
                    }
                    GpuOperation::Tmem(
                        TmemOperation::Allocate { rows: 256, .. }
                        | TmemOperation::AllocateInput { rows: 256, .. }
                        | TmemOperation::AllocateSparseMetadata { rows: 256, .. },
                    ) => {
                        blocks = 2;
                        false
                    }
                    GpuOperation::Tmem(_) | GpuOperation::TmemAccess(_) | GpuOperation::Wgmma { .. } => false,
                    GpuOperation::BlockScaledMatmul => {
                        let region = body.region_ref(id.region())?;
                        let left = region.atoms()[instruction.inputs()[0].index()].r#type();
                        if left.as_array_type()?.dimension(0).value() == Some(256) {
                            blocks = 2;
                        }
                        managed
                    }
                    _ => continue,
                }
            }
            _ => continue,
        };

        threads = 128;
        products += usize::from(product && id.region() != entry.id());
    }

    // Keep explicit participants and pinned launches on their own paths.
    if threads == 32
        && !options.has_peers()
        && options.launch().is_none()
        && matches!(options.loop_schedule(), LoopSchedule::Auto)
    {
        // The largest product determines how many warps can work independently. Limit the block to 16 warps
        // to leave room for 128 registers per thread on devices with 65,536 registers per multiprocessor.
        if fragments > 1 {
            return Ok((Launch::new(32 * fragments.min(16) as u32)?, products, Some(Launch::new(32)?)));
        }

        // Assign one thread per output element up to a warpgroup. Use the per-program window, since a larger
        // grid creates more independent blocks.
        let mut elements = 0;
        let mut compute = false;
        for instruction in entry.instructions() {
            match instruction.operation() {
                KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)) => {
                    let output = array_type(entry, instruction.inputs()[1]);
                    elements = elements.max(output.element_count()?.unwrap_or_default());
                }
                KernelOperation::Portable(ArrayIrOperation::Array(operation)) if arrays::is_pointwise(operation) => {
                    compute = true;
                }
                KernelOperation::TileLoad(_) => compute = true,
                // Image and gather coordinates can involve several bounds. The final concatenation of the
                // rows still leaves each thread free to process one element of the destination.
                KernelOperation::Portable(
                    ArrayIrOperation::Dimension(_)
                    | ArrayIrOperation::Concatenate(_)
                    | ArrayIrOperation::Array(ArrayOperation::Concatenate(_)),
                ) if loads_rows_or_pixels && options.tma() => {}
                KernelOperation::Extension(operation)
                    if matches!(GpuOperation::for_lowering(operation), Ok(GpuOperation::Trace { .. })) => {}
                KernelOperation::Portable(
                    ArrayIrOperation::ReferenceRead(_)
                    | ArrayIrOperation::Dimension(DimensionOperation::Constant(_))
                    | ArrayIrOperation::DimensionFromScalar(_)
                    | ArrayIrOperation::Iota(_)
                    | ArrayIrOperation::Array(
                        ArrayOperation::Broadcast(_)
                        | ArrayOperation::Constant(_)
                        | ArrayOperation::Iota(_)
                        | ArrayOperation::Reshape(_)
                        | ArrayOperation::Zero(_),
                    ),
                ) => {}
                _ => {
                    compute = false;
                    break;
                }
            }
        }
        if compute {
            threads = (elements.clamp(32, 128) as u32).next_power_of_two();
        }
    }

    // Register redistribution assigns limits to two complete warpgroups.
    if options.loop_schedule().ordinary_choices().and_then(OrdinaryChoices::register_limits).is_some() {
        threads = 256;
    }

    let launch = Launch::new(threads)?.with_blocks_per_cluster(blocks)?;
    let alternative =
        if can_split && threads == 128 && blocks == 1 { Some(launch.with_blocks_per_cluster(2)?) } else { None };
    Ok((launch, products, alternative))
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, And, ArraySliceAxis, AssertOperation, Broadcast, CastOperation, Compare, CompareOperation,
        ComparisonDirection, Condition, ConditionOperation, ConstantOperation, Context, ConvertElementType, Dimension,
        DimensionBounds, DimensionFromScalarOperation, DimensionToScalar, DimensionToScalarOperation, DimensionType,
        DimensionValue, DimensionVariable, DotOperation, EffectClasses, Exp, ExpOperation, FillLikeOperation,
        GuardOperation, Layout, LogicalMesh, MAX_DIMENSION_EXTENT, MeshAxis, MeshAxisType, Mul, NestedTracingContext,
        Nvfp4GlobalScaling, Nvfp4ScaleSelection, Placeholder, ProgramBuilder, ProgramError, ProvenanceScope,
        ReduceOperation, ReductionKind, ReferenceAtomicAddUpdate, ReferenceRead, ReferenceView, ReferenceWrite,
        ReferenceWriteOperation, Rem, Reshape, ReshapeOperation, SelectOperation, Shape, Sharding, TiledLayout, f16,
    };
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        BlockMappingError, Grid, GridAxis, KernelCallOperation, KernelCompiler, KernelCompilerConfiguration,
        KernelContextExtension, KernelDefinition, KernelParameter, MappingExpression, ParameterWindow,
        TILE_LOAD_OPERATION_NAME, TILE_STORE_OPERATION_NAME, TileLoadOperation, TileStoreOperation,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{Context as MlirContext, Operation as MlirOperation};

    use crate::kernels::gpu::authoring::{nvfp4_matmul, tmem_matmul, trace_event};
    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, dimension_loop, rejection, render_module, scalar_extent_definition, tile_load_definition,
        tma_definition,
    };
    use crate::kernels::gpu::operations::AtomicOperation;
    use crate::kernels::gpu::operations::GpuOperation::Tmem;
    use crate::kernels::gpu::quantization::nvfp4_quantize;
    use crate::kernels::gpu::scheduling::{LoopWork, Schedule};
    use crate::kernels::gpu::tests::{
        copy_definition, operations, product_loops, tmem_product, trace_events, warp_mma_definition,
        wgmma_accumulate_definition,
    };
    use crate::kernels::gpu::tmem::TmemSlice;
    use crate::kernels::gpu::{Compiler, DEFAULT_SHARED_MEMORY_BYTES};

    use super::*;

    /// Rejection for an in-bounds tile load whose window cannot be proven valid.
    const IN_BOUNDS_REASON: &str =
        "in-bounds tile loads require start bounds that prove the window lies inside the source view";

    /// Returns a zero matrix for products whose placement depends only on their shape and element type.
    fn matrix(data_type: DataType, rows: usize, columns: usize) -> Array {
        let bytes = rows * columns * data_type.bit_width() / 8;
        Array::new(ArrayType::new_static(data_type, [rows, columns]), vec![0; bytes]).unwrap()
    }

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
    fn test_plan_new_pointwise_windows() {
        for (access, exponential, rows) in [
            (KernelParameterAccess::ReadOnly, false, 1),
            (KernelParameterAccess::ReadOnly, false, 16),
            (KernelParameterAccess::ReadOnly, true, 1),
            (KernelParameterAccess::ReadWrite, false, 1),
        ] {
            let array = ArrayType::new_static(DataType::F32, [rows, 1024]);
            let parameters = vec![
                KernelParameter::whole_array(array.clone(), access).unwrap(),
                KernelParameter::whole_array(array.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ];
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let x = references[0].read()?;
                if access == KernelParameterAccess::ReadWrite {
                    references[0].write(&x.exp()?)?;
                }
                let x = if exponential { x.exp()? } else { x };
                references[1].write(&x.mul(&x)?.add(&x)?)
            })
            .unwrap();

            let definition = if rows > 1 { definition.batched(2, &[Some(0), Some(0)], 2).unwrap() } else { definition };
            let kernel = definition.verify().unwrap();
            let target = Target::new(9, 0).unwrap().with_maximum_shared_memory_bytes(64 * 1024).unwrap();
            let options = Options::default();
            let schedule = KernelSchedule::new();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            let entry = definition.body().entry_region_ref();
            let output = |index: usize| ValueId::new(entry.id(), entry.instructions()[index].outputs()[0]);
            if access == KernelParameterAccess::ReadWrite {
                // The polynomial must see the original elements even after the in-place update.
                assert!(plan.storage.iter().any(|(value, _)| *value == output(0)));
            } else if exponential {
                // Only the repeated exponential needs storage. The multiply and add each run once per element.
                assert_eq!(plan.storage, [(output(1), array)]);
            } else if rows > 1 {
                // Batching prepends a unit axis. The bulk store needs only the final sum in shared memory.
                let result = entry.instructions().last().unwrap().inputs()[1];
                assert_eq!(plan.bulk_stores.len(), 1);
                assert_eq!(plan.storage, [(ValueId::new(entry.id(), result), array)]);

                // If the final sum does not fit, the same threads can write it directly from registers.
                let limited = schedule.with_maximum_scratch_bytes(32 * 1024);
                let plan = Plan::new(&kernel, &target, &options, &limited).unwrap();
                assert!(plan.bulk_stores.is_empty());
                assert_eq!(plan.shared_memory.bytes, 0);

                // The tuner must distinguish the two stores even though the scratch limit is only a constraint.
                let key = |schedule| {
                    let report = Compiler.report(&kernel, &target, &options, schedule);
                    Compiler.code_generation_key(&target, &options, &report).unwrap()
                };
                assert_ne!(key(&schedule), key(&limited));
            } else {
                assert_eq!(plan.shared_memory.bytes, 0);
            }

            let context = MlirContext::new();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_plan_new_pointwise_windows_after_copies() {
        let tile = ArrayType::new_static(DataType::F32, [8, 64]);
        let parameters =
            [KernelParameterAccess::ReadOnly, KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly]
                .map(|access| KernelParameter::whole_array(tile.clone(), access).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let launch = Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap();
        let target = Target::new(10, 0).unwrap();

        for overwrite in [false, true] {
            let definition: KernelDefinition = KernelDefinition::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                let left = context.scratch::<f32>([8, 64], 16)?;
                let copy = context.async_copy(&references[0], &left)?;
                let (first, second) = if overwrite {
                    context.wait(&copy)?;
                    let snapshot = left.read()?;
                    context.wait(&context.async_copy(&references[1], &left)?)?;
                    (snapshot, left.read()?)
                } else {
                    let right = context.scratch::<f32>([8, 64], 16)?;
                    let other = context.async_copy(&references[1], &right)?;
                    context.wait(&copy)?;
                    context.wait(&other)?;
                    (left.read()?, right.read()?)
                };
                references[2].write(&first.add(&second)?)
            })
            .unwrap();
            let kernel = definition.verify().unwrap();

            // The two copies provide all tile storage unless the second overwrites the first.
            for tma in [false, true] {
                let options = Options::default().with_launch(launch).with_tma(tma);
                let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::new()).unwrap();
                let entry = definition.body().entry_region_ref();
                let first = entry
                    .instructions()
                    .iter()
                    .find(|instruction| {
                        matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_)))
                    })
                    .unwrap();
                let value = ValueId::new(entry.id(), first.outputs()[0]);
                assert_eq!(plan.storage.iter().any(|(id, _)| *id == value), overwrite);
                assert_eq!(plan.partitioned_store.is_some(), !overwrite);

                if !overwrite {
                    assert_eq!(plan.storage.iter().filter(|(_, array)| *array == tile).count(), 2);

                    // The store publishes both halves, so the program needs no additional join at exit.
                    let context = MlirContext::new();
                    let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();
                    let waits =
                        operations(&module).into_iter().filter(|op| op.name().as_str() == Ok("nvvm.cluster.wait"));
                    assert_eq!(waits.count(), if tma { 5 } else { 2 });

                    // A depth of one drains the first group before issuing the second.
                    if !tma {
                        let waits = |module: &_| {
                            operations(module)
                                .into_iter()
                                .filter(|op| op.name().as_str() == Ok("nvgpu.device_async_wait"))
                                .count()
                        };
                        let schedule = KernelSchedule::new();
                        let report = Compiler.report(&kernel, &target, &options, &schedule);
                        assert_eq!(report.effective_schedule().buffering_depth(), NonZeroUsize::new(2));
                        assert_eq!(waits(&module), 1);
                        let serial = schedule.with_buffering_depth(NonZeroUsize::MIN);
                        let module = Compiler.module(&context, &kernel, &target, &options, &serial).unwrap();
                        assert_eq!(waits(&module), 2);
                        assert_serializes(&module);
                    }
                    assert_serializes(&module);
                }
            }
        }
    }

    #[test]
    fn test_plan_new_pointwise_windows_mask() {
        #[kernel(crate = "ryft_kernels")]
        fn masked(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[input(data_type = U32, rank = 1)] bound: &Array,
            #[output(data_type = F32, shape = [1, 128])] output: &mut Array,
        ) {
            let x = input.load();
            let mask = iota::<u32>(128) < bound.load().reshape([]);
            output.store(select(mask.reshape([1, 128]), x * x + x, zeros::<f32>([1, 128])));
        }

        let input = ArrayType::new_static(DataType::F32, [1, 128]);
        let bound = ArrayType::new_static(DataType::U32, [1]);
        let definition = masked::definition(&input, &bound).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::new()).unwrap();

        assert_eq!(plan.shared_memory.bytes, 0);
    }

    #[test]
    fn test_plan_new_pointwise_windows_in_place() {
        let array = ArrayType::new_static(DataType::F32, [512]);
        let input = KernelParameter::whole_array(array, KernelParameterAccess::ReadWrite).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![input]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let x = references[0].read()?;
            references[0].write(&x.mul(&x)?)
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::new()).unwrap();
        assert_eq!(plan.shared_memory.bytes, 0);
    }

    #[test]
    fn test_plan_new_pointwise_windows_trace_events() {
        let plan = |definition: &KernelDefinition<GpuOperation>| {
            let kernel = definition.verify().unwrap();
            let target = Target::new(9, 0).unwrap();
            Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::new()).unwrap()
        };
        let marked = trace_events(5, &[1, 2]);
        let plain = plan(&trace_events(5, &[]));
        let traced = plan(&marked);
        assert_eq!(plain.shared_memory.bytes, 0);
        assert_eq!(traced.shared_memory.bytes, 0);
        assert_eq!(traced.launch, plain.launch);

        // The marker now separates the read from the square. The window must be read before the timestamp.
        let internal = KernelDefinition::trace(marked.operation().clone(), |(references, _)| {
            let input = references[0].read()?;
            trace_event(&references[2], 1)?;
            references[1].write(&input.mul(&input)?)
        })
        .unwrap();
        let entry = internal.body().entry_region_ref();
        let read = ValueId::new(entry.id(), entry.instructions()[0].outputs()[0]);
        assert!(plan(&internal).storage.iter().any(|(value, _)| *value == read));
    }

    #[test]
    fn test_plan_new_sliced_copies() {
        let array = ArrayType::new_static(DataType::U32, [32, 1024]);
        let parameters = vec![
            KernelParameter::whole_array(array.clone(), KernelParameterAccess::ReadOnly).unwrap(),
            KernelParameter::whole_array(array.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            KernelParameter::whole_array(array, KernelParameterAccess::ReadWrite).unwrap(),
        ];
        let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let [input, output, values] = references.as_slice() else { unreachable!() };
            let rows = |start, count| [ArraySliceAxis::new(start, count, 1), ArraySliceAxis::new(0, 1024, 1)];
            for start in [0, 16] {
                let axes = rows(start, 16);
                let tile = ReferenceView::new(input.clone())?.slice(&axes)?.read()?;
                ReferenceView::new(output.clone())?.slice(&axes)?.write(&tile)?;
            }

            // The shifted rows overlap, so all threads must finish reading them before the first write.
            let values = ReferenceView::new(values.clone())?;
            let tile = values.clone().slice(&rows(0, 8))?.read()?;
            values.slice(&rows(1, 8))?.write(&tile)
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new().with_maximum_scratch_bytes(32 * 1024);
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.shared_memory.bytes, 8 * 1024 * size_of::<u32>());
        let context = MlirContext::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        assert_serializes(&module);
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
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default()).unwrap();
        assert!(plan.uses_tmem);
        assert_eq!(plan.shared_memory.bytes, 20);
        assert_eq!(
            plan.storage.iter().map(|(_, value)| value.clone()).collect::<Vec<_>>(),
            vec![ArrayType::scalar(DataType::U32), ArrayType::scalar(DataType::U32)],
        );

        let definition = tmem_definition(Grid::empty(), &[512, 32]);
        let kernel = definition.verify().unwrap();

        // Splitting the rows reduces the first allocation to 256 columns per block. The smaller allocation
        // still occupies the minimum of 32 columns. A pinned single block cannot use this layout.
        let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::new()).unwrap();
        assert_eq!(plan.launch, Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap());
        assert_eq!(plan.matrix.live_columns[&definition.body().entry_region_ref().id()], 288);

        let result = Plan::new(&kernel, &target, &options, &KernelSchedule::default());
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
    fn test_plan_new_tmem_persistent_split() {
        // The grid cannot fit two blocks per program unless a smaller set of workers executes it in strides.
        let grid = Grid::new(vec![GridAxis::parallel((i32::MAX as usize).div_ceil(2))]).unwrap();
        let definition = tmem_definition(grid, &[256, 256, 256]);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new().with_persistent_workers(NonZeroUsize::new(3).unwrap());
        let plan = Plan::new(&kernel, &target, &Options::default(), &schedule).unwrap();
        assert_eq!(plan.launch.blocks_per_cluster(), 2);
        assert_eq!(plan.launch_blocks(&schedule).unwrap(), 6);
    }

    #[test]
    fn test_plan_new_tmem_allocation_exclusive() {
        let plan = |target: Target, columns: &[u16]| {
            let definition = tmem_definition(Grid::empty(), columns);
            let kernel = definition.verify().unwrap();
            let options = Options::default().with_launch(Launch::new(128).unwrap());
            Plan::new(&kernel, &target, &options, &KernelSchedule::new()).map_err(Error::into_cause)
        };
        for (major, minor) in [(10, 3), (11, 0)] {
            let target = Target::new(major, minor).unwrap().with_ptx_version(9, 4);
            assert!(matches!(
                plan(target, &[576]),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason })
                    if reason == "exclusive tensor memory requires compute capability 10.7 and 128 rows per block",
            ));
        }

        // Exactly 576 live columns still require a single allocation. Two ordinary allocations also retain
        // the 512-column limit, even on a target that supports exclusive allocations.
        for columns in [[544, 32], [512, 64]] {
            let target = Target::new(10, 7).unwrap().with_ptx_version(9, 4);
            assert!(matches!(
                plan(target, &columns),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason })
                    if reason == "live tensor memory allocations exceed 512 columns per CTA",
            ));
        }
    }

    #[test]
    fn test_plan_new_tmem_allocation_order() {
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let repeated = Grid::new(vec![GridAxis::sequential(2usize)]).unwrap();
        let plan = |grid, columns| {
            let definition = tmem_definition(grid, columns);
            let kernel = definition.verify().unwrap();
            Plan::new(&kernel, &target, &options, &KernelSchedule::default()).map_err(Error::into_cause)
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
        let target = Target::new(10, 0).unwrap();
        let plan = |programs: usize, workers, dynamic: bool, columns| {
            let definition = tmem_definition(Grid::new(vec![GridAxis::parallel(programs)]).unwrap(), columns);
            let kernel = definition.verify().unwrap();
            let schedule = KernelSchedule::new().with_persistent_workers(NonZeroUsize::new(workers).unwrap());
            let options = Options::default().with_launch(Launch::new(128).unwrap());
            let options = if dynamic {
                let choice = Schedule::ordinary(&LoopWork::new(&kernel).unwrap()).with_dynamic_grid().unwrap();
                options.with_loop_schedule(LoopSchedule::Explicit(choice))
            } else {
                options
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
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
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
            Plan::new(&kernel, &target, &options, &KernelSchedule::default()).map_err(Error::into_cause)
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
    fn test_ordinary_launch() {
        let warp = Launch::new(32).unwrap();
        let warpgroup = Launch::new(128).unwrap();
        let target = Target::new(9, 0).unwrap().with_maximum_shared_memory_bytes(96 * 1024).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new();

        for (definition, expected) in
            [(warp_mma_definition(), warp), (wgmma_accumulate_definition(64, [DataType::BF16; 2]), warpgroup)]
        {
            let kernel = definition.verify().unwrap();
            assert_eq!(Plan::new(&kernel, &target, &options, &schedule).unwrap().launch, expected);
        }

        // Pointwise work scales with the size of the window, independently of the number of programs.
        for (width, threads) in [(1, 32), (33, 64), (128, 128), (512, 128)] {
            let window = ParameterWindow::BlockIndices {
                block_shape: vec![width],
                boundary: BoundaryPolicy::InBounds,
                indices: vec![MappingExpression::GridCoordinate(0)],
            };
            let array = ArrayType::new_static(DataType::F32, [4 * width]);
            let call = KernelCallOperation::from_windows(
                Grid::new(vec![GridAxis::parallel(4)]).unwrap(),
                vec![
                    (array.clone(), KernelParameterAccess::ReadOnly, window.clone()),
                    (array, KernelParameterAccess::WriteOnly, window),
                ],
                vec![],
            )
            .unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let offset = references[0].context().full([width], 1.0f32)?;
                references[1].write(&references[0].read()?.add(&offset)?)
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            assert_eq!(Plan::new(&kernel, &target, &options, &schedule).unwrap().launch.threads_per_block(), threads);
            let pinned = options.clone().with_launch(warp);
            assert_eq!(Plan::new(&kernel, &target, &pinned, &schedule).unwrap().launch, warp);
        }

        // Only a tensor memory policy makes the two portable products candidates for a product schedule.
        let definition = product_loops::<128>();
        let kernel = definition.verify().unwrap();
        assert_eq!(ordinary_launch(&kernel, &options).unwrap(), (warp, 0, None));
        let ordinary = options.with_mma(Mma::Tmem).with_loop_schedule(LoopSchedule::Ordinary);
        assert_eq!(ordinary_launch(&kernel, &ordinary).unwrap(), (warpgroup, 2, None));

        let definition = product_loops::<64>();
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_mma(Mma::Wgmma);
        assert_eq!(Plan::new(&kernel, &target, &options, &schedule).unwrap().launch, warpgroup);
    }

    #[test]
    fn test_plan_new_warp_launch_fallback() {
        /// A portable product has work for two warps, but the native product that consumes it requires one.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn mixed(
            #[input(data_type = BF16, rank = 2)] input: &Array,
            #[input(data_type = U8, rank = 2)] packed: &Array,
            #[input(data_type = F8E4M3FN, rank = 2)] scales: &Array,
            #[input(data_type = F32, rank = 0)] scale: &Array,
            #[output(data_type = F32, shape = [16, 16])] output: &mut Array,
        ) {
            let matrix = input.load();
            let sum = matrix.dot::<f32>(matrix);
            let values = packed.load();
            let factors = scales.load();
            output.store(nvfp4_matmul(values, values, factors, factors, sum, scale.load()));
        }

        let definition = mixed::definition(
            &ArrayType::new_static(DataType::BF16, [16, 16]),
            &ArrayType::new_static(DataType::U8, [16, 32]),
            &ArrayType::new_static(DataType::F8E4M3FN, [16, 4]),
            &ArrayType::scalar(DataType::F32),
        )
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(12, 0).unwrap();
        let options = Options::default().with_mma(Mma::Warp);
        let schedule = KernelSchedule::new();
        let wide = Launch::new(64).unwrap();
        assert_eq!(ordinary_launch(&kernel, &options).unwrap().0, wide);
        assert_eq!(Plan::new(&kernel, &target, &options, &schedule).unwrap().launch, Launch::new(32).unwrap());

        let pinned = options.with_launch(wide);
        assert!(matches!(
            Plan::new(&kernel, &target, &pinned, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.nvfp4", .. }),
        ));
    }

    #[test]
    fn test_plan_new_tmem_target() {
        let definition = tmem_definition(Grid::empty(), &[32]);
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::default();

        let target = Target::new(12, 1).unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                if reason == "`tcgen05` requires compute capability 10.0, 10.1, 10.3, 10.7, or 11.0 in the pinned compiler",
        ));

        let target = Target::new(10, 0).unwrap();
        let options = options.with_launch(Launch::new(32).unwrap());
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                if reason == "`tcgen05` requires 128 or 192 threads per block",
        ));
    }

    #[test]
    fn test_plan_new_tmem_i8() {
        let accumulate = Accumulation::Constant(false);
        let dense = TmemOperation::Mma { accumulate, left_in_tmem: false };
        let sparse = TmemOperation::MmaSparse { accumulate, left_in_tmem: true };
        for product in [dense, sparse] {
            let contraction = if product.sparse() { 128 } else { 64 };
            let mut inputs = vec![matrix(DataType::I8, 128, 64), matrix(DataType::I8, contraction, 32)];
            if product.sparse() {
                let metadata = ArrayType::new_static(DataType::U8, [1, 1, 128, 16]);
                inputs.push(Array::new(metadata, vec![0x44; 128 * 16]).unwrap());
            }
            inputs.push(matrix(DataType::I32, 128, 32));
            let definition = tmem_product(product, &inputs, inputs.len() - 1, TmemOperation::Load, false, 1);
            let kernel = definition.verify().unwrap();
            let plan = |minor| {
                let target = Target::new(10, minor).unwrap().with_maximum_shared_memory_bytes(96 * 1024).unwrap();
                Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).map_err(Error::into_cause)
            };

            // The same target can still copy and load the packed input. Only the multiplication is unavailable.
            plan(0).unwrap();
            for minor in [3, 7] {
                assert!(matches!(
                    plan(minor),
                    Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                        if reason == "`tcgen05.mma` with `i8` inputs requires compute capability 10.0, 10.1, or 11.0",
                ));
            }
        }
    }

    #[test]
    fn test_plan_new_tmem_slice_index() {
        let mlir_context = MlirContext::new();
        let matrix = ArrayType::new_static(DataType::F32, [128, 32]);
        let parameters = [matrix, ArrayType::scalar(DataType::U32)]
            .map(|array| (array, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray));
        let grid = Grid::new(vec![GridAxis::parallel(4)]).unwrap();
        let call = KernelCallOperation::from_windows(grid, parameters.into(), vec![]).unwrap();
        let plan = |mask, bound| {
            let definition = KernelDefinition::trace(call.clone(), |(references, coordinates)| {
                let context = references[0].context();
                let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
                let allocation = context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0);
                let store = Extension(Tmem(TmemOperation::Store));
                context.bind(store, vec![], &[references[0].read()?, allocation.clone()])?;

                let bound = context.scalar::<u32>(bound)?;
                let index = if mask {
                    references[1].read()?.and(&bound)?
                } else {
                    coordinates[0].to_scalar()?.convert_element_type(DataType::U32)?.rem(&bound)?
                };
                let load = TmemOperation::Load.with_slice(0, TmemSlice::new(0, 16)?.with_index(16, 2)?)?;
                context.bind(Extension(GpuOperation::TmemAccess(load)), vec![], &[allocation.clone(), index])?;
                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &[allocation])?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            Compiler
                .module(&mlir_context, &kernel, &target, &Options::default(), &KernelSchedule::default())
                .map_err(Error::into_cause)
        };

        for (mask, bound) in [(true, 1), (false, 2)] {
            plan(mask, bound).unwrap();
        }

        for (mask, bound) in [(true, 2), (false, 3), (false, 0)] {
            assert!(matches!(
                plan(mask, bound),
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem.load", reason })
                    if reason == "tensor memory slice at input 0 requires a uniform index proven in 0..2",
            ));
        }
    }

    #[test]
    fn test_plan_new_tmem_slice_alignment() {
        let rows = 128;
        let columns = 32;
        let input = TmemOperation::AllocateInput { rows, columns, data_type: DataType::F16 };
        let scales = TmemOperation::AllocateScales { rows, blocks: 8, data_type: DataType::F8E4M3FN };
        for (allocate, operation, start, width, alignment) in [
            // Four F16 values fill just two packed input columns.
            (input, TmemOperation::Store, 4, 16, 8),
            // Padding a partial tile would overwrite scales 2 and 3.
            (scales, TmemOperation::CopyScales, 0, 2, 4),
        ] {
            let data_type = if operation == TmemOperation::Store { DataType::F16 } else { DataType::F8E4M3FN };
            let matrix = ArrayType::new_static(data_type, [usize::from(rows), usize::from(width)]);
            let parameter = KernelParameter::whole_array(matrix, KernelParameterAccess::ReadOnly).unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let allocation = context.bind(Extension(Tmem(allocate)), vec![], &[])?.remove(0);
                let access = operation.with_slice(1, TmemSlice::new(start, width)?)?;
                let inputs = [references[0].read()?, allocation.clone()];
                let token = context.bind(Extension(GpuOperation::TmemAccess(access)), vec![], &inputs)?;
                if operation == TmemOperation::CopyScales {
                    context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
                    context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
                }
                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &[allocation])?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default());
            assert!(matches!(
                plan.map_err(Error::into_cause),
                Err(Error::Unsupported { operation: name, reason })
                    if name == operation.name()
                        && reason == format!("tensor memory slice at input 1 requires alignment to {alignment} logical columns"),
            ));
        }
    }

    #[test]
    fn test_plan_new_tmem_cluster_membership() {
        let call = tmem_definition(Grid::empty(), &[32]).operation().clone();
        let accumulator = |rows| TmemOperation::Allocate { rows, columns: 32, data_type: DataType::F32 };
        let target = Target::new(10, 0).unwrap();
        let plan = |allocate, options: &Options| {
            let definition = KernelDefinition::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                let allocation = context.bind(Extension(Tmem(allocate)), vec![], &[])?;
                context.bind(Extension(Tmem(TmemOperation::Release)), vec![], &allocation)?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            Plan::new(&kernel, &target, options, &KernelSchedule::new()).map_err(Error::into_cause)
        };

        // A 128-row accumulator prefers one block when unpinned. Scale rows alone never imply a cluster.
        for (allocate, blocks) in [
            (accumulator(128), 1),
            (accumulator(256), 2),
            (TmemOperation::AllocateInput { rows: 256, columns: 32, data_type: DataType::F32 }, 2),
            (TmemOperation::AllocateSparseMetadata { rows: 256, contraction: 128 }, 2),
            (TmemOperation::AllocateScales { rows: 256, blocks: 1, data_type: DataType::F8E8M0FNU }, 1),
        ] {
            let expected = Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap();
            assert_eq!(plan(allocate, &Options::default()).unwrap().launch, expected);
        }

        for (blocks, allocate, expected) in [
            (1, accumulator(64), None),
            (2, accumulator(128), None),
            (4, accumulator(128), None),
            (6, accumulator(256), None),
            (8, TmemOperation::AllocateInput { rows: 256, columns: 32, data_type: DataType::F32 }, None),
            (
                1,
                accumulator(256),
                Some("tensor memory accumulator rows must equal 64 or 128 times the blocks per program"),
            ),
            (
                2,
                accumulator(64),
                Some("tensor memory accumulator rows must equal 64 or 128 times the blocks per program"),
            ),
            (
                2,
                TmemOperation::Allocate { rows: 256, columns: 48, data_type: DataType::F32 },
                Some("tensor memory accumulators of two blocks require a multiple of 32 columns"),
            ),
            (
                2,
                TmemOperation::AllocateInput { rows: 128, columns: 32, data_type: DataType::F32 },
                Some("tensor memory rows must equal 128 times the blocks per program"),
            ),
            (
                2,
                TmemOperation::AllocateSparseMetadata { rows: 128, contraction: 128 },
                Some("sparse metadata requires 128 rows per block"),
            ),
        ] {
            let options =
                Options::default().with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap());
            match (plan(allocate, &options), expected) {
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
        let target = Target::new(10, 0).unwrap();
        for (blocks, data_type, columns, supported) in [
            (2, DataType::BF16, 96, true),
            (2, DataType::BF16, 512, false),
            (2, DataType::I8, 96, true),
            (6, DataType::BF16, 96, true),
        ] {
            let launch = Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap();
            let options = Options::default().with_launch(launch);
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
                let product = TmemOperation::Mma { accumulate: false.into(), left_in_tmem: false };
                let token = bind(product, &[references[0].read()?, references[1].read()?, accumulator.clone()])?;
                bind(TmemOperation::Commit, &token)?;
                bind(TmemOperation::Wait, &token)?;
                bind(TmemOperation::Release, &[accumulator])?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default());
            if supported {
                // One block packs half of each matrix regardless of the number of other pairs in the cluster.
                let plan = plan.unwrap();
                let [(_, inputs)] = plan.instruction_scratch.as_slice() else { panic!("expected one product") };
                assert_eq!(
                    inputs,
                    &[128 * 32, 32 * (columns / 2)].map(|size| ArrayType::new_static(data_type, [size]))
                );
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
    fn test_plan_new_tmem_accumulation_predicate() {
        // A single block publishes even a mutable scalar to all its threads. Two blocks can rely on the same
        // value only if no participant can change it.
        let target = Target::new(10, 0).unwrap();
        let plan = |access, blocks| {
            let parameters = [
                (ArrayType::new_static(DataType::BF16, [128, 16]), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(DataType::BF16, [16, 32]), KernelParameterAccess::ReadOnly),
                (ArrayType::scalar(DataType::Boolean), access),
            ]
            .map(|(array, access)| KernelParameter::whole_array(array, access).unwrap());
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation, inputs: &[_]| context.bind(Extension(Tmem(operation)), vec![], inputs);
                let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
                let sum = bind(allocate, &[])?;
                bind(TmemOperation::Store, &[context.zeros::<f32>([128, 32])?, sum[0].clone()])?;
                let product = TmemOperation::Mma { accumulate: Accumulation::Runtime, left_in_tmem: false };
                let inputs = [references[0].read()?, references[1].read()?, sum[0].clone(), references[2].read()?];
                let token = bind(product, &inputs)?;
                bind(TmemOperation::Commit, &token)?;
                bind(TmemOperation::Wait, &token)?;
                bind(TmemOperation::Release, &sum)?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let launch = Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap();
            let options = Options::default().with_launch(launch);
            Plan::new(&kernel, &target, &options, &KernelSchedule::default()).map_err(Error::into_cause)
        };

        plan(KernelParameterAccess::ReadWrite, 1).unwrap();
        plan(KernelParameterAccess::ReadOnly, 2).unwrap();
        assert!(matches!(
            plan(KernelParameterAccess::ReadWrite, 2),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma", reason })
                if reason == "the accumulation predicate must be uniform across both blocks",
        ));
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
            let target = Target::new(10, 0).unwrap();
            let options = Options::default().with_launch(Launch::new(128).unwrap());
            let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default());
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
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap());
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
                    finish(bind(TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false }, &product)?)?;
                }
                for allocation in scales.iter().chain(&accumulators) {
                    bind(TmemOperation::Release, std::slice::from_ref(allocation))?;
                }
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let result = Plan::new(&kernel, &target, &options, &KernelSchedule::default());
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
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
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
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let input = TmemOperation::AllocateInput { rows: 128, columns: 32, data_type: DataType::F16 };
        let accumulator = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F16 };
        let product = TmemOperation::Mma { accumulate: false.into(), left_in_tmem: false };
        let product_left_in_tmem = TmemOperation::Mma { accumulate: false.into(), left_in_tmem: true };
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
            let result = Plan::new(&kernel, &target, &options, &KernelSchedule::default());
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
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let input = TmemOperation::AllocateInput { rows: 128, columns: 64, data_type: DataType::F8E4M3FN };
        let scales = TmemOperation::AllocateScales { rows: 128, blocks: 64, data_type: DataType::F8E4M3FN };
        let dense = TmemOperation::Mma { accumulate: false.into(), left_in_tmem: true };
        let scaled = TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false };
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
            let result = Plan::new(&kernel, &target, &options, &KernelSchedule::default());
            let reason = result.err().map(|error| match error.into_cause() {
                Error::Unsupported { reason, .. } => reason,
                error => panic!("unexpected error {error}"),
            });
            assert_eq!(reason.as_deref(), expected);
        }
    }

    #[test]
    fn test_validate_tmem_product_sparse_fp4() {
        let product = TmemOperation::MmaSparseBlockScaled { accumulate: false.into() };
        for tiles in [1, 2] {
            // Each selector addresses a packed pair on 10.0 and an individual element on 10.7. Both products
            // have 256 logical contraction positions, so the latter needs twice as many selector tiles.
            let metadata = ArrayType::new_static(DataType::U8, [1, tiles, 128, 16]);
            let inputs = [
                matrix(DataType::U8, 128, 64),
                matrix(DataType::U8, 32, 128),
                matrix(DataType::F8E4M3FN, 128, 8),
                matrix(DataType::F8E4M3FN, 32, 8),
                Array::new(metadata, vec![0x44; tiles * 128 * 16]).unwrap(),
                matrix(DataType::F32, 128, 32),
            ];
            let definition = tmem_product(product, &inputs, 5, TmemOperation::Load, false, 1);
            let kernel = definition.verify().unwrap();
            for minor in [0, 7] {
                let target = Target::new(10, minor)
                    .unwrap()
                    .with_ptx_version(9, 4)
                    .with_maximum_shared_memory_bytes(96 * 1024)
                    .unwrap();
                let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::new());
                if (minor == 7) == (tiles == 2) {
                    plan.unwrap();
                } else {
                    let selectors = if minor == 7 { "2:4 selectors" } else { "4:8 selectors" };
                    assert!(matches!(
                        plan.map_err(Error::into_cause),
                        Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma_sparse_block_scaled", reason })
                            if reason.ends_with(selectors),
                    ));
                }
            }
        }
    }

    #[test]
    fn test_plan_new_tmem_sparse_alignment() {
        // Only the right matrix needs a packing buffer, so its 64-byte swizzle applies to the first slot.
        let parameters = [
            ArrayType::new_static(DataType::BF16, [128, 32]),
            ArrayType::new_static(DataType::BF16, [64, 32]),
            ArrayType::new_static(DataType::U8, [1, 1, 128, 16]),
        ]
        .map(|array| KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let bind = |operation, values: &[_]| context.bind(Extension(Tmem(operation)), vec![], values);
            let finish = |token: Vec<_>| {
                bind(TmemOperation::Commit, &token)?;
                bind(TmemOperation::Wait, &token)
            };
            let allocate = TmemOperation::AllocateInput { rows: 128, columns: 32, data_type: DataType::BF16 };
            let left = bind(allocate, &[])?.remove(0);
            let metadata = bind(TmemOperation::AllocateSparseMetadata { rows: 128, contraction: 128 }, &[])?.remove(0);
            let sum =
                bind(TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 }, &[])?.remove(0);
            bind(TmemOperation::Store, &[references[0].read()?, left.clone()])?;
            finish(bind(TmemOperation::CopySparseMetadata, &[references[2].read()?, metadata.clone()])?)?;

            let product = TmemOperation::MmaSparse { accumulate: false.into(), left_in_tmem: true };
            let access = product.with_slice(2, TmemSlice::new(64, 64)?)?;
            let inputs = [left.clone(), references[1].read()?, metadata.clone(), sum.clone()];
            finish(context.bind(Extension(GpuOperation::TmemAccess(access)), vec![], &inputs)?)?;
            for allocation in [sum, metadata, left] {
                bind(TmemOperation::Release, &[allocation])?;
            }
            Ok(())
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::default()).unwrap();
        let (right, alignment) = plan.shared_memory.buffers.last().unwrap();
        assert_eq!(right, &ArrayType::new_static(DataType::BF16, [64 * 32]));
        assert_eq!(*alignment, pipeline::MATRIX_ALIGNMENT);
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
                let operation = TmemOperation::MmaBlockScaled { accumulate: false.into(), left_in_tmem: false };
                let token = context.bind(Extension(Tmem(operation)), vec![], &inputs)?;
                context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
                context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            let options = Options::default().with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap());
            Plan::new(&kernel, &target, &options, &KernelSchedule::default()).map_err(Error::into_cause)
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
    fn test_plan_new_tmem_scale_slices() {
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let data_type = DataType::F8E8M0FNU;
        for blocks in [1, 2] {
            // One block can share the scales between both operands and products of different widths. In a
            // cluster, the right scales cover all 256 output columns, split between two warp pairs, while the
            // left scales must occupy a separate allocation partitioned between the blocks.
            let (rows, columns, products): (u16, u16, &[(u16, u16)]) =
                if blocks == 1 { (128, 16, &[(8, 132), (16, 4)]) } else { (256, 256, &[(256, 4)]) };
            let mut arrays = vec![ArrayType::new_static(data_type, [usize::from(rows), 136])];
            if blocks == 2 {
                arrays.push(ArrayType::new_static(data_type, [128, 4]));
            }
            for &(width, scales) in products {
                let bytes = usize::from(scales) * 8;
                arrays.push(ArrayType::new_static(DataType::U8, [128, bytes]));
                arrays.push(ArrayType::new_static(DataType::U8, [usize::from(width), bytes]));
            }

            let parameters = arrays
                .into_iter()
                .map(|array| KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap())
                .collect();
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation, values: &[_]| context.bind(Extension(Tmem(operation)), vec![], values);
                let finish = |token: Vec<_>| {
                    bind(TmemOperation::Commit, &token)?;
                    bind(TmemOperation::Wait, &token)
                };
                let mut parameters = references.iter();
                let mut copy = |rows, blocks| -> Result<_, ProgramError> {
                    let allocate = TmemOperation::AllocateScales { rows, blocks, data_type };
                    let scales = bind(allocate, &[])?.remove(0);
                    finish(bind(TmemOperation::CopyScales, &[parameters.next().unwrap().read()?, scales.clone()])?)?;
                    Ok(scales)
                };

                let right = copy(rows, 136)?;
                let sum = TmemOperation::Allocate { rows: 128, columns, data_type: DataType::F32 };
                let sum = bind(sum, &[])?.remove(0);
                let left = if blocks == 1 { right.clone() } else { copy(128, 4)? };
                for &(width, scales) in products {
                    let product = TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false };
                    let mut access = product.with_slice(3, TmemSlice::new(136 - scales, scales)?)?;
                    if blocks == 1 {
                        access = access.with_slice(2, TmemSlice::new(0, scales)?)?;
                        access = access.with_slice(4, TmemSlice::new(0, width)?)?;
                    }

                    let inputs = [
                        parameters.next().unwrap().read()?,
                        parameters.next().unwrap().read()?,
                        left.clone(),
                        right.clone(),
                        sum.clone(),
                    ];
                    finish(context.bind(Extension(GpuOperation::TmemAccess(access)), vec![], &inputs)?)?;
                }

                if blocks == 2 {
                    bind(TmemOperation::Release, &[left])?;
                }
                bind(TmemOperation::Release, &[sum])?;
                bind(TmemOperation::Release, &[right])?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let launch = Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap();
            let options = Options::default().with_launch(launch);
            let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default()).unwrap();
            let columns = plan.matrix.columns.values().sum::<usize>();
            assert_eq!(columns, if blocks == 1 { 256 + 32 } else { 256 + 128 + 32 });
        }
    }

    #[test]
    fn test_row_scales() {
        // Copy scales before the loop, then use them through loop carries. Selecting half the columns doubles
        // the number of elements per scale without changing the allocation.
        let data_type = DataType::F8E4M3FN;
        let parameters = [
            ArrayType::new_static(DataType::U8, [128, 128]),
            ArrayType::new_static(DataType::U8, [32, 128]),
            ArrayType::new_static(data_type, [128, 16]),
        ]
        .map(|array| KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let plan = |target: &Target, shared, sliced| {
            let definition = KernelDefinition::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                let bind = |operation, values: &[_]| context.bind(Extension(Tmem(operation)), vec![], values);
                let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
                let sum = bind(allocate, &[])?.remove(0);
                let copy = || -> Result<_, ProgramError> {
                    let allocate = TmemOperation::AllocateScales { rows: 128, blocks: 16, data_type };
                    let scales = bind(allocate, &[])?.remove(0);
                    let token = bind(TmemOperation::CopyScales, &[references[2].read()?, scales.clone()])?;
                    bind(TmemOperation::Commit, &token)?;
                    bind(TmemOperation::Wait, &token)?;
                    Ok(scales)
                };
                let state = vec![references[0].read()?, references[1].read()?, copy()?, copy()?, sum];
                let state = context.for_loop(0..2, None, state, |index, state| {
                    let context = index.context();
                    let product = TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false };
                    let operation = if sliced {
                        let slice = TmemSlice::new(0, 8)?;
                        GpuOperation::TmemAccess(product.with_slice(2, slice)?.with_slice(3, slice)?)
                    } else {
                        Tmem(product)
                    };
                    let mut inputs = state.clone();
                    if shared {
                        inputs[3] = inputs[2].clone();
                    }
                    let token = context.bind(Extension(operation), vec![], &inputs)?;
                    context.bind(Extension(Tmem(TmemOperation::Commit)), vec![], &token)?;
                    context.bind(Extension(Tmem(TmemOperation::Wait)), vec![], &token)?;
                    Ok(state)
                })?;
                for allocation in &state[2..] {
                    bind(TmemOperation::Release, std::slice::from_ref(allocation))?;
                }
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            Plan::new(&kernel, target, &Options::default(), &KernelSchedule::new()).map_err(Error::into_cause)
        };

        let target = Target::new(10, 7).unwrap().with_maximum_shared_memory_bytes(96 * 1024).unwrap();
        assert!(plan(&target, false, false).unwrap().matrix.row_scales.is_empty());
        let target = target.with_ptx_version(9, 4);
        // The allocation, loop input and loop result must all use the same layout.
        let scales = plan(&target, false, false).unwrap().matrix.row_scales;
        assert_eq!(scales.len(), 3);
        assert!(plan(&target, true, false).unwrap().matrix.row_scales.is_empty());
        assert!(plan(&target, false, true).unwrap().matrix.row_scales.is_empty());

        let target = Target::new(10, 3).unwrap();
        assert!(matches!(
            plan(&target, false, true),
            Err(Error::Unsupported { operation: "mosaic_gpu.tmem.mma_nvfp4", reason })
                if reason.ends_with("require compute capability 10.7"),
        ));
    }

    #[test]
    fn test_plan_tensor_allocations_row_scales() {
        let target = Target::new(10, 7)
            .unwrap()
            .with_ptx_version(9, 4)
            .with_maximum_shared_memory_bytes(227 * 1024)
            .unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap());
        let product = TmemOperation::MmaNvfp4 { accumulate: false.into(), left_in_tmem: false };
        for (columns, rows, expected) in [(32, 32, 32), (64, 64, 32), (64, 256, 64)] {
            // A row of 32 scales occupies eight columns in the lane layout. The smallest allocation holds 32.
            // A padded right matrix with 256 rows needs 64 columns and forces the preceding allocation to match.
            let inputs = [
                matrix(DataType::U8, 256, 256),
                matrix(DataType::U8, columns, 256),
                matrix(DataType::F8E5M3FNU, 256, 32),
                matrix(DataType::F8E5M3FNU, rows, 32),
                matrix(DataType::F32, 256, columns),
            ];
            let definition = tmem_product(product, &inputs, 2, TmemOperation::Load, false, 1);
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::new()).unwrap();
            let matrix = &plan.matrix;
            assert_eq!(matrix.row_scales.len(), 1);
            let left = matrix.row_scales.iter().next().unwrap();
            assert_eq!(matrix.columns[left], expected);
            assert_eq!(matrix.live_columns[&left.region()], columns + 2 * expected);
        }
    }

    #[test]
    fn test_plan_new_tmem_scale_capacity() {
        // Two disjoint sets of 132 scales require all 512 columns, whether in one allocation or two.
        let call = tmem_definition(Grid::empty(), &[32]).operation().clone();
        for sets in [&[132, 132][..], &[264]] {
            let definition = KernelDefinition::trace(call.clone(), |(references, _)| {
                let context = references[0].context();
                let bind = |operation, values: &[_]| context.bind(Extension(Tmem(operation)), vec![], values);
                let mut live = Vec::new();
                for &blocks in sets {
                    let scales = TmemOperation::AllocateScales { rows: 128, blocks, data_type: DataType::F8E8M0FNU };
                    live.push(bind(scales, &[])?);
                }
                live.push(bind(TmemOperation::Allocate { rows: 128, columns: 8, data_type: DataType::F32 }, &[])?);
                for allocation in live {
                    bind(TmemOperation::Release, &allocation)?;
                }
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            let options = Options::default().with_launch(Launch::new(128).unwrap());
            let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default());
            let error = plan.err().expect("an accumulator must exceed the remaining capacity").into_cause();
            assert!(
                matches!(
                    &error,
                    Error::Unsupported { operation: "mosaic_gpu.tmem.allocate", reason }
                        if reason == "live tensor memory allocations exceed 512 columns per CTA",
                ),
                "{error}"
            );
        }
    }

    #[test]
    fn test_plan_new_tmem_scale_copy() {
        // Both unsigned formats copy the same bytes. The target restriction applies only at the product.
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        for data_type in [DataType::F8E8M0FNU, DataType::F8E5M3FNU] {
            let definition = scale_definition(data_type, true, None);
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default()).unwrap();
            assert!(plan.uses_tmem);
            assert_eq!(plan.shared_memory.bytes, 664);
            assert_eq!(
                plan.instruction_scratch.iter().map(|(_, types)| types.clone()).collect::<Vec<_>>(),
                vec![vec![ArrayType::new_static(DataType::U8, [512])]],
            );
        }
    }

    #[test]
    fn test_plan_new_tmem_signed_scale_storage() {
        let definition = scale_definition(DataType::F8E4M3FN, true, None);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::default()).unwrap();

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
            Plan::new(&kernel, &target, &options, &KernelSchedule::default().with_maximum_scratch_bytes(919),),
            Err(Error::SharedMemory { required: 920, maximum: 919 }),
        ));
    }

    #[test]
    fn test_plan_new_tmem_pending_scalar_read() {
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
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
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let schedule = KernelSchedule::default();
        let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
        let product = TmemOperation::Mma { accumulate: false.into(), left_in_tmem: false };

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
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
        let result = Plan::new(&kernel, &target, &options, &KernelSchedule::default());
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

        let clustered = options.with_launch(Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap());
        assert!(matches!(
            Plan::new(&kernel, &target, &clustered, &schedule),
            Err(Error::Invalid { message }) if message == "flattened grid exceeds the native launch dimension range",
        ));
    }

    #[test]
    fn test_plan_new_cluster_pairs() {
        /// The only tile store can signal a dependent launch if every block participates.
        #[kernel(crate = "ryft_kernels")]
        fn double(#[inout(data_type = F32, rank = 1)] values: &mut Array) {
            let tiles = values.tiles([4]).pad(0.0);
            let tile = tiles.load([0u32]);
            tiles.store([0u32], tile + tile);
        }

        let definition = double::definition(&ArrayType::new_static(DataType::F32, [4])).unwrap();
        let kernel = definition.verify().unwrap();
        let launch = Launch::new(32).unwrap().with_blocks_per_cluster(4).unwrap();
        let options = Options::default().with_launch(launch);
        let schedule = KernelSchedule::new();
        let target = Target::new(9, 0).unwrap().with_ptx_version(7, 8);
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule),
            Err(Error::Unsupported { operation: "kernel_call", reason })
                if reason == "synchronizing independent block pairs requires PTX 8.0 or later",
        ));

        let target = target.with_ptx_version(8, 0);
        Plan::new(&kernel, &target, &options, &schedule).unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let choice = Schedule::ordinary(&work).with_dependent_launch(&work.entry().store(0).unwrap()).unwrap();
        let options = options.with_loop_schedule(LoopSchedule::Explicit(choice));
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule),
            Err(Error::Invalid { message }) if message == "dependent launches require one program per cluster",
        ));
    }

    #[test]
    fn test_plan_launch_blocks() {
        let target = Target::new(10, 0).unwrap();
        let plan = |blocks, programs, schedule: &KernelSchedule, dynamic| {
            let grid = Grid::new(vec![GridAxis::parallel(programs)]).unwrap();
            let call = KernelCallOperation::new(grid, vec![]).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
            let kernel = definition.verify().unwrap();
            let launch = Launch::new(32).unwrap().with_blocks_per_cluster(blocks).unwrap();
            let mut options = Options::default().with_launch(launch);
            if dynamic {
                let choice = Schedule::ordinary(&LoopWork::new(&kernel).unwrap()).with_dynamic_grid().unwrap();
                options = options.with_loop_schedule(LoopSchedule::Explicit(choice));
            }
            Plan::new(&kernel, &target, &options, schedule)
        };

        // Round the number of workers up to a whole cluster. A worker counts one program, even when two
        // blocks share it. Unassigned pairs in the final cluster have no work.
        let schedule = KernelSchedule::new();
        for (blocks, programs, expected) in [(4, 0, 4), (4, 3, 8), (6, 6, 12), (8, 5, 16)] {
            let plan = plan(blocks, programs, &schedule, false).unwrap();
            assert_eq!(plan.launch_blocks(&schedule).unwrap(), expected);
            assert_eq!(plan.parallel_count(), programs);
            assert_eq!(plan.pair_barriers, Some(0));
            assert_eq!(plan.shared_memory.bytes, 32);
        }

        let persistent = schedule.with_persistent_workers(NonZeroUsize::new(3).unwrap());
        let workers = plan(4, 17, &persistent, false).unwrap();
        assert_eq!(workers.launch_blocks(&persistent).unwrap(), 8);
        assert_eq!(workers.persistent_workers(&persistent).unwrap().get(), 3);

        // The pair barriers cannot alias the cancellation response. Reusing a cluster requires at least two
        // clusters of work and cancellation ignores a smaller persistent worker count.
        let single = plan(8, 4, &persistent, true).unwrap();
        assert!(!single.repeats_programs(&persistent));
        let dynamic = plan(8, 5, &persistent, true).unwrap();
        assert!(dynamic.repeats_programs(&persistent));
        assert_eq!(dynamic.launch_blocks(&persistent).unwrap(), 16);
        assert_eq!((dynamic.pair_barriers, dynamic.grid_claim), (Some(0), Some(1)));
        assert_eq!(dynamic.shared_memory.bytes, 56);
        assert!(matches!(
            plan(8, 5, &schedule.with_maximum_scratch_bytes(31), false),
            Err(Error::SharedMemory { required: 32, maximum: 31 }),
        ));

        // The final idle pair would push the physical grid past the signed limit.
        let maximum = i32::MAX as usize / 2;
        assert!(matches!(
            plan(4, maximum, &schedule, false),
            Err(Error::Invalid { message }) if message == "flattened grid exceeds the native launch dimension range",
        ));
        assert_eq!(plan(4, maximum, &persistent, false).unwrap().launch_blocks(&persistent).unwrap(), 8);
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
        let target = Target::new(10, 0).unwrap();
        let target = target.with_maximum_shared_memory_bytes(96 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_tma(true);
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
    fn test_plan_matrix_parameters_sliced_stores() {
        // One load must survive the other two. The latter can write their slices directly if both the start
        // and the row stride preserve vector alignment. Otherwise they share one temporary.
        for (width, first, direct) in [(128, 32, true), (128, 33, false), (127, 32, false)] {
            let tile = ArrayType::new_static(DataType::F32, [128, 32]);
            let output = ArrayType::new_static(DataType::F16, [128, width]);
            let parameters = vec![
                KernelParameter::whole_array(tile.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap(),
            ];
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let [input, output] = references.as_slice() else { unreachable!() };
                let context = input.context();
                let bind = |operation, inputs: &[_]| context.bind(Extension(Tmem(operation)), vec![], inputs);
                let allocation = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
                let sum = bind(allocation, &[])?;
                bind(TmemOperation::Store, &[input.read()?, sum[0].clone()])?;
                output.write(&context.full([128, width], f16::ZERO)?)?;
                let slice = |start| {
                    let axes = [ArraySliceAxis::new(0, 128, 1), ArraySliceAxis::new(start, 32, 1)];
                    ReferenceView::new(output.clone())?.slice(&axes)
                };
                let saved = bind(TmemOperation::Load, &sum)?;
                for column in [first, first + 32] {
                    let value = bind(TmemOperation::Load, &sum)?[0].convert_element_type(DataType::F16)?;
                    slice(column)?.write(&value)?;
                }
                slice(0)?.write(&saved[0].convert_element_type(DataType::F16)?)?;
                bind(TmemOperation::Release, &sum)?;
                Ok(())
            })
            .unwrap();

            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(96 * 1024).unwrap();
            let options = Options::default().with_tma(true);
            let schedule = KernelSchedule::new();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            assert_eq!(plan.matrix.store_windows.len(), if direct { 2 } else { 0 });
            assert!(plan.matrix.stores.is_empty());
            let copies = plan.storage.iter().filter(|(_, array)| *array == tile).count();
            assert_eq!(copies, if direct { 1 } else { 2 });
            let context = MlirContext::new();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            assert_serializes(&module);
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
            let target = Target::new(10, 0).unwrap();
            let options = options.clone().with_launch(Launch::new(threads).unwrap());
            let schedule = KernelSchedule::new().with_maximum_scratch_bytes(bytes);
            let plan = Plan::new(&definition.verify().unwrap(), &target, &options, &schedule).unwrap();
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
    fn test_plan_plan_scalar_loads_padded_window() {
        let tile = ArrayType::new_static(DataType::F32, [128]);
        let position = ArrayType::new_static(DataType::U32, [1]);
        for access in [KernelParameterAccess::ReadOnly, KernelParameterAccess::ReadWrite] {
            let parameters = vec![
                KernelParameter::whole_array(tile.clone(), KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(position.clone(), access).unwrap(),
                KernelParameter::whole_array(tile.clone(), KernelParameterAccess::WriteOnly).unwrap(),
            ];
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let offset = references[1].read()?.reshape([])?;
                let bounds = DimensionBounds::non_negative(Some(u32::MAX as usize + 1))?;
                let dimension = DimensionType::new("start", bounds);
                let operation = DimensionFromScalarOperation::new(dimension)
                    .with_input_types(&[ArrayType::scalar(DataType::U32).into()])?;
                let start = context.bind(ArrayIrOperation::DimensionFromScalar(operation), vec![], &[offset])?;
                let padding = context.full::<f32>([], -1.0)?;
                let load = TileLoadOperation::new(vec![128], BoundaryPolicy::Masked)?;
                let inputs = [references[0].clone(), start[0].clone(), padding];
                references[2].write(&context.bind(load, vec![], &inputs)?[0])
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(9, 0).unwrap();
            let options = Options::default();
            let schedule = KernelSchedule::new();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();

            // Only the mutable offset needs a shared snapshot. The scalar padding stays in a register in both cases.
            let shared = |array: &ArrayType| plan.storage.iter().any(|(_, stored)| stored == array);
            assert_eq!(shared(&position), access == KernelParameterAccess::ReadWrite);
            assert_eq!(shared(&ArrayType::scalar(DataType::U32)), access == KernelParameterAccess::ReadWrite);
            assert!(!shared(&ArrayType::scalar(DataType::F32)));

            let context = MlirContext::new();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            assert_serializes(&module);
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
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap());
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
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            let resources = plan.loop_resources(&kernel);
            assert_eq!(loops.iter().map(|&region| resources[region].columns).collect::<Vec<_>>(), [columns; 2]);
        }
    }

    #[test]
    fn test_plan_loop_storage_after_writes() {
        /// Updates the whole input twice and then negates each tile, including the one-element tail.
        #[kernel(crate = "ryft_kernels")]
        fn update(#[inout(data_type = F32, rank = 1)] values: &mut Array) {
            for _step in 0..2 {
                let current = values.load();
                values.store(current + current);
            }

            let tiles = values.tiles([128]).pad(0.0);
            for index in 0..2 {
                let current = tiles.load([index]);
                tiles.store([index], -current);
            }
        }

        // The first loop needs two buffers of 516 bytes, separated by 12 bytes for alignment. The second loop
        // reuses their storage for two tiles of 512 bytes. Neither loop can overwrite its own input before the store.
        let definition = update::definition(&ArrayType::new_static(DataType::F32, [129])).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new().with_maximum_scratch_bytes(1044);
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.shared_memory.offsets, [0, 528, 0, 512]);
        let context = MlirContext::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        assert_serializes(&module);
    }

    #[test]
    fn test_plan_loop_resources_shared_transport() {
        let definition = product_loops::<128>();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(128).unwrap()).with_mma(Mma::Tmem);
        let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::new()).unwrap();
        let resources = plan.loop_resources(&kernel);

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
            [DataType::I32, DataType::U32]
                .map(|data_type| {
                    (
                        ArrayType::scalar(data_type),
                        KernelParameterAccess::ReadOnly,
                        ParameterWindow::BlockIndices {
                            block_shape: vec![],
                            boundary: BoundaryPolicy::InBounds,
                            indices: vec![],
                        },
                    )
                })
                .to_vec(),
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

            let scalar = references[1].read()?;
            let dimension = DimensionType::new("direct", DimensionBounds::unbounded());
            let operation = DimensionFromScalarOperation::new(dimension)
                .with_input_types(&[ArrayType::scalar(DataType::U32).into()])?;
            let direct = context.bind(ArrayIrOperation::DimensionFromScalar(operation), vec![], &[scalar])?;
            let direct =
                context.bind(ArrayIrOperation::DimensionToScalar(DimensionToScalarOperation), vec![], &direct)?;
            context.bind(
                ArrayIrOperation::DimensionFromScalar(DimensionFromScalarOperation::new(DimensionType::new(
                    "checked", bounds,
                ))),
                vec![],
                &direct,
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

        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap());
        let verified = definition.verify().unwrap();
        let plan = Plan::new(&verified, &target, &options, &KernelSchedule::default()).unwrap();
        let drains = definition
            .body()
            .entry_region_ref()
            .instructions_in_closure()
            .map(|(id, instruction)| plan.drains_copy_groups(id, instruction))
            .collect::<Vec<_>>();

        // Only the checked conversion needs a shared slot. The infallible conversion and the coordinate use
        // registers throughout.
        assert_eq!(drains, [true, true, false, false, false, false, false, false]);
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
        fn convert<const CLAMP: usize, const OVERFLOW: usize>(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[output(data_type = F8E4M3FN, shape = [4])] output: &mut Array,
        ) {
            let values = input.load();
            #[specialize]
            let upper = if OVERFLOW == 0 { 448f32 } else { 480f32 };
            #[specialize]
            let result = if CLAMP == 0 { values.maximum(-448.0).minimum(upper) } else { values.clamp(-448.0, upper) };
            output.store(result as f8e4m3fn);
        }

        let input = ArrayType::new_static(DataType::F32, [4]);
        let bounded = convert::definition::<0, 0>(&input).unwrap();
        let clamped = convert::definition::<1, 0>(&input).unwrap();
        let target = Target::new(10, 0).unwrap();
        let plan = |definition: &KernelDefinition| {
            let kernel = definition.verify().unwrap();
            Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::new()).map_err(Error::into_cause)
        };

        let values = Array::vector(vec![f32::NEG_INFINITY, 1.0, f32::INFINITY, f32::NAN]).unwrap();
        for definition in [&bounded, &clamped] {
            plan(definition).unwrap();
            let output = definition.interpret(vec![values.clone()], 1).unwrap()[0].to_f64s();

            assert_eq!(&output[..3], &[-448.0, 1.0, 448.0]);
            assert!(output[3].is_nan());
        }

        let expected =
            "conversion to `F8E4M3FN` requires a tensor memory target and an `F32` input clamped to [-448, 448]";
        assert_eq!(rejection(&bounded), ("convert_element_type", expected.to_owned()));
        for definition in [convert::definition::<0, 1>(&input).unwrap(), convert::definition::<1, 1>(&input).unwrap()] {
            assert!(matches!(
                plan(&definition),
                Err(Error::Unsupported { operation: "convert_element_type", reason }) if reason == expected,
            ));
        }

        let older = target.with_ptx_version(7, 7);
        let kernel = clamped.verify().unwrap();
        assert!(matches!(
            Plan::new(&kernel, &older, &Options::default(), &KernelSchedule::new()).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "convert_element_type", reason })
                if reason == "`cvt.rn.satfinite.e4m3x2.f32` requires PTX 7.8 or later",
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
    fn test_validate_instruction_trace_event() {
        for (boundary, blocks, ptx, expected) in [
            (
                BoundaryPolicy::Masked,
                1,
                (8, 0),
                "trace events require an in-bounds window of a read-write kernel parameter",
            ),
            (
                BoundaryPolicy::InBounds,
                2,
                (8, 0),
                "trace events require an ordinary single-block schedule without peer transfers or pipelined loops",
            ),
            (BoundaryPolicy::InBounds, 1, (3, 0), "`%globaltimer` requires PTX 3.1 or later"),
        ] {
            let window = ParameterWindow::BlockIndices {
                block_shape: vec![3],
                boundary,
                indices: vec![MappingExpression::Constant(0)],
            };
            let buffer = ArrayType::new_static(DataType::U64, [3]);
            let parameters = vec![(buffer, KernelParameterAccess::ReadWrite, window)];
            let call = KernelCallOperation::from_windows(Grid::empty(), parameters, vec![]).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| trace_event(&references[0], 1)).unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(9, 0).unwrap().with_ptx_version(ptx.0, ptx.1);
            let launch = Launch::new(32).unwrap().with_blocks_per_cluster(blocks).unwrap();
            let result = Plan::new(&kernel, &target, &Options::default().with_launch(launch), &KernelSchedule::new());
            assert!(matches!(
                result.map_err(Error::into_cause),
                Err(Error::Unsupported { operation: "mosaic_gpu.trace", reason }) if reason == expected
            ));
        }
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
    fn test_omitted_storage_nested_loop() {
        let output = ArrayType::scalar(DataType::I64);
        let parameter = KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
            let context = references[0].context();
            references[0].write(&context.scalar::<i64>(0)?)?;
            context.for_loop(0..3, None, references.clone(), |index, outputs| {
                let offset = index.add(&index)?;
                let state = vec![offset.clone(), offset, outputs[0].clone()];
                let state = index.context().for_loop(0..2, None, state, |_, state| {
                    state[2].write(&state[0].add(&state[1])?)?;
                    Ok(state)
                })?;
                outputs[0].write(&state[1])?;
                Ok(outputs)
            })?;
            Ok(())
        })
        .unwrap();

        // Both positions forward the same uniform offset. Only the second result is used outside the inner loop.
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let plan = Plan::new(&kernel, &target, &Options::default(), &KernelSchedule::new()).unwrap();
        let entry = definition.body().entry_region_ref();
        let outer = entry.with_id(entry.instructions().last().unwrap().regions()[1]).unwrap();
        let inner = outer.instructions().iter().find(|instruction| !instruction.regions().is_empty()).unwrap();
        let allocated = |position: usize| {
            let result = ValueId::new(outer.id(), inner.outputs()[position]);
            plan.storage.iter().any(|(id, _)| *id == result)
        };
        assert!(!allocated(1));
        assert!(allocated(2));
    }

    #[test]
    fn test_validate_nvfp4() {
        let target = Target::new(12, 1).unwrap();
        let launch = Launch::new(32).unwrap();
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
            validate_nvfp4(&target, launch, operation, &left, &output).unwrap();

            // One packed row must contain a multiple of 32 bytes for both dense and sparse products.
            for [rows, columns, bytes] in [[0, 8, 32], [15, 8, 32], [16, 0, 32], [16, 7, 32], [16, 8, 16]] {
                let left = ArrayType::new_static(DataType::U8, [rows, bytes]);
                let output = ArrayType::new_static(DataType::F32, [rows, columns]);
                assert!(matches!(
                    validate_nvfp4(&target, launch, operation, &left, &output),
                    Err(Error::Unsupported { operation: name, reason })
                        if name == operation.name() && reason == expected,
                ));
            }
        }
    }

    #[test]
    fn test_validate_nvfp4_ptx_version() {
        let launch = Launch::new(32).unwrap();
        let operation = GpuOperation::Nvfp4 { tensor_scale: false };
        let left = ArrayType::new_static(DataType::U8, [16, 32]);
        let output = ArrayType::new_static(DataType::F32, [16, 8]);

        for (minor, version) in [(0, 7), (1, 8)] {
            let target = Target::new(12, minor).unwrap();
            let older = target.clone().with_ptx_version(8, version - 1);
            validate_nvfp4(&target.with_ptx_version(8, version), launch, operation, &left, &output).unwrap();
            assert!(matches!(
                validate_nvfp4(&older, launch, operation, &left, &output),
                Err(Error::Unsupported { operation: "mosaic_gpu.nvfp4", reason })
                    if reason == format!("native block scaled warp MMA on this target requires PTX 8.{version} or later"),
            ));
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
