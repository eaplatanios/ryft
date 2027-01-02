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
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::num::NonZeroUsize;
use std::ops::Range;

use ryft_core::{
    AddOperation, Array, ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayMemberType, ArrayOperation,
    ArrayReferenceTransform, ArrayType, AtomId, Concretizable, DataType, DimensionOperation, EffectClass, Instruction,
    InstructionId, Memory, Operation, ReductionKind, ReferenceAccessOperation, ReferenceMemberType, ReferenceTransform,
    RegionId, RegionRef, Typed, ValueId,
};
use ryft_kernels::{
    BoundaryPolicy, GridExecution, KernelExtension, KernelOperation, KernelParameter, KernelParameterAccess,
    KernelProducers, KernelSchedule, KernelSwapLowering, TileLoadWindowError, VerifiedKernel,
};

use crate::kernels::gpu::lowering::allocations::{
    half_rows, plan_tensor_allocations, plan_tensor_memory, tmem_instruction, tmem_operation, uniform_tmem_inputs,
    validate_tmem_product,
};
use crate::kernels::gpu::lowering::dimensions::validate_dimension;
use crate::kernels::gpu::lowering::dual::DualProducts;
use crate::kernels::gpu::lowering::memory::{
    BulkStore, contiguous_tile_bytes, descriptor_capacity, plan_bulk_reduction, plan_bulk_stores, plan_tma_copies,
    validate_async_copies, validate_copy, validate_copy_source,
};
use crate::kernels::gpu::lowering::packed_store::PackedStore;
use crate::kernels::gpu::lowering::pipeline::{MATRIX_ALIGNMENT, MatrixCopy, Pipeline, Start};
use crate::kernels::gpu::lowering::streams::{ACCUMULATORS, ProductStream};
use crate::kernels::gpu::lowering::tmem::{RowArithmetic, RowOperation};
use crate::kernels::gpu::lowering::{
    AtomicUpdate, CellPair, EntrySchedule, L2Prefetch, LoopLoad, MatrixPlan, Plan, SharedMemory, StoreWindow, arrays,
    element_count, is_whole_reference_transforms, mma, pipeline, quantization, shape, tiles,
};
use crate::kernels::gpu::operations::{GpuExtension, GpuOperation, wgmma_output_type};
use crate::kernels::gpu::quantization::QuantizationOperation;
use crate::kernels::gpu::scheduling::explicit::{OrdinaryChoices, RowRole, describe_launch};
use crate::kernels::gpu::scheduling::roles::{AccumulatorStorage, ProductRoles};
use crate::kernels::gpu::scheduling::{LoopSchedule, LoopWork, ProductSchedule, Schedule, WarpLayout, WarpRole};
use crate::kernels::gpu::tmem::{Accumulation, TmemAccess, TmemOperation};
use crate::kernels::gpu::{
    DEFERRED_STORE_THREADS, Error, Launch, LoopResources, MAXIMUM_COPY_GROUPS, Mma, Options, PAIRED_ROW_THREADS,
    SPECIALIZED_THREADS, Target, WGMMA_MAXIMUM_STAGES,
};

/// Number of blocks whose packing buffers the shared memory limit of the target must hold before
/// [`plan_joint_products`] combines products. A processor can then start one block while another one ends.
const JOINT_BLOCKS: usize = 2;

/// Same as [`JOINT_BLOCKS`] for a program that reads the next inputs before it waits. Joint products then replace the
/// asynchronous copies of [`plan_matrix_prefetches`], which keep the tensor cores busy with fewer packing buffers. In
/// measurements on a B200, joint products took up to 43% less time than the copies within this limit. The largest loss
/// was 5% for seven products with 64 contracted elements and 64 columns in 64 blocks, but the same products took 11%
/// less time in 256 blocks and 26% less in 2,368. Above the limit, joint products took up to 16% more time in launches
/// that give each block a processor of its own.
const READ_AHEAD_JOINT_BLOCKS: usize = 4;

/// One physical implementation under consideration. Each attempt gets a fresh plan. Only the index of the
/// first entry loop can be shared by the two implementations that split work across blocks.
struct Candidate<'a> {
    /// Dimensions checked against the caller's pin before any storage is assigned. A launch with a deferred store holds
    /// 128 threads per block here, because its second warpgroup is added only after the rest of the plan is complete.
    launch: Launch,

    /// Required decomposition for this attempt, absent for ordinary lowering.
    product: Option<ProductSchedule>,

    /// Whether to try an optional [`ProductStream`] for this attempt. A cluster with [`SPECIALIZED_THREADS`]
    /// threads in each block always needs a stream, even when this flag is false.
    stream: bool,

    /// Whether this candidate has already tried a smaller group to use idle processors.
    tried_smaller_group: bool,

    /// Initial value of [`Plan::stores_arrays`].
    stores_arrays: bool,

    /// Whether a pipeline of `mma.sync` products can copy its largest tile in two halves if whole tiles do not fit.
    halves: bool,

    /// Producers in the original loop body, indexed only if the two-block recognizer reaches that loop.
    producers: &'a OnceCell<KernelProducers>,

    /// Atomic instructions whose adjacent elements can be paired, independent of the proposed placement.
    paired_atomics: &'a HashSet<InstructionId>,

    /// First unmet requirement of the product matcher, for the report if ordinary lowering succeeds.
    failure: Option<(InstructionId, &'static str)>,

    /// Resource that the preferred pipeline of `mma.sync` products exceeds, for the caller if ordinary lowering fails.
    exceeded: Option<Error>,
}

/// What [`Plan::build`] does next after a layout exceeded the shared memory budget.
enum Fallback {
    /// The plan gave up optional storage. Compute its layout again.
    Retry,

    /// Plan the kernel again with one stage less in the inferred product rings.
    Shorten,
}

impl Plan {
    /// Plans storage and scheduling before module construction or a cache lookup. Checks source support, compilation
    /// work, native integer limits, buffer layout and resource budgets.
    ///
    /// [`Self::build`] describes the steps for a single candidate. This function chooses the candidates and returns the
    /// first one that succeeds. A [`LoopSchedule::Products`] request has a single candidate. [`LoopSchedule::Auto`]
    /// considers the following in order, and every other request starts at the second step:
    ///
    ///   1. [`ProductSchedule::SplitProducts`], [`ProductSchedule::WholeProducts`] and [`ProductSchedule::SingleBlock`]
    ///      if a loop contains tensor memory products. The first two need at least five products.
    ///   2. The ordinary launch of [`OrdinaryLaunch::new`], or the pinned launch if there is one.
    ///   3. The alternative launch of [`OrdinaryLaunch::new`], if it has one and there is no pin.
    ///
    /// Kernels with a peer protocol use only the second step. A pin is a launch required by the options or by an
    /// explicit schedule. It excludes every candidate with different dimensions. A single-block pipeline adds a
    /// second computation warpgroup only after matching both groups of rows. A pin with [`PAIRED_ROW_THREADS`]
    /// threads therefore checks the final launch of the unpinned pipeline.
    ///
    /// An ordinary plan can then change in two ways. A store that a second warpgroup can perform raises the launch from
    /// 128 to [`DEFERRED_STORE_THREADS`] threads per block, and [`Self::automatic_stream`] can replace the result with
    /// a product stream. A pin with [`DEFERRED_STORE_THREADS`] threads is therefore planned with 128 threads first,
    /// and a stream pin without a worker limit first repeats selection to recover any dynamic grid. A fixed stride
    /// already follows from the worker limit, including when the launch is pinned. If a single block with
    /// [`SPECIALIZED_THREADS`] threads cannot run a stream, it is planned again without one, and the plan keeps the
    /// reason for the report.
    ///
    /// If all of these candidates fail, the ordinary launch is tried once more for [`Mma::Warp`]. The pipeline of its
    /// products can then copy the largest tile in two halves.
    ///
    /// A candidate with WGMMA products that exceeds the shared memory budget is planned a second time with
    /// [`Self::stores_arrays`].
    ///
    /// An error that no other launch can avoid is returned immediately. If every candidate fails, the result is the
    /// error of the ordinary launch. If that error does not concern shared memory but the first product schedule
    /// exceeded the shared memory budget, the budget error is returned instead.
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
    pub(crate) fn new<Extension: GpuExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<Self, Error> {
        let plan = Self::select_launch(kernel, target, options, schedule, &mut Vec::new())?;
        if let Some(order) = options.grid_order() {
            if options.has_peers() {
                return Err(Error::Invalid { message: "peer transfers own the grid order".into() });
            }

            let axes = kernel.definition().operation().grid().axes();
            let parallel = axes
                .iter()
                .enumerate()
                .filter_map(|(i, axis)| (axis.execution() == GridExecution::Parallel).then_some(i))
                .collect::<Vec<_>>();

            let mut sorted = order.to_vec();
            sorted.sort_unstable();
            if sorted != parallel {
                return Err(Error::Invalid {
                    message: format!(
                        "grid order {order:?} must contain each parallel axis in {parallel:?} exactly once",
                    ),
                });
            }

            if plan.launch.shares_tiles() && order.first() != parallel.last() {
                return Err(Error::Invalid {
                    message: "shared tiles require the last parallel grid axis to vary fastest".into(),
                });
            }
        }

        if let Some(grid) = options.native_grid() {
            if options.has_peers() {
                return Err(Error::Invalid { message: "peer transfers own the native grid".into() });
            }

            let expected = plan.launch_blocks(schedule)?;
            let cluster = plan.launch.blocks_per_cluster() as usize;
            let [x, y, z] = grid;
            let blocks = x.checked_mul(y).and_then(|xy| xy.checked_mul(z));

            if grid.contains(&0) || x > i32::MAX as usize || y > u16::MAX as usize || z > u16::MAX as usize {
                return Err(Error::Invalid {
                    message: format!("native grid {grid:?} requires X in 1..=2147483647 and Y/Z in 1..=65535"),
                });
            }

            if blocks != Some(expected) || !x.is_multiple_of(cluster) {
                return Err(Error::Invalid {
                    message: format!(
                        "native grid {grid:?} requires {expected} blocks and X divisible by cluster width {cluster}"
                    ),
                });
            }
        }

        Ok(plan)
    }

    /// Returns why automatic planning skipped each schedule and launch other than the one that [`Self::new`] reports.
    /// The compiler report uses this if no candidate fits.
    pub(crate) fn skipped_candidates<Extension: GpuExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Vec<String> {
        let mut skipped = Vec::new();
        let _ = Self::select_launch(kernel, target, options, schedule, &mut skipped);
        skipped
    }

    /// Returns the error of every native product instruction that the target lacks and of every other instruction that
    /// [`validate_instruction`] rejects. Neither depends on the launch, the schedule or the other instructions.
    /// [`Self::new`] stops at the first one.
    pub(crate) fn rejected_instructions<Extension: GpuExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
    ) -> BTreeMap<InstructionId, String> {
        let mut atomics = HashMap::new();
        let mut paired_atomics = HashSet::new();
        let body = kernel.definition().body();

        // These checks otherwise run while planning a launch. Any valid launch serves to check the target alone.
        let validate_target =
            |id: InstructionId, instruction: &Instruction<KernelOperation<Extension>>| match instruction.operation() {
                KernelOperation::Portable(ArrayIrOperation::Array(
                    ArrayOperation::Dot(_) | ArrayOperation::ScaledDot(_),
                )) if options.mma() == Some(Mma::Tmem) => target.validate_tmem(),
                KernelOperation::Extension(extension) => match extension.operation() {
                    GpuOperation::BlockScaledMatmul => target.validate_tmem(),
                    GpuOperation::Tmem(access) => {
                        target.validate_tmem()?;
                        if access.operation().accumulation().is_some() {
                            validate_tmem_product(target, body.region_ref(id.region())?, instruction.inputs(), access)?;
                        }
                        Ok(())
                    }
                    operation @ GpuOperation::Wgmma { .. } => {
                        target.validate_wgmma(Launch::new(128)?, &KernelSchedule::new(), Some(operation.name()))
                    }
                    operation @ (GpuOperation::Nvfp4 { .. } | GpuOperation::Nvfp4Sparse { .. }) => {
                        target.validate_nvfp4(Launch::new(32)?, operation.name())
                    }
                    _ => Ok(()),
                },
                _ => Ok(()),
            };

        body.entry_region_ref()
            .instructions_in_closure()
            .filter_map(|(id, instruction)| {
                validate_instruction(kernel, target, options, id, instruction, &mut atomics, &mut paired_atomics)
                    .and_then(|()| validate_target(id, instruction))
                    .err()
                    .map(|error| (id, error.into_cause().to_string()))
            })
            .collect()
    }

    /// Records an assignment after the selected implementation has verified its actual roles.
    pub(super) fn apply_warp_layout(&mut self, layout: &WarpLayout) {
        self.launch.threads_per_block = layout.threads_per_block() as u32;
        self.warp_layout = Some(layout.clone());
    }

    /// Select the implementation first so reshaping cannot influence automatic schedule choices. `skipped` receives the
    /// reason for each candidate that does not fit, in the order in which they are tried.
    fn select_launch<Extension: GpuExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
        skipped: &mut Vec<String>,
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

        // Both a product stream and a second group of rows change the launch after placement. Repeat the
        // selection for a pin of the final launch. Otherwise plan and diagnose the pinned launch as usual.
        if options.warp_layout().is_none()
            && let Some(pin) = options.launch()
        {
            let stream = matches!(request, LoopSchedule::Auto)
                && schedule.persistent_workers().is_none()
                && ProductStream::applies(pin)
                && target.selects_measured_schedules();
            let paired = matches!(request, LoopSchedule::Auto | LoopSchedule::Products(ProductSchedule::SingleBlock))
                && pin == Launch::new(PAIRED_ROW_THREADS)?;
            let registers = matches!(request, LoopSchedule::Auto)
                && options.mma() == Some(Mma::Wgmma)
                && [160, 288].contains(&pin.threads_per_block())
                && pin == Launch::new(pin.threads_per_block())?;
            if (stream || paired || registers)
                && let Ok(plan) = Self::select_launch(
                    kernel,
                    target,
                    &Options { launch: None, ..options.clone() },
                    schedule,
                    &mut Vec::new(),
                )
                && plan.launch == pin
                && (plan.stream.is_some() || (paired || registers) && plan.pairs_products())
            {
                return Ok(plan);
            }
        }

        let OrdinaryLaunch { launch: ordinary, products, alternative } = OrdinaryLaunch::new(kernel, options)?;
        let mut ordinary = pin.unwrap_or(ordinary);

        // A second warpgroup can store the previous program's output. First plan the ordinary computation with its own
        // warpgroup. An exact launch request still has to match the final physical block. An explicit schedule with
        // other choices rules out a deferred store, so its launch must be checked as requested.
        let defer = ordinary.threads_per_block() == DEFERRED_STORE_THREADS
            && options.loop_schedule().ordinary_choices().is_none_or(OrdinaryChoices::only_grid)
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

        let entry = body.entry_region_ref();
        let producers = OnceCell::new();
        let attempt = |launch, product: Option<ProductSchedule>, failure, halves| {
            // A product schedule has its own pipeline, so only an ordinary attempt can run a stream.
            let stream = product.is_none() && ProductStream::applies(launch) && launch.blocks_per_cluster() == 1;
            let mut candidate = Candidate {
                launch,
                product,
                stream,
                tried_smaller_group: false,
                stores_arrays: false,
                halves,
                producers: &producers,
                paired_atomics: &paired_atomics,
                failure,
                exceeded: None,
            };

            // Selecting only a dynamic grid leaves the pipeline automatic. A kernel hint, including a
            // single stage, takes precedence.
            let dynamic = options
                .loop_schedule()
                .ordinary_choices()
                .is_some_and(|choices| choices.dynamic_grid() && choices.only_grid());
            let infer_rings = product.is_none()
                && (matches!(request, LoopSchedule::Auto) || dynamic)
                && Self::can_use_matrix_maps(options)
                && schedule.pipeline_stages().is_none()
                && !records_trace_event(entry, 0..entry.instructions().len());
            let ring_limit = if infer_rings { 6 } else { 1 };
            let narrow = target.supports_bulk_copies();
            let mut result = Self::build(kernel, target, &mut candidate, options, schedule, narrow, ring_limit);

            // A smaller group can change both the issue widths and the storage of the other products.
            // If that optional split failed, rebuild with the widest group that fit.
            if candidate.tried_smaller_group && result.is_err() {
                result = Self::build(kernel, target, &mut candidate, options, schedule, narrow, ring_limit);
            }

            if candidate.stream
                && let Err(error) = &result
                && error.can_try_another_launch()
            {
                // The kernel may not meet the requirements of a stream, or its two stages may not fit in shared memory.
                // A single block can still run the programs one after the other. If that fails too, its error counts,
                // because the launch does not need a stream.
                let reason = format!("product stream: {error}");
                candidate.stream = false;
                result = Self::build(kernel, target, &mut candidate, options, schedule, narrow, ring_limit)
                    .map(|plan| Self { rejected_schedule: Some(reason), ..plan });
            }

            // A deferred expression keeps its inputs until the last thread evaluates it, and these can be larger than
            // its result. Try the placement that stores every result if WGMMA products do not fit otherwise.
            if options.mma() == Some(Mma::Wgmma)
                && let Err(error) = &result
                && let Error::SharedMemory { required, maximum } = *error
            {
                let reason = format!("deferred arrays: {error}");
                candidate.stores_arrays = true;
                result = match Self::build(kernel, target, &mut candidate, options, schedule, narrow, ring_limit) {
                    Ok(mut plan) => {
                        plan.add_rejected_schedules(&[reason]);
                        Ok(plan)
                    }
                    Err(Error::SharedMemory { required: stored, .. }) => {
                        Err(Error::SharedMemory { required: required.min(stored), maximum })
                    }
                    Err(error) => Err(error),
                };
            }

            let result = result.and_then(|mut plan| {
                // A pair with one warpgroup per block can share the issuing warps with the store. Keep the ordinary
                // plan if the extra barriers cost a copy slot or the asynchronous store.
                if infer_rings
                    && options.launch() == Some(plan.launch)
                    && plan.launch.threads_per_block() == 128
                    && plan.can_stream_product(kernel, target, options, schedule, ring_limit)
                {
                    let mut shared = Candidate { stream: true, exceeded: None, ..candidate };
                    match Self::build(kernel, target, &mut shared, options, schedule, narrow, ring_limit) {
                        Ok(stream)
                            if stream.stream.is_some()
                                && stream.pipeline_stages() == plan.pipeline_stages()
                                && stream.deferred_store(kernel).is_some() =>
                        {
                            plan = stream;
                        }
                        Err(error) if !error.can_try_another_launch() => return Err(error),
                        _ => {}
                    }
                }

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
            });

            // The pipeline of `mma.sync` products was the preferred choice, so its error names the resource that the
            // request lacks. Keep the ordinary error if that lowering needs less shared memory.
            let result = result.map_err(|error| {
                match (&error, candidate.exceeded) {
                    (error, _) if !error.can_try_another_launch() => None,
                    (Error::SharedMemory { required, .. }, Some(exceeded)) => {
                        Some(exceeded).filter(|e| matches!(e, Error::SharedMemory { required: r, .. } if r < required))
                    }
                    (_, exceeded) => exceeded,
                }
                .unwrap_or(error)
            });

            (result, candidate.failure)
        };

        if let Some(layout) = options.warp_layout() {
            layout.validate_target(target, logical.grid().parallel_count() == Some(0))?;
            if options.has_peers() {
                return Err(Error::Invalid { message: "peer protocols own their participants".into() });
            }

            let product = if layout.assignments().all(|(role, _)| matches!(role, WarpRole::Work(_))) {
                let choices = options.loop_schedule().ordinary_choices().ok_or_else(|| Error::Invalid {
                    message: "Work roles require explicit rows assigned with Schedule::with_rows".into(),
                })?;
                layout.validate_rows(choices)?;
                None
            } else {
                let family = if layout.warps(WarpRole::Reduction).is_some() {
                    ProductSchedule::SplitProducts
                } else {
                    ProductSchedule::SingleBlock
                };

                if options.mma() != Some(Mma::Tmem)
                    || !(matches!(request, LoopSchedule::Auto) || *request == LoopSchedule::Products(family))
                {
                    return Err(Error::Invalid {
                        message: format!("these warp roles require Mma::Tmem with {family:?}, got {request:?}"),
                    });
                }

                Some(family)
            };

            // A product family plans against its normal dimensions first. Once it recognizes its roles it records the
            // final dimensions. A pin constrains the final physical launch.
            let threads = layout.threads_per_block() as u32;
            let launch = match product {
                Some(family) => family.launch()?,
                None => Launch::new(threads)?,
            };

            let mut required = launch;
            required.threads_per_block = threads;

            if let Some(pin) = pin
                && required != pin
            {
                return Err(Error::Invalid {
                    message: format!("warp layout requires {required:?}, conflicting pin {pin:?}"),
                });
            }

            let mut plan = attempt(launch, product, None, false).0?;
            if product.is_none() {
                plan.apply_warp_layout(layout);
            }

            if plan.warp_layout.as_ref() != Some(layout) || plan.launch != required {
                return Err(Error::Invalid {
                    message: format!(
                        "the selected implementation does not support the requested warp layout {layout:?}"
                    ),
                });
            }

            return Ok(plan);
        }

        // The split implementation can share both projections, but needs zero initial sums. Distributing whole
        // products also admits non-zero sums. A one-block pipeline needs neither cross-block communication nor
        // the five-product loop. Keep the scalar path free of speculative plans.
        let mut fallback = None;
        let mut rejected: Option<Error> = None;
        let parallel = logical.grid().parallel_count().unwrap();
        let limit = Self::worker_limit(options.loop_schedule().ordinary_choices(), schedule);
        let fits_cluster = limit.map_or(parallel, |workers| parallel.min(workers.get())) <= i32::MAX as usize / 2;
        match request {
            LoopSchedule::Products(product) => {
                let launch = product.launch()?;
                if pin.is_some_and(|pin| pin != launch) || options.mma() != Some(Mma::Tmem) {
                    let blocks = launch.blocks_per_cluster();
                    let threads = if *product == ProductSchedule::SingleBlock {
                        format!("{SPECIALIZED_THREADS} threads per block or {PAIRED_ROW_THREADS} for paired rows")
                    } else {
                        format!("{} threads per block", launch.threads_per_block())
                    };
                    return Err(Error::Invalid {
                        message: format!(
                            "`{:?}` requires `Mma::Tmem`, {} {} per cluster and {threads}",
                            request,
                            blocks,
                            if blocks == 1 { "block" } else { "blocks" },
                        ),
                    });
                }
                return attempt(launch, Some(*product), None, false).0;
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

                    let (result, failure) = attempt(launch, Some(product), None, false);
                    match result {
                        Ok(mut plan) => {
                            plan.add_rejected_schedules(skipped);
                            return Ok(plan);
                        }
                        Err(error) if error.can_try_another_launch() => {
                            skipped.push(format!("{product:?}: {error}"));
                            if rejected.is_none() {
                                fallback = failure;
                                rejected = Some(error);
                            }
                        }
                        Err(error) => return Err(error),
                    }
                }
            }
            LoopSchedule::Auto | LoopSchedule::Ordinary => {}
            LoopSchedule::Explicit(_) => unreachable!(),
        }

        // The report names the instruction that ruled out the first schedule separately, if there is one.
        let reported = usize::from(fallback.is_some());
        let mut result = attempt(ordinary, None, fallback, false).0;

        // More warps can preclude a one-warp instruction or a required copy pipeline. Splitting an accumulator
        // across two blocks can reduce its column requirements. Preserve the first diagnostic if both layouts fail.
        if let Err(error) = &result
            && error.can_try_another_launch()
            && pin.is_none()
            && !options.has_peers()
            && let Some(launch) = alternative
            && (launch.blocks_per_cluster() == 1 || fits_cluster)
        {
            match attempt(launch, None, fallback, false).0 {
                Ok(mut plan) => {
                    let reason = if launch.blocks_per_cluster() == 2 {
                        format!("one block: {error}")
                    } else {
                        format!("{} threads: {error}", ordinary.threads_per_block())
                    };
                    skipped.push(reason);
                    plan.add_rejected_schedules(&skipped[reported..]);
                    return Ok(plan);
                }
                Err(second) if !second.can_try_another_launch() => return Err(second),
                Err(second) => skipped.push(format!("{}: {second}", describe_launch(launch))),
            }
        }

        // Smaller copies change the schedule, so they come last. Every kernel that fits without them keeps its plan.
        if let Err(error) = &result
            && error.can_try_another_launch()
            && options.mma() == Some(Mma::Warp)
        {
            let reason = format!("{}: {error}", describe_launch(ordinary));
            result = attempt(ordinary, None, fallback, true).0;
            if let Ok(plan) = &mut result {
                skipped.push(reason);
                plan.add_rejected_schedules(&skipped[reported..]);
                return result;
            }
        }

        let mut plan = match result {
            // A pin can admit a product schedule and rule out the ordinary launch. Diagnose the budget that
            // excluded the matching schedule instead of asking for a different number of threads.
            Err(error) if error.can_try_another_launch() && !matches!(error, Error::SharedMemory { .. }) => {
                return Err(match rejected {
                    Some(capacity @ Error::SharedMemory { .. }) => {
                        // `skipped` starts with the schedule whose error is returned. Replace it with this one.
                        skipped.remove(0);
                        skipped.push(format!("{}: {error}", describe_launch(ordinary)));
                        capacity
                    }
                    _ => error,
                });
            }
            result => result?,
        };

        plan.add_rejected_schedules(&skipped[reported..]);

        if plan.launch.threads_per_block() == SPECIALIZED_THREADS
            && plan.can_stream_fixed_workers(kernel, target, options, schedule)
            && let Some(stream) = plan.stream.as_mut()
        {
            stream.use_fixed_workers();
        }

        match plan.automatic_stream(kernel, target, options, schedule)? {
            Some(Ok(stream)) => return Ok(stream),
            Some(Err(reason)) => plan.add_rejected_schedules(&[reason]),
            None => {}
        }

        Ok(plan)
    }

    /// Adds the reasons for skipping other candidates to [`Self::rejected_schedule`].
    pub(super) fn add_rejected_schedules(&mut self, reasons: &[String]) {
        for reason in reasons {
            match &mut self.rejected_schedule {
                Some(rejected) if rejected.contains(reason) => {}
                Some(rejected) => *rejected = format!("{rejected}; {reason}"),
                rejected => *rejected = Some(reason.clone()),
            }
        }
    }

    /// Checks that a pair can overlap a full ring of input copies with the preceding store. Both the shared and
    /// dedicated issuing warps need sufficient work and a bounded iteration counter across all visits.
    fn can_stream_product<Extension: GpuExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
        depth: usize,
    ) -> bool {
        if self.launch.blocks_per_program() != 2
            || self.launch.blocks_per_cluster() != 2
            || options.warp_layout().is_some()
            || !matches!(options.loop_schedule(), LoopSchedule::Auto)
            || !target.selects_measured_schedules()
            || options.has_peers()
            || options.mma().is_some()
            || schedule.buffering_depth().is_some()
            || schedule.producer_warps().is_some()
            || self.choices.dynamic_grid()
            || self.grid_claim.is_some()
            || self.parallel_count < 256
            || self.product_rings.len() != 1
            || self.counted_loops.len() != 1
            || !self.loop_limits.is_empty()
            || self.matrix.stores.len() != 1
            || !self.matrix.store_windows.is_empty()
            || !self.matrix.store_operations.is_empty()
            || self.matrix.stores.values().any(|copy| copy.data_type() != DataType::F16)
            || self.matrix.transfers.values().flatten().any(|copy| copy.data_type() != DataType::F16)
            || self.exchanges_global_memory(kernel)
        {
            return false;
        }

        let Some((&id, Ok(ring))) = self.product_rings.first_key_value() else { return false };
        let body = kernel.definition().body();
        let Ok(instruction) = body.instruction(id) else { return false };
        let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else {
            return false;
        };

        let Some((_, range)) = self.counted_loop(id) else { return false };
        let workers = self.persistent_workers(schedule).map_or(self.parallel_count, NonZeroUsize::get);

        operation.pipeline_stages().is_none()
            && id.region() == body.entry_region_ref().id()
            && ring.stages() == depth
            && ProductStream::can_share_ring(ring.iterations(range).len(), depth, self.parallel_count.div_ceil(workers))
    }

    /// Dedicated issuing warps can start the next product during the store if every worker has a second visit.
    /// Limit automatic selection to the six-stage ring measured with a fixed worker stride.
    fn can_stream_fixed_workers<Extension: GpuExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> bool {
        self.persistent_workers(schedule).is_some_and(|workers| self.parallel_count / workers >= 2)
            && schedule.pipeline_stages().is_none()
            && self.can_stream_product(kernel, target, options, schedule, 6)
    }

    /// Plans a [`ProductStream`] that can replace the deferred store of this plan. Returns `None`
    /// if this plan has no deferred store or if the request, a pinned launch or the target rules out a stream from the
    /// start. Returns the reason if the compiler tried a stream and must keep this plan instead.
    ///
    /// The gain of a stream over a deferred store has only been measured on compute capability 10.0, with at least 256
    /// programs, and only if the stream has as many stages and also stores its results asynchronously. The stream must
    /// therefore keep both.
    fn automatic_stream<Extension: GpuExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        target: &Target,
        options: &Options,
        schedule: &KernelSchedule,
    ) -> Result<Option<Result<Self, String>>, Error> {
        let request = options.loop_schedule();
        let eligible = matches!(request, LoopSchedule::Auto)
            || request.ordinary_choices().is_some_and(|choices| choices.dynamic_grid() && choices.only_grid());
        if !eligible
            || options.launch().is_some()
            || !target.selects_measured_schedules()
            || self.deferred_store.is_none()
        {
            return Ok(None);
        }

        let launch = Launch { threads_per_block: SPECIALIZED_THREADS, ..self.launch };
        let options = if self.can_stream_fixed_workers(kernel, target, options, schedule) {
            options.clone().with_launch(launch)
        } else if self.benefits_from_claims(target, options, schedule) {
            let dynamic = Schedule::ordinary(&LoopWork::new(kernel)?).with_dynamic_grid()?;
            options.clone().with_launch(launch).with_loop_schedule(dynamic)
        } else {
            return Ok(None);
        };
        match Self::select_launch(kernel, target, &options, schedule, &mut Vec::new()) {
            Ok(plan) if plan.stream.is_none() => {
                // A single block runs its programs one after the other if it cannot run a stream, and gives the reason.
                Ok(plan.rejected_schedule.map(Err))
            }
            Ok(plan) if plan.matrix.stores.is_empty() => {
                Ok(Some(Err("product stream: no asynchronous stores".to_owned())))
            }
            Ok(plan) if plan.pipeline_stages() < self.pipeline_stages() => {
                Ok(Some(Err(format!("product stream: only {} stages fit in shared memory", plan.pipeline_stages()))))
            }
            Ok(plan) => Ok(Some(Ok(plan))),
            Err(error) if error.can_try_another_launch() => Ok(Some(Err(format!("product stream: {error}")))),
            Err(error) => Err(error),
        }
    }

    /// Returns whether the compiler may select a dynamic grid to overlap the stores of one program with the next one.
    ///
    /// In dense products, claiming work cost more than it saved at 64 programs. The smallest measured grid to benefit
    /// from overlapping stores across programs had 256, with either one or two blocks. A pin of the launch that a
    /// deferred store selects leaves this choice to the compiler. Any other pin keeps a static grid.
    fn benefits_from_claims(&self, target: &Target, options: &Options, schedule: &KernelSchedule) -> bool {
        self.parallel_count >= 256
            && options.launch().is_none_or(|launch| launch.threads_per_block() == DEFERRED_STORE_THREADS)
            && schedule.persistent_workers().is_none()
            && !self.matrix.stores.is_empty()
            && self.product_rings.values().any(Result::is_ok)
            && target.validate_dynamic_grid(self.launch).is_ok()
    }

    /// Whether a further split of the update can keep all the blocks in one wave.
    ///
    /// A transposed tensor memory product can compute either 128 or 64 rows per block. Halving the width
    /// shortens the independent updates but repeats the contractions shared by both groups. Count one block
    /// per streaming multiprocessor and keep the wider group if another block would have to wait.
    pub(crate) fn benefits_from_more_groups(&self, target: &Target, options: &Options) -> bool {
        self.partitioned_update.is_some()
            && !self.matrix.warp
            && matches!(options.loop_schedule(), LoopSchedule::Auto)
            && matches!(self.channel_groups, Some((_, 128)))
            && self.parallel_count > 0
            && target.processors().is_some_and(|count| self.parallel_count <= count / 2)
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
    ///      shortens inferred product rings to three stages if it has stores of [`Self::plan_product_stores`], and then
    ///      gives up those stores. If the barriers still do not fit, it shortens the rings further for a pipeline that
    ///      requires a bulk transfer. Otherwise, a pipeline uses ordinary copy groups or triggers the second attempt
    ///      described under `narrow`.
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
    ///   | Shorten rings beside stores      | One stage of lookahead beyond three while a product store remains     |
    ///   | [`Self::release_product_stores`] | Asynchronous stores of explicit products and their shared slots       |
    ///   | Drop the bulk reduction          | Asynchronous reduction of a tile and the alignment of its source      |
    ///   | [`Self::release_bulk_store`]     | Bulk store of an expression that threads can evaluate in registers    |
    ///   | Shorten inferred product rings   | One stage of lookahead in loops without a stage hint                  |
    ///   | [`Self::release_packed_inputs`]  | Extra packed copies of invariant inputs, which each issue packs again |
    ///   | [`Self::split_product`]          | Wide products, which become several narrower ones                     |
    ///   | [`Self::partition_sum`]          | One block per program. Blocks repeat read-only work for their columns |
    ///   | [`Self::defer_matrix_inputs`]    | Shared copies of immutable matrix inputs                              |
    ///   | [`Self::partition_updates`]      | Columns of a loop sum and its reduction stores                        |
    ///   | Replan without narrow rows       | Lookahead for tiles that can only use a bulk transfer                 |
    ///
    /// The first six release optional storage, so they must not cost an extra split. The stores of a product take
    /// precedence over a fourth or later stage, but not over the first three. The later shortening stops at one stage,
    /// or at two for a [`ProductStream`], which cannot run with fewer. A sum is partitioned only after its products
    /// cannot become any narrower. Once partitioned, its smaller buffers can leave room to widen the issues again.
    ///
    /// # Parameters
    ///
    ///   - `narrow`: Whether loops can prefetch tiles that require bulk transfers, either because their rows are
    ///     too narrow for ordinary copy groups or because two blocks share a program. If the rings or barriers do
    ///     not fit, this function calls itself with `false`. Removing a load can change the loop's table lookup
    ///     and carry storage.
    ///   - `ring_limit`: Maximum number of inferred stages for explicit tensor memory products. Replanning with a
    ///     smaller limit recomputes the owners of any shared transfers and releases the barriers of abandoned rings.
    fn build<Extension: GpuExtension>(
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
            warp_layout: None,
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
            stores_arrays: candidate.stores_arrays,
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
            partitioned_update: None,
            tma_copies: Vec::new(),
            pointwise_stores: None,
            unjoined_stores: HashSet::new(),
            unjoined_arrays: None,
            partitioned_store: None,
            partitioned_copies: false,
            bulk_stores: if options.has_peers() { HashMap::new() } else { plan_bulk_stores(kernel, target, launch) },
            instruction_scratch: Vec::new(),
            uses_tmem: false,
            matrix: MatrixPlan::default(),
            producers: threads,
        };

        if launch.programs_per_cluster() > 1 {
            target.require_ptx("kernel_call", "synchronizing several programs in a cluster", (8, 0))?;

            // Idle pairs in the last cluster would skip the signal before the selected store.
            if plan.choices.launch_store().is_some() {
                return Err(Error::Invalid {
                    message: "dependent launches require one program per cluster".to_owned(),
                });
            }
        }

        if let Some(product @ (ProductSchedule::WholeProducts | ProductSchedule::SplitProducts)) = candidate.product {
            match DualProducts::new(kernel, &plan, options, product, candidate.producers) {
                Ok(Some(products)) => {
                    // The reduction is an atomic update, which requires a parameter that is read and written.
                    debug_assert!(plan.exchanges_global_memory(kernel));
                    plan.entry = EntrySchedule::Dual(Box::new(products));
                }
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
        let maximum = target.shared_memory_limit(schedule);
        plan.bulk_stores.retain(|id, store| {
            matches!(store, BulkStore::Copy(bytes) if *bytes <= maximum) && !plan.choices.rows().contains_key(id)
        });

        if !plan.choices.prefetches().is_empty() {
            let starts = pipeline::capture_starts(body.entry_region_ref(), None);
            for &id in plan.choices.prefetches() {
                plan.l2_prefetches.push(L2Prefetch::new(kernel, target, id, &starts)?);
            }
        }

        if candidate.product == Some(ProductSchedule::SingleBlock)
            && (options.launch().is_none() || options.warp_layout().is_some())
        {
            plan.matrix.placement.allow_paired_rows();
        }

        let (reusable, inferred) = plan.plan_body(kernel, target, options, schedule, narrow, ring_limit)?;
        if let Some(channels) = options.packed_store() {
            if launch != Launch::new(128)?
                || !Self::can_use_matrix_maps(options)
                || !matches!(options.loop_schedule(), LoopSchedule::Auto)
                || options.warp_layout().is_some()
                || options.mma().is_some()
                || schedule.producer_warps().is_some()
                || logical.grid().axes().iter().any(|axis| axis.execution() != GridExecution::Parallel)
            {
                return Err(Error::Invalid {
                    message: "a packed store requires TMA, one parallel 128-thread block per tile, \
                              no peers and no other issue or warp assignments"
                        .into(),
                });
            }

            target.require_ptx("kernel_call", "a packed tensor transfer", (8, 0))?;

            let packed = PackedStore::new(kernel, channels)?;
            let entry = body.entry_region_ref();
            let store = InstructionId::new(entry.id(), entry.instructions().len() - 1);

            // The verified transfer owns the entire body. Its single shared buffer lives from the first packed store
            // through the wait for completion of every output panel.
            let tile = ArrayType::new_static(DataType::U8, [packed.store().bytes()]);
            plan.shared_memory = SharedMemory::new(vec![(tile.clone(), MATRIX_ALIGNMENT)], maximum)?;
            plan.storage.clear();
            plan.bulk_stores.clear();
            plan.instruction_scratch = vec![(store, vec![tile])];
            plan.entry = EntrySchedule::Packed(Box::new(packed));

            return Ok(plan);
        }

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

        if candidate.stream && launch.threads_per_block() == 128 {
            plan.plan_launch_allocations(kernel);
            let workers = plan.persistent_workers(schedule).map_or(plan.parallel_count, NonZeroUsize::get);
            plan.stream = Some(ProductStream::new(kernel, &plan)?.with_shared_workers(workers));
        } else if plan.uses_tmem
            && ProductStream::applies(launch)
            && (launch.blocks_per_cluster() == 2 || candidate.stream && !plan.product_rings.is_empty())
        {
            // A single block only tries a stream if a loop could be a product ring. If the stream fails, `Self::new`
            // plans the block again without it.
            plan.plan_launch_allocations(kernel);
            plan.stream = Some(ProductStream::new(kernel, &plan)?);

            // The global matrices are stored by rows, so copies that alternate between the column groups read them in
            // longer runs. The products of a stream wait for these copies more than for anything else.
            for copies in plan.matrix.transfers.values_mut() {
                *copies = copies.map(MatrixCopy::interleave);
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

        if let EntrySchedule::Dual(mut products) = plan.entry {
            // Assignment replaces the ordinary buffers. Reattach the schedule once it owns the new allocation.
            plan.entry = EntrySchedule::Ordinary;
            products.assign(kernel, &mut plan, maximum)?;
            plan.entry = EntrySchedule::Dual(products);
        } else if candidate.product == Some(ProductSchedule::SingleBlock) && plan.specialized() {
            plan.plan_product_pipeline(kernel, maximum, options)?;
        } else if options.mma() == Some(Mma::Wgmma)
            && matches!(options.loop_schedule(), LoopSchedule::Auto)
            && matches!(plan.entry, EntrySchedule::Ordinary)
            && target.supports_bulk_copies()
            && launch == Launch::new(128)?
            && options.launch().is_none()
            && options.warp_layout().is_none()
            && !options.has_peers()
        {
            plan.plan_register_pipeline(kernel, maximum, options)?;
        } else if candidate.product.is_none() {
            candidate.exceeded = plan.plan_fragments(kernel, target, options, maximum, candidate.halves)?;
            if let Some(error) = &candidate.exceeded {
                plan.add_rejected_schedules(&[format!("Fragments: {error}")]);
            }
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
            } else if plan.matrix.warp
                && let Some((_, reason)) = plan.product_fallback
            {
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

        plan.validate_shared_tiles(kernel, schedule)?;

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
            if let LoopSchedule::Explicit(explicit) = options.loop_schedule()
                && explicit.claims_after_inputs()
            {
                plan.reserve_input_claim(schedule, maximum, explicit.independent_progress())?;
            }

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

        // A fallback can remove materialized arrays. Update the ranges of sibling loops before placing the remaining
        // buffers, which stay sorted by region.
        let regions = |plan: &Self| {
            let mut regions = Vec::new();
            if plan.partitioned_update.is_some() || reusable.len() > 1 || !plan.pipelines.is_empty() {
                regions.extend(body.regions().iter().map(|region| RegionStorage {
                    buffers: 0..0,
                    children: region.instructions().iter().flat_map(Instruction::regions).copied().collect(),
                }));

                let mut start = 0;
                for group in plan.storage.chunk_by(|left, right| left.0.region() == right.0.region()) {
                    let region = group[0].0.region();
                    if reusable.contains(&region) || plan.partitioned_update == Some(region) {
                        regions[region.index()].buffers = start..start + group.len();
                    }
                    start += group.len();
                }
            }

            regions
        };

        // A smaller ring can change the owner of both transfers, so start again with fresh storage. Keep a diagnostic
        // for a ring that matched the loop but could not fit even two stages.
        let shorten = |plan: &Self, candidate: &mut Candidate<'_>| -> Result<Self, Error> {
            let mut next = Self::build(kernel, target, candidate, options, schedule, narrow, inferred - 1)?;
            for (&id, ring) in &plan.product_rings {
                if ring.is_ok() {
                    next.product_rings.entry(id).or_insert(Err("the shared memory budget cannot hold two stages"));
                }
            }
            Ok(next)
        };

        let mut reduction = if options.has_peers() {
            None
        } else {
            plan_bulk_reduction(kernel, target, &plan).filter(|(id, ..)| !plan.choices.rows().contains_key(id))
        };
        plan.plan_product_stores(kernel, options);

        // Without two stages there is no stream. Report the missing memory instead of the missing ring.
        let minimum = if plan.stream.is_some() { 2 } else { 1 };

        let mut can_partition = (plan.matrix.warp || plan.matrix.placement.has_products())
            && !options.has_peers()
            && matches!(options.loop_schedule(), LoopSchedule::Auto | LoopSchedule::Ordinary)
            && launch.blocks_per_cluster() == 1
            && plan.pipelines.is_empty();

        // Selects the next fallback that the layout of the buffers shares with the layout of the transaction barriers,
        // which `barriers` identifies. Both must try these fallbacks in the order of the function's documentation.
        let fallback = |plan: &mut Self, reduction: &mut Option<_>, barriers: bool| {
            if inferred > 3 && !plan.matrix.stores.is_empty() {
                return Some(Fallback::Shorten);
            }

            // An optional transfer must not force an extra split or displace a packed input. The stores go first,
            // because their slots take far more memory than the alignment of the reduction.
            if plan.release_product_stores() {
                return Some(Fallback::Retry);
            }

            // Most pipelines can use ordinary copy groups without barriers, so the barriers do not displace a bulk
            // reduction or a bulk store. They only shorten the rings, down to a single stage, for a pipeline that
            // requires a bulk transfer.
            if barriers {
                let required = plan.pipelines.values().any(Pipeline::requires_bulk);
                return (inferred > 1 && required).then_some(Fallback::Shorten);
            }

            if reduction.take().is_some() || plan.release_bulk_store(kernel, options) {
                return Some(Fallback::Retry);
            }

            (inferred > minimum).then_some(Fallback::Shorten)
        };

        // A fallback can change the size or the owner of a tile. Compute the reusable slots from the buffers of this
        // attempt, including when adding an optional barrier to a successful layout.
        let layout = |plan: &Self, buffers: Vec<(ArrayType, usize)>| {
            let mut regions = regions(plan);
            let slots = plan.shared_slots(kernel, &buffers, &mut regions);
            SharedMemory::layout(buffers, maximum, &regions, &pins, &slots)
        };

        // Adds one more buffer to a complete layout and returns its index. If the buffer does not fit, the layout stays
        // as it is and the result is `None`.
        let reserve = |plan: &mut Self, buffer: (ArrayType, usize)| {
            let index = plan.shared_memory.buffers.len();
            let mut buffers = plan.shared_memory.buffers.clone();
            buffers.push(buffer);
            match layout(plan, buffers) {
                Ok(layout) => {
                    plan.shared_memory = layout;
                    Ok(Some(index))
                }
                Err(Error::SharedMemory { .. }) => Ok(None),
                Err(error) => Err(error),
            }
        };

        // A fallback changes the plan before it retries, so the next iteration computes the layout of smaller buffers.
        loop {
            let scratch = plan.instruction_scratch.iter().flat_map(|(id, types)| {
                // Start each buffer of a TMA transfer on a full swizzle period. This alignment also covers the 512-byte
                // period of the 64-byte swizzle on the right of a sparse product. The barriers of a product ring follow
                // its two destinations and need no such alignment.
                let staged = plan.matrix.transfers.contains_key(id) || plan.matrix.stores.contains_key(id);
                let sparse =
                    tmem_instruction(body.instruction(*id).unwrap()).is_some_and(|access| access.operation().sparse());
                types.iter().enumerate().map(move |(index, r#type)| {
                    // A sparse product whose left input is in tensor memory stages only its right input.
                    let swizzled = staged && index < 2 || sparse && index + 1 == types.len();
                    let alignment = if swizzled { MATRIX_ALIGNMENT } else { 256 };
                    (r#type.clone(), alignment)
                })
            });

            let buffers = plan.storage.iter().map(|(id, array)| {
                let mut loads = plan.pipelines.values().flat_map(Pipeline::loads);
                let tma = plan.tma_copies.iter().any(|copy| copy.destination() == *id)
                    || reduction.is_some_and(|(_, source, _)| source == *id)
                    || loads.any(|load| load.output() == *id && load.matrix().is_some());
                (array.clone(), if tma { 128 } else { 16 })
            });

            let mut buffers = buffers.chain(scratch).collect::<Vec<_>>();
            let mut require = |buffer| {
                buffers.push(buffer);
                buffers.len() - 1
            };

            // Each block of an independent pair owns two alternating barriers and a generation counter. These
            // and the cancellation response with its completion barrier stay live across the entire launch. A stream
            // keeps its responses together with its other barriers. The kernel cannot run without these buffers, so
            // they belong to the layout that the fallbacks shrink. `reserve` adds only buffers that can be left out.
            let paired = launch.blocks_per_cluster() > 2;
            let dynamic = plan.choices.dynamic_grid() && plan.stream.is_none();
            let pair_barriers = paired.then(|| require((ArrayType::new_static(DataType::U64, [4]), 16)));
            let stream_storage = plan.stream.as_ref().map(|stream| require((stream.storage(), 16)));
            let claim = dynamic.then(|| require(Self::grid_claim_buffer()));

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

            match layout(&plan, buffers) {
                Ok(_)
                    if !candidate.tried_smaller_group
                        && plan.benefits_from_more_groups(target, options)
                        && schedule.persistent_workers().is_none_or(|limit| plan.parallel_count <= limit.get() / 2)
                        && plan.partition_updates(kernel).is_some() =>
                {
                    // If narrower issues cannot make this layout fit, return to the wider group.
                    // A further split would exceed the grid size we just checked.
                    can_partition = false;
                    candidate.tried_smaller_group = true;
                    continue;
                }
                Err(Error::SharedMemory { required: bytes, .. }) => match fallback(&mut plan, &mut reduction, false) {
                    Some(Fallback::Retry) => continue,
                    Some(Fallback::Shorten) => return shorten(&plan, candidate),
                    None if plan.release_packed_inputs() => continue,
                    None if plan.split_product() => continue,
                    None if plan.partition_sum(kernel).is_some() => continue,
                    None if can_partition && plan.matrix.warp && plan.defer_matrix_inputs(kernel) => continue,
                    None if can_partition && plan.partition_updates(kernel).is_some() => continue,
                    None if !launch.shares_tiles() && plan.pipelines.values().any(Pipeline::requires_bulk) => {
                        return Self::build(kernel, target, candidate, options, schedule, false, ring_limit);
                    }
                    None => {
                        return Err(Error::SharedMemory {
                            required: required.map_or(bytes, |native| bytes.min(native)),
                            maximum,
                        });
                    }
                },
                layout => {
                    plan.shared_memory = layout?;
                    plan.pair_barriers = pair_barriers;
                    plan.stream_storage = stream_storage;
                    plan.grid_claim = claim;
                }
            }

            // Splitting channels can leave gaps between rows. Reserve barriers only for the final contiguous transfers,
            // and fall back to ordinary copy groups if the barriers would exceed the budget. Sibling loops share
            // barrier slots in the same way as their buffers.
            let stages = RegionStorage::place(&regions(&plan), 0, |region, offset| {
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
                let barriers = (ArrayType::new_static(DataType::U64, [stages]), 16);
                plan.pipeline_barriers = reserve(&mut plan, barriers.clone())?;
                if plan.pipeline_barriers.is_none() {
                    match fallback(&mut plan, &mut reduction, true) {
                        Some(Fallback::Retry) => continue,
                        Some(Fallback::Shorten) => return shorten(&plan, candidate),
                        None if launch.shares_tiles() => {
                            // No other plan can share tiles, so report the missing memory.
                            let buffers = [&plan.shared_memory.buffers[..], &[barriers]].concat();
                            layout(&plan, buffers)?;
                        }
                        None => {}
                    }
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
        plan.plan_unjoined_stores(kernel);

        // Releasing a bulk store to fit the shared memory budget can turn its source into a deferred
        // expression. Only the final storage assignments identify which writes can publish together.
        if let Some(unjoined) = &mut plan.unjoined_arrays {
            debug_assert!(plan.shared_memory.slots.is_empty());
            let body = kernel.definition().body();
            for group in plan.storage.chunk_by(|left, right| left.0.region() == right.0.region()) {
                group_array_writes(body.region_ref(group[0].0.region())?, group, unjoined);
            }
        }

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
            if automatic
                && let Some(store) = plan.deferred_store(kernel)
                && let Some(claim) = reserve(&mut plan, Self::grid_claim_buffer())?
            {
                plan.grid_claim = Some(claim);
                plan.deferred_store = Some(store);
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
                    tmem_instruction(instruction).map(TmemAccess::operation),
                    Some(TmemOperation::Load | TmemOperation::LoadReduce { .. }),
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
            plan.pair_barriers = reserve(&mut plan, (ArrayType::scalar(DataType::U64), 16))?;
        }

        Ok(plan)
    }

    /// Matrix transfers are optional even when explicit copies require TMA. Peer bodies must use the addresses
    /// resolved on the device, so keep their ordinary loads and stores.
    pub(super) fn can_use_matrix_maps(options: &Options) -> bool {
        options.tma() && !options.has_peers()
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

        if let Some(pipeline) = self.registers() {
            return pipeline.stages();
        }

        let rings = self.product_rings.values().flatten().map(|ring| ring.stages());
        self.pipelines.values().map(|pipeline| pipeline.stages()).chain(rings).max().unwrap_or(0)
    }

    /// Reads immutable matrices from their parameter windows when shared snapshots would exceed the budget.
    /// A loop can borrow a private input as writable storage. Trace that ownership back through earlier loops
    /// that forward the value, including zero-trip loops.
    fn defer_matrix_inputs<Extension: GpuExtension>(&mut self, kernel: &VerifiedKernel<'_, Extension>) -> bool {
        let entry = kernel.definition().body().entry_region_ref();
        if entry.instructions_in_closure().any(|(_, instruction)| {
            !matches!(
                instruction.operation(),
                KernelOperation::Portable(_) | KernelOperation::TileLoad(_) | KernelOperation::TileStore(_)
            )
        }) {
            return false;
        }

        let mut writable = HashSet::new();
        let mut deferred = HashSet::new();
        for instruction in entry.instructions().iter().rev() {
            match instruction.operation() {
                KernelOperation::Portable(ArrayIrOperation::While(_)) => {
                    let nested = entry.with_id(instruction.regions()[1]).unwrap();
                    for (index, &input) in instruction.inputs().iter().enumerate() {
                        if nested.input_ids()[index] != nested.output_ids()[index]
                            || writable.contains(&instruction.outputs()[index])
                        {
                            writable.insert(input);
                        }
                    }
                }
                KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_)) => {
                    let value = instruction.outputs()[0];
                    if !writable.contains(&value)
                        && array_type(entry, value).rank() == 2
                        && let Some(parameter) = entry.input_ids().iter().position(|&id| id == instruction.inputs()[0])
                        && kernel.definition().operation().parameters()[parameter].access()
                            == KernelParameterAccess::ReadOnly
                    {
                        deferred.insert(ValueId::new(entry.id(), value));
                    }
                }
                _ => {}
            }
        }

        let count = self.storage.len();
        self.storage.retain(|(id, _)| !deferred.contains(id));
        count != self.storage.len()
    }

    /// Splits the columns of a loop sum and its reduction stores between blocks. Each output must come from a private
    /// product, possibly transposed and rounded. Follow uses backwards from the stores so the same input can supply all
    /// channels to a contraction and just one interval to another product.
    ///
    /// For example, for a group of columns `c`, a block computing `Xᵀ · Y` writes `Xᵀ · Y[:, c]`. If the result is
    /// transposed before the store, the block computes `X[:, c]ᵀ · Y` instead. The other products and all reductions
    /// still see their full inputs.
    fn partition_updates<Extension: GpuExtension>(&mut self, kernel: &VerifiedKernel<'_, Extension>) -> Option<()> {
        if self.parallel_count > i32::MAX as usize / 2 {
            return None;
        }

        let entry = kernel.definition().body().entry_region_ref();
        let call = kernel.definition().operation();
        let (store, prefix) = entry.instructions().split_last()?;
        let KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(write)) = store.operation() else {
            return None;
        };
        let &[destination, result] = store.inputs() else { return None };
        let parameter = entry.input_ids().iter().position(|&input| input == destination)?;
        let output = &call.parameters()[parameter];
        let uses = atom_use_counts(entry);
        if !write.transforms().is_empty()
            || output.access() != KernelParameterAccess::WriteOnly
            || output.mapping().tiling_counts(call.grid()).is_none()
            || uses[destination.index()] != 1
            || uses[result.index()] != 1
        {
            return None;
        }

        let dimensions = shape(&array_type(entry, result)).ok()?;
        let &[_, channels] = dimensions.as_slice() else { return None };
        let current = self.channel_groups.map_or(channels, |(_, width)| width);
        if !current.is_multiple_of(16) || current == 0 {
            return None;
        }
        let width = current / 2;

        let (update, earlier) = prefix.split_last()?;
        if !matches!(update.operation(), KernelOperation::Portable(ArrayIrOperation::While(_))) {
            return None;
        }

        let position = update.outputs().iter().position(|&id| id == result)?;
        let initial = update.inputs()[position];
        let body = entry.with_id(update.regions()[1]).ok()?;
        let carry = body.input_ids()[position];
        let sum = body.output_ids()[position];
        let condition = entry.with_id(update.regions()[0]).ok()?;
        if self.accumulator(ValueId::new(body.id(), sum)) != Some(carry)
            || uses[initial.index()] != 1
            || atom_use_counts(condition)[condition.input_ids()[position].index()] != 0
            || !condition.instructions().iter().all(|instruction| read_only(instruction.operation()))
        {
            return None;
        }

        // Repeating the prefix must have no visible effects. Only the final loop writes tiles, and
        // only its invariant inputs can evaluate a row normalization as part of a matrix fragment.
        let mut deferred = HashSet::new();
        let mut initialized = false;
        for instruction in earlier {
            match instruction.operation() {
                KernelOperation::Portable(ArrayIrOperation::While(_)) => {
                    for &id in instruction.regions() {
                        let region = entry.with_id(id).ok()?;
                        if id == body.id() || !region.instructions().iter().all(|op| read_only(op.operation())) {
                            return None;
                        }

                        if !self.matrix.warp {
                            defer_product_inputs(region, &mut deferred);
                        }
                    }
                }
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Zero(_))) => {
                    initialized |= instruction.outputs() == [initial];
                }
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Div(_))) => {
                    let value = instruction.outputs()[0];
                    if uses[value.index()] == 1
                        && let Some(index) = update.inputs().iter().position(|&input| input == value)
                        && body.input_ids()[index] == body.output_ids()[index]
                        && shape(&array_type(entry, value)).ok()? == dimensions
                        && matches!(shape(&array_type(entry, instruction.inputs()[1])).ok()?.as_slice(), [_, 1])
                    {
                        deferred.insert(ValueId::new(entry.id(), value));
                    }
                }
                operation if read_only(operation) => {}
                _ => return None,
            }
        }

        let counts = atom_use_counts(body);
        let mut fragments = HashSet::new();
        let mut axes = HashMap::new();
        let producers = kernel.producers(body.id())?;
        let mut rounded = HashMap::new();
        axes.insert(ValueId::new(entry.id(), initial), 1);
        axes.insert(ValueId::new(entry.id(), result), 1);
        let mut needed = HashMap::from([(sum, 1)]);
        let mut stores = 0;
        for instruction in body.instructions().iter().rev() {
            let inputs = instruction.inputs();
            if matches!(
                instruction.operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_)))
            ) {
                fragments.extend(inputs.iter().copied());
            }

            if let KernelOperation::TileStore(store) = instruction.operation() {
                if !store.is_reduction() || !matches!(store.block_shape(), [_, n] if *n == channels) {
                    return None;
                }

                stores += 1;
                needed.insert(inputs[3], 1);
                continue;
            }
            if !read_only(instruction.operation()) {
                return None;
            }

            let &[value] = instruction.outputs() else { continue };
            let id = ValueId::new(body.id(), value);

            // A product rounded at its only use can write the converted vector directly from tensor memory.
            // This also applies to full-width contractions feeding the partitioned updates.
            if !self.matrix.warp
                && let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ConvertElementType(cast))) =
                    instruction.operation()
                && !cast.bitcast()
                && matches!(cast.data_type(), DataType::BF16 | DataType::F16)
                && counts[inputs[0].index()] == 1
                && let Some(index) = producers.get(inputs[0])
                && self.matrix.placement.contains(InstructionId::new(body.id(), index))
            {
                rounded.insert(ValueId::new(body.id(), inputs[0]), cast.data_type());
            }

            if let Some(axis) = needed.remove(&value) {
                if counts[value.index()] != 1 {
                    return None;
                }

                let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = instruction.operation() else {
                    return None;
                };

                match operation {
                    ArrayOperation::Add(_) if value == sum => {
                        needed.insert(*inputs.iter().find(|&&input| input != carry)?, axis);
                    }
                    ArrayOperation::ConvertElementType(_) | ArrayOperation::Transpose(_) => {
                        let input_axis = match operation {
                            ArrayOperation::Transpose(transpose) => transpose.permutation().normalize(2).ok()?[axis],
                            _ => axis,
                        };
                        needed.insert(inputs[0], input_axis);
                        if !self.matrix.warp {
                            deferred.insert(id);
                        }
                    }
                    ArrayOperation::Dot(_) if axis == 1 || width <= 16 || width.is_multiple_of(16) => {}
                    _ => return None,
                }

                axes.insert(id, axis);
            } else if (matches!(instruction.operation(), KernelOperation::TileLoad(_))
                || fragments.contains(&value)
                    && matches!(
                        instruction.operation(),
                        KernelOperation::Portable(ArrayIrOperation::Array(
                            ArrayOperation::Transpose(_) | ArrayOperation::ConvertElementType(_)
                        ))
                    ))
                && !body.output_ids().contains(&value)
                && matches!(shape(&array_type(body, value)).ok()?.as_slice(), [m, n] if *n == channels || *m == channels)
            {
                deferred.insert(id);
            }
        }

        if !initialized || stores == 0 || !needed.is_empty() {
            return None;
        }

        if !self.matrix.warp {
            self.partition_products(kernel, &axes, width)?;
            self.defer_matrix_inputs(kernel);
        }

        // Tile reductions cannot alias reads in a verified kernel. Keep the full immutable inputs as views so
        // each product can load just its fragment, even when a different use contracts that axis.
        self.storage.retain_mut(|(id, array)| {
            if let Some(&axis) = axes.get(id) {
                let mut dimensions = shape(array).unwrap();
                dimensions[axis] = width;
                *array = ArrayType::new_static(array.data_type(), dimensions);
            }
            if let Some(&data_type) = rounded.get(id) {
                *array = array.clone().with_data_type(data_type);
            }
            !deferred.contains(id)
        });

        // A full-window bulk copy would also write the columns of other groups.
        self.bulk_stores.clear();
        self.parallel_count *= 2;
        self.channel_groups = Some((channels / width, width));
        self.partitioned_update = Some(body.id());
        Some(())
    }

    /// Assigns temporaries with disjoint lifetimes in the same region to a common shared memory slot.
    ///
    /// A slot stays busy through the instruction that reads it, including the write of that instruction's result.
    /// A deferred expression reads its inputs at its consumers. Walk backwards first to extend their lifetimes,
    /// then give each result the smallest available slot that can hold it. The returned vector maps each reusable
    /// buffer in `buffers` to its physical owner. [`Self::storage`] comes first, followed by the packing buffers of
    /// partitioned products. Any remaining buffers keep their own storage.
    ///
    /// For partitioned updates this also separates the lifetimes of the prefix and final loop in `regions`,
    /// allowing the latter to reuse an entire earlier accumulator.
    ///
    /// An asynchronous copy can start writing before its load appears in the body. Keep the entire copy ring separate
    /// and exclude schedules that move other instructions across these boundaries.
    fn shared_slots<Extension: GpuExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        buffers: &[(ArrayType, usize)],
        regions: &mut Vec<RegionStorage>,
    ) -> Vec<Option<usize>> {
        let body = kernel.definition().body();
        if self.launch.blocks_per_cluster() != 1
            || self.unjoined_arrays.is_some()
            || self.product_rings.values().any(Result::is_ok)
            || !self.wgmma_pairs.is_empty()
            || !self.matrix.transfers.is_empty()
            || !self.matrix.stores.is_empty()
            || !self.matrix.prefetches.is_empty()
            || self.matrix.placement.scaled_sum().is_some()
            || body.regions().iter().flat_map(|region| region.instructions()).any(|instruction| {
                !matches!(
                    instruction.operation(),
                    KernelOperation::Portable(_) | KernelOperation::TileLoad(_) | KernelOperation::TileStore(_)
                )
            })
        {
            return Vec::new();
        }

        let mut slots = vec![None; self.storage.len()];
        for index in 0..body.regions().len() {
            let id = RegionId::new(index);
            let region = body.region_ref(id).unwrap();
            let mut stored = vec![None; region.atoms().len()];
            let first = self.storage.partition_point(|(value, _)| value.region() < id);
            for (index, (value, _)) in self.storage.iter().enumerate().skip(first) {
                if value.region() != id {
                    break;
                }
                stored[value.atom().index()] = Some(index);
            }

            // Region outputs are copied back after the last instruction. Unchanged loop carries borrow the incoming
            // buffer even if the loop executes zero iterations.
            let instructions = region.instructions();
            let mut last = vec![0; region.atoms().len()];
            for output in region.output_ids() {
                last[output.index()] = instructions.len();
            }

            for (position, instruction) in instructions.iter().enumerate().rev() {
                let mut end = position;
                if matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_))) {
                    for (input, output) in instruction.inputs().iter().zip(instruction.outputs()) {
                        if stored[output.index()].is_none() {
                            last[input.index()] = last[input.index()].max(last[output.index()]);
                        }
                    }
                } else {
                    for output in instruction.outputs() {
                        if stored[output.index()].is_none() {
                            end = end.max(last[output.index()]);
                        }
                    }
                }

                // An independent operation can move into the next product, across at most one transpose.
                if matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::Array(_)))
                    && let [output] = instruction.outputs()
                    && stored[output.index()].is_some()
                    && self.matrix.placement.can_overlap(region, position)
                {
                    end = position + 2;
                    last[output.index()] = last[output.index()].max(end);
                }

                let inputs = match instruction.operation() {
                    KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
                        arrays::value_inputs(operation, instruction.inputs())
                    }
                    _ => instruction.inputs(),
                };

                for input in inputs {
                    last[input.index()] = last[input.index()].max(end);
                }
            }

            let mut intervals = Vec::new();
            for (position, instruction) in instructions.iter().enumerate() {
                let [output] = instruction.outputs() else { continue };
                let Some(index) = stored[output.index()] else { continue };
                let (array, alignment) = &buffers[index];
                if *alignment != 16
                    || matches!(
                        self.pipeline_loads.get(&InstructionId::new(id, position)),
                        Some(LoopLoad::Index | LoopLoad::Prefetched | LoopLoad::Matrix)
                    )
                    || !matches!(
                        instruction.operation(),
                        KernelOperation::TileLoad(_)
                            | KernelOperation::Portable(
                                ArrayIrOperation::Array(_) | ArrayIrOperation::ReferenceRead(_)
                            )
                    )
                {
                    continue;
                }

                let bytes = ArrayAddressing::new(array.clone()).unwrap().storage_byte_len();
                let end = last[output.index()].max(position);
                intervals.push((Reverse(bytes), position, index, end));
            }

            // Place the largest arrays first so that a long-lived scalar cannot take a whole matrix slot away from a
            // later matrix. Each slot's intervals are disjoint, so only the last one that starts by `end` can overlap
            // the candidate. Search from the smallest slot upwards.
            intervals.sort_unstable();

            // A partitioned update has two phases. Its final loop can reuse an earlier sum after its last reader
            // (e.g., a row reduction). The new accumulator can also overlap the sum if initialized after that reader.
            // Place each with the loops that need it, leaving the other live values at fixed offsets.
            //
            //   Prefix      [previous sum | scratch for the preceding loops]
            //   Update      [new sum | scratch for the last loop]
            if id == body.entry()
                && let Some(last_body) = self.partitioned_update
            {
                let entry = &mut regions[id.index()];
                let removed = entry.children.pop();
                debug_assert_eq!(removed, Some(last_body));
                let update = instructions.iter().rposition(|op| op.regions().contains(&last_body)).unwrap();
                if let Some(position) = intervals.iter().position(|&(_, _, _, end)| end < update) {
                    let (_, _, index, end) = intervals.remove(position);
                    entry.buffers = index..index + 1;
                    let previous = instructions[..update].iter().rposition(|op| !op.regions().is_empty());
                    let end = end.max(previous.unwrap_or(0));
                    if let Some(position) = intervals.iter().position(|&(_, start, _, _)| start > end && start < update)
                    {
                        let (_, _, index, _) = intervals.remove(position);
                        regions.push(RegionStorage { buffers: index..index + 1, children: vec![last_body] });
                    }
                }
            }

            let mut owners = Vec::<(usize, BTreeMap<usize, usize>)>::new();
            for (_, start, index, end) in intervals {
                let available = owners
                    .iter_mut()
                    .rev()
                    .find(|(_, live)| live.range(..=end).next_back().is_none_or(|(_, &until)| until < start));
                if let Some((owner, live)) = available {
                    slots[index] = Some(*owner);
                    live.insert(start, end);
                } else {
                    owners.push((index, BTreeMap::from([(start, end)])));
                }
            }
        }

        // Partitioned products wait for completion before the next one starts. Each packs at most two
        // inputs. Share the larger buffers with one another and the smaller ones with one another so that
        // a product with a large left input can reuse the space of one with a large right input.
        if self.partitioned_update.is_some() && !self.matrix.warp {
            let mut groups = [Vec::new(), Vec::new()];
            let mut inputs = Vec::with_capacity(2);
            for (_, arrays) in &self.instruction_scratch {
                for array in arrays {
                    let bytes = ArrayAddressing::new(array.clone()).unwrap().storage_byte_len();
                    inputs.push((bytes, slots.len()));
                    slots.push(None);
                }

                inputs.sort_unstable();
                for (group, input) in groups.iter_mut().zip(inputs.drain(..).rev()) {
                    group.push(input);
                }
            }

            for group in groups {
                if let Some(&(_, owner)) = group.iter().max() {
                    for (_, index) in group {
                        slots[index] = (index != owner).then_some(owner);
                    }
                }
            }
        }

        slots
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

        if let Some(products) = self.registers() {
            let (region, usage) = products.resources();
            resources[region.index()] = usage;
            return resources;
        }

        if let Some(products) = self.entry.fragments() {
            let (region, usage) = products.resources(kernel);
            resources[region] = usage;
            return resources;
        }

        // Several typed views of a temporary or packing buffer can start at the same offset.
        // Count the largest one once per region.
        let mut sizes = HashMap::<_, usize>::new();
        let mut account = |region: RegionId, offset, array: &ArrayType| {
            if let Some(usage) = resources.get_mut(region.index()) {
                let size = sizes.entry((region, offset)).or_default();
                let previous = *size;
                *size = previous.max(ArrayAddressing::new(array.clone()).unwrap().storage_byte_len());
                usage.shared_bytes += *size - previous;
            }
        };
        let mut offsets = self.shared_memory.offsets.iter();
        for (id, array) in &self.storage {
            account(id.region(), *offsets.next().unwrap(), array);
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
            for array in arrays {
                let offset = *offsets.next().unwrap();
                account(id.region(), offset, array);
                if let Some(regions) = users.get(id) {
                    for &region in regions {
                        account(region, offset, array);
                    }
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

    /// Returns whether the launch overlaps its products with independent row operations or copies, which replaces the
    /// ordinary walk of the loop.
    pub(crate) fn pairs_products(&self) -> bool {
        matches!(
            self.entry,
            EntrySchedule::Pipeline(_)
                | EntrySchedule::Registers(_)
                | EntrySchedule::Dual(_)
                | EntrySchedule::Fragments(_)
        )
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
            || self.entry.fragments().is_some()
            || self.specialized() && (groups > 0 || self.pipeline_stages() > 0)
    }

    /// Returns whether a single block uses separate computation, matrix and copy warps.
    pub(super) fn specialized(&self) -> bool {
        self.product_roles().has_matrix_warp()
    }

    /// Returns the threads that compute, issue products and copy tiles in each block. Emission and the synchronization
    /// checks use the same roles. Call this again after changing the launch or the warp layout.
    pub(super) fn product_roles(&self) -> ProductRoles {
        let threads = self.launch.threads_per_block();
        let mut roles = if self.registers().is_some() {
            ProductRoles::separate(AccumulatorStorage::Registers, threads - 32)
        } else if let Some(products) = self.entry.fragments() {
            ProductRoles::separate(AccumulatorStorage::Registers, 32 * products.warps() as u32)
        } else if !self.uses_tmem {
            ProductRoles::shared(AccumulatorStorage::Registers, threads)
        } else if self.deferred_store.is_some() {
            ProductRoles::shared(AccumulatorStorage::TensorMemory, 128).with_store_warpgroup()
        } else if matches!(threads, SPECIALIZED_THREADS | PAIRED_ROW_THREADS) {
            ProductRoles::separate(AccumulatorStorage::TensorMemory, threads - 64)
        } else {
            ProductRoles::shared(AccumulatorStorage::TensorMemory, threads)
        };

        if self.choices.copy_warp() {
            roles = roles.with_copy_warp();
        }

        match &self.warp_layout {
            Some(layout) => roles.with_layout(layout),
            None => roles,
        }
    }

    /// Returns whether every thread can wait for the tensor memory operation that the instruction at `index` completes,
    /// because the block barrier of the load that follows can also serve the wait.
    ///
    /// All 128 threads of a single block take part in that load. A larger block has threads that do not load, and
    /// a pair also synchronizes its two blocks. Without a barrier at the wait, the load must not depend on shared
    /// memory that other threads wrote. It can therefore have no mask, and its result must go straight to a global
    /// parameter in the original order of the program. Slices and widened results are also excluded because they have
    /// not been measured. An array operation that [overlaps](overlaps_tensor_memory) the tensor memory work leaves its
    /// own barrier to the wait, so the wait keeps it.
    pub(super) fn waits_in_every_thread<Extension: GpuExtension>(
        &self,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        index: usize,
    ) -> bool {
        let instructions = region.instructions();
        let Some(load) = instructions.get(index + 1) else { return false };
        if tmem_operation(load) != Some(TmemOperation::Load)
            || self.choices.barrier_tests()
            || self.launch.threads_per_block() != 128
            || self.launch.blocks_per_program() != 1
        {
            return false;
        }

        let result = ValueId::new(region.id(), load.outputs()[0]);
        let id = InstructionId::new(region.id(), index + 1);
        self.matrix.direct.contains_key(&result)
            && !self.matrix.store_windows.contains_key(&result)
            && !self.matrix.stores.contains_key(&id)
            && !(index > 0 && overlaps_tensor_memory(instructions, index - 1))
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
            Some(
                LoopLoad::Ordinary | LoopLoad::Required(_) | LoopLoad::Index | LoopLoad::Prefetched | LoopLoad::Matrix,
            )
            | None => None,
        }
    }

    /// Returns the native instruction family for a prefetched tile, as shown in the compiler report. The load must have
    /// an entry in the plan, which holds whenever [`Self::pipelines_load`] returns `Some(true)`.
    pub(crate) fn pipeline_copy(&self, id: InstructionId) -> &'static str {
        if self.pipeline_loads[&id] == LoopLoad::Index {
            "index table"
        } else if self.pipeline_loads[&id] == LoopLoad::Matrix
            || self.pipelines.get(&id.region()).is_some_and(|pipeline| pipeline.uses_tensor_map(id))
        {
            "cp.async.bulk.tensor"
        } else if self.entry.pipeline().is_some()
            || self.registers().is_some()
            || self.entry.fragments().is_some()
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

    /// Returns the tokens of the products that the next product issues together with its own.
    pub(crate) fn joint_products(&self) -> &HashSet<ValueId> {
        &self.matrix.joint_products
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

    /// Checks that the two blocks of a cluster can [run one program each](Launch::with_blocks_per_program) and share
    /// tiles. All other launches pass.
    ///
    /// The blocks pair up programs `2 * i` and `2 * i + 1`, which must only differ in the last parallel coordinate and
    /// must both exist. A block with [persistent workers](Self::persistent_workers) advances by their number, so that
    /// number must be even as well.
    fn validate_shared_tiles<Extension: KernelExtension>(
        &self,
        kernel: &VerifiedKernel<'_, Extension>,
        schedule: &KernelSchedule,
    ) -> Result<(), Error> {
        if !self.launch.shares_tiles() {
            return Ok(());
        }

        let grid = kernel.definition().operation().grid();
        let last = grid.axes().iter().rfind(|axis| axis.execution() == GridExecution::Parallel);
        let extent = last.map_or(1, |axis| axis.extent().value().unwrap());
        let workers = self.persistent_workers(schedule).map_or(0, NonZeroUsize::get);
        let capacity = descriptor_capacity(self.buffer_types.len());

        let failure = if self.uses_tmem {
            Some("does not support tensor memory".to_owned())
        } else if self.choices.dynamic_grid() {
            Some("does not support a dynamic grid".to_owned())
        } else if !extent.is_multiple_of(2) {
            Some(format!("requires an even extent of the last parallel grid axis instead of {extent}"))
        } else if !workers.is_multiple_of(2) {
            Some(format!("requires an even number of persistent workers instead of {workers}"))
        } else if self.tensor_maps(kernel).count() > capacity {
            Some(format!("needs more tensor maps than the {capacity} that fit in the kernel arguments"))
        } else {
            None
        };
        if let Some(failure) = failure {
            return Err(Error::Invalid { message: format!("one block per program {failure}") });
        }

        let fallbacks = self.pipeline_loads.iter().filter_map(|(&id, load)| match load {
            LoopLoad::Ordinary => {
                let reason = "it must read a read-only parameter directly, and its loop must count by one from a \
                              constant to a constant limit in at least two iterations, without branches or explicit \
                              copies";
                Some((id, reason))
            }
            LoopLoad::Fallback(reason) => Some((id, *reason)),
            LoopLoad::Required(_) | LoopLoad::Index | LoopLoad::Prefetched | LoopLoad::Matrix => None,
        });
        if let Some((id, reason)) = fallbacks.min() {
            let instruction = kernel.definition().body().instruction(id)?;
            let reason = format!("one block per program requires that this tile load runs ahead ({reason})");
            return Err(Error::Unsupported { operation: instruction.operation().name(), reason }
                .at_instruction(id, instruction.provenance()));
        }

        if !self.pipelines.values().any(Pipeline::shares_tiles) {
            let message = "one block per program requires a tile that both blocks load. The window of its parameter \
                           must not depend on the last parallel grid axis, its position in the window must depend only \
                           on constants and the loop counter, and its loop must request at least two pipeline stages";
            return Err(Error::Invalid { message: message.to_owned() });
        }

        Ok(())
    }

    /// A 16-byte aligned grid response followed by its 8-byte completion barrier.
    pub(super) fn grid_claim_buffer() -> (ArrayType, usize) {
        (ArrayType::new_static(DataType::U64, [3]), 16)
    }

    /// Returns the checked number of parallel programs before cluster expansion.
    pub(crate) fn parallel_count(&self) -> usize {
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

    /// Returns whether `region` is the loop body matched by a split-product schedule. Only that body executes with the
    /// split product and row instructions.
    pub(super) fn is_split_product_body(&self, region: RegionId) -> bool {
        self.entry.dual().is_some_and(|products| products.is_split_products() && products.body() == region)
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
    /// source of a bulk store always gets an allocation at first, which [`Self::release_bulk_store`] can remove. The
    /// same pass charges instructions and literal elements against [`Options::maximum_instructions`] and validates
    /// the native requirements of each instruction.
    ///
    /// A loop can lend its storage to a sibling if it has a single caller and either drains a copy pipeline or
    /// contains only [`read_only`] operations and synchronous writes.
    fn plan_body<Extension: GpuExtension>(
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
        let mut buffered = launch.blocks_per_cluster() == 1
            && options.launch().is_none()
            && options.mma() == Some(Mma::Warp)
            && matches!(options.loop_schedule(), LoopSchedule::Auto)
            && !options.has_peers()
            && body
                .entry_region_ref()
                .instructions()
                .iter()
                .any(|op| matches!(op.operation(), KernelOperation::AsyncCopy(_)));
        let mut partial = false;
        for (id, instruction) in body.entry_region_ref().instructions_in_closure() {
            if buffered {
                match instruction.operation() {
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_))) => {
                        let region = body.region_ref(id.region())?;
                        let output = array_type(region, instruction.outputs()[0]);
                        partial = mma::partial_warp(&output);
                        buffered = partial
                            && instruction
                                .inputs()
                                .iter()
                                .all(|&input| array_type(region, input).static_dimensions().is_some());
                    }
                    KernelOperation::Extension(_)
                    | KernelOperation::Call(_)
                    | KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ScaledDot(_))) => {
                        buffered = false
                    }
                    _ => {}
                }
            }
            if options.mma() == Some(Mma::Tmem)
                && let KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(operation))) =
                    instruction.operation()
            {
                let region = body.region_ref(id.region())?;
                let inputs = [0, 1].map(|index| array_type(region, instruction.inputs()[index]));
                let split_products = self.is_split_product_body(id.region());
                self.product_rows(target, id)
                    .and_then(|rows| self.matrix.placement.add(id, operation, &inputs, rows, split_products))
                    .map_err(|error| error.at_instruction(id, instruction.provenance()))?;
                self.uses_tmem = true;
            }

            if let KernelOperation::Extension(extension) = instruction.operation()
                && extension.operation() == GpuOperation::BlockScaledMatmul
            {
                let region = body.region_ref(id.region())?;
                let inputs = [0, 1, 2, 3].map(|index| array_type(region, instruction.inputs()[index]));
                self.product_rows(target, id)
                    .and_then(|rows| self.matrix.placement.add_scaled(id, options, &inputs, rows))
                    .map_err(|error| error.at_instruction(id, instruction.provenance()))?;
                self.uses_tmem = true;
            }

            if let Some(access) = tmem_instruction(instruction) {
                let operation = access.operation();
                target
                    .validate_tmem_launch(launch)
                    .map_err(|error| error.at_instruction(id, instruction.provenance()))?;
                if operation.accumulation().is_some() {
                    let region = body.region_ref(id.region())?;
                    validate_tmem_product(target, region, instruction.inputs(), access)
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

        // An explicit async copy excludes shared slot reuse. Without loops there are no in-place carries,
        // overlapping loop arenas or partitioned updates. Keep native and user-scheduled work on its own path.
        self.unjoined_arrays = (buffered && partial && loops.is_empty()).then(HashSet::new);

        // Reserve the maps of explicit copies and one possible bulk reduction before assigning a pair to a product.
        let matrix_pairs = if Self::can_use_matrix_maps(options) {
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

        // A product ring also copies the tiles of a product right before its loop. Plan the loops without nested
        // regions first, so that no pipeline of an enclosing loop copies these tiles again.
        let nested = loops
            .iter()
            .map(|(_, instruction, ..)| {
                let region = body.region(instruction.regions()[1]).unwrap();
                region.instructions().iter().any(|instruction| !instruction.regions().is_empty())
            })
            .collect::<Vec<_>>();
        let mut order = (0..loops.len()).collect::<Vec<_>>();
        order.sort_by_key(|&index| nested[index]);

        // Each hinted product ring may need a distinct pair of descriptors. An inferred ring cannot take the
        // last pair from a later loop whose loads must run ahead. Loops with nested regions never become rings.
        let hints = loops.iter().zip(&nested).filter(|(_, nested)| !**nested);
        let mut reserved = hints.filter(|((_, _, hint, _), _)| hint.is_some_and(|depth| depth.get() > 1)).count();

        // A loop chooses its depth independently of its parent. Where callers share a region, even one explicit
        // request makes lookahead mandatory. A later caller using the kernel default cannot relax that requirement.
        let mut counted = vec![None; body.regions().len()];
        let mut requests = vec![None; body.regions().len()];
        let mut parent = None;
        let mut captures = Vec::new();
        let mut reusable = HashSet::new();
        let mut inferred = 0;
        for index in order {
            let (id, instruction, hint, ref bounds) = loops[index];
            let stages =
                hint.or(options.loop_schedule().copy_stages(id)).map_or(self.default_stages, |stages| stages.get());
            if stages > 1 {
                reserved -= usize::from(hint.is_some() && !nested[index]);
                for region in instruction.regions() {
                    *requests[region.index()].get_or_insert(false) |= hint.is_some();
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
            let budget = infer.then(|| target.shared_memory_limit(schedule));
            let capacity = if infer { matrix_pairs.saturating_sub(reserved) } else { matrix_pairs };

            let ring = depth > 1 && self.plan_product_ring(kernel, options, id, depth, exclusive, capacity, budget);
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
                target,
                launch,
                schedule,
                &mut self.matrix,
                self.choices.rows().is_empty(),
                Self::can_use_matrix_maps(options),
            );
        }

        // Blocks with separate programs cannot run without the tensor maps of their rings. WGMMA products use the rest.
        let ring_maps = self.tensor_maps(kernel).count();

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
            let mut depths = if self.stores_arrays && has_products(region) {
                literal_fills(region)
            } else {
                array_depths(region, options, loop_body, self.unjoined_arrays.is_some())
            };

            // A bulk store needs its source in shared memory. The expressions that feed the source stay in registers.
            for id in self.bulk_stores.keys().filter(|id| id.region() == region.id()) {
                depths[region.instructions()[id.index()].inputs()[1].index()] = 0;
            }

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
                let last = self.defer_window_copies(kernel, options, &mut skip_storage, &mut depths);
                if let Some(last) = last {
                    self.plan_window_stores(kernel, last, &depths);
                    self.partitioned_copies = target.selects_measured_schedules()
                        && !options.tma()
                        && !self.choices.dynamic_grid()
                        && self.can_partition_copies(kernel, &depths);
                }
            }
            if matrix_pairs > 0 && !self.pipelines.contains_key(&region.id()) {
                let counter = body_loops[region_index]
                    .filter(|_| uses[region_index] == 1)
                    .and_then(|owner| loops[owner].3.as_ref())
                    .map(|(position, range, _)| (*position, range.clone()));
                if self.uses_tmem {
                    self.plan_matrix_transfers(kernel, launch, region, counter, matrix_pairs, &mut skip_storage);
                } else {
                    let capacity = matrix_pairs.saturating_sub(ring_maps.div_ceil(2));
                    self.plan_wgmma_transfers(kernel, options, region, counter, capacity, &mut skip_storage);
                }
            }

            let plan_tiles = self.uses_tmem && launch.blocks_per_program() == 1;
            if updates || plan_tiles {
                let mut counts = atom_use_counts(region);
                if updates {
                    plan_accumulators(region, induction, &counts, &mut self.accumulators);
                    self.matrix.placement.plan_sums(region, &counts, &mut self.accumulators, &mut skip_storage);
                }

                if plan_tiles {
                    tiles::plan_tiles(region, &counts, &mut self.matrix, &mut depths, &[]);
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

                // The transaction of a WGMMA product covers both of its inputs and needs one barrier.
                if !self.uses_tmem && self.matrix.transfers.contains_key(&id) {
                    self.instruction_scratch.last_mut().unwrap().1.push(ArrayType::scalar(DataType::U64));
                }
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

    /// Replaces the bulk store of an expression that [`deferred_depths`] can defer with ordinary stores, which evaluate
    /// the expression in registers and need no storage for its result. Returns whether the plan had such a store.
    fn release_bulk_store<Extension: GpuExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        options: &Options,
    ) -> bool {
        // Assigned warps own the storage of their results.
        if self.bulk_stores.is_empty() || !self.choices.rows().is_empty() {
            return false;
        }

        // Only the final write of a region can consume a deferred expression.
        let entry = kernel.definition().body().entry_region_ref();
        let depths = if self.stores_arrays && has_products(entry) {
            literal_fills(entry)
        } else {
            deferred_depths(entry, options, false)
        };
        let source = |id: &InstructionId| entry.instructions()[id.index()].inputs()[1];
        let Some(id) = self.bulk_stores.keys().copied().find(|id| depths[source(id).index()] > 0) else {
            return false;
        };

        let value = ValueId::new(entry.id(), source(&id));
        self.bulk_stores.remove(&id);
        self.storage.retain(|(stored, _)| *stored != value);

        true
    }

    /// Reads windows directly in the threads that write the corresponding outputs, including at the boundary of
    /// a padded tile. A pointwise kernel can also evaluate the expressions between those reads and writes in
    /// registers. Otherwise only adjacent copies qualify, e.g., when publishing a sequence of slices to a peer.
    ///
    /// Returns the last instruction of a pointwise kernel whose expressions were deferred, ignoring trace markers after
    /// it. [`Self::plan_window_stores`] then selects how to write their results.
    fn defer_window_copies<Extension: GpuExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        options: &Options,
        skip: &mut [bool],
        depths: &mut [u8],
    ) -> Option<InstructionId> {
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
                if matches!(operation.operation(), GpuOperation::Trace { .. }))
        };
        let first = instructions.iter().position(computation)?;
        let last = instructions.iter().rposition(computation).unwrap();
        let mut instructions = &instructions[first..=last];

        // Both blocks can read their own completed copies in the expression that writes the output. Keep
        // the original storage if any read precedes the last wait, e.g., a snapshot before a second copy.
        let paired = self.launch.blocks_per_program() == 2;
        if paired {
            let wait = instructions.iter().rposition(|row| matches!(row.operation(), KernelOperation::Wait(_)))?;
            if !instructions[..wait].iter().all(|row| {
                matches!(
                    row.operation(),
                    KernelOperation::Scratch(_) | KernelOperation::AsyncCopy(_) | KernelOperation::Wait(_)
                )
            }) {
                return None;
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
            return None;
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

            return Some(InstructionId::new(entry.id(), last));
        }

        if paired {
            return None;
        }

        // An adjacent write can consume a single-use read directly when their references cannot alias.
        // Keep dynamically indexed input loads in shared memory for batched matrix reads.
        let producers = kernel.producers(entry.id()).unwrap();
        let scratch = |reference| {
            producers
                .get(reference)
                .is_some_and(|index| matches!(entry.instructions()[index].operation(), KernelOperation::Scratch(_)))
        };

        let mut uses = None;
        for (index, [read, write]) in entry.instructions().array_windows().enumerate() {
            let KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)) = write.operation() else {
                continue;
            };

            let [value] = read.outputs() else { continue };
            if write.inputs()[1] != *value || self.bulk_stores.contains_key(&InstructionId::new(entry.id(), index + 1))
            {
                continue;
            }

            let destination = write.inputs()[0];
            let output =
                parameter(destination).is_some_and(|output| output.access() == KernelParameterAccess::WriteOnly);
            let direct = match read.operation() {
                KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_)) => {
                    read.inputs().len() == 1
                        && parameter(read.inputs()[0])
                            .is_some_and(|input| input.access() == KernelParameterAccess::ReadOnly)
                        && (output || scratch(destination))
                }
                KernelOperation::TileLoad(_) => output && scratch(read.inputs()[0]),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Broadcast(_))) => {
                    scratch(destination) && array_type(entry, read.inputs()[0]).rank() == 0
                }
                _ => false,
            };

            if direct && uses.get_or_insert_with(|| atom_use_counts(entry))[value.index()] == 1 {
                skip[value.index()] = true;
            }
        }

        None
    }

    /// Checks the physical participants and returns the logical row count of a managed tensor memory product.
    ///
    /// Within a [`DualProducts`] body the projections and updates can have twice as many rows as the reduction.
    /// Outside that body, each block contributes 128 rows.
    fn product_rows(&self, target: &Target, id: InstructionId) -> Result<usize, Error> {
        if let Some(products) = self.entry.dual().filter(|products| products.body() == id.region()) {
            target.validate_tmem()?;
            Ok(products.product_rows(id))
        } else {
            target.validate_tmem_launch(self.launch)?;
            Ok(128 * self.launch.blocks_per_program() as usize)
        }
    }

    /// Finds single elements of read-only parameters that every thread can read into a register.
    ///
    /// No barrier follows a load into a register. All consumers must therefore accept a register instead of a snapshot
    /// in shared memory, and the load itself cannot depend on a shared slot.
    ///
    ///   - **Parameter Reads:** The entry region reads a whole parameter with one element. Consumers of a scalar can be
    ///     array operations, dimensions without a runtime assertion and the initial counter of a copy pipeline. The
    ///     read of a one-element window must be reshaped to a scalar first. All other consumers (e.g., a store, another
    ///     carry of a loop or the index of a view) may need a snapshot.
    ///   - **Tile Loads:** The load selects a single element, and all consumers reshape it to a scalar. Its view cannot
    ///     have dynamic indices and its padding must be a literal, because those scalars can be in shared slots (e.g.,
    ///     of loop carries) that must not change before all threads have read them. Tiles that a copy pipeline
    ///     prefetches stay in their shared slots.
    ///   - **Pipeline Indices:** The index that a pipeline reads in its own iteration always qualifies.
    fn plan_scalar_loads<Extension: KernelExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    ) {
        let pipeline = self.pipelines.get(&region.id());
        if let Some(entry) = pipeline.and_then(Pipeline::table_entry) {
            self.scalar_loads.insert(ValueId::new(region.id(), entry));
        }

        let prefetched = pipeline.map_or(&[][..], Pipeline::loads);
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
                            KernelOperation::Portable(ArrayIrOperation::Array(_)) => {
                                array_type(region, output).rank() == 0 || scalar(row)
                            }
                            _ => false,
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
    fn plan_instruction<Extension: GpuExtension>(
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
                    if !target.has_tmem() || !bounded_e4m3(region, instruction.inputs()[0]) {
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
                let mut storage = scratch.referent().clone();
                if self.partitioned_copies {
                    let mut dimensions = shape(&storage)?;
                    dimensions[0] /= 2;
                    storage = ArrayType::new_static(storage.data_type(), dimensions);
                }
                self.storage.push((ValueId::new(id.region(), instruction.outputs()[0]), storage));
            }
            KernelOperation::Extension(extension) => match extension.operation() {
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
                GpuOperation::Atomic(_) | GpuOperation::Tmem(_) => {}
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
            KernelOperation::Portable(_)
            | KernelOperation::Call(_)
            | KernelOperation::TileLoad(_)
            | KernelOperation::TileStore(_)
            | KernelOperation::AsyncCopy(_)
            | KernelOperation::Wait(_)
            | KernelOperation::MaskedLoad(_)
            | KernelOperation::MaskedStore(_)
            | KernelOperation::MaskedSwap(_)
            | KernelOperation::MaskedAtomicAddUpdate(_)
            | KernelOperation::WindowMask(_)
            | KernelOperation::Composite(_)
            | KernelOperation::CompositeTranspose(_) => {}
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
        starts: &[Option<Start>],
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
        Self::layout(buffers, maximum, regions, pins, &[])
    }

    /// Applies the same placement to the physical owners. Reused buffers keep their own typed views of the owner's
    /// bytes, so a smaller array can reuse a larger allocation of another element type.
    fn layout(
        buffers: Vec<(ArrayType, usize)>,
        maximum: usize,
        regions: &[RegionStorage],
        pins: &[(usize, usize)],
        slots: &[Option<usize>],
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
            if pinned[index] || slots.get(index).is_some_and(Option::is_some) {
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

        for (index, &slot) in slots.iter().enumerate() {
            if let Some(owner) = slot {
                offsets[index] = offsets[owner];
            }
        }

        Ok(Self { buffers, offsets, regions: owners, slots: slots.to_vec(), alignment, bytes: required.max(bytes) })
    }

    /// Returns the base alignment and size in bytes. `allocate` receives the first available offset and the buffer
    /// index and returns the first available offset for the next buffer.
    fn place(
        buffers: &[(ArrayType, usize)],
        maximum: usize,
        regions: &[RegionStorage],
        mut allocate: impl FnMut(usize, usize) -> Result<usize, Error>,
    ) -> Result<(usize, usize), Error> {
        const ALIGNMENTS: [usize; 4] = [MATRIX_ALIGNMENT, 256, 128, 16];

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
pub(super) fn overlaps_tensor_memory<Extension: GpuExtension>(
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
fn validate_instruction<Extension: GpuExtension>(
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
            let native = extension.operation();

            // The pinned LLVM intrinsics spell the scale group size as `.block16` or `.block32` for both explicit
            // tensor memory products and products whose storage the compiler assigns.
            if native == GpuOperation::BlockScaledMatmul
                || matches!(native, GpuOperation::Tmem(access) if access.operation().block_scaled())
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
        KernelOperation::Call(_)
        | KernelOperation::Composite(_)
        | KernelOperation::CompositeTranspose(_)
        | KernelOperation::MaskedAtomicAddUpdate(_)
        | KernelOperation::Portable(
            ArrayIrOperation::Zero(_)
            | ArrayIrOperation::One(_)
            | ArrayIrOperation::Iota(_)
            | ArrayIrOperation::ReferenceNew(_)
            | ArrayIrOperation::ParallelAllGather(_)
            | ArrayIrOperation::ParallelSumScatter(_)
            | ArrayIrOperation::ParallelAllToAll(_)
            | ArrayIrOperation::ParallelRaggedAllToAll(_)
            | ArrayIrOperation::Reshape(_)
            | ArrayIrOperation::Broadcast(_)
            | ArrayIrOperation::Pad(_)
            | ArrayIrOperation::Concatenate(_)
            | ArrayIrOperation::DynamicSlice(_)
            | ArrayIrOperation::ShardMap(_)
            | ArrayIrOperation::Scan(_)
            | ArrayIrOperation::Rematerialize(_)
            | ArrayIrOperation::Composite(_)
            | ArrayIrOperation::CompositeTranspose(_)
            | ArrayIrOperation::LiftedComposite(_)
            | ArrayIrOperation::LiftedCompositeTranspose(_)
            | ArrayIrOperation::LinearCall(_)
            | ArrayIrOperation::Call(_)
            | ArrayIrOperation::RngBitGenerator(_)
            | ArrayIrOperation::CustomCall(_),
        ) => {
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

/// Returns whether an instruction of `region` at a position in `range` records a trace event, either itself or in a
/// nested region. Memory work must not move past such an instruction, because its time would then belong to another
/// interval of the trace.
pub(super) fn records_trace_event<Extension: GpuExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    range: Range<usize>,
) -> bool {
    let is_trace = |instruction: &Instruction<KernelOperation<Extension>>| {
        matches!(instruction.operation(), KernelOperation::Extension(operation)
            if matches!(operation.operation(), GpuOperation::Trace { .. }))
    };
    region.instructions()[range].iter().any(|instruction| {
        is_trace(instruction)
            || instruction.regions().iter().any(|&nested| {
                let nested = region.with_id(nested).unwrap();
                nested.instructions_in_closure().any(|(_, instruction)| is_trace(instruction))
            })
    })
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
    target.validate_nvfp4(launch, native.name())?;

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
pub(super) fn requires_barrier<Extension: KernelExtension>(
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

/// Finds matrix inputs and results in the entry region that can use a complete global window without a shared copy.
///
/// [`MatrixPlan::direct`] associates the following values with their parameters. Emission then skips the ordinary read
/// or write and gives the parameter's window to the native instruction.
///
///   - An immutable input read by one matrix operation, or carried unchanged through loops that use it only in
///     products. Input packing reads the parameter itself, so no trace event can separate the read from these uses.
///   - A tensor memory load or product result whose sole consumer is a complete write, possibly through the operations
///     below. A private release of the same allocation may follow the load.
///   - Additions and multiplications of that result by itself or a read-only column. [`MatrixPlan::store_operations`]
///     records the operations in evaluation order so each thread needs only the operands of the rows that it stores.
///   - A final conversion to `F16` or `BF16`. The thread that owns each row rounds its values after the arithmetic.
///     An adjacent second write can also widen the rounded values to `F32`.
///
/// Without an explicit warp assignment, a narrowed tensor memory load can also write a complete aligned slice of its
/// window. Other private loads can share a temporary once the store has finished reading the previous result. In a
/// single block, [`plan_joint_products`] can then issue two products together. [`plan_matrix_prefetches`] runs last
/// and moves the inputs of other products to shared slots.
fn plan_matrix_parameters<Extension: GpuExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    launch: Launch,
    schedule: &KernelSchedule,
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
        match tmem_instruction(instruction).map(|access| (access.operation(), access.is_sliced())) {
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
            Some((TmemOperation::Store, _) | (TmemOperation::Copy, false)) => {
                matrix_inputs.insert(instruction.inputs()[0]);
            }
            Some((TmemOperation::CopyScales, false)) if tma && automatic_rows && launch.blocks_per_program() == 2 => {
                let destination = ValueId::new(entry.id(), instruction.inputs()[1]);
                if !plan.scale_copy(destination).partitions_rows() {
                    scales.insert(instruction.inputs()[0], ValueId::new(entry.id(), instruction.outputs()[0]));
                }
            }
            _ => {}
        }
    }

    let complete = |input, access| {
        let index = entry.input_ids().iter().position(|id| *id == input);
        index.is_some_and(|index| is_complete_window(kernel, index, access))
    };

    for (index, instruction) in entry.instructions().iter().enumerate() {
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

        // Packing reads the window at the consumers. A loop that carries the matrix can record an event before its
        // product, so the range includes the last consumer.
        let carried = uses[output.index()] > 0 && loop_inputs[output.index()] == uses[output.index()];
        let last = entry.instructions().iter().rposition(|consumer| consumer.inputs().contains(&output));
        if (carried || uses[output.index()] == 1 && matrix_inputs.contains(&output))
            && last.is_some_and(|last| !records_trace_event(entry, index..last + 1))
            && read.transforms().is_empty()
            && complete(instruction.inputs()[0], KernelParameterAccess::ReadOnly)
        {
            plan.direct.insert(id, instruction.inputs()[0]);
        }
    }

    plan_joint_products(entry, target, launch, schedule, plan);
    if launch.blocks_per_program() == 1 {
        let cells = launch.threads_per_block() == 128
            && launch.blocks_per_cluster() == 1
            && schedule.buffering_depth().is_some_and(|depth| depth.get() == 2)
            && schedule.persistent_workers().is_none()
            && kernel.definition().operation().grid().axes().is_empty();
        plan_matrix_prefetches(kernel, &uses, plan, cells);
    }

    let mut temporaries = HashMap::new();
    for (index, load) in entry.instructions().iter().enumerate() {
        // A sliced load has the same output layout as a whole tile of its result shape. The selector
        // affects only the source address. A release always names the original allocation.
        if !matches!(
            tmem_instruction(load).map(TmemAccess::operation),
            Some(TmemOperation::Load | TmemOperation::LoadReduce { .. })
        ) && !plan.placement.contains(InstructionId::new(entry.id(), index))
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

        // A vector can supply both inputs of an operation. Otherwise the right-hand side must be a read-only
        // column that the thread can read once for its row. In either case no other user can need the input.
        let mut value = load.outputs()[0];
        let float = data_type == DataType::F32;
        let mut operations = Vec::new();

        // A fused column input uses the row within one native product. A tall matrix reuses these
        // row numbers for its second group of rows, but can still convert its output directly.
        let id = InstructionId::new(entry.id(), index);
        while float
            && !plan.placement.requires_packing(id)
            && let [first, tail @ ..] = remaining
        {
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
                    RowArithmetic::Add
                }
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Mul(_))) => RowArithmetic::Multiply,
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
                    // Each store ends with a barrier or directly precedes another store that does. No other
                    // instruction can read the result, even through a deferred conversion, so a later load of the same
                    // type can reuse its shared slot.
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
                plan.store_operations.entry(result).or_default().push(RowOperation::new(kind, column));
            }
        }
    }
}

/// Returns whether native vectors can access the whole window of the parameter at `position` with the given `access`.
pub(super) fn is_complete_window<Extension: KernelExtension>(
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

/// Finds pairs of dependent products that one block can issue together.
///
/// Both products add to the same accumulator, and the program does nothing between them except to wait for the first
/// one and to read the inputs of the second one from their parameters. The first product then only packs its inputs.
/// The second one packs its own, issues both products from one thread and commits once. The hardware runs them in order
/// ([PTX ISA 9.5] §9.7.18.6.4.1).
///
/// ```text
/// Program    issue A ─▶ commit A ─▶ wait A ─▶ read L, R ─▶ issue B ─▶ commit B ─▶ wait B
/// Emission   pack A ───────────────────────────────────▶ pack B, issue A, issue B ─▶ commit B ─▶ wait B
/// ```
///
/// This saves a wait and leaves no gap between the products. A longer chain forms several pairs, which all use the
/// packing buffers and the completion barrier of the first one, and an odd last product uses them as well.
///
/// The launch must have one block of 128 threads per cluster, and the products must have 128 rows and `F16` or `BF16`
/// inputs, because the measurements cover only these. The shared memory limit of `target` must hold the packing buffers
/// of [`JOINT_BLOCKS`] blocks, or of [`READ_AHEAD_JOINT_BLOCKS`] if the program reads the next inputs before it waits.
/// Other allocations are not counted, and the limit is that of one block and not the memory of a processor.
///
/// Products that read ahead can also use the asynchronous copies of [`plan_matrix_prefetches`], which share their
/// buffers along the whole run. They only become joint if [`MatrixPlan::direct`] contains the inputs of every product
/// of the run, because otherwise each part of it would own buffers. A `schedule` with a buffering depth asks for these
/// copies and one with producer warps also reserves warps for them. The first keeps the copies of products that read
/// ahead, and the second turns off all joint products.
///
/// [`MatrixPlan::joint_products`] records the first product of each pair, [`MatrixPlan::transports`] the buffers and
/// [`MatrixPlan::slots`] the barriers.
///
/// [PTX ISA 9.5]: https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-memory-consistency-model-canonical-sync-patterns-pipelined-same-thread
fn plan_joint_products<Extension: GpuExtension>(
    entry: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    target: &Target,
    launch: Launch,
    schedule: &KernelSchedule,
    plan: &mut MatrixPlan,
) {
    if schedule.producer_warps().is_some() || launch.blocks_per_cluster() != 1 || launch.threads_per_block() != 128 {
        return;
    }

    let instructions = entry.instructions();
    let value = |atom| ValueId::new(entry.id(), atom);
    let types = |index: usize| [0, 1].map(|input| array_type(entry, instructions[index].inputs()[input]));
    let is_read = |instruction: &Instruction<_>| {
        matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::ReferenceRead(_)))
    };

    // Only one product can be pending, so a commit or wait between two products belongs to the first one.
    let reads_ahead = |previous: usize, index: usize| {
        let between = &instructions[previous + 1..index];
        let wait = between.iter().position(|between| tmem_operation(between) == Some(TmemOperation::Wait));
        between[..wait.unwrap_or(0)].iter().any(is_read)
    };

    let is_direct = |index: usize| {
        let inputs = &instructions[index].inputs()[..2];
        inputs.iter().all(|&input| plan.direct.contains_key(&value(input)))
    };

    // Each run lists products that read their inputs before the wait of the preceding one.
    let mut runs = Vec::<Vec<usize>>::new();
    for (index, instruction) in instructions.iter().enumerate() {
        if !matches!(tmem_operation(instruction), Some(TmemOperation::Mma { left_in_tmem: false, .. })) {
            continue;
        }

        match runs.last_mut() {
            Some(run) if reads_ahead(run[run.len() - 1], index) => run.push(index),
            _ => runs.push(vec![index]),
        }
    }

    // A requested buffering depth applies to the copies, so no run gives them up.
    runs.retain(|run| schedule.buffering_depth().is_none() && run.iter().all(|&index| is_direct(index)));
    let replaceable = runs.into_iter().flatten().collect::<HashSet<_>>();

    // Each chain lists products that can follow each other in a pair.
    let mut chains = Vec::<Vec<usize>>::new();
    let mut previous = None;
    for (index, instruction) in instructions.iter().enumerate() {
        let Some(TmemOperation::Mma { accumulate: Accumulation::Constant(accumulate), left_in_tmem: false }) =
            tmem_operation(instruction)
        else {
            continue;
        };

        // A block holds the packed inputs of two products with two bytes per element.
        let inputs = types(index);
        let bytes = 2 * 2 * inputs.iter().map(|input| input.element_count().unwrap().unwrap()).sum::<usize>();
        let fits = |blocks: usize| blocks * bytes <= target.shared_memory_capacity();
        let is_eligible = matches!(inputs[0].data_type(), DataType::F16 | DataType::BF16)
            && inputs[0].dimension(0).value() == Some(128)
            && fits(JOINT_BLOCKS)
            && is_direct(index);
        if !is_eligible {
            previous = None;
            continue;
        }

        let follows = accumulate
            && previous.is_some_and(|previous: usize| {
                instructions[previous].inputs()[2] == instruction.inputs()[2]
                    && types(previous) == inputs
                    && (!reads_ahead(previous, index) || fits(READ_AHEAD_JOINT_BLOCKS) && replaceable.contains(&index))
                    && instructions[previous + 1..index].iter().all(|between| {
                        matches!(tmem_operation(between), Some(TmemOperation::Commit | TmemOperation::Wait))
                            || is_read(between)
                    })
            });
        if follows {
            chains.last_mut().unwrap().push(index);
        } else {
            chains.push(vec![index]);
        }

        previous = Some(index);
    }

    // The first two products of a chain own the packing buffers and the first one owns the completion barrier.
    for chain in chains {
        let token = |index: usize| value(instructions[index].outputs()[0]);
        for &[first, _] in chain.as_chunks().0 {
            plan.joint_products.insert(token(first));
        }

        for (position, &index) in chain.iter().enumerate().skip(1) {
            plan.slots.insert(token(index), token(chain[0]));
            if position > 1 {
                let owner = InstructionId::new(entry.id(), chain[position % 2]);
                plan.transports.insert(InstructionId::new(entry.id(), index), owner);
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
/// Instructions   issue A ─▶ commit A ─▶ read L ─▶ read R ─▶ wait A ─▶ issue B
/// Tensor Cores   ├────────────────── product A ──────────────────┤    ├─ product B
/// Copy Groups                           ├─────── L and R ────────┤
/// ```
///
/// [`MatrixPlan::prefetches`] records both reads, which emission issues as asynchronous copies. If the inputs of both
/// products have the same types, the second product also reuses the packing buffers of the first through
/// [`MatrixPlan::transports`] and its completion barrier through [`MatrixPlan::slots`]. In a longer chain,
/// `slots` lets the inputs of a product replace the snapshots from two products earlier.
///
/// When `cells` is enabled, a pair at the start of a program can stage the inputs of both products before allocating
/// the accumulator. The allocation publishes the inputs and completion barrier, so the two matrix instructions can
/// share one commit without dropping the requested copy groups.
fn plan_matrix_prefetches<Extension: GpuExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    uses: &[usize],
    plan: &mut MatrixPlan,
    cells: bool,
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

        // Joint products and the odd last product of their chain read their inputs directly.
        let token = ValueId::new(entry.id(), accumulate.outputs()[0]);
        if plan.joint_products.contains(&token) || plan.slots.contains_key(&token) {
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
        let direct = inputs.iter().all(|id| plan.direct.contains_key(id));
        plan.prefetches.extend(inputs);
        plan.direct.retain(|input, _| !inputs.contains(input));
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

        // An adjacent allocation can publish both groups with its own join. Keep the two immutable snapshots of each
        // product in native cells instead of packing them again. Each 128-row left matrix uses one K instruction. A
        // second K instruction would require a different descriptor stride. Limit each 32-thread producer warp to
        // sixteen 16-byte transfers per group, including both matrices.
        if cells
            && direct
            && let [a, b, allocation] = &entry.instructions()[..index]
            && a.outputs() == [issue.inputs()[0]]
            && b.outputs() == [issue.inputs()[1]]
            && matches!(tmem_operation(allocation), Some(TmemOperation::Allocate { .. }))
            && allocation.outputs() == [issue.inputs()[2]]
            && issue.inputs()[..2].iter().all(|&atom| plan.direct.contains_key(&ValueId::new(entry.id(), atom)))
            && !entry.instructions()[index + window.len()..]
                .iter()
                .any(|op| matches!(tmem_operation(op), Some(TmemOperation::Mma { .. })))
            && shape(&array_type(entry, issue.inputs()[0])).is_ok_and(|dims| dims == [128, 16])
            && shape(&array_type(entry, issue.inputs()[1]))
                .is_ok_and(|dims| dims[1].is_multiple_of(8) && dims[1] <= 128)
        {
            let first = [0, 1].map(|i| ValueId::new(entry.id(), issue.inputs()[i]));
            let pair = first.map(|id| (plan.direct.remove(&id).unwrap(), id));
            plan.prefetches.extend(first);
            plan.joint_products.insert(token);
            plan.transports.remove(&next);
            plan.cell_pair = Some(CellPair {
                allocation: ValueId::new(entry.id(), issue.inputs()[2]),
                first_issue: token,
                operands: [pair, [(left.inputs()[0], inputs[0]), (right.inputs()[0], inputs[1])]],
            });
        }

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

/// Earlier sums still span all channels when the final loop partitions its updates. Pack their single-use
/// tiles and conversions directly so a full sum can coexist with the packing buffers.
fn defer_product_inputs<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    deferred: &mut HashSet<ValueId>,
) {
    let counts = atom_use_counts(region);
    let mut inputs = HashSet::new();
    for instruction in region.instructions().iter().rev() {
        match instruction.operation() {
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_))) => {
                inputs.extend(instruction.inputs().iter().copied());
            }
            KernelOperation::TileLoad(_)
            | KernelOperation::Portable(ArrayIrOperation::Array(
                ArrayOperation::ConvertElementType(_) | ArrayOperation::Transpose(_),
            )) => {
                let value = instruction.outputs()[0];
                if inputs.contains(&value) && counts[value.index()] == 1 {
                    deferred.insert(ValueId::new(region.id(), value));
                    inputs.insert(instruction.inputs()[0]);
                }
            }
            _ => {}
        }
    }
}

/// A write can share the next write's barrier when that next instruction cannot read any of the unpublished values.
/// Views inherit the latest producer of their inputs. All slots in this schedule have a single writer and are never
/// reused. Never group across reference effects or control flow.
fn group_array_writes<Extension: GpuExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    storage: &[(ValueId, ArrayType)],
    unjoined: &mut HashSet<InstructionId>,
) {
    let mut writes = vec![false; region.atoms().len()];
    for (id, _) in storage {
        writes[id.atom().index()] = true;
    }

    let mut generation = 1usize;
    let mut produced = vec![0; writes.len()];
    let mut previous = None;
    for (index, instruction) in region.instructions().iter().enumerate() {
        let array = matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::Array(_)));
        let reads = instruction.inputs().iter().any(|input| produced[input.index()] == generation);
        if let [output] = instruction.outputs()
            && !writes[output.index()]
            && (array || !reads && matches!(instruction.operation(), KernelOperation::TileLoad(_)))
            && !matches!(
                instruction.operation(),
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reduce(_)))
            )
        {
            if reads {
                produced[output.index()] = generation;
            }
            continue;
        }

        if !array || reads {
            generation += 1;
            previous = None;
        }

        if array
            && let [output] = instruction.outputs()
            && writes[output.index()]
        {
            if let Some(id) = previous.replace(InstructionId::new(region.id(), index)) {
                unjoined.insert(id);
            }

            produced[output.index()] = generation;
        }
    }
}

/// Computes the number of deferred operations along each value's longest input path. Zero requires storage.
///
/// A deferred value is an expression that its consumer evaluates one element at a time. The following operations can be
/// deferred.
///
///   | Operation                                | Condition                                                |
///   | ---------------------------------------- | -------------------------------------------------------- |
///   | Literal Mask or Fill of a Masked Load    | Any region                                               |
///   | Tile Load                                | Region with read-only accesses and no `tcgen05` product  |
///   | Zero or Iota                             | A loop or a native product with tile stores              |
///   | Rearrangement or Selection               | Read-only accesses or materialized reads                 |
///   | Pointwise Operation                      | Stored reads, a `tcgen05` product or a loop update       |
///   | Multiply or Subtract                     | Same-index arithmetic around a short warp product        |
///   | Scalar or Warp Matrix Product            | Next instruction adds it to an array of the same type    |
///
/// [`literal_fills`] finds the masks and fills that repeat one scalar. A masked load with a literal mask and fill is
/// a read-only access that is always stored. With any other mask or fill, it counts as a write here, so nothing moves
/// past it.
///
/// A final write can evaluate a pointwise expression over materialized loads, even when the source and destination
/// alias. Similarly, a region containing a loop or a native product with tile stores can defer arithmetic if its
/// loads take snapshots before any write. A sum reads each element of its input exactly once, so the thread reducing
/// a row can evaluate its elements directly. Loop inputs and product inputs still need storage.
///
/// If `update` is set, then `region` is the body of a loop. Without a matrix product in the body, the pointwise
/// operations that lead to a result of the body stay in registers. Otherwise, each thread would store an intermediate
/// result, wait for the block and load the element again. An addition that overwrites its loop value in place holds
/// the only use of that value, so no deferred expression can read it later.
///
/// Single use prevents expressions from growing through repeated uses. Broadcasting a stored value or widening it
/// from `BF16` to `F32` can serve several pointwise consumers without repeating the computation that produced the
/// input. Widening at each use also halves the size of the shared array that the consumers read. A value whose
/// expression would exceed eight operations is stored instead.
///
/// A WGMMA product writes its complete result to storage and reads inputs that own storage. Other values of its region
/// are deferred as usual, unless [`Plan::stores_arrays`] is set. Only literal masks and fills are deferred in a region
/// with neither a product, a loop nor a tile or masked load. The caller stores the source of a bulk store even if this
/// function can defer it.
fn deferred_depths<Extension: GpuExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    options: &Options,
    update: bool,
) -> Vec<u8> {
    array_depths(region, options, update, false)
}

/// Returns whether the region contains a portable product or a block-scaled one.
fn has_products<Extension: GpuExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
) -> bool {
    region.instructions().iter().any(|instruction| match instruction.operation() {
        KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
            matches!(operation, ArrayOperation::Dot(_) | ArrayOperation::ScaledDot(_))
        }
        KernelOperation::Extension(extension) => extension.operation() == GpuOperation::BlockScaledMatmul,
        _ => false,
    })
}

fn array_depths<Extension: GpuExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    options: &Options,
    update: bool,
    buffered: bool,
) -> Vec<u8> {
    let mut depth = literal_fills(region);
    let has_dot = has_products(region);
    let loads_window = |instruction: &Instruction<KernelOperation<Extension>>| match instruction.operation() {
        KernelOperation::TileLoad(_) => true,
        KernelOperation::MaskedLoad(_) => instruction.inputs()[1..3].iter().all(|input| depth[input.index()] > 0),
        _ => false,
    };

    // Tensor memory and WGMMA products write their results to storage and read inputs that own storage, even outside a
    // loop.
    let stored_products = has_dot && matches!(options.mma(), Some(Mma::Tmem | Mma::Wgmma));
    let snapshots = region.instructions().iter().any(|instruction| match instruction.operation() {
        KernelOperation::Portable(ArrayIrOperation::While(_)) => true,
        KernelOperation::TileStore(_) => has_dot && options.mma().is_some(),
        _ => false,
    });
    let mut defer_views = snapshots || stored_products || region.instructions().iter().any(loads_window);
    if !defer_views && !has_dot {
        return depth;
    }

    let store = !has_dot
        && region.instructions().last().is_some_and(|instruction| {
            matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(write))
                if write.transforms().is_empty())
        });

    // For short warp products a block barrier can cost more than the arithmetic on the active rows. Leave tile loads
    // deferred. Only consult the recorded consumer when the value has exactly one use.
    let short_warp = has_dot
        && !update
        && options.mma() == Some(Mma::Warp)
        && options.loop_schedule().ordinary_choices().is_none_or(OrdinaryChoices::only_grid)
        && region.instructions().iter().all(|instruction| match instruction.operation() {
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_))) => {
                mma::partial_warp(&array_type(region, instruction.outputs()[0]))
            }
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ScaledDot(_))) => false,
            operation => read_only(operation),
        });
    let tiled = buffered && short_warp && defer_views;
    let mut stored = tiled.then(|| vec![false; depth.len()]);
    let mut warp_consumers = (short_warp && !tiled).then(|| vec![None; depth.len()]);
    let update = update && !has_dot;

    // Count the uses that read each element at most once. The maximum value marks a use that needs a stored array.
    let mut uses = vec![0u8; depth.len()];
    let mut pointwise = vec![false; depth.len()];
    for (index, instruction) in region.instructions().iter().enumerate() {
        let output = match instruction.operation() {
            KernelOperation::Portable(ArrayIrOperation::Array(
                ArrayOperation::Dot(_) | ArrayOperation::ScaledDot(_),
            )) if stored_products || snapshots => {
                // A product can read an element many times. Keep its inputs in storage.
                None
            }
            KernelOperation::Portable(ArrayIrOperation::While(_) | ArrayIrOperation::ReferenceWrite(_))
            | KernelOperation::TileStore(_)
                if snapshots =>
            {
                None
            }
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reduce(reduction)))
                if snapshots && reduction.kind() == ReductionKind::Sum =>
            {
                let input = instruction.inputs()[0].index();
                uses[input] = uses[input].saturating_add(1);
                continue;
            }
            KernelOperation::Extension(extension) => {
                let operation = extension.operation();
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
            KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
                let output = instruction.outputs().first();
                if let Some(output) = output {
                    pointwise[output.index()] = match operation {
                        ArrayOperation::Reduce(_) if tiled => true,
                        ArrayOperation::Reshape(_) | ArrayOperation::Select(_) if tiled => {
                            instruction.inputs().iter().any(|input| pointwise[input.index()])
                        }
                        _ => arrays::is_pointwise(operation),
                    };
                }
                output
            }
            KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_))
                if store && index + 1 == region.instructions().len() =>
            {
                let value = instruction.inputs()[1].index();
                uses[value] = uses[value].saturating_add(1);
                continue;
            }
            KernelOperation::Portable(ArrayIrOperation::Concatenate(_)) if store => None,
            KernelOperation::Portable(
                ArrayIrOperation::Dimension(_)
                | ArrayIrOperation::DimensionFromScalar(_)
                | ArrayIrOperation::DimensionToScalar(_)
                | ArrayIrOperation::Compare(_)
                | ArrayIrOperation::ReferenceRead(_),
            ) => None,
            _ if loads_window(instruction) => None,
            _ => {
                defer_views = false;
                None
            }
        };

        for input in instruction.inputs() {
            if let Some(stored) = &mut stored {
                stored[input.index()] |= output.is_none();
            }

            if let Some(consumers) = &mut warp_consumers {
                consumers[input.index()] = Some(instruction);
            }

            // A broadcast could repeat an expensive pointwise expression for every row or column of its consumer.
            let once = output.is_some_and(|&output| {
                let same = || array_type(region, *input).shape() == array_type(region, output).shape();
                if tiled && pointwise[input.index()] {
                    let reshape = matches!(
                        instruction.operation(),
                        KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Reshape(_)))
                    );
                    pointwise[output.index()] && (same() || reshape)
                } else {
                    !(snapshots || stored_products || store || update && pointwise[input.index()]) || same()
                }
            });

            uses[input.index()] = if once { uses[input.index()].saturating_add(1) } else { u8::MAX };
        }
    }

    for output in region.output_ids() {
        // A branch copies each result once into a fresh destination.
        uses[output.index()] = if tiled { uses[output.index()].saturating_add(1) } else { u8::MAX };
    }

    let mut cheap = tiled.then(|| vec![false; depth.len()]);
    for (index, instruction) in region.instructions().iter().enumerate() {
        let [output] = instruction.outputs() else { continue };
        let count = uses[output.index()];
        let repeated = count > 1
            && count < u8::MAX
            && match instruction.operation() {
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Broadcast(_))) => stored_products,
                KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::ConvertElementType(cast))) => {
                    snapshots
                        && !cast.bitcast()
                        && cast.data_type() == DataType::F32
                        && array_type(region, instruction.inputs()[0]).data_type() == DataType::BF16
                }
                _ => false,
            }
            && depth[instruction.inputs()[0].index()] == 0;

        // Only inexpensive views or index expressions can have multiple consumers. Stop after four steps or at any
        // dependency on a deferred load or arithmetic expression.
        if let (Some(cheap), Some(stored)) = (&mut cheap, &stored)
            && let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = instruction.operation()
        {
            cheap[output.index()] = match operation {
                ArrayOperation::Zero(_)
                | ArrayOperation::One(_)
                | ArrayOperation::Iota(_)
                | ArrayOperation::IotaLike(_)
                | ArrayOperation::Reshape(_)
                | ArrayOperation::Transpose(_)
                | ArrayOperation::Broadcast(_)
                | ArrayOperation::BroadcastLike(_)
                | ArrayOperation::Slice(_)
                | ArrayOperation::Compare(_)
                | ArrayOperation::And(_)
                | ArrayOperation::Or(_)
                | ArrayOperation::Not(_) => true,
                ArrayOperation::Add(_) | ArrayOperation::Sub(_) | ArrayOperation::Mul(_) => {
                    array_type(region, *output).data_type().is_integer()
                }
                _ => false,
            } && !stored[output.index()]
                && instruction
                    .inputs()
                    .iter()
                    .all(|input| depth[input.index()] == 0 || cheap[input.index()] && depth[input.index()] < 4);

            if cheap[output.index()] {
                depth[output.index()] = deferred_depth(instruction.inputs(), &depth);
                continue;
            }
        }

        if count != 1 && !repeated {
            continue;
        }

        match instruction.operation() {
            KernelOperation::TileLoad(_) if defer_views && !snapshots && !stored_products && !store => {}
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Zero(_) | ArrayOperation::Iota(_)))
                if defer_views && snapshots => {}
            KernelOperation::Portable(ArrayIrOperation::Array(
                ArrayOperation::Reshape(_)
                | ArrayOperation::Transpose(_)
                | ArrayOperation::Broadcast(_)
                | ArrayOperation::BroadcastLike(_)
                | ArrayOperation::Slice(_)
                | ArrayOperation::Select(_),
            )) if defer_views => {}
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Concatenate(_)))
                if defer_views && !store =>
            {
                // The concatenation can own the shared destination of an indexed row gather.
            }
            KernelOperation::Portable(ArrayIrOperation::Array(operation))
                if tiled && (pointwise[output.index()] || arrays::is_pointwise(operation))
                    || defer_views
                        && (snapshots || stored_products || store || update)
                        && arrays::is_pointwise(operation) => {}
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Mul(_) | ArrayOperation::Sub(_))) => {
                let Some(consumer) = warp_consumers.as_ref().and_then(|consumers| consumers[output.index()]) else {
                    continue;
                };

                // Stop at a materialized operation. Deferring a selection could repeat its inputs in a later product.
                let KernelOperation::Portable(ArrayIrOperation::Array(operation)) = consumer.operation() else {
                    continue;
                };
                let result = consumer.outputs()[0];
                match operation {
                    ArrayOperation::Add(_) | ArrayOperation::Exp(_) => {}
                    ArrayOperation::Select(_) if !defer_views || uses[result.index()] != 1 => {}
                    _ => continue,
                }

                let array = array_type(region, result);
                if array.data_type() != DataType::F32
                    || !mma::partial_warp(&array)
                    || region.atoms()[output.index()].r#type() != region.atoms()[result.index()].r#type()
                {
                    continue;
                }
            }
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Dot(_))) if !stored_products => {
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

                // A warp emits its deferred product when the addition writes the result.
                uses[next.outputs()[0].index()] = u8::MAX;
            }
            _ => continue,
        }

        depth[output.index()] = deferred_depth(instruction.inputs(), &depth);
    }

    depth
}

/// Returns a depth of one for the mask and the fill of a masked load if they repeat a literal scalar and have no other
/// use. Every other atom has a depth of zero.
///
/// The load evaluates these values in registers, as a tile load does with its padding. They depend on no reference,
/// so writes and products in the same region cannot change them.
fn literal_fills<Extension: KernelExtension>(
    region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
) -> Vec<u8> {
    let uses = atom_use_counts(region);
    let mut depths = vec![0; region.atoms().len()];
    let mut literals = region
        .atoms()
        .iter()
        .map(|atom| matches!(atom.as_constant(), Some(ArrayIrValue::Array(value)) if value.r#type().rank() == 0))
        .collect::<Vec<_>>();

    for instruction in region.instructions() {
        let inputs = instruction.inputs();
        let literal = match instruction.operation() {
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Zero(_))) => true,
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(constant))) => {
                constant.value().r#type().rank() == 0
            }
            KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Broadcast(_))) => {
                literals[inputs[0].index()]
            }
            KernelOperation::MaskedLoad(_) => {
                for input in &inputs[1..3] {
                    depths[input.index()] = u8::from(literals[input.index()] && uses[input.index()] == 1);
                }
                continue;
            }
            _ => continue,
        };
        literals[instruction.outputs()[0].index()] = literal;
    }

    depths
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

/// Dimensions that [`Self::new`] infers for a kernel without a product schedule.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct OrdinaryLaunch {
    /// Launch to plan first.
    launch: Launch,

    /// Number of managed products outside the entry region. The planner skips product schedules that need more products
    /// than the kernel contains. Each schedule checks the loop itself.
    products: usize,

    /// Launch to try if a placement or capacity check rejects [`Self::launch`], or `None` if no other launch can help.
    alternative: Option<Launch>,
}

impl OrdinaryLaunch {
    /// Infers the ordinary launch and counts managed products outside the entry region.
    ///
    /// Portable warp products can use one warp per output fragment. Pointwise kernels can spread a window over up to
    /// four warps. WGMMA and tensor memory use four. Only 256-row matrices require a second block. Scale allocations
    /// alone cannot establish this requirement because right scales have one row per output column. When the first
    /// launch can fail a placement or capacity check, the result suggests an alternative. The ordinary planner checks
    /// the compatibility of every allocation and instruction for both launches.
    pub(crate) fn new<Extension: GpuExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        options: &Options,
    ) -> Result<Self, Error> {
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
                    let operation = extension.operation();
                    match operation {
                        GpuOperation::Tmem(access) => {
                            if let TmemOperation::Allocate { rows: 128, columns, .. } = access.operation() {
                                can_split |= columns.is_multiple_of(32);
                            } else if let TmemOperation::Allocate { rows: 256, .. }
                            | TmemOperation::AllocateInput { rows: 256, .. }
                            | TmemOperation::AllocateSparseMetadata { rows: 256, .. } = access.operation()
                            {
                                blocks = 2;
                            }
                            false
                        }
                        GpuOperation::Wgmma { .. } => false,
                        GpuOperation::BlockScaledMatmul => {
                            let region = body.region_ref(id.region())?;
                            let left = region.atoms()[instruction.inputs()[0].index()].r#type();
                            if left.as_array_type()?.dimension(0).value() == Some(256) {
                                blocks = 2;
                            }
                            managed
                        }
                        GpuOperation::Quantization(_)
                        | GpuOperation::Atomic(_)
                        | GpuOperation::Trace { .. }
                        | GpuOperation::Native(_)
                        | GpuOperation::Swizzle { .. }
                        | GpuOperation::WarpMma
                        | GpuOperation::Nvfp4 { .. }
                        | GpuOperation::Nvfp4Sparse { .. }
                        | GpuOperation::Exchange(_) => continue,
                    }
                }
                KernelOperation::Portable(_)
                | KernelOperation::Call(_)
                | KernelOperation::Scratch(_)
                | KernelOperation::TileStore(_)
                | KernelOperation::AsyncCopy(_)
                | KernelOperation::Wait(_)
                | KernelOperation::MaskedLoad(_)
                | KernelOperation::MaskedStore(_)
                | KernelOperation::MaskedSwap(_)
                | KernelOperation::MaskedAtomicAddUpdate(_)
                | KernelOperation::WindowMask(_)
                | KernelOperation::Composite(_)
                | KernelOperation::CompositeTranspose(_) => continue,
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
            // The largest product determines how many warps can work independently. Limit the block to 16 warps to
            // leave room for 128 registers per thread on devices with 65,536 registers per multiprocessor.
            if fragments > 1 {
                return Ok(Self {
                    launch: Launch::new(32 * fragments.min(16) as u32)?,
                    products,
                    alternative: Some(Launch::new(32)?),
                });
            }

            // Assign one thread per element of the largest write up to a warpgroup, including writes to scratch
            // allocations. Use the per-program window, since a larger grid creates more independent blocks.
            let mut elements = 0;
            let mut compute = false;
            for instruction in entry.instructions() {
                match instruction.operation() {
                    KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(_)) => {
                        let output = array_type(entry, instruction.inputs()[1]);
                        elements = elements.max(output.element_count()?.unwrap_or_default());
                    }
                    KernelOperation::Portable(ArrayIrOperation::Array(operation))
                        if arrays::is_pointwise(operation) =>
                    {
                        compute = true;
                    }
                    KernelOperation::TileLoad(_) => compute = true,
                    KernelOperation::Portable(
                        ArrayIrOperation::Dimension(_)
                        | ArrayIrOperation::Concatenate(_)
                        | ArrayIrOperation::Array(ArrayOperation::Concatenate(_)),
                    ) if loads_rows_or_pixels && options.tma() => {
                        // Image and gather coordinates can involve several bounds. The final concatenation of the rows
                        // still leaves each thread free to process one element of the destination.
                    }
                    KernelOperation::Extension(operation)
                        if matches!(operation.operation(), GpuOperation::Trace { .. }) => {}
                    KernelOperation::Scratch(_)
                    | KernelOperation::Portable(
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
        Ok(Self { launch, products, alternative })
    }

    /// Returns the launch to plan first.
    pub(crate) fn launch(&self) -> Launch {
        self.launch
    }
}

#[cfg(test)]
mod tests {
    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, And, ArraySliceAxis, AssertOperation, Broadcast, BroadcastOperation, CastOperation, Compare,
        CompareOperation, ComparisonDirection, ConditionOperation, ConstantOperation, Context, ConvertElementType,
        Dimension, DimensionBounds, DimensionFromScalarOperation, DimensionToScalarOperation, DimensionType,
        DimensionValue, DimensionVariable, DotOperation, EffectClasses, Exp, ExpOperation, FillLikeOperation,
        GuardOperation, Layout, LogicalMesh, MAX_DIMENSION_EXTENT, MeshAxis, MeshAxisType, Mul, MulOperation,
        NestedTracingContext, Nvfp4GlobalScaling, Nvfp4ScaleSelection, Placeholder, ProgramBuilder, ProgramError,
        Reduce, ReduceOperation, ReferenceAtomicAddUpdate, ReferenceRead, ReferenceType, ReferenceView, ReferenceWrite,
        ReferenceWriteOperation, Reshape, ReshapeOperation, SelectOperation, Shape, Sharding, TiledLayout,
        ZeroOperation, bf16, f16,
    };
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        BlockMappingError, Grid, GridAxis, GridExecution, KernelCallOperation, KernelCompiler,
        KernelCompilerConfiguration, KernelCompilerReport, KernelContextExtension, KernelDefinition, KernelParameter,
        KernelSetting, MappingExpression, MaskedLoadOperation, ParameterWindow, TILE_LOAD_OPERATION_NAME,
        TILE_STORE_OPERATION_NAME, TileLoadOperation, TileStoreOperation,
    };
    use ryft_macros::kernel;
    use ryft_mlir::{Context as MlirContext, Operation as MlirOperation};

    use crate::kernels::gpu::authoring::{ExplicitKernel, nvfp4_matmul, tmem_matmul, trace_event};
    use crate::kernels::gpu::lowering::pipeline::MATRIX_ALIGNMENT;
    use crate::kernels::gpu::lowering::products::tests::runtime_product;
    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, dimension_loop, rejection, render_module, scalar_extent_definition, tile_load_definition,
        tma_definition, tmem_definition,
    };
    use crate::kernels::gpu::operations::AtomicOperation;
    use crate::kernels::gpu::operations::GpuOperation::Tmem;
    use crate::kernels::gpu::quantization::nvfp4_quantize;
    use crate::kernels::gpu::scheduling::{LoopWork, Schedule};
    use crate::kernels::gpu::tests::{
        copy_definition, operations, product_loops, share_loops, trace_events, warp_mma_definition,
        wgmma_accumulate_definition,
    };
    use crate::kernels::gpu::tmem::TmemSlice;
    use crate::kernels::gpu::{Compiler, DEFAULT_SHARED_MEMORY_BYTES};

    use super::*;

    /// Rejection for an in-bounds tile load whose window cannot be proven valid.
    const IN_BOUNDS_REASON: &str =
        "in-bounds tile loads require start bounds that prove the window lies inside the source view";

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
        let array = |rows| ArrayType::new_static(DataType::F32, [rows, 1024]);
        let definition = |access, exponential, rows| -> KernelDefinition {
            let parameters = vec![
                KernelParameter::whole_array(array(rows), access).unwrap(),
                KernelParameter::whole_array(array(rows), KernelParameterAccess::WriteOnly).unwrap(),
            ];
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            KernelDefinition::trace(call, |(references, _)| {
                let x = references[0].read()?;
                if access == KernelParameterAccess::ReadWrite {
                    references[0].write(&x.exp()?)?;
                }
                let x = if exponential { x.exp()? } else { x };
                references[1].write(&x.mul(&x)?.add(&x)?)
            })
            .unwrap()
        };
        let target = Target::new(9, 0).unwrap().with_maximum_shared_memory_bytes(64 * 1024).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new();
        let plan = |definition: &KernelDefinition| {
            let kernel = definition.verify().unwrap();
            let context = MlirContext::new();
            assert_serializes(&Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap());
            Plan::new(&kernel, &target, &options, &schedule).unwrap()
        };
        let output = |definition: &KernelDefinition, index: usize| {
            let entry = definition.body().entry_region_ref();
            ValueId::new(entry.id(), entry.instructions()[index].outputs()[0])
        };

        // Each thread evaluates the whole polynomial in registers.
        let polynomial = definition(KernelParameterAccess::ReadOnly, false, 1);
        assert_eq!(plan(&polynomial).shared_memory.bytes, 0);

        // Only the repeated exponential needs storage. The multiply and add each run once per element.
        let exponential = definition(KernelParameterAccess::ReadOnly, true, 1);
        assert_eq!(plan(&exponential).storage, [(output(&exponential, 1), array(1))]);

        // The polynomial must see the original elements even after the in-place update.
        let updated = definition(KernelParameterAccess::ReadWrite, false, 1);
        let original = output(&updated, 0);
        assert!(plan(&updated).storage.iter().any(|(value, _)| *value == original));

        // Batching prepends a unit axis. The bulk store needs only the final sum in shared memory.
        let batched =
            definition(KernelParameterAccess::ReadOnly, false, 16).batched(2, &[Some(0), Some(0)], 2).unwrap();
        let entry = batched.body().entry_region_ref();
        let result = ValueId::new(entry.id(), entry.instructions().last().unwrap().inputs()[1]);
        let bulk = plan(&batched);
        assert_eq!(bulk.bulk_stores.len(), 1);
        assert_eq!(bulk.storage, [(result, array(16))]);

        // If the final sum does not fit, the same threads can write it directly from registers.
        let kernel = batched.verify().unwrap();
        let limited = schedule.with_maximum_scratch_bytes(32 * 1024);
        let registers = Plan::new(&kernel, &target, &options, &limited).unwrap();
        assert!(registers.bulk_stores.is_empty());
        assert_eq!(registers.shared_memory.bytes, 0);

        // The tuner must distinguish the two stores even though the scratch limit is only a constraint.
        let key = |schedule| {
            let report = Compiler.report(&kernel, &target, &options, schedule);
            Compiler.code_generation_key(&target, &options, &report).unwrap()
        };
        assert_ne!(key(&schedule), key(&limited));
    }

    #[test]
    fn test_plan_new_scratch_window_copies() {
        let tile = ArrayType::new_static(DataType::F32, [128]);
        let parameters = [KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly]
            .map(|access| KernelParameter::whole_array(tile.clone(), access).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let scratch = context.scratch::<f32>([256], 16)?;
            let half = |start| ReferenceView::new(scratch.clone())?.slice(&[ArraySliceAxis::new(start, 128, 1)]);
            half(0)?.write(&references[0].read()?)?;
            half(128)?.write(&context.full::<f32>([128], -1.0)?)?;
            let start = context.scalar::<i64>(192)?;
            references[1].write(&context.tile_load(&scratch, [128], &[start], Some(0f32))?)
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new();
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();

        // The two writes initialize scratch directly. The masked read needs no snapshot of its own.
        let stored = plan.storage.iter().map(|(_, array)| array).collect::<Vec<_>>();
        assert_eq!(stored, [&ArrayType::new_static(DataType::F32, [256])]);
        let context = MlirContext::new();
        assert_serializes(&Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap());
    }

    #[test]
    fn test_plan_new_bulk_store_after_tile_load() {
        let array = ArrayType::new_static(DataType::F32, [16, 1024]);
        let parameters = [KernelParameterAccess::ReadOnly, KernelParameterAccess::WriteOnly]
            .map(|access| KernelParameter::whole_array(array.clone(), access).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let zero = context.scalar::<i64>(0)?;
            let x = context.tile_load(&references[0], [16, 1024], &[zero.clone(), zero], Some(0f32))?;
            references[1].write(&x.mul(&x)?.add(&x)?)
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let entry = definition.body().entry_region_ref();
        let sum = ValueId::new(entry.id(), entry.instructions().last().unwrap().inputs()[1]);
        let load = entry
            .instructions()
            .iter()
            .find(|instruction| matches!(instruction.operation(), KernelOperation::TileLoad(_)))
            .map(|instruction| ValueId::new(entry.id(), instruction.outputs()[0]))
            .unwrap();
        let target = Target::new(9, 0).unwrap().with_maximum_shared_memory_bytes(192 * 1024).unwrap();
        let options = Options::default();

        // The product stays in registers, but one thread stores the complete sum from shared memory.
        let schedule = KernelSchedule::new();
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.bulk_stores.len(), 1);
        assert_eq!(plan.storage, [(load, array.clone()), (sum, array.clone())]);
        let context = MlirContext::new();
        assert_serializes(&Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap());

        // Without room for the sum next to the tile, every thread stores its own elements from registers.
        let limited = schedule.with_maximum_scratch_bytes(100 * 1024);
        let plan = Plan::new(&kernel, &target, &options, &limited).unwrap();
        assert!(plan.bulk_stores.is_empty());
        assert_eq!(plan.storage, [(load, array)]);
        assert_serializes(&Compiler.module(&context, &kernel, &target, &options, &limited).unwrap());
    }

    #[test]
    fn test_plan_new_masked_loads() {
        #[kernel(crate = "ryft_kernels", grid(i = x.shape()[0].div_ceil(64)))]
        fn masked(
            #[input(data_type = F32, rank = 1, block = [64], index = [i], boundary = masked)] x: &Array,
            #[input(data_type = F32, rank = 1, block = [64], index = [i], boundary = masked)] w: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]], block = [64], index = [i], boundary = masked)]
            y: &mut Array,
        ) {
            y.store(x.load_or(0.0) * w.load_or(0.0) * 2.0);
        }

        #[kernel(crate = "ryft_kernels")]
        fn tiled(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 1)] w: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]], tile = [64], boundary = masked)] y: &mut Array,
        ) {
            let [i] = y.tile_index();
            let x_tiles = x.tiles([64]).pad(0.0);
            let w_tiles = w.tiles([64]).pad(0.0);
            y.store(x_tiles.load([i]) * w_tiles.load([i]) * 2.0);
        }

        // The last window is partial. Masked loads of windows need the same storage and barriers as tile loads.
        let array = ArrayType::new_static(DataType::F32, [100]);
        let target = Target::new(9, 0).unwrap();
        let context = MlirContext::new();
        let (options, schedule) = (Options::default(), KernelSchedule::new());
        for definition in [masked::definition(&array, &array).unwrap(), tiled::definition(&array, &array).unwrap()] {
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            let storage = plan.storage.iter().map(|(_, array)| array.clone()).collect::<Vec<_>>();
            assert_eq!(storage, vec![ArrayType::new_static(DataType::F32, [64]); 2]);

            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let barriers = operations(&module).into_iter().filter(|row| row.name().as_str() == Ok("gpu.barrier"));
            assert_eq!(barriers.count(), 3);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_plan_new_copy_stages_trip_count() {
        // The schedule sizes the ring by the iteration bound, but the limit of the loop admits only two iterations.
        let parameters = [ArrayType::new_static(DataType::F32, [2, 4]), ArrayType::scalar(DataType::U32)]
            .map(|array| KernelParameter::whole_array(array, KernelParameterAccess::ReadOnly).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let state = vec![references[0].clone(), references[1].read()?, context.scalar::<u32>(2)?];
            context.while_loop(
                5,
                None,
                state,
                |_, state| state[1].less_than(&state[2]),
                |body, mut state| {
                    let indices = [state[1].clone(), body.scalar::<u32>(0)?];
                    body.tile_load(&state[0], [1, 4], &indices, Some(0f32))?;
                    state[1] = state[1].add(&body.scalar::<u32>(1)?)?;
                    Ok(state)
                },
            )?;
            Ok(())
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let load = work.entry().only_loop().unwrap().body().load(0).unwrap();
        let plan = |stages| {
            let choice = Schedule::ordinary(&work).with_copies(|copies| copies.stage(&load, stages, None)).unwrap();
            let options = Options::default().with_loop_schedule(LoopSchedule::Explicit(choice));
            Plan::new(&kernel, &Target::new(9, 0).unwrap(), &options, &KernelSchedule::new()).map_err(Error::into_cause)
        };
        assert_eq!(plan(2).unwrap().pipelines.values().next().unwrap().stages(), 2);
        assert!(matches!(
            plan(3),
            Err(Error::Invalid { message })
                if message == "the requested ring of 3 stages exceeds the proven trip count",
        ));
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
                assert!(!plan.partitioned_copies);

                if !overwrite {
                    assert_eq!(plan.storage.iter().filter(|(_, array)| *array == tile).count(), 2);

                    // The store publishes both halves, so the program needs no additional join at exit.
                    let context = MlirContext::new();
                    let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();
                    let waits =
                        operations(&module).into_iter().filter(|op| op.name().as_str() == Ok("nvvm.cluster.wait"));
                    assert_eq!(waits.count(), 2);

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
    fn test_plan_new_explicit_deferred_launch() {
        let definition = tmem_definition(Grid::new(vec![GridAxis::parallel(2)]).unwrap(), &[32]);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let launch = Launch::new(256).unwrap();
        let options = Options::default().with_launch(launch);
        let reason = |kernel: &VerifiedKernel<'_, GpuOperation>, options: &Options| {
            let result = Plan::new(kernel, &target, options, &KernelSchedule::new());
            match result.map_err(Error::into_cause) {
                Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason }) => reason,
                Err(error) => panic!("unexpected error {error}"),
                Ok(_) => panic!("expected an unsupported launch"),
            }
        };
        assert_eq!(
            reason(&kernel, &options),
            "a second warpgroup requires a product ring and a streamed store on a repeated grid",
        );

        // A deferred store rules out any other choice, so the launch itself is the problem.
        let schedule = Schedule::ordinary(&LoopWork::new(&kernel).unwrap());
        // SAFETY: Planning never launches the kernel.
        let limited = unsafe { schedule.with_register_limits([192, 64]) }.unwrap();
        let options = options.with_loop_schedule(LoopSchedule::Explicit(limited));
        assert_eq!(reason(&kernel, &options), "`tcgen05` requires 128 or 192 threads per block");

        // An explicit kernel pins its launch without any option.
        let matrix = ArrayType::new_static(DataType::F32, [128, 32]);
        let parameter = KernelParameter::whole_array(matrix, KernelParameterAccess::ReadOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
        let (definition, choice) = ExplicitKernel::trace(call, launch, |kernel, references, _| {
            let context = references[0].context();
            let input = references[0].read()?;
            let square = kernel.warps(0..1, || input.mul(&input))?;
            let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
            let allocation = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?.remove(0);
            context.bind(Extension(Tmem(TmemOperation::Store.into())), vec![], &[square, allocation.clone()])?;
            context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &[allocation])?;
            Ok(())
        })
        .unwrap();
        let options = Options::default().with_loop_schedule(choice);
        assert_eq!(reason(&definition.verify().unwrap(), &options), "`tcgen05` requires 128 or 192 threads per block");
    }

    #[test]
    fn test_plan_new_pinned_automatic_launch() {
        // Pinning the launch that `Auto` reports must not change the kernel. The grid of 256 programs is the smallest
        // for which `Auto` claims programs dynamically.
        let options = Options::default().with_tma(true);
        let schedule = KernelSchedule::new();
        for (blocks, columns, minor, launch, stream) in [
            (1, 128, 3, Launch::new(256).unwrap(), false),
            (1, 128, 0, Launch::new(192).unwrap(), true),
            (2, 256, 3, Launch::new(256).unwrap().with_blocks_per_cluster(2).unwrap(), false),
            (2, 256, 0, Launch::new(192).unwrap().with_blocks_per_cluster(2).unwrap(), true),
        ] {
            let definition = runtime_product([128 * blocks, columns, 64], 5, [8, 32], false);
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, minor).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
            let automatic = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            assert_eq!(automatic.launch, launch);
            assert_eq!(automatic.stream.is_some(), stream);
            assert_eq!(automatic.deferred_store.is_some(), !stream);
            assert_eq!(automatic.grid_claim.is_some(), !stream);
            assert!(automatic.repeats_programs(&schedule));

            let pinned_options = options.clone().with_launch(automatic.launch);
            let pinned = Plan::new(&kernel, &target, &pinned_options, &schedule).unwrap();
            assert_eq!(pinned.launch, launch);
            assert_eq!(pinned.stream.is_some(), stream);
            assert_eq!(pinned.deferred_store, automatic.deferred_store);
            assert_eq!(pinned.grid_claim, automatic.grid_claim);
            assert_eq!(pinned.choices.dynamic_grid(), automatic.choices.dynamic_grid());
            assert_eq!(pinned.pipeline_stages(), automatic.pipeline_stages());
            assert_eq!(pinned.shared_memory.bytes, automatic.shared_memory.bytes);

            let key = |options: &Options| {
                let report = Compiler.report(&kernel, &target, options, &schedule);
                Compiler.code_generation_key(&target, options, &report).unwrap()
            };
            assert_eq!(key(&pinned_options), key(&options));
        }
    }

    #[test]
    fn test_ordinary_launch_new() {
        let warp = Launch::new(32).unwrap();
        let warpgroup = Launch::new(128).unwrap();
        let target = Target::new(9, 0).unwrap().with_maximum_shared_memory_bytes(96 * 1024).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new();

        for (definition, expected) in [
            (warp_mma_definition([DataType::BF16; 2]), warp),
            (wgmma_accumulate_definition(64, [DataType::BF16; 2]), warpgroup),
        ] {
            let kernel = definition.verify().unwrap();
            assert_eq!(Plan::new(&kernel, &target, &options, &schedule).unwrap().launch, expected);
        }

        // Pointwise work scales with the size of the window, independently of the number of programs. An input that the
        // kernel stages in shared memory first does not change this.
        for (width, threads, staged) in
            [(1, 32, false), (33, 64, false), (33, 64, true), (128, 128, false), (512, 128, false)]
        {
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
                let context = references[0].context();
                let mut value = references[0].read()?;
                if staged {
                    let scratch = context.scratch::<f32>([width], 16)?;
                    scratch.write(&value)?;
                    value = scratch.read()?;
                }

                references[1].write(&value.add(&context.full([width], 1.0f32)?)?)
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
        assert_eq!(
            OrdinaryLaunch::new(&kernel, &options).unwrap(),
            OrdinaryLaunch { launch: warp, products: 0, alternative: None }
        );
        let ordinary = options.with_mma(Mma::Tmem).with_loop_schedule(LoopSchedule::Ordinary);
        assert_eq!(
            OrdinaryLaunch::new(&kernel, &ordinary).unwrap(),
            OrdinaryLaunch { launch: warpgroup, products: 2, alternative: None }
        );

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
        assert_eq!(OrdinaryLaunch::new(&kernel, &options).unwrap().launch, wide);
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.launch, Launch::new(32).unwrap());

        // The report quotes the complete error of the launch that the compiler tried first.
        let pinned = options.with_launch(wide);
        let error = Plan::new(&kernel, &target, &pinned, &schedule).err().unwrap();
        assert_eq!(plan.rejected_schedule, Some(format!("64 threads: {error}")));
        assert!(matches!(
            error.into_cause(),
            Error::Unsupported { operation: "mosaic_gpu.nvfp4", reason }
                if reason == "native block scaled warp MMA requires exactly 32 threads per block",
        ));
    }

    #[test]
    fn test_plan_validate_shared_tiles() {
        // Every program loads three tiles from each source. The window of a source starts at a multiple of its extents
        // along the grid axis that `axis` selects, so the last axis gives each program its own tiles. The loop can
        // start at a runtime value, end at one or compare its counter with both a constant and a runtime limit.
        let definition =
            |extent: usize, sources: usize, axis: usize, tile: [usize; 2], columns: usize, bounds: &str| {
                let window = ParameterWindow::BlockIndices {
                    block_shape: vec![tile[0], columns],
                    boundary: BoundaryPolicy::InBounds,
                    indices: vec![MappingExpression::GridCoordinate(axis), MappingExpression::Constant(0)],
                };
                let source = ArrayType::new_static(DataType::F32, [[2, extent][axis] * tile[0], columns]);
                let mut parameters = vec![(source, KernelParameterAccess::ReadOnly, window); sources];
                let limit = ArrayType::scalar(DataType::U32);
                parameters.push((limit, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray));
                let grid = Grid::new(vec![GridAxis::parallel(2usize), GridAxis::parallel(extent)]).unwrap();
                let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();
                KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                    let context = references[0].context();
                    let (limit, sources) = references.split_last().unwrap();
                    let limit = limit.read()?;
                    let start = if bounds == "started" { limit.clone() } else { context.scalar::<u32>(0)? };
                    let mut state = vec![start, limit];
                    state.extend_from_slice(sources);
                    context.while_loop(
                        3,
                        None,
                        state,
                        |context, state| {
                            if bounds == "limited" {
                                return state[0].less_than(&state[1]);
                            }
                            let below = state[0].less_than(&context.scalar::<u32>(3)?)?;
                            if bounds == "compound" { below.and(&state[0].less_than(&state[1])?) } else { Ok(below) }
                        },
                        |context, mut state| {
                            for source in &state[2..] {
                                let indices = [context.scalar::<u32>(0)?, state[0].clone()];
                                context.tile_load(source, tile, &indices, Some(0f32))?;
                            }
                            state[0] = state[0].add(&context.scalar::<u32>(1)?)?;
                            Ok(state)
                        },
                    )?;
                    Ok(())
                })
                .unwrap()
            };

        let launch = Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap().with_blocks_per_program(1).unwrap();
        let options = Options::default().with_launch(launch);
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = |definition: &KernelDefinition<GpuOperation>, options: &Options, schedule: &KernelSchedule| {
            Plan::new(&definition.verify().unwrap(), &target, options, schedule).map_err(|error| {
                match error.into_cause() {
                    Error::Invalid { message } => message,
                    Error::Unsupported { operation: "tile_load", reason } => reason,
                    error => panic!("unexpected error: {error}"),
                }
            })
        };

        // An even number of persistent workers keeps the two programs of a cluster next to each other.
        let tile = [8, 64];
        let shared = definition(4, 1, 0, tile, 192, "constant");
        // Changing the first coordinate would pair programs reading different source tiles.
        let reordered = options.clone().with_grid_order([0, 1]);
        assert_eq!(
            plan(&shared, &reordered, &schedule).err().unwrap(),
            "shared tiles require the last parallel grid axis to vary fastest"
        );
        assert!(plan(&shared, &options.clone().with_grid_order([1, 0]), &schedule).is_ok());
        for schedule in [schedule, schedule.with_persistent_workers(NonZeroUsize::new(6).unwrap())] {
            let plan = plan(&shared, &options, &schedule).unwrap();
            assert!(plan.pipelines.values().next().unwrap().shares_tiles());
            assert_eq!(plan.pair_barriers, None);
            assert!(plan.pipeline_loads.keys().all(|&id| plan.pipeline_copy(id) == "cp.async.bulk.tensor"));
            let report =
                Compiler.report(&shared.verify().unwrap(), &target, &options.clone().with_tma(true), &schedule);
            assert_eq!(report.settings()["tma"], KernelSetting::Applied("TMA".into()));

            // Tensor map transfers write to addresses that are multiples of 128 bytes.
            assert_eq!(plan.shared_memory.buffers[0].1, 128);
            assert_eq!(
                plan.launch_blocks(&schedule).unwrap(),
                schedule.persistent_workers().map_or(8, NonZeroUsize::get)
            );
        }

        // Every loop loads a tile that both blocks could share. A nested loop does not run directly in the kernel, the
        // second of two loops receives its references from the first one, and an updated tile cannot be read early.
        let loops = |shape: &str| {
            let block_shape = vec![8, 192];
            let indices = vec![MappingExpression::GridCoordinate(0), MappingExpression::Constant(0)];
            let window = ParameterWindow::BlockIndices { block_shape, boundary: BoundaryPolicy::InBounds, indices };
            let data_type = if shape == "boolean" { DataType::Boolean } else { DataType::F32 };
            let source = ArrayType::new_static(data_type, [8, 192]);
            let updated = ArrayType::new_static(DataType::F32, [32, 192]);
            let parameters = vec![
                (source, KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
                (updated, KernelParameterAccess::ReadWrite, window),
            ];
            let grid = Grid::new(vec![GridAxis::parallel(4usize)]).unwrap();
            let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();
            KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                let context = references[0].context().clone();
                macro_rules! load {
                    ($context:expr, $iterations:literal, $references:expr) => {
                        $context.for_loop(0..$iterations, None, $references, |index, state| {
                            let context = index.context();
                            let indices = [context.scalar::<i64>(0)?, index.clone()];
                            if shape == "boolean" {
                                context.tile_load(&state[0], tile, &indices, Some(false))?;
                            } else {
                                context.tile_load(&state[0], tile, &indices, Some(0f32))?;
                            }
                            if shape == "updated" {
                                let value = context.tile_load(&state[1], tile, &indices, Some(0f32))?;
                                context.tile_store(&state[1], tile, &indices, &value)?;
                            }
                            Ok(state)
                        })
                    };
                }
                match shape {
                    "nested" => context.for_loop(0..2, None, references, |index, state| {
                        load!(index.context(), 3, state.clone())?;
                        Ok(state)
                    })?,
                    "repeated" => load!(context, 3, load!(context, 3, references)?)?,
                    "single" => load!(context, 1, references)?,
                    _ => load!(context, 3, references)?,
                };
                Ok(())
            })
            .unwrap()
        };
        assert!(plan(&loops("plain"), &options, &schedule).is_ok());

        let work = LoopWork::new(&shared.verify().unwrap()).unwrap();
        let dynamic = options.clone().with_loop_schedule(Schedule::ordinary(&work).with_dynamic_grid().unwrap());
        let odd = schedule.with_persistent_workers(NonZeroUsize::new(3).unwrap());
        let unshared = "one block per program requires a tile that both blocks load. The window of its parameter must \
                        not depend on the last parallel grid axis, its position in the window must depend only on \
                        constants and the loop counter, and its loop must request at least two pipeline stages";
        let constant = "blocks with separate programs need an entry loop with a constant number of iterations";
        let direct = "it must read a read-only parameter directly, and its loop must count by one from a constant to \
                      a constant limit in at least two iterations, without branches or explicit copies";
        let ahead = |reason| format!("one block per program requires that this tile load runs ahead ({reason})");
        for (definition, options, schedule, expected) in [
            (
                tmem_definition(Grid::empty(), &[32]),
                &options,
                &schedule,
                "one block per program does not support tensor memory".to_owned(),
            ),
            (shared.clone(), &dynamic, &schedule, "one block per program does not support a dynamic grid".to_owned()),
            (
                definition(3, 1, 0, tile, 192, "constant"),
                &options,
                &schedule,
                "one block per program requires an even extent of the last parallel grid axis instead of 3".to_owned(),
            ),
            (
                shared.clone(),
                &options,
                &odd,
                "one block per program requires an even number of persistent workers instead of 3".to_owned(),
            ),
            (
                definition(4, 25, 0, tile, 192, "constant"),
                &options,
                &schedule,
                "one block per program needs more tensor maps than the 23 that fit in the kernel arguments".to_owned(),
            ),
            (definition(4, 1, 0, tile, 192, "limited"), &options, &schedule, ahead(constant)),
            (definition(4, 1, 0, tile, 192, "started"), &options, &schedule, ahead(constant)),
            (definition(4, 1, 0, tile, 192, "compound"), &options, &schedule, ahead(direct)),
            (loops("nested"), &options, &schedule, ahead(constant)),
            (loops("repeated"), &options, &schedule, ahead(direct)),
            (loops("updated"), &options, &schedule, ahead(direct)),
            (loops("single"), &options, &schedule, ahead(direct)),
            (loops("boolean"), &options, &schedule, ahead("tiles with this element type cannot run ahead")),
            (
                definition(4, 1, 0, [7, 64], 192, "constant"),
                &options,
                &schedule,
                ahead("a tile that both blocks need must have two halves of complete rows and 16-byte units"),
            ),
            (
                definition(4, 1, 0, [2, 16], 192, "constant"),
                &options,
                &schedule,
                ahead("a strided tile in a cluster does not fit one tensor map transfer"),
            ),
            (
                definition(4, 1, 0, [8, 16], 40, "constant"),
                &options,
                &schedule,
                ahead("tile may extend beyond the source window"),
            ),
            (definition(4, 1, 1, tile, 192, "constant"), &options, &schedule, unshared.to_owned()),
            (shared.clone(), &options, &KernelSchedule::new(), unshared.to_owned()),
        ] {
            assert_eq!(plan(&definition, options, schedule).err(), Some(expected));
        }

        // Sharing is mandatory, so the compiler reports missing memory instead of dropping the ring or its barriers.
        // The ring has two slots of 2048 bytes.
        assert_eq!(plan(&shared, &options, &schedule).unwrap().shared_memory.bytes, 4224);
        for (limit, bytes) in [(4095, 4096), (4223, 4224)] {
            let schedule = schedule.with_maximum_scratch_bytes(limit);
            assert!(matches!(
                Plan::new(&shared.verify().unwrap(), &target, &options, &schedule),
                Err(Error::SharedMemory { required, maximum }) if required == bytes && maximum == limit,
            ));
        }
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
                if reason == "`tcgen05` requires compute capability 10.0, 10.1, 10.3, 10.7, or 11.0 in the pinned \
                              compiler",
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
            let bind = |operation: TmemOperation, values: &[_]| {
                context.bind(Extension(Tmem(operation.into())), vec![], values)
            };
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
            finish(context.bind(Extension(GpuOperation::Tmem(access)), vec![], &inputs)?)?;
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
        assert_eq!(*alignment, MATRIX_ALIGNMENT);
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
                if reason == "synchronizing several programs in a cluster requires PTX 8.0 or later",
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
                let bind = |operation: TmemOperation, inputs: &[_]| {
                    context.bind(Extension(Tmem(operation.into())), vec![], inputs)
                };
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
    fn test_plan_matrix_parameters_trace_event() {
        // Packing reads a matrix at its product, or at the products of a loop that carries it. A marker in between must
        // include the time of the read, even if the loop itself records it.
        for (looped, marker, direct) in [(false, 0, 2), (false, 1, 0), (true, 0, 2), (true, 1, 0), (true, 2, 0)] {
            let parameters = [
                (ArrayType::new_static(DataType::BF16, [128, 32]), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(DataType::BF16, [32, 32]), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(DataType::F32, [128, 32]), KernelParameterAccess::WriteOnly),
                (ArrayType::new_static(DataType::U64, [3]), KernelParameterAccess::ReadWrite),
            ]
            .map(|(array, access)| KernelParameter::whole_array(array, access).unwrap());
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                let [left, right, output, log] = references.as_slice() else { unreachable!() };
                let context = left.context();
                let dot = ArrayOperation::Dot(DotOperation::matmul().with_accumulation_type(DataType::F32));
                let dot = KernelOperation::Portable(ArrayIrOperation::Array(dot));
                if marker == 0 {
                    trace_event(log, 1)?;
                }

                let inputs = [left.read()?, right.read()?];
                if marker == 1 {
                    trace_event(log, 1)?;
                }

                let result = if looped {
                    let [left, right] = inputs;
                    let state = vec![left, right, log.clone(), context.full([128, 32], 0f32)?];
                    let state = context.for_loop(0..2, None, state, |index, mut state| {
                        if marker == 2 {
                            trace_event(&state[2], 1)?;
                        }

                        state[3] = state[3].add(&index.context().bind(dot.clone(), vec![], &state[..2])?[0])?;
                        Ok(state)
                    })?;
                    state[3].clone()
                } else {
                    context.bind(dot.clone(), vec![], &inputs)?.remove(0)
                };
                output.write(&result)
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            let options = Options::default().with_mma(Mma::Tmem);
            let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::new()).unwrap();
            let inputs = &definition.body().entry_region_ref().input_ids()[..2];
            assert_eq!(plan.matrix.direct.values().filter(|parameter| inputs.contains(parameter)).count(), direct);
        }
    }

    #[test]
    fn test_plan_joint_products() {
        // Traces a chain of products into one accumulator. `overlap` reads the next inputs before each wait. `change`
        // breaks one condition of the plan in the second product or in the launch, or gives every third left input a
        // row that is not a multiple of its tile. Asynchronous copies can load it, but products cannot read it
        // directly.
        let plan = |[rows, depth]: [usize; 2], count: usize, overlap: bool, change: &str, schedule: &KernelSchedule| {
            let data_type = match change {
                "type" => DataType::F8E4M3FN,
                "half" => DataType::F16,
                _ => DataType::BF16,
            };
            let columns = match change {
                "narrow" => 8,
                "wide" => 64,
                "limit" => 128,
                "oversize" => 256,
                _ => 32,
            };
            let tile = |shape| ArrayType::new_static(data_type, shape);
            let mut parameters = (0..count)
                .flat_map(|product| {
                    let depth = if change == "shape" && product == 1 { depth / 2 } else { depth };
                    let access = match change {
                        "writable" if product == 1 => KernelParameterAccess::ReadWrite,
                        _ => KernelParameterAccess::ReadOnly,
                    };
                    [(tile([rows, depth]), access), (tile([depth, columns]), KernelParameterAccess::ReadOnly)]
                })
                .collect::<Vec<_>>();
            let outputs = if matches!(change, "destination" | "load") { 2 } else { 1 };
            let output = (ArrayType::new_static(DataType::F32, [rows, columns]), KernelParameterAccess::WriteOnly);
            parameters.extend(std::iter::repeat_n(output, outputs));

            let parameters = parameters
                .into_iter()
                .enumerate()
                .map(|(index, (array, access))| {
                    if change != "partial" || index % 6 != 4 || index >= 2 * count {
                        return (array, access, ParameterWindow::WholeArray);
                    }

                    let window = ParameterWindow::BlockIndices {
                        block_shape: vec![rows, depth],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![MappingExpression::Constant(0), MappingExpression::Constant(0)],
                    };
                    (tile([rows, depth + 8]), access, window)
                })
                .collect();
            let call = KernelCallOperation::from_windows(Grid::empty(), parameters, vec![]).unwrap();
            let definition = KernelDefinition::<GpuOperation>::trace(call, |(references, _)| {
                let context = references[0].context();
                let bind = |operation: TmemOperation, inputs: &[_]| {
                    context.bind(KernelOperation::Extension(GpuOperation::Tmem(operation.into())), vec![], inputs)
                };

                let allocate =
                    TmemOperation::Allocate { rows: rows as u16, columns: columns as u16, data_type: DataType::F32 };
                let read = |product: usize| Ok([references[2 * product].read()?, references[2 * product + 1].read()?]);
                let (sums, mut next) =
                    if matches!(change, "adjacent" | "half" | "narrow" | "wide" | "limit" | "oversize") {
                        let first = read(0)?;
                        (vec![bind(allocate, &[])?.remove(0)], Some(first))
                    } else {
                        (vec![bind(allocate, &[])?.remove(0), bind(allocate, &[])?.remove(0)], Some(read(0)?))
                    };
                for product in 0..count {
                    let [left, right] = next.take().map_or_else(|| read(product), Ok::<_, ProgramError>)?;
                    let sum = &sums[usize::from(change == "destination" && product == 1)];
                    let accumulate = product > 0 && !(change == "overwrite" && product == 1);
                    let accumulate = accumulate && !(change == "destination" && product == 1);
                    let issue = TmemOperation::Mma { accumulate: accumulate.into(), left_in_tmem: false };
                    let token = bind(issue, &[left, right, sum.clone()])?;
                    bind(TmemOperation::Commit, &token)?;
                    if (overlap || change == "mixed" && product + 2 == count) && product + 1 < count {
                        next = Some(read(product + 1)?);
                    }

                    bind(TmemOperation::Wait, &token)?;
                    if change == "load" && product == 0 {
                        references[2 * count + 1].write(&bind(TmemOperation::Load, &sums[..1])?[0])?;
                    }
                }

                for (index, sum) in sums.iter().enumerate() {
                    if index == 0 || change == "destination" {
                        references[2 * count + index]
                            .write(&bind(TmemOperation::Load, std::slice::from_ref(sum))?[0])?;
                    }

                    bind(TmemOperation::Release, std::slice::from_ref(sum))?;
                }

                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let launch = Launch::new(if change == "threads" { 192 } else { 128 }).unwrap();
            let launch = launch.with_blocks_per_cluster(if change == "cluster" { 2 } else { 1 }).unwrap();
            let target = Target::new(10, 0).unwrap();
            let target = match change {
                "partial" => target,
                "oversized" => target.with_maximum_shared_memory_bytes(256 * 1024).unwrap(),
                _ => target.with_maximum_shared_memory_bytes(160 * 1024).unwrap(),
            };

            let options = Options::default().with_launch(launch);
            let plan = Plan::new(&kernel, &target, &options, schedule).unwrap();

            // Lowering also checks that no product overwrites the inputs of a pending one.
            Compiler.module(&MlirContext::new(), &kernel, &target, &options, schedule).unwrap();

            (plan.matrix.joint_products.len(), plan.matrix.prefetches.len(), plan.instruction_scratch.len())
        };

        // A chain runs in pairs that share the buffers of the first one. An odd last product needs no buffers either.
        let schedule = KernelSchedule::new();
        for overlap in [false, true] {
            for (count, joint) in [(1, 0), (2, 1), (3, 1), (4, 2), (7, 3)] {
                assert_eq!(plan([128, 16], count, overlap, "", &schedule), (joint, 0, count.min(2)));
            }
        }

        // Two blocks with four buffers each fit into 160 KiB up to a contraction of 128. A chain that reads ahead needs
        // space for four blocks and otherwise keeps its asynchronous copies.
        assert_eq!(plan([128, 128], 2, false, "", &schedule), (1, 0, 2));
        assert_eq!(plan([128, 144], 2, false, "", &schedule), (0, 0, 2));
        assert_eq!(plan([128, 64], 2, true, "", &schedule), (1, 0, 2));
        assert_eq!(plan([128, 80], 2, true, "", &schedule), (0, 2, 1));

        // Four blocks would need 240 KiB, beyond the hardware limit even with an oversized declaration.
        assert_eq!(plan([128, 96], 2, true, "oversized", &schedule), (0, 2, 1));

        // Only the last product is read ahead. Its packed inputs then replace those of the pair or of the odd product.
        for count in [3, 4] {
            assert_eq!(plan([128, 80], count, false, "mixed", &schedule), (1, 2, 2));
        }

        // A request for producer warps keeps the asynchronous copies.
        let warps = schedule.with_producer_warps(NonZeroUsize::MIN);
        assert_eq!(plan([128, 16], 4, true, "", &warps), (0, 6, 1));

        // So does a request for a buffering depth, but products that read after the wait have no copies to keep.
        let depth = schedule.with_buffering_depth(NonZeroUsize::new(2).unwrap());
        assert_eq!(plan([128, 16], 1, true, "", &depth), (0, 0, 1));
        assert_eq!(plan([128, 16], 2, true, "", &depth), (0, 2, 1));
        let three = depth.with_producer_warps(NonZeroUsize::new(3).unwrap());
        assert_eq!(plan([128, 16], 2, true, "", &three), (0, 2, 1));
        assert_eq!(plan([128, 16], 2, true, "adjacent", &three), (1, 4, 0));

        // Each requested group stages both inputs of one product. Even with one producer
        // warp the largest eligible pair fits in sixteen sectors per thread per group.
        let one = depth.with_producer_warps(NonZeroUsize::MIN);
        for change in ["adjacent", "half", "narrow", "wide", "limit"] {
            assert_eq!(plan([128, 16], 2, true, change, &depth), (1, 4, 0));
            assert_eq!(plan([128, 16], 2, true, change, &one), (1, 4, 0));
        }
        assert_eq!(plan([128, 16], 2, true, "oversize", &one), (0, 2, 1));
        let persistent = depth.with_persistent_workers(NonZeroUsize::MIN);
        assert_eq!(plan([128, 16], 2, true, "adjacent", &persistent), (0, 2, 1));
        assert_eq!(plan([128, 16], 1, true, "adjacent", &depth), (0, 0, 1));
        assert_eq!(plan([128, 16], 7, true, "adjacent", &three), (0, 12, 1));
        for count in [3, 4, 7, 11] {
            assert_eq!(plan([128, 16], count, true, "", &three), (0, 2 * (count - 1), 1));
        }
        assert_eq!(plan([128, 16], 2, true, "adjacent", &warps), (0, 2, 1));
        assert_eq!(plan([128, 16], 2, true, "adjacent", &schedule), (1, 0, 2));
        assert_eq!(plan([128, 32], 2, true, "adjacent", &depth), (0, 2, 1));
        assert_eq!(plan([128, 16], 2, true, "adjacent", &depth.with_buffering_depth(NonZeroUsize::MIN)), (0, 2, 1));
        assert_eq!(plan([128, 32], 2, true, "", &depth), (0, 2, 1));
        assert_eq!(plan([128, 16], 4, true, "", &depth), (0, 6, 1));
        assert_eq!(plan([128, 16], 4, false, "", &depth), (2, 0, 2));

        // Every third product cannot pair. The others then keep the copies as well, because the buffers of each part
        // would not fit into the default limit of 48 KiB together.
        assert_eq!(plan([128, 16], 11, true, "partial", &schedule), (0, 20, 1));

        // The second product does not follow the first one, or the compiler does not read its inputs directly. The last
        // two products still form a pair. After an overwrite or a load, products two and three form one. No product is
        // eligible with 8-bit inputs, two blocks per cluster or a separate issuing warp.
        for (change, expected) in [
            ("type", (0, 0, 4)),
            ("shape", (1, 0, 4)),
            ("writable", (1, 0, 4)),
            ("destination", (1, 0, 4)),
            ("overwrite", (1, 0, 3)),
            ("load", (1, 0, 3)),
            ("cluster", (0, 0, 4)),
            ("threads", (0, 0, 4)),
        ] {
            assert_eq!(plan([128, 32], 4, false, change, &schedule), expected, "{change}");
        }

        assert_eq!(plan([64, 16], 2, false, "", &schedule), (0, 0, 2));

        // Only the second product still copies its inputs ahead because the last two form a pair.
        assert_eq!(plan([128, 32], 4, true, "shape", &schedule), (1, 2, 4));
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
        // Only a load into shared memory ends with the necessary barrier. The scalar that serves as both therefore
        // keeps its slot, although it is also an ordinary tile index.
        assert_eq!(loads(&definition, &plan), [true, true, false, false]);
        let entry = definition.body().entry_region_ref();
        assert!(!plan.scalar_loads.contains(&ValueId::new(entry.id(), entry.instructions()[0].outputs()[0])));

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
    fn test_plan_plan_scalar_loads_consumers() {
        // Each kernel reads one scalar for a different consumer. A register can hold it unless a consumer may need a
        // snapshot in shared memory.
        for (consumer, access, expected) in [
            ("arithmetic", KernelParameterAccess::ReadOnly, true),
            ("arithmetic", KernelParameterAccess::ReadWrite, false),
            ("slice index", KernelParameterAccess::ReadOnly, true),
            ("window arithmetic", KernelParameterAccess::ReadOnly, false),
            ("stored value", KernelParameterAccess::ReadOnly, false),
            ("loop carry", KernelParameterAccess::ReadOnly, false),
        ] {
            let shape = if consumer == "window arithmetic" { vec![1] } else { vec![] };
            let parameters = [
                (ArrayType::new_static(DataType::U32, shape), access),
                (ArrayType::scalar(DataType::U32), KernelParameterAccess::WriteOnly),
            ]
            .map(|(r#type, access)| KernelParameter::whole_array(r#type, access).unwrap());
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let [scalar, output] = references.as_slice() else { unreachable!() };
                let context = scalar.context();
                let value = scalar.read()?;
                let one = context.scalar::<u32>(1)?;
                let result = match consumer {
                    "arithmetic" => value.add(&one)?,
                    "slice index" => {
                        let bind = |operation, inputs: &[_]| context.bind(Extension(Tmem(operation)), vec![], inputs);
                        let allocate = TmemOperation::Allocate { rows: 128, columns: 32, data_type: DataType::F32 };
                        let allocation = bind(allocate.into(), &[])?.remove(0);
                        let tile = context.full::<f32>([128, 32], 1.0)?;
                        bind(TmemOperation::Store.into(), &[tile, allocation.clone()])?;
                        let slice = TmemSlice::new(0, 16)?.with_index(16, 2)?;
                        let load = TmemOperation::Load.with_slice(0, slice)?;
                        let tile = bind(load, &[allocation.clone(), value.and(&one)?])?.remove(0);
                        bind(TmemOperation::Release.into(), &[allocation])?;
                        tile.reduce_sum(&[0, 1], None)?.convert_element_type(DataType::U32)?
                    }
                    "window arithmetic" => value.add(&context.full::<u32>([1], 1)?)?.reshape([])?,
                    "stored value" => value,
                    "loop carry" => {
                        // The addition alone could use a register, but every consumer has to accept it.
                        let total = value.add(&one)?;
                        let states = context.while_loop(
                            4,
                            None,
                            vec![context.scalar::<u32>(0)?, value, total],
                            |condition, states| states[0].less_than(&condition.scalar::<u32>(4)?),
                            |body, states| {
                                let next = states[0].add(&body.scalar::<u32>(1)?)?;
                                Ok(vec![next, states[2].clone(), states[1].add(&states[2])?])
                            },
                        )?;
                        states[2].clone()
                    }
                    _ => unreachable!(),
                };
                output.write(&result)
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            let options = Options::default().with_launch(Launch::new(128).unwrap());
            let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::new()).unwrap();
            let entry = definition.body().entry_region_ref();
            let value = entry.instructions()[0].outputs()[0];
            let loaded = plan.scalar_loads.contains(&ValueId::new(entry.id(), value));
            assert_eq!(loaded, expected, "{consumer} with {access:?}");

            // The results that the consumers compute from the register need no shared memory either.
            for row in entry.instructions().iter().filter(|row| expected && row.inputs().contains(&value)) {
                let result = ValueId::new(entry.id(), row.outputs()[0]);
                assert!(!plan.storage.iter().any(|(owner, _)| *owner == result), "{consumer}");
            }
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
    fn test_plan_defer_matrix_inputs() {
        #[kernel(crate = "ryft_kernels")]
        fn update(
            #[input(data_type = BF16, rank = 2)] x: &Array,
            #[input(data_type = F32, rank = 2)] initial: &Array,
            #[output(data_type = F32, shape = [16, 16])] result: &mut Array,
        ) {
            let matrix = x.load();
            let mut sum = initial.load();
            for _step in 0..2 {
                sum += matrix.dot::<f32>(matrix);
            }
            result.store(sum);
        }

        // Only the sum fits. Its initial value must have writable storage even though the source
        // parameter is immutable. The product can read both fragments from the same parameter.
        let input = ArrayType::new_static(DataType::BF16, [16, 16]);
        let initial = input.clone().with_data_type(DataType::F32);
        let definition = update::definition(&input, &initial).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_mma(Mma::Warp);
        let schedule = KernelSchedule::new().with_maximum_scratch_bytes(1024);
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.storage.iter().map(|(_, array)| array).collect::<Vec<_>>(), [&initial]);
        let context = MlirContext::new();
        assert_serializes(&Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap());
    }

    #[test]
    fn test_plan_partition_updates() {
        #[kernel(crate = "ryft_kernels")]
        fn normalized<const ROWS: usize, const TILE: usize, const CHANNELS: usize>(
            #[input(data_type = BF16, rank = 2)] queries: &Array,
            #[input(data_type = BF16, rank = 2)] keys: &Array,
            #[input(data_type = BF16, rank = 2)] values: &Array,
            #[output(data_type = BF16, shape = [ROWS, CHANNELS])] output: &mut Array,
            #[output(data_type = F32, shape = [ROWS, CHANNELS])] numerator: &mut Array,
            #[output(data_type = F32, shape = [ROWS, 1])] denominator: &mut Array,
        ) {
            let query = queries.load();
            let key_tiles = keys.tiles([TILE, CHANNELS]).pad(0.0);
            let value_tiles = values.tiles([TILE, CHANNELS]).pad(0.0);
            let mut total = zeros::<f32>([ROWS, CHANNELS]);
            let mut scale = zeros::<f32>([ROWS, 1]);
            for index in 0..2 {
                let key = key_tiles.load([index as u32, 0u32]);
                let value = value_tiles.load([index as u32, 0u32]);
                let weights = query.dot::<f32>(key.transpose([1, 0]), cotangent = bf16).exp();
                scale += weights.sum_keep_dims([1]);
                total += (weights as bf16).dot::<f32>(value, cotangent = bf16);
            }
            output.store((total / scale) as bf16);
            numerator.store(total);
            denominator.store(scale);
        }

        let small = ArrayType::new_static(DataType::BF16, [16, 128]);
        let table = ArrayType::new_static(DataType::BF16, [32, 128]);
        let full = ArrayType::new_static(DataType::BF16, [128, 256]);
        let warp = normalized::definition::<16, 16, 128>(&small, &table, &table).unwrap();
        let tensor = normalized::definition::<128, 64, 256>(&full, &full, &full).unwrap();

        let context = MlirContext::new();
        for (definition, mma, target, budget, groups) in [
            (&warp, Mma::Warp, Target::new(12, 1).unwrap(), 32, 2),
            (&tensor, Mma::Tmem, Target::new(10, 0).unwrap(), 227, 4),
        ] {
            let kernel = definition.verify().unwrap();
            let target = target.with_maximum_shared_memory_bytes(budget * 1024).unwrap();
            let options = Options::default().with_mma(mma);
            let schedule = KernelSchedule::default();

            for saved in [&[][..], &[1, 2][..]] {
                let pullback = kernel.pullback_with_saved_outputs(&[0, 1, 2], &[0], saved).unwrap();
                let gradient = pullback.definitions()[0].verify().unwrap();
                let plan = Plan::new(&gradient, &target, &options, &schedule).unwrap();
                assert_eq!(plan.channel_groups, Some((groups, 64)));
                let resources = plan.loop_resources(&gradient);
                assert!(resources.iter().all(|usage| usage.shared_bytes <= budget * 1024));

                let module = Compiler.module(&context, &gradient, &target, &options, &schedule).unwrap();
                if mma == Mma::Tmem {
                    // Only the three gradient products split. The scores, their cotangents and any
                    // recomputed numerator still need every channel.
                    let entry = gradient.definition().body().entry_region_ref();
                    let products =
                        entry.instructions_in_closure().filter(|(id, _)| plan.matrix.placement.contains(*id));
                    let split = products.filter(|(id, _)| plan.product_description(*id).contains("across 4 blocks"));
                    assert_eq!(split.count(), 3);

                    // The two wider groups fit. Only repeat the score work if all four blocks can run at once.
                    let limited = target.clone().with_multiprocessor_count(NonZeroUsize::new(3).unwrap());
                    let workers = schedule.with_persistent_workers(NonZeroUsize::new(3).unwrap());
                    let ordinary = options.clone().with_loop_schedule(LoopSchedule::Ordinary);
                    for (target, options, schedule) in [
                        (&limited, &options, &schedule),
                        (&target, &options, &workers),
                        (&target, &ordinary, &schedule),
                    ] {
                        let wide = Plan::new(&gradient, target, options, schedule).unwrap();
                        assert_eq!(wide.channel_groups, Some((2, 128)));
                    }

                    let key = |options| {
                        let report = Compiler.report(&gradient, &target, options, &schedule);
                        Compiler.code_generation_key(&target, options, &report).unwrap()
                    };
                    assert_ne!(key(&options), key(&ordinary));
                    let report = Compiler.report(&gradient, &target, &options, &workers);
                    assert_eq!(report.effective_schedule().persistent_workers(), NonZeroUsize::new(2));

                    assert!(module.to_string().contains("tcgen05.mma"));
                    assert!(operations(&module).iter().any(|op| {
                        op.name().as_str() == Ok("llvm.inline_asm")
                            && op.has_attribute("has_side_effects")
                            && op.string_attribute("asm_string").unwrap().string().as_str() == Ok("mov.b32 $0, $1;")
                    }));
                }

                assert_serializes(&module);
            }
        }
    }

    #[test]
    fn test_plan_unjoined_arrays() {
        #[kernel(crate = "ryft_kernels")]
        fn buffered<const ROWS: usize>(
            #[input(data_type = BF16, rank = 2)] x: &Array,
            #[input(data_type = BF16, rank = 2)] y: &Array,
            #[output(data_type = F32, shape = [ROWS, 16])] out: &mut Array,
        ) {
            let tile = scratch_aligned::<bf16>([ROWS, 16], 16);
            let token = x.copy_to(tile);
            let right = y.load();
            token.wait();
            let view = tile.tiles([ROWS, 16]).pad(0.0);
            let product = view.load([0u32, 0u32]).dot::<f32>(right);
            let first = product.exp();
            let second = product.sin();
            out.store((first + second) * (first - second));
        }

        fn check<const ROWS: usize>(grouped: bool) {
            let left = ArrayType::new_static(DataType::BF16, [ROWS, 16]);
            let right = ArrayType::new_static(DataType::BF16, [16, 16]);
            let definition = buffered::definition::<ROWS>(&left, &right).unwrap();
            let kernel = definition.verify().unwrap();
            let target = Target::new(10, 0).unwrap();
            let options = Options::default().with_mma(Mma::Warp);
            let schedule = KernelSchedule::default();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            assert!(plan.shared_memory.slots.is_empty());
            if !grouped {
                assert!(plan.unjoined_arrays.is_none());
                return;
            }
            let entry = definition.body().entry_region_ref();
            let index = entry
                .instructions()
                .iter()
                .position(|instruction| {
                    matches!(
                        instruction.operation(),
                        KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Exp(_)))
                    )
                })
                .unwrap();
            // Both operations read the product. The sum must wait for both writes.
            let first = InstructionId::new(entry.id(), index);
            let second = InstructionId::new(entry.id(), index + 1);
            let unjoined = plan.unjoined_arrays.as_ref().unwrap();
            assert!(unjoined.contains(&first));
            assert!(!unjoined.contains(&second));
            let context = MlirContext::new();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            assert_serializes(&module);

            let key = |options: &Options| {
                let report = Compiler.report(&kernel, &target, options, &schedule);
                Compiler.code_generation_key(&target, options, &report).unwrap()
            };
            let automatic = key(&options);
            for pinned in [options.clone().with_launch(plan.launch), options.with_loop_schedule(LoopSchedule::Ordinary)]
            {
                let explicit = Plan::new(&kernel, &target, &pinned, &schedule).unwrap();
                if let Some(launch) = pinned.launch() {
                    assert_eq!(explicit.launch, launch);
                    let original = Compiler.module(&context, &kernel, &target, &pinned, &schedule).unwrap();
                    assert_ne!(module.to_string(), original.to_string());
                    assert_ne!(automatic, key(&pinned));
                }
                assert!(explicit.unjoined_arrays.is_none());
            }
        }
        check::<1>(true);
        check::<15>(true);
        check::<16>(false);
    }

    #[test]
    fn test_plan_shared_slots() {
        #[kernel(crate = "ryft_kernels")]
        fn update(#[inout(data_type = F32, rank = 1)] values: &mut Array) {
            for _step in 0..2 {
                let rounded = values.load().exp() as bf16;
                values.store(rounded as f32);
            }
        }

        // Each instruction still needs its input when it writes its output. Once the exponential has
        // read the original values, the narrower array can use their bytes, and the final conversion
        // can use the bytes of the exponential.
        let definition = update::definition(&ArrayType::new_static(DataType::F32, [128])).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new().with_maximum_scratch_bytes(1024);
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.shared_memory.offsets, [0, 512, 0, 512]);
        let report = plan.shared_memory.report(KernelCompilerReport::new(schedule, schedule));
        assert_eq!(report.settings()["shared_bytes"], KernelSetting::Applied("1024".into()));
        for (buffer, owner) in [(2, 0), (3, 1)] {
            let KernelSetting::Applied(placement) = &report.settings()[&format!("shared_buffer[{buffer}]")] else {
                panic!("expected a shared buffer");
            };
            assert!(placement.ends_with(&format!("reuses buffer {owner}")));
        }
        let body = plan.storage[0].0.region();
        assert_eq!(plan.loop_resources(&kernel)[body.index()].shared_bytes, 1024);

        let context = MlirContext::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        assert_serializes(&module);
    }

    #[test]
    fn test_plan_shared_slots_deferred_read() {
        #[kernel(crate = "ryft_kernels")]
        fn update(#[input(data_type = F32, rank = 1)] x: &Array, #[inout(data_type = F32, rank = 1)] y: &mut Array) {
            let initial = x.load().exp();
            let mut sum = y.load();
            for _step in 0..2 {
                sum += 1.0f32;
            }
            y.store(initial / sum);
        }

        // The store computes the exponential after the loop. Its input must survive both the load of
        // the initial sum and the updates of the carry that takes over the second load's buffer.
        let vector = ArrayType::new_static(DataType::F32, [128]);
        let definition = update::definition(&vector, &vector).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default();
        let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::new()).unwrap();
        let offsets = plan
            .storage
            .iter()
            .zip(&plan.shared_memory.offsets)
            .filter_map(|((value, _), &offset)| (value.region() == definition.body().entry()).then_some(offset));
        let offsets = offsets.collect::<Vec<_>>();
        let [initial, sum] = offsets.as_slice() else { panic!("expected two input buffers") };
        assert_ne!(initial, sum);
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
                let allocation = context.bind(Extension(Tmem(allocate.into())), vec![], &[])?;
                context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &allocation)?;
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
        let schedule = KernelSchedule::new();
        let report = layout.report(KernelCompilerReport::new(schedule, schedule));
        assert_eq!(report.settings()["shared_bytes"], KernelSetting::Applied("32784".into()));
        assert_eq!(
            report.settings()["shared_buffer[0]"],
            KernelSetting::Applied("32768 bytes at byte 16, 16-byte alignment, scope 0".into()),
        );
        assert_eq!(
            report.settings()["shared_buffer[2]"],
            KernelSetting::Applied("32768 bytes at byte 0, 16-byte alignment, scope 2".into()),
        );
    }

    #[test]
    fn test_shared_memory_report_lifetimes() {
        // The second loop reuses the bytes of the first. Both start after the fixed buffers.
        let buffers = vec![
            (ArrayType::new_static(DataType::F32, [4]), 16),
            (ArrayType::new_static(DataType::F32, [64]), 16),
            (ArrayType::new_static(DataType::F32, [16]), 16),
            (ArrayType::new_static(DataType::F32, [4]), 128),
        ];
        let regions = [
            RegionStorage { buffers: 1..2, children: vec![] },
            RegionStorage { buffers: 2..4, children: vec![] },
            RegionStorage { buffers: 0..0, children: vec![RegionId::new(0), RegionId::new(1)] },
        ];
        let memory = SharedMemory::with_pins(buffers, 1024, &regions, &[]).unwrap();
        let schedule = KernelSchedule::new();
        let report = memory.report(KernelCompilerReport::new(schedule, schedule));
        let applied = |name: &str| match &report.settings()[name] {
            KernelSetting::Applied(setting) => setting.clone(),
            setting => panic!("unexpected setting {setting:?}"),
        };
        assert_eq!(applied("shared_scope[fixed]"), "16 bytes in 0..16");
        assert_eq!(applied("shared_scope[0]"), "256 bytes in 16..272");

        // The gap that aligns the last buffer is part of the range but not of the bytes.
        assert_eq!(applied("shared_scope[1]"), "80 bytes in 16..144");
        assert_eq!(applied("shared_bytes"), "272");
        assert_eq!(memory.bytes, 272);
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
        /// Raises neither bound (0), the upper bound (1) or the magnitude of the lower bound (2) from 448 to 480, which
        /// controls whether conversion to `F8E4M3FN` can overflow.
        #[kernel(crate = "ryft_kernels")]
        fn convert<const CLAMP: usize, const OVERFLOW: usize>(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[output(data_type = F8E4M3FN, shape = [4])] output: &mut Array,
        ) {
            let values = input.load();
            #[specialize]
            let upper = if OVERFLOW == 1 { 480f32 } else { 448f32 };
            #[specialize]
            let result = if CLAMP == 0 && OVERFLOW == 2 {
                values.maximum(-480.0).minimum(upper)
            } else if CLAMP == 0 {
                values.maximum(-448.0).minimum(upper)
            } else if OVERFLOW == 2 {
                values.clamp(-480.0, upper)
            } else {
                values.clamp(-448.0, upper)
            };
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
        for definition in [
            convert::definition::<0, 1>(&input),
            convert::definition::<1, 1>(&input),
            convert::definition::<0, 2>(&input),
            convert::definition::<1, 2>(&input),
        ] {
            assert!(matches!(
                plan(&definition.unwrap()),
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

        // The copies of a pipelined loop would leave the marker without a well-defined position.
        let parameters = [
            (ArrayType::new_static(DataType::F32, [4, 4]), KernelParameterAccess::ReadOnly),
            (ArrayType::new_static(DataType::U64, [3]), KernelParameterAccess::ReadWrite),
        ]
        .map(|(array, access)| KernelParameter::whole_array(array, access).unwrap());
        let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            references[0].context().for_loop(0..4, None, vec![references[0].clone()], |index, state| {
                let zero = index.context().scalar::<i64>(0)?;
                index.context().tile_load(&state[0], [1, 4], &[index.clone(), zero], Some(0f32))?;
                Ok(state)
            })?;
            trace_event(&references[1], 1)
        })
        .unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new();
        Plan::new(&kernel, &target, &Options::default(), &schedule).unwrap();
        let pipelined = schedule.with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        assert!(matches!(
            Plan::new(&kernel, &target, &Options::default(), &pipelined).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "mosaic_gpu.trace", reason })
                if reason == "trace events require an ordinary single-block schedule without peer transfers or \
                              pipelined loops",
        ));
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
                    if reason == format!("native block scaled warp MMA on this target requires PTX 8.{version} or \
                                          later"),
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
            let mut depths = deferred_depths(region, &Options::default().with_mma(Mma::Tmem), false);
            defer_reductions(region, &uses, &HashMap::new(), &mut depths);
            depths
        };

        // Keep a separate result if the addition broadcasts each row or another consumer needs the row sums.
        assert_eq!(depths(1, false), [0, 0, 0, 0, 1, 2, 0]);
        assert_eq!(depths(3, false), [0; 7]);
        assert_eq!(depths(1, true), [0; 7]);
    }

    #[test]
    fn test_plan_stores_arrays() {
        /// Accumulates products of tiles and reduces the rows of each left tile.
        #[kernel(crate = "ryft_kernels")]
        fn reduced(
            #[input(data_type = BF16, rank = 1)] left: &Array,
            #[input(data_type = BF16, rank = 1)] right: &Array,
            #[output(data_type = F32, shape = [64, 64])] output: &mut Array,
            #[output(data_type = F32, shape = [64, 1])] maxima: &mut Array,
        ) {
            let left_tiles = left.tiles([64 * 64]);
            let right_tiles = right.tiles([64 * 64]);
            let mut sum = zeros::<f32>([64, 64]);
            let mut maximum = zeros::<f32>([64, 1]);
            for index in 0..4 {
                let rows = left_tiles.load([index as u32]).reshape([64, 64]);
                let cells = right_tiles.load([index as u32]).reshape([8, 8, 8, 8]);
                let columns = cells.transpose([1, 2, 0, 3]).reshape([64, 64]);
                let peak = (rows as f32).reduce_max_keep_dims([1]);
                sum += rows.dot::<f32>(columns);
                maximum = maximum.maximum(peak);
            }
            output.store(sum);
            maxima.store(maximum);
        }

        let array = ArrayType::new_static(DataType::BF16, [4 * 64 * 64]);
        let definition = reduced::definition(&array, &array).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_mma(Mma::Wgmma);
        let limit = |bytes| KernelSchedule::new().with_maximum_scratch_bytes(bytes);

        // The deferred conversion keeps its source until the reduction, which here takes more memory than its result.
        let deferred = Plan::new(&kernel, &target, &options, &KernelSchedule::new()).unwrap();
        assert!(!deferred.stores_arrays);
        assert_eq!(deferred.shared_memory.bytes, 73_984);
        assert_eq!(deferred.rejected_schedule, None);

        // Every limit that fits the stored results still admits the kernel.
        for bytes in [66_304, 73_983] {
            let plan = Plan::new(&kernel, &target, &options, &limit(bytes)).unwrap();
            assert!(plan.stores_arrays);
            assert_eq!(plan.shared_memory.bytes, 66_304);
            let reason =
                format!("deferred arrays: Mosaic GPU requires 73984 shared memory bytes, exceeding the limit {bytes}");
            assert_eq!(plan.rejected_schedule.as_deref(), Some(&*reason));
            let report = Compiler.report(&kernel, &target, &options, &limit(bytes));
            assert_eq!(report.settings()["schedule_fallback"], KernelSetting::Ignored(reason));
            let mlir_context = MlirContext::new();
            assert_serializes(&Compiler.module(&mlir_context, &kernel, &target, &options, &limit(bytes)).unwrap());
        }

        // The error names the smaller requirement.
        let error = Plan::new(&kernel, &target, &options, &limit(66_303)).err().unwrap();
        assert!(matches!(error, Error::SharedMemory { required: 66_304, maximum: 66_303 }));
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
            let depths = deferred_depths(body, &Options::default(), false);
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
            let depths = deferred_depths(region, &options, false);

            // A WGMMA product always owns its result. Only the exponential can wait for the addition.
            assert_eq!(depths[product.index()], 0);
            assert_eq!(depths.iter().any(|&depth| depth != 0), matches!(consumer, Consumer::NonAdjacent));
            deferred_depths(region, &Options::default(), false)
        };
        assert_eq!(depth(Consumer::Left), [0, 0, 0, 1, 0]);
        assert_eq!(depth(Consumer::Right), [0, 0, 0, 1, 0]);
        assert_eq!(depth(Consumer::Repeated), [0; 5]);
        assert_eq!(depth(Consumer::Escaping), [0; 5]);
        assert_eq!(depth(Consumer::Broadcast), [0; 5]);
        assert_eq!(depth(Consumer::NonAdjacent), [0; 6]);
    }

    #[test]
    fn test_deferred_depths_short_warp_products() {
        let depths = |rows, columns, repeated, escaping| {
            let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
            let left = builder.add_input(ArrayType::new_static(DataType::BF16, [rows, 16]).into());
            let right = builder.add_input(ArrayType::new_static(DataType::BF16, [16, 8]).into());
            let scale = builder.add_input(ArrayType::new_static(DataType::F32, [rows, columns]).into());
            let dot = DotOperation::matmul().with_accumulation_type(DataType::F32);
            let dot = ArrayIrOperation::Array(ArrayOperation::Dot(dot));
            let product = builder.add_instruction(dot, vec![], vec![left, right], None).unwrap()[0];
            let mul = ArrayIrOperation::Array(ArrayOperation::Mul(MulOperation::new()));
            let scaled = builder.add_instruction(mul, vec![], vec![scale, scale], None).unwrap()[0];
            let add = ArrayIrOperation::Array(ArrayOperation::Add(AddOperation::new()));
            let other = if repeated { scaled } else { product };
            let sum = builder.add_instruction(add, vec![], vec![scaled, other], None).unwrap()[0];
            let outputs = if escaping { vec![sum, scaled] } else { vec![sum] };
            let structure = vec![Placeholder; outputs.len()];
            let program = builder
                .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(outputs, vec![Placeholder; 3], structure)
                .unwrap();
            let region = program.entry_region_ref();
            let options = Options::default().with_mma(Mma::Warp);
            assert_eq!(deferred_depths(region, &options, true), [0; 6]);
            assert_eq!(deferred_depths(region, &Options::default(), false), [0; 6]);
            deferred_depths(region, &options, false)
        };
        assert_eq!(depths(4, 8, false, false), [0, 0, 0, 0, 1, 0]);
        assert_eq!(depths(4, 1, false, false), [0; 6]);
        assert_eq!(depths(4, 8, true, false), [0; 6]);
        assert_eq!(depths(4, 8, false, true), [0; 6]);
        assert_eq!(depths(16, 8, false, false), [0; 6]);
    }

    #[test]
    fn test_deferred_depths_updates() {
        #[kernel(crate = "ryft_kernels")]
        fn products(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 1)] w: &Array,
            #[output(data_type = F32, shape = [8])] y: &mut Array,
        ) {
            let left = x.tiles([8]).pad(0.0);
            let right = w.tiles([8]).pad(0.0);
            let mut total = zeros::<f32>([8]);
            for index in 0..3 {
                total += (left.load([index]) * right.load([index])).exp();
            }
            y.store(total);
        }

        #[kernel(crate = "ryft_kernels")]
        fn repeated(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[output(data_type = F32, shape = [8])] y: &mut Array,
        ) {
            let tiles = x.tiles([8]).pad(0.0);
            let mut total = zeros::<f32>([8]);
            for index in 0..3 {
                let value = tiles.load([index]).exp();
                total += value * value;
            }
            y.store(total);
        }

        #[kernel(crate = "ryft_kernels")]
        fn reduced(
            #[input(data_type = F32, rank = 2)] x: &Array,
            #[output(data_type = F32, shape = [8])] y: &mut Array,
        ) {
            let tiles = x.tiles([8, 4]).pad(0.0);
            let mut total = zeros::<f32>([8]);
            for index in 0..3 {
                total += tiles.load([index, 0]).exp().sum([1]);
            }
            y.store(total);
        }

        #[kernel(crate = "ryft_kernels")]
        fn broadcast(
            #[input(data_type = F32, rank = 2)] x: &Array,
            #[input(data_type = F32, rank = 1)] w: &Array,
            #[output(data_type = F32, shape = [4, 8])] y: &mut Array,
        ) {
            let tiles = x.tiles([4, 8]).pad(0.0);
            let rows = w.tiles([8]).pad(0.0);
            let mut total = zeros::<f32>([4, 8]);
            for index in 0..3 {
                total += tiles.load([index, 0]) * rows.load([index]).exp();
            }
            y.store(total);
        }

        #[kernel(crate = "ryft_kernels")]
        fn contracted(
            #[input(data_type = F32, rank = 2)] x: &Array,
            #[output(data_type = F32, shape = [8, 8])] y: &mut Array,
        ) {
            let tiles = x.tiles([8, 8]).pad(0.0);
            let mut total = zeros::<f32>([8, 8]);
            for index in 0..3 {
                let tile = tiles.load([index, 0]);
                total += tile.dot(tile).exp();
            }
            y.store(total);
        }

        // Lists the depths of all pointwise operations in the loop body, without the update of the counter.
        let depths = |definition: KernelDefinition, update| {
            let entry = definition.body().entry_region_ref();
            let body = entry.instructions().iter().find(|op| !op.regions().is_empty()).unwrap().regions()[1];
            let body = entry.with_id(body).unwrap();
            let depths = deferred_depths(body, &Options::default(), update);
            body.instructions()
                .iter()
                .filter(|row| matches!(row.operation().name(), "add" | "mul" | "exp"))
                .filter(|row| array_type(body, row.outputs()[0]).rank() > 0)
                .map(|row| (row.operation().name(), depths[row.outputs()[0].index()]))
                .collect::<Vec<_>>()
        };

        let vector = &ArrayType::new_static(DataType::F32, [24]);
        let matrix = &ArrayType::new_static(DataType::F32, [24, 8]);

        // Only the total itself needs storage, unless something else can run the body. The tiles have a depth of one.
        let definition = || products::definition(vector, vector).unwrap();
        assert_eq!(depths(definition(), true), [("mul", 2), ("exp", 3), ("add", 0)]);
        assert_eq!(depths(definition(), false), [("mul", 0), ("exp", 0), ("add", 0)]);

        // Several uses, a reduction and a broadcast could each repeat the exponential, so its result is stored.
        assert_eq!(depths(repeated::definition(vector).unwrap(), true), [("exp", 0), ("mul", 1), ("add", 0)]);
        assert_eq!(depths(reduced::definition(matrix).unwrap(), true), [("exp", 0), ("add", 0)]);
        assert_eq!(depths(broadcast::definition(matrix, vector).unwrap(), true), [("exp", 0), ("mul", 2), ("add", 0)]);

        // A matrix product in the body keeps every result in storage.
        assert_eq!(depths(contracted::definition(matrix).unwrap(), true), [("exp", 0), ("add", 0)]);
    }

    #[test]
    fn test_plan_new_loop_updates() {
        #[kernel(crate = "ryft_kernels")]
        fn sums(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 1)] w: &Array,
            #[output(data_type = F32, shape = [64])] y: &mut Array,
        ) {
            let left = x.tiles([64]).pad(0.0);
            let right = w.tiles([64]).pad(0.0);
            let mut total = zeros::<f32>([64]);
            for index in 0..3 {
                total += (left.load([index]) * right.load([index])).exp();
            }
            for index in 0..3 {
                total += (left.load([index]) * right.load([index])).exp();
            }
            y.store(total);
        }

        let vector = &ArrayType::new_static(DataType::F32, [192]);
        let definition = sums::definition(vector, vector).unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(64).unwrap());

        // Lists the pointwise operations of the first loop that need storage.
        let stored = |definition: &KernelDefinition, options: &Options| {
            let entry = definition.body().entry_region_ref();
            let body = entry.instructions().iter().find(|op| !op.regions().is_empty()).unwrap().regions()[1];
            let body = entry.with_id(body).unwrap();
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, options, &KernelSchedule::new()).unwrap();
            let context = MlirContext::new();
            let module = Compiler.module(&context, &kernel, &target, options, &KernelSchedule::new()).unwrap();
            assert_serializes(&module);
            body.instructions()
                .iter()
                .filter(|row| matches!(row.operation().name(), "mul" | "exp"))
                .filter(|row| {
                    let output = ValueId::new(body.id(), row.outputs()[0]);
                    plan.storage.iter().any(|(id, _)| *id == output)
                })
                .map(|row| row.operation().name())
                .collect::<Vec<_>>()
        };

        // A body with two callers evaluates the same expressions in registers. Only its inputs differ.
        assert!(stored(&share_loops(&definition), &options).is_empty());

        // The assigned warp stores its own result, but it can still evaluate the inputs in registers.
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let body = work.entry().loop_at(0).unwrap().body();
        let row = body.rows().find(|row| row.operation().name() == "exp").unwrap();
        let roles = Schedule::ordinary(&work).with_rows(64, |roles| roles.assign(1..2, &row)).unwrap();
        assert_eq!(stored(&definition, &options.with_loop_schedule(LoopSchedule::Explicit(roles))), ["exp"]);
    }

    #[test]
    fn test_deferred_depths_snapshots() {
        #[kernel(crate = "ryft_kernels")]
        fn products(
            #[input(data_type = BF16, rank = 2)] x: &Array,
            #[inout(data_type = BF16, rank = 2)] weights: &mut Array,
            #[output(data_type = F32, shape = [128])] y: &mut Array,
        ) {
            let matrix = x.load();
            let widened = matrix as f32;
            let mut total = (widened * widened).exp().sum([1]);
            let tiles = weights.tiles([128, 128]).pad(0.0);
            let bias = zeros::<f32>([128, 128]);
            for index in 0..2 {
                let previous = tiles.load([index, 0]);
                tiles.store([index, 0], matrix);
                let product = matrix.dot::<f32>(previous) + bias;
                total += product.exp().sum([1]);
            }
            y.store(total);
        }

        let matrix = ArrayType::new_static(DataType::BF16, [128, 128]);
        let weights = ArrayType::new_static(DataType::BF16, [256, 128]);
        let definition = products::definition(&matrix, &weights).unwrap();
        let entry = definition.body().entry_region_ref();
        let body = entry.instructions().iter().find(|op| !op.regions().is_empty()).unwrap().regions()[1];
        let body = entry.with_id(body).unwrap();

        for mma in [Mma::Warp, Mma::Tmem] {
            let options = Options::default().with_mma(mma);
            let initial = deferred_depths(entry, &options, false);
            let depths = deferred_depths(body, &options, true);

            // The initial sum widens both factors on demand. Each sum evaluates the exponential directly.
            // The tile load must precede the overwrite and a warp must emit its product at the addition.
            let sum = entry.instructions().iter().find(|op| op.operation().name() == "reduce").unwrap();
            assert_eq!(initial[sum.inputs()[0].index()], 3);
            let load = body.instructions().iter().find(|op| op.operation().name() == TILE_LOAD_OPERATION_NAME).unwrap();
            assert_eq!(depths[load.outputs()[0].index()], 0);
            let sum = body.instructions().iter().find(|op| op.operation().name() == "reduce").unwrap();
            assert_eq!(depths[sum.inputs()[0].index()], if mma == Mma::Warp { 1 } else { 2 }, "{}", definition.body());
        }
    }

    #[test]
    fn test_deferred_depths_masked_loads() {
        #[kernel(crate = "ryft_kernels")]
        fn literal(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 1)] w: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]])] y: &mut Array,
        ) {
            y.store(x.load_or(0.0) * w.load_or(1.0) + 1.0);
        }

        #[kernel(crate = "ryft_kernels")]
        fn runtime(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 1)] w: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]])] y: &mut Array,
        ) {
            let scale = w.load();
            y.store(x.load_where(scale > 0.0, 0.0) * scale + 1.0);
        }

        #[kernel(crate = "ryft_kernels")]
        fn repeated(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 1)] w: &Array,
            #[output(data_type = F32, shape = [x.shape()[0]])] y: &mut Array,
            #[output(data_type = F32, shape = [x.shape()[0]])] z: &mut Array,
        ) {
            y.store(x.load_or(0.0) + 1.0);
            z.store(w.load_or(0.0) + 1.0);
        }

        #[kernel(crate = "ryft_kernels")]
        fn product(
            #[input(data_type = F32, rank = 2)] x: &Array,
            #[input(data_type = F32, rank = 2)] w: &Array,
            #[output(data_type = F32, shape = [x.shape()[0], w.shape()[1]])] y: &mut Array,
        ) {
            y.store(x.load_or(0.0).dot::<f32>(w.load_or(0.0)));
        }

        // Scalar constants are always in registers, so the results omit them.
        let depths = |definition: KernelDefinition, options: &Options| {
            let entry = definition.body().entry_region_ref();
            let depths = deferred_depths(entry, options, false);
            entry
                .instructions()
                .iter()
                .filter(|row| row.operation().name() != "constant")
                .filter_map(|row| Some((row.operation().name(), depths[row.outputs().first()?.index()])))
                .collect::<Vec<_>>()
        };
        let array = ArrayType::new_static(DataType::F32, [4]);
        let options = Options::default();

        // Both loads are stored. The final write evaluates the arithmetic over them.
        assert_eq!(
            depths(literal::definition(&array, &array).unwrap(), &options),
            [
                ("broadcast", 1),
                ("broadcast", 1),
                ("masked_load", 0),
                ("broadcast", 1),
                ("broadcast", 1),
                ("masked_load", 0),
                ("mul", 1),
                ("add", 2),
            ],
        );

        // A mask from data keeps every array of the region in shared memory, except for the literal fill.
        assert_eq!(
            depths(runtime::definition(&array, &array).unwrap(), &options),
            [("reference_read", 0), ("compare", 0), ("broadcast", 1), ("masked_load", 0), ("mul", 0), ("add", 0)],
        );

        // The first write ends the deferral of arithmetic, but the masks and fills of both loads need no storage.
        assert_eq!(
            depths(repeated::definition(&array, &array).unwrap(), &options),
            [
                ("broadcast", 1),
                ("broadcast", 1),
                ("masked_load", 0),
                ("add", 0),
                ("broadcast", 1),
                ("broadcast", 1),
                ("masked_load", 0),
                ("add", 0),
            ],
        );

        // Native products read stored loads, whose masks and fills stay in registers too.
        let matrix = ArrayType::new_static(DataType::F32, [16, 16]);
        for mma in [Mma::Wgmma, Mma::Tmem] {
            assert_eq!(
                depths(product::definition(&matrix, &matrix).unwrap(), &options.clone().with_mma(mma)),
                [
                    ("broadcast", 1),
                    ("broadcast", 1),
                    ("masked_load", 0),
                    ("broadcast", 1),
                    ("broadcast", 1),
                    ("masked_load", 0),
                    ("dot", 0),
                ],
            );
        }
    }

    #[test]
    fn test_literal_fills() {
        let mut builder = ProgramBuilder::<ArrayIrValue<Array>, KernelOperation>::new();
        let array = ArrayType::new_static(DataType::F32, [2]);
        let mask = ArrayType::new_static(DataType::Boolean, [2]);
        let source = builder.add_input(ArrayIrType::Reference(ReferenceType::new(array.clone())));
        let mut bind = |operation: ArrayOperation<Array>, inputs| {
            builder.add_instruction(ArrayIrOperation::Array(operation), vec![], inputs, None).unwrap()[0]
        };
        let one = bind(ConstantOperation::new(Array::scalar(true).unwrap()).into(), vec![]);
        let all = bind(BroadcastOperation::new(mask, vec![]).into(), vec![one]);
        let zero = bind(ZeroOperation::new(array.clone()).into(), vec![]);
        let some = bind(ConstantOperation::new(Array::vector(vec![true, false]).unwrap()).into(), vec![]);
        let shared = bind(ZeroOperation::new(array).into(), vec![]);
        let mut load = |mask, fill| {
            builder.add_instruction(MaskedLoadOperation::new(), vec![], vec![source, mask, fill], None).unwrap()[0]
        };
        let outputs = vec![load(all, zero), load(some, shared), shared];
        let program = builder
            .build::<Vec<ArrayIrValue<Array>>, Vec<ArrayIrValue<Array>>>(
                outputs,
                vec![Placeholder],
                vec![Placeholder; 3],
            )
            .unwrap();

        // Only the first load has a mask and a fill that repeat a scalar and that nothing else uses.
        assert_eq!(literal_fills(program.entry_region_ref()), [0, 0, 1, 1, 0, 0, 0, 0]);
    }
}
