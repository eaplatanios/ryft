//! Plans and emits the product pipeline, which overlaps the copies, matrix products and row arithmetic of a loop in one
//! block. The last section describes a simpler schedule for loops that issue their own products.
//!
//! In the full form of such a loop, one or two *projections* multiply invariant left-hand side inputs by tiles that
//! change in every iteration. The kernel then turns each row of the projections into a row of the left-hand side input
//! of the _update_, a product that accumulates into a running *sum*. The projections of one iteration do not depend on
//! the update of the previous one, so the compiler gives each kind of work to its own warps and runs them concurrently:
//!
//!   - The **copy warp** stages the tiles of future iterations in a shared memory ring. Only its first thread,
//!     the copy issuer, does any work.
//!   - The **matrix warp** elects one thread to issue the projections and the update. The whole warp packs the
//!     inputs of block-scaled products.
//!   - Each **computation thread** owns one row. It reads its row of the projections, computes its row of
//!     the update input and keeps any row state for the next iteration in registers.
//!
//! The sum and two alternating *intermediate slots* occupy disjoint tensor memory columns. Each slot holds the
//! projections of one iteration until the computation threads overwrite them with the update input. The first
//! projection keeps as much of its invariant input as fits in the remaining columns and reads the rest from shared
//! memory. [`Pair`] describes these columns.
//!
//! Usually 128 computation threads alternate between the two slots on successive iterations. With 256 rows,
//! [two groups](Lowering::issue_paired_rows) of 128 threads each own a slot. Both groups reuse the same copies. When
//! two projections fit in each slot, the matrix warp projects the next iteration for both groups before consuming
//! either update. Otherwise, it alternates between groups so one can compute rows while the other issues products.
//!
//! Two shorter forms use the same machinery. A loop without a projection computes the update input from staged tiles.
//! A loop without an update carries row values or stores the transformed rows directly in global memory.
//!
//! # Planning and Emission
//!
//! During planning, [`Plan::plan_product_pipeline`] looks for a [`ProductPipeline`] and replaces the ordinary storage
//! of the kernel if it finds one. During emission, the entry region runs the instructions selected by
//! [`ProductPipeline::setup`] and hands the rest of the kernel to [`Lowering::product_pipeline`]. Only
//! immutable setup can move ahead of the loops. Other modules supply the parts of the pipeline:
//!
//!   - [`Pair`] recognizes the products of a loop and assigns their tensor memory columns.
//!   - [`Pipeline`] proves that every tile can run ahead and lays out one ring slot.
//!   - [`SingleBlockStep`] orders the issues of the matrix warp and the handoffs to the row warps.
//!   - [`Rows`] checks and emits the arithmetic of one row.
//!   - [`ScaledProducts`] packs the inputs of block-scaled products.
//!   - [`Initializer`] and [`Epilogue`] supply the values before the first loop and the stores after the last one.
//!
//! A kernel can chain several loops that update the same sum if each intermediate value has a single consumer.
//! Each loop drains before the next loop takes ownership of its slots and barriers.
//!
//! # Timeline
//!
//! The diagram shows the steady state with three ring slots. Time advances to the right and the widths are not to
//! scale. In step `n` the matrix warp issues the projections of iteration `n` followed by the update of iteration
//! `n-1`. The computation threads work on `rows n` while the tensor cores run `update n-1`. They then publish the
//! input of `update n` while the tensor cores run `project n+1`.
//!
//! ```text
//!               step n                    step n+1                  step n+2
//!             ┌─────────────┐           ┌─────────────┐           ┌─────────────┐
//! copy warp   │ copy n+1    │           │ copy n+2    │           │ copy n+3    │
//!             └─────────────┘           └─────────────┘           └─────────────┘
//!             ┌─────────────┬───────────┬─────────────┬───────────┬─────────────┬───────────┐
//! matrix warp │ project n   │ update n-1│ project n+1 │ update n  │ project n+2 │ update n+1│
//!             └─────────────┴───────────┴─────────────┴───────────┴─────────────┴───────────┘
//!             ┌─────────────┬───────────┬─────────────┬───────────┬─────────────┬───────────┐
//! compute     │ publish n-1 │ rows n    │ publish n   │ rows n+1  │ publish n+1 │ rows n+2  │
//!             └─────────────┴───────────┴─────────────┴───────────┴─────────────┴───────────┘
//! ```
//!
//! The participants synchronize through completion barriers in shared memory. The table lists who signals each
//! [`ProductBarrier`] and which [`ProductAction`] waits for it. Here `S` is the number of ring slots, and the second
//! column gives the number of physical barriers that successive iterations use in turn. Each of the four computation
//! warps signals `Initial` and `Rows` once. Block-scaled products add [barriers](ScaledProducts::barriers) for the
//! copies of their scales.
//!
//!   | Barrier      | Slots | Signaled when              | Acquired by                       | Action              |
//!   | ------------ | ----- | -------------------------- | --------------------------------- | ------------------- |
//!   | `Initial`    | 1     | Warps wrote initial values | Matrix warp, before step zero     | `WaitForInitial`    |
//!   | `Input`      | `S`   | `copy n` finished          | Matrix warp, `project n`          | `WaitForInput`      |
//!   | `Input`      | `S`   | `copy n` finished          | Computation warps, `rows n`       | `WaitForData`       |
//!   | `Projection` | 2     | `project n` finished       | Computation warps, `rows n`       | `WaitForProjection` |
//!   | `Rows`       | 2     | Warps finished `publish n` | Matrix warp, `update n`           | `WaitForRows`       |
//!   | `Release`    | `S`   | `update n` finished        | Copy issuer, `copy n+S`           | `WaitForReuse`      |
//!   | `Release`    | `S`   | `update n` finished        | Computation warps, `publish n+1`  | `WaitForPrevious`   |
//!   | `Release`    | `S`   | The last update finished   | Computation warps, after the loop | `Drain`             |
//!
//! **Warmup.** The copy issuer fills the first `S` slots without waiting. The computation warps write the initial
//! contents of tensor memory and signal `Initial`. Step zero of the matrix warp only issues projections because no rows
//! exist yet.
//!
//! **Drain.** The matrix warp runs one step more than the loop has iterations. That last step only issues the update of
//! the last iteration, so it does not read past the input range. The computation warps wait for that update before they
//! read the sum. They also acquire any earlier release signals that no warp needed inside the loop. A later matrix
//! operation can finish without proving delivery of the earlier signal to a different barrier.
//!
//! The other forms of the loop change the steps of the matrix warp as follows:
//!
//!   - With two groups of 128 rows, eight warps signal `Initial`. Each group publishes to its own `Rows`
//!     barrier. When both projections commit together, all eight warps wait on the same `Projection` barrier
//!     and acquire `Release` before rescaling. Otherwise, each group acquires its own `Projection` barrier,
//!     which also completes its previous update. Only the matrix warp reads staged inputs. It releases each
//!     slot after the second update.
//!   - With two projections, two ring slots and a sum split across blocks, the default order issues the update first.
//!     See [`SingleBlockStep`].
//!   - Without a projection, step `n` waits for `copy n` and `publish n` and then issues `update n`. There is no extra
//!     step.
//!   - Without an update, step `n` first waits for the rows of iteration `n-2` and signals `Release` for them. It then
//!     issues `project n`, overwriting the same intermediate slot. Two extra steps release the last two iterations.
//!
//! [`ProductSynchronization`] records each wait and signal during emission and simulates the resulting protocol before
//! the loop releases its storage.
//!
//! # Loops of Explicit Products
//!
//! A kernel can also issue tensor memory products itself. In a typical loop, each iteration loads two tiles, adds their
//! product to an accumulator and waits for the result. Run as written, the block does only one of these things at a
//! time. If TMA can transfer both tiles and the loop does nothing else, [`Plan::plan_product_ring`] can replace it
//! with a [`ProductRing`]. The loop's own stage count takes precedence over the kernel default. When both are absent,
//! automatic scheduling starts with up to three slots and tries up to six for longer loops. The ring shrinks to fit the
//! shared memory budget. Selecting only grid cancellation leaves this choice open even with a pinned launch. A ring
//! never has more slots than products. Requesting one stage keeps the original waits.
//!
//! The following diagram shows the steady state with two slots and an even `n`:
//!
//! ```text
//!                 Step n          Step n+1        Step n+2        Step n+3
//!               ┌───────────────┬───────────────┬───────────────┬───────────────┐
//! Copy Warp     │ copy n+1      │ copy n+2      │ copy n+3      │ copy n+4      │
//!               └───────────────┴───────────────┴───────────────┴───────────────┘
//!                 Slot 1          Slot 0          Slot 1          Slot 0
//!               ┌───────────────┬───────────────┬───────────────┬───────────────┐
//! Product Warp  │ product n     │ product n+1   │ product n+2   │ product n+3   │
//!               └───────────────┴───────────────┴───────────────┴───────────────┘
//!                 Slot 0          Slot 1          Slot 0          Slot 1
//! ```
//!
//! Two warps issue the copies and products. A second warpgroup can store the preceding result in parallel. The warps
//! use the `Input` and `Release` barriers from the table above, with one of each per slot:
//!
//!   - The **copy warp** is the last one. It waits until the product of iteration `n-S` releases its slot and then
//!     copies both tiles of iteration `n` into it. After its last copy it waits for the products of the last `S`
//!     iterations.
//!   - The **product warp** is the first one. It waits for the copies of iteration `n`, issues the product and signals
//!     `Release` with a commit.
//!
//! All threads of a warp run its loop and its waits. Each step with an effect starts with an
//! [election](Lowering::elected), which always picks the same thread:
//!
//! ```text
//!               Copy Warp                                   Product Warp
//!               ┌────────────────────────────┐              ┌─────────────────────────────┐
//!   All Threads │ wait for `Release` of n-S  │◀──┐      ┌──▶│ wait for `Input` of n       │
//!               ├───────── election ─────────┤   │      │   ├───────── election ──────────┤
//!   One Thread  │ copy both tiles of n       │───┼──────┘   │ issue the product of n      │
//!               └────────────────────────────┘   │          ├───────── election ──────────┤
//!                                                └──────────│ commit, `Release` of n      │
//!                                                           └─────────────────────────────┘
//! ```
//!
//! One thread per warp could also run the loop while the other 31 go on to the next block barrier, and the warps could
//! branch on the thread index instead of a [broadcast warp index](Lowering::warp). Both forms were slower on compute
//! capability 10.0. The times suggest that a waiting thread resumes later if the rest of its warp waits elsewhere, and
//! that the assembler has to see that a whole warp takes the same branch. NVIDIA documents neither. A ring with few
//! slots waits for almost every transfer and product, so such a delay adds up.
//!
//! The election also holds the whole warp until its last thread has passed the wait. Without it, the barrier of a slot
//! could complete twice while a slow thread still waits for the first time. That thread only knows the parity of the
//! phase and could wait forever.
//!
//! With two reusable slots on a target supporting early release, the product warp also signals the last read of the
//! left input in the two `Projection` slots. The copy warp can then refill that input before `Release`. It elects a
//! thread for each input, since it waits between them. Replay sees these steps as `ReleaseLeft`, `WaitForLeft` and
//! `DrainLeft`.
//!
//! The products of successive iterations need no wait between them because the tensor cores run them in order. A single
//! commit and wait after the loop complete the accumulator. They replace the pair that the kernel stages in each
//! iteration.
//!
//! Such a loop usually follows a product that replaces the contents of the accumulator. If that product reads the
//! tiles that precede those of the first iteration, it runs as one more iteration at the start of the ring instead of
//! finishing before it. The same ring can start a sum in a loop from zero whose product accumulates when the counter
//! is greater than zero. In both forms, only the first native instruction of the first iteration starts a new sum.
//!
//! The two blocks of a cluster multiply different parts of the same tiles. Each block copies its own part and credits
//! the `Input` barrier of the first block, which expects the bytes of both. Only the first block issues products. Each
//! commit signals the `Release` barriers of both blocks.

mod paired;

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::rc::Rc;

use ryft_core::{
    Array, ArrayIrOperation, ArrayIrType, ArrayIrValue, ArrayMemberType, ArrayOperation, ArrayType, Atom, AtomId,
    ComparisonDirection, Concretizable, DataType, EffectClass, InstructionId, Operation as CoreOperation, RegionId,
    RegionRef, Typed, ValueId,
};
use ryft_kernels::{GridExecution, KernelExtension, KernelOperation, KernelParameterAccess, VerifiedKernel};
use ryft_mlir::dialects::arith::{FloatingPointComparisonPredicate, IntegerComparisonPredicate};
use ryft_mlir::dialects::nvvm::{CtaGroupKind, Tcgen05FenceKind, Tcgen05WaitKind};
use ryft_mlir::dialects::vector::BitCastArguments;
use ryft_mlir::dialects::{arith, llvm, memref, nvvm, scf, vector};
use ryft_mlir::{Attribute, Block, DetachedBlock, Operation, TypeRef, UnknownLocationRef, Value};

use crate::kernels::gpu::lowering::allocations::tmem_operation;
use crate::kernels::gpu::lowering::arrays::one_bits;
use crate::kernels::gpu::lowering::epilogue::{Epilogue, Initializer};
use crate::kernels::gpu::lowering::memory::{TmaLoad, descriptor_capacity};
use crate::kernels::gpu::lowering::module::element_type;
use crate::kernels::gpu::lowering::pipeline::{
    MATRIX_ALIGNMENT, MatrixCopy, Pipeline, PipelineStore, array_literal, capture_starts, literals, matrix_transfers,
    plan_product_loop, source_parameter,
};
use crate::kernels::gpu::lowering::placement::{Pair, slot};
use crate::kernels::gpu::lowering::products::paired::Paired;
use crate::kernels::gpu::lowering::rows::Rows;
use crate::kernels::gpu::lowering::scaled::ScaledProducts;
use crate::kernels::gpu::lowering::tiles::MatrixInput;
use crate::kernels::gpu::lowering::tmem::{Accumulate, ProductInput, Tmem, TmemToken, input_slice, matrix_descriptor};
use crate::kernels::gpu::lowering::validation::{array_type, atom_use_counts, read_only, uniform_scalars};
use crate::kernels::gpu::lowering::{
    Buffer, EntrySchedule, KernelValue, LoopLoad, Lowered, Lowering, Participants, Plan, Reference, ScalarView,
    SharedMemory, Storage, append,
};
use crate::kernels::gpu::operations::GpuExtension;
use crate::kernels::gpu::scheduling::roles::{AccumulatorStorage, ProductRoles};
use crate::kernels::gpu::scheduling::single_block::{
    Guard, PUBLISH, RowInputs, SingleBlockOrder, SingleBlockStep, arrivals, barrier_bytes, copies as copy_actions,
};
use crate::kernels::gpu::synchronization::{
    ProductAction, ProductBarrier, ProductRole, ProductSynchronization, StoreAction, SynchronizationEvent,
};
use crate::kernels::gpu::tmem::{Accumulation, TmemOperation};
use crate::kernels::gpu::{Error, Launch, LoopResources, MAXIMUM_COPY_GROUPS, Options, RowReduction};

/// The schedule of a whole kernel whose loops all run as product pipelines. It covers a chain of one or more loops that
/// share an invariant input, a running sum and the same tensor memory layout, together with the values that enter the
/// chain and the stores that follow it.
///
/// [`Plan::plan_product_pipeline`] builds the only instance and keeps it in the plan. Emission reads it in
/// [`Lowering::product_pipeline`].
pub(super) struct ProductPipeline {
    /// One flag per entry instruction. Only marked instructions run before the pipeline to supply captures and bounds.
    /// The pipeline itself replaces all others.
    setup: Vec<bool>,

    /// Invariant left-hand side input of the first projection, loaded once for all loops. `None` if
    /// the loops have no projection or if the projections are block-scaled, because [`ScaledProducts`] packs their
    /// inputs in shared memory.
    input: Option<Initializer>,

    /// Entry reference to the parameter that supplies the invariant input of the second projection. The computation
    /// threads pack it in shared memory once. `None` without a second projection or with block-scaled products.
    additional: Option<AtomId>,

    /// Initial sum, if the loops have an update. The final stores read it back when every loop is empty.
    sum: Option<Initializer>,

    /// Initial row scalars in the carry order of the first loop.
    initial: Vec<Initializer>,

    /// Loops in execution order, with at least one element. Each loop drains before the next one reuses its shared
    /// storage.
    loops: Vec<ProductLoop>,

    /// One tensor map for each strided matrix parameter, shared across all iterations and loops.
    matrices: Vec<MatrixCopy>,

    /// Stores that consume the final sum, the final row scalars and the final value of the induction variable.
    epilogue: Epilogue,
}

impl ProductPipeline {
    /// Plans the entire chain without committing any storage. Returns `None` if a loop cannot use the schedule or share
    /// the layout, or if a reader outside the chain needs an intermediate value.
    ///
    /// The kernel must meet all of the following requirements. On failure, [`Plan::product_fallback`] records the
    /// responsible instruction and the first unmet requirement. The other fields of `plan` do not change.
    ///
    ///   - **Entry Region:** It has no outputs and no ordered assertions, and all grid axes are parallel.
    ///   - **Products:** Every loop of the entry region has one or two projections, an update or both, as recognized by
    ///     [`MatrixPlan::pair`](crate::kernels::gpu::lowering::MatrixPlan::pair). A loop with block-scaled products
    ///     must be the only loop. Two row groups or prefix publication also require a single loop. They share
    ///     staged matrices, start the sum at zero and load the invariant input from a complete parameter window.
    ///   - **Stored Parameters:** Nothing else in the entry region uses a parameter that the loop stores, and the loop
    ///     stores every read-write parameter.
    ///   - **Copies:** The loop has at least two stages and a static bound of two or more iterations. Its own
    ///     [stage count](ryft_core::WhileOperation::pipeline_stages) overrides the kernel schedule. If neither
    ///     specifies a depth, the single-block implementation uses two stages.
    ///     [`plan_product_loop`] accepts every tile load and tile store of its body. The right-hand side inputs of the
    ///     products come directly from the loaded tiles. Loops that copy a matrix from the same parameter use the same
    ///     tile shape. If the sum spans several blocks, the loop stores no tiles.
    ///   - **Loop State:** Apart from the counter, the sum and the invariant inputs, the state holds unchanged scalars,
    ///     references and dimensions, or arrays of shape `[rows]` or `[rows, 1]` with one scalar per row. An unchanged
    ///     row array needs an [`Initializer`].
    ///   - **Chain:** Every loop uses the same invariant inputs, projection width and number of blocks per sum. Each
    ///     loop takes the sum and the row state from the previous one in the same order and is their only consumer.
    ///   - **Rows:** [`Rows::new`] can compute each row from the same row of the projections, the staged tiles and the
    ///     row state. The unrolled row operations of all loops stay within [`Options::maximum_instructions`].
    ///   - **Before and After:** Each value that enters the first loop has an [`Initializer`], and a sum that spans
    ///     several blocks starts at zero. The second invariant input is a complete parameter window. The instructions
    ///     after the last loop form an [`Epilogue`]. Every other entry instruction is read-only, contains no regions,
    ///     produces arrays with a single element and does not read a value that the pipeline keeps in registers or
    ///     tensor memory.
    ///
    /// # Parameters
    ///
    ///   - `plan`: Plan that supplies the placement of the products and receives the fallback reason.
    ///   - `kernel`: Kernel to match.
    ///   - `minimum_groups`: Smallest number of blocks that share the output columns of the sum. One requests a single
    ///     block, but a sum that does not fit in tensor memory still uses more.
    ///   - `options`: Compiler options that bound the work of the row computation and select the issue order.
    fn new<Extension: GpuExtension>(
        plan: &mut Plan,
        kernel: &VerifiedKernel<'_, Extension>,
        minimum_groups: usize,
        options: &Options,
    ) -> Option<Self> {
        let program = kernel.definition().body();
        let entry = program.entry_region_ref();
        let call = kernel.definition().operation();
        if !entry.output_ids().is_empty()
            || call.grid().axes().iter().any(|axis| axis.execution() != GridExecution::Parallel)
        {
            let index = entry.instructions().iter().position(|instruction| {
                matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::While(_)))
            })?;
            let id = InstructionId::new(entry.id(), index);
            plan.product_fallback = Some((id, "requires a parallel grid and an entry region without outputs"));
            return None;
        }

        // Only check the entry instructions here. Inside a loop, the copy planner can prove the full range of a scalar
        // index conversion and discharge its assertion.
        if let Some(index) = entry
            .instructions()
            .iter()
            .position(|instruction| instruction.operation().effects().classes().contains(EffectClass::OrderedAssertion))
        {
            let id = InstructionId::new(entry.id(), index);
            plan.product_fallback = Some((id, "cannot reorder an ordered assertion"));
            return None;
        }

        let starts = capture_starts(entry, None);
        let uses = atom_use_counts(entry);
        let mut setup = vec![true; entry.instructions().len()];
        let mut initialize = |atom, rows| {
            let value = Initializer::for_rows(kernel, atom, rows)?;
            for index in value.instructions() {
                setup[index] = false;
            }
            Some(value)
        };

        let mut loops = Vec::<ProductLoop>::new();
        let mut matrices = Vec::<MatrixCopy>::new();
        let mut invariant = None;
        let mut sum = None;
        let mut initial_sum = None;
        let mut state = Vec::new();
        let mut seeds = Vec::new();
        let mut work = 0usize;
        for (index, instruction) in entry.instructions().iter().enumerate() {
            let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else {
                continue;
            };

            let id = InstructionId::new(entry.id(), index);
            let stages = operation.pipeline_stages().map_or(plan.default_stages, |stages| stages.get());
            if stages < 2 {
                plan.product_fallback = Some((id, "requires at least two copy stages"));
                return None;
            }

            let body = entry.with_id(instruction.regions()[1]).ok()?;
            plan.product_fallback = Some((id, "requires compatible projections, updates and tensor memory placement"));
            let order = options.loop_schedule().single_block_order(id);
            let publication = order.filter(|order| order.prefix().is_some());
            let pair = if publication.is_some() {
                plan.matrix.pair_with_order(kernel, id, publication)?
            } else {
                plan.matrix.pair(kernel, id)?
            };

            let Some(pair) = pair.with_groups(minimum_groups, order) else {
                let update = pair.update().unwrap_or(pair.leader());
                plan.product_fallback =
                    Some((update, "cannot place the running sum in the requested number of blocks"));
                return None;
            };

            let layout = pair.layout();
            let prefix = order.and_then(SingleBlockOrder::prefix);
            if prefix.is_some() && (options.warp_layout().is_none() || !loops.is_empty()) {
                plan.product_fallback = Some((id, "prefix publication needs one loop and an explicit warp layout"));
                return None;
            }

            if layout.rows() == 256 && ((order.is_some() && prefix.is_none()) || !loops.is_empty()) {
                plan.product_fallback =
                    Some((id, "requires one 256-row loop with the default order or prefix publication"));
                return None;
            }

            let leader = pair.leader();

            if let Some(first) = loops.first()
                && (first.scaled.is_some() || pair.scale_layout().is_some())
            {
                plan.product_fallback = Some((id, "requires a single loop for block-scaled products"));
                return None;
            }

            // Each destination belongs to this loop alone. Another capture could move a read before the update,
            // and the final stores may assign its elements to different computation threads.
            if !owns_stored_parameters(kernel, id, &uses)? {
                plan.product_fallback = Some((leader, "a read-write parameter can change a staged input"));
                return None;
            }

            plan.product_fallback =
                Some((leader, "requires a bounded loop with aligned bulk copies or complete matrix windows"));

            let instructions = [pair.first(), pair.additional(), pair.update()];
            let tiles = instructions.map(|id| id.and_then(|id| plan.matrix.product_tile(id)));
            let swizzled = tiles
                .into_iter()
                .flatten()
                .filter(|tile| tile.swizzled())
                .map(|tile| tile.source())
                .collect::<Vec<_>>();
            let mut copies = plan_product_loop(kernel, id, stages, &starts, &swizzled, false)?;
            if publication.is_some() && copies.stages() != stages {
                plan.product_fallback = Some((id, "the requested input slots exceed the copy limit or the loop bound"));
                return None;
            }

            // Every block computes the complete projections, so a tile that a projection reads must keep its full
            // contraction. A tile that only the update reads can shrink to this block's output columns.
            let mut shared_update = false;
            if layout.groups() > 1 {
                let source = tiles[2]?.source();
                let load = copies.loads().iter().find(|load| load.output() == source)?;
                if !copies.stores().is_empty()
                    || load.matrix()?.shape() != [pair.width(), layout.groups() * layout.channels()]
                    || plan.parallel_count > i32::MAX as usize / layout.groups()
                {
                    return None;
                }

                shared_update = swizzled.iter().filter(|&&tile| tile == source).count() > 1;
                if !shared_update {
                    copies.partition_matrix(source, layout.channels())?;
                }
            }

            for matrix in copies.loads().iter().filter_map(|load| load.matrix()) {
                if let Some(existing) = matrices.iter().find(|copy| copy.input() == matrix.input()) {
                    if *existing != matrix {
                        return None;
                    }
                } else {
                    matrices.push(matrix);
                }
            }

            // The loops over iterations use signed 32-bit counters. The tensor issuer can take two extra steps to
            // release the last slots, so leave room for them.
            if copies.range().len() > i32::MAX as usize - 2 {
                return None;
            }

            let scaled = if pair.scale_layout().is_some() {
                plan.product_fallback = if copies.stages() != 2 {
                    Some((id, "block-scaled products require exactly two copy stages"))
                } else {
                    Some((leader, "requires compatible block-scaled inputs, scales and matrix layouts"))
                };
                Some(ScaledProducts::new(kernel, id, pair, &copies, &plan.matrix)?)
            } else {
                None
            };

            // Bind native matrices after narrowing the update transfer. Block-scaled projections can still feed an
            // ordinary update, whose matrix is then the only one that needs a copy slot here.
            let mut native = Vec::new();
            for (id, tile) in instructions.into_iter().zip(tiles) {
                if let Some(id) = id
                    && let Some(data_type) = plan.matrix.ordinary_input_type(id)
                {
                    let tile = tile?;
                    let offset = copies.load_offset(tile.source())?;
                    native.push((MatrixInput::new(tile, offset), data_type));
                }
            }

            // All mutable positions except the induction variable and the resident sum must hold one scalar per row.
            plan.product_fallback = Some((leader, "requires exclusive carries and independent rows"));
            let mut carries = Vec::new();
            let mut row_inputs = Vec::new();
            for (position, (&input, &output)) in body.input_ids().iter().zip(body.output_ids()).enumerate() {
                if Some(position) == pair.sum()
                    || position == copies.counter()
                    || Some(position) == pair.input()
                    || Some(position) == pair.additional_input()
                    || scaled.as_ref().is_some_and(|scaled| scaled.captures(position))
                {
                    continue;
                }

                let value = body.atoms()[input.index()].r#type();
                let array = match value.as_array_type() {
                    Ok(array) if array.rank() != 0 => array,
                    _ if input == output => continue,
                    _ => return None,
                };

                if !matches!(array.static_shape()?.dimensions(), [rows] | [rows, 1] if *rows == layout.rows()) {
                    return None;
                }

                if input == output {
                    row_inputs.push((position, initialize(instruction.inputs()[position], layout.rows())?));
                } else {
                    carries.push(position);
                }
            }

            let input = pair.input().filter(|_| scaled.is_none()).map(|position| instruction.inputs()[position]);
            let additional =
                pair.additional_input().filter(|_| scaled.is_none()).map(|position| instruction.inputs()[position]);
            let previous = pair.sum().map(|position| instruction.inputs()[position]);
            let incoming = carries.iter().map(|&position| instruction.inputs()[position]).collect::<Vec<_>>();

            // A drained loop may reuse the copy ring at a different depth. The tensor memory values remain live across
            // the drain, so the next loop must see exactly the same columns.
            let resident = (input, additional, layout);
            if loops.is_empty() {
                invariant = Some(resident);
                initial_sum = previous;
                seeds.extend(&incoming);
            } else if invariant != Some(resident) || sum != previous || incoming != state {
                return None;
            }

            if previous.iter().chain(&incoming).any(|input| uses[input.index()] != 1) {
                return None;
            }

            let products = [pair.first(), pair.additional()]
                .into_iter()
                .flatten()
                .map(|id| body.instructions()[id.index()].outputs()[0])
                .collect::<Vec<_>>();
            let mut left = pair.update().map(|id| body.instructions()[id.index()].inputs()[0]);
            if scaled.as_ref().is_some_and(ScaledProducts::has_update)
                && let Some(codes) = left
            {
                let quantize = program.producer(ValueId::new(body.id(), codes)).ok()??;
                left = Some(body.instructions()[quantize.index()].inputs()[0]);
            }

            // Only the tensor cores can read a swizzled input. Row computations need ordinary element order.
            let staged = copies
                .loads()
                .iter()
                .filter(|load| load.matrix().is_none())
                .map(|load| load.output().atom())
                .chain(copies.tables().map(|(_, entry)| entry))
                .chain(row_inputs.iter().map(|(position, _)| body.input_ids()[*position]))
                .collect::<Vec<_>>();
            let stored = copies.stores().iter().map(PipelineStore::value).collect::<Vec<_>>();
            if (prefix.is_some() || layout.rows() == 256) && (!staged.is_empty() || !stored.is_empty()) {
                return None;
            }

            let rows = Rows::new(body, pair.width(), products, left, pair.scale(), &carries, &staged, &stored)?;

            // The source limit accounts for each instruction once. Separately bound the scalar work introduced by
            // unrolling rows, including the widest possible rescale and final elementwise stores.
            work = work.checked_add(rows.work())?.checked_add(layout.channels() * 2)?;
            if work > options.maximum_instructions() {
                plan.product_fallback = Some((leader, "unrolling the row operations exceeds the work limit"));
                return None;
            }

            let schedule =
                SingleBlockStep::new(instructions, copies.stages(), layout.groups(), scaled.is_some(), order)
                    .inspect_err(|&failure| plan.product_fallback = Some(failure))
                    .ok()?;

            sum = pair.sum().map(|position| instruction.outputs()[position]);
            state = carries.iter().map(|&position| instruction.outputs()[position]).collect();
            loops.push(ProductLoop {
                paired: None,
                id,
                pair,
                schedule,
                native,
                scaled,
                copies,
                shared_update,
                reclaimed: None,
                carries,
                row_inputs,
                rows,
            });

            plan.product_fallback = Some((leader, "requires compatible loops, initial values and final stores"));
        }

        let last = loops.last()?;
        let (input, additional, layout) = invariant?;
        let publication = options.loop_schedule().single_block_order(last.id).filter(|order| order.prefix().is_some());
        let mut initialize = |atom| initialize(atom, layout.rows());
        let input = match input {
            Some(atom) => Some(initialize(atom)?),
            None => None,
        };

        if publication.is_some() || layout.rows() == 256 {
            input.as_ref()?.projection()?;
        }

        let additional = match additional {
            Some(atom) => Some(initialize(atom)?.parameter()?),
            None => None,
        };

        let initialize_with_update = publication.is_some_and(SingleBlockOrder::initialize_with_update);
        if initialize_with_update && initial_sum.is_none() {
            plan.product_fallback = Some((last.id, "the first update requires an initial zero sum"));
            return None;
        }

        let sum_initial = match initial_sum {
            Some(atom) => {
                let mut initial = initialize(atom)?;
                if (publication.is_some() || layout.rows() == 256) && !initial.is_zero() {
                    if initialize_with_update {
                        plan.product_fallback = Some((last.id, "the first update requires an initial zero sum"));
                    }

                    return None;
                }

                if layout.groups() > 1 {
                    initial.partition_sum(layout.channels())?;
                }

                Some(initial)
            }
            None => None,
        };

        let initial = seeds.iter().copied().map(initialize).collect::<Option<Vec<_>>>()?;
        state.push(entry.instructions()[last.id.index()].outputs()[last.copies.counter()]);
        let epilogue = Epilogue::new(kernel, sum, &state)?;
        let reads = loops.iter().filter_map(|step| step.scaled.as_ref()).flat_map(ScaledProducts::reads);
        for index in loops.iter().map(|step| step.id.index()).chain(epilogue.instructions()).chain(reads) {
            setup[index] = false;
        }

        let supplied = |id: InstructionId, position: usize| {
            let step = loops.iter().find(|step| step.id == id).unwrap();
            Some(position) == step.pair.input()
                || Some(position) == step.pair.additional_input()
                || step.scaled.as_ref().is_some_and(|scaled| scaled.captures(position))
                || Some(position) == step.pair.sum()
                || step.carries.contains(&position)
                || step.row_inputs.iter().any(|&(index, _)| position == index)
        };
        let ids = loops.iter().map(|step| step.id).collect::<Vec<_>>();
        if let Err(failure) = validate_setup(entry, &setup, &ids, supplied) {
            plan.product_fallback = Some(failure);
            return None;
        }

        if let Some(order) = publication {
            let staged = if order.stage_invariant() {
                plan.product_fallback = Some((
                    last.id,
                    "staging the invariant input requires complete read-only BF16 panels with 128 \
                     logical rows per group",
                ));

                let source = ValueId::new(entry.id(), input.as_ref()?.projection()?);
                Some(MatrixCopy::packed_input(kernel, source, layout.shared_suffix())?)
            } else {
                None
            };

            let seed = if order.seed_row_sum() {
                if options.row_reduction() != RowReduction::Eight {
                    plan.product_fallback =
                        Some((last.id, "seeding a row sum requires row reassociation with RowReduction::Eight"));
                    return None;
                }

                let body = entry.with_id(entry.instructions()[last.id.index()].regions()[1]).ok()?;
                let Some(seed) = last.rows.sum_seed(body) else {
                    plan.product_fallback =
                        Some((last.id, "seeding requires one independent scalar addend and a single-use F32 row sum"));
                    return None;
                };

                Some(seed)
            } else {
                None
            };

            plan.product_fallback = Some((
                last.id,
                "requires a BF16 paired projection, split update, independent input slots and normalized output",
            ));

            let paired = Paired::new(kernel, last, order, options.warp_layout()?, &epilogue, staged, seed)?;
            matrices.extend(staged);
            matrices.push(paired.matrix());
            loops[0].paired = Some(paired);
        }

        Some(Self { setup, input, additional, sum: sum_initial, initial, loops, matrices, epilogue })
    }

    /// A wide sum normally makes two blocks repeat the projections for disjoint output columns. Instead, split the rows
    /// when both complete matrices are already staged, both invariants have parameter windows, and no row state needs
    /// to be combined across the blocks.
    fn can_partition_rows(&self) -> bool {
        let [step] = self.loops.as_slice() else { return false };
        let layout = step.pair.layout();
        let channels = layout.channels();
        let width = step.pair.width();
        let contraction = layout.groups() * channels;
        self.input.as_ref().and_then(Initializer::parameter).is_some()
            && self.additional.is_some()
            && self.sum.as_ref().is_some_and(Initializer::is_zero)
            && self.initial.is_empty()
            && self.epilogue.direct_matrix()
            && step.pair.data_type() == DataType::BF16
            && step.pair.scale().is_none()
            // The update-first schedule needs two stages. Use at least two strips per projection to amortize the shared
            // stores of the transposed update input.
            && step.copies.stages() == 2
            && width >= 32
            && width.is_multiple_of(16)
            && step.scaled.is_none()
            && step.carries.is_empty()
            && step.shared_update
            && step.paired.is_none()
            && step.copies.stores().is_empty()
            && layout.groups() == 2
            && layout.rows() == 128
            && channels.is_multiple_of(64)
            && layout.stride() == 2 * width
            && layout.stride() <= 128
            && layout.shared_suffix() > 0
            && layout.invariant_columns() > 0
            && layout.shared_suffix() + 2 * layout.invariant_columns() == contraction
            && step.native.len() == 3
            && step.native.iter().enumerate().all(|(i, (matrix, data_type))| {
                let tile = matrix.layout();
                *data_type == DataType::BF16
                    && tile.swizzled()
                    && tile.contiguous_columns() == (i == 2)
                    && tile.contraction() == if i == 2 { width } else { contraction }
            })
    }

    /// Returns whether the ordinary lowering must emit the entry instruction at `index` before the first loop. The
    /// pipeline replaces every other entry instruction.
    pub(super) fn setup(&self, index: usize) -> bool {
        self.setup[index]
    }

    /// Returns one transfer for each parameter that the copy issuer reads as a swizzled matrix. The host entry point
    /// builds one TMA descriptor for each of them, and all loops share it.
    pub(super) fn matrices(&self) -> &[MatrixCopy] {
        &self.matrices
    }

    /// Only the staged path transfers the entire invariant operand in the input issuer. A second loop or an extra panel
    /// would introduce readers outside the paired proof.
    pub(super) fn can_progress_independently(&self) -> bool {
        matches!(&self.loops[..], [step] if step.paired.as_ref().is_some_and(|plan| plan.stages_invariant())
            && step.scaled.is_none() && self.additional.is_none())
    }

    /// Number of independently released output panels. The default shares one global completion.
    pub(super) fn output_panel_releases(&self) -> Option<usize> {
        self.loops.first()?.paired.as_ref()?.output_panel_releases()
    }

    /// Returns the largest number of copy slots used by any loop in the chain.
    pub(super) fn stages(&self) -> usize {
        self.loops.iter().map(|step| step.copies.stages()).max().unwrap()
    }

    /// Describes issue order and output partitioning in loop order for the compiler report.
    pub(super) fn description(&self) -> String {
        if let Some(paired) = &self.loops[0].paired {
            return paired.description();
        }

        let steps = self
            .loops
            .iter()
            .map(|step| {
                let layout = step.pair.layout();
                if layout.rows() == 256 {
                    let order = if step.pair.double_buffers_rows() {
                        "project both groups before updating either"
                    } else {
                        "alternating projection and update"
                    };

                    return format!("2 × 128 rows, {} channels, {}", layout.channels(), order);
                }

                let order = step.schedule.description();
                if step.reclaimed.is_some() {
                    return format!("2 × 64 rows, {} channels per block, {}", 2 * layout.channels(), order);
                }

                format!("{} × {} channels, {}", layout.groups(), layout.channels(), order)
            })
            .collect::<Vec<_>>();

        let warps = self.loops[0].pair.layout().rows() / 32;
        format!("{} computation warps, 1 matrix warp, 1 copy warp, {}", warps, steps.join(", "))
    }

    /// Describes the physical owners and barrier initialization in the order of the copy rings.
    pub(super) fn participants(&self) -> String {
        if let Some(paired) = &self.loops[0].paired {
            return paired.participants();
        }

        let first = &self.loops[0];
        let roles = first.roles();
        let [rows, copy] = [roles.issuers().start, roles.copy_issuer()];
        let matrix = if rows == 256 {
            format!("one elected thread of warp {}", rows / 32)
        } else if first.matrix_participants() == Participants::ProductWarp {
            format!("thread {} with scale copies by the same thread and tile packing by warp {}", rows, rows / 32)
        } else {
            format!("thread {rows}")
        };

        let arrivals = self.loops.iter().map(|step| step.arrivals().collect::<Vec<_>>()).collect::<Vec<_>>();

        format!(
            "rows and accumulator readout by threads 0..{rows}, products by {matrix}, bulk tile \
             copies by thread {copy}, arrivals for initial, inputs, projections, rows, releases \
             and scales in slot order {arrivals:?}"
        )
    }

    /// Reports the tensor memory layout shared by the chain and the byte range of each loop's barriers. Shared
    /// addresses include the offset that [`SharedMemory`] chooses for the copy ring after alignment.
    pub(super) fn placement(&self, offset: usize) -> String {
        let pair = self.loops[0].pair;
        let layout = pair.layout();
        let columns = layout.columns();
        let storage = if pair.scale_layout().is_some() { "scales" } else { "invariant input" };
        let sum = layout.sum_start()..layout.sum_start() + layout.sum_columns();
        let slots = (0..layout.slots()).map(|slot| layout.intermediate(slot)).collect::<Vec<_>>();
        let input = layout.invariant()..layout.invariant() + layout.invariant_columns();
        let input =
            if let Some([invariant, output, handoffs]) = self.loops[0].paired.as_ref().and_then(|plan| plan.pins()) {
                format!(
                    "invariant input at shared byte {invariant}, staged output at byte {output}, row \
                     handoffs at byte {handoffs}"
                )
            } else if let Some(range) = &self.loops[0].reclaimed {
                let start = offset + range.start;
                let stride = self.loops[0].copies.slot_bytes();
                format!(
                    "interleaved halves, packed update at shared byte {start} with stride {stride}, \
                     invariant prefix at {input:?}"
                )
            } else if layout.shared_suffix() > 0 && input.is_empty() {
                "invariant input in shared memory".to_owned()
            } else {
                format!("{storage} at {input:?}")
            };

        let barriers = self
            .loops
            .iter()
            .map(|step| {
                let bytes = step.barriers();
                let offset = step.paired.as_ref().and_then(|plan| plan.pins()).map_or(offset, |pins| pins[2]);
                offset + bytes.start..offset + bytes.end
            })
            .collect::<Vec<_>>();

        format!(
            "{columns} tensor columns, sum at {sum:?}, intermediate slots at {slots:?}, {input}, \
             copy ring at byte {offset}, completion bytes {barriers:?}",
        )
    }

    /// Returns the resources of each loop in the chain for the compiler report, keyed by the loop's body region. The
    /// shared bytes cover the copy ring, the barriers and the packed invariant inputs before alignment. Loops that
    /// share this storage each report it in full.
    pub(super) fn resources(&self) -> impl Iterator<Item = (RegionId, LoopResources)> {
        self.loops.iter().map(|step| {
            let layout = step.pair.layout();
            let usage = LoopResources {
                stages: step.copies.stages(),
                matrix_groups: 0,
                shared_bytes: step.bytes()
                    + step.shared_elements().iter().sum::<usize>() * (step.pair.data_type().bit_width() / 8),
                columns: layout.columns(),
            };
            (step.pair.leader().region(), usage)
        })
    }

    /// Returns the products of the loop that contains the matrix instruction `id`, or `None` if `id` is not one of the
    /// projections or updates of this pipeline.
    pub(super) fn pair(&self, id: InstructionId) -> Option<Pair> {
        self.loops
            .iter()
            .map(|step| step.pair)
            .find(|pair| [pair.first(), pair.additional(), pair.update()].contains(&Some(id)))
    }

    /// Lays out shared memory for the whole kernel without committing the layout to the plan.
    ///
    /// On entry, `storage` holds the arrays of the setup instructions. This function appends an entry for each physical
    /// [`slot`] that emission looks up by name. The copy ring and its barriers form one final byte buffer without an
    /// entry in `storage`. When publication has explicit offsets, `slot(3)` holds the staged output and `slot(4)` the
    /// row scalars and barriers. Only inputs then remain in the final buffer. All loops use this buffer in turn, so it
    /// has the size of the largest one. With `S` ring
    /// slots the buffers are as follows, in declaration order. [`SharedMemory::with_pins`] places the most strictly
    /// aligned buffers first, so the copy ring can start at byte zero.
    ///
    /// ```text
    /// ┌──────────────┬────────────┬─────────────┬─────────────┬─────────────┬──────────┐
    /// │ setup        │ `slot(0)`  │ `slot(1)`   │ `slot(2)`   │ copy ring   │ barriers │
    /// │ values       │ allocation │ second      │ suffix of   │ S slots     │ 5 + 2 S  │
    /// │              │ address    │ invariant   │ the first   │             │          │
    /// └──────────────┴────────────┴─────────────┴─────────────┴─────────────┴──────────┘
    /// ```
    ///
    /// The allocation address is the 32-bit address that the tensor memory allocator returns. The two packed inputs are
    /// present only when the tensor layout places them in shared memory. With block-scaled products the final buffer
    /// continues with the packed inputs of [`ScaledProducts`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::SharedMemory`] if the layout needs more than `maximum` bytes and [`Error::Invalid`] if the
    /// requested offset of the ring would misalign a transfer.
    fn shared_memory(
        &self,
        storage: &mut Vec<(ValueId, ArrayType)>,
        maximum: usize,
        offset: Option<usize>,
    ) -> Result<SharedMemory, Error> {
        storage.push((slot(0), ArrayType::scalar(DataType::U32)));
        let mut buffers = storage.iter().map(|(_, array)| (array.clone(), 16)).collect::<Vec<_>>();

        // The packed inputs stay live across every rotation of the ring.
        let first = &self.loops[0];
        for (index, elements) in first.shared_elements().into_iter().enumerate() {
            if elements != 0 {
                let array = ArrayType::new_static(first.pair.data_type(), [elements]);
                storage.push((slot(index + 1), array.clone()));
                let staged = index == 1 && first.paired.as_ref().is_some_and(|plan| plan.stages_invariant());
                buffers.push((array, if staged { MATRIX_ALIGNMENT } else { 256 }));
            }
        }

        let alignment = if !self.matrices.is_empty() {
            MATRIX_ALIGNMENT
        } else if first.scaled.is_some() {
            256
        } else {
            16
        };

        let mut pins = Vec::new();
        let bytes = if let Some(plan) = &first.paired
            && let Some([invariant, output, handoffs]) = plan.pins()
        {
            // The first projection's invariant always occupies the last buffer above.
            debug_assert_eq!(storage.last().unwrap().0, slot(2));
            pins.push((storage.len() - 1, invariant));
            for (index, offset, size, alignment) in
                [(3, output, plan.output_bytes(), MATRIX_ALIGNMENT), (4, handoffs, plan.barriers().end, 16)]
            {
                pins.push((storage.len(), offset));
                let array = ArrayType::new_static(DataType::U8, [size]);
                storage.push((slot(index), array.clone()));
                buffers.push((array, alignment));
            }
            plan.ring_bytes()
        } else {
            self.loops.iter().map(ProductLoop::bytes).max().unwrap()
        };

        buffers.push((ArrayType::new_static(DataType::U8, [bytes]), alignment));
        pins.extend(offset.map(|offset| (storage.len(), offset)));

        SharedMemory::with_pins(buffers, maximum, &[], &pins)
    }
}

/// One loop of a [`ProductPipeline`], with its own tile shapes, number of iterations, ring depth and row computations.
///
/// The copy ring of the loop has one slot per stage, and iteration `i` uses slot `i % stages`. A slot holds all tiles
/// of one iteration in the order of [`Pipeline::loads`], followed by one 32-bit word per index table entry. The loop's
/// barrier arrays follow the ring. A single group of rows uses intermediate slot `i % 2`, independently of the
/// ring depth. With two groups, each owns a slot and can alternate between its halves.
struct ProductLoop {
    /// Separate row correction and prefix publication for a single paired projection and update.
    paired: Option<Paired>,

    /// Entry instruction that owns the condition and body regions.
    id: InstructionId,

    /// Matrix instructions and their disjoint tensor memory columns.
    pair: Pair,

    /// Matrix work of one step and the order in which the row warps acquire their inputs.
    schedule: SingleBlockStep,

    /// Right-hand side matrices read directly by ordinary products, in projection order followed by the update.
    native: Vec<(MatrixInput, DataType)>,

    /// Shared matrices and scale groups for block-scaled products, or `None` for ordinary products.
    scaled: Option<ScaledProducts>,

    /// Input transfers and the counter range over which they can be issued.
    copies: Pipeline,

    /// Whether the update reads this block's columns out of a complete tile that a projection also reads. If not, the
    /// copy issuer transfers only those columns, or the sum has a single block. In both cases the update reads its
    /// whole tile.
    shared_update: bool,

    /// Byte range of the packed update within a retired projection input. With this placement both channel halves
    /// occupy the same columns, alternating every 16 tensor lanes.
    reclaimed: Option<Range<usize>>,

    /// Loop state positions occupied by row scalars that change in each iteration, excluding the sum and counter.
    carries: Vec<usize>,

    /// Loop state position and value of each read-only array that supplies one scalar per row for every iteration of
    /// this loop.
    row_inputs: Vec<(usize, Initializer)>,

    /// Register layout and computations for one row between the projections and the update.
    rows: Rows,
}

impl ProductLoop {
    /// Returns the roles that the placement of the products requires without an explicit warp layout.
    fn roles(&self) -> ProductRoles {
        ProductRoles::separate(AccumulatorStorage::TensorMemory, self.pair.layout().rows() as u32)
    }

    /// One warp packs the block-scaled products or elects a single issuer for two groups of rows.
    fn matrix_participants(&self) -> Participants {
        if self.scaled.is_some() || self.pair.layout().rows() == 256 {
            Participants::ProductWarp
        } else {
            Participants::TensorIssuer
        }
    }

    /// Returns the number of additional barriers reserved for block scale transfers.
    fn scale_barriers(&self) -> usize {
        self.scaled.as_ref().map_or(0, |scaled| scaled.barriers().len())
    }

    /// Returns the arrival count for each barrier in physical order.
    fn arrivals(&self) -> impl Iterator<Item = usize> {
        if let Some(paired) = &self.paired {
            return paired.arrivals().into_iter();
        }
        arrivals(&self.roles(), self.copies.stages(), self.scale_barriers()).collect::<Vec<_>>().into_iter()
    }

    /// Returns completion bytes relative to the handoff allocation, or to the copy ring if they share storage.
    fn barriers(&self) -> Range<usize> {
        if let Some(paired) = &self.paired {
            return paired.barriers();
        }
        let copies = &self.copies;
        barrier_bytes(copies.stages(), copies.slot_bytes(), copies.payload_bytes(), self.scale_barriers())
    }

    /// Interleaving splits both invariant windows across two blocks.
    fn shared_elements(&self) -> [usize; 2] {
        let elements = self.pair.layout().shared_elements();
        if self.reclaimed.is_some() { elements.map(|count| count / 2) } else { elements }
    }

    /// A swizzled load cannot feed ordinary row arithmetic. Both projections commit together and the update is the sole
    /// remaining matrix reader. Retire only a whole, private projection input that does not feed that reader. Pipeline
    /// loads occupy consecutive disjoint ranges.
    fn reclaim_projection(&self) -> Option<Range<usize>> {
        let [(first, _), (second, _), (update, _)] = self.native.as_slice() else { return None };

        let extent = |matrix: &MatrixInput| {
            let source = matrix.layout().source();
            let load = self.copies.loads().iter().find(|load| load.output() == source)?;
            let offset = self.copies.load_offset(source)?;
            if matrix.data() != offset || load.matrix()?.bytes() != load.bytes() {
                return None;
            }
            Some(offset..offset.checked_add(load.bytes())?)
        };

        let live = extent(update)?;
        let retired = match (extent(first)?, extent(second)?) {
            (a, b) if a == live && b != live => b,
            (a, b) if b == live && a != live => a,
            _ => return None,
        };
        let packed = 64 * self.pair.width() * (self.pair.data_type().bit_width() / 8);

        ProductSynchronization::reclaim(
            retired,
            live,
            packed,
            self.copies.slot_bytes(),
            self.copies.payload_bytes(),
            self.copies.stages(),
            self.barriers().start,
        )
    }

    /// Returns the size in bytes of the copy ring and the barrier arrays that follow it. For block-scaled products this
    /// also covers the packed inputs after the barriers.
    fn bytes(&self) -> usize {
        match &self.scaled {
            Some(scaled) => scaled.bytes(),
            None => {
                let mut bytes = self.barriers().end;
                if let Some(plan) = &self.paired
                    && plan.pins().is_some()
                {
                    bytes += plan.ring_bytes() + plan.output_bytes();
                }
                bytes
            }
        }
    }
}

/// Checks that the entry instructions marked in `setup` can run before all loops of a product schedule and that they
/// supply every value that the loops capture. Otherwise, returns the responsible instruction and the unmet requirement.
///
/// # Parameters
///
///   - `entry`: Entry region of the kernel.
///   - `setup`: One flag per entry instruction.
///   - `loops`: Loops that the schedule replaces, in execution order.
///   - `supplied`: Returns whether the schedule itself supplies the input of a loop at a position, e.g., because it
///     keeps the value in registers or tensor memory.
pub(super) fn validate_setup<Extension: GpuExtension>(
    entry: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    setup: &[bool],
    loops: &[InstructionId],
    supplied: impl Fn(InstructionId, usize) -> bool,
) -> Result<(), (InstructionId, &'static str)> {
    // Never materialize a snapshot of a resident value. Setup cannot consume one, even indirectly through an
    // unchanged loop output. All captures except the known resident positions must be available before issue.
    let mut available = vec![false; entry.atoms().len()];

    for input in entry.input_ids() {
        available[input.index()] = true;
    }

    for (index, atom) in entry.atoms().iter().enumerate() {
        if let Atom::Constant(value) = atom {
            available[index] = !matches!(value, ArrayIrValue::Array(value) if value.r#type().rank() != 0);
        }
    }

    for (index, instruction) in entry.instructions().iter().enumerate() {
        if !setup[index] {
            continue;
        }

        let id = InstructionId::new(entry.id(), index);
        if !read_only(instruction.operation())
            || !instruction.regions().is_empty()
            || instruction.inputs().iter().any(|input| !available[input.index()])
        {
            return Err((id, "requires read-only setup independent of the resident values"));
        }

        for output in instruction.outputs() {
            let value = entry.atoms()[output.index()].r#type();
            if let ArrayIrType::Array(array) = value.as_ref()
                && array.element_count().ok().flatten() != Some(1)
            {
                return Err((id, "requires single-element arrays during setup"));
            }

            available[output.index()] = true;
        }
    }

    for &id in loops {
        for (position, input) in entry.instructions()[id.index()].inputs().iter().enumerate() {
            if !available[input.index()] && !supplied(id, position) {
                return Err((id, "requires all nonresident captures before issue"));
            }
        }
    }

    Ok(())
}

/// Returns whether each parameter that the tile stores of a loop write belongs to this loop alone and no other
/// parameter is both read and written. A staged tile can then run ahead of the stores, because nothing else in the
/// kernel can change or observe it.
pub(super) fn owns_stored_parameters<Extension: GpuExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
    uses: &[usize],
) -> Option<bool> {
    let entry = kernel.definition().body().entry_region_ref();
    let instruction = &entry.instructions()[id.index()];
    let body = entry.with_id(instruction.regions()[1]).ok()?;
    let stored = body
        .instructions()
        .iter()
        .filter(|instruction| matches!(instruction.operation(), KernelOperation::TileStore(_)))
        .filter_map(|store| {
            let position = body.input_ids().iter().position(|input| *input == store.inputs()[0])?;
            source_parameter(kernel.definition(), ValueId::new(entry.id(), instruction.inputs()[position]))
        })
        .collect::<Vec<_>>();
    let exclusive = stored.iter().all(|&index| uses[entry.input_ids()[index].index()] == 1)
        && kernel.definition().operation().parameters().iter().enumerate().all(|(index, parameter)| {
            parameter.access() != KernelParameterAccess::ReadWrite || stored.contains(&index)
        });
    Some(exclusive)
}

impl Plan {
    /// Fused addition is confined to final expressions evaluated by paired row owners.
    pub(crate) fn can_fuse_log_add(&self) -> bool {
        self.entry.pipeline().is_some_and(|pipeline| {
            pipeline.loops.iter().any(|step| step.paired.is_some()) && pipeline.epilogue.can_fuse_log_add()
        })
    }

    /// Only prefix publication retains the absolute column of every pair in a split row.
    pub(crate) fn can_mix_exp2(&self) -> bool {
        self.entry
            .pipeline()
            .is_some_and(|pipeline| pipeline.loops.iter().any(|step| step.paired.is_some() && step.rows.can_mix_exp2()))
    }

    /// Whether the selected dual pipeline can use a shift already expressed in base two.
    pub(crate) fn has_base_two_shift(&self) -> bool {
        self.entry.dual().is_some_and(|products| products.has_base_two_shift())
    }

    /// Reports only row computations selected by the verified pipeline.
    pub(crate) fn can_fuse_differences(&self) -> bool {
        self.entry.dual().is_some_and(|products| products.can_fuse_differences())
            || self
                .entry
                .pipeline()
                .is_some_and(|pipeline| pipeline.loops.iter().any(|step| step.rows.can_fuse_differences()))
            || self.registers().is_some_and(|pipeline| pipeline.rows().can_fuse_differences())
    }

    /// Returns whether the selected pipeline computes a row reduction that can use independent accumulators.
    pub(crate) fn can_reassociate_rows(&self, order: RowReduction) -> bool {
        let registers = self.registers().is_some_and(|pipeline| pipeline.rows().can_reassociate());
        registers && order == RowReduction::Eight
            || self.entry.pipeline().is_some_and(|pipeline| {
                pipeline.loops.iter().any(|step| {
                    step.rows.can_reassociate()
                        && match order {
                            RowReduction::Ordered => false,
                            RowReduction::Four => step.paired.is_none(),
                            RowReduction::Eight => true,
                        }
                })
            })
    }

    /// Whether the selected product pipeline explicitly normalizes by a reciprocal.
    pub(crate) fn has_row_reciprocal(&self) -> bool {
        self.entry.pipeline().is_some_and(|pipeline| pipeline.epilogue.has_row_reciprocal())
            || self.registers().is_some_and(|pipeline| pipeline.epilogue().has_row_reciprocal())
    }

    /// Replaces the ordinary schedule with a product pipeline if the kernel qualifies. [`ProductPipeline::new`] lists
    /// the requirements, and [`Plan::pairs_products`] tells whether the replacement took place.
    ///
    /// The first attempt keeps the complete sum in one block, unless the sum is too wide for tensor memory. If the
    /// layout does not fit in shared memory, each further attempt doubles the number of blocks that own disjoint output
    /// columns of the sum, as long as that can shrink a transfer or the suffix of the first invariant input. Each block
    /// repeats both projections unless two 64-row blocks can divide the rows instead. Two groups of 128 rows cannot
    /// partition their sum. They can instead free shared memory by keeping the invariant input in tensor memory and
    /// using one projection per group.
    ///
    /// On success, this function replaces the storage, the shared memory layout, the instruction scratch and the copy
    /// pipelines of the ordinary plan. It also records how each tile load runs ahead and multiplies the number of
    /// parallel programs by the number of blocks per sum.
    ///
    /// The whole chain, including the live captures and the final stores, has to use the same allocation. On a miss,
    /// [`Plan::product_fallback`] identifies the instruction and the unmet requirement. [`Plan::new`] uses that
    /// diagnostic to reject a required pipeline or explain why automatic selection chose ordinary lowering.
    ///
    /// # Parameters
    ///
    ///   - `kernel`: Kernel that the ordinary planning steps have already placed.
    ///   - `maximum`: Largest number of shared memory bytes that the block may use.
    ///   - `options`: Compiler options that bound the work of the row computation and select the issue order.
    pub(super) fn plan_product_pipeline<Extension: GpuExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        maximum: usize,
        options: &Options,
    ) -> Result<(), Error> {
        let entry = kernel.definition().body().entry_region_ref();
        let mut minimum_groups = 1;
        let mut storage = Vec::new();
        let (products, shared_memory) = loop {
            let Some(mut products) = ProductPipeline::new(self, kernel, minimum_groups, options) else {
                return Ok(());
            };

            let id = products.loops[0].id;
            let pair = products.loops[0].pair;
            let layout = pair.layout();
            let order = options.loop_schedule().single_block_order(id);
            let offset = order.and_then(SingleBlockOrder::copy_ring);
            let fixed = order.is_some_and(SingleBlockOrder::has_fixed_partition);
            if self.tma_copies.len() + products.matrices.len() > descriptor_capacity(self.buffer_types.len()) {
                self.product_fallback =
                    Some((pair.leader(), "the matrix descriptors exceed the kernel parameter limit"));
                return Ok(());
            }

            // Split the first input only when a non-empty prefix fits in tensor memory. With two groups of
            // rows the entire input may be in shared memory. The planner already required a complete parameter
            // in that case. For other sources, retry with a smaller sum to free more columns.
            minimum_groups = 2 * layout.groups();
            if layout.shared_suffix() > 0 && layout.invariant_columns() != 0 {
                let input = products.input.as_mut().unwrap();
                if input.keep_prefix(2 * layout.invariant_columns()).is_none() {
                    continue;
                }
            }

            storage.clear();
            for (index, instruction) in entry.instructions().iter().enumerate() {
                if products.setup(index) {
                    for &atom in instruction.outputs() {
                        let id = ValueId::new(entry.id(), atom);
                        if let Ok(index) = self.storage.binary_search_by_key(&id, |(id, _)| *id) {
                            storage.push(self.storage[index].clone());
                        }
                    }
                }
            }

            // A second projection per row group displaces the invariant input. If its shared copy does not fit beside
            // the ring, keep the original tensor memory placement.
            if let Some(buffered) = pair.with_double_buffered_rows() {
                let captures = storage.len();
                products.loops[0].pair = buffered;
                match products.shared_memory(&mut storage, maximum, offset) {
                    Ok(layout) => break (products, layout),
                    Err(Error::SharedMemory { .. }) => {
                        storage.truncate(captures);
                        products.loops[0].pair = pair;
                    }
                    Err(error) => return Err(error),
                }
            }

            let captures = storage.len();
            let mut placement = products.shared_memory(&mut storage, maximum, offset);
            if matches!(placement, Err(Error::SharedMemory { .. }))
                && matches!(options.loop_schedule(), crate::kernels::gpu::scheduling::LoopSchedule::Auto)
                && options.warp_layout().is_none()
                && products.can_partition_rows()
                && let Some(range) = products.loops[0].reclaim_projection()
            {
                // A smaller channel partition would repeat both projections in even more blocks. First try splitting
                // their invariant rows with the same number of blocks.
                storage.truncate(captures);
                products.loops[0].reclaimed = Some(range);
                placement = products.shared_memory(&mut storage, maximum, offset);
            }

            match placement {
                Ok(layout) => break (products, layout),
                Err(Error::SharedMemory { .. })
                    if !fixed
                        && pair.can_partition()
                        && (layout.shared_suffix() > 0 || products.loops.iter().any(|step| !step.shared_update)) =>
                {
                    // Only a dedicated transfer or the shared suffix can shrink with the next partition.
                }
                Err(error)
                    if offset.is_some()
                        || products.loops[0].paired.as_ref().is_some_and(|plan| plan.pins().is_some()) =>
                {
                    return Err(error.at_instruction(id, entry.instructions()[id.index()].provenance()));
                }
                Err(Error::SharedMemory { .. }) => {
                    self.product_fallback = if fixed {
                        Some((pair.update().unwrap(), "the requested partition exceeds the shared memory budget"))
                    } else {
                        Some((pair.leader(), "the complete copy ring exceeds the shared memory budget"))
                    };
                    return Ok(());
                }
                Err(error) => return Err(error),
            }
        };

        let layout = products.loops[0].pair.layout();
        if let Some(paired) = &products.loops[0].paired {
            paired.validate()?;
            self.apply_warp_layout(paired.layout());
        } else if layout.rows() == 256 {
            self.launch.threads_per_block = products.loops[0].roles().threads();
        }

        if layout.groups() > 1 {
            self.parallel_count *= layout.groups();
            self.channel_groups = Some((layout.groups(), layout.channels()));
        }

        self.storage = storage;
        self.pipeline_barriers = Some(self.storage.len());
        self.shared_memory = shared_memory;

        self.instruction_scratch.clear();
        self.pipelines.clear();

        for step in &products.loops {
            for (table, _) in step.copies.tables() {
                self.pipeline_loads.insert(table, LoopLoad::Index);
            }

            for load in step.copies.loads() {
                let kind = if load.matrix().is_some() { LoopLoad::Matrix } else { LoopLoad::Prefetched };
                self.pipeline_loads.insert(load.instruction(), kind);
            }
        }

        self.entry = EntrySchedule::Pipeline(Box::new(products));
        self.product_fallback = None;

        Ok(())
    }
}

/// A loop of explicit tensor memory products that reads both inputs from a ring of shared memory slots.
///
/// The [module documentation](self) shows how the loop overlaps its copies and products. [`Plan::plan_product_ring`]
/// recognizes the loop and [`Lowering::product_ring`] emits it.
#[derive(Copy, Clone)]
pub(super) struct ProductRing {
    /// The only product in the loop body.
    product: InstructionId,

    /// Commit and wait of the product in the loop body. The emitted loop commits and waits for each slot instead, and
    /// it performs these two instructions once after the last iteration.
    completion: [InstructionId; 2],

    /// Loads, product, commit and wait before the loop that compute the same product as an iteration before the first
    /// one would. The ring then starts one iteration earlier and none of these instructions are emitted.
    leading: Option<[InstructionId; 5]>,

    /// Comparison of the counter with zero that starts the sum inside the loop. The tensor issuer evaluates it instead
    /// of the copy issuer.
    predicate: Option<InstructionId>,

    /// Number of slots. Each slot holds both inputs of one iteration.
    stages: usize,
}

impl ProductRing {
    /// Checks that the loop at `id` only copies two tiles and accumulates their product in each iteration.
    ///
    /// Returns the ring with the loads of both inputs and the copies that replace them. Otherwise, returns the first
    /// requirement that the loop does not meet.
    ///
    /// # Parameters
    ///
    ///   - `id`: Loop whose body accumulates at least one explicit product.
    ///   - `requested`: Number of stages before clipping.
    ///   - `budget`: Shared memory budget for automatic selection, or `None` for a requested depth.
    ///   - `exclusive`: Whether the loop is the only caller of its body.
    fn new<Extension: GpuExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        launch: Launch,
        options: &Options,
        id: InstructionId,
        requested: usize,
        budget: Option<usize>,
        exclusive: bool,
    ) -> Result<(Self, [InstructionId; 2], [MatrixCopy; 2]), &'static str> {
        if !options.tma() {
            return Err("overlapping product copies require `tma`");
        }

        // The copies of both blocks credit the input barrier of cluster rank zero, which only one pair can use.
        if launch.programs_per_cluster() != 1 {
            return Err("overlapping product copies require one program per cluster");
        }

        // The issuers count their own iterations and never evaluate the predicate.
        let arena = kernel.definition().body();
        let body = arena.region_ref(arena.instruction(id).unwrap().regions()[1]).unwrap();
        let (counter, range) = match kernel.loop_bounds(id) {
            Some((counter, range, None))
                if array_type(body, body.input_ids()[counter]).data_type() == DataType::I64 =>
            {
                (counter, range)
            }
            _ => return Err("the loop has no constant range with an `I64` counter"),
        };

        if !exclusive {
            return Err("the loop body has another caller");
        }

        let instructions = body.instructions();
        if instructions.iter().any(|instruction| !instruction.regions().is_empty()) {
            return Err("the loop body contains a nested region");
        }

        let mut products = instructions.iter().enumerate().filter_map(|(index, instruction)| {
            let operation @ TmemOperation::Mma { left_in_tmem: false, .. } = tmem_operation(instruction)? else {
                return None;
            };
            Some((index, instruction, operation))
        });

        let (Some((index, instruction, operation)), None) = (products.next(), products.next()) else {
            return Err("the loop issues more than one product");
        };

        let product = InstructionId::new(body.id(), index);
        let uses = atom_use_counts(body);

        // The ring can start a sum on its first iteration but cannot restart it later. Only move the comparison
        // to the tensor issuer if the copy issuer does not need its result.
        let predicate = if operation.accumulation() == Some(Accumulation::Runtime) {
            let condition = instruction.inputs()[operation.destination_index() + 1];
            let reason = "the product decides at run time whether to accumulate";
            let id = arena.producer(ValueId::new(body.id(), condition)).unwrap().ok_or(reason)?;
            let comparison = &instructions[id.index()];
            if range.start != 0
                || uses[condition.index()] != 1
                || !matches!(
                    comparison.operation(),
                    KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Compare(compare)))
                        if compare.direction() == ComparisonDirection::GreaterThan
                )
                || comparison.inputs()[0] != body.input_ids()[counter]
                || array_literal(kernel.definition(), ValueId::new(body.id(), comparison.inputs()[1]))
                    .and_then(|value| value.concretize().ok())
                    != Some(0i64)
            {
                return Err(reason);
            }
            Some(id)
        } else {
            None
        };

        let starts = capture_starts(body, Some((counter, range.clone())));
        let blocks = launch.blocks_per_cluster() as usize;
        let Some((loads, transfers)) = matrix_transfers(kernel, product, &starts, &uses, blocks) else {
            return Err(
                "the product needs 128 rows per block and inputs from tile loads that matrix copies can replace",
            );
        };

        let Some(completion @ [commit, wait]) = Self::completion(body, index) else {
            return Err("the product needs one commit and one wait in the same iteration");
        };

        // Only the final wait completes the sum, so nothing else in the body can use the accumulator.
        let accumulator = instruction.inputs()[operation.destination_index()];
        let mut carries = body.input_ids().iter().zip(body.output_ids()).enumerate();
        if uses[accumulator.index()] != 2 || !carries.clone().any(|(_, carry)| carry == (&accumulator, &accumulator)) {
            return Err("the loop reads or replaces the accumulator");
        }

        if carries.any(|(position, (input, output))| position != counter && input != output) {
            return Err("the loop updates another carry");
        }

        if options.loop_schedule().copy_stages(id).is_some() {
            return Err("the schedule selects a copy ring for this loop");
        }

        let choices = options.loop_schedule().ordinary_choices().cloned().unwrap_or_default();
        if choices.rows().keys().any(|row| row.region() == body.id()) {
            return Err("the schedule assigns warps inside the loop");
        }

        // Only the warp that issues the copies evaluates everything else. A block barrier in that code would deadlock,
        // so each value must stay in a register.
        let threads = launch.threads_per_block();
        let scalars =
            uniform_scalars(body, Some(counter), true, &HashSet::new(), &HashMap::new(), threads, choices.rows());
        let arrays = body
            .atoms()
            .iter()
            .any(|atom| matches!(atom.as_constant(), Some(ArrayIrValue::Array(array)) if array.r#type().rank() != 0));
        let native = [loads[0], loads[1], product, commit, wait];
        let arithmetic = instructions.iter().enumerate().all(|(index, instruction)| match instruction.operation() {
            operation if is_dimension_arithmetic(operation) => true,
            KernelOperation::Portable(ArrayIrOperation::Array(operation)) => {
                !matches!(operation, ArrayOperation::Reduce(_)) && scalars[instruction.outputs()[0].index()]
            }
            _ => native.contains(&InstructionId::new(body.id(), index)),
        });
        if arrays || !arithmetic {
            return Err("the loop contains work besides index arithmetic");
        }

        // Both issuers count the leading product as an iteration of their signed 32-bit loops.
        let leading = if range.start == 0 {
            None
        } else {
            Self::leading(kernel, id, (counter, range.start), product, loads, transfers, blocks)
        };
        let iterations = range.len() + usize::from(leading.is_some());
        if iterations > i32::MAX as usize {
            return Err("the product ring exceeds the signed 32-bit iteration limit");
        }

        // Three slots let the copy issuer get two products ahead. In a longer loop, try more slots if
        // each gets at least two turns. Count a peeled first issue exactly as one inside the loop. Placement
        // checks the remaining live storage and reports a fallback if even two slots do not fit.
        let requested = if let Some(bytes) = budget {
            let per_stage = transfers[0].bytes() + transfers[1].bytes();
            requested.min((iterations / 2).max(3)).min((bytes / per_stage).max(2))
        } else {
            requested
        };
        let stages = requested.min(MAXIMUM_COPY_GROUPS).min(iterations);
        if stages < 2 {
            return Err("fewer than two iterations can overlap");
        }

        Ok((Self { product, completion, leading, predicate, stages }, loads, transfers))
    }

    /// Returns the commit and the wait of the product at `index`, unless its token has other uses.
    fn completion<Extension: GpuExtension>(
        region: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        index: usize,
    ) -> Option<[InstructionId; 2]> {
        let instructions = region.instructions();
        let token = instructions[index].outputs()[0];
        let consumers = instructions
            .iter()
            .enumerate()
            .filter(|(_, instruction)| instruction.inputs().contains(&token))
            .map(|(index, instruction)| (InstructionId::new(region.id(), index), tmem_operation(instruction)))
            .collect::<Vec<_>>();
        match consumers[..] {
            [(commit, Some(TmemOperation::Commit)), (wait, Some(TmemOperation::Wait))] => Some([commit, wait]),
            _ => None,
        }
    }

    /// Finds the product before the loop at `id` that starts the sum with the tiles of the iteration before the first.
    ///
    /// Only array operations and dimension arithmetic can separate that product from the loop. Refer to
    /// [`Self::leading`](Self#structfield.leading) for the result.
    ///
    /// The ring evaluates the whole index arithmetic of the body for one more iteration. The product therefore
    /// qualifies only if the surrounding region computes the accumulator and the starts of both tiles with the same
    /// operations on the same element types, and if no conversion in the body can fail in that iteration.
    ///
    /// # Parameters
    ///
    ///   - `counter`: Position of the induction variable in the loop inputs and its first value.
    ///   - `product`: Product in the body of the loop, which must forward every input except the counter.
    ///   - `loads`: Loads of both inputs of `product`.
    ///   - `transfers`: Copies that replace `loads`.
    ///   - `blocks`: Number of blocks per cluster.
    fn leading<Extension: GpuExtension>(
        kernel: &VerifiedKernel<'_, Extension>,
        id: InstructionId,
        (counter, first): (usize, usize),
        product: InstructionId,
        loads: [InstructionId; 2],
        transfers: [MatrixCopy; 2],
        blocks: usize,
    ) -> Option<[InstructionId; 5]> {
        let arena = kernel.definition().body();
        let [body, region] = [arena.region_ref(product.region()).ok()?, arena.region_ref(id.region()).ok()?];
        let instructions = region.instructions();
        let index = instructions[..id.index()].iter().rposition(|instruction| {
            matches!(
                tmem_operation(instruction),
                Some(TmemOperation::Mma { accumulate: Accumulation::Constant(false), left_in_tmem: false })
            )
        })?;
        let [commit, wait] = Self::completion(region, index)?;
        let arithmetic = (index + 1..id.index()).all(|index| {
            [commit.index(), wait.index()].contains(&index)
                || matches!(instructions[index].operation(), KernelOperation::Portable(ArrayIrOperation::Array(_)))
                || is_dimension_arithmetic(instructions[index].operation())
        });

        // Equal copies read the same parameter with the same tile shape.
        let leader = InstructionId::new(region.id(), index);
        let starts = capture_starts(region, None);
        let ([left, right], copies) = matrix_transfers(kernel, leader, &starts, &atom_use_counts(region), blocks)?;
        if !arithmetic || copies != transfers {
            return None;
        }

        // Compare the accumulators and the starts of the tiles, which are inputs one and two of each load.
        let mut pairs = Vec::new();
        for (inner, outer, inputs) in [(product, leader, 2..3), (loads[0], left, 1..3), (loads[1], right, 1..3)] {
            let [inner, outer] = [&body.instructions()[inner.index()], &instructions[outer.index()]];
            pairs.extend(inputs.map(|input| (inner.inputs()[input], outer.inputs()[input])));
        }

        let iteration = first.checked_sub(1)?;
        let initial = instructions[id.index()].inputs();
        let [inner_constants, outer_constants] = [body, region]
            .map(|region| literals(region).into_iter().map(|start| start?.constant_value()).collect::<Vec<_>>());
        let mut visited = HashSet::new();
        while let Some((inner, outer)) = pairs.pop() {
            if !visited.insert((inner, outer)) {
                continue;
            }

            // The same operations can give different values for another element type, e.g., if only one result wraps.
            let [inner_type, outer_type] = [(body, inner), (region, outer)].map(|(region, atom)| {
                match region.atoms()[atom.index()].r#type().as_ref() {
                    ArrayIrType::Array(array) => Some(array.data_type()),
                    ArrayIrType::Dimension(_) | ArrayIrType::Reference(_) => None,
                }
            });
            if inner_type != outer_type {
                return None;
            }

            let position = body.input_ids().iter().position(|&input| input == inner);
            let constant = if position == Some(counter) { Some(iteration) } else { inner_constants[inner.index()] };
            let equal = match (constant, position) {
                (Some(_), _) => outer_constants[outer.index()] == constant,
                (None, Some(position)) => initial[position] == outer,
                (None, None) => {
                    let producers = [(body, inner), (region, outer)].map(|(region, atom)| {
                        region.instructions().iter().find(|instruction| instruction.outputs() == [atom])
                    });
                    let [Some(inner), Some(outer)] = producers else { return None };
                    pairs.extend(inner.inputs().iter().copied().zip(outer.inputs().iter().copied()));
                    match (inner.operation(), outer.operation()) {
                        (
                            KernelOperation::Portable(ArrayIrOperation::Array(inner)),
                            KernelOperation::Portable(ArrayIrOperation::Array(outer)),
                        ) => inner == outer,
                        (
                            KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(first)),
                            KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(second)),
                        ) => {
                            // A conversion traps outside its range, so the body must admit all values that can reach it.
                            let data_type = array_type(body, inner.inputs()[0]).data_type();
                            let admitted = first.input_extent_range(data_type)?;
                            let possible = second.input_extent_range(data_type)?;
                            admitted.contains(possible.start()) && admitted.contains(possible.end())
                        }
                        (first, second) => {
                            // Operations on dimensions with equal names differ only in the bounds and the identity of
                            // their results. A constant is the only one without inputs.
                            is_dimension_arithmetic(first)
                                && first.name() == second.name()
                                && !inner.inputs().is_empty()
                        }
                    }
                }
            };

            if !equal {
                return None;
            }
        }

        // The ring also evaluates conversions that lead to none of these inputs.
        body.instructions()
            .iter()
            .all(|instruction| {
                !matches!(instruction.operation(), KernelOperation::Portable(ArrayIrOperation::DimensionFromScalar(_)))
                    || visited.iter().any(|&(inner, _)| instruction.outputs() == [inner])
            })
            .then_some([left, right, leader, commit, wait])
    }

    /// Returns whether the first issue replaces the contents of the accumulator.
    pub(super) fn initializes(self) -> bool {
        self.leading.is_some() || self.predicate.is_some()
    }

    /// Returns the body of the loop.
    pub(super) fn body(self) -> RegionId {
        self.product.region()
    }

    /// Returns the only product in the loop body.
    pub(super) fn product(self) -> InstructionId {
        self.product
    }

    /// Returns the values of the induction variable in the ring if the loop covers `range`.
    pub(super) fn iterations(self, range: Range<usize>) -> Range<usize> {
        range.start - usize::from(self.leading.is_some())..range.end
    }

    /// Returns the number of slots.
    pub(super) fn stages(self) -> usize {
        self.stages
    }
}

impl Plan {
    /// Decides whether the loop at `id` overlaps its copies and products in a [`ProductRing`] and returns the answer.
    ///
    /// The function records the decision in [`Self::product_rings`] if the loop body accumulates an explicit product.
    /// It also reserves the tensor maps of a ring and marks its tile loads. Any other loop leaves the plan unchanged.
    ///
    /// # Parameters
    ///
    ///   - `id`: Loop to analyze.
    ///   - `requested`: Number of stages that the loop requests, which must be more than one.
    ///   - `exclusive`: Whether the loop is the only caller of its body.
    ///   - `capacity`: Number of pairs of tensor maps that fit in the kernel arguments.
    ///   - `budget`: Shared memory available to an inferred ring, before accounting for other live values.
    pub(super) fn plan_product_ring<Extension: GpuExtension>(
        &mut self,
        kernel: &VerifiedKernel<'_, Extension>,
        options: &Options,
        id: InstructionId,
        requested: usize,
        exclusive: bool,
        capacity: usize,
        budget: Option<usize>,
    ) -> bool {
        let arena = kernel.definition().body();
        let body = arena.region(arena.instruction(id).unwrap().regions()[1]).unwrap();
        if !body.instructions().iter().any(|instruction| {
            matches!(
                tmem_operation(instruction),
                Some(TmemOperation::Mma {
                    accumulate: Accumulation::Constant(true) | Accumulation::Runtime,
                    left_in_tmem: false
                })
            )
        }) {
            return false;
        }

        let ring = ProductRing::new(kernel, self.launch, options, id, requested, budget, exclusive).and_then(
            |(ring, loads, pair)| {
                // Products with the same tensor maps share their buffers, as [`Self::plan_matrix_transfers`] describes.
                let transfers = &mut self.matrix.transfers;
                if let Some(copies) = transfers.values_mut().find(|copies| **copies == pair) {
                    MatrixCopy::share(copies, pair);
                } else {
                    if transfers.len() >= capacity {
                        return Err("the matrix descriptors do not fit");
                    }
                    transfers.insert(ring.product, pair);
                }

                // The first two instructions of a leading product load the tiles of one more iteration.
                // The pipeline of an outer loop still has to copy those that the schedule names.
                let leading = ring.leading.into_iter().flat_map(|leading| leading.into_iter().take(2));
                let leading = leading.filter(|id| self.choices.loads().all(|(load, ..)| load != *id));
                let leading = leading.collect::<Vec<_>>();

                self.pipeline_loads.extend(loads.into_iter().chain(leading).map(|load| (load, LoopLoad::Matrix)));

                Ok(ring)
            },
        );

        let planned = ring.is_ok();
        self.product_rings.insert(id, ring);
        planned
    }

    /// Returns the ring of the loop whose body is `region`, if planning selected one.
    pub(super) fn product_ring(&self, region: RegionId) -> Option<ProductRing> {
        self.product_rings.values().flatten().copied().find(|ring| ring.body() == region)
    }

    /// Returns whether the loop whose body is `region` replaces the commit and the wait of each iteration with those of
    /// a [`ProductRing`].
    pub(crate) fn has_product_ring(&self, region: RegionId) -> bool {
        self.product_ring(region).is_some()
    }

    /// Returns whether a [`ProductRing`] computes the product of the instruction at `id`, which precedes its loop.
    pub(super) fn leads_product_ring(&self, id: InstructionId) -> bool {
        self.product_rings
            .values()
            .flatten()
            .any(|ring| ring.leading.is_some_and(|leading| leading.contains(&id)))
    }

    /// Gives the packing buffers of each ring one slot per stage and adds a buffer for its barriers, unless the
    /// barriers of a [product stream](Plan::stream) serve all rings.
    ///
    /// Another product with the same tensor maps can own the buffers or use only their first slot. Two rings that share
    /// the buffers never run at the same time, so the deeper one determines their size.
    pub(super) fn reserve_product_rings(&mut self) {
        let mut depths = HashMap::new();
        for ring in self.product_rings.values().flatten() {
            let owner = self.matrix.transports.get(&ring.product).copied().unwrap_or(ring.product);
            let depth = depths.entry(owner).or_insert(ring.stages);
            *depth = ring.stages.max(*depth);
        }

        for (id, buffers) in &mut self.instruction_scratch {
            let Some(&stages) = depths.get(id) else { continue };
            for buffer in buffers.iter_mut() {
                let count = buffer.static_shape().unwrap().dimensions()[0];
                *buffer = ArrayType::new_static(buffer.data_type(), [stages * count]);
            }
            if self.stream.is_none() {
                buffers.push(ArrayType::new_static(DataType::U64, [ProductBarrier::count(stages)]));
            }
        }
    }
}

/// Emission state of one [`ProductLoop`]. It holds the addresses and loop bounds that the copy issuer, the matrix warp
/// and the computation threads share. All values are available in every thread of the block.
///
/// Iterations start at zero for slot selection, even when the source induction variable starts elsewhere.
struct ProductRun<'o, 'c, 't> {
    /// Loop whose copy, matrix and computation instructions are being emitted.
    step: &'o ProductLoop,

    /// Entry values indexed by loop input position, with each captured array already read into a uniform scalar.
    /// Positions of resident matrices and row state hold `None` because those values are supplied separately.
    captures: Vec<Option<Lowered<'c, 't>>>,

    /// Descriptor of the part of the first invariant input in shared memory. With two groups of rows
    /// this can be the entire input.
    suffix: Option<KernelValue<'c, 't>>,

    /// Shared memory descriptor of the invariant input of the second projection.
    additional: Option<KernelValue<'c, 't>>,

    /// Initial value of the source induction variable, added to each iteration ordinal.
    start: KernelValue<'c, 't>,

    /// Number of iterations as a 32-bit integer, after clipping the static range to the runtime limit. It can be zero.
    count: KernelValue<'c, 't>,

    /// Tensor memory address of the first column of the allocation that all loops share. The sum starts there.
    tensor: KernelValue<'c, 't>,

    /// Which of the two 128-row groups owns this thread, when each group has a dedicated intermediate slot.
    row_group: Option<KernelValue<'c, 't>>,

    /// Shared memory byte address of the first copy slot.
    shared: KernelValue<'c, 't>,

    /// Shared memory byte address of the first barrier after the copy ring.
    barriers: KernelValue<'c, 't>,

    /// Synchronization sites recorded during emission. The compiler simulates them before it emits the end of the loop.
    synchronization: ProductSynchronization,
}

/// Values that the participants of a product loop read before its first iteration.
pub(super) struct ProductBounds<'c, 't> {
    /// Entry values indexed by loop input position, with each captured array already read into a uniform scalar.
    /// Positions that the schedule supplies itself hold `None`.
    pub(super) captures: Vec<Option<Lowered<'c, 't>>>,

    /// Initial value of the source induction variable.
    pub(super) start: KernelValue<'c, 't>,

    /// Exclusive end of the induction variable after clipping the static range to the runtime limit.
    pub(super) upper: KernelValue<'c, 't>,

    /// Number of iterations as a 32-bit integer. It can be zero.
    pub(super) count: KernelValue<'c, 't>,
}

impl<'c, 't> Lowering<'c, 't> {
    /// Returns a pinned product buffer as a native shared address.
    fn pinned_product_address(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        index: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let buffer = self.storage[&slot(index)].memref();
        let address = append(block, memref::extract_aligned_pointer_as_index(buffer, self.location)?)?;
        append(block, arith::index_castui(address, self.mlir_context.signless_integer_type(32), self.location)?)
    }

    /// Retains the allocation and every generation of the paired barriers through the final grid claim. The caller
    /// joins all roles after initialization and before retiring the barriers.
    pub(super) fn persistent_products(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &ProductPipeline,
        release: Option<KernelValue<'c, 't>>,
        drain: Option<KernelValue<'c, 't>>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let step = &pipeline.loops[0];
        let columns = step.pair.layout().columns();
        let origin = if step.paired.as_ref().unwrap().pins().is_some() {
            self.pinned_product_address(block, 4)?
        } else {
            let ring = self.pipeline_barriers.unwrap();
            let address = self.shared_address(block, ring)?;
            append(block, arith::trunci(address, self.mlir_context.signless_integer_type(32), self.location)?)?
        };
        let barriers = self.add_offset(block, origin, step.barriers().start)?;
        let tensor = if let Some(tensor) = release {
            if let Some(visits) = drain {
                self.with_participants(block, Participants::CopyIssuer, |this, body| {
                    this.drain_paired_inputs(body, barriers, step.copies.stages(), visits)
                })?;
            }
            self.tmem_release_columns(block, tensor, columns)?;
            tensor
        } else {
            self.tmem_allocate_columns(block, self.storage[&slot(0)].memref(), columns)?
        };
        self.with_participants(block, Participants::CopyIssuer, |this, body| {
            this.set_product_barriers(body, barriers, step.arrivals().enumerate(), release.is_none())
        })?;
        Ok(tensor)
    }

    /// Emits all loops of `pipeline` and the final stores. Every thread of the block runs the emitted code, which then
    /// branches by role.
    ///
    /// The emitted code runs in the following order:
    ///
    ///   1. The block allocates one range of tensor memory columns, and the computation threads pack the invariant
    ///      inputs that stay in shared memory.
    ///   2. For each loop, the block reads the captured scalars and clips the loop bounds, and the copy issuer
    ///      initializes the barriers. The copy issuer, the matrix warp and the computation threads then run their own
    ///      loops concurrently. Before the first loop, the computation threads also write the initial contents of
    ///      tensor memory. After the last loop, they run the [`Epilogue`].
    ///   3. After each loop, a block barrier waits for all three roles and the copy issuer invalidates the barriers.
    ///      The next loop can then reuse the same storage, including after a loop whose runtime limit was zero.
    ///   4. The block releases the tensor memory columns.
    ///
    /// The caller must have emitted the [setup instructions](ProductPipeline::setup).
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the operations.
    ///   - `pipeline`: Chain of loops to emit.
    ///   - `entry`: Entry region of the kernel.
    ///   - `values`: Entry values indexed by atom. Values that the pipeline supplies itself are `None`.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor memory columns of a loop overlap or if the simulated protocol of a loop is
    /// invalid.
    pub(super) fn product_pipeline<Extension: KernelExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &ProductPipeline,
        entry: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<(), Error> {
        let location = self.location;
        let address = self.storage[&slot(0)].memref();
        let layout = pipeline.loops[0].pair.layout();
        let columns = layout.columns();
        let tensor = match self.progress {
            Some(progress) => progress.tensor(),
            None => self.tmem_allocate_columns(block, address, columns)?,
        };
        let ring = self.pipeline_barriers.unwrap();
        let shared = append(block, memref::extract_aligned_pointer_as_index(ring, location)?)?;
        let word = self.mlir_context.signless_integer_type(32);
        let shared = append(block, arith::index_castui(shared, word, location)?)?;
        let row_base = self.tmem_lane(block, tensor)?;
        let staged = pipeline.loops[0].paired.as_ref().is_some_and(|plan| plan.stages_invariant());
        let interleaved = pipeline.loops[0].reclaimed.is_some();
        let suffix = if interleaved {
            let input = pipeline.input.as_ref().unwrap().parameter().unwrap();
            let source = values[input.index()].as_ref().unwrap().reference();
            Some(self.pack_invariant_rows(block, source, 2, layout.invariant_columns())?)
        } else if !staged && layout.shared_suffix() > 0 {
            let input = pipeline.input.as_ref().unwrap().projection().unwrap();
            let source = values[input.index()].as_ref().unwrap().reference();
            let suffix;
            let window = if layout.invariant_columns() == 0 {
                // A complete input can have several logical rows per physical row. Keep the original window and its
                // strides intact until the shared copy maps each vector to a source row.
                source
            } else {
                let starts = [self.index(block, 0)?, self.index(block, 2 * layout.invariant_columns())?];
                suffix = self.window(block, source, &starts, &[layout.rows(), layout.shared_suffix()])?;
                &suffix
            };
            Some(self.tmem_product_input(block, window, self.storage[&slot(2)].memref(), layout.shared_suffix())?)
        } else {
            None
        };

        let additional = if let Some(input) = pipeline.additional {
            let window = values[input.index()].as_ref().unwrap().reference();
            if interleaved {
                Some(self.pack_invariant_rows(block, window, 1, 0)?)
            } else {
                Some(self.tmem_product_input(block, window, self.storage[&slot(1)].memref(), window.shape[1])?)
            }
        } else {
            None
        };
        let mut state = Vec::new();

        for (index, step) in pipeline.loops.iter().enumerate() {
            let instruction = &entry.instructions()[step.id.index()];
            let body = entry.with_id(instruction.regions()[1])?;
            let pair = step.pair;
            let copies = &step.copies;
            let ProductBounds { captures, start, upper, count } =
                self.product_bounds(block, instruction.inputs(), copies, values)?;
            let origin = if step.paired.as_ref().is_some_and(|plan| plan.pins().is_some()) {
                self.pinned_product_address(block, 4)?
            } else {
                shared
            };

            let barriers = self.add_offset(block, origin, step.barriers().start)?;
            let roles = self.synchronization[0].roles().clone();
            let synchronization = ProductSynchronization::new(step.id, copies.stages(), roles);

            // Check the issued projections and packed rows independently of the stride reserved by placement.
            let projections = pair.first().into_iter().chain(pair.additional()).count();
            let required = (projections * pair.width()).max(pair.width() / 2);
            let required = if pair.double_buffers_rows() { 2 * required } else { required };
            let slots = (0..layout.slots())
                .map(|slot| layout.intermediate(slot)..layout.intermediate(slot) + layout.stride())
                .collect::<Vec<_>>();
            synchronization.validate_columns(
                columns,
                pair.first().filter(|_| layout.invariant_columns() > 0).map(|_| {
                    let width = layout.invariant_columns();
                    layout.invariant()..layout.invariant() + width
                }),
                slots,
                pair.update().map(|_| layout.sum_start()..layout.sum_start() + layout.sum_columns()),
                required,
            )?;

            let mut run = ProductRun {
                step,
                captures,
                suffix,
                additional,
                start,
                count,
                tensor,
                row_group: None,
                shared,
                barriers,
                synchronization,
            };

            if let Some(scaled) = &step.scaled {
                self.with_participants(block, Participants::Compute, |this, body| {
                    this.pack_scaled_inputs(body, scaled, shared, values)
                })?;
            }

            if let Some(progress) = &mut self.progress {
                progress.record_count(count)?;
            } else {
                self.product_barriers(block, &run, true)?;
            }

            if let Some(paired) = &step.paired {
                self.paired_products(block, paired, &run, pipeline, body, values, upper)?;
                if self.progress.is_none() {
                    self.product_barriers(block, &run, false)?;
                }
                continue;
            }

            self.issue_products(block, &mut run)?;
            state = self.compute_product_rows(block, layout.rows(), |this, block| {
                let (sum_base, input_base) = if layout.rows() == 256 {
                    let rows = this.index(block, 128)?;
                    let group = append(block, arith::divui(this.thread, rows, location)?)?;
                    let group = append(block, arith::index_castui(group, word, location)?)?;
                    run.row_group = Some(group);
                    let sum = this.product_slot(block, row_base, group, 2, layout.channels())?;
                    let input = this.product_slot(block, row_base, group, 2, layout.invariant_columns() / 2)?;
                    (sum, input)
                } else {
                    (row_base, row_base)
                };

                if index == 0 {
                    this.tmem_fence(block, Tcgen05FenceKind::After)?;

                    if interleaved {
                        // The upper lanes mirror the lower ones and never publish an update.
                        let row = this.interleaved_row(block, layout.channels())?;
                        let input = pipeline.input.as_ref().unwrap();
                        this.initialize_matrix_row(block, input_base, layout.invariant(), input, row, values)?;

                        // M64 writes only the first half of the lanes. Define the other half for warp-wide reads.
                        let zero = this.integer(block, 32, 0)?;
                        let zeros = this.broadcast_vector(block, zero, layout.stride())?;
                        for slot in 0..2 {
                            this.tmem_store_vector(block, input_base, layout.intermediate(slot), zeros)?;
                        }
                    } else if let Some(input) = &pipeline.input
                        && layout.invariant_columns() > 0
                    {
                        this.initialize_matrix(block, input_base, layout.invariant(), input, values)?;
                    }

                    if let Some(sum) = &pipeline.sum {
                        this.initialize_matrix(block, sum_base, 0, sum, values)?;
                    }

                    for initial in &pipeline.initial {
                        state.push(this.initialize_row(block, initial, values)?);
                    }
                }

                let mut inputs = Vec::new();
                let row = if interleaved { this.interleaved_row(block, layout.channels())? } else { this.thread };
                for (position, input) in &step.row_inputs {
                    let scalar = this.row_value(block, input, row, None, values)?;
                    inputs.push((body.input_ids()[*position], scalar));
                }

                let zero = this.integer(block, 32, 0)?;
                let initialize = ProductAction::Initialize { warps: layout.rows() / 32 };
                this.product_event(block, &mut run, initialize, zero)?;

                let mut updated = this.product_iterations(block, count, &state, |this, block, iteration, state| {
                    this.update_product_rows(block, &mut run, body, row_base, iteration, inputs, state)
                })?;

                this.drain_products(block, &mut run)?;

                if index + 1 == pipeline.loops.len() {
                    let counter = body.input_ids()[copies.counter()];
                    let counter_type = body.atoms()[counter.index()].r#type().as_array_type().unwrap().data_type();
                    let counter_type = element_type(this.mlir_context, counter_type)?;
                    updated.push(append(block, arith::index_castui(upper, counter_type, location)?)?);
                    if interleaved {
                        this.store_interleaved_sum(block, sum_base, row, &pipeline.epilogue, values)?;
                    } else {
                        this.store_outputs(
                            block,
                            sum_base,
                            Some(layout.channels()),
                            &pipeline.epilogue,
                            &updated,
                            values,
                        )?;
                    }
                    updated.clear();
                }

                Ok(updated)
            })?;

            if interleaved {
                run.synchronization.validate_reclaimed_input(step.reclaim_projection())?;
            } else {
                run.synchronization.simulate()?;
            }

            self.product_barriers(block, &run, false)?;
        }

        if self.progress.is_none() {
            self.tmem_release_columns(block, tensor, columns)?;
        }

        Ok(())
    }

    /// Reads the scalars that a loop captures into registers and clips its static range to the runtime limit. Every
    /// thread of the block runs the emitted code.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the operations.
    ///   - `inputs`: Inputs of the loop in the entry region.
    ///   - `copies`: Copies of the loop, which hold its range and the position of its limit.
    ///   - `values`: Entry values indexed by atom.
    pub(super) fn product_bounds(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        inputs: &[AtomId],
        copies: &Pipeline,
        values: &[Option<Lowered<'c, 't>>],
    ) -> Result<ProductBounds<'c, 't>, Error> {
        let location = self.location;
        let word = self.mlir_context.signless_integer_type(32);
        let mut captures = Vec::with_capacity(inputs.len());
        for input in inputs {
            let mut capture = values[input.index()].clone();
            if let Some(Lowered::Array(buffer)) = &mut capture {
                let scalar = self.read_scalar(block, buffer)?;
                buffer.storage = Storage::View(Rc::new(ScalarView::Uniform(scalar)));
            }
            captures.push(capture);
        }

        let range = copies.range();
        let start = self.index(block, range.start)?;
        let mut end = self.literal(block, DataType::I64, range.end as u64)?;
        if let Some(limit) = copies.limit() {
            let limit = captures[limit].as_ref().unwrap().array();
            let value = self.widen_index_scalar(block, limit.uniform_scalar().unwrap(), limit.r#type.data_type())?;
            let lower = self.literal(block, DataType::I64, range.start as u64)?;
            let value = append(block, arith::maxsi(value, lower, location)?)?;
            end = append(block, arith::minsi(value, end, location)?)?;
        }

        let upper = append(block, arith::index_castui(end, self.mlir_context.index_type(), location)?)?;
        let count = append(block, arith::subi(upper, start, location)?)?;
        let count = append(block, arith::index_castui(count, word, location)?)?;

        Ok(ProductBounds { captures, start, upper, count })
    }

    /// Runs the operations built by `emit` on the computation threads and returns the values from `emit`. Each
    /// computation thread gets its own row state. The threads of the other two warps get undefined values, which they
    /// never read.
    pub(super) fn compute_product_rows(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        rows: usize,
        emit: impl FnOnce(&mut Self, &mut DetachedBlock<'c, 't>) -> Result<Vec<KernelValue<'c, 't>>, Error>,
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let location = self.location;
        let limit = self.index(block, rows)?;
        let predicate =
            append(block, arith::cmpi(self.thread, limit, IntegerComparisonPredicate::UnsignedLessThan, location)?)?;
        let mut active = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        let results = emit(self, &mut active)?;
        let types = results.iter().map(|value| value.r#type()).collect::<Result<Vec<_>, _>>()?;
        active.append_operation(scf::r#yield(&results, location)?)?;
        let inactive = if types.is_empty() {
            None
        } else {
            let mut other = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
            let mut unused = Vec::with_capacity(types.len());
            for &r#type in &types {
                unused.push(append(&mut other, llvm::undef(r#type, location)?)?);
            }
            other.append_operation(scf::r#yield(&unused, location)?)?;
            Some(other.try_into()?)
        };

        let branch = block.append_operation(scf::r#if(predicate, &types, active.try_into()?, inactive, location)?)?;
        (0..types.len()).map(|index| Ok(branch.result(index)?.as_ref())).collect()
    }

    /// Initializes or invalidates all barriers of one loop, including those for the scale copies of block-scaled
    /// products. The copy issuer accesses the barriers and the whole block joins the surrounding block barrier.
    ///
    /// With `initialize` set, the copy issuer sets the arrival count of each barrier. A block barrier then publishes
    /// the barriers, along with the inputs that the computation threads packed in shared memory. Otherwise, a block
    /// barrier first waits until all participants have finished the loop, and the copy issuer then invalidates the
    /// barriers.
    fn product_barriers(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        run: &ProductRun<'_, 'c, 't>,
        initialize: bool,
    ) -> Result<(), Error> {
        if !initialize {
            self.barrier(block)?;
        }

        let step = run.step;
        if initialize && step.paired.is_none() {
            let matrix = if step.matrix_participants() == Participants::ProductWarp { 32 } else { 1 };
            run.synchronization.validate_participants(
                self.synchronization[0].participants().get(),
                matrix,
                step.pair.layout().rows(),
                step.scaled.as_ref().map(|scaled| (scaled.barriers(), scaled.has_update())),
                step.arrivals(),
            )?;
        }
        self.with_participants(block, Participants::CopyIssuer, |this, body| {
            this.set_product_barriers(body, run.barriers, step.arrivals().enumerate(), initialize)
        })?;

        if initialize {
            self.fence_async_shared(block)?;
            self.barrier(block)?;
        }

        Ok(())
    }

    /// Initializes or invalidates the barriers that start at the shared memory byte address `barriers`. Only one thread
    /// of the block can run the emitted code. The caller publishes the new barriers with a block barrier.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the operations.
    ///   - `barriers`: 32-bit address of the first barrier.
    ///   - `arrivals`: Physical slot and arrival count of each barrier used by the loop.
    ///   - `initialize`: Whether to initialize the barriers instead of invalidating them.
    pub(super) fn set_product_barriers(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barriers: KernelValue<'c, 't>,
        arrivals: impl Iterator<Item = (usize, usize)>,
        initialize: bool,
    ) -> Result<(), Error> {
        for (index, count) in arrivals {
            let address = self.add_offset(block, barriers, 8 * index)?;
            let pointer = self.shared_pointer_at(block, address)?;
            if initialize {
                let count = self.integer(block, 32, count as u64)?;
                block.append_operation(nvvm::mbarrier_init(&[pointer, count], &[], &[], false, self.location)?)?;
            } else {
                block.append_operation(nvvm::mbarrier_inval(&[pointer], &[], &[], false, self.location)?)?;
            }
        }

        if initialize {
            block.append_operation(nvvm::fence_mbarrier_init(&[], &[], &[], false, self.location)?)?;
        }

        Ok(())
    }

    /// Returns the address `base + (iteration % slots) * stride` of the slot for `iteration`. This function serves the
    /// copy ring, the barrier arrays, the intermediate slots in tensor memory and the packed inputs of block-scaled
    /// products.
    ///
    /// An issuer and all its readers must pass the same iteration. The *generation* of a slot counts its reuses and
    /// equals `iteration / slots`. A wait derives the parity of its barrier from the generation, so a reader cannot
    /// mistake the previous use of a slot for the current one.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the operations.
    ///   - `base`: 32-bit address of the first slot.
    ///   - `iteration`: Zero-based iteration as a 32-bit integer.
    ///   - `slots`: Number of slots.
    ///   - `stride`: Distance between consecutive slots, in bytes for shared memory or in columns for tensor memory.
    pub(super) fn product_slot(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        base: KernelValue<'c, 't>,
        iteration: KernelValue<'c, 't>,
        slots: usize,
        stride: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let count = self.integer(block, 32, slots as u64)?;
        let slot = append(block, arith::remui(iteration, count, self.location)?)?;
        let width = self.integer(block, 32, stride as u64)?;
        let offset = append(block, arith::muli(slot, width, self.location)?)?;
        append(block, arith::addi(base, offset, self.location)?)
    }

    /// Runs the operations built by `emit` only on the tensor issuer. The matrix warp uses it for block-scaled
    /// products. All its threads pack the inputs, but only the tensor issuer issues the products and signals
    /// completion.
    pub(super) fn when_product_issuer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        emit: impl FnOnce(&mut DetachedBlock<'c, 't>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let issuer = self.index(block, self.synchronization[0].roles().issuers().start as usize)?;
        let elected =
            append(block, arith::cmpi(self.thread, issuer, IntegerComparisonPredicate::Equal, self.location)?)?;
        self.when(block, elected, emit)
    }

    /// Commits all outstanding products of the calling thread to `barrier`, which receives one arrival when they
    /// complete. In a cluster, the same barrier of the other block receives one as well.
    pub(super) fn commit_products(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        if self.pair_rank.is_some() {
            self.commit_split_product(block, barrier, 0b11)
        } else {
            self.commit_product(block, barrier)
        }
    }

    /// Commits all outstanding matrix products or scale copies of the calling thread to `barrier`, which receives one
    /// arrival when they complete. The thread that issued them must run the emitted operation. `barrier` is a pointer
    /// to a completion barrier in shared memory.
    pub(super) fn commit_product(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let group = self.mlir_context.nvvm_cta_group_kind_attribute(CtaGroupKind::Cta1)?;
        block.append_operation(nvvm::tcgen05_commit(
            &[barrier],
            &[],
            &[("group", group.as_ref())],
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Records `action` in `synchronization` and returns the iteration that it accesses together with a pointer to its
    /// barrier in the shared memory of the calling block.
    ///
    /// The simulation uses the same [`ProductAction::barrier`] and [`ProductAction::distance`] functions, so it checks
    /// the slots that the device uses. `barriers` is the 32-bit address of the first barrier and `step` is the current
    /// step of the calling role's own loop. The site accesses the iteration `step - distance`, so the caller must not
    /// run it in the first `distance` steps.
    pub(super) fn product_site(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barriers: KernelValue<'c, 't>,
        synchronization: &mut ProductSynchronization,
        action: ProductAction,
        step: KernelValue<'c, 't>,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        let stages = synchronization.stages();
        let iteration = match action.distance(stages) {
            0 => step,
            distance => {
                let distance = self.integer(block, 32, distance as u64)?;
                append(block, arith::subi(step, distance, self.location)?)?
            }
        };

        let pointer = self.product_barrier(block, barriers, action.barrier(), stages, iteration)?;
        synchronization.record(action);

        Ok((iteration, pointer))
    }

    /// Returns the shared pointer to the slot of `barrier` for `iteration` in a ring of `stages` inputs.
    pub(super) fn product_barrier(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barriers: KernelValue<'c, 't>,
        barrier: ProductBarrier,
        stages: usize,
        iteration: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let base = self.add_offset(block, barriers, barrier.offset(stages) * 8)?;
        let address = self.product_slot(block, base, iteration, barrier.slots(stages), 8)?;
        self.shared_pointer_at(block, address)
    }

    /// Returns the parity of the barrier phase that belongs to `iteration` if `slots` barriers serve successive
    /// iterations in turn. See [`Self::product_slot`].
    pub(super) fn product_phase(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        iteration: KernelValue<'c, 't>,
        slots: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let count = self.integer(block, 32, slots as u64)?;
        let cycle = append(block, arith::divui(iteration, count, self.location)?)?;
        let one = self.integer(block, 32, 1)?;
        append(block, arith::andi(cycle, one, self.location)?)
    }

    /// Emits one synchronization site of the protocol and records it in the [`ProductSynchronization`] of `run`. The
    /// participants that `action` names must run the emitted code.
    ///
    /// Depending on `action`, the code issues the copies of one iteration, issues and commits the projections or the
    /// update, signals that rows are published or an input slot is free, or waits for one of these signals. The
    /// barrier, the slots and the generation all follow from `action` and `step`, as [`Self::product_site`] describes.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the operations.
    ///   - `run`: Loop that the site belongs to.
    ///   - `action`: Site to emit.
    ///   - `step`: Current step of the calling role's own loop.
    fn product_event(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &mut ProductRun<'_, 'c, 't>,
        action: ProductAction,
        step: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let location = self.location;
        let copies = &run.step.copies;
        let stages = copies.stages();
        let (iteration, pointer) = self.product_site(block, run.barriers, &mut run.synchronization, action, step)?;
        match action {
            ProductAction::Copy { .. } => {
                let slot = self.product_slot(block, run.shared, iteration, stages, copies.slot_bytes())?;
                let index = self.product_index(block, run.start, iteration)?;
                let mode = TmaLoad::Matrix(CtaGroupKind::Cta1);
                self.issue_product_copies(block, copies, &run.captures, index, slot, pointer, mode)
            }
            ProductAction::Project | ProductAction::Multiply | ProductAction::Accumulate => {
                let pair = run.step.pair;
                let layout = pair.layout();
                let project = action == ProductAction::Project;
                let base = self.add_offset(block, run.tensor, layout.intermediate(0))?;
                let invariant = self.add_offset(block, run.tensor, layout.invariant())?;

                let (iteration, tile, resident) = if layout.rows() == 128 {
                    let tile = self.product_slot(block, base, iteration, 2, layout.stride())?;
                    (iteration, tile, if project { invariant } else { run.tensor })
                } else if pair.double_buffers_rows() {
                    // Both projections commit together. Each group alternates its own two sets of columns.
                    let group = usize::from(action == ProductAction::Accumulate);
                    let base = self.add_offset(block, base, group * layout.stride())?;
                    let tile = self.product_slot(block, base, iteration, 2, pair.width())?;
                    let sum = self.add_offset(block, run.tensor, group * layout.channels())?;
                    (iteration, tile, sum)
                } else if project {
                    // Projection 2n + g uses the staged input of iteration n and the invariant of group g.
                    let tile = self.product_slot(block, base, iteration, 2, layout.stride())?;
                    let input = self.product_slot(block, invariant, iteration, 2, layout.invariant_columns() / 2)?;
                    let two = self.integer(block, 32, 2)?;
                    let iteration = append(block, arith::divui(iteration, two, location)?)?;
                    (iteration, tile, input)
                } else {
                    let group = usize::from(action == ProductAction::Accumulate);
                    let tile = self.add_offset(block, base, group * layout.stride())?;
                    let sum = self.add_offset(block, run.tensor, group * layout.channels())?;
                    (iteration, tile, sum)
                };

                let slot = self.product_slot(block, run.shared, iteration, stages, copies.slot_bytes())?;
                let (left, output, width) =
                    if project { (resident, tile, pair.width()) } else { (tile, resident, layout.channels()) };

                self.tmem_fence(block, Tcgen05FenceKind::After)?;

                if let Some(scaled) = &run.step.scaled
                    && (project || scaled.has_update())
                {
                    let scales = self.add_offset(block, run.tensor, layout.invariant())?;
                    return self.issue_scaled_products(
                        block,
                        scaled,
                        run.shared,
                        slot,
                        scales,
                        output,
                        run.barriers,
                        pointer,
                        iteration,
                        project,
                    );
                }

                let inputs = &run.step.native;
                if let Some(range) = &run.step.reclaimed {
                    if project {
                        for index in run.step.schedule.projections() {
                            let descriptor = [run.suffix.unwrap(), run.additional.unwrap()][index];
                            let columns = layout.invariant_columns();
                            let left = if index == 0 {
                                let tensor = self.tmem_address(block, invariant, 0)?;
                                ProductInput::Split { tensor, shared: descriptor, columns, rows: 64 }
                            } else {
                                ProductInput::Shared { descriptor, rows: 64 }
                            };
                            let (matrix, data_type) = inputs[index];
                            let right = self.add_offset(block, slot, matrix.data())?;
                            let dest = self.add_offset(block, tile, index * width)?;
                            self.tmem_product(block, left, right, dest, matrix.layout(), width, [data_type; 2], false)?;
                        }
                    } else {
                        let address = self.packed_update_slot(block, run, iteration)?;
                        run.synchronization.packed_load(range.clone())?;
                        let descriptor =
                            self.tmem_descriptor_at(block, address, matrix_descriptor(pair.width() * 2, 32))?;
                        let left = ProductInput::Shared { descriptor, rows: 64 };
                        let (matrix, data_type) = inputs[2];
                        let right = self.add_offset(block, slot, matrix.data())?;

                        // The second product fills the other half of each warp's accumulator lanes.
                        for half in 0..2 {
                            let layout = matrix.layout().with_column_offset(half * width);
                            let dest = self.add_offset(block, output, half * (16 << 16))?;
                            self.tmem_product(block, left, right, dest, layout, width, [data_type; 2], true)?;
                        }
                    }

                    return self.commit_product(block, pointer);
                }

                let issue = |block: &mut DetachedBlock<'c, 't>, index: usize, left, output| {
                    let (matrix, data_type) = inputs[index];
                    let layout = matrix.layout();
                    let mut right = self.add_offset(block, slot, matrix.data())?;

                    // The update reads this block's output columns from a tile that the projections read in full.
                    // Each complete swizzle group stores all rows consecutively, so these columns form one contiguous
                    // interval. Shift only the update descriptor.
                    if !project && run.step.shared_update {
                        let bytes = self.index(block, layout.contraction() * data_type.bit_width() / 8)?;
                        let offset = append(block, arith::muli(self.first_channel.unwrap(), bytes, self.location)?)?;
                        let offset = append(block, arith::index_castui(offset, right.r#type()?, self.location)?)?;
                        right = append(block, arith::addi(right, offset, self.location)?)?;
                    }

                    self.tmem_product(block, left, right, output, layout, width, [data_type; 2], !project)
                };

                if project && pair.double_buffers_rows() {
                    let descriptor = run.suffix.unwrap();
                    issue(block, 0, ProductInput::Shared { descriptor, rows: 128 }, output)?;
                    let stride = self.integer(block, 64, (128 * layout.shared_suffix() * 2 / 16) as u64)?;
                    let descriptor = append(block, arith::addi(descriptor, stride, location)?)?;
                    let output = self.add_offset(block, output, layout.stride())?;
                    issue(block, 0, ProductInput::Shared { descriptor, rows: 128 }, output)?;
                    return self.commit_product(block, pointer);
                }

                let pointer_type = self.mlir_context.llvm_pointer_type(6)?;
                let tensor = append(block, llvm::inttoptr(left, pointer_type, self.location)?)?;
                let input = match run.suffix {
                    Some(shared) if project && layout.invariant_columns() == 0 => {
                        // A shared descriptor counts 16-byte sectors. Each group owns 128 `BF16` rows.
                        let zero = self.integer(block, 32, 0)?;
                        let stride = 128 * layout.shared_suffix() * 2 / 16;
                        let offset = self.product_slot(block, zero, step, 2, stride)?;
                        let offset = append(block, arith::extui(offset, shared.r#type()?, location)?)?;
                        let descriptor = append(block, arith::addi(shared, offset, location)?)?;
                        ProductInput::Shared { descriptor, rows: 128 }
                    }
                    Some(shared) if project => {
                        ProductInput::Split { tensor, shared, columns: layout.invariant_columns(), rows: 128 }
                    }
                    _ => ProductInput::Tensor(tensor),
                };

                let submit = |block: &mut DetachedBlock<'c, 't>| {
                    if project && pair.additional().is_some() {
                        for projection in run.step.schedule.projections() {
                            if projection == 1 {
                                let output = self.add_offset(block, tile, pair.width())?;
                                let input = ProductInput::Shared { descriptor: run.additional.unwrap(), rows: 128 };
                                issue(block, 1, input, output)?;
                            } else {
                                issue(block, 0, input, output)?;
                            }
                        }
                    } else {
                        issue(block, if project { 0 } else { inputs.len() - 1 }, input, output)?;
                    }

                    // The second update releases the shared input of both row groups. A projection in between
                    // can complete its own slot earlier, but cannot release the input of the pending update.
                    if action == ProductAction::Multiply { Ok(()) } else { self.commit_product(block, pointer) }
                };

                if run.step.scaled.is_some() { self.when_product_issuer(block, submit) } else { submit(block) }
            }
            ProductAction::Release => {
                let release = |body: &mut DetachedBlock<'c, 't>| {
                    self.integer_intrinsic(body, "llvm.nvvm.mbarrier.arrive.shared", &[pointer], 64)?;
                    Ok(())
                };
                if run.step.scaled.is_some() { self.when_product_issuer(block, release) } else { release(block) }
            }
            ProductAction::Initialize { .. } | ProductAction::Publish { .. } => {
                // Every thread first completes its own tensor memory stores. The first thread of each warp then signals
                // for the whole warp.
                self.tmem_complete(block, Tcgen05WaitKind::Store)?;
                self.tmem_fence(block, Tcgen05FenceKind::Before)?;
                let lanes = self.integer(block, 32, u64::from(u32::MAX))?;
                block.append_operation(nvvm::bar_warp_sync(&[lanes], &[], &[], false, location)?)?;
                let warp = self.index(block, 32)?;
                let lane = append(block, arith::remui(self.thread, warp, location)?)?;
                let zero = self.index(block, 0)?;
                let leader = append(block, arith::cmpi(lane, zero, IntegerComparisonPredicate::Equal, location)?)?;
                self.when(block, leader, |body| {
                    // Mosaic deserialization drops the scope attribute on `nvvm.mbarrier.arrive`, so call the intrinsic
                    // instead.
                    self.integer_intrinsic(body, "llvm.nvvm.mbarrier.arrive.shared", &[pointer], 64)?;
                    Ok(())
                })
            }
            _ => {
                debug_assert!(action.is_wait());
                let phase = self.product_phase(block, iteration, action.barrier().slots(stages))?;
                self.await_transfer(block, pointer, phase)
            }
        }
    }

    /// Convert the block's first channel to the first of its 64 rows.
    fn first_interleaved_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        channels: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let ratio = self.index(block, channels / 64)?;
        append(block, arith::divui(self.first_channel.unwrap(), ratio, self.location)?)
    }

    fn pack_invariant_rows(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        index: usize,
        columns: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let width = source.shape[1] - 2 * columns;
        let starts = [self.first_interleaved_row(block, source.shape[1] / 2)?, self.index(block, 2 * columns)?];
        let window = self.window(block, source, &starts, &[64, width])?;
        self.tmem_product_input(block, &window, self.storage[&slot(index)].memref(), width)
    }

    /// A single-block 64-row multiply assigns warp w rows 16w through 16w+15.
    fn interleaved_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        channels: usize,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let warp_size = self.index(block, 32)?;
        let half = self.index(block, 16)?;
        let warp = append(block, arith::divui(self.thread, warp_size, self.location)?)?;
        let lane = append(block, arith::remui(self.thread, half, self.location)?)?;
        let local = self.row_major_index(block, warp, half, lane)?;
        let first = self.first_interleaved_row(block, channels)?;
        append(block, arith::addi(first, local, self.location)?)
    }

    fn packed_update_slot(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &ProductRun<'_, 'c, 't>,
        iteration: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let base = self.add_offset(block, run.shared, run.step.reclaimed.as_ref().unwrap().start)?;
        self.product_slot(block, base, iteration, run.step.copies.stages(), run.step.copies.slot_bytes())
    }

    /// Only lanes containing a projection write the corresponding row. Each writer orders all sectors before its warp
    /// signals the ordinary row publication barrier.
    fn stage_interleaved_rows(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        slot: KernelValue<'c, 't>,
        row: KernelValue<'c, 't>,
        left: KernelValue<'c, 't>,
        width: usize,
    ) -> Result<(), Error> {
        let bit = self.index(block, 16)?;
        let high = append(block, arith::andi(self.thread, bit, self.location)?)?;
        let zero = self.index(block, 0)?;
        let writes = append(block, arith::cmpi(high, zero, IntegerComparisonPredicate::Equal, self.location)?)?;
        self.when(block, writes, |block| {
            let rows = self.index(block, 64)?;
            let local = append(block, arith::remui(row, rows, self.location)?)?;
            let result_type = self.tmem_words(width / 2)?;
            let args = vector::BitCastArguments { source: left, result_type };
            let words = append(block, vector::bit_cast(args, self.location)?)?;
            for first in (0..width).step_by(16) {
                let column = self.index(block, first)?;
                let offset = self.swizzled_index(block, local, column, width, 2, 32)?;
                let offset = append(block, arith::addi(offset, offset, self.location)?)?;
                let offset = append(block, arith::index_castui(offset, slot.r#type()?, self.location)?)?;
                self.stage_slab(block, slot, offset, words, first / 2..first / 2 + 8)?;
            }
            Ok(())
        })?;
        self.fence_async_shared(block)
    }

    /// Converts a zero-based iteration to the value of the source loop's induction variable, as an MLIR index.
    /// The first iteration has the value `start`.
    pub(super) fn product_index(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        start: KernelValue<'c, 't>,
        iteration: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let ordinal = append(block, arith::index_castui(iteration, self.mlir_context.index_type(), self.location)?)?;
        append(block, arith::addi(start, ordinal, self.location)?)
    }

    /// Builds a loop over the 32-bit iterations `0..count` and returns its final state. It starts with the values in
    /// `initial`. `emit` receives the iteration and the current state and returns the next state, whose values all
    /// change together at the end of the iteration. An empty loop returns `initial`.
    pub(super) fn product_iterations(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        count: KernelValue<'c, 't>,
        initial: &[KernelValue<'c, 't>],
        emit: impl FnOnce(
            &mut Self,
            &mut DetachedBlock<'c, 't>,
            KernelValue<'c, 't>,
            &[KernelValue<'c, 't>],
        ) -> Result<Vec<KernelValue<'c, 't>>, Error>,
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let location = self.location;
        let mut arguments = vec![(count.r#type()?, location)];
        for value in initial {
            arguments.push((value.r#type()?, location));
        }
        let mut body = self.mlir_context.block(&arguments);
        let index = body.argument(0)?.as_ref();
        let carries = (1..arguments.len())
            .map(|index| Ok(body.argument(index)?.as_ref()))
            .collect::<Result<Vec<_>, Error>>()?;
        let updated = emit(self, &mut body, index, &carries)?;
        body.append_operation(scf::r#yield(&updated, location)?)?;
        let zero = self.integer(block, 32, 0)?;
        let one = self.integer(block, 32, 1)?;
        let result =
            block.append_operation(scf::r#for(zero, count, one, initial, false, body.try_into()?, location)?)?;
        (0..initial.len()).map(|index| Ok(result.result(index)?.as_ref())).collect()
    }

    /// Emits one iteration of the copy issuer, which stages all tiles of `iteration` in its ring slot. The issuer first
    /// waits for the previous use of the slot to end. The first rotation of the ring needs no such wait.
    fn copy_product_inputs(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &mut ProductRun<'_, 'c, 't>,
        iteration: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let copies = &run.step.copies;
        let transferred = copies.loads().iter().map(|load| load.bytes()).sum();
        let [wait, copy] = copy_actions(copies.total_bytes(), transferred);
        let stages = self.integer(block, 32, wait.distance(copies.stages()) as u64)?;
        let reuse = append(
            block,
            arith::cmpi(iteration, stages, IntegerComparisonPredicate::UnsignedGreaterThanOrEqual, self.location)?,
        )?;

        self.when(block, reuse, |body| {
            self.product_event(body, run, wait, iteration)?;

            // The computation warps can read staged inputs through the generic proxy before the slot is released. Order
            // those reads before the asynchronous copies overwrite the slot.
            self.fence_async_shared(body)
        })?;

        self.product_event(block, run, copy, iteration)
    }

    /// Emits one iteration of the computation threads and returns the next row state in carry order.
    ///
    /// Each thread waits for the projections and the staged tiles, computes its row and writes any stored tiles. A
    /// stored row needs no further wait because only this thread writes it. If the loop has an update, the thread then
    /// waits for an earlier accumulation before it rescales its row of the sum and overwrites the intermediate slot, or
    /// the packed slot of a block-scaled update, with its row of the update input. Finally, each warp signals that its
    /// rows are complete.
    ///
    /// # Parameters
    ///
    ///   - `block`: Body of the loop over iterations.
    ///   - `run`: Loop being emitted.
    ///   - `body`: Body region of the source loop.
    ///   - `row_base`: Tensor memory address of the calling warp's first row at the first column of the allocation.
    ///   - `iteration`: Zero-based iteration.
    ///   - `inputs`: Scalars of the read-only row arrays, keyed by body atom.
    ///   - `state`: Current row state in carry order.
    fn update_product_rows<Extension: KernelExtension>(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        run: &mut ProductRun<'_, 'c, 't>,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        row_base: KernelValue<'c, 't>,
        iteration: KernelValue<'c, 't>,
        mut inputs: Vec<(AtomId, KernelValue<'c, 't>)>,
        state: &[KernelValue<'c, 't>],
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let location = self.location;
        let step = run.step;
        let pair = step.pair;
        let layout = pair.layout();
        let copies = &step.copies;
        let (rows, ordinal) = if let Some(group) = run.row_group {
            // Each group publishes independently. A joint projection instead uses the iteration to
            // select its barrier, so both groups acquire the same completion.
            let first = append(block, arith::addi(iteration, iteration, location)?)?;
            let ordinal = append(block, arith::addi(first, group, location)?)?;
            let projection = if pair.double_buffers_rows() { iteration } else { ordinal };
            self.product_event(block, run, ProductAction::WaitForProjection, projection)?;
            (RowInputs::Projected, ordinal)
        } else {
            let rows = step.schedule.rows();
            for &wait in rows.waits() {
                self.product_event(block, run, wait, iteration)?;
            }
            (rows, iteration)
        };

        // Each warp loads at most 128 columns. With two projections per group, the iteration selects
        // the half of the slot containing this projection and later its packed update input.
        let base = self.add_offset(block, row_base, layout.intermediate(0))?;
        let tile = self.product_slot(block, base, ordinal, 2, layout.stride())?;
        let tile =
            if pair.double_buffers_rows() { self.product_slot(block, tile, iteration, 2, pair.width())? } else { tile };
        let width = if run.row_group.is_some() { pair.width() } else { layout.stride() };
        let project = |block: &mut DetachedBlock<'c, 't>| {
            self.tmem_fence(block, Tcgen05FenceKind::After)?;
            self.tmem_load_vector(block, tile, 0, width)
        };
        if rows == RowInputs::Projected {
            let projections = project(block)?;
            for id in pair.first().into_iter().chain(pair.additional()) {
                inputs.push((body.instructions()[id.index()].outputs()[0], projections));
            }
        }

        let counter = body.input_ids()[copies.counter()];
        let counter_type = body.atoms()[counter.index()].r#type().as_array_type().unwrap().data_type();
        let index = self.product_index(block, run.start, iteration)?;
        let index =
            append(block, arith::index_castui(index, element_type(self.mlir_context, counter_type)?, location)?)?;
        inputs.push((counter, index));
        for (&atom, capture) in body.input_ids().iter().zip(&run.captures) {
            if atom == counter {
                continue;
            }
            match capture {
                Some(Lowered::Array(array)) => inputs.push((atom, array.uniform_scalar().unwrap())),
                Some(Lowered::Dimension(value)) => inputs.push((atom, *value)),
                _ => {}
            }
        }

        for (&position, &value) in step.carries.iter().zip(state) {
            inputs.push((body.input_ids()[position], value));
        }

        let slot = self.product_slot(block, run.shared, iteration, copies.stages(), copies.slot_bytes())?;

        for (table, (_, atom)) in copies.tables().enumerate() {
            inputs.push((atom, self.product_table_entry(block, copies, slot, table)?));
        }

        let mut offset = 0;
        for load in copies.loads() {
            let address = self.add_offset(block, slot, offset)?;
            inputs.push((load.output().atom(), address));
            offset += load.bytes();
        }

        let row = if step.reclaimed.is_some() { self.interleaved_row(block, layout.channels())? } else { self.thread };
        let values = self.compute_rows(block, body, &step.rows, row, inputs, |block| {
            if rows != RowInputs::Deferred {
                return Ok(None);
            }
            self.product_event(block, run, ProductAction::WaitForProjection, iteration)?;
            project(block).map(Some)
        })?;

        let index = self.product_index(block, run.start, iteration)?;
        for (store, &value) in copies.stores().iter().zip(values.stores()) {
            let captures = &run.captures;
            let window =
                self.pipeline_store_window(block, store, |position| captures[position].as_ref().unwrap(), index)?;
            self.store_product_row(block, &window, value)?;
        }

        let Some(left) = values.left() else {
            self.product_event(block, run, PUBLISH, ordinal)?;
            return Ok(values.into_updates());
        };

        // Only groups with a single projection per slot know that their projection completed the
        // previous update. Otherwise, acquire the release before reusing the packed input or sum.
        if run.row_group.is_none() || pair.double_buffers_rows() {
            let wait = step.schedule.previous(step.rows.rescales());
            let first = self.integer(block, 32, wait.distance(copies.stages()) as u64)?;
            let initialized = append(
                block,
                arith::cmpi(iteration, first, IntegerComparisonPredicate::UnsignedGreaterThanOrEqual, location)?,
            )?;
            self.when(block, initialized, |body| {
                self.product_event(body, run, wait, iteration)?;
                self.tmem_fence(body, Tcgen05FenceKind::After)
            })?;
        }

        let row_base = if let Some(group) = run.row_group {
            self.product_slot(block, row_base, group, 2, layout.channels())?
        } else {
            row_base
        };

        if let Some(scale) = values.factor() {
            // All lanes of a warp must issue tensor memory loads and stores together. Skip rescaling only when
            // every lane has a factor of one. The unordered comparison keeps NaNs on the multiplication path.
            let one = self.literal(block, DataType::F32, one_bits(DataType::F32))?;
            let changed =
                append(block, arith::cmpf(scale, one, FloatingPointComparisonPredicate::NotEqual, location)?)?;
            let lanes = self.integer(block, 32, u64::from(u32::MAX))?;
            let rescale = self.integer_intrinsic(block, "llvm.nvvm.vote.any.sync", &[lanes, changed], 1)?;
            self.when(block, rescale, |block| {
                // Keep the next input live while rescaling. With two row groups, even 64 columns at
                // a time spilled registers on the B200.
                let width = layout.channels().min(if run.row_group.is_some() { 32 } else { 64 });
                let scale = self.broadcast_vector(block, scale, width)?;
                for column in (0..layout.channels()).step_by(width) {
                    let sum = self.tmem_load_vector(block, row_base, column, width)?;
                    let scaled = append(block, arith::mulf(sum, scale, location)?)?;
                    let words = self.tmem_pack_vector(block, scaled, DataType::F32, width)?;
                    self.tmem_store_vector(block, row_base, column, words)?;
                }
                Ok(())
            })?;
        }

        if let Some(range) = &step.reclaimed {
            let slot = self.packed_update_slot(block, run, iteration)?;
            self.stage_interleaved_rows(block, slot, row, left, pair.width())?;
            run.synchronization.packed_store(range.clone())?;
        } else if let Some(scaled) = &step.scaled
            && scaled.has_update()
        {
            self.encode_product_row(block, scaled, run.shared, iteration, left)?;
        } else {
            let (_, data_type) = *step.native.last().unwrap();
            let words = self.tmem_words(pair.width() * data_type.bit_width() / 32)?;
            let packed =
                append(block, vector::bit_cast(BitCastArguments { source: left, result_type: words }, location)?)?;
            self.tmem_store_vector(block, tile, 0, packed)?;
        }
        self.product_event(block, run, PUBLISH, ordinal)?;

        Ok(values.into_updates())
    }

    /// Writes the calling computation thread's row of a stored tile to global memory. Thread `t` owns the elements
    /// `t * width..(t + 1) * width` of the window, where `width` is its number of elements divided by 128. `value` is a
    /// scalar if `width` is one and a vector of `width` elements otherwise.
    fn store_product_row(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        window: &Reference<'c, 't>,
        value: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let data_type = window.buffer.r#type.data_type();
        let width = window.shape.iter().product::<usize>() / 128;
        let columns = self.index(block, width)?;
        let index = self.row_major_index(block, self.thread, columns, window.offset)?;
        if width == 1 {
            return self.store(block, &window.buffer, index, value);
        }
        let result_type = self.tmem_words(width * data_type.bit_width() / 32)?;
        let words = append(block, vector::bit_cast(BitCastArguments { source: value, result_type }, self.location)?)?;
        self.store_global_vector(block, window, index, words)
    }

    /// Acquires the outstanding releases before reading the sum and invalidating the barriers. An empty loop or a loop
    /// that only projects has no pending update.
    fn drain_products(&self, block: &mut DetachedBlock<'c, 't>, run: &mut ProductRun<'_, 'c, 't>) -> Result<(), Error> {
        let Some(drain) = run.step.schedule.drain() else { return Ok(()) };
        // Separate projections order each group's accesses to the sum. Only the copy issuer acquires releases, one ring
        // rotation later. Otherwise the row warps acquire releases one or two iterations behind.
        let stages = run.step.copies.stages();
        let pending = if run.row_group.is_some() && !run.step.pair.double_buffers_rows() {
            stages
        } else {
            run.step.schedule.previous(run.step.rows.rescales()).distance(stages)
        };

        for distance in (2..=pending).rev() {
            let wait = ProductAction::WaitForPrevious { distance };
            let minimum = self.integer(block, 32, distance as u64)?;
            let live = append(
                block,
                arith::cmpi(run.count, minimum, IntegerComparisonPredicate::UnsignedGreaterThanOrEqual, self.location)?,
            )?;
            self.when(block, live, |body| self.product_event(body, run, wait, run.count))?;
        }

        let zero = self.integer(block, 32, 0)?;
        let non_empty =
            append(block, arith::cmpi(run.count, zero, IntegerComparisonPredicate::NotEqual, self.location)?)?;
        self.when(block, non_empty, |body| self.product_event(body, run, drain, run.count))?;
        self.tmem_fence(block, Tcgen05FenceKind::After)
    }

    /// Emits the loops of the copy issuer and the matrix warp. The computation threads skip both loops.
    ///
    /// The copy issuer runs one step per iteration. [`SingleBlockStep`] specifies the work of the matrix warp, where
    /// `count` is the number of iterations.
    ///
    ///   | Products              | Steps       | Work in Step `n`                                                    |
    ///   | --------------------- | ----------- | ------------------------------------------------------------------- |
    ///   | Projection and Update | `count + 1` | Project iteration `n`, then accumulate iteration `n-1`              |
    ///   | Update Only           | `count`     | Accumulate iteration `n`                                            |
    ///   | Projection Only       | `count + 2` | Release the slot of iteration `n-2`, then project iteration `n`     |
    ///
    /// The extra step of the first form completes the last accumulation without reading past the input range. With two
    /// copy slots the update can also precede the projections in a step.
    ///
    /// Only the tensor issuer runs the matrix loop for ordinary products. The whole matrix warp runs it for
    /// block-scaled products because all its threads pack the inputs.
    fn issue_products(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        run: &mut ProductRun<'_, 'c, 't>,
    ) -> Result<(), Error> {
        self.with_input_issuer(block, |this, block| {
            this.product_iterations(block, run.count, &[], |this, block, iteration, _| {
                this.copy_product_inputs(block, run, iteration)?;
                Ok(Vec::new())
            })?;
            this.claim_next_program(block)
        })?;

        let participants = run.step.matrix_participants();
        if run.step.pair.layout().rows() == 256 {
            // Elect once so the assembler can keep matrix descriptors in uniform registers across the loop.
            return self.with_participants(block, participants, |this, block| {
                this.elected(block, |this, block| this.issue_paired_rows(block, run))
            });
        }

        let schedule = run.step.schedule;
        let count = run.count;
        self.with_participants(block, participants, |this, block| {
            let zero = this.integer(block, 32, 0)?;
            let issues = schedule.issues();
            let release = if issues.iter().any(|issue| issue.guard() == Guard::AfterSecond) {
                this.integer(block, 32, 2)?
            } else {
                zero
            };
            this.product_event(block, run, ProductAction::WaitForInitial, zero)?;
            let end = this.add_offset(block, run.count, schedule.drain_steps())?;
            this.product_iterations(block, end, &[], |this, block, iteration, _| {
                for issue in issues {
                    let mut emit = |body: &mut DetachedBlock<'c, 't>| {
                        let step = if issue.offset() < 0 {
                            let distance = this.integer(body, 32, issue.offset().unsigned_abs() as u64)?;
                            append(body, arith::subi(iteration, distance, this.location)?)?
                        } else {
                            this.add_offset(body, iteration, issue.offset() as usize)?
                        };
                        if let Some(input) = issue.input() {
                            this.product_event(body, run, input, iteration)?;
                        }
                        for action in issue.actions() {
                            this.product_event(body, run, action, step)?;
                        }
                        Ok(())
                    };

                    let (bound, predicate) = match issue.guard() {
                        Guard::Always => {
                            emit(block)?;
                            continue;
                        }
                        Guard::BeforeEnd => (count, IntegerComparisonPredicate::UnsignedLessThan),
                        Guard::AfterFirst => (zero, IntegerComparisonPredicate::NotEqual),
                        Guard::AfterSecond => (release, IntegerComparisonPredicate::UnsignedGreaterThanOrEqual),
                    };
                    let active = append(block, arith::cmpi(iteration, bound, predicate, this.location)?)?;
                    this.when(block, active, emit)?;
                }

                Ok(Vec::new())
            })?;

            Ok(())
        })
    }

    /// Issues products for two groups of rows that share each staged right-hand side. Each group reads
    /// its projection, rescales its sum and publishes its update input independently.
    ///
    /// ```text
    ///                 One projection per group             Two projections per group
    ///     warmup      project 0 for both groups            project 0 for both groups
    ///     step n      update n → project n+1 for group 0   project n+1 for both groups
    ///                 update n → project n+1 for group 1   update n for both groups
    /// ```
    ///
    /// The issuer omits both projections at the end. PTX orders a matrix input read before a subsequent matrix
    /// output write by the same warp with the same CTA group size. With one projection per group, projection
    /// `n+1` can therefore overwrite the input of update `n`. Its commit also covers that update.
    ///
    /// With double buffering, projection `n+1` overwrites the input of update `n-1`. Both groups can compute
    /// their next rows during update `n`, but must acquire that update before rescaling either sum.
    fn issue_paired_rows(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        run: &mut ProductRun<'_, 'c, 't>,
    ) -> Result<(), Error> {
        let zero = self.integer(block, 32, 0)?;
        let one = self.integer(block, 32, 1)?;
        let buffered = run.step.pair.double_buffers_rows();

        self.product_event(block, run, ProductAction::WaitForInitial, zero)?;
        let active = append(block, arith::cmpi(run.count, zero, IntegerComparisonPredicate::NotEqual, self.location)?)?;
        self.when(block, active, |body| {
            self.product_event(body, run, ProductAction::WaitForInput, zero)?;
            self.product_event(body, run, ProductAction::Project, zero)?;
            if !buffered {
                self.product_event(body, run, ProductAction::Project, one)?;
            }

            Ok(())
        })?;

        self.product_iterations(block, run.count, &[], |this, block, iteration, _| {
            let next = this.add_offset(block, iteration, 1)?;
            let more = append(
                block,
                arith::cmpi(next, run.count, IntegerComparisonPredicate::UnsignedLessThan, this.location)?,
            )?;
            let first = append(block, arith::addi(iteration, iteration, this.location)?)?;
            let second = this.add_offset(block, first, 1)?;
            let following = this.add_offset(block, first, 2)?;

            if buffered {
                this.when(block, more, |body| {
                    this.product_event(body, run, ProductAction::WaitForInput, next)?;
                    this.product_event(body, run, ProductAction::Project, next)
                })?;
            }

            this.product_event(block, run, ProductAction::WaitForRows, second)?;
            this.product_event(block, run, ProductAction::Multiply, iteration)?;
            if !buffered {
                this.when(block, more, |body| {
                    this.product_event(body, run, ProductAction::WaitForInput, next)?;
                    this.product_event(body, run, ProductAction::Project, following)
                })?;
            }

            this.product_event(block, run, ProductAction::WaitForRows, following)?;
            this.product_event(block, run, ProductAction::Accumulate, next)?;
            if !buffered {
                this.when(block, more, |body| {
                    let last = this.add_offset(body, following, 1)?;
                    this.product_event(body, run, ProductAction::Project, last)
                })?;
            }

            Ok(Vec::new())
        })?;

        Ok(())
    }

    /// Emits a loop whose copies run ahead of its products and waits for the final sum. Every thread of the block runs
    /// the emitted code.
    ///
    /// The emitted code runs in the following order:
    ///
    ///   1. The copy warp initializes the ring barriers. It is the last warp before any store warpgroup. A block
    ///      barrier publishes the ring and final completion barriers together.
    ///   2. The copy warp and the product warp run separate loops over the same iterations. The copy warp then drains
    ///      the ring, i.e., it waits until the products of all slots finish, and invalidates the barriers. A second
    ///      warpgroup, when present, stores the preceding result during these loops.
    ///   3. The commit and the wait from the loop body run once. The product warp elects the thread that has issued
    ///      every product for the commit. The block barrier of the wait publishes the sum and lets the block reuse the
    ///      storage of the ring.
    ///
    /// In a cluster, the copy warp of each block transfers the part of its own block and credits the barrier of the
    /// first block. The product warp runs only there. The completion of each product arrives at both blocks.
    ///
    /// On compute capability 10.7 with PTX 9.4, a two-stage ring can refill the left input as soon as the tensor
    /// cores have read it. By then the product warp has already acquired the previous input barrier, so the copy warp
    /// can charge it for both new transfers. The right input still waits for full completion. The next product waits
    /// for both transfers, and only the full completion signal releases the sum.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that receives the operations.
    ///   - `plan`: Plan of the kernel.
    ///   - `ring`: Ring to emit.
    ///   - `body`: Body region of the loop.
    ///   - `carries`: Initial values of the loop.
    ///   - `counter`: Position of the induction variable in the loop inputs.
    ///   - `range`: Values of the induction variable.
    ///
    /// # Errors
    ///
    /// Returns an error if the simulated protocol of the loop is invalid.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn product_ring<Extension: GpuExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        ring: ProductRing,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        carries: &[Lowered<'c, 't>],
        counter: usize,
        range: Range<usize>,
    ) -> Result<(), Error> {
        debug_assert!(self.pair_base.is_none());

        let location = self.location;
        let ProductRing { product, completion: [commit, wait], stages, .. } = ring;
        let starts_sum = ring.initializes();
        let range = ring.iterations(range);
        let parent = self.current_instruction.replace(product);

        let destination = ring_destination(ring, body, carries);
        let owner = ValueId::new(body.id(), body.instructions()[product.index()].outputs()[0]);
        let completion = self.storage[plan.matrix.slots.get(&owner).unwrap_or(&owner)].memref();

        // Both issuers address the slots and the barriers with 32-bit shared memory addresses.
        let transport = plan.matrix.transports.get(&product).copied().unwrap_or(product);
        let transfers = plan.matrix.transfers[&transport];
        let [left_slots, right_slots, barriers] = self.ring_addresses(block, transport)?[..] else { unreachable!() };
        let slots = [left_slots, right_slots];

        // Explicit products have no row computations or projections. Only an early release of the left input
        // uses the two projection slots to mirror the release protocol, including the final drain.
        let early =
            self.early_tmem_release && stages == ProductBarrier::Projection.slots(stages) && range.len() > stages;
        let roles = self.synchronization[0].roles().clone();
        let arrivals = || {
            [ProductBarrier::Input, ProductBarrier::Projection, ProductBarrier::Release]
                .into_iter()
                .filter(|&barrier| early || barrier != ProductBarrier::Projection)
                .flat_map(|barrier| {
                    let first = barrier.offset(stages);
                    let arrivals = roles.arrivals(barrier);
                    (first..first + barrier.slots(stages)).map(move |index| (index, arrivals))
                })
        };

        self.with_participants(block, Participants::CopyWarp, |this, block| {
            this.elected(block, |this, block| this.set_product_barriers(block, barriers, arrivals(), true))
        })?;

        // The two warps have fenced their own barriers. The ring reads fresh transfers from global memory,
        // so neither block needs to publish ordinary shared writes to its partner.
        let completion = self.shared_pointer(block, completion)?;
        self.set_transaction_barriers(block, &[completion])?;
        self.record_pair_event(SynchronizationEvent::InitializeSignals)?;
        self.rendezvous(block)?;
        self.tmem_fence(block, Tcgen05FenceKind::After)?;
        let token = TmemToken::new(owner, completion);

        if self.deferred_store.is_some() {
            self.store_previous(block)?;
        }

        let [expected, transferred] = ring_bytes(ring, body, transfers, self.synchronization.len());
        let [reuse, copy] = copy_actions(expected, transferred);

        let mut synchronization = ProductSynchronization::new(product, stages, self.synchronization[0].roles().clone());
        let count = self.integer(block, 32, range.len() as u64)?;
        let mut windows = None;
        self.with_participants(block, Participants::CopyWarp, |this, block| {
            let mut values = this.region_values(block, plan, body, carries)?;
            let start = this.literal(block, DataType::I64, range.start as u64)?;
            this.product_iterations(block, count, &[], |this, block, iteration, _| {
                let depth = this.integer(block, 32, stages as u64)?;
                let reused = append(
                    block,
                    arith::cmpi(iteration, depth, IntegerComparisonPredicate::UnsignedGreaterThanOrEqual, location)?,
                )?;
                this.when(block, reused, |block| {
                    if early {
                        let previous = append(block, arith::subi(iteration, depth, location)?)?;
                        this.await_left_read(
                            block,
                            barriers,
                            &mut synchronization,
                            ProductAction::WaitForLeft,
                            previous,
                        )
                    } else {
                        this.await_product(block, barriers, &mut synchronization, reuse, iteration)
                    }
                })?;

                let sources = this.ring_windows(block, plan, ring, body, &mut values, (counter, start), iteration)?;
                let barrier = this.product_barrier(block, barriers, copy.barrier(), stages, iteration)?;

                // One election covers both inputs unless the warp has to wait again before it refills the right one.
                let groups: &[&[usize]] = if early { &[&[0], &[1]] } else { &[&[0, 1]] };
                for &axes in groups {
                    if axes[0] == 1 {
                        this.when(block, reused, |block| {
                            this.await_product(block, barriers, &mut synchronization, reuse, iteration)
                        })?;
                    }

                    this.elected(block, |this, block| {
                        synchronization.record_election(ProductRole::Copy);
                        if axes[0] == 0 {
                            this.expect_ring_inputs(block, barrier, expected)?;
                        }
                        for &axis in axes {
                            this.copy_ring_input(block, &sources, transfers, axis, slots, stages, iteration, barrier)?;
                        }

                        // The slot counts as published once both transfers have been issued. Replay also needs the
                        // position of the left transfer if that one runs ahead of the full release.
                        synchronization.record(if axes.contains(&1) { copy } else { ProductAction::CopyLeft });

                        Ok(())
                    })?;
                }

                windows = Some(sources);

                Ok(Vec::new())
            })?;

            // Each slot still holds the inputs of its last iteration. Its completion signal must arrive before the
            // storage of the barrier can hold anything else.
            let drained = stages.min(range.len());
            let remaining = this.integer(block, 32, drained as u64)?;
            this.product_iterations(block, remaining, &[], |this, block, slot, _| {
                let step = this.add_offset(block, slot, range.len() - drained + 1)?;
                if early {
                    let iteration = this.add_offset(block, slot, range.len() - drained)?;
                    let action = ProductAction::DrainLeft;
                    this.await_left_read(block, barriers, &mut synchronization, action, iteration)?;
                }
                this.await_product(block, barriers, &mut synchronization, ProductAction::Drain, step)?;
                Ok(Vec::new())
            })?;

            this.elected(block, |this, block| {
                synchronization.record_election(ProductRole::Copy);
                synchronization.record_effect(ProductRole::Copy);
                this.set_product_barriers(block, barriers, arrivals(), false)
            })
        })?;

        self.with_participants(block, Participants::ProductWarp, |this, block| {
            this.product_iterations(block, count, &[], |this, block, iteration, _| {
                this.await_product(block, barriers, &mut synchronization, ProductAction::WaitForInput, iteration)?;
                this.tmem_fence(block, Tcgen05FenceKind::After)?;

                this.elected(block, |this, block| {
                    synchronization.record_election(ProductRole::Product);
                    let first = starts_sum.then_some(iteration);
                    this.record_store(StoreAction::Multiply);
                    this.accumulate_ring_product(block, transfers, slots, stages, iteration, destination, first)?;
                    if early {
                        synchronization.record(ProductAction::Multiply);
                    }

                    Ok(())
                })?;

                // The commits cover the product because every election of a warp picks the same thread. On compute
                // capability 10.0, a single election for both made long products slower.
                this.elected(block, |this, block| {
                    if early {
                        let action = ProductAction::ReleaseLeft;
                        let (_, left) = this.product_site(block, barriers, &mut synchronization, action, iteration)?;
                        if this.pair_rank.is_some() {
                            let mask = this.pair_mask(block, 0b11)?;
                            this.void_intrinsic(block, "llvm.nvvm.tcgen05.commit.smem.a.read.mc.cg2", &[left, mask])?;
                        } else {
                            this.void_intrinsic(block, "llvm.nvvm.tcgen05.commit.smem.a.read.cg1", &[left])?;
                        }
                    }

                    let step = this.add_offset(block, iteration, ProductAction::Accumulate.distance(stages))?;
                    let (_, release) =
                        this.product_site(block, barriers, &mut synchronization, ProductAction::Accumulate, step)?;
                    this.commit_products(block, release)
                })?;

                Ok(Vec::new())
            })?;

            Ok(())
        })?;

        synchronization.simulate()?;

        // The checks of the block see one product that starts in the loop and completes at the final wait.
        let [left, right] = windows.unwrap();
        self.record_tmem_product(
            owner,
            destination,
            |rank| input_slice(&left, 0, rank),
            |rank| input_slice(&right, 1, rank),
            !starts_sum,
            None,
            None,
        )?;

        self.current_instruction = Some(commit);
        self.tmem_commit(block, &token, Participants::ProductWarp)?;
        self.current_instruction = Some(wait);
        self.tmem_wait(block, &token, plan.choices.barrier_tests())?;
        self.current_instruction = parent;

        Ok(())
    }

    /// Returns the 32-bit shared memory addresses of the buffers that belong to the rings with the copies of
    /// `transport`, starting with the slots of both inputs.
    pub(super) fn ring_addresses(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        transport: InstructionId,
    ) -> Result<Vec<KernelValue<'c, 't>>, Error> {
        let word = self.mlir_context.signless_integer_type(32);
        let mut addresses = Vec::with_capacity(3);
        for &buffer in &self.instruction_scratch[&transport] {
            let address = append(block, memref::extract_aligned_pointer_as_index(buffer, self.location)?)?;
            addresses.push(append(block, arith::index_castui(address, word, self.location)?)?);
        }
        Ok(addresses)
    }

    /// Evaluates the index arithmetic of the loop body for one iteration of a [`ProductRing`] and returns the windows
    /// that the product reads. Only the copy warp of a ring or a stream runs the emitted code.
    ///
    /// # Parameters
    ///
    ///   - `values`: Values of the body, which receive the results of this iteration.
    ///   - `counter`: Position of the induction variable in the loop inputs and its first value in the ring.
    ///   - `iteration`: Zero-based iteration of this ring as a 32-bit integer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ring_windows<Extension: GpuExtension>(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        plan: &Plan,
        ring: ProductRing,
        body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
        values: &mut [Option<Lowered<'c, 't>>],
        (counter, start): (usize, KernelValue<'c, 't>),
        iteration: KernelValue<'c, 't>,
    ) -> Result<[Reference<'c, 't>; 2], Error> {
        let input = body.input_ids()[counter];
        let index = append(block, arith::extui(iteration, start.r#type()?, self.location)?)?;
        let index = append(block, arith::addi(start, index, self.location)?)?;
        values[input.index()] = Some(Lowered::Array(Buffer {
            owner: ValueId::new(body.id(), input),
            storage: Storage::View(Rc::new(ScalarView::Uniform(index))),
            r#type: array_type(body, input),
        }));

        // The loads of the body only select windows.
        for (index, instruction) in body.instructions().iter().enumerate() {
            let id = InstructionId::new(body.id(), index);
            if ring.predicate == Some(id) || matches!(instruction.operation(), KernelOperation::Extension(_)) {
                continue;
            }
            self.current_instruction = Some(id);
            self.instruction(block, plan, body, index, values, &mut None)
                .map_err(|error| error.at_instruction(id, instruction.provenance()))?;
        }
        self.current_instruction = Some(ring.product);

        let &[left, right, ..] = body.instructions()[ring.product.index()].inputs() else { unreachable!() };
        Ok([left, right].map(|input| values[input.index()].as_ref().unwrap().reference().clone()))
    }

    /// Lets the input barrier of one iteration of a [`ProductRing`] expect the `expected` bytes from [`ring_bytes`].
    ///
    /// All blocks credit the barrier of the first one, which therefore expects the bytes of all of them. `barrier`
    /// points to the barrier in the shared memory of the calling block. A single thread must run the emitted code.
    pub(super) fn expect_ring_inputs(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
        expected: usize,
    ) -> Result<(), Error> {
        let bytes = self.integer(block, 32, expected as u64)?;
        if let Some(rank) = self.pair_rank {
            let zero = self.index(block, 0)?;
            let first = append(block, arith::cmpi(rank, zero, IntegerComparisonPredicate::Equal, self.location)?)?;
            self.when(block, first, |block| self.expect_transfer(block, barrier, bytes))
        } else {
            self.expect_transfer(block, barrier, bytes)
        }
    }

    /// Issues the copy of one input for one iteration of a [`ProductRing`]. Each block transfers its own part and
    /// credits the barrier of the first block. A single thread must run the emitted code after
    /// [`Self::expect_ring_inputs`].
    ///
    /// # Parameters
    ///
    ///   - `sources`: Windows of both inputs from [`Self::ring_windows`].
    ///   - `transfers`: Copies of both inputs in one block.
    ///   - `axis`: Position of the input to copy.
    ///   - `slots`: 32-bit shared addresses of the slots of both inputs.
    ///   - `stages`: Number of slots.
    ///   - `iteration`: Iteration that selects the slot, as a 32-bit integer.
    ///   - `barrier`: Pointer to the input barrier of the iteration in the shared memory of the calling block.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn copy_ring_input(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        sources: &[Reference<'c, 't>; 2],
        transfers: [MatrixCopy; 2],
        axis: usize,
        slots: [KernelValue<'c, 't>; 2],
        stages: usize,
        iteration: KernelValue<'c, 't>,
        barrier: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let matrix = transfers[axis];
        let window = self.partition_matrix(block, &sources[axis], axis, matrix)?;
        let starts = self.matrix_origin(block, &window)?;
        let slot = self.product_slot(block, slots[axis], iteration, stages, matrix.bytes())?;
        let slot = self.shared_pointer_at(block, slot)?;
        let barrier = if self.pair_rank.is_some() {
            let leader = self.integer(block, 32, 0)?;
            self.mapped_barrier(block, barrier, leader)?
        } else {
            barrier
        };

        self.copy_matrix(block, matrix, &starts, slot, barrier, TmaLoad::Matrix(self.tmem_group()))
    }

    /// Issues the product of one iteration of a [`ProductRing`] without a commit. A single thread must run the emitted
    /// code, and an election must have selected it (e.g., [`Lowering::elected`]). The assembler can then keep the
    /// descriptors in uniform registers across all the instructions of one product.
    ///
    /// # Parameters
    ///
    ///   - `transfers`: Copies that wrote the slots.
    ///   - `slots`: 32-bit shared addresses of the slots of both inputs.
    ///   - `stages`: Number of slots.
    ///   - `iteration`: Iteration that selects the slot, as a 32-bit integer.
    ///   - `destination`: Tensor memory that holds the sum.
    ///   - `first`: Zero-based iteration of this ring if its first product starts a new sum, or [`None`] if all
    ///     products add to the sum that precedes the loop.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn accumulate_ring_product(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        transfers: [MatrixCopy; 2],
        slots: [KernelValue<'c, 't>; 2],
        stages: usize,
        iteration: KernelValue<'c, 't>,
        destination: &Tmem<'c, 't>,
        first: Option<KernelValue<'c, 't>>,
    ) -> Result<(), Error> {
        let left = self.product_slot(block, slots[0], iteration, stages, transfers[0].bytes())?;
        let right = self.product_slot(block, slots[1], iteration, stages, transfers[1].bytes())?;
        let accumulate = if let Some(iteration) = first {
            let zero = self.integer(block, 32, 0)?;
            let later = arith::cmpi(iteration, zero, IntegerComparisonPredicate::NotEqual, self.location)?;
            Accumulate::Runtime(append(block, later)?)
        } else {
            Accumulate::Constant(true)
        };

        self.tmem_accumulate_tiles(block, transfers, [left, right], destination, accumulate)
    }

    /// Waits for the last read of the left input of `iteration` and records `action`. The copy warp acquires each such
    /// signal once, either before refilling the slot with [`ProductAction::WaitForLeft`] or before invalidating its
    /// barrier at the end of [`Self::product_ring`] with [`ProductAction::DrainLeft`]. Unlike [`Self::await_product`],
    /// this function takes the iteration that issued the product instead of the current step.
    fn await_left_read(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barriers: KernelValue<'c, 't>,
        synchronization: &mut ProductSynchronization,
        action: ProductAction,
        iteration: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let stages = synchronization.stages();
        let barrier = self.product_barrier(block, barriers, action.barrier(), stages, iteration)?;
        let phase = self.product_phase(block, iteration, stages)?;
        synchronization.record(action);
        self.await_completion(block, barrier, phase)
    }

    /// Waits for the barrier that `action` acquires in a [`ProductRing`] and records the wait. The other parameters are
    /// those of [`Self::product_site`].
    ///
    /// In a pair, both blocks credit the inputs to the barrier of the first block and its commits signal both blocks.
    /// Every wait of the ring therefore has cluster scope.
    pub(super) fn await_product(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barriers: KernelValue<'c, 't>,
        synchronization: &mut ProductSynchronization,
        action: ProductAction,
        step: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let (iteration, barrier) = self.product_site(block, barriers, synchronization, action, step)?;
        let phase = self.product_phase(block, iteration, synchronization.stages())?;
        self.await_completion(block, barrier, phase)
    }
}

/// Returns the accumulator of the product in `ring` among the initial values of its loop.
pub(super) fn ring_destination<'o, 'c, 't, Extension: KernelExtension>(
    ring: ProductRing,
    body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    carries: &'o [Lowered<'c, 't>],
) -> &'o Tmem<'c, 't> {
    let &[_, _, accumulator, ..] = body.instructions()[ring.product.index()].inputs() else { unreachable!() };
    let position = body.input_ids().iter().position(|&input| input == accumulator).unwrap();
    let Lowered::Tmem(destination) = &carries[position] else { unreachable!() };
    destination
}

/// Returns the size in bytes of both inputs of the product in `ring` and the number of bytes that `transfers` copy for
/// it in all `blocks`. The product needs both inputs in full. Each block transfers its own part.
pub(super) fn ring_bytes<Extension: KernelExtension>(
    ring: ProductRing,
    body: RegionRef<'_, ArrayIrValue<Array>, KernelOperation<Extension>>,
    transfers: [MatrixCopy; 2],
    blocks: usize,
) -> [usize; 2] {
    let inputs = body.instructions()[ring.product.index()].inputs().iter().zip(transfers);
    let expected = inputs.map(|(&input, copy)| {
        array_type(body, input).element_count().unwrap().unwrap() * (copy.data_type().bit_width() / 8)
    });
    [expected.sum(), blocks * transfers.map(MatrixCopy::bytes).iter().sum::<usize>()]
}

/// Returns whether an operation computes a dimension or converts one from or to a scalar.
pub(super) fn is_dimension_arithmetic<Extension: KernelExtension>(operation: &KernelOperation<Extension>) -> bool {
    matches!(
        operation,
        KernelOperation::Portable(
            ArrayIrOperation::Dimension(_)
                | ArrayIrOperation::DimensionFromScalar(_)
                | ArrayIrOperation::DimensionToScalar(_),
        ),
    )
}

#[cfg(test)]
pub(super) mod tests {
    use std::iter::successors;
    use std::num::NonZeroUsize;

    use pretty_assertions::assert_eq;

    use ryft_core::DataType::{BF16, F32, U32, U64};
    use ryft_core::{
        Add, ArrayIrType, ArrayType, Compare, Context as CoreContext, ConvertElementType, DataType, DimensionBounds,
        DimensionFromScalar, DimensionToScalar, DimensionVariable, Div, Mul, NamedAxes, NestedTracingContext,
        ProgramError, ReferenceRead, ReferenceWrite, StagingContext, Sub, Tracer, TracingContext, bf16,
    };
    use ryft_kernels::KernelOperation::Extension;
    use ryft_kernels::{
        BoundaryPolicy, Grid, GridAxis, KernelCallOperation, KernelCompilationError, KernelCompiler,
        KernelCompilerConfiguration, KernelContextExtension, KernelDefinition, KernelInstructionLocation,
        KernelParameter, KernelParameterAccess, KernelSchedule, KernelSetting, KernelTracer, MappingExpression,
        ParameterWindow, TileLoadOperation,
    };
    use ryft_macros::kernel;
    use ryft_mlir::dialects::builtin::VectorTypeDimension;
    use ryft_mlir::dialects::nvvm::{SharedSpace, Tcgen05FenceKind};
    use ryft_mlir::{Block, BlockArgumentRef, Context, Module, OperationResultRef, Region, Type};

    #[cfg(feature = "xla")]
    use ryft_core::{f8e4m3fn, f8e8m0fnu};
    #[cfg(feature = "xla")]
    use ryft_xla::KernelCompilerBinding;

    use crate::kernels::gpu::authoring::trace_event;
    use crate::kernels::gpu::lowering::tests::{
        Site, assert_serializes, constant_offset, double_projection_definition, evaluate, integer_constant, loop_id,
        lowering, producer, proven_paths, scaled_projection_definition, thread_sites,
    };
    use crate::kernels::gpu::operations::GpuOperation::Tmem;
    use crate::kernels::gpu::scheduling::{
        LoopSchedule, LoopWork, ProductSchedule, Schedule, SharedOffset, TensorColumn, WarpLayout, WarpRole,
    };
    use crate::kernels::gpu::tests::{is_named, named_operations, operations, projection_definition};
    use crate::kernels::gpu::{Compiler, Exponential, GpuOperation, Mma, Target};

    #[cfg(feature = "xla")]
    use crate::kernels::gpu::tests::{gpu_session, run_gpu_kernel};
    #[cfg(feature = "xla")]
    use crate::xla::MosaicGpuCustomCallAdapter;

    use super::*;

    /// Value in the body of a loop at the top level of a kernel.
    type LoopTracer = Tracer<NestedTracingContext<TracingContext<ArrayIrValue<Array>, KernelOperation<GpuOperation>>>>;

    /// Restores a matrix of 128 rows and 32 columns from cells of 8 rows and 8 columns.
    #[kernel(crate = "ryft_kernels", inline)]
    fn cells(row: &Array) -> Array {
        row.reshape([4, 16, 8, 8]).transpose([1, 2, 0, 3]).reshape([128, 32])
    }

    /// Replaces the matrix of every iteration with its product with one tile, which the entry block selects at runtime.
    #[kernel(crate = "ryft_kernels", inline(cells))]
    fn updated_products(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[input(data_type = U32, rank = 1)] left_row: &Array,
        #[input(data_type = U32, rank = 2)] right_rows: &Array,
        #[input(data_type = U32, rank = 1)] iterations: &Array,
        #[inout(data_type = BF16, rank = 2)] matrices: &mut Array,
    ) {
        let left_tiles = left.tiles([1, 4096]).pad(0.0);
        let right_tiles = right.tiles([1, 4096]).pad(0.0);
        let row_tiles = right_rows.tiles([1, 1]).pad(0);
        let inputs = matrices.tiles([1, 16384]).pad(0.0);
        let outputs = matrices.tiles([1, 16384]);
        let count = iterations.load().reshape([]);
        let left_matrix = cells(left_tiles.load([left_row.load().reshape([]), 0u32]));
        let mut index = 0u32;
        #[bound(16)]
        while index < count {
            let row = row_tiles.load([0u32, index]).reshape([]);
            let right_matrix = cells(right_tiles.load([row, 0u32]));
            let factors = inputs.load([index, 0u32]).reshape([128, 128]);
            let product = left_matrix.dot::<f32>(right_matrix.transpose([1, 0]));
            outputs.store([index, 0u32], (((factors as f32) * product) as bf16).reshape([1, 16384]));
            index += 1u32;
        }
    }

    /// Adds products of transposed matrices, whose columns have factors, with tiles that two tables select.
    #[kernel(crate = "ryft_kernels", inline(cells))]
    fn scaled_sum(
        #[input(data_type = BF16, rank = 2)] matrices: &Array,
        #[input(data_type = F32, rank = 2)] factors: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[input(data_type = U32, rank = 2)] left_rows: &Array,
        #[input(data_type = U32, rank = 2)] right_rows: &Array,
        #[input(data_type = U32, rank = 1)] iterations: &Array,
        #[output(data_type = BF16, shape = [128, 32])] output: &mut Array,
    ) {
        let matrix_tiles = matrices.tiles([1, 16384]).pad(0.0);
        let factor_tiles = factors.tiles([1, 256]).pad(0.0);
        let right_tiles = right.tiles([1, 4096]).pad(0.0);
        let left_row_tiles = left_rows.tiles([1, 1]).pad(0);
        let right_row_tiles = right_rows.tiles([1, 1]).pad(0);
        let count = iterations.load().reshape([]);
        let mut sum = zeros::<f32>([128, 32]);
        let mut index = 0u32;
        #[bound(16)]
        while index < count {
            let left_row = left_row_tiles.load([0u32, index]).reshape([]);
            let right_row = right_row_tiles.load([0u32, index]).reshape([]);
            let matrix =
                matrix_tiles.load([left_row, 0u32]).reshape([2, 128, 64]).transpose([0, 2, 1]).reshape([128, 128]);
            let factor = factor_tiles
                .load([left_row, 0u32])
                .reshape([2, 1, 128])
                .broadcast([2, 64, 128], [0, 1, 2])
                .reshape([128, 128]);
            let right_matrix = cells(right_tiles.load([right_row, 0u32]));
            sum += (((matrix as f32) * factor) as bf16).dot::<f32>(right_matrix);
            index += 1u32;
        }
        output.store(sum as bf16);
    }

    /// Multiplies matrices with one explicit product for each `depth` columns of the left-hand side.
    ///
    /// Each program computes one output tile. The first product replaces the contents of the accumulator. `accumulate`
    /// receives the accumulator, both matrices and a scalar index, and it adds the products of the other `iterations`.
    pub(crate) fn explicit_products(
        tile: [usize; 3],
        iterations: usize,
        accumulate: impl FnOnce(&[KernelTracer<GpuOperation>]) -> Result<(), ProgramError>,
    ) -> KernelDefinition<GpuOperation> {
        product_tiles(tile, iterations + 1, [2, 2], false, |state| {
            let zero = state[0].context().scalar::<i64>(0)?;
            issue_product(&zero, state, tile, false, &[TmemOperation::Commit, TmemOperation::Wait])?;
            accumulate(state)
        })
    }

    /// Runs `products` on a grid of disjoint output tiles. Each program contracts `iterations` pairs of input tiles
    /// into a single accumulator and stores the result.
    fn product_tiles(
        [rows, columns, depth]: [usize; 3],
        iterations: usize,
        tiles: [usize; 2],
        read_back: bool,
        products: impl FnOnce(&[KernelTracer<GpuOperation>]) -> Result<(), ProgramError>,
    ) -> KernelDefinition<GpuOperation> {
        let length = iterations * depth;
        let grid = Grid::new(tiles.map(GridAxis::parallel).to_vec()).unwrap();
        let [row, column] = [0, 1].map(MappingExpression::GridCoordinate);
        let zero = MappingExpression::Constant(0);
        let parameters = [
            ([tiles[0] * rows, length], [rows, length], [row.clone(), zero.clone()], KernelParameterAccess::ReadOnly),
            ([length, tiles[1] * columns], [length, columns], [zero, column.clone()], KernelParameterAccess::ReadOnly),
            ([tiles[0] * rows, tiles[1] * columns], [rows, columns], [row, column], KernelParameterAccess::WriteOnly),
        ]
        .map(|(shape, block_shape, indices, access)| {
            let window = ParameterWindow::BlockIndices {
                block_shape: block_shape.to_vec(),
                boundary: BoundaryPolicy::InBounds,
                indices: indices.to_vec(),
            };
            (ArrayType::new_static(BF16, shape), access, window)
        });

        let call = KernelCallOperation::from_windows(grid, parameters.to_vec(), vec![]).unwrap();
        KernelDefinition::trace(call, |(references, coordinates)| {
            let [left, right, output] = references.as_slice() else { unreachable!() };
            let context = output.context();
            let allocation = TmemOperation::Allocate { rows: rows as u16, columns: columns as u16, data_type: F32 };
            let accumulator = context.bind(Extension(Tmem(allocation.into())), vec![], &[])?.remove(0);
            let offset = coordinates[0].to_scalar()?.convert_element_type(DataType::I64)?;
            let state = [accumulator, left.clone(), right.clone(), offset];
            products(&state)?;

            let result = context.bind(Extension(Tmem(TmemOperation::Load.into())), vec![], &state[..1])?;
            output.write(&result[0].convert_element_type(BF16)?)?;
            if read_back {
                output.read()?;
            }
            context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &state[..1])?;
            Ok(())
        })
        .unwrap()
    }

    /// Multiplies the tiles at `index` along the contraction and applies the operations in `completion` to the token.
    pub(crate) fn issue_product<C>(
        index: &Tracer<C>,
        state: &[Tracer<C>],
        [rows, columns, depth]: [usize; 3],
        accumulate: impl Into<Accumulation>,
        completion: &[TmemOperation],
    ) -> Result<(), ProgramError>
    where
        C: NamedAxes
            + StagingContext<
                Type = ArrayIrType,
                Constant = ArrayIrValue<Array>,
                Operation = KernelOperation<GpuOperation>,
            >,
    {
        let context = index.context();
        let zero = context.scalar::<i64>(0)?;
        let left = context.tile_load(&state[1], [rows, depth], &[zero.clone(), index.clone()], None::<bf16>)?;
        let right = context.tile_load(&state[2], [depth, columns], &[index.clone(), zero], None::<bf16>)?;
        let accumulate = accumulate.into();
        let product = Extension(Tmem(TmemOperation::Mma { accumulate, left_in_tmem: false }.into()));
        let mut inputs = vec![left, right, state[0].clone()];
        if accumulate == Accumulation::Runtime {
            inputs.push(index.greater_than(&context.scalar::<i64>(0)?)?);
        }
        let token = context.bind(product, vec![], &inputs)?;
        for &operation in completion {
            context.bind(Extension(Tmem(operation.into())), vec![], &token)?;
        }
        Ok(())
    }

    /// Adds one product in each of `iterations` iterations. The loop body also runs `extend`.
    pub(crate) fn accumulating_loop(
        tile: [usize; 3],
        iterations: usize,
        mut extend: impl FnMut(&LoopTracer, &mut Vec<LoopTracer>) -> Result<(), ProgramError>,
    ) -> KernelDefinition<GpuOperation> {
        explicit_products(tile, iterations, |state| {
            state[0].context().for_loop(1..iterations + 1, None, state.to_vec(), |index, mut state| {
                issue_product(&index, &state, tile, true, &[TmemOperation::Commit, TmemOperation::Wait])?;
                extend(&index, &mut state)?;
                Ok(state)
            })?;
            Ok(())
        })
    }

    /// Starts the sum on the first iteration of a product loop.
    pub(crate) fn runtime_product(
        tile: [usize; 3],
        iterations: usize,
        tiles: [usize; 2],
        read_back: bool,
    ) -> KernelDefinition<GpuOperation> {
        product_tiles(tile, iterations, tiles, read_back, |state| {
            state[0].context().for_loop(0..iterations, None, state.to_vec(), |index, state| {
                let completion = [TmemOperation::Commit, TmemOperation::Wait];
                issue_product(&index, &state, tile, Accumulation::Runtime, &completion)?;
                Ok(state)
            })?;
            Ok(())
        })
    }

    /// Computes four disjoint tiles with a product ring and a full-width `BF16` store per program.
    pub(crate) fn streamed_product(blocks: usize, columns: usize) -> KernelDefinition<GpuOperation> {
        accumulating_loop([128 * blocks, columns, 64], 3, |_, _| Ok(()))
    }

    /// Computes the product at `leading(0)` before a loop that adds the one at `next(index)` for `index` in `1..4`.
    fn continued_loop(
        leading: impl FnOnce(&KernelTracer<GpuOperation>) -> Result<KernelTracer<GpuOperation>, ProgramError>,
        mut next: impl FnMut(&LoopTracer) -> Result<LoopTracer, ProgramError>,
    ) -> KernelDefinition<GpuOperation> {
        let tile = [128, 128, 64];
        let completion = [TmemOperation::Commit, TmemOperation::Wait];
        explicit_products(tile, 3, |state| {
            let context = state[0].context();
            issue_product(&leading(&context.scalar::<i64>(0)?)?, state, tile, false, &completion)?;
            context.for_loop(1..4, None, state.to_vec(), |index, state| {
                issue_product(&next(&index)?, &state, tile, true, &completion)?;
                Ok(state)
            })?;
            Ok(())
        })
    }

    /// Converts `index` to a dimension within `bounds` and back.
    fn checked_index<C>(index: &Tracer<C>, bounds: Range<usize>) -> Result<Tracer<C>, ProgramError>
    where
        C: StagingContext<
                Type = ArrayIrType,
                Constant = ArrayIrValue<Array>,
                Operation = KernelOperation<GpuOperation>,
            >,
    {
        let bounds = DimensionBounds::new(bounds.start, Some(bounds.end)).unwrap();
        index.to_dimension(DimensionVariable::new("index", bounds))?.to_scalar()
    }

    /// Issues one product of 128 rows and columns. Its right tile starts at row `4 * index` of the parameter, which
    /// `tile_load` cannot express.
    fn issue_offset_product<C>(index: &Tracer<C>, state: &[Tracer<C>], accumulate: bool) -> Result<(), ProgramError>
    where
        C: NamedAxes
            + StagingContext<
                Type = ArrayIrType,
                Constant = ArrayIrValue<Array>,
                Operation = KernelOperation<GpuOperation>,
            >,
    {
        let context = index.context();
        let zero = context.scalar::<i64>(0)?;
        let left = context.tile_load(&state[1], [128, 64], &[zero.clone(), index.clone()], None::<bf16>)?;
        let [row, column] = [(index.mul(&context.scalar::<i64>(4)?)?, 13), (zero, 1)].map(|(start, end)| {
            let bounds = DimensionBounds::new(0, Some(end)).unwrap();
            start.to_dimension(DimensionVariable::new("start", bounds))
        });
        let load = TileLoadOperation::new(vec![64, 128], BoundaryPolicy::InBounds)?;
        let inputs = [state[2].clone(), row?, column?, context.scalar::<bf16>(0)?];
        let right = context.bind(load, vec![], &inputs)?.remove(0);
        let product = TmemOperation::Mma { accumulate: accumulate.into(), left_in_tmem: false };
        let token = context.bind(Extension(Tmem(product.into())), vec![], &[left, right, state[0].clone()])?;
        for operation in [TmemOperation::Commit, TmemOperation::Wait] {
            context.bind(Extension(Tmem(operation.into())), vec![], &token)?;
        }
        Ok(())
    }

    /// Each group rescales its own sum between projections of the same staged keys.
    #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
    fn paired_rows<const KEYS: usize>(
        #[input(data_type = BF16, rank = 2)] queries: &Array,
        #[input(data_type = BF16, rank = 2)] keys: &Array,
        #[input(data_type = BF16, rank = 2)] values: &Array,
        #[output(data_type = F32, shape = [256, 128])] output: &mut Array,
    ) {
        let query = queries.load();
        let key_tiles = keys.tiles([KEYS, 128]).pad(0.0);
        let value_tiles = values.tiles([KEYS, 128]).pad(0.0);
        let mut total = zeros::<f32>([256, 128]);
        let mut scale = zeros::<f32>([256, 1]);
        for index in 0..4 {
            let key = key_tiles.load([index as u32, 0u32]);
            let value = value_tiles.load([index as u32, 0u32]);
            let weights = query.dot::<f32>(key.transpose([1, 0]));
            let peak = weights.reduce_max_keep_dims([1]);
            total = total * peak + (weights as bf16).dot::<f32>(value);
            scale += peak;
        }
        output.store(total / scale);
    }

    /// The larger rings require the full shared memory budget of a Blackwell block.
    fn ring_target() -> Target {
        Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap()
    }

    /// Keeps one computation warpgroup per block with either arrangement of the matrix issuers.
    fn ring_launch(blocks: usize) -> Launch {
        Launch::new(128).unwrap().with_blocks_per_cluster(blocks as u32).unwrap()
    }

    /// Returns the types of `shapes`.
    fn types<const COUNT: usize>(shapes: [(DataType, &[usize]); COUNT]) -> [ArrayType; COUNT] {
        shapes.map(|(data_type, shape)| ArrayType::new_static(data_type, shape.to_vec()))
    }

    /// Checks the tensor memory allocation and returns whether each matrix instruction adds to its previous contents.
    fn accumulating_products(definition: &KernelDefinition, columns: i64) -> Vec<bool> {
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        Compiler.report(&kernel, &target, &options, &schedule).require_applied("product_pipeline").unwrap();
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        assert!(module.verify().unwrap());
        let [allocation] = named_operations(&module, "nvvm.tcgen05.alloc");
        assert_eq!(integer_constant(allocation.operand_value(1).unwrap()), columns);
        let accumulates = operations(&module)
            .into_iter()
            .filter(|operation| {
                operation.name().as_str() == Ok("llvm.call_intrinsic")
                    && operation.string_attribute("intrin").unwrap().string().as_str()
                        == Ok("llvm.nvvm.tcgen05.mma.tensor")
            })
            .map(|operation| integer_constant(operation.operand_value(4).unwrap()) != 0)
            .collect();
        assert_serializes(&module);
        accumulates
    }

    /// Counts tensor and shared input issues before each completion signal in program order.
    fn product_groups(module: &Module<'_, '_>) -> Vec<[usize; 2]> {
        let mut groups = Vec::new();
        let mut issued = [0, 0];
        for operation in operations(module) {
            match operation.name().as_str().unwrap() {
                "llvm.call_intrinsic" => match operation.string_attribute("intrin").unwrap().string().as_str().unwrap()
                {
                    "llvm.nvvm.tcgen05.mma.tensor" => issued[0] += 1,
                    "llvm.nvvm.tcgen05.mma.shared" => issued[1] += 1,
                    _ => {}
                },
                "nvvm.tcgen05.commit" => {
                    groups.push(issued);
                    issued = [0, 0];
                }
                _ => {}
            }
        }
        assert_eq!(issued, [0, 0]);
        groups
    }

    #[test]
    fn test_lowering_product_pipeline_updated_products() {
        let types = types([
            (BF16, &[8, 4096]),
            (BF16, &[8, 4096]),
            (U32, &[1]),
            (U32, &[1, 16]),
            (U32, &[1]),
            (BF16, &[16, 16384]),
        ]);
        let [left, right, left_row, right_rows, iterations, matrices] = &types;
        let definition = updated_products::definition(left, right, left_row, right_rows, iterations, matrices).unwrap();

        // Each iteration updates a different tile. The first instruction overwrites the previous product and the
        // second adds the contribution of the remaining 16 elements.
        assert_eq!(accumulating_products(&definition, 512), [false, true]);
    }

    #[test]
    fn test_lowering_product_pipeline_scaled_sum() {
        let types = types([
            (BF16, &[32, 16384]),
            (F32, &[32, 256]),
            (BF16, &[8, 4096]),
            (U32, &[1, 16]),
            (U32, &[1, 16]),
            (U32, &[1]),
        ]);
        let [matrices, factors, right, left_rows, right_rows, iterations] = &types;
        let definition = scaled_sum::definition(matrices, factors, right, left_rows, right_rows, iterations).unwrap();

        // The 32-column sum and two packed 64-column inputs fit in a single 256-column allocation.
        let products = accumulating_products(&definition, 256);
        assert!(!products.is_empty());
        assert!(products.iter().all(|&accumulates| accumulates));
    }

    #[test]
    fn test_plan_plan_product_pipeline() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(5).unwrap());

        // Three pairs of input tiles, two aligned scalar slots and eleven barriers.
        let bytes = 3 * 2 * 32 * 32 * 2 + 2 * 16 + 11 * 8;
        let exact = schedule.with_maximum_scratch_bytes(bytes);
        let plan = Plan::new(&kernel, &target, &options, &exact).unwrap();
        assert!(plan.pairs_products());
        assert_eq!(plan.shared_memory.bytes, bytes);
        assert!(plan.pipelines.is_empty());
        assert!(plan.instruction_scratch.is_empty());

        // Neither the product pipeline nor ordinary lowering fits below the exact budget.
        for budget in [bytes - 1, 0] {
            let limited = schedule.with_maximum_scratch_bytes(budget);
            assert!(matches!(
                Plan::new(&kernel, &target, &options, &limited),
                Err(Error::SharedMemory { required, maximum }) if maximum == budget && required > maximum,
            ));
        }
    }

    #[test]
    fn test_plan_plan_product_pipeline_fallback() {
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let required = options.clone().with_loop_schedule(LoopSchedule::Products(ProductSchedule::SingleBlock));
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());

        // A reduction across rows needs other lanes. A writable input cannot be held as an immutable snapshot.
        let columns = projection_definition::<0, 32, 1>(32, 32);
        let rows = projection_definition::<1, 32, 1>(32, 32);
        let writable = rows.with_parameter_access(0, KernelParameterAccess::ReadWrite).unwrap();
        for (definition, reason) in [
            (columns, "requires exclusive carries and independent rows"),
            (writable, "a read-write parameter can change a staged input"),
        ] {
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            assert!(!plan.pairs_products());
            assert_eq!(Some(plan.launch()), options.launch());
            assert_eq!(plan.pipelines.len(), 1);
            assert_eq!(plan.pipeline_stages(), 3);

            let (first, _) = definition
                .body()
                .entry_region_ref()
                .instructions_in_closure()
                .find(|(id, _)| plan.matrix.placement.contains(*id))
                .unwrap();
            assert_eq!(plan.product_fallback, Some((first, reason)));

            // The pin permits either implementation. A required product schedule must reject the same mismatch.
            let error = Compiler.admit(&kernel, &target, &required, &schedule).unwrap_err();
            let KernelCompilationError::Unsupported { location: Some(location), requested, .. } = error else {
                panic!("unexpected error: {error:?}");
            };
            assert_eq!(location.instruction(), first);
            assert_eq!(requested, format!("cannot apply `Products(SingleBlock)` ({reason})"));
        }
    }

    #[test]
    fn test_plan_plan_product_pipeline_stages() {
        let definition = scaled_projection_definition::<0>();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default()
            .with_mma(Mma::Tmem)
            .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SingleBlock));
        let id = loop_id(&definition);

        let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::new()).unwrap();
        assert_eq!(plan.launch(), Launch::new(192).unwrap());
        assert_eq!(plan.pipeline_stages(), 2);

        for (stages, reason) in
            [(1, "requires at least two copy stages"), (3, "block-scaled products require exactly two copy stages")]
        {
            let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
            let error = Compiler.admit(&kernel, &target, &options, &schedule).unwrap_err();
            let KernelCompilationError::Unsupported { location: Some(location), requested, .. } = error else {
                panic!("unexpected error: {error:?}");
            };
            assert_eq!(requested, format!("cannot apply `Products(SingleBlock)` ({reason})"));
            assert_eq!(location.instruction(), id);
        }
    }

    #[test]
    fn test_plan_plan_product_pipeline_scale_order() {
        let definition = scaled_projection_definition::<0>();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let body = work.entry().only_loop().unwrap().body();
        let reversed = Schedule::single_block(&work, |pipeline| {
            pipeline.update(&body.product(1)?)?;
            pipeline.project(&body.product(0)?)
        })
        .unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default()
            .with_launch(Launch::new(192).unwrap())
            .with_mma(Mma::Tmem)
            .with_loop_schedule(LoopSchedule::Explicit(reversed));
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let reason =
            "cannot apply `Products(SingleBlock)` (block-scaled products require the original scale transfer order)";
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { reason: message, .. }) if message == reason,
        ));
    }

    #[test]
    fn test_plan_plan_product_pipeline_row_work() {
        let definition = projection_definition::<1, 32, 2>(32, 32);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        let loops = &plan.entry.pipeline().unwrap().loops;

        // Each loop reserves two more operations per output channel for rescaling the sum and the final stores. The
        // limit applies to the entire chain, so lowering it by one must identify the second projection.
        let work = loops.iter().map(|step| step.rows.work() + 2 * 32).sum();
        let exact = options.clone().with_maximum_instructions(work);
        assert!(Plan::new(&kernel, &target, &exact, &schedule).unwrap().pairs_products());

        let limited = options.with_maximum_instructions(work - 1);
        let fallback = Plan::new(&kernel, &target, &limited, &schedule).unwrap();
        assert!(!fallback.pairs_products());
        let reason = "unrolling the row operations exceeds the work limit";
        assert_eq!(fallback.product_fallback, Some((loops[1].pair.leader(), reason)));
    }

    #[test]
    fn test_plan_plan_product_pipeline_partitioned_sum() {
        /// Updates a 512-column sum from a 32-column projection so the sum can be partitioned independently.
        #[kernel(crate = "ryft_kernels")]
        fn project(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = BF16, rank = 2)] weights: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = F32, shape = [128, 512])] output: &mut Array,
        ) {
            let input = left.load();
            let projections = right.tiles([32, 256]).pad(0.0);
            let factors = weights.tiles([32, 512]).pad(0.0);
            let end = limit.load();

            let mut sum = zeros::<f32>([128, 512]);
            let mut index = 0u32;
            #[bound(4)]
            while index < end {
                let matrix = projections.load([index, 0u32]);
                let weight = factors.load([index, 0u32]);
                let row = input.dot::<f32>(matrix.transpose([1, 0]));
                sum += (row as bf16).dot::<f32>(weight);
                index += 1u32;
            }
            output.store(sum);
        }

        let [left, right, weights, limit] =
            types([(BF16, &[128, 256]), (BF16, &[128, 256]), (BF16, &[128, 512]), (U32, &[])]);
        let definition = project::definition(&left, &right, &weights, &limit).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();

        // Only the second transfer can shrink as the shared memory budget decreases.
        for (budget, channels) in [(80, 256), (56, 128), (44, 64)] {
            let schedule = schedule.with_maximum_scratch_bytes(budget * 1024);
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            let pipeline = plan.entry.pipeline().unwrap();
            assert_eq!(plan.channel_groups, Some((512 / channels, channels)));
            assert_eq!(pipeline.matrices()[0].shape(), [32, 256]);
            assert_eq!(pipeline.matrices()[1].shape(), [32, channels]);
            assert_eq!(pipeline.loops[0].copies.total_bytes(), 32 * (256 + channels) * 2);
        }

        // A fixed partition must survive an ample budget. If the same partition no longer fits, report the update
        // instead of silently narrowing its transfer again.
        let work = LoopWork::new(&kernel).unwrap();
        let body = work.entry().only_loop().unwrap().body();
        let update = body.update(0).unwrap().product();
        let pinned = Schedule::single_block(&work, |pipeline| {
            pipeline.partition(NonZeroUsize::new(4).unwrap())?;
            pipeline.project(&body.product(0)?)?;
            pipeline.update(&update)
        })
        .unwrap();
        let pinned = options.with_loop_schedule(LoopSchedule::Explicit(pinned));
        let plan = Plan::new(&kernel, &target, &pinned, &schedule).unwrap();
        assert_eq!(plan.channel_groups, Some((4, 128)));
        let report = Compiler.report(&kernel, &target, &pinned, &schedule);
        let placement = "512 tensor columns, sum at 0..128, intermediate slots at [128, 160], \
                         invariant input at 192..320, copy ring at byte 0, completion bytes [49152..49224]";
        assert_eq!(report.settings()["product_placement"], KernelSetting::Applied(placement.into()));

        let tight = schedule.with_maximum_scratch_bytes(44 * 1024);
        let reason = "cannot apply `Products(SingleBlock)` (the requested partition exceeds the shared memory budget)";
        assert!(matches!(
            Compiler.admit(&kernel, &target, &pinned, &tight),
            Err(KernelCompilationError::Unsupported { location: Some(location), requested, .. })
                if location.instruction() == update.instruction() && requested == reason,
        ));
    }

    #[test]
    fn test_plan_plan_product_pipeline_copy_ring_at() {
        let definition = projection_definition::<1, 32, 2>(32, 32);
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let target = Target::new(10, 0).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = |bytes| {
            let pinned = Schedule::single_block(&work, |pipeline| {
                pipeline.copy_ring_at(SharedOffset::new(bytes))?;
                for step in work.entry().loops() {
                    pipeline.project(&step.body().product(0)?)?;
                    pipeline.update(&step.body().product(1)?)?;
                }
                Ok(())
            })
            .unwrap();
            let options = Options::default()
                .with_launch(Launch::new(192).unwrap())
                .with_mma(Mma::Tmem)
                .with_loop_schedule(LoopSchedule::Explicit(pinned));
            Plan::new(&kernel, &target, &options, &schedule)
        };

        // Each loop has two stages with two BF16 tiles each. The second loop reuses both stages and all nine completion
        // barriers after the first drain.
        let aligned = plan(4096).unwrap();
        let index = aligned.pipeline_barriers.unwrap();
        assert_eq!(aligned.shared_memory.offsets[index], 4096);
        let tile = 32 * 32 * 2;
        assert_eq!(aligned.shared_memory.bytes, 4096 + 2 * (tile + tile) + 9 * 8);

        let Err(Error::Instruction { location, source }) = plan(4097) else { panic!("expected a misaligned ring") };
        assert_eq!(location.instruction(), work.entry().loop_at(0).unwrap().instruction());
        let reason = format!("shared memory buffer `{index}` at byte offset 4097 requires 16-byte alignment");
        assert!(matches!(*source, Error::Invalid { message } if message == reason));
    }

    #[test]
    fn test_product_ring_new() {
        let tile = [128, 128, 64];
        let completion = [TmemOperation::Commit, TmemOperation::Wait];
        let options = Options::default().with_tma(true);
        let ring = |definition: &KernelDefinition<GpuOperation>, options: &Options, requested, exclusive| {
            let kernel = definition.verify().unwrap();
            ProductRing::new(&kernel, ring_launch(1), options, loop_id(definition), requested, None, exclusive)
                .map(|(ring, _, _)| ring.stages())
        };

        // Each slot needs an iteration, and the synchronization proof covers at most eight slots.
        let definition = accumulating_loop(tile, 12, |_, _| Ok(()));
        assert_eq!(ring(&definition, &options, 3, true), Ok(3));
        assert_eq!(ring(&definition, &options, 16, true), Ok(8));

        // The product before the loop uses a slot too if it reads the tiles that precede those of the first iteration.
        let offset_loop = |iterations: usize| {
            explicit_products(tile, iterations + 1, |state| {
                state[0].context().for_loop(2..iterations + 2, None, state.to_vec(), |index, state| {
                    issue_product(&index, &state, tile, true, &completion)?;
                    Ok(state)
                })?;
                Ok(())
            })
        };
        assert_eq!(ring(&accumulating_loop(tile, 3, |_, _| Ok(())), &options, 16, true), Ok(4));
        assert_eq!(ring(&accumulating_loop(tile, 1, |_, _| Ok(())), &options, 16, true), Ok(2));
        assert_eq!(ring(&offset_loop(3), &options, 16, true), Ok(3));

        // Starting the sum in the loop does not add an iteration. Repeating each index twice would replace the
        // first product instead of adding to it.
        let runtime = |repeat: bool| {
            explicit_products(tile, 2, |state| {
                state[0].context().for_loop(0..3, None, state.to_vec(), |index, state| {
                    let index = if repeat { index.div(&index.context().scalar::<i64>(2)?)? } else { index };
                    issue_product(&index, &state, tile, Accumulation::Runtime, &completion)?;
                    Ok(state)
                })?;
                Ok(())
            })
        };
        assert_eq!(ring(&runtime(false), &options, 16, true), Ok(3));
        assert_eq!(
            ring(&runtime(true), &options, 16, true),
            Err("the product decides at run time whether to accumulate")
        );

        assert_eq!(ring(&definition, &Options::default(), 2, true), Err("overlapping product copies require `tma`"));
        assert_eq!(ring(&definition, &options, 2, false), Err("the loop body has another caller"));

        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let body = work.entry().only_loop().unwrap().body();
        let copies = Schedule::ordinary(&work)
            .with_copies(|copies| body.loads().try_for_each(|load| copies.stage(&load, 2, None)))
            .unwrap();
        let scheduled = options.clone().with_loop_schedule(LoopSchedule::Explicit(copies));
        assert_eq!(ring(&definition, &scheduled, 2, true), Err("the schedule selects a copy ring for this loop"));

        let nested = |index: &LoopTracer, state: &mut Vec<LoopTracer>| {
            index.context().for_loop(1..3, None, state.clone(), |index, state| {
                issue_product(&index, &state, tile, true, &completion)?;
                Ok(state)
            })?;
            Ok(())
        };
        let reads = |index: &LoopTracer, state: &mut Vec<LoopTracer>| {
            let value = index.context().bind(Extension(Tmem(TmemOperation::Load.into())), vec![], &state[..1])?;
            index.context().scratch::<f32>([128, 128], 4)?.write(&value[0])
        };
        let updates = |index: &LoopTracer, state: &mut Vec<LoopTracer>| {
            state[3] = state[3].add(index)?;
            Ok(())
        };
        let allocates =
            |index: &LoopTracer, _: &mut Vec<LoopTracer>| index.context().scratch::<i64>([], 8)?.write(index);
        let copies = "the product needs 128 rows per block and inputs from tile loads that matrix copies can replace";
        for (definition, reason) in [
            (offset_loop(1), "fewer than two iterations can overlap"),
            (accumulating_loop(tile, 3, nested), "the loop body contains a nested region"),
            (
                accumulating_loop(tile, 3, |index, state| issue_product(index, state, tile, true, &completion)),
                "the loop issues more than one product",
            ),
            (accumulating_loop([128, 128, 16], 3, |_, _| Ok(())), copies),
            (accumulating_loop([64, 128, 64], 3, |_, _| Ok(())), copies),
            (accumulating_loop(tile, 3, reads), "the loop reads or replaces the accumulator"),
            (accumulating_loop(tile, 3, updates), "the loop updates another carry"),
            (accumulating_loop(tile, 3, allocates), "the loop contains work besides index arithmetic"),
        ] {
            assert_eq!(ring(&definition, &options, 2, true), Err(reason));
        }
    }

    #[test]
    fn test_product_ring_new_iteration_limit() {
        let tile = [128, 128, 64];
        let options = Options::default().with_tma(true);
        let limit = i32::MAX as usize;
        let overflow = Err("the product ring exceeds the signed 32-bit iteration limit");

        // Reuse one tile so the input dimensions stay small. Starting at one folds the preceding product into the ring.
        for (range, expected) in [(0..limit, Ok(2)), (0..limit + 1, overflow), (1..limit + 1, overflow)] {
            let definition = explicit_products(tile, 1, |state| {
                state[0].context().for_loop(range, None, state.to_vec(), |index, state| {
                    let zero = index.context().scalar::<i64>(0)?;
                    issue_product(&zero, &state, tile, true, &[TmemOperation::Commit, TmemOperation::Wait])?;
                    Ok(state)
                })?;
                Ok(())
            });

            let kernel = definition.verify().unwrap();
            let ring = ProductRing::new(&kernel, ring_launch(1), &options, loop_id(&definition), 2, None, true);
            assert_eq!(ring.map(|(ring, _, _)| ring.stages()), expected);
        }
    }

    #[test]
    fn test_product_ring_leading() {
        let tile = [128, 128, 64];
        let completion = [TmemOperation::Commit, TmemOperation::Wait];
        let leading = |definition: &KernelDefinition<GpuOperation>| {
            let kernel = definition.verify().unwrap();
            let options = Options::default().with_tma(true);
            let id = loop_id(definition);
            let (ring, _, _) = ProductRing::new(&kernel, ring_launch(1), &options, id, 2, None, true).unwrap();
            ring.leading.map(|ids| {
                let instructions = kernel.definition().body().region(id.region()).unwrap().instructions();
                ids.map(|id| instructions[id.index()].operation().name().to_owned())
            })
        };

        let names = ["tile_load", "tile_load", "mosaic_gpu.tmem.mma", "mosaic_gpu.tmem.commit", "mosaic_gpu.tmem.wait"];
        let definition = accumulating_loop(tile, 3, |_, _| Ok(()));
        assert_eq!(leading(&definition), Some(names.map(str::to_owned)));

        // The first iteration of these loops does not continue the sequence of the product before the loop. Either its
        // counter or the arithmetic on the counter differs.
        for (range, offset) in [(2..4, false), (1..4, true)] {
            let definition = explicit_products(tile, 3, |state| {
                state[0].context().for_loop(range, None, state.to_vec(), |index, state| {
                    let index = if offset { index.add(&state[3])?.sub(&state[3])? } else { index };
                    issue_product(&index, &state, tile, true, &completion)?;
                    Ok(state)
                })?;
                Ok(())
            });
            assert_eq!(leading(&definition), None);
        }

        // The ring evaluates the conversions in the body for the index of the leading product too, so they must admit
        // every index that the conversion before the loop admits. The repeated differences check that the comparison
        // visits each pair of values once.
        let converted = continued_loop(
            |index| checked_index(&(0..64).try_fold(index.clone(), |index, _| index.sub(&index))?, 0..2),
            |index| checked_index(&(0..64).try_fold(index.clone(), |index, _| index.sub(&index))?, 0..4),
        );
        assert!(leading(&converted).is_some());
        let converted = continued_loop(|index| checked_index(index, 0..4), |index| checked_index(index, 1..4));
        assert_eq!(leading(&converted), None);
        let unused = |index: &LoopTracer| checked_index(index, 1..4).map(|_| index.clone());
        assert_eq!(leading(&continued_loop(|index| Ok(index.clone()), unused)), None);

        // The difference wraps to 255 for the unsigned type, so the product before the loop reads tile 3 instead of 0.
        let wrapped = continued_loop(
            |index| {
                let context = index.context();
                let difference = context.scalar::<u8>(0)?.sub(&context.scalar::<u8>(1)?)?;
                checked_index(&difference.div(&context.scalar::<u8>(64)?)?, 0..4)
            },
            |index| {
                let context = index.context();
                checked_index(&index.sub(&context.scalar::<i64>(1)?)?.div(&context.scalar::<i64>(64)?)?, 0..4)
            },
        );
        assert_eq!(leading(&wrapped), None);

        // Only array operations and dimension arithmetic can separate the product from the loop.
        let definition = explicit_products(tile, 3, |state| {
            let context = state[0].context();
            context.scratch::<i64>([], 8)?.write(&state[3])?;
            context.for_loop(1..4, None, state.to_vec(), |index, state| {
                issue_product(&index, &state, tile, true, &completion)?;
                Ok(state)
            })?;
            Ok(())
        });
        assert_eq!(leading(&definition), None);
    }

    #[test]
    fn test_plan_plan_product_ring() {
        let target = ring_target();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        for blocks in [1, 2] {
            let tile = [128 * blocks, 128 * blocks, 64];

            // The index of the right tile has an offset from outside the loop, as in a loop over groups of matrices.
            let definition = explicit_products(tile, 3, |state| {
                state[0].context().for_loop(1..4, None, state.to_vec(), |index, state| {
                    let index = index.add(&state[3])?.sub(&state[3])?;
                    issue_product(&index, &state, tile, true, &[TmemOperation::Commit, TmemOperation::Wait])?;
                    Ok(state)
                })?;
                Ok(())
            });
            let kernel = definition.verify().unwrap();
            let launch = ring_launch(blocks);
            let options = Options::default().with_launch(launch).with_tma(true);
            let id = loop_id(&definition);

            // The product before the loop has the same tensor maps, so it uses the first slot of the ring.
            let mut plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            let ring = plan.product_rings[&id].unwrap();
            assert_eq!(ring.stages(), 2);
            assert!(plan.pipelines.is_empty());
            assert_eq!(plan.matrix.transfers.keys().collect::<Vec<_>>(), [&ring.product]);
            assert_eq!(plan.matrix.transports.values().collect::<Vec<_>>(), [&ring.product]);
            assert_eq!(plan.pipeline_loads.len(), 2);
            assert!(plan.pipeline_loads.values().all(|load| *load == LoopLoad::Matrix));

            // The copies need one pair of tensor maps.
            plan.matrix.transfers.clear();
            assert!(!plan.plan_product_ring(&kernel, &options, id, 2, true, 0, None));
            assert_eq!(plan.product_rings[&id].err(), Some("the matrix descriptors do not fit"));

            let report = Compiler.report(&kernel, &target, &options, &schedule);
            let settings = report.settings();
            let region = id.region().index();
            report.require_applied("pipeline_stages").unwrap();
            assert_eq!(
                settings[&format!("product_loop[{region},{}]", id.index())],
                KernelSetting::Applied("2 stages".into()),
            );
            let emulated = settings
                .values()
                .filter_map(|setting| match setting {
                    KernelSetting::Emulated { requested, effective } => Some((requested.as_str(), effective.as_str())),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(
                emulated,
                [
                    ("mosaic_gpu.tmem.commit", "one commit for each slot of the copy ring and one after the loop"),
                    ("mosaic_gpu.tmem.wait", "waits before each slot is reused and one wait after the loop"),
                ],
            );
        }

        // An outer loop still copies the tiles of the product before the ring ahead if the schedule names them.
        let tile = [128, 128, 64];
        let completion = [TmemOperation::Commit, TmemOperation::Wait];
        let definition = product_tiles(tile, 4, [2, 2], false, |state| {
            state[0].context().for_loop(0..4, None, state.to_vec(), |index, state| {
                let context = index.context();
                issue_product(&context.scalar::<i64>(0)?, &state, tile, false, &completion)?;
                context.for_loop(1..4, None, state.clone(), |index, state| {
                    issue_product(&index, &state, tile, true, &completion)?;
                    Ok(state)
                })?;

                Ok(state)
            })?;

            Ok(())
        });

        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let body = work.entry().only_loop().unwrap().body();
        let copies = Schedule::ordinary(&work)
            .with_copies(|copies| body.loads().try_for_each(|load| copies.stage(&load, 2, None)))
            .unwrap();

        let options = Options::default().with_launch(ring_launch(1)).with_tma(true);
        let options = options.with_loop_schedule(LoopSchedule::Explicit(copies));
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.shared_memory.bytes, 196_904);
        assert_eq!(plan.product_rings.values().filter(|ring| ring.is_ok()).count(), 1);
        assert_eq!(plan.pipelines.values().map(|pipeline| pipeline.loads().len()).collect::<Vec<_>>(), [2]);
    }

    #[test]
    fn test_plan_product_ring_shared_transfers() {
        // The first product reads aligned rows and the others do not. All of them still share one pair of copies, and
        // the loop absorbs the first product.
        for (looped, bytes) in [(false, 65576), (true, 131208)] {
            let definition = product_tiles([128, 128, 64], 4, [2, 2], false, |state| {
                let context = state[0].context();
                issue_offset_product(&context.scalar::<i64>(0)?, state, false)?;
                if !looped {
                    return issue_offset_product(&context.scalar::<i64>(1)?, state, true);
                }
                context.for_loop(1..4, None, state.to_vec(), |index, state| {
                    issue_offset_product(&index, &state, true)?;
                    Ok(state)
                })?;
                Ok(())
            });
            let options = Options::default().with_launch(ring_launch(1)).with_tma(true);
            let kernel = definition.verify().unwrap();
            let plan = Plan::new(&kernel, &ring_target(), &options, &KernelSchedule::new()).unwrap();
            assert_eq!(plan.matrix.transfers.len(), 1);
            assert_eq!(plan.shared_memory.bytes, bytes);
            let rings = plan.product_rings.values().map(|ring| ring.is_ok_and(|ring| ring.initializes()));
            assert_eq!(rings.collect::<Vec<_>>(), vec![true; usize::from(looped)]);
        }
    }

    #[test]
    fn test_plan_deferred_store() {
        let target = ring_target();
        let options = Options::default().with_tma(true);
        let schedule = KernelSchedule::new();
        let repeated = schedule.with_persistent_workers(NonZeroUsize::MIN);
        for blocks in [1, 2] {
            let definition = streamed_product(blocks, 128);
            let kernel = definition.verify().unwrap();
            let plan = |options, schedule| Plan::new(&kernel, &target, options, &schedule);
            let launch = Launch::new(256).unwrap().with_blocks_per_cluster(blocks as u32).unwrap();
            let pinned = options.clone().with_launch(launch);
            let ordinary = options.clone().with_launch(ring_launch(blocks));

            // Two ranges of tensor columns let the computation keep its own width and copy slots.
            let automatic = plan(&options, repeated).unwrap();
            let store = automatic.deferred_store.unwrap();
            let baseline = plan(&ordinary, repeated).unwrap();
            assert_eq!(automatic.launch, launch);
            assert_eq!(automatic.matrix.live_columns[&store.region()], 256);
            assert_eq!(baseline.matrix.live_columns[&store.region()], 128);
            assert_eq!(automatic.shared_memory.bytes, baseline.shared_memory.bytes);
            assert_eq!(plan(&pinned, repeated).unwrap().deferred_store, Some(store));
            assert_eq!(baseline.deferred_store, None);

            let report = |options| Compiler.report(&kernel, &target, options, &repeated);
            let key = |options| Compiler.code_generation_key(&target, options, &report(options)).unwrap();
            let setting = format!("product_store[{},{}]", store.region().index(), store.index());
            assert_eq!(
                report(&options).settings()[&setting],
                KernelSetting::Applied("cp.async.bulk.tensor in a second warpgroup during the next program".into()),
            );
            assert_eq!(key(&options), key(&pinned));
            assert_ne!(key(&options), key(&ordinary));

            // Neither a one-shot launch nor a layout without store slots can use the second warpgroup.
            let limited = repeated.with_maximum_scratch_bytes(automatic.shared_memory.bytes - 1);
            let serial = repeated.with_pipeline_stages(NonZeroUsize::MIN);
            for unavailable in [schedule, limited, serial] {
                assert_eq!(plan(&options, unavailable).unwrap().launch, ring_launch(blocks));
                assert!(matches!(
                    plan(&pinned, unavailable),
                    Err(Error::Unsupported { operation: "mosaic_gpu.tmem", reason })
                        if reason.starts_with("a second warpgroup requires"),
                ));
            }

            // Selecting only grid cancellation leaves stage count and launch dimensions open.
            let choice = Schedule::ordinary(&LoopWork::new(&kernel).unwrap()).with_dynamic_grid().unwrap();
            let dynamic = options.clone().with_loop_schedule(LoopSchedule::Explicit(choice));
            let automatic = plan(&dynamic, schedule).unwrap();
            assert_eq!((automatic.launch, automatic.pipeline_stages()), (launch, 3));
            let pinned = dynamic.clone().with_launch(launch);
            assert_eq!(plan(&pinned, schedule).unwrap().pipeline_stages(), 3);
            let immediate = dynamic.clone().with_launch(ring_launch(blocks));
            let ordinary = plan(&immediate, schedule).unwrap();
            assert_eq!((ordinary.pipeline_stages(), ordinary.deferred_store), (3, None));
            let two = schedule.with_pipeline_stages(NonZeroUsize::new(2).unwrap());
            let hinted = plan(&pinned, two).unwrap();
            assert_eq!((hinted.pipeline_stages(), hinted.deferred_store), (2, Some(store)));
        }
    }

    #[test]
    fn test_plan_deferred_store_auto_grid() {
        let options = Options::default().with_tma(true);
        let schedule = KernelSchedule::new();
        for (blocks, minor) in [(1, 0), (1, 3), (2, 0), (2, 3)] {
            let target = Target::new(10, minor).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
            let tile = [128 * blocks, 128, 64];
            let small = runtime_product(tile, 4, [8, 8], false);
            let small = Plan::new(&small.verify().unwrap(), &target, &options, &schedule).unwrap();
            assert_eq!(small.grid_claim, None);

            let definition = runtime_product(tile, 4, [16, 32], false);
            let kernel = definition.verify().unwrap();
            let plan = |options, schedule| Plan::new(&kernel, &target, options, &schedule).unwrap();
            let automatic = plan(&options, schedule);

            // A product stream has its own claims and stores. The compiler only selects it on compute capability 10.0
            // and otherwise defers the store.
            let streams = minor == 0;
            assert_eq!(automatic.stream.is_some(), streams);
            assert_eq!(automatic.grid_claim.is_some(), !streams);
            assert_eq!(automatic.deferred_store.is_some(), !streams);
            assert_eq!(automatic.launch.threads_per_block(), if streams { 192 } else { 256 });
            assert_eq!(automatic.launch.blocks_per_cluster(), blocks as u32);
            let choice = Schedule::ordinary(&LoopWork::new(&kernel).unwrap()).with_dynamic_grid().unwrap();
            let dynamic = options.clone().with_loop_schedule(LoopSchedule::Explicit(choice));
            let key = |options| {
                let report = Compiler.report(&kernel, &target, options, &schedule);
                report.require_applied("dynamic_grid").unwrap();
                Compiler.code_generation_key(&target, options, &report).unwrap()
            };
            assert_eq!(key(&options), key(&dynamic));

            // The short axis varies fastest so consecutive programs reuse an input tile. The position of a program is
            // the first block argument with a quotient that is reduced again. The divisor is the extent of the short
            // axis.
            let context = Context::new();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            let coordinates = operations(&module)
                .into_iter()
                .filter(|operation| operation.name().as_str() == Ok("arith.remui"))
                .find_map(|long| {
                    let short = long.operand_value(0).unwrap().cast::<OperationResultRef>()?.operation().unwrap();
                    let split = short.name().as_str() == Ok("arith.divui")
                        && short.operand_value(0).unwrap().cast::<BlockArgumentRef>().is_some();
                    split.then(|| [short, long].map(|operation| integer_constant(operation.operand_value(1).unwrap())))
                })
                .unwrap();
            assert_eq!(coordinates, [16, 32]);

            // A claim cannot displace a stage or a store. Neither a launch pin nor a worker limit leaves
            // the choice of grid open, even if every program has its own worker.
            let pinned = options.clone().with_launch(ring_launch(blocks));
            let baseline = plan(&pinned, schedule);
            let limited = schedule.with_maximum_scratch_bytes(baseline.shared_memory.bytes);
            let workers = schedule.with_persistent_workers(NonZeroUsize::new(512).unwrap());
            for ordinary in [plan(&options, limited), plan(&options, workers), baseline] {
                assert_eq!(ordinary.grid_claim, None);
                assert_eq!(ordinary.deferred_store, None);
                assert!(ordinary.matrix.launch_allocations.is_empty());
                assert_eq!(ordinary.matrix.stores.len(), 1);
                assert_eq!(ordinary.pipeline_stages(), automatic.pipeline_stages());
            }
        }
    }

    #[test]
    fn test_plan_deferred_store_read_back() {
        // A write-only parameter may be read after its initial write. Even a read whose result is discarded
        // must wait until the store has completed.
        let definition = runtime_product([128, 128, 64], 4, [2, 2], true);
        let kernel = definition.verify().unwrap();
        let schedule = KernelSchedule::new().with_persistent_workers(NonZeroUsize::MIN);
        let options = Options::default().with_tma(true);
        let plan = Plan::new(&kernel, &ring_target(), &options, &schedule).unwrap();
        assert_eq!(plan.matrix.stores.len(), 1);
        assert!(plan.product_rings[&loop_id(&definition)].unwrap().initializes());
        assert_eq!(plan.deferred_store, None);
    }

    #[test]
    fn test_plan_plan_product_ring_auto() {
        let definition = accumulating_loop([128, 128, 64], 6, |_, _| Ok(()));
        let kernel = definition.verify().unwrap();
        let target = ring_target();
        let options = Options::default().with_tma(true);
        let schedule = KernelSchedule::new();
        let three = schedule.with_pipeline_stages(NonZeroUsize::new(3).unwrap());

        // The loop and the kernel report the same depth, whether the three slots were inferred or requested.
        let id = loop_id(&definition);
        let name = format!("product_loop[{},{}]", id.region().index(), id.index());
        let instruction = format!("instruction[{}]", id.index());
        let automatic = Compiler.report(&kernel, &target, &options, &schedule);
        let hinted = Compiler.report(&kernel, &target, &options, &three);
        assert_eq!(automatic.effective_schedule().pipeline_stages(), NonZeroUsize::new(3));
        assert_eq!(automatic.settings()[&name], KernelSetting::Applied("3 stages".into()));
        assert_eq!(automatic.settings()[&instruction], hinted.settings()[&instruction]);
        assert_eq!(
            Compiler.code_generation_key(&target, &options, &automatic).unwrap(),
            Compiler.code_generation_key(&target, &options, &hinted).unwrap(),
        );

        // Each pair of input tiles needs 32 KiB, plus storage for the barriers. Only inferred rings may shrink.
        let depth = |options: &Options, schedule| {
            Plan::new(&kernel, &target, options, &schedule).map(|plan| plan.pipeline_stages())
        };
        let limited = schedule.with_maximum_scratch_bytes(96 * 1024);
        assert_eq!(depth(&options, limited).unwrap(), 2);
        assert_eq!(Plan::new(&kernel, &target, &options, &schedule).unwrap().matrix.stores.len(), 1);
        assert!(Plan::new(&kernel, &target, &options, &limited).unwrap().matrix.stores.is_empty());
        let small = schedule.with_maximum_scratch_bytes(48 * 1024);
        let serial = Compiler.report(&kernel, &target, &options, &small);
        let location =
            KernelInstructionLocation::new(id, definition.body().instruction(id).unwrap().provenance().clone());
        assert_eq!(serial.effective_schedule().pipeline_stages(), None);
        assert_eq!(
            serial.settings()[&name],
            KernelSetting::Ignored(format!("the shared memory budget cannot hold two stages at {location}")),
        );

        let pinned = options.clone().with_launch(ring_launch(1));
        assert!(matches!(
            depth(&pinned, three.with_maximum_scratch_bytes(96 * 1024)),
            Err(Error::SharedMemory { maximum: 98_304, .. }),
        ));

        let serial = schedule.with_pipeline_stages(NonZeroUsize::MIN);
        assert_eq!(depth(&options, serial).unwrap(), 0);
        assert_eq!(depth(&options.with_loop_schedule(LoopSchedule::Ordinary), schedule).unwrap(), 0);
    }

    #[test]
    fn test_plan_plan_product_ring_auto_depth() {
        // Peeling the first iteration must not reduce the inferred depth. Each pair of narrow tiles needs
        // 32 KiB per stage. Doubling the contraction depth leaves room for only three stages.
        let target = ring_target();
        let options = Options::default().with_tma(true);
        for (iterations, depth, stages) in [(8, 64, 4), (12, 64, 6), (12, 128, 3)] {
            let tile = [128, 128, depth];
            let peeled = accumulating_loop(tile, iterations - 1, |_, _| Ok(()));
            let runtime = runtime_product(tile, iterations, [2, 2], false);
            for definition in [peeled, runtime] {
                let kernel = definition.verify().unwrap();
                let plan = Plan::new(&kernel, &target, &options, &KernelSchedule::new()).unwrap();
                assert_eq!(plan.pipeline_stages(), stages);
                assert_eq!(plan.matrix.stores.len(), 1);
            }
        }
    }

    #[test]
    fn test_plan_plan_product_ring_loop_hint() {
        // The arguments leave room for three descriptors. Reserve one for a reduction and the last pair for the
        // second loop, whose explicit hint requires its copies to run ahead.
        let parameter =
            (ArrayType::new_static(BF16, [256, 256]), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray);
        let call = KernelCallOperation::from_windows(Grid::empty(), vec![parameter; 91], vec![]).unwrap();
        let definition = KernelDefinition::trace(call.clone(), |(references, _)| {
            let context = references[0].context();
            let allocation = TmemOperation::Allocate { rows: 128, columns: 128, data_type: F32 };
            let sum = context.bind(Extension(Tmem(allocation.into())), vec![], &[])?;
            let tile = [128, 128, 64];
            let completion = [TmemOperation::Commit, TmemOperation::Wait];
            for (first, hint) in [(0, None), (2, Some(2))] {
                let mut inputs = sum.clone();
                inputs.extend_from_slice(&references[first..first + 2]);
                if first == 0 {
                    issue_product(&context.scalar::<i64>(0)?, &inputs, tile, false, &completion)?;
                }

                inputs.push(context.scalar::<i64>(1)?);
                context.while_loop(
                    3,
                    hint,
                    inputs,
                    |predicate, state| state[3].less_than(&predicate.scalar::<i64>(4)?),
                    |body, mut state| {
                        issue_product(&state[3], &state, tile, true, &completion)?;
                        state[3] = state[3].add(&body.scalar::<i64>(1)?)?;
                        Ok(state)
                    },
                )?;
            }

            context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &sum)?;
            Ok(())
        })
        .unwrap();

        let kernel = definition.verify().unwrap();
        let options = Options::default().with_tma(true);
        let schedule = KernelSchedule::new();
        for schedule in [schedule, schedule.with_pipeline_stages(NonZeroUsize::MIN)] {
            let plan = Plan::new(&kernel, &ring_target(), &options, &schedule).unwrap();
            assert_eq!(plan.product_rings.len(), 1);
            let (id, ring) = plan.product_rings.first_key_value().unwrap();
            let instruction = definition.body().instruction(*id).unwrap();
            let KernelOperation::Portable(ArrayIrOperation::While(operation)) = instruction.operation() else {
                unreachable!()
            };
            assert_eq!(operation.pipeline_stages(), NonZeroUsize::new(2));
            assert_eq!(ring.unwrap().stages(), 2);
        }

        // A hinted loop around the products never needs a pair, so the loop inside it can use the last one.
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let allocation = TmemOperation::Allocate { rows: 128, columns: 128, data_type: F32 };
            let sum = context.bind(Extension(Tmem(allocation.into())), vec![], &[])?;
            let tile = [128, 128, 64];
            let completion = [TmemOperation::Commit, TmemOperation::Wait];
            let mut inputs = sum.clone();
            inputs.extend_from_slice(&references[..2]);
            inputs.push(context.scalar::<i64>(0)?);
            context.while_loop(
                2,
                Some(2),
                inputs,
                |predicate, state| state[3].less_than(&predicate.scalar::<i64>(2)?),
                |body, mut state| {
                    issue_product(&body.scalar::<i64>(0)?, &state, tile, false, &completion)?;
                    body.for_loop(1..4, None, state[..3].to_vec(), |index, state| {
                        issue_product(&index, &state, tile, true, &completion)?;
                        Ok(state)
                    })?;

                    state[3] = state[3].add(&body.scalar::<i64>(1)?)?;
                    Ok(state)
                },
            )?;

            context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &sum)?;
            Ok(())
        })
        .unwrap();
        let plan = Plan::new(&definition.verify().unwrap(), &ring_target(), &options, &schedule).unwrap();
        let rings = plan.product_rings.values().map(|ring| ring.map(ProductRing::stages));
        assert_eq!(rings.collect::<Vec<_>>(), [Ok(3)]);
    }

    #[test]
    fn test_plan_plan_product_ring_declined() {
        // A predicate that compares the counter with a carried limit gives only a bound for the number of iterations.
        let tile = [128, 128, 64];
        let carried = explicit_products(tile, 3, |state| {
            let context = state[0].context();
            let mut inputs = state.to_vec();
            inputs.extend([context.scalar::<i64>(1)?, context.scalar::<i64>(4)?]);
            context.while_loop(
                3,
                None,
                inputs,
                |_, state| state[4].less_than(&state[5]),
                |body, mut state| {
                    issue_product(&state[4], &state, tile, true, &[TmemOperation::Commit, TmemOperation::Wait])?;
                    state[4] = state[4].add(&body.scalar::<i64>(1)?)?;
                    Ok(state)
                },
            )?;
            Ok(())
        });

        // The comparison with zero can start a sum only if the loop itself starts at zero.
        let runtime = explicit_products(tile, 3, |state| {
            state[0].context().for_loop(1..4, None, state.to_vec(), |index, state| {
                let completion = [TmemOperation::Commit, TmemOperation::Wait];
                issue_product(&index, &state, tile, Accumulation::Runtime, &completion)?;
                Ok(state)
            })?;
            Ok(())
        });

        let target = ring_target();
        let options = Options::default().with_launch(ring_launch(1)).with_tma(true);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());

        for (definition, reason) in [
            (carried, "the loop has no constant range with an `I64` counter"),
            (runtime, "the product decides at run time whether to accumulate"),
        ] {
            let kernel = definition.verify().unwrap();
            let id = loop_id(&definition);

            // Both the invariant limit and the static range permit the ordinary copy pipeline. Each product
            // still completes in order, even when the loop requests two stages.
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            let body = definition.body().instruction(id).unwrap().regions()[1];
            assert_eq!(plan.pipelines[&body].stages(), 2);
            let context = Context::new();
            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            assert!(module.verify().unwrap());

            let name = format!("product_loop[{},{}]", id.region().index(), id.index());
            let location =
                KernelInstructionLocation::new(id, definition.body().instruction(id).unwrap().provenance().clone());
            assert_eq!(
                Compiler.report(&kernel, &target, &options, &schedule).settings()[&name],
                KernelSetting::Ignored(format!("{reason} at {location}")),
            );
            assert!(
                !Compiler.report(&kernel, &target, &options, &KernelSchedule::new()).settings().contains_key(&name)
            );
        }

        // Four blocks hold two pairs, but the copies of a ring credit a barrier that only the first pair could use.
        let definition = accumulating_loop([256, 128, 64], 3, |_, _| Ok(()));
        let kernel = definition.verify().unwrap();
        let id = loop_id(&definition);
        let options = options.with_launch(ring_launch(4));
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.product_rings[&id].err(), Some("overlapping product copies require one program per cluster"));
        let name = format!("product_loop[{},{}]", id.region().index(), id.index());
        let location =
            KernelInstructionLocation::new(id, definition.body().instruction(id).unwrap().provenance().clone());
        assert_eq!(
            Compiler.report(&kernel, &target, &options, &schedule).settings()[&name],
            KernelSetting::Ignored(format!("overlapping product copies require one program per cluster at {location}")),
        );
    }

    #[test]
    fn test_plan_plan_product_ring_trace_event() {
        // A ring admits no marker, neither before the loop nor in its body. The compiler must keep the loop serial
        // instead of choosing a ring that makes the kernel fail to compile.
        for looped in [false, true] {
            let parameters = [
                (ArrayType::new_static(BF16, [128, 256]), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(BF16, [256, 128]), KernelParameterAccess::ReadOnly),
                (ArrayType::new_static(U64, [3]), KernelParameterAccess::ReadWrite),
            ]
            .map(|(array, access)| KernelParameter::whole_array(array, access).unwrap());
            let call = KernelCallOperation::new(Grid::empty(), parameters.into()).unwrap();
            let definition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let allocation = TmemOperation::Allocate { rows: 128, columns: 128, data_type: F32 };
                let mut state = context.bind(Extension(Tmem(allocation.into())), vec![], &[])?;
                state.extend(references.iter().cloned());
                let tile = [128, 128, 64];
                let completion = [TmemOperation::Commit, TmemOperation::Wait];
                if !looped {
                    trace_event(&state[3], 1)?;
                }

                issue_product(&context.scalar::<i64>(0)?, &state, tile, false, &completion)?;
                context.for_loop(1..4, None, state.clone(), |index, state| {
                    issue_product(&index, &state, tile, true, &completion)?;
                    if looped {
                        trace_event(&state[3], 1)?;
                    }

                    Ok(state)
                })?;
                context.bind(Extension(Tmem(TmemOperation::Release.into())), vec![], &state[..1])?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let options = Options::default().with_launch(ring_launch(1)).with_tma(true);
            let inferred = Plan::new(&kernel, &ring_target(), &options, &KernelSchedule::new()).unwrap();
            assert!(inferred.product_rings.is_empty());

            let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
            assert!(matches!(
                Plan::new(&kernel, &ring_target(), &options, &schedule).map_err(Error::into_cause),
                Err(Error::Unsupported { operation: "mosaic_gpu.trace", .. }),
            ));
        }
    }

    #[test]
    fn test_plan_reserve_product_rings() {
        let options = Options::default().with_launch(ring_launch(1)).with_tma(true);
        let plan = |depth, stages: usize| {
            let definition = accumulating_loop([128, 128, depth], 7, |_, _| Ok(()));
            let kernel = definition.verify().unwrap();
            let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
            Plan::new(&kernel, &ring_target(), &options, &schedule)
        };

        // Each stage holds two tiles. Eleven barriers follow the three slots of each input. The store of the output
        // tile has two slots of its own.
        let ring = plan(64, 3).unwrap();
        let [(_, buffers), (_, slots)] = ring.instruction_scratch.as_slice() else { panic!("expected shared buffers") };
        assert_eq!(buffers, &types([(BF16, &[3 * 8192]), (BF16, &[3 * 8192]), (DataType::U64, &[11])]));
        assert_eq!(slots, &types([(DataType::U8, &[2 * 16384])]));
        assert_eq!(ring.shared_memory.bytes, 8 * 16384 + 11 * 8 + 48);
        assert_eq!(plan(128, 3).unwrap().shared_memory.bytes, 6 * 32768 + 2 * 16384 + 11 * 8 + 48);
        assert!(matches!(plan(128, 4), Err(Error::SharedMemory { required: 262_296, maximum: 232_448 }),));
    }

    #[test]
    fn test_lowering_product_pipeline() {
        let definition = projection_definition::<1, 32, 1>(32, 32);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new();
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();

        let [launch] = named_operations(&module, "gpu.launch");
        assert_eq!(integer_constant(launch.operand_value(1).unwrap()), 1);
        assert_eq!(integer_constant(launch.operand_value(4).unwrap()), 192);
        let [allocation] = named_operations(&module, "nvvm.tcgen05.alloc");
        assert_eq!(integer_constant(allocation.operand_value(1).unwrap()), 128);

        // The copy issuer must acquire the previous use of the slot before fencing its readers.
        let [_, fence] = named_operations(&module, "nvvm.fence.proxy");
        let reuse = fence.parent_block().unwrap().unwrap();
        let mut before = reuse.operations().unwrap().map(Result::unwrap).take_while(|operation| *operation != fence);
        assert!(before.any(|operation| operation.name().as_str() == Ok("nvvm.mbarrier.try_wait.parity")));

        // Start the next projection before adding the preceding update. Only the projection overwrites its tile.
        let mut sequence = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "llvm.call_intrinsic"
                    if operation.string_attribute("intrin").unwrap().string().as_str()
                        == Ok("llvm.nvvm.tcgen05.mma.tensor") =>
                {
                    let accumulate = integer_constant(operation.operand_value(4).unwrap()) != 0;
                    sequence.push(if accumulate { "add" } else { "overwrite" });
                }
                "nvvm.tcgen05.commit" => sequence.push("commit"),
                "gpu.barrier" => {
                    assert_eq!(operation.parent_operation().unwrap().unwrap().name().as_str(), Ok("gpu.launch"));
                }
                _ => {}
            }
        }
        assert_eq!(sequence, ["overwrite", "add", "commit", "add", "add", "commit"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_product_pipeline_reassociated_rows() {
        /// Computes normalized rows for the single-block product pipeline.
        #[kernel(crate = "ryft_kernels")]
        fn normalize(
            #[input(data_type = BF16, rank = 2)] queries: &Array,
            #[input(data_type = BF16, rank = 2)] keys: &Array,
            #[input(data_type = BF16, rank = 2)] values: &Array,
            #[output(data_type = F32, shape = [256, 128])] output: &mut Array,
        ) {
            let query = queries.load();
            let key_tiles = keys.tiles([128, 128]).pad(0.0);
            let value_tiles = values.tiles([128, 128]).pad(0.0);
            let mut total = zeros::<f32>([256, 128]);
            for index in 0..4 {
                let key = key_tiles.load([index as u32, 0u32]);
                let value = value_tiles.load([index as u32, 0u32]);
                let scores = query.dot::<f32>(key.transpose([1, 0]));
                let scaled = scores * 0.5 + 1.0;
                let weights = (scaled - scaled.max_keep_dims([1])).exp();
                let normalized = weights / weights.sum_keep_dims([1]);
                total += (normalized as bf16).dot::<f32>(value);
            }
            output.store(total);
        }

        let queries = ArrayType::new_static(BF16, [256, 128]);
        let shared = ArrayType::new_static(BF16, [512, 128]);
        let definition = normalize::definition(&queries, &shared, &shared).unwrap();
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let target = ring_target();
        let context = Context::new();

        let requested = options.clone().with_reassociated_rows(true);
        let report = Compiler.report(&kernel, &target, &requested, &schedule);
        report.require_applied("reassociated_rows").unwrap();
        let default = Compiler.report(&kernel, &target, &options, &schedule);
        assert_ne!(
            Compiler.code_generation_key(&target, &requested, &report).unwrap(),
            Compiler.code_generation_key(&target, &options, &default).unwrap(),
        );
        let module = Compiler.module(&context, &kernel, &target, &requested, &schedule).unwrap();
        let _ = named_operations::<128>(&module, "math.exp");
        assert_serializes(&module);

        let fused = options.clone().with_exponential(Exponential::FusedDifferences);
        assert_eq!(fused.exponential(), Exponential::FusedDifferences);
        assert!(!fused.reassociated_rows());
        assert_eq!(fused.clone().with_exponential(Exponential::Default), options);
        let approx = options.clone().with_exponential(Exponential::Approximate);
        assert_eq!(fused.clone().with_exponential(Exponential::Approximate), approx);
        let report = Compiler.report(&kernel, &target, &fused, &schedule);
        report.require_applied("fused_differences").unwrap();
        report.require_applied("approximate_exp").unwrap();
        let plain = Compiler.report(&kernel, &target, &approx, &schedule);
        assert_ne!(
            Compiler.code_generation_key(&target, &fused, &report).unwrap(),
            Compiler.code_generation_key(&target, &approx, &plain).unwrap(),
        );
        let fused_module = Compiler.module(&context, &kernel, &target, &fused, &schedule).unwrap();
        let exps = named_operations::<128>(&fused_module, "llvm.nvvm.ex2.approx.ftz");
        let fmas = named_operations::<64>(&fused_module, "llvm.inline_asm");
        for ([first, second], pair) in exps.as_chunks::<2>().0.iter().zip(fmas) {
            for exp in [first, second] {
                let extract = producer(exp.operand_value(0).unwrap());
                let unpack = producer(extract.operand_value(0).unwrap());
                assert_eq!(unpack.name().as_str(), Ok("llvm.bitcast"));
                assert_eq!(producer(unpack.operand_value(0).unwrap()), pair);
            }
            assert_eq!(
                pair.string_attribute("asm_string").unwrap().string().to_string(),
                "fma.rn.f32x2 $0, $1, $2, $3;"
            );
            assert_eq!(pair.string_attribute("constraints").unwrap().string().to_string(), "=l,l,l,l");
            let rhs = producer(pair.operand_value(2).unwrap());
            assert_eq!(rhs.name().as_str(), Ok("llvm.bitcast"));
            let neg = producer(rhs.operand_value(0).unwrap());
            assert_eq!(neg.name().as_str(), Ok("arith.negf"));
            let mul = producer(neg.operand_value(0).unwrap());
            assert_eq!(mul.name().as_str(), Ok("arith.mulf"));
            let factor = producer(pair.operand_value(1).unwrap());
            assert_eq!(factor.name().as_str(), Ok("llvm.bitcast"));
            assert_eq!(mul.operand_value(1).unwrap(), factor.operand_value(0).unwrap());
        }
        let paired = |name| {
            operations(&fused_module)
                .iter()
                .filter(|op| {
                    op.name().as_str() == Ok(name)
                        && op.operand_value(0).unwrap().r#type().unwrap().to_string() == "vector<2xf32>"
                })
                .count()
        };
        assert_eq!(paired("arith.addf"), 64);
        assert_eq!(paired("arith.mulf"), 128);
        assert_serializes(&fused_module);

        // Only the combination of both requests pairs the scaling multiplications. The exponentials stay scalar.
        for (setting, paired) in [(options, false), (requested, true)] {
            let setting = setting.with_exponential(Exponential::Approximate);
            let module = Compiler.module(&context, &kernel, &target, &setting, &schedule).unwrap();
            let exponents = named_operations::<128>(&module, "llvm.nvvm.ex2.approx.ftz");
            for [first, second] in exponents.as_chunks::<2>().0 {
                let left = producer(first.operand_value(0).unwrap());
                let right = producer(second.operand_value(0).unwrap());
                if paired {
                    assert_eq!(left.name().as_str(), Ok("llvm.extractelement"));
                    assert_eq!(right.name().as_str(), Ok("llvm.extractelement"));
                    assert_eq!(left.operand_value(0).unwrap(), right.operand_value(0).unwrap());
                    assert_eq!(producer(left.operand_value(0).unwrap()).name().as_str(), Ok("arith.mulf"));
                } else {
                    assert_eq!(left.name().as_str(), Ok("arith.mulf"));
                    assert_eq!(right.name().as_str(), Ok("arith.mulf"));
                }
            }
            assert_serializes(&module);
        }
    }

    /// Normalize by a row sum, rounding either the complete quotient or a shared reciprocal.
    #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
    fn normalize_by_sum<const MODE: usize>(
        #[input(data_type = BF16, rank = 2)] left: &Array,
        #[input(data_type = BF16, rank = 2)] right: &Array,
        #[input(data_type = BF16, rank = 2)] values: &Array,
        #[output(data_type = BF16, shape = [128, 128])] output: &mut Array,
    ) {
        let matrix = left.load();
        let right_tiles = right.tiles([64, 64]).pad(0.0);
        let value_tiles = values.tiles([64, 128]).pad(0.0);
        let mut total = zeros::<f32>([128, 128]);
        let mut scale = zeros::<f32>([128, 1]);
        for index in 0..4 {
            let tile = right_tiles.load([index as u32, 0u32]);
            let value = value_tiles.load([index as u32, 0u32]);
            let projected = matrix.dot::<f32>(tile.transpose([1, 0]));
            let peak = projected.reduce_max_keep_dims([1]);
            total = total * peak + (projected as bf16).dot::<f32>(value);
            scale += projected.sum_keep_dims([1]);
        }
        #[specialize]
        let result = if MODE == 0 { total / scale } else { total * (1.0f32 / scale) };
        output.store(result as bf16);
    }

    #[test]
    fn test_lowering_product_index() {
        let mlir_context = Context::new();
        let location = mlir_context.unknown_location();
        let word = mlir_context.signless_integer_type(32).as_ref();
        let mut block = mlir_context.block(&[(mlir_context.index_type().as_ref(), location), (word, location)]);
        let start = block.argument(0).unwrap().as_ref();
        let iteration = block.argument(1).unwrap().as_ref();
        let index = lowering(&mlir_context, start, start).product_index(&mut block, start, iteration).unwrap();
        assert_eq!(block.operations().unwrap().count(), 2);

        // The start value can differ from zero, so the index is its sum with the converted iteration.
        let sum = producer(index);
        assert!(is_named(&sum, "arith.addi"));
        assert_eq!(sum.operand_value(0).unwrap(), start);
        let converted = producer(sum.operand_value(1).unwrap());
        assert!(is_named(&converted, "arith.index_castui"));
        assert_eq!(converted.operand_value(0).unwrap(), iteration);
        assert_eq!(index.r#type().unwrap(), mlir_context.index_type());
    }

    #[test]
    fn test_lowering_row_reduction() {
        let [left, right, values] = types([(BF16, &[128, 64]), (BF16, &[256, 64]), (BF16, &[256, 128])]);
        let plain = normalize_by_sum::definition::<0>(&left, &right, &values).unwrap();
        let reciprocal = normalize_by_sum::definition::<1>(&left, &right, &values).unwrap();
        let target = ring_target();
        let context = Context::new();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let options = Options::default().with_mma(Mma::Tmem);
        for (definition, explicit) in [(&plain, false), (&reciprocal, true)] {
            let kernel = definition.verify().unwrap();
            let mut keys = Vec::new();
            for order in [RowReduction::Ordered, RowReduction::Four, RowReduction::Eight] {
                let request = options.clone().with_row_reduction(order);
                let report = Compiler.report(&kernel, &target, &request, &schedule);
                if order != RowReduction::Ordered {
                    report.require_applied("reassociated_rows").unwrap();
                }
                let key = Compiler.code_generation_key(&target, &request, &report).unwrap();
                assert!(!keys.contains(&key));
                keys.push(key.clone());

                let rounded = request.clone().with_precise_reciprocal(true);
                let report = Compiler.report(&kernel, &target, &rounded, &schedule);
                assert_ne!(
                    Compiler.configuration_key(&target, &request, &schedule).unwrap(),
                    Compiler.configuration_key(&target, &rounded, &schedule).unwrap()
                );
                let rounded_key = Compiler.code_generation_key(&target, &rounded, &report).unwrap();
                if explicit {
                    report.require_applied("precise_reciprocal").unwrap();
                    assert_ne!(rounded_key, key);
                } else {
                    assert!(matches!(report.settings()["precise_reciprocal"], KernelSetting::Ignored(_)));
                    assert_eq!(rounded_key, key);
                }
                let original = Compiler.module(&context, &kernel, &target, &request, &schedule).unwrap();
                let module = Compiler.module(&context, &kernel, &target, &rounded, &schedule).unwrap();
                let intrinsic = "llvm.nvvm.div.rn.f";
                assert!(!original.to_string().contains(intrinsic));
                assert_eq!(module.to_string().matches(intrinsic).count(), usize::from(explicit));
                if !explicit {
                    assert_eq!(module.to_string(), original.to_string());
                }
                assert_serializes(&module);
            }
        }
    }

    #[test]
    fn test_lowering_product_pipeline_masked_rows() {
        /// Hides the columns behind the diagonal from the largest element and from the weights.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn normalized(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = BF16, rank = 2)] values: &Array,
            #[output(data_type = BF16, shape = [128, 128])] output: &mut Array,
        ) {
            let matrix = left.load();
            let right_tiles = right.tiles([64, 64]).pad(0.0);
            let value_tiles = values.tiles([64, 128]).pad(0.0);
            let mut total = zeros::<f32>([128, 128]);
            let mut scale = zeros::<f32>([128, 1]);
            for index in 0..4 {
                let tile = right_tiles.load([index as u32, 0u32]);
                let value = value_tiles.load([index as u32, 0u32]);
                let rows = iota::<u32>(128).broadcast([128, 64], [0]);
                let columns = (iota::<u32>(64) + index as u32 * scalar::<u32>(64)).broadcast([128, 64], [1]);
                let allowed = columns <= rows;
                let projected = select(allowed, matrix.dot::<f32>(tile.transpose([1, 0])), -1.0);
                let peak = projected.reduce_max_keep_dims([1]);
                let weight = select(allowed, projected - peak, 0.0);
                total = total * peak + (weight as bf16).dot::<f32>(value);
                scale += weight.sum_keep_dims([1]);
            }
            output.store((total / scale) as bf16);
        }

        let [left, right, values] = types([(BF16, &[128, 64]), (BF16, &[256, 64]), (BF16, &[256, 128])]);
        let definition = normalized::definition(&left, &right, &values).unwrap();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let body = work.entry().only_loop().unwrap().body();
        let order = Schedule::single_block(&work, |pipeline| {
            pipeline.update(&body.product(1)?)?;
            pipeline.project(&body.product(0)?)?;
            pipeline.publish_prefix(NonZeroUsize::new(32).unwrap())?;
            pipeline.seed_row_sum()
        })
        .unwrap();
        let layout = WarpLayout::new(|roles| {
            roles.assign(WarpRole::Correction, 0..4)?;
            roles.assign(WarpRole::Rows, 4..8)?;
            roles.assign(WarpRole::Store, 8..9)?;
            roles.assign(WarpRole::Copy, 9..10)?;
            roles.assign(WarpRole::Matrix, 10..11)
        })
        .unwrap();
        let options = Options::default()
            .with_mma(Mma::Tmem)
            .with_loop_schedule(order)
            .with_warp_layout(layout)
            .with_reassociated_rows(true);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &ring_target(), &options, &schedule).unwrap();

        // The warp may skip the mask only on the path that runs after every thread has proven it. That path delays its
        // sums behind a wait for the published rows. The other one selects each of the 64 columns twice.
        let counts = proven_paths(&module).map(|path| {
            let count = |name: &str| path.iter().filter(|operation| is_named(operation, name)).count();
            // Each path adds the sum of the preceding iterations to its own sum once.
            let seeds = path
                .iter()
                .filter(|operation| is_named(operation, "llvm.insertelement"))
                .filter(|operation| operation.operand_value(1).unwrap().cast::<BlockArgumentRef>().is_some())
                .count();
            [count("arith.select"), count("nvvm.mbarrier.try_wait.parity"), seeds]
        });
        assert_eq!(counts, [[0, 1, 1], [128, 0, 1]]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_product_pipeline_published_rows() {
        // A single group projects 64 columns. The update reads twice as many bytes from its staged tile, and its
        // 128-column sum starts after the projection instead of before it.
        /// Exercises the row schedule with the specified number of projection rows.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn normalized<const ROWS: usize>(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = BF16, rank = 2)] values: &Array,
            #[output(data_type = BF16, shape = [ROWS, 128])] output: &mut Array,
        ) {
            let matrix = left.load();
            let right_tiles = right.tiles([64, 64]).pad(0.0);
            let value_tiles = values.tiles([64, 128]).pad(0.0);
            let mut total = zeros::<f32>([ROWS, 128]);
            let mut scale = zeros::<f32>([ROWS, 1]);
            for index in 0..4 {
                let tile = right_tiles.load([index as u32, 0u32]);
                let value = value_tiles.load([index as u32, 0u32]);
                let projected = matrix.dot::<f32>(tile.transpose([1, 0]));
                let peak = projected.reduce_max_keep_dims([1]);
                total = total * peak + (projected as bf16).dot::<f32>(value);
                scale += peak;
            }
            output.store((total / scale) as bf16);
        }
        let [left, right, values] = types([(BF16, &[128, 64]), (BF16, &[256, 64]), (BF16, &[256, 128])]);
        let definition = normalized::definition::<128>(&left, &right, &values).unwrap();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let body = work.entry().only_loop().unwrap().body();
        let layout = WarpLayout::new(|roles| {
            roles.assign(WarpRole::Correction, 0..4)?;
            roles.assign(WarpRole::Rows, 4..8)?;
            roles.assign(WarpRole::Store, 8..9)?;
            roles.assign(WarpRole::Copy, 9..10)?;
            roles.assign(WarpRole::Matrix, 10..11)
        })
        .unwrap();
        let options = |output| {
            let schedule = Schedule::single_block(&work, |pipeline| {
                pipeline.update_at(&body.product(1)?, TensorColumn::new(64)?)?;
                pipeline.project_at(&body.product(0)?, TensorColumn::new(0)?)?;
                pipeline.publish_prefix(NonZeroUsize::new(32).unwrap())?;
                pipeline.copy_ring_at(SharedOffset::new(0))?;
                pipeline.shared_at(SharedOffset::new(65536), SharedOffset::new(output), SharedOffset::new(114688))
            })
            .unwrap();
            Options::default().with_mma(Mma::Tmem).with_loop_schedule(schedule).with_warp_layout(layout.clone())
        };
        let target = ring_target();
        let context = Context::new();
        let settings = options(81920);
        let schedule = |slots| KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(slots).unwrap());
        let four = settings.clone().with_row_reduction(RowReduction::Four);
        let report = Compiler.report(&kernel, &target, &four, &schedule(2));
        assert!(matches!(report.settings()["reassociated_rows"], KernelSetting::Ignored(_)));
        let ordinary = Compiler.module(&context, &kernel, &target, &settings, &schedule(2)).unwrap();
        let ignored = Compiler.module(&context, &kernel, &target, &four, &schedule(2)).unwrap();
        assert_eq!(ordinary.to_string(), ignored.to_string());

        // Use a sum that supports seeding to isolate the incompatible accumulator count.
        let fixture = normalize_by_sum::definition::<1>(&left, &right, &values).unwrap();
        let explicit = fixture.verify().unwrap();
        let sums = LoopWork::new(&explicit).unwrap();
        let products = sums.entry().only_loop().unwrap().body();
        let seeded = Schedule::single_block(&sums, |pipeline| {
            pipeline.update(&products.product(1)?)?;
            pipeline.project(&products.product(0)?)?;
            pipeline.publish_prefix(NonZeroUsize::new(32).unwrap())?;
            pipeline.seed_row_sum()
        })
        .unwrap();
        let seeded = four.with_loop_schedule(seeded);
        let error = Compiler.admit(&explicit, &target, &seeded, &schedule(2)).unwrap_err();
        assert!(error.to_string().contains("RowReduction::Eight"), "{error}");
        let allowed = seeded.with_reassociated_rows(true).with_precise_reciprocal(true);
        let output = Compiler.module(&context, &explicit, &target, &allowed, &schedule(2)).unwrap();
        assert!(output.to_string().contains("llvm.nvvm.div.rn.f"));
        assert_serializes(&output);

        for slots in [2, 4] {
            let module = Compiler.module(&context, &kernel, &target, &settings, &schedule(slots)).unwrap();
            let mut groups = product_groups(&module);
            groups.retain(|issued| *issued != [0, 0]);
            assert_eq!(groups, [[0, 4], [4, 0], [0, 4]]);
            let count =
                |name: &str| operations(&module).iter().filter(|op| op.name().as_str().unwrap() == name).count();
            assert_eq!(count("nvvm.mbarrier.init"), 2 * slots + 7);
            assert_eq!(count("nvvm.mbarrier.inval"), 2 * slots + 7);
            assert_serializes(&module);
        }
        // In the larger launch the two row groups take different paths. The second keeps its initial allocation and
        // still participates in every join and every grid visit.
        let left = ArrayType::new_static(BF16, [256, 64]);
        let double = normalized::definition::<256>(&left, &right, &values).unwrap();
        for (definition, limits) in [(&definition, &[112, 192, 80][..]), (&double, &[112, 192, 128, 80][..])] {
            let kernel = definition.verify().unwrap();
            let order = if limits.len() == 3 {
                let LoopSchedule::Explicit(order) = settings.loop_schedule() else { unreachable!() };
                order.clone()
            } else {
                let work = LoopWork::new(&kernel).unwrap();
                let body = work.entry().only_loop().unwrap().body();
                Schedule::single_block(&work, |pipeline| {
                    pipeline.update(&body.product(1)?)?;
                    pipeline.project(&body.product(0)?)?;
                    pipeline.publish_prefix(NonZeroUsize::new(32).unwrap())
                })
                .unwrap()
            };
            let order = order.with_dynamic_grid_after_inputs().unwrap();
            let control = 4 * (limits.len() - 1);
            let requested = WarpLayout::new(|roles| {
                roles.assign(WarpRole::Correction, 0..4)?;
                roles.assign(WarpRole::Rows, 4..control)?;
                roles.assign(WarpRole::Store, control..control + 1)?;
                roles.assign(WarpRole::Copy, control + 1..control + 2)?;
                roles.assign(WarpRole::Matrix, control + 2..control + 3)?;
                roles.assign(WarpRole::Reserve, control + 3..control + 4)?;
                // SAFETY: This test inspects the module without launching it.
                unsafe { roles.registers(limits) }
            })
            .unwrap();
            let dynamic = settings.clone().with_warp_layout(requested).with_loop_schedule(order);
            let module = Compiler.module(&context, &kernel, &target, &dynamic, &schedule(3)).unwrap();
            assert!(module.verify().unwrap());
            let [launch] = named_operations(&module, "gpu.launch");
            let threads = (limits.len() * 128) as i64;
            assert_eq!(integer_constant(launch.operand_value(4).unwrap()), threads);
            let block = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();
            let thread = block.argument(3).unwrap().as_ref();
            let ops = operations(&module);
            assert_eq!(ops.iter().filter(|op| is_named(op, "nvvm.setmaxregister")).count(), 3);
            let visits = ops.iter().filter(|op| is_named(op, "scf.while")).collect::<Vec<_>>();
            assert_eq!(visits.len(), limits.len());
            let paths = visits.iter().map(|visit| visit.parent_block().unwrap().unwrap()).collect::<Vec<_>>();
            for ((&limit, visit), path) in limits.iter().zip(visits).zip(&paths) {
                let requests = path
                    .operations()
                    .unwrap()
                    .map(Result::unwrap)
                    .take_while(|op| op != visit)
                    .filter(|op| op.name().as_str() == Ok("nvvm.setmaxregister"))
                    .map(|op| op.integer_attribute("regCount").unwrap().signless_value())
                    .collect::<Vec<_>>();
                assert_eq!(requests, if limit == 128 { vec![] } else { vec![i64::from(limit)] });
            }
            let mut joins = vec![0; paths.len()];
            let mut issuers = Vec::new();
            for op in ops {
                assert!(!is_named(&op, "gpu.barrier"));
                let claim = is_named(&op, "nvvm.clusterlaunchcontrol.try.cancel");
                if !claim && !is_named(&op, "llvm.nvvm.barrier.cta.sync.count") {
                    continue;
                }
                let group = successors(Some(op), |op| op.parent_operation().unwrap())
                    .find_map(|ancestor| paths.iter().position(|&path| ancestor.parent_block().unwrap() == Some(path)))
                    .unwrap();
                if claim {
                    let guard = op.parent_operation().unwrap().unwrap().operand_value(0).unwrap();
                    issuers.extend(
                        (group * 128..(group + 1) * 128).filter(|&id| evaluate(guard, vec![(thread, id)]) != 0),
                    );
                } else {
                    assert_eq!(integer_constant(op.operand_value(0).unwrap()), 0);
                    assert_eq!(integer_constant(op.operand_value(1).unwrap()), threads);
                    joins[group] += 1;
                }
            }
            assert_eq!(issuers, [(control + 1) * 32]);
            assert!(joins[0] > 0 && joins.iter().all(|&count| count == joins[0]));
            assert_serializes(&module);
        }
        // The fourth slot owns bytes 49152..65536. The invariant stays live through readout.
        assert!(Compiler.module(&context, &kernel, &target, &options(49152), &schedule(4)).is_err());
        assert!(Compiler.module(&context, &kernel, &target, &options(65536), &schedule(2)).is_err());
        assert!(Compiler.module(&context, &kernel, &target, &settings, &schedule(5)).is_err());
    }

    #[test]
    fn test_lowering_product_pipeline_paired_rows() {
        let matrix = ArrayType::new_static(BF16, [256, 128]);
        let definition = paired_rows::definition::<64>(&matrix, &matrix, &matrix).unwrap();
        let kernel = definition.verify().unwrap();
        let options = Options::default()
            .with_mma(Mma::Tmem)
            .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SingleBlock));
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let context = Context::new();

        // Each pair of projections reads a shared input and commits together. Each update
        // contracts 64 elements from tensor memory, using four instructions per group.
        let target = ring_target();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        assert_eq!(product_groups(&module), [[0, 16], [0, 16], [8, 0]]);
        assert_serializes(&module);

        // With space for the ring alone, both inputs stay in tensor memory. After warmup, the
        // first update and the first group's next projection share one completion.
        let limited = target.with_maximum_shared_memory_bytes(96 * 1024).unwrap();
        let module = Compiler.module(&context, &kernel, &limited, &options, &schedule).unwrap();
        assert_eq!(product_groups(&module), [[8, 0], [8, 0], [12, 0], [4, 0], [8, 0]]);
        assert_serializes(&module);
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_product_pipeline_scaled_gpu() {
        let definition = scaled_projection_definition::<0>();
        let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
            Compiler,
            ring_target(),
            Options::default()
                .with_launch(Launch::new(192).unwrap())
                .with_mma(Mma::Tmem)
                .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SingleBlock)),
            KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap()),
            MosaicGpuCustomCallAdapter,
            1,
        )
        .unwrap();

        // The third iteration reuses the first copy slot. Give each tile a distinct power of two so stale scales in
        // either product change the result, while every intermediate stays exact.
        let tiles = |rows: usize, scales: &[f32]| {
            let height = rows * scales.len();
            let values = vec![f8e4m3fn::from_f32(1.0).unwrap(); height * 32];
            let factors = scales.iter().flat_map(|&scale| vec![f8e8m0fnu::from_f32(scale).unwrap(); rows]).collect();
            [Array::matrix(height, 32, values).unwrap(), Array::matrix(height, 1, factors).unwrap()]
        };
        let inputs = [tiles(128, &[1.0]), tiles(32, &[1.0, 2.0, 4.0]), tiles(256, &[2.0, 4.0, 8.0])].concat();
        let actual = run_gpu_kernel(&gpu_session(), &definition, binding, &inputs);

        // Each projection sums 32 scaled ones. Each update sums 32 copies of the encoded projection.
        let expected = 32.0f32 * 32.0 * (1.0 * 2.0 + 2.0 * 4.0 + 4.0 * 8.0);
        assert_eq!(actual.len(), 128 * 256 * 4);
        for (index, &bytes) in actual.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(f32::from_ne_bytes(bytes), expected, "element {index}");
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_product_pipeline_paired_rows_gpu() {
        let session = gpu_session();
        let matrix = ArrayType::new_static(BF16, [256, 128]);
        let shared = ArrayType::new_static(BF16, [512, 128]);
        for (width, definition) in [
            (64, paired_rows::definition::<64>(&matrix, &matrix, &matrix).unwrap()),
            (128, paired_rows::definition::<128>(&matrix, &shared, &shared).unwrap()),
        ] {
            let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                Compiler,
                Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap(),
                Options::default()
                    .with_mma(Mma::Tmem)
                    .with_loop_schedule(LoopSchedule::Products(ProductSchedule::SingleBlock)),
                KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap()),
                MosaicGpuCustomCallAdapter,
                1,
            )
            .unwrap();

            // The first group adds tiles 1 through 4. The second doubles its running sum before each addition.
            // Division by four times the peak leaves the tile width times 10/4 and 26/4.
            let queries = (1..=2).flat_map(|group| [bf16::from_f32(group as f32); 128 * 128]).collect();
            let values = (1..=4).flat_map(|tile| vec![bf16::from_f32(tile as f32); width * 128]).collect();
            let inputs = [
                Array::matrix(256, 128, queries).unwrap(),
                Array::matrix(4 * width, 128, vec![bf16::from_f32(1.0 / 128.0); 4 * width * 128]).unwrap(),
                Array::matrix(4 * width, 128, values).unwrap(),
            ];
            let actual = run_gpu_kernel(&session, &definition, binding, &inputs);
            assert_eq!(actual.len(), 256 * 128 * 4);
            for (index, &bytes) in actual.as_chunks::<4>().0.iter().enumerate() {
                let expected = width as f32 * if index < 128 * 128 { 2.5 } else { 6.5 };
                assert_eq!(f32::from_ne_bytes(bytes), expected, "element {index}");
            }
        }
    }

    #[test]
    fn test_lowering_product_pipeline_order() {
        let definition = projection_definition::<1, 32, 1>(64, 32);
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let step = work.entry().only_loop().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let context = Context::new();

        // The projection contracts 64 elements and the update contracts 32. Count the 16-element instructions between
        // commits to distinguish the two groups in the emitted loop.
        let projection = step.body().projections().next().unwrap();
        let update = step.body().update(0).unwrap().product();
        let first = Schedule::single_block(&work, |pipeline| {
            pipeline.project(&projection)?;
            pipeline.update(&update)
        })
        .unwrap();
        let first = options.clone().with_loop_schedule(LoopSchedule::Explicit(first));
        let report = Compiler.report(&kernel, &target, &first, &schedule);
        assert_eq!(report, Compiler.report(&kernel, &target, &options, &schedule));
        let key = Compiler.code_generation_key(&target, &first, &report).unwrap();
        let module = Compiler.module(&context, &kernel, &target, &first, &schedule).unwrap();
        assert_eq!(product_groups(&module), [[4, 0], [2, 0]]);

        let reversed = Schedule::single_block(&work, |pipeline| {
            pipeline.update(&update)?;
            pipeline.project(&projection)
        })
        .unwrap();
        let reversed = options.with_loop_schedule(LoopSchedule::Explicit(reversed));
        let report = Compiler.report(&kernel, &target, &reversed, &schedule);
        assert_ne!(Compiler.code_generation_key(&target, &reversed, &report).unwrap(), key);
        let module = Compiler.module(&context, &kernel, &target, &reversed, &schedule).unwrap();
        assert_eq!(product_groups(&module), [[2, 0], [4, 0]]);
        assert_serializes(&module);

        // The reversed order must fail admission if the handoff would need a third slot.
        let deeper = schedule.with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let reason = "cannot apply `Products(SingleBlock)` (issuing the update first requires two copy stages)";
        assert!(matches!(
            Compiler.admit(&kernel, &target, &reversed, &deeper),
            Err(KernelCompilationError::Unsupported { location: Some(location), requested, .. })
                if location.instruction() == projection.instruction() && requested == reason,
        ));

        // Issuing a projection after the previous update is legal. Using it as the update changes the sum.
        let swapped = Schedule::single_block(&work, |pipeline| {
            pipeline.update(&projection)?;
            pipeline.project(&update)
        })
        .unwrap();
        let swapped = first.with_loop_schedule(LoopSchedule::Explicit(swapped));
        let reason = "cannot apply `Products(SingleBlock)` (the update must be the product added to the running sum)";
        assert!(matches!(
            Compiler.admit(&kernel, &target, &swapped, &schedule),
            Err(KernelCompilationError::Unsupported { location: Some(location), requested, .. })
                if location.instruction() == projection.instruction() && requested == reason,
        ));
    }

    #[test]
    fn test_lowering_product_pipeline_chain_order() {
        let definition = projection_definition::<1, 32, 2>(64, 32);
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let first = work.entry().loop_at(0).unwrap().body();
        let second = work.entry().loop_at(1).unwrap().body();
        let pipeline = Schedule::single_block(&work, |pipeline| {
            pipeline.project(&first.product(0)?)?;
            pipeline.update(&first.product(1)?)?;
            pipeline.update(&second.product(1)?)?;
            pipeline.project(&second.product(0)?)
        })
        .unwrap();

        // The two loops drain independently. Only the second one issues the update before the projection.
        let target = Target::new(10, 0).unwrap();
        let options = Options::default()
            .with_launch(Launch::new(192).unwrap())
            .with_mma(Mma::Tmem)
            .with_loop_schedule(LoopSchedule::Explicit(pipeline));
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
        assert_eq!(product_groups(&module), [[4, 0], [2, 0], [2, 0], [4, 0]]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_product_pipeline_projection_order() {
        let definition = double_projection_definition(32, 32);
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let body = work.entry().only_loop().unwrap().body();
        let split = Schedule::single_block(&work, |pipeline| {
            pipeline.project(&body.product(0)?)?;
            pipeline.update(&body.product(2)?)?;
            pipeline.project(&body.product(1)?)
        });
        assert!(matches!(
            split.map_err(Error::into_cause),
            Err(Error::Invalid { message }) if message == "both projections must issue together",
        ));

        let pipeline = Schedule::single_block(&work, |pipeline| {
            pipeline.project(&body.product(1)?)?;
            pipeline.project(&body.product(0)?)?;
            pipeline.update(&body.product(2)?)
        })
        .unwrap();

        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let key = |options| {
            let report = Compiler.report(&kernel, &target, options, &schedule);
            Compiler.code_generation_key(&target, options, &report).unwrap()
        };
        let reversed = options.clone().with_loop_schedule(LoopSchedule::Explicit(pipeline));
        assert_ne!(key(&options), key(&reversed));

        // The additional projection reads its invariant from shared memory. It must issue first, and both projections
        // still share a single commit before the update.
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &reversed, &schedule).unwrap();
        let first = operations(&module)
            .into_iter()
            .filter(|operation| operation.name().as_str() == Ok("llvm.call_intrinsic"))
            .find(|operation| {
                let name = operation.string_attribute("intrin").unwrap().string().as_str().unwrap();
                name.starts_with("llvm.nvvm.tcgen05.mma.")
            })
            .unwrap();
        assert_eq!(first.string_attribute("intrin").unwrap().string().as_str(), Ok("llvm.nvvm.tcgen05.mma.shared"));
        assert_eq!(product_groups(&module), [[2, 2], [2, 0]]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_product_pipeline_two_projections() {
        let definition = double_projection_definition(256, 256);
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();

        // The full sum needs 256 columns. Keeping the second invariant in shared memory leaves 128 columns for
        // the first invariant and two slots of 64 columns each for the projections.
        let [launch] = named_operations(&module, "gpu.launch");
        assert_eq!(integer_constant(launch.operand_value(1).unwrap()), 1);
        let [allocation] = named_operations(&module, "nvvm.tcgen05.alloc");
        assert_eq!(integer_constant(allocation.operand_value(1).unwrap()), 512);

        // The pipeline needs both projections but has no row reduction to reassociate.
        let requested = options.clone().with_reassociated_rows(true);
        let report = Compiler.report(&kernel, &target, &requested, &schedule);
        assert!(matches!(report.settings()["reassociated_rows"], KernelSetting::Ignored(_)));

        // Charge the packed matrix once alongside three pairs of staged tiles and the transaction barriers.
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        let (_, resources) = plan.entry.pipeline().unwrap().resources().next().unwrap();
        assert_eq!(resources.shared_bytes, 128 * 256 * 2 + 3 * 2 * 32 * 256 * 2 + 11 * 8);

        // One completion signal covers both projections. The update reuses the first tile in the other orientation.
        assert_eq!(product_groups(&module), [[16, 16], [2, 0]]);

        // Both projections must read disjoint halves of the same register vector.
        let dimensions = [VectorTypeDimension::Fixed(64)];
        let vector = context.vector_type(context.float32_type(), &dimensions, context.unknown_location()).unwrap();
        let mut elements = operations(&module)
            .into_iter()
            .filter(|operation| operation.name().as_str() == Ok("llvm.extractelement"))
            .filter(|element| element.operand_value(0).unwrap().r#type().unwrap() == vector.as_ref())
            .peekable();
        let row = elements.peek().unwrap().operand_value(0).unwrap();
        let mut columns = elements
            .map(|element| {
                assert_eq!(element.operand_value(0).unwrap(), row);
                integer_constant(element.operand_value(1).unwrap())
            })
            .collect::<Vec<_>>();
        columns.sort_unstable();
        assert!(columns.into_iter().eq(0..64));
        assert_serializes(&module);
    }

    fn reordered_projection() -> KernelDefinition<GpuOperation> {
        /// Adds two 32-column projections and reuses the first projection's input tile to update the sum.
        #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
        fn project(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = BF16, rank = 2)] first: &Array,
            #[input(data_type = BF16, rank = 2)] second: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = BF16, shape = [128, 512])] output: &mut Array,
        ) {
            let input = left.load();
            let additional = right.load();
            let projections = first.tiles([32, 512]).pad(0.0);
            let weights = second.tiles([32, 512]).pad(0.0);
            let end = limit.load();

            let mut sum = zeros::<f32>([128, 512]);
            let mut index = 0u32;
            #[bound(5)]
            while index < end {
                let weight = weights.load([index, 0u32]);
                let matrix = projections.load([index, 0u32]);
                let row = input.dot::<f32>(matrix.transpose([1, 0])) + additional.dot::<f32>(weight.transpose([1, 0]));
                sum += (row as bf16).dot::<f32>(matrix);
                index += 1u32;
            }
            output.store((sum * 0.5) as bf16);
        }

        let [left, right, limit] = types([(BF16, &[128, 512]), (BF16, &[160, 512]), (U32, &[])]);
        project::definition(&left, &left, &right, &right, &limit).unwrap()
    }

    #[cfg(feature = "xla")]
    /// A single nonzero in each invariant row selects one channel of each staged matrix.
    /// This makes the two projections directly computable without a reference matmul.
    fn check_interleaved_projection(device: bool) {
        let definition = reordered_projection();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        assert_eq!(plan.entry.pipeline().unwrap().loops[0].reclaimed, Some(0..4096));

        let session = device.then(gpu_session);
        let left = |r: usize| (r * 37 + 1) % 512;
        let right = |r: usize| (511 - r * 19 % 512) % 512;
        let first = |k: usize, j: usize| ((k * 73 + j * 41 + k * j * 3) % 97 % 5) as i32 - 2;
        let second = |k: usize, j: usize| ((k * 19 + j * 11 + k * j * 7) % 71 % 7) as i32 - 3;
        let matrix = |rows: usize, element: &dyn Fn(usize, usize) -> i32| {
            let values = (0..rows * 512).map(|i| bf16::from_f32(element(i / 512, i % 512) as f32)).collect();
            Array::matrix(rows, 512, values).unwrap()
        };
        let inputs = [
            matrix(128, &|r, j| i32::from(j == left(r))),
            matrix(128, &|r, j| -2 * i32::from(j == right(r))),
            matrix(160, &first),
            matrix(160, &second),
        ];
        for count in [0usize, 1, 3, 5] {
            let mut arguments = inputs.to_vec();
            arguments.push(Array::scalar(count as u32).unwrap());
            let actual = if let Some(session) = &session {
                let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                    Compiler,
                    target.clone(),
                    options.clone(),
                    schedule,
                    MosaicGpuCustomCallAdapter,
                    1,
                )
                .unwrap();
                run_gpu_kernel(session, &definition, binding, &arguments)
            } else {
                definition.interpret(arguments, 1).unwrap().remove(0).storage_bytes().to_vec()
            };
            assert_eq!(actual.len(), 128 * 512 * 2);
            for (i, &bytes) in actual.as_chunks::<2>().0.iter().enumerate() {
                let (r, j) = (i / 512, i % 512);
                let sum =
                    (0..32 * count).map(|k| (first(k, left(r)) - 2 * second(k, right(r))) * first(k, j)).sum::<i32>();
                let expected = bf16::from_f32(0.5 * sum as f32);
                assert_eq!(u16::from_ne_bytes(bytes), expected.to_bits(), "count {count}, row {r}, column {j}");
            }
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    fn test_interleaved_projection_reference() {
        check_interleaved_projection(false);
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a Blackwell GPU and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_interleaved_projection_gpu() {
        check_interleaved_projection(true);
    }

    #[test]
    fn test_lowering_product_pipeline_reordered_inputs() {
        let definition = reordered_projection();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = |stages| KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
        let context = Context::new();

        let two = schedule(2);
        let plan = Plan::new(&kernel, &target, &options, &two).unwrap();
        assert_eq!(plan.entry.pipeline().unwrap().loops[0].reclaimed, Some(0..4096));
        let module = Compiler.module(&context, &kernel, &target, &options, &two).unwrap();
        assert_eq!(product_groups(&module), [[0, 4], [16, 48]]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_product_pipeline_interleaved_prefix() {
        /// Adds two 32-column projections and reuses the first projection's input tile to update the sum.
        #[kernel(crate = "ryft_kernels")]
        fn project(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = BF16, rank = 2)] first: &Array,
            #[input(data_type = BF16, rank = 2)] second: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = F32, shape = [128, 512])] output: &mut Array,
        ) {
            let input = left.load();
            let additional = right.load();
            let projections = first.tiles([32, 512]).pad(0.0);
            let weights = second.tiles([32, 512]).pad(0.0);
            let end = limit.load();

            let mut sum = zeros::<f32>([128, 512]);
            let mut index = 0u32;
            #[bound(5)]
            while index < end {
                let matrix = projections.load([index, 0u32]);
                let weight = weights.load([index, 0u32]);
                let row = input.dot::<f32>(matrix.transpose([1, 0])) + additional.dot::<f32>(weight.transpose([1, 0]));
                sum += (row as bf16).dot::<f32>(matrix);
                index += 1u32;
            }
            output.store(sum);
        }

        let [left, right, limit] = types([(BF16, &[128, 512]), (BF16, &[160, 512]), (U32, &[])]);
        let definition = project::definition(&left, &left, &right, &right, &limit).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = |stages| KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
        let context = Context::new();

        let two = schedule(2);
        let plan = Plan::new(&kernel, &target, &options, &two).unwrap();
        let step = &plan.entry.pipeline().unwrap().loops[0];
        assert_eq!(plan.parallel_count, 2);
        assert_eq!(step.reclaimed, Some(32768..36864));
        assert_eq!(step.shared_elements(), [32768, 16384]);
        assert_eq!(step.pair.layout().invariant_columns(), 128);
        assert_eq!(step.pair.layout().invariant(), 384);
        let module = Compiler.module(&context, &kernel, &target, &options, &two).unwrap();
        assert_eq!(product_groups(&module), [[0, 4], [16, 48]]);
        assert_serializes(&module);

        let short = schedule(2).with_maximum_scratch_bytes(plan.shared_memory.bytes - 1);
        let fallback = Plan::new(&kernel, &target, &options, &short).unwrap();
        assert!(fallback.entry.pipeline().is_none_or(|pipeline| pipeline.loops[0].reclaimed.is_none()));
        assert!(fallback.shared_memory.bytes < plan.shared_memory.bytes);

        // A column partition remains binding even when a row partition would fit.
        let work = LoopWork::new(&kernel).unwrap();
        let body = work.entry().only_loop().unwrap().body();
        let pin = |groups| {
            Schedule::single_block(&work, |pipeline| {
                pipeline.partition(NonZeroUsize::new(groups).unwrap())?;
                pipeline.project(&body.product(0)?)?;
                pipeline.project(&body.product(1)?)?;
                pipeline.update(&body.product(2)?)
            })
            .unwrap()
        };
        let pinned = options.with_loop_schedule(LoopSchedule::Explicit(pin(2)));
        assert!(Plan::new(&kernel, &target, &pinned, &two).is_err());
    }

    #[test]
    fn test_lowering_product_pipeline_narrow_projections() {
        /// Adds two 16-column projections and reuses the first projection's input tile to update the sum.
        #[kernel(crate = "ryft_kernels")]
        fn project(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2)] right: &Array,
            #[input(data_type = BF16, rank = 2)] first: &Array,
            #[input(data_type = BF16, rank = 2)] second: &Array,
            #[input(data_type = U32, rank = 0)] limit: &Array,
            #[output(data_type = F32, shape = [128, 512])] output: &mut Array,
            #[output(data_type = U32, shape = [])] count: &mut Array,
        ) {
            let input = left.load();
            let additional = right.load();
            let projections = first.tiles([16, 512]).pad(0.0);
            let weights = second.tiles([16, 512]).pad(0.0);
            let end = limit.load();

            let mut sum = zeros::<f32>([128, 512]);
            let mut index = 0u32;
            #[bound(5)]
            while index < end {
                let matrix = projections.load([index, 0u32]);
                let weight = weights.load([index, 0u32]);
                let row = input.dot::<f32>(matrix.transpose([1, 0])) + additional.dot::<f32>(weight.transpose([1, 0]));
                sum += (row as bf16).dot::<f32>(matrix);
                index += 1u32;
            }
            output.store(sum);
            count.store(index);
        }

        let [left, right, limit] = types([(BF16, &[128, 512]), (BF16, &[80, 512]), (U32, &[])]);
        let definition = project::definition(&left, &left, &right, &right, &limit).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let options = Options::default().with_launch(Launch::new(192).unwrap()).with_mma(Mma::Tmem);
        let schedule = |stages| KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
        let context = Context::new();

        // Both projections need the complete tile. Two stages leave room for a shared suffix of the first input. A
        // third stage displaces it, so each block keeps fewer output channels instead.
        for (stages, groups, suffix, issues) in [(2, 2, 128, [[1, 0], [24, 40]]), (3, 4, 0, [[32, 32], [1, 0]])] {
            let schedule = schedule(stages);
            let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
            let pipeline = plan.entry.pipeline().unwrap();
            let step = &pipeline.loops[0];
            assert_eq!(plan.parallel_count, groups);
            assert_eq!(step.pair.layout().invariant_columns(), (512 - suffix) / 2);
            assert_eq!(step.pair.layout().shared_suffix(), suffix);
            assert_eq!(pipeline.matrices().len(), 2);
            assert!(pipeline.matrices().iter().all(|matrix| matrix.shape() == [16, 512]));
            assert!(step.shared_update);

            let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            assert_eq!(product_groups(&module), issues);
            assert_serializes(&module);
        }

        // The projection has no legal ordinary fallback if a fourth slot exceeds the budget.
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule(4)).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: "dot", reason })
                if reason == "16 output columns require two paired `BF16` projections and a resident update \
                              (the complete copy ring exceeds the shared memory budget)",
        ));
    }

    #[test]
    fn test_lowering_product_pipeline_chain() {
        // Override just the first window. The second can reuse its ring with fewer slots.
        let (call, body, _) = projection_definition::<1, 64, 2>(32, 32).into_parts();
        let mut stages = NonZeroUsize::new(3);
        let body = body
            .map_operations(|operation| {
                if let KernelOperation::Portable(ArrayIrOperation::While(loop_operation)) = operation
                    && let Some(stages) = stages.take()
                {
                    return Ok(KernelOperation::Portable(ArrayIrOperation::While(
                        loop_operation.with_pipeline_stages(stages),
                    )));
                }
                Ok(operation.clone())
            })
            .unwrap();
        let definition = KernelDefinition::new(call, body).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(10, 0).unwrap();
        let options = Options::default().with_mma(Mma::Tmem);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let plan = Plan::new(&kernel, &target, &options, &schedule).unwrap();
        let pipeline = plan.entry.pipeline().unwrap();
        let windows = pipeline.resources().map(|(_, usage)| (usage.stages, usage.columns)).collect::<Vec<_>>();
        assert_eq!(windows, [(3, 256), (2, 256)]);

        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let first = pipeline.loops[0].id;
        let setting = format!("pipeline_stages[{},{}]", first.region().index(), first.index());
        assert_eq!(report.settings()[&setting], KernelSetting::Applied("3".into()));
        assert_eq!(report.effective_schedule().pipeline_stages(), schedule.pipeline_stages());

        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();

        // Both windows update the same resident sum. Pass the first loop's final scale directly to the second.
        let [allocation] = named_operations(&module, "nvvm.tcgen05.alloc");
        assert_eq!(integer_constant(allocation.operand_value(1).unwrap()), 256);
        let operations = operations(&module);
        let loops = operations
            .iter()
            .filter(|operation| operation.name().as_str() == Ok("scf.for") && operation.result_count() == 1)
            .collect::<Vec<_>>();
        let [first, second] = loops.as_slice() else { panic!("expected one row loop per window") };
        let rows = first.parent_operation().unwrap().unwrap();
        assert_eq!(rows.name().as_str(), Ok("scf.if"));
        assert_eq!(second.operand_value(3).unwrap(), rows.result(0).unwrap().as_ref());

        // Each warp must rescale even when the only factor different from one is a NaN.
        for multiply in named_operations::<2>(&module, "arith.mulf") {
            let branch = multiply.parent_operation().unwrap().unwrap();
            assert_eq!(branch.name().as_str(), Ok("scf.if"));
            let vote = producer(branch.operand_value(0).unwrap());
            assert_eq!(vote.string_attribute("intrin").unwrap().string().as_str(), Ok("llvm.nvvm.vote.any.sync"));
            let changed = producer(vote.operand_value(1).unwrap());
            assert_eq!(changed.name().as_str(), Ok("arith.cmpf"));
            assert_eq!(
                changed.integer_attribute("predicate").unwrap().signless_value(),
                FloatingPointComparisonPredicate::NotEqual as i64,
            );
            let factor = producer(multiply.operand_value(1).unwrap());
            assert_eq!(changed.operand_value(0).unwrap(), factor.operand_value(0).unwrap());
            let one = producer(changed.operand_value(1).unwrap());
            assert_eq!(integer_constant(one.operand_value(0).unwrap()), i64::from(1.0f32.to_bits()));
        }

        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_product_ring() {
        let target = |minor| Target::new(10, minor).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
        let native = target(7).with_ptx_version(9, 4);
        for (blocks, threads, stages, start, target, early) in [
            (1, 128, 2, 0, &ring_target(), false),
            (1, 128, 2, 1, &native, true),
            (1, 128, 3, 2, &native, false),
            (1, 192, 3, 2, &ring_target(), false),
            (2, 128, 2, 2, &native, true),
            (2, 128, 2, 1, &target(7), false),
            (2, 128, 2, 0, &target(3).with_ptx_version(9, 4), false),
            (2, 128, 3, 1, &ring_target(), false),
            (2, 128, 3, 0, &ring_target(), false),
        ] {
            // The ring starts a sum either by testing the counter or by absorbing the product before the loop.
            // If that product does not immediately precede the first tile in the loop, the ring only adds to it.
            let iterations = 7;
            let tile = [128 * blocks, 128 * blocks, 64];
            let starts_sum = start <= 1;
            let end = if starts_sum { iterations } else { start + iterations };
            let definition = product_tiles(tile, end, [2, 2], false, |state| {
                let context = state[0].context();
                let completion = [TmemOperation::Commit, TmemOperation::Wait];
                let accumulate = if start == 0 {
                    Accumulation::Runtime
                } else {
                    issue_product(&context.scalar::<i64>(0)?, state, tile, false, &completion)?;
                    Accumulation::Constant(true)
                };
                context.for_loop(start..end, None, state.to_vec(), |index, state| {
                    issue_product(&index, &state, tile, accumulate, &completion)?;
                    Ok(state)
                })?;
                Ok(())
            });
            let kernel = definition.verify().unwrap();
            let launch = Launch::new(threads).unwrap().with_blocks_per_cluster(blocks as u32).unwrap();
            let options = Options::default().with_launch(launch).with_tma(true);
            let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(stages).unwrap());
            let context = Context::new();
            let module = Compiler.module(&context, &kernel, target, &options, &schedule).unwrap();

            // A block of 192 threads has separate warps for the products and the copies. The others issue the products
            // from the first of their computation warps and the copies from the last one.
            let [issuer, copier] = if threads == 192 { [128, 160] } else { [0, 96] };

            // The barriers of the ring follow its tiles and the two slots of the final store, which a block of 192
            // threads does not have. The completion barrier of the explicit wait comes next at a multiple of 16 bytes.
            let store_slots = if threads == 192 { 0 } else { 2 };
            let bytes = 128 * 64 * size_of::<bf16>();
            let mask = (1 << blocks) - 1;
            let token = ProductBarrier::count(stages) + 1;
            let input = |iteration| 1 + iteration % stages;
            let left = |iteration| 1 + stages + iteration % stages;
            let release = |iteration| 5 + stages + iteration % stages;
            let mut ring_barriers = (0..stages).map(input).collect::<Vec<_>>();
            if early {
                ring_barriers.extend((0..stages).map(left));
            }
            ring_barriers.extend((0..stages).map(release));

            let inputs = |iteration| [iteration % stages * bytes, (stages + iteration % stages) * bytes];
            let other = |name: &str| Site::Other(name.to_owned());

            let [launch] = named_operations(&module, "gpu.launch");
            let body = launch.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();

            // The final store follows the ring and starts with a load from tensor memory.
            let ring = body
                .operations()
                .unwrap()
                .map(Result::unwrap)
                .take_while(|operation| operation.name().as_str() != Ok("nvvm.tcgen05.ld"))
                .collect::<Vec<_>>();
            let slots = (0..32).collect::<Vec<_>>();
            let indices = [0, 32, issuer, issuer + 1, copier, copier + 1];
            for (rank, index) in (0..blocks).flat_map(|rank| indices.map(|index| (rank, index))) {
                let sites = thread_sites(body, &ring, rank, index, (2 * stages + store_slots) * bytes, &slots, None);

                // Every step between two block barriers starts by acquiring earlier products, and by joining the peer
                // unless the step follows a wait for a product. The initialization follows the wait for the product
                // before the ring. If the ring computes the first product, it follows the allocation instead.
                let join = if blocks == 2 {
                    vec![other("nvvm.cluster.arrive.relaxed"), other("nvvm.cluster.wait")]
                } else {
                    Vec::new()
                };
                let mut initialization = Vec::new();
                if !starts_sum {
                    initialization.push(Site::Fence(Tcgen05FenceKind::After));
                } else if blocks == 2 {
                    initialization.push(other("llvm.nvvm.fence.release.sync_restrict.space.cta.scope.cluster"));
                    initialization.extend(join.clone());
                }

                // All threads of an issuing warp follow its waits, but only the first one has the other effects.
                if index >= copier {
                    initialization.push(Site::Elect);
                }
                let barriers = match index {
                    0 => vec![(token, 1)],
                    index if index == copier => ring_barriers.iter().map(|&barrier| (barrier, 1)).collect(),
                    _ => Vec::new(),
                };
                if !barriers.is_empty() {
                    initialization.extend(
                        barriers
                            .into_iter()
                            .map(|(barrier, arrivals)| Site::Initialize { barrier: [rank, barrier], arrivals }),
                    );
                    initialization.push(other("nvvm.fence.mbarrier.init"));
                }
                initialization.push(Site::Publish(SharedSpace::Cta));

                let mut products = join;
                products.push(Site::Fence(Tcgen05FenceKind::After));
                let wait = |barrier, generation| Site::Wait {
                    barrier: [rank, barrier],
                    parity: generation % 2,
                    cluster: blocks == 2,
                };
                let elected = index % 32 == 0;
                if index >= copier {
                    for iteration in 0..iterations {
                        if iteration >= stages {
                            let barrier = if early { left(iteration) } else { release(iteration) };
                            products.push(wait(barrier, iteration / stages - 1));
                        }
                        products.push(Site::Elect);

                        // Both blocks credit the barrier of the first one, which expects the bytes of both.
                        let barrier = [0, input(iteration)];
                        if elected && rank == 0 {
                            products.push(Site::Expect { barrier, bytes: 2 * blocks * bytes });
                        }
                        let [rows, columns] = inputs(iteration);
                        if elected {
                            products.push(Site::Copy { barrier, destination: rows });
                        }
                        if early {
                            if iteration >= stages {
                                products.push(wait(release(iteration), iteration / stages - 1));
                            }
                            products.push(Site::Elect);
                        }
                        if elected {
                            products.push(Site::Copy { barrier, destination: columns });
                        }
                    }
                    for iteration in iterations - stages..iterations {
                        if early {
                            products.push(wait(left(iteration), iteration / stages));
                        }
                        products.push(wait(release(iteration), iteration / stages));
                    }
                    products.push(Site::Elect);
                    if elected {
                        products.extend(ring_barriers.iter().map(|&barrier| Site::Retire { barrier: [rank, barrier] }));
                    }
                }
                if (issuer..issuer + 32).contains(&index) && rank == 0 {
                    for iteration in 0..iterations {
                        products.extend([
                            wait(input(iteration), iteration / stages),
                            Site::Fence(Tcgen05FenceKind::After),
                            Site::Elect,
                        ]);
                        if elected {
                            products.push(Site::Product { inputs: inputs(iteration), column: 0 });
                        }
                        products.push(Site::Elect);
                        if elected {
                            if early {
                                products.push(Site::ReadLeft { barrier: [0, left(iteration)], mask });
                            }
                            products.push(Site::Commit { barrier: [0, release(iteration)], mask });
                        }
                    }

                    // The final commit only covers the products if the same thread issues it.
                    products.push(Site::Elect);
                    if elected {
                        products.push(Site::Commit { barrier: [0, token], mask });
                    }
                }
                if index == issuer {
                    products.extend([
                        wait(token, 0),
                        Site::Retire { barrier: [rank, token] },
                        Site::Fence(Tcgen05FenceKind::Before),
                    ]);
                }

                // The allocation precedes the ring, and so do the copies and the product that are not part of it. Two
                // blocks also meet before they allocate.
                let first = if starts_sum { blocks } else { 4 + blocks };
                let steps = sites.split(|site| *site == other("gpu.barrier")).collect::<Vec<_>>();
                assert_eq!(
                    steps[first..first + 2],
                    [initialization.as_slice(), products.as_slice()],
                    "thread {index} of {rank}",
                );
            }

            // Each product takes four native instructions. If the ring starts the sum, only the first instruction
            // compares the iteration with zero.
            let accumulates = operations(&module)
                .into_iter()
                .filter(|operation| {
                    operation.name().as_str() == Ok("llvm.call_intrinsic")
                        && operation.string_attribute("intrin").unwrap().string().as_str()
                            == Ok("llvm.nvvm.tcgen05.mma.shared")
                })
                .map(|product| product.operand_value(4).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(accumulates.len(), if starts_sum { 4 } else { 8 });
            if starts_sum {
                let comparison = producer(accumulates[0]);
                assert_eq!(comparison.name().as_str(), Ok("arith.cmpi"));
                assert_eq!(
                    comparison.integer_attribute("predicate").unwrap().signless_value(),
                    IntegerComparisonPredicate::NotEqual as i64,
                );

                // The election encloses the product in the body of the loop.
                let election = comparison.parent_operation().unwrap().unwrap();
                let iteration = election.parent_block().unwrap().unwrap().argument(0).unwrap().as_ref();
                assert_eq!(comparison.operand_value(0).unwrap(), iteration);
                assert_eq!(integer_constant(comparison.operand_value(1).unwrap()), 0);
            } else {
                assert_eq!(integer_constant(accumulates[0]), 0);
            }
            for &accumulate in &accumulates[1..] {
                assert_eq!(integer_constant(accumulate).abs(), 1);
            }
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_product_ring_wide_columns() {
        let tile = [128, 512, 64];
        let definition = accumulating_loop(tile, 3, |_, _| Ok(()));
        let kernel = definition.verify().unwrap();
        let options = Options::default().with_launch(ring_launch(1)).with_tma(true);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let context = Context::new();
        let module = Compiler.module(&context, &kernel, &ring_target(), &options, &schedule).unwrap();

        // Each product takes four steps along the contraction for each half of the columns. The second half starts 256
        // columns further in tensor memory and four swizzled groups of 64 columns and 64 rows further in the input.
        // Each group has 512 units of 16 bytes. A step along the contraction advances by 16 rows, i.e., 128 units.
        let products = operations(&module)
            .into_iter()
            .filter(|operation| {
                operation.name().as_str() == Ok("llvm.call_intrinsic")
                    && operation.string_attribute("intrin").unwrap().string().as_str()
                        == Ok("llvm.nvvm.tcgen05.mma.shared")
            })
            .map(|product| [0, 2].map(|index| constant_offset(product.operand_value(index).unwrap())))
            .collect::<Vec<_>>();
        let expected = [[0, 0], [256, 2048]]
            .into_iter()
            .flat_map(|[address, start]| [0, 128, 256, 384].map(|step| [address, start + step]))
            .collect::<Vec<_>>();
        assert_eq!(products, expected);
        assert_serializes(&module);
    }
}
