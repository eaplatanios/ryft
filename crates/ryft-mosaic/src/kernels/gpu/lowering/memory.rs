//! Native copies between global and shared memory, and atomic updates of global memory.
//!
//! A copy runs asynchronously, so the threads of a block can compute while the data moves. Planning checks each copy
//! against the hardware limits and selects the instruction family. Emission then issues the copies, waits for them and
//! publishes the results with block barriers. For global loads the compiler checks that each source remains immutable
//! until the copy completes and that each destination owns an entire scratch allocation. Atomic updates use no copy and
//! need no plan. Each one becomes one instruction or a compare-and-exchange loop of the thread that executes it.
//!
//! # Loads from Global Memory
//!
//! Three mechanisms move data into shared memory.
//!
//! - **Copy groups** (`cp.async`) are the default for an explicit [`AsyncCopyOperation`]. Each thread copies its share
//!   of the elements in transfers of 4, 8 or 16 bytes and commits them as one group. Each thread commits its groups in
//!   issue order. [`KernelSchedule::buffering_depth`](ryft_kernels::KernelSchedule::buffering_depth) bounds the number
//!   of pending groups. The default is two when a pair splits a pointwise output and one otherwise. Copy groups
//!   also prefetch matrix inputs and the tiles of a pipelined loop when a bulk copy does not apply.
//! - **TMA copies** (`cp.async.bulk.tensor`) replace the copy groups of explicit copies when [`Options::with_tma`]
//!   selects them. Each copy has its own descriptor, which the host builds, and its own transaction barrier. One join
//!   at the start of the program publishes all of these barriers. An independent block can exit after every thread
//!   waits. A cluster or a block that reuses the storage retires the barriers after a final join. The native transfers
//!   of images and gathered rows follow the same protocol.
//! - **Bulk copies** (`cp.async.bulk`) load the tiles of a pipelined loop. All tiles of one iteration share one
//!   transaction barrier, and the loop keeps one barrier per pipeline stage. Contiguous tiles need no descriptor. A
//!   product pipeline can use the same barrier for strided matrices, which it copies with `cp.async.bulk.tensor` and
//!   one descriptor per source that every iteration reuses. An ordinary loop selects bulk copies only if every
//!   prefetched tile allows them and the barriers fit in shared memory. A single block also requires more than 16
//!   bytes per thread per iteration. A pair needs bulk copies to keep future transfers pending across a rendezvous.
//!
//!   |                   | Copy Groups                    | TMA Copies                | Bulk Copies                  |
//!   | ----------------- | ------------------------------ | ------------------------- | ---------------------------- |
//!   | Issuing threads   | All, or only the last warps    | One copy issuer           | One copy issuer              |
//!   | Completion signal | Commit group of each thread    | One barrier per copy      | One barrier per stage        |
//!   | A wait completes  | All groups through the token   | Only the selected copy    | All tiles of one iteration   |
//!   | Pending at once   | 1 to 8 groups                  | Up to 2 copies            | One iteration per stage      |
//!   | Element size      | 4 or 8 bytes, or 2-byte pairs  | 2, 4 or 8 bytes           | 1, 2, 4 or 8 bytes           |
//!   | Size of one unit  | 4, 8 or 16 bytes per transfer  | Below 1 MiB per copy      | Below 1 MiB per iteration    |
//!   | Shape limits      | Rows aligned to the transfer   | Rank 1 to 5, extents <257 | Contiguous tile or matrix    |
//!   | Size multiple     | 4 bytes, except a last element | 16 bytes per row          | 16 bytes per tile            |
//!   | Shared alignment  | 16 bytes                       | 128 bytes                 | 16 bytes, 1024 with matrices |
//!
//! In a pair, the first block can multicast a whole TMA copy or a contiguous bulk copy of replicated scales.
//! The mask selects exactly the pair. Each block charges its own barrier for the full byte count. Scale transfers
//! borrow the completion barrier of the tensor memory copy and finish before either block packs the scales.
//!
//! The element sizes for copy groups describe explicit copies. A pipelined loop can also move 1-byte elements in
//! transfers of 4 bytes or more. The copy issuer is thread zero, or the first thread of the last warp when the block
//! dedicates that warp to copies. If the blocks have complete warps and share no tiles, the elected thread of that
//! warp issues the bulk copies of a loop instead. The consuming threads of a TMA or bulk copy wait on the transaction
//! barrier themselves, so that no block barrier has to publish the tiles.
//!
//! # Copy Group Timeline
//!
//! The following timeline shows three explicit copies with a buffering depth of two in a single block. `wait(n)` is the
//! native wait that leaves at most the newest `n` groups of the thread pending. Each column gives the native steps in
//! order and the state of each destination after those steps. A pending copy has no guarantee of completion yet.
//! A complete copy still needs a block barrier to make the destination readable by other threads.
//!
//! ```text
//! ┌───────────┬───────────┬───────────┬───────────┬───────────┬───────────┬───────────┐
//! │ Action    │ Issue `a` │ Issue `b` │ Issue `c` │ Wait `a`  │ Wait `b`  │ Wait `c`  │
//! ├───────────┼───────────┼───────────┼───────────┼───────────┼───────────┼───────────┤
//! │ native    │ commit    │ commit    │ wait(1)   │ barrier   │ wait(1)   │ wait(0)   │
//! │           │           │           │ commit    │           │ barrier   │ barrier   │
//! ├───────────┼───────────┼───────────┼───────────┼───────────┼───────────┼───────────┤
//! │ `a`       │ pending   │ pending   │ complete  │ readable  │ readable  │ readable  │
//! │ `b`       │           │ pending   │ pending   │ pending   │ readable  │ readable  │
//! │ `c`       │           │           │ pending   │ pending   │ pending   │ readable  │
//! └───────────┴───────────┴───────────┴───────────┴───────────┴───────────┴───────────┘
//! ```
//!
//! Issuing `c` at full depth first completes `a`. This wait covers only the transfers of the waiting thread, so `a`
//! still needs the block barrier at its own wait before other threads can read it. Waiting for `b` before `a` would
//! also complete `a`, because groups complete in order. A destination can be reused after its wait, once a later block
//! barrier has ordered the last reads. In a cooperating pair every block barrier first drains all pending groups,
//! because the peer observes shared storage only after a full local drain.
//!
//! # Stores to Global Memory
//!
//! One thread can write a complete shared tile, or add it to global memory, through the asynchronous proxy. Two
//! adjacent copies to independent outputs can share a fence, commit and wait. The issuer drains the group before the
//! block can reuse either source or observe either destination.
//!
//! Stores and reductions that stream a product out of tensor memory do not drain after every transfer. If one block
//! owns the whole product of a reduction, it alternates between two shared slots of 32 KiB, so one transfer can
//! progress while the block stages the next slab. If two blocks split the product, each block stages two slabs of 8
//! KiB together and refills them once their shared reads finish. Stores of 16-bit elements alternate between up to two
//! slots of 16 KiB, and each block stores its own 128 rows of the program's output. When a second group of four warps
//! stores the previous product, only those warps join the barriers that protect the slots.
//!
//! # Ownership and Synchronization
//!
//! Two independent checks protect the destination of a pending copy. The portable verifier enforces its reservation
//! from the issue through the lexical wait of its token. The compiler then tracks the storage owner of each
//! destination, which all aliases share, and records the copies, commits, waits, barriers and reads in a
//! [`CtaSynchronization`](crate::kernels::gpu::synchronization::CtaSynchronization). Replaying that record rejects
//! a read by a thread that has not waited for the copy, unless a block barrier follows the wait of another thread.
//! The elements of a copy group always need that barrier, because each thread only waits for its own transfers.
//!
//! The record covers the copies into shared memory. The transfers, fences and waits of the stores to global memory are
//! not simulated, so emission must order them correctly by construction.

use std::collections::HashMap;
use std::ops::Range;

use ryft_core::{
    ArrayAddressing, ArrayIrOperation, ArrayIrType, ArrayReferenceTransform, ArrayReferenceTransformIndex,
    ArrayReferenceTransformPath, ArraySliceAxis, ArrayType, AtomId, DataType, Instruction, InstructionId, Operation,
    ReferenceAccessMode, ReferenceRoot, ReferenceSource, ReferenceTransform, Typed, ValueId,
};
use ryft_kernels::{
    ASYNC_COPY_OPERATION_NAME, AsyncCopyOperation, Grid, GridExecution, KernelExtension, KernelOperation,
    KernelParameter, KernelParameterAccess, VerifiedKernel,
};
use ryft_mlir::dialects::arith::IntegerComparisonPredicate;
use ryft_mlir::dialects::nvvm::{CtaGroupKind, ProxyKind, SharedSpace, Tcgen05FenceKind, TmaLoadMode};
use ryft_mlir::dialects::vector::ShuffleArguments;
use ryft_mlir::dialects::{arith, gpu, llvm, memref, nvgpu, nvvm, scf, vector};
use ryft_mlir::{Attribute, Block, DetachedBlock, Type, TypeRef, UnknownLocationRef, Value};

use crate::kernels::gpu::lowering::dual::split_products::SplitProductBarriers;
use crate::kernels::gpu::lowering::module::{TMA_DESCRIPTOR_BYTES, TmaWindow, memref_type};
use crate::kernels::gpu::lowering::pipeline::{self, MatrixCopy, Pipeline, PipelineLoad, Start};
use crate::kernels::gpu::lowering::tmem::{RowOperation, Tmem};
use crate::kernels::gpu::lowering::validation::{atom_use_counts, validate_array};
use crate::kernels::gpu::lowering::{
    AtomicUpdate, Buffer, EntrySchedule, KernelValue, Lowered, Lowering, Participants, Plan, Reference, Storage, Warp,
    append, element_count, is_whole_reference_transforms, is_whole_slice, shape,
};
use crate::kernels::gpu::operations::AtomicOperation;
use crate::kernels::gpu::scheduling::WarpRole;
use crate::kernels::gpu::scheduling::placement::Completion;
use crate::kernels::gpu::scheduling::split_products::{REDUCTION_SLAB, SplitProductStep};
use crate::kernels::gpu::synchronization::SynchronizationEvent;
use crate::kernels::gpu::{Error, Launch, Options, Target};

/// How a tensor map transfer distributes data and reports completion. A multicast completes at the local
/// barrier of each destination. A matrix transfer can instead charge both blocks' bytes to one barrier.
#[derive(Copy, Clone)]
pub(super) enum TmaLoad {
    /// Copies one tile into the shared memory of the issuing block. This includes a matrix input of a WGMMA product,
    /// because Hopper does not support the group of [`Self::Matrix`].
    Tile,

    /// Copies one tile into the shared memory of both blocks of a pair, or one half of a tile into that of two blocks
    /// with separate programs.
    Multicast,

    /// Copies a matrix input of a tensor memory product. The group says which blocks' bytes the barrier expects.
    Matrix(CtaGroupKind),

    /// Copies a channels-last image window with one native image instruction.
    Image,

    /// Gathers four rows with a common column range in one native instruction.
    Gather,
}

/// One explicit copy in the entry region that uses a TMA descriptor and a transaction barrier of its own.
///
/// [`plan_tma_copies`] builds one instance per copy when [`Options::tma`] is enabled. [`Plan::new`] then reserves one
/// shared `U64` for the transaction barrier under the token and aligns the destination to 128 bytes. The host entry
/// point builds one [`TmaWindow::Whole`] descriptor per instance. During emission [`Lowering::issue_copy`] finds that
/// descriptor through the token and returns a [`CopyToken::Tma`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct TmaCopyPlan {
    /// Canonical copy result that also owns the shared barrier storage.
    token: ValueId,

    /// Index of the full global source in the kernel call's reference parameter list.
    source_parameter: usize,

    /// Canonical scratch root receiving the tensor transfer.
    destination: ValueId,
}

impl TmaCopyPlan {
    /// Returns the token that owns the transaction barrier.
    pub(super) fn token(&self) -> ValueId {
        self.token
    }

    /// Returns the parameter whose global address initializes the descriptor.
    pub(super) fn source_parameter(&self) -> usize {
        self.source_parameter
    }

    /// Returns the scratch allocation that requires 128-byte alignment.
    pub(super) fn destination(&self) -> ValueId {
        self.destination
    }
}

/// How one thread moves a complete shared tile to global memory through the asynchronous proxy.
///
/// [`plan_bulk_stores`] and [`plan_bulk_reduction`] select the instructions during planning, and the plan keys each
/// instance by its instruction. [`Lowering::bulk_store`] consumes it. An instruction without an entry uses ordinary
/// stores or atomic additions from every computation thread, as does one whose input is not in shared memory.
#[derive(Copy, Clone)]
pub(super) enum BulkStore {
    /// Copy the specified number of consecutive bytes.
    Copy(usize),

    /// Add the tile to a window of the destination tensor map.
    Add(Reduction),
}

/// One materialized source, destination window and transfer in a bulk store group.
type StoreTransfer<'a, 'c, 't> = (&'a Buffer<'c, 't>, &'a Reference<'c, 't>, BulkStore);

/// An additive transfer to a global parameter through one tensor map, which every issue of the reduction reuses.
///
/// Three schedules build this type. [`plan_bulk_reduction`] adds a tile already in shared memory, which
/// [`Lowering::bulk_store`] emits. [`plan_reduction`] and [`plan_split_product_reduction`] stream a product out of
/// tensor memory in slabs, which [`Lowering::reduce_product`] and [`Lowering::reduce_split_product`] emit.
#[derive(Copy, Clone)]
pub(super) struct Reduction {
    /// Destination index in the kernel call's reference parameter list.
    parameter: usize,

    /// Physical layout of one transfer in shared memory.
    window: TmaWindow,
}

impl Reduction {
    /// Rows and columns of the slab that one transfer adds. Each of the 128 computation threads stages the 64 columns
    /// of its own row.
    const SLAB: [usize; 2] = [128, 64];

    /// Size in bytes of a staged [`Self::SLAB`] of `F32` values (i.e., 32 KiB).
    const SLOT_BYTES: usize = Self::SLAB[0] * Self::SLAB[1] * size_of::<f32>();

    /// Shared bytes for [`Lowering::reduce_product`]. Two slots let one store overlap the staging of the next slab of a
    /// tensor memory product.
    pub(super) const SHARED_BYTES: usize = 2 * Self::SLOT_BYTES;

    /// Shared bytes for one pair of slabs in [`Lowering::reduce_split_product`]. Each pair of warps stages 8 KiB.
    pub(super) const SPLIT_PRODUCT_SHARED_BYTES: usize = 2 * REDUCTION_SLAB[0] * REDUCTION_SLAB[1] * size_of::<f32>();

    /// Returns the shared bytes for one bulk group. Pairing two reduction steps stages all four slabs together.
    pub(super) const fn split_product_shared_bytes(paired: bool) -> usize {
        if paired { 2 * Self::SPLIT_PRODUCT_SHARED_BYTES } else { Self::SPLIT_PRODUCT_SHARED_BYTES }
    }

    /// Returns the destination parameter and layout for host descriptor initialization.
    pub(super) fn descriptor(self) -> (usize, TmaWindow) {
        (self.parameter, self.window)
    }
}

/// The lowered form of the token of one explicit copy, which tells [`Lowering::wait`] what to wait for.
///
/// [`Lowering::issue_copy`] creates the token. It exists only during emission. [`Lowering::transfer`] creates one for
/// its own wait. The tiles of a copy pipeline have no tokens, because [`Lowering::wait_pipeline`] derives their
/// completion from the iteration.
#[derive(Copy, Clone)]
pub(super) enum CopyToken<'c, 't> {
    /// Canonical copy result that identifies an entry in the queue of pending copy groups. The entry is absent if an
    /// earlier wait already completed the copy, or if the copy was entirely scalar and never had a group. Such a token
    /// needs only the block barrier that publishes the data.
    Group(ValueId),

    /// An ordinary group whose entire destination is private to this block. The first wait publishes all such groups
    /// in the block. Every consumer follows the final wait.
    Partitioned,

    /// Transaction barrier of one TMA copy or native transfer. `barrier` points to its shared storage, and `owner`
    /// identifies it in the synchronization record. This is the token of the copy or the result of the transfer.
    Tma { barrier: KernelValue<'c, 't>, owner: ValueId },
}

/// Which threads issue a transfer when the ordinary block assignment does not apply.
pub(super) enum CopyRole {
    /// Copy the same half that this block will read when it writes a partitioned pointwise expression.
    Partitioned,

    /// Prefetch a matrix input using the last `n` threads, with wider transfers on aligned rows.
    Matrix(u32),

    /// Multicast a contiguous scale matrix from thread zero of the first block of a pair.
    Scales,

    /// Distribute an explicit copy over a contiguous range of threads chosen by the kernel author.
    Threads(Range<u32>),
}

/// How a block maps global sectors into its shared destination.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CopyLayout {
    /// Copy each sector to the same relative position in the destination.
    Linear,

    /// Each block in a pair copies its half of the source in order, starting at the beginning of its own destination.
    Partitioned,

    /// Copy eight adjacent 16-bit values at a time. Sectors of the same column group occupy consecutive rows, so each
    /// eight-row cell is a native matrix input.
    Cells,
}

impl Plan {
    /// Returns the threads assigned to an explicit copy, in block order. All threads take part in a wait, so its
    /// assignment has no effect.
    pub(super) fn transfer_threads(&self, id: InstructionId) -> Option<Range<u32>> {
        let warps = self.choices.rows().get(&id)?.warps();
        Some(32 * warps.start..32 * warps.end)
    }
}

/// Emission of copies and stores.
///
/// Explicit copies use [`copy_source`](Self::copy_source), [`issue_copy`](Self::issue_copy) and [`wait`](Self::wait).
/// A copy pipeline calls [`begin_pipeline`](Self::begin_pipeline) once, then [`issue_pipeline`](Self::issue_pipeline),
/// [`wait_pipeline`](Self::wait_pipeline) and [`pipeline_inputs`](Self::pipeline_inputs) in every iteration and
/// [`end_pipeline`](Self::end_pipeline) after the loop. Stores to global memory use [`bulk_store`](Self::bulk_store),
/// [`store_product`](Self::store_product), [`reduce_product`](Self::reduce_product) or
/// [`reduce_split_product`](Self::reduce_split_product).
impl<'c, 't> Lowering<'c, 't> {
    /// Returns the view of `source` that a copy reads, resolved relative to the actual program origin. The static
    /// transform of the view is always a slice, which [`issue_copy`](Self::issue_copy) requires for its synchronization
    /// record.
    ///
    /// `bindings` holds the runtime coordinates of the source tile. Both entry and loop copies use the same signed
    /// index normalization and clamping as ordinary reference reads.
    pub(super) fn copy_source(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        transforms: &[ArrayReferenceTransform],
        bindings: &[Lowered<'c, 't>],
    ) -> Result<Reference<'c, 't>, Error> {
        if !bindings.is_empty() {
            let mut view = self.apply_transforms(block, source, transforms, bindings)?;

            // Every candidate tile is aligned and the source is immutable. Use coordinate zero on each dynamic axis for
            // synchronization checks. The actual transfer uses the runtime offset and strides above.
            let mut representative = transforms.to_vec();
            for transform in &mut representative {
                if let ArrayReferenceTransform::Index { index, .. } = transform
                    && *index == ArrayReferenceTransformIndex::Dynamic
                {
                    *index = ArrayReferenceTransformIndex::Static(0);
                }
            }

            let axes = source_axes(source.buffer.r#type.data_type(), &source.shape, &representative)?;
            view.static_transform = Some(ArrayReferenceTransform::Slice { axes });
            return Ok(view);
        }

        let axes = source_axes(source.buffer.r#type.data_type(), &source.shape, transforms)?;
        let mut view = if is_whole_slice(&axes, &source.shape) {
            source.clone()
        } else {
            let starts = axes.iter().map(|axis| self.index(block, axis.start())).collect::<Result<Vec<_>, _>>()?;
            let shape = axes.iter().map(|axis| axis.size()).collect::<Vec<_>>();
            self.window(block, source, &starts, &shape)?
        };

        view.static_transform = Some(ArrayReferenceTransform::Slice { axes });

        Ok(view)
    }

    /// Issues one copy from global to shared memory and returns the token to wait for. If the plan holds a TMA
    /// descriptor for `token`, the first selected thread issues a single tensor transfer. Otherwise, the copy becomes
    /// one `cp.async` group distributed over the selected threads of the block. Every thread commits and waits for the
    /// same groups, including threads that issue matrix instructions instead of copying.
    ///
    /// If the queue has reached [`Plan::copy_depth`], the function waits for the oldest group first. That wait
    /// does not publish the completed copy, so its token still needs its own [`wait`](Self::wait). A copy without
    /// a vector transfer adds no group to the queue. Registering the destination makes later reads subject to
    /// [`record_copy_reads`](Self::record_copy_reads).
    ///
    /// # Parameters
    ///
    ///   - `source`: Global view from [`copy_source`](Self::copy_source).
    ///   - `destination`: Static shared selection with the same element type as the source. A partitioned transfer
    ///     writes half the source rows. Other transfers write all rows.
    ///   - `token`: Canonical value that identifies the copy in the queue of groups or among the TMA descriptors.
    ///   - `role`: Threads assigned to the copy. [`None`] uses the block's copy warp if it has one, or every thread
    ///     otherwise. A matrix prefetch of `F16` or `BF16` rows with a stride divisible by eight moves 16 bytes at a
    ///     time. A copy of complete, aligned 32-bit rows can transfer four elements per thread.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] if the memory spaces, element types or element counts do not match, or if either
    /// view has no static selection.
    pub(super) fn issue_copy(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Reference<'c, 't>,
        token: ValueId,
        role: Option<CopyRole>,
    ) -> Result<CopyToken<'c, 't>, Error> {
        if !matches!(source.buffer.storage, Storage::Global(_))
            || !matches!(destination.buffer.storage, Storage::Shared(_))
        {
            return Err(copy_error("native async copies require a global source and a shared destination"));
        }

        let partitioned = matches!(role, Some(CopyRole::Partitioned));
        let count = element_count(&destination.shape);
        let data_type = source.buffer.r#type.data_type();
        let source_count = element_count(&source.shape);
        if data_type != destination.buffer.r#type.data_type()
            || source_count != if partitioned { 2 * count } else { count }
        {
            return Err(copy_error("native async copies require matching element counts and types"));
        }

        let Some(ArrayReferenceTransform::Slice { axes: from }) = source.static_transform.as_ref() else {
            return Err(copy_error("native async copies require a verified source selection"));
        };

        let Some(ArrayReferenceTransform::Slice { axes: to }) = destination.static_transform.as_ref() else {
            return Err(copy_error("native async copies require a static scratch destination"));
        };

        self.copy_destinations.insert(destination.buffer.owner);

        let matrix = matches!(role, Some(CopyRole::Matrix(_)));
        let threads = match role {
            Some(CopyRole::Scales) => {
                self.initialize_copies(block, &[(token, self.storage[&token].memref())])?;
                return self.tma_copy(block, source, destination, token, None, 0);
            }
            Some(CopyRole::Threads(threads)) => threads,
            Some(CopyRole::Matrix(count)) => self.copy_threads(count),
            Some(CopyRole::Partitioned) | None => self.copy_threads(self.synchronization[0].participants().get()),
        };

        let thread = threads.start;
        let descriptor = self.tma_descriptors.get(&(token, TmaWindow::Whole)).copied();

        if partitioned && (descriptor.is_some() || self.pair_rank.is_none() || !count.is_multiple_of(4)) {
            return Err(copy_error("a partitioned copy requires two ordinary transfers of complete rows"));
        }

        if descriptor.is_some() {
            return self.tma_copy(block, source, destination, token, descriptor, thread);
        }

        // XLA and scratch buffers start on 16-byte boundaries. Matrix tiles have widths divisible by eight.
        // For 32-bit elements, require a complete physical row so that dynamic leading indices also preserve
        // alignment. Keep scalar transfers if the threads can already copy the tile in one round.
        let width = match data_type {
            DataType::F16 | DataType::BF16 if matrix && shape(&source.buffer.r#type)?[1].is_multiple_of(8) => 8,
            DataType::F16 | DataType::BF16 => 2,
            DataType::F32 | DataType::I32 | DataType::U32
                if count > threads.len()
                    && from.last().is_some_and(|row| row.start() == 0 && row.size().is_multiple_of(4))
                    && shape(&source.buffer.r#type)?.last().copied() == from.last().map(|axis| axis.size())
                    && to.last().is_some_and(|axis| axis.size().is_multiple_of(4)) =>
            {
                4
            }
            _ => 1,
        };

        if partitioned && (width != 4 || !count.is_multiple_of(4 * threads.len())) {
            return Err(copy_error("each rank must copy whole rounds of aligned 16-byte vectors"));
        }

        let transfers = count / width;
        if transfers != 0 && self.copy_groups.len() == self.copy_depth {
            self.wait_groups(block, self.copy_depth - 1)?;
        }

        let layout = if partitioned { CopyLayout::Partitioned } else { CopyLayout::Linear };
        self.copy_vectors(block, source, destination, width, threads, layout)?;

        if !count.is_multiple_of(width) {
            // Do not round the physical read up to another pair. The same publication barrier that follows the wait
            // makes this disjoint scalar write visible to all consumers.
            for (owner, transform, mode) in [
                (source.buffer.owner, copy_element(count - 1, from, 1), ReferenceAccessMode::Read),
                (destination.buffer.owner, copy_element(count - 1, to, 1), ReferenceAccessMode::Write),
            ] {
                let event = SynchronizationEvent::Access { value: owner, transform, mode };
                self.record_synchronization(None, thread, event)?;
            }

            self.with_participants(block, Participants::Thread(thread), |lowering, body| {
                let index = lowering.index(body, count - 1)?;
                let (source_offset, _) = lowering.address(body, source, index)?;
                let (destination_offset, _) = lowering.address(body, destination, index)?;
                let value = lowering.load(body, &source.buffer, source_offset)?;
                lowering.store(body, &destination.buffer, destination_offset, value)
            })?;
        }

        if transfers == 0 {
            // A purely scalar selection needs publication at its lexical wait, but no hardware group.
            return Ok(CopyToken::Group(token));
        }

        // Commit outside the strided loop, including on threads with no copies. PTX `commit_group` captures every
        // preceding uncommitted transfer in the issuing thread.
        self.commit_copy_group(block, token)?;
        Ok(if partitioned { CopyToken::Partitioned } else { CopyToken::Group(token) })
    }

    /// Issue one matrix of an immutable pair. Both matrices of a product share one copy group.
    pub(super) fn stage_cell_input(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Reference<'c, 't>,
        producers: u32,
    ) -> Result<(), Error> {
        if !matches!(source.buffer.storage, Storage::Global(_))
            || !matches!(destination.buffer.storage, Storage::Shared(_))
            || source.shape != destination.shape
            || source.shape.len() != 2
            || !shape(&source.buffer.r#type)?[1].is_multiple_of(8)
            || !source.shape[1].is_multiple_of(8)
            || source.buffer.r#type.data_type() != destination.buffer.r#type.data_type()
        {
            return Err(copy_error("expected complete aligned matrix cells"));
        }

        if self.copy_groups.len() == self.copy_depth {
            self.wait_groups(block, self.copy_depth - 1)?;
        }

        self.copy_destinations.insert(destination.buffer.owner);
        self.copy_vectors(block, source, destination, 8, self.copy_threads(producers), CopyLayout::Cells)
    }

    /// Commit all pending sectors on every thread, even threads outside the producer set.
    pub(super) fn commit_copy_group(&mut self, block: &mut DetachedBlock<'c, 't>, token: ValueId) -> Result<(), Error> {
        self.record_uniform_synchronization(SynchronizationEvent::CommitGroup)?;
        let group = append(block, nvgpu::device_async_create_group(&[], self.location)?)?;
        self.copy_groups.push((token, group));
        Ok(())
    }

    /// Issues the aligned part of a transfer without committing it. The caller chooses which transfers to commit as a
    /// group and copies any remaining element that does not fill a transfer.
    ///
    /// Transfer `i` moves `width` consecutive elements and belongs to thread `threads.start + i % threads.len()`.
    /// The other threads skip the loop. Both references must have a static slice selection. For a partitioned
    /// copy, rank one reads the second half of the source and both blocks start at local element zero.
    fn copy_vectors(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Reference<'c, 't>,
        width: usize,
        threads: Range<u32>,
        layout: CopyLayout,
    ) -> Result<(), Error> {
        let partitioned = layout == CopyLayout::Partitioned;

        let Some(ArrayReferenceTransform::Slice { axes: from }) = source.static_transform.as_ref() else {
            unreachable!()
        };

        let Some(ArrayReferenceTransform::Slice { axes: to }) = destination.static_transform.as_ref() else {
            unreachable!()
        };

        self.record_access(&source.buffer, ReferenceAccessMode::Read);
        let count = element_count(&destination.shape);
        let transfers = count / width;
        let participants = self.synchronization[0].participants().get();
        let producers = threads.len();
        let start = threads.start;
        for thread in threads.clone() {
            for index in ((thread - start) as usize..transfers).step_by(producers) {
                let target = if layout == CopyLayout::Cells {
                    let sectors = source.shape[1] / width;
                    (index % sectors) * source.shape[0] + index / sectors
                } else {
                    index
                };

                let issue = |start| SynchronizationEvent::AsyncCopy {
                    source: (source.buffer.owner, copy_element(start + index * width, from, width)),
                    destination: (destination.buffer.owner, copy_element(target * width, to, width)),
                };

                if partitioned {
                    self.record_synchronization(Some(0), thread, issue(0))?;
                    self.record_synchronization(Some(1), thread, issue(count))?;
                } else {
                    self.record_synchronization(None, thread, issue(0))?;
                }
            }
        }

        if transfers != 0 {
            let (first, stride) = if threads.end < participants {
                // For threads preceding the role the subtraction wraps, putting them outside the unsigned bound.
                let start = self.index(block, start as usize)?;
                let stride = self.index(block, producers)?;
                let local = append(block, arith::subi(self.thread, start, self.location)?)?;
                let active = append(
                    block,
                    arith::cmpi(local, stride, IntegerComparisonPredicate::UnsignedLessThan, self.location)?,
                )?;
                let upper = self.index(block, transfers)?;
                (append(block, arith::select(active, local, upper, self.location)?)?, stride)
            } else if start == 0 {
                (self.thread, self.threads)
            } else {
                let start = self.index(block, start as usize)?;
                let active = append(
                    block,
                    arith::cmpi(
                        self.thread,
                        start,
                        IntegerComparisonPredicate::UnsignedGreaterThanOrEqual,
                        self.location,
                    )?,
                )?;
                let local = append(block, arith::subi(self.thread, start, self.location)?)?;
                let upper = self.index(block, transfers)?;
                let first = append(block, arith::select(active, local, upper, self.location)?)?;
                (first, self.index(block, producers)?)
            };

            let start = if partitioned {
                let half = self.index(block, count)?;
                Some(append(block, arith::muli(self.pair_rank.unwrap(), half, self.location)?)?)
            } else {
                None
            };

            self.strided(block, first, transfers, stride, |lowering, body, index| {
                let index = if width == 1 {
                    index
                } else {
                    let width = lowering.index(body, width)?;
                    append(body, arith::muli(index, width, lowering.location)?)?
                };

                let source_index = if let Some(start) = start {
                    append(body, arith::addi(start, index, lowering.location)?)?
                } else {
                    index
                };

                let (source_offset, _) = lowering.address(body, source, source_index)?;
                let target = if layout == CopyLayout::Cells {
                    let columns = lowering.index(body, source.shape[1])?;
                    let rows = lowering.index(body, source.shape[0])?;
                    let width = lowering.index(body, width)?;
                    let row = append(body, arith::divui(index, columns, lowering.location)?)?;
                    let column = append(body, arith::remui(index, columns, lowering.location)?)?;
                    let start = append(body, arith::muli(column, rows, lowering.location)?)?;
                    let offset = append(body, arith::muli(row, width, lowering.location)?)?;
                    append(body, arith::addi(start, offset, lowering.location)?)?
                } else {
                    index
                };

                let (destination_offset, _) = lowering.address(body, destination, target)?;
                body.append_operation(nvgpu::device_async_copy(
                    destination.buffer.memref(),
                    &[destination_offset],
                    source.buffer.memref(),
                    &[source_offset],
                    width as i64,
                    None,
                    false,
                    lowering.location,
                )?)?;

                Ok(())
            })?;
        }

        Ok(())
    }

    /// Returns the index of the thread that owns all transaction barriers of a copy pipeline and issues its bulk
    /// copies. This is the first thread of the copy warp in a specialized block and thread zero otherwise. If the
    /// kernel has an [elected thread](Warp::elected), the one in the same warp issues the copies instead. The recorded
    /// events still name the first thread, because the election decides at run time.
    pub(super) fn copy_issuer(&self) -> u32 {
        if let Some(threads) = self.warp_layout.as_ref().and_then(|layout| layout.threads(WarpRole::Copy)) {
            return threads.start as u32;
        }
        if self.specialized || self.explicit_copy_warp { self.synchronization[0].participants().get() - 32 } else { 0 }
    }

    /// Selects the trailing producers of an ordinary copy. A dedicated copy warp owns the whole transfer.
    fn copy_threads(&self, count: u32) -> Range<u32> {
        let end = self.synchronization[0].participants().get();
        let count = if self.specialized || self.explicit_copy_warp { 32 } else { count };
        end - count..end
    }

    /// Returns the buffer of transaction barriers and the bytes per iteration if the loop uses bulk copies. [`None`]
    /// selects ordinary copy groups, either because planning reserved no barriers or because [`Pipeline::bulk_bytes`]
    /// rejects the transfer size. The answer depends only on the plan, so it selects the same transfer mechanism
    /// throughout a loop, including its warmup and final drain.
    pub(super) fn bulk_transfer(&self, pipeline: &Pipeline) -> Option<(KernelValue<'c, 't>, usize)> {
        Some((self.pipeline_barriers?, pipeline.bulk_bytes(self.synchronization[0].participants().get())?))
    }

    /// Returns the address of one element in a contiguous global parameter or shared barrier array.
    ///
    /// # Parameters
    ///
    ///   - `buffer`: Flat buffer that contains the element.
    ///   - `index`: Position of the element, in elements from the start of the buffer.
    ///   - `bytes`: Size of one element in bytes.
    ///   - `space`: Address space of the pointer (i.e., 1 for global memory and 3 for shared memory).
    pub(super) fn element_pointer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        buffer: KernelValue<'c, 't>,
        index: KernelValue<'c, 't>,
        bytes: usize,
        space: u32,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let base = append(block, memref::extract_aligned_pointer_as_index(buffer, self.location)?)?;
        let width = self.index(block, bytes)?;
        let offset = append(block, arith::muli(index, width, self.location)?)?;
        let address = append(block, arith::addi(base, offset, self.location)?)?;
        let address =
            append(block, arith::index_castui(address, self.mlir_context.signless_integer_type(64), self.location)?)?;
        append(block, llvm::inttoptr(address, self.mlir_context.llvm_pointer_type(space)?, self.location)?)
    }

    /// Initializes one transaction barrier per stage of the ring before the first bulk copy. The copy issuer writes the
    /// barriers and a block barrier publishes them. A loop that uses copy groups emits nothing.
    pub(super) fn begin_pipeline(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
    ) -> Result<(), Error> {
        let Some((barriers, _)) = self.bulk_transfer(pipeline) else { return Ok(()) };
        self.with_participants(block, Participants::CopyIssuer, |lowering, body| {
            let one = lowering.integer(body, 32, 1)?;
            for stage in 0..pipeline.stages() {
                let barrier = pipeline.barrier(stage);
                lowering.record_synchronization(
                    None,
                    lowering.copy_issuer(),
                    SynchronizationEvent::InitializeBarrier { barrier, arrival_count: 1 },
                )?;
                let index = lowering.index(body, pipeline.barrier_offset() + stage)?;
                let pointer = lowering.element_pointer(body, barriers, index, 8, 3)?;
                body.append_operation(nvvm::mbarrier_init(&[pointer, one], &[], &[], false, lowering.location)?)?;
            }
            body.append_operation(nvvm::fence_mbarrier_init(&[], &[], &[], false, lowering.location)?)?;
            Ok(())
        })?;
        self.pipeline_join(block, pipeline)
    }

    /// Lets the copies of a pipeline overwrite its slots. Every thread first orders its own shared memory accesses
    /// before those of the asynchronous proxy.
    ///
    /// The threads of a block then meet. If [two blocks share tiles](Pipeline::shares_tiles), both blocks meet as well,
    /// because each of them writes to the other one's slots and signals its transaction barriers. That requires that
    /// the other block has initialized these barriers and finished reading the slots.
    fn pipeline_join(&mut self, block: &mut DetachedBlock<'c, 't>, pipeline: &Pipeline) -> Result<(), Error> {
        self.fence_async_shared(block)?;
        self.barrier(block)?;
        if pipeline.shares_tiles() {
            self.whole_cluster_barrier(block, self.cluster_order)?;
        }
        Ok(())
    }

    /// Records the first refill of a slot by bulk copies after the loop body, so that the replay covers it.
    ///
    /// The recorded iteration reads slot zero and fills the last slot for the first time. The next refill of slot zero
    /// repeats exactly the events of that issue, including any joins, which `issue` selects from the record. The replay
    /// therefore fails if the loop body does not retire the readers of the slot and the threads that wait on its
    /// transaction barrier, or if [`Self::issue_pipeline`] does not wait for the readers of both blocks.
    ///
    /// Each block has its own range in `issues`, because only the first one records an earlier multicast copy.
    fn record_refill(&mut self, pipeline: &Pipeline, issues: &[Range<usize>]) -> Result<(), Error> {
        self.record_copy_reads()?;
        for (synchronization, issue) in self.synchronization.iter_mut().zip(issues) {
            synchronization.repeat(issue.clone(), |event| match event {
                SynchronizationEvent::ArriveExpectTransaction { barrier, .. } => *barrier = pipeline.barrier(0),
                SynchronizationEvent::TmaCopy { barrier, destination, .. }
                | SynchronizationEvent::MulticastCopy { barrier, destination, .. } => {
                    *barrier = pipeline.barrier(0);
                    let load = pipeline.loads().iter().find(|load| load.output() == destination.0).unwrap();
                    let rows = load.tile().dimension(0).value().unwrap();
                    let ArrayReferenceTransform::Slice { axes } = &mut destination.1 else { unreachable!() };
                    axes[0] = ArraySliceAxis::new(axes[0].start() % rows, axes[0].size(), 1);
                }
                _ => {}
            })?;
        }
        Ok(())
    }

    /// Issues the copies of every tile for the iteration `index + distance`, if that iteration is below `upper`.
    ///
    /// The caller issues distances `0` to `stages - 2` before the loop and distance `stages - 1` at the start of every
    /// iteration, before [`wait_pipeline`](Self::wait_pipeline) completes the current tile. One guard covers the
    /// address computation and transfers of a future iteration together. With copy groups, every thread commits a group
    /// even when the guard is false. These empty groups keep the wait depth constant. A bulk transaction only starts
    /// for an iteration that will actually consume its tile.
    ///
    /// The guard of bulk copies also selects the [issuer](Self::copy_issuer). With an [elected thread](Warp::elected),
    /// its whole warp enters the branch, and a second branch inside it selects that thread:
    ///
    /// ```text
    /// if future < upper && warp == issuing warp {
    ///     Fence before a refill
    ///     if elected {
    ///         Expect the bytes at the transaction barrier and start the copies
    ///     }
    /// }
    /// ```
    ///
    /// # Parameters
    ///
    ///   - `carries`: Loop state that holds the global sources and any captured tile indices.
    ///   - `index`: Induction value of the current iteration, or the first value during the warmup.
    ///   - `upper`: Exclusive end of the induction range after applying any runtime limit.
    ///   - `distance`: Number of iterations between the current iteration and the one that consumes the tiles.
    pub(super) fn issue_pipeline(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        carries: &[Lowered<'c, 't>],
        index: KernelValue<'c, 't>,
        upper: KernelValue<'c, 't>,
        distance: usize,
    ) -> Result<(), Error> {
        // Only the steady-state issue can reuse a slot. Two blocks that write to each other's slots must meet first.
        let refills = distance + 1 == pipeline.stages() && pipeline.refills_slots();
        if refills && pipeline.joins_before_refill() {
            self.pipeline_join(block, pipeline)?;
        }

        let distance_value = self.index(block, distance)?;
        let future = append(block, arith::addi(index, distance_value, self.location)?)?;
        let mut active =
            append(block, arith::cmpi(future, upper, IntegerComparisonPredicate::UnsignedLessThan, self.location)?)?;

        let mut branch = self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]);
        let transfer = self.bulk_transfer(pipeline);
        let elected = if transfer.is_some() {
            let (index, issuer, elected) = match self.warp {
                Some(Warp { index, elected: Some(elected) }) => (index, self.copy_issuer() / 32, Some(elected)),
                _ => (self.thread, self.copy_issuer(), None),
            };

            let issuer = self.index(block, issuer as usize)?;
            let issues = append(block, arith::cmpi(index, issuer, IntegerComparisonPredicate::Equal, self.location)?)?;
            active = append(block, arith::andi(active, issues, self.location)?)?;

            // The preceding block barrier retires the readers of a single block. Order their shared loads before the
            // asynchronous overwrite. Only the issuing thread needs this fence, but the loop was slower on compute
            // capability 10.0 if the other threads of its warp skipped it.
            if refills && !pipeline.joins_before_refill() {
                self.fence_async_shared(&mut branch)?;
            }

            elected
        } else {
            None
        };

        let mut copies = elected.map(|_| self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]));
        let issue = copies.as_mut().unwrap_or(&mut branch);
        let barrier = if let Some((barriers, bytes)) = transfer {
            let barrier = pipeline.barrier(distance);
            self.record_synchronization(
                None,
                self.copy_issuer(),
                SynchronizationEvent::ArriveExpectTransaction { barrier, bytes },
            )?;
            Some(self.pipeline_barrier(issue, pipeline, barriers, future)?)
        } else {
            None
        };

        let rows = self.pipeline_rows(issue, pipeline, |position| &carries[position], future)?;
        let mut addresses = Vec::new();
        for load in pipeline.loads() {
            let parent = self.current_instruction.replace(load.instruction());
            let source = carries[load.source()].reference();
            let dimensions = shape(load.tile())?;
            let tile = self.pipeline_slot(issue, pipeline, load, future)?;
            let mut destination = self.reference(issue, tile)?;

            // The source is immutable, so tile zero represents every verified address. Simulate one full ring with the
            // current tile at slot zero. Subsequent iterations rotate the same disjoint ranges.
            let transform = destination.static_transform.clone();
            let Some(ArrayReferenceTransform::Slice { axes }) = &mut destination.static_transform else {
                unreachable!()
            };
            axes[0] = ArraySliceAxis::new(distance * dimensions[0], dimensions[0], 1);

            let address =
                append(issue, memref::extract_aligned_pointer_as_index(destination.buffer.memref(), self.location)?)?;
            let word = self.mlir_context.signless_integer_type(32);
            let address = append(issue, arith::index_castui(address, word, self.location)?)?;
            if barrier.is_some() {
                let barrier = pipeline.barrier(distance);
                let source = (source.buffer.owner, transform.unwrap());
                let destination = (destination.buffer.owner, destination.static_transform.unwrap());
                if load.shared() {
                    for rank in 0..2 {
                        let [source, destination] = [&source, &destination].map(|(owner, transform)| {
                            let ArrayReferenceTransform::Slice { axes } = transform else { unreachable!() };
                            let mut axes = axes.clone();
                            let rows = axes[0].size() / 2;
                            axes[0] = ArraySliceAxis::new(axes[0].start() + rank * rows, rows, 1);
                            (*owner, ArrayReferenceTransform::Slice { axes })
                        });
                        let event = SynchronizationEvent::MulticastCopy { barrier, source, destination };
                        self.record_synchronization(Some(rank), self.copy_issuer(), event)?;
                    }
                } else {
                    let event = SynchronizationEvent::TmaCopy { barrier, source, destination };
                    self.record_synchronization(None, self.copy_issuer(), event)?;
                }

                addresses.push(address);
            } else {
                let starts = self.pipeline_starts(issue, load, |position| &carries[position], future, &rows)?;
                let valid = self.prepare_pipeline_load(issue, load, source, &starts, address, false)?;
                let mut guarded =
                    valid.map(|_| self.mlir_context.block::<TypeRef<'c, 't>, UnknownLocationRef<'c, 't>>(&[]));
                let body = guarded.as_mut().unwrap_or(issue);
                let mut source = self.window(body, source, &starts, &dimensions)?;
                source.static_transform = transform;
                let threads = self.copy_threads(self.synchronization[0].participants().get());
                self.copy_vectors(body, &source, &destination, load.width(), threads, CopyLayout::Linear)?;
                if let (Some(valid), Some(mut body)) = (valid, guarded) {
                    body.append_operation(scf::r#yield(&[], self.location)?)?;
                    issue.append_operation(scf::r#if(valid, &[], body.try_into()?, None, self.location)?)?;
                }
            }

            self.current_instruction = parent;
        }

        if let Some(barrier) = barrier {
            let carry = |position: usize| &carries[position];
            self.issue_bulk_copies(issue, pipeline, carry, future, &rows, &addresses, barrier)?;
        }

        if let (Some(elected), Some(mut copies)) = (elected, copies) {
            copies.append_operation(scf::r#yield(&[], self.location)?)?;
            branch.append_operation(scf::r#if(elected, &[], copies.try_into()?, None, self.location)?)?;
        }

        branch.append_operation(scf::r#yield(&[], self.location)?)?;
        block.append_operation(scf::r#if(active, &[], branch.try_into()?, None, self.location)?)?;

        if barrier.is_none() {
            self.record_uniform_synchronization(SynchronizationEvent::CommitGroup)?;
            block.append_operation(nvvm::cp_async_commit_group(&[], &[], &[], false, self.location)?)?;
        }

        Ok(())
    }

    /// Waits for the tiles of the current iteration and makes them visible to every thread of the block.
    ///
    /// With copy groups, a block barrier publishes the tiles. With bulk copies, every thread waits on the transaction
    /// barrier itself and needs no block barrier. The barriers in the loop body retire these waits before the copy
    /// issuer reuses the transaction barrier.
    ///
    /// Each completed transaction flips the phase of its barrier, so the expected phase is the parity of the number of
    /// earlier uses of the slot. One phase covers a full rotation of the ring, including when the loop starts at a
    /// non-zero index, because the rotation counts iterations relative to the start of the range.
    ///
    /// # Parameters
    ///
    ///   - `block`: Body of the loop.
    ///   - `pipeline`: Pipeline of the loop.
    ///   - `start`: Induction value of the first iteration.
    ///   - `index`: Induction value of the current iteration.
    pub(super) fn wait_pipeline(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        start: KernelValue<'c, 't>,
        index: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let Some((barriers, _)) = self.bulk_transfer(pipeline) else {
            return self.wait_pipeline_groups(block, pipeline.stages() - 1);
        };

        let event = SynchronizationEvent::WaitBarrier { barrier: pipeline.barrier(0), generation: 0 };
        self.record_uniform_synchronization(event)?;
        let barrier = self.pipeline_barrier(block, pipeline, barriers, index)?;
        let relative = append(block, arith::subi(index, start, self.location)?)?;
        let (relative, stages) = self.ring_index(block, pipeline, relative)?;
        let rotation = append(block, arith::divui(relative, stages, self.location)?)?;
        let one = self.integer(block, pipeline.index_width(), 1)?;
        let mut phase = append(block, arith::andi(rotation, one, self.location)?)?;
        if pipeline.index_width() != 32 {
            let word = self.mlir_context.signless_integer_type(32);
            phase = append(block, arith::trunci(phase, word, self.location)?)?;
        }

        if pipeline.shares_tiles() {
            // The other block's half completes this phase from another block. Acquire it at cluster scope.
            self.wait_cluster_barrier(block, barrier, phase)
        } else {
            self.await_transfer(block, barrier, phase)
        }
    }

    /// Waits until at most `remaining` groups are pending in the copy queue of each thread, then publishes the
    /// completed tiles with a block barrier. The function also updates the count of groups that belong to the loop,
    /// which later block barriers report to the synchronization replay.
    pub(super) fn wait_pipeline_groups(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        remaining: usize,
    ) -> Result<(), Error> {
        let depth = self.mlir_context.integer_attribute(self.mlir_context.signless_integer_type(32), remaining as i64);
        self.record_uniform_synchronization(SynchronizationEvent::WaitGroup { remaining })?;
        block.append_operation(nvvm::cp_async_wait_group(&[], &[], &[("n", depth.as_ref())], false, self.location)?)?;
        self.pipeline_groups = remaining;
        self.barrier(block)
    }

    /// Ends a pipeline after its loop. With copy groups, this drains the remaining groups. With bulk copies, the
    /// iteration that consumed a tile has already waited for its transfer, so this only invalidates the transaction
    /// barriers. In both cases, a barrier then releases the storage of the pipeline.
    ///
    /// # Parameters
    ///
    ///   - `block`: Block that contains the loop.
    ///   - `pipeline`: Pipeline of the loop.
    ///   - `issues`: Records of [`Self::issue_pipeline`] in the loop body, one range per block.
    pub(super) fn end_pipeline(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        issues: &[Range<usize>],
    ) -> Result<(), Error> {
        let Some((barriers, _)) = self.bulk_transfer(pipeline) else { return self.wait_pipeline_groups(block, 0) };
        if pipeline.refills_slots() {
            self.record_refill(pipeline, issues)?;
        }

        // The replay includes one full ring but only the first consumer. Complete the other simulated slots here,
        // including the refill of the first one that [`Self::record_refill`] adds. On the device each iteration waits
        // for its own transfers.
        for stage in usize::from(!pipeline.refills_slots())..pipeline.stages() {
            let generation = u64::from(stage == 0);
            let event = SynchronizationEvent::WaitBarrier { barrier: pipeline.barrier(stage), generation };
            self.record_synchronization(None, self.copy_issuer(), event)?;
        }

        // The issuer retires its own block's barriers. The barrier below lets later operations reuse the storage.
        self.block_barrier(block)?;
        self.with_participants(block, Participants::CopyIssuer, |lowering, body| {
            for stage in 0..pipeline.stages() {
                let barrier = pipeline.barrier(stage);
                lowering.record_synchronization(
                    None,
                    lowering.copy_issuer(),
                    SynchronizationEvent::InvalidateBarrier { barrier },
                )?;
                let index = lowering.index(body, pipeline.barrier_offset() + stage)?;
                let pointer = lowering.element_pointer(body, barriers, index, 8, 3)?;
                body.append_operation(nvvm::mbarrier_inval(&[pointer], &[], &[], false, lowering.location)?)?;
            }

            Ok(())
        })?;

        self.barrier(block)
    }

    /// Returns `index`, which must lie within the range of the loop, and the number of slots of the ring as integers of
    /// [`Pipeline::index_width`] bits. Their remainder is the slot of the iteration.
    fn ring_index(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        index: KernelValue<'c, 't>,
    ) -> Result<(KernelValue<'c, 't>, KernelValue<'c, 't>), Error> {
        let width = pipeline.index_width();
        let word = self.mlir_context.signless_integer_type(width);
        let index = append(block, arith::index_castui(index, word, self.location)?)?;
        Ok((index, self.integer(block, width, pipeline.stages() as u64)?))
    }

    /// Returns the pointer to the transaction barrier for iteration `index`. The function rotates within this loop's
    /// ring of `stages` barriers before skipping the slots still owned by enclosing loops.
    fn pipeline_barrier(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        barriers: KernelValue<'c, 't>,
        index: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let (index, stages) = self.ring_index(block, pipeline, index)?;
        let slot = append(block, arith::remui(index, stages, self.location)?)?;
        let mut slot = append(block, arith::index_castui(slot, self.mlir_context.index_type(), self.location)?)?;
        if pipeline.barrier_offset() != 0 {
            let offset = self.index(block, pipeline.barrier_offset())?;
            slot = append(block, arith::addi(slot, offset, self.location)?)?;
        }
        self.element_pointer(block, barriers, slot, 8, 3)
    }

    /// Returns a typed view of the tile for iteration `index` in the shared byte buffer reserved for this load.
    /// The buffer is a ring with one slot per stage of the pipeline, and the iteration uses slot `index % stages`.
    fn pipeline_slot(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        load: &PipelineLoad,
        index: KernelValue<'c, 't>,
    ) -> Result<Buffer<'c, 't>, Error> {
        let owner = load.output();
        let ring = self.storage[&owner].memref();
        let (index, stages) = self.ring_index(block, pipeline, index)?;
        let slot = append(block, arith::remui(index, stages, self.location)?)?;
        let bytes = self.integer(block, pipeline.index_width(), load.bytes() as u64)?;
        let offset = append(block, arith::muli(slot, bytes, self.location)?)?;
        let offset = append(block, arith::index_castui(offset, self.mlir_context.index_type(), self.location)?)?;
        let (tile, _) = memref_type(self.mlir_context, load.tile(), true)?;
        let view = append(block, memref::view(ring, offset, &[], tile, self.location)?)?;
        Ok(Buffer { owner, storage: Storage::Shared(view), r#type: load.tile().clone() })
    }

    /// Binds the output of each prefetched load to its tile for iteration `index`, which every thread must already have
    /// waited for. The binding replaces the full ring in `storage`, so all future copies must have taken their
    /// addresses from the rings first. Each planned body has a single caller, so no other region needs those bindings.
    pub(super) fn pipeline_inputs(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        pipeline: &Pipeline,
        index: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        for load in pipeline.loads() {
            let tile = self.pipeline_slot(block, pipeline, load, index)?;

            self.copy_destinations.insert(tile.owner);
            self.storage.insert(tile.owner, tile);
        }
        Ok(())
    }

    /// Orders the calling threads' accesses to their own block's shared memory before the asynchronous proxy reads or
    /// overwrites it. The fence does not synchronize threads, so a barrier must follow if another thread issues the
    /// asynchronous operation.
    pub(super) fn fence_async_shared(&self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        self.fence_async_shared_space(block, SharedSpace::Cta)
    }

    /// Emits the fence of [`fence_async_shared`](Self::fence_async_shared) for accesses through either view of shared
    /// memory. `space` selects the view of the local block or that of the cluster.
    pub(super) fn fence_async_shared_space(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        space: SharedSpace,
    ) -> Result<(), Error> {
        block.append_operation(nvvm::fence_proxy(
            &[],
            &[],
            &[
                ("kind", self.mlir_context.nvvm_proxy_kind_attribute(ProxyKind::AsyncShared)?.as_ref()),
                ("space", self.mlir_context.nvvm_shared_space_attribute(space)?.as_ref()),
            ],
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Initializes a transaction barrier with an arrival count of one for the next issue. The first thread performs the
    /// initialization and a block barrier publishes it. Every thread fences its own shared memory accesses before that
    /// block barrier, including threads that will not issue the TMA or tensor memory instruction. This proxy ordering
    /// is an emission obligation outside the simulator. The caller records the initialization event when the barrier is
    /// part of the synchronization record.
    pub(super) fn initialize_barrier(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        self.set_transaction_barriers(block, &[barrier])?;
        self.barrier(block)
    }

    /// Initializes the barriers and fences the shared accesses. The caller must join all participants before issue.
    pub(super) fn set_transaction_barriers(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        barriers: &[KernelValue<'c, 't>],
    ) -> Result<(), Error> {
        self.with_participants(block, Participants::FirstThread, |lowering, body| {
            let one = lowering.integer(body, 32, 1)?;
            for &barrier in barriers {
                body.append_operation(nvvm::mbarrier_init(&[barrier, one], &[], &[], false, lowering.location)?)?;
            }

            body.append_operation(nvvm::fence_mbarrier_init(&[], &[], &[], false, lowering.location)?)?;
            Ok(())
        })?;
        self.fence_async_shared(block)
    }

    /// Initializes the transaction barriers of several copies. Each entry of `barriers` contains the value that
    /// identifies a copy and the shared memory of its barrier. All participants join once afterward, so that every
    /// barrier is ready in both blocks before the first copy starts.
    pub(super) fn initialize_copies(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        barriers: &[(ValueId, KernelValue<'c, 't>)],
    ) -> Result<(), Error> {
        let mut pointers = Vec::new();
        for &(owner, barrier) in barriers {
            let event = SynchronizationEvent::InitializeBarrier { barrier: owner, arrival_count: 1 };
            self.record_first_thread(event)?;
            pointers.push(self.shared_pointer(block, barrier)?);
        }

        self.set_transaction_barriers(block, &pointers)?;
        self.barrier(block)
    }

    /// Completes the copy of `token` and publishes it to the block. The wait covers one TMA transaction, or the
    /// smallest prefix of the group queue that contains an ordinary copy. Newer groups stay pending in a single block.
    /// In a cluster, the block barrier drains them as well.
    ///
    /// Every thread waits for a TMA transaction itself, which makes the tile visible to that thread without a block
    /// barrier. The caller [retires](Self::retire_copies) the transaction barrier before reuse or cluster exit.
    ///
    /// The block barrier publishes the result even if a wait for a later group or a capacity drain already completed
    /// the copy, because those waits only cover the transfers of each waiting thread. Consecutive waits in a pair
    /// can share one publication because the first one drains every group.
    pub(super) fn wait(&mut self, block: &mut DetachedBlock<'c, 't>, token: CopyToken<'c, 't>) -> Result<(), Error> {
        let token = match token {
            CopyToken::Group(token) => token,
            CopyToken::Partitioned => {
                // A capacity wait runs before a new issue, so it never leaves the queue empty at a lexical wait.
                // Only an earlier publication can already have drained every group.
                if !self.copy_groups.is_empty() {
                    self.block_barrier(block)?;
                }
                return Ok(());
            }
            CopyToken::Tma { barrier, owner } => {
                let event = SynchronizationEvent::WaitBarrier { barrier: owner, generation: 0 };
                self.record_uniform_synchronization(event)?;
                let phase = self.integer(block, 32, 0)?;
                self.await_completion(block, barrier, phase)?;
                self.completed_copies.push((barrier, owner));
                return Ok(());
            }
        };

        if self.pair_rank.is_some() {
            if self.copy_groups.is_empty() && self.ends_with_barrier(block)? {
                return Ok(());
            }
        } else if let Some(position) = self.copy_groups.iter().position(|(owner, _)| *owner == token) {
            self.wait_groups(block, self.copy_groups.len() - position - 1)?;
        }

        self.barrier(block)
    }

    /// Waits in every thread for the oldest explicit copy groups, leaving only the newest `remaining` groups pending,
    /// and removes the completed groups from the queue. More than `remaining` groups must be pending. The function does
    /// not emit a block barrier, so the caller must still publish the completed copies.
    pub(super) fn wait_groups(&mut self, block: &mut DetachedBlock<'c, 't>, remaining: usize) -> Result<(), Error> {
        let completed = self.copy_groups.len() - remaining;
        let token = self.copy_groups[completed - 1].1;
        self.record_uniform_synchronization(SynchronizationEvent::WaitGroup { remaining })?;
        block.append_operation(nvgpu::device_async_wait(token, Some(remaining as i32), self.location)?)?;
        self.copy_groups.drain(..completed);
        Ok(())
    }

    /// Arrives at the transaction barrier and charges it with `bytes`, the combined byte count of all transfers bound
    /// to this phase. The phase completes once every expected arrival has happened and that many bytes have been
    /// transferred. The caller restricts this function to the issuing thread and calls it before the transfers.
    pub(super) fn expect_transfer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
        bytes: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let segments = self.mlir_context.dense_i32_array_attribute(&[1, 1, 0, 0])?;
        block.append_operation(nvvm::mbarrier_arrive_expect_tx(
            &[barrier, bytes],
            &[],
            &[("operandSegmentSizes", segments.as_ref())],
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Issues a `cp.async.bulk` copy of `bytes` consecutive bytes from global memory into the current slot. The caller
    /// runs this on the issuing thread, guards the source address and includes the exact transfer size in the slot's
    /// transaction count through [`expect_transfer`](Self::expect_transfer).
    pub(super) fn bulk_copy(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: KernelValue<'c, 't>,
        barrier: KernelValue<'c, 't>,
        bytes: usize,
        multicast: bool,
    ) -> Result<(), Error> {
        self.record_access(&source.buffer, ReferenceAccessMode::Read);
        let bytes = self.integer(block, 32, bytes as u64)?;
        let element_bytes = source.buffer.r#type.data_type().bit_width() / 8;
        let source = self.element_pointer(block, source.buffer.memref(), source.offset, element_bytes, 1)?;
        let mut operands = vec![destination, source, barrier, bytes];
        if multicast {
            operands[0] = append(
                block,
                llvm::addrspacecast(destination, self.mlir_context.llvm_pointer_type(7)?, self.location)?,
            )?;
            operands.push(self.pair_mask(block, 0b11)?);
        }
        let segments = self.mlir_context.dense_i32_array_attribute(&[1, 1, 1, 1, i32::from(multicast), 0])?;
        block.append_operation(nvvm::cp_async_bulk_shared_cluster_global(
            &operands,
            &[],
            &[("operandSegmentSizes", segments.as_ref())],
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Pairs adjacent copies that thread zero can issue together. Transfers in one bulk group are unordered.
    /// [`plan_bulk_stores`] requires each destination to be a distinct write-only parameter used just once.
    /// The only transforms it accepts preserve the starting address and cover the entire window.
    ///
    /// Both sources must already be in shared memory. Keep the ordinary instruction path for schedules that
    /// redirect stores, partition the output or signal a dependent launch between writes.
    pub(super) fn bulk_store_pair<'a, Extension: KernelExtension>(
        &self,
        plan: &Plan,
        first: InstructionId,
        instructions: &[Instruction<KernelOperation<Extension>>],
        values: &'a [Option<Lowered<'c, 't>>],
    ) -> Option<[StoreTransfer<'a, 'c, 't>; 2]> {
        if plan.bulk_stores.len() < 2
            || !matches!(plan.entry, EntrySchedule::Ordinary)
            || self.first_channel.is_some()
            || plan.matrix.placement.scaled_sum().is_some()
            || plan.choices.launch_store().is_some()
        {
            return None;
        }

        let transfer = |id: InstructionId| {
            let &BulkStore::Copy(bytes) = plan.bulk_stores.get(&id)? else { return None };
            let inputs = instructions[id.index()].inputs();
            let Lowered::Array(source) = values[inputs[1].index()].as_ref()? else { return None };
            let destination = values[inputs[0].index()].as_ref()?.reference();
            matches!(source.storage, Storage::Shared(_)).then_some((source, destination, BulkStore::Copy(bytes)))
        };
        Some([transfer(first)?, transfer(InstructionId::new(first.region(), first.index() + 1))?])
    }

    /// Writes one tile, a pair of independent tiles or one reduction from the first thread. Every thread first fences
    /// its shared writes and joins a block barrier, which publishes the sources to the asynchronous proxy. A full wait
    /// completes all global writes before the final barrier lets any thread reuse storage or start another iteration.
    pub(super) fn bulk_store(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        transfers: &[StoreTransfer<'_, 'c, 't>],
    ) -> Result<(), Error> {
        self.fence_async_shared(block)?;
        self.barrier(block)?;

        // Attribute each read of an explicit copy to the instruction that consumes it.
        let first = self.current_instruction.unwrap();
        for (index, &(source, _, _)) in transfers.iter().enumerate() {
            self.current_instruction = Some(InstructionId::new(first.region(), first.index() + index));
            self.record_access(source, ReferenceAccessMode::Read);
        }
        self.current_instruction = Some(first);

        self.with_participants(block, Participants::FirstThread, |lowering, body| {
            for &(source, destination, store) in transfers {
                let input = lowering.shared_pointer(body, source.memref())?;
                lowering.record_access(&destination.buffer, ReferenceAccessMode::Write);
                match store {
                    BulkStore::Copy(bytes) => {
                        let width = ArrayAddressing::element_byte_width_for_data_type(source.r#type.data_type());
                        let output = lowering.element_pointer(
                            body,
                            destination.buffer.memref(),
                            destination.offset,
                            width,
                            1,
                        )?;
                        let size = lowering.integer(body, 32, bytes as u64)?;
                        let segments = lowering.mlir_context.dense_i32_array_attribute(&[1, 1, 1, 0, 0])?;
                        body.append_operation(nvvm::cp_async_bulk_global_shared_cta(
                            &[output, input, size],
                            &[],
                            &[("operandSegmentSizes", segments.as_ref())],
                            false,
                            lowering.location,
                        )?)?;
                    }
                    BulkStore::Add(reduction) => {
                        lowering.reduce_tile(body, reduction, destination, None, &[(input, 0)])?
                    }
                }
            }

            body.append_operation(nvvm::cp_async_bulk_commit_group(&[], &[], &[], false, lowering.location)?)?;
            lowering.wait_stores(body, 0, false)
        })?;

        self.barrier(block)
    }

    /// Issues one additive transfer per slab without committing or waiting. The caller runs this on the issuing thread
    /// and commits the bulk group.
    ///
    /// A [`TmaWindow::Whole`] transfer starts at coordinate zero on every axis. Matrix windows start at a row and a
    /// column group, ordered from the fastest to the slowest axis of the tensor map. A matrix window that is not
    /// completely inside the destination issues nothing.
    ///
    /// # Parameters
    ///
    ///   - `destination`: Global window that receives the sum. Its origin supplies the first row and column.
    ///   - `row_offset`: Rows to add to the origin when a block owns only part of the window.
    ///   - `slabs`: Shared source pointer and first column, relative to the window, of each transfer.
    fn reduce_tile(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        reduction: Reduction,
        destination: &Reference<'c, 't>,
        row_offset: Option<KernelValue<'c, 't>>,
        slabs: &[(KernelValue<'c, 't>, usize)],
    ) -> Result<(), Error> {
        self.record_access(&destination.buffer, ReferenceAccessMode::Write);
        let zero = self.integer(block, 32, 0)?;
        let descriptor = self.tma_descriptors[&(destination.buffer.owner, reduction.window)];
        let emit =
            |block: &mut DetachedBlock<'c, 't>, source, coordinates: &[KernelValue<'c, 't>]| -> Result<(), Error> {
                // The pinned deserializer loses NVVM's reduction kind. Use the intrinsic with no cache hint,
                // reduction code zero (add) and the cache flag cleared.
                let intrinsic = format!("llvm.nvvm.cp.async.bulk.tensor.reduce.tile.{}d", coordinates.len());
                let mut operands = Vec::with_capacity(5 + coordinates.len());
                operands.extend([source, descriptor]);
                operands.extend_from_slice(coordinates);
                operands.extend([self.integer(block, 64, 0)?, zero, self.integer(block, 1, 0)?]);
                block.append_operation(llvm::call_intrinsic(
                    &operands,
                    &[],
                    None,
                    self.mlir_context.string_attribute(intrinsic.as_str()).as_ref(),
                    None,
                    None,
                    None,
                    None,
                    None,
                    self.location,
                )?)?;
                Ok(())
            };

        let width = match reduction.window {
            TmaWindow::Whole => return emit(block, slabs[0].0, &[zero; 5][..destination.shape.len()]),
            TmaWindow::Rows([_, columns]) => columns.min(256),
            TmaWindow::Swizzled(_) | TmaWindow::Interleaved(_) => 32,
            TmaWindow::Gather(_) | TmaWindow::Image(_) | TmaWindow::Folded { .. } => {
                unreachable!("a load cannot reduce")
            }
            TmaWindow::PackedRows { .. } => unreachable!("a packed output cannot reduce"),
        };

        // A masked tile may have an offset that aliases the next row. Check both extents before decoding it.
        let complete = |block: &mut DetachedBlock<'c, 't>, axis: usize| -> Result<_, Error> {
            let extent = self.index(block, destination.shape[axis])?;
            let valid = destination.valid_extents[axis];
            append(block, arith::cmpi(valid, extent, IntegerComparisonPredicate::Equal, self.location)?)
        };

        let rows = complete(block, 0)?;
        let columns = complete(block, 1)?;
        let full = append(block, arith::andi(rows, columns, self.location)?)?;

        self.when(block, full, |body| {
            let [row, start] = self.matrix_origin(body, destination)?;
            let size = self.index(body, width)?;
            let group = append(body, arith::divui(start, size, self.location)?)?;
            let word = self.mlir_context.signless_integer_type(32);
            let row = append(body, arith::index_castui(row, word, self.location)?)?;
            let row = match row_offset {
                Some(offset) => append(body, arith::addi(row, offset, self.location)?)?,
                None => row,
            };

            let group = append(body, arith::index_castui(group, word, self.location)?)?;
            for &(source, column) in slabs {
                let group = self.add_offset(body, group, column / width)?;
                if matches!(reduction.window, TmaWindow::Rows(_)) {
                    emit(body, source, &[zero, group, row])?;
                } else {
                    emit(body, source, &[zero, row, group])?;
                }
            }

            Ok(())
        })
    }

    /// Waits for all but the newest `remaining` bulk groups of the issuing thread. If `reads_only` is `true`, the wait
    /// only covers the reads of the shared source, which permits shared memory reuse while the global updates are still
    /// in flight. Bulk groups are separate from the `cp.async` groups of the same thread.
    pub(super) fn wait_stores(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        remaining: usize,
        reads_only: bool,
    ) -> Result<(), Error> {
        let depth = self.mlir_context.integer_attribute(self.mlir_context.signless_integer_type(32), remaining as i64);
        let attributes = [("group", depth.as_ref()), ("read", self.mlir_context.unit_attribute().as_ref())];
        block.append_operation(nvvm::cp_async_bulk_wait_group(
            &[],
            &[],
            if reads_only { &attributes } else { &attributes[..1] },
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Adds a completed product in tensor memory to a global window by streaming it through two 32 KiB shared slots.
    ///
    /// Each slab has 128 rows and 64 columns. For every slab the threads load their rows, wait until at most one bulk
    /// group is pending, write the slot and join a block barrier. The first thread then issues the transfer and commits
    /// it as one group. Slab `s` uses slot `s % 2`, so that wait completes the group that last read the slot.
    ///
    /// ```text
    ///          slab 0             slab 1             slab 2             slab 3
    /// slot 0   stage ├─── group 0 ─────────────────┤ stage ├─── group 2 ─────────────────┤
    /// slot 1                      stage ├─── group 1 ─────────────────┤ stage ├── group 3 ─▶
    /// ```
    ///
    /// The calling block supplies one thread per row and a 1024-byte aligned base. The width must be a multiple of 128
    /// columns. The resulting even number of slabs per iteration lets the next iteration start at the first slot again
    /// without draining the last transfer. The caller drains it with [`wait_reductions`](Self::wait_reductions) after
    /// the loop.
    ///
    /// # Parameters
    ///
    ///   - `destination`: Global window with 128 rows that receives the sum.
    ///   - `tensor`: Tensor memory address of the first column of the product.
    ///   - `shared`: Shared byte address of the two slots, which occupy [`Reduction::SHARED_BYTES`].
    pub(super) fn reduce_product(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        reduction: Reduction,
        destination: &Reference<'c, 't>,
        tensor: KernelValue<'c, 't>,
        shared: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let [rows, columns] = Reduction::SLAB;
        debug_assert!(matches!(reduction.window, TmaWindow::Swizzled(Reduction::SLAB)));
        debug_assert_eq!(destination.shape[0], rows);
        debug_assert!(destination.shape[1].is_multiple_of(2 * columns));

        let offset = self.slab_offset(block)?;
        let row_base = self.tmem_lane(block, tensor)?;
        for (slab, column) in (0..destination.shape[1]).step_by(columns).enumerate() {
            let slot = self.add_offset(block, shared, slab % 2 * Reduction::SLOT_BYTES)?;
            let floats = self.tmem_load_vector(block, row_base, column, columns)?;
            let words = self.tmem_pack_vector(block, floats, DataType::F32, columns)?;
            self.wait_slots(block, Participants::FirstThread, 1, false)?;
            self.stage_slab(block, slot, offset, words, 0..columns)?;
            self.fence_async_shared(block)?;
            block.append_operation(gpu::barrier(None, self.location)?)?;
            self.with_participants(block, Participants::FirstThread, |lowering, body| {
                let source = lowering.shared_pointer_at(body, slot)?;
                lowering.reduce_tile(body, reduction, destination, None, &[(source, column)])?;

                // Even a masked transfer commits a group so that each slot advances in lockstep.
                body.append_operation(nvvm::cp_async_bulk_commit_group(&[], &[], &[], false, lowering.location)?)?;
                Ok(())
            })?;
        }

        Ok(())
    }

    /// Drains every transfer issued by [`reduce_product`](Self::reduce_product) before the block can release or reuse
    /// its shared storage. The global updates are complete when this function's block barrier finishes.
    pub(super) fn wait_reductions(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        self.wait_slots(block, Participants::FirstThread, 0, false)
    }

    /// Waits as in [`wait_stores`](Self::wait_stores) until at most `remaining` bulk groups are pending. Only the
    /// issuing thread owns the bulk groups, so a barrier publishes its wait to all threads that write the slots.
    fn wait_slots(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        issuer: Participants,
        remaining: usize,
        reads_only: bool,
    ) -> Result<(), Error> {
        self.with_participants(block, issuer, |lowering, body| lowering.wait_stores(body, remaining, reads_only))?;
        self.join_slots(block, issuer)
    }

    /// Joins the threads that share the slots of `issuer`. An ordinary transfer uses the whole block, or the store
    /// warps of a [product stream](Plan::stream). A delayed store uses the second group of four warps, which can
    /// progress independently of the first group.
    fn join_slots(&mut self, block: &mut DetachedBlock<'c, 't>, issuer: Participants) -> Result<(), Error> {
        match issuer {
            Participants::FirstThread => self.join_threads(block),
            Participants::Thread(128) => self.warp_barrier(block, 2, 128),
            Participants::Compute
            | Participants::TensorIssuer
            | Participants::CopyIssuer
            | Participants::ProductWarp
            | Participants::CopyWarp
            | Participants::Thread(_)
            | Participants::FirstWarp
            | Participants::Role(_)
            | Participants::Issuer(_)
            | Participants::PairLeader => unreachable!(),
        }
    }

    /// Writes a completed product in tensor memory to a global window by streaming it through up to two shared slots.
    ///
    /// [`tmem_load`](Self::tmem_load) can also write the window, but there each thread stores its own row in pieces of
    /// 16 bytes. Here the tensor map transfers one slab of 128 rows and one swizzle group of columns at a time, and the
    /// threads stage the next slab during the transfer. The slots alternate as in
    /// [`reduce_product`](Self::reduce_product), except that a slot is free again as soon as its transfer has read it.
    ///
    /// The calling block supplies one thread per row. When two blocks cooperate, the block's rank within its pair
    /// selects the 128 rows to store in the program's window. The global writes are complete when this function's
    /// last barrier finishes, so later stores can reuse the slots and replace the same elements.
    ///
    /// # Parameters
    ///
    ///   - `slab`: Tensor map box of one transfer, from [`MatrixCopy::slab`].
    ///   - `slots`: Shared buffer that starts at a multiple of [`pipeline::MATRIX_ALIGNMENT`]. It has room for two
    ///     slabs, or for one if the window has no second slab.
    ///   - `source`: Accumulator with `F32` elements.
    ///   - `destination`: Complete global window that receives the product.
    ///   - `operations`: Arithmetic to apply to each row before the conversion to the element type of the destination.
    pub(super) fn store_product(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        slab: MatrixCopy,
        slots: KernelValue<'c, 't>,
        source: &Tmem<'c, 't>,
        destination: &Reference<'c, 't>,
        operations: &[RowOperation<&Reference<'c, 't>>],
    ) -> Result<(), Error> {
        self.record_tmem_load(source)?;

        let (row, _, base) = self.tmem_row(block, destination, source)?;
        let operations = self.row_operations(block, row, operations, slab.shape()[1])?;
        self.store_slabs(block, slab, slots, base, destination, &operations, Participants::FirstThread)?;
        self.barrier(block)
    }

    /// Stores the previous product while the first four warps compute the next one. Only threads 128 through 255
    /// enter this path. The caller owns the handoff of the accumulator and reserves barrier 2 for these four warps.
    /// Both [tensor memory](Self::tmem_lane) and [shared memory](Self::slab_offset) count rows modulo 128.
    ///
    /// The parameters are those of [`Self::store_product`] without row arithmetic. The destination must be complete.
    pub(super) fn store_previous_product(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        slab: MatrixCopy,
        slots: KernelValue<'c, 't>,
        source: &Tmem<'c, 't>,
        destination: &Reference<'c, 't>,
    ) -> Result<(), Error> {
        let base = self.tmem_row_base(block, source)?;
        let issuer = Participants::Thread(128);
        self.store_slabs(block, slab, slots, base, destination, &[], issuer)
    }

    /// Stages consecutive slabs from the calling warp's tensor memory rows at `base`. Each slab is visible to
    /// `issuer` before it starts the transfer. On return, `issuer` has waited for every global write. The caller
    /// joins the participating threads before releasing the accumulator or reusing the slots.
    #[allow(clippy::too_many_arguments)]
    fn store_slabs(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        slab: MatrixCopy,
        slots: KernelValue<'c, 't>,
        base: KernelValue<'c, 't>,
        destination: &Reference<'c, 't>,
        operations: &[RowOperation<[KernelValue<'c, 't>; 2]>],
        issuer: Participants,
    ) -> Result<(), Error> {
        self.record_access(&destination.buffer, ReferenceAccessMode::Write);
        let columns = slab.shape()[1];
        let offset = self.slab_offset(block)?;
        let window = self.partition_matrix(block, destination, 0, slab)?;
        let slots = self.shared_address(block, slots)?;
        let slots = append(block, arith::trunci(slots, self.mlir_context.signless_integer_type(32), self.location)?)?;

        for (index, column) in (0..destination.shape[1]).step_by(columns).enumerate() {
            self.record_stream_load();
            let values = self.tmem_load_vector(block, base, column, columns)?;
            let values = self.transform_row(block, values, operations)?;
            let words = self.tmem_pack_vector(block, values, slab.data_type(), 32)?;

            let slot = self.add_offset(block, slots, index % 2 * slab.bytes())?;
            if index > 1 {
                self.wait_slots(block, issuer, 1, true)?;
            }

            self.stage_slab(block, slot, offset, words, 0..32)?;
            self.fence_async_shared(block)?;

            self.join_slots(block, issuer)?;
            self.with_participants(block, issuer, |lowering, body| {
                let [row, start] = lowering.matrix_origin(body, &window)?;
                let column = lowering.index(body, column)?;
                let start = append(body, arith::addi(start, column, lowering.location)?)?;
                let [first, row, group] = lowering.matrix_coordinates(body, slab, &[row, start])?;
                lowering.store_panel(body, slab, slot, [first, row, group])?;
                body.append_operation(nvvm::cp_async_bulk_commit_group(&[], &[], &[], false, lowering.location)?)?;

                Ok(())
            })?;
        }

        self.tmem_fence(block, Tcgen05FenceKind::Before)?;
        self.with_participants(block, issuer, |lowering, body| lowering.wait_stores(body, 0, false))
    }

    /// Issues one rank-three store from the shared byte address `slot`. The caller commits the group after issuing
    /// every panel that shares a completion. The coordinates run from the fastest to the slowest axis.
    pub(super) fn store_panel(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        panel: MatrixCopy,
        slot: KernelValue<'c, 't>,
        [x, y, z]: [KernelValue<'c, 't>; 3],
    ) -> Result<(), Error> {
        let descriptor = self.tma_descriptors.get(&(panel.input(), panel.window())).ok_or_else(|| Error::Invalid {
            message: "a matrix output requires a tensor map for each panel shape".to_owned(),
        })?;
        let source = self.shared_pointer_at(block, slot)?;
        let segments = self.mlir_context.dense_i32_array_attribute(&[1, 1, 3, 0, 0])?;
        block.append_operation(nvvm::cp_async_bulk_tensor_global_shared_cta(
            &[*descriptor, source, x, y, z],
            &[],
            &[("operandSegmentSizes", segments.as_ref())],
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Adds this block's 64 rows of a split product in tensor memory to a global window. The four reduction
    /// warps call this function in each block, and only they join its barriers.
    ///
    /// The function stages the two column halves of the product together. Tensor memory stores the second half below
    /// the first, so each pair of warps has 64 rows at the same tensor memory columns and consecutive shared rows form
    /// two independent slabs of 32 columns.
    ///
    /// ```text
    ///                        Tensor and Shared Memory   Columns of the Global Window
    /// First Pair of Warps    rows 0 to 63               `column` to `column + 31`
    /// Second Pair of Warps   rows 64 to 127             `column + half` to `column + half + 31`
    /// ```
    ///
    /// Both slabs go to the same global rows, which start at row zero in the first block and row 64 in the second.
    /// The issuer commits one or two pairs of slabs together and waits for their shared reads before the warps
    /// refill the slabs. When both pairs fit together, the join that releases the tensor columns also makes
    /// all four slabs available for the next transfer.
    /// The caller waits for the global writes with
    /// [`wait_split_product_reductions`](Self::wait_split_product_reductions) after the loop.
    ///
    /// # Parameters
    ///
    ///   - `destination`: Global window with 128 rows and 128 or 256 columns that receives the sum of both blocks.
    ///   - `tensor`: Tensor memory address of the first column of the product.
    ///   - `rank`: Rank of this block in its pair, as a 32-bit integer.
    ///   - `shared`: Shared byte address of the slabs sized by [`Reduction::split_product_shared_bytes`].
    ///   - `issuer`: Predicate that is true only in the thread that issues and waits for the transfers.
    ///   - `steps`: Verified tensor reads, release and paired slab transfers in issue order.
    ///   - `paired`: Whether to issue both reduction steps of each tensor read in one bulk group.
    ///   - `barriers`: Joins and completions that release the tensor columns and protect the shared slabs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn reduce_split_product(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        reduction: Reduction,
        destination: &Reference<'c, 't>,
        tensor: KernelValue<'c, 't>,
        rank: KernelValue<'c, 't>,
        shared: KernelValue<'c, 't>,
        issuer: KernelValue<'c, 't>,
        steps: &[SplitProductStep],
        paired: bool,
        barriers: &SplitProductBarriers<'_, 'c, 't>,
    ) -> Result<(), Error> {
        let [rows, columns] = REDUCTION_SLAB;

        debug_assert!(matches!(reduction.window, TmaWindow::Swizzled(REDUCTION_SLAB)));
        debug_assert!(matches!(destination.shape.as_slice(), [128, 128 | 256]));
        debug_assert!(!paired || destination.shape[1] == 128);

        let height = self.integer(block, 32, rows as u64)?;
        let row = append(block, arith::muli(rank, height, self.location)?)?;
        let offset = self.slab_offset(block)?;
        let row_base = self.tmem_lane(block, tensor)?;

        // Each thread loads two consecutive slabs at a time. Once the warps release the tensor columns, the next
        // product can reuse them while the reduction is still in flight.
        let half = destination.shape[1] / 2;
        let mut loaded = None;
        let mut staged = None;
        for &step in steps {
            match step {
                SplitProductStep::Read(start) => {
                    let floats = self.tmem_load_vector(block, row_base, start, 2 * columns)?;
                    let words = self.tmem_pack_vector(block, floats, DataType::F32, 2 * columns)?;
                    loaded = Some((start, words));
                }
                SplitProductStep::Release => {
                    self.tmem_fence(block, Tcgen05FenceKind::Before)?;
                    if paired {
                        self.wait_split_product_reductions(block, issuer, true, barriers)?;
                    } else {
                        self.join_split_product_reductions(block, barriers)?;
                    }
                    self.when(block, issuer, |body| self.signal_leader(body, barriers, Completion::Released))?;
                }
                SplitProductStep::Reduce(column) => {
                    let (start, words) = loaded.unwrap();
                    let offset_in_row = column - start;

                    // The schedule can reverse the two steps. Stage the first pair at the base of the allocation
                    // regardless of which columns it supplies, and keep the same order in the bulk group.
                    let slot = if staged.is_some() {
                        self.add_offset(block, shared, Reduction::SPLIT_PRODUCT_SHARED_BYTES)?
                    } else {
                        if !paired {
                            self.wait_split_product_reductions(block, issuer, true, barriers)?;
                        }
                        shared
                    };
                    self.stage_slab(block, slot, offset, words, offset_in_row..offset_in_row + columns)?;
                    let first = self.shared_pointer_at(block, slot)?;
                    let second = self.add_offset(block, slot, Reduction::SPLIT_PRODUCT_SHARED_BYTES / 2)?;
                    let second = self.shared_pointer_at(block, second)?;
                    let pair = [(first, column), (second, column + half)];
                    if paired && staged.is_none() {
                        staged = Some(pair);
                        continue;
                    }

                    let group;
                    let slabs = if let Some([first, second]) = staged.take() {
                        group = [first, second, pair[0], pair[1]];
                        group.as_slice()
                    } else {
                        pair.as_slice()
                    };
                    self.fence_async_shared(block)?;
                    self.join_split_product_reductions(block, barriers)?;
                    self.when(block, issuer, |body| {
                        self.reduce_tile(body, reduction, destination, Some(row), slabs)?;
                        body.append_operation(nvvm::cp_async_bulk_commit_group(&[], &[], &[], false, self.location)?)?;
                        Ok(())
                    })?;
                }
                _ => unreachable!(),
            }
        }

        Ok(())
    }

    /// Waits in the issuing thread for every pending transfer of a split-product reduction, then joins the four
    /// reduction warps. The caller sets `reads_only` to `true` to wait for the shared reads before reusing the slabs,
    /// and to `false` to wait for the global writes at loop exit.
    pub(super) fn wait_split_product_reductions(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        issuer: KernelValue<'c, 't>,
        reads_only: bool,
        barriers: &SplitProductBarriers<'_, 'c, 't>,
    ) -> Result<(), Error> {
        self.when(block, issuer, |body| self.wait_stores(body, 0, reads_only))?;
        self.join_split_product_reductions(block, barriers)
    }

    /// Returns the byte offset of the calling thread's row within a swizzle group of a slab that the block stages in
    /// shared memory for a tensor map transfer.
    ///
    /// Four warps stage 128 rows of 32 words with 32 bits each, so each row spans 128 bytes with eight sectors of 16
    /// bytes. The swizzle combines the sector index with the low three bits of the row number through an exclusive or.
    /// The offset is therefore `row * 128 ^ (row % 8) * 16`, where the row is the thread index modulo 128. The shared
    /// buffers of all reductions and stores that stage slabs start on a 1024-byte boundary.
    fn slab_offset(&self, block: &mut DetachedBlock<'c, 't>) -> Result<KernelValue<'c, 't>, Error> {
        self.slab_row_offset(block, self.thread)
    }

    /// Returns the swizzled byte offset of `row` modulo 128 within one slab.
    pub(super) fn slab_row_offset(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        row: KernelValue<'c, 't>,
    ) -> Result<KernelValue<'c, 't>, Error> {
        let row = append(block, arith::index_castui(row, self.mlir_context.signless_integer_type(32), self.location)?)?;
        let mask = self.integer(block, 32, 127)?;
        let row = append(block, arith::andi(row, mask, self.location)?)?;
        let stride = self.integer(block, 32, 128)?;
        let offset = append(block, arith::muli(row, stride, self.location)?)?;
        let mask = self.integer(block, 32, 7)?;
        let bits = append(block, arith::andi(row, mask, self.location)?)?;
        let sector = self.integer(block, 32, 16)?;
        let bits = append(block, arith::muli(bits, sector, self.location)?)?;
        append(block, arith::xori(offset, bits, self.location)?)
    }

    /// Writes the calling thread's row of a slab to shared memory in the swizzled order that the tensor map expects.
    /// Each aligned sector of 16 bytes holds four consecutive words, which are four 32-bit or eight 16-bit elements.
    /// The next group of 32 words begins 128 rows later (i.e., after 16 KiB).
    ///
    /// # Parameters
    ///
    ///   - `slot`: Shared byte address of the slab.
    ///   - `offset`: Swizzled byte offset of the row from [`slab_offset`](Self::slab_offset).
    ///   - `words`: Vector with the row's values as 32-bit words.
    ///   - `range`: Elements of `words` to store, in multiples of four. The first one goes to column zero of the slab.
    pub(super) fn stage_slab(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        slot: KernelValue<'c, 't>,
        offset: KernelValue<'c, 't>,
        words: KernelValue<'c, 't>,
        range: Range<usize>,
    ) -> Result<(), Error> {
        let result_type = self.tmem_words(4)?;
        for first in (0..range.len()).step_by(4) {
            let displacement = (first / 32) * 128 * 128 + (first % 32) * 4;
            let displacement = self.integer(block, 32, displacement as u64)?;
            let index = append(block, arith::xori(offset, displacement, self.location)?)?;
            let address = append(block, arith::addi(slot, index, self.location)?)?;
            let pointer = self.shared_pointer_at(block, address)?;
            let mask = [0, 1, 2, 3].map(|i| (range.start + first + i) as i64);
            let mask = self.mlir_context.dense_i64_array_attribute(&mask)?;
            let arguments = ShuffleArguments { first: words, second: words, result_type, mask };
            let values = append(block, vector::shuffle(arguments, self.location)?)?;
            block.append_operation(llvm::store(values, pointer, Some(16), false, self.location)?)?;
        }

        Ok(())
    }

    /// Blocks each calling thread until the given phase of the transaction barrier completes. `phase` is the parity of
    /// the number of phases completed before the one to wait for. The suspend hint bounds one try and the loop retries
    /// until completion. The wait makes the data visible only to the calling threads.
    pub(super) fn await_transfer(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        barrier: KernelValue<'c, 't>,
        phase: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let ticks = self.integer(block, 32, 10_000_000)?;
        block.append_operation(nvvm::mbarrier_try_wait_parity(
            &[barrier, phase, ticks],
            &[],
            &[],
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Transfers a full parameter through its descriptor, or a contiguous scale tile without one. Each block has its
    /// own transaction barrier in the storage of `owner` and expects the full transfer size. Only the first block of a
    /// pair issues the multicast, which writes the same bytes to both destinations and completes against both barriers.
    /// The caller must therefore initialize them with [`Self::initialize_copies`] first.
    fn tma_copy(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        source: &Reference<'c, 't>,
        destination: &Reference<'c, 't>,
        owner: ValueId,
        descriptor: Option<KernelValue<'c, 't>>,
        thread: u32,
    ) -> Result<CopyToken<'c, 't>, Error> {
        self.record_access(&source.buffer, ReferenceAccessMode::Read);
        let bytes = ArrayAddressing::new(destination.buffer.r#type.clone())?.storage_byte_len();
        let barrier = self.shared_pointer(block, self.storage[&owner].memref())?;
        let destination_pointer = self.shared_pointer(block, destination.buffer.memref())?;

        let arrival = SynchronizationEvent::ArriveExpectTransaction { barrier: owner, bytes };

        self.record_synchronization(None, thread, arrival)?;

        let source_tile = (source.buffer.owner, source.static_transform.clone().unwrap());
        let destination_tile = (destination.buffer.owner, destination.static_transform.clone().unwrap());
        if self.pair_rank.is_some() {
            let event = SynchronizationEvent::MulticastCopy {
                barrier: owner,
                source: source_tile,
                destination: destination_tile,
            };

            self.record_synchronization(Some(0), thread, event)?;
        } else {
            let event =
                SynchronizationEvent::TmaCopy { barrier: owner, source: source_tile, destination: destination_tile };
            self.record_synchronization(None, thread, event)?;
        }

        self.with_participants(block, Participants::Thread(thread), |lowering, body| {
            let expected = lowering.integer(body, 32, bytes as u64)?;
            lowering.expect_transfer(body, barrier, expected)?;

            let issue = |body: &mut DetachedBlock<'c, 't>| {
                if let Some(descriptor) = descriptor {
                    let zero = lowering.integer(body, 32, 0)?;
                    let coordinates = vec![zero; source.shape.len()];
                    let load = if lowering.pair_rank.is_some() { TmaLoad::Multicast } else { TmaLoad::Tile };
                    lowering.issue_tma(body, descriptor, &coordinates, destination_pointer, barrier, load)
                } else {
                    lowering.bulk_copy(body, source, destination_pointer, barrier, bytes, true)
                }
            };

            // Initialization includes a pair barrier. An early completion on the peer cannot finish its
            // phase until its local arrival also adds the expected byte count.
            if let Some(rank) = lowering.pair_rank {
                let zero = lowering.index(body, 0)?;
                let leader =
                    append(body, arith::cmpi(rank, zero, IntegerComparisonPredicate::Equal, lowering.location)?)?;
                lowering.when(body, leader, issue)
            } else {
                issue(body)
            }
        })?;

        Ok(CopyToken::Tma { barrier, owner })
    }

    /// Issues a matrix window against an existing transaction barrier, which the caller has already charged with the
    /// bytes. TMA coordinates start with the innermost dimension. Every window begins on the first element of a swizzle
    /// group.
    ///
    /// # Parameters
    ///
    ///   - `starts`: Physical row and column in the source matrix, in elements. For a folded matrix the column includes
    ///     both the first member and its channel offset.
    ///   - `destination`: Shared pointer that receives the window.
    ///   - `load`: [`TmaLoad::Matrix`] with the number of cooperating blocks for a tensor memory product,
    ///     [`TmaLoad::Tile`] for a WGMMA product or a strided tile, and [`TmaLoad::Multicast`] for one half of a tile
    ///     that both blocks of a cluster read.
    pub(super) fn copy_matrix(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        matrix: MatrixCopy,
        starts: &[KernelValue<'c, 't>],
        destination: KernelValue<'c, 't>,
        barrier: KernelValue<'c, 't>,
        load: TmaLoad,
    ) -> Result<(), Error> {
        let [first, row, group] = self.matrix_coordinates(block, matrix, starts)?;
        let coordinates = match matrix.window() {
            TmaWindow::Interleaved(_) => {
                // The two innermost dimensions are the columns of a group and eight rows. The window covers both in
                // full.
                let rows = self.integer(block, 32, 8)?;
                vec![first, first, group, append(block, arith::divui(row, rows, self.location)?)?]
            }
            TmaWindow::Rows(_) => vec![first, group, row],
            TmaWindow::Folded { channels, .. } => {
                self.folded_coordinates(block, [first, row, group], channels / matrix.group())?.to_vec()
            }
            TmaWindow::PackedRows { .. } => unreachable!("packed inputs use copy_packed_input"),
            _ => vec![first, row, group],
        };

        let descriptor = self.tma_descriptors[&(matrix.input(), matrix.window())];
        self.issue_tma(block, descriptor, &coordinates, destination, barrier, load)
    }

    /// The physical column in swizzle groups splits into a member and a panel within that member. The native
    /// instruction takes its coordinates fastest axis first.
    fn folded_coordinates(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        [first, row, group]: [KernelValue<'c, 't>; 3],
        groups_per_member: usize,
    ) -> Result<[KernelValue<'c, 't>; 4], Error> {
        let groups = self.integer(block, 32, groups_per_member as u64)?;
        let member = append(block, arith::divui(group, groups, self.location)?)?;
        let panel = append(block, arith::remui(group, groups, self.location)?)?;
        Ok([first, member, row, panel])
    }

    /// Transfers the panels of one group of 128 logical rows. Global coordinates select the channel, member and
    /// physical row in that order. Each 128-byte swizzled panel starts at a 16 KiB boundary relative to the group.
    /// The same mapping serves the input and output directions.
    pub(super) fn packed_panels(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        matrix: MatrixCopy,
        window: &Reference<'c, 't>,
        group: usize,
        access: ReferenceAccessMode,
        mut transfer: impl FnMut(&mut DetachedBlock<'c, 't>, usize, [KernelValue<'c, 't>; 3]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let TmaWindow::PackedRows { rows, members, channels } = matrix.window() else {
            return Err(Error::Invalid { message: "a packed transfer requires a packed row tensor map".into() });
        };

        let groups = matrix.packed_groups().unwrap();
        if group >= groups
            || window.buffer.owner != matrix.input()
            || window.shape != [groups * rows, members * channels]
            || window.buffer.r#type.data_type() != matrix.data_type()
        {
            return Err(Error::Invalid {
                message: "a packed transfer must select a complete group of its parameter window".into(),
            });
        }

        self.record_access(&window.buffer, access);

        let [row, column] = self.matrix_origin(block, window)?;
        let start = self.index(block, group * rows)?;
        let row = append(block, arith::addi(row, start, self.location)?)?;
        let width = self.index(block, channels)?;
        let member = append(block, arith::divui(column, width, self.location)?)?;
        let word = self.mlir_context.signless_integer_type(32);
        let row = append(block, arith::index_castui(row, word, self.location)?)?;
        let member = append(block, arith::index_castui(member, word, self.location)?)?;

        for (index, column) in (0..channels).step_by(matrix.group()).enumerate() {
            let channel = self.integer(block, 32, column as u64)?;
            transfer(block, index * matrix.bytes(), [channel, member, row])?;
        }

        Ok(())
    }

    /// Loads one complete group of a read-only packed matrix. The caller supplies the shared pointer to the start of
    /// this group and charges its full byte count to the barrier before the first panel.
    pub(super) fn copy_packed_input(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        matrix: MatrixCopy,
        window: &Reference<'c, 't>,
        group: usize,
        destination: KernelValue<'c, 't>,
        barrier: KernelValue<'c, 't>,
    ) -> Result<(), Error> {
        let descriptor = self
            .tma_descriptors
            .get(&(matrix.input(), matrix.window()))
            .ok_or_else(|| Error::Invalid { message: "a packed matrix input requires its tensor map".into() })?;
        let word = self.mlir_context.signless_integer_type(32);
        let base = append(block, llvm::ptrtoint(destination, word, self.location)?)?;
        let load = TmaLoad::Matrix(CtaGroupKind::Cta1);
        self.packed_panels(block, matrix, window, group, ReferenceAccessMode::Read, |block, offset, coordinates| {
            let address = self.add_offset(block, base, offset)?;
            let pointer = self.shared_pointer_at(block, address)?;
            self.issue_tma(block, *descriptor, &coordinates, pointer, barrier, load)
        })
    }

    /// Returns the column within a group, the row and the group of columns in which the window at `starts` begins. The
    /// first one is always zero.
    fn matrix_coordinates(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        matrix: MatrixCopy,
        starts: &[KernelValue<'c, 't>],
    ) -> Result<[KernelValue<'c, 't>; 3], Error> {
        let width = self.index(block, matrix.group())?;
        let group = append(block, arith::divui(starts[1], width, self.location)?)?;
        let word = self.mlir_context.signless_integer_type(32);
        Ok([
            self.integer(block, 32, 0)?,
            append(block, arith::index_castui(starts[0], word, self.location)?)?,
            append(block, arith::index_castui(group, word, self.location)?)?,
        ])
    }

    /// Transfers one tensor map window after its issuer has charged the expected bytes to the barrier.
    pub(super) fn issue_tma(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        descriptor: KernelValue<'c, 't>,
        coordinates: &[KernelValue<'c, 't>],
        destination: KernelValue<'c, 't>,
        barrier: KernelValue<'c, 't>,
        load: TmaLoad,
    ) -> Result<(), Error> {
        let destination =
            append(block, llvm::addrspacecast(destination, self.mlir_context.llvm_pointer_type(7)?, self.location)?)?;

        let mut operands = vec![destination, descriptor];
        operands.extend_from_slice(coordinates);
        operands.push(barrier);

        let offsets = if matches!(load, TmaLoad::Image) {
            let zero = self.integer(block, 16, 0)?;
            operands.extend(std::iter::repeat_n(zero, coordinates.len() - 2));
            coordinates.len() - 2
        } else {
            0
        };
        let multicast = matches!(load, TmaLoad::Multicast);
        if multicast {
            operands.push(self.pair_mask(block, 0b11)?);
        }
        let sizes = [1, 1, coordinates.len() as i32, 1, offsets as i32, i32::from(multicast), 0, 0];
        let segments = self.mlir_context.dense_i32_array_attribute(&sizes)?;

        let mut attributes = vec![("operandSegmentSizes", segments.as_ref())];
        match load {
            TmaLoad::Image | TmaLoad::Gather => {
                let mode = if matches!(load, TmaLoad::Image) { TmaLoadMode::Im2col } else { TmaLoadMode::TileGather4 };
                let mode = self.mlir_context.nvvm_tma_load_mode_attribute(mode)?;
                attributes.push(("mode", mode.as_ref()));
            }
            TmaLoad::Matrix(ctas) => {
                let group = self.mlir_context.nvvm_cta_group_kind_attribute(ctas)?;
                attributes.push(("group", group.as_ref()));
            }
            // Even an explicit `cta_group::1` requires tensor memory support and fails on Hopper and SM 12.x.
            TmaLoad::Tile | TmaLoad::Multicast => {}
        }

        block.append_operation(nvvm::cp_async_bulk_tensor_shared_cluster_global(
            &operands,
            &[],
            &attributes,
            false,
            self.location,
        )?)?;

        Ok(())
    }

    /// Invalidates the transaction barriers in [`Self::completed_copies`]. The caller must emit a block barrier
    /// directly before, because every thread waits on them. The first thread also initializes the barriers of the next
    /// grid step, so nothing else has to order both.
    pub(super) fn retire_copies(&mut self, block: &mut DetachedBlock<'c, 't>) -> Result<(), Error> {
        let copies = std::mem::take(&mut self.completed_copies);
        if copies.is_empty() {
            return Ok(());
        }

        for &(_, owner) in &copies {
            self.record_first_thread(SynchronizationEvent::InvalidateBarrier { barrier: owner })?;
        }

        self.with_participants(block, Participants::FirstThread, |lowering, body| {
            for (barrier, _) in copies {
                body.append_operation(nvvm::mbarrier_inval(&[barrier], &[], &[], false, lowering.location)?)?;
            }

            Ok(())
        })
    }

    /// Atomically combines `value` with one naturally aligned element of a global or shared buffer at device scope.
    ///
    ///   | Element Type  | Use                                             | Emitted Form                        |
    ///   | ------------- | ----------------------------------------------- | ----------------------------------- |
    ///   | `F32`         | Reduction                                       | Relaxed PTX atomic addition         |
    ///   | `F32`         | Update, with [`Self::native_f32_atomic_add`]    | PTX atomic addition                 |
    ///   | `F32`         | Update, without [`Self::native_f32_atomic_add`] | LLVM `atomicrmw fadd`               |
    ///   | `U32`         | Reduction or update                             | LLVM `atomicrmw add`                |
    ///   | 32/64-bit     | Integer extremum or bitwise update              | LLVM integer `atomicrmw`            |
    ///   | `F16`, `BF16` | Single element or scratch update                | [PTX add or CAS](Self::atomic_half) |
    ///
    /// With one atomic instruction per program, the per-element orders can be merged into a total order without
    /// inter-instruction fences. Only a reduction may flush subnormal inputs or results to zero.
    pub(super) fn atomic_update(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        buffer: &Buffer<'c, 't>,
        index: KernelValue<'c, 't>,
        value: KernelValue<'c, 't>,
        update: AtomicUpdate,
    ) -> Result<(), Error> {
        // LLVM dialect encodings for `AtomicBinOp`.
        const ADD: i64 = 1;
        const AND: i64 = 3;
        const OR: i64 = 5;
        const XOR: i64 = 6;
        const MAX: i64 = 7;
        const MIN: i64 = 8;
        const UMAX: i64 = 9;
        const UMIN: i64 = 10;
        const FADD: i64 = 11;

        // LLVM dialect encodings for `AtomicOrdering`.
        const MONOTONIC: i64 = 2;
        const SEQ_CST: i64 = 7;

        let context = self.mlir_context;
        let bytes = buffer.r#type.data_type().bit_width() / 8;
        self.record_access(buffer, ReferenceAccessMode::Write);
        let shared = matches!(buffer.storage, Storage::Shared(_));
        let pointer = self.element_pointer(block, buffer.memref(), index, bytes, if shared { 3 } else { 1 })?;
        let reduction = update == AtomicUpdate::ReduceSum;
        let (operation, ordering) = match (update, buffer.r#type.data_type()) {
            (AtomicUpdate::Elementwise(operation), DataType::BF16 | DataType::F16) => {
                return self.atomic_half(block, pointer, value, operation, buffer.r#type.data_type(), shared);
            }
            (AtomicUpdate::Elementwise(operation), data_type) => {
                let code = match operation {
                    AtomicOperation::Add => unreachable!(),
                    AtomicOperation::Min if data_type.is_signed() => MIN,
                    AtomicOperation::Min => UMIN,
                    AtomicOperation::Max if data_type.is_signed() => MAX,
                    AtomicOperation::Max => UMAX,
                    AtomicOperation::And => AND,
                    AtomicOperation::Or => OR,
                    AtomicOperation::Xor => XOR,
                };
                (code, SEQ_CST)
            }
            (_, DataType::F32) if reduction || self.native_f32_atomic_add => {
                let assembly = if reduction {
                    // LLVM can expand even a relaxed floating-point addition into a compare-and-swap loop to preserve
                    // subnormals. A reduction can use the native instruction on every target.
                    "atom.relaxed.gpu.global.add.f32 $0, [$1], $2;"
                } else if self.isolated_atomic {
                    "atom.relaxed.gpu.global.add.noftz.f32 $0, [$1], $2;"
                } else {
                    // PTX maps a sequentially consistent update to an SC fence followed by an acquire atomic.
                    // The memory clobber keeps surrounding accesses ordered across the pair in LLVM.
                    "fence.sc.gpu;\natom.acquire.gpu.global.add.noftz.f32 $0, [$1], $2;"
                };
                self.inline_assembly(block, assembly, "=f,l,f,~{memory}", &[pointer, value], value.r#type()?)?;
                return Ok(());
            }
            (_, DataType::F32) => (FADD, if self.isolated_atomic { MONOTONIC } else { SEQ_CST }),
            (_, DataType::U32) => (ADD, SEQ_CST),
            _ => unreachable!(),
        };

        let integer = context.signless_integer_type(64);
        block.append_operation(llvm::atomic_rmw(
            pointer,
            value,
            value.r#type()?,
            context.integer_attribute(integer, operation).as_ref(),
            context.integer_attribute(integer, ordering).as_ref(),
            Some(context.string_attribute("device").as_ref()),
            Some(context.integer_attribute(integer, bytes as i64).as_ref()),
            false,
            self.location,
        )?)?;
        Ok(())
    }

    /// Returns the fence before a half-precision atomic and the ordering of the atomic itself. As in
    /// [`Self::atomic_update`], only an isolated update can omit the fence and the acquire.
    fn half_ordering(&self) -> (&'static str, &'static str) {
        if self.isolated_atomic { ("", "relaxed") } else { ("fence.sc.gpu; ", "acquire") }
    }

    /// Updates a single half without accessing its neighbor. PTX provides scalar addition, but its half-precision
    /// atomic extrema require vectors in global memory. A 16-bit compare-and-swap also works in shared memory.
    fn atomic_half(
        &self,
        block: &mut DetachedBlock<'c, 't>,
        pointer: KernelValue<'c, 't>,
        value: KernelValue<'c, 't>,
        operation: AtomicOperation,
        data_type: DataType,
        shared: bool,
    ) -> Result<(), Error> {
        let context = self.mlir_context;
        let location = self.location;
        let half = context.signless_integer_type(16);
        let value = append(block, arith::bitcast(value, half, location)?)?;
        let element = if data_type == DataType::F16 { "f16" } else { "bf16" };
        let space = if shared { "shared" } else { "global" };
        let (fence, ordering) = self.half_ordering();
        if operation == AtomicOperation::Add {
            let assembly = format!("{fence}atom.{ordering}.gpu.{space}.add.noftz.{element} $0, [$1], $2;");
            self.inline_assembly(block, &assembly, "=h,l,h,~{memory}", &[pointer, value], half.as_ref())?;
            return Ok(());
        }

        // Guess that the destination already equals the update. On failure the atomic returns the exact bits to use in
        // the next attempt. Compare bits so that NaNs terminate and signed zeros remain distinct.
        let opcode = if operation == AtomicOperation::Min { "min" } else { "max" };
        let assembly = format!(
            "{{ .reg .b16 next; {opcode}.{element} next, $2, $3; \
             {fence}atom.{ordering}.gpu.{space}.cas.b16 $0, [$1], $2, next; }}"
        );
        let mut attempt = context.block(&[(half, location)]);
        let expected = attempt.argument(0)?.as_ref();
        let inputs = [pointer, expected, value];
        let observed = self.inline_assembly(&mut attempt, &assembly, "=h,l,h,h,~{memory}", &inputs, half.as_ref())?;
        let failed =
            append(&mut attempt, arith::cmpi(observed, expected, IntegerComparisonPredicate::NotEqual, location)?)?;
        attempt.append_operation(scf::condition(failed, &[observed], location)?)?;
        let mut retry = context.block(&[(half, location)]);
        let observed = retry.argument(0)?.as_ref();
        retry.append_operation(scf::r#yield(&[observed], location)?)?;
        block.append_operation(scf::r#while(
            &[value],
            &[half.as_ref()],
            attempt.try_into()?,
            retry.try_into()?,
            location,
        )?)?;

        Ok(())
    }

    /// Updates adjacent half-precision elements. Validation proves that each pair is complete, contiguous and aligned
    /// even when a program updates a submatrix.
    pub(super) fn atomic_pairs(
        &mut self,
        block: &mut DetachedBlock<'c, 't>,
        reference: &Reference<'c, 't>,
        input: &Buffer<'c, 't>,
        operation: AtomicOperation,
    ) -> Result<(), Error> {
        self.record_access(&reference.buffer, ReferenceAccessMode::Write);
        let opcode = match operation {
            AtomicOperation::Add => "add",
            AtomicOperation::Min => "min",
            AtomicOperation::Max => "max",
            _ => unreachable!(),
        };
        let element = match input.r#type.data_type() {
            DataType::F16 => "f16",
            DataType::BF16 => "bf16",
            _ => unreachable!(),
        };

        // Neither of the returned elements is used. Keep the second one in a register local to the assembly block.
        let (fence, ordering) = self.half_ordering();
        let assembly = format!(
            "{{ .reg .b16 old; {fence}atom.{ordering}.gpu.global.{opcode}.noftz.v2.{element} \
             {{$0, old}}, [$1], {{$2, $3}}; }}"
        );
        let location = self.location;
        let half = self.mlir_context.signless_integer_type(16);
        self.distributed(block, input.r#type.element_count()?.unwrap() / 2, |lowering, body, pair| {
            let index = append(body, arith::addi(pair, pair, location)?)?;
            let (offset, valid) = lowering.write_address(body, reference, index)?;
            lowering.when(body, valid, |body| {
                let pointer = lowering.element_pointer(body, reference.buffer.memref(), offset, 2, 1)?;
                let one = lowering.index(body, 1)?;
                let next = append(body, arith::addi(index, one, location)?)?;
                let first = lowering.load(body, input, index)?;
                let second = lowering.load(body, input, next)?;
                let first = append(body, arith::bitcast(first, half, location)?)?;
                let second = append(body, arith::bitcast(second, half, location)?)?;
                let inputs = [pointer, first, second];
                lowering.inline_assembly(body, &assembly, "=h,l,h,h,~{memory}", &inputs, half.as_ref())?;
                Ok(())
            })
        })?;

        self.barrier(block)
    }
}

/// Validates one explicit copy from a read-only parameter to a private scratch allocation. Planning calls this function
/// for every [`AsyncCopyOperation`], before [`plan_tma_copies`] and emission rely on its result.
///
/// The function proves that the source is a read-only parameter of the kernel and that the destination is a whole
/// scratch allocation created in the same region as the copy. Entry copies can select a static source window or index
/// leading axes at runtime. [`validate_copy_source`] checks the bounds and alignment for every possible selection. TMA
/// requires the whole source. Loop bodies follow the rules of [`validate_loop_copy`].
///
/// # Errors
///
/// Returns [`Error::Unsupported`] for the copy operation with the requirement that failed. The caller attaches the
/// instruction.
pub(super) fn validate_copy<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
    operation: &AsyncCopyOperation,
    target: &Target,
    options: &Options,
) -> Result<(), Error> {
    let definition = kernel.definition();
    let body = definition.body();
    let region = body.region(id.region())?;
    let inputs = region.instructions()[id.index()].inputs();
    let analysis = definition.references().analysis().analysis();

    // Aliases and forwarded outputs can have the same root. Only the original allocation in this region owns
    // the complete buffer and has an independent lifetime for the pending transfer.
    let scratch = matches!(
        analysis.root_of(ValueId::new(id.region(), inputs[1])),
        Some(ReferenceRoot::Allocation { instruction, output_index })
            if instruction.region() == id.region()
                && region.instructions()[instruction.index()].outputs()[output_index] == inputs[1]
                && matches!(region.instructions()[instruction.index()].operation(), KernelOperation::Scratch(_)),
    );

    if id.region() != body.entry_region_ref().id() {
        if !scratch || !operation.destination_transforms().is_empty() {
            return Err(copy_error("loop copies require a whole scratch allocation in the body"));
        }
        return validate_loop_copy(kernel, id, operation, options);
    }

    // Static indexing can remove singleton axes without changing the physical transfer. A TMA descriptor
    // retains the full rank of its source parameter.
    let whole = |input: AtomId, transforms: &[ArrayReferenceTransform]| {
        matches!(region.atoms()[input.index()].r#type().as_ref(), ArrayIrType::Reference(reference)
            if reference.referent().static_shape().is_some_and(|shape|
                is_whole_reference_transforms(transforms, shape.dimensions())))
    };
    if !whole(inputs[1], operation.destination_transforms())
        || options.tma() && !whole(inputs[0], operation.source_transforms())
    {
        return Err(copy_error("native async copies require whole scratch destinations and whole TMA sources"));
    }

    let call = definition.operation();
    let source = analysis.root_of(ValueId::new(id.region(), inputs[0]));
    let parameter = if scratch
        && let Some(ReferenceRoot::RegionInput { region: owner, input_index }) = source
        && owner == id.region()
        && region.input_ids()[input_index] == inputs[0]
        && let Some(parameter) = call.parameters().get(input_index)
        && parameter.access() == KernelParameterAccess::ReadOnly
    {
        parameter
    } else {
        return Err(copy_error("entry copies require a read-only global source and private scratch"));
    };

    if options.tma() {
        if !target.supports_bulk_copies() {
            return Err(copy_error("a TMA copy requires PTX 8.0 or later"));
        }
        validate_source_window(parameter, operation.source_transforms(), call.grid())?;
        Ok(())
    } else if inputs.len() > 2 {
        // Leading indices drop axes without changing the strides of the tile. Check the entire window they select from.
        // Even if the root is aligned, a slice can shift every row by one half-precision element.
        let transforms = operation.source_transforms();
        let prefix = transforms.iter().take_while(|transform| transform.binding_count() == 0).count();
        let (window, indices) = transforms.split_at(prefix);
        let tile = window.iter().try_fold(parameter.referent_type().clone(), |tile, view| view.output_type(&tile))?;
        if !indices.iter().all(|index| matches!(index, ArrayReferenceTransform::Index { axis: 0, .. }))
            || tile.static_shape().unwrap().dimensions()[..indices.len()].contains(&0)
        {
            return Err(copy_error("runtime copies require indices along non-empty leading axes"));
        }
        validate_copy_source(parameter, window, call.grid())
    } else {
        validate_copy_source(parameter, operation.source_transforms(), call.grid())
    }
}

/// Returns the size in bytes of the parameter's tile if every complete tile occupies one contiguous interval of global
/// memory, aligned to 16 bytes. The first varying axis is the first one along which the tile has more than one element.
/// After this axis the tile must cover every physical dimension. Whole tiles along that axis keep all leading strides
/// aligned.
///
/// [`None`] means that the caller cannot move a complete tile with one bulk transfer. This includes Boolean arrays,
/// tiles with a single element and tiles whose size is not a multiple of 16 bytes.
pub(super) fn contiguous_tile_bytes(parameter: &KernelParameter) -> Option<usize> {
    let block = parameter.mapping().block_shape();
    let array = parameter.r#type();
    let shape = array.static_shape()?;
    let first = block.iter().position(|&extent| extent > 1)?;
    if array.data_type() == DataType::Boolean
        || block[first + 1..] != shape.dimensions()[first + 1..]
        || !shape.dimensions()[first].is_multiple_of(block[first])
    {
        return None;
    }

    let size = ArrayAddressing::element_byte_width_for_data_type(array.data_type());
    let bytes = element_count(block) * size;
    bytes.is_multiple_of(16).then_some(bytes)
}

/// Selects the reference writes in the entry region that a single thread can perform with one `cp.async.bulk` store.
///
/// The destination must be a write-only parameter with this write as its only use, and the write must cover a complete
/// contiguous tile of at least 32 KiB. All other writes are absent from the result and keep their ordinary per-thread
/// stores. When two blocks cooperate, writes keep the predicate that restricts them to the first block of each pair.
pub(super) fn plan_bulk_stores<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    launch: Launch,
) -> HashMap<InstructionId, BulkStore> {
    /// Smallest tile in bytes to write with a bulk store. Below 32 KiB the proxy fence and group wait offset the
    /// savings from replacing the per-thread stores.
    const MINIMUM_BYTES: usize = 32 * 1024;

    let mut stores = HashMap::new();
    if !target.supports_bulk_copies()
        || launch.blocks_per_program() != 1
        || target.maximum_shared_memory_bytes() < MINIMUM_BYTES
    {
        return stores;
    }

    // A write-only parameter can still be read after initialization. The shared proxy fence does not order
    // ordinary accesses to the global destination, so the store must be its only use.
    let entry = kernel.definition().body().entry_region_ref();
    let call = kernel.definition().operation();
    let uses = atom_use_counts(entry);
    for (index, instruction) in entry.instructions().iter().enumerate() {
        if let KernelOperation::Portable(ArrayIrOperation::ReferenceWrite(write)) = instruction.operation()
            && uses[instruction.inputs()[0].index()] == 1
            && let Some(position) = entry.input_ids().iter().position(|&input| input == instruction.inputs()[0])
            && let Some(output) = call.parameters().get(position)
            && output.access() == KernelParameterAccess::WriteOnly
            && output
                .mapping()
                .has_complete_tiles(call.grid(), output.r#type().static_shape().unwrap().dimensions())
            && let Some(bytes) = contiguous_tile_bytes(output)
            && bytes >= MINIMUM_BYTES
            && is_whole_reference_transforms(write.transforms(), output.mapping().block_shape())
        {
            stores.insert(InstructionId::new(entry.id(), index), BulkStore::Copy(bytes));
        }
    }
    stores
}

/// Plans the kernel's only atomic tile update as one asynchronous reduction from shared memory. Returns the
/// instruction, the shared array that supplies the update and the transfer. The caller must align that array to 128
/// bytes, and it drops the reduction if the aligned layout does not fit in shared memory.
///
/// A different access cannot use ordinary atomics on the same destination while another program reduces through the
/// asynchronous proxy, so the kernel must not contain any other atomic update. An `F32` reduction can add complete
/// aligned tiles of a matrix. A strict `U32` atomic addition qualifies only when it adds one tile that covers the whole
/// parameter. [`None`] makes the caller keep the per-thread atomic additions.
pub(super) fn plan_bulk_reduction<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    target: &Target,
    plan: &Plan,
) -> Option<(InstructionId, ValueId, Reduction)> {
    /// Smallest tile in bytes to add with a bulk reduction. On B200, 8 KiB was the first size to amortize the
    /// descriptor and wait for both single and queued calls.
    const MINIMUM_BYTES: usize = 8 * 1024;

    if !target.supports_bulk_copies()
        || plan.launch.blocks_per_program() != 1
        || plan.channel_groups.is_some()
        || plan.tensor_maps(kernel).count() >= descriptor_capacity(plan.buffer_types.len())
    {
        return None;
    }

    let definition = kernel.definition();
    let id = sole_atomic(kernel)?;
    let instruction = definition.body().instruction(id).ok()?;
    let KernelOperation::TileStore(store) = instruction.operation() else { return None };
    let tile = store.block_shape();
    let source = ValueId::new(id.region(), *instruction.inputs().last()?);
    let (_, array) = plan.storage.iter().find(|(owner, _)| *owner == source)?;

    // A loop input can have a snapshot reserved for the end of the iteration while its current value
    // still borrows the caller's storage. Only the planned allocation has the required alignment.
    if definition.body().region(id.region()).ok()?.input_ids().contains(&source.atom())
        || !store.transforms().is_empty()
        || array.static_shape()?.dimensions() != tile
        || ArrayAddressing::new(array.clone()).ok()?.storage_byte_len() < MINIMUM_BYTES
    {
        return None;
    }

    let reduction = if store.is_reduction() {
        matrix_reduction(kernel, id, TmaWindow::Rows(tile.try_into().ok()?))?
    } else {
        // TMA reductions are relaxed device atomics. With one atomic instruction per parallel program and no
        // other access to the destination, each element receives the same wrapping sum in every sequentially
        // consistent ordering. Strict floating-point atomics can differ on subnormal values.
        let entry = definition.body().entry_region_ref();
        let call = definition.operation();
        let [destination, indices @ .., _] = instruction.inputs() else { return None };
        let position = entry.input_ids().iter().position(|input| input == destination)?;
        let parameter = call.parameters().get(position)?;
        if id.region() != entry.id()
            || call.grid().axes().iter().any(|axis| axis.execution() != GridExecution::Parallel)
            || array.data_type() != DataType::U32
            || parameter.r#type().static_shape()?.dimensions() != tile
            || parameter.mapping().block_shape() != tile
            || !parameter.mapping().has_complete_tiles(call.grid(), tile)
            || validate_tma_type(array).is_err()
        {
            return None;
        }
        let starts = pipeline::capture_starts(entry, None);
        if !indices.iter().all(|index| starts[index.index()].as_ref().is_some_and(Start::is_zero)) {
            return None;
        }

        Reduction { parameter: position, window: TmaWindow::Whole }
    };

    Some((id, source, reduction))
}

/// Plans the reduction store `id` of a two-block schedule in which one block streams the whole product through
/// [`Lowering::reduce_product`]. Each tensor map transfer covers one swizzled slab of 128 rows and 64 columns. [`None`]
/// makes the caller reject that schedule, either because the kernel has another atomic access or because the store does
/// not meet the requirements of [`matrix_reduction`].
pub(super) fn plan_reduction<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
) -> Option<Reduction> {
    if sole_atomic(kernel)? != id {
        return None;
    }
    matrix_reduction(kernel, id, TmaWindow::Swizzled(Reduction::SLAB))
}

/// Plans the reduction store `id` of a split product partitioned across two blocks, which
/// [`Lowering::reduce_split_product`] emits. Each transfer covers one swizzled slab of 64 rows and 32 columns.
/// A second form pairs this reduction with exactly two independent terminal sums. The dual-product planner must then
/// prove their complete output layout before it accepts the loop.
pub(super) fn plan_split_product_reduction<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
) -> Option<Reduction> {
    if sole_atomic(kernel) != Some(id) {
        let definition = kernel.definition();
        let accesses = definition.references().analysis().analysis().access_modes();
        let mut body = 0;
        let mut terminal = 0;
        for access in accesses.iter().filter(|access| access.mode() == ReferenceAccessMode::AtomicAccumulate) {
            if access.instruction() == id {
                body += 1;
            } else if access.instruction().region() == definition.body().entry() {
                terminal += 1;
            } else {
                return None;
            }

            if accesses.iter().filter(|other| other.root() == access.root()).count() != 1 {
                return None;
            }
        }

        if (body, terminal) != (1, 2) {
            return None;
        }
    }

    matrix_reduction(kernel, id, TmaWindow::Swizzled(REDUCTION_SLAB))
}

/// Returns the unique atomic operation, including accesses through nested regions. Returns [`None`] if the kernel has
/// no atomic access or more than one.
pub(super) fn sole_atomic<Extension: KernelExtension>(kernel: &VerifiedKernel<'_, Extension>) -> Option<InstructionId> {
    let analysis = kernel.definition().references().analysis().analysis();
    let mut atomics = analysis
        .access_modes()
        .iter()
        .filter(|access| access.mode() == ReferenceAccessMode::AtomicAccumulate);
    let id = atomics.next()?.instruction();
    atomics.next().is_none().then_some(id)
}

/// Returns the reduction that adds the tiles of store `id` to a rank-2 `F32` parameter through `window`, or [`None`] if
/// the store does not qualify.
///
/// Each logical tile must be entirely inside or entirely outside the parameter. This lets the issuer skip a masked
/// update without addressing the next row or mixing transfer and scalar atomics across programs. The function therefore
/// requires that the tile extents divide the parameter's extents and that every tile start is a multiple of the tile
/// extents. The tile must also fit the window. A [`TmaWindow::Rows`] window splits the columns into groups of at most
/// 256, with at most 256 groups and 256 rows. A swizzled window requires 128 rows and a multiple of 128 columns.
fn matrix_reduction<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
    window: TmaWindow,
) -> Option<Reduction> {
    let definition = kernel.definition();
    let instruction = definition.body().instruction(id).ok()?;
    let KernelOperation::TileStore(store) = instruction.operation() else { return None };
    let [destination, row, column, _] = instruction.inputs() else { return None };
    let [rows, columns]: [usize; 2] = store.block_shape().try_into().ok()?;
    let parameter = pipeline::source_parameter(definition, ValueId::new(id.region(), *destination))?;
    let output = definition.operation().parameters().get(parameter)?;
    let array = output.r#type();
    let shape = array.static_shape()?;
    if !store.is_reduction()
        || !store.transforms().is_empty()
        || array.data_type() != DataType::F32
        || rows == 0
        || columns == 0
        || shape.dimensions().len() != 2
        || shape.dimensions().contains(&0)
        || shape.dimensions() != output.mapping().block_shape()
        || !output.mapping().has_complete_tiles(definition.operation().grid(), shape.dimensions())
        || !shape.dimensions()[0].is_multiple_of(rows)
        || !shape.dimensions()[1].is_multiple_of(columns)
    {
        return None;
    }

    match window {
        TmaWindow::Rows(_) => {
            let group = columns.min(256);
            if rows > 256 || !group.is_multiple_of(4) || !columns.is_multiple_of(group) || columns / group > 256 {
                return None;
            }
        }
        TmaWindow::Swizzled(Reduction::SLAB | REDUCTION_SLAB) if rows == 128 && columns.is_multiple_of(128) => {}
        _ => return None,
    }

    let starts = pipeline::capture_starts(definition.body().region_ref(id.region()).ok()?, None);
    if !starts[row.index()]?.is_multiple_of(rows) || !starts[column.index()]?.is_multiple_of(columns) {
        return None;
    }
    Some(Reduction { parameter, window })
}

/// Returns the number of TMA descriptors that fit in the kernel's 4096-byte argument budget next to `buffer_count`
/// array buffers. Each buffer takes 40 bytes, because its flat memref contains two pointers, an offset, a size and a
/// stride. Subtracting whole descriptors from the argument budget leaves a multiple of 64 bytes, so it also covers
/// padding up to the descriptor alignment.
pub(super) fn descriptor_capacity(buffer_count: usize) -> usize {
    4096usize.saturating_sub(buffer_count.saturating_mul(40)) / TMA_DESCRIPTOR_BYTES
}

/// Plans one descriptor per explicit copy in the entry region, in issue order. The caller invokes this function only
/// when [`Options::tma`] is enabled. [`validate_copy`] has already established that each copy directly names a
/// read-only entry parameter and an entire scratch allocation.
///
/// # Errors
///
/// Returns [`Error::Unsupported`], located at the offending copy, if the descriptors for the copies exceed
/// [`descriptor_capacity`] or if a program sees only part of the source parameter. Errors from [`validate_tma_type`]
/// are located in the same way.
pub(super) fn plan_tma_copies<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    buffer_count: usize,
) -> Result<Vec<TmaCopyPlan>, Error> {
    let definition = kernel.definition();
    let entry = definition.body().entry_region_ref();
    let analysis = definition.references().analysis().analysis();

    let capacity = descriptor_capacity(buffer_count);
    let mut copies = Vec::new();
    for (index, instruction) in entry.instructions().iter().enumerate() {
        if !matches!(instruction.operation(), KernelOperation::AsyncCopy(_)) {
            continue;
        }

        let id = InstructionId::new(entry.id(), index);
        if copies.len() == capacity {
            let error =
                copy_error("kernel arguments with TMA descriptors exceed the conservative 4096-byte parameter limit");
            return Err(error.at_instruction(id, instruction.provenance()));
        }

        let source = analysis.root_of(ValueId::new(entry.id(), instruction.inputs()[0]));
        let Some(ReferenceRoot::RegionInput { input_index, .. }) = source else { unreachable!() };
        let parameter = &definition.operation().parameters()[input_index];
        let parameter_type = parameter.r#type();
        let shape = parameter_type.static_shape().unwrap();
        if parameter.mapping().block_shape() != shape.dimensions()
            || !parameter.mapping().tiling_axes().is_some_and(|axes| axes.iter().all(Option::is_none))
        {
            let error = copy_error("the TMA source must be a full read-only global reference parameter");
            return Err(error.at_instruction(id, instruction.provenance()));
        }

        validate_tma_type(&parameter_type).map_err(|error| error.at_instruction(id, instruction.provenance()))?;

        copies.push(TmaCopyPlan {
            token: ValueId::new(entry.id(), instruction.outputs()[0]),
            source_parameter: input_index,
            destination: ValueId::new(entry.id(), instruction.inputs()[1]),
        });
    }

    Ok(copies)
}

/// Proves that one unswizzled TMA descriptor can transfer the full source array. Planning calls this function before
/// accepting a TMA copy or a reduction of a whole array, and module construction repeats the check before host
/// initialization.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] unless the array has rank 1 through 5, extents of 1 through 256, elements of 2, 4 or
/// 8 bytes, an innermost dimension that spans a multiple of 16 bytes and a total size below 2^20 bytes. Errors from
/// [`validate_array`] pass through.
pub(super) fn validate_tma_type(r#type: &ArrayType) -> Result<(), Error> {
    let count = validate_array(r#type)?;
    let shape = r#type.static_shape().unwrap();
    if !(1..=5).contains(&shape.dimensions().len())
        || shape.dimensions().iter().any(|extent| !(1..=256).contains(extent))
    {
        return Err(copy_error("full TMA windows require rank 1 through 5 and extents 1 through 256"));
    }

    let bytes = match r#type.data_type() {
        DataType::F16 | DataType::BF16 => 2,
        DataType::I32 | DataType::U32 | DataType::F32 => 4,
        DataType::I64 | DataType::U64 | DataType::F64 => 8,
        _ => return Err(copy_error("a TMA copy requires 2-, 4-, or 8-byte scalar elements")),
    };

    // All outer byte strides are multiples of the dense row size. The transaction limit also bounds each
    // stride below the descriptor's 40-bit limit.
    if !(shape.dimensions().last().unwrap() * bytes).is_multiple_of(16) {
        return Err(copy_error("the innermost TMA window must span a multiple of 16 bytes"));
    }

    if count > ((1 << 20) - 1) / bytes {
        return Err(copy_error("the TMA transfer exceeds the transaction barrier byte count limit"));
    }

    Ok(())
}

/// Proves that the selected box lies inside the source array for every program in the grid. Returns the selection along
/// each axis, relative to the mapped window, and the number of block positions along each axis for alignment checks.
///
/// Both separable and mixed-radix tilings advance by the declared block extent, including padding, so checking the last
/// position on each axis suffices. A masked final block may therefore copy a complete prefix.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] if the selection is dynamic, if the block mapping is not a recognized tiling with
/// static counts, or if the last position reads past the end of the array.
fn validate_source_window(
    parameter: &KernelParameter,
    transforms: &[ArrayReferenceTransform],
    grid: &Grid,
) -> Result<(Vec<ArraySliceAxis>, Vec<usize>), Error> {
    let mapping = parameter.mapping();
    let source = parameter.r#type();
    let axes = source_axes(source.data_type(), mapping.block_shape(), transforms)?;
    let reason = "native async copies require complete statically bounded source windows";
    let counts = mapping.tiling_counts(grid).ok_or_else(|| copy_error(reason))?;
    let shape = source.static_shape().ok_or_else(|| copy_error(reason))?;
    for (axis, selection) in axes.iter().enumerate() {
        if counts[axis] > 0
            && (counts[axis] - 1)
                .checked_mul(mapping.block_shape()[axis])
                .and_then(|offset| offset.checked_add(selection.start()))
                .and_then(|offset| offset.checked_add(selection.size()))
                .is_none_or(|limit| limit > shape.dimensions()[axis])
        {
            return Err(copy_error(reason));
        }
    }
    Ok((axes, counts))
}

/// Proves that copy groups can transfer the selection in units of at least 4 bytes, in every program of the grid. The
/// bounds check of [`validate_source_window`] suffices for elements of 4 or 8 bytes.
///
/// For `F16` and `BF16` the function also proves that each selected pair is adjacent and aligned in both arrays,
/// including after translating the source to any program in the grid. Checking stride parity avoids forming a
/// potentially overflowing offset. An empty selection or a single element needs no pair and always passes.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] for other element types, for a row that can start between two aligned pairs and for
/// any selection that [`validate_source_window`] rejects.
pub(super) fn validate_copy_source(
    source: &KernelParameter,
    transforms: &[ArrayReferenceTransform],
    grid: &Grid,
) -> Result<(), Error> {
    let r#type = source.r#type();
    let mapping = source.mapping();
    let (axes, counts) = validate_source_window(source, transforms, grid)?;
    match r#type.data_type() {
        DataType::I32 | DataType::U32 | DataType::F32 | DataType::I64 | DataType::U64 | DataType::F64 => return Ok(()),
        DataType::F16 | DataType::BF16 => {}
        _ => {
            return Err(copy_error(
                "native async copies require 4- or 8-byte elements or aligned `F16` or `BF16` pairs",
            ));
        }
    }

    if axes.iter().any(|axis| axis.size() == 0) || axes.iter().all(|axis| axis.size() == 1) {
        return Ok(());
    }

    // No packed transfer crosses a row boundary. A final scalar is possible on a single row.
    let shape = r#type.static_shape().unwrap();
    let mut odd_stride = true;
    let mut odd_origin = false;
    let mut aligned_rows = true;
    for (dimension, axis) in axes.iter().enumerate().rev() {
        if odd_stride {
            odd_origin ^= !axis.start().is_multiple_of(2);
            if counts[dimension] > 1 && !mapping.block_shape()[dimension].is_multiple_of(2) {
                aligned_rows = false;
            }
        }

        if dimension + 1 != axes.len() && axis.size() > 1 {
            aligned_rows &= !odd_stride && axes.last().unwrap().size().is_multiple_of(2);
        }

        odd_stride &= !shape.dimensions()[dimension].is_multiple_of(2);
    }

    if odd_origin || !aligned_rows {
        return Err(copy_error("each 16-bit copy row must start at a four-byte boundary in every program"));
    }

    Ok(())
}

/// Proves that every explicit copy issued in one region is waited for in the same region, and that at most two TMA
/// copies are pending at any point. Copy groups have no limit here, because [`Lowering::issue_copy`] waits for the
/// oldest group when the queue is full. The portable verifier reserves pending destinations, including aliases, so
/// independent work can proceed until the matching wait.
///
/// # Errors
///
/// Returns the position of the offending instruction in the region with an [`Error::Unsupported`]. A third pending TMA
/// copy is reported at its issue and a wait without a pending copy at the wait. A copy that is still pending at the
/// region exit is reported at the last issue.
pub(super) fn validate_async_copies<'o, Extension: 'o + KernelExtension>(
    operations: impl IntoIterator<Item = &'o KernelOperation<Extension>>,
    tma: bool,
) -> Result<(), (usize, Error)> {
    // Verification matches each wait to exactly one issue. Count every outstanding token here, even when
    // a particular transport happens to drain several hardware groups at the first wait.
    let mut pending = 0usize;
    let mut last_issue = 0;
    for (index, operation) in operations.into_iter().enumerate() {
        match operation {
            KernelOperation::AsyncCopy(_) => {
                if tma && pending == 2 {
                    return Err((index, copy_error("at most two TMA copies may be pending")));
                }
                pending += 1;
                last_issue = index;
            }
            KernelOperation::Wait(_) => {
                let Some(remaining) = pending.checked_sub(1) else {
                    let error = Error::Unsupported {
                        operation: operation.name(),
                        reason: "native waits require a pending copy in the same region".to_owned(),
                    };
                    return Err((index, error));
                };
                pending = remaining;
            }
            _ => {}
        }
    }

    if pending != 0 {
        let error = Error::Unsupported {
            operation: ASYNC_COPY_OPERATION_NAME,
            reason: "native async copies must be waited before region exit".to_owned(),
        };
        return Err((last_issue, error));
    }

    Ok(())
}

/// Constructs an [`Error::Unsupported`] that names the asynchronous copy operation. Another compiler may still accept
/// the kernel.
fn copy_error(reason: &str) -> Error {
    Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason: reason.to_owned() }
}

/// Folds a static source selection against the mapped window of the given `shape` into one slice per axis. The result
/// preserves the original rank even for indexed-away dimensions. Native addresses and the synchronization checker use
/// this same box. A dynamic selection returns [`Error::Unsupported`].
fn source_axes(
    data_type: DataType,
    shape: &[usize],
    transforms: &[ArrayReferenceTransform],
) -> Result<Vec<ArraySliceAxis>, Error> {
    let mut path = ArrayReferenceTransformPath::root();
    for transform in transforms {
        if transform.binding_count() != 0 {
            return Err(copy_error("native async copies require static source selections"));
        }
        path.push_transform(transform.clone());
    }
    path.root_slice_axes(&ArrayType::new_static(data_type, shape.to_vec()))
        .ok_or_else(|| copy_error("native async copies require static source selections"))
}

/// Validates a copy in a loop body from a dynamically selected tile. [`validate_copy`] has already checked the scratch
/// destination.
///
/// A complete mapped input and an unchanged reference carry keep the clamped selection valid. Every issue and wait runs
/// uniformly before the next iteration reuses the local scratch allocation. Each block copies into its own scratch
/// and drains its groups before publishing to its partner. The body cannot contain native matrix instructions,
/// nested regions or extensions. After any static leading indices, a scalar `I64` index selects one complete `F32`,
/// `F16` or `BF16` tile along the next axis.
///
/// # Errors
///
/// Returns [`Error::Unsupported`] if a requirement fails, including those of [`validate_copy_source`] for the whole
/// mapped window.
fn validate_loop_copy<Extension: KernelExtension>(
    kernel: &VerifiedKernel<'_, Extension>,
    id: InstructionId,
    operation: &AsyncCopyOperation,
    options: &Options,
) -> Result<(), Error> {
    let definition = kernel.definition();
    let body = definition.body();
    let region = body.region(id.region())?;
    if options.tma()
        || options.mma().is_some()
        || region.instructions().iter().any(|instruction| {
            !instruction.regions().is_empty() || matches!(instruction.operation(), KernelOperation::Extension(_))
        })
    {
        return Err(copy_error("loop copies require a flat body without TMA or native MMA"));
    }

    // Atom numbers in this region can coincide with unrelated entry parameters. Resolve the actual binding,
    // rejecting shared bodies and any source other than a read-only entry parameter.
    let inputs = region.instructions()[id.index()].inputs();
    let source = ValueId::new(id.region(), inputs[0]);
    let analysis = definition.references().analysis().analysis();
    let mut bindings = analysis.region_input_bindings().iter().filter(|binding| binding.input() == source);
    let entry = body.entry_region_ref();
    let parameter = if let Some(binding) = bindings.next()
        && bindings.next().is_none()
        && binding.instruction().region() == entry.id()
        && binding.region_index() == 1
        && matches!(
            entry.instructions()[binding.instruction().index()].operation(),
            KernelOperation::Portable(ArrayIrOperation::While(_)),
        )
        && let Some(ReferenceSource::Input { index }) = analysis.external_source(binding.root())
        && let Some(parameter) = definition.operation().parameters().get(index)
        && parameter.access() == KernelParameterAccess::ReadOnly
    {
        parameter
    } else {
        return Err(copy_error("loop copies require one direct loop body with a read-only global source"));
    };

    let transforms = operation.source_transforms();
    let leading = matches!(
        transforms.split_last(),
        Some((ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic }, prefix))
            if prefix.iter().all(|transform| matches!(
                transform,
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(_) },
            )),
    );

    let shape = parameter.mapping().block_shape();
    let r#type = parameter.r#type();

    if !leading
        || inputs.len() != 3
        || transforms.len() > shape.len()
        || shape.contains(&0)
        || !matches!(r#type.data_type(), DataType::F32 | DataType::F16 | DataType::BF16)
        || !r#type
            .static_shape()
            .is_some_and(|root| root.dimensions()[transforms.len()..] == shape[transforms.len()..])
        || !matches!(
            region.atoms()[inputs[2].index()].r#type().as_ref(),
            ArrayIrType::Array(index) if index.data_type() == DataType::I64 && index.rank() == 0,
        )
    {
        return Err(copy_error(
            "loop copies need a leading dynamic `I64` index and full `F32`, `F16`, or `BF16` tiles",
        ));
    }

    // Prove alignment and bounds for every row the loop can select.
    validate_copy_source(parameter, &[], definition.operation().grid())
}

/// Returns the selection of one aligned transfer within the mapped source or scratch box for the synchronization
/// record. The transfer covers `width` elements that start at the row-major position `index` of the box. Program zero
/// represents every block because the grid changes only the origin of an immutable source with a proven aligned
/// translation.
fn copy_element(mut index: usize, axes: &[ArraySliceAxis], width: usize) -> ArrayReferenceTransform {
    // An identity projection may have dropped trailing singleton axes of the scratch allocation.
    let mut selection = axes.to_vec();
    let contiguous = axes.iter().rposition(|axis| axis.size() > 1);
    for (dimension, axis) in selection.iter_mut().enumerate().rev() {
        let start = axis.start() + index % axis.size();
        index /= axis.size();
        let count = if Some(dimension) == contiguous { width } else { 1 };
        *axis = ArraySliceAxis::new(start, count, 1);
    }
    ArrayReferenceTransform::Slice { axes: selection }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::num::{NonZeroU32, NonZeroUsize};
    use std::rc::Rc;

    use pretty_assertions::assert_eq;

    use ryft_core::{
        Add, Array, ArrayElement, ArrayOperation, Compare, ConstantOperation, Context as CoreContext,
        ConvertElementType, DimensionToScalar, Mul, NegOperation, ReduceOperation, ReductionKind, ReferenceRead,
        ReferenceView, ReferenceWrite, RegionId, bf16,
    };
    use ryft_kernels::{
        BoundaryPolicy, GridAxis, KernelCallOperation, KernelCompiler, KernelCompilerConfiguration,
        KernelContextExtension, KernelDefinition, KernelInitializationError, KernelMemoryError, KernelReferenceTarget,
        KernelSchedule, KernelSetting, MappingExpression, ParameterWindow, SCRATCH_OPERATION_NAME, ScratchOperation,
        TileStream, WAIT_OPERATION_NAME, WaitOperation,
    };
    use ryft_macros::kernel;
    use ryft_mlir::dialects::nvgpu::{DST_ELEMENTS_ATTRIBUTE, NUM_GROUPS_ATTRIBUTE};
    use ryft_mlir::dialects::nvvm::{ProxyKind, SharedSpace};
    use ryft_mlir::{BlockArgumentRef, Context, Module, Operation, Region, Type, Value};

    #[cfg(feature = "xla")]
    use ryft_core::{ArrayMemberType, f16};
    #[cfg(feature = "xla")]
    use ryft_xla::KernelCompilerBinding;

    use crate::kernels::gpu::authoring::tmem_matmul;
    use crate::kernels::gpu::lowering::module::build;
    use crate::kernels::gpu::lowering::pipeline::MATRIX_ALIGNMENT;
    use crate::kernels::gpu::lowering::tests::{
        assert_serializes, completion_wait, evaluate, global_slot, integer_constant, is_shared, lower_module, lowering,
        producer, rejection, render_module, tma_definition,
    };
    use crate::kernels::gpu::lowering::{ScalarView, SharedMemory, module};
    use crate::kernels::gpu::scheduling::{LoopWork, Schedule};
    use crate::kernels::gpu::synchronization::{CtaSynchronization, SynchronizationError};
    use crate::kernels::gpu::tests::{is_named, named_operations, operations};
    use crate::kernels::gpu::{Compiler, DEFAULT_SHARED_MEMORY_BYTES, ExplicitKernel, GpuOperation};

    #[cfg(feature = "xla")]
    use crate::kernels::gpu::tests::{
        check_gpu_kernel, gpu_binding, gpu_session, run_gpu_kernel, run_gpu_kernel_outputs,
    };
    #[cfg(feature = "xla")]
    use crate::xla::MosaicGpuCustomCallAdapter;

    use super::*;

    /// Creates a launch with a global source, shared destination and optional TMA descriptor.
    fn copy_module<'c, 't>(
        mlir_context: &'c Context<'t>,
        tma: bool,
        body: impl FnOnce(
            &mut Lowering<'c, 't>,
            &mut DetachedBlock<'c, 't>,
            &Reference<'c, 't>,
            &Reference<'c, 't>,
        ) -> Result<(), Error>,
    ) -> Result<Module<'c, 't>, Error> {
        let r#type = ArrayType::new_static(DataType::F32, [if tma { 128 } else { 3 }]);
        let mut buffers = vec![(r#type.clone(), if tma { 128 } else { 16 })];
        if tma {
            buffers.push((ArrayType::scalar(DataType::U64), 16));
        }

        build(
            mlir_context,
            &Target::new(9, 0)?,
            Launch::new(32)?,
            "copy",
            &[(0, r#type.clone())],
            &SharedMemory::new(buffers, DEFAULT_SHARED_MEMORY_BYTES)?,
            if tma { &[(0, TmaWindow::Whole)] } else { &[] },
            [1, 1, 1],
            |block, globals, shared, descriptors| {
                let source_id = ValueId::new(RegionId::new(0), AtomId::new(0));
                let destination_id = ValueId::new(RegionId::new(0), AtomId::new(1));
                let token = ValueId::new(RegionId::new(0), AtomId::new(2));
                let synchronization = CtaSynchronization::new(
                    NonZeroU32::new(32).unwrap(),
                    HashMap::from([(source_id, r#type.clone()), (destination_id, r#type.clone())]),
                )
                .unwrap();

                let mut lowering = lowering(mlir_context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
                lowering.synchronization = vec![synchronization];
                if tma {
                    lowering.storage.insert(
                        token,
                        Buffer {
                            owner: token,
                            storage: Storage::Shared(shared[1]),
                            r#type: ArrayType::scalar(DataType::U64),
                        },
                    );
                    lowering.tma_descriptors.insert((token, TmaWindow::Whole), descriptors[0]);
                }

                let source = lowering.reference(
                    block,
                    Buffer { owner: source_id, storage: Storage::Global(globals[0]), r#type: r#type.clone() },
                )?;
                let destination = lowering.reference(
                    block,
                    Buffer { owner: destination_id, storage: Storage::Shared(shared[0]), r#type: r#type.clone() },
                )?;
                body(&mut lowering, block, &source, &destination)
            },
        )
    }

    /// Sums a runtime range of tiles with a three-stage ring in each block of a pair.
    fn runtime_start_definition() -> (KernelDefinition<GpuOperation>, Options) {
        /// A late start reaches the limit before the trip budget. An earlier start can exhaust the budget first.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn sum(
            #[input(data_type = F32, rank = 1)] source: &Array,
            #[input(data_type = U32, rank = 0)] start: &Array,
            #[output(data_type = F32, shape = [128])] output: &mut Array,
            #[output(data_type = U32, shape = [])] count: &mut Array,
        ) {
            let tiles = source.tiles([128]).pad(0.0);
            let mut index = start.load();
            let mut total = zeros::<f32>([128]);
            #[bound(7)]
            while index < 10u32 {
                total += tiles.load([index]);
                index += 1u32;
            }
            output.store(total);
            count.store(index);
        }

        let definition =
            sum::definition(&ArrayType::new_static(DataType::F32, [10 * 128]), &ArrayType::scalar(DataType::U32))
                .unwrap();
        let kernel = definition.verify().unwrap();
        let work = LoopWork::new(&kernel).unwrap();
        let load = work.entry().only_loop().unwrap().body().load(0).unwrap();
        let copies = Schedule::ordinary(&work).with_copies(|copies| copies.stage(&load, 3, None)).unwrap();
        let launch = Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap();
        let options = Options::default().with_launch(launch).with_loop_schedule(copies);
        (definition, options)
    }

    /// Number of rows and columns of each tile in [`shared_tiles_definition`].
    const TILE: [usize; 2] = [32, 64];

    /// Number of tiles that each program of [`shared_tiles_definition`] loads from each source. A ring of two stages
    /// starts to refill its slots with the third one.
    const TILES: usize = 8;

    /// Number of negations by which each program of [`shared_tiles_definition`] falls behind its predecessor along the
    /// last grid axis whenever it waits. This number is even, so the negations do not change the sum.
    const NEGATIONS: usize = 200;

    /// Computes `sum += first * second + third` over a loop of tiles, with one program per block of a cluster.
    ///
    /// Both blocks need the same tiles of the first and the third source. The tiles of the first two sources are
    /// strided, and those of the third one are contiguous. The second block of a cluster falls behind the first one
    /// before the loop and in each iteration. Without the cluster barriers, the first block would therefore send a tile
    /// before the second one has initialized its transaction barriers or has finished reading the previous tile of the
    /// slot.
    fn shared_tiles_definition(data_type: DataType) -> (KernelDefinition<GpuOperation>, Options, KernelSchedule) {
        // The values in the entry region and in the loop have different types, which a closure cannot abstract over.
        macro_rules! negate {
            ($context:expr, $sum:expr, $count:expr) => {
                $context.while_loop(
                    4 * NEGATIONS,
                    None,
                    vec![$sum, $context.scalar::<i64>(0)?, $count],
                    |_, state| state[1].less_than(&state[2]),
                    |context, state| {
                        let sum = state[0].mul(&context.full::<f32>(TILE, -1.0)?)?;
                        Ok(vec![sum, state[1].add(&context.scalar::<i64>(1)?)?, state[2].clone()])
                    },
                )
            };
        }

        let [rows, columns] = TILE;
        let coordinate = MappingExpression::GridCoordinate;
        let mapped = |r#type, block: [usize; 2], indices: [MappingExpression; 2], access| {
            let boundary = BoundaryPolicy::InBounds;
            let window =
                ParameterWindow::BlockIndices { block_shape: block.to_vec(), boundary, indices: indices.to_vec() };
            (r#type, access, window)
        };
        let source = |shape| ArrayType::new_static(data_type, shape);
        let output = ArrayType::new_static(DataType::F32, [2 * rows, 4 * columns]);
        let parameters = vec![
            mapped(
                source([2 * rows, TILES * columns]),
                [rows, TILES * columns],
                [coordinate(0), MappingExpression::Constant(0)],
                KernelParameterAccess::ReadOnly,
            ),
            mapped(
                source([TILES * rows, 4 * columns]),
                [TILES * rows, columns],
                [MappingExpression::Constant(0), coordinate(1)],
                KernelParameterAccess::ReadOnly,
            ),
            (source([TILES * rows, columns]), KernelParameterAccess::ReadOnly, ParameterWindow::WholeArray),
            mapped(output, TILE, [coordinate(0), coordinate(1)], KernelParameterAccess::WriteOnly),
        ];
        let grid = Grid::new(vec![GridAxis::parallel(2usize), GridAxis::parallel(4usize)]).unwrap();
        let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();
        let definition = KernelDefinition::trace(call, |(references, coordinates)| {
            let context = references[0].context();
            let count = coordinates[1].to_scalar()?.convert_element_type(DataType::I64)?;
            let count = count.mul(&context.scalar::<i64>(NEGATIONS)?)?;
            let sum = negate!(context, context.zeros::<f32>(TILE)?, count.clone())?.remove(0);
            let mut state = vec![sum, count];
            state.extend_from_slice(&references[..3]);
            let state = context.for_loop(0..TILES, None, state, |index, state| {
                let context = index.context();
                let zero = context.scalar::<i64>(0)?;
                let tiles = [[zero.clone(), index.clone()], [index.clone(), zero.clone()], [index.clone(), zero]];
                let tiles = state[2..].iter().zip(tiles).map(|(source, indices)| {
                    context.tile_load(source, TILE, &indices, None::<f32>)?.convert_element_type(DataType::F32)
                });
                let tiles = tiles.collect::<Result<Vec<_>, _>>()?;
                let sum = negate!(context, state[0].clone(), state[1].clone())?[0]
                    .add(&tiles[0].mul(&tiles[1])?.add(&tiles[2])?)?;
                Ok([vec![sum], state[1..].to_vec()].concat())
            })?;
            references[3].write(&state[0])
        })
        .unwrap();
        let launch = Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap().with_blocks_per_program(1).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        (definition, Options::default().with_launch(launch), schedule)
    }

    /// Writes each of two tiles to multiple outputs, using both adjacent and separated bulk stores.
    fn bulk_store_pair_definition() -> KernelDefinition<GpuOperation> {
        /// The first three stores can use the asynchronous proxy. Two writes to the same output require ordinary
        /// stores and separate the third transfer from the fourth one.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn distribute(
            #[input(data_type = F32, rank = 1)] left: &Array,
            #[input(data_type = F32, rank = 1)] right: &Array,
            #[output(data_type = F32, shape = [8192])] first: &mut Array,
            #[output(data_type = F32, shape = [8192])] second: &mut Array,
            #[output(data_type = F32, shape = [8192])] third: &mut Array,
            #[output(data_type = F32, shape = [8192])] fourth: &mut Array,
            #[output(data_type = F32, shape = [8192])] repeated: &mut Array,
        ) {
            let x = left.load();
            let y = right.load();
            first.store(x);
            second.store(y);
            third.store(x);
            repeated.store(y);
            fourth.store(y);
            repeated.store(x);
        }

        let tile = ArrayType::new_static(DataType::F32, [8192]);
        distribute::definition(&tile, &tile).unwrap()
    }

    /// Copies a selected parameter into a local scratch array and waits for completion.
    fn copy_definition(source: KernelParameter, destination: ArrayType, copy: AsyncCopyOperation) -> KernelDefinition {
        let call = KernelCallOperation::new(Grid::empty(), vec![source]).unwrap();
        let scratch = ScratchOperation::new(destination, 16).unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let destination = context.bind(scratch, vec![], &[])?.remove(0);
            let token = context.bind(copy, vec![], &[references[0].clone(), destination])?;
            context.bind(WaitOperation, vec![], &token)?;
            Ok(())
        })
        .unwrap()
    }

    /// Maps two programs to disjoint windows, allowing a partially masked final window.
    fn window_definition(extent: usize, access: KernelParameterAccess) -> KernelDefinition {
        let call = KernelCallOperation::from_windows(
            Grid::new(vec![GridAxis::parallel(2usize)]).unwrap(),
            vec![(
                ArrayType::new_static(DataType::F32, [extent]),
                access,
                ParameterWindow::BlockIndices {
                    block_shape: vec![4],
                    boundary: BoundaryPolicy::Masked,
                    indices: vec![MappingExpression::GridCoordinate(0)],
                },
            )],
            vec![],
        )
        .unwrap();
        KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let destination = context.scratch::<f32>([4], 16)?;
            let token = context.async_copy(&references[0], &destination)?;
            context.wait(&token)
        })
        .unwrap()
    }

    /// Checks the transferred bytes and full completion of each group in a kernel that writes 32 KiB tiles.
    fn bulk_store_events(module: &Module<'_, '_>) -> Vec<&'static str> {
        let mut sequence = Vec::new();
        for operation in operations(module) {
            match operation.name().as_str().unwrap() {
                "gpu.barrier" => sequence.push("barrier"),
                "nvvm.fence.proxy" => sequence.push("fence"),
                "nvvm.cp.async.bulk.global.shared.cta" => {
                    assert_eq!(integer_constant(operation.operand_value(2).unwrap()), 32 * 1024);
                    sequence.push("store");
                }
                "nvvm.cp.async.bulk.commit.group" => sequence.push("commit"),
                "nvvm.cp.async.bulk.wait_group" => {
                    assert_eq!(operation.integer_attribute("group").unwrap().signless_value(), 0);
                    assert!(!operation.has_attribute("read"));
                    sequence.push("wait");
                }
                _ => {}
            }
        }
        sequence
    }

    #[test]
    fn test_lowering_record_copy_reads() {
        let mlir_context = Context::new();
        for tma in [false, true] {
            copy_module(&mlir_context, tma, |lowering, block, source, destination| {
                let owner = ValueId::new(RegionId::new(0), AtomId::new(2));
                if tma {
                    lowering.initialize_copies(block, &[(owner, lowering.storage[&owner].memref())])?;
                }

                lowering.issue_copy(block, source, destination, owner, None)?;

                // Projecting away a dimension cannot make an uncompleted copy visible.
                let transform =
                    ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) };
                let alias = lowering.apply_transform(block, destination, &transform, &[])?;
                let instruction = InstructionId::new(RegionId::new(0), 1);
                lowering.current_instruction = Some(instruction);
                let index = lowering.index(block, 0)?;
                lowering.load(block, &alias.buffer, index)?;
                lowering.record_copy_reads()?;

                // Every thread reads the tile. With copy groups, the first three threads each copy one of its elements.
                let value = destination.buffer.owner;
                let expected = if tma {
                    let second = InstructionId::new(RegionId::new(0), 0);
                    SynchronizationError::Race { value, first_thread: 1, first: instruction, second_thread: 0, second }
                } else {
                    SynchronizationError::PendingAccess { thread: 3, instruction, value }
                };

                assert_eq!(lowering.synchronization[0].simulate(), Err(expected));

                Ok(())
            })
            .unwrap();
        }

        // An expression reads the copied tile where its consumer evaluates it, which can be after the barrier that
        // follows the wait. Only another barrier allows the next copy to overwrite the tile.
        for joined in [false, true] {
            copy_module(&mlir_context, false, |lowering, block, source, destination| {
                let owner = ValueId::new(RegionId::new(0), AtomId::new(2));
                let token = lowering.issue_copy(block, source, destination, owner, None)?;
                lowering.wait(block, token)?;

                let tile = &destination.buffer;
                let operation = ArrayOperation::Neg(NegOperation::new());
                let view = ScalarView::Array { operation, inputs: vec![tile.clone()] };
                let expression = Buffer { storage: Storage::View(Rc::new(view)), ..tile.clone() };
                lowering.block_barrier(block)?;
                let index = lowering.index(block, 0)?;
                lowering.load(block, &expression, index)?;
                if joined {
                    lowering.block_barrier(block)?;
                }

                let token = lowering.issue_copy(block, source, destination, owner, None)?;
                lowering.wait(block, token)?;

                let result = lowering.synchronization[0].simulate();
                let race = matches!(result, Err(SynchronizationError::Race { value, .. }) if value == tile.owner);
                assert_eq!((result.is_ok(), race), (joined, !joined));

                Ok(())
            })
            .unwrap();
        }
    }

    #[test]
    fn test_lowering_pipeline_inputs() {
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = F32, rank = 1)] source: &Array,
            #[output(data_type = F32, shape = [256])] output: &mut Array,
        ) {
            let tiles = source.tiles([256]).pad(0.0);
            let mut total = zeros::<f32>([256]);
            for index in 0..5 {
                total += tiles.load([index]);
            }
            output.store(total);
        }

        let definition = sum::definition(&ArrayType::new_static(DataType::F32, [5 * 256])).unwrap();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let plan = Plan::new(&kernel, &target, &Options::default(), &schedule).unwrap();
        let pipeline = plan.pipelines.values().next().unwrap();
        let [load] = pipeline.loads() else { panic!("expected one load") };

        let context = Context::new();
        let ring = ArrayType::new_static(DataType::U8, [pipeline.stages() * load.bytes()]);
        let memory = SharedMemory::new(vec![(ring.clone(), 16)], DEFAULT_SHARED_MEMORY_BYTES).unwrap();
        let launch = Launch::new(32).unwrap();
        build(&context, &target, launch, "tiles", &[], &memory, &[], [1, 1, 1], |block, _, shared, _| {
            let mut lowering = lowering(&context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
            let owner = load.output();
            lowering.storage.insert(owner, Buffer { owner, storage: Storage::Shared(shared[0]), r#type: ring });

            // The replay can only reject a refill that overtakes a read of the tile if it knows about this read.
            let index = lowering.index(block, 0)?;
            lowering.pipeline_inputs(block, pipeline, index)?;
            let tile = lowering.storage[&owner].clone();
            let read = (InstructionId::new(RegionId::new(0), 0), owner, load.tile().clone());
            lowering.load(block, &tile, index)?;
            assert_eq!(lowering.copy_reads.take(), std::slice::from_ref(&read));

            // This reduction reads four elements at once and does not use the ordinary load.
            let reduction = ArrayOperation::Reduce(ReduceOperation::new(vec![0], ReductionKind::Sum));
            lowering.view_element(block, &reduction, &[tile], &ArrayType::scalar(DataType::F32), index)?;
            assert_eq!(lowering.copy_reads.take(), [read]);

            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn test_lowering_issue_copy() {
        let mlir_context = Context::new();
        let module = copy_module(&mlir_context, false, |lowering, block, source, destination| {
            lowering.issue_copy(block, source, destination, ValueId::new(RegionId::new(0), AtomId::new(2)), None)?;
            assert_eq!(
                lowering.synchronization[0].simulate(),
                Err(SynchronizationError::PendingExit {
                    instruction: InstructionId::new(RegionId::new(0), 0),
                    thread: 0,
                    copies: 1,
                }),
            );
            Ok(())
        })
        .unwrap();
        assert_eq!(module.verify(), Ok(true));

        let names = operations(&module)
            .into_iter()
            .map(|operation| operation.name().as_str().unwrap().to_owned())
            .filter(|name| name.starts_with("nvgpu."))
            .collect::<Vec<_>>();
        assert_eq!(names, ["nvgpu.device_async_copy", "nvgpu.device_async_create_group"]);
    }

    #[test]
    fn test_lowering_issue_copy_full_rows() {
        let context = Context::new();
        for (columns, start, width) in [(64, 0, 4), (65, 0, 1), (68, 1, 1)] {
            // A multiple of four elements per selection alone proves neither the stride nor the origin.
            let source = ArrayType::new_static(DataType::F32, [8, columns]);
            let source = KernelParameter::whole_array(source, KernelParameterAccess::ReadOnly).unwrap();
            let destination = ArrayType::new_static(DataType::F32, [8, 64]);
            let axes = vec![ArraySliceAxis::new(0, 8, 1), ArraySliceAxis::new(start, 64, 1)];
            let copy = AsyncCopyOperation::new().with_source_transforms(vec![ArrayReferenceTransform::Slice { axes }]);
            let definition = copy_definition(source, destination, copy);
            let module = lower_module(&context, &definition);
            let [copy] = named_operations(&module, "nvgpu.device_async_copy");
            assert_eq!(copy.integer_attribute(DST_ELEMENTS_ATTRIBUTE).unwrap().signless_value(), width);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_issue_copy_warp_specialized_pipeline() {
        let context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let launch = Launch::new(96).unwrap();
        for (columns, tma) in [(65, false), (64, true)] {
            let input = ArrayType::new_static(DataType::BF16, [1, columns]);
            let output = ArrayType::new_static(DataType::F32, [1, columns]);
            let input = KernelParameter::whole_array(input, KernelParameterAccess::ReadOnly).unwrap();
            let output = KernelParameter::whole_array(output, KernelParameterAccess::WriteOnly).unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![input, output]).unwrap();
            let (definition, choice) = ExplicitKernel::trace(call, launch, |kernel, references, _| {
                kernel.warp_specialized_pipeline(
                    [TileStream::chunks(&references[0], 0, 1)],
                    1,
                    1,
                    |_, [tile]| tile.convert_element_type(DataType::F32),
                    |_, tile| references[1].write(&tile),
                )
            })
            .unwrap();
            let kernel = definition.verify().unwrap();
            let options = Options::default().with_loop_schedule(choice).with_tma(tma);
            let lowered = module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();
            let resolved = lowered.launch();
            let module = lowered.into_module();
            assert_eq!(resolved, launch);

            // Thread 64 issues a whole TMA transfer or the scalar tail left over after 32 aligned pairs.
            let issuer = if tma {
                let [copy] = named_operations(&module, "nvvm.cp.async.bulk.tensor.shared.cluster.global");
                copy.parent_operation().unwrap().unwrap()
            } else {
                let [copy] = named_operations(&module, "nvgpu.device_async_copy");
                let vectors = copy.parent_operation().unwrap().unwrap();
                let first = producer(vectors.operand_value(0).unwrap());
                let active = producer(first.operand_value(0).unwrap());
                assert_eq!(integer_constant(active.operand_value(1).unwrap()), 64);
                assert_eq!(integer_constant(vectors.operand_value(2).unwrap()), 32);
                operations(&module)
                    .into_iter()
                    .skip_while(|&operation| operation != vectors)
                    .find(|operation| operation.name().as_str() == Ok("scf.if"))
                    .unwrap()
            };
            let predicate = producer(issuer.operand_value(0).unwrap());
            assert_eq!(integer_constant(predicate.operand_value(1).unwrap()), 64);
            assert_serializes(&module);
        }
    }

    #[test]
    fn test_lowering_issue_copy_rejects_shared_source() {
        let mlir_context = Context::new();
        let result = copy_module(&mlir_context, false, |lowering, block, _, destination| {
            lowering
                .issue_copy(block, destination, destination, ValueId::new(RegionId::new(0), AtomId::new(2)), None)
                .map(|_| ())
        });
        assert!(matches!(
            result,
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "native async copies require a global source and a shared destination",
        ));
    }

    #[test]
    fn test_lowering_issue_copy_rejects_incompatible_destination() {
        let mlir_context = Context::new();
        let result = copy_module(&mlir_context, false, |lowering, block, source, destination| {
            let mut destination = destination.clone();
            destination.shape[0] -= 1;
            let token = ValueId::new(RegionId::new(0), AtomId::new(2));
            lowering.issue_copy(block, source, &destination, token, None)?;
            Ok(())
        });
        assert!(matches!(
            result,
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "native async copies require matching element counts and types",
        ));
    }

    #[test]
    fn test_lowering_copy_vectors() {
        let mlir_context = Context::new();
        for threads in [0..32, 8..32, 8..10, 0..10] {
            let module = copy_module(&mlir_context, false, |lowering, block, source, destination| {
                lowering.copy_vectors(block, source, destination, 1, threads.clone(), CopyLayout::Linear)
            })
            .unwrap();
            assert_eq!(module.verify(), Ok(true));

            let [copy] = named_operations(&module, "nvgpu.device_async_copy");
            let transfers = copy.parent_operation().unwrap().unwrap();
            assert_eq!(integer_constant(transfers.operand_value(1).unwrap()), 3);
            if threads == (0..32) {
                // The whole block needs no predicate because each thread starts at its own index.
                for (input, argument) in [(0, 3), (2, 9)] {
                    let input = transfers.operand_value(input).unwrap().cast::<BlockArgumentRef>().unwrap();
                    assert_eq!(input.argument_index(), argument);
                }
                continue;
            }

            // Selected threads start at their position within the range. All others start at the end and copy nothing.
            assert_eq!(integer_constant(transfers.operand_value(2).unwrap()), threads.len() as i64);
            let first = producer(transfers.operand_value(0).unwrap());
            assert_eq!(first.name().as_str(), Ok("arith.select"));
            assert_eq!(integer_constant(first.operand_value(2).unwrap()), 3);
            let local = producer(first.operand_value(1).unwrap());
            assert_eq!(local.name().as_str(), Ok("arith.subi"));
            assert_eq!(integer_constant(local.operand_value(1).unwrap()), i64::from(threads.start));

            // A range that ends inside the block bounds the wrapped position by its length. A range that reaches the
            // end of the block only compares the thread with its start.
            let active = producer(first.operand_value(0).unwrap());
            let (predicate, compared, limit) = if threads.end < 32 {
                (IntegerComparisonPredicate::UnsignedLessThan, first.operand_value(1).unwrap(), threads.len())
            } else {
                let thread = local.operand_value(0).unwrap();
                (IntegerComparisonPredicate::UnsignedGreaterThanOrEqual, thread, threads.start as usize)
            };
            assert_eq!(active.name().as_str(), Ok("arith.cmpi"));
            assert_eq!(active.integer_attribute("predicate").unwrap().signless_value(), predicate as i64);
            assert_eq!(active.operand_value(0).unwrap(), compared);
            assert_eq!(integer_constant(active.operand_value(1).unwrap()), limit as i64);
        }
    }

    #[test]
    fn test_lowering_issue_pipeline() {
        /// Each iteration consumes two contiguous tiles from a ring that wraps at a non-zero counter.
        #[kernel(crate = "ryft_kernels")]
        fn sum(
            #[input(data_type = F32, rank = 1)] source: &Array,
            #[output(data_type = F32, shape = [256])] output: &mut Array,
        ) {
            let tiles = source.tiles([256]).pad(0.0);
            let mut total = zeros::<f32>([256]);
            for index in 1..6 {
                total += tiles.load([index]) + tiles.load([index + 1]);
            }
            output.store(total);
        }

        let definition = sum::definition(&ArrayType::new_static(DataType::F32, [7 * 256])).unwrap();
        let kernel = definition.verify().unwrap();
        let mlir_context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let lowered = module(&mlir_context, &kernel, &target, &options, &schedule).unwrap();
        let bytes = lowered.shared_memory_bytes();
        let lowered = lowered.into_module();
        let report = Compiler.report(&kernel, &target, &options, &schedule);
        let bulk = KernelSetting::Applied("cp.async.bulk".into());
        assert_eq!(report.settings().values().filter(|setting| **setting == bulk).count(), 2);

        // Each pair of transfers completes exactly one transaction. The wait advances phase on a full rotation.
        let mut barriers = Vec::new();
        let mut copies = Vec::new();
        let mut fences = Vec::new();
        for operation in operations(&lowered) {
            match operation.name().as_str().unwrap() {
                "nvvm.fence.proxy" => fences.push(copies.len()),
                "nvvm.mbarrier.arrive.expect_tx" => {
                    assert_eq!(integer_constant(operation.operand_value(1).unwrap()), 2048);
                    barriers.push(operation.operand_value(0).unwrap());
                }
                "nvvm.cp.async.bulk.shared.cluster.global" => {
                    assert_eq!(integer_constant(operation.operand_value(3).unwrap()), 1024);
                    copies.push(operation.operand_value(2).unwrap());
                }
                _ => {}
            }
        }
        let [first, second, third] = barriers.as_slice() else { panic!("expected three transactions") };
        assert_eq!(copies, [*first, *first, *second, *second, *third, *third]);

        // Fence once before warmup and again inside the loop before refilling a slot.
        assert_eq!(fences, [0, 4]);

        // The kernel elects one thread per warp at the start. The first warp fences the refill as a whole, and only
        // its elected thread issues the copies.
        let [elect] = named_operations(&lowered, "nvvm.elect.sync");
        let [_, refill] = named_operations(&lowered, "nvvm.fence.proxy");
        let copies = named_operations::<6>(&lowered, "nvvm.cp.async.bulk.shared.cluster.global");
        assert_eq!(copies[5].parent_operation().unwrap().unwrap().parent_block(), refill.parent_block());
        for copy in copies {
            let elected = copy.parent_operation().unwrap().unwrap();
            assert_eq!(elected.operand_value(0).unwrap(), elect.result(0).unwrap().as_ref());
            let active = producer(elected.parent_operation().unwrap().unwrap().operand_value(0).unwrap());
            let warp = producer(active.operand_value(1).unwrap());
            assert_eq!(integer_constant(warp.operand_value(1).unwrap()), 0);
            let warp = producer(producer(warp.operand_value(0).unwrap()).operand_value(0).unwrap());
            assert_eq!(warp.string_attribute("intrin").unwrap().string().as_str(), Ok("llvm.nvvm.shfl.sync.idx.i32"));
        }

        let [wait] = named_operations(&lowered, "nvvm.mbarrier.try_wait.parity");
        let phase = producer(wait.operand_value(1).unwrap());
        assert_eq!(phase.name().as_str(), Ok("arith.andi"));
        assert_eq!(phase.result(0).unwrap().r#type().unwrap(), mlir_context.signless_integer_type(32).as_ref());
        let rotation = producer(phase.operand_value(0).unwrap());
        assert_eq!(rotation.name().as_str(), Ok("arith.divui"));
        assert_eq!(integer_constant(rotation.operand_value(1).unwrap()), 3);
        let relative = producer(producer(rotation.operand_value(0).unwrap()).operand_value(0).unwrap());
        assert_eq!(relative.name().as_str(), Ok("arith.subi"));
        assert_eq!(evaluate(relative.operand_value(1).unwrap(), vec![]), 1);

        // Every thread waits. The only block barrier in the loop publishes the updated total. The sum of both tiles
        // stays in registers.
        let r#loop = wait.parent_operation().unwrap().unwrap();
        assert_eq!(r#loop.name().as_str(), Ok("scf.for"));
        let mut waits = 0;
        let mut published = Vec::new();
        for operation in r#loop.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap().operations().unwrap() {
            match operation.unwrap().name().as_str().unwrap() {
                "nvvm.mbarrier.try_wait.parity" => waits += 1,
                "gpu.barrier" => published.push(waits),
                _ => {}
            }
        }

        assert_eq!(published, [1]);
        assert_serializes(&lowered);

        // The same ring still fits without barriers when the budget is one byte short.
        let smaller = schedule.with_maximum_scratch_bytes(bytes - 1);
        let ordinary = Compiler.report(&kernel, &target, &options, &smaller);
        assert_eq!(ordinary.effective_schedule().pipeline_stages(), report.effective_schedule().pipeline_stages());
        assert_ne!(
            Compiler.code_generation_key(&target, &options, &ordinary).unwrap(),
            Compiler.code_generation_key(&target, &options, &report).unwrap(),
        );

        let fallback = module(&mlir_context, &kernel, &target, &options, &smaller).unwrap().into_module();
        let [_, _, _] = named_operations(&fallback, "nvvm.cp.async.commit.group");
        let [] = named_operations(&fallback, "nvvm.mbarrier.init");
        assert_serializes(&fallback);

        // The last warp has only 16 threads and could not complete an election, so the first thread issues the copies.
        let partial = options.clone().with_launch(Launch::new(48).unwrap());
        let partial = module(&mlir_context, &kernel, &target, &partial, &schedule).unwrap().into_module();
        let [] = named_operations(&partial, "nvvm.elect.sync");
        for copy in named_operations::<6>(&partial, "nvvm.cp.async.bulk.shared.cluster.global") {
            let active = producer(copy.parent_operation().unwrap().unwrap().operand_value(0).unwrap());
            let first = producer(active.operand_value(1).unwrap());
            assert_eq!(first.name().as_str(), Ok("arith.cmpi"));
            assert_eq!(integer_constant(first.operand_value(1).unwrap()), 0);
        }

        // An older toolchain uses the same copy groups even with room for transaction barriers.
        let older = target.with_ptx_version(7, 8);
        let fallback = module(&mlir_context, &kernel, &older, &options, &schedule).unwrap().into_module();
        let [_, _, _] = named_operations(&fallback, "nvvm.cp.async.commit.group");
        let [] = named_operations(&fallback, "nvvm.mbarrier.init");
    }

    #[test]
    fn test_lowering_issue_pipeline_later_reads() {
        #[kernel(crate = "ryft_kernels")]
        fn moments(
            #[input(data_type = F32, rank = 1)] source: &Array,
            #[output(data_type = F32, shape = [256])] first: &mut Array,
            #[output(data_type = F32, shape = [256])] second: &mut Array,
        ) {
            let tiles = source.tiles([256]).pad(0.0);
            let mut total = zeros::<f32>([256]);
            let mut squares = zeros::<f32>([256]);
            for index in 0..5 {
                let tile = tiles.load([index]);
                total += tile;
                squares += tile * tile;
            }
            first.store(total);
            second.store(squares);
        }

        let definition = moments::definition(&ArrayType::new_static(DataType::F32, [5 * 256])).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let lowered = module(&context, &kernel, &target, &Options::default(), &schedule).unwrap().into_module();

        // The product reads the tile only after the barrier that publishes the first total. The refill of the tile must
        // therefore also wait for the barrier of the second total.
        let [wait] = named_operations(&lowered, "nvvm.mbarrier.try_wait.parity");
        let body = wait.parent_block().unwrap().unwrap();
        let names = body
            .operations_after(&wait)
            .unwrap()
            .map(|operation| operation.unwrap().name().as_str().unwrap().to_owned());
        let names = names.filter(|name| ["gpu.barrier", "scf.for", "scf.yield"].contains(&name.as_str()));
        assert_eq!(names.collect::<Vec<_>>(), ["scf.for", "gpu.barrier", "scf.for", "gpu.barrier", "scf.yield"]);
        assert_serializes(&lowered);
    }

    #[test]
    fn test_lowering_issue_pipeline_unread() {
        // Neither body has a barrier that always runs. The barriers of the nested loop never run, because it is empty.
        for nested in [false, true] {
            let source = ArrayType::new_static(DataType::F32, [5 * 256]);
            let output = ArrayType::new_static(DataType::F32, [256]);
            let parameters = vec![
                KernelParameter::whole_array(source, KernelParameterAccess::ReadOnly).unwrap(),
                KernelParameter::whole_array(output, KernelParameterAccess::ReadWrite).unwrap(),
            ];
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                references[0].context().for_loop(0..5, None, references.clone(), |index, state| {
                    let body = index.context();
                    body.tile_load(&state[0], [256], std::slice::from_ref(&index), None::<f32>)?;
                    if nested {
                        body.for_loop(0..0, None, vec![state[1].clone()], |index, state| {
                            state[0].write(&index.context().zeros::<f32>([256])?)?;
                            Ok(state)
                        })?;
                    }

                    Ok(state)
                })?;

                Ok(())
            })
            .unwrap();

            // Every thread must have finished its wait before the next refill.
            let kernel = definition.verify().unwrap();
            let context = Context::new();
            let target = Target::new(9, 0).unwrap();
            let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
            let lowered = module(&context, &kernel, &target, &Options::default(), &schedule).unwrap().into_module();
            let [wait] = named_operations(&lowered, "nvvm.mbarrier.try_wait.parity");
            let following = wait.parent_block().unwrap().unwrap().operations_after(&wait).unwrap();
            let following = following.map(|operation| operation.unwrap().name().as_str().unwrap().to_owned());
            assert_eq!(following.filter(|name| name == "gpu.barrier").count(), 1);

            // The storage of the transaction barriers is only free after every thread has met the issuer again.
            let [_, _, invalidation] = named_operations(&lowered, "nvvm.mbarrier.inval");
            let guard = invalidation.parent_operation().unwrap().unwrap();
            let mut following = guard.parent_block().unwrap().unwrap().operations_after(&guard).unwrap();
            assert_eq!(following.next().unwrap().unwrap().name().as_str(), Ok("gpu.barrier"));
            assert_serializes(&lowered);
        }
    }

    #[test]
    fn test_lowering_issue_pipeline_cluster_store() {
        #[kernel(crate = "ryft_kernels")]
        fn copy(
            #[input(data_type = F32, rank = 1)] source: &Array,
            #[output(data_type = F32, shape = [128])] output: &mut Array,
        ) {
            let tiles = source.tiles([128]).pad(0.0);
            output.store(zeros::<f32>([128]));
            for index in 0..5 {
                output.store(tiles.load([index]));
            }
        }

        #[kernel(crate = "ryft_kernels")]
        fn copy_nested(
            #[input(data_type = F32, rank = 1)] source: &Array,
            #[output(data_type = F32, shape = [128])] output: &mut Array,
        ) {
            let tiles = source.tiles([128]).pad(0.0);
            output.store(zeros::<f32>([128]));
            for index in 0..5 {
                let tile = tiles.load([index]);
                for _step in 0..2 {
                    output.store(tile);
                }
            }
        }

        let source = ArrayType::new_static(DataType::F32, [5 * 128]);
        let definitions = [(copy::definition(&source).unwrap(), 1), (copy_nested::definition(&source).unwrap(), 2)];
        for (definition, count) in definitions {
            let kernel = definition.verify().unwrap();
            let context = Context::new();
            let target = Target::new(10, 0).unwrap();
            let launch = Launch::new(32).unwrap().with_blocks_per_cluster(2).unwrap();
            let options = Options::default().with_launch(launch);
            let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
            let lowered = module(&context, &kernel, &target, &options, &schedule).unwrap().into_module();

            // A write through a reference keeps its cluster barrier inside its own loop, even if that loop is nested.
            // The wait for a tile does not add one. Before a nested loop, both blocks also meet after the tile is
            // copied out of the ring.
            let [_] = named_operations(&lowered, "nvvm.mbarrier.try_wait.parity");
            let mut joins = operations(&lowered);
            joins.retain(|operation| operation.name().as_str() == Ok("nvvm.cluster.wait"));
            joins.retain(|join| join.parent_operation().unwrap().unwrap().name().as_str() == Ok("scf.for"));
            assert_eq!(joins.len(), count);

            // Both blocks also meet after they have retired the transaction barriers.
            let mut events = operations(&lowered)
                .into_iter()
                .rev()
                .map(|operation| operation.name().as_str().unwrap().to_owned())
                .take_while(|name| name != "nvvm.mbarrier.inval")
                .filter(|name| matches!(name.as_str(), "gpu.barrier" | "nvvm.cluster.wait"))
                .collect::<Vec<_>>();
            events.reverse();
            assert_eq!(events, ["gpu.barrier", "nvvm.cluster.wait"]);
            assert_serializes(&lowered);
        }
    }

    #[test]
    fn test_lowering_record_refill() {
        #[kernel(crate = "ryft_kernels")]
        fn scale(
            #[input(data_type = F32, rank = 1)] factors: &Array,
            #[input(data_type = F32, rank = 1)] source: &Array,
            #[output(data_type = F32, shape = [128])] output: &mut Array,
        ) {
            let tiles = source.tiles([128]).pad(0.0);
            let scales = scratch_aligned::<f32>([128], 16);
            factors.copy_to(scales).wait();
            let mut total = zeros::<f32>([128]);
            for index in 0..5 {
                total += tiles.load([index]) * scales.load();
            }
            output.store(total);
        }

        // Only the first block records the multicast copy. The record of the loop therefore starts at a different
        // position in each block, and the refill must repeat the events of the same block.
        let factors = &ArrayType::new_static(DataType::F32, [128]);
        let definition = scale::definition(factors, &ArrayType::new_static(DataType::F32, [5 * 128])).unwrap();
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let launch = Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap();
        let options = Options::default().with_tma(true).with_launch(launch);
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(2).unwrap());
        let lowered = module(&context, &kernel, &target, &options, &schedule).unwrap().into_module();
        let [_] = named_operations(&lowered, "nvvm.cp.async.bulk.tensor.shared.cluster.global");
        let [_, _, _] = named_operations(&lowered, "nvvm.mbarrier.init");
        assert_serializes(&lowered);
    }

    #[test]
    fn test_lowering_issue_pipeline_runtime_start() {
        let (definition, options) = runtime_start_definition();
        let kernel = definition.verify().unwrap();
        let launch = options.launch().unwrap();
        let schedule = KernelSchedule::default();
        let context = Context::new();
        let target = Target::new(10, 0).unwrap();
        let lowered = module(&context, &kernel, &target, &options, &schedule).unwrap();
        let bytes = lowered.shared_memory_bytes();
        let lowered = lowered.into_module();
        let [_, _, _] = named_operations(&lowered, "nvvm.cp.async.bulk.shared.cluster.global");
        let [wait] = named_operations(&lowered, "nvvm.mbarrier.try_wait.parity");
        let phase = wait.operand_value(1).unwrap();
        let loop_operation = operations(&lowered)
            .into_iter()
            .find(|operation| {
                operation.name().as_str() == Ok("scf.for")
                    && operation.operand_value(0).unwrap().r#type().unwrap()
                        == context.signless_integer_type(64).as_ref()
            })
            .unwrap();
        let start = loop_operation.operand_value(0).unwrap();
        let end = loop_operation.operand_value(1).unwrap();
        let body = loop_operation.region(0).unwrap().blocks().unwrap().next().unwrap().unwrap();

        // The counter starts from an immutable parameter. No thread needs to publish a shared snapshot.
        let read = producer(producer(start).operand_value(0).unwrap());
        let load = operations(&lowered)
            .into_iter()
            .find(|operation| {
                operation.name().as_str() == Ok("memref.load") && operation.parent_operation().unwrap() == Some(read)
            })
            .unwrap();
        assert!(!is_shared(load.operand_value(0).unwrap()));

        // A private ring needs no cluster join at all, even when the blocks retire their transaction barriers.
        let events = operations(&lowered)
            .into_iter()
            .skip_while(|operation| operation.name().as_str() != Ok("nvvm.mbarrier.init"))
            .filter_map(|operation| match operation.name().as_str().unwrap() {
                "gpu.barrier" => Some("block"),
                "nvvm.cluster.wait" => Some("cluster"),
                "nvvm.mbarrier.inval" => Some("invalidate"),
                _ => None,
            })
            .take(8)
            .collect::<Vec<_>>();
        assert_eq!(events, ["block", "block", "block", "invalidate", "invalidate", "invalidate", "block", "block"]);

        // Only the last of the two output stores joins both blocks.
        let joins = operations(&lowered)
            .into_iter()
            .rev()
            .take_while(|operation| operation.name().as_str() != Ok("memref.store"))
            .filter(|operation| operation.name().as_str() == Ok("nvvm.cluster.wait"));
        assert_eq!(joins.count(), 1);

        let counter = body.argument(0).unwrap().as_ref();
        for (first, last) in [(1, 8), (5, 10), (10, 10), (11, 11), (u32::MAX as usize, u32::MAX as usize)] {
            assert_eq!(evaluate(end, vec![(start, first)]), last);
            for step in first..last {
                assert_eq!(evaluate(phase, vec![(start, first), (counter, step)]), (step - first) / 3 % 2);
            }
        }
        assert_serializes(&lowered);

        // Losing one barrier must never put pending ordinary copy groups across a cluster publication.
        let smaller = schedule.with_maximum_scratch_bytes(bytes - 1);
        let error = module(&context, &kernel, &target, &options, &smaller).err().unwrap();
        assert!(matches!(
            error.into_cause(),
            Error::Unsupported { operation: "tile_load", reason }
                if reason == "the requested load needs a stable source, a known future address and a complete aligned \
                    tile",
        ));
        let options = Options::default().with_launch(launch);
        let smaller = smaller.with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        let fallback = module(&context, &kernel, &target, &options, &smaller).unwrap().into_module();
        let [] = named_operations(&fallback, "nvvm.cp.async.commit.group");
        let [] = named_operations(&fallback, "nvvm.mbarrier.init");
        assert_serializes(&fallback);
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_issue_pipeline_runtime_start_gpu() {
        let session = gpu_session();
        let (definition, options) = runtime_start_definition();
        let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
            Compiler,
            Target::new(10, 0).unwrap(),
            options,
            KernelSchedule::new(),
            MosaicGpuCustomCallAdapter,
            1,
        )
        .unwrap();

        // The first run wraps the ring twice. One or two remaining tiles and empty ranges do not fill the ring.
        let source = Array::vector((1..=10 * 128).map(|i| i as f32).collect()).unwrap();
        for first in [1u32, 5, 8, 9, 10, 11, u32::MAX] {
            let inputs = [source.clone(), Array::scalar(first).unwrap()];
            let expected = definition.interpret(inputs.to_vec(), 1).unwrap();
            let actual = run_gpu_kernel_outputs(&session, &definition, binding.clone(), &inputs);
            assert_eq!(actual, [expected[0].logical_bytes(), expected[1].logical_bytes()], "start = {first}");
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_issue_pipeline_rounding_gpu() {
        #[kernel(crate = "ryft_kernels", extension = GpuOperation)]
        fn products<T: ArrayElement>(
            #[input(data_type = F32, rank = 1)] x: &Array,
            #[input(data_type = F32, rank = 1)] w: &Array,
            #[output(data_type = F32, shape = [256])] output: &mut Array,
        ) {
            let left = x.tiles([256]).pad(0.0);
            let right = w.tiles([256]).pad(0.0);
            let mut total = zeros::<f32>([256]);
            for index in 0..3 {
                total += (left.load([index]) * right.load([index])) as T as f32;
            }
            output.store(total);
        }

        // The total differs if the device fuses the multiplication with the addition or skips a conversion.
        let left = (0..3 * 256).map(|index| 1.0 + index as f32 / 769.0).collect::<Vec<_>>();
        let right = (0..3 * 256).map(|index| 2.0 - index as f32 / 1021.0).collect::<Vec<_>>();
        let total = |update: fn(f32, f32, f32) -> f32| {
            let element = |index: usize| {
                (0..3).fold(0.0, |total, tile| update(total, left[256 * tile + index], right[256 * tile + index]))
            };

            (0..256).map(element).collect::<Vec<f32>>()
        };

        let exact = total(|total, left, right| total + left * right);
        assert_ne!(exact, total(|total, left, right| left.mul_add(right, total)));

        let r#type = &ArrayType::new_static(DataType::F32, [3 * 256]);
        let cases = [
            (products::definition::<f32>(r#type, r#type), exact.clone()),
            (
                products::definition::<f16>(r#type, r#type),
                total(|total, left, right| total + f16::from_f32(left * right).to_f32()),
            ),
            (
                products::definition::<bf16>(r#type, r#type),
                total(|total, left, right| total + bf16::from_f32(left * right).to_f32()),
            ),
        ];
        assert_ne!(cases[1].1, exact);
        assert_ne!(cases[2].1, exact);

        let session = gpu_session();
        let inputs = [Array::vector(left).unwrap(), Array::vector(right).unwrap()];
        for (index, (definition, expected)) in cases.into_iter().enumerate() {
            let definition = definition.unwrap();
            for stages in [1, 2] {
                let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                    Compiler,
                    Target::new(10, 0).unwrap(),
                    Options::default(),
                    KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(stages).unwrap()),
                    MosaicGpuCustomCallAdapter,
                    1,
                )
                .unwrap();
                let actual = run_gpu_kernel(&session, &definition, binding, &inputs);
                let expected = Array::vector(expected.clone()).unwrap();
                assert_eq!(actual, expected.logical_bytes(), "case {index}, {stages} stages");
            }
        }
    }

    #[test]
    fn test_lowering_issue_pipeline_shared_tiles() {
        for data_type in [DataType::I8, DataType::BF16, DataType::F32] {
            let (definition, options, schedule) = shared_tiles_definition(data_type);
            let kernel = definition.verify().unwrap();
            let target = Target::new(9, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
            let context = Context::new();
            let module = module(&context, &kernel, &target, &options, &schedule).unwrap().into_module();

            // Both blocks meet after the initialization and before each refill. Each of the two blocks then copies one
            // half of the shared tiles, while its barrier expects the bytes of all three complete tiles.
            let bytes = TILE[0] * TILE[1] * data_type.bit_width() / 8;
            let issue = ["arrive", "tensor to both blocks", "tensor", "bulk to both blocks"];
            let mut expected = vec!["initialize", "initialize", "block", "cluster"];
            expected.extend(issue);
            expected.extend(["block", "cluster"]);
            expected.extend(issue);
            expected.extend(["wait at cluster scope", "block"]);

            let mut events = Vec::new();
            let operations = operations(&module);
            let first = operations.iter().position(|operation| operation.name().as_str() == Ok("nvvm.mbarrier.init"));
            for operation in &operations[first.unwrap()..] {
                let event = match (operation.name().as_str().unwrap(), operation.operand_count()) {
                    ("nvvm.mbarrier.init", _) => "initialize",
                    ("nvgpu.mbarrier.arrive.expect_tx" | "nvvm.mbarrier.arrive.expect_tx", _) => {
                        assert_eq!(integer_constant(operation.operand_value(1).unwrap()), 3 * bytes as i64);
                        "arrive"
                    }
                    ("gpu.barrier", _) => "block",
                    ("nvvm.cluster.wait", _) => "cluster",
                    ("nvvm.mbarrier.try_wait.parity", _) => "wait",
                    ("llvm.call_intrinsic", _) => {
                        assert_eq!(
                            operation.string_attribute("intrin").unwrap().string().as_str(),
                            Ok("llvm.nvvm.mbarrier.try.wait.parity.scope.cluster.space.cta"),
                        );
                        "wait at cluster scope"
                    }
                    ("nvvm.cp.async.bulk.tensor.shared.cluster.global", 6) => "tensor",
                    ("nvvm.cp.async.bulk.tensor.shared.cluster.global", 7) => "tensor to both blocks",
                    ("nvvm.cp.async.bulk.shared.cluster.global", 4) => "bulk",
                    ("nvvm.cp.async.bulk.shared.cluster.global", 5) => {
                        assert_eq!(integer_constant(operation.operand_value(3).unwrap()), bytes as i64 / 2);
                        "bulk to both blocks"
                    }
                    _ => continue,
                };
                events.push(event);
            }
            assert_eq!(events[..expected.len()], expected);

            // All threads fence before the blocks meet, so the first thread issues the copies without an election.
            let [] = named_operations(&module, "nvvm.elect.sync");

            // Each block only waits for its own barrier, so both meet once more before they exit.
            assert_eq!(events[events.len() - 2..], ["block", "cluster"]);
            assert_serializes(&module);
        }
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_issue_pipeline_shared_tiles_gpu() {
        let session = gpu_session();
        for data_type in [DataType::I8, DataType::BF16, DataType::F32] {
            let (definition, options, schedule) = shared_tiles_definition(data_type);
            let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
                Compiler,
                Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap(),
                options,
                schedule,
                MosaicGpuCustomCallAdapter,
                1,
            )
            .unwrap();

            // Small integers make the sums exact. Their period differs from the extents of the tiles.
            let inputs = definition.operation().input_types().into_iter().take(3).enumerate().map(|(input, r#type)| {
                let [rows, columns] = r#type.as_array_type().unwrap().static_dimensions().unwrap()[..] else {
                    unreachable!()
                };
                let element = |index| ((index * (5 + input) + index / columns) % 11) as f32 - 5.0;
                let array = Array::matrix(rows, columns, (0..rows * columns).map(element).collect()).unwrap();
                array.convert_element_type(data_type).unwrap()
            });
            let inputs = inputs.collect::<Vec<_>>();
            let expected = definition.interpret(inputs.clone(), 1).unwrap();
            for run in 0..20 {
                let actual = run_gpu_kernel_outputs(&session, &definition, binding.clone(), &inputs);
                assert!(actual == [expected[0].logical_bytes()], "wrong output for `{data_type}` in run {run}");
            }
        }
    }

    #[test]
    fn test_lowering_issue_pipeline_scaled_tiles() {
        let context = Context::new();
        let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(96 * 1024).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new().with_pipeline_stages(NonZeroUsize::new(3).unwrap());
        for (elements, left, right, scales, blocks) in [
            (DataType::F8E4M3FN, [128, 32], [32, 256], DataType::F8E8M0FNU, 1),
            (DataType::F8E4M3FN, [128, 128], [128, 32], DataType::F8E8M0FNU, 4),
            (DataType::U8, [128, 64], [32, 64], DataType::F8E4M3FN, 8),
        ] {
            let channels = if elements == DataType::U8 { right[0] } else { right[1] };
            let tiles = [(elements, left), (elements, right), (scales, [128, blocks]), (scales, [channels, blocks])];
            let parameters = tiles
                .iter()
                .map(|&(data_type, [rows, columns])| {
                    let source = ArrayType::new_static(data_type, [3 * rows, columns]);
                    KernelParameter::whole_array(source, KernelParameterAccess::ReadOnly).unwrap()
                })
                .collect();
            let call = KernelCallOperation::new(Grid::empty(), parameters).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                context.for_loop(0..3, None, references.clone(), |index, state| {
                    let body = index.context();
                    let indices = [index.clone(), body.scalar::<i64>(0)?];
                    for (source, (_, shape)) in state.iter().zip(tiles) {
                        body.tile_load(source, shape, &indices, None::<u8>)?;
                    }
                    Ok(state)
                })?;
                Ok(())
            })
            .unwrap();
            let kernel = definition.verify().unwrap();

            // Each scale tile is a single aligned interval even though its rows are narrower than 16 bytes.
            let lowered = module(&context, &kernel, &target, &options, &schedule).unwrap();
            let bytes = lowered.shared_memory_bytes();
            let bulk = lowered.into_module();
            let copies = named_operations::<12>(&bulk, "nvvm.cp.async.bulk.shared.cluster.global");
            let sizes = copies.map(|copy| integer_constant(copy.operand_value(3).unwrap()));
            assert_eq!(sizes.as_slice(), tiles.map(|(_, [rows, columns])| (rows * columns) as i64).repeat(3));
            assert_serializes(&bulk);

            let schedule = schedule.with_maximum_scratch_bytes(bytes - 1);
            let ordinary = module(&context, &kernel, &target, &options, &schedule).unwrap().into_module();

            // A one-byte row has no ordinary transfer. Dropping the scale rings leaves room for the remaining
            // bulk transfers and their barriers.
            if blocks == 1 {
                let copies = named_operations::<6>(&ordinary, "nvvm.cp.async.bulk.shared.cluster.global");
                let sizes = copies.map(|copy| integer_constant(copy.operand_value(3).unwrap()));
                assert_eq!(sizes.as_slice(), [128 * 32, 32 * 256].repeat(3));
                assert_serializes(&ordinary);
                continue;
            }

            // Otherwise the element tiles still use full vectors, while each scale row occupies its own transfer.
            let copies = named_operations::<12>(&ordinary, "nvgpu.device_async_copy");
            let widths = copies.map(|copy| copy.integer_attribute(DST_ELEMENTS_ATTRIBUTE).unwrap().signless_value());
            assert_eq!(widths.as_slice(), [16, 16, blocks as i64, blocks as i64].repeat(3));
            let [_, _, _] = named_operations(&ordinary, "nvvm.cp.async.commit.group");
            assert_serializes(&ordinary);
        }
    }

    #[test]
    fn test_lowering_bulk_store() {
        /// Batching can place the same result in a contiguous row or an interleaved column.
        #[kernel(crate = "ryft_kernels")]
        fn copy<const PREFIX: usize>(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[output(data_type = F32, shape = [input.shape()[0]])] output: &mut Array,
        ) {
            #[specialize]
            if PREFIX > 0 {
                output.slice([0..PREFIX]).store(input.slice([0..PREFIX]).load());
            }
            output.store(input.load());
        }

        let context = Context::new();
        let input = ArrayType::new_static(DataType::F32, [8192]);
        let copy = copy::definition::<0>(&input).unwrap();
        let rows = copy.batched(2, &[Some(0), Some(0)], 10).unwrap();
        let columns = copy.batched(2, &[Some(0), Some(1)], 10).unwrap();
        let full = lower_module(&context, &rows);
        assert_eq!(bulk_store_events(&full), ["barrier", "fence", "barrier", "store", "commit", "wait", "barrier"]);
        assert_serializes(&full);

        let older = Target::new(9, 0).unwrap().with_ptx_version(7, 8);
        assert!(plan_bulk_stores(&rows.verify().unwrap(), &older, Launch::new(32).unwrap()).is_empty());

        let strided = lower_module(&context, &columns);
        let [] = named_operations(&strided, "nvvm.cp.async.bulk.global.shared.cta");
        let small = copy::definition::<0>(&ArrayType::new_static(DataType::F32, [4096])).unwrap();
        let [] = named_operations(&lower_module(&context, &small), "nvvm.cp.async.bulk.global.shared.cta");

        // An ordinary store through a subview must stay ordered with the following whole-window store.
        let mixed = copy::definition::<1>(&input).unwrap();
        let [] = named_operations(&lower_module(&context, &mixed), "nvvm.cp.async.bulk.global.shared.cta");
    }

    #[test]
    fn test_lowering_bulk_store_pair() {
        let context = Context::new();
        let definition = bulk_store_pair_definition();
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap().with_maximum_shared_memory_bytes(64 * 1024).unwrap();
        let module = Compiler.module(&context, &kernel, &target, &Options::default(), &KernelSchedule::new()).unwrap();

        // The first issuer drains both writes before any thread can reuse either source.
        let stores = named_operations::<4>(&module, "nvvm.cp.async.bulk.global.shared.cta");
        assert_eq!(stores[0].parent_operation().unwrap(), stores[1].parent_operation().unwrap());

        // Find the shared address of the snapshot of each input. The two inputs occupy the first two native buffers.
        let snapshots = operations(&module)
            .into_iter()
            .filter(|operation| {
                operation.name().as_str() == Ok("memref.store") && is_shared(operation.operand_value(1).unwrap())
            })
            .map(|store| {
                let read = producer(store.operand_value(0).unwrap());
                let load = operations(&module)
                    .into_iter()
                    .find(|operation| {
                        operation.name().as_str() == Ok("memref.load")
                            && operation.parent_operation().unwrap() == Some(read)
                    })
                    .unwrap();
                let address = evaluate(store.operand_value(1).unwrap(), vec![]);
                (address, global_slot(load.operand_value(0).unwrap()))
            })
            .collect::<HashMap<_, _>>();
        assert_eq!(snapshots, HashMap::from([(0, 0), (32 * 1024, 1)]));

        // Each output receives the input that the kernel stores there and starts at its first element.
        let pairs = stores.map(|store| {
            let destination = producer(producer(store.operand_value(0).unwrap()).operand_value(0).unwrap());
            let address = producer(destination.operand_value(0).unwrap());
            assert_eq!(address.name().as_str(), Ok("arith.addi"));
            assert_eq!(evaluate(address.operand_value(1).unwrap(), vec![]), 0);
            let output = producer(address.operand_value(0).unwrap()).operand_value(0).unwrap();
            (snapshots[&evaluate(store.operand_value(1).unwrap(), vec![])], global_slot(output))
        });
        assert_eq!(pairs, [(0, 2), (1, 3), (0, 4), (1, 5)]);

        let pair = ["fence", "barrier", "store", "store", "commit", "wait", "barrier"];
        let single = ["fence", "barrier", "store", "commit", "wait", "barrier"];
        let expected = [&["barrier", "barrier"][..], &pair, &single, &single, &["barrier"]].concat();
        assert_eq!(bulk_store_events(&module), expected);
        assert_serializes(&module);
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 10.0 and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_bulk_store_pair_gpu() {
        let session = gpu_session();
        let definition = bulk_store_pair_definition();
        let binding = KernelCompilerBinding::new_with_extensions::<_, _, GpuOperation>(
            Compiler,
            Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(64 * 1024).unwrap(),
            Options::default(),
            KernelSchedule::new(),
            MosaicGpuCustomCallAdapter,
            1,
        )
        .unwrap();

        let inputs = [0, 8192].map(|start| Array::vector((start..start + 8192).map(|i| i as f32).collect()).unwrap());
        let outputs = run_gpu_kernel_outputs(&session, &definition, binding, &inputs);
        assert_eq!(outputs.len(), 5);
        for (output, source) in outputs.iter().zip([0, 1, 0, 1, 0]) {
            let expected = inputs[source].logical_bytes();
            assert_eq!(output.len(), expected.len());
            assert_eq!(output.iter().zip(expected).position(|(&a, b)| a != b), None);
        }
    }

    #[test]
    fn test_lowering_bulk_store_add() {
        /// Each replica atomically adds the same tile once at entry and performs any remaining updates in a loop.
        #[kernel(crate = "ryft_kernels", grid(replica = 2))]
        fn sum<T: ArrayElement, const UPDATES: usize>(
            #[input(data_type = T, rank = 2)] input: &Array,
            #[inout(data_type = T, rank = 2)] output: &mut Array,
        ) {
            let tile = input.load();
            let totals = output.tiles([input.shape()[0], input.shape()[1]]);
            totals.atomic_accumulate([0u32, 0u32], tile);

            #[specialize]
            if UPDATES > 1 {
                let mut i = 1u32;
                #[bound(UPDATES)]
                while i < scalar::<u32>(UPDATES) {
                    totals.atomic_accumulate([0u32, 0u32], tile);
                    i += 1u32;
                }
            }
        }

        let context = Context::new();
        let array = ArrayType::new_static(DataType::U32, [16, 128]);
        let definition = sum::definition::<u32, 1>(&array, &array).unwrap();
        let single = lower_module(&context, &definition);
        let [launch] = named_operations(&single, "gpu.launch");
        assert_eq!(integer_constant(launch.operand_value(7).unwrap()), 8 * 1024);
        let [storage] = named_operations(&single, "memref.global");
        assert_eq!(storage.integer_attribute("alignment").unwrap().signless_value(), 128);
        let [reduction] = named_operations(&single, "llvm.call_intrinsic");
        assert_eq!(
            reduction.string_attribute("intrin").unwrap().string().as_str(),
            Ok("llvm.nvvm.cp.async.bulk.tensor.reduce.tile.2d"),
        );
        assert_eq!(integer_constant(reduction.operand_value(5).unwrap()), 0);
        let [] = named_operations(&single, "llvm.atomicrmw");
        assert_serializes(&single);

        let older = Target::new(9, 0).unwrap().with_ptx_version(7, 8);
        let kernel = definition.verify().unwrap();
        let plan = Plan::new(&kernel, &older, &Options::default(), &KernelSchedule::default()).unwrap();
        assert!(plan.bulk_stores.is_empty());

        // The update inside the loop also disqualifies the one in the entry region.
        let repeated = lower_module(&context, &sum::definition::<u32, 3>(&array, &array).unwrap());
        let [] = named_operations(&repeated, "llvm.call_intrinsic");
        let [_, _] = named_operations(&repeated, "llvm.atomicrmw");

        /// Atomically adds a full tile to a view that excludes the first row of the output.
        #[kernel(crate = "ryft_kernels")]
        fn clipped(
            #[input(data_type = U32, rank = 2)] input: &Array,
            #[inout(data_type = U32, rank = 2)] output: &mut Array,
        ) {
            let totals = output.slice([1..16, ..]).tiles([16, 128]);
            totals.atomic_accumulate([0u32, 0u32], input.load());
        }

        let floats = ArrayType::new_static(DataType::F32, [16, 128]);
        let small = ArrayType::new_static(DataType::U32, [1, 4]);
        for definition in [
            sum::definition::<u32, 1>(&small, &small).unwrap(),
            sum::definition::<f32, 1>(&floats, &floats).unwrap(),
            clipped::definition(&array, &array).unwrap(),
        ] {
            let fallback = lower_module(&context, &definition);
            let [] = named_operations(&fallback, "llvm.call_intrinsic");
            let [_] = named_operations(&fallback, "llvm.atomicrmw");
        }
    }

    #[test]
    fn test_lowering_store_product() {
        /// Scales the rows of a product whose output tile has four slabs.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(column = 2))]
        fn scaled<const ROWS: usize>(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2, block = [64, 256], index = [0, column])] right: &Array,
            #[input(data_type = F32, rank = 2)] rows: &Array,
            #[output(data_type = BF16, shape = [ROWS, 512], block = [ROWS, 256], index = [0, column])]
            output: &mut Array,
        ) {
            output.store((tmem_matmul(left.load(), right.load()) * rows.load()) as bf16);
        }

        /// Stores the same product and then copies one element.
        #[kernel(crate = "ryft_kernels", extension = GpuOperation, grid(column = 2))]
        fn followed(
            #[input(data_type = BF16, rank = 2)] left: &Array,
            #[input(data_type = BF16, rank = 2, block = [64, 256], index = [0, column])] right: &Array,
            #[input(data_type = F32, rank = 2)] rows: &Array,
            #[input(data_type = F32, rank = 2, block = [1, 1], index = [0, column])] element: &Array,
            #[output(data_type = BF16, shape = [256, 512], block = [256, 256], index = [0, column])] output: &mut Array,
            #[output(data_type = F32, shape = [1, 2], block = [1, 1], index = [0, column])] copy: &mut Array,
        ) {
            output.store((tmem_matmul(left.load(), right.load()) * rows.load()) as bf16);
            copy.store(element.load());
        }

        for blocks in [1, 2, 4] {
            let height = if blocks == 1 { 128 } else { 256 };
            let left = ArrayType::new_static(DataType::BF16, [height, 64]);
            let right = ArrayType::new_static(DataType::BF16, [64, 512]);
            let rows = ArrayType::new_static(DataType::F32, [height, 1]);
            let definition = match blocks {
                1 => scaled::definition::<128>(&left, &right, &rows),
                _ => scaled::definition::<256>(&left, &right, &rows),
            }
            .unwrap();
            let target = Target::new(10, 0).unwrap().with_maximum_shared_memory_bytes(227 * 1024).unwrap();
            let context = Context::new();
            let kernel = definition.verify().unwrap();
            let options = Options::default()
                .with_launch(Launch::new(128).unwrap().with_blocks_per_cluster(blocks).unwrap())
                .with_tma(true);
            let module = Compiler.module(&context, &kernel, &target, &options, &KernelSchedule::new()).unwrap();

            // Later operations initialize the same slots again, so each barrier has to be invalidated before that.
            let mut barriers = BTreeMap::<_, Vec<_>>::new();
            for operation in operations(&module) {
                let name = operation.name();
                if let Ok(name @ ("nvvm.mbarrier.init" | "nvvm.mbarrier.inval")) = name.as_str() {
                    let slot = evaluate(operation.operand_value(0).unwrap(), vec![]);
                    barriers.entry(slot).or_default().push(name.to_owned());
                }
            }

            assert!(!barriers.is_empty());
            for changes in barriers.values() {
                assert_eq!(*changes, ["nvvm.mbarrier.init", "nvvm.mbarrier.inval"].repeat(changes.len() / 2));
            }

            // The third and fourth slab wait until the transfer two slabs earlier has read their slot. The last wait
            // covers the global writes.
            let mut sequence = operations(&module)
                .into_iter()
                .filter_map(|operation| match operation.name().as_str().unwrap() {
                    "nvvm.tcgen05.ld" => Some("load"),
                    "nvvm.fence.proxy" => Some("fence"),
                    "gpu.barrier" => Some("barrier"),
                    "nvvm.cp.async.bulk.tensor.global.shared.cta" => Some("store"),
                    "nvvm.cp.async.bulk.commit.group" => Some("commit"),
                    "nvvm.cp.async.bulk.wait_group" => {
                        let remaining = operation.integer_attribute("group").unwrap().signless_value();
                        match (remaining, operation.has_attribute("read")) {
                            (1, true) => Some("wait for reads"),
                            (0, false) => Some("wait for writes"),
                            _ => panic!("unexpected wait"),
                        }
                    }
                    _ => None,
                })
                .skip_while(|event| *event != "load")
                .collect::<Vec<_>>();
            let slab = ["load", "fence", "barrier", "store", "commit"];
            let reused = ["load", "wait for reads", "barrier", "fence", "barrier", "store", "commit"];
            let expected = [&slab[..], &slab, &reused, &reused, &["wait for writes", "barrier"]].concat();
            sequence.truncate(expected.len());
            assert_eq!(sequence, expected);

            // Each thread scales its row before the conversion and writes it in sectors of 16 bytes.
            for conversion in named_operations::<4>(&module, "arith.truncf") {
                assert_eq!(conversion.result_type(0).unwrap().to_string(), "vector<64xbf16>");
                assert_eq!(producer(conversion.operand_value(0).unwrap()).name().as_str(), Ok("arith.mulf"));
            }
            let sectors = operations(&module).into_iter().filter(|operation| {
                operation.name().as_str() == Ok("llvm.store")
                    && producer(operation.operand_value(0).unwrap()).name().as_str() == Ok("vector.shuffle")
            });
            assert_eq!(sectors.count(), 4 * 128 / 16);

            // The transfers alternate between the slots and advance by one swizzle group of 64 columns.
            let stores = named_operations::<4>(&module, "nvvm.cp.async.bulk.tensor.global.shared.cta");
            let slots = stores.map(|store| {
                let address = producer(producer(store.operand_value(1).unwrap()).operand_value(0).unwrap());
                if address.name().as_str() == Ok("arith.addi") {
                    integer_constant(address.operand_value(1).unwrap())
                } else {
                    0
                }
            });
            let columns = stores.map(|store| {
                let group = producer(producer(store.operand_value(4).unwrap()).operand_value(0).unwrap());
                integer_constant(producer(group.operand_value(0).unwrap()).operand_value(1).unwrap())
            });
            assert_eq!(slots, [0, 128 * 128, 0, 128 * 128]);
            assert_eq!(columns, [0, 64, 128, 192]);

            if blocks == 2 {
                // Neither the release nor the end of the launch joins the blocks. Only the end of the program does.
                let waits = operations(&module)
                    .into_iter()
                    .skip_while(|operation| operation.name().as_str() != Ok("nvvm.tcgen05.dealloc"))
                    .filter(|operation| operation.name().as_str() == Ok("nvvm.cluster.wait"));
                assert_eq!(waits.count(), 1);
            }

            if blocks == 4 {
                // Both pairs share a cluster. Each pair stores a different column window, starting its rows at
                // 0 and 128 again even for physical blocks 2 and 3.
                let [launch] = named_operations(&module, "gpu.launch");
                assert_eq!(integer_constant(launch.operand_value(1).unwrap()), 4);
                let cast = producer(stores[0].operand_value(3).unwrap());
                let row = producer(cast.operand_value(0).unwrap());
                assert_eq!(row.name().as_str(), Ok("arith.divui"));
                assert_eq!(integer_constant(row.operand_value(1).unwrap()), 512);
                let window = producer(row.operand_value(0).unwrap());
                let offset = producer(window.operand_value(1).unwrap());
                assert_eq!(offset.name().as_str(), Ok("arith.muli"));
                assert_eq!(integer_constant(offset.operand_value(1).unwrap()), 128 * 512);
                let rank = producer(offset.operand_value(0).unwrap());
                assert_eq!(rank.name().as_str(), Ok("arith.remui"));
                assert_eq!(rank.operand_value(0).unwrap().cast::<BlockArgumentRef>().unwrap().argument_index(), 0);
                assert_eq!(integer_constant(rank.operand_value(1).unwrap()), 2);
            }

            assert_serializes(&module);

            // A persistent worker keeps its allocation until the final release. A single block synchronizes on
            // the store and the loop back edge. A pair uses the store's exchange for both, unless more work follows.
            let barriers = |module: &Module<'_, '_>| {
                let mut events = Vec::new();
                for operation in operations(module) {
                    match operation.name().as_str().unwrap() {
                        "nvvm.cp.async.bulk.wait_group" => events.clear(),
                        "gpu.barrier" => events.push("barrier"),
                        "nvvm.mapa" => events.push("map peer"),
                        "nvvm.cluster.wait" => events.push("cluster wait"),
                        "memref.store" => events.push("write"),
                        "nvvm.tcgen05.dealloc" => break,
                        _ => (),
                    }
                }
                events
            };
            let pair: &[_] = match blocks {
                1 => &["barrier"],
                2 => &["barrier", "cluster wait"],
                _ => &["barrier", "map peer", "barrier"],
            };
            let schedule = KernelSchedule::new().with_persistent_workers(NonZeroUsize::MIN);
            let repeated = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
            assert_eq!(barriers(&repeated), pair.repeat(if blocks == 1 { 3 } else { 2 }));
            assert_serializes(&repeated);

            if blocks == 2 {
                let element = ArrayType::new_static(DataType::F32, [1, 2]);
                let definition = followed::definition(&left, &right, &rows, &element).unwrap();
                let kernel = definition.verify().unwrap();
                let repeated = Compiler.module(&context, &kernel, &target, &options, &schedule).unwrap();
                assert_eq!(barriers(&repeated), [pair, &["write"], pair, &["write"], &pair.repeat(2)].concat());
                assert_serializes(&repeated);
            }
        }
    }

    #[test]
    fn test_lowering_bulk_store_reduce_sum() {
        /// Both replicas contribute the same tile to three successive rows of the second tile column.
        #[kernel(crate = "ryft_kernels", grid(replica = 2))]
        fn sum(
            #[input(data_type = F32, rank = 2)] input: &Array,
            #[inout(data_type = F32, rank = 2)] output: &mut Array,
        ) {
            let totals = output.tiles([16, 512]);
            let mut i = 0u32;
            #[bound(3)]
            while i < 3u32 {
                totals.reduce_sum([i, 1u32], input.load());
                i += 1u32;
            }
        }

        // Two complete updates followed by a masked one. The 512 columns require two adjacent groups.
        let context = Context::new();
        let input = ArrayType::new_static(DataType::F32, [16, 512]);
        let output = ArrayType::new_static(DataType::F32, [32, 1024]);
        let module = lower_module(&context, &sum::definition(&input, &output).unwrap());
        let [reduction] = named_operations(&module, "llvm.call_intrinsic");
        assert_eq!(
            reduction.string_attribute("intrin").unwrap().string().as_str(),
            Ok("llvm.nvvm.cp.async.bulk.tensor.reduce.tile.3d"),
        );
        let guard = reduction.parent_operation().unwrap().unwrap();
        assert_eq!(guard.name().as_str(), Ok("scf.if"));
        assert_eq!(producer(guard.operand_value(0).unwrap()).name().as_str(), Ok("arith.andi"));
        let [wait] = named_operations(&module, "nvvm.cp.async.bulk.wait_group");
        assert_eq!(wait.integer_attribute("group").unwrap().signless_value(), 0);
        let [] = named_operations(&module, "llvm.atomicrmw");
        assert_serializes(&module);

        // One partial row group requires elementwise masking for every program.
        let clipped = ArrayType::new_static(DataType::F32, [31, 1024]);
        let fallback = lower_module(&context, &sum::definition(&input, &clipped).unwrap());
        let [] = named_operations(&fallback, "llvm.call_intrinsic");
        let [] = named_operations(&fallback, "llvm.atomicrmw");
        let [addition] = named_operations(&fallback, "llvm.inline_asm");
        assert_eq!(
            addition.string_attribute("asm_string").unwrap().string().as_str(),
            Ok("atom.relaxed.gpu.global.add.f32 $0, [$1], $2;"),
        );
        assert_serializes(&fallback);
    }

    #[test]
    fn test_lowering_wait() {
        let mlir_context = Context::new();
        let module = copy_module(&mlir_context, false, |lowering, block, source, destination| {
            let token = lowering.issue_copy(
                block,
                source,
                destination,
                ValueId::new(RegionId::new(0), AtomId::new(2)),
                None,
            )?;
            lowering.current_instruction = Some(InstructionId::new(RegionId::new(0), 1));
            lowering.wait(block, token)?;

            // Three threads own a transfer each. All threads commit, wait and publish in the same order.
            let trace = lowering.synchronization[0].simulate().unwrap();
            for thread in 0..32 {
                let instructions = trace
                    .iter()
                    .filter(|(owner, _)| *owner == thread)
                    .map(|(_, instruction)| instruction.index())
                    .collect::<Vec<_>>();
                assert_eq!(instructions, if thread < 3 { &[0, 0, 1, 1][..] } else { &[0, 1, 1][..] });
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(module.verify(), Ok(true));

        let names = operations(&module)
            .into_iter()
            .map(|operation| operation.name().as_str().unwrap().to_owned())
            .filter(|name| name.starts_with("nvgpu.") || name == "gpu.barrier")
            .collect::<Vec<_>>();
        assert_eq!(
            names,
            ["nvgpu.device_async_copy", "nvgpu.device_async_create_group", "nvgpu.device_async_wait", "gpu.barrier"],
        );
    }

    #[test]
    fn test_lowering_wait_out_of_order() {
        /// Waiting for the middle token also drains its predecessor. The last token remains outstanding.
        #[kernel(crate = "ryft_kernels")]
        fn copy_three(
            #[input(data_type = F32, rank = 1)] input: &Array,
            #[output(data_type = F32, shape = [4])] output: &mut Array,
        ) {
            let a = scratch_aligned::<f32>([4], 16);
            let b = scratch_aligned::<f32>([4], 16);
            let c = scratch_aligned::<f32>([4], 16);
            let first = input.copy_to(a);
            let second = input.copy_to(b);
            let third = input.copy_to(c);
            second.wait();
            first.wait();
            let sum = a.load() + b.load();
            third.wait();
            output.store(sum + c.load());
        }

        let definition = copy_three::definition(&ArrayType::new_static(DataType::F32, [4])).unwrap();
        let verified = definition.verify().unwrap();
        let mlir_context = Context::new();
        let schedule = KernelSchedule::default().with_buffering_depth(NonZeroUsize::new(3).unwrap());
        let module = module(&mlir_context, &verified, &Target::new(9, 0).unwrap(), &Options::default(), &schedule)
            .unwrap()
            .into_module();

        let mut waits = Vec::new();
        for operation in operations(&module) {
            if operation.name().as_str() == Ok("nvgpu.device_async_wait") {
                waits.push(operation.integer_attribute(NUM_GROUPS_ATTRIBUTE).unwrap().signless_value());
            }
        }
        assert_eq!(waits, [1, 0]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_wait_tma() {
        let mlir_context = Context::new();
        let module = copy_module(&mlir_context, true, |lowering, block, source, destination| {
            let owner = ValueId::new(RegionId::new(0), AtomId::new(2));
            lowering.initialize_copies(block, &[(owner, lowering.storage[&owner].memref())])?;
            let token = lowering.issue_copy(block, source, destination, owner, None)?;
            lowering.current_instruction = Some(InstructionId::new(RegionId::new(0), 1));
            lowering.wait(block, token)?;
            lowering.block_barrier(block)?;
            lowering.retire_copies(block)?;
            lowering.synchronization[0].simulate().unwrap();
            Ok(())
        })
        .unwrap();

        let mut names = Vec::new();
        for operation in operations(&module) {
            let name = operation.name().as_str().unwrap().to_owned();
            if name == "nvvm.fence.proxy" {
                let kind = mlir_context.nvvm_proxy_kind_attribute(ProxyKind::AsyncShared).unwrap();
                let space = mlir_context.nvvm_shared_space_attribute(SharedSpace::Cta).unwrap();
                assert_eq!(operation.attribute("kind").unwrap(), Some(kind.as_ref()));
                assert_eq!(operation.attribute("space").unwrap(), Some(space.as_ref()));
                assert_eq!(operation.parent_operation().unwrap().unwrap().name().as_str(), Ok("gpu.launch"));
            }
            if name.starts_with("nvvm.") || name == "gpu.barrier" {
                names.push(name);
            }
        }
        assert_eq!(
            names,
            [
                "nvvm.mbarrier.init",
                "nvvm.fence.mbarrier.init",
                "nvvm.fence.proxy",
                "gpu.barrier",
                "nvvm.mbarrier.arrive.expect_tx",
                "nvvm.cp.async.bulk.tensor.shared.cluster.global",
                "nvvm.mbarrier.try_wait.parity",
                "gpu.barrier",
                "nvvm.mbarrier.inval",
            ],
        );

        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_tma_copy_multicast() {
        // The first block writes to the shared memory of the other one, which therefore must have initialized its
        // barrier. The first block must also exist until the copy ends, and only the other one waits for that.
        let mlir_context = Context::new();
        copy_module(&mlir_context, true, |lowering, block, source, destination| {
            lowering.pair_rank = Some(lowering.thread);
            lowering.synchronization = vec![lowering.synchronization[0].clone(); 2];
            let owner = ValueId::new(RegionId::new(0), AtomId::new(2));
            lowering.initialize_copies(block, &[(owner, lowering.storage[&owner].memref())])?;
            let token = lowering.issue_copy(block, source, destination, owner, None)?;
            lowering.wait(block, token)?;

            let [first, second] = &lowering.synchronization[..] else { unreachable!() };
            assert!(matches!(
                first.simulate_cluster(second),
                Err(SynchronizationError::ClusterBarrier {
                    reason: "can exit while a multicast copy is still running",
                    ..
                })
            ));

            lowering.barrier(block)?;
            lowering.retire_copies(block)?;
            let [first, second] = &lowering.synchronization[..] else { unreachable!() };
            assert!(first.simulate_cluster(second).is_ok());
            assert_eq!(
                first.without_cluster_barriers().simulate_cluster(&second.without_cluster_barriers()),
                Err(SynchronizationError::TransactionBarrier {
                    barrier: owner,
                    instruction: InstructionId::new(RegionId::new(0), 0),
                    reason: "initialization is not published to the other CTA",
                }),
            );

            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn test_lowering_folded_coordinates() {
        let context = Context::new();
        copy_module(&context, false, |this, block, _, _| {
            let zero = this.integer(block, 32, 0)?;
            let row = this.integer(block, 32, 73)?;
            for groups in [1, 2, 3, 4] {
                for member in [0, 1, 6] {
                    for panel in 0..groups {
                        let group = this.integer(block, 32, (member * groups + panel) as u64)?;
                        let indices = this.folded_coordinates(block, [zero, row, group], groups)?;
                        assert_eq!(indices.map(|index| evaluate(index, Vec::new())), [0, member, 73, panel]);
                    }
                }
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn test_lowering_copy_packed_input() {
        let input = ArrayType::new_static(DataType::BF16, [128, 1024]);
        let grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::parallel(2)]).unwrap();
        let window = ParameterWindow::BlockIndices {
            block_shape: vec![64, 512],
            boundary: BoundaryPolicy::Masked,
            indices: vec![MappingExpression::GridCoordinate(0), MappingExpression::GridCoordinate(1)],
        };
        let parameters = vec![(input.clone(), KernelParameterAccess::ReadOnly, window)];
        let call = KernelCallOperation::from_windows(grid, parameters, vec![]).unwrap();
        let definition: KernelDefinition = KernelDefinition::trace(call, |_| Ok(())).unwrap();
        let entry = definition.body().entry_region_ref();
        let owner = ValueId::new(entry.id(), entry.input_ids()[0]);
        let panel = MatrixCopy::packed_input(&definition.verify().unwrap(), owner, 128).unwrap();
        let buffers = vec![
            (ArrayType::new_static(DataType::U8, [65536]), MATRIX_ALIGNMENT),
            (ArrayType::scalar(DataType::U64), 16),
        ];
        let context = Context::new();
        let module = build(
            &context,
            &Target::new(10, 0).unwrap(),
            Launch::new(128).unwrap(),
            "packed_input",
            &[(0, input.clone())],
            &SharedMemory::new(buffers, 65536 + 8).unwrap(),
            &[(0, panel.window())],
            [1, 1, 1],
            |block, globals, shared, maps| {
                let mut this = lowering(&context, block.argument(3)?.as_ref(), block.argument(9)?.as_ref());
                let buffer = Buffer { owner, storage: Storage::Global(globals[0]), r#type: input };
                let root = this.reference(block, buffer)?;
                let starts = [this.index(block, 64)?, this.index(block, 512)?];
                let window = this.window(block, &root, &starts, &[64, 512])?;
                let barrier = this.shared_pointer(block, shared[1])?;
                let first = this.shared_pointer(block, shared[0])?;
                assert!(this.copy_packed_input(block, panel, &window, 0, first, barrier).is_err());
                this.tma_descriptors.insert((owner, panel.window()), maps[0]);
                assert!(this.copy_packed_input(block, panel, &window, 2, first, barrier).is_err());
                assert!(this.copy_packed_input(block, panel, &root, 0, first, barrier).is_err());
                this.initialize_barrier(block, barrier)?;
                this.with_participants(block, Participants::FirstThread, |this, body| {
                    let expected = this.integer(body, 32, 65536)?;
                    this.expect_transfer(body, barrier, expected)?;
                    this.copy_packed_input(body, panel, &window, 0, first, barrier)?;
                    let offset = this.index(body, 32768)?;
                    let second = this.element_pointer(body, shared[0], offset, 1, 3)?;
                    this.copy_packed_input(body, panel, &window, 1, second, barrier)?;
                    let phase = this.integer(body, 32, 0)?;
                    this.await_transfer(body, barrier, phase)?;
                    body.append_operation(nvvm::mbarrier_inval(&[barrier], &[], &[], false, this.location)?)?;
                    Ok(())
                })
            },
        )
        .unwrap();
        assert!(module.verify().unwrap());
        let loads = named_operations::<4>(&module, "nvvm.cp.async.bulk.tensor.shared.cluster.global");
        let transfers = loads.map(|op| [0, 2, 3, 4, 5].map(|i| evaluate(op.operand_value(i).unwrap(), Vec::new())));
        // Both physical origins are non-zero. The destination advances by one swizzled 128 × 64 panel, while the row
        // coordinate advances by 32 physical rows only at the group boundary.
        assert_eq!(
            transfers,
            [[0, 0, 4, 64, 65536], [16384, 64, 4, 64, 65536], [32768, 0, 4, 96, 65536], [49152, 64, 4, 96, 65536]],
        );
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_wait_tma_multicast() {
        let definition = tma_definition(1);
        let kernel = definition.verify().unwrap();
        let context = Context::new();
        let launch = Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap();
        let options = Options::default().with_tma(true).with_launch(launch);
        let target = Target::new(10, 0).unwrap();
        let module = module(&context, &kernel, &target, &options, &KernelSchedule::default()).unwrap().into_module();

        // Each block charges and waits on its own local barrier. The multicast covers both destinations once.
        let [copy] = named_operations(&module, "nvvm.cp.async.bulk.tensor.shared.cluster.global");
        let [charge] = named_operations(&module, "nvvm.mbarrier.arrive.expect_tx");
        let [wait] = named_operations(&module, "llvm.nvvm.mbarrier.try.wait.parity.scope.cluster.space.cta");
        assert_eq!(copy.attribute("group").unwrap(), None);
        assert_eq!(integer_constant(copy.operand_value(4).unwrap()), 0b11);
        assert_eq!(copy.operand_value(3).unwrap(), charge.operand_value(0).unwrap());
        assert_eq!(copy.operand_value(3).unwrap(), wait.operand_value(0).unwrap());

        // Each block retires its own barrier after the only join, which ends the program.
        let events = operations(&module)
            .into_iter()
            .skip_while(|operation| *operation != wait)
            .filter_map(|operation| match operation.name().as_str().unwrap() {
                "gpu.barrier" => Some("block"),
                "nvvm.mbarrier.inval" => Some("invalidate"),
                "nvvm.cluster.wait" => Some("cluster"),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(events, ["block", "cluster", "invalidate"]);
        assert_serializes(&module);
    }

    #[test]
    fn test_lowering_initialize_copies() {
        // Lists the events of a pair that copies two parameters one after the other, optionally into the same tile.
        let events = |reuse: bool| {
            let vector = ArrayType::new_static(DataType::F32, [128]);
            let parameter = KernelParameter::whole_array(vector, KernelParameterAccess::ReadOnly).unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![parameter; 2]).unwrap();
            let definition: KernelDefinition = KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let first = context.scratch::<f32>([128], 16)?;
                context.wait(&context.async_copy(&references[0], &first)?)?;
                let second = if reuse { first } else { context.scratch::<f32>([128], 16)? };
                context.wait(&context.async_copy(&references[1], &second)?)?;
                Ok(())
            })
            .unwrap();

            let kernel = definition.verify().unwrap();
            let context = Context::new();
            let launch = Launch::new(128).unwrap().with_blocks_per_cluster(2).unwrap();
            let options = Options::default().with_tma(true).with_launch(launch);
            let target = Target::new(10, 0).unwrap();
            let schedule = KernelSchedule::default();
            let module = module(&context, &kernel, &target, &options, &schedule).unwrap().into_module();
            let events = operations(&module)
                .into_iter()
                .filter_map(|operation| match operation.name().as_str().unwrap() {
                    _ if is_named(&operation, completion_wait(2)) => Some("wait"),
                    "nvvm.mbarrier.init" => Some("initialize"),
                    "nvvm.cp.async.bulk.tensor.shared.cluster.global" => Some("copy"),
                    "nvvm.cluster.wait" => Some("join"),
                    "nvvm.mbarrier.inval" => Some("invalidate"),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_serializes(&module);
            events
        };

        let [start, end] = [["initialize", "initialize", "join"], ["join", "invalidate", "invalidate"]];
        assert_eq!(events(false), [&start[..], &["copy", "wait", "copy", "wait"], &end].concat());

        // The second copy must not overwrite a tile that the other block still uses.
        assert_eq!(events(true), [&start[..], &["copy", "wait", "join", "copy", "wait"], &end].concat());
    }

    /// Consumes the second tile while the first copy still owns its destination. The difference depends on which copy
    /// fills which tile.
    #[kernel(crate = "ryft_kernels", extension = self::GpuOperation)]
    fn overlap(
        #[input(data_type = F32, rank = 1)] x: &Array,
        #[input(data_type = F32, rank = 1)] y: &Array,
        #[output(data_type = F32, shape = [x.shape()[0]])] output: &mut Array,
    ) {
        let left = scratch_aligned::<f32>([x.shape()[0]], 16);
        let right = scratch_aligned::<f32>([x.shape()[0]], 16);
        let first = x.copy_to(left);
        let second = y.copy_to(right);
        second.wait();
        let snapshot = right.load();
        first.wait();
        output.store(left.load() - snapshot);
    }

    #[cfg(feature = "xla")]
    #[test]
    #[ignore = "requires a GPU with compute capability 9.0 or newer and PJRT_PLUGIN_CUDA_13_LIB"]
    fn test_lowering_wait_tma_out_of_order_gpu() {
        let session = gpu_session();
        let binding = gpu_binding(&session, Options::default().with_tma(true), KernelSchedule::default());
        let x = Array::vector((0..128).map(|index| index as f32).collect()).unwrap();
        let y = Array::vector((0..128).map(|index| (3 * index) as f32 - 127.0).collect()).unwrap();
        let definition = overlap::definition(&x.r#type(), &y.r#type()).unwrap();
        check_gpu_kernel(&session, &definition, binding, &[x, y], 0.0);
    }

    #[test]
    fn test_lowering_wait_tma_out_of_order() {
        let vector = ArrayType::new_static(DataType::F32, [4]);
        let definition = overlap::definition(&vector, &vector).unwrap();
        let kernel = definition.verify().unwrap();
        let mlir_context = Context::new();
        let options = Options::default().with_tma(true);
        let lowered =
            module(&mlir_context, &kernel, &Target::new(9, 0).unwrap(), &options, &KernelSchedule::default()).unwrap();
        let bytes = lowered.shared_memory_bytes();
        let module = lowered.into_module();

        // The tiles start 128 bytes apart. The two barriers, two snapshots and difference
        // each start on a 16-byte boundary after the second tile.
        assert_eq!(bytes, 128 + 16 + 5 * 16);

        let maps = mlir_context.llvm_array_type(mlir_context.signless_integer_type(8), 256).unwrap();
        let mut captures = 0;
        let mut barriers = Vec::new();
        let mut waits = Vec::new();
        for operation in operations(&module) {
            match operation.name().as_str().unwrap() {
                "llvm.load" if operation.result(0).unwrap().r#type().unwrap() == maps.as_ref() => captures += 1,
                "nvvm.cp.async.bulk.tensor.shared.cluster.global" => {
                    assert!(waits.is_empty());
                    assert_eq!(operation.attribute("group").unwrap(), None);
                    barriers.push(operation.operand_value(3).unwrap());
                }
                "nvvm.mbarrier.try_wait.parity" => waits.push(operation.operand_value(0).unwrap()),
                _ => {}
            }
        }
        assert_eq!(captures, 1);
        assert_eq!(barriers.len(), 2);
        assert_ne!(barriers[0], barriers[1]);
        assert_eq!(waits, [barriers[1], barriers[0]]);
        assert_serializes(&module);
    }

    #[test]
    fn test_validate_copy() {
        let complete = window_definition(8, KernelParameterAccess::ReadOnly);
        render_module(&complete);

        assert_eq!(
            rejection(&window_definition(8, KernelParameterAccess::ReadWrite)),
            (
                ASYNC_COPY_OPERATION_NAME,
                "entry copies require a read-only global source and private scratch".to_owned(),
            ),
        );

        // The last tile may be partially masked, but issuing an unmasked copy from it is invalid.
        let partial = window_definition(7, KernelParameterAccess::ReadOnly);
        assert!(matches!(
            partial.verify(),
            Err(KernelInitializationError::Memory(KernelMemoryError::UnmaskedWindowAccess {
                operation: ASYNC_COPY_OPERATION_NAME,
            })),
        ));

        // A mapped window is sufficient for ordinary copies. TMA still requires the entire source.
        let kernel = complete.verify().unwrap();
        let target = Target::new(12, 1).unwrap();
        let result = Plan::new(&kernel, &target, &Options::default().with_tma(true), &KernelSchedule::default());
        assert!(matches!(
            result.map_err(Error::into_cause),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "the TMA source must be a full read-only global reference parameter",
        ));
    }

    #[test]
    fn test_validate_copy_ptx_version() {
        let definition = tma_definition(1);
        let kernel = definition.verify().unwrap();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_tma(true);
        let schedule = KernelSchedule::new();

        Plan::new(&kernel, &target.clone().with_ptx_version(8, 0), &options, &schedule).unwrap();
        let older = target.with_ptx_version(7, 8);
        assert!(matches!(
            Plan::new(&kernel, &older, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "a TMA copy requires PTX 8.0 or later",
        ));
    }

    #[test]
    fn test_validate_copy_rejects_global_destination() {
        let vector = ArrayType::new_static(DataType::F32, [4]);
        let source = KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let destination = KernelParameter::whole_array(vector, KernelParameterAccess::WriteOnly).unwrap();
        let call = KernelCallOperation::new(Grid::empty(), vec![source, destination]).unwrap();
        let definition = KernelDefinition::trace(call, |(references, _)| {
            let context = references[0].context();
            let token = context.async_copy(&references[0], &references[1])?;
            context.wait(&token)
        })
        .unwrap();

        assert_eq!(
            rejection(&definition),
            (
                ASYNC_COPY_OPERATION_NAME,
                "entry copies require a read-only global source and private scratch".to_owned()
            ),
        );
    }

    #[test]
    fn test_validate_copy_selections() {
        let vector = ArrayType::new_static(DataType::F32, [2]);
        let longer = ArrayType::new_static(DataType::F32, [3]);
        let source = KernelParameter::whole_array(vector.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let transforms = vec![ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 2, 1)] }];
        let copy = AsyncCopyOperation::new()
            .with_source_transforms(transforms.clone())
            .with_destination_transforms(transforms);

        // Full identity projections leave both buffers and the generated transfer unchanged.
        let full = copy_definition(source.clone(), vector.clone(), copy.clone());
        let plain = copy_definition(source.clone(), vector.clone(), AsyncCopyOperation::new());
        assert_eq!(render_module(&full), render_module(&plain));

        // Selecting a prefix of the source is valid. The destination must cover the whole allocation.
        let prefix = copy_definition(
            KernelParameter::whole_array(longer.clone(), KernelParameterAccess::ReadOnly).unwrap(),
            vector,
            copy.clone(),
        );
        render_module(&prefix);
        let partial = copy_definition(source, longer, copy);
        assert_eq!(
            rejection(&partial),
            (
                ASYNC_COPY_OPERATION_NAME,
                "native async copies require whole scratch destinations and whole TMA sources".into(),
            ),
        );
    }

    #[test]
    fn test_validate_copy_indexed_sources() {
        let definition = |rows| {
            let source = KernelParameter::whole_array(
                ArrayType::new_static(DataType::F32, [rows, 4]),
                KernelParameterAccess::ReadOnly,
            )
            .unwrap();
            let copy = AsyncCopyOperation::new().with_source_transforms(vec![
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) },
                ArrayReferenceTransform::Slice { axes: vec![ArraySliceAxis::new(0, 4, 1)] },
            ]);
            copy_definition(source, ArrayType::new_static(DataType::F32, [4]), copy)
        };

        // Dropping a singleton axis keeps all source elements and the rank of the TMA descriptor.
        let singleton = definition(1);
        render_module(&singleton);
        let kernel = singleton.verify().unwrap();
        let mlir_context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default().with_tma(true);
        let schedule = KernelSchedule::default();
        let lowered = module(&mlir_context, &kernel, &target, &options, &schedule).unwrap().into_module();
        let [copy] = named_operations(&lowered, "nvvm.cp.async.bulk.tensor.shared.cluster.global");
        assert_eq!(copy.operand_count(), 5);
        assert_serializes(&lowered);

        // Selecting one of several rows still supports the ordinary copy, but excludes TMA.
        let partial = definition(2);
        render_module(&partial);
        let kernel = partial.verify().unwrap();
        assert!(matches!(
            Plan::new(&kernel, &target, &options, &schedule).map_err(Error::into_cause),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "native async copies require whole scratch destinations and whole TMA sources",
        ));
    }

    #[test]
    fn test_validate_copy_runtime_indices() {
        let definition = |axis, extent, start| {
            let tiles = ArrayType::new_static(DataType::BF16, [extent, extent]);
            let input = KernelParameter::whole_array(tiles, KernelParameterAccess::ReadOnly).unwrap();
            let index = KernelParameter::whole_array(ArrayType::scalar(DataType::I32), KernelParameterAccess::ReadOnly)
                .unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![input, index]).unwrap();
            KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                let mut view = ReferenceView::new(references[0].clone())?;
                if start > 0 {
                    view = view.slice_ranges(&[None, Some(start..extent - start)])?;
                }
                let view = view.dynamic_index(axis, &references[1].read()?)?;
                let destination = context.scratch::<bf16>([extent - 2 * start], 16)?;
                context.wait(&context.async_copy(&view, &destination)?)
            })
            .unwrap()
        };

        let complete = definition(0, 4, 0);
        let kernel = complete.verify().unwrap();
        let context = Context::new();
        let target = Target::new(9, 0).unwrap();
        let options = Options::default();
        let schedule = KernelSchedule::new();
        let lowered = module(&context, &kernel, &target, &options, &schedule).unwrap().into_module();

        // Follow the issued source address back to its row. The zero used to check synchronization must never replace
        // the signed runtime index in the address calculation.
        let [copy] = named_operations(&lowered, "nvgpu.device_async_copy");
        let address = producer(copy.operand_value(3).unwrap());
        let window = producer(address.operand_value(0).unwrap());
        let row = producer(window.operand_value(0).unwrap());
        let offset = producer(row.operand_value(1).unwrap());
        assert_eq!(integer_constant(offset.operand_value(1).unwrap()), 4);
        let index = producer(offset.operand_value(0).unwrap());
        let clamp = producer(index.operand_value(0).unwrap());
        assert_eq!(clamp.name().as_str(), Ok("arith.minui"));
        assert_eq!(integer_constant(clamp.operand_value(1).unwrap()), 3);
        assert_eq!(producer(clamp.operand_value(0).unwrap()).name().as_str(), Ok("arith.maxsi"));
        assert_serializes(&lowered);

        // Batching inserts a static index in front of the slice. The runtime row is still relative to that slice.
        let batched = definition(0, 8, 2).batched(3, &[Some(0), Some(0)], 10).unwrap();
        render_module(&batched);

        // A column would separate the two halves of a pair. An odd row stride misaligns every other row.
        assert_eq!(
            rejection(&definition(1, 4, 0)),
            (ASYNC_COPY_OPERATION_NAME, "runtime copies require indices along non-empty leading axes".into()),
        );
        for unaligned in [definition(0, 3, 0), definition(0, 4, 1)] {
            assert_eq!(
                rejection(&unaligned),
                (
                    ASYNC_COPY_OPERATION_NAME,
                    "each 16-bit copy row must start at a four-byte boundary in every program".into()
                ),
            );
        }
    }

    #[test]
    fn test_validate_copy_rejects_byte_elements() {
        let bytes = ArrayType::new_static(DataType::U8, [4]);
        let source = KernelParameter::whole_array(bytes.clone(), KernelParameterAccess::ReadOnly).unwrap();
        let definition = copy_definition(source, bytes, AsyncCopyOperation::new());
        assert_eq!(
            rejection(&definition),
            (
                ASYNC_COPY_OPERATION_NAME,
                "native async copies require 4- or 8-byte elements or aligned `F16` or `BF16` pairs".into(),
            ),
        );
    }

    #[test]
    fn test_validate_copy_branch() {
        /// Copies a dynamically selected row in the second branch. This branch occupies the same region position as
        /// a loop body, but only a bounded loop can issue and drain copies uniformly.
        #[kernel(crate = "ryft_kernels")]
        fn branch(
            #[input(data_type = Boolean, rank = 0)] skip: &Array,
            #[input(data_type = I64, rank = 0)] row: &Array,
            #[input(data_type = F32, rank = 2)] source: &Array,
            #[inout(data_type = F32, rank = 1)] output: &mut Array,
        ) {
            if skip.load() {
                output.store(zeros::<f32>([4]));
            } else {
                let tile = scratch_aligned::<f32>([4], 16);
                let token = source.dynamic_index(0, row.load()).copy_to(tile);
                token.wait();
                output.store(tile.load());
            }
        }

        let definition = branch::definition(
            &ArrayType::scalar(DataType::Boolean),
            &ArrayType::scalar(DataType::I64),
            &ArrayType::new_static(DataType::F32, [4, 4]),
            &ArrayType::new_static(DataType::F32, [4]),
        )
        .unwrap();
        assert_eq!(
            rejection(&definition),
            (
                ASYNC_COPY_OPERATION_NAME,
                "loop copies require one direct loop body with a read-only global source".to_owned(),
            ),
        );
    }

    #[test]
    fn test_plan_tma_copies() {
        // One flat memref leaves space for 31 aligned descriptors. One additional descriptor would exceed 4 KiB.
        let fits = tma_definition(31);
        let kernel = fits.verify().unwrap();
        let copies = plan_tma_copies(&kernel, 1).unwrap();
        assert_eq!(copies.len(), 31);
        let entry = fits.body().entry_region_ref();
        for (index, copy) in copies.iter().enumerate() {
            let issue = &entry.instructions()[3 * index + 1];
            assert_eq!(copy.source_parameter(), 0);
            assert_eq!(copy.destination(), ValueId::new(entry.id(), issue.inputs()[1]));
            assert_eq!(copy.token(), ValueId::new(entry.id(), issue.outputs()[0]));
        }

        let exceeds = tma_definition(32);
        let kernel = exceeds.verify().unwrap();
        let error = plan_tma_copies(&kernel, 1).unwrap_err();
        let message = error.to_string();
        let Error::Instruction { location, source } = error else { panic!("expected a located rejection") };
        assert_eq!(location.instruction(), InstructionId::new(exceeds.body().entry_region_ref().id(), 3 * 31 + 1));
        assert!(matches!(
            *source,
            Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason }
                if reason == "kernel arguments with TMA descriptors exceed the conservative 4096-byte parameter limit",
        ));

        let target = Target::new(12, 1).unwrap();
        let options = Options::default().with_tma(true);
        let report = Compiler.report(&kernel, &target, &options, &KernelSchedule::default());
        assert_eq!(report.settings()["tma"], KernelSetting::Rejected { requested: "TMA".into(), reason: message });
        assert_eq!(report.tuning_key(vec![1]), None);
    }

    #[test]
    fn test_validate_tma_type() {
        for data_type in [DataType::F16, DataType::BF16, DataType::F32, DataType::U64] {
            validate_tma_type(&ArrayType::new_static(data_type, [8, 16])).unwrap();
        }
        assert!(matches!(
            validate_tma_type(&ArrayType::new_static(DataType::U8, [16])),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "a TMA copy requires 2-, 4-, or 8-byte scalar elements",
        ));
    }

    #[test]
    fn test_validate_tma_type_rejects_invalid_shape() {
        for shape in [vec![], vec![0], vec![260], vec![1, 1, 1, 1, 1, 4]] {
            assert!(matches!(
                validate_tma_type(&ArrayType::new_static(DataType::F32, shape)),
                Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                    if reason == "full TMA windows require rank 1 through 5 and extents 1 through 256",
            ));
        }
    }

    #[test]
    fn test_validate_tma_type_rejects_misaligned_rows() {
        // The entire allocation is aligned, but the stride between rows is only eight bytes.
        assert!(matches!(
            validate_tma_type(&ArrayType::new_static(DataType::F32, [2, 2])),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "the innermost TMA window must span a multiple of 16 bytes",
        ));
    }

    #[test]
    fn test_validate_tma_type_transaction_limit() {
        validate_tma_type(&ArrayType::new_static(DataType::F32, [4, 255, 256])).unwrap();
        assert!(matches!(
            validate_tma_type(&ArrayType::new_static(DataType::F32, [4, 256, 256])),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "the TMA transfer exceeds the transaction barrier byte count limit",
        ));
    }

    #[test]
    fn test_validate_source_window() {
        let partial = window_definition(7, KernelParameterAccess::ReadOnly);
        let call = partial.operation();
        let parameter = &call.parameters()[0];

        // The final program has three valid elements. All programs may therefore select this prefix.
        let axes = vec![ArraySliceAxis::new(0, 3, 1)];
        let transforms = [ArrayReferenceTransform::Slice { axes: axes.clone() }];
        assert_eq!(validate_source_window(parameter, &transforms, call.grid()).unwrap(), (axes, vec![2]));
        assert!(matches!(
            validate_source_window(parameter, &[], call.grid()),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "native async copies require complete statically bounded source windows",
        ));
    }

    #[test]
    fn test_validate_copy_source() {
        let grid = Grid::new(vec![GridAxis::parallel(2usize)]).unwrap();
        let source = |rows, width| {
            KernelCallOperation::from_windows(
                grid.clone(),
                vec![(
                    ArrayType::new_static(DataType::BF16, [2, rows, width]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![1, rows, width],
                        boundary: BoundaryPolicy::InBounds,
                        indices: vec![
                            MappingExpression::GridCoordinate(0),
                            MappingExpression::Constant(0),
                            MappingExpression::Constant(0),
                        ],
                    },
                )],
                vec![],
            )
            .unwrap()
        };

        let rows = [0, 1, 2].map(|row| {
            [
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(0) },
                ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Static(row) },
            ]
        });
        let complete = source(3, 128);
        let parameter = &complete.parameters()[0];
        validate_copy_source(parameter, &rows[2], &grid).unwrap();
        validate_copy_source(parameter, &[], &grid).unwrap();

        let dynamic = ArrayReferenceTransform::Index { axis: 0, index: ArrayReferenceTransformIndex::Dynamic };
        assert!(matches!(
            validate_copy_source(parameter, &[dynamic], &grid),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "native async copies require static source selections",
        ));

        // An even stride between programs permits a selected odd row length and scalar cleanup.
        let padded = source(2, 127);
        validate_copy_source(&padded.parameters()[0], &rows[0], &grid).unwrap();

        // Both the selected rows and the stride between programs must preserve pair alignment.
        let unaligned = source(3, 127);
        for result in [
            validate_copy_source(&unaligned.parameters()[0], &rows[0], &grid),
            validate_copy_source(&padded.parameters()[0], &rows[1], &grid),
            validate_copy_source(&padded.parameters()[0], &[], &grid),
        ] {
            assert!(matches!(
                result,
                Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                    if reason == "each 16-bit copy row must start at a four-byte boundary in every program",
            ));
        }
    }

    #[test]
    fn test_validate_copy_source_cyclic() {
        let grid = Grid::new(vec![GridAxis::parallel(2), GridAxis::sequential(3)]).unwrap();
        let source = |rows, width| {
            let task = MappingExpression::GridCoordinate(1) * MappingExpression::Constant(2)
                + MappingExpression::GridCoordinate(0);
            KernelCallOperation::from_windows(
                grid.clone(),
                vec![(
                    ArrayType::new_static(DataType::BF16, [rows, width]),
                    KernelParameterAccess::ReadOnly,
                    ParameterWindow::BlockIndices {
                        block_shape: vec![1, width],
                        boundary: BoundaryPolicy::Masked,
                        indices: vec![task, MappingExpression::Constant(0)],
                    },
                )],
                vec![],
            )
            .unwrap()
        };
        validate_copy_source(&source(6, 128).parameters()[0], &[], &grid).unwrap();
        assert!(matches!(
            validate_copy_source(&source(5, 128).parameters()[0], &[], &grid),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "native async copies require complete statically bounded source windows",
        ));
        assert!(matches!(
            validate_copy_source(&source(6, 127).parameters()[0], &[], &grid),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "each 16-bit copy row must start at a four-byte boundary in every program",
        ));
    }

    #[test]
    fn test_validate_async_copies() {
        let copy: KernelOperation = KernelOperation::AsyncCopy(AsyncCopyOperation::new());
        let wait = KernelOperation::Wait(WaitOperation);
        let compute = KernelOperation::Portable(ArrayIrOperation::Array(ArrayOperation::Constant(
            ConstantOperation::new(Array::vector(vec![1i32]).unwrap()),
        )));

        let overlap = [&copy, &copy, &wait, &compute, &copy, &wait, &wait];
        validate_async_copies(overlap, true).unwrap();

        let three = [&copy, &copy, &copy, &wait, &wait, &wait];
        validate_async_copies(three, false).unwrap();
        assert!(matches!(
            validate_async_copies(three, true),
            Err((2, Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason }))
                if reason == "at most two TMA copies may be pending",
        ));

        assert!(matches!(
            validate_async_copies([&copy], false),
            Err((0, Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason }))
                if reason == "native async copies must be waited before region exit",
        ));
        assert!(matches!(
            validate_async_copies([&copy, &wait, &wait], false),
            Err((2, Error::Unsupported { operation: WAIT_OPERATION_NAME, reason }))
                if reason == "native waits require a pending copy in the same region",
        ));
    }

    #[test]
    fn test_validate_loop_copy() {
        let definition = |axis, access, alignment| {
            let parameter = KernelParameter::whole_array(ArrayType::new_static(DataType::F32, [4, 4]), access).unwrap();
            let call = KernelCallOperation::new(Grid::empty(), vec![parameter]).unwrap();
            KernelDefinition::trace(call, |(references, _)| {
                let context = references[0].context();
                context.for_loop(0..4, None, references.clone(), |index, state| {
                    let source = ReferenceView::new(state[0].clone())?.dynamic_index(axis, &index)?;
                    let scratch = index.context().scratch::<f32>([4], alignment)?;
                    let token = index.context().async_copy(&source, &scratch)?;
                    index.context().wait(&token)?;
                    Ok(state)
                })?;
                Ok(())
            })
            .unwrap()
        };
        let target = Target::new(12, 1).unwrap();
        let validate = |definition: &KernelDefinition, options: &Options| {
            let kernel = definition.verify().unwrap();
            let (id, copy) = definition
                .body()
                .entry_region_ref()
                .instructions_in_closure()
                .find_map(|(id, instruction)| match instruction.operation() {
                    KernelOperation::AsyncCopy(copy) => Some((id, copy)),
                    _ => None,
                })
                .unwrap();
            validate_copy(&kernel, id, copy, &target, options)
        };

        let launch = Launch::new(32).unwrap();
        let options = Options::default().with_launch(launch);
        let source = KernelParameterAccess::ReadOnly;
        let complete = definition(0, source, 16);
        validate(&complete, &options).unwrap();
        assert!(matches!(
            validate(&definition(1, source, 16), &options),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "loop copies need a leading dynamic `I64` index and full `F32`, `F16`, or `BF16` tiles",
        ));
        assert!(matches!(
            validate(&definition(0, KernelParameterAccess::ReadWrite, 16), &options),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "loop copies require one direct loop body with a read-only global source",
        ));

        // The physical 16-byte alignment satisfies a weaker scratch request.
        let aligned = definition(0, source, 8);
        let kernel = aligned.verify().unwrap();
        let mlir_context = Context::new();
        let lowered =
            module(&mlir_context, &kernel, &target, &options, &KernelSchedule::default()).unwrap().into_module();
        assert_serializes(&lowered);

        let excessive = definition(0, source, 32);
        let kernel = excessive.verify().unwrap();
        let Err(Error::Instruction { location, source }) =
            module(&mlir_context, &kernel, &target, &options, &KernelSchedule::default())
        else {
            panic!("expected an unsupported scratch alignment")
        };
        let scratch = excessive
            .body()
            .entry_region_ref()
            .instructions_in_closure()
            .find(|(_, instruction)| matches!(instruction.operation(), KernelOperation::Scratch(_)))
            .unwrap()
            .0;
        assert_eq!(location.instruction(), scratch);
        assert!(matches!(
            *source,
            Error::Unsupported { operation: SCRATCH_OPERATION_NAME, reason }
                if reason == "scratch alignment above 16 bytes is not supported",
        ));

        assert!(matches!(
            validate(&complete, &options.clone().with_tma(true)),
            Err(Error::Unsupported { operation: ASYNC_COPY_OPERATION_NAME, reason })
                if reason == "loop copies require a flat body without TMA or native MMA",
        ));

        let kernel = complete.verify().unwrap();
        let options = options.with_launch(launch.with_blocks_per_cluster(4).unwrap());
        let lowered =
            module(&mlir_context, &kernel, &target, &options, &KernelSchedule::default()).unwrap().into_module();
        let [copy] = named_operations(&lowered, "nvgpu.device_async_copy");
        let [wait] = named_operations(&lowered, "nvgpu.device_async_wait");
        let vectors = copy.parent_operation().unwrap().unwrap();
        assert_eq!(vectors.parent_operation().unwrap(), wait.parent_operation().unwrap());
        assert_serializes(&lowered);
    }

    #[test]
    fn test_copy_element() {
        let axes = [ArraySliceAxis::new(2, 1, 1), ArraySliceAxis::new(4, 6, 1), ArraySliceAxis::new(0, 1, 1)];
        assert_eq!(
            copy_element(2, &axes, 2),
            ArrayReferenceTransform::Slice {
                axes: vec![ArraySliceAxis::new(2, 1, 1), ArraySliceAxis::new(6, 2, 1), ArraySliceAxis::new(0, 1, 1)],
            },
        );
    }
}
